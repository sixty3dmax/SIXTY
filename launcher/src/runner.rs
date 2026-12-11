// SPDX-License-Identifier: GPL-3.0-or-later

//! Spawns the unified `bin\runtime\larp.exe` inside the current DODGED AppContainer,
//! configures all runtime paths cleanly, tees stdout/stderr with a 32 MiB cap
//! to `<saveDir>\logs\play.log` + DODGED's standard streams, and tracks real exit codes
//! across restarts via a nested Win32 Job Object.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectBasicProcessIdList,
    QueryInformationJobObject, JOBOBJECT_BASIC_PROCESS_ID_LIST,
};
use windows_sys::Win32::System::Threading::{
    GetExitCodeProcess, OpenProcess, QueryFullProcessImageNameW, WaitForSingleObject, INFINITE,
    PROCESS_QUERY_LIMITED_INFORMATION,
};

use crate::config::LauncherConfig;
use crate::context::LaunchEnv;
use crate::gpu::GpuInfo;
use crate::ini::ensure_bindings_ini_exists;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const SYNCHRONIZE: u32 = 0x0010_0000;
const ERROR_NOT_ENOUGH_QUOTA: i32 = 1816;
const MAX_PLAY_LOG_BYTES: u64 = 32 * 1024 * 1024;
const MAX_DSTORAGE_CACHE_GB: u64 = 32;

struct BoundedLog {
    file: Option<File>,
    written: u64,
    truncated: bool,
}

impl BoundedLog {
    fn open(path: &Path) -> Self {
        Self {
            file: File::create(path).ok(),
            written: 0,
            truncated: false,
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        let Some(ref mut f) = self.file else { return };
        if self.truncated {
            return;
        }
        let rem = MAX_PLAY_LOG_BYTES.saturating_sub(self.written) as usize;
        if rem == 0 {
            let _ = f.write_all(b"\r\n=== play.log truncated at 32 MiB ===\r\n");
            let _ = f.flush();
            self.truncated = true;
            return;
        }
        let n = data.len().min(rem);
        let _ = f.write_all(&data[..n]);
        self.written += n as u64;
        if n < data.len() {
            let _ = f.write_all(b"\r\n=== play.log truncated at 32 MiB ===\r\n");
            let _ = f.flush();
            self.truncated = true;
        }
    }

    fn write_footer(&mut self, line: &str) {
        if let Some(ref mut f) = self.file {
            let _ = f.write_all(line.as_bytes());
            let _ = f.flush();
        }
    }
}

/// Computes a safe `LARP_DSTORAGE_CACHE_GB` cap from free space on `save_dir`:
/// `min(32 GiB, free_gb / 4)` when >= 16 GiB free, otherwise `0` (disables disk growth).
fn compute_dstorage_cap_gb(save_dir: &Path) -> u64 {
    let w: Vec<u16> = save_dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut avail: u64 = 0;
    let ok = unsafe { GetDiskFreeSpaceExW(w.as_ptr(), &mut avail, null_mut(), null_mut()) };
    if ok == 0 {
        return 16;
    }
    let free_gb = avail >> 30;
    if free_gb < 16 {
        0
    } else {
        (free_gb / 4).min(MAX_DSTORAGE_CACHE_GB)
    }
}

/// Launches the unified runtime (`bin\runtime\larp.exe`), streams logs, tracks restarted child
/// exit codes, and returns the final exit code.
pub fn launch_runtime(env: &LaunchEnv, gpu: &GpuInfo, cfg: &LauncherConfig) -> Result<i32> {
    fs::create_dir_all(&env.data_dir)
        .with_context(|| format!("Failed to create data directory {}", env.data_dir.display()))?;
    fs::create_dir_all(&env.title_data_dir)
        .with_context(|| format!("Failed to create save directory {}", env.title_data_dir.display()))?;
    fs::create_dir_all(&env.cache_dir)
        .with_context(|| format!("Failed to create cache directory {}", env.cache_dir.display()))?;
    fs::create_dir_all(&env.shader_cache_dir)?;
    fs::create_dir_all(&env.dstorage_cache_dir)?;
    fs::create_dir_all(&env.logs_dir)?;

    let bin_root = env.app_dir.join("bin");
    let runtime_dir = bin_root.join("runtime");
    let runtime_exe = {
        let primary = runtime_dir.join("larp.exe");
        let alt = runtime_dir.join("vodka.exe");
        if primary.is_file() || !alt.is_file() {
            primary
        } else {
            alt
        }
    };
    let shader_replace_dir = runtime_dir.join("shader-replace");
    let bundled_bindings = runtime_dir.join("bindings.ini");
    let dlss_dir = bin_root.join("dlss");
    let fsr_dir = bin_root.join("fsr");
    let streamline_dir = bin_root.join("streamline");

    ensure_bindings_ini_exists(&env.bindings_ini, &bundled_bindings)?;

    if !runtime_exe.is_file() {
        bail!(
            "Game runtime executable not found: {}\nRe-extract the release archive or verify your installation.",
            runtime_exe.display()
        );
    }

    let ds_cap_gb = compute_dstorage_cap_gb(&env.save_dir);
    let play_log_path = env.logs_dir.join("play.log");
    let mut log_sink = BoundedLog::open(&play_log_path);
    let banner_title = if env.in_appcontainer {
        "=== DODGED Game Launcher ==="
    } else {
        "=== SIXTY Launcher ==="
    };
    let banner = format!(
        "{banner_title}\r\n\
         gpu: {} ({}, vendor={})\r\n\
         runtime: {}\r\n\
         title: {} (TitleId={})\r\n\
         data_dir: {}\r\n\
         images_cache_dir: {} (appcontainer={})\r\n\
         shader_cache_dir: {}\r\n\
         dstorage_cache_dir: {} (cap={} GiB)\r\n\
         bindings_ini: {}\r\n\
         console: {} | preset: {} | resolution: {} | fps: {} | upscaler: {} ({}) | fg: {} | skip_intro: {}\r\n\
         ============================\r\n",
        gpu.name,
        gpu.vram_label(),
        gpu.vendor.display_name(),
        runtime_exe.display(),
        env.title_exe.display(),
        env.title_id,
        env.data_dir.display(),
        env.cache_dir.display(),
        env.in_appcontainer,
        env.shader_cache_dir.display(),
        env.dstorage_cache_dir.display(),
        ds_cap_gb,
        env.bindings_ini.display(),
        cfg.console,
        cfg.graphics_preset,
        cfg.resolution,
        cfg.frame_rate,
        cfg.upscaler,
        cfg.upscaler_mode,
        cfg.frame_generation,
        cfg.skip_intro,
    );
    log_sink.write_bytes(banner.as_bytes());
    let _ = io::stdout().write_all(banner.as_bytes());
    let _ = io::stdout().flush();

    let mut cmd = Command::new(&runtime_exe);
    // Clear any stale runtime env variables before setting our clean set.
    for (k, _) in std::env::vars_os() {
        if let Some(ks) = k.to_str() {
            let up = ks.to_ascii_uppercase();
            if up.starts_with("LARP_") || up.starts_with("DARNER_") {
                cmd.env_remove(&k);
            }
        }
    }

    // Paths via env vars; live graphics options live in settings.ini so F10 stays unlocked!
    cmd.env("LARP_GAME_DIR", &env.game_dir)
        .env("LARP_DATA_DIR", &env.data_dir)
        .env("LARP_CACHE_DIR", &env.cache_dir)
        .env("LARP_SHADER_CACHE_DIR", &env.shader_cache_dir)
        .env("LARP_DSTORAGE_CACHE_DIR", &env.dstorage_cache_dir)
        .env("LARP_DSTORAGE_CACHE_GB", ds_cap_gb.to_string())
        .env("LARP_MNK_BINDINGS", &env.bindings_ini);

    // NVIDIA's D3D12 driver (nvwgf2umx.dll) and NVAPI DRS locate `nvdrsdb0.bin` via
    // `%ALLUSERSPROFILE%\NVIDIA Corporation\Drs\`. DODGED's AppContainer sandbox strips
    // `ALLUSERSPROFILE`, causing the driver to ignore the `larp` profile (large shader heap
    // bit `0x001ABC0F |= 0x40000000`) and eventually hit `0x887A0005` (`DXGI_ERROR_DEVICE_REMOVED`).
    if std::env::var_os("ALLUSERSPROFILE").is_none() {
        let sys_drive = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".to_string());
        let all_users = format!("{}\\ProgramData", sys_drive.trim_end_matches('\\'));
        cmd.env("ALLUSERSPROFILE", all_users);
    }

    // Output resolution is launch-only in the runtime (`When::Start`), passed via LARP_RESOLUTION.
    if !cfg.resolution.is_empty() && cfg.resolution != "default" {
        cmd.env("LARP_RESOLUTION", &cfg.resolution);
    }

    if shader_replace_dir.is_dir() {
        cmd.env("LARP_SHADER_REPLACE", &shader_replace_dir);
    }
    if dlss_dir.is_dir() {
        cmd.env("LARP_DLSS_PATH", &dlss_dir);
    }
    if fsr_dir.is_dir() {
        cmd.env("LARP_FSR_PATH", &fsr_dir);
    }
    if streamline_dir.is_dir() {
        cmd.env("LARP_STREAMLINE_DIR", &streamline_dir);
    }

    // CLI args: `larp.exe run <title_exe> --execute --console <series-x|series-s> [--stream-budget <MB>] [-- -skipToIIS]`
    cmd.arg("run")
        .arg(&env.title_exe)
        .arg("--execute")
        .arg("--console")
        .arg(&cfg.console);

    if !cfg.stream_budget.trim().is_empty() {
        cmd.arg("--stream-budget").arg(cfg.stream_budget.trim());
    }
    if cfg.skip_intro {
        cmd.arg("--").arg("-skipToIIS");
    }

    cmd.current_dir(&runtime_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW);

    let mut child = spawn_with_quota_retry(&mut cmd)
        .with_context(|| format!("Failed to launch {}", runtime_exe.display()))?;

    let job: HANDLE = unsafe { CreateJobObjectW(null(), null()) };
    let job_assigned = if !job.is_null() {
        unsafe { AssignProcessToJobObject(job, child.as_raw_handle() as _) != 0 }
    } else {
        false
    };

    let shared_log = Arc::new(Mutex::new(log_sink));
    let out_handle = child.stdout.take().map(|pipe| {
        let log = Arc::clone(&shared_log);
        thread::spawn(move || tee_stream(pipe, log, false))
    });
    let err_handle = child.stderr.take().map(|pipe| {
        let log = Arc::clone(&shared_log);
        thread::spawn(move || tee_stream(pipe, log, true))
    });

    let status = child
        .wait()
        .context("Failed while waiting for the game runtime to exit")?;
    let mut code = status.code().unwrap_or(1);

    if job_assigned {
        code = wait_for_restarted_runtime_in_job(job, child.id(), code);
    }
    if !job.is_null() {
        unsafe {
            CloseHandle(job);
        }
    }

    if let Some(h) = out_handle {
        let _ = h.join();
    }
    if let Some(h) = err_handle {
        let _ = h.join();
    }

    let footer = format!("\r\n=== runtime exited with code {code} (0x{:08X}) ===\r\n", code as u32);
    if let Ok(mut log) = shared_log.lock() {
        log.write_footer(&footer);
    }
    let _ = writeln!(io::stdout(), "runtime exited with code {code} (0x{:08X})", code as u32);
    let _ = io::stdout().flush();

    Ok(code)
}

fn wait_for_restarted_runtime_in_job(job: HANDLE, initial_pid: u32, initial_code: i32) -> i32 {
    let mut last_code = initial_code;
    let mut seen = vec![initial_pid];

    loop {
        let mut raw = [0usize; 64];
        let mut ret_len = 0u32;
        let ok = unsafe {
            QueryInformationJobObject(
                job,
                JobObjectBasicProcessIdList,
                raw.as_mut_ptr().cast(),
                std::mem::size_of_val(&raw) as u32,
                &mut ret_len,
            )
        };
        if ok == 0 {
            break;
        }
        let list = unsafe { &*(raw.as_ptr() as *const JOBOBJECT_BASIC_PROCESS_ID_LIST) };
        let count = list.NumberOfProcessIdsInList as usize;
        if count == 0 {
            break;
        }
        let pids = unsafe { std::slice::from_raw_parts(list.ProcessIdList.as_ptr(), count) };
        let mut waited_any = false;
        for &pid_ptr in pids {
            let pid = pid_ptr as u32;
            if seen.contains(&pid) {
                continue;
            }
            seen.push(pid);
            let ph = unsafe { OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
            if ph.is_null() {
                continue;
            }
            let is_runtime = process_image_ends_with_runtime(ph);
            unsafe {
                WaitForSingleObject(ph, INFINITE);
                let mut ec = 0u32;
                if GetExitCodeProcess(ph, &mut ec) != 0 && is_runtime {
                    last_code = ec as i32;
                }
                CloseHandle(ph);
            }
            waited_any = true;
        }
        if !waited_any {
            thread::sleep(Duration::from_millis(20));
        }
    }
    last_code
}

fn process_image_ends_with_runtime(ph: HANDLE) -> bool {
    let mut buf = [0u16; 512];
    let mut len = buf.len() as u32;
    let ok = unsafe { QueryFullProcessImageNameW(ph, 0, buf.as_mut_ptr(), &mut len) };
    if ok == 0 {
        return false;
    }
    let name = String::from_utf16_lossy(&buf[..len as usize]);
    name.to_ascii_lowercase().ends_with("\\larp.exe")
}

pub fn spawn_with_quota_retry(cmd: &mut Command) -> io::Result<Child> {
    for attempt in 0..10 {
        match cmd.spawn() {
            Ok(child) => return Ok(child),
            Err(e) if e.raw_os_error() == Some(ERROR_NOT_ENOUGH_QUOTA) && attempt < 9 => {
                thread::sleep(Duration::from_millis(200));
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

fn tee_stream<R: Read>(mut reader: R, log: Arc<Mutex<BoundedLog>>, is_stderr: bool) {
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let chunk = &buf[..n];
                if let Ok(mut sink) = log.lock() {
                    sink.write_bytes(chunk);
                }
                if is_stderr {
                    let _ = io::stderr().write_all(chunk);
                } else {
                    let _ = io::stdout().write_all(chunk);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// Clears shader/pipeline and DirectStorage caches (leaves saves, settings, and `images/` intact).
pub fn clear_shader_caches(env: &LaunchEnv) -> Result<()> {
    let dirs: [PathBuf; 4] = [
        env.shader_cache_dir.clone(),
        env.dstorage_cache_dir.clone(),
        env.cache_dir.join("shaders"),
        env.cache_dir.join("dstorage"),
    ];
    let mut errors = Vec::new();
    for dir in dirs {
        if dir.is_dir() {
            if let Err(e) = fs::remove_dir_all(&dir) {
                errors.push(format!("{}: {e}", dir.display()));
            }
        }
    }
    let _ = fs::create_dir_all(&env.shader_cache_dir);
    let _ = fs::create_dir_all(&env.dstorage_cache_dir);

    if !errors.is_empty() {
        bail!("Some cache files could not be removed:\n{}", errors.join("\n"));
    }
    Ok(())
}
