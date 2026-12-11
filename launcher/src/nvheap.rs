// SPDX-License-Identifier: GPL-3.0-or-later

//! Read-only NVIDIA shader heap inspection (`bin\runtime\larp.exe nvprofile`)
//! and safe generation of an Administrator PowerShell fix script in `<saveDir>`.

use std::io::Read;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::context::LaunchEnv;
use crate::gpu::{GpuInfo, GpuVendor};
use crate::ini::write_atomic_bytes;
use crate::runner::spawn_with_quota_retry;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderHeapStatus {
    /// Non-NVIDIA GPU or no NVAPI driver settings database — fix not needed.
    NotApplicable,
    /// Driver profile already has the shader heap bit configured.
    Ok,
    /// Shader heap bit is not set and writing it requires Administrator rights.
    NeedsAdmin,
    /// Could not query NVIDIA DRS profile (e.g. restricted inside sandbox or driver busy).
    Unknown { reason: String },
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct NvHeapReport {
    pub status: ShaderHeapStatus,
    pub command: String,
    pub ps1_path: Option<PathBuf>,
    pub txt_path: Option<PathBuf>,
}

/// Escapes all 5 characters treated as single-quote delimiters by the PowerShell lexer.
pub fn escape_ps_single_quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for ch in text.chars() {
        if matches!(ch, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}') {
            out.push(ch);
        }
        out.push(ch);
    }
    out
}

/// Formats an Administrator PowerShell command calling `runtime_exe` with `nvprofile`.
pub fn format_ps_command(runtime_exe: &Path) -> String {
    let escaped = escape_ps_single_quoted(&runtime_exe.display().to_string());
    format!("& '{escaped}' nvprofile")
}

/// Interprets the exit code + output of `bin\runtime\larp.exe nvprofile`:
/// - `0`: shader heap setting is already set (or was written)
/// - `2`: setting is missing and needs administrator rights
/// - `3`: nothing to set (non-NVIDIA / Wine)
/// - other: error or sandbox refusal
pub fn interpret_nvprofile_result(code: Option<i32>, stdout: &str, stderr: &str) -> ShaderHeapStatus {
    match code {
        Some(0) => ShaderHeapStatus::Ok,
        Some(2) => ShaderHeapStatus::NeedsAdmin,
        Some(3) => ShaderHeapStatus::NotApplicable,
        _ => {
            let brief = stderr
                .lines()
                .chain(stdout.lines())
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("Driver rejected query inside sandbox");
            ShaderHeapStatus::Unknown {
                reason: brief.to_owned(),
            }
        }
    }
}

/// Runs `bin\runtime\larp.exe nvprofile` (4s timeout) and writes
/// `<saveDir>\Fix-NVIDIA-ShaderHeap.ps1` + `<saveDir>\nvidia-fix-command.txt` when needed.
pub fn inspect_and_prepare_fix(env: &LaunchEnv, gpu: &GpuInfo) -> NvHeapReport {
    let runtime_exe = env.app_dir.join("bin").join("runtime").join("larp.exe");
    let command = format_ps_command(&runtime_exe);

    if gpu.vendor != GpuVendor::Nvidia {
        return NvHeapReport {
            status: ShaderHeapStatus::NotApplicable,
            command,
            ps1_path: None,
            txt_path: None,
        };
    }

    let status = run_nvprofile_query(&runtime_exe);
    let needs_fix_files = matches!(
        status,
        ShaderHeapStatus::NeedsAdmin | ShaderHeapStatus::Unknown { .. }
    );

    let (ps1_path, txt_path) = if needs_fix_files {
        write_fix_helpers(&env.save_dir, &runtime_exe, &command)
    } else {
        (None, None)
    };

    NvHeapReport {
        status,
        command,
        ps1_path,
        txt_path,
    }
}

fn run_nvprofile_query(runtime_exe: &Path) -> ShaderHeapStatus {
    if !runtime_exe.is_file() {
        return ShaderHeapStatus::Unknown {
            reason: format!("Missing {}", runtime_exe.display()),
        };
    }

    let mut cmd = Command::new(runtime_exe);
    cmd.arg("nvprofile")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW);
    if std::env::var_os("ALLUSERSPROFILE").is_none() {
        let sys_drive = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".to_string());
        let all_users = format!("{}\\ProgramData", sys_drive.trim_end_matches('\\'));
        cmd.env("ALLUSERSPROFILE", all_users);
    }
    if let Some(dir) = runtime_exe.parent() {
        cmd.current_dir(dir);
    }

    let mut child = match spawn_with_quota_retry(&mut cmd) {
        Ok(c) => c,
        Err(e) => {
            return ShaderHeapStatus::Unknown {
                reason: format!("Failed to run check: {e}"),
            };
        }
    };

    let out_reader = child.stdout.take().map(|mut p| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = p.read_to_end(&mut buf);
            buf
        })
    });
    let err_reader = child.stderr.take().map(|mut p| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = p.read_to_end(&mut buf);
            buf
        })
    });

    let deadline = Instant::now() + Duration::from_secs(4);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return ShaderHeapStatus::Unknown {
                        reason: "Timed out querying NVIDIA driver".to_owned(),
                    };
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                return ShaderHeapStatus::Unknown {
                    reason: format!("Wait error: {e}"),
                };
            }
        }
    };

    let out_bytes = out_reader
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let err_bytes = err_reader
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stdout = String::from_utf8_lossy(&out_bytes);
    let stderr = String::from_utf8_lossy(&err_bytes);

    interpret_nvprofile_result(status.code(), &stdout, &stderr)
}

fn write_utf8_bom_atomic(path: &Path, body: &str) -> bool {
    let mut bytes = Vec::with_capacity(3 + body.len());
    bytes.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
    bytes.extend_from_slice(body.as_bytes());
    write_atomic_bytes(path, &bytes).is_ok()
}

fn write_fix_helpers(
    save_dir: &Path,
    runtime_exe: &Path,
    command: &str,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let ps1 = save_dir.join("Fix-NVIDIA-ShaderHeap.ps1");
    let txt = save_dir.join("nvidia-fix-command.txt");

    let escaped_path = escape_ps_single_quoted(&runtime_exe.display().to_string());
    let escaped_cmd_display = escape_ps_single_quoted(command);
    let ps1_body = format!(
        "# NVIDIA Shader Heap Fix\r\n\
         # Prevents DXGI_ERROR_DEVICE_REMOVED (-2005270523 / 0x887A0005) on NVIDIA GPUs.\r\n\
         # Run from PowerShell as Administrator.\r\n\
         $ErrorActionPreference = 'Stop'\r\n\
         $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\r\n\
         if (-not $isAdmin) {{\r\n\
             Write-Host 'Please run this script in PowerShell as Administrator!' -ForegroundColor Yellow\r\n\
             Write-Host 'Command:'\r\n\
             Write-Host '{escaped_cmd_display}'\r\n\
             Read-Host 'Press Enter to exit'\r\n\
             exit 1\r\n\
         }}\r\n\
         & '{escaped_path}' nvprofile\r\n\
         if ($LASTEXITCODE -ne 0) {{\r\n\
             Write-Host \"Failed to configure NVIDIA driver profile (exit code $LASTEXITCODE).\" -ForegroundColor Red\r\n\
             Read-Host 'Press Enter to exit'\r\n\
             exit $LASTEXITCODE\r\n\
         }}\r\n\
         Read-Host 'Done! Restart the game. Press Enter to exit'\r\n"
    );
    let ps1_ok = write_utf8_bom_atomic(&ps1, &ps1_body).then_some(ps1);

    let txt_body = format!(
        "Run once in PowerShell as Administrator:\r\n\r\n{command}\r\n"
    );
    let txt_ok = write_utf8_bom_atomic(&txt, &txt_body).then_some(txt);

    (ps1_ok, txt_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interprets_nvprofile_exit_codes() {
        assert_eq!(
            interpret_nvprofile_result(Some(0), "NVIDIA driver profile: ok\n", ""),
            ShaderHeapStatus::Ok
        );
        assert_eq!(
            interpret_nvprofile_result(Some(2), "needs admin\n", ""),
            ShaderHeapStatus::NeedsAdmin
        );
        assert_eq!(
            interpret_nvprofile_result(Some(3), "nothing to set\n", ""),
            ShaderHeapStatus::NotApplicable
        );
        assert_eq!(
            interpret_nvprofile_result(Some(1), "", "Access denied\n"),
            ShaderHeapStatus::Unknown {
                reason: "Access denied".to_owned()
            }
        );
    }

    #[test]
    fn quotes_powershell_paths_with_spaces_apostrophes_and_smart_quotes() {
        let cmd = format_ps_command(Path::new(
            "C:\\Users\\O'Neil \u{2019}s $(calc)\\bin\\runtime\\larp.exe",
        ));
        assert_eq!(
            cmd,
            "& 'C:\\Users\\O''Neil \u{2019}\u{2019}s $(calc)\\bin\\runtime\\larp.exe' nvprofile"
        );
    }
}
