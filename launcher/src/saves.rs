// SPDX-License-Identifier: GPL-3.0-or-later

//! Save transfer, backup, and custom-folder management:
//! - Smart multi-level save import from any other build (`data`, `<TITLE_ID>`, `saves`,
//!   XUID folder, container folder, or exported backup), with automatic pre-import backup.
//! - Portable save export (`GTA6-Saves-<timestamp>\<TITLE_ID>\saves\...`).
//! - Custom `LARP_DATA_DIR` normalization & write-access probing.
//! - Companion `<saveDir>\Manage-Saves.ps1` script for one-click import/export when
//!   Windows AppContainer restricts direct access to external folders.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};

use crate::context::LaunchEnv;
use crate::ini::write_atomic_bytes;
use crate::nvheap::escape_ps_single_quoted;

const DEFAULT_XUID_DIR: &str = "0009000000000001";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SaveSummary {
    pub files: usize,
    pub bytes: u64,
    pub containers: usize,
    pub has_settings_xml: bool,
}

#[derive(Debug, Clone)]
pub struct ImportReport {
    pub files_copied: usize,
    pub bytes_copied: u64,
    pub copied_settings_xml: bool,
    pub backup_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct ExportReport {
    pub dest_dir: PathBuf,
    pub files_copied: usize,
    pub bytes_copied: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SourceLayout {
    /// Copy contents of `saves_dir` directly into `<title_data_dir>\saves`.
    SavesRoot {
        saves_dir: PathBuf,
        settings_xml: Option<PathBuf>,
    },
    /// Copy contents of `xuid_dir` into `<title_data_dir>\saves\<xuid_name>`.
    XuidDir {
        xuid_dir: PathBuf,
        xuid_name: String,
    },
    /// Copy container folders/files inside `container_dir` into
    /// `<title_data_dir>\saves\0009000000000001\00000000-0000-0000-0000-0000<title_id_lower>`.
    ContainerDir { container_dir: PathBuf },
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn default_guid_for_title(title_id: &str) -> String {
    let tid = title_id.trim().to_ascii_lowercase();
    if tid.len() == 8 && tid.bytes().all(|b| b.is_ascii_hexdigit()) {
        format!("00000000-0000-0000-0000-0000{tid}")
    } else {
        "00000000-0000-0000-0000-00007952987a".to_owned()
    }
}

fn is_hex_str(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_guid_str(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 36
        && b[8] == b'-'
        && b[13] == b'-'
        && b[18] == b'-'
        && b[23] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, &c)| matches!(i, 8 | 13 | 18 | 23) || c.is_ascii_hexdigit())
}

fn dir_has_any_file(dir: &Path) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            if let Ok(ft) = entry.file_type() {
                if ft.is_file() {
                    return true;
                }
                if ft.is_dir() {
                    stack.push(entry.path());
                }
            }
        }
    }
    false
}

fn count_dir_files(dir: &Path) -> (usize, u64) {
    let mut files = 0usize;
    let mut bytes = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_dir() {
                    stack.push(entry.path());
                } else if meta.is_file() {
                    files += 1;
                    bytes = bytes.saturating_add(meta.len());
                }
            }
        }
    }
    (files, bytes)
}

fn has_container_entries(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.contains('~')
            || s.eq_ignore_ascii_case("containers.index")
            || s.starts_with("SARC")
            || s.starts_with("Player")
            || s.starts_with("SettingsProfile")
        {
            return true;
        }
    }
    false
}

fn has_guid_subdir(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|e| {
        e.file_type().map(|t| t.is_dir()).unwrap_or(false)
            && is_guid_str(&e.file_name().to_string_lossy())
    })
}

fn has_xuid_subdir(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|e| {
        e.file_type().map(|t| t.is_dir()).unwrap_or(false)
            && is_hex_str(&e.file_name().to_string_lossy(), 16)
    })
}

fn settings_xml_under_title(title_dir: &Path) -> Option<PathBuf> {
    let p = title_dir
        .join("storage")
        .join("settings")
        .join("settings.xml");
    p.is_file().then_some(p)
}

fn find_title_dir_case_insensitive(parent: &Path, title_id: &str) -> Option<PathBuf> {
    let direct = parent.join(title_id);
    if direct.is_dir() {
        return Some(direct);
    }
    let rd = fs::read_dir(parent).ok()?;
    for entry in rd.flatten() {
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
            && entry.file_name().to_string_lossy().eq_ignore_ascii_case(title_id)
        {
            return Some(entry.path());
        }
    }
    None
}

/// Summarizes saves currently stored in `<title_data_dir>`.
pub fn summarize_saves(title_data_dir: &Path) -> SaveSummary {
    let saves_dir = title_data_dir.join("saves");
    let (files, bytes) = count_dir_files(&saves_dir);
    let mut containers = 0usize;
    if let Ok(xuids) = fs::read_dir(&saves_dir) {
        for xuid in xuids.flatten() {
            if !xuid.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                continue;
            }
            if let Ok(guids) = fs::read_dir(xuid.path()) {
                for guid in guids.flatten() {
                    if !guid.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        continue;
                    }
                    if let Ok(slots) = fs::read_dir(guid.path()) {
                        for slot in slots.flatten() {
                            if slot.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                                containers += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    SaveSummary {
        files,
        bytes,
        containers,
        has_settings_xml: settings_xml_under_title(title_data_dir).is_some(),
    }
}

fn detect_save_source(folder: &Path, title_id: &str) -> Result<SourceLayout> {
    // 1. `<folder>\data\<TITLE_ID>\saves` (entire DODGED saveDir or standalone user-data folder)
    let data_sub = folder.join("data");
    if data_sub.is_dir() {
        if let Some(tdir) = find_title_dir_case_insensitive(&data_sub, title_id) {
            let sdir = tdir.join("saves");
            if sdir.is_dir() && dir_has_any_file(&sdir) {
                return Ok(SourceLayout::SavesRoot {
                    saves_dir: sdir,
                    settings_xml: settings_xml_under_title(&tdir),
                });
            }
        }
    }

    // 2. `<folder>\<TITLE_ID>\saves` (standard `data` root or exported `GTA6-Saves-*` folder)
    if let Some(tdir) = find_title_dir_case_insensitive(folder, title_id) {
        let sdir = tdir.join("saves");
        if sdir.is_dir() && dir_has_any_file(&sdir) {
            return Ok(SourceLayout::SavesRoot {
                saves_dir: sdir,
                settings_xml: settings_xml_under_title(&tdir),
            });
        }
    }

    // 3. `<folder>\saves` (picked `<TITLE_ID>` directly)
    let direct_saves = folder.join("saves");
    if direct_saves.is_dir() && dir_has_any_file(&direct_saves) {
        return Ok(SourceLayout::SavesRoot {
            saves_dir: direct_saves,
            settings_xml: settings_xml_under_title(folder),
        });
    }

    // 4. `<folder>\<16-hex XUID>\...` (picked `saves` directory directly)
    if has_xuid_subdir(folder) && dir_has_any_file(folder) {
        let parent_settings = folder.parent().and_then(settings_xml_under_title);
        return Ok(SourceLayout::SavesRoot {
            saves_dir: folder.to_path_buf(),
            settings_xml: parent_settings,
        });
    }

    // 5. `<folder>\<GUID>\...` (picked `0009000000000001` XUID folder directly)
    if has_guid_subdir(folder) && dir_has_any_file(folder) {
        let xuid_name = folder
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| is_hex_str(s, 16))
            .unwrap_or(DEFAULT_XUID_DIR)
            .to_owned();
        return Ok(SourceLayout::XuidDir {
            xuid_dir: folder.to_path_buf(),
            xuid_name,
        });
    }

    // 6. `<folder>\Player~...` / `SARC...` (picked the GUID save container folder directly)
    if has_container_entries(folder) && dir_has_any_file(folder) {
        return Ok(SourceLayout::ContainerDir {
            container_dir: folder.to_path_buf(),
        });
    }

    // 7. Fallback: single 8-hex TitleId folder inside `<folder>` (e.g. different casing / unknown TitleId)
    if let Ok(rd) = fs::read_dir(folder) {
        for entry in rd.flatten() {
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
                && is_hex_str(&entry.file_name().to_string_lossy(), 8)
            {
                let sdir = entry.path().join("saves");
                if sdir.is_dir() && dir_has_any_file(&sdir) {
                    return Ok(SourceLayout::SavesRoot {
                        saves_dir: sdir,
                        settings_xml: settings_xml_under_title(&entry.path()),
                    });
                }
            }
        }
    }

    bail!(
        "No save files were found inside:\n{}\n\n\
         Select a folder from another build (for example: 'data', '{title_id}', 'saves', or an exported backup folder).",
        folder.display()
    );
}

fn copy_tree(src: &Path, dst: &Path) -> io::Result<(usize, u64)> {
    fs::create_dir_all(dst)?;
    let mut files = 0usize;
    let mut bytes = 0u64;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        let ft = entry.file_type()?;
        if ft.is_dir() {
            let (f, b) = copy_tree(&src_path, &dst_path)?;
            files += f;
            bytes = bytes.saturating_add(b);
        } else if ft.is_file() {
            let n = fs::copy(&src_path, &dst_path)?;
            files += 1;
            bytes = bytes.saturating_add(n);
        }
    }
    Ok((files, bytes))
}

fn paths_refer_to_same_dir(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn format_sandbox_blocked_msg(action: &str, folder: &Path, env: &LaunchEnv) -> String {
    let script = env.save_dir.join("Manage-Saves.ps1");
    let active_saves = env.title_data_dir.join("saves");
    format!(
        "Windows AppContainer sandbox blocked {action} for:\n{}\n\n\
         For security, the DODGED sandbox only allows direct access inside the game's save folder.\n\n\
         Two easy ways to transfer your saves:\n\
         1. Run the ready-made helper script in PowerShell (outside the sandbox):\n   {}\n\
         2. Or copy your 'saves' folder manually in Windows Explorer to/from:\n   {}",
        folder.display(),
        script.display(),
        active_saves.display()
    )
}

/// Imports saves from `source_folder` (any supported build/backup layout) into the active
/// `<title_data_dir>\saves`, automatically backing up existing saves first.
pub fn import_saves(source_folder: &Path, env: &LaunchEnv) -> Result<ImportReport> {
    if let Err(err) = fs::read_dir(source_folder) {
        if err.kind() == io::ErrorKind::PermissionDenied && env.in_appcontainer {
            let _ = ensure_manage_saves_script(env);
            bail!("{}", format_sandbox_blocked_msg("reading", source_folder, env));
        }
        return Err(err).with_context(|| {
            format!("Cannot read source folder {}", source_folder.display())
        });
    }

    let layout = detect_save_source(source_folder, &env.title_id)?;
    let dest_saves = env.title_data_dir.join("saves");

    let src_root = match &layout {
        SourceLayout::SavesRoot { saves_dir, .. } => saves_dir.as_path(),
        SourceLayout::XuidDir { xuid_dir, .. } => xuid_dir.as_path(),
        SourceLayout::ContainerDir { container_dir } => container_dir.as_path(),
    };
    if paths_refer_to_same_dir(src_root, &dest_saves)
        || paths_refer_to_same_dir(source_folder, &env.title_data_dir)
    {
        bail!("The selected folder is already the active saves folder.");
    }

    // Safety backup of current saves before overwriting.
    let backup_dir = if dest_saves.is_dir() && dir_has_any_file(&dest_saves) {
        let bdir = env
            .save_dir
            .join("backups")
            .join(format!("saves-before-import-{}", unix_timestamp()));
        copy_tree(&dest_saves, &bdir.join("saves"))
            .with_context(|| format!("Failed to back up current saves to {}", bdir.display()))?;
        if let Some(cur_xml) = settings_xml_under_title(&env.title_data_dir) {
            let dst_xml = bdir.join("storage").join("settings").join("settings.xml");
            if let Some(p) = dst_xml.parent() {
                let _ = fs::create_dir_all(p);
            }
            let _ = fs::copy(&cur_xml, &dst_xml);
        }
        Some(bdir)
    } else {
        None
    };

    let (files_copied, mut bytes_copied, settings_xml) = match layout {
        SourceLayout::SavesRoot {
            saves_dir,
            settings_xml,
        } => {
            let (f, b) = copy_tree(&saves_dir, &dest_saves).with_context(|| {
                format!(
                    "Failed to copy saves from {} to {}",
                    saves_dir.display(),
                    dest_saves.display()
                )
            })?;
            (f, b, settings_xml)
        }
        SourceLayout::XuidDir {
            xuid_dir,
            xuid_name,
        } => {
            let target = dest_saves.join(xuid_name);
            let (f, b) = copy_tree(&xuid_dir, &target).with_context(|| {
                format!(
                    "Failed to copy saves from {} to {}",
                    xuid_dir.display(),
                    target.display()
                )
            })?;
            (f, b, None)
        }
        SourceLayout::ContainerDir { container_dir } => {
            let target = dest_saves
                .join(DEFAULT_XUID_DIR)
                .join(default_guid_for_title(&env.title_id));
            let (f, b) = copy_tree(&container_dir, &target).with_context(|| {
                format!(
                    "Failed to copy saves from {} to {}",
                    container_dir.display(),
                    target.display()
                )
            })?;
            (f, b, None)
        }
    };

    let mut copied_settings_xml = false;
    if let Some(src_xml) = settings_xml {
        let dst_xml = env
            .title_data_dir
            .join("storage")
            .join("settings")
            .join("settings.xml");
        if let Some(p) = dst_xml.parent() {
            let _ = fs::create_dir_all(p);
        }
        if let Ok(n) = fs::copy(&src_xml, &dst_xml) {
            copied_settings_xml = true;
            bytes_copied = bytes_copied.saturating_add(n);
        }
    }

    Ok(ImportReport {
        files_copied,
        bytes_copied,
        copied_settings_xml,
        backup_dir,
    })
}

/// Exports the active `<title_data_dir>\saves` (and `storage\settings\settings.xml` if present)
/// into `<dest_parent>\GTA6-Saves-<timestamp>\<TITLE_ID>\...`.
pub fn export_saves(dest_parent: &Path, env: &LaunchEnv) -> Result<ExportReport> {
    let src_saves = env.title_data_dir.join("saves");
    if !src_saves.is_dir() || !dir_has_any_file(&src_saves) {
        bail!(
            "No saves exist yet in:\n{}\n\nPlay the game and save once before exporting.",
            src_saves.display()
        );
    }

    let dest_root = dest_parent.join(format!("GTA6-Saves-{}", unix_timestamp()));
    let dest_title = dest_root.join(&env.title_id);
    if let Err(err) = fs::create_dir_all(&dest_title) {
        if err.kind() == io::ErrorKind::PermissionDenied && env.in_appcontainer {
            let _ = ensure_manage_saves_script(env);
            bail!("{}", format_sandbox_blocked_msg("writing", dest_parent, env));
        }
        return Err(err).with_context(|| {
            format!("Cannot write to destination folder {}", dest_parent.display())
        });
    }

    let (mut files_copied, mut bytes_copied) =
        copy_tree(&src_saves, &dest_title.join("saves")).with_context(|| {
            format!(
                "Failed to export saves to {}",
                dest_title.join("saves").display()
            )
        })?;

    if let Some(src_xml) = settings_xml_under_title(&env.title_data_dir) {
        let dst_xml = dest_title
            .join("storage")
            .join("settings")
            .join("settings.xml");
        if let Some(p) = dst_xml.parent() {
            let _ = fs::create_dir_all(p);
        }
        if let Ok(n) = fs::copy(&src_xml, &dst_xml) {
            files_copied += 1;
            bytes_copied = bytes_copied.saturating_add(n);
        }
    }

    let readme = format!(
        "Grand Theft Auto VI — Exported Saves\r\n\
         TitleId: {}\r\n\
         Source: {}\r\n\r\n\
         To import into any build:\r\n\
         - Click 'Import Saves...' in the launcher and select this folder, OR\r\n\
         - Copy the '{}' subfolder into the target build's data directory.\r\n",
        env.title_id,
        env.title_data_dir.display(),
        env.title_id
    );
    let _ = fs::write(dest_root.join("README.txt"), readme);

    Ok(ExportReport {
        dest_dir: dest_root,
        files_copied,
        bytes_copied,
    })
}

/// Normalizes a user-chosen custom saves directory into a valid `LARP_DATA_DIR`
/// (the parent folder of `<TITLE_ID>`) and verifies read+write access.
pub fn resolve_and_probe_custom_data_dir(
    chosen: &Path,
    env: &LaunchEnv,
) -> Result<PathBuf> {
    let tid = &env.title_id;
    let name_str = chosen
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();

    let resolved = if name_str.eq_ignore_ascii_case("saves") {
        // User selected `<data>\<TITLE_ID>\saves`
        let parent = chosen.parent();
        let parent_is_tid = parent
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().eq_ignore_ascii_case(tid))
            .unwrap_or(false);
        if parent_is_tid {
            parent.and_then(|p| p.parent()).unwrap_or(chosen).to_path_buf()
        } else {
            bail!(
                "You selected a 'saves' folder directly without a '{tid}' parent folder.\n\n\
                 Use \"Import Saves...\" to copy those saves into your game, or select the parent 'data' folder."
            );
        }
    } else if name_str.eq_ignore_ascii_case(tid) {
        // User selected `<data>\<TITLE_ID>`
        chosen
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(chosen)
            .to_path_buf()
    } else if chosen.join("data").join(tid).is_dir() {
        // User selected `<saveDir>` containing `data\<TITLE_ID>`
        chosen.join("data")
    } else if find_title_dir_case_insensitive(chosen, tid).is_some() {
        // User selected `<data>` containing `<TITLE_ID>`
        chosen.to_path_buf()
    } else if chosen.join("saves").is_dir() || has_xuid_subdir(chosen) || has_container_entries(chosen) {
        bail!(
            "This folder contains save files directly instead of a '{tid}' subfolder.\n\n\
             Use \"Import Saves...\" to transfer these saves safely into your game."
        );
    } else {
        // New or empty folder — runtime will store saves in `<chosen>\<TITLE_ID>\saves`.
        chosen.to_path_buf()
    };

    let probe_dir = resolved.join(tid);
    if let Err(err) = fs::create_dir_all(&probe_dir) {
        if err.kind() == io::ErrorKind::PermissionDenied && env.in_appcontainer {
            let _ = ensure_manage_saves_script(env);
            bail!(
                "{}",
                format_sandbox_blocked_msg("writing", &resolved, env)
            );
        }
        return Err(err).with_context(|| {
            format!("Cannot create save directory {}", probe_dir.display())
        });
    }

    let probe_file = probe_dir.join(format!(".launcher_write_probe_{}.tmp", std::process::id()));
    match fs::write(&probe_file, b"ok") {
        Ok(()) => {
            let _ = fs::remove_file(&probe_file);
        }
        Err(err) if err.kind() == io::ErrorKind::PermissionDenied && env.in_appcontainer => {
            let _ = ensure_manage_saves_script(env);
            bail!(
                "{}",
                format_sandbox_blocked_msg("writing", &resolved, env)
            );
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!("Folder is not writable: {}", probe_dir.display())
            });
        }
    }

    Ok(resolved)
}

/// Writes `<saveDir>\Manage-Saves.ps1` so players inside Windows AppContainer always have
/// a clean one-click Import / Export / Open-Folder tool outside the sandbox.
pub fn ensure_manage_saves_script(env: &LaunchEnv) -> Option<PathBuf> {
    let script_path = env.save_dir.join("Manage-Saves.ps1");
    let active_title_dir = escape_ps_single_quoted(&env.title_data_dir.display().to_string());
    let backups_dir = escape_ps_single_quoted(&env.save_dir.join("backups").display().to_string());
    let title_id = escape_ps_single_quoted(&env.title_id);
    let default_guid = escape_ps_single_quoted(&default_guid_for_title(&env.title_id));

    let body = format!(
        "# Grand Theft Auto VI — Save Transfer Helper (Import / Export)\r\n\
         # Run in PowerShell (outside the DODGED sandbox) to move saves between builds.\r\n\
         $ErrorActionPreference = 'Stop'\r\n\
         Add-Type -AssemblyName System.Windows.Forms\r\n\
         \r\n\
         $TitleId = '{title_id}'\r\n\
         $ActiveTitleDir = '{active_title_dir}'\r\n\
         $ActiveSavesDir = Join-Path $ActiveTitleDir 'saves'\r\n\
         $BackupsRoot = '{backups_dir}'\r\n\
         $DefaultGuid = '{default_guid}'\r\n\
         \r\n\
         function Pick-Folder([string]$Title) {{\r\n\
             $dlg = New-Object System.Windows.Forms.FolderBrowserDialog\r\n\
             $dlg.Description = $Title\r\n\
             $dlg.ShowNewFolderButton = $true\r\n\
             if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ return $dlg.SelectedPath }}\r\n\
             return $null\r\n\
         }}\r\n\
         \r\n\
         function Copy-DirContents([string]$Src, [string]$Dst) {{\r\n\
             New-Item -ItemType Directory -Force -Path $Dst | Out-Null\r\n\
             Copy-Item -Path (Join-Path $Src '*') -Destination $Dst -Recurse -Force\r\n\
         }}\r\n\
         \r\n\
         Write-Host ''\r\n\
         Write-Host '=== Grand Theft Auto VI — Save Manager ===' -ForegroundColor Cyan\r\n\
         Write-Host \"Active saves folder: $ActiveSavesDir\"\r\n\
         Write-Host ''\r\n\
         Write-Host '  [1] Import saves from another build / backup folder'\r\n\
         Write-Host '  [2] Export current saves to a backup folder'\r\n\
         Write-Host '  [3] Open active saves folder in Explorer'\r\n\
         Write-Host '  [Q] Quit'\r\n\
         Write-Host ''\r\n\
         $choice = (Read-Host 'Choose an action (1/2/3/Q)').Trim().ToUpperInvariant()\r\n\
         \r\n\
         if ($choice -eq '1') {{\r\n\
             $src = Pick-Folder 'Select folder containing saves from another build (data, 7952987A, saves, or backup)'\r\n\
             if (-not $src) {{ Write-Host 'Cancelled.'; exit 0 }}\r\n\
             $srcSaves = $null; $copyMode = 'saves'; $srcXml = $null\r\n\
             if (Test-Path (Join-Path $src \"data\\$TitleId\\saves\")) {{\r\n\
                 $srcSaves = Join-Path $src \"data\\$TitleId\\saves\"\r\n\
                 $candXml = Join-Path $src \"data\\$TitleId\\storage\\settings\\settings.xml\"\r\n\
                 if (Test-Path $candXml) {{ $srcXml = $candXml }}\r\n\
             }} elseif (Test-Path (Join-Path $src \"$TitleId\\saves\")) {{\r\n\
                 $srcSaves = Join-Path $src \"$TitleId\\saves\"\r\n\
                 $candXml = Join-Path $src \"$TitleId\\storage\\settings\\settings.xml\"\r\n\
                 if (Test-Path $candXml) {{ $srcXml = $candXml }}\r\n\
             }} elseif (Test-Path (Join-Path $src 'saves')) {{\r\n\
                 $srcSaves = Join-Path $src 'saves'\r\n\
                 $candXml = Join-Path $src 'storage\\settings\\settings.xml'\r\n\
                 if (Test-Path $candXml) {{ $srcXml = $candXml }}\r\n\
             }} elseif (Get-ChildItem -LiteralPath $src -Directory | Where-Object {{ $_.Name -match '^[0-9a-fA-F]{{16}}$' }}) {{\r\n\
                 $srcSaves = $src\r\n\
             }} elseif (Get-ChildItem -LiteralPath $src -Directory | Where-Object {{ $_.Name -match '^[0-9a-fA-F]{{8}}-' }}) {{\r\n\
                 $srcSaves = $src; $copyMode = 'xuid'\r\n\
             }} elseif (Get-ChildItem -LiteralPath $src | Where-Object {{ $_.Name -like '*~*' -or $_.Name -like 'SARC*' }}) {{\r\n\
                 $srcSaves = $src; $copyMode = 'container'\r\n\
             }} else {{\r\n\
                 Write-Error \"No save files found inside: $src\"\r\n\
                 exit 1\r\n\
             }}\r\n\
             if ((Test-Path $ActiveSavesDir) -and (Get-ChildItem -LiteralPath $ActiveSavesDir -Recurse -File | Select-Object -First 1)) {{\r\n\
                 $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'\r\n\
                 $backup = Join-Path $BackupsRoot \"saves-before-import-$stamp\"\r\n\
                 Copy-DirContents $ActiveSavesDir (Join-Path $backup 'saves')\r\n\
                 Write-Host \"Backed up existing saves to: $backup\" -ForegroundColor Yellow\r\n\
             }}\r\n\
             if ($copyMode -eq 'saves') {{\r\n\
                 Copy-DirContents $srcSaves $ActiveSavesDir\r\n\
             }} elseif ($copyMode -eq 'xuid') {{\r\n\
                 $xuid = Split-Path -Leaf $srcSaves\r\n\
                 Copy-DirContents $srcSaves (Join-Path $ActiveSavesDir $xuid)\r\n\
             }} else {{\r\n\
                 $dst = Join-Path (Join-Path $ActiveSavesDir '0009000000000001') $DefaultGuid\r\n\
                 Copy-DirContents $srcSaves $dst\r\n\
             }}\r\n\
             if ($srcXml) {{\r\n\
                 $dstXmlDir = Join-Path $ActiveTitleDir 'storage\\settings'\r\n\
                 New-Item -ItemType Directory -Force -Path $dstXmlDir | Out-Null\r\n\
                 Copy-Item -LiteralPath $srcXml -Destination (Join-Path $dstXmlDir 'settings.xml') -Force\r\n\
             }}\r\n\
             Write-Host \"Done! Saves imported into: $ActiveSavesDir\" -ForegroundColor Green\r\n\
         }} elseif ($choice -eq '2') {{\r\n\
             if (-not (Test-Path $ActiveSavesDir)) {{ Write-Error 'No active saves found yet.'; exit 1 }}\r\n\
             $dstParent = Pick-Folder 'Select destination folder for exported saves'\r\n\
             if (-not $dstParent) {{ Write-Host 'Cancelled.'; exit 0 }}\r\n\
             $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'\r\n\
             $out = Join-Path $dstParent \"GTA6-Saves-$stamp\\$TitleId\"\r\n\
             Copy-DirContents $ActiveSavesDir (Join-Path $out 'saves')\r\n\
             $curXml = Join-Path $ActiveTitleDir 'storage\\settings\\settings.xml'\r\n\
             if (Test-Path $curXml) {{\r\n\
                 New-Item -ItemType Directory -Force -Path (Join-Path $out 'storage\\settings') | Out-Null\r\n\
                 Copy-Item -LiteralPath $curXml -Destination (Join-Path $out 'storage\\settings\\settings.xml') -Force\r\n\
             }}\r\n\
             Write-Host \"Done! Exported saves to: $out\" -ForegroundColor Green\r\n\
         }} elseif ($choice -eq '3') {{\r\n\
             New-Item -ItemType Directory -Force -Path $ActiveSavesDir | Out-Null\r\n\
             Start-Process explorer.exe $ActiveSavesDir\r\n\
         }}\r\n"
    );

    if write_atomic_bytes(&script_path, body.as_bytes()).is_ok() {
        Some(script_path)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_env(root: &Path) -> LaunchEnv {
        let save_dir = root.join("dodged_save");
        let data_dir = save_dir.join("data");
        let title_data_dir = data_dir.join("7952987A");
        let cache = save_dir.join("cache");
        LaunchEnv {
            app_dir: root.join("app"),
            dep_dir: root.join("game"),
            game_dir: root.join("game"),
            title_exe: root.join("game").join("game_scarlett_master.exe"),
            title_id: "7952987A".to_owned(),
            save_dir,
            default_data_dir: data_dir.clone(),
            data_dir,
            title_data_dir: title_data_dir.clone(),
            cache_dir: cache.join("runtime"),
            shader_cache_dir: cache.join("shaders"),
            dstorage_cache_dir: cache.join("dstorage"),
            bindings_ini: title_data_dir.join("bindings.ini"),
            logs_dir: root.join("dodged_save").join("logs"),
            clipboard_allowed: true,
            in_appcontainer: false,
            force_no_ui: true,
        }
    }

    fn seed_sample_build(base: &Path) {
        let slot = base
            .join("data")
            .join("7952987A")
            .join("saves")
            .join("0009000000000001")
            .join("00000000-0000-0000-0000-00007952987a")
            .join("SARC0015~f3ad35e1a05a7da0");
        fs::create_dir_all(&slot).unwrap();
        fs::write(slot.join("save.dat"), b"hello-save-data").unwrap();
        let xml_dir = base.join("data").join("7952987A").join("storage").join("settings");
        fs::create_dir_all(&xml_dir).unwrap();
        fs::write(xml_dir.join("settings.xml"), b"<settings/>").unwrap();
    }

    #[test]
    fn import_works_from_every_nesting_level_and_backs_up_existing() {
        let root = std::env::temp_dir().join(format!("dodged_saves_levels_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let src_build = root.join("other_build");
        seed_sample_build(&src_build);

        let levels = [
            src_build.clone(),
            src_build.join("data"),
            src_build.join("data").join("7952987A"),
            src_build.join("data").join("7952987A").join("saves"),
            src_build
                .join("data")
                .join("7952987A")
                .join("saves")
                .join("0009000000000001"),
            src_build
                .join("data")
                .join("7952987A")
                .join("saves")
                .join("0009000000000001")
                .join("00000000-0000-0000-0000-00007952987a"),
        ];

        for (i, src) in levels.iter().enumerate() {
            let env = test_env(&root.join(format!("case_{i}")));
            // Pre-populate an existing save to verify automatic backup.
            let existing = env
                .title_data_dir
                .join("saves")
                .join("0009000000000001")
                .join("00000000-0000-0000-0000-00007952987a")
                .join("Player~old");
            fs::create_dir_all(&existing).unwrap();
            fs::write(existing.join("old.bin"), b"old").unwrap();

            let rep = import_saves(src, &env).unwrap();
            assert_eq!(rep.files_copied, 1);
            assert!(rep.backup_dir.as_ref().unwrap().join("saves").is_dir());
            let imported = env
                .title_data_dir
                .join("saves")
                .join("0009000000000001")
                .join("00000000-0000-0000-0000-00007952987a")
                .join("SARC0015~f3ad35e1a05a7da0")
                .join("save.dat");
            assert_eq!(fs::read(&imported).unwrap(), b"hello-save-data");
            let summary = summarize_saves(&env.title_data_dir);
            assert_eq!(summary.containers, 2);
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn export_and_reimport_round_trip() {
        let root = std::env::temp_dir().join(format!("dodged_saves_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let env_a = test_env(&root.join("a"));
        seed_sample_build(&env_a.save_dir);

        let exp_root = root.join("exports");
        let exp = export_saves(&exp_root, &env_a).unwrap();
        assert!(exp.dest_dir.join("7952987A").join("saves").is_dir());
        assert!(exp.dest_dir.join("README.txt").is_file());

        let env_b = test_env(&root.join("b"));
        let imp = import_saves(&exp.dest_dir, &env_b).unwrap();
        assert_eq!(imp.files_copied, 1);
        assert!(imp.copied_settings_xml);
        assert!(imp.backup_dir.is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn custom_data_dir_normalization_handles_title_and_saves_levels() {
        let root = std::env::temp_dir().join(format!("dodged_saves_dir_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let env = test_env(&root.join("app"));
        let other = root.join("ext");
        seed_sample_build(&other);

        // Picking `ext/data/7952987A` resolves to `ext/data`.
        let r1 = resolve_and_probe_custom_data_dir(&other.join("data").join("7952987A"), &env)
            .unwrap();
        assert_eq!(r1, other.join("data"));

        // Picking `ext/data/7952987A/saves` also resolves to `ext/data`.
        let r2 = resolve_and_probe_custom_data_dir(
            &other.join("data").join("7952987A").join("saves"),
            &env,
        )
        .unwrap();
        assert_eq!(r2, other.join("data"));

        // Picking `ext` (contains `data/7952987A`) resolves to `ext/data`.
        let r3 = resolve_and_probe_custom_data_dir(&other, &env).unwrap();
        assert_eq!(r3, other.join("data"));

        // Picking a brand-new empty folder resolves to that folder itself.
        let fresh = root.join("fresh_saves");
        fs::create_dir_all(&fresh).unwrap();
        let r4 = resolve_and_probe_custom_data_dir(&fresh, &env).unwrap();
        assert_eq!(r4, fresh);

        let _ = fs::remove_dir_all(&root);
    }
}
