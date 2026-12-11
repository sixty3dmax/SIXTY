// SPDX-License-Identifier: GPL-3.0-or-later

//! DODGED `LaunchContext` (schema 1) parsing, AppContainer detection,
//! and game files (`GTADATA` or user-linked local folder) executable discovery.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::Security::{GetTokenInformation, TokenIsAppContainer, TOKEN_QUERY};
use windows_sys::Win32::Storage::FileSystem::{GetFileType, FILE_TYPE_PIPE};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

use crate::ini::decode_text;

/// Published TON mainnet (Rev 15) GameKey of the `GTADATA` (`deps/1`) package.
pub const GTADATA_GAME_KEY: &str =
    "6148d3a24cb0c0e6e2c53c1d55271734d9122cff0eabc19635f331e0f2cf6ca8";

/// Direct DODGED deep link to the `GTADATA` (`deps/1`) data package on TON mainnet (-239).
pub const GTADATA_DODGED_LINK: &str =
    "dodged://-239/6148d3a24cb0c0e6e2c53c1d55271734d9122cff0eabc19635f331e0f2cf6ca8";

/// Fallback TitleId when `MicrosoftGame.config` is missing.
pub const FALLBACK_TITLE_ID: &str = "00000000";

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
pub struct RawLaunchContext {
    pub schema: u32,
    #[serde(default)]
    pub game: Option<RawGame>,
    #[serde(default)]
    pub permissions: RawPermissions,
    #[serde(default)]
    pub deps: Vec<RawDep>,
    pub save_dir: PathBuf,
    #[serde(default)]
    pub sdk: Option<RawSdk>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
pub struct RawGame {
    #[serde(default)]
    pub network: i32,
    #[serde(default)]
    pub game_key: String,
    #[serde(default)]
    pub release_id: u32,
}

#[derive(Debug, Default, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
pub struct RawPermissions {
    #[serde(default)]
    pub internet: bool,
    #[serde(default)]
    pub lan: bool,
    #[serde(default)]
    pub clipboard: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawDep {
    pub game_key: String,
    pub dir: PathBuf,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawSdk {
    pub read: u64,
    pub write: u64,
}

/// Resolved runtime environment for the launcher.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct LaunchEnv {
    /// Directory containing `launcher.exe` and `bin\`.
    pub app_dir: PathBuf,
    /// Root directory of mounted game files dependency (read-only: `GTADATA` or user's local folder).
    /// May be empty until the user selects a folder via "Browse..." in the launcher UI.
    pub dep_dir: PathBuf,
    /// Directory holding `game_scarlett_master.exe` (may equal `dep_dir` or be a subfolder).
    pub game_dir: PathBuf,
    /// Full path to `game_scarlett_master.exe` (or `<Executable>` from `MicrosoftGame.config`).
    pub title_exe: PathBuf,
    /// Uppercase 8-hex TitleId from `MicrosoftGame.config` (or `00000000` if absent).
    pub title_id: String,
    /// Persistent writable DODGED `saveDir`.
    pub save_dir: PathBuf,
    /// Default `LARP_DATA_DIR` (`<saveDir>\data`), used when resetting custom saves folder.
    pub default_data_dir: PathBuf,
    /// Active `LARP_DATA_DIR` (defaults to `<saveDir>\data`, or user-chosen custom folder).
    pub data_dir: PathBuf,
    /// `<saveDir>\data\<TITLE_ID>`.
    pub title_data_dir: PathBuf,
    /// `LARP_CACHE_DIR` (`AC\runtime-cache` in AppContainer for `images/` FILE_EXECUTE; `<saveDir>\cache\runtime` standalone).
    pub cache_dir: PathBuf,
    /// `LARP_SHADER_CACHE_DIR` = `<saveDir>\cache\shaders` (holds shaders + compiled pipelines).
    pub shader_cache_dir: PathBuf,
    /// `LARP_DSTORAGE_CACHE_DIR` = `<saveDir>\cache\dstorage`.
    pub dstorage_cache_dir: PathBuf,
    /// `LARP_MNK_BINDINGS` = `<saveDir>\data\<TITLE_ID>\bindings.ini`.
    pub bindings_ini: PathBuf,
    /// `<saveDir>\logs`.
    pub logs_dir: PathBuf,
    /// Whether DODGED granted clipboard access (`permissions.clipboard`).
    pub clipboard_allowed: bool,
    /// Whether running inside a Windows AppContainer token.
    pub in_appcontainer: bool,
    /// Whether `--no-ui` CLI flag was passed (for headless/automated tests).
    pub force_no_ui: bool,
}

impl LaunchEnv {
    /// Returns `true` if a valid game executable has been located.
    pub fn has_valid_game(&self) -> bool {
        self.title_exe.is_file()
    }

    /// Returns `true` if a custom saves/data folder override is currently active.
    pub fn uses_custom_data_dir(&self) -> bool {
        self.data_dir != self.default_data_dir
    }

    /// Switches active `LARP_DATA_DIR` to `new_data_dir` and updates `title_data_dir`/`bindings_ini`.
    pub fn apply_custom_data_dir(&mut self, new_data_dir: PathBuf) {
        self.data_dir = new_data_dir;
        self.title_data_dir = self.data_dir.join(&self.title_id);
        self.bindings_ini = self.title_data_dir.join("bindings.ini");
    }

    /// Restores active `LARP_DATA_DIR` back to `<saveDir>\data`.
    pub fn reset_default_data_dir(&mut self) {
        self.data_dir = self.default_data_dir.clone();
        self.title_data_dir = self.data_dir.join(&self.title_id);
        self.bindings_ini = self.title_data_dir.join("bindings.ini");
    }

    /// Validates `folder`, locates `game_scarlett_master.exe` (up to depth 3), and updates
    /// `dep_dir`, `game_dir`, `title_exe`, `title_id`, `title_data_dir`, and `bindings_ini`.
    pub fn apply_game_folder(&mut self, folder: &Path) -> Result<()> {
        match fs::read_dir(folder) {
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied && self.in_appcontainer => {
                bail!(
                    "Windows AppContainer blocked reading:\n{}\n\n\
                     Inside the DODGED sandbox, Windows only allows reading folders explicitly granted by DODGED.\n\
                     Click \"Choose local folder\" on this game's page in DODGED to grant read-only access to this folder.",
                    folder.display()
                );
            }
            Err(err) => {
                bail!(
                    "Cannot open folder {}:\n{err}",
                    folder.display()
                );
            }
        }
        let (title_exe, title_id) = find_title_executable(folder).with_context(|| {
            format!(
                "game_scarlett_master.exe was not found inside:\n{}\n\n\
                 Please select the folder that contains the game files.",
                folder.display()
            )
        })?;
        self.dep_dir = folder.to_path_buf();
        self.game_dir = title_exe.parent().unwrap_or(folder).to_path_buf();
        self.title_exe = title_exe;
        self.title_id = title_id;
        self.title_data_dir = self.data_dir.join(&self.title_id);
        self.bindings_ini = self.title_data_dir.join("bindings.ini");
        Ok(())
    }
}

#[derive(Debug)]
pub struct ParsedCli {
    pub context_path: Option<PathBuf>,
    pub game_dir: Option<PathBuf>,
    pub save_dir: Option<PathBuf>,
    pub no_ui: bool,
}

pub fn parse_cli<I>(args: I) -> ParsedCli
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter().skip(1);
    let mut out = ParsedCli {
        context_path: None,
        game_dir: None,
        save_dir: None,
        no_ui: false,
    };
    while let Some(arg) = iter.next() {
        let Some(a) = arg.to_str() else {
            continue;
        };
        if a == "--dodged-context" {
            out.context_path = iter.next().map(PathBuf::from);
        } else if let Some(rest) = a.strip_prefix("--dodged-context=") {
            out.context_path = Some(PathBuf::from(rest));
        } else if a == "--game-dir" {
            out.game_dir = iter.next().map(PathBuf::from);
        } else if let Some(rest) = a.strip_prefix("--game-dir=") {
            out.game_dir = Some(PathBuf::from(rest));
        } else if a == "--save-dir" {
            out.save_dir = iter.next().map(PathBuf::from);
        } else if let Some(rest) = a.strip_prefix("--save-dir=") {
            out.save_dir = Some(PathBuf::from(rest));
        } else if a == "--no-ui" {
            out.no_ui = true;
        }
    }
    out
}

/// Returns `true` if the current process is running under a Windows AppContainer token.
pub fn is_appcontainer() -> bool {
    unsafe {
        let mut token: HANDLE = null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return false;
        }
        let mut is_ac: u32 = 0;
        let mut returned: u32 = 0;
        let ok = GetTokenInformation(
            token,
            TokenIsAppContainer,
            (&mut is_ac as *mut u32).cast(),
            std::mem::size_of::<u32>() as u32,
            &mut returned,
        );
        CloseHandle(token);
        ok != 0 && is_ac != 0
    }
}

/// Closes unused DODGED SDK pipe handles safely (deduplicated and verified to be real pipes)
/// so DODGED's idle SDK thread exits cleanly and the child runtime never inherits them.
fn close_sdk_handles(sdk: Option<&RawSdk>) {
    let Some(sdk) = sdk else { return };
    let mut handles = Vec::with_capacity(2);
    for raw in [sdk.read, sdk.write] {
        if raw == 0 || raw >= u64::MAX - 16 || handles.contains(&raw) {
            continue;
        }
        handles.push(raw);
    }
    for raw in handles {
        let h = raw as usize as HANDLE;
        unsafe {
            if GetFileType(h) == FILE_TYPE_PIPE {
                CloseHandle(h);
            }
        }
    }
}

/// Loads `LaunchEnv` from `--dodged-context` (production) or `--game-dir`/`--save-dir` (dev/test).
pub fn resolve_launch_env(cli: &ParsedCli) -> Result<LaunchEnv> {
    let exe = std::env::current_exe().context("Failed to locate launcher.exe")?;
    let app_dir = exe
        .parent()
        .context("launcher.exe has no parent directory")?
        .to_path_buf();
    let in_ac = is_appcontainer();

    let (initial_dep_dir, save_dir, clipboard_allowed) = if let Some(ctx_path) = &cli.context_path {
        let bytes = fs::read(ctx_path).with_context(|| {
            format!("Failed to read DODGED launch context: {}", ctx_path.display())
        })?;
        let ctx: RawLaunchContext = serde_json::from_slice(&bytes).with_context(|| {
            format!("Invalid DODGED launch context JSON: {}", ctx_path.display())
        })?;
        if ctx.schema != 1 {
            bail!(
                "Unsupported DODGED launch context schema={} (expected schema=1).",
                ctx.schema
            );
        }
        close_sdk_handles(ctx.sdk.as_ref());

        let dep_dir = ctx
            .deps
            .iter()
            .find(|d| d.game_key.eq_ignore_ascii_case(GTADATA_GAME_KEY))
            .or_else(|| ctx.deps.first())
            .map(|d| d.dir.clone());
        (dep_dir, ctx.save_dir, ctx.permissions.clipboard)
    } else {
        let save_dir = cli
            .save_dir
            .clone()
            .unwrap_or_else(|| app_dir.join("user-data"));
        (cli.game_dir.clone(), save_dir, !in_ac)
    };

    // Prefer explicit CLI/DODGED dep folder; otherwise check saved overrides in launcher.ini.
    let launcher_ini = crate::ini::read_flat_ini(&save_dir.join("launcher.ini"));
    let saved_override = launcher_ini
        .get("game_dir_override")
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let saved_data_override = launcher_ini
        .get("saves_dir_override")
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);

    let candidate_dep = initial_dep_dir
        .filter(|p| p.is_dir())
        .or_else(|| saved_override.filter(|p| p.is_dir()));

    let (dep_dir, game_dir, title_exe, title_id) = match candidate_dep {
        Some(dir) => match find_title_executable(&dir) {
            Ok((exe, tid)) => {
                let gdir = exe.parent().unwrap_or(&dir).to_path_buf();
                (dir, gdir, exe, tid)
            }
            Err(_) if !cli.no_ui => {
                // Let the launcher UI open so the player can pick the right folder via Browse...
                (dir, PathBuf::new(), PathBuf::new(), FALLBACK_TITLE_ID.to_owned())
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "game_scarlett_master.exe was not found inside {}.\n\n\
                         Select the folder containing your game files or verify GTADATA in DODGED:\n\
                         {GTADATA_DODGED_LINK}",
                        dir.display()
                    )
                });
            }
        },
        None if !cli.no_ui => (
            PathBuf::new(),
            PathBuf::new(),
            PathBuf::new(),
            FALLBACK_TITLE_ID.to_owned(),
        ),
        None => {
            bail!(
                "Game files folder is not configured.\n\n\
                 In DODGED, click \"Choose local folder\" or install GTADATA ({GTADATA_DODGED_LINK}),\n\
                 or run launcher.exe without --no-ui to select your local game folder."
            );
        }
    };

    let default_data_dir = save_dir.join("data");
    let data_dir = saved_data_override
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| default_data_dir.clone());
    let title_data_dir = data_dir.join(&title_id);
    let cache_root = save_dir.join("cache");
    let shader_cache_dir = cache_root.join("shaders");
    let dstorage_cache_dir = cache_root.join("dstorage");
    let bindings_ini = title_data_dir.join("bindings.ini");
    let logs_dir = save_dir.join("logs");

    // In Windows AppContainer, DODGED's Access::Writable on `saveDir` intentionally omits
    // FILE_EXECUTE, so the loader needs `LARP_CACHE_DIR\images` inside AppContainer's
    // persistent `AC\runtime-cache` (~150-300 MiB). All large non-executable caches
    // (shaders/pipelines, dstorage) are redirected to `<saveDir>\cache\` so `C:\...\AC\` stays tiny!
    let cache_dir = if in_ac {
        std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("runtime-cache")
    } else {
        cache_root.join("runtime")
    };

    Ok(LaunchEnv {
        app_dir,
        dep_dir,
        game_dir,
        title_exe,
        title_id,
        save_dir,
        default_data_dir,
        data_dir,
        title_data_dir,
        cache_dir,
        shader_cache_dir,
        dstorage_cache_dir,
        bindings_ini,
        logs_dir,
        clipboard_allowed,
        in_appcontainer: in_ac,
        force_no_ui: cli.no_ui,
    })
}

/// Locates `game_scarlett_master.exe` (or `<Executable>` declared in `MicrosoftGame.config`)
/// inside `root` via breadth-first search up to depth 3.
pub fn find_title_executable(root: &Path) -> Result<(PathBuf, String)> {
    const MAX_DEPTH: usize = 3;
    let mut queue = VecDeque::new();
    queue.push_back((root.to_path_buf(), 0usize));

    let mut fallback_from_manifest: Option<(PathBuf, String)> = None;

    while let Some((dir, depth)) = queue.pop_front() {
        let manifest_path = dir.join("MicrosoftGame.config");
        let manifest_text = fs::read(&manifest_path).ok().map(|b| decode_text(&b));
        let title_id = manifest_text
            .as_deref()
            .and_then(parse_title_id)
            .unwrap_or_else(|| FALLBACK_TITLE_ID.to_owned());

        let direct = dir.join("game_scarlett_master.exe");
        if direct.is_file() {
            return Ok((direct, title_id));
        }

        if let Ok(entries) = fs::read_dir(&dir) {
            let mut subdirs = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                let path = entry.path();
                if let Ok(ft) = entry.file_type() {
                    if ft.is_file() && name_str.eq_ignore_ascii_case("game_scarlett_master.exe") {
                        return Ok((path, title_id));
                    }
                    if ft.is_dir() && depth < MAX_DEPTH {
                        subdirs.push(path);
                    }
                }
            }
            subdirs.sort();
            for sub in subdirs {
                queue.push_back((sub, depth + 1));
            }
        }

        if fallback_from_manifest.is_none() {
            if let Some(exe_name) = manifest_text.as_deref().and_then(parse_manifest_executable) {
                let cand = dir.join(exe_name);
                if cand.is_file() {
                    fallback_from_manifest = Some((cand, title_id));
                }
            }
        }
    }

    fallback_from_manifest.context("game_scarlett_master.exe not found (searched up to depth 3)")
}

fn strip_xml_comments(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        match rest[start + 4..].find("-->") {
            Some(end) => rest = &rest[start + 4 + end + 3..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

/// Extracts `<TitleId>...</TitleId>` from `MicrosoftGame.config` as uppercase 8-hex string.
pub fn parse_title_id(xml: &str) -> Option<String> {
    let clean = strip_xml_comments(xml);
    let lower = clean.to_ascii_lowercase();
    let start_tag = "<titleid>";
    let end_tag = "</titleid>";
    let s = lower.find(start_tag)? + start_tag.len();
    let e = lower[s..].find(end_tag)? + s;
    let raw = clean[s..e].trim();
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    let val = u32::from_str_radix(hex, 16).ok()?;
    Some(format!("{val:08X}"))
}

/// Extracts `Name="..."` from `<Executable ... Name="foo.exe" .../>` in `MicrosoftGame.config`.
pub fn parse_manifest_executable(xml: &str) -> Option<String> {
    let clean = strip_xml_comments(xml);
    let lower = clean.to_ascii_lowercase();
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find("<executable") {
        let tag_start = pos + rel;
        let after = tag_start + "<executable".len();
        let next_ch = clean.as_bytes().get(after).copied()?;
        if !next_ch.is_ascii_whitespace() {
            pos = after;
            continue;
        }
        let tag_end = clean[tag_start..].find('>')? + tag_start;
        let tag = &clean[tag_start..tag_end];
        let tag_lower = &lower[tag_start..tag_end];

        let mut search = 0;
        while let Some(rel_n) = tag_lower[search..].find("name=") {
            let n_pos = search + rel_n;
            let boundary_ok = n_pos > 0 && tag_lower.as_bytes()[n_pos - 1].is_ascii_whitespace();
            search = n_pos + 5;
            if !boundary_ok {
                continue;
            }
            let val_part = &tag[n_pos + 5..];
            let Some(&quote) = val_part.as_bytes().first() else {
                continue;
            };
            if quote != b'"' && quote != b'\'' {
                continue;
            }
            let inner = &val_part[1..];
            if let Some(end_q) = inner.find(quote as char) {
                let exe = inner[..end_q].trim();
                let is_safe_rel = !exe.is_empty()
                    && !exe.contains("..")
                    && !exe.contains(':')
                    && !exe.starts_with(['\\', '/'])
                    && !Path::new(exe).is_absolute();
                if is_safe_rel {
                    return Some(exe.to_owned());
                }
            }
        }
        pos = tag_end + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_title_id_and_executable_ignoring_comments_and_other_name_attrs() {
        let xml = r#"
        <Game configVersion="1">
          <!-- <TitleId>DEADBEEF</TitleId> -->
          <TitleId>7952987a</TitleId>
          <ExecutableList>
            <Executable OverrideDisplayName="Wrong.exe" Name="game_scarlett_master.exe" Id="Game" />
          </ExecutableList>
        </Game>"#;
        assert_eq!(parse_title_id(xml).as_deref(), Some("7952987A"));
        assert_eq!(
            parse_manifest_executable(xml).as_deref(),
            Some("game_scarlett_master.exe")
        );

        let bad_abs = r#"<Executable Name="C:\Windows\cmd.exe" />"#;
        assert_eq!(parse_manifest_executable(bad_abs), None);
        let bad_root = r#"<Executable Name="\Windows\cmd.exe" />"#;
        assert_eq!(parse_manifest_executable(bad_root), None);
    }

    #[test]
    fn parses_dodged_launch_context_ignoring_unknown_fields() {
        let raw = r#"{
            "schema": 1,
            "game": {
                "network": -239,
                "gameKey": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "releaseId": 1,
                "manifestHash": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                "futureField": 123
            },
            "permissions": { "internet": true, "lan": false, "clipboard": false },
            "deps": [
                {
                    "gameKey": "6148d3a24cb0c0e6e2c53c1d55271734d9122cff0eabc19635f331e0f2cf6ca8",
                    "dir": "D:\\Games\\GTADATA"
                }
            ],
            "saveDir": "C:\\Users\\Test\\DODGED\\saves\\game",
            "sdk": { "read": 0, "write": 0 },
            "extraFuture": { "ok": true }
        }"#;
        let parsed: RawLaunchContext = serde_json::from_str(raw).unwrap();
        assert_eq!(parsed.schema, 1);
        assert_eq!(parsed.deps.len(), 1);
        assert!(parsed.deps[0].game_key.eq_ignore_ascii_case(GTADATA_GAME_KEY));
        assert!(!parsed.permissions.clipboard);
    }

    #[test]
    fn finds_nested_game_scarlett_master_exe() {
        let root = std::env::temp_dir().join(format!("dodged_ctx_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let content = root.join("Content");
        fs::create_dir_all(&content).unwrap();
        fs::write(content.join("game_scarlett_master.exe"), b"MZ").unwrap();
        fs::write(
            content.join("MicrosoftGame.config"),
            "<Game><TitleId>7952987A</TitleId></Game>",
        )
        .unwrap();

        let (exe, tid) = find_title_executable(&root).unwrap();
        assert_eq!(exe, content.join("game_scarlett_master.exe"));
        assert_eq!(tid, "7952987A");
        let _ = fs::remove_dir_all(&root);
    }
}
