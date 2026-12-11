// SPDX-License-Identifier: GPL-3.0-or-later

//! Comment-preserving, BOM/UTF-16-tolerant, atomic INI helpers for
//! `settings.ini`, `bindings.ini`, and `launcher.ini`.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;
use std::thread;
use std::time::Duration;

const ERROR_ACCESS_DENIED: i32 = 5;
const ERROR_SHARING_VIOLATION: i32 = 32;

/// Decodes UTF-16 LE/BE (by BOM) or UTF-8 (lossy, stripping UTF-8 BOM).
pub fn decode_text(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let u16s: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&u16s)
    } else if bytes.starts_with(&[0xFE, 0xFF]) {
        let u16s: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&u16s)
    } else {
        let text = String::from_utf8_lossy(bytes);
        text.strip_prefix('\u{FEFF}').unwrap_or(&text).to_owned()
    }
}

/// Atomically writes `bytes` to `path` via a sibling `.tmp` file, retrying transiently
/// if Windows Defender or another scanner briefly holds a sharing lock.
pub fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp.{}",
        path.extension().and_then(|e| e.to_str()).unwrap_or("ini"),
        std::process::id()
    ));
    fs::write(&tmp, bytes)?;

    for attempt in 0..5 {
        match fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(err)
                if attempt < 4
                    && matches!(
                        err.raw_os_error(),
                        Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION)
                    ) =>
            {
                thread::sleep(Duration::from_millis(40));
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp);
                return Err(err);
            }
        }
    }
    unreachable!()
}

/// Atomically writes UTF-8 text to `path`.
pub fn write_atomic(path: &Path, text: &str) -> io::Result<()> {
    write_atomic_bytes(path, text.as_bytes())
}

/// Reads a flat `key = value` file (`launcher.ini`, `bindings.ini`) with last-key-wins semantics.
pub fn read_flat_ini(path: &Path) -> BTreeMap<String, String> {
    let Ok(bytes) = fs::read(path) else {
        return BTreeMap::new();
    };
    parse_flat_ini(&decode_text(&bytes))
}

/// Parses flat `key = value` lines (skipping only whole-line `;`/`#`/`[` comments).
pub fn parse_flat_ini(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with([';', '#', '[']) {
            continue;
        }
        let Some((k, v)) = t.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if !key.is_empty() && !val.is_empty() {
            map.insert(key.to_owned(), val.to_owned());
        }
    }
    map
}

/// Writes a flat `key = value\n` file (`launcher.ini`) atomically.
pub fn write_flat_ini(path: &Path, map: &BTreeMap<String, String>) -> io::Result<()> {
    let mut out = String::new();
    for (k, v) in map {
        if !k.is_empty() && !v.is_empty() {
            out.push_str(k);
            out.push_str(" = ");
            out.push_str(v);
            out.push('\n');
        }
    }
    write_atomic(path, &out)
}

/// Comment-preserving INI editor for `settings.ini` (`[picture]`, `[untested]`) and `bindings.ini`.
pub struct SettingsIni {
    lines: Vec<String>,
}

fn parse_entry(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with([';', '#', '[']) {
        return None;
    }
    let (k, v) = t.split_once('=')?;
    let v = v.split([';', '#']).next().unwrap_or("");
    Some((k.trim(), v.trim()))
}

fn inline_comment(line: &str) -> Option<&str> {
    let (_, v) = line.split_once('=')?;
    let at = v.find([';', '#'])?;
    Some(v[at..].trim_end())
}

impl SettingsIni {
    pub fn load_or_empty(path: &Path) -> Self {
        let text = fs::read(path)
            .map(|b| decode_text(&b))
            .unwrap_or_default();
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Self {
        let lines = text
            .trim_start_matches('\u{FEFF}')
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        Self { lines }
    }

    /// Last-key-wins value for `key` (case-sensitive).
    pub fn get(&self, key: &str) -> Option<&str> {
        self.lines
            .iter()
            .rev()
            .find_map(|l| parse_entry(l).and_then(|(k, v)| (k == key).then_some(v)))
    }

    /// Updates `key = value` in place (preserving inline comment), or appends inside `[section]`
    /// (or at top level when `section` is empty).
    pub fn set(&mut self, key: &str, value: &str, section: &str) {
        let line = format!("{key} = {value}");
        if let Some(idx) = self
            .lines
            .iter()
            .rposition(|l| parse_entry(l).is_some_and(|(k, _)| k == key))
        {
            self.lines[idx] = match inline_comment(&self.lines[idx]) {
                Some(c) => format!("{line} {c}"),
                None => line,
            };
            return;
        }
        if section.is_empty() {
            self.lines.push(line);
            return;
        }
        let header = format!("[{section}]");
        match self.lines.iter().position(|l| l.trim() == header) {
            Some(start) => {
                let end = self.lines[start + 1..]
                    .iter()
                    .position(|l| l.trim().starts_with('['))
                    .map_or(self.lines.len(), |n| start + 1 + n);
                let after = (start + 1..end)
                    .rev()
                    .find(|&i| parse_entry(&self.lines[i]).is_some())
                    .unwrap_or(start);
                self.lines.insert(after + 1, line);
            }
            None => {
                if !self.lines.is_empty() && !self.lines.last().is_some_and(String::is_empty) {
                    self.lines.push(String::new());
                }
                self.lines.push(header);
                self.lines.push(line);
            }
        }
    }

    pub fn to_text(&self) -> String {
        let mut s = self.lines.join("\n");
        if !s.ends_with('\n') {
            s.push('\n');
        }
        s
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        write_atomic(path, &self.to_text())
    }
}

/// Ensures a writable `bindings.ini` exists in `<saveDir>` before the runtime starts,
/// seeding it from the bundled read-only `bin\runtime\bindings.ini` template when present.
pub fn ensure_bindings_ini_exists(path: &Path, bundled_template: &Path) -> io::Result<()> {
    if path.is_file() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if bundled_template.is_file() {
        if let Ok(bytes) = fs::read(bundled_template) {
            return write_atomic_bytes(path, &bytes);
        }
    }
    write_atomic(
        path,
        "; Mouse & Keyboard bindings (editable in-game via F10 -> Controls)\r\nEnabled = 1\r\n",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_ini_preserves_comments_and_other_sections() {
        let src = "; header comment\n[picture]\n; FPS comment\nframe_rate = 60 ; inline\n\n[untested]\nshadow_quality = high\n";
        let mut ini = SettingsIni::parse(src);
        assert_eq!(ini.get("frame_rate"), Some("60"));
        ini.set("frame_rate", "uncapped", "picture");
        ini.set("upscaler", "dlss", "picture");
        let text = ini.to_text();
        assert!(text.contains("; header comment"));
        assert!(text.contains("frame_rate = uncapped ; inline"));
        assert!(text.contains("upscaler = dlss"));
        assert!(text.contains("[untested]\nshadow_quality = high"));
    }

    #[test]
    fn flat_ini_preserves_hash_in_values_and_decodes_utf16() {
        let mut utf16 = vec![0xFFu8, 0xFE];
        for u in "; comment\r\nconsole = series-s\r\naccent = #FF8800\r\n".encode_utf16() {
            utf16.extend_from_slice(&u.to_le_bytes());
        }
        let map = parse_flat_ini(&decode_text(&utf16));
        assert_eq!(map.get("console").map(String::as_str), Some("series-s"));
        assert_eq!(map.get("accent").map(String::as_str), Some("#FF8800"));

        let utf8_bom = b"\xEF\xBB\xBFframe_rate = 60\n";
        let ini = SettingsIni::parse(&decode_text(utf8_bom));
        assert_eq!(ini.get("frame_rate"), Some("60"));
    }
}
