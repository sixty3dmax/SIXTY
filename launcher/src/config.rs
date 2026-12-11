// SPDX-License-Identifier: GPL-3.0-or-later

//! Two-way, non-destructive launcher configuration synced with the runtime's files:
//! - `<saveDir>\data\<TITLE_ID>\settings.ini` (`[picture]`) — synced with F10!
//! - `<saveDir>\data\<TITLE_ID>\bindings.ini` — synced with F10 Controls (`Prompts`).
//! - `<saveDir>\launcher.ini` — launch-time preferences (`console`, `resolution`, `stream_budget`,
//!   `skip_launcher`, `skip_intro`).
//!
//! Future-proof design: unknown/alias/F10 values are NEVER clamped or overwritten.
//! Only keys explicitly changed by the user (or defaults on a brand-new profile) are written.

use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::context::LaunchEnv;
use crate::gpu::GpuInfo;
use crate::ini::{ensure_bindings_ini_exists, read_flat_ini, write_flat_ini, SettingsIni};

pub const CONSOLE_CHOICES: &[(&str, &str)] = &[
    ("series-x", "Xbox Series X (>= 12 GB VRAM)"),
    ("series-s", "Xbox Series S (<= 10 GB VRAM)"),
];

pub const PRESET_CHOICES: &[(&str, &str)] = &[
    ("optimized_high", "Optimized High (recommended)"),
    ("ultra", "Ultra (Series X native)"),
    ("performance", "Performance (medium-high + RT GI)"),
    ("low", "Low (6-8 GB VRAM + RT GI)"),
];

pub const RESOLUTION_CHOICES: &[(&str, &str)] = &[
    ("default", "Default (console profile)"),
    ("1920x1080", "1920x1080 (Full HD)"),
    ("2560x1440", "2560x1440 (2K QHD)"),
    ("3840x2160", "3840x2160 (4K UHD)"),
    ("1664x936", "1664x936"),
    ("1280x720", "1280x720 (HD)"),
];

pub const DISPLAY_MODE_CHOICES: &[(&str, &str)] = &[
    ("borderless", "Borderless Fullscreen"),
    ("windowed", "Windowed"),
];

pub const FPS_CHOICES: &[(&str, &str)] = &[
    ("uncapped", "Uncapped (recommended)"),
    ("60", "60 FPS"),
    ("90", "90 FPS"),
    ("120", "120 FPS"),
    ("144", "144 FPS"),
    ("165", "165 FPS"),
    ("240", "240 FPS"),
    ("40", "40 FPS"),
    ("30", "30 FPS"),
    ("default", "Game Default (30 FPS)"),
];

pub const UPSCALER_CHOICES: &[(&str, &str)] = &[
    ("default", "Auto (DLSS / FSR)"),
    ("dlss", "NVIDIA DLSS"),
    ("fsr", "AMD FSR"),
    ("xess", "Intel XeSS"),
    ("off", "Off (in-game upscaler)"),
];

pub const UPSCALER_MODE_CHOICES: &[(&str, &str)] = &[
    ("quality", "Quality (67%, recommended)"),
    ("default", "Default (Performance)"),
    ("native", "Native 100% (DLAA / AA only)"),
    ("ultra quality", "Ultra Quality (77%)"),
    ("balanced", "Balanced (58%)"),
    ("performance", "Performance (50%)"),
    ("ultra performance", "Ultra Performance (33%)"),
];

pub const FRAME_GEN_CHOICES: &[(&str, &str)] = &[
    ("off", "Off (native frames)"),
    ("default", "Default (Off)"),
    ("2x", "2x"),
    ("3x", "3x"),
    ("4x", "4x"),
];

pub const STREAM_BUDGET_CHOICES: &[(&str, &str)] = &[
    ("", "Profile Default"),
    ("1500", "1500 MB (6 GB VRAM)"),
    ("2000", "2000 MB"),
    ("2500", "2500 MB (8-10 GB VRAM)"),
    ("3000", "3000 MB (12 GB Series X)"),
    ("4000", "4000 MB"),
    ("5000", "5000 MB"),
    ("6000", "6000 MB"),
];

pub const PROMPTS_CHOICES: &[(&str, &str)] = &[
    ("auto", "Auto"),
    ("keys", "Keyboard (PC)"),
    ("xbox", "Xbox"),
    ("playstation", "PlayStation"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LauncherConfig {
    // launcher.ini (launch-time CLI / env)
    pub console: String,
    pub resolution: String,
    pub stream_budget: String,
    pub game_dir_override: String,
    pub saves_dir_override: String,
    pub skip_intro: bool,
    pub skip_launcher: bool,
    // settings.ini [picture] (synced two-way with F10)
    pub graphics_preset: String,
    pub display_mode: String,
    pub frame_rate: String,
    pub upscaler: String,
    pub upscaler_mode: String,
    pub frame_generation: String,
    // bindings.ini (`Prompts`)
    pub prompts: String,
}

impl LauncherConfig {
    pub fn settings_ini_path(env: &LaunchEnv) -> PathBuf {
        env.title_data_dir.join("settings.ini")
    }

    pub fn launcher_ini_path(env: &LaunchEnv) -> PathBuf {
        env.save_dir.join("launcher.ini")
    }

    /// Loads config synced from existing `settings.ini`, `bindings.ini`, and `launcher.ini`.
    /// Existing values are preserved verbatim (never clamped).
    pub fn load(env: &LaunchEnv, gpu: &GpuInfo) -> Self {
        let settings_path = Self::settings_ini_path(env);
        let launcher_path = Self::launcher_ini_path(env);

        let has_settings = settings_path.is_file();
        let has_launcher = launcher_path.is_file();
        let settings = SettingsIni::load_or_empty(&settings_path);
        let bindings = read_flat_ini(&env.bindings_ini);
        let launcher = read_flat_ini(&launcher_path);

        let default_console = if gpu.recommended_series_s() {
            "series-s"
        } else {
            "series-x"
        };

        let console = launcher
            .get("console")
            .cloned()
            .unwrap_or_else(|| default_console.to_owned());

        let resolution = launcher
            .get("resolution")
            .cloned()
            .unwrap_or_else(|| "default".to_owned());

        let stream_budget = launcher.get("stream_budget").cloned().unwrap_or_else(|| {
            if has_launcher {
                String::new()
            } else {
                gpu.recommended_stream_budget().to_owned()
            }
        });

        let game_dir_override = launcher
            .get("game_dir_override")
            .cloned()
            .unwrap_or_default();
        let saves_dir_override = launcher
            .get("saves_dir_override")
            .cloned()
            .unwrap_or_default();

        let graphics_preset = settings
            .get("graphics_preset")
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                if has_settings {
                    "ultra".to_owned()
                } else {
                    "optimized_high".to_owned()
                }
            });

        let display_mode = settings
            .get("display_mode")
            .unwrap_or("borderless")
            .to_owned();

        let frame_rate = settings
            .get("frame_rate")
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                if has_settings {
                    "default".to_owned()
                } else {
                    "uncapped".to_owned()
                }
            });

        let upscaler = settings.get("upscaler").unwrap_or("default").to_owned();
        let upscaler_mode = settings
            .get("upscaler_mode")
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                if has_settings {
                    "default".to_owned()
                } else {
                    "quality".to_owned()
                }
            });
        let frame_generation = settings
            .get("frame_generation")
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                if has_settings {
                    "default".to_owned()
                } else {
                    "off".to_owned()
                }
            });

        let prompts = bindings
            .get("Prompts")
            .map(|v| v.to_ascii_lowercase())
            .unwrap_or_else(|| "auto".to_owned());

        let skip_intro = launcher
            .get("skip_intro")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let skip_launcher = launcher
            .get("skip_launcher")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        Self {
            console,
            resolution,
            stream_budget,
            game_dir_override,
            saves_dir_override,
            skip_intro,
            skip_launcher,
            graphics_preset,
            display_mode,
            frame_rate,
            upscaler,
            upscaler_mode,
            frame_generation,
            prompts,
        }
    }

    /// Saves ONLY changed fields (or writes clean initial defaults on a brand-new profile).
    /// Existing untouched F10 keys, comments, and formatting are never overwritten.
    pub fn save_diff(&self, initial: &Self, env: &LaunchEnv) -> Result<()> {
        std::fs::create_dir_all(&env.title_data_dir)?;
        std::fs::create_dir_all(&env.shader_cache_dir)?;
        std::fs::create_dir_all(&env.dstorage_cache_dir)?;
        std::fs::create_dir_all(&env.logs_dir)?;
        let bundled_bindings = env.app_dir.join("bin").join("runtime").join("bindings.ini");
        ensure_bindings_ini_exists(&env.bindings_ini, &bundled_bindings)?;

        // 1. settings.ini — only touch on brand-new profile or when a field actually changed.
        let settings_path = Self::settings_ini_path(env);
        let settings_new = !settings_path.is_file();
        let settings_dirty = settings_new
            || self.graphics_preset != initial.graphics_preset
            || self.display_mode != initial.display_mode
            || self.frame_rate != initial.frame_rate
            || self.upscaler != initial.upscaler
            || self.upscaler_mode != initial.upscaler_mode
            || self.frame_generation != initial.frame_generation;

        if settings_dirty {
            let mut settings = SettingsIni::load_or_empty(&settings_path);
            if settings_new || self.graphics_preset != initial.graphics_preset {
                settings.set("graphics_preset", &self.graphics_preset, "picture");
            }
            if settings_new || self.display_mode != initial.display_mode {
                settings.set("display_mode", &self.display_mode, "picture");
            }
            if settings_new || self.frame_rate != initial.frame_rate {
                settings.set("frame_rate", &self.frame_rate, "picture");
            }
            if self.upscaler != initial.upscaler || (settings_new && self.upscaler != "default") {
                settings.set("upscaler", &self.upscaler, "picture");
            }
            if settings_new || self.upscaler_mode != initial.upscaler_mode {
                settings.set("upscaler_mode", &self.upscaler_mode, "picture");
            }
            if settings_new || self.frame_generation != initial.frame_generation {
                settings.set("frame_generation", &self.frame_generation, "picture");
            }
            settings.save(&settings_path)?;
        }

        // 2. bindings.ini — update `Prompts` only when changed by user.
        if self.prompts != initial.prompts {
            let mut bindings = SettingsIni::load_or_empty(&env.bindings_ini);
            bindings.set("Prompts", &self.prompts, "");
            bindings.save(&env.bindings_ini)?;
        }

        // 3. launcher.ini
        let launcher_path = Self::launcher_ini_path(env);
        let launcher_dirty = !launcher_path.is_file()
            || self.console != initial.console
            || self.resolution != initial.resolution
            || self.stream_budget != initial.stream_budget
            || self.game_dir_override != initial.game_dir_override
            || self.saves_dir_override != initial.saves_dir_override
            || self.skip_intro != initial.skip_intro
            || self.skip_launcher != initial.skip_launcher;

        if launcher_dirty {
            let mut launcher = read_flat_ini(&launcher_path);
            launcher.insert("console".to_owned(), self.console.clone());
            launcher.insert("resolution".to_owned(), self.resolution.clone());
            if self.stream_budget.is_empty() {
                launcher.remove("stream_budget");
            } else {
                launcher.insert("stream_budget".to_owned(), self.stream_budget.clone());
            }
            if self.game_dir_override.trim().is_empty() {
                launcher.remove("game_dir_override");
            } else {
                launcher.insert(
                    "game_dir_override".to_owned(),
                    self.game_dir_override.trim().to_owned(),
                );
            }
            if self.saves_dir_override.trim().is_empty() {
                launcher.remove("saves_dir_override");
            } else {
                launcher.insert(
                    "saves_dir_override".to_owned(),
                    self.saves_dir_override.trim().to_owned(),
                );
            }
            launcher.insert(
                "skip_intro".to_owned(),
                if self.skip_intro { "1" } else { "0" }.to_owned(),
            );
            launcher.insert(
                "skip_launcher".to_owned(),
                if self.skip_launcher { "1" } else { "0" }.to_owned(),
            );
            write_flat_ini(&launcher_path, &launcher)?;
        }

        Ok(())
    }
}

/// Counts files and total bytes across a single directory tree.
pub fn dir_stats(dir: &Path) -> (usize, u64) {
    let mut files = 0usize;
    let mut bytes = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&cur) else {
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

/// Returns `(shader_and_pipeline_files, shader_and_pipeline_bytes, dstorage_bytes)`.
pub fn cache_summary_stats(env: &LaunchEnv) -> (usize, u64, u64) {
    let (sf, sb) = dir_stats(&env.shader_cache_dir);
    let (lsf, lsb) = dir_stats(&env.cache_dir.join("shaders"));
    let (_, db) = dir_stats(&env.dstorage_cache_dir);
    let (_, ldb) = dir_stats(&env.cache_dir.join("dstorage"));
    (
        sf + lsf,
        sb.saturating_add(lsb),
        db.saturating_add(ldb),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuVendor;

    fn dummy_env(root: &Path) -> LaunchEnv {
        let data_dir = root.join("saves").join("data");
        let title_data_dir = data_dir.join("7952987A");
        let cache = root.join("saves").join("cache");
        LaunchEnv {
            app_dir: root.join("files"),
            dep_dir: root.join("gtadata"),
            game_dir: root.join("gtadata"),
            title_exe: root.join("gtadata").join("game_scarlett_master.exe"),
            title_id: "7952987A".to_owned(),
            save_dir: root.join("saves"),
            default_data_dir: data_dir.clone(),
            data_dir,
            title_data_dir: title_data_dir.clone(),
            cache_dir: root.join("ac_cache"),
            shader_cache_dir: cache.join("shaders"),
            dstorage_cache_dir: cache.join("dstorage"),
            bindings_ini: title_data_dir.join("bindings.ini"),
            logs_dir: root.join("saves").join("logs"),
            clipboard_allowed: false,
            in_appcontainer: true,
            force_no_ui: true,
        }
    }

    #[test]
    fn preserves_f10_and_future_values_without_clobbering() {
        let root = std::env::temp_dir().join(format!("dodged_cfg_preserve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let env = dummy_env(&root);
        let gpu = GpuInfo {
            name: "RTX 5070 Ti".into(),
            vendor: GpuVendor::Nvidia,
            vram_mib: 16_000,
        };

        std::fs::create_dir_all(&env.title_data_dir).unwrap();
        let orig_settings = "[picture]\ngraphics_preset = performance\nframe_rate = 120\nframe_generation = 2x\nupscaler = dlss\nfuture_opt = ultra\n";
        std::fs::write(LauncherConfig::settings_ini_path(&env), orig_settings).unwrap();

        let initial = LauncherConfig::load(&env, &gpu);
        assert_eq!(initial.graphics_preset, "performance");
        assert_eq!(initial.frame_rate, "120");
        assert_eq!(initial.frame_generation, "2x");
        assert_eq!(initial.upscaler, "dlss");

        // Saving without edits must NOT touch settings.ini at all!
        let mut edited = initial.clone();
        edited.save_diff(&initial, &env).unwrap();
        assert_eq!(
            std::fs::read_to_string(LauncherConfig::settings_ini_path(&env)).unwrap(),
            orig_settings
        );
        assert!(env.bindings_ini.is_file());

        // Changing ONLY frame_rate preserves all other F10 values verbatim!
        edited.frame_rate = "uncapped".to_owned();
        edited.save_diff(&initial, &env).unwrap();
        let updated = std::fs::read_to_string(LauncherConfig::settings_ini_path(&env)).unwrap();
        assert!(updated.contains("frame_rate = uncapped"));
        assert!(updated.contains("graphics_preset = performance"));
        assert!(updated.contains("frame_generation = 2x"));
        assert!(updated.contains("upscaler = dlss"));
        assert!(updated.contains("future_opt = ultra"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
