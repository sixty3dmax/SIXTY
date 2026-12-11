// SPDX-License-Identifier: GPL-3.0-or-later

//! DODGED Game Launcher (`launcher.exe`)
//!
//! Lightweight GPL-3.0-or-later launcher wrapper for DODGED, running atop either
//! the shared read-only `GTADATA` (`deps/1`) package or a user-selected local folder.

#![windows_subsystem = "windows"]

mod config;
mod context;
mod gpu;
mod ini;
mod nvheap;
mod runner;
mod saves;
mod ui;

use std::io::Write;

use anyhow::Result;

use crate::config::LauncherConfig;
use crate::context::{parse_cli, resolve_launch_env, ParsedCli};
use crate::gpu::{detect_primary_gpu, GpuVendor};
use crate::nvheap::inspect_and_prepare_fix;
use crate::runner::launch_runtime;
use crate::ui::{
    show_error_dialog, show_launcher_window, show_quick_splash, DialogOutcome, SplashOutcome,
};

fn main() {
    let cli = parse_cli(std::env::args_os());
    match run(&cli) {
        Ok(code) => std::process::exit(code),
        Err(err) => {
            let msg = format!("{err:#}");
            let _ = writeln!(std::io::stderr(), "launcher error: {msg}");
            let _ = std::io::stderr().flush();
            if !cli.no_ui {
                show_error_dialog("Grand Theft Auto VI — Launch Error", &msg);
            }
            std::process::exit(1);
        }
    }
}

fn run(cli: &ParsedCli) -> Result<i32> {
    let mut env = resolve_launch_env(cli)?;
    let gpu = detect_primary_gpu();
    let initial = LauncherConfig::load(&env, &gpu);
    let mut cfg = initial.clone();

    let needs_folder = !env.has_valid_game();
    let mut open_ui = !env.force_no_ui && (needs_folder || !cfg.skip_launcher);
    if !env.force_no_ui && !needs_folder && cfg.skip_launcher {
        match show_quick_splash(&gpu, &cfg) {
            SplashOutcome::Play => {}
            SplashOutcome::OpenSettings => open_ui = true,
            SplashOutcome::Exit => return Ok(0),
        }
    }

    if open_ui {
        let _ = crate::saves::ensure_manage_saves_script(&env);
        let nv_report = inspect_and_prepare_fix(&env, &gpu);
        let outcome = show_launcher_window(&mut env, &gpu, &nv_report, &mut cfg);
        if outcome == DialogOutcome::Exit {
            return Ok(0);
        }
    } else if gpu.vendor == GpuVendor::Nvidia {
        let _ = inspect_and_prepare_fix(&env, &gpu);
    }

    cfg.save_diff(&initial, &env)?;
    launch_runtime(&env, &gpu, &cfg)
}
