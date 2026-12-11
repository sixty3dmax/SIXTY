// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("res")
        .join("launcher.manifest");
    println!("cargo:rerun-if-changed={}", manifest.display());
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bin=launcher=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bin=launcher=/MANIFESTINPUT:{}",
            manifest.display()
        );
    }
}
