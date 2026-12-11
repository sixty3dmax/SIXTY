# DODGED Game Launcher (`launcher.exe`)

Compact open-source Rust launcher wrapper for running the unified DirectX 12 compatibility runtime (`bin\runtime\larp.exe`) inside the **DODGED** Windows AppContainer sandbox or standalone, atop either the shared read-only `GTADATA` (`deps/1`) package or a user-selected local game files folder.

## License & Modification Notice (GPL-3.0-or-later, Sections 5(a) & 6)

- **Modified on:** `2026-12-11`
- **License:** GNU General Public License v3.0 or later (`LICENSE`), distributed **WITHOUT ANY WARRANTY** (Sections 15-16).

## What `patches/larp-appcontainer.patch` changes

1. `crates/larp-core/src/policy.rs`: falls back to `std::path::absolute()` + lexical normalization when `std::fs::canonicalize()` returns `PermissionDenied` inside Windows AppContainer (`MountPointManager` unavailable), keeping ancestor root checks active.
2. `crates/larp-core/src/config.rs` & `apps/larp/src/run.rs`: adds optional `LARP_SHADER_CACHE_DIR` and `LARP_DSTORAGE_CACHE_DIR` overrides via `larp_core::config::cache_dir_at` so large non-executable caches live in `<saveDir>\cache\` while `C:\...\AC\runtime-cache\images\` stays small (~150-300 MB).
3. `crates/larp-hle/src/modules/lifecycle.rs`: passes `CREATE_NO_WINDOW` (`0x0800_0000`) on Windows relaunch so AppContainer never spawns `conhost.exe`.

## Building `launcher.exe`

```powershell
cargo test
cargo build --release
```

`.cargo/config.toml` enables static CRT linking (`+crt-static`), so `launcher.exe` requires no external VC++ Redistributable DLLs.
