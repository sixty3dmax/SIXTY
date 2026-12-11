# SIXTY

**[Download Windows x64 (`v2.5.4`)](https://github.com/sixty3dmax/SIXTY/releases/download/v2.5.4/SIXTY-v2.5.4-windows-x64.zip)** · **[Join SIXTY on Fluxer](https://fluxer.gg/elq1WvIc)**

**SIXTY** is a high-performance Windows x64 fork based on **[VODKA](https://github.com/skuza-oss/vodka)** (an Xbox Series DirectX 12 compatibility layer derived from `larp`). It runs the title from a local copy you supply and focuses on pushing **native rendered frame rates** (without Frame Generation), tighter CPU frame pacing, preserving **Ray-Traced Global Illumination**, and clean sandboxed setup.

**This repository and all SIXTY releases contain no original game files, game assets, saves, or caches.** Supply your own local copy of the title. SIXTY is an independent project and is not affiliated with the title's developer or publisher.

---

## Benchmarks (Native Frames, No Frame Generation)

Tested on **RTX 5070 Ti + Ryzen 9 9950X3D**, Xbox Series X profile, **DLSS Quality**, **Ray-Traced GI ON**, **Frame Generation OFF**, open-world gameplay (`7k-11.5k` draws/frame):

![SIXTY Benchmark Overview](docs/benchmarks.png)

In the latest **v2.3 (RC3)** CPU & pacing pass at **1440p Optimized High** (DLSS Quality K, RT GI ON, Frame Gen OFF):
- **Heavy open-world scenes (`8k-12k` draws/frame):** ~45-55 fps (`29.0 ms` median p99, `2.4-3.9 ms` CPU frame prep).
- **Lighter open-world scenes:** **60+ native fps**.

---

## Download

Download **[`SIXTY-v2.5.4-windows-x64.zip`](https://github.com/sixty3dmax/SIXTY/releases/download/v2.5.4/SIXTY-v2.5.4-windows-x64.zip)** (or browse [GitHub Releases](https://github.com/sixty3dmax/SIXTY/releases/latest)) and extract it anywhere:

- **GUI Launcher (recommended):** run `launcher.exe`, click **Browse...**, and select your existing game files folder (`game_scarlett_master.exe`). Saves, settings, and shader caches stay portable in `user-data\`.
- **Direct CLI (same as VODKA / `larp`):**
  ```powershell
  .\Run-SIXTY-CLI.ps1 -GameExe "C:\path\to\game_scarlett_master.exe"
  ```
  *(Pass `-Console series-s` on 8-10 GB GPUs. `Run-SIXTY-CLI.ps1` wires `LARP_DLSS_PATH`, `LARP_FSR_PATH`, `LARP_SHADER_REPLACE`, and runs `bin\runtime\larp.exe` directly — `streamline\`, `xess\`, `SDL3.dll`, and `D3D12\` load automatically beside `larp.exe`.)*

---

## What's New in SIXTY (on top of VODKA)

- **CPU & Frame-Pacing Pass (RC3):** 13 targeted CPU allocation, copy, and frame-pacing fixes eliminating redundant frame-prep overhead and long single-frame stalls.
- **Rendering & Stability Fixes:**
  - Restores Variable Rate Shading (VRS) state cleanly across command-list splits.
  - Fixes wet-asphalt specular/LUT precision artifacts in tiled PBR shaders.
  - Volumetric fog wave-broadcast cleanup, RCAS and DLSS-G scratch reclamation, and Reflex/XeFG pacing ownership fix.
- **Unified DirectX 12 Runtime:** single runtime with NVIDIA DLSS (+ Streamline 2.14.16 DLSS Frame Generation 2x/3x/4x & Reflex), AMD FSR 3.1.6 (+ 2x FG), Intel XeSS 3.0.2 (+ XeSS FG), `Native 100% (DLAA / AA only)`, SDL 3.4.20 controller support (DualSense/DS4), Ray-Traced GI preserved, and uncapped FPS.
- **Native Win32 Launcher & Built-in Save Manager (`launcher/`):**
  - Lightweight, zero-dependency, DPI-aware native Win32 settings dialog synced two-way with the in-game `F10` menu.
  - **Import Saves:** auto-detects saves from VODKA, standalone `larp`, or backups at any folder depth (`data`, `7952987A`, `saves`, XUID, or container folder) and automatically backs up existing saves before overwriting.
  - **Export Saves & Custom Save Folder:** portable backup export, custom save directory override, plus auto-generated `Manage-Saves.ps1` helper for Windows AppContainer environments.

---

## Requirements

- **OS:** Windows 10 or Windows 11 64-bit
- **CPU:** x86-64-v3 CPU with AVX2 (6+ cores recommended)
- **RAM:** 16 GB minimum, 32 GB recommended
- **GPU:** Direct3D 12 GPU with Shader Model 6.6, Resource Binding Tier 3, and DXR hardware ray tracing (8 GB+ VRAM for Series S profile, 12 GB+ VRAM for Series X profile; tested primarily on NVIDIA RTX, unified DX12 runtime also supports AMD FSR / Intel XeSS)
- **Storage:** SSD recommended for title files and shader caches

---

## First Launch & In-Game Controls

- **First-launch shader compilation:** the initial startup compiles shaders and pipelines (typically 10-30 minutes; do not close the window). Subsequent launches are fast, and changing DLSS/upscaler or preset settings does not invalidate the cache.
- **NVIDIA Shader Heap Fix:** on NVIDIA GPUs, to prevent Device Lost (`0x887A0005`) crashes, the launcher generates `Fix-NVIDIA-ShaderHeap.ps1` in your save folder. Run it once in PowerShell as Administrator.
- **In-game hotkeys:**
  - `F10` - live graphics & runtime settings menu (synced two-way with the launcher)
  - `F9` - performance telemetry HUD (press once for compact FPS/1% low, press twice for full panel with frametime graph, 0.1% low, stutter, CPU threads, GPU temp/RPM, and VRAM pool breakdown, press again to hide)
  - `F7` - first-person camera toggle
  - `Alt+Enter` - borderless / windowed toggle
- **Input:** Keyboard & Mouse and Xbox (XInput) controllers work natively; DualSense / DS4 supported natively or via DS4Windows.

---

## Building from Source

Both the **SIXTY runtime** (`apps/`, `crates/`, `shaders/`) and the **Win32 launcher** (`launcher/`) are 100% open source under **GPL-3.0-or-later**.

### 1. Build the SIXTY runtime (`target/release/vodka.exe`)

Requires Rust (`1.88+`, see `rust-toolchain.toml`) and MSVC Build Tools (Windows x64):

```powershell
# Build the unified DirectX 12 runtime (outputs target/release/vodka.exe)
cargo build --release -p larp

# Download verified official NVIDIA DLSS / Streamline, AMD FSR, Intel XeSS, D3D12 Agility SDK, and SDL3 runtimes
.\scripts\get-runtimes.ps1 -Destination .\target\release

# Run directly from the repository root
.\Run-SIXTY-CLI.ps1 -GameExe "C:\path\to\game_scarlett_master.exe"
```

### 2. Build the Win32 launcher (`launcher.exe`)

```powershell
cd launcher
cargo test
cargo build --release
```

The standalone launcher binary is written to `launcher/target/release/launcher.exe` (`+crt-static`, zero external DLL dependencies). Place it beside `bin\runtime\larp.exe` (or `bin\runtime\vodka.exe`).

---

## Release Verification (`v2.5.4`)

Verify downloaded binaries against `SHA256SUMS.txt` on the [Releases](https://github.com/sixty3dmax/SIXTY/releases) page:

- **`SIXTY-v2.5.4-windows-x64.zip` SHA-256:** `35EDA18F4914803A14844331C19123091DCF46493852EB403B523360E3F72176`
- **`launcher.exe` SHA-256:** `EB8D106C8FD09E50D0BC1711D69ACFB68BAEE65DEBEC8E720858E2D0691846B3`
- **`bin/runtime/larp.exe` SHA-256:** `1964EE128A6D814F0AEB4460189B492C95EDB011C471A601150E24484E0C50B3`
- **`bin/runtime/streamline/sl.interposer.dll` SHA-256:** `B1D7395AEBD7B9722841D64DCF7433680020B6A8E421F851C16D5BA0C2182EDF`
- **`bin/runtime/xess/libxess.dll` SHA-256:** `251659DD84A3E84DE67C886A4186E01F3ECA49B00641906FE38BB6B807E5D5B7`
- **`bin/runtime/SDL3.dll` SHA-256:** `66844F10251CC1C10619ED5D8E4E3224F564900EE6D69BA87D63DE782ADDAE40`

---

## License & Credits

SIXTY (both the runtime in `apps/` / `crates/` / `shaders/` and the launcher wrapper in [`launcher/`](launcher/)) is licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE) and [NOTICE.txt](NOTICE.txt)).

SIXTY is built on top of the work of the upstream compatibility-layer community:
- **[VODKA](https://github.com/skuza-oss/vodka)** by skuza and contributors — direct upstream base for SIXTY.
- **VIctory** (Marvisak & contributors), **XCL** (ivall & contributors), **Darner** (TrustNo1 & contributors), **larp** (`larpcity/larp` & `CNF-larp` & `gamingwithhomie/larp` contributors), **VI-Ultrawide** (outcome), **OceanDrive** (SpaYco & contributors), **GIMZZY**, **DropItLikeItsHot**, **MiniXS**, and **Boxon**.
