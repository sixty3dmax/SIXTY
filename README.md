# SIXTY

**[Join SIXTY on Fluxer](https://fluxer.gg/elq1WvIc)** · **[Play on DODGED](https://getdodged.com/)** *(referral code: `76193`)*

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

## Where to Download & Get Automatic Updates

All official SIXTY builds and automatic updates are distributed through **[DODGED](https://getdodged.com/)** ([GitHub](https://github.com/getdodged/dodged)), an open-source P2P desktop client.

We publish current builds and automatic updates there because DODGED distributes releases over P2P without central file servers, verifies every file cryptographically against the release manifest, isolates the runtime inside a **Windows AppContainer sandbox**, and lets you mount your existing local title files read-only.

### Quick Start (Free / $0, no account required)

1. **Install DODGED (`v0.1.34+`):** download from [getdodged.com](https://getdodged.com/) or the [official DODGED GitHub Release](https://github.com/getdodged/dodged/releases/latest).
2. **Subscribe to the curator:** open **Home -> Curator board** in DODGED and click **Subscribe** on **Curator `№3 · 42e63a9f`**. *(DODGED has no central store; subscribing to a curator populates the feed.)*

![DODGED Curator Setup](docs/curator-setup.png)

3. **Download SIXTY:** open the **`[SIXTY]`** release from the feed, click **Download**, and enter referral code **`76193`** when prompted (completely free, `$0`).
4. **Point to your local files:** click **Choose local folder** to mount your existing local title files folder **read-only** (your original files are never modified; saves, settings, and shader caches stay in a separate persistent folder).

**Direct DODGED link:**
```text
dodged://-239/8cd446d04f5e527abb9b6445f7d697017ac53c0e2195e2ed487c10d7539e52e3
```

> **Note:** Check the [Releases](https://github.com/sixty3dmax/SIXTY/releases) page for changelogs and exact `SHA256SUMS.txt` / `manifestHash` verification digests for every build distributed via DODGED.

---

## What's New in SIXTY (on top of VODKA)

- **CPU & Frame-Pacing Pass (RC3):** 13 targeted CPU allocation, copy, and frame-pacing fixes eliminating redundant frame-prep overhead and long single-frame stalls.
- **Rendering & Stability Fixes:**
  - Restores Variable Rate Shading (VRS) state cleanly across command-list splits.
  - Fixes wet-asphalt specular/LUT precision artifacts in tiled PBR shaders.
  - Volumetric fog wave-broadcast cleanup, RCAS and DLSS-G scratch reclamation, and Reflex/XeFG pacing ownership fix.
- **Unified DirectX 12 Runtime:** single runtime with NVIDIA DLSS, AMD FSR, Intel XeSS, `Native 100% (DLAA / AA only)`, Ray-Traced GI preserved, and uncapped FPS.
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
  - `F9` - GPU / VRAM / FPS stats overlay
  - `F7` - first-person camera toggle
  - `Alt+Enter` - borderless / windowed toggle
- **Input:** Keyboard & Mouse and Xbox (XInput) controllers work natively; DualSense / DS4 supported natively or via DS4Windows.

---

## Building the Launcher from Source

The full Rust source for `launcher.exe` and the AppContainer runtime patch live in [`launcher/`](launcher/):

```powershell
cd launcher
cargo test
cargo build --release
```

The release binary is written to `launcher/target/release/launcher.exe` (`+crt-static`, zero external DLL dependencies).

---

## Release Verification (`v2.3` / Release #7)

Verify downloaded binaries against the published hashes (see also `SHA256SUMS.txt` on the [Releases](https://github.com/sixty3dmax/SIXTY/releases) page):

- **DODGED Record (`GameKey`):** `8cd446d04f5e527abb9b6445f7d697017ac53c0e2195e2ed487c10d7539e52e3`
- **Release #7 `manifestHash`:** `4ad682c27423bb4dcd7349c7b385aa9dcff9265292afb94f12eeb4259f7bfd61`
- **`launcher.exe` SHA-256:** `09DAB06D3067019449571C936A84AA66D8667F9B15433887B2F9BF44A320CC0E`
- **`bin/runtime/larp.exe` SHA-256:** `854A66BE3F74CDD5C10DC3B58D7F8335B725A8E297957EC1B2360835FB2BF09F`

---

## License & Credits

The launcher wrapper in [`launcher/`](launcher/) is licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE) and [NOTICE.txt](NOTICE.txt)).

SIXTY is built on top of the work of the upstream compatibility-layer community:
- **[VODKA](https://github.com/skuza-oss/vodka)** by skuza and contributors — direct upstream base for SIXTY.
- **VIctory** (Marvisak & contributors), **XCL** (ivall & contributors), **Darner** (TrustNo1 & contributors), **larp** (`larpcity/larp` & `CNF-larp` & `gamingwithhomie/larp` contributors), **VI-Ultrawide** (outcome), **OceanDrive** (SpaYco & contributors), **GIMZZY**, **DropItLikeItsHot**, **MiniXS**, and **Boxon**.
