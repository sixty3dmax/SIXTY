// SPDX-License-Identifier: GPL-3.0-or-later

//! Lightweight DXGI adapter & VRAM detection (zero D3D12 context creation before the game starts).
//! Uses `IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)` with fallback to
//! `IDXGIFactory1::EnumAdapters1`, skipping software adapters.

use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, CreateDXGIFactory2, IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
    DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
};

pub const VENDOR_NVIDIA: u32 = 0x10DE;
pub const VENDOR_AMD: u32 = 0x1002;
pub const VENDOR_INTEL: u32 = 0x8086;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Other(u32),
}

impl GpuVendor {
    pub fn from_pci(id: u32) -> Self {
        match id {
            VENDOR_NVIDIA => Self::Nvidia,
            VENDOR_AMD => Self::Amd,
            VENDOR_INTEL => Self::Intel,
            other => Self::Other(other),
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD Radeon",
            Self::Intel => "Intel",
            Self::Other(_) => "Other GPU",
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: GpuVendor,
    pub vram_mib: u64,
}

impl GpuInfo {
    pub fn vram_gib(&self) -> f64 {
        self.vram_mib as f64 / 1024.0
    }

    pub fn vram_label(&self) -> String {
        if self.vram_mib == 0 {
            "Shared memory (UMA)".to_owned()
        } else {
            format!("{:.1} GB VRAM", self.vram_gib())
        }
    }

    /// Recommended Xbox console preset based on dedicated VRAM:
    /// Series S for <= 10 GiB (6-10 GB cards), Series X for >= 12 GiB.
    pub fn recommended_series_s(&self) -> bool {
        self.vram_mib < 11_264
    }

    /// Recommended initial `stream_budget` (MiB) on a brand-new profile:
    /// 16+ GB -> default (""), 12 GB (Series X) -> "3000", 8-10 GB -> "2500", 6 GB -> "1500".
    pub fn recommended_stream_budget(&self) -> &'static str {
        if self.vram_mib == 0 || self.vram_mib >= 14_336 {
            ""
        } else if self.vram_mib >= 11_264 {
            "3000"
        } else if self.vram_mib >= 7_168 {
            "2500"
        } else {
            "1500"
        }
    }
}

/// Detects the primary high-performance hardware adapter via DXGI.
pub fn detect_primary_gpu() -> GpuInfo {
    probe_dxgi6()
        .or_else(probe_dxgi1)
        .unwrap_or_else(|| GpuInfo {
            name: "Unknown GPU (DXGI unavailable)".to_owned(),
            vendor: GpuVendor::Other(0),
            vram_mib: 8192,
        })
}

fn describe_hardware_adapter(adapter: &IDXGIAdapter1) -> Option<GpuInfo> {
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
        return None;
    }
    let name_end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..name_end])
        .trim()
        .to_owned();
    Some(GpuInfo {
        name,
        vendor: GpuVendor::from_pci(desc.VendorId),
        vram_mib: (desc.DedicatedVideoMemory as u64) >> 20,
    })
}

fn probe_dxgi6() -> Option<GpuInfo> {
    let factory: IDXGIFactory6 =
        unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.ok()?;
    for idx in 0..16u32 {
        let Ok(adapter) = (unsafe {
            factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                idx,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            )
        }) else {
            break;
        };
        if let Some(info) = describe_hardware_adapter(&adapter) {
            return Some(info);
        }
    }
    None
}

fn probe_dxgi1() -> Option<GpuInfo> {
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    let mut best: Option<GpuInfo> = None;
    for idx in 0..16u32 {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(idx) }) else {
            break;
        };
        if let Some(info) = describe_hardware_adapter(&adapter) {
            let replace = match &best {
                None => true,
                Some(prev) => info.vram_mib > prev.vram_mib,
            };
            if replace {
                best = Some(info);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_recommendations_match_card_tiers() {
        let rtx5070ti = GpuInfo {
            name: "RTX 5070 Ti".into(),
            vendor: GpuVendor::Nvidia,
            vram_mib: 16_000,
        };
        assert!(!rtx5070ti.recommended_series_s());
        assert_eq!(rtx5070ti.recommended_stream_budget(), "");

        let rtx4070 = GpuInfo {
            name: "RTX 4070".into(),
            vendor: GpuVendor::Nvidia,
            vram_mib: 12_000,
        };
        assert!(!rtx4070.recommended_series_s());
        assert_eq!(rtx4070.recommended_stream_budget(), "3000");

        let rtx4060 = GpuInfo {
            name: "RTX 4060".into(),
            vendor: GpuVendor::Nvidia,
            vram_mib: 8_000,
        };
        assert!(rtx4060.recommended_series_s());
        assert_eq!(rtx4060.recommended_stream_budget(), "2500");

        let rtx2060 = GpuInfo {
            name: "RTX 2060".into(),
            vendor: GpuVendor::Nvidia,
            vram_mib: 6_000,
        };
        assert!(rtx2060.recommended_series_s());
        assert_eq!(rtx2060.recommended_stream_budget(), "1500");

        let apu = GpuInfo {
            name: "AMD Radeon Graphics".into(),
            vendor: GpuVendor::Amd,
            vram_mib: 0,
        };
        assert_eq!(apu.vram_label(), "Shared memory (UMA)");
    }
}
