//! One isolated ignored hardware gate: no title, no command queue/draw, no saves or real cache.
use super::*;
use std::cell::Cell;
use std::mem::ManuallyDrop;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
};

#[test]
#[ignore = "serial synthetic RTX smoke; run run-synthetic-pso.ps1 with the exact test executable"]
fn real_cached_graphics_pipeline_prewarms_once_for_the_exact_native_key() {
    let fixture = PathBuf::from(
        std::env::var_os("LARP_RC3_SYNTHETIC_DXIL").expect("compile the tiny fixture first"),
    );
    let read_fixture = |leaf: &str| {
        bounded_read(&fixture.join(leaf), 16 << 10)
            .unwrap()
            .expect("oversize fixture")
    };
    let (rs, vs, ps) = (
        read_fixture("root.bin"),
        read_fixture("vs.dxil"),
        read_fixture("ps.dxil"),
    );
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root =
        std::env::temp_dir().join(format!("larp-owned-rc3-pso-{}-{}", std::process::id(), now));
    assert!(
        dir().is_none(),
        "must run as the only test in a new process"
    );
    std::fs::create_dir(&root).unwrap();
    use_pipeline_cache(root.clone());
    assert!(
        live_history_enabled(),
        "opt into the test-only process's history"
    );
    assert!(startup_hot().is_empty());
    // SAFETY: all out-pointers are live, descriptors borrow these three synthetic blobs
    // and the root for a synchronous driver operation; no GPU virtual memory is submitted.
    let mut device: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.unwrap();
    let dev = device.unwrap();
    let fac: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.unwrap();
    let adapter: IDXGIAdapter1 = unsafe { fac.EnumAdapterByLuid(dev.GetAdapterLuid()) }.unwrap();
    let info = unsafe { adapter.GetDesc1() }.unwrap();
    assert_eq!(info.VendorId, 0x10de, "gate requests a real NVIDIA adapter");
    let sig: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, &rs) }.unwrap();
    let native = name("graphics", &rs, &[&vs, &ps], "fixture-rgba8-v1");
    let physical = parse_hex(&native).unwrap();
    let calls = Cell::new(0u32);
    let inject = Cell::new(false);
    let create = |cached: Option<&[u8]>| -> windows::core::Result<ID3D12PipelineState> {
        calls.set(calls.get() + 1);
        if inject.replace(false) {
            std::thread::sleep(Duration::from_millis(55));
        }
        let code = |b: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: b.as_ptr().cast(),
            BytecodeLength: b.len(),
        };
        let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(sig.clone())),
            VS: code(&vs),
            PS: code(&ps),
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        if let Some(b) = cached {
            d.CachedPSO = D3D12_CACHED_PIPELINE_STATE {
                pCachedBlob: b.as_ptr().cast(),
                CachedBlobSizeInBytes: b.len(),
            };
        }
        let result = unsafe { dev.CreateGraphicsPipelineState(&d) };
        // Exactly one retained COM reference for this descriptor; returned PSO owns its own references.
        unsafe { ManuallyDrop::drop(&mut d.pRootSignature) };
        result
    };
    let seed = create(None).unwrap();
    let blob = unsafe { seed.GetCachedBlob() }.unwrap();
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    assert!(!bytes.is_empty() && bytes.len() <= HOT_BLOB_CAP);
    let path = path_of(entries().unwrap(), &native);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut file = header(bytes).to_vec();
    file.extend_from_slice(bytes);
    std::fs::write(&path, file).unwrap();
    drop(blob);
    drop(seed);
    // Ordinary warm hits only the index and makes no driver object.
    let run = || pipeline(&native, "graphics", &create);
    let n = calls.get();
    let (dry, passed, kept) = unless_on_disk(true, None, run);
    assert!(dry.is_err() && passed && !kept && calls.get() == n);
    // 55 ms is intentionally injected INSIDE the cached-create callback to exercise
    // threshold admission. It is not a claimed native GPU/driver duration.
    inject.set(true);
    let (actual, tr) = trace_demand(run);
    assert!(actual.is_ok());
    drop(actual);
    assert_eq!(tr.source, "disk_accepted");
    let logical = "11111111111111111111111111111111";
    assert_eq!(tr.candidate(logical).unwrap().native, physical);
    learn(logical, tr);
    assert!(dirty_history());
    save_history();
    assert!(!dirty_history());
    let persisted = History::parse(
        &bounded_read(&root.join(HOT_FILE), HOT_TAG.len() + MAX_HOT * HOT_RECORD)
            .unwrap()
            .unwrap(),
    );
    assert_eq!(persisted.rows.len(), 1);
    let hint = persisted.rows[0].native;
    assert_eq!(hint, physical);
    let (mismatch, passed, kept) = unless_on_disk(true, Some([0; 16]), run);
    assert!(mismatch.is_err() && passed && !kept);
    let before = calls.get();
    let (made, passed, kept) = unless_on_disk(true, Some(hint), run);
    assert!(!passed && kept && calls.get() == before + 1);
    let slot = OnceLock::new();
    slot.set(made.unwrap()).unwrap();
    let before_draw = calls.get();
    for _ in 0..32 {
        assert!(slot.get().is_some());
    }
    assert_eq!(calls.get(), before_draw);
    println!(
        "synthetic actual NVIDIA {:04x}:{:04x}; accepted blob={} B; indexed warm=0, demand=1 (55 ms fixture delay), exact prime=1, 32 local resident lookups=0 driver creates; no draw/game/timing claim",
        info.VendorId, info.DeviceId, tr.bytes
    );
    drop(slot);
    // Remove exactly the files/directories created here, never descend into an existing cache.
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(path.parent().unwrap()).unwrap();
    std::fs::remove_dir(entries().unwrap()).unwrap();
    std::fs::remove_file(root.join(HOT_FILE)).unwrap();
    std::fs::remove_dir(root).unwrap();
}
