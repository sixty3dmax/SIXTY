// Shared HLSL 6.6 runtime & vehicle PBR math library for the Vehicle Deferred (_34f92402) PS family:
//   - 19acd330dacc8f32.pixel.hlsl (PS_VehicleLiveryOffDetailMapsOffDeferred_NoDeform_34f92402)
//   - 3b8e20bfbc47af72.pixel.hlsl (PS_VehicleLiveryOffOnlyDeferred_34f92402)
//   - 4b3d2c8f7a15e7a1.pixel.hlsl (PS_VehicleLiveryOnDetailMapsOffDeferred_NoDeform_34f92402)
//   - 2af15279e972b948.pixel.hlsl (PS_VehicleLiveryOffOnlyDeferred_NoDeform_34f92402)
//   - 8866d7d19733564c.pixel.hlsl (PS_VehicleLiveryOffDetailMapsOffDeferred_NoDeform_34f92402, alt layout)
//
// Universal interface (matches translation 1:1 on both LARP_HOST_NVIDIA=1 and LARP_HOST_NVIDIA=0):
// - b0, space0: UserData (16 dwords; universal #2811 USER_ZERO at ud[0].x):
//     ud[2+z].x = tabA, ud[2+z].y = tabB, ud[2+z].z = tabC, ud[3+z].z = matOff
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - SamplerDescriptorHeap[64, 67, 71, 75]
// - OSG1: SV_Target0..3 (float4), SV_Target4 (float2), SV_Target5 (float4)

#ifndef LARP_VEHICLE_DEFERRED_INCLUDED
#define LARP_VEHICLE_DEFERRED_INCLUDED

// Quad sample mask support (matches larp_shader::emit::shader::Shader::kill_by_quad_mask):
// When compiled with -DLARP_QUAD_MASK=1 (for <hash>.pixel.quad.dxil), translate_quad_masked()
// allocates USER_QUAD_MASK (Other(265) = 0x109) at dword 17 (ud[4].y) on BOTH NV=1 and NV=0
// (b0 space0 = 20 dwords = uint4 ud[5] on both NV=1 and NV=0; NV=1 places USER_ZERO at dword 18).
#ifdef LARP_QUAD_MASK
cbuffer UserData : register(b0, space0)
{
    uint4 ud[5];
};
#else
cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
};
#endif

#ifndef LARP_QUAD_MASK_ROW
#define LARP_QUAD_MASK_ROW 4u
#endif
#ifndef LARP_QUAD_MASK_COMP
#define LARP_QUAD_MASK_COMP y
#endif

void vehicle_quad_mask_kill(float4 svPos, uint z)
{
#ifdef LARP_QUAD_MASK
    uint mask = ud[LARP_QUAD_MASK_ROW + z].LARP_QUAD_MASK_COMP;
    uint bit  = (uint(svPos.x) & 1u) | ((uint(svPos.y) & 1u) << 1u);
    if (((mask >> bit) & 1u) == 0u)
        discard;
#endif
}

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

#include "view_heap_layout.hlsli"
static const uint VIEW_TITLE_LIMIT = TITLE_LIMIT;
static const uint NULL_VIEW_SLOT   = NULL_SLOT;
static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    return min(max(off, base_off + off), RAW_MAX_OFFSET);
}

uint raw_off_min(uint base_off, uint off)
{
    return min(base_off + off, RAW_MAX_OFFSET);
}

uint title_slot(uint idx)
{
    return min(idx & 0x07ffffffu, VIEW_TITLE_LIMIT);
}

float safe_rcp_inf(float d)
{
    float r = rcp(d);
    return isinf(r) ? abs(r) : r;
}

float safe_rcp(float d)
{
    return (d != 0.0f) ? rcp(d) : 0.0f;
}

float safe_rsqrt(float x)
{
    return (x > 0.0f) ? rsqrt(x) : 0.0f;
}

// 1-sided zero guard when `finite_a` is provably finite and `maybe_inf_b` may be +/-Inf
// (bit-exact with GCN v_mul_legacy_f32 at half the fcmp/or cost).
float lmul_f(float finite_a, float maybe_inf_b)
{
    return (finite_a == 0.0f) ? 0.0f : (finite_a * maybe_inf_b);
}

float lmul(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

float med3(float a, float b, float c)
{
    return max(min(a, b), min(max(a, b), c));
}

float rdn_frac(float x)
{
    float r = frac(x);
    return (r >= 1.0f) ? asfloat(0x3f7fffffu) : r;
}

uint ubfe(uint val, uint off, uint width)
{
    return (width >= 32u) ? (val >> off) : ((val >> off) & ((1u << width) - 1u));
}

uint wave_first_safe(uint v)
{
    uint w = WaveReadLaneFirst(v);
    return IsHelperLane() ? v : w;
}

// 3x3 cellular Voronoi hash for vehicle metallic paint flakes (bit-exact with console 24-bit LCG).
// Fully unrolled with precomputed X-column hashes (3x fewer X hashes, 0 dynamic loop branches, 0 alloca).
void voronoi_flake_cell(float2 p, out uint bestX, out uint bestY)
{
    float2 fl = floor(p);
    float2 fr = float2(rdn_frac(p.x), rdn_frac(p.y));
    float  minD2 = 1.0f;
    bestX = 0u;
    bestY = 0u;

    uint  gx0 = (uint)(fl.x - 1.0f);
    uint  gx1 = (uint)(fl.x);
    uint  gx2 = (uint)(fl.x + 1.0f);
    uint  hx0 = (gx0 & 0xffffffu) * 12616645u + 1013904223u;
    uint  hx1 = (gx1 & 0xffffffu) * 12616645u + 1013904223u;
    uint  hx2 = (gx2 & 0xffffffu) * 12616645u + 1013904223u;
    float dx0 = -1.0f - fr.x;
    float dx1 =  0.0f - fr.x;
    float dx2 =  1.0f - fr.x;

    [unroll]
    for (int oy = -1; oy <= 1; ++oy)
    {
        uint  gy  = (uint)(fl.y + (float)oy);
        uint  hy  = (gy & 0xffffffu) * 12616645u + 1013904223u;
        uint  hyM = hy & 0xffffffu;
        float dy0 = (float)oy - fr.y;

        [unroll]
        for (int ox = 0; ox < 3; ++ox)
        {
            uint  gx = (ox == 0) ? gx0 : ((ox == 1) ? gx1 : gx2);
            uint  hx = (ox == 0) ? hx0 : ((ox == 1) ? hx1 : hx2);
            float dx = (ox == 0) ? dx0 : ((ox == 1) ? dx1 : dx2);
            uint  a  = hyM * 12616645u + hx;
            uint  b  = (a & 0xffffffu) * 12616645u + hy;
            uint  a1 = a ^ (a >> 12u);
            uint  b1 = b ^ (b >> 12u);
            uint  c  = (b1 & 0xffffffu) * 12616645u + a1;
            uint  d  = (c & 0xffffffu) * 12616645u + b1;
            float rx = mad(asfloat(0x33800000u), (float)((c & 0xffffffu) ^ (c >> 12u)), dx);
            float ry = mad(asfloat(0x33800000u), (float)((d & 0xffffffu) ^ (d >> 12u)), dy0);
            float d2 = mad(rx, rx, ry * ry);
            if (d2 <= minD2)
            {
                minD2 = d2;
                bestX = gx;
                bestY = gy;
            }
        }
    }
}

struct VehiclePSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
    float2 rt4 : SV_Target4;
    float4 rt5 : SV_Target5;
};

#endif
