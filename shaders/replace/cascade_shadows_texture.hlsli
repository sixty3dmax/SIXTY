// Shared HLSL 6.6 implementation for PS_CascadeShadows_texture (alpha-tested shadow map pass):
//   - 3084ebdc38f9b9ec.pixel.hlsl (PS_CascadeShadows_texture_a14f0f80, ~0.95 ms city / 1.85 ms max)
//   - 41a3abc010f0e04d.pixel.hlsl (PS_CascadeShadows_texture_04fe460e, ~0.44 ms avg / 0.60 ms max)
//
// Byte-verified 100% identical DXIL between both hashes (0 lines diff).
// Interface (matches translation 1:1):
// - b0, space0: UserData (universal 16 dwords; ud[0].x is always 0 on NVIDIA & AMD/Intel):
//     ud[2+z].x = tabA, ud[2+z].y = tabB, ud[3+z].z = matOff
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - SamplerDescriptorHeap[67]
// - ISG1: SV_Position (reg 0, xyzw), TEXCOORD0 (reg 1, xy), COLOR0 (reg 2, xyzw, w used)
// - OSG1: none (depth-only alpha-test discard)
//
// Optimizations vs translated DXIL:
// - Eliminates WQM live-quad emulation (isHelperLane + 2x QuadOp + branch + duplicate discard) -> native SM 6.6 discard.
// - Universal #2811 USER_ZERO (ud[0].x) defeats NVIDIA stale root-constant corruption on MS->PS shadow draws.
// - Uses view_heap_layout.hlsli for portable 1M/2M descriptor heap limits.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
};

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
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, RAW_MAX_OFFSET);
}

struct PSInput
{
    noperspective float4 pos  : SV_Position;
    linear float2        tc0  : TEXCOORD0;
    linear float4        col0 : COLOR0;
};

void main(PSInput input)
{
    const uint  z      = ud[0].x;
    const uint4 u2     = ud[2u + z];
    const uint4 u3     = ud[3u + z];
    const uint  tabA   = u2.x;
    const uint  tabB   = u2.y;
    const uint  matOff = u3.z;

    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 1856u, matBase);
    uint texSlot = min(matBuf.Load(raw_off(matBase, matOff)) & 0x07ffffffu, VIEW_TITLE_LIMIT);

    Texture2D<float4> alphaTex = ResourceDescriptorHeap[texSlot];
    SamplerState samp67 = SamplerDescriptorHeap[67];
    float texAlpha = alphaTex.Sample(samp67, input.tc0).a;

    uint scaleBase;
    ByteAddressBuffer scaleBuf = open_raw(tabB, 32u, scaleBase);
    float scale = asfloat(scaleBuf.Load(raw_off(scaleBase, 0u)));

    uint refBase;
    ByteAddressBuffer refBuf = open_raw(tabA, 1024u, refBase);
    float alphaRef = asfloat(refBuf.Load(raw_off(refBase, 16u)));

    if (alphaRef > ((input.col0.w * scale) * 2.0f * texAlpha))
    {
        discard;
    }
}
