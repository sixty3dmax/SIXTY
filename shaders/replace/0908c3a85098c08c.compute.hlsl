// 0908c3a85098c08c, compute: CS_CloudDensityField (volumetric cloud 3D density field builder).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (8 dwords): ud[1].x = tab0, ud[1].y = tab1
// - s0, s1, space0: immediate samplers (s0 = 2D map sampler, s1 = LUT sampler)
// - t252, space1: descriptor table slot lists
// - ResourceDescriptorHeap: CBV (tab0+3232), Texture2D LUT (tab0+1984),
//   Texture2D cloud maps (tab0+2176, tab0+1888), RWTexture3D<float4> dst (tab1+0)
//
// 4K Optimizations (100% visual-preserving):
// - Shares 4-tap mapA RGBA fetches when uniform blur radii match (r0 == r1 or r2 == r0 / r1).
// - Independently guards l0 (cA.x > 0) and l1 (cA.y > 0) LUT lookups to avoid wasted LUT fetches.
// - Adds [branch] on wave-uniform h < 0.5f height splits.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

ByteAddressBuffer t_tables : register(t252, space1);

#include "view_heap_layout.hlsli"
static const uint NULL_VIEW_SLOT = NULL_SLOT;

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
    return ResourceDescriptorHeap[slot];
}

static const float2 kOffsets[4] = {
    float2( 1.0f,  1.0f),
    float2(-1.0f,  1.0f),
    float2(-1.0f, -1.0f),
    float2( 1.0f, -1.0f),
};

float eval_ch0(Texture2D<float4> lutTex, float2 xy, float h)
{
    float l0 = (xy.x > 0.0f) ? lutTex.SampleLevel(s1, float2(xy.x, h), 0.0f).x : 0.0f;
    float l1 = (xy.y > 0.0f) ? lutTex.SampleLevel(s1, float2(xy.y, h), 0.0f).y : 0.0f;
    return max(l0, l1);
}

[WaveSize(32)]
[numthreads(4, 4, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    const uint tab0 = ud[1].x;
    const uint tab1 = ud[1].y;

    uint cbBase;
    ByteAddressBuffer cb = open_cbv(tab0, 3232u, cbBase);

    uint4 dimsRaw   = cb.Load4(cbBase + 2272u);
    float4 shearRaw = asfloat(cb.Load4(cbBase + 2832u));

    float3 invDim = float3(
        1.0f / float(dimsRaw.y),
        1.0f / float(dimsRaw.z),
        1.0f / float(dimsRaw.w));

    float3 uvw = (float3(dtid) + 0.5f) * invDim;
    float h = uvw.z;
    float2 baseUV = mad(shearRaw.zw, h, uvw.xy);

    Texture2D<float4> lutTex = ResourceDescriptorHeap[min(table_word(tab0, 1984u), NULL_VIEW_SLOT)];
    Texture2D<float4> mapA   = ResourceDescriptorHeap[min(table_word(tab0, 2176u), NULL_VIEW_SLOT)];
    Texture2D<float4> mapB   = ResourceDescriptorHeap[min(table_word(tab0, 1888u), NULL_VIEW_SLOT)];

    // Center sample.
    float4 cA = saturate(mapA.SampleLevel(s0, baseUV, 0.0f));
    float  out0 = eval_ch0(lutTex, cA.xy, h);
    float  out1 = (cA.z > 0.0f) ? lutTex.SampleLevel(s1, float2(cA.z, h), 0.0f).z : 0.0f;

    float out2 = 0.0f;
    float out3 = 0.0f;
    [branch]
    if (h < 0.5f)
    {
        if (cA.w > 0.0f)
        {
            out2 = lutTex.SampleLevel(s1, float2(cA.w, h), 0.0f).w;
        }
    }
    else
    {
        float cB = saturate(mapB.SampleLevel(s0, baseUV, 0.0f).x);
        if (cB > 0.0f)
        {
            out3 = lutTex.SampleLevel(s1, float2(cB, h), 0.0f).w;
        }
    }

    // Per-channel optional 5-tap diagonal box blur, sharing mapA taps when radii match.
    float r0 = asfloat(cb.Load(cbBase + 3012u));
    float r1 = asfloat(cb.Load(cbBase + 3124u));
    float r2 = (h < 0.5f) ? asfloat(cb.Load(cbBase + 3236u)) : 0.0f;

    bool share01 = (r0 > 0.0f) && (r1 == r0);
    bool share02 = (r0 > 0.0f) && (r2 == r0);
    bool share12 = !share02 && (r1 > 0.0f) && (r2 == r1);

    [branch]
    if (r0 > 0.0f)
    {
        float2 stepUV = invDim.xy * r0;
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            float4 s = saturate(mapA.SampleLevel(s0, mad(kOffsets[i], stepUV, baseUV), 0.0f));
            out0 += eval_ch0(lutTex, s.xy, h);
            if (share01 && (s.z > 0.0f))
            {
                out1 += lutTex.SampleLevel(s1, float2(s.z, h), 0.0f).z;
            }
            if (share02 && (s.w > 0.0f))
            {
                out2 += lutTex.SampleLevel(s1, float2(s.w, h), 0.0f).w;
            }
        }
        out0 *= 0.2f;
        if (share01) { out1 *= 0.2f; }
        if (share02) { out2 *= 0.2f; }
    }

    [branch]
    if ((r1 > 0.0f) && !share01)
    {
        float2 stepUV = invDim.xy * r1;
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            float4 s = saturate(mapA.SampleLevel(s0, mad(kOffsets[i], stepUV, baseUV), 0.0f));
            if (s.z > 0.0f)
            {
                out1 += lutTex.SampleLevel(s1, float2(s.z, h), 0.0f).z;
            }
            if (share12 && (s.w > 0.0f))
            {
                out2 += lutTex.SampleLevel(s1, float2(s.w, h), 0.0f).w;
            }
        }
        out1 *= 0.2f;
        if (share12) { out2 *= 0.2f; }
    }

    [branch]
    if (h < 0.5f)
    {
        [branch]
        if ((r2 > 0.0f) && !share02 && !share12)
        {
            float2 stepUV = invDim.xy * r2;
            [unroll]
            for (int i = 0; i < 4; ++i)
            {
                float sw = saturate(mapA.SampleLevel(s0, mad(kOffsets[i], stepUV, baseUV), 0.0f).w);
                if (sw > 0.0f)
                {
                    out2 += lutTex.SampleLevel(s1, float2(sw, h), 0.0f).w;
                }
            }
            out2 *= 0.2f;
        }
    }
    else
    {
        float r3 = asfloat(cb.Load(cbBase + 3348u));
        [branch]
        if (r3 > 0.0f)
        {
            float2 stepUV = invDim.xy * r3;
            [unroll]
            for (int i = 0; i < 4; ++i)
            {
                float sb = saturate(mapB.SampleLevel(s0, mad(kOffsets[i], stepUV, baseUV), 0.0f).x);
                if (sb > 0.0f)
                {
                    out3 += lutTex.SampleLevel(s1, float2(sb, h), 0.0f).w;
                }
            }
            out3 *= 0.2f;
        }
    }

    RWTexture3D<float4> dstTex = ResourceDescriptorHeap[min(table_word(tab1, 0u), NULL_VIEW_SLOT)];
    dstTex[dtid] = float4(out0, out1, out2, out3);
}
