// fd46520032208bed, compute: BilateralGrid_CS_ComputeLuminanceBilateralGrid_fd055897.
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (8 dwords): ud[1].x = tab0, ud[1].y = tab1
// - s0, space0: linear clamp sampler
// - t252, space1: descriptor table slot lists
// - t253, space1: raw view byte shifts
// - ResourceDescriptorHeap:
//     tab0 + 4 (slot 4, +16 B): ByteAddressBuffer bufExposure (raw view with shift)
//     tab1 + 0 (slot 0,  +0 B): Texture2D<float4> texLUT (exposure/grading params)
//     tab1 + 1 (slot 1,  +4 B): Texture2D<float4> texScene
//     tab1 + 2 (slot 2,  +8 B): Texture2D<float4> texOverlay
//     tab1 + 3 (slot 3, +12 B): RWTexture3D<float4> uavGrid
//     tab1 + 4 (slot 4, +16 B): CBV cb
//
// Optimizations (100% 1:1 faithful):
// - Hoists loop-invariant LUT loads (2,0)/(3,0), exposure load, and 6-point color
//   gradient setup out of the 8x8 pixel loop.
// - Hoists vertical color gradient out of the inner X loop.
// - Replaces 128 per-thread LDS seq_cst atomics with plain writes into each
//   thread's disjoint 32-dword LDS slice, synchronized with one GroupMemoryBarrierWithGroupSync().
// - Native Wave32-friendly (no forced WaveSize(64)).

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

SamplerState s0 : register(s0, space0);

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

#include "view_heap_layout.hlsli"

static const uint SHIFT_MAX_SLOT = 2097151u;

uint table_word(uint tabBase, uint slotIdx)
{
    return t_tables.Load(tabBase + (slotIdx << 2u));
}

uint view_slot(uint tabBase, uint slotIdx)
{
    return min(table_word(tabBase, slotIdx), NULL_SLOT);
}

ByteAddressBuffer open_cbv(uint tabBase, uint slotIdx, out uint baseOff)
{
    uint w = table_word(tabBase, slotIdx);
    bool hi = (w >> 31u) != 0u;
    baseOff = hi ? (w << 4u) : 0u;
    return ResourceDescriptorHeap[min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
}

ByteAddressBuffer open_raw(uint tabBase, uint slotIdx, out uint baseOff)
{
    uint w = table_word(tabBase, slotIdx);
    bool hi = (w >> 31u) != 0u;
    baseOff = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    return ResourceDescriptorHeap[min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
}

groupshared uint g_bins[64][32];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    const uint tab0 = (ud[1].x >> 5u) << 2u;
    const uint tab1 = (ud[1].y >> 5u) << 2u;

    Texture2D<float4> texLUT     = ResourceDescriptorHeap[view_slot(tab1, 0u)];
    Texture2D<float4> texScene   = ResourceDescriptorHeap[view_slot(tab1, 1u)];
    Texture2D<float4> texOverlay = ResourceDescriptorHeap[view_slot(tab1, 2u)];

    uint expBase;
    ByteAddressBuffer bufExposure = open_raw(tab0, 4u, expBase);

    uint cbBase;
    ByteAddressBuffer cb = open_cbv(tab1, 4u, cbBase);

    const uint tx = gidx & 7u;
    const uint ty = (gidx >> 3u) & 7u;
    const uint sliceIdx = (tx << 3u) + ty;

    // Clear this thread's private 32-bin histogram slice.
    [unroll]
    for (uint b = 0u; b < 32u; ++b)
    {
        g_bins[sliceIdx][b] = 0u;
    }

    // Load loop-invariant LUT and exposure data.
    const float4 lut4     = texLUT.Load(int3(4, 0, 0));
    const float  minLum   = lut4.y;
    const float  maxLum   = lut4.z;
    const float3 lut2     = texLUT.Load(int3(2, 0, 0)).rgb;
    const float3 lut3     = texLUT.Load(int3(3, 0, 0)).rgb;
    const float  exposure = asfloat(bufExposure.Load(expBase));

    // Load constant buffer parameters.
    const uint2  c0u  = cb.Load2(cbBase + 0u);
    const bool   hasOverlay = (c0u.x != 0u);
    const float  c0x  = asfloat(c0u.x);
    const float  c0y  = asfloat(c0u.y);
    const float4 c16  = asfloat(cb.Load4(cbBase + 16u));
    const uint   c44u = cb.Load(cbBase + 44u);
    const bool   hasVig = (c44u != 0u);
    const float  c44  = asfloat(c44u);
    const float4 c48  = asfloat(cb.Load4(cbBase + 48u));
    const float4 c64  = asfloat(cb.Load4(cbBase + 64u));
    const float4 c80  = asfloat(cb.Load4(cbBase + 80u));
    const float4 c96  = asfloat(cb.Load4(cbBase + 96u));
    const float4 c112 = asfloat(cb.Load4(cbBase + 112u));
    const float4 c128 = asfloat(cb.Load4(cbBase + 128u));
    const float4 c144 = asfloat(cb.Load4(cbBase + 144u));
    const float4 c160 = asfloat(cb.Load4(cbBase + 160u));
    const float4 c176 = asfloat(cb.Load4(cbBase + 176u));
    const float4 c192 = asfloat(cb.Load4(cbBase + 192u));
    const float4 c208 = asfloat(cb.Load4(cbBase + 208u));
    const float  c224 = asfloat(cb.Load(cbBase + 224u));
    const uint4  c240u = cb.Load4(cbBase + 240u);
    const float2 invSize = asfloat(c240u.xy);
    const uint   imgW = c240u.z;
    const uint   imgH = c240u.w;

    const float logMin      = log2(minLum + 1e-8f);
    const float logMax      = log2(maxLum + 1e-8f);
    const float logRange    = max(1e-8f, logMax - logMin);
    const float invLogRange = rcp(logRange);

    // Precompute loop-invariant vertical & horizontal color-grading endpoints.
    const float3 vTop  = max(c224, mad(c144.x, lut2.z, c112.xyz));
    const float3 vBot  = max(c224, mad(c128.z, lut2.x, c80.xyz));
    const float3 vMid0 = max(c224, mad(c128.w, lut2.y, c96.xyz));
    const float3 vMid  = mad(c208.z, mad(vTop + vBot, 0.5f, -vMid0), vMid0);
    const float3 dv0   = vMid - vBot;
    const float3 dv1   = vTop - vMid;

    const float3 hLeft  = max(c224, mad(c192.w, lut3.x, c144.yzw));
    const float3 hRight = max(c224, mad(c208.y, lut3.z, c176.yzw));
    const float3 hMid0  = max(c224, mad(c208.x, lut3.y, c160.yzw));
    const float3 hMid   = mad(c208.w, mad(hRight + hLeft, 0.5f, -hMid0), hMid0);
    const float3 dh0    = hMid - hLeft;
    const float3 dh1    = hRight - hMid;

    const uint baseX = (gid.x << 6u) + tx;
    const uint baseY = (gid.y << 6u) + ty;

    // 8x8 strided tile traversal covering a 64x64 pixel block per threadgroup.
    for (uint iy = 0u; iy < 64u; iy += 8u)
    {
        const uint y = baseY + iy;
        if (y >= imgH)
        {
            continue;
        }
        const float fy  = float(y) + 0.5f;
        const float uvY = invSize.y * fy;
        const float dy  = mad(invSize.y, fy, -c16.y);

        const float tV0 = saturate(c80.w + saturate(c128.y * uvY));
        const float tV1 = saturate(saturate(c128.x * saturate(mad(invSize.y, fy, -c96.w))) - c112.w);
        const float3 vLo   = mad(dv0, tV0, vBot);
        const float3 vHi   = mad(dv1, tV1, vMid);
        const float3 vGrad = mad(vHi - vLo, uvY, vLo);

        for (uint ix = 0u; ix < 64u; ix += 8u)
        {
            const uint x = baseX + ix;
            if (x >= imgW)
            {
                continue;
            }
            const float fx  = float(x) + 0.5f;
            const float uvX = invSize.x * fx;

            const float3 sceneRGB = texScene.SampleLevel(s0, float2(uvX, uvY), 0.0f).rgb;

            const float tH0 = saturate(c160.x + saturate(c192.z * uvX));
            const float tH1 = saturate(saturate(c192.y * saturate(mad(invSize.x, fx, -c176.x))) - c192.x);
            const float3 hLo   = mad(dh0, tH0, hLeft);
            const float3 hHi   = mad(dh1, tH1, hMid);
            const float3 hGrad = mad(hHi - hLo, uvX, hLo);

            float3 rgb = (vGrad * sceneRGB) * hGrad;

            if (hasOverlay)
            {
                float vig = 0.0f;
                if (hasVig)
                {
                    const float dx = uvX - c16.x;
                    const float rx = c16.z * mad(c48.y, dy, c48.x * dx);
                    const float ry = c16.w * mad(c48.w, dy, c48.z * dx);
                    const float d2 = mad(rx, rx, mad(ry, ry, -c64.x));
                    const float s  = max(0.0f, c64.w * d2);
                    float f;
                    if (s < 1.0f)
                    {
                        f = 1.0f - exp2(-10.0f * s);
                    }
                    else
                    {
                        float tail = (s > 1.0f) ? exp2(10.0f * (s - 2.0f)) : 0.0f;
                        f = 0.9980499744415283f + tail;
                    }
                    vig = c44 * f;
                }
                const float  blend = saturate(mad(saturate(vig), c0y, c0x));
                const float3 ovRGB = texOverlay.SampleLevel(s0, float2(uvX, uvY), 0.0f).rgb;
                rgb = mad(ovRGB - rgb, blend, rgb);
            }

            const float3 expRgb = rgb * exposure;
            const float  lumRaw = mad(0.07209999859333038f, expRgb.b,
                                      mad(0.21250000596046448f, expRgb.r,
                                          0.715399980545044f * expRgb.g));
            const float lum     = min(max(minLum, lumRaw), maxLum);
            const float diffLog = log2(lum + 1e-8f) - logMin;
            const float normLog = (diffLog == 0.0f) ? 0.0f : (invLogRange * diffLog);
            const float normSat = saturate(normLog);

            const float binF = 31.0f * normSat;
            float fracW = frac(binF);
            fracW = (fracW >= 1.0f) ? asfloat(0x3f7fffffu) : fracW;
            const float w0 = 1.0f - fracW;
            const float w1 = fracW;

            const uint bin0 = min(31u, (uint)binF);
            const uint bin1 = min(31u, bin0 + 1u);

            const float valScaled = 512.0f * normLog;
            const uint  pack0 = ((uint)(valScaled * w0) << 16u) | ((uint)(512.0f * w0) & 0xFFFFu);
            const uint  pack1 = ((uint)(valScaled * w1) << 16u) | ((uint)(512.0f * w1) & 0xFFFFu);

            // Private per-thread slice: no atomics required.
            g_bins[sliceIdx][bin0] += pack0;
            g_bins[sliceIdx][bin1] += pack1;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // Reduce all 64 thread slices into the 32 bilateral grid depth bins.
    if (gidx < 32u)
    {
        const float rangeBack = rcp(invLogRange);
        float sumW   = 0.0f;
        float sumVal = 0.0f;

        [loop]
        for (uint t = 0u; t < 64u; ++t)
        {
            const uint  packed = g_bins[t][gidx];
            const float w = float(packed & 0xFFFFu) * 1.953125e-03f;
            const float v = float(packed >> 16u)    * 1.953125e-03f;
            sumW += w;
            const float wLogMin = (w == 0.0f || logMin == 0.0f) ? 0.0f : (w * logMin);
            sumVal = mad(mad(wLogMin, invLogRange, v), rangeBack, sumVal);
        }

        RWTexture3D<float4> uavGrid = ResourceDescriptorHeap[view_slot(tab1, 3u)];
        uavGrid[uint3(gid.x, gid.y, gidx)] = float4(sumVal, sumW, sumVal, sumVal);
    }
}
