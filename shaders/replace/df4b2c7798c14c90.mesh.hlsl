// Native SM 6.6 replacement for df4b2c7798c14c90 (MS_VS_TransformTerrainNormalTint_e74ae427)
// Ground-cover instanced mesh shader with micro-flutter wind, capsule/sphere grass colliders,
// directional flatten/clear decal bend, and wind-normal cosine modulation.
//
// Key optimizations vs translated baseline (62.7 KB DXIL, ~6,602 IR insts):
//   - Exact SetMeshOutputCounts + early primitive emit & inactive-vertex return (0 pre-cull)
//   - Native uint div/mod instead of float-rcp Newton-Raphson divisions
//   - Unified 2-frame [loop] for current & previous wind field, micro-flutter, sway, and gust wave
//   - Unified cur/prev collider + flatten helper (eliminates duplicated collider code paths)
//   - Frame-invariant 4D 24-bit Feistel PRNG and wind constants hoisted out of 2-frame loop
//   - Vectorized Load4/Load3/Load2 across instance, patch, tile, emitter, collider, and volume buffers
//   - Direct float4 outputs on TEXCOORD1/TEXCOORD2 (eliminates f32->f16->f32 round-trips)

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);
ByteAddressBuffer vb       : register(t3,   space1);
SamplerState      s_static : register(s0,   space0);

#include "view_heap_layout.hlsli"

static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

static const float INV_255   = 0.00392156886f;
static const float INV_32767 = 3.05185094e-05f;
static const float INV_65535 = 1.52590219e-05f;
static const float INV_2PI   = 0.159154937f;
static const float INV_2_24  = 5.96046448e-08f;
static const float INV_2_23  = 1.1920929e-07f;

struct RawBuf
{
    ByteAddressBuffer buf;
    uint base;
};

struct MeshVert
{
    float  clipDist : SV_ClipDistance0;
    float4 pos      : SV_Position;
    nointerpolation uint4 tc0 : TEXCOORD0;
    float4 tc1      : TEXCOORD1;
    float4 tc2      : TEXCOORD2;
    float2 tc4      : TEXCOORD4;
    float2 tc5      : TEXCOORD5;
    float3 tc6      : TEXCOORD6;
    float  tc7      : TEXCOORD7;
};

uint safe_addr(uint base, uint off)
{
    uint sum = off + base;
    return min(max(off, sum), RAW_MAX_OFFSET);
}

uint table_slot(uint tab, uint off)
{
    return t_tables.Load(((tab + off) >> 5) << 2);
}

uint table_slot_clamped(uint tab, uint off)
{
    return min(table_slot(tab, off), NULL_SLOT);
}

RawBuf open_raw_word(uint w)
{
    bool isHi = (asint(w) < 0);
    uint idx  = isHi ? HEAP_VIEW_SLOT : w;
    uint sh   = isHi ? (w << 4) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2);
    RawBuf r;
    r.buf  = ResourceDescriptorHeap[min(idx, NULL_SLOT)];
    r.base = sh;
    return r;
}

RawBuf open_cbv_word(uint w)
{
    bool isHi = (asint(w) < 0);
    RawBuf r;
    r.buf  = ResourceDescriptorHeap[min(isHi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
    r.base = isHi ? (w << 4) : 0u;
    return r;
}

RawBuf open_raw(uint tab, uint off)
{
    return open_raw_word(table_slot(tab, off));
}

RawBuf open_cbv(uint tab, uint off)
{
    return open_cbv_word(table_slot(tab, off));
}

uint vb_addr(uint desc, uint idx)
{
    return ((desc >> 3) & 60u) * idx + ((desc >> 7) & 33554428u);
}

uint pack_f16x2(float lo, float hi)
{
    return (f32tof16(lo) & 65535u) | (f32tof16(hi) << 16);
}

float3 decode_oct(float2 e)
{
    float z = 1.0f - abs(e.x) - abs(e.y);
    float t = saturate(-z);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy, z));
}

float2 safe_norm2(float2 v)
{
    float l2 = dot(v, v);
    return (l2 > 0.0f) ? (v * rsqrt(l2)) : float2(0.0f, 0.0f);
}

float3 safe_norm3(float3 v)
{
    float l2 = dot(v, v);
    return (l2 > 0.0f) ? (v * rsqrt(l2)) : float3(0.0f, 0.0f, 0.0f);
}

uint2 pcg3d_24(uint3 s)
{
    const uint M = 16777215u;
    const uint K = 12616645u;
    const uint C = 1013904223u;
    uint3 v = (s & M) * K + C;
    v.x += (v.y & M) * (v.z & M);
    v.y += (v.x & M) * (v.z & M);
    v.z += (v.x & M) * (v.y & M);
    v ^= (v >> 12);
    v.x += (v.y & M) * (v.z & M);
    v.y += (v.x & M) * (v.z & M);
    return v.xy & M;
}

uint4 pcg4d_24(uint4 s)
{
    const uint M = 16777215u;
    const uint K = 12616645u;
    const uint C = 1013904223u;
    uint4 v = (s & M) * K + C;
    v.x += (v.y & M) * (v.w & M);
    v.y += (v.x & M) * (v.z & M);
    v.z += (v.x & M) * (v.y & M);
    v.w += (v.y & M) * (v.z & M);
    v ^= (v >> 12);
    v.x += (v.y & M) * (v.w & M);
    v.y += (v.x & M) * (v.z & M);
    v.z += (v.x & M) * (v.y & M);
    v.w += (v.y & M) * (v.z & M);
    return v & M;
}

float3 sample_terrain_normal(uint rawSlot, float2 nUV, SamplerState samp65)
{
    uint slot = min(rawSlot & 0x07ffffffu, TITLE_LIMIT);
    Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
    float2 xy = mad(tex.SampleLevel(samp65, nUV, 0.0f).xy, 2.0f, -1.0f);
    float  z  = sqrt(max(1e-4f, 1.0f - xy.y * xy.y - xy.x * xy.x));
    return float3(xy, z);
}

// 5-stage world wind field evaluation (cur frame = offset 0, prev frame = offset +680)
float3 eval_wind_field(
    float3 samplePos,
    bool   isPrev,
    uint   tab0,
    RawBuf windBuf,
    RawBuf volBuf,
    Texture3D<float4> turbTex,
    Texture2D<float4> globTexB,
    Texture2D<float4> globTexA,
    Texture2D<float4> emTex,
    Texture2D<float4> terrainTex,
    SamplerState samp64,
    SamplerState samp66,
    float  windScaleMul)
{
    uint wbBase = windBuf.base + (isPrev ? 680u : 0u);

    float wbScale    = asfloat(windBuf.buf.Load(wbBase + 92u)) * windScaleMul;
    uint  windFlags  = windBuf.buf.Load(wbBase + 140u);
    bool  useAltGrid = (windFlags & 4u) != 0u;
    bool  useTurb    = ((windFlags >> 1) & 1u) != 0u;

    float3 w        = float3(0.0f, 0.0f, 0.0f);
    float  ovBlend  = 0.0f;
    float  coverage = 0.0f;

    // Stage 1: Primary or Alt local 3D wind grid
    if (!useAltGrid)
    {
        float3 gOrig = asfloat(windBuf.buf.Load3(wbBase + 296u));
        float3 gInv  = asfloat(windBuf.buf.Load3(wbBase + 332u));
        float  gS    = asfloat(windBuf.buf.Load(wbBase + 348u));
        float3 uvw   = (samplePos - gOrig) * gInv * gS;
        float3 d     = abs(uvw - 0.5f);
        if (d.x <= 0.5f && d.y <= 0.5f && d.z <= 0.5f)
        {
            coverage = saturate(-5.0f * (max(max(d.x, d.y), d.z) - 0.5f));
            Texture3D<float4> gridTex = ResourceDescriptorHeap[table_slot_clamped(tab0, isPrev ? 4320u : 3936u)];
            w = gridTex.SampleLevel(samp64, uvw, 0.0f).xyz;
            if (useTurb && (wbScale > 0.0f))
            {
                float dens = turbTex.SampleLevel(samp64, uvw, 0.0f).x;
                float p96  = asfloat(windBuf.buf.Load(wbBase + 96u));
                float p372 = asfloat(windBuf.buf.Load(wbBase + 372u));
                float k    = clamp((2.0f - p96) - length(w) / p372, 0.001f, 1.0f);
                ovBlend    = saturate((1.0f - exp2(log2(1.0f - dens) / k)) * wbScale);
            }
        }
    }
    else
    {
        float3 gOrig = asfloat(windBuf.buf.Load3(wbBase + 488u));
        float3 gInv  = asfloat(windBuf.buf.Load3(wbBase + 524u));
        float  gS    = asfloat(windBuf.buf.Load(wbBase + 540u));
        float3 uvw   = (samplePos - gOrig) * gInv * gS;
        float3 d     = abs(uvw - 0.5f);
        if (d.x <= 0.5f && d.y <= 0.5f && d.z <= 0.5f)
        {
            coverage = saturate(-10.0f * (max(max(d.x, d.y), d.z) - 0.5f));
            Texture3D<float4> altTex = ResourceDescriptorHeap[table_slot_clamped(tab0, isPrev ? 4000u : 5888u)];
            float4 s = altTex.SampleLevel(samp64, uvw, 0.0f);
            w = s.xyz;
            ovBlend = saturate(s.w * wbScale);
        }
    }

    // Stage 2: High-detail overlay 3D wind grid
    if (ovBlend > 0.0f)
    {
        float  ovScale = asfloat(windBuf.buf.Load(wbBase + 292u));
        float3 ovOrig  = asfloat(windBuf.buf.Load3(wbBase + 584u));
        float3 ovInv   = asfloat(windBuf.buf.Load3(wbBase + 620u));
        float  ovS     = asfloat(windBuf.buf.Load(wbBase + 636u));
        float3 ovUvw   = (samplePos - ovOrig) * ovInv * ovS;
        Texture3D<float4> ovTex = ResourceDescriptorHeap[table_slot_clamped(tab0, isPrev ? 5632u : 5312u)];
        float3 wOv = ovTex.SampleLevel(samp64, ovUvw, 0.0f).xyz * ovScale;
        w        = lerp(w, wOv, ovBlend);
        coverage = 1.0f;
    }

    // Stage 3: Medium-range 3D wind fallback
    if (coverage < 1.0f)
    {
        float3 mOrig = asfloat(windBuf.buf.Load3(wbBase + 392u));
        float3 mInv  = asfloat(windBuf.buf.Load3(wbBase + 428u));
        float  mS    = asfloat(windBuf.buf.Load(wbBase + 444u));
        float3 mUvw  = (samplePos - mOrig) * mS * mInv;
        float3 d     = abs(mUvw - 0.5f);
        if (d.x <= 0.5f && d.y <= 0.5f && d.z <= 0.5f)
        {
            Texture3D<float4> medTex = ResourceDescriptorHeap[table_slot_clamped(tab0, isPrev ? 3104u : 4960u)];
            float3 wMed     = medTex.SampleLevel(samp64, mUvw, 0.0f).xyz;
            float4 baseWind = asfloat(windBuf.buf.Load4(wbBase + 160u));
            float2 hMinMax  = asfloat(windBuf.buf.Load2(wbBase + 176u));
            float  medMix   = asfloat(windBuf.buf.Load(wbBase + 288u));
            float3 baseVec  = baseWind.xyz * lerp(hMinMax.x, hMinMax.y, saturate(baseWind.w * samplePos.z));
            float3 wMedAdj  = baseVec + medMix * (wMed - baseVec);
            w        = lerp(wMedAdj, w, coverage);
            coverage = saturate(-10.0f * (max(max(d.x, d.y), d.z) - 0.5f));
        }
    }

    // Stages 4 & 5: Global 2D gust emitters, terrain deflection, and local wind volumes
    if (ovBlend == 0.0f)
    {
        uint numEmitters = windBuf.buf.Load(wbBase + 284u);
        if (numEmitters != 0u)
        {
            float4 g0    = asfloat(windBuf.buf.Load4(wbBase + 184u));
            float4 g1    = asfloat(windBuf.buf.Load4(wbBase + 200u));
            float2 ampYZ = asfloat(windBuf.buf.Load2(wbBase + 216u));

            float2 uvB     = (samplePos.xy - g1.xy) * g1.z;
            float3 gustAmp = globTexB.SampleLevel(samp66, uvB, 0.0f).xyz * float3(g1.w, ampYZ.x, ampYZ.y);

            float2 uvA     = (samplePos.xy - g0.xy) * g0.z;
            float3 disp    = globTexA.SampleLevel(samp66, uvA, 0.0f).xyz;
            float2 dispOff = mad(disp.xy, 2.0f, -1.0f) * g0.w;

            float  d2         = dot(disp, disp);
            float3 scaledDisp = (d2 > 0.001f) ? (gustAmp * (disp * rsqrt(d2))) : float3(0.0f, 0.0f, 0.0f);

            RawBuf emBuf     = open_raw(tab0, isPrev ? 1984u : 1024u);
            float3 maxGust   = float3(0.0f, 0.0f, 0.0f);
            float3 maxAbsDir = float3(0.0f, 0.0f, 0.0f);
            uint   emCount   = min(numEmitters, 256u);

            [loop]
            for (uint i = 0u; i < emCount; ++i)
            {
                uint   eOff = i * 60u;
                float4 e0   = asfloat(emBuf.buf.Load4(safe_addr(emBuf.base, eOff)));
                float4 e1   = asfloat(emBuf.buf.Load4(safe_addr(emBuf.base, eOff + 16u)));
                float4 e2   = asfloat(emBuf.buf.Load4(safe_addr(emBuf.base, eOff + 32u)));
                float2 e3   = asfloat(emBuf.buf.Load2(safe_addr(emBuf.base, eOff + 52u)));

                float3 rel = float3(samplePos.xy - e0.xy + dispOff, samplePos.z - e0.z);
                float  u_u = dot(e2.yzw, rel);
                float  u_v = -dot(float3(e0.w, e1.x, e1.y), rel);
                float3 gs  = emTex.SampleLevel(samp66, float2(u_u, u_v) * e3.x, 0.0f).xyz;

                maxGust = max(maxGust, (e3.y * scaledDisp) * gs);
                float3 emDir = float3(e1.z, e1.w, e2.x);
                maxAbsDir = select(abs(emDir) > abs(maxAbsDir), emDir, maxAbsDir);
            }

            w += (maxGust.x + maxGust.y + maxGust.z) * maxAbsDir;
        }

        // Stage 5: Terrain heightfield deflection + local wind volumes
        if (coverage < 1.0f)
        {
            uint tw, th;
            terrainTex.GetDimensions(tw, th);

            float3 tOrig  = asfloat(windBuf.buf.Load3(wbBase + 236u));
            float4 tScale = asfloat(windBuf.buf.Load4(wbBase + 256u));
            float2 tCell  = asfloat(windBuf.buf.Load2(wbBase + 272u));
            float2 uvT    = float2((samplePos.x - tOrig.x) * tScale.y,
                                   mad(-(samplePos.y - tOrig.y), tScale.z, 1.0f));
            float4 g = terrainTex.GatherRed(s_static, uvT);
            float2 f = frac(mad(float2(tw, th), uvT, -0.5f));

            float hTop  = lerp(g.w, g.z, f.x);
            float hBot  = lerp(g.x, g.y, f.x);
            float terrZ = mad(tScale.x, lerp(hTop, hBot, f.y), tOrig.z);

            float dHdY = lerp(g.x - g.w, g.y - g.z, f.x) * tCell.y;
            float dHdX = lerp(g.z - g.w, g.y - g.x, f.y) * tCell.y;
            float cY2  = 2.0f * tCell.x;
            float cX2  = 2.0f * tScale.w;
            float3 terrN = normalize(float3(cY2 * dHdX, -cX2 * dHdY, -(cY2 * cX2)));

            float4 bw      = asfloat(windBuf.buf.Load4(wbBase + 160u));
            float2 hMM     = asfloat(windBuf.buf.Load2(wbBase + 176u));
            float3 ambWind = bw.xyz * lerp(hMM.x, hMM.y, saturate(bw.w * samplePos.z));

            uint numVols   = windBuf.buf.Load(wbBase + 0u);
            uint volStart  = isPrev ? numVols : 0u;
            uint volEnd    = isPrev ? (numVols << 1) : numVols;
            float3 volWind = float3(0.0f, 0.0f, 0.0f);

            if (volStart < volEnd)
            {
                float hAbove   = samplePos.z - terrZ;
                uint  volSteps = min(volEnd - volStart, 256u);

                [loop]
                for (uint k = 0u; k < volSteps; ++k)
                {
                    uint   vOff     = (volStart + k) * 144u;
                    float3 vOrig    = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff)));
                    float2 vInvXY   = asfloat(volBuf.buf.Load2(safe_addr(volBuf.base, vOff + 24u)));
                    float4 vScl     = asfloat(volBuf.buf.Load4(safe_addr(volBuf.base, vOff + 36u)));
                    float3 vRange   = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 52u)));
                    float3 vTexMin  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 64u)));
                    float3 vTexInv  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 80u)));
                    float3 vOutMin  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 96u)));
                    float3 vOutRng  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 112u)));
                    uint4  vHdr     = volBuf.buf.Load4(safe_addr(volBuf.base, vOff + 128u));

                    float  vWeight  = asfloat(vHdr.x);
                    float  vMipScl  = asfloat(vHdr.y);
                    uint   normMode = vHdr.z;
                    uint   vTexSlot = min(vHdr.w & 0x07ffffffu, TITLE_LIMIT);

                    float3 rel = samplePos - vOrig;
                    float2 vUV = float2(rel.x * vInvXY.x, mad(-rel.y, vInvXY.y, 1.0f));
                    Texture2D<float4> vTex = ResourceDescriptorHeap[NonUniformResourceIndex(vTexSlot)];
                    float3 vRaw = vTex.SampleLevel(samp64, vUV, rel.z * vMipScl).xyz;
                    float3 vDir = mad(saturate((vRaw - vTexMin) * vTexInv), vOutRng, vOutMin);

                    if (normMode == 1u)
                    {
                        float l2 = dot(vDir.xy, vDir.xy);
                        vDir.xy = (l2 > 1e-4f) ? (vDir.xy * rsqrt(l2)) : float2(0.0f, 0.0f);
                    }
                    else if (normMode == 2u)
                    {
                        float l2 = dot(vDir, vDir);
                        vDir = (l2 > 1e-4f) ? (vDir * rsqrt(l2)) : float3(0.0f, 0.0f, 0.0f);
                    }

                    float tTop = saturate((hAbove - vRange.y) * vRange.z);
                    float tBot = saturate((vScl.w - hAbove) * vRange.x);
                    float wAct = (tTop < 1.0f) ? vWeight : 0.0f;
                    float xyS  = (tTop > 0.0f) ? (vScl.y * tTop) : (vScl.x * tBot);
                    float zV   = (vScl.z * vDir.z) * (1.0f - max(tTop, tBot));
                    volWind += wAct * float3(xyS * vDir.xy, zV);
                }
            }

            float3 rawW = ambWind + volWind;
            float3 proj = rawW - dot(rawW, terrN) * terrN;
            float  p2   = dot(proj, proj);
            float3 defl = (p2 > 0.001f) ? (proj * (rsqrt(p2) * length(rawW))) : float3(0.0f, 0.0f, 0.0f);

            float3 tBlend   = asfloat(windBuf.buf.Load3(wbBase + 224u));
            float  tFactor  = tBlend.z * saturate((tBlend.x + (terrZ - samplePos.z)) * tBlend.y);
            float3 terrWind = lerp(rawW, defl, tFactor);
            w = lerp(terrWind, w, coverage);
        }
    }

    return w;
}

// Project horizontal bendDir onto the grass tilt tangent plane and flatten pos toward ground.
float3 apply_flatten_bend(
    float3 pos,
    float3 instPos,
    float3 tiltN,
    float  scaledZ,
    float2 bendDir,
    float  bendAmt,
    float  invFlattenHWeight,
    float  zOffset,
    float  zSink)
{
    float  dn   = dot(bendDir, tiltN.xy);
    float3 tRaw = float3(bendDir - dn * tiltN.xy, -dn * tiltN.z);
    float  invT = rsqrt(dot(tRaw, tRaw));
    float3 tDir = (invT > 0.0f) ? (tRaw * invT) : float3(0.0f, 0.0f, 0.0f);

    float  hScale  = mad(saturate(1.33333337f * bendAmt), -0.5f, 1.0f);
    float3 posRel  = pos - instPos;
    float  hAlongN = dot(posRel, tiltN);
    float  projZ   = mad(-hAlongN, tiltN.z, pos.z);
    float  minZ    = min(instPos.z, projZ);

    float2 dXY = mad(tDir.xy * scaledZ, hScale, -hAlongN * tiltN.xy);
    float  dZ  = mad(projZ - minZ, invFlattenHWeight,
                     mad(tDir.z, scaledZ, (zOffset - pos.z) + minZ));

    return float3(mad(dXY, bendAmt, pos.xy), mad(dZ, bendAmt, pos.z + zSink));
}

// Unified single-frame grass collider solver (flatten capsules + radial push + flatten bend)
float3 apply_grass_colliders(
    float3 pos,
    bool   isPrev,
    uint   tab0,
    RawBuf grassTypeBuf,
    uint   typeOff,
    RawBuf grassGlobalBuf,
    float3 colPos,
    float3 instPos,
    float3 groundProjPos,
    float3 tiltN,
    float  scaledZ,
    float  vtxCol1G,
    float  vtxCol1B,
    float2 rawLocalNXY,
    bool   colPivotEn,
    float  cb2_192_y,
    bool   cb2_252_nz,
    float  flattenHWeight,
    float  invFlattenHWeight,
    float  radScaleWeight)
{
    RawBuf collBuf      = open_raw(tab0, isPrev ? 1280u : 1376u);
    uint   flatCountOff = isPrev ? 60u : 20u;
    uint   flatIdxOff   = isPrev ? 64u : 24u;
    uint   pushCountOff = isPrev ? 40u : 0u;
    uint   pushIdxOff   = isPrev ? 44u : 4u;

    float stiffFactor = clamp(1.0f - cb2_192_y, 0.2f, 1.0f);

    // Loop 1: Capsule/sphere flattening colliders
    float  bestDist   = 0.150000006f;
    float  bestFlat   = 0.0f;
    float2 bestDir    = float2(1.0f, 1.0f);
    bool   bestUseDir = false;

    int flatCount = asint(grassTypeBuf.buf.Load(min(grassTypeBuf.base + typeOff + flatCountOff, RAW_MAX_OFFSET)));
    if (flatCount >= 1)
    {
        float radShrink   = 0.100000001f * (1.0f - radScaleWeight);
        float groundProjD = dot(groundProjPos, tiltN);
        uint  maxFlat     = min(asuint(flatCount), 256u);

        [loop]
        for (uint i = 0u; i < maxFlat; ++i)
        {
            uint idxWord = grassTypeBuf.buf.Load(min(grassTypeBuf.base + typeOff + flatIdxOff + (i & ~3u), RAW_MAX_OFFSET));
            uint cIdx    = (idxWord >> ((i & 3u) << 3)) & 255u;
            uint cOff    = cIdx * 60u;

            uint   flags = collBuf.buf.Load(safe_addr(collBuf.base, cOff + 56u));
            float4 c0    = asfloat(collBuf.buf.Load4(safe_addr(collBuf.base, cOff)));
            float3 cPos  = c0.xyz;
            float  cAxX  = c0.w;

            if ((flags & 2u) != 0u)
            {
                if (!cb2_252_nz)
                    continue;
                if (dot(cPos, tiltN) - groundProjD < -0.200000003f)
                    continue;
            }

            float4 c1       = asfloat(collBuf.buf.Load4(safe_addr(collBuf.base, cOff + 16u)));
            float  cAxY     = c1.x;
            float  cHalfLen = c1.y;
            float  cRadius  = c1.z;
            float  cStr     = c1.w;
            float  cFalloff = asfloat(collBuf.buf.Load(safe_addr(collBuf.base, cOff + (colPivotEn ? 48u : 44u))));

            float2 dXY      = cPos.xy - colPos.xy;
            float  dXY2     = dot(dXY, dXY);
            float  invDXY   = rsqrt(dXY2);
            float2 dirToC   = (dXY2 > 0.0f) ? (dXY * invDXY) : float2(0.0f, 0.0f);
            float  dz       = max(0.0f, cPos.z - colPos.z);
            float  dist3D   = sqrt(dXY2 + dz * dz);

            float  effHalf  = cHalfLen - (((flags & 8u) == 0u) ? radShrink : 0.0f);
            float  ratio    = saturate(effHalf / cRadius - 1.0f);
            float  segClamp = abs(effHalf - mad(ratio, -0.5f, 0.75f) * cRadius);

            float2 cAxis    = float2(cAxX, cAxY);
            float  proj     = dot(colPos.xy - cPos.xy, cAxis);
            float  cProj    = (abs(proj) > segClamp) ? (sign(proj) * segClamp) : proj;

            float3 clDelta  = float3((colPos.xy - cPos.xy) - cProj * cAxis,
                                     (cPos.z <= colPos.z) ? 0.0f : (colPos.z - cPos.z));
            float  clDist   = length(clDelta);

            float w = 1.0f;
            if (clDist > 0.0f)
            {
                float2 clDir = clDelta.xy / clDist;
                float  align = abs(dot(clDir, cAxis));
                float  effR  = mad(align, -0.25f - 0.5f * ratio, 1.0f) * cRadius;
                w = 1.0f - saturate((clDist - effR) / cFalloff);
            }

            float flat = cStr * w;
            if ((flags & 4u) != 0u)
                flat = flat * cStr * stiffFactor;

            if (flat >= bestFlat)
            {
                bestFlat   = flat;
                bestDist   = dist3D;
                bestDir    = dirToC;
                bestUseDir = ((flags & 1u) != 0u);
            }
        }
    }

    float2 fbDir = rawLocalNXY;
    if (colPivotEn)
    {
        float angX = mad(1298.9801f, vtxCol1G, -7823.30029f * vtxCol1G);
        float angY = mad(78.2330017f, vtxCol1G, -12.9898005f * vtxCol1G);
        fbDir = float2(0.5f - min(frac(43758.5469f * sin(angX)), 0.99999994f),
                       0.5f - min(frac(43758.5469f * sin(angY)), 0.99999994f));
    }
    float2 flatDir = (bestUseDir && !colPivotEn) ? -bestDir : fbDir;

    // Loop 2: Radial push colliders
    int pushCount = asint(grassTypeBuf.buf.Load(min(grassTypeBuf.base + typeOff + pushCountOff, RAW_MAX_OFFSET)));
    if (pushCount >= 1)
    {
        float radMult     = mad(radScaleWeight, 0.5f, 1.0f);
        float zTargetBase = groundProjPos.z + 0.0500000007f;
        float g148        = asfloat(grassGlobalBuf.buf.Load(grassGlobalBuf.base + 148u));
        uint  maxPush     = min(asuint(pushCount), 256u);

        [loop]
        for (uint i = 0u; i < maxPush; ++i)
        {
            uint idxWord = grassTypeBuf.buf.Load(min(grassTypeBuf.base + typeOff + pushIdxOff + (i & ~3u), RAW_MAX_OFFSET));
            uint cIdx    = (idxWord >> ((i & 3u) << 3)) & 255u;
            uint cOff    = cIdx * 60u;

            uint flags = collBuf.buf.Load(safe_addr(collBuf.base, cOff + 56u));
            if (((flags & 2u) != 0u) && !cb2_252_nz)
                continue;

            float4 c0      = asfloat(collBuf.buf.Load4(safe_addr(collBuf.base, cOff)));
            float4 c1      = asfloat(collBuf.buf.Load4(safe_addr(collBuf.base, cOff + 16u)));
            float2 cVelXY  = asfloat(collBuf.buf.Load2(safe_addr(collBuf.base, cOff + 32u)));
            float  cHeight = asfloat(collBuf.buf.Load(safe_addr(collBuf.base, cOff + 52u)));

            float3 cPos  = c0.xyz;
            float2 cAxis = float2(c0.w, c1.x);
            float  cStr  = c1.w;

            float2 dXY    = cPos.xy - colPos.xy;
            float  dLen2  = dot(dXY, dXY);
            float  dLen   = sqrt(dLen2);
            float2 dDir   = (dLen2 > 0.0f) ? (dXY * rsqrt(dLen2)) : float2(0.0f, 0.0f);

            float  rMax   = ((flags & 8u) == 0u) ? c1.y : (c1.y * radMult);
            float  rMin   = ((flags & 8u) == 0u) ? c1.z : (c1.z * radMult);
            float  dotAx  = dot(cAxis, dDir);
            float  effR   = mad(dotAx * dotAx, rMax - rMin, rMin);

            float  radW   = saturate(1.0f - dLen / effR);
            float  zW     = saturate(1.0f - (cPos.z - colPos.z) / cHeight);
            float  pushW  = radW * vtxCol1B * abs(cStr) * zW;

            float2 pDir   = safe_norm2(cVelXY - g148 * dDir);
            if (cStr < 0.0f)
                pDir = -pDir;

            if (pushW > 0.0f)
            {
                float  dn   = dot(pDir, tiltN.xy);
                float3 tRaw = float3(pDir - dn * tiltN.xy, -dn * tiltN.z);
                float  invT = rsqrt(dot(tRaw, tRaw));
                float3 tDir = (invT > 0.0f) ? (tRaw * invT) : float3(0.0f, 0.0f, 0.0f);

                float  bendT  = saturate(((flags & 4u) == 0u) ? pushW : (cStr * pushW * stiffFactor));
                float  hScale = mad(saturate(1.33333337f * pushW), -0.5f, 1.0f);

                float2 tgtXY  = mad(tDir.xy * scaledZ, hScale, groundProjPos.xy);
                float  tgtZ   = mad(tDir.z, scaledZ, zTargetBase);
                pos = lerp(pos, float3(tgtXY, tgtZ), bendT);
            }
        }
    }

    // Apply flattening bend from Loop 1
    float flatAmt = (0.99000001f * flattenHWeight) * bestFlat;
    if (flatAmt > 0.0f)
    {
        float zOff  = mad(invFlattenHWeight, -0.00999999978f, 0.0299999993f);
        float zSink = saturate(6.66666651f * bestDist) - 1.0f;
        pos = apply_flatten_bend(pos, instPos, tiltN, scaledZ, flatDir, flatAmt,
                                 invFlattenHWeight, zOff, zSink);
    }

    return pos;
}

[numthreads(128, 1, 1)]
[outputtopology("triangle")]
void main(
    uint  tid     : SV_GroupIndex,
    uint3 groupId : SV_GroupID,
    out vertices MeshVert verts[128],
    out indices  uint3    tris[128])
{
    // Universal #2811 USER_ZERO: dword 0 is always 0 on NVIDIA & AMD/Intel.
    const uint  z         = ud[0].x;
    const uint4 u2        = ud[2u + z];
    const uint4 u3        = ud[3u + z];
    uint        tab0      = u2.x;
    uint        tab1      = u2.y;
    uint        tab2      = u2.z;
    uint        packedCmd = u3.y;

    uint gid       = groupId.x & 0x01ffffffu;
    uint packShift = packedCmd >> 29;

    RawBuf meshletBuf   = open_raw(tab1, 96u);
    uint   meshletHdr0  = meshletBuf.buf.Load(meshletBuf.base);
    uint   meshletCount = meshletHdr0 & 131071u;

    uint idxByteBase     = meshletBuf.buf.Load(meshletBuf.base + 4u);
    uint primSectionBase = ((meshletHdr0 << 4) & 0x1ffff0u) | 12u;
    uint vertSectionBase = primSectionBase + (idxByteBase << 2);

    uint totalPacked = 0u;
    if (((packedCmd & 0x08000000u) != 0u) && (packShift != 0u) && (meshletCount != 0u))
    {
        RawBuf listBuf  = open_raw(tab0, 2752u);
        uint   listWord = listBuf.buf.Load(min(listBuf.base + ((packedCmd << 2) & 0x1ffffffcu), RAW_MAX_OFFSET));
        totalPacked = listWord >> 15;
    }

    uint  outV           = 0u;
    uint  outP           = 0u;
    uint  packV          = 0u;
    uint  packP          = 0u;
    uint  baseMeshlet    = gid;
    uint  singleInstSlot = 0u;
    uint2 singleMDesc    = uint2(0u, 0u);

    if (meshletCount != 0u)
    {
        if (packShift == 0u)
        {
            singleInstSlot   = gid / meshletCount;
            uint subMeshlet0 = gid % meshletCount;
            singleMDesc      = meshletBuf.buf.Load2(safe_addr(meshletBuf.base, 12u + (subMeshlet0 << 4)));
            outV             = (singleMDesc.x & 127u) + 1u;
            outP             = ((singleMDesc.x >> 7) & 127u) + 1u;
        }
        else
        {
            baseMeshlet    = gid << packShift;
            uint packWord  = meshletBuf.buf.Load(meshletBuf.base + 12u);
            packV          = (packWord & 127u) + 1u;
            packP          = ((packWord >> 7) & 127u) + 1u;
            uint packEnd   = min(baseMeshlet + (1u << packShift), totalPacked);
            uint packCount = (packEnd > baseMeshlet) ? (packEnd - baseMeshlet) : 0u;
            outV           = packCount * packV;
            outP           = packCount * packP;
        }
    }

    bool invalid = (outV == 0u) || (outP == 0u) || (outV > 128u) || (outP > 128u);
    SetMeshOutputCounts(invalid ? 0u : outV, invalid ? 0u : outP);
    if (invalid)
        return;

    // Emit triangle indices first so primitive registers die before vertex & wind work
    if (tid < outP)
    {
        uint  localP       = tid;
        uint  primVertBase = 0u;
        uint2 mDescP       = singleMDesc;
        uint  subVLimit    = outV;

        if (packShift != 0u)
        {
            uint subP     = tid / packP;
            localP        = tid - subP * packP;
            primVertBase  = subP * packV;
            uint subMeshP = (baseMeshlet + subP) % meshletCount;
            mDescP        = meshletBuf.buf.Load2(safe_addr(meshletBuf.base, 12u + (subMeshP << 4)));
            subVLimit     = min((mDescP.x & 127u) + 1u, packV);
        }

        uint mPrimCountP  = ((mDescP.x >> 7) & 127u) + 1u;
        uint primListIdxP = (mDescP.y >> 16) | ((mDescP.x << 1) & 65536u);

        uint3 tri = uint3(0u, 0u, 0u);
        if (localP < mPrimCountP)
        {
            uint  triWord  = meshletBuf.buf.Load(safe_addr(meshletBuf.base, primSectionBase + ((localP + primListIdxP) << 2)));
            uint3 localIdx = uint3(triWord & 127u, (triWord >> 7) & 127u, (triWord >> 14) & 127u);
            if (localIdx.x < subVLimit && localIdx.y < subVLimit && localIdx.z < subVLimit)
            {
                uint3 idx = localIdx + primVertBase;
                if (idx.x < outV && idx.y < outV && idx.z < outV)
                    tri = idx;
            }
        }
        tris[tid] = tri;
    }

    if (tid >= outV)
        return;

    uint  localV   = tid;
    uint  instSlot = singleInstSlot;
    uint2 mDescV   = singleMDesc;

    if (packShift != 0u)
    {
        uint subV     = tid / packV;
        localV        = tid - subV * packV;
        uint slotV    = baseMeshlet + subV;
        instSlot      = slotV / meshletCount;
        uint subMeshV = slotV % meshletCount;
        mDescV        = meshletBuf.buf.Load2(safe_addr(meshletBuf.base, 12u + (subMeshV << 4)));
    }

    uint mVertCountV = (mDescV.x & 127u) + 1u;
    if (localV >= mVertCountV)
    {
        MeshVert z0 = (MeshVert)0;
        verts[tid] = z0;
        return;
    }

    uint vertListIdxV  = (mDescV.y & 65535u) | ((mDescV.x << 2) & 65536u);
    uint vertStreamOff = vertSectionBase + (vertListIdxV << 1);

    // -------------------------------------------------------------------------
    // Phase 1: Vertex fetch from root raw VB (t3, space1)
    // -------------------------------------------------------------------------
    uint vByteOff = vertStreamOff + (localV << 1);
    uint vIdxWord = meshletBuf.buf.Load(min(meshletBuf.base + (vByteOff & 0x7ffffffcu), RAW_MAX_OFFSET));
    uint vbIdx    = ((vByteOff & 2u) != 0u) ? (vIdxWord >> 16) : (vIdxWord & 65535u);

    uint4  vbDesc0      = vb.Load4(0u);
    uint4  posMinAndSwz = vb.Load4(96u);
    float4 posSclAndUv  = asfloat(vb.Load4(112u));
    float3 posMin       = asfloat(posMinAndSwz.xyz);
    uint   posSwz       = posMinAndSwz.w;
    float3 posScale     = posSclAndUv.xyz;
    float  uvScale      = posSclAndUv.w;

    uint2 pRaw = vb.Load2(vb_addr(vbDesc0.x, vbIdx));
    float p0   = mad(float(pRaw.x >> 8), posScale.x, posMin.x);
    float p1   = mad(float((pRaw.x & 255u) | ((pRaw.y & 65535u) << 8)), posScale.y, posMin.y);
    float p2   = mad(float(pRaw.y >> 16), posScale.z, posMin.z);

    float3 localPos = (posSwz == 0u) ? float3(p2, p1, p0)
                    : (posSwz == 1u) ? float3(p1, p2, p0)
                                     : float3(p0, p1, p2);

    uint ntWord = vb.Load(vb_addr(vbDesc0.z, vbIdx));
    float3 rawLocalN;
    float3 rawLocalT;
    if (asint(ntWord) < 0)
    {
        rawLocalN = decode_oct(mad(float2(ntWord & 1023u, (ntWord >> 10) & 1023u), 0.00195503421f, -1.0f));
        float ang = mad(float((ntWord >> 20) & 1023u), 0.00614192151f, -3.14159274f);
        float sa, ca;
        sincos(ang, sa, ca);
        float s = (rawLocalN.z >= 0.0f) ? 1.0f : -1.0f;
        float a = rcp(s + rawLocalN.z);
        float b = rawLocalN.x * rawLocalN.y * a;
        rawLocalT = float3(
            mad(s * rawLocalN.x * rawLocalN.x * a - 1.0f, ca, -b * sa),
            mad(s * b, ca, -(rawLocalN.y * rawLocalN.y * a - s) * sa),
            mad(s * rawLocalN.x, ca, -rawLocalN.y * sa)
        );
    }
    else
    {
        rawLocalN = decode_oct(mad(float2(ntWord & 255u, (ntWord >> 8) & 255u), 0.00784313772f, -1.0f));
        rawLocalT = decode_oct(mad(float2((ntWord >> 16) & 127u, (ntWord >> 23) & 127u), 0.0157480314f, -1.0f));
    }
    float bitanSign = (((ntWord >> 30) & 1u) != 0u) ? -1.0f : 1.0f;

    // Vertex color 0 (RGBA) and vertex color 1 (R = tint blend, G = collider seed, B = bend/wind weight)
    uint colAddr = vb_addr(vbDesc0.y, vbIdx);
    float4 vtxCol0;
    if ((vbDesc0.y & 15u) == 6u)
    {
        uint c = vb.Load(colAddr);
        vtxCol0 = float4(c & 255u, (c >> 8) & 255u, (c >> 16) & 255u, c >> 24) * INV_255;
    }
    else
    {
        vtxCol0 = asfloat(vb.Load4(colAddr));
    }

    uint  col1Desc  = vb.Load(48u);
    uint  col1Raw   = vb.Load(vb_addr(col1Desc, vbIdx));
    float vtxTintW  = float(col1Raw & 255u) * INV_255;
    float vtxCol1G  = float((col1Raw >> 8) & 255u) * INV_255;
    float vtxCol1B  = float((col1Raw >> 16) & 255u) * INV_255;

    uint   uvAddr = vb_addr(vbDesc0.w, vbIdx);
    float2 uv;
    if ((vbDesc0.w & 15u) == 2u)
    {
        uv = asfloat(vb.Load2(uvAddr));
    }
    else
    {
        uint p   = vb.Load(uvAddr);
        int2 s16 = int2(int(p << 16) >> 16, int(p) >> 16);
        uv = max(float2(s16) * INV_32767, -1.0f) * uvScale;
    }

    // -------------------------------------------------------------------------
    // Phase 2: Patch, grass type, instance transform & flatten/clear decal mask
    // -------------------------------------------------------------------------
    // Coalesce contiguous tab1 descriptor table loads:
    //   t1_32_64: +4 (propBuf), +8 (instBuf)
    //   t1_128:   +16 (jitterBuf), +20 (colPivotBuf), +24 (instMetaBuf), +28 (worldMatBuf)
    //   t1_256:   +32 (maskTex), +36 (windCurve1D), +40 (camCb)
    uint2 t1_32_64 = t_tables.Load2(((tab1 + 32u)  >> 5) << 2);
    uint4 t1_128   = t_tables.Load4(((tab1 + 128u) >> 5) << 2);
    uint3 t1_256   = t_tables.Load3(((tab1 + 256u) >> 5) << 2);
    uint2 t0_896   = t_tables.Load2(((tab0 + 896u) >> 5) << 2);

    RawBuf propBuf     = open_raw_word(t1_32_64.x);
    uint   propId      = propBuf.buf.Load(propBuf.base + 20u);
    RawBuf propInfoBuf = open_raw(tab0, 2848u);
    uint   propInfoOff = propId * 48u;
    uint   patchIdx    = propInfoBuf.buf.Load(safe_addr(propInfoBuf.base, propInfoOff + 8u))  >> 16;
    uint   typeIdx     = propInfoBuf.buf.Load(safe_addr(propInfoBuf.base, propInfoOff + 24u)) >> 16;
    uint   patchOff    = patchIdx << 6;
    uint   typeOff     = typeIdx * 912u;

    RawBuf grassTypeBuf = open_raw(tab0, 1920u);
    uint4  gtHdr        = grassTypeBuf.buf.Load4(min(grassTypeBuf.base + typeOff + 124u, RAW_MAX_OFFSET));
    bool   useUnifScale = (gtHdr.x == 0u);
    float2 bendHeightMM = asfloat(gtHdr.yz);
    int    tileCount    = asint(gtHdr.w);

    RawBuf cb2          = open_cbv(tab2, 0u);
    uint2  cb2_192      = cb2.buf.Load2(cb2.base + 192u);
    bool   colPivotEn   = (cb2_192.x != 0u);
    float  cb2_192_y    = asfloat(cb2_192.y);

    RawBuf grassGlobalBuf = open_raw(tab0, 2528u);
    uint   groundFlags    = grassGlobalBuf.buf.Load(grassGlobalBuf.base);
    float4 g128           = asfloat(grassGlobalBuf.buf.Load4(grassGlobalBuf.base + 128u));
    float  g144           = asfloat(grassGlobalBuf.buf.Load(grassGlobalBuf.base + 144u));

    RawBuf instMetaBuf = open_raw_word(t1_128.z);
    uint   instMeta    = instMetaBuf.buf.Load(safe_addr(instMetaBuf.base, instSlot << 2));
    uint   instIdx     = instMeta & 65535u;
    float  lodFade     = float((instMeta >> 16) & 255u) * INV_255;

    RawBuf patchBuf  = open_raw_word(t0_896.y);
    float4 pA        = asfloat(patchBuf.buf.Load4(min(patchBuf.base + patchOff,       RAW_MAX_OFFSET)));
    float4 pB        = asfloat(patchBuf.buf.Load4(min(patchBuf.base + patchOff + 16u, RAW_MAX_OFFSET)));
    float  pScaleMax = asfloat(patchBuf.buf.Load(min(patchBuf.base  + patchOff + 32u, RAW_MAX_OFFSET)));
    float3 patchMin  = pA.xyz;
    float3 patchSize = float3(pA.w, pB.xy);
    float  pScaleMin = pB.w;

    RawBuf instBuf = open_raw_word(t1_32_64.y);
    uint4  instRaw = instBuf.buf.Load4(min(instBuf.base + (instIdx << 4), RAW_MAX_OFFSET));

    float3 posQ     = float3(instRaw.x & 65535u, instRaw.x >> 16, instRaw.y & 65535u) * INV_65535;
    float2 tiltXY   = mad(float2((instRaw.y >> 16) & 255u, instRaw.y >> 24), 0.00784313772f, -1.0f);
    float3 instTint = float3(instRaw.z & 255u, (instRaw.z >> 8) & 255u, (instRaw.z >> 16) & 255u) * INV_255;
    float  scaleQ   = float(instRaw.z >> 24) * INV_255;
    uint   rotIdx   = ((instRaw.w >> 8) & 255u) % 72u;

    RawBuf rotMatBuf = open_raw(tab0, 256u);
    uint   rotOff    = rotIdx * 48u;
    float3 mR0 = asfloat(rotMatBuf.buf.Load3(safe_addr(rotMatBuf.base, rotOff)));
    float3 mR1 = asfloat(rotMatBuf.buf.Load3(safe_addr(rotMatBuf.base, rotOff + 16u)));
    float3 mR2 = asfloat(rotMatBuf.buf.Load3(safe_addr(rotMatBuf.base, rotOff + 32u)));

    float  instScale = max(0.0f, mad(scaleQ, pScaleMax - pScaleMin, pScaleMin));
    float3 instPos   = mad(posQ, patchSize, patchMin);
    float  xyScale   = useUnifScale ? instScale : 1.0f;
    float3 scaledLocalPos = float3(localPos.xy * xyScale, localPos.z * instScale);

    float  instHeight        = bendHeightMM.y * instScale;
    float  h10               = instHeight - 0.100000001f;
    float  flattenHWeight    = saturate(4.99999952f * h10);
    float  invFlattenHWeight = saturate(mad(-4.99999952f, h10, 1.0f));
    float  radScaleWeight    = saturate(2.85714269f * (instHeight - 0.25f));

    // Rodrigues tilt matrix composed with quantized Y/Z rotation
    float  tz2         = max(1e-4f, 1.0f - tiltXY.y * tiltXY.y - tiltXY.x * tiltXY.x);
    float  tz          = sqrt(tz2);
    float3 tiltN       = float3(tiltXY, tz);
    float  lenXY2      = dot(tiltXY, tiltXY);
    float  sinTheta    = sqrt(lenXY2);
    float  invLenXY    = rsqrt(lenXY2);
    float2 ax          = (lenXY2 > 0.0f) ? (float2(-tiltXY.y, tiltXY.x) * invLenXY) : float2(0.0f, 0.0f);
    float  oneMinusCos = 1.0f - tz;
    bool   hasTilt     = (tz < 1.0f);

    float T00 = hasTilt ? mad(ax.x * ax.x, oneMinusCos, tz) : 1.0f;
    float T01 = hasTilt ? (ax.x * ax.y * oneMinusCos)       : 0.0f;
    float T02 = hasTilt ? (ax.y * sinTheta)                 : 0.0f;
    float T11 = hasTilt ? mad(ax.y * ax.y, oneMinusCos, tz) : 1.0f;
    float T12 = hasTilt ? -(ax.x * sinTheta)                : 0.0f;
    float T20 = hasTilt ? -(ax.y * sinTheta)                : 0.0f;
    float T21 = hasTilt ? (ax.x * sinTheta)                 : 0.0f;
    float T22 = min(1.0f, tz);

    float3 tRow0 = float3(T00, T01, T02);
    float3 tRow1 = float3(T01, T11, T12);
    float3 tRow2 = float3(T20, T21, T22);

    float3 instBasisX = float3(dot(mR0, tRow0), dot(mR0, tRow1), dot(mR0, tRow2));
    float3 instBasisY = float3(dot(mR1, tRow0), dot(mR1, tRow1), dot(mR1, tRow2));
    float3 instBasisZ = float3(dot(mR2, tRow0), dot(mR2, tRow1), dot(mR2, tRow2));

    float3 baseOffXY    = scaledLocalPos.x * instBasisX + scaledLocalPos.y * instBasisY;
    float3 fullOff      = mad(scaledLocalPos.z, instBasisZ, baseOffXY);
    float3 baseWorldPos = float3(baseOffXY.xy + instPos.xy, fullOff.z + instPos.z);
    float3 fullWorldPos = fullOff + instPos;

    float3 colPos = baseWorldPos;
    if (colPivotEn)
    {
        int pivotIdx = int(mad(255.0f, vtxCol0.a, 0.5f));
        Buffer<float4> colPivotBuf = ResourceDescriptorHeap[min(t1_128.y, NULL_SLOT)];
        float2 piv = colPivotBuf.Load(min(asuint(pivotIdx), 134217727u)).xy * xyScale;
        colPos = float3(
            piv.x * instBasisX.xy + piv.y * instBasisY.xy + instPos.xy,
            piv.x * instBasisX.z  + piv.y * instBasisY.z + scaledLocalPos.z * instBasisZ.z + instPos.z);
    }

    SamplerState samp64 = SamplerDescriptorHeap[64];
    SamplerState samp65 = SamplerDescriptorHeap[65];
    SamplerState samp66 = SamplerDescriptorHeap[66];
    SamplerState samp67 = SamplerDescriptorHeap[67];

    // Flatten / clear decal mask test (uses colPos.xy)
    bool   clipVertex    = false;
    bool   maskFlatZeroZ = false;
    float  maskBendAmt   = 0.0f;
    float2 maskBendDir   = float2(1.0f, 1.0f);

    float  invSize       = rcp(g128.x);
    float  invHalfSize   = rcp(g128.x * 0.5f);
    float  border        = mad(10.0f, invSize, -1.0f);
    float  invTenOverSz  = rcp(10.0f * invSize);
    float2 relNorm       = (colPos.xy - g128.yz) * invHalfSize;
    float2 maskFade2     = saturate(mad(-(border + abs(relNorm)), invTenOverSz, 1.0f));
    float  maskFade      = min(maskFade2.x, maskFade2.y);
    if (maskFade > 0.0f)
    {
        float2 maskUV = float2(mad(0.5f, relNorm.x, g128.w + 0.5f),
                               mad(-0.5f, relNorm.y, 0.5f - g144));
        Texture2D<float4> maskTex = ResourceDescriptorHeap[min(t1_256.x, NULL_SLOT)];
        float4 m = maskTex.SampleLevel(samp66, maskUV, 0.0f);
        bool keep = (m.w != 0.0f) | (((m.x != 0.0f) | (m.y != 0.0f)) & ((m.x != 1.0f) | (m.y != 1.0f) | (m.z != 1.0f)));
        clipVertex = !keep;

        float2 rawDir = m.xy;
        if ((m.x == 0.0f) && (m.y == 0.0f) && (m.w == 0.0f))
        {
            maskFlatZeroZ = (m.z == 1.0f);
            uint2  h  = pcg3d_24(asuint(instPos));
            float2 rv = mad(float2(h), INV_2_23, -1.0f);
            rawDir    = safe_norm2(rv);
        }

        maskBendAmt = saturate((instHeight >= m.w) ? (8.0f * m.z) : 0.0f) * maskFade;
        if (maskBendAmt != 0.0f)
            maskBendDir = mad(rawDir, 2.0f, -1.0f);
    }

    // World & camera CBVs
    RawBuf worldMatBuf = open_raw_word(t1_128.w);
    float3 cw0 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base));
    float3 cw1 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 16u));
    float3 cw2 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 32u));
    float3 cw3 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 48u));

    RawBuf camCb = open_cbv_word(t1_256.z);

    // Terrain normal-map tile lookup (uses baseWorldPos)
    float3 terrNormal = float3(0.0f, 0.0f, 1.0f);
    if (tileCount >= 1)
    {
        uint maxTiles = min(asuint(tileCount), 256u);
        [loop]
        for (uint ti = 0u; ti < maxTiles; ++ti)
        {
            uint4 tile = grassTypeBuf.buf.Load4(safe_addr(grassTypeBuf.base, typeOff + 140u + (ti << 4)));
            if ((tile.z | tile.w) == 0u)
                continue;

            float2 localXY = mad(-512.0f, float2(asint(tile.x), asint(tile.y)), baseWorldPos.xy);
            float2 uv01    = float2(1.953125e-03f * localXY.x, mad(-1.953125e-03f, localXY.y, 1.0f));
            if (uv01.x >= 0.0f && uv01.x <= 1.0f && uv01.y >= 0.0f && uv01.y <= 1.0f)
            {
                float2 nUV = float2(mad(0.00194549561f, localXY.x, 1.953125e-03f),
                                    mad(-0.00194549561f, localXY.y, 0.998046875f));
                bool hasA = (tile.z != 0u);
                bool hasB = (tile.w != 0u);

                float3 nA = hasA ? sample_terrain_normal(tile.z, nUV, samp65) : float3(0.0f, 0.0f, 1.0f);
                float3 nB = hasB ? sample_terrain_normal(tile.w, nUV, samp65) : float3(0.0f, 0.0f, 1.0f);
                nA.y = -nA.y;

                if (hasA && !hasB)
                {
                    terrNormal = nA;
                }
                else if (!hasA && hasB)
                {
                    terrNormal = nB;
                }
                else
                {
                    float blendRange = asfloat(grassGlobalBuf.buf.Load(grassGlobalBuf.base + 168u));
                    if (blendRange <= 0.0f)
                    {
                        terrNormal = nA;
                    }
                    else
                    {
                        float  blendStart = asfloat(grassGlobalBuf.buf.Load(grassGlobalBuf.base + 164u));
                        float3 baseXform  = baseWorldPos.x * cw0 + baseWorldPos.y * cw1 + baseWorldPos.z * cw2 + cw3;
                        float3 vR0        = asfloat(camCb.buf.Load3(camCb.base));
                        float3 vR1        = asfloat(camCb.buf.Load3(camCb.base + 16u));
                        float3 vR2        = asfloat(camCb.buf.Load3(camCb.base + 32u));
                        float3 vR3        = asfloat(camCb.buf.Load3(camCb.base + 48u));
                        float  camDist    = length(baseXform.x * vR0 + baseXform.y * vR1 + baseXform.z * vR2 + vR3);
                        float  t          = saturate((camDist - blendStart) / blendRange);
                        terrNormal        = lerp(nA, nB, t);
                    }
                }
                break;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 3: Tangent frame & unified 2-frame wind + micro-flutter simulation
    // -------------------------------------------------------------------------
    float4 cb2_160   = asfloat(cb2.buf.Load4(cb2.base + 160u));
    float2 cb2_64    = asfloat(cb2.buf.Load2(cb2.base + 64u));
    uint   flutterOn = asuint(cb2_64.y);
    uint   windOn    = cb2.buf.Load(cb2.base + 124u);

    bool  altWindCh   = ((groundFlags >> 1) & 1u) != 0u;
    uint  windSeedVal = altWindCh ? asuint(vtxCol0.a) : asuint(vtxCol0.g);
    float windWeight  = altWindCh ? vtxCol1B          : vtxCol0.b;

    float  terrNormalMod = cb2_160.y * (terrNormal.z - 0.5f);
    float3 upBasis = normalize(float3(mad(cb2_160.z, terrNormal.x, instBasisZ.x),
                                      mad(cb2_160.z, terrNormal.y, instBasisZ.y),
                                      instBasisZ.z));
    float3 frameF1 = cross(upBasis, instBasisX);
    float3 frameF0 = cross(frameF1, upBasis);

    uint windFrames = ((flutterOn != 0u) || (windOn != 0u)) ? 2u
                    : (((groundFlags & 8u) == 0u) ? 1u : 0u);

    float3 curFlutter  = float3(0.0f, 0.0f, 0.0f);
    float3 prevFlutter = float3(0.0f, 0.0f, 0.0f);
    float3 curBendDir  = float3(0.0f, 0.0f, 0.0f);
    float  curBendAmp  = 0.0f;
    float  curWindLen  = 0.0f;
    float3 prevBendDir = float3(0.0f, 0.0f, 0.0f);
    float  prevBendAmp = 0.0f;

    [branch]
    if (windFrames != 0u)
    {
        RawBuf windBuf = open_raw_word(t0_896.x);
        RawBuf volBuf  = open_raw(tab0, 2656u);

        Texture3D<float4> turbTex    = ResourceDescriptorHeap[table_slot_clamped(tab0, 3456u)];
        Texture2D<float4> globTexB   = ResourceDescriptorHeap[table_slot_clamped(tab0, 5856u)];
        Texture2D<float4> globTexA   = ResourceDescriptorHeap[table_slot_clamped(tab0, 4896u)];
        Texture2D<float4> emTex      = ResourceDescriptorHeap[table_slot_clamped(tab0, 5792u)];
        Texture2D<float4> terrainTex = ResourceDescriptorHeap[table_slot_clamped(tab0, 4704u)];

        float2 frameTimesO2Pi = float2(0.0f, 0.0f);
        if ((flutterOn != 0u) || (windOn != 0u))
        {
            RawBuf timeBuf = open_raw(tab0, 1760u);
            frameTimesO2Pi = asfloat(timeBuf.buf.Load2(timeBuf.base + 1544u)) * INV_2PI;
        }

        // Hoist micro-flutter constants & hash
        float4 cb2_80        = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 cb2_96        = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3 cb2_112_xyz   = float3(0.0f, 0.0f, 0.0f);
        float2 flUvBase      = float2(0.0f, 0.0f);
        float2 flDir         = float2(0.0f, 0.0f);
        if (flutterOn != 0u)
        {
            cb2_80      = asfloat(cb2.buf.Load4(cb2.base + 80u));
            cb2_96      = asfloat(cb2.buf.Load4(cb2.base + 96u));
            cb2_112_xyz = asfloat(cb2.buf.Load3(cb2.base + 112u));
            uint4 fh1   = pcg4d_24(uint4(asuint(instPos.x), asuint(instPos.y), asuint(instPos.z), windSeedVal));
            uint4 fh2   = pcg4d_24(fh1);
            flUvBase    = float2(fh1.xy) * INV_2_24;
            flDir       = safe_norm2(mad(float2(fh2.xy), INV_2_23, -1.0f));
        }

        // Hoist primary sway constants & hash
        float4 cb2_128     = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 cb2_144     = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float2 hashUvBase  = float2(0.0f, 0.0f);
        float2 hashDir     = float2(0.0f, 0.0f);
        float4 g220        = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3 g236        = float3(0.0f, 0.0f, 0.0f);
        bool   gustEnabled = ((groundFlags & 4u) == 0u);
        if (windOn != 0u)
        {
            cb2_128    = asfloat(cb2.buf.Load4(cb2.base + 128u));
            cb2_144    = asfloat(cb2.buf.Load4(cb2.base + 144u));
            uint4 h1   = pcg4d_24(uint4(asuint(instBasisZ.x + instPos.x),
                                        asuint(instBasisZ.y + instPos.y),
                                        asuint(instBasisZ.z + instPos.z),
                                        windSeedVal));
            uint4 h2   = pcg4d_24(h1);
            hashUvBase = float2(h1.xy) * INV_2_24;
            hashDir    = safe_norm2(mad(float2(h2.xy), INV_2_23, -1.0f));

            if (gustEnabled)
            {
                g220 = asfloat(grassGlobalBuf.buf.Load4(grassGlobalBuf.base + 220u));
                g236 = asfloat(grassGlobalBuf.buf.Load3(grassGlobalBuf.base + 236u));
            }
        }

        Texture1D<float4> windCurve1D = ResourceDescriptorHeap[min(t1_256.y, NULL_SLOT)];
        Texture2D<float4> noiseTex    = ResourceDescriptorHeap[table_slot_clamped(tab0, 3840u)];
        Texture2D<float4> gustTex     = ResourceDescriptorHeap[table_slot_clamped(tab0, 4064u)];

        [loop]
        for (uint frame = 0u; frame < windFrames; ++frame)
        {
            bool   isPrev  = (frame != 0u);
            uint   wbBase  = windBuf.base + (isPrev ? 680u : 0u);
            float3 worldW  = eval_wind_field(baseWorldPos, isPrev, tab0, windBuf, volBuf,
                                             turbTex, globTexB, globTexA, emTex, terrainTex,
                                             samp64, samp66, cb2_160.x);
            float  windStr = asfloat(windBuf.buf.Load(wbBase + 280u));
            float3 ws      = worldW * windStr;
            float  wLenSq  = dot(ws, ws);
            float3 wDir    = (wLenSq > 0.001f) ? (ws * rsqrt(wLenSq)) : float3(0.0f, 0.0f, 0.0f);
            float  wLen    = sqrt(wLenSq);
            float  fTime   = isPrev ? frameTimesO2Pi.y : frameTimesO2Pi.x;

            float3 flOff = float3(0.0f, 0.0f, 0.0f);
            if (flutterOn != 0u)
            {
                float ff0    = 0.00999999978f * cb2_80.z;
                float ff1    = 0.00999999978f * cb2_80.w;
                float ft0    = mad(cb2_112_xyz.z, ff0 * vtxCol0.r, ff0 * fTime);
                float ft1    = mad(cb2_112_xyz.z, ff1 * vtxCol0.r, ff1 * fTime);
                float flT    = saturate((wLen - cb2_80.x) / (cb2_80.y - cb2_80.x));
                float curveG = windCurve1D.SampleLevel(samp65, flT, 0.0f).y;

                float3 fn0 = noiseTex.SampleLevel(samp67, mad(flDir, ft0, flUvBase), 0.0f).xyz;
                float3 fn1 = noiseTex.SampleLevel(samp67, mad(flDir, ft1, flUvBase), 0.0f).xyz;
                float3 fn  = mad(curveG, 2.0f * (fn1 - fn0), mad(fn0, 2.0f, -1.0f));

                float wR   = 0.00999999978f * vtxCol0.r;
                float ampX = wR * lerp(cb2_96.z, cb2_96.w, curveG);
                float ampY = wR * lerp(cb2_112_xyz.x, cb2_112_xyz.y, curveG);
                float ampZ = wR * lerp(cb2_96.x, cb2_96.y, curveG);
                flOff = (ampX * fn.x) * instBasisX + (ampY * fn.y) * instBasisY + (ampZ * fn.z) * instBasisZ;
            }

            float3 bDir = wDir;
            float  bAmp = 0.0f;
            if (windOn != 0u)
            {
                float f0     = 0.00999999978f * cb2_128.z;
                float f1     = 0.00999999978f * cb2_128.w;
                float invWW  = 1.0f - windWeight;
                float t0     = mad(cb2_144.z, f0 * invWW, f0 * fTime);
                float t1     = mad(cb2_144.z, f1 * invWW, f1 * fTime);
                float curveT = saturate((wLen - cb2_128.x) / (cb2_128.y - cb2_128.x));
                float curveR = windCurve1D.SampleLevel(samp65, curveT, 0.0f).x;

                float n0 = noiseTex.SampleLevel(samp67, mad(hashDir, t0, hashUvBase), 0.0f).z;
                float n1 = noiseTex.SampleLevel(samp67, mad(hashDir, t1, hashUvBase), 0.0f).z;

                float baseBend = lerp(cb2_144.x * n0, cb2_144.y * n1, curveR)
                               * ((cb2_144.w + 1.0f) * windWeight / (cb2_144.w + windWeight));
                bAmp = baseBend;

                if (gustEnabled)
                {
                    float3 baseWindDir = asfloat(windBuf.buf.Load3(wbBase + 160u));
                    float  sPh, cPh;
                    sincos(fTime, sPh, cPh);
                    float  wCos   = mad(cPh, 0.5f, 0.5f);
                    float  wSin   = mad(sPh, 0.5f, 0.5f);
                    float2 gustUV = mad(g220.y, instPos.xy, -(baseWindDir.xy * (g220.z * fTime)));
                    float3 gSmp   = gustTex.SampleLevel(samp66, gustUV, 0.0f).xyz;
                    float  gVal   = lerp(gSmp.x, lerp(gSmp.y, gSmp.z, wSin), wCos);

                    float  gustMin   = mad(g220.x, cb2_128.y - cb2_128.x, cb2_128.x);
                    float  gustLenT  = saturate((wLen - gustMin) / (cb2_128.y - gustMin));
                    float  hT        = saturate((localPos.z - bendHeightMM.x) / (bendHeightMM.y - bendHeightMM.x));
                    float  gustMod   = gVal * gustLenT * exp2(log2(hT) * mad(g236.x, gVal, 1.0f));

                    bDir = safe_norm3(lerp(baseWindDir, wDir, g236.y));
                    bAmp = lerp(g220.w * gustMod, baseBend, g236.z);
                }
            }

            if (isPrev)
            {
                prevFlutter = flOff;
                prevBendDir = bDir;
                prevBendAmp = bAmp;
            }
            else
            {
                curFlutter = flOff;
                curBendDir = bDir;
                curBendAmp = bAmp;
                curWindLen = wLen;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 4: Bent world positions, grass colliders & directional decal bend
    // -------------------------------------------------------------------------
    float  windMask        = (maskBendAmt <= 0.850000024f) ? 1.0f : 0.0f;
    float  curEffBendAmp   = curBendAmp  * windMask;
    float  prevEffBendAmp  = prevBendAmp * windMask;
    float3 curBentAxisRaw  = mad(curEffBendAmp,  curBendDir,  instBasisZ);
    float3 prevBentAxisRaw = mad(prevEffBendAmp, prevBendDir, instBasisZ);
    float3 curAxis         = safe_norm3(curBentAxisRaw);
    float3 prevAxis        = safe_norm3(prevBentAxisRaw);

    float3 curWorldPos  = mad(scaledLocalPos.z, curAxis,  baseOffXY) + (curFlutter  + instPos);
    float3 prevWorldPos = mad(scaledLocalPos.z, prevAxis, baseOffXY) + (prevFlutter + instPos);

    if (invFlattenHWeight < 1.0f)
    {
        float  fullH         = dot(fullOff, tiltN);
        float3 groundProjPos = mad(-fullH, tiltN, fullWorldPos);
        bool   cb2_252_nz    = (asfloat(cb2.buf.Load(cb2.base + 252u)) != 0.0f);

        curWorldPos = apply_grass_colliders(
            curWorldPos, false, tab0, grassTypeBuf, typeOff, grassGlobalBuf,
            colPos, instPos, groundProjPos, tiltN, scaledLocalPos.z,
            vtxCol1G, vtxCol1B, rawLocalN.xy, colPivotEn, cb2_192_y, cb2_252_nz,
            flattenHWeight, invFlattenHWeight, radScaleWeight);

        prevWorldPos = apply_grass_colliders(
            prevWorldPos, true, tab0, grassTypeBuf, typeOff, grassGlobalBuf,
            colPos, instPos, groundProjPos, tiltN, scaledLocalPos.z,
            vtxCol1G, vtxCol1B, rawLocalN.xy, colPivotEn, cb2_192_y, cb2_252_nz,
            flattenHWeight, invFlattenHWeight, radScaleWeight);
    }

    float curWorldZ = curWorldPos.z;
    if (clipVertex)
    {
        curWorldZ = -5001.0f;
    }
    else
    {
        float decalBend = cb2_64.x * maskBendAmt * saturate(2.0999999f * vtxCol1B);
        if (decalBend != 0.0f)
        {
            float zOff = maskFlatZeroZ ? 0.0f : mad(invFlattenHWeight, -0.00999999978f, 0.0299999993f);
            curWorldPos  = apply_flatten_bend(curWorldPos,  instPos, tiltN, scaledLocalPos.z,
                                              maskBendDir, decalBend, invFlattenHWeight, zOff, 0.0f);
            prevWorldPos = apply_flatten_bend(prevWorldPos, instPos, tiltN, scaledLocalPos.z,
                                              maskBendDir, decalBend, invFlattenHWeight, zOff, 0.0f);
            curWorldZ    = curWorldPos.z;
        }
    }
    float clipDist = (curWorldZ < -5000.0f) ? -1.0f : 0.0f;

    // -------------------------------------------------------------------------
    // Phase 5: Shading basis, wind-normal modulation, clip projection & output
    // -------------------------------------------------------------------------
    float3 worldN = safe_norm3(rawLocalN.x * frameF0 + rawLocalN.y * frameF1 + rawLocalN.z * upBasis);
    float3 worldT = safe_norm3(rawLocalT.x * frameF0 + rawLocalT.y * frameF1 + rawLocalT.z * upBasis);

    // Octahedral-encoded instance tilt + terrain normal
    float3 tiltTerrN = normalize(float3(tiltXY.x + cb2_160.z * terrNormal.x,
                                        tiltXY.y + cb2_160.z * terrNormal.y,
                                        tz));
    float  invL1  = rcp(abs(tiltTerrN.x) + abs(tiltTerrN.y) + abs(tiltTerrN.z));
    float  wrap   = saturate(-tiltTerrN.z * invL1);
    float2 octXY  = mad(tiltTerrN.xy, invL1, select(tiltTerrN.xy >= 0.0f, wrap, -wrap));
    float2 oct01  = mad(octXY, 0.5f, 0.5f);

    float3 tintLin = mad(instTint * instTint - 1.0f, vtxTintW, 1.0f);

    float4 g204_216        = asfloat(grassGlobalBuf.buf.Load4(grassGlobalBuf.base + 204u));
    float  windNormalBlend = (cb2_160.w * g204_216.w) * saturate((curWindLen - g204_216.x) / (g204_216.y - g204_216.x));
    if ((groundFlags & 8u) != 0u)
    {
        float  ang   = (90.0f - g204_216.z) * (0.00277777761f * 6.28318548f);
        float  denom = max(0.00100000005f, abs(cos(ang)));
        float3 fNorm = safe_norm3(curFlutter);
        windNormalBlend *= saturate(abs(dot(fNorm, curBentAxisRaw)) / denom);
    }

    float3 pw0 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 64u));
    float3 pw1 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 80u));
    float3 pw2 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 96u));
    float3 pw3 = asfloat(worldMatBuf.buf.Load3(worldMatBuf.base + 112u));

    float3 curXformPos  = curWorldPos.x  * cw0 + curWorldPos.y  * cw1 + curWorldZ      * cw2 + cw3;
    float3 prevXformPos = prevWorldPos.x * pw0 + prevWorldPos.y * pw1 + prevWorldPos.z * pw2 + pw3;

    float4 vp0 = asfloat(camCb.buf.Load4(camCb.base + 352u));
    float4 vp1 = asfloat(camCb.buf.Load4(camCb.base + 368u));
    float4 vp2 = asfloat(camCb.buf.Load4(camCb.base + 384u));
    float4 vp3 = asfloat(camCb.buf.Load4(camCb.base + 400u));
    float4 curClip = curXformPos.x * vp0 + curXformPos.y * vp1 + curXformPos.z * vp2 + vp3;

    float4 pvp0 = asfloat(camCb.buf.Load4(camCb.base + 416u));
    float4 pvp1 = asfloat(camCb.buf.Load4(camCb.base + 432u));
    float4 pvp2 = asfloat(camCb.buf.Load4(camCb.base + 448u));
    float4 pvp3 = asfloat(camCb.buf.Load4(camCb.base + 464u));
    float4 prevClip = prevXformPos.x * pvp0 + prevXformPos.y * pvp1 + prevXformPos.z * pvp2 + pvp3;

    RawBuf jitterBuf   = open_raw_word(t1_128.x);
    float2 jitterScale = asfloat(jitterBuf.buf.Load2(jitterBuf.base + 68u));

    MeshVert o;
    o.clipDist = clipDist;
    o.pos      = curClip;
    o.tc0      = uint4(pack_f16x2(tintLin.x, tintLin.y),
                       pack_f16x2(tintLin.z, lodFade),
                       pack_f16x2(oct01.x, oct01.y),
                       f32tof16(bitanSign) << 16);
    o.tc1      = float4(worldN, windNormalBlend);
    o.tc2      = float4(worldT, terrNormalMod);
    o.tc4      = float2(prevClip.x * 0.5f * jitterScale.x,
                        prevClip.y * -0.5f * jitterScale.y);
    o.tc5      = uv;
    o.tc6      = float3(curWorldPos.x, curWorldPos.y, curWorldZ);
    o.tc7      = prevClip.w;
    verts[tid] = o;
}
