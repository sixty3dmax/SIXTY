// Native HLSL 6.6 replacement for GTA 6 cascade-shadow skinned foliage mesh shader
// (MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80, hash ff2afa5e9a460ff0).
//
// Single-frame skinned 4-bone prop foliage with full hierarchical branch bend,
// distance-LOD trunk blend, and high-frequency leaf flutter.
// Exact 3-element output signature match: SV_Position, TEXCOORD0 (float2), COLOR0 (float4).

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);
ByteAddressBuffer vb       : register(t3,   space1);
SamplerState      s_static : register(s0,   space0);

#include "view_heap_layout.hlsli"

static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;

static const float INV_255   = 0.00392156886f;
static const float INV_32767 = 3.05185094e-05f;
static const float INV_2PI   = 0.159154937f;
static const float INV_2_24  = 5.96046448e-08f;
static const float INV_2_23  = 1.1920929e-07f;

// Cantilever beam polynomial LUT (8 bending profiles x 4 coefficients)
static const float kBendC2[8] = {
    0.22187499701976776f, 0.3325999975204468f,  0.3745709955692291f, 0.36481600999832153f,
    0.30000001192092896f, 0.2199999988079071f,  0.11999999731779099f, 0.0f
};
static const float kBendC4[8] = {
    0.7540289759635925f,  0.39892399311065674f, 0.12942799925804138f, 0.024576999247074127f,
    0.0f,                -0.009999999776482582f, -0.019999999552965164f, 0.0f
};
static const float kBendD1[8] = {
    0.4437499940395355f,  0.6651999950408936f,  0.7491419911384583f, 0.7296320199966431f,
    0.6000000238418579f,  0.4399999976158142f,  0.23999999463558197f, 0.0f
};
static const float kBendD3[8] = {
    3.01611590385437f,    1.595695972442627f,   0.5177119970321655f, 0.09830799698829651f,
    0.0f,                -0.03999999910593033f,  0.07999999821186066f, 0.0f
};

struct RawBuf
{
    ByteAddressBuffer buf;
    uint base;
};

struct MeshVert
{
    float4 pos    : SV_Position;
    float2 uv     : TEXCOORD0;
    float4 color0 : COLOR0;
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

RawBuf open_raw(uint tab, uint off)
{
    int  slot = asint(table_slot(tab, off));
    uint idx  = (slot < 0) ? HEAP_VIEW_SLOT : asuint(slot);
    uint sh   = (slot < 0) ? (asuint(slot) << 4)
                           : t_shifts.Load(min(asuint(slot), SHIFT_MAX_SLOT) << 2);
    RawBuf r;
    r.buf  = ResourceDescriptorHeap[min(idx, NULL_SLOT)];
    r.base = sh;
    return r;
}

RawBuf open_cbv(uint tab, uint off)
{
    int  slot = asint(table_slot(tab, off));
    uint idx  = (slot < 0) ? HEAP_VIEW_SLOT : asuint(slot);
    uint sh   = (slot < 0) ? (asuint(slot) << 4) : 0u;
    RawBuf r;
    r.buf  = ResourceDescriptorHeap[min(idx, NULL_SLOT)];
    r.base = sh;
    return r;
}

uint vb_addr(uint desc, uint idx)
{
    return ((desc >> 3) & 60u) * idx + ((desc >> 7) & 33554428u);
}

float3 decode_oct(float2 e)
{
    float  z  = 1.0f - abs(e.x) - abs(e.y);
    float  t  = saturate(-z);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy, z));
}

uint2 pcg2d_24(uint seed)
{
    const uint M = 16777215u;
    const uint K = 12616645u;
    const uint C = 1013904223u;
    uint a = (seed & M) * K + C;
    uint b = (a & M) * K + C;
    a += (b & M) * K;
    b += (a & M) * K;
    a ^= (a >> 12);
    b ^= (b >> 12);
    a += (b & M) * K;
    b += (a & M) * K;
    a = (a ^ (a >> 12)) & M;
    b = (b ^ (b >> 12)) & M;
    return uint2(a, b);
}

uint3 pcg3d_24_feistel(uint3 v)
{
    const uint M = 16777215u;
    v.x += (v.y & M) * (v.z & M);
    v.y += (v.x & M) * (v.z & M);
    v.z += (v.x & M) * (v.y & M);
    v ^= (v >> 12);
    v.x += (v.y & M) * (v.z & M);
    v.y += (v.x & M) * (v.z & M);
    v.z += (v.x & M) * (v.y & M);
    return v & M;
}

uint3 pcg3d_24(uint3 s)
{
    const uint M = 16777215u;
    const uint K = 12616645u;
    const uint C = 1013904223u;
    return pcg3d_24_feistel((s & M) * K + C);
}

uint3 pcg3d_tree_seed(uint instSeed)
{
    const uint M = 16777215u;
    const uint K = 12616645u;
    const uint C = 1013904223u;
    uint a0 = (instSeed & M) * K + C;
    uint a1 = (a0 & M) * K + 1289706101u;
    uint3 v;
    v.x = a0;
    v.y = (a0 & M) * K + C;
    v.z = (a1 & M) * K + C;
    return pcg3d_24_feistel(v);
}

float3 eval_cantilever_disp(
    float3 u,
    float3 v,
    float3 ax,
    float  s,
    uint   prof,
    float  branchLen,
    float  fU,
    float  fV,
    out float slU_out,
    out float slV_out)
{
    float s2 = s * s;
    float s4 = s2 * s2;
    float dispPoly  = mad(kBendC4[prof], s4, kBendC2[prof] * s2);
    float slopePoly = mad(kBendD3[prof], s2, kBendD1[prof]) * s / max(1e-4f, branchLen);

    float dU  = dispPoly * fU;
    float dV  = dispPoly * fV;
    float slU = slopePoly * fU;
    float slV = slopePoly * fV;
    slU_out = slU;
    slV_out = slV;

    float  lenU2   = mad(slU, slU, 1.0f);
    float  invLenU = rsqrt(lenU2);
    float  shU     = (abs(slU) > 0.001f) ? ((dU / slU) * (sqrt(lenU2) - 1.0f)) : 0.0f;
    float3 dispU   = (dU * u - shU * ax) * invLenU;

    float  lenV2   = mad(slV, slV, 1.0f);
    float  invLenV = rsqrt(lenV2);
    float  shV     = (abs(slV) > 0.001f) ? ((dV / slV) * (sqrt(lenV2) - 1.0f)) : 0.0f;
    float3 dispV   = (dV * v - shV * ax) * invLenV;

    return dispU + dispV;
}

void blend_bone_matrix(
    RawBuf boneBuf,
    uint   boneBase,
    uint4  bi,
    float4 bw,
    out float4 r0,
    out float4 r1,
    out float4 r2)
{
    uint b0 = (boneBase + bi.x) * 48u;
    r0 = asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b0)))       * bw.x;
    r1 = asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b0 + 16u))) * bw.x;
    r2 = asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b0 + 32u))) * bw.x;

    if (bw.y != 0.0f)
    {
        uint b1 = (boneBase + bi.y) * 48u;
        r0 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b1))),       bw.y, r0);
        r1 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b1 + 16u))), bw.y, r1);
        r2 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b1 + 32u))), bw.y, r2);

        if (bw.z != 0.0f)
        {
            uint b2 = (boneBase + bi.z) * 48u;
            r0 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b2))),       bw.z, r0);
            r1 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b2 + 16u))), bw.z, r1);
            r2 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b2 + 32u))), bw.z, r2);

            if (bw.w != 0.0f)
            {
                uint b3 = (boneBase + bi.w) * 48u;
                r0 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b3))),       bw.w, r0);
                r1 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b3 + 16u))), bw.w, r1);
                r2 = mad(asfloat(boneBuf.buf.Load4(safe_addr(boneBuf.base, b3 + 32u))), bw.w, r2);
            }
        }
    }
}

// Sample the 5-stage world wind field at `samplePos` (relative to camWorldOffset)
float3 eval_wind_field(
    float3 samplePos,
    uint   tabA,
    RawBuf windBuf,
    RawBuf volBuf,
    SamplerState samp64,
    SamplerState samp66,
    float  cbC_64_z,
    uint   propModeBit,
    bool   propWindNonZero)
{
    uint  wbBase     = windBuf.base;
    float wbScale    = asfloat(windBuf.buf.Load(wbBase + 92u)) * cbC_64_z;
    uint  windFlags  = windBuf.buf.Load(wbBase + 140u);
    bool  useAltGrid = ((windFlags >> 2) & 1u) != 0u;
    bool  useTurb    = ((windFlags >> 1) & 1u) != 0u;
    bool  forceOv    = (propModeBit == 1u) && propWindNonZero;

    float3 w        = float3(0.0f, 0.0f, 0.0f);
    float  ovBlend  = 0.0f;
    float  coverage = 0.0f;

    // Stage 1: Primary or Alt local 3D wind grid
    if (!forceOv)
    {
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
                Texture3D<float4> gridTex = ResourceDescriptorHeap[table_slot_clamped(tabA, 2272u)];
                w = gridTex.SampleLevel(samp64, uvw, 0.0f).xyz;
                if (useTurb && (wbScale > 0.0f))
                {
                    Texture3D<float4> turbTex = ResourceDescriptorHeap[table_slot_clamped(tabA, 2496u)];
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
                Texture3D<float4> altTex = ResourceDescriptorHeap[table_slot_clamped(tabA, 3776u)];
                float4 s = altTex.SampleLevel(samp64, uvw, 0.0f);
                w       = s.xyz;
                ovBlend = saturate(s.w * wbScale);
            }
        }
    }

    // Stage 2: High-detail overlay 3D wind grid
    if ((ovBlend > 0.0f) || forceOv)
    {
        float  ovScale = asfloat(windBuf.buf.Load(wbBase + 292u));
        float3 ovOrig  = asfloat(windBuf.buf.Load3(wbBase + 584u));
        float3 ovInv   = asfloat(windBuf.buf.Load3(wbBase + 620u));
        float  ovS     = asfloat(windBuf.buf.Load(wbBase + 636u));
        float3 ovUvw   = (samplePos - ovOrig) * ovInv * ovS;
        Texture3D<float4> ovTex = ResourceDescriptorHeap[table_slot_clamped(tabA, 3360u)];
        float3 wOv = ovTex.SampleLevel(samp64, ovUvw, 0.0f).xyz * ovScale;
        w          = forceOv ? wOv : lerp(w, wOv, ovBlend);
        coverage   = 1.0f;
    }

    // Stage 3: Medium-range 3D wind fallback
    if ((coverage < 1.0f) && !forceOv)
    {
        float3 mOrig = asfloat(windBuf.buf.Load3(wbBase + 392u));
        float3 mInv  = asfloat(windBuf.buf.Load3(wbBase + 428u));
        float  mS    = asfloat(windBuf.buf.Load(wbBase + 444u));
        float3 mUvw  = (samplePos - mOrig) * mS * mInv;
        float3 d     = abs(mUvw - 0.5f);
        if (d.x <= 0.5f && d.y <= 0.5f && d.z <= 0.5f)
        {
            Texture3D<float4> medTex = ResourceDescriptorHeap[table_slot_clamped(tabA, 3136u)];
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

    // Stages 4 & 5: Global 2D gusts, terrain deflection, and local wind volumes
    if ((ovBlend == 0.0f) && !forceOv)
    {
        if ((coverage < 1.0f) || !useAltGrid)
        {
            float4 g0          = asfloat(windBuf.buf.Load4(wbBase + 184u));
            float4 g1          = asfloat(windBuf.buf.Load4(wbBase + 200u));
            float2 ampYZ       = asfloat(windBuf.buf.Load2(wbBase + 216u));
            uint   numEmitters = windBuf.buf.Load(wbBase + 284u);

            float2 uvB = (samplePos.xy - g1.xy) * g1.z;
            Texture2D<float4> globTexB = ResourceDescriptorHeap[table_slot_clamped(tabA, 3744u)];
            float3 gustAmp = globTexB.SampleLevel(samp66, uvB, 0.0f).xyz * float3(g1.w, ampYZ.x, ampYZ.y);

            if (numEmitters != 0u)
            {
                float2 uvA = (samplePos.xy - g0.xy) * g0.z;
                Texture2D<float4> globTexA = ResourceDescriptorHeap[table_slot_clamped(tabA, 3104u)];
                float3 disp    = globTexA.SampleLevel(samp66, uvA, 0.0f).xyz;
                float2 dispOff = mad(disp.xy, 2.0f, -1.0f) * g0.w;

                float  d2         = dot(disp, disp);
                float3 scaledDisp = (d2 > 0.001f) ? (gustAmp * (disp * rsqrt(d2))) : float3(0.0f, 0.0f, 0.0f);

                RawBuf emBuf = open_raw(tabA, 640u);
                Texture2D<float4> emTex = ResourceDescriptorHeap[table_slot_clamped(tabA, 3680u)];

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
        }

        if (coverage < 1.0f)
        {
            Texture2D<float4> terrainTex = ResourceDescriptorHeap[table_slot_clamped(tabA, 3008u)];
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

            float  dHdY  = lerp(g.x - g.w, g.y - g.z, f.x) * tCell.y;
            float  dHdX  = lerp(g.z - g.w, g.y - g.x, f.y) * tCell.y;
            float  cY2   = 2.0f * tCell.x;
            float  cX2   = 2.0f * tScale.w;
            float3 terrN = normalize(float3(cY2 * dHdX, -cX2 * dHdY, -(cY2 * cX2)));

            float4 bw      = asfloat(windBuf.buf.Load4(wbBase + 160u));
            float2 hMM     = asfloat(windBuf.buf.Load2(wbBase + 176u));
            float3 ambWind = bw.xyz * lerp(hMM.x, hMM.y, saturate(bw.w * samplePos.z));

            uint   numVols = windBuf.buf.Load(wbBase + 0u);
            float3 volWind = float3(0.0f, 0.0f, 0.0f);

            if (numVols != 0u)
            {
                float hAbove   = samplePos.z - terrZ;
                uint  volSteps = min(numVols, 256u);

                [loop]
                for (uint k = 0u; k < volSteps; ++k)
                {
                    uint   vOff    = k * 144u;
                    float3 vOrig   = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff)));
                    float2 vInvXY  = asfloat(volBuf.buf.Load2(safe_addr(volBuf.base, vOff + 24u)));
                    float4 vScl    = asfloat(volBuf.buf.Load4(safe_addr(volBuf.base, vOff + 36u)));
                    float3 vRange  = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 52u)));
                    float3 vTexMin = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 64u)));
                    float3 vTexInv = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 80u)));
                    float3 vOutMin = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 96u)));
                    float3 vOutRng = asfloat(volBuf.buf.Load3(safe_addr(volBuf.base, vOff + 112u)));
                    uint4  vHdr    = volBuf.buf.Load4(safe_addr(volBuf.base, vOff + 128u));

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
    uint        tabA      = u2.x;
    uint        tabB      = u2.y;
    uint        tabC      = u2.z;
    uint        packedCmd = u3.y;

    uint gid       = groupId.x & 0x01ffffffu;
    uint packShift = packedCmd >> 29;

    RawBuf propBuf    = open_raw(tabB, 64u);
    RawBuf meshletBuf = open_raw(tabB, 128u);

    uint meshletHdr0  = meshletBuf.buf.Load(meshletBuf.base);
    uint meshletCount = meshletHdr0 & 131071u;

    uint idxByteBase     = meshletBuf.buf.Load(meshletBuf.base + 4u);
    uint primSectionBase = ((meshletHdr0 << 4) & 0x1ffff0u) | 12u;
    uint vertSectionBase = primSectionBase + (idxByteBase << 2);

    uint totalPacked = 0u;
    if (((packedCmd & 0x08000000u) != 0u) && (packShift != 0u) && (meshletCount != 0u))
    {
        RawBuf listBuf = open_raw(tabA, 1856u);
        uint listWord  = listBuf.buf.Load(safe_addr(listBuf.base, (packedCmd << 2) & 0x1ffffffcu));
        totalPacked    = listWord >> 15;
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
            singleMDesc = meshletBuf.buf.Load2(safe_addr(meshletBuf.base, 12u + (subMeshlet0 << 4)));
            outV        = (singleMDesc.x & 127u) + 1u;
            outP        = ((singleMDesc.x >> 7) & 127u) + 1u;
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

    // Emit triangle indices immediately before vertex/wind register pressure
    if (tid < outP)
    {
        uint  localP       = tid;
        uint  primVertBase = 0u;
        uint2 mDescP       = singleMDesc;
        uint  subVLimit    = outV;

        if (packShift != 0u)
        {
            uint subP    = tid / packP;
            localP       = tid - subP * packP;
            primVertBase = subP * packV;
            uint slotP   = baseMeshlet + subP;
            uint subMeshP = slotP % meshletCount;
            mDescP    = meshletBuf.buf.Load2(safe_addr(meshletBuf.base, 12u + (subMeshP << 4)));
            subVLimit = min((mDescP.x & 127u) + 1u, packV);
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
        uint subV    = tid / packV;
        localV       = tid - subV * packV;
        uint slotV   = baseMeshlet + subV;
        instSlot     = slotV / meshletCount;
        uint subMeshV = slotV % meshletCount;
        mDescV = meshletBuf.buf.Load2(safe_addr(meshletBuf.base, 12u + (subMeshV << 4)));
    }

    uint mVertCountV = (mDescV.x & 127u) + 1u;
    if (localV >= mVertCountV)
    {
        MeshVert zeroVert = (MeshVert)0;
        verts[tid] = zeroVert;
        return;
    }

    // Early per-instance cull bitmask check: skip VB decode, skinning, wind, and VP projection
    RawBuf instMetaBuf = open_raw(tabB, 224u);
    uint   instMeta    = instMetaBuf.buf.Load(safe_addr(instMetaBuf.base, instSlot * 4u));
    uint   instId      = instMeta & 65535u;

    RawBuf cullMaskBuf = open_raw(tabB, 256u);
    uint   cullWord    = cullMaskBuf.buf.Load(safe_addr(cullMaskBuf.base, (instId >> 5) << 2));
    if ((cullWord & (1u << (instId & 31u))) != 0u)
    {
        MeshVert culled = (MeshVert)0;
        culled.pos = float4(0.0f, 0.0f, 0.0f, 1.0f);
        verts[tid] = culled;
        return;
    }

    float instAlpha = float((instMeta >> 16) & 255u) * INV_255;

    // Fetch vertex index from meshlet vertex list
    uint vertListIdxV  = (mDescV.y & 65535u) | ((mDescV.x << 2) & 65536u);
    uint vertStreamOff = vertSectionBase + (vertListIdxV << 1);
    uint vByteOff      = vertStreamOff + (localV << 1);
    uint vIdxWord      = meshletBuf.buf.Load(min(meshletBuf.base + (vByteOff & 0x7ffffffcu), RAW_MAX_OFFSET));
    uint vbIdx         = ((vByteOff & 2u) != 0u) ? (vIdxWord >> 16) : (vIdxWord & 65535u);

    // Decode vertex position (24/24/16 packed with axis swizzle)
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

    float3 rawLocalPos = (posSwz == 0u) ? float3(p2, p1, p0)
                       : (posSwz == 1u) ? float3(p1, p2, p0)
                                        : float3(p0, p1, p2);

    // Decode local normal, tangent, and bitangent sign (needed for Stage 6 leaf flutter)
    uint   ntWord = vb.Load(vb_addr(vbDesc0.z, vbIdx));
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

    // Decode UV and 3-component vertex color (R=branchIdx, G=leafSeed, B=leafWeight)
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

    uint   colAddr = vb_addr(vbDesc0.y, vbIdx);
    float3 vtxCol;
    if ((vbDesc0.y & 15u) == 6u)
    {
        uint c = vb.Load(colAddr);
        vtxCol = float3(c & 255u, (c >> 8) & 255u, (c >> 16) & 255u) * INV_255;
    }
    else
    {
        vtxCol = asfloat(vb.Load3(colAddr));
    }
    uint branchIdx = uint(mad(255.0f, vtxCol.x, 0.5f));

    // Single-frame 4-bone linear blend skinning
    uint   wDesc = vb.Load(24u);
    uint   iDesc = vb.Load(32u);
    uint   wRaw  = vb.Load(vb_addr(wDesc, vbIdx));
    float4 bw    = float4(wRaw & 255u, (wRaw >> 8) & 255u, (wRaw >> 16) & 255u, wRaw >> 24) * INV_255;

    uint4 bi;
    if ((iDesc & 15u) == 5u)
    {
        uint iRaw = vb.Load(vb_addr(iDesc, vbIdx));
        bi = uint4(iRaw & 255u, (iRaw >> 8) & 255u, (iRaw >> 16) & 255u, iRaw >> 24);
    }
    else
    {
        bi = vb.Load4(vb_addr(iDesc, vbIdx));
    }
    bi &= 4095u;

    RawBuf skinDefBuf    = open_raw(tabB, 32u);
    uint   defBoneOff    = skinDefBuf.buf.Load(skinDefBuf.base + 48u);
    RawBuf curBoneOffBuf = open_raw(tabB, 192u);
    int    curOffRaw     = asint(curBoneOffBuf.buf.Load(min(curBoneOffBuf.base + (instId << 2), RAW_MAX_OFFSET)));
    uint   curBoneBase   = (curOffRaw == -1) ? defBoneOff : asuint(curOffRaw);
    RawBuf boneBuf       = open_raw(tabA, 64u);

    float4 cr0, cr1, cr2;
    blend_bone_matrix(boneBuf, curBoneBase, bi, bw, cr0, cr1, cr2);
    float3 curLocalPos = float3(dot(cr0.xyz, rawLocalPos) + cr0.w,
                                dot(cr1.xyz, rawLocalPos) + cr1.w,
                                dot(cr2.xyz, rawLocalPos) + cr2.w);
    float3 curLocalN   = normalize(float3(dot(cr0.xyz, rawLocalN), dot(cr1.xyz, rawLocalN), dot(cr2.xyz, rawLocalN)));
    float3 curLocalT   = normalize(float3(dot(cr0.xyz, rawLocalT), dot(cr1.xyz, rawLocalT), dot(cr2.xyz, rawLocalT)));

    // Camera sector origin & instance current transform (64B stride)
    RawBuf camCb      = open_cbv(tabB, 320u);
    uint4  camGridRaw = camCb.buf.Load4(camCb.base + 208u);
    float3 camOrigin  = asfloat(camGridRaw.xyz);
    float2 camSector  = float2(float(int(camGridRaw.w << 16) >> 16), float(int(camGridRaw.w) >> 16));

    uint   instByteOff = instId << 6;
    RawBuf curInstBuf  = open_raw(tabB, 96u);
    float4 cR0    = asfloat(curInstBuf.buf.Load4(min(curInstBuf.base + instByteOff,       RAW_MAX_OFFSET)));
    float4 cR1    = asfloat(curInstBuf.buf.Load4(min(curInstBuf.base + instByteOff + 16u, RAW_MAX_OFFSET)));
    float4 cR2    = asfloat(curInstBuf.buf.Load4(min(curInstBuf.base + instByteOff + 32u, RAW_MAX_OFFSET)));
    uint   cExtra = curInstBuf.buf.Load(min(curInstBuf.base + instByteOff + 60u, RAW_MAX_OFFSET));

    float2 curSec = trunc(float2(cR0.w, cR1.w) * 0.03125f);
    float3 curInstPos = float3(
        mad(32.0f, curSec.x - camSector.x, mad(-32.0f, curSec.x, cR0.w - camOrigin.x)),
        mad(32.0f, curSec.y - camSector.y, mad(-32.0f, curSec.y, cR1.w - camOrigin.y)),
        cR2.w - camOrigin.z
    );

    float instWindFactor = float((cExtra >> 16) & 255u) * INV_255;

    // Wind enable gate
    uint  useInstSeed     = propBuf.buf.Load(propBuf.base + 36u);
    float propWindFlag    = asfloat(propBuf.buf.Load(propBuf.base));
    bool  propWindNonZero = (propWindFlag != 0.0f);
    bool  skipWind        = (useInstSeed != 0u) ? (propWindNonZero || (instWindFactor != 0.0f)) : propWindNonZero;

    uint   propId      = propBuf.buf.Load(propBuf.base + 20u);
    RawBuf propInfoBuf = open_raw(tabA, 1888u);
    uint   propTypeIdx = propInfoBuf.buf.Load(safe_addr(propInfoBuf.base, propId * 48u + 36u)) & 65535u;
    RawBuf propTypeBuf = open_raw(tabA, 480u);
    uint   ptBase      = propTypeIdx * 76u;

    if (!skipWind)
    {
        uint ptFlag = propTypeBuf.buf.Load(safe_addr(propTypeBuf.base, ptBase + 72u));
        skipWind = ((ptFlag & 1u) != 0u);
    }

    // Single-frame foliage wind simulation
    [branch]
    if (!skipWind)
    {
        uint instSeed;
        if (useInstSeed != 0u)
        {
            instSeed = asuint(float(cExtra >> 24) * INV_255);
        }
        else
        {
            uint2 pf = propBuf.buf.Load2(propBuf.base + 40u);
            if ((pf.x & 1u) == 1u)
            {
                instSeed = pf.y;
            }
            else
            {
                uint hx = asuint(int(cR0.w * 10.0f)) * 0x915f77f5u;
                uint hy = asuint(int(cR1.w * 10.0f)) * 0x915f77f5u + 1013904223u;
                uint hz = asuint(int(cR2.w * 10.0f)) * 0x915f77f5u + 1013904223u;
                uint ha = hy * hz + hx + 1013904223u;
                uint hb = ha * hz + hy;
                uint hc = ha * hb + hz;
                instSeed = (ha ^ (ha >> 16)) + (hb ^ (hb >> 16)) * (hc ^ (hc >> 16));
            }
        }

        RawBuf globalCfg        = open_raw(tabA, 1024u);
        float  windDistScale    = asfloat(globalCfg.buf.Load(globalCfg.base + 2032u));
        float  propFadeStart    = asfloat(propTypeBuf.buf.Load(safe_addr(propTypeBuf.base, ptBase + 52u)));
        float  propFadeInvRange = asfloat(propTypeBuf.buf.Load(safe_addr(propTypeBuf.base, ptBase + 60u)));
        float  windFadeDist     = windDistScale * propFadeStart;

        RawBuf cbC      = open_cbv(tabC, 0u);
        float  cbC_64_z = asfloat(cbC.buf.Load(cbC.base + 72u));
        float4 cbC_80   = asfloat(cbC.buf.Load4(cbC.base + 80u));
        float4 cbC_96   = asfloat(cbC.buf.Load4(cbC.base + 96u));
        float3 cbC_112  = asfloat(cbC.buf.Load3(cbC.base + 112u));

        float3 camWorldOff = asfloat(camCb.buf.Load3(camCb.base + 192u));
        RawBuf canopyBuf   = open_raw(tabA, 1536u);
        RawBuf propTreeBuf = open_raw(tabB, 0u);
        RawBuf windBuf     = open_raw(tabA, 544u);
        RawBuf volBuf      = open_raw(tabA, 1760u);
        RawBuf timeBuf     = open_raw(tabA, 1152u);
        Texture1D<float4> windCurve1D = ResourceDescriptorHeap[table_slot_clamped(tabB, 288u)];
        Texture2D<float4> noiseTex    = ResourceDescriptorHeap[table_slot_clamped(tabA, 2432u)];
        SamplerState samp64 = SamplerDescriptorHeap[64];
        SamplerState samp65 = SamplerDescriptorHeap[65];
        SamplerState samp66 = SamplerDescriptorHeap[66];
        SamplerState samp67 = SamplerDescriptorHeap[67];

        // Canopy shelter mask
        float2 canopyOrig = asfloat(canopyBuf.buf.Load2(canopyBuf.base));
        float2 canopyTile = (curInstPos.xy - camWorldOff.xy - canopyOrig) * 1.953125e-03f;
        float  canopyMask = 0.0f;
        if (canopyTile.x >= 0.0f && canopyTile.y >= 0.0f && canopyTile.x < 2.0f && canopyTile.y < 2.0f)
        {
            uint tx = uint(canopyTile.x);
            uint ty = uint(canopyTile.y);
            uint tileSlot = min(canopyBuf.buf.Load(safe_addr(canopyBuf.base, 8u + (((ty << 1) + tx) << 2))) & 0x07ffffffu, TITLE_LIMIT);
            Texture2D<float4> tileTex = ResourceDescriptorHeap[NonUniformResourceIndex(tileSlot)];
            float2 tuv = float2(frac(canopyTile.x), 1.0f - frac(canopyTile.y));
            canopyMask = tileTex.SampleLevel(samp65, tuv, 0.0f).y;
        }
        float shelter = 1.0f - canopyMask;

        // Distance wind fade
        float windFade = 1.0f;
        if (windFadeDist > 0.0f)
        {
            RawBuf jitterBuf   = open_raw(tabB, 160u);
            float3 camDistOrig = asfloat(jitterBuf.buf.Load3(jitterBuf.base + 84u));
            float  camDist     = length(curInstPos - camDistOrig);
            float  fadeT       = saturate(mad(-(camDist - windFadeDist), propFadeInvRange, 1.0f));
            windFade = 1.0f - windCurve1D.SampleLevel(samp65, fadeT, 0.0f).z;
        }

        // Tree hierarchy metadata
        uint treeDim;
        propTreeBuf.buf.GetDimensions(treeDim);
        uint  lastNodeIdx = (max(treeDim, propTreeBuf.base) - propTreeBuf.base) / 80u - 1u;
        uint  lastNodeOff = lastNodeIdx * 80u;
        uint  trunkHdr    = propTreeBuf.buf.Load(safe_addr(propTreeBuf.base, lastNodeOff));
        float trunkLen    = f16tof32(trunkHdr >> 16);
        uint  propModeBit = propBuf.buf.Load(propBuf.base + 40u) & 1u;

        // Unified wind field sampling (1 pass when windFade >= 1, 2 passes when trunk LOD active)
        float3 samplePos1 = mad(trunkLen * 0.8f, cR2.xyz, curInstPos) - camWorldOff;
        float3 samplePos2 = mad(trunkLen,        cR2.xyz, curInstPos) - camWorldOff;
        float3 worldW1    = float3(0.0f, 0.0f, 0.0f);
        float3 worldW2    = float3(0.0f, 0.0f, 0.0f);
        uint   windPasses = (windFade < 1.0f) ? 2u : 1u;

        [loop]
        for (uint wp = 0u; wp < windPasses; ++wp)
        {
            float3 sPos = (wp == 0u) ? samplePos1 : samplePos2;
            float3 wRes = eval_wind_field(sPos, tabA, windBuf, volBuf, samp64, samp66, cbC_64_z, propModeBit, propWindNonZero);
            if (wp == 0u)
                worldW1 = wRes;
            else
                worldW2 = wRes;
        }

        uint3  treeV       = pcg3d_tree_seed(instSeed);
        float3 treeHash    = float3(treeV) * INV_2_24;
        float2 treeVf      = float2(treeV.xy);
        uint   runSeed     = asuint(treeHash.z);
        float  curTimeO2Pi = asfloat(timeBuf.buf.Load(timeBuf.base + 1544u)) * INV_2PI;

        float  windStr = asfloat(windBuf.buf.Load(windBuf.base + 280u));
        float3 ws1     = worldW1 * windStr;

        float3 rLenSq = float3(dot(cR0.xyz, cR0.xyz), dot(cR1.xyz, cR1.xyz), dot(cR2.xyz, cR2.xyz));
        float3 invRS  = select(rLenSq > 0.0f, rsqrt(rLenSq), 0.0f);
        float3 localW = float3(dot(cR0.xyz, ws1), dot(cR1.xyz, ws1), dot(cR2.xyz, ws1)) * invRS;

        float  wLenSq = dot(localW, localW);
        float  wLen   = sqrt(wLenSq);
        float3 wDir   = (wLen > 1e-4f) ? (localW * rsqrt(wLenSq)) : float3(0.0f, 0.0f, 0.0f);

        uint   bOff  = branchIdx * 80u;
        uint   bHdr  = propTreeBuf.buf.Load(safe_addr(propTreeBuf.base, bOff));
        uint4  bP12  = propTreeBuf.buf.Load4(safe_addr(propTreeBuf.base, bOff + 12u));
        float4 bP28  = asfloat(propTreeBuf.buf.Load4(safe_addr(propTreeBuf.base, bOff + 28u)));
        float3 bAxV  = asfloat(propTreeBuf.buf.Load3(safe_addr(propTreeBuf.base, bOff + 44u)));
        float3 bOrig = asfloat(propTreeBuf.buf.Load3(safe_addr(propTreeBuf.base, bOff + 56u)));
        float3 bAxW  = asfloat(propTreeBuf.buf.Load3(safe_addr(propTreeBuf.base, bOff + 68u)));

        uint  depth = bHdr & 255u;
        float ownS  = saturate(dot(curLocalPos - bOrig, bAxW));

        // Ancestor branch hierarchy loop
        float3 delta  = float3(0.0f, 0.0f, 0.0f);
        float3 frameU = float3(1.0f, 0.0f, 0.0f);
        float3 frameV = float3(0.0f, 1.0f, 0.0f);
        float3 frameA = float3(0.0f, 0.0f, 1.0f);

        if (depth != 0u)
        {
            uint2 ancPack   = propTreeBuf.buf.Load2(safe_addr(propTreeBuf.base, bOff + 4u));
            float ownAttach = f16tof32(bP12.x & 65535u);
            uint  curPack   = ancPack.x;

            [loop]
            for (uint ai = 0u; ai < depth; ++ai)
            {
                uint aIdx = curPack & 255u;
                uint aOff = aIdx * 80u;

                uint   aHdr = propTreeBuf.buf.Load(safe_addr(propTreeBuf.base, aOff));
                uint4  aP12 = propTreeBuf.buf.Load4(safe_addr(propTreeBuf.base, aOff + 12u));
                float4 aP28 = asfloat(propTreeBuf.buf.Load4(safe_addr(propTreeBuf.base, aOff + 28u)));
                float3 aAxV = asfloat(propTreeBuf.buf.Load3(safe_addr(propTreeBuf.base, aOff + 44u)));

                float attachS = ownAttach;
                if (ai + 1u < depth)
                {
                    curPack = ((ai + 1u) == 4u) ? ancPack.y : (curPack >> 8);
                    uint nextIdx = curPack & 255u;
                    uint nextW12 = propTreeBuf.buf.Load(safe_addr(propTreeBuf.base, nextIdx * 80u + 12u));
                    attachS = f16tof32(nextW12 & 65535u);
                }

                float aLen   = f16tof32(aHdr >> 16);
                uint  aProf  = (aHdr >> 8) & 7u;
                float aAmp   = f16tof32(aP12.x >> 16) * windFade;
                float aWMin  = f16tof32(aP12.y & 65535u);
                float aWMax  = f16tof32(aP12.y >> 16);
                float aFreq0 = f16tof32(aP12.z & 65535u) * 0.01f;
                float aFreq1 = f16tof32(aP12.z >> 16) * 0.01f;
                float aOMin  = f16tof32(aP12.w & 65535u);
                float aOMax  = f16tof32(aP12.w >> 16);

                float curveT = saturate((wLen - aWMin) / (aWMax - aWMin));
                float curveR = windCurve1D.SampleLevel(samp65, curveT, 0.0f).x;
                float wStr   = aAmp * curveR;
                float oscAmp = lerp(aOMin, aOMax, wStr);

                uint2 h1 = pcg2d_24(runSeed + aIdx);
                uint2 h2 = pcg2d_24(h1.x);
                runSeed  = h2.x;

                float2 uvBase = (float2(h1) + treeVf) * INV_2_24;
                float2 dir    = normalize(mad(float2(h2), INV_2_23, -1.0f));
                float2 n0     = mad(noiseTex.SampleLevel(samp67, mad(dir, aFreq0 * curTimeO2Pi, uvBase), 0.0f).xy, 2.0f, -1.0f);
                float2 n1     = mad(noiseTex.SampleLevel(samp67, mad(dir, aFreq1 * curTimeO2Pi, uvBase), 0.0f).xy, 2.0f, -1.0f);
                float2 nOsc   = lerp(n0, n1, wStr) * oscAmp;

                float3 aAxU = aP28.yzw;
                float3 u    = frameU * aAxU.x + frameV * aAxU.y + frameA * aAxU.z;
                float3 v    = frameU * aAxV.x + frameV * aAxV.y + frameA * aAxV.z;
                float3 ax   = cross(u, v);

                float gain = wStr * aP28.x;
                float fU   = mad(dot(u, wDir), gain, nOsc.x);
                float fV   = mad(dot(v, wDir), gain, nOsc.y);

                float slU, slV;
                float3 stepD = eval_cantilever_disp(u, v, ax, attachS, aProf, aLen, fU, fV, slU, slV);
                delta += stepD * ((ai == 0u) ? shelter : 1.0f);

                frameU = normalize(u - slU * ax);
                frameV = normalize(v - slV * ax);
                frameA = normalize(ax + slU * u + slV * v);
            }
        }

        // Vertex's own branch bend
        {
            float bLen   = f16tof32(bHdr >> 16);
            uint  bProf  = (bHdr >> 8) & 7u;
            float bAmp   = f16tof32(bP12.x >> 16) * windFade;
            float bWMin  = f16tof32(bP12.y & 65535u);
            float bWMax  = f16tof32(bP12.y >> 16);
            float bFreq0 = f16tof32(bP12.z & 65535u) * 0.01f;
            float bFreq1 = f16tof32(bP12.z >> 16) * 0.01f;
            float bOMin  = f16tof32(bP12.w & 65535u);
            float bOMax  = f16tof32(bP12.w >> 16);

            float curveT = saturate((wLen - bWMin) / (bWMax - bWMin));
            float curveR = windCurve1D.SampleLevel(samp65, curveT, 0.0f).x;
            float wStr   = bAmp * curveR;
            float oscAmp = lerp(bOMin, bOMax, wStr);

            uint2 h1 = pcg2d_24(runSeed + branchIdx);
            uint2 h2 = pcg2d_24(h1.x);

            float2 uvBase = (float2(h1) + treeVf) * INV_2_24;
            float2 dir    = normalize(mad(float2(h2), INV_2_23, -1.0f));
            float2 n0     = mad(noiseTex.SampleLevel(samp67, mad(dir, bFreq0 * curTimeO2Pi, uvBase), 0.0f).xy, 2.0f, -1.0f);
            float2 n1     = mad(noiseTex.SampleLevel(samp67, mad(dir, bFreq1 * curTimeO2Pi, uvBase), 0.0f).xy, 2.0f, -1.0f);
            float2 nOsc   = lerp(n0, n1, wStr) * oscAmp;

            float3 bAxU = bP28.yzw;
            float3 u    = frameU * bAxU.x + frameV * bAxU.y + frameA * bAxU.z;
            float3 v    = frameU * bAxV.x + frameV * bAxV.y + frameA * bAxV.z;
            float3 ax   = cross(u, v);

            float gain = wStr * bP28.x;
            float fU   = mad(dot(u, wDir), gain, nOsc.x);
            float fV   = mad(dot(v, wDir), gain, nOsc.y);

            float slU, slV;
            float3 ownD = eval_cantilever_disp(u, v, ax, ownS, bProf, bLen, fU, fV, slU, slV);
            delta += ownD * ((depth == 0u) ? shelter : 1.0f);
        }

        // Distance-LOD trunk-only blend
        if (windFade < 1.0f)
        {
            float3 ws2     = worldW2 * windStr;
            float3 localW2 = float3(dot(cR0.xyz, ws2), dot(cR1.xyz, ws2), dot(cR2.xyz, ws2)) * invRS;

            float  w2LenSq = dot(localW2, localW2);
            float  w2Len   = sqrt(w2LenSq);
            float3 w2Dir   = (w2Len > 1e-4f) ? (localW2 * rsqrt(w2LenSq)) : float3(0.0f, 0.0f, 0.0f);

            uint4  tP12  = propTreeBuf.buf.Load4(safe_addr(propTreeBuf.base, lastNodeOff + 12u));
            float4 tP28  = asfloat(propTreeBuf.buf.Load4(safe_addr(propTreeBuf.base, lastNodeOff + 28u)));
            float3 tAxV  = asfloat(propTreeBuf.buf.Load3(safe_addr(propTreeBuf.base, lastNodeOff + 44u)));
            float3 tOrig = asfloat(propTreeBuf.buf.Load3(safe_addr(propTreeBuf.base, lastNodeOff + 56u)));
            float3 tAxW  = asfloat(propTreeBuf.buf.Load3(safe_addr(propTreeBuf.base, lastNodeOff + 68u)));

            uint  tProf  = (trunkHdr >> 8) & 7u;
            float tS     = saturate(dot(curLocalPos - tOrig, tAxW));
            float tAmp   = f16tof32(tP12.x >> 16);
            float tWMin  = f16tof32(tP12.y & 65535u);
            float tWMax  = f16tof32(tP12.y >> 16);
            float tFreq0 = f16tof32(tP12.z & 65535u) * 0.01f;
            float tFreq1 = f16tof32(tP12.z >> 16) * 0.01f;
            float tOMin  = f16tof32(tP12.w & 65535u);
            float tOMax  = f16tof32(tP12.w >> 16);

            float tRatio  = saturate((w2Len - tWMin) / (tWMax - tWMin));
            float tStr    = tAmp * tRatio;
            float tOscAmp = lerp(tOMin, tOMax, tStr);

            uint2 th1 = pcg2d_24(asuint(treeHash.z) + lastNodeIdx);
            uint2 th2 = pcg2d_24(th1.x);

            float2 tUvBase = (float2(th1) + treeVf) * INV_2_24;
            float2 tDir    = normalize(mad(float2(th2), INV_2_23, -1.0f));
            float2 tn0     = mad(noiseTex.SampleLevel(samp67, mad(tDir, tFreq0 * curTimeO2Pi, tUvBase), 0.0f).xy, 2.0f, -1.0f);
            float2 tn1     = mad(noiseTex.SampleLevel(samp67, mad(tDir, tFreq1 * curTimeO2Pi, tUvBase), 0.0f).xy, 2.0f, -1.0f);
            float2 tNOsc   = lerp(tn0, tn1, tStr) * tOscAmp;

            float3 tU    = tP28.yzw;
            float3 tV    = tAxV;
            float3 tAx   = cross(tU, tV);
            float  tGain = tStr * tP28.x;
            float  tfU   = mad(dot(tU, w2Dir), tGain, tNOsc.x);
            float  tfV   = mad(dot(tV, w2Dir), tGain, tNOsc.y);

            float slU2, slV2;
            float3 trunkD = eval_cantilever_disp(tU, tV, tAx, tS, tProf, trunkLen, tfU, tfV, slU2, slV2);
            delta = lerp(trunkD, delta, windFade);
        }

        // High-frequency leaf flutter along (curLocalT, localB, curLocalN)
        {
            uint3  lfH1     = pcg3d_24(uint3(asuint(treeHash.x), asuint(treeHash.y), asuint(vtxCol.y)));
            uint3  lfH2     = pcg3d_24(lfH1);
            float2 lfUvBase = float2(lfH1.xy) * INV_2_24;
            float2 lfDir    = normalize(mad(float2(lfH2.xy), INV_2_23, -1.0f));
            float  lfTime   = mad(cbC_112.z, vtxCol.z, curTimeO2Pi);

            float3 ln0 = mad(noiseTex.SampleLevel(samp67, mad(lfDir, (0.01f * cbC_80.z) * lfTime, lfUvBase), 0.0f).xyz, 2.0f, -1.0f);
            float3 ln1 = mad(noiseTex.SampleLevel(samp67, mad(lfDir, (0.01f * cbC_80.w) * lfTime, lfUvBase), 0.0f).xyz, 2.0f, -1.0f);

            float lfCurveT = saturate((length(ws1) - cbC_80.x) / (cbC_80.y - cbC_80.x));
            float flutterW = saturate(windCurve1D.SampleLevel(samp65, lfCurveT, 0.0f).y * windFade);

            float3 localB = cross(curLocalT, curLocalN) * bitanSign;
            float3 lnMix  = lerp(ln0, ln1, flutterW) * (0.01f * vtxCol.z);
            float  fT     = lnMix.x * lerp(cbC_96.x, cbC_96.y, flutterW);
            float  fB     = lnMix.y * lerp(cbC_96.z, cbC_96.w, flutterW);
            float  fN     = lnMix.z * lerp(cbC_112.x, cbC_112.y, flutterW);

            delta += fB * localB + fT * curLocalT + fN * curLocalN;
        }

        curLocalPos += delta;
    }

    // World & cascade shadow clip transform
    float3 curWorldPos = curLocalPos.x * cR0.xyz + curLocalPos.y * cR1.xyz + curLocalPos.z * cR2.xyz + curInstPos;

    float4 vp0 = asfloat(camCb.buf.Load4(camCb.base + 352u));
    float4 vp1 = asfloat(camCb.buf.Load4(camCb.base + 368u));
    float4 vp2 = asfloat(camCb.buf.Load4(camCb.base + 384u));
    float4 vp3 = asfloat(camCb.buf.Load4(camCb.base + 400u));

    MeshVert o;
    o.pos    = curWorldPos.x * vp0 + curWorldPos.y * vp1 + curWorldPos.z * vp2 + vp3;
    o.uv     = uv;
    o.color0 = float4(vtxCol.xyz, instAlpha);
    verts[tid] = o;
}
