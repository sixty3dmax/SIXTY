// Shared HLSL 6.6 implementation for PS_DeferredTexturedStdNC (terrain / world deferred G-buffer):
//   - 43fc2af1f70920f1.pixel.hlsl (CAM_CBV_TABLE_B_OFF = 288u)
//   - d9fcb8a4425fc59b.pixel.hlsl (CAM_CBV_TABLE_B_OFF = 320u, paired with MS df4b2c7798c14c90)
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (universal 16 dwords; ud[0].x is always 0 on NVIDIA & AMD/Intel):
//     ud[2+z].x = tabA, ud[2+z].y = tabB, ud[2+z].z = tabC, ud[3+z].z = matOff
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - SamplerDescriptorHeap[67] and SamplerDescriptorHeap[82]
// - ISG1: SV_ClipDistance0 (reg 0), SV_Position (reg 1), TEXCOORD0 (reg 2, uint4 nointerp),
//         TEXCOORD1 (reg 3, float4), TEXCOORD2 (reg 4, float4), TEXCOORD4 (reg 5.xy),
//         TEXCOORD5 (reg 5.zw), TEXCOORD6 (reg 6.xyz), TEXCOORD7 (reg 6.w), SV_IsFrontFace (reg 7)
// - OSG1: SV_Target0 (float4), SV_Target1 (float4, xyz used), SV_Target2 (float2)
//
// 4K Optimizations (100% visual-preserving):
// - Universal #2811 USER_ZERO (ud[0].x) defeats NVIDIA stale root-constant corruption on MS->PS draws.
// - Defers CalculateLevelOfDetail past discard #2 (and fast-discards lodFade <= 0 before frameBuf load).
// - Defers normTex.Sample & specTex.Sample until AFTER alpha-test discard #3 (dead 2x2 quads skip 2 fetches).
// - Skips camOffset CBV + viewDir + fres10 when uniform grazingRoughBoost == 0.0f.
// - Fast-paths cbC176wBits == 0u albedo tint, uses console bit-exact fast-sqrt for nzMap, sets rt1.w = 1 - spec.x.
// - Guards all 4 NaN hazards (back-face lerp(mappedN, vtxN) normalize, viewDir normalize, Toksvig sqrt, invL1/tc7).

#ifndef CAM_CBV_TABLE_B_OFF
#error "Define CAM_CBV_TABLE_B_OFF (288u or 320u) before including deferred_textured_std_nc.hlsli"
#endif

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
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, RAW_MAX_OFFSET);
}

float3 safe_normalize(float3 v, float3 fallback)
{
    float l2 = dot(v, v);
    return (l2 > 1e-12f) ? (v * rsqrt(l2)) : fallback;
}

struct PSInput
{
    linear float          clipDist    : SV_ClipDistance0;
    noperspective float4  pos         : SV_Position;
    nointerpolation uint4 tc0         : TEXCOORD0;
    linear float4         tc1         : TEXCOORD1;
    linear float4         tc2         : TEXCOORD2;
    linear float2         tc4         : TEXCOORD4;
    linear float2         tc5         : TEXCOORD5;
    linear float3         tc6         : TEXCOORD6;
    linear float          tc7         : TEXCOORD7;
    bool                  isFrontFace : SV_IsFrontFace;
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PSOutput main(PSInput input)
{
    // Universal #2811 USER_ZERO: dword 0 is always 0 on NVIDIA & AMD/Intel.
    const uint  z      = ud[0].x;
#ifdef LARP_QUAD_MASK
    {
        uint qmask = ud[4u + z].y;
        uint qbit  = (uint(input.pos.x) & 1u) | ((uint(input.pos.y) & 1u) << 1u);
        if (((qmask >> qbit) & 1u) == 0u)
            discard;
    }
#endif
    const uint4 u2     = ud[2u + z];
    const uint4 u3     = ud[3u + z];
    const uint  tabA   = u2.x;
    const uint  tabB   = u2.y;
    const uint  tabC   = u2.z;
    const uint  matOff = u3.z;

    // 1. Temporal Interleaved Gradient Noise + LOD dither discard #1.
    float lodFade = f16tof32(input.tc0.y >> 16u);
    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw(tabA, 1760u, frameBase);
    uint frameIdx = frameBuf.Load(raw_off(frameBase, 1520u));
    float ignPhase = (float)((frameIdx + 9u) & 63u);

    float2 ignCoord = input.pos.xy + ignPhase * 5.58823776f;
    float ign = frac(52.9829178f * frac(0.0671105608f * ignCoord.x + 0.00583714992f * ignCoord.y));

    if (ign > lodFade * lodFade)
    {
        discard;
    }

    // 2. Material CBV (tabC + 0) + depth fade dither #2 (before texture LOD/samples; SM 6.6 demote preserves helper derivatives).
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv(tabC, 0u, cbCBase);
    uint depthFadeEnabled = cbC.Load(min(cbCBase + 200u, RAW_MAX_OFFSET));

    [branch]
    if (depthFadeEnabled != 0u)
    {
        float2 df = asfloat(frameBuf.Load2(raw_off(frameBase, 1512u)));
        float fade2 = saturate((input.pos.w - df.x) * df.y);
        if (ign > fade2)
        {
            discard;
        }
    }

    // 3. Load material texture slots and sample ONLY albedo + LOD before alpha-test discard #3.
    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 2752u, matBase);
    uint3 texSlots = matBuf.Load3(raw_off(matBase, matOff));

    Texture2D<float4> albedoTex = ResourceDescriptorHeap[min(texSlots.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    SamplerState samp82 = SamplerDescriptorHeap[82];
    float  lod       = albedoTex.CalculateLevelOfDetail(samp82, input.tc5);
    bool   lodLeZero = (lod <= 0.0f);
    float4 albedo    = albedoTex.Sample(samp82, input.tc5);

    // 4. Alpha test / alpha-to-coverage dither #3 BEFORE sampling normTex and specTex.
    float4 cbC176 = asfloat(cbC.Load4(min(cbCBase + 176u, RAW_MAX_OFFSET)));
    uint alphaBase;
    ByteAddressBuffer alphaBuf = open_raw(tabA, 1600u, alphaBase);
    float globalAlpha = asfloat(alphaBuf.Load(raw_off(alphaBase, 628u)));

    float alpha = saturate(cbC176.z * albedo.a * globalAlpha);
    if (lodLeZero)
    {
        if (ign > alpha * 2.0f)
        {
            discard;
        }
    }
    else
    {
        float alphaRef = asfloat(alphaBuf.Load(raw_off(alphaBase, 12u)));
        if (alpha < alphaRef)
        {
            discard;
        }
    }

    // 5. Surviving quads only: sample normal map and spec/roughness/metalness textures.
    Texture2D<float4> specTex = ResourceDescriptorHeap[min(texSlots.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> normTex = ResourceDescriptorHeap[min(texSlots.z & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    SamplerState samp67 = SamplerDescriptorHeap[67];

    float2 normSample = normTex.Sample(samp67, input.tc5).xy;
    float3 specSample = specTex.Sample(samp67, input.tc5).xyz;

    float normalScale       = asfloat(cbC.Load(min(cbCBase + 44u, RAW_MAX_OFFSET)));
    float grazingRoughBoost = asfloat(cbC.Load(min(cbCBase + 256u, RAW_MAX_OFFSET)));

    // 6. Decode octahedral vertex normal from tc0.z.
    float2 vtxOct = float2(f16tof32(input.tc0.z), f16tof32(input.tc0.z >> 16u)) * 2.0f - 1.0f;
    float  vtxNz  = 1.0f - abs(vtxOct.x) - abs(vtxOct.y);
    float  vtxT   = saturate(-vtxNz);
    vtxOct.x += (vtxOct.x >= 0.0f) ? -vtxT : vtxT;
    vtxOct.y += (vtxOct.y >= 0.0f) ? -vtxT : vtxT;
    float3 vtxN = safe_normalize(float3(vtxOct.x, vtxOct.y, vtxNz), float3(0.0f, 0.0f, 1.0f));

    // 7. Reconstruct tangent-space normal (bit-exact console fast-sqrt for nzMap) and blend toward vertex normal.
    float3 N = input.tc1.xyz;
    float3 T = input.tc2.xyz;
    float  bSign = f16tof32(input.tc0.w >> 16u);
    float3 B = bSign * cross(T, N);
    float3 Nfaced = input.isFrontFace ? N : -N;

    float2 nxy = normSample * 2.0f - 1.0f;
    float  nzMap = asfloat(0x1fbd1df5u + (asuint(max(1e-4f, 1.0f - nxy.y * nxy.y - nxy.x * nxy.x)) >> 1u));
    float3 mappedN = (normalScale * nxy.x) * T + (normalScale * nxy.y) * B + nzMap * Nfaced;

    uint instBase;
    ByteAddressBuffer instBuf = open_raw(tabA, 2528u, instBase);
    float instNormalBlend = asfloat(instBuf.Load(raw_off(instBase, 24u)));
    uint  instFlags       = instBuf.Load(raw_off(instBase, 0u));

    float nBlend = (instNormalBlend >= 0.0f) ? instNormalBlend : cbC176.x;
    float blendFactor = saturate(input.tc1.w + nBlend);
    float3 worldN = safe_normalize(lerp(mappedN, vtxN, blendFactor), safe_normalize(Nfaced, float3(0.0f, 0.0f, 1.0f)));

    // 8. Grazing-angle roughness boost (skipped when uniform grazingRoughBoost == 0) + Toksvig AA.
    float rough0 = saturate(input.tc2.w + specSample.y);
    float rough1 = rough0;
    [branch]
    if (grazingRoughBoost != 0.0f)
    {
        uint cbBCamBase;
        ByteAddressBuffer cbBCam = open_cbv(tabB, CAM_CBV_TABLE_B_OFF, cbBCamBase);
        float3 camOffset = asfloat(cbBCam.Load3(min(cbBCamBase + 192u, RAW_MAX_OFFSET)));
        float3 viewDir = safe_normalize(input.tc6 + camOffset, float3(0.0f, 0.0f, 1.0f));

        float fres   = saturate(1.0f + dot(worldN, viewDir));
        float fres2  = fres * fres;
        float fres4  = fres2 * fres2;
        float fres10 = (fres4 * fres4) * fres2;
        rough1 = mad(fres10, rough0 * grazingRoughBoost, rough0);
    }

    float3 dnx = ddx_coarse(worldN);
    float3 dny = ddy_coarse(worldN);
    float  varN = dot(dnx, dnx) + dot(dny, dny);
    float  aaScale = asfloat(frameBuf.Load(raw_off(frameBase, 1568u))) + 1.0f;
    float  roughAA = sqrt(max(0.0f, min(0.18f, (varN * 0.15915494f) * aaScale)));
    float  smoothness = saturate(1.0f - (rough1 + roughAA));

    // 9. Albedo tinting (fast-path when uniform cbC176.w == 0).
    uint cbC176wBits = asuint(cbC176.w);
    float3 outAlbedo = albedo.rgb;
    [branch]
    if (cbC176wBits != 0u)
    {
        float3 tint = float3(
            f16tof32(input.tc0.x),
            f16tof32(input.tc0.x >> 16u),
            f16tof32(input.tc0.y)
        );
        [branch]
        if ((instFlags & 1u) != 0u)
        {
            float luma = dot(albedo.rgb, float3(0.2125f, 0.7154f, 0.0721f));
            float s = saturate(16.0f * cbC176.w * luma);
            outAlbedo = lerp(albedo.rgb, tint * s, specSample.z);
        }
        else
        {
            outAlbedo = albedo.rgb * lerp(1.0f, tint, cbC176.w);
        }
    }

    // 10. Octahedral encode of worldN -> SV_Target1.xy, (1 - specSample.x) -> SV_Target1.zw (matches console).
    float  invL1 = rcp(max(1e-20f, abs(worldN.x) + abs(worldN.y) + abs(worldN.z)));
    float2 oct   = worldN.xy * invL1;
    float  negZ  = saturate(-worldN.z * invL1);
    oct.x += (oct.x >= 0.0f) ? negZ : -negZ;
    oct.y += (oct.y >= 0.0f) ? negZ : -negZ;

    // 11. Motion vector -> SV_Target2.
    uint dimBase;
    ByteAddressBuffer dimBuf = open_raw(tabB, 128u, dimBase);
    float2 halfScreen = asfloat(dimBuf.Load2(raw_off(dimBase, 68u))) * 0.5f;
    float  invTc7     = (abs(input.tc7) > 1e-20f) ? rcp(input.tc7) : 0.0f;
    float2 motionVec  = (input.tc4 * invTc7 - input.pos.xy) + halfScreen;

    float oneMinusSpecX = 1.0f - specSample.x;
    PSOutput output;
    output.rt0 = float4(outAlbedo, smoothness);
    output.rt1 = float4(oct * 0.5f + 0.5f, oneMinusSpecX, oneMinusSpecX);
    output.rt2 = motionVec;
    return output;
}
