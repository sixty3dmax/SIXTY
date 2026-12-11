// Shared HLSL 6.6 implementation for PS_PropFoliageDeferredTo_GBuffer:
//   - 6539386abadf88c7.pixel.hlsl (FOLIAGE_JITTER_TABLE_B_OFF = 224u, FOLIAGE_CAM_CBV_TABLE_B_OFF = 384u)
//   - 64ea0f3428db6a24.pixel.hlsl (FOLIAGE_JITTER_TABLE_B_OFF = 192u, FOLIAGE_CAM_CBV_TABLE_B_OFF = 320u)
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (universal 16 dwords: ud[0].x is always 0 on NVIDIA & AMD/Intel):
//     ud[2+z].x = slot 0 table (A), ud[2+z].y = slot 1 table (B), ud[2+z].z = slot 2 table (C),
//     ud[3+z].z = slot 4 Constants dword 1 (matByteOff).
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - No static samplers (uses SamplerDescriptorHeap[82, 75, 67]).
// - ISG1 matches paired Mesh Shaders (89a62261 / adc5c689) registers 0..9 identically.
// - OSG1: SV_Target0 (xyzw), SV_Target1 (xyzw), SV_Target2 (xy).
//
// 4K Optimizations (100% visual-preserving):
// - Universal #2811 USER_ZERO (ud[0].x) dynamic row indexing prevents NVIDIA stale root-constant black/flashing foliage.
// - Exact linear-bounds Kill #2 short-circuit BEFORE the 27-tap voxel occlusion loop AND BEFORE normTex/specTex:
//   `voxOcc` only feeds the binary IGN discard threshold, and `fadeFactor(voxOcc)` is linear on [0, 1].
//   Guaranteed-killed pixels discard early (letting hardware kill dead 2x2 quads before norm/spec samples);
//   guaranteed-surviving pixels skip the entire voxel volume search & 27-tap bitfield loop!
// - Voxel loop reordered to oz/oy/ox with per-row 32-bit word caching: `cx` is stride-1 bit, cutting global
//   matBuf bitfield loads ~2.5-3x and hoisting row-base math out of the inner loop.
// - Volume search skips empty slots (bfByteOff == 0xffffffffu) before loading 19 dwords, replaces edgeDist + sqrt
//   with squared distance, and eliminates double rcp.
// - Coalesces cbC (Load4 at 152u), frmBuf (Load3 at 1512u), ditherCfgBuf (Load4 at 608u), and uses 1 rsqrt in Kill #1.
// - NaN guards on negative falloffExp, specAA sqrt, invL1, and invPrevW.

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
static const uint TITLE_VIEW_LIMIT = TITLE_LIMIT;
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

uint title_slot(uint idx)
{
    return min(idx & 0x07ffffffu, TITLE_VIEW_LIMIT);
}

float3 safe_normalize(float3 v)
{
    float l2 = dot(v, v);
    return (l2 > 0.0f) ? (v * rsqrt(l2)) : float3(0.0f, 0.0f, 0.0f);
}

float rdn_frac(float x)
{
    float r = frac(x);
    return (r >= 1.0f) ? asfloat(0x3f7fffffu) : r;
}

struct PSInput
{
    noperspective float4 svPos        : SV_Position;   // reg 0: xyzw
    linear float4        tc0          : TEXCOORD0;     // reg 1: xyzw
    linear float3        tc1          : TEXCOORD1;     // reg 2: xyz
    linear float         color3       : COLOR3;        // reg 2: w
    linear float3        tc11         : TEXCOORD11;    // reg 3: xyz
    linear float3        tc2          : TEXCOORD2;     // reg 4: xyz
    linear float3        tc3          : TEXCOORD3;     // reg 5: xyz
    linear float3        tc4          : TEXCOORD4;     // reg 6: xyz
    nointerpolation uint tc5          : TEXCOORD5;     // reg 7: x
    nointerpolation uint isFrontFace  : SV_IsFrontFace;// reg 7: y
    linear float4        color1       : COLOR1;        // reg 8: xyzw
    linear float4        tc6          : TEXCOORD6;     // reg 9: xyzw
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PSOutput main(PSInput inp)
{
    // Universal #2811 USER_ZERO: dword 0 (ud[0].x) is always 0 (draw.rs zero-inits; PS SGPRs start at s8).
    const uint z = ud[0].x;
#ifdef LARP_QUAD_MASK
    {
        uint qmask = ud[4u + z].y;
        uint qbit  = (uint(inp.svPos.x) & 1u) | ((uint(inp.svPos.y) & 1u) << 1u);
        if (((qmask >> qbit) & 1u) == 0u)
            discard;
    }
#endif
    const uint4 r2 = ud[2u + z];
    const uint4 r3 = ud[3u + z];
    const uint tabA       = r2.x;
    const uint tabB       = r2.y;
    const uint tabC       = r2.z;
    const uint matByteOff = r3.z;

    const float2 uv = inp.tc0.xy;
    const float faceSign = (inp.isFrontFace != 0u) ? 1.0f : -1.0f;

    // Bindless texture indices from buffer at table A + 0xac0 (2752), also used as voxel bitfield buffer.
    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 2752u, matBase);
    uint3 texIndices = matBuf.Load3(raw_off(matBase, matByteOff));
    const uint albedoSlot = title_slot(texIndices.x);
    const uint specSlot   = title_slot(texIndices.y);
    const uint normSlot   = title_slot(texIndices.z);

    // Sample albedo texture (SamplerDescriptorHeap[82]) before Kill #1.
    Texture2D<float4> albedoTex = ResourceDescriptorHeap[albedoSlot];
    SamplerState sampAlbedo = SamplerDescriptorHeap[82];
    float4 albedo = albedoTex.Sample(sampAlbedo, uv);

    // Open material CBV (table C + 0x000) and coalesce 0x98..0xa4 (fadeEnable, baseCutoff, grazingExp, maxCutoff).
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv(tabC, 0u, cbCBase);
    uint4 cbC98 = cbC.Load4(min(cbCBase + 152u, RAW_MAX_OFFSET));
    const uint  fadeEnable = cbC98.x;
    const float baseCutoff = asfloat(cbC98.y);
    const float grazingExp = asfloat(cbC98.z);
    const float maxCutoff  = asfloat(cbC98.w);

    [branch]
    if (grazingExp != 0.0f)
    {
        float3 dpdx = ddx_coarse(inp.tc11);
        float3 dpdy = ddy_coarse(inp.tc11);
        float3 faceRaw = cross(dpdx, dpdy);
        float denom2 = dot(faceRaw, faceRaw) * dot(inp.tc11, inp.tc11);
        float ndotv = (denom2 > 0.0f) ? (abs(dot(inp.tc11, faceRaw)) * rsqrt(denom2)) : 0.0f;
        float thresh = min(maxCutoff, baseCutoff + (1.0f - ((ndotv > 0.0f) ? exp2(grazingExp * log2(ndotv)) : 0.0f)));
        if (thresh > saturate(albedo.a))
        {
            discard;
        }
    }
    else
    {
        [branch]
        if (baseCutoff != 0.0f)
        {
            float thresh = min(maxCutoff, baseCutoff);
            if (thresh > saturate(albedo.a))
            {
                discard;
            }
        }
    }

    // Object metadata lookup: table B + 0x60 -> table A + 0xb20 -> table A + 0x320.
    uint propBase;
    ByteAddressBuffer propBuf = open_raw(tabB, 96u, propBase);
    uint propIdx = propBuf.Load(raw_off(propBase, 20u));

    uint objTblBase;
    ByteAddressBuffer objTblBuf = open_raw(tabA, 2848u, objTblBase);
    uint objPacked = objTblBuf.Load(raw_off(objTblBase, propIdx * 48u + 36u));
    const uint objOff = (objPacked & 0xffffu) * 76u;

    uint voxCfgBase;
    ByteAddressBuffer voxCfgBuf = open_raw(tabA, 288u, voxCfgBase);
    uint voxGlobalFlags = voxCfgBuf.Load(raw_off(voxCfgBase, 40u));

    uint objVoxBase;
    ByteAddressBuffer objVoxBuf = open_raw(tabA, 800u, objVoxBase);
    uint objFlags = objVoxBuf.Load(raw_off(objVoxBase, objOff + 72u));

    // Precompute Kill #2 IGN threshold & exact linear bounds over voxOcc in [0, 1]
    // BEFORE the expensive 27-tap voxel loop and BEFORE normTex/specTex sampling!
    uint frmBase;
    ByteAddressBuffer frmBuf = open_raw(tabA, 1760u, frmBase); // 0x6e0
    uint3 frmFade = frmBuf.Load3(raw_off(frmBase, 1512u));     // 0x5e8, 0x5ec, 0x5f0
    const float2 fadeRange = asfloat(frmFade.xy);
    const uint   frameIdx  = frmFade.z;

    float3 c84 = asfloat(cbC.Load3(min(cbCBase + 132u, RAW_MAX_OFFSET))); // 0x84: normalScale, grazingRoughScale, alphaScale

    int uvInt = int(10.0f * uv.y);
    float fadeT = 1.0f;
    float fadeT3 = 1.0f;
    [branch]
    if ((objFlags & 2u) == 0u && fadeEnable != 0u)
    {
        fadeT = saturate(fadeRange.y * (inp.svPos.w - fadeRange.x));
        fadeT3 = (fadeT * fadeT) * fadeT;
        uvInt = int(fadeT3 * float(uvInt));
    }

    uint seed = (((uint(uvInt) << 4u) | 9u) + frameIdx) & 63u;
    float2 ignPos = mad(asfloat(0x40b2d2d8u), float(seed), inp.svPos.xy);
    float ign = rdn_frac(mad(asfloat(0x3d897143u), ignPos.x, asfloat(0x3bbf4590u) * ignPos.y));
    ign = rdn_frac(asfloat(0x4253ee82u) * ign);

    uint ditherCfgBase;
    ByteAddressBuffer ditherCfgBuf = open_raw(tabA, 1600u, ditherCfgBase); // 0x640
    uint4 ditherCfg = ditherCfgBuf.Load4(raw_off(ditherCfgBase, 608u));    // 0x260..0x26c (.x = fadeW, .w = alphaMul)
    const float ditherFadeW = asfloat(ditherCfg.x);
    const float alphaMul    = asfloat(ditherCfg.w);

    uint ditherInvBase;
    ByteAddressBuffer ditherInvBuf = open_raw(tabB, 32u, ditherInvBase);   // 0x20
    const uint ditherInv = ditherInvBuf.Load(raw_off(ditherInvBase, 32u));

    const float baseOp = inp.color3 * fadeT;
    const float alphaVal = saturate((c84.z * albedo.a) * alphaMul);

    // Exact endpoints of fadeFactor(voxOcc) at voxOcc = 0 and voxOcc = 1:
    const float fAt0 = (ditherInv != 0u) ? ditherFadeW : (1.0f - ditherFadeW);
    const float fAt1 = (ditherInv != 0u) ? (ditherFadeW * (1.0f - baseOp)) : mad(-ditherFadeW, 1.0f - baseOp, 1.0f);
    const bool voxEnabled = ((voxGlobalFlags & 1u) == 1u) && ((objFlags & 16u) == 0u);

    if (!voxEnabled)
    {
        // voxOcc is guaranteed 1.0f -> run exact Kill #2 right now before norm/spec samples!
        if (ign > alphaVal * fAt1)
        {
            discard;
        }
    }
    else
    {
        const float fMin = min(fAt0, fAt1);
        const float fMax = max(fAt0, fAt1);

        // 1) Guaranteed killed for every voxOcc in [0, 1] -> discard before voxel loop & norm/spec!
        if (ign > alphaVal * fMax + 1e-5f)
        {
            discard;
        }

        // 2) Only run the expensive 27-tap voxel loop if the pixel's survival actually depends on voxOcc!
        //    (Skipped completely for guaranteed-surviving pixels and helper/killed lanes.)
        [branch]
        if (ign > alphaVal * fMin - 1e-5f && !IsHelperLane())
        {
            float voxOcc = 1.0f;
            uint volCount = min(objVoxBuf.Load(raw_off(objVoxBase, objOff)), 128u);
            [branch]
            if (volCount > 0u)
            {
                uint camBase;
                ByteAddressBuffer camCb = open_cbv(tabB, FOLIAGE_CAM_CBV_TABLE_B_OFF, camBase);
                float3 camOrigin = asfloat(camCb.Load3(min(camBase + 192u, RAW_MAX_OFFSET)));
                float3 relPos = inp.tc4 - camOrigin;

                uint voxDescBase;
                ByteAddressBuffer voxDescBuf = open_raw(tabA, 2272u, voxDescBase);
                float maxDist = max(asfloat(voxCfgBuf.Load(raw_off(voxCfgBase, 32u))), 0.0f);
                float maxDistSq = maxDist * maxDist;

                bool foundInside = false;
                uint foundBfOff = 0xffffffffu;
                uint3 foundDims = uint3(0u, 0u, 0u);
                float3 foundGridPos = float3(0.0f, 0.0f, 0.0f);

                for (uint vi = 0u; vi < volCount; ++vi)
                {
                    uint volIdx = objVoxBuf.Load(raw_off(objVoxBase, objOff + 4u + (vi << 2u)));
                    uint volOff = volIdx * 84u;

                    uint bfByteOff = voxDescBuf.Load(raw_off(voxDescBase, volOff));
                    if (bfByteOff == 0xffffffffu)
                    {
                        continue;
                    }

                    float4 r0 = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 4u)));
                    float4 r1 = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 20u)));
                    float4 r2m = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 36u)));
                    uint4 dMin = voxDescBuf.Load4(raw_off(voxDescBase, volOff + 52u));
                    float3 bMax = asfloat(voxDescBuf.Load3(raw_off(voxDescBase, volOff + 68u)));

                    uint dimsPacked = dMin.x;
                    float3 bMin = asfloat(dMin.yzw);
                    uint3 dims = uint3(dimsPacked & 1023u, (dimsPacked >> 10u) & 1023u, (dimsPacked >> 20u) & 1023u);
                    float3 fDims = float3(dims);
                    float3 span = bMax - bMin;
                    float3 invSpan = rcp(span);

                    float3 d = relPos - float3(r0.w, r1.w, r2m.w);
                    float3 local = d.x * r0.xyz + d.y * r1.xyz + d.z * r2m.xyz;
                    float3 gridPos = (local - bMin) * (fDims * invSpan);

                    bool inside = all(gridPos >= 0.0f) && all(gridPos < fDims);
                    bool hit = inside;
                    if (!inside && maxDist > 0.0f)
                    {
                        float3 delta = (gridPos - clamp(gridPos, 0.0f, fDims)) * (span * rcp(fDims));
                        hit = dot(delta, delta) <= maxDistSq;
                    }

                    if (hit)
                    {
                        foundInside = inside;
                        foundBfOff = bfByteOff;
                        foundDims = dims;
                        foundGridPos = gridPos;
                        break;
                    }
                }

                [branch]
                if (foundInside)
                {
                    float falloffExp = asfloat(voxCfgBuf.Load(raw_off(voxCfgBase, 12u)));
                    int3 baseCell = int3(floor(foundGridPos));
                    float3 fracOff = 0.5f - foundGridPos;
                    const float NEG_TWO_THIRDS = asfloat(0xbf2aaaabu);

                    float occSum = 0.0f;
                    float wSum = 0.0f;

                    // Reordered oz (outer) -> oy (middle) -> ox (inner): cx is stride-1 bit,
                    // so all 3 ox taps share 1 matBuf word in 30/32 cases (~2.5-3x fewer global loads!).
                    [branch]
                    if (falloffExp > 0.0f)
                    {
                        const bool expIs1 = (falloffExp == 1.0f);
                        const bool expIs2 = (falloffExp == 2.0f);

                        for (int oz = -1; oz <= 1; ++oz)
                        {
                            int cz = baseCell.z + oz;
                            bool inZ = (uint(cz) < foundDims.z);
                            float dz = fracOff.z + float(cz);
                            float dz2 = dz * dz;

                            for (int oy = -1; oy <= 1; ++oy)
                            {
                                int cy = baseCell.y + oy;
                                float dy = fracOff.y + float(cy);
                                float dyz2 = mad(dy, dy, dz2);
                                if (dyz2 >= 2.25f) continue;

                                bool inYZ = inZ && (uint(cy) < foundDims.y);
                                uint rowBase = inYZ ? ((uint(cz) * foundDims.y + uint(cy)) * foundDims.x) : 0u;
                                uint cachedWordOff = 0xffffffffu;
                                uint cachedBits = 0u;

                                [unroll]
                                for (int ox = -1; ox <= 1; ++ox)
                                {
                                    int cx = baseCell.x + ox;
                                    float dx = fracOff.x + float(cx);
                                    float d2 = mad(dx, dx, dyz2);
                                    if (d2 >= 2.25f) continue;

                                    float t = saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS);
                                    float w = expIs1 ? t : (expIs2 ? (t * t) : ((t > 0.0f) ? exp2(falloffExp * log2(t)) : 0.0f));

                                    if (inYZ && (uint(cx) < foundDims.x))
                                    {
                                        uint bitIdx = rowBase + uint(cx);
                                        uint wordOff = (bitIdx >> 5u) << 2u;
                                        if (wordOff != cachedWordOff)
                                        {
                                            cachedWordOff = wordOff;
                                            cachedBits = matBuf.Load(raw_off(matBase, foundBfOff + wordOff));
                                        }
                                        if ((cachedBits & (1u << (bitIdx & 31u))) != 0u)
                                        {
                                            occSum += w;
                                        }
                                    }
                                    wSum += w;
                                }
                            }
                        }
                    }
                    else
                    {
                        const bool expNonZero = (falloffExp != 0.0f);
                        for (int oz = -1; oz <= 1; ++oz)
                        {
                            int cz = baseCell.z + oz;
                            bool inZ = (uint(cz) < foundDims.z);
                            float dz = fracOff.z + float(cz);
                            float dz2 = dz * dz;

                            for (int oy = -1; oy <= 1; ++oy)
                            {
                                int cy = baseCell.y + oy;
                                bool inYZ = inZ && (uint(cy) < foundDims.y);
                                float dy = fracOff.y + float(cy);
                                float dyz2 = mad(dy, dy, dz2);
                                uint rowBase = inYZ ? ((uint(cz) * foundDims.y + uint(cy)) * foundDims.x) : 0u;
                                uint cachedWordOff = 0xffffffffu;
                                uint cachedBits = 0u;

                                [unroll]
                                for (int ox = -1; ox <= 1; ++ox)
                                {
                                    int cx = baseCell.x + ox;
                                    float w = 1.0f;
                                    if (expNonZero)
                                    {
                                        float dx = fracOff.x + float(cx);
                                        float t = max(1e-6f, saturate((sqrt(mad(dx, dx, dyz2)) - 1.5f) * NEG_TWO_THIRDS));
                                        w = exp2(falloffExp * log2(t));
                                    }

                                    if (inYZ && (uint(cx) < foundDims.x))
                                    {
                                        uint bitIdx = rowBase + uint(cx);
                                        uint wordOff = (bitIdx >> 5u) << 2u;
                                        if (wordOff != cachedWordOff)
                                        {
                                            cachedWordOff = wordOff;
                                            cachedBits = matBuf.Load(raw_off(matBase, foundBfOff + wordOff));
                                        }
                                        if ((cachedBits & (1u << (bitIdx & 31u))) != 0u)
                                        {
                                            occSum += w;
                                        }
                                    }
                                    wSum += w;
                                }
                            }
                        }
                    }

                    voxOcc = (wSum > 0.0f) ? saturate(mad(-occSum, rcp(wSum), 1.0f)) : 1.0f;
                }
            }

            float invOp = 1.0f - (voxOcc * baseOp);
            float fadeFactor = (ditherInv != 0u) ? (ditherFadeW * invOp) : mad(-ditherFadeW, invOp, 1.0f);
            if (ign > alphaVal * fadeFactor)
            {
                discard;
            }
        }
    }

    // Sample normal & spec/rough/tint maps (SM 6.6 discard is demote-to-helper, so derivatives stay valid,
    // while all-dead 2x2 quads exited above before issuing these two texture fetches!).
    Texture2D<float4> normTex = ResourceDescriptorHeap[normSlot];
    Texture2D<float4> specTex = ResourceDescriptorHeap[specSlot];
    SamplerState sampNorm = SamplerDescriptorHeap[75];
    SamplerState sampSpec = SamplerDescriptorHeap[67];

    float2 normRG = normTex.Sample(sampNorm, uv).xy;
    float4 specSample = specTex.Sample(sampSpec, uv);

    // Material constants from cbC.
    float2 c20 = asfloat(cbC.Load2(min(cbCBase + 32u, RAW_MAX_OFFSET))); // 0x20: tintStrength, lumaScale

    // Tangent-space normal -> world-space normal.
    float2 nTS_xy = mad(normRG, 2.0f, -1.0f);
    float nTS_z = sqrt(max(asfloat(0x38d1b717u), mad(-nTS_xy.x, nTS_xy.x, mad(-nTS_xy.y, nTS_xy.y, 1.0f))));
    if (c84.x != 1.0f)
    {
        nTS_xy *= c84.x;
    }

    float3 vtxN = inp.tc1 * faceSign;
    float3 N_ws = safe_normalize(inp.tc2 * nTS_xy.x + inp.tc3 * nTS_xy.y + vtxN * nTS_z);

    // Specular anti-aliasing from coarse normal derivatives + grazing roughness boost.
    float3 dNdx = ddx_coarse(N_ws);
    float3 dNdy = ddy_coarse(N_ws);
    float normVar = dot(dNdy, dNdy) + dot(dNdx, dNdx);

    float roughMipBias = asfloat(frmBuf.Load(raw_off(frmBase, 1568u))); // 0x620

    const float INV_TWO_PI = asfloat(0x3e22f983u);
    float specAA = sqrt(max(0.0f, min(asfloat(0x3e3851ecu), (INV_TWO_PI * normVar) * (roughMipBias + 1.0f))));

    float3 viewDir = safe_normalize(inp.tc4);
    float fres1 = saturate(1.0f + dot(N_ws, viewDir));
    float fres2 = fres1 * fres1;
    float fres4 = fres2 * fres2;
    float fres10 = (fres4 * fres4) * fres2;
    float baseRough = mad(fres10, mad(c84.y + 1.0f, specSample.g, -specSample.g), specSample.g);
    float roughness = saturate(baseRough + specAA);

    // Albedo vertex tinting.
    float luma = mad(asfloat(0x3d93a92au), albedo.b, mad(asfloat(0x3e59999au), albedo.r, asfloat(0x3f372474u) * albedo.g));
    float tintLuma = c20.y * luma;
    float tintMask = c20.x * (specSample.a * inp.color1.w);
    float3 tintedAlbedo = mad(mad(tintLuma, inp.color1.rgb, -albedo.rgb), tintMask, albedo.rgb);

    // Motion vectors (scaled by fadeT3 when distance fade is active).
    uint jitterBase;
    ByteAddressBuffer jitterBuf = open_raw(tabB, FOLIAGE_JITTER_TABLE_B_OFF, jitterBase);
    float2 jitterDelta = asfloat(jitterBuf.Load2(raw_off(jitterBase, 68u))); // 0x44, 0x48

    float invPrevW = (abs(inp.tc6.w) > 1e-6f) ? rcp(inp.tc6.w) : 0.0f;
    float2 mv = mad(jitterDelta, 0.5f, mad(inp.tc6.xy, invPrevW, -inp.svPos.xy)) * fadeT3;

    // Octahedral normal encoding (guarded against degenerate N_ws == 0).
    float l1 = abs(N_ws.y) + abs(N_ws.x) + abs(N_ws.z);
    float invL1 = (l1 > 1e-20f) ? rcp(l1) : 0.0f;
    float nx = N_ws.x * invL1;
    float ny = N_ws.y * invL1;
    float negNz = saturate(N_ws.z * (-invL1));
    float encX = mad(mad(N_ws.x, invL1, (nx >= 0.0f) ? negNz : -negNz), 0.5f, 0.5f);
    float encY = mad(mad(N_ws.y, invL1, (ny >= 0.0f) ? negNz : -negNz), 0.5f, 0.5f);

    float invSpecR = 1.0f - specSample.r;

    PSOutput outp;
    outp.rt0 = float4(tintedAlbedo, 1.0f - roughness);
    outp.rt1 = float4(encX, encY, invSpecR, invSpecR);
    outp.rt2 = mv;
    return outp;
}
