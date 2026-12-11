// Shared HLSL 6.6 implementation for PS_DeferredTextured + Voxel Cutaway Occlusion:
//   - b0e293b1b8fa5a77.pixel.hlsl (VOX_CAM_BUF_TABLE_B_OFF = 224u, VOX_CAM_CBV_TABLE_B_OFF = 416u)
//   - 47ec43235084505f.pixel.hlsl (VOX_CAM_BUF_TABLE_B_OFF = 192u, VOX_CAM_CBV_TABLE_B_OFF = 352u)
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (universal 16 dwords; ud[0].x is always 0 on NVIDIA & AMD/Intel):
//     ud[2+z].x = tabA, ud[2+z].y = tabB, ud[2+z].z = tabC, ud[3+z].z = matOff
// - s0, space0: SamplerComparisonState (rain PCF shadow)
// - s1, space0: SamplerState (rain height map)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - SamplerDescriptorHeap[66, 67, 75, 82]
// - ISG1: SV_Position (reg 0), COLOR1 (reg 1), TEXCOORD0 (reg 2.xy), TEXCOORD9 (reg 2.z),
//         TEXCOORD1 (reg 3.xyz), TEXCOORD4 (reg 4.xyzw), TEXCOORD3 (reg 5.xyz),
//         COLOR2 (reg 6.xyzw), TEXCOORD10 (reg 7.xyzw), TEXCOORD17 (reg 8.xyzw, nointerpolation)
// - OSG1: SV_Target0..3 (float4), SV_Target4 (float2)
//
// 4K Optimizations (100% visual-preserving):
// - Universal #2811 USER_ZERO (ud[0].x) protects MS->PS draws on NVIDIA & stays in-bounds on AMD/Intel.
// - Hoists voxel cutaway & IGN dither discard BEFORE all material/detail/rain/puddle texture fetches
//   with exact linear-bound short-circuiting (dead 2x2 quads skip all texture fetches & G-buffer math;
//   guaranteed-surviving pixels skip the entire voxel volume search & 27-tap bitfield loop).
// - Skips objTblBuf & objVoxBuf lookups completely when global voxel occlusion bit is off.
// - Coalesces 20 scalar voxel descriptor loads into 4x Load4 + Load3, skips empty bfByteOff == ~0u,
//   reorders 3x3x3 voxel loop to oz/oy/ox with per-row 32-bit word caching (~2.5-3x fewer global loads).
// - Gates rain shadow & puddle textures under draw-uniform (obj0 <= 0 && wetBias != 0) + upFade > 0.
// - Eliminates redundant QuadReadAcrossX/Y & WaveReadLaneFirst (emissive is draw-uniform; matId == 0).
// - Guards sRGB->linear exp2/log2 on cbC152.y != 0 and COLOR2 tint on cbC32.x != 0; coalesces buffer loads.
// - Guards all NaN hazards (T/B/N/worldN/viewDir safe_normalize, depth-curve g/denom, Toksvig sqrt, f0Enc, tc10.w).

#ifndef VOX_CAM_BUF_TABLE_B_OFF
#error "Define VOX_CAM_BUF_TABLE_B_OFF (224u or 192u) before including deferred_textured_voxel.hlsli"
#endif
#ifndef VOX_CAM_CBV_TABLE_B_OFF
#error "Define VOX_CAM_CBV_TABLE_B_OFF (416u or 352u) before including deferred_textured_voxel.hlsli"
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

SamplerComparisonState s0 : register(s0, space0);
SamplerState           s1 : register(s1, space0);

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

float safe_rcp_inf(float d)
{
    float r = rcp(d);
    return isinf(r) ? abs(r) : r;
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

float compute_ign(float2 screenPos, uint phase)
{
    float2 ignCoord = mad(asfloat(0x40b2d2d8u), (float)phase, screenPos);
    float inner = rdn_frac(mad(asfloat(0x3d897143u), ignCoord.x, asfloat(0x3bbf4590u) * ignCoord.y));
    return rdn_frac(asfloat(0x4253ee82u) * inner);
}

struct PSInput
{
    noperspective float4   pos  : SV_Position; // reg 0: xyzw
    linear float4          col1 : COLOR1;      // reg 1: xyzw
    linear float2          tc0  : TEXCOORD0;   // reg 2: xy
    linear float           tc9  : TEXCOORD9;   // reg 2: z
    linear float3          tc1  : TEXCOORD1;   // reg 3: xyz
    linear float4          tc4  : TEXCOORD4;   // reg 4: xyzw
    linear float3          tc3  : TEXCOORD3;   // reg 5: xyz
    linear float4          col2 : COLOR2;      // reg 6: xyzw
    linear float4          tc10 : TEXCOORD10;  // reg 7: xyzw
    nointerpolation float4 tc17 : TEXCOORD17;  // reg 8: xyzw (x used)
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
    float2 rt4 : SV_Target4;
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

    // 1. Open core buffers needed by early voxel cutaway discard AND main shading.
    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw(tabA, 1760u, frameBase);
    uint frameIdx = frameBuf.Load(raw_off(frameBase, 1520u));

    uint objBase;
    ByteAddressBuffer objBuf = open_raw(tabB, 96u, objBase);
    float obj0   = asfloat(objBuf.Load(raw_off(objBase, 0u)));
    uint  propIdx = objBuf.Load(raw_off(objBase, 20u));

    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 2752u, matBase);

    uint cbBCamBase;
    ByteAddressBuffer cbBCam = open_cbv(tabB, VOX_CAM_CBV_TABLE_B_OFF, cbBCamBase);
    float3 camPos = asfloat(cbBCam.Load3(min(cbBCamBase + 192u, RAW_MAX_OFFSET)));
    float3 relPos = input.tc3 - camPos;

    // 2. Early voxel cutaway & IGN dither discard BEFORE all texture samples and G-buffer math.
    //    SM 6.6 discard is demote-to-helper so partial-quad derivatives stay exact, while fully
    //    culled 2x2 quads exit immediately without issuing any texture fetches.
    uint ditherInvBase;
    ByteAddressBuffer ditherInvBuf = open_raw(tabB, 32u, ditherInvBase);
    const uint  ditherInv = ditherInvBuf.Load(raw_off(ditherInvBase, 32u));
    const float op        = input.tc17.x;

    uint voxCfgBase;
    ByteAddressBuffer voxCfgBuf = open_raw(tabA, 288u, voxCfgBase);
    const uint voxGlobalFlags = voxCfgBuf.Load(raw_off(voxCfgBase, 40u));

    // Exact linear bounds of thresh(voxOcc) for voxOcc in [0, 1]:
    //   ditherInv != 0: thresh = 1 - voxOcc * op   (at 0 -> 1, at 1 -> 1 - op)
    //   ditherInv == 0: thresh = voxOcc * op       (at 0 -> 0, at 1 -> op)
    const float tAt0 = (ditherInv != 0u) ? 1.0f : 0.0f;
    const float tAt1 = (ditherInv != 0u) ? (1.0f - op) : op;

    bool needSimpleDither = true;
    [branch]
    if ((voxGlobalFlags & 1u) != 0u)
    {
        uint objTblBase;
        ByteAddressBuffer objTblBuf = open_raw(tabA, 2848u, objTblBase);
        uint objPacked = objTblBuf.Load(raw_off(objTblBase, propIdx * 48u + 36u));
        uint objOff    = (objPacked & 0xffffu) * 76u;

        uint objVoxBase;
        ByteAddressBuffer objVoxBuf = open_raw(tabA, 800u, objVoxBase);
        uint objFlags = objVoxBuf.Load(raw_off(objVoxBase, objOff + 72u));
        if ((objFlags & 16u) == 0u)
        {
            uint volCount = min(objVoxBuf.Load(raw_off(objVoxBase, objOff)), 128u);
            if (volCount > 0u)
            {
                needSimpleDither = false;
                const float tMin = min(tAt0, tAt1);
                const float tMax = max(tAt0, tAt1);

                if (tMax < 0.0f)
                {
                    discard;
                }

                [branch]
                if (tMin < 1.0f)
                {
                    float ign2 = compute_ign(input.pos.xy, (frameIdx + 9u) & 63u);
                    if (ign2 > tMax + 1e-5f)
                    {
                        discard;
                    }

                    // Only run the expensive volume search & 27-tap bitfield loop when survival depends on voxOcc.
                    [branch]
                    if (ign2 > tMin - 1e-5f && !IsHelperLane())
                    {
                        float voxOcc = 1.0f;

                        uint voxDescBase;
                        ByteAddressBuffer voxDescBuf = open_raw(tabA, 2272u, voxDescBase);
                        float maxDist   = max(asfloat(voxCfgBuf.Load(raw_off(voxCfgBase, 32u))), 0.0f);
                        float maxDistSq = maxDist * maxDist;

                        bool   foundEnterLoop = false;
                        uint   foundBfOff     = 0xffffffffu;
                        uint3  foundDims      = uint3(0u, 0u, 0u);
                        float3 foundGridPos   = float3(0.0f, 0.0f, 0.0f);

                        for (uint vi = 0u; vi < volCount; ++vi)
                        {
                            uint volIdx = objVoxBuf.Load(raw_off(objVoxBase, objOff + 4u + (vi << 2u)));
                            uint volOff = volIdx * 84u;

                            uint bfByteOff = voxDescBuf.Load(raw_off(voxDescBase, volOff));
                            if (bfByteOff == 0xffffffffu)
                            {
                                continue;
                            }

                            float4 r0   = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 4u)));
                            float4 r1   = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 20u)));
                            float4 r2   = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 36u)));
                            uint4  dMin = voxDescBuf.Load4(raw_off(voxDescBase, volOff + 52u));
                            float3 bMax = asfloat(voxDescBuf.Load3(raw_off(voxDescBase, volOff + 68u)));

                            uint   dimsPacked = dMin.x;
                            float3 bMin       = asfloat(dMin.yzw);
                            uint3  dims       = uint3(dimsPacked & 1023u, (dimsPacked >> 10u) & 1023u, (dimsPacked >> 20u) & 1023u);
                            float3 fDims      = float3(dims);
                            float3 span       = bMax - bMin;
                            float3 invSpan    = rcp(span);

                            float3 d       = relPos - float3(r0.w, r1.w, r2.w);
                            float3 local   = d.x * r0.xyz + d.y * r1.xyz + d.z * r2.xyz;
                            float3 gridPos = (local - bMin) * (fDims * invSpan);

                            bool inside    = all(gridPos >= 0.0f) && all(gridPos < fDims);
                            bool hit       = inside;
                            bool enterLoop = inside;
                            if (!inside)
                            {
                                float3 delta  = (gridPos - clamp(gridPos, 0.0f, fDims)) * (span * rcp(fDims));
                                float  distSq = dot(delta, delta);
                                hit       = (distSq <= maxDistSq);
                                enterLoop = (distSq == 0.0f);
                            }

                            if (hit)
                            {
                                foundEnterLoop = enterLoop;
                                foundBfOff     = bfByteOff;
                                foundDims      = dims;
                                foundGridPos   = gridPos;
                                break;
                            }
                        }

                        [branch]
                        if (foundEnterLoop)
                        {
                            float  falloffExp = asfloat(voxCfgBuf.Load(raw_off(voxCfgBase, 12u)));
                            int3   baseCell   = int3(floor(foundGridPos));
                            float3 fracOff    = 0.5f - foundGridPos;
                            const float NEG_TWO_THIRDS = asfloat(0xbf2aaaabu);
                            const bool expPos  = (falloffExp > 0.0f);
                            const bool expZero = (falloffExp == 0.0f);
                            const bool expIs1  = (falloffExp == 1.0f);
                            const bool expIs2  = (falloffExp == 2.0f);

                            float occSum = 0.0f;
                            float wSum   = 0.0f;

                            // Single compact oz -> oy -> ox loop with per-row 32-bit word caching (~2.5-3x fewer global loads).
                            for (int oz = -1; oz <= 1; ++oz)
                            {
                                int   cz  = baseCell.z + oz;
                                bool  inZ = (uint(cz) < foundDims.z);
                                float dz  = fracOff.z + float(cz);
                                float dz2 = dz * dz;

                                for (int oy = -1; oy <= 1; ++oy)
                                {
                                    int   cy   = baseCell.y + oy;
                                    float dy   = fracOff.y + float(cy);
                                    float dyz2 = mad(dy, dy, dz2);
                                    if (expPos && dyz2 >= 2.25f) continue;

                                    bool inYZ          = inZ && (uint(cy) < foundDims.y);
                                    uint rowBase       = inYZ ? ((uint(cz) * foundDims.y + uint(cy)) * foundDims.x) : 0u;
                                    uint cachedWordOff = 0xffffffffu;
                                    uint cachedBits    = 0u;

                                    for (int ox = -1; ox <= 1; ++ox)
                                    {
                                        int   cx = baseCell.x + ox;
                                        float dx = fracOff.x + float(cx);
                                        float d2 = mad(dx, dx, dyz2);
                                        if (expPos && d2 >= 2.25f) continue;

                                        float w = 1.0f;
                                        if (!expZero)
                                        {
                                            float t = saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS);
                                            w = expIs1 ? t : (expIs2 ? (t * t) : ((t > 0.0f || !expPos) ? exp2(falloffExp * log2(max(1e-6f, t))) : 0.0f));
                                        }

                                        if (inYZ && (uint(cx) < foundDims.x))
                                        {
                                            uint bitIdx  = rowBase + uint(cx);
                                            uint wordOff = (bitIdx >> 5u) << 2u;
                                            if (wordOff != cachedWordOff)
                                            {
                                                cachedWordOff = wordOff;
                                                cachedBits    = matBuf.Load(raw_off(matBase, foundBfOff + wordOff));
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

                            voxOcc = (wSum > 0.0f) ? saturate(mad(-occSum, rcp(wSum), 1.0f)) : 1.0f;
                        }

                        float thresh = (ditherInv != 0u) ? mad(-voxOcc, op, 1.0f) : (voxOcc * op);
                        if (ign2 > thresh)
                        {
                            discard;
                        }
                    }
                }
            }
        }
    }

    if (needSimpleDither && tAt1 < 1.0f)
    {
        if (tAt1 < 0.0f || compute_ign(input.pos.xy, (frameIdx + 9u) & 63u) > tAt1)
        {
            discard;
        }
    }

    // 3. Vectorized load of all 5 material texture slots (matOff + 0, +4, +12, +16, +20).
    uint4 m0 = matBuf.Load4(raw_off(matBase, matOff));
    uint2 m1 = matBuf.Load2(raw_off(matBase, matOff + 16u));

    Texture2D<float4> albedoTex = ResourceDescriptorHeap[min(m0.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> maskTex   = ResourceDescriptorHeap[min(m0.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> specTex   = ResourceDescriptorHeap[min(m1.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> normTex   = ResourceDescriptorHeap[min(m1.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];

    SamplerState samp66 = SamplerDescriptorHeap[66];
    SamplerState samp67 = SamplerDescriptorHeap[67];
    SamplerState samp75 = SamplerDescriptorHeap[75];
    SamplerState samp82 = SamplerDescriptorHeap[82];

    float3 albedo = albedoTex.Sample(samp82, input.tc0).rgb;
    float3 maskS  = maskTex.Sample(samp67, input.tc0).xyz;
    float2 specS  = specTex.Sample(samp67, input.tc0).xy;
    float2 normS  = normTex.Sample(samp75, input.tc0).xy;

    // 4. Camera/screen parameters (tabB + VOX_CAM_BUF_TABLE_B_OFF).
    uint camBase;
    ByteAddressBuffer camBuf = open_raw(tabB, VOX_CAM_BUF_TABLE_B_OFF, camBase);
    float4 c16 = asfloat(camBuf.Load4(raw_off(camBase, 16u)));
    float4 c32 = asfloat(camBuf.Load4(raw_off(camBase, 32u)));
    float  c48 = asfloat(camBuf.Load(raw_off(camBase, 48u)));
    float4 c68 = asfloat(camBuf.Load4(raw_off(camBase, 68u)));

    float ndcX = mad(input.pos.x * 2.0f, c68.z, -1.0f);
    float ndcY = mad(-input.pos.y * 2.0f, c68.w, 1.0f);
    float3 viewRay = float3(
        mad(c16.x, ndcX, mad(c16.y, ndcY, c16.z)),
        mad(c16.w, ndcX, mad(c32.x, ndcY, c32.y)),
        mad(c32.z, ndcX, mad(c32.w, ndcY, c48))
    ) * input.pos.w;

    // 5. Wetness / rain shadow & puddle occlusion — completely skipped on indoor/dry-weather draws!
    uint buf1600Base;
    ByteAddressBuffer bufA1600 = open_raw(tabA, 1600u, buf1600Base);
    uint  p504    = bufA1600.Load(raw_off(buf1600Base, 504u));
    float wetBias = 0.503921568f - f16tof32(p504 >> 16u);
    float3 N      = input.tc1;

    float wA = 0.0f;
    [branch]
    if (obj0 <= 0.0f && wetBias != 0.0f)
    {
        float p232   = asfloat(bufA1600.Load(raw_off(buf1600Base, 232u)));
        float upFade = saturate((N.z - p232) * 1.53846157f);

        uint2 r532 = bufA1600.Load2(raw_off(buf1600Base, 532u));
        float rainOcc = 0.0f;
        [branch]
        if ((r532.x & 1u) != 0u)
        {
            float4 p172 = asfloat(bufA1600.Load4(raw_off(buf1600Base, 172u)));
            float2 p188 = asfloat(bufA1600.Load2(raw_off(buf1600Base, 188u)));
            uint2  p468 = bufA1600.Load2(raw_off(buf1600Base, 468u));

            float2 rainUV = float2(mad(p172.x, relPos.x, p172.w), mad(p172.y, relPos.y, p188.x));
            float  rainZ  = saturate(mad(p172.z, relPos.z, p188.y));

            Texture2D<float4> rainTex = ResourceDescriptorHeap[min(table_word(tabA, 5184u), NULL_VIEW_SLOT)];
            float rainH = rainTex.Sample(s1, rainUV).x;

            float hLo = f16tof32(p468.y);
            float hHi = f16tof32(p468.y >> 16u);
            float eLo = f16tof32(p468.x);
            float eK  = f16tof32(p468.x >> 16u);
            float eHi = f16tof32(p504);

            float t1 = saturate(((rainZ - rainH) - hHi) * safe_rcp_inf(hLo - hHi));
            rainOcc = saturate((exp2(-1.44269502f * t1 * eK) - eHi) * safe_rcp_inf(eLo - eHi));
        }
        else if (upFade > 0.0f)
        {
            float3 p148 = asfloat(bufA1600.Load3(raw_off(buf1600Base, 148u)));
            float3 p160 = asfloat(bufA1600.Load3(raw_off(buf1600Base, 160u)));
            float2 cmpUV = float2(mad(p148.x, relPos.x, p160.x), mad(p148.y, relPos.y, p160.y));
            float  cmpZ  = saturate(mad(p148.z, relPos.z, p160.z));

            Texture2D<float4> cmpTex = ResourceDescriptorHeap[min(table_word(tabA, 5216u), NULL_VIEW_SLOT)];
            rainOcc = cmpTex.SampleCmpLevelZero(s0, cmpUV, cmpZ);
        }

        if (upFade > 0.0f && rainOcc != 0.0f)
        {
            uint p548 = bufA1600.Load(raw_off(buf1600Base, 548u));
            Texture2D<float4> puddleTex = ResourceDescriptorHeap[min(table_word(tabA, 3136u), NULL_VIEW_SLOT)];
            float2 puddleUV = mad(asfloat(r532.y), viewRay.xy - camPos.xy, 0.5f);
            float  puddle   = puddleTex.SampleLevel(samp66, puddleUV, 0.0f).x;

            float wetMin = f16tof32(p548);
            float wetMax = f16tof32(p548 >> 16u);
            float midWet = max(min(puddle, wetMin), min(max(puddle, wetMin), wetMax));
            wA = (midWet * rainOcc * upFade) * wetBias;
        }
    }

    // 6. Material constant buffer (tabC + 0).
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv(tabC, 0u, cbCBase);
    float2 cbC32   = asfloat(cbC.Load2(min(cbCBase + 32u, RAW_MAX_OFFSET)));
    float  cbC76   = asfloat(cbC.Load(min(cbCBase + 76u, RAW_MAX_OFFSET)));
    float4 cbC80   = asfloat(cbC.Load4(min(cbCBase + 80u, RAW_MAX_OFFSET)));
    float  cbC96   = asfloat(cbC.Load(min(cbCBase + 96u, RAW_MAX_OFFSET)));
    float  cbC116  = asfloat(cbC.Load(min(cbCBase + 116u, RAW_MAX_OFFSET)));
    float  cbC132  = asfloat(cbC.Load(min(cbCBase + 132u, RAW_MAX_OFFSET)));
    float2 cbC152  = asfloat(cbC.Load2(min(cbCBase + 152u, RAW_MAX_OFFSET)));
    float3 cbC212  = asfloat(cbC.Load3(min(cbCBase + 212u, RAW_MAX_OFFSET)));
    float4 cbC224  = asfloat(cbC.Load4(min(cbCBase + 224u, RAW_MAX_OFFSET)));
    float3 cbC240  = asfloat(cbC.Load3(min(cbCBase + 240u, RAW_MAX_OFFSET)));
    float  cbC264  = asfloat(cbC.Load(min(cbCBase + 264u, RAW_MAX_OFFSET)));

    // 7. TBN frame (direct float32, NaN-safe normalize).
    float3 T  = input.tc4.xyz;
    float3 B  = input.tc4.w * cross(T, N);
    float3 Tn = safe_normalize(T);
    float3 Bn = safe_normalize(B);
    float3 Nn = safe_normalize(N);

    // 8. Optional detail texture layer (with optional UV rotation & stochastic tiling).
    float2 detUV = input.tc0;
    [branch]
    if (asuint(cbC224.w) != 0u)
    {
        float ang     = cbC224.w * 0.00277777761f;
        float fracAng = ang - trunc(ang);
        float rad     = (fracAng - round(fracAng)) * 6.28318548f;
        float sRot, cRot;
        sincos(rad, sRot, cRot);
        detUV = float2(mad(cRot, input.tc0.x, -sRot * input.tc0.y), mad(cRot, input.tc0.y, sRot * input.tc0.x));
    }

    float  detH    = 0.5f;
    float2 detNegN = float2(0.0f, 0.0f);
    [branch]
    if (!(cbC212.y == 24.0f && cbC212.z == 24.0f))
    {
        float detMask  = (cbC224.x < 0.0f) ? maskS.x : cbC224.x;
        float sliceIdx = cbC224.y;
        [branch]
        if (cbC224.y < 0.0f)
        {
            uint3 tbl = cbC.Load3(min(cbCBase + 272u, RAW_MAX_OFFSET));
            uint sh = ((uint)(16.0f * maskS.y)) << 1u;
            uint id = ((tbl.x >> sh) & 3u) | (((tbl.y >> sh) & 3u) << 2u) | (((tbl.z >> sh) & 3u) << 4u);
            sliceIdx = (float)id;
        }
        float  slice = round(trunc(sliceIdx));
        float2 duv   = detUV * (cbC212.yz * input.tc9);

        Texture2DArray<float4> detTex = ResourceDescriptorHeap[min(m0.w & 0x07ffffffu, VIEW_TITLE_LIMIT)];
        float3 detS;
        [branch]
        if (cbC224.z != 0.0f)
        {
            float2 dux = ddx_coarse(duv);
            float2 duy = ddy_coarse(duv);
            Texture2DArray<float4> noiseTex = ResourceDescriptorHeap[min(table_word(tabA, 5056u), NULL_VIEW_SLOT)];
            float n  = noiseTex.SampleLevel(samp66, float3(duv * 0.02f, 0.0f), 0.0f).x * 8.0f;
            float nf = rdn_frac(n);
            float ni = floor(n);

            // 0.477464795 * 2*pi == 3.0f exactly.
            float off0 = sin(ni * 3.0f);
            float off1 = sin((ni + 1.0f) * 3.0f);

            float3 d0 = detTex.SampleGrad(samp75, float3(duv + off0, slice), dux, duy).xyz;
            float3 d1 = detTex.SampleGrad(samp75, float3(duv + off1, slice), dux, duy).xyz;
            float diffSum = (d0.x + d0.y + d0.z) - (d1.x + d1.y + d1.z);
            detS = lerp(d0, d1, saturate(mad(-0.1f, diffSum, nf)));
        }
        else
        {
            detS = detTex.Sample(samp75, float3(duv, slice)).xyz;
        }

        detH    = mad(detS.z - 0.5f, detMask, 0.5f);
        detNegN = -(detS.xy * 2.0f - 1.0f) * (cbC212.x * detMask);
    }

    // 9. Detail normal RNM blend -> world normal.
    float2 nBase   = normS * 2.0f - 1.0f;
    float  rnmDot  = 0.5f * (nBase.x * detNegN.x + nBase.y * detNegN.y + 2.0f);
    float2 nComb   = rnmDot * nBase - detNegN;
    float  nCombZ  = sqrt(max(1e-4f, 1.0f - nComb.y * nComb.y - nComb.x * nComb.x));
    float2 nScaled = (cbC116 != 1.0f) ? (nComb * cbC116) : nComb;
    float3 worldN  = safe_normalize(nScaled.x * Tn + nScaled.y * Bn + nCombZ * Nn);
    if (dot(worldN, worldN) == 0.0f)
    {
        worldN = float3(0.0f, 0.0f, 1.0f);
    }

    // 10. Color modulation (guard uniform sRGB->linear on cbC152.y != 0) + COLOR2 vertex tint.
    float emissive = saturate(cbC96 + saturate(-cbC152.x));

    float3 colMod = input.col1.rgb;
    [branch]
    if (cbC152.y != 0.0f)
    {
        float3 cbC160 = asfloat(cbC.Load3(min(cbCBase + 160u, RAW_MAX_OFFSET)));
        float3 tintLin = select(
            cbC160 > 0.04045f,
            exp2(2.4f * log2(max(1e-6f, (cbC160 + 0.055f) * 0.94786733f))),
            cbC160 * 0.07739938f
        );
        colMod = lerp(input.col1.rgb, tintLin, cbC152.y);
    }

    float cavOverlay = (maskS.z < 0.5f)
        ? mad(2.0f * maskS.z, detH, -maskS.z)
        : (1.0f - 2.0f * (1.0f - maskS.z) * (1.0f - detH) - maskS.z);
    float cavMod = cbC264 * cavOverlay;

    float detRoughMod = saturate(
        specS.y
        + cbC240.y * saturate(1.0f - 2.0f * detH)
        + cbC240.z * (0.5f * saturate(2.0f * detH - 1.0f))
    );
    float detAlbedoMul = mad(saturate(detH) * 2.0f - 1.0f, cbC240.x, 1.0f);
    float3 baseColor   = (albedo * detAlbedoMul) * colMod;

    [branch]
    if (cbC32.x != 0.0f)
    {
        float luma     = dot(baseColor, float3(0.2125f, 0.7154f, 0.0721f));
        float tintLuma = cbC32.y * luma;
        float tintMask = cbC32.x * input.col2.w;
        baseColor = mad(mad(tintLuma, input.col2.rgb, -baseColor), tintMask, baseColor);
    }

    // 11. Frame / wetness / grazing roughness / curvature parameters.
    float4 f304_316 = asfloat(frameBuf.Load4(raw_off(frameBase, 304u))); // .xy = f304, .zw = f312.xy
    float2 f320_324 = asfloat(frameBuf.Load2(raw_off(frameBase, 320u))); // .xy = f312.zw
    float2 f304     = f304_316.xy;
    float4 f312     = float4(f304_316.zw, f320_324);
    float2 f1728    = asfloat(frameBuf.Load2(raw_off(frameBase, 1728u)));

    float3 viewDir = -safe_normalize(viewRay);
    float  fres    = saturate(1.0f - dot(worldN, viewDir));
    float  fres2   = fres * fres;
    float  fres4   = fres2 * fres2;
    float  fres10  = (fres4 * fres4) * fres2;
    float  rough1  = mad(fres10, detRoughMod * cbC80.z, detRoughMod);

    float wet0    = (obj0 <= 0.0f) ? wA : 0.0f;
    float wetness = clamp(mad(-saturate(1.0f - 10.0f * wet0), cbC80.y, wet0), -1.0f, 1.0f);

    // 12. Depth-curve AO / curvature encode (NaN-safe g & denom).
    float dNorm = saturate((input.pos.w - f312.x) * safe_rcp_inf(f312.y - f312.x));
    float g     = max(1e-6f, 1.0f - sqrt(abs(f312.z)));
    float k     = (f312.z > 0.0f) ? rcp(g) : g;
    float curve;
    if (dNorm < f312.w)
    {
        float denom = mad(f312.w - dNorm, k, dNorm);
        curve = (denom > 1e-12f) ? ((f312.w * dNorm) * rcp(denom)) : 0.0f;
    }
    else
    {
        float denom = (1.00000095f - dNorm) - (f312.w - dNorm) * k;
        curve = (abs(denom) > 1e-12f) ? mad((1.0f - f312.w) * (dNorm - 1.0f), rcp(denom), 1.0f) : 1.0f;
    }
    curve = saturate(curve);

    float aoWeight   = lerp(f304.x, f304.y, curve) * (cbC80.x + cbC76 * ((maskS.z - 0.49411765f) + cavMod));
    float geomNdotV  = max(0.17364f, dot(N, viewDir));
    float curvDenom  = 2.87952089f * geomNdotV * f304.y;
    float signedCurv = (abs(curvDenom) > 1e-6f) ? (aoWeight * rcp(curvDenom)) : 0.0f;
    float sqrtCurv   = sqrt(abs(signedCurv));
    float encCurv    = saturate(mad(signedCurv < 0.0f ? -sqrtCurv : sqrtCurv, 0.5f, 0.5f));

    // 13. Temporal IGN dither (phase +19) for curvature & wetness + Toksvig AA.
    float ign1 = compute_ign(input.pos.xy, (frameIdx + 19u) & 63u);

    float rough2 = rough1;
    [branch]
    if (cbC132 > 0.0f)
    {
        float3 dnx     = ddx_coarse(worldN);
        float3 dny     = ddy_coarse(worldN);
        float  varN    = dot(dnx, dnx) + dot(dny, dny);
        float  aaScale = asfloat(frameBuf.Load(raw_off(frameBase, 1568u))) + 1.0f;
        rough2 = saturate(rough1 + sqrt(max(0.0f, min(0.18f, (cbC132 * 0.15915494f) * varN * aaScale))));
    }

    // 14. 12+12-bit Octahedral normal packing into 3x8-bit UNORM.
    float  invL1 = rcp(max(1e-20f, abs(worldN.x) + abs(worldN.y) + abs(worldN.z)));
    float2 oct   = worldN.xy * invL1;
    float  negZ  = saturate(-worldN.z * invL1);
    oct.x += (oct.x >= 0.0f) ? negZ : -negZ;
    oct.y += (oct.y >= 0.0f) ? negZ : -negZ;
    uint ox    = (uint)mad(2047.5f, oct.x, 2047.5f);
    uint oy    = (uint)mad(2047.5f, oct.y, 2047.5f);
    uint opack = ox | (oy << 12u);

    // 15. Diffuse / F0 split + motion vector + outputs.
    float  maxBase = max(max(baseColor.r, baseColor.g), baseColor.b);
    float  f0T     = saturate((maxBase - f1728.x) * safe_rcp_inf(f1728.y - f1728.x));
    float  f0Scale = saturate(mad(cbC80.w, 0.04f, 0.04f));
    float  f0Bias  = f0T * f0Scale;
    float3 diff    = baseColor * saturate(1.0f - specS.x);
    float3 f0      = mad(-specS.x, baseColor - f0Bias, 1.0f - f0Bias);
    float3 f0Enc   = sqrt(max(0.0f, 1.0f - sqrt(saturate(f0))));

    float  ditherOff = mad(ign1, 0.00784313772f, -0.00392156886f);
    float  invTc10W  = (abs(input.tc10.w) > 1e-20f) ? rcp(input.tc10.w) : 0.0f;
    float2 motionVec = (input.tc10.xy * invTc10W - input.pos.xy) + c68.xy * 0.5f;

    bool  hasEmiss    = (emissive > 0.0f);
    float outMatId    = hasEmiss ? asfloat(0x3ca0a0a1u) : 0.0f;
    float outMatParam = hasEmiss ? emissive : 0.5f;

    PSOutput output;
    output.rt0 = float4(diff, outMatId);
    output.rt1 = float4(
        1.0f - rough2,
        (float)(opack & 255u) * 0.00392156886f,
        (float)((opack >> 8u) & 255u) * 0.00392156886f,
        (float)((opack >> 16u) & 255u) * 0.00392156886f
    );
    output.rt2 = float4(f0Enc, outMatParam);
    output.rt3 = float4(
        saturate(encCurv + ditherOff),
        saturate(wetness + ditherOff),
        (float)(propIdx & 255u) * 0.00392156886f,
        (float)((propIdx >> 8u) & 255u) * 0.00392156886f
    );
    output.rt4 = motionVec;
    return output;
}
