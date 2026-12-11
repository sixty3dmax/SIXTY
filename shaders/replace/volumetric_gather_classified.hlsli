// =============================================================================
// Volumetric Scattering & Transmittance Classified Gather (SM 6.6)
// =============================================================================
// Shared implementation for:
//   - 87df99711607dd60: CS_Gather_Classified_19_255b235d (class 19, fog volumes, 1D 32x1x1 Wave32)
//   - 776d835da5ffa646: CS_Gather_Classified_18_255b235d (class 18, no fog volumes, 2D 8x4x1)
//   - 8bbcbda6008eaa37: CS_Gather_Classified_2_255b235d  (class 2,  no fog volumes, 2D 8x4x1)
//
// Macros defined by each wrapper before including this header:
//   GATHER_CLASS_ID            : 2u, 18u, or 19u
//   GATHER_ENABLE_FOG_VOLUMES  : 0 or 1
//   GATHER_THREADGROUP_1D      : 0 (8,4,1) or 1 (32,1,1 + WaveSize(32))
//
// Optimization principles (tuned for RTX 5070 Ti Blackwell Wave32):
//   1. Open ALL descriptor-table handles & raw-buffer view shifts ONCE before
//      the raymarch loop (eliminates all t252/t253 indirections inside loops).
//   2. Precompute view-dependent phase functions (Rayleigh, Mie, dual-lobe
//      cloud Draine/HG, fog HG, glory/rainbow LUT coords, shadow substep slope)
//      ONCE outside the raymarch loop.
//   3. Keep branch-specific uniform CBV loads (cloud layers, cascade matrices,
//      fog height, distant sky, adaptive skip) scoped inside their guard
//      branches so live-in VGPR count across the raymarch loop stays minimal
//      (uniform loads hit Blackwell's URF / L1 constant cache cheaply, while
//      avoiding register spills and preserving SM occupancy).
//   4. Vectorize Gather_19's 30 scalar cbCluster fog-volume rawBufferLoads into
//      7 Load4 + 2 Load transactions (3.3x fewer memory ops per fog volume).
//   5. Collapse 4x duplicated cloud-layer evaluators (main & shadow) into loops
//      and 3x duplicated cascade-selection trees into a single helper.
//   6. Eliminate 64-bit integer emulation for @code LUT indexing.
// =============================================================================

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) {
    uint4 ud[2];
};

ByteAddressBuffer tables : register(t252, space1);
ByteAddressBuffer shifts : register(t253, space1);

SamplerState           s0 : register(s0);
SamplerState           s1 : register(s1);
SamplerState           s2 : register(s2);
SamplerState           s3 : register(s3);
SamplerState           s4 : register(s4);
SamplerState           s5 : register(s5);
SamplerState           s6 : register(s6);
SamplerComparisonState s7 : register(s7);

// -----------------------------------------------------------------------------
// Portable resource-table & raw-buffer view helpers (mirrors larp-shader)
// -----------------------------------------------------------------------------
static uint table_word(uint tableBase, uint byteOff) {
    return tables.Load(tableBase + byteOff);
}

static uint open_cbv_word(uint word, out ByteAddressBuffer buf) {
    int  sw   = asint(word);
    uint slot = (sw < 0) ? HEAP_VIEW_SLOT : word;
    buf = ResourceDescriptorHeap[slot];
    return (sw < 0) ? (word << 4) : 0u;
}

static uint open_raw_word(uint word, out ByteAddressBuffer buf) {
    int  sw   = asint(word);
    uint slot = (sw < 0) ? HEAP_VIEW_SLOT : word;
    buf = ResourceDescriptorHeap[slot];
    uint shiftIdx = min(word, 2097151u);
    return (sw < 0) ? (word << 4) : shifts.Load(shiftIdx << 2);
}

static uint open_cbv(uint tableBase, uint byteOff, out ByteAddressBuffer buf) {
    return open_cbv_word(table_word(tableBase, byteOff), buf);
}

static uint open_raw(uint tableBase, uint byteOff, out ByteAddressBuffer buf) {
    return open_raw_word(table_word(tableBase, byteOff), buf);
}

static float  load_f1(ByteAddressBuffer buf, uint base, uint off) { return asfloat(buf.Load(base + off)); }
static float2 load_f2(ByteAddressBuffer buf, uint base, uint off) { return asfloat(buf.Load2(base + off)); }
static float3 load_f3(ByteAddressBuffer buf, uint base, uint off) { return asfloat(buf.Load3(base + off)); }
static float4 load_f4(ByteAddressBuffer buf, uint base, uint off) { return asfloat(buf.Load4(base + off)); }
static uint   load_u1(ByteAddressBuffer buf, uint base, uint off) { return buf.Load(base + off); }
static uint2  load_u2(ByteAddressBuffer buf, uint base, uint off) { return buf.Load2(base + off); }
static uint4  load_u4(ByteAddressBuffer buf, uint base, uint off) { return buf.Load4(base + off); }

// -----------------------------------------------------------------------------
// Selective FP16 typedefs: zero-warning native float16_t when built with
// -enable-16bit-types -DLARP_NATIVE_FP16=1, portable min16float otherwise.
// -----------------------------------------------------------------------------
#ifdef LARP_NATIVE_FP16
typedef float16_t  f16;
typedef float16_t2 f16_2;
typedef float16_t3 f16_3;
typedef float16_t4 f16_4;
#else
typedef min16float  f16;
typedef min16float2 f16_2;
typedef min16float3 f16_3;
typedef min16float4 f16_4;
#endif

// -----------------------------------------------------------------------------
// Lean math helpers (NaN guards kept ONLY where 0/0 or 0*Inf can actually occur)
// -----------------------------------------------------------------------------
static float safe_rcp_mul(float num, float denom) {
    return (denom != 0.0f) ? (num * rcp(denom)) : 0.0f;
}

static float safe_pow_sat(float base, float exponent) {
    return (base > 0.0f) ? saturate(exp2(exponent * log2(base)))
                         : ((exponent == 0.0f) ? 1.0f : 0.0f);
}

// Fast x^(-3/2) = rsqrt(x) * rcp(x) (2 SFU ops vs log2+mul+exp2+rcp; clamped safe)
static float fast_pow15_rcp(float x) {
    float cx = max(1e-6f, x);
    return rsqrt(cx) * rcp(cx);
}

static float med3f(float a, float b, float c) {
    return max(min(a, b), min(max(a, b), c));
}

static float max3f(float3 v) {
    return max(max(v.x, v.y), v.z);
}

// -----------------------------------------------------------------------------
// Constant LUTs (replaces @code 64-bit indexed table)
// -----------------------------------------------------------------------------
static const int TEMPORAL_JITTER[4] = { 0, 2, 1, 3 };

// Exact float elements corresponding to @code[4..30] (9 float3 entries = 27 floats)
static const float NOISE_OFFSETS[27] = {
    0.0f, 0.0f, 0.0f,
    0.5f, 0.0f, 0.0f,
    0.0f, 0.5f, 0.0f,
    0.0f, 0.0f, 0.5f,
    0.5f, 0.5f, 0.0f,
    0.5f, 0.0f, 0.5f,
    0.0f, 0.5f, 0.5f,
    0.5f, 0.5f, 0.5f,
    0.0f, 0.0f, 0.0f
};

// -----------------------------------------------------------------------------
// Cloud layer evaluator (4 layers, 112-byte stride at cbAtmo + 2976)
// Zero local array alloca (no covArr[4] spill) + selective FP16 density math.
// -----------------------------------------------------------------------------
static float eval_cloud_layers_main(
    ByteAddressBuffer cbAtmo,
    uint   cbAtmoOff,
    float4 covScl,
    float  hNorm,
    f16_3  nA,
    f16_3  nB
) {
    f16_4 erosion = (f16_4)load_f4(cbAtmo, cbAtmoOff, 2384u);
    f16   best    = (f16)0.0;

    [loop]
    for (uint i = 0u; i < 4u; ++i) {
        f16 cov = (f16)((i == 0u) ? covScl.x : ((i == 1u) ? covScl.y : ((i == 2u) ? covScl.z : covScl.w)));
        if (cov > (f16)0.0) {
            uint   o     = 2976u + i * 112u;
            f16_4  p0    = (f16_4)load_f4(cbAtmo, cbAtmoOff, o + 0u);
            f16_4  p1    = (f16_4)load_f4(cbAtmo, cbAtmoOff, o + 16u);
            float4 p2    = load_f4(cbAtmo, cbAtmoOff, o + 32u);
            f16_4  p3    = (f16_4)load_f4(cbAtmo, cbAtmoOff, o + 48u);
            f16_4  p4    = (f16_4)load_f4(cbAtmo, cbAtmoOff, o + 64u);

            f16   ht    = (f16)saturate(hNorm * p2.w + p2.z);
            f16_4 lp    = lerp(p0, p1, ht);
            f16_3 wN    = p3.xyz * nA + p4.xyz * nB;
            f16   bVal  = lerp(p3.w, p4.w, cov) + dot(wN, lp.xyz);
            f16   dens  = max((f16)0.0, bVal * (lp.w * saturate((f16)p2.x * cov)));
            f16   erT   = saturate(abs(cov - dens) * erosion.y + erosion.x);
            best = max(best, max((f16)0.0, dens * lerp(erosion.z, erosion.w, erT)));
        }
    }
    return (float)saturate(best);
}

static float eval_cloud_layers_shadow(
    ByteAddressBuffer cbAtmo,
    uint   cbAtmoOff,
    float4 covScl,
    float  hNorm,
    f16_2  nA,
    f16_2  nB
) {
    f16_4 erosion = (f16_4)load_f4(cbAtmo, cbAtmoOff, 2384u);
    f16   best    = (f16)0.0;

    [loop]
    for (uint i = 0u; i < 4u; ++i) {
        f16 cov = (f16)((i == 0u) ? covScl.x : ((i == 1u) ? covScl.y : ((i == 2u) ? covScl.z : covScl.w)));
        if (cov > (f16)0.0) {
            uint   o      = 2976u + i * 112u;
            f16_4  p0     = (f16_4)load_f4(cbAtmo, cbAtmoOff, o + 0u);
            f16_4  p1     = (f16_4)load_f4(cbAtmo, cbAtmoOff, o + 16u);
            float4 p2     = load_f4(cbAtmo, cbAtmoOff, o + 32u);
            f16_4  p3     = (f16_4)load_f4(cbAtmo, cbAtmoOff, o + 48u);
            f16_4  p4     = (f16_4)load_f4(cbAtmo, cbAtmoOff, o + 64u);
            f16    shMult = (f16)load_f1(cbAtmo, cbAtmoOff, o + 96u);

            f16   ht     = (f16)saturate(hNorm * p2.w + p2.z);
            f16_2 lXY    = lerp(p0.xy, p1.xy, ht);
            f16   lW     = lerp(p0.w,  p1.w,  ht);
            f16_2 wN     = p3.xy * nA + p4.xy * nB;
            f16   bVal   = lerp(p3.w, p4.w, cov) + dot(wN, lXY);
            f16   rawD   = max((f16)0.0, bVal * (lW * saturate((f16)p2.x * cov)));
            f16   scaled = rawD * shMult;
            f16   erT    = saturate(abs(cov - scaled) * erosion.y + erosion.x);
            best = max(best, max((f16)0.0, scaled * lerp(erosion.z, erosion.w, erT)));
        }
    }
    return (float)saturate(best);
}

// -----------------------------------------------------------------------------
// Cascaded shadow frustum selection helper (collapses 3x duplicated trees)
// -----------------------------------------------------------------------------
struct CascadeSel {
    uint   cascade;
    float3 uvz;
    float  metric;
};

static CascadeSel select_cascade(
    float3 lightPos,
    float3 sc0, float3 sc1, float3 sc2, float3 sc3,
    float3 bi0, float3 bi1, float3 bi2, float3 bi3,
    bool   checkZ,
    bool   allowC0,
    float  margin
) {
    float3 p0 = lightPos * sc0 + bi0;
    float  m0 = max(abs(p0.x), abs(p0.y));
    if (checkZ) m0 = max(m0, 5.00000048f * max(0.0f, abs(p0.z - 0.5f) - 0.400000006f));

    uint mask = (m0 < margin && allowC0) ? 9u : 8u;

    float3 p1 = lightPos * sc1 + bi1;
    float  m1 = max(abs(p1.x), abs(p1.y));
    if (checkZ) m1 = max(m1, 5.00000048f * max(0.0f, abs(p1.z - 0.5f) - 0.400000006f));
    if (m1 < margin) mask |= 2u;

    float3 p2 = lightPos * sc2 + bi2;
    float  m2 = max(abs(p2.x), abs(p2.y));
    if (checkZ) m2 = max(m2, 5.00000048f * max(0.0f, abs(p2.z - 0.5f) - 0.400000006f));
    if (m2 < margin) mask |= 4u;

    float3 p3 = lightPos * sc3 + bi3;
    float  m3 = max(abs(p3.x), abs(p3.y));
    if (checkZ) m3 = max(m3, 5.00000048f * max(0.0f, abs(p3.z - 0.5f) - 0.400000006f));

    uint c = firstbitlow(mask);
    float3 p = (c == 3u) ? p3 : ((c == 2u) ? p2 : ((c == 1u) ? p1 : p0));
    float  m = (c == 3u) ? m3 : ((c == 2u) ? m2 : ((c == 1u) ? m1 : m0));

    CascadeSel r;
    r.cascade = c;
    r.uvz     = float3(p.x + 0.5f, (p.y + (float)c + 0.5f) * 0.25f, p.z);
    r.metric  = m;
    return r;
}

static float3 shadow_trans_tint(
    Texture2D<float4> transDepthTex,
    Texture2D<float4> transColorTex,
    float2 uv,
    float  z
) {
    float td = transDepthTex.SampleLevel(s6, uv, 0.0f).x;
    if (td < z) {
        return transColorTex.SampleLevel(s0, uv, 0.0f).xyz;
    }
    return float3(1.0f, 1.0f, 1.0f);
}

// -----------------------------------------------------------------------------
// Ray-sphere intersection helper: solves |oc + t*dir|^2 = R^2
// -----------------------------------------------------------------------------
static float2 intersect_sphere(float3 oc, float3 dir, float dirDotDir, float radius, float scale, float missVal) {
    float b    = 2.0f * dot(oc, dir);
    float c    = dot(oc, oc) - radius * radius;
    float disc = b * b - 4.0f * dirDotDir * c;
    if (disc >= 0.0f && dirDotDir != 0.0f) {
        float s  = sqrt(disc);
        float r2 = rcp(dirDotDir + dirDotDir) * scale;
        return float2((-b - s) * r2, (s - b) * r2);
    }
    return float2(missVal, missVal);
}

// =============================================================================
// Entry Point
// =============================================================================
#if GATHER_THREADGROUP_1D
[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
#else
[numthreads(8, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
#endif
{
    uint t0Base    = (ud[1].x >> 5) << 2;
    uint t1Base    = (ud[1].y >> 5) << 2;
    uint tileGroup = gid.x + ud[1].w;

#if GATHER_THREADGROUP_1D
    uint localX = gidx & 7u;
    uint localY = (gidx >> 3) & 3u;
#else
    uint localX = gtid.x;
    uint localY = gtid.y;
#endif

    // Open core constant/raw buffers ONCE (zero t252/t253 lookups inside loops!)
    ByteAddressBuffer cbAtmo, cbPlanet, cbCluster, cbCam;
    ByteAddressBuffer camBuf, envBuf, giBuf, expBuf;
    uint cbAtmoOff    = open_cbv(t0Base, 404u, cbAtmo);
    uint cbPlanetOff  = open_cbv(t0Base, 396u, cbPlanet);
    uint cbClusterOff = open_cbv(t0Base, 400u, cbCluster);
    uint cbCamOff     = open_cbv(t1Base, 80u,  cbCam);

    uint2 t1_4_8      = tables.Load2(t1Base + 4u);
    uint  camBufOff   = open_raw_word(t1_4_8.y, camBuf);
    uint  envBufOff   = open_raw(t0Base, 36u,  envBuf);
    uint  giBufOff    = open_raw(t0Base, 32u,  giBuf);
    uint  expBufOff   = open_raw(t0Base, 24u,  expBuf);

    // Tile decode
    float2 invFullRes   = load_f2(cbAtmo, cbAtmoOff, 432u);
    float4 atmo2400     = load_f4(cbAtmo, cbAtmoOff, 2400u);
    uint   flags        = asuint(atmo2400.w);
    uint2  tileGridDims = load_u2(cbAtmo, cbAtmoOff, 2416u);

    uint tileIdx = tileGridDims.x * tileGridDims.y * GATHER_CLASS_ID + tileGroup;
    Buffer<float4> tileListBuf = ResourceDescriptorHeap[t1_4_8.x];
    uint packedTile = asuint(tileListBuf.Load(min(tileIdx, 134217727u)).x);

    uint halfX = ((packedTile & 255u) << 3) + localX;
    uint halfY = (((packedTile >> 8) & 255u) << 2) + localY;

    // Load depth tile & 3x3 froxel representative check
    Texture2D<float4> depthTileTex = ResourceDescriptorHeap[table_word(t1Base, 20u)];
    float2 depthTile  = depthTileTex.Load(int3(halfX, halfY, 0)).xy;
    float  pixelDepth = depthTile.y;

    uint froxelX = halfX / 3u;
    uint froxelY = halfY / 3u;
    uint base3X  = froxelX * 3u;
    uint base3Y  = froxelY * 3u;

    float maxDepth3x3 = 0.0f;
    [unroll]
    for (uint dy = 0u; dy < 3u; ++dy) {
        [unroll]
        for (uint dx = 0u; dx < 3u; ++dx) {
            maxDepth3x3 = max(maxDepth3x3, depthTileTex.Load(int3(base3X + dx, base3Y + dy, 0)).y);
        }
    }
    bool isFroxelRep = (pixelDepth == maxDepth3x3);

    // Subpixel -> full-res pixel coordinate & UV
    uint subIdx = (uint)depthTile.x;
    uint fullX  = (halfX << 1) | ((subIdx == 1u || subIdx == 2u) ? 1u : 0u);
    uint fullY  = (halfY << 1) | ((subIdx == 2u || subIdx == 3u) ? 1u : 0u);

    float2 uv  = (float2((float)fullX, (float)fullY) + 0.5f) * invFullRes;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, uv.y * -2.0f + 1.0f);

    // Frustum ray reconstruction
    float4 camBasis0      = load_f4(camBuf, camBufOff, 16u);
    float4 camBasis1      = load_f4(camBuf, camBufOff, 32u);
    float  camBasis2      = load_f1(camBuf, camBufOff, 48u);
#if GATHER_ENABLE_FOG_VOLUMES
    float  camNearPlane   = load_f1(camBuf, camBufOff, 52u);
#endif
    float  camFarThresh   = load_f1(camBuf, camBufOff, 56u);
    float2 waterMaskScale = load_f2(camBuf, camBufOff, 68u);

    float3 rayDir;
    rayDir.x = camBasis0.x * ndc.x + (camBasis0.y * ndc.y + camBasis0.z);
    rayDir.y = camBasis0.w * ndc.x + (camBasis1.x * ndc.y + camBasis1.y);
    rayDir.z = camBasis1.z * ndc.x + (camBasis1.w * ndc.y + camBasis2);

    // Water surface start distance check
    uint2 waterMaskDim = load_u2(envBuf, envBufOff, 900u);
    uint  wmX    = min(waterMaskDim.x - 1u, (uint)(uv.x * waterMaskScale.x));
    uint  wmRawY = (uint)(uv.y * waterMaskScale.y);
    uint  wmY    = min(waterMaskDim.y - 1u, wmRawY >> 4);
    uint  wmBit  = 1u << (wmRawY & 15u);

    Texture2D<uint4> waterMaskTex = ResourceDescriptorHeap[table_word(t0Base, 284u)];
    float startDist = 0.0f;
    if ((waterMaskTex.Load(int3(wmX, wmY, 0)).x & wmBit) != 0u) {
        Texture2D<float4> waterDepthTex = ResourceDescriptorHeap[table_word(t1Base, 16u)];
        float4 g = waterDepthTex.GatherRed(s0, uv);
        float minD = min(min(g.x, g.y), min(g.z, g.w));
        if (minD > 0.0f) {
            float2 zParam = load_f2(camBuf, camBufOff, 8u);
            startDist = max(0.0f, safe_rcp_mul(zParam.x, zParam.y + 1.0f - minD));
        }
    }

    // Ray-sphere bounds (cloud outer sphere + planet ground sphere)
    float3 camPos       = load_f3(cbCam, cbCamOff, 192u);
    float3 negCamPos    = -camPos;

    float4 gi592        = load_f4(giBuf, giBufOff, 592u);   // xy: froxel log scale/bias, zw: planetOffXY
    float3 atmo992      = load_f3(cbAtmo, cbAtmoOff, 992u);  // x: cloudMinH, y: cloudOuterH, z: invCloudThick
    float3 atmo2324     = load_f3(cbAtmo, cbAtmoOff, 2324u); // x: initStepBudget, y: planetRadius, z: closeDepthHalf
    float  planetRadius = atmo2324.y;
    float  outerRadius  = atmo992.y + planetRadius;
    float  rayDotRay    = dot(rayDir, rayDir);

    float3 ocCloud   = float3(-camPos.x - gi592.z, -camPos.y - gi592.w, planetRadius - camPos.z);
    float2 cloudHit  = intersect_sphere(ocCloud, rayDir, rayDotRay, outerRadius, 1.0f, -1.0f);

    float4 planet32  = load_f4(cbPlanet, cbPlanetOff, 32u); // x: R_km, yzw: center_km
    float  planetRkm = planet32.x;
    float3 ocPlanet  = float3(
        -0.00100000005f * camPos.x - planet32.y,
        -0.00100000005f * camPos.y - planet32.z,
        (-0.00100000005f * camPos.z - planet32.w) + planetRkm
    );
    float2 planetHit = intersect_sphere(ocPlanet, rayDir, rayDotRay, planetRkm, 1000.0f, -1000.0f);

    float rayMax = 0.0f;
    if (planetHit.x > 0.0f && planetHit.y > 0.0f && pixelDepth > camFarThresh) {
        rayMax = min(min(pixelDepth, planetHit.x), planetHit.y);
    } else if (cloudHit.x > 0.0f || cloudHit.y > 0.0f) {
        rayMax = min(pixelDepth, max(cloudHit.x, cloudHit.y));
    }

    float3 atmo2052 = load_f3(cbAtmo, cbAtmoOff, 2052u); // x: detailCutoff, y: maxMarchDist, z: aerialZScale
    float  marchEnd = min(atmo2052.y, rayMax);

    // Blue noise + temporal jitter
    float2 lowResScale = load_f2(cbCluster, cbClusterOff, 8u);
    int    jitterIdx   = (int)load_f1(cbAtmo, cbAtmoOff, 1200u);
    Texture2DArray<float4> blueNoiseTex = ResourceDescriptorHeap[table_word(t0Base, 300u)];
    float blueNoise = blueNoiseTex.Load(int4(fullX & 63u, fullY & 63u, 0, 0)).x;
    float jitterVal = (float)TEMPORAL_JITTER[min((uint)jitterIdx, 3u)];
    float jitter    = frac(0.25f * jitterVal + blueNoise);
    if (jitter >= 1.0f) jitter = 0.99999994f;

    uint lowResX = (uint)(lowResScale.x * uv.x);
    uint lowResY = (uint)(lowResScale.y * uv.y);
    Texture2D<float4> lowResDepthTex = ResourceDescriptorHeap[table_word(t1Base, 24u)];
    float lowResDepth = lowResDepthTex.Load(int3(lowResX, lowResY, 0)).x;

    // Optional split depth (flag bit 9, wave-uniform)
    bool  hasSplitFlag = WaveReadLaneFirst((flags & 512u) != 0u);
    float splitDepth   = asfloat(0xffffffffu);
    bool  splitValid   = false;
    if (hasSplitFlag) {
        Texture2D<float4> splitDepthTex = ResourceDescriptorHeap[table_word(t1Base, 32u)];
        splitDepth = splitDepthTex.Load(int3(halfX, halfY, 0)).x;
        splitValid = (asuint(splitDepth) != 0xffffffffu);
    }

    float2 atmo1048    = load_f2(cbAtmo, cbAtmoOff, 1048u); // x: transCutoff, y: maxStepDist
    float  transCutoff = atmo1048.x;
    float  maxStepDist = atmo1048.y;

    // Accumulated outputs across the raymarch
    float3 scatter      = float3(0.0f, 0.0f, 0.0f);
    float3 trans        = float3(1.0f, 1.0f, 1.0f);
    float3 splitScat    = float3(0.0f, 0.0f, 0.0f);
    float3 splitTrans   = float3(1.0f, 1.0f, 1.0f);
    bool   hitSplit     = false;
    float  maxExtNear   = 0.0f;
    float  weightSum    = 0.0f;
    float  weightedDist = 0.0f;
    float3 velSum       = float3(0.0f, 0.0f, 0.0f);
    float  velWeightSum = 0.0f;
    float  motionDist   = startDist;
    float  hitGround    = 0.0f;
    float  endT         = startDist;
    float  froxelEndT   = 0.0f;
    float  stepCount    = 0.0f;

    // Hoisted froxel constants (used inside & after loop)
    float froxelInvMaxD = rcp(load_f1(giBuf, giBufOff, 576u));
    float froxelLogK    = 68.0f * gi592.x;
    uint2 froxelUavIds  = tables.Load2(t1Base + 44u); // x: trans3D, y: scat3D

    // Main raymarch (wave-uniform early-out when all lanes skip raymarch)
    bool doMarch = (transCutoff < 1.0f && startDist <= marchEnd);
    if (!WaveActiveAllTrue(!doMarch)) {
        // Hoist texture/buffer handles ONLY (keeps descriptor table lookups out of loop!)
        Texture3D<float4> aerialRayleighTex   = ResourceDescriptorHeap[table_word(t0Base, 348u)];
        Texture3D<float4> aerialMieTex        = ResourceDescriptorHeap[table_word(t0Base, 160u)];
        Texture3D<float4> aerialScatterTex    = ResourceDescriptorHeap[table_word(t0Base, 320u)];
        Texture3D<float4> aerialExtTex        = ResourceDescriptorHeap[table_word(t0Base, 368u)];
        Texture3D<float4> aerialAmbientTex    = ResourceDescriptorHeap[table_word(t0Base, 332u)];
        Texture3D<float4> cloudCoverageTex    = ResourceDescriptorHeap[table_word(t0Base, 104u)];
        uint2             t0_96_100           = tables.Load2(t0Base + 96u);
        Texture3D<float4> cloudNoiseTex       = ResourceDescriptorHeap[t0_96_100.x];
        Texture2D<float4> fogHeightTex        = ResourceDescriptorHeap[t0_96_100.y];
        Texture3D<float4> detailNoise3DTex    = ResourceDescriptorHeap[table_word(t0Base, 172u)];
        Texture2D<float4> cloudShadowTex      = ResourceDescriptorHeap[table_word(t0Base, 256u)];
        Texture2D<float4> shadowTransDepthTex = ResourceDescriptorHeap[table_word(t0Base, 200u)];
        Texture2D<float4> shadowTransColorTex = ResourceDescriptorHeap[table_word(t0Base, 168u)];
        Texture2D<float4> shadowMapTex        = ResourceDescriptorHeap[table_word(t0Base, 80u)];
        Texture2D<float4> shadowMinMaxTex     = ResourceDescriptorHeap[table_word(t0Base, 268u)];
        Texture2DArray<float4> skyAmbient0Tex = ResourceDescriptorHeap[table_word(t0Base, 124u)];
        Texture2DArray<float4> skyAmbient1Tex = ResourceDescriptorHeap[table_word(t0Base, 144u)];
        Texture1D<float4> sunTransLutTex      = ResourceDescriptorHeap[table_word(t0Base, 356u)];
        Texture3D<float4> localIrradTex       = ResourceDescriptorHeap[table_word(t0Base, 316u)];
        Texture3D<float4> cloudAmbientTex     = ResourceDescriptorHeap[table_word(t0Base, 388u)];
        Texture2D<float4> distantSkyTex       = ResourceDescriptorHeap[table_word(t0Base, 264u)];
        Texture3D<float4> stepDensityTex      = ResourceDescriptorHeap[table_word(t0Base, 140u)];
        Texture2D<float4> phaseLutTex         = ResourceDescriptorHeap[table_word(t0Base, 136u)];
#if GATHER_ENABLE_FOG_VOLUMES
        uint2             t0_212_216          = tables.Load2(t0Base + 212u);
        Texture3D<float4> stepSkipDistTex     = ResourceDescriptorHeap[t0_212_216.x];
        Texture2D<float4> clusterMaxZTex      = ResourceDescriptorHeap[t0_212_216.y];
        Texture3D<uint4>  fogVolGridTex       = ResourceDescriptorHeap[table_word(t0Base, 232u)];
        Buffer<float4>    fogVolColorBuf      = ResourceDescriptorHeap[table_word(t0Base, 20u)];
#else
        Texture3D<float4> stepSkipDistTex     = ResourceDescriptorHeap[table_word(t0Base, 212u)];
#endif

        ByteAddressBuffer cbShadow, matBuf, sunBuf;
        uint cbShadowOff = open_cbv(t1Base, 76u, cbShadow);
        uint matBufOff   = open_raw(t1Base, 0u,  matBuf);
        uint sunBufOff   = open_raw(t0Base, 44u, sunBuf);

        // Precompute view-dependent phase functions ONCE (only Rayleigh, Mie, FogHG upfront;
        // Cloud Draine/HG & glory/rainbow LUT computed lazily only if clouds/phaseExtra hit!)
        float  invRayLen  = rsqrt(rayDotRay);
        float  rayLen     = rayDotRay * invRayLen;
        float3 viewDir    = rayDir * invRayLen;

        float3 sunDir     = load_f3(cbAtmo, cbAtmoOff, 1168u);
        float4 atmo2016   = load_f4(cbAtmo, cbAtmoOff, 2016u);
        float3 atmo2448   = load_f3(cbAtmo, cbAtmoOff, 2448u);
        float4 atmo2560   = load_f4(cbAtmo, cbAtmoOff, 2560u);
        float2 atmo2848   = load_f2(cbAtmo, cbAtmoOff, 2848u);
        float  mieG       = load_f1(cbPlanet, cbPlanetOff, 108u);

        float cosTheta    = clamp(dot(sunDir, viewDir), -1.0f, 1.0f);
        float cos2Plus1   = cosTheta * cosTheta + 1.0f;
        float rayleighPh  = 0.0596831031f * cos2Plus1;

        float mieG2       = mieG * mieG;
        float mieNum      = (0.119366206f * (1.0f - mieG2)) * rcp(2.0f + mieG2) * cos2Plus1;
        float miePhase    = mieNum * fast_pow15_rcp((1.0f + mieG2) - 2.0f * cosTheta * mieG);

        float fgSq        = atmo2560.x * atmo2560.x;
        float fogHgPh     = atmo2560.y * (0.0795774683f * (1.0f - fgSq)) * fast_pow15_rcp((1.0f + fgSq) - 2.0f * cosTheta * atmo2560.x);

        // Lazy-evaluated phase terms (saves 14 SFU ops + 1 tex sample on clear/non-cloud tiles like Class 2!)
        bool   cloudPhaseReady = false;
        float  cloudPhase      = 0.0f;
        bool   gloryReady      = false;
        f16_3  gloryColor      = (f16_3)0.0;
        bool   rainbowReady    = false;
        float  rainbowV        = 0.0f;

#if GATHER_ENABLE_FOG_VOLUMES
        float  clusterMaxZ    = clusterMaxZTex.Load(int3(lowResX, lowResY, 0)).y;
        float2 clusterZRange  = load_f2(cbCluster, cbClusterOff, 16u);
        float  clusterSpan    = med3f(clusterMaxZ, camNearPlane, clusterZRange.y) - clusterZRange.x;
        float  clusterInvSpan = (clusterSpan != 0.0f) ? rcp(clusterSpan) : 0.0f;
#endif

        // Only small view-invariant / loop-header scalars live across loop!
        float3 matSunDir     = load_f3(matBuf, matBufOff, 272u);
        float  cosSunNegView = dot(viewDir, -matSunDir);
        float  acosSunApprox = (cosSunNegView * cosSunNegView * -0.698131025f - 0.872663975f) * cosSunNegView + 1.57079637f;
        float  sunAngleT     = saturate(1.0f - 0.318309873f * acosSunApprox);
        float  substepNear   = sunAngleT * (atmo2848.y - 2.0f) + 2.0f;
        float  substepSlope  = -sunAngleT * (atmo2848.y - 2.0f) - 1.0f;

        float  detailCutoffAbs = abs(atmo2052.x);
        float  invMaxStepDist  = rcp(maxStepDist);
        bool   shadowEnabled   = WaveReadLaneFirst(load_u1(cbShadow, cbShadowOff, 60u) != 0u);
        float  fogMaxZ         = load_f1(envBuf, envBufOff, 1756u);
        float  distSkyHScaleR  = rcp(load_f1(cbAtmo, cbAtmoOff, 2216u));

        // Precompute ray-space projections ONCE (eliminates 3x3 mat-muls & 3 dot3 per raymarch step!)
        float4 csRow0   = load_f4(cbShadow, cbShadowOff, 528u);
        float4 csRow1   = load_f4(cbShadow, cbShadowOff, 544u);
        float4 csRow2   = load_f4(cbShadow, cbShadowOff, 560u);
        float3 csDir    = float3(dot(csRow0.xyz, rayDir), dot(csRow1.xyz, rayDir), dot(csRow2.xyz, rayDir));
        float3 csOrigin = float3(csRow0.w, csRow1.w, csRow2.w);

        float3 lightRayDir = float3(0.0f, 0.0f, 0.0f);
        if (shadowEnabled) {
            float3 shMat0 = load_f3(cbShadow, cbShadowOff, 0u);
            float3 shMat1 = load_f3(cbShadow, cbShadowOff, 16u);
            float3 shMat2 = load_f3(cbShadow, cbShadowOff, 32u);
            lightRayDir = shMat0 * rayDir.x + shMat1 * rayDir.y + shMat2 * rayDir.z;
        }

        RWTexture3D<float4> outFroxelTrans = ResourceDescriptorHeap[froxelUavIds.x];
        RWTexture3D<float4> outFroxelScat  = ResourceDescriptorHeap[froxelUavIds.y];

        // Loop state (strictly FP32 for raymarch distances & accumulators)
        float curT        = startDist;
        int   prevFroxelZ = 0;
        float stepBudget  = atmo2324.x;
        float curStep     = 0.100000001f;

        if (doMarch) {
        [loop]
        for (uint iter = 0u; iter < 4096u; ++iter) {
            float dt      = min(curStep, max(0.00999999978f, marchEnd - curT));
            float tSample = curT + dt * jitter;
            float tClamp  = min(tSample, marchEnd);

            float3 relCam  = tClamp * rayDir;
            float3 pos     = relCam + negCamPos;
            float  camDist = tClamp * rayLen;

            // Cloud dome altitude & planet km position
            float3 cVec       = relCam + ocCloud;
            float  rCloudSph  = length(cVec);
            float  cloudHNorm = saturate(((rCloudSph - planetRadius) - atmo992.x) * atmo992.z);

            float3 posKm = float3(0.00100000005f * pos.x, 0.00100000005f * pos.y, 0.00100000005f * pos.z + planetRkm);
            float  rKm   = length(posKm);
            if (rKm <= planetRkm + 0.0500000007f) {
                float alt        = rKm - planetRkm;
                float topAltKm   = load_f1(cbPlanet, cbPlanetOff, 80u) - planetRkm;
                float clampedAlt = med3f(alt, 0.0500000007f, topAltKm);
                posKm *= (rcp(max(rKm, 1e-6f)) * (planetRkm + clampedAlt));
            }

            // 5 aerial-perspective 3D LUT lookups
            float  aerialW  = sqrt(atmo2052.z * tClamp);
            float3 aRayl    = aerialRayleighTex.SampleLevel(s1, float3(uv, aerialW), 0.0f).xyz;
            float3 aMie     = aerialMieTex.SampleLevel(s1, float3(uv, aerialW), 0.0f).xyz;
            float3 aScatRaw = aerialScatterTex.SampleLevel(s1, float3(uv, aerialW), 0.0f).xyz;
            float3 aExtRaw  = aerialExtTex.SampleLevel(s1, float3(uv, aerialW), 0.0f).xyz;
            float3 aAmbRaw  = aerialAmbientTex.SampleLevel(s1, float3(uv, aerialW), 0.0f).xyz;

            float  sunDotKm  = dot(sunDir, posKm);
            float  perpLen   = length(posKm - sunDotKm * sunDir);
            float  planetVis = max((sunDotKm > 0.0f) ? 1.0f : 0.0f, saturate(perpLen + (1.0f - planetRkm)));

            float3 planetFade180 = load_f3(cbPlanet, cbPlanetOff, 180u);
            float2 planetFade192 = load_f2(cbPlanet, cbPlanetOff, 192u);
            float3 planetFade224 = load_f3(cbPlanet, cbPlanetOff, 224u);
            float4 atmo2592      = load_f4(cbAtmo, cbAtmoOff, 2592u);
            float2 atmo1152      = load_f2(cbAtmo, cbAtmoOff, 1152u);

            float  uFade = saturate(planetFade224.x * tClamp);
            float  uDiff = planetFade180.y - uFade;
            float  uTerm = planetFade180.z * uDiff;
            float  wFade = (uFade < planetFade180.y)
                         ? safe_rcp_mul(planetFade180.y * uFade, uTerm + uFade)
                         : (1.0f + ((1.0f - planetFade180.y) * (uFade - 1.0f)) * rcp((1.00000095f - uFade) - uTerm));
            float  distFade   = lerp(1.0f, planetFade180.x, saturate(wFade));
            float  heightFade = lerp(planetFade192.x, planetFade192.y, saturate(rCloudSph * planetFade224.y + planetFade224.z));
            float  aerialScl  = 9.99999975e-05f * distFade * heightFade;

            float3 aerialInScat = ((aRayl * rayleighPh + aMie * miePhase) * planetVis + aAmbRaw) * atmo2592.xyz * aerialScl;
            float3 aerialScat   = aScatRaw * aerialScl;
            float3 ext          = aExtRaw * aerialScl;
            float  maxAerialS   = max3f(aerialScat);
            float  anisoAccum   = atmo1152.x * maxAerialS;

            // Cloud density evaluation (4 layers, on-demand CBV loads)
            float3 cloudScat    = float3(0.0f, 0.0f, 0.0f);
            float3 cloudVelDir  = float3(0.0f, 0.0f, 0.0f);
            float3 phaseWeights = float3(0.0f, 0.0f, 0.0f);
            float  cloudDensity = 0.0f;
            float  totalMaxS    = maxAerialS;

            if (cloudHNorm > 0.0f && cloudHNorm < atmo2848.x) {
                float  cloudCovScale = load_f1(cbAtmo, cbAtmoOff, 1008u);
                float3 covUv = float3(pos.x * cloudCovScale + 0.5f, pos.y * cloudCovScale + 0.5f, cloudHNorm);
                float4 cov   = cloudCoverageTex.SampleLevel(s2, covUv, 0.0f);
                if (any(cov > 0.0f)) {
                    float4 covScl   = cov * saturate(32.0f * cloudHNorm);
                    float3 atmo2624 = load_f3(cbAtmo, cbAtmoOff, 2624u);
                    float  warpFac  = saturate(camDist * atmo2624.x + atmo2624.y);

                    float2 warpOff = float2(0.0f, 0.0f);
                    if (warpFac > 0.0f) {
                        float2 wTap   = cloudNoiseTex.SampleLevel(s3, pos * atmo2624.z + atmo2016.xyz, 0.0f).xy;
                        float4 wStr   = load_f4(cbAtmo, cbAtmoOff, 2608u);
                        float  covSum = covScl.x + covScl.y + covScl.z + covScl.w;
                        float  wAmp   = safe_rcp_mul(dot(wStr, covScl), covSum) * warpFac;
                        warpOff = (wTap - 0.5f) * wAmp;
                    }
                    float3 wPos = float3(pos.x + warpOff.x, pos.y + warpOff.y, pos.z + warpOff.x);

                    float3 nOff0 = load_f3(cbAtmo, cbAtmoOff, 1968u);
                    float3 nOff1 = load_f3(cbAtmo, cbAtmoOff, 1984u);
                    f16_2  nTap0 = (f16_2)cloudNoiseTex.SampleLevel(s4, wPos * atmo2400.x + nOff0, 0.0f).xy;
                    f16_2  nTap1 = (f16_2)cloudNoiseTex.SampleLevel(s4, wPos * atmo2400.y + nOff1, 0.0f).xy;
                    f16_2  nTap2 = f16_2((f16)0.5, (f16)0.5);
                    if (camDist < detailCutoffAbs) {
                        float3 nOff2 = load_f3(cbAtmo, cbAtmoOff, 2000u);
                        nTap2 = (f16_2)cloudNoiseTex.SampleLevel(s4, wPos * atmo2400.z + nOff2, 0.0f).xy;
                    }

                    f16_3 nA = f16_3(nTap0.x, nTap1.x, nTap2.x) * (f16)2.0 - (f16)1.0;
                    f16_3 nB = f16_3(nTap0.y, nTap1.y, nTap2.y) * (f16)2.0 - (f16)1.0;
                    cloudDensity = eval_cloud_layers_main(cbAtmo, cbAtmoOff, covScl, cloudHNorm, nA, nB);
                }

                float3 cloudPhaseCol  = load_f3(cbAtmo, cbAtmoOff, 656u);
                float3 cloudScatCoeff = load_f3(cbAtmo, cbAtmoOff, 848u);
                float3 cloudExtCoeff  = load_f3(cbAtmo, cbAtmoOff, 944u);
                float3 cloudWindVel   = load_f3(cbAtmo, cbAtmoOff, 1952u);

                cloudScat     = cloudScatCoeff * cloudDensity;
                ext          += cloudExtCoeff * cloudDensity;
                float maxCS   = max3f(cloudScat);
                totalMaxS    += maxCS;
                phaseWeights  = cloudPhaseCol * maxCS;
                if (maxCS > 0.0f && any(cloudExtCoeff != 0.0f)) {
                    cloudVelDir = -cloudWindVel;
                }
            }

            // Height fog evaluation (on-demand CBV loads)
            float3 fogScat      = float3(0.0f, 0.0f, 0.0f);
            float  fogGroundVis = 1.0f;
            float2 fogNoiseP    = float2(0.0f, 0.0f);
            float  maxFogS      = 0.0f;

            if (pos.z < fogMaxZ) {
                float2 warpDist   = load_f2(cbAtmo, cbAtmoOff, 2624u);
                float  fogWarpFac = load_f1(cbAtmo, cbAtmoOff, 1980u) * saturate(tClamp * warpDist.x + warpDist.y);
                float2 fWarp = float2(0.0f, 0.0f);
                if (fogWarpFac > 0.0f) {
                    float3 fOff  = load_f3(cbAtmo, cbAtmoOff, 2032u);
                    float  fFreq = load_f1(cbAtmo, cbAtmoOff, 2648u);
                    float2 fwTap = cloudNoiseTex.SampleLevel(s3, pos * fFreq + fOff, 0.0f).xy;
                    fWarp = (fwTap - 0.5f) * fogWarpFac;
                }
                float3 fPos = float3(pos.x + fWarp.x, pos.y + fWarp.y, pos.z + fWarp.x);

                float2 fogUvScale = load_f2(cbAtmo, cbAtmoOff, 528u);
                float2 fogUvBias  = load_f2(cbAtmo, cbAtmoOff, 544u);
                float2 fhUv = float2(fPos.x * fogUvScale.x + fogUvBias.x, fPos.y * -fogUvScale.y + (1.0f - fogUvBias.y));
                float3 fh   = fogHeightTex.SampleLevel(s5, fhUv, 0.0f).xyz;

                if (curT > camFarThresh) {
                    hitGround = (fh.y > 0.0f && fPos.z < fh.y) ? 1.0f : 0.0f;
                }
                fogGroundVis = (pos.z < fh.y - load_f1(cbAtmo, cbAtmoOff, 2864u)) ? 0.0f : 1.0f;

                float fogDens = saturate((fh.x - fPos.z) * rcp(load_f1(cbAtmo, cbAtmoOff, 2684u) + 1.00000001e-07f)) * fh.z;
                if (fogDens > 0.0f) {
                    fogScat       = load_f3(cbAtmo, cbAtmoOff, 816u) * fogDens;
                    ext          += load_f3(cbAtmo, cbAtmoOff, 912u) * fogDens;
                    maxFogS       = max3f(fogScat);
                    phaseWeights += load_f3(cbAtmo, cbAtmoOff, 624u) * maxFogS;
                    fogNoiseP     = load_f2(cbAtmo, cbAtmoOff, 720u) * maxFogS;
                }
            }

            float4 atmo496 = load_f4(cbAtmo, cbAtmoOff, 496u);
            float4 atmo512 = load_f4(cbAtmo, cbAtmoOff, 512u);

            totalMaxS  += maxFogS;
            anisoAccum += atmo1152.y * maxFogS;
            float weightedNoiseScale = atmo512.w * maxFogS;

#if GATHER_ENABLE_FOG_VOLUMES
            // Clustered local fog volumes (Gather_19 only)
            float shadowWeightNum = totalMaxS;
            float fogVolAmbWeight = 0.0f;

            float zNorm = saturate((tClamp - clusterZRange.x) * clusterInvSpan);
            if (zNorm < 1.00000012f) {
                uint zSlice = (uint)(32.0f * zNorm);
                uint zBase  = zSlice * 6u;
                uint summaryMask = WaveActiveBitOr(fogVolGridTex.Load(int4(lowResX, lowResY, zBase + 5u, 0)).x);
                if (summaryMask != 0u) {
                    uint wFirst = firstbitlow(summaryMask);
                    uint wLast  = firstbithigh(summaryMask);
                    [loop]
                    for (uint w = wFirst; w <= wLast; ++w) {
                        // Both bounds come from the same wave-wide OR; w is uniform.
                        // Keep the full interval: this does not require bits omitted
                        // from the producer's summary to imply empty interior words.
                        uint wordMask = WaveActiveBitOr(fogVolGridTex.Load(int4(lowResX, lowResY, zBase + w, 0)).x);
                        uint volBaseIdx = w << 5;
                        [loop]
                        while (wordMask != 0u) {
                            // The OR makes wordMask uniform among participating lanes.
                            // Clearing its least set bit preserves ascending volume order.
                            uint bitIdx = firstbitlow(wordMask);
                            wordMask &= wordMask - 1u;

                            uint volIdx = volBaseIdx + bitIdx;
                            uint volOff = 32u + volIdx * 144u;

                            // Vectorized cbCluster loads (7 Load4 + 2 Load vs 30 scalar loads!)
                            uint4  s0 = load_u4(cbCluster, cbClusterOff, volOff + 0u);
                            uint4  s1 = load_u4(cbCluster, cbClusterOff, volOff + 16u);
                            float4 r0 = load_f4(cbCluster, cbClusterOff, volOff + 80u);
                            float4 r1 = load_f4(cbCluster, cbClusterOff, volOff + 96u);
                            float4 r2 = load_f4(cbCluster, cbClusterOff, volOff + 112u);
                            float4 tp = load_f4(cbCluster, cbClusterOff, volOff + 128u);
                            uint   w4 = load_u1(cbCluster, cbClusterOff, volOff + 76u);

                            float3 vScatCol = fogVolColorBuf.Load(min(volIdx * 2u,      134217727u)).xyz;
                            float3 vExtCol  = fogVolColorBuf.Load(min(volIdx * 2u + 1u, 134217727u)).xyz;

                            float3 d = relCam - asfloat(s0.xyz);
                            float3 lp;
                            lp.x = r0.x * d.x + r1.x * d.y + r2.x * d.z;
                            lp.y = r0.y * d.x + r1.y * d.y + r2.y * d.z;
                            lp.z = r0.z * d.x + r1.z * d.y + r2.z * d.z;

                            float ty    = (tp.z != 0.0f) ? tp.z : 9.99999975e-05f;
                            float bQuad = (1.0f + tp.y * lp.z) - tp.z * lp.y;
                            float locY  = (sqrt(max(0.0f, bQuad * bQuad + 4.0f * lp.y * ty)) - bQuad) * rcp(ty + ty);
                            float locZ  = safe_rcp_mul(lp.z, 1.0f + tp.z * locY);
                            float locX  = safe_rcp_mul(lp.x, (1.0f + tp.w * locY) + tp.x * locZ);

                            bool isBox = (((s1.w >> 2) & 1u) == 1u);
                            float3 q = isBox ? abs(float3(locX, locY, locZ)) : float3(length(float3(locX, locY, locZ)).xxx);

                            float fx = saturate(r0.w * (1.0f - q.x));
                            float fy = saturate(r1.w * (1.0f - q.y));
                            float fz = saturate(r2.w * (1.0f - q.z));

                            float expY = f16tof32(s0.w & 0xffffu);
                            float expX = f16tof32(s0.w >> 16);
                            float expZ = f16tof32(s1.w >> 16);

                            float baseMask = ((float)(w4 & 255u) * 0.00392156886f)
                                           * safe_pow_sat(fx, expX)
                                           * safe_pow_sat(fy, expY)
                                           * safe_pow_sat(fz, expZ);

                            float noiseBias  = f16tof32(s1.y & 0xffffu);
                            float noiseScale = f16tof32(s1.y >> 16);

                            uint4 s2 = load_u4(cbCluster, cbClusterOff, volOff + 32u);
                            float volDens = baseMask;
                            if (noiseBias != 0.0f && noiseScale < 10000.0f) {
                                float3 nCoord;
                                nCoord.x = f16tof32(s2.x >> 16)    * locX + f16tof32(s2.x & 0xffffu);
                                nCoord.y = f16tof32(s2.w >> 16)    * locY + f16tof32(s2.y >> 16);
                                nCoord.z = f16tof32(s2.w & 0xffffu) * locZ + f16tof32(s2.y & 0xffffu);
                                float  nVal  = detailNoise3DTex.SampleLevel(s4, nCoord, 0.0f).x;
                                float  nFade = saturate(nVal * noiseScale + noiseBias);
                                volDens = (nFade > 0.0f) ? saturate(((baseMask - 1.0f) + nFade) * rcp(nFade))
                                                         : ((baseMask < 1.0f) ? 0.0f : 1.0f);
                            }

                            float3 vScat     = vScatCol * volDens;
                            float3 vExt      = vExtCol * volDens;
                            float  maxVS     = max3f(vScat);

                            float  vShWt     = f16tof32(s1.x & 0xffffu) * maxVS;
                            float  vAniso    = f16tof32(s1.z >> 16) * maxVS;
                            float  vPhX      = ((float)(s1.z & 255u) * 0.00392156886f) * maxVS;
                            float  vPhY      = ((float)((s1.z >> 8) & 255u) * 0.00392156886f) * maxVS;
                            float  vNoiseScl = f16tof32(s2.z & 0xffffu) * maxVS;

                            uint   w3        = load_u1(cbCluster, cbClusterOff, volOff + 60u);
                            float  vFogNP_y  = f16tof32(w3 & 0xffffu) * maxVS;
                            float  vFogNP_x  = f16tof32(w3 >> 16) * maxVS;

                            if ((s1.w & 3u) != 0u) {
                                float invM = 1.0f - baseMask;
                                aerialScat         *= invM;
                                cloudScat          *= invM;
                                phaseWeights.z     *= invM;
                                fogScat             = lerp(fogScat,            vScat,    baseMask);
                                ext                 = lerp(ext,                vExt,     baseMask);
                                shadowWeightNum     = lerp(shadowWeightNum,    vShWt,    baseMask);
                                anisoAccum          = lerp(anisoAccum,         vAniso,   baseMask);
                                phaseWeights.x      = lerp(phaseWeights.x,     vPhX,     baseMask);
                                phaseWeights.y      = lerp(phaseWeights.y,     vPhY,     baseMask);
                                fogNoiseP.x         = lerp(fogNoiseP.x,        vFogNP_x, baseMask);
                                fogNoiseP.y         = lerp(fogNoiseP.y,        vFogNP_y, baseMask);
                                weightedNoiseScale  = lerp(weightedNoiseScale, vNoiseScl, baseMask);
                                totalMaxS           = lerp(totalMaxS,          maxVS,    baseMask);
                            } else {
                                fogScat            += vScat;
                                ext                += vExt;
                                shadowWeightNum    += vShWt;
                                anisoAccum         += vAniso;
                                phaseWeights.x     += vPhX;
                                phaseWeights.y     += vPhY;
                                fogNoiseP.x        += vFogNP_x;
                                fogNoiseP.y        += vFogNP_y;
                                weightedNoiseScale += vNoiseScl;
                                totalMaxS          += maxVS;
                            }

                            float ambTarget   = (float)((s1.w >> 3) & 31u) * 0.0322580636f;
                            float ambInvBlend = (float)((s1.w >> 8) & 31u) * 0.0322580636f;
                            fogVolAmbWeight  += ((1.0f - ambInvBlend) * (ambTarget - fogVolAmbWeight)) * baseMask;
                        }
                    }
                }
            }
#endif

            // Normalize weighted parameters by totalMaxS (guaranteed finite inside guard!)
            float  avgAniso     = anisoAccum;
            float  shadowWeight = 1.0f;
            float  avgNoiseScl  = weightedNoiseScale;
            float2 avgFogNP     = fogNoiseP;
            float3 avgPhaseW    = phaseWeights;
            if (totalMaxS > 1e-30f) {
                float invTMS = rcp(totalMaxS);
                avgAniso     = anisoAccum * invTMS;
#if GATHER_ENABLE_FOG_VOLUMES
                shadowWeight = shadowWeightNum * invTMS;
#endif
                avgNoiseScl  = weightedNoiseScale * invTMS;
                avgFogNP     = fogNoiseP * invTMS;
                avgPhaseW    = phaseWeights * invTMS;
            }

            // 3D detail noise modulation on fog & extinction
            float noiseFade = saturate(curT * atmo496.x + atmo496.y);
            if (noiseFade < 1.0f && avgFogNP.x != 0.0f && avgFogNP.y != 0.0f) {
                float2 detailFreq = load_f2(cbAtmo, cbAtmoOff, 488u);
                uint   nIdx       = asuint(atmo496.z) * 3u;
                float3 tap0Off    = float3(
                    NOISE_OFFSETS[min(nIdx + 0u, 26u)],
                    NOISE_OFFSETS[min(nIdx + 1u, 26u)],
                    NOISE_OFFSETS[min(nIdx + 2u, 26u)]
                );
                float3 tap1Off    = float3(
                    NOISE_OFFSETS[min(nIdx + 3u, 26u)],
                    NOISE_OFFSETS[min(nIdx + 4u, 26u)],
                    NOISE_OFFSETS[min(nIdx + 5u, 26u)]
                );
                float3 pScaled = float3(pos.x * detailFreq.x, pos.y * detailFreq.x, pos.z * detailFreq.y) * 4.0f;
                float3 scroll  = atmo512.xyz * avgNoiseScl;
                float  nPhase  = atmo496.w;
                float3 c0 = (pScaled - nPhase * scroll) + tap0Off * avgNoiseScl;
                float3 c1 = (pScaled - (nPhase - 1.0f) * scroll) + tap1Off * avgNoiseScl;
                float  t0 = detailNoise3DTex.SampleLevel(s4, c0, 0.0f).x;
                float  t1 = detailNoise3DTex.SampleLevel(s4, c1, 0.0f).x;
                float  s  = saturate((lerp(t0, t1, nPhase) - avgFogNP.x) * rcp(avgFogNP.y));
                float  sm = s * s * (3.0f - 2.0f * s);
                float  mod = lerp(sm, 1.0f, noiseFade);
                fogScat *= mod;
                ext     *= mod;
            }

            // Cloud shadow map lookup (uses pre-projected ray-space csDir/csOrigin!)
            float3 csPos  = tClamp * csDir + csOrigin;
            float2 csNdc  = csPos.xy * 2.0f - 1.0f;
            float  csEdge = 1.0f;
            float3 csTap  = float3(0.0f, 0.0f, 0.0f);
            if (abs(csNdc.x) <= 1.0f && abs(csNdc.y) <= 1.0f) {
                csTap  = cloudShadowTex.SampleLevel(s0, csPos.xy, 1.0f).xyz;
                csEdge = saturate((max(abs(csNdc.x), abs(csNdc.y)) - 0.899999976f) * 10.0f);
            }
            float2 atmo1092   = load_f2(cbAtmo, cbAtmoOff, 1092u);
            float2 atmo2968   = load_f2(cbAtmo, cbAtmoOff, 2968u);
            float  csOptDepth = min(csTap.z, max(0.0f, csTap.y * csPos.z - csTap.x));
            float  csTransRaw = exp2(-1.44269502f * csOptDepth) + atmo1092.x;
            float  csTransSat = saturate(csTransRaw);
            float  csEdgeInv  = saturate(1.0f - csTransRaw) * csEdge;
            float  cloudShVis = lerp(csTransSat, atmo1092.y, csEdge);

            float shadowDistFade = saturate(curT * atmo2968.x + atmo2968.y) * shadowWeight;

            // Cascaded shadow map evaluation (wave-uniform far skip + pre-projected lightRayDir!)
            float3 shadowDirect = float3(1.0f, 1.0f, 1.0f);
            float3 shadowFog    = float3(shadowDistFade, shadowDistFade, shadowDistFade);

            if (shadowEnabled) {
                if (WaveActiveAllTrue(tSample >= atmo2560.z)) {
                    shadowFog = float3(shadowWeight, shadowWeight, shadowWeight);
                } else if (tSample >= atmo2560.z) {
                    shadowFog = float3(shadowWeight, shadowWeight, shadowWeight);
                } else {
                    bool   shCheckZ  = (load_u1(cbShadow, cbShadowOff, 452u) != 0u);
                    float  shMargin  = 0.5f - 2.0f * load_f1(cbShadow, cbShadowOff, 376u);
                    float3 shSc0     = load_f3(cbShadow, cbShadowOff, 144u);
                    float3 shSc1     = load_f3(cbShadow, cbShadowOff, 160u);
                    float3 shSc2     = load_f3(cbShadow, cbShadowOff, 176u);
                    float3 shSc3     = load_f3(cbShadow, cbShadowOff, 192u);
                    float3 shBi0     = load_f3(cbShadow, cbShadowOff, 208u);
                    float3 shBi1     = load_f3(cbShadow, cbShadowOff, 224u);
                    float3 shBi2     = load_f3(cbShadow, cbShadowOff, 240u);
                    float3 shBi3     = load_f3(cbShadow, cbShadowOff, 256u);
                    bool   shAllowC0 = (load_u1(envBuf, envBufOff, 1324u) == 0x3f800000u);

                    float distFadeSub = saturate((curT - 16.0f) * 0.0714285746f);
                    float substeps    = max(1.0f, round(substepSlope * distFadeSub + substepNear));

                    float3 lightCenter = tClamp * lightRayDir;
                    CascadeSel selC = select_cascade(
                        lightCenter, shSc0, shSc1, shSc2, shSc3,
                        shBi0, shBi1, shBi2, shBi3, shCheckZ, shAllowC0, shMargin
                    );

                    if (substeps > 1.0f) {
                        float3 lStart = curT * lightRayDir;
                        float3 lDelta = dt * lightRayDir;

                        float  invSub = rcp(substeps);
                        float3 lSub0  = lStart + (jitter * invSub) * lDelta;
                        float3 lSub1  = lStart + (((substeps - 1.0f) + jitter) * invSub) * lDelta;

                        CascadeSel sel0 = select_cascade(
                            lSub0, shSc0, shSc1, shSc2, shSc3,
                            shBi0, shBi1, shBi2, shBi3, shCheckZ, shAllowC0, shMargin
                        );
                        CascadeSel sel1 = select_cascade(
                            lSub1, shSc0, shSc1, shSc2, shSc3,
                            shBi0, shBi1, shBi2, shBi3, shCheckZ, shAllowC0, shMargin
                        );

                        if (sel0.uvz.z >= 0.0f && sel0.uvz.z <= 1.0f && abs(sel0.metric) <= 0.5f) {
                            float3 tint = shadow_trans_tint(shadowTransDepthTex, shadowTransColorTex, selC.uvz.xy, selC.uvz.z);
                            float  acc  = shadowMapTex.SampleCmpLevelZero(s7, sel0.uvz.xy, sel0.uvz.z);
                            float  rem  = substeps - 1.0f;

                            if (sel0.cascade == sel1.cascade) {
                                if (rem > 1.0f) {
                                    float  invRem = rcp(rem);
                                    float3 dUvz   = sel1.uvz - sel0.uvz;
                                    [loop]
                                    for (float k = 1.0f; k < rem; k += 1.0f) {
                                        float3 u = sel0.uvz + (k * invRem) * dUvz;
                                        acc += shadowMapTex.SampleCmpLevelZero(s7, u.xy, u.z);
                                    }
                                }
                                acc += shadowMapTex.SampleCmpLevelZero(s7, sel1.uvz.xy, sel1.uvz.z);
                            } else {
                                if (rem > 1.0f) {
                                    float  invRem  = rcp(rem);
                                    float3 subSpan = lSub1 - lSub0;
                                    [loop]
                                    for (float k = 1.0f; k < rem; k += 1.0f) {
                                        float3 lpK = lSub0 + (k * invRem) * subSpan;
                                        CascadeSel selK = select_cascade(
                                            lpK, shSc0, shSc1, shSc2, shSc3,
                                            shBi0, shBi1, shBi2, shBi3, shCheckZ, shAllowC0, shMargin
                                        );
                                        acc += shadowMapTex.SampleCmpLevelZero(s7, selK.uvz.xy, selK.uvz.z);
                                    }
                                }
                                acc += shadowMapTex.SampleCmpLevelZero(s7, sel1.uvz.xy, sel1.uvz.z);
                            }

                            shadowDirect = tint * (acc * invSub);
                            shadowFog    = shadowDirect;
                        } else {
                            shadowDirect = float3(shadowWeight, shadowWeight, shadowWeight);
                            shadowFog    = shadowDirect;
                        }
                    } else {
                        if (selC.uvz.z >= 0.0f && selC.uvz.z <= 1.0f && abs(selC.metric) <= 0.5f) {
                            float2 mm = shadowMinMaxTex.SampleLevel(s6, selC.uvz.xy, 0.0f).xy;
                            if (selC.uvz.z <= mm.y) {
                                float3 tint = shadow_trans_tint(shadowTransDepthTex, shadowTransColorTex, selC.uvz.xy, selC.uvz.z);
                                if (selC.uvz.z >= mm.x) {
                                    tint *= shadowMapTex.SampleCmpLevelZero(s7, selC.uvz.xy, selC.uvz.z);
                                }
                                shadowDirect = tint;
                                shadowFog    = shadowDirect;
                            } else {
                                shadowDirect = float3(0.0f, 0.0f, 0.0f);
                                shadowFog    = float3(0.0f, 0.0f, 0.0f);
                            }
                        } else {
                            shadowDirect = float3(shadowWeight, shadowWeight, shadowWeight);
                            shadowFog    = shadowDirect;
                        }
                    }
                }
            }

            // Sky ambient + sun transmittance + local irradiance
            float2 gi1024    = load_f2(giBuf, giBufOff, 1024u);
            float3 gi1996    = load_f3(giBuf, giBufOff, 1996u);
            float  preExp    = load_f1(expBuf, expBufOff, 8u);
            float4 sun144    = load_f4(sunBuf, sunBufOff, 144u);
            float4 atmo1104  = load_f4(cbAtmo, cbAtmoOff, 1104u);

            // x^0.25 = sqrt(sqrt(max(0, x))) replaces log2 + safe_mul + exp2!
            float  sunLutU   = sqrt(sqrt(max(0.0f, 0.000125000006f * pos.z)));
            float2 skyUv     = relCam.xy * gi1996.z + gi1996.xy;
            float3 skyAmb0   = skyAmbient0Tex.SampleLevel(s0, float3(skyUv, 0.0f), 0.0f).xyz;
            float3 skyAmb1   = skyAmbient1Tex.SampleLevel(s0, float3(skyUv, 0.0f), 0.0f).xyz;
            float3 sunLut    = sunTransLutTex.SampleLevel(s0, sunLutU, 0.0f).xyz;

            float  ambHFrac  = saturate(load_f1(cbAtmo, cbAtmoOff, 2156u) * pos.z);
            float3 skyAmbRaw = lerp(skyAmb1, skyAmb0, ambHFrac) * (0.886227548f * preExp);
            float3 skyAmb    = skyAmbRaw * shadowWeight;
            float  skyAmbLen = length(skyAmb);

            float3 sunColor = atmo1104.xyz;
#if GATHER_ENABLE_FOG_VOLUMES
            sunColor *= lerp(float3(1.0f, 1.0f, 1.0f), load_f3(matBuf, matBufOff, 328u), fogVolAmbWeight);
#endif
            sunColor *= sunLut;
            float3 cloudSunCol  = sunColor * sun144.w;
            float3 shFogBlended = lerp(float3(shadowDistFade, shadowDistFade, shadowDistFade), shadowFog, atmo2560.w);

            float  irradW   = gi1024.x * log2(max(1.0f, gi1024.y * tSample + 1.0f));
            float3 ambIrrad = skyAmb;
            if (irradW < 1.0f) {
                float  irradExp   = load_f1(expBuf, expBufOff, 0u);
                float  gi1012Inv  = rcp((float)load_u1(giBuf, giBufOff, 1012u));
                float  irradBlend = saturate((irradW - 0.949999988f) * 19.9999962f);
                float3 locTap     = max(float3(0.0f, 0.0f, 0.0f),
                                        localIrradTex.SampleLevel(s0, float3(uv, max(0.0f, irradW - gi1012Inv)), 0.0f).xyz * 0.886227548f);
                ambIrrad = lerp(locTap * irradExp, skyAmbRaw, irradBlend) * shadowWeight;
            }

            float3 fogAmbIrrad    = ambIrrad * (load_f1(cbAtmo, cbAtmoOff, 2584u) * fogGroundVis);
            float3 aerialAmbIrrad = fogAmbIrrad * atmo2592.w;

            float3 cloudAmbTap = float3(0.0f, 0.0f, 0.0f);
            if (cloudDensity > 0.0f) {
                float  cScale = load_f1(cbAtmo, cbAtmoOff, 1008u);
                float3 caUv   = float3(pos.x * cScale + 0.5f, pos.y * cScale + 0.5f, cloudHNorm);
                cloudAmbTap   = cloudAmbientTex.SampleLevel(s2, caUv, 0.0f).xyz * preExp;
            }

            // Dynamic HG phase for height fog / fog volumes (fast_pow15_rcp eliminates log2+exp2!)
            float2 atmo2376    = load_f2(cbAtmo, cbAtmoOff, 2376u);
            float  gEff        = saturate((atmo2376.x * max3f(fogScat) - 1.0f) * -2.0f) * avgAniso;
            float  gEffSq      = gEff * gEff;
            float  fogDynPhase = (0.0795774683f * (1.0f - gEffSq)) * fast_pow15_rcp((1.0f + gEffSq) - 2.0f * cosTheta * gEff);

            float3 phaseExtra = float3(0.0f, 0.0f, 0.0f);
            if (avgPhaseW.x > 0.0f) {
                if (!rainbowReady) {
                    float absCos   = abs(cosTheta);
                    float acosPoly = ((absCos * -0.0187292993f + 0.0742610022f) * absCos - 0.212114394f) * absCos + 1.57072878f;
                    float acosPos  = sqrt(1.0f - absCos) * acosPoly;
                    float thetaFull = (cosTheta < 0.0f) ? (3.14159274f - acosPos) : acosPos;
                    rainbowV     = saturate(1.9098593f * (thetaFull - 0.52359879f));
                    rainbowReady = true;
                }
                phaseExtra = phaseLutTex.SampleLevel(s0, float2(0.3125f * avgPhaseW.y, rainbowV), 0.0f).xyz * avgPhaseW.x;
            }
            if (avgPhaseW.z > 0.0f) {
                if (!gloryReady) {
                    float2 atmo1136 = load_f2(cbAtmo, cbAtmoOff, 1136u);
                    float absCos    = abs(cosTheta);
                    float acosPoly  = ((absCos * -0.0187292993f + 0.0742610022f) * absCos - 0.212114394f) * absCos + 1.57072878f;
                    float acosPos   = sqrt(1.0f - absCos) * acosPoly;
                    float phaseLutV = saturate(2.86478901f * acosPos);
                    float phaseLutU = (cosTheta > 0.0f) ? 0.4375f : 0.5625f;
                    gloryColor = (f16_3)(phaseLutTex.SampleLevel(s0, float2(phaseLutU, phaseLutV), 0.0f).xyz
                               * ((cosTheta > 0.0f) ? atmo1136.x : atmo1136.y));
                    gloryReady = true;
                }
                phaseExtra += ((float3)gloryColor * avgPhaseW.z) * saturate(1.25f * cloudHNorm);
            }

            float  csVisRamp    = saturate((cloudShVis - 0.5f) * 2.0f);
            float3 fogSunPhase  = phaseExtra * csVisRamp + fogDynPhase;
            float3 fogSunLight  = ((shFogBlended * cloudShVis) * sunColor) * load_f1(sunBuf, sunBufOff, 240u) * fogSunPhase;
            float3 skyBounceRaw = (shFogBlended * (fogGroundVis * fogHgPh)) * skyAmbLen * sun144.xyz;
            float3 fogBounce    = skyBounceRaw * (0.5f * (1.0f - cloudShVis) + cloudShVis);

            // Cloud self-shadow raymarch toward sun
            float3 cloudLight = float3(0.0f, 0.0f, 0.0f);
            if (cloudDensity > 0.0f) {
                if (!cloudPhaseReady) {
                    float dP      = atmo2016.w;
                    float gCloud0 = exp2(safe_rcp_mul(-0.142908603f, dP - 1.67154002f));
                    float gCloud1 = exp2(-0.618820965f - safe_rcp_mul(3.18372488f, dP + 3.91029f));
                    float cAlpha  = exp2(5.22961092f - safe_rcp_mul(11.964097f, dP + 5.52825022f));
                    float cBlend  = exp2(-0.960673332f - safe_rcp_mul(0.864296913f, dP - 0.641583025f));
                    float g0sq    = gCloud0 * gCloud0;
                    float g1sq    = gCloud1 * gCloud1;
                    float hg0     = (0.0795774683f * (1.0f - g0sq)) * fast_pow15_rcp((1.0f + g0sq) - 2.0f * cosTheta * gCloud0);
                    float hg1     = (0.0795774683f * (1.0f - g1sq)) * fast_pow15_rcp((1.0f + g1sq) - 2.0f * cosTheta * gCloud1);
                    float draine  = (hg1 * (1.0f + cAlpha * cosTheta * cosTheta)) * rcp(1.0f + (0.333333343f * cAlpha) * (1.0f + 2.0f * g1sq));
                    cloudPhase      = lerp(hg0, draine, cBlend);
                    cloudPhaseReady = true;
                }

                int    cSteps = (int)max(4.0f, (8.0f * saturate(1.0f - 0.000199999995f * tSample)) * sqrt(max3f(trans)));
                float3 cTrans = float3(1.0f, 1.0f, 1.0f);

                if (cSteps > 0) {
                    float3 cloudSunDir   = load_f3(cbAtmo, cbAtmoOff, 1184u);
                    float  cloudCovScale = load_f1(cbAtmo, cbAtmoOff, 1008u);
                    float3 nOff0         = load_f3(cbAtmo, cbAtmoOff, 1968u);
                    float3 nOff1         = load_f3(cbAtmo, cbAtmoOff, 1984u);
                    float3 cloudExtCoeff = load_f3(cbAtmo, cbAtmoOff, 944u);
                    float  invCSteps     = rcp((float)cSteps);
                    float  prevCD        = 0.0f;

                    [loop]
                    for (int cs = 0; cs < cSteps; ++cs) {
                        float  f  = ((float)cs + 0.5f) * invCSteps;
                        float  cd = 500.0f * (f * f);
                        float3 sp = pos + cloudSunDir * cd;

                        float3 spC    = float3(sp.x - gi592.z, sp.y - gi592.w, sp.z + planetRadius);
                        float  shNorm = saturate(((length(spC) - planetRadius) - atmo992.x) * atmo992.z);

                        float3 sExt = float3(0.0f, 0.0f, 0.0f);
                        if (shNorm > 0.0f && shNorm < 1.0f) {
                            float3 scUv = float3(sp.x * cloudCovScale + 0.5f, sp.y * cloudCovScale + 0.5f, shNorm);
                            float4 sCov = cloudCoverageTex.SampleLevel(s2, scUv, 0.0f);
                            if (any(sCov > 0.0f)) {
                                f16_2  sn0 = (f16_2)cloudNoiseTex.SampleLevel(s4, sp * atmo2400.x + nOff0, 2.0f).xy;
                                f16_2  sn1 = (f16_2)cloudNoiseTex.SampleLevel(s4, sp * atmo2400.y + nOff1, 2.0f).xy;
                                float4 sCovScl = sCov * saturate(32.0f * shNorm);
                                f16_2  snA = f16_2(sn0.x, sn1.x) * (f16)2.0 - (f16)1.0;
                                f16_2  snB = f16_2(sn0.y, sn1.y) * (f16)2.0 - (f16)1.0;
                                sExt = cloudExtCoeff * eval_cloud_layers_shadow(cbAtmo, cbAtmoOff, sCovScl, shNorm, snA, snB);
                            }
                        }

                        cTrans *= exp2((-1.44269502f * (cd - prevCD)) * sExt);
                        prevCD = cd;
                        if (cTrans.x == 0.0f || cTrans.y == 0.0f || cTrans.z == 0.0f) break;
                    }
                }

                // Cohesive FP16 cloud shading blend (all normalized [0, 1] weights -> zero ping-pong!)
                f16_3 cTransRemap = (f16_3)saturate((cTrans - 0.00999999978f) *  1.01010096f);
                f16_3 cTransInv   = (f16_3)saturate((cTrans - 0.00999999978f) * -1.01010096f + 1.0f);
                f16_3 cBounceW    = cTransRemap + (f16)0.5 * cTransInv;

                f16   csMix       = (f16)saturate(((csTransSat - 0.100000001f) + csEdgeInv) * 1.11111116f);
                f16_3 cDirSh      = (f16_3)shadowDirect * csMix;
                f16_3 cAmbSh      = lerp(f16_3((f16)1.0, (f16)1.0, (f16)1.0), cDirSh, (f16)abs(atmo1104.w));
                f16_3 cAmbMul     = cAmbSh * cTransRemap + (f16)0.75 * ((f16)1.0 - cAmbSh * cTransRemap);

                float3 cPhSlope   = load_f3(cbAtmo, cbAtmoOff, 2080u);
                float3 cPhBias    = load_f3(cbAtmo, cbAtmoOff, 2096u);
                f16_3  cPhW       = (f16_3)saturate(max3f(cloudScat) * cPhSlope + cPhBias);
                float  cPhScalar  = (float)cPhW.x * cloudPhase + 0.318309873f * (float)cPhW.y;
                float3 cSunTerm   = (cloudSunCol * (float3)cTransRemap) * (cPhScalar + phaseExtra * csVisRamp);

                cloudLight = (cloudAmbTap * (float)cPhW.z) * (float3)cAmbMul + cSunTerm * (float3)cDirSh + skyBounceRaw * (float3)cBounceW;
            }

            // Distant sky / horizon fill light (on-demand CBV loads)
            float3 distSkyTint    = load_f3(cbAtmo, cbAtmoOff, 2176u);
            float4 distSkyUv      = load_f4(cbAtmo, cbAtmoOff, 2224u);
            float4 distSkyDist    = load_f4(cbAtmo, cbAtmoOff, 2240u);
            float4 distSkyMask    = load_f4(cbAtmo, cbAtmoOff, 2256u);
            float3 distSkyHeight  = load_f3(cbAtmo, cbAtmoOff, 2196u);
            float3 distSkyBaseCol = load_f3(cbAtmo, cbAtmoOff, 2884u);

            float  distSkyMip  = max(0.0f, (log2(max(1e-30f, pos.z * distSkyHScaleR)) + 1.0f) + atmo2376.y);
            float3 distSkyTap  = distantSkyTex.SampleLevel(s5, pos.xy * distSkyUv.zw + distSkyUv.xy, distSkyMip).xyz;
            float  distSkyDFac = lerp(distSkyDist.z, distSkyDist.w, saturate(camDist * distSkyDist.x + distSkyDist.y));
            float  distSkyHBase = saturate(1.0f - (pos.z * distSkyHeight.y + distSkyHeight.x));
            float  distSkyHFac = (distSkyHBase > 0.0f) ? exp2(distSkyHeight.z * log2(distSkyHBase))
                                                       : ((distSkyHeight.z == 0.0f) ? 1.0f : 0.0f);
            float3 distSkyCol  = (distSkyTint * distSkyTap + distSkyBaseCol) * (distSkyHFac * distSkyDFac);

            if (distSkyMask.z != -1.0f) {
                float mT = saturate(safe_rcp_mul(length(pos.xy - distSkyMask.xy) * distSkyMask.z - distSkyMask.w, 1.0f - distSkyMask.w));
                distSkyCol *= (mT * mT * (3.0f - 2.0f * mT) + 9.99999975e-05f);
            }

            // Combine all scattering light contributions
            float  shWeightGate = shadowEnabled ? 1.0f : shadowWeight;
            float  csAirRamp    = saturate((cloudShVis - 0.25f) * 1.33333337f);
            float  airClampMax  = load_f1(envBuf, envBufOff, 1224u);
            float3 aerialSun    = clamp((aerialInScat * shFogBlended) * csAirRamp, 0.0f, airClampMax);

            float3 fogTotalLight = (fogSunLight + distSkyCol * shWeightGate) * fogGroundVis + (fogAmbIrrad + fogBounce);
            float3 airTotalLight = (distSkyCol * fogGroundVis) * shWeightGate + aerialAmbIrrad;

            float3 totalInScat = fogTotalLight * fogScat
                               + (airTotalLight * aerialScat + cloudLight * cloudScat)
                               + (aerialSun * fogGroundVis) * shWeightGate;

            float  maxStepScat = max3f(aerialScat + cloudScat + fogScat);
            float3 invSafeExt  = rcp(max(float3(9.99999997e-07f, 9.99999997e-07f, 9.99999997e-07f), ext));
            float  nextT       = curT + dt;

            // Optional split-depth exact sub-step capture
            if (hasSplitFlag && curT < splitDepth && splitDepth < nextT) {
                float  subDt   = splitDepth - curT;
                float3 subTr   = exp2((-1.44269502f * subDt) * ext);
                float3 subInt  = ((1.0f - subTr) * totalInScat) * invSafeExt;
                splitScat  = scatter + subInt * trans;
                splitTrans = subTr * trans;
                hitSplit   = true;
            }

            // Analytic exponential integration for this step (strictly FP32 accumulators!)
            float3 stepTr  = exp2((-1.44269502f * dt) * ext);
            float3 stepInt = ((1.0f - stepTr) * totalInScat) * invSafeExt;
            scatter += stepInt * trans;
            trans   *= stepTr;

            float stepWeight = max(9.99999996e-13f, max3f(stepInt));
            weightedDist += stepWeight * curT;
            weightSum    += stepWeight;

            velSum       += cloudVelDir * stepWeight;
            velWeightSum += stepWeight;

            float trR2 = trans.x * trans.x;
            motionDist += (trR2 * trR2) * (curT - motionDist);
            stepCount  += 1.0f;

            // Adaptive step size update (CBV params loaded inside guard!)
            float nextNormD = saturate(nextT * invMaxStepDist);
            float nextStep  = dt;
            if (nextNormD < 1.0f) {
                float4 atmo2464   = load_f4(cbAtmo, cbAtmoOff, 2464u);
                uint4  atmo2480u  = load_u4(cbAtmo, cbAtmoOff, 2480u);
                float3 skipDims   = float3((float)atmo2480u.x, (float)atmo2480u.y, (float)atmo2480u.z);
                float  skipExpA   = asfloat(atmo2480u.w);
                float  skipExpB   = load_f1(cbAtmo, cbAtmoOff, 2504u);
                float  skipScale  = load_f1(cbAtmo, cbAtmoOff, 2512u);

                float  skipZ      = atmo2464.w * log2(max(1.0f, atmo2464.z * nextT + 1.0f));
                float  densSample = stepDensityTex.SampleLevel(s0, float3(uv, skipZ), 0.0f).x;
                int3   skipCoord  = int3(
                    (int)min(skipDims.x - 1.0f, floor(skipDims.x * uv.x)),
                    (int)min(skipDims.y - 1.0f, floor(skipDims.y * uv.y)),
                    (int)min(skipDims.z - 1.0f, floor(skipDims.z * skipZ))
                );
                float skipDist   = stepSkipDistTex.Load(int4(skipCoord, 0)).x;
                float sliceStart = max(0.0f, nextT - skipScale * (exp2(skipExpA * (skipExpB * (float)skipCoord.z)) - 1.0f));
                float baseInc    = saturate(atmo2464.y * (exp2(atmo2464.x * nextT) - 1.0f));
                float stepBase   = 0.100000001f + baseInc * ((nextNormD * (atmo2448.y - 1.0f) + 1.0f) * atmo2448.x - 0.100000001f);
                float densTerm   = saturate(densSample - saturate(1.0f - stepBudget) * nextNormD);
                stepBudget       = max(0.0f, stepBudget - densTerm);
                float candA      = stepBase * (densTerm * (atmo2448.z - 1.0f) + 1.0f);
                float candB      = (skipDist - sliceStart) * (1.0f + 0.100000001f * (1.0f - max3f(trans)));
                nextStep         = min(candA, candB);
            }
            curStep = max(0.100000001f, nextStep);

            // Froxel 3D volume writes (carries prevFroxelZ -> 1 log2 instead of 2 per step!)
            if (isFroxelRep) {
                int z1 = (int)(froxelLogK * log2(saturate(nextT * froxelInvMaxD) * gi592.y + 1.0f));
                [loop]
                for (int z = prevFroxelZ; z < z1; ++z) {
                    outFroxelScat[int3(froxelX, froxelY, z)]  = float4(scatter, 0.0f);
                    outFroxelTrans[int3(froxelX, froxelY, z)] = float4(trans, 1.0f);
                }
                prevFroxelZ = z1;
            }

            if (nextT <= lowResDepth) {
                maxExtNear = max(maxExtNear, maxStepScat);
            }

            curT       = nextT;
            endT       = nextT;
            froxelEndT = nextT;

            bool opaque = (trans.x <= transCutoff && trans.y <= transCutoff && trans.z <= transCutoff);
            if (opaque || nextT > marchEnd || hitGround != 0.0f) {
                break;
            }
        }
        }
    }

    // Fill remaining froxel Z slices up to 68 for representative pixel
    if (isFroxelRep) {
        int zStart = (int)(froxelLogK * log2(saturate(froxelEndT * froxelInvMaxD) * gi592.y + 1.0f));
        if (zStart < 68) {
            int zMax = (int)(froxelLogK * log2(saturate(marchEnd * froxelInvMaxD) * gi592.y + 1.0f));
            RWTexture3D<float4> outFroxelTrans = ResourceDescriptorHeap[froxelUavIds.x];
            RWTexture3D<float4> outFroxelScat  = ResourceDescriptorHeap[froxelUavIds.y];
            [loop]
            for (int z = zStart; z < 68; ++z) {
                outFroxelScat[int3(froxelX, froxelY, z)]  = float4(scatter, 0.0f);
                outFroxelTrans[int3(froxelX, froxelY, z)] = float4(trans, (z > zMax) ? 0.0f : 1.0f);
            }
        }
    }

    // Remap transmittance by transCutoff
    float rcpOneMinusCut = (transCutoff < 1.0f) ? rcp(1.0f - transCutoff) : 0.0f;
    trans      = saturate((trans - transCutoff) * rcpOneMinusCut);
    splitTrans = saturate((splitTrans - transCutoff) * rcpOneMinusCut);

    float2 farFade = load_f2(cbAtmo, cbAtmoOff, 2576u);

    // Far terrain hit fill
    if (hitGround > 0.0f && endT > camFarThresh) {
        float2 hitXY     = endT * rayDir.xy + negCamPos.xy;
        float4 env1760   = load_f4(envBuf, envBufOff, 1760u);
        float  env1776   = load_f1(envBuf, envBufOff, 1776u);
        float2 ftUv      = float2(hitXY.x * env1760.x + env1760.w, hitXY.y * env1760.y + env1776);
        Texture2D<float4> farTerrainTex = ResourceDescriptorHeap[table_word(t0Base, 76u)];
        float3 ftCol     = farTerrainTex.SampleLevel(s0, ftUv, 0.0f).xyz * load_f1(expBuf, expBufOff, 8u);
        float  ftFade    = max(0.0500000007f, saturate(endT * farFade.x + farFade.y));
        scatter         += (ftCol * trans) * ftFade;
        float  ftMax     = max3f(ftCol);
        weightedDist    += ftMax * endT;
        weightSum       += ftMax;
        motionDist       = endT;
        trans            = float3(0.0f, 0.0f, 0.0f);
    }

    // Split output selection
    bool   useSplit   = (!splitValid) || hitSplit;
    float3 outSpScat  = useSplit ? splitScat  : scatter;
    float3 outSpTrans = useSplit ? splitTrans : trans;

    // Close-range transmittance attenuation
    if (pixelDepth < 2.0f * atmo2324.z) {
        float closeFade = max(0.0500000007f, saturate(pixelDepth * farFade.x + farFade.y));
        trans *= closeFade;
    }

    // Split transmittance fade (matches NaN -> saturate(NaN)=0 -> max(0.05, 0)=0.05 when split disabled)
    float splitFade = hasSplitFlag
                    ? max(0.0500000007f, saturate(splitDepth * farFade.x + farFade.y))
                    : 0.0500000007f;
    outSpTrans *= splitFade;

    // Motion vector & average distance computation (strictly FP32!)
    float  avgDist   = (weightSum > 0.0f) ? (weightedDist * rcp(weightSum)) : weightedDist;
    float  fallbackT = (motionDist > startDist) ? min(motionDist, pixelDepth) : pixelDepth;
    float  motionT   = (weightSum != 0.0f) ? avgDist : fallbackT;
    float3 avgVel    = (velWeightSum > 0.0f) ? (velSum * rcp(velWeightSum)) : float3(0.0f, 0.0f, 0.0f);
    float3 mPos      = motionT * rayDir + avgVel;

    float4 prevM0 = load_f4(cbCam, cbCamOff, 416u);
    float4 prevM1 = load_f4(cbCam, cbCamOff, 432u);
    float4 prevM2 = load_f4(cbCam, cbCamOff, 448u);
    float4 prevM3 = load_f4(cbCam, cbCamOff, 464u);
    float  prevX  = prevM0.x * mPos.x + prevM1.x * mPos.y + prevM2.x * mPos.z + prevM3.x;
    float  prevY  = prevM0.y * mPos.x + prevM1.y * mPos.y + prevM2.y * mPos.z + prevM3.y;
    float  prevW  = prevM0.w * mPos.x + prevM1.w * mPos.y + prevM2.w * mPos.z + prevM3.w;
    float  invPW  = (prevW != 0.0f) ? rcp(prevW) : 0.0f;
    float2 motionUv = float2(
         0.5f * (prevX * invPW) + (0.5f - uv.x),
        -0.5f * (prevY * invPW) + (0.5f - uv.y)
    );
    float avgWeight = weightSum * rcp(max(1.0f, stepCount));

    // Apply post-exposure & store all 8 RWTexture2D outputs
    float  postExp   = load_f1(expBuf, expBufOff, 4u);
    float3 finalScat = scatter * postExp;
    float3 finalSpSc = outSpScat * postExp;

    uint2 outXY = uint2(halfX, halfY);

    RWTexture2D<float4> outScatterTex      = ResourceDescriptorHeap[table_word(t1Base, 64u)];
    RWTexture2D<float4> outSplitScatterTex = ResourceDescriptorHeap[table_word(t1Base, 56u)];
    RWTexture2D<float4> outTransTex        = ResourceDescriptorHeap[table_word(t1Base, 40u)];
    RWTexture2D<float4> outSplitTransTex   = ResourceDescriptorHeap[table_word(t1Base, 36u)];
    RWTexture2D<float4> outMotionDistTex   = ResourceDescriptorHeap[table_word(t1Base, 60u)];
    RWTexture2D<float4> outMaxExtTex       = ResourceDescriptorHeap[table_word(t1Base, 72u)];
    RWTexture2D<float4> outLumaTex         = ResourceDescriptorHeap[table_word(t1Base, 52u)];
    RWTexture2D<float4> outZeroTex         = ResourceDescriptorHeap[table_word(t1Base, 68u)];

    outScatterTex[outXY]      = float4(finalScat, 0.0f);
    outSplitScatterTex[outXY] = float4(finalSpSc, 0.0f);
    outTransTex[outXY]        = float4(trans, 0.0f);
    outSplitTransTex[outXY]   = float4(outSpTrans, 0.0f);
    outMotionDistTex[outXY]   = float4(motionUv, avgDist, avgWeight);

    float4 oldMaxExt = outMaxExtTex[outXY];
    outMaxExtTex[outXY] = float4(max(9.99999997e-07f, maxExtNear), oldMaxExt.yzw);

    float  scatLuma = dot(finalScat, float3(0.212500006f, 0.715399981f, 0.0720999986f));
    float  maxTr    = max3f(trans);
    float4 oldLuma  = outLumaTex[outXY];
    outLumaTex[outXY] = float4(oldLuma.x * maxTr + scatLuma, oldLuma.yzw);

    outZeroTex[outXY] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}
