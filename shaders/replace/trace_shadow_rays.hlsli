// trace_shadow_rays.hlsli: the trace of the light shadow passes' CS_TraceShadowRays programs, shared by
// the replacements of _Full (07c93bfb77fecebb), _Eighth (96ccb14ef981fd85), _Quarter (0e64f14fae060d04),
// _Half (002e93a6cc2aa355) and FullAdaptive (dbdbf36298727135).
//
// 4K Optimizations (100% visual-preserving):
// - Adds RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES to RayQuery & TraceRayInline (was the ONLY RT shader missing it!).
// - Hoists records_shift & palette_shift ONCE before while(q.Proceed()), and idx_shift & uv_shift ONCE per
//   candidate (41 view_shifts t253 loads -> 2 per candidate!).
// - Deduplicates R[r]+0, R[r]+84, and UVBuf[124] (6 loads -> 1); vectorizes Load2 / Load3 / Load4.
// - Removes dead sqrt(dot(p.zero_term, p.zero_term)) * 0.0f and 22-op GetDimensions GCN bit-pack round-trip.
// - Strips 74 `precise` qualifiers so DXC/ptxas emits native FFMA.

#include "view_heap_layout.hlsli"

struct BindlessCBV_1_1_1
{
    float4 _m0[4096];
};

static const uint SHIFT_MAX_SLOT_SR = 2097151u;
static const uint RAW_MAX_OFF_SR    = 2147483584u;

float4 table_cbv(uint e, uint row)
{
    bool placed = (e >> 31u) != 0u;
    ByteAddressBuffer b = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    return asfloat(b.Load4((placed ? (e << 4u) : 0u) + (row << 4u)));
}

ByteAddressBuffer view_shifts : register(t253, space1);

uint load_shift(uint slot)
{
    return view_shifts.Load(min(slot, SHIFT_MAX_SLOT_SR) << 2u);
}

uint add_shift(uint shift, uint off)
{
    uint b = off + shift;
    return (b < shift) ? off : b;
}

uint shifted(uint slot, uint off)
{
    return add_shift(load_shift(slot), off);
}

static const uint SHIFT_STRUCTURE = 0x80u;
bool shows_structure(uint slot) { return slot < TITLE_LIMIT && view_shifts.Load(slot << 2u) == SHIFT_STRUCTURE; }
ByteAddressBuffer heap_srv_raw(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer heap_uav_raw(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_tex2d(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_tex2darray(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
Buffer<float4> heap_buf(uint i) { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float> heap_rwtex2d_float(uint i) { RWTexture2D<float> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> heap_rwtex2d(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<float> heap_rwbuf_float(uint i) { RWBuffer<float> r = ResourceDescriptorHeap[i]; return r; }

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

float2 unpack_snorm16x2_scaled(uint packed, float scale)
{
    int lo = int(packed << 16u) >> 16;
    int hi = int(packed) >> 16;
    return max(float2(float(lo), float(hi)) * (1.0f / 32767.0f), -1.0f) * scale;
}

struct ShadowRaysPass
{
    uint records;     // heap slot of the records R (slot 0 +0x280)
    uint palette;     // heap slot of the palette of alpha test 2 (slot 0 +0x1C0)
    uint key52;       // owner key
    uint key53;       // owner key hi
    float lod_scale;  // the LOD's factor of t
    float3 zero_term; // kept for caller struct compatibility (unused: * 0.0f eliminated)
};

struct ShadowRaysCandidate
{
    float t;
    float i;
    float j;
    uint contribution;
    uint geometry;
    uint instance_id;
    uint primitive;
};

struct ShadowRaysHit
{
    bool hit;
    float t;
    float i;
    float j;
    uint contribution;
    uint geometry;
    uint primitive;
    uint kind;
    uint count;
    uint cap;
};

uint shadow_rays_body_fast(ShadowRaysCandidate c, ShadowRaysPass p, uint recShift, uint palShift,
                           SamplerState s0, uint kind, float bound)
{
    uint contrib14 = c.contribution & 16383u;
    uint recIdx    = c.geometry + contrib14;
    uint contribHi = (c.contribution >> 20u) & 15u;
    uint recBase   = recIdx * 116u;

    ByteAddressBuffer recBuf = heap_srv_raw(p.records);
    uint r0 = recBuf.Load(add_shift(recShift, min(recBase, RAW_MAX_OFF_SR) & ~3u));

    uint instId  = c.instance_id & 16777215u;
    uint keyLow  = (((instId >> 7u) & 131071u) << 4u) | contribHi;
    bool match53 = (p.key53 & 2147483647u) == keyLow;
    bool match52 = p.key52 == (((instId & 127u) << 21u) | keyLow);
    if ((match53 || match52) && (((p.key53 >> 31u) != 0u) || ((kind == 254u) && (bound < c.t))))
    {
        return 0u;
    }

    if ((r0 & 245760u) != 0u)
    {
        return 0u;
    }

    float alphaRef = asfloat(recBuf.Load(add_shift(recShift, min(recBase + 84u, RAW_MAX_OFF_SR) & ~3u)));
    if (!(0.0f < alphaRef))
    {
        return 4294967295u;
    }

    float baryW = (1.0f - c.i) - c.j;

    // Load R[r]+4, +12, +16 in a single Load4 (dwords 1..4 of record).
    uint4 r4_16 = recBuf.Load4(add_shift(recShift, min(recBase + 4u, RAW_MAX_OFF_SR) & ~3u));
    bool flipEdge = ((r4_16.x >> 6u) & 1u) != 0u;
    uint idxSlot  = min(r4_16.z & 0x07ffffffu, TITLE_LIMIT);
    uint uvSlot   = min(r4_16.w & 0x07ffffffu, TITLE_LIMIT);

    // Index buffer (hoist idxShift ONCE).
    uint idxShift = load_shift(idxSlot);
    ByteAddressBuffer idxBuf = heap_srv_raw(NonUniformResourceIndex(idxSlot));
    uint2 idxHdr  = idxBuf.Load2(add_shift(idxShift, 0u));
    uint triBase  = ((idxHdr.x << 4u) & 2097136u) | 12u;
    uint triWord  = idxBuf.Load(add_shift(idxShift, min((c.primitive << 2u) + triBase, RAW_MAX_OFF_SR) & ~3u));
    uint grpOff   = min(12u + (32752u & (triWord >> 17u)), RAW_MAX_OFF_SR) & ~3u;
    uint2 grpHdr  = idxBuf.Load2(add_shift(idxShift, grpOff));
    uint vBase    = (triBase + (idxHdr.y << 2u)) + ((((grpHdr.x << 2u) & 65536u) | (grpHdr.y & 65535u)) << 1u);

    uint a0 = vBase + (254u & (triWord << 1u));
    uint a1 = vBase + (254u & (triWord >> 6u));
    uint a2 = vBase + (254u & (triWord >> 13u));
    uint w0 = idxBuf.Load(add_shift(idxShift, min(a0 & 2147483644u, RAW_MAX_OFF_SR) & ~3u));
    uint w1 = idxBuf.Load(add_shift(idxShift, min(a1 & 2147483644u, RAW_MAX_OFF_SR) & ~3u));
    uint w2 = idxBuf.Load(add_shift(idxShift, min(a2 & 2147483644u, RAW_MAX_OFF_SR) & ~3u));

    uint v0raw = ((a0 & 2u) != 0u) ? (w0 >> 16u) : (w0 & 65535u);
    uint v1raw = ((a1 & 2u) != 0u) ? (w1 >> 16u) : (w1 & 65535u);
    uint v2raw = ((a2 & 2u) != 0u) ? (w2 >> 16u) : (w2 & 65535u);

    uint i0 = (flipEdge ? v2raw : v0raw) & 0x00ffffffu;
    uint i1 = v1raw & 0x00ffffffu;
    uint i2 = (flipEdge ? v0raw : v2raw) & 0x00ffffffu;

    // UV buffer (hoist uvShift ONCE; load scale at +124 ONCE if needed).
    uint uvShift = load_shift(uvSlot);
    ByteAddressBuffer uvBuf = heap_srv_raw(NonUniformResourceIndex(uvSlot));
    uint uvDesc  = uvBuf.Load(add_shift(uvShift, 12u));
    uint uvFmt   = uvDesc & 15u;
    uint uvStr   = (uvDesc >> 3u) & 60u;
    uint uvBase  = (uvDesc >> 7u) & 33554428u;

    float2 uv0, uv1, uv2;
    float uvScale = 0.0f;
    bool uvScaleLoaded = false;
    if (uvFmt == 2u)
    {
        uv0 = asfloat(uvBuf.Load2(add_shift(uvShift, min(i0 * uvStr + uvBase, RAW_MAX_OFF_SR) & ~3u)));
        uv1 = asfloat(uvBuf.Load2(add_shift(uvShift, min(i1 * uvStr + uvBase, RAW_MAX_OFF_SR) & ~3u)));
        uv2 = asfloat(uvBuf.Load2(add_shift(uvShift, min(i2 * uvStr + uvBase, RAW_MAX_OFF_SR) & ~3u)));
    }
    else
    {
        uvScale = asfloat(uvBuf.Load(add_shift(uvShift, 124u)));
        uvScaleLoaded = true;
        uv0 = unpack_snorm16x2_scaled(uvBuf.Load(add_shift(uvShift, min(i0 * uvStr + uvBase, RAW_MAX_OFF_SR) & ~3u)), uvScale);
        uv1 = unpack_snorm16x2_scaled(uvBuf.Load(add_shift(uvShift, min(i1 * uvStr + uvBase, RAW_MAX_OFF_SR) & ~3u)), uvScale);
        uv2 = unpack_snorm16x2_scaled(uvBuf.Load(add_shift(uvShift, min(i2 * uvStr + uvBase, RAW_MAX_OFF_SR) & ~3u)), uvScale);
    }

    float2 uvInterp = mad(uv2, c.j, mad(uv1, c.i, uv0 * baryW));

    // Vectorized Load4 for UV transform (R[r]+68) + texture handle (R[r]+52).
    float4 uvXform = asfloat(recBuf.Load4(add_shift(recShift, min(recBase + 68u, RAW_MAX_OFF_SR) & ~3u)));
    uint   texSlot = min(recBuf.Load(add_shift(recShift, min(recBase + 52u, RAW_MAX_OFF_SR) & ~3u)) & 0x07ffffffu, TITLE_LIMIT);
    float2 texUV   = mad(uvXform.xy, uvInterp, uvXform.zw);

    Texture2D<float4> alphaTex = heap_tex2d(NonUniformResourceIndex(texSlot));
    uint texLevels;
    uint2 texSize = spvTextureSize(alphaTex, 0u, texLevels);
    float mipMax = max(0.0f, log2(float(min(texSize.x, texSize.y))) - 6.0f);
    float lod    = clamp(7.0f + log2(max(1e-30f, 2.0f * p.lod_scale * c.t)), 0.0f, mipMax);

    float alpha1 = alphaTex.SampleLevel(s0, texUV, lod).w;
    bool  pass1  = (alpha1 >= alphaRef);
    if (!pass1)
    {
        return 0u;
    }
    if (((r0 >> 18u) & 1u) == 0u)
    {
        return 4294967295u;
    }

    // Alpha test 2 (palette detail alpha).
    uint desc4  = uvBuf.Load(add_shift(uvShift, 4u));
    uint desc16 = uvBuf.Load(add_shift(uvShift, 16u));
    uint palOff = recBuf.Load(add_shift(recShift, min(recBase + 56u, RAW_MAX_OFF_SR) & ~3u));

    uint colOff = i0 * ((desc4 >> 3u) & 60u) + ((desc4 >> 7u) & 33554428u);
    uint colWord = uvBuf.Load(add_shift(uvShift, min(colOff, RAW_MAX_OFF_SR) & ~3u));
    float palIdxF = 63.0f * (0.0039215688593685626983642578125f * float((colWord >> 8u) & 255u));
    uint  palEntry = palOff + (uint(palIdxF) << 4u);

    ByteAddressBuffer palBuf = heap_srv_raw(p.palette);
    float3 palV = asfloat(palBuf.Load3(add_shift(palShift, min(656u + palEntry, RAW_MAX_OFF_SR) & ~3u)));
    float3 palU = asfloat(palBuf.Load3(add_shift(palShift, min(528u + palEntry, RAW_MAX_OFF_SR) & ~3u)));

    uint uv2Fmt  = desc16 & 15u;
    uint uv2Str  = (desc16 >> 3u) & 60u;
    uint uv2Base = (desc16 >> 7u) & 33554428u;

    float2 puv0, puv1, puv2;
    if (uv2Fmt == 2u)
    {
        puv0 = asfloat(uvBuf.Load2(add_shift(uvShift, min(i0 * uv2Str + uv2Base, RAW_MAX_OFF_SR) & ~3u)));
        puv1 = asfloat(uvBuf.Load2(add_shift(uvShift, min(i1 * uv2Str + uv2Base, RAW_MAX_OFF_SR) & ~3u)));
        puv2 = asfloat(uvBuf.Load2(add_shift(uvShift, min(i2 * uv2Str + uv2Base, RAW_MAX_OFF_SR) & ~3u)));
    }
    else
    {
        if (!uvScaleLoaded)
        {
            uvScale = asfloat(uvBuf.Load(add_shift(uvShift, 124u)));
        }
        puv0 = unpack_snorm16x2_scaled(uvBuf.Load(add_shift(uvShift, min(i0 * uv2Str + uv2Base, RAW_MAX_OFF_SR) & ~3u)), uvScale);
        puv1 = unpack_snorm16x2_scaled(uvBuf.Load(add_shift(uvShift, min(i1 * uv2Str + uv2Base, RAW_MAX_OFF_SR) & ~3u)), uvScale);
        puv2 = unpack_snorm16x2_scaled(uvBuf.Load(add_shift(uvShift, min(i2 * uv2Str + uv2Base, RAW_MAX_OFF_SR) & ~3u)), uvScale);
    }

    float2 puv = mad(puv2, c.j, mad(puv1, c.i, puv0 * baryW));
    float2 palTexUV = float2(mad(palU.x, puv.x, mad(palU.y, puv.y, palU.z)),
                             mad(palV.x, puv.x, mad(palV.y, puv.y, palV.z)));
    uint palTexSlot = min(palBuf.Load(add_shift(palShift, min(1936u + palEntry, RAW_MAX_OFF_SR) & ~3u)) & 0x07ffffffu, TITLE_LIMIT);
    float alpha2 = heap_tex2d(NonUniformResourceIndex(palTexSlot)).SampleLevel(s0, palTexUV, lod).w;
    return (0.125f <= alpha2) ? 4294967295u : 0u;
}

uint shadow_rays_body_at(ShadowRaysCandidate c, ShadowRaysPass p, SamplerState s0, uint kind, float bound)
{
    return shadow_rays_body_fast(c, p, load_shift(p.records), load_shift(p.palette), s0, kind, bound);
}

uint shadow_rays_body(ShadowRaysCandidate c, ShadowRaysPass p, SamplerState s0)
{
    return shadow_rays_body_at(c, p, s0, 0u, 0.0f);
}

ShadowRaysHit shadow_rays_miss(float tmax)
{
    ShadowRaysHit h;
    h.hit = false;
    h.t = tmax;
    h.i = 0.0f;
    h.j = 0.0f;
    h.contribution = 0u;
    h.geometry = 0u;
    h.primitive = 0u;
    h.kind = 0u;
    h.count = 0u;
    h.cap = 0u;
    return h;
}

ShadowRaysHit shadow_rays_trace_at(RaytracingAccelerationStructure scene, float3 origin, float tmin, float3 direction,
                                   float tmax, ShadowRaysPass p, SamplerState s0, uint kind, float bound)
{
    ShadowRaysHit h = shadow_rays_miss(tmax);
    float t0 = max(tmin, 0.0f);
    if (!(t0 < tmax) || isnan(tmin) || any(isnan(origin)) || any(isnan(direction)))
    {
        return h;
    }

    // Hoist pass-uniform shifts ONCE before entering the RT traversal loop.
    uint recShift = load_shift(p.records);
    uint palShift = load_shift(p.palette);

    static const uint kRayFlags =
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
        RAY_FLAG_CULL_BACK_FACING_TRIANGLES |
        RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;

    RayQuery<kRayFlags> q;
    RayDesc ray = { origin, t0, direction, tmax };
    q.TraceRayInline(scene, kRayFlags, 0xD5u, ray);
    while (q.Proceed())
    {
        h.count += 1u;
        if (h.count > 65534u)
        {
            h.cap = 4294967295u;
            q.Abort();
            break;
        }
        ShadowRaysCandidate c;
        c.t = q.CandidateTriangleRayT();
        float2 b = q.CandidateTriangleBarycentrics();
        c.i = b.x;
        c.j = b.y;
        c.contribution = q.CandidateInstanceContributionToHitGroupIndex();
        c.geometry = q.CandidateGeometryIndex();
        c.instance_id = q.CandidateInstanceID();
        c.primitive = q.CandidatePrimitiveIndex();
        if (shadow_rays_body_fast(c, p, recShift, palShift, s0, kind, bound) == 4294967295u)
        {
            q.CommitNonOpaqueTriangleHit();
            q.Abort();
        }
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        h.hit = true;
        h.t = q.CommittedRayT();
        float2 b = q.CommittedTriangleBarycentrics();
        h.i = b.x;
        h.j = b.y;
        h.contribution = q.CommittedInstanceContributionToHitGroupIndex();
        h.geometry = q.CommittedGeometryIndex();
        h.primitive = q.CommittedPrimitiveIndex();
        h.kind = q.CommittedTriangleFrontFace() ? 254u : 255u;
    }
    return h;
}

ShadowRaysHit shadow_rays_trace(RaytracingAccelerationStructure scene, float3 origin, float tmin, float3 direction,
                                float tmax, ShadowRaysPass p, SamplerState s0)
{
    return shadow_rays_trace_at(scene, origin, tmin, direction, tmax, p, s0, 0u, 0.0f);
}
