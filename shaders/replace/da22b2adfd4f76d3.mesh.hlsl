// da22b2adfd4f76d3, mesh: MS_VS_TransformLit_a21df8c7 (paired with PS_TexturedDeferred).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (16 dwords, universal #2811 USER_ZERO via ud[0].x):
//     u2.y = tab1, u3.y = meshletParam (bit 28: indirect meshlet list)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - t3,   space1: vertex buffer raw SRV
// - ResourceDescriptorHeap: meshlet buffer (tab1+3), raw SRVs (tab1+5,6),
//   CBVs (tab1+8,9), indirect Buffer<float4> (meshletParam & 1023)
//
// Optimizations vs translated DXIL (15,457 B, ~1,084 IR insts):
// - Exact SetMeshOutputCounts(vertCount, primCount) with zero pre-cull overhead
// - Early primitive emit and early return for inactive vertex lanes
// - Native sincos() in place of software GCN range reduction
// - Vectorized matrix / vertex-header loads and clean TBN / clip math

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);
ByteAddressBuffer t_vb     : register(t3,   space1);

#include "view_heap_layout.hlsli"

static const uint  SHIFT_MAX_SLOT = 2097151u;
static const uint  RAW_MAX_OFFSET = 2147483584u;
static const float INV_255        = 0.003921568859368563f;
static const float INV_32767      = 3.0518509447574615e-05f;
static const float INV_15         = 0.06666667014360428f;

uint table_word(uint tabBase, uint slotIdx)
{
    return t_tables.Load(tabBase + (slotIdx << 2u));
}

ByteAddressBuffer open_raw(uint tabBase, uint slotIdx, out uint baseOff)
{
    uint w = table_word(tabBase, slotIdx);
    bool hi = (w >> 31u) != 0u;
    baseOff = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    return ResourceDescriptorHeap[min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
}

ByteAddressBuffer open_cbv(uint tabBase, uint slotIdx, out uint baseOff)
{
    uint w = table_word(tabBase, slotIdx);
    bool hi = (w >> 31u) != 0u;
    baseOff = hi ? (w << 4u) : 0u;
    return ResourceDescriptorHeap[min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
}

uint vb_addr(uint desc, uint idx)
{
    return ((desc >> 3u) & 60u) * idx + ((desc >> 7u) & 33554428u);
}

float4 unpack_unorm8x4(uint p)
{
    return float4(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u, p >> 24u) * INV_255;
}

float2 load_uv(uint desc, uint idx, float uvScale)
{
    uint addr = vb_addr(desc, idx);
    if ((desc & 15u) == 2u)
    {
        return asfloat(t_vb.Load2(addr));
    }
    uint p = t_vb.Load(addr);
    int sx = (int)(p << 16u) >> 16;
    int sy = (int)p >> 16;
    return float2(max((float)sx * INV_32767, -1.0f), max((float)sy * INV_32767, -1.0f)) * uvScale;
}

float3 oct_decode(float ox, float oy)
{
    float oz = 1.0f - abs(ox) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    float invL = rsqrt(mad(oz, oz, mad(nx, nx, ny * ny)));
    return float3(
        (nx == 0.0f) ? 0.0f : nx * invL,
        (ny == 0.0f) ? 0.0f : ny * invL,
        (oz == 0.0f) ? 0.0f : oz * invL);
}

struct VertexOut
{
    float4 pos      : SV_Position;
    float4 clipDist : SV_ClipDistance0;
    float4 col0     : COLOR0;
    float4 col1     : COLOR1;
    float4 col2     : COLOR2;
    float  col3     : COLOR3;
    float2 tc1      : TEXCOORD1;
    float  tc15     : TEXCOORD15;
    float4 tc0      : TEXCOORD0;
    float3 tc2      : TEXCOORD2;
    float  tc16     : TEXCOORD16;
    float3 tc3      : TEXCOORD3;
    float3 tc4      : TEXCOORD4;
    float3 tc5      : TEXCOORD5;
    float3 tc6      : TEXCOORD6;
    float3 tc7      : TEXCOORD7;
    float3 tc8      : TEXCOORD8;
    float2 tc10     : TEXCOORD10;
    float4 tc14     : TEXCOORD14;
};

[OutputTopology("triangle")]
[numthreads(128, 1, 1)]
void main(
    uint tid : SV_GroupIndex,
    uint3 groupId : SV_GroupID,
    out vertices VertexOut verts[128],
    out indices uint3 tris[128])
{
    const uint  z            = ud[0].x;
    const uint4 u2           = ud[2u + z];
    const uint4 u3           = ud[3u + z];
    const uint  tab1         = (u2.y >> 5u) << 2u;
    const uint  meshletParam = u3.y;

    uint meshBase;
    ByteAddressBuffer bufMesh = open_raw(tab1, 3u, meshBase);

    const uint g = groupId.x & 33554431u;
    uint meshletIdx;
    if ((meshletParam & 0x10000000u) != 0u)
    {
        Buffer<float4> indBuf = ResourceDescriptorHeap[min(meshletParam & 1023u, NULL_SLOT)];
        uint indAddr = ((meshletParam >> 6u) & 2097136u) + g;
        meshletIdx = WaveReadLaneFirst(asuint(indBuf[indAddr].x)) & 65535u;
    }
    else
    {
        uint count = bufMesh.Load(meshBase) & 131071u;
        meshletIdx = (g < count) ? g : 0u;
    }

    const uint2 hdr0  = bufMesh.Load2(meshBase);
    const uint2 mInfo = bufMesh.Load2(min(meshBase + ((meshletIdx << 4u) | 12u), RAW_MAX_OFFSET));

    const uint vertCount   = (mInfo.x & 127u) + 1u;
    const uint primCount   = ((mInfo.x >> 7u) & 127u) + 1u;
    const uint primOffBase = ((hdr0.x << 4u) & 2097136u) | 12u;
    const uint primStart   = ((mInfo.x << 1u) & 65536u) | (mInfo.y >> 16u);
    const uint vertStart   = ((mInfo.x << 2u) & 65536u) | (mInfo.y & 65535u);

    const bool bad = (vertCount == 0u || primCount == 0u || vertCount > 128u || primCount > 128u);
    SetMeshOutputCounts(bad ? 1u : vertCount, bad ? 1u : primCount);
    if (bad)
    {
        if (tid == 0u)
        {
            tris[0]  = uint3(0u, 0u, 0u);
            verts[0] = (VertexOut)0;
        }
        return;
    }

    if (tid < primCount)
    {
        uint pAddr = min(meshBase + primOffBase + ((primStart + tid) << 2u), RAW_MAX_OFFSET);
        uint rawP  = bufMesh.Load(pAddr);
        uint i0    = rawP & 127u;
        uint i1    = (rawP >> 7u) & 127u;
        uint i2    = (rawP >> 14u) & 127u;
        bool cull  = (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount);
        tris[tid]  = cull ? uint3(0u, 0u, 0u) : uint3(i0, i1, i2);
    }

    if (tid >= vertCount)
    {
        return;
    }

    const uint vIdxOff  = primOffBase + (hdr0.y << 2u) + (vertStart << 1u) + (tid << 1u);
    const uint vIdxWord = bufMesh.Load(min(meshBase + (vIdxOff & 2147483644u), RAW_MAX_OFFSET));
    const uint vIdx     = ((vIdxOff & 2u) != 0u) ? (vIdxWord >> 16u) : (vIdxWord & 65535u);

    const uint4  vb0   = t_vb.Load4(0u);
    const uint   vb16  = t_vb.Load(16u);
    const uint4  vb44  = t_vb.Load4(44u);
    const uint4  vb96u = t_vb.Load4(96u);
    const float4 vb112 = asfloat(t_vb.Load4(112u));

    const float3 posBias  = asfloat(vb96u.xyz);
    const uint   swizMode = vb96u.w;
    const float  uvScale  = vb112.w;

    // Position unpack + axis swizzle.
    const uint2 pw = t_vb.Load2(vb_addr(vb0.x, vIdx));
    const uint  px = pw.x >> 8u;
    const uint  py = (pw.x & 255u) | ((pw.y & 255u) << 8u) | (((pw.y >> 8u) & 255u) << 16u);
    const uint  pz = pw.y >> 16u;
    const float fx = mad((float)px, vb112.x, posBias.x);
    const float fy = mad((float)py, vb112.y, posBias.y);
    const float fz = mad((float)pz, vb112.z, posBias.z);

    float pRow2, pRow1, pRow0;
    if (swizMode == 0u)
    {
        pRow2 = fx; pRow1 = fy; pRow0 = fz;
    }
    else if (swizMode == 1u)
    {
        pRow2 = fx; pRow1 = fz; pRow0 = fy;
    }
    else
    {
        pRow2 = fz; pRow1 = fy; pRow0 = fx;
    }

    // Normal & tangent unpack.
    const uint  packedNT = t_vb.Load(vb_addr(vb0.z, vIdx));
    const float bSign    = (((packedNT >> 30u) & 1u) != 0u) ? -1.0f : 1.0f;

    float3 N, T;
    if (asint(packedNT) < 0)
    {
        float ox = mad(0.0019550342112779617f, (float)(packedNT & 1023u), -1.0f);
        float oy = mad(0.0019550342112779617f, (float)((packedNT >> 10u) & 1023u), -1.0f);
        N = oct_decode(ox, oy);

        float ang = mad((float)((packedNT >> 20u) & 1023u), 0.006141921505331993f, -3.1415927410125732f);
        float sA, cA;
        sincos(ang, sA, cA);

        float sgn  = (N.z >= 0.0f) ? 1.0f : -1.0f;
        float invA = rcp(N.z + sgn);
        float t1   = (N.y == 0.0f) ? 0.0f : (N.y * invA);
        float t2   = (N.x == 0.0f) ? 0.0f : (N.x * invA);

        float bx = mad(t2, sgn * N.x, -1.0f);
        float by = sgn * (t1 * N.x);
        float bz = sgn * N.x;
        float tx = -(t1 * N.x);
        float ty = -mad(t1, N.y, -sgn);
        float tz = -N.y;
        T = float3(mad(bx, cA, tx * sA), mad(by, cA, ty * sA), mad(bz, cA, tz * sA));
    }
    else
    {
        float nox = mad(0.007843137718737125f, (float)(packedNT & 255u), -1.0f);
        float noy = mad(0.007843137718737125f, (float)((packedNT >> 8u) & 255u), -1.0f);
        float tox = mad(0.015748031437397003f, (float)((packedNT >> 16u) & 127u), -1.0f);
        float toy = mad(0.015748031437397003f, (float)((packedNT >> 23u) & 127u), -1.0f);
        N = oct_decode(nox, noy);
        T = oct_decode(tox, toy);
    }

    // Vertex colors & UVs.
    float4 col0;
    if ((vb0.y & 15u) == 6u)
    {
        col0 = unpack_unorm8x4(t_vb.Load(vb_addr(vb0.y, vIdx)));
    }
    else
    {
        col0 = asfloat(t_vb.Load4(vb_addr(vb0.y, vIdx)));
    }
    const float4 col1 = unpack_unorm8x4(t_vb.Load(vb_addr(vb44.y, vIdx)));
    const float4 col2Raw = unpack_unorm8x4(t_vb.Load(vb_addr(vb44.z, vIdx)));

    const float2 uv0 = load_uv(vb0.w,  vIdx, uvScale);
    const float2 uv1 = load_uv(vb16,   vIdx, uvScale);
    const float2 uv2 = load_uv(vb44.w, vIdx, uvScale);

    const uint   p44   = t_vb.Load(vb_addr(vb44.x, vIdx));
    const float3 locA  = mad(float3(p44 & 1023u, (p44 >> 10u) & 1023u, (p44 >> 20u) & 1023u) * 0.0009775171056389809f, 2.0f, -1.0f);
    const float  signA = mad((float)(p44 >> 30u) * 0.3333333432674408f, 2.0f, -1.0f);

    const float c2z255  = round(255.0f * col2Raw.z);
    const float rowTile = floor(c2z255 * 0.0625f);
    const float colTile = mad(-16.0f, rowTile, c2z255);

    // Load per-draw & camera transforms.
    uint base5, base6, base8, base9;
    ByteAddressBuffer buf5 = open_raw(tab1, 5u, base5);
    ByteAddressBuffer buf6 = open_raw(tab1, 6u, base6);
    ByteAddressBuffer cb8  = open_cbv(tab1, 8u, base8);
    ByteAddressBuffer cb9  = open_cbv(tab1, 9u, base9);

    const float2 s5        = asfloat(buf5.Load2(base5 + 68u));
    const float4 clipPlane = asfloat(cb9.Load4(base9));

    const float3 W0  = asfloat(buf6.Load3(base6 + 0u));
    const float3 W1  = asfloat(buf6.Load3(base6 + 16u));
    const float3 W2  = asfloat(buf6.Load3(base6 + 32u));
    const float3 W3  = asfloat(buf6.Load3(base6 + 48u));
    const float3 PW0 = asfloat(buf6.Load3(base6 + 64u));
    const float3 PW1 = asfloat(buf6.Load3(base6 + 80u));
    const float3 PW2 = asfloat(buf6.Load3(base6 + 96u));
    const float3 PW3 = asfloat(buf6.Load3(base6 + 112u));

    const float4 VP0  = asfloat(cb8.Load4(base8 + 352u));
    const float4 VP1  = asfloat(cb8.Load4(base8 + 368u));
    const float4 VP2  = asfloat(cb8.Load4(base8 + 384u));
    const float4 VP3  = asfloat(cb8.Load4(base8 + 400u));
    const float4 PVP0 = asfloat(cb8.Load4(base8 + 416u));
    const float4 PVP1 = asfloat(cb8.Load4(base8 + 432u));
    const float4 PVP2 = asfloat(cb8.Load4(base8 + 448u));
    const float4 PVP3 = asfloat(cb8.Load4(base8 + 464u));

    const float3 wPos     = W3  + mad(W2,  pRow2, mad(W1,  pRow1, W0  * pRow0));
    const float3 prevWPos = mad(PW2, pRow2, mad(PW1, pRow1, mad(PW0, pRow0, PW3)));

    const float4 clipPos  = VP3  + mad(VP2,  wPos.z,     mad(VP1,  wPos.y,     VP0  * wPos.x));
    const float4 prevClip = PVP3 + mad(PVP2, prevWPos.z, mad(PVP1, prevWPos.y, PVP0 * prevWPos.x));

    const float3 wN = mad(W2, N.z, mad(W1, N.y, W0 * N.x));
    const float3 wT = mad(W2, T.z, mad(W1, T.y, W0 * T.x));
    const float3 wB = cross(wT, wN) * bSign;

    const float3 wA = mad(W2, locA.z, mad(W1, locA.y, W0 * locA.x));
    const float3 wC = cross(wA, wN) * signA;

    const float  distSq  = dot(wPos, wPos);
    const float  dist    = sqrt(distSq);
    const float  invDist = rsqrt(distSq);
    const float3 wDir    = float3(
        (wPos.x == 0.0f) ? 0.0f : wPos.x * invDist,
        (wPos.y == 0.0f) ? 0.0f : wPos.y * invDist,
        (wPos.z == 0.0f) ? 0.0f : wPos.z * invDist);
    const float dSub3    = dist - 3.0f;
    const float dRamp    = saturate(dSub3 * INV_15);
    const float dInvRamp = saturate(mad(dSub3, -INV_15, 1.0f));

    VertexOut o;
    o.pos      = clipPos;
    o.clipDist = float4(dot(clipPlane, clipPos), 0.0f, 0.0f, 0.0f);
    o.col0     = col0;
    o.col1     = col1;
    o.col2     = float4(col2Raw.x, col2Raw.y, colTile * INV_15, col2Raw.w);
    o.col3     = rowTile * INV_15;
    o.tc1      = uv2;
    o.tc15     = dInvRamp * (1.0f - col2Raw.x);
    o.tc0      = float4(uv0, uv1);
    o.tc2      = wN;
    o.tc16     = mad(0.20000000298023224f, abs(dot(wDir, wDir)), 0.800000011920929f * dRamp);
    o.tc3      = wPos;
    o.tc4      = wT;
    o.tc5      = wB;
    o.tc6      = wA;
    o.tc7      = wC;
    o.tc8      = float3(dot(wT, wPos), dot(wB, wPos), dot(wN, wPos));
    o.tc10     = float2(dot(wA, wPos), dot(wC, wPos));
    o.tc14     = float4(s5.x * (prevClip.x * 0.5f), s5.y * (-0.5f * prevClip.y), prevClip.z, prevClip.w);
    verts[tid] = o;
}
