// RIFE v4.25-lite DP4a — Zero-Chunk Wide 3x3 Stride=1 Conv (inG = 17..48: block0=192ch, block1=128ch, block2=96ch)
//   - [numthreads(8, 8, 1)], 1 output pixel/thread -> 10x10 = 100 halo pixels!
//   - gsTile[100 * 49] = 19,600 bytes <= 32 KB -> ALL 96/128/192 channels loaded ONCE with ZERO chunking!
//   - Only 4 int accumulators per thread -> max SM occupancy & ZERO register spilling!

cbuffer RifeConvCB : register(b0)
{
    uint  gW;
    uint  gH;
    uint  gInW;
    uint  gInH;
    uint  gInGroups;    // <= 48
    uint  gOutGroups;
    uint  gFlags;       // bit0: linear out, bit2: fused residual (+ gIn * gResScale)
    uint  gWeight4Off;
    uint  gSbOff;
    float gOutInvScale;
    float gResScale;
    uint  gOgPerSlice;
};

StructuredBuffer<uint>   gIn      : register(t0);
StructuredBuffer<uint4>  gWeight4 : register(t1);
StructuredBuffer<float2> gSB      : register(t2);
RWStructuredBuffer<uint> gOut     : register(u0);

static const uint kHaloW   = 10u;
static const uint kHaloN   = 100u;
static const uint kStrideS = 49u;             // odd >= 48 -> bank-conflict-free!

groupshared uint gsTile[kHaloN * kStrideS];   // 19,600 bytes

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int4 unpack_i8x4(uint p)
{
    return int4((int)(p << 24) >> 24, (int)(p << 16) >> 24, (int)(p << 8) >> 24, (int)(p) >> 24);
}

int q8_lrelu(float v, float invS, bool linearOut)
{
    if (!linearOut && v < 0.0f) v *= 0.2f;
    return clamp((int)round(v * invS), -127, 127);
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint inG       = gInGroups;
    const uint outG      = gOutGroups;
    const bool linearOut = (gFlags & 1u) != 0u;
    const bool useRes    = (gFlags & 4u) != 0u;
    const uint tid       = gtid.y * 8u + gtid.x;

    const int baseX = (int)(gid.x * 8u) - 1;
    const int baseY = (int)(gid.y * 8u) - 1;

    for (uint idx = tid; idx < kHaloN; idx += 64u)
    {
        const int ix = baseX + (int)(idx % kHaloW);
        const int iy = baseY + (int)(idx / kHaloW);
        const bool valid = (ix >= 0 && ix < (int)gInW && iy >= 0 && iy < (int)gInH);
        const uint srcBase = valid ? (((uint)iy * gInW + (uint)ix) * inG) : 0u;
        const uint dstBase = idx * kStrideS;
        for (uint cg = 0u; cg < inG; ++cg)
            gsTile[dstBase + cg] = valid ? gIn[srcBase + cg] : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint ox = gid.x * 8u + gtid.x;
    const uint oy = gid.y * 8u + gtid.y;
    if (ox >= gW || oy >= gH) return;

    const uint r0 = gtid.y * kHaloW + gtid.x;
    const uint r1 = r0 + kHaloW;
    const uint r2 = r1 + kHaloW;
    const uint wStrideOG = 9u * inG;
    const uint slice = (gOgPerSlice > 0u) ? gOgPerSlice : outG;
    const uint ogBeg = gid.z * slice;
    const uint ogEnd = min(outG, ogBeg + slice);
    const uint ob = (oy * gW + ox) * outG;

    for (uint og = ogBeg; og < ogEnd; ++og)
    {
        const uint oc0 = og * 4u;
        const uint wb  = gWeight4Off + og * wStrideOG;
        int a0 = 0, a1 = 0, a2 = 0, a3 = 0;

        for (uint cg = 0u; cg < inG; ++cg)
        {
            #define TAPW(KIDX, POS) { \
                const uint  xv = gsTile[(POS) * kStrideS + cg]; \
                const uint4 w  = gWeight4[wb + (KIDX) * inG + cg]; \
                a0 = dot4add_i8packed(xv, w.x, a0); \
                a1 = dot4add_i8packed(xv, w.y, a1); \
                a2 = dot4add_i8packed(xv, w.z, a2); \
                a3 = dot4add_i8packed(xv, w.w, a3); \
            }
            TAPW(0u, r0 + 0u) TAPW(1u, r0 + 1u) TAPW(2u, r0 + 2u)
            TAPW(3u, r1 + 0u) TAPW(4u, r1 + 1u) TAPW(5u, r1 + 2u)
            TAPW(6u, r2 + 0u) TAPW(7u, r2 + 1u) TAPW(8u, r2 + 2u)
            #undef TAPW
        }

        const float2 sb0 = gSB[gSbOff + oc0 + 0u];
        const float2 sb1 = gSB[gSbOff + oc0 + 1u];
        const float2 sb2 = gSB[gSbOff + oc0 + 2u];
        const float2 sb3 = gSB[gSbOff + oc0 + 3u];
        float v0 = (float)a0 * sb0.x + sb0.y;
        float v1 = (float)a1 * sb1.x + sb1.y;
        float v2 = (float)a2 * sb2.x + sb2.y;
        float v3 = (float)a3 * sb3.x + sb3.y;
        if (useRes)
        {
            const int4 rv = unpack_i8x4(gIn[ob + og]);
            v0 += rv.x * gResScale; v1 += rv.y * gResScale; v2 += rv.z * gResScale; v3 += rv.w * gResScale;
        }
        gOut[ob + og] = pack_i8x4(
            q8_lrelu(v0, gOutInvScale, linearOut),
            q8_lrelu(v1, gOutInvScale, linearOut),
            q8_lrelu(v2, gOutInvScale, linearOut),
            q8_lrelu(v3, gOutInvScale, linearOut));
    }
}
