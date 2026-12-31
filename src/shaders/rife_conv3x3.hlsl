// RIFE v4.25-lite DP4a — Fast Single-Chunk QUAD_2X2 3x3 Stride=1 Conv (inG <= 16: encode.cnn1/2, block3, block4)
// Specialized zero-branch kernel: 18x18 halo loaded ONCE, LDG.E.128 uint4 weights, ZERO register spilling!

cbuffer RifeConvCB : register(b0)
{
    uint  gW;
    uint  gH;
    uint  gInW;
    uint  gInH;
    uint  gInGroups;    // <= 16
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

static const uint kHaloW   = 18u;
static const uint kHaloH   = 18u;
static const uint kHaloN   = kHaloW * kHaloH; // 324
static const uint kStrideS = 17u;             // odd = bank-conflict-free!

groupshared uint gsTile[kHaloN * kStrideS];   // 22,032 bytes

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

    const int baseX = (int)(gid.x * 16u) - 1;
    const int baseY = (int)(gid.y * 16u) - 1;

    for (uint idx = tid; idx < kHaloN; idx += 64u)
    {
        const uint tx = idx % kHaloW;
        const uint ty = idx / kHaloW;
        const int ix = baseX + (int)tx;
        const int iy = baseY + (int)ty;
        const bool valid = (ix >= 0 && ix < (int)gInW && iy >= 0 && iy < (int)gInH);
        const uint srcBase = valid ? (((uint)iy * gInW + (uint)ix) * inG) : 0u;
        const uint dstBase = idx * kStrideS;
        for (uint cg = 0u; cg < inG; ++cg)
            gsTile[dstBase + cg] = valid ? gIn[srcBase + cg] : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint ox0 = gid.x * 16u + gtid.x * 2u;
    const uint oy0 = gid.y * 16u + gtid.y * 2u;
    if (ox0 >= gW || oy0 >= gH) return;

    const bool vX1 = (ox0 + 1u) < gW;
    const bool vY1 = (oy0 + 1u) < gH;
    const uint r0 = (gtid.y * 2u + 0u) * kHaloW + gtid.x * 2u;
    const uint r1 = r0 + kHaloW;
    const uint r2 = r1 + kHaloW;
    const uint r3 = r2 + kHaloW;

    const uint wStrideOG = 9u * inG;
    const uint slice = (gOgPerSlice > 0u) ? gOgPerSlice : outG;
    const uint ogBeg = gid.z * slice;
    const uint ogEnd = min(outG, ogBeg + slice);

    const uint ob00 = (oy0 * gW + ox0) * outG;
    const uint ob10 = ob00 + outG;
    const uint ob01 = ((oy0 + 1u) * gW + ox0) * outG;
    const uint ob11 = ob01 + outG;

    for (uint og = ogBeg; og < ogEnd; ++og)
    {
        const uint oc0 = og * 4u;
        const uint wb  = gWeight4Off + og * wStrideOG;
        int a00_0 = 0, a00_1 = 0, a00_2 = 0, a00_3 = 0;
        int a10_0 = 0, a10_1 = 0, a10_2 = 0, a10_3 = 0;
        int a01_0 = 0, a01_1 = 0, a01_2 = 0, a01_3 = 0;
        int a11_0 = 0, a11_1 = 0, a11_2 = 0, a11_3 = 0;

        for (uint cg = 0u; cg < inG; ++cg)
        {
            const uint p00 = gsTile[(r0 + 0u) * kStrideS + cg], p01 = gsTile[(r0 + 1u) * kStrideS + cg], p02 = gsTile[(r0 + 2u) * kStrideS + cg], p03 = gsTile[(r0 + 3u) * kStrideS + cg];
            const uint p10 = gsTile[(r1 + 0u) * kStrideS + cg], p11 = gsTile[(r1 + 1u) * kStrideS + cg], p12 = gsTile[(r1 + 2u) * kStrideS + cg], p13 = gsTile[(r1 + 3u) * kStrideS + cg];
            const uint p20 = gsTile[(r2 + 0u) * kStrideS + cg], p21 = gsTile[(r2 + 1u) * kStrideS + cg], p22 = gsTile[(r2 + 2u) * kStrideS + cg], p23 = gsTile[(r2 + 3u) * kStrideS + cg];
            const uint p30 = gsTile[(r3 + 0u) * kStrideS + cg], p31 = gsTile[(r3 + 1u) * kStrideS + cg], p32 = gsTile[(r3 + 2u) * kStrideS + cg], p33 = gsTile[(r3 + 3u) * kStrideS + cg];

            #define TAPQ(KIDX, X00, X10, X01, X11) { \
                const uint4 w = gWeight4[wb + (KIDX) * inG + cg]; \
                a00_0 = dot4add_i8packed(X00, w.x, a00_0); a10_0 = dot4add_i8packed(X10, w.x, a10_0); a01_0 = dot4add_i8packed(X01, w.x, a01_0); a11_0 = dot4add_i8packed(X11, w.x, a11_0); \
                a00_1 = dot4add_i8packed(X00, w.y, a00_1); a10_1 = dot4add_i8packed(X10, w.y, a10_1); a01_1 = dot4add_i8packed(X01, w.y, a01_1); a11_1 = dot4add_i8packed(X11, w.y, a11_1); \
                a00_2 = dot4add_i8packed(X00, w.z, a00_2); a10_2 = dot4add_i8packed(X10, w.z, a10_2); a01_2 = dot4add_i8packed(X01, w.z, a01_2); a11_2 = dot4add_i8packed(X11, w.z, a11_2); \
                a00_3 = dot4add_i8packed(X00, w.w, a00_3); a10_3 = dot4add_i8packed(X10, w.w, a10_3); a01_3 = dot4add_i8packed(X01, w.w, a01_3); a11_3 = dot4add_i8packed(X11, w.w, a11_3); \
            }
            TAPQ(0u, p00, p01, p10, p11)
            TAPQ(1u, p01, p02, p11, p12)
            TAPQ(2u, p02, p03, p12, p13)
            TAPQ(3u, p10, p11, p20, p21)
            TAPQ(4u, p11, p12, p21, p22)
            TAPQ(5u, p12, p13, p22, p23)
            TAPQ(6u, p20, p21, p30, p31)
            TAPQ(7u, p21, p22, p31, p32)
            TAPQ(8u, p22, p23, p32, p33)
            #undef TAPQ
        }

        const float2 sb0 = gSB[gSbOff + oc0 + 0u];
        const float2 sb1 = gSB[gSbOff + oc0 + 1u];
        const float2 sb2 = gSB[gSbOff + oc0 + 2u];
        const float2 sb3 = gSB[gSbOff + oc0 + 3u];

        #define WRITEQ(COND, OB, A0, A1, A2, A3) \
            if (COND) { \
                float v0 = (float)(A0) * sb0.x + sb0.y; \
                float v1 = (float)(A1) * sb1.x + sb1.y; \
                float v2 = (float)(A2) * sb2.x + sb2.y; \
                float v3 = (float)(A3) * sb3.x + sb3.y; \
                if (useRes) { int4 rv = unpack_i8x4(gIn[(OB) + og]); v0 += rv.x * gResScale; v1 += rv.y * gResScale; v2 += rv.z * gResScale; v3 += rv.w * gResScale; } \
                gOut[(OB) + og] = pack_i8x4(q8_lrelu(v0, gOutInvScale, linearOut), q8_lrelu(v1, gOutInvScale, linearOut), q8_lrelu(v2, gOutInvScale, linearOut), q8_lrelu(v3, gOutInvScale, linearOut)); \
            }
        WRITEQ(true,       ob00, a00_0, a00_1, a00_2, a00_3)
        WRITEQ(vX1,        ob10, a10_0, a10_1, a10_2, a10_3)
        WRITEQ(vY1,        ob01, a01_0, a01_1, a01_2, a01_3)
        WRITEQ(vX1 && vY1, ob11, a11_0, a11_1, a11_2, a11_3)
        #undef WRITEQ
    }
}
