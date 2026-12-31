// StatFusion-DP4a v3.2 — Bank-Free Shared-Memory 3x3 Dilation=2 Engine with LDG.E.128 uint4 Weights + Z-Slicing!
// Handles L07 (48->48 d=2) & L10 (64->64 d=2) @ 240x135 with ZERO runtime divisions and ZERO bank conflicts!

cbuffer Sf3ConvCB : register(b0)
{
    uint  gW;
    uint  gH;
    uint  gInW;
    uint  gInH;
    uint  gInGroups;    // <= 16
    uint  gOutGroups;   // <= 16
    uint  gFlags;       // bit2: useResidual
    uint  gWeight4Off;  // uint4 offset into [og, 9, cg, 4]
    uint  gSbOff;
    float gOutInvScale;
    float gResScale;
    uint  gOgPerSlice;
};

StructuredBuffer<uint>   gIn       : register(t0);
StructuredBuffer<uint4>  gWeight4  : register(t1);
StructuredBuffer<float2> gSB       : register(t2);
StructuredBuffer<uint>   gResidual : register(t3);
RWStructuredBuffer<uint> gOut      : register(u0);

static const uint kHaloW = 20u;
static const uint kHaloH = 12u;
static const uint kHaloN = kHaloW * kHaloH; // 240
groupshared uint gsTile[kHaloN * 17u];      // 16,320 bytes (odd stride = 0 bank conflicts!)

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int4 unpack_i8x4(uint p)
{
    return int4((int)(p << 24) >> 24, (int)(p << 16) >> 24, (int)(p << 8) >> 24, (int)(p) >> 24);
}

int q8_relu6(float v, float invS)
{
    return clamp((int)round(clamp(v, 0.0f, 6.0f) * invS), -127, 127);
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint inG    = gInGroups;
    const uint outG   = gOutGroups;
    const uint sIn    = inG | 1u;
    const bool useRes = (gFlags & 4u) != 0u;
    const uint tid    = gtid.y * 8u + gtid.x;
    const int baseX   = (int)(gid.x * 16u) - 2;
    const int baseY   = (int)(gid.y * 8u)  - 2;

    // Zero-division halo load into bank-conflict-free odd-stride shared memory!
    for (uint idx = tid; idx < kHaloN; idx += 64u)
    {
        const int ix = baseX + (int)(idx % kHaloW);
        const int iy = baseY + (int)(idx / kHaloW);
        const bool ok = (ix >= 0 && ix < (int)gInW && iy >= 0 && iy < (int)gInH);
        const uint srcBase = ok ? (((uint)iy * gInW + (uint)ix) * inG) : 0u;
        const uint dstBase = idx * sIn;
        for (uint cg = 0u; cg < inG; ++cg)
            gsTile[dstBase + cg] = ok ? gIn[srcBase + cg] : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint ox0 = gid.x * 16u + gtid.x * 2u;
    const uint oy0 = gid.y * 8u  + gtid.y;
    if (ox0 >= gW || oy0 >= gH) return;

    const bool vX1 = (ox0 + 1u) < gW;
    const uint wStrideOG = 9u * inG;
    const uint slice = (gOgPerSlice > 0u) ? gOgPerSlice : outG;
    const uint ogBeg = gid.z * slice;
    const uint ogEnd = min(outG, ogBeg + slice);

    const uint r0 = (gtid.y + 0u) * kHaloW + gtid.x * 2u;
    const uint r1 = (gtid.y + 2u) * kHaloW + gtid.x * 2u;
    const uint r2 = (gtid.y + 4u) * kHaloW + gtid.x * 2u;
    const uint ob0 = (oy0 * gW + ox0) * outG;
    const uint ob1 = ob0 + outG;

    for (uint og = ogBeg; og < ogEnd; ++og)
    {
        const uint oc0 = og * 4u;
        const uint wb  = gWeight4Off + og * wStrideOG;

        int a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
        int a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;

        for (uint cg = 0u; cg < inG; ++cg)
        {
            #define TAPD2(KIDX, RBASE, OFF0, OFF1) { \
                const uint  x0 = gsTile[((RBASE) + (OFF0)) * sIn + cg]; \
                const uint  x1 = gsTile[((RBASE) + (OFF1)) * sIn + cg]; \
                const uint4 w  = gWeight4[wb + (KIDX) * inG + cg]; \
                a0_0 = dot4add_i8packed(x0, w.x, a0_0); a1_0 = dot4add_i8packed(x1, w.x, a1_0); \
                a0_1 = dot4add_i8packed(x0, w.y, a0_1); a1_1 = dot4add_i8packed(x1, w.y, a1_1); \
                a0_2 = dot4add_i8packed(x0, w.z, a0_2); a1_2 = dot4add_i8packed(x1, w.z, a1_2); \
                a0_3 = dot4add_i8packed(x0, w.w, a0_3); a1_3 = dot4add_i8packed(x1, w.w, a1_3); \
            }
            TAPD2(0u, r0, 0u, 1u) TAPD2(1u, r0, 2u, 3u) TAPD2(2u, r0, 4u, 5u)
            TAPD2(3u, r1, 0u, 1u) TAPD2(4u, r1, 2u, 3u) TAPD2(5u, r1, 4u, 5u)
            TAPD2(6u, r2, 0u, 1u) TAPD2(7u, r2, 2u, 3u) TAPD2(8u, r2, 4u, 5u)
            #undef TAPD2
        }

        const float2 sb0 = gSB[gSbOff + oc0 + 0u];
        const float2 sb1 = gSB[gSbOff + oc0 + 1u];
        const float2 sb2 = gSB[gSbOff + oc0 + 2u];
        const float2 sb3 = gSB[gSbOff + oc0 + 3u];

        #define WRITED2(COND, OB, A0, A1, A2, A3) \
        if (COND) { \
            float v0 = (float)(A0) * sb0.x + sb0.y; \
            float v1 = (float)(A1) * sb1.x + sb1.y; \
            float v2 = (float)(A2) * sb2.x + sb2.y; \
            float v3 = (float)(A3) * sb3.x + sb3.y; \
            if (useRes) { \
                int4 rv = unpack_i8x4(gResidual[(OB) + og]); \
                v0 += (float)rv.x * gResScale; v1 += (float)rv.y * gResScale; \
                v2 += (float)rv.z * gResScale; v3 += (float)rv.w * gResScale; \
            } \
            gOut[(OB) + og] = pack_i8x4(q8_relu6(v0, gOutInvScale), q8_relu6(v1, gOutInvScale), q8_relu6(v2, gOutInvScale), q8_relu6(v3, gOutInvScale)); \
        }
        WRITED2(true, ob0, a0_0, a0_1, a0_2, a0_3)
        WRITED2(vX1,  ob1, a1_0, a1_1, a1_2, a1_3)
        #undef WRITED2
    }
}
