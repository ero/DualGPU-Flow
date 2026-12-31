// RIFE v4.25-lite DP4a — Bank-Free Shared-Memory 3x3 Stride=2 Conv + LeakyReLU(0.2) + INT8 Quantize
//   - Fast 17x17 bank-conflict-free shared halo for inG <= 16 (covers ALL block0..4 conv0.0 & block3..4 conv0.1!)
//   - Clean L1/L2 cached fallback for inG > 16 (block0.conv0.1 at tiny 16x8!)

cbuffer RifeConvCB : register(b0)
{
    uint  gW;
    uint  gH;
    uint  gInW;
    uint  gInH;
    uint  gInGroups;
    uint  gOutGroups;
    uint  gFlags;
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

static const uint kHaloW   = 17u;
static const uint kHaloN   = kHaloW * kHaloW; // 289
static const uint kStrideS = 17u;             // odd >= 16 -> bank-conflict-free!
groupshared uint gsTile[kHaloN * kStrideS];   // 19,652 bytes

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int q8_lrelu(float v, float invS, bool linearOut)
{
    if (!linearOut && v < 0.0f) v *= 0.2f;
    return clamp((int)round(v * invS), -127, 127);
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint inG   = gInGroups;
    const uint outG  = gOutGroups;
    const uint slice = (gOgPerSlice > 0u) ? gOgPerSlice : outG;
    const uint ogBeg = gid.z * slice;
    const uint ogEnd = min(outG, ogBeg + slice);
    const bool linearOut = (gFlags & 1u) != 0u;
    const uint tid   = gtid.y * 8u + gtid.x;

    const uint ox = gid.x * 8u + gtid.x;
    const uint oy = gid.y * 8u + gtid.y;
    const uint wStrideOG = 9u * inG;
    const uint outBase = (oy * gW + ox) * outG;

    if (inG <= 16u)
    {
        const int baseX = (int)(gid.x * 16u) - 1;
        const int baseY = (int)(gid.y * 16u) - 1;
        for (uint idx = tid; idx < kHaloN; idx += 64u)
        {
            const int ix = baseX + (int)(idx % kHaloW);
            const int iy = baseY + (int)(idx / kHaloW);
            const bool ok = (ix >= 0 && ix < (int)gInW && iy >= 0 && iy < (int)gInH);
            const uint srcBase = ok ? (((uint)iy * gInW + (uint)ix) * inG) : 0u;
            const uint dstBase = idx * kStrideS;
            for (uint cg = 0u; cg < inG; ++cg)
                gsTile[dstBase + cg] = ok ? gIn[srcBase + cg] : 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        if (ox >= gW || oy >= gH) return;
        const uint r0 = (gtid.y * 2u + 0u) * kHaloW + gtid.x * 2u;
        const uint r1 = r0 + kHaloW;
        const uint r2 = r1 + kHaloW;

        for (uint og = ogBeg; og < ogEnd; ++og)
        {
            const uint oc0 = og * 4u;
            const uint wb  = gWeight4Off + og * wStrideOG;
            int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            for (uint cg = 0u; cg < inG; ++cg)
            {
                #define TAPS2(KIDX, POS) { \
                    const uint  xv = gsTile[(POS) * kStrideS + cg]; \
                    const uint4 w  = gWeight4[wb + (KIDX) * inG + cg]; \
                    acc0 = dot4add_i8packed(xv, w.x, acc0); \
                    acc1 = dot4add_i8packed(xv, w.y, acc1); \
                    acc2 = dot4add_i8packed(xv, w.z, acc2); \
                    acc3 = dot4add_i8packed(xv, w.w, acc3); \
                }
                TAPS2(0u, r0 + 0u) TAPS2(1u, r0 + 1u) TAPS2(2u, r0 + 2u)
                TAPS2(3u, r1 + 0u) TAPS2(4u, r1 + 1u) TAPS2(5u, r1 + 2u)
                TAPS2(6u, r2 + 0u) TAPS2(7u, r2 + 1u) TAPS2(8u, r2 + 2u)
                #undef TAPS2
            }
            const float2 sb0 = gSB[gSbOff + oc0 + 0u];
            const float2 sb1 = gSB[gSbOff + oc0 + 1u];
            const float2 sb2 = gSB[gSbOff + oc0 + 2u];
            const float2 sb3 = gSB[gSbOff + oc0 + 3u];
            gOut[outBase + og] = pack_i8x4(
                q8_lrelu((float)acc0 * sb0.x + sb0.y, gOutInvScale, linearOut),
                q8_lrelu((float)acc1 * sb1.x + sb1.y, gOutInvScale, linearOut),
                q8_lrelu((float)acc2 * sb2.x + sb2.y, gOutInvScale, linearOut),
                q8_lrelu((float)acc3 * sb3.x + sb3.y, gOutInvScale, linearOut));
        }
        return;
    }

    if (ox >= gW || oy >= gH) return;
    const int ix0 = (int)(ox * 2u) - 1;
    const int iy0 = (int)(oy * 2u) - 1;
    for (uint og = ogBeg; og < ogEnd; ++og)
    {
        const uint oc0 = og * 4u;
        const uint wb  = gWeight4Off + og * wStrideOG;
        int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        [unroll]
        for (int ky = 0; ky < 3; ++ky)
        {
            const int iy = iy0 + ky;
            if (iy < 0 || iy >= (int)gInH) continue;
            const uint rowBase = (uint)iy * gInW;
            [unroll]
            for (int kx = 0; kx < 3; ++kx)
            {
                const int ix = ix0 + kx;
                if (ix < 0 || ix >= (int)gInW) continue;
                const uint kidx = (uint)(ky * 3 + kx);
                const uint inBase = (rowBase + (uint)ix) * inG;
                const uint wkBase = wb + kidx * inG;
                for (uint cg = 0u; cg < inG; ++cg)
                {
                    const uint  xv = gIn[inBase + cg];
                    const uint4 w  = gWeight4[wkBase + cg];
                    acc0 = dot4add_i8packed(xv, w.x, acc0);
                    acc1 = dot4add_i8packed(xv, w.y, acc1);
                    acc2 = dot4add_i8packed(xv, w.z, acc2);
                    acc3 = dot4add_i8packed(xv, w.w, acc3);
                }
            }
        }
        const float2 sb0 = gSB[gSbOff + oc0 + 0u];
        const float2 sb1 = gSB[gSbOff + oc0 + 1u];
        const float2 sb2 = gSB[gSbOff + oc0 + 2u];
        const float2 sb3 = gSB[gSbOff + oc0 + 3u];
        gOut[outBase + og] = pack_i8x4(
            q8_lrelu((float)acc0 * sb0.x + sb0.y, gOutInvScale, linearOut),
            q8_lrelu((float)acc1 * sb1.x + sb1.y, gOutInvScale, linearOut),
            q8_lrelu((float)acc2 * sb2.x + sb2.y, gOutInvScale, linearOut),
            q8_lrelu((float)acc3 * sb3.x + sb3.y, gOutInvScale, linearOut));
    }
}
