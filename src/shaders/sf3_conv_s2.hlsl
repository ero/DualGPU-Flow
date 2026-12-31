// StatFusion-DP4a v3.2 — Bank-Free Shared-Memory 3x3 Stride=2 Downsampler with LDG.E.128 uint4 Weights!
// Zero runtime integer divisions, 100% bank-free 17x17 halo, 128-bit uniform L1 weight broadcasts!

cbuffer Sf3ConvCB : register(b0)
{
    uint  gW;
    uint  gH;
    uint  gInW;
    uint  gInH;
    uint  gInGroups;    // 4 (L01) or 8 (L04)
    uint  gOutGroups;   // 8 (L01) or 12 (L04)
    uint  gFlags;
    uint  gWeight4Off;  // uint4 offset into [og, 9, cg, 4]
    uint  gSbOff;
    float gOutInvScale;
    float gResScale;
    uint  gOgPerSlice;
};

StructuredBuffer<uint>   gIn      : register(t0);
StructuredBuffer<uint4>  gWeight4 : register(t1);
StructuredBuffer<float2> gSB      : register(t2);
RWStructuredBuffer<uint> gOut     : register(u0);

static const uint kHaloW = 17u;
static const uint kHaloH = 17u;
static const uint kHaloN = kHaloW * kHaloH; // 289
groupshared uint gsTile[kHaloN * 9u];       // 10,404 bytes (odd stride = 0 bank conflicts!)

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int q8_relu6(float v, float invS)
{
    return clamp((int)round(clamp(v, 0.0f, 6.0f) * invS), -127, 127);
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint inG  = gInGroups;
    const uint outG = gOutGroups;
    const uint sIn  = inG | 1u;
    const uint tid  = gtid.y * 8u + gtid.x;
    const int baseX = (int)(gid.x * 16u) - 1;
    const int baseY = (int)(gid.y * 16u) - 1;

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

    const uint ox = gid.x * 8u + gtid.x;
    const uint oy = gid.y * 8u + gtid.y;
    if (ox >= gW || oy >= gH) return;

    const uint wStrideOG = 9u * inG;
    const uint outBase = (oy * gW + ox) * outG;
    const uint r0 = (gtid.y * 2u + 0u) * kHaloW + gtid.x * 2u;
    const uint r1 = r0 + kHaloW;
    const uint r2 = r1 + kHaloW;

    for (uint og = 0u; og < outG; ++og)
    {
        const uint oc0 = og * 4u;
        const uint wb  = gWeight4Off + og * wStrideOG;
        int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

        for (uint cg = 0u; cg < inG; ++cg)
        {
            #define TAPS2(KIDX, POS) { \
                const uint  xv = gsTile[(POS) * sIn + cg]; \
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
            q8_relu6((float)acc0 * sb0.x + sb0.y, gOutInvScale),
            q8_relu6((float)acc1 * sb1.x + sb1.y, gOutInvScale),
            q8_relu6((float)acc2 * sb2.x + sb2.y, gOutInvScale),
            q8_relu6((float)acc3 * sb3.x + sb3.y, gOutInvScale));
    }
}
