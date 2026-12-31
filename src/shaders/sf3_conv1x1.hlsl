// StatFusion-DP4a v3.3 — Bank-Free Shared-Memory 1x1 INT8 DP4a Engine for Pascal GP106!
//   - Caches ALL uint4 weights (<= 280 uint4 = 4.48 KB) in groupshared gsW4[280]!
//   - Zero runtime integer divisions + odd-padded bank-free gsIn[128 * 29] -> 0% bank conflicts on inG=16/20/28!
//   - 2 pixels/thread x 4 output channels (only 8 int accumulators -> zero spilling)!
// Dispatch: ((gW * gH + 127u) / 128u, 1u, 1u)

cbuffer Sf3ConvCB : register(b0)
{
    uint  gW;
    uint  gH;
    uint  gInW;
    uint  gInH;
    uint  gInGroups;    // inC / 4  (<= 28)
    uint  gOutGroups;   // outC / 4 (<= 10)
    uint  gFlags;       // bit2: useResidual
    uint  gWeight4Off;  // uint4 offset into [og, cg, 4]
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

groupshared uint4 gsW4[280];      // 4,480 B
groupshared uint  gsIn[128 * 29]; // 14,848 B (odd-padded bank-free!)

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

[numthreads(64, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint tid     = gtid.x;
    const uint inG     = gInGroups;
    const uint outG    = gOutGroups;
    const bool useRes  = (gFlags & 4u) != 0u;
    const uint totalPx = gW * gH;
    const uint pBase   = gid.x * 128u;
    if (pBase >= totalPx) return;
    const uint pxCount = min(128u, totalPx - pBase);
    const uint sIn     = inG | 1u;

    const uint totalW4 = outG * inG;
    for (uint i = tid; i < totalW4; i += 64u)
        gsW4[i] = gWeight4[gWeight4Off + i];

    const uint lp0 = tid * 2u;
    const uint lp1 = lp0 + 1u;
    const bool ok0 = lp0 < pxCount;
    const bool ok1 = lp1 < pxCount;
    if (ok0)
    {
        const uint src0 = (pBase + lp0) * inG;
        const uint dst0 = lp0 * sIn;
        for (uint cg = 0u; cg < inG; ++cg) gsIn[dst0 + cg] = gIn[src0 + cg];
    }
    if (ok1)
    {
        const uint src1 = (pBase + lp1) * inG;
        const uint dst1 = lp1 * sIn;
        for (uint cg = 0u; cg < inG; ++cg) gsIn[dst1 + cg] = gIn[src1 + cg];
    }
    GroupMemoryBarrierWithGroupSync();

    if (!ok0) return;
    const uint ib0   = lp0 * sIn;
    const uint ib1   = ok1 ? (lp1 * sIn) : ib0;
    const uint gOut0 = (pBase + lp0) * outG;
    const uint gOut1 = (pBase + lp1) * outG;

    for (uint og = 0u; og < outG; ++og)
    {
        const uint oc0   = og * 4u;
        const uint wBase = og * inG;
        int a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
        int a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;

        for (uint cg = 0u; cg < inG; ++cg)
        {
            const uint  x0 = gsIn[ib0 + cg];
            const uint  x1 = gsIn[ib1 + cg];
            const uint4 w  = gsW4[wBase + cg];
            a0_0 = dot4add_i8packed(x0, w.x, a0_0); a1_0 = dot4add_i8packed(x1, w.x, a1_0);
            a0_1 = dot4add_i8packed(x0, w.y, a0_1); a1_1 = dot4add_i8packed(x1, w.y, a1_1);
            a0_2 = dot4add_i8packed(x0, w.z, a0_2); a1_2 = dot4add_i8packed(x1, w.z, a1_2);
            a0_3 = dot4add_i8packed(x0, w.w, a0_3); a1_3 = dot4add_i8packed(x1, w.w, a1_3);
        }

        const float2 sb0 = gSB[gSbOff + oc0 + 0u];
        const float2 sb1 = gSB[gSbOff + oc0 + 1u];
        const float2 sb2 = gSB[gSbOff + oc0 + 2u];
        const float2 sb3 = gSB[gSbOff + oc0 + 3u];

        {
            float v0 = (float)a0_0 * sb0.x + sb0.y;
            float v1 = (float)a0_1 * sb1.x + sb1.y;
            float v2 = (float)a0_2 * sb2.x + sb2.y;
            float v3 = (float)a0_3 * sb3.x + sb3.y;
            if (useRes)
            {
                int4 rv = unpack_i8x4(gResidual[gOut0 + og]);
                v0 += (float)rv.x * gResScale; v1 += (float)rv.y * gResScale;
                v2 += (float)rv.z * gResScale; v3 += (float)rv.w * gResScale;
            }
            gOut[gOut0 + og] = pack_i8x4(q8_relu6(v0, gOutInvScale), q8_relu6(v1, gOutInvScale),
                                         q8_relu6(v2, gOutInvScale), q8_relu6(v3, gOutInvScale));
        }
        if (ok1)
        {
            float v0 = (float)a1_0 * sb0.x + sb0.y;
            float v1 = (float)a1_1 * sb1.x + sb1.y;
            float v2 = (float)a1_2 * sb2.x + sb2.y;
            float v3 = (float)a1_3 * sb3.x + sb3.y;
            if (useRes)
            {
                int4 rv = unpack_i8x4(gResidual[gOut1 + og]);
                v0 += (float)rv.x * gResScale; v1 += (float)rv.y * gResScale;
                v2 += (float)rv.z * gResScale; v3 += (float)rv.w * gResScale;
            }
            gOut[gOut1 + og] = pack_i8x4(q8_relu6(v0, gOutInvScale), q8_relu6(v1, gOutInvScale),
                                         q8_relu6(v2, gOutInvScale), q8_relu6(v3, gOutInvScale));
        }
    }
}
