// Reference FP32 Tiled 3x3 Conv + Bias + LeakyReLU (same tiling & layout as conv3x3_dp4a.hlsl for exact apples-to-apples benchmark)
cbuffer ConvCB : register(b0)
{
    uint gW;
    uint gH;
    uint gInGroups;   // inC / 4
    uint gOutGroups;  // outC / 4
    float gOutInvScale;
    float gLeaky;
    uint gStride;
    uint gPad0;
};

StructuredBuffer<float4> gIn     : register(t0);
StructuredBuffer<float4> gWeight : register(t1);
StructuredBuffer<float2> gSB     : register(t2);
RWStructuredBuffer<float4> gOut  : register(u0);

groupshared float4 gsTile[10 * 10 * 16]; // 25,600 bytes (4x larger than INT8 tile!)

float act(float v, float leaky) { return (v >= 0.0f) ? v : (v * leaky); }

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint ox = gid.x * 8u + gtid.x;
    const uint oy = gid.y * 8u + gtid.y;
    const uint inG = gInGroups;
    const uint outG = gOutGroups;
    const uint inW = (gStride == 2u) ? (gW * 2u) : gW;
    const uint inH = (gStride == 2u) ? (gH * 2u) : gH;

    if (gStride == 1u)
    {
        const uint tid = gtid.y * 8u + gtid.x;
        const int baseX = (int)(gid.x * 8u) - 1;
        const int baseY = (int)(gid.y * 8u) - 1;
        for (uint idx = tid; idx < 100u; idx += 64u)
        {
            const uint tx = idx % 10u;
            const uint ty = idx / 10u;
            const int ix = baseX + (int)tx;
            const int iy = baseY + (int)ty;
            const bool valid = (ix >= 0 && ix < (int)inW && iy >= 0 && iy < (int)inH);
            const uint srcBase = valid ? (((uint)iy * inW + (uint)ix) * inG) : 0u;
            const uint dstBase = idx * inG;
            for (uint cg = 0u; cg < inG; ++cg)
                gsTile[dstBase + cg] = valid ? gIn[srcBase + cg] : float4(0, 0, 0, 0);
        }
        GroupMemoryBarrierWithGroupSync();

        if (ox >= gW || oy >= gH) return;
        const uint outBase = (oy * gW + ox) * outG;
        const uint wStrideOC = 9u * inG;

        for (uint og = 0u; og < outG; ++og)
        {
            const uint oc0 = og * 4u;
            float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            const uint wBase0 = (oc0 + 0u) * wStrideOC;
            const uint wBase1 = (oc0 + 1u) * wStrideOC;
            const uint wBase2 = (oc0 + 2u) * wStrideOC;
            const uint wBase3 = (oc0 + 3u) * wStrideOC;

            [unroll]
            for (uint ky = 0u; ky < 3u; ++ky)
            {
                const uint rowOff = (gtid.y + ky) * 10u + gtid.x;
                [unroll]
                for (uint kx = 0u; kx < 3u; ++kx)
                {
                    const uint kIdx = ky * 3u + kx;
                    const uint tOff = (rowOff + kx) * inG;
                    const uint kOff = kIdx * inG;
                    for (uint cg = 0u; cg < inG; ++cg)
                    {
                        const float4 xVal = gsTile[tOff + cg];
                        acc0 += dot(xVal, gWeight[wBase0 + kOff + cg]);
                        acc1 += dot(xVal, gWeight[wBase1 + kOff + cg]);
                        acc2 += dot(xVal, gWeight[wBase2 + kOff + cg]);
                        acc3 += dot(xVal, gWeight[wBase3 + kOff + cg]);
                    }
                }
            }
            float2 sb0 = gSB[oc0 + 0u], sb1 = gSB[oc0 + 1u], sb2 = gSB[oc0 + 2u], sb3 = gSB[oc0 + 3u];
            gOut[outBase + og] = float4(act(acc0 + sb0.y, gLeaky), act(acc1 + sb1.y, gLeaky),
                                        act(acc2 + sb2.y, gLeaky), act(acc3 + sb3.y, gLeaky));
        }
    }
    else
    {
        if (ox >= gW || oy >= gH) return;
        const uint outBase = (oy * gW + ox) * outG;
        const uint wStrideOC = 9u * inG;
        const int cx = (int)(ox * 2u);
        const int cy = (int)(oy * 2u);
        for (uint og = 0u; og < outG; ++og)
        {
            const uint oc0 = og * 4u;
            float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            const uint wBase0 = (oc0 + 0u) * wStrideOC;
            const uint wBase1 = (oc0 + 1u) * wStrideOC;
            const uint wBase2 = (oc0 + 2u) * wStrideOC;
            const uint wBase3 = (oc0 + 3u) * wStrideOC;
            [unroll]
            for (int dy = -1; dy <= 1; ++dy)
            {
                const int iy = cy + dy;
                if (iy < 0 || iy >= (int)inH) continue;
                [unroll]
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const int ix = cx + dx;
                    if (ix < 0 || ix >= (int)inW) continue;
                    const uint kOff = (uint)((dy + 1) * 3 + (dx + 1)) * inG;
                    const uint srcOff = ((uint)iy * inW + (uint)ix) * inG;
                    for (uint cg = 0u; cg < inG; ++cg)
                    {
                        const float4 xVal = gIn[srcOff + cg];
                        acc0 += dot(xVal, gWeight[wBase0 + kOff + cg]);
                        acc1 += dot(xVal, gWeight[wBase1 + kOff + cg]);
                        acc2 += dot(xVal, gWeight[wBase2 + kOff + cg]);
                        acc3 += dot(xVal, gWeight[wBase3 + kOff + cg]);
                    }
                }
            }
            float2 sb0 = gSB[oc0 + 0u], sb1 = gSB[oc0 + 1u], sb2 = gSB[oc0 + 2u], sb3 = gSB[oc0 + 3u];
            gOut[outBase + og] = float4(act(acc0 + sb0.y, gLeaky), act(acc1 + sb1.y, gLeaky),
                                        act(acc2 + sb2.y, gLeaky), act(acc3 + sb3.y, gLeaky));
        }
    }
}
