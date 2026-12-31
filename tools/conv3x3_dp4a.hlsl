// MGPU NeuralWarp v3.0 — Native Pascal DP4a (HLSL SM 6.4 dot4add_i8packed) Tiled 3x3 Conv + Bias + LeakyReLU
// Tensor layout: NHWC with channels packed 4x INT8 into uint32 (C must be multiple of 4, up to 64).
// Weight layout: [outC][9][inGroups], packed 4x INT8 into uint32.
// Scale layout : [outC] float2(combinedScale, bias) where out_f = acc * combinedScale + bias.

cbuffer ConvCB : register(b0)
{
    uint gW;
    uint gH;
    uint gInGroups;   // inC / 4  (<= 16, i.e. inC <= 64)
    uint gOutGroups;  // outC / 4 (<= 16, i.e. outC <= 64)
    float gOutInvScale; // requantize factor: round(clamp(val * gOutInvScale, -127, 127))
    float gLeaky;       // e.g. 0.1 (or 0.0 for linear output)
    uint gStride;       // 1 or 2
    uint gPad0;
};

StructuredBuffer<uint>   gIn     : register(t0);
StructuredBuffer<uint>   gWeight : register(t1);
StructuredBuffer<float2> gSB     : register(t2); // .x = accScale, .y = bias
RWStructuredBuffer<uint> gOut    : register(u0);

// Shared input tile for stride=1: 10x10 pixels x up to 16 uints (64 INT8 channels) = 6,400 bytes!
// Fits ~7 concurrent threadgroups per Pascal SM -> maximum DP4a occupancy!
groupshared uint gsTile[10 * 10 * 16];

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int quant_i8(float v, float invS, float leaky)
{
    float a = (v >= 0.0f) ? v : (v * leaky);
    return clamp((int)round(a * invS), -127, 127);
}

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
        // Cooperatively load 10x10 tile into groupshared memory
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
                gsTile[dstBase + cg] = valid ? gIn[srcBase + cg] : 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        if (ox >= gW || oy >= gH) return;

        const uint outBase = (oy * gW + ox) * outG;
        const uint wStrideOC = 9u * inG;

        for (uint og = 0u; og < outG; ++og)
        {
            const uint oc0 = og * 4u;
            int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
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
                        const uint xVal = gsTile[tOff + cg];
                        acc0 = dot4add_i8packed(xVal, gWeight[wBase0 + kOff + cg], acc0);
                        acc1 = dot4add_i8packed(xVal, gWeight[wBase1 + kOff + cg], acc1);
                        acc2 = dot4add_i8packed(xVal, gWeight[wBase2 + kOff + cg], acc2);
                        acc3 = dot4add_i8packed(xVal, gWeight[wBase3 + kOff + cg], acc3);
                    }
                }
            }
            float2 sb0 = gSB[oc0 + 0u];
            float2 sb1 = gSB[oc0 + 1u];
            float2 sb2 = gSB[oc0 + 2u];
            float2 sb3 = gSB[oc0 + 3u];
            int q0 = quant_i8((float)acc0 * sb0.x + sb0.y, gOutInvScale, gLeaky);
            int q1 = quant_i8((float)acc1 * sb1.x + sb1.y, gOutInvScale, gLeaky);
            int q2 = quant_i8((float)acc2 * sb2.x + sb2.y, gOutInvScale, gLeaky);
            int q3 = quant_i8((float)acc3 * sb3.x + sb3.y, gOutInvScale, gLeaky);
            gOut[outBase + og] = pack_i8x4(q0, q1, q2, q3);
        }
    }
    else
    {
        // Stride-2 downsampling conv (direct L1/L2 cached reads — 4x fewer output threads!)
        if (ox >= gW || oy >= gH) return;
        const uint outBase = (oy * gW + ox) * outG;
        const uint wStrideOC = 9u * inG;
        const int cx = (int)(ox * 2u);
        const int cy = (int)(oy * 2u);

        for (uint og = 0u; og < outG; ++og)
        {
            const uint oc0 = og * 4u;
            int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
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
                        const uint xVal = gIn[srcOff + cg];
                        acc0 = dot4add_i8packed(xVal, gWeight[wBase0 + kOff + cg], acc0);
                        acc1 = dot4add_i8packed(xVal, gWeight[wBase1 + kOff + cg], acc1);
                        acc2 = dot4add_i8packed(xVal, gWeight[wBase2 + kOff + cg], acc2);
                        acc3 = dot4add_i8packed(xVal, gWeight[wBase3 + kOff + cg], acc3);
                    }
                }
            }
            float2 sb0 = gSB[oc0 + 0u];
            float2 sb1 = gSB[oc0 + 1u];
            float2 sb2 = gSB[oc0 + 2u];
            float2 sb3 = gSB[oc0 + 3u];
            int q0 = quant_i8((float)acc0 * sb0.x + sb0.y, gOutInvScale, gLeaky);
            int q1 = quant_i8((float)acc1 * sb1.x + sb1.y, gOutInvScale, gLeaky);
            int q2 = quant_i8((float)acc2 * sb2.x + sb2.y, gOutInvScale, gLeaky);
            int q3 = quant_i8((float)acc3 * sb3.x + sb3.y, gOutInvScale, gLeaky);
            gOut[outBase + og] = pack_i8x4(q0, q1, q2, q3);
        }
    }
}
