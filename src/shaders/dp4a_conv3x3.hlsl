// MGPU-Refiner-DP4a Conv3x3 (HLSL SM 6.4 dot4add_i8packed):
// Native Pascal GP106 INT8 DP4a Tiled 3x3 Convolution (Stride 1 & Stride 2) + Optional Residual Add + Sparse Tile Gate!
// Exact 1:1 numerical parity with tools/train_dp4a_refiner.py QAT export.

cbuffer ConvCB : register(b0)
{
    uint gW;            // output width
    uint gH;            // output height
    uint gInW;          // input width
    uint gInH;          // input height
    uint gInGroups;     // inC / 4  (<= 16)
    uint gOutGroups;    // outC / 4 (<= 16)
    uint gFlags;        // bit0=stride2, bit1=useResidual, bit2=useTileGate, bits[8..15]=tileShift (0=480,1=240,2=120), bits[16..31]=tilesX0
    uint gWeightOff;    // uint32 offset into packed weight buffer
    uint gSbOff;        // float2 offset into scale+bias buffer
    float gOutInvScale; // requantize 1.0 / outScale
    float gResScale;    // residual dequant scale (when bit1 set)
    float gLeaky;       // LeakyReLU slope (0.125)
};

StructuredBuffer<uint>   gIn       : register(t0);
StructuredBuffer<uint>   gWeight   : register(t1);
StructuredBuffer<float2> gSB       : register(t2); // .x = inScale * wScale_oc, .y = bias_oc
StructuredBuffer<uint>   gResidual : register(t3); // optional residual input (same shape as gOut)
StructuredBuffer<uint>   gTileMask : register(t4); // quarter-res 8x8 tile activity mask
RWStructuredBuffer<uint> gOut      : register(u0);

// 10x10 input tile x up to 12 uint32s (48 INT8 channels) = 4,800 bytes -> max occupancy on Pascal SM!
groupshared uint gsTile[10 * 10 * 12];
groupshared uint gsSkip;

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int4 unpack_i8x4(uint p)
{
    int a = (int)(p << 24) >> 24;
    int b = (int)(p << 16) >> 24;
    int c = (int)(p << 8)  >> 24;
    int d = (int)(p)       >> 24;
    return int4(a, b, c, d);
}

int quant_i8(float v, float invS, float leaky)
{
    float a = (v >= 0.0f) ? v : (v * leaky);
    return clamp((int)round(a * invS), -127, 127);
}

bool check_tile_active(uint gx, uint gy)
{
    if ((gFlags & 4u) == 0u) return true;
    const uint shift = (gFlags >> 8u) & 0xFFu;
    const uint tilesX0 = (gFlags >> 16u) & 0xFFFFu;
    uint numTiles = 0u, st = 0u;
    gTileMask.GetDimensions(numTiles, st);
    const uint maxTy = (tilesX0 > 0u) ? (numTiles / tilesX0) : 0u;
    if (tilesX0 == 0u || maxTy == 0u) return true;
    const uint baseTx = gx << shift;
    const uint baseTy = gy << shift;
    const uint span = 1u << shift;
    // Check 3x3 halo around mapped L0 tile(s) so 3x3 conv borders never see stale zero tiles!
    const int tx0 = max((int)baseTx - 1, 0);
    const int ty0 = max((int)baseTy - 1, 0);
    const int tx1 = min((int)(baseTx + span), (int)tilesX0 - 1);
    const int ty1 = min((int)(baseTy + span), (int)maxTy - 1);
    for (int ty = ty0; ty <= ty1; ++ty)
    {
        for (int tx = tx0; tx <= tx1; ++tx)
        {
            if (gTileMask[(uint)ty * tilesX0 + (uint)tx] != 0u) return true;
        }
    }
    return false;
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint tid = gtid.y * 8u + gtid.x;
    if (tid == 0u) gsSkip = check_tile_active(gid.x, gid.y) ? 0u : 1u;
    GroupMemoryBarrierWithGroupSync();

    const uint ox = gid.x * 8u + gtid.x;
    const uint oy = gid.y * 8u + gtid.y;
    const uint inG = gInGroups;
    const uint outG = gOutGroups;

    if (gsSkip != 0u)
    {
        if (ox < gW && oy < gH)
        {
            const uint outBase = (oy * gW + ox) * outG;
            for (uint og = 0u; og < outG; ++og)
                gOut[outBase + og] = 0u;
        }
        return;
    }

    const bool isStride2 = (gFlags & 1u) != 0u;
    const bool useRes    = (gFlags & 2u) != 0u;
    const uint wStrideOC = 9u * inG;

    if (!isStride2)
    {
        // Cooperatively load 10x10 input tile into groupshared memory
        const int baseX = (int)(gid.x * 8u) - 1;
        const int baseY = (int)(gid.y * 8u) - 1;
        for (uint idx = tid; idx < 100u; idx += 64u)
        {
            const uint tx = idx % 10u;
            const uint ty = idx / 10u;
            const int ix = baseX + (int)tx;
            const int iy = baseY + (int)ty;
            const bool valid = (ix >= 0 && ix < (int)gInW && iy >= 0 && iy < (int)gInH);
            const uint srcBase = valid ? (((uint)iy * gInW + (uint)ix) * inG) : 0u;
            const uint dstBase = idx * inG;
            for (uint cg = 0u; cg < inG; ++cg)
                gsTile[dstBase + cg] = valid ? gIn[srcBase + cg] : 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        if (ox >= gW || oy >= gH) return;
        const uint outBase = (oy * gW + ox) * outG;

        for (uint og = 0u; og < outG; ++og)
        {
            const uint oc0 = og * 4u;
            int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            const uint wBase0 = gWeightOff + (oc0 + 0u) * wStrideOC;
            const uint wBase1 = gWeightOff + (oc0 + 1u) * wStrideOC;
            const uint wBase2 = gWeightOff + (oc0 + 2u) * wStrideOC;
            const uint wBase3 = gWeightOff + (oc0 + 3u) * wStrideOC;

            [unroll] for (uint ky = 0u; ky < 3u; ++ky)
            {
                const uint rowOff = (gtid.y + ky) * 10u + gtid.x;
                [unroll] for (uint kx = 0u; kx < 3u; ++kx)
                {
                    const uint kOff = (ky * 3u + kx) * inG;
                    const uint tOff = (rowOff + kx) * inG;
                    for (uint cg = 0u; cg < inG; ++cg)
                    {
                        const uint xv = gsTile[tOff + cg];
                        acc0 = dot4add_i8packed(xv, gWeight[wBase0 + kOff + cg], acc0);
                        acc1 = dot4add_i8packed(xv, gWeight[wBase1 + kOff + cg], acc1);
                        acc2 = dot4add_i8packed(xv, gWeight[wBase2 + kOff + cg], acc2);
                        acc3 = dot4add_i8packed(xv, gWeight[wBase3 + kOff + cg], acc3);
                    }
                }
            }
            float2 sb0 = gSB[gSbOff + oc0 + 0u];
            float2 sb1 = gSB[gSbOff + oc0 + 1u];
            float2 sb2 = gSB[gSbOff + oc0 + 2u];
            float2 sb3 = gSB[gSbOff + oc0 + 3u];
            float v0 = (float)acc0 * sb0.x + sb0.y;
            float v1 = (float)acc1 * sb1.x + sb1.y;
            float v2 = (float)acc2 * sb2.x + sb2.y;
            float v3 = (float)acc3 * sb3.x + sb3.y;
            if (useRes)
            {
                int4 rv = unpack_i8x4(gResidual[outBase + og]);
                v0 += (float)rv.x * gResScale;
                v1 += (float)rv.y * gResScale;
                v2 += (float)rv.z * gResScale;
                v3 += (float)rv.w * gResScale;
            }
            gOut[outBase + og] = pack_i8x4(
                quant_i8(v0, gOutInvScale, gLeaky),
                quant_i8(v1, gOutInvScale, gLeaky),
                quant_i8(v2, gOutInvScale, gLeaky),
                quant_i8(v3, gOutInvScale, gLeaky));
        }
    }
    else
    {
        if (ox >= gW || oy >= gH) return;
        const uint outBase = (oy * gW + ox) * outG;
        const int cx = (int)(ox * 2u);
        const int cy = (int)(oy * 2u);

        for (uint og = 0u; og < outG; ++og)
        {
            const uint oc0 = og * 4u;
            int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            const uint wBase0 = gWeightOff + (oc0 + 0u) * wStrideOC;
            const uint wBase1 = gWeightOff + (oc0 + 1u) * wStrideOC;
            const uint wBase2 = gWeightOff + (oc0 + 2u) * wStrideOC;
            const uint wBase3 = gWeightOff + (oc0 + 3u) * wStrideOC;

            [unroll] for (int ky = -1; ky <= 1; ++ky)
            {
                const int iy = cy + ky;
                if (iy < 0 || iy >= (int)gInH) continue;
                [unroll] for (int kx = -1; kx <= 1; ++kx)
                {
                    const int ix = cx + kx;
                    if (ix < 0 || ix >= (int)gInW) continue;
                    const uint kOff = ((uint)(ky + 1) * 3u + (uint)(kx + 1)) * inG;
                    const uint srcBase = ((uint)iy * gInW + (uint)ix) * inG;
                    for (uint cg = 0u; cg < inG; ++cg)
                    {
                        const uint xv = gIn[srcBase + cg];
                        acc0 = dot4add_i8packed(xv, gWeight[wBase0 + kOff + cg], acc0);
                        acc1 = dot4add_i8packed(xv, gWeight[wBase1 + kOff + cg], acc1);
                        acc2 = dot4add_i8packed(xv, gWeight[wBase2 + kOff + cg], acc2);
                        acc3 = dot4add_i8packed(xv, gWeight[wBase3 + kOff + cg], acc3);
                    }
                }
            }
            float2 sb0 = gSB[gSbOff + oc0 + 0u];
            float2 sb1 = gSB[gSbOff + oc0 + 1u];
            float2 sb2 = gSB[gSbOff + oc0 + 2u];
            float2 sb3 = gSB[gSbOff + oc0 + 3u];
            gOut[outBase + og] = pack_i8x4(
                quant_i8((float)acc0 * sb0.x + sb0.y, gOutInvScale, gLeaky),
                quant_i8((float)acc1 * sb1.x + sb1.y, gOutInvScale, gLeaky),
                quant_i8((float)acc2 * sb2.x + sb2.y, gOutInvScale, gLeaky),
                quant_i8((float)acc3 * sb3.x + sb3.y, gOutInvScale, gLeaky));
        }
    }
}
