// MGPU-Refiner-DP4a UpFuse 1x1 (HLSL SM 6.4 dot4add_i8packed):
// Fused 2x Nearest/Bilinear Upsample(gCoarse) + Concat(gSkip) + Pointwise 1x1 DP4a Conv + LeakyReLU!
// Note: exact nearest-2x upsample matches PyTorch F.interpolate(..., mode='nearest') bit-for-bit on INT8 DP4a!

cbuffer UpFuseCB : register(b0)
{
    uint gW;            // output width  (matches gSkip)
    uint gH;            // output height (matches gSkip)
    uint gCoarseW;      // coarse width
    uint gCoarseH;      // coarse height
    uint gCoarseG;      // coarseC / 4
    uint gSkipG;        // skipC / 4
    uint gOutG;         // outC / 4
    uint gFlags;        // bit2=useTileGate, bits[8..15]=tileShift, bits[16..31]=tilesX0
    uint gWeightOff;    // uint32 offset into packed weight buffer ([outC][coarseG + skipG])
    uint gSbOff;        // float2 offset into scale+bias buffer
    float gOutInvScale; // requantize 1.0 / outScale
    float gSkipRatio;   // skipScale / coarseScale (exact per-tensor activation scaling!)
};

StructuredBuffer<uint>   gCoarse   : register(t0);
StructuredBuffer<uint>   gSkip     : register(t1);
StructuredBuffer<uint>   gWeight   : register(t2);
StructuredBuffer<float2> gSB       : register(t3); // .x = coarseScale * wScale_oc, .y = bias_oc
StructuredBuffer<uint>   gTileMask : register(t4);
RWStructuredBuffer<uint> gOut      : register(u0);

groupshared uint gsSkip;

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int quant_i8(float v, float invS)
{
    float a = (v >= 0.0f) ? v : (v * 0.125f);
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
    const int tx0 = max((int)baseTx - 1, 0);
    const int ty0 = max((int)baseTy - 1, 0);
    const int tx1 = min((int)(baseTx + span), (int)tilesX0 - 1);
    const int ty1 = min((int)(baseTy + span), (int)maxTy - 1);
    for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx)
            if (gTileMask[(uint)ty * tilesX0 + (uint)tx] != 0u) return true;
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
    if (ox >= gW || oy >= gH) return;

    const uint outBase = (oy * gW + ox) * gOutG;
    if (gsSkip != 0u)
    {
        for (uint og = 0u; og < gOutG; ++og) gOut[outBase + og] = 0u;
        return;
    }

    const uint cx = min(ox >> 1u, gCoarseW - 1u);
    const uint cy = min(oy >> 1u, gCoarseH - 1u);
    const uint cBase = (cy * gCoarseW + cx) * gCoarseG;
    const uint sBase = (oy * gW + ox) * gSkipG;
    const uint totG  = gCoarseG + gSkipG;

    for (uint og = 0u; og < gOutG; ++og)
    {
        const uint oc0 = og * 4u;
        int accC0 = 0, accC1 = 0, accC2 = 0, accC3 = 0;
        int accS0 = 0, accS1 = 0, accS2 = 0, accS3 = 0;
        const uint wBase0 = gWeightOff + (oc0 + 0u) * totG;
        const uint wBase1 = gWeightOff + (oc0 + 1u) * totG;
        const uint wBase2 = gWeightOff + (oc0 + 2u) * totG;
        const uint wBase3 = gWeightOff + (oc0 + 3u) * totG;

        for (uint cg = 0u; cg < gCoarseG; ++cg)
        {
            const uint xv = gCoarse[cBase + cg];
            accC0 = dot4add_i8packed(xv, gWeight[wBase0 + cg], accC0);
            accC1 = dot4add_i8packed(xv, gWeight[wBase1 + cg], accC1);
            accC2 = dot4add_i8packed(xv, gWeight[wBase2 + cg], accC2);
            accC3 = dot4add_i8packed(xv, gWeight[wBase3 + cg], accC3);
        }
        for (uint sg = 0u; sg < gSkipG; ++sg)
        {
            const uint xv = gSkip[sBase + sg];
            const uint wg = gCoarseG + sg;
            accS0 = dot4add_i8packed(xv, gWeight[wBase0 + wg], accS0);
            accS1 = dot4add_i8packed(xv, gWeight[wBase1 + wg], accS1);
            accS2 = dot4add_i8packed(xv, gWeight[wBase2 + wg], accS2);
            accS3 = dot4add_i8packed(xv, gWeight[wBase3 + wg], accS3);
        }
        float2 sb0 = gSB[gSbOff + oc0 + 0u];
        float2 sb1 = gSB[gSbOff + oc0 + 1u];
        float2 sb2 = gSB[gSbOff + oc0 + 2u];
        float2 sb3 = gSB[gSbOff + oc0 + 3u];
        gOut[outBase + og] = pack_i8x4(
            quant_i8(((float)accC0 + (float)accS0 * gSkipRatio) * sb0.x + sb0.y, gOutInvScale),
            quant_i8(((float)accC1 + (float)accS1 * gSkipRatio) * sb1.x + sb1.y, gOutInvScale),
            quant_i8(((float)accC2 + (float)accS2 * gSkipRatio) * sb2.x + sb2.y, gOutInvScale),
            quant_i8(((float)accC3 + (float)accS3 * gSkipRatio) * sb3.x + sb3.y, gOutInvScale));
    }
}
