// MGPU-Refiner-DP4a FP32 Output Head (HLSL SM 6.4):
// Projects final 16 INT8 channels (480x270) -> RGBA16F (.rgb = bounded perceptual delta [-0.35,+0.35], .a = learned refine alpha [0,1]).
// Uses dot4add_i8packed + per-channel FP32 dequant scale & bias!

cbuffer HeadCB : register(b0)
{
    uint gW;
    uint gH;
    uint gInGroups;     // 4 (16 channels)
    uint gTilesX;
    uint gWeightOff;    // uint32 offset into packed weight buffer ([4][gInGroups])
    uint gSbOff;        // float2 offset into scale+bias buffer ([4])
    float gMaxDelta;    // 0.35
    float gPad0;
};

StructuredBuffer<uint>   gIn       : register(t0);
StructuredBuffer<uint>   gWeight   : register(t1);
StructuredBuffer<float2> gSB       : register(t2);
StructuredBuffer<uint>   gTileMask : register(t3);
RWTexture2D<float4>      gDeltaOut : register(u0); // 480x270 RGBA16F

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint x = gid.x * 8u + gtid.x;
    const uint y = gid.y * 8u + gtid.y;
    if (x >= gW || y >= gH) return;

    if (gTileMask[gid.y * gTilesX + gid.x] == 0u)
    {
        gDeltaOut[uint2(x, y)] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    const uint inG = gInGroups;
    const uint base = (y * gW + x) * inG;
    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    const uint w0 = gWeightOff + 0u * inG;
    const uint w1 = gWeightOff + 1u * inG;
    const uint w2 = gWeightOff + 2u * inG;
    const uint w3 = gWeightOff + 3u * inG;

    for (uint cg = 0u; cg < inG; ++cg)
    {
        const uint xv = gIn[base + cg];
        acc0 = dot4add_i8packed(xv, gWeight[w0 + cg], acc0);
        acc1 = dot4add_i8packed(xv, gWeight[w1 + cg], acc1);
        acc2 = dot4add_i8packed(xv, gWeight[w2 + cg], acc2);
        acc3 = dot4add_i8packed(xv, gWeight[w3 + cg], acc3);
    }

    float2 sb0 = gSB[gSbOff + 0u];
    float2 sb1 = gSB[gSbOff + 1u];
    float2 sb2 = gSB[gSbOff + 2u];
    float2 sb3 = gSB[gSbOff + 3u];
    float3 dRgb = tanh(float3((float)acc0 * sb0.x + sb0.y,
                              (float)acc1 * sb1.x + sb1.y,
                              (float)acc2 * sb2.x + sb2.y)) * gMaxDelta;
    float alpha = 1.0 / (1.0 + exp(-clamp((float)acc3 * sb3.x + sb3.y, -12.0, 12.0)));
    gDeltaOut[uint2(x, y)] = float4(dRgb, alpha);
}
