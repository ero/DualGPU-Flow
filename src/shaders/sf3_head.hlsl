// StatFusion-DP4a v3.0 — Fast Shared-Memory FP32 1x1 Physics Heads (Flow2, Flow1, Final20)
// Caches ALL head weights & biases (<= 500 floats = 2 KB!) into groupshared float gsW[500] ONCE per 8x8 threadgroup
// -> eliminates 250 MILLION global memory loads per subframe in Mode 2!

cbuffer HeadCB : register(b0)
{
    uint  gW;           // 240 / 480 / 960
    uint  gH;           // 135 / 270 / 540
    uint  gInGroups;    // 16 (64ch) / 10 (40ch) / 6 (24ch)
    uint  gMode;        // 0 = flow2 (64->4), 1 = flow1 (40->4), 2 = final20 (24->20)
    uint  gWeightOff;   // float offset in gHeadW
    uint  gBiasOff;     // float offset in gHeadW (biases right after weights)
    float gInScale;     // dequant scale of quantized feature buffer
    float gT;           // target time t
    float gMvDispToL0X; // w0 / full_w
    float gMvDispToL0Y; // h0 / full_h
    uint  gFlags;       // bit0 = hasBgCache, bit1 = reset
    float gPad;
};

StructuredBuffer<uint>  gFeat      : register(t0);
StructuredBuffer<float> gHeadW     : register(t1);
Texture2D<float4>       gFlowIn    : register(t2);
Texture2D<float4>       gSplatMv   : register(t3);
Texture2D<float4>       gFlowMeta  : register(t4);
Texture2D<float>        gHudCue    : register(t5);
Texture2D<float4>       gBgCache   : register(t6);

RWTexture2D<float4> gOut0 : register(u0);
RWTexture2D<float4> gOut1 : register(u1);
RWTexture2D<float4> gOut2 : register(u2);
RWTexture2D<float4> gOut3 : register(u3);
RWTexture2D<float4> gOut4 : register(u4);

SamplerState sLin : register(s0);

// 500 floats = 2,000 bytes (max occupancy on Pascal GP106!)
groupshared float gsW[500];

float4 unpack_f4(uint p, float sc)
{
    return float4((float)((int)(p << 24) >> 24), (float)((int)(p << 16) >> 24),
                  (float)((int)(p << 8)  >> 24), (float)((int)(p)       >> 24)) * sc;
}

float eval_linear_smem(uint featBase, uint oc, uint inG, uint bRelOff)
{
    const uint inC = inG * 4u;
    const uint wb  = oc * inC;
    float sum = gsW[bRelOff + oc];
    for (uint g = 0u; g < inG; ++g)
    {
        float4 xv = unpack_f4(gFeat[featBase + g], gInScale);
        uint wo = wb + g * 4u;
        sum += dot(xv, float4(gsW[wo + 0u], gsW[wo + 1u], gsW[wo + 2u], gsW[wo + 3u]));
    }
    return sum;
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 id : SV_DispatchThreadID)
{
    const uint tid = gtid.y * 8u + gtid.x;
    const uint outC = (gMode == 2u) ? 20u : 4u;
    const uint bRelOff = gInGroups * 4u * outC;
    const uint totalF  = bRelOff + outC;

    // Cooperatively load ALL weights + biases into 2 KB shared memory (8 floats/thread!)
    for (uint i = tid; i < totalF; i += 64u)
        gsW[i] = gHeadW[gWeightOff + i];
    GroupMemoryBarrierWithGroupSync();

    if (id.x >= gW || id.y >= gH) return;
    const float2 inv = float2(1.0 / (float)gW, 1.0 / (float)gH);
    const float2 uv  = (float2(id.xy) + 0.5) * inv;
    const uint featBase = (id.y * gW + id.x) * gInGroups;

    if (gMode == 0u)
    {
        float2 mvL0 = gFlowIn.SampleLevel(sLin, uv, 0).xy * float2(gMvDispToL0X, gMvDispToL0Y);
        if (any(isnan(mvL0)) || any(isinf(mvL0))) mvL0 = float2(0.0, 0.0);
        float2 mvL2 = mvL0 * 0.25;
        float2 dP = 20.0 * tanh(float2(eval_linear_smem(featBase, 0u, gInGroups, bRelOff),
                                       eval_linear_smem(featBase, 1u, gInGroups, bRelOff)));
        float2 dC = 20.0 * tanh(float2(eval_linear_smem(featBase, 2u, gInGroups, bRelOff),
                                       eval_linear_smem(featBase, 3u, gInGroups, bRelOff)));
        gOut0[id.xy] = float4(gT * mvL2 + dP, -(1.0 - gT) * mvL2 + dC);
        return;
    }

    if (gMode == 1u)
    {
        float4 prevF = gFlowIn.SampleLevel(sLin, uv, 0) * 2.0;
        float2 dP = 8.0 * tanh(float2(eval_linear_smem(featBase, 0u, gInGroups, bRelOff),
                                      eval_linear_smem(featBase, 1u, gInGroups, bRelOff)));
        float2 dC = 8.0 * tanh(float2(eval_linear_smem(featBase, 2u, gInGroups, bRelOff),
                                      eval_linear_smem(featBase, 3u, gInGroups, bRelOff)));
        gOut0[id.xy] = float4(prevF.xy + dP, prevF.zw + dC);
        return;
    }

    // Mode 2: Final 20-channel Physics Head @ 960x540 (100% on-chip shared-memory weights!)
    if ((gFlags & 2u) != 0u)
    {
        gOut0[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        gOut1[id.xy] = float4(0.0, 1.0, 0.0, 0.0);
        gOut2[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        gOut3[id.xy] = float4(1.0, 0.0, 0.0, 0.0);
        gOut4[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float4 x0 = unpack_f4(gFeat[featBase + 0u], gInScale);
    float4 x1 = unpack_f4(gFeat[featBase + 1u], gInScale);
    float4 x2 = unpack_f4(gFeat[featBase + 2u], gInScale);
    float4 x3 = unpack_f4(gFeat[featBase + 3u], gInScale);
    float4 x4 = unpack_f4(gFeat[featBase + 4u], gInScale);
    float4 x5 = unpack_f4(gFeat[featBase + 5u], gInScale);

    float raw[20];
    [unroll] for (uint oc = 0u; oc < 20u; ++oc)
    {
        uint wb = oc * 24u;
        float s = gsW[480u + oc];
        s += dot(x0, float4(gsW[wb + 0u],  gsW[wb + 1u],  gsW[wb + 2u],  gsW[wb + 3u]));
        s += dot(x1, float4(gsW[wb + 4u],  gsW[wb + 5u],  gsW[wb + 6u],  gsW[wb + 7u]));
        s += dot(x2, float4(gsW[wb + 8u],  gsW[wb + 9u],  gsW[wb + 10u], gsW[wb + 11u]));
        s += dot(x3, float4(gsW[wb + 12u], gsW[wb + 13u], gsW[wb + 14u], gsW[wb + 15u]));
        s += dot(x4, float4(gsW[wb + 16u], gsW[wb + 17u], gsW[wb + 18u], gsW[wb + 19u]));
        s += dot(x5, float4(gsW[wb + 20u], gsW[wb + 21u], gsW[wb + 22u], gsW[wb + 23u]));
        raw[oc] = s;
    }

    float4 f1Up = gFlowIn.SampleLevel(sLin, uv, 0) * 2.0;
    float2 flowP = f1Up.xy + 4.0 * tanh(float2(raw[0], raw[1]));
    float2 flowC = f1Up.zw + 4.0 * tanh(float2(raw[2], raw[3]));
    gOut0[id.xy] = float4(flowP, flowC);

    const float4 sp = gSplatMv.SampleLevel(sLin, uv, 0);
    float2 mvL0 = sp.xy * float2(gMvDispToL0X, gMvDispToL0Y);
    if (any(isnan(mvL0)) || any(isinf(mvL0))) mvL0 = float2(0.0, 0.0);
    const float holeW = saturate(isnan(sp.w) ? 0.0 : sp.w);
    const float2 uvP0 = uv + gT * mvL0 * inv;
    const float2 uvC0 = uv - (1.0 - gT) * mvL0 * inv;
    const bool oobP = (uvP0.x < 0.0 || uvP0.x > 1.0 || uvP0.y < 0.0 || uvP0.y > 1.0);
    const bool oobC = (uvC0.x < 0.0 || uvC0.x > 1.0 || uvC0.y < 0.0 || uvC0.y > 1.0);

    const float occP  = saturate(gFlowMeta.SampleLevel(sLin, saturate(uvC0), 0).x);
    const float occC  = saturate(gFlowMeta.SampleLevel(sLin, saturate(uvP0), 0).y);
    const float hudH  = saturate(gHudCue.SampleLevel(sLin, uv, 0));
    const float srcHp = saturate(gHudCue.SampleLevel(sLin, saturate(uvP0), 0));
    const float srcHc = saturate(gHudCue.SampleLevel(sLin, saturate(uvC0), 0));
    const bool hasBg  = ((gFlags & 1u) != 0u) && (gBgCache.SampleLevel(sLin, uv, 0).a > 0.35);

    // v0.9.7b: Strong single-side occlusion rejection prevents soft 35% double-exposure past-object ghosting!
    const float cleanOccP = occP * (1.0 - 0.85 * occC);
    const float cleanOccC = occC * (1.0 - 0.85 * occP);
    float lP   = log(max(1.0 - gT, 0.05)) - 2.0 * occP - 4.5 * cleanOccP - 3.5 * srcHp + raw[4] + ((oobP && !oobC) ? -1e4 : 0.0);
    float lC   = log(max(gT, 0.05))       - 2.0 * occC - 4.5 * cleanOccC - 3.5 * srcHc + raw[5] + ((oobC && !oobP) ? -1e4 : 0.0);
    float lBG  = -2.5 + 1.5 * holeW + 1.5 * min(srcHp, srcHc) + raw[6] + (hasBg ? 0.0 : -1e4);
    float lRAW = -3.0 + 6.5 * hudH + raw[7];

    float mL = max(max(lP, lC), max(lBG, lRAW));
    float eP = exp(lP - mL), eC = exp(lC - mL), eBG = exp(lBG - mL), eR = exp(lRAW - mL);
    float invSum = 1.0 / max(eP + eC + eBG + eR, 1e-6);
    gOut1[id.xy] = float4(eP, eC, eBG, eR) * invSum;

    float dk[9];
    float meanK = 0.0;
    [unroll] for (int i = 0; i < 9; ++i)
    {
        dk[i] = 0.45 * tanh(raw[8 + i]);
        meanK += dk[i];
    }
    meanK *= (1.0 / 9.0);
    [unroll] for (int i = 0; i < 9; ++i)
        dk[i] = ((i == 4) ? 1.0 : 0.0) + (dk[i] - meanK);

    gOut2[id.xy] = float4(dk[0], dk[1], dk[2], dk[3]);
    gOut3[id.xy] = float4(dk[4], dk[5], dk[6], dk[7]);

    float3 drgb = 0.24 * tanh(float3(raw[17], raw[18], raw[19]));
    gOut4[id.xy] = float4(dk[8], drgb.r, drgb.g, drgb.b);
}
