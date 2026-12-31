// MGPU-Refiner-DP4a Full-Res Depth-Bilateral & HUD-Safe Residual Apply (HLSL SM 6.4):
// Applies quarter-res DP4a neural disocclusion/edge residual ONLY on disoccluded/uncertain/moving-edge pixels!
// Static pixels & HUD pixels early-out -> 100% bit-exact untouched, zero global blur, HDR10 PQ + scRGB safe!

cbuffer ApplyCB : register(b0)
{
    uint gW;            // full-res width  (1920)
    uint gH;            // full-res height (1080)
    uint gQW;           // quarter-res width  (480)
    uint gQH;           // quarter-res height (270)
    float gStrength;    // user strength (default 1.0)
    float gDepthMode;   // 0=none, 1=standard, 2=inverted
    float gHudGuard;    // 0..1.5
    float gPad0;
};

Texture2D<float4> gDeltaQ   : register(t0); // 480x270 RGBA16F (.rgb=perceptual delta, .a=learned alpha)
Texture2D<float4> gSplatBi  : register(t1); // 960x540 Softmax Splat (.xy=mvPx, .z=z_near, .w=hole)
Texture2D<float4> gFlowMeta : register(t2); // 480x270 (.x=occP, .y=occC, .z=conf, .w=hud)
Texture2D<float>  gDepth    : register(t3); // 1920x1080 depth
Texture2D<float>  gHudMask  : register(t4); // 480x270 persistent static HUD mask
RWTexture2D<float4> gSynth  : register(u0); // 1920x1080 in-place synthesized output!

SamplerState sLin : register(s0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gW || id.y >= gH) return;
    if (gStrength <= 0.005) return;

    const float2 uv = (float2(id.xy) + 0.5) * float2(1.0 / (float)gW, 1.0 / (float)gH);

    // Fast HUD exclusion check
    float hud = 0.0;
    if (gHudGuard > 0.01)
        hud = saturate(max(gHudMask.SampleLevel(sLin, uv, 0), gFlowMeta.SampleLevel(sLin, uv, 0).w) * gHudGuard);
    if (hud > 0.85) return;

    float4 sp = gSplatBi.SampleLevel(sLin, uv, 0);
    float4 meta = gFlowMeta.SampleLevel(sLin, uv, 0);
    float hole = saturate(sp.w);
    float occ  = max(saturate(meta.x), saturate(meta.y));
    float unc  = saturate(1.0 - meta.z);
    float mvGate = smoothstep(0.45, 2.2, length(sp.xy));

    float gate = max(smoothstep(0.06, 0.40, hole),
                     max(smoothstep(0.14, 0.55, occ),
                         smoothstep(0.18, 0.65, unc) * mvGate * 0.85));
    // Suppress neural residual on hard scene cuts (meta.z ~ 0) & protected HUD pixels
    gate *= smoothstep(0.03, 0.14, meta.z) * (1.0 - smoothstep(0.25, 0.80, hud));
    if (gate < 0.005) return;

    // Depth-guided bilateral upsample of quarter-res DP4a residual -> crisp 1-pixel silhouettes!
    float2 qSz = float2((float)gQW, (float)gQH);
    float2 qPos = uv * qSz - 0.5;
    int2 qMax = int2((int)gQW - 1, (int)gQH - 1);
    int2 q0 = clamp(int2(floor(qPos)), int2(0, 0), qMax);
    int2 q1 = clamp(q0 + int2(1, 1), int2(0, 0), qMax);
    float2 bf = saturate(qPos - float2(q0));
    float bw[4] = { (1.0 - bf.x) * (1.0 - bf.y), bf.x * (1.0 - bf.y), (1.0 - bf.x) * bf.y, bf.x * bf.y };
    int2 qc[4]  = { int2(q0.x, q0.y), int2(q1.x, q0.y), int2(q0.x, q1.y), int2(q1.x, q1.y) };

    float dPx = sp.z;
    bool hasD = (gDepthMode > 0.5);
    if (hasD)
    {
        uint dw = 0u, dh = 0u;
        gDepth.GetDimensions(dw, dh);
        if (dw > 0u && dh > 0u)
        {
            int2 dp = clamp(int2(uv * float2((float)dw, (float)dh)), int2(0, 0), int2((int)dw - 1, (int)dh - 1));
            float rawD = saturate(gDepth.Load(int3(dp, 0)));
            dPx = sqrt((gDepthMode > 1.5) ? rawD : (1.0 - rawD));
        }
        else hasD = false;
    }

    float4 sumD = float4(0.0, 0.0, 0.0, 0.0);
    float sumW = 0.0;
    [unroll] for (int i = 0; i < 4; ++i)
    {
        float4 dq = gDeltaQ.Load(int3(qc[i], 0));
        float w = bw[i] + 1e-4;
        if (hasD)
        {
            float2 quv = (float2(qc[i]) + 0.5) / qSz;
            float qz = gSplatBi.SampleLevel(sLin, quv, 0).z;
            w *= exp(-6.0 * abs(qz - dPx));
        }
        sumD += dq * w;
        sumW += w;
    }
    float4 delta = (sumW > 1e-5) ? (sumD / sumW) : float4(0.0, 0.0, 0.0, 0.0);
    float eff = saturate(delta.a * gate * gStrength);
    if (eff < 0.004) return;

    float4 src = gSynth[id.xy];
    float3 c = (any(isnan(src.rgb)) || any(isinf(src.rgb))) ? float3(0.0, 0.0, 0.0) : max(src.rgb, 0.0);
    // HDR10_PQ + scRGB safe bounded residual refinement: prevents 1/(1-lum) brightness explosion & chroma shift!
    const float3 lumaW = float3(0.299, 0.587, 0.114);
    float lum = dot(c, lumaW);
    float3 dRaw = delta.rgb * eff * (0.35 + 0.65 * saturate(lum));
    float dLum = dot(dRaw, lumaW);
    float3 dChr = dRaw - dLum;
    float chrLen = length(dChr);
    if (chrLen > 0.040) dChr *= (0.040 / chrLen);
    float3 cNew = clamp(c + dLum + dChr, max(c * 0.72 - 0.03, 0.0), c * 1.28 + 0.04);
    gSynth[id.xy] = float4(max(cNew, 0.0), src.a);
}
