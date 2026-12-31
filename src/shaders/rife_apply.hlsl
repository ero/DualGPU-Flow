// RIFE v4.25-lite DP4a — Native Full-Res HDR-Safe Backwarp + Sigmoid Occlusion Fusion + Static HUD Guard
// Warps the ORIGINAL full-precision HDR10 PQ / scRGB / SDR textures directly -> zero color/HDR shift!

cbuffer RifeApplyCB : register(b0)
{
    uint  gFullW;
    uint  gFullH;
    float gFlowScaleX;  // (float)full_w / (float)w_work
    float gFlowScaleY;  // (float)full_h / (float)h_work
    float gHudGuard;    // 0.0 = off, 1.0 = default static UI protection
    float gTimestep;    // t in (0, 1)
    float gInvFullW;
    float gInvFullH;
    float gWorkW;
    float gWorkH;
    uint  gPad0;
    uint  gPad1;
};

Texture2D<float4>   gPrevReal : register(t0);
Texture2D<float4>   gCurrReal : register(t1);
Texture2D<float4>   gFlow     : register(t2);
Texture2D<float>    gMask     : register(t3);
RWTexture2D<float4> gOut      : register(u0);
SamplerState        sLin      : register(s0);

float3 safe3(float3 v)
{
    return (any(isnan(v)) || any(isinf(v))) ? float3(0.0, 0.0, 0.0) : max(v, 0.0);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gFullW || id.y >= gFullH) return;

    const float2 uv = (float2(id.xy) + 0.5f) * float2(gInvFullW, gInvFullH);
    uint fw = 1u, fh = 1u;
    gFlow.GetDimensions(fw, fh);
    const float2 invFt = float2(1.0f / (float)fw, 1.0f / (float)fh);
    const float2 fuv = clamp(uv * float2(gWorkW, gWorkH) * invFt, 0.5f * invFt, (float2(gWorkW, gWorkH) - 0.5f) * invFt);
    const float4 fl = gFlow.SampleLevel(sLin, fuv, 0);
    float2 f0 = fl.xy * float2(gFlowScaleX, gFlowScaleY);
    float2 f1 = fl.zw * float2(gFlowScaleX, gFlowScaleY);
    if (any(isnan(f0)) || any(isinf(f0))) f0 = float2(0.0f, 0.0f);
    if (any(isnan(f1)) || any(isinf(f1))) f1 = float2(0.0f, 0.0f);

    const float2 uv0 = uv + f0 * float2(gInvFullW, gInvFullH);
    const float2 uv1 = uv + f1 * float2(gInvFullW, gInvFullH);

    const float3 w0 = safe3(gPrevReal.SampleLevel(sLin, uv0, 0).rgb);
    const float3 w1 = safe3(gCurrReal.SampleLevel(sLin, uv1, 0).rgb);

    float mk = gMask.SampleLevel(sLin, fuv, 0);
    if (isnan(mk) || isinf(mk)) mk = 0.0f;
    const float m = 1.0f / (1.0f + exp(-clamp(mk, -16.0f, 16.0f)));
    float3 outRgb = w0 * m + w1 * (1.0f - m);

    // Lightweight static-HUD guard: crisp unwarped UI/minimap/text preservation without extra passes
    if (gHudGuard > 0.01f)
    {
        const float3 pRaw = safe3(gPrevReal.Load(int3(id.xy, 0)).rgb);
        const float3 cRaw = safe3(gCurrReal.Load(int3(id.xy, 0)).rgb);
        const float rawDiff = max(max(abs(pRaw.r - cRaw.r), abs(pRaw.g - cRaw.g)), abs(pRaw.b - cRaw.b));
        const float flMag = length(f0) + length(f1);
        const float staticCol = 1.0f - smoothstep(0.008f, 0.032f / max(gHudGuard, 0.25f), rawDiff);
        const float staticFl  = 1.0f - smoothstep(0.35f, 1.80f, flMag);
        // Also protect high-contrast static text/icons even when background moves slightly behind them
        const float lum = dot(cRaw, float3(0.299f, 0.587f, 0.114f));
        const float hudW = saturate(staticCol * max(staticFl, 0.65f * step(0.15f, lum)) * saturate(gHudGuard));
        outRgb = lerp(outRgb, cRaw, hudW);
    }

    gOut[id.xy] = float4(safe3(outRgb), 1.0f);
}
