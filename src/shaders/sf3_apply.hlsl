// StatFusion-DP4a v3.0 — Native 1920x1080 Full-Resolution Synthesis + Fused Shared-Memory Adaptive 3x3 Local Kernel!
// Zero extra 1080p intermediate texture: computes 10x10 Bayesian-fused native 1080p tile into groupshared float3 gsFused[100],
// then applies the per-pixel sum-to-1 signed 3x3 Adaptive Kernel + dRGB and writes razor-sharp 1080p HDR10 PQ to gOut!

cbuffer ApplyCB : register(b0)
{
    uint  gW;           // full display width  (1920)
    uint  gH;           // full display height (1080)
    float gInvW0;       // 1.0 / 960.0 (converts L0-px refined flow directly to exact normalized UV offset!)
    float gInvH0;       // 1.0 / 540.0
    float gT;           // target time t
    float gStrength;    // live neural blend strength (default 1.0)
    uint  gFlags;       // bit0 = hasBgCache, bit1 = hasDepth
    float gPad;
};

Texture2D<float4> gPrev    : register(t0); // native 1920x1080 prev real HDR10 PQ
Texture2D<float4> gCurr    : register(t1); // native 1920x1080 curr real HDR10 PQ
Texture2D<float4> gBgCache : register(t2); // native 1920x1080 temporal BG cache
Texture2D<float4> gFlow    : register(t3); // 960x540 refined (flowP.xy, flowC.xy) in L0 pixels
Texture2D<float4> gWeights : register(t4); // 960x540 Bayesian Softmax (wP, wC, wBG, wRAW)
Texture2D<float4> gK03     : register(t5); // 960x540 adaptive kernel k0..k3
Texture2D<float4> gK47     : register(t6); // 960x540 adaptive kernel k4..k7
Texture2D<float4> gK8Drgb  : register(t7); // 960x540 (k8, dRGB.r, dRGB.g, dRGB.b)
Texture2D<float>  gPrevZ   : register(t8); // 640x360 sqrt(nearness) of Prev real frame
Texture2D<float>  gCurrZ   : register(t9); // 640x360 sqrt(nearness) of Curr real frame
Texture2D<float4> gSplatMv : register(t10);// 640x360 SoftmaxSplat (.xy=mv, .z=spZ target depth, .w=holeW)

RWTexture2D<float4> gOut   : register(u0); // native 1920x1080 HDR10 PQ output

SamplerState sLin : register(s0);

// 10x10 tile x 12 bytes = 1,200 bytes -> max warp occupancy on GTX 1060!
groupshared float3 gsFused[100];

float3 safe3(float3 v) { return (any(isnan(v)) || any(isinf(v))) ? float3(0.0, 0.0, 0.0) : max(v, 0.0); }

float3 eval_fused_at(int2 px, float2 invFull)
{
    int2 cl = clamp(px, int2(0, 0), int2((int)gW - 1, (int)gH - 1));
    float2 uv = (float2(cl) + 0.5) * invFull;

    // v0.9.9: Silhouette-exact flow & weight fetch (eliminates 3-px 640x360 bilinear MV bleed around moving NPCs!)
    float4 fl = gFlow.SampleLevel(sLin, uv, 0);
    float4 w  = gWeights.SampleLevel(sLin, uv, 0);
    float4 sp = float4(0.0, 0.0, 0.0, 0.0);
    if ((gFlags & 2u) != 0u)
    {
        uint spW = 0u, spH = 0u;
        gSplatMv.GetDimensions(spW, spH);
        if (spW > 0u && spH > 0u)
        {
            float2 spSz = float2((float)spW, (float)spH);
            int2 spMax = int2((int)spW - 1, (int)spH - 1);
            int2 spPx = clamp(int2(uv * spSz), int2(0, 0), spMax);
            sp = gSplatMv.Load(int3(spPx, 0));
            float2 spPos = uv * spSz - 0.5;
            int2 sp0 = clamp(int2(floor(spPos)), int2(0, 0), spMax);
            int2 sp1 = clamp(sp0 + int2(1, 1), int2(0, 0), spMax);
            float z00 = gSplatMv.Load(int3(sp0.x, sp0.y, 0)).z;
            float z10 = gSplatMv.Load(int3(sp1.x, sp0.y, 0)).z;
            float z01 = gSplatMv.Load(int3(sp0.x, sp1.y, 0)).z;
            float z11 = gSplatMv.Load(int3(sp1.x, sp1.y, 0)).z;
            float zSpan = max(max(z00, z10), max(z01, z11)) - min(min(z00, z10), min(z01, z11));
            if (zSpan > 0.065)
            {
                uint flW = 0u, flH = 0u;
                gFlow.GetDimensions(flW, flH);
                if (flW > 0u && flH > 0u)
                {
                    int2 flPx = clamp(int2(uv * float2((float)flW, (float)flH)), int2(0, 0), int2((int)flW - 1, (int)flH - 1));
                    fl = gFlow.Load(int3(flPx, 0));
                    w  = gWeights.Load(int3(flPx, 0));
                }
            }
        }
    }
    // Re-normalize bilinearly upsampled weights for exact energy conservation
    w = max(w, 0.0);
    float ws = w.x + w.y + w.z + w.w;
    w = (ws > 1e-5) ? (w / ws) : float4(1.0 - gT, gT, 0.0, 0.0);

    float2 uvP = saturate(uv + fl.xy * float2(gInvW0, gInvH0));
    float2 uvC = saturate(uv + fl.zw * float2(gInvW0, gInvH0));

    float effBg = 0.0;
    float3 bgCol = float3(0.0, 0.0, 0.0);
    if (w.z > 1e-4 && (gFlags & 1u) != 0u)
    {
        // v0.9.5 FIX: Alpha-gated unpremultiplied gBgCache read — eliminates black outlines around moving objects!
        float4 bg4 = gBgCache.SampleLevel(sLin, uv, 0);
        float bgA = (!isnan(bg4.a) && !isinf(bg4.a)) ? saturate(bg4.a) : 0.0;
        effBg = w.z * smoothstep(0.35, 0.65, bgA);
        if (effBg > 1e-4)
            bgCol = safe3(bg4.rgb / max(bgA, 1e-4));
    }
    // Re-distribute any rejected w.z proportionally onto (w.x, w.y, w.w) so weights always conserve energy = 1.0!
    float remW = w.x + w.y + w.w;
    float scRem = (remW > 1e-5) ? ((1.0 - effBg) / remW) : 0.0;
    float wx = w.x * scRem;
    float wy = w.y * scRem;
    float ww = w.w * scRem;
    if (remW <= 1e-5 && effBg < 0.999)
    {
        wx = (1.0 - effBg) * (1.0 - gT);
        wy = (1.0 - effBg) * gT;
    }

    float3 acc = float3(0.0, 0.0, 0.0);
    float pairW = wx + wy;
    if (pairW > 1e-4)
    {
        float3 cP = safe3(gPrev.SampleLevel(sLin, uvP, 0).rgb);
        float3 cC = safe3(gCurr.SampleLevel(sLin, uvC, 0).rgb);

        // v0.9.9: Dual Continuous Depth-Visibility Ordering (Solid Surfaces + Disocclusion Holes, 2x-6x Safe!)
        // - Un-smeared point-sampled spZ / zP / zC on silhouettes -> ZERO mid-air phantom depths!
        // - Far-side disocclusion hole ordering -> removes double-exposure past-object ghosts cleanly!
        // - Phase-invariant depth override ONLY when depth clearly decides (occDepth -> 0 when depth agrees!).
        // - Gentle temperature sharpening (1.4x) -> zero 6x black-jacket lock-in or dark shell halos!
        if (wx > 0.005 && wy > 0.005 && ww < 0.45)
        {
            float3 dc = abs(cP - cC);
            float err = max(dc.r, max(dc.g, dc.b));
            if (err > 0.028)
            {
                float pFrac = clamp(wx / pairW, 1e-4, 1.0 - 1e-4);
                float logit = log((1.0 - pFrac) / pFrac); // >0 prefers Curr, <0 prefers Prev; continuous at 0!

                if ((gFlags & 2u) != 0u)
                {
                    float spZ   = saturate(isnan(sp.z) ? 0.0 : sp.z);
                    float holeW = saturate(isnan(sp.w) ? 0.0 : sp.w);
                    uint zW = 0u, zH = 0u;
                    gPrevZ.GetDimensions(zW, zH);
                    if (zW > 0u && zH > 0u)
                    {
                        float2 zSz = float2((float)zW, (float)zH);
                        int2 zMax = int2((int)zW - 1, (int)zH - 1);
                        float zP = saturate(gPrevZ.Load(int3(clamp(int2(uvP * zSz), int2(0, 0), zMax), 0)));
                        float zC = saturate(gCurrZ.Load(int3(clamp(int2(uvC * zSz), int2(0, 0), zMax), 0)));
                        float errGate = smoothstep(0.028, 0.075, err);

                        // 1) Solid-surface depth match:
                        float solidGate = 1.0 - smoothstep(0.05, 0.25, holeW);
                        float dP = abs(zP - spZ);
                        float dC = abs(zC - spZ);
                        float matchGate = 1.0 - smoothstep(0.04, 0.09, min(dP, dC));
                        float dBiasSolid = 7.0 * (smoothstep(0.045, 0.125, dP - dC) - smoothstep(0.045, 0.125, dC - dP)) * solidGate * matchGate;

                        // 2) Disocclusion-hole background visibility (farther surface = smaller z wins!):
                        float holeGate = smoothstep(0.10, 0.35, holeW);
                        float farMatch = 1.0 - smoothstep(0.05, 0.11, abs(min(zP, zC) - spZ));
                        float dBiasHole = 7.5 * (smoothstep(0.038, 0.105, zP - zC) - smoothstep(0.038, 0.105, zC - zP)) * holeGate * farMatch;

                        // 3) 2x-6x phase-invariant depth override:
                        float dBiasTot = (dBiasSolid + dBiasHole) * errGate;
                        float occDepth = saturate(abs(dBiasTot) / 2.8);
                        float tBias = log(max(gT, 0.05) / max(1.0 - gT, 0.05));
                        logit = (logit - tBias * occDepth) + dBiasTot;
                    }
                }

                // 4) Gentle temperature sharpening (no 3.2x black-shell amplification when depth agrees!):
                float sharpGain = 1.0 + 1.4 * smoothstep(0.06, 0.22, err);
                logit = clamp(logit * sharpGain, -12.0, 12.0);
                float qNew = 1.0 / (1.0 + exp(-logit));
                wy = pairW * qNew;
                wx = pairW - wy;
            }
        }
        acc += wx * cP + wy * cC;
    }
    if (effBg > 1e-4) acc += effBg * bgCol;
    if (ww > 1e-4)
    {
        float3 p0 = safe3(gPrev.SampleLevel(sLin, uv, 0).rgb);
        float3 c0 = safe3(gCurr.SampleLevel(sLin, uv, 0).rgb);
        acc += ww * lerp(p0, c0, gT);
    }
    return acc;
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const float2 invFull = float2(1.0 / (float)gW, 1.0 / (float)gH);
    const uint tid = gtid.y * 8u + gtid.x;
    const int baseX = (int)(gid.x * 8u) - 1;
    const int baseY = (int)(gid.y * 8u) - 1;

    // Cooperatively compute 10x10 Bayesian-fused native 1080p tile into groupshared memory!
    for (uint idx = tid; idx < 100u; idx += 64u)
    {
        int tx = (int)(idx % 10u);
        int ty = (int)(idx / 10u);
        gsFused[idx] = eval_fused_at(int2(baseX + tx, baseY + ty), invFull);
    }
    GroupMemoryBarrierWithGroupSync();

    const uint ox = gid.x * 8u + gtid.x;
    const uint oy = gid.y * 8u + gtid.y;
    if (ox >= gW || oy >= gH) return;

    const float2 uv = (float2(ox, oy) + 0.5) * invFull;
    const float4 k03 = gK03.SampleLevel(sLin, uv, 0);
    const float4 k47 = gK47.SampleLevel(sLin, uv, 0);
    const float4 k8d = gK8Drgb.SampleLevel(sLin, uv, 0);

    // Apply Adaptive 3x3 Sum-to-1 Signed Local Filter right inside groupshared memory!
    const uint r0 = (gtid.y + 0u) * 10u + gtid.x;
    const uint r1 = (gtid.y + 1u) * 10u + gtid.x;
    const uint r2 = (gtid.y + 2u) * 10u + gtid.x;

    float3 s00 = gsFused[r0 + 0u], s01 = gsFused[r0 + 1u], s02 = gsFused[r0 + 2u];
    float3 s10 = gsFused[r1 + 0u], s11 = gsFused[r1 + 1u], s12 = gsFused[r1 + 2u];
    float3 s20 = gsFused[r2 + 0u], s21 = gsFused[r2 + 1u], s22 = gsFused[r2 + 2u];

    float3 filt =
        k03.x * s00 + k03.y * s01 + k03.z * s02 +
        k03.w * s10 + k47.x * s11 + k47.y * s12 +
        k47.z * s20 + k47.w * s21 + k8d.x * s22;

    // v0.9.9 FIX: Asymmetric PQ anti-black-halo envelope — NEVER drops below local cMin or plunges s11 by >0.014 PQ!
    float3 cMin = min(min(min(s00, s01), min(s02, s10)), min(min(s11, s12), min(min(s20, s21), s22)));
    float3 cMax = max(max(max(s00, s01), max(s02, s10)), max(max(s11, s12), max(max(s20, s21), s22)));
    float3 refined = clamp(filt + k8d.yzw, max(max(cMin, s11 - 0.014), 0.0), cMax + 0.010);

    float3 outRgb = lerp(s11, refined, saturate(gStrength));
    gOut[uint2(ox, oy)] = float4(max(outRgb, 0.0), 1.0);
}
