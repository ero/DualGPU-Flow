// StatFusion-DP4a v3.3 — Vectorized 128-bit (uint4 LDG.E.128 / STG.E.128) Multi-Scale Feature Warper & Packer!
//   - gEncPrev & gEncCurr are exact multiples of uint4 at ALL 3 scales: L2=3xuint4 (48ch), L1=2xuint4 (32ch), L0=1xuint4 (16ch)!
//   - gOutPack is exact multiple of uint4 at ALL 3 scales: L2/L1=7xuint4 (112ch), L0=5xuint4 (80ch)!
//   - Cuts global memory load/store instructions by 4x at 960x540!

cbuffer PackCB : register(b0)
{
    uint  gW;           // 240 / 480 / 960
    uint  gH;           // 135 / 270 / 540
    uint  gUpW;         // 0 / 240 / 480
    uint  gUpH;         // 0 / 135 / 270
    uint  gLevel;       // 2, 1, or 0
    uint  gFlags;       // bit0 = hasDepth, bit1 = hasBgCache
    float gT;           // target time t in (0, 1)
    float gInvOutScale; // 1.0 / next_dec_layer.act_scale
    float gEncScale;    // dequant scale for E_prev / E_curr
    float gUpScale;     // dequant scale for D2 / D1
    float gMvDispToL0X; // w0 / full_w
    float gMvDispToL0Y; // h0 / full_h
};

StructuredBuffer<uint4> gEncPrev : register(t0); // stride 16B! L2:3, L1:2, L0:1 uint4/px
StructuredBuffer<uint4> gEncCurr : register(t1); // stride 16B!
StructuredBuffer<uint>  gUpCtx   : register(t2); // stride 4B (D2:8, D1:6 uint/px)
Texture2D<float4> gFlowCoarse    : register(t3);
Texture2D<float4> gSplatMv       : register(t4);
Texture2D<float4> gFlowMeta      : register(t5);
Texture2D<float>  gPrevZ         : register(t6);
Texture2D<float>  gCurrZ         : register(t7);
Texture2D<float>  gHudCue        : register(t8);
Texture2D<float4> gPrevRgb       : register(t9);
Texture2D<float4> gCurrRgb       : register(t10);
Texture2D<float4> gBgCache       : register(t11);

RWStructuredBuffer<uint4> gOutPack : register(u0); // stride 16B! L2/L1:7, L0:5 uint4/px

SamplerState sLin : register(s0);

float3 safe3(float3 v) { return (any(isnan(v)) || any(isinf(v))) ? float3(0.0, 0.0, 0.0) : clamp(v, 0.0, 1.5); }

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int q8(float v, float invS) { return clamp((int)round(v * invS), -127, 127); }

float4 unpack_f4(uint p)
{
    return float4((float)((int)(p << 24) >> 24), (float)((int)(p << 16) >> 24),
                  (float)((int)(p << 8)  >> 24), (float)((int)(p)       >> 24));
}

struct BilinTap
{
    uint  b00, b10, b01, b11;
    float w00, w10, w01, w11;
};

BilinTap make_bilin(uint bw, uint bh, uint groups, float2 posPx, float combinedScale)
{
    float2 cl = clamp(posPx, float2(0.0, 0.0), float2((float)bw - 1.0001, (float)bh - 1.0001));
    uint x0 = (uint)floor(cl.x);
    uint y0 = (uint)floor(cl.y);
    uint x1 = min(x0 + 1u, bw - 1u);
    uint y1 = min(y0 + 1u, bh - 1u);
    float fx = cl.x - (float)x0;
    float fy = cl.y - (float)y0;
    float omx = 1.0 - fx;
    float omy = 1.0 - fy;
    BilinTap bt;
    bt.b00 = (y0 * bw + x0) * groups;
    bt.b10 = (y0 * bw + x1) * groups;
    bt.b01 = (y1 * bw + x0) * groups;
    bt.b11 = (y1 * bw + x1) * groups;
    bt.w00 = (omx * omy) * combinedScale;
    bt.w10 = (fx  * omy) * combinedScale;
    bt.w01 = (omx * fy)  * combinedScale;
    bt.w11 = (fx  * fy)  * combinedScale;
    return bt;
}

uint blend_q8(uint p00, uint p10, uint p01, uint p11, BilinTap bt)
{
    float4 v = unpack_f4(p00) * bt.w00 + unpack_f4(p10) * bt.w10 + unpack_f4(p01) * bt.w01 + unpack_f4(p11) * bt.w11;
    return pack_i8x4(clamp((int)round(v.x), -127, 127), clamp((int)round(v.y), -127, 127),
                     clamp((int)round(v.z), -127, 127), clamp((int)round(v.w), -127, 127));
}

uint4 sample_pack4_q8(StructuredBuffer<uint4> buf, BilinTap bt, uint g4)
{
    uint4 a00 = buf[bt.b00 + g4];
    uint4 a10 = buf[bt.b10 + g4];
    uint4 a01 = buf[bt.b01 + g4];
    uint4 a11 = buf[bt.b11 + g4];
    return uint4(blend_q8(a00.x, a10.x, a01.x, a11.x, bt),
                 blend_q8(a00.y, a10.y, a01.y, a11.y, bt),
                 blend_q8(a00.z, a10.z, a01.z, a11.z, bt),
                 blend_q8(a00.w, a10.w, a01.w, a11.w, bt));
}

uint sample_pack1_q8(StructuredBuffer<uint> buf, BilinTap bt, uint g)
{
    return blend_q8(buf[bt.b00 + g], buf[bt.b10 + g], buf[bt.b01 + g], buf[bt.b11 + g], bt);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gW || id.y >= gH) return;
    const float2 inv = float2(1.0 / (float)gW, 1.0 / (float)gH);
    const float2 uv  = (float2(id.xy) + 0.5) * inv;
    const float  dv  = ((gFlags & 1u) != 0u) ? 1.0 : 0.0;
    const float  bv  = ((gFlags & 2u) != 0u) ? 1.0 : 0.0;

    const float4 sp = gSplatMv.SampleLevel(sLin, uv, 0);
    float2 mvL0 = sp.xy * float2(gMvDispToL0X, gMvDispToL0Y);
    if (any(isnan(mvL0)) || any(isinf(mvL0))) mvL0 = float2(0.0, 0.0);
    const float holeW = saturate(isnan(sp.w) ? 0.0 : sp.w);

    float2 flowP, flowC;
    if (gLevel == 2u)
    {
        float2 mvL2 = mvL0 * 0.25;
        flowP = gT * mvL2;
        flowC = -(1.0 - gT) * mvL2;
    }
    else
    {
        float4 fc = gFlowCoarse.SampleLevel(sLin, uv, 0);
        flowP = fc.xy * 2.0;
        flowC = fc.zw * 2.0;
    }

    const float2 mvUv  = mvL0 * float2(1.0 / (float)((gLevel == 2u) ? gW * 4u : ((gLevel == 1u) ? gW * 2u : gW)),
                                       1.0 / (float)((gLevel == 2u) ? gH * 4u : ((gLevel == 1u) ? gH * 2u : gH)));
    const float2 uvP0  = uv + gT * mvUv;
    const float2 uvC0  = uv - (1.0 - gT) * mvUv;
    const float  oobP  = (uvP0.x < 0.0 || uvP0.x > 1.0 || uvP0.y < 0.0 || uvP0.y > 1.0) ? 1.0 : 0.0;
    const float  oobC  = (uvC0.x < 0.0 || uvC0.x > 1.0 || uvC0.y < 0.0 || uvC0.y > 1.0) ? 1.0 : 0.0;
    const float  oobD  = oobP - oobC;

    const float  wPz   = gPrevZ.SampleLevel(sLin, saturate(uvP0), 0) * dv;
    const float  wCz   = gCurrZ.SampleLevel(sLin, saturate(uvC0), 0) * dv;
    const float  sDz   = wCz - wPz;
    const float  occP  = saturate(gFlowMeta.SampleLevel(sLin, saturate(uvC0), 0).x);
    const float  occC  = saturate(gFlowMeta.SampleLevel(sLin, saturate(uvP0), 0).y);
    const float  hudH  = saturate(gHudCue.SampleLevel(sLin, uv, 0));
    const float  srcHp = saturate(gHudCue.SampleLevel(sLin, saturate(uvP0), 0));
    const float  srcHc = saturate(gHudCue.SampleLevel(sLin, saturate(uvC0), 0));

    const float3 pRaw  = safe3(gPrevRgb.SampleLevel(sLin, uv, 0).rgb);
    const float3 cRaw  = safe3(gCurrRgb.SampleLevel(sLin, uv, 0).rgb);
    const float  rawSt = dot(abs(cRaw - pRaw), float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0));

    float4 bgSample = (bv > 0.5) ? gBgCache.SampleLevel(sLin, uv, 0) : float4(0.0, 0.0, 0.0, 0.0);
    const float bgConf  = (bv > 0.5 && !isnan(bgSample.a)) ? saturate(bgSample.a) : 0.0;
    const float bgValid = (bgConf > 0.35) ? 1.0 : 0.0;
    const float3 bgRgb  = (bgValid > 0.5) ? safe3(bgSample.rgb / max(bgConf, 1e-4)) : pRaw;
    const float  bgZ    = min(wPz, wCz) * dv * bgValid;

    const float2 posP = float2(id.xy) + flowP;
    const float2 posC = float2(id.xy) + flowC;
    const float  encComb = gEncScale * gInvOutScale;
    const float  upComb  = gUpScale  * gInvOutScale;

    if (gLevel == 2u)
    {
        uint cur = (id.y * gW + id.x) * 7u;
        const BilinTap btP = make_bilin(gW, gH, 3u, posP, encComb);
        const BilinTap btC = make_bilin(gW, gH, 3u, posC, encComb);
        gOutPack[cur++] = sample_pack4_q8(gEncPrev, btP, 0u);
        gOutPack[cur++] = sample_pack4_q8(gEncPrev, btP, 1u);
        gOutPack[cur++] = sample_pack4_q8(gEncPrev, btP, 2u);
        gOutPack[cur++] = sample_pack4_q8(gEncCurr, btC, 0u);
        gOutPack[cur++] = sample_pack4_q8(gEncCurr, btC, 1u);
        gOutPack[cur++] = sample_pack4_q8(gEncCurr, btC, 2u);

        const float2 mvNorm = clamp(mvL0 / 64.0, -2.0, 2.0);
        gOutPack[cur++] = uint4(
            pack_i8x4(q8(mvNorm.x, gInvOutScale), q8(mvNorm.y, gInvOutScale), q8(wPz, gInvOutScale), q8(wCz, gInvOutScale)),
            pack_i8x4(q8(sDz, gInvOutScale), q8(bgZ, gInvOutScale), q8(holeW, gInvOutScale), q8(occP, gInvOutScale)),
            pack_i8x4(q8(occC, gInvOutScale), q8(oobD, gInvOutScale), q8(hudH, gInvOutScale), q8(srcHp, gInvOutScale)),
            pack_i8x4(q8(srcHc, gInvOutScale), q8(rawSt, gInvOutScale), q8(gT, gInvOutScale), q8(dv, gInvOutScale)));
    }
    else if (gLevel == 1u)
    {
        uint cur = (id.y * gW + id.x) * 7u;
        const float2 upPos = uv * float2((float)gUpW, (float)gUpH) - 0.5;
        const BilinTap btU = make_bilin(gUpW, gUpH, 8u, upPos, upComb);
        const BilinTap btP = make_bilin(gW,   gH,   2u, posP,  encComb);
        const BilinTap btC = make_bilin(gW,   gH,   2u, posC,  encComb);
        gOutPack[cur++] = uint4(sample_pack1_q8(gUpCtx, btU, 0u), sample_pack1_q8(gUpCtx, btU, 1u),
                                sample_pack1_q8(gUpCtx, btU, 2u), sample_pack1_q8(gUpCtx, btU, 3u));
        gOutPack[cur++] = uint4(sample_pack1_q8(gUpCtx, btU, 4u), sample_pack1_q8(gUpCtx, btU, 5u),
                                sample_pack1_q8(gUpCtx, btU, 6u), sample_pack1_q8(gUpCtx, btU, 7u));
        gOutPack[cur++] = sample_pack4_q8(gEncPrev, btP, 0u);
        gOutPack[cur++] = sample_pack4_q8(gEncPrev, btP, 1u);
        gOutPack[cur++] = sample_pack4_q8(gEncCurr, btC, 0u);
        gOutPack[cur++] = sample_pack4_q8(gEncCurr, btC, 1u);

        const float2 mvNorm = clamp(mvL0 / 64.0, -2.0, 2.0);
        gOutPack[cur++] = uint4(
            pack_i8x4(q8(mvNorm.x, gInvOutScale), q8(mvNorm.y, gInvOutScale), q8(wPz, gInvOutScale), q8(wCz, gInvOutScale)),
            pack_i8x4(q8(sDz, gInvOutScale), q8(bgZ, gInvOutScale), q8(holeW, gInvOutScale), q8(occP, gInvOutScale)),
            pack_i8x4(q8(occC, gInvOutScale), q8(oobD, gInvOutScale), q8(hudH, gInvOutScale), q8(srcHp, gInvOutScale)),
            pack_i8x4(q8(srcHc, gInvOutScale), q8(rawSt, gInvOutScale), q8(gT, gInvOutScale), q8(dv, gInvOutScale)));
    }
    else
    {
        // Level 0 (960x540): 20 uint32 = 5 x uint4 (STG.E.128 vectorized!)
        uint cur = (id.y * gW + id.x) * 5u;
        const float2 upPos = uv * float2((float)gUpW, (float)gUpH) - 0.5;
        const BilinTap btU = make_bilin(gUpW, gUpH, 6u, upPos, upComb);
        const BilinTap btP = make_bilin(gW,   gH,   1u, posP,  encComb);
        const BilinTap btC = make_bilin(gW,   gH,   1u, posC,  encComb);

        uint u0 = sample_pack1_q8(gUpCtx, btU, 0u);
        uint u1 = sample_pack1_q8(gUpCtx, btU, 1u);
        uint u2 = sample_pack1_q8(gUpCtx, btU, 2u);
        uint u3 = sample_pack1_q8(gUpCtx, btU, 3u);
        uint u4 = sample_pack1_q8(gUpCtx, btU, 4u);
        uint u5 = sample_pack1_q8(gUpCtx, btU, 5u);

        uint4 ep = sample_pack4_q8(gEncPrev, btP, 0u);
        uint4 ec = sample_pack4_q8(gEncCurr, btC, 0u);

        const float2 uvPr = (posP + 0.5) * inv;
        const float2 uvCr = (posC + 0.5) * inv;
        const float3 wRgbP = safe3(gPrevRgb.SampleLevel(sLin, saturate(uvPr), 0).rgb);
        const float3 wRgbC = safe3(gCurrRgb.SampleLevel(sLin, saturate(uvCr), 0).rgb);
        const float3 rawBl = lerp(pRaw, cRaw, gT);
        const float  photoErr = dot(abs(wRgbP - wRgbC), float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0));

        uint c0 = pack_i8x4(q8(wRgbP.r, gInvOutScale), q8(wRgbP.g, gInvOutScale), q8(wRgbP.b, gInvOutScale), q8(wRgbC.r, gInvOutScale));
        uint c1 = pack_i8x4(q8(wRgbC.g, gInvOutScale), q8(wRgbC.b, gInvOutScale), q8(bgRgb.r, gInvOutScale), q8(bgRgb.g, gInvOutScale));
        uint c2 = pack_i8x4(q8(bgRgb.b, gInvOutScale), q8(rawBl.r, gInvOutScale), q8(rawBl.g, gInvOutScale), q8(rawBl.b, gInvOutScale));
        uint g0 = pack_i8x4(q8(photoErr, gInvOutScale), q8(sDz, gInvOutScale), q8(holeW, gInvOutScale), q8(occP, gInvOutScale));
        uint g1 = pack_i8x4(q8(occC, gInvOutScale), q8(oobD, gInvOutScale), q8(hudH, gInvOutScale), q8(srcHp, gInvOutScale));
        uint g2 = pack_i8x4(q8(srcHc, gInvOutScale), q8(rawSt, gInvOutScale), q8(gT, gInvOutScale), q8(wCz, gInvOutScale));

        gOutPack[cur++] = uint4(u0, u1, u2, u3);
        gOutPack[cur++] = uint4(u4, u5, ep.x, ep.y);
        gOutPack[cur++] = uint4(ep.z, ep.w, ec.x, ec.y);
        gOutPack[cur++] = uint4(ec.z, ec.w, c0, c1);
        gOutPack[cur++] = uint4(c2, g0, g1, g2);
    }
}
