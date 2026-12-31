// RIFE v4.25-lite DP4a — Block Input Packer & Feature Backwarper (subrect-safe on max-sized textures!)
//   Mode 0 (block0, 15->16ch = 4 uints): (img0[3], img1[3], f0[4], f1[4], t, 0)
//   Mode 1 (block1..4, 28ch = 7 uints): (w0[3], w1[3], wf0[4], wf1[4], t, mask, feat[8], flow_scaled[4])

cbuffer RifePackCB : register(b0)
{
    uint  gW;
    uint  gH;
    uint  gMode;         // 0 = block0 (4 uints/px), 1 = block1..4 (7 uints/px)
    uint  gPrevW;        // previous block width  (0 for block0)
    float gTimestep;
    float gInInvScale;   // 1.0 / block_i.conv0.0 act_in_scale
    float gWorkW;        // active working width  (e.g. 960)
    float gWorkH;        // active working height (e.g. 544)
    float gInvSx;        // (w_b / w_work) / FLOW_DIV[bi]  (SmoothQuant folded!)
    float gInvSy;        // (h_b / h_work) / FLOW_DIV[bi]
    uint  gPrevH;        // previous block height (0 for block0)
    float gFeatInvDiv;   // 1.0 / FEAT_DIV[bi] (0.5 for block1..4, SmoothQuant!)
};

Texture2D<float4> gSrgb0     : register(t0);
Texture2D<float4> gSrgb1     : register(t1);
Texture2D<float4> gEnc0      : register(t2);
Texture2D<float4> gEnc1      : register(t3);
Texture2D<float4> gPrevFlow  : register(t4);
Texture2D<float>  gPrevMask  : register(t5);
Texture2D<float4> gPrevFeatA : register(t6);
Texture2D<float4> gPrevFeatB : register(t7);

RWStructuredBuffer<uint> gOut : register(u0);
SamplerState sLin : register(s0);

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int q8(float v, float invS)
{
    return clamp((int)round(v * invS), -127, 127);
}

float2 subrect_uv(float2 norm_uv, float act_w, float act_h, float tex_w, float tex_h)
{
    const float2 invTex = float2(1.0f / tex_w, 1.0f / tex_h);
    const float2 mn = 0.5f * invTex;
    const float2 mx = (float2(act_w, act_h) - 0.5f) * invTex;
    return clamp(norm_uv * float2(act_w, act_h) * invTex, mn, mx);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gW || id.y >= gH) return;
    const float2 uv = (float2(id.xy) + 0.5f) * float2(1.0f / (float)gW, 1.0f / (float)gH);

    uint mw = 1u, mh = 1u;
    gSrgb0.GetDimensions(mw, mh);
    const float fMw = (float)mw, fMh = (float)mh;

    if (gMode == 0u)
    {
        const float2 wuv = subrect_uv(uv, gWorkW, gWorkH, fMw, fMh);
        const float3 i0 = gSrgb0.SampleLevel(sLin, wuv, 0).rgb;
        const float3 i1 = gSrgb1.SampleLevel(sLin, wuv, 0).rgb;
        const float4 f0 = gEnc0.SampleLevel(sLin, wuv, 0);
        const float4 f1 = gEnc1.SampleLevel(sLin, wuv, 0);
        const uint ob = (id.y * gW + id.x) * 4u;
        gOut[ob + 0u] = pack_i8x4(q8(i0.r, gInInvScale), q8(i0.g, gInInvScale), q8(i0.b, gInInvScale), q8(i1.r, gInInvScale));
        gOut[ob + 1u] = pack_i8x4(q8(i1.g, gInInvScale), q8(i1.b, gInInvScale), q8(f0.x, gInInvScale), q8(f0.y, gInInvScale));
        gOut[ob + 2u] = pack_i8x4(q8(f0.z, gInInvScale), q8(f0.w, gInInvScale), q8(f1.x, gInInvScale), q8(f1.y, gInInvScale));
        gOut[ob + 3u] = pack_i8x4(q8(f1.z, gInInvScale), q8(f1.w, gInInvScale), q8(gTimestep, gInInvScale), 0);
        return;
    }

    uint fw = 1u, fh = 1u;
    gPrevFeatA.GetDimensions(fw, fh);
    const float fPw = (float)gPrevW, fPh = (float)gPrevH;

    const float2 puv = subrect_uv(uv, fPw, fPh, fMw, fMh);
    const float4 fl  = gPrevFlow.SampleLevel(sLin, puv, 0);
    const float2 uv0 = uv + fl.xy / float2(gWorkW, gWorkH);
    const float2 uv1 = uv + fl.zw / float2(gWorkW, gWorkH);
    const float2 wuv0 = subrect_uv(uv0, gWorkW, gWorkH, fMw, fMh);
    const float2 wuv1 = subrect_uv(uv1, gWorkW, gWorkH, fMw, fMh);

    const float3 w0  = gSrgb0.SampleLevel(sLin, wuv0, 0).rgb;
    const float3 w1  = gSrgb1.SampleLevel(sLin, wuv1, 0).rgb;
    const float4 wf0 = gEnc0.SampleLevel(sLin, wuv0, 0);
    const float4 wf1 = gEnc1.SampleLevel(sLin, wuv1, 0);
    const float  mk  = gPrevMask.SampleLevel(sLin, puv, 0) * gFeatInvDiv;
    const float2 ftuv = subrect_uv(uv, fPw, fPh, (float)fw, (float)fh);
    const float4 fa  = gPrevFeatA.SampleLevel(sLin, ftuv, 0) * gFeatInvDiv;
    const float4 fb  = gPrevFeatB.SampleLevel(sLin, ftuv, 0) * gFeatInvDiv;
    const float4 flS = fl * float4(gInvSx, gInvSy, gInvSx, gInvSy);

    const uint ob = (id.y * gW + id.x) * 7u;
    gOut[ob + 0u] = pack_i8x4(q8(w0.r, gInInvScale), q8(w0.g, gInInvScale), q8(w0.b, gInInvScale), q8(w1.r, gInInvScale));
    gOut[ob + 1u] = pack_i8x4(q8(w1.g, gInInvScale), q8(w1.b, gInInvScale), q8(wf0.x, gInInvScale), q8(wf0.y, gInInvScale));
    gOut[ob + 2u] = pack_i8x4(q8(wf0.z, gInInvScale), q8(wf0.w, gInInvScale), q8(wf1.x, gInInvScale), q8(wf1.y, gInInvScale));
    gOut[ob + 3u] = pack_i8x4(q8(wf1.z, gInInvScale), q8(wf1.w, gInInvScale), q8(gTimestep, gInInvScale), q8(mk, gInInvScale));
    gOut[ob + 4u] = pack_i8x4(q8(fa.x, gInInvScale), q8(fa.y, gInInvScale), q8(fa.z, gInInvScale), q8(fa.w, gInInvScale));
    gOut[ob + 5u] = pack_i8x4(q8(fb.x, gInInvScale), q8(fb.y, gInInvScale), q8(fb.z, gInInvScale), q8(fb.w, gInInvScale));
    gOut[ob + 6u] = pack_i8x4(q8(flS.x, gInInvScale), q8(flS.y, gInInvScale), q8(flS.z, gInInvScale), q8(flS.w, gInInvScale));
}
