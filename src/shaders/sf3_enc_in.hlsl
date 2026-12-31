// StatFusion-DP4a v3.0 — Pass A0: Single-Frame Encoder Input (8-ch INT8) + Static-HUD Cue (960x540)
// Runs ONCE per NEW real GPU 0 frame! Exact 1:1 parity with tools/statfusion_v3_arch.py::build_single_frame_input & compute_hud_cue.

cbuffer EncInCB : register(b0)
{
    uint  gW;           // 960
    uint  gH;           // 540
    float gDepthMode;   // 0=none, 1=standard, 2=inverted (Cyberpunk)
    float gInvActScale; // 1.0 / enc_layer0.act_scale
    float gMvScaleX;    // disp-px to half-res px (w0 / full_w)
    float gMvScaleY;    // disp-px to half-res px (h0 / full_h)
    uint  gFlags;       // bit0 = computeHudCue (1 on curr frame, 0 on reset prev-only encode)
    uint  gPad;
};

Texture2D<float4> gCurr     : register(t0); // full-res curr real frame
Texture2D<float>  gDepth    : register(t1); // full-res curr depth (or null)
Texture2D<float4> gPrev     : register(t2); // full-res prev real frame (for HUD cue)
Texture2D<float4> gSplatMv  : register(t3); // 960x540 or 640x360 disp-px MV (for HUD cue mv_mag)

RWStructuredBuffer<uint> gOutEncIn : register(u0); // gW*gH*2 uint32 (8 INT8 channels packed)
RWTexture2D<float>       gOutZHalf : register(u1); // gW x gH R16_FLOAT (sqrt_nearness cached for next frame's prev_z!)
RWTexture2D<float>       gOutHud   : register(u2); // gW x gH R16_FLOAT (static HUD discriminator!)

SamplerState sLin : register(s0);

float3 safe3(float3 v) { return (any(isnan(v)) || any(isinf(v))) ? float3(0.0, 0.0, 0.0) : clamp(v, 0.0, 1.5); }

float sample_z(float2 uv)
{
    if (gDepthMode < 0.5) return 0.0;
    uint dw = 0u, dh = 0u;
    gDepth.GetDimensions(dw, dh);
    if (dw == 0u || dh == 0u) return 0.0;
    int2 dp = clamp(int2(saturate(uv) * float2((float)dw, (float)dh)), int2(0, 0), int2((int)dw - 1, (int)dh - 1));
    float d = gDepth.Load(int3(dp, 0));
    if (isnan(d) || isinf(d)) return 0.0;
    d = saturate(d);
    return sqrt((gDepthMode > 1.5) ? d : (1.0 - d));
}

float max3(float3 v) { return max(v.r, max(v.g, v.b)); }

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int q8(float v, float invS)
{
    return clamp((int)round(v * invS), -127, 127);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gW || id.y >= gH) return;
    const float2 inv = float2(1.0 / (float)gW, 1.0 / (float)gH);
    const float2 uv  = (float2(id.xy) + 0.5) * inv;

    const float3 c  = safe3(gCurr.SampleLevel(sLin, uv, 0).rgb);
    const float3 cR = safe3(gCurr.SampleLevel(sLin, saturate(uv + float2(inv.x, 0.0)), 0).rgb);
    const float3 cD = safe3(gCurr.SampleLevel(sLin, saturate(uv + float2(0.0, inv.y)), 0).rgb);

    const float dv = (gDepthMode > 0.5) ? 1.0 : 0.0;
    const float z  = sample_z(uv) * dv;
    const float zR = sample_z(saturate(uv + float2(inv.x, 0.0))) * dv;
    const float zD = sample_z(saturate(uv + float2(0.0, inv.y))) * dv;

    const float rx = dot(abs(cR - c), float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0));
    const float ry = dot(abs(cD - c), float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0));
    const float zg = saturate(abs(zR - z) + abs(zD - z));

    const uint base = (id.y * gW + id.x) * 2u;
    gOutEncIn[base + 0u] = pack_i8x4(q8(c.r, gInvActScale), q8(c.g, gInvActScale), q8(c.b, gInvActScale), q8(z, gInvActScale));
    gOutEncIn[base + 1u] = pack_i8x4(q8(rx,  gInvActScale), q8(ry,  gInvActScale), q8(zg,  gInvActScale), q8(dv, gInvActScale));
    gOutZHalf[id.xy] = z;

    if ((gFlags & 1u) != 0u)
    {
        // v0.9.4: Aperture-problem-proof + perimeter-gated static-HUD discriminator!
        // Rejects 3D world edges sliding parallel to motion during slow mouse pans (which previously triggered
        // false raw_blend double-vision anomalies on slow moves!) while keeping crisp perimeter HUD lock.
        const float3 p  = safe3(gPrev.SampleLevel(sLin, uv, 0).rgb);
        const float3 cL = safe3(gCurr.SampleLevel(sLin, saturate(uv - float2(inv.x, 0.0)), 0).rgb);
        const float3 cU = safe3(gCurr.SampleLevel(sLin, saturate(uv - float2(0.0, inv.y)), 0).rgb);
        const float rawStatMax = max3(abs(c - p));
        float cEdge = max(max(max3(abs(c - cL)), max3(abs(c - cR))), max(max3(abs(c - cU)), max3(abs(c - cD))));
        const float3 c2L = safe3(gCurr.SampleLevel(sLin, saturate(uv - float2(2.0 * inv.x, 0.0)), 0).rgb);
        const float3 c2R = safe3(gCurr.SampleLevel(sLin, saturate(uv + float2(2.0 * inv.x, 0.0)), 0).rgb);
        const float3 c2U = safe3(gCurr.SampleLevel(sLin, saturate(uv - float2(0.0, 2.0 * inv.y)), 0).rgb);
        const float3 c2D = safe3(gCurr.SampleLevel(sLin, saturate(uv + float2(0.0, 2.0 * inv.y)), 0).rgb);
        const float cEdgeBox = max(cEdge, max(max(max3(abs(c - c2L)), max3(abs(c - c2R))), max(max3(abs(c - c2U)), max3(abs(c - c2D)))));

        const float2 mvHalf = gSplatMv.SampleLevel(sLin, uv, 0).xy * float2(gMvScaleX, gMvScaleY);
        const float mvMag = (any(isnan(mvHalf)) || any(isinf(mvHalf))) ? 0.0 : length(mvHalf);
        const float2 mvDir = (mvMag > 0.5) ? (mvHalf / mvMag) : float2(1.0, 0.0);
        // Brightness-constancy edge ALONG motion direction: a horizontal railing panning horizontally has alongEdge ~ 0!
        const float3 cFwd = safe3(gCurr.SampleLevel(sLin, saturate(uv + mvDir * inv * 1.5), 0).rgb);
        const float3 cBwd = safe3(gCurr.SampleLevel(sLin, saturate(uv - mvDir * inv * 1.5), 0).rgb);
        const float alongEdge = max(max3(abs(c - cFwd)), max3(abs(c - cBwd)));

        const float borderMask = max(max(1.0 - smoothstep(0.18, 0.27, uv.x), smoothstep(0.71, 0.80, uv.x)),
                                     max(1.0 - smoothstep(0.16, 0.25, uv.y), smoothstep(0.75, 0.84, uv.y)));
        const float notWep = 1.0 - smoothstep(0.76, 0.86, z) * dv;
        const float statGate = 1.0 - smoothstep(0.008, 0.030, rawStatMax);
        const float dirGate  = smoothstep(0.022, 0.072, alongEdge);
        const float boxGate  = smoothstep(0.028, 0.085, max(cEdge, 0.65 * cEdgeBox));
        const float borderHud = borderMask * statGate * max(dirGate, boxGate * smoothstep(2.4, 5.0, mvMag)) * smoothstep(1.8, 4.2, mvMag);
        // In 3D center, ONLY lock ultra-crisp static UI (subtitles/prompts) under fast motion (>5 px) with strong along-motion edge!
        const float centerHud = (1.0 - borderMask) * (1.0 - smoothstep(0.005, 0.015, rawStatMax)) *
                                smoothstep(0.10, 0.20, alongEdge) * smoothstep(5.0, 9.0, mvMag);
        gOutHud[id.xy] = saturate(max(borderHud, centerHud) * notWep);
    }
}
