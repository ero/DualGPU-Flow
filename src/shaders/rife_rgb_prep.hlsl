// RIFE v4.25-lite DP4a — Input RGB Downsample + Transfer Normalization + INT8 Head Packing
// Outputs:
//   u0: gSrgbOut (RGBA16F, w_work x h_work, display-referred sRGB [0..1])
//   u1: gQOut    (w_work * h_work uints, packed symmetric INT8 (R, G, B, 0) for encode.cnn0)

cbuffer RifePrepCB : register(b0)
{
    uint  gW;
    uint  gH;
    uint  gFullW;
    uint  gFullH;
    uint  gMode;      // 0 = SDR/sRGB, 1 = HDR10 PQ -> sRGB, 2 = scRGB linear -> sRGB
    float gInvScale;  // 1.0 / encode.cnn0 act_in_scale
    uint  gPad0;
    uint  gPad1;
    uint  gPad2;
    uint  gPad3;
    uint  gPad4;
    uint  gPad5;
};

Texture2D<float4>        gSrc     : register(t0);
RWTexture2D<float4>      gSrgbOut : register(u0);
RWStructuredBuffer<uint> gQOut    : register(u1);
SamplerState             sLin     : register(s0);

uint pack_i8x4(int a, int b, int c, int d)
{
    return (uint(a & 0xFF)) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(d & 0xFF) << 24);
}

int q8(float v, float invS)
{
    return clamp((int)round(v * invS), -127, 127);
}

float3 safe3(float3 v)
{
    return (any(isnan(v)) || any(isinf(v))) ? float3(0.0, 0.0, 0.0) : max(v, 0.0);
}

float3 to_srgb(float3 c, uint mode)
{
    c = safe3(c);
    if (mode == 1u)
    {
        // ST.2084 PQ EOTF -> 250-nit paper white -> Reinhard -> sRGB (matches convert_rife_v425_dp4a.py!)
        const float m1 = 0.1593017578125;
        const float m2 = 78.84375;
        const float c1 = 0.8359375;
        const float c2 = 18.8515625;
        const float c3 = 18.6875;
        float3 p   = pow(saturate(c), 1.0 / m2);
        float3 lin = pow(max(p - c1, 0.0) / max(c2 - c3 * p, 1e-6), 1.0 / m1) * 40.0;
        lin = lin / (1.0 + lin);
        return pow(saturate(lin), 1.0 / 2.2);
    }
    else if (mode == 2u)
    {
        float3 lin = c / (1.0 + c);
        return pow(saturate(lin), 1.0 / 2.2);
    }
    return saturate(c);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gW || id.y >= gH) return;
    const float2 invW = float2(1.0 / (float)gW, 1.0 / (float)gH);
    // 4-tap box/bilinear anti-aliased downsample from full-res real frame
    float2 uv0 = (float2(id.xy) + float2(0.25, 0.25)) * invW;
    float2 uv1 = (float2(id.xy) + float2(0.75, 0.25)) * invW;
    float2 uv2 = (float2(id.xy) + float2(0.25, 0.75)) * invW;
    float2 uv3 = (float2(id.xy) + float2(0.75, 0.75)) * invW;
    float3 c = 0.25 * (to_srgb(gSrc.SampleLevel(sLin, uv0, 0).rgb, gMode) +
                       to_srgb(gSrc.SampleLevel(sLin, uv1, 0).rgb, gMode) +
                       to_srgb(gSrc.SampleLevel(sLin, uv2, 0).rgb, gMode) +
                       to_srgb(gSrc.SampleLevel(sLin, uv3, 0).rgb, gMode));
    gSrgbOut[id.xy] = float4(c, 1.0);
    gQOut[id.y * gW + id.x] = pack_i8x4(q8(c.r, gInvScale), q8(c.g, gInvScale), q8(c.b, gInvScale), 0);
}
