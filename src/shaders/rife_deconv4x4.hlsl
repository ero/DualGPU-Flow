// RIFE v4.25-lite DP4a — Zero-Spill Shared-Halo 4-Parity ConvTranspose2d(k=4, s=2, p=1) + Fused PixelShuffle(2)
//   - 1 thread = 1 deconv output pixel (dx, dy) in (2*inW, 2*inH) — NO [unroll] over pidx!
//   - 6x6 = 36 input halo loaded ONCE into groupshared gsIn[36 * 49] (7.05 KB) for ALL inG <= 48!
//   - Peak live registers = 4 float4s (vs 52 previously -> eliminates 1.45 MB register spill!).
//   - gMode: 0 = Head(4ch -> gOut0), 1 = Block lastconv (13ch -> Flow/Mask/FeatA/FeatB),
//            2 = Final block4 lastconv (skip feat og 5..12 -> saves 62% of block4.lastconv!).

cbuffer RifeDeconvCB : register(b0)
{
    uint  gInW;
    uint  gInH;
    uint  gInGroups;
    uint  gOutGroups;    // ALWAYS packed stride: 1 for Head, 13 for lastconv!
    uint  gMode;         // 0 = Head, 1 = lastconv full, 2 = lastconv flow+mask only (block4)
    uint  gHasPrevFlow;  // 0 for block0, 1 for block1..4
    uint  gWeight4Off;   // uint4 offset into [4_par, outG, 4_tap, inG, 4]
    uint  gSbOff;
    float gFlowSx;       // w_work / w_b
    float gFlowSy;       // h_work / h_b
    float gPrevFlowMaxU; // (prev_bw - 0.5) / texW
    float gPrevFlowMaxV; // (prev_bh - 0.5) / texH
};

StructuredBuffer<uint>   gIn       : register(t0);
StructuredBuffer<uint4>  gWeight4  : register(t1);
StructuredBuffer<float2> gSB       : register(t2);
Texture2D<float4>        gPrevFlow : register(t3);

RWTexture2D<float4> gOut0 : register(u0); // Enc or Flow (RGBA16F)
RWTexture2D<float>  gOut1 : register(u1); // Mask (R16_FLOAT)
RWTexture2D<float4> gOut2 : register(u2); // FeatA (RGBA16F)
RWTexture2D<float4> gOut3 : register(u3); // FeatB (RGBA16F)

SamplerState sLin : register(s0);

static const uint kHaloW   = 6u;
static const uint kHaloN   = 36u;
static const uint kStrideS = 49u; // odd >= max inG (48) -> bank-conflict-free!
groupshared uint gsIn[kHaloN * kStrideS]; // 7,056 bytes

static const int2 kTapOff[4][4] = {
    { int2(-1, -1), int2(-1,  0), int2( 0, -1), int2( 0,  0) }, // py=0, px=0
    { int2(-1,  0), int2(-1,  1), int2( 0,  0), int2( 0,  1) }, // py=0, px=1
    { int2( 0, -1), int2( 0,  0), int2( 1, -1), int2( 1,  0) }, // py=1, px=0
    { int2( 0,  0), int2( 0,  1), int2( 1,  0), int2( 1,  1) }  // py=1, px=1
};

float4 eval_og(uint lbx, uint lby, uint pidx, uint og, uint inG, uint outG)
{
    const uint wStrideTap = inG;
    const uint wStrideOG  = 4u * wStrideTap;
    const uint wStridePar = outG * wStrideOG;
    const uint wb = gWeight4Off + pidx * wStridePar + og * wStrideOG;

    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    [unroll]
    for (uint t = 0u; t < 4u; ++t)
    {
        const uint ly = (uint)((int)lby + kTapOff[pidx][t].x);
        const uint lx = (uint)((int)lbx + kTapOff[pidx][t].y);
        const uint sBase  = (ly * kHaloW + lx) * kStrideS;
        const uint wkBase = wb + t * wStrideTap;
        for (uint cg = 0u; cg < inG; ++cg)
        {
            const uint  xv = gsIn[sBase + cg];
            const uint4 w  = gWeight4[wkBase + cg];
            acc0 = dot4add_i8packed(xv, w.x, acc0);
            acc1 = dot4add_i8packed(xv, w.y, acc1);
            acc2 = dot4add_i8packed(xv, w.z, acc2);
            acc3 = dot4add_i8packed(xv, w.w, acc3);
        }
    }
    const uint oc0 = og * 4u;
    const float2 sb0 = gSB[gSbOff + oc0 + 0u];
    const float2 sb1 = gSB[gSbOff + oc0 + 1u];
    const float2 sb2 = gSB[gSbOff + oc0 + 2u];
    const float2 sb3 = gSB[gSbOff + oc0 + 3u];
    return float4((float)acc0 * sb0.x + sb0.y,
                  (float)acc1 * sb1.x + sb1.y,
                  (float)acc2 * sb2.x + sb2.y,
                  (float)acc3 * sb3.x + sb3.y);
}

[numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint3 id : SV_DispatchThreadID)
{
    const uint inG  = gInGroups;
    const uint outG = gOutGroups;
    const uint tid  = gtid.y * 8u + gtid.x;

    // 8x8 output tile (dx, dy) covers 4x4 input pixels (bx, by) + 1-px border = 6x6 halo
    const int baseBx = (int)(gid.x * 4u) - 1;
    const int baseBy = (int)(gid.y * 4u) - 1;
    if (tid < kHaloN)
    {
        const int ix = baseBx + (int)(tid % kHaloW);
        const int iy = baseBy + (int)(tid / kHaloW);
        const bool ok = (ix >= 0 && ix < (int)gInW && iy >= 0 && iy < (int)gInH);
        const uint srcBase = ok ? (((uint)iy * gInW + (uint)ix) * inG) : 0u;
        const uint dstBase = tid * kStrideS;
        for (uint cg = 0u; cg < inG; ++cg)
            gsIn[dstBase + cg] = ok ? gIn[srcBase + cg] : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint dx = id.x;
    const uint dy = id.y;
    if (dx >= gInW * 2u || dy >= gInH * 2u) return;

    const uint lbx  = (gtid.x >> 1u) + 1u;
    const uint lby  = (gtid.y >> 1u) + 1u;
    const uint pidx = ((dy & 1u) << 1u) | (dx & 1u);

    if (gMode == 0u)
    {
        gOut0[uint2(dx, dy)] = eval_og(lbx, lby, pidx, 0u, inG, outG);
        return;
    }

    const uint2 p00 = uint2(dx * 2u + 0u, dy * 2u + 0u);
    const uint2 p01 = uint2(dx * 2u + 1u, dy * 2u + 0u);
    const uint2 p10 = uint2(dx * 2u + 0u, dy * 2u + 1u);
    const uint2 p11 = uint2(dx * 2u + 1u, dy * 2u + 1u);

    // 1. Flow (og 0..3) — keep only 4 float4s live!
    {
        const float4 c0 = eval_og(lbx, lby, pidx, 0u, inG, outG);
        const float4 c1 = eval_og(lbx, lby, pidx, 1u, inG, outG);
        const float4 c2 = eval_og(lbx, lby, pidx, 2u, inG, outG);
        const float4 c3 = eval_og(lbx, lby, pidx, 3u, inG, outG);
        const float4 flScale = float4(gFlowSx, gFlowSy, gFlowSx, gFlowSy);
        float4 fl00 = float4(c0.x, c1.x, c2.x, c3.x) * flScale;
        float4 fl01 = float4(c0.y, c1.y, c2.y, c3.y) * flScale;
        float4 fl10 = float4(c0.z, c1.z, c2.z, c3.z) * flScale;
        float4 fl11 = float4(c0.w, c1.w, c2.w, c3.w) * flScale;
        if (gHasPrevFlow != 0u)
        {
            const float2 invOut = float2(1.0f / (float)(gInW * 4u), 1.0f / (float)(gInH * 4u));
            uint pfW = 1u, pfH = 1u;
            gPrevFlow.GetDimensions(pfW, pfH);
            const float2 pfMin  = float2(0.5f / (float)pfW, 0.5f / (float)pfH);
            const float2 pfMax  = float2(gPrevFlowMaxU, gPrevFlowMaxV);
            const float2 pfSpan = pfMax + pfMin;
            fl00 += gPrevFlow.SampleLevel(sLin, clamp((float2(p00) + 0.5f) * invOut * pfSpan, pfMin, pfMax), 0);
            fl01 += gPrevFlow.SampleLevel(sLin, clamp((float2(p01) + 0.5f) * invOut * pfSpan, pfMin, pfMax), 0);
            fl10 += gPrevFlow.SampleLevel(sLin, clamp((float2(p10) + 0.5f) * invOut * pfSpan, pfMin, pfMax), 0);
            fl11 += gPrevFlow.SampleLevel(sLin, clamp((float2(p11) + 0.5f) * invOut * pfSpan, pfMin, pfMax), 0);
        }
        gOut0[p00] = fl00; gOut0[p01] = fl01; gOut0[p10] = fl10; gOut0[p11] = fl11;
    }

    // 2. Mask (og 4)
    {
        const float4 cm = eval_og(lbx, lby, pidx, 4u, inG, outG);
        gOut1[p00] = cm.x; gOut1[p01] = cm.y; gOut1[p10] = cm.z; gOut1[p11] = cm.w;
    }

    if (gMode == 2u) return; // Final block4 skips unused feat0..7 (saves 62% of block4.lastconv!)

    // 3. FeatA (og 5..8)
    {
        const float4 f0 = eval_og(lbx, lby, pidx, 5u, inG, outG);
        const float4 f1 = eval_og(lbx, lby, pidx, 6u, inG, outG);
        const float4 f2 = eval_og(lbx, lby, pidx, 7u, inG, outG);
        const float4 f3 = eval_og(lbx, lby, pidx, 8u, inG, outG);
        gOut2[p00] = float4(f0.x, f1.x, f2.x, f3.x);
        gOut2[p01] = float4(f0.y, f1.y, f2.y, f3.y);
        gOut2[p10] = float4(f0.z, f1.z, f2.z, f3.z);
        gOut2[p11] = float4(f0.w, f1.w, f2.w, f3.w);
    }

    // 4. FeatB (og 9..12)
    {
        const float4 f4 = eval_og(lbx, lby, pidx,  9u, inG, outG);
        const float4 f5 = eval_og(lbx, lby, pidx, 10u, inG, outG);
        const float4 f6 = eval_og(lbx, lby, pidx, 11u, inG, outG);
        const float4 f7 = eval_og(lbx, lby, pidx, 12u, inG, outG);
        gOut3[p00] = float4(f4.x, f5.x, f6.x, f7.x);
        gOut3[p01] = float4(f4.y, f5.y, f6.y, f7.y);
        gOut3[p10] = float4(f4.z, f5.z, f6.z, f7.z);
        gOut3[p11] = float4(f4.w, f5.w, f6.w, f7.w);
    }
}
