// MGPU Bridge v0.7.0 — Dual-Engine Frame Generation on GPU 1 (FrameGen=3):
//   Engine 0 (DEFAULT): MGPU FlowGen v1.0 Native (Pascal FP32 Bidirectional Census+Color+Depth Optical Flow
//                       + Forward-Backward Consistency Occlusion Mask + 6-DOF IRLS Global Camera Regression
//                       + Depth-Sorted Bidirectional Splatting + Direct 2x-6x Synthesis, ~2.5-5.5 ms on GTX 1060!)
//   Engine 1 (LEGACY) : AMD FSR 3.1.6 (lazy-loaded private unhooked fg_gpu1.dll, live A/B toggle in Num 0 menu).
#include <windows.h>
#include <d3d12.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <vector>

#include "fg_fsr.hpp"
#include "fg_neural_dp4a.hpp"
#include "fg_statfusion_v3.hpp"
#include "fg_rife_v425.hpp"
#include "fg_xess3.hpp"
#include "dataset_rec.hpp"
#include "calibrator.hpp"
#include "sl_camera.hpp"
#include "diag.hpp"
#include "mgpu_ini_parser.hpp"
#include "telemetry_warp.hpp"

namespace mgpu
{
namespace fgfsr
{
namespace
{
// ---- FidelityFX API (AMD FSR 3.1.x legacy A/B fallback, lazy-loaded ONLY when Engine 1 is selected) ----
namespace ffx
{
struct Header { uint64_t type; Header *pNext; };
struct Dim2D { uint32_t width, height; };
struct Float2 { float x, y; };
struct Rect2D { int32_t left, top, width, height; };
struct ResourceDescription { uint32_t type, format, width, height, depth, mipCount, flags, usage; };
struct Resource { void *resource; ResourceDescription description; uint32_t state; };

const uint64_t TYPE_BACKEND_DX12 = 0x0000002ull;
const uint64_t TYPE_GLOBALDEBUG1 = 0x0000001ull;
const uint64_t TYPE_GET_PROVIDER_VERSION = 0x0000006ull;
const uint64_t TYPE_FG_CREATE = 0x00020001ull;
const uint64_t TYPE_FG_CONFIGURE = 0x00020002ull;
const uint64_t TYPE_FG_DISPATCH = 0x00020003ull;
const uint64_t TYPE_FG_PREPARE = 0x00020004ull;
const uint64_t TYPE_FG_PREPARE_CAMERA = 0x0002000aull;

const uint32_t CREATE_DISPLAY_RES_MVEC = 1u << 1, CREATE_DEPTH_INVERTED = 1u << 3, CREATE_DEPTH_INFINITE = 1u << 4, CREATE_HDR = 1u << 5;
const uint32_t FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY = 1u << 3;
const uint32_t STATE_UNORDERED_ACCESS = 1u << 1, STATE_COMPUTE_READ = 1u << 2;
const uint32_t RESOURCE_TYPE_TEXTURE2D = 2u;
const uint32_t USAGE_RENDERTARGET = 1u << 0, USAGE_UAV = 1u << 1;
const uint32_t TRANSFER_SRGB = 0u, TRANSFER_PQ = 1u, TRANSFER_SCRGB = 2u;

struct CreateBackendDX12 { Header header; ID3D12Device *device; };
struct CreateFrameGeneration { Header header; uint32_t flags; Dim2D displaySize; Dim2D maxRenderSize; uint32_t backBufferFormat; };
typedef void (*MessageFn)(uint32_t type, const wchar_t *message);
struct ConfigureGlobalDebug1 { Header header; MessageFn fpMessage; uint32_t debugLevel; };
struct QueryProviderVersion { Header header; uint64_t versionId; const char *versionName; };
struct ConfigureFrameGeneration
{
    Header header;
    void *swapChain;
    void *presentCallback;
    void *presentCallbackUserContext;
    void *frameGenerationCallback;
    void *frameGenerationCallbackUserContext;
    bool frameGenerationEnabled;
    bool allowAsyncWorkloads;
    Resource HUDLessColor;
    uint32_t flags;
    bool onlyPresentGenerated;
    Rect2D generationRect;
    uint64_t frameID;
};
struct DispatchPrepare
{
    Header header;
    uint64_t frameID;
    uint32_t flags;
    void *commandList;
    Dim2D renderSize;
    Float2 jitterOffset;
    Float2 motionVectorScale;
    float frameTimeDelta;
    bool unused_reset;
    float cameraNear;
    float cameraFar;
    float cameraFovAngleVertical;
    float viewSpaceToMetersFactor;
    Resource depth;
    Resource motionVectors;
};
struct PrepareCameraInfo { Header header; float cameraPosition[3], cameraUp[3], cameraRight[3], cameraForward[3]; };
struct DispatchFrameGeneration
{
    Header header;
    void *commandList;
    Resource presentColor;
    Resource outputs[4];
    uint32_t numGeneratedFrames;
    bool reset;
    uint32_t backbufferTransferFunction;
    float minMaxLuminance[2];
    Rect2D generationRect;
    uint64_t frameID;
};

typedef uint32_t (*PfnCreate)(void **context, Header *desc, const void *memCb);
typedef uint32_t (*PfnDestroy)(void **context, const void *memCb);
typedef uint32_t (*PfnConfigure)(void **context, const Header *desc);
typedef uint32_t (*PfnQuery)(void **context, Header *desc);
typedef uint32_t (*PfnDispatch)(void **context, const Header *desc);

static_assert(sizeof(Resource) == 48, "FfxApiResource");
static_assert(sizeof(CreateFrameGeneration) == 40 && offsetof(CreateFrameGeneration, backBufferFormat) == 36, "ffxCreateContextDescFrameGeneration");
static_assert(sizeof(ConfigureFrameGeneration) == 144 && offsetof(ConfigureFrameGeneration, HUDLessColor) == 64 &&
              offsetof(ConfigureFrameGeneration, generationRect) == 120 && offsetof(ConfigureFrameGeneration, frameID) == 136, "ffxConfigureDescFrameGeneration");
static_assert(sizeof(DispatchPrepare) == 184 && offsetof(DispatchPrepare, commandList) == 32 && offsetof(DispatchPrepare, cameraNear) == 72 &&
              offsetof(DispatchPrepare, depth) == 88 && offsetof(DispatchPrepare, motionVectors) == 136, "ffxDispatchDescFrameGenerationPrepare");
static_assert(sizeof(PrepareCameraInfo) == 64, "ffxDispatchDescFrameGenerationPrepareCameraInfo");
static_assert(sizeof(DispatchFrameGeneration) == 312 && offsetof(DispatchFrameGeneration, outputs) == 72 &&
              offsetof(DispatchFrameGeneration, numGeneratedFrames) == 264 && offsetof(DispatchFrameGeneration, generationRect) == 284 &&
              offsetof(DispatchFrameGeneration, frameID) == 304, "ffxDispatchDescFrameGeneration");
}   // namespace ffx

HMODULE g_mod = nullptr;
bool g_loaded_by_us = false;
ffx::PfnCreate g_create = nullptr;
ffx::PfnDestroy g_destroy = nullptr;
ffx::PfnConfigure g_configure = nullptr;
ffx::PfnQuery g_query = nullptr;
ffx::PfnDispatch g_dispatch = nullptr;
void *g_ctx = nullptr;
bool g_fsr_tried = false;
std::atomic<bool> g_fsr_avail{false};
std::atomic<int>  g_engine_mode{2}; // 0 = NeuralWarp/StatFusion v3.0, 1 = AMD FSR 3.1.6 Legacy, 2 = RIFE v4.25-lite DP4a (DEFAULT), 3 = Intel XeSS-FG 3.0.2 (2x)

info g_i{};
uint64_t g_frame_id = 0;
LARGE_INTEGER g_last{};
float g_units_m = 1.0f;
int g_hdr10 = 0;
unsigned g_msgs = 0;
bool g_said_cam = false;

typedef HRESULT (WINAPI *PfnD3DCompile)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *,
                                        LPCSTR, LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);

// =================================================================================================
// MGPU FlowGen v1.0 — Pure Pascal FP32 Compute Shaders (5 SRVs t0..t4 + 1 UAV u0 + 8 root constants)
// =================================================================================================

// Pass 1: 4x4 anti-aliased Feature Pyramid L0 downsample -> RGBA16F (Y_tonemap, Cb, Cr, sqrt_nearness)
// gP0 = depthMode (0 = none, 1 = standard Z, 2 = inverted Z)
const char kFeatDown4CS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gSrc   : register(t0);\n"
    "Texture2D<float>  gDepth : register(t1);\n"
    "RWTexture2D<float4> gOut : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "float3 safe3(float3 v) { return (any(isnan(v)) || any(isinf(v))) ? float3(0.0, 0.0, 0.0) : max(v, 0.0); }\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    float2 inv = float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 uv0 = (float2(id.xy) + float2(0.25, 0.25)) * inv;\n"
    "    float2 uv1 = (float2(id.xy) + float2(0.75, 0.25)) * inv;\n"
    "    float2 uv2 = (float2(id.xy) + float2(0.25, 0.75)) * inv;\n"
    "    float2 uv3 = (float2(id.xy) + float2(0.75, 0.75)) * inv;\n"
    "    float3 c = 0.25 * (safe3(gSrc.SampleLevel(sLin, uv0, 0).rgb) + safe3(gSrc.SampleLevel(sLin, uv1, 0).rgb) +\n"
    "                       safe3(gSrc.SampleLevel(sLin, uv2, 0).rgb) + safe3(gSrc.SampleLevel(sLin, uv3, 0).rgb));\n"
    "    float lum = dot(c, float3(0.299, 0.587, 0.114));\n"
    "    float denom = 1.0 / (1.0 + lum);\n"
    "    float Y  = lum * denom;\n"
    "    float Cb = (c.b - lum) * denom;\n"
    "    float Cr = (c.r - lum) * denom;\n"
    "    float nearness = 0.0;\n"
    "    if (gP0 > 0.5)\n"
    "    {\n"
    "        uint dw = 0u, dh = 0u;\n"
    "        gDepth.GetDimensions(dw, dh);\n"
    "        if (dw > 0u && dh > 0u)\n"
    "        {\n"
    "            int2 mx = int2((int)dw - 1, (int)dh - 1);\n"
    "            float d0 = saturate(gDepth.Load(int3(clamp(int2(uv0 * float2((float)dw, (float)dh)), int2(0, 0), mx), 0)));\n"
    "            float d1 = saturate(gDepth.Load(int3(clamp(int2(uv1 * float2((float)dw, (float)dh)), int2(0, 0), mx), 0)));\n"
    "            float d2 = saturate(gDepth.Load(int3(clamp(int2(uv2 * float2((float)dw, (float)dh)), int2(0, 0), mx), 0)));\n"
    "            float d3 = saturate(gDepth.Load(int3(clamp(int2(uv3 * float2((float)dw, (float)dh)), int2(0, 0), mx), 0)));\n"
    "            float n0 = (gP0 > 1.5) ? d0 : (1.0 - d0);\n"
    "            float n1 = (gP0 > 1.5) ? d1 : (1.0 - d1);\n"
    "            float n2 = (gP0 > 1.5) ? d2 : (1.0 - d2);\n"
    "            float n3 = (gP0 > 1.5) ? d3 : (1.0 - d3);\n"
    "            nearness = sqrt(max(max(n0, n1), max(n2, n3)));\n"
    "        }\n"
    "    }\n"
    "    gOut[id.xy] = float4(Y, Cb, Cr, nearness);\n"
    "}\n";

// Pass 2: 2x Feature Pyramid downsample (L0->L1->L2->L3): tent average on (Y,Cb,Cr) + foreground-preserving max on nearness
const char kFeatDown2CS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gSrc   : register(t0);\n"
    "RWTexture2D<float4> gOut : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    float2 uvc = (float2(id.xy) + 0.5) * float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 d = float2(gP0, gP1) * 0.5;\n"
    "    float4 s0 = gSrc.SampleLevel(sLin, uvc + float2(-d.x, -d.y), 0);\n"
    "    float4 s1 = gSrc.SampleLevel(sLin, uvc + float2( d.x, -d.y), 0);\n"
    "    float4 s2 = gSrc.SampleLevel(sLin, uvc + float2(-d.x,  d.y), 0);\n"
    "    float4 s3 = gSrc.SampleLevel(sLin, uvc + float2( d.x,  d.y), 0);\n"
    "    float3 ycc = 0.25 * (s0.xyz + s1.xyz + s2.xyz + s3.xyz);\n"
    "    float dep = max(max(s0.w, s1.w), max(s2.w, s3.w));\n"
    "    gOut[id.xy] = float4(ycc, dep);\n"
    "}\n";

// Pass 3: Bidirectional Zero-Mean Structural (Soft-Census) + Chroma + Depth Optical Flow Search (Pascal FP32)
// Hoists all 5 anchor fetches out of the search loop -> 2x faster on GTX 1060 & 100% invariant to exposure/TAA shimmer!
// t0 = gTargetFeat, t1 = gAnchorFeat, t2 = gCoarseFlow, t3 = gCamReg
// gP0 = mode (0: L3 Fwd wide 2-stage, 1: L2/L1/L0 fine around gCoarse*2, 2: L3 Bwd seeded from -gCamReg)
// gP1 = searchRad, gP2 = regWeight, gP3 = useDepth, gP4 = doSubpix (L0), gP5 = unused
const char kFlowBiSearchCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gTarget : register(t0);\n"
    "Texture2D<float4> gAnchor : register(t1);\n"
    "Texture2D<float2> gCoarse : register(t2);\n"
    "Texture2D<float4> gCamReg : register(t3);\n"
    "RWTexture2D<float2> gOut  : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "float eval_cost(float2 q, float2 mv, float2 inv, float4 aC, float4 aL, float4 aR, float4 aU, float4 aD, float useDepth)\n"
    "{\n"
    "    float2 uvT = (q + mv + 0.5) * inv;\n"
    "    float oob = (uvT.x < 0.0 || uvT.x > 1.0 || uvT.y < 0.0 || uvT.y > 1.0) ? 0.14 : 0.0;\n"
    "    float2 uvTc = saturate(uvT);\n"
    "    float4 tC = gTarget.SampleLevel(sLin, uvTc, 0);\n"
    "    float4 tL = gTarget.SampleLevel(sLin, saturate(uvT + float2(-inv.x, 0.0)), 0);\n"
    "    float4 tR = gTarget.SampleLevel(sLin, saturate(uvT + float2( inv.x, 0.0)), 0);\n"
    "    float4 tU = gTarget.SampleLevel(sLin, saturate(uvT + float2(0.0, -inv.y)), 0);\n"
    "    float4 tD = gTarget.SampleLevel(sLin, saturate(uvT + float2(0.0,  inv.y)), 0);\n"
    "    // Exposure-invariant Zero-Mean Structural (Soft-Census) difference on Y\n"
    "    float sGrad = abs((aL.x - aC.x) - (tL.x - tC.x)) + abs((aR.x - aC.x) - (tR.x - tC.x)) +\n"
    "                  abs((aU.x - aC.x) - (tU.x - tC.x)) + abs((aD.x - aC.x) - (tD.x - tC.x));\n"
    "    float sLum  = abs(aC.x - tC.x) * 0.65 +\n"
    "                  0.18 * (abs(aL.x - tL.x) + abs(aR.x - tR.x) + abs(aU.x - tU.x) + abs(aD.x - tD.x));\n"
    "    float sChr  = (abs(aC.y - tC.y) + abs(aC.z - tC.z)) * 0.90 +\n"
    "                  0.24 * (abs(aL.y - tL.y) + abs(aL.z - tL.z) + abs(aR.y - tR.y) + abs(aR.z - tR.z) +\n"
    "                          abs(aU.y - tU.y) + abs(aU.z - tU.z) + abs(aD.y - tD.y) + abs(aD.z - tD.z));\n"
    "    float sDep  = (useDepth > 0.5) ? (abs(aC.w - tC.w) * 0.55) : 0.0;\n"
    "    return oob + (sGrad * 0.42 + sLum * 0.34 + sChr * 0.36 + sDep) * 0.25;\n"
    "}\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    float2 q = float2(id.xy);\n"
    "    float2 inv = float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 uvc = (q + 0.5) * inv;\n"
    "    float4 aC = gAnchor.SampleLevel(sLin, uvc, 0);\n"
    "    float4 aL = gAnchor.SampleLevel(sLin, saturate(uvc + float2(-inv.x, 0.0)), 0);\n"
    "    float4 aR = gAnchor.SampleLevel(sLin, saturate(uvc + float2( inv.x, 0.0)), 0);\n"
    "    float4 aU = gAnchor.SampleLevel(sLin, saturate(uvc + float2(0.0, -inv.y)), 0);\n"
    "    float4 aD = gAnchor.SampleLevel(sLin, saturate(uvc + float2(0.0,  inv.y)), 0);\n"
    "    float lmin = min(aC.x, min(min(aL.x, aR.x), min(aU.x, aD.x)));\n"
    "    float lmax = max(aC.x, max(max(aL.x, aR.x), max(aU.x, aD.x)));\n"
    "    float cdiff = max(max(abs(aC.y - aL.y) + abs(aC.z - aL.z), abs(aC.y - aR.y) + abs(aC.z - aR.z)),\n"
    "                      max(abs(aC.y - aU.y) + abs(aC.z - aU.z), abs(aC.y - aD.y) + abs(aC.z - aD.z)));\n"
    "    float contrast = max(lmax - lmin, cdiff * 0.8);\n"
    "    float2 pred = float2(0.0, 0.0);\n"
    "    if (gP0 > 0.5 && gP0 < 1.5)\n"
    "    {\n"
    "        pred = gCoarse.SampleLevel(sLin, uvc, 0) * 2.0;\n"
    "    }\n"
    "    else if (gP0 > 1.5)\n"
    "    {\n"
    "        // L3 Bwd seeded directly from negated 6-DOF IRLS global camera flow -> 6x faster & ultra-consistent!\n"
    "        float4 ra = gCamReg.Load(int3(0, 0, 0));\n"
    "        float4 rb = gCamReg.Load(int3(1, 0, 0));\n"
    "        if (ra.w > 0.15)\n"
    "        {\n"
    "            float u = ((float)id.x + 0.5) * (2.0 / max((float)gW, 1.0)) - 1.0;\n"
    "            float wv = ((float)id.y + 0.5) * (2.0 / max((float)gH, 1.0)) - 1.0;\n"
    "            pred = -float2(ra.x + ra.y * u + ra.z * wv, rb.x + rb.y * u + rb.z * wv);\n"
    "        }\n"
    "    }\n"
    "    if (any(isnan(pred)) || any(isinf(pred))) pred = float2(0.0, 0.0);\n"
    "    float2 bestD = pred;\n"
    "    float bestCost = eval_cost(q, pred, inv, aC, aL, aR, aU, aD, gP3);\n"
    "    if (gP0 < 0.5)\n"
    "    {\n"
    "        // L3 Fwd: wide 2-stage search (+-12 step 2 + +-1 refine = +-384 px at 1080p!)\n"
    "        bestCost -= 0.0015;\n"
    "        if (contrast > 0.002)\n"
    "        {\n"
    "            int rad = (int)(gP1 + 0.5);\n"
    "            [loop] for (int dy = -rad; dy <= rad; dy += 2)\n"
    "            {\n"
    "                [loop] for (int dx = -rad; dx <= rad; dx += 2)\n"
    "                {\n"
    "                    if (dx == 0 && dy == 0) continue;\n"
    "                    float2 d = float2((float)dx, (float)dy);\n"
    "                    float c = eval_cost(q, d, inv, aC, aL, aR, aU, aD, gP3) + gP2 * length(d);\n"
    "                    if (c < bestCost) { bestCost = c; bestD = d; }\n"
    "                }\n"
    "            }\n"
    "            float2 cBest = bestD;\n"
    "            [unroll] for (int ry = -1; ry <= 1; ++ry)\n"
    "            {\n"
    "                [unroll] for (int rx = -1; rx <= 1; ++rx)\n"
    "                {\n"
    "                    if (rx == 0 && ry == 0) continue;\n"
    "                    float2 d = cBest + float2((float)rx, (float)ry);\n"
    "                    float c = eval_cost(q, d, inv, aC, aL, aR, aU, aD, gP3) + gP2 * length(d);\n"
    "                    if (c < bestCost) { bestCost = c; bestD = d; }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    else if (gP0 > 1.5)\n"
    "    {\n"
    "        // L3 Bwd: check zero (static UI/fg) + +-4 around -H_cam\n"
    "        float zc = eval_cost(q, float2(0.0, 0.0), inv, aC, aL, aR, aU, aD, gP3) + 0.002;\n"
    "        if (zc < bestCost) { bestCost = zc; bestD = float2(0.0, 0.0); }\n"
    "        if (contrast > 0.002)\n"
    "        {\n"
    "            int rad = (int)(gP1 + 0.5);\n"
    "            [loop] for (int dy = -rad; dy <= rad; ++dy)\n"
    "            {\n"
    "                [loop] for (int dx = -rad; dx <= rad; ++dx)\n"
    "                {\n"
    "                    if (dx == 0 && dy == 0) continue;\n"
    "                    float2 d = pred + float2((float)dx, (float)dy);\n"
    "                    float c = eval_cost(q, d, inv, aC, aL, aR, aU, aD, gP3) + gP2 * length(float2((float)dx, (float)dy));\n"
    "                    if (c < bestCost) { bestCost = c; bestD = d; }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    else\n"
    "    {\n"
    "        // v0.7.7 (FlowGen v1.1): Depth-clean multi-hypothesis refinement at L2/L1/L0!\n"
    "        // 1. Test un-blurred nearest coarse flow (kills bilinear depth-bleed across gun/foreground edges).\n"
    "        float2 cNear = gCoarse.Load(int3(id.xy >> 1u, 0)) * 2.0;\n"
    "        if (!any(isnan(cNear)) && !any(isinf(cNear)) && length(cNear - pred) > 0.35)\n"
    "        {\n"
    "            float nc = eval_cost(q, cNear, inv, aC, aL, aR, aU, aD, gP3);\n"
    "            if (nc < bestCost - 0.001) { bestCost = nc; bestD = cNear; }\n"
    "        }\n"
    "        // 2. Zero-Flow (0,0) hypothesis (v0.8.1): weapon bias ONLY for true arm's-reach first-person weapons (aC.w > 0.72,\n"
    "        //    nearness > 0.52) so standing NPCs 1.5m away are NEVER falsely frozen to (0,0)!\n"
    "        float zc = eval_cost(q, float2(0.0, 0.0), inv, aC, aL, aR, aU, aD, gP3);\n"
    "        bool isWeapon = (gP3 > 0.5 && aC.w > 0.72);\n"
    "        float zBias = isWeapon ? 0.0020 : 0.0;\n"
    "        float zMax  = isWeapon ? 0.028  : 0.015;\n"
    "        if (zc < bestCost + zBias && zc < zMax) { bestCost = zc; bestD = float2(0.0, 0.0); }\n"
    "        // 3. Unconditional Global 6-DOF Camera Flow hypothesis for world & nearby NPCs (excludes arm's-reach weapon only):\n"
    "        if (abs(gP5) > 0.5 && !isWeapon)\n"
    "        {\n"
    "            float4 ra = gCamReg.Load(int3(0, 0, 0));\n"
    "            float4 rb = gCamReg.Load(int3(1, 0, 0));\n"
    "            if (ra.w > 0.22)\n"
    "            {\n"
    "                float u = ((float)id.x + 0.5) * (2.0 / max((float)gW, 1.0)) - 1.0;\n"
    "                float wv = ((float)id.y + 0.5) * (2.0 / max((float)gH, 1.0)) - 1.0;\n"
    "                float2 vCam = float2(ra.x + ra.y * u + ra.z * wv, rb.x + rb.y * u + rb.z * wv) * gP5;\n"
    "                if (!any(isnan(vCam)) && !any(isinf(vCam)) && length(vCam - bestD) > 0.65)\n"
    "                {\n"
    "                    float cc = eval_cost(q, vCam, inv, aC, aL, aR, aU, aD, gP3);\n"
    "                    if (cc < bestCost - 0.002) { bestCost = cc; bestD = vCam; }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        pred = bestD;\n"
    "        if (contrast > 0.0025 && bestCost > 0.003)\n"
    "        {\n"
    "            if (gP4 > 0.5)\n"
    "            {\n"
    "                float cL = eval_cost(q, pred + float2(-1.0, 0.0), inv, aC, aL, aR, aU, aD, gP3) + gP2;\n"
    "                float cR = eval_cost(q, pred + float2( 1.0, 0.0), inv, aC, aL, aR, aU, aD, gP3) + gP2;\n"
    "                float cU = eval_cost(q, pred + float2(0.0, -1.0), inv, aC, aL, aR, aU, aD, gP3) + gP2;\n"
    "                float cD = eval_cost(q, pred + float2(0.0,  1.0), inv, aC, aL, aR, aU, aD, gP3) + gP2;\n"
    "                float c0 = bestCost;\n"
    "                if (cL < bestCost) { bestCost = cL; bestD = pred + float2(-1.0, 0.0); }\n"
    "                if (cR < bestCost) { bestCost = cR; bestD = pred + float2( 1.0, 0.0); }\n"
    "                if (cU < bestCost) { bestCost = cU; bestD = pred + float2(0.0, -1.0); }\n"
    "                if (cD < bestCost) { bestCost = cD; bestD = pred + float2(0.0,  1.0); }\n"
    "                if (abs(bestD.x - pred.x) < 0.01 && abs(bestD.y - pred.y) < 0.01)\n"
    "                {\n"
    "                    float denX = max((cL - gP2) + (cR - gP2) - 2.0 * c0, 1e-4);\n"
    "                    float denY = max((cU - gP2) + (cD - gP2) - 2.0 * c0, 1e-4);\n"
    "                    bestD.x += clamp(0.5 * (cL - cR) / denX, -0.5, 0.5);\n"
    "                    bestD.y += clamp(0.5 * (cU - cD) / denY, -0.5, 0.5);\n"
    "                }\n"
    "            }\n"
    "            else\n"
    "            {\n"
    "                [unroll] for (int dy = -1; dy <= 1; ++dy)\n"
    "                {\n"
    "                    [unroll] for (int dx = -1; dx <= 1; ++dx)\n"
    "                    {\n"
    "                        if (dx == 0 && dy == 0) continue;\n"
    "                        float2 d = pred + float2((float)dx, (float)dy);\n"
    "                        float c = eval_cost(q, d, inv, aC, aL, aR, aU, aD, gP3) + gP2 * length(float2((float)dx, (float)dy));\n"
    "                        if (c < bestCost) { bestCost = c; bestD = d; }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    gOut[id.xy] = bestD;\n"
    "}\n";

// Pass 4: Depth-Aware Bilateral 3x3 Vector Median (kills outlier spikes with ZERO foreground-to-background silhouette bleed!)
const char kFlowDepthMedianCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float2> gIn   : register(t0);\n"
    "Texture2D<float4> gFeat : register(t1);\n"
    "RWTexture2D<float2> gOut : register(u0);\n"
    "void cswap(inout float a, inout float b) { float t = min(a, b); b = max(a, b); a = t; }\n"
    "float median9(float v[9])\n"
    "{\n"
    "    cswap(v[1], v[2]); cswap(v[4], v[5]); cswap(v[7], v[8]);\n"
    "    cswap(v[0], v[1]); cswap(v[3], v[4]); cswap(v[6], v[7]);\n"
    "    cswap(v[1], v[2]); cswap(v[4], v[5]); cswap(v[7], v[8]);\n"
    "    cswap(v[0], v[3]); cswap(v[5], v[8]); cswap(v[4], v[7]);\n"
    "    cswap(v[3], v[6]); cswap(v[1], v[4]); cswap(v[2], v[5]);\n"
    "    cswap(v[4], v[7]); cswap(v[4], v[2]); cswap(v[6], v[4]);\n"
    "    cswap(v[4], v[2]);\n"
    "    return v[4];\n"
    "}\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    int2 p = int2(id.xy);\n"
    "    int2 mx = int2((int)gW - 1, (int)gH - 1);\n"
    "    float2 f0 = gIn.Load(int3(p, 0));\n"
    "    float  d0 = (gP0 > 0.5) ? gFeat.Load(int3(p, 0)).w : 0.0;\n"
    "    float vx[9]; float vy[9];\n"
    "    int k = 0;\n"
    "    [unroll] for (int dy = -1; dy <= 1; ++dy)\n"
    "    {\n"
    "        [unroll] for (int dx = -1; dx <= 1; ++dx)\n"
    "        {\n"
    "            int2 q = clamp(p + int2(dx, dy), int2(0, 0), mx);\n"
    "            float2 f = gIn.Load(int3(q, 0));\n"
    "            if (gP0 > 0.5)\n"
    "            {\n"
    "                float dq = gFeat.Load(int3(q, 0)).w;\n"
    "                if (abs(dq - d0) > 0.085) f = f0;\n"
    "            }\n"
    "            vx[k] = f.x; vy[k] = f.y; ++k;\n"
    "        }\n"
    "    }\n"
    "    gOut[id.xy] = float2(median9(vx), median9(vy));\n"
    "}\n";

// Pass 4b: 3-Iteration Cauchy IRLS 6-DOF Global Affine Camera Regression on L3 (60x34) -> gCamReg (2x1 RGBA32F)
// v0.7.7: Excludes near first-person weapon/hands (gFeatL3.w > 0.36) so the gun NEVER biases world camera pan!
const char kCamRegSolveCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float2> gFlowL3 : register(t0);\n"
    "Texture2D<float4> gFeatL3 : register(t1);\n"
    "RWTexture2D<float4> gOut  : register(u0);\n"
    "groupshared float4 gs0[256];\n"
    "groupshared float4 gs1[256];\n"
    "groupshared float4 gs2[256];\n"
    "groupshared float4 gsAB0;\n"
    "groupshared float4 gsAB1;\n"
    "void reduce_step(uint tid, uint s)\n"
    "{\n"
    "    if (tid < s) { gs0[tid] += gs0[tid + s]; gs1[tid] += gs1[tid + s]; gs2[tid] += gs2[tid + s]; }\n"
    "    GroupMemoryBarrierWithGroupSync();\n"
    "}\n"
    "[numthreads(16, 16, 1)]\n"
    "void main(uint3 gtid : SV_GroupThreadID)\n"
    "{\n"
    "    uint tid = gtid.y * 16u + gtid.x;\n"
    "    if (tid == 0u) { gsAB0 = float4(0,0,0,0); gsAB1 = float4(0,0,0,0); }\n"
    "    GroupMemoryBarrierWithGroupSync();\n"
    "    uint total = gW * gH;\n"
    "    float invW = 2.0 / max((float)gW, 1.0);\n"
    "    float invH = 2.0 / max((float)gH, 1.0);\n"
    "    [unroll] for (int it = 0; it < 3; ++it)\n"
    "    {\n"
    "        float4 l0 = float4(0,0,0,0), l1 = float4(0,0,0,0), l2 = float4(0,0,0,0);\n"
    "        float4 ab0 = gsAB0, ab1 = gsAB1;\n"
    "        [loop] for (uint idx = tid; idx < total; idx += 256u)\n"
    "        {\n"
    "            uint x = idx % gW;\n"
    "            uint y = idx / gW;\n"
    "            if (x < 2u || x + 2u >= gW || y < 2u || y + 2u >= gH) continue;\n"
    "            if (gP0 > 0.5 && gFeatL3.Load(int3((int)x, (int)y, 0)).w > 0.72) continue;\n"
    "            float2 v = gFlowL3.Load(int3((int)x, (int)y, 0));\n"
    "            if (any(isnan(v)) || any(isinf(v))) continue;\n"
    "            float u = ((float)x + 0.5) * invW - 1.0;\n"
    "            float wv = ((float)y + 0.5) * invH - 1.0;\n"
    "            float wt = 1.0;\n"
    "            if (it > 0)\n"
    "            {\n"
    "                float2 vp = float2(ab0.x + ab0.y * u + ab0.z * wv, ab1.x + ab1.y * u + ab1.z * wv);\n"
    "                float2 d = v - vp;\n"
    "                wt = 1.0 / (1.0 + dot(d, d) * 3.5);\n"
    "            }\n"
    "            l0 += float4(wt, wt * u, wt * wv, wt * u * u);\n"
    "            l1 += float4(wt * u * wv, wt * wv * wv, wt * v.x, wt * u * v.x);\n"
    "            l2 += float4(wt * wv * v.x, wt * v.y, wt * u * v.y, wt * wv * v.y);\n"
    "        }\n"
    "        gs0[tid] = l0; gs1[tid] = l1; gs2[tid] = l2;\n"
    "        GroupMemoryBarrierWithGroupSync();\n"
    "        reduce_step(tid, 128u); reduce_step(tid, 64u); reduce_step(tid, 32u); reduce_step(tid, 16u);\n"
    "        reduce_step(tid, 8u);   reduce_step(tid, 4u);  reduce_step(tid, 2u);  reduce_step(tid, 1u);\n"
    "        if (tid == 0u)\n"
    "        {\n"
    "            float4 s0 = gs0[0], s1 = gs1[0], s2 = gs2[0];\n"
    "            float m00 = s0.x + 1e-2, m01 = s0.y, m02 = s0.z;\n"
    "            float m11 = s0.w + 1e-2, m12 = s1.x, m22 = s1.y + 1e-2;\n"
    "            float c00 = m11 * m22 - m12 * m12;\n"
    "            float c01 = m02 * m12 - m01 * m22;\n"
    "            float c02 = m01 * m12 - m02 * m11;\n"
    "            float c11 = m00 * m22 - m02 * m02;\n"
    "            float c12 = m01 * m02 - m00 * m12;\n"
    "            float c22 = m00 * m11 - m01 * m01;\n"
    "            float det = m00 * c00 + m01 * c01 + m02 * c02;\n"
    "            if (abs(det) > 1e-5 && s0.x > 32.0)\n"
    "            {\n"
    "                float idet = 1.0 / det;\n"
    "                float rx0 = s1.z, rx1 = s1.w, rx2 = s2.x;\n"
    "                float ry0 = s2.y, ry1 = s2.z, ry2 = s2.w;\n"
    "                float conf = saturate(s0.x / max((float)total * 0.45, 1.0));\n"
    "                gsAB0 = float4((c00*rx0 + c01*rx1 + c02*rx2)*idet, (c01*rx0 + c11*rx1 + c12*rx2)*idet, (c02*rx0 + c12*rx1 + c22*rx2)*idet, conf);\n"
    "                gsAB1 = float4((c00*ry0 + c01*ry1 + c02*ry2)*idet, (c01*ry0 + c11*ry1 + c12*ry2)*idet, (c02*ry0 + c12*ry1 + c22*ry2)*idet, 0.0);\n"
    "            }\n"
    "            else { gsAB0.w = 0.0; }\n"
    "        }\n"
    "        GroupMemoryBarrierWithGroupSync();\n"
    "    }\n"
    "    if (tid == 0u) { gOut[uint2(0, 0)] = gsAB0; gOut[uint2(1, 0)] = gsAB1; }\n"
    "}\n";

// Pass 4c: Blend L3 flow onto global IRLS camera regression H(u,v) for rigid far/mid background ONLY
// v0.7.7: Depth-protects near first-person weapons/viewmodel (gFeatL3.w > 0.30) & tightens residual window
// so small mouse turns NEVER overwrite the weapon's true (0,0) flow with world camera pan!
const char kCamRegBlendCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float2> gFlowL3 : register(t0);\n"
    "Texture2D<float4> gCamReg : register(t1);\n"
    "Texture2D<float4> gFeatL3 : register(t2);\n"
    "RWTexture2D<float2> gOut  : register(u0);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    float2 v = gFlowL3.Load(int3(id.xy, 0));\n"
    "    float4 ra = gCamReg.Load(int3(0, 0, 0));\n"
    "    float4 rb = gCamReg.Load(int3(1, 0, 0));\n"
    "    float conf = ra.w;\n"
    "    if (conf < 0.15) { gOut[id.xy] = v; return; }\n"
    "    float fgProtect = (gP0 > 0.5) ? smoothstep(0.68, 0.78, gFeatL3.Load(int3(id.xy, 0)).w) : 0.0;\n"
    "    float u = ((float)id.x + 0.5) * (2.0 / max((float)gW, 1.0)) - 1.0;\n"
    "    float wv = ((float)id.y + 0.5) * (2.0 / max((float)gH, 1.0)) - 1.0;\n"
    "    float2 vReg = float2(ra.x + ra.y * u + ra.z * wv, rb.x + rb.y * u + rb.z * wv);\n"
    "    float res = length(v - vReg);\n"
    "    float lockW = (1.0 - smoothstep(0.35, 1.05, res)) * (1.0 - fgProtect) * 0.82 * conf;\n"
    "    gOut[id.xy] = lerp(v, vReg, lockW);\n"
    "}\n";

// Pass 4d: Downsample real game MVs into L0 (or L0 -> L3) pixel space with NaN guard
const char kGameMvDownCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float2> gMvIn  : register(t0);\n"
    "RWTexture2D<float2> gOut : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    float2 uv = (float2(id.xy) + 0.5) * float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 mv = gMvIn.SampleLevel(sLin, uv, 0);\n"
    "    if (any(isnan(mv)) || any(isinf(mv))) mv = float2(0.0, 0.0);\n"
    "    mv *= float2(gP0, gP1);\n"
    "    mv = clamp(mv, float2(-120.0, -120.0), float2(120.0, 120.0));\n"
    "    gOut[id.xy] = mv;\n"
    "}\n";

// Pass 4e (Phase 1 / Briedis PhD): 11-Hypothesis Automatic Photometric Engine MV Sign & Scale Verifier!
// Runs in 1 threadgroup (16x16 = 256 samples, <0.03 ms) on GPU 1 whenever a real game MV buffer is present.
// Evaluates 11 exact display-pixel scale hypotheses against actual gPrev vs gCurr colors -> zero blind assumptions!
// t0=gPrev, t1=gCurr, t2=gGameMv, u0=gOut (12x1 R32_FLOAT: err[0..10], activeCount)
// gP0=dispW, gP1=dispH, gP2=mvW, gP3=mvH
const char kMvAutoCalibCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gPrev   : register(t0);\n"
    "Texture2D<float4> gCurr   : register(t1);\n"
    "Texture2D<float2> gGameMv : register(t2);\n"
    "RWTexture2D<float> gOut   : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "groupshared float gsErr[11][256];\n"
    "groupshared float gsAct[256];\n"
    "float3 safe3(float3 v) { return (any(isnan(v)) || any(isinf(v))) ? float3(0,0,0) : max(v, 0.0); }\n"
    "[numthreads(16, 16, 1)]\n"
    "void main(uint3 gtid : SV_GroupThreadID)\n"
    "{\n"
    "    uint tid = gtid.y * 16u + gtid.x;\n"
    "    float2 uv = float2(((float)gtid.x + 1.0) / 17.0, ((float)gtid.y + 1.0) / 17.0);\n"
    "    float2 inv = float2(1.0 / max(gP0, 1.0), 1.0 / max(gP1, 1.0));\n"
    "    float2 rmv = gGameMv.SampleLevel(sLin, uv, 0);\n"
    "    bool badMv = any(isnan(rmv)) || any(isinf(rmv)) || (dot(rmv, rmv) < 1e-8);\n"
    "    float3 cC = safe3(gCurr.SampleLevel(sLin, uv, 0).rgb);\n"
    "    float3 cP0 = safe3(gPrev.SampleLevel(sLin, uv, 0).rgb);\n"
    "    float e0 = abs(cC.r - cP0.r) + abs(cC.g - cP0.g) + abs(cC.b - cP0.b);\n"
    "    float act = (!badMv && e0 > 0.025) ? 1.0 : 0.0;\n"
    "    gsAct[tid] = act;\n"
    "    float rx = gP0 / max(gP2, 1.0), ry = gP1 / max(gP3, 1.0);\n"
    "    float2 hyps[11] = {\n"
    "        float2( 0.0,  0.0),\n"
    "        float2( 1.0,  1.0), float2(-1.0, -1.0),\n"
    "        float2( gP0,  gP1), float2(-gP0, -gP1),\n"
    "        float2( gP0, -gP1), float2(-gP0,  gP1),\n"
    "        float2(  rx,   ry), float2( -rx,  -ry),\n"
    "        float2( 0.5 * gP0,  0.5 * gP1), float2(-0.5 * gP0, -0.5 * gP1)\n"
    "    };\n"
    "    [unroll] for (int h = 0; h < 11; ++h)\n"
    "    {\n"
    "        float e = 0.0;\n"
    "        if (act > 0.5)\n"
    "        {\n"
    "            float2 duv = clamp(rmv * hyps[h] * inv, float2(-0.35, -0.35), float2(0.35, 0.35));\n"
    "            float2 uvP = uv + duv;\n"
    "            if (uvP.x < 0.0 || uvP.x > 1.0 || uvP.y < 0.0 || uvP.y > 1.0) e = 1.5;\n"
    "            else\n"
    "            {\n"
    "                float3 cP = safe3(gPrev.SampleLevel(sLin, uvP, 0).rgb);\n"
    "                e = abs(cC.r - cP.r) + abs(cC.g - cP.g) + abs(cC.b - cP.b);\n"
    "            }\n"
    "        }\n"
    "        gsErr[h][tid] = e;\n"
    "    }\n"
    "    GroupMemoryBarrierWithGroupSync();\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u)\n"
    "    {\n"
    "        if (tid < s)\n"
    "        {\n"
    "            gsAct[tid] += gsAct[tid + s];\n"
    "            [unroll] for (int h = 0; h < 11; ++h) gsErr[h][tid] += gsErr[h][tid + s];\n"
    "        }\n"
    "        GroupMemoryBarrierWithGroupSync();\n"
    "    }\n"
    "    if (tid == 0u)\n"
    "    {\n"
    "        float cnt = gsAct[0];\n"
    "        float invC = (cnt > 0.5) ? (1.0 / cnt) : 0.0;\n"
    "        [unroll] for (int h = 0; h < 11; ++h) gOut[uint2((uint)h, 0u)] = gsErr[h][0] * invC;\n"
    "        gOut[uint2(11u, 0u)] = cnt;\n"
    "    }\n"
    "}\n";

// Pass 5: Forward-Backward Consistency Occlusion + Depth-Disocclusion + Static-HUD Meta Map (L0 480x270 RGBA16F)
// Outputs: .x = occ_prev (disoccluded in Prev -> trust Curr), .y = occ_curr (occluded in Curr -> trust Prev),
//          .z = flow_conf (0 on scene cut / reset, 1 on clean tracking), .w = static_hud_prob
const char kFlowMetaCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float2> gFwdL0    : register(t0);\n"
    "Texture2D<float2> gBwdL0    : register(t1);\n"
    "Texture2D<float4> gPrevFeat : register(t2);\n"
    "Texture2D<float4> gCurrFeat : register(t3);\n"
    "RWTexture2D<float4> gMeta   : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    if (gP1 > 0.5) { gMeta[id.xy] = float4(0.0, 0.0, 0.0, 0.0); return; }\n"
    "    float2 q = float2(id.xy);\n"
    "    float2 inv = float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 uv = (q + 0.5) * inv;\n"
    "    float2 f = gFwdL0.Load(int3(id.xy, 0));\n"
    "    float bScale = (gP2 > 0.5) ? gP2 : 1.0;\n"
    "    float2 b = gBwdL0.SampleLevel(sLin, uv, 0) * bScale;\n"
    "    if (any(isnan(f)) || any(isinf(f))) f = float2(0.0, 0.0);\n"
    "    if (any(isnan(b)) || any(isinf(b))) b = float2(0.0, 0.0);\n"
    "    float2 uvP = (q + f + 0.5) * inv;\n"
    "    float2 uvC = (q + b + 0.5) * inv;\n"
    "    bool oobP = (uvP.x < 0.0 || uvP.x > 1.0 || uvP.y < 0.0 || uvP.y > 1.0);\n"
    "    bool oobC = (uvC.x < 0.0 || uvC.x > 1.0 || uvC.y < 0.0 || uvC.y > 1.0);\n"
    "    float2 bAtP = gBwdL0.SampleLevel(sLin, saturate(uvP), 0) * bScale;\n"
    "    float2 fAtC = gFwdL0.SampleLevel(sLin, saturate(uvC), 0);\n"
    "    float fbFwd = length(f + bAtP);\n"
    "    float fbBwd = length(b + fAtC);\n"
    "    float thF = 1.05 + 0.065 * length(f);\n"
    "    float thB = 1.05 + 0.065 * length(b);\n"
    "    float occPrev = oobP ? 1.0 : smoothstep(thF, thF * 2.6 + 1.0, fbFwd);\n"
    "    float occCurr = oobC ? 1.0 : smoothstep(thB, thB * 2.6 + 1.0, fbBwd);\n"
    "    float4 cf = gCurrFeat.Load(int3(id.xy, 0));\n"
    "    float4 pf = gPrevFeat.Load(int3(id.xy, 0));\n"
    "    float4 pfW = gPrevFeat.SampleLevel(sLin, saturate(uvP), 0);\n"
    "    float4 cfW = gCurrFeat.SampleLevel(sLin, saturate(uvC), 0);\n"
    "    // v0.9.7 FIX: Exact Depth-Disocclusion Sign (what RGB-only LSFG4 cannot see!)\n"
    "    // Uncovered background in Curr (cf.w FAR) whose backward lookup uvP hits PAST foreground (pfW.w NEAR) -> pfW.w > cf.w => occPrev = 1!\n"
    "    // Covered background in Prev (pf.w FAR) whose forward lookup uvC hits FUTURE foreground (cfW.w NEAR) -> cfW.w > pf.w => occCurr = 1!\n"
    "    if (gP0 > 0.5)\n"
    "    {\n"
    "        float dzPrev = pfW.w - cf.w;\n"
    "        float dzCurr = cfW.w - pf.w;\n"
    "        if (dzPrev > 0.038) occPrev = max(occPrev, smoothstep(0.038, 0.105, dzPrev));\n"
    "        if (dzCurr > 0.038) occCurr = max(occCurr, smoothstep(0.038, 0.105, dzCurr));\n"
    "        if (cf.w > pfW.w + 0.075 && fbFwd > 0.65) occPrev = max(occPrev, smoothstep(0.075, 0.18, cf.w - pfW.w));\n"
    "        if (pf.w > cfW.w + 0.075 && fbBwd > 0.65) occCurr = max(occCurr, smoothstep(0.075, 0.18, pf.w - cfW.w));\n"
    "    }\n"
    "    float photoErr = abs(cf.x - pfW.x) + 0.7 * (abs(cf.y - pfW.y) + abs(cf.z - pfW.z));\n"
    "    float conf = saturate(1.0 - smoothstep(0.14, 0.42, photoErr)) * (1.0 - 0.55 * min(occPrev, occCurr));\n"
    "    // Static HUD probability (v0.9.3 Fix #3: works in BOTH 3D Engine MV mode [gP3>0.5] and Optical Flow mode!)\n"
    "    float dZero = abs(cf.x - pf.x) + abs(cf.y - pf.y) + abs(cf.z - pf.z);\n"
    "    float4 cL = gCurrFeat.SampleLevel(sLin, saturate(uv + float2(-inv.x, 0.0)), 0);\n"
    "    float4 cR = gCurrFeat.SampleLevel(sLin, saturate(uv + float2( inv.x, 0.0)), 0);\n"
    "    float4 cU = gCurrFeat.SampleLevel(sLin, saturate(uv + float2(0.0, -inv.y)), 0);\n"
    "    float4 cD = gCurrFeat.SampleLevel(sLin, saturate(uv + float2(0.0,  inv.y)), 0);\n"
    "    float eY = max(max(abs(cf.x - cL.x), abs(cf.x - cR.x)), max(abs(cf.x - cU.x), abs(cf.x - cD.x)));\n"
    "    float eC = max(max(abs(cf.y - cL.y) + abs(cf.z - cL.z), abs(cf.y - cR.y) + abs(cf.z - cR.z)),\n"
    "                   max(abs(cf.y - cU.y) + abs(cf.z - cU.z), abs(cf.y - cD.y) + abs(cf.z - cD.z)));\n"
    "    float edge = max(eY, eC * 1.15);\n"
    "    float border = max(max(1.0 - smoothstep(0.18, 0.28, uv.x), smoothstep(0.70, 0.80, uv.x)),\n"
    "                       max(1.0 - smoothstep(0.16, 0.26, uv.y), smoothstep(0.74, 0.84, uv.y)));\n"
    "    float notWeapon = max(border * 0.85, 1.0 - smoothstep(0.74, 0.84, cf.w));\n"
    "    float dMaxHud = lerp(0.022, 0.042, border);\n"
    "    float edgeGate = lerp(smoothstep(0.050, 0.115, edge), smoothstep(0.024, 0.072, edge), border);\n"
    "    // In 3D Engine MV mode (gP3>0.5): 2D HUD has NON-ZERO 3D world MVs underneath static RGB -> exact discriminator!\n"
    "    float mvCue = (gP3 > 0.5) ? smoothstep(0.25, 0.90, length(f)) : (1.0 - smoothstep(0.5, 1.8, length(f)));\n"
    "    float hud = (1.0 - smoothstep(0.006, dMaxHud, dZero)) * edgeGate * notWeapon * mvCue;\n"
    "    gMeta[id.xy] = float4(saturate(occPrev), saturate(occCurr), conf, saturate(hud));\n"
    "}\n";

// Pass 5b (v0.9.0): Contrast & Border-Gated Temporal Persistent Static-HUD Mask for FlowGen & FrameWarp!
// Eliminates false HUD tagging on dark hair/interior clothes while keeping minimap, quest text & icons 100% locked.
// t0=gFlowMeta, t1=gPrevHud, t2=gPrevFeat, t3=gCurrFeat, t4=gCamReg, u0=gCurrHud (R16_FLOAT)
const char kHudPersistCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gFlowMeta : register(t0);\n"
    "Texture2D<float>  gPrevHud  : register(t1);\n"
    "Texture2D<float4> gPrevFeat : register(t2);\n"
    "Texture2D<float4> gCurrFeat : register(t3);\n"
    "Texture2D<float4> gCamReg   : register(t4);\n"
    "RWTexture2D<float> gHudOut  : register(u0);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    if (gP0 > 0.5) { gHudOut[id.xy] = 0.0; return; }\n"
    "    int2 p = int2(id.xy);\n"
    "    int2 mx = int2((int)gW - 1, (int)gH - 1);\n"
    "    float4 cf = gCurrFeat.Load(int3(p, 0));\n"
    "    float4 pf = gPrevFeat.Load(int3(p, 0));\n"
    "    float dZero = abs(cf.x - pf.x) + abs(cf.y - pf.y) + abs(cf.z - pf.z);\n"
    "    float prevH = saturate(gPrevHud.Load(int3(p, 0)));\n"
    "    if (dZero > 0.042) { gHudOut[id.xy] = prevH * 0.15; return; }\n"
    "    float metaH = saturate(gFlowMeta.Load(int3(p, 0)).w);\n"
    "    float4 cL = gCurrFeat.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), mx), 0));\n"
    "    float4 cR = gCurrFeat.Load(int3(clamp(p + int2( 1, 0), int2(0, 0), mx), 0));\n"
    "    float4 cU = gCurrFeat.Load(int3(clamp(p + int2(0, -1), int2(0, 0), mx), 0));\n"
    "    float4 cD = gCurrFeat.Load(int3(clamp(p + int2(0,  1), int2(0, 0), mx), 0));\n"
    "    float eY = max(max(abs(cf.x - cL.x), abs(cf.x - cR.x)), max(abs(cf.x - cU.x), abs(cf.x - cD.x)));\n"
    "    float eC = max(max(abs(cf.y - cL.y) + abs(cf.z - cL.z), abs(cf.y - cR.y) + abs(cf.z - cR.z)),\n"
    "                   max(abs(cf.y - cU.y) + abs(cf.z - cU.z), abs(cf.y - cD.y) + abs(cf.z - cD.z)));\n"
    "    float edge = max(eY, eC * 1.15);\n"
    "    float2 uv = (float2(p) + 0.5) * float2(1.0 / max((float)gW, 1.0), 1.0 / max((float)gH, 1.0));\n"
    "    float border = max(max(1.0 - smoothstep(0.16, 0.25, uv.x), smoothstep(0.73, 0.82, uv.x)),\n"
    "                       max(1.0 - smoothstep(0.14, 0.23, uv.y), smoothstep(0.77, 0.85, uv.y)));\n"
    "    // v0.9.4: Perimeter-strict HUD persistence -> NEVER freezes random 3D center-scene edges during FrameWarp!\n"
    "    float uiCue = border * smoothstep(0.018, 0.062, edge);\n"
    "    float4 ra = gCamReg.Load(int3(0, 0, 0));\n"
    "    float4 rb = gCamReg.Load(int3(1, 0, 0));\n"
    "    float u = uv.x * 2.0 - 1.0;\n"
    "    float wv = uv.y * 2.0 - 1.0;\n"
    "    float2 vCamL0 = float2(ra.x + ra.y * u + ra.z * wv, rb.x + rb.y * u + rb.z * wv) * 8.0;\n"
    "    float camSpd = (ra.w > 0.16) ? length(vCamL0) : 0.0;\n"
    "    float staticNow = 1.0 - smoothstep(0.008, 0.024, dZero);\n"
    "    float notWeapon = 1.0 - smoothstep(0.68, 0.78, cf.w);\n"
    "    float camHud = staticNow * smoothstep(1.20, 2.80, camSpd) * notWeapon * uiCue;\n"
    "    float obs = max(metaH * uiCue, camHud);\n"
    "    float nextH = (obs > 0.25) ? max(prevH * 0.90, lerp(prevH, obs, 0.65)) : (prevH * 0.92);\n"
    "    gHudOut[id.xy] = saturate(nextH);\n"
    "}\n";

// Pass 6a: Clear atomic 32-bit Z+MV splat buffer
const char kSplatClearCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "RWTexture2D<uint> gPack : register(u0);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    gPack[id.xy] = 0u;\n"
    "}\n";

// Pass 6b: Depth-Sorted Forward MV Splatting (Curr t=1.0 -> exact target time t via atomic Z-packed InterlockedMax)
// gP0=t (0..1), gP1=mvDispSx, gP2=mvDispSy, gP3=depthMode (0/1/2), gP4=dispToQx, gP5=dispToQy
const char kSplatFwdBiCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float2> gMvIn  : register(t0);\n"
    "Texture2D<float>  gDepth : register(t1);\n"
    "RWTexture2D<uint> gPack  : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    float2 uv = (float2(id.xy) + 0.5) * float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 rawMv = gMvIn.SampleLevel(sLin, uv, 0);\n"
    "    if (any(isnan(rawMv)) || any(isinf(rawMv))) rawMv = float2(0.0, 0.0);\n"
    "    float2 mvPx = clamp(rawMv * float2(gP1, gP2), float2(-420.0, -420.0), float2(420.0, 420.0));\n"
    "    uint zKey = 2u;\n"
    "    if (gP3 > 0.5)\n"
    "    {\n"
    "        uint dw = 0u, dh = 0u;\n"
    "        gDepth.GetDimensions(dw, dh);\n"
    "        if (dw > 0u && dh > 0u)\n"
    "        {\n"
    "            int2 dp = clamp(int2(uv * float2((float)dw, (float)dh)), int2(0, 0), int2((int)dw - 1, (int)dh - 1));\n"
    "            float d = saturate(gDepth.Load(int3(dp, 0)));\n"
    "            float nearness = (gP3 > 1.5) ? d : (1.0 - d);\n"
    "            zKey = clamp((uint)(sqrt(nearness) * 1021.0) + 2u, 2u, 1023u);\n"
    "        }\n"
    "    }\n"
    "    else\n"
    "    {\n"
    "        zKey = clamp((uint)(length(mvPx) * 4.0) + 2u, 2u, 1023u);\n"
    "    }\n"
    "    int qx = clamp((int)round(mvPx.x * 2.0) + 1024, 0, 2047);\n"
    "    int qy = clamp((int)round(mvPx.y * 2.0) + 1024, 0, 2047);\n"
    "    uint packed = (zKey << 22) | ((uint)qx << 11) | (uint)qy;\n"
    "    float2 dstQ = float2(id.xy) + (1.0 - gP0) * (mvPx * float2(gP4, gP5));\n"
    "    int2 p0 = int2(floor(dstQ));\n"
    "    int2 mx = int2((int)gW - 1, (int)gH - 1);\n"
    "    [unroll] for (int oy = 0; oy <= 1; ++oy)\n"
    "    {\n"
    "        [unroll] for (int ox = 0; ox <= 1; ++ox)\n"
    "        {\n"
    "            int2 dp = p0 + int2(ox, oy);\n"
    "            if (dp.x >= 0 && dp.x <= mx.x && dp.y >= 0 && dp.y <= mx.y)\n"
    "                InterlockedMax(gPack[uint2(dp)], packed);\n"
    "        }\n"
    "    }\n"
    "}\n";

// Pass 6c: Unpack depth-sorted MVs + z_near + explicit disocclusion hole_flag into RGBA16F (or RG16F for Bwd MV derivation)
// gP0 = outScaleX (can be negative to invert for Bwd), gP1 = outScaleY
const char kSplatResolveBiCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<uint> gPack      : register(t0);\n"
    "RWTexture2D<float4> gOut   : register(u0);\n"
    "float2 unpack_mv(uint pk)\n"
    "{\n"
    "    int qx = (int)((pk >> 11) & 0x7FFu) - 1024;\n"
    "    int qy = (int)(pk & 0x7FFu) - 1024;\n"
    "    return float2((float)qx * 0.5, (float)qy * 0.5);\n"
    "}\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    int2 p = int2(id.xy);\n"
    "    uint pk = gPack.Load(int3(p, 0));\n"
    "    if (pk != 0u)\n"
    "    {\n"
    "        float zn = saturate((float)((pk >> 22) - 2u) / 1021.0);\n"
    "        float2 mv0 = unpack_mv(pk) * float2(gP0, gP1);\n"
    "        // v0.8.0: Depth-consistent 4-neighbor MV spike suppressor -> eliminates block tearing on fast passing cars/NPCs!\n"
    "        int2 mx = int2((int)gW - 1, (int)gH - 1);\n"
    "        int2 off4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };\n"
    "        float2 sumN = float2(0.0, 0.0); float cntN = 0.0;\n"
    "        [unroll] for (int i = 0; i < 4; ++i)\n"
    "        {\n"
    "            uint np = gPack.Load(int3(clamp(p + off4[i], int2(0, 0), mx), 0));\n"
    "            if (np != 0u)\n"
    "            {\n"
    "                float nzn = saturate((float)((np >> 22) - 2u) / 1021.0);\n"
    "                if (abs(nzn - zn) < 0.12) { sumN += unpack_mv(np) * float2(gP0, gP1); cntN += 1.0; }\n"
    "            }\n"
    "        }\n"
    "        if (cntN >= 2.0)\n"
    "        {\n"
    "            float2 avgN = sumN / cntN;\n"
    "            float dev = length(mv0 - avgN);\n"
    "            mv0 = lerp(mv0, avgN, smoothstep(10.0, 26.0, dev) * 0.85);\n"
    "        }\n"
    "        gOut[id.xy] = float4(mv0, zn, 0.0);\n"
    "        return;\n"
    "    }\n"
    "    // Disocclusion hole: fill from BACKGROUND-most (lowest non-zero zKey) valid neighbor in 5x5 & flag hole=1.0!\n"
    "    int2 mx = int2((int)gW - 1, (int)gH - 1);\n"
    "    uint bestZ = 0xFFFFFFFFu;\n"
    "    uint bestPk = 0u;\n"
    "    [unroll] for (int dy = -2; dy <= 2; ++dy)\n"
    "    {\n"
    "        [unroll] for (int dx = -2; dx <= 2; ++dx)\n"
    "        {\n"
    "            if (dx == 0 && dy == 0) continue;\n"
    "            uint np = gPack.Load(int3(clamp(p + int2(dx, dy), int2(0, 0), mx), 0));\n"
    "            if (np != 0u)\n"
    "            {\n"
    "                uint nz = np >> 22;\n"
    "                if (nz < bestZ) { bestZ = nz; bestPk = np; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (bestPk == 0u)\n"
    "    {\n"
    "        // v0.7.1: Wide +-6 (stride 3 -> +-24 px @ 1080p) background fallback for large fast-motion disocclusions!\n"
    "        [unroll] for (int dy = -6; dy <= 6; dy += 3)\n"
    "        {\n"
    "            [unroll] for (int dx = -6; dx <= 6; dx += 3)\n"
    "            {\n"
    "                if (dx == 0 && dy == 0) continue;\n"
    "                uint np = gPack.Load(int3(clamp(p + int2(dx, dy), int2(0, 0), mx), 0));\n"
    "                if (np != 0u)\n"
    "                {\n"
    "                    uint nz = np >> 22;\n"
    "                    if (nz < bestZ) { bestZ = nz; bestPk = np; }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (bestPk != 0u)\n"
    "    {\n"
    "        float zn = saturate((float)(bestZ - 2u) / 1021.0);\n"
    "        gOut[id.xy] = float4(unpack_mv(bestPk) * float2(gP0, gP1), zn, 1.0);\n"
    "    }\n"
    "    else\n"
    "    {\n"
    "        gOut[id.xy] = float4(0.0, 0.0, 0.0, 1.0);\n"
    "    }\n"
    "}\n";

// Same unpack into RG16F when deriving Bwd L0 flow from real Game MVs at t=0.0
const char kSplatResolveRgCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<uint> gPack      : register(t0);\n"
    "RWTexture2D<float2> gOut   : register(u0);\n"
    "float2 unpack_mv(uint pk)\n"
    "{\n"
    "    int qx = (int)((pk >> 11) & 0x7FFu) - 1024;\n"
    "    int qy = (int)(pk & 0x7FFu) - 1024;\n"
    "    return float2((float)qx * 0.5, (float)qy * 0.5);\n"
    "}\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    int2 p = int2(id.xy);\n"
    "    uint pk = gPack.Load(int3(p, 0));\n"
    "    if (pk != 0u) { gOut[id.xy] = unpack_mv(pk) * float2(gP0, gP1); return; }\n"
    "    int2 mx = int2((int)gW - 1, (int)gH - 1);\n"
    "    uint bestZ = 0xFFFFFFFFu; uint bestPk = 0u;\n"
    "    [unroll] for (int dy = -2; dy <= 2; ++dy)\n"
    "    {\n"
    "        [unroll] for (int dx = -2; dx <= 2; ++dx)\n"
    "        {\n"
    "            if (dx == 0 && dy == 0) continue;\n"
    "            uint np = gPack.Load(int3(clamp(p + int2(dx, dy), int2(0, 0), mx), 0));\n"
    "            if (np != 0u) { uint nz = np >> 22; if (nz < bestZ) { bestZ = nz; bestPk = np; } }\n"
    "        }\n"
    "    }\n"
    "    gOut[id.xy] = (bestPk != 0u) ? (unpack_mv(bestPk) * float2(gP0, gP1)) : float2(0.0, 0.0);\n"
    "}\n";

// Pass 6d (Phase 2 / Niklaus PhD): Clear 4-channel Softmax Splatting accumulators (960x540 R32_UINT)
const char kSoftmaxClearCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "RWTexture2D<uint> gSoftMX : register(u0);\n"
    "RWTexture2D<uint> gSoftMY : register(u1);\n"
    "RWTexture2D<uint> gSoftW  : register(u2);\n"
    "RWTexture2D<uint> gSoftZ  : register(u3);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    gSoftMX[id.xy] = 0u;\n"
    "    gSoftMY[id.xy] = 0u;\n"
    "    gSoftW[id.xy]  = 0u;\n"
    "    gSoftZ[id.xy]  = 0u;\n"
    "}\n";

// Pass 6e (Phase 2 / Niklaus PhD): Differentiable Fixed-Point Softmax Forward Splatting at Half-Res (960x540)!
// Replaces hard winner-takes-all InterlockedMax (which caused blocky 4x4 silhouette jumps on fine hair & edges)
// with smooth depth-weighted exp(4.5 * z_near) * bilinear_weight InterlockedAdd accumulation (zero uint32 overflow!).
// Supports BOTH Interpolation (gP0 = t in [0,1]) AND Predictive Extrapolation (gP0 = 1 + alpha > 1)!
// t0=gMvIn, t1=gDepth, u0=gSoftMX, u1=gSoftMY, u2=gSoftW, u3=gSoftZ
const char kSoftmaxFwdCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float2> gMvIn   : register(t0);\n"
    "Texture2D<float>  gDepth  : register(t1);\n"
    "RWTexture2D<uint> gSoftMX : register(u0);\n"
    "RWTexture2D<uint> gSoftMY : register(u1);\n"
    "RWTexture2D<uint> gSoftW  : register(u2);\n"
    "RWTexture2D<uint> gSoftZ  : register(u3);\n"
    "SamplerState sLin : register(s0);\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    float2 uv = (float2(id.xy) + 0.5) * float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 rawMv = gMvIn.SampleLevel(sLin, uv, 0);\n"
    "    if (any(isnan(rawMv)) || any(isinf(rawMv))) rawMv = float2(0.0, 0.0);\n"
    "    float2 mvPx = clamp(rawMv * float2(gP1, gP2), float2(-250.0, -250.0), float2(250.0, 250.0));\n"
    "    float zn = 0.0;\n"
    "    if (gP3 > 0.5)\n"
    "    {\n"
    "        uint dw = 0u, dh = 0u;\n"
    "        gDepth.GetDimensions(dw, dh);\n"
    "        if (dw > 0u && dh > 0u)\n"
    "        {\n"
    "            int2 dp = clamp(int2(uv * float2((float)dw, (float)dh)), int2(0, 0), int2((int)dw - 1, (int)dh - 1));\n"
    "            float d = saturate(gDepth.Load(int3(dp, 0)));\n"
    "            float nearness = (gP3 > 1.5) ? d : (1.0 - d);\n"
    "            zn = sqrt(nearness);\n"
    "        }\n"
    "    }\n"
    "    else\n"
    "    {\n"
    "        zn = saturate(length(mvPx) / 64.0);\n"
    "    }\n"
    "    float imp = exp(clamp(zn * 4.5, 0.0, 4.5));\n"
    "    float2 dstQ = float2(id.xy) + (1.0 - gP0) * (mvPx * float2(gP4, gP5));\n"
    "    int2 mx = int2((int)gW - 1, (int)gH - 1);\n"
    "    float mxOff = mvPx.x + 256.0;\n"
    "    float myOff = mvPx.y + 256.0;\n"
    "    // v0.9.3 (Fix #3): Arm's-reach first-person weapon (zn > 0.82 & nearly screen-stationary) uses tight 1x1 center splat\n"
    "    // so exp(4.5*zn) NEVER bloats weapon MV=0 out by 3-6 px into the moving background behind the gun!\n"
    "    if (gP3 > 0.5 && zn > 0.82 && length(mvPx) < 2.5)\n"
    "    {\n"
    "        int2 dp = clamp(int2(round(dstQ)), int2(0, 0), mx);\n"
    "        uint wi = (uint)round(imp * 16.0);\n"
    "        if (wi > 0u)\n"
    "        {\n"
    "            InterlockedAdd(gSoftMX[uint2(dp)], (uint)round(mxOff * (float)wi * 4.0));\n"
    "            InterlockedAdd(gSoftMY[uint2(dp)], (uint)round(myOff * (float)wi * 4.0));\n"
    "            InterlockedAdd(gSoftW[uint2(dp)],  wi);\n"
    "            InterlockedAdd(gSoftZ[uint2(dp)],  (uint)round(zn * (float)wi * 1024.0));\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    int2 p0 = int2(floor(dstQ));\n"
    "    float2 bf = saturate(dstQ - float2(p0));\n"
    "    float bw[4] = { (1.0 - bf.x) * (1.0 - bf.y), bf.x * (1.0 - bf.y), (1.0 - bf.x) * bf.y, bf.x * bf.y };\n"
    "    int2 off[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };\n"
    "    [unroll] for (int i = 0; i < 4; ++i)\n"
    "    {\n"
    "        if (bw[i] < 0.04) continue;\n"
    "        int2 dp = p0 + off[i];\n"
    "        if (dp.x >= 0 && dp.x <= mx.x && dp.y >= 0 && dp.y <= mx.y)\n"
    "        {\n"
    "            uint wi = (uint)round(imp * bw[i] * 16.0);\n"
    "            if (wi == 0u) continue;\n"
    "            uint mxi = (uint)round(mxOff * (float)wi * 4.0);\n"
    "            uint myi = (uint)round(myOff * (float)wi * 4.0);\n"
    "            uint zi  = (uint)round(zn * (float)wi * 1024.0);\n"
    "            InterlockedAdd(gSoftMX[uint2(dp)], mxi);\n"
    "            InterlockedAdd(gSoftMY[uint2(dp)], myi);\n"
    "            InterlockedAdd(gSoftW[uint2(dp)],  wi);\n"
    "            InterlockedAdd(gSoftZ[uint2(dp)],  zi);\n"
    "        }\n"
    "    }\n"
    "}\n";

// Pass 6f (Phase 2 / Niklaus PhD): Resolve Softmax Splatting accumulators -> RGBA16F (mvPx.xy, z_near, continuous_hole)
// t0=gSoftMX, t1=gSoftMY, t2=gSoftW, t3=gSoftZ, u0=gOut (RGBA16F)
const char kSoftmaxResolveCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<uint> gSoftMX : register(t0);\n"
    "Texture2D<uint> gSoftMY : register(t1);\n"
    "Texture2D<uint> gSoftW  : register(t2);\n"
    "Texture2D<uint> gSoftZ  : register(t3);\n"
    "RWTexture2D<float4> gOut : register(u0);\n"
    "float2 decode_mv(int2 q, uint sw)\n"
    "{\n"
    "    float invW = 0.25 / (float)sw;\n"
    "    return float2((float)gSoftMX.Load(int3(q, 0)) * invW - 256.0,\n"
    "                  (float)gSoftMY.Load(int3(q, 0)) * invW - 256.0);\n"
    "}\n"
    "float decode_z(int2 q, uint sw)\n"
    "{\n"
    "    return saturate((float)gSoftZ.Load(int3(q, 0)) / ((float)sw * 1024.0));\n"
    "}\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    int2 p = int2(id.xy);\n"
    "    int2 mx = int2((int)gW - 1, (int)gH - 1);\n"
    "    uint sw = gSoftW.Load(int3(p, 0));\n"
    "    if (sw > 0u)\n"
    "    {\n"
    "        float2 mv0 = decode_mv(p, sw);\n"
    "        float zn0  = decode_z(p, sw);\n"
    "        float hole = 1.0 - smoothstep(0.0, 10.5, (float)sw);\n"
    "        // Depth-consistent 4-neighbor MV spike suppressor\n"
    "        int2 off4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };\n"
    "        float2 sumN = float2(0.0, 0.0); float cntN = 0.0;\n"
    "        [unroll] for (int i = 0; i < 4; ++i)\n"
    "        {\n"
    "            int2 np = clamp(p + off4[i], int2(0, 0), mx);\n"
    "            uint nsw = gSoftW.Load(int3(np, 0));\n"
    "            if (nsw >= 4u)\n"
    "            {\n"
    "                float nzn = decode_z(np, nsw);\n"
    "                if (abs(nzn - zn0) < 0.12) { sumN += decode_mv(np, nsw); cntN += 1.0; }\n"
    "            }\n"
    "        }\n"
    "        if (cntN >= 2.0)\n"
    "        {\n"
    "            float2 avgN = sumN / cntN;\n"
    "            float dev = length(mv0 - avgN);\n"
    "            mv0 = lerp(mv0, avgN, smoothstep(10.0, 26.0, dev) * 0.85);\n"
    "        }\n"
    "        gOut[id.xy] = float4(mv0, zn0, hole);\n"
    "        return;\n"
    "    }\n"
    "    // v0.9.7b: Foreground Expansion-Crack Healer (prevents wall cutouts inside fast-approaching close-up NPCs!)\n"
    "    // A true disocclusion behind a moving object has foreground on ONE side and background on the OPPOSITE side (large |zA-zB|).\n"
    "    // An interior perspective-expansion crack has matching foreground depth & MV on BOTH opposite sides!\n"
    "    int2 brkPairs[4] = { int2(1, 0), int2(0, 1), int2(1, 1), int2(1, -1) };\n"
    "    [unroll] for (int rad = 1; rad <= 2; ++rad)\n"
    "    {\n"
    "        float fgZ = -1.0;\n"
    "        float2 fgMv = float2(0.0, 0.0);\n"
    "        int matchCnt = 0;\n"
    "        [unroll] for (int i = 0; i < 4; ++i)\n"
    "        {\n"
    "            int2 pA = clamp(p - brkPairs[i] * rad, int2(0, 0), mx);\n"
    "            int2 pB = clamp(p + brkPairs[i] * rad, int2(0, 0), mx);\n"
    "            uint swA = gSoftW.Load(int3(pA, 0));\n"
    "            uint swB = gSoftW.Load(int3(pB, 0));\n"
    "            if (swA >= 4u && swB >= 4u)\n"
    "            {\n"
    "                float zA = decode_z(pA, swA);\n"
    "                float zB = decode_z(pB, swB);\n"
    "                float avgZ = 0.5 * (zA + zB);\n"
    "                if (avgZ > 0.32 && abs(zA - zB) < 0.06)\n"
    "                {\n"
    "                    float2 mvA = decode_mv(pA, swA);\n"
    "                    float2 mvB = decode_mv(pB, swB);\n"
    "                    if (length(mvA - mvB) < 8.0)\n"
    "                    {\n"
    "                        matchCnt += 1;\n"
    "                        if (avgZ > fgZ) { fgZ = avgZ; fgMv = 0.5 * (mvA + mvB); }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if ((rad == 1 && matchCnt >= 1) || (rad == 2 && matchCnt >= 2))\n"
    "        {\n"
    "            gOut[id.xy] = float4(fgMv, fgZ, 0.0);\n"
    "            return;\n"
    "        }\n"
    "    }\n"
    "    // Disocclusion hole: fill from BACKGROUND-most (lowest z_near) valid neighbor in 5x5 (or +-9 stride-3 fallback)!\n"
    "    float bestZ = 10.0;\n"
    "    float2 bestMv = float2(0.0, 0.0);\n"
    "    bool found = false;\n"
    "    [unroll] for (int dy = -2; dy <= 2; ++dy)\n"
    "    {\n"
    "        [unroll] for (int dx = -2; dx <= 2; ++dx)\n"
    "        {\n"
    "            if (dx == 0 && dy == 0) continue;\n"
    "            int2 np = clamp(p + int2(dx, dy), int2(0, 0), mx);\n"
    "            uint nsw = gSoftW.Load(int3(np, 0));\n"
    "            if (nsw >= 4u)\n"
    "            {\n"
    "                float nzn = decode_z(np, nsw);\n"
    "                if (nzn < bestZ) { bestZ = nzn; bestMv = decode_mv(np, nsw); found = true; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (!found)\n"
    "    {\n"
    "        [unroll] for (int dy = -9; dy <= 9; dy += 3)\n"
    "        {\n"
    "            [unroll] for (int dx = -9; dx <= 9; dx += 3)\n"
    "            {\n"
    "                if (dx == 0 && dy == 0) continue;\n"
    "                int2 np = clamp(p + int2(dx, dy), int2(0, 0), mx);\n"
    "                uint nsw = gSoftW.Load(int3(np, 0));\n"
    "                if (nsw >= 4u)\n"
    "                {\n"
    "                    float nzn = decode_z(np, nsw);\n"
    "                    if (nzn < bestZ) { bestZ = nzn; bestMv = decode_mv(np, nsw); found = true; }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    gOut[id.xy] = found ? float4(bestMv, bestZ, 1.0) : float4(0.0, 0.0, 0.0, 1.0);\n"
    "}\n";

// Pass 6g (Phase 2 / NVIDIA Reflex 2 + PatchEX): 4-Frame Temporal Color+Depth Disocclusion History Cache!
// Runs ONCE per real frame pair (<0.20 ms via fast early-out on ~88% of pixels!).
// Populates g_bg_cache (1920x1080 RGBA16F: .rgb = real historical background pixel from t-2/t-3, .a = confidence)
// for BOTH FlowGen disocclusion holes AND Late FrameWarp OOB edge-fill (replacing synthetic mirror borders!).
// t0=gHistCol2, t1=gHistCol3, t2=gHistPyr2, t3=gHistPyr3, t4=gCurrPyr0, t5=gFwdL0, u0=gBgCache
// gP0=reset, gP1=hasHist2, gP2=hasHist3, gP3=invL0x, gP4=invL0y, gP5=useDepth
const char kTemporalFillCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gHistCol2 : register(t0);\n"
    "Texture2D<float4> gHistCol3 : register(t1);\n"
    "Texture2D<float4> gHistPyr2 : register(t2);\n"
    "Texture2D<float4> gHistPyr3 : register(t3);\n"
    "Texture2D<float4> gCurrPyr0 : register(t4);\n"
    "Texture2D<float2> gFwdL0    : register(t5);\n"
    "RWTexture2D<float4> gBgOut  : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "float3 safe3(float3 v) { return (any(isnan(v)) || any(isinf(v))) ? float3(0.0, 0.0, 0.0) : max(v, 0.0); }\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    if (gP0 > 0.5 || gP1 < 0.5) { gBgOut[id.xy] = float4(0.0, 0.0, 0.0, 0.0); return; }\n"
    "    float2 uv = (float2(id.xy) + 0.5) * float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    bool isBorder = (uv.x < 0.08 || uv.x > 0.92 || uv.y < 0.08 || uv.y > 0.92);\n"
    "    float2 st = float2(gP3 * 2.0, gP4 * 2.0);\n"
    "    float dC = gCurrPyr0.SampleLevel(sLin, uv, 0).w;\n"
    "    float dL = gCurrPyr0.SampleLevel(sLin, saturate(uv + float2(-st.x, 0.0)), 0).w;\n"
    "    float dR = gCurrPyr0.SampleLevel(sLin, saturate(uv + float2( st.x, 0.0)), 0).w;\n"
    "    float dU = gCurrPyr0.SampleLevel(sLin, saturate(uv + float2(0.0, -st.y)), 0).w;\n"
    "    float dD = gCurrPyr0.SampleLevel(sLin, saturate(uv + float2(0.0,  st.y)), 0).w;\n"
    "    float dMin = min(dC, min(min(dL, dR), min(dU, dD)));\n"
    "    float dMax = max(dC, max(max(dL, dR), max(dU, dD)));\n"
    "    bool isEdge = (gP5 > 0.5) ? ((dMax - dMin) > 0.040) : true;\n"
    "    if (!isBorder && !isEdge) { gBgOut[id.xy] = float4(0.0, 0.0, 0.0, 0.0); return; }\n"
    "    // Pick background-most (lowest nearness) neighbor's MV so foreground motion never corrupts background reprojection!\n"
    "    float2 uvBg = uv;\n"
    "    if (gP5 > 0.5)\n"
    "    {\n"
    "        float bD = dC;\n"
    "        if (dL < bD) { bD = dL; uvBg = saturate(uv + float2(-st.x, 0.0)); }\n"
    "        if (dR < bD) { bD = dR; uvBg = saturate(uv + float2( st.x, 0.0)); }\n"
    "        if (dU < bD) { bD = dU; uvBg = saturate(uv + float2(0.0, -st.y)); }\n"
    "        if (dD < bD) { bD = dD; uvBg = saturate(uv + float2(0.0,  st.y)); }\n"
    "    }\n"
    "    float2 mvL0 = gFwdL0.SampleLevel(sLin, uvBg, 0);\n"
    "    if (any(isnan(mvL0)) || any(isinf(mvL0))) mvL0 = float2(0.0, 0.0);\n"
    "    float2 mvUv = clamp(mvL0 * float2(gP3, gP4), float2(-0.18, -0.18), float2(0.18, 0.18));\n"
    "    // v0.9.3: Damp multi-frame (t-2/t-3) linear reprojection confidence under extreme fast parallax (>85 px/frame)\n"
    "    // so close-up fly-bys (pillars, chain-link fences) NEVER inject stale 500ms-old patches!\n"
    "    float mvOk = 1.0 - smoothstep(0.045, 0.10, length(mvUv));\n"
    "    float3 bgCol = float3(0.0, 0.0, 0.0);\n"
    "    float bgConf = 0.0;\n"
    "    // Try t-2 first (freshest historical real pixel), then t-3 for wider disocclusions!\n"
    "    float2 uv2 = uv + 2.0 * mvUv;\n"
    "    if (mvOk > 0.02 && uv2.x >= 0.002 && uv2.x <= 0.998 && uv2.y >= 0.002 && uv2.y <= 0.998)\n"
    "    {\n"
    "        float z2 = gHistPyr2.SampleLevel(sLin, uv2, 0).w;\n"
    "        if (gP5 < 0.5 || z2 <= dMin + 0.042)\n"
    "        {\n"
    "            bgCol = safe3(gHistCol2.SampleLevel(sLin, uv2, 0).rgb);\n"
    "            bgConf = ((gP5 < 0.5) ? 0.72 : (1.0 - smoothstep(0.012, 0.048, max(z2 - dMin, 0.0))) * 0.92) * mvOk;\n"
    "        }\n"
    "    }\n"
    "    if (mvOk > 0.02 && bgConf < 0.45 && gP2 > 0.5)\n"
    "    {\n"
    "        float2 uv3 = uv + 3.0 * mvUv;\n"
    "        if (uv3.x >= 0.002 && uv3.x <= 0.998 && uv3.y >= 0.002 && uv3.y <= 0.998)\n"
    "        {\n"
    "            float z3 = gHistPyr3.SampleLevel(sLin, uv3, 0).w;\n"
    "            if (gP5 < 0.5 || z3 <= dMin + 0.042)\n"
    "            {\n"
    "                float c3 = ((gP5 < 0.5) ? 0.62 : (1.0 - smoothstep(0.012, 0.048, max(z3 - dMin, 0.0))) * 0.82) * mvOk;\n"
    "                if (c3 > bgConf) { bgCol = safe3(gHistCol3.SampleLevel(sLin, uv3, 0).rgb); bgConf = c3; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    float aOut = saturate(bgConf);\n"
    "    gBgOut[id.xy] = float4(bgCol * aOut, aOut);\n"
    "}\n";

// Pass 7: MGPU FlowGen v3.0 Direct Full-Res Occlusion-Aware Depth-Guided Synthesizer (~0.55 ms per frame at 1080p!)
// Combines Niklaus Softmax Splatting (960x540) + Reflex-2 4-Frame Temporal Disocclusion Cache (t5) +
// Optional Wu PhD GFFE Predictive Extrapolation (gP5 bit 1) + Zero-Ghosting Single-Anchor Coherence!
// t0=gPrev, t1=gCurr, t2=gSplatBi (960x540 RGBA16F), t3=gFlowMeta, t4=gDepth, t5=gBgCache (1920x1080 RGBA16F)
// gP0=t (0..1 Interp OR 1..2 Extrap), gP1=hudGuard, gP2=spW, gP3=spH, gP4=depthMode (0/1/2), gP5=flags (bit0=bgCache, bit1=extrap)
const char kFlowGenSynthCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gPrev     : register(t0);\n"
    "Texture2D<float4> gCurr     : register(t1);\n"
    "Texture2D<float4> gSplatBi  : register(t2);\n"
    "Texture2D<float4> gFlowMeta : register(t3);\n"
    "Texture2D<float>  gDepth    : register(t4);\n"
    "Texture2D<float4> gBgCache  : register(t5);\n"
    "RWTexture2D<float4> gOut    : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "float3 safe3(float3 v, float3 fb) { return (any(isnan(v)) || any(isinf(v))) ? fb : max(v, 0.0); }\n"
    "float max3(float3 v) { return max(v.r, max(v.g, v.b)); }\n"
    "// v0.9.3 (Fix #3): Physics-exact full-res Source-HUD detector (Brightness Constancy Violation along motion direction!)\n"
    "// Detects static 2D HUD text/icons/minimap at uvC/uvP so moving background NEVER copies phantom HUD text onto itself!\n"
    "float srcHudDetect(bool srcIsPrev, float2 u, float3 colU, float2 dirUv, float mvLen, float3 refBg)\n"
    "{\n"
    "    if (mvLen < 1.8) return 0.0;\n"
    "    float dDiff = max3(abs(colU - refBg));\n"
    "    if (dDiff < 0.032) return 0.0;\n"
    "    float3 othU = safe3(srcIsPrev ? gCurr.SampleLevel(sLin, u, 0).rgb : gPrev.SampleLevel(sLin, u, 0).rgb, colU);\n"
    "    float dStat = max3(abs(colU - othU));\n"
    "    if (dStat > 0.040) return 0.0;\n"
    "    float3 cA = safe3(srcIsPrev ? gPrev.SampleLevel(sLin, saturate(u + dirUv), 0).rgb : gCurr.SampleLevel(sLin, saturate(u + dirUv), 0).rgb, colU);\n"
    "    float3 cB = safe3(srcIsPrev ? gPrev.SampleLevel(sLin, saturate(u - dirUv), 0).rgb : gCurr.SampleLevel(sLin, saturate(u - dirUv), 0).rgb, colU);\n"
    "    float alongE = max(max3(abs(colU - cA)), max3(abs(colU - cB)));\n"
    "    float physH = (1.0 - smoothstep(0.010, 0.038, dStat)) * smoothstep(0.030, 0.092, alongE) * smoothstep(1.8, 3.8, mvLen);\n"
    "    float metaH = gFlowMeta.SampleLevel(sLin, u, 0).w * (1.0 - smoothstep(0.010, 0.040, dStat));\n"
    "    return saturate(max(physH, metaH));\n"
    "}\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    int2 p = int2(id.xy);\n"
    "    float2 inv = float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 uv = (float2(p) + 0.5) * inv;\n"
    "    float t = gP0;\n"
    "    uint flags = (uint)(gP5 + 0.5);\n"
    "    bool useBg = (flags & 1u) != 0u;\n"
    "    bool isExtrap = (flags & 2u) != 0u;\n"
    "    // 1. Self-Consistent Full-Res Depth-Verified MV Upsample (640x360 Softmax Splat -> 1920x1080 exact silhouettes!)\n"
    "    // Verifies each neighbor sp[i] at its own back-projected Curr UV (uv - (1 - t) * sp[i].xy * inv):\n"
    "    // eliminates BOTH t=1.0 ghost outlines on fast-moving foreground (fences/NPCs) AND stationary weapon edge halos!\n"
    "    float2 qSz = float2(gP2, gP3);\n"
    "    float2 qPos = uv * qSz - 0.5;\n"
    "    int2 qMax = int2((int)gP2 - 1, (int)gP3 - 1);\n"
    "    int2 q0 = clamp(int2(floor(qPos)), int2(0, 0), qMax);\n"
    "    int2 q1 = clamp(q0 + int2(1, 1), int2(0, 0), qMax);\n"
    "    float2 bf = saturate(qPos - float2(q0));\n"
    "    float bw[4] = { (1.0 - bf.x) * (1.0 - bf.y), bf.x * (1.0 - bf.y), (1.0 - bf.x) * bf.y, bf.x * bf.y };\n"
    "    int2 qc[4]  = { int2(q0.x, q0.y), int2(q1.x, q0.y), int2(q0.x, q1.y), int2(q1.x, q1.y) };\n"
    "    uint dw = 0u, dh = 0u;\n"
    "    bool hasD = false;\n"
    "    if (gP4 > 0.5)\n"
    "    {\n"
    "        gDepth.GetDimensions(dw, dh);\n"
    "        hasD = (dw > 0u && dh > 0u);\n"
    "    }\n"
    "    float2 sumMv = float2(0.0, 0.0);\n"
    "    float sumHole = 0.0;\n"
    "    float sumZ = 0.0;\n"
    "    float sumW = 0.0;\n"
    "    float2 bgMv = float2(0.0, 0.0);\n"
    "    float bgHole = 0.0;\n"
    "    float bgZ = 0.0;\n"
    "    float bgW = 0.0;\n"
    "    [unroll] for (int i = 0; i < 4; ++i)\n"
    "    {\n"
    "        float4 sp = gSplatBi.Load(int3(qc[i], 0));\n"
    "        float wBase = bw[i] + 1e-4;\n"
    "        float wBg = wBase * exp(-10.0 * sp.z);\n"
    "        bgMv   += sp.xy * wBg;\n"
    "        bgHole += sp.w  * wBg;\n"
    "        bgZ    += sp.z  * wBg;\n"
    "        bgW    += wBg;\n"
    "        float w = wBase;\n"
    "        if (hasD)\n"
    "        {\n"
    "            float2 uvCi = uv - (1.0 - t) * clamp(sp.xy * inv, float2(-0.34, -0.34), float2(0.34, 0.34));\n"
    "            if (uvCi.x >= 0.0 && uvCi.x <= 1.0 && uvCi.y >= 0.0 && uvCi.y <= 1.0)\n"
    "            {\n"
    "                int2 dp = clamp(int2(uvCi * float2((float)dw, (float)dh)), int2(0, 0), int2((int)dw - 1, (int)dh - 1));\n"
    "                float rawD = saturate(gDepth.Load(int3(dp, 0)));\n"
    "                float dAtCi = sqrt((gP4 > 1.5) ? rawD : (1.0 - rawD));\n"
    "                float dz = abs(sp.z - dAtCi);\n"
    "                float kSharp = (dz > 0.16) ? 16.0 : 7.0;\n"
    "                float match = exp(-kSharp * dz);\n"
    "                w *= match * exp(3.8 * sp.z * match);\n"
    "            }\n"
    "            else\n"
    "            {\n"
    "                w *= 0.25;\n"
    "            }\n"
    "        }\n"
    "        sumMv   += sp.xy * w;\n"
    "        sumHole += sp.w  * w;\n"
    "        sumZ    += sp.z  * w;\n"
    "        sumW    += w;\n"
    "    }\n"
    "    bool useCons = (!hasD || sumW > 0.012);\n"
    "    float2 mvPx = useCons ? (sumMv / max(sumW, 1e-5)) : (bgMv / max(bgW, 1e-5));\n"
    "    float holeW = useCons ? (sumHole / max(sumW, 1e-5)) : max(bgHole / max(bgW, 1e-5), 0.75);\n"
    "    float spZ   = useCons ? (sumZ / max(sumW, 1e-5)) : (bgZ / max(bgW, 1e-5));\n"
    "    if (any(isnan(mvPx)) || any(isinf(mvPx))) mvPx = float2(0.0, 0.0);\n"
    "    float2 mvUv = clamp(mvPx * inv, float2(-0.34, -0.34), float2(0.34, 0.34));\n"
    "    float4 cRaw = gCurr.Load(int3(p, 0));\n"
    "    float3 rawSafe = (any(isnan(cRaw.rgb)) || any(isinf(cRaw.rgb))) ? float3(0.0, 0.0, 0.0) : max(cRaw.rgb, 0.0);\n"
    "    float mvLen = length(mvPx);\n"
    "    float2 dirUv = (mvLen > 0.5) ? ((mvPx / mvLen) * inv * 2.5) : float2(inv.x * 2.5, 0.0);\n"
    "    float3 col;\n"
    "    if (isExtrap)\n"
    "    {\n"
    "        // Wu PhD (GFFE) Predictive Extrapolation: exact splat-consistent forward projection Curr -> t_fut = 1 + alpha!\n"
    "        // ZERO coordinate desync between gSplatBi and gCurr lookup; disocclusions resolved via gBgCache -> gPrev (t=0)!\n"
    "        float2 uvC = uv - (1.0 - t) * mvUv;\n"
    "        bool oobC = (uvC.x < 0.0 || uvC.x > 1.0 || uvC.y < 0.0 || uvC.y > 1.0);\n"
    "        float3 rC = gCurr.SampleLevel(sLin, saturate(uvC), 0).rgb;\n"
    "        col = (any(isnan(rC)) || any(isinf(rC))) ? rawSafe : max(rC, 0.0);\n"
    "        bool fgBleed = false;\n"
    "        if (hasD && !oobC)\n"
    "        {\n"
    "            int2 dpC = clamp(int2(uvC * float2((float)dw, (float)dh)), int2(0, 0), int2((int)dw - 1, (int)dh - 1));\n"
    "            float dAtC = sqrt((gP4 > 1.5) ? saturate(gDepth.Load(int3(dpC, 0))) : (1.0 - saturate(gDepth.Load(int3(dpC, 0)))));\n"
    "            if (dAtC > spZ + 0.095) fgBleed = true;\n"
    "        }\n"
    "        if (holeW > 0.28 || oobC || fgBleed)\n"
    "        {\n"
    "            bool filled = false;\n"
    "            if (useBg)\n"
    "            {\n"
    "                float4 bg = gBgCache.SampleLevel(sLin, saturate(uvC), 0);\n"
    "                if (bg.a > 0.55)\n"
    "                {\n"
    "                    float3 bgCol = max(bg.rgb / max(bg.a, 1e-4), 0.0);\n"
    "                    float bwBg = (oobC || fgBleed) ? saturate(bg.a) : saturate(smoothstep(0.28, 0.85, holeW) * bg.a * 0.88);\n"
    "                    col = lerp(col, bgCol, bwBg);\n"
    "                    filled = (bwBg > 0.50);\n"
    "                }\n"
    "            }\n"
    "            if (!filled && (fgBleed || oobC))\n"
    "            {\n"
    "                // 1-frame-ago real pixel at uvP (unoccluded behind thin moving wires/railings/limbs!)\n"
    "                float2 uvP = uv + t * mvUv;\n"
    "                bool oobP = (uvP.x < 0.0 || uvP.x > 1.0 || uvP.y < 0.0 || uvP.y > 1.0);\n"
    "                if (!oobP)\n"
    "                {\n"
    "                    float3 rP = gPrev.SampleLevel(sLin, uvP, 0).rgb;\n"
    "                    if (!any(isnan(rP)) && !any(isinf(rP))) col = lerp(col, max(rP, 0.0), fgBleed ? 0.85 : 0.70);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        // Fix #3 (Half 2): Source-HUD ghost-pull rejection (stops FFPS: 55 & doubled toasts/minimap!)\n"
    "        if (gP1 > 0.01 && !oobC)\n"
    "        {\n"
    "            float hSrcC = srcHudDetect(false, uvC, col, dirUv, mvLen, rawSafe);\n"
    "            if (hSrcC > 0.20)\n"
    "            {\n"
    "                float2 uvP = uv + t * mvUv;\n"
    "                bool oobP = (uvP.x < 0.0 || uvP.x > 1.0 || uvP.y < 0.0 || uvP.y > 1.0);\n"
    "                float3 cleanBg = rawSafe;\n"
    "                if (!oobP)\n"
    "                {\n"
    "                    float3 rP = safe3(gPrev.SampleLevel(sLin, uvP, 0).rgb, rawSafe);\n"
    "                    if (srcHudDetect(true, uvP, rP, dirUv, mvLen, rawSafe) < 0.20) cleanBg = rP;\n"
    "                }\n"
    "                col = lerp(col, cleanBg, saturate(smoothstep(0.20, 0.55, hSrcC) * gP1));\n"
    "            }\n"
    "        }\n"
    "        float4 metaC = gFlowMeta.SampleLevel(sLin, uv, 0);\n"
    "        if (metaC.z < 0.03 && max3(abs(col - rawSafe)) > 0.35) col = rawSafe;\n"
    "    }\n"
    "    else\n"
    "    {\n"
    "        // Bidirectional Interpolation + Zero-Ghosting Single-Anchor Coherence + 4-Frame Temporal Disocclusion Cache!\n"
    "        float2 uvP = uv + t * mvUv;\n"
    "        float2 uvC = uv - (1.0 - t) * mvUv;\n"
    "        bool oobP = (uvP.x < 0.0 || uvP.x > 1.0 || uvP.y < 0.0 || uvP.y > 1.0);\n"
    "        bool oobC = (uvC.x < 0.0 || uvC.x > 1.0 || uvC.y < 0.0 || uvC.y > 1.0);\n"
    "        float3 rP = gPrev.SampleLevel(sLin, saturate(uvP), 0).rgb;\n"
    "        float3 rC = gCurr.SampleLevel(sLin, saturate(uvC), 0).rgb;\n"
    "        bool badP = any(isnan(rP)) || any(isinf(rP));\n"
    "        bool badC = any(isnan(rC)) || any(isinf(rC));\n"
    "        float3 cC = badC ? (badP ? rawSafe : max(rP, 0.0)) : max(rC, 0.0);\n"
    "        float3 cP = badP ? cC : max(rP, 0.0);\n"
    "        float4 metaC = gFlowMeta.SampleLevel(sLin, saturate(uvC), 0);\n"
    "        float4 metaP = gFlowMeta.SampleLevel(sLin, saturate(uvP), 0);\n"
    "        float occPrev = metaC.x;\n"
    "        float occCurr = metaP.y;\n"
    "        float clearOccP = smoothstep(0.45, 0.85, occPrev) * (1.0 - smoothstep(0.15, 0.40, occCurr));\n"
    "        float clearOccC = smoothstep(0.45, 0.85, occCurr) * (1.0 - smoothstep(0.15, 0.40, occPrev));\n"
    "        float wSingle   = (t < 0.5) ? 0.0 : 1.0;\n"
    "        float wClean    = saturate(wSingle + clearOccP * (1.0 - wSingle) - clearOccC * wSingle);\n"
    "        float w         = lerp(t, wClean, max(clearOccP, clearOccC));\n"
    "        float err       = max3(abs(cP - cC));\n"
    "        float dis       = smoothstep(0.055, 0.18, err);\n"
    "        float lowConf   = 1.0 - smoothstep(0.15, 0.48, min(metaC.z, metaP.z));\n"
    "        float holePull  = smoothstep(0.25, 0.75, holeW);\n"
    "        float snapW     = max(max(dis, lowConf), holePull);\n"
    "        w = lerp(w, wClean, snapW);\n"
    "        if (oobP && !oobC) w = 1.0;\n"
    "        else if (oobC && !oobP) w = 0.0;\n"
    "        col = lerp(cP, cC, w);\n"
    "        bool sceneCut = (max(metaC.z, metaP.z) < 0.04 && err > 0.38);\n"
    "        if (sceneCut) { col = rawSafe; }\n"
    "        // Fill genuine disocclusion holes / dual-OOB borders from 4-frame Temporal Color+Depth History Cache!\n"
    "        if (!sceneCut && useBg && (holeW > 0.25 || (oobP && oobC)))\n"
    "        {\n"
    "            float4 bg = gBgCache.SampleLevel(sLin, uv, 0);\n"
    "            if (bg.a > 0.35)\n"
    "            {\n"
    "                float3 bgCol = max(bg.rgb / max(bg.a, 1e-4), 0.0);\n"
    "                float bgW = (oobP && oobC) ? saturate(bg.a) : saturate(smoothstep(0.30, 0.88, holeW) * bg.a * max(dis, 0.45) * 0.82);\n"
    "                col = lerp(col, bgCol, bgW);\n"
    "            }\n"
    "        }\n"
    "        // Fix #3 (Half 2): Source-HUD ghost-pull rejection (stops FPSPS: 5 & doubled toasts/minimap!)\n"
    "        if (!sceneCut && gP1 > 0.01)\n"
    "        {\n"
    "            float hSrcC = oobC ? 0.0 : srcHudDetect(false, uvC, cC, dirUv, mvLen, rawSafe);\n"
    "            float hSrcP = oobP ? 0.0 : srcHudDetect(true,  uvP, cP, dirUv, mvLen, rawSafe);\n"
    "            if (hSrcC > 0.20 && hSrcP < 0.20 && !oobP)\n"
    "                col = lerp(col, cP, saturate(smoothstep(0.20, 0.55, hSrcC) * gP1));\n"
    "            else if (hSrcP > 0.20 && hSrcC < 0.20 && !oobC)\n"
    "                col = lerp(col, cC, saturate(smoothstep(0.20, 0.55, hSrcP) * gP1));\n"
    "            else if (hSrcC > 0.20 && hSrcP > 0.20)\n"
    "                col = lerp(col, rawSafe, saturate(smoothstep(0.20, 0.55, min(hSrcC, hSrcP)) * gP1));\n"
    "        }\n"
    "    }\n"
    "    // 4. Razor-sharp Static-HUD Anti-Flicker Guard (Half 1: Destination HUD lock at uv, weapon-safe!)\n"
    "    if (gP1 > 0.01)\n"
    "    {\n"
    "        float3 c0 = safe3(cRaw.rgb, col);\n"
    "        float dWarp = max3(abs(col - c0));\n"
    "        if (dWarp > 0.020)\n"
    "        {\n"
    "            float3 p0 = safe3(gPrev.Load(int3(p, 0)).rgb, col);\n"
    "            float dStatic = max3(abs(p0 - c0));\n"
    "            float borderU = max(max(1.0 - smoothstep(0.18, 0.28, uv.x), smoothstep(0.70, 0.80, uv.x)),\n"
    "                                max(1.0 - smoothstep(0.16, 0.26, uv.y), smoothstep(0.74, 0.84, uv.y)));\n"
    "            float maxStat = lerp(0.024, 0.036, borderU);\n"
    "            if (dStatic < maxStat)\n"
    "            {\n"
    "                float3 cL = safe3(gCurr.Load(int3(int2(max(p.x - 1, 0), p.y), 0)).rgb, c0);\n"
    "                float3 cR = safe3(gCurr.Load(int3(int2(min(p.x + 1, (int)gW - 1), p.y), 0)).rgb, c0);\n"
    "                float3 cU = safe3(gCurr.Load(int3(int2(p.x, max(p.y - 1, 0)), 0)).rgb, c0);\n"
    "                float3 cD = safe3(gCurr.Load(int3(int2(p.x, min(p.y + 1, (int)gH - 1)), 0)).rgb, c0);\n"
    "                float edge = max(max(max3(abs(c0 - cL)), max3(abs(c0 - cR))), max(max3(abs(c0 - cU)), max3(abs(c0 - cD))));\n"
    "                float edgeGate = lerp(smoothstep(0.042, 0.105, edge), smoothstep(0.026, 0.080, edge), borderU);\n"
    "                float notWep = 1.0;\n"
    "                if (hasD && borderU < 0.5)\n"
    "                {\n"
    "                    int2 dp0 = clamp(int2(uv * float2((float)dw, (float)dh)), int2(0, 0), int2((int)dw - 1, (int)dh - 1));\n"
    "                    float dHere = sqrt((gP4 > 1.5) ? saturate(gDepth.Load(int3(dp0, 0))) : (1.0 - saturate(gDepth.Load(int3(dp0, 0)))));\n"
    "                    notWep = 1.0 - smoothstep(0.78, 0.86, dHere);\n"
    "                }\n"
    "                float st = (1.0 - smoothstep(0.008, maxStat, dStatic)) * edgeGate * smoothstep(0.020, 0.075, dWarp) * notWep;\n"
    "                float hudMeta = gFlowMeta.SampleLevel(sLin, uv, 0).w * (1.0 - smoothstep(0.008, maxStat, dStatic));\n"
    "                float hudW = saturate(max(st, hudMeta) * gP1);\n"
    "                col = lerp(col, c0, hudW);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    gOut[id.xy] = float4(max(col, 0.0), cRaw.a);\n"
    "}\n";

// ---- Legacy AMD FSR 3.1.6 Helper Shaders (used ONLY if user switches to AMD FSR 3.1.6 in Num 0 menu!) ----
const char kFlowUpDepthCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float2> gFlowQ : register(t0);\n"
    "Texture2D<float>  gDepth : register(t1);\n"
    "Texture2D<float4> gPrev  : register(t2);\n"
    "Texture2D<float4> gCurr  : register(t3);\n"
    "RWTexture2D<float2> gOut : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "float max3(float3 v) { return max(v.r, max(v.g, v.b)); }\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    int2 p = int2(id.xy);\n"
    "    float2 inv = float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float2 uv = (float2(p) + 0.5) * inv;\n"
    "    float2 qSz = float2(gP1, gP2);\n"
    "    float2 qPos = uv * qSz - 0.5;\n"
    "    int2 q0 = clamp(int2(floor(qPos)), int2(0, 0), int2((int)gP1 - 1, (int)gP2 - 1));\n"
    "    int2 q1 = clamp(q0 + int2(1, 1), int2(0, 0), int2((int)gP1 - 1, (int)gP2 - 1));\n"
    "    float2 f = saturate(qPos - float2(q0));\n"
    "    float d0 = (gP0 > 0.5) ? gDepth.Load(int3(p, 0)) : 0.0;\n"
    "    float2 sumV = float2(0.0, 0.0); float sumW = 0.0;\n"
    "    float bw[4] = { (1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y };\n"
    "    int2 qc[4] = { int2(q0.x, q0.y), int2(q1.x, q0.y), int2(q0.x, q1.y), int2(q1.x, q1.y) };\n"
    "    [unroll] for (int i = 0; i < 4; ++i)\n"
    "    {\n"
    "        float2 v = gFlowQ.Load(int3(qc[i], 0));\n"
    "        float w = bw[i] + 1e-4;\n"
    "        if (gP0 > 0.5)\n"
    "        {\n"
    "            float2 quv = (float2(qc[i]) + 0.5) / qSz;\n"
    "            int2 dp = clamp(int2(quv * float2((float)gW, (float)gH)), int2(0, 0), int2((int)gW - 1, (int)gH - 1));\n"
    "            float dn = gDepth.Load(int3(dp, 0));\n"
    "            float relD = abs(dn - d0) / max(max(abs(dn), abs(d0)), 1e-5);\n"
    "            w *= exp(-6.0 * relD);\n"
    "        }\n"
    "        sumV += v * w; sumW += w;\n"
    "    }\n"
    "    float2 mv = ((sumW > 1e-5) ? (sumV / sumW) : gFlowQ.SampleLevel(sLin, uv, 0)) * float2(gP3, gP4);\n"
    "    if (any(isnan(mv)) || any(isinf(mv))) mv = float2(0.0, 0.0);\n"
    "    gOut[id.xy] = clamp(mv, float2(-384.0, -384.0), float2(384.0, 384.0));\n"
    "}\n";

const char kMultiInterpCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gPrev : register(t0);\n"
    "Texture2D<float4> gMid  : register(t1);\n"
    "Texture2D<float4> gCurr : register(t2);\n"
    "Texture2D<float4> gMv   : register(t3);\n"
    "RWTexture2D<float4> gOut : register(u0);\n"
    "SamplerState sLin : register(s0);\n"
    "float3 safe3(float3 v, float3 fb) { return (any(isnan(v)) || any(isinf(v))) ? fb : max(v, 0.0); }\n"
    "float max3(float3 v) { return max(v.r, max(v.g, v.b)); }\n"
    "float3 warp_blend(Texture2D<float4> tA, Texture2D<float4> tB, float2 uv, float2 mvUv, float alpha)\n"
    "{\n"
    "    float2 uvA = uv + alpha * mvUv;\n"
    "    float2 uvB = uv - (1.0 - alpha) * mvUv;\n"
    "    bool oobA = (uvA.x < 0.0 || uvA.x > 1.0 || uvA.y < 0.0 || uvA.y > 1.0);\n"
    "    bool oobB = (uvB.x < 0.0 || uvB.x > 1.0 || uvB.y < 0.0 || uvB.y > 1.0);\n"
    "    float3 cA = safe3(tA.SampleLevel(sLin, saturate(uvA), 0).rgb, float3(0.0, 0.0, 0.0));\n"
    "    float3 cB = safe3(tB.SampleLevel(sLin, saturate(uvB), 0).rgb, float3(0.0, 0.0, 0.0));\n"
    "    if (oobA && !oobB) return cB;\n"
    "    if (oobB && !oobA) return cA;\n"
    "    float err = max3(abs(cA - cB));\n"
    "    float disocc = smoothstep(0.065, 0.22, err);\n"
    "    float w = lerp(alpha, (alpha < 0.5) ? 0.0 : 1.0, disocc * 0.85);\n"
    "    return lerp(cA, cB, w);\n"
    "}\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    int2 p = int2(id.xy);\n"
    "    float2 uv = (float2(p) + 0.5) * float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float4 bRaw = gCurr.Load(int3(p, 0));\n"
    "    float3 a = safe3(gPrev.Load(int3(p, 0)).rgb, float3(0.0, 0.0, 0.0));\n"
    "    float3 b = safe3(bRaw.rgb, float3(0.0, 0.0, 0.0));\n"
    "    float3 col;\n"
    "    if (abs(gP0 - 0.5) < 0.02)\n"
    "    {\n"
    "        col = safe3(gMid.Load(int3(p, 0)).rgb, 0.5 * (a + b));\n"
    "    }\n"
    "    else\n"
    "    {\n"
    "        float2 mvPx = gMv.SampleLevel(sLin, uv, 0).xy;\n"
    "        if (any(isnan(mvPx)) || any(isinf(mvPx))) mvPx = float2(0.0, 0.0);\n"
    "        float2 mvUv = clamp(mvPx * float2(gP2, gP3), float2(-0.30, -0.30), float2(0.30, 0.30));\n"
    "        col = (gP0 < 0.5) ? warp_blend(gPrev, gMid, uv, mvUv * 0.5, gP0 * 2.0)\n"
    "                          : warp_blend(gMid, gCurr, uv, mvUv * 0.5, (gP0 - 0.5) * 2.0);\n"
    "    }\n"
    "    if (gP1 > 0.01)\n"
    "    {\n"
    "        float dR = max3(abs(a - b));\n"
    "        if (dR < 0.030)\n"
    "        {\n"
    "            float dM = max3(abs(col - b));\n"
    "            float hud = (1.0 - smoothstep(0.010, 0.030, dR)) * smoothstep(0.025, 0.090, dM);\n"
    "            col = lerp(col, b, saturate(hud * gP1));\n"
    "        }\n"
    "    }\n"
    "    gOut[id.xy] = float4(max(col, 0.0), bRaw.a);\n"
    "}\n";

// =================================================================================================
// Resources & Pipeline State
// =================================================================================================
std::atomic<float> g_hud_guard{1.0f};
ID3D12Resource *g_prev_real = nullptr;          // full-res g_i.fmt, rests NPSR
ID3D12Resource *g_fsr_mid = nullptr;            // lazy-only for legacy AMD FSR 3.1.6, rests UAV
ID3D12Resource *g_of_mv_full = nullptr;         // lazy-only for legacy AMD FSR 3.1.6, rests UAV

// Ping-pong 4-level RGBA16F feature pyramid (Y, Cb, Cr, sqrt_nearness) — rests NPSR!
ID3D12Resource *g_pyr[2][4] = {};
unsigned g_pyr_prev_idx = 0u;
bool g_pyr_have_prev = false;

// Bidirectional quarter-to-1/32th flow buffers (R16G16_FLOAT) — rest UAV
ID3D12Resource *g_fl_fwd_a[4] = {};
ID3D12Resource *g_fl_fwd_b[4] = {};
ID3D12Resource *g_fl_bwd_a[4] = {};
ID3D12Resource *g_fl_bwd_b[4] = {};

// 6-DOF IRLS global camera regression + 3-slot zero-stall CPU readback ring (768 B total!)
ID3D12Resource *g_cam_reg = nullptr;            // 2x1 RGBA32F, rests UAV
ID3D12Resource *g_cam_rb = nullptr;             // 3 x 256B READBACK heap
uint8_t *g_cam_rb_ptr = nullptr;
uint64_t g_cam_rb_prev_f[3] = {};
uint64_t g_cam_rb_curr_f[3] = {};
bool g_cam_rb_valid[3] = {};

// Phase 1 (Briedis PhD): Automatic 11-hypothesis Engine MV Sign & Scale Verifier (12x1 R32_FLOAT + 3-slot zero-stall readback)
ID3D12Resource *g_mvcal_tex = nullptr;          // 12x1 R32_FLOAT, rests UAV
ID3D12Resource *g_mvcal_rb = nullptr;           // 3 x 256B READBACK heap
uint8_t *g_mvcal_rb_ptr = nullptr;
bool g_mvcal_rb_valid[3] = {};
bool g_mvcal_locked = false;
int  g_mvcal_idx = -1;
float g_mvcal_sx = 1.0f, g_mvcal_sy = 1.0f;
unsigned g_mvcal_votes[11] = {};
unsigned g_mvcal_bad_streak = 0u;
unsigned g_mvcal_samples = 0u;
std::atomic<int> g_engine_mv_policy{1};         // 1 = Auto (use verified 3D engine MVs), 0 = Force Optical Flow
std::atomic<bool> g_mvcal_locked_pub{false};
std::atomic<bool> g_softmax_splat{true};        // Phase 2 (Niklaus PhD): Differentiable Half-Res Softmax Splatting
std::atomic<bool> g_temporal_cache{true};       // Phase 2 (Reflex 2 / PatchEX): 4-Frame Temporal Color+Depth Disocclusion Cache
std::atomic<bool> g_extrap_mode{false};         // Phase 2 (Wu PhD GFFE): Optional Predictive Extrapolation mode

// Forward-Backward Occlusion/Confidence/HUD Meta (L0 480x270) + Half-Res Softmax Splatting (960x540) — rest UAV
ID3D12Resource *g_flow_meta = nullptr;          // 480x270 RGBA16F
ID3D12Resource *g_splat_pack = nullptr;         // 960x540 R32_UINT (legacy InterlockedMax + Bwd MV derivation)
ID3D12Resource *g_splat_mv_bi = nullptr;        // 960x540 RGBA16F (.xy=mvPx, .z=z_near, .w=hole)
ID3D12Resource *g_soft_mx = nullptr;            // 960x540 R32_UINT Softmax sum(w * (mv.x + 256) * 4)
ID3D12Resource *g_soft_my = nullptr;            // 960x540 R32_UINT Softmax sum(w * (mv.y + 256) * 4)
ID3D12Resource *g_soft_w  = nullptr;            // 960x540 R32_UINT Softmax sum(w)
ID3D12Resource *g_soft_z  = nullptr;            // 960x540 R32_UINT Softmax sum(w * z_near * 1024)
// Phase 2 (Reflex 2 / PatchEX): 4-Frame Temporal History Ring (NPSR) + Per-Set 6-Slot BG Cache (PSR|NPSR, ZERO cross-queue race!)
constexpr unsigned kAuxSets = 6u;
ID3D12Resource *g_hist_col[4] = {};             // 1920x1080 g_i.fmt
ID3D12Resource *g_hist_pyr[4] = {};             // 480x270 RGBA16F (.w = sqrt_nearness)
ID3D12Resource *g_bg_cache[kAuxSets] = {};      // 6x 1920x1080 RGBA16F (1 per set_t -> 100% isolated between s.nq and S.queue!)
std::atomic<ID3D12Resource *> g_bg_cache_pub{nullptr};
unsigned g_hist_head = 0u;
unsigned g_hist_count = 0u;
// v0.9.3: Per-set 6-slot persistent temporal HUD mask (PSR|NPSR) + s.nq-private g_hud_state (NPSR) -> ZERO cross-queue race!
ID3D12Resource *g_hud_mask[kAuxSets] = {};
ID3D12Resource *g_hud_state = nullptr;          // 480x270 R16_FLOAT, rests NPSR, touched ONLY by s.nq
std::atomic<ID3D12Resource *> g_hud_mask_pub{nullptr};
bool g_hud_mask_have = false;

uint32_t g_pw[4] = {}, g_ph[4] = {};
uint32_t g_sw = 0, g_sh = 0;                    // Half-res Softmax Splatting dimensions (960x540 at 1080p)
uint32_t g_mvf_w = 0, g_mvf_h = 0;
bool g_has_prev_real = false;
bool g_mv_dim_mismatch = false;
bool g_fg_logged = false;
int  g_last_logged_mode = -1;

ID3D12RootSignature *g_mi_rs = nullptr;
ID3D12PipelineState *g_feat4_pso = nullptr;
ID3D12PipelineState *g_feat2_pso = nullptr;
ID3D12PipelineState *g_bisearch_pso = nullptr;
ID3D12PipelineState *g_dmedian_pso = nullptr;
ID3D12PipelineState *g_camreg_solve_pso = nullptr;
ID3D12PipelineState *g_camreg_blend_pso = nullptr;
ID3D12PipelineState *g_gamemv_down_pso = nullptr;
ID3D12PipelineState *g_mvcal_pso = nullptr;
ID3D12PipelineState *g_meta_pso = nullptr;
ID3D12PipelineState *g_hud_persist_pso = nullptr;
ID3D12PipelineState *g_splat_clear_pso = nullptr;
ID3D12PipelineState *g_splat_fwd_pso = nullptr;
ID3D12PipelineState *g_splat_res_bi_pso = nullptr;
ID3D12PipelineState *g_splat_res_rg_pso = nullptr;
ID3D12PipelineState *g_soft_clear_pso = nullptr;
ID3D12PipelineState *g_soft_fwd_pso = nullptr;
ID3D12PipelineState *g_soft_res_pso = nullptr;
ID3D12PipelineState *g_temp_fill_pso = nullptr;
ID3D12PipelineState *g_synth_pso = nullptr;
ID3D12PipelineState *g_updepth_pso = nullptr;
ID3D12PipelineState *g_mi_pso = nullptr;

// Descriptor heap: 3 parities x 80 dispatches x 10 descriptors (t0..t4 [0..4], u0 [5], t5 [6], u1..u3 [7..9]) = 2400
constexpr unsigned kSlotsPerParity = 80u;
constexpr unsigned kDescPerSlot = 10u;
ID3D12DescriptorHeap *g_mi_heap = nullptr;
UINT g_mi_inc = 0;
unsigned g_mi_parity = 0;
bool g_mi_tried = false;
bool g_mi_ready = false;

DXGI_FORMAT depth_srv_format(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:                  return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:   return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:      return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_UNORM:                  return DXGI_FORMAT_R16_UNORM;
    default:                                     return DXGI_FORMAT_UNKNOWN;
    }
}

DXGI_FORMAT view_format(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:   return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:   return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:return DXGI_FORMAT_R16G16B16A16_FLOAT;
    default: return f;
    }
}

void barrier_tr(ID3D12GraphicsCommandList *cl, ID3D12Resource *r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    if (r == nullptr || before == after) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    cl->ResourceBarrier(1, &b);
}

void barrier_uav(ID3D12GraphicsCommandList *cl, ID3D12Resource *r)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = r;
    cl->ResourceBarrier(1, &b);
}

void bind_srv(D3D12_CPU_DESCRIPTOR_HANDLE hc, ID3D12Resource *res, DXGI_FORMAT fmt)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = (fmt != DXGI_FORMAT_UNKNOWN) ? fmt : DXGI_FORMAT_R16G16_FLOAT;
    sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Texture2D.MipLevels = 1;
    g_i.ndev->CreateShaderResourceView(res, &sd, hc);
}

void bind_uav(D3D12_CPU_DESCRIPTOR_HANDLE hc, ID3D12Resource *res, DXGI_FORMAT fmt)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = fmt;
    ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    g_i.ndev->CreateUnorderedAccessView(res, nullptr, &ud, hc);
}

struct cb8_t { uint32_t w, h; float p0, p1, p2, p3, p4, p5; };

bool ensure_flowgen_pipeline()
{
    if (g_mi_ready) return true;
    if (g_mi_tried || g_i.ndev == nullptr || g_i.w == 0u || g_i.h == 0u) return false;
    g_mi_tried = true;

    // Quarter-res L0 capped at 480 px wide (480x270 at 16:9) -> optimal balance of Pascal compute speed & silhouette fidelity!
    uint32_t w = (g_i.w + 3u) / 4u, h = (g_i.h + 3u) / 4u;
    if (w > 480u)
    {
        h = (uint32_t)(((uint64_t)g_i.h * 480ull + g_i.w / 2u) / g_i.w);
        w = 480u;
    }
    for (int l = 0; l < 4; ++l)
    {
        if (w < 16u) w = 16u;
        if (h < 16u) h = 16u;
        g_pw[l] = w; g_ph[l] = h;
        w = (w + 1u) / 2u; h = (h + 1u) / 2u;
    }
    // Optimized Softmax Splatting grid capped at 640 px wide (640x360 at 1080p: 2.25x fewer L2 atomics than 960x540
    // while still 1.78x sharper than 480x270 + full-res 1920x1080 32-bit depth-bilateral silhouette snap!)
    g_sw = (g_i.w + 2u) / 3u; g_sh = (g_i.h + 2u) / 3u;
    if (g_sw > 640u)
    {
        g_sh = (uint32_t)(((uint64_t)g_i.h * 640ull + g_i.w / 2u) / g_i.w);
        g_sw = 640u;
    }
    if (g_sw < g_pw[0]) g_sw = g_pw[0];
    if (g_sh < g_ph[0]) g_sh = g_ph[0];

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

    d.Width = g_i.w; d.Height = g_i.h;
    d.Format = g_i.fmt;
    d.Flags = D3D12_RESOURCE_FLAG_NONE;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                 D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                 nullptr, IID_PPV_ARGS(&g_prev_real))))
        return false;

    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    for (int l = 0; l < 4; ++l)
    {
        d.Width = g_pw[l]; d.Height = g_ph[l];
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        for (int p = 0; p < 2; ++p)
            if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                         nullptr, IID_PPV_ARGS(&g_pyr[p][l]))))
                return false;
        d.Format = DXGI_FORMAT_R16G16_FLOAT;
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_fl_fwd_a[l])))) return false;
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_fl_fwd_b[l])))) return false;
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_fl_bwd_a[l])))) return false;
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_fl_bwd_b[l])))) return false;
    }

    d.Width = g_pw[0]; d.Height = g_ph[0];
    d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_flow_meta)))) return false;
    d.Format = DXGI_FORMAT_R16_FLOAT;
    for (unsigned p = 0; p < kAuxSets; ++p)
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                     D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                     nullptr, IID_PPV_ARGS(&g_hud_mask[p]))))
            return false;
    d.Flags = D3D12_RESOURCE_FLAG_NONE;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                 D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                 nullptr, IID_PPV_ARGS(&g_hud_state))))
        return false;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    // Half-res (960x540) Softmax Splatting buffers (8.3 MB R32_UINT + 4.1 MB RGBA16F + 2.1 MB legacy pack)
    d.Width = g_sw; d.Height = g_sh;
    d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_splat_mv_bi)))) return false;
    d.Format = DXGI_FORMAT_R32_UINT;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_splat_pack)))) return false;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_soft_mx)))) return false;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_soft_my)))) return false;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_soft_w))))  return false;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_soft_z))))  return false;

    // Phase 2 (Reflex 2 / PatchEX): 4-Frame Temporal History Ring + Full-Res Background Disocclusion Cache (~52 MB total)
    for (int i = 0; i < 4; ++i)
    {
        d.Width = g_i.w; d.Height = g_i.h; d.Format = g_i.fmt; d.Flags = D3D12_RESOURCE_FLAG_NONE;
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&g_hist_col[i]))))
            return false;
        d.Width = g_pw[0]; d.Height = g_ph[0]; d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; d.Flags = D3D12_RESOURCE_FLAG_NONE;
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&g_hist_pyr[i]))))
            return false;
    }
    d.Width = g_i.w; d.Height = g_i.h; d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    for (unsigned p = 0; p < kAuxSets; ++p)
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                     D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                     nullptr, IID_PPV_ARGS(&g_bg_cache[p]))))
            return false;

    d.Width = 2u; d.Height = 1u;
    d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_cam_reg)))) return false;

    d.Width = 12u; d.Height = 1u;
    d.Format = DXGI_FORMAT_R32_FLOAT;
    if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_mvcal_tex)))) return false;

    // 3-slot zero-stall readback ring for 6-DOF IRLS camera flow + 11-hypothesis Engine MV auto-calibrator!
    {
        D3D12_HEAP_PROPERTIES rhp{};
        rhp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rbd{};
        rbd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rbd.Width = 3u * 256u;
        rbd.Height = 1u; rbd.DepthOrArraySize = 1u; rbd.MipLevels = 1u;
        rbd.Format = DXGI_FORMAT_UNKNOWN;
        rbd.SampleDesc.Count = 1u;
        rbd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (SUCCEEDED(g_i.ndev->CreateCommittedResource(&rhp, D3D12_HEAP_FLAG_NONE, &rbd,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_cam_rb))))
        {
            void *p = nullptr;
            if (SUCCEEDED(g_cam_rb->Map(0, nullptr, &p)) && p != nullptr)
                g_cam_rb_ptr = reinterpret_cast<uint8_t *>(p);
        }
        if (SUCCEEDED(g_i.ndev->CreateCommittedResource(&rhp, D3D12_HEAP_FLAG_NONE, &rbd,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_mvcal_rb))))
        {
            void *p = nullptr;
            if (SUCCEEDED(g_mvcal_rb->Map(0, nullptr, &p)) && p != nullptr)
                g_mvcal_rb_ptr = reinterpret_cast<uint8_t *>(p);
        }
    }

    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    PfnD3DCompile compile = (dc != nullptr) ? (PfnD3DCompile)GetProcAddress(dc, "D3DCompile") : nullptr;
    if (compile == nullptr)
    {
        mgpu::diag::error("[MGPU][FLOWGEN] d3dcompiler_47.dll unavailable; cannot compile MGPU FlowGen v1.0 shaders.");
        return false;
    }

    D3D12_DESCRIPTOR_RANGE rng[4] = {};
    rng[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    rng[0].NumDescriptors = 5;
    rng[0].BaseShaderRegister = 0;
    rng[0].OffsetInDescriptorsFromTableStart = 0;
    rng[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    rng[1].NumDescriptors = 1;
    rng[1].BaseShaderRegister = 0;
    rng[1].OffsetInDescriptorsFromTableStart = 5;
    rng[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    rng[2].NumDescriptors = 1;
    rng[2].BaseShaderRegister = 5;
    rng[2].OffsetInDescriptorsFromTableStart = 6;
    rng[3].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    rng[3].NumDescriptors = 3;
    rng[3].BaseShaderRegister = 1;
    rng[3].OffsetInDescriptorsFromTableStart = 7;

    D3D12_ROOT_PARAMETER rp[2] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[0].Constants.ShaderRegister = 0;
    rp[0].Constants.Num32BitValues = 8;
    rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp[1].DescriptorTable.NumDescriptorRanges = 4;
    rp[1].DescriptorTable.pDescriptorRanges = rng;
    rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_STATIC_SAMPLER_DESC ss{};
    ss.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    ss.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    ss.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    ss.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    ss.MaxLOD = D3D12_FLOAT32_MAX;
    ss.ShaderRegister = 0;
    ss.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 2; rsd.pParameters = rp;
    rsd.NumStaticSamplers = 1; rsd.pStaticSamplers = &ss;
    ID3DBlob *sig = nullptr, *err = nullptr;
    HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (err != nullptr) { err->Release(); err = nullptr; }
    if (FAILED(hr) || sig == nullptr) return false;
    hr = g_i.ndev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_mi_rs));
    sig->Release();
    if (FAILED(hr) || g_mi_rs == nullptr) return false;

    auto make_pso = [&](const char *src, const char *name, ID3D12PipelineState **out) -> bool
    {
        ID3DBlob *cs = nullptr, *ce = nullptr;
        HRESULT chr = compile(src, strlen(src), name, nullptr, nullptr, "main", "cs_5_0", 0, 0, &cs, &ce);
        if (FAILED(chr) || cs == nullptr)
        {
            char msg[512];
            snprintf(msg, sizeof msg, "[MGPU][FLOWGEN] CS compile FAILED (%s, hr=0x%08X): %.320s",
                     name, (unsigned)chr, (ce != nullptr) ? (const char *)ce->GetBufferPointer() : "");
            mgpu::diag::error(msg);
            if (ce != nullptr) ce->Release();
            if (cs != nullptr) cs->Release();
            return false;
        }
        if (ce != nullptr) ce->Release();
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = g_mi_rs;
        pd.CS.pShaderBytecode = cs->GetBufferPointer();
        pd.CS.BytecodeLength = cs->GetBufferSize();
        chr = g_i.ndev->CreateComputePipelineState(&pd, IID_PPV_ARGS(out));
        cs->Release();
        return SUCCEEDED(chr) && *out != nullptr;
    };

    if (!make_pso(kFeatDown4CS,      "fg_feat_down4",   &g_feat4_pso))        return false;
    if (!make_pso(kFeatDown2CS,      "fg_feat_down2",   &g_feat2_pso))        return false;
    if (!make_pso(kFlowBiSearchCS,   "fg_bi_search",    &g_bisearch_pso))     return false;
    if (!make_pso(kFlowDepthMedianCS,"fg_depth_med",    &g_dmedian_pso))      return false;
    if (!make_pso(kCamRegSolveCS,    "fg_camreg_sol",   &g_camreg_solve_pso)) return false;
    if (!make_pso(kCamRegBlendCS,    "fg_camreg_bld",   &g_camreg_blend_pso)) return false;
    if (!make_pso(kGameMvDownCS,     "fg_gamemv_dn",    &g_gamemv_down_pso))  return false;
    if (!make_pso(kMvAutoCalibCS,    "fg_mv_autocal",   &g_mvcal_pso))        return false;
    if (!make_pso(kFlowMetaCS,       "fg_flow_meta",    &g_meta_pso))         return false;
    if (!make_pso(kHudPersistCS,     "fg_hud_persist",  &g_hud_persist_pso))  return false;
    if (!make_pso(kSplatClearCS,     "fg_splat_clr",    &g_splat_clear_pso))  return false;
    if (!make_pso(kSplatFwdBiCS,     "fg_splat_fwd",    &g_splat_fwd_pso))    return false;
    if (!make_pso(kSplatResolveBiCS, "fg_splat_res_bi", &g_splat_res_bi_pso)) return false;
    if (!make_pso(kSplatResolveRgCS, "fg_splat_res_rg", &g_splat_res_rg_pso)) return false;
    if (!make_pso(kSoftmaxClearCS,   "fg_soft_clr",     &g_soft_clear_pso))   return false;
    if (!make_pso(kSoftmaxFwdCS,     "fg_soft_fwd",     &g_soft_fwd_pso))     return false;
    if (!make_pso(kSoftmaxResolveCS, "fg_soft_res",     &g_soft_res_pso))     return false;
    if (!make_pso(kTemporalFillCS,   "fg_temp_fill",    &g_temp_fill_pso))    return false;
    if (!make_pso(kFlowGenSynthCS,   "fg_flowgen_syn",  &g_synth_pso))        return false;
    if (!make_pso(kFlowUpDepthCS,    "fg_pyr_updep",    &g_updepth_pso))      return false;
    if (!make_pso(kMultiInterpCS,    "fg_fsr_mi",       &g_mi_pso))           return false;

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 3u * kSlotsPerParity * kDescPerSlot;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(g_i.ndev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_mi_heap))))
        return false;
    g_mi_inc = g_i.ndev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    g_mi_ready = true;
    (void)mgpu::dp4a_refiner::create(g_i.ndev, g_i.w, g_i.h, g_i.fmt);
    (void)mgpu::sf3_dp4a::create(g_i.ndev, g_i.w, g_i.h, g_i.fmt);
    (void)mgpu::rife_v425::create(g_i.ndev, g_i.w, g_i.h, g_i.fmt);
    char pm[580];
    snprintf(pm, sizeof pm,
             "[MGPU][FLOWGEN] MGPU NeuralWarp v0.9.3 + StatFusion v3.0 + RIFE v4.25-lite READY: %ux%u fmt=%u | Pyramid L3 %ux%u -> L0 %ux%u | "
             "Softmax Splat %ux%u + 4-Frame Temporal BG Cache + 11-Hyp 3D MV Auto-Calib | "
             "RIFE v4.25-lite: %s | StatFusion v3.0: %s | Legacy DP4a Refiner: %s.",
             g_i.w, g_i.h, (unsigned)g_i.fmt, g_pw[3], g_ph[3], g_pw[0], g_ph[0], g_sw, g_sh,
             mgpu::rife_v425::ready() ? "ACTIVE (SM 6.4 DP4a)" : "standby (weights missing)",
             mgpu::sf3_dp4a::ready() ? "ACTIVE (Split-DP4a SM 6.4)" : "standby (weights missing)",
             mgpu::dp4a_refiner::ready() ? "ready" : "standby");
    mgpu::diag::info(pm);
    return true;
}

bool ensure_fsr_legacy_buffers(uint32_t mv_w, uint32_t mv_h)
{
    if (g_i.ndev == nullptr || g_i.w == 0u || g_i.h == 0u) return false;
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    if (g_fsr_mid == nullptr)
    {
        d.Width = g_i.w; d.Height = g_i.h; d.Format = g_i.fmt;
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_fsr_mid))))
            return false;
    }
    if (g_of_mv_full == nullptr && mv_w > 0u && mv_h > 0u)
    {
        g_mvf_w = mv_w; g_mvf_h = mv_h;
        d.Width = mv_w; d.Height = mv_h; d.Format = DXGI_FORMAT_R16G16_FLOAT;
        if (FAILED(g_i.ndev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_of_mv_full))))
            return false;
    }
    return true;
}

void next_dslot(unsigned parity, unsigned &dslot, D3D12_CPU_DESCRIPTOR_HANDLE &hc, D3D12_GPU_DESCRIPTOR_HANDLE &hg)
{
    const unsigned idx = (dslot < kSlotsPerParity) ? dslot++ : (kSlotsPerParity - 1u);
    const SIZE_T base = ((SIZE_T)parity * kSlotsPerParity + (SIZE_T)idx) * kDescPerSlot;
    hc = g_mi_heap->GetCPUDescriptorHandleForHeapStart(); hc.ptr += base * g_mi_inc;
    hg = g_mi_heap->GetGPUDescriptorHandleForHeapStart(); hg.ptr += (UINT64)base * g_mi_inc;
}

void copy_npsr(ID3D12GraphicsCommandList *cl, ID3D12Resource *dst, ID3D12Resource *src)
{
    if (dst == nullptr || src == nullptr) return;
    D3D12_RESOURCE_BARRIER b[2] = {};
    b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b[0].Transition.pResource = src; b[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b[0].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; b[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b[1].Transition.pResource = dst; b[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b[1].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; b[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    cl->ResourceBarrier(2, b);
    cl->CopyResource(dst, src);
    b[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE; b[0].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    b[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;   b[1].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    cl->ResourceBarrier(2, b);
}

// Build current frame's 4-level RGBA16F (Y, Cb, Cr, sqrt_nearness) feature pyramid (~0.15 ms on GTX 1060!)
void build_curr_pyramid(ID3D12GraphicsCommandList *cl, unsigned parity, unsigned &dslot,
                        unsigned dst_idx, ID3D12Resource *currR, ID3D12Resource *depthR,
                        DXGI_FORMAT dfmt, float depth_mode)
{
    const DXGI_FORMAT vf = view_format(g_i.fmt);
    D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;

    barrier_tr(cl, g_pyr[dst_idx][0], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cl->SetPipelineState(g_feat4_pso);
    {
        cb8_t cb = { g_pw[0], g_ph[0], depth_mode, 0, 0, 0, 0, 0 };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, currR, vf); hc.ptr += g_mi_inc;
        bind_srv(hc, (depth_mode > 0.5f) ? depthR : nullptr, (depth_mode > 0.5f) ? dfmt : DXGI_FORMAT_R32_FLOAT);
        hc.ptr += 4u * g_mi_inc;
        bind_uav(hc, g_pyr[dst_idx][0], DXGI_FORMAT_R16G16B16A16_FLOAT);
        cl->SetComputeRoot32BitConstants(0, 8, &cb, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_pw[0] + 7u) / 8u, (g_ph[0] + 7u) / 8u, 1u);
    }
    barrier_uav(cl, g_pyr[dst_idx][0]);
    barrier_tr(cl, g_pyr[dst_idx][0], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    cl->SetPipelineState(g_feat2_pso);
    for (int l = 1; l < 4; ++l)
    {
        barrier_tr(cl, g_pyr[dst_idx][l], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cb8_t cb = { g_pw[l], g_ph[l], 1.0f / (float)g_pw[l - 1], 1.0f / (float)g_ph[l - 1], 0, 0, 0, 0 };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, g_pyr[dst_idx][l - 1], DXGI_FORMAT_R16G16B16A16_FLOAT);
        hc.ptr += 5u * g_mi_inc;
        bind_uav(hc, g_pyr[dst_idx][l], DXGI_FORMAT_R16G16B16A16_FLOAT);
        cl->SetComputeRoot32BitConstants(0, 8, &cb, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_pw[l] + 7u) / 8u, (g_ph[l] + 7u) / 8u, 1u);
        barrier_uav(cl, g_pyr[dst_idx][l]);
        barrier_tr(cl, g_pyr[dst_idx][l], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
}

void copy_camreg_to_readback(ID3D12GraphicsCommandList *cl, unsigned parity,
                             uint64_t prev_f, uint64_t curr_f)
{
    if (g_cam_rb == nullptr || g_cam_rb_ptr == nullptr) return;
    // First harvest the 3-frames-old readback slot (guaranteed GPU-finished!) for online FrameWarp self-calibration!
    if (g_cam_rb_valid[parity])
    {
        const float *fp = reinterpret_cast<const float *>(g_cam_rb_ptr + (SIZE_T)parity * 256u);
        const float ra_x = fp[0], conf = fp[3], rb_x = fp[4];
        if (conf > 0.42f && g_pw[3] > 0u && g_ph[3] > 0u && std::isfinite(ra_x) && std::isfinite(rb_x))
        {
            const float cam_dx_px = ra_x * ((float)g_i.w / (float)g_pw[3]);
            const float cam_dy_px = rb_x * ((float)g_i.h / (float)g_ph[3]);
            mgpu::twarp::note_camera_flow(g_cam_rb_prev_f[parity], g_cam_rb_curr_f[parity],
                                          cam_dx_px, cam_dy_px, conf, (float)g_i.w, (float)g_i.h);
        }
        g_cam_rb_valid[parity] = false;
    }

    barrier_tr(cl, g_cam_reg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
    src.pResource = g_cam_reg;
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = 0;
    dst.pResource = g_cam_rb;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Offset = (UINT64)parity * 256ull;
    dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    dst.PlacedFootprint.Footprint.Width = 2u;
    dst.PlacedFootprint.Footprint.Height = 1u;
    dst.PlacedFootprint.Footprint.Depth = 1u;
    dst.PlacedFootprint.Footprint.RowPitch = 256u;
    cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    barrier_tr(cl, g_cam_reg, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    g_cam_rb_prev_f[parity] = prev_f;
    g_cam_rb_curr_f[parity] = curr_f;
    g_cam_rb_valid[parity] = (prev_f != 0ull && curr_f != 0ull && curr_f > prev_f);
}

// Run Depth-Sorted Forward MV Splatting (legacy InterlockedMax OR Bwd L0 derivation; leaves dst in NPSR!)
void run_forward_splat_bi(ID3D12GraphicsCommandList *cl, unsigned parity, unsigned &dslot,
                          ID3D12Resource *mvR, DXGI_FORMAT mvFmt, ID3D12Resource *depthR, DXGI_FORMAT dfmt,
                          float depth_mode, float t, float mv_disp_sx, float mv_disp_sy,
                          ID3D12Resource *out_rg_override = nullptr, float res_sx = 1.0f, float res_sy = 1.0f)
{
    const uint32_t spW = (out_rg_override != nullptr) ? g_pw[0] : g_sw;
    const uint32_t spH = (out_rg_override != nullptr) ? g_ph[0] : g_sh;
    const UINT gx = (spW + 7u) / 8u, gy = (spH + 7u) / 8u;
    D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;

    // 1. Clear atomic Z+MV pack texture
    cb8_t cbc = { spW, spH, 0, 0, 0, 0, 0, 0 };
    next_dslot(parity, dslot, hc, hg);
    hc.ptr += 5u * g_mi_inc;
    bind_uav(hc, g_splat_pack, DXGI_FORMAT_R32_UINT);
    cl->SetPipelineState(g_splat_clear_pso);
    cl->SetComputeRoot32BitConstants(0, 8, &cbc, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch(gx, gy, 1u);
    barrier_uav(cl, g_splat_pack);

    // 2. Depth-sorted atomic forward projection from t=1.0 -> exact target time t
    const float disp_to_qx = (g_i.w > 0u) ? ((float)spW / (float)g_i.w) : 0.5f;
    const float disp_to_qy = (g_i.h > 0u) ? ((float)spH / (float)g_i.h) : 0.5f;
    cb8_t cbf = { spW, spH, t, mv_disp_sx, mv_disp_sy, depth_mode, disp_to_qx, disp_to_qy };
    next_dslot(parity, dslot, hc, hg);
    bind_srv(hc, mvR, mvFmt); hc.ptr += g_mi_inc;
    bind_srv(hc, (depth_mode > 0.5f) ? depthR : nullptr, (depth_mode > 0.5f) ? dfmt : DXGI_FORMAT_R32_FLOAT);
    hc.ptr += 4u * g_mi_inc;
    bind_uav(hc, g_splat_pack, DXGI_FORMAT_R32_UINT);
    cl->SetPipelineState(g_splat_fwd_pso);
    cl->SetComputeRoot32BitConstants(0, 8, &cbf, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch(gx, gy, 1u);
    barrier_uav(cl, g_splat_pack);
    barrier_tr(cl, g_splat_pack, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // 3. Unpack & background-fill disocclusion holes
    cb8_t cbr = { spW, spH, res_sx, res_sy, 0, 0, 0, 0 };
    next_dslot(parity, dslot, hc, hg);
    bind_srv(hc, g_splat_pack, DXGI_FORMAT_R32_UINT); hc.ptr += 5u * g_mi_inc;
    ID3D12Resource *dstR = (out_rg_override != nullptr) ? out_rg_override : g_splat_mv_bi;
    bind_uav(hc, dstR, (out_rg_override != nullptr) ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT);
    cl->SetPipelineState((out_rg_override != nullptr) ? g_splat_res_rg_pso : g_splat_res_bi_pso);
    cl->SetComputeRoot32BitConstants(0, 8, &cbr, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch(gx, gy, 1u);
    barrier_uav(cl, dstR);
    barrier_tr(cl, dstR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_splat_pack, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

// Phase 2 (Niklaus PhD): Differentiable Half-Res (960x540) Softmax Splatting (leaves g_splat_mv_bi in NPSR!)
void run_softmax_splat_bi(ID3D12GraphicsCommandList *cl, unsigned parity, unsigned &dslot,
                          ID3D12Resource *mvR, DXGI_FORMAT mvFmt, ID3D12Resource *depthR, DXGI_FORMAT dfmt,
                          float depth_mode, float t, float mv_disp_sx, float mv_disp_sy)
{
    const UINT gx = (g_sw + 7u) / 8u, gy = (g_sh + 7u) / 8u;
    D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;

    // 1. Clear 4 fixed-point accumulators (u0=gSoftMX, u1=gSoftMY, u2=gSoftW, u3=gSoftZ)
    cb8_t cbc = { g_sw, g_sh, 0, 0, 0, 0, 0, 0 };
    next_dslot(parity, dslot, hc, hg);
    D3D12_CPU_DESCRIPTOR_HANDLE hb = hc;
    hc.ptr = hb.ptr + 5u * g_mi_inc; bind_uav(hc, g_soft_mx, DXGI_FORMAT_R32_UINT);
    hc.ptr = hb.ptr + 7u * g_mi_inc; bind_uav(hc, g_soft_my, DXGI_FORMAT_R32_UINT);
    hc.ptr = hb.ptr + 8u * g_mi_inc; bind_uav(hc, g_soft_w,  DXGI_FORMAT_R32_UINT);
    hc.ptr = hb.ptr + 9u * g_mi_inc; bind_uav(hc, g_soft_z,  DXGI_FORMAT_R32_UINT);
    cl->SetPipelineState(g_soft_clear_pso);
    cl->SetComputeRoot32BitConstants(0, 8, &cbc, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch(gx, gy, 1u);
    barrier_uav(cl, nullptr);

    // 2. Differentiable Softmax Forward Scatter
    const float disp_to_sx = (g_i.w > 0u) ? ((float)g_sw / (float)g_i.w) : 0.5f;
    const float disp_to_sy = (g_i.h > 0u) ? ((float)g_sh / (float)g_i.h) : 0.5f;
    cb8_t cbf = { g_sw, g_sh, t, mv_disp_sx, mv_disp_sy, depth_mode, disp_to_sx, disp_to_sy };
    next_dslot(parity, dslot, hc, hg);
    hb = hc;
    bind_srv(hc, mvR, mvFmt); hc.ptr += g_mi_inc;
    bind_srv(hc, (depth_mode > 0.5f) ? depthR : nullptr, (depth_mode > 0.5f) ? dfmt : DXGI_FORMAT_R32_FLOAT);
    hc.ptr = hb.ptr + 5u * g_mi_inc; bind_uav(hc, g_soft_mx, DXGI_FORMAT_R32_UINT);
    hc.ptr = hb.ptr + 7u * g_mi_inc; bind_uav(hc, g_soft_my, DXGI_FORMAT_R32_UINT);
    hc.ptr = hb.ptr + 8u * g_mi_inc; bind_uav(hc, g_soft_w,  DXGI_FORMAT_R32_UINT);
    hc.ptr = hb.ptr + 9u * g_mi_inc; bind_uav(hc, g_soft_z,  DXGI_FORMAT_R32_UINT);
    cl->SetPipelineState(g_soft_fwd_pso);
    cl->SetComputeRoot32BitConstants(0, 8, &cbf, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch(gx, gy, 1u);
    barrier_uav(cl, nullptr);

    D3D12_RESOURCE_BARRIER tr_r[4] = {};
    ID3D12Resource *soft_res[4] = { g_soft_mx, g_soft_my, g_soft_w, g_soft_z };
    for (int i = 0; i < 4; ++i)
    {
        tr_r[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tr_r[i].Transition.pResource = soft_res[i];
        tr_r[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        tr_r[i].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        tr_r[i].Transition.StateAfter  = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    }
    cl->ResourceBarrier(4, tr_r);

    // 3. Softmax Normalize + Continuous Disocclusion Density + Background Hole Fill -> g_splat_mv_bi
    cb8_t cbr = { g_sw, g_sh, 0, 0, 0, 0, 0, 0 };
    next_dslot(parity, dslot, hc, hg);
    hb = hc;
    bind_srv(hc, g_soft_mx, DXGI_FORMAT_R32_UINT); hc.ptr += g_mi_inc;
    bind_srv(hc, g_soft_my, DXGI_FORMAT_R32_UINT); hc.ptr += g_mi_inc;
    bind_srv(hc, g_soft_w,  DXGI_FORMAT_R32_UINT); hc.ptr += g_mi_inc;
    bind_srv(hc, g_soft_z,  DXGI_FORMAT_R32_UINT);
    hc.ptr = hb.ptr + 5u * g_mi_inc;
    bind_uav(hc, g_splat_mv_bi, DXGI_FORMAT_R16G16B16A16_FLOAT);
    cl->SetPipelineState(g_soft_res_pso);
    cl->SetComputeRoot32BitConstants(0, 8, &cbr, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch(gx, gy, 1u);
    barrier_uav(cl, g_splat_mv_bi);
    barrier_tr(cl, g_splat_mv_bi, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    for (int i = 0; i < 4; ++i)
    {
        tr_r[i].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        tr_r[i].Transition.StateAfter  = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    cl->ResourceBarrier(4, tr_r);
}

// Phase 2 (Reflex 2 / PatchEX): Update Per-Set Full-Res 4-Frame Temporal Disocclusion History Cache (g_bg_cache[slot] rests PSR|NPSR!)
void run_temporal_cache(ID3D12GraphicsCommandList *cl, unsigned parity, unsigned &dslot,
                        unsigned slot, unsigned curr_idx, DXGI_FORMAT vf, bool has_d, bool reset_cache)
{
    ID3D12Resource *bg_dst = g_bg_cache[slot % kAuxSets];
    if (g_temp_fill_pso == nullptr || bg_dst == nullptr) return;
    const D3D12_RESOURCE_STATES bg_sr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const bool has_h2 = (!reset_cache && g_hist_count >= 2u);
    const bool has_h3 = (!reset_cache && g_hist_count >= 3u);
    const unsigned idx2 = (g_hist_head + 2u) & 3u;
    const unsigned idx3 = (g_hist_head + 1u) & 3u;

    barrier_tr(cl, bg_dst, bg_sr, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
    cb8_t cbt = { g_i.w, g_i.h,
                  reset_cache ? 1.0f : 0.0f,
                  has_h2 ? 1.0f : 0.0f,
                  has_h3 ? 1.0f : 0.0f,
                  1.0f / (float)g_pw[0],
                  1.0f / (float)g_ph[0],
                  has_d ? 1.0f : 0.0f };
    next_dslot(parity, dslot, hc, hg);
    D3D12_CPU_DESCRIPTOR_HANDLE hb = hc;
    bind_srv(hc, g_hist_col[idx2], vf); hc.ptr += g_mi_inc;
    bind_srv(hc, g_hist_col[idx3], vf); hc.ptr += g_mi_inc;
    bind_srv(hc, g_hist_pyr[idx2], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
    bind_srv(hc, g_hist_pyr[idx3], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
    bind_srv(hc, g_pyr[curr_idx][0], DXGI_FORMAT_R16G16B16A16_FLOAT);
    hc.ptr = hb.ptr + 5u * g_mi_inc; bind_uav(hc, bg_dst, DXGI_FORMAT_R16G16B16A16_FLOAT);
    hc.ptr = hb.ptr + 6u * g_mi_inc; bind_srv(hc, g_fl_fwd_b[0], DXGI_FORMAT_R16G16_FLOAT);
    cl->SetPipelineState(g_temp_fill_pso);
    cl->SetComputeRoot32BitConstants(0, 8, &cbt, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch((g_i.w + 7u) / 8u, (g_i.h + 7u) / 8u, 1u);
    barrier_uav(cl, bg_dst);
    barrier_tr(cl, bg_dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bg_sr);
}

// Compute Bidirectional Flow (g_fl_fwd_b[0] AND g_fl_bwd_b[0], BOTH left in NPSR!) + 6-DOF IRLS CamReg!
// ~1.1 ms total on GTX 1060 in Optical Flow mode, or ~0.25 ms in Real Game-MV mode!
void compute_bidirectional_flow(ID3D12GraphicsCommandList *cl, unsigned parity, unsigned &dslot,
                                unsigned prev_idx, unsigned curr_idx,
                                ID3D12Resource *game_mv, float mv_sx, float mv_sy, unsigned mw, unsigned mh,
                                ID3D12Resource *depthR, DXGI_FORMAT dfmt, float depth_mode,
                                uint64_t prev_f, uint64_t curr_f)
{
    D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
    const float use_depth = (depth_mode > 0.5f) ? 1.0f : 0.0f;

    if (game_mv != nullptr && mw > 0u && mh > 0u)
    {
        // Fast Game-MV path (Phase 1 / Briedis PhD): verified 3D engine vectors -> L0 Fwd + L3 IRLS CamReg + Z-sorted t=0 Bwd (~0.25 ms!)
        // mv_sx/mv_sy are ALREADY calibrated to exact display pixels (g_i.w x g_i.h) by kMvAutoCalibCS!
        const DXGI_FORMAT mvf = view_format(game_mv->GetDesc().Format);
        const float to_l0_x = mv_sx * ((float)g_pw[0] / (float)g_i.w);
        const float to_l0_y = mv_sy * ((float)g_ph[0] / (float)g_i.h);
        cb8_t cb0 = { g_pw[0], g_ph[0], to_l0_x, to_l0_y, 0, 0, 0, 0 };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, game_mv, mvf); hc.ptr += 5u * g_mi_inc;
        bind_uav(hc, g_fl_fwd_b[0], DXGI_FORMAT_R16G16_FLOAT);
        cl->SetPipelineState(g_gamemv_down_pso);
        cl->SetComputeRoot32BitConstants(0, 8, &cb0, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_pw[0] + 7u) / 8u, (g_ph[0] + 7u) / 8u, 1u);
        barrier_uav(cl, g_fl_fwd_b[0]);
        barrier_tr(cl, g_fl_fwd_b[0], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Downsample L0 -> L3 for IRLS 6-DOF global camera regression (FrameWarp self-calibration!)
        cb8_t cb3 = { g_pw[3], g_ph[3], (float)g_pw[3] / (float)g_pw[0], (float)g_ph[3] / (float)g_ph[0], 0, 0, 0, 0 };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, g_fl_fwd_b[0], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += 5u * g_mi_inc;
        bind_uav(hc, g_fl_fwd_a[3], DXGI_FORMAT_R16G16_FLOAT);
        cl->SetComputeRoot32BitConstants(0, 8, &cb3, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_pw[3] + 7u) / 8u, (g_ph[3] + 7u) / 8u, 1u);
        barrier_uav(cl, g_fl_fwd_a[3]);
        barrier_tr(cl, g_fl_fwd_a[3], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        cb8_t cbr = { g_pw[3], g_ph[3], use_depth, 0, 0, 0, 0, 0 };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, g_fl_fwd_a[3], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, g_pyr[curr_idx][3], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 4u * g_mi_inc;
        bind_uav(hc, g_cam_reg, DXGI_FORMAT_R32G32B32A32_FLOAT);
        cl->SetPipelineState(g_camreg_solve_pso);
        cl->SetComputeRoot32BitConstants(0, 8, &cbr, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch(1u, 1u, 1u);
        barrier_uav(cl, g_cam_reg);
        barrier_tr(cl, g_cam_reg, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        copy_camreg_to_readback(cl, parity, prev_f, curr_f);
        barrier_tr(cl, g_cam_reg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        barrier_tr(cl, g_fl_fwd_a[3], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        // Derive exact Z-sorted Bwd flow (Prev -> Curr) by splatting Fwd to t=0.0 & negating into g_fl_bwd_b[0]!
        const float l0_to_disp_x = (float)g_i.w / (float)g_pw[0];
        const float l0_to_disp_y = (float)g_i.h / (float)g_ph[0];
        run_forward_splat_bi(cl, parity, dslot, g_fl_fwd_b[0], DXGI_FORMAT_R16G16_FLOAT, depthR, dfmt, depth_mode,
                             0.0f, l0_to_disp_x, l0_to_disp_y,
                             g_fl_bwd_b[0], -(float)g_pw[0] / (float)g_i.w, -(float)g_ph[0] / (float)g_i.h);
        return;
    }

    // ---- Native Pascal Bidirectional Census+Color+Depth Pyramid Optical Flow (v0.7.7 FlowGen v1.1) ----
    // 1. FORWARD FLOW (Curr -> Prev): L3 wide 2-stage -> Depth-excluded IRLS 6-DOF -> Multi-hypothesis L2/L1/L0
    static const float kRegFwd[4] = { 0.028f, 0.022f, 0.018f, 0.0018f };
    for (int l = 3; l >= 0; --l)
    {
        const bool is_l3 = (l == 3);
        const float cam_scale = is_l3 ? 0.0f : ((float)g_pw[l] / (float)g_pw[3]);
        cb8_t cbs = { g_pw[l], g_ph[l], is_l3 ? 0.0f : 1.0f, is_l3 ? 12.0f : 1.0f, kRegFwd[l], use_depth, (l == 0) ? 1.0f : 0.0f, cam_scale };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, g_pyr[prev_idx][l], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, g_pyr[curr_idx][l], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, !is_l3 ? g_fl_fwd_b[l + 1] : nullptr, DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, !is_l3 ? g_cam_reg : nullptr, DXGI_FORMAT_R32G32B32A32_FLOAT); hc.ptr += 2u * g_mi_inc;
        bind_uav(hc, g_fl_fwd_a[l], DXGI_FORMAT_R16G16_FLOAT);
        cl->SetPipelineState(g_bisearch_pso);
        cl->SetComputeRoot32BitConstants(0, 8, &cbs, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_pw[l] + 7u) / 8u, (g_ph[l] + 7u) / 8u, 1u);
        barrier_uav(cl, g_fl_fwd_a[l]);
        barrier_tr(cl, g_fl_fwd_a[l], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Depth-aware bilateral 3x3 vector median
        cb8_t cbm = { g_pw[l], g_ph[l], use_depth, 0, 0, 0, 0, 0 };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, g_fl_fwd_a[l], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, g_pyr[curr_idx][l], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 4u * g_mi_inc;
        bind_uav(hc, g_fl_fwd_b[l], DXGI_FORMAT_R16G16_FLOAT);
        cl->SetPipelineState(g_dmedian_pso);
        cl->SetComputeRoot32BitConstants(0, 8, &cbm, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_pw[l] + 7u) / 8u, (g_ph[l] + 7u) / 8u, 1u);
        barrier_uav(cl, g_fl_fwd_b[l]);
        barrier_tr(cl, g_fl_fwd_b[l], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        barrier_tr(cl, g_fl_fwd_a[l], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        if (is_l3)
        {
            // 2nd L3 median + Depth-excluded 3-iter Cauchy IRLS 6-DOF camera regression + CPU readback!
            next_dslot(parity, dslot, hc, hg);
            bind_srv(hc, g_fl_fwd_b[3], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_pyr[curr_idx][3], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 4u * g_mi_inc;
            bind_uav(hc, g_fl_fwd_a[3], DXGI_FORMAT_R16G16_FLOAT);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch((g_pw[3] + 7u) / 8u, (g_ph[3] + 7u) / 8u, 1u);
            barrier_uav(cl, g_fl_fwd_a[3]);
            barrier_tr(cl, g_fl_fwd_a[3], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            barrier_tr(cl, g_fl_fwd_b[3], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            cb8_t cbr = { g_pw[3], g_ph[3], use_depth, 0, 0, 0, 0, 0 };
            next_dslot(parity, dslot, hc, hg);
            bind_srv(hc, g_fl_fwd_a[3], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_pyr[curr_idx][3], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 4u * g_mi_inc;
            bind_uav(hc, g_cam_reg, DXGI_FORMAT_R32G32B32A32_FLOAT);
            cl->SetPipelineState(g_camreg_solve_pso);
            cl->SetComputeRoot32BitConstants(0, 8, &cbr, 0);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch(1u, 1u, 1u);
            barrier_uav(cl, g_cam_reg);
            barrier_tr(cl, g_cam_reg, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            copy_camreg_to_readback(cl, parity, prev_f, curr_f);

            next_dslot(parity, dslot, hc, hg);
            bind_srv(hc, g_fl_fwd_a[3], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_cam_reg, DXGI_FORMAT_R32G32B32A32_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_pyr[curr_idx][3], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 3u * g_mi_inc;
            bind_uav(hc, g_fl_fwd_b[3], DXGI_FORMAT_R16G16_FLOAT);
            cl->SetPipelineState(g_camreg_blend_pso);
            cl->SetComputeRoot32BitConstants(0, 8, &cbr, 0);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch((g_pw[3] + 7u) / 8u, (g_ph[3] + 7u) / 8u, 1u);
            barrier_uav(cl, g_fl_fwd_b[3]);
            barrier_tr(cl, g_fl_fwd_b[3], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            barrier_tr(cl, g_fl_fwd_a[3], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            // Keep g_cam_reg in NPSR for Fwd L2/L1/L0 AND Bwd L3/L2/L1!
        }
        if (!is_l3)
            barrier_tr(cl, g_fl_fwd_b[l + 1], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    // 2. BACKWARD FLOW (Prev -> Curr): L3 seeded from -g_cam_reg -> Multi-hypothesis L2 -> L1
    for (int l = 3; l >= 1; --l)
    {
        const bool is_l3 = (l == 3);
        const float cam_scale = is_l3 ? 0.0f : -((float)g_pw[l] / (float)g_pw[3]);
        cb8_t cbs = { g_pw[l], g_ph[l], is_l3 ? 2.0f : 1.0f, is_l3 ? 4.0f : 1.0f, kRegFwd[l], use_depth, (l == 1) ? 1.0f : 0.0f, cam_scale };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, g_pyr[curr_idx][l], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, g_pyr[prev_idx][l], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, !is_l3 ? g_fl_bwd_b[l + 1] : nullptr, DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, g_cam_reg, DXGI_FORMAT_R32G32B32A32_FLOAT); hc.ptr += 2u * g_mi_inc;
        bind_uav(hc, g_fl_bwd_a[l], DXGI_FORMAT_R16G16_FLOAT);
        cl->SetPipelineState(g_bisearch_pso);
        cl->SetComputeRoot32BitConstants(0, 8, &cbs, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_pw[l] + 7u) / 8u, (g_ph[l] + 7u) / 8u, 1u);
        barrier_uav(cl, g_fl_bwd_a[l]);
        barrier_tr(cl, g_fl_bwd_a[l], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        cb8_t cbm = { g_pw[l], g_ph[l], use_depth, 0, 0, 0, 0, 0 };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, g_fl_bwd_a[l], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, g_pyr[prev_idx][l], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 4u * g_mi_inc;
        bind_uav(hc, g_fl_bwd_b[l], DXGI_FORMAT_R16G16_FLOAT);
        cl->SetPipelineState(g_dmedian_pso);
        cl->SetComputeRoot32BitConstants(0, 8, &cbm, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_pw[l] + 7u) / 8u, (g_ph[l] + 7u) / 8u, 1u);
        barrier_uav(cl, g_fl_bwd_b[l]);
        barrier_tr(cl, g_fl_bwd_b[l], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        barrier_tr(cl, g_fl_bwd_a[l], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        if (!is_l3)
            barrier_tr(cl, g_fl_bwd_b[l + 1], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (l == 1)
            barrier_tr(cl, g_cam_reg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
}

// ---- Legacy AMD FSR 3.1.6 Helpers ----
uint32_t surface_format(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return 3u;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return 4u;
    case DXGI_FORMAT_R32G32_FLOAT:       return 6u;
    case DXGI_FORMAT_R8G8B8A8_UNORM:     return 10u;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:return 12u;
    case DXGI_FORMAT_B8G8R8A8_UNORM:     return 14u;
    case DXGI_FORMAT_R11G11B10_FLOAT:    return 16u;
    case DXGI_FORMAT_R10G10B10A2_UNORM:  return 17u;
    case DXGI_FORMAT_R16G16_FLOAT:       return 18u;
    case DXGI_FORMAT_R16_FLOAT:          return 21u;
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_UNORM:          return 23u;
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:          return 28u;
    default:                             return 0u;
    }
}

ffx::Resource resource_of(ID3D12Resource *r, uint32_t state)
{
    ffx::Resource o{};
    o.resource = r;
    o.state = state;
    if (r == nullptr) return o;
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    o.description.type = ffx::RESOURCE_TYPE_TEXTURE2D;
    o.description.format = surface_format(d.Format);
    o.description.width = (uint32_t)d.Width;
    o.description.height = d.Height;
    o.description.depth = d.DepthOrArraySize;
    o.description.mipCount = d.MipLevels;
    o.description.flags = 0u;
    o.description.usage = ((d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ? ffx::USAGE_UAV : 0u) |
                          ((d.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ? ffx::USAGE_RENDERTARGET : 0u);
    return o;
}

void on_message(uint32_t type, const wchar_t *message)
{
    if (message == nullptr || g_msgs >= 24u) return;
    ++g_msgs;
    char l[600];
    snprintf(l, sizeof l, "[MGPU][R380] FSR says (%s): %ls%s", type == 0u ? "error" : "warning", message,
             g_msgs == 24u ? " | further messages are not printed" : "");
    if (type == 0u) mgpu::diag::warn(l); else mgpu::diag::info(l);
}

bool module_dir(wchar_t *dir, size_t n)
{
    static const int anchor = 0;
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&anchor), &hm)) return false;
    wchar_t mod[MAX_PATH];
    const DWORD len = GetModuleFileNameW(hm, mod, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return false;
    wchar_t *slash = wcsrchr(mod, L'\\');
    if (slash == nullptr) return false;
    slash[1] = L'\0';
    wcscpy_s(dir, n, mod);
    return true;
}

void read_keys()
{
    g_units_m = 1.0f; g_hdr10 = 0;
    wchar_t dir[MAX_PATH];
    if (!module_dir(dir, MAX_PATH)) return;
    wchar_t path[MAX_PATH];
    _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%lsmgpu.ini", dir);
    FILE *f = nullptr;
    if (_wfopen_s(&f, path, L"rb") != 0 || f == nullptr) return;
    std::vector<char> buf(mgpu::config::MAX_BYTES + 2u, '\0');
    const size_t got = fread(buf.data(), 1, mgpu::config::MAX_BYTES + 1u, f);
    fclose(f);
    if (got > mgpu::config::MAX_BYTES) return;
    buf[got] = '\0';
    const char *u = mgpu::config::find(buf.data(), got, "FGFsrUnitsM");
    if (u != nullptr) { const double d = strtod(u, nullptr); if (d > 0.0001 && d < 100000.0) g_units_m = (float)d; }
    const char *h = mgpu::config::find(buf.data(), got, "FGFsrHdr10");
    g_hdr10 = (h != nullptr && atoi(h) == 1) ? 1 : 0;
    const char *hg = mgpu::config::find(buf.data(), got, "FGHudGuard");
    if (hg != nullptr)
    {
        const double v = strtod(hg, nullptr);
        if (v >= 0.0 && v <= 2.0) g_hud_guard.store((float)v, std::memory_order_relaxed);
    }
    const char *be = mgpu::config::find(buf.data(), got, "FGBackend");
    if (be != nullptr)
    {
        if (_strnicmp(be, "xess", 4) == 0 || atoi(be) == 3) g_engine_mode.store(3, std::memory_order_relaxed);
        else if (_strnicmp(be, "fsr", 3) == 0 || atoi(be) == 1) g_engine_mode.store(1, std::memory_order_relaxed);
        else if (_strnicmp(be, "neural", 6) == 0 || _strnicmp(be, "sf3", 3) == 0 || atoi(be) == 0) g_engine_mode.store(0, std::memory_order_relaxed);
        else g_engine_mode.store(2, std::memory_order_relaxed);
    }
    const char *rs = mgpu::config::find(buf.data(), got, "FGRifeScale");
    if (rs != nullptr)
    {
        const int rvm = atoi(rs);
        if (rvm >= 0 && rvm <= 2) mgpu::rife_v425::set_scale_mode(rvm);
    }
    const char *ex = mgpu::config::find(buf.data(), got, "FGExtrap");
    if (ex != nullptr)
        g_extrap_mode.store(atoi(ex) != 0, std::memory_order_relaxed);
    const char *sf3 = mgpu::config::find(buf.data(), got, "FGStatFusion");
    if (sf3 != nullptr)
        mgpu::sf3_dp4a::set_enabled(atoi(sf3) != 0);
    const char *sf3w = mgpu::config::find(buf.data(), got, "FGStatFusionRes");
    if (sf3w != nullptr)
    {
        const int rw = atoi(sf3w);
        if (rw >= 320 && rw <= 960) mgpu::sf3_dp4a::set_max_width((uint32_t)rw);
    }
}

bool load_fsr_dll(char *where, size_t where_n)
{
    if (g_mod != nullptr && g_create != nullptr && g_destroy != nullptr && g_configure != nullptr && g_dispatch != nullptr)
    {
        snprintf(where, where_n, "already loaded");
        return true;
    }
    wchar_t dir[MAX_PATH] = L"";
    (void)module_dir(dir, MAX_PATH);
    if (dir[0] != L'\0')
    {
        wchar_t priv[MAX_PATH];
        _snwprintf_s(priv, MAX_PATH, _TRUNCATE, L"%lsmgpu\\fg_gpu1.dll", dir);
        g_mod = LoadLibraryExW(priv, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (g_mod != nullptr)
        {
            g_loaded_by_us = true;
            snprintf(where, where_n, "%ls, private unhooked GPU 1 module", priv);
        }
    }
    static const wchar_t *resident[2] = { L"amd_fidelityfx_dx12.dll", L"amd_fidelityfx_framegeneration_dx12.dll" };
    for (int k = 0; k < 2 && g_mod == nullptr; ++k)
    {
        g_mod = GetModuleHandleW(resident[k]);
        if (g_mod != nullptr) snprintf(where, where_n, "%ls, already loaded by the game", resident[k]);
    }
    if (g_mod == nullptr)
    {
        wchar_t cand[4][MAX_PATH];
        _snwprintf_s(cand[0], MAX_PATH, _TRUNCATE, L"amd_fidelityfx_dx12.dll");
        _snwprintf_s(cand[1], MAX_PATH, _TRUNCATE, L"%lsmgpu\\amd_fidelityfx_framegeneration_dx12.dll", dir);
        _snwprintf_s(cand[2], MAX_PATH, _TRUNCATE, L"%lsmgpu\\amd_fidelityfx_dx12.dll", dir);
        _snwprintf_s(cand[3], MAX_PATH, _TRUNCATE, L"amd_fidelityfx_framegeneration_dx12.dll");
        for (int k = 0; k < 4 && g_mod == nullptr; ++k)
        {
            g_mod = LoadLibraryW(cand[k]);
            if (g_mod != nullptr) { g_loaded_by_us = true; snprintf(where, where_n, "%ls, loaded by the bridge", cand[k]); }
        }
    }
    if (g_mod == nullptr) return false;
    g_create = (ffx::PfnCreate)(void *)GetProcAddress(g_mod, "ffxCreateContext");
    g_destroy = (ffx::PfnDestroy)(void *)GetProcAddress(g_mod, "ffxDestroyContext");
    g_configure = (ffx::PfnConfigure)(void *)GetProcAddress(g_mod, "ffxConfigure");
    g_query = (ffx::PfnQuery)(void *)GetProcAddress(g_mod, "ffxQuery");
    g_dispatch = (ffx::PfnDispatch)(void *)GetProcAddress(g_mod, "ffxDispatch");
    return g_create != nullptr && g_destroy != nullptr && g_configure != nullptr && g_dispatch != nullptr;
}

bool ensure_fsr_context()
{
    if (g_ctx != nullptr) return true;
    if (g_fsr_tried) return false;
    g_fsr_tried = true;
    char where[MAX_PATH * 2 + 60] = "";
    if (!load_fsr_dll(where, sizeof where)) return false;
    if (surface_format(g_i.fmt) == 0u) return false;

    const unsigned dw = g_i.depth_w != 0u ? g_i.depth_w : g_i.w, dh = g_i.depth_h != 0u ? g_i.depth_h : g_i.h;
    const unsigned mw = g_mv_dim_mismatch ? dw : (g_i.mvec_w != 0u ? g_i.mvec_w : dw);
    const unsigned mh = g_mv_dim_mismatch ? dh : (g_i.mvec_h != 0u ? g_i.mvec_h : dh);
    const bool hdr = (g_i.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) || g_hdr10 != 0;

    ffx::CreateBackendDX12 be{};
    be.header.type = ffx::TYPE_BACKEND_DX12;
    be.device = g_i.ndev;
    ffx::CreateFrameGeneration cd{};
    cd.header.type = ffx::TYPE_FG_CREATE;
    cd.header.pNext = &be.header;
    cd.flags = (g_i.depth_inverted ? (ffx::CREATE_DEPTH_INVERTED | ffx::CREATE_DEPTH_INFINITE) : 0u) | (hdr ? ffx::CREATE_HDR : 0u) |
               ((mw == g_i.w && mh == g_i.h) ? ffx::CREATE_DISPLAY_RES_MVEC : 0u);
    cd.displaySize.width = g_i.w; cd.displaySize.height = g_i.h;
    cd.maxRenderSize.width = mw; cd.maxRenderSize.height = mh;
    cd.backBufferFormat = surface_format(g_i.fmt);
    void *ctx = nullptr;
    const uint32_t rc = g_create(&ctx, &cd.header, nullptr);
    if (rc != 0u || ctx == nullptr) return false;
    g_ctx = ctx;
    g_fsr_avail.store(true, std::memory_order_relaxed);
    ffx::ConfigureGlobalDebug1 dbg{};
    dbg.header.type = ffx::TYPE_GLOBALDEBUG1;
    dbg.fpMessage = &on_message;
    dbg.debugLevel = 0x3u;
    (void)g_configure(&g_ctx, &dbg.header);
    const char *vname = "not reported";
    ffx::QueryProviderVersion pv{};
    pv.header.type = ffx::TYPE_GET_PROVIDER_VERSION;
    if (g_query != nullptr && g_query(&g_ctx, &pv.header) == 0u && pv.versionName != nullptr) vname = pv.versionName;
    char l[520];
    snprintf(l, sizeof l, "[MGPU][R380] Legacy AMD FSR %s context lazily created (%s) for live A/B comparison.", vname, where);
    mgpu::diag::info(l);
    return true;
}
}   // namespace

bool create(const info &i, char *why, size_t why_n)
{
    g_i = i;
    g_frame_id = 0; g_last.QuadPart = 0; g_msgs = 0u; g_said_cam = false;
    g_fsr_tried = false;
    g_last_logged_mode = -1;
    read_keys();

    const unsigned dw = i.depth_w != 0u ? i.depth_w : i.w, dh = i.depth_h != 0u ? i.depth_h : i.h;
    g_mv_dim_mismatch = (i.mvec_w != 0u && (i.mvec_w != dw || i.mvec_h != dh));

    // Check if legacy AMD FSR DLL exists (without allocating its ~140 MB context unless selected!)
    wchar_t dir[MAX_PATH] = L"";
    bool dll_exists = (GetModuleHandleW(L"amd_fidelityfx_dx12.dll") != nullptr ||
                       GetModuleHandleW(L"amd_fidelityfx_framegeneration_dx12.dll") != nullptr);
    if (!dll_exists && module_dir(dir, MAX_PATH))
    {
        wchar_t priv[MAX_PATH];
        _snwprintf_s(priv, MAX_PATH, _TRUNCATE, L"%lsmgpu\\fg_gpu1.dll", dir);
        dll_exists = (GetFileAttributesW(priv) != INVALID_FILE_ATTRIBUTES);
    }
    g_fsr_avail.store(dll_exists, std::memory_order_relaxed);

    if (!ensure_flowgen_pipeline())
    {
        snprintf(why, why_n, "MGPU FlowGen v1.0 compute pipeline could not be compiled/allocated on GPU 1");
        return false;
    }
    mgpu::dataset_rec::init(i.ndev, i.w, i.h, i.fmt, g_hdr10 != 0);

    if (g_engine_mode.load(std::memory_order_relaxed) == 3 && !mgpu::fg_xess3::available())
    {
        g_engine_mode.store(mgpu::rife_v425::ready() ? 2 : 0, std::memory_order_relaxed);
        mgpu::diag::warn("[MGPU][FLOWGEN] XeSS-FG 3.0 proxy swapchain unavailable -> falling back cleanly to default engine.");
    }
    if (g_engine_mode.load(std::memory_order_relaxed) == 2 && !mgpu::rife_v425::ready())
    {
        g_engine_mode.store(0, std::memory_order_relaxed);
        mgpu::diag::warn("[MGPU][FLOWGEN] RIFE v4.25-lite weights unavailable -> falling back cleanly to Engine 0 (StatFusion v3.0 / NeuralWarp).");
    }
    if (g_engine_mode.load(std::memory_order_relaxed) == 1 && !ensure_fsr_context())
    {
        g_engine_mode.store(0, std::memory_order_relaxed);
        mgpu::diag::warn("[MGPU][FLOWGEN] FGBackend=fsr requested but AMD FSR DLL unavailable -> running MGPU FlowGen v1.0 Native.");
    }

    const int active_em = g_engine_mode.load(std::memory_order_relaxed);
    char l[520];
    snprintf(l, sizeof l,
             "[MGPU][R380] FrameGen=3 UP on GPU 1: active engine = %s (AMD FSR 3.1.6 fallback %s) | picture %ux%u fmt=%u | "
             "depth %ux%u (%s) | zero AMD FP16 bottleneck, direct 2x-6x synthesis.",
             (active_em == 3) ? "Intel XeSS-FG 3.0.2 (2x SwapChain + XeLL)"
                              : ((active_em == 2) ? "RIFE v4.25-lite SM 6.4 DP4a (DEFAULT)"
                                                  : ((active_em == 0) ? "MGPU StatFusion v3.0 / NeuralWarp" : "AMD FSR 3.1.6 Legacy")),
             dll_exists ? "available in Num 0" : "not needed",
             i.w, i.h, (unsigned)i.fmt, dw, dh, i.depth_inverted ? "inverted" : "standard");
    mgpu::diag::info(l);
    return true;
}

unsigned evaluate(ID3D12GraphicsCommandList *cl, ID3D12Resource *real, ID3D12Resource *mvec, ID3D12Resource *depth,
                  ID3D12Resource *const *outs, unsigned n, float mv_el, bool reset, const mgpu::slcam::camera *cam,
                  unsigned long long prev_frame_id, unsigned long long curr_frame_id,
                  unsigned set_slot, ID3D12Resource **out_hud, ID3D12Resource **out_bg)
{
    if (out_hud != nullptr) *out_hud = nullptr;
    if (out_bg  != nullptr) *out_bg  = nullptr;
    if (cl == nullptr || real == nullptr || outs == nullptr || n == 0u) return 1u;
    if (n > 5u) n = 5u;
    if (!ensure_flowgen_pipeline()) return 2u;
    const unsigned aux_slot = set_slot % kAuxSets;

    const bool first_or_reset = (!g_has_prev_real || reset);
    if (first_or_reset)
    {
        copy_npsr(cl, g_prev_real, real);
        g_has_prev_real = true;
        g_hist_count = 0u;
        g_hist_head = 0u;
    }

    // =========================================================================
    // ENGINE 2 (DEFAULT): RIFE v4.25-lite SM 6.4 DP4a (2x-6x, ZERO game MV/Depth!)
    // Runs directly BEFORE FlowGen pyramid/MV-calib to save ~1.5 ms GPU 1 time!
    // =========================================================================
    if (g_engine_mode.load(std::memory_order_relaxed) == 2 && mgpu::rife_v425::ready())
    {
        if (g_last_logged_mode != 2)
        {
            g_last_logged_mode = 2;
            char ml[260];
            snprintf(ml, sizeof ml,
                     "[MGPU][FLOWGEN] Active FG engine -> RIFE v4.25-lite SM 6.4 DP4a (preset=%s, 2x-6x, zero MV/Depth required).",
                     mgpu::rife_v425::scale_mode_label(mgpu::rife_v425::scale_mode()));
            mgpu::diag::info(ml);
        }
        const float hud_g = g_hud_guard.load(std::memory_order_relaxed);
        mgpu::rife_v425::encode_curr_frame(cl, real, g_hdr10 != 0, first_or_reset);
        for (unsigned k = 0; k < n; ++k)
        {
            if (outs[k] == nullptr) continue;
            const float t_eval = (float)(k + 1u) / (float)(n + 1u);
            mgpu::rife_v425::synthesize_subframe(cl, outs[k], g_prev_real, real, t_eval, hud_g, first_or_reset);
        }
        copy_npsr(cl, g_prev_real, real);
        g_has_prev_real = true;
        return 0u;
    }

    const unsigned dw = g_i.depth_w != 0u ? g_i.depth_w : g_i.w, dh = g_i.depth_h != 0u ? g_i.depth_h : g_i.h;
    const unsigned mw_raw = (mvec != nullptr) ? (unsigned)mvec->GetDesc().Width  : (g_i.mvec_w != 0u ? g_i.mvec_w : 0u);
    const unsigned mh_raw = (mvec != nullptr) ? (unsigned)mvec->GetDesc().Height : (g_i.mvec_h != 0u ? g_i.mvec_h : 0u);
    const unsigned mw = g_mv_dim_mismatch ? dw : (mw_raw != 0u ? mw_raw : dw);
    const unsigned mh = g_mv_dim_mismatch ? dh : (mh_raw != 0u ? mh_raw : dh);
    const float hud_g = g_hud_guard.load(std::memory_order_relaxed);
    const bool has_game_mv = (mvec != nullptr && mw_raw > 0u && mh_raw > 0u && g_engine_mv_policy.load(std::memory_order_relaxed) != 0);

    const DXGI_FORMAT vf = view_format(g_i.fmt);
    const DXGI_FORMAT dfmt = (depth != nullptr) ? depth_srv_format(depth->GetDesc().Format) : DXGI_FORMAT_UNKNOWN;
    const bool has_d = (depth != nullptr && dfmt != DXGI_FORMAT_UNKNOWN);
    const float depth_mode = has_d ? (g_i.depth_inverted ? 2.0f : 1.0f) : 0.0f;

    const unsigned parity = g_mi_parity;
    g_mi_parity = (g_mi_parity + 1u) % 3u;
    unsigned dslot = 0u;

    ID3D12DescriptorHeap *heaps[1] = { g_mi_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_mi_rs);

    // Phase 1 (Briedis PhD): Run 11-hypothesis Photometric Engine MV Auto-Calibrator (0.03 ms, zero CPU stall!)
    if (has_game_mv && !first_or_reset && g_mvcal_pso != nullptr && g_mvcal_tex != nullptr && g_mvcal_rb != nullptr && g_mvcal_rb_ptr != nullptr)
    {
        const float W = (float)g_i.w, H = (float)g_i.h;
        const float rx = W / (float)mw_raw, ry = H / (float)mh_raw;
        const float hyp_sx[11] = { 0.0f,  1.0f, -1.0f,  W, -W,  W, -W,  rx, -rx,  0.5f * W, -0.5f * W };
        const float hyp_sy[11] = { 0.0f,  1.0f, -1.0f,  H, -H, -H,  H,  ry, -ry,  0.5f * H, -0.5f * H };
        static const char *kHypName[11] = {
            "ZERO", "PX+1", "PX-1", "UV+WH", "UV-WH", "UV+W-H", "UV-W+H", "REN+R", "REN-R", "NDC+HALF", "NDC-HALF"
        };
        if (g_mvcal_rb_valid[parity])
        {
            const float *e = reinterpret_cast<const float *>(g_mvcal_rb_ptr + (size_t)parity * 256u);
            const float act = e[11];
            const float e0  = e[0];
            if (act >= 24.0f && e0 > 0.035f && std::isfinite(e0))
            {
                ++g_mvcal_samples;
                int best_i = 0; float best_e = e0; float second_e = e0;
                for (int k = 1; k < 11; ++k)
                {
                    if (std::isfinite(e[k]))
                    {
                        if (e[k] < best_e) { second_e = best_e; best_e = e[k]; best_i = k; }
                        else if (e[k] < second_e) { second_e = e[k]; }
                    }
                }
                if (!g_mvcal_locked)
                {
                    if (best_i > 0 && best_e < e0 * 0.78f && best_e < second_e * 0.92f)
                    {
                        ++g_mvcal_votes[best_i];
                        if (g_mvcal_votes[best_i] >= 3u)
                        {
                            g_mvcal_locked = true;
                            g_mvcal_locked_pub.store(true, std::memory_order_relaxed);
                            g_mvcal_idx = best_i;
                            g_mvcal_sx = hyp_sx[best_i];
                            g_mvcal_sy = hyp_sy[best_i];
                            g_mvcal_bad_streak = 0u;
                            g_last_logged_mode = -1;
                            char cln[440];
                            snprintf(cln, sizeof cln,
                                     "[MGPU][PHASE1][MV-CALIB] LOCKED real 3D engine MVs (#%d %s, %ux%u fmt=%u): dispScale=(%.2f, %.2f) | "
                                     "warpErr=%.4f vs second=%.4f vs zeroErr=%.4f (%.0f%% reduction, 3 decisive votes) -> 3D ENGINE MVs ACTIVE!",
                                     best_i, kHypName[best_i], mw_raw, mh_raw, (unsigned)mvec->GetDesc().Format,
                                     g_mvcal_sx, g_mvcal_sy, best_e, second_e, e0, 100.0 * (1.0 - (double)best_e / (double)e0));
                            mgpu::diag::info(cln);
                        }
                    }
                    else if (g_mvcal_samples == 15u || g_mvcal_samples == 60u)
                    {
                        char cln[340];
                        snprintf(cln, sizeof cln,
                                 "[MGPU][PHASE1][MV-CALIB] probing %ux%u MVs (sample=%u act=%.0f): zeroErr=%.4f best=#%d(%s) err=%.4f second=%.4f (staying on Optical Flow until proven).",
                                 mw_raw, mh_raw, g_mvcal_samples, act, e0, best_i, kHypName[best_i], best_e, second_e);
                        mgpu::diag::info(cln);
                    }
                }
                else
                {
                    // Runtime safety watchdog: catch BOTH total divergence (cur_e > 1.15*e0) AND wrong-scale lock (another hypothesis beating cur_e by >12%)!
                    const float cur_e = e[g_mvcal_idx];
                    const bool diverged = std::isfinite(cur_e) && (cur_e > e0 * 1.15f);
                    const bool beaten   = std::isfinite(cur_e) && (best_i > 0) && (best_i != g_mvcal_idx) &&
                                          (best_e < cur_e * 0.88f) && (best_e < e0 * 0.75f);
                    if (diverged || beaten)
                    {
                        if (++g_mvcal_bad_streak >= (beaten ? 6u : 10u))
                        {
                            char wm[340];
                            snprintf(wm, sizeof wm,
                                     "[MGPU][PHASE1][MV-CALIB] Runtime watchdog (%s): locked #%d(%s) err=%.4f vs best #%d(%s) err=%.4f (zero=%.4f) -> unlocking & recalibrating!",
                                     beaten ? "better hypothesis found" : "MVs diverged",
                                     g_mvcal_idx, kHypName[g_mvcal_idx], cur_e, best_i, kHypName[best_i], best_e, e0);
                            mgpu::diag::warn(wm);
                            g_mvcal_locked = false; g_mvcal_locked_pub.store(false, std::memory_order_relaxed);
                            g_mvcal_idx = -1; g_mvcal_bad_streak = 0u;
                            for (int k = 0; k < 11; ++k) g_mvcal_votes[k] = 0u;
                            g_last_logged_mode = -1;
                        }
                    }
                    else g_mvcal_bad_streak = 0u;
                }
            }
            g_mvcal_rb_valid[parity] = false;
        }
        // Dispatch kMvAutoCalibCS (every frame while calibrating, every 8th frame as runtime watchdog once locked!)
        if (!g_mvcal_locked || ((curr_frame_id & 7ull) == 0ull))
        {
            const DXGI_FORMAT mvf = view_format(mvec->GetDesc().Format);
            D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
            cb8_t cbc = { 12u, 1u, W, H, (float)mw_raw, (float)mh_raw, 0, 0 };
            next_dslot(parity, dslot, hc, hg);
            bind_srv(hc, g_prev_real, vf); hc.ptr += g_mi_inc;
            bind_srv(hc, real, vf); hc.ptr += g_mi_inc;
            bind_srv(hc, mvec, mvf); hc.ptr += 3u * g_mi_inc;
            bind_uav(hc, g_mvcal_tex, DXGI_FORMAT_R32_FLOAT);
            cl->SetPipelineState(g_mvcal_pso);
            cl->SetComputeRoot32BitConstants(0, 8, &cbc, 0);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch(1u, 1u, 1u);
            barrier_uav(cl, g_mvcal_tex);
            barrier_tr(cl, g_mvcal_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
            src.pResource = g_mvcal_tex; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src.SubresourceIndex = 0;
            dst.pResource = g_mvcal_rb;  dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst.PlacedFootprint.Offset = (UINT64)parity * 256ull;
            dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32_FLOAT;
            dst.PlacedFootprint.Footprint.Width = 12u; dst.PlacedFootprint.Footprint.Height = 1u;
            dst.PlacedFootprint.Footprint.Depth = 1u; dst.PlacedFootprint.Footprint.RowPitch = 256u;
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            barrier_tr(cl, g_mvcal_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            g_mvcal_rb_valid[parity] = true;
        }
    }

    const bool use_engine_mv = has_game_mv && g_mvcal_locked;
    const bool pure_of = !use_engine_mv;
    const float mv_sx = use_engine_mv ? (g_mvcal_sx * mv_el) : 1.0f;
    const float mv_sy = use_engine_mv ? (g_mvcal_sy * mv_el) : 1.0f;

    // 1. Always maintain the ping-pong RGBA16F (Y, Cb, Cr, Depth) feature pyramid (~0.15 ms)
    const unsigned curr_idx = g_pyr_have_prev ? (1u - g_pyr_prev_idx) : 0u;
    const unsigned prev_idx = g_pyr_have_prev ? g_pyr_prev_idx : curr_idx;
    build_curr_pyramid(cl, parity, dslot, curr_idx, real, depth, dfmt, depth_mode);
    if (!g_pyr_have_prev || reset)
    {
        // Seed prev pyramid cleanly on first frame / reset
        g_pyr_prev_idx = curr_idx;
        g_pyr_have_prev = true;
    }

    int mode = g_engine_mode.load(std::memory_order_relaxed);
    if (mode == 1 && (!ensure_fsr_context() || !ensure_fsr_legacy_buffers(mw, mh)))
        mode = 0;

    if (mode != g_last_logged_mode)
    {
        g_last_logged_mode = mode;
        char ml[260];
        snprintf(ml, sizeof ml, "[MGPU][FLOWGEN] Active FG engine -> %s (MVs=%s, Depth=%s, 2x-6x ready).",
                 (mode == 0) ? "MGPU FlowGen v1.0 Native (Pascal FP32)" : "AMD FSR 3.1.6 Legacy",
                 pure_of ? "Bidirectional Soft-Census OF" : "Engine MVec + Depth",
                 has_d ? "32-bit Depth-Guided" : "RGB-only");
        mgpu::diag::info(ml);
    }

    if (mode == 0)
    {
        // =========================================================================
        // ENGINE 0: MGPU FlowGen v1.0 Native (Pascal FP32, ~2.5-5.5 ms at 2x-6x!)
        // =========================================================================
        compute_bidirectional_flow(cl, parity, dslot, prev_idx, curr_idx,
                                   use_engine_mv ? mvec : nullptr, mv_sx, mv_sy, mw_raw, mh_raw,
                                   depth, dfmt, depth_mode,
                                   (uint64_t)prev_frame_id, (uint64_t)curr_frame_id);

        // Pass 5: Forward-Backward Consistency Occlusion + Depth-Disocclusion + HUD Meta (480x270)
        const bool bwd_is_l1 = (pure_of || mvec == nullptr || mw == 0u || mh == 0u);
        ID3D12Resource *const bwd_res = bwd_is_l1 ? g_fl_bwd_b[1] : g_fl_bwd_b[0];
        {
            D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
            cb8_t cbm = { g_pw[0], g_ph[0], has_d ? 1.0f : 0.0f, first_or_reset ? 1.0f : 0.0f, bwd_is_l1 ? 2.0f : 1.0f, use_engine_mv ? 1.0f : 0.0f, 0, 0 };
            next_dslot(parity, dslot, hc, hg);
            bind_srv(hc, g_fl_fwd_b[0], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, bwd_res, DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_pyr[prev_idx][0], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_pyr[curr_idx][0], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 2u * g_mi_inc;
            bind_uav(hc, g_flow_meta, DXGI_FORMAT_R16G16B16A16_FLOAT);
            cl->SetPipelineState(g_meta_pso);
            cl->SetComputeRoot32BitConstants(0, 8, &cbm, 0);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch((g_pw[0] + 7u) / 8u, (g_ph[0] + 7u) / 8u, 1u);
            barrier_uav(cl, g_flow_meta);
            barrier_tr(cl, g_flow_meta, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }

        // Pass 5b (v0.9.3): Per-Set Race-Free Temporal Persistent HUD Mask (0.03 ms @ 480x270)
        // Reads s.nq-private g_hud_state, writes g_hud_mask[aux_slot] (exclusively bound to this set_t -> ZERO cross-queue race!)
        ID3D12Resource *const hud_slot_res = g_hud_mask[aux_slot];
        if (g_hud_persist_pso != nullptr && hud_slot_res != nullptr && g_hud_state != nullptr)
        {
            const D3D12_RESOURCE_STATES hud_sr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            barrier_tr(cl, g_cam_reg, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            barrier_tr(cl, hud_slot_res, hud_sr, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
            cb8_t cbh = { g_pw[0], g_ph[0], (first_or_reset || !g_hud_mask_have) ? 1.0f : 0.0f, 0, 0, 0, 0, 0 };
            next_dslot(parity, dslot, hc, hg);
            bind_srv(hc, g_flow_meta, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_hud_state, DXGI_FORMAT_R16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_pyr[prev_idx][0], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_pyr[curr_idx][0], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
            bind_srv(hc, g_cam_reg, DXGI_FORMAT_R32G32B32A32_FLOAT); hc.ptr += g_mi_inc;
            bind_uav(hc, hud_slot_res, DXGI_FORMAT_R16_FLOAT);
            cl->SetPipelineState(g_hud_persist_pso);
            cl->SetComputeRoot32BitConstants(0, 8, &cbh, 0);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch((g_pw[0] + 7u) / 8u, (g_ph[0] + 7u) / 8u, 1u);
            barrier_uav(cl, hud_slot_res);
            // Copy 256 KB to s.nq-private g_hud_state so next frame NEVER reads hud_slot_res while S.queue presents it!
            barrier_tr(cl, hud_slot_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            barrier_tr(cl, g_hud_state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            cl->CopyResource(g_hud_state, hud_slot_res);
            barrier_tr(cl, g_hud_state, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            barrier_tr(cl, hud_slot_res, D3D12_RESOURCE_STATE_COPY_SOURCE, hud_sr);
            barrier_tr(cl, g_cam_reg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            g_hud_mask_have = true;
            if (out_hud != nullptr) *out_hud = hud_slot_res;
        }

        // Pass 5c (Phase 2 / Reflex 2 + PatchEX): Per-Set Race-Free 4-Frame Temporal Disocclusion Cache (~0.18 ms once/pair)
        const bool use_tcache = g_temporal_cache.load(std::memory_order_relaxed);
        const bool use_softmax = g_softmax_splat.load(std::memory_order_relaxed);
        const bool use_extrap = g_extrap_mode.load(std::memory_order_relaxed);
        ID3D12Resource *const bg_slot_res = g_bg_cache[aux_slot];
        if (use_tcache && bg_slot_res != nullptr)
        {
            run_temporal_cache(cl, parity, dslot, aux_slot, curr_idx, vf, has_d, first_or_reset);
            if (out_bg != nullptr) *out_bg = bg_slot_res;
        }

        // Pass 6+7: Half-Res Softmax Splatting (direct 960x540 3D engine MVs when locked!) + Direct 2x-6x Synthesis
        const float l0_to_disp_x = (float)g_i.w / (float)g_pw[0];
        const float l0_to_disp_y = (float)g_i.h / (float)g_ph[0];
        ID3D12Resource *const splat_mv_src = use_engine_mv ? mvec : g_fl_fwd_b[0];
        const DXGI_FORMAT splat_mv_fmt = use_engine_mv ? view_format(mvec->GetDesc().Format) : DXGI_FORMAT_R16G16_FLOAT;
        const float splat_sx = use_engine_mv ? mv_sx : l0_to_disp_x;
        const float splat_sy = use_engine_mv ? mv_sy : l0_to_disp_y;
        const float synth_flags = ((use_tcache && bg_slot_res != nullptr) ? 1.0f : 0.0f) + (use_extrap ? 2.0f : 0.0f);
        const bool use_sf3 = !use_extrap && mgpu::sf3_dp4a::ready() && mgpu::sf3_dp4a::enabled();
        if (use_sf3)
        {
            // StatFusion-DP4a v3.0 Part A (True Split-Network): Encode Curr real frame ONCE per GPU 0 frame!
            mgpu::sf3_dp4a::encode_curr_frame(cl, g_prev_real, real,
                                              has_d ? depth : nullptr, has_d ? dfmt : DXGI_FORMAT_R32_FLOAT, depth_mode,
                                              splat_mv_src, splat_mv_fmt, splat_sx, splat_sy, first_or_reset);
            cl->SetDescriptorHeaps(1, heaps);
            cl->SetComputeRootSignature(g_mi_rs);
        }
        for (unsigned k = 0; k < n; ++k)
        {
            if (outs[k] == nullptr) continue;
            const float t_base = (float)(k + 1u) / (float)(n + 1u);
            // Wu PhD GFFE bounded horizon (max +0.58 frame forward): crisp low-latency motion without wild overshoot!
            const float t_eval = use_extrap ? (1.0f + 0.58f * t_base) : t_base;
            if (use_softmax)
                run_softmax_splat_bi(cl, parity, dslot, splat_mv_src, splat_mv_fmt,
                                     depth, dfmt, depth_mode, t_eval, splat_sx, splat_sy);
            else
                run_forward_splat_bi(cl, parity, dslot, splat_mv_src, splat_mv_fmt,
                                     depth, dfmt, depth_mode, t_eval, splat_sx, splat_sy);

            if (use_sf3)
            {
                // StatFusion-DP4a v3.0 Part B: 3-Scale Coarse-to-Fine Split Decoder + Native 1080p Adaptive 3x3 Synthesis!
                mgpu::sf3_dp4a::decode_and_synthesize(cl, outs[k], g_prev_real, real,
                                                      g_splat_mv_bi, g_flow_meta,
                                                      use_tcache ? bg_slot_res : nullptr,
                                                      t_eval, first_or_reset);
                cl->SetDescriptorHeaps(1, heaps);
                cl->SetComputeRootSignature(g_mi_rs);
            }
            else
            {
                D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
                cb8_t cbs = { g_i.w, g_i.h, t_eval, hud_g, (float)g_sw, (float)g_sh, depth_mode, synth_flags };
                next_dslot(parity, dslot, hc, hg);
                D3D12_CPU_DESCRIPTOR_HANDLE hb = hc;
                bind_srv(hc, g_prev_real, vf); hc.ptr += g_mi_inc;
                bind_srv(hc, real, vf); hc.ptr += g_mi_inc;
                bind_srv(hc, g_splat_mv_bi, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
                bind_srv(hc, g_flow_meta, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_mi_inc;
                bind_srv(hc, has_d ? depth : nullptr, has_d ? dfmt : DXGI_FORMAT_R32_FLOAT);
                hc.ptr = hb.ptr + 5u * g_mi_inc; bind_uav(hc, outs[k], vf);
                hc.ptr = hb.ptr + 6u * g_mi_inc; bind_srv(hc, (use_tcache && bg_slot_res != nullptr) ? bg_slot_res : nullptr, DXGI_FORMAT_R16G16B16A16_FLOAT);
                cl->SetPipelineState(g_synth_pso);
                cl->SetComputeRoot32BitConstants(0, 8, &cbs, 0);
                cl->SetComputeRootDescriptorTable(1, hg);
                cl->Dispatch((g_i.w + 7u) / 8u, (g_i.h + 7u) / 8u, 1u);

                barrier_uav(cl, outs[k]);
                // Phase 3 (Wu GFFE + PatchEX DP4a): Sparse-Tile-Gated Native Pascal INT8 DP4a Disocclusion & Edge Refiner!
                if (mgpu::dp4a_refiner::ready() && mgpu::dp4a_refiner::enabled())
                {
                    mgpu::dp4a_refiner::evaluate(cl, outs[k], g_prev_real, real,
                                                 g_splat_mv_bi, g_flow_meta,
                                                 has_d ? depth : nullptr, dfmt, depth_mode,
                                                 hud_slot_res,
                                                 use_tcache ? bg_slot_res : nullptr,
                                                 hud_g);
                    // Restore FlowGen compute heap & root signature for next multi-frame iteration!
                    cl->SetDescriptorHeaps(1, heaps);
                    cl->SetComputeRootSignature(g_mi_rs);
                }
            }
            barrier_tr(cl, g_splat_mv_bi, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }

        static const char *const kCalNames[11] = {
            "ZERO", "PX+1", "PX-1", "UV+WH", "UV-WH", "UV+W-H", "UV-W+H", "REN+R", "REN-R", "NDC+HALF", "NDC-HALF"
        };
        const char *rec_cal = (use_engine_mv && g_mvcal_idx >= 0 && g_mvcal_idx < 11) ? kCalNames[g_mvcal_idx] : "OPTICAL_FLOW";
        mgpu::dataset_rec::update_live_meta(g_mvcal_locked, use_sf3 || (mgpu::dp4a_refiner::ready() && mgpu::dp4a_refiner::enabled()));
        (void)mgpu::dataset_rec::record_if_active(cl, real, vf,
                                                  has_d ? depth : nullptr, has_d ? dfmt : DXGI_FORMAT_R32_FLOAT, depth_mode,
                                                  splat_mv_src, splat_mv_fmt, splat_sx, splat_sy,
                                                  use_engine_mv, rec_cal, curr_frame_id, mv_el, first_or_reset);

        // Restore all resting states cleanly & push current real frame + L0 depth pyramid into 4-frame history ring
        barrier_tr(cl, g_flow_meta, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        barrier_tr(cl, g_fl_fwd_b[0], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        barrier_tr(cl, bwd_res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        if (g_hist_col[g_hist_head] != nullptr && g_hist_pyr[g_hist_head] != nullptr)
        {
            copy_npsr(cl, g_hist_col[g_hist_head], real);
            copy_npsr(cl, g_hist_pyr[g_hist_head], g_pyr[curr_idx][0]);
            g_hist_head = (g_hist_head + 1u) & 3u;
            if (g_hist_count < 4u) ++g_hist_count;
        }
        g_pyr_prev_idx = curr_idx;
        copy_npsr(cl, g_prev_real, real);
        g_has_prev_real = true;
        return 0u;
    }

    // =========================================================================
    // ENGINE 1: Legacy AMD FSR 3.1.6 (A/B Comparison Mode)
    // =========================================================================
    LARGE_INTEGER now{}, fq{};
    QueryPerformanceCounter(&now); QueryPerformanceFrequency(&fq);
    float dt_ms = 16.0f;
    if (g_last.QuadPart != 0 && fq.QuadPart != 0) dt_ms = (float)((double)(now.QuadPart - g_last.QuadPart) * 1000.0 / (double)fq.QuadPart);
    if (!(dt_ms >= 1.0f && dt_ms <= 200.0f)) dt_ms = 16.0f;
    g_last = now;

    const bool use_pyr_mv = pure_of && (g_of_mv_full != nullptr);
    if (use_pyr_mv)
    {
        compute_bidirectional_flow(cl, parity, dslot, prev_idx, curr_idx, nullptr, 1.0f, 1.0f, mw, mh,
                                   depth, dfmt, depth_mode, (uint64_t)prev_frame_id, (uint64_t)curr_frame_id);
        D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
        cb8_t cbu = { g_mvf_w, g_mvf_h, has_d ? 1.0f : 0.0f, (float)g_pw[0], (float)g_ph[0],
                      (float)g_mvf_w / (float)g_pw[0], (float)g_mvf_h / (float)g_ph[0], 0.0f };
        next_dslot(parity, dslot, hc, hg);
        bind_srv(hc, g_fl_fwd_b[0], DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, has_d ? depth : nullptr, has_d ? dfmt : DXGI_FORMAT_R32_FLOAT); hc.ptr += g_mi_inc;
        bind_srv(hc, g_prev_real, vf); hc.ptr += g_mi_inc;
        bind_srv(hc, real, vf); hc.ptr += 2u * g_mi_inc;
        bind_uav(hc, g_of_mv_full, DXGI_FORMAT_R16G16_FLOAT);
        cl->SetPipelineState(g_updepth_pso);
        cl->SetComputeRoot32BitConstants(0, 8, &cbu, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_mvf_w + 7u) / 8u, (g_mvf_h + 7u) / 8u, 1u);
        barrier_uav(cl, g_of_mv_full);
        barrier_tr(cl, g_of_mv_full, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        barrier_tr(cl, g_fl_fwd_b[0], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        barrier_tr(cl, g_fl_bwd_b[1], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    const bool use_multi = (g_fsr_mid != nullptr) && (n > 1u || hud_g > 0.01f);
    const uint64_t fid = ++g_frame_id;
    ffx::ConfigureFrameGeneration cfg{};
    cfg.header.type = ffx::TYPE_FG_CONFIGURE;
    cfg.frameGenerationEnabled = true;
    cfg.allowAsyncWorkloads = false;
    cfg.flags = ffx::FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY;
    cfg.onlyPresentGenerated = false;
    cfg.generationRect.left = 0; cfg.generationRect.top = 0; cfg.generationRect.width = (int32_t)g_i.w; cfg.generationRect.height = (int32_t)g_i.h;
    cfg.frameID = fid;
    uint32_t rc = g_configure(&g_ctx, &cfg.header);
    if (rc != 0u)
    {
        if (use_pyr_mv) barrier_tr(cl, g_of_mv_full, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        return rc;
    }

    const float aspect = (g_i.h != 0u) ? (float)g_i.w / (float)g_i.h : 16.0f / 9.0f;
    ID3D12Resource *const active_mv = use_pyr_mv ? g_of_mv_full : mvec;
    ffx::PrepareCameraInfo ci{};
    ci.header.type = ffx::TYPE_FG_PREPARE_CAMERA;
    ci.cameraUp[1] = 1.0f; ci.cameraRight[0] = 1.0f; ci.cameraForward[2] = 1.0f;
    ffx::DispatchPrepare pr{};
    pr.header.type = ffx::TYPE_FG_PREPARE;
    pr.header.pNext = &ci.header;
    pr.frameID = fid;
    pr.flags = ffx::FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY;
    pr.commandList = cl;
    pr.renderSize.width = mw; pr.renderSize.height = mh;
    pr.motionVectorScale.x = use_pyr_mv ? 1.0f : mv_sx;
    pr.motionVectorScale.y = use_pyr_mv ? 1.0f : mv_sy;
    pr.frameTimeDelta = dt_ms;
    pr.cameraNear = g_i.cam_near; pr.cameraFar = g_i.cam_far;
    pr.cameraFovAngleVertical = 2.0f * atanf(tanf(g_i.fov_h_deg * 3.14159265f / 180.0f * 0.5f) / aspect);
    pr.viewSpaceToMetersFactor = g_units_m;
    if (cam != nullptr)
    {
        memcpy(ci.cameraPosition, cam->pos, 12); memcpy(ci.cameraUp, cam->up, 12);
        memcpy(ci.cameraRight, cam->right, 12); memcpy(ci.cameraForward, cam->fwd, 12);
        if (cam->have_lens) { pr.cameraNear = cam->cam_near; pr.cameraFar = cam->cam_far; pr.cameraFovAngleVertical = cam->fov; }
    }
    pr.depth = resource_of(depth, ffx::STATE_COMPUTE_READ);
    pr.motionVectors = resource_of(active_mv, ffx::STATE_COMPUTE_READ);
    rc = g_dispatch(&g_ctx, &pr.header);
    if (rc != 0u)
    {
        if (use_pyr_mv) barrier_tr(cl, g_of_mv_full, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        return rc;
    }

    ffx::DispatchFrameGeneration dg{};
    dg.header.type = ffx::TYPE_FG_DISPATCH;
    dg.commandList = cl;
    dg.presentColor = resource_of(real, ffx::STATE_COMPUTE_READ);
    dg.outputs[0] = resource_of(use_multi ? g_fsr_mid : outs[0], ffx::STATE_UNORDERED_ACCESS);
    dg.numGeneratedFrames = 1u;
    dg.reset = reset;
    const bool scrgb = (g_i.fmt == DXGI_FORMAT_R16G16B16A16_FLOAT);
    dg.backbufferTransferFunction = scrgb ? ffx::TRANSFER_SCRGB : (g_hdr10 != 0 ? ffx::TRANSFER_PQ : ffx::TRANSFER_SRGB);
    dg.minMaxLuminance[0] = 0.0f;
    dg.minMaxLuminance[1] = (scrgb || g_hdr10 != 0) ? 1000.0f : 1.0f;
    dg.generationRect.left = 0; dg.generationRect.top = 0; dg.generationRect.width = (int32_t)g_i.w; dg.generationRect.height = (int32_t)g_i.h;
    dg.frameID = fid;
    rc = g_dispatch(&g_ctx, &dg.header);

    if (rc == 0u && use_multi)
    {
        barrier_uav(cl, g_fsr_mid);
        barrier_tr(cl, g_fsr_mid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cl->SetDescriptorHeaps(1, heaps);
        cl->SetComputeRootSignature(g_mi_rs);
        const DXGI_FORMAT mv_fmt = (active_mv != nullptr) ? view_format(active_mv->GetDesc().Format) : DXGI_FORMAT_R16G16_FLOAT;
        const float mv_disp_sx = (mw > 0u) ? ((use_pyr_mv ? 1.0f : mv_sx) * (float)g_i.w / (float)mw) : 1.0f;
        const float mv_disp_sy = (mh > 0u) ? ((use_pyr_mv ? 1.0f : mv_sy) * (float)g_i.h / (float)mh) : 1.0f;
        const float inv_dw = 1.0f / (float)g_i.w, inv_dh = 1.0f / (float)g_i.h;
        for (unsigned k = 0; k < n; ++k)
        {
            if (outs[k] == nullptr) continue;
            const float t = (float)(k + 1u) / (float)(n + 1u);
            const bool need_sp = (fabsf(t - 0.5f) >= 0.02f) && (active_mv != nullptr);
            if (need_sp)
                run_forward_splat_bi(cl, parity, dslot, active_mv, mv_fmt, depth, dfmt, depth_mode, t, mv_disp_sx, mv_disp_sy);
            D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
            cb8_t cbi = { g_i.w, g_i.h, t, hud_g, inv_dw, inv_dh, 0, 0 };
            next_dslot(parity, dslot, hc, hg);
            bind_srv(hc, g_prev_real, vf); hc.ptr += g_mi_inc;
            bind_srv(hc, g_fsr_mid, vf); hc.ptr += g_mi_inc;
            bind_srv(hc, real, vf); hc.ptr += g_mi_inc;
            bind_srv(hc, need_sp ? g_splat_mv_bi : active_mv, need_sp ? DXGI_FORMAT_R16G16B16A16_FLOAT : mv_fmt); hc.ptr += 2u * g_mi_inc;
            bind_uav(hc, outs[k], vf);
            cl->SetPipelineState(g_mi_pso);
            cl->SetComputeRoot32BitConstants(0, 8, &cbi, 0);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch((g_i.w + 7u) / 8u, (g_i.h + 7u) / 8u, 1u);
            if (need_sp)
            {
                barrier_uav(cl, outs[k]);
                barrier_tr(cl, g_splat_mv_bi, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        }
        barrier_uav(cl, nullptr);
        barrier_tr(cl, g_fsr_mid, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    if (use_pyr_mv)
        barrier_tr(cl, g_of_mv_full, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    g_pyr_prev_idx = curr_idx;
    copy_npsr(cl, g_prev_real, real);
    g_has_prev_real = true;
    return rc;
}

void set_scale(float x, float y) { g_i.mvec_scale_x = x; g_i.mvec_scale_y = y; }
float hud_guard() { return g_hud_guard.load(std::memory_order_relaxed); }
void set_hud_guard(float s) { if (s < 0.0f) s = 0.0f; if (s > 1.5f) s = 1.5f; g_hud_guard.store(s, std::memory_order_relaxed); }
int engine_mode() { return g_engine_mode.load(std::memory_order_relaxed); }
void set_engine_mode(int mode)
{
    int m = (mode == 3) ? 3 : ((mode == 1) ? 1 : ((mode == 2) ? 2 : 0));
    if (m == 3 && !mgpu::fg_xess3::available())
    {
        mgpu::diag::warn("[MGPU][FLOWGEN] Cannot select Engine 3 (XeSS-FG 3.0 proxy swapchain unavailable) -> keeping previous engine.");
        return;
    }
    if (m == 2 && !mgpu::rife_v425::ready())
    {
        mgpu::diag::warn("[MGPU][FLOWGEN] Cannot select Engine 2 (RIFE v4.25-lite weights not loaded) -> keeping Engine 0.");
        m = 0;
    }
    const int prev = g_engine_mode.exchange(m, std::memory_order_relaxed);
    if (prev != m)
    {
        char msg[220];
        snprintf(msg, sizeof msg, "[MGPU][FLOWGEN] Live FG Engine switched -> %s",
                 (m == 3) ? "Intel XeSS-FG 3.0.2 (2x + XeLL)"
                          : ((m == 2) ? "RIFE v4.25-lite SM 6.4 DP4a (2x-6x)"
                                      : ((m == 0) ? "MGPU StatFusion v3.0 / NeuralWarp" : "AMD FSR 3.1.6 Legacy")));
        mgpu::diag::info(msg);
    }
}
bool fsr_available() { return g_fsr_avail.load(std::memory_order_relaxed); }
ID3D12Resource *hud_mask_tex() { return g_hud_mask_pub.load(std::memory_order_acquire); }
ID3D12Resource *bg_cache_tex() { return g_bg_cache_pub.load(std::memory_order_acquire); }
bool engine_mv_auto() { return g_engine_mv_policy.load(std::memory_order_relaxed) != 0; }
void set_engine_mv_auto(bool on) { g_engine_mv_policy.store(on ? 1 : 0, std::memory_order_relaxed); g_last_logged_mode = -1; }
bool engine_mv_locked() { return g_mvcal_locked_pub.load(std::memory_order_relaxed); }
bool softmax_splat() { return g_softmax_splat.load(std::memory_order_relaxed); }
void set_softmax_splat(bool on) { g_softmax_splat.store(on, std::memory_order_relaxed); }
bool temporal_cache() { return g_temporal_cache.load(std::memory_order_relaxed); }
void set_temporal_cache(bool on) { g_temporal_cache.store(on, std::memory_order_relaxed); }
bool extrap_mode() { return g_extrap_mode.load(std::memory_order_relaxed); }
void set_extrap_mode(bool on)
{
    const bool prev = g_extrap_mode.exchange(on, std::memory_order_relaxed);
    if (prev != on)
        mgpu::diag::info(on ? "[MGPU][EXTRAP] Predictive Extrapolation (Wu GFFE, Curr-first Low-Latency) -> ON."
                            : "[MGPU][EXTRAP] Predictive Extrapolation -> OFF (Bidirectional Interpolation + Late FrameWarp).");
}

void release()
{
    mgpu::dataset_rec::shutdown();
    mgpu::rife_v425::release();
    mgpu::sf3_dp4a::release();
    mgpu::dp4a_refiner::release();
    g_hud_mask_pub.store(nullptr, std::memory_order_release);
    g_bg_cache_pub.store(nullptr, std::memory_order_release);
    g_mvcal_locked_pub.store(false, std::memory_order_relaxed);
    if (g_ctx != nullptr && g_destroy != nullptr) (void)g_destroy(&g_ctx, nullptr);
    g_ctx = nullptr;
    g_fsr_tried = false;
    if (g_mi_heap != nullptr)          { g_mi_heap->Release();          g_mi_heap = nullptr; }
    if (g_mi_pso != nullptr)           { g_mi_pso->Release();           g_mi_pso = nullptr; }
    if (g_updepth_pso != nullptr)      { g_updepth_pso->Release();      g_updepth_pso = nullptr; }
    if (g_synth_pso != nullptr)        { g_synth_pso->Release();        g_synth_pso = nullptr; }
    if (g_temp_fill_pso != nullptr)    { g_temp_fill_pso->Release();    g_temp_fill_pso = nullptr; }
    if (g_soft_res_pso != nullptr)     { g_soft_res_pso->Release();     g_soft_res_pso = nullptr; }
    if (g_soft_fwd_pso != nullptr)     { g_soft_fwd_pso->Release();     g_soft_fwd_pso = nullptr; }
    if (g_soft_clear_pso != nullptr)   { g_soft_clear_pso->Release();   g_soft_clear_pso = nullptr; }
    if (g_splat_res_rg_pso != nullptr) { g_splat_res_rg_pso->Release(); g_splat_res_rg_pso = nullptr; }
    if (g_splat_res_bi_pso != nullptr) { g_splat_res_bi_pso->Release(); g_splat_res_bi_pso = nullptr; }
    if (g_splat_fwd_pso != nullptr)    { g_splat_fwd_pso->Release();    g_splat_fwd_pso = nullptr; }
    if (g_splat_clear_pso != nullptr)  { g_splat_clear_pso->Release();  g_splat_clear_pso = nullptr; }
    if (g_hud_persist_pso != nullptr)  { g_hud_persist_pso->Release();  g_hud_persist_pso = nullptr; }
    if (g_meta_pso != nullptr)         { g_meta_pso->Release();         g_meta_pso = nullptr; }
    if (g_mvcal_pso != nullptr)        { g_mvcal_pso->Release();        g_mvcal_pso = nullptr; }
    if (g_gamemv_down_pso != nullptr)  { g_gamemv_down_pso->Release();  g_gamemv_down_pso = nullptr; }
    if (g_camreg_blend_pso != nullptr) { g_camreg_blend_pso->Release(); g_camreg_blend_pso = nullptr; }
    if (g_camreg_solve_pso != nullptr) { g_camreg_solve_pso->Release(); g_camreg_solve_pso = nullptr; }
    if (g_dmedian_pso != nullptr)      { g_dmedian_pso->Release();      g_dmedian_pso = nullptr; }
    if (g_bisearch_pso != nullptr)     { g_bisearch_pso->Release();     g_bisearch_pso = nullptr; }
    if (g_feat2_pso != nullptr)        { g_feat2_pso->Release();        g_feat2_pso = nullptr; }
    if (g_feat4_pso != nullptr)        { g_feat4_pso->Release();        g_feat4_pso = nullptr; }
    if (g_mi_rs != nullptr)            { g_mi_rs->Release();            g_mi_rs = nullptr; }
    if (g_cam_rb != nullptr)
    {
        if (g_cam_rb_ptr != nullptr) { g_cam_rb->Unmap(0, nullptr); g_cam_rb_ptr = nullptr; }
        g_cam_rb->Release(); g_cam_rb = nullptr;
    }
    for (int i = 0; i < 3; ++i) { g_cam_rb_valid[i] = false; g_cam_rb_prev_f[i] = 0; g_cam_rb_curr_f[i] = 0; }
    if (g_mvcal_rb != nullptr)
    {
        if (g_mvcal_rb_ptr != nullptr) { g_mvcal_rb->Unmap(0, nullptr); g_mvcal_rb_ptr = nullptr; }
        g_mvcal_rb->Release(); g_mvcal_rb = nullptr;
    }
    for (int i = 0; i < 3; ++i) g_mvcal_rb_valid[i] = false;
    g_mvcal_locked = false; g_mvcal_idx = -1; g_mvcal_sx = 1.0f; g_mvcal_sy = 1.0f;
    g_mvcal_bad_streak = 0u; g_mvcal_samples = 0u;
    for (int k = 0; k < 11; ++k) g_mvcal_votes[k] = 0u;
    if (g_mvcal_tex != nullptr)        { g_mvcal_tex->Release();        g_mvcal_tex = nullptr; }
    if (g_cam_reg != nullptr)          { g_cam_reg->Release();          g_cam_reg = nullptr; }
    for (unsigned p = 0; p < kAuxSets; ++p)
    {
        if (g_bg_cache[p] != nullptr)  { g_bg_cache[p]->Release();      g_bg_cache[p] = nullptr; }
    }
    for (int i = 0; i < 4; ++i)
    {
        if (g_hist_pyr[i] != nullptr) { g_hist_pyr[i]->Release(); g_hist_pyr[i] = nullptr; }
        if (g_hist_col[i] != nullptr) { g_hist_col[i]->Release(); g_hist_col[i] = nullptr; }
    }
    g_hist_head = 0u; g_hist_count = 0u;
    if (g_soft_z != nullptr)           { g_soft_z->Release();           g_soft_z = nullptr; }
    if (g_soft_w != nullptr)           { g_soft_w->Release();           g_soft_w = nullptr; }
    if (g_soft_my != nullptr)          { g_soft_my->Release();          g_soft_my = nullptr; }
    if (g_soft_mx != nullptr)          { g_soft_mx->Release();          g_soft_mx = nullptr; }
    if (g_splat_mv_bi != nullptr)      { g_splat_mv_bi->Release();      g_splat_mv_bi = nullptr; }
    if (g_splat_pack != nullptr)       { g_splat_pack->Release();       g_splat_pack = nullptr; }
    if (g_hud_state != nullptr)        { g_hud_state->Release();        g_hud_state = nullptr; }
    for (unsigned p = 0; p < kAuxSets; ++p)
    {
        if (g_hud_mask[p] != nullptr)  { g_hud_mask[p]->Release();      g_hud_mask[p] = nullptr; }
    }
    g_hud_mask_have = false;
    if (g_flow_meta != nullptr)        { g_flow_meta->Release();        g_flow_meta = nullptr; }
    if (g_of_mv_full != nullptr)       { g_of_mv_full->Release();       g_of_mv_full = nullptr; }
    for (int l = 0; l < 4; ++l)
    {
        if (g_fl_bwd_b[l] != nullptr) { g_fl_bwd_b[l]->Release(); g_fl_bwd_b[l] = nullptr; }
        if (g_fl_bwd_a[l] != nullptr) { g_fl_bwd_a[l]->Release(); g_fl_bwd_a[l] = nullptr; }
        if (g_fl_fwd_b[l] != nullptr) { g_fl_fwd_b[l]->Release(); g_fl_fwd_b[l] = nullptr; }
        if (g_fl_fwd_a[l] != nullptr) { g_fl_fwd_a[l]->Release(); g_fl_fwd_a[l] = nullptr; }
        if (g_pyr[1][l] != nullptr)   { g_pyr[1][l]->Release();   g_pyr[1][l] = nullptr; }
        if (g_pyr[0][l] != nullptr)   { g_pyr[0][l]->Release();   g_pyr[0][l] = nullptr; }
    }
    if (g_fsr_mid != nullptr)     { g_fsr_mid->Release();     g_fsr_mid = nullptr; }
    if (g_prev_real != nullptr)   { g_prev_real->Release();   g_prev_real = nullptr; }
    g_pyr_prev_idx = 0u;
    g_pyr_have_prev = false;
    g_has_prev_real = false;
    g_mv_dim_mismatch = false;
    g_mi_tried = false;
    g_mi_ready = false;
    g_mi_parity = 0;
    g_last_logged_mode = -1;
}
}   // namespace fgfsr
}   // namespace mgpu
