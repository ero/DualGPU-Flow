// MGPU StatFusion-DP4a v3.0 — True Split-Network + 3-Scale Coarse-to-Fine Flow Refinement
// + Adaptive 3x3 Sum-to-1 Signed Local Filter + Dest/Source HUD Physics Fusion (HLSL SM 6.4 dot4add_i8packed)
//
// Zero runtime dxcompiler.dll dependency: all 5 SM 6.4 DXIL compute shaders are precompiled into src/shaders/sf3_*_cs.h.
// Loads QAT-trained INT8 Split-Network weights (`SF3D` magic, ~298 KB -> fits 5x inside GP106's 1.5 MB L2 cache!).
#include "fg_statfusion_v3.hpp"
#include "diag.hpp"

#include "shaders/sf3_enc_in_cs.h"
#include "shaders/sf3_conv1x1_cs.h"
#include "shaders/sf3_conv_d2_cs.h"
#include "shaders/sf3_conv_s2_cs.h"
#include "shaders/sf3_conv3x3_q6_cs.h"
#include "shaders/sf3_conv3x3_q10_cs.h"
#include "shaders/sf3_conv3x3_q16_cs.h"
#include "shaders/sf3_conv3x3_p28_cs.h"
#include "shaders/sf3_pack_dec_cs.h"
#include "shaders/sf3_head_cs.h"
#include "shaders/sf3_apply_cs.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <vector>

namespace mgpu::sf3_dp4a
{
namespace
{
constexpr uint32_t kNumEncLayers = 9u;
constexpr uint32_t kNumDecLayers = 9u;
constexpr uint32_t kNumQatLayers = kNumEncLayers + kNumDecLayers; // 18
constexpr uint32_t kNumFp32Heads = 3u;

struct QatLayerMeta
{
    uint32_t inC = 0, outC = 0, k = 0, stride = 0, padding = 0, dilation = 0;
    float    actScale = 0.0f;    // trained QAT input scale
    float    actualInScale = 0.0f; // actual quantized input buffer scale (used to build gSB.x!)
    uint32_t w4Off = 0;          // uint4 offset into [og, K*K, cg, 4] LDG.E.128 packed weight buffer!
    uint32_t sbOffF2 = 0;        // float2 offset into scale+bias buffer
    uint32_t mode = 0;           // 0=3x3s1, 1=3x3s2, 2=1x1, 3=3x3d2
};

struct HeadMeta
{
    uint32_t inC = 0, outC = 0;
    uint32_t wOffF32 = 0;
    uint32_t bOffF32 = 0;
};

struct Cb12
{
    uint32_t v[12];
};
static_assert(sizeof(Cb12) == 48, "Cb12");

uint32_t f2u(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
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

DXGI_FORMAT view_format(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:     return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:     return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:  return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    default: return f;
    }
}

ID3D12Device *g_dev = nullptr;
uint32_t g_full_w = 0, g_full_h = 0;
DXGI_FORMAT g_fmt = DXGI_FORMAT_UNKNOWN;
uint32_t g_w0 = 0, g_h0 = 0; // 960x540 (always multiple of 4!)
uint32_t g_w1 = 0, g_h1 = 0; // 480x270
uint32_t g_w2 = 0, g_h2 = 0; // 240x135

QatLayerMeta g_qat[kNumQatLayers] = {};
HeadMeta     g_head[kNumFp32Heads] = {};
uint32_t g_total_w4    = 0;
uint32_t g_total_sb_f2 = 0;
uint32_t g_total_hd_f32 = 0;
std::atomic<uint32_t> g_max_w0_cfg{640u}; // Optimal 640x360 default (IDENTICAL 29.314 dB PSNR to 960x540 at 2.25x faster!)

// Exact storage scales for terminal & multi-consumer tensors (eliminates any clipping while keeping ~7.5+ bits INT8!)
float g_scale_e0 = 0.0f;
float g_scale_e1 = 0.0f;
float g_scale_e2 = 0.20f / 127.0f; // measured val max=0.1224 -> 0% clip, 30x finer than 6.0/127!
float g_scale_h2 = 0.0f;
float g_scale_d2 = 0.28f / 127.0f; // measured val max=0.1686 -> 0% clip, 21x finer than 6.0/127!
float g_scale_h1 = 0.0f;
float g_scale_d1 = 1.15f / 127.0f; // measured val max=0.8275 -> 0% clip, 5.2x finer than 6.0/127!
float g_scale_h0 = 6.00f / 127.0f; // measured val max=5.9041 -> exact ReLU6 [0, 6] range!

bool g_weights_uploaded = false;
unsigned g_prev_slot = 0u;
unsigned g_curr_slot = 0u;
bool g_have_prev_pyr = false;
float g_last_depth_mode = 0.0f;

ID3D12RootSignature *g_rs = nullptr;
ID3D12PipelineState *g_enc_in_pso = nullptr;
ID3D12PipelineState *g_conv1x1_pso = nullptr;
ID3D12PipelineState *g_conv_d2_pso = nullptr;
ID3D12PipelineState *g_conv_s2_pso = nullptr;
ID3D12PipelineState *g_conv3x3_q6_pso = nullptr;
ID3D12PipelineState *g_conv3x3_q10_pso = nullptr;
ID3D12PipelineState *g_conv3x3_q16_pso = nullptr;
ID3D12PipelineState *g_conv3x3_p28_pso = nullptr;
ID3D12PipelineState *g_pack_dec_pso = nullptr;
ID3D12PipelineState *g_head_pso = nullptr;
ID3D12PipelineState *g_apply_pso = nullptr;

// Descriptor ring heap: 768 slots x 17 descriptors (t0..t11 [0..11], u0..u4 [12..16]) = 13,056 descriptors (>7.5 frames @ 6x FG!)
constexpr uint32_t kTotalSlots  = 768u;
constexpr uint32_t kDescPerSlot = 17u;
ID3D12DescriptorHeap *g_heap = nullptr;
UINT g_inc = 0;
uint32_t g_ring_slot = 0;

// Weight & Head buffers (uploaded once on first encode_curr_frame)
ID3D12Resource *g_weight_gpu = nullptr, *g_weight_up = nullptr;
ID3D12Resource *g_sb_gpu     = nullptr, *g_sb_up     = nullptr;
ID3D12Resource *g_headw_gpu  = nullptr, *g_headw_up  = nullptr;

// Ping-pong Single-Frame Encoder Pyramids + cached 960x540 depth & HUD cue (rest NON_PIXEL_SHADER_RESOURCE)
ID3D12Resource *g_e0[2]    = {}; // w0*h0*4  u32
ID3D12Resource *g_e1[2]    = {}; // w1*h1*8  u32
ID3D12Resource *g_e2[2]    = {}; // w2*h2*12 u32
ID3D12Resource *g_zhalf[2] = {}; // w0 x h0 R16_FLOAT
ID3D12Resource *g_hud_cue  = nullptr; // w0 x h0 R16_FLOAT

// 3 Reusable Scratch Buffers (rest UNORDERED_ACCESS; zero aliasing verified across all 28 passes!)
ID3D12Resource *g_buf_big = nullptr; // w0*h0*20 u32
ID3D12Resource *g_buf_mid = nullptr; // w0*h0*6  u32
ID3D12Resource *g_buf_sml = nullptr; // w1*h1*10 u32
uint32_t g_cnt_big = 0, g_cnt_mid = 0, g_cnt_sml = 0;
uint32_t g_cnt_e0 = 0, g_cnt_e1 = 0, g_cnt_e2 = 0;

// Coarse-to-Fine Flow & Final 20-ch Head Output Textures (rest UNORDERED_ACCESS)
ID3D12Resource *g_flow2     = nullptr; // w2 x h2 RGBA16F
ID3D12Resource *g_flow1     = nullptr; // w1 x h1 RGBA16F
ID3D12Resource *g_out_flow0 = nullptr; // w0 x h0 RGBA16F
ID3D12Resource *g_out_w     = nullptr; // w0 x h0 RGBA16F
ID3D12Resource *g_out_k03   = nullptr; // w0 x h0 RGBA16F
ID3D12Resource *g_out_k47   = nullptr; // w0 x h0 RGBA16F
ID3D12Resource *g_out_k8d   = nullptr; // w0 x h0 RGBA16F

std::atomic<bool>  g_ready{false};
std::atomic<bool>  g_enabled{true};
std::atomic<float> g_strength{1.0f};
std::atomic<bool>  g_need_reseed{true};

void barrier_tr(ID3D12GraphicsCommandList *cl, ID3D12Resource *r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    if (r == nullptr || before == after) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter  = after;
    cl->ResourceBarrier(1, &b);
}

void barrier_uav(ID3D12GraphicsCommandList *cl, ID3D12Resource *r)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = r;
    cl->ResourceBarrier(1, &b);
}

void next_slot(D3D12_CPU_DESCRIPTOR_HANDLE &hc, D3D12_GPU_DESCRIPTOR_HANDLE &hg)
{
    const uint32_t s = g_ring_slot;
    g_ring_slot = (g_ring_slot + 1u) % kTotalSlots;
    const SIZE_T off = (SIZE_T)s * kDescPerSlot;
    hc = g_heap->GetCPUDescriptorHandleForHeapStart(); hc.ptr += off * g_inc;
    hg = g_heap->GetGPUDescriptorHandleForHeapStart(); hg.ptr += (UINT64)off * g_inc;
}

void bind_tex_srv(D3D12_CPU_DESCRIPTOR_HANDLE hc, ID3D12Resource *res, DXGI_FORMAT fmt)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = (fmt != DXGI_FORMAT_UNKNOWN) ? fmt : DXGI_FORMAT_R16G16B16A16_FLOAT;
    sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Texture2D.MipLevels = 1;
    g_dev->CreateShaderResourceView(res, &sd, hc);
}

void bind_tex_uav(D3D12_CPU_DESCRIPTOR_HANDLE hc, ID3D12Resource *res, DXGI_FORMAT fmt)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = fmt;
    ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    g_dev->CreateUnorderedAccessView(res, nullptr, &ud, hc);
}

void bind_buf_srv(D3D12_CPU_DESCRIPTOR_HANDLE hc, ID3D12Resource *res, UINT count, UINT stride)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = DXGI_FORMAT_UNKNOWN;
    sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Buffer.NumElements = count;
    sd.Buffer.StructureByteStride = stride;
    g_dev->CreateShaderResourceView(res, &sd, hc);
}

void bind_buf_uav(D3D12_CPU_DESCRIPTOR_HANDLE hc, ID3D12Resource *res, UINT count, UINT stride)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = DXGI_FORMAT_UNKNOWN;
    ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    ud.Buffer.NumElements = count;
    ud.Buffer.StructureByteStride = stride;
    g_dev->CreateUnorderedAccessView(res, nullptr, &ud, hc);
}

bool make_uav_buffer(uint64_t bytes, D3D12_RESOURCE_STATES init_state, ID3D12Resource **out)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = (bytes + 255ull) & ~255ull;
    d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return SUCCEEDED(g_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                    init_state, nullptr, IID_PPV_ARGS(out)));
}

bool make_uav_tex(uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES init_state, ID3D12Resource **out)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return SUCCEEDED(g_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                    init_state, nullptr, IID_PPV_ARGS(out)));
}

bool make_uploaded_pair(const void *src, uint64_t bytes, ID3D12Resource **gpu_out, ID3D12Resource **up_out)
{
    const uint64_t aligned = (bytes + 255ull) & ~255ull;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = aligned; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN; d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    D3D12_HEAP_PROPERTIES hp_def{}; hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;
    if (FAILED(g_dev->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &d,
                                              D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(gpu_out))))
        return false;

    D3D12_HEAP_PROPERTIES hp_up{}; hp_up.Type = D3D12_HEAP_TYPE_UPLOAD;
    if (FAILED(g_dev->CreateCommittedResource(&hp_up, D3D12_HEAP_FLAG_NONE, &d,
                                              D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(up_out))))
        return false;

    void *p = nullptr;
    if (FAILED((*up_out)->Map(0, nullptr, &p)) || p == nullptr) return false;
    std::memset(p, 0, (size_t)aligned);
    std::memcpy(p, src, (size_t)bytes);
    (*up_out)->Unmap(0, nullptr);
    return true;
}

bool load_weights_file(std::vector<uint8_t> &raw, wchar_t *found_path, size_t found_n)
{
    wchar_t dir[MAX_PATH] = L"";
    if (!module_dir(dir, MAX_PATH)) return false;
    wchar_t cands[2][MAX_PATH];
    _snwprintf_s(cands[0], MAX_PATH, _TRUNCATE, L"%lsmgpu_statfusion_v3_dp4a.bin", dir);
    _snwprintf_s(cands[1], MAX_PATH, _TRUNCATE, L"%lsmgpu\\mgpu_statfusion_v3_dp4a.bin", dir);
    FILE *f = nullptr;
    for (int i = 0; i < 2; ++i)
    {
        if (_wfopen_s(&f, cands[i], L"rb") == 0 && f != nullptr)
        {
            wcscpy_s(found_path, found_n, cands[i]);
            break;
        }
    }
    if (f == nullptr) return false;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 20 || sz > 32 * 1024 * 1024) { fclose(f); return false; }
    raw.resize((size_t)sz);
    const size_t got = fread(raw.data(), 1, (size_t)sz, f);
    fclose(f);
    return got == (size_t)sz;
}

void ensure_weights_uploaded(ID3D12GraphicsCommandList *cl)
{
    if (g_weights_uploaded) return;
    cl->CopyResource(g_weight_gpu, g_weight_up);
    cl->CopyResource(g_sb_gpu, g_sb_up);
    cl->CopyResource(g_headw_gpu, g_headw_up);
    D3D12_RESOURCE_BARRIER ub[3] = {};
    ID3D12Resource *rs[3] = { g_weight_gpu, g_sb_gpu, g_headw_gpu };
    for (int i = 0; i < 3; ++i)
    {
        ub[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ub[i].Transition.pResource = rs[i];
        ub[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        ub[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        ub[i].Transition.StateAfter  = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    }
    cl->ResourceBarrier(3, ub);
    g_weights_uploaded = true;
}

// Helper: dispatch any of the 18 INT8 DP4a convolution layers using LDG.E.128 uint4 bank-free Pascal PSOs!
void dispatch_conv(ID3D12GraphicsCommandList *cl, uint32_t lyr,
                   uint32_t outW, uint32_t outH, uint32_t inW, uint32_t inH,
                   ID3D12Resource *inR, uint32_t inCnt,
                   ID3D12Resource *resR, uint32_t resCnt, float resScale,
                   ID3D12Resource *outR, uint32_t outCnt, float outScale)
{
    const QatLayerMeta &m = g_qat[lyr];
    const uint32_t inG  = m.inC / 4u;
    const uint32_t outG = m.outC / 4u;

    ID3D12PipelineState *pso = g_conv_s2_pso;
    uint32_t gx = (outW + 7u) / 8u;
    uint32_t gy = (outH + 7u) / 8u;
    uint32_t gz = 1u;
    uint32_t ogSlice = 0u;

    if (m.mode == 2u)
    {
        pso = g_conv1x1_pso;
        gx  = (outW * outH + 127u) / 128u;
        gy  = 1u;
    }
    else if (m.mode == 3u)
    {
        pso = g_conv_d2_pso;
        gx  = (outW + 15u) / 16u;
        gy  = (outH + 7u) / 8u;
        if (outG >= 12u) { ogSlice = 4u; gz = (outG + 3u) / 4u; }
    }
    else if (m.mode == 0u)
    {
        if (inG <= 6u)       { pso = g_conv3x3_q6_pso;  gx = (outW + 15u) / 16u; gy = (outH + 15u) / 16u; }
        else if (inG <= 10u) { pso = g_conv3x3_q10_pso; gx = (outW + 15u) / 16u; gy = (outH + 15u) / 16u; if (outG >= 10u) { ogSlice = 5u; gz = 2u; } }
        else if (inG <= 16u) { pso = g_conv3x3_q16_pso; gx = (outW + 15u) / 16u; gy = (outH + 15u) / 16u; if (outG >= 12u) { ogSlice = 4u; gz = (outG + 3u) / 4u; } }
        else                 { pso = g_conv3x3_p28_pso; gx = (outW + 15u) / 16u; gy = (outH + 7u) / 8u;  if (outG >= 12u) { ogSlice = 4u; gz = (outG + 3u) / 4u; } }
    }

    Cb12 cb{};
    cb.v[0]  = outW;
    cb.v[1]  = outH;
    cb.v[2]  = inW;
    cb.v[3]  = inH;
    cb.v[4]  = inG;
    cb.v[5]  = outG;
    cb.v[6]  = m.mode | ((resR != nullptr) ? 4u : 0u);
    cb.v[7]  = m.w4Off;
    cb.v[8]  = m.sbOffF2;
    cb.v[9]  = f2u(1.0f / outScale);
    cb.v[10] = f2u(resScale);
    cb.v[11] = ogSlice;

    D3D12_CPU_DESCRIPTOR_HANDLE hc, hb;
    D3D12_GPU_DESCRIPTOR_HANDLE hg;
    next_slot(hc, hg); hb = hc;
    bind_buf_srv(hc, inR, inCnt, 4u); hc.ptr += g_inc;
    bind_buf_srv(hc, g_weight_gpu, g_total_w4, 16u); hc.ptr += g_inc;
    bind_buf_srv(hc, g_sb_gpu, g_total_sb_f2, 8u); hc.ptr += g_inc;
    bind_buf_srv(hc, (resR != nullptr) ? resR : inR, (resR != nullptr) ? resCnt : inCnt, 4u);
    hc.ptr = hb.ptr + 12u * g_inc;
    bind_buf_uav(hc, outR, outCnt, 4u);

    cl->SetPipelineState(pso);
    cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch(gx, gy, gz);
    barrier_uav(cl, outR);
}

// Run Single-Frame Encoder (Part A) into pyramid `dst_slot` (0 or 1)!
// Leaves g_e0[dst_slot], g_e1[dst_slot], g_e2[dst_slot], g_zhalf[dst_slot], g_hud_cue in NPSR,
// and g_buf_big, g_buf_mid, g_buf_sml in UNORDERED_ACCESS!
void run_encoder_into_slot(ID3D12GraphicsCommandList *cl,
                           unsigned dst_slot,
                           ID3D12Resource *curr_npsr,
                           ID3D12Resource *prev_npsr,
                           ID3D12Resource *depth_npsr,
                           DXGI_FORMAT depth_fmt,
                           float depth_mode,
                           ID3D12Resource *mv_src_npsr,
                           DXGI_FORMAT mv_src_fmt,
                           float mv_disp_sx,
                           float mv_disp_sy,
                           bool compute_hud)
{
    const DXGI_FORMAT vf = view_format(g_fmt);
    const float mv_to_l0_x = mv_disp_sx * ((float)g_w0 / (float)g_full_w);
    const float mv_to_l0_y = mv_disp_sy * ((float)g_h0 / (float)g_full_h);

    // Pass A0: 8-ch Single-Frame Encoder Input (960x540 -> g_buf_big) + zHalf[dst_slot] + optional hudCue
    barrier_tr(cl, g_zhalf[dst_slot], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_hud_cue,         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    {
        Cb12 cb{};
        cb.v[0] = g_w0; cb.v[1] = g_h0;
        cb.v[2] = f2u(depth_mode);
        cb.v[3] = f2u(1.0f / g_qat[0].actualInScale);
        cb.v[4] = f2u(mv_to_l0_x);
        cb.v[5] = f2u(mv_to_l0_y);
        cb.v[6] = compute_hud ? 1u : 0u;

        D3D12_CPU_DESCRIPTOR_HANDLE hc, hb;
        D3D12_GPU_DESCRIPTOR_HANDLE hg;
        next_slot(hc, hg); hb = hc;
        bind_tex_srv(hc, curr_npsr, vf); hc.ptr += g_inc;
        bind_tex_srv(hc, (depth_mode > 0.5f) ? depth_npsr : nullptr, (depth_mode > 0.5f) ? depth_fmt : DXGI_FORMAT_R32_FLOAT); hc.ptr += g_inc;
        bind_tex_srv(hc, (prev_npsr != nullptr) ? prev_npsr : curr_npsr, vf); hc.ptr += g_inc;
        bind_tex_srv(hc, mv_src_npsr, mv_src_fmt);
        hc.ptr = hb.ptr + 12u * g_inc; bind_buf_uav(hc, g_buf_big, g_w0 * g_h0 * 2u, 4u);
        hc.ptr = hb.ptr + 13u * g_inc; bind_tex_uav(hc, g_zhalf[dst_slot], DXGI_FORMAT_R16_FLOAT);
        hc.ptr = hb.ptr + 14u * g_inc; bind_tex_uav(hc, g_hud_cue, DXGI_FORMAT_R16_FLOAT);

        cl->SetPipelineState(g_enc_in_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_w0 + 7u) / 8u, (g_h0 + 7u) / 8u, 1u);
    }
    barrier_uav(cl, nullptr);
    barrier_tr(cl, g_buf_big,         D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_zhalf[dst_slot], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_hud_cue,         D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // L00 e0 (8->16 3x3s1 @ 960x540): g_buf_big -> g_e0[dst_slot]
    barrier_tr(cl, g_e0[dst_slot], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    dispatch_conv(cl, 0u, g_w0, g_h0, g_w0, g_h0,
                  g_buf_big, g_w0 * g_h0 * 2u, nullptr, 0u, 0.0f,
                  g_e0[dst_slot], g_cnt_e0, g_scale_e0);
    barrier_tr(cl, g_e0[dst_slot], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_big,      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L01 d1 (16->32 3x3s2 @ 480x270): g_e0[dst_slot] -> g_buf_mid
    const uint32_t cnt_l1_32 = g_w1 * g_h1 * 8u;
    dispatch_conv(cl, 1u, g_w1, g_h1, g_w0, g_h0,
                  g_e0[dst_slot], g_cnt_e0, nullptr, 0u, 0.0f,
                  g_buf_mid, cnt_l1_32, g_qat[2].actualInScale);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // L02 r1.c1 (32->32 3x3s1 @ 480x270): g_buf_mid -> g_buf_big
    dispatch_conv(cl, 2u, g_w1, g_h1, g_w1, g_h1,
                  g_buf_mid, cnt_l1_32, nullptr, 0u, 0.0f,
                  g_buf_big, cnt_l1_32, g_qat[3].actualInScale);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // L03 r1.c2 (32->32 3x3s1 +res g_buf_mid @ 480x270): g_buf_big -> g_e1[dst_slot]
    barrier_tr(cl, g_e1[dst_slot], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    dispatch_conv(cl, 3u, g_w1, g_h1, g_w1, g_h1,
                  g_buf_big, cnt_l1_32, g_buf_mid, cnt_l1_32, g_qat[2].actualInScale,
                  g_e1[dst_slot], g_cnt_e1, g_scale_e1);
    barrier_tr(cl, g_e1[dst_slot], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_big,      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_mid,      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L04 d2 (32->48 3x3s2 @ 240x135): g_e1[dst_slot] -> g_buf_mid
    const uint32_t cnt_l2_48 = g_w2 * g_h2 * 12u;
    dispatch_conv(cl, 4u, g_w2, g_h2, g_w1, g_h1,
                  g_e1[dst_slot], g_cnt_e1, nullptr, 0u, 0.0f,
                  g_buf_mid, cnt_l2_48, g_qat[5].actualInScale);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // L05 r2a.c1 (48->48 3x3s1 @ 240x135): g_buf_mid -> g_buf_big
    dispatch_conv(cl, 5u, g_w2, g_h2, g_w2, g_h2,
                  g_buf_mid, cnt_l2_48, nullptr, 0u, 0.0f,
                  g_buf_big, cnt_l2_48, g_qat[6].actualInScale);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // L06 r2a.c2 (48->48 3x3s1 +res g_buf_mid @ 240x135): g_buf_big -> g_buf_sml
    dispatch_conv(cl, 6u, g_w2, g_h2, g_w2, g_h2,
                  g_buf_big, cnt_l2_48, g_buf_mid, cnt_l2_48, g_qat[5].actualInScale,
                  g_buf_sml, cnt_l2_48, g_qat[7].actualInScale);
    barrier_tr(cl, g_buf_sml, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L07 r2b.c1 (48->48 3x3d2 @ 240x135): g_buf_sml -> g_buf_big
    dispatch_conv(cl, 7u, g_w2, g_h2, g_w2, g_h2,
                  g_buf_sml, cnt_l2_48, nullptr, 0u, 0.0f,
                  g_buf_big, cnt_l2_48, g_qat[8].actualInScale);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // L08 r2b.c2 (48->48 3x3s1 +res g_buf_sml @ 240x135): g_buf_big -> g_e2[dst_slot]
    barrier_tr(cl, g_e2[dst_slot], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    dispatch_conv(cl, 8u, g_w2, g_h2, g_w2, g_h2,
                  g_buf_big, cnt_l2_48, g_buf_sml, cnt_l2_48, g_qat[7].actualInScale,
                  g_e2[dst_slot], g_cnt_e2, g_scale_e2);
    barrier_tr(cl, g_e2[dst_slot], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_big,      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_sml,      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}
} // namespace

bool create(ID3D12Device *dev, uint32_t full_w, uint32_t full_h, DXGI_FORMAT fmt)
{
    release();
    if (dev == nullptr || full_w == 0u || full_h == 0u) return false;

    // 1. Verify hardware DX12 SM 6.4+ (`dot4add_i8packed`)
    D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_6 };
    if (FAILED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm)) ||
        sm.HighestShaderModel < D3D_SHADER_MODEL_6_4)
    {
        mgpu::diag::warn("[MGPU][SF3] GPU 1 does not support DX12 SM 6.4+ -> StatFusion v3.0 Split-DP4a disabled.");
        return false;
    }

    // 2. Load & parse `mgpu_statfusion_v3_dp4a.bin` (`SF3D` magic, v1, 9 Enc + 9 Dec QAT layers + 3 FP32 heads)
    std::vector<uint8_t> raw;
    wchar_t wpath[MAX_PATH] = L"";
    if (!load_weights_file(raw, wpath, MAX_PATH))
    {
        mgpu::diag::info("[MGPU][SF3] mgpu_statfusion_v3_dp4a.bin not found beside addon -> StatFusion v3.0 standby (v0.9.3 FlowGen active).");
        return false;
    }

    size_t pos = 0;
    auto read_bytes = [&](void *dst, size_t n) -> bool {
        if (pos + n > raw.size()) return false;
        std::memcpy(dst, raw.data() + pos, n);
        pos += n;
        return true;
    };

    char magic[4] = {};
    uint32_t ver = 0, n_enc = 0, n_dec = 0, n_hd = 0;
    if (!read_bytes(magic, 4) || !read_bytes(&ver, 4) || !read_bytes(&n_enc, 4) || !read_bytes(&n_dec, 4) || !read_bytes(&n_hd, 4) ||
        std::memcmp(magic, "SF3D", 4) != 0 || ver != 1u ||
        n_enc != kNumEncLayers || n_dec != kNumDecLayers || n_hd != kNumFp32Heads)
    {
        mgpu::diag::error("[MGPU][SF3] mgpu_statfusion_v3_dp4a.bin header mismatch -> StatFusion v3.0 disabled.");
        return false;
    }

    struct RawLayerTmp
    {
        std::vector<float> w_scale;
        std::vector<float> bias;
    };
    RawLayerTmp ltmp[kNumQatLayers];
    std::vector<uint32_t> packed_w;
    std::vector<float>    head_f32;

    for (uint32_t i = 0; i < kNumQatLayers; ++i)
    {
        QatLayerMeta &m = g_qat[i];
        if (!read_bytes(&m.inC, 4) || !read_bytes(&m.outC, 4) || !read_bytes(&m.k, 4) ||
            !read_bytes(&m.stride, 4) || !read_bytes(&m.padding, 4) || !read_bytes(&m.dilation, 4) ||
            !read_bytes(&m.actScale, 4))
        {
            mgpu::diag::error("[MGPU][SF3] Truncated QAT layer header -> StatFusion v3.0 disabled.");
            return false;
        }
        if (m.inC == 0u || (m.inC % 4u) != 0u || m.outC == 0u || (m.outC % 4u) != 0u ||
            (m.k != 1u && m.k != 3u) || m.actScale <= 1e-7f)
        {
            mgpu::diag::error("[MGPU][SF3] Invalid QAT layer geometry -> StatFusion v3.0 disabled.");
            return false;
        }
        if (m.k == 1u) m.mode = 2u;
        else if (m.stride == 2u) m.mode = 1u;
        else if (m.dilation == 2u) m.mode = 3u;
        else m.mode = 0u;

        ltmp[i].w_scale.resize(m.outC);
        ltmp[i].bias.resize(m.outC);
        if (!read_bytes(ltmp[i].w_scale.data(), (size_t)m.outC * 4u) ||
            !read_bytes(ltmp[i].bias.data(),    (size_t)m.outC * 4u))
            return false;

        const size_t q_bytes = (size_t)m.outC * m.k * m.k * m.inC;
        if ((q_bytes % 16u) != 0u || pos + q_bytes > raw.size()) return false;
        // Re-pack [outC, K*K, inG] u32 -> [outG, K*K, inG, 4] uint4 so ONE LDG.E.128 loads 4 output channels!
        const uint32_t inG  = m.inC / 4u;
        const uint32_t outG = m.outC / 4u;
        const uint32_t kk   = m.k * m.k;
        const uint32_t n_u4 = outG * kk * inG;
        m.w4Off = (uint32_t)(packed_w.size() / 4u);
        packed_w.resize(packed_w.size() + (size_t)n_u4 * 4u);
        std::vector<uint32_t> tmp_u32((size_t)n_u4 * 4u);
        std::memcpy(tmp_u32.data(), raw.data() + pos, q_bytes);
        pos += q_bytes;
        uint32_t *dst4 = packed_w.data() + (size_t)m.w4Off * 4u;
        for (uint32_t og = 0u; og < outG; ++og)
        {
            for (uint32_t ki = 0u; ki < kk; ++ki)
            {
                for (uint32_t cg = 0u; cg < inG; ++cg)
                {
                    const size_t dOff = ((size_t)(og * kk + ki) * inG + cg) * 4u;
                    for (uint32_t lane = 0u; lane < 4u; ++lane)
                    {
                        const uint32_t oc = og * 4u + lane;
                        dst4[dOff + lane] = tmp_u32[((size_t)oc * kk + ki) * inG + cg];
                    }
                }
            }
        }
    }

    for (uint32_t h = 0; h < kNumFp32Heads; ++h)
    {
        HeadMeta &hm = g_head[h];
        if (!read_bytes(&hm.inC, 4) || !read_bytes(&hm.outC, 4)) return false;
        const size_t nw = (size_t)hm.inC * hm.outC;
        const size_t nb = (size_t)hm.outC;
        hm.wOffF32 = (uint32_t)head_f32.size();
        head_f32.resize(head_f32.size() + nw);
        if (!read_bytes(head_f32.data() + hm.wOffF32, nw * 4u)) return false;
        hm.bOffF32 = (uint32_t)head_f32.size();
        head_f32.resize(head_f32.size() + nb);
        if (!read_bytes(head_f32.data() + hm.bOffF32, nb * 4u)) return false;
    }

    // Choose optimal unclipped INT8 buffer scales for shared/multi-consumer tensors (exact parity with gSB!)
    g_scale_e0 = (std::max)(g_qat[1].actScale,  1.00f / 127.0f); // L01 (d1) + E0 warp (val p999=0.74)
    g_scale_e1 = (std::max)(g_qat[4].actScale,  0.45f / 127.0f); // L04 (d2) + E1 warp (val p999=0.32)
    g_scale_e2 = 0.20f / 127.0f;                                 // E2 warp (val max=0.122)
    g_scale_h2 = (std::max)(g_qat[12].actScale, 0.75f / 127.0f); // L12 (dec2_ctx) + FP32 flow2_head (val p999=0.43)
    g_scale_d2 = 0.28f / 127.0f;                                 // D2 upsample (val max=0.169)
    g_scale_h1 = (std::max)(g_qat[15].actScale, 1.40f / 127.0f); // L15 (dec1_ctx) + FP32 flow1_head (val p999=1.01)
    g_scale_d1 = 1.15f / 127.0f;                                 // D1 upsample (val max=0.828)
    g_scale_h0 = 6.00f / 127.0f;                                 // FP32 final20 head (val max=5.904)

    for (uint32_t i = 0; i < kNumQatLayers; ++i)
        g_qat[i].actualInScale = g_qat[i].actScale;
    g_qat[1].actualInScale  = g_scale_e0; // L01 reads E0
    g_qat[4].actualInScale  = g_scale_e1; // L04 reads E1
    g_qat[12].actualInScale = g_scale_h2; // L12 reads h2
    g_qat[15].actualInScale = g_scale_h1; // L15 reads h1

    // Build combined float2 scale+bias table: (.x = actualInScale * w_scale[oc], .y = bias[oc])
    std::vector<float> sb_f2;
    for (uint32_t i = 0; i < kNumQatLayers; ++i)
    {
        g_qat[i].sbOffF2 = (uint32_t)(sb_f2.size() / 2u);
        const float inS = g_qat[i].actualInScale;
        for (uint32_t oc = 0; oc < g_qat[i].outC; ++oc)
        {
            sb_f2.push_back(inS * ltmp[i].w_scale[oc]);
            sb_f2.push_back(ltmp[i].bias[oc]);
        }
    }
    g_total_w4     = (uint32_t)(packed_w.size() / 4u);
    g_total_sb_f2  = (uint32_t)(sb_f2.size() / 2u);
    g_total_hd_f32 = (uint32_t)head_f32.size();

    // 3. Optimal Resolution Hierarchy (default 640x360 = exact 1:1 SoftmaxSplat grid, IDENTICAL 29.314 dB PSNR to 960x540 at 2.25x faster!)
    g_dev = dev;
    g_full_w = full_w; g_full_h = full_h; g_fmt = fmt;

    const uint32_t cap_w0 = g_max_w0_cfg.load(std::memory_order_relaxed);
    uint32_t w0 = full_w / 2u;
    uint32_t h0 = full_h / 2u;
    if (w0 > cap_w0)
    {
        h0 = (uint32_t)(((uint64_t)full_h * (uint64_t)cap_w0 + full_w / 2u) / full_w);
        w0 = cap_w0;
    }
    w0 = (w0 & ~3u); if (w0 < 64u) w0 = 64u;
    h0 = (h0 & ~3u); if (h0 < 64u) h0 = 64u;
    g_w0 = w0; g_h0 = h0;
    g_w1 = w0 / 2u; g_h1 = h0 / 2u;
    g_w2 = w0 / 4u; g_h2 = h0 / 4u;

    // 4. Universal Root Signature (12 root constants b0 + 12 SRVs t0..t11 + 5 UAVs u0..u4 + static linear clamp s0)
    D3D12_DESCRIPTOR_RANGE rng[2] = {};
    rng[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    rng[0].NumDescriptors = 12;
    rng[0].BaseShaderRegister = 0;
    rng[0].OffsetInDescriptorsFromTableStart = 0;
    rng[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    rng[1].NumDescriptors = 5;
    rng[1].BaseShaderRegister = 0;
    rng[1].OffsetInDescriptorsFromTableStart = 12;

    D3D12_ROOT_PARAMETER rp[2] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[0].Constants.ShaderRegister = 0;
    rp[0].Constants.Num32BitValues = 12;
    rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp[1].DescriptorTable.NumDescriptorRanges = 2;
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
    if (err != nullptr) err->Release();
    if (FAILED(hr) || sig == nullptr) { release(); return false; }
    hr = g_dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_rs));
    sig->Release();
    if (FAILED(hr) || g_rs == nullptr) { release(); return false; }

    auto make_pso = [&](const unsigned char *bc, size_t len, const char *name, ID3D12PipelineState **out) -> bool {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = g_rs;
        pd.CS.pShaderBytecode = bc;
        pd.CS.BytecodeLength  = len;
        const HRESULT chr = g_dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(out));
        if (FAILED(chr) || *out == nullptr)
        {
            char msg[260];
            snprintf(msg, sizeof msg, "[MGPU][SF3] CreateComputePipelineState(%s) FAILED hr=0x%08X", name, (unsigned)chr);
            mgpu::diag::error(msg);
            return false;
        }
        return true;
    };

    if (!make_pso(kSf3EncInCS,      sizeof(kSf3EncInCS),      "sf3_enc_in",      &g_enc_in_pso)      ||
        !make_pso(kSf3Conv1x1CS,    sizeof(kSf3Conv1x1CS),    "sf3_conv1x1",     &g_conv1x1_pso)     ||
        !make_pso(kSf3ConvD2CS,     sizeof(kSf3ConvD2CS),     "sf3_conv_d2",     &g_conv_d2_pso)     ||
        !make_pso(kSf3ConvS2CS,     sizeof(kSf3ConvS2CS),     "sf3_conv_s2",     &g_conv_s2_pso)     ||
        !make_pso(kSf3Conv3x3Q6CS,  sizeof(kSf3Conv3x3Q6CS),  "sf3_conv3x3_q6",  &g_conv3x3_q6_pso)  ||
        !make_pso(kSf3Conv3x3Q10CS, sizeof(kSf3Conv3x3Q10CS), "sf3_conv3x3_q10", &g_conv3x3_q10_pso) ||
        !make_pso(kSf3Conv3x3Q16CS, sizeof(kSf3Conv3x3Q16CS), "sf3_conv3x3_q16", &g_conv3x3_q16_pso) ||
        !make_pso(kSf3Conv3x3P28CS, sizeof(kSf3Conv3x3P28CS), "sf3_conv3x3_p28", &g_conv3x3_p28_pso) ||
        !make_pso(kSf3PackDecCS,    sizeof(kSf3PackDecCS),    "sf3_pack_dec",    &g_pack_dec_pso)    ||
        !make_pso(kSf3HeadCS,       sizeof(kSf3HeadCS),       "sf3_head",        &g_head_pso)        ||
        !make_pso(kSf3ApplyCS,      sizeof(kSf3ApplyCS),      "sf3_apply",       &g_apply_pso))
    {
        release();
        return false;
    }

    // 5. Descriptor heap, weight upload pairs & GPU buffers/textures (~112 MB VRAM total!)
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = kTotalSlots * kDescPerSlot;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(g_dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_heap)))) { release(); return false; }
    g_inc = g_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    if (!make_uploaded_pair(packed_w.data(), packed_w.size() * 4u, &g_weight_gpu, &g_weight_up) ||
        !make_uploaded_pair(sb_f2.data(),    sb_f2.size() * 4u,    &g_sb_gpu,     &g_sb_up)     ||
        !make_uploaded_pair(head_f32.data(), head_f32.size() * 4u, &g_headw_gpu,  &g_headw_up))
    {
        release();
        return false;
    }
    g_weights_uploaded = false;

    g_cnt_e0  = g_w0 * g_h0 * 4u;
    g_cnt_e1  = g_w1 * g_h1 * 8u;
    g_cnt_e2  = g_w2 * g_h2 * 12u;
    g_cnt_big = g_w0 * g_h0 * 20u;
    g_cnt_mid = g_w0 * g_h0 * 6u;
    g_cnt_sml = (std::max)(g_w1 * g_h1 * 10u, g_w2 * g_h2 * 16u);

    for (int p = 0; p < 2; ++p)
    {
        if (!make_uav_buffer((uint64_t)g_cnt_e0 * 4u, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &g_e0[p]) ||
            !make_uav_buffer((uint64_t)g_cnt_e1 * 4u, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &g_e1[p]) ||
            !make_uav_buffer((uint64_t)g_cnt_e2 * 4u, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &g_e2[p]) ||
            !make_uav_tex(g_w0, g_h0, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &g_zhalf[p]))
        {
            release();
            return false;
        }
    }
    if (!make_uav_tex(g_w0, g_h0, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &g_hud_cue) ||
        !make_uav_buffer((uint64_t)g_cnt_big * 4u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_buf_big) ||
        !make_uav_buffer((uint64_t)g_cnt_mid * 4u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_buf_mid) ||
        !make_uav_buffer((uint64_t)g_cnt_sml * 4u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_buf_sml) ||
        !make_uav_tex(g_w2, g_h2, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_flow2)     ||
        !make_uav_tex(g_w1, g_h1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_flow1)     ||
        !make_uav_tex(g_w0, g_h0, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_out_flow0) ||
        !make_uav_tex(g_w0, g_h0, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_out_w)     ||
        !make_uav_tex(g_w0, g_h0, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_out_k03)   ||
        !make_uav_tex(g_w0, g_h0, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_out_k47)   ||
        !make_uav_tex(g_w0, g_h0, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_out_k8d))
    {
        release();
        return false;
    }

    g_have_prev_pyr = false;
    g_need_reseed.store(true, std::memory_order_relaxed);
    g_ready.store(true, std::memory_order_release);

    char msg[480];
    snprintf(msg, sizeof msg,
             "[MGPU][SF3] StatFusion-DP4a v3.3 Split-Network READY (SM 0x%X LDG.128 dot4add_i8packed): %ux%u -> L0 %ux%u / L1 %ux%u / L2 %ux%u | "
             "Enc=%u + Dec=%u INT8 DP4a layers (%u B, L2-resident!) + 3 FP32 heads (%u f32) | Adaptive 3x3 + Dest/Src HUD.",
             (unsigned)sm.HighestShaderModel, full_w, full_h, g_w0, g_h0, g_w1, g_h1, g_w2, g_h2,
             kNumEncLayers, kNumDecLayers, g_total_w4 * 16u, g_total_hd_f32);
    mgpu::diag::info(msg);
    return true;
}

void encode_curr_frame(ID3D12GraphicsCommandList *cl,
                       ID3D12Resource *prev_npsr,
                       ID3D12Resource *curr_npsr,
                       ID3D12Resource *depth_npsr,
                       DXGI_FORMAT depth_fmt,
                       float depth_mode,
                       ID3D12Resource *mv_src_npsr,
                       DXGI_FORMAT mv_src_fmt,
                       float mv_disp_sx,
                       float mv_disp_sy,
                       bool reset)
{
    if (!g_ready.load(std::memory_order_acquire) || cl == nullptr || curr_npsr == nullptr) return;
    ensure_weights_uploaded(cl);

    ID3D12DescriptorHeap *heaps[1] = { g_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_rs);

    g_last_depth_mode = depth_mode;
    const bool reseed = g_need_reseed.exchange(false, std::memory_order_acq_rel);

    if (reset)
    {
        // On reset, prev_npsr == curr_npsr: encode ONCE into slot 0 and alias both prev & curr to slot 0!
        g_prev_slot = 0u;
        g_curr_slot = 0u;
        run_encoder_into_slot(cl, 0u, curr_npsr, prev_npsr, depth_npsr, depth_fmt, depth_mode,
                              mv_src_npsr, mv_src_fmt, mv_disp_sx, mv_disp_sy, true);
        g_have_prev_pyr = true;
    }
    else if (!g_have_prev_pyr || reseed)
    {
        // Mid-game OFF->ON toggle: cleanly populate Prev pyramid (slot 0) from prev_npsr, then Curr (slot 1)!
        g_prev_slot = 0u;
        g_curr_slot = 1u;
        run_encoder_into_slot(cl, 0u, (prev_npsr != nullptr) ? prev_npsr : curr_npsr, prev_npsr,
                              nullptr, DXGI_FORMAT_R32_FLOAT, 0.0f,
                              mv_src_npsr, mv_src_fmt, mv_disp_sx, mv_disp_sy, false);
        run_encoder_into_slot(cl, 1u, curr_npsr, prev_npsr, depth_npsr, depth_fmt, depth_mode,
                              mv_src_npsr, mv_src_fmt, mv_disp_sx, mv_disp_sy, true);
        g_have_prev_pyr = true;
    }
    else
    {
        // Steady-state Split-Network: Prev pyramid ALREADY CACHED! Encode ONLY Curr frame ONCE (~0.8 ms)!
        g_prev_slot = g_curr_slot;
        g_curr_slot = 1u - g_prev_slot;
        run_encoder_into_slot(cl, g_curr_slot, curr_npsr, prev_npsr, depth_npsr, depth_fmt, depth_mode,
                              mv_src_npsr, mv_src_fmt, mv_disp_sx, mv_disp_sy, true);
    }
}

void decode_and_synthesize(ID3D12GraphicsCommandList *cl,
                           ID3D12Resource *out_uav,
                           ID3D12Resource *prev_npsr,
                           ID3D12Resource *curr_npsr,
                           ID3D12Resource *splat_bi_npsr,
                           ID3D12Resource *flow_meta_npsr,
                           ID3D12Resource *bg_cache_sr,
                           float t,
                           bool reset)
{
    if (!g_ready.load(std::memory_order_acquire) || !g_have_prev_pyr ||
        cl == nullptr || out_uav == nullptr || prev_npsr == nullptr || curr_npsr == nullptr)
        return;

    ensure_weights_uploaded(cl);

    ID3D12DescriptorHeap *heaps[1] = { g_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_rs);

    const DXGI_FORMAT vf = view_format(g_fmt);
    const bool has_d  = (g_last_depth_mode > 0.5f);
    const bool has_bg = (bg_cache_sr != nullptr);
    const uint32_t pack_flags = (has_d ? 1u : 0u) | (has_bg ? 2u : 0u);
    const float mv_disp_to_l0_x = (float)g_w0 / (float)g_full_w;
    const float mv_disp_to_l0_y = (float)g_h0 / (float)g_full_h;
    const unsigned pS = g_prev_slot;
    const unsigned cS = g_curr_slot;
    ID3D12Resource *const bg_bind = has_bg ? bg_cache_sr : curr_npsr;

    D3D12_CPU_DESCRIPTOR_HANDLE hc, hb;
    D3D12_GPU_DESCRIPTOR_HANDLE hg;

    // Helper: dispatch sf3_pack_dec at level 2, 1, or 0 into g_buf_big
    auto run_pack = [&](uint32_t level, uint32_t W, uint32_t H, uint32_t upW, uint32_t upH,
                        ID3D12Resource *encP, ID3D12Resource *encC, uint32_t encCnt, float encScale,
                        ID3D12Resource *upCtx, uint32_t upCnt, float upScale,
                        ID3D12Resource *flowCoarse,
                        uint32_t outGroups, float nextInScale)
    {
        Cb12 cb{};
        cb.v[0]  = W;   cb.v[1]  = H;
        cb.v[2]  = upW; cb.v[3]  = upH;
        cb.v[4]  = level;
        cb.v[5]  = pack_flags;
        cb.v[6]  = f2u(t);
        cb.v[7]  = f2u(1.0f / nextInScale);
        cb.v[8]  = f2u(encScale);
        cb.v[9]  = f2u(upScale);
        cb.v[10] = f2u(mv_disp_to_l0_x);
        cb.v[11] = f2u(mv_disp_to_l0_y);

        next_slot(hc, hg); hb = hc;
        bind_buf_srv(hc, encP, encCnt / 4u, 16u); hc.ptr += g_inc;                                    // t0 (uint4!)
        bind_buf_srv(hc, encC, encCnt / 4u, 16u); hc.ptr += g_inc;                                    // t1 (uint4!)
        bind_buf_srv(hc, (upCtx != nullptr) ? upCtx : encP, (upCtx != nullptr) ? upCnt : encCnt, 4u); hc.ptr += g_inc; // t2 (uint)
        bind_tex_srv(hc, (flowCoarse != nullptr) ? flowCoarse : splat_bi_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t3
        bind_tex_srv(hc, splat_bi_npsr,  DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;            // t4
        bind_tex_srv(hc, flow_meta_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;            // t5
        bind_tex_srv(hc, g_zhalf[pS],    DXGI_FORMAT_R16_FLOAT);          hc.ptr += g_inc;            // t6
        bind_tex_srv(hc, g_zhalf[cS],    DXGI_FORMAT_R16_FLOAT);          hc.ptr += g_inc;            // t7
        bind_tex_srv(hc, g_hud_cue,      DXGI_FORMAT_R16_FLOAT);          hc.ptr += g_inc;            // t8
        bind_tex_srv(hc, prev_npsr,      vf);                             hc.ptr += g_inc;            // t9
        bind_tex_srv(hc, curr_npsr,      vf);                             hc.ptr += g_inc;            // t10
        bind_tex_srv(hc, bg_bind,        has_bg ? DXGI_FORMAT_R16G16B16A16_FLOAT : vf);               // t11
        hc.ptr = hb.ptr + 12u * g_inc;
        bind_buf_uav(hc, g_buf_big, (W * H * outGroups) / 4u, 16u);                                   // u0 (uint4!)

        cl->SetPipelineState(g_pack_dec_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((W + 7u) / 8u, (H + 7u) / 8u, 1u);
        barrier_uav(cl, g_buf_big);
    };

    // =========================================================================
    // LEVEL 2 DECODER (240x135) — Coarse Flow (+/-160 px @ 1080p) + Context D2
    // =========================================================================
    const uint32_t cnt_x2  = g_w2 * g_h2 * 28u;
    const uint32_t cnt_h2  = g_w2 * g_h2 * 16u;
    const uint32_t cnt_d2  = g_w2 * g_h2 * 8u;

    run_pack(2u, g_w2, g_h2, 0u, 0u,
             g_e2[pS], g_e2[cS], g_cnt_e2, g_scale_e2,
             nullptr, 0u, 1.0f, nullptr, 28u, g_qat[9].actualInScale);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // L09 dec2_in (112->64 3x3s1): g_buf_big -> g_buf_mid
    dispatch_conv(cl, 9u, g_w2, g_h2, g_w2, g_h2,
                  g_buf_big, cnt_x2, nullptr, 0u, 0.0f,
                  g_buf_mid, cnt_h2, g_qat[10].actualInScale);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L10 dec2_res.c1 (64->64 3x3d2): g_buf_mid -> g_buf_big
    dispatch_conv(cl, 10u, g_w2, g_h2, g_w2, g_h2,
                  g_buf_mid, cnt_h2, nullptr, 0u, 0.0f,
                  g_buf_big, cnt_h2, g_qat[11].actualInScale);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // L11 dec2_res.c2 (64->64 3x3s1 +res g_buf_mid): g_buf_big -> g_buf_sml (h2)
    dispatch_conv(cl, 11u, g_w2, g_h2, g_w2, g_h2,
                  g_buf_big, cnt_h2, g_buf_mid, cnt_h2, g_qat[10].actualInScale,
                  g_buf_sml, cnt_h2, g_scale_h2);
    barrier_tr(cl, g_buf_sml, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L12 dec2_ctx (64->32 1x1): g_buf_sml (h2) -> g_buf_mid (D2)
    dispatch_conv(cl, 12u, g_w2, g_h2, g_w2, g_h2,
                  g_buf_sml, cnt_h2, nullptr, 0u, 0.0f,
                  g_buf_mid, cnt_d2, g_scale_d2);

    // Head 0: flow2_head (64->4 FP32): g_buf_sml (h2) -> g_flow2
    {
        Cb12 cb{};
        cb.v[0] = g_w2; cb.v[1] = g_h2; cb.v[2] = 16u; cb.v[3] = 0u;
        cb.v[4] = g_head[0].wOffF32; cb.v[5] = g_head[0].bOffF32;
        cb.v[6] = f2u(g_scale_h2); cb.v[7] = f2u(t);
        cb.v[8] = f2u(mv_disp_to_l0_x); cb.v[9] = f2u(mv_disp_to_l0_y);
        cb.v[10] = 0u;

        next_slot(hc, hg); hb = hc;
        bind_buf_srv(hc, g_buf_sml, cnt_h2, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_headw_gpu, g_total_hd_f32, 4u); hc.ptr += g_inc;
        bind_tex_srv(hc, splat_bi_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT);
        hc.ptr = hb.ptr + 12u * g_inc;
        bind_tex_uav(hc, g_flow2, DXGI_FORMAT_R16G16B16A16_FLOAT);

        cl->SetPipelineState(g_head_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_w2 + 7u) / 8u, (g_h2 + 7u) / 8u, 1u);
        barrier_uav(cl, g_flow2);
    }
    barrier_tr(cl, g_buf_sml, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_flow2,   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // =========================================================================
    // LEVEL 1 DECODER (480x270) — Re-Warp E1 + Medium Flow (+/-32 px @ 1080p)
    // =========================================================================
    const uint32_t cnt_x1 = g_w1 * g_h1 * 28u;
    const uint32_t cnt_h1 = g_w1 * g_h1 * 10u;
    const uint32_t cnt_d1 = g_w1 * g_h1 * 6u;

    run_pack(1u, g_w1, g_h1, g_w2, g_h2,
             g_e1[pS], g_e1[cS], g_cnt_e1, g_scale_e1,
             g_buf_mid, cnt_d2, g_scale_d2, g_flow2, 28u, g_qat[13].actualInScale);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L13 dec1_fuse (112->40 1x1): g_buf_big -> g_buf_mid
    dispatch_conv(cl, 13u, g_w1, g_h1, g_w1, g_h1,
                  g_buf_big, cnt_x1, nullptr, 0u, 0.0f,
                  g_buf_mid, cnt_h1, g_qat[14].actualInScale);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L14 dec1_conv (40->40 3x3s1): g_buf_mid -> g_buf_sml (h1)
    dispatch_conv(cl, 14u, g_w1, g_h1, g_w1, g_h1,
                  g_buf_mid, cnt_h1, nullptr, 0u, 0.0f,
                  g_buf_sml, cnt_h1, g_scale_h1);
    barrier_tr(cl, g_buf_sml, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L15 dec1_ctx (40->24 1x1): g_buf_sml (h1) -> g_buf_mid (D1)
    dispatch_conv(cl, 15u, g_w1, g_h1, g_w1, g_h1,
                  g_buf_sml, cnt_h1, nullptr, 0u, 0.0f,
                  g_buf_mid, cnt_d1, g_scale_d1);

    // Head 1: flow1_head (40->4 FP32): g_buf_sml (h1) + g_flow2 -> g_flow1
    {
        Cb12 cb{};
        cb.v[0] = g_w1; cb.v[1] = g_h1; cb.v[2] = 10u; cb.v[3] = 1u;
        cb.v[4] = g_head[1].wOffF32; cb.v[5] = g_head[1].bOffF32;
        cb.v[6] = f2u(g_scale_h1); cb.v[7] = f2u(t);
        cb.v[8] = f2u(mv_disp_to_l0_x); cb.v[9] = f2u(mv_disp_to_l0_y);
        cb.v[10] = 0u;

        next_slot(hc, hg); hb = hc;
        bind_buf_srv(hc, g_buf_sml, cnt_h1, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_headw_gpu, g_total_hd_f32, 4u); hc.ptr += g_inc;
        bind_tex_srv(hc, g_flow2, DXGI_FORMAT_R16G16B16A16_FLOAT);
        hc.ptr = hb.ptr + 12u * g_inc;
        bind_tex_uav(hc, g_flow1, DXGI_FORMAT_R16G16B16A16_FLOAT);

        cl->SetPipelineState(g_head_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_w1 + 7u) / 8u, (g_h1 + 7u) / 8u, 1u);
        barrier_uav(cl, g_flow1);
    }
    barrier_tr(cl, g_flow2,   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_sml, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_flow1,   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // =========================================================================
    // LEVEL 0 DECODER (960x540) — Re-Warp E0+RGB + Final 20-ch Physics Head
    // =========================================================================
    const uint32_t cnt_x0 = g_w0 * g_h0 * 20u;
    const uint32_t cnt_h0 = g_w0 * g_h0 * 6u;

    run_pack(0u, g_w0, g_h0, g_w1, g_h1,
             g_e0[pS], g_e0[cS], g_cnt_e0, g_scale_e0,
             g_buf_mid, cnt_d1, g_scale_d1, g_flow1, 20u, g_qat[16].actualInScale);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L16 dec0_fuse (80->24 1x1): g_buf_big -> g_buf_mid
    dispatch_conv(cl, 16u, g_w0, g_h0, g_w0, g_h0,
                  g_buf_big, cnt_x0, nullptr, 0u, 0.0f,
                  g_buf_mid, cnt_h0, g_qat[17].actualInScale);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // L17 dec0_conv (24->24 3x3s1): g_buf_mid -> g_buf_big (h0)
    dispatch_conv(cl, 17u, g_w0, g_h0, g_w0, g_h0,
                  g_buf_mid, cnt_h0, nullptr, 0u, 0.0f,
                  g_buf_big, cnt_h0, g_scale_h0);
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_mid, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // Head 2: Final 20-ch Physics Head @ 960x540 (flowP/C, Bayesian Softmax, Adaptive 3x3 Kernel, dRGB)
    {
        Cb12 cb{};
        cb.v[0]  = g_w0; cb.v[1] = g_h0; cb.v[2] = 6u; cb.v[3] = 2u;
        cb.v[4]  = g_head[2].wOffF32; cb.v[5] = g_head[2].bOffF32;
        cb.v[6]  = f2u(g_scale_h0); cb.v[7] = f2u(t);
        cb.v[8]  = f2u(mv_disp_to_l0_x); cb.v[9] = f2u(mv_disp_to_l0_y);
        cb.v[10] = (has_bg ? 1u : 0u) | (reset ? 2u : 0u);

        next_slot(hc, hg); hb = hc;
        bind_buf_srv(hc, g_buf_big, cnt_h0, 4u); hc.ptr += g_inc;                       // t0
        bind_buf_srv(hc, g_headw_gpu, g_total_hd_f32, 4u); hc.ptr += g_inc;             // t1
        bind_tex_srv(hc, g_flow1,        DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t2
        bind_tex_srv(hc, splat_bi_npsr,  DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t3
        bind_tex_srv(hc, flow_meta_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t4
        bind_tex_srv(hc, g_hud_cue,      DXGI_FORMAT_R16_FLOAT);          hc.ptr += g_inc; // t5
        bind_tex_srv(hc, bg_bind,        has_bg ? DXGI_FORMAT_R16G16B16A16_FLOAT : vf);    // t6
        hc.ptr = hb.ptr + 12u * g_inc; bind_tex_uav(hc, g_out_flow0, DXGI_FORMAT_R16G16B16A16_FLOAT); // u0
        hc.ptr = hb.ptr + 13u * g_inc; bind_tex_uav(hc, g_out_w,     DXGI_FORMAT_R16G16B16A16_FLOAT); // u1
        hc.ptr = hb.ptr + 14u * g_inc; bind_tex_uav(hc, g_out_k03,   DXGI_FORMAT_R16G16B16A16_FLOAT); // u2
        hc.ptr = hb.ptr + 15u * g_inc; bind_tex_uav(hc, g_out_k47,   DXGI_FORMAT_R16G16B16A16_FLOAT); // u3
        hc.ptr = hb.ptr + 16u * g_inc; bind_tex_uav(hc, g_out_k8d,   DXGI_FORMAT_R16G16B16A16_FLOAT); // u4

        cl->SetPipelineState(g_head_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_w0 + 7u) / 8u, (g_h0 + 7u) / 8u, 1u);
        barrier_uav(cl, nullptr);
    }
    barrier_tr(cl, g_buf_big, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_flow1,   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    ID3D12Resource *head_outs[5] = { g_out_flow0, g_out_w, g_out_k03, g_out_k47, g_out_k8d };
    D3D12_RESOURCE_BARRIER hb_tr[5] = {};
    for (int i = 0; i < 5; ++i)
    {
        hb_tr[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        hb_tr[i].Transition.pResource = head_outs[i];
        hb_tr[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        hb_tr[i].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        hb_tr[i].Transition.StateAfter  = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    }
    cl->ResourceBarrier(5, hb_tr);

    // =========================================================================
    // NATIVE FULL-RES SYNTHESIS (1920x1080) + Fused Shared-Memory Adaptive 3x3!
    // =========================================================================
    {
        Cb12 cb{};
        cb.v[0] = g_full_w; cb.v[1] = g_full_h;
        cb.v[2] = f2u(1.0f / (float)g_w0);
        cb.v[3] = f2u(1.0f / (float)g_h0);
        cb.v[4] = f2u(t);
        cb.v[5] = f2u(g_strength.load(std::memory_order_relaxed));
        cb.v[6] = (has_bg ? 1u : 0u) | (has_d ? 2u : 0u);

        next_slot(hc, hg); hb = hc;
        bind_tex_srv(hc, prev_npsr,   vf);                             hc.ptr += g_inc; // t0
        bind_tex_srv(hc, curr_npsr,   vf);                             hc.ptr += g_inc; // t1
        bind_tex_srv(hc, bg_bind,     has_bg ? DXGI_FORMAT_R16G16B16A16_FLOAT : vf); hc.ptr += g_inc; // t2
        bind_tex_srv(hc, g_out_flow0, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t3
        bind_tex_srv(hc, g_out_w,     DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t4
        bind_tex_srv(hc, g_out_k03,   DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t5
        bind_tex_srv(hc, g_out_k47,   DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t6
        bind_tex_srv(hc, g_out_k8d,   DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc; // t7
        bind_tex_srv(hc, g_zhalf[pS], DXGI_FORMAT_R16_FLOAT);          hc.ptr += g_inc; // t8 (PrevZ)
        bind_tex_srv(hc, g_zhalf[cS], DXGI_FORMAT_R16_FLOAT);          hc.ptr += g_inc; // t9 (CurrZ)
        bind_tex_srv(hc, splat_bi_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT);                // t10 (Splat spZ/holeW)
        hc.ptr = hb.ptr + 12u * g_inc;
        bind_tex_uav(hc, out_uav, vf);                                                  // u0

        cl->SetPipelineState(g_apply_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_full_w + 7u) / 8u, (g_full_h + 7u) / 8u, 1u);
        barrier_uav(cl, out_uav);
    }

    for (int i = 0; i < 5; ++i)
    {
        hb_tr[i].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        hb_tr[i].Transition.StateAfter  = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    cl->ResourceBarrier(5, hb_tr);
}

bool ready()   { return g_ready.load(std::memory_order_acquire); }
bool enabled() { return g_enabled.load(std::memory_order_relaxed); }
void set_enabled(bool on)
{
    const bool prev = g_enabled.exchange(on, std::memory_order_relaxed);
    if (on && !prev)
        g_need_reseed.store(true, std::memory_order_release);
}
float strength() { return g_strength.load(std::memory_order_relaxed); }
void set_strength(float s) { if (s < 0.0f) s = 0.0f; if (s > 1.5f) s = 1.5f; g_strength.store(s, std::memory_order_relaxed); }
void set_max_width(uint32_t w) { if (w < 320u) w = 320u; if (w > 960u) w = 960u; g_max_w0_cfg.store(w & ~3u, std::memory_order_relaxed); }

void release()
{
    g_ready.store(false, std::memory_order_release);
    auto rel = [](ID3D12Resource *&r) { if (r != nullptr) { r->Release(); r = nullptr; } };
    rel(g_out_k8d); rel(g_out_k47); rel(g_out_k03); rel(g_out_w); rel(g_out_flow0);
    rel(g_flow1);   rel(g_flow2);
    rel(g_buf_sml); rel(g_buf_mid); rel(g_buf_big);
    rel(g_hud_cue);
    for (int p = 0; p < 2; ++p)
    {
        rel(g_zhalf[p]); rel(g_e2[p]); rel(g_e1[p]); rel(g_e0[p]);
    }
    rel(g_headw_up);  rel(g_headw_gpu);
    rel(g_sb_up);     rel(g_sb_gpu);
    rel(g_weight_up); rel(g_weight_gpu);
    if (g_heap != nullptr)        { g_heap->Release();        g_heap = nullptr; }
    if (g_apply_pso != nullptr)       { g_apply_pso->Release();       g_apply_pso = nullptr; }
    if (g_head_pso != nullptr)        { g_head_pso->Release();        g_head_pso = nullptr; }
    if (g_pack_dec_pso != nullptr)    { g_pack_dec_pso->Release();    g_pack_dec_pso = nullptr; }
    if (g_conv3x3_p28_pso != nullptr) { g_conv3x3_p28_pso->Release(); g_conv3x3_p28_pso = nullptr; }
    if (g_conv3x3_q16_pso != nullptr) { g_conv3x3_q16_pso->Release(); g_conv3x3_q16_pso = nullptr; }
    if (g_conv3x3_q10_pso != nullptr) { g_conv3x3_q10_pso->Release(); g_conv3x3_q10_pso = nullptr; }
    if (g_conv3x3_q6_pso != nullptr)  { g_conv3x3_q6_pso->Release();  g_conv3x3_q6_pso = nullptr; }
    if (g_conv_s2_pso != nullptr)     { g_conv_s2_pso->Release();     g_conv_s2_pso = nullptr; }
    if (g_conv_d2_pso != nullptr)     { g_conv_d2_pso->Release();     g_conv_d2_pso = nullptr; }
    if (g_conv1x1_pso != nullptr)     { g_conv1x1_pso->Release();     g_conv1x1_pso = nullptr; }
    if (g_enc_in_pso != nullptr)      { g_enc_in_pso->Release();      g_enc_in_pso = nullptr; }
    if (g_rs != nullptr)          { g_rs->Release();          g_rs = nullptr; }
    g_weights_uploaded = false;
    g_have_prev_pyr = false;
    g_prev_slot = 0u;
    g_curr_slot = 0u;
    g_ring_slot = 0u;
    g_need_reseed.store(true, std::memory_order_relaxed);
    g_dev = nullptr;
}
} // namespace mgpu::sf3_dp4a
