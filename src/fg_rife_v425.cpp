// MGPU Bridge v1.2.0 — Native Pascal SM 6.4 DP4a RIFE v4.25-lite Runtime (59-layer IFNet_HDv3)
#include "fg_rife_v425.hpp"
#include "diag.hpp"

#include "shaders/rife_rgb_prep_cs.h"
#include "shaders/rife_conv_s2_cs.h"
#include "shaders/rife_conv3x3_cs.h"
#include "shaders/rife_conv3x3_wide_cs.h"
#include "shaders/rife_deconv4x4_cs.h"
#include "shaders/rife_pack_block_cs.h"
#include "shaders/rife_apply_cs.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <string>
#include <vector>

namespace mgpu::rife_v425
{
namespace
{
constexpr uint32_t kR425Magic     = 0x35323452u; // "R425"
constexpr uint32_t kR425Version   = 2u;          // v2: SmoothQuant per-channel scaling + full-HDR [0..1] calibration
constexpr uint32_t kNumLayers     = 59u; // 4 Head + 5 * 11 IFBlock layers
constexpr uint32_t kTotalSlots    = 4096u;
constexpr uint32_t kDescPerSlot   = 12u; // t0..t7 (8 SRVs) + u0..u3 (4 UAVs)

constexpr uint32_t kMaxWorkW      = 1280u;
constexpr uint32_t kMaxWorkH      = 720u;

// SmoothQuant per-channel divisors (MUST match convert_rife_v425_dp4a.py!)
constexpr float kFlowDiv[5] = { 1.0f, 4.0f, 8.0f, 16.0f, 48.0f };
constexpr float kFeatDiv[5] = { 1.0f, 2.0f, 2.0f,  2.0f,  2.0f };

// Official RIFE scale_list=[32,16,8,4,1] block dims (every dim divisible by 8!)
// Presets (zero-reallocation live switch in Num 0!):
//   0 = Turbo 4-Blk    (960x544, skips block4!)   [DEFAULT — ~2.5x-3x faster & +0.29 dB sharper than 5-blk FP32!]
//   1 = Turbo 4-Blk HQ (1280x720, skips block4!)
//   2 = Full 5-Blk     (960x544, all 5 blocks)
constexpr uint32_t kPresetWorkW[3]   = {  960u, 1280u,  960u };
constexpr uint32_t kPresetWorkH[3]   = {  544u,  720u,  544u };
constexpr uint32_t kPresetBlocks[3]  = {    4u,    4u,    5u };
constexpr uint32_t kPresetBW[3][5]   = {
    { 32u, 64u, 120u, 240u,  960u },
    { 40u, 80u, 160u, 320u, 1280u },
    { 32u, 64u, 120u, 240u,  960u },
};
constexpr uint32_t kPresetBH[3][5]   = {
    { 16u, 32u,  68u, 136u, 544u },
    { 24u, 48u,  88u, 184u, 720u },
    { 16u, 32u,  68u, 136u, 544u },
};
constexpr uint32_t kBlockC[5] = { 192u, 128u, 96u, 64u, 24u };

#pragma pack(push, 1)
struct FileHeader
{
    uint32_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t total_w4;
    uint32_t total_sb;
    uint32_t reserved;
};
struct LayerMeta
{
    uint32_t in_c;
    uint32_t out_c;
    uint32_t type;         // 0=3x3s1, 1=3x3s2, 2=deconv4x4
    uint32_t w4_off;
    uint32_t sb_off;
    float    act_in_scale;
    float    act_out_scale;
};
#pragma pack(pop)
static_assert(sizeof(FileHeader) == 24, "FileHeader");
static_assert(sizeof(LayerMeta)  == 28, "LayerMeta");

struct Cb12 { uint32_t v[12]; };
static_assert(sizeof(Cb12) == 48, "Cb12");

uint32_t f2u(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }

wchar_t g_override_path[MAX_PATH] = L"";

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

LayerMeta g_layers[kNumLayers] = {};
uint32_t  g_total_w4 = 0;
uint32_t  g_total_sb = 0;
bool      g_weights_uploaded = false;

std::atomic<bool> g_ready{false};
std::atomic<int>  g_scale_mode{0}; // 0 = Turbo 4-Blk (960x544) DEFAULT! 1 = Turbo 4-Blk HQ (1280x720), 2 = Full 5-Blk (960x544)

unsigned g_prev_slot = 0u;
unsigned g_curr_slot = 0u;
bool     g_have_prev = false;

ID3D12RootSignature  *g_rs = nullptr;
ID3D12PipelineState  *g_prep_pso   = nullptr;
ID3D12PipelineState  *g_s2_pso     = nullptr;
ID3D12PipelineState  *g_c3_pso     = nullptr;
ID3D12PipelineState  *g_c3w_pso    = nullptr;
ID3D12PipelineState  *g_deconv_pso = nullptr;
ID3D12PipelineState  *g_pack_pso   = nullptr;
ID3D12PipelineState  *g_apply_pso  = nullptr;

ID3D12DescriptorHeap *g_heap = nullptr;
UINT                  g_inc  = 0;
uint32_t              g_ring_slot = 0;

ID3D12Resource *g_weight_gpu = nullptr, *g_weight_up = nullptr;
ID3D12Resource *g_sb_gpu     = nullptr, *g_sb_up     = nullptr;

// Ping-pong encoded Head frames (rest NON_PIXEL_SHADER_RESOURCE)
ID3D12Resource *g_srgb[2] = {}; // kMaxWorkW x kMaxWorkH RGBA16F
ID3D12Resource *g_enc[2]  = {}; // kMaxWorkW x kMaxWorkH RGBA16F

// Two reusable INT8 ping-pong scratch buffers (sized for max block4 input: 1280*720*7 uints = 25.8 MB each)
constexpr uint32_t kScratchUints = kMaxWorkW * kMaxWorkH * 7u;
ID3D12Resource *g_buf_a = nullptr; // rest UNORDERED_ACCESS
ID3D12Resource *g_buf_b = nullptr; // rest UNORDERED_ACCESS

// Ping-pong cascade state textures (flow, mask, featA, featB) — rest UNORDERED_ACCESS
ID3D12Resource *g_flow[2]  = {}; // kMaxWorkW x kMaxWorkH RGBA16F
ID3D12Resource *g_mask[2]  = {}; // kMaxWorkW x kMaxWorkH R16_FLOAT
ID3D12Resource *g_featA[2] = {}; // (kMaxWorkW/2) x (kMaxWorkH/2) RGBA16F (only blocks 0..3 feed next block!)
ID3D12Resource *g_featB[2] = {}; // (kMaxWorkW/2) x (kMaxWorkH/2) RGBA16F
ID3D12Resource *g_dummy_tx = nullptr; // 1x1 RGBA16F fallback SRV (never sampled)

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
    g_dev->CreateShaderResourceView(res ? res : g_dummy_tx, &sd, hc);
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

bool make_uav_buf(uint64_t bytes, D3D12_RESOURCE_STATES init_st, ID3D12Resource **out)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = (bytes + 255ull) & ~255ull;
    d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN; d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return SUCCEEDED(g_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, init_st, nullptr, IID_PPV_ARGS(out)));
}

bool make_uav_tex(uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES init_st, ID3D12Resource **out)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = fmt; d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return SUCCEEDED(g_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, init_st, nullptr, IID_PPV_ARGS(out)));
}

bool make_upload_pair(const void *src, uint64_t bytes, ID3D12Resource **gpu_out, ID3D12Resource **up_out)
{
    const uint64_t aligned = (bytes + 255ull) & ~255ull;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = aligned; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN; d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_HEAP_PROPERTIES hp_def{}; hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;
    if (FAILED(g_dev->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &d,
                                              D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(gpu_out)))) return false;
    D3D12_HEAP_PROPERTIES hp_up{}; hp_up.Type = D3D12_HEAP_TYPE_UPLOAD;
    if (FAILED(g_dev->CreateCommittedResource(&hp_up, D3D12_HEAP_FLAG_NONE, &d,
                                              D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(up_out)))) return false;
    void *p = nullptr;
    if (FAILED((*up_out)->Map(0, nullptr, &p)) || p == nullptr) return false;
    std::memset(p, 0, (size_t)aligned);
    std::memcpy(p, src, (size_t)bytes);
    (*up_out)->Unmap(0, nullptr);
    return true;
}

bool make_pso(const void *bc, size_t bc_sz, ID3D12PipelineState **out)
{
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = g_rs;
    pd.CS.pShaderBytecode = bc;
    pd.CS.BytecodeLength = bc_sz;
    return SUCCEEDED(g_dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(out)));
}

bool load_weights(std::vector<uint8_t> &raw, wchar_t *found, size_t found_n)
{
    std::vector<std::wstring> cands;
    if (g_override_path[0] != L'\0') cands.push_back(g_override_path);
    wchar_t dir[MAX_PATH] = L"";
    if (module_dir(dir, MAX_PATH))
    {
        wchar_t p0[MAX_PATH], p1[MAX_PATH];
        _snwprintf_s(p0, MAX_PATH, _TRUNCATE, L"%lsmgpu_rife_v425_dp4a.bin", dir);
        _snwprintf_s(p1, MAX_PATH, _TRUNCATE, L"%lsmgpu\\mgpu_rife_v425_dp4a.bin", dir);
        cands.push_back(p0);
        cands.push_back(p1);
    }

    for (const auto &c : cands)
    {
        FILE *f = nullptr;
        if (_wfopen_s(&f, c.c_str(), L"rb") == 0 && f != nullptr)
        {
            fseek(f, 0, SEEK_END);
            const long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz > (long)sizeof(FileHeader) && sz < 32 * 1024 * 1024)
            {
                raw.resize((size_t)sz);
                const size_t got = fread(raw.data(), 1, (size_t)sz, f);
                fclose(f);
                if (got == (size_t)sz)
                {
                    wcscpy_s(found, found_n, c.c_str());
                    return true;
                }
            }
            else fclose(f);
        }
    }
    return false;
}

void ensure_uploaded(ID3D12GraphicsCommandList *cl)
{
    if (g_weights_uploaded) return;
    cl->CopyResource(g_weight_gpu, g_weight_up);
    cl->CopyResource(g_sb_gpu, g_sb_up);
    D3D12_RESOURCE_BARRIER b[2] = {};
    b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b[0].Transition.pResource = g_weight_gpu;
    b[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    b[1] = b[0];
    b[1].Transition.pResource = g_sb_gpu;
    cl->ResourceBarrier(2, b);
    g_weights_uploaded = true;
}

void dispatch_conv_s2(ID3D12GraphicsCommandList *cl, uint32_t layer_idx,
                      ID3D12Resource *in_buf, ID3D12Resource *out_buf,
                      uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h,
                      float out_inv_scale, uint32_t og_per_slice)
{
    const LayerMeta &m = g_layers[layer_idx];
    const uint32_t in_g  = m.in_c / 4u;
    const uint32_t out_g = m.out_c / 4u;
    const uint32_t slice = (og_per_slice > 0u && og_per_slice < out_g) ? og_per_slice : out_g;
    const uint32_t gz = (out_g + slice - 1u) / slice;

    D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
    next_slot(hc, hg);
    bind_buf_srv(hc, in_buf, in_w * in_h * in_g, 4u); hc.ptr += g_inc;
    bind_buf_srv(hc, g_weight_gpu, g_total_w4, 16u); hc.ptr += g_inc;
    bind_buf_srv(hc, g_sb_gpu, g_total_sb, 8u); hc.ptr += 6u * g_inc; // skip t3..t7 -> u0
    bind_buf_uav(hc, out_buf, out_w * out_h * out_g, 4u);

    Cb12 cb = {{ out_w, out_h, in_w, in_h, in_g, out_g, 0u, m.w4_off, m.sb_off, f2u(out_inv_scale), 0u, slice }};
    cl->SetPipelineState(g_s2_pso);
    cl->SetComputeRoot32BitConstants(0, 12, &cb, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch((out_w + 7u) / 8u, (out_h + 7u) / 8u, gz);
}

void dispatch_conv3x3(ID3D12GraphicsCommandList *cl, uint32_t layer_idx,
                      ID3D12Resource *in_buf, ID3D12Resource *out_buf,
                      uint32_t w, uint32_t h, bool use_res, float out_inv_scale, uint32_t og_per_slice)
{
    const LayerMeta &m = g_layers[layer_idx];
    const uint32_t in_g  = m.in_c / 4u;
    const uint32_t out_g = m.out_c / 4u;
    const uint32_t slice = (og_per_slice > 0u && og_per_slice < out_g) ? og_per_slice : out_g;
    const uint32_t gz = (out_g + slice - 1u) / slice;

    D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
    next_slot(hc, hg);
    bind_buf_srv(hc, in_buf, w * h * in_g, 4u); hc.ptr += g_inc;
    bind_buf_srv(hc, g_weight_gpu, g_total_w4, 16u); hc.ptr += g_inc;
    bind_buf_srv(hc, g_sb_gpu, g_total_sb, 8u); hc.ptr += 6u * g_inc;
    bind_buf_uav(hc, out_buf, w * h * out_g, 4u);

    Cb12 cb = {{ w, h, w, h, in_g, out_g, use_res ? 4u : 0u, m.w4_off, m.sb_off, f2u(out_inv_scale), f2u(m.act_in_scale), slice }};
    if (in_g > 16u)
    {
        cl->SetPipelineState(g_c3w_pso);
        cl->SetComputeRoot32BitConstants(0, 12, &cb, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((w + 7u) / 8u, (h + 7u) / 8u, gz);
    }
    else
    {
        cl->SetPipelineState(g_c3_pso);
        cl->SetComputeRoot32BitConstants(0, 12, &cb, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((w + 15u) / 16u, (h + 15u) / 16u, gz);
    }
}
} // namespace

void set_weight_path_override(const wchar_t *path)
{
    if (path != nullptr) wcscpy_s(g_override_path, MAX_PATH, path);
    else g_override_path[0] = L'\0';
}

bool ready() { return g_ready.load(std::memory_order_acquire); }
int  scale_mode() { return g_scale_mode.load(std::memory_order_relaxed); }
void set_scale_mode(int mode)
{
    if (mode < 0) mode = 0;
    if (mode > 2) mode = 2;
    g_scale_mode.store(mode, std::memory_order_relaxed);
}
const char *scale_mode_label(int mode)
{
    switch (mode)
    {
    case 1:  return "Turbo 4-Blk HQ (720p)";
    case 2:  return "Full 5-Blk (960p)";
    default: return "Turbo 4-Blk (960p)";
    }
}

bool create(ID3D12Device *dev, uint32_t full_w, uint32_t full_h, DXGI_FORMAT fmt)
{
    release();
    if (dev == nullptr || full_w == 0u || full_h == 0u) return false;
    g_dev = dev;
    g_full_w = full_w;
    g_full_h = full_h;
    g_fmt = view_format(fmt);

    std::vector<uint8_t> raw;
    wchar_t found[MAX_PATH] = L"";
    if (!load_weights(raw, found, MAX_PATH))
    {
        mgpu::diag::warn("[MGPU][RIFE] mgpu_rife_v425_dp4a.bin not found — RIFE v4.25-lite standby (falling back to Engine 0).");
        return false;
    }

    FileHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    if (hdr.magic != kR425Magic || hdr.version != kR425Version || hdr.num_layers != kNumLayers)
    {
        mgpu::diag::warn("[MGPU][RIFE] Invalid R425 binary header — RIFE v4.25-lite disabled.");
        return false;
    }
    const size_t meta_off = sizeof(FileHeader);
    const size_t w4_off   = meta_off + (size_t)hdr.num_layers * sizeof(LayerMeta);
    const size_t w4_bytes = (size_t)hdr.total_w4 * 16u;
    const size_t sb_off   = w4_off + w4_bytes;
    const size_t sb_bytes = (size_t)hdr.total_sb * 8u;
    if (sb_off + sb_bytes > raw.size())
    {
        mgpu::diag::warn("[MGPU][RIFE] Truncated R425 binary payload — RIFE v4.25-lite disabled.");
        return false;
    }
    std::memcpy(g_layers, raw.data() + meta_off, sizeof(g_layers));
    g_total_w4 = hdr.total_w4;
    g_total_sb = hdr.total_sb;

    // Shared Root Signature: 12 root constants (b0) + 8 SRVs (t0..t7) + 4 UAVs (u0..u3) + static linear clamp sampler (s0)
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 8;
    ranges[0].BaseShaderRegister = 0;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = 4;
    ranges[1].BaseShaderRegister = 0;
    ranges[1].OffsetInDescriptorsFromTableStart = 8;

    D3D12_ROOT_PARAMETER params[2] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 12;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 2;
    params[1].DescriptorTable.pDescriptorRanges = ranges;

    D3D12_STATIC_SAMPLER_DESC samp{};
    samp.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    samp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.ShaderRegister = 0;
    samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 2; rsd.pParameters = params;
    rsd.NumStaticSamplers = 1; rsd.pStaticSamplers = &samp;

    ID3DBlob *sig = nullptr, *err = nullptr;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err)))
    {
        if (err) err->Release();
        release(); return false;
    }
    const bool rs_ok = SUCCEEDED(g_dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_rs)));
    sig->Release();
    if (!rs_ok) { release(); return false; }

    if (!make_pso(g_rife_rgb_prep_cs,    sizeof(g_rife_rgb_prep_cs),    &g_prep_pso)   ||
        !make_pso(g_rife_conv_s2_cs,     sizeof(g_rife_conv_s2_cs),     &g_s2_pso)     ||
        !make_pso(g_rife_conv3x3_cs,     sizeof(g_rife_conv3x3_cs),     &g_c3_pso)     ||
        !make_pso(g_rife_conv3x3_wide_cs,sizeof(g_rife_conv3x3_wide_cs),&g_c3w_pso)    ||
        !make_pso(g_rife_deconv4x4_cs,   sizeof(g_rife_deconv4x4_cs),   &g_deconv_pso) ||
        !make_pso(g_rife_pack_block_cs,  sizeof(g_rife_pack_block_cs),  &g_pack_pso)   ||
        !make_pso(g_rife_apply_cs,       sizeof(g_rife_apply_cs),       &g_apply_pso))
    {
        mgpu::diag::warn("[MGPU][RIFE] Failed creating SM 6.4 DP4a compute PSO (check GPU SM 6.4 / dxc support).");
        release(); return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = kTotalSlots * kDescPerSlot;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(g_dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_heap)))) { release(); return false; }
    g_inc = g_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    if (!make_upload_pair(raw.data() + w4_off, w4_bytes, &g_weight_gpu, &g_weight_up) ||
        !make_upload_pair(raw.data() + sb_off, sb_bytes, &g_sb_gpu, &g_sb_up))
    {
        release(); return false;
    }

    // Allocate fixed max-sized buffers (supports zero-reallocation live switching Fast/Balanced/High!)
    if (!make_uav_buf((uint64_t)kScratchUints * 4ull, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_buf_a) ||
        !make_uav_buf((uint64_t)kScratchUints * 4ull, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_buf_b) ||
        !make_uav_tex(1u, 1u, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &g_dummy_tx))
    {
        release(); return false;
    }
    for (int i = 0; i < 2; ++i)
    {
        if (!make_uav_tex(kMaxWorkW, kMaxWorkH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &g_srgb[i]) ||
            !make_uav_tex(kMaxWorkW, kMaxWorkH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &g_enc[i])  ||
            !make_uav_tex(kMaxWorkW, kMaxWorkH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_flow[i]) ||
            !make_uav_tex(kMaxWorkW, kMaxWorkH, DXGI_FORMAT_R16_FLOAT,          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_mask[i]) ||
            !make_uav_tex(kMaxWorkW / 2u, kMaxWorkH / 2u, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_featA[i]) ||
            !make_uav_tex(kMaxWorkW / 2u, kMaxWorkH / 2u, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &g_featB[i]))
        {
            release(); return false;
        }
    }

    g_weights_uploaded = false;
    g_prev_slot = 0u; g_curr_slot = 0u; g_have_prev = false;
    g_ring_slot = 0u;
    g_ready.store(true, std::memory_order_release);

    char msg[360];
    snprintf(msg, sizeof msg,
             "[MGPU][RIFE] RIFE v4.25-lite SM 6.4 DP4a READY (%u layers, %.2f MB weights, %ls, preset=%s, %ux%u HDR-safe warp).",
             kNumLayers, (double)raw.size() / (1024.0 * 1024.0), found,
             scale_mode_label(g_scale_mode.load(std::memory_order_relaxed)), full_w, full_h);
    mgpu::diag::info(msg);
    return true;
}

void release()
{
    g_ready.store(false, std::memory_order_release);
    auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
    for (int i = 0; i < 2; ++i)
    {
        rel(g_srgb[i]); rel(g_enc[i]);
        rel(g_flow[i]); rel(g_mask[i]);
        rel(g_featA[i]); rel(g_featB[i]);
    }
    rel(g_dummy_tx);
    rel(g_buf_a); rel(g_buf_b);
    rel(g_sb_up); rel(g_sb_gpu);
    rel(g_weight_up); rel(g_weight_gpu);
    rel(g_heap);
    rel(g_apply_pso); rel(g_pack_pso); rel(g_deconv_pso);
    rel(g_c3w_pso); rel(g_c3_pso); rel(g_s2_pso); rel(g_prep_pso);
    rel(g_rs);
    g_dev = nullptr;
    g_weights_uploaded = false;
    g_have_prev = false;
}

void encode_curr_frame(ID3D12GraphicsCommandList *cl, ID3D12Resource *curr_npsr, bool is_hdr10_pq, bool reset)
{
    if (!g_ready.load(std::memory_order_acquire) || cl == nullptr || curr_npsr == nullptr) return;
    ensure_uploaded(cl);

    const int pm = g_scale_mode.load(std::memory_order_relaxed);
    const uint32_t ww = kPresetWorkW[pm];
    const uint32_t wh = kPresetWorkH[pm];
    const uint32_t hw = ww / 2u;
    const uint32_t hh = wh / 2u;

    const unsigned next_curr = g_have_prev ? (1u - g_curr_slot) : 0u;
    if (g_have_prev && !reset) g_prev_slot = g_curr_slot;
    g_curr_slot = next_curr;

    ID3D12DescriptorHeap *heaps[1] = { g_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_rs);

    barrier_tr(cl, g_srgb[g_curr_slot], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_enc[g_curr_slot],  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // 1. RGB Prep -> g_srgb[curr] (RGBA16F) + g_buf_a (packed INT8 for encode.cnn0)
    const uint32_t mode_tf = (g_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 2u : (is_hdr10_pq ? 1u : 0u);
    {
        D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
        next_slot(hc, hg);
        bind_tex_srv(hc, curr_npsr, g_fmt); hc.ptr += 8u * g_inc;
        bind_tex_uav(hc, g_srgb[g_curr_slot], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
        bind_buf_uav(hc, g_buf_a, ww * wh, 4u);
        Cb12 cb = {{ ww, wh, g_full_w, g_full_h, mode_tf, f2u(1.0f / g_layers[0].act_in_scale), 0u, 0u, 0u, 0u, 0u, 0u }};
        cl->SetPipelineState(g_prep_pso);
        cl->SetComputeRoot32BitConstants(0, 12, &cb, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((ww + 7u) / 8u, (wh + 7u) / 8u, 1u);
    }
    barrier_tr(cl, g_buf_a, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // 2. encode.cnn0 (4->16, s=2): g_buf_a -> g_buf_b
    dispatch_conv_s2(cl, 0u, g_buf_a, g_buf_b, ww, wh, hw, hh, 1.0f / g_layers[1].act_in_scale, 4u);
    barrier_tr(cl, g_buf_a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // 3. encode.cnn1 (16->16, s=1): g_buf_b -> g_buf_a
    dispatch_conv3x3(cl, 1u, g_buf_b, g_buf_a, hw, hh, false, 1.0f / g_layers[2].act_in_scale, 4u);
    barrier_tr(cl, g_buf_b, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_a, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // 4. encode.cnn2 (16->16, s=1): g_buf_a -> g_buf_b
    dispatch_conv3x3(cl, 2u, g_buf_a, g_buf_b, hw, hh, false, 1.0f / g_layers[3].act_in_scale, 4u);
    barrier_tr(cl, g_buf_a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // 5. encode.cnn3 (16->4, deconv4x4 s=2): g_buf_b -> g_enc[curr] (RGBA16F)
    {
        const LayerMeta &m = g_layers[3];
        D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
        next_slot(hc, hg);
        bind_buf_srv(hc, g_buf_b, hw * hh * 4u, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_weight_gpu, g_total_w4, 16u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_sb_gpu, g_total_sb, 8u); hc.ptr += g_inc;
        bind_tex_srv(hc, g_dummy_tx, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 5u * g_inc;
        bind_tex_uav(hc, g_enc[g_curr_slot], DXGI_FORMAT_R16G16B16A16_FLOAT);
        Cb12 cb = {{ hw, hh, 4u, 1u, 0u, 0u, m.w4_off, m.sb_off, f2u(1.0f), f2u(1.0f), 0u, 0u }};
        cl->SetPipelineState(g_deconv_pso);
        cl->SetComputeRoot32BitConstants(0, 12, &cb, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((hw * 2u + 7u) / 8u, (hh * 2u + 7u) / 8u, 1u);
    }
    barrier_tr(cl, g_buf_b, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_srgb[g_curr_slot], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_enc[g_curr_slot],  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    if (!g_have_prev || reset) g_prev_slot = g_curr_slot;
    g_have_prev = true;
}

void synthesize_subframe(ID3D12GraphicsCommandList *cl, ID3D12Resource *out_uav,
                         ID3D12Resource *prev_npsr, ID3D12Resource *curr_npsr,
                         float t, float hud_guard, bool reset)
{
    if (!g_ready.load(std::memory_order_acquire) || !g_have_prev ||
        cl == nullptr || out_uav == nullptr || prev_npsr == nullptr || curr_npsr == nullptr) return;
    ensure_uploaded(cl);

    const int pm = g_scale_mode.load(std::memory_order_relaxed);
    const uint32_t ww = kPresetWorkW[pm];
    const uint32_t wh = kPresetWorkH[pm];
    const uint32_t n_blocks = kPresetBlocks[pm];
    const unsigned ps = reset ? g_curr_slot : g_prev_slot;
    const unsigned cs = g_curr_slot;

    ID3D12DescriptorHeap *heaps[1] = { g_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_rs);

    unsigned cur_st = 0u; // ping-pong index for g_flow/g_mask/g_featA/g_featB
    for (uint32_t bi = 0u; bi < n_blocks; ++bi)
    {
        const uint32_t bw = kPresetBW[pm][bi];
        const uint32_t bh = kPresetBH[pm][bi];
        const uint32_t h1w = bw / 2u, h1h = bh / 2u;
        const uint32_t h2w = bw / 4u, h2h = bh / 4u;
        const uint32_t base_l = 4u + bi * 11u;
        const float sx = (float)ww / (float)bw;
        const float sy = (float)wh / (float)bh;
        const unsigned nxt_st = 1u - cur_st;

        const uint32_t prev_bw = (bi > 0u) ? kPresetBW[pm][bi - 1u] : 0u;
        const uint32_t prev_bh = (bi > 0u) ? kPresetBH[pm][bi - 1u] : 0u;

        // 1. Pack block input (g_buf_a)
        {
            D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
            next_slot(hc, hg);
            bind_tex_srv(hc, g_srgb[ps], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_srv(hc, g_srgb[cs], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_srv(hc, g_enc[ps],  DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_srv(hc, g_enc[cs],  DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_srv(hc, (bi > 0u) ? g_flow[cur_st]  : g_dummy_tx, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_srv(hc, (bi > 0u) ? g_mask[cur_st]  : g_dummy_tx, (bi > 0u) ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_srv(hc, (bi > 0u) ? g_featA[cur_st] : g_dummy_tx, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_srv(hc, (bi > 0u) ? g_featB[cur_st] : g_dummy_tx, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_buf_uav(hc, g_buf_a, bw * bh * ((bi == 0u) ? 4u : 7u), 4u);

            const float fl_inv_div = 1.0f / kFlowDiv[bi];
            const float ft_inv_div = 1.0f / kFeatDiv[bi];
            Cb12 cb = {{ bw, bh, (bi == 0u) ? 0u : 1u, prev_bw,
                         f2u(t), f2u(1.0f / g_layers[base_l].act_in_scale),
                         f2u((float)ww), f2u((float)wh),
                         f2u((1.0f / sx) * fl_inv_div), f2u((1.0f / sy) * fl_inv_div),
                         prev_bh, f2u(ft_inv_div) }};
            cl->SetPipelineState(g_pack_pso);
            cl->SetComputeRoot32BitConstants(0, 12, &cb, 0);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch((bw + 7u) / 8u, (bh + 7u) / 8u, 1u);
        }
        barrier_tr(cl, g_buf_a, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // 2. conv0.0 (s=2): g_buf_a -> g_buf_b
        const uint32_t og_slice_s2 = (bi <= 1u) ? 4u : 8u;
        dispatch_conv_s2(cl, base_l + 0u, g_buf_a, g_buf_b, bw, bh, h1w, h1h, 1.0f / g_layers[base_l + 1u].act_in_scale, og_slice_s2);
        barrier_tr(cl, g_buf_a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        barrier_tr(cl, g_buf_b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // 3. conv0.1 (s=2): g_buf_b -> g_buf_a
        dispatch_conv_s2(cl, base_l + 1u, g_buf_b, g_buf_a, h1w, h1h, h2w, h2h, 1.0f / g_layers[base_l + 2u].act_in_scale, og_slice_s2);
        barrier_tr(cl, g_buf_b, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        barrier_tr(cl, g_buf_a, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // 4. 8x ResConv (with pre-folded beta + LeakyReLU(0.2)) ping-ponging g_buf_a <-> g_buf_b
        //    block0..2 (inG>16): wide 10x10 single-load kernel, og_slice=8 (6x-8x fewer halo loads!)
        //    block3..4 (inG<=16): QUAD_2X2 fast kernel, og_slice=8 (block3) / 6 (block4 = all og!)
        const uint32_t og_slice_r = 8u;
        ID3D12Resource *in_r = g_buf_a;
        ID3D12Resource *ou_r = g_buf_b;
        for (uint32_t ri = 0u; ri < 8u; ++ri)
        {
            const uint32_t li = base_l + 2u + ri;
            const uint32_t next_li = li + 1u;
            dispatch_conv3x3(cl, li, in_r, ou_r, h2w, h2h, true, 1.0f / g_layers[next_li].act_in_scale, og_slice_r);
            barrier_tr(cl, in_r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            barrier_tr(cl, ou_r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            std::swap(in_r, ou_r);
        }

        // 5. lastconv (zero-spill shared-halo 4-parity deconv4x4 + fused PixelShuffle(2))
        //    gMode = 2u on final block4 skips unused feat0..7 (saves 62% of block4.lastconv!).
        const LayerMeta &ml = g_layers[base_l + 10u];
        {
            D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
            next_slot(hc, hg);
            bind_buf_srv(hc, in_r, h2w * h2h * (ml.in_c / 4u), 4u); hc.ptr += g_inc;
            bind_buf_srv(hc, g_weight_gpu, g_total_w4, 16u); hc.ptr += g_inc;
            bind_buf_srv(hc, g_sb_gpu, g_total_sb, 8u); hc.ptr += g_inc;
            bind_tex_srv(hc, (bi > 0u) ? g_flow[cur_st] : g_dummy_tx, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += 5u * g_inc;
            bind_tex_uav(hc, g_flow[nxt_st],  DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_uav(hc, g_mask[nxt_st],  DXGI_FORMAT_R16_FLOAT);          hc.ptr += g_inc;
            bind_tex_uav(hc, g_featA[nxt_st], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
            bind_tex_uav(hc, g_featB[nxt_st], DXGI_FORMAT_R16G16B16A16_FLOAT);

            const float pf_max_u = (bi > 0u) ? (((float)prev_bw - 0.5f) / (float)kMaxWorkW) : 0.0f;
            const float pf_max_v = (bi > 0u) ? (((float)prev_bh - 0.5f) / (float)kMaxWorkH) : 0.0f;
            const uint32_t dec_mode = (bi + 1u == n_blocks) ? 2u : 1u;
            Cb12 cb = {{ h2w, h2h, ml.in_c / 4u, 13u, dec_mode, (bi > 0u) ? 1u : 0u, ml.w4_off, ml.sb_off, f2u(sx), f2u(sy), f2u(pf_max_u), f2u(pf_max_v) }};
            cl->SetPipelineState(g_deconv_pso);
            cl->SetComputeRoot32BitConstants(0, 12, &cb, 0);
            cl->SetComputeRootDescriptorTable(1, hg);
            cl->Dispatch((h2w * 2u + 7u) / 8u, (h2h * 2u + 7u) / 8u, 1u);
        }
        barrier_tr(cl, in_r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (bi > 0u)
        {
            barrier_tr(cl, g_flow[cur_st],  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            barrier_tr(cl, g_mask[cur_st],  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            barrier_tr(cl, g_featA[cur_st], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            barrier_tr(cl, g_featB[cur_st], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        barrier_tr(cl, g_flow[nxt_st],  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        barrier_tr(cl, g_mask[nxt_st],  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        barrier_tr(cl, g_featA[nxt_st], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        barrier_tr(cl, g_featB[nxt_st], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cur_st = nxt_st;
    }

    // 6. Native Full-Res HDR-safe Backwarp + Sigmoid Occlusion Blend + Static HUD Guard!
    {
        D3D12_CPU_DESCRIPTOR_HANDLE hc; D3D12_GPU_DESCRIPTOR_HANDLE hg;
        next_slot(hc, hg);
        bind_tex_srv(hc, prev_npsr, g_fmt); hc.ptr += g_inc;
        bind_tex_srv(hc, curr_npsr, g_fmt); hc.ptr += g_inc;
        bind_tex_srv(hc, g_flow[cur_st], DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
        bind_tex_srv(hc, g_mask[cur_st], DXGI_FORMAT_R16_FLOAT); hc.ptr += 5u * g_inc;
        bind_tex_uav(hc, out_uav, g_fmt);

        const float last_bw = (float)kPresetBW[pm][n_blocks - 1u];
        const float last_bh = (float)kPresetBH[pm][n_blocks - 1u];
        Cb12 cb = {{ g_full_w, g_full_h,
                     f2u((float)g_full_w / (float)ww), f2u((float)g_full_h / (float)wh),
                     f2u(hud_guard), f2u(t),
                     f2u(1.0f / (float)g_full_w), f2u(1.0f / (float)g_full_h),
                     f2u(last_bw), f2u(last_bh), 0u, 0u }};
        cl->SetPipelineState(g_apply_pso);
        cl->SetComputeRoot32BitConstants(0, 12, &cb, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_full_w + 7u) / 8u, (g_full_h + 7u) / 8u, 1u);
    }

    // Restore cascade textures to UNORDERED_ACCESS for next subframe!
    barrier_tr(cl, g_flow[cur_st],  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_mask[cur_st],  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_featA[cur_st], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_featB[cur_st], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}
} // namespace mgpu::rife_v425
