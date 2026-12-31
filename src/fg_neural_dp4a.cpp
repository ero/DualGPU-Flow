// MGPU NeuralWarp v0.9.0 — Phase 3: Native Pascal INT8 DP4a Disocclusion & Edge Refiner (HLSL SM 6.4 dot4add_i8packed)
// Zero runtime dxcompiler.dll dependency: all 5 SM 6.4 DXIL compute shaders are precompiled at build time into src/shaders/*_cs.h.
// Loads QAT-trained per-channel INT8 weights from mgpu_refiner_dp4a.bin (~62 KB, fits 100% in GTX 1060 1.5 MB L2 cache!).
#include "fg_neural_dp4a.hpp"
#include "diag.hpp"

#include "shaders/dp4a_extract_cs.h"
#include "shaders/dp4a_conv3x3_cs.h"
#include "shaders/dp4a_up_fuse_cs.h"
#include "shaders/dp4a_head_cs.h"
#include "shaders/dp4a_apply_cs.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <vector>

namespace mgpu::dp4a_refiner
{
namespace
{
#pragma pack(push, 1)
struct Dp4aBinHeader
{
    uint32_t magic;            // 0x34415044 ("DPA4")
    uint32_t version;          // 1
    uint32_t numLayers;        // 10
    uint32_t totalWeightU32;
    uint32_t totalSbF2;
    uint32_t payloadCrc32;
    float    maxDelta;
    float    leaky;
    float    actScale[10];     // [0]=input, [1..9]=a0..a8
    uint32_t wOff[10];
    uint32_t sbOff[10];
};
#pragma pack(pop)
static_assert(sizeof(Dp4aBinHeader) == 152, "Dp4aBinHeader layout mismatch");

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

uint32_t crc32_ieee(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i)
    {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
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
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:    return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:    return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:return DXGI_FORMAT_R16G16B16A16_FLOAT;
    default: return f;
    }
}

ID3D12Device *g_dev = nullptr;
uint32_t g_full_w = 0, g_full_h = 0;
DXGI_FORMAT g_fmt = DXGI_FORMAT_UNKNOWN;
uint32_t g_w0 = 0, g_h0 = 0;
uint32_t g_w1 = 0, g_h1 = 0;
uint32_t g_w2 = 0, g_h2 = 0;
uint32_t g_tx0 = 0, g_ty0 = 0;

Dp4aBinHeader g_hdr{};
bool g_weights_uploaded = false;

ID3D12RootSignature *g_rs = nullptr;
ID3D12PipelineState *g_extract_pso = nullptr;
ID3D12PipelineState *g_conv3x3_pso = nullptr;
ID3D12PipelineState *g_upfuse_pso = nullptr;
ID3D12PipelineState *g_head_pso = nullptr;
ID3D12PipelineState *g_apply_pso = nullptr;

// Descriptor heap: 384 slots x 8 descriptors (t0..t5 [0..5], u0..u1 [6..7]) = 3072 descriptors
constexpr uint32_t kTotalSlots = 384u;
constexpr uint32_t kDescPerSlot = 8u;
ID3D12DescriptorHeap *g_heap = nullptr;
UINT g_inc = 0;
uint32_t g_ring_slot = 0;

// Weight & scale/bias buffers (uploaded once on first evaluate)
ID3D12Resource *g_weight_gpu = nullptr;
ID3D12Resource *g_weight_up  = nullptr;
ID3D12Resource *g_sb_gpu     = nullptr;
ID3D12Resource *g_sb_up      = nullptr;

// Intermediate activation buffers (DEFAULT heap, rest UNORDERED_ACCESS, ~8 MB total)
ID3D12Resource *g_buf_in    = nullptr; // w0*h0*4 uint32
ID3D12Resource *g_buf_f0    = nullptr; // w0*h0*4 uint32
ID3D12Resource *g_buf_f1    = nullptr; // w1*h1*8 uint32
ID3D12Resource *g_buf_f2    = nullptr; // w1*h1*8 uint32
ID3D12Resource *g_buf_f3    = nullptr; // w2*h2*12 uint32
ID3D12Resource *g_buf_f4    = nullptr; // w2*h2*8 uint32
ID3D12Resource *g_tile_mask = nullptr; // tx0*ty0 uint32
ID3D12Resource *g_delta_q   = nullptr; // w0 x h0 RGBA16F

std::atomic<bool>  g_ready{false};
std::atomic<bool>  g_enabled{true};
std::atomic<float> g_strength{1.0f};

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

bool make_uav_buffer(uint64_t bytes, ID3D12Resource **out)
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
                                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(out)));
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
    _snwprintf_s(cands[0], MAX_PATH, _TRUNCATE, L"%lsmgpu_refiner_dp4a.bin", dir);
    _snwprintf_s(cands[1], MAX_PATH, _TRUNCATE, L"%lsmgpu\\mgpu_refiner_dp4a.bin", dir);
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
    if (sz < (long)sizeof(Dp4aBinHeader) || sz > 16 * 1024 * 1024) { fclose(f); return false; }
    raw.resize((size_t)sz);
    const size_t got = fread(raw.data(), 1, (size_t)sz, f);
    fclose(f);
    return got == (size_t)sz;
}
} // namespace

bool create(ID3D12Device *dev, uint32_t full_w, uint32_t full_h, DXGI_FORMAT fmt)
{
    release();
    if (dev == nullptr || full_w == 0u || full_h == 0u) return false;

    // 1. Verify hardware SM 6.4+ support (Pascal GP106 GTX 1060 reports SM 6.6!)
    D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_6 };
    if (FAILED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm)) ||
        sm.HighestShaderModel < D3D_SHADER_MODEL_6_4)
    {
        mgpu::diag::warn("[MGPU][DP4A] GPU 1 does not report DX12 SM 6.4+ -> Neural DP4a Refiner disabled.");
        return false;
    }

    // 2. Load & CRC-verify QAT-trained INT8 weights (mgpu_refiner_dp4a.bin)
    std::vector<uint8_t> raw;
    wchar_t wpath[MAX_PATH] = L"";
    if (!load_weights_file(raw, wpath, MAX_PATH))
    {
        mgpu::diag::warn("[MGPU][DP4A] mgpu_refiner_dp4a.bin not found beside addon -> Neural DP4a Refiner standby (FlowGen v3.0 active).");
        return false;
    }
    std::memcpy(&g_hdr, raw.data(), sizeof(Dp4aBinHeader));
    const size_t w_bytes  = (size_t)g_hdr.totalWeightU32 * 4u;
    const size_t sb_bytes = (size_t)g_hdr.totalSbF2 * 8u;
    if (g_hdr.magic != 0x34415044u || g_hdr.version != 1u || g_hdr.numLayers != 10u ||
        raw.size() != sizeof(Dp4aBinHeader) + w_bytes + sb_bytes)
    {
        mgpu::diag::error("[MGPU][DP4A] mgpu_refiner_dp4a.bin header/size invalid -> DP4a Refiner disabled.");
        return false;
    }
    const uint32_t crc = crc32_ieee(raw.data() + sizeof(Dp4aBinHeader), w_bytes + sb_bytes);
    if (crc != g_hdr.payloadCrc32)
    {
        mgpu::diag::error("[MGPU][DP4A] mgpu_refiner_dp4a.bin CRC32 mismatch -> DP4a Refiner disabled.");
        return false;
    }

    g_dev = dev;
    g_full_w = full_w; g_full_h = full_h; g_fmt = fmt;

    // Quarter-res L0 (capped at 480 wide) -> L1 (240x135) -> L2 (120x68)
    g_w0 = (full_w + 3u) / 4u; g_h0 = (full_h + 3u) / 4u;
    if (g_w0 > 480u)
    {
        g_h0 = (uint32_t)(((uint64_t)full_h * 480ull + full_w / 2u) / full_w);
        g_w0 = 480u;
    }
    if (g_w0 < 32u) g_w0 = 32u;
    if (g_h0 < 32u) g_h0 = 32u;
    g_w1 = (g_w0 + 1u) / 2u; g_h1 = (g_h0 + 1u) / 2u;
    g_w2 = (g_w1 + 1u) / 2u; g_h2 = (g_h1 + 1u) / 2u;
    g_tx0 = (g_w0 + 7u) / 8u; g_ty0 = (g_h0 + 7u) / 8u;

    // 3. Root signature (12 root constants + 6 SRVs t0..t5 + 2 UAVs u0..u1 + static linear clamp sampler)
    D3D12_DESCRIPTOR_RANGE rng[2] = {};
    rng[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    rng[0].NumDescriptors = 6;
    rng[0].BaseShaderRegister = 0;
    rng[0].OffsetInDescriptorsFromTableStart = 0;
    rng[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    rng[1].NumDescriptors = 2;
    rng[1].BaseShaderRegister = 0;
    rng[1].OffsetInDescriptorsFromTableStart = 6;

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

    auto make_pso = [&](const unsigned char *bc, size_t len, const char *name, ID3D12PipelineState **out) -> bool
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = g_rs;
        pd.CS.pShaderBytecode = bc;
        pd.CS.BytecodeLength  = len;
        const HRESULT chr = g_dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(out));
        if (FAILED(chr) || *out == nullptr)
        {
            char msg[260];
            snprintf(msg, sizeof msg, "[MGPU][DP4A] CreateComputePipelineState(%s) FAILED hr=0x%08X", name, (unsigned)chr);
            mgpu::diag::error(msg);
            return false;
        }
        return true;
    };

    if (!make_pso(kDp4aExtractCS, sizeof(kDp4aExtractCS), "dp4a_extract", &g_extract_pso) ||
        !make_pso(kDp4aConv3x3CS, sizeof(kDp4aConv3x3CS), "dp4a_conv3x3", &g_conv3x3_pso) ||
        !make_pso(kDp4aUpFuseCS,  sizeof(kDp4aUpFuseCS),  "dp4a_up_fuse", &g_upfuse_pso)  ||
        !make_pso(kDp4aHeadCS,    sizeof(kDp4aHeadCS),    "dp4a_head",    &g_head_pso)    ||
        !make_pso(kDp4aApplyCS,   sizeof(kDp4aApplyCS),   "dp4a_apply",   &g_apply_pso))
    {
        release();
        return false;
    }

    // 4. Allocate descriptor heap, weight upload pairs & intermediate activation buffers (~8 MB VRAM total!)
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = kTotalSlots * kDescPerSlot;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(g_dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_heap)))) { release(); return false; }
    g_inc = g_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    const uint8_t *w_ptr  = raw.data() + sizeof(Dp4aBinHeader);
    const uint8_t *sb_ptr = w_ptr + w_bytes;
    if (!make_uploaded_pair(w_ptr, w_bytes, &g_weight_gpu, &g_weight_up) ||
        !make_uploaded_pair(sb_ptr, sb_bytes, &g_sb_gpu, &g_sb_up))
    {
        release();
        return false;
    }
    g_weights_uploaded = false;

    if (!make_uav_buffer((uint64_t)g_w0 * g_h0 * 4u * 4u, &g_buf_in) ||
        !make_uav_buffer((uint64_t)g_w0 * g_h0 * 4u * 4u, &g_buf_f0) ||
        !make_uav_buffer((uint64_t)g_w1 * g_h1 * 8u * 4u, &g_buf_f1) ||
        !make_uav_buffer((uint64_t)g_w1 * g_h1 * 8u * 4u, &g_buf_f2) ||
        !make_uav_buffer((uint64_t)g_w2 * g_h2 * 12u * 4u, &g_buf_f3) ||
        !make_uav_buffer((uint64_t)g_w2 * g_h2 * 8u * 4u, &g_buf_f4) ||
        !make_uav_buffer((uint64_t)g_tx0 * g_ty0 * 4u,    &g_tile_mask))
    {
        release();
        return false;
    }

    {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC td{};
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        td.Width = g_w0; td.Height = g_h0; td.DepthOrArraySize = 1; td.MipLevels = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        td.SampleDesc.Count = 1;
        td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (FAILED(g_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_delta_q))))
        {
            release();
            return false;
        }
    }

    g_ready.store(true, std::memory_order_release);
    char msg[420];
    snprintf(msg, sizeof msg,
             "[MGPU][DP4A] MGPU-Refiner-DP4a READY (SM 0x%X dot4add_i8packed): %ux%u -> L0 %ux%u / L1 %ux%u / L2 %ux%u | "
             "weights=%u B (L2-resident!) crc=0x%08X | sparse-tile gated + HUD-safe.",
             (unsigned)sm.HighestShaderModel, full_w, full_h, g_w0, g_h0, g_w1, g_h1, g_w2, g_h2,
             (unsigned)w_bytes, crc);
    mgpu::diag::info(msg);
    return true;
}

void evaluate(ID3D12GraphicsCommandList *cl,
              ID3D12Resource *synth_uav,
              ID3D12Resource *prev_npsr,
              ID3D12Resource *curr_npsr,
              ID3D12Resource *splat_bi_npsr,
              ID3D12Resource *flow_meta_npsr,
              ID3D12Resource *depth_npsr,
              DXGI_FORMAT depth_fmt,
              float depth_mode,
              ID3D12Resource *hud_mask_sr,
              ID3D12Resource *bg_cache_sr,
              float hud_guard)
{
    if (!g_ready.load(std::memory_order_acquire) || !g_enabled.load(std::memory_order_relaxed))
        return;
    const float str = g_strength.load(std::memory_order_relaxed);
    if (str <= 0.005f || cl == nullptr || synth_uav == nullptr) return;

    // One-time GPU upload of QAT-trained INT8 weights & per-channel scales (~62 KB -> instant!)
    if (!g_weights_uploaded)
    {
        cl->CopyResource(g_weight_gpu, g_weight_up);
        cl->CopyResource(g_sb_gpu, g_sb_up);
        D3D12_RESOURCE_BARRIER ub[2] = {};
        ub[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ub[0].Transition.pResource = g_weight_gpu; ub[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        ub[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; ub[0].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        ub[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ub[1].Transition.pResource = g_sb_gpu; ub[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        ub[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; ub[1].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        cl->ResourceBarrier(2, ub);
        g_weights_uploaded = true;
    }

    ID3D12DescriptorHeap *heaps[1] = { g_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_rs);

    const DXGI_FORMAT vf = view_format(g_fmt);
    const uint32_t wCnt = g_hdr.totalWeightU32;
    const uint32_t sbCnt = g_hdr.totalSbF2;
    const uint32_t tileCnt = g_tx0 * g_ty0;
    const uint32_t cnt_f0 = g_w0 * g_h0 * 4u;
    const uint32_t cnt_f1 = g_w1 * g_h1 * 8u;
    const uint32_t cnt_f3 = g_w2 * g_h2 * 12u;
    const uint32_t cnt_f4 = g_w2 * g_h2 * 8u;

    D3D12_CPU_DESCRIPTOR_HANDLE hc, hb;
    D3D12_GPU_DESCRIPTOR_HANDLE hg;

    // ---- Pass 0: Extract 16-ch INT8 features (480x270) + Sparse 8x8 Tile Activity Mask ----
    barrier_tr(cl, synth_uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    {
        Cb12 cb{};
        cb.v[0] = g_w0; cb.v[1] = g_h0; cb.v[2] = g_tx0; cb.v[3] = (bg_cache_sr != nullptr) ? 1u : 0u;
        cb.v[4] = f2u((float)g_full_w); cb.v[5] = f2u((float)g_full_h);
        next_slot(hc, hg); hb = hc;
        bind_tex_srv(hc, synth_uav, vf); hc.ptr += g_inc;
        bind_tex_srv(hc, prev_npsr, vf); hc.ptr += g_inc;
        bind_tex_srv(hc, curr_npsr, vf); hc.ptr += g_inc;
        bind_tex_srv(hc, splat_bi_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
        bind_tex_srv(hc, flow_meta_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
        bind_tex_srv(hc, bg_cache_sr, DXGI_FORMAT_R16G16B16A16_FLOAT);
        hc.ptr = hb.ptr + 6u * g_inc; bind_buf_uav(hc, g_buf_in, cnt_f0, 4u);
        hc.ptr = hb.ptr + 7u * g_inc; bind_buf_uav(hc, g_tile_mask, tileCnt, 4u);
        cl->SetPipelineState(g_extract_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch(g_tx0, g_ty0, 1u);
    }
    barrier_tr(cl, synth_uav, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_uav(cl, nullptr);
    barrier_tr(cl, g_buf_in,    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_tile_mask, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Helper: dispatch DP4a Conv3x3 (stride 1 or 2, optional residual, sparse tile gated!)
    auto run_conv = [&](int lyr, uint32_t outW, uint32_t outH, uint32_t inW, uint32_t inH,
                        uint32_t inG, uint32_t outG, bool stride2, uint32_t tileShift,
                        ID3D12Resource *inR, uint32_t inCnt,
                        ID3D12Resource *resR, uint32_t resCnt, float resScale,
                        ID3D12Resource *outR, uint32_t outCnt)
    {
        const uint32_t flags = (stride2 ? 1u : 0u) | ((resR != nullptr) ? 2u : 0u) | 4u |
                               ((tileShift & 0xFFu) << 8u) | ((g_tx0 & 0xFFFFu) << 16u);
        Cb12 cb{};
        cb.v[0] = outW; cb.v[1] = outH; cb.v[2] = inW; cb.v[3] = inH;
        cb.v[4] = inG; cb.v[5] = outG; cb.v[6] = flags;
        cb.v[7] = g_hdr.wOff[lyr]; cb.v[8] = g_hdr.sbOff[lyr];
        cb.v[9] = f2u(1.0f / g_hdr.actScale[lyr + 1]);
        cb.v[10] = f2u(resScale);
        cb.v[11] = f2u(g_hdr.leaky);

        next_slot(hc, hg); hb = hc;
        bind_buf_srv(hc, inR, inCnt, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_weight_gpu, wCnt, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_sb_gpu, sbCnt, 8u); hc.ptr += g_inc;
        bind_buf_srv(hc, (resR != nullptr) ? resR : inR, (resR != nullptr) ? resCnt : inCnt, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_tile_mask, tileCnt, 4u);
        hc.ptr = hb.ptr + 6u * g_inc; bind_buf_uav(hc, outR, outCnt, 4u);
        cl->SetPipelineState(g_conv3x3_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((outW + 7u) / 8u, (outH + 7u) / 8u, 1u);
        barrier_uav(cl, outR);
    };

    // Helper: dispatch DP4a UpFuse (2x nearest upsample + concat skip + 1x1 DP4a conv)
    auto run_upfuse = [&](int lyr, uint32_t outW, uint32_t outH, uint32_t cW, uint32_t cH,
                          uint32_t cG, uint32_t sG, uint32_t outG, uint32_t tileShift,
                          ID3D12Resource *cR, uint32_t cCnt, float cScale,
                          ID3D12Resource *sR, uint32_t sCnt, float sScale,
                          ID3D12Resource *outR, uint32_t outCnt)
    {
        const uint32_t flags = 4u | ((tileShift & 0xFFu) << 8u) | ((g_tx0 & 0xFFFFu) << 16u);
        Cb12 cb{};
        cb.v[0] = outW; cb.v[1] = outH; cb.v[2] = cW; cb.v[3] = cH;
        cb.v[4] = cG; cb.v[5] = sG; cb.v[6] = outG; cb.v[7] = flags;
        cb.v[8] = g_hdr.wOff[lyr]; cb.v[9] = g_hdr.sbOff[lyr];
        cb.v[10] = f2u(1.0f / g_hdr.actScale[lyr + 1]);
        cb.v[11] = f2u(sScale / cScale);

        next_slot(hc, hg); hb = hc;
        bind_buf_srv(hc, cR, cCnt, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, sR, sCnt, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_weight_gpu, wCnt, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_sb_gpu, sbCnt, 8u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_tile_mask, tileCnt, 4u);
        hc.ptr = hb.ptr + 6u * g_inc; bind_buf_uav(hc, outR, outCnt, 4u);
        cl->SetPipelineState(g_upfuse_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((outW + 7u) / 8u, (outH + 7u) / 8u, 1u);
        barrier_uav(cl, outR);
    };

    // ---- Encoder + Bottleneck (L0..L4, pure SM 6.4 dot4add_i8packed!) ----
    run_conv(0, g_w0, g_h0, g_w0, g_h0, 4u, 4u, false, 0u, g_buf_in, cnt_f0, nullptr, 0u, 0.0f, g_buf_f0, cnt_f0);
    barrier_tr(cl, g_buf_f0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_in, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    run_conv(1, g_w1, g_h1, g_w0, g_h0, 4u, 8u, true,  1u, g_buf_f0, cnt_f0, nullptr, 0u, 0.0f, g_buf_f1, cnt_f1);
    barrier_tr(cl, g_buf_f1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    run_conv(2, g_w1, g_h1, g_w1, g_h1, 8u, 8u, false, 1u, g_buf_f1, cnt_f1, g_buf_f1, cnt_f1, g_hdr.actScale[2], g_buf_f2, cnt_f1);
    barrier_tr(cl, g_buf_f2, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_f1, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    run_conv(3, g_w2, g_h2, g_w1, g_h1, 8u, 12u, true, 2u, g_buf_f2, cnt_f1, nullptr, 0u, 0.0f, g_buf_f3, cnt_f3);
    barrier_tr(cl, g_buf_f3, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    run_conv(4, g_w2, g_h2, g_w2, g_h2, 12u, 8u, false, 2u, g_buf_f3, cnt_f3, nullptr, 0u, 0.0f, g_buf_f4, cnt_f4);
    barrier_tr(cl, g_buf_f4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_f3, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // ---- Decoder (L5..L8, fused 2x Up + Skip Concat + Residual DP4a!) ----
    run_upfuse(5, g_w1, g_h1, g_w2, g_h2, 8u, 8u, 8u, 1u,
               g_buf_f4, cnt_f4, g_hdr.actScale[5], g_buf_f2, cnt_f1, g_hdr.actScale[3], g_buf_f1, cnt_f1);
    barrier_tr(cl, g_buf_f1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_f4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_f2, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    run_conv(6, g_w1, g_h1, g_w1, g_h1, 8u, 8u, false, 1u, g_buf_f1, cnt_f1, g_buf_f1, cnt_f1, g_hdr.actScale[6], g_buf_f2, cnt_f1);
    barrier_tr(cl, g_buf_f2, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_f1, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    run_upfuse(7, g_w0, g_h0, g_w1, g_h1, 8u, 4u, 4u, 0u,
               g_buf_f2, cnt_f1, g_hdr.actScale[7], g_buf_f0, cnt_f0, g_hdr.actScale[1], g_buf_in, cnt_f0);
    barrier_tr(cl, g_buf_in, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_f2, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_buf_f0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    run_conv(8, g_w0, g_h0, g_w0, g_h0, 4u, 4u, false, 0u, g_buf_in, cnt_f0, g_buf_in, cnt_f0, g_hdr.actScale[8], g_buf_f0, cnt_f0);
    barrier_tr(cl, g_buf_f0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_in, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // ---- Pass 10: FP32 Output Head (16 -> 4 RGBA16F @ 480x270) ----
    {
        Cb12 cb{};
        cb.v[0] = g_w0; cb.v[1] = g_h0; cb.v[2] = 4u; cb.v[3] = g_tx0;
        cb.v[4] = g_hdr.wOff[9]; cb.v[5] = g_hdr.sbOff[9];
        cb.v[6] = f2u(g_hdr.maxDelta);
        next_slot(hc, hg); hb = hc;
        bind_buf_srv(hc, g_buf_f0, cnt_f0, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_weight_gpu, wCnt, 4u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_sb_gpu, sbCnt, 8u); hc.ptr += g_inc;
        bind_buf_srv(hc, g_tile_mask, tileCnt, 4u);
        hc.ptr = hb.ptr + 6u * g_inc; bind_tex_uav(hc, g_delta_q, DXGI_FORMAT_R16G16B16A16_FLOAT);
        cl->SetPipelineState(g_head_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch(g_tx0, g_ty0, 1u);
        barrier_uav(cl, g_delta_q);
    }
    barrier_tr(cl, g_delta_q,   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier_tr(cl, g_buf_f0,    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_tile_mask, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // ---- Pass 11: Full-Res Depth-Bilateral & HUD-Safe Residual Apply (1920x1080 in-place!) ----
    {
        Cb12 cb{};
        cb.v[0] = g_full_w; cb.v[1] = g_full_h; cb.v[2] = g_w0; cb.v[3] = g_h0;
        cb.v[4] = f2u(str);
        cb.v[5] = f2u(depth_mode);
        cb.v[6] = f2u((hud_mask_sr != nullptr) ? hud_guard : 0.0f);
        next_slot(hc, hg); hb = hc;
        bind_tex_srv(hc, g_delta_q, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
        bind_tex_srv(hc, splat_bi_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
        bind_tex_srv(hc, flow_meta_npsr, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
        bind_tex_srv(hc, (depth_mode > 0.5f) ? depth_npsr : nullptr, (depth_mode > 0.5f) ? depth_fmt : DXGI_FORMAT_R32_FLOAT); hc.ptr += g_inc;
        bind_tex_srv(hc, hud_mask_sr, DXGI_FORMAT_R16_FLOAT);
        hc.ptr = hb.ptr + 6u * g_inc; bind_tex_uav(hc, synth_uav, vf);
        cl->SetPipelineState(g_apply_pso);
        cl->SetComputeRoot32BitConstants(0, 12, cb.v, 0);
        cl->SetComputeRootDescriptorTable(1, hg);
        cl->Dispatch((g_full_w + 7u) / 8u, (g_full_h + 7u) / 8u, 1u);
        barrier_uav(cl, synth_uav);
    }
    barrier_tr(cl, g_delta_q, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

bool ready()   { return g_ready.load(std::memory_order_acquire); }
bool enabled() { return g_enabled.load(std::memory_order_relaxed); }
void set_enabled(bool on) { g_enabled.store(on, std::memory_order_relaxed); }
float strength() { return g_strength.load(std::memory_order_relaxed); }
void set_strength(float s) { if (s < 0.0f) s = 0.0f; if (s > 1.5f) s = 1.5f; g_strength.store(s, std::memory_order_relaxed); }

void release()
{
    g_ready.store(false, std::memory_order_release);
    if (g_delta_q != nullptr)    { g_delta_q->Release();    g_delta_q = nullptr; }
    if (g_tile_mask != nullptr)  { g_tile_mask->Release();  g_tile_mask = nullptr; }
    if (g_buf_f4 != nullptr)     { g_buf_f4->Release();     g_buf_f4 = nullptr; }
    if (g_buf_f3 != nullptr)     { g_buf_f3->Release();     g_buf_f3 = nullptr; }
    if (g_buf_f2 != nullptr)     { g_buf_f2->Release();     g_buf_f2 = nullptr; }
    if (g_buf_f1 != nullptr)     { g_buf_f1->Release();     g_buf_f1 = nullptr; }
    if (g_buf_f0 != nullptr)     { g_buf_f0->Release();     g_buf_f0 = nullptr; }
    if (g_buf_in != nullptr)     { g_buf_in->Release();     g_buf_in = nullptr; }
    if (g_sb_up != nullptr)      { g_sb_up->Release();      g_sb_up = nullptr; }
    if (g_sb_gpu != nullptr)     { g_sb_gpu->Release();     g_sb_gpu = nullptr; }
    if (g_weight_up != nullptr)  { g_weight_up->Release();  g_weight_up = nullptr; }
    if (g_weight_gpu != nullptr) { g_weight_gpu->Release(); g_weight_gpu = nullptr; }
    if (g_heap != nullptr)       { g_heap->Release();       g_heap = nullptr; }
    if (g_apply_pso != nullptr)  { g_apply_pso->Release();  g_apply_pso = nullptr; }
    if (g_head_pso != nullptr)   { g_head_pso->Release();   g_head_pso = nullptr; }
    if (g_upfuse_pso != nullptr) { g_upfuse_pso->Release(); g_upfuse_pso = nullptr; }
    if (g_conv3x3_pso != nullptr){ g_conv3x3_pso->Release();g_conv3x3_pso = nullptr; }
    if (g_extract_pso != nullptr){ g_extract_pso->Release();g_extract_pso = nullptr; }
    if (g_rs != nullptr)         { g_rs->Release();         g_rs = nullptr; }
    g_weights_uploaded = false;
    g_ring_slot = 0;
    g_dev = nullptr;
}
} // namespace mgpu::dp4a_refiner
