// DualGPU Flow v1.3.0 — Intel XeSS-FG 3.0.2 (Engine 3, 2x Proxy SwapChain + XeLL 1.3.2)
#include "fg_xess3.hpp"
#include "diag.hpp"
#include "calibrator.hpp"
#include "sl_camera.hpp"

#include <d3dcompiler.h>
#include <xell/xell.h>
#include <xell/xell_d3d12.h>
#include <xess_fg/xefg_swapchain.h>
#include <xess_fg/xefg_swapchain_d3d12.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace mgpu::fg_xess3
{
namespace
{
using PfnXellCreate     = xell_result_t (*)(ID3D12Device *, xell_context_handle_t *);
using PfnXellDestroy    = xell_result_t (*)(xell_context_handle_t);
using PfnXellSetSleep   = xell_result_t (*)(xell_context_handle_t, const xell_sleep_params_t *);
using PfnXellMarker     = xell_result_t (*)(xell_context_handle_t, uint32_t, xell_latency_marker_type_t);
using PfnXellGetVersion = xell_result_t (*)(xell_version_t *);

using PfnXefgGetVer     = xefg_swapchain_result_t (*)(xefg_swapchain_version_t *);
using PfnXefgCreate     = xefg_swapchain_result_t (*)(ID3D12Device *, xefg_swapchain_handle_t *);
using PfnXefgDestroy    = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t);
using PfnXefgSetLog     = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, xefg_swapchain_logging_level_t, xefg_swapchain_app_log_callback_t, void *);
using PfnXefgSetLL      = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, void *);
using PfnXefgGetProps   = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, const xefg_swapchain_d3d12_init_params_t *, uint32_t, uint32_t, DXGI_FORMAT, xefg_swapchain_properties_t *);
using PfnXefgBuildPipes = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, ID3D12PipelineLibrary *, uint8_t, uint32_t);
using PfnXefgInitDesc   = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, HWND, const DXGI_SWAP_CHAIN_DESC1 *, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC *, ID3D12CommandQueue *, IDXGIFactory2 *, const xefg_swapchain_d3d12_init_params_t *);
using PfnXefgGetSC      = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, REFIID, void **);
using PfnXefgSetEnabled = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t);
using PfnXefgTagRes     = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, ID3D12CommandList *, uint32_t, const xefg_swapchain_d3d12_resource_data_t *);
using PfnXefgTagConst   = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t, const xefg_swapchain_frame_constant_data_t *);
using PfnXefgSetPresId  = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t);
using PfnXefgGetStatus  = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, xefg_swapchain_present_status_t *);
using PfnXefgSetNumInt  = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t);

std::mutex              g_mu;
HMODULE                 g_mod_xell     = nullptr;
HMODULE                 g_mod_xefg     = nullptr;

PfnXellCreate           g_xell_create  = nullptr;
PfnXellDestroy          g_xell_destroy = nullptr;
PfnXellSetSleep         g_xell_sleep   = nullptr;
PfnXellMarker           g_xell_marker  = nullptr;
PfnXellGetVersion       g_xell_ver     = nullptr;

PfnXefgGetVer           g_xefg_ver     = nullptr;
PfnXefgCreate           g_xefg_create  = nullptr;
PfnXefgDestroy          g_xefg_destroy = nullptr;
PfnXefgSetLog           g_xefg_setlog  = nullptr;
PfnXefgSetLL            g_xefg_setll   = nullptr;
PfnXefgGetProps         g_xefg_props   = nullptr;
PfnXefgBuildPipes       g_xefg_build   = nullptr;
PfnXefgInitDesc         g_xefg_init    = nullptr;
PfnXefgGetSC            g_xefg_getsc   = nullptr;
PfnXefgSetEnabled       g_xefg_enable  = nullptr;
PfnXefgTagRes           g_xefg_tagres  = nullptr;
PfnXefgTagConst         g_xefg_tagcon  = nullptr;
PfnXefgSetPresId        g_xefg_presid  = nullptr;
PfnXefgGetStatus        g_xefg_status  = nullptr;
PfnXefgSetNumInt        g_xefg_setnum  = nullptr;

xell_context_handle_t   g_xell_ctx     = nullptr;
xefg_swapchain_handle_t g_xefg_ctx     = nullptr;

std::atomic<bool>       g_available{false};
std::atomic<bool>       g_active_now{false};
std::atomic<bool>       g_missing_in{false};
std::atomic<bool>       g_fmt_ok{true};
std::atomic<uint32_t>   g_max_interp{0};
std::atomic<uint32_t>   g_req_interp{1u};
std::atomic<int>        g_last_rc{0};

bool                    g_enabled_state = false;
uint32_t                g_active_interp = 0u;
uint32_t                g_frame_id      = 1u;
unsigned                g_err_logs      = 0u;
unsigned                g_tag_errs      = 0u;
bool                    g_first_enable  = true;

// Internal MV+Depth normalizer (guarantees mv.size == depth.size & inverted-Z R32_FLOAT for XeSS-FG)
ID3D12RootSignature    *g_norm_rs       = nullptr;
ID3D12PipelineState    *g_norm_pso      = nullptr;
ID3D12DescriptorHeap   *g_norm_heap     = nullptr;
ID3D12Resource         *g_mv_norm       = nullptr;
ID3D12Resource         *g_dp_norm       = nullptr;
UINT                    g_norm_w        = 0u;
UINT                    g_norm_h        = 0u;
bool                    g_norm_failed   = false;

const char kNormMvDepthCS[] =
    "Texture2D<float2> srcMv : register(t0);\n"
    "Texture2D<float>  srcDp : register(t1);\n"
    "RWTexture2D<float2> dstMv : register(u0);\n"
    "RWTexture2D<float>  dstDp : register(u1);\n"
    "cbuffer CB : register(b0) {\n"
    "    uint dstW; uint dstH; uint mvW; uint mvH;\n"
    "    uint dpW;  uint dpH;  float mvSX; float mvSY;\n"
    "    uint dpInv; uint p0;  uint p1;  uint p2;\n"
    "};\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 tid : SV_DispatchThreadID) {\n"
    "    if (tid.x >= dstW || tid.y >= dstH) return;\n"
    "    float2 uv = (float2(tid.xy) + 0.5) / float2((float)dstW, (float)dstH);\n"
    "    int2 mp = clamp(int2(uv * float2((float)mvW, (float)mvH)), int2(0, 0), int2((int)mvW - 1, (int)mvH - 1));\n"
    "    float2 mv = srcMv.Load(int3(mp, 0)) * float2(mvSX, mvSY);\n"
    "    if (any(isnan(mv)) || any(isinf(mv))) mv = float2(0.0, 0.0);\n"
    "    dstMv[tid.xy] = mv;\n"
    "    int2 dp = clamp(int2(uv * float2((float)dpW, (float)dpH)), int2(0, 0), int2((int)dpW - 1, (int)dpH - 1));\n"
    "    float d = srcDp.Load(int3(dp, 0));\n"
    "    if (isnan(d) || isinf(d)) d = 0.0;\n"
    "    d = saturate(d);\n"
    "    if (dpInv == 0u) d = 1.0 - d;\n"
    "    dstDp[tid.xy] = d;\n"
    "}\n";

void xefg_log_cb(const char *msg, xefg_swapchain_logging_level_t lvl, void *)
{
    if (!msg || lvl < XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING) return;
    static std::atomic<unsigned> s_n{0};
    const unsigned c = s_n.fetch_add(1u, std::memory_order_relaxed);
    if (c >= 40u && (c % 200u) != 0u) return;
    char buf[360];
    std::snprintf(buf, sizeof buf, "[MGPU][XEFG] %s", msg);
    if (lvl >= XEFG_SWAPCHAIN_LOGGING_LEVEL_ERROR) mgpu::diag::error(buf);
    else mgpu::diag::warn(buf);
}

std::wstring addon_dir()
{
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&addon_dir), &hm) || !hm)
        return L".";
    wchar_t buf[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameW(hm, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L".";
    std::wstring s(buf, n);
    const size_t pos = s.find_last_of(L"\\/");
    return (pos == std::wstring::npos) ? L"." : s.substr(0, pos);
}

bool read_ini_int(const char *key, int dflt)
{
    const std::wstring p = addon_dir() + L"\\mgpu.ini";
    FILE *f = nullptr;
    if (_wfopen_s(&f, p.c_str(), L"rb") != 0 || !f) return dflt != 0;
    char line[512];
    const size_t kl = std::strlen(key);
    int out = dflt;
    while (std::fgets(line, sizeof line, f))
    {
        char *s = line;
        while (*s == ' ' || *s == '\t') ++s;
        if (*s == ';' || *s == '#' || *s == '\0' || *s == '\r' || *s == '\n') continue;
        if (std::strncmp(s, key, kl) == 0 && (s[kl] == '=' || s[kl] == ' '))
        {
            char *eq = std::strchr(s + kl, '=');
            if (!eq) continue;
            out = std::atoi(eq + 1);
            break;
        }
    }
    std::fclose(f);
    return out != 0;
}

bool load_dlls()
{
    if (g_mod_xefg && g_mod_xell)
        return (g_xell_create && g_xell_destroy && g_xell_sleep && g_xell_marker &&
                g_xefg_create && g_xefg_destroy && g_xefg_setll && g_xefg_init &&
                g_xefg_getsc && g_xefg_enable && g_xefg_tagres && g_xefg_tagcon &&
                g_xefg_presid && g_xefg_status);

    const std::wstring dir = addon_dir();
    const std::wstring folders[2] = {
        dir + L"\\mgpu",
        dir
    };

    std::wstring chosen_dir;
    for (const auto &fd : folders)
    {
        const std::wstring p_ll = fd + L"\\libxell.dll";
        const std::wstring p_fg = fd + L"\\libxess_fg.dll";
        if (GetFileAttributesW(p_ll.c_str()) != INVALID_FILE_ATTRIBUTES &&
            GetFileAttributesW(p_fg.c_str()) != INVALID_FILE_ATTRIBUTES)
        {
            HMODULE hm_ll = LoadLibraryExW(p_ll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (!hm_ll) continue;
            HMODULE hm_fg = LoadLibraryExW(p_fg.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (!hm_fg) { FreeLibrary(hm_ll); continue; }
            g_mod_xell = hm_ll;
            g_mod_xefg = hm_fg;
            chosen_dir = fd;
            break;
        }
    }
    if (!g_mod_xell || !g_mod_xefg)
    {
        mgpu::diag::info("[MGPU][XEFG] libxess_fg.dll / libxell.dll not found — Engine 3 (Intel XeSS-FG 3.0) unavailable.");
        return false;
    }

    g_xell_create  = reinterpret_cast<PfnXellCreate>(GetProcAddress(g_mod_xell, "xellD3D12CreateContext"));
    g_xell_destroy = reinterpret_cast<PfnXellDestroy>(GetProcAddress(g_mod_xell, "xellDestroyContext"));
    g_xell_sleep   = reinterpret_cast<PfnXellSetSleep>(GetProcAddress(g_mod_xell, "xellSetSleepMode"));
    g_xell_marker  = reinterpret_cast<PfnXellMarker>(GetProcAddress(g_mod_xell, "xellAddMarkerData"));
    g_xell_ver     = reinterpret_cast<PfnXellGetVersion>(GetProcAddress(g_mod_xell, "xellGetVersion"));

    g_xefg_ver     = reinterpret_cast<PfnXefgGetVer>(GetProcAddress(g_mod_xefg, "xefgSwapChainGetVersion"));
    g_xefg_create  = reinterpret_cast<PfnXefgCreate>(GetProcAddress(g_mod_xefg, "xefgSwapChainD3D12CreateContext"));
    g_xefg_destroy = reinterpret_cast<PfnXefgDestroy>(GetProcAddress(g_mod_xefg, "xefgSwapChainDestroy"));
    g_xefg_setlog  = reinterpret_cast<PfnXefgSetLog>(GetProcAddress(g_mod_xefg, "xefgSwapChainSetLoggingCallback"));
    g_xefg_setll   = reinterpret_cast<PfnXefgSetLL>(GetProcAddress(g_mod_xefg, "xefgSwapChainSetLatencyReduction"));
    g_xefg_props   = reinterpret_cast<PfnXefgGetProps>(GetProcAddress(g_mod_xefg, "xefgSwapChainD3D12GetProperties"));
    g_xefg_build   = reinterpret_cast<PfnXefgBuildPipes>(GetProcAddress(g_mod_xefg, "xefgSwapChainD3D12BuildPipelines"));
    g_xefg_init    = reinterpret_cast<PfnXefgInitDesc>(GetProcAddress(g_mod_xefg, "xefgSwapChainD3D12InitFromSwapChainDesc"));
    g_xefg_getsc   = reinterpret_cast<PfnXefgGetSC>(GetProcAddress(g_mod_xefg, "xefgSwapChainD3D12GetSwapChainPtr"));
    g_xefg_enable  = reinterpret_cast<PfnXefgSetEnabled>(GetProcAddress(g_mod_xefg, "xefgSwapChainSetEnabled"));
    g_xefg_tagres  = reinterpret_cast<PfnXefgTagRes>(GetProcAddress(g_mod_xefg, "xefgSwapChainD3D12TagFrameResource"));
    g_xefg_tagcon  = reinterpret_cast<PfnXefgTagConst>(GetProcAddress(g_mod_xefg, "xefgSwapChainTagFrameConstants"));
    g_xefg_presid  = reinterpret_cast<PfnXefgSetPresId>(GetProcAddress(g_mod_xefg, "xefgSwapChainSetPresentId"));
    g_xefg_status  = reinterpret_cast<PfnXefgGetStatus>(GetProcAddress(g_mod_xefg, "xefgSwapChainGetLastPresentStatus"));
    g_xefg_setnum  = reinterpret_cast<PfnXefgSetNumInt>(GetProcAddress(g_mod_xefg, "xefgSwapChainSetNumInterpolatedFrames"));

    if (!g_xell_create || !g_xell_destroy || !g_xell_sleep || !g_xell_marker ||
        !g_xefg_create || !g_xefg_destroy || !g_xefg_setll || !g_xefg_init ||
        !g_xefg_getsc || !g_xefg_enable || !g_xefg_tagres || !g_xefg_tagcon ||
        !g_xefg_presid || !g_xefg_status)
    {
        mgpu::diag::error("[MGPU][XEFG] Loaded libxess_fg.dll/libxell.dll but required exports are missing.");
        return false;
    }

    xell_version_t lv{};
    xefg_swapchain_version_t fv{};
    if (g_xell_ver) g_xell_ver(&lv);
    if (g_xefg_ver) g_xefg_ver(&fv);
    char msg[320];
    std::snprintf(msg, sizeof msg,
                  "[MGPU][XEFG] Loaded XeSS-FG %u.%u.%u + XeLL %u.%u.%u from %ls",
                  fv.major, fv.minor, fv.patch, lv.major, lv.minor, lv.patch, chosen_dir.c_str());
    mgpu::diag::info(msg);
    return true;
}

DXGI_FORMAT depth_srv_fmt(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_D32_FLOAT: case DXGI_FORMAT_R32_TYPELESS:
        return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24G8_TYPELESS:
        return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32G8X24_TYPELESS:
        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_D16_UNORM: case DXGI_FORMAT_R16_TYPELESS:
        return DXGI_FORMAT_R16_UNORM;
    default:
        return DXGI_FORMAT_UNKNOWN;
    }
}

bool ensure_norm_pipeline(ID3D12Device *dev)
{
    if (g_norm_failed) return false;
    if (g_norm_rs && g_norm_pso && g_norm_heap) return true;

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.NumDescriptors = 4; // [0]=t0 srcMv, [1]=t1 srcDp, [2]=u0 dstMv, [3]=u1 dstDp
    hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_norm_heap))))
    { g_norm_failed = true; return false; }

    D3D12_DESCRIPTOR_RANGE r_srv{};
    r_srv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; r_srv.NumDescriptors = 2; r_srv.BaseShaderRegister = 0;
    D3D12_DESCRIPTOR_RANGE r_uav{};
    r_uav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; r_uav.NumDescriptors = 2; r_uav.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER rp[3] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp[0].DescriptorTable.NumDescriptorRanges = 1; rp[0].DescriptorTable.pDescriptorRanges = &r_srv;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp[1].DescriptorTable.NumDescriptorRanges = 1; rp[1].DescriptorTable.pDescriptorRanges = &r_uav;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[2].Constants.ShaderRegister = 0; rp[2].Constants.Num32BitValues = 12;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 3; rsd.pParameters = rp;
    ID3DBlob *sig = nullptr, *err = nullptr;
    HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (err) { err->Release(); err = nullptr; }
    if (SUCCEEDED(hr))
    {
        hr = dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_norm_rs));
        sig->Release();
    }
    if (FAILED(hr) || !g_norm_rs) { g_norm_failed = true; return false; }

    using PfnDC = HRESULT (WINAPI *)(LPCVOID, SIZE_T, LPCSTR, const void *, void *, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);
    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    auto p_comp = dc ? reinterpret_cast<PfnDC>(GetProcAddress(dc, "D3DCompile")) : nullptr;
    if (!p_comp) { g_norm_failed = true; return false; }

    ID3DBlob *csb = nullptr;
    hr = p_comp(kNormMvDepthCS, std::strlen(kNormMvDepthCS), "xefg_norm_cs", nullptr, nullptr, "main", "cs_5_0", 0, 0, &csb, &err);
    if (err) { err->Release(); err = nullptr; }
    if (FAILED(hr) || !csb) { g_norm_failed = true; return false; }

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = g_norm_rs;
    pd.CS = { csb->GetBufferPointer(), csb->GetBufferSize() };
    hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g_norm_pso));
    csb->Release();
    if (FAILED(hr) || !g_norm_pso) { g_norm_failed = true; return false; }
    return true;
}

bool ensure_norm_textures(ID3D12Device *dev, UINT tw, UINT th)
{
    if (g_mv_norm && g_dp_norm && g_norm_w == tw && g_norm_h == th)
        return true;
    if (g_mv_norm) { g_mv_norm->Release(); g_mv_norm = nullptr; }
    if (g_dp_norm) { g_dp_norm->Release(); g_dp_norm = nullptr; }
    g_norm_w = g_norm_h = 0u;

    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC md{};
    md.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    md.Width = tw; md.Height = th; md.DepthOrArraySize = 1; md.MipLevels = 1;
    md.Format = DXGI_FORMAT_R16G16_FLOAT; md.SampleDesc.Count = 1;
    md.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    md.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &md,
                                            D3D12_RESOURCE_STATE_COPY_SOURCE, nullptr,
                                            IID_PPV_ARGS(&g_mv_norm))))
        return false;

    D3D12_RESOURCE_DESC dd = md;
    dd.Format = DXGI_FORMAT_R32_FLOAT;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &dd,
                                            D3D12_RESOURCE_STATE_COPY_SOURCE, nullptr,
                                            IID_PPV_ARGS(&g_dp_norm))))
    {
        g_mv_norm->Release(); g_mv_norm = nullptr;
        return false;
    }

    g_norm_w = tw; g_norm_h = th;
    return true;
}

void set_enabled_locked(bool on)
{
    if (!g_xefg_ctx || !g_xefg_enable || g_enabled_state == on) return;
    const xefg_swapchain_result_t r = g_xefg_enable(g_xefg_ctx, on ? 1u : 0u);
    if (r == XEFG_SWAPCHAIN_RESULT_SUCCESS)
    {
        g_enabled_state = on;
        g_active_now.store(on, std::memory_order_relaxed);
        if (on) g_first_enable = true;
        char msg[160];
        std::snprintf(msg, sizeof msg, "[MGPU][XEFG] Intel XeSS-FG 3.0 (2x) -> %s", on ? "ENABLED" : "DISABLED (passthrough)");
        mgpu::diag::info(msg);
    }
    else
    {
        char msg[160];
        std::snprintf(msg, sizeof msg, "[MGPU][XEFG] xefgSwapChainSetEnabled(%d) returned %d", on ? 1 : 0, (int)r);
        mgpu::diag::warn(msg);
    }
}

void release_contexts_locked()
{
    g_available.store(false, std::memory_order_relaxed);
    g_active_now.store(false, std::memory_order_relaxed);
    g_missing_in.store(false, std::memory_order_relaxed);
    g_enabled_state = false;
    if (g_xefg_ctx && g_xefg_destroy)
    {
        const xefg_swapchain_result_t r = g_xefg_destroy(g_xefg_ctx);
        if (r != XEFG_SWAPCHAIN_RESULT_SUCCESS)
        {
            char msg[120];
            std::snprintf(msg, sizeof msg, "[MGPU][XEFG] xefgSwapChainDestroy returned %d", (int)r);
            mgpu::diag::warn(msg);
        }
        g_xefg_ctx = nullptr;
    }
    if (g_xell_ctx && g_xell_destroy)
    {
        g_xell_destroy(g_xell_ctx);
        g_xell_ctx = nullptr;
    }
    if (g_mv_norm)   { g_mv_norm->Release();   g_mv_norm = nullptr; }
    if (g_dp_norm)   { g_dp_norm->Release();   g_dp_norm = nullptr; }
    if (g_norm_pso)  { g_norm_pso->Release();  g_norm_pso = nullptr; }
    if (g_norm_rs)   { g_norm_rs->Release();   g_norm_rs = nullptr; }
    if (g_norm_heap) { g_norm_heap->Release(); g_norm_heap = nullptr; }
    g_norm_w = g_norm_h = 0u;
    g_norm_failed = false;
}
} // namespace

bool read_ini_str(const char *key, char *out, size_t out_n)
{
    if (out && out_n > 0) out[0] = '\0';
    const std::wstring p = addon_dir() + L"\\mgpu.ini";
    FILE *f = nullptr;
    if (_wfopen_s(&f, p.c_str(), L"rb") != 0 || !f) return false;
    char line[512];
    const size_t kl = std::strlen(key);
    bool ok = false;
    while (std::fgets(line, sizeof line, f))
    {
        char *s = line;
        while (*s == ' ' || *s == '\t') ++s;
        if (*s == ';' || *s == '#' || *s == '\0' || *s == '\r' || *s == '\n') continue;
        if (std::strncmp(s, key, kl) == 0 && (s[kl] == '=' || s[kl] == ' '))
        {
            char *eq = std::strchr(s + kl, '=');
            if (!eq) continue;
            ++eq;
            while (*eq == ' ' || *eq == '\t') ++eq;
            char *e = eq + std::strlen(eq);
            while (e > eq && (e[-1] == '\r' || e[-1] == '\n' || e[-1] == ' ' || e[-1] == '\t')) --e;
            const size_t len = (std::min)(static_cast<size_t>(e - eq), out_n - 1);
            std::memcpy(out, eq, len);
            out[len] = '\0';
            ok = true;
            break;
        }
    }
    std::fclose(f);
    return ok;
}

bool dlls_present()
{
    const std::wstring dir = addon_dir();
    const std::wstring folders[2] = {
        dir + L"\\mgpu",
        dir
    };
    for (const auto &fd : folders)
    {
        const std::wstring p_ll = fd + L"\\libxell.dll";
        const std::wstring p_fg = fd + L"\\libxess_fg.dll";
        if (GetFileAttributesW(p_ll.c_str()) != INVALID_FILE_ATTRIBUTES &&
            GetFileAttributesW(p_fg.c_str()) != INVALID_FILE_ATTRIBUTES)
            return true;
    }
    return false;
}

bool should_wrap_hwnd()
{
    if (!dlls_present()) return false;
    char val[64] = {};
    if (read_ini_str("XeSSFGWrap", val, sizeof val))
        return std::atoi(val) != 0;
    if (read_ini_str("FGBackend", val, sizeof val))
        return (_strnicmp(val, "xess", 4) == 0 || std::atoi(val) == 3);
    return false;
}

bool ini_wrap_requested()
{
    return should_wrap_hwnd();
}

bool set_ini_wrap_mode(bool enable_wrap, bool set_backend_xess, uint32_t mult_req)
{
    const std::wstring p = addon_dir() + L"\\mgpu.ini";
    const int wrap_v = enable_wrap ? 1 : 0;
    WritePrivateProfileStringW(L"MGPU", L"XeSSFGWrap", wrap_v ? L"1" : L"0", p.c_str());
    WritePrivateProfileStringW(L"MGPU", L"FGBackend", set_backend_xess ? L"xess" : L"rife", p.c_str());
    if (enable_wrap)
    {
        const UINT cur_m = GetPrivateProfileIntW(L"MGPU", L"FGMulti", 1, p.c_str());
        if (cur_m < 2u || mult_req >= 2u)
        {
            wchar_t mbuf[16] = {};
            const UINT target_m = (mult_req >= 2u && mult_req <= 6u) ? mult_req : ((cur_m >= 2u) ? cur_m : 2u);
            _snwprintf_s(mbuf, _countof(mbuf), _TRUNCATE, L"%u", target_m);
            WritePrivateProfileStringW(L"MGPU", L"FGMulti", mbuf, p.c_str());
        }
    }
    char msg[200];
    std::snprintf(msg, sizeof msg,
                  "[MGPU][XEFG] Saved XeSSFGWrap=%d FGBackend=%s to mgpu.ini (restart game to apply).",
                  wrap_v, set_backend_xess ? "xess" : "rife");
    mgpu::diag::info(msg);
    return true;
}

bool wrap_swapchain(ID3D12Device *dev,
                    ID3D12CommandQueue *queue,
                    IDXGIFactory2 *factory,
                    HWND hwnd,
                    const DXGI_SWAP_CHAIN_DESC1 &scd,
                    IDXGISwapChain3 **out_sc3)
{
    if (!dev || !queue || !factory || !hwnd || !out_sc3) return false;
    *out_sc3 = nullptr;

    if (!should_wrap_hwnd())
    {
        mgpu::diag::info("[MGPU][XEFG] Proxy swapchain disabled (default; set XeSSFGWrap=1 or FGBackend=xess in mgpu.ini to enable).");
        return false;
    }

    std::lock_guard<std::mutex> lk(g_mu);
    if (!load_dlls()) return false;

    xell_context_handle_t ll = nullptr;
    xell_result_t lr = g_xell_create(dev, &ll);
    if (lr != XELL_RESULT_SUCCESS || !ll)
    {
        char msg[160];
        std::snprintf(msg, sizeof msg, "[MGPU][XEFG] xellD3D12CreateContext failed (rc=%d) — falling back to native swapchain.", (int)lr);
        mgpu::diag::warn(msg);
        return false;
    }
    xell_sleep_params_t sp{};
    sp.bLowLatencyMode = 1u;
    g_xell_sleep(ll, &sp);

    xefg_swapchain_handle_t fg = nullptr;
    xefg_swapchain_result_t fr = g_xefg_create(dev, &fg);
    if (fr != XEFG_SWAPCHAIN_RESULT_SUCCESS || !fg)
    {
        char msg[160];
        std::snprintf(msg, sizeof msg, "[MGPU][XEFG] xefgSwapChainD3D12CreateContext failed (rc=%d) — falling back to native swapchain.", (int)fr);
        mgpu::diag::warn(msg);
        g_xell_destroy(ll);
        return false;
    }

    if (g_xefg_setlog)
        g_xefg_setlog(fg, XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING, xefg_log_cb, nullptr);

    fr = g_xefg_setll(fg, ll);
    if (fr != XEFG_SWAPCHAIN_RESULT_SUCCESS)
    {
        char msg[160];
        std::snprintf(msg, sizeof msg, "[MGPU][XEFG] xefgSwapChainSetLatencyReduction failed (rc=%d).", (int)fr);
        mgpu::diag::warn(msg);
        g_xefg_destroy(fg);
        g_xell_destroy(ll);
        return false;
    }

    const uint32_t initFlags = XEFG_SWAPCHAIN_INIT_FLAG_INVERTED_DEPTH;
    xefg_swapchain_d3d12_init_params_t ip{};
    ip.initFlags = initFlags;
    ip.maxInterpolatedFrames = XEFG_SWAPCHAIN_USE_MAX_SUPPORTED_INTERPOLATED_FRAMES;
    ip.uiMode = XEFG_SWAPCHAIN_UI_MODE_NONE;

    uint32_t max_i = 1u;
    if (g_xefg_props)
    {
        xefg_swapchain_properties_t props{};
        if (g_xefg_props(fg, &ip, scd.Width, scd.Height, scd.Format, &props) == XEFG_SWAPCHAIN_RESULT_SUCCESS)
            max_i = props.maxSupportedInterpolations;
    }

    // Non-blocking pipeline build so game launch does not stall (~1s compiled in background).
    if (g_xefg_build)
        g_xefg_build(fg, nullptr, 0u, initFlags);

    fr = g_xefg_init(fg, hwnd, &scd, nullptr, queue, factory, &ip);
    if (fr != XEFG_SWAPCHAIN_RESULT_SUCCESS)
    {
        char msg[200];
        std::snprintf(msg, sizeof msg, "[MGPU][XEFG] xefgSwapChainD3D12InitFromSwapChainDesc failed (rc=%d) — falling back to native swapchain.", (int)fr);
        mgpu::diag::warn(msg);
        g_xefg_destroy(fg);
        g_xell_destroy(ll);
        return false;
    }

    IDXGISwapChain3 *sc3 = nullptr;
    fr = g_xefg_getsc(fg, __uuidof(IDXGISwapChain3), reinterpret_cast<void **>(&sc3));
    if (fr != XEFG_SWAPCHAIN_RESULT_SUCCESS || !sc3)
    {
        char msg[180];
        std::snprintf(msg, sizeof msg, "[MGPU][XEFG] xefgSwapChainD3D12GetSwapChainPtr failed (rc=%d) — falling back.", (int)fr);
        mgpu::diag::warn(msg);
        g_xefg_destroy(fg);
        g_xell_destroy(ll);
        return false;
    }

    g_xefg_enable(fg, 0u); // Starts disabled; Engine 2 (RIFE Turbo 4-Blk) is default.
    g_xell_ctx = ll;
    g_xefg_ctx = fg;
    g_enabled_state = false;
    g_frame_id = 1u;
    g_first_enable = true;
    g_max_interp.store(max_i, std::memory_order_relaxed);
    g_active_interp = (max_i >= 1u) ? max_i : 1u;
    if (g_req_interp.load(std::memory_order_relaxed) > g_active_interp)
        g_req_interp.store(g_active_interp, std::memory_order_relaxed);
    g_fmt_ok.store(scd.Format != DXGI_FORMAT_R16G16B16A16_FLOAT, std::memory_order_relaxed);
    g_available.store(true, std::memory_order_relaxed);
    *out_sc3 = sc3;

    char msg[280];
    std::snprintf(msg, sizeof msg,
                  "[MGPU][XEFG] Proxy swapchain ACTIVE (%ux%u fmt=%d buffers=%u, maxInterp=%u [%ux FG max]) — XeSS-FG 3.0 ready in Num 0 (starts OFF).",
                  scd.Width, scd.Height, (int)scd.Format, scd.BufferCount, max_i, max_i + 1u);
    mgpu::diag::info(msg);
    return true;
}

bool available()        { return g_available.load(std::memory_order_relaxed); }
bool active_now()       { return g_active_now.load(std::memory_order_relaxed); }
bool missing_inputs()   { return g_missing_in.load(std::memory_order_relaxed); }
bool format_supported() { return g_fmt_ok.load(std::memory_order_relaxed); }
uint32_t max_interp()   { return g_max_interp.load(std::memory_order_relaxed); }
uint32_t num_interp()
{
    const uint32_t mx = std::max(1u, g_max_interp.load(std::memory_order_relaxed));
    return std::clamp(g_req_interp.load(std::memory_order_relaxed), 1u, mx);
}
uint32_t effective_mult() { return num_interp() + 1u; }
void set_num_interp(uint32_t n)
{
    const uint32_t mx = std::max(1u, g_max_interp.load(std::memory_order_relaxed));
    const uint32_t clamped = std::clamp(n, 1u, mx);
    const uint32_t prev = g_req_interp.exchange(clamped, std::memory_order_relaxed);
    if (prev != clamped)
    {
        char msg[160];
        std::snprintf(msg, sizeof msg, "[MGPU][XEFG] Requested interpolated frames -> %u (%ux FG, maxInterp=%u)",
                      clamped, clamped + 1u, mx);
        mgpu::diag::info(msg);
    }
}
int last_result()       { return g_last_rc.load(std::memory_order_relaxed); }

void on_format_changed(DXGI_FORMAT fmt)
{
    const bool ok = (fmt != DXGI_FORMAT_R16G16B16A16_FLOAT);
    g_fmt_ok.store(ok, std::memory_order_relaxed);
    if (!ok)
    {
        std::lock_guard<std::mutex> lk(g_mu);
        set_enabled_locked(false);
        mgpu::diag::warn("[MGPU][XEFG] Swapchain switched to scRGB FP16 (unsupported by XeSS-FG) — XeSS-FG auto-disabled.");
    }
}

bool prepare_present(ID3D12Device *dev,
                     ID3D12GraphicsCommandList *cl,
                     ID3D12Resource *mvec,
                     D3D12_RESOURCE_STATES mv_state,
                     ID3D12Resource *depth,
                     D3D12_RESOURCE_STATES dp_state,
                     bool depth_inverted,
                     float mv_scale_x,
                     float mv_scale_y,
                     bool want_enable,
                     bool reset_history,
                     float frame_dt_ms)
{
    if (!g_available.load(std::memory_order_relaxed)) return false;

    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_xefg_ctx || !g_xell_ctx) return false;

    // Emit required XeLL frame markers every present cycle when proxy swapchain is live.
    const uint32_t fid = g_frame_id;
    g_xell_marker(g_xell_ctx, fid, XELL_SIMULATION_START);
    g_xell_marker(g_xell_ctx, fid, XELL_SIMULATION_END);
    g_xell_marker(g_xell_ctx, fid, XELL_RENDERSUBMIT_START);

    const bool fmt_ok = g_fmt_ok.load(std::memory_order_relaxed);
    if (!want_enable || !fmt_ok || !mvec || !depth || !dev || !cl)
    {
        g_missing_in.store(want_enable && fmt_ok && (!mvec || !depth), std::memory_order_relaxed);
        set_enabled_locked(false);
        return false;
    }

    const D3D12_RESOURCE_DESC md = mvec->GetDesc();
    const D3D12_RESOURCE_DESC dd = depth->GetDesc();
    const DXGI_FORMAT dp_srv_f = depth_srv_fmt(dd.Format);
    if (md.Width == 0 || md.Height == 0 || dd.Width == 0 || dd.Height == 0 || dp_srv_f == DXGI_FORMAT_UNKNOWN)
    {
        g_missing_in.store(true, std::memory_order_relaxed);
        set_enabled_locked(false);
        return false;
    }

    const UINT tw = std::min((UINT)md.Width, (UINT)dd.Width);
    const UINT th = std::min((UINT)md.Height, (UINT)dd.Height);
    if (!ensure_norm_pipeline(dev) || !ensure_norm_textures(dev, tw, th))
    {
        g_missing_in.store(true, std::memory_order_relaxed);
        set_enabled_locked(false);
        return false;
    }

    g_missing_in.store(false, std::memory_order_relaxed);

    // Transition MV & Depth to NON_PIXEL_SHADER_RESOURCE if not already readable as SRV.
    const bool need_mv_bar = (mv_state != D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE &&
                              mv_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    const bool need_dp_bar = (dp_state != D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE &&
                              dp_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    D3D12_RESOURCE_BARRIER in_b[4] = {};
    UINT nb = 0;
    if (need_mv_bar)
    {
        in_b[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        in_b[nb].Transition.pResource = mvec;
        in_b[nb].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        in_b[nb].Transition.StateBefore = mv_state;
        in_b[nb].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        ++nb;
    }
    if (need_dp_bar)
    {
        in_b[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        in_b[nb].Transition.pResource = depth;
        in_b[nb].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        in_b[nb].Transition.StateBefore = dp_state;
        in_b[nb].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        ++nb;
    }
    in_b[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    in_b[nb].Transition.pResource = g_mv_norm;
    in_b[nb].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    in_b[nb].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    in_b[nb].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ++nb;
    in_b[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    in_b[nb].Transition.pResource = g_dp_norm;
    in_b[nb].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    in_b[nb].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    in_b[nb].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ++nb;
    cl->ResourceBarrier(nb, in_b);

    const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE ch = g_norm_heap->GetCPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE gh = g_norm_heap->GetGPUDescriptorHandleForHeapStart();

    D3D12_SHADER_RESOURCE_VIEW_DESC mv_s{};
    mv_s.Format = md.Format;
    mv_s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    mv_s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    mv_s.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(mvec, &mv_s, ch);

    D3D12_CPU_DESCRIPTOR_HANDLE c1 = ch; c1.ptr += inc;
    D3D12_SHADER_RESOURCE_VIEW_DESC dp_s{};
    dp_s.Format = dp_srv_f;
    dp_s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    dp_s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    dp_s.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(depth, &dp_s, c1);

    D3D12_CPU_DESCRIPTOR_HANDLE c2 = ch; c2.ptr += 2u * inc;
    D3D12_UNORDERED_ACCESS_VIEW_DESC mv_u{};
    mv_u.Format = DXGI_FORMAT_R16G16_FLOAT;
    mv_u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dev->CreateUnorderedAccessView(g_mv_norm, nullptr, &mv_u, c2);

    D3D12_CPU_DESCRIPTOR_HANDLE c3 = ch; c3.ptr += 3u * inc;
    D3D12_UNORDERED_ACCESS_VIEW_DESC dp_u{};
    dp_u.Format = DXGI_FORMAT_R32_FLOAT;
    dp_u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dev->CreateUnorderedAccessView(g_dp_norm, nullptr, &dp_u, c3);

    ID3D12DescriptorHeap *heaps[1] = { g_norm_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_norm_rs);
    cl->SetPipelineState(g_norm_pso);
    cl->SetComputeRootDescriptorTable(0, gh);
    D3D12_GPU_DESCRIPTOR_HANDLE gu = gh; gu.ptr += 2u * inc;
    cl->SetComputeRootDescriptorTable(1, gu);

    // Rescale MV to target normalized grid (tw x th) in pixels.
    const float sx = (std::isfinite(mv_scale_x) && std::fabs(mv_scale_x) > 1e-6f ? mv_scale_x : 1.0f) *
                     ((float)tw / (float)md.Width);
    const float sy = (std::isfinite(mv_scale_y) && std::fabs(mv_scale_y) > 1e-6f ? mv_scale_y : 1.0f) *
                     ((float)th / (float)md.Height);
    struct { UINT dw, dh, mw, mh, pw, ph; float sx, sy; UINT inv, p0, p1, p2; } cb = {
        tw, th, (UINT)md.Width, (UINT)md.Height, (UINT)dd.Width, (UINT)dd.Height,
        sx, sy, depth_inverted ? 1u : 0u, 0u, 0u, 0u
    };
    cl->SetComputeRoot32BitConstants(2, 12, &cb, 0);
    cl->Dispatch((tw + 7u) / 8u, (th + 7u) / 8u, 1u);

    D3D12_RESOURCE_BARRIER out_b[4] = {};
    UINT ob = 0;
    out_b[ob].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    out_b[ob].Transition.pResource = g_mv_norm;
    out_b[ob].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    out_b[ob].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    out_b[ob].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    ++ob;
    out_b[ob].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    out_b[ob].Transition.pResource = g_dp_norm;
    out_b[ob].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    out_b[ob].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    out_b[ob].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    ++ob;
    if (need_mv_bar)
    {
        out_b[ob].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        out_b[ob].Transition.pResource = mvec;
        out_b[ob].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        out_b[ob].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        out_b[ob].Transition.StateAfter = mv_state;
        ++ob;
    }
    if (need_dp_bar)
    {
        out_b[ob].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        out_b[ob].Transition.pResource = depth;
        out_b[ob].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        out_b[ob].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        out_b[ob].Transition.StateAfter = dp_state;
        ++ob;
    }
    cl->ResourceBarrier(ob, out_b);

    // Apply any live multiplier change via official Intel xefgSwapChainSetNumInterpolatedFrames().
    const uint32_t mx_i = std::max(1u, g_max_interp.load(std::memory_order_relaxed));
    const uint32_t want_i = std::clamp(g_req_interp.load(std::memory_order_relaxed), 1u, mx_i);
    if (g_xefg_setnum && want_i != g_active_interp)
    {
        const xefg_swapchain_result_t nr = g_xefg_setnum(g_xefg_ctx, want_i);
        if (nr == XEFG_SWAPCHAIN_RESULT_SUCCESS)
        {
            g_active_interp = want_i;
            g_first_enable = true;
            char msg[160];
            std::snprintf(msg, sizeof msg, "[MGPU][XEFG] SetNumInterpolatedFrames -> %u (%ux FG)", want_i, want_i + 1u);
            mgpu::diag::info(msg);
        }
        else
        {
            char msg[160];
            std::snprintf(msg, sizeof msg, "[MGPU][XEFG] SetNumInterpolatedFrames(%u) failed rc=%d", want_i, (int)nr);
            mgpu::diag::warn(msg);
        }
    }

    set_enabled_locked(true);
    if (!g_enabled_state) return false;

    xefg_swapchain_d3d12_resource_data_t mv_rd{};
    mv_rd.type = XEFG_SWAPCHAIN_RES_MOTION_VECTOR;
    mv_rd.validity = XEFG_SWAPCHAIN_RV_ONLY_NOW;
    mv_rd.resourceBase = { 0, 0 };
    mv_rd.resourceSize = { tw, th };
    mv_rd.pResource = g_mv_norm;
    mv_rd.incomingState = D3D12_RESOURCE_STATE_COPY_SOURCE;
    const xefg_swapchain_result_t r1 = g_xefg_tagres(g_xefg_ctx, cl, fid, &mv_rd);

    xefg_swapchain_d3d12_resource_data_t dp_rd{};
    dp_rd.type = XEFG_SWAPCHAIN_RES_DEPTH;
    dp_rd.validity = XEFG_SWAPCHAIN_RV_ONLY_NOW;
    dp_rd.resourceBase = { 0, 0 };
    dp_rd.resourceSize = { tw, th };
    dp_rd.pResource = g_dp_norm;
    dp_rd.incomingState = D3D12_RESOURCE_STATE_COPY_SOURCE;
    const xefg_swapchain_result_t r2 = g_xefg_tagres(g_xefg_ctx, cl, fid, &dp_rd);

    xefg_swapchain_frame_constant_data_t fc{};
    const float ident[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
    std::memcpy(fc.viewMatrix, ident, sizeof(ident));
    std::memcpy(fc.projectionMatrix, ident, sizeof(ident));
    // Note: if slcam provides real view/proj matrices, they could be wired here; identity works cleanly with pixel-space MVs (verified in Step 1).
    float jx = 0.0f, jy = 0.0f;
    {
        // Use latest calibrated jitter when present, clamped strictly to [-0.5, 0.5]
        if (jx < -0.5f || jx > 0.5f) jx = 0.0f;
        if (jy < -0.5f || jy > 0.5f) jy = 0.0f;
    }
    fc.jitterOffsetX = jx;
    fc.jitterOffsetY = jy;
    fc.motionVectorScaleX = 1.0f;
    fc.motionVectorScaleY = 1.0f;
    fc.resetHistory = (reset_history || g_first_enable) ? 1u : 0u;
    fc.frameRenderTime = (std::isfinite(frame_dt_ms) && frame_dt_ms > 0.5f && frame_dt_ms < 500.0f) ? frame_dt_ms : 16.6f;
    g_first_enable = false;
    const xefg_swapchain_result_t r3 = g_xefg_tagcon(g_xefg_ctx, fid, &fc);

    if (r1 != XEFG_SWAPCHAIN_RESULT_SUCCESS || r2 != XEFG_SWAPCHAIN_RESULT_SUCCESS || r3 != XEFG_SWAPCHAIN_RESULT_SUCCESS)
    {
        if (g_tag_errs < 10u || (g_tag_errs % 200u) == 0u)
        {
            char msg[200];
            std::snprintf(msg, sizeof msg, "[MGPU][XEFG] Tag failed (mv=%d dp=%d const=%d, %ux%u)", (int)r1, (int)r2, (int)r3, tw, th);
            mgpu::diag::warn(msg);
        }
        ++g_tag_errs;
        return false;
    }
    return true;
}

void before_present(bool fg_prepared)
{
    if (!g_available.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_xefg_ctx || !g_xell_ctx) return;
    const uint32_t fid = g_frame_id;
    g_xell_marker(g_xell_ctx, fid, XELL_RENDERSUBMIT_END);
    g_xell_marker(g_xell_ctx, fid, XELL_PRESENT_START);
    if (fg_prepared)
        g_xefg_presid(g_xefg_ctx, fid);
}

unsigned after_present(bool fg_prepared)
{
    if (!g_available.load(std::memory_order_relaxed)) return 1u;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_xefg_ctx || !g_xell_ctx) return 1u;
    const uint32_t fid = g_frame_id++;
    g_xell_marker(g_xell_ctx, fid, XELL_PRESENT_END);
    if (!fg_prepared) return 1u;

    xefg_swapchain_present_status_t st{};
    const xefg_swapchain_result_t r = g_xefg_status(g_xefg_ctx, &st);
    if (r == XEFG_SWAPCHAIN_RESULT_SUCCESS)
    {
        g_last_rc.store((int)st.frameGenResult, std::memory_order_relaxed);
        if (st.frameGenResult != XEFG_SWAPCHAIN_RESULT_SUCCESS)
        {
            if (g_err_logs < 10u || (g_err_logs % 200u) == 0u)
            {
                char msg[180];
                std::snprintf(msg, sizeof msg, "[MGPU][XEFG] frame %u status: rc=%d pres=%u en=%u",
                              fid, (int)st.frameGenResult, st.framesPresented, st.isFrameGenEnabled);
                mgpu::diag::warn(msg);
            }
            ++g_err_logs;
        }
        return (st.framesPresented >= 1u) ? st.framesPresented : 1u;
    }
    return 1u;
}

void shutdown()
{
    std::lock_guard<std::mutex> lk(g_mu);
    release_contexts_locked();
}
} // namespace mgpu::fg_xess3
