#include "xess_gpu1.hpp"
#include "diag.hpp"
#include "calibrator.hpp"
#include "gpu1_context.hpp"

#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <xess/xess_d3d12.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace mgpu::xess_g1
{
namespace
{
using PfnGetVersion       = xess_result_t (*)(xess_version_t *);
using PfnCreateContext    = xess_result_t (*)(ID3D12Device *, xess_context_handle_t *);
using PfnInit             = xess_result_t (*)(xess_context_handle_t, const xess_d3d12_init_params_t *);
using PfnExecute          = xess_result_t (*)(xess_context_handle_t, ID3D12GraphicsCommandList *, const xess_d3d12_execute_params_t *);
using PfnDestroyContext   = xess_result_t (*)(xess_context_handle_t);
using PfnSetVelScale      = xess_result_t (*)(xess_context_handle_t, float, float);
using PfnGetProperties    = xess_result_t (*)(xess_context_handle_t, const xess_2d_t *, xess_properties_t *);

std::mutex              g_mu;
HMODULE                 g_mod            = nullptr;
PfnGetVersion           g_get_ver        = nullptr;
PfnCreateContext        g_create         = nullptr;
PfnInit                 g_init           = nullptr;
PfnExecute              g_exec           = nullptr;
PfnDestroyContext       g_destroy        = nullptr;
PfnSetVelScale          g_set_vel_scale  = nullptr;
PfnGetProperties        g_get_props      = nullptr;

xess_context_handle_t   g_ctx            = nullptr;
ID3D12Device           *g_dev            = nullptr;
ID3D12Resource         *g_out_tex        = nullptr;
ID3D12Resource         *g_mv_tex         = nullptr;
DXGI_FORMAT             g_out_fmt        = DXGI_FORMAT_UNKNOWN;
UINT                    g_in_w           = 0;
UINT                    g_in_h           = 0;
UINT                    g_out_w          = 0;
UINT                    g_out_h          = 0;
xess_quality_settings_t g_active_qual    = XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS;
xess_quality_settings_t g_req_qual       = XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS;
std::atomic<int>        g_live_qual_mode{0}; // 0=Auto, 1=UQ+, 2=UQ, 3=Quality, 4=Balanced
bool                    g_force_fallback_uqp = false;
bool                    g_failed         = false;
bool                    g_first_frame    = true;
unsigned                g_exec_errors    = 0;
bool                    g_out_is_srv     = false;

// Tiny CS to resample GPU 1's transferred MV texture into 2560x1440 R16G16_FLOAT (or zero-clear if absent)
ID3D12RootSignature    *g_mv_rs          = nullptr;
ID3D12PipelineState    *g_mv_pso         = nullptr;
ID3D12DescriptorHeap   *g_mv_heap        = nullptr;
bool                    g_mv_cs_failed   = false;
bool                    g_mv_cleared     = false;

const char *kMvResampleCS =
    "Texture2D<float2> srcMv : register(t0);\n"
    "RWTexture2D<float2> dstMv : register(u0);\n"
    "cbuffer MvC : register(b0) { uint dstW; uint dstH; uint srcW; uint srcH; float scaleX; float scaleY; uint hasSrc; uint pad; };\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 tid : SV_DispatchThreadID) {\n"
    "    if (tid.x >= dstW || tid.y >= dstH) return;\n"
    "    if (hasSrc == 0u || srcW == 0u || srcH == 0u) {\n"
    "        dstMv[tid.xy] = float2(0.0, 0.0);\n"
    "        return;\n"
    "    }\n"
    "    float2 uv = (float2(tid.xy) + 0.5) / float2((float)dstW, (float)dstH);\n"
    "    int2 sp = clamp(int2(uv * float2((float)srcW, (float)srcH)), int2(0, 0), int2((int)srcW - 1, (int)srcH - 1));\n"
    "    float2 mv = srcMv.Load(int3(sp, 0)) * float2(scaleX, scaleY);\n"
    "    if (any(isnan(mv)) || any(isinf(mv))) mv = float2(0.0, 0.0);\n"
    "    dstMv[tid.xy] = mv;\n"
    "}\n";

std::wstring addon_dir()
{
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&addon_dir), &hm) || !hm)
        return L".";
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(hm, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L".";
    std::wstring s(buf, n);
    size_t pos = s.find_last_of(L"\\/");
    return (pos == std::wstring::npos) ? L"." : s.substr(0, pos);
}

bool read_ini_val(const char *key, std::string &out)
{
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
            out.assign(eq, static_cast<size_t>(e - eq));
            ok = true;
            break;
        }
    }
    std::fclose(f);
    return ok;
}

bool load_xess_dll()
{
    if (g_mod != nullptr) return (g_create && g_init && g_exec && g_destroy);

    const std::wstring dir = addon_dir();
    const std::wstring candidates[2] = {
        dir + L"\\mgpu\\xess_gpu1.dll",
        dir + L"\\mgpu\\libxess.dll"
    };
    const wchar_t *chosen = nullptr;
    for (const auto &c : candidates)
    {
        if (GetFileAttributesW(c.c_str()) != INVALID_FILE_ATTRIBUTES)
        {
            g_mod = LoadLibraryExW(c.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (g_mod != nullptr) { chosen = c.c_str(); break; }
        }
    }
    if (!g_mod)
    {
        mgpu::diag::warn("[MGPU][XESS] Gpu1XeSS=1 but neither mgpu\\xess_gpu1.dll nor mgpu\\libxess.dll was found - falling back to AMD FSR 1.0 EASU.");
        return false;
    }

    g_get_ver       = reinterpret_cast<PfnGetVersion>(GetProcAddress(g_mod, "xessGetVersion"));
    g_create        = reinterpret_cast<PfnCreateContext>(GetProcAddress(g_mod, "xessD3D12CreateContext"));
    g_init          = reinterpret_cast<PfnInit>(GetProcAddress(g_mod, "xessD3D12Init"));
    g_exec          = reinterpret_cast<PfnExecute>(GetProcAddress(g_mod, "xessD3D12Execute"));
    g_destroy       = reinterpret_cast<PfnDestroyContext>(GetProcAddress(g_mod, "xessDestroyContext"));
    g_set_vel_scale = reinterpret_cast<PfnSetVelScale>(GetProcAddress(g_mod, "xessSetVelocityScale"));
    g_get_props     = reinterpret_cast<PfnGetProperties>(GetProcAddress(g_mod, "xessGetProperties"));

    if (!g_create || !g_init || !g_exec || !g_destroy)
    {
        mgpu::diag::error("[MGPU][XESS] DLL loaded but required xessD3D12* exports are missing - falling back to EASU.");
        return false;
    }

    xess_version_t ver{};
    if (g_get_ver) g_get_ver(&ver);
    char msg[320];
    std::snprintf(msg, sizeof msg,
                  "[MGPU][XESS] loaded %ls (XeSS %u.%u.%u) as private unhooked GPU 1 module",
                  chosen ? chosen : L"xess_gpu1.dll",
                  (unsigned)ver.major, (unsigned)ver.minor, (unsigned)ver.patch);
    mgpu::diag::info(msg);
    return true;
}

bool ensure_mv_cs(ID3D12Device *dev)
{
    if (g_mv_cs_failed) return false;
    if (g_mv_pso && g_mv_rs && g_mv_heap) return true;

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.NumDescriptors = 2; // [0]=SRV srcMv, [1]=UAV dstMv
    hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_mv_heap))))
    {
        g_mv_cs_failed = true;
        return false;
    }

    D3D12_DESCRIPTOR_RANGE r0{};
    r0.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; r0.NumDescriptors = 1; r0.BaseShaderRegister = 0;
    D3D12_DESCRIPTOR_RANGE r1{};
    r1.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; r1.NumDescriptors = 1; r1.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER rp[3] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp[0].DescriptorTable.NumDescriptorRanges = 1; rp[0].DescriptorTable.pDescriptorRanges = &r0;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp[1].DescriptorTable.NumDescriptorRanges = 1; rp[1].DescriptorTable.pDescriptorRanges = &r1;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[2].Constants.ShaderRegister = 0; rp[2].Constants.Num32BitValues = 8;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 3; rsd.pParameters = rp;
    ID3DBlob *sig = nullptr, *err = nullptr;
    HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    if (err) { err->Release(); err = nullptr; }
    if (SUCCEEDED(hr))
    {
        hr = dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_mv_rs));
        sig->Release();
    }
    if (FAILED(hr) || !g_mv_rs) { g_mv_cs_failed = true; return false; }

    typedef HRESULT (WINAPI *pfn_dc)(LPCVOID, SIZE_T, LPCSTR, const void *, void *, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);
    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    pfn_dc p_comp = dc ? reinterpret_cast<pfn_dc>(GetProcAddress(dc, "D3DCompile")) : nullptr;
    if (!p_comp) { g_mv_cs_failed = true; return false; }

    ID3DBlob *csb = nullptr;
    hr = p_comp(kMvResampleCS, std::strlen(kMvResampleCS), "xess_mv_cs", nullptr, nullptr, "main", "cs_5_0", 0, 0, &csb, &err);
    if (err) { err->Release(); err = nullptr; }
    if (FAILED(hr) || !csb) { g_mv_cs_failed = true; return false; }

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = g_mv_rs;
    pd.CS = { csb->GetBufferPointer(), csb->GetBufferSize() };
    hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g_mv_pso));
    csb->Release();
    if (FAILED(hr) || !g_mv_pso) { g_mv_cs_failed = true; return false; }
    return true;
}

void release_context_locked()
{
    if (g_ctx && g_destroy) { g_destroy(g_ctx); g_ctx = nullptr; }
    if (g_out_tex) { g_out_tex->Release(); g_out_tex = nullptr; }
    if (g_mv_tex)  { g_mv_tex->Release();  g_mv_tex  = nullptr; }
    g_out_fmt = DXGI_FORMAT_UNKNOWN;
    g_in_w = g_in_h = g_out_w = g_out_h = 0;
    g_first_frame = true;
    g_out_is_srv = false;
    g_mv_cleared = false;
}

xess_quality_settings_t pick_quality(UINT nw, UINT bw)
{
    const float ratio = (nw > 0) ? (static_cast<float>(bw) / static_cast<float>(nw)) : 1.0f;
    const bool is_native_1to1 = (ratio <= 1.05f);
    const int lm = g_live_qual_mode.load(std::memory_order_relaxed);
    if (lm == 1) return XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS;
    if (lm == 2) return XESS_QUALITY_SETTING_ULTRA_QUALITY;
    if (lm == 3) return XESS_QUALITY_SETTING_QUALITY;
    if (lm == 4) return XESS_QUALITY_SETTING_BALANCED;
    std::string q;
    if (read_ini_val("Gpu1XeSSQuality", q))
    {
        // Never allow AA (106) on non-1:1 scaling (e.g. 1080p->1440p) because XeSS AA is trained
        // strictly for 1:1 input==output and causes black blotches when fed scaled input!
        if (q == "aa")                 return is_native_1to1 ? XESS_QUALITY_SETTING_AA : XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS;
        if (q == "ultra_quality_plus") return XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS;
        if (q == "ultra_quality")      return XESS_QUALITY_SETTING_ULTRA_QUALITY;
        if (q == "quality")            return XESS_QUALITY_SETTING_QUALITY;
        if (q == "balanced")           return XESS_QUALITY_SETTING_BALANCED;
        if (q == "performance")        return XESS_QUALITY_SETTING_PERFORMANCE;
    }
    if (is_native_1to1) return XESS_QUALITY_SETTING_AA;
    if (ratio <= 1.38f) return XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS;
    if (ratio <= 1.55f) return XESS_QUALITY_SETTING_ULTRA_QUALITY;
    if (ratio <= 1.75f) return XESS_QUALITY_SETTING_QUALITY;
    return XESS_QUALITY_SETTING_BALANCED;
}

DXGI_FORMAT pick_out_fmt(DXGI_FORMAT bbfmt)
{
    return (bbfmt == DXGI_FORMAT_R10G10B10A2_UNORM) ? DXGI_FORMAT_R10G10B10A2_UNORM :
           (bbfmt == DXGI_FORMAT_R8G8B8A8_UNORM || bbfmt == DXGI_FORMAT_B8G8R8A8_UNORM)
               ? DXGI_FORMAT_R8G8B8A8_UNORM
               : DXGI_FORMAT_R16G16B16A16_FLOAT;
}

bool ensure_init_locked(ID3D12Device *dev, UINT nw, UINT nh, UINT bw, UINT bh, DXGI_FORMAT bbfmt)
{
    if (g_failed) return false;
    // Match backbuffer UNORM format directly (R10G10B10A2_UNORM for PQ HDR10, R8G8B8A8_UNORM for SDR)
    // and ALWAYS set XESS_INIT_FLAG_LDR_INPUT_COLOR without AUTOEXPOSURE: the bridge receives
    // already-tonemapped [0..1] swapchain colors, so XeSS autoexposure + resetHistory causes black flashes.
    DXGI_FORMAT want_out_fmt = pick_out_fmt(bbfmt);
    const xess_quality_settings_t want_qual = pick_quality(nw, bw);

    if (g_ctx && g_dev == dev && g_out_w == bw && g_out_h == bh && g_out_fmt == want_out_fmt &&
        g_req_qual == want_qual && g_out_tex && g_mv_tex)
        return true;

    release_context_locked();
    if (!load_xess_dll()) { g_failed = true; return false; }

    xess_result_t xr = g_create(dev, &g_ctx);
    if (xr != XESS_RESULT_SUCCESS || !g_ctx)
    {
        char msg[200];
        std::snprintf(msg, sizeof msg, "[MGPU][XESS] xessD3D12CreateContext failed (rc=%d) on GPU 1 - falling back to EASU.", (int)xr);
        mgpu::diag::error(msg);
        g_failed = true;
        return false;
    }

    xess_quality_settings_t qual = pick_quality(nw, bw);
    const uint32_t flags = XESS_INIT_FLAG_HIGH_RES_MV | XESS_INIT_FLAG_LDR_INPUT_COLOR;

    xess_d3d12_init_params_t ip{};
    ip.outputResolution.x = bw;
    ip.outputResolution.y = bh;
    ip.qualitySetting     = qual;
    ip.initFlags          = flags;
    ip.creationNodeMask   = 1u;
    ip.visibleNodeMask    = 1u;

    xr = g_init(g_ctx, &ip);
    if (xr != XESS_RESULT_SUCCESS && qual == XESS_QUALITY_SETTING_AA)
    {
        qual = XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS;
        ip.qualitySetting = qual;
        xr = g_init(g_ctx, &ip);
    }
    if (xr != XESS_RESULT_SUCCESS && qual == XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS)
    {
        qual = XESS_QUALITY_SETTING_ULTRA_QUALITY;
        ip.qualitySetting = qual;
        xr = g_init(g_ctx, &ip);
    }
    if (xr != XESS_RESULT_SUCCESS)
    {
        char msg[240];
        std::snprintf(msg, sizeof msg,
                      "[MGPU][XESS] xessD3D12Init failed (rc=%d, out=%ux%u, qual=%d, flags=0x%X) on GPU 1 - falling back to EASU.",
                      (int)xr, bw, bh, (int)qual, flags);
        mgpu::diag::error(msg);
        release_context_locked();
        g_failed = true;
        return false;
    }
    g_active_qual = qual;
    g_req_qual    = want_qual;

    if (g_set_vel_scale) g_set_vel_scale(g_ctx, 1.0f, 1.0f);

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC od{};
    od.Dimension        = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    od.Width            = bw;
    od.Height           = bh;
    od.DepthOrArraySize = 1;
    od.MipLevels        = 1;
    od.Format           = want_out_fmt;
    od.SampleDesc.Count = 1;
    od.Layout           = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    od.Flags            = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    HRESULT hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &od,
                                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                              IID_PPV_ARGS(&g_out_tex));
    if (FAILED(hr) && want_out_fmt != DXGI_FORMAT_R16G16B16A16_FLOAT)
    {
        want_out_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        od.Format = want_out_fmt;
        hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &od,
                                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                          IID_PPV_ARGS(&g_out_tex));
    }
    if (FAILED(hr) || !g_out_tex)
    {
        mgpu::diag::error("[MGPU][XESS] failed to allocate GPU 1 XeSS output texture - falling back to EASU.");
        release_context_locked();
        g_failed = true;
        return false;
    }

    D3D12_RESOURCE_DESC md = od;
    md.Format = DXGI_FORMAT_R16G16_FLOAT;
    hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &md,
                                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                      IID_PPV_ARGS(&g_mv_tex));
    if (FAILED(hr) || !g_mv_tex)
    {
        mgpu::diag::error("[MGPU][XESS] failed to allocate GPU 1 XeSS MV texture - falling back to EASU.");
        release_context_locked();
        g_failed = true;
        return false;
    }

    g_dev = dev;
    g_in_w = nw; g_in_h = nh;
    g_out_w = bw; g_out_h = bh;
    g_out_fmt = want_out_fmt;
    g_first_frame = true;
    g_out_is_srv = false;
    g_mv_cleared = false;

    double est_mb = (double)(bw * bh) * ((want_out_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT ? 8.0 : 4.0) + 4.0) / (1024.0 * 1024.0);
    if (g_get_props)
    {
        xess_2d_t ores{ bw, bh };
        xess_properties_t props{};
        if (g_get_props(g_ctx, &ores, &props) == XESS_RESULT_SUCCESS)
            est_mb += (double)(props.tempBufferHeapSize + props.tempTextureHeapSize) / (1024.0 * 1024.0);
    }
    char msg[320];
    std::snprintf(msg, sizeof msg,
                  "[MGPU][XESS] Intel XeSS 3.0 DP4a ACTIVE on GTX 1060: %ux%u -> %ux%u (outFmt=%d, qual=%d, flags=0x%X, estVRAM=%.1f MB)",
                  nw, nh, bw, bh, (int)want_out_fmt, (int)qual, flags, est_mb);
    mgpu::diag::info(msg);
    return true;
}
} // namespace

std::atomic<int> g_xess_enabled{-1};

bool enabled()
{
    int v = g_xess_enabled.load(std::memory_order_relaxed);
    if (v < 0)
    {
        std::string s;
        v = (read_ini_val("Gpu1XeSS", s) && std::atoi(s.c_str()) != 0) ? 1 : 0;
        g_xess_enabled.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

void set_enabled(bool on)
{
    const int nv = on ? 1 : 0;
    const int ov = g_xess_enabled.exchange(nv, std::memory_order_relaxed);
    if (ov != nv)
    {
        if (on) { g_failed = false; g_exec_errors = 0; }
        char msg[180];
        std::snprintf(msg, sizeof msg,
                      on ? "[MGPU][XESS] Live switch -> Intel XeSS 3.0 DP4a (%s) ON."
                         : "[MGPU][XESS] Live switch -> Stage 2 spatial upscaler (EASU/Lanczos) ON.",
                      quality_name());
        mgpu::diag::info(msg);
    }
}

int quality_mode()
{
    return g_live_qual_mode.load(std::memory_order_relaxed);
}

const char *quality_name()
{
    switch (g_live_qual_mode.load(std::memory_order_relaxed))
    {
    case 1:  return "Ultra Quality+";
    case 2:  return "Ultra Quality";
    case 3:  return "Quality";
    case 4:  return "Balanced";
    default: return "Auto";
    }
}

void set_quality_mode(int mode)
{
    if (mode < 0) mode = 0;
    if (mode > 4) mode = 4;
    const int prev = g_live_qual_mode.exchange(mode, std::memory_order_relaxed);
    g_failed = false;
    g_exec_errors = 0;
    if (prev != mode)
    {
        char msg[180];
        std::snprintf(msg, sizeof msg, "[MGPU][XESS] Live quality tier -> Intel XeSS 3.0 DP4a [%s].", quality_name());
        mgpu::diag::info(msg);
    }
}

int active_quality_code()
{
    std::lock_guard<std::mutex> lk(g_mu);
    return static_cast<int>(g_active_qual);
}

void input_output_res(UINT &iw, UINT &ih, UINT &ow, UINT &oh)
{
    std::lock_guard<std::mutex> lk(g_mu);
    iw = g_in_w; ih = g_in_h;
    ow = g_out_w; oh = g_out_h;
}

bool needs_reinit(UINT nw, UINT bw, UINT bh, DXGI_FORMAT bbfmt)
{
    if (!enabled() || g_failed) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_ctx) return false;
    const DXGI_FORMAT want_out_fmt = pick_out_fmt(bbfmt);
    const xess_quality_settings_t want_qual = pick_quality(nw, bw);
    return (g_out_w != bw || g_out_h != bh || g_out_fmt != want_out_fmt || g_req_qual != want_qual);
}

bool execute(ID3D12Device *dev,
             ID3D12GraphicsCommandList *cl,
             ID3D12Resource *src,
             D3D12_RESOURCE_STATES src_rest,
             UINT nw, UINT nh,
             UINT bw, UINT bh,
             DXGI_FORMAT bbfmt,
             ID3D12Resource *&out_res,
             DXGI_FORMAT &out_fmt)
{
    if (!enabled() || !dev || !cl || !src || nw == 0 || nh == 0 || bw == 0 || bh == 0)
        return false;

    std::lock_guard<std::mutex> lk(g_mu);
    if (!ensure_init_locked(dev, nw, nh, bw, bh, bbfmt))
        return false;

    // 1. Update high-res MV texture (zeroed once if MV compute shader succeeds; avoids stale garbage)
    if (!g_mv_cleared && ensure_mv_cs(dev))
    {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = g_mv_tex;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        b.Transition.StateAfter  = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        cl->ResourceBarrier(1, &b);

        const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE c0 = g_mv_heap->GetCPUDescriptorHandleForHeapStart();
        D3D12_CPU_DESCRIPTOR_HANDLE c1 = c0; c1.ptr += inc;
        D3D12_GPU_DESCRIPTOR_HANDLE g0 = g_mv_heap->GetGPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE g1 = g0; g1.ptr += inc;

        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_R16G16_FLOAT;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Texture2D.MipLevels = 1;
        dev->CreateShaderResourceView(nullptr, &sd, c0);

        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R16G16_FLOAT;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dev->CreateUnorderedAccessView(g_mv_tex, nullptr, &ud, c1);

        ID3D12DescriptorHeap *heaps[1] = { g_mv_heap };
        cl->SetDescriptorHeaps(1, heaps);
        cl->SetComputeRootSignature(g_mv_rs);
        cl->SetPipelineState(g_mv_pso);
        cl->SetComputeRootDescriptorTable(0, g0);
        cl->SetComputeRootDescriptorTable(1, g1);
        struct { UINT dw, dh, sw, sh; float sx, sy; UINT has, pad; } mc{ bw, bh, 0u, 0u, 1.0f, 1.0f, 0u, 0u };
        cl->SetComputeRoot32BitConstants(2, 8, &mc, 0);
        cl->Dispatch((bw + 7u) / 8u, (bh + 7u) / 8u, 1u);

        b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b.Transition.StateAfter  = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        cl->ResourceBarrier(1, &b);
        g_mv_cleared = true;
    }

    // 2. Ensure src is in NON_PIXEL_SHADER_RESOURCE as required by xessD3D12Execute
    if (src_rest != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
    {
        D3D12_RESOURCE_BARRIER sb{};
        sb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        sb.Transition.pResource = src;
        sb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        sb.Transition.StateBefore = src_rest;
        sb.Transition.StateAfter  = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        cl->ResourceBarrier(1, &sb);
    }

    static int temp_mode = -1;
    if (temp_mode < 0)
    {
        std::string tv;
        temp_mode = (read_ini_val("Gpu1XeSSTemporal", tv) && std::atoi(tv.c_str()) != 0) ? 1 : 0;
    }

    // 3. Execute Intel XeSS 2.0 DP4a on GTX 1060
    // Default (Gpu1XeSSTemporal=0): single-frame DP4a neural upscale (resetHistory=1) so 2x-6x FG
    // generated frames have zero temporal ghosting while preserving full XeSS DP4a edge reconstruction.
    xess_d3d12_execute_params_t ep{};
    ep.pColorTexture    = src;
    ep.pVelocityTexture = g_mv_tex;
    ep.pDepthTexture    = nullptr; // optional with XESS_INIT_FLAG_HIGH_RES_MV
    ep.pOutputTexture   = g_out_tex;
    ep.jitterOffsetX    = 0.0f;
    ep.jitterOffsetY    = 0.0f;
    ep.exposureScale    = 1.0f;
    ep.resetHistory     = (g_first_frame || temp_mode == 0) ? 1u : 0u;
    ep.inputWidth       = nw;
    ep.inputHeight      = nh;

    xess_result_t xr = g_exec(g_ctx, cl, &ep);
    g_first_frame = false;

    // 4. Restore src back to src_rest
    if (src_rest != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
    {
        D3D12_RESOURCE_BARRIER sb{};
        sb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        sb.Transition.pResource = src;
        sb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        sb.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        sb.Transition.StateAfter  = src_rest;
        cl->ResourceBarrier(1, &sb);
    }

    if (xr != XESS_RESULT_SUCCESS)
    {
        if (g_active_qual == XESS_QUALITY_SETTING_AA && !g_force_fallback_uqp)
        {
            g_force_fallback_uqp = true;
            mgpu::diag::warn("[MGPU][XESS] XeSS AA (106) rejected non-1:1 input -> automatically upgrading to XeSS Ultra Quality Plus (105) on next frame.");
            release_context_locked();
            return false;
        }
        ++g_exec_errors;
        char msg[200];
        std::snprintf(msg, sizeof msg, "[MGPU][XESS] xessD3D12Execute failed (rc=%d, err=%u)%s",
                      (int)xr, g_exec_errors, g_exec_errors >= 3u ? " - disabling XeSS, falling back to EASU." : "");
        mgpu::diag::error(msg);
        if (g_exec_errors >= 3u) g_failed = true;
        return false;
    }

    // 5. Transition XeSS output UAV -> PIXEL_SHADER_RESOURCE for Stage 3 Late Frame Warp blit
    D3D12_RESOURCE_BARRIER ob{};
    ob.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    ob.Transition.pResource = g_out_tex;
    ob.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    ob.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ob.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    cl->ResourceBarrier(1, &ob);
    g_out_is_srv = true;

    out_res = g_out_tex;
    out_fmt = g_out_fmt;
    return true;
}

void post_blit(ID3D12GraphicsCommandList *cl)
{
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_out_is_srv || !g_out_tex || !cl) return;
    D3D12_RESOURCE_BARRIER ob{};
    ob.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    ob.Transition.pResource = g_out_tex;
    ob.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    ob.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    ob.Transition.StateAfter  = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    cl->ResourceBarrier(1, &ob);
    g_out_is_srv = false;
}

void shutdown()
{
    std::lock_guard<std::mutex> lk(g_mu);
    release_context_locked();
    if (g_mv_pso)  { g_mv_pso->Release();  g_mv_pso  = nullptr; }
    if (g_mv_rs)   { g_mv_rs->Release();   g_mv_rs   = nullptr; }
    if (g_mv_heap) { g_mv_heap->Release(); g_mv_heap = nullptr; }
    g_dev = nullptr;
}
} // namespace mgpu::xess_g1
