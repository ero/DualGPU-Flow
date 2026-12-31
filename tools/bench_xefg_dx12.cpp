// Standalone Real GTX 1060 (GP106) Hardware Benchmark for Intel XeSS-FG 3.0.2 (libxess_fg.dll + libxell.dll)
// Uses real Cyberpunk 2077 .mgpuq quadruplets (RGB + Depth + MV) at 1920x1080 and 2560x1440 R10G10B10A2_UNORM HDR10.
// Measures: passthrough overhead (FG disabled), steady-state 2x FG time, framesPresented, frameGenResult, and ResizeBuffers.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../ext/xess/inc/xell/xell.h"
#include "../ext/xess/inc/xell/xell_d3d12.h"
#include "../ext/xess/inc/xess_fg/xefg_swapchain.h"
#include "../ext/xess/inc/xess_fg/xefg_swapchain_d3d12.h"

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "user32.lib")

// Dynamic function pointers for libxell.dll & libxess_fg.dll
using PfnXellCreate      = xell_result_t (*)(ID3D12Device *, xell_context_handle_t *);
using PfnXellDestroy     = xell_result_t (*)(xell_context_handle_t);
using PfnXellSetSleep    = xell_result_t (*)(xell_context_handle_t, const xell_sleep_params_t *);
using PfnXellMarker      = xell_result_t (*)(xell_context_handle_t, uint32_t, xell_latency_marker_type_t);
using PfnXellGetVersion  = xell_result_t (*)(xell_version_t *);

using PfnXefgGetVer      = xefg_swapchain_result_t (*)(xefg_swapchain_version_t *);
using PfnXefgCreate      = xefg_swapchain_result_t (*)(ID3D12Device *, xefg_swapchain_handle_t *);
using PfnXefgDestroy     = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t);
using PfnXefgSetLog      = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, xefg_swapchain_logging_level_t, xefg_swapchain_app_log_callback_t, void *);
using PfnXefgSetLL       = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, void *);
using PfnXefgGetProps    = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, const xefg_swapchain_d3d12_init_params_t *, uint32_t, uint32_t, DXGI_FORMAT, xefg_swapchain_properties_t *);
using PfnXefgBuildPipes  = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, ID3D12PipelineLibrary *, uint8_t, uint32_t);
using PfnXefgInitDesc    = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, HWND, const DXGI_SWAP_CHAIN_DESC1 *, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC *, ID3D12CommandQueue *, IDXGIFactory2 *, const xefg_swapchain_d3d12_init_params_t *);
using PfnXefgGetSC       = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, REFIID, void **);
using PfnXefgSetEnabled  = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t);
using PfnXefgTagRes      = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, ID3D12CommandList *, uint32_t, const xefg_swapchain_d3d12_resource_data_t *);
using PfnXefgTagConst    = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t, const xefg_swapchain_frame_constant_data_t *);
using PfnXefgSetPresId   = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, uint32_t);
using PfnXefgGetStatus   = xefg_swapchain_result_t (*)(xefg_swapchain_handle_t, xefg_swapchain_present_status_t *);

static void log_cb(const char *msg, xefg_swapchain_logging_level_t lvl, void *)
{
    if (lvl >= XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING)
        printf("[XeFG-LOG lvl=%d] %s\n", (int)lvl, msg ? msg : "");
}

static float fp16_to_f32(uint16_t h)
{
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out = 0;
    if (e == 0)
    {
        if (m == 0) out = s;
        else { while (!(m & 0x400u)) { m <<= 1; --e; } ++e; m &= ~0x400u; out = s | ((e + 112u) << 23) | (m << 13); }
    }
    else if (e == 31u) out = s | 0x7F800000u | (m << 13);
    else out = s | ((e + 112u) << 23) | (m << 13);
    float f = 0.0f; std::memcpy(&f, &out, 4); return f;
}

static uint16_t f32_to_fp16(float x)
{
    uint32_t b = 0; std::memcpy(&b, &x, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int32_t e = (int32_t)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = b & 0x007FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

struct MgFrame
{
    std::vector<uint32_t> rgb10a2; // packed R10G10B10A2_UNORM
    std::vector<float>    depth;   // R32_FLOAT (inverted Z: near=1, far=0)
    std::vector<uint16_t> mv;      // R16G16_FLOAT (pixels)
};

static bool load_mgpuq(const char *path, std::vector<MgFrame> &frames, uint32_t &w, uint32_t &h, uint32_t &flags)
{
    FILE *fp = nullptr;
    if (fopen_s(&fp, path, "rb") != 0 || !fp) return false;
    uint32_t hdr[10] = {};
    if (fread(hdr, 4, 10, fp) != 10 || hdr[0] != 0x5150474Du) { fclose(fp); return false; }
    uint32_t n = hdr[2]; w = hdr[3]; h = hdr[4]; flags = hdr[8];
    if (n < 3) { fclose(fp); return false; }
    fseek(fp, 200L + (long)n * 40L, SEEK_SET);
    size_t px = (size_t)w * (size_t)h;
    std::vector<uint16_t> cz(px * 4u);
    std::vector<uint16_t> mv(px * 2u);
    frames.resize(n);
    for (uint32_t fi = 0; fi < n; ++fi)
    {
        if (fread(cz.data(), 2, px * 4u, fp) != px * 4u) { fclose(fp); return false; }
        if (fread(mv.data(), 2, px * 2u, fp) != px * 2u) { fclose(fp); return false; }
        frames[fi].rgb10a2.resize(px);
        frames[fi].depth.resize(px);
        frames[fi].mv.resize(px * 2u);
        for (size_t i = 0; i < px; ++i)
        {
            float r = std::clamp(fp16_to_f32(cz[i * 4 + 0]), 0.0f, 1.0f);
            float g = std::clamp(fp16_to_f32(cz[i * 4 + 1]), 0.0f, 1.0f);
            float b = std::clamp(fp16_to_f32(cz[i * 4 + 2]), 0.0f, 1.0f);
            float d = std::clamp(fp16_to_f32(cz[i * 4 + 3]), 0.0f, 1.0f);
            uint32_t ri = (uint32_t)(r * 1023.0f + 0.5f);
            uint32_t gi = (uint32_t)(g * 1023.0f + 0.5f);
            uint32_t bi = (uint32_t)(b * 1023.0f + 0.5f);
            frames[fi].rgb10a2[i] = ri | (gi << 10) | (bi << 20) | (3u << 30);
            frames[fi].depth[i] = d;
            float mx = fp16_to_f32(mv[i * 2 + 0]);
            float my = fp16_to_f32(mv[i * 2 + 1]);
            if (!std::isfinite(mx)) mx = 0.0f;
            if (!std::isfinite(my)) my = 0.0f;
            frames[fi].mv[i * 2 + 0] = f32_to_fp16(mx);
            frames[fi].mv[i * 2 + 1] = f32_to_fp16(my);
        }
    }
    fclose(fp);
    return true;
}

static ID3D12Resource *make_tex(ID3D12Device *dev, uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = fmt; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    ID3D12Resource *r = nullptr;
    HRESULT hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r));
    if (FAILED(hr)) { printf("CreateCommittedResource failed hr=0x%08X (%ux%u fmt=%d)\n", (unsigned)hr, w, h, (int)fmt); return nullptr; }
    return r;
}

static ID3D12Resource *upload_tex_2d(ID3D12Device *dev, ID3D12GraphicsCommandList *cl, ID3D12Resource *tex,
                                     const void *src_data, uint32_t w, uint32_t h, uint32_t bpp, DXGI_FORMAT fmt)
{
    uint32_t row_bytes = w * bpp;
    uint32_t pitch = (row_bytes + 255u) & ~255u;
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = (UINT64)pitch * h;
    bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource *up = nullptr;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up));
    uint8_t *dst = nullptr;
    up->Map(0, nullptr, (void **)&dst);
    const uint8_t *sp = static_cast<const uint8_t *>(src_data);
    for (uint32_t y = 0; y < h; ++y)
        std::memcpy(dst + (size_t)y * pitch, sp + (size_t)y * row_bytes, row_bytes);
    up->Unmap(0, nullptr);

    D3D12_TEXTURE_COPY_LOCATION s{}, t{};
    s.pResource = up; s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    s.PlacedFootprint.Footprint.Format = fmt;
    s.PlacedFootprint.Footprint.Width = w;
    s.PlacedFootprint.Footprint.Height = h;
    s.PlacedFootprint.Footprint.Depth = 1;
    s.PlacedFootprint.Footprint.RowPitch = pitch;
    t.pResource = tex; t.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    cl->CopyTextureRegion(&t, 0, 0, 0, &s, nullptr);
    return up;
}

static LRESULT CALLBACK dummy_wndproc(HWND hw, UINT msg, WPARAM wp, LPARAM lp)
{
    return DefWindowProcW(hw, msg, wp, lp);
}

int main()
{
    const wchar_t *dll_dir = L"assets\\xess302";
    std::wstring p_xell = std::wstring(dll_dir) + L"\\libxell.dll";
    std::wstring p_xefg = std::wstring(dll_dir) + L"\\libxess_fg.dll";
    HMODULE h_xell = LoadLibraryExW(p_xell.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    HMODULE h_xefg = LoadLibraryExW(p_xefg.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!h_xell || !h_xefg) { printf("Failed to load DLLs (xell=%p, xefg=%p, err=%lu)\n", (void*)h_xell, (void*)h_xefg, GetLastError()); return 1; }

    auto xellCreate     = (PfnXellCreate)GetProcAddress(h_xell, "xellD3D12CreateContext");
    auto xellDestroy    = (PfnXellDestroy)GetProcAddress(h_xell, "xellDestroyContext");
    auto xellSetSleep   = (PfnXellSetSleep)GetProcAddress(h_xell, "xellSetSleepMode");
    auto xellMarker     = (PfnXellMarker)GetProcAddress(h_xell, "xellAddMarkerData");
    auto xellGetVer     = (PfnXellGetVersion)GetProcAddress(h_xell, "xellGetVersion");

    auto xefgGetVer     = (PfnXefgGetVer)GetProcAddress(h_xefg, "xefgSwapChainGetVersion");
    auto xefgCreate     = (PfnXefgCreate)GetProcAddress(h_xefg, "xefgSwapChainD3D12CreateContext");
    auto xefgDestroy    = (PfnXefgDestroy)GetProcAddress(h_xefg, "xefgSwapChainDestroy");
    auto xefgSetLog     = (PfnXefgSetLog)GetProcAddress(h_xefg, "xefgSwapChainSetLoggingCallback");
    auto xefgSetLL      = (PfnXefgSetLL)GetProcAddress(h_xefg, "xefgSwapChainSetLatencyReduction");
    auto xefgGetProps   = (PfnXefgGetProps)GetProcAddress(h_xefg, "xefgSwapChainD3D12GetProperties");
    auto xefgBuildPipes = (PfnXefgBuildPipes)GetProcAddress(h_xefg, "xefgSwapChainD3D12BuildPipelines");
    auto xefgInitDesc   = (PfnXefgInitDesc)GetProcAddress(h_xefg, "xefgSwapChainD3D12InitFromSwapChainDesc");
    auto xefgGetSC      = (PfnXefgGetSC)GetProcAddress(h_xefg, "xefgSwapChainD3D12GetSwapChainPtr");
    auto xefgSetEnabled = (PfnXefgSetEnabled)GetProcAddress(h_xefg, "xefgSwapChainSetEnabled");
    auto xefgTagRes     = (PfnXefgTagRes)GetProcAddress(h_xefg, "xefgSwapChainD3D12TagFrameResource");
    auto xefgTagConst   = (PfnXefgTagConst)GetProcAddress(h_xefg, "xefgSwapChainTagFrameConstants");
    auto xefgSetPresId  = (PfnXefgSetPresId)GetProcAddress(h_xefg, "xefgSwapChainSetPresentId");
    auto xefgGetStatus  = (PfnXefgGetStatus)GetProcAddress(h_xefg, "xefgSwapChainGetLastPresentStatus");

    xell_version_t lv{}; xellGetVer(&lv);
    xefg_swapchain_version_t fv{}; xefgGetVer(&fv);
    printf("XeLL v%u.%u.%u | XeSS-FG v%u.%u.%u\n", lv.major, lv.minor, lv.patch, fv.major, fv.minor, fv.patch);

    const char *up = getenv("USERPROFILE");
    std::string scene_path_str = std::string(up ? up : ".") + "\\MGPU_Datasets\\Cyberpunk2077\\20261227_221139_014_bm13_plaza_pedestrians_close_n6.mgpuq";
    const char *scene_path = scene_path_str.c_str();
    std::vector<MgFrame> frames;
    uint32_t mw = 0, mh = 0, mflags = 0;
    if (!load_mgpuq(scene_path, frames, mw, mh, mflags))
    { printf("Failed loading .mgpuq: %s\n", scene_path); return 1; }
    printf("Loaded %zu Cyberpunk frames (%ux%u, flags=0x%X)\n", frames.size(), mw, mh, mflags);

    // Find GTX 1060
    IDXGIFactory4 *fac = nullptr;
    CreateDXGIFactory2(0, IID_PPV_ARGS(&fac));
    IDXGIAdapter1 *chosen = nullptr;
    DXGI_ADAPTER_DESC1 desc{};
    for (UINT i = 0; ; ++i)
    {
        IDXGIAdapter1 *ad = nullptr;
        if (fac->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
        ad->GetDesc1(&desc);
        if (wcsstr(desc.Description, L"GTX 1060") != nullptr || desc.VendorId == 0x10DE) { chosen = ad; break; }
        ad->Release();
    }
    if (!chosen) { printf("GTX 1060 not found!\n"); return 1; }
    printf("GPU: %ls (VRAM=%.0f MB, LUID=%08lX:%08lX)\n", desc.Description, (double)desc.DedicatedVideoMemory / (1024.0 * 1024.0), desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart);

    ID3D12Device *dev = nullptr;
    if (FAILED(D3D12CreateDevice(chosen, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { printf("CreateDevice failed\n"); return 1; }
    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue *q = nullptr; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ID3D12CommandAllocator *ca = nullptr; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ID3D12GraphicsCommandList *cl = nullptr; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl));
    cl->Close();
    ID3D12Fence *fence = nullptr; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 fval = 0;
    auto wait_gpu = [&]() {
        ++fval; q->Signal(fence, fval);
        if (fence->GetCompletedValue() < fval) { fence->SetEventOnCompletion(fval, ev); WaitForSingleObject(ev, 10000); }
    };

    // Create borderless popup window (invisible/offscreen or non-activated so we don't disturb desktop)
    WNDCLASSEXW wc{}; wc.cbSize = sizeof(wc); wc.lpfnWndProc = dummy_wndproc;
    wc.hInstance = GetModuleHandleW(nullptr); wc.lpszClassName = L"XeFGBenchWnd";
    RegisterClassExW(&wc);
    HWND hwnd = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, L"XeFGBenchWnd", L"XeFG Bench",
                                WS_POPUP, 0, 0, 1920, 1080, nullptr, nullptr, wc.hInstance, nullptr);
    ShowWindow(hwnd, SW_SHOWNOACTIVATE);

    // Init XeLL + XeSS-FG
    xell_context_handle_t xellCtx = nullptr;
    xell_result_t lr = xellCreate(dev, &xellCtx);
    printf("xellD3D12CreateContext -> %d\n", (int)lr);
    xell_sleep_params_t sp{}; sp.bLowLatencyMode = 1;
    xellSetSleep(xellCtx, &sp);

    xefg_swapchain_handle_t xefgCtx = nullptr;
    xefg_swapchain_result_t fr = xefgCreate(dev, &xefgCtx);
    printf("xefgSwapChainD3D12CreateContext -> %d\n", (int)fr);
    xefgSetLog(xefgCtx, XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING, log_cb, nullptr);
    fr = xefgSetLL(xefgCtx, xellCtx);
    printf("xefgSwapChainSetLatencyReduction -> %d\n", (int)fr);

    const uint32_t initFlags = XEFG_SWAPCHAIN_INIT_FLAG_INVERTED_DEPTH;
    xefg_swapchain_d3d12_init_params_t ip{};
    ip.initFlags = initFlags;
    ip.maxInterpolatedFrames = XEFG_SWAPCHAIN_USE_MAX_SUPPORTED_INTERPOLATED_FRAMES;
    ip.uiMode = XEFG_SWAPCHAIN_UI_MODE_NONE;

    xefg_swapchain_properties_t props{};
    fr = xefgGetProps(xefgCtx, &ip, 1920, 1080, DXGI_FORMAT_R10G10B10A2_UNORM, &props);
    printf("GetProperties(1080p HDR10) -> %d | maxInterp=%u | descs=%u | bufHeap=%.1f MB | texHeap=%.1f MB\n",
           (int)fr, props.maxSupportedInterpolations, props.requiredDescriptorCount,
           props.tempBufferHeapSize / (1024.0 * 1024.0), props.tempTextureHeapSize / (1024.0 * 1024.0));

    auto tb0 = std::chrono::high_resolution_clock::now();
    fr = xefgBuildPipes(xefgCtx, nullptr, 1, initFlags);
    double build_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tb0).count();
    printf("BuildPipelines(blocking) -> %d (%.1f ms)\n", (int)fr, build_ms);

    DXGI_SWAP_CHAIN_DESC1 scd{};
    scd.Width = 1920; scd.Height = 1080;
    scd.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
    scd.SampleDesc.Count = 1;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = 3;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.Scaling = DXGI_SCALING_STRETCH;
    scd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;

    fr = xefgInitDesc(xefgCtx, hwnd, &scd, nullptr, q, fac, &ip);
    printf("InitFromSwapChainDesc(1080p HDR10) -> %d\n", (int)fr);
    if (fr != XEFG_SWAPCHAIN_RESULT_SUCCESS) return 2;

    IDXGISwapChain3 *sc3 = nullptr;
    fr = xefgGetSC(xefgCtx, __uuidof(IDXGISwapChain3), (void **)&sc3);
    printf("GetSwapChainPtr -> %d (sc3=%p)\n", (int)fr, (void *)sc3);
    if (fr != XEFG_SWAPCHAIN_RESULT_SUCCESS || !sc3) return 3;

    // Upload real .mgpuq frames to GPU textures
    const size_t NF = frames.size();
    std::vector<ID3D12Resource *> texCol(NF), texDep(NF), texMv(NF), keepUps;
    ca->Reset(); cl->Reset(ca, nullptr);
    for (size_t i = 0; i < NF; ++i)
    {
        texCol[i] = make_tex(dev, mw, mh, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        texDep[i] = make_tex(dev, mw, mh, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST);
        texMv[i]  = make_tex(dev, mw, mh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST);
        keepUps.push_back(upload_tex_2d(dev, cl, texCol[i], frames[i].rgb10a2.data(), mw, mh, 4, DXGI_FORMAT_R10G10B10A2_UNORM));
        keepUps.push_back(upload_tex_2d(dev, cl, texDep[i], frames[i].depth.data(), mw, mh, 4, DXGI_FORMAT_R32_FLOAT));
        keepUps.push_back(upload_tex_2d(dev, cl, texMv[i],  frames[i].mv.data(), mw, mh, 4, DXGI_FORMAT_R16G16_FLOAT));
        D3D12_RESOURCE_BARRIER b[3] = {};
        for (int k = 0; k < 3; ++k) {
            b[k].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b[k].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b[k].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            b[k].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }
        b[0].Transition.pResource = texCol[i];
        b[1].Transition.pResource = texDep[i];
        b[2].Transition.pResource = texMv[i];
        cl->ResourceBarrier(3, b);
    }
    cl->Close();
    ID3D12CommandList *ls[1] = { cl };
    q->ExecuteCommandLists(1, ls);
    wait_gpu();
    for (auto *u : keepUps) u->Release();
    keepUps.clear();

    ID3D12Resource *bb[3] = {};
    auto get_bbs = [&]() {
        for (int i = 0; i < 3; ++i) { if (bb[i]) bb[i]->Release(); sc3->GetBuffer(i, IID_PPV_ARGS(&bb[i])); }
    };
    get_bbs();

    auto run_bench = [&](const char *label, uint32_t w, uint32_t h, bool fg_on, int iters, float mv_scale) {
        xefgSetEnabled(xefgCtx, fg_on ? 1u : 0u);
        uint32_t fid_base = (uint32_t)fval * 10u + 1u;
        static uint32_t g_fid = 1;
        int ok2x = 0, bad_rc = 0, last_rc = 0;
        uint32_t last_pres = 0, last_en = 0;
        // Build identity 4x4 row-major
        float ident[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };

        // Warmup 4 frames
        auto step_frame = [&](int idx, bool &is_2x, xefg_swapchain_present_status_t &st_out) -> double {
            MSG msg{}; while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
            uint32_t fid = g_fid++;
            xellMarker(xellCtx, fid, XELL_SIMULATION_START);
            xellMarker(xellCtx, fid, XELL_SIMULATION_END);
            xellMarker(xellCtx, fid, XELL_RENDERSUBMIT_START);
            auto t0 = std::chrono::high_resolution_clock::now();

            size_t fi = (size_t)idx % (NF * 2 - 2);
            if (fi >= NF) fi = (NF * 2 - 2) - fi; // ping-pong 0..5..0

            UINT bbi = sc3->GetCurrentBackBufferIndex();
            ca->Reset(); cl->Reset(ca, nullptr);

            D3D12_RESOURCE_BARRIER b0{}; b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b0.Transition.pResource = bb[bbi]; b0.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b0.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT; b0.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            cl->ResourceBarrier(1, &b0);

            D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
            src.pResource = texCol[fi]; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst.pResource = bb[bbi]; dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            D3D12_BOX box{ 0, 0, 0, std::min(mw, w), std::min(mh, h), 1 };
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);

            b0.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; b0.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
            cl->ResourceBarrier(1, &b0);

            if (fg_on)
            {
                xefg_swapchain_d3d12_resource_data_t mv_rd{};
                mv_rd.type = XEFG_SWAPCHAIN_RES_MOTION_VECTOR;
                mv_rd.validity = XEFG_SWAPCHAIN_RV_ONLY_NOW;
                mv_rd.resourceBase = { 0, 0 };
                mv_rd.resourceSize = { mw, mh };
                mv_rd.pResource = texMv[fi];
                mv_rd.incomingState = D3D12_RESOURCE_STATE_COPY_SOURCE;
                xefg_swapchain_result_t r1 = xefgTagRes(xefgCtx, cl, fid, &mv_rd);

                xefg_swapchain_d3d12_resource_data_t dp_rd{};
                dp_rd.type = XEFG_SWAPCHAIN_RES_DEPTH;
                dp_rd.validity = XEFG_SWAPCHAIN_RV_ONLY_NOW;
                dp_rd.resourceBase = { 0, 0 };
                dp_rd.resourceSize = { mw, mh };
                dp_rd.pResource = texDep[fi];
                dp_rd.incomingState = D3D12_RESOURCE_STATE_COPY_SOURCE;
                xefg_swapchain_result_t r2 = xefgTagRes(xefgCtx, cl, fid, &dp_rd);

                xefg_swapchain_frame_constant_data_t fc{};
                std::memcpy(fc.viewMatrix, ident, sizeof(ident));
                std::memcpy(fc.projectionMatrix, ident, sizeof(ident));
                fc.motionVectorScaleX = mv_scale;
                fc.motionVectorScaleY = mv_scale;
                fc.resetHistory = 0;
                fc.frameRenderTime = 16.6f;
                xefg_swapchain_result_t r3 = xefgTagConst(xefgCtx, fid, &fc);
                if (r1 != 0 || r2 != 0 || r3 != 0)
                    printf("[WARN] tag r1=%d r2=%d r3=%d\n", (int)r1, (int)r2, (int)r3);
            }

            cl->Close();
            ID3D12CommandList *cl_arr[1] = { cl };
            q->ExecuteCommandLists(1, cl_arr);

            xellMarker(xellCtx, fid, XELL_RENDERSUBMIT_END);
            xellMarker(xellCtx, fid, XELL_PRESENT_START);
            if (fg_on) xefgSetPresId(xefgCtx, fid);
            HRESULT phr = sc3->Present(0, DXGI_PRESENT_ALLOW_TEARING);
            xellMarker(xellCtx, fid, XELL_PRESENT_END);
            if (FAILED(phr)) printf("[ERR] Present hr=0x%08X\n", (unsigned)phr);

            st_out = {};
            xefgGetStatus(xefgCtx, &st_out);
            is_2x = (st_out.framesPresented == 2 && st_out.frameGenResult == 0);
            wait_gpu();
            double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            return dt_ms;
        };

        for (int i = 0; i < 6; ++i) { bool b; xefg_swapchain_present_status_t s; step_frame(i, b, s); }
        double sum_ms = 0.0;
        double min_ms = 1e9, max_ms = 0.0;
        for (int i = 0; i < iters; ++i)
        {
            bool b = false; xefg_swapchain_present_status_t s{};
            double dt = step_frame(i + 6, b, s);
            sum_ms += dt; min_ms = std::min(min_ms, dt); max_ms = std::max(max_ms, dt);
            if (b) ++ok2x;
            if (s.frameGenResult != 0) ++bad_rc;
            last_rc = (int)s.frameGenResult;
            last_pres = s.framesPresented;
            last_en = s.isFrameGenEnabled;
        }
        double avg = sum_ms / iters;
        double out_fps = fg_on ? (2000.0 / avg) : (1000.0 / avg);
        printf("[%s] %ux%u FG=%d mvScale=%.1f | avg=%.2f ms/real (min=%.2f max=%.2f) | outCap=%.1f FPS | ok2x=%d/%d badRc=%d | last: pres=%u rc=%d en=%u\n",
               label, w, h, fg_on ? 1 : 0, mv_scale, avg, min_ms, max_ms, out_fps, ok2x, iters, bad_rc, last_pres, last_rc, last_en);
    };

    run_bench("A_PASS_1080p", 1920, 1080, false, 30, 1.0f);
    run_bench("B_XEFG_1080p", 1920, 1080, true,  30, 1.0f);

    // Test ResizeBuffers 1080p -> 1440p HDR10
    wait_gpu();
    for (int i = 0; i < 3; ++i) { if (bb[i]) { bb[i]->Release(); bb[i] = nullptr; } }
    SetWindowPos(hwnd, nullptr, 0, 0, 2560, 1440, SWP_NOZORDER | SWP_NOACTIVATE);
    HRESULT rhr = sc3->ResizeBuffers(3, 2560, 1440, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING);
    printf("ResizeBuffers(1920x1080 -> 2560x1440 HDR10) -> hr=0x%08X\n", (unsigned)rhr);
    if (SUCCEEDED(rhr))
    {
        get_bbs();
        run_bench("C_PASS_1440p", 2560, 1440, false, 30, 1.0f);
        run_bench("D_XEFG_1440p", 2560, 1440, true,  30, 1.0f);
    }

    // Clean shutdown in exact Intel SDK order
    wait_gpu();
    for (int i = 0; i < 3; ++i) { if (bb[i]) bb[i]->Release(); }
    for (size_t i = 0; i < NF; ++i) { texCol[i]->Release(); texDep[i]->Release(); texMv[i]->Release(); }
    sc3->Release();
    xefg_swapchain_result_t dr = xefgDestroy(xefgCtx);
    xell_result_t lr2 = xellDestroy(xellCtx);
    printf("Teardown: xefgDestroy=%d xellDestroy=%d\n", (int)dr, (int)lr2);

    CloseHandle(ev);
    fence->Release(); cl->Release(); ca->Release(); q->Release(); dev->Release();
    chosen->Release(); fac->Release();
    DestroyWindow(hwnd);
    return 0;
}
