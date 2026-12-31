// MGPU Bridge — Zero-Stall Async Quadruplet/Sequence Dataset Recorder (v1.0, MGPU Neural Studio Companion).
#include "dataset_rec.hpp"
#include "diag.hpp"

#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mgpu::dataset_rec
{
namespace
{
#pragma pack(push, 1)
struct MgpuqFileHeader
{
    uint32_t magic;           // 0x5150474D ("MGPQ")
    uint32_t version;         // 1
    uint32_t numFrames;       // consecutive real frames (typically 6)
    uint32_t width;           // half-res width  (960 @ 1080p)
    uint32_t height;          // half-res height (540 @ 1080p)
    uint32_t fullWidth;       // source width  (1920)
    uint32_t fullHeight;      // source height (1080)
    uint32_t colorDxgiFmt;    // original swapchain DXGI_FORMAT
    uint32_t flags;           // bit0=hasDepth, bit1=has3dEngineMv, bit2=depthInverted, bit3=isHdr10Pq, bit4=isScRgb
    uint32_t reserved0;
    char     gameExe[64];
    char     tag[64];
    char     mvCalName[32];
};
struct MgpuqFrameMeta
{
    uint64_t frameId;
    uint64_t qpcTicks;
    float    dtMs;
    float    mvScaleX;
    float    mvScaleY;
    float    mvElapsed;
    uint32_t frameFlags;      // bit0=validDepth, bit1=used3dMv, bit2=resetFrame
    uint32_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(MgpuqFileHeader) == 200, "MgpuqFileHeader size");
static_assert(sizeof(MgpuqFrameMeta) == 40, "MgpuqFrameMeta size");

typedef HRESULT (WINAPI *PfnD3DCompile)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *,
                                        LPCSTR, LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);

struct Cb8 { uint32_t w, h; float p0, p1, p2, p3, p4, p5; };

// Tiny compute pack shader: 1920x1080 real + depth + MV -> 960x540 RGBA16F (rgb, sqrt_nearness) + RG16F (disp-px MV)
const char kRecPackCS[] =
    "cbuffer CB : register(b0) { uint gW; uint gH; float gP0; float gP1; float gP2; float gP3; float gP4; float gP5; };\n"
    "Texture2D<float4> gReal  : register(t0);\n"
    "Texture2D<float>  gDepth : register(t1);\n"
    "Texture2D<float2> gMvIn  : register(t2);\n"
    "RWTexture2D<float4> gColZ : register(u0);\n"
    "RWTexture2D<float2> gMvOut: register(u1);\n"
    "SamplerState sLin : register(s0);\n"
    "float3 safe3(float3 v) { return (any(isnan(v)) || any(isinf(v))) ? float3(0.0, 0.0, 0.0) : max(v, 0.0); }\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID)\n"
    "{\n"
    "    if (id.x >= gW || id.y >= gH) return;\n"
    "    float2 uv = (float2(id.xy) + 0.5) * float2(1.0 / (float)gW, 1.0 / (float)gH);\n"
    "    float3 col = safe3(gReal.SampleLevel(sLin, uv, 0).rgb);\n"
    "    float zn = 0.0;\n"
    "    if (gP0 > 0.5)\n"
    "    {\n"
    "        uint dw = 0u, dh = 0u;\n"
    "        gDepth.GetDimensions(dw, dh);\n"
    "        if (dw > 0u && dh > 0u)\n"
    "        {\n"
    "            int2 dp = clamp(int2(uv * float2((float)dw, (float)dh)), int2(0, 0), int2((int)dw - 1, (int)dh - 1));\n"
    "            float d = saturate(gDepth.Load(int3(dp, 0)));\n"
    "            zn = sqrt((gP0 > 1.5) ? d : (1.0 - d));\n"
    "        }\n"
    "    }\n"
    "    float2 mv = float2(0.0, 0.0);\n"
    "    if (gP3 > 0.5)\n"
    "    {\n"
    "        float2 r = gMvIn.SampleLevel(sLin, uv, 0);\n"
    "        if (!any(isnan(r)) && !any(isinf(r)))\n"
    "            mv = clamp(r * float2(gP1, gP2), float2(-250.0, -250.0), float2(250.0, 250.0));\n"
    "    }\n"
    "    gColZ[id.xy]  = float4(col, zn);\n"
    "    gMvOut[id.xy] = mv;\n"
    "}\n";

struct CapturedFrame
{
    MgpuqFrameMeta meta{};
    std::vector<uint8_t> colz; // w * h * 8 bytes (RGBA16F tightly packed)
    std::vector<uint8_t> mv;   // w * h * 4 bytes (RG16F tightly packed)
};

struct CompletedBurst
{
    MgpuqFileHeader hdr{};
    std::vector<CapturedFrame> frames;
};

// State (GPU resources are touched ONLY on bridge thread; writer thread touches ONLY CompletedBurst + beacon!)
ID3D12Device *g_dev = nullptr;
uint32_t g_full_w = 0, g_full_h = 0;
uint32_t g_rw = 0, g_rh = 0;
DXGI_FORMAT g_swap_fmt = DXGI_FORMAT_UNKNOWN;
bool g_hdr10_pq = false;
uint32_t g_colz_pitch = 0, g_mv_pitch = 0;
uint64_t g_colz_rb_bytes = 0, g_mv_rb_bytes = 0;

bool g_gpu_tried = false;
bool g_gpu_ready = false;
ID3D12RootSignature *g_rs = nullptr;
ID3D12PipelineState *g_pso = nullptr;
ID3D12DescriptorHeap *g_heap = nullptr;
UINT g_inc = 0;
uint32_t g_slot = 0;
ID3D12Resource *g_tex_colz = nullptr;     // UAV <-> COPY_SOURCE (rests UAV)
ID3D12Resource *g_tex_mv   = nullptr;     // UAV <-> COPY_SOURCE (rests UAV)
ID3D12Resource *g_rb_colz[2] = {};        // mapped READBACK ping-pong
ID3D12Resource *g_rb_mv[2]   = {};
uint8_t *g_rb_colz_ptr[2]    = {};
uint8_t *g_rb_mv_ptr[2]      = {};

// Pending in-flight readback info (written in record_if_active, consumed in harvest_ready!)
bool g_inflight = false;
uint32_t g_inflight_rb = 0;
MgpuqFrameMeta g_inflight_meta{};
uint64_t g_prev_cap_qpc = 0;
double g_qpc_inv_ms = 0.0;

// Active burst accumulator (bridge thread only)
CompletedBurst g_cur_burst{};
uint32_t g_cur_target = 0;
bool g_burst_running = false;
uint64_t g_last_cmd_poll_ms = 0;
uint64_t g_auto_last_ms = 0;

// Shared atomic/locked control state (safe across UI/hotkey, bridge, and writer threads)
std::mutex g_ctrl_mx;
bool g_pending_manual = false;
uint32_t g_pending_frames = 6u;
std::string g_pending_tag = "manual_F10";
std::atomic<bool> g_auto_on{false};
std::atomic<uint32_t> g_auto_frames{6u};
std::atomic<uint32_t> g_auto_interval_ms{2500u};
std::string g_auto_tag = "auto_walk";

std::atomic<uint32_t> g_saved_count{0u};
std::atomic<bool> g_burst_pub{false};
std::atomic<uint64_t> g_last_saved_ms{0ull};
std::atomic<bool> g_meta_mv_locked{false};
std::atomic<bool> g_meta_dp4a_active{false};
std::mutex g_toast_mx;
char g_last_toast[180] = "";

// Paths & game identity
std::string g_game_exe;
std::string g_game_stem;
std::string g_game_dir;
std::string g_root_dir = "MGPU_Datasets";

// Dedicated background writer thread (handles all disk I/O + live beacon JSON!)
std::mutex g_wr_mx;
std::condition_variable g_wr_cv;
std::deque<CompletedBurst> g_wr_q;
std::thread *g_wr_thread = nullptr;
bool g_wr_stop = false;

void ensure_dir_a(const std::string &path)
{
    CreateDirectoryA(path.c_str(), nullptr);
}

std::string json_escape(const std::string &s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s)
    {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if ((unsigned char)c >= 0x20) out += c;
    }
    return out;
}

void detect_game_identity()
{
    char exe[MAX_PATH] = "";
    DWORD len = GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (len == 0 || len >= MAX_PATH)
    {
        g_game_exe = "UnknownGame.exe";
        g_game_stem = "UnknownGame";
        g_game_dir = "";
        return;
    }
    std::string full(exe, len);
    size_t sl = full.find_last_of("\\/");
    g_game_dir = (sl != std::string::npos) ? full.substr(0, sl) : "";
    g_game_exe = (sl != std::string::npos) ? full.substr(sl + 1) : full;
    size_t dot = g_game_exe.find_last_of('.');
    std::string stem = (dot != std::string::npos) ? g_game_exe.substr(0, dot) : g_game_exe;
    // Sanitize folder stem
    std::string clean;
    for (char c : stem)
    {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-')
            clean += c;
    }
    g_game_stem = clean.empty() ? "Game" : clean;

    // Resolve %USERPROFILE%\MGPU_Datasets dynamically so it works on any Windows username too!
    char up[MAX_PATH] = "";
    DWORD ulen = GetEnvironmentVariableA("USERPROFILE", up, MAX_PATH);
    if (ulen > 0 && ulen < MAX_PATH)
        g_root_dir = std::string(up, ulen) + "\\MGPU_Datasets";
    ensure_dir_a(g_root_dir);
}

void write_live_beacon()
{
    ensure_dir_a(g_root_dir);
    const std::string tmp = g_root_dir + "\\_live_game.json.tmp";
    const std::string dst = g_root_dir + "\\_live_game.json";
    FILE *f = nullptr;
    if (fopen_s(&f, tmp.c_str(), "wb") != 0 || f == nullptr) return;
    SYSTEMTIME st{};
    GetLocalTime(&st);
    char ts[40];
    snprintf(ts, sizeof ts, "%04u-%02u-%02uT%02u:%02u:%02u",
             st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    fprintf(f,
            "{\n"
            "  \"pid\": %lu,\n"
            "  \"exe\": \"%s\",\n"
            "  \"stem\": \"%s\",\n"
            "  \"game_dir\": \"%s\",\n"
            "  \"full_w\": %u,\n"
            "  \"full_h\": %u,\n"
            "  \"rec_w\": %u,\n"
            "  \"rec_h\": %u,\n"
            "  \"mv_locked\": %s,\n"
            "  \"dp4a_active\": %s,\n"
            "  \"auto_active\": %s,\n"
            "  \"burst_active\": %s,\n"
            "  \"saved_count\": %u,\n"
            "  \"updated_local\": \"%s\",\n"
            "  \"tick_ms\": %llu\n"
            "}\n",
            (unsigned long)GetCurrentProcessId(),
            json_escape(g_game_exe).c_str(),
            json_escape(g_game_stem).c_str(),
            json_escape(g_game_dir).c_str(),
            g_full_w, g_full_h, g_rw, g_rh,
            g_meta_mv_locked.load(std::memory_order_relaxed) ? "true" : "false",
            g_meta_dp4a_active.load(std::memory_order_relaxed) ? "true" : "false",
            g_auto_on.load(std::memory_order_relaxed) ? "true" : "false",
            g_burst_pub.load(std::memory_order_relaxed) ? "true" : "false",
            g_saved_count.load(std::memory_order_relaxed),
            ts,
            (unsigned long long)GetTickCount64());
    fclose(f);
    MoveFileExA(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING);
}

void write_burst_to_disk(const CompletedBurst &b)
{
    if (b.frames.empty()) return;
    ensure_dir_a(g_root_dir);
    const std::string game_out = g_root_dir + "\\" + g_game_stem;
    ensure_dir_a(game_out);

    SYSTEMTIME st{};
    GetLocalTime(&st);
    const uint32_t seq = g_saved_count.fetch_add(1u, std::memory_order_relaxed) + 1u;

    std::string safe_tag;
    for (size_t i = 0; i < sizeof(b.hdr.tag) && b.hdr.tag[i] != '\0'; ++i)
    {
        char c = b.hdr.tag[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-')
            safe_tag += c;
        else if (c == ' ')
            safe_tag += '_';
    }
    if (safe_tag.empty()) safe_tag = "burst";

    char fname[260];
    snprintf(fname, sizeof fname, "%s\\%04u%02u%02u_%02u%02u%02u_%03u_%s_n%u.mgpuq",
             game_out.c_str(), st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond,
             seq, safe_tag.c_str(), (unsigned)b.frames.size());

    const std::string tmp = std::string(fname) + ".part";
    FILE *f = nullptr;
    if (fopen_s(&f, tmp.c_str(), "wb") != 0 || f == nullptr)
    {
        mgpu::diag::warn("[MGPU][REC] Could not open output .mgpuq file for writing.");
        return;
    }

    MgpuqFileHeader hdr = b.hdr;
    hdr.numFrames = (uint32_t)b.frames.size();
    bool ok = (fwrite(&hdr, sizeof(hdr), 1, f) == 1);
    for (size_t k = 0; k < b.frames.size() && ok; ++k)
        ok = (fwrite(&b.frames[k].meta, sizeof(MgpuqFrameMeta), 1, f) == 1);
    for (size_t k = 0; k < b.frames.size() && ok; ++k)
    {
        if (!b.frames[k].colz.empty())
            ok = (fwrite(b.frames[k].colz.data(), 1, b.frames[k].colz.size(), f) == b.frames[k].colz.size());
        if (ok && !b.frames[k].mv.empty())
            ok = (fwrite(b.frames[k].mv.data(), 1, b.frames[k].mv.size(), f) == b.frames[k].mv.size());
    }
    fclose(f);

    if (ok)
    {
        MoveFileExA(tmp.c_str(), fname, MOVEFILE_REPLACE_EXISTING);
        g_last_saved_ms.store(GetTickCount64(), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(g_toast_mx);
            snprintf(g_last_toast, sizeof g_last_toast,
                     "STUDIO REC #%u SAVED (%u real frames @ %ux%u | %s | tag=%s)",
                     seq, (unsigned)b.frames.size(), hdr.width, hdr.height,
                     (hdr.flags & 2u) ? "3D-MV" : "OptFlow", safe_tag.c_str());
        }
        char lm[360];
        snprintf(lm, sizeof lm, "[MGPU][REC] Saved burst #%u -> %s (%u frames %ux%u, mv=%s)",
                 seq, fname, (unsigned)b.frames.size(), hdr.width, hdr.height, hdr.mvCalName);
        mgpu::diag::info(lm);
        write_live_beacon();
    }
    else
    {
        DeleteFileA(tmp.c_str());
        mgpu::diag::warn("[MGPU][REC] Write failed; deleted incomplete .part file.");
    }
}

void writer_loop()
{
    write_live_beacon();
    for (;;)
    {
        CompletedBurst job{};
        bool have = false;
        {
            std::unique_lock<std::mutex> lk(g_wr_mx);
            if (g_wr_q.empty() && !g_wr_stop)
                g_wr_cv.wait_for(lk, std::chrono::milliseconds(2000));
            if (!g_wr_q.empty())
            {
                job = std::move(g_wr_q.front());
                g_wr_q.pop_front();
                have = true;
            }
            else if (g_wr_stop)
            {
                break;
            }
        }
        if (have)
            write_burst_to_disk(job);
        else
            write_live_beacon();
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

bool ensure_gpu_resources()
{
    if (g_gpu_ready) return true;
    if (g_gpu_tried || g_dev == nullptr || g_rw == 0u || g_rh == 0u) return false;
    g_gpu_tried = true;

    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    PfnD3DCompile compile = (dc != nullptr) ? (PfnD3DCompile)GetProcAddress(dc, "D3DCompile") : nullptr;
    if (compile == nullptr) return false;

    D3D12_DESCRIPTOR_RANGE rng[2] = {};
    rng[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    rng[0].NumDescriptors = 3;
    rng[0].BaseShaderRegister = 0;
    rng[0].OffsetInDescriptorsFromTableStart = 0;
    rng[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    rng[1].NumDescriptors = 2;
    rng[1].BaseShaderRegister = 0;
    rng[1].OffsetInDescriptorsFromTableStart = 3;

    D3D12_ROOT_PARAMETER rp[2] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[0].Constants.ShaderRegister = 0;
    rp[0].Constants.Num32BitValues = 8;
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
    if (FAILED(hr) || sig == nullptr) return false;
    hr = g_dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_rs));
    sig->Release();
    if (FAILED(hr) || g_rs == nullptr) return false;

    ID3DBlob *cs = nullptr, *ce = nullptr;
    hr = compile(kRecPackCS, strlen(kRecPackCS), "mgpu_rec_pack", nullptr, nullptr, "main", "cs_5_0", 0, 0, &cs, &ce);
    if (ce != nullptr) ce->Release();
    if (FAILED(hr) || cs == nullptr) return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = g_rs;
    pd.CS.pShaderBytecode = cs->GetBufferPointer();
    pd.CS.BytecodeLength  = cs->GetBufferSize();
    hr = g_dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g_pso));
    cs->Release();
    if (FAILED(hr) || g_pso == nullptr) return false;

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 4u * 5u; // 4 slots x 5 descriptors
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(g_dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_heap)))) return false;
    g_inc = g_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    D3D12_HEAP_PROPERTIES hp_def{}; hp_def.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = g_rw; td.Height = g_rh;
    td.DepthOrArraySize = 1; td.MipLevels = 1;
    td.SampleDesc.Count = 1;
    td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    if (FAILED(g_dev->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &td,
                                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_tex_colz))))
        return false;
    td.Format = DXGI_FORMAT_R16G16_FLOAT;
    if (FAILED(g_dev->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &td,
                                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g_tex_mv))))
        return false;

    g_colz_pitch = (g_rw * 8u + 255u) & ~255u;
    g_mv_pitch   = (g_rw * 4u + 255u) & ~255u;
    g_colz_rb_bytes = (uint64_t)g_colz_pitch * g_rh;
    g_mv_rb_bytes   = (uint64_t)g_mv_pitch * g_rh;

    D3D12_HEAP_PROPERTIES hp_rb{}; hp_rb.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rbd{};
    rbd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rbd.Height = 1; rbd.DepthOrArraySize = 1; rbd.MipLevels = 1;
    rbd.Format = DXGI_FORMAT_UNKNOWN; rbd.SampleDesc.Count = 1;
    rbd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    for (int i = 0; i < 2; ++i)
    {
        rbd.Width = g_colz_rb_bytes;
        if (FAILED(g_dev->CreateCommittedResource(&hp_rb, D3D12_HEAP_FLAG_NONE, &rbd,
                                                  D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_rb_colz[i]))))
            return false;
        void *p0 = nullptr;
        if (FAILED(g_rb_colz[i]->Map(0, nullptr, &p0)) || p0 == nullptr) return false;
        g_rb_colz_ptr[i] = reinterpret_cast<uint8_t *>(p0);

        rbd.Width = g_mv_rb_bytes;
        if (FAILED(g_dev->CreateCommittedResource(&hp_rb, D3D12_HEAP_FLAG_NONE, &rbd,
                                                  D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_rb_mv[i]))))
            return false;
        void *p1 = nullptr;
        if (FAILED(g_rb_mv[i]->Map(0, nullptr, &p1)) || p1 == nullptr) return false;
        g_rb_mv_ptr[i] = reinterpret_cast<uint8_t *>(p1);
    }

    g_gpu_ready = true;
    char lm[260];
    snprintf(lm, sizeof lm, "[MGPU][REC] Async Quadruplet Recorder GPU resources ready (%ux%u RGBA16F+RG16F, 2x readback ring, 0-stall).", g_rw, g_rh);
    mgpu::diag::info(lm);
    return true;
}

void poll_cmd_file()
{
    const uint64_t now = GetTickCount64();
    if (now - g_last_cmd_poll_ms < 200ull) return;
    g_last_cmd_poll_ms = now;

    const std::string cmd_path = g_root_dir + "\\_rec_cmd.txt";
    FILE *f = nullptr;
    if (fopen_s(&f, cmd_path.c_str(), "rb") != 0 || f == nullptr) return;
    char buf[256] = "";
    const size_t got = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    DeleteFileA(cmd_path.c_str());
    buf[got] = '\0';
    while (got > 0 && (buf[strlen(buf) - 1] == '\r' || buf[strlen(buf) - 1] == '\n'))
        buf[strlen(buf) - 1] = '\0';

    if (_strnicmp(buf, "CAPTURE|", 8) == 0)
    {
        const char *p1 = buf + 8;
        const char *bar = strchr(p1, '|');
        uint32_t nf = (uint32_t)atoi(p1);
        if (nf < 4u) nf = 4u;
        if (nf > 12u) nf = 12u;
        std::string tag = (bar != nullptr && bar[1] != '\0') ? std::string(bar + 1) : "studio";
        std::lock_guard<std::mutex> lk(g_ctrl_mx);
        g_pending_manual = true;
        g_pending_frames = nf;
        g_pending_tag = tag;
    }
    else if (_strnicmp(buf, "AUTO|", 5) == 0)
    {
        // AUTO|6|2500|auto_walk
        const char *p1 = buf + 5;
        const char *b1 = strchr(p1, '|');
        uint32_t nf = (uint32_t)atoi(p1);
        uint32_t iv = 2500u;
        std::string tag = "auto_walk";
        if (b1 != nullptr)
        {
            iv = (uint32_t)atoi(b1 + 1);
            const char *b2 = strchr(b1 + 1, '|');
            if (b2 != nullptr && b2[1] != '\0') tag = std::string(b2 + 1);
        }
        if (nf < 4u) nf = 4u;
        if (nf > 12u) nf = 12u;
        if (iv < 800u) iv = 800u;
        if (iv > 30000u) iv = 30000u;
        {
            std::lock_guard<std::mutex> lk(g_ctrl_mx);
            g_auto_tag = tag;
        }
        g_auto_frames.store(nf, std::memory_order_relaxed);
        g_auto_interval_ms.store(iv, std::memory_order_relaxed);
        g_auto_on.store(true, std::memory_order_relaxed);
        g_auto_last_ms = 0;
        mgpu::diag::info("[MGPU][REC] Auto-Burst capture STARTED via MGPU Neural Studio.");
    }
    else if (_strnicmp(buf, "STOP", 4) == 0)
    {
        g_auto_on.store(false, std::memory_order_relaxed);
        mgpu::diag::info("[MGPU][REC] Auto-Burst capture STOPPED.");
    }
}
} // namespace

void init(ID3D12Device *gpu1_dev, uint32_t full_w, uint32_t full_h, DXGI_FORMAT swap_fmt, bool hdr10_pq)
{
    shutdown();
    if (gpu1_dev == nullptr || full_w == 0u || full_h == 0u) return;

    g_dev = gpu1_dev;
    g_full_w = full_w;
    g_full_h = full_h;
    g_swap_fmt = swap_fmt;
    g_hdr10_pq = hdr10_pq;
    // Half-res capped at 960 wide (exact 960x540 at 1080p — matches Cyberpunk 3D MV & StatFusion-DP4a v2.0!)
    g_rw = (full_w + 1u) / 2u;
    g_rh = (full_h + 1u) / 2u;
    if (g_rw > 960u)
    {
        g_rh = (uint32_t)(((uint64_t)full_h * 960ull + full_w / 2u) / full_w);
        g_rw = 960u;
    }
    if (g_rw < 160u) g_rw = 160u;
    if (g_rh < 90u)  g_rh = 90u;

    LARGE_INTEGER fq{};
    QueryPerformanceFrequency(&fq);
    g_qpc_inv_ms = (fq.QuadPart > 0) ? (1000.0 / (double)fq.QuadPart) : 0.0;

    detect_game_identity();

    g_wr_stop = false;
    g_wr_thread = new std::thread(writer_loop);
}

void trigger_manual_burst(const char *tag, uint32_t num_frames)
{
    if (num_frames < 4u) num_frames = 4u;
    if (num_frames > 12u) num_frames = 12u;
    std::lock_guard<std::mutex> lk(g_ctrl_mx);
    g_pending_manual = true;
    g_pending_frames = num_frames;
    g_pending_tag = (tag != nullptr && tag[0] != '\0') ? std::string(tag) : "manual_N5";
}

bool toggle_auto_burst(uint32_t interval_ms, uint32_t num_frames, const char *tag)
{
    if (num_frames < 4u) num_frames = 4u;
    if (num_frames > 12u) num_frames = 12u;
    if (interval_ms < 1000u) interval_ms = 1000u;
    if (interval_ms > 30000u) interval_ms = 30000u;

    const bool now_on = !g_auto_on.load(std::memory_order_relaxed);
    if (now_on)
    {
        {
            std::lock_guard<std::mutex> lk(g_ctrl_mx);
            g_auto_tag = (tag != nullptr && tag[0] != '\0') ? std::string(tag) : "auto_N2";
        }
        g_auto_frames.store(num_frames, std::memory_order_relaxed);
        g_auto_interval_ms.store(interval_ms, std::memory_order_relaxed);
        g_auto_last_ms = 0;
        g_auto_on.store(true, std::memory_order_relaxed);
    }
    else
    {
        g_auto_on.store(false, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(g_toast_mx);
        if (now_on)
            snprintf(g_last_toast, sizeof g_last_toast, "AUTO-CAPTURE ON (%uf / %.1fs) — Num 2 = Stop", num_frames, (double)interval_ms / 1000.0);
        else
            snprintf(g_last_toast, sizeof g_last_toast, "AUTO-CAPTURE OFF (shranjeno %u sekvenc)", g_saved_count.load(std::memory_order_relaxed));
    }
    g_last_saved_ms.store(GetTickCount64(), std::memory_order_relaxed);
    mgpu::diag::info(now_on ? "[MGPU][REC] Auto-Burst capture STARTED via hotkey (Num 2)."
                            : "[MGPU][REC] Auto-Burst capture STOPPED via hotkey (Num 2).");
    return now_on;
}

bool record_if_active(ID3D12GraphicsCommandList *cl,
                      ID3D12Resource *real_npsr, DXGI_FORMAT real_fmt,
                      ID3D12Resource *depth_npsr, DXGI_FORMAT depth_fmt, float depth_mode,
                      ID3D12Resource *mv_npsr, DXGI_FORMAT mv_fmt, float mv_sx, float mv_sy,
                      bool used_3d_mv, const char *mv_cal_name,
                      uint64_t frame_id, float mv_el, bool reset_frame)
{
    if (cl == nullptr || real_npsr == nullptr || g_dev == nullptr) return false;

    poll_cmd_file();

    // Check if we should start a new burst
    if (!g_burst_running)
    {
        bool start = false;
        uint32_t want_n = 6u;
        std::string want_tag;
        {
            std::lock_guard<std::mutex> lk(g_ctrl_mx);
            if (g_pending_manual)
            {
                g_pending_manual = false;
                start = true;
                want_n = g_pending_frames;
                want_tag = g_pending_tag;
            }
        }
        if (!start && g_auto_on.load(std::memory_order_relaxed))
        {
            const uint64_t now = GetTickCount64();
            if (g_auto_last_ms == 0 || (now - g_auto_last_ms) >= (uint64_t)g_auto_interval_ms.load(std::memory_order_relaxed))
            {
                g_auto_last_ms = now;
                start = true;
                want_n = g_auto_frames.load(std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(g_ctrl_mx);
                want_tag = g_auto_tag;
            }
        }
        if (!start) return false;
        if (!ensure_gpu_resources()) return false;

        g_cur_burst = CompletedBurst{};
        MgpuqFileHeader &h = g_cur_burst.hdr;
        h.magic = 0x5150474Du; // "MGPQ"
        h.version = 1u;
        h.numFrames = want_n;
        h.width = g_rw;
        h.height = g_rh;
        h.fullWidth = g_full_w;
        h.fullHeight = g_full_h;
        h.colorDxgiFmt = (uint32_t)g_swap_fmt;
        const bool has_d = (depth_npsr != nullptr && depth_mode > 0.5f);
        const bool is_scrgb = (g_swap_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT);
        h.flags = (has_d ? 1u : 0u) |
                  (used_3d_mv ? 2u : 0u) |
                  ((depth_mode > 1.5f) ? 4u : 0u) |
                  (g_hdr10_pq ? 8u : 0u) |
                  (is_scrgb ? 16u : 0u);
        snprintf(h.gameExe, sizeof h.gameExe, "%s", g_game_exe.c_str());
        snprintf(h.tag, sizeof h.tag, "%s", want_tag.c_str());
        snprintf(h.mvCalName, sizeof h.mvCalName, "%s", (mv_cal_name != nullptr) ? mv_cal_name : "UNKNOWN");

        g_cur_target = want_n;
        g_cur_burst.frames.reserve(want_n);
        g_prev_cap_qpc = 0;
        g_burst_running = true;
        g_burst_pub.store(true, std::memory_order_relaxed);
    }

    if (!g_gpu_ready || g_inflight) return false;

    const uint32_t rb_idx = g_slot & 1u;
    const uint32_t dslot = g_slot & 3u;
    ++g_slot;

    D3D12_CPU_DESCRIPTOR_HANDLE hc = g_heap->GetCPUDescriptorHandleForHeapStart();
    hc.ptr += (SIZE_T)(dslot * 5u) * g_inc;
    D3D12_GPU_DESCRIPTOR_HANDLE hg = g_heap->GetGPUDescriptorHandleForHeapStart();
    hg.ptr += (UINT64)(dslot * 5u) * g_inc;

    auto mk_srv = [&](D3D12_CPU_DESCRIPTOR_HANDLE h, ID3D12Resource *r, DXGI_FORMAT fmt)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = (fmt != DXGI_FORMAT_UNKNOWN) ? fmt : DXGI_FORMAT_R16G16_FLOAT;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Texture2D.MipLevels = 1;
        g_dev->CreateShaderResourceView(r, &sd, h);
    };
    auto mk_uav = [&](D3D12_CPU_DESCRIPTOR_HANDLE h, ID3D12Resource *r, DXGI_FORMAT fmt)
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = fmt;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        g_dev->CreateUnorderedAccessView(r, nullptr, &ud, h);
    };

    const bool has_d = (depth_npsr != nullptr && depth_mode > 0.5f);
    const bool has_m = (mv_npsr != nullptr);
    mk_srv(hc, real_npsr, real_fmt); hc.ptr += g_inc;
    mk_srv(hc, has_d ? depth_npsr : nullptr, has_d ? depth_fmt : DXGI_FORMAT_R32_FLOAT); hc.ptr += g_inc;
    mk_srv(hc, has_m ? mv_npsr : nullptr, has_m ? mv_fmt : DXGI_FORMAT_R16G16_FLOAT); hc.ptr += g_inc;
    mk_uav(hc, g_tex_colz, DXGI_FORMAT_R16G16B16A16_FLOAT); hc.ptr += g_inc;
    mk_uav(hc, g_tex_mv,   DXGI_FORMAT_R16G16_FLOAT);

    ID3D12DescriptorHeap *heaps[1] = { g_heap };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_rs);
    cl->SetPipelineState(g_pso);
    Cb8 cb = { g_rw, g_rh, has_d ? depth_mode : 0.0f, mv_sx, mv_sy, has_m ? 1.0f : 0.0f, 0.0f, 0.0f };
    cl->SetComputeRoot32BitConstants(0, 8, &cb, 0);
    cl->SetComputeRootDescriptorTable(1, hg);
    cl->Dispatch((g_rw + 7u) / 8u, (g_rh + 7u) / 8u, 1u);

    D3D12_RESOURCE_BARRIER ub[2] = {};
    ub[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub[0].UAV.pResource = g_tex_colz;
    ub[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub[1].UAV.pResource = g_tex_mv;
    cl->ResourceBarrier(2, ub);

    barrier_tr(cl, g_tex_colz, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier_tr(cl, g_tex_mv,   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);

    {
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = g_tex_colz; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src.SubresourceIndex = 0;
        dst.pResource = g_rb_colz[rb_idx]; dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Offset = 0;
        dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        dst.PlacedFootprint.Footprint.Width = g_rw; dst.PlacedFootprint.Footprint.Height = g_rh;
        dst.PlacedFootprint.Footprint.Depth = 1; dst.PlacedFootprint.Footprint.RowPitch = g_colz_pitch;
        cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    {
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = g_tex_mv; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src.SubresourceIndex = 0;
        dst.pResource = g_rb_mv[rb_idx]; dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Offset = 0;
        dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R16G16_FLOAT;
        dst.PlacedFootprint.Footprint.Width = g_rw; dst.PlacedFootprint.Footprint.Height = g_rh;
        dst.PlacedFootprint.Footprint.Depth = 1; dst.PlacedFootprint.Footprint.RowPitch = g_mv_pitch;
        cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }

    barrier_tr(cl, g_tex_colz, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    barrier_tr(cl, g_tex_mv,   D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    LARGE_INTEGER now_qpc{};
    QueryPerformanceCounter(&now_qpc);
    const float dt_ms = (g_prev_cap_qpc != 0ull && g_qpc_inv_ms > 0.0)
        ? (float)((double)(now_qpc.QuadPart - (LONGLONG)g_prev_cap_qpc) * g_qpc_inv_ms)
        : 0.0f;
    g_prev_cap_qpc = (uint64_t)now_qpc.QuadPart;

    g_inflight_meta = MgpuqFrameMeta{};
    g_inflight_meta.frameId = frame_id;
    g_inflight_meta.qpcTicks = (uint64_t)now_qpc.QuadPart;
    g_inflight_meta.dtMs = dt_ms;
    g_inflight_meta.mvScaleX = mv_sx;
    g_inflight_meta.mvScaleY = mv_sy;
    g_inflight_meta.mvElapsed = mv_el;
    g_inflight_meta.frameFlags = (has_d ? 1u : 0u) | (used_3d_mv ? 2u : 0u) | (reset_frame ? 4u : 0u);
    g_inflight_rb = rb_idx;
    g_inflight = true;
    return true;
}

void harvest_ready()
{
    if (!g_inflight) return;
    g_inflight = false;
    if (!g_burst_running || !g_gpu_ready) return;

    const uint32_t rb = g_inflight_rb & 1u;
    const uint32_t colz_row = g_rw * 8u;
    const uint32_t mv_row   = g_rw * 4u;

    CapturedFrame fr{};
    fr.meta = g_inflight_meta;
    fr.colz.resize((size_t)colz_row * g_rh);
    fr.mv.resize((size_t)mv_row * g_rh);

    if (g_colz_pitch == colz_row)
    {
        std::memcpy(fr.colz.data(), g_rb_colz_ptr[rb], fr.colz.size());
    }
    else
    {
        for (uint32_t y = 0; y < g_rh; ++y)
            std::memcpy(fr.colz.data() + (size_t)y * colz_row, g_rb_colz_ptr[rb] + (size_t)y * g_colz_pitch, colz_row);
    }

    if (g_mv_pitch == mv_row)
    {
        std::memcpy(fr.mv.data(), g_rb_mv_ptr[rb], fr.mv.size());
    }
    else
    {
        for (uint32_t y = 0; y < g_rh; ++y)
            std::memcpy(fr.mv.data() + (size_t)y * mv_row, g_rb_mv_ptr[rb] + (size_t)y * g_mv_pitch, mv_row);
    }

    g_cur_burst.frames.push_back(std::move(fr));

    if (g_cur_burst.frames.size() >= g_cur_target)
    {
        g_burst_running = false;
        g_burst_pub.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(g_wr_mx);
            if (g_wr_q.size() < 8u) // backpressure cap (prevents unbounded RAM if disk is slow)
                g_wr_q.push_back(std::move(g_cur_burst));
            else
                mgpu::diag::warn("[MGPU][REC] Writer queue full (8 pending) — dropped 1 burst cleanly.");
        }
        g_wr_cv.notify_one();
    }
}

void update_live_meta(bool mv_locked, bool dp4a_active)
{
    g_meta_mv_locked.store(mv_locked, std::memory_order_relaxed);
    g_meta_dp4a_active.store(dp4a_active, std::memory_order_relaxed);
}

uint32_t saved_count() { return g_saved_count.load(std::memory_order_relaxed); }
bool burst_active() { return g_burst_pub.load(std::memory_order_relaxed); }
bool auto_active() { return g_auto_on.load(std::memory_order_relaxed); }
uint64_t last_saved_ms() { return g_last_saved_ms.load(std::memory_order_relaxed); }

void get_last_toast(char *buf, size_t n)
{
    if (buf == nullptr || n == 0) return;
    std::lock_guard<std::mutex> lk(g_toast_mx);
    snprintf(buf, n, "%s", g_last_toast);
}

void shutdown()
{
    g_auto_on.store(false, std::memory_order_relaxed);
    g_burst_running = false;
    g_burst_pub.store(false, std::memory_order_relaxed);
    g_inflight = false;

    if (g_wr_thread != nullptr)
    {
        {
            std::lock_guard<std::mutex> lk(g_wr_mx);
            g_wr_stop = true;
        }
        g_wr_cv.notify_one();
        if (g_wr_thread->joinable()) g_wr_thread->join();
        delete g_wr_thread;
        g_wr_thread = nullptr;
    }

    for (int i = 0; i < 2; ++i)
    {
        if (g_rb_mv[i] != nullptr)
        {
            if (g_rb_mv_ptr[i] != nullptr) { g_rb_mv[i]->Unmap(0, nullptr); g_rb_mv_ptr[i] = nullptr; }
            g_rb_mv[i]->Release(); g_rb_mv[i] = nullptr;
        }
        if (g_rb_colz[i] != nullptr)
        {
            if (g_rb_colz_ptr[i] != nullptr) { g_rb_colz[i]->Unmap(0, nullptr); g_rb_colz_ptr[i] = nullptr; }
            g_rb_colz[i]->Release(); g_rb_colz[i] = nullptr;
        }
    }
    if (g_tex_mv != nullptr)   { g_tex_mv->Release();   g_tex_mv = nullptr; }
    if (g_tex_colz != nullptr) { g_tex_colz->Release(); g_tex_colz = nullptr; }
    if (g_heap != nullptr)     { g_heap->Release();     g_heap = nullptr; }
    if (g_pso != nullptr)      { g_pso->Release();      g_pso = nullptr; }
    if (g_rs != nullptr)       { g_rs->Release();       g_rs = nullptr; }
    g_gpu_ready = false;
    g_gpu_tried = false;
    g_dev = nullptr;
}
} // namespace mgpu::dataset_rec
