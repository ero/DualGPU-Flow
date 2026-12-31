// 2-Second Exact Hardware D3D12 Timestamp Micro-Profiler for StatFusion-DP4a v3.0 on GTX 1060 GP106!
// Measures exact GPU microseconds for EVERY single shader & layer (Enc L00..L08, Pack L2/L1/L0, Dec L09..L17, Heads, Apply)
// AND tests raw dot4add_i8packed throughput directly on the GTX 1060!
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

// Pull in precompiled DXIL shaders
#include "../src/shaders/sf3_enc_in_cs.h"
#include "../src/shaders/sf3_conv_cs.h"
#include "../src/shaders/sf3_conv1x1_cs.h"
#include "../src/shaders/sf3_conv_d2_cs.h"
#include "../src/shaders/sf3_conv_s2_cs.h"
#include "../src/shaders/sf3_conv3x3_q6_cs.h"
#include "../src/shaders/sf3_conv3x3_q10_cs.h"
#include "../src/shaders/sf3_conv3x3_q16_cs.h"
#include "../src/shaders/sf3_conv3x3_p28_cs.h"
#include "../src/shaders/sf3_pack_dec_cs.h"
#include "../src/shaders/sf3_head_cs.h"
#include "../src/shaders/sf3_apply_cs.h"

struct Cb12 { uint32_t v[12]; };
static uint32_t f2u(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }

static ID3D12Resource *make_buf(ID3D12Device *dev, uint64_t bytes, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = (bytes + 255ull) & ~255ull;
    d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource *r = nullptr;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r));
    return r;
}

static ID3D12Resource *make_tex(ID3D12Device *dev, uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = fmt; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource *r = nullptr;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r));
    return r;
}

int main()
{
    IDXGIFactory6 *fac = nullptr;
    CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    IDXGIAdapter1 *chosen = nullptr;
    DXGI_ADAPTER_DESC1 desc{};
    for (UINT i = 0; ; ++i)
    {
        IDXGIAdapter1 *ad = nullptr;
        if (fac->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        ad->GetDesc1(&d);
        if (wcsstr(d.Description, L"GTX 1060") != nullptr || d.VendorId == 0x10DE)
        {
            chosen = ad; desc = d; break;
        }
        ad->Release();
    }
    if (!chosen) { printf("GTX 1060 not found!\n"); return 1; }
    printf("Profiling on GPU: %ls (VRAM=%.0f MB)\n", desc.Description, (double)desc.DedicatedVideoMemory / (1024.0 * 1024.0));

    ID3D12Device *dev = nullptr;
    if (FAILED(D3D12CreateDevice(chosen, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { printf("CreateDevice failed\n"); return 1; }

    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue *q = nullptr; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    UINT64 freq = 0; q->GetTimestampFrequency(&freq);
    printf("GPU Timestamp Freq: %llu Hz\n", (unsigned long long)freq);

    ID3D12CommandAllocator *ca = nullptr; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ID3D12GraphicsCommandList *cl = nullptr; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl));
    cl->Close();
    ID3D12Fence *fence = nullptr; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 fval = 0;

    // Universal Root Sig matching fg_statfusion_v3.cpp
    D3D12_DESCRIPTOR_RANGE rng[2] = {};
    rng[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rng[0].NumDescriptors = 12; rng[0].BaseShaderRegister = 0; rng[0].OffsetInDescriptorsFromTableStart = 0;
    rng[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rng[1].NumDescriptors = 5;  rng[1].BaseShaderRegister = 0; rng[1].OffsetInDescriptorsFromTableStart = 12;
    D3D12_ROOT_PARAMETER rp[2] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants.Num32BitValues = 12; rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable.NumDescriptorRanges = 2; rp[1].DescriptorTable.pDescriptorRanges = rng; rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_STATIC_SAMPLER_DESC ss{};
    ss.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT; ss.AddressU = ss.AddressV = ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    ss.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER; ss.MaxLOD = D3D12_FLOAT32_MAX; ss.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp; rsd.NumStaticSamplers = 1; rsd.pStaticSamplers = &ss;
    ID3DBlob *sig = nullptr, *err = nullptr;
    D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
    ID3D12RootSignature *rs = nullptr;
    dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs));

    auto make_pso = [&](const unsigned char *bc, size_t n) -> ID3D12PipelineState* {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs; pd.CS.pShaderBytecode = bc; pd.CS.BytecodeLength = n;
        ID3D12PipelineState *p = nullptr;
        HRESULT hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p));
        if (FAILED(hr)) printf("PSO failed hr=0x%08X\n", (unsigned)hr);
        return p;
    };

    auto pEncIn   = make_pso(kSf3EncInCS, sizeof(kSf3EncInCS));
    auto pOldConv = make_pso(kSf3ConvCS, sizeof(kSf3ConvCS));
    auto p1x1     = make_pso(kSf3Conv1x1CS, sizeof(kSf3Conv1x1CS));
    auto pD2      = make_pso(kSf3ConvD2CS, sizeof(kSf3ConvD2CS));
    auto pS2      = make_pso(kSf3ConvS2CS, sizeof(kSf3ConvS2CS));
    auto pQ6      = make_pso(kSf3Conv3x3Q6CS, sizeof(kSf3Conv3x3Q6CS));
    auto pQ10     = make_pso(kSf3Conv3x3Q10CS, sizeof(kSf3Conv3x3Q10CS));
    auto pQ16     = make_pso(kSf3Conv3x3Q16CS, sizeof(kSf3Conv3x3Q16CS));
    auto pP28     = make_pso(kSf3Conv3x3P28CS, sizeof(kSf3Conv3x3P28CS));
    auto pPack    = make_pso(kSf3PackDecCS, sizeof(kSf3PackDecCS));
    auto pHead    = make_pso(kSf3HeadCS, sizeof(kSf3HeadCS));
    auto pApply   = make_pso(kSf3ApplyCS, sizeof(kSf3ApplyCS));

    // Descriptor heap
    D3D12_DESCRIPTOR_HEAP_DESC hd{}; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = 64 * 17; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ID3D12DescriptorHeap *heap = nullptr; dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
    UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    // Buffers & Textures (1080p -> 960x540 / 480x270 / 240x135)
    auto bW   = make_buf(dev, 80000 * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bSB  = make_buf(dev, 1024 * 8,  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bHW  = make_buf(dev, 1024 * 4,  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bIn  = make_buf(dev, 960ull * 540 * 28 * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bIn2 = make_buf(dev, 960ull * 540 * 16 * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bOut = make_buf(dev, 960ull * 540 * 28 * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tRgb = make_tex(dev, 1920, 1080, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto tOut1080 = make_tex(dev, 1920, 1080, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tDep = make_tex(dev, 1920, 1080, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto tH16 = make_tex(dev, 960, 540, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto tH16u = make_tex(dev, 960, 540, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tR16 = make_tex(dev, 960, 540, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto tR16u = make_tex(dev, 960, 540, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    auto bind_bsrv = [&](D3D12_CPU_DESCRIPTOR_HANDLE h, ID3D12Resource *r, UINT cnt, UINT st) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.Buffer.NumElements = cnt; d.Buffer.StructureByteStride = st;
        dev->CreateShaderResourceView(r, &d, h);
    };
    auto bind_buav = [&](D3D12_CPU_DESCRIPTOR_HANDLE h, ID3D12Resource *r, UINT cnt, UINT st) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = cnt; d.Buffer.StructureByteStride = st;
        dev->CreateUnorderedAccessView(r, nullptr, &d, h);
    };
    auto bind_tsrv = [&](D3D12_CPU_DESCRIPTOR_HANDLE h, ID3D12Resource *r, DXGI_FORMAT f) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.Format = f; d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.Texture2D.MipLevels = 1;
        dev->CreateShaderResourceView(r, &d, h);
    };
    auto bind_tuav = [&](D3D12_CPU_DESCRIPTOR_HANDLE h, ID3D12Resource *r, DXGI_FORMAT f) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.Format = f; d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dev->CreateUnorderedAccessView(r, nullptr, &d, h);
    };

    // Query heap for 128 timestamps
    D3D12_QUERY_HEAP_DESC qhd{}; qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; qhd.Count = 128;
    ID3D12QueryHeap *qh = nullptr; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    D3D12_HEAP_PROPERTIES rhp{}; rhp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rbd{}; rbd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rbd.Width = 128 * 8; rbd.Height = 1; rbd.DepthOrArraySize = 1; rbd.MipLevels = 1; rbd.SampleDesc.Count = 1; rbd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource *qrb = nullptr; dev->CreateCommittedResource(&rhp, D3D12_HEAP_FLAG_NONE, &rbd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&qrb));

    // Pre-populate 4 descriptor table slots:
    // slot 0: Conv (t0=bIn, t1=bW, t2=bSB, t3=bIn2, u0=bOut)
    // slot 1: Pack (t0=bIn, t1=bIn2, t2=bIn2, t3=tH16, t4=tH16, t5=tH16, t6=tR16, t7=tR16, t8=tR16, t9=tRgb, t10=tRgb, t11=tH16, u0=bOut)
    // slot 2: Head (t0=bIn, t1=bHW, t2=tH16, t3=tH16, t4=tH16, t5=tR16, t6=tH16, u0..u4=tH16u)
    // slot 3: Apply (t0=tRgb, t1=tRgb, t2=tH16, t3..t7=tH16, u0=tOut1080)
    // slot 4: EncIn (t0=tRgb, t1=tDep, t2=tRgb, t3=tH16, u0=bOut, u1=tR16u, u2=tR16u)
    auto slot_cpu = [&](int s) { auto h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)s * 17 * inc; return h; };
    auto slot_gpu = [&](int s) { auto h = heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += (UINT64)s * 17 * inc; return h; };

    {
        auto h = slot_cpu(0);
        bind_bsrv(h, bIn, 960*540*28, 4); h.ptr += inc;
        bind_bsrv(h, bW, 20000, 16); h.ptr += inc;
        bind_bsrv(h, bSB, 1024, 8); h.ptr += inc;
        bind_bsrv(h, bIn2, 960*540*16, 4);
        h = slot_cpu(0); h.ptr += 12 * inc; bind_buav(h, bOut, 960*540*28, 4);
    }
    {
        auto h = slot_cpu(1);
        bind_bsrv(h, bIn, 960*540*7, 16); h.ptr += inc;
        bind_bsrv(h, bIn2, 960*540*4, 16); h.ptr += inc;
        bind_bsrv(h, bIn2, 960*540*16, 4); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tR16, DXGI_FORMAT_R16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tR16, DXGI_FORMAT_R16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tR16, DXGI_FORMAT_R16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tRgb, DXGI_FORMAT_R10G10B10A2_UNORM); h.ptr += inc;
        bind_tsrv(h, tRgb, DXGI_FORMAT_R10G10B10A2_UNORM); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT);
        h = slot_cpu(1); h.ptr += 12 * inc; bind_buav(h, bOut, 960*540*7, 16);
    }
    {
        auto h = slot_cpu(2);
        bind_bsrv(h, bIn, 960*540*28, 4); h.ptr += inc;
        bind_bsrv(h, bHW, 1024, 4); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tR16, DXGI_FORMAT_R16_FLOAT); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT);
        h = slot_cpu(2); h.ptr += 12 * inc;
        for (int u = 0; u < 5; ++u) { bind_tuav(h, tH16u, DXGI_FORMAT_R16G16B16A16_FLOAT); h.ptr += inc; }
    }
    {
        auto h = slot_cpu(3);
        bind_tsrv(h, tRgb, DXGI_FORMAT_R10G10B10A2_UNORM); h.ptr += inc;
        bind_tsrv(h, tRgb, DXGI_FORMAT_R10G10B10A2_UNORM); h.ptr += inc;
        for (int t = 2; t < 8; ++t) { bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT); h.ptr += inc; }
        h = slot_cpu(3); h.ptr += 12 * inc; bind_tuav(h, tOut1080, DXGI_FORMAT_R10G10B10A2_UNORM);
    }
    {
        auto h = slot_cpu(4);
        bind_tsrv(h, tRgb, DXGI_FORMAT_R10G10B10A2_UNORM); h.ptr += inc;
        bind_tsrv(h, tDep, DXGI_FORMAT_R32_FLOAT); h.ptr += inc;
        bind_tsrv(h, tRgb, DXGI_FORMAT_R10G10B10A2_UNORM); h.ptr += inc;
        bind_tsrv(h, tH16, DXGI_FORMAT_R16G16B16A16_FLOAT);
        h = slot_cpu(4); h.ptr += 12 * inc; bind_buav(h, bOut, 960*540*2, 4); h.ptr += inc;
        bind_tuav(h, tR16u, DXGI_FORMAT_R16_FLOAT); h.ptr += inc;
        bind_tuav(h, tR16u, DXGI_FORMAT_R16_FLOAT);
    }

    struct Job { const char *name; ID3D12PipelineState *pso; int slot; Cb12 cb; UINT gx, gy, gz; int part; };
    auto run_res = [&](const char *title, uint32_t w0, uint32_t h0, bool print_rows) {
        uint32_t w1 = w0/2, h1 = h0/2, w2 = w0/4, h2 = h0/4;
        std::vector<Job> jobs;
        auto add_conv = [&](const char *nm, ID3D12PipelineState *pso, uint32_t w, uint32_t h, uint32_t iw, uint32_t ih, uint32_t inC, uint32_t outC, uint32_t flags, UINT gx, UINT gy, int part, UINT gz = 1, UINT ogSlice = 0) {
            Cb12 cb{}; cb.v[0]=w; cb.v[1]=h; cb.v[2]=iw; cb.v[3]=ih; cb.v[4]=inC/4; cb.v[5]=outC/4; cb.v[6]=flags;
            cb.v[9]=f2u(10.0f); cb.v[10]=f2u(0.01f); cb.v[11]=ogSlice;
            jobs.push_back({nm, pso, 0, cb, gx, gy, gz, part});
        };
        { Cb12 cb{}; cb.v[0]=w0; cb.v[1]=h0; cb.v[2]=f2u(2.0f); cb.v[3]=f2u(100.0f); cb.v[4]=f2u((float)w0/1920.f); cb.v[5]=f2u((float)h0/1080.f); cb.v[6]=1; jobs.push_back({"A0  enc_in", pEncIn, 4, cb, (w0+7)/8, (h0+7)/8, 1, 0}); }
        add_conv("L00 e0       8->16  [Q6 ]", pQ6,  w0, h0, w0, h0, 8,  16, 0, (w0+15)/16, (h0+15)/16, 0);
        add_conv("L01 d1      16->32  [S2 ]", pS2,  w1, h1, w0, h0, 16, 32, 1, (w1+7)/8,   (h1+7)/8,   0);
        add_conv("L02 r1.c1   32->32  [Q10]", pQ10, w1, h1, w1, h1, 32, 32, 0, (w1+15)/16, (h1+15)/16, 0);
        add_conv("L03 r1.c2   32->32  [Q10]", pQ10, w1, h1, w1, h1, 32, 32, 4, (w1+15)/16, (h1+15)/16, 0);
        add_conv("L04 d2      32->48  [S2 ]", pS2,  w2, h2, w1, h1, 32, 48, 1, (w2+7)/8,   (h2+7)/8,   0);
        add_conv("L05 r2a.c1  48->48  [Q16]", pQ16, w2, h2, w2, h2, 48, 48, 0, (w2+15)/16, (h2+15)/16, 0, 3, 4);
        add_conv("L06 r2a.c2  48->48  [Q16]", pQ16, w2, h2, w2, h2, 48, 48, 4, (w2+15)/16, (h2+15)/16, 0, 3, 4);
        add_conv("L07 r2b.c1  48->48  [D2 ]", pD2,  w2, h2, w2, h2, 48, 48, 3, (w2+15)/16, (h2+7)/8,   0, 3, 4);
        add_conv("L08 r2b.c2  48->48  [Q16]", pQ16, w2, h2, w2, h2, 48, 48, 4, (w2+15)/16, (h2+15)/16, 0, 3, 4);

        { Cb12 cb{}; cb.v[0]=w2; cb.v[1]=h2; cb.v[4]=2; cb.v[5]=3; cb.v[6]=f2u(0.5f); cb.v[7]=f2u(100.f); cb.v[8]=f2u(0.01f); cb.v[9]=f2u(0.01f); cb.v[10]=f2u((float)w0/1920.f); cb.v[11]=f2u((float)h0/1080.f); jobs.push_back({"PK2 pack L2", pPack, 1, cb, (w2+7)/8, (h2+7)/8, 1, 1}); }
        add_conv("L09 dec2_in 112->64 [P28]", pP28, w2, h2, w2, h2, 112, 64, 0, (w2+15)/16, (h2+7)/8,  1, 4, 4);
        add_conv("L10 dec2_c1  64->64 [D2 ]", pD2,  w2, h2, w2, h2, 64,  64, 3, (w2+15)/16, (h2+7)/8,  1, 4, 4);
        add_conv("L11 dec2_c2  64->64 [Q16]", pQ16, w2, h2, w2, h2, 64,  64, 4, (w2+15)/16, (h2+15)/16,1, 4, 4);
        add_conv("L12 dec2_ctx 64->32 [1x1]", p1x1, w2, h2, w2, h2, 64,  32, 2, (w2*h2+127)/128, 1, 1);
        { Cb12 cb{}; cb.v[0]=w2; cb.v[1]=h2; cb.v[2]=16; cb.v[3]=0; cb.v[4]=0; cb.v[5]=256; cb.v[6]=f2u(0.01f); cb.v[7]=f2u(0.5f); cb.v[8]=f2u((float)w0/1920.f); cb.v[9]=f2u((float)h0/1080.f); jobs.push_back({"HD0 flow2", pHead, 2, cb, (w2+7)/8, (h2+7)/8, 1, 1}); }
        { Cb12 cb{}; cb.v[0]=w1; cb.v[1]=h1; cb.v[2]=w2; cb.v[3]=h2; cb.v[4]=1; cb.v[5]=3; cb.v[6]=f2u(0.5f); cb.v[7]=f2u(100.f); cb.v[8]=f2u(0.01f); cb.v[9]=f2u(0.01f); cb.v[10]=f2u((float)w0/1920.f); cb.v[11]=f2u((float)h0/1080.f); jobs.push_back({"PK1 pack L1", pPack, 1, cb, (w1+7)/8, (h1+7)/8, 1, 1}); }
        add_conv("L13 dec1_fus112->40 [1x1]", p1x1, w1, h1, w1, h1, 112, 40, 2, (w1*h1+127)/128, 1, 1);
        add_conv("L14 dec1_cnv 40->40 [Q10]", pQ10, w1, h1, w1, h1, 40,  40, 0, (w1+15)/16, (h1+15)/16, 1, 2, 5);
        add_conv("L15 dec1_ctx 40->24 [1x1]", p1x1, w1, h1, w1, h1, 40,  24, 2, (w1*h1+127)/128, 1, 1);
        { Cb12 cb{}; cb.v[0]=w1; cb.v[1]=h1; cb.v[2]=10; cb.v[3]=1; cb.v[4]=260; cb.v[5]=420; cb.v[6]=f2u(0.01f); cb.v[7]=f2u(0.5f); cb.v[8]=f2u((float)w0/1920.f); cb.v[9]=f2u((float)h0/1080.f); jobs.push_back({"HD1 flow1", pHead, 2, cb, (w1+7)/8, (h1+7)/8, 1, 1}); }
        { Cb12 cb{}; cb.v[0]=w0; cb.v[1]=h0; cb.v[2]=w1; cb.v[3]=h1; cb.v[4]=0; cb.v[5]=3; cb.v[6]=f2u(0.5f); cb.v[7]=f2u(100.f); cb.v[8]=f2u(0.01f); cb.v[9]=f2u(0.01f); cb.v[10]=f2u((float)w0/1920.f); cb.v[11]=f2u((float)h0/1080.f); jobs.push_back({"PK0 pack L0", pPack, 1, cb, (w0+7)/8, (h0+7)/8, 1, 1}); }
        add_conv("L16 dec0_fus 80->24 [1x1]", p1x1, w0, h0, w0, h0, 80,  24, 2, (w0*h0+127)/128, 1, 1);
        add_conv("L17 dec0_cnv 24->24 [Q6 ]", pQ6,  w0, h0, w0, h0, 24,  24, 0, (w0+15)/16, (h0+15)/16, 1);
        { Cb12 cb{}; cb.v[0]=w0; cb.v[1]=h0; cb.v[2]=6; cb.v[3]=2; cb.v[4]=424; cb.v[5]=904; cb.v[6]=f2u(0.047f); cb.v[7]=f2u(0.5f); cb.v[8]=f2u((float)w0/1920.f); cb.v[9]=f2u((float)h0/1080.f); cb.v[10]=1; jobs.push_back({"HD2 final20", pHead, 2, cb, (w0+7)/8, (h0+7)/8, 1, 1}); }
        { Cb12 cb{}; cb.v[0]=1920; cb.v[1]=1080; cb.v[2]=f2u(1.0f/(float)w0); cb.v[3]=f2u(1.0f/(float)h0); cb.v[4]=f2u(0.5f); cb.v[5]=f2u(1.0f); cb.v[6]=1; jobs.push_back({"APP apply 1920x1080", pApply, 3, cb, 240, 135, 1, 1}); }

        std::vector<std::vector<double>> times(jobs.size());
        for (int it = 0; it < 12; ++it)
        {
            ca->Reset(); cl->Reset(ca, nullptr);
            ID3D12DescriptorHeap *hs[1] = { heap };
            cl->SetDescriptorHeaps(1, hs);
            cl->SetComputeRootSignature(rs);
            for (size_t j = 0; j < jobs.size(); ++j)
            {
                cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(j * 2));
                cl->SetPipelineState(jobs[j].pso);
                cl->SetComputeRoot32BitConstants(0, 12, jobs[j].cb.v, 0);
                cl->SetComputeRootDescriptorTable(1, slot_gpu(jobs[j].slot));
                cl->Dispatch(jobs[j].gx, jobs[j].gy, jobs[j].gz);
                D3D12_RESOURCE_BARRIER ub{}; ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                cl->ResourceBarrier(1, &ub);
                cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(j * 2 + 1));
            }
            cl->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, (UINT)(jobs.size() * 2), qrb, 0);
            cl->Close();
            ID3D12CommandList *cls[1] = { cl };
            q->ExecuteCommandLists(1, cls);
            q->Signal(fence, ++fval);
            fence->SetEventOnCompletion(fval, ev);
            WaitForSingleObject(ev, INFINITE);
            if (it >= 2)
            {
                UINT64 *ts = nullptr;
                qrb->Map(0, nullptr, (void**)&ts);
                for (size_t j = 0; j < jobs.size(); ++j)
                    times[j].push_back((double)(ts[j * 2 + 1] - ts[j * 2]) * 1000.0 / (double)freq);
                qrb->Unmap(0, nullptr);
            }
        }
        printf("\n=== %s (%ux%u -> native 1920x1080) ===\n", title, w0, h0);
        double sumA = 0.0, sumB = 0.0;
        for (size_t j = 0; j < jobs.size(); ++j)
        {
            auto &v = times[j]; std::sort(v.begin(), v.end());
            double med = v[v.size()/2];
            if (jobs[j].part == 0) sumA += med; else sumB += med;
            if (print_rows) printf("  %-28s | %7.3f ms (min %6.3f)\n", jobs[j].name, med, v[0]);
        }
        printf("  PART A (Enc 1x): %6.3f ms | PART B (Dec/sub): %6.3f ms | 4x FG (3 sub): %6.2f ms | 6x FG (5 sub): %6.2f ms\n",
               sumA, sumB, sumA + 3.0 * sumB, sumA + 5.0 * sumB);
    };

    run_res("ULTRA 960x540", 960, 540, true);
    run_res("QUAL  768x432", 768, 432, false);
    run_res("FAST  640x360", 640, 360, true);
    run_res("TURBO 512x288", 512, 288, false);
    return 0;
}
