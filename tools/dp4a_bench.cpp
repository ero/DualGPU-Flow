// Phase 0 Hardware Benchmark: GTX 1060 6GB (GP106) DX12 SM 6.4 dot4add_i8packed (DP4a) vs FP32 U-Net
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <fstream>
#include <algorithm>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

static std::vector<uint8_t> read_file(const char *path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t n = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> b(n);
    f.read((char *)b.data(), n);
    return b;
}

static ID3D12Resource *make_buf(ID3D12Device *dev, UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = heap;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; d.Flags = flags;
    ID3D12Resource *r = nullptr;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
    return r;
}

struct LayerSpec { const char *name; uint32_t outW, outH, inC, outC, stride; };

int main()
{
    IDXGIFactory4 *fac = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) { printf("CreateDXGIFactory1 failed\n"); return 1; }
    IDXGIAdapter1 *ad = nullptr;
    DXGI_ADAPTER_DESC1 desc{};
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i)
    {
        ad->GetDesc1(&desc);
        if (desc.VendorId == 0x10DE) break; // Pick NVIDIA GTX 1060
        ad->Release(); ad = nullptr;
    }
    if (!ad) { printf("NVIDIA adapter not found!\n"); return 1; }
    printf("Selected GPU: %ls (Vendor=0x%04X Dev=0x%04X VRAM=%llu MB)\n",
           desc.Description, desc.VendorId, desc.DeviceId, desc.DedicatedVideoMemory / (1024ull * 1024ull));

    ID3D12Device *dev = nullptr;
    if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { printf("D3D12CreateDevice failed\n"); return 1; }

    D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_6 };
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))))
        printf("Highest DX12 Shader Model: 0x%X (SM 6.4 = 0x64)\n", (unsigned)sm.HighestShaderModel);
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1))))
        printf("WaveOps=%d Int64=%d\n", opt1.WaveOps, opt1.Int64ShaderOps);

    auto bcDp4a = read_file("conv3x3_dp4a.cso");
    auto bcFp32 = read_file("conv3x3_fp32.cso");
    if (bcDp4a.empty() || bcFp32.empty()) { printf("Missing .cso files!\n"); return 1; }

    D3D12_ROOT_PARAMETER rp[5]{};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[0].Constants = { 0, 0, 8 };
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rp[1].Descriptor = { 0, 0 };
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rp[2].Descriptor = { 1, 0 };
    rp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rp[3].Descriptor = { 2, 0 };
    rp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rp[4].Descriptor = { 0, 0 };
    D3D12_ROOT_SIGNATURE_DESC rsd{ 5, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ID3DBlob *sig = nullptr, *err = nullptr;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err))) { printf("RS serialize failed\n"); return 1; }
    ID3D12RootSignature *rs = nullptr;
    if (FAILED(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)))) { printf("CreateRS failed\n"); return 1; }

    auto make_pso = [&](const std::vector<uint8_t> &bc, const char *tag) -> ID3D12PipelineState* {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = rs;
        pd.CS = { bc.data(), bc.size() };
        ID3D12PipelineState *pso = nullptr;
        HRESULT hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
        printf("CreateComputePipelineState(%s) hr=0x%08X\n", tag, (unsigned)hr);
        return pso;
    };
    ID3D12PipelineState *psoDp4a = make_pso(bcDp4a, "DP4a_SM64");
    ID3D12PipelineState *psoFp32 = make_pso(bcFp32, "FP32_SM64");
    if (!psoDp4a || !psoFp32) return 1;

    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue *q = nullptr; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    UINT64 freq = 0; q->GetTimestampFrequency(&freq);
    printf("GPU Direct Queue Timestamp Freq: %llu Hz\n", freq);

    ID3D12CommandAllocator *alloc = nullptr; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    ID3D12GraphicsCommandList *cl = nullptr; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&cl));
    cl->Close();

    ID3D12Fence *fence = nullptr; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 fv = 0;

    // Max buffer sizes: 960*540*64 floats = 132 MB (FP32) / 33 MB (INT8)
    const UINT64 maxActBytes = 960ull * 540ull * 64ull * 4ull;
    const UINT64 maxWBytes   = 64ull * 9ull * 64ull * 4ull;
    ID3D12Resource *bufA = make_buf(dev, maxActBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource *bufB = make_buf(dev, maxActBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource *bufW = make_buf(dev, maxWBytes,   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource *bufS = make_buf(dev, 64ull * 8ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);

    D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 64, 0 };
    ID3D12QueryHeap *qh = nullptr; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    ID3D12Resource *qrb = make_buf(dev, 64 * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    // Target MGPU-Refiner-DP4a 3-level Residual U-Net topologies!
    auto bench_net = [&](const char *title, const std::vector<LayerSpec> &layers) {
        printf("\n=== BENCHMARK: %s ===\n", title);
        double totDp4a = 0.0, totFp32 = 0.0;
        for (const auto &L : layers)
        {
            auto run_one = [&](ID3D12PipelineState *pso) -> double {
                const int iters = 20;
                alloc->Reset(); cl->Reset(alloc, pso);
                cl->SetComputeRootSignature(rs);
                struct { uint32_t w, h, ig, og; float invs, lk; uint32_t st, p0; } cb{
                    L.outW, L.outH, L.inC / 4u, L.outC / 4u, 32.0f, 0.1f, L.stride, 0u
                };
                cl->SetComputeRoot32BitConstants(0, 8, &cb, 0);
                cl->SetComputeRootShaderResourceView(1, bufA->GetGPUVirtualAddress());
                cl->SetComputeRootShaderResourceView(2, bufW->GetGPUVirtualAddress());
                cl->SetComputeRootShaderResourceView(3, bufS->GetGPUVirtualAddress());
                cl->SetComputeRootUnorderedAccessView(4, bufB->GetGPUVirtualAddress());
                UINT gx = (L.outW + 7u) / 8u, gy = (L.outH + 7u) / 8u;
                // Warmup 3 dispatches
                for (int w = 0; w < 3; ++w) {
                    cl->Dispatch(gx, gy, 1);
                    D3D12_RESOURCE_BARRIER ub{}; ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub.UAV.pResource = bufB;
                    cl->ResourceBarrier(1, &ub);
                }
                cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                for (int it = 0; it < iters; ++it) {
                    cl->Dispatch(gx, gy, 1);
                    D3D12_RESOURCE_BARRIER ub{}; ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub.UAV.pResource = bufB;
                    cl->ResourceBarrier(1, &ub);
                }
                cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                cl->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, qrb, 0);
                cl->Close();
                ID3D12CommandList *lists[] = { cl };
                q->ExecuteCommandLists(1, lists);
                q->Signal(fence, ++fv);
                fence->SetEventOnCompletion(fv, ev);
                WaitForSingleObject(ev, INFINITE);
                UINT64 *ts = nullptr;
                qrb->Map(0, nullptr, (void **)&ts);
                double ms = (double)(ts[1] - ts[0]) * 1000.0 / (double)freq / (double)iters;
                qrb->Unmap(0, nullptr);
                return ms;
            };
            double msD = run_one(psoDp4a);
            double msF = run_one(psoFp32);
            totDp4a += msD; totFp32 += msF;
            printf("  %-18s (%4ux%-3u s=%u %2u->%2u): DP4a = %5.3f ms | FP32 = %5.3f ms | Speedup = %4.2fx\n",
                   L.name, L.outW, L.outH, L.stride, L.inC, L.outC, msD, msF, msF / std::max(msD, 1e-6));
        }
        printf("  TOTAL %-12s : DP4a = %5.3f ms | FP32 = %5.3f ms | Overall Speedup = %4.2fx\n",
               title, totDp4a, totFp32, totFp32 / std::max(totDp4a, 1e-6));
    };

    bench_net("U-Net 960x540 (16-32-64)", {
        { "Enc0_in",   960, 540, 12, 16, 1 },
        { "Enc1_down", 480, 270, 16, 32, 2 },
        { "Enc1_res",  480, 270, 32, 32, 1 },
        { "Enc2_down", 240, 135, 32, 64, 2 },
        { "Bot_res1",  240, 135, 64, 64, 1 },
        { "Bot_res2",  240, 135, 64, 64, 1 },
        { "Dec1_fuse", 480, 270, 64, 32, 1 },
        { "Dec0_fuse", 960, 540, 32, 16, 1 },
        { "Head_out",  960, 540, 16,  4, 1 },
    });

    bench_net("U-Net 480x270 (16-32-64) + 960x540 Head", {
        { "Enc0_down", 480, 270, 12, 16, 2 },
        { "Enc0_res",  480, 270, 16, 16, 1 },
        { "Enc1_down", 240, 135, 16, 32, 2 },
        { "Enc1_res",  240, 135, 32, 32, 1 },
        { "Enc2_down", 120,  68, 32, 64, 2 },
        { "Bot_res1",  120,  68, 64, 64, 1 },
        { "Bot_res2",  120,  68, 64, 64, 1 },
        { "Dec1_fuse", 240, 135, 64, 32, 1 },
        { "Dec0_fuse", 480, 270, 48, 16, 1 },
        { "Head_half", 960, 540, 16,  4, 1 },
    });

    return 0;
}
