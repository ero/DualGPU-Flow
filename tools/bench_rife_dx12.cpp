// Standalone GTX 1060 GP106 Hardware Benchmark & Multi-Scene Cyberpunk Parity Test for mgpu::rife_v425 v1.2.1!
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/fg_rife_v425.hpp"
#include "../src/diag.hpp"

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

namespace mgpu::diag
{
void info(const char *m)  { printf("[INFO] %s\n", m); }
void warn(const char *m)  { printf("[WARN] %s\n", m); }
void error(const char *m) { printf("[ERR ] %s\n", m); }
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

static bool load_mgpuq_triplet(const char *path, std::vector<float> &f0, std::vector<float> &gt, std::vector<float> &f2,
                               uint32_t &w, uint32_t &h, bool &is_pq)
{
    FILE *fp = nullptr;
    if (fopen_s(&fp, path, "rb") != 0 || !fp) return false;
    uint32_t hdr[10] = {};
    if (fread(hdr, 4, 10, fp) != 10 || hdr[0] != 0x5150474Du) { fclose(fp); return false; }
    uint32_t n = hdr[2]; w = hdr[3]; h = hdr[4]; uint32_t flags = hdr[8];
    is_pq = (flags & 8u) != 0u;
    if (n < 3) { fclose(fp); return false; }
    fseek(fp, 200L + (long)n * 40L, SEEK_SET);
    size_t colz_px = (size_t)w * (size_t)h;
    std::vector<uint16_t> cz(colz_px * 4u);
    std::vector<uint16_t> mv(colz_px * 2u);
    auto read_one = [&](std::vector<float> &out) -> bool {
        if (fread(cz.data(), 2, colz_px * 4u, fp) != colz_px * 4u) return false;
        if (fread(mv.data(), 2, colz_px * 2u, fp) != colz_px * 2u) return false;
        out.resize(colz_px * 4u);
        for (size_t i = 0; i < colz_px; ++i)
        {
            out[i * 4 + 0] = std::fmax(0.0f, std::fmin(1.0f, fp16_to_f32(cz[i * 4 + 0])));
            out[i * 4 + 1] = std::fmax(0.0f, std::fmin(1.0f, fp16_to_f32(cz[i * 4 + 1])));
            out[i * 4 + 2] = std::fmax(0.0f, std::fmin(1.0f, fp16_to_f32(cz[i * 4 + 2])));
            out[i * 4 + 3] = 1.0f;
        }
        return true;
    };
    bool ok = read_one(f0) && read_one(gt) && read_one(f2);
    fclose(fp);
    return ok;
}

static ID3D12Resource *make_tex(ID3D12Device *dev, uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES st, bool uav)
{
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = fmt; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource *r = nullptr;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r));
    return r;
}

static void upload_rgba8(ID3D12Device *dev, ID3D12GraphicsCommandList *cl, ID3D12Resource *tex,
                         const std::vector<float> &rgb, uint32_t w, uint32_t h, ID3D12Resource **keep_up)
{
    uint32_t pitch = (w * 4u + 255u) & ~255u;
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = (UINT64)pitch * h;
    d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1; d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(keep_up));
    uint8_t *p = nullptr; (*keep_up)->Map(0, nullptr, (void **)&p);
    for (uint32_t y = 0; y < h; ++y)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            size_t si = ((size_t)y * w + x) * 4u;
            size_t di = (size_t)y * pitch + x * 4u;
            p[di + 0] = (uint8_t)(rgb[si + 0] * 255.0f + 0.5f);
            p[di + 1] = (uint8_t)(rgb[si + 1] * 255.0f + 0.5f);
            p[di + 2] = (uint8_t)(rgb[si + 2] * 255.0f + 0.5f);
            p[di + 3] = 255u;
        }
    }
    (*keep_up)->Unmap(0, nullptr);
    D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
    src.pResource = *keep_up; src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    src.PlacedFootprint.Footprint.Width = w; src.PlacedFootprint.Footprint.Height = h;
    src.PlacedFootprint.Footprint.Depth = 1; src.PlacedFootprint.Footprint.RowPitch = pitch;
    dst.pResource = tex; dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

int main(int argc, char **argv)
{
    const char *out_dir = (argc > 1) ? argv[1] : ".";
    const char *up = getenv("USERPROFILE");
    std::string ds = std::string(up ? up : ".") + "\\MGPU_Datasets\\Cyberpunk2077\\";

    struct Scene { const char *name; std::string path; };
    const Scene scenes[3] = {
        { "bar_close_npcs",               ds + "20261222_221518_001_bar_close_npcs_n6.mgpuq" },
        { "bm03_bar_turn_crowd",          ds + "20261227_221059_004_bm03_bar_turn_crowd_n6.mgpuq" },
        { "bm13_plaza_pedestrians_close", ds + "20261227_221139_014_bm13_plaza_pedestrians_close_n6.mgpuq" },
    };

    IDXGIFactory6 *fac = nullptr; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    IDXGIAdapter1 *chosen = nullptr; DXGI_ADAPTER_DESC1 desc{};
    for (UINT i = 0; ; ++i)
    {
        IDXGIAdapter1 *ad = nullptr;
        if (fac->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
        ad->GetDesc1(&desc);
        if (wcsstr(desc.Description, L"GTX 1060") != nullptr || desc.VendorId == 0x10DE) { chosen = ad; break; }
        ad->Release();
    }
    if (!chosen) { printf("GTX 1060 not found!\n"); return 1; }
    printf("GPU: %ls (VRAM=%.0f MB)\n", desc.Description, (double)desc.DedicatedVideoMemory / (1024.0 * 1024.0));

    ID3D12Device *dev = nullptr;
    if (FAILED(D3D12CreateDevice(chosen, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { printf("CreateDevice failed\n"); return 1; }

    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue *q = nullptr; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    UINT64 freq = 0; q->GetTimestampFrequency(&freq);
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

    const uint32_t out_w = 960u, out_h = 540u;
    ID3D12Resource *t0 = make_tex(dev, out_w, out_h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST, false);
    ID3D12Resource *t2 = make_tex(dev, out_w, out_h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST, false);
    ID3D12Resource *to = make_tex(dev, out_w, out_h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);

    if (!mgpu::rife_v425::create(dev, out_w, out_h, DXGI_FORMAT_R8G8B8A8_UNORM))
    { printf("rife_v425::create FAILED!\n"); return 1; }

    D3D12_QUERY_HEAP_DESC qhd{}; qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; qhd.Count = 16;
    ID3D12QueryHeap *qh = nullptr; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    D3D12_HEAP_PROPERTIES hp_rb{}; hp_rb.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rb_d{}; rb_d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rb_d.Width = 256;
    rb_d.Height = 1; rb_d.DepthOrArraySize = 1; rb_d.MipLevels = 1; rb_d.SampleDesc.Count = 1; rb_d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource *qrb = nullptr; dev->CreateCommittedResource(&hp_rb, D3D12_HEAP_FLAG_NONE, &rb_d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&qrb));

    uint32_t pitch = (out_w * 4u + 255u) & ~255u;
    D3D12_RESOURCE_DESC rdo{}; rdo.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rdo.Width = (UINT64)pitch * out_h; rdo.Height = 1; rdo.DepthOrArraySize = 1;
    rdo.MipLevels = 1; rdo.SampleDesc.Count = 1; rdo.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource *orb = nullptr; dev->CreateCommittedResource(&hp_rb, D3D12_HEAP_FLAG_NONE, &rdo, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&orb));

    for (int si = 0; si < 3; ++si)
    {
        std::vector<float> f0, gt, f2;
        uint32_t w = 0, h = 0; bool is_pq = false;
        if (!load_mgpuq_triplet(scenes[si].path.c_str(), f0, gt, f2, w, h, is_pq) || w != out_w || h != out_h)
        { printf("Failed loading %s\n", scenes[si].path.c_str()); continue; }

        ID3D12Resource *up0 = nullptr, *up2 = nullptr;
        ca->Reset(); cl->Reset(ca, nullptr);
        if (si > 0)
        {
            D3D12_RESOURCE_BARRIER bd[2] = {};
            bd[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bd[0].Transition.pResource = t0; bd[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            bd[0].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; bd[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            bd[1] = bd[0]; bd[1].Transition.pResource = t2;
            cl->ResourceBarrier(2, bd);
        }
        upload_rgba8(dev, cl, t0, f0, out_w, out_h, &up0);
        upload_rgba8(dev, cl, t2, f2, out_w, out_h, &up2);
        D3D12_RESOURCE_BARRIER bs[2] = {};
        bs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bs[0].Transition.pResource = t0; bs[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        bs[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; bs[0].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        bs[1] = bs[0]; bs[1].Transition.pResource = t2;
        cl->ResourceBarrier(2, bs);
        cl->Close(); ID3D12CommandList *ls[1] = { cl }; q->ExecuteCommandLists(1, ls); wait_gpu();
        up0->Release(); up2->Release();

        printf("\n=== SCENE: %s (is_pq=%d) ===\n", scenes[si].name, is_pq ? 1 : 0);
        for (int pm = 0; pm < 3; ++pm)
        {
            mgpu::rife_v425::set_scale_mode(pm);
            // Warmup
            ca->Reset(); cl->Reset(ca, nullptr);
            mgpu::rife_v425::encode_curr_frame(cl, t0, is_pq, true);
            mgpu::rife_v425::encode_curr_frame(cl, t2, is_pq, false);
            mgpu::rife_v425::synthesize_subframe(cl, to, t0, t2, 0.5f, 0.0f, false);
            cl->Close(); q->ExecuteCommandLists(1, ls); wait_gpu();

            double sum_enc = 0.0, sum_syn = 0.0;
            const int runs = 5;
            for (int r = 0; r < runs; ++r)
            {
                ca->Reset(); cl->Reset(ca, nullptr);
                cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                mgpu::rife_v425::encode_curr_frame(cl, t2, is_pq, false);
                cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                mgpu::rife_v425::synthesize_subframe(cl, to, t0, t2, 0.5f, 0.0f, false);
                cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 2);
                cl->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 3, qrb, 0);
                cl->Close(); q->ExecuteCommandLists(1, ls); wait_gpu();
                uint64_t *ts = nullptr; qrb->Map(0, nullptr, (void **)&ts);
                sum_enc += (double)(ts[1] - ts[0]) * 1000.0 / (double)freq;
                sum_syn += (double)(ts[2] - ts[1]) * 1000.0 / (double)freq;
                qrb->Unmap(0, nullptr);
            }
            double enc_ms = sum_enc / runs, syn_ms = sum_syn / runs;
            double tot_6x = enc_ms + 5.0 * syn_ms;

            // Readback & compute PSNR vs GT
            ca->Reset(); cl->Reset(ca, nullptr);
            mgpu::rife_v425::encode_curr_frame(cl, t0, is_pq, true);
            mgpu::rife_v425::encode_curr_frame(cl, t2, is_pq, false);
            mgpu::rife_v425::synthesize_subframe(cl, to, t0, t2, 0.5f, 0.0f, false);
            D3D12_RESOURCE_BARRIER bt{}; bt.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bt.Transition.pResource = to; bt.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            bt.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS; bt.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            cl->ResourceBarrier(1, &bt);
            D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
            src.pResource = to; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst.pResource = orb; dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            dst.PlacedFootprint.Footprint.Width = out_w; dst.PlacedFootprint.Footprint.Height = out_h;
            dst.PlacedFootprint.Footprint.Depth = 1; dst.PlacedFootprint.Footprint.RowPitch = pitch;
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            bt.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE; bt.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            cl->ResourceBarrier(1, &bt);
            cl->Close(); q->ExecuteCommandLists(1, ls); wait_gpu();

            uint8_t *px = nullptr; orb->Map(0, nullptr, (void **)&px);
            double mse = 0.0; uint32_t zeros = 0u;
            FILE *pf = nullptr;
            if (pm == 0)
            {
                std::string ppm = std::string(out_dir) + "\\rife_v121_" + scenes[si].name + ".ppm";
                fopen_s(&pf, ppm.c_str(), "wb");
                if (pf) fprintf(pf, "P6\n%u %u\n255\n", out_w, out_h);
            }
            for (uint32_t y = 0; y < out_h; ++y)
            {
                for (uint32_t x = 0; x < out_w; ++x)
                {
                    size_t di = (size_t)y * pitch + x * 4u;
                    size_t ri = ((size_t)y * out_w + x) * 4u;
                    uint8_t r = px[di + 0], g = px[di + 1], b = px[di + 2];
                    if (r == 0 && g == 0 && b == 0) ++zeros;
                    if (pf) { uint8_t rgb3[3] = { r, g, b }; fwrite(rgb3, 1, 3, pf); }
                    double dr = (double)r / 255.0 - gt[ri + 0];
                    double dg = (double)g / 255.0 - gt[ri + 1];
                    double db = (double)b / 255.0 - gt[ri + 2];
                    mse += (dr * dr + dg * dg + db * db) / 3.0;
                }
            }
            if (pf) fclose(pf);
            orb->Unmap(0, nullptr);
            mse /= (double)(out_w * out_h);
            double psnr = 10.0 * std::log10(1.0 / std::max(mse, 1e-12));
            printf("  %-22s | enc=%.3f ms | sub=%.3f ms | 2x=%.2f ms | 6x=%.2f ms (%5.1f FPS cap) | PSNR=%.2f dB | blk=%u\n",
                   mgpu::rife_v425::scale_mode_label(pm), enc_ms, syn_ms, enc_ms + syn_ms, tot_6x, 1000.0 / (tot_6x / 6.0), psnr, zeros);
        }
    }

    mgpu::rife_v425::release();
    orb->Release(); qrb->Release(); qh->Release();
    t0->Release(); t2->Release(); to->Release();
    CloseHandle(ev); fence->Release(); cl->Release(); ca->Release(); q->Release(); dev->Release(); chosen->Release(); fac->Release();
    return 0;
}
