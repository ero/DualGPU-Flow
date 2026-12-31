// MGPU Bridge v1.2.0 — Native Pascal SM 6.4 DP4a RIFE v4.25-lite (Split-Network, 2x-6x, ZERO Game MV/Depth Required!)
//   - Official RIFE v4.25-lite (IFNet_HDv3) weights quantized to INT8 DP4a (45.50 dB mean PSNR vs FP32!)
//   - Zero external DLLs (no DirectML, no ONNX Runtime): 6 precompiled SM 6.4 DXIL shaders embedded in binary.
//   - Split-Network: Head (`encode_curr_frame`) runs ONCE per real GPU 0 frame;
//                    5-stage IFBlock cascade (`synthesize_subframe`) runs per generated t in (0, 1).
//   - Full-res HDR-safe backwarp: warps original HDR10 PQ / scRGB / SDR textures directly (zero color shift!).
#pragma once

#include <windows.h>
#include <d3d12.h>
#include <cstdint>

namespace mgpu::rife_v425
{
bool create(ID3D12Device *dev, uint32_t full_w, uint32_t full_h, DXGI_FORMAT fmt);
void release();

bool ready();
// Resolution preset (zero-reallocation live switching in Num 0!):
//   0 = Fast     (640x360 flow pyramid)
//   1 = Balanced (960x544 flow pyramid, DEFAULT)
//   2 = High     (1280x720 flow pyramid)
int  scale_mode();
void set_scale_mode(int mode);
const char *scale_mode_label(int mode);

// Split-Network Part A — runs ONCE per new real GPU 0 frame.
// `curr_npsr` rests NON_PIXEL_SHADER_RESOURCE. Leaves caller resources in incoming state.
// Caller must restore its own descriptor heap & compute root signature afterwards.
void encode_curr_frame(ID3D12GraphicsCommandList *cl,
                       ID3D12Resource *curr_npsr,
                       bool is_hdr10_pq,
                       bool reset);

// Split-Network Part B — runs per generated subframe `t in (0, 1)`.
// `prev_npsr` and `curr_npsr` rest NON_PIXEL_SHADER_RESOURCE; `out_uav` rests UNORDERED_ACCESS.
// Caller must restore its own descriptor heap & compute root signature afterwards.
void synthesize_subframe(ID3D12GraphicsCommandList *cl,
                         ID3D12Resource *out_uav,
                         ID3D12Resource *prev_npsr,
                         ID3D12Resource *curr_npsr,
                         float t,
                         float hud_guard,
                         bool reset);

// Optional test/bench helper to override weight path before create().
void set_weight_path_override(const wchar_t *path);
} // namespace mgpu::rife_v425
