// MGPU StatFusion-DP4a v3.0 — True Split-Network + 3-Scale Coarse-to-Fine Flow Refinement
// + Adaptive 3x3 Sum-to-1 Signed Local Filter + Dest/Source HUD Physics Fusion (HLSL SM 6.4 dot4add_i8packed)
//
// Runs on GPU 1 (GTX 1060 GP106, 19.57 TOPS INT8 DP4a, ~38 MB VRAM, 298 KB weights resident in 1.5 MB L2):
//   - Part A (`encode_curr_frame`): runs ONCE per NEW real GPU 0 frame (~0.8 ms -> ~0.16 ms amortized at 6x FG!)
//   - Part B (`decode_and_synthesize`): runs per generated subframe t in (0, 1) (~1.15 ms/subframe -> ~2.2x faster than single-pass!)
#pragma once

#include <windows.h>
#include <d3d12.h>
#include <cstdint>

namespace mgpu::sf3_dp4a
{
bool create(ID3D12Device *dev, uint32_t full_w, uint32_t full_h, DXGI_FORMAT fmt);
void release();

bool ready();
bool enabled();
void set_enabled(bool on);
float strength();
void set_strength(float s);
void set_max_width(uint32_t w);

// Part A — Shared Single-Frame Encoder (runs ONCE per new real GPU 0 frame).
// Encodes `curr_npsr` + `depth_npsr` into ping-pong 3-scale INT8 pyramid (E0, E1, E2) + 960x540 `zHalf`
// and computes the 960x540 static-HUD cue. Leaves all caller resources in their incoming states.
// Caller must restore its own descriptor heap & compute root signature afterwards.
void encode_curr_frame(ID3D12GraphicsCommandList *cl,
                       ID3D12Resource *prev_npsr,
                       ID3D12Resource *curr_npsr,
                       ID3D12Resource *depth_npsr,
                       DXGI_FORMAT depth_fmt,
                       float depth_mode,
                       ID3D12Resource *mv_src_npsr,
                       DXGI_FORMAT mv_src_fmt,
                       float mv_disp_sx,
                       float mv_disp_sy,
                       bool reset);

// Part B — Lightweight 3-Scale Coarse-to-Fine Split Decoder + Native Full-Res Adaptive 3x3 Synthesis.
// Runs per generated subframe `t in (0, 1)` reusing cached Prev & Curr Encoder pyramids.
// Writes directly into `out_uav` (rests UNORDERED_ACCESS). Leaves all caller resources in incoming states.
// Caller must restore its own descriptor heap & compute root signature afterwards.
void decode_and_synthesize(ID3D12GraphicsCommandList *cl,
                           ID3D12Resource *out_uav,
                           ID3D12Resource *prev_npsr,
                           ID3D12Resource *curr_npsr,
                           ID3D12Resource *splat_bi_npsr,
                           ID3D12Resource *flow_meta_npsr,
                           ID3D12Resource *bg_cache_sr,
                           float t,
                           bool reset);
} // namespace mgpu::sf3_dp4a
