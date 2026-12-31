// MGPU NeuralWarp v0.9.0 — Phase 3: Native Pascal INT8 DP4a Disocclusion & Edge Refiner (HLSL SM 6.4 dot4add_i8packed)
// Runs on GPU 1 (GTX 1060 GP106, 19.57 TOPS INT8 DP4a) right after FlowGen synthesis, gated by sparse 8x8 tiles
// and depth-bilateral HUD-safe mask so static pixels & HUD stay 100% untouched (~1.5-2.5 ms/frame, ~8 MB VRAM).
#pragma once

#include <windows.h>
#include <d3d12.h>
#include <cstdint>

namespace mgpu::dp4a_refiner
{
bool create(ID3D12Device *dev, uint32_t full_w, uint32_t full_h, DXGI_FORMAT fmt);
void evaluate(ID3D12GraphicsCommandList *cl,
              ID3D12Resource *synth_uav,      // rests UNORDERED_ACCESS (refined in-place)
              ID3D12Resource *prev_npsr,      // rests NON_PIXEL_SHADER_RESOURCE
              ID3D12Resource *curr_npsr,      // rests NON_PIXEL_SHADER_RESOURCE
              ID3D12Resource *splat_bi_npsr,  // rests NON_PIXEL_SHADER_RESOURCE (960x540 RGBA16F)
              ID3D12Resource *flow_meta_npsr, // rests NON_PIXEL_SHADER_RESOURCE (480x270 RGBA16F)
              ID3D12Resource *depth_npsr,     // rests NON_PIXEL_SHADER_RESOURCE (or nullptr)
              DXGI_FORMAT depth_fmt,
              float depth_mode,
              ID3D12Resource *hud_mask_sr,    // rests PSR|NPSR (or nullptr)
              ID3D12Resource *bg_cache_sr,    // rests PSR|NPSR (or nullptr)
              float hud_guard);
bool ready();
bool enabled();
void set_enabled(bool on);
float strength();
void set_strength(float s);
void release();
} // namespace mgpu::dp4a_refiner
