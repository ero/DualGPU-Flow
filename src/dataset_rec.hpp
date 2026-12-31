#pragma once

// MGPU Bridge — Zero-Stall Async Quadruplet/Sequence Dataset Recorder (MGPU Neural Studio Companion).
// Captures clean GPU 0 real frames (BEFORE FrameGen, BEFORE FrameWarp, BEFORE Upscaling) + normalized Depth +
// calibrated display-pixel 3D Engine MVs (or Optical Flow) at half-res (960x540) into .mgpuq bundles.
//
// ZERO overhead when idle (lazy GPU allocation on first capture).
// ZERO CPU/disk stall on bridge/render threads (mapped readback + dedicated background writer thread).
// ZERO cross-queue races (runs exclusively on s.nq right inside fgfsr::evaluate).

#include <d3d12.h>
#include <cstdint>

namespace mgpu::dataset_rec
{
// Lifecycle (called from fgfsr::create / fgfsr::release on GPU 1 device).
void init(ID3D12Device *gpu1_dev, uint32_t full_w, uint32_t full_h, DXGI_FORMAT swap_fmt, bool hdr10_pq);
void shutdown();

// Trigger a manual burst (e.g. Numpad 5 hotkey while playing — captures 6 consecutive real frames).
void trigger_manual_burst(const char *tag = nullptr, uint32_t num_frames = 6u);

// Toggle automatic background burst capture ON/OFF (e.g. Numpad 2 hotkey — captures 6 frames every ~3.5s).
bool toggle_auto_burst(uint32_t interval_ms = 3500u, uint32_t num_frames = 6u, const char *tag = "auto_N2");

// Poll control file (_rec_cmd.txt) + record 1 half-res (Col+Z + MV) pack pass into s.nl if a burst is active.
// Called on bridge thread inside fgfsr::evaluate while real, depth, mv_src are ALL in NON_PIXEL_SHADER_RESOURCE!
// Returns true if GPU work was recorded onto `cl` (caller should call harvest_ready() after s.nq fence completes).
bool record_if_active(ID3D12GraphicsCommandList *cl,
                      ID3D12Resource *real_npsr, DXGI_FORMAT real_fmt,
                      ID3D12Resource *depth_npsr, DXGI_FORMAT depth_fmt, float depth_mode,
                      ID3D12Resource *mv_npsr, DXGI_FORMAT mv_fmt, float mv_sx, float mv_sy,
                      bool used_3d_mv, const char *mv_cal_name,
                      uint64_t frame_id, float mv_el, bool reset_frame);

// Called on bridge thread immediately AFTER s.nq fence wait succeeds in gpu1_context.cpp.
// Copies finished mapped readback slot in RAM (~0.3 ms) and hands completed bursts to the background writer thread.
void harvest_ready();

// Live status helpers for in-game HUD toast & MGPU Neural Studio beacon.
uint32_t saved_count();
bool     burst_active();
bool     auto_active();
uint64_t last_saved_ms();
void     get_last_toast(char *buf, size_t n);
void     update_live_meta(bool mv_locked, bool dp4a_active);
} // namespace mgpu::dataset_rec
