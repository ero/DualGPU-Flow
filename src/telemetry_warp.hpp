#pragma once

// MGPU Bridge — GTX 1060 Stage 3 (Late Raw-Input Frame Warp) + Telemetry CSV & VRAM Watchdog.
// Self-contained: no ReShade types, minimal overhead when disabled in mgpu.ini.

#include <d3d12.h>
#include <cstdint>

namespace mgpu::twarp
{
// Initialize from mgpu.ini beside the addon and bind GTX 1060 adapter for VRAM queries.
void init(ID3D12Device *gpu1_dev);

// Cleanly shut down raw-input listener thread and close telemetry CSV.
void shutdown();

// Returns true when Gpu1FrameWarp=1 is active (live toggleable via Numpad 3 / Warp menu).
bool warp_enabled();
void set_warp_enabled(bool on);
bool toggle_warp();
bool warp_auto_menu_pause();
void set_warp_auto_menu_pause(bool on);

// Live FrameWarp, Upscaler Filter, Clarity & RCAS Sharpening parameters (adjustable via Numpad 0 menu).
float warp_strength();
void  set_warp_strength(float v);
float warp_sens_x();
void  set_warp_sens_x(float v);
float warp_sens_y();
void  set_warp_sens_y(float v);
float warp_tau_ms();
void  set_warp_tau_ms(float v);
float warp_smooth_ms();
void  set_warp_smooth_ms(float v);
float warp_overscan_pct();
void  set_warp_overscan_pct(float v);
bool  warp_invert_x();
void  set_warp_invert_x(bool on);
bool  warp_invert_y();
void  set_warp_invert_y(bool on);
float warp_max_px();
void  set_warp_max_px(float v);
float rcas_sharpness();
void  set_rcas_sharpness(float v);
float clarity();
void  set_clarity(float v);
int   upscale_filter();       // 0 = AMD FSR 1.0 EASU 12-tap, 1 = Sharp Lanczos-3 (16-tap crisp)
void  set_upscale_filter(int mode);
int   max_fps();
void  set_max_fps(int fps);
void  pace_vrr_before_present();
bool  cursor_showing();
bool  scene_menu_paused();
bool  warp_active_now();
float warp_active_overscan();
float warp_est_lag_ms();
void  reset_frame_stamps();

// Passive OS-level input (WH_KEYBOARD_LL + WH_MOUSE_LL) — 100% immune to ReShade's
// block_input_next_frame() hook on GetAsyncKeyState() and bridge_hwnd click interception.
enum hotkey_bits : uint32_t
{
    HK_NUM_DIV = 1u << 0,
    HK_NUM_MUL = 1u << 1,
    HK_NUM_ADD = 1u << 2,
    HK_NUM_SUB = 1u << 3,
    HK_NUM_9   = 1u << 4,
    HK_NUM_6   = 1u << 5,
    HK_NUM_3   = 1u << 6,
    HK_NUM_0   = 1u << 7,
    HK_ESCAPE  = 1u << 8,
    HK_NUM_7   = 1u << 9,
    HK_NUM_5         = 1u << 10,
    HK_NUM_2         = 1u << 11,
    HK_BRIDGE_TOGGLE = 1u << 12,
    HK_NUM_1         = 1u << 13,
    HK_PGDN          = 1u << 14,
};
uint32_t consume_hotkey_mask();
bool get_ll_mouse(int &out_scr_x, int &out_scr_y, unsigned &out_buttons, int &out_dx, int &out_dy);

// Returns true when TelemetryCsv=1 is active.
bool telemetry_enabled();

// Live FPS & Latency + FrameWarp telemetry snapshot for Numpad 9 (FPS HUD) & Numpad 6 (Latency/Warp HUD).
struct stats_snapshot
{
    double output_fps;
    double output_ft_ms;
    double base_fps;          // Tier 2: GPU 0 -> GPU 1 handoffs/s (iGPU output after any iGPU FG)
    double actual_fg_mult;    // Tier 3: GPU 1 FG multiplier (output_fps / base_fps)
    double igpu_base_fps;     // Tier 1: Real 3D frames rendered by iGPU BEFORE iGPU FG
    double igpu_fg_mult;      // Tier 2/1: iGPU FG multiplier (base_fps / igpu_base_fps)
    double total_fg_mult;     // Combined multiplier (output_fps / igpu_base_fps)
    bool   igpu_fg_active;    // true when iGPU FG (NoExcuse/FSR-FG/DLSS-G) is multiplying frames
    bool   has_igpu_base_hook;// true when real iGPU render hook (NGX/FFX) is live
    double render780m_ms;
    double usb4_copy_ms;
    double gtx1060_fg_ms;
    double upscale_warp_ms;
    double present_ms;
    double total_e2e_ms;
    float  warp_cur_px_x;
    float  warp_cur_px_y;
    float  warp_peak_px;
    float  warp_px_per_cnt;
    float  warp_lag_ms;
    bool   warp_auto_cal;
    double warp_saved_ms;
    bool   warp_paused_menu;
    bool   ingame_fg_conflict;
    double vram_used_mb;
    double vram_budget_mb;
};
void get_stats(stats_snapshot &out);

// v0.7.0: True Capture-Stamped Self-Calibrating Perspective Late FrameWarp!
// Stamp live cumulative 1000 Hz mouse coordinates at GPU 0 frame seal, track the exact
// (prev_f, curr_f, phase_t) of each presented frame, and self-calibrate px/count online from
// FlowGen's 6-DOF IRLS global camera motion.
void stamp_frame_mouse(uint64_t frame_id);
void set_present_frame_phase(uint64_t prev_frame_id, uint64_t curr_frame_id, float phase_t);
void note_camera_flow(uint64_t prev_frame_id, uint64_t curr_frame_id,
                      float cam_dx_src_px, float cam_dy_src_px, float conf,
                      float src_w, float src_h);
float warp_auto_px_per_cnt();
bool  warp_auto_calibrated();

// Consume exact unrendered rotation right before DrawInstanced/Present
// and return clamped perspective UV offset (mirror-safe). Outputs (0, 0) if warp is off.
struct warp_pose_out
{
    float    du = 0.0f;         // current warp U shift (normalized)
    float    dv = 0.0f;         // current warp V shift (normalized)
    float    pose_u = 0.0f;     // current frame's rendered camera yaw in normalized UV units (rend_x * uv_cnt_x * gain)
    float    pose_v = 0.0f;     // current frame's rendered camera pitch in normalized UV units (rend_y * uv_cnt_y * gain)
    uint64_t frame_id = 0ull;   // cf (current real frame ID)
    float    phase_t = 1.0f;    // g_pres_phase_t (1.0f for real frames)
    bool     pose_valid = false;// true when used_stamped && calibrated
};
void consume_warp_pose(float dst_w, float dst_h, warp_pose_out &out);
void consume_warp_uv(float dst_w, float dst_h, float &out_du, float &out_dv);

// Passive observer hooks from menu_mouse.cpp: zero WM_INPUT hijack!
// Feed exact hardware relative mouse deltas read by the game's GetRawInputData / GetRawInputBuffer,
// and track game SetCursorPos() cursor recenters so WH_MOUSE_LL fallback never sees fake jumps.
void note_raw_mouse_delta(int64_t dx, int64_t dy);
void note_cursor_recenter(int x, int y);

// Feed per-frame LatSplit timings (780M render, USB4 DMA copy, GTX 1060 FG/work) from lat_split.cpp.
void note_latsplit(double render780m_ms, double usb4_copy_ms, double gtx1060_work_ms);

// Record GPU1 final-pass timing (upscale+warp submit ms, present ms) and sample GTX 1060 VRAM.
// Writes CSV every 60 frames and logs a warning if VRAM exceeds VramWarnMB / VramCritMB.
void record_frame(double upscale_warp_ms, double present_ms, bool armed, unsigned presented_frames = 1u);

// Latest sampled GTX 1060 local VRAM usage and budget (MB) for the live HUD toast.
double last_vram_used_mb();
double last_vram_budget_mb();
}
