#pragma once

// DualGPU Flow v1.3.0 — Intel XeSS-FG 3.0.2 (Engine 3, 2x Proxy SwapChain + XeLL 1.3.2)
// Dynamically loads libxell.dll + libxess_fg.dll (zero hard link dependency).
// Works on any SM 6.4+ GPU (including NVIDIA GTX 1060 GP106 Pascal & AMD RDNA 3).
// Non-Intel GPUs are capped at maxSupportedInterpolations=1 (2x FG) by Intel's runtime.
// Note: HDR10 PQ (R10G10B10A2_UNORM) & SDR (R8G8B8A8_UNORM) are supported; scRGB FP16 is auto-bypassed.

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <cstdint>

namespace mgpu::fg_xess3
{
// Returns true when libxell.dll + libxess_fg.dll exist on disk (<addon>\mgpu\, <addon>\, or assets\xess302\).
bool dlls_present();

// Returns true when dlls_present() AND (XeSSFGWrap=1 OR FGBackend=xess/3 explicitly in mgpu.ini).
// Default when absent is false so RIFE/StatFusion/FSR keep the fast DirectComposition path untouched.
bool should_wrap_hwnd();
bool ini_wrap_requested();
// Writes XeSSFGWrap, FGBackend, and (when enabling and FGMulti<2) FGMulti into mgpu.ini beside the addon.
bool set_ini_wrap_mode(bool enable_wrap, bool set_backend_xess, uint32_t mult_req);

// Called inside gpu1_context::create_present_chain() (!want_dcomp route).
// Uses xefgSwapChainD3D12InitFromSwapChainDesc with the caller's factory so ReShade wraps the inner chain cleanly.
// Returns true and sets *out_sc3 on success; returns false on opt-out/missing DLL/failure so caller falls back to CreateSwapChainForHwnd.
bool wrap_swapchain(ID3D12Device *dev,
                    ID3D12CommandQueue *queue,
                    IDXGIFactory2 *factory,
                    HWND hwnd,
                    const DXGI_SWAP_CHAIN_DESC1 &scd,
                    IDXGISwapChain3 **out_sc3);

// True once proxy swapchain is live and ready for Engine 3 toggling.
bool available();

// True when currently enabled and actively generating 2x frames with valid MV + Depth.
bool active_now();

// True when user wants Engine 3 active (mult>=2, !igpu_mode) but current frames lack MV or Depth (or scRGB).
bool missing_inputs();

// True when the current swapchain format supports XeSS-FG (false for scRGB R16G16B16A16_FLOAT).
bool format_supported();

// Maximum interpolated frames reported by Intel XeSS-FG runtime (1 = 2x on GTX 1060).
uint32_t max_interp();

// Current requested/active interpolated frame count (1=2x, 2=3x, 3=4x) and multiplier (2..4).
// Uses official Intel xefgSwapChainSetNumInterpolatedFrames() clamped to [1, max_interp()].
uint32_t num_interp();
uint32_t effective_mult();
void     set_num_interp(uint32_t n);

// Last frameGenResult returned by xefgSwapChainGetLastPresentStatus (0 = SUCCESS).
int last_result();

// Notify after ResizeBuffers() changes the swapchain format.
void on_format_changed(DXGI_FORMAT fmt);

// Called on S.queue's command list right BEFORE cl->Close() in gpu1_context::present_frame().
// Emits XeLL SIMULATION/RENDERSUBMIT_START markers, normalizes MV+Depth to matching inverted-Z sizes when active,
// toggles xefgSwapChainSetEnabled() only on state changes, and tags resources/constants.
// Returns true if this present call should invoke XeSS-FG 2x generation.
bool prepare_present(ID3D12Device *dev,
                     ID3D12GraphicsCommandList *cl,
                     ID3D12Resource *mvec,
                     D3D12_RESOURCE_STATES mv_state,
                     ID3D12Resource *depth,
                     D3D12_RESOURCE_STATES dp_state,
                     bool depth_inverted,
                     float mv_scale_x,
                     float mv_scale_y,
                     bool want_enable,
                     bool reset_history,
                     float frame_dt_ms);

// Called immediately BEFORE sc->Present(...). Emits XeLL RENDERSUBMIT_END + PRESENT_START and SetPresentId.
void before_present(bool fg_prepared);

// Called immediately AFTER sc->Present(...). Emits XeLL PRESENT_END and returns actual framesPresented (1 or 2).
unsigned after_present(bool fg_prepared);

// Destroy XeSS-FG and XeLL contexts + internal normalizer resources.
// MUST be called strictly AFTER sc->Release() and BEFORE queue->Release().
void shutdown();
} // namespace mgpu::fg_xess3
