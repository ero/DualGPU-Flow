#pragma once

// MGPU Bridge — GTX 1060 Stage 2: Native Intel XeSS 2.0 DP4a Super Resolution
// Runs directly on GPU 1 (GTX 1060 D3D12 device) using a private unhooked copy
// of libxess.dll (<addon_dir>\mgpu\xess_gpu1.dll) so OptiScaler on GPU 0 never intercepts it.

#include <d3d12.h>

namespace mgpu::xess_g1
{
// Returns true if Gpu1XeSS=1 (or enabled live in Numpad 0 menu).
bool enabled();
void set_enabled(bool on);

// v0.7.2: Live Intel XeSS 2.0 quality tier control (0=Auto, 1=Ultra Quality+, 2=Ultra Quality, 3=Quality, 4=Balanced).
int         quality_mode();
void        set_quality_mode(int mode);
const char *quality_name();
// v1.1.4: Truthful live state reporting for Num 0 info strip.
int         active_quality_code();
void        input_output_res(UINT &iw, UINT &ih, UINT &ow, UINT &oh);

// Returns true when execute() will rebuild the XeSS context (so caller drains GPU 1 queue safely first!).
bool needs_reinit(UINT nw, UINT bw, UINT bh, DXGI_FORMAT bbfmt);

// Execute Intel XeSS 2.0 DP4a on GPU 1: upscales src (nw x nh, state nrest) -> out_res (bw x bh, PIXEL_SHADER_RESOURCE).
// Leaves src restored to nrest. Returns true on success; caller must call post_blit() after sampling out_res.
// On any init/runtime failure, logs clearly and returns false so caller seamlessly falls back to EASU 12-tap.
bool execute(ID3D12Device *dev,
             ID3D12GraphicsCommandList *cl,
             ID3D12Resource *src,
             D3D12_RESOURCE_STATES src_rest,
             UINT nw, UINT nh,
             UINT bw, UINT bh,
             DXGI_FORMAT bbfmt,
             ID3D12Resource *&out_res,
             DXGI_FORMAT &out_fmt);

// Transition XeSS output texture from PIXEL_SHADER_RESOURCE back to UNORDERED_ACCESS after Stage 3 blit.
void post_blit(ID3D12GraphicsCommandList *cl);

// Release XeSS context and GPU 1 resources cleanly during shutdown.
void shutdown();
}
