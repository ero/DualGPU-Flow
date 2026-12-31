"""
StatFusion-DP4a v2.0 — Hardware-Exact QAT INT8 Split-Network Architecture,
Physics-Guided Softmax Splatting + kFlowMetaCS Occlusion Cues, Exact v0.9.3 FlowGen Baseline,
and GTX 1060 SM 6.4 (`dot4add_i8packed`) Binary Weight Exporter.

Design targets (GTX 1060 6GB GP106, 19.57 TOPS INT8 DP4a, 1.5 MB L2, 192 GB/s):
  - Resolution: 960x540 half-res inference (~23.5 GOPS -> ~2.5 ms on GP106 DP4a),
    upsampling smooth (dMV_P, dMV_C, softmax w_P/w_C/w_BG/w_RAW, dRGB) to native 1080p!
  - All quantized channel widths are exact multiples of 4 (32 -> 24 -> 48 -> 64 -> 48 -> 24)
    so every 3x3 / 1x1 conv maps 1:1 onto HLSL SM 6.4 `dot4add_i8packed()`.
  - ~268K INT8 parameters (~274 KB) — fits ~5.5x inside GP106's 1.5 MB L2 cache!
  - True per-channel symmetric INT8 weight QAT + symmetric INT8 activation QAT (STE),
    while sub-pixel warping, Bayesian softmax fusion, and RGB composition stay pure FP32.
"""

from __future__ import annotations

import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact HLSL Pixel-Center Grid Warping & Softmax Splatting (Niklaus PhD)
# =============================================================================

_GRID_CACHE: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _base_xy(H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (H, W, str(device))
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached
    gy, gx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing="ij",
    )
    _GRID_CACHE[key] = (gx, gy)
    return gx, gy


def warp_hlsl(
    img: torch.Tensor,
    mv_px: torch.Tensor,
    padding_mode: str = "border",
) -> torch.Tensor:
    """
    Exact HLSL SampleLevel(sLin, (p + 0.5 + mv_px) / WH, 0) equivalent.
    img:   (B, C, H, W) float32
    mv_px: (B, 2, H, W) float32 in pixels of (W, H)
    Verified -0.0% bit-exact identity when mv_px == 0!
    """
    B, _, H, W = img.shape
    gx, gy = _base_xy(H, W, img.device)
    sx = ((gx.unsqueeze(0) + 0.5 + mv_px[:, 0]) / float(W)) * 2.0 - 1.0
    sy = ((gy.unsqueeze(0) + 0.5 + mv_px[:, 1]) / float(H)) * 2.0 - 1.0
    grid = torch.stack([sx, sy], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode=padding_mode, align_corners=False)


def warp_hlsl_with_oob(
    img: torch.Tensor,
    mv_px: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Same as warp_hlsl, also returning (B, 1, H, W) float mask where sample fell outside [0, 1]."""
    B, _, H, W = img.shape
    gx, gy = _base_xy(H, W, img.device)
    u = (gx.unsqueeze(0) + 0.5 + mv_px[:, 0]) / float(W)
    v = (gy.unsqueeze(0) + 0.5 + mv_px[:, 1]) / float(H)
    oob = ((u < 0.0) | (u > 1.0) | (v < 0.0) | (v > 1.0)).float().unsqueeze(1)
    grid = torch.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], dim=-1)
    warped = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return warped, oob


def chain_mv_multi(mvs: List[torch.Tensor]) -> torch.Tensor:
    """
    Chain arbitrary consecutive motion vectors [mv_{1->0}, mv_{2->1}, ..., mv_{k->k-1}]
    to obtain exact mv_{k->0} defined in frame k's coordinates.
    """
    acc = mvs[0]
    for nxt in mvs[1:]:
        acc = nxt + warp_hlsl(acc, nxt)
    return acc


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    u = ((x - edge0) / max(edge1 - edge0, 1e-6)).clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@torch.no_grad()
def compute_hud_cue(
    prev_rgb: torch.Tensor,
    curr_rgb: torch.Tensor,
    curr_depth: torch.Tensor,
    mv_c_to_p: torch.Tensor,
    depth_valid: torch.Tensor,
) -> torch.Tensor:
    """
    Zero-cost physics static-HUD discriminator (5 lines of HLSL, weapon-safe!):
    Static 2D HUD text/minimap/icons stay RGB-identical across frames DESPITE non-zero 3D world MVs!
    """
    raw_stat_max = (curr_rgb - prev_rgb).abs().amax(dim=1, keepdim=True)
    mv_mag = torch.linalg.norm(mv_c_to_p, dim=1, keepdim=True)
    cL = F.pad(curr_rgb[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
    cR = F.pad(curr_rgb[:, :, :, 1:], (0, 1, 0, 0), mode="replicate")
    cU = F.pad(curr_rgb[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
    cD = F.pad(curr_rgb[:, :, 1:, :], (0, 0, 0, 1), mode="replicate")
    c_edge = torch.maximum(
        torch.maximum((curr_rgb - cL).abs().amax(dim=1, keepdim=True), (curr_rgb - cR).abs().amax(dim=1, keepdim=True)),
        torch.maximum((curr_rgb - cU).abs().amax(dim=1, keepdim=True), (curr_rgb - cD).abs().amax(dim=1, keepdim=True)),
    )
    # Also include 3x3 max-pooled neighbor edge so solid HUD backgrounds (minimap fill / icon box) are caught too!
    c_edge_box = F.max_pool2d(c_edge, kernel_size=5, stride=1, padding=2)
    not_wep = 1.0 - _smoothstep(0.76, 0.86, curr_depth) * depth_valid
    stat_gate = 1.0 - _smoothstep(0.008, 0.036, raw_stat_max)
    edge_gate = _smoothstep(0.020, 0.075, torch.maximum(c_edge, 0.65 * c_edge_box))
    mv_gate = _smoothstep(1.2, 3.8, mv_mag)
    return (stat_gate * edge_gate * mv_gate * not_wep).clamp(0.0, 1.0)


@torch.no_grad()
def compute_flow_meta_occ(
    prev_rgb: torch.Tensor,
    curr_rgb: torch.Tensor,
    prev_depth: torch.Tensor,
    curr_depth: torch.Tensor,
    mv_c_to_p: torch.Tensor,
    depth_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact `kFlowMetaCS` forward-backward flow consistency + 32-bit depth occlusion cues!
    Already computed on GTX 1060 every frame in `fg_fsr.cpp` (ZERO extra shader cost in Korak 3!).
    Returns:
      occ_p_map: (B, 1, H, W) occlusion probability of Prev at Curr coords
      occ_c_map: (B, 1, H, W) occlusion probability of Curr at Prev coords
      conf_map:  (B, 1, H, W) photometric + geometric flow confidence
    """
    mv_p_to_c = -warp_hlsl(mv_c_to_p, -mv_c_to_p)
    b_at_p = warp_hlsl(mv_p_to_c, mv_c_to_p)
    f_at_c = warp_hlsl(mv_c_to_p, mv_p_to_c)
    fb_fwd = torch.linalg.norm(mv_c_to_p + b_at_p, dim=1, keepdim=True)
    fb_bwd = torch.linalg.norm(mv_p_to_c + f_at_c, dim=1, keepdim=True)
    th_f = 1.05 + 0.065 * torch.linalg.norm(mv_c_to_p, dim=1, keepdim=True)
    th_b = 1.05 + 0.065 * torch.linalg.norm(mv_p_to_c, dim=1, keepdim=True)
    occ_p_map = _smoothstep(0.0, 1.0, (fb_fwd - th_f) / (th_f * 1.6 + 1.0))
    occ_c_map = _smoothstep(0.0, 1.0, (fb_bwd - th_b) / (th_b * 1.6 + 1.0))

    # Depth-disocclusion boost (what RGB-only LSFG4 cannot see!)
    prev_z_at_c = warp_hlsl(prev_depth, mv_c_to_p)
    curr_z_at_p = warp_hlsl(curr_depth, mv_p_to_c)
    dz_p = curr_depth - prev_z_at_c
    dz_c = prev_depth - curr_z_at_p
    boost_p = _smoothstep(0.075, 0.20, dz_p) * ((dz_p > 0.075) & (fb_fwd > 0.65)).float() * depth_valid
    boost_c = _smoothstep(0.075, 0.20, dz_c) * ((dz_c > 0.075) & (fb_bwd > 0.65)).float() * depth_valid
    occ_p_map = torch.maximum(occ_p_map, boost_p)
    occ_c_map = torch.maximum(occ_c_map, boost_c)

    prev_rgb_at_c = warp_hlsl(prev_rgb, mv_c_to_p)
    photo_err = (curr_rgb - prev_rgb_at_c).abs().mean(dim=1, keepdim=True) * 2.4
    conf_map = (1.0 - _smoothstep(0.14, 0.42, photo_err)) * (1.0 - 0.55 * torch.minimum(occ_p_map, occ_c_map))
    return occ_p_map, occ_c_map, conf_map


@torch.no_grad()
def softmax_splat_mv_to_t(
    mv_c_to_p: torch.Tensor,
    depth_c: torch.Tensor,
    t: torch.Tensor,
    depth_valid: torch.Tensor,
    z_beta: float = 8.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Niklaus PhD Depth-Weighted Forward Softmax Splatting (mirrors kSplatFwdCS + kSplatResolveCS):
    Projects `mv_c_to_p` (defined at Curr t=1, pointing Curr->Prev) backward by `(1 - t) * mv_c_to_p`
    into intermediate target time `t` using bilinear 4-tap scatter_add weighted by exp(z_beta * depth_c).
    """
    B, _, H, W = mv_c_to_p.shape
    device = mv_c_to_p.device
    gx, gy = _base_xy(H, W, device)

    shift = (1.0 - t) * mv_c_to_p.clamp(-W * 0.34, W * 0.34)
    qx = (gx.unsqueeze(0) + shift[:, 0]).clamp(0.0, float(W - 1) - 1e-4)
    qy = (gy.unsqueeze(0) + shift[:, 1]).clamp(0.0, float(H - 1) - 1e-4)

    x0 = qx.floor().long()
    y0 = qy.floor().long()
    x1 = (x0 + 1).clamp(max=W - 1)
    y1 = (y0 + 1).clamp(max=H - 1)
    fx = qx - x0.float()
    fy = qy - y0.float()

    z_eff = depth_c[:, 0] * depth_valid[:, 0]
    z_w = torch.exp((z_beta * z_eff).clamp(-10.0, 10.0))

    vals = torch.cat([mv_c_to_p, depth_c], dim=1)  # (B, 3, H, W)
    vals_flat = vals.view(B, 3, H * W)
    zw_flat = z_w.view(B, 1, H * W)

    out_num = torch.zeros(B, 3, H * W, device=device, dtype=torch.float32)
    out_den = torch.zeros(B, 1, H * W, device=device, dtype=torch.float32)
    cov = torch.zeros(B, 1, H * W, device=device, dtype=torch.float32)

    corners = [
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x1, y0, fx * (1.0 - fy)),
        (x0, y1, (1.0 - fx) * fy),
        (x1, y1, fx * fy),
    ]
    for cx, cy, cw in corners:
        idx = (cy * W + cx).view(B, 1, H * W)
        cw_f = cw.view(B, 1, H * W)
        w_tot = cw_f * zw_flat
        out_num.scatter_add_(2, idx.expand(B, 3, H * W), vals_flat * w_tot)
        out_den.scatter_add_(2, idx, w_tot)
        cov.scatter_add_(2, idx, cw_f)

    out_num = out_num.view(B, 3, H, W)
    out_den = out_den.view(B, 1, H, W)
    cov = cov.view(B, 1, H, W)

    valid_mask = (out_den > 1e-4).float()
    mv_splat = out_num[:, 0:2] / out_den.clamp(min=1e-4)
    z_splat = out_num[:, 2:3] / out_den.clamp(min=1e-4)
    hole_w = (1.0 - cov.clamp(0.0, 1.0)).clamp(0.0, 1.0)

    if (valid_mask < 0.5).any():
        bg_prio = valid_mask * torch.exp((-4.0 * z_splat * depth_valid).clamp(-8.0, 8.0))
        num_cur = torch.cat([mv_splat * bg_prio, z_splat * bg_prio], dim=1)
        den_cur = bg_prio
        mv_fill = mv_splat.clone()
        z_fill = z_splat.clone()
        filled = valid_mask.clone()
        for scale in (2, 4, 8):
            h_s = max(H // scale, 1)
            w_s = max(W // scale, 1)
            n_s = F.adaptive_avg_pool2d(num_cur, (h_s, w_s))
            d_s = F.adaptive_avg_pool2d(den_cur, (h_s, w_s))
            n_up = F.interpolate(n_s, size=(H, W), mode="bilinear", align_corners=False)
            d_up = F.interpolate(d_s, size=(H, W), mode="bilinear", align_corners=False)
            has_s = (d_up > 1e-5).float()
            take = (1.0 - filled) * has_s
            mv_fill = mv_fill * (1.0 - take) + (n_up[:, 0:2] / d_up.clamp(min=1e-5)) * take
            z_fill = z_fill * (1.0 - take) + (n_up[:, 2:3] / d_up.clamp(min=1e-5)) * take
            filled = (filled + take).clamp(0.0, 1.0)
        rem = 1.0 - filled
        mv_t = mv_fill * filled + mv_c_to_p * rem
        sp_z = z_fill * filled + depth_c * rem
    else:
        mv_t = mv_splat
        sp_z = z_splat

    return mv_t, hole_w, sp_z


@torch.no_grad()
def build_temporal_bg_cache(
    prev_rgb: torch.Tensor,
    prev_depth: torch.Tensor,
    hist_rgb: torch.Tensor,
    hist_depth: torch.Tensor,
    mv_p_to_h: torch.Tensor,
    mv_t: torch.Tensor,
    t: torch.Tensor,
    bg_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Warp earlier real frame `hist` (F_{prev-1}) into target time `t` as temporal background cache."""
    hist_at_p = warp_hlsl(hist_rgb, mv_p_to_h)
    hist_z_at_p = warp_hlsl(hist_depth, mv_p_to_h)
    bg_rgb = warp_hlsl(hist_at_p, t * mv_t)
    bg_z = warp_hlsl(hist_z_at_p, t * mv_t)
    bg_rgb = bg_rgb * bg_valid + prev_rgb * (1.0 - bg_valid)
    bg_z = bg_z * bg_valid + prev_depth * (1.0 - bg_valid)
    return bg_rgb, bg_z


# =============================================================================
# 2. Exact PyTorch Port of Current v0.9.3 FlowGen (Benchmark Baseline!)
# =============================================================================

@torch.no_grad()
def synthesize_v093_flowgen(
    prev_rgb: torch.Tensor,
    curr_rgb: torch.Tensor,
    prev_depth: torch.Tensor,
    curr_depth: torch.Tensor,
    mv_c_to_p: torch.Tensor,
    t: torch.Tensor,
    depth_valid: torch.Tensor,
    bg_rgb: Optional[torch.Tensor] = None,
    bg_valid: Optional[torch.Tensor] = None,
    hud_guard: float = 1.0,
) -> torch.Tensor:
    """Faithful PyTorch port of production `v0.9.3-good` (`kFlowMetaCS` + `kSplat` + `kFlowGenSynthCS`)."""
    B, _, H, W = curr_rgb.shape
    mv_t, hole_w, _ = softmax_splat_mv_to_t(mv_c_to_p, curr_depth, t, depth_valid)
    occ_p_map, occ_c_map, conf_map = compute_flow_meta_occ(
        prev_rgb, curr_rgb, prev_depth, curr_depth, mv_c_to_p, depth_valid
    )

    cP, oobP = warp_hlsl_with_oob(prev_rgb, t * mv_t)
    cC, oobC = warp_hlsl_with_oob(curr_rgb, -(1.0 - t) * mv_t)
    occ_prev = warp_hlsl(occ_p_map, -(1.0 - t) * mv_t)
    occ_curr = warp_hlsl(occ_c_map, t * mv_t)
    conf_c = warp_hlsl(conf_map, -(1.0 - t) * mv_t)
    conf_p = warp_hlsl(conf_map, t * mv_t)

    clear_occ_p = _smoothstep(0.45, 0.85, occ_prev) * (1.0 - _smoothstep(0.15, 0.40, occ_curr))
    clear_occ_c = _smoothstep(0.45, 0.85, occ_curr) * (1.0 - _smoothstep(0.15, 0.40, occ_prev))
    w_single = (t >= 0.5).float()
    w_clean = (w_single + clear_occ_p * (1.0 - w_single) - clear_occ_c * w_single).clamp(0.0, 1.0)
    w = t + (w_clean - t) * torch.maximum(clear_occ_p, clear_occ_c)

    err = (cP - cC).abs().amax(dim=1, keepdim=True)
    dis = _smoothstep(0.055, 0.18, err)
    low_conf = 1.0 - _smoothstep(0.15, 0.48, torch.minimum(conf_c, conf_p))
    hole_pull = _smoothstep(0.25, 0.75, hole_w)
    snap_w = torch.maximum(torch.maximum(dis, low_conf), hole_pull)
    w = w + (w_clean - w) * snap_w

    w = torch.where((oobP > 0.5) & (oobC < 0.5), torch.ones_like(w), w)
    w = torch.where((oobC > 0.5) & (oobP < 0.5), torch.zeros_like(w), w)

    col = cP * (1.0 - w) + cC * w
    scene_cut = ((torch.maximum(conf_c, conf_p) < 0.04) & (err > 0.38)).float()
    col = col * (1.0 - scene_cut) + curr_rgb * scene_cut

    if bg_rgb is not None and bg_valid is not None:
        need_bg = ((hole_w > 0.25) | ((oobP > 0.5) & (oobC > 0.5))).float() * (1.0 - scene_cut) * bg_valid
        bg_w = torch.where(
            (oobP > 0.5) & (oobC > 0.5),
            torch.ones_like(hole_w),
            (_smoothstep(0.30, 0.88, hole_w) * torch.maximum(dis, torch.full_like(dis, 0.45)) * 0.82),
        ) * need_bg
        col = col * (1.0 - bg_w) + bg_rgb * bg_w

    if hud_guard > 0.01:
        d_warp = (col - curr_rgb).abs().amax(dim=1, keepdim=True)
        d_static = (prev_rgb - curr_rgb).abs().amax(dim=1, keepdim=True)
        gx, gy = _base_xy(H, W, curr_rgb.device)
        ux = (gx + 0.5) / float(W)
        uy = (gy + 0.5) / float(H)
        border = torch.maximum(
            torch.maximum(1.0 - _smoothstep(0.18, 0.28, ux), _smoothstep(0.70, 0.80, ux)),
            torch.maximum(1.0 - _smoothstep(0.16, 0.26, uy), _smoothstep(0.74, 0.84, uy)),
        ).unsqueeze(0).unsqueeze(0)
        max_stat = 0.024 + (0.036 - 0.024) * border
        cL = F.pad(curr_rgb[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
        cR = F.pad(curr_rgb[:, :, :, 1:], (0, 1, 0, 0), mode="replicate")
        cU = F.pad(curr_rgb[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
        cD = F.pad(curr_rgb[:, :, 1:, :], (0, 0, 0, 1), mode="replicate")
        edge = torch.maximum(
            torch.maximum((curr_rgb - cL).abs().amax(dim=1, keepdim=True), (curr_rgb - cR).abs().amax(dim=1, keepdim=True)),
            torch.maximum((curr_rgb - cU).abs().amax(dim=1, keepdim=True), (curr_rgb - cD).abs().amax(dim=1, keepdim=True)),
        )
        edge_gate = (1.0 - border) * _smoothstep(0.042, 0.105, edge) + border * _smoothstep(0.026, 0.080, edge)
        not_wep = torch.where((depth_valid > 0.5) & (border < 0.5), 1.0 - _smoothstep(0.78, 0.86, curr_depth), torch.ones_like(curr_depth))
        st = (1.0 - _smoothstep(0.008, 1.0, d_static / max_stat.clamp(min=1e-4))) * edge_gate * _smoothstep(0.020, 0.075, d_warp) * not_wep
        col = col * (1.0 - (st * hud_guard).clamp(0.0, 1.0)) + curr_rgb * (st * hud_guard).clamp(0.0, 1.0)

    return col.clamp(0.0, 1.5)


# =============================================================================
# 3. Target-Aligned 32-Channel Physics Feature Builder (8 x DP4a Lanes!)
# =============================================================================

def assemble_32ch_features(
    w_prev_rgb: torch.Tensor,
    w_curr_rgb: torch.Tensor,
    bg_rgb: torch.Tensor,
    curr_rgb: torch.Tensor,
    prev_rgb: torch.Tensor,
    w_prev_z: torch.Tensor,
    w_curr_z: torch.Tensor,
    bg_z: torch.Tensor,
    mv_t: torch.Tensor,
    hole_w: torch.Tensor,
    occ_prev: torch.Tensor,
    occ_curr: torch.Tensor,
    oob_p: torch.Tensor,
    oob_c: torch.Tensor,
    hud_here: torch.Tensor,
    src_hud_p: torch.Tensor,
    src_hud_c: torch.Tensor,
    t: torch.Tensor,
    depth_valid: torch.Tensor,
    bg_valid: torch.Tensor,
) -> torch.Tensor:
    """
    Assemble the exact 32-channel target-aligned input tensor (32 % 4 == 0 -> 8 DP4a lanes!):
      [0..2]   warped_Prev_RGB
      [3..5]   warped_Curr_RGB
      [6..8]   bg_Cache_RGB
      [9..11]  raw_Blend_RGB = (1-t)*prev + t*curr (exact static HUD + smooth particles/sway!)
      [12..14] |warped_Prev - warped_Curr| (photometric ghosting detector)
      [15]     mean(|raw_Curr - raw_Prev|) (static-HUD discriminator)
      [16..18] warped_Prev_Depth, warped_Curr_Depth, signed_Depth_Diff
      [19]     bg_Cache_Depth
      [20..21] mv_t / 64.0
      [22]     |grad(mv_t)| / 16.0          (motion boundary detector!)
      [23]     |grad(warped_Curr_Depth)|    (3D silhouette boundary detector!)
      [24]     t (broadcast scalar)
      [25]     hole_w      (Niklaus Softmax Splat disocclusion hole map!)
      [26]     occ_prev    (kFlowMetaCS forward-backward + depth occlusion of Prev!)
      [27]     occ_curr    (kFlowMetaCS forward-backward + depth occlusion of Curr!)
      [28]     oob_p - oob_c (explicit screen-edge out-of-bounds cue!)
      [29]     hud_here    (destination static-HUD lock cue!)
      [30]     src_hud_p   (source-HUD ghost-pull detector in warped Prev!)
      [31]     src_hud_c   (source-HUD ghost-pull detector in warped Curr!)
    """
    B, _, H, W = curr_rgb.shape
    w_pz_eff = w_prev_z * depth_valid
    w_cz_eff = w_curr_z * depth_valid
    bg_z_eff = bg_z * depth_valid * bg_valid
    raw_blend = prev_rgb * (1.0 - t) + curr_rgb * t

    photo_diff = (w_prev_rgb - w_curr_rgb).abs()
    raw_static = (curr_rgb - prev_rgb).abs().mean(dim=1, keepdim=True)
    signed_dz = w_cz_eff - w_pz_eff

    mv_dx = (F.pad(mv_t[:, :, :, 1:], (0, 1, 0, 0), mode="replicate") - mv_t).abs().mean(dim=1, keepdim=True)
    mv_dy = (F.pad(mv_t[:, :, 1:, :], (0, 0, 0, 1), mode="replicate") - mv_t).abs().mean(dim=1, keepdim=True)
    mv_grad = ((mv_dx + mv_dy) / 16.0).clamp(0.0, 2.0)
    z_dx = (F.pad(w_cz_eff[:, :, :, 1:], (0, 1, 0, 0), mode="replicate") - w_cz_eff).abs()
    z_dy = (F.pad(w_cz_eff[:, :, 1:, :], (0, 0, 0, 1), mode="replicate") - w_cz_eff).abs()
    z_grad = (z_dx + z_dy).clamp(0.0, 1.0)

    t_ch = t.expand(B, 1, H, W)

    return torch.cat(
        [
            w_prev_rgb,                          # 0..2
            w_curr_rgb,                          # 3..5
            bg_rgb,                              # 6..8
            raw_blend,                           # 9..11
            photo_diff,                          # 12..14
            raw_static,                          # 15
            w_pz_eff,                            # 16
            w_cz_eff,                            # 17
            signed_dz,                           # 18
            bg_z_eff,                            # 19
            (mv_t / 64.0).clamp(-2.0, 2.0),      # 20..21
            mv_grad,                             # 22
            z_grad,                              # 23
            t_ch,                                # 24
            hole_w,                              # 25
            occ_prev,                            # 26
            occ_curr,                            # 27
            oob_p - oob_c,                       # 28
            hud_here,                            # 29
            src_hud_p,                           # 30
            src_hud_c,                           # 31
        ],
        dim=1,
    )


# =============================================================================
# 4. Hardware-Exact INT8 DP4a QAT Layers (`dot4add_i8packed` parity!)
# =============================================================================

class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def fake_quant_sym_int8_per_channel(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    amax = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    scale = amax / 127.0
    q = _RoundSTE.apply((w / scale).clamp(-127.0, 127.0))
    return q * scale, scale.view(-1)


class QatActInt8(nn.Module):
    """Symmetric per-tensor INT8 activation fake-quantization with EMA 99.9th-percentile scale."""

    def __init__(self, init_clip: float = 2.0):
        super().__init__()
        self.register_buffer("act_scale", torch.tensor(init_clip / 127.0, dtype=torch.float32))
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            return x
        if self.training:
            with torch.no_grad():
                flat = x.detach().abs().reshape(-1)
                stride = max(1, flat.numel() // 16384)
                cur_max = torch.quantile(flat[::stride], 0.999).clamp(min=0.1, max=16.0)
                self.act_scale.mul_(0.95).add_(0.05 * (cur_max / 127.0))
        s = self.act_scale.clamp(min=1e-5)
        q = _RoundSTE.apply((x / s).clamp(-127.0, 127.0))
        return q * s


class QatConv2d(nn.Module):
    """DP4a-aligned Conv2d (in_ch % 4 == 0, out_ch % 4 == 0) with per-channel INT8 QAT."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, padding: int = 1, dilation: int = 1):
        super().__init__()
        assert in_ch % 4 == 0, f"DP4a requires in_ch % 4 == 0, got {in_ch}"
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=padding, dilation=dilation, bias=True)
        self.in_quant = QatActInt8(init_clip=2.0)
        self.qat_enabled = False

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = enabled
        self.in_quant.qat_enabled = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled:
            xq = self.in_quant(x)
            wq, _ = fake_quant_sym_int8_per_channel(self.conv.weight)
            return F.conv2d(xq, wq, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation)
        return self.conv(x)


class Dp4aResBlock(nn.Module):
    """Residual block with ReLU6 (bounded [0, 6] -> ultra-clean INT8 quantization!)."""

    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.c1 = QatConv2d(ch, ch, k=3, stride=1, padding=dilation, dilation=dilation)
        self.c2 = QatConv2d(ch, ch, k=3, stride=1, padding=1, dilation=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu6(self.c1(x))
        h = self.c2(h)
        return F.relu6(x + h)


# =============================================================================
# 5. StatFusion-DP4a v2.0 Model (~268K params, ~23.5 GOPS @ 960x540)
# =============================================================================

class StatFusionDP4aV2(nn.Module):
    """
    Physics-Guided 3-Head Statistical FrameGen Refiner for GTX 1060 DP4a:
      Input:  32 target-aligned channels (8 x DP4a lanes)
      Trunk:  32 -> 24 (full) -> 48 (1/2) -> 64 (1/4, d=1 & d=2) -> 48 (1/2) -> 24 (full)
      Head:   FP32 1x1 conv (24 -> 11):
                - dmv_p (2): +/-16 half-res px (= +/-32 px @ 1080p) residual flow for Prev
                - dmv_c (2): +/-16 half-res px (= +/-32 px @ 1080p) residual flow for Curr
                - logits (4): residual delta on physics-prior Bayesian Softmax(w_P, w_C, w_BG, w_RAW)
                - drgb (3):  +/-0.28 PQ residual for disocclusion inpainting & high-frequency detail
    """

    def __init__(self, in_ch: int = 32):
        super().__init__()
        self.in_ch = in_ch
        self.stem = QatConv2d(in_ch, 24, k=3, stride=1, padding=1)
        self.down1 = QatConv2d(24, 48, k=3, stride=2, padding=1)
        self.enc1 = Dp4aResBlock(48, dilation=1)
        self.down2 = QatConv2d(48, 64, k=3, stride=2, padding=1)
        self.bot1 = Dp4aResBlock(64, dilation=1)
        self.bot2 = Dp4aResBlock(64, dilation=2)  # Dilated bottleneck -> ~96 px effective receptive field!

        self.up1_fuse = QatConv2d(64 + 48, 48, k=1, stride=1, padding=0)
        self.up1_conv = QatConv2d(48, 48, k=3, stride=1, padding=1)
        self.up0_fuse = QatConv2d(48 + 24, 24, k=1, stride=1, padding=0)
        self.up0_conv = QatConv2d(24, 24, k=3, stride=1, padding=1)

        # Tiny Gaussian init (NOT exact zero!) so clean gradients flow through entire trunk from Step 1!
        self.head = nn.Conv2d(24, 11, kernel_size=1, stride=1, padding=0, bias=True)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QatConv2d):
                m.set_qat(enabled)

    def predict_params(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s0 = F.relu6(self.stem(feats))
        s1 = self.enc1(F.relu6(self.down1(s0)))
        b = self.bot2(self.bot1(F.relu6(self.down2(s1))))

        u1 = F.interpolate(b, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = F.relu6(self.up1_fuse(torch.cat([u1, s1], dim=1)))
        u1 = F.relu6(self.up1_conv(u1))

        u0 = F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        u0 = F.relu6(self.up0_fuse(torch.cat([u0, s0], dim=1)))
        u0 = F.relu6(self.up0_conv(u0))

        raw = self.head(u0)
        dmv_p = 16.0 * torch.tanh(raw[:, 0:2])
        dmv_c = 16.0 * torch.tanh(raw[:, 2:4])
        logits = raw[:, 4:8]
        drgb = 0.28 * torch.tanh(raw[:, 8:11])
        return dmv_p, dmv_c, logits, drgb

    def forward_from_aligned(
        self,
        prev_rgb_pad: torch.Tensor,
        curr_rgb_pad: torch.Tensor,
        w_prev_rgb: torch.Tensor,
        w_curr_rgb: torch.Tensor,
        bg_rgb: torch.Tensor,
        curr_rgb: torch.Tensor,
        prev_rgb: torch.Tensor,
        w_prev_z: torch.Tensor,
        w_curr_z: torch.Tensor,
        bg_z: torch.Tensor,
        mv_t: torch.Tensor,
        hole_w: torch.Tensor,
        occ_prev: torch.Tensor,
        occ_curr: torch.Tensor,
        oob_p: torch.Tensor,
        oob_c: torch.Tensor,
        hud_here: torch.Tensor,
        src_hud_p: torch.Tensor,
        src_hud_c: torch.Tensor,
        t: torch.Tensor,
        depth_valid: torch.Tensor,
        bg_valid: torch.Tensor,
        halo: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """
        Run StatFusion-DP4a v2.1 using pre-aligned full-res base inputs + Dest/Source HUD physics cues!
        """
        B, _, H, W = curr_rgb.shape
        feats = assemble_32ch_features(
            w_prev_rgb, w_curr_rgb, bg_rgb, curr_rgb, prev_rgb,
            w_prev_z, w_curr_z, bg_z, mv_t, hole_w, occ_prev, occ_curr,
            oob_p, oob_c, hud_here, src_hud_p, src_hud_c, t, depth_valid, bg_valid,
        )
        dmv_p, dmv_c, d_logits, drgb = self.predict_params(feats)

        # Physics-guided base logits:
        #   - Time-weighted log-prior + kFlowMetaCS occlusion + Source-HUD ghost-pull suppression!
        #   - Destination static-HUD lock prior (+6.5 * hud_here -> crisp minimap/quest/icons!)
        #   - Hard -1e4 mask on single-sided OOB borders & invalid BG cache!
        lp_base = torch.log((1.0 - t).clamp(min=0.05)) - 2.0 * occ_prev - 3.5 * src_hud_p
        lc_base = torch.log(t.clamp(min=0.05)) - 2.0 * occ_curr - 3.5 * src_hud_c
        lbg_base = torch.full_like(hole_w, -2.5) + 1.5 * hole_w + 1.5 * torch.minimum(src_hud_p, src_hud_c)
        lraw_base = torch.full_like(hole_w, -3.0) + 6.5 * hud_here

        mask_p = ((oob_p > 0.5) & (oob_c < 0.5)).float() * (-1e4)
        mask_c = ((oob_c > 0.5) & (oob_p < 0.5)).float() * (-1e4)
        mask_bg = (1.0 - bg_valid).expand(B, 1, H, W) * (-1e4)

        logits_eff = torch.cat(
            [
                lp_base + d_logits[:, 0:1] + mask_p,
                lc_base + d_logits[:, 1:2] + mask_c,
                lbg_base + d_logits[:, 2:3] + mask_bg,
                lraw_base + d_logits[:, 3:4],
            ],
            dim=1,
        )
        weights = F.softmax(logits_eff, dim=1)  # (B, 4, H, W): [w_P, w_C, w_BG, w_RAW_BLEND]

        flow_p = t * mv_t + dmv_p
        flow_c = -(1.0 - t) * mv_t + dmv_c
        if halo > 0:
            Hp, Wp = prev_rgb_pad.shape[2], prev_rgb_pad.shape[3]
            gx, gy = _base_xy(H, W, curr_rgb.device)
            gx_p = gx.unsqueeze(0) + float(halo)
            gy_p = gy.unsqueeze(0) + float(halo)

            grid_p = torch.stack(
                [
                    ((gx_p + 0.5 + flow_p[:, 0]) / float(Wp)) * 2.0 - 1.0,
                    ((gy_p + 0.5 + flow_p[:, 1]) / float(Hp)) * 2.0 - 1.0,
                ],
                dim=-1,
            )
            grid_c = torch.stack(
                [
                    ((gx_p + 0.5 + flow_c[:, 0]) / float(Wp)) * 2.0 - 1.0,
                    ((gy_p + 0.5 + flow_c[:, 1]) / float(Hp)) * 2.0 - 1.0,
                ],
                dim=-1,
            )
            sample_p = F.grid_sample(prev_rgb_pad, grid_p, mode="bilinear", padding_mode="border", align_corners=False)
            sample_c = F.grid_sample(curr_rgb_pad, grid_c, mode="bilinear", padding_mode="border", align_corners=False)
        else:
            sample_p = warp_hlsl(prev_rgb_pad, flow_p)
            sample_c = warp_hlsl(curr_rgb_pad, flow_c)

        raw_blend = prev_rgb * (1.0 - t) + curr_rgb * t
        fused = (
            weights[:, 0:1] * sample_p
            + weights[:, 1:2] * sample_c
            + weights[:, 2:3] * bg_rgb
            + weights[:, 3:4] * raw_blend
        )
        pred = (fused + drgb).clamp(0.0, 1.5)
        return {
            "pred": pred,
            "fused": fused,
            "dmv_p": dmv_p,
            "dmv_c": dmv_c,
            "weights": weights,
            "drgb": drgb,
        }

    def forward(
        self,
        prev_rgb: torch.Tensor,
        curr_rgb: torch.Tensor,
        prev_depth: torch.Tensor,
        curr_depth: torch.Tensor,
        mv_c_to_p: torch.Tensor,
        t: torch.Tensor,
        depth_valid: torch.Tensor,
        bg_rgb: torch.Tensor,
        bg_depth: torch.Tensor,
        bg_valid: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Full-resolution convenience forward (computes Softmax Splat + kFlowMetaCS + HUD cues on-the-fly)."""
        mv_t, hole_w, _ = softmax_splat_mv_to_t(mv_c_to_p, curr_depth, t, depth_valid)
        occ_p_map, occ_c_map, _ = compute_flow_meta_occ(
            prev_rgb, curr_rgb, prev_depth, curr_depth, mv_c_to_p, depth_valid
        )
        hud_here = compute_hud_cue(prev_rgb, curr_rgb, curr_depth, mv_c_to_p, depth_valid)
        src_hud_p = warp_hlsl(hud_here, t * mv_t)
        src_hud_c = warp_hlsl(hud_here, -(1.0 - t) * mv_t)
        w_prev_rgb, oob_p = warp_hlsl_with_oob(prev_rgb, t * mv_t)
        w_curr_rgb, oob_c = warp_hlsl_with_oob(curr_rgb, -(1.0 - t) * mv_t)
        w_prev_z = warp_hlsl(prev_depth, t * mv_t)
        w_curr_z = warp_hlsl(curr_depth, -(1.0 - t) * mv_t)
        occ_prev = warp_hlsl(occ_p_map, -(1.0 - t) * mv_t)
        occ_curr = warp_hlsl(occ_c_map, t * mv_t)
        return self.forward_from_aligned(
            prev_rgb, curr_rgb, w_prev_rgb, w_curr_rgb, bg_rgb, curr_rgb, prev_rgb,
            w_prev_z, w_curr_z, bg_depth, mv_t, hole_w, occ_prev, occ_curr, oob_p, oob_c,
            hud_here, src_hud_p, src_hud_c, t, depth_valid, bg_valid, halo=0,
        )


# =============================================================================
# 6. Binary Weight Exporter for GTX 1060 HLSL SM 6.4 (`dot4add_i8packed`)
# =============================================================================

def export_statfusion_v2_bin(model: StatFusionDP4aV2, out_path: str) -> Dict[str, int]:
    """
    Export StatFusion-DP4a v2.0 into compact binary format (`SF2D` magic, v2 = 32-ch input) ready for
    direct GTX 1060 D3D12 StructuredBuffer upload + `dot4add_i8packed` inference!
    """
    qat_layers: List[Tuple[str, QatConv2d]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, QatConv2d):
            qat_layers.append((name, mod))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    total_int8 = 0
    total_fp32 = 0

    with open(out_path, "wb") as f:
        # Magic 'SF2D', version=3 (32-ch Dest+Source HUD + occlusion cues + raw_blend), num_qat_layers, head_in, head_out
        f.write(struct.pack("<4sIIII", b"SF2D", 3, len(qat_layers), model.head.in_channels, model.head.out_channels))
        for _name, ql in qat_layers:
            w = ql.conv.weight.detach().cpu().float()
            b = ql.conv.bias.detach().cpu().float()
            O, I, K, _ = w.shape
            amax = w.abs().amax(dim=(1, 2, 3)).clamp(min=1e-6)
            w_scale = (amax / 127.0).numpy().astype(np.float32)
            q_w = torch.round((w / (amax.view(O, 1, 1, 1) / 127.0)).clamp(-127.0, 127.0)).to(torch.int8)
            q_okki = q_w.permute(0, 2, 3, 1).contiguous().numpy()
            act_scale = float(ql.in_quant.act_scale.detach().cpu().item())

            f.write(struct.pack(
                "<6If",
                I, O, K,
                int(ql.conv.stride[0]), int(ql.conv.padding[0]), int(ql.conv.dilation[0]),
                act_scale,
            ))
            f.write(w_scale.tobytes())
            f.write(b.numpy().astype(np.float32).tobytes())
            f.write(q_okki.tobytes())
            total_int8 += q_okki.size

        hw = model.head.weight.detach().cpu().float().squeeze(-1).squeeze(-1).numpy().astype(np.float32)
        hb = model.head.bias.detach().cpu().float().numpy().astype(np.float32)
        f.write(hw.tobytes())
        f.write(hb.tobytes())
        total_fp32 += hw.size + hb.size

    return {
        "bytes": os.path.getsize(out_path),
        "qat_layers": len(qat_layers),
        "int8_weights": total_int8,
        "fp32_weights": total_fp32,
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
