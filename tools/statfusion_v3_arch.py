"""
StatFusion-DP4a v3.0 — True Split-Network + 3-Scale Coarse-to-Fine Flow Refinement
+ Adaptive 3x3 Sum-to-1 Signed Local Kernel + Dest/Source HUD Physics Fusion for GTX 1060 GP106.

Architecture engineered specifically for 6x Frame Generation on GTX 1060 6GB (SM 6.4 `dot4add_i8packed`):
  PART A — Shared Single-Frame Encoder (runs ONCE per NEW real GPU 0 frame; Prev pyramid reused from cache!):
    - Input: 8 single-frame channels [RGB(3), Depth(1), |dRGB/dx|(1), |dRGB/dy|(1), |gradDepth|(1), depth_valid(1)]
    - E0 (960x540):  8 -> 16 (3x3)                        -> 16 ch INT8 (~0.60 GOPS)
    - E1 (480x270): 16 -> 32 (3x3 s=2) + ResBlock(32)     -> 32 ch INT8 (~3.00 GOPS)
    - E2 (240x135): 32 -> 48 (3x3 s=2) + 2x ResBlock(48, d=1,2) -> 48 ch INT8 (~3.10 GOPS)
    - Total Encoder = ~6.7 GOPS ONCE per real frame (~0.8 ms ONCE = ~0.16 ms amortized at 6x FG!!).

  PART B — Lightweight Coarse-to-Fine Split Decoder (runs per generated subframe t in {1/6 .. 5/6}):
    - Level 2 (240x135, 32.4K px):
        Warp E2_prev & E2_curr by base splat mv_t_2 -> concat [wE2_p(48), wE2_c(48), geom2(16)] = 112 ch
        -> 3x3 (112->64) + ResBlock(64, d=2) -> Coarse flow delta dMV2_p(2), dMV2_c(2) (+/-20 px @ 1/4 = +/-160 px @ 1080p!)
        + context D2(32 ch) (~4.3 GOPS -> ~0.45 ms).
    - Level 1 (480x270, 129.6K px):
        Upsample refined Level-2 flow & RE-WARP E1_prev(32) & E1_curr(32)! (IFRNet/RIFE coarse-to-fine!)
        Concat [up(D2)(32), wE1_p(32), wE1_c(32), geom1(16)] = 112 ch
        -> 1x1 (112->40) + 3x3 (40->40) -> Refined flow delta dMV1_p(2), dMV1_c(2) (+/-8 px @ 1/2 = +/-32 px @ 1080p!)
        + context D1(24 ch) (~2.45 GOPS -> ~0.28 ms).
    - Level 0 (960x540, 518.4K px):
        Upsample refined Level-1 flow & RE-WARP E0_prev(16), E0_curr(16), prev_rgb(3), curr_rgb(3)!
        Concat [up(D1)(24), wE0_p(16), wE0_c(16), w_prev_rgb(3), w_curr_rgb(3), bg_rgb(3), raw_blend(3), geom0(12)] = 80 ch
        -> 1x1 (80->24) + 3x3 (24->24) (~3.68 GOPS -> ~0.42 ms).
    - Final FP32 Physics Head (1x1, 24 -> 20 channels = 5 x float4):
        - dMV0_p(2), dMV0_c(2): fine sub-pixel tweak (+/-4 px @ 960x540 = +/-8 px @ 1080p)
        - logits(4): residual delta on physics-prior Bayesian Softmax(w_P, w_C, w_BG, w_RAW_BLEND)
        - kernel_3x3(9): Adaptive Sum-to-1 Signed 3x3 Local Filter (Niklaus PhD — sharpens hair/wires/weapons & inpaints holes!)
        - dRGB(3): +/-0.24 PQ residual for fine disocclusion color completion
    - Total Per-Subframe Decoder = ~10.6 GOPS (~1.15 ms per subframe on GTX 1060 DP4a — 2.4x FASTER than v2.1!).

  All 16 quantized layers have in_ch % 4 == 0 and out_ch % 4 == 0 for 1:1 HLSL SM 6.4 `dot4add_i8packed()`.
"""

from __future__ import annotations

import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from statfusion_v2_arch import (
    Dp4aResBlock,
    QatConv2d,
    _base_xy,
    compute_flow_meta_occ,
    compute_hud_cue,
    softmax_splat_mv_to_t,
    warp_hlsl,
    warp_hlsl_with_oob,
)


# =============================================================================
# 1. Single-Frame Shared Encoder (Runs ONCE per new real frame!)
# =============================================================================

def build_single_frame_input(
    rgb: torch.Tensor,
    depth: torch.Tensor,
    depth_valid: torch.Tensor,
) -> torch.Tensor:
    """
    Build 8-channel single-frame input (8 % 4 == 0 -> 2 DP4a lanes) using ONLY current frame!
    This allows caching the encoded pyramid so each real frame is encoded ONCE (never twice!).
      [0..2] rgb
      [3]    depth * depth_valid
      [4]    |d(rgb)/dx| mean
      [5]    |d(rgb)/dy| mean
      [6]    |grad(depth)| * depth_valid
      [7]    depth_valid
    """
    B, _, H, W = rgb.shape
    z_eff = depth * depth_valid
    rx = (F.pad(rgb[:, :, :, 1:], (0, 1, 0, 0), mode="replicate") - rgb).abs().mean(dim=1, keepdim=True)
    ry = (F.pad(rgb[:, :, 1:, :], (0, 0, 0, 1), mode="replicate") - rgb).abs().mean(dim=1, keepdim=True)
    zx = (F.pad(z_eff[:, :, :, 1:], (0, 1, 0, 0), mode="replicate") - z_eff).abs()
    zy = (F.pad(z_eff[:, :, 1:, :], (0, 0, 0, 1), mode="replicate") - z_eff).abs()
    zg = (zx + zy).clamp(0.0, 1.0)
    dv = depth_valid.expand(B, 1, H, W)
    return torch.cat([rgb, z_eff, rx, ry, zg, dv], dim=1)


class SharedFrameEncoder(nn.Module):
    """Encodes a single real frame into a 3-scale INT8 DP4a feature pyramid (E0: 16, E1: 32, E2: 48)."""

    def __init__(self):
        super().__init__()
        self.e0 = QatConv2d(8, 16, k=3, stride=1, padding=1)
        self.d1 = QatConv2d(16, 32, k=3, stride=2, padding=1)
        self.r1 = Dp4aResBlock(32, dilation=1)
        self.d2 = QatConv2d(32, 48, k=3, stride=2, padding=1)
        self.r2a = Dp4aResBlock(48, dilation=1)
        self.r2b = Dp4aResBlock(48, dilation=2)

    def forward(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        depth_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = build_single_frame_input(rgb, depth, depth_valid)
        e0 = F.relu6(self.e0(x))
        e1 = self.r1(F.relu6(self.d1(e0)))
        e2 = self.r2b(self.r2a(F.relu6(self.d2(e1))))
        return e0, e1, e2


# =============================================================================
# 2. Adaptive 3x3 Sum-to-1 Signed Local Filter (Niklaus PhD Adaptive Gather)
# =============================================================================

def apply_adaptive_3x3_kernel(img: torch.Tensor, k_logits: torch.Tensor) -> torch.Tensor:
    """
    Apply per-pixel sum-to-1 signed 3x3 local filter `k_logits` (B, 9, H, W) onto `img` (B, 3, H, W).
    Parameterization:
      raw = 0.45 * tanh(k_logits)
      k = delta_center + raw - mean(raw)    =>  sum(k) == 1.0 identically!
    Can BOTH sharpen thin diagonal hair/wire/weapon edges (negative surround taps)
    AND smoothly inpaint/reconstruct disocclusion seams (positive surround taps) with ZERO brightness shift!
    """
    B, C, H, W = img.shape
    delta = 0.45 * torch.tanh(k_logits)
    delta = delta - delta.mean(dim=1, keepdim=True)
    # Add 1.0 at center tap (index 4 of 3x3 row-major)
    center = torch.zeros_like(delta)
    center[:, 4:5] = 1.0
    weights = center + delta  # (B, 9, H, W), exact sum = 1.0!

    # Extract 3x3 local patches via F.unfold -> (B, C*9, H*W)
    padded = F.pad(img, (1, 1, 1, 1), mode="replicate")
    patches = F.unfold(padded, kernel_size=3)  # (B, C*9, H*W)
    patches = patches.view(B, C, 9, H, W)
    out = (patches * weights.unsqueeze(1)).sum(dim=2)
    return out


# =============================================================================
# 3. Halo-Aware Feature/Image Warping Helper (Zero Crop-Border Clamping!)
# =============================================================================

def _warp_with_optional_halo(
    src_pad: torch.Tensor,
    flow_px: torch.Tensor,
    halo_at_scale: int,
) -> torch.Tensor:
    """
    Warp `src_pad` of shape (B, C, H + 2*halo, W + 2*halo) using `flow_px` of shape (B, 2, H, W).
    When halo_at_scale == 0 (full-res inference), delegates directly to exact `warp_hlsl()`.
    """
    if halo_at_scale <= 0:
        return warp_hlsl(src_pad, flow_px)
    B, _, H, W = flow_px.shape
    Hp, Wp = src_pad.shape[2], src_pad.shape[3]
    gx, gy = _base_xy(H, W, flow_px.device)
    gx_p = gx.unsqueeze(0) + float(halo_at_scale)
    gy_p = gy.unsqueeze(0) + float(halo_at_scale)
    sx = ((gx_p + 0.5 + flow_px[:, 0]) / float(Wp)) * 2.0 - 1.0
    sy = ((gy_p + 0.5 + flow_px[:, 1]) / float(Hp)) * 2.0 - 1.0
    grid = torch.stack([sx, sy], dim=-1)
    return F.grid_sample(src_pad, grid, mode="bilinear", padding_mode="border", align_corners=False)


# =============================================================================
# 4. StatFusion-DP4a v3.0 Full Split-Network Coarse-to-Fine Model
# =============================================================================

class StatFusionDP4aV3(nn.Module):
    """
    True Split-Network Architecture:
      1. `encode_frame(rgb, depth, depth_valid)` -> (E0, E1, E2)   [runs 1x per real GPU 0 frame!]
      2. `decode_subframe(pyr_prev, pyr_curr, ...)` -> pred        [runs per t in {1/6..5/6}!]
    """

    def __init__(self):
        super().__init__()
        self.encoder = SharedFrameEncoder()

        # --- Level 2 Decoder (240x135 — Coarse Flow +/-160px @ 1080p + Context) ---
        # Input: wE2_p(48) + wE2_c(48) + geom(16) = 112 ch (28 x DP4a)
        self.dec2_in = QatConv2d(112, 64, k=3, stride=1, padding=1)
        self.dec2_res = Dp4aResBlock(64, dilation=2)
        self.dec2_ctx = QatConv2d(64, 32, k=1, stride=1, padding=0)
        self.flow2_head = nn.Conv2d(64, 4, kernel_size=1, stride=1, padding=0, bias=True)

        # --- Level 1 Decoder (480x270 — Medium Flow +/-32px @ 1080p after Feature Re-Warp!) ---
        # Input: up(D2)(32) + wE1_p(32) + wE1_c(32) + geom(16) = 112 ch (28 x DP4a)
        self.dec1_fuse = QatConv2d(112, 40, k=1, stride=1, padding=0)
        self.dec1_conv = QatConv2d(40, 40, k=3, stride=1, padding=1)
        self.dec1_ctx = QatConv2d(40, 24, k=1, stride=1, padding=0)
        self.flow1_head = nn.Conv2d(40, 4, kernel_size=1, stride=1, padding=0, bias=True)

        # --- Level 0 Decoder (960x540 — Fine Sub-Pixel Flow + Bayesian Softmax + Adaptive 3x3 + dRGB!) ---
        # Input: up(D1)(24) + wE0_p(16) + wE0_c(16) + w_prev_rgb(3) + w_curr_rgb(3) + bg_rgb(3) + raw_blend(3) + geom(12) = 80 ch (20 x DP4a)
        self.dec0_fuse = QatConv2d(80, 24, k=1, stride=1, padding=0)
        self.dec0_conv = QatConv2d(24, 24, k=3, stride=1, padding=1)
        # FP32 physics head: dMV0_p(2), dMV0_c(2), logits(4), kernel_3x3(9), dRGB(3) = 20 ch (5 x float4)
        self.head = nn.Conv2d(24, 20, kernel_size=1, stride=1, padding=0, bias=True)

        # Clean small Gaussian init on FP32 heads so Epoch 0 matches physics prior while gradients flow immediately!
        for hd in (self.flow2_head, self.flow1_head, self.head):
            nn.init.normal_(hd.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(hd.bias)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QatConv2d):
                m.set_qat(enabled)

    def encode_frame(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        depth_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encoder(rgb, depth, depth_valid)

    def decode_subframe(
        self,
        pyr_prev: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        pyr_curr: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        prev_rgb_pad: torch.Tensor,
        curr_rgb_pad: torch.Tensor,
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
        Run the lightweight 3-scale Coarse-to-Fine Split Decoder at target time `t`.
        `pyr_prev` and `pyr_curr` are (E0, E1, E2) encoded from `(prev_rgb_pad, prev_z_pad)` and `(curr_rgb_pad, curr_z_pad)`.
        """
        e0_p, e1_p, e2_p = pyr_prev
        e0_c, e1_c, e2_c = pyr_curr
        B, _, H, W = curr_rgb.shape
        H1, W1 = H // 2, W // 2
        H2, W2 = H // 4, W // 4

        w_pz_eff = w_prev_z * depth_valid
        w_cz_eff = w_curr_z * depth_valid
        bg_z_eff = bg_z * depth_valid * bg_valid
        raw_static = (curr_rgb - prev_rgb).abs().mean(dim=1, keepdim=True)
        signed_dz = w_cz_eff - w_pz_eff
        t_ch0 = t.expand(B, 1, H, W)
        oob_diff = oob_p - oob_c

        # Build shared 16-channel geometric/occlusion bundle at full 960x540, then downsample to 1/2 and 1/4
        geom0_16 = torch.cat(
            [
                (mv_t / 64.0).clamp(-2.0, 2.0),  # 0..1
                w_pz_eff,                        # 2
                w_cz_eff,                        # 3
                signed_dz,                       # 4
                bg_z_eff,                        # 5
                hole_w,                          # 6
                occ_prev,                        # 7
                occ_curr,                        # 8
                oob_diff,                        # 9
                hud_here,                        # 10
                src_hud_p,                       # 11
                src_hud_c,                       # 12
                raw_static,                      # 13
                t_ch0,                           # 14
                depth_valid.expand(B, 1, H, W),  # 15
            ],
            dim=1,
        )
        geom1_16 = F.interpolate(geom0_16, size=(H1, W1), mode="bilinear", align_corners=False)
        geom2_16 = F.interpolate(geom0_16, size=(H2, W2), mode="bilinear", align_corners=False)

        # Base flows at scale 2 (240x135)
        mv_t_2 = F.interpolate(mv_t, size=(H2, W2), mode="bilinear", align_corners=False) * 0.25
        flow_p_2_base = t * mv_t_2
        flow_c_2_base = -(1.0 - t) * mv_t_2

        # --- LEVEL 2 (240x135): Warp E2 features + Predict Coarse Residual Flow! ---
        w_e2_p = _warp_with_optional_halo(e2_p, flow_p_2_base, halo // 4)
        w_e2_c = _warp_with_optional_halo(e2_c, flow_c_2_base, halo // 4)
        x2 = torch.cat([w_e2_p, w_e2_c, geom2_16], dim=1)  # (B, 112, H/4, W/4)
        h2 = self.dec2_res(F.relu6(self.dec2_in(x2)))
        d2 = F.relu6(self.dec2_ctx(h2))                    # (B, 32, H/4, W/4)
        raw_f2 = self.flow2_head(h2)
        dmv2_p = 20.0 * torch.tanh(raw_f2[:, 0:2])         # +/-20 px @ 1/4 = +/-160 px @ 1080p!
        dmv2_c = 20.0 * torch.tanh(raw_f2[:, 2:4])

        # Refined flow passed down to Level 1 (480x270)
        flow_p_1_in = F.interpolate(flow_p_2_base + dmv2_p, size=(H1, W1), mode="bilinear", align_corners=False) * 2.0
        flow_c_1_in = F.interpolate(flow_c_2_base + dmv2_c, size=(H1, W1), mode="bilinear", align_corners=False) * 2.0

        # --- LEVEL 1 (480x270): RE-WARP E1 features using Coarse Flow + Refine! ---
        w_e1_p = _warp_with_optional_halo(e1_p, flow_p_1_in, halo // 2)
        w_e1_c = _warp_with_optional_halo(e1_c, flow_c_1_in, halo // 2)
        u1 = F.interpolate(d2, size=(H1, W1), mode="bilinear", align_corners=False)
        x1 = torch.cat([u1, w_e1_p, w_e1_c, geom1_16], dim=1)  # (B, 112, H/2, W/2)
        h1 = F.relu6(self.dec1_conv(F.relu6(self.dec1_fuse(x1))))
        d1 = F.relu6(self.dec1_ctx(h1))                        # (B, 24, H/2, W/2)
        raw_f1 = self.flow1_head(h1)
        dmv1_p = 8.0 * torch.tanh(raw_f1[:, 0:2])              # +/-8 px @ 1/2 = +/-32 px @ 1080p!
        dmv1_c = 8.0 * torch.tanh(raw_f1[:, 2:4])

        # Refined flow passed down to Level 0 (960x540)
        flow_p_0_in = F.interpolate(flow_p_1_in + dmv1_p, size=(H, W), mode="bilinear", align_corners=False) * 2.0
        flow_c_0_in = F.interpolate(flow_c_1_in + dmv1_c, size=(H, W), mode="bilinear", align_corners=False) * 2.0

        # --- LEVEL 0 (960x540): RE-WARP E0 + RGB using Refined Flow + Final Physics Head! ---
        w_e0_p = _warp_with_optional_halo(e0_p, flow_p_0_in, halo)
        w_e0_c = _warp_with_optional_halo(e0_c, flow_c_0_in, halo)
        w_rgb_p_in = _warp_with_optional_halo(prev_rgb_pad, flow_p_0_in, halo)
        w_rgb_c_in = _warp_with_optional_halo(curr_rgb_pad, flow_c_0_in, halo)
        raw_blend = prev_rgb * (1.0 - t) + curr_rgb * t
        u0 = F.interpolate(d1, size=(H, W), mode="bilinear", align_corners=False)

        # Compact 12-channel geom0 bundle -> total 24 + 16 + 16 + 3 + 3 + 3 + 3 + 12 = 80 ch (20 x DP4a!)
        geom0_12 = torch.cat(
            [
                (w_rgb_p_in - w_rgb_c_in).abs().mean(dim=1, keepdim=True),  # refined photometric error!
                signed_dz,
                hole_w,
                occ_prev,
                occ_curr,
                oob_diff,
                hud_here,
                src_hud_p,
                src_hud_c,
                raw_static,
                t_ch0,
                w_cz_eff,
            ],
            dim=1,
        )
        x0 = torch.cat([u0, w_e0_p, w_e0_c, w_rgb_p_in, w_rgb_c_in, bg_rgb, raw_blend, geom0_12], dim=1)  # (B, 80, H, W)
        h0 = F.relu6(self.dec0_conv(F.relu6(self.dec0_fuse(x0))))  # (B, 24, H, W)

        # Final FP32 20-channel Physics Head
        raw0 = self.head(h0)
        dmv0_p = 4.0 * torch.tanh(raw0[:, 0:2])   # fine sub-pixel tweak (+/-8 px @ 1080p)
        dmv0_c = 4.0 * torch.tanh(raw0[:, 2:4])
        d_logits = raw0[:, 4:8]
        k_logits = raw0[:, 8:17]                  # 9-tap Adaptive Sum-to-1 Signed 3x3 Local Kernel!
        drgb = 0.24 * torch.tanh(raw0[:, 17:20])

        # Exact final flow (coarse + medium + fine!)
        flow_p_final = flow_p_0_in + dmv0_p
        flow_c_final = flow_c_0_in + dmv0_c
        sample_p = _warp_with_optional_halo(prev_rgb_pad, flow_p_final, halo)
        sample_c = _warp_with_optional_halo(curr_rgb_pad, flow_c_final, halo)

        # Physics-guided Bayesian Softmax fusion (with Dest+Source HUD & OOB priors!)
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
        weights = F.softmax(logits_eff, dim=1)  # [w_P, w_C, w_BG, w_RAW_BLEND]

        fused = (
            weights[:, 0:1] * sample_p
            + weights[:, 1:2] * sample_c
            + weights[:, 2:3] * bg_rgb
            + weights[:, 3:4] * raw_blend
        )

        # Adaptive 3x3 Sum-to-1 Signed Local Filter (sharpens hair/wires/weapons & heals disocclusion seams!)
        filtered = apply_adaptive_3x3_kernel(fused, k_logits)
        pred = (filtered + drgb).clamp(0.0, 1.5)

        return {
            "pred": pred,
            "fused": fused,
            "filtered": filtered,
            "dmv2_p": dmv2_p,
            "dmv2_c": dmv2_c,
            "dmv1_p": dmv1_p,
            "dmv1_c": dmv1_c,
            "dmv0_p": dmv0_p,
            "dmv0_c": dmv0_c,
            "flow_p": flow_p_final,
            "flow_c": flow_c_final,
            "weights": weights,
            "drgb": drgb,
            "k_logits": k_logits,
        }


# =============================================================================
# 5. Differentiable PQ -> sRGB VGG-16 Perceptual Loss (0.00 ms at Runtime!)
# =============================================================================

def pq_to_srgb_diff(pq: torch.Tensor) -> torch.Tensor:
    """
    Differentiable ST.2084 PQ -> Reinhard tonemap -> sRGB [0, 1] transform so frozen ImageNet
    VGG-16 sees accurate human-perceptual display contrast & gamma (never washed-out raw PQ!).
    """
    x = pq.clamp(1e-5, 1.0)
    m1 = 2610.0 / 16384.0
    m2 = (2523.0 / 4096.0) * 128.0
    c1 = 3424.0 / 4096.0
    c2 = (2413.0 / 4096.0) * 32.0
    c3 = (2392.0 / 4096.0) * 32.0
    xp = torch.pow(x, 1.0 / m2)
    num = (xp - c1).clamp(min=0.0)
    den = (c2 - c3 * xp).clamp(min=1e-4)
    lin_nits = torch.pow(num / den, 1.0 / m1) * 10000.0
    # Exposure-matched Reinhard at 250-nit paper white -> sRGB gamma
    rel = (lin_nits / 250.0).clamp(min=0.0)
    tm = rel / (1.0 + rel)
    return torch.pow(tm.clamp(min=1e-5), 1.0 / 2.2)


class VggPerceptualLoss(nn.Module):
    """Frozen multi-scale VGG-16 perceptual loss (relu1_2, relu2_2, relu3_3) on perceptual sRGB."""

    def __init__(self):
        super().__init__()
        import torchvision.models as models

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        self.s1 = nn.Sequential(*list(vgg[:4])).eval()    # relu1_2 (high-freq edges, hair, wires)
        self.s2 = nn.Sequential(*list(vgg[4:9])).eval()   # relu2_2 (textures, reflections, faces)
        self.s3 = nn.Sequential(*list(vgg[9:16])).eval()  # relu3_3 (semantic object structure, limbs)
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm(self, img_pq: torch.Tensor, is_pq: bool = True) -> torch.Tensor:
        srgb = pq_to_srgb_diff(img_pq) if is_pq else img_pq.clamp(0.0, 1.0)
        return (srgb - self.mean) / self.std

    def forward(self, pred: torch.Tensor, gt: torch.Tensor, is_pq: bool = True) -> torch.Tensor:
        xp = self._norm(pred, is_pq=is_pq)
        with torch.no_grad():
            xg = self._norm(gt, is_pq=is_pq)
            g1 = self.s1(xg)
            g2 = self.s2(g1)
            g3 = self.s3(g2)
        p1 = self.s1(xp)
        p2 = self.s2(p1)
        p3 = self.s3(p2)
        return 0.25 * F.l1_loss(p1, g1) + 0.35 * F.l1_loss(p2, g2) + 0.40 * F.l1_loss(p3, g3)


# =============================================================================
# 6. Binary Exporter (`SF3D` magic) for GTX 1060 HLSL SM 6.4 (`dot4add_i8packed`)
# =============================================================================

def export_statfusion_v3_bin(model: StatFusionDP4aV3, out_path: str) -> Dict[str, int]:
    """
    Export StatFusion-DP4a v3.0 Split-Network into compact binary (`SF3D` magic, v1):
      - All 16 QatConv2d layers (Encoder 0..8 + Decoder 9..15) in NHWC-friendly [O, K, K, I] INT8 order
      - All 3 FP32 physics heads (`flow2_head` [4x64], `flow1_head` [4x40], `head` [20x24])
    """
    enc_layers = [(n, m) for n, m in model.encoder.named_modules() if isinstance(m, QatConv2d)]
    dec_layers = [
        (n, m) for n, m in model.named_modules()
        if isinstance(m, QatConv2d) and not n.startswith("encoder.")
    ]
    all_qat = enc_layers + dec_layers

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    total_int8 = 0
    total_fp32 = 0

    with open(out_path, "wb") as f:
        # Magic 'SF3D', version=1, num_enc_qat, num_dec_qat, num_fp32_heads=3
        f.write(struct.pack("<4sIIII", b"SF3D", 1, len(enc_layers), len(dec_layers), 3))
        for _name, ql in all_qat:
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

        for hd in (model.flow2_head, model.flow1_head, model.head):
            hw = hd.weight.detach().cpu().float().squeeze(-1).squeeze(-1).numpy().astype(np.float32)
            hb = hd.bias.detach().cpu().float().numpy().astype(np.float32)
            f.write(struct.pack("<II", hd.in_channels, hd.out_channels))
            f.write(hw.tobytes())
            f.write(hb.tobytes())
            total_fp32 += hw.size + hb.size

    return {
        "bytes": os.path.getsize(out_path),
        "enc_qat_layers": len(enc_layers),
        "dec_qat_layers": len(dec_layers),
        "int8_weights": total_int8,
        "fp32_weights": total_fp32,
    }
