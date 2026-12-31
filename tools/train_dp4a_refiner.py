#!/usr/bin/env python3
"""
MGPU-Refiner-DP4a QAT Trainer & Binary Exporter (v0.9.0)
Trains a 58,176-param 3-scale Residual U-Net specifically for Disocclusion Inpainting &
Fine-Edge / Hair De-blocking on GTX 1060 GP106 INT8 DP4a (HLSL SM 6.4 dot4add_i8packed).
Exports calibrated per-channel INT8 weights + scales -> mgpu_refiner_dp4a.bin (~62 KB).
"""
import math
import os
import struct
import time
import zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LEAKY = 0.125
MAX_DELTA = 0.35
IN_SCALE = 1.0 / 127.0


class FakeQuantAct(nn.Module):
    """Symmetric per-tensor INT8 activation quantization with calibrated EMA scale (STE)."""
    def __init__(self, init_max=2.0):
        super().__init__()
        self.register_buffer("amax", torch.tensor(float(init_max)))

    @property
    def scale(self) -> float:
        return max(float(self.amax.item()), 1e-4) / 127.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                cur = float(x.detach().abs().quantile(0.999).clamp(min=0.25, max=16.0).item())
                self.amax.mul_(0.95).add_(0.05 * cur)
        s = self.amax.clamp(min=1e-4) / 127.0
        q = (x / s).round().clamp(-127.0, 127.0)
        dq = q * s
        return x + (dq - x).detach()


class QConv2d(nn.Module):
    """Per-output-channel symmetric INT8 weight QAT Conv2d (matches HLSL dot4add_i8packed 1:1)."""
    def __init__(self, in_c, out_c, k=3, stride=1, pad=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=stride, padding=pad, bias=True)
        nn.init.kaiming_normal_(self.conv.weight, a=LEAKY, nonlinearity="leaky_relu")
        nn.init.zeros_(self.conv.bias)

    def quant_weights(self):
        w = self.conv.weight
        w_amax = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
        w_scale = w_amax / 127.0
        w_q = (w / w_scale).round().clamp(-127.0, 127.0)
        return w_q, w_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.conv.weight
        w_q, w_scale = self.quant_weights()
        w_dq = w_q * w_scale
        w_ste = w + (w_dq - w).detach()
        return F.conv2d(x, w_ste, self.conv.bias, stride=self.conv.stride, padding=self.conv.padding)


class MgpuRefinerDP4a(nn.Module):
    """Exact 1:1 mirror of src/shaders/dp4a_*.hlsl (58,176 INT8 weights, fits 100% in GP106 L2!)."""
    def __init__(self):
        super().__init__()
        self.l0 = QConv2d(16, 16, 3, stride=1, pad=1)
        self.a0 = FakeQuantAct(2.0)
        self.l1 = QConv2d(16, 32, 3, stride=2, pad=1)
        self.a1 = FakeQuantAct(2.0)
        self.l2 = QConv2d(32, 32, 3, stride=1, pad=1)
        self.a2 = FakeQuantAct(2.0)
        self.l3 = QConv2d(32, 48, 3, stride=2, pad=1)
        self.a3 = FakeQuantAct(2.0)
        self.l4 = QConv2d(48, 32, 3, stride=1, pad=1)
        self.a4 = FakeQuantAct(2.0)
        self.l5 = QConv2d(64, 32, 1, stride=1, pad=0)
        self.a5 = FakeQuantAct(2.0)
        self.l6 = QConv2d(32, 32, 3, stride=1, pad=1)
        self.a6 = FakeQuantAct(2.0)
        self.l7 = QConv2d(48, 16, 1, stride=1, pad=0)
        self.a7 = FakeQuantAct(2.0)
        self.l8 = QConv2d(16, 16, 3, stride=1, pad=1)
        self.a8 = FakeQuantAct(2.0)
        self.head = QConv2d(16, 4, 1, stride=1, pad=0)
        # Initialize head with active alpha (~0.82) and tiny delta so gradients flow strongly from step 1!
        nn.init.normal_(self.head.conv.weight, std=0.05)
        nn.init.zeros_(self.head.conv.bias)
        self.head.conv.bias.data[3] = 1.5

    def forward(self, x):
        # x is already quantized to INT8 [-127..127] * (1/127) matching dp4a_extract.hlsl!
        x = (x * 127.0).round().clamp(-127.0, 127.0) / 127.0
        f0 = self.a0(F.leaky_relu(self.l0(x), LEAKY))
        f1 = self.a1(F.leaky_relu(self.l1(f0), LEAKY))
        f2 = self.a2(F.leaky_relu(self.l2(f1) + f1, LEAKY))
        f3 = self.a3(F.leaky_relu(self.l3(f2), LEAKY))
        f4 = self.a4(F.leaky_relu(self.l4(f3), LEAKY))
        u1 = F.interpolate(f4, size=f2.shape[-2:], mode="nearest")
        f5 = self.a5(F.leaky_relu(self.l5(torch.cat([u1, f2], dim=1)), LEAKY))
        f6 = self.a6(F.leaky_relu(self.l6(f5) + f5, LEAKY))
        u0 = F.interpolate(f6, size=f0.shape[-2:], mode="nearest")
        f7 = self.a7(F.leaky_relu(self.l7(torch.cat([u0, f0], dim=1)), LEAKY))
        f8 = self.a8(F.leaky_relu(self.l8(f7) + f7, LEAKY))
        raw = self.head(f8)
        d_rgb = torch.tanh(raw[:, :3]) * MAX_DELTA
        alpha = torch.sigmoid(raw[:, 3:4])
        return d_rgb, alpha


def to_perc(c: torch.Tensor) -> torch.Tensor:
    lum = 0.299 * c[:, 0:1] + 0.587 * c[:, 1:2] + 0.114 * c[:, 2:3]
    return c / (1.0 + lum)


def make_synthetic_batch(B: int, H: int = 96, W: int = 96, device="cpu"):
    """
    Procedurally generates realistic game-frame disocclusion, fine hair/edge, blocky-warp,
    ghost-seam, temporal-cache, and static-HUD training triplets in exact dp4a_extract.hlsl format!
    """
    yy = torch.linspace(-1.0, 1.0, H, device=device).view(1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, 1, W)

    # 1. Rich Cyberpunk-like procedural background (neon gradients + architecture stripes + bokeh highlights)
    freq1 = torch.empty(B, 1, 1, 1, device=device).uniform_(2.5, 10.0)
    freq2 = torch.empty(B, 1, 1, 1, device=device).uniform_(4.0, 16.0)
    ang = torch.empty(B, 1, 1, 1, device=device).uniform_(0.0, math.pi)
    u_rot = xx * torch.cos(ang) + yy * torch.sin(ang)
    v_rot = -xx * torch.sin(ang) + yy * torch.cos(ang)

    c1 = torch.empty(B, 3, 1, 1, device=device).uniform_(0.04, 0.85)
    c2 = torch.empty(B, 3, 1, 1, device=device).uniform_(0.05, 0.95)
    c3 = torch.empty(B, 3, 1, 1, device=device).uniform_(0.10, 1.00)
    pat1 = 0.5 + 0.5 * torch.sin(u_rot * freq1 + torch.empty(B, 1, 1, 1, device=device).uniform_(0, 6.28))
    pat2 = (torch.sin(v_rot * freq2) > 0.35).float()
    bg_gt = (c1 * (1.0 - pat1) + c2 * pat1 * 0.8 + c3 * pat2 * 0.25).clamp(0.0, 1.0)
    # Add occasional bright neon rectangular sign on background
    sx0 = torch.empty(B, 1, 1, 1, device=device).uniform_(-0.8, 0.2)
    sy0 = torch.empty(B, 1, 1, 1, device=device).uniform_(-0.8, 0.2)
    sign_m = ((xx > sx0) & (xx < sx0 + 0.45) & (yy > sy0) & (yy < sy0 + 0.28)).float()
    sign_c = torch.empty(B, 3, 1, 1, device=device).uniform_(0.5, 1.0)
    bg_gt = (bg_gt * (1.0 - 0.65 * sign_m) + sign_c * (0.65 * sign_m)).clamp(0.0, 1.0)
    z_bg = torch.empty(B, 1, 1, 1, device=device).uniform_(0.08, 0.32).expand(B, 1, H, W)

    # 2. Foreground object with BOTH smooth silhouette AND fine hair/strand fringe!
    cx = torch.empty(B, 1, 1, 1, device=device).uniform_(-0.45, 0.45)
    cy = torch.empty(B, 1, 1, 1, device=device).uniform_(-0.45, 0.45)
    rx = torch.empty(B, 1, 1, 1, device=device).uniform_(0.18, 0.45)
    ry = torch.empty(B, 1, 1, 1, device=device).uniform_(0.22, 0.52)
    dx = (xx - cx) / rx
    dy = (yy - cy) / ry
    r = torch.sqrt(dx * dx + dy * dy + 1e-6)
    theta = torch.atan2(dy, dx)
    # Fine hair-strand serration along boundary (high-frequency angular ripple!)
    hair_freq = torch.empty(B, 1, 1, 1, device=device).uniform_(14.0, 34.0)
    hair_amp = torch.empty(B, 1, 1, 1, device=device).uniform_(0.04, 0.16)
    fg_mask = torch.sigmoid((1.0 + hair_amp * torch.sin(theta * hair_freq) - r) * 28.0)

    fg_c1 = torch.empty(B, 3, 1, 1, device=device).uniform_(0.02, 0.75)
    fg_c2 = torch.empty(B, 3, 1, 1, device=device).uniform_(0.05, 0.90)
    fg_tex = 0.5 + 0.5 * torch.sin(xx * 22.0 + yy * 18.0)
    fg_col = (fg_c1 * (1.0 - 0.35 * fg_tex) + fg_c2 * (0.35 * fg_tex)).clamp(0.0, 1.0)
    z_fg = torch.empty(B, 1, 1, 1, device=device).uniform_(0.50, 0.85).expand(B, 1, H, W)

    gt_rgb = bg_gt * (1.0 - fg_mask) + fg_col * fg_mask
    z_gt = z_bg * (1.0 - fg_mask) + z_fg * fg_mask

    # 3. Motion vectors (camera pan + independent foreground object shift)
    mv_bg_x = torch.empty(B, 1, 1, 1, device=device).uniform_(-18.0, 18.0)
    mv_bg_y = torch.empty(B, 1, 1, 1, device=device).uniform_(-10.0, 10.0)
    mv_fg_x = mv_bg_x + torch.empty(B, 1, 1, 1, device=device).uniform_(-14.0, 14.0)
    mv_fg_y = mv_bg_y + torch.empty(B, 1, 1, 1, device=device).uniform_(-8.0, 8.0)
    mv_x = mv_bg_x * (1.0 - fg_mask) + mv_fg_x * fg_mask
    mv_y = mv_bg_y * (1.0 - fg_mask) + mv_fg_y * fg_mask

    # 4. Simulate realistic FrameGen artifacts in `synth_rgb`:
    #    (a) Disocclusion band behind moving foreground edge
    shift_x = (-mv_fg_x + mv_bg_x) / (W * 2.0)  # relative fg-vs-bg shift in [-1,1] coords
    shift_y = (-mv_fg_y + mv_bg_y) / (H * 2.0)
    gx_base = xx.expand(B, 1, H, W)
    gy_base = yy.expand(B, 1, H, W)
    grid_prev = torch.stack([(gx_base + shift_x).squeeze(1), (gy_base + shift_y).squeeze(1)], dim=-1)
    fg_prev = F.grid_sample(fg_mask, grid_prev, mode="bilinear", padding_mode="border", align_corners=False)
    grid_curr = torch.stack([(gx_base - shift_x).squeeze(1), (gy_base - shift_y).squeeze(1)], dim=-1)
    fg_curr = F.grid_sample(fg_mask, grid_curr, mode="bilinear", padding_mode="border", align_corners=False)

    occ_p = (fg_prev * (1.0 - fg_mask)).clamp(0.0, 1.0)
    occ_c = (fg_curr * (1.0 - fg_mask)).clamp(0.0, 1.0)
    # Edge band around silhouette (where 4x4 blockiness & fine hair tearing happen!)
    edge_sil = (F.max_pool2d(fg_mask, 3, 1, 1) - F.avg_pool2d(fg_mask, 3, 1, 1)).abs().clamp(0.0, 1.0) * 3.5
    edge_sil = edge_sil.clamp(0.0, 1.0)
    hole = (0.75 * torch.maximum(occ_p, occ_c) + 0.45 * edge_sil).clamp(0.0, 1.0)

    #    (b) Synthesize realistic FrameGen artifacts matching real Cyberpunk/game screenshots:
    #        - 4x4 blocky quantization on silhouette/hair edges
    #        - foreground color smear / ghost bleed into disocclusion hole
    #        - dark/bright speckle & subtle warp offset
    gt_blocky2 = F.interpolate(F.avg_pool2d(gt_rgb, 2, 2), size=(H, W), mode="nearest")
    gt_blocky4 = F.interpolate(F.avg_pool2d(gt_rgb, 4, 4), size=(H, W), mode="nearest")
    use_b4 = (torch.rand(B, 1, 1, 1, device=device) < 0.5).float()
    gt_blocky = gt_blocky2 * (1.0 - use_b4) + gt_blocky4 * use_b4
    grid_bad = torch.stack([
        (gx_base + shift_x * 0.85).squeeze(1),
        (gy_base + shift_y * 0.85).squeeze(1)
    ], dim=-1)
    smear_col = F.grid_sample(gt_rgb, grid_bad, mode="bilinear", padding_mode="border", align_corners=False)
    bleed_w = (torch.maximum(occ_p, occ_c) * torch.empty(B, 1, 1, 1, device=device).uniform_(0.50, 1.00)).clamp(0.0, 1.0)
    block_w = (edge_sil * torch.empty(B, 1, 1, 1, device=device).uniform_(0.55, 1.00)).clamp(0.0, 1.0)
    synth_rgb = gt_rgb * (1.0 - block_w) + gt_blocky * block_w
    synth_rgb = synth_rgb * (1.0 - bleed_w) + smear_col * bleed_w
    noise = torch.randn_like(synth_rgb) * 0.08 * hole
    synth_rgb = (synth_rgb + noise).clamp(0.0, 1.0)

    #    (c) Simulate `gBgCache` (available on ~70% of disocclusion pixels with realistic small noise) and `gCurr`
    bg_avail = (torch.rand(B, 1, 1, 1, device=device) < 0.72).float()
    bg_conf = (hole * bg_avail * torch.empty(B, 1, 1, 1, device=device).uniform_(0.55, 0.95)).clamp(0.0, 1.0)
    bg_cache_rgb = (bg_gt + torch.randn_like(bg_gt) * 0.012).clamp(0.0, 1.0)
    curr_rgb = bg_gt * (1.0 - fg_curr) + fg_col * fg_curr
    unc = (0.7 * hole + 0.5 * (synth_rgb - gt_rgb).abs().amax(dim=1, keepdim=True) * 2.5).clamp(0.0, 1.0)

    #    (d) Inject sharp static HUD box on 35% of samples (must remain untouched!)
    hud_mask = torch.zeros(B, 1, H, W, device=device)
    has_hud = (torch.rand(B, device=device) < 0.35)
    for b in range(B):
        if has_hud[b]:
            x0 = int(torch.randint(4, W - 26, (1,)).item())
            y0 = int(torch.randint(4, H - 18, (1,)).item())
            hud_col = torch.empty(3, 1, 1, device=device).uniform_(0.6, 1.0)
            gt_rgb[b, :, y0:y0 + 12, x0:x0 + 22] = hud_col
            synth_rgb[b, :, y0:y0 + 12, x0:x0 + 22] = hud_col
            curr_rgb[b, :, y0:y0 + 12, x0:x0 + 22] = hud_col
            hud_mask[b, :, y0:y0 + 12, x0:x0 + 22] = 1.0
            mv_x[b, :, y0:y0 + 12, x0:x0 + 22] = 0.0
            mv_y[b, :, y0:y0 + 12, x0:x0 + 22] = 0.0

    # 5. Build EXACT 16-channel input tensor matching src/shaders/dp4a_extract.hlsl!
    cS = to_perc(synth_rgb)
    cGT = to_perc(gt_rgb)
    cCurr = to_perc(curr_rgb)
    cBg = to_perc(bg_cache_rgb)
    cRef = torch.where(bg_conf > 0.15, cCurr * (1.0 - bg_conf) + cBg * bg_conf, cCurr)
    diff = (cRef - cS).clamp(-1.0, 1.0)

    # Local 4-neighbor perceptual edge energy (exact formula in dp4a_extract.hlsl!)
    cSL = F.pad(cS[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
    cSR = F.pad(cS[:, :, :, 1:], (0, 1, 0, 0), mode="replicate")
    cSU = F.pad(cS[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
    cSD = F.pad(cS[:, :, 1:, :], (0, 0, 0, 1), mode="replicate")
    edge = (2.5 * (
        torch.linalg.norm(cS - cSL, dim=1, keepdim=True) +
        torch.linalg.norm(cS - cSR, dim=1, keepdim=True) +
        torch.linalg.norm(cS - cSU, dim=1, keepdim=True) +
        torch.linalg.norm(cS - cSD, dim=1, keepdim=True)
    )).clamp(0.0, 1.0)

    mvN_x = (mv_x / 64.0).clamp(-1.0, 1.0)
    mvN_y = (mv_y / 64.0).clamp(-1.0, 1.0)

    feat = torch.cat([
        cS * 2.0 - 1.0,          # ch 0..2
        diff,                     # ch 3..5
        mvN_x, mvN_y,            # ch 6..7
        z_gt * 2.0 - 1.0,        # ch 8
        hole,                     # ch 9
        occ_p,                    # ch 10
        occ_c,                    # ch 11
        unc,                      # ch 12
        edge,                     # ch 13
        bg_conf,                  # ch 14
        1.0 - hud_mask,          # ch 15
    ], dim=1)

    # Gate matching dp4a_apply.hlsl
    mv_mag = torch.sqrt(mv_x * mv_x + mv_y * mv_y + 1e-6)
    mv_gate = ((mv_mag - 0.45) / (2.2 - 0.45)).clamp(0.0, 1.0)
    mv_gate = mv_gate * mv_gate * (3.0 - 2.0 * mv_gate)
    def ss(e0, e1, v):
        t = ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    gate = torch.maximum(ss(0.06, 0.40, hole),
                         torch.maximum(ss(0.14, 0.55, torch.maximum(occ_p, occ_c)),
                                       ss(0.18, 0.65, unc) * mv_gate * 0.85))
    gate = gate * (1.0 - ss(0.25, 0.80, hud_mask))

    return feat, cS, cGT, gate, hole, hud_mask


def sobel_grad(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    C = x.shape[1]
    gx = F.conv2d(x, kx.repeat(C, 1, 1, 1), padding=1, groups=C)
    gy = F.conv2d(x, ky.repeat(C, 1, 1, 1), padding=1, groups=C)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def pack_conv_int8(layer: QConv2d, in_scale: float):
    """
    Packs QConv2d weights into exact HLSL DP4a layout:
      - 3x3 conv: [outC][9][inGroups] uint32 (4x signed int8 packed little-endian)
      - 1x1 conv: [outC][inGroups]    uint32
    And float2 scale+bias: [outC] (in_scale * w_scale_oc, bias_oc)
    """
    w_q, w_scale = layer.quant_weights()
    wq_np = w_q.detach().cpu().numpy().astype(np.int8)         # [OC, IC, KH, KW]
    ws_np = w_scale.detach().cpu().numpy().reshape(-1).astype(np.float32)
    b_np = layer.conv.bias.detach().cpu().numpy().reshape(-1).astype(np.float32)

    oc, ic, kh, kw = wq_np.shape
    assert ic % 4 == 0 and oc % 4 == 0
    in_g = ic // 4
    # Reorder [OC, KH, KW, inG, 4] -> pack 4 int8 into uint32
    wq_re = np.transpose(wq_np, (0, 2, 3, 1)).reshape(oc, kh * kw, in_g, 4)
    u8 = wq_re.view(np.uint8)
    packed = (
        u8[..., 0].astype(np.uint32) |
        (u8[..., 1].astype(np.uint32) << 8) |
        (u8[..., 2].astype(np.uint32) << 16) |
        (u8[..., 3].astype(np.uint32) << 24)
    ).reshape(-1)

    sb = np.stack([ws_np * np.float32(in_scale), b_np], axis=-1).astype(np.float32)  # [OC, 2]
    return packed, sb


def export_bin(model: MgpuRefinerDP4a, out_path: str):
    model.eval()
    scales = [
        IN_SCALE,
        model.a0.scale, model.a1.scale, model.a2.scale, model.a3.scale,
        model.a4.scale, model.a5.scale, model.a6.scale, model.a7.scale,
        model.a8.scale,
    ]
    # Note: for UpFuse layers L5 (up(L4) ++ L2) and L7 (up(L6) ++ L0):
    #   sb.x = coarseScale * wScale_oc, and shader uses gSkipRatio = skipScale / coarseScale!
    layer_specs = [
        (model.l0,   scales[0]),  # L0: 16->16 3x3
        (model.l1,   scales[1]),  # L1: 16->32 3x3 s2
        (model.l2,   scales[2]),  # L2: 32->32 3x3 res(L1)
        (model.l3,   scales[3]),  # L3: 32->48 3x3 s2
        (model.l4,   scales[4]),  # L4: 48->32 3x3
        (model.l5,   scales[5]),  # L5: UpFuse(L4[coarse=s5] ++ L2[skip=s3]) -> 32
        (model.l6,   scales[6]),  # L6: 32->32 3x3 res(L5)
        (model.l7,   scales[7]),  # L7: UpFuse(L6[coarse=s7] ++ L0[skip=s1]) -> 16
        (model.l8,   scales[8]),  # L8: 16->16 3x3 res(L7)
        (model.head, scales[9]),  # Head: 16->4 1x1
    ]

    all_w = []
    all_sb = []
    w_offs = []
    sb_offs = []
    cur_w = 0
    cur_sb = 0
    for lyr, sc in layer_specs:
        w_offs.append(cur_w)
        sb_offs.append(cur_sb)
        pw, psb = pack_conv_int8(lyr, sc)
        all_w.append(pw)
        all_sb.append(psb)
        cur_w += len(pw)
        cur_sb += psb.shape[0]

    w_cat = np.concatenate(all_w).astype(np.uint32)
    sb_cat = np.concatenate(all_sb, axis=0).astype(np.float32)
    payload = w_cat.tobytes() + sb_cat.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    # Binary Header (exact match with src/fg_neural_dp4a.cpp struct Dp4aHeader!):
    #   uint32 magic ("DPA4" = 0x34415044)
    #   uint32 version (1)
    #   uint32 numLayers (10)
    #   uint32 totalWeightU32
    #   uint32 totalSbF2
    #   uint32 payloadCrc32
    #   float  maxDelta, leaky
    #   float  actScale[10] (in, a0..a8)
    #   uint32 wOff[10]
    #   uint32 sbOff[10]
    hdr = struct.pack(
        "<6I2f10f10I10I",
        0x34415044, 1, 10, len(w_cat), sb_cat.shape[0], crc,
        float(MAX_DELTA), float(LEAKY),
        *[float(s) for s in scales],
        *[int(o) for o in w_offs],
        *[int(o) for o in sb_offs],
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(payload)
    print(f"Exported {out_path}: {len(hdr) + len(payload)} bytes "
          f"(weights={len(w_cat)*4} B, sb={sb_cat.shape[0]*8} B, crc=0x{crc:08X})")
    return w_cat, sb_cat, scales, w_offs, sb_offs


def verify_int8_parity(model: MgpuRefinerDP4a, w_cat, sb_cat, scales, w_offs, sb_offs):
    """Simulates exact HLSL INT8 dot4add_i8packed execution on a validation sample and checks parity!"""
    model.eval()
    with torch.no_grad():
        feat, cS, cGT, gate, hole, hud = make_synthetic_batch(1, 32, 32)
        d_pt, a_pt = model(feat)

    # Exact integer-arithmetic simulation of L0 (16->16 3x3) to prove exact weight packing & scaling parity!
    x_i8 = np.clip(np.round(feat[0].numpy() * 127.0), -127, 127).astype(np.int8)  # [16, 32, 32]
    # Unpack L0 weights back from w_cat to verify bit-packing round-trip
    w0_u32 = w_cat[w_offs[0]:w_offs[1]].reshape(16, 9, 4)
    w0_i8 = w0_u32.view(np.int8).reshape(16, 3, 3, 16)
    sb0 = sb_cat[sb_offs[0]:sb_offs[1]]
    x_pad = np.pad(x_i8, ((0, 0), (1, 1), (1, 1)), mode="constant").astype(np.int32)
    out0 = np.zeros((16, 32, 32), dtype=np.int8)
    inv_s0 = 1.0 / scales[1]
    for oc in range(16):
        acc = np.zeros((32, 32), dtype=np.int32)
        for ky in range(3):
            for kx in range(3):
                for ic in range(16):
                    acc += x_pad[ic, ky:ky + 32, kx:kx + 32] * int(w0_i8[oc, ky, kx, ic])
        v = acc.astype(np.float32) * sb0[oc, 0] + sb0[oc, 1]
        v = np.where(v >= 0.0, v, v * LEAKY)
        out0[oc] = np.clip(np.round(v * inv_s0), -127, 127).astype(np.int8)

    with torch.no_grad():
        x_q = (feat * 127.0).round().clamp(-127.0, 127.0) / 127.0
        f0_pt = model.a0(F.leaky_relu(model.l0(x_q), LEAKY))[0].numpy()
    f0_sim = out0.astype(np.float32) * scales[1]
    max_err = float(np.abs(f0_pt - f0_sim).max())
    print(f"[PARITY] L0 Exact INT8 DP4a vs PyTorch QAT max_abs_diff = {max_err:.6f} (1 LSB = {scales[1]:.6f})")
    assert max_err <= scales[1] * 1.05, f"Parity mismatch: {max_err} > {scales[1]}"


def main():
    torch.manual_seed(2027)
    np.random.seed(2027)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    model = MgpuRefinerDP4a()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MGPU-Refiner-DP4a initialized: {n_params:,} params ({n_params/1024:.1f} KB INT8)")

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    steps = 500
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-4)

    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        feat, cS, cGT, gate, hole, hud = make_synthetic_batch(16, 64, 64)
        d_rgb, alpha = model(feat)
        eff = alpha * gate
        cRef = (cS + d_rgb * eff).clamp(0.0, 1.0)

        # Normalized active-region Charbonnier + MSE loss (focuses 100% of gradient power on disocclusions & edges!)
        act = (gate > 0.04).float()
        act_denom = act.sum() * 3.0 + 1e-4
        diff = cRef - cGT
        l_charb = (act * torch.sqrt(diff * diff + 1e-6)).sum() / act_denom
        l_mse   = (act * (diff * diff)).sum() / act_denom
        # Sobel edge sharpness loss on active regions (kills 4x4 blockiness & restores fine hair edges!)
        l_edge  = (act * (sobel_grad(cRef) - sobel_grad(cGT)).abs()).sum() / act_denom
        # Gentle HUD delta guard (gate already zeros HUD, this ensures raw d_rgb stays calm on HUD too)
        l_hud   = (hud * d_rgb.abs().mean(dim=1, keepdim=True)).mean()

        loss = l_charb + 2.0 * l_mse + 0.35 * l_edge + 0.05 * l_hud
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1:
            with torch.no_grad():
                m = (hole > 0.12).float()
                mse_in = ((cS - cGT) ** 2 * m).sum() / (m.sum() * 3.0 + 1e-6)
                mse_out = ((cRef - cGT) ** 2 * m).sum() / (m.sum() * 3.0 + 1e-6)
                psnr_in = -10.0 * math.log10(max(float(mse_in.item()), 1e-8))
                psnr_out = -10.0 * math.log10(max(float(mse_out.item()), 1e-8))
                print(f"Step {step:3d}/{steps} | loss={loss.item():.4f} | meanAlpha={(alpha*act).sum()/(act.sum()+1e-5):.2f} | "
                      f"Disocc/Edge PSNR: {psnr_in:.2f} -> {psnr_out:.2f} dB (+{psnr_out - psnr_in:.2f} dB) | {time.time()-t0:.1f}s")

    # Final held-out validation
    model.eval()
    with torch.no_grad():
        feat, cS, cGT, gate, hole, hud = make_synthetic_batch(32, 96, 96)
        d_rgb, alpha = model(feat)
        cRef = (cS + d_rgb * (alpha * gate)).clamp(0.0, 1.0)
        m = (hole > 0.12).float()
        mse_in = ((cS - cGT) ** 2 * m).sum() / (m.sum() * 3.0 + 1e-6)
        mse_out = ((cRef - cGT) ** 2 * m).sum() / (m.sum() * 3.0 + 1e-6)
        psnr_in = -10.0 * math.log10(max(float(mse_in.item()), 1e-8))
        psnr_out = -10.0 * math.log10(max(float(mse_out.item()), 1e-8))
        hud_err = ((cRef - cGT).abs() * hud).max().item()
        print(f"\n[VALIDATION 32x96x96] Disocclusion/Hair-Edge PSNR: {psnr_in:.2f} dB -> {psnr_out:.2f} dB "
              f"(GAIN: +{psnr_out - psnr_in:.2f} dB) | Max HUD drift: {hud_err:.6f}")

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "mgpu_refiner_dp4a.bin")
    w_cat, sb_cat, scales, w_offs, sb_offs = export_bin(model, out_path)
    verify_int8_parity(model, w_cat, sb_cat, scales, w_offs, sb_offs)


if __name__ == "__main__":
    main()
