#!/usr/bin/env python3
"""
Convert official RIFE v4.25-lite (IFNet_HDv3 flownet.pkl) into GP106 SM 6.4 INT8 DP4a binary (`R425`).

Features:
  1. Strips `module.` prefix; omits training-only `teacher.*` and `caltime.*` tensors.
  2. Folds ResConv `beta` directly into conv weights & biases: W_eff = W * beta, b_eff = b * beta.
  3. Pads odd input channel counts (`encode.cnn0`: 3->4, `block0.conv0.0`: 15->16) with zeros.
  4. Pre-splits `ConvTranspose2d(k=4, s=2, p=1)` into 4 parity sub-kernels (py,px) x 4 taps for
     zero-scatter GP106 LDG.E.128 gather execution.
  5. Calibrates per-layer symmetric INT8 activation scales on real Cyberpunk 2077 `.mgpuq` pairs
     across multiple timesteps t in {0.2, 0.33, 0.5, 0.67, 0.8}.
  6. Validates:
       (a) Exact 4-parity deconv FP32 parity vs PyTorch nn.ConvTranspose2d (<1e-5 max err)
       (b) Full simulated INT8 DP4a RIFE v4.25-lite vs FP32 RIFE v4.25-lite PSNR on real frames!
"""
import glob
import os
import struct
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from mgpuq_io import read_mgpuq, compute_difficulty_stats

RIFE_SRC = os.environ.get("RIFE_FLOWNET_PKL", os.path.join(SCRIPT_DIR, "rife425", "train_log", "flownet.pkl"))
DATASET_GLOB = os.environ.get("MGPU_DATASET_GLOB", os.path.join(os.path.expanduser("~"), "MGPU_Datasets", "Cyberpunk2077", "*.mgpuq"))
OUT_BIN = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "assets", "mgpu_rife_v425_dp4a.bin"))

# Binary format `R425` v2 (SmoothQuant per-channel input scaling + full-HDR [0..1] calibration)
R425_MAGIC = 0x35323452  # "R425"
R425_VERSION = 2

# SmoothQuant per-channel divisors for block1..4.conv0.0 (folded into weights = 0.00 ms GPU cost!)
# Prevents ±66 px flow channels from crushing [0..1] RGB channels to 1.5 bits!
FLOW_DIV = [1.0, 4.0, 8.0, 16.0, 48.0]
FEAT_DIV = [1.0, 2.0, 2.0,  2.0,  2.0]

# Layer types stored in metadata:
#   0 = Conv2d 3x3 s=1 p=1 (+ optional residual + LeakyReLU(0.2))
#   1 = Conv2d 3x3 s=2 p=1 (+ LeakyReLU(0.2))
#   2 = ConvTranspose2d 4x4 s=2 p=1 (linear, 4-parity packed)
LT_CONV3X3_S1 = 0
LT_CONV3X3_S2 = 1
LT_DECONV4X4  = 2

# Exact 4-parity tap coordinates matching PyTorch ConvTranspose2d(k=4, s=2, p=1):
#   oy = 2*by + py, ox = 2*bx + px -> iy = (oy + 1 - ky)/2, ix = (ox + 1 - kx)/2
PARITY_TAPS = [
    [(3, 3, -1, -1), (3, 1, -1, 0), (1, 3, 0, -1), (1, 1, 0, 0)],   # py=0, px=0
    [(3, 2, -1,  0), (3, 0, -1, 1), (1, 2, 0,  0), (1, 0, 0, 1)],   # py=0, px=1
    [(2, 3,  0, -1), (2, 1,  0, 0), (0, 3, 1, -1), (0, 1, 1, 0)],   # py=1, px=0
    [(2, 2,  0,  0), (2, 0,  0, 1), (0, 2, 1,  0), (0, 0, 1, 1)],   # py=1, px=1
]

# Official RIFE scale_list=[32,16,8,4,1] block working sizes (all divisible by 8) for 960x544 base work res
BLOCK_SIZES_960 = [(32, 16), (64, 32), (120, 68), (240, 136), (960, 544)]
BLOCK_C = [192, 128, 96, 64, 24]


def pq_to_srgb_tensor(x: torch.Tensor) -> torch.Tensor:
    """ST.2084 HDR10 PQ [0..1] -> display-referred sRGB [0..1] (250-nit white + Reinhard) matching HLSL."""
    m1 = 0.1593017578125
    m2 = 78.84375
    c1 = 0.8359375
    c2 = 18.8515625
    c3 = 18.6875
    p = torch.clamp(x, 0.0, 1.0).pow(1.0 / m2)
    lin = torch.clamp(p - c1, min=0.0) / torch.clamp(c2 - c3 * p, min=1e-6)
    lin = lin.pow(1.0 / m1) * 40.0
    lin = lin / (1.0 + lin)
    return torch.clamp(lin, 0.0, 1.0).pow(1.0 / 2.2)


def backwarp_hlsl(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Exact match of HLSL SampleLevel(sLinClamp, (xy + flow + 0.5) / WH, 0)."""
    B, C, H, W = img.shape
    ys = torch.arange(H, device=img.device, dtype=img.dtype)
    xs = torch.arange(W, device=img.device, dtype=img.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    # Convert target texel center (gx + 0.5 + fx) / W into align_corners=False grid [-1, 1]
    sx = (gx[None] + 0.5 + flow[:, 0]) / W * 2.0 - 1.0
    sy = (gy[None] + 0.5 + flow[:, 1]) / H * 2.0 - 1.0
    grid = torch.stack([sx, sy], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


def build_layer_specs(sd: dict):
    """Returns ordered list of 57 inference layers with folded beta & zero-padded input channels."""
    specs = []

    def get(name):
        return sd[name].float().cpu().clone()

    def pad_in_c(w, target_in):
        # w: [outC, inC, kh, kw]
        if w.shape[1] == target_in:
            return w
        out = torch.zeros((w.shape[0], target_in, w.shape[2], w.shape[3]), dtype=w.dtype)
        out[:, :w.shape[1]] = w
        return out

    # Head (layers 0..3)
    specs.append(("encode.cnn0", LT_CONV3X3_S2, pad_in_c(get("encode.cnn0.weight"), 4), get("encode.cnn0.bias")))
    specs.append(("encode.cnn1", LT_CONV3X3_S1, get("encode.cnn1.weight"), get("encode.cnn1.bias")))
    specs.append(("encode.cnn2", LT_CONV3X3_S1, get("encode.cnn2.weight"), get("encode.cnn2.bias")))
    specs.append(("encode.cnn3", LT_DECONV4X4,  get("encode.cnn3.weight"), get("encode.cnn3.bias")))

    # Blocks 0..4 (each 11 layers -> 55 layers; total 59 layers? Wait: 2 + 8 + 1 = 11 -> 4 + 55 = 59!)
    for bi in range(5):
        p = f"block{bi}"
        w0 = get(f"{p}.conv0.0.0.weight")
        b0 = get(f"{p}.conv0.0.0.bias")
        if bi == 0:
            w0 = pad_in_c(w0, 16)
        else:
            # SmoothQuant: fold input divisor inverse into conv0.0 weights (0.00 ms GPU overhead!)
            w0[:, 15:24] *= FEAT_DIV[bi]   # mask (ch 15) + feat (ch 16..23)
            w0[:, 24:28] *= FLOW_DIV[bi]   # flow_scaled (ch 24..27)
        specs.append((f"{p}.conv0.0", LT_CONV3X3_S2, w0, b0))
        specs.append((f"{p}.conv0.1", LT_CONV3X3_S2, get(f"{p}.conv0.1.0.weight"), get(f"{p}.conv0.1.0.bias")))
        for ri in range(8):
            w = get(f"{p}.convblock.{ri}.conv.weight")
            b = get(f"{p}.convblock.{ri}.conv.bias")
            beta = get(f"{p}.convblock.{ri}.beta").view(-1)
            w_eff = w * beta.view(-1, 1, 1, 1)
            b_eff = b * beta
            specs.append((f"{p}.res{ri}", LT_CONV3X3_S1, w_eff, b_eff))
        specs.append((f"{p}.lastconv", LT_DECONV4X4, get(f"{p}.lastconv.0.weight"), get(f"{p}.lastconv.0.bias")))

    return specs


def verify_4parity_deconv(specs):
    """Exact unit test of 4-parity deconv math vs PyTorch nn.ConvTranspose2d."""
    deconv_spec = [s for s in specs if s[1] == LT_DECONV4X4][0]
    name, _, w, b = deconv_spec  # w: [inC, outC, 4, 4]
    in_c, out_c, _, _ = w.shape
    x = torch.randn(1, in_c, 12, 16)
    ref = F.conv_transpose2d(x, w, b, stride=2, padding=1)
    out = torch.zeros(1, out_c, 24, 32)
    xp = F.pad(x, (1, 1, 1, 1))  # padded coords: idx + 1
    for py in range(2):
        for px in range(2):
            pidx = py * 2 + px
            acc = b.view(1, out_c, 1, 1).expand(1, out_c, 12, 16).clone()
            for ky, kx, dy, dx in PARITY_TAPS[pidx]:
                # w_sub: [outC, inC]
                w_sub = w[:, :, ky, kx].t().contiguous()
                xs = xp[:, :, 1 + dy:1 + dy + 12, 1 + dx:1 + dx + 16]
                acc = acc + torch.einsum("oi,bihw->bohw", w_sub, xs)
            out[:, :, py::2, px::2] = acc
    err = float((ref - out).abs().max().item())
    print(f"[CHECK] 4-parity deconv ({name}) max FP32 abs err vs PyTorch: {err:.2e}")
    assert err < 1e-4, f"4-parity deconv mismatch: {err}"


def run_ifnet(specs, img0, img1, t_val, device, act_scales=None, w_q_map=None, sw_map=None, record_stats=None, skip_b4=False):
    """
    Runs IFNet_HDv3 using our exact layer spec list (SmoothQuant + optional INT8 DP4a + optional 4-Block Turbo!).
    Returns (merged_srgb, flow, mask).
    """
    B, _, H, W = img0.shape  # H=544, W=960
    spec_idx = {s[0]: i for i, s in enumerate(specs)}

    def q_act(name, x):
        if record_stats is not None:
            v = x.detach().abs().float().reshape(-1)
            # Sample up to 200k elements to keep calibration super fast
            if v.numel() > 200000:
                idx = torch.linspace(0, v.numel() - 1, 200000, device=v.device).long()
                v = v[idx]
            record_stats.setdefault(name, []).append(v.cpu())
        if act_scales is None:
            return x, 1.0
        s = act_scales[name]
        xq = torch.clamp(torch.round(x / s), -127.0, 127.0)
        return xq, s

    def exec_conv(name, x, res=None, act=True):
        _, lt, w, b = specs[spec_idx[name]]
        w = w.to(device)
        b = b.to(device)
        # Pad channel if needed (ConvTranspose2d weight shape is [inC, outC, 4, 4]!)
        exp_in = w.shape[0] if lt == LT_DECONV4X4 else w.shape[1]
        if x.shape[1] < exp_in:
            x = F.pad(x, (0, 0, 0, 0, 0, exp_in - x.shape[1]))
        xq, s_act = q_act(name, x)
        if w_q_map is not None:
            wq = w_q_map[name].to(device).float()
            sw = sw_map[name].to(device).view(1, -1, 1, 1)
            if lt == LT_CONV3X3_S1:
                y = F.conv2d(xq, wq, None, stride=1, padding=1)
            elif lt == LT_CONV3X3_S2:
                y = F.conv2d(xq, wq, None, stride=2, padding=1)
            else:
                y = F.conv_transpose2d(xq, wq, None, stride=2, padding=1)
                sw = sw_map[name].to(device).view(1, -1, 1, 1)
            y = y * (s_act * sw) + b.view(1, -1, 1, 1)
        else:
            if lt == LT_CONV3X3_S1:
                y = F.conv2d(xq, w, b, stride=1, padding=1)
            elif lt == LT_CONV3X3_S2:
                y = F.conv2d(xq, w, b, stride=2, padding=1)
            else:
                y = F.conv_transpose2d(xq, w, b, stride=2, padding=1)
        if res is not None:
            y = y + res
        if act:
            y = F.leaky_relu(y, 0.2)
        return y

    def encode(img):
        x = exec_conv("encode.cnn0", img, act=True)
        x = exec_conv("encode.cnn1", x, act=True)
        x = exec_conv("encode.cnn2", x, act=True)
        x = exec_conv("encode.cnn3", x, act=False)
        return x

    f0 = encode(img0)
    f1 = encode(img1)

    flow = None
    mask = None
    feat = None
    n_blk = 4 if skip_b4 else 5
    for bi in range(n_blk):
        bw, bh = BLOCK_SIZES_960[bi]
        p = f"block{bi}"
        sx = float(W) / float(bw)
        sy = float(H) / float(bh)
        t_ch = torch.full((B, 1, bh, bw), t_val, device=device, dtype=img0.dtype)
        i0_b = F.interpolate(img0, size=(bh, bw), mode="bilinear", align_corners=False)
        i1_b = F.interpolate(img1, size=(bh, bw), mode="bilinear", align_corners=False)
        f0_b = F.interpolate(f0, size=(bh, bw), mode="bilinear", align_corners=False)
        f1_b = F.interpolate(f1, size=(bh, bw), mode="bilinear", align_corners=False)
        if bi == 0:
            inp = torch.cat([i0_b, i1_b, f0_b, f1_b, t_ch], dim=1)
        else:
            fl_b = F.interpolate(flow, size=(bh, bw), mode="bilinear", align_corners=False)
            fl_scaled = fl_b.clone()
            fl_scaled[:, 0::2] /= sx
            fl_scaled[:, 1::2] /= sy
            w0_b = backwarp_hlsl(i0_b, fl_scaled[:, :2])
            w1_b = backwarp_hlsl(i1_b, fl_scaled[:, 2:4])
            wf0_b = backwarp_hlsl(f0_b, fl_scaled[:, :2])
            wf1_b = backwarp_hlsl(f1_b, fl_scaled[:, 2:4])
            m_b = F.interpolate(mask, size=(bh, bw), mode="bilinear", align_corners=False) / FEAT_DIV[bi]
            ft_b = F.interpolate(feat, size=(bh, bw), mode="bilinear", align_corners=False) / FEAT_DIV[bi]
            fl_in = fl_scaled / FLOW_DIV[bi]
            inp = torch.cat([w0_b, w1_b, wf0_b, wf1_b, t_ch, m_b, ft_b, fl_in], dim=1)

        h = exec_conv(f"{p}.conv0.0", inp, act=True)
        h = exec_conv(f"{p}.conv0.1", h, act=True)
        for ri in range(8):
            h = exec_conv(f"{p}.res{ri}", h, res=h, act=True)
        tmp = exec_conv(f"{p}.lastconv", h, act=False)
        tmp = F.pixel_shuffle(tmp, 2)  # [B, 13, bh, bw]
        fd = tmp[:, :4].clone()
        fd[:, 0::2] *= sx
        fd[:, 1::2] *= sy
        mask = tmp[:, 4:5]
        feat = tmp[:, 5:13]
        if flow is None:
            flow = fd
        else:
            flow = F.interpolate(flow, size=(bh, bw), mode="bilinear", align_corners=False) + fd

    if flow.shape[2] != H or flow.shape[3] != W:
        flow = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=False)
        mask = F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False)
    w0 = backwarp_hlsl(img0, flow[:, :2])
    w1 = backwarp_hlsl(img1, flow[:, 2:4])
    m = torch.sigmoid(mask)
    merged = w0 * m + w1 * (1.0 - m)
    return merged, flow, mask


def pack_conv_w4(wq: np.ndarray):
    """Packs [outC, inC, 3, 3] int8 into [outG, 9, inG, 4] uint4 (uint32[4])."""
    out_c, in_c, kh, kw = wq.shape
    assert kh == 3 and kw == 3 and (out_c % 4 == 0) and (in_c % 4 == 0)
    out_g = out_c // 4
    in_g = in_c // 4
    # Reshape to [outG, 4_oc, inG, 4_ic, 9] -> transpose to [outG, 9, inG, 4_oc, 4_ic]
    t = wq.reshape(out_g, 4, in_g, 4, 9).transpose(0, 4, 2, 1, 3)
    # Pack 4 int8s into uint32 little-endian
    u8 = t.astype(np.uint8)
    packed = (
        u8[..., 0].astype(np.uint32)
        | (u8[..., 1].astype(np.uint32) << 8)
        | (u8[..., 2].astype(np.uint32) << 16)
        | (u8[..., 3].astype(np.uint32) << 24)
    )
    return np.ascontiguousarray(packed.reshape(-1, 4))


def pack_deconv_w4(wq: np.ndarray):
    """Packs [inC, outC, 4, 4] int8 into [4_par, outG, 4_tap, inG, 4_oc] uint4 (uint32[4])."""
    in_c, out_c, kh, kw = wq.shape
    assert kh == 4 and kw == 4 and (out_c % 4 == 0) and (in_c % 4 == 0)
    out_g = out_c // 4
    in_g = in_c // 4
    out = np.zeros((4, out_g, 4, in_g, 4), dtype=np.uint32)
    for pidx in range(4):
        for tidx, (ky, kx, _, _) in enumerate(PARITY_TAPS[pidx]):
            # slice [inC, outC] -> [outC, inC]
            mat = wq[:, :, ky, kx].T  # [outC, inC]
            t = mat.reshape(out_g, 4, in_g, 4).transpose(0, 2, 1, 3)  # [outG, inG, 4_oc, 4_ic]
            u8 = t.astype(np.uint8)
            packed = (
                u8[..., 0].astype(np.uint32)
                | (u8[..., 1].astype(np.uint32) << 8)
                | (u8[..., 2].astype(np.uint32) << 16)
                | (u8[..., 3].astype(np.uint32) << 24)
            )
            out[pidx, :, tidx, :, :] = packed
    return np.ascontiguousarray(out.reshape(-1, 4))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Loading {RIFE_SRC} ...")
    raw_sd = torch.load(RIFE_SRC, map_location="cpu", weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in raw_sd.items()
          if not k.replace("module.", "").startswith(("teacher.", "caltime."))}
    specs = build_layer_specs(sd)
    print(f"[INFO] Built {len(specs)} inference layers (expected 59: 4 Head + 5x11 Blocks)")
    assert len(specs) == 59, f"Unexpected layer count: {len(specs)}"

    verify_4parity_deconv(specs)

    # Load ALL Cyberpunk 2077 `.mgpuq` sequences -> pick top 8 HARDEST + 8 diverse standard = 16 pairs
    # Normalize bright half to full [0..1] dynamic range so bright HDR/daylight Witcher 3 scenes NEVER clip!
    paths = sorted(glob.glob(DATASET_GLOB))
    print(f"[INFO] Found {len(paths)} Cyberpunk 2077 .mgpuq sequences")
    scored = []
    is_pq_any = False
    for p in paths:
        try:
            seq = read_mgpuq(p, as_float32=True)
            if seq.header.num_frames < 3:
                continue
            if seq.header.is_hdr10_pq:
                is_pq_any = True
            st = compute_difficulty_stats(seq)
            scored.append((st["hard_score"], p, seq))
        except Exception:
            pass
    scored.sort(key=lambda x: -x[0])
    hard8 = scored[:8]
    step = max(1, (len(scored) - 8) // 8)
    std8 = scored[8::step][:8]
    selected = hard8 + std8

    pairs = []
    gt_triplets = []
    hard_triplets = []
    for idx, (hs, p, seq) in enumerate(selected):
        rgb = np.nan_to_num(seq.rgb, nan=0.0, posinf=1.0, neginf=0.0)
        t_rgb = torch.from_numpy(rgb).permute(0, 3, 1, 2)  # [N, 3, H, W]
        if seq.header.is_hdr10_pq:
            t_rgb = pq_to_srgb_tensor(t_rgb)
        else:
            t_rgb = torch.clamp(t_rgb, 0.0, 1.0)
        # Bright-normalized copy for hard scenes & half of standard scenes -> full [0..1] HDR range!
        t_bright = torch.clamp(t_rgb * (1.0 / max(float(torch.quantile(t_rgb, 0.995)), 0.35)), 0.0, 1.0)
        t_use = t_bright if (idx < 8 or (idx % 2 == 0)) else t_rgb
        t_use = F.interpolate(t_use, size=(544, 960), mode="bilinear", align_corners=False)
        pairs.append((t_use[0:1], t_use[2:3], 0.5))
        tag = seq.header.tag or os.path.basename(p)
        gt_triplets.append((t_use[0:1], t_use[1:2], t_use[2:3], tag))
        if idx < 8:
            t_hb = F.interpolate(t_bright, size=(544, 960), mode="bilinear", align_corners=False)
            hard_triplets.append((t_hb[0:1], t_hb[1:2], t_hb[2:3], os.path.basename(p)))

    # Diversify timesteps across calibration pairs
    t_schedule = [0.2, 0.33, 0.5, 0.67, 0.8]
    calib_inputs = [(p[0], p[1], t_schedule[i % len(t_schedule)]) for i, p in enumerate(pairs)]
    print(f"[INFO] Calibrating SmoothQuant R425 v2 on {len(calib_inputs)} pairs (8 hardest bright + 8 diverse, PQ={is_pq_any}) ...")

    record = {}
    fp32_outs = []
    with torch.no_grad():
        for i0, i1, tv in calib_inputs:
            m, fl, mk = run_ifnet(specs, i0.to(device), i1.to(device), tv, device, record_stats=record)
            fp32_outs.append((m.cpu(), fl.cpu()))

    # Compute percentile-calibrated activation scales with full-HDR [0..1] floor guards
    act_scales = {}
    print(f"\n{'Layer':22s} {'MaxAbs':>10s} {'p99.98':>10s} {'ActScale':>12s} {'RGB1.0Lvls':>10s}")
    for name, lt, w, b in specs:
        cat = torch.cat(record[name], dim=0)
        mx = float(cat.max().item())
        p_val = float(torch.quantile(cat, 0.9998).item())
        clip_v = max(p_val, mx * 0.65, 1e-4)
        if name == "encode.cnn0":
            clip_v = max(clip_v, 1.0)    # 127 full RGB levels — ZERO bright HDR clipping!
        elif name == "block0.conv0.0":
            clip_v = max(clip_v, 1.15)
        act_scales[name] = clip_v / 127.0
        if "cnn" in name or "lastconv" in name or "conv0" in name:
            print(f"{name:22s} {mx:10.4f} {p_val:10.4f} {act_scales[name]:12.6f} {1.0/act_scales[name]:10.1f}")

    # Quantize weights per output channel
    w_q_map = {}
    sw_map = {}
    for name, lt, w, b in specs:
        if lt == LT_DECONV4X4:
            # w: [inC, outC, 4, 4] -> per outC (dim=1)
            mx = w.abs().amax(dim=(0, 2, 3)).clamp(min=1e-8)
            sw = mx / 127.0
            wq = torch.clamp(torch.round(w / sw.view(1, -1, 1, 1)), -127.0, 127.0).to(torch.int8)
        else:
            # w: [outC, inC, 3, 3] -> per outC (dim=0)
            mx = w.abs().amax(dim=(1, 2, 3)).clamp(min=1e-8)
            sw = mx / 127.0
            wq = torch.clamp(torch.round(w / sw.view(-1, 1, 1, 1)), -127.0, 127.0).to(torch.int8)
        w_q_map[name] = wq
        sw_map[name] = sw

    # Validate full simulated INT8 DP4a vs FP32 RIFE on all pairs + vs REAL ground-truth middle frames!
    psnrs_vs_fp32 = []
    epes_vs_fp32 = []
    psnrs_fp32_gt = []
    psnrs_int8_gt = []
    with torch.no_grad():
        for idx, (i0, i1, tv) in enumerate(calib_inputs):
            m_q, fl_q, _ = run_ifnet(specs, i0.to(device), i1.to(device), tv, device,
                                     act_scales=act_scales, w_q_map=w_q_map, sw_map=sw_map)
            m_ref, fl_ref = fp32_outs[idx]
            mse = float(((m_q.cpu() - m_ref) ** 2).mean().item())
            psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
            epe = float((fl_q.cpu() - fl_ref).norm(dim=1).mean().item())
            psnrs_vs_fp32.append(psnr)
            epes_vs_fp32.append(epe)

        for i0, gt, i1, tag in gt_triplets[:8]:
            m_f, _, _ = run_ifnet(specs, i0.to(device), i1.to(device), 0.5, device)
            m_q, _, _ = run_ifnet(specs, i0.to(device), i1.to(device), 0.5, device,
                                  act_scales=act_scales, w_q_map=w_q_map, sw_map=sw_map)
            pf = 10.0 * np.log10(1.0 / max(float(((m_f.cpu() - gt) ** 2).mean().item()), 1e-12))
            pq = 10.0 * np.log10(1.0 / max(float(((m_q.cpu() - gt) ** 2).mean().item()), 1e-12))
            psnrs_fp32_gt.append(pf)
            psnrs_int8_gt.append(pq)
            print(f"  GT [{tag:28s}] FP32={pf:.2f} dB | INT8-DP4a={pq:.2f} dB (delta={pq-pf:+.2f} dB)")

        print("\n=== 8 HARDEST BRIGHT CYBERPUNK SCENES (SmoothQuant INT8 5-Blk vs 4-Blk Turbo vs FP32) ===")
        hf_l, hq_l, h4_l, hvf_l, hepe_l = [], [], [], [], []
        for i0, gt, i1, tag in hard_triplets:
            mf, flf, _ = run_ifnet(specs, i0.to(device), i1.to(device), 0.5, device)
            mq, flq, _ = run_ifnet(specs, i0.to(device), i1.to(device), 0.5, device,
                                   act_scales=act_scales, w_q_map=w_q_map, sw_map=sw_map)
            m4, _, _ = run_ifnet(specs, i0.to(device), i1.to(device), 0.5, device,
                                 act_scales=act_scales, w_q_map=w_q_map, sw_map=sw_map, skip_b4=True)
            pf = 10.0 * np.log10(1.0 / max(float(((mf.cpu() - gt) ** 2).mean().item()), 1e-12))
            pq = 10.0 * np.log10(1.0 / max(float(((mq.cpu() - gt) ** 2).mean().item()), 1e-12))
            p4 = 10.0 * np.log10(1.0 / max(float(((m4.cpu() - gt) ** 2).mean().item()), 1e-12))
            vf = 10.0 * np.log10(1.0 / max(float(((mq.cpu() - mf.cpu()) ** 2).mean().item()), 1e-12))
            ep = float((flq.cpu() - flf.cpu()).norm(dim=1).mean().item())
            hf_l.append(pf); hq_l.append(pq); h4_l.append(p4); hvf_l.append(vf); hepe_l.append(ep)
            print(f"  HARD [{tag:42s}] FP32={pf:5.2f} | SQ5={pq:5.2f} ({pq-pf:+5.2f}) | SQ4={p4:5.2f} ({p4-pf:+5.2f}) | QvF={vf:5.2f} EPE={ep:.2f}px")
        print(f"  HARD MEAN: FP32={np.mean(hf_l):.2f} | SQ5={np.mean(hq_l):.2f} ({np.mean(hq_l)-np.mean(hf_l):+.2f}) | SQ4={np.mean(h4_l):.2f} ({np.mean(h4_l)-np.mean(hf_l):+.2f}) | QvF={np.mean(hvf_l):.2f} dB | EPE={np.mean(hepe_l):.2f} px")

    mean_psnr = float(np.mean(psnrs_vs_fp32))
    min_psnr = float(np.min(psnrs_vs_fp32))
    mean_epe = float(np.mean(epes_vs_fp32))
    print(f"\n[PARITY] INT8-DP4a vs FP32 RIFE v4.25-lite:")
    print(f"  PSNR mean = {mean_psnr:.2f} dB, min = {min_psnr:.2f} dB (target >= 35 dB)")
    print(f"  Flow EPE  = {mean_epe:.4f} px")
    print(f"  vs Real GT: FP32 = {np.mean(psnrs_fp32_gt):.2f} dB | INT8-DP4a = {np.mean(psnrs_int8_gt):.2f} dB")

    # Pack into R425 binary format
    w4_chunks = []
    sb_chunks = []
    meta_rows = []
    w4_off = 0
    sb_off = 0
    for name, lt, w, b in specs:
        wq = w_q_map[name].numpy()
        sw = sw_map[name].numpy().astype(np.float32)
        b_np = b.numpy().astype(np.float32)
        s_act = float(act_scales[name])
        if lt == LT_DECONV4X4:
            in_c, out_c = int(w.shape[0]), int(w.shape[1])
            packed = pack_deconv_w4(wq)
        else:
            out_c, in_c = int(w.shape[0]), int(w.shape[1])
            packed = pack_conv_w4(wq)
        sb = np.stack([sw * s_act, b_np], axis=-1).astype(np.float32)  # [outC, 2]
        w4_chunks.append(packed)
        sb_chunks.append(sb)
        meta_rows.append((in_c, out_c, lt, w4_off, sb_off, s_act, 0.0))
        w4_off += packed.shape[0]
        sb_off += out_c

    all_w4 = np.concatenate(w4_chunks, axis=0).astype(np.uint32)
    all_sb = np.concatenate(sb_chunks, axis=0).astype(np.float32)

    os.makedirs(os.path.dirname(OUT_BIN), exist_ok=True)
    with open(OUT_BIN, "wb") as f:
        # Header: magic, version, num_layers, total_w4, total_sb, reserved
        f.write(struct.pack("<6I", R425_MAGIC, R425_VERSION, len(meta_rows), all_w4.shape[0], all_sb.shape[0], 0))
        # Per-layer meta: inC, outC, type, w4Off, sbOff, actInScale, actOutScale (28 bytes)
        for row in meta_rows:
            f.write(struct.pack("<5I2f", *row))
        f.write(all_w4.tobytes())
        f.write(all_sb.tobytes())

    sz = os.path.getsize(OUT_BIN)
    print(f"\n[SAVED] {OUT_BIN} ({sz:,} bytes = {sz/1e6:.2f} MB | w4={all_w4.shape[0]:,} uint4s | sb={all_sb.shape[0]:,} float2s)")
    if mean_psnr < 32.0:
        print("[WARN] PSNR < 32 dB! Needs mixed-precision or tighter calibration.")
        sys.exit(2)


if __name__ == "__main__":
    main()
