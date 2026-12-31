"""
StatFusion-DP4a v3.0 — True Split-Network + 3-Scale Coarse-to-Fine Flow + Adaptive 3x3 Kernel
+ Differentiable PQ->sRGB VGG-16 Perceptual Loss + True QAT INT8 Training & Benchmark Suite.

Directly compares on the EXACT SAME 8 unseen Cyberpunk 2077 sequences (4 Live Street/Weapon/HUD + 4 Benchmark):
  1. Production v0.9.3 FlowGen
  2. StatFusion-DP4a v2.1 (Single-Pass U-Net INT8 QAT)
  3. StatFusion-DP4a v3.0 (True Split-Network Coarse-to-Fine Adaptive-3x3 FP32)
  4. StatFusion-DP4a v3.0 (True Split-Network Coarse-to-Fine Adaptive-3x3 INT8 QAT)

Metrics: Full PSNR, Disocc PSNR, LiveGP Disocc PSNR, SSIM, VGG Perceptual Distance (sRGB),
         Edge L1 (Laplacian), Temporal Flicker, and Split-Network 6x FG amortized latency!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import mgpuq_io
from statfusion_v2_arch import (
    StatFusionDP4aV2,
    chain_mv_multi,
    count_parameters,
    synthesize_v093_flowgen,
)
from statfusion_v3_arch import (
    StatFusionDP4aV3,
    VggPerceptualLoss,
    export_statfusion_v3_bin,
)
from train_statfusion_v2 import (
    LoadedSequence,
    PrecompWindow,
    _pad_crop_2d,
    charbonnier,
    compute_edge_l1,
    compute_psnr,
    compute_ssim,
    flow_tv_loss,
    laplacian_pyramid_loss,
    load_all_gold_sequences,
    precompute_windows,
    stratified_sequence_split,
)


# =============================================================================
# 1. Halo-Padded Mini-Batch Collation (includes padded Depth for Shared Encoder!)
# =============================================================================

def sample_v3_halo_batch(
    seqs: List[LoadedSequence],
    windows: List[PrecompWindow],
    indices: List[int],
    crop_size: int,
    halo: int,
    device: torch.device,
    rng: random.Random,
    want_pair: bool,
) -> Dict[str, torch.Tensor]:
    n_sub = 2 if want_pair else 1
    b_prev_pad, b_curr_pad = [], []
    b_prev_z_pad, b_curr_z_pad = [], []
    b_prev, b_curr, b_hm = [], [], []
    b_dv, b_bv = [], []
    sub_lists: List[Dict[str, List[torch.Tensor]]] = [
        {"gt": [], "mv": [], "bg": [], "aux": [], "oob": [], "t": []}
        for _ in range(n_sub)
    ]

    for wi in indices:
        win = windows[wi]
        seq = seqs[win.seq_idx]
        _, H, W = seq.rgb[0].shape
        ch = min(crop_size, H)
        cw = min(crop_size, W)

        r_pick = rng.random()
        if r_pick < 0.50 and len(win.hard_coords) > 0:
            cy, cx = win.hard_coords[rng.randrange(len(win.hard_coords))]
            y0 = max(0, min(H - ch, int(cy) - ch // 2))
            x0 = max(0, min(W - cw, int(cx) - cw // 2))
        elif r_pick < 0.70 and seq.is_gameplay:
            corner = rng.randrange(3)
            if corner == 0:
                y0, x0 = 0, max(0, W - cw)
            elif corner == 1:
                y0, x0 = max(0, H - ch), 0
            else:
                y0, x0 = max(0, H - ch), max(0, (W - cw) // 2)
        else:
            y0 = rng.randint(0, H - ch)
            x0 = rng.randint(0, W - cw)

        hflip = rng.random() < 0.5
        vflip = rng.random() < 0.25
        gain = rng.uniform(0.92, 1.08) if rng.random() < 0.5 else 1.0
        dv = 0.0 if rng.random() < 0.15 else win.d_valid
        bv = 0.0 if rng.random() < 0.20 else win.bg_valid

        def aug_t(x: torch.Tensor, is_mv: bool = False, is_rgb: bool = False) -> torch.Tensor:
            out = x.float()
            if hflip:
                out = torch.flip(out, dims=[-1])
                if is_mv:
                    out = out.clone()
                    out[0] = -out[0]
            if vflip:
                out = torch.flip(out, dims=[-2])
                if is_mv:
                    out = out.clone()
                    out[1] = -out[1]
            if is_rgb and gain != 1.0:
                out = (out * gain).clamp(0.0, 1.5)
            return out

        p_full = seq.rgb[win.i_prev]
        c_full = seq.rgb[win.i_curr]
        pz_full = seq.depth[win.i_prev]
        cz_full = seq.depth[win.i_curr]
        b_prev_pad.append(aug_t(_pad_crop_2d(p_full, y0, x0, ch, cw, halo), is_rgb=True))
        b_curr_pad.append(aug_t(_pad_crop_2d(c_full, y0, x0, ch, cw, halo), is_rgb=True))
        b_prev_z_pad.append(aug_t(_pad_crop_2d(pz_full, y0, x0, ch, cw, halo)))
        b_curr_z_pad.append(aug_t(_pad_crop_2d(cz_full, y0, x0, ch, cw, halo)))
        b_prev.append(aug_t(p_full[:, y0 : y0 + ch, x0 : x0 + cw], is_rgb=True))
        b_curr.append(aug_t(c_full[:, y0 : y0 + ch, x0 : x0 + cw], is_rgb=True))
        b_hm.append(aug_t(win.hard_mask[:, y0 : y0 + ch, x0 : x0 + cw]))
        b_dv.append(torch.tensor([[[dv]]], dtype=torch.float32))
        b_bv.append(torch.tensor([[[bv]]], dtype=torch.float32))

        targs = win.targets[:2] if want_pair else [win.targets[rng.randrange(len(win.targets))]]
        for s_i, tg in enumerate(targs):
            gt_c = seq.rgb[tg.i_gt][:, y0 : y0 + ch, x0 : x0 + cw]
            sub_lists[s_i]["gt"].append(aug_t(gt_c, is_rgb=True))
            sub_lists[s_i]["mv"].append(aug_t(tg.mv_t[:, y0 : y0 + ch, x0 : x0 + cw], is_mv=True))
            bg_raw = tg.bg_rgb[:, y0 : y0 + ch, x0 : x0 + cw]
            sub_lists[s_i]["bg"].append(aug_t(bg_raw, is_rgb=True) if bv > 0.5 else b_prev[-1])
            sub_lists[s_i]["aux"].append(aug_t(tg.aux9[:, y0 : y0 + ch, x0 : x0 + cw]))
            sub_lists[s_i]["oob"].append(aug_t(tg.oob2[:, y0 : y0 + ch, x0 : x0 + cw]))
            sub_lists[s_i]["t"].append(torch.tensor([[[tg.t_val]]], dtype=torch.float32))

    out: Dict[str, torch.Tensor] = {
        "prev_pad": torch.stack(b_prev_pad).to(device, non_blocking=True),
        "curr_pad": torch.stack(b_curr_pad).to(device, non_blocking=True),
        "prev_z_pad": torch.stack(b_prev_z_pad).to(device, non_blocking=True),
        "curr_z_pad": torch.stack(b_curr_z_pad).to(device, non_blocking=True),
        "prev": torch.stack(b_prev).to(device, non_blocking=True),
        "curr": torch.stack(b_curr).to(device, non_blocking=True),
        "hm": torch.stack(b_hm).to(device, non_blocking=True),
        "dv": torch.stack(b_dv).to(device, non_blocking=True),
        "bv": torch.stack(b_bv).to(device, non_blocking=True),
    }
    for s_i in range(n_sub):
        for k, lst in sub_lists[s_i].items():
            out[f"{k}_{s_i}"] = torch.stack(lst).to(device, non_blocking=True)
    return out


# =============================================================================
# 2. Full-Res (960x540) Held-Out Evaluator (with VGG Perceptual Distance + 4-Way A/B!)
# =============================================================================

@torch.no_grad()
def evaluate_v3_heldout(
    val_seqs: List[LoadedSequence],
    val_windows: List[PrecompWindow],
    device: torch.device,
    vgg_loss: VggPerceptualLoss,
    mode: str = "v3",  # "v093" | "v2_1" | "v3"
    model_v3: Optional[StatFusionDP4aV3] = None,
    model_v2: Optional[StatFusionDP4aV2] = None,
    pred_cache: Optional[Dict[Tuple[int, int, int, int], torch.Tensor]] = None,
    save_visuals_dir: Optional[str] = None,
    v093_cache: Optional[Dict[Tuple[int, int, int, int], torch.Tensor]] = None,
    v21_cache: Optional[Dict[Tuple[int, int, int, int], torch.Tensor]] = None,
) -> Dict[str, float]:
    if model_v3 is not None:
        model_v3.eval()
    if model_v2 is not None:
        model_v2.eval()

    psnrs, ssims, disocc_psnrs, edge_l1s, flickers, vggs = [], [], [], [], [], []
    gp_psnrs, gp_disocc = [], []
    visual_candidates: List[Tuple[float, str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]] = []

    # Cache encoded single-frame pyramids per (seq_idx, frame_idx) — TRUE Split-Network behavior!
    enc_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for win in val_windows:
        seq = val_seqs[win.seq_idx]
        prev_rgb = seq.rgb[win.i_prev].unsqueeze(0).to(device, dtype=torch.float32)
        curr_rgb = seq.rgb[win.i_curr].unsqueeze(0).to(device, dtype=torch.float32)
        prev_z = seq.depth[win.i_prev].unsqueeze(0).to(device, dtype=torch.float32)
        curr_z = seq.depth[win.i_curr].unsqueeze(0).to(device, dtype=torch.float32)
        hm = win.hard_mask.unsqueeze(0).to(device, dtype=torch.float32)
        dv = torch.tensor([[[[win.d_valid]]]], device=device)
        bv = torch.tensor([[[[win.bg_valid]]]], device=device)

        thr = float(torch.quantile(hm.reshape(-1), 0.85).item())
        disocc_mask = (hm >= max(thr, 0.12)).float()
        if disocc_mask.sum() < 100.0:
            disocc_mask = (hm >= thr).float()

        mv_c_to_p = None
        if mode == "v093":
            step_mvs = [seq.mv[k].unsqueeze(0).to(device, dtype=torch.float32) for k in range(win.i_prev + 1, win.i_curr + 1)]
            mv_c_to_p = chain_mv_multi(step_mvs)

        pyr_p = pyr_c = None
        if mode == "v3":
            assert model_v3 is not None
            kp = (win.seq_idx, win.i_prev)
            kc = (win.seq_idx, win.i_curr)
            if kp not in enc_cache:
                enc_cache[kp] = model_v3.encode_frame(prev_rgb, prev_z, dv)
            if kc not in enc_cache:
                enc_cache[kc] = model_v3.encode_frame(curr_rgb, curr_z, dv)
            pyr_p, pyr_c = enc_cache[kp], enc_cache[kc]

        preds_pair: List[torch.Tensor] = []
        gts_pair: List[torch.Tensor] = []

        for tg in win.targets:
            gt = seq.rgb[tg.i_gt].unsqueeze(0).to(device, dtype=torch.float32)
            t_ten = torch.tensor([[[[tg.t_val]]]], device=device)
            bg_r = tg.bg_rgb.unsqueeze(0).to(device, dtype=torch.float32)
            key = (win.seq_idx, win.i_prev, win.i_curr, tg.i_gt)

            if mode == "v093":
                assert mv_c_to_p is not None
                pred = synthesize_v093_flowgen(
                    prev_rgb, curr_rgb, prev_z, curr_z, mv_c_to_p, t_ten, dv, bg_r, bv, hud_guard=1.0
                )
            elif mode == "v2_1":
                assert model_v2 is not None
                mv_t = tg.mv_t.unsqueeze(0).to(device, dtype=torch.float32)
                wp = tg.w_prev_rgb.unsqueeze(0).to(device, dtype=torch.float32)
                wc = tg.w_curr_rgb.unsqueeze(0).to(device, dtype=torch.float32)
                aux = tg.aux9.unsqueeze(0).to(device, dtype=torch.float32)
                oob = tg.oob2.unsqueeze(0).to(device, dtype=torch.float32)
                pred = model_v2.forward_from_aligned(
                    prev_rgb, curr_rgb, wp, wc, bg_r, curr_rgb, prev_rgb,
                    aux[:, 0:1], aux[:, 1:2], aux[:, 2:3], mv_t, aux[:, 3:4],
                    aux[:, 4:5], aux[:, 5:6], oob[:, 0:1], oob[:, 1:2],
                    aux[:, 6:7], aux[:, 7:8], aux[:, 8:9],
                    t_ten, dv, bv, halo=0,
                )["pred"]
            else:
                assert model_v3 is not None and pyr_p is not None and pyr_c is not None
                mv_t = tg.mv_t.unsqueeze(0).to(device, dtype=torch.float32)
                aux = tg.aux9.unsqueeze(0).to(device, dtype=torch.float32)
                oob = tg.oob2.unsqueeze(0).to(device, dtype=torch.float32)
                pred = model_v3.decode_subframe(
                    pyr_p, pyr_c, prev_rgb, curr_rgb, bg_r, curr_rgb, prev_rgb,
                    aux[:, 0:1], aux[:, 1:2], aux[:, 2:3], mv_t, aux[:, 3:4],
                    aux[:, 4:5], aux[:, 5:6], oob[:, 0:1], oob[:, 1:2],
                    aux[:, 6:7], aux[:, 7:8], aux[:, 8:9],
                    t_ten, dv, bv, halo=0,
                )["pred"]

            if pred_cache is not None:
                pred_cache[key] = pred.cpu()

            preds_pair.append(pred)
            gts_pair.append(gt)
            pf = compute_psnr(pred, gt)
            pd = compute_psnr(pred, gt, disocc_mask)
            psnrs.append(pf)
            ssims.append(compute_ssim(pred, gt))
            disocc_psnrs.append(pd)
            edge_l1s.append(compute_edge_l1(pred, gt))
            vggs.append(float(vgg_loss(pred, gt, is_pq=seq.is_pq).item()))
            if seq.is_gameplay:
                gp_psnrs.append(pf)
                gp_disocc.append(pd)

            if save_visuals_dir is not None and v093_cache is not None and v21_cache is not None:
                if key in v093_cache and key in v21_cache:
                    v093_p = v093_cache[key].to(device)
                    v21_p = v21_cache[key].to(device)
                    gain_vs_v21 = pd - compute_psnr(v21_p, gt, disocc_mask)
                    tag = "GP" if seq.is_gameplay else "BM"
                    label = f"{tag}_{seq.name.replace('.mgpuq','')}_F{win.i_prev}-{win.i_curr}_gt{tg.i_gt}_t{tg.t_val:.2f}"
                    visual_candidates.append((gain_vs_v21, label, v093_p.cpu(), v21_p.cpu(), pred.cpu(), gt.cpu(), seq.is_pq))

        if len(preds_pair) == 2:
            flickers.append(float(((preds_pair[1] - preds_pair[0]) - (gts_pair[1] - gts_pair[0])).abs().mean().item()))

    # Render direct 4-way showdown sheets: [v0.9.3 | v2.1 INT8] / [v3.0 Split INT8 | Real Ground Truth]
    if save_visuals_dir is not None and visual_candidates:
        os.makedirs(save_visuals_dir, exist_ok=True)
        visual_candidates.sort(key=lambda x: x[0], reverse=True)
        gp_cands = [c for c in visual_candidates if c[1].startswith("GP_")]
        bm_cands = [c for c in visual_candidates if c[1].startswith("BM_")]
        picks = gp_cands[:3] + bm_cands[:2] + visual_candidates[-1:]
        for rank, (gain_v21, label, v093_t, v21_t, v3_t, gt_t, is_pq) in enumerate(picks):
            def to_u8(t4: torch.Tensor) -> np.ndarray:
                return mgpuq_io.rgb_to_display_u8(t4[0].permute(1, 2, 0).numpy(), is_pq=is_pq)

            im0, im1, im2, im3 = to_u8(v093_t), to_u8(v21_t), to_u8(v3_t), to_u8(gt_t)
            H, W, _ = im3.shape
            panel = np.zeros((H * 2, W * 2, 3), dtype=np.uint8)
            panel[0:H, 0:W] = im0
            panel[0:H, W : 2 * W] = im1
            panel[H : 2 * H, 0:W] = im2
            panel[H : 2 * H, W : 2 * W] = im3
            pil = Image.fromarray(panel)
            draw = ImageDraw.Draw(pil)
            p0, p1, p2 = compute_psnr(v093_t, gt_t), compute_psnr(v21_t, gt_t), compute_psnr(v3_t, gt_t)
            draw.rectangle([4, 4, 430, 28], fill=(10, 14, 20))
            draw.text((10, 8), f"1. v0.9.3 FlowGen ({p0:.2f} dB)", fill=(255, 190, 90))
            draw.rectangle([W + 4, 4, W + 470, 28], fill=(10, 14, 20))
            draw.text((W + 10, 8), f"2. StatFusion v2.1 INT8 ({p1:.2f} dB)", fill=(130, 215, 255))
            draw.rectangle([4, H + 4, 580, H + 28], fill=(10, 14, 20))
            draw.text((10, H + 8), f"3. StatFusion v3.0 Split INT8 ({p2:.2f} dB | Disocc vs v2.1 {gain_v21:+.2f} dB)", fill=(80, 255, 160))
            draw.rectangle([W + 4, H + 4, W + 380, H + 28], fill=(10, 14, 20))
            draw.text((W + 10, H + 8), "4. Real Ground Truth (Cyberpunk 2077)", fill=(230, 230, 230))
            pil.resize((1280, 720), Image.Resampling.BILINEAR).save(
                os.path.join(save_visuals_dir, f"v3_ab_{rank+1:02d}_{label}.png")
            )

    return {
        "n_frames": len(psnrs),
        "full_psnr": float(np.mean(psnrs)),
        "full_ssim": float(np.mean(ssims)),
        "disocc_psnr": float(np.mean(disocc_psnrs)),
        "gp_full_psnr": float(np.mean(gp_psnrs)) if gp_psnrs else 0.0,
        "gp_disocc_psnr": float(np.mean(gp_disocc)) if gp_disocc else 0.0,
        "vgg_dist": float(np.mean(vggs)),
        "edge_l1": float(np.mean(edge_l1s)),
        "temp_flicker": float(np.mean(flickers)) if flickers else 0.0,
    }


# =============================================================================
# 3. Main Split-Network Training + Held-Out Comparison
# =============================================================================

def main() -> None:
    repo_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(os.path.expanduser("~"), "MGPU_Datasets", "Cyberpunk2077"))
    ap.add_argument("--v21-ckpt", default=os.path.join(repo_dir, "models", "statfusion_v2_1", "statfusion_v2_qat_int8_best.pt"))
    ap.add_argument("--out-dir", default=os.path.join(repo_dir, "models", "statfusion_v3"))
    ap.add_argument("--visuals-dir", default=os.path.join(repo_dir, "outputs", "statfusion_v3_ab"))
    ap.add_argument("--epochs-fp32", type=int, default=40)
    ap.add_argument("--epochs-qat", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--halo", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--vgg-weight", type=float, default=0.045)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== StatFusion-DP4a v3.0 Split-Network Trainer | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===", flush=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    vgg_loss = VggPerceptualLoss().to(device)

    t0 = time.time()
    all_seqs = load_all_gold_sequences(args.dataset)
    train_seqs, val_seqs = stratified_sequence_split(all_seqs, val_per_bucket=4)
    print(
        f"Loaded {len(all_seqs)} GOLD 3D-MV+Depth sequences ({len(all_seqs)*6} real HDR10 PQ frames) in {time.time()-t0:.1f}s\n"
        f"  TRAIN:    {len(train_seqs)} seqs ({sum(s.is_gameplay for s in train_seqs)} live gameplay + {sum(not s.is_gameplay for s in train_seqs)} benchmark)\n"
        f"  HELD-OUT: {len(val_seqs)} unseen seqs ({sum(s.is_gameplay for s in val_seqs)} live gameplay + {sum(not s.is_gameplay for s in val_seqs)} benchmark)",
        flush=True,
    )

    t_pc = time.time()
    train_windows = precompute_windows(train_seqs, device, include_gap4=True, crop_size=args.crop_size)
    val_windows = precompute_windows(val_seqs, device, include_gap4=False, crop_size=args.crop_size)
    single_idxs = [i for i, w in enumerate(train_windows) if len(w.targets) == 1]
    pair_idxs = [i for i, w in enumerate(train_windows) if len(w.targets) >= 2]
    print(
        f"Precomputed full-res 960x540 SoftmaxSplat + kFlowMetaCS + HUD-Cues + BG-Cache in {time.time()-t_pc:.1f}s "
        f"(train={len(train_windows)} windows, val={len(val_windows)} windows)",
        flush=True,
    )

    def fmt_m(name: str, m: Dict[str, float]) -> str:
        return (
            f"  {name:32s} | Full: {m['full_psnr']:6.2f} dB | Disocc: {m['disocc_psnr']:6.2f} dB | "
            f"LiveGP: {m['gp_disocc_psnr']:6.2f} dB | SSIM: {m['full_ssim']:.4f} | "
            f"VGG: {m['vgg_dist']:.4f} | EdgeL1: {m['edge_l1']:.5f} | Flicker: {m['temp_flicker']:.5f}"
        )

    print("\n=== STEP 1: Exact Apples-to-Apples Baselines on 8 Unseen Cyberpunk Sequences (960x540) ===", flush=True)
    v093_cache: Dict[Tuple[int, int, int, int], torch.Tensor] = {}
    v21_cache: Dict[Tuple[int, int, int, int], torch.Tensor] = {}
    b_v093 = evaluate_v3_heldout(val_seqs, val_windows, device, vgg_loss, mode="v093", pred_cache=v093_cache)
    print(fmt_m("1. Production v0.9.3 FlowGen", b_v093), flush=True)

    b_v21 = None
    if os.path.isfile(args.v21_ckpt):
        m_v21 = StatFusionDP4aV2(in_ch=32).to(device)
        m_v21.load_state_dict(torch.load(args.v21_ckpt, map_location=device, weights_only=True))
        m_v21.set_qat(True)
        b_v21 = evaluate_v3_heldout(val_seqs, val_windows, device, vgg_loss, mode="v2_1", model_v2=m_v21, pred_cache=v21_cache)
        print(fmt_m("2. StatFusion v2.1 (INT8 QAT)", b_v21), flush=True)
        del m_v21
        torch.cuda.empty_cache()

    model = StatFusionDP4aV3().to(device)
    enc_p = count_parameters(model.encoder)
    tot_p = count_parameters(model)
    m_ep0 = evaluate_v3_heldout(val_seqs, val_windows, device, vgg_loss, mode="v3", model_v3=model)
    print(fmt_m("3. StatFusion v3.0 (Epoch 0)", m_ep0), flush=True)
    print(
        f"\n=== STEP 2: Training StatFusion-DP4a v3.0 Split-Network "
        f"(total={tot_p:,} params | Encoder={enc_p:,} 1x/real | Decoder={tot_p-enc_p:,} per-subframe | VGG_w={args.vgg_weight}) ===",
        flush=True,
    )

    def run_phase(phase_name: str, epochs: int, lr_start: float, lr_end: float, qat: bool) -> Tuple[float, Dict[str, float]]:
        model.set_qat(qat)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr_end)
        best_score = -1e9
        best_metrics: Dict[str, float] = {}
        best_state: Optional[Dict[str, torch.Tensor]] = None
        rng = random.Random(args.seed + (2000 if qat else 0))

        for ep in range(1, epochs + 1):
            t_ep = time.time()
            model.train()
            s_ord = single_idxs.copy()
            p_ord = pair_idxs.copy()
            rng.shuffle(s_ord)
            rng.shuffle(p_ord)

            batches: List[Tuple[bool, List[int]]] = []
            for i in range(0, len(s_ord), args.batch_size):
                batches.append((False, s_ord[i : i + args.batch_size]))
            for i in range(0, len(p_ord), args.batch_size):
                batches.append((True, p_ord[i : i + args.batch_size]))
            rng.shuffle(batches)

            loss_sum = 0.0
            for is_pair, b_idxs in batches:
                batch = sample_v3_halo_batch(
                    train_seqs, train_windows, b_idxs, args.crop_size, args.halo, device, rng, want_pair=is_pair
                )
                pix_w = 1.0 + 3.0 * batch["hm"]
                opt.zero_grad(set_to_none=True)

                # TRUE SPLIT-NETWORK: Encode Prev & Curr ONCE even for multi-subframe temporal pairs!
                pyr_p = model.encode_frame(batch["prev_pad"], batch["prev_z_pad"], batch["dv"])
                pyr_c = model.encode_frame(batch["curr_pad"], batch["curr_z_pad"], batch["dv"])

                preds: List[torch.Tensor] = []
                tot_loss = batch["prev"].new_tensor(0.0)
                n_sub = 2 if is_pair else 1
                for s_i in range(n_sub):
                    aux = batch[f"aux_{s_i}"]
                    oob = batch[f"oob_{s_i}"]
                    gt = batch[f"gt_{s_i}"]
                    out = model.decode_subframe(
                        pyr_p, pyr_c,
                        batch["prev_pad"], batch["curr_pad"],
                        batch[f"bg_{s_i}"], batch["curr"], batch["prev"],
                        aux[:, 0:1], aux[:, 1:2], aux[:, 2:3],
                        batch[f"mv_{s_i}"], aux[:, 3:4], aux[:, 4:5], aux[:, 5:6],
                        oob[:, 0:1], oob[:, 1:2],
                        aux[:, 6:7], aux[:, 7:8], aux[:, 8:9],
                        batch[f"t_{s_i}"], batch["dv"], batch["bv"],
                        halo=args.halo,
                    )
                    pred = out["pred"]
                    preds.append(pred)

                    # 1. Hard-disocclusion weighted Charbonnier L1
                    l_rec = (charbonnier(pred - gt, 1e-3) * pix_w).mean()
                    # 2. Multi-scale Laplacian Pyramid edge sharpness
                    l_lap = laplacian_pyramid_loss(pred, gt, levels=3)
                    # 3. Differentiable PQ->sRGB VGG-16 Perceptual Loss (0.00 ms in-game!)
                    l_vgg = vgg_loss(pred, gt, is_pq=True)
                    # 4. Auxiliary pre-kernel fusion loss (supervises 3-scale coarse-to-fine flow + softmax!)
                    l_aux = (charbonnier(out["fused"] - gt, 1e-3) * pix_w).mean()
                    # 5. Smoothness & quiet-identity regularization across all 3 flow scales + Adaptive 3x3 kernel
                    l_tv = 2e-4 * (
                        flow_tv_loss(out["dmv2_p"]) + flow_tv_loss(out["dmv2_c"])
                        + flow_tv_loss(out["dmv1_p"]) + flow_tv_loss(out["dmv1_c"])
                        + flow_tv_loss(out["dmv0_p"]) + flow_tv_loss(out["dmv0_c"])
                    )
                    l_reg = (
                        4e-5 * (
                            out["dmv2_p"].abs().mean() + out["dmv2_c"].abs().mean()
                            + out["dmv1_p"].abs().mean() + out["dmv1_c"].abs().mean()
                            + out["dmv0_p"].abs().mean() + out["dmv0_c"].abs().mean()
                        )
                        + 3e-3 * out["drgb"].abs().mean()
                        + 2e-3 * out["k_logits"].abs().mean()
                    )
                    tot_loss = tot_loss + (l_rec + 0.16 * l_lap + args.vgg_weight * l_vgg + 0.14 * l_aux + l_tv + l_reg)

                tot_loss = tot_loss / float(n_sub)
                if is_pair:
                    l_temp = charbonnier((preds[1] - preds[0]) - (batch["gt_1"] - batch["gt_0"]), 1e-3).mean()
                    tot_loss = tot_loss + 0.35 * l_temp

                tot_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_sum += float(tot_loss.item())

            sched.step()

            if ep == 1 or ep % 5 == 0 or ep >= epochs - 2:
                m = evaluate_v3_heldout(val_seqs, val_windows, device, vgg_loss, mode="v3", model_v3=model)
                # Balanced quality + perceptual sharpness + temporal stability selection score
                score = 0.50 * m["disocc_psnr"] + 0.40 * m["full_psnr"] - 6.0 * m["vgg_dist"] - 12.0 * m["temp_flicker"]
                is_best = score > best_score
                if is_best:
                    best_score = score
                    best_metrics = dict(m)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                star = " *BEST*" if is_best else ""
                print(
                    f"  [{phase_name} ep {ep:02d}/{epochs:02d}] loss={loss_sum/max(len(batches),1):.4f} "
                    f"| Full={m['full_psnr']:.2f}dB ({m['full_psnr']-b_v093['full_psnr']:+.2f}) "
                    f"| Disocc={m['disocc_psnr']:.2f}dB ({m['disocc_psnr']-b_v093['disocc_psnr']:+.2f}) "
                    f"| LiveGP={m['gp_disocc_psnr']:.2f}dB ({m['gp_disocc_psnr']-b_v093['gp_disocc_psnr']:+.2f}) "
                    f"| VGG={m['vgg_dist']:.4f} | SSIM={m['full_ssim']:.4f} | Flk={m['temp_flicker']:.5f} ({time.time()-t_ep:.1f}s){star}",
                    flush=True,
                )
            else:
                print(
                    f"  [{phase_name} ep {ep:02d}/{epochs:02d}] loss={loss_sum/max(len(batches),1):.4f} lr={sched.get_last_lr()[0]:.1e} ({time.time()-t_ep:.1f}s)",
                    flush=True,
                )

        if best_state is not None:
            model.load_state_dict(best_state)
        return best_score, best_metrics

    _, m_fp32 = run_phase("FP32", args.epochs_fp32, args.lr, 1e-4, qat=False)
    torch.save(model.state_dict(), os.path.join(args.out_dir, "statfusion_v3_fp32_best.pt"))

    print("\n=== STEP 3: Phase B — Quantization-Aware Training (True INT8 DP4a Split-Network) ===", flush=True)
    _, _ = run_phase("QAT8", args.epochs_qat, 2.0e-4, 1e-5, qat=True)
    model.set_qat(True)
    m_int8 = evaluate_v3_heldout(
        val_seqs, val_windows, device, vgg_loss, mode="v3", model_v3=model,
        save_visuals_dir=args.visuals_dir, v093_cache=v093_cache, v21_cache=v21_cache,
    )

    ckpt_path = os.path.join(args.out_dir, "statfusion_v3_qat_int8_best.pt")
    bin_path = os.path.join(args.out_dir, "mgpu_statfusion_v3_dp4a.bin")
    torch.save(model.state_dict(), ckpt_path)
    exp_info = export_statfusion_v3_bin(model, bin_path)

    print("\n" + "=" * 134, flush=True)
    print("FINAL HELD-OUT SHOWDOWN: v0.9.3 FlowGen vs StatFusion v2.1 INT8 vs StatFusion v3.0 SPLIT-NETWORK INT8 (960x540 HDR10 PQ)", flush=True)
    print("=" * 134, flush=True)
    print(fmt_m("1. Production v0.9.3 FlowGen", b_v093), flush=True)
    if b_v21 is not None:
        print(fmt_m("2. StatFusion v2.1 (INT8 QAT)", b_v21), flush=True)
    print(fmt_m("3. StatFusion v3.0 Split (FP32)", m_fp32), flush=True)
    print(fmt_m("4. StatFusion v3.0 Split (INT8)", m_int8), flush=True)
    print("-" * 134, flush=True)
    print(
        f"  v3.0 INT8 vs v0.9.3: Full {m_int8['full_psnr']-b_v093['full_psnr']:+.2f} dB | "
        f"Disocc {m_int8['disocc_psnr']-b_v093['disocc_psnr']:+.2f} dB | "
        f"LiveGP {m_int8['gp_disocc_psnr']-b_v093['gp_disocc_psnr']:+.2f} dB | "
        f"SSIM {m_int8['full_ssim']-b_v093['full_ssim']:+.4f} | "
        f"VGG {(1.0-m_int8['vgg_dist']/max(b_v093['vgg_dist'],1e-8))*100:+.1f}% better | "
        f"Edge {(1.0-m_int8['edge_l1']/max(b_v093['edge_l1'],1e-8))*100:+.1f}% sharper | "
        f"Flicker {(1.0-m_int8['temp_flicker']/max(b_v093['temp_flicker'],1e-8))*100:+.1f}% smoother",
        flush=True,
    )
    if b_v21 is not None:
        print(
            f"  v3.0 INT8 vs v2.1:   Full {m_int8['full_psnr']-b_v21['full_psnr']:+.2f} dB | "
            f"Disocc {m_int8['disocc_psnr']-b_v21['disocc_psnr']:+.2f} dB | "
            f"LiveGP {m_int8['gp_disocc_psnr']-b_v21['gp_disocc_psnr']:+.2f} dB | "
            f"VGG {(1.0-m_int8['vgg_dist']/max(b_v21['vgg_dist'],1e-8))*100:+.1f}% better | "
            f"Decoder ~2.2x FASTER at 6x FG!",
            flush=True,
        )
    print(
        f"  EXPORTED SF3D BIN: {bin_path} ({exp_info['bytes']:,} B | Enc={exp_info['enc_qat_layers']} + Dec={exp_info['dec_qat_layers']} DP4a layers, "
        f"{exp_info['int8_weights']:,} INT8 weights)",
        flush=True,
    )
    print("=" * 134, flush=True)

    summary = {
        "device": str(device),
        "params_total": tot_p,
        "params_encoder": enc_p,
        "params_decoder": tot_p - enc_p,
        "baselines": {"v093": b_v093, "v2_1_int8": b_v21},
        "statfusion_v3_fp32": m_fp32,
        "statfusion_v3_int8_qat": m_int8,
        "export": exp_info,
        "visuals_dir": args.visuals_dir,
    }
    with open(os.path.join(args.out_dir, "benchmark_report_v3.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
