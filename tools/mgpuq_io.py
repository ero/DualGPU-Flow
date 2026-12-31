#!/usr/bin/env python3
"""
MGPU Neural Studio — .mgpuq v1 Binary Quadruplet/Sequence Reader, Validator & Visualizer.
Exact 1:1 mirror of src/dataset_rec.cpp (MgpuqFileHeader + MgpuqFrameMeta + float16 ColZ/MV payload).
"""
from dataclasses import dataclass
import os
import struct
from typing import List, Tuple
import numpy as np
from PIL import Image

MGPQ_MAGIC = 0x5150474D  # "MGPQ"
HDR_FMT = "<10I64s64s32s"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 200 bytes
META_FMT = "<2Q4f2I"
META_SIZE = struct.calcsize(META_FMT)  # 40 bytes


@dataclass
class FrameMeta:
    frame_id: int
    qpc_ticks: int
    dt_ms: float
    mv_scale_x: float
    mv_scale_y: float
    mv_elapsed: float
    frame_flags: int

    @property
    def valid_depth(self) -> bool:
        return (self.frame_flags & 1) != 0

    @property
    def used_3d_mv(self) -> bool:
        return (self.frame_flags & 2) != 0

    @property
    def reset_frame(self) -> bool:
        return (self.frame_flags & 4) != 0


@dataclass
class MgpuqHeader:
    version: int
    num_frames: int
    width: int
    height: int
    full_width: int
    full_height: int
    color_dxgi_fmt: int
    flags: int
    game_exe: str
    tag: str
    mv_cal_name: str

    @property
    def has_depth(self) -> bool:
        return (self.flags & 1) != 0

    @property
    def has_3d_mv(self) -> bool:
        return (self.flags & 2) != 0

    @property
    def depth_inverted(self) -> bool:
        return (self.flags & 4) != 0

    @property
    def is_hdr10_pq(self) -> bool:
        return (self.flags & 8) != 0

    @property
    def is_scrgb(self) -> bool:
        return (self.flags & 16) != 0


@dataclass
class MgpuqSequence:
    path: str
    header: MgpuqHeader
    metas: List[FrameMeta]
    rgb: np.ndarray    # [N, H, W, 3] float32
    depth: np.ndarray  # [N, H, W]    float32 (sqrt_nearness in [0..1])
    mv: np.ndarray     # [N, H, W, 2] float32 (display-pixel Curr -> Prev)


def read_mgpuq_header(path: str) -> Tuple[MgpuqHeader, List[FrameMeta]]:
    """Fast metadata-only read (<0.2 ms) for browsing hundreds of sequences in Studio."""
    with open(path, "rb") as f:
        raw_h = f.read(HDR_SIZE)
        if len(raw_h) != HDR_SIZE:
            raise ValueError(f"Truncated header in {path}")
        vals = struct.unpack(HDR_FMT, raw_h)
        if vals[0] != MGPQ_MAGIC:
            raise ValueError(f"Invalid magic 0x{vals[0]:08X} in {path}")
        hdr = MgpuqHeader(
            version=vals[1],
            num_frames=vals[2],
            width=vals[3],
            height=vals[4],
            full_width=vals[5],
            full_height=vals[6],
            color_dxgi_fmt=vals[7],
            flags=vals[8],
            game_exe=vals[10].split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
            tag=vals[11].split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
            mv_cal_name=vals[12].split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        )
        metas: List[FrameMeta] = []
        for _ in range(hdr.num_frames):
            rm = f.read(META_SIZE)
            if len(rm) != META_SIZE:
                raise ValueError(f"Truncated frame meta in {path}")
            mv_t = struct.unpack(META_FMT, rm)
            metas.append(FrameMeta(
                frame_id=mv_t[0], qpc_ticks=mv_t[1], dt_ms=mv_t[2],
                mv_scale_x=mv_t[3], mv_scale_y=mv_t[4], mv_elapsed=mv_t[5],
                frame_flags=mv_t[6],
            ))
        return hdr, metas


def read_mgpuq(path: str, as_float32: bool = True) -> MgpuqSequence:
    """Full sequence load (~5 ms on NVMe for 6 frames @ 960x540)."""
    hdr, metas = read_mgpuq_header(path)
    n, h, w = hdr.num_frames, hdr.height, hdr.width
    colz_elems = h * w * 4
    mv_elems = h * w * 2
    colz_bytes = colz_elems * 2
    mv_bytes = mv_elems * 2

    rgb_list = []
    dep_list = []
    mv_list = []
    with open(path, "rb") as f:
        f.seek(HDR_SIZE + n * META_SIZE)
        for _ in range(n):
            cz = np.frombuffer(f.read(colz_bytes), dtype=np.float16).reshape(h, w, 4)
            mv = np.frombuffer(f.read(mv_bytes), dtype=np.float16).reshape(h, w, 2)
            if as_float32:
                cz = cz.astype(np.float32)
                mv = mv.astype(np.float32)
            rgb_list.append(cz[..., :3])
            dep_list.append(cz[..., 3])
            mv_list.append(mv)

    return MgpuqSequence(
        path=path,
        header=hdr,
        metas=metas,
        rgb=np.stack(rgb_list, axis=0),
        depth=np.stack(dep_list, axis=0),
        mv=np.stack(mv_list, axis=0),
    )


def check_continuity(metas: List[FrameMeta]) -> Tuple[bool, str]:
    """Verifies monotonic consecutive frames (zero dropped frames, zero resets)."""
    if len(metas) < 4:
        return False, f"too short ({len(metas)})"
    gaps = 0
    resets = 0
    for i in range(len(metas)):
        if metas[i].reset_frame:
            resets += 1
        if i > 0:
            step = metas[i].frame_id - metas[i - 1].frame_id
            if step != 1:
                gaps += 1
    dts = [m.dt_ms for m in metas[1:] if m.dt_ms > 0.1]
    mean_dt = float(np.mean(dts)) if dts else 0.0
    fps = (1000.0 / mean_dt) if mean_dt > 0.1 else 0.0
    if gaps == 0 and resets == 0:
        return True, f"CLEAN ({len(metas)}f @ {fps:.1f} base FPS)"
    return False, f"gaps={gaps} resets={resets} ({fps:.1f} FPS)"


def compute_difficulty_stats(seq: MgpuqSequence) -> dict:
    """Data Science quality & Hard-Example Mining score for a captured sequence."""
    n = seq.header.num_frames
    mv_mag = np.linalg.norm(seq.mv, axis=-1)  # [N, H, W]
    # Depth edge energy (high when close pedestrians / foreground objects cross background!)
    dz_x = np.abs(seq.depth[:, :, 1:] - seq.depth[:, :, :-1])
    dz_y = np.abs(seq.depth[:, 1:, :] - seq.depth[:, :-1, :])
    depth_edges = float(np.mean(dz_x > 0.08) + np.mean(dz_y > 0.08)) * 50.0
    # Frame-to-frame temporal motion energy
    if n >= 2:
        mad = float(np.mean(np.abs(seq.rgb[1:] - seq.rgb[:-1]))) * 255.0
    else:
        mad = 0.0
    mean_mv = float(np.mean(mv_mag[1:])) if n >= 2 else float(np.mean(mv_mag))
    p95_mv = float(np.percentile(mv_mag[1:], 95)) if n >= 2 else float(np.percentile(mv_mag, 95))
    nan_cnt = int(np.isnan(seq.rgb).sum() + np.isnan(seq.depth).sum() + np.isnan(seq.mv).sum())
    depth_valid = bool(float(np.std(seq.depth)) > 0.005)
    # Hard-Example score [0..100]: rewards large motion + strong depth discontinuities (close moving objects!)
    hard_score = min(100.0, mean_mv * 1.8 + p95_mv * 0.7 + depth_edges * 14.0)
    ok_cont, cont_str = check_continuity(seq.metas)
    return {
        "continuity_ok": ok_cont,
        "continuity_str": cont_str,
        "depth_valid": depth_valid,
        "mean_mv_px": mean_mv,
        "p95_mv_px": p95_mv,
        "depth_edge_pct": depth_edges,
        "rgb_mad": mad,
        "nan_count": nan_cnt,
        "hard_score": hard_score,
    }


def rgb_to_display_u8(rgb: np.ndarray, is_scrgb: bool = False, is_pq: bool = False) -> np.ndarray:
    """Converts raw PQ/scRGB/SDR float32 RGB to crisp displayable uint8 sRGB (preview only; training uses raw data)."""
    x = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
    if is_scrgb or float(np.percentile(x, 99.5)) > 1.35:
        x = np.maximum(x, 0.0)
        x = x / (1.0 + x)
        x = np.power(np.clip(x, 0.0, 1.0), 1.0 / 2.2)
    elif is_pq:
        # ST.2084 PQ EOTF -> normalized 250-nit paper white -> Reinhard -> sRGB for crisp Studio preview!
        m1 = 0.1593017578125
        m2 = 78.84375
        c1 = 0.8359375
        c2 = 18.8515625
        c3 = 18.6875
        p = np.power(np.clip(x, 0.0, 1.0), 1.0 / m2)
        lin = np.power(np.maximum(p - c1, 0.0) / np.maximum(c2 - c3 * p, 1e-6), 1.0 / m1)
        lin = lin * 40.0  # 10000 nits / 250 nits
        lin = lin / (1.0 + lin)
        x = np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2)
    else:
        x = np.clip(x, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def depth_to_colormap_u8(depth: np.ndarray) -> np.ndarray:
    """Renders sqrt(nearness) [0..1] into a crisp high-contrast turbo/inferno-like heatmap."""
    d = np.clip(np.nan_to_num(depth, nan=0.0), 0.0, 1.0)
    # Contrast stretch around active depth percentiles so close pedestrians pop vividly!
    lo = float(np.percentile(d, 2))
    hi = float(np.percentile(d, 99))
    if hi > lo + 0.02:
        d = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    r = np.clip(1.6 * d - 0.25, 0.0, 1.0)
    g = np.clip(np.sin(d * np.pi) * 1.1, 0.0, 1.0)
    b = np.clip(1.0 - 1.4 * d, 0.0, 1.0)
    out = np.stack([r, g, b], axis=-1)
    return (out * 255.0 + 0.5).astype(np.uint8)


def mv_to_flow_wheel_u8(mv: np.ndarray, max_px: float = 32.0) -> np.ndarray:
    """Standard Middlebury/Sintel HSV color wheel visualization for 2D motion vectors."""
    u = np.nan_to_num(mv[..., 0], nan=0.0)
    v = np.nan_to_num(mv[..., 1], nan=0.0)
    mag = np.clip(np.sqrt(u * u + v * v) / max(max_px, 1.0), 0.0, 1.0)
    ang = (np.arctan2(v, u) + np.pi) / (2.0 * np.pi)  # [0..1]
    h6 = ang * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    q = 1.0 - f
    r = np.choose(i, [1.0, q, 0.0, 0.0, f, 1.0])
    g = np.choose(i, [f, 1.0, 1.0, q, 0.0, 0.0])
    b = np.choose(i, [0.0, 0.0, f, 1.0, 1.0, q])
    rgb = np.stack([r, g, b], axis=-1) * mag[..., None]
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def render_diagnostic_sheet(seq: MgpuqSequence, out_png: str, frame_idx: int = 2) -> str:
    """Saves a 2x2 diagnostic verification sheet: Frame k RGB | Frame k+1 RGB | Depth | 3D-MV Flow."""
    n = seq.header.num_frames
    k = max(0, min(frame_idx, n - 1))
    k2 = min(k + 1, n - 1)
    im_a = Image.fromarray(rgb_to_display_u8(seq.rgb[k], seq.header.is_scrgb))
    im_b = Image.fromarray(rgb_to_display_u8(seq.rgb[k2], seq.header.is_scrgb))
    im_d = Image.fromarray(depth_to_colormap_u8(seq.depth[k]))
    im_m = Image.fromarray(mv_to_flow_wheel_u8(seq.mv[k], max_px=28.0))
    w, h = im_a.size
    canvas = Image.new("RGB", (w * 2 + 4, h * 2 + 4), (16, 18, 24))
    canvas.paste(im_a, (0, 0))
    canvas.paste(im_b, (w + 4, 0))
    canvas.paste(im_d, (0, h + 4))
    canvas.paste(im_m, (w + 4, h + 4))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png)
    return out_png
