#!/usr/bin/env python3
"""
MGPU Neural Studio v1.0 — Companion App for Per-Game Quadruplet Capture, Inspection, QAT INT8 Training & A/B Deploy.
Runs cleanly beside ANY bridged DX12 game (Cyberpunk 2077, Witcher 3, STALKER 2, Atomfall, ...).
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time

# Auto-locate Tcl/Tk libraries from base Python when launched from a Windows .venv!
_tcl_root = os.path.join(getattr(sys, "base_prefix", sys.prefix), "tcl")
if os.path.isdir(os.path.join(_tcl_root, "tcl8.6")) and "TCL_LIBRARY" not in os.environ:
    os.environ["TCL_LIBRARY"] = os.path.join(_tcl_root, "tcl8.6")
if os.path.isdir(os.path.join(_tcl_root, "tk8.6")) and "TK_LIBRARY" not in os.environ:
    os.environ["TK_LIBRARY"] = os.path.join(_tcl_root, "tk8.6")

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TOOLS_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import mgpuq_io as mq

DATASET_ROOT = os.path.join(os.path.expanduser("~"), "MGPU_Datasets")
BEACON_PATH = os.path.join(DATASET_ROOT, "_live_game.json")
CMD_PATH = os.path.join(DATASET_ROOT, "_rec_cmd.txt")
MILESTONE_V093 = os.environ.get("MGPU_MILESTONE_V093", os.path.join(REPO_DIR, "milestones", "v0.9.3_NeuralWarp_VerifiedGood"))

BG_DARK = "#0f131a"
BG_CARD = "#161c26"
BG_ELEV = "#1d2533"
FG_TEXT = "#e6edf5"
FG_DIM  = "#8b9bb0"
ACCENT_CYAN = "#2dd4bf"
ACCENT_BLUE = "#38bdf8"
ACCENT_AMBER = "#fbbf24"
ACCENT_RED = "#f87171"
ACCENT_GREEN = "#4ade80"


class MgpuNeuralStudio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MGPU Neural Studio v1.0  —  Quadruplet Capture & DP4a Model Trainer")
        self.geometry("1260x820")
        self.minsize(1080, 700)
        self.configure(bg=BG_DARK)

        os.makedirs(DATASET_ROOT, exist_ok=True)

        self.live_info = None
        self.auto_running = False
        self.current_seq = None
        self.current_frame_idx = 0
        self.view_mode = tk.StringVar(value="RGB")
        self.tag_var = tk.StringVar(value="close_pedestrian")
        self.frames_var = tk.IntVar(value=6)
        self.auto_sec_var = tk.DoubleVar(value=2.5)
        self.game_filter_var = tk.StringVar(value="ALL")
        self.train_mode_var = tk.StringVar(value="per_game")
        self.replay_mix_var = tk.IntVar(value=30)

        self._photo_ref = None
        self._seq_files = []
        self._train_proc = None

        self._setup_style()
        self._build_ui()
        self._refresh_dataset_list()
        self._poll_live_beacon()

    def _setup_style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure("TFrame", background=BG_DARK)
        st.configure("Card.TFrame", background=BG_CARD)
        st.configure("TLabel", background=BG_DARK, foreground=FG_TEXT, font=("Segoe UI", 10))
        st.configure("Card.TLabel", background=BG_CARD, foreground=FG_TEXT, font=("Segoe UI", 10))
        st.configure("Dim.TLabel", background=BG_CARD, foreground=FG_DIM, font=("Segoe UI", 9))
        st.configure("Title.TLabel", background=BG_DARK, foreground=ACCENT_CYAN, font=("Segoe UI", 14, "bold"))
        st.configure("TNotebook", background=BG_DARK, borderwidth=0)
        st.configure("TNotebook.Tab", background=BG_ELEV, foreground=FG_DIM, padding=(14, 7), font=("Segoe UI", 10, "bold"))
        st.map("TNotebook.Tab", background=[("selected", BG_CARD)], foreground=[("selected", ACCENT_CYAN)])
        st.configure("Treeview", background=BG_ELEV, foreground=FG_TEXT, fieldbackground=BG_ELEV, rowheight=26, font=("Consolas", 9))
        st.configure("Treeview.Heading", background=BG_CARD, foreground=ACCENT_BLUE, font=("Segoe UI", 9, "bold"))

    def _build_ui(self):
        # Top live status bar
        top = tk.Frame(self, bg=BG_CARD, padx=14, pady=10, highlightbackground="#263244", highlightthickness=1)
        top.pack(fill="x", padx=12, pady=(10, 6))

        tk.Label(top, text="MGPU NEURAL STUDIO", bg=BG_CARD, fg=ACCENT_CYAN, font=("Segoe UI", 13, "bold")).pack(side="left")
        self.lbl_status = tk.Label(top, text="  ●  Čakam na aktivno igro z MGPU Bridge...", bg=BG_CARD, fg=ACCENT_AMBER, font=("Segoe UI", 10, "bold"))
        self.lbl_status.pack(side="left", padx=14)

        self.lbl_meta = tk.Label(top, text="", bg=BG_CARD, fg=FG_DIM, font=("Consolas", 9))
        self.lbl_meta.pack(side="right")

        # Tabs
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=12, pady=(4, 10))

        self.tab_cap = tk.Frame(nb, bg=BG_DARK)
        self.tab_train = tk.Frame(nb, bg=BG_DARK)
        self.tab_deploy = tk.Frame(nb, bg=BG_DARK)
        nb.add(self.tab_cap, text="  1. Zajem & Pregled (Quadruplets)  ")
        nb.add(self.tab_train, text="  2. QAT INT8 Treniranje / Fine-Tune  ")
        nb.add(self.tab_deploy, text="  3. A/B Namestitev & Varen Rollback  ")

        self._build_capture_tab()
        self._build_train_tab()
        self._build_deploy_tab()

    # ---------------- TAB 1: CAPTURE & INSPECTOR ----------------
    def _build_capture_tab(self):
        # Action ribbon
        bar = tk.Frame(self.tab_cap, bg=BG_CARD, padx=12, pady=10, highlightbackground="#263244", highlightthickness=1)
        bar.pack(fill="x", padx=6, pady=6)

        tk.Label(bar, text="Oznaka prizora:", bg=BG_CARD, fg=FG_DIM, font=("Segoe UI", 9)).pack(side="left")
        tag_cb = ttk.Combobox(bar, textvariable=self.tag_var, width=18,
                              values=["close_pedestrian", "mouse_turn", "hair_foliage", "reflections", "crowd_street", "hud_motion", "general"])
        tag_cb.pack(side="left", padx=(6, 12))

        tk.Label(bar, text="Sličic:", bg=BG_CARD, fg=FG_DIM, font=("Segoe UI", 9)).pack(side="left")
        tk.Spinbox(bar, from_=4, to=12, textvariable=self.frames_var, width=3, bg=BG_ELEV, fg=FG_TEXT,
                   insertbackground=FG_TEXT, relief="flat").pack(side="left", padx=(4, 14))

        tk.Button(bar, text="● ZAJEMI ČETVERČEK ZDAJ (F10 v igri)", command=self._cmd_capture_now,
                  bg="#0d9488", fg="#ffffff", activebackground="#14b8a6", font=("Segoe UI", 10, "bold"),
                  relief="flat", padx=14, pady=5, cursor="hand2").pack(side="left", padx=(0, 12))

        tk.Label(bar, text="Avto interval (s):", bg=BG_CARD, fg=FG_DIM, font=("Segoe UI", 9)).pack(side="left")
        tk.Spinbox(bar, from_=1.0, to=15.0, increment=0.5, textvariable=self.auto_sec_var, width=4,
                   bg=BG_ELEV, fg=FG_TEXT, insertbackground=FG_TEXT, relief="flat").pack(side="left", padx=(4, 8))

        self.btn_auto = tk.Button(bar, text="▶ Začni Avto-Zajem", command=self._cmd_toggle_auto,
                                  bg="#2563eb", fg="#ffffff", activebackground="#3b82f6", font=("Segoe UI", 9, "bold"),
                                  relief="flat", padx=12, pady=5, cursor="hand2")
        self.btn_auto.pack(side="left", padx=(0, 12))

        tk.Button(bar, text="↻ Osveži seznam", command=self._refresh_dataset_list,
                  bg=BG_ELEV, fg=FG_TEXT, relief="flat", padx=10, pady=5, cursor="hand2").pack(side="right")

        # Main split: Left = captured list, Right = Visual Inspector
        body = tk.Frame(self.tab_cap, bg=BG_DARK)
        body.pack(fill="both", expand=True, padx=6, pady=(2, 6))

        left = tk.Frame(body, bg=BG_CARD, width=470, highlightbackground="#263244", highlightthickness=1)
        left.pack(side="left", fill="y", padx=(0, 6))
        left.pack_propagate(False)

        filt = tk.Frame(left, bg=BG_CARD, padx=8, pady=6)
        filt.pack(fill="x")
        tk.Label(filt, text="Igra:", bg=BG_CARD, fg=FG_DIM).pack(side="left")
        self.cb_game = ttk.Combobox(filt, textvariable=self.game_filter_var, state="readonly", width=20)
        self.cb_game.pack(side="left", padx=6)
        self.cb_game.bind("<<ComboboxSelected>>", lambda _e: self._refresh_dataset_list())
        self.lbl_count = tk.Label(filt, text="0 sekvenc", bg=BG_CARD, fg=ACCENT_CYAN, font=("Segoe UI", 9, "bold"))
        self.lbl_count.pack(side="right")

        cols = ("game", "tag", "frames", "mv", "status")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("game", text="Igra")
        self.tree.heading("tag", text="Oznaka")
        self.tree.heading("frames", text="F")
        self.tree.heading("mv", text="MV")
        self.tree.heading("status", text="Kontinuiteta")
        self.tree.column("game", width=110)
        self.tree.column("tag", width=118)
        self.tree.column("frames", width=32, anchor="center")
        self.tree.column("mv", width=54, anchor="center")
        self.tree.column("status", width=135)
        self.tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self.tree.bind("<<TreeviewSelect>>", self._on_select_seq)

        lbtns = tk.Frame(left, bg=BG_CARD, padx=8, pady=6)
        lbtns.pack(fill="x")
        tk.Button(lbtns, text="🗑 Izbriši izbrano", command=self._delete_selected,
                  bg="#7f1d1d", fg="#fecaca", relief="flat", padx=10, pady=4, cursor="hand2").pack(side="left")
        tk.Button(lbtns, text="📂 Odpri mapo", command=lambda: os.startfile(DATASET_ROOT),
                  bg=BG_ELEV, fg=FG_TEXT, relief="flat", padx=10, pady=4, cursor="hand2").pack(side="right")

        # Right: Visual Inspector
        right = tk.Frame(body, bg=BG_CARD, highlightbackground="#263244", highlightthickness=1)
        right.pack(side="right", fill="both", expand=True)

        rtop = tk.Frame(right, bg=BG_CARD, padx=10, pady=8)
        rtop.pack(fill="x")
        tk.Label(rtop, text="Pogled:", bg=BG_CARD, fg=FG_DIM).pack(side="left")
        for m in ("RGB", "Depth", "3D-MV Flow", "2x2 Vse"):
            tk.Radiobutton(rtop, text=m, variable=self.view_mode, value=m, command=self._render_current_frame,
                           bg=BG_CARD, fg=FG_TEXT, selectcolor=BG_ELEV, activebackground=BG_CARD,
                           activeforeground=ACCENT_CYAN, font=("Segoe UI", 9, "bold")).pack(side="left", padx=6)

        self.lbl_seq_stats = tk.Label(rtop, text="Izberi zajeto sekvenco na levi.", bg=BG_CARD, fg=ACCENT_BLUE, font=("Consolas", 9))
        self.lbl_seq_stats.pack(side="right")

        self.canvas_lbl = tk.Label(right, bg="#080b10", text="Ni izbrane sekvence.\n\nZaženi igro in pritisni Num 5 (ročni zajem), Num 2 (Auto-Capture) ali gumb 'ZAJEMI ČETVERČEK ZDAJ'.",
                                   fg=FG_DIM, font=("Segoe UI", 11))
        self.canvas_lbl.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        scrub = tk.Frame(right, bg=BG_CARD, padx=10, pady=8)
        scrub.pack(fill="x")
        tk.Label(scrub, text="Sličica v četverčku:", bg=BG_CARD, fg=FG_DIM).pack(side="left")
        self.scale_frame = tk.Scale(scrub, from_=0, to=5, orient="horizontal", command=self._on_scrub,
                                    bg=BG_CARD, fg=FG_TEXT, troughcolor=BG_ELEV, highlightthickness=0, length=280)
        self.scale_frame.pack(side="left", padx=8)
        self.lbl_frame_info = tk.Label(scrub, text="", bg=BG_CARD, fg=FG_TEXT, font=("Consolas", 9))
        self.lbl_frame_info.pack(side="left", padx=8)

    # ---------------- TAB 2: TRAINING ----------------
    def _build_train_tab(self):
        card = tk.Frame(self.tab_train, bg=BG_CARD, padx=16, pady=14, highlightbackground="#263244", highlightthickness=1)
        card.pack(fill="x", padx=8, pady=8)

        tk.Label(card, text="QAT INT8 StatFusion-DP4a v2.0 — Samonadzorovano učenje iz realnih četverčkov",
                 bg=BG_CARD, fg=ACCENT_CYAN, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Label(card, text="Uči se neposredno iz resničnih zaporedij (F₀..F₅ + Depth + 3D MV) brez ročnega označevanja:\n"
                            "• (F₀, F₂) → realni F₁ (t=0.50)  |  (F₀, F₃) → realna F₁ (t=0.33) + F₂ (t=0.67) + Temporal Flicker Loss\n"
                            "• Hard-Example Mining samodejno fokusira 70 % izrezov na bližnje pešce, globinske skoke in hitre obrate miške.",
                 bg=BG_CARD, fg=FG_DIM, justify="left", font=("Segoe UI", 9)).pack(anchor="w", pady=(4, 10))

        row = tk.Frame(card, bg=BG_CARD)
        row.pack(fill="x", pady=4)
        tk.Radiobutton(row, text="Per-Game Fine-Tune (prilagodi trenutni igri + Replay buffer)", variable=self.train_mode_var,
                       value="per_game", bg=BG_CARD, fg=FG_TEXT, selectcolor=BG_ELEV).pack(side="left", padx=(0, 16))
        tk.Radiobutton(row, text="Univerzalni osnovni model (vse zajete igre skupaj)", variable=self.train_mode_var,
                       value="universal", bg=BG_CARD, fg=FG_TEXT, selectcolor=BG_ELEV).pack(side="left")

        row2 = tk.Frame(card, bg=BG_CARD)
        row2.pack(fill="x", pady=(8, 4))
        tk.Label(row2, text="Delež univerzalnega spomina (Replay %):", bg=BG_CARD, fg=FG_DIM).pack(side="left")
        tk.Spinbox(row2, from_=0, to=50, increment=5, textvariable=self.replay_mix_var, width=4,
                   bg=BG_ELEV, fg=FG_TEXT, relief="flat").pack(side="left", padx=8)

        tk.Button(row2, text="▶ Zaženi QAT INT8 Treniranje + Validacijo", command=self._start_training,
                  bg="#0d9488", fg="#ffffff", font=("Segoe UI", 10, "bold"), relief="flat", padx=14, pady=5, cursor="hand2").pack(side="right")

        log_card = tk.Frame(self.tab_train, bg=BG_CARD, padx=10, pady=10, highlightbackground="#263244", highlightthickness=1)
        log_card.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        tk.Label(log_card, text="Dnevnik treniranja in Held-Out validacijskih metrik (PSNR / SSIM / Temporal Flicker):",
                 bg=BG_CARD, fg=ACCENT_BLUE, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 4))
        self.txt_log = tk.Text(log_card, bg="#080b10", fg="#cbd5e1", font=("Consolas", 9), relief="flat", state="normal")
        self.txt_log.pack(fill="both", expand=True)
        self._log("MGPU Neural Studio pripravljen.\nKorak 1: Zajemi vsaj 30–100 četverčkov v igri (F10 ali Avto-Zajem).\n"
                  "Korak 2: Zaženi QAT INT8 StatFusion v2.0 treniranje (pripravlja se v naslednji fazi).")

    # ---------------- TAB 3: DEPLOY & ROLLBACK ----------------
    def _build_deploy_tab(self):
        card = tk.Frame(self.tab_deploy, bg=BG_CARD, padx=16, pady=14, highlightbackground="#263244", highlightthickness=1)
        card.pack(fill="x", padx=8, pady=8)

        tk.Label(card, text="Varna namestitev modela v igro & Takojšen Rollback na v0.9.3-good",
                 bg=BG_CARD, fg=ACCENT_CYAN, font=("Segoe UI", 12, "bold")).pack(anchor="w")

        self.lbl_deploy_info = tk.Label(card, text="Aktivna mapa igre: (čakam na zaznavo igre...)",
                                        bg=BG_CARD, fg=FG_TEXT, font=("Consolas", 9), justify="left")
        self.lbl_deploy_info.pack(anchor="w", pady=(8, 10))

        brow = tk.Frame(card, bg=BG_CARD)
        brow.pack(fill="x")
        tk.Button(brow, text="🛡 Obnovi zaklenjeni v0.9.3-good (binarka + uteži)", command=self._rollback_v093,
                  bg="#b45309", fg="#ffffff", font=("Segoe UI", 10, "bold"), relief="flat", padx=14, pady=6, cursor="hand2").pack(side="left")

    # ---------------- ACTIONS ----------------
    def _write_cmd(self, line: str):
        os.makedirs(DATASET_ROOT, exist_ok=True)
        tmp = CMD_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(line.strip() + "\n")
        os.replace(tmp, CMD_PATH)

    def _cmd_capture_now(self):
        nf = max(4, min(12, int(self.frames_var.get())))
        tag = self.tag_var.get().strip() or "studio"
        self._write_cmd(f"CAPTURE|{nf}|{tag}")
        self._log(f"[CMD] Poslan zahtevek za zajem: CAPTURE|{nf}|{tag}")
        self.after(1600, self._refresh_dataset_list)

    def _cmd_toggle_auto(self):
        if not self.auto_running:
            nf = max(4, min(12, int(self.frames_var.get())))
            iv_ms = int(max(0.8, float(self.auto_sec_var.get())) * 1000)
            tag = self.tag_var.get().strip() or "auto_walk"
            self._write_cmd(f"AUTO|{nf}|{iv_ms}|{tag}")
            self.auto_running = True
            self.btn_auto.configure(text="■ Ustavi Avto-Zajem", bg="#dc2626")
            self._log(f"[CMD] Avto-zajem ZAGNAN: vsakih {iv_ms} ms po {nf} sličic (tag={tag})")
        else:
            self._write_cmd("STOP")
            self.auto_running = False
            self.btn_auto.configure(text="▶ Začni Avto-Zajem", bg="#2563eb")
            self._log("[CMD] Avto-zajem USTAVLJEN.")

    def _poll_live_beacon(self):
        try:
            if os.path.exists(BEACON_PATH):
                age = time.time() - os.path.getmtime(BEACON_PATH)
                with open(BEACON_PATH, "r", encoding="utf-8") as f:
                    info = json.load(f)
                self.live_info = info
                if age < 6.0:
                    mv_s = "3D-MV LOCKED" if info.get("mv_locked") else "OptFlow"
                    dp_s = "DP4a ON" if info.get("dp4a_active") else "DP4a OFF"
                    rec_s = " [SNEMAM!]" if info.get("burst_active") else (" [AVTO]" if info.get("auto_active") else "")
                    self.lbl_status.configure(
                        text=f"  ●  POVEZANO: {info.get('exe')} ({info.get('full_w')}x{info.get('full_h')} -> rec {info.get('rec_w')}x{info.get('rec_h')}){rec_s}",
                        fg=ACCENT_GREEN
                    )
                    self.lbl_meta.configure(text=f"{mv_s}  |  {dp_s}  |  Zajetih v seji: {info.get('saved_count', 0)}")
                    gdir = info.get("game_dir", "")
                    if gdir:
                        wpath = os.path.join(gdir, "mgpu_refiner_dp4a.bin")
                        wstat = f"{os.path.getsize(wpath)} B" if os.path.exists(wpath) else "manjka"
                        self.lbl_deploy_info.configure(text=f"Aktivna mapa igre: {gdir}\nTrenutni DP4a model (mgpu_refiner_dp4a.bin): {wstat}")
                    if info.get("saved_count", 0) > len(self._seq_files):
                        self._refresh_dataset_list()
                else:
                    self.lbl_status.configure(text=f"  ○  Zadnja igra: {info.get('exe')} (ni aktivna)", fg=ACCENT_AMBER)
        except Exception:
            pass
        self.after(1000, self._poll_live_beacon)

    def _refresh_dataset_list(self):
        games = sorted([d for d in os.listdir(DATASET_ROOT) if os.path.isdir(os.path.join(DATASET_ROOT, d)) and not d.startswith("_")])
        self.cb_game["values"] = ["ALL"] + games
        sel_game = self.game_filter_var.get()
        if sel_game != "ALL" and sel_game not in games:
            sel_game = "ALL"
            self.game_filter_var.set("ALL")

        pattern = os.path.join(DATASET_ROOT, "*" if sel_game == "ALL" else sel_game, "*.mgpuq")
        files = sorted(glob.glob(pattern), reverse=True)
        self._seq_files = files

        for item in self.tree.get_children():
            self.tree.delete(item)

        for idx, p in enumerate(files):
            try:
                hdr, metas = mq.read_mgpuq_header(p)
                ok, cstr = mq.check_continuity(metas)
                mv_tag = "3D-MV" if hdr.has_3d_mv else "OptFl"
                gstem = os.path.basename(os.path.dirname(p))
                self.tree.insert("", "end", iid=str(idx), values=(gstem, hdr.tag, hdr.num_frames, mv_tag, cstr))
            except Exception as ex:
                self.tree.insert("", "end", iid=str(idx), values=(os.path.basename(p), "ERR", 0, "-", str(ex)[:20]))

        self.lbl_count.configure(text=f"{len(files)} sekvenc")

    def _on_select_seq(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if idx < 0 or idx >= len(self._seq_files):
            return
        path = self._seq_files[idx]
        try:
            self.current_seq = mq.read_mgpuq(path)
            stats = mq.compute_difficulty_stats(self.current_seq)
            self.current_frame_idx = min(2, self.current_seq.header.num_frames - 1)
            self.scale_frame.configure(to=max(0, self.current_seq.header.num_frames - 1))
            self.scale_frame.set(self.current_frame_idx)
            self.lbl_seq_stats.configure(
                text=f"HardScore={stats['hard_score']:.0f}/100 | MV mean={stats['mean_mv_px']:.1f}px p95={stats['p95_mv_px']:.1f}px | "
                     f"DepthEdge={stats['depth_edge_pct']:.1f}% | NaN={stats['nan_count']}"
            )
            self._render_current_frame()
        except Exception as ex:
            messagebox.showerror("Napaka pri branju .mgpuq", str(ex))

    def _on_scrub(self, val):
        self.current_frame_idx = int(val)
        self._render_current_frame()

    def _render_current_frame(self):
        if self.current_seq is None:
            return
        seq = self.current_seq
        k = max(0, min(self.current_frame_idx, seq.header.num_frames - 1))
        mode = self.view_mode.get()
        is_pq = seq.header.is_hdr10_pq or (seq.header.color_dxgi_fmt == 24)
        if mode == "RGB":
            arr = mq.rgb_to_display_u8(seq.rgb[k], seq.header.is_scrgb, is_pq)
        elif mode == "Depth":
            arr = mq.depth_to_colormap_u8(seq.depth[k])
        elif mode == "3D-MV Flow":
            arr = mq.mv_to_flow_wheel_u8(seq.mv[k], max_px=28.0)
        else:
            # 2x2 overview
            k2 = min(k + 1, seq.header.num_frames - 1)
            a = mq.rgb_to_display_u8(seq.rgb[k], seq.header.is_scrgb, is_pq)
            b = mq.rgb_to_display_u8(seq.rgb[k2], seq.header.is_scrgb, is_pq)
            d = mq.depth_to_colormap_u8(seq.depth[k])
            m = mq.mv_to_flow_wheel_u8(seq.mv[k], max_px=28.0)
            arr = np.concatenate([np.concatenate([a, b], axis=1), np.concatenate([d, m], axis=1)], axis=0)

        im = Image.fromarray(arr)
        cw = max(560, self.canvas_lbl.winfo_width() - 12)
        ch = max(340, self.canvas_lbl.winfo_height() - 12)
        im.thumbnail((cw, ch), Image.Resampling.BILINEAR)
        self._photo_ref = ImageTk.PhotoImage(im)
        self.canvas_lbl.configure(image=self._photo_ref, text="")

        fm = seq.metas[k]
        self.lbl_frame_info.configure(
            text=f"F{k}/{seq.header.num_frames-1} | fid={fm.frame_id} | dt={fm.dt_ms:.1f}ms | "
                 f"MV=({fm.mv_scale_x:.0f},{fm.mv_scale_y:.0f}) el={fm.mv_elapsed:.1f} | cal={seq.header.mv_cal_name}"
        )

    def _delete_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        path = self._seq_files[idx]
        if messagebox.askyesno("Izbriši sekvenco", f"Trajno izbrišem:\n{os.path.basename(path)}?"):
            try:
                os.remove(path)
                self.current_seq = None
                self.canvas_lbl.configure(image="", text="Izbrisano.")
                self._refresh_dataset_list()
            except Exception as ex:
                messagebox.showerror("Napaka", str(ex))

    def _start_training(self):
        trainer = os.path.join(TOOLS_DIR, "train_statfusion_v2.py")
        if not os.path.exists(trainer):
            self._log("[INFO] Trener `tools/train_statfusion_v2.py` (Korak 2) še ni ustvarjen — najprej zajemi realne četverčke v Tabu 1!")
            messagebox.showinfo("Korak 2 sledi", "Zajemalnik (Korak 1) je aktiven! Ko zajameš realne četverčke, bomo zgradili `train_statfusion_v2.py` (Korak 2) za QAT INT8 treniranje.")
            return
        if self._train_proc and self._train_proc.poll() is None:
            messagebox.showwarning("Treniranje že teče", "Počakaj, da se trenutno treniranje konča.")
            return
        cmd = [sys.executable, trainer, "--dataset", DATASET_ROOT, "--mode", self.train_mode_var.get(),
               "--replay-pct", str(self.replay_mix_var.get())]
        if self.game_filter_var.get() != "ALL":
            cmd += ["--game", self.game_filter_var.get()]
        self._log(f"[TRAIN] Zaganjam: {' '.join(cmd)}")
        threading.Thread(target=self._run_train_bg, args=(cmd,), daemon=True).start()

    def _run_train_bg(self, cmd):
        try:
            self._train_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in self._train_proc.stdout:
                self.after(0, self._log, line.rstrip())
            rc = self._train_proc.wait()
            self.after(0, self._log, f"[TRAIN] Končano (exit={rc}).")
        except Exception as ex:
            self.after(0, self._log, f"[ERR] {ex}")

    def _rollback_v093(self):
        if not self.live_info or not self.live_info.get("game_dir"):
            messagebox.showwarning("Ni ciljne igre", "Zaženi igro ali najprej poveži ciljno mapo igre.")
            return
        gdir = self.live_info["game_dir"]
        src_dll = os.path.join(MILESTONE_V093, "nvngx.dll_mgpu_bridge.addon64")
        src_bin = os.path.join(MILESTONE_V093, "mgpu_refiner_dp4a.bin")
        if not os.path.exists(src_dll):
            messagebox.showerror("Manjka milestone", f"Ne najdem {src_dll}")
            return
        if not messagebox.askyesno("Rollback na v0.9.3-good", f"Obnovim zaklenjeni v0.9.3-good v:\n{gdir}?\n(Igra mora biti zaprta!)"):
            return
        try:
            shutil.copy2(src_dll, os.path.join(gdir, "mgpu_bridge.addon64"))
            if os.path.exists(src_bin):
                shutil.copy2(src_bin, os.path.join(gdir, "mgpu_refiner_dp4a.bin"))
            messagebox.showinfo("Uspeh", "Zaklenjena verzija v0.9.3-good je uspešno obnovljena!")
        except Exception as ex:
            messagebox.showerror("Napaka pri obnovitvi", f"Zapri igro in poskusi znova:\n{ex}")

    def _log(self, msg: str):
        self.txt_log.insert("end", msg + "\n")
        self.txt_log.see("end")


if __name__ == "__main__":
    app = MgpuNeuralStudio()
    app.mainloop()
