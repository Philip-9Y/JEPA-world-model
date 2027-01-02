"""RuthlessGrasp 实时交互软件（主入口；内部项目/包名仍 JEPA-Grasp / experiments.studio）。

    .\.venv\Scripts\python.exe -m experiments.studio.app

三块功能（左侧导航）：
  1. 实时控制：真 JEPA M2.12 单方块在线证据舱 + 随机1物体视觉/规则入篮（诚实标签）
  2. 训练监督：自动刷新 train_visual / train_world 的 metrics、曲线、latest/best
  3. 项目进程：旧网页 M0→M2.12 的 26 个里程碑 + 实时执行日志（自动刷新）

实时控制绝不读取历史 trace；每步由当前 MjData 状态重新算 action 再真实 mj_step。
"""
from __future__ import annotations

import ctypes
import json
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, scrolledtext, ttk

import numpy as np
from PIL import Image, ImageTk

from experiments.m2_sim.reach_baseline import ROOT
from .commands import parse_instruction
from .engine import LiveEngine
from .perception import DEFAULT_VISUAL_CKPT
from .scenes import BIN_NAMES, COLOR_NAMES, LIVE_CAMERA, SPECS
from . import monitor

ASSETS = ROOT / "assets"
ICON_ICO = ASSETS / "jepa_grasp_icon.ico"
ICON_PNG = ASSETS / "jepa_grasp_icon_512.png"
RUNS_DIR = ROOT / "experiments/m2_sim/runs"
TRAIN_VIS_DIR = RUNS_DIR / "train_visual"
TRAIN_RUNS = {
    "visual": ("六类视觉识别 · train_visual", TRAIN_VIS_DIR),
    "world": ("一步世界模型 · train_world", RUNS_DIR / "train_world"),
}

MODE_JEPA = "jepa"
MODE_M249 = "m249"
MODE_M253 = "m253"
MODE_M254 = "m254"
MODE_MVP = "mvp"
MODE_LABELS = {
    MODE_M254: "[真JEPA·九物体·去BC最佳] M2.54 DAgger GRU",
    MODE_M253: "[真JEPA·九物体·去BC] M2.53 DAgger GRU",
    MODE_M249: "[真JEPA·九物体·BC top2] M2.49 信任域",
    MODE_JEPA: "[真JEPA·单方块] M2.12 在线beam证据舱",
    MODE_MVP: "[视觉+规则·非JEPA] 随机1物体入篮MVP",
}
TRUTH_M254 = ("真 JEPA 在环（规划去BC最佳）：九物体127维状态 → M2.46编码器z32 → M2.54 DAgger GRU（M2.49专家蒸馏，隐状态跨步）"
              "给 top-2 候选/先验 → M2.47潜动作先验 + readiness价值 → H=3/B=8潜空间beam → 真实MuJoCo执行 → 重规划。"
              "规划器不加载M2.41 BC；训练用M2.49专家标签DAgger；低层IK手写；同尺寸九物体；无视觉/无篮；非纯JEPA。")
TRUTH_M253 = ("真 JEPA 在环（规划去BC）：九物体127维状态 → M2.46编码器z32 → M2.53 DAgger GRU（z32+goal→隐状态跨步）"
              "给 top-2 候选/先验 → M2.47潜动作先验 + readiness价值 → H=3/B=8潜空间beam → 真实MuJoCo执行 → 重规划。"
              "规划器不加载M2.41 BC；训练用BC专家标签DAgger；低层IK手写；同尺寸九物体；无视觉/无篮；非纯JEPA。")
TRUTH_M249 = ("真 JEPA 在环：九物体127维状态 → M2.46编码器z32 → M2.41 BC top-2候选 → M2.47潜动作先验 + "
              "readiness价值 → H=3/B=8潜空间beam → 选第1动作 → 真实MuJoCo执行 → 重观测/重规划。"
              "同尺寸九物体；goal xy给定；低层IK手写；非纯JEPA/非视觉/无篮。")
TRUTH_JEPA = ("真 JEPA 在环：23维状态 → 编码器z16 → M2.11预测器 H=3/B=8 → M2.10价值/先验 → "
              "选第1动作 → 真实MuJoCo执行 → 重新观测/重规划。单方块；非视觉；非分篮。")
TRUTH_MVP = ("非 JEPA：128×128物体中心图 → M2.25b六类视觉分类；规则IK/阶段抓取；手写放置到三色篮位。"
             "仅实时交互 MVP，不能称为世界模型规划。")
PAGES = [("live", "实时控制"), ("train", "训练监督"), ("project", "项目进程")]


def _short_ckpt(p: Path | None) -> str:
    if p is None:
        return "—"
    try:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))
    except Exception:
        return str(p)


def _pythonw() -> str:
    p = ROOT / ".venv/Scripts/pythonw.exe"
    return str(p) if p.exists() else sys.executable


def _enable_dpi():
    """Make Tk sharp on high-DPI Windows before creating the root window."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try: ctypes.windll.user32.SetProcessDPIAware()
        except Exception: pass


class StudioApp(tk.Tk):
    def __init__(self):
        _enable_dpi()
        super().__init__()
        self.title("RuthlessGrasp 实时交互软件")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1880, sw - 40), min(1170, sh - 95)
        self.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2)}")
        self.minsize(min(1360, sw - 40), min(880, sh - 95))
        self.configure(bg="#edf3fa")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        try:
            if ICON_ICO.exists():
                self.iconbitmap(default=str(ICON_ICO))
        except Exception:
            pass
        try:
            fam = set(tkfont.families())
            ui = "Microsoft YaHei UI" if "Microsoft YaHei UI" in fam else "Microsoft YaHei UI"
            mono = "Cascadia Mono" if "Cascadia Mono" in fam else "Consolas"
            for nm, sz, wt in [("TkDefaultFont", 10, "normal"), ("TkTextFont", 10, "normal"),
                               ("TkFixedFont", 10, "normal"), ("TkHeadingFont", 10, "bold"),
                               ("TkMenuFont", 10, "normal")]:
                try: tkfont.nametofont(nm).configure(family=ui, size=sz, weight=wt)
                except Exception: pass
            self._ui_family = ui; self._mono_family = mono
        except Exception:
            self._ui_family = "Microsoft YaHei UI"; self._mono_family = "Cascadia Mono"
        self.q: queue.Queue = queue.Queue()
        self.engine = LiveEngine(self.q)
        self.mode = tk.StringVar(value=MODE_M254)
        self.mode_label_var = tk.StringVar(value=MODE_LABELS[MODE_M254])
        self.visual_ckpt = (TRAIN_VIS_DIR / "best.pt") if (TRAIN_VIS_DIR / "best.pt").exists() else DEFAULT_VISUAL_CKPT
        self.last_result: dict | None = None
        self._photo = None
        self._scene_meta: dict = {}
        self._manual = False
        self._auto_test_running = False
        self._page = "live"
        self._logo_img = None
        self._train_data: dict | None = None
        self._train_sig = None
        self._project_sig = None
        self._project_selected = "m212"
        self._project_entries: list[dict] = []
        self._build_shell()
        self._build_live_page()
        self._build_training_page()
        self._build_project_page()
        self._refresh_model_label()
        self._show_page("live")
        self._on_mode_ui()

    # ================= shell =================
    def _build_shell(self):
        style = ttk.Style(self)
        try: style.theme_use("clam")
        except Exception: pass
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 16, "bold"), background="#edf3fa")
        style.configure("Sub.TLabel", font=("Microsoft YaHei UI", 9), background="#edf3fa", foreground="#51677f")
        style.configure("Card.TLabel", background="#ffffff", foreground="#1d334b")
        style.configure("TruthJ.TLabel", font=("Microsoft YaHei UI", 9), background="#e7f7ef", foreground="#0b5e3b", padding=5)
        style.configure("TruthM.TLabel", font=("Microsoft YaHei UI", 9), background="#fff6dc", foreground="#6d4b00", padding=5)
        style.configure("Big.TButton", font=("Microsoft YaHei UI", 10, "bold"), padding=5)

        header = tk.Frame(self, bg="#0b1b30", height=72)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_propagate(False)
        try:
            img = Image.open(ICON_PNG).convert("RGBA").resize((54, 54), Image.Resampling.LANCZOS)
            self._logo_img = ImageTk.PhotoImage(img)
            tk.Label(header, image=self._logo_img, bg="#0b1b30").pack(side="left", padx=(14, 10), pady=8)
        except Exception:
            pass
        t = tk.Frame(header, bg="#0b1b30"); t.pack(side="left", pady=8)
        tk.Label(t, text="RuthlessGrasp 实时交互软件", bg="#0b1b30", fg="#f0f7ff",
                 font=("Microsoft YaHei UI", 17, "bold")).pack(anchor="w")
        tk.Label(t, text="两大板块：模型训练 / 实时交互 · 真实 MuJoCo · 自动刷新", bg="#0b1b30", fg="#94b9d8",
                 font=("Microsoft YaHei UI", 9)).pack(anchor="w")
        self.refresh_lbl = tk.Label(header, text="自动刷新", bg="#0b1b30", fg="#6ee7a8",
                                    font=("Microsoft YaHei UI", 10, "bold"))
        self.refresh_lbl.pack(side="right", padx=16)
        tk.Label(header, text="现场更新，不是离线回放", bg="#0b1b30", fg="#8aa6c2",
                 font=("Microsoft YaHei UI", 9)).pack(side="right", padx=8)

        side = tk.Frame(self, bg="#0d2137", width=178)
        side.grid(row=1, column=0, sticky="ns"); side.grid_propagate(False)
        self.nav_buttons = {}
        for group, items in [("模型训练", [("train", "训练监督")]),
                             ("实时交互", [("live", "实时控制"), ("project", "项目进程")])]:
            tk.Label(side, text=group, anchor="w", bg="#0d2137", fg="#6fa8d6",
                     font=("Microsoft YaHei UI", 9, "bold")).pack(fill="x", padx=20, pady=(14, 3))
            for key, label in items:
                b = tk.Button(side, text=label, anchor="w", relief="flat", bd=0, padx=22, pady=11,
                              font=("Microsoft YaHei UI", 11, "bold"), fg="#cfe2f4", bg="#0d2137",
                              activebackground="#1b4268", activeforeground="#ffffff", cursor="hand2",
                              command=lambda k=key: self._show_page(k))
                b.pack(fill="x", padx=8, pady=2)
                self.nav_buttons[key] = b
        tk.Label(side, text="\n模型训练 = 训练软件 + 原版PowerShell + 仿真\n实时交互 = 真JEPA/规则MVP + 项目进程\n\n实时数据 1s / 2s 自动刷新\n数据目录: runs/train_visual, runs/train_world\n项目最新: 执行日志.md → 项目进程",
                 justify="left", bg="#0d2137", fg="#6e8eab", font=("Microsoft YaHei UI", 8)).pack(side="bottom", anchor="w", padx=18, pady=14)
        self.content = tk.Frame(self, bg="#edf3fa")
        self.content.grid(row=1, column=1, sticky="nsew")
        self.grid_rowconfigure(1, weight=1); self.grid_columnconfigure(1, weight=1)
        self.pages = {}
        for key, _ in PAGES:
            f = tk.Frame(self.content, bg="#edf3fa"); f.grid(row=0, column=0, sticky="nsew")
            self.content.grid_rowconfigure(0, weight=1); self.content.grid_columnconfigure(0, weight=1)
            self.pages[key] = f

    def _show_page(self, key: str):
        self._page = key
        self.pages[key].tkraise()
        for k, b in self.nav_buttons.items():
            b.configure(bg="#1d4d78" if k == key else "#0d2137", fg="#ffffff" if k == key else "#cfe2f4")

    # ================= live page =================
    def _build_live_page(self):
        page = self.pages["live"]
        left = ttk.Frame(page, padding=(8, 8, 5, 8)); left.pack(side="left", fill="y")
        left.configure(width=405); left.pack_propagate(False)
        self.live_left = left
        right = ttk.Frame(page, padding=(5, 8, 8, 8)); right.pack(side="left", fill="both", expand=True)

        # mode
        mf = ttk.LabelFrame(left, text="当前模式（真实标签）", padding=5); mf.pack(fill="x", pady=(0, 5))
        self.mode_cb = ttk.Combobox(mf, textvariable=self.mode_label_var, state="readonly", width=44,
                                    values=[MODE_LABELS[MODE_M254], MODE_LABELS[MODE_M253], MODE_LABELS[MODE_M249], MODE_LABELS[MODE_JEPA], MODE_LABELS[MODE_MVP]])
        self.mode_cb.pack(fill="x"); self.mode_cb.bind("<<ComboboxSelected>>", self._on_mode_ui)
        self.truth = ttk.Label(mf, text="", style="TruthM.TLabel", wraplength=385, justify="left")
        self.truth.pack(fill="x", pady=(4, 0))

        # M2.49 multi-object true-JEPA planner options
        self.m249_frame = ttk.LabelFrame(left, text="九物体真JEPA规划选项（M2.53 去BC / M2.49 BC top2）", padding=5)
        r = ttk.Frame(self.m249_frame); r.pack(fill="x")
        ttk.Label(r, text="布局:").pack(side="left")
        self.m249_layout_var = tk.StringVar(value="E")
        ttk.Combobox(r, textvariable=self.m249_layout_var, values=["A", "B", "C", "D", "E"], width=3, state="readonly").pack(side="left", padx=(2, 8))
        ttk.Label(r, text="目标物:").pack(side="left")
        self.m249_target_var = tk.StringVar(value="0")
        ttk.Combobox(r, textvariable=self.m249_target_var, values=[str(i) for i in range(9)], width=3, state="readonly").pack(side="left", padx=(2, 8))
        ttk.Label(r, text="模型seed:").pack(side="left")
        self.m249_model_seed_var = tk.StringVar(value="0")
        ttk.Combobox(r, textvariable=self.m249_model_seed_var, values=["0", "1", "2"], width=3, state="readonly").pack(side="left", padx=(2, 0))
        ttk.Label(self.m249_frame, text="均135/135：M2.54去BC最佳（M2.49专家DAgger，59.62步）；M2.53去BC旧（61.81步）；M2.49 BC top2最快（57.64步）。无视觉/无篮。", foreground="#666").pack(anchor="w", pady=(3, 0))

        # JEPA options
        self.jepa_frame = ttk.LabelFrame(left, text="M2.12 真JEPA选项（单方块）", padding=5)
        row = ttk.Frame(self.jepa_frame); row.pack(fill="x")
        ttk.Label(row, text="目标seed:").pack(side="left")
        self.target_seed_var = tk.StringVar(value="0")
        ttk.Combobox(row, textvariable=self.target_seed_var, values=[str(i) for i in range(12)], width=4, state="readonly").pack(side="left", padx=(2, 8))
        ttk.Label(row, text="模型seed:").pack(side="left")
        self.jepa_model_seed_var = tk.StringVar(value="0")
        ttk.Combobox(row, textvariable=self.jepa_model_seed_var, values=["0", "1", "2"], width=3, state="readonly").pack(side="left", padx=(2, 0))
        ttk.Label(self.jepa_frame, text="0–2 seen / 8–11 heldout；每步重新规划；无视觉/无篮。", foreground="#666").pack(anchor="w", pady=(3, 0))

        # MVP options
        self.mvp_frame = ttk.LabelFrame(left, text="随机1物体 MVP（六类固定预设；非JEPA）", padding=5)
        r1 = ttk.Frame(self.mvp_frame); r1.pack(fill="x")
        ttk.Label(r1, text="类别:").pack(side="left")
        self.class_display_var = tk.StringVar(value=self._class_display(0))
        self.class_cb = ttk.Combobox(r1, textvariable=self.class_display_var, values=[self._class_display(i) for i in range(len(SPECS))], state="readonly", width=18)
        self.class_cb.pack(side="left", padx=2); self.class_cb.bind("<<ComboboxSelected>>", self._sync_text_from_controls)
        ttk.Label(r1, text="篮:").pack(side="left", padx=(6, 0))
        self.bin_var = tk.StringVar(value="A")
        self.bin_cb = ttk.Combobox(r1, textvariable=self.bin_var, values=list(BIN_NAMES), width=2, state="readonly")
        self.bin_cb.pack(side="left", padx=2); self.bin_cb.bind("<<ComboboxSelected>>", self._on_bin_ui)
        r2 = ttk.Frame(self.mvp_frame); r2.pack(fill="x", pady=(4, 0))
        ttk.Label(r2, text="seed:").pack(side="left")
        self.scene_seed_var = tk.StringVar(value="50001")
        ttk.Entry(r2, textvariable=self.scene_seed_var, width=7).pack(side="left", padx=2)
        ttk.Button(r2, text="随机生成", command=self._randomize).pack(side="left", padx=3)
        ttk.Label(self.mvp_frame, text="颜色随类别；姿态对齐夹爪（随机偏航未做）；单物体。", foreground="#777").pack(anchor="w", pady=(2, 0))
        r3 = ttk.Frame(self.mvp_frame); r3.pack(fill="x", pady=(4, 0))
        ttk.Label(r3, text="文字指令:").pack(side="left")
        self.text_var = tk.StringVar(value="")
        ttk.Entry(r3, textvariable=self.text_var, width=28).pack(side="left", padx=(3, 2), fill="x", expand=True)
        ttk.Button(r3, text="应用", command=self._apply_text).pack(side="left")
        self.goal_label = ttk.Label(self.mvp_frame, text="GoalSpec: —", foreground="#1f3d5c", wraplength=350)
        self.goal_label.pack(anchor="w", pady=(2, 0))

        # controls
        cf = ttk.LabelFrame(left, text="运行控制（随时介入）", padding=5); cf.pack(fill="x", pady=(0, 5))
        b1 = ttk.Frame(cf); b1.pack(fill="x")
        ttk.Button(b1, text="开始", style="Big.TButton", command=self._start_or_resume).pack(side="left")
        ttk.Button(b1, text="暂停", command=self._pause).pack(side="left", padx=3)
        ttk.Button(b1, text="继续", command=self._resume).pack(side="left")
        ttk.Button(b1, text="终止", command=self._terminate).pack(side="left", padx=3)
        b2 = ttk.Frame(cf); b2.pack(fill="x", pady=(4, 0))
        ttk.Button(b2, text="强制重规划", command=self._replan).pack(side="left")
        self.record_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(b2, text="录GIF", variable=self.record_var, command=self._on_record_toggle).pack(side="left", padx=6)
        ttk.Label(b2, text="速度倍率").pack(side="left", padx=(4, 0))
        self.speed_var = tk.DoubleVar(value=1.0)
        self.speed_scale = ttk.Scale(b2, from_=0.2, to=1.0, variable=self.speed_var, orient="horizontal", length=105, command=self._on_speed)
        self.speed_scale.pack(side="left", padx=2)
        self.speed_lbl = ttk.Label(cf, text="1.00×（默认原速；降低改变时序，不保证成功）", foreground="#666")
        self.speed_lbl.pack(anchor="w")
        self.manual_btn = ttk.Button(cf, text="手动接管（关）", command=self._toggle_manual)
        self.manual_btn.pack(anchor="w", pady=(2, 0))
        mj = ttk.Frame(cf); mj.pack(fill="x", pady=(2, 0))
        for txt, name, delta in [("肩−", "q1", -.08), ("肩+", "q1", .08), ("肘−", "q2", -.08), ("肘+", "q2", .08),
                                 ("升−", "lift", -.012), ("升+", "lift", .012), ("开爪", "finger", -.02), ("合爪", "finger", .02)]:
            ttk.Button(mj, text=txt, width=4, command=lambda n=name, d=delta: self._jog(n, d)).pack(side="left", padx=1)

        # visual model
        vf = ttk.LabelFrame(left, text="视觉模型（MVP识别；latest/best来自训练软件）", padding=5); vf.pack(fill="x", pady=(0, 5))
        self.model_label = ttk.Label(vf, text="", foreground="#333", wraplength=350); self.model_label.pack(anchor="w")
        bv = ttk.Frame(vf); bv.pack(fill="x", pady=(2, 0))
        ttk.Button(bv, text="加载最新", command=lambda: self._load_visual("latest")).pack(side="left")
        ttk.Button(bv, text="加载最佳", command=lambda: self._load_visual("best")).pack(side="left", padx=3)
        ttk.Button(bv, text="用M2.25b原版", command=lambda: self._set_visual(DEFAULT_VISUAL_CKPT, "现有M2.25b")).pack(side="left")
        ttk.Button(bv, text="训练监督 →", command=lambda: self._show_page("train")).pack(side="left", padx=(8, 0))

        # eval/export
        ef = ttk.LabelFrame(left, text="评测与导出", padding=5); ef.pack(fill="x")
        e1 = ttk.Frame(ef); e1.pack(fill="x")
        ttk.Label(e1, text="N=").pack(side="left")
        self.auto_n_var = tk.StringVar(value="5")
        ttk.Spinbox(e1, from_=1, to=30, width=3, textvariable=self.auto_n_var).pack(side="left")
        self.auto_btn = ttk.Button(e1, text="连续测N次", command=self._auto_test_mvp); self.auto_btn.pack(side="left", padx=3)
        self.compare_btn = ttk.Button(e1, text="规则vs随机", command=self._compare_mvp); self.compare_btn.pack(side="left", padx=3)
        e2 = ttk.Frame(ef); e2.pack(fill="x", pady=(3, 0))
        ttk.Button(e2, text="导出本次JSON", command=self._export_json).pack(side="left")
        ttk.Button(e2, text="项目进程 →", command=lambda: self._show_page("project")).pack(side="left", padx=3)
        self.auto_lbl = ttk.Label(ef, text="训练软件独立入口：python -m experiments.studio.train_app", foreground="#777", wraplength=350)
        self.auto_lbl.pack(anchor="w", pady=(2, 0))

        # right status/frame/text
        right.grid_rowconfigure(2, weight=1); right.grid_columnconfigure(0, weight=1)
        sf = ttk.Frame(right); sf.grid(row=0, column=0, sticky="ew")
        self.stage_lbl = tk.Label(sf, text="阶段: 空闲", bg="#edf3fa", fg="#123", font=("Microsoft YaHei UI", 11, "bold"), anchor="w")
        self.stage_lbl.pack(fill="x")
        self.recog_lbl = tk.Label(sf, text="识别: —", bg="#edf3fa", fg="#234", anchor="w"); self.recog_lbl.pack(fill="x")
        self.metrics_lbl = tk.Label(sf, text="决策 — | 单步规划 — ms | VRAM — MB", bg="#edf3fa", fg="#234", anchor="w"); self.metrics_lbl.pack(fill="x")
        self.result_lbl = tk.Label(sf, text="结果: —", bg="#edf3fa", fg="#123", anchor="w", font=("Microsoft YaHei UI", 10, "bold")); self.result_lbl.pack(fill="x")
        # Before the first real frame arrives, keep the placeholder tiny (Tk text
        # units). Once an image is configured, _poll_live sets pixel size 640x480.
        self.frame_lbl = tk.Label(right, text="真实 MuJoCo 画面加载中…", bg="#07101d", fg="#bbb", width=80, height=20)
        self.frame_lbl.grid(row=1, column=0, sticky="ew", pady=3)
        low = ttk.Frame(right); low.grid(row=2, column=0, sticky="nsew")
        low.grid_columnconfigure(0, weight=3); low.grid_columnconfigure(1, weight=2); low.grid_rowconfigure(0, weight=1)
        tf = ttk.LabelFrame(low, text="逐决策真实信息（每步新算）", padding=3); tf.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        tf.grid_rowconfigure(0, weight=1); tf.grid_columnconfigure(0, weight=1)
        self.trace_txt = scrolledtext.ScrolledText(tf, height=9, font=(self._mono_family, 10), wrap="word", bg="#08111f", fg="#d8ecff")
        self.trace_txt.grid(row=0, column=0, sticky="nsew")
        lf = ttk.LabelFrame(low, text="运行日志", padding=3); lf.grid(row=0, column=1, sticky="nsew")
        lf.grid_rowconfigure(0, weight=1); lf.grid_columnconfigure(0, weight=1)
        self.log_txt = scrolledtext.ScrolledText(lf, height=9, font=(self._ui_family, 10), wrap="word", bg="#f6f9fc")
        self.log_txt.grid(row=0, column=0, sticky="nsew")
        self._log("软件启动：每步重算，不回放；左侧切换 实时控制 / 训练监督 / 项目进程。")

    def _class_display(self, idx: int) -> str:
        n = SPECS[idx][0]; return f"{COLOR_NAMES.get(n, '')} · {n}"

    def _class_idx(self) -> int:
        s = self.class_display_var.get()
        for i, spec in enumerate(SPECS):
            if spec[0] in s: return i
        return 0

    def _on_mode_ui(self, *_):
        label = self.mode_label_var.get()
        m = next((k for k, v in MODE_LABELS.items() if v == label), MODE_M254)
        if getattr(self, "engine", None) is not None and self.engine.is_running():
            self.engine.stop()
        self.mode.set(m)
        truth = (TRUTH_M254 if m == MODE_M254 else (TRUTH_M253 if m == MODE_M253 else (TRUTH_M249 if m == MODE_M249 else (TRUTH_JEPA if m == MODE_JEPA else TRUTH_MVP))))
        self.truth.configure(text=truth, style="TruthJ.TLabel" if m != MODE_MVP else "TruthM.TLabel")
        for f in (self.m249_frame, self.jepa_frame, self.mvp_frame):
            f.pack_forget()
        target = {MODE_M254: self.m249_frame, MODE_M253: self.m249_frame, MODE_M249: self.m249_frame, MODE_JEPA: self.jepa_frame, MODE_MVP: self.mvp_frame}[m]
        target.pack(fill="x", pady=(0, 5), after=self.truth.master)
        self._sync_text_from_controls()
        self._log(f"模式：{label}")

    def _sync_text_from_controls(self, *_):
        if self.mode.get() != MODE_MVP: return
        idx = self._class_idx(); n = SPECS[idx][0]; b = self.bin_var.get()
        self.text_var.set(f"把{COLOR_NAMES.get(n, '')}方块放进{b}篮")
        self._update_goal_label(f"类别={n} 目标篮={b}（文字/结构化统一解析）")

    def _update_goal_label(self, s: str):
        self.goal_label.configure(text="GoalSpec: " + s)

    # ================= training page =================
    def _build_training_page(self):
        page = self.pages["train"]
        top = ttk.Frame(page, padding=(14, 12, 14, 5)); top.pack(fill="x")
        ttk.Label(top, text="模型训练 · 训练监督", font=("Microsoft YaHei UI", 15, "bold"), background="#edf3fa").pack(side="left")
        ttk.Label(top, text="  真实训练产物每1秒自动刷新 · 项目进展同步到 M2.49/M2.50", style="Sub.TLabel").pack(side="left")
        self.train_run_var = tk.StringVar(value=TRAIN_RUNS["visual"][0])
        ttk.Combobox(top, textvariable=self.train_run_var, state="readonly", width=30, values=[v[0] for v in TRAIN_RUNS.values()]).pack(side="right", padx=4)
        self.train_run_var.trace_add("write", lambda *_: self._load_training(force=True))
        ttk.Label(top, text="训练任务:").pack(side="right")
        bar = ttk.Frame(page, padding=(14, 0, 14, 6)); bar.pack(fill="x")
        ttk.Button(bar, text="打开训练软件", command=self._open_train_app).pack(side="left")
        ttk.Button(bar, text="立即刷新", command=lambda: self._load_training(force=True)).pack(side="left", padx=3)
        ttk.Button(bar, text="加载最新视觉", command=lambda: self._load_visual_from_run("latest")).pack(side="left", padx=12)
        ttk.Button(bar, text="加载最佳视觉", command=lambda: self._load_visual_from_run("best")).pack(side="left")
        self.train_status_lbl = ttk.Label(bar, text="", font=("Microsoft YaHei UI", 10, "bold"), foreground="#0b5f3b"); self.train_status_lbl.pack(side="left", padx=14)
        bar2 = ttk.Frame(page, padding=(14, 0, 14, 6)); bar2.pack(fill="x")
        ttk.Button(bar2, text="打开原版PowerShell训练台", command=self._open_powershell_training).pack(side="left")
        ttk.Button(bar2, text="打开M2.54原生MuJoCo仿真", command=self._open_m254_viewer).pack(side="left", padx=3)
        ttk.Button(bar2, text="打开M3.0a直立臂预览", command=self._open_m3_viewer).pack(side="left", padx=3)
        ttk.Button(bar2, text="训练三件套一键开", command=self._open_training_triad).pack(side="left", padx=3)
        self.train_news_lbl = ttk.Label(bar2, text="项目最新进展读取中…", style="Sub.TLabel"); self.train_news_lbl.pack(side="left", padx=12)
        self.nine_status_lbl = tk.Label(page,
            text="九物体抓取/抬升：M2.54 去BC最佳 135/135（59.62步）· M2.49 BC top2 135/135（57.64步）  |  九物体入篮：尚未实现  |  单物体入篮：视觉+规则MVP 12/12（非JEPA）",
            bg="#e8f1fb", fg="#173a5e", font=("Microsoft YaHei UI", 9), anchor="w", padx=10, pady=6)
        self.nine_status_lbl.pack(fill="x", padx=14, pady=(0, 6))
        self.m3_status_lbl = tk.Label(page,
            text="M3.0a 简化直立4自由度臂：脚本IK抓取 45/45（机械/IK验证；尚无训练好的世界模型/策略，不是Policy）",
            bg="#fff6dc", fg="#6d4b00", font=("Microsoft YaHei UI", 9), anchor="w", padx=10, pady=5)
        self.m3_status_lbl.pack(fill="x", padx=14, pady=(0, 6))
        cards = ttk.Frame(page, padding=(14, 0, 14, 6)); cards.pack(fill="x")
        self.train_card1 = tk.Label(cards, text="—", bg="#ffffff", fg="#17324d", font=(self._mono_family, 10), anchor="w", justify="left", padx=10, pady=7, relief="solid", bd=1)
        self.train_card1.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.train_card2 = tk.Label(cards, text="—", bg="#ffffff", fg="#17324d", font=(self._mono_family, 10), anchor="w", justify="left", padx=10, pady=7, relief="solid", bd=1)
        self.train_card2.pack(side="left", fill="x", expand=True, padx=(4, 0))
        cf = ttk.LabelFrame(page, text="实时训练曲线（来自 metrics.jsonl）", padding=5); cf.pack(fill="both", expand=True, padx=14, pady=(0, 6))
        self.train_canvas = tk.Canvas(cf, height=300, bg="#08111f", highlightthickness=0); self.train_canvas.pack(fill="both", expand=True)
        self.train_canvas.bind("<Configure>", lambda e: self._draw_training_curve())
        lf = ttk.LabelFrame(page, text="训练产物读数（latest.pt / best.pt / manifest / metrics）", padding=4); lf.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.train_info = scrolledtext.ScrolledText(lf, height=8, font=(self._mono_family, 10), bg="#f7fafd")
        self.train_info.pack(fill="both", expand=True)

    def _selected_run(self) -> tuple[str, str, Path]:
        label = self.train_run_var.get()
        for k, (lab, d) in TRAIN_RUNS.items():
            if lab == label: return k, lab, d
        return "visual", TRAIN_RUNS["visual"][0], TRAIN_VIS_DIR

    def _load_training(self, force: bool = False):
        key, label, d = self._selected_run()
        run = monitor.load_training_run(d)
        try:
            latest = monitor.latest_execution_entries(1)
            if latest and hasattr(self, "train_news_lbl"):
                x = latest[0]
                self.train_news_lbl.configure(text=f"项目最新: {x['num']} {x['title'][:72]}")
        except Exception:
            pass
        sig = (run.get("mtime", 0), len(run.get("metrics", [])),
               (run.get("latest") or {}).get("mtime", 0), (run.get("best") or {}).get("mtime", 0))
        if force or sig != self._train_sig:
            self._train_sig = sig; self._train_data = run; self._draw_training_curve()
            age = monitor.run_live_age_seconds(run)
            if run["metrics"]:
                if age is not None and age < 4.0:
                    self.train_status_lbl.configure(text=f"训练中 · 最新指标 {age:.1f}s 前", foreground="#0b7a3f")
                else:
                    self.train_status_lbl.configure(text=f"已有训练记录 · 最后更新 {time.strftime('%H:%M:%S', time.localtime(run['mtime']))}", foreground="#36536f")
            else:
                self.train_status_lbl.configure(text="尚无训练产物（点“打开训练软件”开始真实训练）", foreground="#8a1f1f")
            self._update_training_readout(run, key)
            self._update_train_buttons(key)
        elif self._train_data is not None and self._train_data.get("metrics"):
            age = monitor.run_live_age_seconds(run)
            if age is not None and age < 4.0:
                self.train_status_lbl.configure(text=f"训练中 · 最新指标 {age:.1f}s 前", foreground="#0b7a3f")
            else:
                self.train_status_lbl.configure(text=f"已有训练记录 · 最后更新 {time.strftime('%H:%M:%S', time.localtime(run['mtime']))}", foreground="#36536f")

    def _update_train_buttons(self, key: str):
        state = "normal" if key == "visual" else "disabled"
        # buttons are discovered by text to avoid more refs
        for w in self.pages["train"].winfo_children():
            if isinstance(w, ttk.Frame):
                for c in w.winfo_children():
                    if isinstance(c, ttk.Button) and ("加载最新视觉" in c.cget("text") or "加载最佳视觉" in c.cget("text")):
                        c.configure(state=state)

    def _update_training_readout(self, run: dict, key: str):
        ms = run.get("metrics", []); last = run.get("last_metric") or {}; best = run.get("best_metric") or {}
        manifest = run.get("manifest", {})
        if not ms:
            text = f"目录: {run['dir']}\n尚无 metrics.jsonl。\n先点上面【打开训练软件】→ 选 {TRAIN_RUNS[key][0]} → 开始真实训练。"
        else:
            latest_m = (run.get("latest") or {}); best_m = (run.get("best") or {})
            text = (f"目录: {run['dir']}\n"
                    f"task={run.get('task')}  metrics行数={len(ms)}  latest={latest_m.get('path','—')} ({latest_m.get('mtime',0):.0f}, {latest_m.get('size_mb','—')}MB)\n"
                    f"best={best_m.get('path','—')}  manifest_sha={manifest.get('checkpoint_sha256','—')}\n"
                    f"manifest.run_id={manifest.get('run_id','—')}  created_at={manifest.get('created_at','—')}\n"
                    f"notes={manifest.get('notes','—')}\n"
                    f"last={json.dumps(last, ensure_ascii=False)}\n"
                    f"best_metric={json.dumps(best, ensure_ascii=False)}")
            if key == "visual":
                self.train_card1.configure(text=f"最新 epoch {last.get('epoch','—')} | train_loss {last.get('train_loss',0):.4f} | train_acc {last.get('train_acc',0):.3f}\nval_acc {last.get('val_acc',0):.3f} | macroF1 {last.get('val_macro_f1',0):.3f} | seed {last.get('seed','—')}")
                self.train_card2.configure(text=f"最佳 epoch {best.get('epoch','—')} | val_acc {best.get('val_acc',0):.3f} | macroF1 {best.get('val_macro_f1',0):.3f}\nval_loss {best.get('val_loss',0):.4f} | 输出 {_short_ckpt(Path(run['dir']))}")
            else:
                self.train_card1.configure(text=f"最新 epoch {last.get('epoch','—')} | train_delta_mse {last.get('train_delta_mse',0):.5f}\nval_D_delta_mse {last.get('val_D_delta_mse',0):.5f} | persistence {last.get('persistence_D',0):.5f}")
                self.train_card2.configure(text=f"最佳 epoch {best.get('epoch','—')} | val_D ΔMSE {best.get('val_D_delta_mse',0):.5f}\npersistence {best.get('persistence_D',0):.5f} | 仅一步预测，未接规划")
        self.train_info.delete("1.0", "end"); self.train_info.insert("end", text + "\n")
        self.train_info.see("end")

    def _draw_training_curve(self):
        c = self.train_canvas; c.delete("all"); w = max(500, c.winfo_width()); h = max(200, c.winfo_height()); pad = 52
        c.create_rectangle(pad, 24, w - 20, h - 32, outline="#2c4968")
        run = self._train_data or {}; ms = run.get("metrics", []); key = run.get("task", "")
        if not ms:
            c.create_text(w // 2, h // 2, text="等待训练产物… 打开训练软件，每训练一个 epoch 这里会自动出现真实曲线", fill="#9fb3cc", font=("Microsoft YaHei UI", 11)); return
        if key == "visual":
            y1, y2 = "train_loss", "val_loss"; l1, l2 = "train_loss", "val_loss"; note = "val_acc/macroF1 见上方卡；旧数据集为图像hash切分（仅识别演示，不是新物体泛化）"
        else:
            y1, y2 = "train_delta_mse", "val_D_delta_mse"; l1, l2 = "train_delta_mse", "val_D_delta_mse"; note = "A/B/C训练 → D布局验证；一步预测；不是规划器"
        ys = [r.get(y1, 0) for r in ms] + [r.get(y2, 0) for r in ms]
        ymin, ymax = min(ys), max(ys)
        if ymax - ymin < 1e-9: ymax = ymin + 1
        xs = [r["epoch"] for r in ms]; xmax = max(xs) if max(xs) > 0 else 1
        def X(x): return pad + ((x - 1) / max(1, xmax - 1)) * (w - pad - 30)
        def Y(y): return h - 32 - (y - ymin) / (ymax - ymin) * (h - 64)
        def line(vals, color):
            pts = []
            for r, v in zip(ms, vals): pts += [X(r["epoch"]), Y(v)]
            if len(pts) >= 4: c.create_line(*pts, fill=color, width=2)
            for r, v in zip(ms, vals): c.create_oval(X(r["epoch"]) - 2, Y(v) - 2, X(r["epoch"]) + 2, Y(v) + 2, fill=color, outline=color)
        line([r.get(y1, 0) for r in ms], "#4ade80"); line([r.get(y2, 0) for r in ms], "#ffb347")
        c.create_text(pad, 13, text=l1, fill="#4ade80", anchor="w", font=(self._mono_family, 10))
        c.create_text(pad + 150, 13, text=l2, fill="#ffb347", anchor="w", font=(self._mono_family, 10))
        c.create_text(w - 20, 13, text=f"epoch {xs[-1]}  y {ymin:.4f}..{ymax:.4f}  auto-refresh 1s", fill="#9fb3cc", anchor="e", font=(self._mono_family, 10))
        c.create_text(14, h - 15, text=note, fill="#9fb3cc", anchor="w", font=("Microsoft YaHei UI", 8))
        if key == "world":
            c.create_text(w - 20, 34, text="研究预测：未接实时规划（M2.43/44 已失败）", fill="#ffb347", anchor="e", font=("Microsoft YaHei UI", 9))

    def _has_visible_window(self, part: str) -> bool:
        """Check whether a top-level window title contains part (avoids duplicate launches)."""
        try:
            from ctypes import wintypes
            u = ctypes.windll.user32
            CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
            found = []
            def cb(h, _):
                n = u.GetWindowTextLengthW(h); b = ctypes.create_unicode_buffer(n + 1); u.GetWindowTextW(h, b, n + 1)
                if part.lower() in b.value.lower() and u.IsWindowVisible(h): found.append(1)
                return True
            u.EnumWindows(CB(cb), 0)
            return bool(found)
        except Exception:
            return False

    def _open_train_app(self):
        try:
            if self._has_visible_window("RuthlessGrasp 模型训练软件"):
                self._log("训练软件窗口已存在；切到任务栏查看（训练中此页仍会自动刷新）。")
                return
            subprocess.Popen([_pythonw(), "-m", "experiments.studio.train_app"], cwd=str(ROOT))
            self._log("已启动独立训练软件窗口。训练中此页会自动刷新曲线与 latest/best。")
        except Exception as e:
            self._log(f"启动训练软件失败: {e}")

    def _open_powershell_training(self):
        """Open the classic visible PowerShell training console for the selected real task."""
        try:
            key, _, _ = self._selected_run()
            script = ROOT / "scripts" / "studio_training_console.ps1"
            if self._has_visible_window("AGENT_LIVE_TRAIN"):
                self._log("原版PowerShell训练台已存在；切到任务栏查看。")
                return
            subprocess.Popen(["powershell.exe", "-NoLogo", "-NoExit", "-ExecutionPolicy", "Bypass",
                              "-File", str(script), "-Task", key], cwd=str(ROOT),
                             creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            self._log(f"已打开原版PowerShell训练台：实时跟随 runs/train_{key} 与项目最新进展；在训练软件点开始真实训练。")
        except Exception as e:
            self._log(f"启动原版PowerShell训练台失败: {e}")

    def _open_m249_viewer(self):
        """Open the native MuJoCo viewer for M2.49 top-2 nine-object JEPA (real online replanning)."""
        try:
            script = ROOT / "scripts" / "watch_m2_49_policy.py"
            if self._has_visible_window("M2.49 TOP2 JEPA live"):
                self._log("M2.49 原生 MuJoCo 仿真窗口已存在；切到任务栏查看。")
                return
            subprocess.Popen([str(ROOT / ".venv/Scripts/python.exe"), "-u", str(script), "--layout", "E"],
                             cwd=str(ROOT), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            self._log("已打开 M2.49 原生 MuJoCo 仿真（布局E，9目标连续真JEPA规划；独立窗口）。")
        except Exception as e:
            self._log(f"启动M2.49原生仿真失败: {e}")

    def _open_m254_viewer(self):
        """Open the native MuJoCo viewer for M2.54 (M2.49-expert DAgger, BC-free planner)."""
        try:
            script = ROOT / "scripts" / "watch_m2_54_policy.py"
            if self._has_visible_window("M2.54 expert-DAgger BC-free live"):
                self._log("M2.54 原生 MuJoCo 仿真窗口已存在；切到任务栏查看。")
                return
            subprocess.Popen([str(ROOT / ".venv/Scripts/python.exe"), "-u", str(script), "--layout", "E"],
                             cwd=str(ROOT), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            self._log("已打开 M2.54 原生 MuJoCo 仿真（布局E，9目标循环；规划不加载BC；独立窗口）。")
        except Exception as e:
            self._log(f"启动M2.54原生仿真失败: {e}")

    def _open_m3_viewer(self):
        """Open M3.0a upright 4-DOF arm SCRIPTED IK preview (not a trained policy)."""
        try:
            script = ROOT / "scripts" / "watch_m3_0_upright.py"
            subprocess.Popen([str(ROOT / ".venv/Scripts/python.exe"), "-u", str(script)],
                             cwd=str(ROOT), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            self._log("已打开 M3.0a 简化直立4自由度臂原生预览：仅脚本IK机械演示（45/45），不是训练好的世界模型/策略。")
        except Exception as e:
            self._log(f"启动M3.0a直立臂预览失败: {e}")

    def _open_m253_viewer(self):
        """Open the native MuJoCo viewer for the latest M2.53 DAgger BC-free planner."""
        try:
            script = ROOT / "scripts" / "watch_m2_53_policy.py"
            if self._has_visible_window("M2.53 DAgger BC-free live"):
                self._log("M2.53 原生 MuJoCo 仿真窗口已存在；切到任务栏查看。")
                return
            subprocess.Popen([str(ROOT / ".venv/Scripts/python.exe"), "-u", str(script), "--layout", "E"],
                             cwd=str(ROOT), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            self._log("已打开 M2.53 DAgger 去BC 原生 MuJoCo 仿真（布局E，9目标连续，规划不加载BC；独立窗口）。")
        except Exception as e:
            self._log(f"启动M2.53原生仿真失败: {e}")

    def _open_training_triad(self):
        """One-click training board trio: training software + classic PowerShell + native MuJoCo sim."""
        self._open_train_app(); self._open_powershell_training(); self._open_m254_viewer()

    def _load_visual_from_run(self, which: str):
        key, label, d = self._selected_run(); p = d / f"{which}.pt"
        if key != "visual":
            messagebox.showinfo("不能加载", "world 是研究预测模型，不是视觉分类器，不能加载进实时MVP。\n请切回“六类视觉识别 · train_visual”。")
            return
        if not p.exists():
            messagebox.showinfo("没有文件", f"未找到 {_short_ckpt(p)}。先打开训练软件完成训练。"); return
        self._set_visual(p, f"训练监督/{which}")

    # ================= project page =================
    def _build_project_page(self):
        page = self.pages["project"]
        top = ttk.Frame(page, padding=(14, 12, 14, 5)); top.pack(fill="x")
        ttk.Label(top, text="项目进程", font=("Microsoft YaHei UI", 15, "bold"), background="#edf3fa").pack(side="left")
        ttk.Label(top, text="  旧网页 M0→M2.12 里程碑 + 实时执行日志（每2秒自动刷新）", style="Sub.TLabel").pack(side="left")
        bar = ttk.Frame(page, padding=(14, 0, 14, 6)); bar.pack(fill="x")
        ttk.Button(bar, text="立即刷新", command=lambda: self._load_project(force=True)).pack(side="left")
        ttk.Button(bar, text="同步网页数据（重新导出）", command=self._sync_project_data).pack(side="left", padx=3)
        ttk.Button(bar, text="打开完整旧网页", command=self._open_records).pack(side="left", padx=3)
        ttk.Button(bar, text="打开选中里程碑", command=self._open_selected_project).pack(side="left", padx=3)
        self.project_status = ttk.Label(bar, text="", foreground="#36536f"); self.project_status.pack(side="left", padx=12)
        mid = ttk.Frame(page, padding=(14, 0, 14, 4)); mid.pack(fill="both", expand=True)
        mid.grid_columnconfigure(1, weight=1); mid.grid_rowconfigure(0, weight=1)
        tw = ttk.Frame(mid); tw.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tw.grid_rowconfigure(0, weight=1); tw.grid_columnconfigure(0, weight=1)
        self.project_tree = ttk.Treeview(tw, columns=("key", "title", "badge"), show="headings", height=25)
        self.project_tree.heading("key", text="编号"); self.project_tree.heading("title", text="里程碑")
        self.project_tree.heading("badge", text="结果 / 徽标")
        self.project_tree.column("key", width=60, anchor="center", stretch=False)
        self.project_tree.column("title", width=320, anchor="w"); self.project_tree.column("badge", width=260, anchor="w")
        sb = ttk.Scrollbar(tw, orient="vertical", command=self.project_tree.yview); self.project_tree.configure(yscrollcommand=sb.set)
        self.project_tree.grid(row=0, column=0, sticky="nsew"); sb.grid(row=0, column=1, sticky="ns")
        self.project_tree.bind("<<TreeviewSelect>>", self._on_project_select)
        dw = ttk.Frame(mid); dw.grid(row=0, column=1, sticky="nsew")
        dw.grid_rowconfigure(0, weight=1); dw.grid_columnconfigure(0, weight=1)
        self.project_detail = scrolledtext.ScrolledText(dw, width=60, height=25, font=(self._mono_family, 10), bg="#f7fafd", wrap="word")
        self.project_detail.grid(row=0, column=0, sticky="nsew")
        self.project_detail.configure(state="disabled")
        bf = ttk.LabelFrame(page, text="最新执行记录（来自 执行日志.md，实时；包含旧网页之后的新进展）", padding=4)
        bf.pack(fill="x", padx=14, pady=(0, 12))
        self.project_latest = scrolledtext.ScrolledText(bf, height=8, font=(self._ui_family, 9), bg="#08111f", fg="#d8ecff", wrap="word")
        self.project_latest.pack(fill="x")

    def _load_project(self, force: bool = False):
        data = monitor.load_project_progress()
        sig = (data.get("mtime", 0), data.get("log_mtime", 0), len(data.get("entries", [])), len(data.get("latest_log", [])))
        if not force and sig == self._project_sig:
            return
        self._project_sig = sig; self._project_entries = data.get("entries", [])
        prev = self._project_selected
        self.project_tree.delete(*self.project_tree.get_children())
        for e in self._project_entries:
            self.project_tree.insert("", "end", iid=e["key"], values=(e["key"], e["title"], e["badge"]))
        if prev not in self.project_tree.get_children():
            prev = "m212" if "m212" in self.project_tree.get_children() else (self.project_tree.get_children()[-1] if self.project_tree.get_children() else "")
        if prev:
            self.project_tree.selection_set(prev); self.project_tree.see(prev); self._show_project_detail(prev)
        latest = data.get("latest_log", [])
        self.project_status.configure(text=f"旧网页数据 {data.get('generatedAt','—')} · {len(self._project_entries)} 个里程碑" +
                                     (f" · 实时最新 {latest[0]['num']} {latest[0]['title'][:42]}" if latest else ""))
        self.project_latest.delete("1.0", "end")
        for r in latest:
            self.project_latest.insert("end", f"{r['date']}  {r['num']}  {r['title']}\n")
        self.project_latest.see("1.0")

    def _on_project_select(self, *_):
        sel = self.project_tree.selection()
        if sel: self._show_project_detail(sel[0])

    def _show_project_detail(self, key: str):
        e = next((x for x in self._project_entries if x["key"] == key), None)
        if not e: return
        self._project_selected = key
        lines = [e["title"], ("徽标: " + e["badge"]) if e["badge"] else "", "=" * 70]
        lines += [f"{k} = {v}" for k, v in monitor.flatten_scalars(e["data"], limit=90)]
        self.project_detail.configure(state="normal"); self.project_detail.delete("1.0", "end")
        self.project_detail.insert("end", "\n".join(lines) + "\n"); self.project_detail.see("1.0"); self.project_detail.configure(state="disabled")

    def _open_selected_project(self):
        key = self._project_selected or "m212"; anchor = "multistep" if key == "m14" else key
        p = ROOT / "experiments/m1_toy/index.html"
        if p.exists(): webbrowser.open(p.resolve().as_uri() + "#" + anchor)

    def _sync_project_data(self):
        self.project_status.configure(text="正在重新导出旧网页数据…")
        def job():
            try:
                r = subprocess.run([sys.executable, "-m", "experiments.m1_toy.export_project_dashboard"], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
                self.after(0, lambda: (self._load_project(force=True), self._log("旧网页数据已重新导出；项目进程板已刷新。") if r.returncode == 0 else self._log("重新导出失败: " + (r.stderr or '')[-300:])))
            except Exception as ex:
                self.after(0, lambda: self._log(f"重新导出异常: {ex}"))
        threading.Thread(target=job, daemon=True).start()

    # ================= live controls (same behaviour as before) =================
    def _log(self, s: str):
        ts = time.strftime("%H:%M:%S")
        self.log_txt.insert("end", f"[{ts}] {s}\n"); self.log_txt.see("end")
        if int(self.log_txt.index("end-1c").split(".")[0]) > 400: self.log_txt.delete("1.0", "100.0")

    def _visual_label(self):
        self.model_label.configure(text=f"当前视觉权重：{_short_ckpt(self.visual_ckpt)}\n分类器只做识别；不参与动作预测。latest/best 目录：runs/train_visual")

    def _refresh_model_label(self): self._visual_label()

    def _set_visual(self, p: Path, how: str):
        self.visual_ckpt = Path(p); self._refresh_model_label()
        self._log(f"视觉模型切换为 {how}: {_short_ckpt(self.visual_ckpt)}（下次生成/开始生效）")

    def _load_visual(self, which: str):
        p = TRAIN_VIS_DIR / f"{which}.pt"
        if not p.exists(): messagebox.showinfo("没有训练产物", f"未找到 {_short_ckpt(p)}。\n先运行训练软件：python -m experiments.studio.train_app 或 train_worker。"); return
        self._set_visual(p, which)
        if self.engine.is_running(): self._log("当前场景还在用旧权重；点【随机生成】或重新开始后使用新权重。")

    def _randomize(self):
        if self.mode.get() != MODE_MVP:
            self._log("当前是真JEPA模式：用布局/目标 seed 选择；点【开始】。"); return
        try: old_seed = int(self.scene_seed_var.get())
        except Exception: old_seed = 50001
        idx = random.randrange(len(SPECS)); seed = random.randrange(50001, 60000)
        if seed == old_seed: seed += 1
        bin_name = random.choice(list(BIN_NAMES))
        self.class_display_var.set(self._class_display(idx)); self.scene_seed_var.set(str(seed)); self.bin_var.set(bin_name)
        self._sync_text_from_controls()
        self._log(f"随机生成：{SPECS[idx][0]} · {COLOR_NAMES[SPECS[idx][0]]} · seed={seed} · 篮={bin_name}")
        self.engine.start_mvp(spec_idx=idx, scene_seed=seed, bin_name=bin_name, goal_class=SPECS[idx][0],
                              visual_ckpt=self.visual_ckpt, recording=self.record_var.get(), autostart=False)

    def _goal_from_inputs(self):
        if self.mode.get() != MODE_MVP: return None
        txt = self.text_var.get().strip(); idx = self._class_idx(); n = SPECS[idx][0]
        if txt:
            try: g = parse_instruction(txt, seed=int(self.scene_seed_var.get() or 0), default_bin=self.bin_var.get(), default_class=n)
            except Exception as e: messagebox.showwarning("指令解析失败", str(e)); return None
            if g.target_class:
                for i, s in enumerate(SPECS):
                    if s[0] == g.target_class: self.class_display_var.set(self._class_display(i)); break
            if g.destination_bin: self.bin_var.set(g.destination_bin)
            return g
        from .commands import build_structured_goal
        return build_structured_goal(target_class=n, destination_bin=self.bin_var.get(), speed_scale=self.speed_var.get(),
                                     priority=0, seed=int(self.scene_seed_var.get() or 0), target_object_id=0)

    def _apply_text(self):
        g = self._goal_from_inputs()
        if g is None: return
        self._update_goal_label(f"目标类别={g.target_class} | 篮={g.destination_bin} | 速度={g.speed_scale:.2f}× | 优先级={g.priority}")
        if self.engine.is_running() and self.mode.get() == MODE_MVP:
            self.engine.set_bin(g.destination_bin or self.bin_var.get())
            if g.target_class and g.target_class != self._scene_meta.get("class_name"):
                self._log(f"注意：当前场景只有 {self._scene_meta.get('class_name')}；改目标类别需重新生成/重新开始。")
        self._log(f"指令 → GoalSpec：{g.raw_text!r} → 类别={g.target_class}, 篮={g.destination_bin}, speed={g.speed_scale:.2f}")

    def _start_or_resume(self):
        if self.mode.get() == MODE_M254:
            st = self.engine.get_status()
            if self.engine.is_running() and st.get("stage") in ("ready_paused", "paused", "ready"):
                self.engine.resume(); self._log("继续 M2.54 去BC最佳九物体真JEPA预览/运行。"); return
            layout = self.m249_layout_var.get(); target = int(self.m249_target_var.get()); ms = int(self.m249_model_seed_var.get())
            self.engine.start_m254(layout=layout, target_idx=target, model_seed=ms,
                                   recording=self.record_var.get(), autostart=True)
            self._log(f"开始 M2.54 去BC最佳：布局{layout} 目标{target} 模型seed{ms}；M2.49专家DAgger GRU + top2/H3/B8；规划不加载BC。")
            return
        if self.mode.get() == MODE_M253:
            st = self.engine.get_status()
            if self.engine.is_running() and st.get("stage") in ("ready_paused", "paused", "ready"):
                self.engine.resume(); self._log("继续 M2.53 去BC九物体真JEPA预览/运行。"); return
            layout = self.m249_layout_var.get(); target = int(self.m249_target_var.get()); ms = int(self.m249_model_seed_var.get())
            self.engine.start_m253(layout=layout, target_idx=target, model_seed=ms,
                                   recording=self.record_var.get(), autostart=True)
            self._log(f"开始 M2.53 DAgger 去BC：布局{layout} 目标{target} 模型seed{ms}；GRU记忆先验+top2/H3/B8；规划不加载BC。")
            return
        if self.mode.get() == MODE_M249:
            st = self.engine.get_status()
            if self.engine.is_running() and st.get("stage") in ("ready_paused", "paused", "ready"):
                self.engine.resume(); self._log("继续九物体真JEPA预览/运行。"); return
            layout = self.m249_layout_var.get(); target = int(self.m249_target_var.get()); ms = int(self.m249_model_seed_var.get())
            self.engine.start_m249(layout=layout, target_idx=target, model_seed=ms,
                                   recording=self.record_var.get(), autostart=True)
            self._log(f"开始 M2.49 真JEPA：布局{layout} 目标{target} 模型seed{ms}；H3/B8/top2；每步重新规划。")
            return
        if self.mode.get() == MODE_JEPA:
            try: ts = int(self.target_seed_var.get()); ms = int(self.jepa_model_seed_var.get())
            except Exception: ts = 0; ms = 0
            self.engine.start_jepa(target_seed=ts, model_seed=ms, recording=self.record_var.get(), autostart=True)
            self._log(f"开始真JEPA：target_seed={ts}, model_seed={ms}；每步重新编码/beam/执行。")
            return
        st = self.engine.get_status()
        if self.engine.is_running() and st.get("stage") in ("ready_paused", "paused", "ready"):
            self.engine.resume(); self._log("继续预览场景。"); return
        g = self._goal_from_inputs()
        if g is None: return
        self._update_goal_label(f"目标类别={g.target_class} | 篮={g.destination_bin} | 速度={g.speed_scale:.2f}× | 优先级={g.priority}")
        idx = self._class_idx(); seed = int(self.scene_seed_var.get() or 50001)
        self.engine.start_mvp(spec_idx=idx, scene_seed=seed, bin_name=g.destination_bin or self.bin_var.get(),
                              goal_class=g.target_class or SPECS[idx][0], visual_ckpt=self.visual_ckpt,
                              recording=self.record_var.get(), autostart=True)
        self._log(f"开始实时MVP：{SPECS[idx][0]} → {g.destination_bin}（视觉+规则，非JEPA）")

    def _pause(self):
        if self.engine.is_running(): self.engine.pause(); self._log("用户暂停：物理步进停止。")
        else: self._log("当前未运行，无需暂停。")

    def _resume(self):
        if self.engine.is_running(): self.engine.resume(); self._log("继续：从当前真实状态接着走。")
        else: self._log("当前未运行；点开始。")

    def _terminate(self):
        if self.engine.is_running(): self.engine.stop(); self._log("用户终止；结果记 ABORTED。")
        else: self._log("当前未运行。")

    def _replan(self):
        if self.engine.is_running(): self.engine.force_replan(); self._log("已请求强制重新规划（下一决策生效）。")
        else: self._log("当前未运行。")

    def _on_speed(self, *_):
        s = float(self.speed_var.get()); self.engine.set_speed(s)
        self.speed_lbl.configure(text=f"{s:.2f}×（1.00原速；低于1会平滑动作，可能改变时序）")

    def _on_record_toggle(self): self.engine.set_recording(bool(self.record_var.get()))

    def _on_bin_ui(self, *_):
        if self.engine.is_running() and self.mode.get() == MODE_MVP: self.engine.set_bin(self.bin_var.get())
        self._sync_text_from_controls()

    def _toggle_manual(self):
        if not self.engine.is_running(): self._log("没有运行中的场景；先开始/生成。"); return
        self._manual = not self._manual; self.engine.set_manual(self._manual)
        self.manual_btn.configure(text="手动接管（开）" if self._manual else "手动接管（关）")
        self._log("手动接管" if self._manual else "交还自动控制")

    def _jog(self, name: str, delta: float):
        if not self.engine.is_running(): self._log("没有运行中的场景；先开始/生成。"); return
        if not self._manual:
            self._manual = True; self.manual_btn.configure(text="手动接管（开）"); self.engine.set_manual(True)
        self.engine.jog(name, delta)

    # ================= live events =================
    def _poll_live(self):
        last_frame = None
        try:
            while True:
                ev = self.q.get_nowait(); typ = ev.get("type")
                if typ == "frame": last_frame = ev.get("rgb")
                elif typ == "status":
                    self.stage_lbl.configure(text=f"阶段: {ev.get('stage', '')} · {ev.get('message', '')}")
                    if "plan_ms" in ev:
                        self.metrics_lbl.configure(text=f"决策 {ev.get('decision', '—')} | 单步规划 {float(ev.get('plan_ms') or 0):.1f} ms | VRAM {float(ev.get('vram_mb') or 0):.1f} MB")
                elif typ == "scene":
                    self._scene_meta = ev.get("meta", {}); m = self._scene_meta
                    if m.get("mode") == "mvp_random1" and m.get("class_name"):
                        for i, s in enumerate(SPECS):
                            if s[0] == m["class_name"]: self.class_display_var.set(self._class_display(i)); break
                        if m.get("scene_seed") is not None: self.scene_seed_var.set(str(m["scene_seed"]))
                        if m.get("bin_name"): self.bin_var.set(m["bin_name"])
                elif typ == "recognition":
                    rec = ev.get("recognise", {})
                    if rec.get("class_name"):
                        self.recog_lbl.configure(text=f"识别: {rec['class_name']} · 置信度 {rec.get('confidence',0)*100:.1f}% · 来源 {rec.get('source','')}")
                    else:
                        self.recog_lbl.configure(text=f"识别: {rec.get('note','未用视觉分类（状态JEPA）')}")
                elif typ == "step":
                    tr = ev.get("trace", {})
                    src = tr.get("source")
                    if src in ("jepa_m254_beam", "jepa_m253_beam"):
                        z = tr.get("z", []); zs = ",".join(f"{v:+.2f}" for v in z[:8]) + (" …" if len(z) > 8 else "")
                        self.trace_txt.insert("end", f"决策{tr.get('decision')} | chosen={tr.get('chosen')} GRU先验={tr.get('prior_choice')} changed={tr.get('changed_from_prior')} | 候选top2={tr.get('candidates')} logp={tr.get('candidate_logp')} | beam={tr.get('best_sequence')} score={tr.get('best_sequence_score',0):.3f} | z32头8={zs} | gain={tr.get('actual_gain_mm',0):.1f}mm xy={tr.get('actual_xy_error_mm',0):.1f}mm contacts={tr.get('actual_contacts')} | plan={tr.get('plan_ms',0):.1f}ms | BC_loaded={tr.get('bc_loaded_at_planning')}\n")
                    elif src == "jepa_m249_beam":
                        z = tr.get("z", []); zs = ",".join(f"{v:+.2f}" for v in z[:8]) + (" …" if len(z) > 8 else "")
                        self.trace_txt.insert("end", f"决策{tr.get('decision')} | chosen={tr.get('chosen')} BC={tr.get('bc_choice')} changedBC={tr.get('changed_from_bc')} | 候选top2={tr.get('bc_candidates')} | beam={tr.get('best_sequence')} score={tr.get('best_sequence_score',0):.3f} | z32头8={zs} | gain={tr.get('actual_gain_mm',0):.1f}mm xy={tr.get('actual_xy_error_mm',0):.1f}mm contacts={tr.get('actual_contacts')} | plan={tr.get('plan_ms',0):.1f}ms\n")
                    elif src == "jepa_beam":
                        z = tr.get("z", []); zs = ",".join(f"{v:+.2f}" for v in z[:8]) + (" …" if len(z) > 8 else "")
                        self.trace_txt.insert("end", f"决策{tr.get('decision')} | gate={tr.get('gate_choice')} chosen={tr.get('chosen')} changed={tr.get('changed_from_gate')} | beam={tr.get('best_sequence')} | seq_score={tr.get('best_sequence_score',0):.3f} terminal_V={tr.get('best_terminal_v',0):.3f} | z16头8={zs} | gain={tr.get('actual_gain_mm',0):.1f}mm xy={tr.get('actual_xy_error_mm',0):.1f}mm contacts={tr.get('actual_contacts')} | plan={tr.get('plan_ms',0):.1f}ms\n")
                    else:
                        self.trace_txt.insert("end", f"决策{tr.get('decision')} | stage={tr.get('stage')} | source={tr.get('source')} | gain={tr.get('actual_gain_mm')} | contacts={tr.get('actual_contacts')} | success={tr.get('success')} failure={tr.get('failure_code')}\n")
                    self.trace_txt.see("end")
                    if int(self.trace_txt.index("end-1c").split(".")[0]) > 600: self.trace_txt.delete("1.0", "200.0")
                elif typ == "result":
                    r = ev.get("result", {}); self.last_result = r
                    self.result_lbl.configure(text=f"结果: {'成功' if r.get('success') else '失败'} · {r.get('failure_code')} · {r.get('decisions')}决策 · {r.get('result_path','')}", fg="#0b7a3f" if r.get("success") else "#9a2a2a")
                    self._log(f"结果: success={r.get('success')} code={r.get('failure_code')} decisions={r.get('decisions')} trace={r.get('result_path')} gif={r.get('recording')}")
                elif typ == "log": self._log(ev.get("message", ""))
                elif typ == "error": self._log("ERROR: " + ev.get("message", "")); self._log(ev.get("traceback", ""))
                elif typ == "warning": self._log("WARN: " + ev.get("message", ""))
        except queue.Empty:
            pass
        if last_frame is not None and self._page == "live":
            try:
                im = Image.fromarray(last_frame).resize((896, 672)); self._photo = ImageTk.PhotoImage(im)
                self.frame_lbl.configure(image=self._photo, text="", width=896, height=672)
            except Exception as e:
                self._log(f"frame error: {e}")
        self.after(35, self._poll_live)

    # ================= timers =================
    def _tick_training(self):
        try:
            self._load_training()
            self.refresh_lbl.configure(text=f"实时刷新 · {time.strftime('%H:%M:%S')}")
        except Exception as e:
            self._log(f"训练监督刷新异常: {e}")
        self.after(1000, self._tick_training)

    def _tick_project(self):
        try:
            self._load_project()
        except Exception as e:
            self._log(f"项目进程刷新异常: {e}")
        self.after(2000, self._tick_project)

    # ================= misc =================
    def _export_json(self):
        if not self.last_result: messagebox.showinfo("没有结果", "先跑一次实时场景。"); return
        p = filedialog.asksaveasfilename(defaultextension=".json", initialfile="studio_result.json", filetypes=[("JSON", "*.json")])
        if p:
            shutil.copyfile(self.last_result.get("result_path", ""), p); self._log("已导出: " + p)

    def _open_records(self):
        p = ROOT / "experiments/m1_toy/index.html"
        if p.exists(): webbrowser.open(p.resolve().as_uri()); self._log("已在浏览器打开旧网页；在软件里也可看“项目进程”自动刷新板。")
        else: self._log("未找到旧网页 index.html")

    def _auto_test_mvp(self):
        if self._auto_test_running: self._log("连续测试正在进行。"); return
        if self.mode.get() != MODE_MVP: self._log("连续测试只支持 MVP 场景；JEPA用官方M2.12评估。"); return
        if self.engine.is_running(): self.engine.stop()
        try: n = int(self.auto_n_var.get())
        except Exception: n = 5
        n = max(1, min(30, n)); self._auto_test_running = True; self.auto_btn.configure(state="disabled")
        def job():
            try:
                from .eval_worker import run_mvp_eval
                res = run_mvp_eval(n=n, mode="scripted", seed_start=50001, visual_ckpt=str(self.visual_ckpt), write=True)
                self.q.put({"type": "log", "message": f"连续测试完成：成功 {res['n_success']}/{res['n']} = {res['success_rate']*100:.1f}% · 失败 {res.get('failure_counts')} · 结果 {res.get('out')}"})
            except Exception as e: self.q.put({"type": "error", "message": f"连续测试失败: {e}", "traceback": ""})
            finally:
                self._auto_test_running = False
                self.after(0, lambda: self.auto_btn.configure(state="normal"))
        threading.Thread(target=job, daemon=True).start()
        self._log(f"开始后台连续测试 {n} 局（新seed 50001–{50000+n}；不阻塞界面；结果写 reports/）。")

    def _compare_mvp(self):
        if self._auto_test_running: self._log("已有连续测试在跑。"); return
        if self.mode.get() != MODE_MVP: self._log("对比只支持 MVP 场景；JEPA真规划在模式①。"); return
        try: n = int(self.auto_n_var.get())
        except Exception: n = 5
        n = max(1, min(20, n))
        if self.engine.is_running(): self.engine.stop()
        self._auto_test_running = True; self.auto_btn.configure(state="disabled"); self.compare_btn.configure(state="disabled")
        self._log(f"后台对比：相同 {n} 个新种子，视觉+规则 vs 随机动作。")
        def job():
            try:
                from .eval_worker import run_mvp_eval
                a = run_mvp_eval(n=n, mode="scripted", seed_start=50001, visual_ckpt=str(self.visual_ckpt), write=True)
                b = run_mvp_eval(n=n, mode="random", seed_start=50001, write=True)
                self.q.put({"type": "log", "message": f"对比完成 N={n}：视觉+规则 {a['n_success']}/{n} ({a['success_rate']*100:.1f}%) · 随机 {b['n_success']}/{n} ({b['success_rate']*100:.1f}%) · JSON {a.get('out')} ; {b.get('out')}"})
            except Exception as e: self.q.put({"type": "error", "message": f"对比失败: {e}", "traceback": ""})
            finally:
                self._auto_test_running = False
                self.after(0, lambda: (self.auto_btn.configure(state="normal"), self.compare_btn.configure(state="normal")))
        threading.Thread(target=job, daemon=True).start()

    def _startup(self):
        self._load_project(force=True); self._load_training(force=True)
        if self.mode.get() == MODE_M254:
            self.engine.start_m254(layout=self.m249_layout_var.get(), target_idx=int(self.m249_target_var.get()),
                                   model_seed=int(self.m249_model_seed_var.get()),
                                   recording=self.record_var.get(), autostart=False)
        elif self.mode.get() == MODE_M253:
            self.engine.start_m253(layout=self.m249_layout_var.get(), target_idx=int(self.m249_target_var.get()),
                                   model_seed=int(self.m249_model_seed_var.get()),
                                   recording=self.record_var.get(), autostart=False)
        elif self.mode.get() == MODE_M249:
            self.engine.start_m249(layout=self.m249_layout_var.get(), target_idx=int(self.m249_target_var.get()),
                                   model_seed=int(self.m249_model_seed_var.get()),
                                   recording=self.record_var.get(), autostart=False)
        elif self.mode.get() == MODE_MVP:
            self._randomize()

    def _on_close(self):
        try: self.engine.stop()
        except Exception: pass
        self.destroy()


def main() -> int:
    app = StudioApp()
    app.after(50, app._poll_live)
    app.after(1000, app._tick_training)
    app.after(2000, app._tick_project)
    app.after(350, app._startup)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
