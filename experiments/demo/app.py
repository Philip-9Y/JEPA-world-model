"""JEPA-Grasp real-time interactive control software (Tkinter desktop app).

Entry:  .\.venv\Scripts\python.exe -m experiments.demo.app

Truth labels are always visible:
  Mode 1: M2.12 TRUE JEPA beam planning, single standard cube, state 23-D.
  Mode 2: random-one-object -> basket MVP; vision classifier + rule/scripted
          low-level control; NOT JEPA/world-model planning.

The live worker is experiments/demo/engine.py (background thread).
It NEVER reads recorded action traces; every decision uses the current state.
"""
from __future__ import annotations

import json
import queue
import random
import shutil
import threading
import time
import webbrowser
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import numpy as np
from PIL import Image, ImageTk

from experiments.m2_sim.reach_baseline import ROOT
from .commands import parse_instruction
from .engine import LiveEngine
from .perception import DEFAULT_VISUAL_CKPT
from .scenes import BIN_NAMES, COLOR_NAMES, LIVE_CAMERA, SPECS


MODE_JEPA = "jepa"
MODE_MVP = "mvp"
MODE_LABELS = {
    MODE_JEPA: "① 真JEPA证据舱 · M2.12 单方块（每步在线beam规划）",
    MODE_MVP: "② 随机1物体→入篮 MVP · 视觉+规则（非JEPA）",
}
TRUTH_JEPA = ("真 JEPA 在环：23维状态 → 编码器z16 → M2.11预测器展开H=3/B=8 → "
              "M2.10价值/先验 → 选第1动作 → 真实MuJoCo执行 → 重新观测/重规划。单方块；非视觉；非分篮。")
TRUTH_MVP = ("非 JEPA：128×128物体中心图 → M2.25b六类视觉分类；M2.21/规则IK+阶段抓取；"
             "手写放置到篮位。仅作实时交互 MVP，不能称为世界模型规划。")
TRAIN_VIS_DIR = ROOT / "experiments/m2_sim/runs/demo_train_visual"


def _short_ckpt(p: Path | None) -> str:
    if p is None:
        return "—"
    try:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))
    except Exception:
        return str(p)


class DemoApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("JEPA-Grasp · 实时交互控制台（不是回放）")
        self.geometry("1380x930")
        self.minsize(1200, 820)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.q: queue.Queue = queue.Queue()
        self.engine = LiveEngine(self.q)
        self.mode = tk.StringVar(value=MODE_MVP)
        self.mode_label_var = tk.StringVar(value=MODE_LABELS[MODE_MVP])
        self.visual_ckpt = (TRAIN_VIS_DIR / "best.pt") if (TRAIN_VIS_DIR / "best.pt").exists() else DEFAULT_VISUAL_CKPT
        self.last_result: dict | None = None
        self._photo = None
        self._last_rgb = None
        self._scene_meta: dict = {}
        self._manual = False
        self._auto_test_running = False
        self._build_ui()
        self._refresh_model_label()
        self.after(50, self._poll)
        self.after(350, self._startup)

    # ---------------- layout ----------------
    def _build_ui(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Title.TLabel", font=("Microsoft YaHei", 16, "bold"))
        style.configure("Banner.TLabel", font=("Microsoft YaHei", 9), background="#eef4fb", foreground="#1f3d5c")
        style.configure("Mode.TLabel", font=("Microsoft YaHei", 9, "bold"), foreground="#0b5f3b")
        style.configure("Danger.TLabel", font=("Microsoft YaHei", 9, "bold"), foreground="#8a1f1f")
        style.configure("Big.TButton", font=("Microsoft YaHei", 10, "bold"), padding=5)
        self.configure(bg="#eef4fb")

        top = ttk.Frame(self, padding=(10, 8))
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(top, text="JEPA-Grasp 实时交互控制台", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="   每一决策都由当前状态重新计算 · 历史回放不在本窗口控制路径", style="Mode.TLabel").pack(side="left")
        ttk.Label(top, text="真实MuJoCo物理步进 · 可暂停/接管/改目标/强制重规划", foreground="#555").pack(side="right")

        # left control area (scrollable canvas not needed at 930 high; keep compact)
        left = ttk.Frame(self, padding=(10, 0, 6, 8))
        left.grid(row=1, column=0, sticky="ns")
        self.left = left
        right = ttk.Frame(self, padding=(6, 0, 10, 8))
        right.grid(row=1, column=1, sticky="nsew")
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(1, weight=1)

        # mode
        mf = ttk.LabelFrame(left, text="模式（真实标签）", padding=6)
        mf.pack(fill="x", pady=(0, 6))
        self.mode_cb = ttk.Combobox(mf, textvariable=self.mode_label_var, state="readonly", width=46,
                                    values=[MODE_LABELS[MODE_JEPA], MODE_LABELS[MODE_MVP]])
        self.mode_cb.pack(fill="x")
        self.mode_cb.bind("<<ComboboxSelected>>", self._on_mode_ui)
        self.truth = ttk.Label(mf, text="", style="Banner.TLabel", wraplength=360, justify="left", padding=4)
        self.truth.pack(fill="x", pady=(5, 0))

        # JEPA options
        self.jepa_frame = ttk.LabelFrame(left, text="M2.12 真JEPA选项（单方块）", padding=6)
        self.jepa_frame.pack(fill="x", pady=(0, 6))
        row = ttk.Frame(self.jepa_frame); row.pack(fill="x")
        ttk.Label(row, text="目标 seed:").pack(side="left")
        self.target_seed_var = tk.StringVar(value="0")
        ttk.Combobox(row, textvariable=self.target_seed_var, values=[str(i) for i in range(12)], width=5, state="readonly").pack(side="left", padx=(3, 10))
        ttk.Label(row, text="模型 seed:").pack(side="left")
        self.jepa_model_seed_var = tk.StringVar(value="0")
        ttk.Combobox(row, textvariable=self.jepa_model_seed_var, values=["0", "1", "2"], width=4, state="readonly").pack(side="left", padx=(3, 0))
        ttk.Label(self.jepa_frame, text="目标0–2=seen；8–11=heldout。每步都重新算，非回放；无视觉、无篮子。", foreground="#555", wraplength=360).pack(anchor="w", pady=(4, 0))

        # MVP options
        self.mvp_frame = ttk.LabelFrame(left, text="随机1物体 MVP（六类固定预设；非JEPA）", padding=6)
        self.mvp_frame.pack(fill="x", pady=(0, 6))
        r1 = ttk.Frame(self.mvp_frame); r1.pack(fill="x")
        ttk.Label(r1, text="物体类别:").pack(side="left")
        self.class_display_var = tk.StringVar(value=self._class_display(0))
        self.class_cb = ttk.Combobox(r1, textvariable=self.class_display_var, values=[self._class_display(i) for i in range(len(SPECS))], state="readonly", width=19)
        self.class_cb.pack(side="left", padx=3); self.class_cb.bind("<<ComboboxSelected>>", self._sync_text_from_controls)
        ttk.Label(r1, text="目标篮:").pack(side="left", padx=(8, 0))
        self.bin_var = tk.StringVar(value="A")
        self.bin_cb = ttk.Combobox(r1, textvariable=self.bin_var, values=list(BIN_NAMES), width=3, state="readonly")
        self.bin_cb.pack(side="left", padx=3); self.bin_cb.bind("<<ComboboxSelected>>", self._on_bin_ui)
        r2 = ttk.Frame(self.mvp_frame); r2.pack(fill="x", pady=(5, 0))
        ttk.Label(r2, text="场景 seed:").pack(side="left")
        self.scene_seed_var = tk.StringVar(value="50001")
        ttk.Entry(r2, textvariable=self.scene_seed_var, width=8).pack(side="left", padx=3)
        ttk.Button(r2, text="随机生成物体", command=self._randomize).pack(side="left", padx=4)
        ttk.Label(self.mvp_frame, text="随机：类别/位置/目标篮；颜色由类别固定，姿态对齐夹爪（随机偏航未做，会在报告说明）。", foreground="#777", wraplength=360).pack(anchor="w", pady=(3, 0))
        r3 = ttk.Frame(self.mvp_frame); r3.pack(fill="x", pady=(5, 0))
        ttk.Label(r3, text="文字指令:").pack(anchor="w")
        self.text_var = tk.StringVar(value="")
        ttk.Entry(r3, textvariable=self.text_var, width=50).pack(fill="x", pady=(2, 2))
        ttk.Button(r3, text="应用文字指令（解析为 GoalSpec）", command=self._apply_text).pack(anchor="w")
        self.goal_label = ttk.Label(self.mvp_frame, text="当前 GoalSpec: —", foreground="#1f3d5c", wraplength=360)
        self.goal_label.pack(anchor="w", pady=(3, 0))

        # visual model
        vf = ttk.LabelFrame(left, text="视觉模型（MVP 识别；最新/最佳来自训练软件）", padding=6)
        vf.pack(fill="x", pady=(0, 6))
        self.model_label = ttk.Label(vf, text="", foreground="#333", wraplength=360); self.model_label.pack(anchor="w")
        bv = ttk.Frame(vf); bv.pack(fill="x", pady=(3, 0))
        ttk.Button(bv, text="加载最新", command=lambda: self._load_visual("latest")).pack(side="left")
        ttk.Button(bv, text="加载最佳", command=lambda: self._load_visual("best")).pack(side="left", padx=4)
        ttk.Button(bv, text="用现有M2.25b", command=lambda: self._set_visual(DEFAULT_VISUAL_CKPT, "现有M2.25b")).pack(side="left")

        # controls
        cf = ttk.LabelFrame(left, text="运行控制（随时介入）", padding=6)
        cf.pack(fill="x", pady=(0, 6))
        br = ttk.Frame(cf); br.pack(fill="x")
        ttk.Button(br, text="▶ 开始", style="Big.TButton", command=self._start_or_resume).pack(side="left")
        ttk.Button(br, text="⏸ 暂停", command=self._pause).pack(side="left", padx=4)
        ttk.Button(br, text="继续", command=self._resume).pack(side="left")
        ttk.Button(br, text="⏹ 终止", command=self._terminate).pack(side="left", padx=4)
        br2 = ttk.Frame(cf); br2.pack(fill="x", pady=(5, 0))
        ttk.Button(br2, text="强制重新规划", command=self._replan).pack(side="left")
        self.record_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(br2, text="录GIF（真实渲染帧）", variable=self.record_var, command=self._on_record_toggle).pack(side="left", padx=10)
        ttk.Label(br2, text="速度倍率").pack(side="left", padx=(6, 2))
        self.speed_var = tk.DoubleVar(value=1.0)
        self.speed_scale = ttk.Scale(cf, from_=0.2, to=1.0, variable=self.speed_var, orient="horizontal", command=self._on_speed)
        self.speed_scale.pack(fill="x", pady=(3, 0))
        self.speed_lbl = ttk.Label(cf, text="1.00×（默认=原速；降低会改变时序，不保证成功）", foreground="#666")
        self.speed_lbl.pack(anchor="w")
        self.manual_btn = ttk.Button(cf, text="手动接管（关）", command=self._toggle_manual)
        self.manual_btn.pack(anchor="w", pady=(4, 0))
        mj = ttk.Frame(cf); mj.pack(fill="x", pady=(3, 0))
        for txt, name, delta in [("肩−", "q1", -.08), ("肩+", "q1", .08), ("肘−", "q2", -.08), ("肘+", "q2", .08),
                                 ("升−", "lift", -.012), ("升+", "lift", .012),
                                 ("夹爪开", "finger", -.02), ("夹爪合", "finger", .02)]:
            ttk.Button(mj, text=txt, width=5, command=lambda n=name, d=delta: self._jog(n, d)).pack(side="left", padx=1)

        # export / info
        ef = ttk.LabelFrame(left, text="结果与历史", padding=6)
        ef.pack(fill="x", pady=(0, 0))
        e1 = ttk.Frame(ef); e1.pack(fill="x")
        ttk.Button(e1, text="导出本次JSON", command=self._export_json).pack(side="left")
        ttk.Button(e1, text="打开项目实践记录网页", command=self._open_records).pack(side="left", padx=4)
        ttk.Label(e1, text="N=").pack(side="left", padx=(10, 0))
        self.auto_n_var = tk.StringVar(value="5")
        ttk.Spinbox(e1, from_=1, to=30, width=4, textvariable=self.auto_n_var).pack(side="left")
        self.auto_btn = ttk.Button(e1, text="连续测N次(规则)", command=self._auto_test_mvp)
        self.auto_btn.pack(side="left", padx=4)
        self.compare_btn = ttk.Button(e1, text="对比规则vs随机", command=self._compare_mvp)
        self.compare_btn.pack(side="left", padx=2)
        self.auto_lbl = ttk.Label(ef, text="训练软件请另开入口：python -m experiments.demo.train_app", foreground="#666", wraplength=360)
        self.auto_lbl.pack(anchor="w", pady=(3, 0))

        # right: status + frame + trace
        right.grid_rowconfigure(2, weight=1)
        right.grid_columnconfigure(0, weight=1)
        sf = ttk.Frame(right); sf.grid(row=0, column=0, sticky="ew")
        self.stage_lbl = tk.Label(sf, text="阶段: 空闲", bg="#eef4fb", fg="#123", font=("Microsoft YaHei", 11, "bold"), anchor="w")
        self.stage_lbl.pack(fill="x")
        self.recog_lbl = tk.Label(sf, text="识别: —", bg="#eef4fb", fg="#234", anchor="w")
        self.recog_lbl.pack(fill="x")
        self.metrics_lbl = tk.Label(sf, text="决策 — | 单步规划 — ms | VRAM — MB | 成功率 —", bg="#eef4fb", fg="#234", anchor="w")
        self.metrics_lbl.pack(fill="x")
        self.result_lbl = tk.Label(sf, text="结果: —", bg="#eef4fb", fg="#123", anchor="w", font=("Microsoft YaHei", 10, "bold"))
        self.result_lbl.pack(fill="x")
        fimg = ttk.Frame(right); fimg.grid(row=1, column=0, sticky="ew", pady=(4, 4))
        self.frame_lbl = tk.Label(fimg, text="真实 MuJoCo 画面", bg="black", fg="#bbb", width=80, height=30)
        self.frame_lbl.pack()
        tf = ttk.LabelFrame(right, text="世界模型/规则 逐决策真实信息（新算，不回放）", padding=4)
        tf.grid(row=2, column=0, sticky="nsew", pady=(0, 4))
        tf.grid_rowconfigure(0, weight=1); tf.grid_columnconfigure(0, weight=1)
        self.trace_txt = scrolledtext.ScrolledText(tf, height=8, font=("Consolas", 10), wrap="word", bg="#08111f", fg="#d8ecff")
        self.trace_txt.grid(row=0, column=0, sticky="nsew")
        lf = ttk.LabelFrame(right, text="运行日志", padding=4)
        lf.grid(row=3, column=0, sticky="nsew")
        lf.grid_rowconfigure(0, weight=1); lf.grid_columnconfigure(0, weight=1)
        self.log_txt = scrolledtext.ScrolledText(lf, height=6, font=("Consolas", 9), wrap="word", bg="#f6f9fc")
        self.log_txt.grid(row=0, column=0, sticky="nsew")
        self._on_mode_ui()
        self._log("软件启动。实时逐决策；历史回放脚本不在控制路径。")

    def _class_display(self, idx: int) -> str:
        n = SPECS[idx][0]
        return f"{COLOR_NAMES.get(n, '')} · {n}"

    def _class_idx(self) -> int:
        s = self.class_display_var.get()
        for i, spec in enumerate(SPECS):
            if spec[0] in s:
                return i
        return 0

    def _on_mode_ui(self, *_):
        label = self.mode_label_var.get()
        m = MODE_JEPA if label.startswith("①") else MODE_MVP
        self.mode.set(m)
        self.truth.configure(text=TRUTH_JEPA if m == MODE_JEPA else TRUTH_MVP,
                             background="#e8f7ef" if m == MODE_JEPA else "#fff7e0")
        if m == MODE_JEPA:
            self.jepa_frame.pack(fill="x", pady=(0, 6), after=self.truth.master)
            self.mvp_frame.pack_forget()
        else:
            try: self.jepa_frame.pack_forget()
            except Exception: pass
            self.mvp_frame.pack(fill="x", pady=(0, 6), after=self.truth.master)
        self._sync_text_from_controls()
        self._log(f"切换到：{label}")

    def _sync_text_from_controls(self, *_):
        if self.mode.get() != MODE_MVP:
            return
        idx = self._class_idx(); n = SPECS[idx][0]
        b = self.bin_var.get()
        self.text_var.set(f"把{COLOR_NAMES.get(n, '')}方块放进{b}篮")
        self._update_goal_label(f"类别={n} 目标篮={b}（文字/结构化统一解析）")

    def _update_goal_label(self, s: str) -> None:
        self.goal_label.configure(text="当前 GoalSpec: " + s)

    # ---------------- actions ----------------
    def _startup(self) -> None:
        self._randomize()

    def _visual_label(self) -> None:
        self.model_label.configure(text=f"当前视觉权重: {_short_ckpt(self.visual_ckpt)}\n"
                                       f"（分类器只做识别；不参与动作预测。latest/best 目录: {_short_ckpt(TRAIN_VIS_DIR)}）")

    def _refresh_model_label(self) -> None:
        self._visual_label()

    def _set_visual(self, p: Path, how: str) -> None:
        self.visual_ckpt = Path(p)
        self._refresh_model_label()
        self._log(f"视觉模型切换为 {how}: {_short_ckpt(self.visual_ckpt)}（下次生成/开始生效）")

    def _load_visual(self, which: str) -> None:
        p = TRAIN_VIS_DIR / f"{which}.pt"
        if not p.exists():
            messagebox.showinfo("没有训练产物", f"未找到 {_short_ckpt(p)}。\n请先运行训练软件：python -m experiments.demo.train_app 或 train_worker。")
            return
        self._set_visual(p, which)
        if self.engine.is_running():
            self._log("当前场景还在用旧权重；点【随机生成物体】或重新开始后使用新权重。")

    def _randomize(self) -> None:
        if self.mode.get() == MODE_JEPA:
            self._log("JEPA 模式用目标/模型 seed；点【开始】。")
            return
        # pick a new class + scene seed; default seed input if valid else random
        try:
            old_seed = int(self.scene_seed_var.get())
        except Exception:
            old_seed = 50001
        idx = random.randrange(len(SPECS))
        seed = random.randrange(50001, 60000)
        if seed == old_seed:
            seed += 1
        bin_name = random.choice(list(BIN_NAMES))
        self.class_display_var.set(self._class_display(idx))
        self.scene_seed_var.set(str(seed)); self.bin_var.set(bin_name)
        self._sync_text_from_controls()
        self._log(f"随机生成：{SPECS[idx][0]} · {COLOR_NAMES[SPECS[idx][0]]} · seed={seed} · 篮={bin_name}")
        self.engine.start_mvp(spec_idx=idx, scene_seed=seed, bin_name=bin_name,
                              goal_class=SPECS[idx][0], visual_ckpt=self.visual_ckpt,
                              recording=self.record_var.get(), autostart=False)

    def _goal_from_inputs(self):
        if self.mode.get() == MODE_JEPA:
            return None
        txt = self.text_var.get().strip()
        idx = self._class_idx(); n = SPECS[idx][0]
        if txt:
            try:
                g = parse_instruction(txt, seed=int(self.scene_seed_var.get() or 0),
                                      default_bin=self.bin_var.get(), default_class=n)
            except Exception as e:
                messagebox.showwarning("指令解析失败", str(e)); return None
            if g.target_class:
                # update combobox to parsed class
                for i, s in enumerate(SPECS):
                    if s[0] == g.target_class:
                        self.class_display_var.set(self._class_display(i)); break
            if g.destination_bin:
                self.bin_var.set(g.destination_bin)
            return g
        from .commands import build_structured_goal
        return build_structured_goal(target_class=n, destination_bin=self.bin_var.get(),
                                     speed_scale=self.speed_var.get(), priority=0,
                                     seed=int(self.scene_seed_var.get() or 0), target_object_id=0)

    def _apply_text(self) -> None:
        g = self._goal_from_inputs()
        if g is None:
            return
        self._update_goal_label(f"目标类别={g.target_class} | 篮={g.destination_bin} | 速度={g.speed_scale:.2f}× | 优先级={g.priority}")
        if self.engine.is_running() and self.mode.get() == MODE_MVP:
            self.engine.set_bin(g.destination_bin or self.bin_var.get())
            if g.target_class and g.target_class != self._scene_meta.get("class_name"):
                self._log(f"注意：当前场景只有 {self._scene_meta.get('class_name')}；改目标类别需重新生成物体/重新开始。")
        self._log(f"指令已解析为 GoalSpec：{g.raw_text!r} → 类别={g.target_class}, 篮={g.destination_bin}, speed={g.speed_scale:.2f}")

    def _start_or_resume(self) -> None:
        if self.mode.get() == MODE_JEPA:
            try:
                ts = int(self.target_seed_var.get()); ms = int(self.jepa_model_seed_var.get())
            except Exception:
                ts = 0; ms = 0
            self.engine.start_jepa(target_seed=ts, model_seed=ms, recording=self.record_var.get(), autostart=True)
            self._log(f"开始真JEPA：target_seed={ts}, model_seed={ms}；每步重新编码/beam/执行。")
            return
        st = self.engine.get_status()
        if self.engine.is_running() and st.get("stage") in ("ready_paused", "paused", "ready"):
            self.engine.resume(); self._log("继续预览场景。"); return
        g = self._goal_from_inputs()
        if g is None:
            return
        self._update_goal_label(f"目标类别={g.target_class} | 篮={g.destination_bin} | 速度={g.speed_scale:.2f}× | 优先级={g.priority}")
        idx = self._class_idx(); seed = int(self.scene_seed_var.get() or 50001)
        self.engine.start_mvp(spec_idx=idx, scene_seed=seed, bin_name=g.destination_bin or self.bin_var.get(),
                              goal_class=g.target_class or SPECS[idx][0], visual_ckpt=self.visual_ckpt,
                              recording=self.record_var.get(), autostart=True)
        self._log(f"开始实时MVP：{SPECS[idx][0]} → {g.destination_bin}（视觉+规则，非JEPA）")

    def _pause(self) -> None:
        if self.engine.is_running(): self.engine.pause(); self._log("用户暂停：物理步进停止。")
        else: self._log("当前未运行，无需暂停。")

    def _resume(self) -> None:
        if self.engine.is_running(): self.engine.resume(); self._log("继续：从当前真实状态接着走。")
        else: self._log("当前未运行；点开始。")

    def _terminate(self) -> None:
        if self.engine.is_running(): self.engine.stop(); self._log("用户终止；结果会记 ABORTED。")
        else: self._log("当前未运行。")

    def _replan(self) -> None:
        if self.engine.is_running(): self.engine.force_replan(); self._log("已请求强制重新规划（下一决策生效）。")
        else: self._log("当前未运行。")

    def _on_speed(self, *_) -> None:
        s = float(self.speed_var.get())
        self.engine.set_speed(s)
        self.speed_lbl.configure(text=f"{s:.2f}×（1.00=原速；低于1会平滑动作，可能改变时序）")

    def _on_record_toggle(self) -> None:
        self.engine.set_recording(bool(self.record_var.get()))

    def _on_bin_ui(self, *_):
        if self.engine.is_running() and self.mode.get() == MODE_MVP:
            self.engine.set_bin(self.bin_var.get())
        self._sync_text_from_controls()

    # ---------------- manual ----------------
    def _toggle_manual(self) -> None:
        if not self.engine.is_running():
            self._log("没有运行中的场景；先开始/生成。"); return
        self._manual = not self._manual
        self.engine.set_manual(self._manual)
        self.manual_btn.configure(text="手动接管（开）" if self._manual else "手动接管（关）")
        self._log("手动接管" if self._manual else "交还自动控制")

    def _jog(self, name: str, delta: float) -> None:
        if not self.engine.is_running():
            self._log("没有运行中的场景；先开始/生成。"); return
        if not self._manual:
            self._manual = True; self.manual_btn.configure(text="手动接管（开）"); self.engine.set_manual(True)
        self.engine.jog(name, delta)

    # ---------------- output / events ----------------
    def _log(self, s: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_txt.insert("end", f"[{ts}] {s}\n"); self.log_txt.see("end")
        if int(self.log_txt.index("end-1c").split(".")[0]) > 400:
            self.log_txt.delete("1.0", "100.0")

    def _poll(self) -> None:
        last_frame = None
        try:
            while True:
                ev = self.q.get_nowait()
                typ = ev.get("type")
                if typ == "frame":
                    last_frame = ev.get("rgb")
                    self._last_rgb = last_frame
                elif typ == "status":
                    self.stage_lbl.configure(text=f"阶段: {ev.get('stage', '')} · {ev.get('message', '')}")
                    if "plan_ms" in ev:
                        self.metrics_lbl.configure(text=f"决策 {ev.get('decision', '—')} | 单步规划 {float(ev.get('plan_ms') or 0):.1f} ms | VRAM {float(ev.get('vram_mb') or 0):.1f} MB | 成功率 —")
                elif typ == "scene":
                    self._scene_meta = ev.get("meta", {})
                    m = self._scene_meta
                    if m.get("mode") == "mvp_random1" and m.get("class_name"):
                        for i, s in enumerate(SPECS):
                            if s[0] == m["class_name"]:
                                self.class_display_var.set(self._class_display(i)); break
                        if m.get("scene_seed") is not None: self.scene_seed_var.set(str(m["scene_seed"]))
                        if m.get("bin_name"): self.bin_var.set(m["bin_name"])
                elif typ == "recognition":
                    rec = ev.get("recognise", {})
                    if rec.get("class_name"):
                        self.recog_lbl.configure(text=f"识别: {rec['class_name']} · 置信度 {rec.get('confidence', 0)*100:.1f}% · 来源 {rec.get('source','')}")
                    else:
                        self.recog_lbl.configure(text=f"识别: {rec.get('note', '未用视觉分类（状态JEPA）')}")
                elif typ == "step":
                    tr = ev.get("trace", {})
                    if self.mode.get() == MODE_JEPA:
                        z = tr.get("z", [])
                        zs = ",".join(f"{v:+.2f}" for v in z[:8]) + (" …" if len(z) > 8 else "")
                        self.trace_txt.insert("end", f"决策{tr.get('decision')} | gate={tr.get('gate_choice')} chosen={tr.get('chosen')} changed={tr.get('changed_from_gate')} | 选中序列={tr.get('best_sequence')} | seq_score={tr.get('best_sequence_score', 0):.3f} terminal_V={tr.get('best_terminal_v', 0):.3f} | z16头8={zs} | gain={tr.get('actual_gain_mm', 0):.1f}mm xy={tr.get('actual_xy_error_mm', 0):.1f}mm contacts={tr.get('actual_contacts')} | plan={tr.get('plan_ms', 0):.1f}ms\n")
                    else:
                        self.trace_txt.insert("end", f"决策{tr.get('decision')} | stage={tr.get('stage')} | source={tr.get('source')} | gain={tr.get('actual_gain_mm')} | contacts={tr.get('actual_contacts')} | success={tr.get('success')} failure={tr.get('failure_code')}\n")
                    self.trace_txt.see("end")
                    if int(self.trace_txt.index("end-1c").split(".")[0]) > 600:
                        self.trace_txt.delete("1.0", "200.0")
                elif typ == "result":
                    r = ev.get("result", {}); self.last_result = r
                    color = "#0b7a3f" if r.get("success") else "#9a2a2a"
                    self.result_lbl.configure(text=f"结果: {'成功' if r.get('success') else '失败'} · {r.get('failure_code')} · {r.get('decisions')}决策 · {r.get('result_path','')}", fg=color)
                    self._log(f"结果: success={r.get('success')} code={r.get('failure_code')} decisions={r.get('decisions')} trace={r.get('result_path')} gif={r.get('recording')}")
                elif typ == "log":
                    self._log(ev.get("message", ""))
                elif typ == "error":
                    self._log("ERROR: " + ev.get("message", "")); self._log(ev.get("traceback", ""))
                elif typ == "warning":
                    self._log("WARN: " + ev.get("message", ""))
        except queue.Empty:
            pass
        if last_frame is not None:
            try:
                im = Image.fromarray(last_frame).resize((640, 480))
                self._photo = ImageTk.PhotoImage(im)
                self.frame_lbl.configure(image=self._photo, text="", width=640, height=480)
            except Exception as e:
                self._log(f"frame error: {e}")
        self.after(35, self._poll)

    # ---------------- bottom actions ----------------
    def _export_json(self) -> None:
        if not self.last_result:
            messagebox.showinfo("没有结果", "先跑一次实时场景。"); return
        p = filedialog.asksaveasfilename(defaultextension=".json", initialfile="demo_result.json",
                                          filetypes=[("JSON", "*.json")])
        if p:
            shutil.copyfile(self.last_result.get("result_path", ""), p)
            self._log("已导出: " + p)

    def _open_records(self) -> None:
        p = ROOT / "experiments/m1_toy/index.html"
        if p.exists():
            webbrowser.open(p.resolve().as_uri())
            self._log("已在浏览器打开项目实践记录（旧网页）；数据可能需先运行 export_project_dashboard 更新。")
        else:
            self._log("未找到旧网页 index.html")

    def _auto_test_mvp(self) -> None:
        """Run N fresh-seed rule MVP episodes headlessly in a background thread."""
        if self._auto_test_running:
            self._log("连续测试正在进行。"); return
        if self.mode.get() != MODE_MVP:
            self._log("连续测试当前只支持 MVP 规则模式（JEPA另用已有M2.12评估）。"); return
        if self.engine.is_running():
            self.engine.stop()
        try: n = int(self.auto_n_var.get())
        except Exception: n = 5
        n = max(1, min(30, n))
        self._auto_test_running = True; self.auto_btn.configure(state="disabled")
        def job():
            try:
                from .eval_worker import run_mvp_eval
                res = run_mvp_eval(n=n, mode="scripted", seed_start=50001, visual_ckpt=str(self.visual_ckpt), write=True)
                self.q.put({"type": "log", "message": f"连续测试完成：成功 {res['n_success']}/{res['n']} = {res['success_rate']*100:.1f}% · 结果 {res.get('out')}"})
            except Exception as e:
                self.q.put({"type": "error", "message": f"连续测试失败: {e}", "traceback": ""})
            finally:
                self._auto_test_running = False
                self.after(0, lambda: self.auto_btn.configure(state="normal"))
        threading.Thread(target=job, daemon=True).start()
        self._log(f"开始后台连续测试 {n} 局（新鲜种子 50001–{50000+n}；不阻塞界面；结果写 reports/）。")

    def _compare_mvp(self) -> None:
        """Same fresh seeds, scripted (vision+rule) vs random-action baseline."""
        if self._auto_test_running:
            self._log("已有连续测试在跑。"); return
        if self.mode.get() != MODE_MVP:
            self._log("对比只支持 MVP 场景；JEPA真规划在模式①单方块。"); return
        try: n = int(self.auto_n_var.get())
        except Exception: n = 5
        n = max(1, min(20, n))
        if self.engine.is_running(): self.engine.stop()
        self._auto_test_running = True
        self.auto_btn.configure(state="disabled"); self.compare_btn.configure(state="disabled")
        self._log(f"开始后台对比：相同 {n} 个新种子，scripted（视觉+规则）vs random（随机动作）；JEPA不参与此场景对比。")
        def job():
            try:
                from .eval_worker import run_mvp_eval
                a = run_mvp_eval(n=n, mode="scripted", seed_start=50001, visual_ckpt=str(self.visual_ckpt), write=True)
                b = run_mvp_eval(n=n, mode="random", seed_start=50001, write=True)
                self.q.put({"type": "log", "message": f"对比完成（N={n}）：视觉+规则 {a['n_success']}/{n} ({a['success_rate']*100:.1f}%) {a.get('failure_counts')} · 随机动作 {b['n_success']}/{n} ({b['success_rate']*100:.1f}%) {b.get('failure_counts')} · JSON: {a.get('out')} ; {b.get('out')}"})
            except Exception as e:
                self.q.put({"type": "error", "message": f"对比失败: {e}", "traceback": ""})
            finally:
                self._auto_test_running = False
                self.after(0, lambda: (self.auto_btn.configure(state="normal"), self.compare_btn.configure(state="normal")))
        threading.Thread(target=job, daemon=True).start()

    def _on_close(self) -> None:
        try:
            self.engine.stop()
        except Exception:
            pass
        self.destroy()


def main() -> int:
    app = DemoApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
