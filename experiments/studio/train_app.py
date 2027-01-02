"""RuthlessGrasp model training software (Tkinter desktop app, separate entry).

Entry:  .\.venv\Scripts\python.exe -m experiments.studio.train_app

It runs REAL PyTorch training in a background thread and updates a live curve
from each epoch's metrics. It writes latest.pt / best.pt / metrics.jsonl /
manifest.json under experiments/m2_sim/runs/train_*; the live interactive
app can load the visual checkpoint (latest/best).
"""
from __future__ import annotations

import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

from experiments.m2_sim.reach_baseline import ROOT
from . import train_worker


TASKS = {
    "visual": "六类视觉识别 · M2.25b（128×128 物体中心图；给实时MVP做识别）",
    "world": "九物体一步世界模型 · M2.42（仅预测研究；未接规划）",
}


class TrainApp(tk.Tk):
    def __init__(self):
        super().__init__()
        try:
            from pathlib import Path as _P
            _ico = _P(__file__).resolve().parent.parent.parent / "assets" / "jepa_grasp_icon.ico"
            if _ico.exists(): self.iconbitmap(default=str(_ico))
        except Exception:
            pass
        self.title("RuthlessGrasp 模型训练软件（真实PyTorch训练）")
        self.geometry("1120x820"); self.minsize(960, 700)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.history: list[dict] = []
        self.current_task = "visual"
        self._build()
        self.after(100, self._poll)
        self._task_changed()

    def _build(self):
        style = ttk.Style(self)
        try: style.theme_use("clam")
        except Exception: pass
        self.configure(bg="#eef4fb")
        top = ttk.Frame(self, padding=(12, 8)); top.pack(fill="x")
        ttk.Label(top, text="RuthlessGrasp 模型训练软件", font=("Microsoft YaHei UI", 17, "bold")).pack(side="left")
        ttk.Label(top, text="   真实训练 / 每 epoch 落盘 / 最新+最佳 checkpoint", foreground="#0b5f3b", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        ttk.Label(top, text="独立入口：实验训练与实时交互分开", foreground="#666").pack(side="right")
        f = ttk.LabelFrame(self, text="训练任务（真数据、真反向传播、真 checkpoint）", padding=8); f.pack(fill="x", padx=12, pady=(0, 8))
        self.task_var = tk.StringVar(value=TASKS["visual"])
        self.task_cb = ttk.Combobox(f, textvariable=self.task_var, values=list(TASKS.values()), state="readonly", width=62)
        self.task_cb.grid(row=0, column=0, columnspan=6, sticky="ew", padx=2, pady=2)
        self.task_cb.bind("<<ComboboxSelected>>", self._task_changed)
        ttk.Label(f, text="epochs:").grid(row=1, column=0, sticky="e", pady=(6, 0))
        self.epochs_var = tk.StringVar(value="40"); ttk.Spinbox(f, from_=1, to=500, width=6, textvariable=self.epochs_var).grid(row=1, column=1, sticky="w", padx=3, pady=(6, 0))
        ttk.Label(f, text="seed:").grid(row=1, column=2, sticky="e", pady=(6, 0))
        self.seed_var = tk.StringVar(value="0"); ttk.Spinbox(f, from_=0, to=99, width=5, textvariable=self.seed_var).grid(row=1, column=3, sticky="w", padx=3, pady=(6, 0))
        ttk.Label(f, text="输出目录:").grid(row=1, column=4, sticky="e", pady=(6, 0))
        self.out_var = tk.StringVar(value=str(train_worker.DEFAULT_VIS_OUT.relative_to(ROOT)))
        ttk.Entry(f, textvariable=self.out_var, width=36).grid(row=1, column=5, sticky="ew", padx=3, pady=(6, 0))
        f.grid_columnconfigure(5, weight=1)
        self.task_note = ttk.Label(f, text="", foreground="#7a4a00", wraplength=1000, justify="left")
        self.task_note.grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 0))
        b = ttk.Frame(self, padding=(12, 0, 12, 8)); b.pack(fill="x")
        self.start_btn = ttk.Button(b, text="开始真实训练", command=self._start, style="Big.TButton")
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(b, text="停止（保留best/latest）", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.status_lbl = ttk.Label(b, text="就绪", font=("Microsoft YaHei UI", 10, "bold"), foreground="#124")
        self.status_lbl.pack(side="left", padx=12)
        ttk.Label(b, text="实时交互软件另开：python -m experiments.studio.app", foreground="#666").pack(side="right")
        pframe = ttk.LabelFrame(self, text="实时训练曲线（每 epoch 真实指标）", padding=6); pframe.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.canvas = tk.Canvas(pframe, height=260, bg="#08111f", highlightthickness=0); self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._redraw())
        stat = ttk.Frame(self); stat.pack(fill="x", padx=12, pady=(0, 6))
        self.metric_lbl = ttk.Label(stat, text="epoch — | loss — | val —", font=("Consolas", 10)); self.metric_lbl.pack(side="left")
        self.ckpt_lbl = ttk.Label(stat, text="latest.pt / best.pt 尚未生成", foreground="#555"); self.ckpt_lbl.pack(side="right")
        lf = ttk.LabelFrame(self, text="真实训练日志（来自 train_worker 的 stdout / metrics）", padding=4); lf.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.log_txt = scrolledtext.ScrolledText(lf, height=9, font=("Consolas", 9), bg="#0b1420", fg="#d8ecff")
        self.log_txt.pack(fill="both", expand=True)
        self._log("训练软件启动。任务=真实训练；不会使用回放数据；不会覆盖旧 M2.x 正式 checkpoint（除非你把输出目录指过去）。")

    def _task_changed(self, *_):
        label = self.task_var.get(); task = "visual" if label.startswith("六类") else "world"
        self.current_task = task
        if task == "visual":
            self.epochs_var.set("40"); self.out_var.set(str(train_worker.DEFAULT_VIS_OUT.relative_to(ROOT)))
            self.task_note.configure(text="数据：m2_25_objectcentric_rgb.npz（576张128×128，六类固定预设；train_mask=462，test=114）。注意：旧数据是图像hash拆的80/20，不是按轨迹；只能当识别器，不是新物体泛化；live评测用新seed 50001+。")
        else:
            self.epochs_var.set("100"); self.out_var.set(str(train_worker.DEFAULT_WORLD_OUT.relative_to(ROOT)))
            self.task_note.configure(text="数据：A/B/C训练，D布局验证；state127+action5→Δstate；只做一步预测。M2.43/44已经证明它不是成功规划器；此任务只做研究预测/演示训练。")
        self.history = []; self._redraw()

    def _log(self, s: str):
        self.log_txt.insert("end", s + "\n"); self.log_txt.see("end")
        if int(self.log_txt.index("end-1c").split(".")[0]) > 500: self.log_txt.delete("1.0", "100.0")

    def _start(self):
        if self.worker is not None and self.worker.is_alive():
            return
        self.stop_event.clear(); self.history = []
        task = self.current_task
        try:
            epochs = int(self.epochs_var.get()); seed = int(self.seed_var.get())
        except Exception:
            messagebox.showwarning("参数错误", "epochs / seed 必须是整数"); return
        out = Path(self.out_var.get().strip() or str(train_worker.DEFAULT_VIS_OUT))
        if not out.is_absolute(): out = ROOT / out
        self.start_btn.configure(state="disabled"); self.stop_btn.configure(state="normal")
        self.status_lbl.configure(text=f"训练中 [{task}] epoch 0/{epochs} ...", foreground="#0b5f3b")
        self._log(f"=== START task={task} epochs={epochs} seed={seed} out={out} ===")
        def cb(rec):
            self.q.put({"type": "metric", "rec": rec, "task": task, "epochs": epochs})
        def job():
            try:
                if task == "visual":
                    train_worker.train_visual(epochs=epochs, seed=seed, out=out, callback=cb, stop_event=self.stop_event)
                else:
                    train_worker.train_world(epochs=epochs, seed=seed, out=out, callback=cb, stop_event=self.stop_event)
                self.q.put({"type": "done", "task": task, "out": str(out), "epochs": epochs})
            except Exception as e:
                import traceback
                self.q.put({"type": "error", "message": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        self.worker = threading.Thread(target=job, daemon=True); self.worker.start()

    def _stop(self):
        self.stop_event.set(); self.stop_btn.configure(state="disabled")
        self.status_lbl.configure(text="正在停止（当前 epoch 结束后保留 latest/best）...", foreground="#8a1f1f")
        self._log("用户请求停止训练（当前 epoch 结束后退出）。")

    def _poll(self):
        try:
            while True:
                ev = self.q.get_nowait(); typ = ev.get("type")
                if typ == "metric":
                    rec = ev["rec"]; self.history.append(rec); self._log(json.dumps(rec, ensure_ascii=False))
                    self._update_metric(rec); self._redraw()
                    self.status_lbl.configure(text=f"训练中 [{ev['task']}] epoch {rec['epoch']}/{ev['epochs']}", foreground="#0b5f3b")
                elif typ == "done":
                    self.start_btn.configure(state="normal"); self.stop_btn.configure(state="disabled")
                    out = Path(ev["out"])
                    self.status_lbl.configure(text=f"训练结束（{ev['task']}）；latest/best 已保存", foreground="#0b5f3b")
                    self.ckpt_lbl.configure(text=f"latest: {out/'latest.pt'}  |  best: {out/'best.pt'}")
                    self._log(f"=== DONE === 输出 {out}；去实时交互软件点“加载最佳/最新”即可用视觉权重。")
                elif typ == "error":
                    self.start_btn.configure(state="normal"); self.stop_btn.configure(state="disabled")
                    self.status_lbl.configure(text="训练出错", foreground="#9a2a2a"); self._log("ERROR: " + ev.get("message", "")); self._log(ev.get("traceback", ""))
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _update_metric(self, rec):
        if rec.get("task") == "visual":
            self.metric_lbl.configure(text=f"epoch {rec['epoch']} | train_loss={rec['train_loss']:.4f} train_acc={rec['train_acc']:.3f} | val_acc={rec['val_acc']:.3f} macroF1={rec['val_macro_f1']:.3f} | best...")
            self.ckpt_lbl.configure(text=f"已写 latest.pt / best.pt（输出目录）")
        else:
            self.metric_lbl.configure(text=f"epoch {rec['epoch']} | train_delta_mse={rec['train_delta_mse']:.5f} | val_D_DeltaMSE={rec['val_D_delta_mse']:.5f} | persistence={rec['persistence_D']:.5f}")
            self.ckpt_lbl.configure(text="已写 latest.pt / best.pt（M2.42研究预测）")

    def _redraw(self):
        c = self.canvas; c.delete("all")
        w = max(400, c.winfo_width()); h = max(180, c.winfo_height())
        pad = 50
        c.create_rectangle(pad, 20, w - 20, h - 30, outline="#2c4968")
        if not self.history:
            c.create_text(w // 2, h // 2, text="开始训练后，这里会显示每个 epoch 的真实曲线", fill="#9fb3cc", font=("Microsoft YaHei UI", 11))
            return
        is_vis = self.current_task == "visual"
        ykey = "train_loss" if is_vis else "train_delta_mse"
        vkey = "val_loss" if is_vis else "val_D_delta_mse"
        ys = [r[ykey] for r in self.history] + [r[vkey] for r in self.history]
        ymin = min(ys); ymax = max(ys)
        if ymax - ymin < 1e-9: ymax = ymin + 1
        xs = [r["epoch"] for r in self.history]; xmax = max(xs) if max(xs) > 0 else 1
        def X(x): return pad + (x - 1) / max(1, xmax - 1) * (w - pad - 30)
        def Y(y): return h - 30 - (y - ymin) / (ymax - ymin) * (h - 60)
        def line(vals, color, width=2):
            pts = []
            for r, v in zip(self.history, vals): pts += [X(r["epoch"]), Y(v)]
            if len(pts) >= 4: c.create_line(*pts, fill=color, width=width)
            for r, v in zip(self.history, vals):
                c.create_oval(X(r["epoch"]) - 2, Y(v) - 2, X(r["epoch"]) + 2, Y(v) + 2, fill=color, outline=color)
        line([r[ykey] for r in self.history], "#4ade80"); line([r[vkey] for r in self.history], "#ffb347")
        c.create_text(pad, 11, text=("train_loss" if is_vis else "train_delta_mse"), fill="#4ade80", anchor="w", font=("Consolas", 9))
        c.create_text(pad + 150, 11, text=("val_loss" if is_vis else "val_D_delta_mse"), fill="#ffb347", anchor="w", font=("Consolas", 9))
        c.create_text(w - 20, 11, text=f"epoch {xs[-1]} | y {ymin:.4f}..{ymax:.4f}", fill="#9fb3cc", anchor="e", font=("Consolas", 9))
        if is_vis:
            c.create_text(14, h - 15, text="val_acc/macroF1见上方；旧数据为图像hash切分，仅识别演示", fill="#9fb3cc", anchor="w", font=("Microsoft YaHei UI", 8))
        else:
            c.create_text(14, h - 15, text="A/B/C训练→D布局验证；一步预测，未接规划", fill="#9fb3cc", anchor="w", font=("Microsoft YaHei UI", 8))

    def _on_close(self):
        self.stop_event.set(); self.destroy()


def main():
    app = TrainApp(); app.mainloop(); return 0


if __name__ == "__main__":
    raise SystemExit(main())
