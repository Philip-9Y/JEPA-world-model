"""Real-time PyTorch MLP training dashboard for M2.7 (Tkinter Canvas, no extra deps).

The window runs on the main thread. A worker thread performs real training and
publishes each real epoch's train/validation metrics through a thread-safe queue.
It is a live view of the training loop, NOT a replay and NOT robot control.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import font as tkfont


BG = "#08111f"
CARD = "#111d31"
CARD2 = "#0d182a"
TEXT = "#eaf2ff"
MUTED = "#8fa3bf"
GREEN = "#4ade80"
CYAN = "#38bdf8"
ORANGE = "#fb923c"
PINK = "#f472b6"
GRID = "#26364f"


class LiveMLPTrainingWindow:
    def __init__(self, total_epochs: int, seeds: list[int], hidden: int = 64, batch: int = 256, learning_rate: float = 1e-3):
        self.total_epochs = int(total_epochs)
        self.seeds = list(seeds)
        self.hidden = int(hidden)
        self.batch = int(batch)
        self.learning_rate = float(learning_rate)
        self.queue: queue.Queue = queue.Queue()
        self.seed_index = 0
        self.current_seed = self.seeds[0] if self.seeds else 0
        self.current_epoch = 0
        self.done = False
        self.error: BaseException | None = None
        self.closed = False
        self.finished_at = None
        self.linger_ms = 0
        self.history: list[dict] = []
        self.last: dict | None = None
        self.seed_summaries: list[dict] = []
        self.W, self.H = 1160, 840
        self.root = tk.Tk()
        self.root.title("JEPA-Grasp · M2.7 LiftReadinessNet · 实时训练")
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x = max(20, (sw - self.W) // 2)
        y = max(20, (sh - self.H) // 2 - 10)
        self.root.geometry(f"{self.W}x{self.H}+{x}+{y}")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.canvas = tk.Canvas(self.root, width=self.W, height=self.H, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self._redraw()
        self.root.after(40, self._poll)

    # ---------- worker -> UI ----------
    def emit_epoch(self, record: dict) -> None:
        self.queue.put(("epoch", dict(record)))

    def emit_seed(self, seed: int, index: int, total: int) -> None:
        self.queue.put(("seed", {"seed": int(seed), "index": int(index), "total": int(total)}))

    def emit_done(self, summary: dict | None = None) -> None:
        self.queue.put(("done", summary or {}))

    def emit_error(self, error_text: str) -> None:
        self.queue.put(("error", error_text))

    def run_with(self, worker, linger_seconds: float = 8.0) -> None:
        """Run worker(window) in background; keep the real Tk window on main thread."""
        self.linger_ms = max(0, int(linger_seconds * 1000))

        def target():
            try:
                worker(self)
            except BaseException as exc:  # surface in main thread after mainloop ends
                self.error = exc
                self.emit_error(f"{type(exc).__name__}: {exc}")
                try:
                    self.queue.put(("abort", repr(exc)))
                except Exception:
                    pass

        threading.Thread(target=target, name="m2_7-training-worker", daemon=True).start()
        self.root.mainloop()
        if self.error is not None:
            raise self.error

    def _poll(self) -> None:
        changed = False
        try:
            while True:
                kind, data = self.queue.get_nowait()
                changed = True
                if kind == "seed":
                    self.current_seed = data["seed"]; self.seed_index = data["index"]; self.current_epoch = 0
                    self.history = []; self.last = None
                elif kind == "epoch":
                    self.history.append(data); self.last = data; self.current_epoch = int(data.get("epoch", self.current_epoch + 1))
                elif kind == "done":
                    self.done = True; self.finished_at = time.monotonic()
                    if self.linger_ms <= 0:
                        self.root.after(50, self._finish_close)
                    else:
                        self.root.after(self.linger_ms, self._finish_close)
                elif kind == "seed_summary":
                    self.seed_summaries.append(data)
                elif kind == "error":
                    # keep last metrics visible; status line shows the error
                    self.error_text = str(data)
        except queue.Empty:
            pass
        if changed and not self.closed:
            self._redraw()
        if not self.closed:
            self.root.after(35, self._poll)

    def _on_close(self) -> None:
        # Closing while training is running would orphan a daemon worker and lose
        # the final checkpoint; tell the user the real run is still in progress.
        if not self.done and not hasattr(self, "error_text"):
            self._notice = "训练仍在进行，完成后窗口会自动保留几秒；请等它结束。"
            self._redraw()
            return
        self._finish_close()

    def _finish_close(self) -> None:
        if not self.closed:
            self.closed = True
            try:
                self.root.quit()
                self.root.destroy()
            except Exception:
                pass

    # ---------- drawing helpers ----------
    def _rect(self, x0, y0, x1, y1, fill, outline="", width=1, radius=14):
        # Canvas rounded rectangle using polygon with smooth=True.
        if radius <= 0:
            return self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline=outline, width=width)
        pts = [x0 + radius, y0, x1 - radius, y0, x1, y0, x1, y0 + radius, x1, y1 - radius, x1, y1, x1 - radius, y1,
               x0 + radius, y1, x0, y1, x0, y1 - radius, x0, y0 + radius, x0, y0]
        return self.canvas.create_polygon(pts, smooth=True, splinesteps=16, fill=fill, outline=outline, width=width)

    def _text(self, x, y, text, size=12, fill=TEXT, weight="normal", anchor="nw", family="Microsoft YaHei UI"):
        return self.canvas.create_text(x, y, text=text, fill=fill, anchor=anchor, font=(family, size, weight))

    def _card(self, x0, y0, x1, y1, fill=CARD, outline="", radius=14):
        return self._rect(x0, y0, x1, y1, fill, outline, 1, radius)

    def _chart(self, x0, y0, w, h, title, series, ymin, ymax, yfmt="{:.3f}"):
        """series: list of (label,color,list_of_(x,y))."""
        self._card(x0, y0, x0 + w, y0 + h, CARD2, GRID, 12)
        self._text(x0 + 16, y0 + 12, title, 13, TEXT, "bold")
        lx = x0 + 16
        for label, color, _ in series:
            self.canvas.create_line(lx, y0 + 42, lx + 16, y0 + 42, fill=color, width=3)
            self.canvas.create_text(lx + 22, y0 + 42, text=label, fill=MUTED, anchor="w", font=("Segoe UI", 9))
            lx += 24 + len(label) * 7
        px0, py0, px1, py1 = x0 + 52, y0 + 62, x0 + w - 18, y0 + h - 30
        for gy in range(4):
            yy = py1 - (py1 - py0) * gy / 3.0
            self.canvas.create_line(px0, yy, px1, yy, fill=GRID)
            val = ymin + (ymax - ymin) * gy / 3.0
            self._text(px0 - 8, yy, yfmt.format(val), 8, MUTED, anchor="e", family="Segoe UI")
        self._text(px0, py1 + 8, "epoch 1", 8, MUTED, anchor="nw", family="Segoe UI")
        self._text(px1, py1 + 8, f"epoch {self.total_epochs}", 8, MUTED, anchor="ne", family="Segoe UI")
        if self.current_epoch > 1:
            px = px0 + (px1 - px0) * (self.current_epoch - 1) / max(1, self.total_epochs - 1)
            self.canvas.create_line(px, py0, px, py1, fill="#334155", dash=(2, 4))
        for label, color, pts in series:
            if len(pts) < 1:
                continue
            coords = []
            for ex, ey in pts:
                xx = px0 + (px1 - px0) * (max(1, ex) - 1) / max(1, self.total_epochs - 1)
                yy = py1 - (py1 - py0) * max(0.0, min(1.0, (ey - ymin) / (ymax - ymin)))
                coords.extend([xx, yy])
            if len(coords) >= 4:
                self.canvas.create_line(*coords, fill=color, width=3, smooth=True)
            if len(coords) >= 2:
                self.canvas.create_oval(coords[-2] - 4, coords[-1] - 4, coords[-2] + 4, coords[-1] + 4, fill=color, outline="")

    def _draw_arch(self, y):
        boxes = [("输入 23维", "qpos12 + qvel11"), ("Linear 23→64", "SiLU 激活"), ("Linear 64→64", "SiLU 激活"),
                 ("Linear 64→1", "输出1个 logit"), ("sigmoid", "p = 能稳抬概率")]
        colors = [CYAN, "#60a5fa", "#818cf8", PINK, GREEN]
        n = len(boxes); gap = 30; total_w = self.W - 64; bw = (total_w - gap * (n - 1)) / n
        for i, ((t1, t2), col) in enumerate(zip(boxes, colors)):
            x0 = 32 + i * (bw + gap); x1 = x0 + bw
            self._card(x0, y, x1, y + 68, CARD, col, 12)
            self._text((x0 + x1) / 2, y + 16, t1, 11, TEXT, "bold", "n")
            self._text((x0 + x1) / 2, y + 43, t2, 9, MUTED, "normal", "n", "Segoe UI")
            if i < n - 1:
                ax = x1 + 18
                self.canvas.create_line(ax - 9, y + 34, ax + 4, y + 34, fill=MUTED, width=2, arrow=tk.LAST)

    def _redraw(self):
        if self.closed:
            return
        c = self.canvas
        c.delete("all")
        # header
        self._text(30, 22, "JEPA-Grasp  ·  M2.7 LiftReadinessNet", 24, TEXT, "bold")
        self._text(30, 61, "真实 PyTorch 训练实时窗口  |  MLP 23 → " + str(self.hidden) + " → " + str(self.hidden) + " → 1  |  BCEWithLogitsLoss  ·  Adam", 11, MUTED)
        # live badge
        self._card(self.W - 214, 22, self.W - 28, 62, "#0e2b28", GREEN, 20)
        self._text(self.W - 121, 42, "● TRAINING LIVE" if not self.done else "✓ TRAINING DONE", 12, GREEN, "bold", "center", "Segoe UI")
        self._text(self.W - 30, 80, "真实前向/反向/Adam更新；每轮验证后立刻刷新。不是视频回放，也不是机器人控制。", 10, MUTED, "normal", "ne")

        # KPI cards row
        y0 = 112; h = 104; gap = 12; n = 5; x0 = 26; total = self.W - 52; w = (total - gap * (n - 1)) / n
        last = self.last or {}
        vals = [("当前 seed", str(self.current_seed) if not self.done or self.current_seed is not None else "—", f"第 {self.seed_index + 1}/{len(self.seeds)} 个模型"),
                ("当前 epoch", f"{self.current_epoch}/{self.total_epochs}", "每个 epoch 更新 weights"),
                ("训练损失 train_loss", f"{last.get('train_loss', float('nan')):.4f}" if last else "—", "BCE，越低越好"),
                ("验证损失 val_loss", f"{last.get('val_loss', float('nan')):.4f}" if last else "—", "不参与反传"),
                ("验证准确率 val_acc", f"{last.get('val_acc', float('nan'))*100:.2f}%" if last else "—", "阈值 0.5")]
        for i, (lab, val, sub) in enumerate(vals):
            xx = x0 + i * (w + gap)
            self._card(xx, y0, xx + w, y0 + h, CARD)
            self._text(xx + 15, y0 + 13, lab, 10, MUTED)
            self._text(xx + 15, y0 + 34, val, 25, GREEN if i == 4 else TEXT, "bold", "nw", "Segoe UI")
            self._text(xx + 15, y0 + 76, sub, 9, MUTED, "normal", "nw", "Segoe UI")

        # second metrics strip
        sy = 228; sh = 46
        self._card(26, sy, self.W - 26, sy + sh, CARD2, GRID, 12)
        items = [("val AUC", f"{last.get('val_auc', float('nan')):.4f}" if last else "—", CYAN),
                 ("正类召回 TPR", f"{last.get('val_positive_recall', float('nan'))*100:.2f}%" if last else "—", GREEN),
                 ("val TNR", f"{last.get('val_tnr', float('nan'))*100:.2f}%" if last else "—", ORANGE),
                 ("参数量", "5,761" if self.hidden == 64 else "—", PINK),
                 ("batch / lr", f"{self.batch} / {self.learning_rate:g}", MUTED)]
        segw = (self.W - 52) / len(items)
        for i, (lab, val, col) in enumerate(items):
            sx = 26 + i * segw + 18
            self._text(sx, sy + 12, lab, 10, MUTED, "normal", "nw", "Segoe UI")
            self._text(sx + 138, sy + 12, val, 12, col, "bold", "nw", "Segoe UI")
            if i:
                c.create_line(26 + i * segw, sy + 9, 26 + i * segw, sy + sh - 9, fill=GRID)

        # charts
        hist = self.history; ep = [float(x["epoch"]) for x in hist]
        loss_train = [(x, float(y["train_loss"])) for x, y in zip(ep, hist)]
        loss_val = [(x, float(y["val_loss"])) for x, y in zip(ep, hist)]
        all_loss = [v for _, v in loss_train + loss_val]
        lmax = max(0.25, max(all_loss) * 1.12) if all_loss else 0.5
        self._chart(26, 290, 548, 236, "LOSS 曲线（越低越好）", [("train_loss", CYAN, loss_train), ("val_loss", ORANGE, loss_val)], 0.0, lmax, "{:.2f}")
        accs = [(x, float(y["val_acc"])) for x, y in zip(ep, hist)]
        aucs = [(x, float(y["val_auc"])) for x, y in zip(ep, hist)]
        self._chart(590, 290, 544, 236, "VALIDATION 曲线（越高越好）", [("val_acc", GREEN, accs), ("val_auc", PINK, aucs)], 0.55, 1.0, "{:.2f}")

        # architecture diagram
        self._text(30, 540, "模型结构（这就是正在训练的网络）", 13, TEXT, "bold")
        self._draw_arch(562)
        self._text(30, 643, "流程：读入一个 mini-batch → 前向 logits → BCEWithLogitsLoss → loss.backward() → Adam.step() → 全部训练批后评估 val → 窗口刷新这一行。", 10, MUTED)

        # footer progress
        fy = 675
        self._card(26, fy, self.W - 26, fy + 76, CARD2, GRID, 12)
        done_count = self.seed_index * self.total_epochs + self.current_epoch
        total_steps = len(self.seeds) * self.total_epochs
        if self.done:
            done_count = total_steps
        frac = max(0.0, min(1.0, done_count / max(1, total_steps)))
        self._text(44, fy + 12, f"总训练进度  {done_count}/{total_steps} epochs", 11, TEXT, "bold")
        self._text(self.W - 44, fy + 12, f"{frac*100:.1f}%", 11, GREEN, "bold", "ne", "Segoe UI")
        bx0, bx1, by = 44, self.W - 44, fy + 43
        self._card(bx0, by, bx1, by + 12, "#1d2c44", "", 6)
        if frac > 0:
            self._card(bx0, by, bx0 + max(12, (bx1 - bx0) * frac), by + 12, GREEN, "", 6)
        msg = "实时：每个 epoch 真正计算完才更新，不是预设动画。"
        if hasattr(self, "error_text"):
            msg = "发生错误：" + str(self.error_text)
        elif self.done:
            msg = "训练完成，模型已保存；窗口保留几秒供查看，随后自动关闭。"
        elif hasattr(self, "_notice"):
            msg = str(self._notice)
        self._text(44, fy + 58, msg, 9, MUTED)
        self._text(self.W - 32, 786, "M2.7 · LiftReadinessNet · 真实标签来自 MuJoCo lift 结果", 9, "#5d7290", "normal", "ne", "Segoe UI")
