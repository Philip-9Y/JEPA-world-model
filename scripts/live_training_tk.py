"""A small real-time training monitor window (Tkinter) that shows actual live
training log lines as they are written. Used so the user can see the process
side-by-side with the real MuJoCo viewer; it is a live log monitor, not a fake
animation.
"""
from __future__ import annotations
import argparse
import time
import tkinter as tk
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, default=Path("logs/live_demo_gentle_train.log"))
    ap.add_argument("--title", default="AGENT_LIVE_TRAIN_TK - real JEPA training log")
    args = ap.parse_args(); log = args.log
    root = tk.Tk(); root.title(args.title); root.geometry("800x1000+0+0"); root.configure(bg="#050b14")
    header = tk.Label(root, text="LIVE TRAINING · real JEPA predictor fine-tune\nactual PyTorch epoch log, demo paths only", bg="#0b1b30", fg="#7fd6ff", font=("Microsoft YaHei", 13, "bold"), anchor="w", justify="left", padx=12, pady=12)
    header.pack(fill="x")
    txt = tk.Text(root, bg="#050b14", fg="#d8ecff", insertbackground="#d8ecff", font=("Consolas", 11), wrap="word", padx=12, pady=10, relief="flat", borderwidth=0)
    txt.pack(fill="both", expand=True); txt.configure(state="disabled")
    status = tk.Label(root, text="正在读取真实训练日志…", bg="#0b1b30", fg="#9fd6b0", font=("Microsoft YaHei", 10), anchor="w", padx=12, pady=8)
    status.pack(fill="x")
    seen = 0

    def refresh():
        nonlocal seen
        try:
            if log.exists():
                data = log.read_text(encoding="utf-8", errors="replace")
                if len(data) != seen:
                    seen = len(data); txt.configure(state="normal"); txt.delete("1.0", "end"); txt.insert("1.0", data); txt.see("end"); txt.configure(state="disabled"); status.config(text=f"真实训练日志实时更新中 · {time.strftime('%H:%M:%S')} · log {seen} chars")
        except Exception as exc:
            status.config(text=f"log read: {exc}")
        root.after(400, refresh)

    refresh(); root.lift(); root.attributes("-topmost", True); root.mainloop()


if __name__ == "__main__":
    main()
