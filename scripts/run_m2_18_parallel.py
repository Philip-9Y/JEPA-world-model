"""Launch M2.18A dagger and M2.18B hybrid concurrently; multiplex real logs."""
from __future__ import annotations
import subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = ROOT / "logs" / "live_demo_gentle_train.log"


def pump(proc, tag):
    for line in iter(proc.stdout.readline, ""):
        msg = f"[{tag}] {line.rstrip()}"
        print(msg, flush=True); mainlog.write(msg + "\n"); mainlog.flush()
    proc.stdout.close()


if __name__ == "__main__":
    mainlog = LOG.open("w", encoding="utf-8", buffering=1)
    mainlog.write("M2.18 TWO SMALL STEPS IN PARALLEL: A=DAgger teacher-on-student-state; B=true future + 0.5*teacher-on-student-state\n"); mainlog.flush()
    cmds = [
        ("A-DAgger", [str(PY), "-u", "-m", "experiments.m2_sim.train_m2_18_residual_variants", "--variant", "dagger", "--epochs", "8", "--out", str(ROOT / "reports" / "m2_18a_dagger_results.json")]),
        ("B-Hybrid", [str(PY), "-u", "-m", "experiments.m2_sim.train_m2_18_residual_variants", "--variant", "hybrid", "--epochs", "8", "--out", str(ROOT / "reports" / "m2_18b_hybrid_results.json")]),
    ]
    procs = [(tag, subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)) for tag, cmd in cmds]
    threads = [threading.Thread(target=pump, args=(p, tag), daemon=True) for tag, p in procs]
    for t in threads: t.start()
    for t in threads: t.join()
    codes = [(tag, p.wait()) for tag, p in procs]
    mainlog.write(f"M2.18 PARALLEL DONE: {codes}\n"); mainlog.flush(); print("M2.18 parallel done", codes, flush=True)
    sys.exit(0 if all(c == 0 for _, c in codes) else 1)
