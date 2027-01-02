"""Read-only loaders for the two live-updating panels.

* Training monitor: reads experiments/m2_sim/runs/train_visual|train_world
  (metrics.jsonl / manifest.json / latest.pt / best.pt) written by train_worker.
* Project progress: reads the old webpage data (project_dashboard_data.js +
  index.html headings/badges) and the latest entries of 执行日志.md.

Nothing here writes or launches training; the UI polls these loaders.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from experiments.m2_sim.reach_baseline import ROOT

WEB_DIR = ROOT / "experiments/m1_toy"
DASHBOARD_JS = WEB_DIR / "project_dashboard_data.js"
DASHBOARD_HTML = WEB_DIR / "index.html"
EXEC_LOG = ROOT / "执行日志.md"
RUNS = ROOT / "experiments/m2_sim/runs"

TITLES = {
    "m0": "M0 环境就绪", "m11": "M1.1 玩具世界", "m12": "M1.2 模型实验室",
    "m13": "M1.3 三随机种子对比", "m14": "M1.4 探索性诊断（多步崩与校准）",
    "m15": "M1.5 训练时修复：原生多步", "m20": "M2.0 MuJoCo 平面机械臂到达基线",
    "m21": "M2.1 脚本夹爪拾取", "m22": "M2.2 状态潜动力学基线",
    "m22c": "M2.2c 像素编码器 JEPA", "m22d": "M2.2d 冻结物理探针",
    "m22e": "M2.2e 物理接地像素JEPA", "m22f": "M2.2f 只当前latent接地",
    "m22g": "M2.2g 加宽", "m22h": "M2.2h 冻结encoder长训",
    "m22i": "M2.2g/h/i 结构改进", "m23": "M2.3 状态潜模型闭环试点",
    "m24": "M2.4 时钟技能策略", "m25": "M2.5 反事实状态世界模型",
    "m26": "M2.6 安全门控JEPA", "m27": "M2.7 LiftReadinessNet",
    "m28": "M2.8 绝对成功就绪", "m29": "M2.9 SkillGateNet",
    "m28_audit": "M2.8 独立审计", "m210": "M2.10 JEPA潜空间价值+辅助规划",
    "m211": "M2.11 多步JEPA预测器", "m212": "M2.12 多步beam MPC",
}


def _clean_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def load_dashboard() -> dict:
    """Old static webpage data + titles/badges extracted from its HTML."""
    if not DASHBOARD_JS.exists():
        return {"generatedAt": "", "entries": [], "mtime": 0.0}
    raw = DASHBOARD_JS.read_text(encoding="utf-8")
    try:
        data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except Exception:
        return {"generatedAt": "", "entries": [], "mtime": DASHBOARD_JS.stat().st_mtime}
    sections = {}
    if DASHBOARD_HTML.exists():
        h = DASHBOARD_HTML.read_text(encoding="utf-8")
        ms = list(re.finditer(r'<section[^>]*class="panel"[^>]*id="(m[^"]+)"', h))
        for i, m in enumerate(ms):
            chunk = h[m.start():(ms[i + 1].start() if i + 1 < len(ms) else len(h))]
            ht = re.search(r"<h2[^>]*>(.*?)</h2>", chunk, re.S)
            bd = re.search(r'class="badge"[^>]*>(.*?)</span>', chunk, re.S)
            key = "m14" if m.group(1) == "multistep" else m.group(1)
            sections[key] = (_clean_html(ht.group(1)) if ht else "", _clean_html(bd.group(1)) if bd else "")
    entries = []
    for k, v in data.items():
        if k == "generatedAt":
            continue
        title, badge = sections.get(k, ("", ""))
        entries.append({"key": k, "title": title or TITLES.get(k, k.upper()), "badge": badge, "data": v})
    # Keep web order (data keys are already chronological).
    return {"generatedAt": data.get("generatedAt", ""), "entries": entries,
            "mtime": max(DASHBOARD_JS.stat().st_mtime, DASHBOARD_HTML.stat().st_mtime if DASHBOARD_HTML.exists() else 0)}


def flatten_scalars(v: Any, prefix: str = "", depth: int = 0, out: list | None = None, limit: int = 120) -> list[tuple[str, str]]:
    """Flatten non-list scalar facts for a human detail pane (bounded)."""
    if out is None:
        out = []
    if len(out) >= limit:
        return out
    if isinstance(v, dict):
        for k, x in v.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if key.startswith("."):
                key = key[1:]
            if isinstance(x, (dict, list)):
                flatten_scalars(x, key, depth + 1, out, limit)
            elif x is not None and not (isinstance(x, str) and len(x) > 160):
                out.append((key, str(x)))
            if len(out) >= limit:
                break
    elif isinstance(v, list):
        if len(v) <= 8 and all(not isinstance(x, (dict, list)) for x in v):
            out.append((prefix or "list", ", ".join(str(x) for x in v)))
        else:
            for i, x in enumerate(v[:8]):
                if isinstance(x, (dict, list)):
                    flatten_scalars(x, f"{prefix}[{i}]", depth + 1, out, limit)
                else:
                    out.append((f"{prefix}[{i}]", str(x)))
            if len(v) > 8:
                out.append((prefix or "list", f"…共 {len(v)} 项"))
    else:
        out.append((prefix or "value", str(v)))
    return out


def latest_execution_entries(limit: int = 12) -> list[dict]:
    if not EXEC_LOG.exists():
        return []
    rows = []
    for line in EXEC_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("## [20"):
            m = re.match(r"## \[([^\]]+)\]\s*(#\d+)\s*(.*)", line)
            if m:
                rows.append({"date": m.group(1), "num": m.group(2), "title": m.group(3).strip(), "raw": line[3:]})
    # 执行日志顶部有固定的 #61 用户窗口约定；真正的“最新”按编号排序，不能按文件前几行。
    rows.sort(key=lambda r: int(str(r.get("num", "#0")).lstrip("#")), reverse=True)
    return rows[:limit]


def load_project_progress() -> dict:
    d = load_dashboard()
    d["latest_log"] = latest_execution_entries(12)
    d["log_mtime"] = EXEC_LOG.stat().st_mtime if EXEC_LOG.exists() else 0.0
    d["processed"] = d["mtime"] + d["log_mtime"]
    return d


def load_training_run(run_dir: str | Path) -> dict:
    """Read metrics.jsonl + manifest + checkpoint metadata; no training."""
    p = Path(run_dir)
    if not p.is_absolute():
        p = ROOT / p
    out = {"dir": str(p), "exists": p.exists(), "metrics": [], "manifest": {}, "result": {},
           "latest": None, "best": None, "mtime": 0.0, "task": "", "error": ""}
    if not p.exists():
        return out
    mf = p / "metrics.jsonl"
    if mf.exists():
        for ln in mf.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try: out["metrics"].append(json.loads(ln))
                except Exception: pass
        out["mtime"] = max(out["mtime"], mf.stat().st_mtime)
    for name in ("manifest", "result"):
        f = p / f"{name}.json"
        if f.exists():
            try: out[name] = json.loads(f.read_text(encoding="utf-8"))
            except Exception: pass
            out["mtime"] = max(out["mtime"], f.stat().st_mtime)
    for name in ("latest", "best"):
        f = p / f"{name}.pt"
        if f.exists():
            st = f.stat()
            out[name] = {"path": str(f), "mtime": st.st_mtime, "size_mb": round(st.st_size / (1024 * 1024), 2)}
            out["mtime"] = max(out["mtime"], st.st_mtime)
    # infer task
    if out["metrics"]:
        out["task"] = out["metrics"][-1].get("task", "")
    out["last_metric"] = out["metrics"][-1] if out["metrics"] else None
    out["best_metric"] = None
    if out["task"] == "visual" and out["metrics"]:
        out["best_metric"] = max(out["metrics"], key=lambda r: (r.get("val_acc", -1), -r.get("val_loss", 1e9)))
    elif out["task"] == "world" and out["metrics"]:
        out["best_metric"] = min(out["metrics"], key=lambda r: r.get("val_D_delta_mse", 1e9))
    return out


def run_live_age_seconds(run: dict) -> float | None:
    if not run.get("mtime"):
        return None
    import time
    return max(0.0, time.time() - run["mtime"])
