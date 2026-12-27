#!/usr/bin/env python3
"""Build the public GitHub Pages preview artifact.

The preview preserves the repository layout so all relative links between
experiments/m1_toy, reports, README and logs keep working. Only git-tracked
files are copied; local ignored datasets/checkpoints never enter the artifact.

Run from the repo root:
    python scripts/build_preview_site.py --out _site_preview
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]

LANDING = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>JEPA-Grasp · 实时项目预览</title>
<style>
:root {{ color-scheme: dark; --bg:#06111d; --panel:#0c2134; --line:#23425b; --text:#e6f3ff; --muted:#9bb8d0; --accent:#5eead4; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; min-height:100vh; background:radial-gradient(900px 480px at 10% -10%,#12354e 0,transparent 65%),var(--bg); color:var(--text); font-family:"Microsoft YaHei","Segoe UI",sans-serif; line-height:1.7; }}
.wrap {{ max-width:1120px; margin:0 auto; padding:44px 22px 56px; }}
.tag {{ color:var(--accent); font:700 12px Consolas,monospace; letter-spacing:.15em; }}
h1 {{ font-size:clamp(32px,5vw,56px); line-height:1.18; margin:10px 0 14px; }}
h1 span {{ color:var(--accent); }}
.lede {{ color:var(--muted); max-width:840px; font-size:16px; }}
.btns {{ display:flex; flex-wrap:wrap; gap:10px; margin:24px 0 30px; }}
.btn {{ display:inline-block; text-decoration:none; padding:11px 17px; border-radius:10px; border:1px solid var(--line); color:var(--text); background:#0e2438; font-weight:700; }}
.btn.primary {{ color:#042f2e; background:linear-gradient(135deg,#5eead4,#2dd4bf); border-color:transparent; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; }}
.card {{ display:block; text-decoration:none; color:inherit; background:linear-gradient(180deg,rgba(17,42,64,.96),rgba(10,27,45,.96)); border:1px solid var(--line); border-radius:16px; padding:18px; }}
.card:hover {{ border-color:#5eead4; }}
.card b {{ display:block; font-size:17px; margin-bottom:5px; color:#e9fbff; }}
.card small {{ color:var(--muted); font-size:13px; }}
.box {{ margin-top:24px; border:1px solid var(--line); border-radius:16px; padding:18px 20px; background:var(--panel); }}
.mono {{ font:12px Consolas,monospace; color:#bcd8ea; overflow-wrap:anywhere; }}
.live {{ display:inline-flex; align-items:center; gap:7px; color:var(--accent); font-weight:700; }}
.dot {{ width:8px; height:8px; border-radius:50%; background:var(--accent); box-shadow:0 0 0 5px rgba(94,234,212,.12); }}
footer {{ margin-top:28px; color:var(--muted); font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="tag">JEPA-GRASP · PUBLIC LIVE PREVIEW</div>
  <h1>每一步走完，<span>网站上马上能看到。</span></h1>
  <p class="lede">这是 JEPA-Grasp 机械臂世界模型的公网实时预览入口。每次推送代码/报告到 main，GitHub Actions 会重新生成仪表盘数据并发布这个静态站点。网页是真实项目产物，不是录屏；真实MuJoCo画面与训练/探针的区分请看“实况台账”。</p>
  <div class="btns">
    <a class="btn primary" href="experiments/m1_toy/index.html">进入项目进度总览 M0→M2.2f →</a>
    <a class="btn" href="experiments/m1_toy/evidence.html">实况台账：哪一步是真仿真 →</a>
    <a class="btn" href="experiments/m1_toy/model_lab.html">M1.2 模型实验室 →</a>
    <a class="btn" href="https://github.com/Philip-9Y/JEPA-world-model" rel="noopener">GitHub 源码 ↗</a>
  </div>
  <div class="grid">
    <a class="card" href="experiments/m1_toy/index.html#m22f"><b>最新：M2.2f 解耦折中</b><small>像素探针R²仍.885，但动作JEPA .003331仍差于persistence→未达标</small></a>
    <a class="card" href="experiments/m1_toy/index.html#m22d"><b>M2.2d 物理探针</b><small>状态latent R².959；像素latent只.348，关键高度/夹爪读不出</small></a>
    <a class="card" href="experiments/m1_toy/index.html#m22c"><b>M2.2c 像素JEPA基线</b><small>仅64×64 RGB，潜NMSE胜基线但物理可读性弱</small></a>
    <a class="card" href="experiments/m1_toy/index.html#m21"><b>M2.1 真实MuJoCo抓取</b><small>脚本基线10/10；有真实GIF（不是学习控制）</small></a>
  </div>
  <div class="box">
    <div class="live"><span class="dot"></span> 自动发布状态</div>
    <p>本页面由 <strong>GitHub Actions</strong> 在每次 <span class="mono">main</span> 推送后自动重新构建并部署。</p>
    <p class="mono">commit: {commit} · built_at: {built_at}</p>
    <p class="mono">部署记录：https://github.com/Philip-9Y/JEPA-world-model/actions</p>
  </div>
  <div class="box">
    <b>现在还没做到（别误读）</b>
    <p>项目仍停在研究阶段：没有学习控制抓取成功率，没有M2.3规划闭环，没有真机/ROS2。最新M2.2f按预写双标准仍未达标。真实新物理仿真主要是M2.0/M2.1和M2.2a采集；M2.2b–f只是用已保存真实数据做训练/评估/探针。</p>
  </div>
  <footer>JEPA-Grasp · public preview · source &amp; history at github.com/Philip-9Y/JEPA-world-model</footer>
</div>
</body>
</html>
"""


def tracked_files() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=str(ROOT))
    return [p.decode("utf-8") for p in raw.split(b"\0") if p]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build GitHub Pages preview artifact (tracked files only)")
    parser.add_argument("--out", default="_site_preview", help="Output directory inside the repo (ignored by git)")
    parser.add_argument("--commit", default=None, help="Commit SHA shown on the landing page")
    args = parser.parse_args()
    out = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out).resolve()
    if out == ROOT or ROOT not in out.parents:
        raise SystemExit("Refusing to write preview artifact outside the repository (or at repo root).")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files = tracked_files()
    for rel in files:
        src = ROOT / rel
        if not src.is_file():
            raise SystemExit(f"Tracked file missing from working tree: {rel}")
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    commit = args.commit or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    commit_short = commit[:7]
    built_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    (out / "index.html").write_text(LANDING.format(commit=commit_short, built_at=built_at), encoding="utf-8", newline="\n")
    info = {
        "project": "JEPA-Grasp",
        "commit": commit,
        "commit_short": commit_short,
        "built_at_utc": built_at,
        "source": "GitHub Actions rebuilds this preview on every push to main",
        "files_copied": len(files),
        "preview_root": "experiments/m1_toy/index.html",
        "evidence_ledger": "experiments/m1_toy/evidence.html",
    }
    (out / "deploy-info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"built preview {out} | files={len(files)} | commit={commit_short} | built_at={built_at}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
