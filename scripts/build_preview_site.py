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
<title>RuthlessGrasp · JEPA 世界模型机械臂抓取</title>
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
  <div class="tag">RUTHLESSGRASP · JEPA WORLD-MODEL GRASPING · PUBLIC PREVIEW</div>
  <h1>先预测动作后果，<span>再抓取。</span></h1>
  <p class="lede"><b>RuthlessGrasp（仓库名 JEPA-Grasp）</b> 是用 JEPA 潜空间预测动作后果、再用 beam/value/DAgger 策略在环决策的机械臂抓取项目。最新平面臂九物体 <b>A–E×3seed 135/135</b>：studio默认 <b>M2.54 去BC</b>（均59.62步，规划不加载BC）、最快 <b>M2.49 BC top2</b>（均57.64步）、正式单方块最佳 <b>M2.12</b> 21/21、486步；<b>M3.0a 简化直立4自由度臂模型已建</b>（脚本IK 45/45，未训练）。软件默认与训练演示/正式结果分开标注；完整状态见 README 与报告。</p>
  <div class="btns">
    <a class="btn primary" href="https://github.com/Philip-9Y/JEPA-world-model#readme">最新项目总览（README）→</a>
    <a class="btn" href="https://github.com/Philip-9Y/JEPA-world-model/blob/main/reports/项目收尾与交接_2027-01-02.md">收尾与交接 →</a>
    <a class="btn" href="https://github.com/Philip-9Y/JEPA-world-model/blob/main/reports/M3_0_简化直立机械臂建模报告.md">M3.0a 直立臂报告 →</a>
    <a class="btn" href="https://github.com/Philip-9Y/JEPA-world-model" rel="noopener">GitHub 源码 ↗</a>
  </div>
  <div class="grid">
    <a class="card" href="https://github.com/Philip-9Y/JEPA-world-model/blob/main/reports/M2_54_M2_55_M2.49专家DAgger蒸馏报告.md"><b>最新：M2.54 去BC最佳</b><small>A–E×3seed 135/135、均59.62步；M2.49专家DAgger，规划不加载BC；studio默认</small></a>
    <a class="card" href="https://github.com/Philip-9Y/JEPA-world-model/blob/main/reports/M2_46_反事实多布局JEPA报告.md"><b>M2.46 JEPA世界模型</b><small>D/E未见布局一步动作NMSE .0018–.0028（persistence .017–.019）；H8 .0040–.0070</small></a>
    <a class="card" href="https://github.com/Philip-9Y/JEPA-world-model#readme"><b>软件：实时交互 + 模型训练</b><small>RuthlessGrasp 默认M2.54；RuthlessGrasp 训练真PyTorch；训练监督曲线M2.42是研究demo，不等于正式M2.46/M2.54</small></a>
    <a class="card" href="https://github.com/Philip-9Y/JEPA-world-model/blob/main/reports/M3_0_简化直立机械臂建模报告.md"><b>M3.0a 简化直立4自由度臂</b><small>MJCF已建；脚本IK抓取A–E 45/45、8接触；未训练，不能当已会抓的世界模型</small></a>
  </div>
  <div class="box">
    <div class="live"><span class="dot"></span> 自动发布状态</div>
    <p>本页面由 <strong>GitHub Actions</strong> 在每次 <span class="mono">main</span> 推送后自动重新构建并部署。</p>
    <p class="mono">commit: {commit} · built_at: {built_at}</p>
    <p class="mono">部署记录：https://github.com/Philip-9Y/JEPA-world-model/actions</p>
  </div>
  <div class="box">
    <b>现在还没做到（别误读）</b>
    <p>当前成果只限<b>同尺寸同色九物体、A–E五套手设布局、goal xy给定</b>；不是无监督/纯JEPA（M2.54训练用M2.49专家标签），没有六类随机视觉、九物体入篮、直立臂训练策略、真机适配/安全急停。M3.0a只是几何/IK/脚本抓取；旧M2.54权重不能直接迁直立臂。</p>
  </div>
  <footer>RuthlessGrasp · JEPA-Grasp · public preview · source &amp; history at github.com/Philip-9Y/JEPA-world-model</footer>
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
