"""Headless N-run evaluator for the random-one-object MVP.

Modes:
  scripted : vision classifier + scripted grasp/place (the MVP fallback)
  random   : random choice among the four rule actions (negative baseline)

This is NOT a JEPA multi-object evaluation. JEPA's official narrow result is
still M2.12 (21/21, 486 steps, single cube, state input).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import mujoco
import numpy as np

from experiments.m2_sim.grasp_baseline import LIFT_GRASP, LIFT_HIGH, LIFT_RAISED, _finger_cube_contacts
from experiments.m2_sim.reach_baseline import ROOT
from .mvp_policy import MvpRulePolicy
from .perception import DEFAULT_VISUAL_CKPT, VisualClassifier
from .scenes import BIN_NAMES, BIN_POS, SPECS, build_mvp_scene, render_perception


def _final_in_bin(model, data, meta: dict, bin_name: str) -> dict:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    x, y, z = (float(v) for v in data.xpos[cid])
    bx, by = BIN_POS[bin_name]
    dist = float(np.hypot(x - bx, y - by)) * 1000.0
    on_table = (z - float(meta["half"])) < 0.045
    con = int(_finger_cube_contacts(model, data))
    success = bool(dist <= 75.0 and on_table and con == 0)
    return {"success": success, "bin_error_mm": dist, "contacts": con, "cube_z_mm": z * 1000.0,
            "failure_code": "OK" if success else "WRONG_BIN"}


def _scripted_controls(meta: dict) -> list[list[float]]:
    q1, q2 = meta["ik_q_rad"]; close = meta["close_target"]
    return [
        [q1, q2, LIFT_HIGH, 0.0, 0.0],
        [q1, q2, LIFT_GRASP, 0.0, 0.0],
        [q1, q2, LIFT_GRASP, close, close],
        [q1, q2, LIFT_RAISED, close, close],
    ]


def run_mvp_episode(spec_idx: int, scene_seed: int, bin_name: str = "A", mode: str = "scripted",
                    visual_ckpt: str | Path | None = None) -> dict:
    t0 = time.perf_counter()
    sc = build_mvp_scene(spec_idx, scene_seed); meta = sc.meta; cid = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    rec = {}
    if mode == "scripted":
        clf = VisualClassifier(visual_ckpt or DEFAULT_VISUAL_CKPT, device="cpu")
        rec = clf.predict(render_perception(sc.model, sc.data))
        if rec["class_name"] != meta["class_name"]:
            return {"mode": mode, "spec": spec_idx, "class_name": meta["class_name"], "seed": scene_seed,
                    "bin": bin_name, "success": False, "failure_code": "MISCLASSIFIED", "decisions": 0,
                    "recognise": rec, "wall_seconds": time.perf_counter() - t0,
                    "message": f"分类器识别 {rec['class_name']}，实际 {meta['class_name']}"}
        pol = MvpRulePolicy(meta, bin_name=bin_name); chk = None
        for t in range(pol.n_steps):
            a, stage = pol.step(sc.model, sc.data, t); sc.data.ctrl[:] = a
            for _ in range(25): mujoco.mj_step(sc.model, sc.data)
            chk = pol.check(sc.model, sc.data, t)
            if pol.failure is not None: break
        success = bool(chk and chk["success"])
        return {"mode": mode, "spec": spec_idx, "class_name": meta["class_name"], "seed": scene_seed,
                "bin": bin_name, "success": success,
                "failure_code": chk["failure_code"] if chk else "TIMEOUT",
                "decisions": t + 1, "recognise": rec,
                "final": chk or {}, "wall_seconds": time.perf_counter() - t0}
    elif mode == "random":
        actions = _scripted_controls(meta)
        rng = random.Random(scene_seed)
        for t in range(146):
            sc.data.ctrl[:] = actions[rng.randrange(4)]
            for _ in range(25): mujoco.mj_step(sc.model, sc.data)
        fin = _final_in_bin(sc.model, sc.data, meta, bin_name)
        return {"mode": mode, "spec": spec_idx, "class_name": meta["class_name"], "seed": scene_seed,
                "bin": bin_name, "success": bool(fin["success"]), "failure_code": fin["failure_code"],
                "decisions": 146, "final": fin, "wall_seconds": time.perf_counter() - t0}
    else:
        raise ValueError(mode)


def run_mvp_eval(n: int = 5, mode: str = "scripted", seed_start: int = 50001,
                 visual_ckpt: str | Path | None = None, out: str | Path | None = None,
                 write: bool = True) -> dict:
    """Run n fresh seeds; class cycles 0..5, bin cycles A/B/C."""
    rows = []
    for i in range(int(n)):
        spec = i % len(SPECS); seed = int(seed_start) + i; b = BIN_NAMES[i % len(BIN_NAMES)]
        r = run_mvp_episode(spec, seed, b, mode=mode, visual_ckpt=visual_ckpt)
        rows.append(r); print(f"[{i+1}/{n}] {mode} spec={r['class_name']} seed={seed} bin={b} -> success={r['success']} {r.get('failure_code')} dec={r.get('decisions')}", flush=True)
    n_ok = sum(1 for r in rows if r.get("success"))
    from collections import Counter
    failures = dict(Counter(str(r.get("failure_code", "?")) for r in rows))
    mean_wall = float(np.mean([r.get("wall_seconds", 0.0) for r in rows])) if rows else 0.0
    payload = {"stage": "studio_mvp_eval", "mode": mode, "n": len(rows), "n_success": n_ok,
               "success_rate": n_ok / max(1, len(rows)), "seed_start": int(seed_start),
               "failure_counts": failures, "mean_wall_seconds": mean_wall,
               "note": "random-one-object MVP; scripted=vision+rule, NOT JEPA multi-object",
               "rows": rows}
    if write:
        outp = Path(out) if out else (ROOT / "reports" / f"studio_mvp_eval_{mode}_{len(rows)}.json")
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        payload["out"] = str(outp)
        print("wrote", outp, flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="N-run random-one-object MVP evaluator")
    ap.add_argument("--mode", choices=["scripted", "random", "both"], default="both")
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--seed-start", type=int, default=50001)
    ap.add_argument("--out", type=Path, default=None); ap.add_argument("--visual-ckpt", type=Path, default=None)
    a = ap.parse_args()
    if a.mode == "both":
        for m in ("random", "scripted"):
            p = a.out.with_name(a.out.stem + f"_{m}" + a.out.suffix) if a.out else None
            run_mvp_eval(n=a.n, mode=m, seed_start=a.seed_start, visual_ckpt=a.visual_ckpt, out=p)
    else:
        run_mvp_eval(n=a.n, mode=a.mode, seed_start=a.seed_start, visual_ckpt=a.visual_ckpt, out=a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
