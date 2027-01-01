"""M2.7a: real lift outcome labels from 23,040 counterfactual next states.

For each saved next state, reset MuJoCo to that state and really apply the lift
candidate for up to 3 decisions (75 physics steps). Label=1 if real success
(gain>=5cm, xy<=5cm, >=1 contact) is reached within those lift decisions.
Only local ignored npz labels are written; state inputs stay in M2.5 data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from .grasp_baseline import _finger_cube_contacts, build_grasp_xml
from .plan_m2_3 import candidate_controls
from .reach_baseline import REPORTS_DIR, ROOT


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect M2.7 real lift-readiness labels")
    ap.add_argument("--branches", type=Path, default=ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/m2_sim/data/m2_7_lift_readiness_labels.npz")
    ap.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_7_lift_readiness_dataset.json")
    args = ap.parse_args()
    started = time.perf_counter()
    raw = np.load(args.branches, allow_pickle=False)
    states = raw["next_states"].astype(np.float64); source_seed = raw["source_seed"].astype(np.int64); is_train = raw["is_train"].astype(bool)
    n = len(states)
    success = np.zeros(n, dtype=np.bool_); max_gain = np.zeros(n, dtype=np.float32); contacts = np.zeros(n, dtype=np.int16); used_steps = np.zeros(n, dtype=np.int8)
    cache = {}; last_print = time.perf_counter()
    for i in range(n):
        seed = int(source_seed[i])
        if seed not in cache:
            xml, meta = build_grasp_xml(seed)
            model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
            ctr = candidate_controls(*meta["ik_q_rad"])
            cache[seed] = (model, data, cid, ctr, np.array(meta["target_xy_m"]))
        model, data, cid, ctr, target_xy = cache[seed]
        s = states[i]; mujoco.mj_resetData(model, data)
        data.qpos[:] = s[:12]; data.qvel[:] = s[12:]; data.ctrl[:] = ctr[3]; mujoco.mj_forward(model, data)
        z_state = float(data.xpos[cid][2]); best = 0.0; ok = False; cc = 0
        for step in range(3):
            for _ in range(25):
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            gain = float(data.xpos[cid][2]) - z_state
            xy = float(np.linalg.norm(np.array(data.xpos[cid][:2]) - target_xy)); cc = int(_finger_cube_contacts(model, data))
            best = max(best, gain)
            if gain >= 0.05 and xy <= 0.05 and cc >= 1:
                ok = True; used_steps[i] = step + 1; break
        success[i] = ok; max_gain[i] = best; contacts[i] = cc; used_steps[i] = used_steps[i] if ok else 3
        if (i + 1) % 2000 == 0:
            print(f"rows {i+1}/{n} | positive so far={int(success[:i+1].sum())} | wall={time.perf_counter()-started:.1f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, success=success, max_gain_m=max_gain, final_contacts=contacts, lift_decisions=used_steps, source_seed=source_seed, is_train=is_train, source_index=np.arange(n, dtype=np.int32))
    rb = args.out.read_bytes()
    def stat(mask):
        y = success[mask]; return {"n": int(mask.sum()), "positives": int(y.sum()), "positive_rate": float(y.mean()), "mean_max_lift_cm": float(max_gain[mask].mean() * 100), "max_lift_cm": float(max_gain[mask].max() * 100)}
    summary = {"stage": "M2.7a", "protocol": "reports/M2_7_学习可抬起价值就绪模型方案.md", "dataset": str(args.out.relative_to(ROOT)).replace("\\", "/"), "dataset_bytes": len(rb), "dataset_sha256": hashlib.sha256(rb).hexdigest(),
               "inputs": "M2.5 counterfactual next_states (23,040 x 23 qpos+qvel), train/val inherited by source seeds",
               "label": "1 iff real MuJoCo executing lift candidate from this state reaches gain>=5cm, xy<=5cm, >=1 finger-cube contact within at most 3 lift decisions (75 physics steps); else 0",
               "n_total": n, "train": stat(is_train), "val": stat(~is_train), "positive_by_used_lift_decisions": {str(k): int((success & (used_steps == k)).sum()) for k in [1, 2, 3]},
               "wall_seconds": time.perf_counter() - started, "note": "Real simulator outcome labels, no human labels; short-horizon lift-readiness, not general value."}
    args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.out, "| total", n, "| train", summary["train"], "| val", summary["val"], "| wall", round(summary["wall_seconds"], 1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
