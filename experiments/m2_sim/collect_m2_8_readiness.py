"""M2.8a: absolute-task-success lift-readiness labels from the same real states.

Fix for M2.7 label pitfall: label=1 iff executing lift from this state reaches
ABSOLUTE task success within <=3 lift decisions, where cube height must gain
>=5cm over that scene's INITIAL cube height (not over the mid-air current z).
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
    ap = argparse.ArgumentParser(description="M2.8 absolute-success lift-readiness labels")
    ap.add_argument("--branches", type=Path, default=ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz")
    ap.add_argument("--episodes", type=Path, default=ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/m2_sim/data/m2_8_absolute_readiness_labels.npz")
    ap.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_8_absolute_readiness_dataset.json")
    args = ap.parse_args()
    started = time.perf_counter()
    raw = np.load(args.branches, allow_pickle=False); ep = np.load(args.episodes, allow_pickle=False)
    states = raw["next_states"].astype(np.float64); source_seed = raw["source_seed"].astype(np.int64); is_train = raw["is_train"].astype(bool)
    # Real initial cube z of each source scene, read from the first recorded state.
    base_z = {int(s): float(ep["obs"][i, 0, 2]) for i, s in enumerate(ep["seeds"])}
    n = len(states)
    success = np.zeros(n, dtype=np.bool_); final_gain = np.zeros(n, dtype=np.float32); contacts = np.zeros(n, dtype=np.int16); used_steps = np.zeros(n, dtype=np.int8)
    cache = {}; last_print = time.perf_counter()
    for i in range(n):
        seed = int(source_seed[i]); bz = base_z[seed]
        if seed not in cache:
            xml, meta = build_grasp_xml(seed); model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube"); ctr = candidate_controls(*meta["ik_q_rad"])
            cache[seed] = (model, data, cid, ctr, np.array(meta["target_xy_m"]))
        model, data, cid, ctr, target_xy = cache[seed]
        s = states[i]; mujoco.mj_resetData(model, data); data.qpos[:] = s[:12]; data.qvel[:] = s[12:]; data.ctrl[:] = ctr[3]; mujoco.mj_forward(model, data)
        best = -1.0; ok = False; cc = 0
        for step in range(3):
            for _ in range(25): mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            gain = float(data.xpos[cid][2]) - bz; xy = float(np.linalg.norm(np.array(data.xpos[cid][:2]) - target_xy)); cc = int(_finger_cube_contacts(model, data))
            best = max(best, gain)
            if gain >= 0.05 and xy <= 0.05 and cc >= 1:
                ok = True; used_steps[i] = step + 1; break
        success[i] = ok; final_gain[i] = best; contacts[i] = cc; used_steps[i] = used_steps[i] if ok else 3
        if (i + 1) % 2500 == 0: print(f"rows {i+1}/{n} positive so far={int(success[:i+1].sum())} wall={time.perf_counter()-started:.1f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, success=success, max_abs_gain_m=final_gain, final_contacts=contacts, lift_decisions=used_steps, source_seed=source_seed, is_train=is_train, source_index=np.arange(n, dtype=np.int32))
    rb = args.out.read_bytes()
    def stat(mask):
        y = success[mask]; return {"n": int(mask.sum()), "positives": int(y.sum()), "positive_rate": float(y.mean()), "mean_max_abs_gain_cm": float(final_gain[mask].mean() * 100), "max_abs_gain_cm": float(final_gain[mask].max() * 100)}
    summary = {"stage": "M2.8a", "protocol": "reports/M2_8_绝对成功就绪价值方案.md", "dataset": str(args.out.relative_to(ROOT)).replace("\\", "/"), "dataset_bytes": len(rb), "dataset_sha256": hashlib.sha256(rb).hexdigest(),
               "inputs": "same 23,040 M2.5 counterfactual next states; train/val inherited", "label": "1 iff real MuJoCo lift from this state reaches ABSOLUTE success within <=3 lift decisions: final cube_z - scene initial home cube_z >=5cm, xy<=5cm, >=1 finger contact; else 0",
               "base_z_source": "first recorded real obs of each source episode in m2_2_trajectories.npz", "n_total": n, "train": stat(is_train), "val": stat(~is_train), "positive_by_used_lift_decisions": {str(k): int((success & (used_steps == k)).sum()) for k in [1, 2, 3]},
               "wall_seconds": time.perf_counter() - started, "fix_note": "M2.7 used current-state relative gain; new M2.8 labels can remain positive when cube is already held in mid-air above absolute goal."}
    args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.out, "| train", summary["train"], "| val", summary["val"], "| wall", round(summary["wall_seconds"], 1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
