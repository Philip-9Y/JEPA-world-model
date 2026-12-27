"""M2.5a: real MuJoCo counterfactual branches from every saved M2.2a decision state.

For each of 64 episodes × 90 transitions, reset MuJoCo to the recorded qpos/qvel
and really apply each of the four candidate skills for 25 physics steps.
Records true next state and physical outcomes. Raw file is local/ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from .grasp_baseline import _finger_cube_contacts, build_grasp_xml
from .plan_m2_3 import ACTION_NAMES, candidate_controls
from .reach_baseline import REPORTS_DIR, ROOT

DECISION_STEPS = 25


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect M2.5 real counterfactual skill branches")
    parser.add_argument("--data", type=Path, default=ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz")
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_5_counterfactual_dataset.json")
    args = parser.parse_args()
    started = time.perf_counter()
    raw = np.load(args.data, allow_pickle=False)
    obs_raw = raw["obs"].astype(np.float64); seeds = raw["seeds"]
    n_eps, n_obs, state_dim = obs_raw.shape
    n_trans = n_obs - 1
    meta = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = set(meta["train_seeds"])
    rows_s, rows_a, rows_next, rows_gain, rows_contact, rows_seed, rows_t, rows_ai, rows_train = [], [], [], [], [], [], [], [], []
    for e, seed in enumerate(seeds):
        seed = int(seed)
        xml, scene_meta = build_grasp_xml(seed)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        q1, q2 = scene_meta["ik_q_rad"]
        controls = candidate_controls(q1, q2)
        cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        is_train = seed in train_seeds
        for t in range(n_trans):
            state = obs_raw[e, t].astype(np.float64)
            for ai in range(4):
                mujoco.mj_resetData(model, data)
                data.qpos[:] = state[:12]; data.qvel[:] = state[12:]
                data.ctrl[:] = controls[ai]
                mujoco.mj_forward(model, data)
                z0 = float(data.xpos[cube_id][2])
                for _ in range(DECISION_STEPS):
                    mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)
                next_state = np.concatenate([data.qpos, data.qvel]).astype(np.float32)
                rows_s.append(state.astype(np.float32)); rows_a.append(controls[ai].astype(np.float32)); rows_next.append(next_state)
                rows_gain.append(float(data.xpos[cube_id][2]) - z0); rows_contact.append(_finger_cube_contacts(model, data))
                rows_seed.append(seed); rows_t.append(t); rows_ai.append(ai); rows_train.append(is_train)
        if (e + 1) % 8 == 0:
            print(f"episodes {e+1}/{n_eps} seed={seed} wall={time.perf_counter()-started:.1f}s", flush=True)
    out = {"states": np.stack(rows_s), "actions": np.stack(rows_a), "next_states": np.stack(rows_next),
           "cube_z_gain_m": np.asarray(rows_gain, dtype=np.float32), "contacts": np.asarray(rows_contact, dtype=np.int16),
           "source_seed": np.asarray(rows_seed, dtype=np.int64), "decision_t": np.asarray(rows_t, dtype=np.int16),
           "action_index": np.asarray(rows_ai, dtype=np.int8), "is_train": np.asarray(rows_train, dtype=bool)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    rd = args.out.read_bytes()
    summary = {"stage": "M2.5a", "protocol": "reports/M2_5_反击事实状态世界模型方案.md",
               "dataset": str(args.out.relative_to(ROOT)).replace("\\", "/"), "dataset_bytes": len(rd), "dataset_sha256": hashlib.sha256(rd).hexdigest(),
               "num_episodes": n_eps, "decisions_per_episode": n_trans, "actions": ACTION_NAMES, "branches_per_state": 4,
               "total_transitions": len(rows_s), "train_transitions": int(np.array(rows_train).sum()), "val_transitions": int((~np.array(rows_train)).sum()),
               "action_counts_train": {ACTION_NAMES[i]: int(((out["is_train"]) & (out["action_index"] == i)).sum()) for i in range(4)},
               "cube_gain_stats_by_action": {ACTION_NAMES[i]: {"mean_m": float(out["cube_z_gain_m"][out["action_index"] == i].mean()), "max_m": float(out["cube_z_gain_m"][out["action_index"] == i].max())} for i in range(4)},
               "observation_definition": "qpos(12)+qvel(11); true next state after 25 mj_step from recorded state and candidate controls",
               "seed_splits": "train seeds1000-1047 / val seeds2000-2015 inherited from M2.2a",
               "wall_seconds": time.perf_counter() - started,
               "note": "Real MuJoCo counterfactual branch executions; raw file local ignored. This is dynamics data, not policy supervision."}
    args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | transitions={len(rows_s)} | train={summary['train_transitions']} val={summary['val_transitions']} | bytes={len(rd)} | wall={summary['wall_seconds']:.1f}s", flush=True)
    print("cube gain mean by action:", summary["cube_gain_stats_by_action"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
