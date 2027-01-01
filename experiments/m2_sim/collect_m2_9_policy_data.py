"""M2.9a: collect (real state -> M2.8 teacher action) trajectories for SkillGateNet.

Teacher = M2.8 learned lift-readiness + hand-written motion gates. Target scene
seeds 0..7 are train, 8..11 are held out for validation/closed-loop testing.
Only successful teacher episodes contribute supervised labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from .grasp_baseline import FINGER_OPEN, LIFT_HIGH, _finger_cube_contacts, _set_arm_pose, build_grasp_xml
from .plan_m2_3 import ACTION_NAMES, DECISION_STEPS, candidate_controls
from .plan_m2_7_learned_readiness import decide, load_readiness, readiness
from .reach_baseline import REPORTS_DIR, ROOT

READINESS_DIR = ROOT / "experiments/m2_sim/runs/m2_8_abs_readiness"
NAME_TO_ID = {n: i for i, n in enumerate(ACTION_NAMES)}


def collect_one(teacher_seed: int, target_seed: int, rm, mean, std, device, max_decisions: int = 90) -> dict:
    xml, meta = build_grasp_xml(target_seed); m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    q1, q2 = meta["ik_q_rad"]; _set_arm_pose(m, d, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(m, d)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube"); z0 = float(d.xpos[cid][2]); ctr = candidate_controls(q1, q2)
    states = []; actions = []; success = False; steps = 0
    for t in range(max_decisions):
        s = np.concatenate([d.qpos, d.qvel]).astype(np.float32); p = readiness(rm, mean, std, s, device)
        act, gate = decide(d.qpos, q1, q2, p); states.append(s); actions.append(NAME_TO_ID[act]); d.ctrl[:] = ctr[NAME_TO_ID[act]]
        for _ in range(DECISION_STEPS): mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d); steps += 1
        gain = float(d.xpos[cid][2]) - z0; xy = float(np.linalg.norm(np.array(d.xpos[cid][:2]) - np.array(meta["target_xy_m"]))); cc = int(_finger_cube_contacts(m, d))
        success = bool(gain >= 0.05 and xy <= 0.05 and cc >= 1)
        if success: break
    return {"states": np.asarray(states, dtype=np.float32), "actions": np.asarray(actions, dtype=np.int64), "success": success, "target_seed": target_seed, "teacher_seed": teacher_seed, "decisions": len(actions), "final_gain_cm": float(d.xpos[cid][2]) - z0, "contacts": int(_finger_cube_contacts(m, d))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/m2_sim/data/m2_9_policy_bc_dataset.npz")
    ap.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_9_policy_dataset.json")
    ap.add_argument("--teacher-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--train-targets", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--val-targets", type=int, nargs="+", default=[8, 9, 10, 11])
    ap.add_argument("--readiness-dir", type=Path, default=READINESS_DIR)
    args = ap.parse_args()
    torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); started = time.perf_counter()
    rowsS = []; rowsA = []; rows_target = []; rows_teacher = []; rows_train = []
    teacher_results = []
    for teacher_seed in args.teacher_seeds:
        rm, mean, std = load_readiness(teacher_seed, device, args.readiness_dir)
        for target in list(args.train_targets) + list(args.val_targets):
            r = collect_one(teacher_seed, target, rm, mean, std, device); is_train = target in args.train_targets
            teacher_results.append({"teacher_seed": teacher_seed, "target_seed": target, "split": "train" if is_train else "val", "success": r["success"], "decisions": r["decisions"], "final_gain_cm": r["final_gain_cm"] * 100 if False else r["final_gain_cm"], "contacts": r["contacts"]})
            print(f"teacher_seed={teacher_seed} target={target} split={'train' if is_train else 'val'}: success={r['success']} decisions={r['decisions']} gain={r['final_gain_cm']*100:.2f}cm contacts={r['contacts']}", flush=True)
            if r["success"]:
                rowsS.append(r["states"]); rowsA.append(r["actions"]); rows_target.extend([target] * len(r["actions"])); rows_teacher.extend([teacher_seed] * len(r["actions"])); rows_train.extend([is_train] * len(r["actions"]))
    S = np.concatenate(rowsS, 0); A = np.concatenate(rowsA, 0); T = np.asarray(rows_target); TCH = np.asarray(rows_teacher); TR = np.asarray(rows_train, dtype=bool)
    args.out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(args.out, states=S, actions=A, target_seed=T, teacher_seed=TCH, is_train=TR)
    rb = args.out.read_bytes()
    def counts(mask):
        return {"n": int(mask.sum()), "class_counts": {n: int(((A == i) & mask).sum()) for i, n in enumerate(ACTION_NAMES)}}
    summary = {"stage": "M2.9a", "protocol": "reports/M2_9_学习四动作技能策略方案.md", "dataset": str(args.out.relative_to(ROOT)).replace("\\", "/"), "dataset_bytes": len(rb), "dataset_sha256": hashlib.sha256(rb).hexdigest(),
               "scope": "behavior cloning: real state23 -> entire action chosen by M2.8 teacher; teacher = learned absolute-success LiftReadinessNet + hand-written motion gates", "actions": ACTION_NAMES,
               "train_targets": args.train_targets, "val_targets": args.val_targets, "teacher_seeds": args.teacher_seeds,
               "teacher_runs": len(teacher_results), "teacher_successes": int(sum(x["success"] for x in teacher_results)), "teacher_val_successes": int(sum(x["success"] for x in teacher_results if x["split"] == "val")), "teacher_val_runs": len(args.teacher_seeds) * len(args.val_targets),
               "train": counts(TR), "val": counts(~TR), "teacher_results": teacher_results, "wall_seconds": time.perf_counter() - started}
    args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("dataset", summary["train"], summary["val"], "teacher success", summary["teacher_successes"], "/", summary["teacher_runs"], "wall", round(summary["wall_seconds"], 2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
