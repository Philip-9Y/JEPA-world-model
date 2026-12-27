"""M2.4: run the clocked behavior-cloning skill policy from the home pose in MuJoCo.

No scripted approach/descend warm-start: at every 25-step decision the policy
sees current 23-d state + clock t/90 and chooses one of the same four servo
targets as M2.3. This is a learned imitation policy baseline, not JEPA planning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from .grasp_baseline import FINGER_OPEN, LIFT_HIGH, _finger_cube_contacts, _set_arm_pose, build_grasp_xml
from .plan_m2_3 import ACTION_NAMES, DECISION_STEPS, candidate_controls
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_4_skill_policy import ClockedSkillPolicy


def load_policy(seed: int):
    ckpt = torch.load(ROOT / "experiments/m2_sim/runs" / f"m2_4_clock_skill_policy_seed{seed}.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = ClockedSkillPolicy(input_dim=cfg["input_dim"], hidden=cfg["hidden"], classes=cfg["classes"])
    model.load_state_dict(ckpt["model"]); model.eval()
    return model, ckpt["input_mean"], ckpt["input_std"]


def run_episode(policy_seed: int, target_seed: int, policy, mean, std, stop_on_success: bool = True) -> dict:
    xml, meta = build_grasp_xml(target_seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    q1, q2 = meta["ik_q_rad"]
    _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(model, data)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    initial_z = float(data.xpos[cube_id][2])
    controls = candidate_controls(q1, q2)
    started = time.perf_counter()
    decisions = []
    success = False
    stop_reason = "max_decisions"
    for t in range(90):
        state = np.concatenate([data.qpos, data.qvel]).astype(np.float32)
        x = torch.from_numpy(np.append(state, np.float32(t / 90.0)).astype(np.float32))
        with torch.no_grad():
            logits = policy(((x - mean) / std).unsqueeze(0)).squeeze(0)
            probs = torch.softmax(logits, dim=0)
            action = int(logits.argmax().item())
        before = float(data.xpos[cube_id][2]) - initial_z
        data.ctrl[:] = controls[action]
        for _ in range(DECISION_STEPS):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        xyz = np.array(data.xpos[cube_id], dtype=np.float64)
        gain = float(xyz[2] - initial_z)
        xy_error = float(np.linalg.norm(xyz[:2] - np.array(meta["target_xy_m"])))
        contacts = int(_finger_cube_contacts(model, data))
        decisions.append({"decision": t + 1, "clock": t / 90.0, "choice": ACTION_NAMES[action], "chosen_index": action,
                          "probs": [float(v) for v in probs.tolist()],
                          "actual_before_gain_cm": before * 100, "actual_after_gain_cm": gain * 100,
                          "actual_after_contacts": contacts, "xy_error_cm": xy_error * 100})
        success = bool(gain >= 0.05 and xy_error <= 0.05 and contacts >= 1)
        if success and stop_on_success:
            stop_reason = "actual_success"
            break
    run_seconds = time.perf_counter() - started
    xyz = np.array(data.xpos[cube_id], dtype=np.float64)
    gain = float(xyz[2] - initial_z); xy_error = float(np.linalg.norm(xyz[:2] - np.array(meta["target_xy_m"])))
    return {"policy_seed": policy_seed, "target_seed": target_seed, "warm_start_steps": 0, "success": success, "stop_reason": stop_reason,
            "decisions": len(decisions), "model_physics_steps": len(decisions) * DECISION_STEPS, "total_physics_steps": len(decisions) * DECISION_STEPS,
            "final": {"cube_z_gain_m": gain, "final_xy_error_m": xy_error, "finger_cube_contacts": int(_finger_cube_contacts(model, data)), "cube_xyz_m": xyz.tolist()},
            "choice_sequence": [d["choice"] for d in decisions], "trace": decisions, "wall_seconds": run_seconds,
            "note": "starts from the same home pose as M2.2/M2.1; no scripted warm-start"}


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.4 clocked skill-policy closed-loop from home")
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--target-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_4_policy_closed_loop_results.json")
    parser.add_argument("--no-early-stop", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = []
    started = time.perf_counter()
    print(f"M2.4 clocked BC skill policy closed-loop FROM HOME | no scripted warm-start | policy_seeds={args.policy_seeds} target_seeds={args.target_seeds}", flush=True)
    for ps in args.policy_seeds:
        policy, mean, std = load_policy(ps)
        for ts in args.target_seeds:
            r = run_episode(ps, ts, policy, mean, std, stop_on_success=not args.no_early_stop)
            rows.append(r)
            print(f"policy_seed={ps} target_seed={ts}: success={r['success']} decisions={r['decisions']} final_gain={r['final']['cube_z_gain_m']*100:.2f}cm xy_err={r['final']['final_xy_error_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} reason={r['stop_reason']} seq={' '.join(r['choice_sequence'][:12])}...", flush=True)
    payload = {"stage": "M2.4-pilot", "protocol": "reports/M2_4_技能策略实验方案.md", "scope": "clocked behavior-cloning policy (state+clock), 4 fixed skill candidates, from home; NOT JEPA world-model planner and NOT pixel policy",
               "policy_seeds": args.policy_seeds, "target_seeds": args.target_seeds, "warm_start_steps": 0, "max_decisions": 90, "decision_physics_steps": DECISION_STEPS,
               "success_criterion": "final cube lift >= 0.05m, final xy error <= 0.05m, >=1 finger-cube contact", "stop_on_success": not args.no_early_stop,
               "num_runs": len(rows), "successes": int(sum(r["success"] for r in rows)), "success_rate": float(np.mean([r["success"] for r in rows])) if rows else None,
               "mean_decisions": float(np.mean([r["decisions"] for r in rows])) if rows else None, "mean_final_gain_cm": float(np.mean([r["final"]["cube_z_gain_m"] for r in rows]) * 100) if rows else None,
               "mean_final_xy_error_cm": float(np.mean([r["final"]["final_xy_error_m"] for r in rows]) * 100) if rows else None,
               "wall_seconds_total": time.perf_counter() - started, "results": rows,
               "note": "True new MuJoCo executions from home. Policy uses a decision clock t/90; this is imitation of time-based scripted phases, not fully state-reactive or JEPA action scoring. Actual success is measured by MuJoCo, not policy accuracy/probabilities."}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean decisions={payload['mean_decisions']} | wall={payload['wall_seconds_total']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
