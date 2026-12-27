"""M2.6: safety-gated state-JEPA from-home planner (hand-written preconditions, JEPA scores action)."""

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
from .plan_m2_5_jepa_from_home import fit_decoder, load_model
from .reach_baseline import REPORTS_DIR, ROOT


def allowed_candidates(qpos: np.ndarray, q1: float, q2: float) -> list[int]:
    """Hand-written physical preconditions. Action indices: 0 hover,1 descend,2 close,3 lift."""
    finger = float(min(qpos[10], qpos[11]))
    if finger > 0.012:
        return [3]
    if float(qpos[9]) < 0.04:
        return [2, 3]
    if abs(float(qpos[7]) - q1) < 0.12 and abs(float(qpos[8]) - q2) < 0.12:
        return [1]
    return [0, 1]


def run_episode(model_seed: int, target_seed: int, mod: dict, ridge, device, max_decisions: int = 90) -> dict:
    xml, meta = build_grasp_xml(target_seed)
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    q1, q2 = meta["ik_q_rad"]
    _set_arm_pose(m, d, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(m, d)
    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    z0 = float(d.xpos[cube_id][2]); controls = candidate_controls(q1, q2)
    an = ((torch.from_numpy(controls.astype(np.float32)).to(device) - mod["action_mean"]) / mod["action_std"]).float()
    started = time.perf_counter(); trace = []; success = False; reason = "max_decisions"
    for t in range(max_decisions):
        state_np = np.concatenate([d.qpos, d.qvel]).astype(np.float32)
        allowed = allowed_candidates(d.qpos, q1, q2)
        with torch.no_grad():
            s_norm = (torch.from_numpy(state_np).to(device) - mod["state_mean"]) / mod["state_std"]
            z = mod["encoder"](s_norm.unsqueeze(0)); zp = mod["predictor"](z.repeat(4, 1), an); yh = ridge(zp.cpu().numpy())
        predicted_z_cm = (yh[:, 2] * 100).tolist()
        # Safety gate: choose only among hand-allowed physically sensible candidates; JEPA scores them.
        chosen = max(allowed, key=lambda i: (float(yh[i, 2]), -i))
        data_ctrl = controls[chosen].copy()
        d.ctrl[:] = data_ctrl
        for _ in range(DECISION_STEPS):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        gain = float(d.xpos[cube_id][2]) - z0
        xy = float(np.linalg.norm(np.array(d.xpos[cube_id][:2]) - np.array(meta["target_xy_m"])))
        contacts = int(_finger_cube_contacts(m, d))
        trace.append({"decision": t + 1, "allowed": [ACTION_NAMES[i] for i in allowed], "choice": ACTION_NAMES[chosen],
                      "pred_cube_z_cm": predicted_z_cm, "actual_gain_cm": gain * 100, "actual_xy_error_cm": xy * 100, "actual_contacts": contacts})
        success = bool(gain >= 0.05 and xy <= 0.05 and contacts >= 1)
        if success:
            reason = "actual_success"; break
    final = {"cube_z_gain_m": float(d.xpos[cube_id][2]) - z0, "final_xy_error_m": float(np.linalg.norm(np.array(d.xpos[cube_id][:2]) - np.array(meta["target_xy_m"]))), "finger_cube_contacts": int(_finger_cube_contacts(m, d))}
    counts = {n: sum(1 for x in trace if x["choice"] == n) for n in ACTION_NAMES}
    return {"model_seed": model_seed, "target_seed": target_seed, "success": success, "stop_reason": reason, "warm_start_steps": 0,
            "decisions": len(trace), "total_physics_steps": len(trace) * DECISION_STEPS, "final": final, "choice_counts": counts,
            "choice_sequence": [x["choice"] for x in trace], "trace": trace, "wall_seconds": time.perf_counter() - started}


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.6 safety-gated state-JEPA planner from home")
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--target-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_6_gated_jepa_results.json")
    args = parser.parse_args()
    torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz", allow_pickle=False)
    rows = []; started = time.perf_counter()
    print("M2.6 safety-gated state-JEPA planner from home | no clock, no BC/warm-start, hand-written gates | JEPA scores allowed candidates", flush=True)
    for ms in args.model_seeds:
        mod = load_model(ms, device); ridge = fit_decoder(mod, raw, device)
        for ts in args.target_seeds:
            r = run_episode(ms, ts, mod, ridge, device); rows.append(r)
            print(f"model_seed={ms} target_seed={ts}: success={r['success']} decisions={r['decisions']} final_gain={r['final']['cube_z_gain_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} counts={r['choice_counts']} reason={r['stop_reason']}", flush=True)
    payload = {"stage": "M2.6-gated", "protocol": "reports/M2_6_安全门控JEPA规划协议.md", "scope": "state-JEPA action scoring inside HAND-WRITTEN safety preconditions; from home; no clock/no BC/no warm-start; not pure end-to-end autonomous planning",
               "model_seeds": args.model_seeds, "target_seeds": args.target_seeds, "warm_start_steps": 0, "max_decisions": 90, "success_criterion": "final lift>=5cm, xy<=5cm, >=1 contact",
               "num_runs": len(rows), "successes": int(sum(r["success"] for r in rows)), "success_rate": float(np.mean([r["success"] for r in rows])), "mean_decisions": float(np.mean([r["decisions"] for r in rows])), "mean_final_gain_cm": float(np.mean([r["final"]["cube_z_gain_m"] for r in rows]) * 100), "wall_seconds_total": time.perf_counter() - started,
               "results": rows, "note": "Honest boundary: preconditions are hand-written state feedback (finger/lift/alignment gates). JEPA world model scores among allowed candidates. This is not the pure JEPA greedy baseline (M2.5 0/9) and not a learned value/planner; no clock/BC}"}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean_decisions={payload['mean_decisions']:.1f} | mean_gain={payload['mean_final_gain_cm']:.2f}cm | wall={payload['wall_seconds_total']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
