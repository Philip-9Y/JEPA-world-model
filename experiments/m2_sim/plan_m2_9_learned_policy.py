"""M2.9c: real from-home MuJoCo closed loop with learned 4-action SkillGateNet.

At each 25-step decision the net sees only real state 23 and outputs argmax of
4 actions. No hand-coded alignment/lift/readiness gates, no teacher clock or
warm-start. It is a distilled policy (BC), not JEPA planning/RL.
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
from .train_m2_9_skill_policy import SkillGateNet


def load_policy(seed: int, device, ckdir: Path):
    ck = torch.load(ckdir / f"m2_9_skill_gate_seed{seed}.pt", map_location="cpu", weights_only=False)
    model = SkillGateNet(ck["config"]["in_dim"], ck["config"]["hidden"], ck["config"]["n_actions"]).to(device); model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck["state_mean"].to(device), ck["state_std"].to(device)


@torch.no_grad()
def run_episode(policy_seed: int, target_seed: int, model, mean, std, device, max_decisions: int = 90) -> dict:
    xml, meta = build_grasp_xml(target_seed); m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    _set_arm_pose(m, d, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(m, d)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube"); z0 = float(d.xpos[cid][2]); ctr = candidate_controls(*meta["ik_q_rad"]); trace = []; success = False; reason = "max_decisions"; t0 = time.perf_counter()
    for t in range(max_decisions):
        s = np.concatenate([d.qpos, d.qvel]).astype(np.float32); x = (torch.from_numpy(s).to(device) - mean) / std
        probs = torch.softmax(model(x.unsqueeze(0)), dim=1)[0].cpu().numpy(); chosen = int(np.argmax(probs)); d.ctrl[:] = ctr[chosen]
        for _ in range(DECISION_STEPS): mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d); gain = float(d.xpos[cid][2]) - z0; xy = float(np.linalg.norm(np.array(d.xpos[cid][:2]) - np.array(meta["target_xy_m"]))); cc = int(_finger_cube_contacts(m, d))
        trace.append({"decision": t + 1, "choice": ACTION_NAMES[chosen], "prob": [float(v) for v in probs], "actual_gain_cm": gain * 100, "actual_xy_error_cm": xy * 100, "actual_contacts": cc})
        success = bool(gain >= 0.05 and xy <= 0.05 and cc >= 1)
        if success: reason = "actual_success"; break
    final = {"cube_z_gain_m": float(d.xpos[cid][2]) - z0, "final_xy_error_m": float(np.linalg.norm(np.array(d.xpos[cid][:2]) - np.array(meta["target_xy_m"]))), "finger_cube_contacts": int(_finger_cube_contacts(m, d))}
    counts = {n: sum(1 for x in trace if x["choice"] == n) for n in ACTION_NAMES}
    return {"policy_seed": policy_seed, "target_seed": target_seed, "success": success, "stop_reason": reason, "warm_start_steps": 0, "decisions": len(trace), "total_physics_steps": len(trace) * DECISION_STEPS, "final": final, "choice_counts": counts, "choice_sequence": [x["choice"] for x in trace], "trace": trace, "wall_seconds": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--target-seeds", type=int, nargs="+", default=[8, 9, 10, 11])
    ap.add_argument("--policy-dir", type=Path, default=ROOT / "experiments/m2_sim/runs/m2_9_skill_policy")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_9_learned_policy_heldout_results.json")
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("M2.9 learned SkillGateNet MLP from home | state23 -> argmax4 actions | NO hand-written phase gates/readiness at deployment | no clock/warm-start", flush=True)
    rows = []; t0 = time.perf_counter()
    for s in args.model_seeds:
        model, mean, std = load_policy(s, device, args.policy_dir)
        for ts in args.target_seeds:
            r = run_episode(s, ts, model, mean, std, device); rows.append(r)
            print(f"policy_seed={s} target_seed={ts}: success={r['success']} decisions={r['decisions']} gain={r['final']['cube_z_gain_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} counts={r['choice_counts']} reason={r['stop_reason']}", flush=True)
    payload = {"stage": "M2.9c", "protocol": "reports/M2_9_学习四动作技能策略方案.md", "scope": "from-home learned SkillGateNet 4-action policy distilled from M2.8 teacher; state23 only, no hand-coded phase/readiness gates at deployment; BC not JEPA/RL; no clock/warm-start", "model_seeds": args.model_seeds, "target_seeds": args.target_seeds, "num_runs": len(rows), "successes": int(sum(r["success"] for r in rows)), "mean_decisions": float(np.mean([r["decisions"] for r in rows])), "mean_final_gain_cm": float(np.mean([r["final"]["cube_z_gain_m"] for r in rows]) * 100), "wall_seconds_total": time.perf_counter() - t0, "results": rows}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean decisions={payload['mean_decisions']:.1f} | mean gain={payload['mean_final_gain_cm']:.2f}cm | wall={payload['wall_seconds_total']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
