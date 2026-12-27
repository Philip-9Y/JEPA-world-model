"""M2.5: formal simple one-step greedy JEPA planner from home (no warm-start, no clock).

Uses the counterfactual-trained state JEPA and a train-only ridge qpos decoder.
Score is predicted absolute cube_z from the predicted next latent only.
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
from .probe_m2_2d import QPOS_INDICES, fit_ridge
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, StateEncoder


def load_model(seed: int, device):
    ckpt = torch.load(ROOT / "experiments/m2_sim/runs" / f"m2_5_counterfactual_state_jepa_seed{seed}.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    enc = StateEncoder(23, latent_dim=cfg["latent_dim"], hidden=cfg["hidden"]).to(device); enc.load_state_dict(ckpt["encoder"]); enc.eval()
    target = StateEncoder(23, latent_dim=cfg["latent_dim"], hidden=cfg["hidden"]).to(device); target.load_state_dict(ckpt["target_encoder"]); target.eval()
    pred = ActionStatePredictor(latent_dim=cfg["latent_dim"], action_dim=5, hidden=cfg["hidden"]).to(device); pred.load_state_dict(ckpt["predictor"]); pred.eval()
    return {"encoder": enc, "target": target, "predictor": pred, "state_mean": ckpt["state_mean"].to(device), "state_std": ckpt["state_std"].to(device), "action_mean": ckpt["action_mean"].to(device), "action_std": ckpt["action_std"].to(device)}


def fit_decoder(mod: dict, raw, device) -> callable:
    tr = raw["is_train"].astype(bool)
    sn = raw["next_states"][tr].astype(np.float32); y = raw["next_states"][tr, :12].astype(np.float64)[:, QPOS_INDICES]
    with torch.no_grad():
        zt = mod["target"]((torch.from_numpy(sn).to(device) - mod["state_mean"]) / mod["state_std"]).cpu().numpy()
    return fit_ridge(zt, y)


def run_episode(model_seed: int, target_seed: int, mod: dict, ridge, device, max_decisions: int = 90) -> dict:
    xml, meta = build_grasp_xml(target_seed)
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    q1, q2 = meta["ik_q_rad"]
    _set_arm_pose(m, d, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(m, d)
    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    initial_z = float(d.xpos[cube_id][2])
    controls = candidate_controls(q1, q2)
    an = ((torch.from_numpy(controls.astype(np.float32)).to(device) - mod["action_mean"]) / mod["action_std"]).float()
    started = time.perf_counter(); decisions = []; success = False; reason = "max_decisions"
    for t in range(max_decisions):
        s = np.concatenate([d.qpos, d.qvel]).astype(np.float32)
        with torch.no_grad():
            sn = (torch.from_numpy(s).to(device) - mod["state_mean"]) / mod["state_std"]
            z = mod["encoder"](sn.unsqueeze(0)); zp = mod["predictor"](z.repeat(4, 1), an); yhat = ridge(zp.cpu().numpy())
        predicted_z_cm = yhat[:, 2].tolist()
        chosen = int(np.argmax(yhat[:, 2]))
        before = float(d.xpos[cube_id][2]) - initial_z
        d.ctrl[:] = controls[chosen]
        for _ in range(DECISION_STEPS): mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        gain = float(d.xpos[cube_id][2]) - initial_z
        xy = float(np.linalg.norm(np.array(d.xpos[cube_id][:2]) - np.array(meta["target_xy_m"])))
        contacts = int(_finger_cube_contacts(m, d))
        decisions.append({"decision": t + 1, "pred_cube_z_cm": predicted_z_cm, "choice": ACTION_NAMES[chosen], "actual_before_gain_cm": before * 100, "actual_after_gain_cm": gain * 100, "actual_after_contacts": contacts})
        success = bool(gain >= 0.05 and xy <= 0.05 and contacts >= 1)
        if success:
            reason = "actual_success"; break
    final_gain = float(d.xpos[cube_id][2]) - initial_z
    xy = float(np.linalg.norm(np.array(d.xpos[cube_id][:2]) - np.array(meta["target_xy_m"])))
    counts = {n: sum(1 for x in decisions if x["choice"] == n) for n in ACTION_NAMES}
    return {"model_seed": model_seed, "target_seed": target_seed, "success": success, "stop_reason": reason, "decisions": len(decisions), "total_physics_steps": len(decisions) * DECISION_STEPS, "warm_start_steps": 0, "final": {"cube_z_gain_m": final_gain, "final_xy_error_m": xy, "finger_cube_contacts": int(_finger_cube_contacts(m, d))}, "choice_counts": counts, "choice_sequence": [x["choice"] for x in decisions], "trace": decisions, "wall_seconds": time.perf_counter() - started}


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.5 formal simple greedy JEPA planner from home")
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--target-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_5_jepa_greedy_from_home_results.json")
    args = parser.parse_args()
    torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz", allow_pickle=False)
    print(f"M2.5 simple greedy JEPA planner from home | no warm-start, no clock, no BC policy | score=predicted cube z; torch device {device}", flush=True)
    rows = []; started = time.perf_counter()
    for ms in args.model_seeds:
        mod = load_model(ms, device); ridge = fit_decoder(mod, raw, device)
        for ts in args.target_seeds:
            r = run_episode(ms, ts, mod, ridge, device); rows.append(r)
            print(f"model_seed={ms} target_seed={ts}: success={r['success']} decisions={r['decisions']} final_gain={r['final']['cube_z_gain_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} counts={r['choice_counts']} reason={r['stop_reason']}", flush=True)
    payload = {"stage": "M2.5-pilot", "protocol": "reports/M2_5_简单JEPA规划测试协议.md", "scope": "one-step greedy JEPA latent planner from home on counterfactual-trained state world model; no clock/BC/warm-start",
               "model_seeds": args.model_seeds, "target_seeds": args.target_seeds, "warm_start_steps": 0, "max_decisions": 90, "score": "predicted absolute cube_z from next latent decoded by train-only ridge", "success_criterion": "final gain>=5cm, xy error<=5cm, >=1 finger-cube contact",
               "num_runs": len(rows), "successes": int(sum(r["success"] for r in rows)), "success_rate": float(np.mean([r["success"] for r in rows])),
               "mean_decisions": float(np.mean([r["decisions"] for r in rows])), "mean_final_gain_cm": float(np.mean([r["final"]["cube_z_gain_m"] for r in rows]) * 100), "wall_seconds_total": time.perf_counter() - started, "results": rows,
               "note": "A deliberately simple one-step greedy baseline. Failure does not mean counterfactual world model is useless; it means model accuracy alone is not a planner. Actual success measured by MuJoCo position/contact."}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean_decisions={payload['mean_decisions']:.1f} | mean_gain={payload['mean_final_gain_cm']:.2f}cm | wall={payload['wall_seconds_total']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
