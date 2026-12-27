"""M2.3 state-latent greedy MPC pilot in the real MuJoCo pick-and-lift task.

Prewritten protocol: reports/M2_3_受控闭环协议.md

Warm-start: scripted approach+descend (1100 physics steps), gripper open around
the cube. Then, after every 25 physics steps, the frozen M2.2b state model
scores four candidate servo targets by predicted next-latent -> linear qpos
decoder -> predicted cube z, chooses argmax deterministically, the action is
actually applied in MuJoCo, and the simulator state is observed again.

This is a state-input pilot with a scripted prefix, NOT a camera policy or a
general planner. It does not update any model weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from .grasp_baseline import (
    FINGER_CLOSE,
    FINGER_OPEN,
    LIFT_GRASP,
    LIFT_HIGH,
    LIFT_RAISED,
    LIFT_SUCCESS_M,
    PHASES,
    _finger_cube_contacts,
    _set_arm_pose,
    build_grasp_xml,
)
from .probe_m2_2d import QPOS_INDICES, fit_ridge
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, StateEncoder


ACTION_NAMES = ("hover", "descend", "close", "lift")
WARM_STEPS = PHASES[0][1] + PHASES[1][1]  # approach 650 + descend 450
DECISION_STEPS = 25
MAX_DECISIONS = (sum(n for _, n in PHASES) - WARM_STEPS) // DECISION_STEPS  # 46


def candidate_controls(q1: float, q2: float) -> np.ndarray:
    """Four constant servo-target candidates; fixed task constants from M2.1."""
    return np.array(
        [
            [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN],       # hover (open above)
            [q1, q2, LIFT_GRASP, FINGER_OPEN, FINGER_OPEN],      # descend (open around cube)
            [q1, q2, LIFT_GRASP, FINGER_CLOSE, FINGER_CLOSE],    # close at low height
            [q1, q2, LIFT_RAISED, FINGER_CLOSE, FINGER_CLOSE],   # lift while closing
        ],
        dtype=np.float64,
    )


def load_state_model(seed: int, device: torch.device) -> dict:
    ckpt = torch.load(ROOT / "experiments/m2_sim/runs" / f"m2_2_state_jepa_seed{seed}.pt", map_location="cpu", weights_only=False)
    enc = StateEncoder(23, latent_dim=16, hidden=64).to(device); enc.load_state_dict(ckpt["encoder"]); enc.eval()
    target = StateEncoder(23, latent_dim=16, hidden=64).to(device); target.load_state_dict(ckpt["target_encoder"]); target.eval()
    pred = ActionStatePredictor(latent_dim=16, action_dim=5, hidden=64).to(device); pred.load_state_dict(ckpt["predictor"]); pred.eval()
    return {
        "encoder": enc, "target": target, "predictor": pred,
        "state_mean": ckpt["state_mean"].to(device), "state_std": ckpt["state_std"].to(device),
        "action_mean": ckpt["action_mean"].to(device), "action_std": ckpt["action_std"].to(device),
        "ckpt": ckpt,
    }


def fit_qpos_decoder(model: dict, obs: np.ndarray, train_mask: np.ndarray) -> callable:
    """Fit ridge on train target-encoder latents only (same as M2.2d protocol)."""
    device = next(model["encoder"].parameters()).device
    s_next = obs[:, 1:].reshape(-1, obs.shape[-1])[train_mask]
    y_next = obs[:, 1:, :12].reshape(-1, 12)[:, QPOS_INDICES][train_mask].astype(np.float64)
    with torch.no_grad():
        sn = (torch.from_numpy(s_next.astype(np.float32)).to(device) - model["state_mean"]) / model["state_std"]
        z_target = model["target"](sn).cpu().numpy()
    return fit_ridge(z_target, y_next)


def actual_metrics(model, data, cube_id: int, initial_z: float, meta: dict) -> dict:
    xyz = np.array(data.xpos[cube_id], dtype=np.float64)
    return {
        "cube_z_gain_m": float(xyz[2] - initial_z),
        "final_xy_error_m": float(np.linalg.norm(xyz[:2] - np.array(meta["target_xy_m"]))),
        "finger_cube_contacts": int(_finger_cube_contacts(model, data)),
        "cube_xyz_m": xyz.tolist(),
        "cube_z_cm": float(xyz[2] * 100),
        "finger_left_m": float(data.qpos[10]),
        "finger_right_m": float(data.qpos[11]),
        "lift_m": float(data.qpos[9]),
    }


def run_episode(model_seed: int, target_seed: int, model: dict, ridge, device: torch.device, stop_on_success: bool = True, switch_margin_cm: float = 0.0) -> dict:
    xml, meta = build_grasp_xml(target_seed)
    m = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(m)
    q1, q2 = meta["ik_q_rad"]
    _set_arm_pose(m, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(m, data)
    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    initial_z = float(data.xpos[cube_id][2])
    controls = candidate_controls(q1, q2)
    act_norm = ((torch.from_numpy(controls.astype(np.float32)).to(device) - model["action_mean"]) / model["action_std"]).float()
    enc, pred = model["encoder"], model["predictor"]
    # Scripted warm start: approach + descend, gripper open around the cube.
    warm_started = time.perf_counter()
    for name, count in (("approach", 650), ("descend", 450)):
        data.ctrl[:] = np.array([q1, q2, LIFT_HIGH if name == "approach" else LIFT_GRASP, FINGER_OPEN, FINGER_OPEN])
        for _ in range(count):
            mujoco.mj_step(m, data)
    mujoco.mj_forward(m, data)
    warm_metrics = actual_metrics(m, data, cube_id, initial_z, meta)
    warm_seconds = time.perf_counter() - warm_started
    started = time.perf_counter()
    decisions = []
    success = False
    stop_reason = "max_decisions"
    previous_choice = None
    for t in range(MAX_DECISIONS):
        state = np.concatenate([data.qpos, data.qvel]).astype(np.float32)
        with torch.no_grad():
            s_norm = (torch.from_numpy(state).to(device) - model["state_mean"]) / model["state_std"]
            z_t = enc(s_norm.unsqueeze(0))
            z_pred = pred(z_t.repeat(len(ACTION_NAMES), 1), act_norm)
            y_hat = ridge(z_pred.cpu().numpy())
        pred_cube_z_cm = (y_hat[:, 2] * 100).tolist()
        pred_cube_z_gain_cm = ((y_hat[:, 2] - initial_z) * 100).tolist()
        # Only predicted cube height is used for the action choice.
        # Optional post-hoc hysteresis: keep the previous action if a switch
        # would improve the predicted cube height by less than the margin.
        greedy = int(np.argmax(y_hat[:, 2]))
        chosen = greedy
        kept = False
        if previous_choice is not None and switch_margin_cm > 0:
            if (y_hat[previous_choice, 2] >= y_hat[greedy, 2] - switch_margin_cm / 100.0):
                chosen = previous_choice
                kept = chosen != greedy
        previous_choice = chosen
        before = actual_metrics(m, data, cube_id, initial_z, meta)
        data.ctrl[:] = controls[chosen]
        for _ in range(DECISION_STEPS):
            mujoco.mj_step(m, data)
        mujoco.mj_forward(m, data)
        after = actual_metrics(m, data, cube_id, initial_z, meta)
        decisions.append({
            "decision": t, "choice": ACTION_NAMES[chosen], "chosen_index": chosen,
            "greedy_choice": ACTION_NAMES[greedy], "hysteresis_kept": kept,
            "pred_cube_z_cm": [float(x) for x in pred_cube_z_cm],
            "pred_cube_z_gain_cm": [float(x) for x in pred_cube_z_gain_cm],
            "chosen_pred_z_cm": float(pred_cube_z_cm[chosen]),
            "actual_before_gain_cm": before["cube_z_gain_m"] * 100,
            "actual_after_gain_cm": after["cube_z_gain_m"] * 100,
            "actual_after_contacts": after["finger_cube_contacts"],
        })
        success = bool(after["cube_z_gain_m"] >= LIFT_SUCCESS_M and after["final_xy_error_m"] <= 0.05 and after["finger_cube_contacts"] >= 1)
        if success and stop_on_success:
            stop_reason = "actual_success"
            break
    run_seconds = time.perf_counter() - started
    final_metrics = actual_metrics(m, data, cube_id, initial_z, meta)
    chosen_counts = {name: sum(1 for d in decisions if d["choice"] == name) for name in ACTION_NAMES}
    return {
        "model_seed": model_seed, "target_seed": target_seed, "success": success, "stop_reason": stop_reason,
        "model_decisions": len(decisions), "model_physics_steps": len(decisions) * DECISION_STEPS,
        "total_physics_steps": WARM_STEPS + len(decisions) * DECISION_STEPS,
        "warm_start_physics_steps": WARM_STEPS, "warm_start": warm_metrics,
        "final": final_metrics, "chosen_counts": chosen_counts,
        "choice_sequence": [d["choice"] for d in decisions],
        "decisions": decisions,
        "planning_wall_seconds": run_seconds, "warm_start_wall_seconds": warm_seconds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.3 state-latent candidate-scoring closed-loop pilot")
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--target-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_3_state_mpc_results.json")
    parser.add_argument("--no-early-stop", action="store_true", help="diagnostic: keep running all 46 decisions even after success (secondary robustness check, not the prewritten main protocol)")
    parser.add_argument("--switch-margin-cm", type=float, default=0.0, help="post-hoc hysteresis: only switch action if predicted cube height improves by > margin cm; default 0 reproduces main")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz", allow_pickle=False)
    obs = raw["obs"].astype(np.float32)
    seeds = raw["seeds"]
    ds_meta = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = set(ds_meta["train_seeds"])
    train_mask = np.repeat(np.array([int(s) in train_seeds for s in seeds]), obs.shape[1] - 1)
    print(f"device={device} | warm-start={WARM_STEPS} steps | model decision/25 physics steps | max decisions={MAX_DECISIONS} | candidates={ACTION_NAMES}", flush=True)
    results = []
    started = time.perf_counter()
    for model_seed in args.model_seeds:
        model = load_state_model(model_seed, device)
        ridge = fit_qpos_decoder(model, obs, train_mask)
        for target_seed in args.target_seeds:
            run = run_episode(model_seed, target_seed, model, ridge, device, stop_on_success=not args.no_early_stop, switch_margin_cm=args.switch_margin_cm)
            results.append(run)
            print(f"model_seed={model_seed} target_seed={target_seed}: success={run['success']} decisions={run['model_decisions']} choice_counts={run['chosen_counts']} final_gain={run['final']['cube_z_gain_m']*100:.2f}cm xy_err={run['final']['final_xy_error_m']*100:.2f}cm contacts={run['final']['finger_cube_contacts']} reason={run['stop_reason']}", flush=True)
    payload = {
        "stage": "M2.3-pilot", "protocol": "reports/M2_3_受控闭环协议.md",
        "scope": "state-input receding-horizon greedy candidate-scoring pilot; scripted approach+descend warm-start; not RGB policy or general planner",
        "stop_on_success": not args.no_early_stop,
        "switch_margin_cm": args.switch_margin_cm,
        "model_seeds": args.model_seeds, "target_seeds": args.target_seeds,
        "candidate_names": list(ACTION_NAMES), "decision_physics_steps": DECISION_STEPS,
        "warm_start_physics_steps": WARM_STEPS, "max_decisions": MAX_DECISIONS,
        "score": "predicted cube_z (cm) decoded from next latent via train-only ridge; deterministic argmax",
        "success_criterion": "final cube lift >= 0.05m, final cube xy error to target <= 0.05m, >=1 finger-cube contact (same as M2.1)",
        "num_runs": len(results),
        "successes": int(sum(r["success"] for r in results)),
        "success_rate": float(np.mean([r["success"] for r in results])) if results else None,
        "mean_decisions": float(np.mean([r["model_decisions"] for r in results])) if results else None,
        "mean_final_gain_cm": float(np.mean([r["final"]["cube_z_gain_m"] for r in results]) * 100) if results else None,
        "mean_final_xy_error_cm": float(np.mean([r["final"]["final_xy_error_m"] for r in results]) * 100) if results else None,
        "wall_seconds_total": time.perf_counter() - started,
        "results": results,
        "note": "Pilot only; warm-start uses scripted approach/descend. Actual success is measured by MuJoCo physics/contact, not by model score. No model weights updated.",
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | wall={payload['wall_seconds_total']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
