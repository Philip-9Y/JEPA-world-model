"""M2.7c: from-home controller with LEARNED lift-readiness and recovery.

No teacher clock, no warm-start, no M2.4 BC actions. Simple hand-written motion
phase constraints (not aligned -> hover; aligned high -> descend) remain, but
the critical low/closed decision and recovery use the trained LiftReadinessNet.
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
from .train_m2_7_readiness import LiftReadinessNet


def load_readiness(seed: int, device, readiness_dir: Path | None = None):
    ckdir = readiness_dir if readiness_dir is not None else ROOT / "experiments/m2_sim/runs"
    ck = torch.load(ckdir / f"m2_7_lift_readiness_seed{seed}.pt", map_location="cpu", weights_only=False)
    m = LiftReadinessNet(ck["config"]["in_dim"], ck["config"]["hidden"]).to(device); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["state_mean"].to(device), ck["state_std"].to(device)


@torch.no_grad()
def readiness(model, mean, std, state_np: np.ndarray, device) -> float:
    x = (torch.from_numpy(state_np.astype(np.float32)).to(device) - mean) / std
    return float(torch.sigmoid(model(x.unsqueeze(0)))[0].cpu().item())


def decide(qpos: np.ndarray, q1: float, q2: float, p: float) -> tuple[str, str]:
    """Return action name and which gate produced it. p=learned lift-readiness."""
    closed = float(min(qpos[10], qpos[11])) > 0.012
    if closed:
        return ("lift", "closed_and_ready") if p >= 0.5 else ("hover", "closed_not_ready_recover")
    if float(qpos[9]) < 0.04:
        return ("lift", "low_open_and_ready") if p >= 0.5 else ("close", "low_open_not_ready_close")
    aligned = abs(float(qpos[7]) - q1) < 0.12 and abs(float(qpos[8]) - q2) < 0.12
    return ("descend", "aligned_high") if aligned else ("hover", "not_aligned_hover")


def run_episode(model_seed: int, target_seed: int, readiness_model, mean, std, device, max_decisions: int = 90) -> dict:
    xml, meta = build_grasp_xml(target_seed)
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    q1, q2 = meta["ik_q_rad"]
    _set_arm_pose(m, d, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(m, d)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube"); z0 = float(d.xpos[cid][2])
    controls = candidate_controls(q1, q2); name_to_index = {n: i for i, n in enumerate(ACTION_NAMES)}
    started = time.perf_counter(); trace = []; success = False; reason = "max_decisions"
    for t in range(max_decisions):
        state_np = np.concatenate([d.qpos, d.qvel]).astype(np.float32)
        p = readiness(readiness_model, mean, std, state_np, device)
        action, gate = decide(d.qpos, q1, q2, p); chosen = name_to_index[action]
        d.ctrl[:] = controls[chosen]
        for _ in range(DECISION_STEPS): mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        gain = float(d.xpos[cid][2]) - z0
        xy = float(np.linalg.norm(np.array(d.xpos[cid][:2]) - np.array(meta["target_xy_m"])))
        cc = int(_finger_cube_contacts(m, d))
        trace.append({"decision": t + 1, "p_ready": p, "gate": gate, "choice": action, "actual_gain_cm": gain * 100, "actual_xy_error_cm": xy * 100, "actual_contacts": cc})
        success = bool(gain >= 0.05 and xy <= 0.05 and cc >= 1)
        if success:
            reason = "actual_success"; break
    final = {"cube_z_gain_m": float(d.xpos[cid][2]) - z0, "final_xy_error_m": float(np.linalg.norm(np.array(d.xpos[cid][:2]) - np.array(meta["target_xy_m"]))), "finger_cube_contacts": int(_finger_cube_contacts(m, d))}
    counts = {n: sum(1 for x in trace if x["choice"] == n) for n in ACTION_NAMES}
    return {"readiness_seed": model_seed, "target_seed": target_seed, "success": success, "stop_reason": reason, "warm_start_steps": 0, "decisions": len(trace), "total_physics_steps": len(trace) * DECISION_STEPS, "final": final, "choice_counts": counts, "choice_sequence": [x["choice"] for x in trace], "trace": trace, "wall_seconds": time.perf_counter() - started}


def main() -> int:
    ap = argparse.ArgumentParser(description="M2.7 learned lift-readiness controller from home")
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--target-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_7_learned_readiness_closed_loop_results.json")
    ap.add_argument("--readiness-dir", type=Path, default=None, help="directory containing m2_7_lift_readiness_seed*.pt checkpoints (default: official runs)")
    args = ap.parse_args()
    torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("M2.7 learned readiness controller from home | no clock/no warm-start/no BC policy | p>=0.5 decides lift, low p recovers", flush=True)
    rows = []; started = time.perf_counter()
    for s in args.model_seeds:
        rm, mean, std = load_readiness(s, device, args.readiness_dir)
        for ts in args.target_seeds:
            r = run_episode(s, ts, rm, mean, std, device); rows.append(r)
            print(f"readiness_seed={s} target_seed={ts}: success={r['success']} decisions={r['decisions']} gain={r['final']['cube_z_gain_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} counts={r['choice_counts']} reason={r['stop_reason']}", flush=True)
    payload = {"stage": "M2.7c", "protocol": "reports/M2_7_学习可抬起价值就绪模型方案.md", "scope": "LEARNED lift-readiness MLP + simple hand motion gates + recovery; from home; no clock/no warm-start/no BC actions; NOT end-to-end JEPA planning",
               "model_seeds": args.model_seeds, "target_seeds": args.target_seeds, "warm_start_steps": 0, "max_decisions": 90, "readiness_threshold": 0.5,
               "policy": "closed: p>=.5 lift else hover(recover); low open: p>=.5 lift else close; aligned high open: descend; otherwise hover",
               "num_runs": len(rows), "successes": int(sum(r["success"] for r in rows)), "mean_decisions": float(np.mean([r["decisions"] for r in rows])), "mean_final_gain_cm": float(np.mean([r["final"]["cube_z_gain_m"] for r in rows]) * 100), "wall_seconds_total": time.perf_counter() - started, "results": rows,
               "boundary": "Readiness is learned from real lift outcomes, but motion-phase gates remain hand-written. Not JEPA autonomous planning; no pixels/real robot."}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean decisions={payload['mean_decisions']:.1f} | mean gain={payload['mean_final_gain_cm']:.2f}cm | wall={payload['wall_seconds_total']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
