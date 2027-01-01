"""M2.10b: SkillGate proposal + real M2.5 JEPA next-latent value scoring in loop.

score(a) = log softmax(skill_gate(s))[a] + lam * JepaGoalValueNet(Predictor(z_online(s), action_a))
Each of four real candidate controls is scored by the action-conditioned JEPA; then
the chosen action is executed for 25 real MuJoCo steps and state is re-observed.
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
from .plan_m2_9_learned_policy import load_policy
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_10_jepa_value import JepaGoalValueNet
from .train_m2_2 import ActionStatePredictor, StateEncoder


def load_jepa_and_value(seed: int, device, runs_dir: Path, value_dir: Path):
    jp = torch.load(runs_dir / f"m2_5_counterfactual_state_jepa_seed{seed}.pt", map_location="cpu", weights_only=False); cfg = jp["config"]
    enc = StateEncoder(23, latent_dim=cfg["latent_dim"], hidden=cfg["hidden"]).to(device); enc.load_state_dict(jp["encoder"]); enc.eval()
    pred = ActionStatePredictor(latent_dim=cfg["latent_dim"], action_dim=5, hidden=cfg["hidden"]).to(device); pred.load_state_dict(jp["predictor"]); pred.eval()
    vck = torch.load(value_dir / f"m2_10_jepa_value_seed{seed}.pt", map_location="cpu", weights_only=False); vcfg = vck["config"]
    value = JepaGoalValueNet(vcfg["latent_dim"], vcfg["hidden"]).to(device); value.load_state_dict(vck["state_dict"]); value.eval()
    return {"enc": enc, "pred": pred, "value": value, "smean": jp["state_mean"].to(device), "sstd": jp["state_std"].to(device), "amean": jp["action_mean"].to(device), "astd": jp["action_std"].to(device)}


@torch.no_grad()
def run_episode(policy_seed: int, target_seed: int, gate, gate_mean, gate_std, jm: dict, device, lam: float = 1.0, max_decisions: int = 90) -> dict:
    xml, meta = build_grasp_xml(target_seed); m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    _set_arm_pose(m, d, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(m, d)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube"); z0 = float(d.xpos[cid][2]); ctr = candidate_controls(*meta["ik_q_rad"])
    an = ((torch.from_numpy(ctr.astype(np.float32)).to(device) - jm["amean"]) / jm["astd"]).float()
    trace = []; success = False; reason = "max_decisions"; t0 = time.perf_counter(); changed_count = 0
    for t in range(max_decisions):
        s = np.concatenate([d.qpos, d.qvel]).astype(np.float32); st = torch.from_numpy(s).to(device)
        gate_logits = gate(((st - gate_mean) / gate_std).unsqueeze(0))
        gate_logp = torch.log_softmax(gate_logits, dim=1)[0]
        base_action = int(torch.argmax(gate_logits, dim=1)[0].cpu())
        z = jm["enc"]((st - jm["smean"]) / jm["sstd"])           # online encoder
        zp = jm["pred"](z.unsqueeze(0).repeat(4, 1), an)           # predicted next latent for each real candidate code
        value_prob = torch.sigmoid(jm["value"](zp))                # [4] readiness-value for predicted next latents
        total_score = gate_logp + lam * value_prob
        chosen = int(torch.argmax(total_score).cpu())
        if chosen != base_action: changed_count += 1
        # JEPA score is only used to choose among real candidate actions; never used as fake physical result.
        d.ctrl[:] = ctr[chosen]
        for _ in range(DECISION_STEPS): mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        gain = float(d.xpos[cid][2]) - z0; xy = float(np.linalg.norm(np.array(d.xpos[cid][:2]) - np.array(meta["target_xy_m"]))); cc = int(_finger_cube_contacts(m, d))
        trace.append({"decision": t + 1, "gate_choice": ACTION_NAMES[base_action], "chosen": ACTION_NAMES[chosen], "changed_by_jepa_value": bool(chosen != base_action), "gate_log_prob": [float(v) for v in gate_logp.cpu()], "jepa_predicted_next_ready_prob": [float(v) for v in value_prob.cpu()], "combined_score": [float(v) for v in total_score.cpu()], "actual_gain_cm": gain * 100, "actual_xy_error_cm": xy * 100, "actual_contacts": cc})
        success = bool(gain >= 0.05 and xy <= 0.05 and cc >= 1)
        if success: reason = "actual_success"; break
    final = {"cube_z_gain_m": float(d.xpos[cid][2]) - z0, "final_xy_error_m": float(np.linalg.norm(np.array(d.xpos[cid][:2]) - np.array(meta["target_xy_m"]))), "finger_cube_contacts": int(_finger_cube_contacts(m, d))}
    counts = {n: sum(1 for x in trace if x["chosen"] == n) for n in ACTION_NAMES}
    return {"policy_seed": policy_seed, "target_seed": target_seed, "success": success, "stop_reason": reason, "warm_start_steps": 0, "decisions": len(trace), "jepa_changed_decisions": changed_count, "final": final, "choice_counts": counts, "choice_sequence": [x["chosen"] for x in trace], "gate_sequence": [x["gate_choice"] for x in trace], "trace": trace, "wall_seconds": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description="M2.10 JEPA-predicted-next-latent value-assisted planning")
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--target-seeds", type=int, nargs="+", default=[8, 9, 10, 11])
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--jepa-dir", type=Path, default=ROOT / "experiments/m2_sim/runs")
    ap.add_argument("--policy-dir", type=Path, default=ROOT / "experiments/m2_sim/runs/m2_9_skill_policy")
    ap.add_argument("--value-dir", type=Path, default=ROOT / "experiments/m2_sim/runs")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_10_jepa_assisted_heldout_results.json")
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"M2.10 JEPA-assisted planner from home | score=log gate_policy + {args.lam}*JepaGoalValue( Predictor(z_online, action) ) | NO hand-written phase/readiness gates | no clock/warm-start", flush=True)
    rows = []; total_changes = 0; total_decisions = 0; t0 = time.perf_counter()
    for s in args.model_seeds:
        gate, gmean, gstd = load_policy(s, device, args.policy_dir); jm = load_jepa_and_value(s, device, args.jepa_dir, args.value_dir)
        for ts in args.target_seeds:
            r = run_episode(s, ts, gate, gmean, gstd, jm, device, args.lam); rows.append(r); total_changes += r["jepa_changed_decisions"]; total_decisions += r["decisions"]
            print(f"JEPAseed/value/policy={s} target={ts}: success={r['success']} decisions={r['decisions']} gain={r['final']['cube_z_gain_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} JEPA_changed={r['jepa_changed_decisions']}/{r['decisions']} counts={r['choice_counts']} reason={r['stop_reason']}", flush=True)
    payload = {"stage": "M2.10b", "protocol": "reports/M2_10_JEPA辅助候选规划方案.md", "scope": "SkillGate prior + actual action-conditioned M2.5 JEPA predictor -> frozen JEPA goal value for all 4 candidate actions; JEPA truly called in loop; single-step value scoring, not multi-step CEM/MPC/RL", "jepa_model": "frozen M2.5 counterfactual state JEPA seed matched; encoder/predictor not modified", "value_head": "JepaGoalValueNet 16->64->64->1 on frozen JEPA target latents, trained in M2.10a", "lam": args.lam, "model_seeds": args.model_seeds, "target_seeds": args.target_seeds, "num_runs": len(rows), "successes": int(sum(r["success"] for r in rows)), "mean_decisions": float(np.mean([r["decisions"] for r in rows])), "mean_final_gain_cm": float(np.mean([r["final"]["cube_z_gain_m"] for r in rows]) * 100), "jepa_changed_decisions_total": int(total_changes), "total_decisions": int(total_decisions), "jepa_changed_decision_rate": float(total_changes / max(1, total_decisions)), "wall_seconds_total": time.perf_counter() - t0, "results": rows, "baseline_note": "base M2.9 SkillGateNet same target seeds official result: 12/12 heldout, 9/9 seen; M2.8 LiftReadinessNet hand-gated 9/9 on targets0-2"}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean decisions={payload['mean_decisions']:.2f} | mean gain={payload['mean_final_gain_cm']:.2f}cm | JEPA changed {total_changes}/{total_decisions} decisions ({payload['jepa_changed_decision_rate']*100:.1f}%) | wall={payload['wall_seconds_total']:.3f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
