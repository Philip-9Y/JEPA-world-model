"""M2.12b: true short-horizon multi-step beam search in JEPA latent space.

At each real 25-step decision: expand H=3 future real discrete actions with the
M2.11 fine-tuned action-conditioned predictor. First action prior comes from
SkillGateNet on the real state; future-action priors come from a new
LatentActionPriorNet on predicted latents; value comes from M2.10 goal value head.
Select the best sequence's first action, execute it for real, re-observe, replan.
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path
import mujoco
import numpy as np
import torch

from .grasp_baseline import FINGER_OPEN, LIFT_HIGH, _finger_cube_contacts, _set_arm_pose, build_grasp_xml
from .plan_m2_3 import ACTION_NAMES, DECISION_STEPS, candidate_controls
from .plan_m2_9_learned_policy import load_policy
from .plan_m2_10_jepa_assisted import load_jepa_and_value
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_12_latent_action import LatentActionPriorNet


def load_prior(seed: int, device, runs_dir: Path):
    ck = torch.load(runs_dir / f"m2_12_latent_action_seed{seed}.pt", map_location="cpu", weights_only=False); cfg = ck["config"]
    m = LatentActionPriorNet(cfg["latent_dim"], cfg["hidden"], cfg["n_actions"]).to(device); m.load_state_dict(ck["state_dict"]); m.eval(); return m


@torch.no_grad()
def run_episode(policy_seed: int, target_seed: int, gate, gate_mean, gate_std, prior, jm, an, device, horizon: int = 3, beam: int = 8, lam_v: float = 1.0, max_decisions: int = 90, jm_one=None) -> dict:
    xml, meta = build_grasp_xml(target_seed); m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    _set_arm_pose(m, d, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(m, d)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube"); z0 = float(d.xpos[cid][2]); ctr = candidate_controls(*meta["ik_q_rad"])
    an = ((torch.from_numpy(ctr.astype(np.float32)).to(device) - jm["amean"]) / jm["astd"]).float()
    trace = []; success = False; reason = "max_decisions"; t0 = time.perf_counter(); changed = 0; nodes = 0
    for t in range(max_decisions):
        s = np.concatenate([d.qpos, d.qvel]).astype(np.float32); st = torch.from_numpy(s).to(device)
        gate_logits = gate(((st - gate_mean) / gate_std).unsqueeze(0)); gate_logp = torch.log_softmax(gate_logits, dim=1)[0]
        base_action = int(torch.argmax(gate_logits, dim=1)[0].cpu())
        z = jm["enc"]((st - jm["smean"]) / jm["sstd"])
        beams = [(z, [], 0.0)]
        for depth in range(horizon):
            children = []
            for zz, seq, sc in beams:
                pr_logp = torch.log_softmax(prior(zz.unsqueeze(0)), dim=1)[0]
                pred_net = jm_one["pred"] if (depth == 0 and jm_one is not None) else jm["pred"]
                zn = pred_net(zz.unsqueeze(0).repeat(4, 1), an)
                vv = torch.sigmoid(jm["value"](zn))
                for a in range(4):
                    # first action prior anchors on the REAL state SkillGate; later actions on predicted-latent prior
                    prior_lp = gate_logp[a] if depth == 0 else pr_logp[a]
                    children.append((zn[a], seq + [a], sc + prior_lp + lam_v * vv[a]))
                nodes += 4
            children.sort(key=lambda x: float(x[2]), reverse=True)
            beams = children[:beam]
        best_z, best_seq, best_score = beams[0]; chosen = int(best_seq[0])
        if chosen != base_action: changed += 1
        d.ctrl[:] = ctr[chosen]
        for _ in range(DECISION_STEPS): mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        gain = float(d.xpos[cid][2]) - z0; xy = float(np.linalg.norm(np.array(d.xpos[cid][:2]) - np.array(meta["target_xy_m"]))); cc = int(_finger_cube_contacts(m, d))
        trace.append({"decision": t+1, "gate_choice": ACTION_NAMES[base_action], "chosen": ACTION_NAMES[chosen], "changed_from_gate": bool(chosen != base_action), "best_sequence": [ACTION_NAMES[a] for a in best_seq], "best_sequence_score": float(best_score), "best_terminal_v": float(torch.sigmoid(jm["value"](best_z.unsqueeze(0)))[0]), "actual_gain_cm": gain*100, "actual_xy_error_cm": xy*100, "actual_contacts": cc})
        success = bool(gain >= 0.05 and xy <= 0.05 and cc >= 1)
        if success: reason = "actual_success"; break
    final = {"cube_z_gain_m": float(d.xpos[cid][2])-z0, "final_xy_error_m": float(np.linalg.norm(np.array(d.xpos[cid][:2])-np.array(meta["target_xy_m"]))), "finger_cube_contacts": int(_finger_cube_contacts(m, d))}
    counts = {n: sum(1 for x in trace if x["chosen"] == n) for n in ACTION_NAMES}
    return {"policy_seed": policy_seed, "target_seed": target_seed, "success": success, "stop_reason": reason, "decisions": len(trace), "changed_from_gate": changed, "changed_from_gate_rate": changed/max(1,len(trace)), "expand_nodes": nodes, "horizon": horizon, "beam": beam, "lam_v": lam_v, "final": final, "choice_counts": counts, "trace": trace, "wall_seconds": time.perf_counter()-t0}


def main() -> int:
    ap = argparse.ArgumentParser(description="M2.12 multi-step JEPA latent beam MPC")
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[0,1,2]); ap.add_argument("--target-seeds", type=int, nargs="+", default=[8,9,10,11]); ap.add_argument("--horizon", type=int, default=3); ap.add_argument("--beam", type=int, default=8); ap.add_argument("--lam-v", type=float, default=1.0)
    ap.add_argument("--jepa-dir", type=Path, default=ROOT / "experiments/m2_sim/runs/m2_11_multistep_jepa"); ap.add_argument("--one-step-dir", type=Path, default=None, help="optional M2.5 checkpoint dir for depth0 one-step head (M2.15 dual-mode)"); ap.add_argument("--value-dir", type=Path, default=ROOT / "experiments/m2_sim/runs"); ap.add_argument("--prior-dir", type=Path, default=ROOT / "experiments/m2_sim/runs"); ap.add_argument("--policy-dir", type=Path, default=ROOT / "experiments/m2_sim/runs/m2_9_skill_policy"); ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_12_beam_mpc_heldout_results.json")
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"M2.12 multi-step JEPA beam MPC | horizon={args.horizon} beam={args.beam} lam_v={args.lam_v} | first action prior SkillGate(real state), future prior LatentActionPrior(pred latent), value=goal V, dynamics=M2.11 fine-tuned predictor | no hand-written phase gates/clock/warm start", flush=True)
    rows=[]; total_changed=0; total_dec=0; total_nodes=0; t0=time.perf_counter()
    for s in args.model_seeds:
        gate, gm, gs = load_policy(s, device, args.policy_dir); prior = load_prior(s, device, args.prior_dir); jm = load_jepa_and_value(s, device, args.jepa_dir, args.value_dir); jm_one = load_jepa_and_value(s, device, args.one_step_dir, args.value_dir) if args.one_step_dir is not None else None
        # normalized action candidates are built per target inside run_episode from actual IK control values.
        for ts in args.target_seeds:
            r = run_episode(s, ts, gate, gm, gs, prior, jm, None, device, args.horizon, args.beam, args.lam_v, jm_one=jm_one); rows.append(r); total_changed += r["changed_from_gate"]; total_dec += r["decisions"]; total_nodes += r["expand_nodes"]
            print(f"seed={s} target={ts}: success={r['success']} decisions={r['decisions']} gain={r['final']['cube_z_gain_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} changed_from_gate={r['changed_from_gate']}/{r['decisions']} counts={r['choice_counts']} nodes={r['expand_nodes']} reason={r['stop_reason']}", flush=True)
    payload={"stage":"M2.15" if args.one_step_dir is not None else "M2.12b","protocol":"reports/M2_15_双模式JEPA预测器方案.md" if args.one_step_dir is not None else "reports/M2_12_多步束搜索潜空间MPC方案.md","scope":"dual-mode JEPA predictor: depth0 one-step head M2.5, future-depth multi-step head M2.11; true multi-step beam search with SkillGate first-step prior, LatentActionPrior future prior, M2.10 value; real MuJoCo re-observe/replan; NOT single shared-head two-in-one, CEM, RL or pure-JEPA without priors","horizon":args.horizon,"beam":args.beam,"lam_v":args.lam_v,"jepa_dir":str(args.jepa_dir.resolve().relative_to(ROOT.resolve())).replace("\\","/"),"one_step_dir":str(args.one_step_dir.resolve().relative_to(ROOT.resolve())).replace("\\","/") if args.one_step_dir is not None else None,"mode_routing":"depth0 predicts next latent with M2.5 one-step predictor; depth1..H-1 use M2.11 multi-step predictor; same frozen encoder/target; value/prior shared","prior":"M2.12a LatentActionPriorNet 16->64->64->4 (5508 params), frozen JEPA target latent trained on M2.9 teacher actions","value":"M2.10 JepaGoalValueNet 16->64->64->1 on frozen target latent","model_seeds":args.model_seeds,"target_seeds":args.target_seeds,"num_runs":len(rows),"successes":int(sum(r["success"] for r in rows)),"mean_decisions":float(np.mean([r["decisions"] for r in rows])),"mean_final_gain_cm":float(np.mean([r["final"]["cube_z_gain_m"] for r in rows])*100),"changed_from_gate_total":int(total_changed),"total_decisions":int(total_dec),"changed_from_gate_rate":float(total_changed/max(1,total_dec)),"expand_nodes_total":int(total_nodes),"wall_seconds_total":time.perf_counter()-t0,"results":rows,"baseline_note":"M2.12 all-M2.11 heldout12/12 total311/mean25.917 seen9/9 total175/mean19.444 total486; M2.11 total543; M2.9 total565"}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean decisions={payload['mean_decisions']:.3f} | mean gain={payload['mean_final_gain_cm']:.3f}cm | changed from gate={total_changed}/{total_dec} | nodes={total_nodes} | wall={payload['wall_seconds_total']:.2f}s", flush=True)
    return 0


if __name__ == "__main__": raise SystemExit(main())
