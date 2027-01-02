"""M2.19: route beam MPC: depth0 uses M2.11 multi-step head, depth>=1 uses
M2.5 base + M2.18B hybrid residual adapter. Tests whether B's stable future
prediction recovers speed while first step keeps M2.12's planning quality."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

from .reach_baseline import ROOT
from .train_m2_16_residual_adapter import ResidualAdapter
from .plan_m2_9_learned_policy import load_policy
from .plan_m2_10_jepa_assisted import load_jepa_and_value
from .plan_m2_12_beam_mpc import run_episode, load_prior
from .plan_m2_18_residual_mpc import ResidualAdaptedPredictor


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--model-seeds",type=int,nargs="+",default=[0,1,2]); ap.add_argument("--target-seeds",type=int,nargs="+",default=[8,9,10,11]); ap.add_argument("--horizon",type=int,default=3); ap.add_argument("--beam",type=int,default=8); ap.add_argument("--lam-v",type=float,default=1.0)
    ap.add_argument("--adapter-dir",type=Path,default=ROOT/"experiments/m2_sim/runs"); ap.add_argument("--adapter-prefix",default="m2_18b_hybrid_adapter"); ap.add_argument("--value-dir",type=Path,default=ROOT/"experiments/m2_sim/runs"); ap.add_argument("--prior-dir",type=Path,default=ROOT/"experiments/m2_sim/runs"); ap.add_argument("--policy-dir",type=Path,default=ROOT/"experiments/m2_sim/runs/m2_9_skill_policy"); ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"M2.19 ROUTED beam MPC: depth0=M2.11 head; depth>=1=M2.5 base + M2.18B adapter | H={args.horizon} B={args.beam} lam_v={args.lam_v} | same gates/prior/value as M2.12 | no hand-written phase/clock/warm-start",flush=True)
    rows=[]; t0=time.perf_counter(); tchg=0; tdec=0; tnodes=0
    for s in args.model_seeds:
        gate,gm,gs=load_policy(s,device,args.policy_dir); prior=load_prior(s,device,args.prior_dir)
        bjm=load_jepa_and_value(s,device,ROOT/"experiments/m2_sim/runs",args.value_dir)  # M2.5 base + M2.10 value
        ck=torch.load(args.adapter_dir/f"{args.adapter_prefix}_seed{s}.pt",map_location="cpu",weights_only=False); ad=ResidualAdapter(64).to(device); ad.load_state_dict(ck["adapter"]); ad.eval(); bjm["pred"]=ResidualAdaptedPredictor(bjm["pred"],ad)
        m11=load_jepa_and_value(s,device,ROOT/"experiments/m2_sim/runs/m2_11_multistep_jepa",args.value_dir)  # depth0 M2.11 head + M2.10 value
        for ts in args.target_seeds:
            r=run_episode(s,ts,gate,gm,gs,prior,bjm,None,device,args.horizon,args.beam,args.lam_v,jm_one=m11); rows.append(r); tchg+=r["changed_from_gate"]; tdec+=r["decisions"]; tnodes+=r["expand_nodes"]
            print(f"seed={s} target={ts}: success={r['success']} decisions={r['decisions']} gain={r['final']['cube_z_gain_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} changed={r['changed_from_gate']}/{r['decisions']}",flush=True)
    payload={"stage":"M2.19","protocol":"reports/M2_19_路由beamMPC方案.md","scope":"routed beam MPC: depth0 M2.11 head, depth>=1 M2.5 base + M2.18B hybrid residual adapter; H3/B8/lambda_v1.0; SkillGate first-action prior, LatentActionPrior future, M2.10 value; real MuJoCo reobserve/replan; NOT CEM/RL/pure-JEPA/real robot","horizon":args.horizon,"beam":args.beam,"lam_v":args.lam_v,"adapter":"M2.18B hybrid residual adapter, initialized M2.16, true-future +0.5*M2.11-teacher student-state training","routing":"depth0 M2.11; depth1..H-1 normalize(M2.5 base + M2.18B adapter); M2.5 one-step mode remains exact","model_seeds":args.model_seeds,"target_seeds":args.target_seeds,"num_runs":len(rows),"successes":int(sum(r["success"] for r in rows)),"mean_decisions":float(np.mean([r["decisions"] for r in rows])),"mean_final_gain_cm":float(np.mean([r["final"]["cube_z_gain_m"] for r in rows])*100),"changed_from_gate_total":int(tchg),"total_decisions":int(tdec),"expand_nodes_total":int(tnodes),"wall_seconds_total":time.perf_counter()-t0,"results":rows,"baseline_note":"M2.12 all-M2.11: heldout12/12 total311, seen9/9 total175, total486; M2.18B all-B: heldout322/seen179 total501; M2.15 536; M2.11 543; M2.9 565"}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean decisions={payload['mean_decisions']:.3f} | total={payload['total_decisions']} | changed={payload['changed_from_gate_total']} | wall={payload['wall_seconds_total']:.2f}s",flush=True)
    return 0


if __name__=="__main__": raise SystemExit(main())
