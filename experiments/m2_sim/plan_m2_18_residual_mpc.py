"""M2.18c: evaluate M2.18B hybrid residual adapter inside the M2.12 beam MPC.

Multi-step mode: every beam prediction uses normalize(M2.5_base(z,a) + adapter(z,a)),
the exact student rollout trained in M2.18B. (M2.5 base stays exact for one-step mode.)
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
import torch.nn.functional as F

from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_16_residual_adapter import ResidualAdapter
from .train_m2_2 import ActionStatePredictor
from .plan_m2_3 import candidate_controls
from .plan_m2_9_learned_policy import load_policy
from .plan_m2_10_jepa_assisted import load_jepa_and_value
from .plan_m2_12_beam_mpc import run_episode, load_prior


class ResidualAdaptedPredictor(torch.nn.Module):
    def __init__(self, base, adapter):
        super().__init__(); self.base = base; self.adapter = adapter
    def forward(self, z, a):
        return F.normalize(self.base(z, a) + self.adapter(z, a), dim=-1)


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--model-seeds",type=int,nargs="+",default=[0,1,2]); ap.add_argument("--target-seeds",type=int,nargs="+",default=[8,9,10,11]); ap.add_argument("--horizon",type=int,default=3); ap.add_argument("--beam",type=int,default=8); ap.add_argument("--lam-v",type=float,default=1.0)
    ap.add_argument("--adapter-dir",type=Path,default=ROOT/"experiments/m2_sim/runs"); ap.add_argument("--value-dir",type=Path,default=ROOT/"experiments/m2_sim/runs"); ap.add_argument("--prior-dir",type=Path,default=ROOT/"experiments/m2_sim/runs"); ap.add_argument("--policy-dir",type=Path,default=ROOT/"experiments/m2_sim/runs/m2_9_skill_policy"); ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"M2.18c RESIDUAL-ADAPTED JEPA beam MPC | H={args.horizon} B={args.beam} lam_v={args.lam_v} | multi-step predictor = normalize(M2.5 base + M2.18B hybrid adapter) at every depth | first action prior SkillGate(real), future LatentActionPrior, value M2.10 | no hand-written phase/clock/warm-start",flush=True)
    rows=[]; t0=time.perf_counter(); tchg=0; tdec=0; tnodes=0
    for s in args.model_seeds:
        gate,gm,gs=load_policy(s,device,args.policy_dir); prior=load_prior(s,device,args.prior_dir); jm=load_jepa_and_value(s,device,ROOT/"experiments/m2_sim/runs",args.value_dir)
        ck=torch.load(args.adapter_dir/f"m2_18b_hybrid_adapter_seed{s}.pt",map_location="cpu",weights_only=False); ad=ResidualAdapter(64).to(device); ad.load_state_dict(ck["adapter"]); ad.eval()
        jm["pred"]=ResidualAdaptedPredictor(jm["pred"],ad)
        for ts in args.target_seeds:
            r=run_episode(s,ts,gate,gm,gs,prior,jm,None,device,args.horizon,args.beam,args.lam_v); rows.append(r); tchg+=r["changed_from_gate"]; tdec+=r["decisions"]; tnodes+=r["expand_nodes"]
            print(f"seed={s} target={ts}: success={r['success']} decisions={r['decisions']} gain={r['final']['cube_z_gain_m']*100:.2f}cm contacts={r['final']['finger_cube_contacts']} changed={r['changed_from_gate']}/{r['decisions']}",flush=True)
    payload={"stage":"M2.18c","protocol":"reports/M2_18_双小步并行训练方案.md","scope":"M2.18B hybrid residual adapter inside M2.12 beam MPC; multi-step predictor = normalize(M2.5 base + M2.18B adapter) at every depth; one-step mode base stays exact; first-action SkillGate prior, future LatentActionPrior, M2.10 value; real MuJoCo reobserve/replan; NOT CEM/RL/pure-JEPA/real robot","horizon":args.horizon,"beam":args.beam,"lam_v":args.lam_v,"adapter_dir":str(args.adapter_dir.resolve().relative_to(ROOT.resolve())).replace("\\","/"),"adapter":"M2.18B hybrid residual adapter (6608 params), initialized from M2.16, trained on student-state true-future + 0.5*M2.11-teacher","model_seeds":args.model_seeds,"target_seeds":args.target_seeds,"num_runs":len(rows),"successes":int(sum(r["success"] for r in rows)),"mean_decisions":float(__import__("numpy").mean([r["decisions"] for r in rows])),"mean_final_gain_cm":float(__import__("numpy").mean([r["final"]["cube_z_gain_m"] for r in rows])*100),"changed_from_gate_total":int(tchg),"total_decisions":int(tdec),"expand_nodes_total":int(tnodes),"wall_seconds_total":time.perf_counter()-t0,"results":rows,"baseline_note":"M2.12 all-M2.11 beam: heldout12/12 total311 mean25.917, seen9/9 total175 mean19.444, total486; M2.15 dual536; M2.9 565"}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"wrote {args.out} | {payload['successes']}/{payload['num_runs']} success | mean decisions={payload['mean_decisions']:.3f} | total decisions={payload['total_decisions']} | changed={payload['changed_from_gate_total']} | wall={payload['wall_seconds_total']:.2f}s",flush=True)
    return 0


if __name__=="__main__": raise SystemExit(main())
