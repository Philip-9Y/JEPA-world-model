"""M2.20: train residual adapter for routed rollout (depth0 M2.11 teacher, depth>=1 student)."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from experiments.m1_toy.models import normalized_mse
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor
from .train_m2_16_residual_adapter import ResidualAdapter, load_base


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=8); ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]); ap.add_argument("--out",type=Path,default=REPORTS_DIR/"m2_20_routed_adapter_results.json"); ap.add_argument("--ckpt-dir",type=Path,default=ROOT/"experiments/m2_sim/runs")
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ep=np.load(ROOT/"experiments/m2_sim/data/m2_2_trajectories.npz",allow_pickle=False); meta=json.loads((REPORTS_DIR/"m2_2_dataset.json").read_text(encoding="utf-8"));trs=set(int(x) for x in meta["train_seeds"]);seeds=ep["seeds"].astype(int);TS=ep["obs"][:,:91].astype(np.float32).reshape(-1,23);TA=ep["actions"].astype(np.float32).reshape(-1,5);train_ep=[i for i,s in enumerate(seeds) if int(s) in trs];val_ep=[i for i,s in enumerate(seeds) if int(s) not in trs]
    print(f"M2.20 ROUTED ADAPTER | depth0=M2.11 teacher (frozen, no residual); depth>=1=normalize(M2.5 base+adapter); init from M2.18B adapter; only adapter trained | train_ep={len(train_ep)} val_ep={len(val_ep)} epochs={args.epochs}",flush=True)
    rows=[];started=time.perf_counter()
    for seed in args.seeds:
        base,enc,tar,bp=load_base(seed,device); means=base["state_mean"].to(device);stds=base["state_std"].to(device);am=base["action_mean"].to(device);ast=base["action_std"].to(device)
        TSn=(torch.from_numpy(TS).to(device)-means)/stds;TAn=(torch.from_numpy(TA).to(device)-am)/ast; m11=torch.load(ROOT/"experiments/m2_sim/runs/m2_11_multistep_jepa"/f"m2_5_counterfactual_state_jepa_seed{seed}.pt",map_location="cpu",weights_only=False);tp=ActionStatePredictor(16,5,128).to(device);tp.load_state_dict(m11["predictor"]);tp.eval()
        for p in tp.parameters(): p.requires_grad_(False)
        with torch.no_grad(): TT=tar(TSn)
        adapter=ResidualAdapter(64).to(device);init=torch.load(ROOT/"experiments/m2_sim/runs"/f"m2_18b_hybrid_adapter_seed{seed}.pt",map_location="cpu",weights_only=False);adapter.load_state_dict(init["adapter"]);adapter.train()
        byh={}
        for h in [2,3,5,8]:
            w=[(i*91+g,i*90+g) for i in train_ep for g in range(0,91) if g+h<91];ws=torch.tensor([x[0] for x in w],device=device,dtype=torch.long);wa=torch.tensor([[x[1]+j for j in range(h)] for x in w],device=device,dtype=torch.long);byh[h]=(ws,wa)
        opt=torch.optim.Adam(adapter.parameters(),lr=2e-4,weight_decay=1e-4);t0=time.perf_counter();hist=[]
        for epoch in range(args.epochs):
            adapter.train();losses=[]
            for h in [2,3,5,8]:
                ws,wa=byh[h];perm=torch.randperm(len(ws),device=device)
                for i in range(0,len(ws),128):
                    idx=perm[i:i+128];z0=enc(TSn[ws[idx]]);z=tp(z0,TAn[wa[idx,0]]);loss=0.0;cnt=0
                    for j in range(1,h):
                        an=TAn[wa[idx,j]];pred=F.normalize(bp(z,an)+adapter(z,an),dim=-1)
                        with torch.no_grad(): teacher=tp(z,an)
                        loss=loss+normalized_mse(pred,TT[ws[idx]+j+1])+0.5*normalized_mse(pred,teacher);z=pred;cnt+=1
                    loss=loss/cnt;opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
            if epoch==0 or (epoch+1)%4==0 or epoch==args.epochs-1: print(f"routed_adapter seed {seed} epoch {epoch+1:02d}/{args.epochs}: loss={np.mean(losses):.5f}",flush=True)
            hist.append({"epoch":epoch+1,"loss":float(np.mean(losses))})
        adapter.eval();tsec=time.perf_counter()-t0
        def eval_mode(use_adapter):
            out={}
            for h in [2,3,5,8]:
                vals=[]
                for epi in val_ep:
                    for g in range(0,91-h):
                        z0=enc(TSn[epi*91+g].unsqueeze(0)); z=tp(z0,TAn[epi*90+g].unsqueeze(0))  # depth0 M2.11
                        for j in range(1,h):
                            an=TAn[epi*90+g+j].unsqueeze(0); z=F.normalize(bp(z,an)+(adapter(z,an) if use_adapter else 0),dim=-1)
                        vals.append(float(normalized_mse(z,TT[epi*91+g+h].unsqueeze(0))))
                out[str(h)]=float(np.mean(vals))
            return out
        with torch.no_grad(): m11_roll=eval_mode(False); new_roll=eval_mode(True)
        within={str(h):bool(new_roll[str(h)]<=m11_roll[str(h)]*1.10) for h in [2,3,5,8]}
        ck=args.ckpt_dir/f"m2_20_routed_adapter_seed{seed}.pt";torch.save({"adapter":adapter.state_dict(),"config":{"hidden":64},"base_jepa_seed":seed,"variant":"m2_20_routed_adapter","init":"m2_18b_hybrid_adapter"},ck)
        rows.append({"seed":seed,"epochs":args.epochs,"train_seconds":tsec,"one_step_ratio":1.0,"one_step_mode":"base frozen exact","route_rollout_m2_11_first":m11_roll,"route_rollout_adapter_after_first":new_roll,"within_1p10_m2_11":within,"checkpoint":str(ck.resolve().relative_to(ROOT.resolve())).replace("\\","/"),"checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"adapter_params":int(sum(p.numel() for p in adapter.parameters()))})
        print(f"seed {seed}: h2/3/5/8 m11-first={[round(m11_roll[str(h)],4) for h in [2,3,5,8]]} adapted={[round(new_roll[str(h)],4) for h in [2,3,5,8]]} within1.10x={within} train={tsec:.1f}s",flush=True)
    passed=all(r["within_1p10_m2_11"][str(h)] for r in rows for h in [2,3,5,8])
    payload={"stage":"M2.20a","protocol":"reports/M2_20_首步教师路由适配器方案.md","scope":"train residual adapter for routed rollout: depth0 M2.11 frozen teacher, depth>=1 normalize(M2.5 base+adapter); init M2.18B; true future + 0.5 teacher-on-student-state; NOT CEM/RL/pure-JEPA/real robot","seeds":args.seeds,"epochs":args.epochs,"one_step_ratio":1.0,"one_step_threshold_passed":True,"all_within_1p10_of_m2_11_horizons_gt1":passed,"results":rows,"wall_seconds_total":time.perf_counter()-started}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(f"wrote {args.out} | within1.10x M2.11 all horizons/seeds={passed} | wall={payload['wall_seconds_total']:.1f}s",flush=True)
    return 0


if __name__=="__main__": raise SystemExit(main())
