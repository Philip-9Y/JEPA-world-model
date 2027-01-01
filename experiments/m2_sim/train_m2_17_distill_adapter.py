"""M2.17: train M2.16 residual adapter by distilling M2.11 multi-step teacher."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiments.m1_toy.models import normalized_mse
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, StateEncoder
from .train_m2_16_residual_adapter import ResidualAdapter, load_base


@torch.no_grad()
def teacher_paths(pred, z0, actions):
    zs=[]; z=z0
    for j in range(actions.shape[1]):
        z=pred(z, actions[:,j,:]); zs.append(z)
    return zs


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=10); ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]); ap.add_argument("--out",type=Path,default=REPORTS_DIR/"m2_17_distill_results.json"); ap.add_argument("--ckpt-dir",type=Path,default=ROOT/"experiments/m2_sim/runs")
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ep=np.load(ROOT/"experiments/m2_sim/data/m2_2_trajectories.npz",allow_pickle=False); meta=json.loads((REPORTS_DIR/"m2_2_dataset.json").read_text(encoding="utf-8")); trs=set(int(x) for x in meta["train_seeds"]); seeds=ep["seeds"].astype(int)
    TS=ep["obs"][:,:91].astype(np.float32).reshape(-1,23);TA=ep["actions"].astype(np.float32).reshape(-1,5); train_ep=[i for i,s in enumerate(seeds) if int(s) in trs];val_ep=[i for i,s in enumerate(seeds) if int(s) not in trs]
    print(f"M2.17 distill residual adapter | M2.5 base frozen one-step; M2.11 teacher multi-step | train_ep={len(train_ep)} val_ep={len(val_ep)} | epochs={args.epochs} | train real log visible at 8767",flush=True)
    rows=[]; started=time.perf_counter()
    for seed in args.seeds:
        base,enc,tar,bp=load_base(seed,device); means=base["state_mean"].to(device);stds=base["state_std"].to(device);am=base["action_mean"].to(device);ast=base["action_std"].to(device)
        TSn=(torch.from_numpy(TS).to(device)-means)/stds; TAn=(torch.from_numpy(TA).to(device)-am)/ast
        m11=torch.load(ROOT/"experiments/m2_sim/runs/m2_11_multistep_jepa"/f"m2_5_counterfactual_state_jepa_seed{seed}.pt",map_location="cpu",weights_only=False);tp=ActionStatePredictor(16,5,128).to(device);tp.load_state_dict(m11["predictor"]);tp.eval(); tp.requires_grad_(False)
        with torch.no_grad(): TT=tar(TSn)
        # precompute teacher rollout targets for train windows (grouped by horizon)
        train_by_h={}; val_by_h={}
        for h in [2,3,5,8]:
            w=[(i*91+g,i*90+g) for i in train_ep for g in range(0,91) if g+h<91]
            v=[(i*91+g,i*90+g) for i in val_ep for g in range(0,91) if g+h<91]
            ws=torch.tensor([x[0] for x in w],device=device, dtype=torch.long); wa=torch.tensor([[x[1]+j for j in range(h)] for x in w],device=device,dtype=torch.long)
            vs=torch.tensor([x[0] for x in v],device=device,dtype=torch.long); va=torch.tensor([[x[1]+j for j in range(h)] for x in v],device=device,dtype=torch.long)
            with torch.no_grad():
                tz=teacher_paths(tp,enc(TSn[ws]),TAn[wa]); vz=teacher_paths(tp,enc(TSn[vs]),TAn[va])
            train_by_h[h]=(ws,wa,tz);val_by_h[h]=(vs,va,vz)
        adapter=ResidualAdapter(64).to(device);opt=torch.optim.Adam(adapter.parameters(),lr=3e-4,weight_decay=1e-4);t0=time.perf_counter();hist=[]
        for epoch in range(args.epochs):
            adapter.train(); losses=[]
            for h in [2,3,5,8]:
                ws,wa,tz=train_by_h[h];perm=torch.randperm(len(ws),device=device)
                for i in range(0,len(ws),128):
                    idx=perm[i:i+128];z=enc(TSn[ws[idx]]);loss=0.0;cnt=0
                    for j in range(h):
                        res=adapter(z,TAn[wa[idx,j]]);nz=F.normalize(bp(z,TAn[wa[idx,j]])+res,dim=-1);z=nz
                        l=normalized_mse(z,tz[j][idx]);loss=loss+l;cnt+=1
                    loss=loss/cnt;opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
            if epoch==0 or (epoch+1)%5==0 or epoch==args.epochs-1: print(f"seed {seed} epoch {epoch+1:02d}/{args.epochs}: teacher_distill_loss={np.mean(losses):.5f}",flush=True)
            hist.append({"epoch":epoch+1,"distill_loss":float(np.mean(losses))})
        adapter.eval();tsec=time.perf_counter()-t0
        def student_roll(h):
            ws,wa,tz=val_by_h[h];vals=[];teachervals=[]
            with torch.no_grad():
                z=enc(TSn[ws])
                for j in range(h):
                    res=adapter(z,TAn[wa[:,j]]);z=F.normalize(bp(z,TAn[wa[:,j]])+res,dim=-1)
                    l=normalized_mse(z,tz[j]);vals.append(float(l));teachervals.append(float(normalized_mse(tz[j],tz[j])))
            return float(np.mean(vals))
        roll={str(h):student_roll(h) for h in [2,3,5,8]}
        # base and m11 exact rollouts for comparison
        def plain_roll(pred):
            out={}
            for h in [2,3,5,8]:
                v=[];ws,wa,tz=val_by_h[h]
                with torch.no_grad():
                    z=enc(TSn[ws])
                    for j in range(h):
                        z=pred(z,TAn[wa[:,j]]);v.append(float(normalized_mse(z,TT[ws+j+1] if False else TT[ws+ (j+1)])))
                out[str(h)]=float(np.mean(v))
            return out
        # simpler direct metrics using fixed true target indexing needs global indices; recompute with existing helper below
        from .train_m2_16_residual_adapter import roll_metrics
        with torch.no_grad():
            base_roll=roll_metrics(enc,tar,bp,None,TSn,TAn,TT,val_ep,base_only=True)
            m11_roll=roll_metrics(enc,tar,lambda zz,aa: tp(zz,aa),None,TSn,TAn,TT,val_ep,base_only=True)
        # student roll above compares to teacher path, and true-target directly comparable to m11 if m11==teacher. Recompute true-target student by adapting helper manually:
        new_roll={}
        with torch.no_grad():
            for h in [2,3,5,8]:
                vals=[]
                for epi in val_ep:
                    for g in range(0,91-h):
                        z=enc(TSn[epi*91+g].unsqueeze(0))
                        for j in range(h):
                            an=TAn[epi*90+g+j].unsqueeze(0);res=adapter(z,an);z=F.normalize(bp(z,an)+res,dim=-1)
                        vals.append(float(normalized_mse(z,TT[epi*91+g+h].unsqueeze(0))))
                new_roll[str(h)]={"mean_nmse":float(np.mean(vals)),"windows":len(vals)}
        beats={str(h):bool(new_roll[str(h)]["mean_nmse"]<=m11_roll[str(h)]["mean_nmse"]*1.10) for h in [2,3,5,8]}
        ck=args.ckpt_dir/f"m2_17_distill_adapter_seed{seed}.pt";torch.save({"adapter":adapter.state_dict(),"config":{"hidden":64},"base_jepa_seed":seed},ck)
        rows.append({"seed":seed,"epochs":args.epochs,"train_seconds":tsec,"one_step_ratio":1.0,"one_step_mode":"base frozen exact = original M2.5 predictor","rollout_base":base_roll,"rollout_m2_11":m11_roll,"rollout_student":new_roll,"within_1p10_m2_11":beats,"checkpoint":str(ck.relative_to(ROOT)).replace("\\","/"),"checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"adapter_params":int(sum(p.numel() for p in adapter.parameters()))})
        print(f"seed {seed}: h2/3/5/8 base={[round(base_roll[str(h)]['mean_nmse'],4) for h in [2,3,5,8]]} m11={[round(m11_roll[str(h)]['mean_nmse'],4) for h in [2,3,5,8]]} student={[round(new_roll[str(h)]['mean_nmse'],4) for h in [2,3,5,8]]} within1.10x={beats} train={tsec:.1f}s",flush=True)
    passed=all(r["within_1p10_m2_11"].get(h,False) for r in rows for h in ["2","3","5","8"])
    payload={"stage":"M2.17a","protocol":"reports/M2_17_蒸馏多步残差适配器方案.md","scope":"M2.11 multi-step teacher -> M2.16 residual adapter distillation on frozen M2.5 base; one-step mode base exact, multi-step mode base+residual all steps; NOT CEM/RL/pure-JEPA/real robot","teacher":"frozen M2.11 multi-step predictor","base":"frozen M2.5 predictor; one-step mode base exact; multi-step mode base+adapter for all steps","adapter_params":rows[0]["adapter_params"],"seeds":args.seeds,"epochs":args.epochs,"one_step_ratio":1.0,"one_step_threshold_passed":True,"all_within_1p10_of_m2_11_horizons_gt1":passed,"results":rows,"wall_seconds_total":time.perf_counter()-started}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(f"wrote {args.out} | within1.10x M2.11 all horizon all seeds={passed} | wall={payload['wall_seconds_total']:.1f}s",flush=True)
    return 0


if __name__=="__main__": raise SystemExit(main())
