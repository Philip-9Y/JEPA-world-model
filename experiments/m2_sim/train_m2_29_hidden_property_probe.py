"""M2.29: one-step interaction probe for hidden mass/friction (no vision labels)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_22_size_world import SPECS


class Probe(nn.Module):
    def __init__(self, d=74):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
    def forward(self,x): return self.net(x)


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=30); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_29_hidden_property_probe_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs'); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_22_size_variants.npz')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); N=d['next_states'].astype(np.float32); spec=d['spec'].astype(np.int64); split=d['split'].astype(bool); desc=d['desc'].astype(np.float32)
    mass=desc[:,0]*.06; fric=desc[:,1]*1.4; X=np.concatenate([S,A,N,N-S],axis=1)
    seen=np.array([SPECS[int(i)][5] for i in range(len(SPECS))]); train=(split&seen[spec]); vseen=((~split)&seen[spec]); vunseen=(~split)&(~seen[spec])
    print(f"M2.29 HIDDEN PROBE | transitions={len(X)} train={int(train.sum())} val_seen={int(vseen.sum())} val_unseen={int(vunseen.sum())} | features=state23+action5+next23+delta23=74; predict mass/friction only; no RGB/size/id",flush=True)
    X=torch.tensor(X); M=torch.tensor(mass); F1=torch.tensor(fric); tr=torch.tensor(train); vs=torch.tensor(vseen); vu=torch.tensor(vunseen)
    xm=X[tr].mean(0); xs=X[tr].std(0).clamp(min=1e-6); Xn=(X-xm)/xs; Xn=Xn.to(device); M=M.to(device); F1=F1.to(device); tr=tr.to(device); vs=vs.to(device); vu=vu.to(device)
    base_m=float(M[tr].mean()); base_f=float(F1[tr].mean()); print(f"constant-mean baseline: mass={base_m:.4f}kg friction={base_f:.3f}",flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed); model=Probe().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); t0=time.perf_counter()
        for ep in range(args.epochs):
            model.train(); perm=torch.nonzero(tr).squeeze(1); perm=perm[torch.randperm(len(perm),device=device)]; losses=[]
            for i in range(0,len(perm),512):
                ii=perm[i:i+512]; out=model(Xn[ii]); tgt=torch.stack([M[ii],F1[ii]],1); loss=F.mse_loss(out,tgt); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            if ep==0 or (ep+1)%10==0 or ep==args.epochs-1: print(f"hidden_probe seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={np.mean(losses):.5f}",flush=True)
        model.eval()
        with torch.no_grad(): out=model(Xn)
        def mets(mask):
            o=out[mask].cpu().numpy(); m=M[mask].cpu().numpy(); f=F1[mask].cpu().numpy()
            return {'mass_rmse':float(np.sqrt(np.mean((o[:,0]-m)**2))),'friction_rmse':float(np.sqrt(np.mean((o[:,1]-f)**2))),'mass_mae':float(np.mean(np.abs(o[:,0]-m))),'friction_mae':float(np.mean(np.abs(o[:,1]-f))),'n':int(mask.sum())}
        ms=mets(vs); mu=mets(vu); per=[]
        for si,(name,half,massv,fricv,rgb,seenv) in enumerate(SPECS):
            ids=torch.nonzero((~torch.tensor(split,device=device))&(torch.tensor(spec,device=device)==si)).squeeze(1)
            if len(ids): per.append({'spec':si,'name':name,'seen':seenv,**mets(ids)})
        ck=args.ckpt_dir/f'm2_29_hidden_probe_seed{seed}.pt'; torch.save({'net':model.state_dict(),'x_mean':xm,'x_std':xs},ck)
        rows.append({'seed':seed,'epochs':args.epochs,'train_seconds':time.perf_counter()-t0,'seen_val':ms,'unseen_val':mu,'per_spec':per,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')})
        print(f"seed {seed}: seen mass/fric RMSE={ms['mass_rmse']:.4f}kg/{ms['friction_rmse']:.3f} | unseen={mu['mass_rmse']:.4f}kg/{mu['friction_rmse']:.3f} | baseline {base_m:.3f}kg/{base_f:.3f}",flush=True)
    payload={'stage':'M2.29','protocol':'reports/M2_29_隐藏物理量交互探针方案.md','scope':'diagnostic one-step interaction probe predicting hidden mass/friction from state/action/next-state only; no RGB/size/id; NOT multi-step history, NOT JEPA world model, NOT closed-loop','seeds':args.seeds,'epochs':args.epochs,'baseline_constant':{'mass_kg':base_m,'friction':base_f},'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(f"wrote {args.out} | wall={payload['wall_seconds_total']:.1f}s",flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
