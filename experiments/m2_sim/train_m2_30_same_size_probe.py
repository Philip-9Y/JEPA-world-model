"""M2.30B: hidden mass/friction probe on 3x3 SAME-SIZE SAME-COLOR objects.
No size/color/action-size cue exists; objects differ ONLY in mass/friction;
held-out object combinations are (.035,2.0) and (.10,.6)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .reach_baseline import REPORTS_DIR, ROOT


class Probe(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
    def forward(self,x): return self.net(x)


MODES={
 'full_action':   lambda S,A,N,D: np.concatenate([S,A,N,D],1),
 'arm_action_only':lambda S,A,N,D: np.concatenate([S,A[:,:3],N,D],1),
 'no_action':     lambda S,A,N,D: np.concatenate([S,N,D],1),
 'state_only':    lambda S,A,N,D: S,
 'action_only':   lambda S,A,N,D: A,
 'delta_only':    lambda S,A,N,D: D,
 'next_only':     lambda S,A,N,D: N,
}
HOLDOUT=[2,6]


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=25); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_30_same_size_probe_results.json'); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_30_same_size_grid.npz'); ap.add_argument('--modes',nargs='+',default=list(MODES))
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); N=d['next_states'].astype(np.float32); D=N-S; mass=d['mass'].astype(np.float32); fric=d['friction'].astype(np.float32); oid=d['obj_id'].astype(np.int64); split=d['split'].astype(bool)
    train_objs=np.array([i for i in range(9) if i not in HOLDOUT]); tr=(split&np.isin(oid,train_objs)); vs=((~split)&np.isin(oid,train_objs)); vu=((~split)&np.isin(oid,HOLDOUT))
    base_m=float(mass[tr].mean()); base_f=float(fric[tr].mean()); print(f'M2.30B same-size probe | transitions={len(S)} train={int(tr.sum())} val_seen={int(vs.sum())} val_unseen={int(vu.sum())} | train_objs={train_objs.tolist()} holdout={HOLDOUT} | constant baseline mass={base_m:.4f}kg fric={base_f:.3f}',flush=True)
    rows=[]; tstart=time.perf_counter()
    for mode in args.modes:
        X=MODES[mode](S,A,N,D); xm=torch.tensor(X[tr]).mean(0); xs=torch.tensor(X[tr]).std(0).clamp(min=1e-6); Xn=((torch.tensor(X)-xm)/xs).to(device); Md=torch.tensor(mass).to(device); Fd=torch.tensor(fric).to(device); tri=torch.nonzero(torch.tensor(tr)).squeeze(1).to(device); vsi=torch.nonzero(torch.tensor(vs)).squeeze(1).to(device); vui=torch.nonzero(torch.tensor(vu)).squeeze(1).to(device)
        mrows=[]; t0=time.perf_counter()
        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed); model=Probe(X.shape[1]).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
            for ep in range(args.epochs):
                model.train(); perm=tri[torch.randperm(len(tri),device=device)]; losses=[]
                for i in range(0,len(perm),512):
                    ii=perm[i:i+512]; out=model(Xn[ii]); loss=F.mse_loss(out,torch.stack([Md[ii],Fd[ii]],1)); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
                if seed==args.seeds[0] and (ep==0 or (ep+1)%10==0 or ep==args.epochs-1): print(f'{mode} seed{seed} ep{ep+1}: loss={np.mean(losses):.5f}',flush=True)
            model.eval()
            with torch.no_grad(): out=model(Xn)
            def mets(idx):
                o=out[idx].cpu().numpy(); m=Md[idx].cpu().numpy(); f=Fd[idx].cpu().numpy(); return {'mass_rmse':float(np.sqrt(np.mean((o[:,0]-m)**2))),'friction_rmse':float(np.sqrt(np.mean((o[:,1]-f)**2))),'n':int(len(idx))}
            mrows.append({'seed':seed,'seen':mets(vsi),'unseen':mets(vui)})
        per_obj=[]
        for oi in range(9):
            ids=torch.nonzero((~torch.tensor(split))&(torch.tensor(oid)==oi)).squeeze(1)
            # average across seeds via temporary using last model; store last-seed values
            o=out[ids.to(device)].cpu().numpy(); per_obj.append({'obj_id':oi,'mass':float(mass[oid==oi][0]),'friction':float(fric[oid==oi][0]),'seen':oi in train_objs,'mass_rmse_lastseed':float(np.sqrt(np.mean((o[:,0]-mass[ids])**2))),'friction_rmse_lastseed':float(np.sqrt(np.mean((o[:,1]-fric[ids])**2)))})
        sm=np.mean([r['seen']['mass_rmse'] for r in mrows]); sf=np.mean([r['seen']['friction_rmse'] for r in mrows]); um=np.mean([r['unseen']['mass_rmse'] for r in mrows]); uf=np.mean([r['unseen']['friction_rmse'] for r in mrows])
        rows.append({'mode':mode,'feature_dim':int(X.shape[1]),'seeds':mrows,'mean_seen_mass_rmse':float(sm),'mean_seen_friction_rmse':float(sf),'mean_unseen_mass_rmse':float(um),'mean_unseen_friction_rmse':float(uf),'per_object':per_obj,'seconds':time.perf_counter()-t0})
        print(f'MODE {mode:16s} dim={X.shape[1]:2d} | seen mass/fric={sm:.4f}/{sf:.3f} | unseen={um:.4f}/{uf:.3f} | {time.perf_counter()-t0:.1f}s',flush=True)
    payload={'stage':'M2.30B','protocol':'reports/M2_30_严格消融方案.md','scope':'STRICT same-size same-color 3x3 mass/friction grid; objects differ ONLY in mass/friction; train 7 objects, test 2 held-out combos; features state/action/next/delta ablations; NOT closed-loop/JEPA final','objects':[{'id':i,'mass':MASSES[i//3],'friction':FRICS[i%3],'seen':i not in HOLDOUT} for i in range(9)] if False else [{'id':i,'mass':float(MASSES[i//3]),'friction':float(FRICS[i%3]),'seen':i not in HOLDOUT} for i in range(9)],'holdout_ids':HOLDOUT,'baseline_constant':{'mass_kg':base_m,'friction':base_f},'modes':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


MASSES=[.035,.06,.10]; FRICS=[.6,1.4,2.0]
if __name__=='__main__': raise SystemExit(main())
