"""M2.30A: thorough feature/confound ablation of M2.29 hidden-property probe."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_22_size_world import SPECS


class Probe(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
    def forward(self,x): return self.net(x)


MODES={
    'full':           lambda S,A,N,D: np.concatenate([S,A,N,D],1),
    'no_action':      lambda S,A,N,D: np.concatenate([S,N,D],1),
    'arm_action_only':lambda S,A,N,D: np.concatenate([S,A[:,:3],N,D],1),
    'state_only':     lambda S,A,N,D: S,
    'action_only':    lambda S,A,N,D: A,
    'delta_only':     lambda S,A,N,D: D,
    'next_only':      lambda S,A,N,D: N,
}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=25); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_30_hidden_ablation_results.json'); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_22_size_variants.npz'); ap.add_argument('--modes',nargs='+',default=list(MODES))
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); N=d['next_states'].astype(np.float32); D=N-S; spec=d['spec'].astype(np.int64); split=d['split'].astype(bool); desc=d['desc'].astype(np.float32); mass=desc[:,0]*.06; fric=desc[:,1]*1.4
    seen=np.array([SPECS[int(i)][5] for i in range(len(SPECS))]); tr=(split&seen[spec]); vs=((~split)&seen[spec]); vu=((~split)&(~seen[spec]))
    base_m=float(mass[tr].mean()); base_f=float(fric[tr].mean()); print(f'M2.30A hidden ablation | tr={int(tr.sum())} vs={int(vs.sum())} vu={int(vu.sum())} | baseline mass={base_m:.4f}kg friction={base_f:.3f}',flush=True)
    rows=[]; tstart=time.perf_counter()
    for mode in args.modes:
        X=MODES[mode](S,A,N,D); xt=torch.tensor(X[tr]); xm=xt.mean(0); xs=xt.std(0).clamp(min=1e-6); Xn=((torch.tensor(X)-xm)/xs).to(device); Md=torch.tensor(mass).to(device); Fd=torch.tensor(fric).to(device); tri=torch.nonzero(torch.tensor(tr)).squeeze(1).to(device); vsi=torch.nonzero(torch.tensor(vs)).squeeze(1).to(device); vui=torch.nonzero(torch.tensor(vu)).squeeze(1).to(device)
        mode_rows=[]; t0=time.perf_counter()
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
            mode_rows.append({'seed':seed,'seen':mets(vsi),'unseen':mets(vui)})
        sm=np.mean([r['seen']['mass_rmse'] for r in mode_rows]); sf=np.mean([r['seen']['friction_rmse'] for r in mode_rows]); um=np.mean([r['unseen']['mass_rmse'] for r in mode_rows]); uf=np.mean([r['unseen']['friction_rmse'] for r in mode_rows])
        rows.append({'mode':mode,'feature_dim':int(X.shape[1]),'seeds':mode_rows,'mean_seen_mass_rmse':float(sm),'mean_seen_friction_rmse':float(sf),'mean_unseen_mass_rmse':float(um),'mean_unseen_friction_rmse':float(uf),'seconds':time.perf_counter()-t0})
        print(f"MODE {mode:16s} dim={X.shape[1]:2d} | seen mass/fric={sm:.4f}/{sf:.3f} | unseen={um:.4f}/{uf:.3f} | {time.perf_counter()-t0:.1f}s",flush=True)
    payload={'stage':'M2.30A','protocol':'reports/M2_30_严格消融方案.md','scope':'feature/action-size confounding ablation for hidden mass/friction regression on M2.22 data; full vs no_action vs arm_action_only vs controls; NOT new same-size objects yet','baseline_constant':{'mass_kg':base_m,'friction':base_f},'modes':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
