"""M2.24: residual visual JEPA on the cached multi-object MuJoCo RGB dataset.
Small step after M2.23: predict delta on top of current latent (starts at persistence),
longer training + stronger anti-collapse."""
from __future__ import annotations
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from experiments.m1_toy.models import normalized_mse, variance_regularizer
from .train_m2_23_pixel_jepa import VisualCNNER
from .train_m2_22_size_world import SPECS
from .reach_baseline import REPORTS_DIR, ROOT


class ResidualVisualPredictor(nn.Module):
    def __init__(self, latent=16, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent+5, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, latent))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, z, a): return F.normalize(z + self.net(torch.cat([z, a], dim=-1)), dim=-1)


def covariance_regularizer(z):
    zc = z - z.mean(0, keepdim=True)
    cov = zc.T @ zc / max(len(z)-1, 1)
    return (cov.flatten() ** 2).sum()


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=80); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_24_residual_visual_jepa_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs'); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_23_pixel_multiobject.npz')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True, exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    z=np.load(args.data,allow_pickle=False); data={k:z[k] for k in z.files}
    cur=torch.tensor(data['cur'],dtype=torch.float32).permute(0,3,1,2)/255.; nxt=torch.tensor(data['next'],dtype=torch.float32).permute(0,3,1,2)/255.; actions=torch.tensor(data['actions'],dtype=torch.float32); specs=torch.tensor(data['spec'],dtype=torch.long); split=torch.tensor(data['split'],dtype=torch.bool)
    seenflag=torch.tensor([SPECS[int(i)][5] for i in data['spec']],dtype=torch.bool); train_idx=torch.nonzero(split).squeeze(1); val_seen=torch.nonzero((~split)&seenflag).squeeze(1); val_unseen=torch.nonzero((~split)&~seenflag).squeeze(1)
    cur=cur.to(device); nxt=nxt.to(device); actions=actions.to(device); specs=specs.to(device); split=split.to(device); seenflag=seenflag.to(device); train_idx=train_idx.to(device); val_seen=val_seen.to(device); val_unseen=val_unseen.to(device)
    print(f"M2.24 RESIDUAL PIXEL JEPA | device={device} total={len(cur)} train={len(train_idx)} val_seen={len(val_seen)} val_unseen={len(val_unseen)} | delta-on-current residual, VICReg-lite, epochs={args.epochs}",flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed); enc=VisualCNNER().to(device); tgt=VisualCNNER().to(device); tgt.load_state_dict(enc.state_dict()); pred=ResidualVisualPredictor().to(device); opt=torch.optim.Adam(list(enc.parameters())+list(pred.parameters()),lr=8e-4,weight_decay=1e-4); t0=time.perf_counter()
        for ep in range(args.epochs):
            enc.train(); pred.train(); perm=train_idx[torch.randperm(len(train_idx),device=device)]; losses=[]
            for i in range(0,len(perm),64):
                ii=perm[i:i+64]; zz=enc(cur[ii]); a=actions[ii]
                with torch.no_grad(): zt=tgt(nxt[ii])
                pz=pred(zz,a); loss=normalized_mse(pz,zt)+0.08*variance_regularizer(zz)+0.02*covariance_regularizer(zz); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
                with torch.no_grad():
                    for tp,op in zip(tgt.parameters(),enc.parameters()): tp.data.mul_(.99).add_(op.data,alpha=.01)
            if ep==0 or (ep+1)%10==0 or ep==args.epochs-1: print(f"residual_pixel_jepa seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={np.mean(losses):.5f}",flush=True)
        enc.eval(); tgt.eval(); pred.eval(); tsec=time.perf_counter()-t0
        def metrics(idx):
            with torch.no_grad():
                z=enc(cur[idx]); a=actions[idx]; tnext=tgt(nxt[idx]); zcur=tgt(cur[idx]); pz=pred(z,a)
                return {'action_nmse':float(normalized_mse(pz,tnext)),'persistence_nmse':float(normalized_mse(zcur,tnext)),'n':int(len(idx)),'latent_std_unseen_proxy':float(z.std(0).mean())}
        ms=metrics(val_seen); mu=metrics(val_unseen); per=[]
        for si,(name,half,mass,fric,rgb,seen) in enumerate(SPECS):
            ids=torch.nonzero((~split)&(specs==si)).squeeze(1)
            if len(ids): per.append({'spec':si,'name':name,'seen':seen,**metrics(ids)})
        ckpt=args.ckpt_dir/f'm2_24_residual_visual_jepa_seed{seed}.pt'; torch.save({'encoder':enc.state_dict(),'target_encoder':tgt.state_dict(),'predictor':pred.state_dict(),'config':{'latent_dim':16,'image':64,'residual':True}},ckpt)
        rows.append({'seed':seed,'epochs':args.epochs,'train_seconds':tsec,'seen_val':ms,'unseen_val':mu,'per_spec':per,'checkpoint':str(ckpt.resolve().relative_to(ROOT.resolve())).replace('\\','/'),'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest()})
        print(f"seed {seed}: seen action/persist={ms['action_nmse']:.5f}/{ms['persistence_nmse']:.5f} | unseen action/persist={mu['action_nmse']:.5f}/{mu['persistence_nmse']:.5f}",flush=True)
        print('  per-spec: '+' | '.join(f"{x['name']}{'(unseen)' if not x['seen'] else ''}: {x['action_nmse']:.4f}/{x['persistence_nmse']:.4f}" for x in per),flush=True)
    payload={'stage':'M2.24','protocol':'reports/M2_24_残差视觉JEPA方案.md','scope':'C1b small step: residual delta visual JEPA on cached multi-object RGB64; starts at persistence; VICReg-lite; longer training; train 4 seen objects, test 2 unseen; NO object descriptor/attributes; NOT closed-loop/full C','seeds':args.seeds,'epochs':args.epochs,'results':rows,'all_seeds_action_beats_persistence_seen':all(r['seen_val']['action_nmse']<r['seen_val']['persistence_nmse'] for r in rows),'all_seeds_action_beats_persistence_unseen':all(r['unseen_val']['action_nmse']<r['unseen_val']['persistence_nmse'] for r in rows),'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(f"wrote {args.out} | seen_beats={payload['all_seeds_action_beats_persistence_seen']} unseen_beats={payload['all_seeds_action_beats_persistence_unseen']} | wall={payload['wall_seconds_total']:.1f}s",flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
