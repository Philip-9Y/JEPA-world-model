"""M2.31: multi-step action-observation history (GRU) on same-size same-color 9-object grid."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .reach_baseline import REPORTS_DIR, ROOT

MASSES=[.035,.06,.10]; FRICS=[.6,1.4,2.0]; HOLDOUT=[2,6]; WIN=24; STRIDE=3


class GRUProbe(nn.Module):
    def __init__(self, d, hidden=64):
        super().__init__(); self.gru=nn.GRU(d,hidden,batch_first=True); self.head=nn.Linear(hidden,2)
    def forward(self,x): _,h=self.gru(x); return self.head(h[-1])


class MLPProbe(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x): return self.net(x)


def windows_for(feat, starts_all=True):
    T=feat.shape[0]; starts=list(range(0,T-WIN+1,STRIDE)) if starts_all else [T-WIN]
    return np.stack([feat[s:s+WIN] for s in starts]), starts


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=30); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_31_history_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs'); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_31_same_size_history.npz')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); oid=d['obj_id'].astype(np.int64); tseed=d['target_seed'].astype(np.int64); mass=d['mass'].astype(np.float32); fric=d['friction'].astype(np.float32)
    tr_objs=np.array([i for i in range(9) if i not in HOLDOUT]); tr_traj=[i for i in range(len(S)) if oid[i] in tr_objs and tseed[i] in [0,1,3]]; sv_traj=[i for i in range(len(S)) if oid[i] in tr_objs and tseed[i]==4]; un_traj=[i for i in range(len(S)) if oid[i] in HOLDOUT]
    print(f'M2.31 HISTORY | traj={len(S)} train={len(tr_traj)} seen_val={len(sv_traj)} unseen_holdout={len(un_traj)} | window={WIN} stride={STRIDE} | holdout={HOLDOUT}',flush=True)
    features=np.concatenate([S,A],axis=2) # 28
    # normalization from train windows
    trw=np.concatenate([features[i] for i in tr_traj],0); xm=trw.mean(0); xs=trw.std(0).clamp(min=1e-6) if isinstance(trw,torch.Tensor) else torch.tensor(trw.mean(0)); xm=torch.tensor(trw.mean(0)); xs=torch.tensor(trw.std(0)).clamp(min=1e-6)
    def make_windows(traj_ids, feature_slice):
        X=[];Y=[];G=[]
        for ti in traj_ids:
            f=torch.tensor(features[ti][:,feature_slice]); w,_=windows_for(f.numpy()); X.append(torch.tensor(w)); Y.append(torch.tensor([mass[ti],fric[ti]]).repeat(len(w),1)); G.append(torch.full((len(w),),ti))
        return torch.cat(X),torch.cat(Y),torch.cat(G)
    results=[]; tstart=time.perf_counter()
    variants=[('history_state_action',list(range(28))),('history_state_only',list(range(23))),('history_action_only',list(range(23,28)))]
    for vname,cols in variants:
        Xtr,Ytr,_=make_windows(tr_traj,cols); Xtr=((Xtr-xm[cols])/xs[cols]).to(device); Ytr=Ytr.to(device)
        Xsv,Ysv,gsv=make_windows(sv_traj,cols); Xsv=((Xsv-xm[cols])/xs[cols]).to(device); Xun,Yun,gun=make_windows(un_traj,cols); Xun=((Xun-xm[cols])/xs[cols]).to(device)
        vrows=[]
        for seed in args.seeds:
            torch.manual_seed(seed); model=(GRUProbe(len(cols)) if vname.startswith('history') else MLPProbe(len(cols))).to(device) if False else GRUProbe(len(cols)).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); t0=time.perf_counter()
            for ep in range(args.epochs):
                model.train(); perm=torch.randperm(len(Xtr),device=device); losses=[]
                for i in range(0,len(perm),128):
                    ii=perm[i:i+128]; out=model(Xtr[ii]); loss=F.mse_loss(out,Ytr[ii]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            model.eval()
            def eval_traj(X,G,Y):
                with torch.no_grad(): pred=model(X).cpu()
                out=[]
                for ti in torch.unique(G).tolist():
                    m=G==ti; out.append((ti,float(pred[m,0].mean()),float(pred[m,1].mean())))
                return out
            sv=eval_traj(Xsv,gsv,Ysv); un=eval_traj(Xun,gun,Yun)
            def rmse(pred,true): return float(np.sqrt(np.mean((pred-true)**2)))
            sm=rmse(np.array([p[1] for p in sv]),mass[[p[0] for p in sv]]); sf=rmse(np.array([p[2] for p in sv]),fric[[p[0] for p in sv]])
            um=rmse(np.array([p[1] for p in un]),mass[[p[0] for p in un]]); uf=rmse(np.array([p[2] for p in un]),fric[[p[0] for p in un]])
            vrows.append({'seed':seed,'seen':{'mass_rmse':sm,'friction_rmse':sf},'unseen':{'mass_rmse':um,'friction_rmse':uf},'seconds':time.perf_counter()-t0})
        results.append({'variant':vname,'seeds':vrows,'mean_seen_mass_rmse':float(np.mean([r['seen']['mass_rmse'] for r in vrows])),'mean_seen_friction_rmse':float(np.mean([r['seen']['friction_rmse'] for r in vrows])),'mean_unseen_mass_rmse':float(np.mean([r['unseen']['mass_rmse'] for r in vrows])),'mean_unseen_friction_rmse':float(np.mean([r['unseen']['friction_rmse'] for r in vrows]))})
        print(f"{vname:24s} seen mass/fric={results[-1]['mean_seen_mass_rmse']:.4f}/{results[-1]['mean_seen_friction_rmse']:.3f} unseen={results[-1]['mean_unseen_mass_rmse']:.4f}/{results[-1]['mean_unseen_friction_rmse']:.3f}",flush=True)
    # static baseline: last state (and last state+action) MLP
    for vname,cols in [('static_last_state',list(range(23))),('static_last_state_action',list(range(28)))]:
        def get_last(trajs):
            X=torch.tensor(np.stack([features[ti][-1,cols] for ti in trajs])); Y=torch.tensor(np.stack([[mass[ti],fric[ti]] for ti in trajs])); return X,Y
        Xtr,Ytr=get_last(tr_traj); Xtr=((Xtr-xm[cols])/xs[cols]).to(device); Ytr=Ytr.to(device); Xsv,Ysv0=get_last(sv_traj); Xsv=((Xsv-xm[cols])/xs[cols]).to(device); Xun,Yun0=get_last(un_traj); Xun=((Xun-xm[cols])/xs[cols]).to(device)
        vrows=[]
        for seed in args.seeds:
            torch.manual_seed(seed); model=MLPProbe(len(cols)).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
            for ep in range(args.epochs*3):
                out=model(Xtr); loss=F.mse_loss(out,Ytr); opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad(): ps=model(Xsv).cpu().numpy(); pu=model(Xun).cpu().numpy()
            vrows.append({'seed':seed,'seen':{'mass_rmse':rmse(ps[:,0],mass[sv_traj]),'friction_rmse':rmse(ps[:,1],fric[sv_traj])},'unseen':{'mass_rmse':rmse(pu[:,0],mass[un_traj]),'friction_rmse':rmse(pu[:,1],fric[un_traj])}})
        results.append({'variant':vname,'seeds':vrows,'mean_seen_mass_rmse':float(np.mean([r['seen']['mass_rmse'] for r in vrows])),'mean_seen_friction_rmse':float(np.mean([r['seen']['friction_rmse'] for r in vrows])),'mean_unseen_mass_rmse':float(np.mean([r['unseen']['mass_rmse'] for r in vrows])),'mean_unseen_friction_rmse':float(np.mean([r['unseen']['friction_rmse'] for r in vrows]))})
        print(f"{vname:24s} seen mass/fric={results[-1]['mean_seen_mass_rmse']:.4f}/{results[-1]['mean_seen_friction_rmse']:.3f} unseen={results[-1]['mean_unseen_mass_rmse']:.4f}/{results[-1]['mean_unseen_friction_rmse']:.3f}",flush=True)
    # constant baseline: train means computed from train trajectories
    bm=float(mass[tr_traj].mean()); bf=float(fric[tr_traj].mean())
    def crmae(ids): return {'mass_rmse':float(np.sqrt(np.mean((mass[ids]-bm)**2))),'friction_rmse':float(np.sqrt(np.mean((fric[ids]-bf)**2)))}
    payload={'stage':'M2.31','protocol':'reports/M2_31_多步历史隐藏物理方案.md','scope':'multi-step GRU history on same-size same-color 9-object mass/friction grid; train7 objects (seeds0,1,3), seen_val seed4, unseen heldout2 all seeds; controls static last state; NOT JEPA final/closed-loop','holdout_ids':HOLDOUT,'train_traj':len(tr_traj),'seen_val_traj':len(sv_traj),'unseen_traj':len(un_traj),'baseline_constant':{'mass_kg':bm,'friction':bf,'seen':crmae(sv_traj),'unseen':crmae(un_traj)},'variants':results,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,'wall',round(payload['wall_seconds_total'],1),flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
