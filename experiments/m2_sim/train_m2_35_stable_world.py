"""M2.35: structured causal readout -> conditional state world model, 5 seeds x 60 epochs.
Mass readout uses cube z + lift sag (+diff from initial); friction readout uses state at t=10
(only for t>=10; before that no friction observation, use train mean)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .reach_baseline import REPORTS_DIR, ROOT

HOLDOUT=[2,6]


class Dyn(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,23))
    def forward(self,x): return self.net(x)


def rridge(F,y,tr,lam=.1):
    xm=F[tr].mean(0); xs=F[tr].std(0)+1e-9; A=np.c_[np.ones(len(F)),(F-xm)/xs]
    w=np.linalg.solve(A[tr].T@A[tr]+lam*np.eye(A.shape[1]),A[tr].T@y[tr]); return A@w


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_33_same_size_history_lowfric.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_35_stable_world_results.json'); ap.add_argument('--epochs',type=int,default=60); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4]); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_35_stable_world')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); oid=d['obj_id']; ts=d['target_seed']; mass=d['mass'].astype(np.float32); fric=d['friction'].astype(np.float32)
    tr=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i] in [0,1,3]]); sv=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i]==4]); un=np.array([i for i in range(len(S)) if oid[i] in HOLDOUT])
    bm=float(mass[tr].mean()); bf=float(fric[tr].mean())
    # ---- structured causal readouts ----
    mh=np.zeros((len(S),90)); fh=np.full((len(S),90),bf,dtype=np.float64)
    for t in range(90):
        Fm=np.stack([S[:,t,2],S[:,t,9],S[:,t,2]-S[:,0,2],S[:,t,9]-S[:,0,9]],1); mh[:,t]=rridge(Fm,mass,tr)
    f10=rridge(S[:,10,:],fric,tr)  # friction observed after settle; use for t>=10, causal
    fh[:,10:]=np.clip(f10,.3,2.5)[:,None]; mh=np.clip(mh,.02,.13)
    readout=[]
    for t in [0,10,26,44,50,58,60,65,70,80,89]:
        readout.append({'t':t,'mass_seen':float(np.sqrt(((mh[sv,t]-mass[sv])**2).mean())),'mass_unseen':float(np.sqrt(((mh[un,t]-mass[un])**2).mean())),'fric_seen':float(np.sqrt(((fh[sv,t]-fric[sv])**2).mean())),'fric_unseen':float(np.sqrt(((fh[un,t]-fric[un])**2).mean()))})
        print('readout t=%2d mass %.4f/%.4f fric %.4f/%.4f'%(t,readout[-1]['mass_seen'],readout[-1]['mass_unseen'],readout[-1]['fric_seen'],readout[-1]['fric_unseen']),flush=True)
    print(f'readout baselines: mass {bm:.4f}/{bm:.4f} fric {bf:.4f}/{bf:.4f}; note t<10 uses mean friction (no observation yet)',flush=True)
    # ---- world model s_t,a_t -> s_{t+1} ----
    Xs=S[:,:-1,:].astype(np.float64); Xa=A[:,:-1,:].astype(np.float64); Yn=S[:,1:,:].astype(np.float64)
    Mh=mh[:,:-1]; Fh=fh[:,:-1]; Mtrue=np.repeat(mass[:,None],89,1); Ftrue=np.repeat(fric[:,None],89,1)
    trmask=np.zeros(len(S),bool); trmask[tr]=True; svmask=np.zeros(len(S),bool); svmask[sv]=True; unmask=np.zeros(len(S),bool); unmask[un]=True
    def flat(a,sel): return a[sel].reshape(int(np.asarray(sel).sum())*89,-1)
    sm=flat(Xs,trmask); aa0=flat(Xa,trmask); ym=sm.mean(0); ys=sm.std(0)+1e-6; am=aa0.mean(0); ast=aa0.std(0)+1e-6; nm=mass[tr].mean(); ns=mass[tr].std()+1e-6; nf=fric[tr].mean(); nfs=fric[tr].std()+1e-6
    ym_t=torch.tensor(ym); ys_t=torch.tensor(ys); xm_t=torch.tensor(sm.mean(0)); xs_t=torch.tensor(sm.std(0)+1e-6); am_t=torch.tensor(am); ast_t=torch.tensor(ast); nm_t=torch.tensor(nm); ns_t=torch.tensor(ns); nf_t=torch.tensor(nf); nfs_t=torch.tensor(nfs)
    Xtr0=torch.tensor(np.concatenate([(flat(Xs,trmask)-xm_t.numpy())/xs_t.numpy(),(flat(Xa,trmask)-am_t.numpy())/ast_t.numpy()],1)).float().to(device)
    Ytr=torch.tensor((flat(Yn,trmask)-ym)/ys).float().to(device)
    def base_inputs(sel):
        return torch.tensor(np.concatenate([(flat(Xs,sel)-xm_t.numpy())/xs_t.numpy(),(flat(Xa,sel)-am_t.numpy())/ast_t.numpy()],1)).float().to(device)
    def cond_inputs(sel,kind):
        if kind=='oracle': c=np.concatenate([flat(Mtrue,sel),flat(Ftrue,sel)],1)
        else: c=np.concatenate([flat(Mh,sel),flat(Fh,sel)],1)
        c=(c-np.array([nm,nf]))/(np.array([ns,nfs])); c=torch.tensor(c).float().to(device); return torch.cat([base_inputs(sel),c],1)
    Xsv0=base_inputs(svmask); Xun0=base_inputs(unmask); Ysv=((torch.tensor(flat(Yn,svmask))-ym_t)/ys_t).float().to(device); Yun=((torch.tensor(flat(Yn,unmask))-ym_t)/ys_t).float().to(device)
    pers_s=float(F.mse_loss(((torch.tensor(flat(Xs,svmask))-ym_t)/ys_t).to(device),Ysv).item()); pers_u=float(F.mse_loss(((torch.tensor(flat(Xs,unmask))-ym_t)/ys_t).to(device),Yun).item())
    dres=[]; tstart=time.perf_counter()
    for mode in ['base','oracle','structured_causal']:
        Xtr=base_inputs(trmask) if mode=='base' else cond_inputs(trmask,mode); Xsv=base_inputs(svmask) if mode=='base' else cond_inputs(svmask,mode); Xun=base_inputs(unmask) if mode=='base' else cond_inputs(unmask,mode)
        mrows=[]
        for seed in args.seeds:
            torch.manual_seed(seed); net=Dyn(Xtr.shape[1]).to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
            for ep in range(args.epochs):
                net.train(); perm=torch.randperm(len(Xtr),device=device); ls=[]
                for i in range(0,len(perm),256):
                    ii=perm[i:i+256]; loss=F.mse_loss(net(Xtr[ii]),Ytr[ii]); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
                if seed==0 and (ep==0 or (ep+1)%20==0 or ep==args.epochs-1): print(f'{mode} seed0 ep{ep+1}: {np.mean(ls):.4f}',flush=True)
            net.eval()
            with torch.no_grad(): vs=float(F.mse_loss(net(Xsv),Ysv).item()); vu=float(F.mse_loss(net(Xun),Yun).item())
            mrows.append({'seed':seed,'seen_mse_norm':vs,'unseen_mse_norm':vu})
        dres.append({'mode':mode,'input_dim':int(Xtr.shape[1]),'seeds':mrows,'mean_seen':float(np.mean([r['seen_mse_norm'] for r in mrows])),'mean_unseen':float(np.mean([r['unseen_mse_norm'] for r in mrows])),'wins_seen_vs_base':None})
        print(f"{mode:18s} seen {dres[-1]['mean_seen']:.5f} unseen {dres[-1]['mean_unseen']:.5f} | seeds seen {[round(r['seen_mse_norm'],4) for r in mrows]} unseen {[round(r['unseen_mse_norm'],4) for r in mrows]}",flush=True)
    base=dres[0]; base_s={r['seed']:r['seen_mse_norm'] for r in base['seeds']}; base_u={r['seed']:r['unseen_mse_norm'] for r in base['seeds']}
    for x in dres[1:]:
        x['wins_seen_vs_base']=[{'seed':r['seed'],'improved':r['seen_mse_norm']<base_s[r['seed']]} for r in x['seeds']]
        x['wins_unseen_vs_base']=[{'seed':r['seed'],'improved':r['unseen_mse_norm']<base_u[r['seed']]} for r in x['seeds']]
        print(mode,x['mode'],'wins seen',sum(w['improved'] for w in x['wins_seen_vs_base']),'/',len(x['seeds']),'wins unseen',sum(w['improved'] for w in x['wins_unseen_vs_base']),'/',len(x['seeds']),flush=True)
    payload={'stage':'M2.35','protocol':'reports/M2_35_结构化因果条件世界模型方案.md','scope':'structured causal readout (mass=cube z+lift sag; friction=state t10) into state-MLP one-step world model; 5 seeds x60ep; train7 objs seeds0,1,3; seen_val seed4; unseen holdout2; NOT visual JEPA/closed-loop','baseline_constant':{'mass':bm,'fric':bf},'readout':readout,'persistence':{'seen':pers_s,'unseen':pers_u},'dynamics':dres,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
