"""M2.34: causal hidden-property readout + condition into one-step state world model.
Only history <= t is used for mass/friction estimates (no t89 future lookahead)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .reach_baseline import REPORTS_DIR, ROOT

HOLDOUT=[2,6]; EVAL_T=[0,10,20,26,44,50,58,60,65,70,80,89]


class Dyn(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,23))
    def forward(self,x): return self.net(x)


def ridge_fit_pred(F,y,tr):
    xm=F[tr].mean(0); xs=F[tr].std(0)+1e-9; A=np.c_[np.ones(len(F)),(F-xm)/xs]
    w=np.linalg.solve(A[tr].T@A[tr]+.1*np.eye(A.shape[1]),A[tr].T@y[tr]); return A@w


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_33_same_size_history_lowfric.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_34_causal_world_results.json'); ap.add_argument('--epochs',type=int,default=30); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_34_causal_world')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); oid=d['obj_id']; ts=d['target_seed']; mass=d['mass'].astype(np.float32); fric=d['friction'].astype(np.float32)
    tr=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i] in [0,1,3]]); sv=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i]==4]); un=np.array([i for i in range(len(S)) if oid[i] in HOLDOUT])
    bm=float(mass[tr].mean()); bf=float(fric[tr].mean())
    def rm(p,y): return float(np.sqrt(np.mean((p-y)**2)))
    print(f'M2.34 causal readout + world model | traj train={len(tr)} seen_val={len(sv)} unseen={len(un)} | T=90; causal features use state_t + state_0 only (no future)',flush=True)
    # ---- causal readout at each t: features [s_t,s_0] (46) ridge, train only on train trajs ----
    mhat=np.zeros((len(S),90)); fhat=np.zeros((len(S),90)); readout=[]; tlist=sorted(set(EVAL_T))
    for t in range(90):
        Ftr=np.concatenate([S[:,t,:],S[:,0,:]],1); mhat[:,t]=ridge_fit_pred(Ftr,mass,tr); fhat[:,t]=ridge_fit_pred(Ftr,fric,tr)
    mhat=np.clip(mhat,.02,.13); fhat=np.clip(fhat,.3,2.5)
    for t in EVAL_T:
        readout.append({'t':t,'mass_seen':rm(mhat[sv,t],mass[sv]),'mass_unseen':rm(mhat[un,t],mass[un]),'fric_seen':rm(fhat[sv,t],fric[sv]),'fric_unseen':rm(fhat[un,t],fric[un])})
        print(f'readout t={t:2d}: mass seen/unseen {readout[-1]["mass_seen"]:.4f}/{readout[-1]["mass_unseen"]:.4f} kg | fric {readout[-1]["fric_seen"]:.3f}/{readout[-1]["fric_unseen"]:.3f}',flush=True)
    base_r={'mass_seen':rm(np.full(len(sv),bm),mass[sv]),'mass_unseen':rm(np.full(len(un),bm),mass[un]),'fric_seen':rm(np.full(len(sv),bf),fric[sv]),'fric_unseen':rm(np.full(len(un),bf),fric[un])}
    # ---- one-step state world model: s_t,a_t -> s_{t+1} ----
    Sf=S.reshape(-1,23); Af=A.reshape(-1,5); trrow=np.repeat(tr,89)*0 if False else None
    # Build transition arrays [Ntraj,89,...]
    Xs=S[:,:-1,:]; Xa=A[:,:-1,:]; Yn=S[:,1:,:]; Mrow=np.repeat(mass[:,None],89,1); Frow=np.repeat(fric[:,None],89,1); Mh=mhat[:,:-1]; Fh=fhat[:,:-1]
    trmask=np.zeros(len(S),bool); trmask[tr]=True; svmask=np.zeros(len(S),bool); svmask[sv]=True; unmask=np.zeros(len(S),bool); unmask[un]=True
    sm=S[trmask].reshape(-1,23); am=A[trmask].reshape(-1,5); xm=torch.tensor(sm.mean(0)); xs=torch.tensor(sm.std(0))+1e-6; amean=torch.tensor(am.mean(0)); astd=torch.tensor(am.std(0))+1e-6; nm=torch.tensor(mass[tr].mean()); ns=torch.tensor(mass[tr].std()+1e-6); nf=torch.tensor(fric[tr].mean()); nfs=torch.tensor(fric[tr].std()+1e-6); ym=torch.tensor(S[trmask].reshape(-1,23).mean(0)); ys=torch.tensor(S[trmask].reshape(-1,23).std(0))+1e-6
    def flat(a, sel): return a[sel].reshape(int(np.asarray(sel).sum())*89,-1)
    x_s=torch.tensor(flat(Xs,trmask)); x_a=torch.tensor(flat(Xa,trmask)); y_n=torch.tensor(flat(Yn,trmask)); ytr=((y_n-ym)/ys).to(device)
    def make_inputs(sel, mode):
        ss=torch.tensor(flat(Xs,sel)); aa=torch.tensor(flat(Xa,sel)); base=torch.cat([(ss-xm)/xs,(aa-amean)/astd],1)
        if mode=='base': return base.to(device).float()
        if mode=='oracle': cond=torch.cat([(torch.tensor(flat(Mrow,sel))-nm)/ns,(torch.tensor(flat(Frow,sel))-nf)/nfs],1)
        else: cond=torch.cat([(torch.tensor(flat(Mh,sel))-nm)/ns,(torch.tensor(flat(Fh,sel))-nf)/nfs],1)
        return torch.cat([base,cond],1).to(device).float()
    dyn=[]; tstart=__import__('time').perf_counter()
    for mode in ['base','oracle','causal']:
        Xtr=make_inputs(trmask,mode); Xsv=make_inputs(svmask,mode); Xun=make_inputs(unmask,mode); Xtr_n=((Xtr-xm[:0].mean()*0)) # keep as already normalized
        # output target normalization; persistence baseline uses s_t normalized
        def persist(sel):
            ss=torch.tensor(flat(Xs,sel)); return float(F.mse_loss((ss-ym)/ys,((torch.tensor(flat(Yn,sel))-ym)/ys)).item())
        mrows=[]
        for seed in args.seeds:
            torch.manual_seed(seed); net=Dyn(Xtr.shape[1]).to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
            for ep in range(args.epochs):
                net.train(); perm=torch.randperm(len(Xtr),device=device); ls=[]
                for i in range(0,len(perm),256):
                    ii=perm[i:i+256]; out=net(Xtr[ii]); loss=F.mse_loss(out,ytr[ii].to(device)); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
                if seed==0 and (ep==0 or (ep+1)%10==0 or ep==args.epochs-1): print(f'dyn {mode} seed{seed} ep{ep+1}: loss={np.mean(ls):.4f}',flush=True)
            net.eval()
            with torch.no_grad():
                vs=float(F.mse_loss(net(Xsv),((torch.tensor(flat(Yn,svmask))-ym)/ys).to(device)).item()); vu=float(F.mse_loss(net(Xun),((torch.tensor(flat(Yn,unmask))-ym)/ys).to(device)).item())
            mrows.append({'seed':seed,'seen_mse_norm':vs,'unseen_mse_norm':vu})
        dyn.append({'mode':mode,'input_dim':int(Xtr.shape[1]),'seeds':mrows,'mean_seen_mse_norm':float(np.mean([r['seen_mse_norm'] for r in mrows])),'mean_unseen_mse_norm':float(np.mean([r['unseen_mse_norm'] for r in mrows])),'persistence_seen_mse_norm':persist(svmask),'persistence_unseen_mse_norm':persist(unmask)})
        print(f"dyn {mode:6s} dim={Xtr.shape[1]} seenMSE={dyn[-1]['mean_seen_mse_norm']:.5f} unseenMSE={dyn[-1]['mean_unseen_mse_norm']:.5f} persist seen/unseen={dyn[-1]['persistence_seen_mse_norm']:.5f}/{dyn[-1]['persistence_unseen_mse_norm']:.5f}",flush=True)
    payload={'stage':'M2.34','protocol':'reports/M2_34_因果读头接世界模型方案.md','scope':'causal readout (state_t+state_0 only) for mass/friction; condition into one-step state-MLP world model; compare base/oracle/causal; train7 objs seeds0,1,3; seen_val seed4; unseen holdout2; NOT visual JEPA/closedloop','baseline_constant':{'mass':bm,'fric':bf},'readout':readout,'readout_baseline':base_r,'dynamics':dyn,'wall_seconds_total':__import__('time').perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
