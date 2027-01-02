"""M2.42: action-conditioned world model on multi-layout nine-object same-scene trajectories.
Train layouts A,B,C; zero-shot predict layout D transitions. s127+a5 -> s'127."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .reach_baseline import REPORTS_DIR, ROOT


class World(nn.Module):
    def __init__(self,d=132,h=256):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,127))
    def forward(self,x): return self.net(x)


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_41_multilayout_teacher.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_42_multilayout_world_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_42_multilayout_world'); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); lnames=[str(x) for x in d['layout_names']]
    trL=[lnames.index(x) for x in ['A','B','C'] if x in lnames]; teL=[lnames.index('D')] if 'D' in lnames else []
    Str=S[trL]; Atr=A[trL]; Ste=S[teL]; Ate=A[teL]
    # transitions per trajectory
    Xtr_s=Str[:,:,:-1,:].reshape(-1,127); Xtr_a=Atr[:,:,:-1,:].reshape(-1,5); Ytr=Str[:,:,1:,:].reshape(-1,127)
    Xte_s=Ste[:,:,:-1,:].reshape(-1,127); Xte_a=Ate[:,:,:-1,:].reshape(-1,5); Yte=Ste[:,:,1:,:].reshape(-1,127)
    sm=Xtr_s.mean(0); ss=Xtr_s.std(0)+1e-6; am=Xtr_a.mean(0); ast=Xtr_a.std(0)+1e-6
    def norm(s,a): return ((s-sm)/ss,(a-am)/ast)
    s0s,s0a=norm(Xtr_s,Xtr_a); s1s,s1a=norm(Xte_s,Xte_a); sns=(Ytr-sm)/ss; sna=(Yte-sm)/ss
    dtr=(sns-s0s); dte=(sna-s1s)
    Xtr=np.concatenate([s0s,s0a],1); Xte=np.concatenate([s1s,s1a],1)
    Xtr_t=torch.tensor(Xtr).float().to(device); dtr_t=torch.tensor(dtr).float().to(device); Xte_t=torch.tensor(Xte).float().to(device); s1s_t=torch.tensor(s1s).float().to(device); sna_t=torch.tensor(sna).float().to(device); dte_t=torch.tensor(dte).float().to(device)
    pers_tr=float(F.mse_loss(torch.tensor(s0s),torch.tensor(sns)).item()); pers_te=float(F.mse_loss(torch.tensor(s1s),torch.tensor(sna)).item())
    print(f'M2.42 world model | train transitions={len(Xtr)} (A/B/C) | unseen layout transitions={len(Xte)} (D) | s127+a5 -> delta s127',flush=True); print(f'persistence normalized MSE train={pers_tr:.5f} unseenD={pers_te:.5f}',flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); net=World().to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); perm=torch.randperm(len(Xtr_t),device=device); losses=[]
            for i in range(0,len(perm),256):
                ii=perm[i:i+256]; pred=net(Xtr_t[ii]); loss=F.mse_loss(pred,dtr_t[ii]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            if ep==0 or (ep+1)%25==0 or ep==args.epochs-1: print(f'world seed {seed} ep{ep+1:03d}: loss={np.mean(losses):.5f}',flush=True)
        net.eval()
        with torch.no_grad():
            pred_tr=net(Xtr_t); mse_tr=float(F.mse_loss(pred_tr,dtr_t).item())
            pred_te=net(Xte_t); mse_te=float(F.mse_loss(pred_te,dte_t).item())
            # action-shuffled ablation on D
            perm=torch.randperm(len(Xte_t),device=device); Xsh=Xte_t.clone(); Xsh[:,127:]=Xte_t[perm,127:]; mse_sh=float(F.mse_loss(net(Xsh),dte_t).item())
        ck=args.ckpt_dir/f'm2_42_multilayout_world_seed{seed}.pt'; torch.save({'model':net.state_dict(),'sm':sm,'ss':ss,'am':am,'ast':ast},ck)
        rows.append({'seed':seed,'train_delta_mse':mse_tr,'unseenD_delta_mse':mse_te,'unseenD_action_shuffled_mse':mse_sh,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')})
        print(f'seed {seed}: trainDeltaMSE {mse_tr:.5f} | unseenD {mse_te:.5f} | action-shuffled {mse_sh:.5f} | persistence unseenD {pers_te:.5f}',flush=True)
    payload={'stage':'M2.42','protocol':'reports/M2_42_多布局动作条件世界模型方案.md','scope':'MLP action-conditioned one-step world model on multi-layout nine-object trajectories; train A/B/C, unseen D; delta-state prediction; not planning yet; not visual','baseline_persistence':{'train':pers_tr,'unseenD':pers_te},'seeds':args.seeds,'epochs':args.epochs,'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
