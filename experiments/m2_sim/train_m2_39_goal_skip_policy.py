"""M2.39: continuous 5D actuator policy with direct goal-embedding skip.
Goal one-hot -> linear 5D action prior; GRU hidden -> phase-dependent correction.
Designed to fix M2.38 first-frame q1/q2 error. No hand-coded IK/skills."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .train_m2_38_continuous_policy import eval_target
from .reach_baseline import REPORTS_DIR, ROOT


class GoalSkipGRU(nn.Module):
    def __init__(self,d=136,hidden=64):
        super().__init__(); self.gru=nn.GRU(d,hidden,batch_first=True); self.head=nn.Linear(hidden,5); self.goal_head=nn.Linear(9,5)
    def forward(self,x,h=None):
        out,h=self.gru(x,h); return self.head(out)+self.goal_head(x[:,:,-9:]),h


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_37_same_scene_teacher.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_39_goal_skip_policy_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_39_goal_skip_policy'); ap.add_argument('--epochs',type=int,default=300); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--closed-loop',action='store_true')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); N,T,D=S.shape
    sm=S.reshape(-1,D).mean(0); ss=S.reshape(-1,D).std(0)+1e-6; am=A.reshape(-1,5).mean(0); ast=A.reshape(-1,5).std(0)+1e-6; am_t=torch.tensor(am).float().to(device); ast_t=torch.tensor(ast).float().to(device); A_t=torch.tensor(A).float().to(device)
    goals=np.eye(9,dtype=np.float32)[:,None,:].repeat(T,1); X=torch.tensor(np.concatenate([(S-sm)/ss,goals],2)).float().to(device); Y=torch.tensor((A-am)/ast).float().to(device)
    print(f'M2.39 goal-skip continuous policy | tasks={N} T={T} state={D}+goal9 -> 5D actions; goal_head skip + GRU correction; no IK/skill/close executor',flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); net=GoalSkipGRU().to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); pr,_=net(X); loss=F.mse_loss(pr,Y); opt.zero_grad(); loss.backward(); opt.step()
            if ep==0 or (ep+1)%50==0 or ep==args.epochs-1: print(f'goal_skip seed {seed} epoch {ep+1:03d}/{args.epochs}: mse={float(loss.detach()):.5f}',flush=True)
        net.eval()
        with torch.no_grad(): pr,_=net(X); mse_norm=float(F.mse_loss(pr,Y)); mse_raw=float(F.mse_loss(pr*ast_t+am_t,A_t))
        ck=args.ckpt_dir/f'm2_39_goal_skip_policy_seed{seed}.pt'; torch.save({'policy':net.state_dict(),'sm':sm,'ss':ss,'am':am,'ast':ast},ck)
        row={'seed':seed,'offline_mse_norm':mse_norm,'offline_mse_raw':mse_raw,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')}
        print(f'seed {seed} offline mse_norm={mse_norm:.5f} mse_raw={mse_raw:.6f}',flush=True)
        if args.closed_loop:
            runs=[eval_target(net,sm,ss,am,ast,oi,device) for oi in range(9)]; ok=sum(r['success'] for r in runs)
            row.update({'closedloop_success':f'{ok}/9','gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs],'contacts':[r['contacts'] for r in runs]})
            print(f'seed {seed} CLOSEDLOOP success {ok}/9 gains {[round(r["gain_mm"],1) for r in runs]} steps {[r["steps"] for r in runs]}',flush=True)
        rows.append(row)
    payload={'stage':'M2.39','protocol':'reports/M2_39_goal_skip连续策略方案.md','scope':'goal-skip continuous 5D actuator policy, same-table nine-object scene, state127+goal one-hot, no hand-coded IK/close/skill; goal given; BC teacher; not visual/RL/full autonomy','seeds':args.seeds,'epochs':args.epochs,'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
