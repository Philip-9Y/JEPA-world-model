"""M2.38: continuous-control GRU policy in same-table nine-object scene.
State127 + goal one-hot9 -> directly outputs 5D actuator targets (no IK/close/skill executor)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from scripts.lift_nine_same_scene import build_scene, set_home, contacts_to_grid
from .grasp_baseline import PHASES
from .reach_baseline import REPORTS_DIR, ROOT


class ContGRU(nn.Module):
    def __init__(self,d=136,hidden=64,out=5):
        super().__init__(); self.gru=nn.GRU(d,hidden,batch_first=True); self.head=nn.Linear(hidden,out)
    def forward(self,x,h=None):
        out,h=self.gru(x,h); return self.head(out),h


def eval_target(model,sm,ss,am,ast,obj,device):
    m,d,_=build_scene(); set_home(m,d); cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'grid_{obj}'); z0=float(d.xpos[cube][2]); hidden=None; seq=[]; goal=np.zeros(9,dtype=np.float32); goal[obj]=1
    for t in range(90):
        s=np.concatenate([d.qpos,d.qvel]).astype(np.float32); inp=torch.tensor(np.concatenate([(s-sm)/ss,goal])).float().view(1,1,-1).to(device)
        with torch.no_grad(): out,hidden=model(inp,hidden); act=out[0,-1].cpu().numpy()*ast+am
        seq.append(act.astype(float).tolist()); d.ctrl[:]=act
        for _ in range(25): mujoco.mj_step(m,d)
        if t>5 and float(d.xpos[cube][2]-z0)>=.08 and contacts_to_grid(m,d,obj)>=1: break
    gain=float(d.xpos[cube][2]-z0)*1000; con=contacts_to_grid(m,d,obj)
    return {'success':bool(gain>=50 and con>=1),'gain_mm':gain,'contacts':con,'steps':len(seq),'actions':seq}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_37_same_scene_teacher.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_38_continuous_policy_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_38_continuous_policy'); ap.add_argument('--epochs',type=int,default=80); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--closed-loop',action='store_true')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); N,T,D=S.shape
    sm=S.reshape(-1,D).mean(0); ss=S.reshape(-1,D).std(0)+1e-6; am=A.reshape(-1,5).mean(0); ast=A.reshape(-1,5).std(0)+1e-6
    am_t=torch.tensor(am).float().to(device); ast_t=torch.tensor(ast).float().to(device); A_t=torch.tensor(A).float().to(device)
    goals=np.eye(9,dtype=np.float32)[:,None,:].repeat(T,1); X=torch.tensor(np.concatenate([(S-sm)/ss,goals],2)).float().to(device); Y=torch.tensor((A-am)/ast).float().to(device)
    print(f'M2.38 continuous policy | tasks={N} T={T} state={D}+goal9 -> 5D actions; NO IK/skill/close executor; time/phase not input',flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); net=ContGRU().to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); logits,_=net(X); loss=F.mse_loss(logits,Y); opt.zero_grad(); loss.backward(); opt.step()
            if ep==0 or (ep+1)%20==0 or ep==args.epochs-1: print(f'continuous_policy seed {seed} epoch {ep+1:02d}/{args.epochs}: mse={float(loss.detach()):.5f}',flush=True)
        net.eval()
        with torch.no_grad(): pr,_=net(X); mse_norm=float(F.mse_loss(pr,Y)); mse_raw=float(F.mse_loss(pr*ast_t+am_t, A_t))
        ck=args.ckpt_dir/f'm2_38_continuous_policy_seed{seed}.pt'; torch.save({'policy':net.state_dict(),'sm':sm,'ss':ss,'am':am,'ast':ast},ck)
        row={'seed':seed,'offline_mse_norm':mse_norm,'offline_mse_raw':mse_raw,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')}
        print(f'seed {seed} offline mse_norm={mse_norm:.5f} mse_raw={mse_raw:.6f}',flush=True)
        if args.closed_loop:
            runs=[eval_target(net,sm,ss,am,ast,oi,device) for oi in range(9)]; ok=sum(r['success'] for r in runs)
            row.update({'closedloop_success':f'{ok}/9','gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs],'contacts':[r['contacts'] for r in runs],'closed_per_target':[{k:v for k,v in r.items() if k!='actions'} for r in runs]})
            print(f'seed {seed} same-scene 9-target CLOSEDLOOP success {ok}/9 gains {[round(r["gain_mm"],1) for r in runs]} steps {[r["steps"] for r in runs]}',flush=True)
        rows.append(row)
    payload={'stage':'M2.38','protocol':'reports/M2_38_连续控制同场景策略方案.md','scope':'continuous 5D actuator policy from state127+goal one-hot in same-table nine-object scene; no IK/skill/close executor; goal target given; BC teacher; not visual/RL/full autonomy','seeds':args.seeds,'epochs':args.epochs,'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
