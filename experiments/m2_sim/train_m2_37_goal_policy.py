"""M2.37: goal-conditioned GRU skill policy for the SAME-TABLE nine-object scene.
Input: full 127-D scene state + one-hot goal object id. Output: 4 skills.
No time/phase input. low-level IK/close executor hand-coded (as M2.36)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid
from .grasp_baseline import LIFT_HIGH, FINGER_OPEN, _set_arm_pose
from .reach_baseline import REPORTS_DIR, ROOT


class GoalGRU(nn.Module):
    def __init__(self,d=136,hidden=64):
        super().__init__(); self.gru=nn.GRU(d,hidden,batch_first=True); self.head=nn.Linear(hidden,4)
    def forward(self,x,h=None):
        out,h=self.gru(x,h); return self.head(out),h


def eval_target(model,sm,ss,obj,device,targets):
    m,d,_=build_scene(); set_home(m,d); cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'grid_{obj}'); z0=float(d.xpos[cube][2]); h=None; seq=[]
    goal=np.zeros(9,dtype=np.float32); goal[obj]=1
    cs=controls(targets[obj])
    for t in range(90):
        s=np.concatenate([d.qpos,d.qvel]).astype(np.float32); x=np.concatenate([(s-sm)/ss,goal]); inp=torch.tensor(x).float().view(1,1,-1).to(device)
        with torch.no_grad(): logits,h=model(inp,h); skill=int(logits[0,-1].argmax())
        seq.append(skill); d.ctrl[:]=cs[['approach','descend','close','lift'][skill]]
        for _ in range(25): mujoco.mj_step(m,d)
        if t>5 and float(d.xpos[cube][2]-z0)>=.08 and contacts_to_grid(m,d,obj)>=1: break
    gain=float(d.xpos[cube][2]-z0)*1000; con=contacts_to_grid(m,d,obj)
    return {'success':bool(gain>=50 and con>=1),'gain_mm':gain,'contacts':con,'steps':len(seq),'seq':seq}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_37_same_scene_teacher.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_37_goal_policy_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_37_goal_policy'); ap.add_argument('--epochs',type=int,default=80); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--closed-loop',action='store_true')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); K=d['skills'].astype(np.int64); N,T,D=S.shape; print(f'M2.37 goal-conditioned same-scene policy | tasks={N} T={T} state_dim={D} + goal9 | no time/phase input',flush=True)
    sm=S.reshape(-1,D).mean(0); ss=S.reshape(-1,D).std(0)+1e-6; goals=np.eye(9,dtype=np.float32)[:,None,:].repeat(T,1); X=torch.tensor(np.concatenate([(S-sm)/ss,goals],2)).float().to(device); Y=torch.tensor(K).long().to(device)
    counts=torch.bincount(Y.reshape(-1),minlength=4).float(); w=(Y.numel()/(4*counts.clamp(min=1))).to(device)
    _m2,_d2,targets=build_scene(); rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); net=GoalGRU().to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); logits,_=net(X); loss=F.cross_entropy(logits.reshape(-1,4),Y.reshape(-1),weight=w); opt.zero_grad(); loss.backward(); opt.step()
            if ep==0 or (ep+1)%20==0 or ep==args.epochs-1: print(f'goal_policy seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={float(loss):.4f}',flush=True)
        net.eval()
        with torch.no_grad(): pr,_=net(X); off=float((pr.argmax(-1)==Y).float().mean())
        ck=args.ckpt_dir/f'm2_37_goal_policy_seed{seed}.pt'; torch.save({'policy':net.state_dict(),'sm':sm,'ss':ss},ck)
        row={'seed':seed,'offline_acc':off,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')}
        print(f'seed {seed} offline acc={off:.3f}',flush=True)
        if args.closed_loop:
            runs=[eval_target(net,sm,ss,i,device,targets) for i in range(9)]; ok=sum(r['success'] for r in runs)
            row.update({'closedloop_success':f'{ok}/9','gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs],'seq_first15':[r['seq'][:15] for r in runs],'closed_per_target':[{k:v for k,v in r.items() if k!='seq'} for r in runs]})
            print(f'seed {seed} same-scene 9-target CLOSEDLOOP success {ok}/9 gains {[round(r["gain_mm"],1) for r in runs]} steps {[r["steps"] for r in runs]}',flush=True)
            for i,r in enumerate(runs): print(' target',i,'success',r['success'],'gain',round(r['gain_mm'],1),'contacts',r['contacts'],'seq',r['seq'][:20],flush=True)
        rows.append(row)
    payload={'stage':'M2.37','protocol':'reports/M2_37_同场景目标条件策略方案.md','scope':'goal-conditioned GRU skill policy in same-table nine-object scene (127-D state + goal one-hot); low-level executor hand-coded; goal target selection given, not learned; not visual/RL/full autonomy','seeds':args.seeds,'epochs':args.epochs,'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
