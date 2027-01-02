"""M2.43: world-model-based planning (goal-conditioned value + learned action-conditioned dynamics).
At each decision: for each of 4 skills, use M2.42 world model to predict next state;
score predicted next state with goal-conditioned value net; execute best skill in real MuJoCo.
Train dynamics+value on layouts A/B/C; test zero-shot on layout D."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from .train_m2_42_multilayout_world import World
from .m2_41_layouts import LAYOUTS
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid
from .reach_baseline import REPORTS_DIR, ROOT


class Value(nn.Module):
    def __init__(self,d=129,h=256):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1))
    def forward(self,x): return self.net(x)


def plan_eval(s,sm,ss,am,ast,gm,gs,wm,val,positions,device,obj):
    """Greedy 1-step lookahead with world model + value; returns closed-loop result."""
    m,d,targets=build_scene('M2.43 planning',positions=positions); set_home(m,d); cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'grid_{obj}'); z0=float(d.xpos[cube][2]); t=targets[obj]; goal=((np.array([t[0],t[1]])-gm)/gs).astype(np.float32); cs=controls(t); names=['approach','descend','close','lift']; seq=[]
    for step in range(90):
        state=np.concatenate([d.qpos,d.qvel]).astype(np.float32); sn=(state-sm)/ss
        # evaluate 4 candidate skills using world model's predicted next normalized state + value
        cand=[]
        for k in range(4):
            an=(np.asarray(cs[names[k]],dtype=np.float32)-am)/ast
            xin=np.concatenate([sn,an]).astype(np.float32)[None]
            with torch.no_grad(): pred=wm(torch.tensor(xin).to(device)).cpu().numpy()[0]  # delta
            snext=sn+pred; v=val(torch.tensor(np.concatenate([snext,goal]).astype(np.float32)[None]).to(device)).item()
            cand.append((v,k))
        cand.sort(); skill=cand[0][1]; seq.append(skill); d.ctrl[:]=cs[names[skill]]
        for _ in range(25): mujoco.mj_step(m,d)
        if step>5 and float(d.xpos[cube][2]-z0)>=.08 and contacts_to_grid(m,d,obj)>=1: break
    gain=float(d.xpos[cube][2]-z0)*1000; con=contacts_to_grid(m,d,obj); return {'success':bool(gain>=50 and con>=1),'gain_mm':gain,'contacts':con,'steps':len(seq),'seq':seq}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_41_multilayout_teacher.npz'); ap.add_argument('--world',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_42_multilayout_world/m2_42_multilayout_world_seed0.pt'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_43_world_planning_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_43_world_planning'); ap.add_argument('--epochs',type=int,default=120); ap.add_argument('--seed',type=int,default=0)
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); P=d['positions'].astype(np.float32); lnames=[str(x) for x in d['layout_names']]; trL=[lnames.index(x) for x in ['A','B','C']]; teL=lnames.index('D')
    wck=torch.load(args.world,map_location='cpu',weights_only=False); wm=World().to(device); wm.load_state_dict(wck['model']); wm.eval(); wsm=wck['sm']; wss=wck['ss']; wam=wck['am']; wast=wck['ast']
    # value training data from A/B/C teacher trajectories (remaining decisions /90)
    sm=S[trL].reshape(-1,127).mean(0); ss=S[trL].reshape(-1,127).std(0)+1e-6; gmp=P[trL].reshape(-1,2).mean(0); gsp=P[trL].reshape(-1,2).std(0)+1e-6
    Xs=[]; Ys=[]; Gs=[]
    for li in trL:
        for oi in range(9):
            for t in range(90):
                Xs.append(S[li,oi,t]); Gs.append((P[li,oi]-gmp)/gsp); Ys.append((89-t)/89)
    Xv=torch.tensor(np.concatenate([(np.asarray(Xs)-sm)/ss,np.asarray(Gs)],1)).float().to(device); Yv=torch.tensor(np.asarray(Ys)[:,None]).float().to(device)
    torch.manual_seed(args.seed); val=Value().to(device); opt=torch.optim.Adam(val.parameters(),lr=1e-3,weight_decay=1e-4)
    for ep in range(args.epochs):
        val.train(); perm=torch.randperm(len(Xv),device=device); ls=[]
        for i in range(0,len(perm),256):
            ii=perm[i:i+256]; loss=F.mse_loss(val(Xv[ii]),Yv[ii]); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
        if ep==0 or (ep+1)%30==0 or ep==args.epochs-1: print(f'value seed {args.seed} ep{ep+1}: {np.mean(ls):.5f}',flush=True)
    val.eval(); vck=args.ckpt_dir/f'm2_43_value_seed{args.seed}.pt'; torch.save({'value':val.state_dict(),'sm':sm,'ss':ss,'gm':gmp,'gs':gsp},vck)
    print('value training samples',len(Xv),flush=True)
    # planning eval A/B/C/D
    out={}; tstart=time.perf_counter()
    for lname in ['A','B','C','D']:
        runs=[plan_eval(None,sm,ss,wam,wast,gmp,gsp,wm,val,LAYOUTS[lname],device,oi) for oi in range(9)]; ok=sum(r['success'] for r in runs); out[lname]={'success':f'{ok}/9','gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs]}; print(f'PLAN layout {lname}: {ok}/9 gains {[round(r["gain_mm"],1) for r in runs]} steps {[r["steps"] for r in runs]}',flush=True)
    payload={'stage':'M2.43','protocol':'reports/M2_43_世界模型规划方案.md','scope':'goal-conditioned value + learned M2.42 dynamics; greedy 1-step lookahead over 4 skills; train A/B/C, zero-shot planning D; hand-coded low-level executor; not RL/visual/real robot','world_checkpoint':str(args.world),'seed':args.seed,'epochs':args.epochs,'planning':out,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
