"""M2.40: goal-(x,y) conditioned GRU skill policy for same-table nine-object scene.
Train only on layout A (9 teacher trajectories); zero-shot evaluate on layout A and
unseen layout B (all nine objects moved). Same 4 skills / hand-coded low-level executor."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid
from .grasp_baseline import PHASES
from .reach_baseline import REPORTS_DIR, ROOT

B_POS=[(.45,.24),(.60,.27),(.76,.22),(.43,-.01),(.61,.02),(.80,-.02),(.46,-.28),(.63,-.25),(.78,-.24)]


class GoalXYGRU(nn.Module):
    def __init__(self,d=129,hidden=64):
        super().__init__(); self.gru=nn.GRU(d,hidden,batch_first=True); self.head=nn.Linear(hidden,4)
    def forward(self,x,h=None):
        out,h=self.gru(x,h); return self.head(out),h


def eval_layout(net,sm,ss,gm,gs,device,positions,title):
    m,d,targets=build_scene(title,positions=positions); names=['approach','descend','close','lift']; runs=[]
    for oi,t in enumerate(targets):
        set_home(m,d); cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'grid_{oi}'); z0=float(d.xpos[cube][2]); goal=((np.array([t[0],t[1]])-gm)/gs).astype(np.float32); hidden=None; seq=[]; cs=controls(t)
        for step in range(90):
            s=np.concatenate([d.qpos,d.qvel]).astype(np.float32); inp=torch.tensor(np.concatenate([(s-sm)/ss,goal])).float().view(1,1,-1).to(device)
            with torch.no_grad(): logits,hidden=net(inp,hidden); skill=int(logits[0,-1].argmax())
            seq.append(skill); d.ctrl[:]=cs[names[skill]]
            for _ in range(25): mujoco.mj_step(m,d)
            if step>5 and float(d.xpos[cube][2]-z0)>=.08 and contacts_to_grid(m,d,oi)>=1: break
        gain=float(d.xpos[cube][2]-z0)*1000; con=contacts_to_grid(m,d,oi); runs.append({'success':bool(gain>=50 and con>=1),'gain_mm':gain,'contacts':con,'steps':len(seq),'seq':seq})
    return runs


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_37_same_scene_teacher.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_40_goalxy_policy_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_40_goalxy_policy'); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--closed-loop',action='store_true')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); K=d['skills'].astype(np.int64); N,T,D=S.shape
    _m,_d,tA=build_scene(); posA=np.array([[t[0],t[1]] for t in tA],dtype=np.float32); gm=posA.mean(0); gs=posA.std(0)+1e-6
    sm=S.reshape(-1,D).mean(0); ss=S.reshape(-1,D).std(0)+1e-6; goals=((posA-gm)/gs)[:,None,:].repeat(T,1)
    X=torch.tensor(np.concatenate([(S-sm)/ss,goals],2)).float().to(device); Y=torch.tensor(K).long().to(device)
    counts=torch.bincount(Y.reshape(-1),minlength=4).float(); w=(Y.numel()/(4*counts.clamp(min=1))).to(device)
    print(f'M2.40 goal-(x,y) policy | state{D}+goalxy2, layoutA train, layoutB zero-shot | no goal id/time/phase',flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); net=GoalXYGRU().to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); logits,_=net(X); loss=F.cross_entropy(logits.reshape(-1,4),Y.reshape(-1),weight=w); opt.zero_grad(); loss.backward(); opt.step()
            if ep==0 or (ep+1)%25==0 or ep==args.epochs-1: print(f'goalxy seed {seed} epoch {ep+1:03d}/{args.epochs}: loss={float(loss):.4f}',flush=True)
        net.eval();
        with torch.no_grad(): pr,_=net(X); off=float((pr.argmax(-1)==Y).float().mean())
        ck=args.ckpt_dir/f'm2_40_goalxy_policy_seed{seed}.pt'; torch.save({'policy':net.state_dict(),'sm':sm,'ss':ss,'gm':gm,'gs':gs},ck)
        row={'seed':seed,'offline_acc_layoutA':off,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')}
        print(f'seed {seed} offline acc layoutA={off:.3f}',flush=True)
        if args.closed_loop:
            runsA=eval_layout(net,sm,ss,gm,gs,device,None,'M2.40 goalxy layoutA'); runsB=eval_layout(net,sm,ss,gm,gs,device,B_POS,'M2.40 goalxy layoutB unseen')
            okA=sum(r['success'] for r in runsA); okB=sum(r['success'] for r in runsB)
            row.update({'closedloop_layoutA':f'{okA}/9','closedloop_layoutB_unseen':f'{okB}/9','gains_A':[round(r['gain_mm'],1) for r in runsA],'gains_B':[round(r['gain_mm'],1) for r in runsB],'steps_A':[r['steps'] for r in runsA],'steps_B':[r['steps'] for r in runsB]})
            print(f'seed {seed} LAYOUT A closedloop {okA}/9 gains {[round(r["gain_mm"],1) for r in runsA]} | LAYOUT B unseen closedloop {okB}/9 gains {[round(r["gain_mm"],1) for r in runsB]}',flush=True)
        rows.append(row)
    payload={'stage':'M2.40','protocol':'reports/M2_40_目标坐标条件与摆放泛化方案.md','scope':'goal-(x,y) conditioned GRU skill policy; train layoutA 9 teacher trajectories; zero-shot layoutB (objects moved); goal coordinates given, low-level executor hand-coded; BC, not visual/RL/full autonomy','layoutB_positions':[list(p) for p in B_POS],'seeds':args.seeds,'epochs':args.epochs,'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
