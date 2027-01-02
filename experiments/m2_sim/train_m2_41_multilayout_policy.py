"""M2.41: train goal-(x,y) GRU skill policy on layouts A,B,C; zero-shot evaluate unseen D."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid
from .reach_baseline import REPORTS_DIR, ROOT


class GoalXYGRU(nn.Module):
    def __init__(self,d=129,hidden=64):
        super().__init__(); self.gru=nn.GRU(d,hidden,batch_first=True); self.head=nn.Linear(hidden,4)
    def forward(self,x,h=None):
        out,h=self.gru(x,h); return self.head(out),h


def eval_layout(net,sm,ss,gm,gs,device,positions):
    m,d,targets=build_scene('M2.41 eval',positions=positions); names=['approach','descend','close','lift']; runs=[]
    for oi,t in enumerate(targets):
        set_home(m,d); cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'grid_{oi}'); z0=float(d.xpos[cube][2]); goal=((np.array([t[0],t[1]])-gm)/gs).astype(np.float32); hidden=None; seq=[]; cs=controls(t)
        for step in range(90):
            s=np.concatenate([d.qpos,d.qvel]).astype(np.float32); inp=torch.tensor(np.concatenate([(s-sm)/ss,goal])).float().view(1,1,-1).to(device)
            with torch.no_grad(): logits,hidden=net(inp,hidden); skill=int(logits[0,-1].argmax())
            seq.append(skill); d.ctrl[:]=cs[names[skill]]
            for _ in range(25): mujoco.mj_step(m,d)
            if step>5 and float(d.xpos[cube][2]-z0)>=.08 and contacts_to_grid(m,d,oi)>=1: break
        gain=float(d.xpos[cube][2]-z0)*1000; con=contacts_to_grid(m,d,oi); runs.append({'success':bool(gain>=50 and con>=1),'gain_mm':gain,'contacts':con,'steps':len(seq)})
    return runs


def main()->int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_41_multilayout_teacher.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_41_multilayout_policy_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_41_multilayout_policy'); ap.add_argument('--epochs',type=int,default=120); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--closed-loop',action='store_true')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); K=d['skills'].astype(np.int64); P=d['positions'].astype(np.float32); lnames=[str(x) for x in d['layout_names']]
    tr_idx=[lnames.index(x) for x in ['A','B','C'] if x in lnames]; te_idx=[lnames.index('D')] if 'D' in lnames else []
    St=S[tr_idx]; Kt=K[tr_idx]; Pt=P[tr_idx]; D=St.shape[3]
    # shape S is [L,9,90,127]; flatten to trajectories: N=L*9
    Str=St.reshape(-1,St.shape[2],St.shape[3]); Ktr=Kt.reshape(-1,Kt.shape[2]); Ptr=Pt.reshape(-1,2)
    sm=Str.reshape(-1,D).mean(0); ss=Str.reshape(-1,D).std(0)+1e-6; gm=Ptr.mean(0); gs=Ptr.std(0)+1e-6
    goals=((Ptr-gm)/gs)[:,None,:].repeat(Str.shape[1],1); X=torch.tensor(np.concatenate([(Str-sm)/ss,goals],2)).float().to(device); Y=torch.tensor(Ktr).long().to(device)
    counts=torch.bincount(Y.reshape(-1),minlength=4).float(); w=(Y.numel()/(4*counts.clamp(min=1))).to(device)
    print(f'M2.41 multi-layout goal-xy | train layouts A,B,C trajectories={len(Str)}; test layout(s)={[lnames[i] for i in te_idx]} zero-shot | state{D}+goalxy2→4 skills',flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); net=GoalXYGRU().to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); logits,_=net(X); loss=F.cross_entropy(logits.reshape(-1,4),Y.reshape(-1),weight=w); opt.zero_grad(); loss.backward(); opt.step()
            if ep==0 or (ep+1)%30==0 or ep==args.epochs-1: print(f'seed {seed} ep{ep+1:03d}: loss={float(loss):.4f}',flush=True)
        net.eval()
        with torch.no_grad(): pr,_=net(X); off=float((pr.argmax(-1)==Y).float().mean())
        ck=args.ckpt_dir/f'm2_41_multilayout_policy_seed{seed}.pt'; torch.save({'policy':net.state_dict(),'sm':sm,'ss':ss,'gm':gm,'gs':gs},ck)
        row={'seed':seed,'offline_acc_trainABC':off,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')}
        print(f'seed {seed} offline acc ABC={off:.3f}',flush=True)
        if args.closed_loop:
            res={}
            for lname,pos in zip(lnames,[P[lnames.index(n)] if False else None for n in lnames]):
                pass
            from .m2_41_layouts import LAYOUTS
            for lname in lnames:
                runs=eval_layout(net,sm,ss,gm,gs,device,LAYOUTS[lname]); ok=sum(r['success'] for r in runs); res[lname]={'success':f'{ok}/9','gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs]}; print(f'seed {seed} layout {lname} closedloop {ok}/9',flush=True)
            row['closedloop_by_layout']=res
        rows.append(row)
    payload={'stage':'M2.41','protocol':'reports/M2_41_多布局目标坐标策略方案.md','scope':'goal-(x,y) GRU skill policy trained on layouts A,B,C; zero-shot layout D unseen; hand-coded executor; goal given; BC; not visual/RL/full autonomy','seeds':args.seeds,'epochs':args.epochs,'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
