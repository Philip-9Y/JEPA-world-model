"""M2.36: behavior-cloned 4-skill policy from nine-object teacher trajectories;
closed-loop real MuJoCo evaluation without time/phase input."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from .grasp_baseline import PHASES, LIFT_HIGH, LIFT_GRASP, LIFT_RAISED, FINGER_OPEN, _set_arm_pose, inverse_kinematics, _finger_cube_contacts
from .collect_m2_31_history import xml_for, low_surfaces
from .reach_baseline import REPORTS_DIR, ROOT

HOLDOUT=[2,6]; MASSES=[.035,.06,.10]; FRICS=[.6,1.4,2.0]; TARGET_SEEDS=[0,1,3,4]; CLOSE=.038


class Policy(nn.Module):
    def __init__(self,d=23):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,4))
    def forward(self,x): return self.net(x)


def skills_from_actions(A):
    # A [...,90,5]; 0 approach,1 descend,2 close,3 lift/hold
    out=np.zeros(A.shape[:-1],dtype=np.int64)
    fng=A[...,3]; lft=A[...,2]
    out[(fng<=.02)]=np.where(lft[(fng<=.02)]>.05,0,1)
    out[(fng>.02)]=np.where(lft[(fng>.02)]>.08,3,2)
    return out


def skill_control(skill, data):
    x,y=float(data.qpos[0]),float(data.qpos[1]); q1,q2=inverse_kinematics(x,y)
    if skill==0: return np.array([q1,q2,LIFT_HIGH,FINGER_OPEN,FINGER_OPEN])
    if skill==1: return np.array([q1,q2,LIFT_GRASP,FINGER_OPEN,FINGER_OPEN])
    if skill==2: return np.array([q1,q2,LIFT_GRASP,CLOSE,CLOSE])
    return np.array([q1,q2,LIFT_RAISED,CLOSE,CLOSE])


def eval_closed(model, stats, obj_id, seed, determinism=True):
    mass=MASSES[obj_id//3]; fric=FRICS[obj_id%3]; xml,meta=xml_for(seed,mass,fric); xml=low_surfaces(xml); m=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(m)
    mujoco.mj_resetData(m,d); _set_arm_pose(m,d,.25,-.9,LIFT_HIGH,FINGER_OPEN); d.ctrl[:]=[.25,-.9,LIFT_HIGH,0,0]; mujoco.mj_forward(m,d)
    cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'cube'); z0=float(d.xpos[cube][2]); seq=[]
    for t in range(90):
        s=np.concatenate([d.qpos,d.qvel]).astype(np.float32); sn=torch.tensor((s-stats['sm'])/stats['ss']).float().unsqueeze(0).to(next(model.parameters()).device)
        with torch.no_grad(): skill=int(model(sn).argmax(1).item())
        seq.append(skill); d.ctrl[:]=skill_control(skill,d)
        for _ in range(25): mujoco.mj_step(m,d)
        if t>5 and (float(d.xpos[cube][2]-z0)>=.08 and _finger_cube_contacts(m,d)>=1): break
    gain=float(d.xpos[cube][2]-z0)*1000; con=_finger_cube_contacts(m,d); xy=float(np.hypot(d.xpos[cube][0]-meta['target_xy_m'][0],d.xpos[cube][1]-meta['target_xy_m'][1])*1000)
    ok=gain>=50 and con>=1 and xy<=50
    return {'success':bool(ok),'gain_mm':gain,'contacts':int(con),'xy_mm':xy,'steps':len(seq),'seq':seq}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_33_same_size_history_lowfric.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_36_bc_policy_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_36_bc_policy'); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--closed-loop',action='store_true')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); oid=d['obj_id']; ts=d['target_seed']; skill=skills_from_actions(A)
    tr=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i] in [0,1,3]]); sv=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i]==4]); un=np.array([i for i in range(len(S)) if oid[i] in HOLDOUT])
    print('skill labels total counts',np.bincount(skill.reshape(-1),minlength=4).tolist(),'train',np.bincount(skill[tr].reshape(-1),minlength=4).tolist(),flush=True)
    Xtr=S[tr].reshape(-1,23); sm=Xtr.mean(0); ss=Xtr.std(0)+1e-6; Xtrn=torch.tensor((Xtr-sm)/ss).to(device); Ytr=torch.tensor(skill[tr].reshape(-1)).to(device)
    def norm(Sel): return torch.tensor((S[Sel].reshape(-1,23)-sm)/ss).to(device), torch.tensor(skill[Sel].reshape(-1)).to(device)
    Xsv,Ysv=norm(sv); Xun,Yun=norm(un); counts=torch.bincount(Ytr,minlength=4).float(); w=(len(Ytr)/(4*counts.clamp(min=1))).to(device)
    rows=[]; tstart=__import__('time').perf_counter(); best_states=None
    for seed in args.seeds:
        torch.manual_seed(seed); net=Policy().to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); perm=torch.randperm(len(Xtrn),device=device); ls=[]
            for i in range(0,len(perm),256):
                ii=perm[i:i+256]; loss=F.cross_entropy(net(Xtrn[ii]),Ytr[ii],weight=w); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
            if ep==0 or (ep+1)%10==0 or ep==args.epochs-1: print(f'bc_policy seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={np.mean(ls):.4f}',flush=True)
        net.eval()
        with torch.no_grad(): psv=net(Xsv).argmax(1); pun=net(Xun).argmax(1)
        off_s=float((psv==Ysv).float().mean()); off_u=float((pun==Yun).float().mean())
        ck=args.ckpt_dir/f'm2_36_bc_policy_seed{seed}.pt'; torch.save({'policy':net.state_dict(),'sm':sm,'ss':ss,'TARGET_SEEDS':TARGET_SEEDS,'MASSES':MASSES,'FRICS':FRICS},ck)
        row={'seed':seed,'offline_seen_acc':off_s,'offline_unseen_acc':off_u,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')}
        print(f'bc_policy seed {seed} offline acc seen/unseen={off_s:.3f}/{off_u:.3f}',flush=True)
        if args.closed_loop:
            stats={'sm':sm,'ss':ss}; evals=[]; per_obj=[]
            for oi in range(9):
                runs=[]
                for sd in TARGET_SEEDS:
                    r=eval_closed(net,stats,oi,sd); runs.append(r); evals.append((oi,sd,r))
                per_obj.append({'obj_id':oi,'mass':MASSES[oi//3],'friction':FRICS[oi%3],'seen':oi not in HOLDOUT,'successes':sum(r['success'] for r in runs),'n':len(runs),'gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs]})
                print('closed obj',oi,MASSES[oi//3],FRICS[oi%3],'success',sum(r['success'] for r in runs),'/',len(runs),'gains',[round(r['gain_mm'],1) for r in runs],'steps',[r['steps'] for r in runs],flush=True)
            seen_ok=sum(r['success'] for oi,sd,r in evals if oi not in HOLDOUT); seen_n=sum(1 for oi,sd,r in evals if oi not in HOLDOUT); un_ok=sum(r['success'] for oi,sd,r in evals if oi in HOLDOUT); un_n=sum(1 for oi,sd,r in evals if oi in HOLDOUT)
            row.update({'closedloop_seen_success':f'{seen_ok}/{seen_n}','closedloop_unseen_success':f'{un_ok}/{un_n}','closedloop_all_success':f'{seen_ok+un_ok}/{seen_n+un_n}','per_obj':per_obj})
            print(f'=== seed {seed} CLOSEDLOOP: seen {seen_ok}/{seen_n} unseen {un_ok}/{un_n} all {seen_ok+un_ok}/{seen_n+un_n} ===',flush=True)
        rows.append(row)
    payload={'stage':'M2.36','protocol':'reports/M2_36_九物体技能策略方案.md','scope':'BC skill policy (state->4 teacher skills) for nine same-size objects; low-level skill executor/IK hand-coded; not visual/real robot/full autonomy; closed-loop MuJoCo eval only when --closed-loop','seeds':args.seeds,'epochs':args.epochs,'results':rows,'wall_seconds_total':__import__('time').perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
