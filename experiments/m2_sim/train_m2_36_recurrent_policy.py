"""M2.36b: recurrent (GRU) BC skill policy for nine objects.
No explicit time/phase input; GRU history lets it switch approach->descend when state
has converged. Compare with stateless MLP BC (0/36 closed-loop due to phase ambiguity)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from .grasp_baseline import LIFT_HIGH, FINGER_OPEN, _set_arm_pose, inverse_kinematics, _finger_cube_contacts
from .collect_m2_31_history import xml_for, low_surfaces
from .train_m2_36_bc_policy import HOLDOUT, MASSES, FRICS, TARGET_SEEDS, CLOSE, skills_from_actions, skill_control
from .reach_baseline import REPORTS_DIR, ROOT


class RecurrentPolicy(nn.Module):
    def __init__(self,d=23,hidden=64):
        super().__init__(); self.gru=nn.GRU(d,hidden,batch_first=True); self.head=nn.Linear(hidden,4)
    def forward(self,x,h=None):
        out,h=self.gru(x,h); return self.head(out),h


def eval_closed_gru(model, sm, ss, obj_id, seed, device):
    mass=MASSES[obj_id//3]; fric=FRICS[obj_id%3]; xml,meta=xml_for(seed,mass,fric); xml=low_surfaces(xml); m=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(m)
    mujoco.mj_resetData(m,d); _set_arm_pose(m,d,.25,-.9,LIFT_HIGH,FINGER_OPEN); d.ctrl[:]=[.25,-.9,LIFT_HIGH,0,0]; mujoco.mj_forward(m,d)
    cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'cube'); z0=float(d.xpos[cube][2]); seq=[]; h=None
    for t in range(90):
        s=np.concatenate([d.qpos,d.qvel]).astype(np.float32); sn=torch.tensor(((s-sm)/ss)).float().view(1,1,-1).to(device)
        with torch.no_grad(): logits,h=model(sn,h); skill=int(logits[0,-1].argmax().item())
        seq.append(skill); d.ctrl[:]=skill_control(skill,d)
        for _ in range(25): mujoco.mj_step(m,d)
        if t>5 and float(d.xpos[cube][2]-z0)>=.08 and _finger_cube_contacts(m,d)>=1: break
    gain=float(d.xpos[cube][2]-z0)*1000; con=_finger_cube_contacts(m,d); xy=float(np.hypot(d.xpos[cube][0]-meta['target_xy_m'][0],d.xpos[cube][1]-meta['target_xy_m'][1])*1000)
    return {'success':bool(gain>=50 and con>=1 and xy<=50),'gain_mm':gain,'contacts':int(con),'xy_mm':xy,'steps':len(seq),'seq':seq}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_33_same_size_history_lowfric.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_36_recurrent_policy_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_36_recurrent_policy'); ap.add_argument('--epochs',type=int,default=60); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--closed-loop',action='store_true')
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=np.load(args.data,allow_pickle=False); S=d['states'].astype(np.float32); A=d['actions'].astype(np.float32); oid=d['obj_id']; ts=d['target_seed']; skill=skills_from_actions(A)
    tr=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i] in [0,1,3]]); sv=np.array([i for i in range(len(S)) if oid[i] not in HOLDOUT and ts[i]==4]); un=np.array([i for i in range(len(S)) if oid[i] in HOLDOUT])
    flat=S[tr].reshape(-1,23); sm=flat.mean(0); ss=flat.std(0)+1e-6
    Xtr=torch.tensor((S[tr]-sm)/ss).to(device); Ytr=torch.tensor(skill[tr]).long().to(device); cnt=torch.bincount(Ytr.reshape(-1),minlength=4).float(); w=(Ytr.numel()/(4*cnt.clamp(min=1))).to(device)
    Xsv=torch.tensor((S[sv]-sm)/ss).to(device); Ysv=torch.tensor(skill[sv]).long().to(device); Xun=torch.tensor((S[un]-sm)/ss).to(device); Yun=torch.tensor(skill[un]).long().to(device)
    print(f'M2.36b recurrent BC policy | traj train={len(tr)} seen_val={len(sv)} unseen={len(un)} | input state23 only; GRU hidden64 maintains action history; no explicit time/phase',flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); net=RecurrentPolicy().to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); perm=torch.randperm(len(Xtr),device=device); losses=[]
            for i in range(0,len(perm),8):
                ii=perm[i:i+8]; logits,_=net(Xtr[ii]); loss=F.cross_entropy(logits.reshape(-1,4),Ytr[ii].reshape(-1),weight=w); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            if ep==0 or (ep+1)%20==0 or ep==args.epochs-1: print(f'recurrent_policy seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={np.mean(losses):.4f}',flush=True)
        net.eval()
        with torch.no_grad(): ps,_=net(Xsv); pu,_=net(Xun)
        off_s=float((ps.argmax(-1)==Ysv).float().mean()); off_u=float((pu.argmax(-1)==Yun).float().mean())
        ck=args.ckpt_dir/f'm2_36_recurrent_policy_seed{seed}.pt'; torch.save({'policy':net.state_dict(),'sm':sm,'ss':ss},ck)
        row={'seed':seed,'offline_seen_acc':off_s,'offline_unseen_acc':off_u,'checkpoint':str(ck.resolve().relative_to(ROOT.resolve())).replace('\\','/')}
        print(f'recurrent_policy seed {seed} offline acc seen/unseen={off_s:.3f}/{off_u:.3f}',flush=True)
        if args.closed_loop:
            per=[]; allres=[]
            for oi in range(9):
                runs=[eval_closed_gru(net,sm,ss,oi,sd,device) for sd in TARGET_SEEDS]; allres+= [(oi,run) for run in runs]
                per.append({'obj_id':oi,'mass':MASSES[oi//3],'friction':FRICS[oi%3],'seen':oi not in HOLDOUT,'successes':sum(r['success'] for r in runs),'gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs],'seq_first15':[run['seq'][:15] for run in runs]})
                print('closed obj',oi,MASSES[oi//3],FRICS[oi%3],'success',sum(r['success'] for r in runs),'/',len(runs),'gains',[round(r['gain_mm'],1) for r in runs],'steps',[r['steps'] for r in runs],flush=True)
            seen_ok=sum(r['success'] for oi,r in allres if oi not in HOLDOUT); seen_n=sum(1 for oi,r in allres if oi not in HOLDOUT); un_ok=sum(r['success'] for oi,r in allres if oi in HOLDOUT); un_n=sum(1 for oi,r in allres if oi in HOLDOUT)
            row.update({'closedloop_seen_success':f'{seen_ok}/{seen_n}','closedloop_unseen_success':f'{un_ok}/{un_n}','closedloop_all_success':f'{seen_ok+un_ok}/{seen_n+un_n}','per_obj':per})
            print(f'=== seed {seed} RECURRENT CLOSEDLOOP: seen {seen_ok}/{seen_n} unseen {un_ok}/{un_n} all {seen_ok+un_ok}/{seen_n+un_n} ===',flush=True)
        rows.append(row)
    payload={'stage':'M2.36b','protocol':'reports/M2_36_九物体技能策略方案.md','scope':'recurrent GRU BC skill policy; state only, hidden memory counts progress; low-level skill executor/IK hand-coded; nine same-size objects; not visual/real robot/full autonomy','seeds':args.seeds,'epochs':args.epochs,'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
