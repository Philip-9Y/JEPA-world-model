"""M2.39b: DAgger for continuous goal-skip policy using M2.37 skill policy as state-feedback expert.
Collect visited states under continuous policy; expert skill -> hand-coded executor action label;
aggregate with original demos; retrain; evaluate same-scene 9-target closed loop."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from .train_m2_39_goal_skip_policy import GoalSkipGRU
from .train_m2_37_goal_policy import GoalGRU
from .train_m2_38_continuous_policy import eval_target
from scripts.lift_nine_same_scene import build_scene, set_home, controls
from .grasp_baseline import LIFT_HIGH, FINGER_OPEN, _set_arm_pose
from .reach_baseline import REPORTS_DIR, ROOT


def roll_for_dagger(net, sm, ss, am, ast, goal_net, goal_sm, goal_ss, device):
    """Run current continuous policy in same scene; label each visited state via skill-policy expert."""
    Xs=[]; Gs=[]; Ys=[]
    skill_names=['approach','descend','close','lift']
    for oi in range(9):
        m,d,targets=build_scene(); set_home(m,d); goal=np.zeros(9,dtype=np.float32); goal[oi]=1; hc=None; hs=None; S=[]; G=[]; Y=[]
        cs=controls(targets[oi])
        for t in range(90):
            s=np.concatenate([d.qpos,d.qvel]).astype(np.float32); S.append(s); G.append(goal.copy())
            inp=torch.tensor(np.concatenate([(s-sm)/ss,goal])).float().view(1,1,-1).to(device)
            with torch.no_grad(): out,hc=net(inp,hc); act=out[0,-1].cpu().numpy()*ast+am
            # query state-feedback skill expert for a label at this visited state
            inp_e=torch.tensor(np.concatenate([(s-goal_sm)/goal_ss,goal])).float().view(1,1,-1).to(device)
            with torch.no_grad(): lg,hs=goal_net(inp_e,hs); sk=int(lg[0,-1].argmax())
            Y.append(np.asarray(cs[skill_names[sk]],dtype=np.float32))
            d.ctrl[:]=act
            for _ in range(25): mujoco.mj_step(m,d)
        Xs.append(np.asarray(S)); Gs.append(np.asarray(G)); Ys.append(np.asarray(Y))
    return np.asarray(Xs),np.asarray(Gs),np.asarray(Ys)


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_37_same_scene_teacher.npz'); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_39_dagger_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs/m2_39_dagger'); ap.add_argument('--rounds',type=int,default=2); ap.add_argument('--epochs',type=int,default=300); ap.add_argument('--seed',type=int,default=0)
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.manual_seed(args.seed)
    d=np.load(args.data,allow_pickle=False); S0=d['states'].astype(np.float32); A0=d['actions'].astype(np.float32); N,T,D=S0.shape
    sm=S0.reshape(-1,D).mean(0); ss=S0.reshape(-1,D).std(0)+1e-6; am=A0.reshape(-1,5).mean(0); ast=A0.reshape(-1,5).std(0)+1e-6
    goals0=np.eye(9,dtype=np.float32)[:,None,:].repeat(T,1)
    ck0=torch.load(ROOT/'experiments/m2_sim/runs/m2_39_goal_skip_policy/m2_39_goal_skip_policy_seed0.pt',map_location='cpu',weights_only=False); net=GoalSkipGRU().to(device); net.load_state_dict(ck0['policy'])
    ck_g=torch.load(ROOT/'experiments/m2_sim/runs/m2_37_goal_policy/m2_37_goal_policy_seed2.pt',map_location='cpu',weights_only=False); goal_net=GoalGRU().to(device); goal_net.load_state_dict(ck_g['policy']); goal_net.eval(); goal_sm=ck_g['sm']; goal_ss=ck_g['ss']
    rows=[]; tstart=time.perf_counter()
    for rnd in range(args.rounds):
        Xd,Gd,Yd=roll_for_dagger(net,sm,ss,am,ast,goal_net,goal_sm,goal_ss,device)
        Xall=np.concatenate([S0,Xd],0); Gall=np.concatenate([goals0,Gd],0); Yall=np.concatenate([A0,Yd],0)
        X=torch.tensor(np.concatenate([(Xall-sm)/ss,Gall],2)).float().to(device); Y=torch.tensor((Yall-am)/ast).float().to(device)
        print(f'round {rnd}: agg trajectories={len(Xall)} (original9 + dagger{len(Xd)}), labels from M2.37 skill expert',flush=True)
        opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); pr,_=net(X); loss=F.mse_loss(pr,Y); opt.zero_grad(); loss.backward(); opt.step()
            if ep==0 or (ep+1)%100==0 or ep==args.epochs-1: print(f'round{rnd} epoch{ep+1}: mse={float(loss.detach()):.5f}',flush=True)
        net.eval(); runs=[eval_target(net,sm,ss,am,ast,oi,device) for oi in range(9)]; ok=sum(r['success'] for r in runs)
        rows.append({'round':rnd,'agg_trajectories':int(len(Xall)),'mse':float(loss.detach()),'closedloop_success':f'{ok}/9','gains_mm':[round(r['gain_mm'],1) for r in runs],'steps':[r['steps'] for r in runs]})
        print(f'round{rnd} CLOSEDLOOP {ok}/9 gains {[round(r["gain_mm"],1) for r in runs]}',flush=True)
        torch.save({'policy':net.state_dict(),'sm':sm,'ss':ss,'am':am,'ast':ast},args.ckpt_dir/f'm2_39_dagger_round{rnd}.pt')
    payload={'stage':'M2.39b','protocol':'reports/M2_39_goal_skip连续策略方案.md','scope':'DAgger continuous goal-skip policy, expert=M2.37 skill policy + hand executor on visited states; seed0 only; same scene nine targets; BC/DAgger not RL; goal given','seed':args.seed,'rounds':args.rounds,'epochs':args.epochs,'results':rows,'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print('wrote',args.out,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
