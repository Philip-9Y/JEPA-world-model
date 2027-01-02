"""Real MuJoCo viewer: learned goal-conditioned GRU policy closes loop in same-table nine-object scene."""
from __future__ import annotations
import time
import numpy as np, torch, mujoco
from mujoco import viewer
from experiments.m2_sim.train_m2_37_goal_policy import GoalGRU
from scripts.lift_nine_same_scene import build_scene, set_home, contacts_to_grid
from experiments.m2_sim.grasp_baseline import PHASES
from experiments.m2_sim.reach_baseline import ROOT


def main() -> int:
    ck=torch.load(ROOT/'experiments/m2_sim/runs/m2_37_goal_policy/m2_37_goal_policy_seed2.pt',map_location='cpu',weights_only=False); net=GoalGRU(); net.load_state_dict(ck['policy']); net.eval(); sm=ck['sm']; ss=ck['ss']
    model,data,targets=build_scene('M2.37 same-scene goal-GRU policy nine objects')
    skill_names=['approach','descend','close','lift']  # hold==lift skill
    from scripts.lift_nine_same_scene import controls
    with viewer.launch_passive(model,data,show_left_ui=False,show_right_ui=False) as h:
        time.sleep(.4)
        try: h.cam.lookat[:]=[.60,0,.08]; h.cam.distance=1.60; h.cam.azimuth=142; h.cam.elevation=-27
        except Exception: pass
        loop=0
        while h.is_running():
            loop+=1
            for oi,t in enumerate(targets):
                set_home(model,data); h.sync(); time.sleep(.4); cube=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'grid_{oi}'); z0=float(data.xpos[cube][2]); cs=controls(t)
                goal=np.zeros(9,dtype=np.float32); goal[oi]=1; hidden=None; seq=[]; prev=time.perf_counter()
                for step in range(90):
                    s=np.concatenate([data.qpos,data.qvel]).astype(np.float32); inp=torch.tensor(np.concatenate([(s-sm)/ss,goal])).float().view(1,1,-1)
                    with torch.no_grad(): logits,hidden=net(inp,hidden); skill=int(logits[0,-1].argmax())
                    seq.append(skill); data.ctrl[:]=cs[skill_names[skill]]
                    for _ in range(25):
                        mujoco.mj_step(model,data); h.sync(); now=time.perf_counter(); dt=.0025-(now-prev); prev=now
                        if dt>0: time.sleep(dt)
                    if step>5 and float(data.xpos[cube][2]-z0)>=.08 and contacts_to_grid(model,data,oi)>=1: break
                gain=float(data.xpos[cube][2]-z0)*1000; con=contacts_to_grid(model,data,oi); print(f'loop{loop} target{oi} mass={t[4]} fric={t[5]} gain={gain:.1f}mm contacts={con} steps={len(seq)} seq={seq}',flush=True); time.sleep(1.6)
            print(f'loop{loop}: all nine policy grasps in same scene done; looping',flush=True)
    return 0


if __name__=='__main__': raise SystemExit(main())
