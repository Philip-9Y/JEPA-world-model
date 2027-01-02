"""Real MuJoCo viewer: M2.41 goal-xy GRU policy zero-shot on UNSEEN layout D."""
from __future__ import annotations
import time
import numpy as np, torch, mujoco
from mujoco import viewer
from experiments.m2_sim.train_m2_41_multilayout_policy import GoalXYGRU
from experiments.m2_sim.m2_41_layouts import LAYOUTS
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid
from experiments.m2_sim.reach_baseline import ROOT


def main() -> int:
    ck=torch.load(ROOT/'experiments/m2_sim/runs/m2_41_multilayout_policy/m2_41_multilayout_policy_seed0.pt',map_location='cpu',weights_only=False); net=GoalXYGRU(); net.load_state_dict(ck['policy']); net.eval(); sm=ck['sm']; ss=ck['ss']; gm=ck['gm']; gs=ck['gs']
    model,data,targets=build_scene('M2.41 multi-layout goal-xy policy - UNSEEN layout D',positions=LAYOUTS['D']); names=['approach','descend','close','lift']
    with viewer.launch_passive(model,data,show_left_ui=False,show_right_ui=False) as h:
        time.sleep(.4)
        try: h.cam.lookat[:]=[.60,0,.08]; h.cam.distance=1.60; h.cam.azimuth=142; h.cam.elevation=-27
        except Exception: pass
        loop=0
        while h.is_running():
            loop+=1
            for oi,t in enumerate(targets):
                set_home(model,data); h.sync(); time.sleep(.4); cube=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'grid_{oi}'); z0=float(data.xpos[cube][2]); goal=((np.array([t[0],t[1]])-gm)/gs).astype(np.float32); hidden=None; seq=[]; cs=controls(t); prev=time.perf_counter()
                for step in range(90):
                    s=np.concatenate([data.qpos,data.qvel]).astype(np.float32); inp=torch.tensor(np.concatenate([(s-sm)/ss,goal])).float().view(1,1,-1)
                    with torch.no_grad(): logits,hidden=net(inp,hidden); sk=int(logits[0,-1].argmax())
                    seq.append(sk); data.ctrl[:]=cs[names[sk]]
                    for _ in range(25):
                        mujoco.mj_step(model,data); h.sync(); now=time.perf_counter(); dt=.0025-(now-prev); prev=now
                        if dt>0: time.sleep(dt)
                    if step>5 and float(data.xpos[cube][2]-z0)>=.08 and contacts_to_grid(model,data,oi)>=1: break
                gain=float(data.xpos[cube][2]-z0)*1000; con=contacts_to_grid(model,data,oi); print(f'loop{loop} UNSEEN-D target{oi} gain={gain:.1f}mm contacts={con} steps={len(seq)} seq={seq}',flush=True); time.sleep(1.5)
            print(f'loop{loop}: all nine targets on UNSEEN layout D done; looping',flush=True)
    return 0


if __name__=='__main__': raise SystemExit(main())
