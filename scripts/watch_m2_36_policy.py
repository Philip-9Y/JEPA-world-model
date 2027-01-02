"""Real MuJoCo viewer: learned GRU skill policy closes the loop on held-out heavy low-friction object.
Loops over 4 target seeds; no teacher phases/time at inference."""
from __future__ import annotations
import argparse, time
import numpy as np, mujoco
from mujoco import viewer
from experiments.m2_sim.train_m2_36_recurrent_policy import RecurrentPolicy
from experiments.m2_sim.collect_m2_31_history import xml_for, low_surfaces
from experiments.m2_sim.grasp_baseline import _set_arm_pose, LIFT_HIGH, FINGER_OPEN, _finger_cube_contacts
from experiments.m2_sim.train_m2_36_bc_policy import CLOSE, skill_control, MASSES, FRICS, TARGET_SEEDS
from experiments.m2_sim.reach_baseline import ROOT


def main()->int:
    ap=argparse.ArgumentParser(); ap.add_argument('--obj',type=int,default=6); ap.add_argument('--policy-seed',type=int,default=0); ap.add_argument('--target-seed',type=int,default=None); args=ap.parse_args()
    ck=torch_load(ROOT/'experiments/m2_sim/runs/m2_36_recurrent_policy'/f'm2_36_recurrent_policy_seed{args.policy_seed}.pt'); net=RecurrentPolicy(); net.load_state_dict(ck['policy']); net.eval(); sm=ck['sm']; ss=ck['ss']; mass=MASSES[args.obj//3]; fric=FRICS[args.obj%3]; seeds=[args.target_seed] if args.target_seed is not None else TARGET_SEEDS
    for seed in seeds:
        xml,meta=xml_for(seed,mass,fric); xml=low_surfaces(xml); xml=xml.replace('jepa_m2_1_grasp_seed0',f'M2.36 GRU policy obj{args.obj} m{mass} f{fric}')
        m=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(m)
        with viewer.launch_passive(m,d,show_left_ui=False,show_right_ui=False) as h:
            time.sleep(.4); h.cam.lookat[:]=meta['target_xy_m']+[.03]; h.cam.distance=1.25; h.cam.azimuth=140; h.cam.elevation=-24
            loop=0
            while h.is_running():
                loop+=1
                mujoco.mj_resetData(m,d); _set_arm_pose(m,d,.25,-.9,LIFT_HIGH,FINGER_OPEN); d.ctrl[:]=[.25,-.9,LIFT_HIGH,0,0]; mujoco.mj_forward(m,d); cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'cube'); z0=float(d.xpos[cube][2]); hidden=None; seq=[]
                for t in range(90):
                    s=np.concatenate([d.qpos,d.qvel]).astype(np.float32); sn=torch_tensor((s-sm)/ss).float().view(1,1,-1)
                    with no_grad(): logits,hidden=net(sn,hidden); skill=int(logits[0,-1].argmax().item())
                    seq.append(skill); d.ctrl[:]=skill_control(skill,d)
                    for _ in range(25): mujoco.mj_step(m,d); h.sync(); time.sleep(.0018)
                    if t>5 and float(d.xpos[cube][2]-z0)>=.08 and _finger_cube_contacts(m,d)>=1: break
                gain=float(d.xpos[cube][2]-z0)*1000; con=_finger_cube_contacts(m,d); print(f'loop{loop} seed{seed} obj{args.obj} mass={mass} fric={fric}: gain={gain:.1f}mm contacts={con} steps={len(seq)} seq={seq}',flush=True); time.sleep(2.0)
    return 0


def torch_load(p):
    import torch; return torch.load(p,map_location='cpu',weights_only=False)


def torch_tensor(x):
    import torch; return torch.tensor(x)


def no_grad():
    import torch; return torch.no_grad()


if __name__=='__main__': raise SystemExit(main())
