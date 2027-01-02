"""M2.37 data: teacher trajectories in the SAME-TABLE nine-object scene.
State dimension 127 = nine free cubes + arm; goal object id indicates which box to lift."""
from __future__ import annotations
import argparse
import numpy as np, mujoco
from .grasp_baseline import PHASES
from .reach_baseline import ROOT
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=__import__('pathlib').Path,default=ROOT/'experiments/m2_sim/data/m2_37_same_scene_teacher.npz'); args=ap.parse_args()
    model,data,targets=build_scene(); sts=[]; sks=[]; gains=[]; acts=[]; names=['approach','descend','close','lift']
    for i,t in enumerate(targets):
        set_home(model,data); cube=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'grid_{i}'); z0=float(data.xpos[cube][2]); cs=controls(t); S=[]; K=[]; Ac=[]
        for pn,steps in PHASES:
            skill=names.index(pn) if pn in names else 3
            data.ctrl[:]=cs[pn]
            for _ in range(steps//25):
                S.append(np.concatenate([data.qpos,data.qvel]).astype(np.float32)); K.append(skill); Ac.append(np.asarray(data.ctrl.copy(),dtype=np.float32))
                for _ in range(25): mujoco.mj_step(model,data)
        gain=float(data.xpos[cube][2]-z0)*1000; con=contacts_to_grid(model,data,i); sts.append(np.asarray(S)); sks.append(np.asarray(K,dtype=np.int64)); acts.append(np.asarray(Ac)); gains.append(gain)
        print(f'teacher target {i} mass={t[4]} fric={t[5]}: states={len(S)} gain={gain:.1f}mm contacts={con}',flush=True)
    arr={'states':np.asarray(sts),'skills':np.asarray(sks),'actions':np.asarray(acts),'obj_id':np.arange(9,dtype=np.int64),'mass':np.asarray([t[4] for t in targets],dtype=np.float32),'friction':np.asarray([t[5] for t in targets],dtype=np.float32),'gain_mm':np.asarray(gains,dtype=np.float32)}
    args.out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.out,**arr); print('saved',args.out,'states',arr['states'].shape,'skills',arr['skills'].shape,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
