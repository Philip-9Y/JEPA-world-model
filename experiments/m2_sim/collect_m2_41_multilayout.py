"""Collect teacher skill trajectories for layouts A,B,C,D (same-scene nine objects)."""
from __future__ import annotations
import argparse
import numpy as np, mujoco
from .grasp_baseline import PHASES
from .reach_baseline import ROOT
from .m2_41_layouts import LAYOUTS
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid


def main()->int:
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=__import__('pathlib').Path,default=ROOT/'experiments/m2_sim/data/m2_41_multilayout_teacher.npz'); args=ap.parse_args()
    names=['approach','descend','close','lift']; allS=[]; allK=[]; allA=[]; allPos=[]; lnames=[]
    for lname,pos in LAYOUTS.items():
        m,d,targets=build_scene('M2.41 '+lname,positions=pos); St=[]; Kt=[]; At=[]; gg=[]
        for i,t in enumerate(targets):
            set_home(m,d); cube=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'grid_{i}'); z0=float(d.xpos[cube][2]); cs=controls(t); S=[]; K=[]; Ac=[]
            for pn,steps in PHASES:
                skill=names.index(pn) if pn in names else 3; d.ctrl[:]=cs[pn]
                for _ in range(steps//25):
                    S.append(np.concatenate([d.qpos,d.qvel]).astype(np.float32)); K.append(skill); Ac.append(np.asarray(cs[pn],dtype=np.float32))
                    for _ in range(25): mujoco.mj_step(m,d)
            gain=float(d.xpos[cube][2]-z0)*1000; gg.append(gain); St.append(np.asarray(S)); Kt.append(np.asarray(K,dtype=np.int64)); At.append(np.asarray(Ac))
        allS.append(np.asarray(St)); allK.append(np.asarray(Kt)); allA.append(np.asarray(At)); allPos.append(np.asarray(pos,dtype=np.float32)); lnames.append(lname)
        print(lname,'states',np.asarray(St).shape,'gains',[round(x,1) for x in gg],'teacher success',sum(x>=50 for x in gg),'/9',flush=True)
    arr={'states':np.asarray(allS),'skills':np.asarray(allK),'actions':np.asarray(allA),'positions':np.asarray(allPos),'layout_names':np.asarray(lnames)}; args.out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.out,**arr); print('saved',args.out,arr['states'].shape,'actions',arr['actions'].shape,flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
