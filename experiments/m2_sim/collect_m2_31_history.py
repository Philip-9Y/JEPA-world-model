"""M2.31 data: multi-step trajectories for 3x3 SAME-SIZE SAME-COLOR mass/friction grid.
Same scripted action sequence per target seed for all 9 objects; 90 decisions/trajectory."""
from __future__ import annotations
import argparse, math, re, time
from pathlib import Path
import numpy as np, mujoco
from .grasp_baseline import build_grasp_xml, PHASES, LIFT_HIGH, LIFT_GRASP, LIFT_RAISED, FINGER_OPEN, FINGER_CLOSE, _set_arm_pose
from .reach_baseline import ROOT

MASSES=[.035,.06,.10]; FRICS=[.6,1.4,2.0]; HALF=.035; RGB=(1.,.47,.10); TARGET_SEEDS=[0,1,3,4]


def xml_for(seed, mass, fric):
    xml, meta = build_grasp_xml(seed)
    repl = f'<geom name="cube_geom" type="box" size="{HALF} {HALF} {HALF}" rgba="{RGB[0]} {RGB[1]} {RGB[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/>'
    x2 = re.sub(r'<geom name="cube_geom"[^>]*/>', repl, xml, count=1)
    if x2 == xml: raise RuntimeError('cube geom replace failed')
    return x2, meta


def low_surfaces(xml):
    # MuJoCo friction combines by max; low table/finger makes object friction actually matter.
    for nm in ['table', 'finger_left_geom', 'finger_right_geom']:
        xml = re.sub(r'<geom name="' + nm + r'"[^>]*/>', lambda m: re.sub(r'friction="[^"]+"', 'friction="0.05 0.02 0.002"', m.group(0)), xml, count=1)
    return xml


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,default=ROOT/'experiments/m2_sim/data/m2_31_same_size_history.npz'); ap.add_argument('--low-surfaces',action='store_true'); args=ap.parse_args()
    records=[]; tstart=time.perf_counter()
    for oi in range(9):
        mass=MASSES[oi//3]; fric=FRICS[oi%3]
        for seed in TARGET_SEEDS:
            xml,meta=xml_for(seed,mass,fric)
            if args.low_surfaces: xml=low_surfaces(xml)
            model=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(model); q1,q2=meta['ik_q_rad']; cube=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'cube'); gcube=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'cube_geom'); fg={mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'finger_left_geom'),mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'finger_right_geom')}
            mujoco.mj_resetData(model,d); _set_arm_pose(model,d,.25,-.9,LIFT_HIGH,FINGER_OPEN); mujoco.mj_forward(model,d); z0=float(d.xpos[cube][2])
            cs={'approach':[q1,q2,LIFT_HIGH,FINGER_OPEN,FINGER_OPEN],'descend':[q1,q2,LIFT_GRASP,FINGER_OPEN,FINGER_OPEN],'close':[q1,q2,LIFT_GRASP,FINGER_CLOSE,FINGER_CLOSE],'lift':[q1,q2,LIFT_RAISED,FINGER_CLOSE,FINGER_CLOSE],'hold':[q1,q2,LIFT_RAISED,FINGER_CLOSE,FINGER_CLOSE]}
            sts=[]; acts=[]; cons=[]
            for pname,steps in PHASES:
                assert steps%25==0; d.ctrl[:]=cs[pname]
                for _ in range(steps//25):
                    sts.append(np.concatenate([d.qpos,d.qvel]).astype(np.float32)); acts.append(np.asarray(cs[pname],dtype=np.float32))
                    nc=0
                    for k in range(d.ncon):
                        g1,g2=int(d.contact[k].geom1),int(d.contact[k].geom2)
                        if (g1==gcube and g2 in fg) or (g2==gcube and g1 in fg): nc+=1
                    cons.append(nc)
                    for _ in range(25): mujoco.mj_step(model,d)
            gain=float(d.xpos[cube][2]-z0)*1000
            records.append({'states':np.asarray(sts),'actions':np.asarray(acts),'contacts':np.asarray(cons,dtype=np.int8),'mass':mass,'friction':fric,'obj_id':oi,'target_seed':seed,'gain_mm':gain,'success':gain>=50})
        sg=sum(r['gain_mm'] for r in records if r['obj_id']==oi); print(f'obj {oi} mass={mass} fric={fric}: gains={[round(r["gain_mm"],1) for r in records if r["obj_id"]==oi]} mean={sg/len(TARGET_SEEDS):.1f}mm',flush=True)
    arr={k:np.asarray([r[k] for r in records]) for k in ['states','actions','contacts','mass','friction','obj_id','target_seed','gain_mm','success']}
    args.out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.out,**arr); print(f'saved {args.out} trajectories={len(records)} steps={arr["states"].shape[1]} all_same_half={HALF} all_same_rgb={RGB} successes={int(arr["success"].sum())}/{len(records)} wall={time.perf_counter()-tstart:.1f}s',flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
