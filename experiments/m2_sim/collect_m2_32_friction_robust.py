"""M2.32: friction settling robustness probe.
Same size/color/mass; vary only friction; test across initial yaw, drop height and MuJoCo timestep."""
from __future__ import annotations
import argparse, math, re, time
from pathlib import Path
import numpy as np, mujoco
from .grasp_baseline import build_grasp_xml, _set_arm_pose, TABLE_Z, CUBE_HALF, LIFT_HIGH
from .reach_baseline import ROOT

FRICS=[.6,1.4,2.0]; MASS=.06; YAWS=[0,15,30,45]; DROPS=[.0005,.003,.008]; DTS=[.001,.002,.004]; TIMES=[.05,.10,.20,.30,.40,.50]


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,default=ROOT/'experiments/m2_sim/data/m2_32_friction_robust.npz'); args=ap.parse_args()
    rec={k:[] for k in ['states','fric','mass','yaw_deg','drop_m','dt','seed']}; tstart=time.perf_counter()
    for dt in DTS:
        for yaw_off in YAWS:
            for drop in DROPS:
                for fric in FRICS:
                    seed=0; xml,meta=build_grasp_xml(seed)
                    xml=re.sub(r'<geom name="cube_geom"[^>]*/>', f'<geom name="cube_geom" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" rgba="1.0 0.47 0.10 1" mass="{MASS}" friction="{fric} 0.02 0.002" condim="4"/>', xml, count=1)
                    # MuJoCo combines friction by max: table must be LOW or object friction < 1.4 is masked.
                    xml=re.sub(r'<geom name="table"[^>]*/>', '<geom name="table" type="plane" pos="0 0 0" size="1.4 1.1 0.02" rgba="0.065 0.105 0.15 1" friction="0.05 0.02 0.002" condim="4"/>', xml, count=1)
                    xml=xml.replace('timestep="0.002"', f'timestep="{dt}"',1)
                    model=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(model)
                    mujoco.mj_resetData(model,d); _set_arm_pose(model,d,.25,-.9,LIFT_HIGH,0.0)
                    x,y=meta['target_xy_m']; yaw=sum(meta['ik_q_rad'])+math.radians(yaw_off)
                    d.qpos[0]=x; d.qpos[1]=y; d.qpos[2]=TABLE_Z+CUBE_HALF+drop; d.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]; d.qvel[:]=0; d.ctrl[:]=[.25,-.9,LIFT_HIGH,0.0,0.0]; mujoco.mj_forward(model,d)
                    sts=[]; prev=0
                    for tt in TIMES:
                        n=max(1,int(round(tt/dt))-prev); prev+=n
                        for _ in range(n): mujoco.mj_step(model,d)
                        sts.append(np.concatenate([d.qpos,d.qvel]).astype(np.float32))
                    rec['states'].append(np.asarray(sts)); rec['fric'].append(fric); rec['mass'].append(MASS); rec['yaw_deg'].append(yaw_off); rec['drop_m'].append(drop); rec['dt'].append(dt); rec['seed'].append(seed)
        print(f'dt={dt} done episodes={len(rec["fric"])}',flush=True)
    arr={k:np.asarray(v) for k,v in rec.items()}; args.out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.out,**arr); print(f'saved {args.out} rows={len(arr["fric"])} shape={arr["states"].shape} wall={time.perf_counter()-tstart:.1f}s',flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
