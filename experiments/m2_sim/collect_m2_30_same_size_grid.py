"""M2.30B data: 3x3 grid of IDENTICAL 7cm orange boxes, differing ONLY in mass/friction.
All nine objects share exactly the same state/action rows and MuJoCo transitions."""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np, mujoco
from .reach_baseline import ROOT
from .train_m2_22_size_world import object_xml

MASSES=[.035,.06,.10]; FRICS=[.6,1.4,2.0]; HALF=.035; RGB=(1.,.47,.10)
HOLDOUT=[2,6]  # (.035,2.0) and (.10,.6)


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--train-states',type=int,default=768); ap.add_argument('--val-states',type=int,default=256); ap.add_argument('--out',type=Path,default=ROOT/'experiments/m2_sim/data/m2_30_same_size_grid.npz'); args=ap.parse_args()
    br=np.load(ROOT/'experiments/m2_sim/data/m2_5_counterfactual_transitions.npz',allow_pickle=False); S=br['states'].astype(np.float32); A=br['actions'].astype(np.float32); tr=br['is_train'].astype(bool)
    groups={}
    for i in range(len(S)): groups.setdefault(tuple(S[i].tolist()),[]).append(i)
    tg=[v for v in groups.values() if tr[v[0]] and len(v)==4]; vg=[v for v in groups.values() if (not tr[v[0]]) and len(v)==4]
    tg=tg[:args.train_states]; vg=vg[:args.val_states]; print(f'M2.30B collector | 4-action states available train={len([v for v in groups.values() if tr[v[0]] and len(v)==4])} val={len([v for v in groups.values() if (not tr[v[0]]) and len(v)==4])} | using {len(tg)}/{len(vg)}',flush=True)
    out={k:[] for k in ['states','actions','next_states','mass','friction','obj_id','split']}; tstart=time.perf_counter()
    for oi in range(9):
        mass=MASSES[oi//3]; fric=FRICS[oi%3]; xml,_=object_xml(HALF,mass,fric,RGB); model=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(model); t0=time.perf_counter(); n=0
        for split,glist in [(1,tg),(0,vg)]:
            for rows in glist:
                st=S[rows[0]].astype(np.float64)
                for ai in range(4):
                    d.qpos[:]=st[:12]; d.qvel[:]=st[12:]; mujoco.mj_forward(model,d); d.ctrl[:]=A[rows[ai]]
                    for _ in range(25): mujoco.mj_step(model,d)
                    mujoco.mj_forward(model,d); nxt=np.concatenate([d.qpos,d.qvel]).astype(np.float32)
                    out['states'].append(st.astype(np.float32)); out['actions'].append(A[rows[ai]]); out['next_states'].append(nxt); out['mass'].append(mass); out['friction'].append(fric); out['obj_id'].append(oi); out['split'].append(split); n+=1
        print(f'obj {oi} mass={mass} fric={fric} transitions={n} ({time.perf_counter()-t0:.1f}s)',flush=True)
    arr={k:np.asarray(v) for k,v in out.items()}; args.out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.out,**arr); print(f'saved {args.out} transitions={len(arr["states"])} all_same_half={HALF} all_same_rgb={RGB} holdout={HOLDOUT} wall={time.perf_counter()-tstart:.1f}s',flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
