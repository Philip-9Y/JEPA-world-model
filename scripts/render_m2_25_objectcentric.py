"""M2.25b data: object-centric 128x128 MuJoCo RGB of six objects."""
from __future__ import annotations
import argparse, hashlib, random
from pathlib import Path
import numpy as np, mujoco
from mujoco.rendering.classic.renderer import Renderer
from experiments.m2_sim.train_m2_22_size_world import SPECS, object_xml
from experiments.m2_sim.reach_baseline import ROOT


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--per-spec',type=int,default=96); ap.add_argument('--out',type=Path,default=ROOT/'experiments/m2_sim/data/m2_25_objectcentric_rgb.npz'); args=ap.parse_args()
    d=np.load(ROOT/'experiments/m2_sim/data/m2_22_size_variants.npz',allow_pickle=False); S=d['states']; sp=d['spec'].astype(np.int64)
    imgs=[]; labels=[]; idxs=[]; rng=random.Random(25)
    for si,(name,half,mass,fric,rgb,seen) in enumerate(SPECS):
        # one row per unique state in this spec, sampled deterministically
        seen_states={}; uniq=[]
        for i in np.nonzero(sp==si)[0].tolist():
            key=S[i].tobytes()
            if key in seen_states: continue
            seen_states[key]=i; uniq.append(i)
        rng.shuffle(uniq); pick=uniq[:args.per_spec]
        xml,_=object_xml(half,mass,fric,rgb); m=mujoco.MjModel.from_xml_string(xml); dat=mujoco.MjData(m); rend=Renderer(m,height=128,width=128); cam=mujoco.MjvCamera()
        for i in pick:
            st=S[i].astype(np.float64).copy(); q=dat.qpos.copy(); q[:12]=st[:12]; q[2]+=half-.035; dat.qpos[:]=q; dat.qvel[:]=0; mujoco.mj_forward(m,dat)
            cam.lookat[:]=q[:3]; cam.distance=.34; cam.azimuth=140; cam.elevation=-27
            rend.update_scene(dat,camera=cam); imgs.append(rend.render().copy()); labels.append(si); idxs.append(i)
        rend.close(); print('rendered',si,name,len(pick),flush=True)
    imgs=np.asarray(imgs); labels=np.asarray(labels,dtype=np.int64)
    # deterministic image-hash split per class 80/20; save a boolean train mask
    rng=random.Random(25); train=np.zeros(len(imgs),dtype=bool)
    for si in range(len(SPECS)):
        ii=[i for i in range(len(imgs)) if labels[i]==si]; rng.shuffle(ii); n=max(1,int(round(len(ii)*.8))); train[ii[:n]]=True
    args.out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.out,cur=imgs,spec=labels,train_mask=train); print('saved',args.out,'images',len(imgs),'train',int(train.sum()),'test',int((~train).sum()),flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
