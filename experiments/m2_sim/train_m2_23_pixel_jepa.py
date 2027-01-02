"""M2.23: multi-object pixel JEPA from real MuJoCo RGB; hold out 2 unseen objects."""
from __future__ import annotations
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from experiments.m1_toy.models import normalized_mse, variance_regularizer
from .grasp_baseline import build_grasp_xml, CAM_AZIMUTH, CAM_DISTANCE, CAM_ELEVATION, CAM_LOOKAT
from .train_m2_22_size_world import SPECS, object_xml
from .reach_baseline import REPORTS_DIR, ROOT


class VisualCNNER(nn.Module):
    def __init__(self, latent=16):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3,16,4,2,1), nn.SiLU(), nn.Conv2d(16,32,4,2,1), nn.SiLU(), nn.Conv2d(32,32,3,2,1), nn.SiLU(), nn.Flatten(), nn.Linear(32*8*8,128), nn.SiLU(), nn.Linear(128,latent))
    def forward(self,x): return F.normalize(self.net(x), dim=-1)


class VisualActionPredictor(nn.Module):
    def __init__(self, latent=16, hidden=64):
        super().__init__(); self.net=nn.Sequential(nn.Linear(latent+5,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,latent))
    def forward(self,z,a): return F.normalize(self.net(torch.cat([z,a],dim=-1)),dim=-1)


def render_dataset(n_train_states=128, n_seen_val=64, n_unseen_val=64):
    d=np.load(ROOT/'experiments/m2_sim/data/m2_22_size_variants.npz',allow_pickle=False)
    S=d['states'].astype(np.float32); N=d['next_states'].astype(np.float32); A=d['actions'].astype(np.float32); sp=d['spec'].astype(np.int64); split=d['split'].astype(bool)
    # dedupe by unique state within each spec/split and choose deterministic evenly spaced indices
    picks={'train':[], 'val':[]}; state_imgs=[]; next_imgs=[]; actions=[]; specs=[]; splits=[]
    from mujoco.rendering.classic.renderer import Renderer
    for si,(name,half,mass,fric,rgb,seen) in enumerate(SPECS):
        delta=half-.035; xml,_=object_xml(half,mass,fric,rgb); model=mujoco.MjModel.from_xml_string(xml); dat=mujoco.MjData(model); rend=Renderer(model,height=64,width=64); cam=mujoco.MjvCamera(); cam.lookat[:]=CAM_LOOKAT; cam.distance=CAM_DISTANCE; cam.azimuth=CAM_AZIMUTH; cam.elevation=CAM_ELEVATION
        for mode,mask in [('train',split),('val',~split)]:
            if mode=='train' and not seen: continue
            if mode=='val' and not seen and len(specs): pass
            idx=np.nonzero((sp==si)&mask)[0]; chosen=idx[:n_train_states*4 if mode=='train' else (n_seen_val if seen else n_unseen_val)*4]
            # sample unique transition rows deterministically (already ordered, take every 4th base state first occurrence)
            seen_states=set(); chosen2=[]
            for ii in chosen:
                key=tuple(S[ii].tolist())
                if key in seen_states: continue
                seen_states.add(key)
                lim=n_train_states if mode=='train' else (n_seen_val if seen else n_unseen_val)
                if len(seen_states)<=lim: chosen2.extend(idx[ (idx//4)==(ii//4) ] if False else [])
                # simpler: take transitions whose state matches and any action; rows may not be contiguous in spec; use all rows with same state tuple
                if len(seen_states)<=lim: pass
            # robust: pick rows for selected unique state keys via mapping
            pos_by_state={}
            for ii in idx: pos_by_state.setdefault(tuple(S[ii].tolist()),[]).append(ii)
            keys=list(pos_by_state.keys())[: (n_train_states if mode=='train' else (n_seen_val if seen else n_unseen_val))]
            for k in keys:
                for ii in pos_by_state[k]:
                    cur=S[ii].copy(); nxt=N[ii].copy()
                    q=dat.qpos.copy(); q[:12]=cur[:12]; q[2]+=delta; dat.qpos[:]=q; dat.qvel[:]=0; mujoco.mj_forward(model,dat); rend.update_scene(dat,camera=cam); img=rend.render().astype(np.uint8); state_imgs.append(img)
                    q[:12]=nxt[:12]; q[2]+=delta; dat.qpos[:]=q; mujoco.mj_forward(model,dat); rend.update_scene(dat,camera=cam); img2=rend.render().astype(np.uint8); next_imgs.append(img2)
                    actions.append(A[ii]); specs.append(si); splits.append(1 if mode=='train' else 0)
        print(f"rendered spec {si} {name} seen={seen}; cumulative transitions={len(actions)}",flush=True)
        rend.close()  # release GL context; without this, subsequent MuJoCo Renderer instances return black images
    return {'cur':np.asarray(state_imgs),'next':np.asarray(next_imgs),'actions':np.asarray(actions),'spec':np.asarray(specs),'split':np.asarray(splits)}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=25); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_23_pixel_jepa_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs'); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_23_pixel_multiobject.npz'); ap.add_argument('--reuse-data',action='store_true')
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.data.exists() and args.reuse_data:
        z=np.load(args.data,allow_pickle=False); data={k:z[k] for k in z.files}
    else:
        data=render_dataset(); args.data.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.data,**data)
    cur=torch.tensor(data['cur'],dtype=torch.float32).permute(0,3,1,2)/255.; nxt=torch.tensor(data['next'],dtype=torch.float32).permute(0,3,1,2)/255.; actions=torch.tensor(data['actions'],dtype=torch.float32); specs=torch.tensor(data['spec'],dtype=torch.long); split=torch.tensor(data['split'],dtype=torch.bool)
    train_idx=torch.nonzero(split).squeeze(1); val_seen=torch.nonzero((~split)&torch.tensor([SPECS[int(i)][5] for i in data['spec']],dtype=torch.bool)).squeeze(1); val_unseen=torch.nonzero((~split)&~torch.tensor([SPECS[int(i)][5] for i in data['spec']],dtype=torch.bool)).squeeze(1)
    train_idx=train_idx.to(device); val_seen=val_seen.to(device); val_unseen=val_unseen.to(device)
    cur=cur.to(device); nxt=nxt.to(device); actions=actions.to(device); specs=specs.to(device); split=split.to(device)
    print(f"M2.23 ALL_PIXEL_JEPA | device={device} transitions total={len(cur)} train={len(train_idx)} val_seen={len(val_seen)} val_unseen={len(val_unseen)} | 64x64 RGB; no object descriptor fed; EMA target; action-conditioned latent loss",flush=True)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed); enc=VisualCNNER().to(device); tgt=VisualCNNER().to(device); tgt.load_state_dict(enc.state_dict()); pred=VisualActionPredictor().to(device); opt=torch.optim.Adam(list(enc.parameters())+list(pred.parameters()),lr=1e-3,weight_decay=1e-4); t0=time.perf_counter()
        for ep in range(args.epochs):
            enc.train(); pred.train(); perm=train_idx[torch.randperm(len(train_idx),device=device)]; losses=[]
            for i in range(0,len(perm),64):
                ii=perm[i:i+64]; z=enc(cur[ii].to(device)); a=actions[ii].to(device)
                with torch.no_grad(): zt=tgt(nxt[ii].to(device))
                pz=pred(z,a); loss=normalized_mse(pz,zt)+0.05*variance_regularizer(z); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
                with torch.no_grad():
                    for tp,op in zip(tgt.parameters(),enc.parameters()): tp.data.mul_(.99).add_(op.data,alpha=.01)
            if ep==0 or (ep+1)%5==0 or ep==args.epochs-1: print(f"pixel_jepa seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={np.mean(losses):.5f}",flush=True)
        enc.eval(); tgt.eval(); pred.eval(); tsec=time.perf_counter()-t0
        def metrics(idx):
            with torch.no_grad():
                z=enc(cur[idx].to(device)); a=actions[idx].to(device); tnext=tgt(nxt[idx].to(device)); zcur=tgt(cur[idx].to(device)); pz=pred(z,a)
                return {'action_nmse':float(normalized_mse(pz,tnext)),'persistence_nmse':float(normalized_mse(zcur,tnext)),'n':int(len(idx))}
        ms=metrics(val_seen); mu=metrics(val_unseen); per=[]
        for si,(name,half,mass,fric,rgb,seen) in enumerate(SPECS):
            ids=torch.nonzero((~split)&(specs==si)).squeeze(1)
            if len(ids):
                mm=metrics(ids); per.append({'spec':si,'name':name,'seen':seen,**mm})
        ckpt=args.ckpt_dir/f'm2_23_pixel_jepa_seed{seed}.pt'; torch.save({'encoder':enc.state_dict(),'target_encoder':tgt.state_dict(),'predictor':pred.state_dict(),'config':{'latent_dim':16,'image':64}},ckpt)
        rows.append({'seed':seed,'epochs':args.epochs,'train_seconds':tsec,'seen_val':ms,'unseen_val':mu,'per_spec':per,'checkpoint':str(ckpt.resolve().relative_to(ROOT.resolve())).replace('\\','/'),'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest()})
        print(f"seed {seed}: seen action/persist={ms['action_nmse']:.5f}/{ms['persistence_nmse']:.5f} | unseen action/persist={mu['action_nmse']:.5f}/{mu['persistence_nmse']:.5f}",flush=True)
        print('  per-spec: '+ ' | '.join(f"{x['name']}{'(unseen)' if not x['seen'] else ''}: {x['action_nmse']:.4f}/{x['persistence_nmse']:.4f}" for x in per),flush=True)
    payload={'stage':'M2.23','protocol':'reports/M2_23_多物体像素JEPA方案.md','scope':'C1 first multi-object pixel JEPA from real MuJoCo RGB64; action-conditioned latent prediction; EMA target; train on 4 seen specs, test seen+2 unseen object specs; no object descriptor or attribute labels fed; NOT closed-loop/RL/CEM/real robot','image_shape':[64,64,3],'transitions_total':int(len(cur)),'train_transitions':int(len(train_idx)),'val_seen_transitions':int(len(val_seen)),'val_unseen_transitions':int(len(val_unseen)),'seeds':args.seeds,'epochs':args.epochs,'results':rows,'all_seeds_action_beats_persistence_seen':all(r['seen_val']['action_nmse']<r['seen_val']['persistence_nmse'] for r in rows),'all_seeds_action_beats_persistence_unseen':all(r['unseen_val']['action_nmse']<r['unseen_val']['persistence_nmse'] for r in rows),'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(f"wrote {args.out} | seen_action_beats_persist={payload['all_seeds_action_beats_persistence_seen']} unseen={payload['all_seeds_action_beats_persistence_unseen']} | wall={payload['wall_seconds_total']:.1f}s",flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
