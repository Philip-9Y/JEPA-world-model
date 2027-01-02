"""M2.27: action-contrastive pixel JEPA on fixed multi-object RGB64 data.
Small step: group same current image with its 4 action outcomes; InfoNCE over
4 target latents + slower EMA target."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from experiments.m1_toy.models import normalized_mse, variance_regularizer
from .train_m2_23_pixel_jepa import VisualCNNER, VisualActionPredictor
from .train_m2_24_residual_visual_jepa import covariance_regularizer
from .train_m2_22_size_world import SPECS
from .reach_baseline import REPORTS_DIR, ROOT


def build_groups(data):
    cur=data['cur']; nxt=data['next']; act=data['actions']; sp=data['spec'].astype(np.int64); split=data['split'].astype(bool)
    g={}
    for i in range(len(cur)): g.setdefault(hashlib.sha1(cur[i].tobytes()).digest(),[]).append(i)
    rows=[v for v in g.values() if len(v)==4]
    print(f"M2.27 grouped transitions: total groups(any)->4-action groups={len(rows)} dropped={len(g)-len(rows)}",flush=True)
    cur_g=np.stack([cur[v] for v in rows]); nxt_g=np.stack([nxt[v] for v in rows]); act_g=np.stack([act[v] for v in rows]); sp_g=np.array([sp[v[0]] for v in rows]); split_g=np.array([bool(np.all(split[v])) for v in rows])
    return cur_g,nxt_g,act_g,sp_g,split_g


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=60); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',type=Path,default=REPORTS_DIR/'m2_27_contrastive_pixel_jepa_results.json'); ap.add_argument('--ckpt-dir',type=Path,default=ROOT/'experiments/m2_sim/runs'); ap.add_argument('--data',type=Path,default=ROOT/'experiments/m2_sim/data/m2_23_pixel_multiobject.npz'); ap.add_argument('--ema',type=float,default=.996); ap.add_argument('--scale',type=float,default=10.0)
    args=ap.parse_args(); args.ckpt_dir.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    z=np.load(args.data,allow_pickle=False); data={k:z[k] for k in z.files}; cg,ng,ag,spg,splitg=build_groups(data)
    seen_spec=np.array([SPECS[int(s)][5] for s in range(len(SPECS))]); train_g=np.nonzero(splitg)[0]; vs=np.nonzero((~splitg)&seen_spec[spg])[0]; vu=np.nonzero((~splitg)&~seen_spec[spg])[0]
    print(f"M2.27 groups: train={len(train_g)} val_seen={len(vs)} val_unseen={len(vu)} | EMA={args.ema} InfoNCE scale={args.scale} epochs={args.epochs}",flush=True)
    cur=torch.tensor(cg,dtype=torch.float32).permute(0,1,4,2,3)/255.; nxt=torch.tensor(ng,dtype=torch.float32).permute(0,1,4,2,3)/255.; actions=torch.tensor(ag,dtype=torch.float32); spec=torch.tensor(spg,dtype=torch.long)
    cur=cur.to(device); nxt=nxt.to(device); actions=actions.to(device); spec=spec.to(device); train_g=torch.tensor(train_g,device=device); vs=torch.tensor(vs,device=device); vu=torch.tensor(vu,device=device)
    rows=[]; tstart=time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed); enc=VisualCNNER().to(device); tgt=VisualCNNER().to(device); tgt.load_state_dict(enc.state_dict()); pred=VisualActionPredictor().to(device); opt=torch.optim.Adam(list(enc.parameters())+list(pred.parameters()),lr=8e-4,weight_decay=1e-4); t0=time.perf_counter()
        for ep in range(args.epochs):
            enc.train(); pred.train(); perm=train_g[torch.randperm(len(train_g),device=device)]; losses=[]; ces=[]; top1=[]
            for i in range(0,len(perm),32):
                g=perm[i:i+32]; z=enc(cur[g][:,0]); z_exp=z.unsqueeze(1).expand(-1,4,-1).reshape(-1,16); a=actions[g].reshape(-1,5)
                with torch.no_grad(): tn=tgt(nxt[g].reshape(-1,3,64,64)).reshape(-1,4,16)
                pz=pred(z_exp,a).reshape(-1,4,16)
                mse=normalized_mse(pz.reshape(-1,16),tn.reshape(-1,16))
                logits=torch.einsum('gid,gjd->gij',pz,tn)*args.scale; ce=F.cross_entropy(logits.reshape(-1,4),torch.arange(4,device=device).repeat(len(g)))
                loss=mse+0.5*ce+0.05*variance_regularizer(z)+0.01*covariance_regularizer(z); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach())); ces.append(float(ce.detach())); top1.append(float((logits.argmax(-1)==torch.arange(4,device=device)).float().mean()))
                with torch.no_grad():
                    for tp,op in zip(tgt.parameters(),enc.parameters()): tp.data.mul_(args.ema).add_(op.data,alpha=1-args.ema)
            if ep==0 or (ep+1)%10==0 or ep==args.epochs-1: print(f"contrastive_pixel_jepa seed {seed} epoch {ep+1:02d}/{args.epochs}: loss={np.mean(losses):.4f} ce={np.mean(ces):.3f} train_choice_acc={np.mean(top1):.3f}",flush=True)
        enc.eval(); tgt.eval(); pred.eval(); tsec=time.perf_counter()-t0
        def metrics(gids):
            with torch.no_grad():
                z=enc(cur[gids][:,0]); ze=z.unsqueeze(1).expand(-1,4,-1).reshape(-1,16); a=actions[gids].reshape(-1,5); tn=tgt(nxt[gids].reshape(-1,3,64,64)).reshape(-1,4,16); pz=pred(ze,a).reshape(-1,4,16); zc=tgt(cur[gids][:,0]);
                an=normalized_mse(pz.reshape(-1,16),tn.reshape(-1,16)); pn=normalized_mse(zc.unsqueeze(1).expand(-1,4,-1).reshape(-1,16),tn.reshape(-1,16)); sim=torch.einsum('gid,gjd->gij',pz,tn); acc=float((sim.argmax(-1)==torch.arange(4,device=device)).float().mean()); return {'action_nmse':float(an),'persistence_nmse':float(pn),'action_choice_acc':acc,'n_groups':int(len(gids))}
        ms=metrics(vs); mu=metrics(vu); per=[]
        for si,(name,half,mass,fric,rgb,seen) in enumerate(SPECS):
            ids=torch.nonzero((~torch.tensor(splitg,device=device))&(spec==si)).squeeze(1)
            if len(ids): per.append({'spec':si,'name':name,'seen':seen,**metrics(ids)})
        ckpt=args.ckpt_dir/f'm2_27_contrastive_pixel_jepa_seed{seed}.pt'; torch.save({'encoder':enc.state_dict(),'target_encoder':tgt.state_dict(),'predictor':pred.state_dict(),'config':{'latent':16,'image':64,'ema':args.ema,'scale':args.scale}},ckpt)
        rows.append({'seed':seed,'epochs':args.epochs,'train_seconds':tsec,'seen_val':ms,'unseen_val':mu,'per_spec':per,'checkpoint':str(ckpt.resolve().relative_to(ROOT.resolve())).replace('\\','/')})
        print(f"seed {seed}: seen action/persist={ms['action_nmse']:.5f}/{ms['persistence_nmse']:.5f} choiceacc={ms['action_choice_acc']:.2f} | unseen action/persist={mu['action_nmse']:.5f}/{mu['persistence_nmse']:.5f} choiceacc={mu['action_choice_acc']:.2f}",flush=True)
    payload={'stage':'M2.27','protocol':'reports/M2_27_动作对比视觉JEPA方案.md','scope':'small step: action-contrastive InfoNCE + slower EMA target on fixed RGB64; still only pixel action-consequence representation, NOT hidden mass/friction, NOT closed-loop/full C world model','seeds':args.seeds,'epochs':args.epochs,'ema':args.ema,'scale':args.scale,'results':rows,'all_seeds_action_beats_persistence_seen':all(r['seen_val']['action_nmse']<r['seen_val']['persistence_nmse'] for r in rows),'all_seeds_action_beats_persistence_unseen':all(r['unseen_val']['action_nmse']<r['unseen_val']['persistence_nmse'] for r in rows),'wall_seconds_total':time.perf_counter()-tstart}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(f"wrote {args.out} | seen_beats={payload['all_seeds_action_beats_persistence_seen']} unseen_beats={payload['all_seeds_action_beats_persistence_unseen']} | wall={payload['wall_seconds_total']:.1f}s",flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
