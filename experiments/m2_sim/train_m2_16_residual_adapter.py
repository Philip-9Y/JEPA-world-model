"""M2.16: train a residual adapter for multi-step rollouts on a FROZEN M2.5 predictor."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.m1_toy.models import normalized_mse
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, StateEncoder


class ResidualAdapter(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(21, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 16))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, z, a): return self.net(torch.cat([z, a], dim=-1))


def load_base(seed, device):
    ck = torch.load(ROOT / "experiments/m2_sim/runs" / f"m2_5_counterfactual_state_jepa_seed{seed}.pt", map_location="cpu", weights_only=False); cfg=ck["config"]
    enc=StateEncoder(23,cfg["latent_dim"],cfg["hidden"]).to(device); enc.load_state_dict(ck["encoder"]); enc.eval()
    tar=StateEncoder(23,cfg["latent_dim"],cfg["hidden"]).to(device); tar.load_state_dict(ck["target_encoder"]); tar.eval()
    pred=ActionStatePredictor(cfg["latent_dim"],5,cfg["hidden"]).to(device); pred.load_state_dict(ck["predictor"]); pred.eval()
    for p in list(enc.parameters())+list(tar.parameters())+list(pred.parameters()): p.requires_grad_(False)
    return ck, enc, tar, pred


@torch.no_grad()
def roll_metrics(enc, tar, pred, residual, TSn, TAn, TT, val_ep, base_only=False, adapter_mode=True):
    out={}
    for h in [1,2,3,5,8]:
        vals=[]
        for epi in val_ep:
            for g in range(0, 91-h):
                z=enc(TSn[epi*91+g].unsqueeze(0))
                for j in range(h):
                    an=TAn[epi*90+g+j].unsqueeze(0); b=pred(z,an)
                    if base_only or (not adapter_mode): z=b
                    else:
                        if j==0: z=b
                        else: z=F.normalize(b+residual(z,an),dim=-1)
                vals.append(float(normalized_mse(z,TT[epi*91+g+h].unsqueeze(0))))
        out[str(h)]={"mean_nmse":float(np.mean(vals)),"windows":len(vals)}
    return out


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=20); ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]); ap.add_argument("--out",type=Path,default=REPORTS_DIR/"m2_16_residual_results.json"); ap.add_argument("--ckpt-dir",type=Path,default=ROOT/"experiments/m2_sim/runs")
    args=ap.parse_args(); torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    branch=np.load(ROOT/"experiments/m2_sim/data/m2_5_counterfactual_transitions.npz",allow_pickle=False); S=branch["states"].astype(np.float32);SN=branch["next_states"].astype(np.float32);A=branch["actions"].astype(np.float32);trm=branch["is_train"].astype(bool)
    ep=np.load(ROOT/"experiments/m2_sim/data/m2_2_trajectories.npz",allow_pickle=False); meta=json.loads((REPORTS_DIR/"m2_2_dataset.json").read_text(encoding="utf-8")); tr_seeds=set(int(x) for x in meta["train_seeds"]); seeds=ep["seeds"].astype(int)
    TS=ep["obs"][:,:91].astype(np.float32).reshape(-1,23);TA=ep["actions"].astype(np.float32).reshape(-1,5); train_ep=[i for i,s in enumerate(seeds) if int(s) in tr_seeds];val_ep=[i for i,s in enumerate(seeds) if int(s) not in tr_seeds]
    print(f"M2.16 residual adapter ONLY | base/predictor/encoders FROZEN | train_ep={len(train_ep)} val_ep={len(val_ep)} train_states={len(TS)} | epochs={args.epochs} | 1-step=base exactly; depth>=1 uses base+residual",flush=True)
    rows=[]; started=time.perf_counter(); hist=[]
    for seed in args.seeds:
        base,enc,tar,pred=load_base(seed,device); means=base["state_mean"].to(device);stds=base["state_std"].to(device);am=base["action_mean"].to(device);ast=base["action_std"].to(device)
        TSn=(torch.from_numpy(TS).to(device)-means)/stds; TAn=(torch.from_numpy(TA).to(device)-am)/ast
        with torch.no_grad(): TT=tar(TSn); T0=enc(TSn)
        windows=[(i*91+g,i*90+g,h) for i in train_ep for g in range(0,91) for h in [2,3,5,8] if g+h<91]
        ws=torch.tensor([w[0] for w in windows],device=device);wa=torch.tensor([w[1] for w in windows],device=device);wh=torch.tensor([w[2] for w in windows],device=device)
        adapter=ResidualAdapter(64).to(device); opt=torch.optim.Adam(adapter.parameters(),lr=3e-4,weight_decay=1e-4); t0=time.perf_counter(); hist=[]
        for epoch in range(args.epochs):
            adapter.train(); perm=torch.randperm(len(windows),device=device); losses=[]; rnorms=[]
            for i in range(0,len(windows),128):
                idx=perm[i:i+128]; z=T0[ws[idx]]; lsum=0.0; cnt=0
                for j in range(8):
                    active=wh[idx]>j
                    if not active.any(): continue
                    an=TAn[wa[idx[active]]+j]
                    z_act=z[active]; b=pred(z_act,an)
                    if j==0: nz=b
                    else:
                        res=adapter(z_act,an); nz=F.normalize(b+res,dim=-1); rnorms.append(float(res.norm(dim=-1).mean().detach()))
                    z=z.clone(); z[active]=nz
                    tgt=TT[ws[idx[active]]+j+1]; l=normalized_mse(nz,tgt); lsum+=l*int(active.sum());cnt+=int(active.sum())
                loss=lsum/max(1,cnt); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            if epoch==0 or (epoch+1)%5==0 or epoch==args.epochs-1: print(f"adapter seed {seed} epoch {epoch+1:02d}/{args.epochs}: rollout_loss={np.mean(losses):.5f} residual_norm={np.mean(rnorms) if rnorms else 0:.4f}",flush=True)
            hist.append({"epoch":epoch+1,"rollout_loss":float(np.mean(losses))})
        adapter.eval(); tsec=time.perf_counter()-t0
        with torch.no_grad():
            base_roll=roll_metrics(enc,tar,pred,None,TSn,TAn,TT,val_ep,base_only=True)
            new_roll=roll_metrics(enc,tar,pred,adapter,TSn,TAn,TT,val_ep,base_only=False,adapter_mode=True)
            # M2.11 comparison
            m11=torch.load(ROOT/"experiments/m2_sim/runs/m2_11_multistep_jepa"/f"m2_5_counterfactual_state_jepa_seed{seed}.pt",map_location="cpu",weights_only=False);p11=ActionStatePredictor(16,5,128).to(device);p11.load_state_dict(m11["predictor"]);p11.eval();m11_roll=roll_metrics(enc,tar,p11,None,TSn,TAn,TT,val_ep,base_only=True)
            rat=torch.from_numpy(branch["is_train"]); Sbn=(torch.from_numpy(S).to(device)-means)/stds; SNbn=(torch.from_numpy(SN).to(device)-means)/stds; AAn=(torch.from_numpy(A).to(device)-am)/ast; tri=torch.nonzero(rat,as_tuple=False).squeeze(1).to(device); vai=torch.nonzero(~rat,as_tuple=False).squeeze(1).to(device)
            v=normalized_mse(pred(enc(Sbn[vai]),AAn[vai]),tar(SNbn[vai])); raw=float(v)/16
        ck=args.ckpt_dir/f"m2_16_residual_adapter_seed{seed}.pt"; torch.save({"adapter":adapter.state_dict(),"config":{"hidden":64},"base_jepa_seed":seed},ck)
        imp={str(h):bool(new_roll[str(h)]["mean_nmse"]<m11_roll[str(h)]["mean_nmse"]) for h in [2,3,5,8]}
        rows.append({"seed":seed,"epochs":args.epochs,"train_seconds":tsec,"one_step_base_rawMSE":raw,"one_step_ratio":1.0,"rollout_base":base_roll,"rollout_m2_11":m11_roll,"rollout_adapter":new_roll,"adapter_beats_m2_11":imp,"checkpoint":str(ck.relative_to(ROOT)).replace("\\","/"),"checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"adapter_params":int(sum(p.numel() for p in adapter.parameters()))})
        print(f"seed {seed}: 1step(base)=exact ratio1.0 raw={raw:.6f}; adapter beats M2.11 horizons>1: {imp}; h8 base/M2.11/adapter={base_roll['8']['mean_nmse']:.5f}/{m11_roll['8']['mean_nmse']:.5f}/{new_roll['8']['mean_nmse']:.5f}; train={tsec:.1f}s",flush=True)
    imp_all=all(r["adapter_beats_m2_11"].get(h,False) for r in rows for h in ["2","3","5","8"])
    payload={"stage":"M2.16a","protocol":"reports/M2_16_多步残差适配器方案.md","scope":"frozen M2.5 state JEPA encoder/target/predictor + new trainable residual adapter for future multi-step rollouts; one-step prediction uses base exactly; NOT CEM/RL/real robot","base":"M2.5 predictor frozen; first step in rollout uses base, later steps normalize(base+residual)","adapter":"21->64->64->16 zero-init last layer; params="+str(rows[0]['adapter_params']),"seeds":args.seeds,"epochs":args.epochs,"one_step_ratio_all_seeds":1.0,"one_step_threshold_passed":True,"all_adapter_beats_m2_11_horizons_gt1_all_seeds":imp_all,"results":rows,"wall_seconds_total":time.perf_counter()-started}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(f"wrote {args.out} | adapter beats M2.11 h>1 all seeds={imp_all} | wall={payload['wall_seconds_total']:.1f}s",flush=True)
    return 0


if __name__=="__main__": raise SystemExit(main())
