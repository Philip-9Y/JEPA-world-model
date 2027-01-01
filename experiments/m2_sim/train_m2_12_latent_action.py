"""M2.12a: train a 4-action prior on FROZEN state-JEPA target latents.

This small prior is for scoring future actions inside multi-step latent beam MPC;
it does not replace SkillGateNet on real state and does not update the JEPA.
"""
from __future__ import annotations

import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_7_readiness import binary_metrics


class LatentActionPriorNet(nn.Module):
    def __init__(self, latent_dim: int = 16, hidden: int = 64, n_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_actions))
    def forward(self, z): return self.net(z)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_12_latent_action_results.json"); ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "experiments/m2_sim/runs"); ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2]); ap.add_argument("--jepa-dir", type=Path, default=ROOT / "experiments/m2_sim/runs")
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(ROOT / "experiments/m2_sim/data/m2_9_policy_bc_dataset.npz", allow_pickle=False); S = d["states"].astype(np.float32); A = d["actions"].astype(np.int64); tr = d["is_train"].astype(bool); tr_idx = np.nonzero(tr)[0]; va_idx = np.nonzero(~tr)[0]
    print(f"M2.12a latent-action prior | device={device} train={len(tr_idx)} val={len(va_idx)} action classes={np.bincount(A[tr]).tolist()} | latent=16 frozen JEPA target | params expected=5508", flush=True)
    rows=[]; started=time.perf_counter(); torch.manual_seed(0); np.random.seed(0)
    for seed in args.seeds:
        jp = torch.load(args.jepa_dir / f"m2_5_counterfactual_state_jepa_seed{seed}.pt", map_location="cpu", weights_only=False); cfg=jp["config"]
        from .train_m2_2 import StateEncoder
        target = StateEncoder(23, latent_dim=cfg["latent_dim"], hidden=cfg["hidden"]).to(device); target.load_state_dict(jp["target_encoder"]); target.eval()
        for p in target.parameters(): p.requires_grad_(False)
        with torch.no_grad():
            X=(torch.from_numpy(S).to(device)-jp["state_mean"].to(device))/jp["state_std"].to(device); Z=target(X).cpu().numpy()
        ztr=torch.from_numpy(Z[tr_idx]).to(device); ytr=torch.from_numpy(A[tr_idx]).to(device); zva=torch.from_numpy(Z[va_idx]).to(device); yva_np=A[va_idx]
        torch.manual_seed(seed); np.random.seed(seed); model=LatentActionPriorNet(16,64,4).to(device); nparams=int(sum(p.numel() for p in model.parameters())); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); lossfn=nn.CrossEntropyLoss(); t0=time.perf_counter(); hist=[]
        for epoch in range(args.epochs):
            model.train(); perm=torch.randperm(len(ztr),device=device); losses=[]
            for i in range(0,len(ztr),64):
                idx=perm[i:i+64]; logits=model(ztr[idx]); loss=lossfn(logits,ytr[idx]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad(): logits=model(zva); pred=logits.argmax(1).cpu().numpy(); acc=float((pred==yva_np).mean()); cm=np.zeros((4,4),dtype=int)
            for t,p in zip(yva_np,pred): cm[int(t),int(p)]+=1
            recalls=[float(cm[c,c]/max(1,cm[c].sum())) for c in range(4)]
            if epoch==0 or (epoch+1)%30==0 or epoch==args.epochs-1:
                print(f"prior seed{seed} epoch {epoch+1:03d}/{args.epochs}: train_loss={np.mean(losses):.4f} val_acc={acc*100:.2f}% macro_recall={np.mean(recalls)*100:.2f}% per_class_recall={[round(x*100,1) for x in recalls]}", flush=True)
            hist.append({"epoch":epoch+1,"train_loss":float(np.mean(losses)),"val_acc":acc,"macro_recall":float(np.mean(recalls))})
        model.eval(); elapsed=time.perf_counter()-t0
        with torch.no_grad(): logits=model(zva); pred=logits.argmax(1).cpu().numpy(); acc=float((pred==yva_np).mean()); cm=np.zeros((4,4),dtype=int)
        for t,p in zip(yva_np,pred): cm[int(t),int(p)]+=1
        recalls=[float(cm[c,c]/max(1,cm[c].sum())) for c in range(4)]
        ck=args.ckpt_dir/f"m2_12_latent_action_seed{seed}.pt"; torch.save({"state_dict":model.state_dict(),"config":{"latent_dim":16,"hidden":64,"n_actions":4},"jepa_seed":seed,"jepa_checkpoint_sha256":hashlib.sha256((args.jepa_dir/f"m2_5_counterfactual_state_jepa_seed{seed}.pt").read_bytes()).hexdigest()},ck)
        rows.append({"seed":seed,"params":nparams,"epochs":args.epochs,"train_seconds":elapsed,"val_acc":acc,"macro_recall":float(np.mean(recalls)),"per_class_recall":recalls,"confusion_matrix":cm.tolist(),"history":hist,"checkpoint":str(ck.relative_to(ROOT)).replace("\\","/"),"checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest()})
        print(f"prior seed{seed} final: val_acc={acc*100:.2f}% macro_recall={np.mean(recalls)*100:.2f}% params={nparams} train={elapsed:.2f}s", flush=True)
    payload={"stage":"M2.12a","protocol":"reports/M2_12_多步束搜索潜空间MPC方案.md","scope":"latent action prior read frozen JEPA target latent; trained for future-action scoring in multi-step beam MPC; not a policy on real state/replacement for SkillGate; not RL; does not update JEPA","input":"16-d frozen JEPA target latent from real state23","output":"4 action logits (hover,descend,close,lift)","loss":"CrossEntropyLoss","optimizer":"Adam lr1e-3 weight_decay1e-4","seeds":args.seeds,"epochs":args.epochs,"train_n":int(len(tr_idx)),"val_n":int(len(va_idx)),"params":rows[0]["params"],"results":rows,"mean_val_acc":float(np.mean([r["val_acc"] for r in rows])),"mean_macro_recall":float(np.mean([r["macro_recall"] for r in rows])),"accept_macro_recall_ge_70pct":bool(np.mean([r["macro_recall"] for r in rows])>=0.70),"wall_seconds_total":time.perf_counter()-started}
    args.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(f"wrote {args.out} | mean val_acc={payload['mean_val_acc']*100:.2f}% macro_recall={payload['mean_macro_recall']*100:.2f}% accept>=70%={payload['accept_macro_recall_ge_70pct']} | wall={payload['wall_seconds_total']:.1f}s", flush=True)
    return 0


if __name__=="__main__": raise SystemExit(main())
