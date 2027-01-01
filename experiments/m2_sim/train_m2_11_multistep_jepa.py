"""M2.11a: fine-tune state-JEPA predictor on real multi-step teacher rollouts.

Frozen M2.5 online/target encoders. Predictor initialized from M2.5 checkpoint and
fine-tuned with one-step branch replay + multi-step open-loop latent rollout loss
on M2.2a REAL trajectories (actual 5-d servo actions, train/val episode seeds).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.m1_toy.models import normalized_mse
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, StateEncoder


def load_ckpt(seed: int, device):
    p = ROOT / "experiments/m2_sim/runs" / f"m2_5_counterfactual_state_jepa_seed{seed}.pt"
    d = torch.load(p, map_location="cpu", weights_only=False); cfg = d["config"]
    enc = StateEncoder(23, latent_dim=cfg["latent_dim"], hidden=cfg["hidden"]).to(device); enc.load_state_dict(d["encoder"]); enc.eval()
    target = StateEncoder(23, latent_dim=cfg["latent_dim"], hidden=cfg["hidden"]).to(device); target.load_state_dict(d["target_encoder"]); target.eval()
    pred = ActionStatePredictor(latent_dim=cfg["latent_dim"], action_dim=5, hidden=cfg["hidden"]).to(device); pred.load_state_dict(d["predictor"]); pred.eval()
    for p in list(enc.parameters()) + list(target.parameters()): p.requires_grad_(False)
    return d, enc, target, pred


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--traj-weight", type=float, default=1.0); ap.add_argument("--anchor-weight", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_11_multistep_results.json"); ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "experiments/m2_sim/runs/m2_11_multistep_jepa")
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    branch = np.load(ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz", allow_pickle=False); S = branch["states"].astype(np.float32); SA = branch["actions"].astype(np.float32); SN = branch["next_states"].astype(np.float32); trm = branch["is_train"].astype(bool)
    ep = np.load(ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz", allow_pickle=False); meta = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8")); tr_seeds = set(int(x) for x in meta["train_seeds"]); seeds = ep["seeds"].astype(int)
    TS = ep["obs"][:, :91].astype(np.float32).reshape(-1, 23); TA = ep["actions"].astype(np.float32).reshape(-1, 5); train_ep = [i for i, s in enumerate(seeds) if int(s) in tr_seeds]; val_ep = [i for i, s in enumerate(seeds) if int(s) not in tr_seeds]
    print(f"M2.11a fine-tune predictor ONLY | device={device} frozen online/target encoders | M2.2 real trajectories episodes train={len(train_ep)} val={len(val_ep)} states={len(TS)} | branch train={int(trm.sum())} | epochs={args.epochs} batch={args.batch} lr={args.lr} traj_weight={args.traj_weight}", flush=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True); rows = []; started = time.perf_counter(); horizons = [1, 2, 3, 5, 8]; train_h = [2, 3, 5, 8]; maxh = 8
    for seed in args.seeds:
        base, enc, target, orig_pred = load_ckpt(seed, device); pred = ActionStatePredictor(latent_dim=base["config"]["latent_dim"], action_dim=5, hidden=base["config"]["hidden"]).to(device); pred.load_state_dict(base["predictor"]); pred.train()
        means = base["state_mean"].to(device); stds = base["state_std"].to(device); am = base["action_mean"].to(device); ast = base["action_std"].to(device)
        Sbn = (torch.from_numpy(S).to(device) - means) / stds; SNbn = (torch.from_numpy(SN).to(device) - means) / stds; SAn = (torch.from_numpy(SA).to(device) - am) / ast; tri = torch.from_numpy(np.nonzero(trm)[0]).to(device)
        with torch.no_grad():
            bz_tr = enc(Sbn[tri]); bzt_tr = target(SNbn[tri]); ba_tr = SAn[tri]
            banchor = orig_pred(bz_tr, ba_tr).detach() if args.anchor_weight > 0 else None
        TSn = (torch.from_numpy(TS).to(device) - means) / stds; TAn = (torch.from_numpy(TA).to(device) - am) / ast
        with torch.no_grad(): TT = target(TSn); T0 = enc(TSn)
        # actual multi-step windows from train episodes only
        windows = [(i * 91 + g, i * 90 + g, h) for i in train_ep for g in range(0, 91) for h in train_h if g + h < 91]
        w_state = torch.tensor([w[0] for w in windows], device=device); w_act0 = torch.tensor([w[1] for w in windows], device=device); w_h = torch.tensor([w[2] for w in windows], device=device)
        # all action sequences/index targets are valid because g+h<91
        opt = torch.optim.Adam(pred.parameters(), lr=args.lr, weight_decay=1e-4)
        hist = []; t0 = time.perf_counter()
        for epoch in range(args.epochs):
            pred.train(); perm = torch.randperm(len(tri), device=device); l1s = []
            for i in range(0, len(tri), 256):
                idx = perm[i:i + 256]; pred_one = pred(bz_tr[idx], ba_tr[idx]); loss = normalized_mse(pred_one, bzt_tr[idx])
                if banchor is not None:
                    anchor_loss = normalized_mse(pred_one, banchor[idx]); loss = loss + args.anchor_weight * anchor_loss
                opt.zero_grad(); loss.backward(); opt.step(); l1s.append(float(normalized_mse(pred_one.detach(), bzt_tr[idx])))
            permw = torch.randperm(len(windows), device=device); lms = []
            for i in range(0, len(windows), args.batch):
                idx = permw[i:i + args.batch]; gi = idx.cpu().numpy(); z = T0[w_state[idx]]; loss_sum = 0.0; cnt = 0
                for j in range(maxh):
                    active = w_h[idx] > j
                    if not active.any(): continue
                    acts = TAn[w_act0[idx[active]] + j]
                    nz = pred(z[active], acts); z = z.clone(); z[active] = nz
                    tgt = TT[w_state[idx[active]] + j + 1]
                    l = normalized_mse(nz, tgt); loss_sum = loss_sum + l * int(active.sum()); cnt += int(active.sum())
                lm = loss_sum / max(1, cnt); loss = lm * args.traj_weight; opt.zero_grad(); loss.backward(); opt.step(); lms.append(float(lm.detach()))
            hist.append({"epoch": epoch+1, "one_step_loss": float(np.mean(l1s)), "multistep_loss": float(np.mean(lms))})
            if epoch == 0 or (epoch+1) % 10 == 0 or epoch == args.epochs - 1: print(f"JEPAseed {seed} epoch {epoch+1:02d}/{args.epochs}: one_step_nmse={np.mean(l1s):.6f} multistep_rollout_nmse={np.mean(lms):.6f}", flush=True)
        train_sec = time.perf_counter() - t0; pred.eval()
        # one-step held-out branch metric and persistence/ignore reference values from original model
        with torch.no_grad():
            va = ~torch.from_numpy(trm).to(device); z_bva = enc(Sbn[va]); znext_va = target(SNbn[va]); new_action = float(normalized_mse(pred(z_bva, SAn[va]), znext_va)); orig_action = float(normalized_mse(orig_pred(z_bva, SAn[va]), znext_va)); persist = float(normalized_mse(z_bva, znext_va))
            # evaluate rollouts for orig and fine-tuned; use same horizon windows
            def rollouts(model):
                out = {}
                for h in horizons:
                    vals = []
                    for epi in val_ep:
                        for g in range(0, 91 - h):
                            zz = enc(TSn[epi*91+g].unsqueeze(0))
                            for j in range(h): zz = model(zz, TAn[epi*90+g+j].unsqueeze(0))
                            vals.append(float(normalized_mse(zz, TT[epi*91+g+h].unsqueeze(0))))
                    if vals: out[str(h)] = {"mean_nmse": float(np.mean(vals)), "windows": len(vals)}
                return out
            orig_roll = rollouts(orig_pred); new_roll = rollouts(pred)
        ck = dict(base); ck["predictor"] = pred.state_dict(); ck["m2_11"] = {"base_predictor": "M2.5 seed" + str(seed), "epochs": args.epochs, "lr": args.lr, "traj_weight": args.traj_weight, "encoders_frozen": True}; outck = args.ckpt_dir / f"m2_5_counterfactual_state_jepa_seed{seed}.pt"; torch.save(ck, outck)
        improved = {h: bool(new_roll[h]["mean_nmse"] < orig_roll[h]["mean_nmse"]) for h in new_roll if str(h) != "1"}
        rows.append({"seed": seed, "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "traj_weight": args.traj_weight, "anchor_weight": args.anchor_weight, "train_seconds": train_sec, "one_step_val": {"original_m2_5_nmse": orig_action, "finetuned_m2_11_nmse": new_action, "persistence_nmse": persist, "raw_mse_original": orig_action / 16, "raw_mse_finetuned": new_action / 16, "ratio_to_original": new_action / orig_action}, "rollout": {"original_m2_5": orig_roll, "finetuned_m2_11": new_roll}, "improved_horizons_gt1": improved, "train_windows": len(windows), "state_train_episodes": len(train_ep), "val_episodes": len(val_ep), "history": hist, "checkpoint": str(outck.resolve().relative_to(ROOT.resolve())).replace("\\", "/"), "checkpoint_sha256": __import__("hashlib").sha256(outck.read_bytes()).hexdigest(), "predictor_params": int(sum(p.numel() for p in pred.parameters()))})
        print(f"JEPAseed {seed} final: one-step orig={orig_action:.6f} new={new_action:.6f} persist={persist:.6f}; rollout orig/new:", " ".join(f"h{h}={orig_roll[str(h)]['mean_nmse']:.5f}/{new_roll[str(h)]['mean_nmse']:.5f}" for h in horizons), f"train={train_sec:.1f}s", flush=True)
    all_imp = all(r["improved_horizons_gt1"].get(str(h), False) for r in rows for h in [2,3,5,8]); all_one = all(r["one_step_val"]["finetuned_m2_11_nmse"] <= r["one_step_val"]["original_m2_5_nmse"] * 1.5 for r in rows); all_better_baselines = all(r["one_step_val"]["finetuned_m2_11_nmse"] < r["one_step_val"]["persistence_nmse"] for r in rows)
    all_one_threshold = all(r["one_step_val"]["ratio_to_original"] <= 1.5 for r in rows)
    payload = {"stage": "M2.11a" if args.anchor_weight == 0 and args.traj_weight == 1.0 else "M2.13a", "protocol": "reports/M2_11_多步JEPA预测器微调方案.md" if args.anchor_weight == 0 and args.traj_weight == 1.0 else "reports/M2_13_多步保留一步泛化方案.md", "scope": "fine-tune ONLY action-conditioned state-JEPA predictor on real multi-step teacher trajectory rollouts + counterfactual one-step replay; online/target encoders frozen from M2.5; new checkpoints separate; NOT new encoder/world model from scratch or CEM/MPC/RL", "seeds": args.seeds, "epochs": args.epochs, "batch_size": args.batch, "lr": args.lr, "traj_weight": args.traj_weight, "anchor_weight": args.anchor_weight, "anchor": "original M2.5 predictor on one-step counterfactual train batch, stop-grad; optional distillation anchor" if args.anchor_weight > 0 else None, "predictor_params": rows[0]["predictor_params"], "encoders_frozen": True, "train_windows_per_seed": rows[0]["train_windows"], "val_episodes": rows[0]["val_episodes"], "results": rows, "all_horizons_gt1_improved_all_seeds": all_imp, "one_step_not_degraded_gt_1p5x_all_seeds": all_one, "all_one_step_better_than_persistence": all_better_baselines, "wall_seconds_total": time.perf_counter() - started}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | horizons>1 all improved={all_imp}; one-step no>1.5x degrade={all_one}; one-step better persistence={all_better_baselines} | wall={payload['wall_seconds_total']:.1f}s", flush=True)
    print(f"stage={payload['stage']} | per-seed one-step ratio to original: {[round(r['one_step_val']['ratio_to_original'],3) for r in rows]} | rawMSE new: {[round(r['one_step_val']['raw_mse_finetuned'],6) for r in rows]} | pre-written one-step <=1.5x per seed: {all_one_threshold}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
