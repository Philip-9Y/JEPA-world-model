"""M2.5b: train state JEPA dynamics on real counterfactual branches (17,280 train transitions)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.m1_toy.models import normalized_mse, variance_regularizer
from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_2 import ActionStatePredictor, StateEncoder, _train_ignore_predictor


def main() -> int:
    parser = argparse.ArgumentParser(description="Train M2.5 state JEPA on counterfactual branch transitions")
    parser.add_argument("--data", type=Path, default=ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "m2_5_counterfactual_state_results.json")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(args.data, allow_pickle=False)
    S = raw["states"].astype(np.float32); A = raw["actions"].astype(np.float32); SN = raw["next_states"].astype(np.float32); trmask = raw["is_train"].astype(bool); aindex = raw["action_index"]
    st = torch.from_numpy(S).to(device); aa_raw = torch.from_numpy(A).to(device); sn = torch.from_numpy(SN).to(device)
    tr_t = torch.from_numpy(np.nonzero(trmask)[0]).to(device); va_t = torch.from_numpy(np.nonzero(~trmask)[0]).to(device)
    s_mean = st[tr_t].mean(0); s_std = st[tr_t].std(0).clamp_min(1e-3)
    a_mean = aa_raw[tr_t].mean(0); a_std = aa_raw[tr_t].std(0).clamp_min(1e-3)
    st_n = (st - s_mean) / s_std; aa = (aa_raw - a_mean) / a_std; sn_n = (sn - s_mean) / s_std
    st_tr, st_va = st_n[tr_t], st_n[va_t]
    aa_tr, aa_va = aa[tr_t], aa[va_t]
    sn_tr, sn_va = sn_n[tr_t], sn_n[va_t]
    aindex_np = aindex.astype(np.int64); trmask_np = trmask; va_idx_np = np.nonzero(~trmask)[0]; tr_idx_np = np.nonzero(trmask)[0]
    print(f"device={device} | train={int(trmask.sum())} val={int((~trmask).sum())} | hidden={args.hidden} epochs={args.epochs} seeds={args.seeds} | counterfactual branches", flush=True)
    started = time.perf_counter(); rows = []
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        encoder = StateEncoder(23, latent_dim=16, hidden=args.hidden).to(device)
        target = copy.deepcopy(encoder).to(device)
        for p in target.parameters(): p.requires_grad_(False)
        predictor = ActionStatePredictor(latent_dim=16, action_dim=5, hidden=args.hidden).to(device)
        opt = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=1e-3, weight_decay=1e-4)
        n = len(st_tr); t0 = time.perf_counter(); hist = []
        for epoch in range(args.epochs):
            encoder.train(); predictor.train()
            perm = torch.randperm(n, device=device); losses = []
            for i in range(0, n, 256):
                j = perm[i:i + 256]
                z = encoder(st_tr[j])
                with torch.no_grad():
                    zt = target(sn_tr[j])
                pz = predictor(z, aa_tr[j]); loss = normalized_mse(pz, zt) + 0.1 * variance_regularizer(z)
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for tp, op in zip(target.parameters(), encoder.parameters()):
                        tp.data.mul_(0.99).add_(op.data, alpha=0.01)
                losses.append(float(loss.detach()))
            hist.append(float(np.mean(losses)))
            if epoch == 0 or (epoch + 1) % 20 == 0 or epoch == args.epochs - 1:
                print(f"seed {seed} epoch {epoch+1}/{args.epochs}: loss={hist[-1]:.5f}", flush=True)
        train_sec = time.perf_counter() - t0
        encoder.eval(); predictor.eval(); target.eval()
        with torch.no_grad():
            z_va = encoder(st_va); znext_va = target(sn_va); zcur_va = target(st_va)
            pred_va = predictor(z_va, aa_va)
            action_nmse = float((pred_va - znext_va).pow(2).mean().item())
            persist_nmse = float((zcur_va - znext_va).pow(2).mean().item())
            # online-current persistence as an additional diagnostic
            persist_online = float((z_va - znext_va).pow(2).mean().item())
            online_std = float(z_va.std(0, unbiased=False).mean().item())
            z_tr_target = target(st[tr_t]); znext_tr_target = target(sn[tr_t])
            action_va_np = aindex_np[va_idx_np]
            per_action = {str(i): float((pred_va[torch.from_numpy(action_va_np == i).to(device)] - znext_va[torch.from_numpy(action_va_np == i).to(device)]).pow(2).mean().item()) for i in range(4)}
            # early phase of original trajectories: decision_t<26 (approach/hover time region)
            dt = raw["decision_t"].astype(np.int64)[va_idx_np]; early = torch.from_numpy(dt < 26).to(device)
            early_action = float((pred_va[early] - znext_va[early]).pow(2).mean().item())
            early_persist = float((zcur_va[early] - znext_va[early]).pow(2).mean().item())
        ignore = _train_ignore_predictor(target, z_tr_target, znext_tr_target, epochs=args.epochs, seed=seed, latent_dim=16, hidden=args.hidden).to(device)
        ignore.eval()
        with torch.no_grad():
            zero = torch.zeros((len(z_va), 0), dtype=z_va.dtype, device=device)
            ignore_nmse = float((ignore(zcur_va, zero) - znext_va).pow(2).mean().item())
        ckdir = ROOT / "experiments/m2_sim/runs"; ckdir.mkdir(parents=True, exist_ok=True)
        ckpt = ckdir / f"m2_5_counterfactual_state_jepa_seed{seed}.pt"
        torch.save({"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "target_encoder": target.state_dict(),
                    "state_mean": s_mean.cpu(), "state_std": s_std.cpu(), "action_mean": a_mean.cpu(), "action_std": a_std.cpu(),
                    "config": {"latent_dim": 16, "hidden": args.hidden, "state_dim": 23, "action_dim": 5}, "seed": seed}, ckpt)
        row = {"seed": seed, "epochs": args.epochs, "hidden": args.hidden, "trainable_params": int(sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in predictor.parameters())),
               "action_nmse": action_nmse, "persistence_target_nmse": persist_nmse, "persistence_online_nmse": persist_online, "ignore_action_nmse": ignore_nmse,
               "action_vs_persistence_ratio": action_nmse / persist_nmse, "action_vs_ignore_ratio": action_nmse / ignore_nmse,
               "online_latent_std": online_std, "per_action_nmse": per_action, "early_decisions_action_nmse": early_action, "early_decisions_persistence_nmse": early_persist,
               "train_seconds": train_sec, "first_train_loss": hist[0], "last_train_loss": hist[-1],
               "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"), "checkpoint_bytes": ckpt.stat().st_size, "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()}
        rows.append(row)
        print(f"seed {seed}: action={action_nmse:.6f} persist={persist_nmse:.6f} ignore={ignore_nmse:.6f} ratio_p={action_nmse/persist_nmse:.3f} per_action={[round(per_action[str(i)],5) for i in range(4)]} train={train_sec:.1f}s", flush=True)
    payload = {"stage": "M2.5b", "protocol": "reports/M2_5_反击事实状态世界模型方案.md", "data": str(args.data.relative_to(ROOT)).replace("\\", "/"),
               "scope": "State JEPA retrained on real counterfactual skill branches; state input 23, action5, hidden128, latent16; NOT a policy or planner", "seeds": args.seeds, "results": rows,
               "mean_action_nmse": float(np.mean([r["action_nmse"] for r in rows])), "mean_persistence_target_nmse": float(np.mean([r["persistence_target_nmse"] for r in rows])), "mean_ignore_action_nmse": float(np.mean([r["ignore_action_nmse"] for r in rows])),
               "all_action_better_than_persistence": all(r["action_nmse"] < r["persistence_target_nmse"] for r in rows), "all_action_better_than_ignore": all(r["action_nmse"] < r["ignore_action_nmse"] for r in rows),
               "wall_seconds_total": time.perf_counter() - started, "note": "Validation on held-out-seed branch transitions. Better NMSE alone does not prove planning success; from-home planner must be tested separately without teacher clock or BC policy."}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} | mean action={payload['mean_action_nmse']:.6f} persist={payload['mean_persistence_target_nmse']:.6f} ignore={payload['mean_ignore_action_nmse']:.6f} | wall={payload['wall_seconds_total']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
