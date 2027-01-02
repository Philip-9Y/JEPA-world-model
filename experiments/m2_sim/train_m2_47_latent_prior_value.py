"""M2.47a: train latent action prior + goal-conditioned progress value on FROZEN
M2.46 multi-layout JEPA target latents. Inputs use A/B/C teacher states only;
D is held out for zero-shot planning in M2.47b."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .train_m2_45_multilayout_jepa import Encoder, Predictor
from .train_m2_12_latent_action import LatentActionPriorNet
from .reach_baseline import REPORTS_DIR, ROOT


class ProgressValue(nn.Module):
    def __init__(self, latent=32, hidden=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(latent + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
    def forward(self, z, g): return self.net(torch.cat([z, g], dim=-1)).squeeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_41_multilayout_teacher.npz')
    ap.add_argument('--jepa', type=Path, default=ROOT / 'experiments/m2_sim/runs/m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{seed}.pt')
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_47_latent_prior_value_results.json')
    ap.add_argument('--ckpt-dir', type=Path, default=ROOT / 'experiments/m2_sim/runs/m2_47_latent_prior_value')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=120); ap.add_argument('--device', default='auto')
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else ('cpu' if args.device == 'auto' else args.device)); args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.data, allow_pickle=False); S = d['states'].astype(np.float32); K = d['skills'].astype(np.int64); P = d['positions'].astype(np.float32); names = [str(x) for x in d['layout_names']]
    trL = [names.index(x) for x in ['A', 'B', 'C']]; teL = names.index('D'); gm = P[trL].reshape(-1, 2).mean(0); gs = P[trL].reshape(-1, 2).std(0) + 1e-6
    rows = []; t0 = time.perf_counter()
    print(f'M2.47a prior+progress value on frozen M2.45/M2.46 target latents | train ABC, zero-shot D | seeds={args.seeds}', flush=True)
    for seed in args.seeds:
        jp = torch.load(str(args.jepa).format(seed=seed), map_location='cpu', weights_only=False); cfg = jp['config']; sm, ss = jp['sm'], jp['ss']
        enc = Encoder(127, cfg['hidden'], cfg['latent_dim']).to(device); enc.load_state_dict(jp['encoder']); enc.eval()
        tgt = Encoder(127, cfg['hidden'], cfg['latent_dim']).to(device); tgt.load_state_dict(jp['target_encoder']); tgt.eval()
        for p in enc.parameters(): p.requires_grad_(False)
        for p in tgt.parameters(): p.requires_grad_(False)
        with torch.no_grad():
            z_all = tgt(torch.tensor((S - sm) / ss).to(device)).cpu().numpy()  # [4,9,90,32] target latents
        # progress value labels: target cube z gain / 0.09 clipped [0,1], relative to each object's initial state
        progress = np.zeros((4, 9, 90), dtype=np.float32)
        for li in range(4):
            for oi in range(9):
                z0 = S[li, oi, 0, oi * 7 + 2]; zz = S[li, oi, :, oi * 7 + 2]; progress[li, oi] = np.clip((zz - z0) / 0.09, 0, 1)
        goals_obj = ((P - gm) / gs).astype(np.float32)
        goals = np.repeat(goals_obj[:, :, None, :], 90, axis=2)  # [4,9,90,2]
        # prior training: target latents of teacher states -> skill label
        tr_idx = np.array([li * 9 + oi for li in trL for oi in range(9)]); te_idx = np.array([teL * 9 + oi for oi in range(9)])
        ztr = torch.tensor(z_all[trL].reshape(-1, 32)).to(device); ytr = torch.tensor(K[trL].reshape(-1)).long().to(device); zva = torch.tensor(z_all[teL].reshape(-1, 32)).to(device); yva = K[teL].reshape(-1)
        torch.manual_seed(seed); prior = LatentActionPriorNet(32, 64, 4).to(device); optp = torch.optim.Adam(prior.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(args.epochs):
            prior.train(); perm = torch.randperm(len(ztr), device=device); ls = []
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]; loss = F.cross_entropy(prior(ztr[j]), ytr[j]); optp.zero_grad(); loss.backward(); optp.step(); ls.append(float(loss.detach()))
            if ep == 0 or (ep + 1) % 30 == 0 or ep == args.epochs - 1: print(f'seed {seed} prior ep{ep+1:03d}: loss={np.mean(ls):.5f}', flush=True)
        prior.eval()
        with torch.no_grad(): pr = prior(zva).argmax(1).cpu().numpy()
        prior_acc = float((pr == yva).mean()); recalls = [float((pr[yva == c] == c).mean()) for c in range(4) if (yva == c).any()]
        # progress value training: target latent + goal xy -> progress
        ztr_v = torch.tensor(z_all[trL].reshape(-1, 32)).to(device); gtr_v = torch.tensor(goals[trL].reshape(-1, 2)).to(device); ytr_v = torch.tensor(progress[trL].reshape(-1)).to(device)
        zva_v = torch.tensor(z_all[teL].reshape(-1, 32)).to(device); gva_v = torch.tensor(goals[teL].reshape(-1, 2)).to(device); yva_v = progress[teL].reshape(-1)
        torch.manual_seed(seed); val = ProgressValue(32, 128).to(device); optv = torch.optim.Adam(val.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(args.epochs):
            val.train(); perm = torch.randperm(len(ztr_v), device=device); ls = []
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]; loss = F.mse_loss(val(ztr_v[j], gtr_v[j]), ytr_v[j]); optv.zero_grad(); loss.backward(); optv.step(); ls.append(float(loss.detach()))
            if ep == 0 or (ep + 1) % 30 == 0 or ep == args.epochs - 1: print(f'seed {seed} value ep{ep+1:03d}: mse={np.mean(ls):.5f}', flush=True)
        val.eval()
        with torch.no_grad(): pv = val(zva_v, gva_v).cpu().numpy()
        val_mse = float(np.mean((pv - yva_v) ** 2)); base_mse = float(np.mean((yva_v - ytr_v.mean().item()) ** 2)); corr = float(np.corrcoef(pv, yva_v)[0, 1]) if len(pv) > 1 else float('nan')
        ck1 = args.ckpt_dir / f'm2_47_latent_prior_seed{seed}.pt'; ck2 = args.ckpt_dir / f'm2_47_progress_value_seed{seed}.pt'
        torch.save({'state_dict': prior.state_dict(), 'config': {'latent_dim': 32, 'hidden': 64, 'n_actions': 4}, 'jepa_seed': seed}, ck1)
        torch.save({'state_dict': val.state_dict(), 'config': {'latent_dim': 32, 'hidden': 128}, 'jepa_seed': seed, 'gm': gm, 'gs': gs}, ck2)
        print(f'seed {seed} prior D task-acc={prior_acc:.3f} macro={np.mean(recalls):.3f} | progress value D mse={val_mse:.4f} base={base_mse:.4f} corr={corr:.3f}', flush=True)
        rows.append({'seed': seed, 'prior_D_task_acc': prior_acc, 'prior_D_macro_recall': float(np.mean(recalls)), 'value_D_mse': val_mse, 'value_D_mean_baseline_mse': base_mse, 'value_D_corr': corr, 'prior_ckpt': str(ck1.relative_to(ROOT)).replace('\\', '/'), 'value_ckpt': str(ck2.relative_to(ROOT)).replace('\\', '/')})
    payload = {'stage': 'M2.47a', 'protocol': 'reports/M2_47_潜空间beam规划方案.md', 'scope': 'latent action prior and goal-conditioned progress value on frozen M2.46 target latents; trained A/B/C; D held out; only for M2.47b beam planning; not a policy/RL', 'seeds': args.seeds, 'epochs': args.epochs, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print('wrote', args.out, flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
