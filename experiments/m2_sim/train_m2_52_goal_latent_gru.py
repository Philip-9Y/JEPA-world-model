"""M2.52a: recurrent goal-conditioned latent skill policy (GRU) on frozen M2.46
target latents; input latent32 + goal xy2, carry hidden state across decisions.
Trained A/B/C, zero-shot D/E. Replaces BC as the first-step proposal/prior in
M2.52 BC-free latent beam."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .train_m2_45_multilayout_jepa import Encoder
from .reach_baseline import REPORTS_DIR, ROOT


class GoalLatentGRU(nn.Module):
    def __init__(self, d=34, hidden=64, n_actions=4):
        super().__init__(); self.gru = nn.GRU(d, hidden, batch_first=True); self.head = nn.Linear(hidden, n_actions)
    def forward(self, x, h=None):
        out, h = self.gru(x, h); return self.head(out), h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_41_multilayout_teacher.npz')
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_52_goal_latent_gru_results.json')
    ap.add_argument('--ckpt-dir', type=Path, default=ROOT / 'experiments/m2_sim/runs/m2_52_goal_latent_gru')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=120)
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.data, allow_pickle=False); S = d['states'].astype(np.float32); K = d['skills'].astype(np.int64); P = d['positions'].astype(np.float32); names = [str(x) for x in d['layout_names']]
    trL = [names.index(x) for x in ['A', 'B', 'C']]; teL = names.index('D'); eeL = names.index('E') if 'E' in names else None
    gm = P[trL].reshape(-1, 2).mean(0); gs = P[trL].reshape(-1, 2).std(0) + 1e-6; goals = ((P - gm) / gs).astype(np.float32)
    rows = []; t0 = time.perf_counter()
    print(f'M2.52a recurrent goal-conditioned latent skill policy | GRU(latent32+goalxy2) hidden64 -> 4 skills | train ABC, test D/E | 27x90 seq', flush=True)
    for seed in args.seeds:
        jp = torch.load(ROOT / f'experiments/m2_sim/runs/m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{seed}.pt', map_location='cpu', weights_only=False); cfg = jp['config']; sm, ss = jp['sm'], jp['ss']
        tgt = Encoder(127, cfg['hidden'], cfg['latent_dim']).to(device); tgt.load_state_dict(jp['target_encoder']); tgt.eval()
        for p in tgt.parameters(): p.requires_grad_(False)
        with torch.no_grad(): z_all = tgt(torch.tensor((S - sm) / ss).to(device)).cpu().numpy()  # [4,9,90,32]
        def build(idx):
            z = z_all[idx].reshape(-1, 90, 32); g = np.repeat(goals[idx][:, :, None, :], 90, axis=2).reshape(-1, 90, 2)
            x = torch.tensor(np.concatenate([z, g], axis=2)).float().to(device); y = torch.tensor(K[idx].reshape(-1, 90)).long().to(device); return x, y
        xtr, ytr = build(trL); xva, yva = build([teL]); xve, yve = build([eeL]) if eeL is not None else (None, None)
        counts = torch.bincount(ytr.reshape(-1), minlength=4).float(); w = (ytr.numel() / (4 * counts.clamp(min=1))).to(device)
        torch.manual_seed(seed); model = GoalLatentGRU().to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(args.epochs):
            model.train(); logits, _ = model(xtr); loss = F.cross_entropy(logits.reshape(-1, 4), ytr.reshape(-1), weight=w); opt.zero_grad(); loss.backward(); opt.step()
            if ep == 0 or (ep + 1) % 30 == 0 or ep == args.epochs - 1: print(f'seed {seed} ep{ep+1:03d}: loss={float(loss.detach()):.5f}', flush=True)
        model.eval()
        def ev(x, y):
            with torch.no_grad(): logits, _ = model(x); pr = logits.argmax(-1).cpu().numpy(); yv = y.cpu().numpy(); a = float((pr.reshape(-1) == yv.reshape(-1)).mean()); rec = [float((pr.reshape(-1)[yv.reshape(-1) == c] == c).mean()) for c in range(4) if (yv.reshape(-1) == c).any()]; return a, float(np.mean(rec))
        aD, rD = ev(xva, yva); aE, rE = ev(xve, yve) if xve is not None else (None, None)
        ck = args.ckpt_dir / f'm2_52_goal_latent_gru_seed{seed}.pt'; torch.save({'state_dict': model.state_dict(), 'config': {'latent_dim': 32, 'hidden': 64, 'n_actions': 4}, 'jepa_seed': seed, 'gm': gm, 'gs': gs}, ck)
        rows.append({'seed': seed, 'D_acc': aD, 'D_macro_recall': rD, 'E_acc': aE, 'E_macro_recall': rE, 'ckpt': str(ck.relative_to(ROOT)).replace('\\', '/')})
        print(f'seed {seed} D acc={aD:.3f} macro={rD:.3f}' + (f' | E acc={aE:.3f} macro={rE:.3f}' if aE is not None else '') + f' | {ck.name}', flush=True)
    payload = {'stage': 'M2.52a', 'protocol': 'reports/M2_52_带记忆潜空间策略与无BC规划方案.md', 'scope': 'recurrent goal-conditioned latent skill policy (GRU) on frozen M2.46 target latents; A/B/C train, D/E zero-shot; for M2.52 BC-free beam first-step proposal/prior; not real-state BC, not RL', 'seeds': args.seeds, 'epochs': args.epochs, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print('wrote', args.out, flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
