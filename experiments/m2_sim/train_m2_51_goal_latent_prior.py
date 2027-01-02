"""M2.51a: goal-conditioned latent skill prior on frozen M2.46 target latents.
Input: target latent32 + goal xy2; output: 4 skill logits. Train A/B/C, test D/E.
This is the only learned action-proposal source in the BC-free M2.51 planner."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .train_m2_45_multilayout_jepa import Encoder
from .reach_baseline import REPORTS_DIR, ROOT


class GoalLatentPrior(nn.Module):
    def __init__(self, latent=32, hidden=128, n_actions=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_actions))
    def forward(self, z, g): return self.net(torch.cat([z, g], dim=-1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_41_multilayout_teacher.npz')
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_51_goal_latent_prior_results.json')
    ap.add_argument('--ckpt-dir', type=Path, default=ROOT / 'experiments/m2_sim/runs/m2_51_goal_latent_prior')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=120)
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.data, allow_pickle=False); S = d['states'].astype(np.float32); K = d['skills'].astype(np.int64); P = d['positions'].astype(np.float32); names = [str(x) for x in d['layout_names']]
    trL = [names.index(x) for x in ['A', 'B', 'C']]; teL = names.index('D'); eeL = names.index('E') if 'E' in names else None
    gm = P[trL].reshape(-1, 2).mean(0); gs = P[trL].reshape(-1, 2).std(0) + 1e-6; goals = ((P - gm) / gs).astype(np.float32)
    rows = []; t0 = time.perf_counter()
    print(f'M2.51a goal-conditioned latent prior | train ABC, test D/E zero-shot | input latent32+goalxy2 -> 4 skills', flush=True)
    for seed in args.seeds:
        jp = torch.load(ROOT / f'experiments/m2_sim/runs/m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{seed}.pt', map_location='cpu', weights_only=False); cfg = jp['config']; sm, ss = jp['sm'], jp['ss']
        tgt = Encoder(127, cfg['hidden'], cfg['latent_dim']).to(device); tgt.load_state_dict(jp['target_encoder']); tgt.eval()
        for p in tgt.parameters(): p.requires_grad_(False)
        with torch.no_grad(): z_all = tgt(torch.tensor((S - sm) / ss).to(device)).cpu().numpy()
        def build(idx):
            z = torch.tensor(z_all[idx].reshape(-1, 32)).to(device); g = torch.tensor(np.repeat(goals[idx][:, :, None, :], 90, axis=2).reshape(-1, 2)).to(device); y = torch.tensor(K[idx].reshape(-1)).long().to(device)
            return z, g, y
        ztr, gtr, ytr = build(trL); zva, gva, yva = build([teL]); zve, gve, yve = build([eeL]) if eeL is not None else (None, None, None)
        torch.manual_seed(seed); model = GoalLatentPrior().to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(args.epochs):
            model.train(); perm = torch.randperm(len(ztr), device=device); ls = []
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]; loss = F.cross_entropy(model(ztr[j], gtr[j]), ytr[j]); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
            if ep == 0 or (ep + 1) % 30 == 0 or ep == args.epochs - 1: print(f'seed {seed} ep{ep+1:03d}: loss={np.mean(ls):.5f}', flush=True)
        model.eval()
        def acc(z, g, y):
            with torch.no_grad(): pr = model(z, g).argmax(1)
            yv = y.cpu().numpy(); pv = pr.cpu().numpy(); a = float((pv == yv).mean()); rec = [float((pv[yv == c] == c).mean()) for c in range(4) if (yv == c).any()]; return a, float(np.mean(rec))
        aD, rD = acc(zva, gva, yva); aE, rE = acc(zve, gve, yve) if zve is not None else (None, None)
        ck = args.ckpt_dir / f'm2_51_goal_latent_prior_seed{seed}.pt'; torch.save({'state_dict': model.state_dict(), 'config': {'latent_dim': 32, 'hidden': 128, 'n_actions': 4}, 'jepa_seed': seed, 'gm': gm, 'gs': gs}, ck)
        rows.append({'seed': seed, 'D_acc': aD, 'D_macro_recall': rD, 'E_acc': aE, 'E_macro_recall': rE, 'ckpt': str(ck.relative_to(ROOT)).replace('\\', '/')})
        print(f'seed {seed} D acc={aD:.3f} macro={rD:.3f}' + (f' | E acc={aE:.3f} macro={rE:.3f}' if aE is not None else '') + f' | ckpt {ck.name}', flush=True)
    payload = {'stage': 'M2.51a', 'protocol': 'reports/M2_51_去BC目标条件潜空间策略方案.md', 'scope': 'goal-conditioned latent skill prior on frozen M2.46 target latents; train ABC, zero-shot D/E; used as action proposal/prior in M2.51 BC-free planner; not a policy on real state; not RL', 'seeds': args.seeds, 'epochs': args.epochs, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print('wrote', args.out, flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
