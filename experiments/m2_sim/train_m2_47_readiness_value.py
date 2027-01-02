"""M2.47a2: readiness value on frozen M2.46 target latents.
Label = if applying the real 'lift' skill for 25 steps from this teacher state gives
absolute target-cube gain >= 5cm and xy error <=5cm (real branch outcome).
Trained A/B/C teacher states; D held out."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .train_m2_45_multilayout_jepa import Encoder
from .train_m2_47_latent_prior_value import ProgressValue
from .reach_baseline import REPORTS_DIR, ROOT


def auc_score(y, s):
    y = np.asarray(y); s = np.asarray(s); pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return float('nan')
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_41_multilayout_teacher.npz')
    ap.add_argument('--branches', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_46_multilayout_counterfactual.npz')
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_47_readiness_value_results.json')
    ap.add_argument('--ckpt-dir', type=Path, default=ROOT / 'experiments/m2_sim/runs/m2_47_latent_prior_value')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=120)
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    t = np.load(args.teacher, allow_pickle=False); S = t['states'].astype(np.float32); P = t['positions'].astype(np.float32); names = [str(x) for x in t['layout_names']]; trL = [names.index(x) for x in ['A', 'B', 'C']]; teL = names.index('D')
    b = np.load(args.branches, allow_pickle=False); NS = b['next_states'].astype(np.float32); AI = b['action_index'].astype(np.int64); LI = b['layout_index'].astype(np.int64); OI = b['obj_id'].astype(np.int64); TI = b['decision_t'].astype(np.int64)
    mask = AI == 3  # real 'lift' branch
    # absolute target height at branch start and after 25 real steps
    gain = np.zeros(len(AI), dtype=np.float32); xy = np.zeros(len(AI), dtype=np.float32)
    for r in np.nonzero(mask)[0]:
        li, oi, ti = int(LI[r]), int(OI[r]), int(TI[r]); z0 = S[li, oi, 0, oi * 7 + 2]; zz = NS[r, oi * 7 + 2]; gain[r] = zz - z0; xy[r] = np.linalg.norm(NS[r, oi * 7:oi * 7 + 2] - P[li, oi])
    ready = ((gain >= 0.05) & (xy <= 0.05)).astype(np.float32)
    # map branch rows -> target latents of the current state (frozen target encoder)
    tr_rows = np.nonzero(mask & b['is_train'])[0]; te_rows = np.nonzero(mask & (~b['is_train']))[0]
    gm = P[trL].reshape(-1, 2).mean(0); gs = P[trL].reshape(-1, 2).std(0) + 1e-6
    goals = ((P - gm) / gs).astype(np.float32)
    rows = []; t0 = time.perf_counter()
    print(f'M2.47a2 readiness value | lift-branch labels | train ABC={len(tr_rows)} (pos {int(ready[tr_rows].sum())}) | unseenD={len(te_rows)} (pos {int(ready[te_rows].sum())})', flush=True)
    for seed in args.seeds:
        jp = torch.load(ROOT / f'experiments/m2_sim/runs/m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{seed}.pt', map_location='cpu', weights_only=False); cfg = jp['config']; sm, ss = jp['sm'], jp['ss']
        tgt = Encoder(127, cfg['hidden'], cfg['latent_dim']).to(device); tgt.load_state_dict(jp['target_encoder']); tgt.eval()
        for p in tgt.parameters(): p.requires_grad_(False)
        with torch.no_grad(): z_all = tgt(torch.tensor((S - sm) / ss).to(device)).cpu().numpy()

        def make(rows_idx):
            zs = [], []; [zs[0].append(z_all[int(LI[r]), int(OI[r]), int(TI[r])]) for r in rows_idx]; [zs[1].append(goals[int(LI[r]), int(OI[r])]) for r in rows_idx]
            return torch.tensor(np.asarray(zs[0])).to(device), torch.tensor(np.asarray(zs[1])).to(device), torch.tensor(ready[rows_idx]).to(device)
        ztr, gtr, ytr = make(tr_rows); zva, gva, yva = make(te_rows)
        torch.manual_seed(seed); model = ProgressValue(32, 128).to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(args.epochs):
            model.train(); perm = torch.randperm(len(ztr), device=device); ls = []
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]; loss = F.binary_cross_entropy_with_logits(model(ztr[j], gtr[j]), ytr[j]); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
            if ep == 0 or (ep + 1) % 30 == 0 or ep == args.epochs - 1: print(f'seed {seed} readiness ep{ep+1:03d}: bce={np.mean(ls):.5f}', flush=True)
        model.eval()
        with torch.no_grad(): logits_va = model(zva, gva).cpu().numpy()
        prob = 1 / (1 + np.exp(-np.clip(logits_va, -30, 30))); acc = float(((prob >= .5) == (yva.cpu().numpy() >= .5)).mean()); au = auc_score(yva.cpu().numpy(), prob)
        ck = args.ckpt_dir / f'm2_47_readiness_value_seed{seed}.pt'; torch.save({'state_dict': model.state_dict(), 'config': {'latent_dim': 32, 'hidden': 128}, 'jepa_seed': seed, 'gm': gm, 'gs': gs}, ck)
        rows.append({'seed': seed, 'train_pos': int(ytr.sum()), 'D_pos': int(yva.sum()), 'D_pos_rate': float(yva.mean()), 'D_acc': acc, 'D_auc': au, 'readiness_ckpt': str(ck.relative_to(ROOT)).replace('\\', '/')})
        print(f'seed {seed} readiness D: acc={acc:.3f} auc={au:.3f} pos_rate={float(yva.mean()):.3f}', flush=True)
    payload = {'stage': 'M2.47a2', 'protocol': 'reports/M2_47_潜空间beam规划方案.md', 'scope': 'readiness value head on frozen M2.46 target latents; label from real lift branch absolute success; train ABC, held-out D; only for M2.47b beam planning', 'seeds': args.seeds, 'epochs': args.epochs, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print('wrote', args.out, flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
