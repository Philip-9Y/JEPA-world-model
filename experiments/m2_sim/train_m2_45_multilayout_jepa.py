"""M2.45: true state-JEPA on the multi-layout nine-object same-scene dataset.
online encoder + EMA target encoder + action-conditioned predictor + normalized latent MSE
train layouts A/B/C; zero-shot evaluate unseen layout D (one-step and H=8 multi-step).
NOT a planner/policy/visual model; no closed-loop claim."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from experiments.m1_toy.models import normalized_mse, variance_regularizer
from .reach_baseline import REPORTS_DIR, ROOT


class Encoder(nn.Module):
    def __init__(self, in_dim=127, hidden=256, latent=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, latent))
    def forward(self, x): return F.normalize(self.net(x), dim=-1)


class Predictor(nn.Module):
    def __init__(self, latent=32, action=5, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent + action, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, latent))
    def forward(self, z, a): return F.normalize(self.net(torch.cat([z, a], dim=-1)), dim=-1)


def effective_rank(z):
    z = z.detach().float().cpu().numpy()
    z = z - z.mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False) ** 2
    p = s / max(1e-12, s.sum()); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_41_multilayout_teacher.npz')
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_45_multilayout_jepa_results.json')
    ap.add_argument('--ckpt-dir', type=Path, default=ROOT / 'experiments/m2_sim/runs/m2_45_multilayout_jepa')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--ft-epochs', type=int, default=30)
    ap.add_argument('--horizon', type=int, default=8)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--latent', type=int, default=32)
    ap.add_argument('--ema', type=float, default=0.996)
    ap.add_argument('--ft-lr', type=float, default=2e-4)
    args = ap.parse_args()
    torch.set_num_threads(4); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.manual_seed(0); np.random.seed(0)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.data, allow_pickle=False); S = d['states'].astype(np.float32); A = d['actions'].astype(np.float32); names = [str(x) for x in d['layout_names']]
    tr_idx = [names.index(x) for x in ['A', 'B', 'C']]; te_idx = [names.index('D')]
    Str = S[tr_idx]; Atr = A[tr_idx]; Ste = S[te_idx]; Ate = A[te_idx]
    sm = Str.reshape(-1, 127).mean(0); ss = Str.reshape(-1, 127).std(0) + 1e-6
    am = Atr.reshape(-1, 5).mean(0); ast = Atr.reshape(-1, 5).std(0) + 1e-6
    Str_n = (Str - sm) / ss; Atr_n = (Atr - am) / ast; Ste_n = (Ste - sm) / ss; Ate_n = (Ate - am) / ast
    # flattened one-step transition tensors for A/B/C and D
    s0 = torch.tensor(Str_n[:, :, :-1].reshape(-1, 127)); s1 = torch.tensor(Str_n[:, :, 1:].reshape(-1, 127)); aa = torch.tensor(Atr_n[:, :, :-1].reshape(-1, 5))
    d0 = torch.tensor(Ste_n[:, :, :-1].reshape(-1, 127)); d1 = torch.tensor(Ste_n[:, :, 1:].reshape(-1, 127)); da = torch.tensor(Ate_n[:, :, :-1].reshape(-1, 5))
    s0, s1, aa, d0, d1, da = [x.to(device) for x in (s0, s1, aa, d0, d1, da)]
    # all-state tensors for multi-step fine-tune / eval
    trS = torch.tensor(Str_n.reshape(-1, 127)).to(device); teS = torch.tensor(Ste_n.reshape(-1, 127)).to(device)
    trA = torch.tensor(Atr_n).reshape(-1, 90, 5).to(device); teA = torch.tensor(Ate_n).reshape(-1, 90, 5).to(device)  # [No,90,5]
    H = args.horizon; nobj_tr = Str_n.shape[0] * Str_n.shape[1]; nobj_te = Ste_n.shape[0] * Ste_n.shape[1]
    print(f'M2.45 multi-layout state JEPA | state127 -> latent{args.latent} hidden{args.hidden} | action5 | EMA {args.ema} | train layouts ABC: {len(s0)} transitions; unseen D: {len(d0)} | H={H}', flush=True)
    rows = []; t0 = time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        enc = Encoder(127, args.hidden, args.latent).to(device); tgt = Encoder(127, args.hidden, args.latent).to(device); tgt.load_state_dict(enc.state_dict())
        for p in tgt.parameters(): p.requires_grad_(False)
        pred = Predictor(args.latent, 5, args.hidden).to(device)
        opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
        for ep in range(args.epochs):
            enc.train(); pred.train(); perm = torch.randperm(len(s0), device=device); losses = []
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]; z = enc(s0[j])
                with torch.no_grad(): zt = tgt(s1[j])
                pz = pred(z, aa[j]); loss = normalized_mse(pz, zt) + 0.1 * variance_regularizer(z)
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for tp, op in zip(tgt.parameters(), enc.parameters()): tp.data.mul_(args.ema).add_(op.data, alpha=1 - args.ema)
                losses.append(float(loss.detach()))
            if ep == 0 or (ep + 1) % 25 == 0 or ep == args.epochs - 1: print(f'seed {seed} one-step ep{ep+1:03d}/{args.epochs}: loss={np.mean(losses):.5f}', flush=True)
        enc.eval(); tgt.eval(); pred.eval()
        with torch.no_grad():
            ze = enc(d0); zt1 = tgt(d1); zt0 = tgt(d0); a_nmse = float(F.mse_loss(pred(ze, da), zt1)); p_nmse = float(F.mse_loss(zt0, zt1)); shuf = da[torch.randperm(len(da), device=device)]; s_nmse = float(F.mse_loss(pred(ze, shuf), zt1))
            ztr = enc(s0); std_online = float(ztr.std(0).mean()); erank = effective_rank(ztr)
        one = {'action_nmse': a_nmse, 'persistence_nmse': p_nmse, 'action_shuffled_nmse': s_nmse, 'online_std': std_online, 'effective_rank': erank}
        print(f'seed {seed} one-step unseenD: action={a_nmse:.5f} persistence={p_nmse:.5f} shuffle={s_nmse:.5f} online_std={std_online:.3f} effrank={erank:.2f}', flush=True)
        # ---- multi-step eval helper ----
        def multistep_eval(pred_model):
            with torch.no_grad():
                z0all = enc(teS).view(nobj_te, 90, args.latent); ztall = tgt(teS).view(nobj_te, 90, args.latent)
                out = {}
                for h in (1, 2, 4, 8):
                    if h > H: break
                    starts = torch.arange(0, 90 - h)  # [90-h]
                    zs = z0all[:, starts, :].reshape(-1, args.latent); tar = ztall[:, starts + h, :].reshape(-1, args.latent); pers = z0all[:, starts, :].reshape(-1, args.latent)
                    cur = zs.clone()
                    for k in range(h):
                        acur = teA[:, starts + k, :].reshape(-1, 5); cur = pred_model(cur, acur)
                    out[str(h)] = {'action_nmse': float(F.mse_loss(cur, tar)), 'persistence_nmse': float(F.mse_loss(pers, tar))}
                return out
        ms_one = multistep_eval(pred)
        print(f'seed {seed} one-step model multi-step unseenD ' + ' '.join(f'h{h}={ms_one[str(h)]["action_nmse"]:.4f}' for h in (1,2,4,8) if str(h) in ms_one) + f' | persist h8={ms_one[str(H)]["persistence_nmse"]:.4f}', flush=True)
        one_pred_state = {k: v.detach().cpu().clone() for k, v in pred.state_dict().items()}
        # ---- optional Stage2: fine-tune predictor only for multi-step, encoders/target frozen ----
        ms_ft = None
        if args.ft_epochs > 0:
            with torch.no_grad():
                z0tr = enc(trS).view(nobj_tr, 90, args.latent); zttr = tgt(trS).view(nobj_tr, 90, args.latent)
            opt2 = torch.optim.Adam(pred.parameters(), lr=args.ft_lr, weight_decay=1e-4)
            for ep in range(args.ft_epochs):
                pred.train(); losses = []
                for bi in range(0, 256 * 12, 256):  # 12 minibatches / epoch
                    oi = torch.randint(0, nobj_tr, (256,), device=device); ti = torch.randint(0, 90 - H, (256,), device=device)
                    z = z0tr[oi, ti].clone(); loss = 0.0; valid = 0
                    for k in range(1, H + 1):
                        z = pred(z, trA[oi, ti + k - 1])
                        loss = loss + F.mse_loss(z, zttr[oi, ti + k])
                        valid += 1
                    loss = loss / valid
                    opt2.zero_grad(); loss.backward(); opt2.step(); losses.append(float(loss.detach()))
                if ep == 0 or (ep + 1) % 10 == 0 or ep == args.ft_epochs - 1: print(f'seed {seed} multistep FT ep{ep+1:02d}/{args.ft_epochs}: mse={np.mean(losses):.5f}', flush=True)
            pred.eval(); ms_ft = multistep_eval(pred)
            print(f'seed {seed} FT predictor multi-step unseenD ' + ' '.join(f'h{h}={ms_ft[str(h)]["action_nmse"]:.4f}' for h in (1,2,4,8) if str(h) in ms_ft), flush=True)
        ck1 = args.ckpt_dir / f'm2_45_multilayout_jepa_onestep_seed{seed}.pt'
        torch.save({'encoder': enc.state_dict(), 'target_encoder': tgt.state_dict(), 'predictor': one_pred_state, 'config': {'state_dim': 127, 'latent_dim': args.latent, 'hidden': args.hidden, 'action_dim': 5, 'ema': args.ema}, 'sm': sm, 'ss': ss, 'am': am, 'ast': ast}, ck1)
        ck2 = args.ckpt_dir / f'm2_45_multilayout_jepa_multistep_seed{seed}.pt'
        torch.save({'encoder': enc.state_dict(), 'target_encoder': tgt.state_dict(), 'predictor': pred.state_dict(), 'config': {'state_dim': 127, 'latent_dim': args.latent, 'hidden': args.hidden, 'action_dim': 5, 'ema': args.ema, 'ft_epochs': args.ft_epochs, 'horizon': H}, 'sm': sm, 'ss': ss, 'am': am, 'ast': ast}, ck2)
        rows.append({'seed': seed, 'one_step_unseenD': one, 'multistep_one_step_model_unseenD': ms_one, 'multistep_finetuned_unseenD': ms_ft, 'ckpt_onestep': str(ck1.resolve().relative_to(ROOT.resolve())).replace('\\', '/'), 'ckpt_multistep': str(ck2.resolve().relative_to(ROOT.resolve())).replace('\\', '/')})
    payload = {'stage': 'M2.45', 'protocol': 'reports/M2_45_多布局多物体状态JEPA方案.md', 'scope': 'true state JEPA: online encoder + EMA target + action-conditioned predictor + normalized latent MSE + variance regularizer; H=8 predictor fine-tune; train layouts A/B/C, zero-shot unseen D; NOT planner/policy/visual/real robot', 'data': str(args.data.relative_to(ROOT)).replace('\\', '/'), 'seeds': args.seeds, 'epochs': args.epochs, 'ft_epochs': args.ft_epochs, 'horizon': H, 'latent': args.latent, 'hidden': args.hidden, 'ema': args.ema, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print('wrote', args.out, flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
