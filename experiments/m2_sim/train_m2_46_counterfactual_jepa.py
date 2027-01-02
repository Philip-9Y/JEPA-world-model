"""M2.46: true multi-layout/multi-object state JEPA trained on real 4-action
counterfactual branches (collect_m2_46...). Train A/B/C, zero-shot unseen D.
online encoder + EMA target + action-conditioned predictor + latent MSE.
Also fine-tunes predictor for H=8 multi-step on teacher rollouts."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from experiments.m1_toy.models import normalized_mse, variance_regularizer
from .train_m2_45_multilayout_jepa import Encoder, Predictor, effective_rank
from .reach_baseline import REPORTS_DIR, ROOT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--branches', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_46_multilayout_counterfactual.npz')
    ap.add_argument('--teacher', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_41_multilayout_teacher.npz')
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_46_counterfactual_jepa_results.json')
    ap.add_argument('--ckpt-dir', type=Path, default=ROOT / 'experiments/m2_sim/runs/m2_46_counterfactual_jepa')
    ap.add_argument('--epochs', type=int, default=100); ap.add_argument('--ft-epochs', type=int, default=30); ap.add_argument('--horizon', type=int, default=8)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--hidden', type=int, default=256); ap.add_argument('--latent', type=int, default=32); ap.add_argument('--ema', type=float, default=0.996); ap.add_argument('--ft-lr', type=float, default=2e-4)
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    b = np.load(args.branches, allow_pickle=False); S = b['states'].astype(np.float32); A = b['actions'].astype(np.float32); N = b['next_states'].astype(np.float32); tr = b['is_train'].astype(bool); teach = b['is_teacher'].astype(bool)
    t = np.load(args.teacher, allow_pickle=False); TS = t['states'].astype(np.float32); TA = t['actions'].astype(np.float32); names = [str(x) for x in t['layout_names']]; trL = [names.index(x) for x in ['A', 'B', 'C']]; teL = [names.index('D')]
    sm = S[tr].mean(0); ss = S[tr].std(0) + 1e-6; am = A[tr].mean(0); ast = A[tr].std(0) + 1e-6
    def nS(x): return torch.tensor((x - sm) / ss).float().to(device)
    def nA(x): return torch.tensor((x - am) / ast).float().to(device)
    s0 = nS(S[tr]); s1 = nS(N[tr]); aa = nA(A[tr]); d0 = nS(S[~tr]); d1 = nS(N[~tr]); da = nA(A[~tr])
    d_teacher = torch.tensor(teach[~tr]).to(device)
    tS_tr = nS(TS[trL].reshape(-1, 127)); tA_tr = nA(TA[trL]).reshape(-1, 90, 5)
    tS_te = nS(TS[teL].reshape(-1, 127)); tA_te = nA(TA[teL]).reshape(-1, 90, 5)
    H = args.horizon; nobj_tr = TS[trL].shape[0] * TS[trL].shape[1]; nobj_te = TS[teL].shape[0] * TS[teL].shape[1]
    print(f'M2.46 counterfactual multi-layout JEPA | state127 -> latent{args.latent} | train branches={len(s0)} (ABC), unseenD branches={len(d0)} | teacher D paths={nobj_te*90} | EMA {args.ema} H={H}', flush=True)
    rows = []; t0 = time.perf_counter()
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        enc = Encoder(127, args.hidden, args.latent).to(device); tgt = Encoder(127, args.hidden, args.latent).to(device); tgt.load_state_dict(enc.state_dict())
        for p in tgt.parameters(): p.requires_grad_(False)
        pred = Predictor(args.latent, 5, args.hidden).to(device); opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
        for ep in range(args.epochs):
            enc.train(); pred.train(); perm = torch.randperm(len(s0), device=device); ls = []
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]; z = enc(s0[j])
                with torch.no_grad(): zt = tgt(s1[j])
                loss = normalized_mse(pred(z, aa[j]), zt) + 0.1 * variance_regularizer(z)
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for tp, op in zip(tgt.parameters(), enc.parameters()): tp.data.mul_(args.ema).add_(op.data, alpha=1 - args.ema)
                ls.append(float(loss.detach()))
            if ep == 0 or (ep + 1) % 25 == 0 or ep == args.epochs - 1: print(f'seed {seed} one-step ep{ep+1:03d}/{args.epochs}: loss={np.mean(ls):.5f}', flush=True)
        enc.eval(); tgt.eval(); pred.eval()
        def one_eval():
            with torch.no_grad():
                ze = enc(d0); zt1 = tgt(d1); zt0 = tgt(d0); an = float(F.mse_loss(pred(ze, da), zt1)); pn = float(F.mse_loss(zt0, zt1)); sh = da[torch.randperm(len(da), device=device)]; sn = float(F.mse_loss(pred(ze, sh), zt1))
                # teacher-action subset of unseen D
                if d_teacher.any():
                    at = float(F.mse_loss(pred(ze[d_teacher], da[d_teacher]), zt1[d_teacher])); pt = float(F.mse_loss(zt0[d_teacher], zt1[d_teacher]))
                else: at = pt = float('nan')
            return {'action_nmse': an, 'persistence_nmse': pn, 'action_shuffled_nmse': sn, 'teacher_action_nmse': at, 'teacher_action_persistence_nmse': pt}
        one1 = one_eval(); erank = effective_rank(enc(s0))
        print(f'seed {seed} one-step unseenD branches: action={one1["action_nmse"]:.5f} persistence={one1["persistence_nmse"]:.5f} shuffle={one1["action_shuffled_nmse"]:.5f} | teacher-subset action={one1["teacher_action_nmse"]:.5f} persist={one1["teacher_action_persistence_nmse"]:.5f} effrank={erank:.2f}', flush=True)
        # teacher-sequence multi-step eval (start from online encoder latent)
        def multistep_eval(pm):
            with torch.no_grad():
                z0all = enc(tS_te).view(nobj_te, 90, args.latent); ztall = tgt(tS_te).view(nobj_te, 90, args.latent); out = {}
                for h in (1, 2, 4, 8):
                    starts = torch.arange(0, 90 - h); tar = ztall[:, starts + h, :].reshape(-1, args.latent); pers = z0all[:, starts, :].reshape(-1, args.latent); cur = z0all[:, starts, :].reshape(-1, args.latent)
                    for k in range(h): cur = pm(cur, tA_te[:, starts + k, :].reshape(-1, 5))
                    out[str(h)] = {'action_nmse': float(F.mse_loss(cur, tar)), 'persistence_nmse': float(F.mse_loss(pers, tar))}
                return out
        ms_one = multistep_eval(pred)
        print(f'seed {seed} one-step-model multi-step D: ' + ' '.join(f'h{h}={ms_one[str(h)]["action_nmse"]:.4f}' for h in (1, 2, 4, 8) if str(h) in ms_one) + f' | persist h8={ms_one["8"]["persistence_nmse"]:.4f}', flush=True)
        one_pred_state = {k: v.detach().cpu().clone() for k, v in pred.state_dict().items()}
        ms_ft = None; one2 = None
        if args.ft_epochs > 0:
            with torch.no_grad():
                z0tr = enc(tS_tr).view(nobj_tr, 90, args.latent); zttr = tgt(tS_tr).view(nobj_tr, 90, args.latent)
            opt2 = torch.optim.Adam(pred.parameters(), lr=args.ft_lr, weight_decay=1e-4)
            for ep in range(args.ft_epochs):
                pred.train(); ls = []
                for _ in range(12):
                    oi = torch.randint(0, nobj_tr, (256,), device=device); ti = torch.randint(0, 90 - H, (256,), device=device)
                    z = z0tr[oi, ti].clone(); loss = 0.0
                    for k in range(1, H + 1):
                        z = pred(z, tA_tr[oi, ti + k - 1]); loss = loss + F.mse_loss(z, zttr[oi, ti + k])
                    loss = loss / H; opt2.zero_grad(); loss.backward(); opt2.step(); ls.append(float(loss.detach()))
                if ep == 0 or (ep + 1) % 10 == 0 or ep == args.ft_epochs - 1: print(f'seed {seed} multistep FT ep{ep+1:02d}/{args.ft_epochs}: mse={np.mean(ls):.5f}', flush=True)
            pred.eval(); ms_ft = multistep_eval(pred); one2 = one_eval()
            print(f'seed {seed} FT multi-step D: ' + ' '.join(f'h{h}={ms_ft[str(h)]["action_nmse"]:.4f}' for h in (1, 2, 4, 8) if str(h) in ms_ft) + f' | FT one-step branches action={one2["action_nmse"]:.5f} (was {one1["action_nmse"]:.5f})', flush=True)
        ck1 = args.ckpt_dir / f'm2_46_counterfactual_jepa_onestep_seed{seed}.pt'; ck2 = args.ckpt_dir / f'm2_46_counterfactual_jepa_multistep_seed{seed}.pt'
        base = {'encoder': enc.state_dict(), 'target_encoder': tgt.state_dict(), 'config': {'state_dim': 127, 'latent_dim': args.latent, 'hidden': args.hidden, 'action_dim': 5, 'ema': args.ema}, 'sm': sm, 'ss': ss, 'am': am, 'ast': ast}
        torch.save({**base, 'predictor': one_pred_state}, ck1); torch.save({**base, 'predictor': pred.state_dict(), 'config': {**base['config'], 'ft_epochs': args.ft_epochs, 'horizon': H}}, ck2)
        rows.append({'seed': seed, 'one_step_unseenD_branches': one1, 'effective_rank_train': erank, 'multistep_one_step_model_unseenD': ms_one, 'multistep_finetuned_unseenD': ms_ft, 'one_step_after_ft_unseenD_branches': one2, 'ckpt_onestep': str(ck1.resolve().relative_to(ROOT.resolve())).replace('\\', '/'), 'ckpt_multistep': str(ck2.resolve().relative_to(ROOT.resolve())).replace('\\', '/')})
    payload = {'stage': 'M2.46', 'protocol': 'reports/M2_46_反事实多布局JEPA方案.md', 'scope': 'true state JEPA with real 4-action counterfactual branches on multi-layout nine-object scene; online encoder + EMA target + action-conditioned predictor + latent MSE; train A/B/C, unseen D; H=8 predictor fine-tune on teacher rollouts; NOT planner/policy/visual/real robot', 'data': str(args.branches.relative_to(ROOT)).replace('\\', '/'), 'seeds': args.seeds, 'epochs': args.epochs, 'ft_epochs': args.ft_epochs, 'horizon': H, 'latent': args.latent, 'hidden': args.hidden, 'ema': args.ema, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print('wrote', args.out, flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
