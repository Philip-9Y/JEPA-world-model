"""M2.53: DAgger for the recurrent goal-conditioned latent policy.
Roll out the current GRU policy on A/B/C; at visited states label the expert BC
action (BC hidden state carried per episode). Train GRU on teacher sequences +
on-policy visited states. At planning time BC is NOT loaded."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import mujoco
from .train_m2_45_multilayout_jepa import Encoder
from .train_m2_52_goal_latent_gru import GoalLatentGRU
from .train_m2_41_multilayout_policy import GoalXYGRU
from .m2_41_layouts import LAYOUTS
from .reach_baseline import REPORTS_DIR, ROOT
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid

NAMES = ['approach', 'descend', 'close', 'lift']


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_41_multilayout_teacher.npz')
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_53_dagger_gru_results.json')
    ap.add_argument('--ckpt-dir', type=Path, default=ROOT / 'experiments/m2_sim/runs/m2_53_dagger_gru')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--rounds', type=int, default=2); ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--expert', choices=['bc', 'm249'], default='bc')
    ap.add_argument('--init-ckpt', type=Path, default=None)
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.data, allow_pickle=False); S = d['states'].astype(np.float32); K = d['skills'].astype(np.int64); P = d['positions'].astype(np.float32); names = [str(x) for x in d['layout_names']]
    trL = [names.index(x) for x in ['A', 'B', 'C']]; teL = names.index('D'); eeL = names.index('E') if 'E' in names else None
    gm = P[trL].reshape(-1, 2).mean(0); gs = P[trL].reshape(-1, 2).std(0) + 1e-6; goals = ((P - gm) / gs).astype(np.float32)
    wck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{args.seed}.pt', map_location='cpu', weights_only=False); cfg = wck['config']; sm, ss = wck['sm'], wck['ss']
    sm_t = torch.tensor(sm).float().to(device); ss_t = torch.tensor(ss).float().to(device)
    enc = Encoder(127, cfg['hidden'], cfg['latent_dim']).to(device); enc.load_state_dict(wck['encoder']); enc.eval()
    for p in enc.parameters(): p.requires_grad_(False)
    bck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_41_multilayout_policy/m2_41_multilayout_policy_seed{args.seed}.pt', map_location='cpu', weights_only=False)
    bc = GoalXYGRU(129, 64).to(device); bc.load_state_dict(bck['policy']); bc.eval()
    for p in bc.parameters(): p.requires_grad_(False)
    bsm = torch.tensor(bck['sm']).float().to(device); bss = torch.tensor(bck['ss']).float().to(device); bgm = torch.tensor(bck['gm']).float().to(device); bgs = torch.tensor(bck['gs']).float().to(device)
    with torch.no_grad(): zt_all = enc(torch.tensor((S - sm) / ss).to(device)).cpu().numpy()  # online latents of teacher states
    # teacher sequences A/B/C: online encoder latents + goal xy
    def teacher_xy(idx):
        z = zt_all[idx].reshape(-1, 90, 32); g = np.repeat(goals[idx][:, :, None, :], 90, axis=2).reshape(-1, 90, 2); y = K[idx].reshape(-1, 90)
        return torch.tensor(np.concatenate([z, g], axis=2)).float().to(device), torch.tensor(y).long().to(device)
    xtr_teacher, ytr_teacher = teacher_xy(trL); xva, yva = teacher_xy([teL]); xve, yve = teacher_xy([eeL]) if eeL is not None else (None, None)
    counts = torch.bincount(ytr_teacher.reshape(-1), minlength=4).float(); wcls = (ytr_teacher.numel() / (4 * counts.clamp(min=1))).to(device)

    m249_ctrl = None
    if args.expert == 'm249':
        from experiments.studio.jepa_multi_live import M249LiveController
        m249_ctrl = M249LiveController(model_seed=args.seed, device=device)
    def collect(net):
        """Run greedy GRU policy on A/B/C; BC labels visited states (BC hidden carried)."""
        Xs = []; Ys = []; meta = []
        for li in trL:
            m, dd, targets = build_scene('M2.53 DAgger ' + names[li], positions=LAYOUTS[names[li]])
            for oi, t in enumerate(targets):
                set_home(m, dd); goal = np.array(t[:2], dtype=np.float32); gn = ((torch.tensor(goal).to(device) - torch.tensor(gm).to(device)) / torch.tensor(gs).to(device)); cs = controls(t); hidden = None; bc_hidden = None
                if m249_ctrl is not None: m249_ctrl.set_target(goal, cs)
                X = []; Y = []
                for step in range(90):
                    s = np.concatenate([dd.qpos, dd.qvel]).astype(np.float32); st = torch.tensor(s).to(device); z = enc(((st - sm_t) / ss_t)[None])[0]
                    with torch.no_grad():
                        gl, hidden = net(torch.cat([z, gn])[None, None, :], hidden); act = int(gl[0, 0].argmax())
                        bcin = torch.cat([(st - bsm) / bss, (torch.tensor(goal).to(device) - bgm) / bgs])[None, None, :]; bl, bc_hidden = bc(bcin, bc_hidden); label = int(bl[0, 0].argmax())
                        if m249_ctrl is not None: label = int(m249_ctrl.choose_action(s)[0])
                    X.append(np.concatenate([z.detach().cpu().numpy(), gn.cpu().numpy()]).astype(np.float32)); Y.append(label); dd.ctrl[:] = cs[NAMES[act]]
                    for _ in range(25): mujoco.mj_step(m, dd)
                Xs.append(np.asarray(X)); Ys.append(np.asarray(Y, dtype=np.int64)); meta.append({'layout': names[li], 'target': oi, 'labels': [int(x) for x in Y]})
        return np.asarray(Xs), np.asarray(Ys), meta

    rows = []; net = None; t0 = time.perf_counter()
    for rnd in range(args.rounds):
        if rnd == 0:
            net = GoalLatentGRU(34, 64, 4).to(device)
            init_path = args.init_ckpt if args.init_ckpt is not None else (ROOT / f'experiments/m2_sim/runs/m2_52_goal_latent_gru/m2_52_goal_latent_gru_seed{args.seed}.pt')
            init_ck = torch.load(init_path, map_location='cpu', weights_only=False)
            net.load_state_dict(init_ck['state_dict']); net.eval()
        Xs, Ys, meta = collect(net); print(f'round {rnd}: DAgger visited {len(Xs)}x90 states; BC-label majority {np.bincount(Ys.reshape(-1),minlength=4).tolist()}', flush=True)
        xv = torch.tensor(Xs).float().to(device); yv = torch.tensor(Ys).long().to(device)
        # aggregate teacher + all rounds' visited states
        if rnd == 0: xagg, yagg = xtr_teacher, ytr_teacher
        xagg = torch.cat([xagg, xv], 0); yagg = torch.cat([yagg, yv], 0)
        # class weights over aggregate
        cc = torch.bincount(yagg.reshape(-1), minlength=4).float(); wc = (yagg.numel() / (4 * cc.clamp(min=1))).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=5e-4, weight_decay=1e-4)
        for ep in range(args.epochs):
            net.train(); perm = torch.randperm(len(xagg), device=device); ls = []
            for i in range(0, len(perm), 16):
                j = perm[i:i + 16]; logits, _ = net(xagg[j]); loss = F.cross_entropy(logits.reshape(-1, 4), yagg[j].reshape(-1), weight=wc); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
            if ep == 0 or (ep + 1) % 25 == 0 or ep == args.epochs - 1: print(f' round {rnd} epoch {ep+1:03d}: loss={np.mean(ls):.5f}', flush=True)
        net.eval()
        def ev(x, y):
            with torch.no_grad(): pr = net(x)[0].argmax(-1).cpu().numpy(); yy = y.cpu().numpy(); return float((pr.reshape(-1) == yy.reshape(-1)).mean())
        aD = ev(xva, yva); aE = ev(xve, yve) if xve is not None else None
        ck = args.ckpt_dir / f'm2_53_dagger_gru_seed{args.seed}_round{rnd}.pt'; torch.save({'state_dict': net.state_dict(), 'config': {'latent_dim': 32, 'hidden': 64, 'n_actions': 4}, 'jepa_seed': args.seed, 'gm': gm, 'gs': gs, 'round': rnd}, ck)
        row = {'round': rnd, 'agg_sequences': int(len(xagg)), 'D_teacher_acc': aD, 'E_teacher_acc': aE, 'ckpt': str(ck.relative_to(ROOT)).replace('\\', '/')}; rows.append(row); print(f'round{rnd} D_teacher_acc={aD:.3f} E_teacher_acc={aE if aE is None else round(aE,3)} -> {ck.name}', flush=True)
    payload = {'stage': 'M2.53/M2.54', 'protocol': 'reports/M2_53_DAgger潜空间策略方案.md', 'scope': 'DAgger for recurrent goal-latent GRU: on-policy visited states labeled by ' + ('M2.49 planner' if args.expert == 'm249' else 'M2.41 BC') + ' expert; BC not loaded in planner; A/B/C train only, D/E teacher eval; not RL/visual', 'seed': args.seed, 'rounds': args.rounds, 'epochs': args.epochs, 'expert': args.expert, 'init_ckpt': str(args.init_ckpt) if args.init_ckpt else None, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print('wrote', args.out, flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
