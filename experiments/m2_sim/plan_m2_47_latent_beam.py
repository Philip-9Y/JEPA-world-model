"""M2.47b: beam search / receding-horizon planning in the M2.46 multi-layout
state-JEPA latent space. Train A/B/C, zero-shot plan layouts A/B/C/D.
First-action prior: M2.41 BC policy on real state. Future-action prior: M2.47
latent action prior. Value: M2.47 goal-conditioned progress head on predicted
latents. Every step executes the chosen first action in real MuJoCo and replans."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import mujoco
from .train_m2_45_multilayout_jepa import Encoder, Predictor
from .train_m2_41_multilayout_policy import GoalXYGRU
from .train_m2_12_latent_action import LatentActionPriorNet
from .train_m2_47_latent_prior_value import ProgressValue
from .m2_41_layouts import LAYOUTS
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid
from .reach_baseline import REPORTS_DIR, ROOT

NAMES = ['approach', 'descend', 'close', 'lift']


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_47_latent_beam_results.json')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--horizon', type=int, default=3); ap.add_argument('--beam', type=int, default=8); ap.add_argument('--lam-v', type=float, default=1.0); ap.add_argument('--max-decisions', type=int, default=90)
    ap.add_argument('--layouts', nargs='+', default=['A', 'B', 'C', 'D'])
    ap.add_argument('--device', default='auto')
    ap.add_argument('--value-type', choices=['progress', 'readiness'], default='progress')
    ap.add_argument('--bc-topk', type=int, default=4, help='restrict candidate skills to BC top-k (4 = all)')
    ap.add_argument('--trace-out', type=Path, default=None, help='optional JSON path for per-decision trace')
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else ('cpu' if args.device == 'auto' else args.device))
    rows = []; t0 = time.perf_counter(); trace_rows = []
    for seed in args.seeds:
        wck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{seed}.pt', map_location='cpu', weights_only=False); cfg = wck['config']
        enc = Encoder(127, cfg['hidden'], cfg['latent_dim']).to(device); enc.load_state_dict(wck['encoder']); enc.eval()
        pred = Predictor(cfg['latent_dim'], 5, cfg['hidden']).to(device); pred.load_state_dict(wck['predictor']); pred.eval()
        sm = torch.tensor(wck['sm']).float().to(device); ss = torch.tensor(wck['ss']).float().to(device); am = torch.tensor(wck['am']).float().to(device); ast = torch.tensor(wck['ast']).float().to(device)
        pck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_47_latent_prior_value/m2_47_latent_prior_seed{seed}.pt', map_location='cpu', weights_only=False); prior = LatentActionPriorNet(32, 64, 4).to(device); prior.load_state_dict(pck['state_dict']); prior.eval()
        vname = 'm2_47_progress_value' if args.value_type == 'progress' else 'm2_47_readiness_value'
        vck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_47_latent_prior_value/{vname}_seed{seed}.pt', map_location='cpu', weights_only=False); val = ProgressValue(32, 128).to(device); val.load_state_dict(vck['state_dict']); val.eval(); gm = torch.tensor(vck['gm']).float().to(device); gs = torch.tensor(vck['gs']).float().to(device)
        bck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_41_multilayout_policy/m2_41_multilayout_policy_seed{seed}.pt', map_location='cpu', weights_only=False); bc = GoalXYGRU(129, 64).to(device); bc.load_state_dict(bck['policy']); bc.eval(); bsm = torch.tensor(bck['sm']).float().to(device); bss = torch.tensor(bck['ss']).float().to(device); bgm = torch.tensor(bck['gm']).float().to(device); bgs = torch.tensor(bck['gs']).float().to(device)
        if device.type == 'cuda': torch.cuda.reset_peak_memory_stats()
        def choose_action(s_raw, goal_xy, cs, bc_hidden):
            s_n = (torch.tensor(s_raw).float().to(device) - sm) / ss
            with torch.no_grad():
                z0 = enc(s_n[None])[0]
                bcin = torch.cat([(torch.tensor(s_raw).float().to(device) - bsm) / bss, ((torch.tensor(goal_xy).float().to(device) - bgm) / bgs)]).float()[None, None, :]
                bc_logits, bc_hidden = bc(bcin, bc_hidden)
                bc_logp = F.log_softmax(bc_logits[0, 0], dim=-1)
                g = ((torch.tensor(goal_xy).float().to(device) - gm) / gs)[None]
                acts_all = torch.tensor([(np.asarray(cs[n], dtype=np.float32) - wck['am']) / wck['ast'] for n in NAMES], dtype=torch.float32, device=device)
                kc = min(args.bc_topk, 4); cand = torch.topk(bc_logp, kc).indices.tolist(); acts = acts_all[cand]; bc_cand_lp = bc_logp[cand]
                beams = [(z0, [], 0.0)]
                for depth in range(args.horizon):
                    B = len(beams); zs = torch.stack([b[0] for b in beams]); pr = F.log_softmax(prior(zs), dim=-1)
                    zin = zs.repeat_interleave(kc, 0); ain = acts.repeat(B, 1); zn = pred(zin, ain).view(B, kc, 32)
                    vv = val(zn.reshape(-1, 32), g.expand(B * kc, 2)).view(B, kc)
                    if args.value_type == 'readiness': vv = torch.sigmoid(vv)
                    prior_lp = bc_cand_lp[None, :].expand(B, kc) if depth == 0 else pr[:, cand]
                    sc = torch.tensor([b[2] for b in beams], dtype=torch.float32, device=device)[:, None] + prior_lp + args.lam_v * vv
                    tot = sc.reshape(-1); k = min(args.beam, len(tot)); topv, topi = torch.topk(tot, k)
                    nb = []
                    for vl, ii in zip(topv.tolist(), topi.tolist()):
                        bi, ci = divmod(ii, kc); a = cand[ci]; nb.append((zn[bi, ci].detach(), beams[bi][1] + [a], float(vl)))
                    beams = nb
                best = beams[0]; chosen = int(best[1][0]); bc_choice = int(bc_logp.argmax())
            return chosen, bc_choice, best[1], best[2], None, bc_hidden
        def run_layout(lname):
            m, d, targets = build_scene('M2.47 latent beam ' + lname, positions=LAYOUTS[lname]); runs = []
            for oi, t in enumerate(targets):
                set_home(m, d); cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'grid_{oi}'); z0 = float(d.xpos[cube][2]); goal = np.array(t[:2], dtype=np.float32); cs = controls(t); seq = []; bc_hidden = None; trace = []; plan_ms_list = []
                for step in range(args.max_decisions):
                    s = np.concatenate([d.qpos, d.qvel]).astype(np.float32); tplan = time.perf_counter(); chosen, bc_choice, best_seq, best_score, _, bc_hidden = choose_action(s, goal, cs, bc_hidden); plan_ms = (time.perf_counter() - tplan) * 1000
                    plan_ms_list.append(plan_ms); trace.append({'decision': step + 1, 'chosen': chosen, 'bc_choice': bc_choice, 'best_sequence': best_seq, 'best_score': round(best_score, 5), 'plan_ms': round(plan_ms, 3)})
                    seq.append(chosen); d.ctrl[:] = cs[NAMES[chosen]]
                    for _ in range(25): mujoco.mj_step(m, d)
                    mujoco.mj_forward(m, d)
                    gainmm = (float(d.xpos[cube][2]) - z0) * 1000; con = contacts_to_grid(m, d, oi); xy = float(np.linalg.norm(np.array(d.xpos[cube][:2]) - goal)) * 1000
                    if step > 5 and gainmm >= 80 and con >= 1: break
                gain = (float(d.xpos[cube][2]) - z0) * 1000; con = contacts_to_grid(m, d, oi); xy = float(np.linalg.norm(np.array(d.xpos[cube][:2]) - goal)) * 1000
                runs.append({'success': bool(gain >= 50 and con >= 1), 'gain_mm': gain, 'xy_mm': xy, 'contacts': con, 'steps': len(seq), 'seq': seq, 'mean_plan_ms': float(np.mean(plan_ms_list)), 'p95_plan_ms': float(np.percentile(plan_ms_list, 95)), 'changed_from_bc': int(sum(a != tr['bc_choice'] for a, tr in zip(seq, trace)))})
                print(f'  seed{seed} {lname} target{oi}: success={gain >= 50 and con >= 1} gain={gain:.1f}mm xy={xy:.1f}mm contacts={con} steps={len(seq)} seq_counts={[seq.count(k) for k in range(4)]} seq_first20={seq[:20]}', flush=True)
                trace_rows.append({'seed': seed, 'layout': lname, 'target': oi, 'success': bool(gain >= 50 and con >= 1), 'steps': len(seq), 'trace': trace})
            return runs
        out = {}; total_ok = 0; total_n = 0
        for lname in args.layouts:
            runs = run_layout(lname); ok = sum(r['success'] for r in runs); total_ok += ok; total_n += len(runs); out[lname] = {'success': f'{ok}/{len(runs)}', 'gains_mm': [round(r['gain_mm'], 1) for r in runs], 'steps': [r['steps'] for r in runs], 'xy_mm': [round(r['xy_mm'], 1) for r in runs], 'per_target': [{k: v for k, v in r.items() if k != 'seq'} for r in runs]}
            pm = [r["mean_plan_ms"] for r in runs]
            print(f'  [{lname}] mean_target_plan_ms={np.mean(pm):.2f} p95_target_plan_ms={np.percentile(pm,95):.2f} mean_changed_from_bc={np.mean([r["changed_from_bc"] for r in runs]):.1f}', flush=True)
            print(f'seed{seed} layout {lname}: {ok}/{len(runs)} success; gains {[round(r["gain_mm"], 1) for r in runs]}', flush=True)
        rows.append({'seed': seed, 'layout_results': out, 'total_success': f'{total_ok}/{total_n}', 'peak_vram_mb': (torch.cuda.max_memory_allocated() / 1024**2) if device.type == 'cuda' else None, 'mean_plan_ms_all': float(np.mean([r['mean_plan_ms'] for lr in out.values() for r in lr['per_target']])), 'p95_plan_ms_all': float(np.percentile([r['mean_plan_ms'] for lr in out.values() for r in lr['per_target']], 95))})
    payload = {'stage': 'M2.47b', 'protocol': 'reports/M2_47_潜空间beam规划方案.md', 'scope': 'beam search in M2.46 multi-layout state-JEPA latent space; M2.41 BC first-step prior; M2.47 latent prior future actions; M2.47 goal-conditioned value (' + args.value_type + '); M2.46 multistep predictor; real MuJoCo reobserve/replan; train A/B/C, zero-shot A/B/C/D; hand-coded low-level executor; NOT CEM/RL/pure-JEPA/no-visual', 'value_type': args.value_type, 'bc_topk': args.bc_topk, 'horizon': args.horizon, 'beam': args.beam, 'lam_v': args.lam_v, 'seeds': args.seeds, 'layouts': args.layouts, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if args.trace_out is not None:
        args.trace_out.parent.mkdir(parents=True, exist_ok=True); args.trace_out.write_text(json.dumps(trace_rows, ensure_ascii=False) + '\n', encoding='utf-8'); print('wrote trace', args.trace_out, flush=True)
    print('wrote', args.out, 'wall', round(payload['wall_seconds_total'], 1), flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
