"""M2.52b: BC-free latent beam with a recurrent goal-conditioned latent policy.
First-step candidate/prior comes from M2.52 GRU (carrying hidden across real decisions);
future-action prior = M2.47 latent action prior; dynamics=M2.46; value=M2.47 readiness.
No M2.41 BC is loaded. Real MuJoCo re-observe/replan."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import mujoco
from .train_m2_45_multilayout_jepa import Encoder, Predictor
from .train_m2_47_latent_prior_value import ProgressValue
from .train_m2_52_goal_latent_gru import GoalLatentGRU
from .train_m2_12_latent_action import LatentActionPriorNet
from .m2_41_layouts import LAYOUTS
from .reach_baseline import REPORTS_DIR, ROOT
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid

NAMES = ['approach', 'descend', 'close', 'lift']


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_52_gru_beam_results.json'); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--layouts', nargs='+', default=['A', 'B', 'C', 'D', 'E'])
    ap.add_argument('--horizon', type=int, default=3); ap.add_argument('--beam', type=int, default=8); ap.add_argument('--topk', type=int, default=2); ap.add_argument('--lam-v', type=float, default=1.0); ap.add_argument('--max-decisions', type=int, default=90); ap.add_argument('--trace-out', type=Path, default=None)
    ap.add_argument('--gru-ckpt', type=Path, default=None)
    args = ap.parse_args(); torch.set_num_threads(4); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); rows = []; traces = []; t0 = time.perf_counter()
    for seed in args.seeds:
        wck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{seed}.pt', map_location='cpu', weights_only=False); cfg = wck['config']
        enc = Encoder(127, cfg['hidden'], cfg['latent_dim']).to(device); enc.load_state_dict(wck['encoder']); enc.eval()
        pred = Predictor(cfg['latent_dim'], 5, cfg['hidden']).to(device); pred.load_state_dict(wck['predictor']); pred.eval()
        sm = torch.tensor(wck['sm']).float().to(device); ss = torch.tensor(wck['ss']).float().to(device); am = torch.tensor(wck['am']).float().to(device); ast = torch.tensor(wck['ast']).float().to(device)
        vck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_47_latent_prior_value/m2_47_readiness_value_seed{seed}.pt', map_location='cpu', weights_only=False); val = ProgressValue(32, 128).to(device); val.load_state_dict(vck['state_dict']); val.eval(); gm = torch.tensor(vck['gm']).float().to(device); gs = torch.tensor(vck['gs']).float().to(device)
        pck = torch.load(ROOT / f'experiments/m2_sim/runs/m2_47_latent_prior_value/m2_47_latent_prior_seed{seed}.pt', map_location='cpu', weights_only=False); lp = LatentActionPriorNet(32, 64, 4).to(device); lp.load_state_dict(pck['state_dict']); lp.eval()
        gck_path = args.gru_ckpt if args.gru_ckpt is not None else (ROOT / f'experiments/m2_sim/runs/m2_52_goal_latent_gru/m2_52_goal_latent_gru_seed{seed}.pt')
        gck = torch.load(gck_path, map_location='cpu', weights_only=False); gru = GoalLatentGRU(34, 64, 4).to(device); gru.load_state_dict(gck['state_dict']); gru.eval()
        print(f'seed{seed}: BC-FREE beam: first prior/candidates=GRU(latent+goal, memory); future=latent prior; dynamics=M2.46; value=readiness; topk={args.topk}', flush=True)
        def choose(s_raw, goal_xy, cs, hidden):
            tpn = time.perf_counter(); st = torch.tensor(s_raw).float().to(device); z0 = enc(((st - sm) / ss)[None])[0]
            gnn = ((torch.tensor(goal_xy).float().to(device) - gm) / gs); gn = ((torch.tensor(goal_xy).float().to(device) - torch.tensor(gck['gm']).float().to(device)) / torch.tensor(gck['gs']).float().to(device))
            acts = torch.tensor([(np.asarray(cs[n], dtype=np.float32) - wck['am']) / wck['ast'] for n in NAMES], dtype=torch.float32, device=device)
            with torch.no_grad():
                gl_logits, hidden = gru(torch.cat([z0, gn])[None, None, :], hidden); gl = F.log_softmax(gl_logits[0, 0], dim=-1); cand = torch.topk(gl, args.topk).indices.tolist(); cad = acts[cand]; cgl = gl[cand]; beams = [(z0, [], 0.0)]
                for depth in range(args.horizon):
                    B = len(beams); zs = torch.stack([b[0] for b in beams]); pr = F.log_softmax(lp(zs), dim=-1); zin = zs.repeat_interleave(args.topk, 0); ain = cad.repeat(B, 1); zn = pred(zin, ain).view(B, args.topk, 32); vv = torch.sigmoid(val(zn.reshape(-1, 32), gnn[None].expand(B * args.topk, 2))).view(B, args.topk)
                    prior_lp = cgl[None, :].expand(B, args.topk) if depth == 0 else pr[:, cand]
                    sc = torch.tensor([b[2] for b in beams], device=device)[:, None] + prior_lp + args.lam_v * vv; topv, topi = torch.topk(sc.reshape(-1), min(args.beam, B * args.topk)); nb = []
                    for vl, ii in zip(topv.tolist(), topi.tolist()):
                        bi, ci = divmod(ii, args.topk); nb.append((zn[bi, ci].detach(), beams[bi][1] + [cand[ci]], float(vl)))
                    beams = nb
                chosen = int(beams[0][1][0]); pchoice = int(gl.argmax()); return chosen, pchoice, beams[0][1], beams[0][2], (time.perf_counter() - tpn) * 1000, [float(x) for x in gl.tolist()], [NAMES[c] for c in cand], hidden
        out = {}; tot_ok = 0; tot_n = 0
        for lname in args.layouts:
            m, d, targets = build_scene('M2.52 GRU latent beam ' + lname, positions=LAYOUTS[lname]); runs = []
            for oi, t in enumerate(targets):
                set_home(m, d); cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'grid_{oi}'); z0 = float(d.xpos[cube][2]); goal = np.array(t[:2], dtype=np.float32); cs = controls(t); seq = []; trace = []; pms = []; hidden = None
                for step in range(args.max_decisions):
                    s = np.concatenate([d.qpos, d.qvel]).astype(np.float32); chosen, pchoice, bestseq, bscore, pms1, glog, cands, hidden = choose(s, goal, cs, hidden); pms.append(pms1); seq.append(chosen); trace.append({'decision': step + 1, 'chosen': NAMES[chosen], 'prior_choice': NAMES[pchoice], 'candidates': cands, 'best_sequence': [NAMES[a] for a in bestseq], 'best_score': round(bscore, 5), 'plan_ms': round(pms1, 3)}); d.ctrl[:] = cs[NAMES[chosen]]
                    for _ in range(25): mujoco.mj_step(m, d)
                    mujoco.mj_forward(m, d)
                    if step > 5 and (float(d.xpos[cube][2]) - z0) >= .08 and contacts_to_grid(m, d, oi) >= 1: break
                gain = (float(d.xpos[cube][2]) - z0) * 1000; con = contacts_to_grid(m, d, oi); xy = float(np.linalg.norm(np.array(d.xpos[cube][:2]) - goal)) * 1000; ok = bool(gain >= 50 and con >= 1); runs.append({'success': ok, 'gain_mm': gain, 'xy_mm': xy, 'contacts': con, 'steps': len(seq), 'mean_plan_ms': float(np.mean(pms)), 'p95_plan_ms': float(np.percentile(pms, 95)), 'seq': seq}); traces.append({'seed': seed, 'layout': lname, 'target': oi, 'success': ok, 'trace': trace})
                print(f'  seed{seed} {lname} target{oi}: {"OK" if ok else "FAIL"} gain={gain:.1f}mm steps={len(seq)} mean_ms={np.mean(pms):.2f}', flush=True)
            ok = sum(r['success'] for r in runs); tot_ok += ok; tot_n += len(runs); out[lname] = {'success': f'{ok}/{len(runs)}', 'gains_mm': [round(r['gain_mm'], 1) for r in runs], 'steps': [r['steps'] for r in runs], 'per_target': [{k: v for k, v in r.items() if k != 'seq'} for r in runs]}; print(f'seed{seed} layout {lname}: {ok}/{len(runs)}', flush=True)
        rows.append({'seed': seed, 'layout_results': out, 'total_success': f'{tot_ok}/{tot_n}'}); print('SEED', seed, 'TOTAL', f'{tot_ok}/{tot_n}', flush=True)
    payload = {'stage': 'M2.52b', 'protocol': 'reports/M2_52_带记忆潜空间策略与无BC规划方案.md', 'scope': 'BC-free latent beam: first-step GRU goal-conditioned latent policy with hidden state; future prior M2.47 latent prior; M2.46 predictor; M2.47 readiness value; real MuJoCo replan; train ABC, zero-shot D/E; hand executor; not pure JEPA/RL/CEM/visual', 'seeds': args.seeds, 'layouts': args.layouts, 'topk': args.topk, 'horizon': args.horizon, 'beam': args.beam, 'results': rows, 'wall_seconds_total': time.perf_counter() - t0}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if args.trace_out: args.trace_out.write_text(json.dumps(traces, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', args.out, 'wall', round(payload['wall_seconds_total'], 1), flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
