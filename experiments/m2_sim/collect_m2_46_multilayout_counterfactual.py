"""M2.46 data: real MuJoCo 4-action counterfactual branches in the nine-object
multi-layout same-scene task. Reuses teacher states from m2_41_multilayout_teacher.npz;
at each state, reset qpos/qvel and really execute each of 4 skills for 25 steps."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, mujoco
from .m2_41_layouts import LAYOUTS
from .reach_baseline import REPORTS_DIR, ROOT
from scripts.lift_nine_same_scene import build_scene, controls

DECISION_STEPS = 25
NAMES = ['approach', 'descend', 'close', 'lift']


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_41_multilayout_teacher.npz')
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/m2_sim/data/m2_46_multilayout_counterfactual.npz')
    ap.add_argument('--json', type=Path, default=REPORTS_DIR / 'm2_46_multilayout_counterfactual_dataset.json')
    ap.add_argument('--step', type=int, default=1, help='use every k-th teacher state (1=all 90)')
    args = ap.parse_args(); t0 = time.perf_counter()
    d = np.load(args.data, allow_pickle=False); S = d['states'].astype(np.float32); K = d['skills'].astype(np.int64); lnames = [str(x) for x in d['layout_names']]
    assert lnames == list(LAYOUTS.keys()), (lnames, list(LAYOUTS.keys()))
    rows_s, rows_a, rows_n, rows_l, rows_o, rows_t, rows_ai, rows_tr, rows_teach = [], [], [], [], [], [], [], [], []
    for li, lname in enumerate(lnames):
        model, data, targets = build_scene('M2.46 counterfactual ' + lname, positions=LAYOUTS[lname])
        cs_all = [controls(t) for t in targets]
        for oi in range(9):
            cs = cs_all[oi]
            for t in range(0, 90, args.step):
                state = S[li, oi, t]
                for ai, nm in enumerate(NAMES):
                    mujoco.mj_resetData(model, data); data.qpos[:] = state[:68]; data.qvel[:] = state[68:]
                    data.ctrl[:] = cs[nm]; mujoco.mj_forward(model, data)
                    for _ in range(DECISION_STEPS): mujoco.mj_step(model, data)
                    nxt = np.concatenate([data.qpos, data.qvel]).astype(np.float32)
                    rows_s.append(state); rows_a.append(np.asarray(cs[nm], dtype=np.float32)); rows_n.append(nxt)
                    rows_l.append(li); rows_o.append(oi); rows_t.append(t); rows_ai.append(ai)
                    rows_tr.append(li < 3); rows_teach.append(ai == int(K[li, oi, t]))
            print(f'{lname} target {oi}: branches done wall={time.perf_counter()-t0:.1f}s', flush=True)
    out = {'states': np.asarray(rows_s, dtype=np.float32), 'actions': np.asarray(rows_a, dtype=np.float32), 'next_states': np.asarray(rows_n, dtype=np.float32),
           'layout_index': np.asarray(rows_l, dtype=np.int64), 'obj_id': np.asarray(rows_o, dtype=np.int16), 'decision_t': np.asarray(rows_t, dtype=np.int16),
           'action_index': np.asarray(rows_ai, dtype=np.int8), 'is_train': np.asarray(rows_tr, dtype=bool), 'is_teacher': np.asarray(rows_teach, dtype=bool),
           'layout_names': np.asarray(lnames)}
    args.out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(args.out, **out)
    summary = {'stage': 'M2.46a', 'data': str(args.out.relative_to(ROOT)).replace('\\', '/'), 'source': str(args.data.relative_to(ROOT)).replace('\\', '/'),
               'layouts': list(lnames), 'step': args.step, 'branches_per_state': 4, 'total_transitions': len(rows_s), 'train_transitions': int(np.sum(rows_tr)), 'unseenD_transitions': int(np.sum(~np.asarray(rows_tr))),
               'teacher_action_fraction': float(np.mean(rows_teach)), 'action_counts_train': {NAMES[i]: int(np.sum(np.asarray(rows_tr) & (np.asarray(rows_ai) == i))) for i in range(4)},
               'observation_definition': 'state127 = current qpos68+qvel59; true next state after 25 mj_step with teacher-target candidate controls', 'wall_seconds': time.perf_counter() - t0,
               'note': 'Real MuJoCo branch executions; raw local ignored; no training yet.'}
    args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('wrote', args.out, 'total', len(rows_s), 'train', summary['train_transitions'], 'unseenD', summary['unseenD_transitions'], 'wall', round(summary['wall_seconds'], 1), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
