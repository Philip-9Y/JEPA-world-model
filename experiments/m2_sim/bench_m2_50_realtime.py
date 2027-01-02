"""M2.50: end-to-end real-time cadence benchmark for the M2.49 top-2 multi-object
JEPA live controller. Real MuJoCo 25-step decisions + studio 640x480 offscreen
render + 50ms/20Hz wall-clock pacing. No replay, no saved action traces."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, mujoco, torch
from experiments.studio.jepa_multi_live import M249LiveController, evaluate_success_multi, MULTI_NAMES
from experiments.studio.scenes import render_scene, LIVE_CAMERA
from experiments.m2_sim.m2_41_layouts import LAYOUTS
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid
from experiments.m2_sim.reach_baseline import REPORTS_DIR, ROOT


def stats(xs):
    xs = np.asarray(xs, dtype=np.float64)
    if len(xs) == 0: return {"n": 0}
    return {"n": int(len(xs)), "mean": float(xs.mean()), "p50": float(np.percentile(xs, 50)), "p95": float(np.percentile(xs, 95)), "p99": float(np.percentile(xs, 99)), "max": float(xs.max())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0]); ap.add_argument('--layouts', nargs='+', default=['A', 'D', 'E'])
    ap.add_argument('--render', type=int, default=1); ap.add_argument('--width', type=int, default=640); ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--pace-ms', type=float, default=50.0); ap.add_argument('--max-decisions', type=int, default=90)
    ap.add_argument('--cache-renderer', type=int, default=0, help='reuse one mujoco.Renderer per layout instead of creating/closing every frame')
    ap.add_argument('--out', type=Path, default=REPORTS_DIR / 'm2_50_realtime_bench_results.json')
    args = ap.parse_args(); rows = []; t_all = time.perf_counter(); device = 'cuda' if torch.cuda.is_available() else 'cpu'
    all_plan = []; all_sim = []; all_render = []; all_work = []; all_period = []
    print(f'M2.50 realtime benchmark | controller=M2.49 top2 latent beam | render={bool(args.render)} {args.width}x{args.height} cache={bool(args.cache_renderer)} | pace={args.pace_ms}ms | device={device}', flush=True)
    for seed in args.seeds:
        t_load = time.perf_counter(); ctrl = M249LiveController(model_seed=seed, device=device); load_ms = (time.perf_counter() - t_load) * 1000
        if device == 'cuda': torch.cuda.reset_peak_memory_stats()
        for lname in args.layouts:
            m, d, targets = build_scene('M2.50 live bench ' + lname, positions=LAYOUTS[lname]); runs = []
            cached_renderer = None; cached_cam = None
            if args.render and args.cache_renderer:
                cached_renderer = mujoco.Renderer(m, height=args.height, width=args.width)
                cached_cam = mujoco.MjvCamera(); cached_cam.lookat[:] = LIVE_CAMERA.get('lookat', [0.60, 0.0, 0.08]); cached_cam.distance = float(LIVE_CAMERA.get('distance', 1.60)); cached_cam.azimuth = float(LIVE_CAMERA.get('azimuth', 142.0)); cached_cam.elevation = float(LIVE_CAMERA.get('elevation', -27.0))
            for oi, t in enumerate(targets):
                set_home(m, d); cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'grid_{oi}'); z0 = float(d.xpos[cube][2]); goal_xy = np.array(t[:2], dtype=np.float32); cs = controls(t)
                ctrl.set_target(goal_xy, cs); seq = []; info_rows = []
                plan_ms = []; sim_ms = []; render_ms = []; work_ms = []; period_ms = []; frame_count = 0; ep_t0 = time.perf_counter()
                for step in range(args.max_decisions):
                    t_dec = time.perf_counter(); state = np.concatenate([d.qpos, d.qvel]).astype(np.float32)
                    chosen, info = ctrl.choose_action(state); seq.append(chosen); info_rows.append(info)
                    d.ctrl[:] = cs[MULTI_NAMES[chosen]]
                    ts = time.perf_counter()
                    for _ in range(25): mujoco.mj_step(m, d)
                    mujoco.mj_forward(m, d); sim_ms.append((time.perf_counter() - ts) * 1000)
                    if args.render:
                        tr = time.perf_counter()
                        if cached_renderer is not None:
                            cached_renderer.update_scene(d, camera=cached_cam); rgb = cached_renderer.render().copy()
                        else:
                            rgb = render_scene(m, d, args.width, args.height, LIVE_CAMERA)
                        render_ms.append((time.perf_counter() - tr) * 1000); frame_count += 1
                    else: render_ms.append(0.0)
                    ev = evaluate_success_multi(m, d, oi, goal_xy, z0); plan_ms.append(float(info['plan_ms'])); work_ms.append((time.perf_counter() - t_dec) * 1000)
                    success = bool((float(d.xpos[cube][2]) - z0) >= 0.08 and contacts_to_grid(m, d, oi) >= 1)
                    dst = args.pace_ms / 1000.0 - (time.perf_counter() - t_dec)
                    if dst > 0: time.sleep(dst)
                    period_ms.append((time.perf_counter() - t_dec) * 1000)
                    if success: break
                gain = (float(d.xpos[cube][2]) - z0) * 1000; con = contacts_to_grid(m, d, oi); xy = float(np.linalg.norm(np.array(d.xpos[cube][:2]) - goal_xy)) * 1000
                ep_wall = time.perf_counter() - ep_t0
                ok = bool(gain >= 50 and con >= 1)
                all_plan += plan_ms; all_sim += sim_ms; all_render += render_ms; all_work += work_ms; all_period += period_ms
                row = {'seed': seed, 'layout': lname, 'target': oi, 'success': ok, 'gain_mm': gain, 'xy_mm': xy, 'contacts': con, 'steps': len(seq), 'seq': seq,
                       'plan_ms': stats(plan_ms), 'sim_ms': stats(sim_ms), 'render_ms': stats(render_ms), 'work_ms': stats(work_ms), 'period_ms': stats(period_ms),
                       'overrun_work_over_pace': int(sum(x > args.pace_ms for x in work_ms)), 'overrun_period_over_pace': int(sum(x > args.pace_ms + 5.0 for x in period_ms)),
                       'episode_wall_s': ep_wall, 'frames': frame_count, 'fps_episode': frame_count / max(1e-9, ep_wall), 'changed_from_bc': int(sum(1 for x in info_rows if x['changed_from_bc']))}
                status = 'OK' if ok else 'FAIL'
                runs.append(row); print(f'  seed{seed} {lname} target{oi}: {status} gain={gain:.1f}mm steps={len(seq)} plan_mean={row["plan_ms"]["mean"]:.2f}ms work_mean={row["work_ms"]["mean"]:.2f}ms period_mean={row["period_ms"]["mean"]:.2f}ms render_mean={row["render_ms"]["mean"]:.2f}ms overrun_work={row["overrun_work_over_pace"]} fps={row["fps_episode"]:.1f}', flush=True)
            rows.extend(runs); print(f'seed{seed} layout {lname}: {sum(r["success"] for r in runs)}/{len(runs)}', flush=True)
            if cached_renderer is not None: cached_renderer.close()
        print(f'seed{seed} model load={load_ms:.0f}ms peak_cuda_tensor={(torch.cuda.max_memory_allocated()/1024**2 if device=="cuda" else None)}MB', flush=True)
    all_ok = sum(r['success'] for r in rows); all_n = len(rows); ep_wall = sum(r['episode_wall_s'] for r in rows)
    summary = {'successes': f'{all_ok}/{all_n}', 'plan_ms': stats(all_plan), 'work_ms': stats(all_work), 'period_ms': stats(all_period), 'render_ms': stats(all_render), 'sim_ms': stats(all_sim), 'episode_wall_s': stats([r['episode_wall_s'] for r in rows]), 'fps_episode': stats([r['fps_episode'] for r in rows]), 'overrun_work_total': int(sum(r['overrun_work_over_pace'] for r in rows)), 'overrun_period_total': int(sum(r['overrun_period_over_pace'] for r in rows))}
    # collect per-decision raw latency from rows via re-reading stats? store flattened arrays too
    payload = {'stage': 'M2.50', 'protocol': 'reports/M2_50_实时节拍基准报告.md', 'scope': 'end-to-end cadence benchmark of M2.49 top2 live controller: real MuJoCo 25-step decisions + studio 640x480 offscreen rendering + 50ms pacing; CUDA tensor memory; NOT full UI/Tk/IPC; no replay; hand-coded low-level executor', 'seeds': args.seeds, 'layouts': args.layouts, 'pace_ms': args.pace_ms, 'render': bool(args.render), 'width': args.width, 'height': args.height, 'successes': f'{all_ok}/{all_n}', 'summary': summary, 'wall_seconds_total': time.perf_counter() - t_all, 'per_episode': rows}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print('wrote', args.out, 'wall', round(payload['wall_seconds_total'], 1), 'success', payload['successes'], flush=True); return 0


if __name__ == '__main__': raise SystemExit(main())
