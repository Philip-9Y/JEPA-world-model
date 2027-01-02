"""Real native MuJoCo live viewer for the M2.53 DAgger BC-free nine-object JEPA planner.

Every decision is freshly planned from the current 127-D real state. The planner
loads NO M2.41 BC: first-step top-2 candidates/prior come from the DAgger-trained
GoalLatentGRU (hidden carried across decisions); future prior=M2.47 latent prior;
dynamics=M2.46 predictor; value=M2.47 readiness. No trace replay.
"""
from __future__ import annotations
import argparse, time
import numpy as np, mujoco
from mujoco import viewer
from experiments.studio.m253_live import M253LiveController, NAMES
from experiments.m2_sim.m2_41_layouts import LAYOUTS
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument('--layout', default='E'); ap.add_argument('--model-seed', type=int, default=0)
    ap.add_argument('--targets', type=int, nargs='+', default=list(range(9))); ap.add_argument('--round', type=int, default=1)
    args = ap.parse_args()
    model, data, targets = build_scene(f'M2.53 DAgger BC-free live - layout {args.layout}', positions=LAYOUTS[args.layout])
    ctrl = M253LiveController(model_seed=args.model_seed, round_no=args.round,
                              device='cuda' if __import__('torch').cuda.is_available() else 'cpu')
    meta = {'targets': targets}
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as h:
        time.sleep(.4)
        try: h.cam.lookat[:] = [.60, 0, .08]; h.cam.distance = 1.60; h.cam.azimuth = 142; h.cam.elevation = -27
        except Exception: pass
        loop = 0
        while h.is_running():
            loop += 1
            for oi in args.targets:
                set_home(model, data); h.sync(); time.sleep(.45); ctrl.set_target(meta, oi)
                cs = controls(targets[oi]); cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'grid_{oi}'); z0 = float(data.xpos[cube][2])
                seq = []; prev = time.perf_counter(); info = {}
                for step in range(90):
                    s = np.concatenate([data.qpos, data.qvel]).astype(np.float32)
                    chosen, info = ctrl.choose_action(s); seq.append(chosen); data.ctrl[:] = cs[NAMES[chosen]]
                    for _ in range(25):
                        mujoco.mj_step(model, data); h.sync(); now = time.perf_counter(); dt = .0025 - (now - prev); prev = now
                        if dt > 0: time.sleep(dt)
                    if step > 5 and (float(data.xpos[cube][2]) - z0) >= .08 and contacts_to_grid(model, data, oi) >= 1: break
                gain = (float(data.xpos[cube][2]) - z0) * 1000; con = contacts_to_grid(model, data, oi)
                print(f'loop{loop} M2.53 layout{args.layout} target{oi}: gain={gain:.1f}mm contacts={con} steps={len(seq)} '
                      f'GRU_prior={info.get("prior_choice")} chosen={info.get("chosen")} BC_loaded={info.get("bc_loaded_at_planning")} seq={seq}', flush=True)
                time.sleep(1.4)
            print(f'loop{loop}: all targets done; looping', flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
