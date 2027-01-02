"""Real native MuJoCo live viewer for the M2.49 top-2 multi-object JEPA planner.
Every decision is freshly planned from the current real 127-D state (no replay)."""
from __future__ import annotations
import argparse, time
import numpy as np, mujoco
from mujoco import viewer
from experiments.studio.jepa_multi_live import M249LiveController, MULTI_NAMES
from experiments.m2_sim.m2_41_layouts import LAYOUTS
from scripts.lift_nine_same_scene import build_scene, set_home, controls, contacts_to_grid


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument('--layout', default='E'); ap.add_argument('--model-seed', type=int, default=0); ap.add_argument('--targets', type=int, nargs='+', default=list(range(9))); args = ap.parse_args()
    model, data, targets = build_scene(f'M2.49 TOP2 JEPA live - layout {args.layout}', positions=LAYOUTS[args.layout])
    ctrl = M249LiveController(model_seed=args.model_seed, device='cuda' if __import__('torch').cuda.is_available() else 'cpu')
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as h:
        time.sleep(.4)
        try: h.cam.lookat[:] = [.60, 0, .08]; h.cam.distance = 1.60; h.cam.azimuth = 142; h.cam.elevation = -27
        except Exception: pass
        loop = 0
        while h.is_running():
            loop += 1
            for oi in args.targets:
                t = targets[oi]; cs = controls(t); set_home(model, data); h.sync(); time.sleep(.45); ctrl.set_target(t[:2], cs)
                cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'grid_{oi}'); z0 = float(data.xpos[cube][2]); seq = []; prev = time.perf_counter()
                for step in range(90):
                    s = np.concatenate([data.qpos, data.qvel]).astype(np.float32)
                    chosen, info = ctrl.choose_action(s); seq.append(chosen); data.ctrl[:] = cs[MULTI_NAMES[chosen]]
                    for _ in range(25):
                        mujoco.mj_step(model, data); h.sync(); now = time.perf_counter(); dt = .0025 - (now - prev); prev = now
                        if dt > 0: time.sleep(dt)
                    if step > 5 and (float(data.xpos[cube][2]) - z0) >= .08 and contacts_to_grid(model, data, oi) >= 1: break
                gain = (float(data.xpos[cube][2]) - z0) * 1000; con = contacts_to_grid(model, data, oi)
                print(f'loop{loop} layout{args.layout} target{oi}: gain={gain:.1f}mm contacts={con} steps={len(seq)} bc_choice={info["bc_choice"]} final={MULTI_NAMES[seq[-1]]} seq={seq}', flush=True); time.sleep(1.4)
            print(f'loop{loop}: all targets done; looping', flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
