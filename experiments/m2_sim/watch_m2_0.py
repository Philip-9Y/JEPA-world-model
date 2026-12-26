"""Watch the M2.0 scripted-IK reach in MuJoCo's official interactive viewer.

This is the desktop GUI variant of ``reach_baseline.py``: same model, same
seeded target, same controller and timestep. It starts from the home pose and
loops the 3-second simulated reach in slow motion so the motion is visible.
Close the viewer window (or Ctrl+C) to stop.

Run from the project root:
    .venv\\Scripts\\python.exe -m experiments.m2_sim.watch_m2_0 --seed 0 --speed 0.5
"""

from __future__ import annotations

import argparse
import math
import time

import mujoco
from mujoco import viewer

from .reach_baseline import (
    SIM_STEPS,
    TIMESTEP,
    Z_PLANE,
    build_xml,
    inverse_kinematics,
    target_for_seed,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch M2.0 planar-arm reach in the official MuJoCo viewer")
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--speed", type=float, default=0.5, help="wall speed; 0.5 = half speed; 1 = real time")
    parser.add_argument("--loops", type=int, default=0, help="0 = repeat until the window is closed")
    args = parser.parse_args()
    if not 0.05 <= args.speed <= 2.0:
        parser.error("--speed must be between 0.05 and 2.0")
    tx, ty = target_for_seed(args.seed)
    model = mujoco.MjModel.from_xml_string(build_xml(tx, ty))
    data = mujoco.MjData(model)
    q1, q2 = inverse_kinematics(tx, ty)
    loop = 0
    print(f"MuJoCo interactive viewer: seed={args.seed}, target=({tx:+.3f},{ty:+.3f})m, speed={args.speed}x, Ctrl+C or close window to stop", flush=True)
    with viewer.launch_passive(model, data) as handle:
        print("viewer window is open", flush=True)
        while handle.is_running():
            loop += 1
            # Same initial pose, target and control signal as the headless baseline.
            mujoco.mj_resetData(model, data)
            data.qpos[:] = [0.25, -0.9]
            data.ctrl[:] = [q1, q2]
            mujoco.mj_forward(model, data)
            wall_start = time.perf_counter()
            steps_done = 0
            while steps_done < SIM_STEPS and handle.is_running():
                mujoco.mj_step(model, data)
                steps_done += 1
                handle.sync()
                # Pace wall time to requested slow motion while physics stays fixed at dt=0.002.
                target_wall = steps_done * TIMESTEP / args.speed
                delay = target_wall - (time.perf_counter() - wall_start)
                if delay > 0:
                    time.sleep(min(delay, 0.05))
            # Brief pause on the reached pose so the viewer can inspect it.
            end_wall = time.perf_counter() + 1.2
            while handle.is_running() and time.perf_counter() < end_wall:
                handle.sync()
                time.sleep(0.02)
            print(f"loop {loop}: reached; final error={math.dist((data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'ee')][0], data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'ee')][1]), (tx, ty)):.2e} m", flush=True)
            if args.loops and loop >= args.loops:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
