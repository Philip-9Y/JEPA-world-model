"""Watch the M2.1 scripted pick-and-lift in the official MuJoCo desktop viewer."""

from __future__ import annotations

import argparse
import time

import mujoco
from mujoco import viewer

from .grasp_baseline import (
    FINGER_CLOSE,
    FINGER_OPEN,
    LIFT_GRASP,
    LIFT_HIGH,
    LIFT_RAISED,
    PHASES,
    _set_arm_pose,
    build_grasp_xml,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch M2.1 pick-and-lift in the official MuJoCo viewer")
    parser.add_argument("--seed", type=int, default=0, choices=tuple(range(10)))
    parser.add_argument("--speed", type=float, default=0.75, help="0.75 = slower than real time; 1 = real time")
    parser.add_argument("--loops", type=int, default=0, help="0 = repeat until window closed")
    args = parser.parse_args()
    xml, meta = build_grasp_xml(args.seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    q1, q2 = meta["ik_q_rad"]
    controls = {
        "approach": [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN],
        "descend": [q1, q2, LIFT_GRASP, FINGER_OPEN, FINGER_OPEN],
        "close": [q1, q2, LIFT_GRASP, FINGER_CLOSE, FINGER_CLOSE],
        "lift": [q1, q2, LIFT_RAISED, FINGER_CLOSE, FINGER_CLOSE],
        "hold": [q1, q2, LIFT_RAISED, FINGER_CLOSE, FINGER_CLOSE],
    }
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    loop = 0
    print(f"M2.1 MuJoCo viewer: seed={args.seed}, target=({meta['target_xy_m'][0]:+.3f},{meta['target_xy_m'][1]:+.3f})m, speed={args.speed}x", flush=True)
    with viewer.launch_passive(model, data) as handle:
        print("viewer window is open; phases: approach -> descend -> close -> lift -> hold", flush=True)
        while handle.is_running():
            loop += 1
            mujoco.mj_resetData(model, data)
            _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
            mujoco.mj_forward(model, data)
            initial_z = float(data.xpos[cube_id][2])
            wall_start = time.perf_counter()
            steps_done = 0
            for phase, steps in PHASES:
                data.ctrl[:] = controls[phase]
                for _ in range(steps):
                    if not handle.is_running():
                        break
                    mujoco.mj_step(model, data)
                    steps_done += 1
                    handle.sync()
                    target_wall = steps_done * 0.002 / args.speed
                    delay = target_wall - (time.perf_counter() - wall_start)
                    if delay > 0:
                        time.sleep(min(delay, 0.05))
            final_gain = float(data.xpos[cube_id][2]) - initial_z
            print(f"loop {loop}: scripted sequence done; cube z gain={final_gain*100:+.2f}cm", flush=True)
            end_wall = time.perf_counter() + 1.2
            while handle.is_running() and time.perf_counter() < end_wall:
                handle.sync()
                time.sleep(0.02)
            if args.loops and loop >= args.loops:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
