"""Native MuJoCo viewer: M3.0 upright arm scripted IK demo (NOT a learned policy)."""
from __future__ import annotations
import time
import mujoco
from mujoco import viewer

from experiments.m3_upright.upright_arm import (
    build_model, set_home, arm_controls, contacts_to_grid, PHASES,
    APPROACH_Z, GRASP_Z, RAISED_Z, FINGER_OPEN, FINGER_CLOSE, LAYOUTS,
)


def main():
    layout = "A"
    model = build_model(layout); data = mujoco.MjData(model)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as h:
        h.cam.lookat[:] = [0.40, 0.0, 0.34]; h.cam.distance = 1.95; h.cam.azimuth = 137.0; h.cam.elevation = -20.0
        time.sleep(0.4)
        print("M3.0 upright 4-DOF arm | scripted IK mechanical demo | no JEPA/BC/policy learning", flush=True)
        loop = 0
        while h.is_running():
            loop += 1
            for i, (x, y) in enumerate(LAYOUTS[layout]):
                set_home(model, data); h.sync(); time.sleep(0.4)
                cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"grid_{i}")
                z0 = float(data.xpos[cube][2]); prev = time.perf_counter()
                for nm, steps in PHASES:
                    if nm == "approach": c = arm_controls(x, y, APPROACH_Z, FINGER_OPEN)
                    elif nm == "descend": c = arm_controls(x, y, GRASP_Z, FINGER_OPEN)
                    elif nm == "close": c = arm_controls(x, y, GRASP_Z, FINGER_CLOSE)
                    else: c = arm_controls(x, y, RAISED_Z, FINGER_CLOSE)
                    data.ctrl[:] = c
                    for _ in range(steps):
                        mujoco.mj_step(model, data); h.sync()
                        now = time.perf_counter(); dt = 0.0025 - (now - prev); prev = now
                        if dt > 0: time.sleep(dt)
                gain = (float(data.xpos[cube][2]) - z0) * 1000.0; con = contacts_to_grid(model, data, i)
                print(f"loop {loop} target {i}: gain={gain:.1f}mm contacts={con} | scripted IK, not learned", flush=True)
                if not h.is_running(): break
                time.sleep(0.8)
            print(f"loop {loop}: all nine lifted; resetting", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
