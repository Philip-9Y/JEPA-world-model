"""M2.1: first scripted pick-and-lift baseline with a two-finger gripper.

Extends the M2.0 planar 2-link arm with:
  * a prismatic lift joint at the wrist,
  * a parallel two-finger gripper (two prismatic jaw joints, position servos),
  * a free-jointed 7cm cube on a table.

Controller: analytic IK to the seeded target + fixed phase schedule:
approach above cube -> descend -> close fingers -> lift -> hold.
There is NO learned model/planner here yet; this is the scripted reference
baseline for later M2.2/M2.3 world-model experiments.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from .reach_baseline import (
    IMAGE_H,
    IMAGE_W,
    L1,
    L2,
    REPORTS_DIR,
    ROOT,
    TIMESTEP,
    Z_PLANE,
    inverse_kinematics,
    target_for_seed,
)


TABLE_Z = 0.0
CUBE_HALF = 0.035
LIFT_HIGH = 0.10
LIFT_GRASP = 0.008
LIFT_RAISED = 0.125
FINGER_OPEN = 0.0
FINGER_CLOSE = 0.038
LIFT_SUCCESS_M = 0.05
SEEDS = tuple(range(10))
PHASES = (
    ("approach", 650),
    ("descend", 450),
    ("close", 350),
    ("lift", 550),
    ("hold", 250),
)

CAM_AZIMUTH = 132.0
CAM_ELEVATION = -24.0
CAM_DISTANCE = 1.75
CAM_LOOKAT = (0.34, 0.05, 0.115)


def build_grasp_xml(seed: int) -> tuple[str, dict]:
    tx, ty = target_for_seed(seed)
    q1, q2 = inverse_kinematics(tx, ty)
    yaw = q1 + q2
    quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    xml = f"""
<mujoco model="jepa_m2_1_grasp_seed{seed}">
  <compiler angle="radian"/>
  <option timestep="{TIMESTEP}" integrator="RK4" gravity="0 0 -9.81"/>
  <visual><global offwidth="{IMAGE_W}" offheight="{IMAGE_H}"/></visual>
  <worldbody>
    <light name="key_light" directional="true" pos="0.4 -0.4 1.4" dir="0.15 0.2 -1" diffuse="1.0 0.98 0.93"/>
    <light name="fill_light" directional="true" pos="0.2 0.8 1.0" dir="-0.3 -0.2 -1" diffuse="0.35 0.45 0.55"/>
    <geom name="table" type="plane" pos="0 0 {TABLE_Z}" size="1.4 1.1 0.02" rgba="0.065 0.105 0.15 1" friction="1.4 0.02 0.002" condim="4"/>
    <body name="cube" pos="{tx:.6f} {ty:.6f} {TABLE_Z + CUBE_HALF + 0.001:.6f}" quat="{quat[0]:.9f} 0 0 {quat[3]:.9f}">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" rgba="1.0 0.47 0.10 1" mass="0.06" friction="1.4 0.02 0.002" condim="4"/>
    </body>
    <body name="arm_base" pos="0 0 {Z_PLANE}">
      <geom name="base_geom" type="cylinder" size="0.07 0.055" rgba="0.32 0.42 0.55 1" contype="0" conaffinity="0" mass="0.2"/>
      <body name="link1" pos="0 0 0">
        <joint name="shoulder" type="hinge" axis="0 0 1" range="-3.05 3.05" armature="0.05" damping="0.2"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 {L1} 0 0" size="0.03" rgba="0.15 0.77 0.78 1" contype="0" conaffinity="0" mass="0.5"/>
        <body name="link2" pos="{L1} 0 0">
          <joint name="elbow" type="hinge" axis="0 0 1" range="-3.05 3.05" armature="0.05" damping="0.2"/>
          <geom name="link2_geom" type="capsule" fromto="0 0 0 {L2} 0 0" size="0.026" rgba="0.36 0.56 0.95 1" contype="0" conaffinity="0" mass="0.3"/>
          <body name="palm" pos="{L2} 0 0">
            <joint name="lift" type="slide" axis="0 0 1" range="-0.025 0.16" armature="0.05" damping="2.5"/>
            <geom name="palm_geom" type="box" pos="0 0 0.006" size="0.038 0.086 0.018" rgba="0.70 0.76 0.86 1" contype="0" conaffinity="0" mass="0.12"/>
            <body name="finger_left" pos="0 -0.07 -0.10">
              <joint name="finger_left_joint" type="slide" axis="0 1 0" range="0 0.046" armature="0.02" damping="0.8"/>
              <geom name="finger_left_geom" type="box" size="0.022 0.012 0.092" rgba="0.98 0.55 0.67 1" mass="0.025" friction="1.4 0.02 0.002" condim="4"/>
            </body>
            <body name="finger_right" pos="0 0.07 -0.10">
              <joint name="finger_right_joint" type="slide" axis="0 -1 0" range="0 0.046" armature="0.02" damping="0.8"/>
              <geom name="finger_right_geom" type="box" size="0.022 0.012 0.092" rgba="0.98 0.55 0.67 1" mass="0.025" friction="1.4 0.02 0.002" condim="4"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="shoulder_servo" joint="shoulder" kp="60" kv="6" forcerange="-18 18"/>
    <position name="elbow_servo" joint="elbow" kp="38" kv="4" forcerange="-12 12"/>
    <position name="lift_servo" joint="lift" kp="180" kv="18" forcerange="-35 35"/>
    <position name="finger_left_servo" joint="finger_left_joint" kp="100" kv="4" forcerange="-10 10"/>
    <position name="finger_right_servo" joint="finger_right_joint" kp="100" kv="4" forcerange="-10 10"/>
  </actuator>
</mujoco>
"""
    meta = {"seed": seed, "target_xy_m": [tx, ty], "ik_q_rad": [q1, q2], "yaw_rad": yaw}
    return xml, meta


def _set_arm_pose(model, data, q1: float, q2: float, lift: float, fingers: float) -> None:
    for name, value in (("shoulder", q1), ("elbow", q2), ("lift", lift), ("finger_left_joint", fingers), ("finger_right_joint", fingers)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = value


def _finger_cube_contacts(model, data) -> int:
    def geom_id(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    cube = geom_id("cube_geom")
    fingers = {geom_id("finger_left_geom"), geom_id("finger_right_geom")}
    count = 0
    for i in range(data.ncon):
        g1, g2 = int(data.contact[i].geom1), int(data.contact[i].geom2)
        if (g1 == cube and g2 in fingers) or (g2 == cube and g1 in fingers):
            count += 1
    return count


def run_grasp_seed(seed: int, verbose: bool = False) -> dict:
    xml, meta = build_grasp_xml(seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    q1, q2 = meta["ik_q_rad"]
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    # Home arm pose with gripper above the cube. Reset to this deterministic state.
    mujoco.mj_resetData(model, data)
    _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(model, data)
    cube_z_initial = float(data.xpos[cube_id][2])
    controls = {
        "approach": [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN],
        "descend": [q1, q2, LIFT_GRASP, FINGER_OPEN, FINGER_OPEN],
        "close": [q1, q2, LIFT_GRASP, FINGER_CLOSE, FINGER_CLOSE],
        "lift": [q1, q2, LIFT_RAISED, FINGER_CLOSE, FINGER_CLOSE],
        "hold": [q1, q2, LIFT_RAISED, FINGER_CLOSE, FINGER_CLOSE],
    }
    phase_rows = []
    step_count = 0
    started = time.perf_counter()
    for name, steps in PHASES:
        data.ctrl[:] = np.asarray(controls[name], dtype=np.float64)
        phase_gain = 0.0
        phase_contacts = 0
        for _ in range(steps):
            mujoco.mj_step(model, data)
            step_count += 1
            z = float(data.xpos[cube_id][2])
            phase_gain = max(phase_gain, z - cube_z_initial)
            if name in ("close", "lift", "hold"):
                phase_contacts = max(phase_contacts, _finger_cube_contacts(model, data))
        cube_xyz = [float(v) for v in data.xpos[cube_id]]
        phase_rows.append(
            {
                "phase": name,
                "sim_steps": step_count,
                "cube_xyz_m": cube_xyz,
                "cube_z_gain_m": cube_xyz[2] - cube_z_initial,
            }
        )
        if verbose:
            print(f"seed {seed} {name}: cube={np.round(cube_xyz, 4)} gain={cube_xyz[2]-cube_z_initial:+.4f} contacts={phase_contacts}")
    wall_s = time.perf_counter() - started
    final_xyz = [float(v) for v in data.xpos[cube_id]]
    final_gain = final_xyz[2] - cube_z_initial
    xy_error = math.hypot(final_xyz[0] - meta["target_xy_m"][0], final_xyz[1] - meta["target_xy_m"][1])
    contacts_final = _finger_cube_contacts(model, data)
    success = bool(final_gain >= LIFT_SUCCESS_M and xy_error <= 0.05 and contacts_final >= 1)
    return {
        **meta,
        "success": success,
        "cube_initial_z_m": cube_z_initial,
        "cube_final_xyz_m": final_xyz,
        "cube_lift_gain_m": final_gain,
        "cube_final_xy_error_m": xy_error,
        "finger_cube_contacts_final": contacts_final,
        "sim_steps": step_count,
        "sim_time_s": step_count * TIMESTEP,
        "wall_seconds": wall_s,
        "phase_steps": dict(PHASES),
        "final_phase": phase_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.1 scripted two-finger pick-and-lift baseline")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_1_results.json")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    rows = []
    scenes_dir = Path(__file__).resolve().parent / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    scene_paths = []
    for seed in args.seeds:
        xml, _ = build_grasp_xml(seed)
        scene_path = scenes_dir / f"m2_1_grasp_seed{seed}.xml"
        scene_path.write_text(xml, encoding="utf-8")
        scene_paths.append(str(scene_path.relative_to(ROOT)).replace("\\", "/"))
        row = run_grasp_seed(seed, verbose=args.verbose)
        rows.append(row)
        print(
            f"seed {seed:2d}: target=({row['target_xy_m'][0]:+.3f},{row['target_xy_m'][1]:+.3f}) "
            f"lift_gain={row['cube_lift_gain_m']*100:+.2f}cm xy_err={row['cube_final_xy_error_m']*100:.2f}cm "
            f"contacts={row['finger_cube_contacts_final']} success={row['success']} wall={row['wall_seconds']:.3f}s"
        )
    success_count = sum(bool(r["success"]) for r in rows)
    payload = {
        "stage": "M2.1",
        "scope": "scripted analytic-IK + two-finger pick-and-lift baseline only; no learned world model/planner, not full M2",
        "controller": "analytic 2R IK + fixed phase schedule; lift and jaw position servos",
        "task": {
            "object": "free-jointed 7cm cube, mass 0.06kg, friction 1.4",
            "target_generation": "same random.Random(seed) reach target as M2.0; cube yaw aligned to final arm yaw",
            "phases": dict(PHASES),
            "timestep_s": TIMESTEP,
            "lift_success_threshold_m": LIFT_SUCCESS_M,
            "lift_high_ctrl_m": LIFT_HIGH,
            "lift_grasp_ctrl_m": LIFT_GRASP,
            "lift_raised_ctrl_m": LIFT_RAISED,
            "finger_open_ctrl_m": FINGER_OPEN,
            "finger_close_ctrl_m": FINGER_CLOSE,
        },
        "seeds": args.seeds,
        "num_trials": len(rows),
        "success_count": success_count,
        "success_rate": success_count / len(rows) if rows else 0.0,
        "results": rows,
        "scene_xmls": scene_paths,
        "wall_seconds_total": time.perf_counter() - started,
        "note": "M2.1 is a scripted physical pick-and-lift test. It does not use M1.5 as a controller yet and is not evidence of general robotic grasping.",
    }
    args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"success {success_count}/{len(rows)} -> wrote {args.json}")
    return 0 if success_count == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
