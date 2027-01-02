"""M3.0: a self-contained simplified upright 4-DOF arm MJCF for MuJoCo.

Model (no real-product model needed):
  fixed pedestal -> base_yaw (z) -> shoulder pitch -> elbow pitch -> wrist pitch
  -> two sliding fingers (parallel jaw gripper)
The last three pitch joints use axis -y, so positive angle raises +x toward +z.
IK places the gripper origin (palm centre) at (x,y,z) with the tool (+x) pointing down;
the legacy parallel-jaw geometry is rotated into the wrist frame (fingers extend +x).

This is only a kinematic/mechanical template and scripted sanity check, NOT a learned
world model/policy. The first move is a new M3.0 environment; data and models are new.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
import numpy as np
import mujoco

from experiments.m2_sim.m2_41_layouts import LAYOUTS

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "reports"

TABLE_Z = 0.0
HALF = 0.035
Z_SHOULDER = 0.42
L1 = 0.48
L2 = 0.42
Z_SHOULDER = 0.42
HOME_R = 0.36
HOME_Z = 0.62
APPROACH_Z = 0.300
GRASP_Z = 0.208
RAISED_Z = 0.325
FINGER_OPEN = 0.0
FINGER_CLOSE = 0.038
PHASES = (("approach", 650), ("descend", 450), ("close", 350), ("lift", 550), ("hold", 200))

MASSES = [0.035, 0.06, 0.10]
FRICS = [0.6, 1.4, 2.0]
RGB = (1.0, 0.47, 0.10)

JOINT_NAMES = ["base_yaw", "shoulder", "elbow", "wrist", "finger_left_joint", "finger_right_joint"]


def _camera():
    return {"lookat": [0.38, 0.0, 0.34], "distance": 1.90, "azimuth": 138.0, "elevation": -20.0}


def build_xml(layout: str = "A") -> str:
    """Build one MJCF scene with nine same-size cubes and the upright arm."""
    if layout not in LAYOUTS:
        raise ValueError(layout)
    blocks = []
    for i, (x, y) in enumerate(LAYOUTS[layout]):
        mass, fric = MASSES[i // 3], FRICS[i % 3]
        yaw = math.atan2(y, x)
        blocks.append(
            f'''    <body name="grid_{i}" pos="{x:.6f} {y:.6f} {TABLE_Z + HALF + 0.001:.6f}" quat="{math.cos(yaw/2):.9f} 0 0 {math.sin(yaw/2):.9f}">
      <freejoint name="grid_{i}_free"/>
      <geom name="grid_{i}_geom" type="box" size="{HALF} {HALF} {HALF}" rgba="{RGB[0]} {RGB[1]} {RGB[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/>
    </body>'''
        )
    xml = f"""
<mujoco model="M3.0 simplified upright 4-DOF arm - layout {layout}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.0025" integrator="RK4" gravity="0 0 -9.81"/>
  <visual><global offwidth="896" offheight="672"/></visual>
  <worldbody>
    <light name="key_light" directional="true" pos="0.4 -0.4 1.4" dir="0.15 0.2 -1" diffuse="1.0 0.98 0.93"/>
    <light name="fill_light" directional="true" pos="0.2 0.8 1.0" dir="-0.3 -0.2 -1" diffuse="0.35 0.45 0.55"/>
    <geom name="table" type="plane" pos="0 0 {TABLE_Z}" size="1.4 1.1 0.02" rgba="0.065 0.105 0.15 1" friction="0.05 0.02 0.002" condim="4"/>
{chr(10).join(blocks)}
    <body name="arm_base" pos="0 0 0">
      <geom name="pedestal_geom" type="cylinder" pos="0 0 0.07" size="0.07 0.07" rgba="0.32 0.42 0.55 1" mass="0.4" contype="0" conaffinity="0"/>
      <body name="yaw_link" pos="0 0 0">
        <joint name="base_yaw" type="hinge" axis="0 0 1" range="-3.05 3.05" armature="0.08" damping="0.5"/>
        <geom name="column_geom" type="cylinder" pos="0 0 0.21" size="0.045 0.21" rgba="0.24 0.36 0.50 1" mass="0.5" contype="0" conaffinity="0"/>
        <geom name="shoulder_hub_geom" type="cylinder" quat="0.70710678 0.70710678 0 0" pos="0 0 0.42" size="0.060 0.075" rgba="0.70 0.76 0.86 1" mass="0.2" contype="0" conaffinity="0"/>
        <body name="shoulder_link" pos="0 0 0.42">
          <joint name="shoulder" type="hinge" axis="0 -1 0" range="-1.5 2.6" armature="0.05" damping="0.4"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0 0.48 0 0" size="0.028" rgba="0.15 0.77 0.78 1" mass="0.50" contype="0" conaffinity="0"/>
          <geom name="elbow_hub_geom" type="sphere" pos="0.48 0 0" size="0.045" rgba="0.70 0.76 0.86 1" mass="0.08" contype="0" conaffinity="0"/>
          <body name="forearm_link" pos="0.48 0 0">
            <joint name="elbow" type="hinge" axis="0 -1 0" range="-2.6 0.2" armature="0.05" damping="0.4"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0 0.42 0 0" size="0.024" rgba="0.36 0.56 0.95 1" mass="0.32" contype="0" conaffinity="0"/>
            <body name="gripper" pos="0.42 0 0">
              <joint name="wrist" type="hinge" axis="0 -1 0" range="-2.8 2.8" armature="0.03" damping="0.2"/>
              <geom name="palm_geom" type="box" pos="0.006 0 0" size="0.018 0.086 0.038" rgba="0.70 0.76 0.86 1" mass="0.12" contype="0" conaffinity="0"/>
              <body name="finger_left" pos="0.10 -0.07 0">
                <joint name="finger_left_joint" type="slide" axis="0 1 0" range="0 0.046" armature="0.02" damping="0.8"/>
                <geom name="finger_left_geom" type="box" size="0.092 0.012 0.022" rgba="0.98 0.55 0.67 1" mass="0.025" friction="1.4 0.02 0.002" condim="4"/>
              </body>
              <body name="finger_right" pos="0.10 0.07 0">
                <joint name="finger_right_joint" type="slide" axis="0 -1 0" range="0 0.046" armature="0.02" damping="0.8"/>
                <geom name="finger_right_geom" type="box" size="0.092 0.012 0.022" rgba="0.98 0.55 0.67 1" mass="0.025" friction="1.4 0.02 0.002" condim="4"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="base_yaw_servo" joint="base_yaw" kp="220" kv="24" forcerange="-70 70"/>
    <position name="shoulder_servo" joint="shoulder" kp="500" kv="40" forcerange="-100 100"/>
    <position name="elbow_servo" joint="elbow" kp="320" kv="26" forcerange="-70 70"/>
    <position name="wrist_servo" joint="wrist" kp="180" kv="14" forcerange="-45 45"/>
    <position name="finger_left_servo" joint="finger_left_joint" kp="100" kv="4" forcerange="-10 10"/>
    <position name="finger_right_servo" joint="finger_right_joint" kp="100" kv="4" forcerange="-10 10"/>
  </actuator>
</mujoco>
"""
    return xml


def build_model(layout: str = "A") -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_xml(layout))


def inverse_kinematics(x: float, y: float, palm_z: float):
    """Return (base_yaw, shoulder, elbow, wrist) for palm centre at (x,y,palm_z).

    Planar radial solution in the (r,z) plane, elbow bent downward; the wrist
    angle makes the local +x (tool/gripper) point straight down.
    """
    r = math.hypot(x, y)
    dz = palm_z - Z_SHOULDER
    c2 = (r * r + dz * dz - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    if abs(c2) > 1.0:
        return None
    q2 = -math.acos(max(-1.0, min(1.0, c2)))
    q1 = math.atan2(dz, r) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    q3 = -math.pi / 2.0 - q1 - q2
    yaw = math.atan2(y, x) if r > 1e-9 else 0.0
    return np.array([yaw, q1, q2, q3], dtype=np.float64)


def set_arm_pose(model, data, ctrl) -> None:
    ctrl = np.asarray(ctrl, dtype=np.float64)
    for name, value in zip(JOINT_NAMES, ctrl):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = value
    data.ctrl[:] = ctrl


def set_home(model, data) -> None:
    mujoco.mj_resetData(model, data)
    q = inverse_kinematics(HOME_R, 0.0, HOME_Z)
    if q is None:
        raise RuntimeError("home IK unreachable")
    set_arm_pose(model, data, [*q, FINGER_OPEN, FINGER_OPEN])
    mujoco.mj_forward(model, data)


def arm_controls(x: float, y: float, palm_z: float, fingers: float = FINGER_OPEN):
    q = inverse_kinematics(x, y, palm_z)
    if q is None:
        return None
    return np.array([*q, fingers, fingers], dtype=np.float64)


def contacts_to_grid(model, data, i: int) -> int:
    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"grid_{i}_geom")
    fingers = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "finger_left_geom"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "finger_right_geom"),
    }
    n = 0
    for k in range(data.ncon):
        g1, g2 = int(data.contact[k].geom1), int(data.contact[k].geom2)
        if (g1 == cube and g2 in fingers) or (g2 == cube and g1 in fingers):
            n += 1
    return n


def forward_check(layout: str = "A"):
    """Verify IK positions/orientation against MuJoCo forward kinematics."""
    model = build_model(layout)
    data = mujoco.MjData(model)
    records = []
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    for i, (x, y) in enumerate(LAYOUTS[layout]):
        for phase, z in (("approach", APPROACH_Z), ("grasp", GRASP_Z)):
            c = arm_controls(x, y, z)
            if c is None:
                records.append({"layout": layout, "target": i, "phase": phase, "reachable": False})
                continue
            set_home(model, data)
            set_arm_pose(model, data, c)
            mujoco.mj_forward(model, data)
            pos = data.xpos[gid].copy()
            xmat = data.xmat[gid].reshape(3, 3).copy()
            records.append({
                "layout": layout, "target": i, "phase": phase, "reachable": True,
                "ik_q": [float(v) for v in c[:4]],
                "gripper_xyz": [float(v) for v in pos],
                "position_error_mm": float(np.linalg.norm(pos - np.array([x, y, z])) * 1000.0),
                "tool_x_world": [float(v) for v in xmat[:, 0]],
            })
    return records


def scripted_pick_check(layout: str = "A", verbose: bool = True):
    """Scripted teacher sanity check ONLY: IK phase schedule, no learned model."""
    model = build_model(layout)
    data = mujoco.MjData(model)
    rows = []
    for i, (x, y) in enumerate(LAYOUTS[layout]):
        set_home(model, data)
        cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"grid_{i}")
        z0 = float(data.xpos[cube][2])
        cs = {
            "approach": arm_controls(x, y, APPROACH_Z, FINGER_OPEN),
            "descend": arm_controls(x, y, GRASP_Z, FINGER_OPEN),
            "close": arm_controls(x, y, GRASP_Z, FINGER_CLOSE),
            "lift": arm_controls(x, y, RAISED_Z, FINGER_CLOSE),
            "hold": arm_controls(x, y, RAISED_Z, FINGER_CLOSE),
        }
        if any(v is None for v in cs.values()):
            rows.append({"target": i, "success": False, "reason": "unreachable", "xy": [x, y]})
            continue
        for name, steps in PHASES:
            data.ctrl[:] = cs[name]
            for _ in range(steps):
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
        gain = (float(data.xpos[cube][2]) - z0) * 1000.0
        con = contacts_to_grid(model, data, i)
        xy = math.hypot(float(data.xpos[cube][0]) - x, float(data.xpos[cube][1]) - y) * 1000.0
        ok = bool(gain >= 50.0 and con >= 1)
        row = {"target": i, "xy": [x, y], "success": ok, "gain_mm": gain, "contacts": con, "xy_error_mm": xy, "steps": sum(s for _, s in PHASES)}
        rows.append(row)
        if verbose:
            print(f"layout{layout} target{i}: success={ok} gain={gain:.1f}mm contacts={con} xy={xy:.1f}mm", flush=True)
    return rows


def main() -> int:
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "m3_0_upright_arm_check.json")
    ap.add_argument("--xml-out", type=Path, default=None)
    args = ap.parse_args()
    model = build_model(args.layout); data = mujoco.MjData(model)
    fwd = forward_check(args.layout)
    maxerr = max((r.get("position_error_mm", 0.0) for r in fwd), default=0.0)
    print(f"M3.0 upright arm: nq={model.nq} nv={model.nv} nu={model.nu} joints={model.njnt} geoms={model.ngeom}", flush=True)
    print(f"IK/FK check: {sum(r['reachable'] for r in fwd)}/{len(fwd)} reachable; max gripper position error={maxerr:.4f}mm", flush=True)
    picks = scripted_pick_check(args.layout)
    payload = {
        "stage": "M3.0", "kind": "simplified upright 4-DOF arm + parallel jaw gripper",
        "layout": args.layout, "dof": 4, "gripper_slides": 2,
        "lengths_m": {"shoulder_height": Z_SHOULDER, "upper_arm": L1, "forearm": L2},
        "z_m": {"approach_palm": APPROACH_Z, "grasp_palm": GRASP_Z, "lift_palm": RAISED_Z},
        "finger_close_ctrl": FINGER_CLOSE, "phases": dict(PHASES),
        "note": "scripted IK sanity check only; no learned model/policy/world model; not real robot; no weight transfer",
        "model_counts": {"nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu), "njnt": int(model.njnt), "ngeom": int(model.ngeom)},
        "fk_ik_max_error_mm": maxerr, "forward": fwd, "scripted_picks": picks,
        "successes": sum(r.get("success", False) for r in picks), "num_runs": len(picks),
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.xml_out is not None:
        args.xml_out.parent.mkdir(parents=True, exist_ok=True)
        args.xml_out.write_text(build_xml(args.layout), encoding="utf-8", newline="\n")
        print("wrote xml", args.xml_out, flush=True)
    print("wrote", args.out, "scripted", payload["successes"], "/", payload["num_runs"], flush=True)
    return 0 if (payload["successes"] == len(picks) and maxerr < 0.5) else 1


if __name__ == "__main__":
    raise SystemExit(main())
