"""ONE table, SIX boxes, ONE original arm; sequentially lift each object in the SAME scene.
After each lift the scene is reset (objects remain on the same table) and the arm goes to the next."""
from __future__ import annotations
import argparse, math, re, time
import numpy as np, mujoco
from experiments.m2_sim.grasp_baseline import (build_grasp_xml, inverse_kinematics, PHASES, TABLE_Z, LIFT_HIGH, LIFT_GRASP, LIFT_RAISED, FINGER_OPEN, _set_arm_pose, _finger_cube_contacts, CAM_AZIMUTH, CAM_DISTANCE, CAM_ELEVATION)
from experiments.m2_sim.train_m2_22_size_world import SPECS


def contacts_to_obj(model, data, i):
    """Contact count between target box i and the two fingers (names differ in multi-object scene)."""
    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'obj_{i}_geom')
    fingers = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'finger_left_geom'), mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'finger_right_geom')}
    n = 0
    for k in range(data.ncon):
        g1, g2 = int(data.contact[k].geom1), int(data.contact[k].geom2)
        if (g1 == cube and g2 in fingers) or (g2 == cube and g1 in fingers): n += 1
    return n


def build_scene():
    xml, meta = build_grasp_xml(0)
    radius = .68; angles = np.deg2rad([-38, -22.8, -7.6, 7.6, 22.8, 38])
    targets = []
    blocks = []
    for i, ((name, half, mass, fric, rgb, seen), ang) in enumerate(zip(SPECS, angles)):
        x = radius * math.cos(ang); y = radius * math.sin(ang); q1, q2 = inverse_kinematics(x, y); yaw = q1 + q2
        targets.append((x, y, q1, q2, half))
        blocks.append(f'''<body name="obj_{i}" pos="{x:.6f} {y:.6f} {TABLE_Z + half + .001:.6f}" quat="{math.cos(yaw/2):.9f} 0 0 {math.sin(yaw/2):.9f}">
<freejoint name="obj_{i}_free"/>
<geom name="obj_{i}_geom" type="box" size="{half} {half} {half}" rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/>
</body>''')
    m = re.search(r'<body name="cube".*?</body>', xml, re.S)
    if not m: raise RuntimeError('cube body not found')
    xml2 = xml[:m.start()] + '\n'.join(blocks) + xml[m.end():]
    xml2 = xml2.replace('jepa_m2_1_grasp_seed0', 'M2.28 SAME SCENE arm + six objects')
    model = mujoco.MjModel.from_xml_string(xml2); data = mujoco.MjData(model)
    return model, data, targets


def set_home(model, data):
    mujoco.mj_resetData(model, data); _set_arm_pose(model, data, .25, -.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(model, data)


def lift_controls(target, half):
    x, y, q1, q2, _ = target
    close = float(np.clip(half + .003, 0, .046))
    return {'approach': [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN], 'descend': [q1, q2, LIFT_GRASP, FINGER_OPEN, FINGER_OPEN], 'close': [q1, q2, LIFT_GRASP, close, close], 'lift': [q1, q2, LIFT_RAISED, close, close], 'hold': [q1, q2, LIFT_RAISED, close, close]}


def check() -> int:
    model, data, targets = build_scene(); allok = True
    for i, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
        set_home(model, data); cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'obj_{i}'); z0 = float(data.xpos[cube][2])
        cs = lift_controls(targets[i], half)
        for pname, steps in PHASES:
            data.ctrl[:] = cs[pname]
            for _ in range(steps): mujoco.mj_step(model, data)
        gain = float(data.xpos[cube][2] - z0) * 1000; contacts = contacts_to_obj(model, data, i); xyerr = math.hypot(data.xpos[cube][0]-targets[i][0], data.xpos[cube][1]-targets[i][1])*1000
        ok = gain >= 50 and contacts >= 1 and xyerr <= 50; allok &= ok
        print(f'{i} {name}: success={ok} gain={gain:.1f}mm xyerr={xyerr:.1f}mm contacts={contacts} pos={targets[i][:2]}', flush=True)
    print('ALL SIX IN SAME SCENE SUCCESS =', allok, flush=True); return 0 if allok else 1


def view():
    from mujoco import viewer
    model, data, targets = build_scene()
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as h:
        time.sleep(.5)
        try: h.cam.lookat[:] = [.52, 0, .10]; h.cam.distance = 1.5; h.cam.azimuth = 145; h.cam.elevation = -25
        except Exception: pass
        loop = 0
        while h.is_running():
            loop += 1
            for i, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
                set_home(model, data); h.sync(); time.sleep(.5)  # show all six on same table, arm home
                cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'obj_{i}'); z0 = float(data.xpos[cube][2]); cs = lift_controls(targets[i], half)
                prev = time.perf_counter()
                for pname, steps in PHASES:
                    data.ctrl[:] = cs[pname]
                    for _ in range(steps):
                        mujoco.mj_step(model, data); h.sync(); now = time.perf_counter(); dt = .0025 - (now - prev); prev = now
                        if dt > 0: time.sleep(dt)
                gain = float(data.xpos[cube][2] - z0) * 1000; contacts = contacts_to_obj(model, data, i)
                print(f'loop {loop} LIFT {i} {name}: gain={gain:.1f}mm contacts={contacts} (other five objects remain on same table)', flush=True)
                time.sleep(1.8)
            print(f'loop {loop}: all six lifted in the same scene; resetting and cycling', flush=True)
    return 0


if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--check',action='store_true'); ap.add_argument('--view',action='store_true'); a=ap.parse_args()
    raise SystemExit(check() if a.check else view())
