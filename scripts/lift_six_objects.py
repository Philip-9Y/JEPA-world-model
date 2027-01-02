"""Scripted grasp/lift check + optional real viewer for the six M2.22 objects.
Adapts finger closing target to cube size; uses original planar arm and M2.1 phases."""
from __future__ import annotations
import argparse, time
import numpy as np, mujoco
from experiments.m2_sim.grasp_baseline import (PHASES, LIFT_HIGH, LIFT_GRASP, LIFT_RAISED, FINGER_OPEN, _set_arm_pose, _finger_cube_contacts)
from experiments.m2_sim.train_m2_22_size_world import SPECS, object_xml


def run_one(half, mass, fric, rgb, close_offset=.003, grasp=.008):
    xml, meta = object_xml(half, mass, fric, rgb); model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
    q1, q2 = meta['ik_q_rad']; cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cube')
    mujoco.mj_resetData(model, data); _set_arm_pose(model, data, .25, -.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(model, data)
    z0 = float(data.xpos[cube_id][2]); close = float(np.clip(half + close_offset, 0, .046))
    controls = {'approach': [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN], 'descend': [q1, q2, grasp, FINGER_OPEN, FINGER_OPEN], 'close': [q1, q2, grasp, close, close], 'lift': [q1, q2, LIFT_RAISED, close, close], 'hold': [q1, q2, LIFT_RAISED, close, close]}
    phases = {}
    for name, steps in PHASES:
        data.ctrl[:] = controls[name]; maxgain = 0.; maxcontacts = 0
        for _ in range(steps):
            mujoco.mj_step(model, data); maxgain = max(maxgain, float(data.xpos[cube_id][2]) - z0)
            if name in ('close', 'lift', 'hold'): maxcontacts = max(maxcontacts, _finger_cube_contacts(model, data))
        phases[name] = {'gain_mm': maxgain*1000, 'contacts': maxcontacts}
    gain = float(data.xpos[cube_id][2] - z0)
    contacts = _finger_cube_contacts(model, data); xyerr = float(np.hypot(data.xpos[cube_id][0]-meta['target_xy_m'][0], data.xpos[cube_id][1]-meta['target_xy_m'][1]))
    return {'success': bool(gain >= .05 and xyerr <= .05 and contacts >= 1), 'gain_mm': gain*1000, 'xyerr_mm': xyerr*1000, 'contacts': contacts, 'close': close, **phases}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); ap.add_argument('--view', action='store_true'); ap.add_argument('--close-offset', type=float, default=.003); ap.add_argument('--grasp', type=float, default=.008)
    args = ap.parse_args()
    if args.view:
        from mujoco import viewer
        loop = 0
        while True:
            loop += 1
            for i, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
                xml, meta = object_xml(half, mass, fric, rgb)
                xml = xml.replace('jepa_m2_1_grasp_seed0', f'M2.28 lift {i} {name}')
                model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
                q1, q2 = meta['ik_q_rad']; cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cube')
                mujoco.mj_resetData(model, data); _set_arm_pose(model, data, .25, -.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(model, data)
                z0 = float(data.xpos[cube_id][2]); close = float(np.clip(half + args.close_offset, 0, .046))
                controls = {'approach': [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN], 'descend': [q1, q2, args.grasp, FINGER_OPEN, FINGER_OPEN], 'close': [q1, q2, args.grasp, close, close], 'lift': [q1, q2, LIFT_RAISED, close, close], 'hold': [q1, q2, LIFT_RAISED, close, close]}
                with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as h:
                    time.sleep(.35); prev = time.perf_counter()
                    for pname, steps in PHASES:
                        data.ctrl[:] = controls[pname]
                        for _ in range(steps):
                            mujoco.mj_step(model, data); h.sync()
                            now = time.perf_counter(); dt = .0025 - (now - prev); prev = now
                            if dt > 0: time.sleep(dt)
                    gain = float(data.xpos[cube_id][2] - z0); contacts = _finger_cube_contacts(model, data); xyerr = float(np.hypot(data.xpos[cube_id][0]-meta['target_xy_m'][0], data.xpos[cube_id][1]-meta['target_xy_m'][1]))
                    print(f'LIFT {i} {name}: gain={gain*1000:.1f}mm xyerr={xyerr*1000:.1f}mm contacts={contacts} close={close:.3f}', flush=True)
                    time.sleep(1.6)
            print(f'loop {loop} finished all six lifts; cycling again', flush=True)
        return 0
    for i, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
        r = run_one(half, mass, fric, rgb, args.close_offset, args.grasp)
        print(f"{i} {name} half={half} mass={mass} fric={fric} -> success={r['success']} gain={r['gain_mm']:.1f}mm xyerr={r['xyerr_mm']:.1f}mm contacts={r['contacts']} close={r['close']} | " + ' '.join(f"{k}:{v['gain_mm']:.0f}mm" for k,v in r.items() if isinstance(v,dict)), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
