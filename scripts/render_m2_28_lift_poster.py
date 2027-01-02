"""Offscreen MuJoCo renders of all six scripted lifts; evidence poster (not live UI)."""
from __future__ import annotations
import numpy as np, mujoco
from PIL import Image, ImageDraw
from mujoco.rendering.classic.renderer import Renderer
from experiments.m2_sim.grasp_baseline import PHASES, LIFT_HIGH, LIFT_RAISED, FINGER_OPEN, _set_arm_pose, _finger_cube_contacts, CAM_AZIMUTH, CAM_DISTANCE, CAM_ELEVATION, CAM_LOOKAT
from experiments.m2_sim.train_m2_22_size_world import SPECS, object_xml


def main() -> int:
    tiles = []
    for i, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
        xml, meta = object_xml(half, mass, fric, rgb); model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
        q1, q2 = meta['ik_q_rad']; cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cube')
        mujoco.mj_resetData(model, data); _set_arm_pose(model, data, .25, -.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(model, data)
        z0 = float(data.xpos[cube][2]); close = float(np.clip(half + .003, 0, .046))
        cs = {'approach': [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN], 'descend': [q1, q2, .008, FINGER_OPEN, FINGER_OPEN], 'close': [q1, q2, .008, close, close], 'lift': [q1, q2, LIFT_RAISED, close, close], 'hold': [q1, q2, LIFT_RAISED, close, close]}
        for pname, steps in PHASES:
            data.ctrl[:] = cs[pname]
            for _ in range(steps): mujoco.mj_step(model, data)
        gain = float(data.xpos[cube][2] - z0) * 1000; contacts = _finger_cube_contacts(model, data)
        r = Renderer(model, height=320, width=320); cam = mujoco.MjvCamera(); cam.lookat[:] = CAM_LOOKAT; cam.distance = 1.25; cam.azimuth = CAM_AZIMUTH; cam.elevation = CAM_ELEVATION
        r.update_scene(data, camera=cam); img = Image.fromarray(r.render()); r.close(); tiles.append((img, i, name, half, gain, contacts)); print(f'{i} {name}: gain={gain:.1f}mm contacts={contacts}', flush=True)
    canvas = Image.new('RGB', (3*332, 2*360), (240,240,240)); dr = ImageDraw.Draw(canvas)
    for j, (img, i, name, half, gain, contacts) in enumerate(tiles):
        x=(j%3)*332; y=(j//3)*360; canvas.paste(img, (x+6,y+6)); dr.text((x+12,y+332), f'{i} {name}  size={half*100:.1f}cm  lift={gain:.0f}mm  contact={contacts}', fill=(0,0,0))
    canvas.save('reports/m2_28_six_lifts_poster.png'); print('saved reports/m2_28_six_lifts_poster.png')
    return 0


if __name__ == '__main__': raise SystemExit(main())
