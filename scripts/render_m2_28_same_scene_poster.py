"""Offscreen 6-panel evidence: SAME table + SAME arm lifting each of six objects."""
from __future__ import annotations
import numpy as np, mujoco
from PIL import Image, ImageDraw
from mujoco.rendering.classic.renderer import Renderer
from experiments.m2_sim.grasp_baseline import PHASES, CAM_AZIMUTH, CAM_ELEVATION
from scripts.lift_six_same_scene import build_scene, set_home, lift_controls, contacts_to_obj
from experiments.m2_sim.train_m2_22_size_world import SPECS


def main() -> int:
    model, data, targets = build_scene(); tiles = []
    for i, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
        set_home(model, data); cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'obj_{i}'); z0 = float(data.xpos[cube][2]); cs = lift_controls(targets[i], half)
        for pname, steps in PHASES:
            data.ctrl[:] = cs[pname]
            for _ in range(steps): mujoco.mj_step(model, data)
        gain = float(data.xpos[cube][2]-z0)*1000; contacts = contacts_to_obj(model, data, i)
        r = Renderer(model, height=320, width=320); cam = mujoco.MjvCamera(); cam.lookat[:] = [.53, 0, .10]; cam.distance = 1.55; cam.azimuth = 145; cam.elevation = -25
        r.update_scene(data, camera=cam); img = Image.fromarray(r.render()); r.close(); tiles.append((img, i, name, half, gain, contacts)); print(f'{i} {name}: gain={gain:.1f}mm contacts={contacts}', flush=True)
    canvas = Image.new('RGB', (3*332, 2*360), (240,240,240)); dr = ImageDraw.Draw(canvas)
    for j, (img, i, name, half, gain, contacts) in enumerate(tiles):
        x=(j%3)*332; y=(j//3)*360; canvas.paste(img, (x+6,y+6)); dr.text((x+12,y+332), f'{i} {name}  size={half*100:.1f}cm  lift={gain:.0f}mm  contact={contacts}', fill=(0,0,0))
    canvas.save('reports/m2_28_same_scene_six_lifts_poster.png'); print('saved reports/m2_28_same_scene_six_lifts_poster.png'); return 0


if __name__ == '__main__': raise SystemExit(main())
