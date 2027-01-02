"""Real MuJoCo scene: original planar arm + all six M2.22 randomized box objects."""
from __future__ import annotations
import re, time
import mujoco
from mujoco import viewer
from experiments.m2_sim.grasp_baseline import build_grasp_xml, LIFT_HIGH, FINGER_OPEN
from experiments.m2_sim.train_m2_22_size_world import SPECS


def main() -> int:
    xml, meta = build_grasp_xml(0)
    tx, ty = meta['target_xy_m']; dxs = [-.13, 0.0, .13]; dys = [-.11, .11]
    blocks = []
    for i, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
        x = tx + dxs[i % 3]; y = ty + dys[i // 3]
        blocks.append(f'''<body name="obj_{i}" pos="{x:.5f} {y:.5f} {half + .001:.6f}">
<freejoint/><geom name="obj_{i}_geom" type="box" size="{half} {half} {half}" rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/>
</body>''')
    m = re.search(r'<body name="cube".*?</body>', xml, re.S)
    if not m: raise RuntimeError('cube body not found')
    xml2 = xml[:m.start()] + '\n'.join(blocks) + xml[m.end():]
    xml2 = xml2.replace('<mujoco model="jepa_m2_1_grasp_seed0">', '<mujoco model="M2.24 arm + six objects">', 1)
    model = mujoco.MjModel.from_xml_string(xml2); data = mujoco.MjData(model)
    # hold original arm at home so the mechanical arm is visibly part of six-object scene
    for _ in range(300):
        data.ctrl[:] = [.25, -.9, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN]; mujoco.mj_step(model, data)
    print('M2.24 ARM + 6 OBJECTS: original planar arm at home + six randomized boxes (size/color/mass/friction)', flush=True)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as h:
        time.sleep(.4)
        try:
            h.cam.lookat[:] = [tx, ty, .08]; h.cam.distance = 2.0; h.cam.azimuth = 140; h.cam.elevation = -22
        except Exception: pass
        while h.is_running():
            data.ctrl[:] = [.25, -.9, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN]
            mujoco.mj_step(model, data); h.sync(); time.sleep(.008)
    return 0


if __name__ == '__main__': raise SystemExit(main())
