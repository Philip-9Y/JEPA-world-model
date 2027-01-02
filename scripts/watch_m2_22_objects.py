"""Open real MuJoCo viewer showing all six M2.22 randomized box objects together:
different sizes, colors, masses, friction (same box shape)."""
from __future__ import annotations
import time
import mujoco
from mujoco import viewer
from experiments.m2_sim.train_m2_22_size_world import SPECS


def main() -> int:
    parts = []
    xvals = [-.26, 0.0, .26]; yvals = [-.16, .16]
    for i, (name, half, mass, fric, rgb, seen) in enumerate(SPECS):
        x = xvals[i % 3]; y = yvals[i // 3]
        parts.append(f'''<body name="obj_{i}" pos="{x:.3f} {y:.3f} {half + .001:.4f}">
<freejoint/><geom name="obj_{i}_geom" type="box" size="{half} {half} {half}" rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/>
</body>''')
    xml = f'''<mujoco model="m2_22_six_objects"><compiler angle="radian"/><option timestep="0.002" integrator="RK4" gravity="0 0 -9.81"/>
<visual><global offwidth="1280" offheight="900"/></visual>
<worldbody><light directional="true" pos="0.4 -0.4 1.4" dir="0.15 0.2 -1" diffuse="1.0 0.98 0.93"/><light directional="true" pos="0.2 0.8 1.0" dir="-0.3 -0.2 -1" diffuse="0.35 0.45 0.55"/>
<geom name="table" type="plane" pos="0 0 0" size="1.0 0.8 0.02" rgba="0.06 0.11 0.16 1" friction="1.0 0.02 0.002"/>
{''.join(parts)}
</worldbody></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    print('M2.22 six objects viewer: ' + ' | '.join(f'{n}: half={h:.3f} mass={m} fric={f} color={c} { "seen" if s else "unseen" }' for n,h,m,f,c,s in SPECS), flush=True)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as h:
        time.sleep(0.4)
        try:
            h.cam.lookat[:] = [0, 0, .07]; h.cam.distance = 1.7; h.cam.azimuth = 132; h.cam.elevation = -22
        except Exception: pass
        while h.is_running():
            mujoco.mj_step(model, data); h.sync(); time.sleep(0.008)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
