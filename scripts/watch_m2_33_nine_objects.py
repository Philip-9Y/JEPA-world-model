"""M2.33 9-object mass x friction grid in one real MuJoCo scene (all 7cm orange).
Rows: mass .035/.06/.10 kg; columns: friction .6/1.4/2.0.
Visual appearance is intentionally identical; only physics differs."""
from __future__ import annotations
import argparse, re, time
from pathlib import Path
import numpy as np, mujoco
from experiments.m2_sim.grasp_baseline import build_grasp_xml, LIFT_HIGH, FINGER_OPEN, _set_arm_pose, CAM_AZIMUTH, CAM_DISTANCE, CAM_ELEVATION
from experiments.m2_sim.reach_baseline import ROOT

MASSES=[.035,.06,.10]; FRICS=[.6,1.4,2.0]; HALF=.035; RGB=(1.,.47,.10); XS=[.46,.58,.70]; YS=[.24,0.,-.24]


def scene():
    xml,meta=build_grasp_xml(0); blocks=[]
    for r,mass in enumerate(MASSES):
        for c,fric in enumerate(FRICS):
            i=r*3+c; x=XS[r]; y=YS[c]
            blocks.append(f'''<body name="grid_{i}" pos="{x} {y} {HALF+.001}" quat="1 0 0 0"><freejoint name="grid_{i}_free"/><geom name="grid_{i}_geom" type="box" size="{HALF} {HALF} {HALF}" rgba="{RGB[0]} {RGB[1]} {RGB[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/></body>''')
    m=re.search(r'<body name="cube".*?</body>',xml,re.S); xml=xml[:m.start()]+'\n'.join(blocks)+xml[m.end():]
    xml=xml.replace('jepa_m2_1_grasp_seed0','M2.33 nine mass x friction objects')
    model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model); mujoco.mj_resetData(model,data); _set_arm_pose(model,data,.25,-.9,LIFT_HIGH,0.0); data.ctrl[:]=[.25,-.9,LIFT_HIGH,0,0]; mujoco.mj_forward(model,data)
    return model,data


def main()->int:
    ap=argparse.ArgumentParser(); ap.add_argument('--snapshot',action='store_true'); args=ap.parse_args(); model,data=scene()
    if args.snapshot:
        from mujoco.rendering.classic.renderer import Renderer
        from PIL import Image,ImageDraw
        for _ in range(100): mujoco.mj_step(model,data)
        r=Renderer(model,height=420,width=640); cam=mujoco.MjvCamera(); cam.lookat[:]=[.58,0,.06]; cam.distance=1.5; cam.azimuth=142; cam.elevation=-30; r.update_scene(data,camera=cam); img=Image.fromarray(r.render()); r.close()
        canvas=Image.new('RGB',(640,535),(245,245,245)); canvas.paste(img,(0,0)); dr=ImageDraw.Draw(canvas)
        dr.text((10,430),'Rows = mass (kg): .035 / .06 / .10     Columns = friction: .6 / 1.4 / 2.0',fill=(0,0,0))
        dr.text((10,455),'All 9 are IDENTICAL 7cm orange boxes. Only mass/friction differ (invisible to camera).',fill=(0,0,0))
        dr.text((10,480),'Training/test grid: 9 objects, same half=.035m, same RGB=(1,.47,.10);',fill=(0,0,0))
        dr.text((10,505),'desktop/finger friction lowered to .05 so object friction actually matters.',fill=(0,0,0))
        out=ROOT/'reports/m2_33_nine_objects_grid.png'; canvas.save(out); print('saved',out); return 0
    from mujoco import viewer
    with viewer.launch_passive(model,data,show_left_ui=False,show_right_ui=False) as h:
        time.sleep(.4)
        try: h.cam.lookat[:]=[.58,0,.06]; h.cam.distance=1.5; h.cam.azimuth=142; h.cam.elevation=-30
        except Exception: pass
        while h.is_running():
            data.ctrl[:]=[.25,-.9,LIFT_HIGH,0,0]; mujoco.mj_step(model,data); h.sync(); time.sleep(.008)
    return 0


if __name__=='__main__': raise SystemExit(main())
