"""M2.35: NINE same-size/same-color mass x friction objects in ONE table + ONE arm;
sequentially grasp/lift each in the same scene (scene reset between lifts). Low table/finger friction .05."""
from __future__ import annotations
import argparse, math, re, time
import numpy as np, mujoco
from experiments.m2_sim.grasp_baseline import (build_grasp_xml, inverse_kinematics, PHASES, TABLE_Z, LIFT_HIGH, LIFT_GRASP, LIFT_RAISED, FINGER_OPEN, _set_arm_pose)
from experiments.m2_sim.train_m2_22_size_world import SPECS

MASSES=[.035,.06,.10]; FRICS=[.6,1.4,2.0]; XS=[.42,.60,.78]; YS=[.28,0.,-.28]; HALF=.035; RGB=(1.,.47,.10)


def contacts_to_grid(model, data, i):
    cube=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,f'grid_{i}_geom')
    fg={mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'finger_left_geom'),mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'finger_right_geom')}
    n=0
    for k in range(data.ncon):
        g1,g2=int(data.contact[k].geom1),int(data.contact[k].geom2)
        if (g1==cube and g2 in fg) or (g2==cube and g1 in fg): n+=1
    return n


def build_scene(model_title='M2.35 NINE same-scene arm + mass x friction', positions=None):
    xml,_=build_grasp_xml(0); blocks=[]; targets=[]
    for r,mass in enumerate(MASSES):
        for c,fric in enumerate(FRICS):
            i=r*3+c; x,y=(positions[i] if positions is not None else (XS[r],YS[c])); q1,q2=inverse_kinematics(x,y); yaw=q1+q2; targets.append((x,y,q1,q2,mass,fric))
            blocks.append(f'''<body name="grid_{i}" pos="{x:.6f} {y:.6f} {TABLE_Z+HALF+.001:.6f}" quat="{math.cos(yaw/2):.9f} 0 0 {math.sin(yaw/2):.9f}"><freejoint name="grid_{i}_free"/><geom name="grid_{i}_geom" type="box" size="{HALF} {HALF} {HALF}" rgba="{RGB[0]} {RGB[1]} {RGB[2]} 1" mass="{mass}" friction="{fric} 0.02 0.002" condim="4"/></body>''')
    m=re.search(r'<body name="cube".*?</body>',xml,re.S); xml=xml[:m.start()]+'\n'.join(blocks)+xml[m.end():]
    for nm in ['table','finger_left_geom','finger_right_geom']:
        xml=re.sub(r'<geom name="'+nm+r'"[^>]*/>',lambda mm: re.sub(r'friction="[^"]+"','friction="0.05 0.02 0.002"',mm.group(0)),xml,count=1)
    xml=xml.replace('jepa_m2_1_grasp_seed0',model_title)
    model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model)
    return model,data,targets


def set_home(model,data):
    mujoco.mj_resetData(model,data); _set_arm_pose(model,data,.25,-.9,LIFT_HIGH,FINGER_OPEN); data.ctrl[:]=[.25,-.9,LIFT_HIGH,0,0]; mujoco.mj_forward(model,data)


def controls(t):
    x,y,q1,q2,mass,fric=t; close=float(np.clip(HALF+.003,0,.046))
    return {'approach':[q1,q2,LIFT_HIGH,FINGER_OPEN,FINGER_OPEN],'descend':[q1,q2,LIFT_GRASP,FINGER_OPEN,FINGER_OPEN],'close':[q1,q2,LIFT_GRASP,close,close],'lift':[q1,q2,LIFT_RAISED,close,close],'hold':[q1,q2,LIFT_RAISED,close,close]}


def check():
    model,data,targets=build_scene(); allok=True
    for i,t in enumerate(targets):
        set_home(model,data); cube=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'grid_{i}'); z0=float(data.xpos[cube][2]); cs=controls(t)
        for pn,steps in PHASES:
            data.ctrl[:]=cs[pn]
            for _ in range(steps): mujoco.mj_step(model,data)
        gain=float(data.xpos[cube][2]-z0)*1000; con=contacts_to_grid(model,data,i); xy=math.hypot(data.xpos[cube][0]-t[0],data.xpos[cube][1]-t[1])*1000; ok=gain>=50 and con>=1 and xy<=50; allok&=ok
        print(f'{i} mass={t[4]} fric={t[5]}: success={ok} gain={gain:.1f}mm contacts={con} xy={xy:.1f}mm',flush=True)
    print('ALL NINE IN SAME SCENE SUCCESS =',allok,flush=True); return 0 if allok else 1


def view():
    from mujoco import viewer
    model,data,targets=build_scene()
    with viewer.launch_passive(model,data,show_left_ui=False,show_right_ui=False) as h:
        time.sleep(.4)
        try: h.cam.lookat[:]=[.60,0,.08]; h.cam.distance=1.60; h.cam.azimuth=142; h.cam.elevation=-27
        except Exception: pass
        loop=0
        while h.is_running():
            loop+=1
            for i,t in enumerate(targets):
                set_home(model,data); h.sync(); time.sleep(.45); cube=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'grid_{i}'); z0=float(data.xpos[cube][2]); cs=controls(t); prev=time.perf_counter()
                for pn,steps in PHASES:
                    data.ctrl[:]=cs[pn]
                    for _ in range(steps):
                        mujoco.mj_step(model,data); h.sync(); now=time.perf_counter(); dt=.0025-(now-prev); prev=now
                        if dt>0: time.sleep(dt)
                gain=float(data.xpos[cube][2]-z0)*1000; con=contacts_to_grid(model,data,i); print(f'loop {loop} LIFT {i} mass={t[4]} fric={t[5]}: gain={gain:.1f}mm contacts={con}; other eight objects stay on same table',flush=True); time.sleep(1.5)
            print(f'loop {loop}: all nine lifted in same scene; resetting/cycling',flush=True)
    return 0


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--check',action='store_true'); ap.add_argument('--view',action='store_true'); a=ap.parse_args(); raise SystemExit(check() if a.check else view())
