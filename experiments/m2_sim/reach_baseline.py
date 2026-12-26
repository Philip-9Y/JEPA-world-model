"""M2.0: first physical-simulation step with a tiny 2-link planar arm in MuJoCo.

Scope of this small step: prove that the chosen lightweight simulator runs on
this Windows/RTX4060 laptop, define a reproducible seeded reach task, and
implement a scripted analytic-IK servo baseline. Grasping/contact is NOT yet
implemented here; it is the next M2 sub-step.

Run from project root:
    .venv\\Scripts\\python.exe -m experiments.m2_sim.reach_baseline
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .paths import LOGS_DIR, REPORTS_DIR, ROOT


L1 = 0.6
L2 = 0.4
Z_PLANE = 0.2
THRESHOLD_M = 0.04
SIM_STEPS = 1500
TIMESTEP = 0.002
SEEDS = (0, 1, 2)
IMAGE_W, IMAGE_H = 640, 480


def target_for_seed(seed: int) -> tuple[float, float]:
    """Random-looking but deterministic reach target inside the 2-link workspace."""
    rng = random.Random(seed)
    radius = rng.uniform(0.48, 0.78)
    angle = rng.uniform(-0.65, 0.65)
    return radius * math.cos(angle), radius * math.sin(angle)


def inverse_kinematics(x: float, y: float) -> tuple[float, float]:
    """Analytic 2-link IK, elbow-up solution (radians)."""
    c2 = (x * x + y * y - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    c2 = max(-1.0, min(1.0, c2))
    q2 = math.acos(c2)
    q1 = math.atan2(y, x) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    return q1, q2


def forward_kinematics(q1: float, q2: float) -> tuple[float, float]:
    return (
        L1 * math.cos(q1) + L2 * math.cos(q1 + q2),
        L1 * math.sin(q1) + L2 * math.sin(q1 + q2),
    )


def build_xml(target_x: float, target_y: float) -> str:
    """Small deterministic MJCF scene; all links move in the horizontal XY plane."""
    xml = f"""
<mujoco model="jepa_m2_reach">
  <compiler angle="radian"/>
  <option timestep="{TIMESTEP}" integrator="RK4" gravity="0 0 -9.81"/>
  <visual><global offwidth="{IMAGE_W}" offheight="{IMAGE_H}"/></visual>
  <worldbody>
    <light name="top_light" directional="true" pos="0.3 0 1.5" dir="0 0 -1" diffuse="0.95 0.95 0.95"/>
    <geom name="table" type="plane" pos="0.3 0 -0.03" size="1.4 1.1 0.02" rgba="0.055 0.11 0.16 1" contype="0" conaffinity="0"/>
    <body name="target" pos="{target_x:.6f} {target_y:.6f} {Z_PLANE + 0.04:.6f}">
      <geom name="target_marker" type="sphere" size="0.042" rgba="0.95 0.24 0.3 1" contype="0" conaffinity="0" mass="0.01"/>
    </body>
    <body name="arm_base" pos="0 0 {Z_PLANE}">
      <geom name="base_geom" type="cylinder" size="0.07 0.055" rgba="0.32 0.42 0.55 1" contype="0" conaffinity="0" mass="0.2"/>
      <body name="link1" pos="0 0 0">
        <joint name="shoulder" type="hinge" axis="0 0 1" range="-3.05 3.05" armature="0.05" damping="0.2"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 {L1} 0 0" size="0.03" rgba="0.15 0.77 0.78 1" contype="0" conaffinity="0" mass="0.5"/>
        <body name="link2" pos="{L1} 0 0">
          <joint name="elbow" type="hinge" axis="0 0 1" range="-3.05 3.05" armature="0.05" damping="0.2"/>
          <geom name="link2_geom" type="capsule" fromto="0 0 0 {L2} 0 0" size="0.026" rgba="0.36 0.56 0.95 1" contype="0" conaffinity="0" mass="0.3"/>
          <body name="tip" pos="{L2} 0 0">
            <geom name="tip_geom" type="sphere" size="0.043" rgba="0.98 0.84 0.26 1" contype="0" conaffinity="0" mass="0.1"/>
            <site name="ee" pos="0 0 0" size="0.006" rgba="1 1 1 0"/>
          </body>
        </body>
      </body>
    </body>
    <camera name="top" pos="0.35 0.02 1.85" xyaxes="1 0 0 0 1 0" fovy="42"/>
  </worldbody>
  <actuator>
    <position name="shoulder_servo" joint="shoulder" kp="60" kv="6" forcerange="-18 18"/>
    <position name="elbow_servo" joint="elbow" kp="38" kv="4" forcerange="-12 12"/>
  </actuator>
</mujoco>
"""
    return xml


def render_state(model, data, path: Path, label: str) -> None:
    """Render one frame with MuJoCo's classic OpenGL renderer and add a caption."""
    from mujoco.rendering.classic.renderer import Renderer

    renderer = Renderer(model, height=IMAGE_H, width=IMAGE_W)
    try:
        renderer.update_scene(data, camera="top")
        pixels = renderer.render()
    finally:
        renderer.close()
    image = Image.fromarray(pixels).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
        small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    except OSError:
        font = ImageFont.load_default()
        small = font
    draw.rounded_rectangle((12, 12, IMAGE_W - 12, 66), 10, fill=(5, 15, 27))
    draw.text((24, 22), label, font=font, fill=(232, 246, 255))
    draw.text((24, IMAGE_H - 26), "MuJoCo · 2-link planar arm · scripted IK servo (M2.0 reach baseline)", font=small, fill=(180, 205, 222))
    image.save(path)


def run_seed(seed: int, image_path: Path | None = None) -> dict:
    target_x, target_y = target_for_seed(seed)
    model = mujoco.MjModel.from_xml_string(build_xml(target_x, target_y))
    data = mujoco.MjData(model)
    q1, q2 = inverse_kinematics(target_x, target_y)
    # Start from a consistent bent pose different from the IK solution.
    data.qpos[:] = np.array([0.25, -0.9], dtype=np.float64)
    data.ctrl[:] = np.array([q1, q2], dtype=np.float64)
    mujoco.mj_forward(model, data)
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
    trace = []
    started = time.perf_counter()
    for step in range(SIM_STEPS + 1):
        ee = data.site_xpos[ee_site_id].copy()
        err = float(np.linalg.norm(ee[:2] - np.array([target_x, target_y])))
        if step % 50 == 0:
            trace.append({"step": step, "t": round(step * TIMESTEP, 3), "ee_x": float(ee[0]), "ee_y": float(ee[1]), "error_m": err})
        if step < SIM_STEPS:
            mujoco.mj_step(model, data)
    wall_s = time.perf_counter() - started
    final_ee = data.site_xpos[ee_site_id].copy()
    final_error = float(np.linalg.norm(final_ee[:2] - np.array([target_x, target_y])))
    # Check the physical hinge angles settled close to the requested IK angles.
    qpos = [float(v) for v in data.qpos[:2]]
    if image_path is not None:
        label = f"seed {seed}: target ({target_x:+.2f}, {target_y:+.2f}) m | final error {final_error*100:.2f} cm"
        render_state(model, data, image_path, label)
    return {
        "seed": seed,
        "target_xy_m": [target_x, target_y],
        "ik_q_rad": [q1, q2],
        "start_q_rad": [0.25, -0.9],
        "final_q_rad": qpos,
        "final_ee_xy_m": [float(final_ee[0]), float(final_ee[1])],
        "final_error_m": final_error,
        "threshold_m": THRESHOLD_M,
        "success": bool(final_error <= THRESHOLD_M),
        "sim_steps": SIM_STEPS,
        "sim_time_s": SIM_STEPS * TIMESTEP,
        "wall_seconds": wall_s,
        "trajectory_every_50_steps": trace,
    }


def make_contact_sheet(image_paths: list[Path], target_path: Path) -> None:
    images = [Image.open(p).convert("RGB") for p in image_paths]
    gap = 10
    width = sum(im.width for im in images) + gap * (len(images) + 1)
    height = max(im.height for im in images) + gap * 2
    sheet = Image.new("RGB", (width, height), (5, 13, 24))
    x = gap
    for im in images:
        sheet.paste(im, (x, gap))
        x += im.width + gap
    sheet.save(target_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="M2.0 MuJoCo planar-arm scripted-IK reach baseline")
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "m2_0_results.json")
    parser.add_argument("--image", type=Path, default=REPORTS_DIR / "m2_0_reach_baseline.png")
    args = parser.parse_args()
    started = time.perf_counter()
    rows = []
    frames = []
    scenes_dir = Path(__file__).resolve().parent / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    written_scenes = []
    frame_dir = REPORTS_DIR / "_m2_0_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        frame = frame_dir / f"seed{seed}.png"
        target_x, target_y = target_for_seed(seed)
        scene_path = scenes_dir / f"m2_0_reach_seed{seed}.xml"
        scene_path.write_text(build_xml(target_x, target_y), encoding="utf-8")
        written_scenes.append(str(scene_path.relative_to(ROOT)).replace("\\", "/"))
        row = run_seed(seed, frame)
        frames.append(frame)
        rows.append(row)
        print(
            f"seed {seed}: target=({row['target_xy_m'][0]:+.4f},{row['target_xy_m'][1]:+.4f}) "
            f"IK=(q1={row['ik_q_rad'][0]:+.4f}, q2={row['ik_q_rad'][1]:+.4f}) "
            f"final_error={row['final_error_m']:.4f}m success={row['success']} wall={row['wall_seconds']:.3f}s"
        )
    make_contact_sheet(frames, args.image)
    for f in frames:
        try:
            f.unlink()
        except OSError:
            pass
    try:
        frame_dir.rmdir()
    except OSError:
        pass
    result = {
        "stage": "M2.0",
        "scope": "simulator smoke test + scripted analytic-IK reach baseline only; no grasping/contact/pick-and-place yet",
        "simulator": {
            "name": "MuJoCo",
            "version": mujoco.__version__,
            "install_note": "wheel installed offline after pip dependency resolution stalled; required Renderer deps glfw+PyOpenGL wheels installed directly",
            "rendering": "classical OpenGL Renderer, 640x480, camera top",
        },
        "task": {
            "robot": "custom 2-link planar arm (shoulder+elbow hinge z), analytic IK + position servo",
            "link_lengths_m": [L1, L2],
            "action_interface": "2 continuous joint-position targets (rad)",
            "target_generation": "random.Random(seed): radius U(0.48,0.78) m, angle U(-0.65,0.65) rad",
            "threshold_m": THRESHOLD_M,
            "sim_steps": SIM_STEPS,
            "timestep_s": TIMESTEP,
            "observation_for_future_model": "will be rendered 2D camera/proprioception; current M2.0 page only does scripted IK",
        },
        "seeds": list(SEEDS),
        "results": rows,
        "all_success": all(r["success"] for r in rows),
        "wall_seconds_total": time.perf_counter() - started,
        "render_png": str(args.image.relative_to(ROOT)),
        "scene_xmls": written_scenes,
        "note": "M2 only started: M2.0 is not the full M2 grasp MVP. Next sub-step must add object/gripper/contact, scripted grasp baseline, trials and success metrics.",
    }
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"all_success={result['all_success']} | wrote {args.json} and {args.image}")
    return 0 if result["all_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
