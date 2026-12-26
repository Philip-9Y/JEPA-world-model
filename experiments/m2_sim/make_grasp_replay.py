"""Render actual M2.1 pick-and-lift frames to an animated GIF (seed0 by default)."""

from __future__ import annotations

import argparse

from .grasp_baseline import (
    CAM_AZIMUTH,
    CAM_DISTANCE,
    CAM_ELEVATION,
    CAM_LOOKAT,
    FINGER_CLOSE,
    FINGER_OPEN,
    LIFT_GRASP,
    LIFT_HIGH,
    LIFT_RAISED,
    PHASES,
    _finger_cube_contacts,
    _set_arm_pose,
    build_grasp_xml,
    REPORTS_DIR,
)
from .reach_baseline import IMAGE_H, IMAGE_W

import math
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def main() -> int:
    parser = argparse.ArgumentParser(description="Render M2.1 physical pick-and-lift frames to GIF")
    parser.add_argument("--seed", type=int, default=0, choices=tuple(range(10)))
    parser.add_argument("--every", type=int, default=75)
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()
    from mujoco.rendering.classic.renderer import Renderer

    xml, meta = build_grasp_xml(args.seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    q1, q2 = meta["ik_q_rad"]
    controls = {
        "approach": [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN],
        "descend": [q1, q2, LIFT_GRASP, FINGER_OPEN, FINGER_OPEN],
        "close": [q1, q2, LIFT_GRASP, FINGER_CLOSE, FINGER_CLOSE],
        "lift": [q1, q2, LIFT_RAISED, FINGER_CLOSE, FINGER_CLOSE],
        "hold": [q1, q2, LIFT_RAISED, FINGER_CLOSE, FINGER_CLOSE],
    }
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(model, data)
    initial_z = float(data.xpos[cube_id][2])
    total_steps = sum(steps for _, steps in PHASES)
    height = round(args.width * IMAGE_H / IMAGE_W)
    font_title = _font(18)
    font_small = _font(12)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = CAM_LOOKAT
    camera.distance = CAM_DISTANCE
    camera.azimuth = CAM_AZIMUTH
    camera.elevation = CAM_ELEVATION
    frames = []
    renderer = Renderer(model, height=IMAGE_H, width=IMAGE_W)
    steps_done = 0
    try:
        for phase, steps in PHASES:
            data.ctrl[:] = controls[phase]
            for i in range(steps):
                if steps_done % args.every == 0:
                    renderer.update_scene(data, camera=camera)
                    pixels = renderer.render()
                    image = Image.fromarray(pixels).convert("RGB").resize((args.width, height), Image.Resampling.LANCZOS)
                    draw = ImageDraw.Draw(image)
                    gain = float(data.xpos[cube_id][2]) - initial_z
                    phase_labels = {"approach": "接近", "descend": "下降", "close": "合爪", "lift": "抬起", "hold": "保持"}
                    draw.rounded_rectangle((8, 8, args.width - 8, 52), 8, fill=(5, 15, 27))
                    draw.text((16, 13), f"M2.1 seed {args.seed} · {phase_labels[phase]} · 脚本抓取", font=font_title, fill=(232, 246, 255))
                    draw.text((16, height - 21), f"step {steps_done}/{total_steps} · 物块抬高 {gain*100:+.2f}cm · 手指-物块接触 {_finger_cube_contacts(model, data)}", font=font_small, fill=(190, 215, 232))
                    frames.append(image)
                mujoco.mj_step(model, data)
                steps_done += 1
            if (steps_done - 1) % args.every != 0 and steps_done > 0:
                # Always include the end of every phase (useful for lift/hold).
                renderer.update_scene(data, camera=camera)
                image = Image.fromarray(renderer.render()).convert("RGB").resize((args.width, height), Image.Resampling.LANCZOS)
                draw = ImageDraw.Draw(image)
                gain = float(data.xpos[cube_id][2]) - initial_z
                draw.rounded_rectangle((8, 8, args.width - 8, 52), 8, fill=(5, 15, 27))
                draw.text((16, 13), f"M2.1 seed {args.seed} · {phase} · 脚本抓取", font=font_title, fill=(232, 246, 255))
                draw.text((16, height - 21), f"step {steps_done}/{total_steps} · 物块抬高 {gain*100:+.2f}cm · 手指-物块接触 {_finger_cube_contacts(model, data)}", font=font_small, fill=(190, 215, 232))
                frames.append(image)
    finally:
        renderer.close()
    # Final frame at settled hold.
    renderer = Renderer(model, height=IMAGE_H, width=IMAGE_W)
    try:
        renderer.update_scene(data, camera=camera)
        image = Image.fromarray(renderer.render()).convert("RGB").resize((args.width, height), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        gain = float(data.xpos[cube_id][2]) - initial_z
        draw.rounded_rectangle((8, 8, args.width - 8, 52), 8, fill=(5, 15, 27))
        draw.text((16, 13), f"M2.1 seed {args.seed} · 抓取成功：抬起 {gain*100:.1f}cm", font=font_title, fill=(190, 255, 232))
        draw.text((16, height - 21), f"step {steps_done}/{total_steps} · 手指-物块接触 {_finger_cube_contacts(model, data)} · 物块真实受物理引擎控制", font=font_small, fill=(190, 215, 232))
        frames.append(image)
    finally:
        renderer.close()
    out = REPORTS_DIR / f"m2_1_grasp_replay_seed{args.seed}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=85, loop=0, optimize=True, disposal=2)
    gain = float(data.xpos[cube_id][2]) - initial_z
    print(f"{out} | frames={len(frames)} | {args.width}x{height} | bytes={out.stat().st_size} | final_gain={gain*100:+.2f}cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
