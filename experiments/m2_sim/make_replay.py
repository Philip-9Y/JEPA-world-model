"""Render the actual MuJoCo simulation frames of M2.0 to looping GIF replays.

Unlike the single final-frame contact sheet, these GIFs show the real per-step
state evolving from the home pose to the target: every frame is an OpenGL
render of the physics state, not a hand-drawn animation.

Run from the project root:
    .venv\\Scripts\\python.exe -m experiments.m2_sim.make_replay --seeds 0 1 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .reach_baseline import (
    IMAGE_H,
    IMAGE_W,
    REPORTS_DIR,
    SIM_STEPS,
    SEEDS,
    TIMESTEP,
    build_xml,
    inverse_kinematics,
    target_for_seed,
)


def _font(size: int):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def make_gif(seed: int, out_path: Path, every: int = 50, width: int = 480) -> dict:
    from mujoco.rendering.classic.renderer import Renderer

    tx, ty = target_for_seed(seed)
    model = mujoco.MjModel.from_xml_string(build_xml(tx, ty))
    data = mujoco.MjData(model)
    q1, q2 = inverse_kinematics(tx, ty)
    data.qpos[:] = [0.25, -0.9]
    data.ctrl[:] = [q1, q2]
    mujoco.mj_forward(model, data)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
    height = round(width * IMAGE_H / IMAGE_W)
    font_title = _font(18)
    font_small = _font(12)
    frames = []
    renderer = Renderer(model, height=IMAGE_H, width=IMAGE_W)
    try:
        for step in range(SIM_STEPS + 1):
            if step % every == 0 or step == SIM_STEPS:
                renderer.update_scene(data, camera="top")
                pixels = renderer.render()
                image = Image.fromarray(pixels).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                draw = ImageDraw.Draw(image)
                ee = data.site_xpos[ee_id]
                err = float(np.linalg.norm(ee[:2] - np.array([tx, ty])))
                pct = round(100 * step / SIM_STEPS)
                draw.rounded_rectangle((8, 8, width - 8, 52), 8, fill=(5, 15, 27))
                draw.text((16, 13), f"seed {seed} · MuJoCo 仿真过程 · {pct}%", font=font_title, fill=(232, 246, 255))
                draw.text((16, height - 21), f"step {step}/{SIM_STEPS} · 物理时间 {step*TIMESTEP:.2f}s · 末端误差 {err*100:.2f}cm", font=font_small, fill=(190, 215, 232))
                if step == SIM_STEPS:
                    draw.rounded_rectangle((width - 98, 10, width - 15, 42), 8, fill=(12, 90, 80))
                    draw.text((width - 86, 14), "到达 ✓", font=font_title, fill=(190, 255, 232))
                frames.append(image)
            if step < SIM_STEPS:
                mujoco.mj_step(model, data)
    finally:
        renderer.close()
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=90,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return {"seed": seed, "frames": len(frames), "width": width, "height": height, "bytes": out_path.stat().st_size, "path": out_path.name}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render actual M2.0 MuJoCo frames into GIF replays")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=(0, 1, 2))
    parser.add_argument("--every", type=int, default=50)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    for seed in args.seeds:
        out = args.out_dir / f"m2_0_replay_seed{seed}.gif"
        row = make_gif(seed, out, every=args.every, width=args.width)
        print(f"{out} | frames={row['frames']} | {row['width']}x{row['height']} | bytes={row['bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
