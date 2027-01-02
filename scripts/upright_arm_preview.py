"""Render M3.0 upright-arm preview (home + scripted lift); NOT a learned policy."""
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw

from experiments.m3_upright.upright_arm import (
    build_model, set_home, arm_controls, PHASES, APPROACH_Z, GRASP_Z, RAISED_Z,
    FINGER_OPEN, FINGER_CLOSE, LAYOUTS,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def snap(renderer, model, data, path: Path, camera):
    renderer.update_scene(data, camera=camera)
    img = renderer.render()
    Image.fromarray(img).save(path)
    return Image.fromarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    ap.add_argument("--out-dir", type=Path, default=REPORTS)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(args.layout); data = mujoco.MjData(model)
    camera = mujoco.MjvCamera(); camera.lookat[:] = [0.40, 0.0, 0.34]; camera.distance = 1.95; camera.azimuth = 137.0; camera.elevation = -20.0
    renderer = mujoco.Renderer(model, 672, 896)
    # Home
    set_home(model, data); mujoco.mj_forward(model, data)
    home = snap(renderer, model, data, args.out_dir / "m3_0_upright_home.png", camera)
    # Scripted lift of target 0 (no learned policy; only mechanical validation)
    set_home(model, data); x, y = LAYOUTS[args.layout][0]
    for nm, steps in PHASES:
        if nm == "approach": c = arm_controls(x, y, APPROACH_Z, FINGER_OPEN)
        elif nm == "descend": c = arm_controls(x, y, GRASP_Z, FINGER_OPEN)
        elif nm == "close": c = arm_controls(x, y, GRASP_Z, FINGER_CLOSE)
        else: c = arm_controls(x, y, RAISED_Z, FINGER_CLOSE)
        data.ctrl[:] = c
        for _ in range(steps): mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    lift = snap(renderer, model, data, args.out_dir / "m3_0_upright_lift0.png", camera)
    renderer.close()
    # Combined preview with plain ASCII labels (avoid font issues)
    W, H = home.size
    out = Image.new("RGB", (W * 2, H + 44), (12, 18, 24)); d = ImageDraw.Draw(out)
    out.paste(home.convert("RGB"), (0, 44)); out.paste(lift.convert("RGB"), (W, 44))
    d.text((14, 14), "M3.0 simplified upright 4-DOF arm | HOME (scripted IK pose)", fill=(235, 240, 248))
    d.text((W + 14, 14), "SCRIPTED LIFT target0 | geometry sanity check, NOT a learned policy", fill=(235, 240, 248))
    out.save(args.out_dir / "m3_0_upright_preview.png")
    print("wrote", args.out_dir / "m3_0_upright_preview.png")


if __name__ == "__main__":
    main()
