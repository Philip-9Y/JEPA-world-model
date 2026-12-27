"""Render the M2.4 clocked skill policy running from the home pose in MuJoCo (no warm-start)."""

from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .grasp_baseline import (
    CAM_AZIMUTH, CAM_DISTANCE, CAM_ELEVATION, CAM_LOOKAT,
    FINGER_OPEN, LIFT_HIGH, _finger_cube_contacts, _set_arm_pose, build_grasp_xml,
)
from .plan_m2_3 import ACTION_NAMES, DECISION_STEPS, candidate_controls
from .plan_m2_4_skill_policy import load_policy
from .reach_baseline import IMAGE_H, IMAGE_W, REPORTS_DIR, ROOT


def _font(size: int):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def main() -> int:
    parser = argparse.ArgumentParser(description="Render M2.4 learned policy from home to real GIF")
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--target-seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()
    from mujoco.rendering.classic.renderer import Renderer
    torch.set_num_threads(4)
    policy, mean, std = load_policy(args.policy_seed)
    xml, meta = build_grasp_xml(args.target_seed)
    model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
    q1, q2 = meta["ik_q_rad"]
    controls = candidate_controls(q1, q2)
    _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(model, data)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    initial_z = float(data.xpos[cube_id][2])
    width = args.width; height = round(width * IMAGE_H / IMAGE_W)
    camera = mujoco.MjvCamera(); camera.lookat[:] = CAM_LOOKAT; camera.distance = CAM_DISTANCE; camera.azimuth = CAM_AZIMUTH; camera.elevation = CAM_ELEVATION
    renderer = Renderer(model, height=IMAGE_H, width=IMAGE_W)
    ft, fs = _font(17), _font(12)
    frames, durations, rec = [], [], []
    try:
        def snap(title: str, sub: str, ms: int, color=(225, 248, 255)):
            renderer.update_scene(data, camera=camera)
            im = Image.fromarray(renderer.render()).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(im); gain = float(data.xpos[cube_id][2]) - initial_z
            d.rounded_rectangle((8, 8, width - 8, 54), 8, fill=(5, 15, 27))
            d.text((16, 14), title, font=ft, fill=color)
            d.rounded_rectangle((8, height - 38, width - 8, height - 4), 6, fill=(5, 15, 27))
            d.text((16, height - 32), sub, font=fs, fill=(198, 223, 240))
            frames.append(im); durations.append(ms)
        snap("M2.4 学习策略 · 从HOME出发 · 无脚本暖启动", "每一步由已训练策略选动作；真实MuJoCo执行", 800, (150, 255, 228))
        ok = False
        for t in range(90):
            state = np.concatenate([data.qpos, data.qvel]).astype(np.float32)
            x = torch.from_numpy(np.append(state, np.float32(t / 90.0)).astype(np.float32))
            with torch.no_grad():
                logits = policy(((x - mean) / std).unsqueeze(0)).squeeze(0)
                probs = torch.softmax(logits, dim=0); a = int(logits.argmax()); p = float(probs[a])
            name = ACTION_NAMES[a]
            before_gain = float(data.xpos[cube_id][2]) - initial_z
            snap(f"决策 {t+1}/90 策略选 {name} (p={p:.2f})", f"当前真实抬高 {before_gain*100:+.2f}cm · 模型输入=状态+时钟t/90", 110)
            data.ctrl[:] = controls[a]
            for _ in range(DECISION_STEPS):
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            gain = float(data.xpos[cube_id][2]) - initial_z
            xy = float(np.linalg.norm(data.xpos[cube_id][:2] - np.array(meta["target_xy_m"])))
            contacts = int(_finger_cube_contacts(model, data))
            rec.append({"decision": t + 1, "choice": name, "prob": p, "actual_after_gain_cm": gain * 100, "contacts": contacts})
            ok = bool(gain >= 0.05 and xy <= 0.05 and contacts >= 1)
            if ok:
                snap("M2.4 学习策略从HOME真实成功：60次决策，无脚本暖启动", f"真实抬高 {gain*100:.2f}cm · 接触{contacts} · 策略=行为克隆，非JEPA规划器", 1800, (185, 255, 220))
                break
        out = REPORTS_DIR / f"m2_4_skill_policy_from_home_seed{args.policy_seed}.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False, disposal=2)
        meta_out = REPORTS_DIR / "m2_4_replay_meta.json"
        meta_out.write_text(json.dumps({"policy_seed": args.policy_seed, "target_seed": args.target_seed, "gif": str(out.relative_to(ROOT)).replace("\\", "/"), "frames": len(frames), "size": [width, height], "gif_bytes": out.stat().st_size, "warm_start_steps": 0, "success": ok, "decisions": rec, "final_gain_cm": float(data.xpos[cube_id][2] - initial_z) * 100, "final_contacts": int(_finger_cube_contacts(model, data)), "note": "Actual MuJoCo execution from home; learned clocked behavior-cloning policy chooses 4 candidate skills every 25 physics steps. No scripted warm-start. Not JEPA planner."}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out} | frames={len(frames)} | bytes={out.stat().st_size} | success={ok} | decisions={len(rec)} | final_gain_cm={(data.xpos[cube_id][2]-initial_z)*100:.2f}", flush=True)
    finally:
        renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
