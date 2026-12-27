"""Render the actual M2.3 state-latent closed-loop run (model seed0, target seed0) to GIF.

The first 1100 physics steps are the scripted approach+descend warm-start (explicitly
labelled in the GIF). After that, every 25 physics steps the frozen state model
scores four candidates and the chosen control is really applied in MuJoCo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .grasp_baseline import CAM_AZIMUTH, CAM_DISTANCE, CAM_ELEVATION, CAM_LOOKAT, FINGER_OPEN, LIFT_HIGH, _set_arm_pose, build_grasp_xml
from .plan_m2_3 import ACTION_NAMES, DECISION_STEPS, WARM_STEPS, actual_metrics, candidate_controls, fit_qpos_decoder, load_state_model
from .reach_baseline import IMAGE_H, IMAGE_W, REPORTS_DIR, ROOT


def _font(size: int):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def main() -> int:
    parser = argparse.ArgumentParser(description="Render M2.3 state-MPC actual closed-loop GIF")
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--target-seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()
    from mujoco.rendering.classic.renderer import Renderer

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz", allow_pickle=False)
    obs = raw["obs"].astype(np.float32)
    seeds = raw["seeds"]
    ds_meta = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = set(ds_meta["train_seeds"])
    train_mask = np.repeat(np.array([int(s) in train_seeds for s in seeds]), obs.shape[1] - 1)
    model = load_state_model(args.model_seed, device)
    ridge = fit_qpos_decoder(model, obs, train_mask)
    xml, meta = build_grasp_xml(args.target_seed)
    m = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(m)
    q1, q2 = meta["ik_q_rad"]
    controls = candidate_controls(q1, q2)
    act_norm = ((torch.from_numpy(controls.astype(np.float32)).to(device) - model["action_mean"]) / model["action_std"]).float()
    _set_arm_pose(m, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(m, data)
    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    initial_z = float(data.xpos[cube_id][2])
    width = args.width
    height = round(width * IMAGE_H / IMAGE_W)
    camera = mujoco.MjvCamera(); camera.lookat[:] = CAM_LOOKAT; camera.distance = CAM_DISTANCE; camera.azimuth = CAM_AZIMUTH; camera.elevation = CAM_ELEVATION
    renderer = Renderer(m, height=IMAGE_H, width=IMAGE_W)
    f_title, f_small = _font(18), _font(12)
    frames, durations = [], []

    def snap(title: str, subtitle: str, duration_ms: int, accent=(232, 246, 255)):
        renderer.update_scene(data, camera=camera)
        im = Image.fromarray(renderer.render()).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im)
        gain = float(data.xpos[cube_id][2]) - initial_z
        draw.rounded_rectangle((8, 8, width - 8, 55), 8, fill=(5, 15, 27))
        draw.text((16, 14), title, font=f_title, fill=accent)
        draw.rounded_rectangle((8, height - 39, width - 8, height - 5), 6, fill=(5, 15, 27))
        draw.text((16, height - 32), subtitle, font=f_small, fill=(198, 223, 240))
        draw.text((width - 150, height - 32), f"真实抬高 {gain*100:+.2f}cm", font=f_small, fill=(170, 255, 230))
        frames.append(im); durations.append(duration_ms)

    try:
        warm_plan = [("approach", 650, "接近"), ("descend", 450, "下降")]
        steps = 0
        for name, count, zh in warm_plan:
            data.ctrl[:] = np.array([q1, q2, LIFT_HIGH if name == "approach" else 0.008, FINGER_OPEN, FINGER_OPEN])
            for i in range(count):
                if steps % 50 == 0:
                    snap(f"M2.3 暖启动(脚本) · {zh}", f"step {steps}/{WARM_STEPS} · 这部分不是模型选的", 110, (210, 229, 244))
                mujoco.mj_step(m, data); steps += 1
        mujoco.mj_forward(m, data)
        snap("M2.3 模型接管：开始每25步评分选动作", f"暖启动结束 · 夹爪张在方块两侧 · step {steps}", 700, (160, 255, 235))
        decs = []
        success = False
        for t in range(46):
            state = np.concatenate([data.qpos, data.qvel]).astype(np.float32)
            with torch.no_grad():
                sn = (torch.from_numpy(state).to(device) - model["state_mean"]) / model["state_std"]
                z = model["encoder"](sn.unsqueeze(0))
                zp = model["predictor"](z.repeat(4, 1), act_norm)
                yhat = ridge(zp.cpu().numpy())
            scores = yhat[:, 2]
            chosen = int(np.argmax(scores)); name = ACTION_NAMES[chosen]
            before = float(data.xpos[cube_id][2]) - initial_z
            score_txt = " ".join(f"{ACTION_NAMES[i]}={scores[i]*100:.1f}" for i in range(4))
            snap(f"M2.3 模型决策 {t+1}：选 {name}", f"预测方块z(cm): {score_txt}", 700, (160, 255, 235))
            data.ctrl[:] = controls[chosen]
            for _ in range(DECISION_STEPS):
                mujoco.mj_step(m, data)
            mujoco.mj_forward(m, data)
            decs.append({"decision": t + 1, "choice": name, "pred_cube_z_cm": [float(x * 100) for x in scores], "actual_before_gain_cm": before * 100, "actual_after_gain_cm": float(data.xpos[cube_id][2] - initial_z) * 100})
            # show model-choice outcome for a moment
            snap(f"真实执行结果：{name}", f"决策{t+1}后 · 下一步重新观察再规划", 350, (190, 255, 220))
            met = actual_metrics(m, data, cube_id, initial_z, meta)
            success = bool(met["cube_z_gain_m"] >= 0.05 and met["final_xy_error_m"] <= 0.05 and met["finger_cube_contacts"] >= 1)
            if success:
                snap("M2.3 闭环成功：模型选的 lift 真把方块抬起来了", f"模型决策 {len(decs)} 次 · 接触 {met['finger_cube_contacts']} · 真实MuJoCo · 暖启动为脚本", 1800, (185, 255, 220))
                break
        final = actual_metrics(m, data, cube_id, initial_z, meta)
        out_gif = REPORTS_DIR / f"m2_3_state_mpc_seed{args.model_seed}.gif"
        frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False, disposal=2)
        out_meta = REPORTS_DIR / "m2_3_replay_meta.json"
        out_meta.write_text(json.dumps({"model_seed": args.model_seed, "target_seed": args.target_seed, "gif": str(out_gif.relative_to(ROOT)).replace("\\", "/"), "frames": len(frames), "size": [width, height], "gif_bytes": out_gif.stat().st_size, "warm_start_steps": WARM_STEPS, "warm_start_is_scripted": True, "decisions": decs, "success": success, "final": final, "title_note": "Warm-start scripted; model decides every25 physics steps after warm-start; every frame is an actual MuJoCo render of the executed state."}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_gif} | frames={len(frames)} | bytes={out_gif.stat().st_size} | final_gain={final['cube_z_gain_m']*100:.2f}cm | contacts={final['finger_cube_contacts']} | success={success}", flush=True)
    finally:
        renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
