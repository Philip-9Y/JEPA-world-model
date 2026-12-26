"""M2.2a: collect a reproducible state+action+RGB trajectory dataset from M2.1-style trials.

The data-generating policy is the scripted analytic-IK pick-and-lift with small,
seeded variations of closing amount and grasp height. It is a scripted teacher,
not a learned planner. Observations include simulator-provided state and a
64x64 RGB camera. We record every 25 physics steps (0.05 s).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .grasp_baseline import (
    CAM_AZIMUTH,
    CAM_DISTANCE,
    CAM_ELEVATION,
    CAM_LOOKAT,
    FINGER_OPEN,
    LIFT_HIGH,
    LIFT_SUCCESS_M,
    PHASES,
    _finger_cube_contacts,
    _set_arm_pose,
    build_grasp_xml,
)
from .reach_baseline import REPORTS_DIR, ROOT, TIMESTEP

IMAGE_SIZE = 64
FRAME_EVERY = 25
TRAIN_SEEDS = tuple(range(1000, 1048))
VAL_SEEDS = tuple(range(2000, 2016))
CLOSE_CHOICES = (0.022, 0.028, 0.034, 0.038, 0.042)
GRASP_HEIGHT_CHOICES = (0.004, 0.008, 0.014)


def trial_parameters(seed: int) -> dict:
    """Vary gripper commands a little so trajectories cover more than one action."""
    rng = random.Random(9000 + seed)
    return {
        "finger_close": rng.choice(CLOSE_CHOICES),
        "lift_grasp": rng.choice(GRASP_HEIGHT_CHOICES),
    }


def _make_camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = CAM_LOOKAT
    cam.distance = CAM_DISTANCE
    cam.azimuth = CAM_AZIMUTH
    cam.elevation = CAM_ELEVATION
    return cam


def collect_episode(seed: int, collect_images: bool = True) -> dict:
    """Simulate one trial and return states/actions/images/success."""
    xml, meta = build_grasp_xml(seed)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    params = trial_parameters(seed)
    close = params["finger_close"]
    grasp = params["lift_grasp"]
    q1, q2 = meta["ik_q_rad"]
    controls = {
        "approach": [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN],
        "descend": [q1, q2, grasp, FINGER_OPEN, FINGER_OPEN],
        "close": [q1, q2, grasp, close, close],
        "lift": [q1, q2, 0.125, close, close],
        "hold": [q1, q2, 0.125, close, close],
    }
    _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(model, data)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    initial_cube = np.array(data.xpos[cube_id], dtype=np.float64)
    states = []
    actions = []
    images = []
    phases = []
    steps = 0
    renderer = camera = None
    if collect_images:
        from mujoco.rendering.classic.renderer import Renderer
        renderer = Renderer(model, height=IMAGE_SIZE, width=IMAGE_SIZE)
        camera = _make_camera()
    for phase, count in PHASES:
        data.ctrl[:] = controls[phase]
        for _ in range(count):
            if steps % FRAME_EVERY == 0:
                states.append(np.concatenate([data.qpos, data.qvel]).astype(np.float32))
                actions.append(data.ctrl.copy().astype(np.float32))
                phases.append(phase)
                if collect_images:
                    renderer.update_scene(data, camera=camera)
                    images.append(renderer.render().astype(np.uint8))
            mujoco.mj_step(model, data)
            steps += 1
    # Final observation after the last step; no outgoing action from this terminal state.
    states.append(np.concatenate([data.qpos, data.qvel]).astype(np.float32))
    phases.append("final")
    if collect_images:
        renderer.update_scene(data, camera=camera)
        images.append(renderer.render().astype(np.uint8))
    final_cube = np.array(data.xpos[cube_id], dtype=np.float64)
    gain = float(final_cube[2] - initial_cube[2])
    xy_err = float(np.linalg.norm(final_cube[:2] - np.array(meta["target_xy_m"])))
    contacts = _finger_cube_contacts(model, data)
    success = bool(gain >= LIFT_SUCCESS_M and xy_err <= 0.05 and contacts >= 1)
    if renderer is not None:
        renderer.close()
    return {
        "seed": seed,
        "split": "train" if seed in TRAIN_SEEDS else "val",
        "params": params,
        "meta": meta,
        "obs": np.stack(states, axis=0),
        "actions": np.stack(actions, axis=0),
        "images": np.stack(images, axis=0) if collect_images else None,
        "phases": np.array(phases),
        "success": success,
        "cube_initial_xyz": initial_cube.astype(np.float32),
        "cube_final_xyz": final_cube.astype(np.float32),
        "cube_lift_gain_m": gain,
        "final_xy_error_m": xy_err,
        "final_finger_cube_contacts": int(contacts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect M2.2a state/action/RGB trajectories")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    parser.add_argument("--val-seeds", type=int, nargs="+", default=list(VAL_SEEDS))
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "m2_sim" / "data" / "m2_2_trajectories.npz")
    parser.add_argument("--no-images", action="store_true", help="debug: skip 64x64 RGB frames")
    args = parser.parse_args()
    assert not set(args.train_seeds) & set(args.val_seeds), "train/val seeds overlap"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    episodes = []
    for seed in list(args.train_seeds) + list(args.val_seeds):
        ep = collect_episode(seed, collect_images=not args.no_images)
        episodes.append(ep)
        print(f"seed {seed:4d} [{ep['split']}] close={ep['params']['finger_close']:.3f} grasp={ep['params']['lift_grasp']:.3f} "
              f"gain={ep['cube_lift_gain_m']*100:+.2f}cm contacts={ep['final_finger_cube_contacts']} success={ep['success']}")
    # Stack: all episodes must have identical length for a simple fixed-horizon dataset.
    phases = episodes[0]["phases"]
    assert all(len(e["phases"]) == len(phases) and np.array_equal(e["phases"], phases) for e in episodes)
    data_dict = {
        "obs": np.stack([e["obs"] for e in episodes]),
        "actions": np.stack([e["actions"] for e in episodes]),
        "phases": phases,
        "seeds": np.array([e["seed"] for e in episodes], dtype=np.int64),
        "params": np.array([[e["params"]["finger_close"], e["params"]["lift_grasp"]] for e in episodes], dtype=np.float32),
        "success": np.array([e["success"] for e in episodes], dtype=bool),
        "cube_initial_xyz": np.stack([e["cube_initial_xyz"] for e in episodes]),
        "cube_final_xyz": np.stack([e["cube_final_xyz"] for e in episodes]),
        "cube_lift_gain_m": np.array([e["cube_lift_gain_m"] for e in episodes], dtype=np.float32),
        "final_xy_error_m": np.array([e["final_xy_error_m"] for e in episodes], dtype=np.float32),
        "final_finger_cube_contacts": np.array([e["final_finger_cube_contacts"] for e in episodes], dtype=np.int32),
    }
    if not args.no_images:
        data_dict["images"] = np.stack([e["images"] for e in episodes])
    np.savez_compressed(args.out, **data_dict)
    raw = args.out.read_bytes()
    summary = {
        "stage": "M2.2a",
        "dataset": str(args.out.relative_to(ROOT)).replace("\\", "/"),
        "dataset_bytes": len(raw),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "train_seeds": list(args.train_seeds),
        "val_seeds": list(args.val_seeds),
        "num_train": len(args.train_seeds),
        "num_val": len(args.val_seeds),
        "states_per_episode": int(data_dict["obs"].shape[1]),
        "transitions_per_episode": int(data_dict["obs"].shape[1] - 1),
        "action_dim": int(data_dict["actions"].shape[2]),
        "state_dim": int(data_dict["obs"].shape[2]),
        "obs_definition": "qpos(12) concatenated with qvel(11); qpos includes cube free joint [x,y,z,quat(w,x,y,z)] then shoulder,elbow,lift,left_finger,right_finger; qvel dims 11",
        "images_key": None if args.no_images else "images",
        "image_shape": None if args.no_images else list(data_dict["images"].shape[1:]),
        "image_dtype": None if args.no_images else "uint8",
        "sampling": f"one state/action sample every {FRAME_EVERY} physics steps ({FRAME_EVERY*TIMESTEP:.2f}s); final terminal state has no outgoing action",
        "phases_per_episode": phases.tolist(),
        "all_success": bool(data_dict["success"].all()),
        "train_success": int(data_dict["success"][: len(args.train_seeds)].sum()),
        "val_success": int(data_dict["success"][len(args.train_seeds):].sum()),
        "success_rate": float(data_dict["success"].mean()),
        "lift_gain_cm_minmax": [float(data_dict["cube_lift_gain_m"].min() * 100), float(data_dict["cube_lift_gain_m"].max() * 100)],
        "wall_seconds": time.perf_counter() - started,
        "policy": "scripted analytic IK + fixed phase schedule; varied closing target and grasp lift target per seed (teaching policy, not planner)",
        "note": "Raw .npz is local (gitignored). Only code, metadata, preview and metrics are committed. No learned model/planner yet in this file.",
    }
    summary_path = REPORTS_DIR / "m2_2_dataset.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # A small visible data preview for the website: 4 phases of first val episode.
    if not args.no_images:
        val_seed_index = len(args.train_seeds)
        idxs = [0, 650 // FRAME_EVERY, 1100 // FRAME_EVERY, 1450 // FRAME_EVERY, 2000 // FRAME_EVERY, len(phases) - 1]
        titles = ["start", "approach", "descend", "close", "lift", "hold"]
        frames = []
        for k, idx in enumerate(idxs):
            im = Image.fromarray(data_dict["images"][val_seed_index, idx]).resize((192, 192), Image.Resampling.LANCZOS).convert("RGB")
            d = ImageDraw.Draw(im)
            try:
                font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
            except OSError:
                font = ImageFont.load_default()
            d.rectangle((0, 0, 192, 30), fill=(5, 15, 27))
            d.text((8, 3), f"val seed {episodes[val_seed_index]['seed']} · {titles[k]}", font=font, fill=(230, 246, 255))
            frames.append(im)
        sheet = Image.new("RGB", (192 * len(frames) + 8 * (len(frames) + 1), 192 + 16), (5, 13, 24))
        for i, im in enumerate(frames):
            sheet.paste(im, (8 + i * 200, 8))
        sheet.save(REPORTS_DIR / "m2_2_dataset_preview.png")
    print(f"wrote {args.out} ({len(raw):,} bytes) | shape obs={data_dict['obs'].shape} actions={data_dict['actions'].shape} images={data_dict.get('images', np.array([])).shape} | success={int(data_dict['success'].sum())}/{len(episodes)} | wall={time.perf_counter()-started:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
