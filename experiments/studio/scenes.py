"""Real MuJoCo scene factories for the interactive studio software.

Two families:
  * M2.12 JEPA scene: the original single 7cm cube + planar arm, target from seed.
  * random-one-object MVP scene: one of six M2.22 SPECS objects at a random
    reachable xy (yaw aligned with the gripper), plus three visible bin pads.

Everything here builds real MjModel/MjData; nothing is pre-recorded.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

import numpy as np
import mujoco

from experiments.m2_sim.grasp_baseline import (
    FINGER_OPEN, LIFT_HIGH, CAM_AZIMUTH, CAM_DISTANCE, CAM_ELEVATION, CAM_LOOKAT,
    _set_arm_pose, build_grasp_xml,
)
from experiments.m2_sim.train_m2_22_size_world import SPECS, object_xml
from experiments.m2_sim.reach_baseline import inverse_kinematics


COLOR_NAMES = {
    "standard": "橙色",
    "small_light": "蓝色",
    "big_heavy": "绿色",
    "tall_medium": "红色",
    "unseen_small_slippery": "黄色",
    "unseen_large_grippy": "紫色",
}
COLOR_WORDS = {
    "橙": "standard", "橙色": "standard", "orange": "standard",
    "蓝": "small_light", "蓝色": "small_light", "blue": "small_light",
    "绿": "big_heavy", "绿色": "big_heavy", "green": "big_heavy",
    "红": "tall_medium", "红色": "tall_medium", "red": "tall_medium",
    "黄": "unseen_small_slippery", "黄色": "unseen_small_slippery", "yellow": "unseen_small_slippery",
    "紫": "unseen_large_grippy", "紫色": "unseen_large_grippy", "purple": "unseen_large_grippy",
}
CLASS_WORDS = {
    "标准": "standard", "standard": "standard",
    "小轻": "small_light", "small_light": "small_light",
    "大重": "big_heavy", "big_heavy": "big_heavy",
    "高": "tall_medium", "tall_medium": "tall_medium", "红色方块": "tall_medium",
    "小滑": "unseen_small_slippery", "unseen_small_slippery": "unseen_small_slippery",
    "大粘": "unseen_large_grippy", "unseen_large_grippy": "unseen_large_grippy",
}

BIN_POS = {
    "A": (0.67, 0.38),
    "B": (0.67, -0.38),
    "C": (0.45, -0.48),
}
BIN_COLORS = {
    "A": (0.25, 0.55, 0.95),
    "B": (0.95, 0.30, 0.28),
    "C": (0.25, 0.80, 0.40),
}
BIN_NAMES = ("A", "B", "C")
LIVE_CAMERA = {"lookat": (0.42, 0.0, 0.05), "distance": 2.10, "azimuth": 145.0, "elevation": -35.0}
NINE_CAMERA = {"lookat": (0.60, 0.0, 0.06), "distance": 2.25, "azimuth": 142.0, "elevation": -30.0}


@dataclass
class SceneHandle:
    model: mujoco.MjModel
    data: mujoco.MjData
    meta: dict


def _bin_xml() -> str:
    parts = []
    for name in BIN_NAMES:
        x, y = BIN_POS[name]
        r, g, b = BIN_COLORS[name]
        parts.append(
            f'<geom name="bin_{name}" type="cylinder" pos="{x:.4f} {y:.4f} 0.004" '
            f'size="0.058 0.004" rgba="{r} {g} {b} 0.85" contype="0" conaffinity="0"/>'
        )
    return "\n    ".join(parts)


def build_jepa_scene(target_seed: int) -> SceneHandle:
    """Original M2.12 single-cube scene (same geometry used for its official runs)."""
    xml, meta = build_grasp_xml(int(target_seed))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(model, data)
    meta = dict(meta)
    meta.update({"scene": "jepa_single_cube", "target_seed": int(target_seed), "half": 0.035,
                 "class_name": "standard", "color_name": "橙色", "spec_idx": 0})
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    meta["initial_cube_z"] = float(data.xpos[cid][2])
    return SceneHandle(model, data, meta)


def build_nine_scene(layout_name: str = "E", title: str | None = None) -> SceneHandle:
    """Nine same-size cubes on the original table, same layout used by M2.41–M2.49."""
    from experiments.m2_sim.m2_41_layouts import LAYOUTS
    from scripts.lift_nine_same_scene import build_scene as _build_nine, set_home as _set_nine_home
    layout_name = layout_name if layout_name in LAYOUTS else "E"
    m, d, targets = _build_nine(title or ("JEPA-Grasp studio · nine objects layout " + layout_name),
                                positions=LAYOUTS[layout_name])
    _set_nine_home(m, d)
    meta = {"scene": "nine_jepa", "layout": layout_name,
            "targets": [tuple(t) for t in targets], "half": 0.035,
            "class_name": "same-size 7cm cubes", "color_name": "orange"}
    return SceneHandle(m, d, meta)


def _sample_xy(rng: random.Random) -> tuple[float, float]:
    for _ in range(500):
        x = rng.uniform(0.48, 0.62)
        y = rng.uniform(-0.26, 0.26)
        if x * x + y * y > 0.70 ** 2:
            continue
        if any(math.hypot(x - bx, y - by) < 0.145 for bx, by in BIN_POS.values()):
            continue
        return x, y
    return 0.55, 0.0


def build_mvp_scene(spec_idx: int, scene_seed: int, xy: tuple[float, float] | None = None) -> SceneHandle:
    """One of six fixed SPECS objects at a random xy + three bin pads.

    MVP note: object yaw is aligned to the gripper's approach direction (the
    scripted low-level grasp is planar); random yaw needs a wrist or retraining
    and is intentionally not claimed yet.
    """
    spec_idx = int(spec_idx) % len(SPECS)
    name, half, mass, fric, rgb, seen = SPECS[spec_idx]
    rng = random.Random(int(scene_seed))
    x, y = xy if xy is not None else _sample_xy(rng)
    q1, q2 = inverse_kinematics(float(x), float(y))
    yaw = q1 + q2
    cq, sq = math.cos(yaw / 2), math.sin(yaw / 2)

    xml, meta = object_xml(half, mass, fric, rgb)
    # replace cube body pose (object_xml puts it at seed-0 target + delta z)
    pattern = r'(<body name="cube" pos=")[^"]+(" quat=")[^"]+(")'
    repl = rf'\g<1>{x:.6f} {y:.6f} {half + 0.001:.6f}\g<2>{cq:.9f} 0 0 {sq:.9f}\g<3>'
    xml2, n = re.subn(pattern, repl, xml, count=1)
    if n != 1:
        # fall back: some templates omit quat explicitly
        pattern2 = r'(<body name="cube" pos=")[^"]+(")'
        repl2 = rf'\g<1>{x:.6f} {y:.6f} {half + 0.001:.6f}\g<2>'
        xml2, n = re.subn(pattern2, repl2, xml, count=1)
        if n != 1:
            raise RuntimeError("could not place random cube in XML")
    xml2 = xml2.replace("</worldbody>", _bin_xml() + "\n  </worldbody>", 1)
    xml2 = xml2.replace('model="jepa_m2_1_grasp_seed0"', f'model="studio_mvp_seed{scene_seed}"')
    model = mujoco.MjModel.from_xml_string(xml2)
    data = mujoco.MjData(model)
    _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(model, data)
    # M2.1 teacher used half+.003; the lightest object (small_light, .029 kg) was
    # observed to slip during transport with that gap, so give it a slightly
    # wider finger closing target (empirically 5/5 in the 50001..50005 seeds).
    close_offset = {"small_light": 0.005, "unseen_small_slippery": 0.004}.get(name, 0.003)
    meta = {
        "scene": "mvp_random1", "scene_seed": int(scene_seed), "spec_idx": spec_idx,
        "class_name": name, "color_name": COLOR_NAMES.get(name, ""), "rgb": tuple(rgb),
        "half": float(half), "mass": float(mass), "friction": float(fric), "seen": bool(seen),
        "target_xy_m": (float(x), float(y)), "ik_q_rad": (float(q1), float(q2)),
        "close_target": float(np.clip(half + close_offset, 0.0, 0.046)),
        "bin_positions": {k: tuple(v) for k, v in BIN_POS.items()},
        "grasp_pose": (float(q1), float(q2)),
    }
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    meta["initial_cube_z"] = float(data.xpos[cid][2])
    return SceneHandle(model, data, meta)


def render_scene(model: mujoco.MjModel, data: mujoco.MjData, width: int = 640, height: int = 480,
                 camera: dict | None = None) -> np.ndarray:
    """Real offscreen MuJoCo RGB frame (uint8, HWC)."""
    cam = mujoco.MjvCamera()
    cfg = camera or LIVE_CAMERA
    cam.lookat[:] = cfg.get("lookat", LIVE_CAMERA["lookat"])
    cam.distance = float(cfg.get("distance", LIVE_CAMERA["distance"]))
    cam.azimuth = float(cfg.get("azimuth", LIVE_CAMERA["azimuth"]))
    cam.elevation = float(cfg.get("elevation", LIVE_CAMERA["elevation"]))
    r = mujoco.Renderer(model, height=int(height), width=int(width))
    try:
        r.update_scene(data, camera=cam)
        return r.render().copy()
    finally:
        r.close()


def render_perception(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """128x128 object-centric image, matching M2.25b's training data.

    M2.25b was trained on data from scripts/render_m2_25_objectcentric.py:
    lookat = cube world xyz, distance=.34, azimuth=140, elevation=-27.
    A fixed global view (M2.23's camera) gave only ~31% on the live scene; the
    object-centric camera gives the in-distribution view and is what we use.
    """
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    lookat = tuple(float(x) for x in data.xpos[cid])
    return render_scene(model, data, 128, 128, {
        "lookat": lookat, "distance": 0.34, "azimuth": 140.0, "elevation": -27.0,
    })


class FrameRenderer:
    """Persistent offscreen MuJoCo Renderer: one GL context per scene, ~2ms/frame.

    Upgrading from a fresh Renderer per frame (70ms at 640x480) to this
    persistent 896x672 renderer is the main smoothness improvement.
    """
    def __init__(self, model: mujoco.MjModel, width: int = 896, height: int = 672,
                 camera: dict | None = None):
        self.width = int(width); self.height = int(height)
        if model.vis.global_.offwidth < self.width:
            model.vis.global_.offwidth = self.width
        if model.vis.global_.offheight < self.height:
            model.vis.global_.offheight = self.height
        self.r = mujoco.Renderer(model, height=self.height, width=self.width)
        self.cfg = dict(camera or LIVE_CAMERA)
        self.cam = mujoco.MjvCamera()
        self._apply()

    def _apply(self, camera: dict | None = None):
        if camera is not None:
            self.cfg = dict(camera)
        self.cam.lookat[:] = self.cfg.get("lookat", LIVE_CAMERA["lookat"])
        self.cam.distance = float(self.cfg.get("distance", LIVE_CAMERA["distance"]))
        self.cam.azimuth = float(self.cfg.get("azimuth", LIVE_CAMERA["azimuth"]))
        self.cam.elevation = float(self.cfg.get("elevation", LIVE_CAMERA["elevation"]))

    def render(self, data: mujoco.MjData, camera: dict | None = None) -> np.ndarray:
        if camera is not None:
            self._apply(camera)
        self.r.update_scene(data, camera=self.cam)
        return self.r.render().copy()

    def close(self):
        try:
            self.r.close()
        except Exception:
            pass
