"""Rule-based low-level grasp + basket placement for the one-object MVP.

IMPORTANT: this is NOT a learned world model or JEPA planner. It is the
traditional/scripted fallback allowed by the application requirements; the UI labels
it as "规则/传统控制兜底". M2.12's true JEPA beam is a separate mode.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import mujoco

from experiments.m2_sim.grasp_baseline import (
    LIFT_HIGH, LIFT_GRASP, LIFT_RAISED, FINGER_OPEN,
    _finger_cube_contacts, _set_arm_pose,
)
from experiments.m2_sim.reach_baseline import inverse_kinematics

from .schema import FailureCode
from .scenes import BIN_POS


# Same temporal cadence as M2.1 teacher (25 physics steps per decision).
# 88 decisions = grasp/lift; +44 = transport/lower/open/retreat.
GRASP_PHASES = [("approach", 26), ("descend", 18), ("close", 14), ("lift", 22), ("hold", 10)]
# Slower transport is deliberate: the small_light .029 kg/.9 friction object
# slipped when the arm swung to the bin in only 12 decisions.
PLACE_PHASES = [("to_bin", 20), ("lower_bin", 16), ("open", 8), ("retreat", 12)]


def _phase_schedule() -> list[tuple[str, int, int]]:
    """Return [(stage, index_in_stage, count_in_stage), ...]."""
    out = []
    for stage, n in GRASP_PHASES + PLACE_PHASES:
        for i in range(n):
            out.append((stage, i, n))
    return out


class MvpRulePolicy:
    """Deterministic closed-loop control policy; reads live MjData every decision."""
    source = "scripted_teacher"

    def __init__(self, meta: dict, bin_name: str = "A"):
        self.meta = dict(meta)
        self.bin_name = bin_name if bin_name in BIN_POS else "A"
        self.schedule = _phase_schedule()
        self.q_obj = tuple(meta["ik_q_rad"])
        self.close = float(meta["close_target"])
        self.z0 = float(meta.get("initial_cube_z", 0.036))
        self.n_steps = len(self.schedule)
        self.failure: FailureCode | None = None
        self.stage = "ready"

    def set_bin(self, bin_name: str) -> None:
        if bin_name in BIN_POS:
            self.bin_name = bin_name

    def _action(self, stage: str, i: int, n: int) -> list[float]:
        q1, q2 = self.q_obj
        bx, by = BIN_POS[self.bin_name]
        bq1, bq2 = inverse_kinematics(float(bx), float(by))
        if stage == "approach":
            return [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN]
        if stage == "descend":
            return [q1, q2, LIFT_GRASP, FINGER_OPEN, FINGER_OPEN]
        if stage == "close":
            return [q1, q2, LIFT_GRASP, self.close, self.close]
        if stage in ("lift", "hold"):
            return [q1, q2, LIFT_RAISED, self.close, self.close]
        if stage == "to_bin":
            t = (i + 1) / max(1, n - 1) if n > 1 else 1.0
            return [q1 + (bq1 - q1) * t, q2 + (bq2 - q2) * t, LIFT_RAISED, self.close, self.close]
        if stage == "lower_bin":
            t = (i + 1) / max(1, n - 1) if n > 1 else 1.0
            return [bq1, bq2, LIFT_RAISED + (LIFT_GRASP - LIFT_RAISED) * t, self.close, self.close]
        if stage == "open":
            return [bq1, bq2, LIFT_GRASP, FINGER_OPEN, FINGER_OPEN]
        if stage == "retreat":
            return [bq1, bq2, LIFT_RAISED, FINGER_OPEN, FINGER_OPEN]
        return [q1, q2, LIFT_HIGH, FINGER_OPEN, FINGER_OPEN]

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, step_idx: int) -> tuple[list[float], str]:
        """Return (5-D actuator target, stage) for this decision."""
        stage, i, n = self.schedule[min(step_idx, self.n_steps - 1)]
        self.stage = stage
        return self._action(stage, i, n), stage

    def _cube_state(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, float, float, int, float]:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        x, y, z = (float(v) for v in data.xpos[cid])
        con = int(_finger_cube_contacts(model, data))
        gain = (z - self.z0) * 1000.0
        return x, y, z, con, gain

    def check(self, model: mujoco.MjModel, data: mujoco.MjData, step_idx: int) -> dict:
        """Check physical outcomes after the step. May set self.failure."""
        x, y, z, con, gain = self._cube_state(model, data)
        stage, i, n = self.schedule[min(step_idx, self.n_steps - 1)]
        failure = None
        if stage == "close" and i >= n - 2 and con < 1:
            failure = FailureCode.NOT_GRASPED
        elif stage == "lift" and i >= n - 1:
            if con < 1:
                failure = FailureCode.SLIPPED
            elif gain < 50.0:
                failure = FailureCode.NOT_LIFTED
        elif stage in ("to_bin", "lower_bin") and i >= 1 and con < 1:
            failure = FailureCode.SLIPPED
        elif stage == "retreat" and i >= n - 1:
            bx, by = BIN_POS[self.bin_name]
            dist_mm = math.hypot(x - bx, y - by) * 1000.0
            on_table = (z - float(self.meta["half"])) < 0.045
            if dist_mm <= 75.0 and on_table and con == 0:
                failure = FailureCode.OK
            else:
                failure = FailureCode.WRONG_BIN
        self.failure = failure
        return {
            "success": failure == FailureCode.OK if failure is not None else False,
            "failure_code": failure.value if failure is not None else "",
            "stage": stage,
            "gain_mm": gain,
            "xy_error_mm": (math.hypot(x - self.meta["target_xy_m"][0], y - self.meta["target_xy_m"][1]) * 1000.0
                            if failure is None else None),
            "bin_error_mm": math.hypot(x - BIN_POS[self.bin_name][0], y - BIN_POS[self.bin_name][1]) * 1000.0,
            "contacts": con,
            "cube_z_mm": z * 1000.0,
            "stage_index": step_idx,
        }


def reset_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN)
    mujoco.mj_forward(model, data)
