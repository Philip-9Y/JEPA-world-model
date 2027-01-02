"""Small, shared schemas for the interactive studio software.

These are the interfaces that the live app, eval worker and (future) real-robot
adapter use. They intentionally avoid MuJoCo-internal names so that a real-robot
adapter can be written against the same interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class FailureCode(str, Enum):
    OK = "OK"
    MISCLASSIFIED = "MISCLASSIFIED"
    NOT_APPROACHED = "NOT_APPROACHED"
    NOT_GRASPED = "NOT_GRASPED"
    SLIPPED = "SLIPPED"
    NOT_LIFTED = "NOT_LIFTED"
    WRONG_BIN = "WRONG_BIN"
    TIMEOUT = "TIMEOUT"
    ABORTED = "ABORTED"
    NO_TARGET = "NO_TARGET"


@dataclass
class GoalSpec:
    """Everything the UI instruction becomes before any model sees it."""
    instruction_id: str = "goal-0"
    raw_text: str = ""
    target_class: str | None = None
    target_color: str | None = None
    target_object_id: int | None = None
    target_xy_m: tuple[float, float] | None = None
    destination_bin: str | None = "A"
    speed_scale: float = 1.0          # 1.0 = unchanged; lower = slower/safer
    speed_limit_mps: float | None = None
    priority: int = 0
    mode: str = "auto"                # auto | pause | manual
    seed: int = 0
    source: str = "dropdown"          # dropdown | text | structured
    model_goal_xy_m: tuple[float, float] | None = None  # what the model can consume

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepTrace:
    decision: int
    mode: str
    stage: str
    gate_choice: str | None = None
    chosen: str | None = None
    changed_from_gate: bool | None = None
    best_sequence: list[str] = field(default_factory=list)
    best_sequence_score: float | None = None
    best_terminal_v: float | None = None
    plan_ms: float | None = None
    actual_gain_mm: float | None = None
    actual_xy_error_mm: float | None = None
    actual_contacts: int | None = None
    source: str = "jepa_beam"          # jepa_beam | bc_skill | scripted_teacher | manual | random
    state_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResultRecord:
    run_id: str
    mode: str
    seed: int
    success: bool
    failure_code: str = FailureCode.OK.value
    decisions: int = 0
    goal: dict[str, Any] = field(default_factory=dict)
    recognise: dict[str, Any] = field(default_factory=dict)
    planning_ms_mean: float | None = None
    planning_ms_p95: float | None = None
    vram_mb: float | None = None
    final: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunManifest:
    run_id: str
    task: str
    git_commit: str
    created_at: str
    train_seeds: list[int] = field(default_factory=list)
    val_seeds: list[int] = field(default_factory=list)
    test_seeds: list[int] = field(default_factory=list)
    checkpoint_latest: str | None = None
    checkpoint_best: str | None = None
    checkpoint_sha256: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
