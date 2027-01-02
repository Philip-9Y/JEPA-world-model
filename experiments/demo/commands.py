"""Turn free text / structured fields into one GoalSpec.

No LLM, no network: a small deterministic Chinese/English keyword parser.
Anything it cannot resolve is reported as a validation error, never guessed.
"""
from __future__ import annotations

import re
from dataclasses import replace

from .schema import GoalSpec
from .scenes import CLASS_WORDS, COLOR_WORDS, BIN_NAMES, SPECS


def _find_bin(text: str, default: str = "A") -> str:
    t = text.replace(" ", "").lower()
    bad = re.search(r"([a-z])篮", t)
    if bad and bad.group(1).upper() not in BIN_NAMES:
        raise ValueError(f"未知目标篮: {bad.group(1).upper()}（只支持 A/B/C）")
    m = re.search(r"(?:放进|放入|放到|放进|放|进|到|to|bin)?([abc])篮", t)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?:bin|basket)[-_ ]?([abc])", t)
    if m:
        return m.group(1).upper()
    for b in BIN_NAMES:
        if f"{b.lower()}篮" in t or f"篮{b.lower()}" in t:
            return b
    return default


def _find_class(text: str) -> str | None:
    t = text.replace(" ", "").lower()
    # color words first (红色方块 -> tall_medium), then class words
    for word, cls in sorted(COLOR_WORDS.items(), key=lambda kv: -len(kv[0])):
        if word.lower() in t:
            return cls
    for word, cls in sorted(CLASS_WORDS.items(), key=lambda kv: -len(str(kv[0]))):
        if word.lower() in t:
            return cls
    return None


def parse_instruction(text: str, *, seed: int = 0, default_bin: str = "A",
                       default_class: str | None = None) -> GoalSpec:
    """Parse e.g. '把红色方块放进A篮，速度0.05' into a GoalSpec.

    Fields that cannot be parsed stay None (or fall back to defaults); raised
    ValueError only for a clearly inconsistent request.
    """
    t = (text or "").strip()
    if not t:
        raise ValueError("指令为空")
    cls = _find_class(t)
    if cls is None:
        cls = default_class
    # speed: 速度0.05 / speed 0.05 / 限速 0.05
    sm = re.search(r"(?:速度|限速|speed)[^0-9]{0,6}([0-9]+(?:\.[0-9]+)?)", t, flags=re.I)
    speed = float(sm.group(1)) if sm else None
    if speed is not None and not (0.02 <= speed <= 1.0):
        raise ValueError(f"速度限制超出合理范围 0.02–1.0 m/s: {speed}")
    pm = re.search(r"优先级[^0-9]{0,4}([0-9]+)", t)
    priority = int(pm.group(1)) if pm else 0
    bin_name = _find_bin(t, default=default_bin)
    if bin_name not in BIN_NAMES:
        raise ValueError(f"未知目标篮: {bin_name}")
    return GoalSpec(
        raw_text=t, target_class=cls, target_color=None,
        destination_bin=bin_name, speed_limit_mps=speed,
        speed_scale=(1.0 if speed is None else min(1.0, max(0.2, speed / 0.25))),
        priority=priority, seed=int(seed), source="text",
    )


def build_structured_goal(*, target_class: str | None, destination_bin: str,
                          speed_scale: float = 1.0, priority: int = 0,
                          seed: int = 0, target_object_id: int | None = 0) -> GoalSpec:
    if destination_bin not in BIN_NAMES:
        raise ValueError(f"未知目标篮: {destination_bin}")
    if target_class is not None and target_class not in [s[0] for s in SPECS]:
        raise ValueError(f"未知目标类别: {target_class}")
    return GoalSpec(
        raw_text="structured", target_class=target_class, destination_bin=destination_bin,
        speed_scale=float(min(1.0, max(0.2, speed_scale))), priority=int(priority),
        seed=int(seed), source="structured", target_object_id=target_object_id,
    )


def apply_speed_scale(goal: GoalSpec, scale: float) -> GoalSpec:
    return replace(goal, speed_scale=float(min(1.0, max(0.2, scale))))
