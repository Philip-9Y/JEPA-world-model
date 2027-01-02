"""Background real-time engine for the interactive app (Tkinter thread + queue).

One worker thread owns MuJoCo and (in JEPA mode) the model. The Tk main thread
only draws the newest frame and handles buttons; it never calls mj_step.

This is a thread-based first version of the planned worker architecture. The
same interface (start/pause/resume/stop/replan/set_goal/set_speed/manual/jog)
can later move unchanged behind multiprocessing workers.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from experiments.m2_sim.grasp_baseline import _finger_cube_contacts
from experiments.m2_sim.reach_baseline import ROOT

from .jepa_live import M212LiveController, evaluate_success
from .mvp_policy import MvpRulePolicy, reset_home
from .perception import DEFAULT_VISUAL_CKPT, VisualClassifier
from .scenes import BIN_NAMES, LIVE_CAMERA, SceneHandle, build_jepa_scene, build_mvp_scene, render_perception, render_scene
from .schema import FailureCode, GoalSpec


class LiveEngine:
    def __init__(self, event_queue: queue.Queue):
        self.q = event_queue
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._paused = threading.Event()      # set => paused
        self._manual = False
        self._force_replan = threading.Event()
        self._thread: threading.Thread | None = None
        self._mode: str | None = None
        self._speed_scale = 1.0
        self._manual_ctrl: list[float] | None = None
        self._current_bin = "A"
        self._recording: list = []
        self._record_enabled = True
        self._last_result: dict | None = None
        self._last_scene: SceneHandle | None = None
        self._status: dict[str, Any] = {"stage": "idle", "message": "就绪"}
        self._decision_times: list[float] = []
        self._latest_frame: np.ndarray | None = None
        self._step_count = 0
        self._record_path: str | None = None

    # ---------- UI-thread API ----------
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def pause(self) -> None:
        self._paused.set()
        self._emit({"type": "status", "stage": "paused", "message": "已暂停（物理未步进）"})

    def resume(self) -> None:
        self._paused.clear()
        self._emit({"type": "status", "stage": "running", "message": "继续"})

    def stop(self) -> None:
        self._stop.set()

    def force_replan(self) -> None:
        self._force_replan.set()

    def set_speed(self, scale: float) -> None:
        self._speed_scale = float(min(1.0, max(0.2, scale)))

    def set_bin(self, bin_name: str) -> None:
        if bin_name in BIN_NAMES:
            self._current_bin = bin_name
            self._emit({"type": "status", "stage": "goal", "message": f"目标篮改为 {bin_name}（下一个放置动作使用）"})

    def set_recording(self, enabled: bool) -> None:
        self._record_enabled = bool(enabled)

    def set_manual(self, enabled: bool) -> None:
        self._manual = bool(enabled)
        self._emit({"type": "status", "stage": "manual" if enabled else "running",
                    "message": "手动接管：方向键/按钮微调；关闭后自动恢复" if enabled else "已交还自动控制"})

    def jog(self, name: str, delta: float) -> None:
        """Manual joint-space jog; consumes real servo targets (no magic trajectory)."""
        with self._lock:
            if self._manual_ctrl is None:
                self._manual_ctrl = [0.25, -0.9, 0.10, 0.0, 0.0]
            i = {"q1": 0, "q2": 1, "lift": 2, "finger": 3}.get(name)
            if i is None:
                return
            self._manual_ctrl[i] += float(delta)
            if i == 0:
                self._manual_ctrl[0] = float(np.clip(self._manual_ctrl[0], -3.05, 3.05))
            elif i == 1:
                self._manual_ctrl[1] = float(np.clip(self._manual_ctrl[1], -3.05, 3.05))
            elif i == 2:
                self._manual_ctrl[2] = float(np.clip(self._manual_ctrl[2], -0.025, 0.16))
            else:
                v = float(np.clip(self._manual_ctrl[3] + delta, 0.0, 0.046))
                self._manual_ctrl[3] = self._manual_ctrl[4] = v

    def get_status(self) -> dict:
        return dict(self._status)

    def get_last_result(self) -> dict | None:
        return self._last_result

    # ---------- worker ----------
    def start_jepa(self, target_seed: int = 0, model_seed: int = 0, recording: bool = True,
                   autostart: bool = True) -> None:
        self._launch("jepa_single_cube", target_seed=target_seed, model_seed=model_seed, recording=recording,
                     autostart=autostart)

    def start_mvp(self, spec_idx: int = 0, scene_seed: int = 50001, bin_name: str = "A",
                  goal_class: str | None = None, visual_ckpt: str | Path | None = None,
                  recording: bool = True, autostart: bool = True) -> None:
        self._launch("mvp_random1", spec_idx=spec_idx, scene_seed=scene_seed, bin_name=bin_name,
                     goal_class=goal_class, visual_ckpt=str(visual_ckpt or DEFAULT_VISUAL_CKPT),
                     recording=recording, autostart=autostart)

    def _launch(self, mode: str, **kwargs) -> None:
        self.stop()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._stop.clear(); self._paused.clear(); self._manual = False; self._force_replan.clear()
        if not bool(kwargs.get("autostart", True)):
            self._paused.set()
        self._last_result = None; self._record_path = None; self._decision_times = []; self._step_count = 0
        self._record_enabled = bool(kwargs.get("recording", True)); self._recording = []
        self._current_bin = kwargs.get("bin_name", "A")
        # drain old events
        while not self.q.empty():
            try: self.q.get_nowait()
            except queue.Empty: break
        self._mode = mode
        self._thread = threading.Thread(target=self._run, args=(mode, kwargs), daemon=True)
        self._thread.start()

    def _emit(self, ev: dict) -> None:
        with self._lock:
            ev = dict(ev); ev.setdefault("ts", time.time())
            try: self.q.put_nowait(ev)
            except queue.Full: pass
            if ev.get("type") == "status":
                self._status.update({k: v for k, v in ev.items() if k not in ("type", "ts")})

    def _run(self, mode: str, kw: dict) -> None:
        try:
            if mode == "jepa_single_cube":
                self._run_jepa(kw)
            elif mode == "mvp_random1":
                self._run_mvp(kw)
            else:
                raise ValueError(mode)
        except Exception as e:
            import traceback
            self._emit({"type": "error", "message": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
            self._emit({"type": "status", "stage": "error", "message": f"错误: {e}"})

    def _pace(self, t_decision: float, target: float = 0.05) -> None:
        dst = target - (time.perf_counter() - t_decision)
        if dst > 0:
            time.sleep(dst)

    def _record_frame(self, rgb: np.ndarray) -> None:
        if not self._record_enabled:
            return
        from PIL import Image
        im = Image.fromarray(rgb.astype(np.uint8)).resize((320, 240), Image.BILINEAR)
        self._recording.append(im.copy())
        if len(self._recording) > 900:  # ~45s cap
            self._recording = self._recording[-900:]

    def _save_recording(self, tag: str) -> str | None:
        if not self._recording:
            return None
        from PIL import Image
        outdir = ROOT / "reports" / "studio_live_recordings"
        outdir.mkdir(parents=True, exist_ok=True)
        p = outdir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{tag}.gif"
        try:
            self._recording[0].save(p, save_all=True, append_images=self._recording[1:], duration=50, loop=0)
            return str(p)
        except Exception as e:
            self._emit({"type": "warning", "message": f"GIF 保存失败: {e}"})
            return None

    def _run_jepa(self, kw: dict) -> None:
        target_seed = int(kw.get("target_seed", 0)); model_seed = int(kw.get("model_seed", 0))
        self._emit({"type": "status", "stage": "loading", "message": f"加载 M2.12 JEPA（model seed {model_seed}）"})
        sc = build_jepa_scene(target_seed); self._last_scene = sc
        with self._lock:
            self._manual_ctrl = [float(v) for v in sc.data.ctrl]
        ctrl = M212LiveController(model_seed=model_seed, device="cuda" if torch.cuda.is_available() else "cpu")
        ctrl.set_target(sc.meta)
        cid = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self._emit({"type": "status", "stage": "ready", "message": f"M2.12 JEPA 真闭环：target seed {target_seed}；每步重新规划",
                    "mode": "jepa_single_cube", "target_seed": target_seed, "model_seed": model_seed})
        self._emit({"type": "scene", "meta": {"mode": "jepa_single_cube", "target_seed": target_seed,
                                              "class_name": "standard", "color_name": "橙色"}})
        self._emit({"type": "recognition", "recognise": {"source": "state23", "note": "M2.12 用状态，不用视觉分类"}})
        self._emit({"type": "frame", "rgb": render_scene(sc.model, sc.data, 640, 480, LIVE_CAMERA)})
        while self._paused.is_set() and not self._stop.is_set():
            time.sleep(0.02)
        trace = []
        prev_ctrl = None; t_start = time.perf_counter()
        for t in range(90):
            if self._stop.is_set():
                self._finish(False, FailureCode.ABORTED, t, trace, "jepa_single_cube", target_seed, model_seed)
                return
            while self._paused.is_set() and not self._stop.is_set():
                time.sleep(0.02)
            t_dec = time.perf_counter()
            s = np.concatenate([sc.data.qpos, sc.data.qvel]).astype(np.float32)
            if self._manual:
                with self._lock:
                    action = list(self._manual_ctrl or sc.data.ctrl.tolist())
                info = {"chosen": "manual", "gate_choice": "manual", "best_sequence": [], "plan_ms": 0.0,
                        "source": "manual", "state_hash": f"{abs(hash(s.tobytes())):x}"}
                action_idx = -1
            else:
                # force_replan is naturally satisfied because we re-plan every decision; record it.
                if self._force_replan.is_set():
                    self._force_replan.clear(); self._emit({"type": "log", "message": "强制重新规划：下一步重新编码当前状态并展开 beam"})
                action_idx, info = ctrl.choose_action(s)
                action = ctrl.ctr[action_idx].astype(np.float32).copy()
            # optional speed limiting layer (default 1.0 = unchanged)
            if prev_ctrl is None:
                prev_ctrl = np.asarray(sc.data.ctrl, dtype=np.float32).copy()
            sc.data.ctrl[:] = prev_ctrl + self._speed_scale * (np.asarray(action, dtype=np.float32) - prev_ctrl)
            prev_ctrl = sc.data.ctrl.copy()
            for _ in range(25):
                mujoco.mj_step(sc.model, sc.data)
            ev = evaluate_success(sc.model, sc.data, sc.meta, cid)
            chosen = info.get("chosen", "?")
            stage = {"hover": "hover", "descend": "descend", "close": "close", "lift": "lift",
                     "manual": "manual"}.get(chosen, chosen)
            row = {**info, "decision": t + 1, "stage": stage,
                   "actual_gain_mm": ev["gain_m"] * 1000, "actual_xy_error_mm": ev["xy_error_m"] * 1000,
                   "actual_contacts": ev["contacts"], "speed_scale": self._speed_scale,
                   "vram_mb": cuda_mb()}
            trace.append(row); self._decision_times.append(float(info.get("plan_ms") or 0.0))
            self._emit({"type": "step", "trace": row})
            rgb = render_scene(sc.model, sc.data, 640, 480, LIVE_CAMERA)
            self._record_frame(rgb)
            self._emit({"type": "frame", "rgb": rgb})
            self._emit({"type": "status", "stage": stage, "message": f"决策 {t+1} · {chosen} · {info.get('plan_ms', 0):.1f}ms",
                        "decision": t + 1, "gain_mm": ev["gain_m"] * 1000, "contacts": ev["contacts"],
                        "vram_mb": cuda_mb(), "plan_ms": info.get("plan_ms", 0.0)})
            if ev["success"]:
                self._finish(True, FailureCode.OK, t + 1, trace, "jepa_single_cube", target_seed, model_seed,
                             extra={"final": ev, "wall_seconds": time.perf_counter() - t_start})
                return
            self._pace(t_dec, 0.05)
        self._finish(False, FailureCode.TIMEOUT, 90, trace, "jepa_single_cube", target_seed, model_seed,
                     extra={"final": evaluate_success(sc.model, sc.data, sc.meta, cid)})

    def _run_mvp(self, kw: dict) -> None:
        spec_idx = int(kw.get("spec_idx", 0)); scene_seed = int(kw.get("scene_seed", 50001))
        goal_class = kw.get("goal_class"); bin_name = kw.get("bin_name", "A")
        self._emit({"type": "status", "stage": "loading", "message": "加载六类视觉分类器（M2.25b）"})
        clf = VisualClassifier(kw.get("visual_ckpt") or DEFAULT_VISUAL_CKPT, device="cpu")
        sc = build_mvp_scene(spec_idx, scene_seed); self._last_scene = sc
        with self._lock:
            self._manual_ctrl = [float(v) for v in sc.data.ctrl]
        # perception: real object-centric 128x128 frame -> classifier
        img = render_perception(sc.model, sc.data)
        rec = clf.predict(img)
        self._emit({"type": "recognition", "recognise": rec})
        self._emit({"type": "status", "stage": "recognising", "message": f"识别: {rec['class_name']} {rec['confidence']*100:.1f}%",
                    "recognise": rec})
        actual = sc.meta["class_name"]
        # Verify instruction target vs actual object / classifier before moving
        if goal_class is not None and goal_class != actual:
            self._finish(False, FailureCode.NO_TARGET, 0, [], "mvp_random1", scene_seed, None,
                         reconcile=rec, extra={"message": f"指令目标 {goal_class} 与场景物体 {actual} 不匹配"})
            return
        if goal_class is not None and rec["class_name"] != goal_class:
            self._finish(False, FailureCode.MISCLASSIFIED, 0, [], "mvp_random1", scene_seed, None,
                         reconcile=rec, extra={"message": f"看错：指令 {goal_class}，分类器识别为 {rec['class_name']}"})
            return
        policy = MvpRulePolicy(sc.meta, bin_name=bin_name)
        cid = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self._emit({"type": "status", "stage": "ready", "message": f"MVP 实时：{actual} → {bin_name} 篮；视觉+规则，非JEPA",
                    "mode": "mvp_random1", "scene_seed": scene_seed})
        self._emit({"type": "scene", "meta": {"mode": "mvp_random1", "spec_idx": spec_idx, "scene_seed": scene_seed,
                                              "class_name": actual, "color_name": sc.meta.get("color_name", ""),
                                              "half": sc.meta.get("half"), "bin_name": bin_name}})
        rgb0 = render_scene(sc.model, sc.data, 640, 480, LIVE_CAMERA)
        self._record_frame(rgb0)
        self._emit({"type": "frame", "rgb": rgb0})
        if self._paused.is_set():
            self._emit({"type": "status", "stage": "ready_paused",
                        "message": "场景和识别已就绪，点击【开始/继续】让机械臂动起来"})
        while self._paused.is_set() and not self._stop.is_set():
            time.sleep(0.02)
        trace = []; prev_ctrl = None; t_start = time.perf_counter(); self._decision_times = []
        t = 0
        while t < policy.n_steps:
            if self._stop.is_set():
                self._finish(False, FailureCode.ABORTED, t, trace, "mvp_random1", scene_seed, reconcile=rec)
                return
            while self._paused.is_set() and not self._stop.is_set():
                time.sleep(0.02)
            t_dec = time.perf_counter()
            if self._manual:
                with self._lock:
                    action = list(self._manual_ctrl or sc.data.ctrl.tolist())
                stage = "manual"; action = np.asarray(action, dtype=np.float32)
                info = {"chosen": "manual", "source": "manual", "plan_ms": 0.0}
            else:
                if self._current_bin != policy.bin_name:
                    policy.set_bin(self._current_bin)
                a, stage = policy.step(sc.model, sc.data, t)
                action = np.asarray(a, dtype=np.float32)
                info = {"chosen": "scripted_teacher", "source": "scripted_teacher",
                        "plan_ms": 0.0, "stage": stage}
            if prev_ctrl is None:
                prev_ctrl = np.asarray(sc.data.ctrl, dtype=np.float32).copy()
            sc.data.ctrl[:] = prev_ctrl + self._speed_scale * (action - prev_ctrl)
            prev_ctrl = sc.data.ctrl.copy()
            for _ in range(25):
                mujoco.mj_step(sc.model, sc.data)
            if self._manual:
                # in manual mode, update physical readout but do not advance policy
                x, y, z, con, gain = policy._cube_state(sc.model, sc.data)
                chk = {"success": False, "failure_code": "", "stage": "manual", "gain_mm": gain, "contacts": con,
                       "bin_error_mm": None}
            else:
                chk = policy.check(sc.model, sc.data, t)
            row = {"decision": t + 1, "stage": stage, "source": info["source"], "chosen": info["chosen"],
                   "plan_ms": 0.0, "actual_gain_mm": chk.get("gain_mm"), "actual_contacts": chk.get("contacts"),
                   "bin_error_mm": chk.get("bin_error_mm"), "success": chk.get("success", False),
                   "failure_code": chk.get("failure_code", ""), "speed_scale": self._speed_scale,
                   "vram_mb": cuda_mb()}
            trace.append(row); self._emit({"type": "step", "trace": row})
            rgb = render_scene(sc.model, sc.data, 640, 480, LIVE_CAMERA); self._record_frame(rgb)
            self._emit({"type": "frame", "rgb": rgb})
            self._emit({"type": "status", "stage": stage, "message": f"决策 {t+1} · {stage} · {chk.get('failure_code','')}",
                        "decision": t + 1, "gain_mm": chk.get("gain_mm"), "contacts": chk.get("contacts"),
                        "vram_mb": cuda_mb(), "plan_ms": 0.0})
            if not self._manual and chk.get("failure_code"):
                fc = FailureCode(chk["failure_code"])
                self._finish(fc == FailureCode.OK, fc, t + 1, trace, "mvp_random1", scene_seed, reconcile=rec,
                             extra={"final": chk, "bin": policy.bin_name, "wall_seconds": time.perf_counter() - t_start})
                return
            if not self._manual:
                t += 1
            self._pace(t_dec, 0.05)
        self._finish(False, FailureCode.TIMEOUT, policy.n_steps, trace, "mvp_random1", scene_seed, reconcile=rec)

    def _finish(self, success: bool, code: FailureCode, decisions: int, trace: list, mode: str, seed: int,
                model_seed: int | None = None, reconcile: dict | None = None, extra: dict | None = None) -> None:
        dts = [t for t in self._decision_times if t > 0]
        rec_path = self._save_recording(f"{mode}_{seed}")
        result = {
            "run_id": datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{mode}",
            "mode": mode, "seed": seed, "success": bool(success), "failure_code": code.value,
            "decisions": int(decisions), "planning_ms_mean": (float(np.mean(dts)) if dts else None),
            "planning_ms_p95": (float(np.percentile(dts, 95)) if dts else None),
            "vram_mb": cuda_mb(), "trace": trace, "recording": rec_path,
            "recognise": reconcile or {}, "extra": extra or {},
        }
        self._last_result = result
        outdir = ROOT / "reports" / "studio_live_results"; outdir.mkdir(parents=True, exist_ok=True)
        out = outdir / f"{result['run_id']}.json"
        try: out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception: pass
        result["result_path"] = str(out)
        self._emit({"type": "result", "result": result})
        self._emit({"type": "status", "stage": "success" if success else "failed",
                    "message": ("成功" if success else f"失败: {code.value}") + f" · {decisions} 决策"})


def cuda_mb() -> float:
    try:
        if torch.cuda.is_available():
            return float(torch.cuda.memory_allocated() / (1024 * 1024))
    except Exception:
        pass
    return 0.0
