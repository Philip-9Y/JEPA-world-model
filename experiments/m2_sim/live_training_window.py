"""Optional real MuJoCo desktop window shown while a model trains.

The window replays an actually recorded M2.2a training trajectory in the real
MuJoCo viewer and overlays the live training epoch/loss. The arm motion is a
replay of saved simulator states used for training -- NOT the model controlling
the robot during gradient descent. This distinction is written in the overlay.

Can be used as:
    with TrainingLiveWindow(raw, replay_seed=1000, linger_seconds=10) as w:
        w.update(epoch=1, total_epochs=200, loss=0.5)
"""

from __future__ import annotations

import threading
import time

import mujoco
from mujoco import viewer
import numpy as np

from .grasp_baseline import (
    CAM_AZIMUTH,
    CAM_DISTANCE,
    CAM_ELEVATION,
    CAM_LOOKAT,
    build_grasp_xml,
)


class TrainingLiveWindow:
    def __init__(self, raw: np.lib.npyio.NpzFile, replay_seed: int = 1000, linger_seconds: float = 10.0, frame_interval: float = 0.045, title: str = "M2.4 training live"):
        seeds = np.asarray(raw["seeds"])
        matches = np.nonzero(seeds == replay_seed)[0]
        if len(matches) == 0:
            raise ValueError(f"replay_seed {replay_seed} not in dataset")
        self._obs = np.asarray(raw["obs"][int(matches[0])], dtype=np.float64).copy()
        self.replay_seed = int(replay_seed)
        self.linger_seconds = float(linger_seconds)
        self.frame_interval = float(frame_interval)
        self.title = title
        self._lock = threading.Lock()
        self._status = {"epoch": 0, "total_epochs": 0, "loss": float("nan"), "val_acc": None, "model_seed": None, "phase": "starting"}
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._ready = threading.Event()
        self._closed = threading.Event()
        self.error: Exception | None = None
        self.started = False
        self._thread: threading.Thread | None = None

    def update(self, *, epoch: int, total_epochs: int, loss: float, val_acc: float | None = None, model_seed: int | None = None, phase: str = "training") -> None:
        with self._lock:
            self._status.update({"epoch": int(epoch), "total_epochs": int(total_epochs), "loss": float(loss), "val_acc": None if val_acc is None else float(val_acc), "model_seed": model_seed, "phase": phase})

    def finish_training(self) -> None:
        self._finished.set()
        with self._lock:
            self._status["phase"] = "training done"

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        self._thread = threading.Thread(target=self._run, name="jepa-training-live-window", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=12.0):
            raise RuntimeError(f"MuJoCo live window did not become ready; error={self.error!r}")
        if self.error is not None:
            raise self.error

    def _run(self) -> None:
        try:
            xml, _meta = build_grasp_xml(self.replay_seed)
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            xml_view = viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
            with xml_view as handle:
                handle.cam.lookat[:] = CAM_LOOKAT
                handle.cam.distance = CAM_DISTANCE
                handle.cam.azimuth = CAM_AZIMUTH
                handle.cam.elevation = CAM_ELEVATION
                self._ready.set()
                print(f"[live-window] opened MuJoCo viewer; replay seed={self.replay_seed}, frames={len(self._obs)}", flush=True)
                frame = 0
                while handle.is_running() and not self._stop.is_set():
                    # The first loop plays while training; after training ends we keep
                    # showing the last status for linger_seconds (0 => until closed).
                    if self._finished.is_set() and self.linger_seconds > 0:
                        # break handled below with a deadline, not here
                        pass
                    with self._lock:
                        st = dict(self._status)
                    if self._finished.is_set():
                        if not hasattr(self, "_done_since"):
                            self._done_since = time.monotonic()
                        elif self.linger_seconds > 0 and time.monotonic() - self._done_since >= self.linger_seconds:
                            break
                    with handle.lock():
                        data.qpos[:] = self._obs[frame, :12]
                        data.qvel[:] = self._obs[frame, 12:]
                        mujoco.mj_forward(model, data)
                        acc = "--" if st["val_acc"] is None else f"{st['val_acc'] * 100:.1f}%"
                        handle.set_texts([
                            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             f"TRAINING LIVE  EPOCH {st['epoch']}/{st['total_epochs']}  seed {st['model_seed']}",
                             f"loss {st['loss']:.4f}  val_acc {acc}"),
                            (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                             f"REAL DATA REPLAY seed {self.replay_seed} (recorded training trajectory)",
                             "NOT model-controlled during gradient descent"),
                        ])
                        handle.sync()
                    frame = (frame + 1) % len(self._obs)
                    time.sleep(self.frame_interval)
            print("[live-window] MuJoCo viewer closed", flush=True)
        except Exception as e:  # surface init errors in start() if before ready
            self.error = e
            print(f"[live-window] ERROR: {type(e).__name__}: {e}", flush=True)
            self._ready.set()
        finally:
            self._closed.set()

    def wait_closed(self, timeout: float | None = None) -> bool:
        return self._closed.wait(timeout=timeout)

    def close(self) -> None:
        self._stop.set()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.finish_training()
        if self.linger_seconds > 0:
            self.wait_closed(timeout=self.linger_seconds + 1.0)
        else:
            # Wait for the user to close the window; training is done but viewer stays useful.
            self.wait_closed()
