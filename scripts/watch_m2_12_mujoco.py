"""Open the REAL MuJoCo desktop viewer and replay the recorded M2.12 beam-MPC
action sequence from home, in real time, looping. This is a replay of an
already-measured run (not a new experiment, not re-planning).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import time
from ctypes import wintypes
from pathlib import Path

import mujoco
from mujoco import viewer

from experiments.m2_sim.grasp_baseline import FINGER_OPEN, LIFT_HIGH, _finger_cube_contacts, _set_arm_pose, build_grasp_xml
from experiments.m2_sim.plan_m2_3 import DECISION_STEPS, candidate_controls
from experiments.m2_sim.reach_baseline import ROOT


def _own_mujoco_windows():
    user32 = ctypes.windll.user32
    found = []
    CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) != __import__("os").getpid():
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value
        if "MuJoCo" in title or "AGENT_LIVE_DSH" in title:
            found.append((int(hwnd), title))
        return True

    user32.EnumWindows(CB(cb), 0)
    return found


def _set_title(prefix: str):
    user32 = ctypes.windll.user32
    for hwnd, _ in _own_mujoco_windows():
        user32.SetWindowTextW(hwnd, prefix)


def _place_own_window(x: int, y: int, width: int, height: int):
    """Move our own MuJoCo window via Win32 from inside the owning process."""
    user32 = ctypes.windll.user32
    for hwnd, _ in _own_mujoco_windows():
        user32.SetWindowPos(hwnd, 0, x, y, width, height, 0x0004 | 0x0040 | 0x0010)  # no zorder, show, activate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", type=Path, default=ROOT / "reports/m2_12_beam_mpc_heldout_results.json")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--speed", type=float, default=0.45, help="0.45 = slow, easy to see the arm")
    ap.add_argument("--loops", type=int, default=0, help="0 means loop until window closed")
    args = ap.parse_args()
    payload = json.loads(args.result.read_text(encoding="utf-8")); run = payload["results"][args.index]
    sequence = [x["chosen"] for x in run["trace"]]
    target_seed = int(run["target_seed"]); model_seed = int(run["policy_seed"])
    xml, meta = build_grasp_xml(target_seed); model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
    ctrls = candidate_controls(*meta["ik_q_rad"]); names = ["hover", "descend", "close", "lift"]; action_index = {n: i for i, n in enumerate(names)}
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    print(f"REAL MuJoCo replay: M2.12 beam MPC | policy_seed={model_seed} target={target_seed} decisions={len(sequence)} | recorded run success={run['success']} final_gain={run['final']['cube_z_gain_m']*100:.2f}cm contacts={run['final']['finger_cube_contacts']} | speed={args.speed}", flush=True)
    print("REPLAY ONLY: these are the action choices saved in reports/m2_12_beam_mpc_heldout_results.json; physics is newly stepped in MuJoCo and the viewer refreshes in real time.", flush=True)
    loop = 0
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as handle:
        time.sleep(0.4); _set_title("AGENT_LIVE_DSH - real MuJoCo M2.12 beam MPC replay"); time.sleep(0.2)
        _place_own_window(1530, 0, 1030, 1000)
        while handle.is_running():
            loop += 1; mujoco.mj_resetData(model, data); _set_arm_pose(model, data, 0.25, -0.9, LIFT_HIGH, FINGER_OPEN); mujoco.mj_forward(model, data)
            z0 = float(data.xpos[cid][2]); wall_start = time.perf_counter(); steps_done = 0
            for di, action in enumerate(sequence):
                data.ctrl[:] = ctrls[action_index[action]]
                for _ in range(DECISION_STEPS):
                    if not handle.is_running(): break
                    mujoco.mj_step(model, data); steps_done += 1; handle.sync()
                    target_wall = steps_done * 0.002 / args.speed
                    delay = target_wall - (time.perf_counter() - wall_start)
                    if delay > 0: time.sleep(min(delay, 0.03))
                if not handle.is_running(): break
                _set_title(f"AGENT_LIVE_DSH - M2.12 beam MPC | t={di+1}/{len(sequence)} action={action} | gain={(data.xpos[cid][2]-z0)*100:+.2f}cm")
                time.sleep(0.035)
            if handle.is_running():
                gain = float(data.xpos[cid][2]) - z0; cc = _finger_cube_contacts(model, data)
                print(f"loop {loop}: replay end: gain={gain*100:+.2f}cm contacts={cc} sim_steps={steps_done} wall={time.perf_counter()-wall_start:.2f}s", flush=True)
                _set_title(f"AGENT_LIVE_DSH - M2.12 replay done | gain={gain*100:+.2f}cm contacts={cc} | looping")
                end = time.perf_counter() + 1.2
                while handle.is_running() and time.perf_counter() < end: handle.sync(); time.sleep(0.02)
            if args.loops and loop >= args.loops: break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
