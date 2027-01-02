"""Focused smoke tests for the interactive studio software (run: python -m unittest experiments.studio.test_studio -v)."""
from __future__ import annotations

import unittest

import mujoco
import numpy as np
import torch

from experiments.m2_sim.reach_baseline import ROOT
from .commands import build_structured_goal, parse_instruction
from .jepa_live import M212LiveController, evaluate_success
from .mvp_policy import MvpRulePolicy
from .perception import VisualClassifier
from .scenes import build_jepa_scene, build_mvp_scene, render_perception, render_scene
from .eval_worker import run_mvp_eval
from . import monitor
from .m249_live import M249LiveController, NAMES as M249_NAMES
from .m253_live import M253LiveController, M254LiveController, NAMES as M253_NAMES


class StudioSmokeTests(unittest.TestCase):
    def test_text_and_structured_goal(self):
        g = parse_instruction("把红色方块放进B篮，速度0.05", default_bin="A")
        self.assertEqual(g.target_class, "tall_medium")
        self.assertEqual(g.destination_bin, "B")
        self.assertAlmostEqual(g.speed_limit_mps or 0, 0.05)
        self.assertAlmostEqual(g.speed_scale, 0.2, places=3)  # clipped to >=0.2
        s = build_structured_goal(target_class="standard", destination_bin="C", speed_scale=0.5, priority=2)
        self.assertEqual(s.destination_bin, "C"); self.assertEqual(s.priority, 2)
        with self.assertRaises(ValueError):
            parse_instruction("把红色方块放进Q篮")

    def test_mvp_scene_render_and_classifier(self):
        sc = build_mvp_scene(0, 50001)
        self.assertEqual(sc.meta["class_name"], "standard")
        rgb = render_scene(sc.model, sc.data, 640, 480)
        self.assertEqual(rgb.shape, (480, 640, 3)); self.assertEqual(rgb.dtype, np.uint8)
        ckpt = ROOT / "experiments/m2_sim/runs/train_visual/best.pt"
        if not ckpt.exists():
            self.skipTest("run train_worker visual first")
        rec = VisualClassifier(ckpt, device="cpu").predict(render_perception(sc.model, sc.data))
        self.assertEqual(rec["class_name"], "standard")
        self.assertGreater(rec["confidence"], 0.9)

    def test_scripted_mvp_one_episode_success(self):
        sc = build_mvp_scene(0, 50001); pol = MvpRulePolicy(sc.meta, "A"); chk = None
        for t in range(pol.n_steps):
            a, stage = pol.step(sc.model, sc.data, t); sc.data.ctrl[:] = a
            for _ in range(25): mujoco.mj_step(sc.model, sc.data)
            chk = pol.check(sc.model, sc.data, t)
            if pol.failure is not None: break
        self.assertTrue(chk and chk["success"], chk)
        self.assertEqual(chk["failure_code"], "OK")

    def test_true_jepa_online_controller_single_episode(self):
        sc = build_jepa_scene(0); ctrl = M212LiveController(model_seed=0, device="cpu"); ctrl.set_target(sc.meta)
        cid = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        info = None; ev = None
        for t in range(90):
            s = np.concatenate([sc.data.qpos, sc.data.qvel]).astype(np.float32)
            act, info = ctrl.choose_action(s)
            self.assertTrue(0 <= act < 4)
            self.assertEqual(len(info["best_sequence"]), ctrl.horizon)
            self.assertGreater(info["plan_ms"], 0.0)
            sc.data.ctrl[:] = ctrl.ctr[act]
            for _ in range(25): mujoco.mj_step(sc.model, sc.data)
            ev = evaluate_success(sc.model, sc.data, sc.meta, cid)
            if ev["success"]: break
        self.assertTrue(ev and ev["success"], ev)

    def test_mvp_eval_scripted_short(self):
        # 2 fresh seeds only; full N=12 is run separately in the report.
        res = run_mvp_eval(n=2, mode="scripted", seed_start=50001, write=False)
        self.assertEqual(res["n_success"], 2, res)

    def test_m254_expert_dagger_bc_free_layout_E_target0(self):
        """M2.54 M2.49-expert DAgger GRU (no BC at planning) reproduces 59-step E/target0."""
        from .scenes import build_nine_scene
        from scripts.lift_nine_same_scene import contacts_to_grid
        import mujoco
        sc = build_nine_scene("E"); ctrl = M254LiveController(model_seed=0, device="cuda" if torch.cuda.is_available() else "cpu")
        ctrl.set_target(sc.meta, 0); cid = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, "grid_0"); z0 = float(sc.data.xpos[cid][2])
        ok = False
        for t in range(90):
            s = np.concatenate([sc.data.qpos, sc.data.qvel]).astype(np.float32)
            act, info = ctrl.choose_action(s)
            self.assertFalse(info["bc_loaded_at_planning"]); self.assertEqual(info["source"], "jepa_m254_beam")
            sc.data.ctrl[:] = ctrl.cs[M253_NAMES[act]]
            for _ in range(25): mujoco.mj_step(sc.model, sc.data)
            mujoco.mj_forward(sc.model, sc.data)
            gain = (float(sc.data.xpos[cid][2]) - z0) * 1000; con = contacts_to_grid(sc.model, sc.data, 0)
            if t > 5 and gain >= 80 and con >= 1: ok = True; break
        self.assertTrue(ok, f"gain={gain:.1f} contacts={con}"); self.assertEqual(t + 1, 59)

    def test_live_monitor_loaders_and_assets(self):
        # Old webpage milestones + newest execution entry (must sort by #, not file order)
        proj = monitor.load_project_progress()
        self.assertGreaterEqual(len(proj["entries"]), 20)
        self.assertTrue(proj["latest_log"])
        nums = [int(r["num"].lstrip("#")) for r in proj["latest_log"]]
        self.assertEqual(nums, sorted(nums, reverse=True))
        self.assertGreaterEqual(nums[0], 86)
        # Training supervision reads real metrics from train_visual
        run = monitor.load_training_run(monitor.RUNS / "train_visual")
        self.assertTrue(run["exists"])
        self.assertEqual(len(run["metrics"]), 40)
        self.assertEqual(run["task"], "visual")
        self.assertGreaterEqual(run["best_metric"]["val_acc"], 0.99)
        self.assertTrue((monitor.RUNS / "train_visual" / "best.pt").exists())
        # Icon + shortcut builder exist
        self.assertTrue((ROOT / "assets/jepa_grasp_icon.ico").exists())
        self.assertTrue((ROOT / "assets/jepa_grasp_icon.png").exists())
        self.assertTrue((ROOT / "scripts/create_studio_shortcut.ps1").exists())

    def test_m249_live_controller_layout_E_target0(self):
        """M2.49 top-2 trust-region true-JEPA live controller reproduces one target."""
        from .scenes import build_nine_scene
        from scripts.lift_nine_same_scene import contacts_to_grid
        import mujoco, time
        sc = build_nine_scene("E"); ctrl = M249LiveController(model_seed=0, device="cuda" if torch.cuda.is_available() else "cpu")
        ctrl.set_target(sc.meta, 0); cid = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, "grid_0"); z0 = float(sc.data.xpos[cid][2])
        ok = False; info = None
        for t in range(90):
            s = np.concatenate([sc.data.qpos, sc.data.qvel]).astype(np.float32)
            act, info = ctrl.choose_action(s)
            self.assertGreater(info["plan_ms"], 0.0)
            sc.data.ctrl[:] = ctrl.cs[M249_NAMES[act]]
            for _ in range(25): mujoco.mj_step(sc.model, sc.data)
            mujoco.mj_forward(sc.model, sc.data)
            gain = (float(sc.data.xpos[cid][2]) - z0) * 1000; con = contacts_to_grid(sc.model, sc.data, 0)
            if t > 5 and gain >= 80 and con >= 1: ok = True; break
        self.assertTrue(ok, f"gain={gain:.1f} contacts={con}")

    def test_m253_dagger_bc_free_layout_E_target0(self):
        """M2.53 DAgger GRU planner (no BC loaded at planning) reproduces 62-step E/target0."""
        from .scenes import build_nine_scene
        from scripts.lift_nine_same_scene import contacts_to_grid
        import mujoco
        sc = build_nine_scene("E"); ctrl = M253LiveController(model_seed=0, round_no=1, device="cuda" if torch.cuda.is_available() else "cpu")
        ctrl.set_target(sc.meta, 0); cid = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, "grid_0"); z0 = float(sc.data.xpos[cid][2])
        ok = False
        for t in range(90):
            s = np.concatenate([sc.data.qpos, sc.data.qvel]).astype(np.float32)
            act, info = ctrl.choose_action(s)
            self.assertFalse(info["bc_loaded_at_planning"])
            self.assertEqual(len(info["candidates"]), 2)
            sc.data.ctrl[:] = ctrl.cs[M253_NAMES[act]]
            for _ in range(25): mujoco.mj_step(sc.model, sc.data)
            mujoco.mj_forward(sc.model, sc.data)
            gain = (float(sc.data.xpos[cid][2]) - z0) * 1000; con = contacts_to_grid(sc.model, sc.data, 0)
            if t > 5 and gain >= 80 and con >= 1: ok = True; break
        self.assertTrue(ok, f"gain={gain:.1f} contacts={con}")
        self.assertEqual(t + 1, 62)


if __name__ == "__main__":
    unittest.main(verbosity=2)
