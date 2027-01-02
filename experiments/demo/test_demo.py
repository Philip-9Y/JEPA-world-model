"""Focused smoke tests for the interactive demo (run: python -m unittest experiments.demo.test_demo -v)."""
from __future__ import annotations

import unittest

import mujoco
import numpy as np

from experiments.m2_sim.reach_baseline import ROOT
from .commands import build_structured_goal, parse_instruction
from .jepa_live import M212LiveController, evaluate_success
from .mvp_policy import MvpRulePolicy
from .perception import VisualClassifier
from .scenes import build_jepa_scene, build_mvp_scene, render_perception, render_scene
from .eval_worker import run_mvp_eval


class DemoSmokeTests(unittest.TestCase):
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
        ckpt = ROOT / "experiments/m2_sim/runs/demo_train_visual/best.pt"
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
