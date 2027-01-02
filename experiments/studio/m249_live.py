"""M2.49 top-2 trust-region latent-beam planner, exposed as a live single-step controller.

Faithful extraction of experiments/m2_sim/plan_m2_47_latent_beam.py with:
  --value-type readiness --bc-topk 2 --horizon 3 --beam 8 --lam-v 1.0
on layouts A–E, seed-specific checkpoints. Nine same-size cubes, goal xy given,
state 127-D, low-level IK/close executor hand-coded (same as M2.41–M2.49).

Not pure JEPA: first-step candidates are restricted to M2.41 BC top-2; future
prior is M2.47 latent action prior; value is M2.47 readiness head.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.m2_sim.m2_41_layouts import LAYOUTS
from experiments.m2_sim.plan_m2_3 import candidate_controls  # noqa: F401  (same action set as teacher)
from scripts.lift_nine_same_scene import controls
from experiments.m2_sim.train_m2_12_latent_action import LatentActionPriorNet
from experiments.m2_sim.train_m2_41_multilayout_policy import GoalXYGRU
from experiments.m2_sim.train_m2_45_multilayout_jepa import Encoder, Predictor
from experiments.m2_sim.train_m2_47_latent_prior_value import ProgressValue
from experiments.m2_sim.reach_baseline import ROOT

NAMES = ["approach", "descend", "close", "lift"]


class M249LiveController:
    source = "jepa_m249_beam"

    def __init__(self, model_seed: int = 0, device: str | None = None,
                 horizon: int = 3, beam: int = 8, lam_v: float = 1.0, bc_topk: int = 2):
        self.model_seed = int(model_seed); self.horizon = int(horizon); self.beam = int(beam)
        self.lam_v = float(lam_v); self.bc_topk = int(bc_topk)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        runs = ROOT / "experiments/m2_sim/runs"
        wck = torch.load(runs / f"m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        cfg = wck["config"]
        self.enc = Encoder(127, cfg["hidden"], cfg["latent_dim"]).to(self.device)
        self.enc.load_state_dict(wck["encoder"]); self.enc.eval()
        self.pred = Predictor(cfg["latent_dim"], 5, cfg["hidden"]).to(self.device)
        self.pred.load_state_dict(wck["predictor"]); self.pred.eval()
        self.sm = torch.tensor(wck["sm"]).float().to(self.device)
        self.ss = torch.tensor(wck["ss"]).float().to(self.device)
        self.am = torch.tensor(wck["am"]).float().to(self.device)
        self.ast = torch.tensor(wck["ast"]).float().to(self.device)
        self.latent_dim = int(cfg["latent_dim"])
        pck = torch.load(runs / f"m2_47_latent_prior_value/m2_47_latent_prior_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        self.prior = LatentActionPriorNet(32, 64, 4).to(self.device); self.prior.load_state_dict(pck["state_dict"]); self.prior.eval()
        vck = torch.load(runs / f"m2_47_latent_prior_value/m2_47_readiness_value_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        self.val = ProgressValue(32, 128).to(self.device); self.val.load_state_dict(vck["state_dict"]); self.val.eval()
        self.gm = torch.tensor(vck["gm"]).float().to(self.device); self.gs = torch.tensor(vck["gs"]).float().to(self.device)
        bck = torch.load(runs / f"m2_41_multilayout_policy/m2_41_multilayout_policy_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        self.bc = GoalXYGRU(129, 64).to(self.device); self.bc.load_state_dict(bck["policy"]); self.bc.eval()
        self.bsm = torch.tensor(bck["sm"]).float().to(self.device); self.bss = torch.tensor(bck["ss"]).float().to(self.device)
        self.bgm = torch.tensor(bck["gm"]).float().to(self.device); self.bgs = torch.tensor(bck["gs"]).float().to(self.device)
        self.goal = None; self.cs = None; self.actions_all = None; self.bc_hidden = None
        self.target_idx = 0

    def set_target(self, meta: dict, target_idx: int) -> None:
        self.target_idx = int(target_idx)
        t = meta["targets"][self.target_idx]
        self.goal = np.array(t[:2], dtype=np.float32)
        self.cs = controls(t)
        acts_np = np.asarray([(np.asarray(self.cs[n], dtype=np.float32) - self.am.detach().cpu().numpy()) /
                              self.ast.detach().cpu().numpy() for n in NAMES], dtype=np.float32)
        self.actions_all = torch.tensor(acts_np, dtype=torch.float32, device=self.device)
        self.bc_hidden = None

    def reset_history(self) -> None:
        """After manual intervention, forget stale BC recurrent state."""
        self.bc_hidden = None

    @torch.inference_mode()
    def choose_action(self, state: np.ndarray) -> tuple[int, dict]:
        t0 = time.perf_counter()
        s_raw = torch.tensor(np.asarray(state, dtype=np.float32)).to(self.device)
        s_n = (s_raw - self.sm) / self.ss
        z0 = self.enc(s_n[None])[0]
        goal = torch.tensor(self.goal, dtype=torch.float32, device=self.device)
        bcin = torch.cat([(s_raw - self.bsm) / self.bss, (goal - self.bgm) / self.bgs]).float()[None, None, :]
        bc_logits, self.bc_hidden = self.bc(bcin, self.bc_hidden)
        bc_logp = F.log_softmax(bc_logits[0, 0], dim=-1)
        g = ((goal - self.gm) / self.gs)[None]
        kc = min(self.bc_topk, 4)
        cand = torch.topk(bc_logp, kc).indices.tolist()
        acts = self.actions_all[cand]
        bc_cand_lp = bc_logp[cand]
        beams = [(z0, [], 0.0)]
        for depth in range(self.horizon):
            B = len(beams)
            zs = torch.stack([b[0] for b in beams])
            pr = F.log_softmax(self.prior(zs), dim=-1)
            zin = zs.repeat_interleave(kc, 0)
            ain = acts.repeat(B, 1)
            zn = self.pred(zin, ain).view(B, kc, self.latent_dim)
            vv = self.val(zn.reshape(-1, self.latent_dim), g.expand(B * kc, 2)).view(B, kc)
            vv = torch.sigmoid(vv)
            prior_lp = bc_cand_lp[None, :].expand(B, kc) if depth == 0 else pr[:, cand]
            sc = torch.tensor([b[2] for b in beams], dtype=torch.float32, device=self.device)[:, None] + prior_lp + self.lam_v * vv
            tot = sc.reshape(-1)
            k = min(self.beam, len(tot))
            topv, topi = torch.topk(tot, k)
            nb = []
            for vl, ii in zip(topv.tolist(), topi.tolist()):
                bi, ci = divmod(ii, kc)
                a = cand[ci]
                nb.append((zn[bi, ci].detach(), beams[bi][1] + [a], float(vl)))
            beams = nb
        best = beams[0]
        chosen = int(best[1][0])
        bc_choice = int(bc_logp.argmax())
        plan_ms = (time.perf_counter() - t0) * 1000.0
        info = {
            "source": "jepa_m249_beam", "chosen": NAMES[chosen], "chosen_idx": chosen,
            "bc_choice": NAMES[bc_choice], "bc_choice_idx": bc_choice,
            "bc_candidates": [NAMES[i] for i in cand],
            "changed_from_bc": bool(chosen != bc_choice),
            "best_sequence": [NAMES[a] for a in best[1]], "best_sequence_score": float(best[2]),
            "plan_ms": plan_ms, "z": [float(v) for v in z0.detach().cpu().tolist()],
            "model_seed": self.model_seed, "layout": None, "target_idx": self.target_idx,
        }
        return chosen, info
