"""M2.49 top-2 trust-region multi-object JEPA live controller.

Reusable online core for the studio: each choose_action(state) call takes the current
real 127-D same-scene state, runs a fresh M2.46 latent beam search restricted to the
M2.41 BC top-2 candidate skills, and returns one action. No episode loop, no saved
actions, no replay.

This is NOT pure JEPA: first-step prior = M2.41 BC, future prior = M2.47 latent prior,
value = M2.47 readiness head; low-level IK/gripper executor stays hand-coded.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.m2_sim.m2_41_layouts import LAYOUTS
from experiments.m2_sim.plan_m2_3 import ACTION_NAMES as SINGLE_NAMES  # noqa: F401 (compat import)
from experiments.m2_sim.reach_baseline import ROOT
from experiments.m2_sim.train_m2_12_latent_action import LatentActionPriorNet
from experiments.m2_sim.train_m2_41_multilayout_policy import GoalXYGRU
from experiments.m2_sim.train_m2_45_multilayout_jepa import Encoder, Predictor
from experiments.m2_sim.train_m2_47_latent_prior_value import ProgressValue

MULTI_NAMES = ["approach", "descend", "close", "lift"]


class M249LiveController:
    """Fresh per-decision M2.49 top-2 latent-beam planner for the nine-object scene."""

    source = "jepa_multi_beam"

    def __init__(self, model_seed: int = 0, device: str | None = None, horizon: int = 3,
                 beam: int = 8, bc_topk: int = 2, lam_v: float = 1.0):
        self.model_seed = int(model_seed)
        self.horizon = int(horizon)
        self.beam = int(beam)
        self.bc_topk = int(bc_topk)
        self.lam_v = float(lam_v)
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
        pck = torch.load(runs / f"m2_47_latent_prior_value/m2_47_latent_prior_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        self.prior = LatentActionPriorNet(32, 64, 4).to(self.device)
        self.prior.load_state_dict(pck["state_dict"]); self.prior.eval()
        vck = torch.load(runs / f"m2_47_latent_prior_value/m2_47_readiness_value_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        self.val = ProgressValue(32, 128).to(self.device)
        self.val.load_state_dict(vck["state_dict"]); self.val.eval()
        self.vgm = torch.tensor(vck["gm"]).float().to(self.device)
        self.vgs = torch.tensor(vck["gs"]).float().to(self.device)
        bck = torch.load(runs / f"m2_41_multilayout_policy/m2_41_multilayout_policy_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        self.bc = GoalXYGRU(129, 64).to(self.device)
        self.bc.load_state_dict(bck["policy"]); self.bc.eval()
        self.bsm = torch.tensor(bck["sm"]).float().to(self.device)
        self.bss = torch.tensor(bck["ss"]).float().to(self.device)
        self.bgm = torch.tensor(bck["gm"]).float().to(self.device)
        self.bgs = torch.tensor(bck["gs"]).float().to(self.device)
        self.ctr = None
        self.target_xy = None
        self.bc_hidden = None
        self.acts_norm = None
        self.last_info: dict | None = None

    def set_target(self, target_xy, controls: dict) -> None:
        """target_xy: (x,y) of the target object; controls: dict from scripts.lift_nine_same_scene."""
        self.target_xy = np.asarray(target_xy, dtype=np.float64)
        self.ctr = {k: np.asarray(v, dtype=np.float32) for k, v in controls.items()}
        self.acts_norm = torch.tensor([(self.ctr[n] - self.am.cpu().numpy()) / self.ast.cpu().numpy() for n in MULTI_NAMES],
                                      dtype=torch.float32, device=self.device)
        self.reset_episode()

    def reset_episode(self) -> None:
        self.bc_hidden = None
        self.last_info = None

    @torch.inference_mode()
    def choose_action(self, state: np.ndarray) -> tuple[int, dict]:
        """One fresh planning call on the current real 127-D state. No saved actions."""
        if self.ctr is None or self.acts_norm is None or self.target_xy is None:
            raise RuntimeError("set_target(target_xy, controls) must be called before choose_action")
        t0 = time.perf_counter()
        s = np.asarray(state, dtype=np.float32)
        st = torch.from_numpy(s).to(self.device)
        s_n = (st - self.sm) / self.ss
        z0 = self.enc(s_n[None])[0]
        bcin = torch.cat([(st - self.bsm) / self.bss,
                          (torch.tensor(self.target_xy, dtype=torch.float32, device=self.device) - self.bgm) / self.bgs])[None, None, :]
        bc_logits, self.bc_hidden = self.bc(bcin, self.bc_hidden)
        bc_logp = F.log_softmax(bc_logits[0, 0], dim=-1)
        kc = max(1, min(self.bc_topk, 4))
        cand = torch.topk(bc_logp, kc).indices.tolist()
        acts = self.acts_norm[cand]
        bc_cand_lp = bc_logp[cand]
        goal = ((torch.tensor(self.target_xy, dtype=torch.float32, device=self.device) - self.vgm) / self.vgs)[None]
        beams = [(z0, [], 0.0)]
        for depth in range(self.horizon):
            B = len(beams)
            zs = torch.stack([b[0] for b in beams])
            pr = F.log_softmax(self.prior(zs), dim=-1)
            zin = zs.repeat_interleave(kc, 0)
            ain = acts.repeat(B, 1)
            zn = self.pred(zin, ain).view(B, kc, 32)
            vv = torch.sigmoid(self.val(zn.reshape(-1, 32), goal.expand(B * kc, 2))).view(B, kc)
            prior_lp = bc_cand_lp[None, :].expand(B, kc) if depth == 0 else pr[:, cand]
            sc = torch.tensor([b[2] for b in beams], dtype=torch.float32, device=self.device)[:, None] + prior_lp + self.lam_v * vv
            tot = sc.reshape(-1)
            k = min(self.beam, len(tot))
            topv, topi = torch.topk(tot, k)
            nb = []
            for vl, ii in zip(topv.tolist(), topi.tolist()):
                bi, ci = divmod(ii, kc)
                nb.append((zn[bi, ci].detach(), beams[bi][1] + [cand[ci]], float(vl)))
            beams = nb
        best = beams[0]
        chosen = int(best[1][0])
        bc_choice = int(bc_logp.argmax())
        plan_ms = (time.perf_counter() - t0) * 1000.0
        info = {
            "source": "jepa_multi_beam",
            "chosen": MULTI_NAMES[chosen],
            "bc_choice": MULTI_NAMES[bc_choice],
            "changed_from_bc": bool(chosen != bc_choice),
            "candidate_skills": [MULTI_NAMES[i] for i in cand],
            "best_sequence": [MULTI_NAMES[a] for a in best[1]],
            "best_sequence_score": float(best[2]),
            "plan_ms": plan_ms,
            "bc_topk": kc,
            "horizon": self.horizon,
            "beam": self.beam,
            "z": [float(v) for v in z0.detach().cpu().tolist()],
        }
        self.last_info = info
        return chosen, info


def evaluate_success_multi(model, data, obj_id: int, target_xy, z0: float) -> dict:
    """Success criterion matching M2.41/M2.49: gain>=5cm and >=1 finger contact."""
    from scripts.lift_nine_same_scene import contacts_to_grid
    cid = int(__import__("mujoco").mj_name2id(model, __import__("mujoco").mjtObj.mjOBJ_BODY, f"grid_{obj_id}"))
    gain = float(data.xpos[cid][2]) - float(z0)
    xy = float(np.linalg.norm(np.asarray(data.xpos[cid][:2]) - np.asarray(target_xy, dtype=np.float64)))
    con = int(contacts_to_grid(model, data, obj_id))
    return {"success": bool(gain >= 0.05 and con >= 1), "gain_m": gain, "xy_error_m": xy, "contacts": con}
