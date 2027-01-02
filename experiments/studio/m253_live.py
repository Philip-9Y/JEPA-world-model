"""M2.53 DAgger BC-free live controller for nine same-size cubes.

Faithful extraction of experiments/m2_sim/plan_m2_52_gru_beam.py with the
M2.53 DAgger GRU checkpoint (round1):
  first-step candidate/prior = M2.53 GoalLatentGRU(z32 + goal, carried hidden)
  future prior = M2.47 latent action prior; dynamics = M2.46 predictor;
  value = M2.47 readiness; H=3, beam=8, topk=2; real MuJoCo replan.

NO M2.41 BC is loaded at planning time. The GRU was trained with DAgger:
on-policy states labelled by the M2.41 BC expert. So this is "BC-free
inference/candidate prior", NOT "no BC labels in training" and NOT pure JEPA.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.m2_sim.train_m2_12_latent_action import LatentActionPriorNet
from experiments.m2_sim.train_m2_45_multilayout_jepa import Encoder, Predictor
from experiments.m2_sim.train_m2_47_latent_prior_value import ProgressValue
from experiments.m2_sim.train_m2_52_goal_latent_gru import GoalLatentGRU
from experiments.m2_sim.reach_baseline import ROOT
from scripts.lift_nine_same_scene import controls

NAMES = ["approach", "descend", "close", "lift"]


class M253LiveController:
    source = "jepa_m253_beam"

    def __init__(self, model_seed: int = 0, device: str | None = None,
                 horizon: int = 3, beam: int = 8, lam_v: float = 1.0, topk: int = 2,
                 round_no: int = 1, ckpt_dir: str = "m2_53_dagger_gru"):
        self.model_seed = int(model_seed); self.horizon = int(horizon); self.beam = int(beam)
        self.lam_v = float(lam_v); self.topk = int(topk); self.round_no = int(round_no)
        self.ckpt_dir = str(ckpt_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        runs = ROOT / "experiments/m2_sim/runs"
        wck = torch.load(runs / f"m2_46_counterfactual_jepa/m2_46_counterfactual_jepa_multistep_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        cfg = wck["config"]
        self.enc = Encoder(127, cfg["hidden"], cfg["latent_dim"]).to(self.device); self.enc.load_state_dict(wck["encoder"]); self.enc.eval()
        self.pred = Predictor(cfg["latent_dim"], 5, cfg["hidden"]).to(self.device); self.pred.load_state_dict(wck["predictor"]); self.pred.eval()
        self.sm = torch.tensor(wck["sm"]).float().to(self.device); self.ss = torch.tensor(wck["ss"]).float().to(self.device)
        self.am = torch.tensor(wck["am"]).float().to(self.device); self.ast = torch.tensor(wck["ast"]).float().to(self.device)
        self.latent_dim = int(cfg["latent_dim"])
        vck = torch.load(runs / f"m2_47_latent_prior_value/m2_47_readiness_value_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        self.val = ProgressValue(32, 128).to(self.device); self.val.load_state_dict(vck["state_dict"]); self.val.eval()
        self.vgm = torch.tensor(vck["gm"]).float().to(self.device); self.vgs = torch.tensor(vck["gs"]).float().to(self.device)
        pck = torch.load(runs / f"m2_47_latent_prior_value/m2_47_latent_prior_seed{self.model_seed}.pt",
                         map_location="cpu", weights_only=False)
        self.prior = LatentActionPriorNet(32, 64, 4).to(self.device); self.prior.load_state_dict(pck["state_dict"]); self.prior.eval()
        gck = torch.load(runs / f"{self.ckpt_dir}/m2_53_dagger_gru_seed{self.model_seed}_round{self.round_no}.pt",
                         map_location="cpu", weights_only=False)
        self.gru = GoalLatentGRU(34, 64, 4).to(self.device); self.gru.load_state_dict(gck["state_dict"]); self.gru.eval()
        self.ggm = torch.tensor(gck["gm"]).float().to(self.device); self.ggs = torch.tensor(gck["gs"]).float().to(self.device)
        self.goal = None; self.cs = None; self.actions_all = None; self.gru_hidden = None; self.target_idx = 0

    def set_target(self, meta: dict, target_idx: int) -> None:
        self.target_idx = int(target_idx)
        t = meta["targets"][self.target_idx]
        self.goal = np.array(t[:2], dtype=np.float32)
        self.cs = controls(t)
        am = self.am.detach().cpu().numpy(); ast = self.ast.detach().cpu().numpy()
        self.actions_all = torch.tensor(np.asarray([(np.asarray(self.cs[n], dtype=np.float32) - am) / ast for n in NAMES], dtype=np.float32),
                                        dtype=torch.float32, device=self.device)
        self.gru_hidden = None

    def reset_history(self) -> None:
        """After manual intervention, forget stale GRU memory."""
        self.gru_hidden = None

    @torch.inference_mode()
    def choose_action(self, state: np.ndarray) -> tuple[int, dict]:
        t0 = time.perf_counter()
        s_raw = torch.tensor(np.asarray(state, dtype=np.float32)).to(self.device)
        z0 = self.enc(((s_raw - self.sm) / self.ss)[None])[0]
        goal = torch.tensor(self.goal, dtype=torch.float32, device=self.device)
        gnn = (goal - self.vgm) / self.vgs
        gn = (goal - self.ggm) / self.ggs
        gl_logits, self.gru_hidden = self.gru(torch.cat([z0, gn])[None, None, :], self.gru_hidden)
        gl = F.log_softmax(gl_logits[0, 0], dim=-1)
        kc = min(self.topk, 4)
        cand = torch.topk(gl, kc).indices.tolist()
        cad = self.actions_all[cand]
        cgl = gl[cand]
        beams = [(z0, [], 0.0)]
        for depth in range(self.horizon):
            B = len(beams)
            zs = torch.stack([b[0] for b in beams])
            pr = F.log_softmax(self.prior(zs), dim=-1)
            zin = zs.repeat_interleave(kc, 0); ain = cad.repeat(B, 1)
            zn = self.pred(zin, ain).view(B, kc, self.latent_dim)
            vv = torch.sigmoid(self.val(zn.reshape(-1, self.latent_dim), gnn[None].expand(B * kc, 2))).view(B, kc)
            prior_lp = cgl[None, :].expand(B, kc) if depth == 0 else pr[:, cand]
            sc = torch.tensor([b[2] for b in beams], dtype=torch.float32, device=self.device)[:, None] + prior_lp + self.lam_v * vv
            topv, topi = torch.topk(sc.reshape(-1), min(self.beam, B * kc))
            nb = []
            for vl, ii in zip(topv.tolist(), topi.tolist()):
                bi, ci = divmod(ii, kc); a = cand[ci]
                nb.append((zn[bi, ci].detach(), beams[bi][1] + [a], float(vl)))
            beams = nb
        best = beams[0]
        chosen = int(best[1][0]); prior_choice = int(gl.argmax())
        info = {
            "source": self.source, "chosen": NAMES[chosen], "chosen_idx": chosen,
            "prior_choice": NAMES[prior_choice], "prior_choice_idx": prior_choice,
            "candidates": [NAMES[i] for i in cand], "candidate_logp": [round(float(gl[i]), 3) for i in cand],
            "changed_from_prior": bool(chosen != prior_choice),
            "best_sequence": [NAMES[a] for a in best[1]], "best_sequence_score": float(best[2]),
            "plan_ms": (time.perf_counter() - t0) * 1000.0,
            "z": [float(v) for v in z0.detach().cpu().tolist()],
            "model_seed": self.model_seed, "round": self.round_no, "target_idx": self.target_idx,
            "bc_loaded_at_planning": False,
        }
        return chosen, info


class M254LiveController(M253LiveController):
    """M2.54: same DAgger GRU architecture; expert=M2.49 top-2 planner; 59.62 steps avg."""
    source = "jepa_m254_beam"

    def __init__(self, model_seed: int = 0, device: str | None = None, **kw):
        kw.setdefault("round_no", 0)
        super().__init__(model_seed=model_seed, device=device, ckpt_dir="m2_54_m249_dagger_gru", **kw)
