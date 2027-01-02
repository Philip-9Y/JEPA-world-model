"""True real-time M2.12 action selection: one action per current real state.

This is the planning core extracted from plan_m2_12_beam_mpc.run_episode: it
does NOT build a scene, does NOT replay traces, and does NOT run a loop.
The sim worker owns the live MuJoCo model/data and calls choose_action() each
decision, then executes the returned action for 25 real physics steps.

It is still the narrow M2.12 setting: single standard cube, 23-D state, four
discrete actions, target from target_seed, SkillGate first prior + latent
action prior + M2.10 value. It is not visual and not multi-object.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from experiments.m2_sim.plan_m2_3 import ACTION_NAMES, DECISION_STEPS, candidate_controls
from experiments.m2_sim.plan_m2_9_learned_policy import load_policy
from experiments.m2_sim.plan_m2_10_jepa_assisted import load_jepa_and_value
from experiments.m2_sim.train_m2_12_latent_action import LatentActionPriorNet
from experiments.m2_sim.reach_baseline import ROOT
from .schema import FailureCode


class M212LiveController:
    """Loads the M2.12 checkpoint group and exposes choose_action(state)."""
    source = "jepa_beam"

    def __init__(self, model_seed: int = 0, device: str | None = None, horizon: int = 3, beam: int = 8,
                 lam_v: float = 1.0, runs_dir: Path | None = None):
        self.model_seed = int(model_seed)
        self.horizon = int(horizon)
        self.beam = int(beam)
        self.lam_v = float(lam_v)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        runs = Path(runs_dir) if runs_dir else ROOT / "experiments/m2_sim/runs"
        jepa_dir = ROOT / "experiments/m2_sim/runs/m2_11_multistep_jepa"
        value_dir = runs
        policy_dir = runs / "m2_9_skill_policy"
        self.gate, self.gate_mean, self.gate_std = load_policy(self.model_seed, self.device, policy_dir)
        self.jm = load_jepa_and_value(self.model_seed, self.device, jepa_dir, value_dir)
        ck = torch.load(runs / f"m2_12_latent_action_seed{self.model_seed}.pt", map_location="cpu",
                        weights_only=False)
        cfg = ck["config"]
        self.prior = LatentActionPriorNet(cfg["latent_dim"], cfg["hidden"], cfg["n_actions"]).to(self.device)
        self.prior.load_state_dict(ck["state_dict"])
        self.prior.eval()
        self.ctr = None
        self.target_xy = None
        self._reset_action_norm_cache()

    def _reset_action_norm_cache(self) -> None:
        self.ctr = None
        self.an = None
        self.target_xy = None

    def set_target(self, meta: dict) -> None:
        """Called once per scene/target; builds the 4 candidate 5-D action vectors."""
        self.ctr = candidate_controls(*meta["ik_q_rad"])
        a = torch.from_numpy(self.ctr.astype(np.float32)).to(self.device)
        self.an = ((a - self.jm["amean"]) / self.jm["astd"]).float()
        self.target_xy = np.array(meta["target_xy_m"], dtype=np.float64)

    @torch.inference_mode()
    def choose_action(self, state: np.ndarray) -> tuple[int, dict]:
        """One fresh planning call for the current real state23.

        Returns (action_idx, info): info has gate_choice/chosen/best_sequence/
        best_sequence_score/best_terminal_v/plan_ms/state_hash.
        """
        if self.ctr is None or self.an is None:
            raise RuntimeError("set_target(meta) must be called before choose_action")
        t0 = time.perf_counter()
        s = np.asarray(state, dtype=np.float32)
        st = torch.from_numpy(s).to(self.device)
        gate_logits = self.gate(((st - self.gate_mean) / self.gate_std).unsqueeze(0))
        gate_logp = torch.log_softmax(gate_logits, dim=1)[0]
        base_action = int(torch.argmax(gate_logits, dim=1)[0].cpu())
        z = self.jm["enc"]((st - self.jm["smean"]) / self.jm["sstd"])
        beams = [(z, [], 0.0)]
        nodes = 0
        for depth in range(self.horizon):
            children = []
            for zz, seq, sc in beams:
                pr_logp = torch.log_softmax(self.prior(zz.unsqueeze(0)), dim=1)[0]
                zn = self.jm["pred"](zz.unsqueeze(0).repeat(4, 1), self.an)
                vv = torch.sigmoid(self.jm["value"](zn))
                for a in range(4):
                    prior_lp = gate_logp[a] if depth == 0 else pr_logp[a]
                    children.append((zn[a], seq + [a], sc + prior_lp + self.lam_v * vv[a]))
                nodes += 4
            children.sort(key=lambda x: float(x[2]), reverse=True)
            beams = children[: self.beam]
        best_z, best_seq, best_score = beams[0]
        chosen = int(best_seq[0])
        plan_ms = (time.perf_counter() - t0) * 1000.0
        info = {
            "gate_choice": ACTION_NAMES[base_action],
            "chosen": ACTION_NAMES[chosen],
            "changed_from_gate": bool(chosen != base_action),
            "best_sequence": [ACTION_NAMES[a] for a in best_seq],
            "best_sequence_score": float(best_score),
            "best_terminal_v": float(torch.sigmoid(self.jm["value"](best_z.unsqueeze(0)))[0]),
            "plan_ms": plan_ms,
            "expand_nodes": nodes,
            "z": [float(v) for v in z.detach().cpu().tolist()],
            "source": "jepa_beam",
        }
        return chosen, info


def evaluate_success(model, data, meta: dict, cid: int) -> dict:
    import mujoco
    gain = float(data.xpos[cid][2]) - float(meta.get("initial_cube_z", data.xpos[cid][2]))
    xy = float(np.linalg.norm(np.asarray(data.xpos[cid][:2]) - np.asarray(meta["target_xy_m"], dtype=np.float64)))
    from experiments.m2_sim.grasp_baseline import _finger_cube_contacts
    con = int(_finger_cube_contacts(model, data))
    return {
        "success": bool(gain >= 0.05 and xy <= 0.05 and con >= 1),
        "gain_m": gain, "xy_error_m": xy, "contacts": con,
    }
