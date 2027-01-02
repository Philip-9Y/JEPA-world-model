"""Six-class visual classifier adapter for the live MVP (M2.25b ObjectEncoder).

It consumes a real 128x128 object-centric MuJoCo frame (render_perception).
Only identification is learned here; it does not classify mass/friction and is
not a world model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.m2_sim.train_m2_22_size_world import SPECS
from experiments.m2_sim.train_m2_25_visual_object_id import ObjectEncoder
from experiments.m2_sim.reach_baseline import ROOT

DEFAULT_VISUAL_CKPT = ROOT / "experiments/m2_sim/runs/m2_25b_visual_object_encoder_seed0.pt"


class VisualClassifier:
    """Loads M2.25b ObjectEncoder and returns class/confidence for one RGB frame."""
    def __init__(self, ckpt: str | Path | None = None, device: str = "cpu"):
        self.ckpt_path = Path(ckpt) if ckpt else DEFAULT_VISUAL_CKPT
        self.device = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.model = ObjectEncoder(latent=int(ck.get("config", {}).get("latent", 32)))
        self.model.encoder.load_state_dict(ck["encoder"])
        self.model.cls.load_state_dict(ck["cls_head"])
        self.model.attr.load_state_dict(ck["attr_head"])
        self.model.to(self.device).eval()
        self.classes = list(ck.get("classes", [s[0] for s in SPECS]))
        self.source = str(self.ckpt_path)

    @torch.inference_mode()
    def predict(self, rgb128: np.ndarray) -> dict:
        if rgb128.shape[:2] != (128, 128):
            raise ValueError(f"expected 128x128 RGB, got {rgb128.shape}")
        x = torch.tensor(rgb128.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        _, logits, attr = self.model(x)
        probs = torch.softmax(logits, 1)[0]
        k = int(logits.argmax(1)[0].item())
        return {
            "class_name": self.classes[k],
            "class_idx": k,
            "confidence": float(probs[k].item()),
            "probs": [float(p) for p in probs.cpu().tolist()],
            "source": "M2.25b_objectcentric_classifier",
            "checkpoint": self.source,
        }
