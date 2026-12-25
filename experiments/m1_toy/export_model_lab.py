"""Export validation predictions for the offline M1.2 model-lab web page.

The model does not generate pixels. To make its latent-space prediction visible,
this script trains a SEPARATE diagnostic MLP decoder from normalized target
latents to the 64 object positions, then applies that decoder to the model's
predicted latents. It never changes or retrains the world model.

Run from the project root (after train_m1_2.py):
    .venv\\Scripts\\python.exe -m experiments.m1_toy.export_model_lab
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import DATA_DIR, DEFAULT_CONFIG, EXPERIMENT_DIR, REPORTS_DIR
from .models import LatentDynamicsModel
from .toy_world import advance_position


CHECKPOINT = EXPERIMENT_DIR / "runs" / "m1_2_seed0" / "checkpoint.pt"
DATA_JS = EXPERIMENT_DIR / "model_lab_data.js"
SUMMARY_JSON = REPORTS_DIR / "m1_2_model_lab_summary.json"
DECODER_PATH = EXPERIMENT_DIR / "runs" / "m1_2_seed0" / "position_decoder.pt"


def _obs_tensor(observations: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(observations).to(torch.float32).div_(255.0).unsqueeze(2).to(device)


def _flat_positions(positions: np.ndarray) -> torch.Tensor:
    array = torch.from_numpy(positions).long().reshape(-1, 2)
    return array[:, 0] * DEFAULT_CONFIG.grid_size + array[:, 1]


def _load_model(device: torch.device) -> tuple[LatentDynamicsModel, dict]:
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"{CHECKPOINT} not found. Run `.venv\\Scripts\\python.exe -m experiments.m1_toy.train_m1_2` first."
        )
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = LatentDynamicsModel(
        latent_dim=config["latent_dim"],
        hidden_dim=config["hidden_dim"],
        ema_decay=config["ema_decay"],
        use_ema=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    return model, config


@torch.no_grad()
def _target_embeddings(model: LatentDynamicsModel, observations: np.ndarray, device: torch.device) -> torch.Tensor:
    obs = _obs_tensor(observations, device)
    chunks = []
    for start in range(0, len(obs), 2048):
        chunks.append(model.encode_target(obs[start : start + 2048].reshape(-1, 1, 32, 32)))
    return torch.cat(chunks, dim=0)


def _train_position_decoder(
    model: LatentDynamicsModel,
    train_obs: np.ndarray,
    train_positions: np.ndarray,
    validation_obs: np.ndarray,
    validation_positions: np.ndarray,
    device: torch.device,
) -> tuple[nn.Module, dict[str, float]]:
    """Fit a small MLP on train target latents to predict the 64 positions.

    It is normalized-input, 16 -> 128 -> 128 -> 64, trained with Adam for 300
    epochs. Seed 12345 is fixed. This is a diagnostic readout, not a generative
    decoder and not part of the world-model training objective.
    """
    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)
    z_train = F.normalize(_target_embeddings(model, train_obs, device), dim=-1)
    z_val = F.normalize(_target_embeddings(model, validation_obs, device), dim=-1)
    y_train = _flat_positions(train_positions).to(device)
    y_val = _flat_positions(validation_positions).to(device)

    decoder = nn.Sequential(
        nn.Linear(model.latent_dim, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, DEFAULT_CONFIG.grid_size * DEFAULT_CONFIG.grid_size),
    ).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(300):
        permutation = torch.randperm(len(z_train), device=device)
        for start in range(0, len(z_train), 512):
            indices = permutation[start : start + 512]
            logits = decoder(z_train[indices])
            loss = F.cross_entropy(logits, y_train[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    decoder.eval()
    with torch.no_grad():
        train_accuracy = float((decoder(z_train).argmax(dim=1) == y_train).float().mean().item())
        val_accuracy = float((decoder(z_val).argmax(dim=1) == y_val).float().mean().item())
    return decoder, {"train_target_accuracy": train_accuracy, "validation_target_accuracy": val_accuracy}


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_config = _load_model(device)
    train = np.load(DATA_DIR / "train.npz")
    validation = np.load(DATA_DIR / "validation.npz")

    decoder, decoder_stats = _train_position_decoder(
        model,
        train["observations"],
        train["positions"],
        validation["observations"],
        validation["positions"],
        device,
    )
    torch.save(
        {
            "state_dict": decoder.state_dict(),
            "note": "diagnostic position decoder for the M1.2 model-lab UI; not part of world model",
            "input": "L2-normalized target-encoder latent",
        },
        DECODER_PATH,
    )

    observations = torch.from_numpy(validation["observations"]).to(torch.float32).div_(255.0).unsqueeze(2)
    actions = torch.from_numpy(validation["actions"]).long()
    current = observations[:, :-1].reshape(-1, 1, 32, 32).to(device)
    next_frame = observations[:, 1:].reshape(-1, 1, 32, 32).to(device)
    current_positions = torch.from_numpy(validation["positions"])[:, :-1].reshape(-1, 2).long()
    next_positions = torch.from_numpy(validation["positions"])[:, 1:].reshape(-1, 2).long()
    current_flat = (current_positions[:, 0] * DEFAULT_CONFIG.grid_size + current_positions[:, 1]).to(device)
    next_flat = (next_positions[:, 0] * DEFAULT_CONFIG.grid_size + next_positions[:, 1]).to(device)
    actual_actions = actions.reshape(-1).to(device)

    prediction_rows: list[list[int]] = [[] for _ in range(len(current_flat))]
    with torch.no_grad():
        online_latent = model.encode_online(current)
        for action in range(4):
            predicted_latent = model.predict(online_latent, torch.full_like(actual_actions, action))
            logits = decoder(F.normalize(predicted_latent, dim=-1))
            predicted_positions = logits.argmax(dim=1).cpu().tolist()
            for i, value in enumerate(predicted_positions):
                prediction_rows[i].append(int(value))

    current_positions_np = current_positions.numpy()
    next_positions_np = next_positions.numpy()
    actual_actions_np = actions.reshape(-1).numpy()
    actual_correct = [
        prediction_rows[i][int(actual_actions_np[i])] == int(next_flat[i].item())
        for i in range(len(current_flat))
    ]
    next_by_action = np.empty((len(next_positions_np), 4, 2), dtype=np.int16)
    for action in range(4):
        next_by_action[:, action, :] = np.array(
            [advance_position(tuple(int(x) for x in current_positions_np[i]), action) for i in range(len(current_positions_np))],
            dtype=np.int16,
        )
    true_flat_by_action = next_by_action[:, :, 0] * DEFAULT_CONFIG.grid_size + next_by_action[:, :, 1]
    predicted_np = np.asarray(prediction_rows, dtype=np.int16)
    counterfactual_correct = predicted_np == true_flat_by_action

    main_metrics = json.loads((REPORTS_DIR / "m1_2_seed0_metrics.json").read_text(encoding="utf-8"))
    final = main_metrics["final"]
    diagnostics = main_metrics["final_diagnostics"]
    data = {
        "generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": "M1.2 single-seed pipeline check. Predicted positions are decoded by a separate diagnostic MLP, not generated pixels.",
        "model": {
            "seed": model_config["seed"],
            "epochs": model_config["epochs"],
            "latentDim": model_config["latent_dim"],
            "emaDecay": model_config["ema_decay"],
            "varWeight": model_config["var_weight"],
        },
        "metrics": {
            "valLoss": final["val_loss"],
            "valCosine": final["val_cosine"],
            "persistenceLoss": final["persistence_loss"],
            "actionTop1": final["action_top1_accuracy"],
            "actionTop1Moved": final["action_top1_accuracy_when_moved"],
            "actionMargin": final["true_action_cosine_margin"],
            "onlineStd": final["online_std"],
            "effectiveRank": final["online_effective_rank"],
            "positionProbeMse": diagnostics["position_probe_mse"],
            "positionMeanBaselineMse": diagnostics["position_mean_baseline_mse"],
        },
        "decoder": {
            "type": "diagnostic MLP 16-128-128-64, trained only on train target-encoder latents",
            **decoder_stats,
            "validation_predicted_next_exact_accuracy": float(sum(actual_correct) / len(actual_correct)),
            "validation_predicted_next_correct": int(sum(actual_correct)),
            "validation_predicted_next_total": len(actual_correct),
            "validation_counterfactual_all_actions_accuracy": float(counterfactual_correct.mean()),
            "validation_counterfactual_accuracy_by_action": [float(counterfactual_correct[:, a].mean()) for a in range(4)],
        },
        "gridSize": DEFAULT_CONFIG.grid_size,
        "stepsPerTrajectory": DEFAULT_CONFIG.trajectory_length,
        "seeds": validation["seeds"].tolist(),
        "currentPositions": current_flat.cpu().tolist(),
        "actions": actual_actions.cpu().tolist(),
        "nextPositions": next_flat.cpu().tolist(),
        "predictedPositions": prediction_rows,
    }
    SUMMARY_JSON.write_text(
        json.dumps({k: v for k, v in data.items() if k not in ("currentPositions", "actions", "nextPositions", "predictedPositions")}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    DATA_JS.write_text("window.MODEL_LAB_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")

    print("=== M1.2 model-lab data exported ===")
    print(f"checkpoint: {CHECKPOINT.relative_to(EXPERIMENT_DIR.parents[1])} | device={device}")
    print(f"diagnostic decoder: train target acc={decoder_stats['train_target_accuracy']:.4f}, validation target acc={decoder_stats['validation_target_accuracy']:.4f}")
    print(
        f"predicted-next decoded position exact matches: {int(sum(actual_correct))}/{len(actual_correct)} "
        f"= {100 * sum(actual_correct) / len(actual_correct):.2f}%"
    )
    print("counterfactual all-action decoded-position accuracy by action (up/down/left/right):")
    print("  " + ", ".join(f"{100 * float(counterfactual_correct[:, a].mean()):.2f}%" for a in range(4)))
    print(f"counterfactual overall: {100 * float(counterfactual_correct.mean()):.2f}%")
    print(f"wrote {DATA_JS.relative_to(EXPERIMENT_DIR.parents[1])} ({DATA_JS.stat().st_size} bytes)")
    print(f"wrote {SUMMARY_JSON.relative_to(EXPERIMENT_DIR.parents[1])} ({SUMMARY_JSON.stat().st_size} bytes)")
    print("reminder: positions are a diagnostic readout of predicted latents, not generated pixels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
