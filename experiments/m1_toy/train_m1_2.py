"""Train the M1.2 minimal action-conditioned latent world model.

Default full run (one seed, for pipeline validation):
    .venv\\Scripts\\python.exe -m experiments.m1_toy.train_m1_2

Tiny-batch overfit sanity check:
    .venv\\Scripts\\python.exe -m experiments.m1_toy.train_m1_2 --overfit-size 32 --epochs 160

This is M1.2 only: train one model, inspect train/validation curves and
representation diagnostics. The formal 3-seed baseline comparison is M1.3.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .config import DATA_DIR, EXPERIMENT_DIR, NUM_ACTIONS, REPORTS_DIR
from .models import LatentDynamicsModel, normalized_mse, variance_regularizer
from .toy_world import render_observation


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    latent_dim: int = 16
    hidden_dim: int = 64
    ema_decay: float = 0.99
    var_weight: float = 0.1
    ignore_action: bool = False
    unit_sphere: bool = False
    overfit_size: int = 0
    run_name: str = ""


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def prepare_split(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """Flatten complete trajectories into (current, next, action) transitions."""
    data = np.load(path)
    observations = torch.from_numpy(data["observations"]).to(torch.float32).div_(255.0).unsqueeze(2)
    actions = torch.from_numpy(data["actions"]).long()
    positions = torch.from_numpy(data["positions"]).long()
    n, t_plus_one, channels, height, width = observations.shape
    result = {
        "cur": observations[:, :-1].reshape(-1, channels, height, width).to(device),
        "next": observations[:, 1:].reshape(-1, channels, height, width).to(device),
        "action": actions.reshape(-1).to(device),
        "pos_cur": positions[:, :-1].reshape(-1, 2).to(device),
        "pos_next": positions[:, 1:].reshape(-1, 2).to(device),
    }
    return result


def subset_transitions(split: dict[str, torch.Tensor], size: int) -> dict[str, torch.Tensor]:
    if size < 1:
        raise ValueError("subset size must be positive")
    if size > len(split["cur"]):
        raise ValueError(f"subset size {size} exceeds number of transitions {len(split['cur'])}")
    return {key: value[:size] for key, value in split.items()}


def effective_rank(latents: torch.Tensor) -> float:
    """Exp-entropy of the squared singular values after mean centering."""
    centered = latents - latents.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    squared = singular_values.pow(2)
    total = squared.sum()
    if float(total) <= 0.0:
        return 0.0
    probabilities = squared / total
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
    return float(torch.exp(entropy).item())


@torch.no_grad()
def evaluate(model: LatentDynamicsModel, split: dict[str, torch.Tensor], device: torch.device, batch_size: int = 1024) -> dict[str, float]:
    """Compute validation loss and action/representation diagnostics."""
    model.eval()
    predicted = []
    target = []
    target_current = []
    online_latents = []
    per_action_predictions = []
    all_actions = []
    all_pos_cur = []
    all_pos_next = []

    n = len(split["cur"])
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        cur = split["cur"][start:end]
        nxt = split["next"][start:end]
        action = split["action"][start:end]
        current_latent = model.encode_online(cur)
        online_latents.append(current_latent)
        predicted.append(F.normalize(model.predict(current_latent, action), dim=-1))
        target_next = model.encode_target(nxt)
        target.append(F.normalize(target_next, dim=-1))
        target_current.append(F.normalize(model.encode_target(cur), dim=-1))
        action_predictions = [
            F.normalize(model.predict(current_latent, torch.full_like(action, a)), dim=-1)
            for a in range(NUM_ACTIONS)
        ]
        per_action_predictions.append(torch.stack(action_predictions, dim=1))
        all_actions.append(action)
        all_pos_cur.append(split["pos_cur"][start:end])
        all_pos_next.append(split["pos_next"][start:end])

    predicted_all = torch.cat(predicted, dim=0)
    target_all = torch.cat(target, dim=0)
    target_current_all = torch.cat(target_current, dim=0)
    online_all = torch.cat(online_latents, dim=0)
    action_preds = torch.cat(per_action_predictions, dim=0)  # [N, 4, d]
    actions_all = torch.cat(all_actions, dim=0)
    pos_cur = torch.cat(all_pos_cur, dim=0)
    pos_next = torch.cat(all_pos_next, dim=0)

    val_loss = float((predicted_all - target_all).pow(2).sum(dim=-1).mean().item())
    persistence_loss = float((target_current_all - target_all).pow(2).sum(dim=-1).mean().item())

    # For each true transition, is the true action's predicted latent the
    # closest (by cosine similarity) to the true next target among 4 actions?
    similarities = torch.einsum("nkd,nd->nk", action_preds, target_all)  # [N, 4]
    true_similarity = similarities.gather(1, actions_all[:, None]).squeeze(1)
    other_mean = (similarities.sum(dim=1) - true_similarity) / (NUM_ACTIONS - 1)
    top1_correct = (similarities.argmax(dim=1) == actions_all).to(torch.float32)
    moved = (pos_cur != pos_next).any(dim=1)
    moved_accuracy = float(top1_correct[moved].mean().item()) if bool(moved.any()) else float("nan")

    # Mean pairwise cosine distance (1 - cosine) between the four candidate predictions.
    pred_sim = torch.einsum("nkd,nld->nkl", action_preds, action_preds)
    mean_pairwise_cosine = ((pred_sim.sum(dim=(1, 2)) - NUM_ACTIONS) / (NUM_ACTIONS * (NUM_ACTIONS - 1))).mean()
    action_difference = float(1.0 - mean_pairwise_cosine.item())

    return {
        "val_loss": val_loss,
        "val_cosine": float((predicted_all * target_all).sum(dim=-1).mean().item()),
        "persistence_loss": persistence_loss,
        "online_std": float(online_all.std(dim=0, unbiased=False).mean().item()),
        "target_std": float(torch.cat([model.encode_target(split["cur"]), model.encode_target(split["next"])], dim=0).std(dim=0, unbiased=False).mean().item()),
        "online_effective_rank": effective_rank(online_all),
        "candidate_action_pairwise_cosine_distance": action_difference,
        "action_top1_accuracy": float(top1_correct.mean().item()),
        "action_top1_accuracy_when_moved": moved_accuracy,
        "true_action_cosine_margin": float((true_similarity - other_mean).mean().item()),
    }


@torch.no_grad()
def prototype_prediction_snapshot(
    model: LatentDynamicsModel,
    split: dict[str, torch.Tensor],
    device: torch.device,
    grid_size: int = 8,
) -> tuple[list[int], float]:
    """Decode current predictions via same-epoch target prototypes.

    Diagnostic readout only: encode the 64 canonical one-block images with the
    current EMA target encoder, then assign each predicted latent to its
    nearest normalized prototype. This lets the training replay show what the
    model actually predicted at every epoch without fitting a new decoder or
    looking at the final checkpoint. It is not part of the training objective.
    """
    model.eval()
    prototypes = torch.stack(
        [
            torch.from_numpy(render_observation((flat // grid_size, flat % grid_size)))
            .to(torch.float32)
            .div_(255.0)
            .unsqueeze(0)
            for flat in range(grid_size * grid_size)
        ]
    ).to(device)
    normalised_prototypes = F.normalize(model.encode_target(prototypes), dim=-1)
    online_latent = model.encode_online(split["cur"])
    predicted_latent = model.predict(online_latent, split["action"])
    similarity = F.normalize(predicted_latent, dim=-1) @ normalised_prototypes.T
    predicted_positions = similarity.argmax(dim=1)
    true_next = split["pos_next"][:, 0] * grid_size + split["pos_next"][:, 1]
    accuracy = float((predicted_positions == true_next).float().mean().item())
    return [int(value) for value in predicted_positions.cpu().tolist()], accuracy


def position_probe_mse(
    model: LatentDynamicsModel,
    train_split: dict[str, torch.Tensor],
    val_split: dict[str, torch.Tensor],
    device: torch.device,
    steps: int = 500,
) -> float:
    """Fit a small linear probe on online latents and return val MSE.

    Target is (row, col) / 7. Predicting the validation mean gives MSE ~0.082,
    so a much smaller value means position is decodable from the latent.
    The probe is a diagnostic only; it never trains the encoder.
    """
    model.eval()
    with torch.no_grad():
        z_train = torch.cat([model.encode_online(train_split["cur"][i : i + 1024]) for i in range(0, len(train_split["cur"]), 1024)], dim=0)
        z_val = torch.cat([model.encode_online(val_split["cur"][i : i + 1024]) for i in range(0, len(val_split["cur"]), 1024)], dim=0)
    y_train = train_split["pos_cur"].to(torch.float32) / 7.0
    y_val = val_split["pos_cur"].to(torch.float32) / 7.0

    torch.manual_seed(12345)
    weight = torch.zeros(model.latent_dim, 2, device=device, requires_grad=True)
    bias = torch.zeros(2, device=device, requires_grad=True)
    probe_optimizer = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(steps):
        predicted = z_train @ weight + bias
        loss = F.mse_loss(predicted, y_train)
        probe_optimizer.zero_grad()
        loss.backward()
        probe_optimizer.step()
    return float(F.mse_loss(z_val @ weight + bias, y_val).item())


def _config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        ema_decay=args.ema_decay,
        var_weight=args.var_weight,
        ignore_action=args.ignore_action,
        unit_sphere=args.unit_sphere,
        overfit_size=args.overfit_size,
        run_name=args.run_name or "",
    )


def _print_row(row: dict[str, Any]) -> None:
    train_text = "  --   " if row["train_pred_loss"] is None else f"{row['train_pred_loss']:.5f}"
    print(
        f"epoch {row['epoch']:3d} | train_pred {train_text} | "
        f"val {row['val_loss']:.5f} | persist {row['persistence_loss']:.5f} | "
        f"std {row['online_std']:.3f} | rank {row['online_effective_rank']:.2f} | "
        f"top1(moved) {row['action_top1_accuracy_when_moved']:.3f} | {row['seconds']:.2f}s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the minimal M1.2 latent dynamics model.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--var-weight", type=float, default=0.1)
    parser.add_argument("--ignore-action", action="store_true", help="M1.3 baseline: always feed an all-zero action vector; same architecture and budget.")
    parser.add_argument("--unit-sphere", action="store_true", help="M1.5: normalize predictor inputs and outputs to unit L2 norm for scale-stable autoregression.")
    parser.add_argument("--overfit-size", type=int, default=0, help="If >0, train on only the first N training transitions (sanity check).")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument(
        "--capture-replay",
        type=str,
        default="",
        help="Optional JSON path: record real per-epoch predicted positions using a nearest-prototype diagnostic readout.",
    )
    args = parser.parse_args(argv)

    if args.epochs < 1:
        raise ValueError("epochs must be >= 1")
    if args.overfit_size < 0:
        raise ValueError("overfit-size cannot be negative")
    config = _config_from_args(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(config.seed)
    train_full = prepare_split(DATA_DIR / "train.npz", device)
    validation = prepare_split(DATA_DIR / "validation.npz", device)
    if config.overfit_size > 0:
        train_split = subset_transitions(train_full, config.overfit_size)
        eval_split = subset_transitions(validation, config.overfit_size)
        mode = "overfit_sanity"
        default_name = f"m1_2_overfit_{config.overfit_size}"
    else:
        train_split = train_full
        eval_split = validation
        mode = "full"
        default_name = f"m1_2_seed{config.seed}"
    run_name = config.run_name or default_name

    model = LatentDynamicsModel(
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
        ema_decay=config.ema_decay,
        use_ema=True,
        ignore_action=config.ignore_action,
        unit_sphere=config.unit_sphere,
    ).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=config.lr)

    print("=== M1.2 minimal action-conditioned latent model ===")
    print(f"mode={mode} | device={device} | seed={config.seed} | run_name={run_name}")
    print(f"train_transitions={len(train_split['cur'])} | eval_transitions={len(eval_split['cur'])}")
    counts = model.parameter_counts()
    print(
        f"params: online_encoder={counts['online_encoder']:,} | target_encoder={counts['target_encoder']:,} | "
        f"predictor={counts['predictor']:,} | trainable={counts['trainable']:,}"
    )
    print(f"objective: normalized latent MSE + {config.var_weight} * variance regularizer; EMA decay={config.ema_decay}")
    print("epoch | train_pred | val_loss | persistence | online_std | eff_rank | top1_when_moved | seconds")

    history: list[dict[str, Any]] = []
    initial = evaluate(model, eval_split, device, batch_size=min(1024, len(eval_split["cur"])))
    initial.update({"epoch": 0, "train_pred_loss": None, "train_var_loss": None, "train_loss": None, "seconds": 0.0})
    history.append(initial)
    _print_row(initial)
    replay_predictions: list[list[int]] = []
    replay_accuracy: list[float] = []
    if args.capture_replay:
        initial_predictions, initial_accuracy = prototype_prediction_snapshot(model, eval_split, device)
        replay_predictions.append(initial_predictions)
        replay_accuracy.append(initial_accuracy)

    started = time.perf_counter()
    log_every = 1 if args.epochs <= 30 else max(1, args.epochs // 12)
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        generator = torch.Generator(device="cpu").manual_seed(config.seed * 100000 + epoch)
        permutation = torch.randperm(len(train_split["cur"]), generator=generator).to(device)
        pred_sum = 0.0
        var_sum = 0.0
        for start in range(0, len(permutation), config.batch_size):
            indices = permutation[start : start + config.batch_size]
            current_latent = model.encode_online(train_split["cur"][indices])
            predicted_latent = model.predict(current_latent, train_split["action"][indices])
            target_latent = model.encode_target(train_split["next"][indices])
            pred_loss = normalized_mse(predicted_latent, target_latent)
            var_loss = variance_regularizer(current_latent)
            loss = pred_loss + config.var_weight * var_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.update_target()
            pred_sum += float(pred_loss.item()) * len(indices)
            var_sum += float(var_loss.item()) * len(indices)

        metrics = evaluate(model, eval_split, device, batch_size=min(1024, len(eval_split["cur"])))
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_pred_loss": pred_sum / len(train_split["cur"]),
            "train_var_loss": var_sum / len(train_split["cur"]),
            "train_loss": pred_sum / len(train_split["cur"]) + config.var_weight * var_sum / len(train_split["cur"]),
            "seconds": time.perf_counter() - epoch_started,
            **metrics,
        }
        history.append(row)
        if args.capture_replay:
            epoch_predictions, epoch_accuracy = prototype_prediction_snapshot(model, eval_split, device)
            replay_predictions.append(epoch_predictions)
            replay_accuracy.append(epoch_accuracy)
        if epoch == 1 or epoch == config.epochs or epoch % log_every == 0:
            _print_row(row)

    elapsed = time.perf_counter() - started
    final = history[-1]
    probe_mse = position_probe_mse(model, train_split, eval_split, device) if len(eval_split["cur"]) >= 64 else None
    # The position baseline here is "predict validation mean coordinates".
    y_val = eval_split["pos_cur"].to(torch.float32) / 7.0
    mean_baseline_mse = float(F.mse_loss(torch.zeros_like(y_val), y_val - y_val.mean(dim=0, keepdim=True)).item())
    collapse_check_passed = bool(final["online_std"] > 0.05 and final["online_effective_rank"] > 1.5)

    result: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode,
        "run_name": run_name,
        "device": str(device),
        "config": asdict(config),
        "parameter_counts": counts,
        "train_transitions": len(train_split["cur"]),
        "eval_transitions": len(eval_split["cur"]),
        "elapsed_seconds": elapsed,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "history": history,
        "final": final,
        "final_diagnostics": {
            "position_probe_mse": probe_mse,
            "position_mean_baseline_mse": mean_baseline_mse,
            "collapse_check_passed": collapse_check_passed,
            "note": "M1.2 pipeline check only; formal baseline comparison is M1.3.",
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / f"{run_name}_metrics.json"
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    checkpoint_dir = EXPERIMENT_DIR / "runs" / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "config": asdict(config), "epoch": config.epochs, "run_name": run_name},
        checkpoint_dir / "checkpoint.pt",
    )
    if args.capture_replay:
        replay_path = Path(args.capture_replay)
        replay_path.parent.mkdir(parents=True, exist_ok=True)
        replay_payload = {
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source_metrics": str(metrics_path.relative_to(REPORTS_DIR.parent)),
            "run_name": run_name,
            "seed": config.seed,
            "epochs": list(range(config.epochs + 1)),
            "readout": {
                "type": "same_epoch_target_nearest_prototype_cosine",
                "description": "Predicted latent -> cosine-nearest of 64 canonical one-block images encoded by this epoch's EMA target encoder. Diagnostic only; not part of training.",
                "validation_predicted_next_accuracy_by_epoch": replay_accuracy,
            },
            "note": "Each row is the real predicted decoded next position for every validation transition (recorded action) at that epoch. No final decoder is used for intermediate epochs.",
            "predictions_by_epoch": replay_predictions,
        }
        replay_path.write_text(json.dumps(replay_payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print(f"training prediction replay: {replay_path} | final prototype-readout accuracy={replay_accuracy[-1]:.6f}")

    print("=== final summary ===")
    print(f"val_loss={final['val_loss']:.6f} | val_cosine={final['val_cosine']:.6f} | persistence_loss={final['persistence_loss']:.6f}")
    print(
        f"online_std={final['online_std']:.4f} | effective_rank={final['online_effective_rank']:.3f} | "
        f"target_std={final['target_std']:.4f}"
    )
    print(
        f"candidate action pairwise distance={final['candidate_action_pairwise_cosine_distance']:.6f} | "
        f"action top1={final['action_top1_accuracy']:.3f} | top1 when moved={final['action_top1_accuracy_when_moved']:.3f} | "
        f"true-action cosine margin={final['true_action_cosine_margin']:.6f}"
    )
    probe_text = "n/a" if probe_mse is None else f"{probe_mse:.6f}"
    print(f"position_probe_mse={probe_text} | mean_baseline_mse={mean_baseline_mse:.6f} | collapsed={not collapse_check_passed}")
    print(f"metrics: {metrics_path.relative_to(REPORTS_DIR.parent)}")
    print(f"checkpoint: {checkpoint_dir.relative_to(REPORTS_DIR.parent)}\\checkpoint.pt")
    if args.capture_replay:
        print(f"replay snapshots: {len(replay_predictions)} epochs x {len(eval_split['cur'])} validation transitions")
    print(f"elapsed_seconds={elapsed:.2f}")
    return 0 if collapse_check_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
