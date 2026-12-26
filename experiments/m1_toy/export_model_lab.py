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
from .toy_world import advance_position, generate_split


CHECKPOINT = EXPERIMENT_DIR / "runs" / "m1_2_seed0" / "checkpoint.pt"
DATA_JS = EXPERIMENT_DIR / "model_lab_data.js"
SUMMARY_JSON = REPORTS_DIR / "m1_2_model_lab_summary.json"
DECODER_PATH = EXPERIMENT_DIR / "runs" / "m1_2_seed0" / "position_decoder.pt"
TRAINING_REPLAY_JSON = REPORTS_DIR / "m1_2_training_replay.json"
M13_MANIFEST_JSON = REPORTS_DIR / "m1_3_model_manifest.json"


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

    # ---- anti-leakage / causal dependence probes ---------------------------------
    # These use exactly the same frozen model and decoder; no weights are updated.
    with torch.no_grad():
        def decode_rows(latent: torch.Tensor) -> torch.Tensor:
            return decoder(F.normalize(latent, dim=-1)).argmax(dim=1)

        # 1) Blind the model to the current observation: feed an all-black image.
        blank_latent = model.encode_online(torch.zeros_like(current))
        blank_predicted = [
            decode_rows(model.predict(blank_latent, torch.full_like(actual_actions, action)))
            for action in range(4)
        ]
        blank_stacked = torch.stack(blank_predicted, dim=1)  # [N,4]
        blank_actual_prediction = blank_stacked[torch.arange(len(actual_actions), device=device), actual_actions]
        blank_exact_accuracy = float((blank_actual_prediction == next_flat).float().mean().item())
        blank_unique_positions = sorted({int(x) for row in blank_predicted for x in row.tolist()})
        blank_by_action = [int(row[0].item()) for row in blank_predicted]
        # All rows in each blank prediction should be identical because the input is identical.
        blank_per_action_constant = all(bool((row == row[0]).all().item()) for row in blank_predicted)

        # 2) Wrong current observation: permute current frames among examples, keep the action.
        permutation_cpu = torch.randperm(len(current), generator=torch.Generator().manual_seed(7))
        permutation = permutation_cpu.to(device)
        shuffled_current = current[permutation]
        shuffled_latent = model.encode_online(shuffled_current)
        shuffled_predicted = decode_rows(model.predict(shuffled_latent, actual_actions))
        shuffled_vs_original_next_accuracy = float((shuffled_predicted == next_flat).float().mean().item())
        # Rule outcome for the mismatched state + the action that is actually supplied.
        shuffled_positions = current_positions_np[permutation_cpu.numpy()]
        shuffled_actions = actual_actions_np
        rule_for_pair = np.asarray(
            [advance_position(tuple(int(x) for x in shuffled_positions[i]), int(shuffled_actions[i])) for i in range(len(shuffled_positions))],
            dtype=np.int16,
        )
        rule_for_pair_flat = torch.from_numpy(rule_for_pair[:, 0] * DEFAULT_CONFIG.grid_size + rule_for_pair[:, 1]).to(device)
        shuffled_follows_given_input_accuracy = float((shuffled_predicted == rule_for_pair_flat).float().mean().item())

        # 3) Wrong action: keep the real current frame but replace the action with (action+1)%4.
        wrong_action = (actual_actions + 1) % 4
        wrong_action_predicted = decode_rows(model.predict(online_latent, wrong_action))
        wrong_action_vs_original_next_accuracy = float((wrong_action_predicted == next_flat).float().mean().item())
        wrong_action_rule_flat = torch.from_numpy(
            true_flat_by_action[np.arange(len(actual_actions_np)), wrong_action.cpu().numpy()].astype(np.int16)
        ).to(device)
        wrong_action_follows_supplied_action_accuracy = float((wrong_action_predicted == wrong_action_rule_flat).float().mean().item())

        # 4) Freshly generated trajectories from seeds never used for train or validation.
        fresh_seed_start = 30000
        fresh_seed_count = 500
        fresh = generate_split(range(fresh_seed_start, fresh_seed_start + fresh_seed_count), DEFAULT_CONFIG)
        fresh_obs = torch.from_numpy(fresh["observations"]).to(torch.float32).div_(255.0).unsqueeze(2).to(device)
        fresh_current = fresh_obs[:, :-1].reshape(-1, 1, 32, 32)
        fresh_next = fresh_obs[:, 1:].reshape(-1, 1, 32, 32)
        fresh_actions = torch.from_numpy(fresh["actions"]).long().reshape(-1).to(device)
        fresh_next_flat = torch.from_numpy(
            (fresh["positions"][:, 1:, 0] * DEFAULT_CONFIG.grid_size + fresh["positions"][:, 1:, 1]).reshape(-1)
        ).to(device)
        fresh_latent = model.encode_online(fresh_current)
        fresh_predicted = decode_rows(model.predict(fresh_latent, fresh_actions))
        fresh_position_accuracy = float((fresh_predicted == fresh_next_flat).float().mean().item())
        fresh_target = F.normalize(model.encode_target(fresh_next), dim=-1)
        fresh_candidate_sims = torch.stack(
            [F.normalize(model.predict(fresh_latent, torch.full_like(fresh_actions, a)), dim=-1) for a in range(4)],
            dim=1,
        )
        fresh_action_top1 = float((fresh_candidate_sims * fresh_target[:, None, :]).sum(dim=-1).argmax(dim=1).eq(fresh_actions).float().mean().item())
        fresh_transition_count = len(fresh_actions)

    integrity = {
        "note": "Intervention probes on the frozen model and diagnostic decoder. Actions are an allowed input; the model is never given the next frame, next position or the recorded truth.",
        "blank_observation": {
            "accuracy_vs_true_next": blank_exact_accuracy,
            "unique_predicted_positions": blank_unique_positions,
            "predicted_position_by_action": blank_by_action,
            "per_action_predictions_constant_across_states": bool(blank_per_action_constant),
        },
        "wrong_current_observation": {
            "accuracy_vs_original_true_next": shuffled_vs_original_next_accuracy,
            "accuracy_vs_rule_for_supplied_obs_and_action": shuffled_follows_given_input_accuracy,
        },
        "wrong_action": {
            "accuracy_vs_original_recorded_next": wrong_action_vs_original_next_accuracy,
            "accuracy_vs_rule_for_supplied_action": wrong_action_follows_supplied_action_accuracy,
        },
        "fresh_unseen_seeds": {
            "seed_start": fresh_seed_start,
            "seed_count": fresh_seed_count,
            "transitions": fresh_transition_count,
            "decoded_position_exact_accuracy": fresh_position_accuracy,
            "action_top1_accuracy": fresh_action_top1,
        },
    }

    main_metrics = json.loads((REPORTS_DIR / "m1_2_seed0_metrics.json").read_text(encoding="utf-8"))
    final = main_metrics["final"]
    diagnostics = main_metrics["final_diagnostics"]
    train_config = main_metrics["config"]
    steps_per_epoch = (main_metrics["train_transitions"] + train_config["batch_size"] - 1) // train_config["batch_size"]
    history_keys = [
        "epoch",
        "train_pred_loss",
        "train_var_loss",
        "val_loss",
        "persistence_loss",
        "online_std",
        "online_effective_rank",
        "action_top1_accuracy_when_moved",
        "true_action_cosine_margin",
    ]
    compact_history = [{key: row.get(key) for key in history_keys} for row in main_metrics["history"]]
    training_replay = None
    if TRAINING_REPLAY_JSON.exists():
        replay_payload = json.loads(TRAINING_REPLAY_JSON.read_text(encoding="utf-8"))
        training_replay = {
            "note": replay_payload["note"],
            "readout": replay_payload["readout"],
            "epochs": replay_payload["epochs"],
            # real predicted positions [epoch][validation_transition], recorded action
            "predictions_by_epoch": replay_payload["predictions_by_epoch"],
        }
    m13_models = None
    if M13_MANIFEST_JSON.exists():
        m13_manifest = json.loads(M13_MANIFEST_JSON.read_text(encoding="utf-8"))
        m13_models = m13_manifest["models"]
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
        "training": {
            "optimizer": "Adam",
            "learningRate": train_config["lr"],
            "batchSize": train_config["batch_size"],
            "epochs": train_config["epochs"],
            "stepsPerEpoch": steps_per_epoch,
            "totalSteps": steps_per_epoch * train_config["epochs"],
            "trainTransitions": main_metrics["train_transitions"],
            "evalTransitions": main_metrics["eval_transitions"],
            "elapsedSeconds": main_metrics["elapsed_seconds"],
            "parameterCounts": main_metrics["parameter_counts"],
            "varWeight": train_config["var_weight"],
            "emaDecay": train_config["ema_decay"],
            "latentDim": train_config["latent_dim"],
            "history": compact_history,
        },
        "trainingReplay": training_replay,
        "m13Models": m13_models,
        "decoder": {
            "type": "diagnostic MLP 16-128-128-64, trained only on train target-encoder latents",
            **decoder_stats,
            "validation_predicted_next_exact_accuracy": float(sum(actual_correct) / len(actual_correct)),
            "validation_predicted_next_correct": int(sum(actual_correct)),
            "validation_predicted_next_total": len(actual_correct),
            "validation_counterfactual_all_actions_accuracy": float(counterfactual_correct.mean()),
            "validation_counterfactual_accuracy_by_action": [float(counterfactual_correct[:, a].mean()) for a in range(4)],
        },
        "integrity": integrity,
        "gridSize": DEFAULT_CONFIG.grid_size,
        "stepsPerTrajectory": DEFAULT_CONFIG.trajectory_length,
        "seeds": validation["seeds"].tolist(),
        "currentPositions": current_flat.cpu().tolist(),
        "actions": actual_actions.cpu().tolist(),
        "nextPositions": next_flat.cpu().tolist(),
        "predictedPositions": prediction_rows,
    }
    summary_data = {
        k: v
        for k, v in data.items()
        if k not in ("currentPositions", "actions", "nextPositions", "predictedPositions", "trainingReplay")
    }
    if training_replay is not None:
        summary_data["trainingReplaySummary"] = {
            "note": training_replay["note"],
            "readout": training_replay["readout"],
            "epochs": training_replay["epochs"],
        }
    SUMMARY_JSON.write_text(json.dumps(summary_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
    print("--- anti-leakage / causal dependence probes ---")
    print(f"blank observation + action: exact position accuracy={100 * blank_exact_accuracy:.2f}% | unique decoded positions={blank_unique_positions} | per-action constant={blank_per_action_constant} | by action={blank_by_action}")
    print(f"wrong current observation (permuted, action kept): vs original next={100 * shuffled_vs_original_next_accuracy:.2f}% | vs rule for supplied obs+action={100 * shuffled_follows_given_input_accuracy:.2f}%")
    print(f"wrong action (action+1 mod 4): vs original next={100 * wrong_action_vs_original_next_accuracy:.2f}% | vs rule for supplied action={100 * wrong_action_follows_supplied_action_accuracy:.2f}%")
    print(f"fresh unseen trajectories (seeds {fresh_seed_start}..{fresh_seed_start + fresh_seed_count - 1}, {fresh_transition_count} transitions): decoded position accuracy={100 * fresh_position_accuracy:.2f}% | action top1={100 * fresh_action_top1:.2f}%")
    if training_replay is not None:
        replay_acc = training_replay["readout"]["validation_predicted_next_accuracy_by_epoch"]
        print(f"training replay: {len(training_replay['predictions_by_epoch'])} epochs x {len(training_replay['predictions_by_epoch'][0])} validation transitions | same-epoch prototype-readout accuracy epoch0={100 * replay_acc[0]:.2f}% -> epoch30={100 * replay_acc[-1]:.2f}%")
    if m13_models is not None:
        print(f"M1.3 models embedded: {len(m13_models)} independent runs | distinct checkpoint sha256={len({m['checkpoint']['sha256'] for m in m13_models})}")
    print(f"wrote {DATA_JS.relative_to(EXPERIMENT_DIR.parents[1])} ({DATA_JS.stat().st_size} bytes)")
    print(f"wrote {SUMMARY_JSON.relative_to(EXPERIMENT_DIR.parents[1])} ({SUMMARY_JSON.stat().st_size} bytes)")
    print("reminder: positions are a diagnostic readout of predicted latents, not generated pixels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
