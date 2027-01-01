"""Independent audit of saved M2.8 LiftReadinessNet checkpoints and data split.

Reads the already-trained weights and saved JSON, reloads each checkpoint, checks
hashes, train/val isolation by source episode seed, train-only normalization,
row alignment, and recomputes validation metrics on the 5,760 val states.
Writes an audit JSON; does not train or modify checkpoints.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .reach_baseline import REPORTS_DIR, ROOT
from .train_m2_7_readiness import LiftReadinessNet, binary_metrics


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    torch.set_num_threads(4)
    branch = np.load(ROOT / "experiments/m2_sim/data/m2_5_counterfactual_transitions.npz", allow_pickle=False)
    labels_path = ROOT / "experiments/m2_sim/data/m2_8_absolute_readiness_labels.npz"
    labels = np.load(labels_path, allow_pickle=False)
    ep = np.load(ROOT / "experiments/m2_sim/data/m2_2_trajectories.npz", allow_pickle=False)
    meta = json.loads((REPORTS_DIR / "m2_2_dataset.json").read_text(encoding="utf-8"))
    train_seeds = sorted(int(x) for x in meta["train_seeds"]); val_seeds = sorted(int(x) for x in meta["val_seeds"])
    X = branch["next_states"].astype(np.float32); y = labels["success"].astype(np.float32); tr = labels["is_train"].astype(bool)
    src = branch["source_seed"].astype(np.int64); is_train_branch = branch["is_train"].astype(bool); eps = ep["obs"]; ep_seeds = ep["seeds"].astype(np.int64)
    checks = {}
    checks["label_source_seed_array_equals_branch"] = bool(np.array_equal(src, labels["source_seed"].astype(np.int64)))
    checks["label_split_mask_equals_branch"] = bool(np.array_equal(tr, is_train_branch))
    expected_tr = np.isin(src, train_seeds); expected_va = np.isin(src, val_seeds)
    checks["branch_rows_by_m2_2_episode_train_seeds"] = bool(np.array_equal(tr, expected_tr))
    checks["no_train_val_seed_overlap"] = len(set(train_seeds) & set(val_seeds)) == 0
    checks["all_rows_use_known_episode_seeds"] = bool((expected_tr | expected_va).all())
    # Each source episode is wholly in one split: no source_seed appears on both sides.
    tr_seen = set(int(x) for x in np.unique(src[tr])); va_seen = set(int(x) for x in np.unique(src[~tr]))
    checks["source_episode_sets_disjoint"] = len(tr_seen & va_seen) == 0
    checks["train_source_seed_count_48"] = len(tr_seen) == len(train_seeds) == 48
    checks["val_source_seed_count_16"] = len(va_seen) == len(val_seeds) == 16
    checks["train_rows_17280_val_rows_5760"] = (int(tr.sum()), int((~tr).sum())) == (17280, 5760)
    # Every episode has exactly 90 states x 4 actions = 360 branch transitions.
    per_seed = {int(s): int((src == s).sum()) for s in tr_seen | va_seen}
    checks["each_episode_360_rows_in_one_split"] = all(v == 360 for v in per_seed.values()) and len(per_seed) == 64
    # Check no identical 23-d state vectors straddle the split boundary.
    train_set = {row.tobytes() for row in X[tr]}; val_set = {row.tobytes() for row in X[~tr]}
    overlap = len(train_set & val_set)
    checks["no_identical_state_vector_cross_split"] = overlap == 0
    checks["states_are_next_states_from_branch_data"] = bool(X.shape == (23040, 23) and np.isfinite(X).all())
    # Recompute validation metrics from saved weights; also verify train-only normalization stats.
    results_path = REPORTS_DIR / "m2_8_absolute_readiness_results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    train_mean = X[tr].mean(0); train_std = X[tr].std(0).clip(1e-3); all_mean = X.mean(0); all_std = X.std(0).clip(1e-3)
    rows = []
    for seed, saved in zip([0, 1, 2], results["results"]):
        ckpt_path = ROOT / "experiments/m2_sim/runs/m2_8_abs_readiness" / f"m2_7_lift_readiness_seed{seed}.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        h = sha(ckpt_path); h_ok = (h == saved["checkpoint_sha256"]); size_ok = (ckpt_path.stat().st_size == saved["checkpoint_bytes"])
        mean_ck = ck["state_mean"].numpy(); std_ck = ck["state_std"].numpy()
        mean_train_only = bool(np.allclose(mean_ck, train_mean, atol=1e-6, rtol=1e-5)); std_train_only = bool(np.allclose(std_ck, train_std, atol=1e-6, rtol=1e-5))
        mean_not_all = bool(not np.allclose(mean_ck, all_mean, atol=1e-6)); std_not_all = bool(not np.allclose(std_ck, all_std, atol=1e-6))
        cfg_ok = ck["config"] == {"in_dim": 23, "hidden": 64} and ck["seed"] == seed
        model = LiftReadinessNet(23, 64); model.load_state_dict(ck["state_dict"]); model.eval()
        with torch.no_grad():
            xval = torch.from_numpy((X[~tr] - mean_ck) / std_ck); logits = model(xval).numpy()
        m = binary_metrics(logits, y[~tr].astype(np.int64))
        metric_keys = ["accuracy", "balanced_accuracy", "roc_auc", "tpr_recall", "tnr_specificity", "precision", "f1", "confusion"]
        recomputed = {"accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"], "roc_auc": m["roc_auc"], "tpr_recall": m["tpr_recall"], "tnr_specificity": m["tnr_specificity"], "precision": m["precision"], "f1": m["f1"], "confusion": m["confusion"]}
        metric_match = {k: bool(recomputed[k] == saved["val"][k] if isinstance(recomputed[k], dict) else abs(recomputed[k] - saved["val"][k]) < 1e-12) for k in metric_keys}
        params = int(sum(p.numel() for p in model.parameters()))
        rows.append({"seed": seed, "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"), "checkpoint_sha256": h, "checkpoint_sha256_matches_results_json": bool(h_ok), "checkpoint_bytes_matches": bool(size_ok), "config_matches": bool(cfg_ok), "config": ck["config"], "param_count": params, "normalization_mean_matches_train_only": mean_train_only, "normalization_std_matches_train_only": std_train_only, "normalization_differs_from_all_data_mean": mean_not_all, "normalization_differs_from_all_data_std": std_not_all, "recomputed_val_metrics": recomputed, "saved_val_metrics_match_recomputed": metric_match, "val_rows_recomputed": int((~tr).sum())})
        print(f"seed {seed}: sha256_ok={h_ok} bytes_ok={size_ok} cfg_ok={cfg_ok} params={params} mean_train_only={mean_train_only} std_train_only={std_train_only} val_acc_saved={saved['val']['accuracy']:.8f} val_acc_recomputed={m['accuracy']:.8f} all_metrics_match={all(metric_match.values())}", flush=True)
    checks["all_checkpoint_hashes_match_json"] = all(x["checkpoint_sha256_matches_results_json"] for x in rows)
    checks["all_checkpoint_configs_params_match"] = all(x["config_matches"] and x["param_count"] == 5761 for x in rows)
    checks["all_checkpoints_use_train_only_mean_and_std"] = all(x["normalization_mean_matches_train_only"] and x["normalization_std_matches_train_only"] for x in rows)
    checks["all_recomputed_validation_metrics_match_json"] = all(all(x["saved_val_metrics_match_recomputed"].values()) for x in rows)
    checks["results_train_val_counts_match"] = results["train_n"] == 17280 and results["val_n"] == 5760 and results["epochs"] == 40 and results["params"] == 5761
    # Checkpoints of the JEPA state world model are separate and not loaded by this verification of readiness.
    jepa_files = []
    for s in [0, 1, 2]:
        jp = ROOT / "experiments/m2_sim/runs" / f"m2_5_counterfactual_state_jepa_seed{s}.pt"
        jepa_files.append({"seed": s, "path": str(jp.relative_to(ROOT)).replace("\\", "/"), "exists": jp.exists(), "bytes": jp.stat().st_size if jp.exists() else 0, "sha256": sha(jp) if jp.exists() else None})
    payload = {"stage": "M2.8-independent-verification", "read_only": True, "checks": checks, "all_checks_passed": bool(all(checks.values())), "dataset": {"train_n": int(tr.sum()), "val_n": int((~tr).sum()), "train_positives": int(y[tr].sum()), "val_positives": int(y[~tr].sum()), "train_source_seeds": train_seeds, "val_source_seeds": val_seeds, "train_source_seed_count": len(tr_seen), "val_source_seed_count": len(va_seen), "train_val_source_seed_intersection": sorted(tr_seen & va_seen), "rows_per_episode": {"min": min(per_seed.values()), "max": max(per_seed.values())}, "unique_train_rows": len(train_set), "unique_val_rows": len(val_set), "identical_state_overlap_train_val": overlap, "label_source_arrays_aligned": bool(np.array_equal(src, labels["source_seed"].astype(np.int64)) and np.array_equal(tr, labels["is_train"].astype(bool)))}, "normalization": {"train_only_mean_first3": train_mean[:3].tolist(), "train_only_std_first3": train_std[:3].tolist(), "all_data_mean_first3": all_mean[:3].tolist(), "all_data_std_first3": all_std[:3].tolist(), "note": "checkpoint stats equal train-only stats and differ from all-data stats"}, "results_json": {"path": str(results_path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(results_path), "saved_mean_val_accuracy": results["mean_val_accuracy"], "recomputed_mean_val_accuracy": float(np.mean([r["recomputed_val_metrics"]["accuracy"] for r in rows])), "saved_mean_val_roc_auc": results["mean_val_roc_auc"], "recomputed_mean_val_roc_auc": float(np.mean([r["recomputed_val_metrics"]["roc_auc"] for r in rows]))}, "checkpoints": rows, "jepa_world_model_checkpoints_not_used_by_readiness_gate": jepa_files}
    out = REPORTS_DIR / "m2_8_independent_verification.json"; out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("CHECKS", len(checks), "passed", sum(bool(v) for v in checks.values()), "all", payload["all_checks_passed"])
    print("split seeds", len(train_seeds), len(val_seeds), "overlap", sorted(set(train_seeds) & set(val_seeds)), "rows per ep", min(per_seed.values()), max(per_seed.values()), "identical-state overlap", overlap)
    print("mean accuracy saved/recomputed", results["mean_val_accuracy"], payload["results_json"]["recomputed_mean_val_accuracy"])
    print("wrote", out.relative_to(ROOT))
    return 0 if payload["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
