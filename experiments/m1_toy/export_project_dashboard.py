"""Build the data behind the offline project dashboard (experiments/m1_toy/index.html).

The dashboard is a read-only view over the committed reports/JSON. It does not
change model artifacts. Run after the relevant stage exports:
    .venv\\Scripts\\python.exe -m experiments.m1_toy.export_project_dashboard
"""

from __future__ import annotations

from datetime import datetime
import json

from .config import EXPERIMENT_DIR, REPORTS_DIR


DATA_JS = EXPERIMENT_DIR / "project_dashboard_data.js"


def _read(name: str):
    return json.loads((REPORTS_DIR / name).read_text(encoding="utf-8"))


def main() -> int:
    m0 = _read("m0_check_result.json")
    m11 = _read("m1_1_data_summary.json")
    m12 = _read("m1_2_seed0_metrics.json")
    m13 = _read("m1_3_results.json")
    m14 = _read("m1_4_results.json")
    manifest = _read("m1_3_model_manifest.json")
    m15 = _read("m1_5_results.json")
    manifest15 = _read("m1_5_model_manifest.json")
    m20 = _read("m2_0_results.json")
    m21 = _read("m2_1_results.json")
    m22_dataset = _read("m2_2_dataset.json")
    m22_dynamics = _read("m2_2_dynamics_results.json")
    m22c = _read("m2_2c_pixel_results.json")
    m22d = _read("m2_2d_probe_results.json")
    m22e_train = _read("m2_2e_grounded_results.json")
    m22e_probe = _read("m2_2e_probe_results.json")
    m22f_train = _read("m2_2f_current_results.json")
    m22f_probe = _read("m2_2f_probe_results.json")
    m22f_l01_train = _read("m2_2f_l01_exploratory_results.json")
    m22f_l01_probe = _read("m2_2f_l01_exploratory_probe_results.json")
    m22g_train = _read("m2_2g_wide_results.json")
    m22g_probe = _read("m2_2g_wide_probe_results.json")
    m22h_train = _read("m2_2h_frozen_results.json")
    m22h_probe = _read("m2_2h_frozen_probe_results.json")
    m22i_train = _read("m2_2i_residual_results.json")
    m22i_probe = _read("m2_2i_residual_probe_results.json")
    m23_main = _read("m2_3_state_mpc_results.json")
    m23_full = _read("m2_3_full_horizon_results.json")
    m23_sticky = _read("m2_3_sticky_full_horizon_results.json")
    m23_replay = _read("m2_3_replay_meta.json")
    m24_train = _read("m2_4_skill_policy_results.json")
    m24_closed = _read("m2_4_policy_closed_loop_results.json")
    m24_full = _read("m2_4_policy_full_horizon_results.json")
    m24_replay = _read("m2_4_replay_meta.json")
    m25_data = _read("m2_5_counterfactual_dataset.json")
    m25_train = _read("m2_5_counterfactual_state_results.json")
    m25_greedy = _read("m2_5_jepa_greedy_from_home_results.json")
    m26_gated = _read("m2_6_gated_jepa_results.json")
    m27_readiness_data = _read("m2_7_lift_readiness_dataset.json")
    m27_readiness_train = _read("m2_7_readiness_results.json")
    m27_readiness_closed = _read("m2_7_learned_readiness_closed_loop_results.json")
    m28_dataset = _read("m2_8_absolute_readiness_dataset.json")
    m28_train = _read("m2_8_absolute_readiness_results.json")
    m28_closed = _read("m2_8_absolute_readiness_closed_loop_results.json")
    m29_dataset = _read("m2_9_policy_dataset.json")
    m29_train = _read("m2_9_policy_train_results.json")
    m29_heldout = _read("m2_9_learned_policy_heldout_results.json")
    m29_seen = _read("m2_9_learned_policy_seen_results.json")
    m28_audit = _read("m2_8_independent_verification.json")
    m28_audit_loop = _read("m2_8_independent_verification_closed_loop_results.json")
    m210_value = _read("m2_10_value_results.json")
    m210_heldout = _read("m2_10_jepa_assisted_heldout_results.json")
    m210_seen = _read("m2_10_jepa_assisted_seen_results.json")
    m211_multistep = _read("m2_11_multistep_results.json")
    m211_heldout = _read("m2_11_multistep_jepa_heldout_results.json")
    m211_seen = _read("m2_11_multistep_jepa_seen_results.json")
    m212_prior = _read("m2_12_latent_action_results.json")
    m212_heldout = _read("m2_12_beam_mpc_heldout_results.json")
    m212_seen = _read("m2_12_beam_mpc_seen_results.json")
    payload = {
        "generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "m0": {
            "result": m0["result"],
            "python": m0["python_version"],
            "torch": m0["torch_version"],
            "cudaAvailable": m0["cuda_available"],
            "gpuName": m0["gpu_name"],
            "vramGib": m0["total_vram_gib"],
            "timestamp": m0["timestamp"],
        },
        "m11": {
            "protocol": m11["protocol_version"],
            "config": m11["config"],
            "train": m11["splits"]["train"],
            "validation": m11["splits"]["validation"],
            "checks": m11["checks"],
        },
        "m12": {
            "config": m12["config"],
            "parameterCounts": m12["parameter_counts"],
            "elapsedSeconds": m12["elapsed_seconds"],
            "final": {
                k: m12["final"][k]
                for k in (
                    "val_loss",
                    "persistence_loss",
                    "online_std",
                    "online_effective_rank",
                    "action_top1_accuracy",
                    "action_top1_accuracy_when_moved",
                    "true_action_cosine_margin",
                )
            },
            "diagnostics": m12["final_diagnostics"],
        },
        "m13": {
            "horizons": m13["horizons"],
            "seeds": m13["seeds"],
            "aggregate": m13["aggregate"],
            "per_seed": m13["per_seed"],
            "gates": m13["gates"],
            "m1_pass": m13["m1_pass"],
            "models": manifest["models"],
        },
        "m14": {
            "status": m14["status"],
            "protocol": m14["protocol"],
            "aggregate": m14["aggregate"],
            "per_seed": m14["per_seed"],
            "checks": m14["checks"],
        },
        "m15": {
            "protocol": m15["protocol"],
            "aggregate": m15["aggregate"],
            "per_seed": m15["per_seed"],
            "gates": m15["gates"],
            "m15_success": m15["m15_success"],
            "action_vs_unit_ignore": m15["action_vs_unit_ignore"],
            "references": m15["references"],
            "models": manifest15["models"],
        },
        "m20": m20,
        "m21": m21,
        "m22": {"dataset": m22_dataset, "dynamics": m22_dynamics},
        "m22c": m22c,
        "m22d": m22d,
        "m22e": {"train": m22e_train, "probe": m22e_probe},
        "m22f": {"train": m22f_train, "probe": m22f_probe, "exploratory_train": m22f_l01_train, "exploratory_probe": m22f_l01_probe},
        "m22g": {"train": m22g_train, "probe": m22g_probe},
        "m22h": {"train": m22h_train, "probe": m22h_probe},
        "m22i": {"train": m22i_train, "probe": m22i_probe},
        "m23": {"main": m23_main, "full_horizon": m23_full, "sticky_full_horizon": m23_sticky, "replay": m23_replay},
        "m24": {"train": m24_train, "closed_loop": m24_closed, "full_horizon": m24_full, "replay": m24_replay},
        "m25": {"dataset": m25_data, "train": m25_train, "greedy": m25_greedy},
        "m26": {"gated": m26_gated},
        "m27": {"dataset": m27_readiness_data, "train": m27_readiness_train, "closed_loop": m27_readiness_closed},
        "m28": {"dataset": m28_dataset, "train": m28_train, "closed_loop": m28_closed},
        "m29": {"dataset": m29_dataset, "train": m29_train, "heldout": m29_heldout, "seen": m29_seen},
        "m28_audit": {"audit": m28_audit, "closed_loop": m28_audit_loop},
        "m210": {"value": m210_value, "heldout": m210_heldout, "seen": m210_seen},
        "m211": {"multistep": m211_multistep, "heldout": m211_heldout, "seen": m211_seen},
        "m212": {"prior": m212_prior, "heldout": m212_heldout, "seen": m212_seen},
    }
    DATA_JS.write_text(
        "window.PROJECT_DASHBOARD_DATA = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"wrote {DATA_JS} ({DATA_JS.stat().st_size} bytes)")
    print(f"M0={payload['m0']['result']} | M1.3 m1_pass={payload['m13']['m1_pass']} | models={len(payload['m13']['models'])} | M1.5 success={payload['m15']['m15_success']} | M1.5 models={len(payload['m15']['models'])}")
    print(f"M2.0 simulator={payload['m20']['simulator']['name']} {payload['m20']['simulator']['version']} | all_success={payload['m20']['all_success']}")
    print(f"M2.1 scripted grasp: {payload['m21']['success_count']}/{payload['m21']['num_trials']} | rate={payload['m21']['success_rate']}")
    print(f"M2.2 dataset: {payload['m22']['dataset']['num_train']}+{payload['m22']['dataset']['num_val']} trajectories, success={payload['m22']['dataset']['success_rate']:.3f}; state-latent action NMSE={payload['m22']['dynamics']['mean_action_nmse']:.6f}, persistence={payload['m22']['dynamics']['mean_persistence_target_nmse']:.6f}")
    print(f"M2.2c pixel-JEPA: action NMSE={payload['m22c']['mean_action_nmse']:.6f}, persistence={payload['m22c']['mean_persistence_target_nmse']:.6f}, all_action_better={payload['m22c']['all_action_better_than_persistence']}")
    print(f"M2.2d probe mean R2 state/pixel action-pred={payload['m22d']['aggregated']['state:action_predicted']['mean_r2']:.3f}/{payload['m22d']['aggregated']['pixel:action_predicted']['mean_r2']:.3f}")
    print(f"M2.2e grounded pixel: JEPA action/persistence={payload['m22e']['train']['mean_action_nmse']:.6f}/{payload['m22e']['train']['mean_persistence_target_nmse']:.6f}; probe pixel action R2={payload['m22e']['probe']['aggregated']['pixel:action_predicted']['mean_r2']:.3f}")
    print(f"M2.2f current-only grounding: JEPA action/persistence={payload['m22f']['train']['mean_action_nmse']:.6f}/{payload['m22f']['train']['mean_persistence_target_nmse']:.6f}; probe pixel action R2={payload['m22f']['probe']['aggregated']['pixel:action_predicted']['mean_r2']:.3f}; exploratory R2={payload['m22f']['exploratory_probe']['aggregated']['pixel:action_predicted']['mean_r2']:.3f}")
    for tag in ("m22g", "m22h", "m22i"):
        print(f"{tag.upper()} structure attempt: action/persistence={payload[tag]['train']['mean_action_nmse']:.6f}/{payload[tag]['train']['mean_persistence_target_nmse']:.6f}; probe pixel action R2={payload[tag]['probe']['aggregated']['pixel:action_predicted']['mean_r2']:.3f}")
    print(f"M2.3 state closed-loop pilot: success={payload['m23']['main']['successes']}/{payload['m23']['main']['num_runs']} decisions={payload['m23']['main']['mean_decisions']:.1f} gain={payload['m23']['main']['mean_final_gain_cm']:.2f}cm | full {payload['m23']['full_horizon']['successes']}/{payload['m23']['full_horizon']['num_runs']} | sticky {payload['m23']['sticky_full_horizon']['successes']}/{payload['m23']['sticky_full_horizon']['num_runs']}")
    print(f"M2.4 live window training + clocked BC policy: mean val_acc={payload['m24']['train']['mean_val_accuracy']*100:.2f}% | from-home success={payload['m24']['closed_loop']['successes']}/{payload['m24']['closed_loop']['num_runs']} gain={payload['m24']['closed_loop']['mean_final_gain_cm']:.2f}cm decisions={payload['m24']['closed_loop']['mean_decisions']:.1f} | full {payload['m24']['full_horizon']['successes']}/{payload['m24']['full_horizon']['num_runs']}")
    print(f"M2.5 counterfactual state world model: branches={payload['m25']['dataset']['total_transitions']} actionNMSE={payload['m25']['train']['mean_action_nmse']:.6f} vs persistence={payload['m25']['train']['mean_persistence_target_nmse']:.6f}; simple greedy from-home={payload['m25']['greedy']['successes']}/{payload['m25']['greedy']['num_runs']}")
    print(f"M2.6 safety-gated JEPA from-home planner: {payload['m26']['gated']['successes']}/{payload['m26']['gated']['num_runs']} success; mean decisions={payload['m26']['gated']['mean_decisions']:.1f}; mean gain={payload['m26']['gated']['mean_final_gain_cm']:.2f}cm")
    print(f"M2.7 LiftReadinessNet MLP: train_pos={payload['m27']['dataset']['train']['positives']}/{payload['m27']['dataset']['train']['n']} val_acc={payload['m27']['train']['mean_val_accuracy']*100:.2f}% AUC={payload['m27']['train']['mean_val_roc_auc']:.4f}; from-home learned gate={payload['m27']['closed_loop']['successes']}/{payload['m27']['closed_loop']['num_runs']} decisions={payload['m27']['closed_loop']['mean_decisions']:.1f} gain={payload['m27']['closed_loop']['mean_final_gain_cm']:.2f}cm")
    print(f"M2.8 absolute-success readiness: train_pos={payload['m28']['dataset']['train']['positives']}/{payload['m28']['dataset']['train']['n']} val_acc={payload['m28']['train']['mean_val_accuracy']*100:.2f}%; from-home={payload['m28']['closed_loop']['successes']}/{payload['m28']['closed_loop']['num_runs']} decisions={payload['m28']['closed_loop']['mean_decisions']:.1f} gain={payload['m28']['closed_loop']['mean_final_gain_cm']:.2f}cm")
    print(f"M2.9 SkillGateNet MLP state23->4 actions: train_n={payload['m29']['dataset']['train']['n']} val_acc={payload['m29']['train']['mean_val_accuracy']*100:.2f}%; held-out positions={payload['m29']['heldout']['successes']}/{payload['m29']['heldout']['num_runs']} seen={payload['m29']['seen']['successes']}/{payload['m29']['seen']['num_runs']}")
    print(f"M2.8 independent audit: {sum(payload['m28_audit']['audit']['checks'].values())}/{len(payload['m28_audit']['audit']['checks'])} checks passed; fresh from-home loop={payload['m28_audit']['closed_loop']['successes']}/{payload['m28_audit']['closed_loop']['num_runs']}")
    print(f"M2.12 beam MPC: prior_acc={payload['m212']['prior']['mean_val_acc']*100:.2f}% heldout={payload['m212']['heldout']['successes']}/{payload['m212']['heldout']['num_runs']} total={payload['m212']['heldout']['total_decisions']} seen={payload['m212']['seen']['successes']}/{payload['m212']['seen']['num_runs']} total={payload['m212']['seen']['total_decisions']} changed={payload['m212']['heldout']['changed_from_gate_total']+payload['m212']['seen']['changed_from_gate_total']}")
    print(f"M2.11 multistep predictor: hgt1_all_improved={payload['m211']['multistep']['all_horizons_gt1_improved_all_seeds']} one_step_threshold_passed={payload['m211']['multistep']['one_step_not_degraded_gt_1p5x_all_seeds']} heldout={payload['m211']['heldout']['successes']}/{payload['m211']['heldout']['num_runs']} seen={payload['m211']['seen']['successes']}/{payload['m211']['seen']['num_runs']} total_decisions={payload['m211']['heldout']['total_decisions']+payload['m211']['seen']['total_decisions']}")
    print(f"M2.10 JEPA-assisted candidate scoring: value_acc={payload['m210']['value']['mean_val_accuracy']*100:.2f}% heldout={payload['m210']['heldout']['successes']}/{payload['m210']['heldout']['num_runs']} changed={payload['m210']['heldout']['jepa_changed_decisions_total']}/{payload['m210']['heldout']['total_decisions']} seen={payload['m210']['seen']['successes']}/{payload['m210']['seen']['num_runs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
