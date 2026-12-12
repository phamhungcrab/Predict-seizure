"""Phase 05.1 Wave 1C tests: semantic A/B aggregation guards, fold-local nested selection,
and zero-retraining entropy mechanism & threshold non-stationarity analyzer."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import yaml

from scripts.analyze_phase05_1_entropy_and_thresholds import main as analyzer_main
from scripts.run_phase05_suite import assert_fold_local_dev_outer_disjoint
from src.evaluation.apt import APTConfig
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig
from src.evaluation.metrics import (
    AggregationValidationError,
    validate_and_aggregate_fold_directories,
)
from src.evaluation.validator import OuterTestLeakageError, PredictionBundleValidator
from src.repro.seed import SeedManager
from src.training.engine import TrainingEngine, TrainingEngineConfig
from src.training.inference import StreamingInferenceConfig, StreamingInferenceEngine
from tests.test_phase05_orchestration_and_notebooks import (
    _build_tiny_phase05_workspace,
    _write_synthetic_prediction_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE_SCRIPT = REPO_ROOT / "scripts" / "run_phase05_suite.py"


def _copy_and_mutate_eval_manifest(
    src_eval_dir: Path,
    dst_eval_dir: Path,
    mutations: dict[str, Any],
    *,
    remove_keys: tuple[str, ...] = (),
) -> Path:
    """Copy a completed fold evaluation directory and mutate evaluation_manifest.json."""
    shutil.copytree(src_eval_dir, dst_eval_dir)
    man_path = dst_eval_dir / "evaluation" / "evaluation_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    for k in remove_keys:
        man.pop(k, None)
    man.update(mutations)
    man_path.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dst_eval_dir


def test_01_semantic_ab_aggregation_guards_and_legacy_compat(tmp_path: Path) -> None:
    """Verify validate_and_aggregate_fold_directories rejects mixed Branch A/B, causality, sfreq, and decimation."""
    ws = _build_tiny_phase05_workspace(
        tmp_path,
        patient_id="ag51",
        experiment_id="phase05_1_guard_test",
        create_shards=False,
    )
    reader = ws["reader"]
    rng = np.random.default_rng(5101)

    eval_cfg = Phase04EvaluationConfig(
        protocol_id="A1",
        preictal_horizon_s=120.0,
        sph_s=20.0,
        window_s=10.0,
        step_s=5.0,
        calibration_method="temperature_scaling",
        calibration_fit_role="inner_validation",
        calibration_min_class_n=3,
        calibration_min_range=0.01,
        apt=APTConfig(interictal_fa_pct=5.0, min_interictal_samples=5, fp_window_s=20.0, suppression_s=30.0),
        ltt=LTTConfig(
            alpha=0.10,
            delta=0.10,
            observation_unit="window_naive_iid",
            grid_mode="fixed_uniform",
            grid_size=51,
            fp_window_s=20.0,
            suppression_s=30.0,
        ),
    )

    fold_dirs: list[Path] = []
    for fid in (0, 1):
        f_spec = reader.load_fold(fid)
        p_dir = _write_synthetic_prediction_bundle(
            tmp_path / "preds" / f"fold_{fid}",
            fold=f_spec,
            experiment_id=ws["experiment_id"],
            model_id="cnn_tcn",
            rng=rng,
        )
        # Enrich prediction manifest with Phase 05.1 semantic fields
        pm_path = p_dir / "predictions_manifest.sha256.json"
        pm = json.loads(pm_path.read_text(encoding="utf-8"))
        pm["branch_mode"] = "branch_a_offline"
        pm["filter_causality"] = "offline_zero_phase_non_causal"
        pm["temporal_sfreq_hz"] = 256.0
        pm["representation_mode"] = "raw_256hz"
        pm["broadband_decimate_256_to_128hz"] = False
        pm["preprocessing_semantic_fingerprint"] = "a" * 64
        pm_path.write_text(json.dumps(pm, indent=2), encoding="utf-8")

        bundle = PredictionBundleValidator.validate_directory(
            p_dir,
            split_fold=f_spec,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode="countdown",
            verify_checksums=True,
            strict=True,
        )
        out_dir = tmp_path / "evals" / f"fold_{fid}"
        Phase04Evaluator(config=eval_cfg, output_dir=out_dir).evaluate_bundle(
            bundle,
            seizure_events=ws["events"],
            outer_test_event_ids=f_spec.role_event_ids["outer_test"],
            calibration_event_ids=f_spec.role_event_ids["calibration"],
            methods=("apt",),
            total_protocol_folds=reader.n_folds,
        )
        fold_dirs.append(out_dir)

    # 1. Clean matching folds aggregate cleanly (partial 2/4)
    agg_ok = validate_and_aggregate_fold_directories(
        fold_dirs, split_reader=reader, method="apt", allow_partial=True, require_full_patient=False
    )
    assert agg_ok["aggregation_status"] == "PARTIAL"
    assert agg_ok["branch_mode"] == "branch_a_offline"
    assert agg_ok["filter_causality"] == "offline_zero_phase_non_causal"
    assert agg_ok["heterogeneous_nested_fold_configs"] is False

    # 2. Mixed Branch A offline vs Branch B causal REJECTED even with identical experiment_id & representation_mode
    f1_branch_b = _copy_and_mutate_eval_manifest(
        fold_dirs[1],
        tmp_path / "mut_branch_b",
        {
            "branch_mode": "branch_b_causal_streaming",
            "filter_causality": "causal_forward_only",
        },
    )
    with pytest.raises(AggregationValidationError, match="branch_mode|filter_causality"):
        validate_and_aggregate_fold_directories([fold_dirs[0], f1_branch_b], method="apt", allow_partial=True)
    # Even heterogeneous nested aggregation MUST reject mixed Branch A / Branch B!
    with pytest.raises(AggregationValidationError, match="branch_mode|filter_causality"):
        validate_and_aggregate_fold_directories(
            [fold_dirs[0], f1_branch_b],
            method="apt",
            allow_partial=True,
            allow_heterogeneous_nested_fold_configs=True,
        )

    # 3. Mixed filter_causality alone REJECTED
    f1_causal = _copy_and_mutate_eval_manifest(
        fold_dirs[1],
        tmp_path / "mut_causality",
        {"filter_causality": "causal_forward_only"},
    )
    with pytest.raises(AggregationValidationError, match="filter_causality"):
        validate_and_aggregate_fold_directories([fold_dirs[0], f1_causal], method="apt", allow_partial=True)

    # 4. Mixed temporal_sfreq_hz (256 Hz vs 128 Hz) REJECTED even with identical experiment_id & representation_mode
    f1_128hz = _copy_and_mutate_eval_manifest(
        fold_dirs[1],
        tmp_path / "mut_sfreq",
        {"temporal_sfreq_hz": 128.0},
    )
    with pytest.raises(AggregationValidationError, match="temporal_sfreq_hz"):
        validate_and_aggregate_fold_directories([fold_dirs[0], f1_128hz], method="apt", allow_partial=True)

    # 5. Mixed broadband_decimate_256_to_128hz / preprocessing_semantic_fingerprint REJECTED
    f1_decim = _copy_and_mutate_eval_manifest(
        fold_dirs[1],
        tmp_path / "mut_decim",
        {"broadband_decimate_256_to_128hz": True, "preprocessing_semantic_fingerprint": "b" * 64},
    )
    with pytest.raises(
        AggregationValidationError,
        match="broadband_decimate_256_to_128hz|preprocessing_semantic_fingerprint",
    ):
        validate_and_aggregate_fold_directories([fold_dirs[0], f1_decim], method="apt", allow_partial=True)

    # 6. Historical Phase 05 v4.1.0 manifests (lacking Phase 05.1 semantic fields) remain 100% compatible!
    legacy_drop = (
        "branch_mode",
        "filter_causality",
        "temporal_sfreq_hz",
        "broadband_decimate_256_to_128hz",
        "preprocessing_semantic_spec",
        "preprocessing_semantic_fingerprint",
    )
    f0_legacy = _copy_and_mutate_eval_manifest(fold_dirs[0], tmp_path / "leg0", {}, remove_keys=legacy_drop)
    f1_legacy = _copy_and_mutate_eval_manifest(fold_dirs[1], tmp_path / "leg1", {}, remove_keys=legacy_drop)
    agg_leg = validate_and_aggregate_fold_directories(
        [f0_legacy, f1_legacy], split_reader=reader, method="apt", allow_partial=True
    )
    assert agg_leg["aggregation_status"] == "PARTIAL"

    # 7. Heterogeneous per-fold selected models rejected by default, allowed ONLY with explicit nested flag
    f1_other_model = _copy_and_mutate_eval_manifest(
        fold_dirs[1],
        tmp_path / "mut_other_model",
        {"model_id": "cnn_bilstm", "experiment_id": "phase05_1_other_cand"},
    )
    with pytest.raises(AggregationValidationError, match="model_id|experiment_id"):
        validate_and_aggregate_fold_directories([fold_dirs[0], f1_other_model], method="apt", allow_partial=True)
    agg_nested = validate_and_aggregate_fold_directories(
        [fold_dirs[0], f1_other_model],
        split_reader=reader,
        method="apt",
        allow_partial=True,
        allow_heterogeneous_nested_fold_configs=True,
    )
    assert agg_nested["heterogeneous_nested_fold_configs"] is True
    assert agg_nested["per_fold_selected_configs"]["0"]["model_id"] == "cnn_tcn"
    assert agg_nested["per_fold_selected_configs"]["1"]["model_id"] == "cnn_bilstm"


def test_02_fold_local_nested_selection_zero_outer_test_leakage_and_heterogeneous_pooling(
    tmp_path: Path,
) -> None:
    """Verify --mode fold-local-nested disjointness guard, zero outer_test screening, and nested pooling."""
    ws = _build_tiny_phase05_workspace(
        tmp_path,
        patient_id="ns51",
        experiment_id="phase05_1_cand_tcn",
        model_id="cnn_tcn",
        create_shards=True,
    )
    reader = ws["reader"]

    # 1. Direct disjointness proof & fail-closed negative test on injected event overlap
    fold0 = reader.load_fold(0)
    proof0 = assert_fold_local_dev_outer_disjoint(fold0)
    assert proof0["disjoint_verified"] is True
    assert proof0["event_overlap_count"] == 0
    assert proof0["record_overlap_count"] == 0
    assert proof0["window_overlap_count"] == 0
    assert proof0["small_cluster_warning"] is not None

    class _LeakyFoldProxy:
        fold_id = fold0.fold_id
        role_event_ids = {
            **fold0.role_event_ids,
            "calibration": tuple(fold0.role_event_ids["calibration"]) + tuple(fold0.role_event_ids["outer_test"]),
        }
        role_record_ids = fold0.role_record_ids

        def samples_for_role(self, role: str, *, sph_mode: str = "countdown") -> Any:
            return fold0.samples_for_role(role, sph_mode=sph_mode)

    with pytest.raises(OuterTestLeakageError, match="disjointness violation"):
        assert_fold_local_dev_outer_disjoint(_LeakyFoldProxy())

    # 2. Build a second distinct candidate YAML (cnn_bilstm) sharing exact same dataset/split/cache
    cand1_path = ws["train_yaml"]
    cand2_dict = yaml.safe_load(cand1_path.read_text(encoding="utf-8"))
    cand2_dict["experiment_id"] = "phase05_1_cand_bilstm"
    cand2_dict["model"] = {
        "model_id": "cnn_bilstm",
        "n_bands": 5,
        "n_channels": 4,
        "entropy_dim": 12,
        "use_entropy": True,
        "conv1_filters": 8,
        "conv2_filters": 8,
        "lstm1_units": 8,
        "lstm2_units": 8,
        "entropy_hidden1": 8,
        "entropy_hidden2": 8,
        "fusion_hidden": 8,
    }
    cand2_path = tmp_path / "ns51_cand_bilstm.yaml"
    cand2_path.write_text(yaml.safe_dump(cand2_dict), encoding="utf-8")

    # 3. Execute --mode fold-local-nested on folds 0,1 with durable sync
    nested_out = tmp_path / "nested_out"
    nested_dur = tmp_path / "nested_durable"
    proc = subprocess.run(
        [
            sys.executable,
            str(SUITE_SCRIPT),
            "--mode",
            "fold-local-nested",
            "--candidate-configs",
            str(cand1_path),
            str(cand2_path),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--folds",
            "0,1",
            "--epochs",
            "1",
            "--batch-size",
            "16",
            "--num-workers",
            "0",
            "--no-persistent-workers",
            "--device",
            "cpu",
            "--output-dir",
            str(nested_out),
            "--durable-sync-dir",
            str(nested_dur),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"fold-local-nested failed:\n{proc.stderr}"

    nsumm = json.loads((nested_out / "nested_suite_summary.json").read_text(encoding="utf-8"))
    assert nsumm["mode"] == "fold-local-nested"
    assert nsumm["status"] == "COMPLETE"
    assert nsumm["outer_test_accessed_during_model_selection"] is False
    assert nsumm["completed_folds"] == [0, 1]
    assert (nested_dur / "nested_suite_summary.json").is_file()

    for fid in (0, 1):
        lock_p = nested_out / f"fold_{fid}_nested" / "fold_selection_lock.json"
        assert lock_p.is_file()
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
        assert lock["disjointness_proof"]["disjoint_verified"] is True
        assert lock["outer_test_accessed_during_selection"] is False
        assert lock["n_candidates_screened"] == 2
        assert len(lock["candidate_ranking_table"]) == 2
        assert lock["selected_candidate"]["model_id"] in ("cnn_tcn", "cnn_bilstm")

        # Verify ZERO candidate dev-screen predictions contain outer_test rows!
        cand_dir = nested_out / f"fold_{fid}_nested" / "candidates"
        pred_csvs = list(cand_dir.rglob("predictions.csv"))
        assert len(pred_csvs) == 2
        for pcsv in pred_csvs:
            with pcsv.open("r", encoding="utf-8", newline="") as fh:
                roles_found = {r["split_role"] for r in csv.DictReader(fh)}
            assert roles_found == {"inner_validation", "calibration"}
            assert "outer_test" not in roles_found

        # Verify single winner outer evaluation completed across all 3 methods
        sel_eval = nested_out / f"fold_{fid}_nested" / "selected_outer_eval" / "evaluation"
        assert (sel_eval / "apt" / "apt_result.json").is_file()
        assert (sel_eval / "ltt" / "ltt_result.json").is_file()
        assert (sel_eval / "ltt_heuristic" / "ltt_heuristic_result.json").is_file()

    pooled_p = nested_out / "pooled_evaluation" / "nested_pooled_evaluation_summary.json"
    assert pooled_p.is_file()
    assert (nested_dur / "pooled_evaluation" / "nested_pooled_evaluation_summary.json").is_file()
    pooled = json.loads(pooled_p.read_text(encoding="utf-8"))
    assert pooled["heterogeneous_nested_fold_configs"] is True
    for m_key in ("apt_pooled", "ltt_pooled", "ltt_heuristic_pooled"):
        assert m_key in pooled
        assert pooled[m_key]["heterogeneous_nested_fold_configs"] is True
        assert pooled[m_key]["included_fold_ids"] == [0, 1]


def test_03_zero_retraining_entropy_counterfactual_and_threshold_nonstationarity_analyzer(
    tmp_path: Path,
) -> None:
    """Verify analyze_phase05_1_entropy_and_thresholds.py 6-mechanism counterfactual & monotone invariance."""
    ws = _build_tiny_phase05_workspace(
        tmp_path,
        patient_id="an51",
        experiment_id="phase05_1_m2_an51",
        model_id="cnn_tcn",
        create_shards=True,
    )
    reader = ws["reader"]
    cfg_raw = yaml.safe_load(ws["train_yaml"].read_text(encoding="utf-8"))
    t_dir = ws["cache_root"] / cfg_raw["paths"]["temporal_layer_rel"]
    e_dir = ws["cache_root"] / cfg_raw["paths"]["entropy_layer_rel"]

    # Build fast in-process 4-fold artifacts for M2 (use_entropy=True) and ABL3 (use_entropy=False)
    m2_root = tmp_path / "exp_m2"
    abl3_root = tmp_path / "exp_abl3"

    for exp_root, exp_id, use_ent in (
        (m2_root, "phase05_1_m2_an51", True),
        (abl3_root, "phase05_1_abl3_an51", False),
    ):
        m_cfg = dict(cfg_raw["model"])
        m_cfg["use_entropy"] = use_ent
        for fid in range(reader.n_folds):
            fold = reader.load_fold(fid)
            f_dir = exp_root / f"fold_{fid}"
            tr_cfg = TrainingEngineConfig(
                experiment_id=exp_id,
                branch="branch_a",
                model_cfg=m_cfg,
                epochs=1,
                batch_size=16,
                eval_batch_size=32,
                sph_mode="exclude",
                imbalance_policy="epoch_resampled_2to1",
                augmentation_version=None,
                optimizer_name="adamw",
                lr_init=1e-3,
                weight_decay=1e-4,
                precision_mode="fp32",
                num_workers=0,
                persistent_workers=False,
                pin_memory=False,
                record_step_telemetry=False,
                use_entropy=use_ent,
            )
            smgr = SeedManager.from_master_seed(42, split_seed=42, train_seed=42)
            eng = TrainingEngine(
                config=tr_cfg,
                fold=fold,
                temporal_layer_dir=t_dir,
                entropy_layer_dir=e_dir,
                output_dir=f_dir,
                seed_manager=smgr,
                device="cpu",
            )
            eng.run(resume=False)

            inf_cfg = StreamingInferenceConfig(
                experiment_id=exp_id,
                branch="branch_a",
                model_cfg=m_cfg,
                roles=("inner_validation", "calibration", "outer_test"),
                batch_size=32,
                sph_mode="countdown",
                seed=42,
            )
            inf_eng = StreamingInferenceEngine(
                config=inf_cfg,
                fold=fold,
                checkpoint_path=f_dir / "checkpoints" / "best_inner_val.pt",
                temporal_layer_dir=t_dir,
                entropy_layer_dir=e_dir,
                output_dir=f_dir / "predictions",
                device="cpu",
            )
            inf_eng.run(resume=False)

    # Run zero-retraining analyzer CLI on local M2 & ABL3 trees
    out_dir = tmp_path / "analysis_out"
    rc = analyzer_main(
        [
            "--patient-id",
            "an51",
            "--split-manifest-a1",
            str(ws["split_manifest"]),
            "--records-json",
            str(ws["records_json"]),
            "--events-csv",
            str(ws["events_csv"]),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--cache-root",
            str(ws["cache_root"]),
            "--m2-dir",
            str(m2_root),
            "--abl3-dir",
            str(abl3_root),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    art_a_path = out_dir / "p05_1_entropy_mechanism_audit.json"
    art_b_path = out_dir / "p05_1_threshold_nonstationarity_audit.json"
    assert art_a_path.is_file() and (out_dir / "p05_1_entropy_mechanism_audit.json.sha256.json").is_file()
    assert art_b_path.is_file() and (out_dir / "p05_1_threshold_nonstationarity_audit.json.sha256.json").is_file()

    art_a = json.loads(art_a_path.read_text(encoding="utf-8"))
    assert art_a["zero_retraining_verified"] is True
    ep = art_a["entropy_feature_profiles"]
    assert ep["n_records"] == 5
    assert ep["n_folds"] == reader.n_folds
    assert "anonymized shifted clock timestamps" in ep["timeline_drift"]["timestamp_epistemic_caveat"]
    assert "SE_norm" in ep["folds"][0]["roles"]["outer_test"]
    assert "univariate_preictal_separation" in ep["folds"][0]["roles"]["outer_test"]

    cf = art_a["six_mechanism_counterfactual_m2_vs_abl3"]
    assert cf is not None
    assert len(cf["per_fold_six_mechanism_table"]) == reader.n_folds
    for frow in cf["per_fold_six_mechanism_table"]:
        assert frow["m2_checkpoint_replay_max_abs_logit_diff"] < 1e-4
        for mk in (
            "mechanism_i_feature_outliers",
            "mechanism_ii_direct_mlp_logit_shift",
            "mechanism_iii_cotrained_backbone_shift",
            "mechanism_iv_temperature_scaling",
            "mechanism_v_apt_threshold_shift",
            "mechanism_vi_fp_and_refractory",
        ):
            assert mk in frow

    for stream_k in ("m2_actual", "m2_zero_entropy", "abl3_temporal_only"):
        dr = cf["pooled_stream_comparison"][stream_k]["dual_ranking_section8"]
        assert "per_fold_ap" in dr
        assert "pooled_oof_ap" in dr
        assert "pooled_oof_pr_auc_trapezoidal" in dr

    art_b = json.loads(art_b_path.read_text(encoding="utf-8"))
    assert art_b["zero_retraining_verified"] is True
    assert set(art_b["experiments_audited"]) == {"M2_A1", "ABL3"}
    for exp_k in ("M2_A1", "ABL3"):
        eb = art_b["experiments"][exp_k]
        assert set(eb["calibration_variants"].keys()) == {
            "raw_urgency",
            "temperature_scaling",
            "monotonic_platt",
        }
        mono = eb["monotone_quantile_invariance_audit"]
        # Strictly monotone scaling must match raw_urgency binary exceedances on >= 95% of windows (typically ~100%)
        for fm in mono["per_fold"]:
            assert fm["frac_diff_windows_raw_vs_temp_scaling"] <= 0.05
        dev_pool = eb["dev_pooled_interictal_apt_raw"]
        assert dev_pool["outer_test_accessed_during_selection"] is False
        assert (
            dev_pool["mean_dev_pool_interictal_hours"]["mean"]
            > dev_pool["mean_calib_only_interictal_hours"]["mean"]
        )
