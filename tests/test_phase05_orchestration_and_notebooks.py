"""Phase 05 Wave 2A verification tests: 3-method evaluation (`apt`, `ltt`, `ltt_heuristic`),
zero-leakage `dev-screen` & `locked-experiment` suite orchestration, and multi-model notebooks."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import nbformat
from nbclient import NotebookClient
import numpy as np
import pytest
from scipy.special import expit
import yaml

from src.data.manifest import write_records_json, write_seizure_events_csv
from src.data.schema import ProtocolId, RecordMetadata, SeizureEvent
from src.data.splits import SplitConfig, generate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from src.evaluation.apt import APTConfig
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig
from src.evaluation.metrics import validate_and_aggregate_fold_directories
from src.evaluation.reporting import restore_evaluation_tree_if_needed
from src.evaluation.validator import OuterTestLeakageError, PredictionBundleValidator
from src.preprocessing.drive_sync import assert_zero_secrets_in_payload
from src.preprocessing.storage import write_shard_atomic
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.inference import PREDICTION_COLUMNS_23
from src.training.split_reader import CanonicalSplitReader

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_TRAIN_PATH = REPO_ROOT / "colab" / "03_train.ipynb"
NB_INFER_PATH = REPO_ROOT / "colab" / "04_inference.ipynb"
NB_EVAL_PATH = REPO_ROOT / "colab" / "05_evaluate.ipynb"
SUITE_SCRIPT = REPO_ROOT / "scripts" / "run_phase05_suite.py"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "run_evaluation.py"

WINDOWS_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_tiny_phase05_workspace(
    tmp_path: Path,
    *,
    patient_id: str = "p05s",
    experiment_id: str = "phase05_cnn_tcn_p05s_a1",
    model_id: str = "cnn_tcn",
    edf_duration_s: float = 300.0,
    seizure_onset_s: float = 240.0,
    seizure_offset_s: float = 255.0,
    preictal_horizon_s: float = 120.0,
    sph_s: float = 20.0,
    post_ictal_s: float = 15.0,
    create_shards: bool = True,
) -> dict[str, Any]:
    """Create a deterministic 5-record (4-fold) synthetic patient workspace for fast CPU verification."""
    rng = np.random.default_rng(505)
    n_channels = 4
    n_bands = 5
    time_steps = 64

    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    for idx in range(5):
        rec_id = f"{patient_id}_rec_{idx + 1:02d}"
        has_sz = idx < 4
        start_h = idx * 3
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id=patient_id,
                filename=f"{rec_id}.edf",
                relative_path=f"{patient_id}/{rec_id}.edf",
                byte_size=4096,
                sha256=f"{(idx + 50):064x}",
                edf_start_date="01.01.25",
                edf_start_time=f"{start_h:02d}.00.00",
                edf_start_iso=f"2025-01-01T{start_h:02d}:00:00+00:00",
                n_records=int(edf_duration_s),
                record_duration_s=1.0,
                edf_duration_s=float(edf_duration_s),
                sampling_rate_hz=256.0,
                n_samples=int(edf_duration_s * 256),
                n_raw_channels=n_channels,
                raw_channel_names=tuple(f"CH{c}" for c in range(n_channels)),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{start_h:02d}:00:00",
                summary_end_time=f"{start_h:02d}:05:00",
                summary_duration_s=float(edf_duration_s),
                duration_mismatch_s=0.0,
                n_canonical_channels=n_channels,
                channel_mapping_id=f"{patient_id}_4ch_256hz",
            )
        )
        if has_sz:
            events.append(
                SeizureEvent(
                    event_id=f"{patient_id}_sz_{idx + 1:02d}",
                    patient_id=patient_id,
                    record_id=rec_id,
                    filename=f"{rec_id}.edf",
                    seizure_index_in_file=1,
                    file_onset_s=float(seizure_onset_s),
                    file_offset_s=float(seizure_offset_s),
                )
            )

    rec_json = tmp_path / f"{patient_id}_records.json"
    ev_csv = tmp_path / f"{patient_id}_events.csv"
    write_records_json(rec_json, records)

    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    write_seizure_events_csv(ev_csv, timeline.seizure_events)
    windows = index_windows(
        timeline,
        channel_mapping_id=f"{patient_id}_4ch_256hz",
        config=LabelingConfig(
            window_s=10.0,
            step_s=5.0,
            preictal_horizon_s=preictal_horizon_s,
            sph_s=sph_s,
            post_ictal_s=post_ictal_s,
            label_smooth=0.03,
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
        ),
    )
    split_manifest = generate_split_manifest(
        timeline,
        windows,
        SplitConfig(
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
            preictal_horizon_s=preictal_horizon_s,
            sph_s=sph_s,
            post_ictal_s=post_ictal_s,
            split_seed=42,
        ),
    )
    manifest_json = tmp_path / f"{patient_id}_split_manifest_A1.json"
    manifest_json.write_text(json.dumps(split_manifest.to_dict(), indent=2), encoding="utf-8")

    cache_root = tmp_path / "cache_ssd"
    temporal_rel = f"branch_a/model_ready/xds_128hz_bands_channels_time/{patient_id}"
    entropy_rel = f"branch_a/window_features/{patient_id}"
    if create_shards:
        t_dir = cache_root / temporal_rel
        e_dir = cache_root / entropy_rel
        win_by_rec: dict[str, list[Any]] = {}
        for w in windows:
            win_by_rec.setdefault(w.record_id, []).append(w)
        for rec in records:
            wlist = sorted(win_by_rec[rec.record_id], key=lambda x: x.window_start_sample)
            n_w = len(wlist)
            starts = np.array([w.window_start_sample for w in wlist], dtype=np.int64)
            ends = np.array([w.window_end_sample for w in wlist], dtype=np.int64)
            is_pos = np.array([w.label_class in ("preictal", "sph") for w in wlist], dtype=np.float32)
            x_mb = rng.standard_normal((n_w, n_bands, n_channels, time_steps)).astype(np.float32)
            x_mb += (0.8 * is_pos)[:, None, None, None]
            write_shard_atomic(
                t_dir,
                layer="branch_a_layer4",
                patient_id=patient_id,
                record_id=rec.record_id,
                filename=rec.filename,
                causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
                fingerprint=f"fp_t_{rec.record_id}",
                upstream_fingerprint=f"fp_u_{rec.record_id}",
                arrays={
                    "X_multiband": x_mb,
                    "start_samples": starts,
                    "end_samples": ends,
                },
            )
            write_shard_atomic(
                e_dir,
                layer="branch_a_layer3",
                patient_id=patient_id,
                record_id=rec.record_id,
                filename=rec.filename,
                causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
                fingerprint=f"fp_e_{rec.record_id}",
                upstream_fingerprint=f"fp_t_{rec.record_id}",
                arrays={
                    "SE": (rng.uniform(0.2, 0.8, size=(n_w, n_channels)) + 0.5 * is_pos[:, None]).astype(np.float32),
                    "SPE": rng.uniform(0.2, 0.9, size=(n_w, n_channels)).astype(np.float32),
                    "PE": rng.uniform(0.3, 0.99, size=(n_w, n_channels)).astype(np.float32),
                    "start_samples": starts,
                    "end_samples": ends,
                },
            )

    model_cfg: dict[str, Any] = {
        "model_id": model_id,
        "n_bands": n_bands,
        "n_channels": n_channels,
        "entropy_dim": n_channels * 3,
        "use_entropy": True,
    }
    if model_id == "cnn_tcn":
        model_cfg.update(
            {
                "stem_kernels": [3, 5],
                "stem_branch_channels": 4,
                "stem_stride": 2,
                "stem_channels": 8,
                "stage2_kernel": 3,
                "stage2_stride": 2,
                "tcn_channels": 8,
                "tcn_kernel": 3,
                "dilations": [1, 2],
                "dropout": 0.1,
                "causal_padding": False,
                "temporal_proj_dim": 8,
                "entropy_hidden1": 8,
                "entropy_dropout": 0.1,
                "entropy_hidden2": 8,
                "fusion_hidden": 8,
                "fusion_dropout": 0.1,
            }
        )

    train_yaml = tmp_path / f"{patient_id}_train.yaml"
    train_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "5.0.0",
                "experiment_id": experiment_id,
                "branch": "branch_a",
                "paths": {
                    "split_manifest": str(manifest_json),
                    "records_json": str(rec_json),
                    "events_csv": str(ev_csv),
                    "cache_dir": str(cache_root),
                    "temporal_layer_rel": temporal_rel,
                    "entropy_layer_rel": entropy_rel,
                    "artifacts_dir": str(tmp_path / "artifacts"),
                },
                "dataset": {
                    "patient_id": patient_id,
                    "protocol_id": "A1",
                    "n_folds": len(split_manifest.folds),
                    "window_s": 10.0,
                    "step_s": 5.0,
                    "preictal_horizon_s": preictal_horizon_s,
                    "sph_s": sph_s,
                    "post_ictal_s": post_ictal_s,
                    "label_smooth": 0.03,
                    "branch_mode": "branch_a_offline",
                    "representation_mode": "multiband_128hz",
                    "temporal_array_name": "X_multiband",
                },
                "reproducibility": {
                    "master_seed": 42,
                    "split_seed": 42,
                    "train_seed": 42,
                    "cublas_workspace_config": ":4096:8",
                },
                "model": model_cfg,
                "training": {
                    "epochs": 1,
                    "batch_size": 16,
                    "eval_batch_size": 32,
                    "sph_mode": "exclude",
                    "imbalance_policy": "epoch_resampled_2to1",
                    "neg_to_pos_ratio": 2.0,
                    "augmentation_version": "none",
                    "optimizer_name": "adamw",
                    "lr_init": 1e-3,
                    "lr_min": 1e-5,
                    "weight_decay": 1e-4,
                    "precision_mode": "fp32",
                    "loss": {
                        "name": "AsymmetricFocalHuberLoss",
                        "delta": 0.5,
                        "gamma": 1.5,
                        "alpha_fn": 3.0,
                        "alpha_fp": 1.0,
                        "from_logits": True,
                    },
                    "early_stopping": {
                        "monitor": "inner_validation_loss",
                        "patience": 4,
                        "min_delta": 0.0,
                    },
                    "keep_generations": 2,
                    "keep_remote_generations": 2,
                    "sync_every_n_epochs": 1,
                    "record_step_telemetry": False,
                },
                "dataloader": {
                    "num_workers": 0,
                    "prefetch_factor": 2,
                    "persistent_workers": False,
                    "pin_memory": False,
                },
                "inference": {
                    "roles": ["inner_validation", "calibration", "outer_test"],
                    "batch_size": 32,
                    "sph_mode": "countdown",
                    "use_best_model_state": True,
                },
            }
        ),
        encoding="utf-8",
    )

    eval_yaml = tmp_path / f"{patient_id}_eval.yaml"
    eval_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0.0",
                "paths": {
                    "split_manifest": str(manifest_json),
                    "records_json": str(rec_json),
                    "events_csv": str(ev_csv),
                },
                "protocol": {
                    "protocol_id": "A1",
                    "preictal_horizon_s": preictal_horizon_s,
                    "sph_s": sph_s,
                    "window_s": 10.0,
                    "step_s": 5.0,
                    "inference_sph_mode": "countdown",
                    "window_ranking_sph_mode": "exclude",
                },
                "calibration": {
                    "method": "temperature_scaling",
                    "fit_role": "inner_validation",
                    "sph_mode": "exclude",
                    "min_class_n": 3,
                    "min_calibrated_range": 0.01,
                },
                "threshold_selection": {"role": "calibration"},
                "alarm_policy": {
                    "fp_thr_on": 0.50,
                    "fp_thr_off": 0.25,
                    "fp_window_s": 20.0,
                    "step_s": 5.0,
                    "suppression_s": 30.0,
                    "suppression_anchor": "post_deactivation",
                    "gap_factor": 1.5,
                    "fp_warmup_policy": "fixed_denominator",
                },
                "apt": {"interictal_fa_pct": 5.0, "min_interictal_samples": 5},
                "ltt": {
                    "alpha": 0.10,
                    "delta": 0.10,
                    "pvalue_mode": "exact_binomial_tail",
                    "observation_unit": "window_naive_iid",
                    "block_duration_s": 25.0,
                    "grid_mode": "fixed_uniform",
                    "grid_size": 51,
                    "allow_heuristic_fallback": False,
                    "assume_verified_exchangeable_sampling": False,
                },
                "legacy_comparator": {"enabled": True, "relative_pct_margin": 2.0, "thr_off_min": 0.05},
            }
        ),
        encoding="utf-8",
    )

    reader = CanonicalSplitReader(
        split_manifest_path=manifest_json,
        records_manifest_path=rec_json,
        seizure_events_path=ev_csv,
        window_s=10.0,
        step_s=5.0,
        label_smooth=0.03,
    )
    return {
        "patient_id": patient_id,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "records_json": rec_json,
        "events_csv": ev_csv,
        "split_manifest": manifest_json,
        "cache_root": cache_root,
        "train_yaml": train_yaml,
        "eval_yaml": eval_yaml,
        "reader": reader,
        "events": timeline.seizure_events,
    }


def _write_synthetic_prediction_bundle(
    pred_dir: Path,
    *,
    fold: Any,
    experiment_id: str,
    model_id: str,
    rng: np.random.Generator,
) -> Path:
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt_fp = f"{(fold.fold_id + 1):064x}"
    rows_dicts: list[dict[str, Any]] = []
    for role in ("inner_validation", "calibration", "outer_test"):
        samples = fold.samples_for_role(role, sph_mode="countdown")
        for s in samples:
            is_pos = s.label_class in ("preictal", "sph")
            logit_v = float(rng.normal(2.2 if is_pos else -2.2, 0.35))
            prob_v = float(expit(logit_v))
            rows_dicts.append(
                {
                    "patient_id": fold.patient_id,
                    "branch": "branch_a",
                    "model_id": model_id,
                    "experiment_id": experiment_id,
                    "fold_id": int(fold.fold_id),
                    "split_role": role,
                    "seed": 42,
                    "dataset_fingerprint": fold.dataset_fingerprint,
                    "split_fingerprint": fold.split_fingerprint,
                    "checkpoint_fingerprint": ckpt_fp,
                    "window_id": s.window_id,
                    "record_id": s.record_id,
                    "segment_id": s.segment_id,
                    "event_id": "" if s.event_id is None else str(s.event_id),
                    "window_start_sample": int(s.start_sample),
                    "window_end_sample": int(s.end_sample),
                    "patient_start_time": float(s.patient_start_time),
                    "window_end_decision_time": float(s.patient_end_time),
                    "continuous_target": float(s.label),
                    "label_class": s.label_class,
                    "tts": "" if s.tts is None or np.isnan(s.tts) else float(s.tts),
                    "raw_logit": logit_v,
                    "raw_prediction": prob_v,
                }
            )

    csv_buf = io.StringIO()
    cw = csv.DictWriter(csv_buf, fieldnames=list(PREDICTION_COLUMNS_23), lineterminator="\n")
    cw.writeheader()
    for rd in rows_dicts:
        cw.writerow(rd)
    csv_bytes = csv_buf.getvalue().encode("utf-8")
    (pred_dir / "predictions.csv").write_bytes(csv_bytes)

    jsonl_lines = []
    for rd in rows_dicts:
        j_row = dict(rd)
        j_row["tts"] = None if rd["tts"] == "" else float(rd["tts"])
        jsonl_lines.append(json.dumps(j_row, sort_keys=True))
    jsonl_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")
    (pred_dir / "predictions.jsonl").write_bytes(jsonl_bytes)

    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        patient_id=np.array([r["patient_id"] for r in rows_dicts], dtype=np.str_),
        branch=np.array([r["branch"] for r in rows_dicts], dtype=np.str_),
        model_id=np.array([r["model_id"] for r in rows_dicts], dtype=np.str_),
        experiment_id=np.array([r["experiment_id"] for r in rows_dicts], dtype=np.str_),
        fold_id=np.array([int(r["fold_id"]) for r in rows_dicts], dtype=np.int32),
        split_role=np.array([r["split_role"] for r in rows_dicts], dtype=np.str_),
        seed=np.array([int(r["seed"]) for r in rows_dicts], dtype=np.int32),
        dataset_fingerprint=np.array([r["dataset_fingerprint"] for r in rows_dicts], dtype=np.str_),
        split_fingerprint=np.array([r["split_fingerprint"] for r in rows_dicts], dtype=np.str_),
        checkpoint_fingerprint=np.array([r["checkpoint_fingerprint"] for r in rows_dicts], dtype=np.str_),
        window_id=np.array([r["window_id"] for r in rows_dicts], dtype=np.str_),
        record_id=np.array([r["record_id"] for r in rows_dicts], dtype=np.str_),
        segment_id=np.array([r["segment_id"] for r in rows_dicts], dtype=np.str_),
        event_id=np.array([r["event_id"] for r in rows_dicts], dtype=np.str_),
        window_start_sample=np.array([int(r["window_start_sample"]) for r in rows_dicts], dtype=np.int64),
        window_end_sample=np.array([int(r["window_end_sample"]) for r in rows_dicts], dtype=np.int64),
        patient_start_time=np.array([float(r["patient_start_time"]) for r in rows_dicts], dtype=np.float64),
        window_end_decision_time=np.array([float(r["window_end_decision_time"]) for r in rows_dicts], dtype=np.float64),
        continuous_target=np.array([float(r["continuous_target"]) for r in rows_dicts], dtype=np.float64),
        label_class=np.array([r["label_class"] for r in rows_dicts], dtype=np.str_),
        tts=np.array(
            [float("nan") if r["tts"] == "" else float(r["tts"]) for r in rows_dicts],
            dtype=np.float64,
        ),
        raw_logit=np.array([float(r["raw_logit"]) for r in rows_dicts], dtype=np.float64),
        raw_prediction=np.array([float(r["raw_prediction"]) for r in rows_dicts], dtype=np.float64),
    )
    npz_bytes = npz_buf.getvalue()
    (pred_dir / "predictions.npz").write_bytes(npz_bytes)

    manifest = {
        "schema_version": "1.1.0",
        "completed": True,
        "status": "COMPLETE",
        "patient_id": fold.patient_id,
        "fold_id": int(fold.fold_id),
        "experiment_id": experiment_id,
        "n_rows_total": len(rows_dicts),
        "checkpoint_fingerprint": ckpt_fp,
        "files": {
            "predictions.csv": {"byte_size": len(csv_bytes), "sha256": _sha256_bytes(csv_bytes)},
            "predictions.jsonl": {"byte_size": len(jsonl_bytes), "sha256": _sha256_bytes(jsonl_bytes)},
            "predictions.npz": {"byte_size": len(npz_bytes), "sha256": _sha256_bytes(npz_bytes)},
        },
    }
    (pred_dir / "predictions_manifest.sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return pred_dir


def test_01_three_method_non_overwriting_evaluation_and_pooled_aggregation(tmp_path: Path) -> None:
    """Verify non-overwriting apt/ltt/ltt_heuristic trees, uncertified heuristic labels, restore, and 3-method pooling."""
    ws = _build_tiny_phase05_workspace(tmp_path, create_shards=False)
    reader: CanonicalSplitReader = ws["reader"]
    rng = np.random.default_rng(707)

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
            allow_heuristic_fallback=False,
            assume_verified_exchangeable_sampling=False,
            fp_window_s=20.0,
            suppression_s=30.0,
        ),
    )

    fold_eval_dirs: list[Path] = []
    durable_fold0: Path | None = None
    for fid in range(reader.n_folds):
        f_spec = reader.load_fold(fid)
        p_dir = _write_synthetic_prediction_bundle(
            tmp_path / "preds" / f"fold_{fid}",
            fold=f_spec,
            experiment_id=ws["experiment_id"],
            model_id=ws["model_id"],
            rng=rng,
        )
        bundle = PredictionBundleValidator.validate_directory(
            p_dir,
            split_fold=f_spec,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode="countdown",
            verify_checksums=True,
            strict=True,
        )
        out_dir = tmp_path / "eval_runs" / f"fold_{fid}"
        dur_dir = tmp_path / "durable_eval" / f"fold_{fid}" / "evaluation"
        if fid == 0:
            durable_fold0 = dur_dir
        evaluator = Phase04Evaluator(config=eval_cfg, output_dir=out_dir, durable_sync_dir=dur_dir)
        res = evaluator.evaluate_bundle(
            bundle,
            seizure_events=ws["events"],
            outer_test_event_ids=f_spec.role_event_ids["outer_test"],
            calibration_event_ids=f_spec.role_event_ids["calibration"],
            methods=("apt", "ltt", "ltt_heuristic"),
            total_protocol_folds=reader.n_folds,
        )
        eval_root = out_dir / "evaluation"
        assert (eval_root / "apt" / "apt_result.json").is_file()
        assert (eval_root / "ltt" / "ltt_result.json").is_file()
        assert (eval_root / "ltt_heuristic" / "ltt_heuristic_result.json").is_file()
        assert (eval_root / "ltt_heuristic" / "metrics.json").is_file()
        assert (eval_root / "ltt_heuristic" / "event_ledger.csv").is_file()
        assert (eval_root / "ltt_heuristic" / "alarm_episode_ledger.csv").is_file()
        assert (eval_root / "ltt_heuristic" / "alarm_sequence.npz").is_file()

        ltt_strict = json.loads((eval_root / "ltt" / "ltt_result.json").read_text(encoding="utf-8"))
        ltt_heur = json.loads((eval_root / "ltt_heuristic" / "ltt_heuristic_result.json").read_text(encoding="utf-8"))
        ltt_strict_sel = ltt_strict["threshold_selection"]
        ltt_heur_sel = ltt_heur["threshold_selection"]
        assert ltt_strict_sel["abstained"] is True
        assert ltt_strict_sel["guarantee_status"] == "LTT_STRICT_ABSTAINED_ASSUMPTIONS_VIOLATED"
        assert ltt_heur["method"] == "ltt_heuristic"
        assert ltt_heur_sel["abstained"] is False
        assert ltt_heur["selection_status"] == "HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED"
        assert ltt_heur["statistical_guarantee_status"] == "LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE"
        assert ltt_heur["selection_status"] != "CERTIFIED_CANDIDATE_FOUND"
        assert ltt_heur_sel["status"] != "CERTIFIED_CANDIDATE_FOUND"

        comp = json.loads((eval_root / "comparison" / "comparison_report.json").read_text(encoding="utf-8"))
        assert "ltt_heuristic_outer_test_summary" in comp
        assert "LTT-Heuristic" in res["summary_markdown"]
        fold_eval_dirs.append(out_dir)

    # Verify non-overwriting re-run of APT alone leaves ltt_heuristic untouched
    lh_before = (fold_eval_dirs[0] / "evaluation" / "ltt_heuristic" / "ltt_heuristic_result.json").read_bytes()
    f0 = reader.load_fold(0)
    b0 = PredictionBundleValidator.validate_directory(
        tmp_path / "preds" / "fold_0",
        split_fold=f0,
        expected_roles=("inner_validation", "calibration", "outer_test"),
        sph_mode="countdown",
        verify_checksums=True,
        strict=True,
    )
    ev0 = Phase04Evaluator(config=eval_cfg, output_dir=fold_eval_dirs[0], durable_sync_dir=durable_fold0)
    res_apt_only = ev0.evaluate_bundle(
        b0,
        seizure_events=ws["events"],
        outer_test_event_ids=f0.role_event_ids["outer_test"],
        calibration_event_ids=f0.role_event_ids["calibration"],
        methods=("apt",),
        total_protocol_folds=reader.n_folds,
    )
    assert res_apt_only["manifest"]["resumed_subartifacts"]["calibration"] is True
    assert (fold_eval_dirs[0] / "evaluation" / "ltt_heuristic" / "ltt_heuristic_result.json").read_bytes() == lh_before

    # Verify restore_evaluation_tree_if_needed restores ltt_heuristic/ after local wipe
    assert durable_fold0 is not None
    shutil.rmtree(fold_eval_dirs[0] / "evaluation")
    restored = restore_evaluation_tree_if_needed(
        fold_eval_dirs[0] / "evaluation",
        DurableCloudSyncManager(durable_sync_dir=durable_fold0),
    )
    assert restored["restored_count"] > 0
    assert (fold_eval_dirs[0] / "evaluation" / "ltt_heuristic" / "ltt_heuristic_result.json").is_file()

    # Verify 3-method pooled aggregation via CLI and Python API
    pooled_out = tmp_path / "pooled_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_SCRIPT),
            "--config",
            str(ws["eval_yaml"]),
            "--split-manifest",
            str(ws["split_manifest"]),
            "--records-json",
            str(ws["records_json"]),
            "--events-csv",
            str(ws["events_csv"]),
            "--methods",
            "apt,ltt,ltt_heuristic",
            "--output-dir",
            str(pooled_out),
            "--require-full-patient",
            "--compute-pooled-oof-ranking",
            "--aggregate-eval-dirs",
            *[str(d) for d in fold_eval_dirs],
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI pooling failed:\n{proc.stderr}"
    pooled_json = json.loads((pooled_out / "pooled_evaluation_summary.json").read_text(encoding="utf-8"))
    for key in ("apt_pooled", "ltt_pooled", "ltt_heuristic_pooled"):
        assert key in pooled_json
        assert pooled_json[key]["aggregation_status"] == "COMPLETE"
        assert len(pooled_json[key]["included_fold_ids"]) == reader.n_folds

    lh_api = validate_and_aggregate_fold_directories(
        fold_eval_dirs,
        split_reader=reader,
        method="ltt_heuristic",
        allow_partial=False,
        require_full_patient=True,
    )
    assert lh_api["aggregation_status"] == "COMPLETE"


def test_02_dev_screen_mode_strict_zero_outer_test_and_scorecard(tmp_path: Path) -> None:
    """Verify --mode dev-screen blocks outer_test fail-closed and writes verified dev-only scorecard."""
    ws = _build_tiny_phase05_workspace(
        tmp_path,
        patient_id="ds05",
        experiment_id="phase05_cnn_tcn_ds05_a1",
        create_shards=True,
    )

    # 1. Fail-closed guard: requesting outer_test in dev-screen must abort with OuterTestLeakageError
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(SUITE_SCRIPT),
            "--mode",
            "dev-screen",
            "--config",
            str(ws["train_yaml"]),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--folds",
            "0",
            "--roles",
            "inner_validation,calibration,outer_test",
            "--output-dir",
            str(tmp_path / "dev_bad"),
            "--device",
            "cpu",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert "OuterTestLeakageError" in bad_proc.stderr

    # 2. Valid dev-screen run on fold 0 with durable sync
    dev_out = tmp_path / "dev_out"
    dev_dur = tmp_path / "dev_durable"
    ok_proc = subprocess.run(
        [
            sys.executable,
            str(SUITE_SCRIPT),
            "--mode",
            "dev-screen",
            "--config",
            str(ws["train_yaml"]),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--folds",
            "0",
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
            str(dev_out),
            "--durable-sync-dir",
            str(dev_dur),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, f"dev-screen failed:\n{ok_proc.stderr}"
    sc_path = dev_out / "dev_screen_scorecard.json"
    assert sc_path.is_file()
    assert (dev_dur / "dev_screen_scorecard.json").is_file()
    assert (dev_dur / "dev_screen_scorecard.json.sha256.json").is_file()

    scorecard = json.loads(sc_path.read_text(encoding="utf-8"))
    assert scorecard["mode"] == "dev-screen"
    assert scorecard["status"] == "COMPLETE"
    assert scorecard["outer_test_accessed"] is False
    assert scorecard["roles_evaluated"] == ["inner_validation", "calibration"]
    assert len(scorecard["folds"]) == 1
    f0_sc = scorecard["folds"][0]
    assert f0_sc["outer_test_rows_present"] == 0
    assert f0_sc["outer_test_accessed"] is False
    assert f0_sc["inner_val_best_loss"] is not None
    assert f0_sc["inner_val_roc_auc"] is not None
    assert f0_sc["calibration_roc_auc"] is not None
    assert f0_sc["calibration_ltt_status"] is not None
    assert f0_sc["calibration_ltt_heuristic_status"] is not None

    # Confirm predictions CSV emitted during dev-screen has ZERO outer_test rows
    pred_csv = dev_out / "fold_0_seed_42" / "predictions" / "predictions.csv"
    assert pred_csv.is_file()
    with pred_csv.open("r", encoding="utf-8", newline="") as fh:
        roles_seen = {row["split_role"] for row in csv.DictReader(fh)}
    assert roles_seen == {"inner_validation", "calibration"}
    assert "outer_test" not in roles_seen


def test_03_locked_experiment_mode_multifold_pooled_durable_and_resume(tmp_path: Path) -> None:
    """Verify --mode locked-experiment full-patient suite, durable mirror, idempotent resume & budget stop."""
    ws = _build_tiny_phase05_workspace(
        tmp_path,
        patient_id="lk05",
        experiment_id="phase05_cnn_tcn_lk05_a1",
        create_shards=True,
    )
    out_dir = tmp_path / "locked_out"
    dur_dir = tmp_path / "locked_durable"

    # 1. Full canonical multi-fold run (`--folds all`)
    cmd = [
        sys.executable,
        str(SUITE_SCRIPT),
        "--mode",
        "locked-experiment",
        "--config",
        str(ws["train_yaml"]),
        "--eval-config",
        str(ws["eval_yaml"]),
        "--folds",
        "all",
        "--epochs",
        "1",
        "--batch-size",
        "16",
        "--num-workers",
        "0",
        "--no-persistent-workers",
        "--sync-every-n-epochs",
        "1",
        "--sync-every-n-records",
        "2",
        "--device",
        "cpu",
        "--output-dir",
        str(out_dir),
        "--durable-sync-dir",
        str(dur_dir),
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"locked-experiment failed:\n{proc.stderr}"

    summ = json.loads((out_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert summ["status"] == "COMPLETE"
    assert summ["full_patient_complete"] is True
    assert summ["completed_folds"] == list(range(ws["reader"].n_folds))
    assert summ["eval_methods"] == ["apt", "ltt", "ltt_heuristic"]

    pooled_local = out_dir / "pooled_evaluation" / "pooled_evaluation_summary.json"
    pooled_dur = dur_dir / "pooled_evaluation" / "pooled_evaluation_summary.json"
    assert pooled_local.is_file()
    assert pooled_dur.is_file()
    assert (dur_dir / "suite_summary.json").is_file()
    assert (dur_dir / "fold_0" / "evaluation" / "ltt_heuristic" / "ltt_heuristic_result.json").is_file()

    pooled_data = json.loads(pooled_local.read_text(encoding="utf-8"))
    for key in ("apt_pooled", "ltt_pooled", "ltt_heuristic_pooled"):
        assert key in pooled_data
        assert pooled_data[key]["aggregation_status"] == "COMPLETE"

    # 2. Idempotent resume run reuses completed fold 0 artifacts cleanly without recomputation
    resume_cmd = list(cmd)
    resume_cmd[resume_cmd.index("all")] = "0"
    proc_resume = subprocess.run(resume_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc_resume.returncode == 0, f"locked-experiment resume failed:\n{proc_resume.stderr}"
    summ2 = json.loads((out_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert summ2["status"] == "COMPLETE"
    assert summ2["completed_folds"] == [0]

    # 3. Clean budget stop emits PARTIAL_BUDGET_STOP (exit code 0)
    budget_out = tmp_path / "locked_budget_out"
    proc_budget = subprocess.run(
        [
            sys.executable,
            str(SUITE_SCRIPT),
            "--mode",
            "locked-experiment",
            "--config",
            str(ws["train_yaml"]),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--folds",
            "all",
            "--epochs",
            "1",
            "--batch-size",
            "16",
            "--num-workers",
            "0",
            "--no-persistent-workers",
            "--max-runtime-seconds",
            "0.2",
            "--deadline-safety-margin-s",
            "5.0",
            "--device",
            "cpu",
            "--output-dir",
            str(budget_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_budget.returncode == 0, f"budget-stop test failed:\n{proc_budget.stderr}"
    budget_summ = json.loads((budget_out / "suite_summary.json").read_text(encoding="utf-8"))
    assert budget_summ["status"] == "PARTIAL_BUDGET_STOP"
    assert budget_summ["completed"] is False


def test_04_phase05_notebooks_config_mapping_drive_hierarchy_and_verify_only_nbclient(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate Phase 05 config auto-mapping, folds='all', retrain mode, and live CPU verify_only execution."""
    # 1. Hygiene & nbformat validation on all 3 notebooks + suite script
    for p in (NB_TRAIN_PATH, NB_INFER_PATH, NB_EVAL_PATH, SUITE_SCRIPT):
        raw = p.read_text(encoding="utf-8")
        assert WINDOWS_DRIVE_RE.search(raw) is None, f"Windows drive path found in {p.name}"
        if p.suffix == ".ipynb":
            nb = nbformat.read(p, as_version=4)
            nbformat.validate(nb)
            assert_zero_secrets_in_payload(dict(nb))

    # 2. Verify Cell 1 auto-mapping across all 5 Phase 05 (MODEL, PROTOCOL) pairs
    nb_train = nbformat.read(NB_TRAIN_PATH, as_version=4)
    train_top_src = next(c for c in nb_train.cells if c.cell_type == "code").source
    expected_map = {
        ("cnn_bilstm", "A0"): "configs/phase05_cnn_bilstm_a0_reference.yaml",
        ("cnn_bilstm", "A1"): "configs/phase05_cnn_bilstm_a1.yaml",
        ("cnn_tcn", "A1"): "configs/phase05_cnn_tcn_a1.yaml",
        ("cnn_transformer", "A1"): "configs/phase05_cnn_transformer_a1.yaml",
        ("eeg_vit", "A1"): "configs/phase05_eeg_vit_a1.yaml",
    }
    for (model_name, proto), exp_cfg in expected_map.items():
        monkeypatch.setenv("EEG_PHASE03_MODEL", model_name)
        monkeypatch.setenv("EEG_PHASE03_PROTOCOL", proto)
        monkeypatch.setenv("EEG_PHASE03_EXPERIMENT_ID", f"phase05_{model_name}_chb01_{proto.lower()}")
        monkeypatch.delenv("EEG_PHASE03_CONFIG_REL", raising=False)
        monkeypatch.setenv("EEG_PHASE03_FOLDS", "all")
        monkeypatch.setenv("EEG_WORKFLOW_MODE", "retrain")
        ns: dict[str, Any] = {}
        exec(compile(train_top_src, "03_train#top", "exec"), ns)
        assert ns["CONFIG_REL"] == exp_cfg
        assert ns["SELECTED_FOLDS_MODE"] == "all"
        assert ns["RESUME"] is False
        assert ns["DRIVE_HIERARCHY"] == "phase05"

    # Verify 05_evaluate.ipynb defaults to apt,ltt,ltt_heuristic for phase05_* experiments
    nb_eval = nbformat.read(NB_EVAL_PATH, as_version=4)
    eval_top_src = next(c for c in nb_eval.cells if c.cell_type == "code").source
    monkeypatch.delenv("EEG_WORKFLOW_MODE", raising=False)
    monkeypatch.setenv("EEG_PHASE04_EXPERIMENT_ID", "phase05_eeg_vit_chb01_a1")
    monkeypatch.setenv("EEG_PHASE04_MODEL", "eeg_vit")
    monkeypatch.setenv("EEG_PHASE04_PROTOCOL", "A1")
    monkeypatch.setenv("EEG_PHASE04_FOLDS", "all")
    monkeypatch.delenv("EEG_PHASE04_METHODS", raising=False)
    monkeypatch.delenv("EEG_PHASE04_TRAIN_CONFIG_REL", raising=False)
    ns_e: dict[str, Any] = {}
    exec(compile(eval_top_src, "05_evaluate#top", "exec"), ns_e)
    assert ns_e["THRESHOLD_METHODS"] == ["apt", "ltt", "ltt_heuristic"]
    assert ns_e["TRAIN_CONFIG_REL"] == "configs/phase05_eeg_vit_a1.yaml"
    assert ns_e["SELECTED_FOLDS_MODE"] == "all"
    assert ns_e["DRIVE_HIERARCHY"] == "phase05"

    # 3. Produce a verified 1-fold artifact tree via locked-experiment, then execute ALL 3 notebooks in verify_only mode on CPU
    ws = _build_tiny_phase05_workspace(
        tmp_path / "nb_verify",
        patient_id="nbv5",
        experiment_id="phase05_cnn_tcn_nbv5_a1",
        create_shards=True,
    )
    run_root = tmp_path / "nb_verify" / "suite_run"
    prep_proc = subprocess.run(
        [
            sys.executable,
            str(SUITE_SCRIPT),
            "--mode",
            "locked-experiment",
            "--config",
            str(ws["train_yaml"]),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--folds",
            "0",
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
            str(run_root),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert prep_proc.returncode == 0, f"prep locked fold 0 failed:\n{prep_proc.stderr}"

    def _exec_nb_json(nb_path: Path, env_overrides: dict[str, str]) -> dict[str, Any]:
        old_env = {k: os.environ.get(k) for k in env_overrides}
        try:
            for k, v in env_overrides.items():
                os.environ[k] = v
            nb_obj = nbformat.read(nb_path, as_version=4)
            client = NotebookClient(nb_obj, timeout=120, kernel_name="python3")
            client.execute()
            last_code = [c for c in nb_obj.cells if c.cell_type == "code"][-1]
            stdout_chunks = [
                out.get("text", "")
                for out in last_code.get("outputs", [])
                if out.get("output_type") == "stream" and out.get("name") == "stdout"
            ]
            return json.loads("".join(stdout_chunks).strip())
        finally:
            for k, prev in old_env.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev

    base_train_env = {
        "EEG_WORKSPACE_ROOT": str(REPO_ROOT),
        "EEG_AUTO_MOUNT_DRIVE": "false",
        "EEG_CACHE_DIR": str(ws["cache_root"]),
        "EEG_PHASE03_PATIENT": "nbv5",
        "EEG_PHASE03_BRANCH": "branch_a",
        "EEG_PHASE03_MODEL": "cnn_tcn",
        "EEG_PHASE03_PROTOCOL": "A1",
        "EEG_PHASE03_EXPERIMENT_ID": "phase05_cnn_tcn_nbv5_a1",
        "EEG_PHASE03_FOLDS": "0",
        "EEG_PHASE03_SEED": "42",
        "EEG_PHASE03_CONFIG_REL": str(ws["train_yaml"]),
        "EEG_PHASE03_RUN_DIR": str(run_root),
        "EEG_PHASE03_NB_EPOCHS": "1",
        "EEG_PHASE03_BATCH_SIZE": "16",
        "EEG_WORKFLOW_MODE": "verify_only",
    }
    rep_train = _exec_nb_json(NB_TRAIN_PATH, base_train_env)
    assert rep_train["execution_verdict"] == "PASS"
    assert rep_train["workflow_mode"] == "verify_only"
    assert rep_train["fold_summaries"][0]["action"] == "verified_only_9axis_completed_fold"

    # Missing dir in verify_only mode returns FAILED cleanly without launching training
    rep_train_missing = _exec_nb_json(
        NB_TRAIN_PATH,
        {**base_train_env, "EEG_PHASE03_RUN_DIR": str(tmp_path / "empty_run_dir")},
    )
    assert rep_train_missing["execution_verdict"] == "FAILED"
    assert rep_train_missing["fold_summaries"][0]["action"] == "verify_only_missing_or_invalid_fold"

    # 04_inference.ipynb verify_only PASS (note predictions live at run_root/fold_0_seed_42/predictions)
    pred_parent = tmp_path / "nb_verify" / "pred_view"
    shutil.copytree(run_root / "fold_0_seed_42" / "predictions", pred_parent / "fold_0_seed_42")
    infer_env = {
        **base_train_env,
        "EEG_PHASE03_PRED_DIR": str(pred_parent),
        "EEG_PHASE03_INFERENCE_BATCH_SIZE": "32",
        "EEG_PHASE03_INFERENCE_SPH_MODE": "countdown",
    }
    rep_infer = _exec_nb_json(NB_INFER_PATH, infer_env)
    assert rep_infer["execution_verdict"] == "PASS"
    assert rep_infer["workflow_mode"] == "verify_only"
    assert rep_infer["fold_predictions"][0]["action"] == "verified_only_9axis_predictions"

    # 05_evaluate.ipynb verify_only PASS on 3-method (apt, ltt, ltt_heuristic) tree
    eval_env = {
        "EEG_WORKSPACE_ROOT": str(REPO_ROOT),
        "EEG_AUTO_MOUNT_DRIVE": "false",
        "EEG_PHASE04_PATIENT": "nbv5",
        "EEG_PHASE04_BRANCH": "branch_a",
        "EEG_PHASE04_MODEL": "cnn_tcn",
        "EEG_PHASE04_PROTOCOL": "A1",
        "EEG_PHASE04_EXPERIMENT_ID": "phase05_cnn_tcn_nbv5_a1",
        "EEG_PHASE04_FOLDS": "0",
        "EEG_PHASE04_SEED": "42",
        "EEG_PHASE04_METHODS": "apt,ltt,ltt_heuristic",
        "EEG_PHASE04_EVAL_CONFIG_REL": str(ws["eval_yaml"]),
        "EEG_PHASE04_TRAIN_CONFIG_REL": str(ws["train_yaml"]),
        "EEG_PHASE04_PREDICTIONS_DIR": str(run_root),
        "EEG_PHASE04_OUTPUT_DIR": str(run_root),
        "EEG_WORKFLOW_MODE": "verify_only",
    }
    rep_eval = _exec_nb_json(NB_EVAL_PATH, eval_env)
    assert rep_eval["execution_verdict"] == "PASS"
    assert rep_eval["workflow_mode"] == "verify_only"
    assert rep_eval["active_methods"] == ["apt", "ltt", "ltt_heuristic"]
    assert rep_eval["fold_evaluations"][0]["ltt_heuristic_label_guard_ok"] is True
    assert rep_eval["fold_evaluations"][0]["ltt_heuristic_selection_status"] == "HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED"

    # Missing evaluation dir in verify_only mode returns FAILED cleanly
    rep_eval_missing = _exec_nb_json(
        NB_EVAL_PATH,
        {**eval_env, "EEG_PHASE04_OUTPUT_DIR": str(tmp_path / "empty_eval_dir")},
    )
    assert rep_eval_missing["execution_verdict"] == "FAILED"
