#!/usr/bin/env python
"""Zero-Retraining Empirical Entropy Mechanism & Threshold Non-Stationarity Analyzer (Phase 05.1).

Reads existing multi-fold 23-column `predictions.npz` bundles, audited `best_inner_val.pt`
checkpoints, `calibration_result.json`, `apt_result.json`, and Layer-3/4 shards (supporting
both local directories and automated read-only downloads from primary Google Drive via
`DriveApiV3Backend`) WITHOUT retraining any model, and emits two machine-readable verified
JSON artifacts:
  1. `p05_1_entropy_mechanism_audit.json` (Sections 3 & 8):
     - Record-by-record (42 EDFs) and fold-by-fold (0..4) statistical profile of raw &
       `fit_train`-normalized `SE`, `SPE`, `PE` (median, IQR, 95th/99th/max IQR outlier
       excursions, univariate interictal-vs-preictal AUCs/APs, and chronological timeline
       drift — explicitly noting anonymized CHB-MIT clocks cannot prove sleep/wake stages).
     - 6-mechanism counterfactual decomposition of `M2_A1` vs `ABL3` (`seed=42`) evaluating
       frozen `M2_A1` checkpoints with actual entropy `f_M2(x_temp, x_ent)` vs zeroed entropy
       `f_M2(x_temp, 0)` vs `ABL3` `f_ABL3(x_temp)` across all 7 seizures & all FA records.
     - Both per-fold mean ± std AND pooled OOF `ROC-AUC`, step `AP`, and trapezoidal `PR-AUC`.
  2. `p05_1_threshold_nonstationarity_audit.json` (Section 7):
     - Fold-to-fold drift in `inner_validation_k` temperature `T_k`, `calibration_k`
       interictal `90th/95th/97th/99th` percentiles, selected `APT` threshold `tau_k`, and
       `outer_test_k` realized interictal exceedance rate vs nominal `3.0%`.
     - Zero-retraining re-evaluation across `raw_urgency` vs `temperature_scaling` vs
       `monotonic_platt` testing monotone quantile invariance and tie/fallback edge cases.
     - Development-only fold-local pooled interictal `APT` (`inner_validation_k ∪ calibration_k`
       under `raw_urgency`, 100% disjoint from `fit_train_k` and `outer_test_k`) vs standard
       `calibration_only` `APT`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import expit, logit as scipy_logit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import auc as sklearn_auc, average_precision_score, precision_recall_curve, roc_auc_score
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.manifest import read_records_json, read_seizure_events_csv
from src.data.schema import LabelClass, RecordMetadata, SeizureEvent
from src.evaluation.alarm_policy import AlarmPolicyConfig, DecoupledAlarmPolicy
from src.evaluation.apt import APTConfig, AdaptivePercentileThresholdSelector
from src.evaluation.calibration import build_calibrator
from src.evaluation.evaluator import Phase04EvaluationConfig
from src.evaluation.ltt import LTTConfig
from src.evaluation.metrics import (
    EXCLUDED_WINDOW_CLASSES,
    aggregate_fold_evaluations,
    compute_window_ranking_metrics,
    evaluate_clinical_predictions,
)
from src.evaluation.validator import (
    PredictionBundleValidator,
    PredictionRow,
    assert_no_outer_test_leakage,
    sanitize_json_value,
    write_verified_json_artifact,
)
from src.models import build_model_from_config
from src.preprocessing.storage import open_verified_shard_array
from src.training.checkpoints import (
    CheckpointMode,
    load_checkpoint_with_mode,
    verify_checkpoint_integrity,
)
from src.training.datasets import RobustEntropyNormalizer
from src.training.split_reader import CanonicalSplitFold, CanonicalSplitReader

AUDIT_SCHEMA_VERSION: str = "5.1.0"
CHBMIT_TIMESTAMP_CAVEAT: str = (
    "CHB-MIT EDF headers use anonymized shifted clock timestamps; chronological trends across "
    "the 40.5 h recording span reflect non-stationary signal/state drift and CANNOT prove "
    "physiological sleep/wake stages or circadian phase."
)

DEFAULT_PHASE05_DRIVE_EXPERIMENTS: dict[str, dict[str, Any]] = {
    "M4_A1": {
        "drive_rel_dir": "experiments/branch_a/eeg_vit/A1/seed_42",
        "protocol_id": "A1",
        "n_folds": 5,
    },
    "M2_A1": {
        "drive_rel_dir": "experiments/branch_a/cnn_tcn/A1/seed_42",
        "protocol_id": "A1",
        "n_folds": 5,
    },
    "ABL3": {
        "drive_rel_dir": "experiments/branch_a/cnn_tcn/A1/abl3_temporal_only/seed_42",
        "protocol_id": "A1",
        "n_folds": 5,
    },
    "M1_A1": {
        "drive_rel_dir": "experiments/branch_a/cnn_bilstm/A1/seed_42",
        "protocol_id": "A1",
        "n_folds": 5,
    },
    "M1_A0": {
        "drive_rel_dir": "experiments/branch_a/cnn_bilstm/A0/seed_42",
        "protocol_id": "A0",
        "n_folds": 7,
    },
}


def _resolve_path(raw: str | Path, *, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else f


def _safe_mean_std(values: Sequence[float | None]) -> dict[str, float | None]:
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not valid:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    arr = np.asarray(valid, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(len(arr)),
    }


def _safe_binary_auc_ap_trap(y_bin: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": None, "average_precision": None, "pr_auc_trapezoidal": None}
    prec, rec, _ = precision_recall_curve(y, s)
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "pr_auc_trapezoidal": float(sklearn_auc(rec, prec)),
    }


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[mask]
    ya = ya[mask]
    if len(xa) < 3 or float(np.std(xa)) <= 1e-12 or float(np.std(ya)) <= 1e-12:
        return {"pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None, "n": int(len(xa))}
    pr, pp = pearsonr(xa, ya)
    sr, sp = spearmanr(xa, ya)
    return {
        "pearson_r": _safe_float(pr),
        "pearson_p": _safe_float(pp),
        "spearman_rho": _safe_float(sr),
        "spearman_p": _safe_float(sp),
        "n": int(len(xa)),
    }


def _load_eval_config_from_yaml(
    eval_yaml: Path,
    *,
    protocol_id: str,
    window_s: float = 10.0,
    step_s: float = 5.0,
    preictal_horizon_s: float = 1800.0,
    sph_s: float = 60.0,
) -> Phase04EvaluationConfig:
    raw = yaml.safe_load(eval_yaml.read_text(encoding="utf-8")) or {}
    cal_cfg = dict(raw.get("calibration", {}))
    alarm_cfg = dict(raw.get("alarm_policy", {}))
    apt_raw = dict(raw.get("apt", {}))
    ltt_raw = dict(raw.get("ltt", {}))
    proto_cfg = dict(raw.get("protocol", {}))
    shared_alarm = {
        "fp_thr_on": float(alarm_cfg.get("fp_thr_on", 0.50)),
        "fp_thr_off": float(alarm_cfg.get("fp_thr_off", 0.25)),
        "fp_window_s": float(alarm_cfg.get("fp_window_s", 60.0)),
        "step_s": float(alarm_cfg.get("step_s", step_s)),
        "suppression_s": float(alarm_cfg.get("suppression_s", 900.0)),
        "suppression_anchor": str(alarm_cfg.get("suppression_anchor", "post_deactivation")),
        "gap_factor": float(alarm_cfg.get("gap_factor", 1.5)),
        "fp_warmup_policy": str(alarm_cfg.get("fp_warmup_policy", "fixed_denominator")),
        "reset_on_record_boundary": bool(alarm_cfg.get("reset_on_record_boundary", False)),
    }
    return Phase04EvaluationConfig(
        protocol_id=str(protocol_id).upper(),
        preictal_horizon_s=float(preictal_horizon_s),
        sph_s=float(sph_s),
        window_s=float(window_s),
        step_s=float(step_s),
        window_ranking_sph_mode=str(proto_cfg.get("window_ranking_sph_mode", "exclude")),
        calibration_method=str(cal_cfg.get("method", "temperature_scaling")),
        calibration_fit_role=str(cal_cfg.get("fit_role", "inner_validation")),
        calibration_sph_mode=str(cal_cfg.get("sph_mode", "exclude")),
        calibration_min_class_n=int(cal_cfg.get("min_class_n", 30)),
        calibration_min_range=float(cal_cfg.get("min_calibrated_range", 0.05)),
        apt=APTConfig(
            interictal_fa_pct=float(apt_raw.get("interictal_fa_pct", 3.0)),
            min_interictal_samples=int(apt_raw.get("min_interictal_samples", 30)),
            tie_policy=str(apt_raw.get("tie_policy", "abstain_on_upper_ceiling_collapse")),
            **shared_alarm,
        ),
        ltt=LTTConfig(
            alpha=float(ltt_raw.get("alpha", 0.03)),
            delta=float(ltt_raw.get("delta", 0.10)),
            window_s=float(window_s),
            **shared_alarm,
        ),
    )


def _locate_fold_subdir(exp_root: Path, fold_id: int, subname: str, *, seed: int = 42) -> Path | None:
    candidates = [
        exp_root / f"fold_{fold_id}" / subname,
        exp_root / f"fold_{fold_id}_seed_{seed}" / subname,
        exp_root / f"fold_{fold_id}",
        exp_root / f"fold_{fold_id}_seed_{seed}",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def _load_shard_arrays(layer_dir: Path, record_id: str, names: Sequence[str]) -> dict[str, np.ndarray]:
    return {
        str(name): np.array(open_verified_shard_array(layer_dir, record_id, str(name)), copy=True)
        for name in names
    }


def _extract_entropy_matrix_for_record(entropy_dir: Path, record_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load `(SE, SPE, PE, combined [N, 3*C])` float64 matrices for one record."""
    arrs = _load_shard_arrays(entropy_dir, record_id, ("SE", "SPE", "PE"))
    se = np.asarray(arrs["SE"], dtype=np.float64)
    spe = np.asarray(arrs["SPE"], dtype=np.float64)
    pe = np.asarray(arrs["PE"], dtype=np.float64)
    comb = np.concatenate([se, spe, pe], axis=-1)
    return se, spe, pe, comb


def _summarize_entropy_block(arr: np.ndarray, *, normalized: bool = False) -> dict[str, Any]:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if len(flat) == 0:
        return {"n_values": 0}
    q25, q50, q75, q95, q99 = np.percentile(flat, [25.0, 50.0, 75.0, 95.0, 99.0])
    out: dict[str, Any] = {
        "n_values": int(len(flat)),
        "median": float(q50),
        "iqr": float(q75 - q25),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat, ddof=0)),
        "p95": float(q95),
        "p99": float(q99),
        "max": float(np.max(flat)),
    }
    if normalized:
        abs_v = np.abs(flat)
        out["p95_abs_iqr"] = float(np.percentile(abs_v, 95.0))
        out["p99_abs_iqr"] = float(np.percentile(abs_v, 99.0))
        out["max_abs_iqr"] = float(np.max(abs_v))
        out["frac_gt_5_iqr"] = float(np.mean(abs_v > 5.0))
        out["frac_gt_10_iqr"] = float(np.mean(abs_v > 10.0))
    return out


# ==============================================================================
# PART 1: RECORD-BY-RECORD & FOLD-BY-FOLD ENTROPY PROFILE (SECTION 3)
# ==============================================================================
def analyze_entropy_feature_profiles(
    *,
    reader: CanonicalSplitReader,
    records: Sequence[RecordMetadata],
    entropy_layer_dir: Path,
) -> dict[str, Any]:
    """Compute record-by-record (42 EDFs) and fold-by-fold raw & fit_train-normalized SE/SPE/PE profiles."""
    # Map record start times from reader timeline
    timeline_by_rec: dict[str, float] = {}
    for tr in reader._timeline.records:
        timeline_by_rec[str(tr.record_id)] = float(tr.patient_start_s)

    rec_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    record_profiles: list[dict[str, Any]] = []
    rec_hours: list[float] = []
    rec_se_med: list[float] = []
    rec_spe_med: list[float] = []
    rec_pe_med: list[float] = []

    ordered_records = sorted(records, key=lambda r: timeline_by_rec.get(str(r.record_id), 0.0))
    for rec in ordered_records:
        rid = str(rec.record_id)
        se, spe, pe, comb = _extract_entropy_matrix_for_record(entropy_layer_dir, rid)
        rec_cache[rid] = (se, spe, pe, comb)
        t_start_s = float(timeline_by_rec.get(rid, 0.0))
        se_stat = _summarize_entropy_block(se, normalized=False)
        spe_stat = _summarize_entropy_block(spe, normalized=False)
        pe_stat = _summarize_entropy_block(pe, normalized=False)
        rec_hours.append(t_start_s / 3600.0)
        rec_se_med.append(float(se_stat.get("median", math.nan)))
        rec_spe_med.append(float(spe_stat.get("median", math.nan)))
        rec_pe_med.append(float(pe_stat.get("median", math.nan)))
        record_profiles.append(
            {
                "record_id": rid,
                "filename": str(rec.filename),
                "patient_start_time_s": t_start_s,
                "patient_start_hours": round(t_start_s / 3600.0, 4),
                "edf_duration_s": float(rec.edf_duration_s),
                "has_seizure_file": bool(rec.has_seizure_file),
                "n_seizures": int(rec.n_seizures),
                "n_windows": int(comb.shape[0]),
                "n_channels": int(se.shape[1]),
                "SE_raw": se_stat,
                "SPE_raw": spe_stat,
                "PE_raw": pe_stat,
            }
        )

    timeline_drift = {
        "n_records": len(record_profiles),
        "total_timeline_span_hours": round((max(rec_hours) - min(rec_hours)) if rec_hours else 0.0, 4),
        "timestamp_epistemic_caveat": CHBMIT_TIMESTAMP_CAVEAT,
        "SE_median_vs_hours": _safe_corr(np.asarray(rec_hours), np.asarray(rec_se_med)),
        "SPE_median_vs_hours": _safe_corr(np.asarray(rec_hours), np.asarray(rec_spe_med)),
        "PE_median_vs_hours": _safe_corr(np.asarray(rec_hours), np.asarray(rec_pe_med)),
    }

    fold_profiles: list[dict[str, Any]] = []
    for fid in range(reader.n_folds):
        f_spec = reader.load_fold(fid)

        def _gather_role_arrays(role: str) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
            samples = f_spec.samples_for_role(role, sph_mode="exclude")
            if not samples:
                return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.int64), [], np.zeros(0, dtype=np.float64)
            rows_comb: list[np.ndarray] = []
            y_list: list[int] = []
            wids: list[str] = []
            t_list: list[float] = []
            for s in samples:
                _, _, _, comb = rec_cache[str(s.record_id)]
                rows_comb.append(comb[int(s.local_window_idx)])
                y_list.append(1 if s.label_class == LabelClass.PREICTAL.value else 0)
                wids.append(str(s.window_id))
                t_list.append(float(s.patient_end_time))
            return (
                np.stack(rows_comb, axis=0),
                np.asarray(y_list, dtype=np.int64),
                wids,
                np.asarray(t_list, dtype=np.float64),
            )

        x_fit, y_fit, w_fit, _ = _gather_role_arrays("fit_train")
        n_ch = x_fit.shape[1] // 3 if x_fit.ndim == 2 and x_fit.shape[1] >= 3 else 0
        norm = RobustEntropyNormalizer()
        norm.fit(x_fit, split_role="fit_train", fold_id=fid, window_ids=w_fit, split_fold=f_spec)

        role_stats: dict[str, Any] = {}
        for role in ("fit_train", "inner_validation", "calibration", "outer_test"):
            x_raw, y_bin, _, _ = _gather_role_arrays(role)
            if x_raw.shape[0] == 0:
                role_stats[role] = {"n_windows": 0}
                continue
            x_norm = norm.transform(x_raw)
            se_r, spe_r, pe_r = x_raw[:, :n_ch], x_raw[:, n_ch : 2 * n_ch], x_raw[:, 2 * n_ch :]
            se_n, spe_n, pe_n = x_norm[:, :n_ch], x_norm[:, n_ch : 2 * n_ch], x_norm[:, 2 * n_ch :]

            # Univariate interictal vs preictal separation using channel-mean SE, SPE, PE
            univariate_sep = {
                "SE_raw_mean_ch": _safe_binary_auc_ap_trap(y_bin, np.mean(se_r, axis=1)),
                "SPE_raw_mean_ch": _safe_binary_auc_ap_trap(y_bin, np.mean(spe_r, axis=1)),
                "PE_raw_mean_ch": _safe_binary_auc_ap_trap(y_bin, np.mean(pe_r, axis=1)),
                "SE_norm_mean_ch": _safe_binary_auc_ap_trap(y_bin, np.mean(se_n, axis=1)),
                "SPE_norm_mean_ch": _safe_binary_auc_ap_trap(y_bin, np.mean(spe_n, axis=1)),
                "PE_norm_mean_ch": _safe_binary_auc_ap_trap(y_bin, np.mean(pe_n, axis=1)),
                "max_abs_norm_entropy": _safe_binary_auc_ap_trap(y_bin, np.max(np.abs(x_norm), axis=1)),
            }
            role_stats[role] = {
                "n_windows": int(x_raw.shape[0]),
                "n_preictal": int(np.sum(y_bin == 1)),
                "n_interictal": int(np.sum(y_bin == 0)),
                "SE_raw": _summarize_entropy_block(se_r, normalized=False),
                "SPE_raw": _summarize_entropy_block(spe_r, normalized=False),
                "PE_raw": _summarize_entropy_block(pe_r, normalized=False),
                "SE_norm": _summarize_entropy_block(se_n, normalized=True),
                "SPE_norm": _summarize_entropy_block(spe_n, normalized=True),
                "PE_norm": _summarize_entropy_block(pe_n, normalized=True),
                "all_entropy_norm": _summarize_entropy_block(x_norm, normalized=True),
                "univariate_preictal_separation": univariate_sep,
            }

        fold_profiles.append(
            {
                "fold_id": int(fid),
                "n_channels": int(n_ch),
                "fit_train_median_mean": float(np.mean(norm.median_)) if norm.median_ is not None else None,
                "fit_train_iqr_min": float(np.min(norm.safe_iqr_)) if norm.safe_iqr_ is not None else None,
                "fit_train_iqr_max": float(np.max(norm.safe_iqr_)) if norm.safe_iqr_ is not None else None,
                "roles": role_stats,
            }
        )

    return {
        "n_records": len(record_profiles),
        "n_folds": len(fold_profiles),
        "timeline_drift": timeline_drift,
        "records": record_profiles,
        "folds": fold_profiles,
    }


# ==============================================================================
# PART 2: 6-MECHANISM COUNTERFACTUAL DECOMPOSITION (M2_A1 vs ABL3, SECTION 3 & 8)
# ==============================================================================
def _replace_row_logits(rows: Sequence[PredictionRow], logits: np.ndarray) -> tuple[PredictionRow, ...]:
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    if len(lg) != len(rows):
        raise ValueError(f"Logit length {len(lg)} != rows length {len(rows)}")
    probs = expit(np.clip(lg, -60.0, 60.0))
    return tuple(
        PredictionRow(
            patient_id=r.patient_id,
            branch=r.branch,
            model_id=r.model_id,
            experiment_id=r.experiment_id,
            fold_id=r.fold_id,
            split_role=r.split_role,
            seed=r.seed,
            dataset_fingerprint=r.dataset_fingerprint,
            split_fingerprint=r.split_fingerprint,
            checkpoint_fingerprint=r.checkpoint_fingerprint,
            window_id=r.window_id,
            record_id=r.record_id,
            segment_id=r.segment_id,
            event_id=r.event_id,
            window_start_sample=r.window_start_sample,
            window_end_sample=r.window_end_sample,
            patient_start_time=r.patient_start_time,
            window_end_decision_time=r.window_end_decision_time,
            continuous_target=r.continuous_target,
            label_class=r.label_class,
            tts=r.tts,
            raw_logit=float(lg[i]),
            raw_prediction=float(probs[i]),
        )
        for i, r in enumerate(rows)
    )


def _evaluate_logit_stream_fold(
    *,
    val_rows: Sequence[PredictionRow],
    cal_rows: Sequence[PredictionRow],
    outer_rows: Sequence[PredictionRow],
    outer_events: Sequence[SeizureEvent],
    eval_cfg: Phase04EvaluationConfig,
    calibration_method: str | None = None,
    override_score_threshold: float | None = None,
) -> dict[str, Any]:
    """Run exact Phase 04 calibration -> APT -> DecoupledAlarmPolicy on one fold's logit stream."""
    cal_m = str(calibration_method or eval_cfg.calibration_method).strip().lower()
    calibrator = build_calibrator(
        cal_m,
        min_class_n=eval_cfg.calibration_min_class_n,
        min_calibrated_range=eval_cfg.calibration_min_range,
        t_min=eval_cfg.calibration_t_min,
        t_max=eval_cfg.calibration_t_max,
    )
    calibrator.fit(val_rows, fit_role="inner_validation", sph_mode=eval_cfg.calibration_sph_mode)
    cal_scores = calibrator.transform_rows(cal_rows)
    outer_scores = calibrator.transform_rows(outer_rows)

    apt_res = AdaptivePercentileThresholdSelector(eval_cfg.apt).select(
        cal_rows, scores=cal_scores, selection_role="calibration"
    )
    if override_score_threshold is not None:
        pol_cfg = AlarmPolicyConfig(
            score_threshold=float(override_score_threshold),
            fp_thr_on=eval_cfg.apt.fp_thr_on,
            fp_thr_off=eval_cfg.apt.fp_thr_off,
            fp_window_s=eval_cfg.apt.fp_window_s,
            step_s=eval_cfg.apt.step_s,
            suppression_s=eval_cfg.apt.suppression_s,
            suppression_anchor=eval_cfg.apt.suppression_anchor,
            gap_factor=eval_cfg.apt.gap_factor,
            fp_warmup_policy=eval_cfg.apt.fp_warmup_policy,
            reset_on_record_boundary=eval_cfg.apt.reset_on_record_boundary,
        )
        sel_thr = float(override_score_threshold)
    else:
        pol_cfg = apt_res.alarm_policy_config
        sel_thr = float(apt_res.selected_score_threshold)

    eff_reset_rec = (str(eval_cfg.protocol_id).strip().upper() == "A0") or bool(pol_cfg.reset_on_record_boundary)
    eff_pol_cfg = AlarmPolicyConfig(
        score_threshold=pol_cfg.score_threshold,
        fp_thr_on=pol_cfg.fp_thr_on,
        fp_thr_off=pol_cfg.fp_thr_off,
        fp_window_s=pol_cfg.fp_window_s,
        step_s=pol_cfg.step_s,
        suppression_s=pol_cfg.suppression_s,
        suppression_anchor=pol_cfg.suppression_anchor,
        gap_factor=pol_cfg.gap_factor,
        fp_warmup_policy=pol_cfg.fp_warmup_policy,
        reset_on_record_boundary=eff_reset_rec,
    )
    pol_out = DecoupledAlarmPolicy(eff_pol_cfg).apply_to_rows(outer_rows, scores=outer_scores)
    clin = evaluate_clinical_predictions(
        outer_rows,
        outer_scores,
        events=outer_events,
        alarm_policy_config=eff_pol_cfg,
        protocol_id=eval_cfg.protocol_id,
        preictal_horizon_s=eval_cfg.preictal_horizon_s,
        sph_s=eval_cfg.sph_s,
        window_ranking_sph_mode=eval_cfg.window_ranking_sph_mode,
        multi_seizure_horizon_policy=eval_cfg.multi_seizure_horizon_policy,
    )

    # Map threshold back to raw logit space when TemperatureScaling succeeded
    cal_dict = calibrator.to_dict()
    cal_params = cal_dict.get("params") or {}
    temp_val = cal_params.get("temperature")
    logit_thr_equiv: float | None = None
    if math.isfinite(sel_thr) and 1e-9 < sel_thr < 1.0 - 1e-9:
        if cal_m == "temperature_scaling" and temp_val is not None and cal_dict.get("status") == "FITTED":
            logit_thr_equiv = float(temp_val) * float(scipy_logit(sel_thr))
        elif cal_m == "monotonic_platt" and cal_dict.get("status") == "FITTED":
            slope_a = cal_params.get("a")
            intercept_b = cal_params.get("b")
            if slope_a is not None and intercept_b is not None and float(slope_a) > 0.0:
                logit_thr_equiv = (float(scipy_logit(sel_thr)) - float(intercept_b)) / float(slope_a)
        elif cal_m == "raw_urgency" or cal_dict.get("status") != "FITTED":
            logit_thr_equiv = float(scipy_logit(sel_thr))

    # Mechanism (vi) per-seizure FP & refractory-suppression telemetry
    per_event_fp_diag: list[dict[str, Any]] = []
    fp_arr = np.asarray(pol_out.firing_power, dtype=np.float64)
    sup_arr = np.asarray(pol_out.suppressed, dtype=bool)
    bin_exc = np.asarray(pol_out.binary_exceedance, dtype=bool)
    for ev_entry in clin["event_ledger"]:
        eid = str(ev_entry["event_id"])
        pre_idxs = [
            i
            for i, r in enumerate(outer_rows)
            if str(r.event_id or "") == eid and r.label_class == LabelClass.PREICTAL.value
        ]
        if pre_idxs:
            pre_fp = fp_arr[pre_idxs]
            pre_sup = sup_arr[pre_idxs]
            pre_raw_logits = np.asarray([outer_rows[i].raw_logit for i in pre_idxs], dtype=np.float64)
            per_event_fp_diag.append(
                {
                    "event_id": eid,
                    "outcome": ev_entry["outcome"],
                    "warning_time_s": _safe_float(ev_entry.get("warning_time_s")),
                    "n_preictal_windows": len(pre_idxs),
                    "max_preictal_fp": float(np.max(pre_fp)),
                    "mean_preictal_fp": float(np.mean(pre_fp)),
                    "frac_preictal_fp_ge_on": float(np.mean(pre_fp >= pol_cfg.fp_thr_on)),
                    "frac_preictal_suppressed_by_refractory": float(np.mean(pre_sup)),
                    "refractory_blocked_any_high_fp_window": bool(
                        np.any(pre_sup & (pre_fp >= pol_cfg.fp_thr_on))
                    ),
                    "mean_preictal_logit": float(np.mean(pre_raw_logits)),
                    "max_preictal_logit": float(np.max(pre_raw_logits)),
                }
            )
        else:
            per_event_fp_diag.append(
                {
                    "event_id": eid,
                    "outcome": ev_entry["outcome"],
                    "warning_time_s": _safe_float(ev_entry.get("warning_time_s")),
                    "n_preictal_windows": 0,
                }
            )

    # Outer interictal exceedance rate (matching DecoupledAlarmPolicy `score >= tau` exactly)
    inter_mask = np.asarray([r.label_class == LabelClass.INTERICTAL.value for r in outer_rows], dtype=bool)
    outer_inter_exc = (
        float(np.mean(bin_exc[inter_mask]))
        if np.any(inter_mask)
        else None
    )

    return {
        "calibrator": cal_dict,
        "temperature": _safe_float(temp_val),
        "selected_score_threshold": None if math.isinf(sel_thr) else sel_thr,
        "selected_logit_threshold_equiv": _safe_float(logit_thr_equiv),
        "apt_empirical_calib_exceedance": _safe_float(apt_res.empirical_interictal_exceedance_rate),
        "outer_realized_interictal_exceedance": outer_inter_exc,
        "outer_scores": outer_scores,
        "binary_exceedance": bin_exc,
        "clinical": clin,
        "per_event_fp_diagnostics": per_event_fp_diag,
    }


def _forward_m2_actual_and_zero_entropy(
    *,
    checkpoint_path: Path,
    fold: CanonicalSplitFold,
    rows_by_role: Mapping[str, Sequence[PredictionRow]],
    temporal_layer_dir: Path,
    entropy_layer_dir: Path,
    temporal_array_name: str = "X_multiband",
    batch_size: int = 128,
    device: str = "cpu",
) -> dict[str, dict[str, np.ndarray]]:
    """Run frozen M2_A1 checkpoint forward with actual entropy AND zeroed entropy (zero retraining)."""
    verify_checkpoint_integrity(checkpoint_path)
    raw_probe = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    extra_probe = dict(raw_probe.get("extra_metadata") or {}) if isinstance(raw_probe, Mapping) else {}
    model_cfg = dict(extra_probe.get("model_cfg") or {})
    if not model_cfg:
        raise ValueError(f"Checkpoint '{checkpoint_path}' missing extra_metadata.model_cfg")

    dev = torch.device(device)
    model = build_model_from_config(model_cfg).to(dev)
    load_meta = load_checkpoint_with_mode(
        checkpoint_path,
        mode=CheckpointMode.MODEL_LOAD,
        model=model,
        map_location=dev,
        use_best_model_state=True,
    )
    model.eval()

    norm_state = load_meta.get("normalizer_state")
    if isinstance(norm_state, Mapping) and norm_state:
        normalizer = RobustEntropyNormalizer.from_dict(norm_state)
    else:
        # Fallback: fit strictly on fit_train_k (never validation/calib/outer_test!)
        fit_samples = fold.samples_for_role("fit_train", sph_mode="exclude")
        rec_e_cache: dict[str, np.ndarray] = {}
        fit_rows_e: list[np.ndarray] = []
        fit_wids: list[str] = []
        for s in fit_samples:
            rid = str(s.record_id)
            if rid not in rec_e_cache:
                _, _, _, comb = _extract_entropy_matrix_for_record(entropy_layer_dir, rid)
                rec_e_cache[rid] = comb
            fit_rows_e.append(rec_e_cache[rid][int(s.local_window_idx)])
            fit_wids.append(str(s.window_id))
        normalizer = RobustEntropyNormalizer().fit(
            np.stack(fit_rows_e, axis=0),
            split_role="fit_train",
            fold_id=fold.fold_id,
            window_ids=fit_wids,
            split_fold=fold,
        )

    # Map window_id -> local_window_idx per record via canonical fold samples
    wid_to_local_idx: dict[str, int] = {}
    for role in ("inner_validation", "calibration", "outer_test"):
        for s in fold.samples_for_role(role, sph_mode="countdown"):
            wid_to_local_idx[str(s.window_id)] = int(s.local_window_idx)

    temp_cache: dict[str, np.ndarray] = {}
    ent_cache: dict[str, np.ndarray] = {}
    outputs: dict[str, dict[str, np.ndarray]] = {}

    with torch.inference_mode():
        for role, rows in rows_by_role.items():
            n = len(rows)
            logits_actual = np.zeros(n, dtype=np.float64)
            logits_zero = np.zeros(n, dtype=np.float64)
            max_abs_z_ent = np.zeros(n, dtype=np.float64)
            mean_abs_z_ent = np.zeros(n, dtype=np.float64)

            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                b_rows = rows[start:end]
                xt_list: list[np.ndarray] = []
                xe_list: list[np.ndarray] = []
                for r in b_rows:
                    rid = str(r.record_id)
                    if rid not in temp_cache:
                        t_arrs = _load_shard_arrays(temporal_layer_dir, rid, (temporal_array_name,))
                        temp_cache[rid] = np.asarray(t_arrs[temporal_array_name], dtype=np.float32)
                    if rid not in ent_cache:
                        _, _, _, comb = _extract_entropy_matrix_for_record(entropy_layer_dir, rid)
                        ent_cache[rid] = comb
                    lidx = wid_to_local_idx[str(r.window_id)]
                    xt_list.append(temp_cache[rid][lidx])
                    xe_list.append(ent_cache[rid][lidx])

                xt_np = np.stack(xt_list, axis=0)
                xe_raw = np.stack(xe_list, axis=0)
                xe_norm = normalizer.transform(xe_raw).astype(np.float32)
                max_abs_z_ent[start:end] = np.max(np.abs(xe_norm), axis=1)
                mean_abs_z_ent[start:end] = np.mean(np.abs(xe_norm), axis=1)

                xt_t = torch.from_numpy(xt_np).to(dev)
                xe_t = torch.from_numpy(xe_norm).to(dev)
                xe_z = torch.zeros_like(xe_t)

                out_a = model(xt_t, xe_t)
                out_z = model(xt_t, xe_z)
                logits_actual[start:end] = out_a.logits.detach().cpu().numpy().reshape(-1).astype(np.float64)
                logits_zero[start:end] = out_z.logits.detach().cpu().numpy().reshape(-1).astype(np.float64)

            outputs[role] = {
                "logits_actual": logits_actual,
                "logits_zero_entropy": logits_zero,
                "delta_logit_entropy": logits_actual - logits_zero,
                "max_abs_z_ent": max_abs_z_ent,
                "mean_abs_z_ent": mean_abs_z_ent,
            }
    return outputs


def _compute_dual_ranking_summary(
    per_fold_evals: Sequence[Mapping[str, Any]],
    oof_y_list: Sequence[np.ndarray],
    oof_s_list: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Compute BOTH per-fold mean ± std AND pooled OOF ROC-AUC, step AP, and trapezoidal PR-AUC (Section 8)."""
    fold_roc = [fe["roc_auc"] for fe in per_fold_evals]
    fold_ap = [fe["average_precision"] for fe in per_fold_evals]
    fold_trap = [fe["pr_auc_trapezoidal"] for fe in per_fold_evals]
    y_all = np.concatenate(oof_y_list, axis=0) if oof_y_list else np.zeros(0, dtype=np.int64)
    s_all = np.concatenate(oof_s_list, axis=0) if oof_s_list else np.zeros(0, dtype=np.float64)
    pooled_oof = _safe_binary_auc_ap_trap(y_all, s_all)
    return {
        "per_fold_roc_auc": _safe_mean_std(fold_roc),
        "per_fold_ap": _safe_mean_std(fold_ap),
        "per_fold_pr_auc_trapezoidal": _safe_mean_std(fold_trap),
        "pooled_oof_n_windows": int(len(y_all)),
        "pooled_oof_roc_auc": pooled_oof["roc_auc"],
        "pooled_oof_ap": pooled_oof["average_precision"],
        "pooled_oof_pr_auc_trapezoidal": pooled_oof["pr_auc_trapezoidal"],
        "pooled_oof_scale_heterogeneity_warning": (
            "Pooled OOF ranking merges scores from separately calibrated per-fold models; "
            "always report alongside primary per-fold mean ± std."
        ),
    }


def _extract_oof_y_s(rows: Sequence[PredictionRow], scores: np.ndarray, *, sph_mode: str = "exclude") -> tuple[np.ndarray, np.ndarray]:
    y_l: list[int] = []
    s_l: list[float] = []
    for i, r in enumerate(rows):
        lc = str(r.label_class)
        if lc in EXCLUDED_WINDOW_CLASSES:
            continue
        if lc == LabelClass.SPH.value and sph_mode == "exclude":
            continue
        is_pos = lc == LabelClass.PREICTAL.value or (lc == LabelClass.SPH.value and sph_mode != "exclude")
        y_l.append(1 if is_pos else 0)
        s_l.append(float(scores[i]))
    return np.asarray(y_l, dtype=np.int64), np.asarray(s_l, dtype=np.float64)


def run_six_mechanism_counterfactual_decomposition(
    *,
    reader: CanonicalSplitReader,
    seizure_events: Sequence[SeizureEvent],
    eval_cfg: Phase04EvaluationConfig,
    m2_exp_dir: Path,
    abl3_exp_dir: Path,
    m4_exp_dir: Path | None,
    temporal_layer_dir: Path,
    entropy_layer_dir: Path,
    temporal_array_name: str = "X_multiband",
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run exact 6-mechanism zero-retraining counterfactual decomposition of M2_A1 vs ABL3 (+ M4_A1 ranking)."""
    ev_by_id = {str(e.event_id): e for e in seizure_events}

    streams = ("m2_actual", "m2_zero_entropy", "abl3_temporal_only", "m2_actual_at_m2zero_thr", "m2_actual_at_abl3_thr")
    fold_clins: dict[str, list[dict[str, Any]]] = {k: [] for k in streams}
    oof_ys: dict[str, list[np.ndarray]] = {k: [] for k in (*streams, "m4_a1")}
    oof_ss: dict[str, list[np.ndarray]] = {k: [] for k in (*streams, "m4_a1")}
    m4_fold_clins: list[dict[str, Any]] = []

    fold_reports: list[dict[str, Any]] = []
    all_event_comparisons: list[dict[str, Any]] = []
    fa_records_by_stream: dict[str, dict[str, int]] = {
        "m2_actual": {},
        "m2_zero_entropy": {},
        "abl3_temporal_only": {},
    }

    for fid in range(reader.n_folds):
        f_spec = reader.load_fold(fid)
        outer_events = [ev_by_id[str(eid)] for eid in f_spec.role_event_ids["outer_test"] if str(eid) in ev_by_id]

        m2_pred_dir = _locate_fold_subdir(m2_exp_dir, fid, "predictions", seed=seed)
        m2_ckpt_dir = _locate_fold_subdir(m2_exp_dir, fid, "checkpoints", seed=seed)
        abl3_pred_dir = _locate_fold_subdir(abl3_exp_dir, fid, "predictions", seed=seed)
        if m2_pred_dir is None or m2_ckpt_dir is None or abl3_pred_dir is None:
            raise FileNotFoundError(
                f"Missing M2_A1 or ABL3 artifacts for fold {fid}: "
                f"m2_pred={m2_pred_dir}, m2_ckpt={m2_ckpt_dir}, abl3_pred={abl3_pred_dir}"
            )
        m2_ckpt = m2_ckpt_dir / "best_inner_val.pt"

        b_m2 = PredictionBundleValidator.validate_directory(
            m2_pred_dir,
            split_fold=f_spec,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode="countdown",
            verify_checksums=True,
            strict=True,
        )
        b_abl3 = PredictionBundleValidator.validate_directory(
            abl3_pred_dir,
            split_fold=f_spec,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode="countdown",
            verify_checksums=True,
            strict=True,
        )

        m2_rows_by_role = {
            r: b_m2.role_rows(r) for r in ("inner_validation", "calibration", "outer_test")
        }
        abl3_rows_by_role = {
            r: b_abl3.role_rows(r) for r in ("inner_validation", "calibration", "outer_test")
        }

        cf_fwd = _forward_m2_actual_and_zero_entropy(
            checkpoint_path=m2_ckpt,
            fold=f_spec,
            rows_by_role=m2_rows_by_role,
            temporal_layer_dir=temporal_layer_dir,
            entropy_layer_dir=entropy_layer_dir,
            temporal_array_name=temporal_array_name,
            device=device,
        )

        # Replay parity receipt vs saved M2_A1 predictions.npz
        saved_outer_logits = np.asarray([r.raw_logit for r in m2_rows_by_role["outer_test"]], dtype=np.float64)
        replay_outer_logits = cf_fwd["outer_test"]["logits_actual"]
        max_abs_replay_diff = float(np.max(np.abs(saved_outer_logits - replay_outer_logits))) if len(saved_outer_logits) else 0.0

        # Build zero-entropy counterfactual rows on exact same canonical windows
        m2z_val = _replace_row_logits(m2_rows_by_role["inner_validation"], cf_fwd["inner_validation"]["logits_zero_entropy"])
        m2z_cal = _replace_row_logits(m2_rows_by_role["calibration"], cf_fwd["calibration"]["logits_zero_entropy"])
        m2z_out = _replace_row_logits(m2_rows_by_role["outer_test"], cf_fwd["outer_test"]["logits_zero_entropy"])

        eval_m2 = _evaluate_logit_stream_fold(
            val_rows=m2_rows_by_role["inner_validation"],
            cal_rows=m2_rows_by_role["calibration"],
            outer_rows=m2_rows_by_role["outer_test"],
            outer_events=outer_events,
            eval_cfg=eval_cfg,
        )
        eval_m2z = _evaluate_logit_stream_fold(
            val_rows=m2z_val,
            cal_rows=m2z_cal,
            outer_rows=m2z_out,
            outer_events=outer_events,
            eval_cfg=eval_cfg,
        )
        eval_abl3 = _evaluate_logit_stream_fold(
            val_rows=abl3_rows_by_role["inner_validation"],
            cal_rows=abl3_rows_by_role["calibration"],
            outer_rows=abl3_rows_by_role["outer_test"],
            outer_events=outer_events,
            eval_cfg=eval_cfg,
        )

        # Mechanism (v) cross-threshold counterfactuals: M2_actual scores at M2_zero & ABL3 thresholds
        eval_m2_at_m2z_thr = _evaluate_logit_stream_fold(
            val_rows=m2_rows_by_role["inner_validation"],
            cal_rows=m2_rows_by_role["calibration"],
            outer_rows=m2_rows_by_role["outer_test"],
            outer_events=outer_events,
            eval_cfg=eval_cfg,
            override_score_threshold=(
                eval_m2z["selected_score_threshold"]
                if eval_m2z["selected_score_threshold"] is not None
                else float("inf")
            ),
        )
        eval_m2_at_abl3_thr = _evaluate_logit_stream_fold(
            val_rows=m2_rows_by_role["inner_validation"],
            cal_rows=m2_rows_by_role["calibration"],
            outer_rows=m2_rows_by_role["outer_test"],
            outer_events=outer_events,
            eval_cfg=eval_cfg,
            override_score_threshold=(
                eval_abl3["selected_score_threshold"]
                if eval_abl3["selected_score_threshold"] is not None
                else float("inf")
            ),
        )

        for key, ev_obj, o_rows in (
            ("m2_actual", eval_m2, m2_rows_by_role["outer_test"]),
            ("m2_zero_entropy", eval_m2z, m2z_out),
            ("abl3_temporal_only", eval_abl3, abl3_rows_by_role["outer_test"]),
            ("m2_actual_at_m2zero_thr", eval_m2_at_m2z_thr, m2_rows_by_role["outer_test"]),
            ("m2_actual_at_abl3_thr", eval_m2_at_abl3_thr, m2_rows_by_role["outer_test"]),
        ):
            fold_clins[key].append(ev_obj["clinical"])
            yo, so = _extract_oof_y_s(o_rows, ev_obj["outer_scores"], sph_mode=eval_cfg.window_ranking_sph_mode)
            oof_ys[key].append(yo)
            oof_ss[key].append(so)

        for key, ev_obj in (
            ("m2_actual", eval_m2),
            ("m2_zero_entropy", eval_m2z),
            ("abl3_temporal_only", eval_abl3),
        ):
            for ep in ev_obj["clinical"]["alarm_episode_ledger"]:
                if ep["classification"] == "FA":
                    rid = str(ep["onset_record_id"])
                    fa_records_by_stream[key][rid] = fa_records_by_stream[key].get(rid, 0) + 1

        if m4_exp_dir is not None:
            m4_pred_dir = _locate_fold_subdir(m4_exp_dir, fid, "predictions", seed=seed)
            if m4_pred_dir is not None:
                b_m4 = PredictionBundleValidator.validate_directory(
                    m4_pred_dir,
                    split_fold=f_spec,
                    expected_roles=("inner_validation", "calibration", "outer_test"),
                    sph_mode="countdown",
                    verify_checksums=True,
                    strict=True,
                )
                eval_m4 = _evaluate_logit_stream_fold(
                    val_rows=b_m4.role_rows("inner_validation"),
                    cal_rows=b_m4.role_rows("calibration"),
                    outer_rows=b_m4.role_rows("outer_test"),
                    outer_events=outer_events,
                    eval_cfg=eval_cfg,
                )
                m4_fold_clins.append(eval_m4["clinical"])
                ym4, sm4 = _extract_oof_y_s(
                    b_m4.role_rows("outer_test"),
                    eval_m4["outer_scores"],
                    sph_mode=eval_cfg.window_ranking_sph_mode,
                )
                oof_ys["m4_a1"].append(ym4)
                oof_ss["m4_a1"].append(sm4)

        # Quantify Mechanisms (i), (ii), (iii) on outer_test & calibration windows
        out_delta = cf_fwd["outer_test"]["delta_logit_entropy"]
        out_zmax = cf_fwd["outer_test"]["max_abs_z_ent"]
        out_classes = np.asarray([r.label_class for r in m2_rows_by_role["outer_test"]])
        out_pre_m = out_classes == LabelClass.PREICTAL.value
        out_int_m = out_classes == LabelClass.INTERICTAL.value

        abl3_outer_logits = np.asarray([r.raw_logit for r in abl3_rows_by_role["outer_test"]], dtype=np.float64)
        m2z_outer_logits = cf_fwd["outer_test"]["logits_zero_entropy"]
        backbone_corr = _safe_corr(m2z_outer_logits, abl3_outer_logits)
        outlier_shift_corr = _safe_corr(out_zmax, np.abs(out_delta))

        # Per-seizure side-by-side decomposition
        m2_fp_by_ev = {d["event_id"]: d for d in eval_m2["per_event_fp_diagnostics"]}
        m2z_fp_by_ev = {d["event_id"]: d for d in eval_m2z["per_event_fp_diagnostics"]}
        abl3_fp_by_ev = {d["event_id"]: d for d in eval_abl3["per_event_fp_diagnostics"]}
        for ev in outer_events:
            eid = str(ev.event_id)
            ev_pre_idxs = [
                i
                for i, r in enumerate(m2_rows_by_role["outer_test"])
                if str(r.event_id or "") == eid and r.label_class == LabelClass.PREICTAL.value
            ]
            ev_delta = out_delta[ev_pre_idxs] if ev_pre_idxs else np.zeros(0, dtype=np.float64)
            ev_zmax = out_zmax[ev_pre_idxs] if ev_pre_idxs else np.zeros(0, dtype=np.float64)
            all_event_comparisons.append(
                {
                    "fold_id": int(fid),
                    "event_id": eid,
                    "record_id": str(ev.record_id),
                    "m2_actual": m2_fp_by_ev.get(eid),
                    "m2_zero_entropy": m2z_fp_by_ev.get(eid),
                    "abl3_temporal_only": abl3_fp_by_ev.get(eid),
                    "mean_entropy_delta_logit_preictal": float(np.mean(ev_delta)) if len(ev_delta) else None,
                    "p95_abs_entropy_delta_logit_preictal": float(np.percentile(np.abs(ev_delta), 95.0)) if len(ev_delta) else None,
                    "max_abs_entropy_iqr_preictal": float(np.max(ev_zmax)) if len(ev_zmax) else None,
                }
            )

        fold_reports.append(
            {
                "fold_id": int(fid),
                "m2_checkpoint_replay_max_abs_logit_diff": max_abs_replay_diff,
                "mechanism_i_feature_outliers": {
                    "outer_interictal_max_abs_iqr": float(np.max(out_zmax[out_int_m])) if np.any(out_int_m) else None,
                    "outer_interictal_p99_abs_iqr": float(np.percentile(out_zmax[out_int_m], 99.0)) if np.any(out_int_m) else None,
                    "outer_preictal_max_abs_iqr": float(np.max(out_zmax[out_pre_m])) if np.any(out_pre_m) else None,
                    "corr_max_abs_iqr_vs_abs_delta_logit": outlier_shift_corr,
                },
                "mechanism_ii_direct_mlp_logit_shift": {
                    "outer_interictal_mean_delta_logit": float(np.mean(out_delta[out_int_m])) if np.any(out_int_m) else None,
                    "outer_interictal_std_delta_logit": float(np.std(out_delta[out_int_m])) if np.any(out_int_m) else None,
                    "outer_preictal_mean_delta_logit": float(np.mean(out_delta[out_pre_m])) if np.any(out_pre_m) else None,
                    "outer_preictal_std_delta_logit": float(np.std(out_delta[out_pre_m])) if np.any(out_pre_m) else None,
                    "outer_p95_abs_delta_logit": float(np.percentile(np.abs(out_delta), 95.0)) if len(out_delta) else None,
                    "calib_mean_delta_logit": float(np.mean(cf_fwd["calibration"]["delta_logit_entropy"])),
                    "calib_p95_abs_delta_logit": float(np.percentile(np.abs(cf_fwd["calibration"]["delta_logit_entropy"]), 95.0)),
                },
                "mechanism_iii_cotrained_backbone_shift": {
                    "m2_zero_vs_abl3_outer_logit_corr": backbone_corr,
                    "m2_actual_roc_auc": _safe_float(eval_m2["clinical"]["roc_auc"]),
                    "m2_zero_roc_auc": _safe_float(eval_m2z["clinical"]["roc_auc"]),
                    "abl3_roc_auc": _safe_float(eval_abl3["clinical"]["roc_auc"]),
                    "m2_actual_ap": _safe_float(eval_m2["clinical"]["average_precision"]),
                    "m2_zero_ap": _safe_float(eval_m2z["clinical"]["average_precision"]),
                    "abl3_ap": _safe_float(eval_abl3["clinical"]["average_precision"]),
                },
                "mechanism_iv_temperature_scaling": {
                    "T_m2_actual": eval_m2["temperature"],
                    "T_m2_zero_entropy": eval_m2z["temperature"],
                    "T_abl3": eval_abl3["temperature"],
                },
                "mechanism_v_apt_threshold_shift": {
                    "tau_m2_actual": eval_m2["selected_score_threshold"],
                    "tau_m2_zero_entropy": eval_m2z["selected_score_threshold"],
                    "tau_abl3": eval_abl3["selected_score_threshold"],
                    "logit_tau_m2_actual": eval_m2["selected_logit_threshold_equiv"],
                    "logit_tau_m2_zero_entropy": eval_m2z["selected_logit_threshold_equiv"],
                    "logit_tau_abl3": eval_abl3["selected_logit_threshold_equiv"],
                    "outer_exc_m2_actual": eval_m2["outer_realized_interictal_exceedance"],
                    "outer_exc_m2_zero_entropy": eval_m2z["outer_realized_interictal_exceedance"],
                    "outer_exc_abl3": eval_abl3["outer_realized_interictal_exceedance"],
                },
                "mechanism_vi_fp_and_refractory": {
                    "tp_m2_actual": eval_m2["clinical"]["tp"],
                    "tp_m2_zero_entropy": eval_m2z["clinical"]["tp"],
                    "tp_abl3": eval_abl3["clinical"]["tp"],
                    "fa_m2_actual": eval_m2["clinical"]["fa_episodes"],
                    "fa_m2_zero_entropy": eval_m2z["clinical"]["fa_episodes"],
                    "fa_abl3": eval_abl3["clinical"]["fa_episodes"],
                },
            }
        )

    pooled_streams: dict[str, Any] = {}
    for key in streams:
        pooled_streams[key] = {
            "clinical_pooled": aggregate_fold_evaluations(fold_clins[key])["pooled"],
            "dual_ranking_section8": _compute_dual_ranking_summary(fold_clins[key], oof_ys[key], oof_ss[key]),
        }
    if m4_fold_clins:
        pooled_streams["m4_a1"] = {
            "clinical_pooled": aggregate_fold_evaluations(m4_fold_clins)["pooled"],
            "dual_ranking_section8": _compute_dual_ranking_summary(m4_fold_clins, oof_ys["m4_a1"], oof_ss["m4_a1"]),
        }

    return {
        "n_folds": reader.n_folds,
        "pooled_stream_comparison": pooled_streams,
        "per_seizure_7_event_decomposition": all_event_comparisons,
        "fa_episodes_by_record": fa_records_by_stream,
        "per_fold_six_mechanism_table": fold_reports,
    }


# ==============================================================================
# PART 3: THRESHOLD NON-STATIONARITY, CALIBRATION INVARIANCE & DEV-POOL APT (SECTION 7)
# ==============================================================================
def run_threshold_nonstationarity_audit(
    *,
    experiments: Mapping[str, Mapping[str, Any]],
    eval_yaml: Path,
    seizure_events: Sequence[SeizureEvent],
    seed: int = 42,
) -> dict[str, Any]:
    """Audit fold-to-fold threshold drift, calibration-variant invariance, and dev-pooled raw APT."""
    ev_by_id = {str(e.event_id): e for e in seizure_events}
    exp_results: dict[str, Any] = {}

    for exp_label, spec in experiments.items():
        reader: CanonicalSplitReader = spec["reader"]
        exp_dir: Path = Path(spec["exp_dir"])
        protocol_id = str(spec.get("protocol_id", reader.load_fold(0).protocol_id)).upper()
        f0 = reader.load_fold(0)
        eval_cfg = _load_eval_config_from_yaml(
            eval_yaml,
            protocol_id=protocol_id,
            window_s=float(reader.window_s),
            step_s=float(reader.step_s),
            preictal_horizon_s=float(f0.preictal_horizon_s),
            sph_s=float(f0.sph_s),
        )

        cal_methods = ("raw_urgency", "temperature_scaling", "monotonic_platt")
        fold_clins_by_cal: dict[str, list[dict[str, Any]]] = {m: [] for m in cal_methods}
        fold_drift_rows: list[dict[str, Any]] = []
        monotone_diff_rows: list[dict[str, Any]] = []

        # Development-only fold-local pooled interictal APT (inner_validation ∪ calibration under raw_urgency)
        dev_pool_clins: list[dict[str, Any]] = []
        dev_pool_fold_stats: list[dict[str, Any]] = []

        for fid in range(reader.n_folds):
            f_spec = reader.load_fold(fid)
            pred_dir = _locate_fold_subdir(exp_dir, fid, "predictions", seed=seed)
            if pred_dir is None:
                raise FileNotFoundError(f"Missing predictions directory for {exp_label} fold {fid} under {exp_dir}")
            bundle = PredictionBundleValidator.validate_directory(
                pred_dir,
                split_fold=f_spec,
                expected_roles=("inner_validation", "calibration", "outer_test"),
                sph_mode="countdown",
                verify_checksums=True,
                strict=True,
            )
            val_rows = bundle.role_rows("inner_validation")
            cal_rows = bundle.role_rows("calibration")
            outer_rows = bundle.role_rows("outer_test")
            outer_events = [
                ev_by_id[str(eid)] for eid in f_spec.role_event_ids["outer_test"] if str(eid) in ev_by_id
            ]

            evals_by_cal: dict[str, dict[str, Any]] = {}
            for cm in cal_methods:
                ev_c = _evaluate_logit_stream_fold(
                    val_rows=val_rows,
                    cal_rows=cal_rows,
                    outer_rows=outer_rows,
                    outer_events=outer_events,
                    eval_cfg=eval_cfg,
                    calibration_method=cm,
                )
                evals_by_cal[cm] = ev_c
                fold_clins_by_cal[cm].append(ev_c["clinical"])

            # Quantify calibration_k interictal percentiles (raw & temperature-scaled)
            cal_inter_raw = np.asarray(
                [r.raw_prediction for r in cal_rows if r.label_class == LabelClass.INTERICTAL.value],
                dtype=np.float64,
            )
            temp_cal = build_calibrator(
                "temperature_scaling",
                min_class_n=eval_cfg.calibration_min_class_n,
                min_calibrated_range=eval_cfg.calibration_min_range,
            )
            temp_cal.fit(val_rows, fit_role="inner_validation", sph_mode=eval_cfg.calibration_sph_mode)
            cal_scores_ts = temp_cal.transform_rows(cal_rows)
            cal_inter_ts = cal_scores_ts[
                np.asarray([r.label_class == LabelClass.INTERICTAL.value for r in cal_rows], dtype=bool)
            ]

            def _pcts(arr: np.ndarray) -> dict[str, float | None]:
                if len(arr) == 0:
                    return {"p90": None, "p95": None, "p97": None, "p99": None}
                q90, q95, q97, q99 = np.percentile(arr, [90.0, 95.0, 97.0, 99.0])
                return {"p90": float(q90), "p95": float(q95), "p97": float(q97), "p99": float(q99)}

            fold_drift_rows.append(
                {
                    "fold_id": int(fid),
                    "n_calib_interictal_windows": int(len(cal_inter_raw)),
                    "calib_interictal_hours": round(float(len(cal_inter_raw)) * eval_cfg.step_s / 3600.0, 4),
                    "inner_val_temperature_T": evals_by_cal["temperature_scaling"]["temperature"],
                    "calib_raw_interictal_percentiles": _pcts(cal_inter_raw),
                    "calib_temp_scaled_interictal_percentiles": _pcts(cal_inter_ts),
                    "apt_tau_raw": evals_by_cal["raw_urgency"]["selected_score_threshold"],
                    "apt_tau_temp_scaled": evals_by_cal["temperature_scaling"]["selected_score_threshold"],
                    "apt_tau_monotonic_platt": evals_by_cal["monotonic_platt"]["selected_score_threshold"],
                    "outer_realized_exc_raw": evals_by_cal["raw_urgency"]["outer_realized_interictal_exceedance"],
                    "outer_realized_exc_temp_scaled": evals_by_cal["temperature_scaling"]["outer_realized_interictal_exceedance"],
                    "outer_realized_exc_monotonic_platt": evals_by_cal["monotonic_platt"]["outer_realized_interictal_exceedance"],
                    "nominal_target_exc": float(eval_cfg.apt.interictal_fa_pct) / 100.0,
                }
            )

            # Exact binary window-exceedance invariance check: raw_urgency vs temp_scaling & monotonic_platt
            b_raw = evals_by_cal["raw_urgency"]["binary_exceedance"]
            b_ts = evals_by_cal["temperature_scaling"]["binary_exceedance"]
            b_pl = evals_by_cal["monotonic_platt"]["binary_exceedance"]
            monotone_diff_rows.append(
                {
                    "fold_id": int(fid),
                    "n_outer_windows": int(len(b_raw)),
                    "n_diff_windows_raw_vs_temp_scaling": int(np.sum(b_raw != b_ts)),
                    "frac_diff_windows_raw_vs_temp_scaling": float(np.mean(b_raw != b_ts)) if len(b_raw) else 0.0,
                    "n_diff_windows_raw_vs_monotonic_platt": int(np.sum(b_raw != b_pl)),
                    "frac_diff_windows_raw_vs_monotonic_platt": float(np.mean(b_raw != b_pl)) if len(b_raw) else 0.0,
                    "temp_scaling_status": evals_by_cal["temperature_scaling"]["calibrator"].get("status"),
                    "monotonic_platt_status": evals_by_cal["monotonic_platt"]["calibrator"].get("status"),
                }
            )

            # 3. Development-only fold-local pooled interictal APT (inner_validation ∪ calibration, raw_urgency)
            dev_pool_rows = tuple(val_rows) + tuple(cal_rows)
            assert_no_outer_test_leakage(dev_pool_rows, context=f"dev_pool_apt_{exp_label}_fold_{fid}")
            dev_pool_wids = {str(r.window_id) for r in dev_pool_rows}
            outer_wids = {str(r.window_id) for r in outer_rows}
            fit_wids = set(f_spec.fit_train_window_ids)
            if (dev_pool_wids & outer_wids) or (dev_pool_wids & fit_wids):
                raise AssertionError(
                    f"Development-pool APT disjointness violated on {exp_label} fold {fid}!"
                )

            dev_pool_raw_scores = np.asarray([r.raw_prediction for r in dev_pool_rows], dtype=np.float64)
            apt_dev_pool = AdaptivePercentileThresholdSelector(eval_cfg.apt).select(
                dev_pool_rows,
                scores=dev_pool_raw_scores,
                selection_role="dev_pooled_inner_val_plus_calibration",
            )
            ev_dev_pool = _evaluate_logit_stream_fold(
                val_rows=val_rows,
                cal_rows=cal_rows,
                outer_rows=outer_rows,
                outer_events=outer_events,
                eval_cfg=eval_cfg,
                calibration_method="raw_urgency",
                override_score_threshold=float(apt_dev_pool.selected_score_threshold),
            )
            dev_pool_clins.append(ev_dev_pool["clinical"])
            n_dev_pool_inter = int(
                sum(1 for r in dev_pool_rows if r.label_class == LabelClass.INTERICTAL.value)
            )
            dev_pool_fold_stats.append(
                {
                    "fold_id": int(fid),
                    "n_dev_pool_interictal_windows": n_dev_pool_inter,
                    "dev_pool_interictal_hours": round(float(n_dev_pool_inter) * eval_cfg.step_s / 3600.0, 4),
                    "apt_tau_dev_pool_raw": ev_dev_pool["selected_score_threshold"],
                    "outer_realized_exc_dev_pool_raw": ev_dev_pool["outer_realized_interictal_exceedance"],
                    "outer_test_accessed_during_selection": False,
                }
            )

        cal_variant_summary = {
            cm: {
                "pooled": aggregate_fold_evaluations(fold_clins_by_cal[cm])["pooled"],
                "tau_across_folds": _safe_mean_std(
                    [
                        r[
                            "apt_tau_raw"
                            if cm == "raw_urgency"
                            else ("apt_tau_temp_scaled" if cm == "temperature_scaling" else "apt_tau_monotonic_platt")
                        ]
                        for r in fold_drift_rows
                    ]
                ),
                "outer_realized_exc_across_folds": _safe_mean_std(
                    [
                        r[
                            "outer_realized_exc_raw"
                            if cm == "raw_urgency"
                            else (
                                "outer_realized_exc_temp_scaled"
                                if cm == "temperature_scaling"
                                else "outer_realized_exc_monotonic_platt"
                            )
                        ]
                        for r in fold_drift_rows
                    ]
                ),
            }
            for cm in cal_methods
        }

        dev_pool_summary = {
            "pooled": aggregate_fold_evaluations(dev_pool_clins)["pooled"],
            "tau_across_folds": _safe_mean_std([r["apt_tau_dev_pool_raw"] for r in dev_pool_fold_stats]),
            "outer_realized_exc_across_folds": _safe_mean_std(
                [r["outer_realized_exc_dev_pool_raw"] for r in dev_pool_fold_stats]
            ),
            "mean_dev_pool_interictal_hours": _safe_mean_std(
                [r["dev_pool_interictal_hours"] for r in dev_pool_fold_stats]
            ),
            "mean_calib_only_interictal_hours": _safe_mean_std(
                [r["calib_interictal_hours"] for r in fold_drift_rows]
            ),
            "outer_test_accessed_during_selection": False,
            "per_fold": dev_pool_fold_stats,
        }

        exp_results[exp_label] = {
            "protocol_id": protocol_id,
            "n_folds": reader.n_folds,
            "temperature_across_folds": _safe_mean_std([r["inner_val_temperature_T"] for r in fold_drift_rows]),
            "calibration_variants": cal_variant_summary,
            "monotone_quantile_invariance_audit": {
                "theorem_note": (
                    "Any strictly increasing map g preserves exact order statistics; quantile-selected APT "
                    "binary exceedances 1[g(z) > Q_p(g(Z_cal))] match 1[z > Q_p(Z_cal)] up to linear "
                    "interpolation between adjacent order statistics at non-integer p*(n-1) indices, "
                    "floating-point rounding, or calibrator abstention fallbacks."
                ),
                "total_diff_windows_raw_vs_temp_scaling": int(
                    sum(r["n_diff_windows_raw_vs_temp_scaling"] for r in monotone_diff_rows)
                ),
                "total_diff_windows_raw_vs_monotonic_platt": int(
                    sum(r["n_diff_windows_raw_vs_monotonic_platt"] for r in monotone_diff_rows)
                ),
                "per_fold": monotone_diff_rows,
            },
            "dev_pooled_interictal_apt_raw": dev_pool_summary,
            "per_fold_drift": fold_drift_rows,
        }

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "experiments_audited": sorted(exp_results.keys()),
        "experiments": exp_results,
    }


def _stage_artifacts_from_drive(
    *,
    work_dir: Path,
    cache_root: Path,
    patient_id: str,
    records: Sequence[RecordMetadata],
    need_temporal_layer: bool = True,
) -> dict[str, Path]:
    """Download required Phase 05 predictions, checkpoints & Layer-3/4 shards read-only from Google Drive."""
    from src.preprocessing.drive_sync import DriveApiV3Backend

    backend = DriveApiV3Backend()
    staged_exps: dict[str, Path] = {}

    # 1. Stage Layer-3 entropy shards (and Layer-4 temporal shards for M2_A1 forward replay)
    ent_dir = cache_root / "branch_a" / "window_features" / patient_id
    ent_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        rid = str(rec.record_id)
        meta_dst = ent_dir / f"{rid}.meta.json"
        if not meta_dst.is_file():
            backend.download_and_verify_file(
                f"cache/branch_a/window_features/{patient_id}/{rid}.meta.json",
                meta_dst,
            )
        ent_meta = json.loads(meta_dst.read_text(encoding="utf-8"))
        ent_arrays = ent_meta.get("arrays", {}) if isinstance(ent_meta, Mapping) else {}
        for arr_key in ("SE", "SPE", "PE", "start_samples", "end_samples"):
            if arr_key in ent_arrays and isinstance(ent_arrays[arr_key], Mapping):
                fname = str(ent_arrays[arr_key]["filename"])
                dst = ent_dir / fname
                if not dst.is_file():
                    backend.download_and_verify_file(
                        f"cache/branch_a/window_features/{patient_id}/{fname}",
                        dst,
                    )

    if need_temporal_layer:
        tmp_dir = cache_root / "branch_a" / "model_ready" / "xds_128hz_bands_channels_time" / patient_id
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for rec in records:
            rid = str(rec.record_id)
            meta_dst = tmp_dir / f"{rid}.meta.json"
            if not meta_dst.is_file():
                backend.download_and_verify_file(
                    f"cache/branch_a/model_ready/xds_128hz_bands_channels_time/{patient_id}/{rid}.meta.json",
                    meta_dst,
                )
            tmp_meta = json.loads(meta_dst.read_text(encoding="utf-8"))
            tmp_arrays = tmp_meta.get("arrays", {}) if isinstance(tmp_meta, Mapping) else {}
            for arr_key in ("X_multiband", "start_samples", "end_samples"):
                if arr_key in tmp_arrays and isinstance(tmp_arrays[arr_key], Mapping):
                    fname = str(tmp_arrays[arr_key]["filename"])
                    dst = tmp_dir / fname
                    if not dst.is_file():
                        backend.download_and_verify_file(
                            f"cache/branch_a/model_ready/xds_128hz_bands_channels_time/{patient_id}/{fname}",
                            dst,
                        )

    # 2. Stage existing experiment predictions & checkpoints (M2_A1 needs best_inner_val.pt too)
    for label, meta in DEFAULT_PHASE05_DRIVE_EXPERIMENTS.items():
        local_exp = work_dir / label
        rem_base = str(meta["drive_rel_dir"]).strip("/")
        n_folds = int(meta["n_folds"])
        for fid in range(n_folds):
            pred_dst = local_exp / f"fold_{fid}" / "predictions"
            pred_dst.mkdir(parents=True, exist_ok=True)
            for fn in ("predictions.npz", "predictions.csv", "predictions.jsonl", "predictions_manifest.sha256.json"):
                fp = pred_dst / fn
                if not fp.is_file():
                    backend.download_and_verify_file(f"{rem_base}/fold_{fid}/predictions/{fn}", fp)
            if label == "M2_A1":
                ck_dst = local_exp / f"fold_{fid}" / "checkpoints"
                ck_dst.mkdir(parents=True, exist_ok=True)
                for fn in ("best_inner_val.pt", "best_inner_val.pt.sha256.json"):
                    fp = ck_dst / fn
                    if not fp.is_file():
                        backend.download_and_verify_file(f"{rem_base}/fold_{fid}/checkpoints/{fn}", fp)
        staged_exps[label] = local_exp
    return staged_exps


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 05.1 Zero-Retraining Entropy Mechanism & Threshold Non-Stationarity Analyzer"
    )
    parser.add_argument("--patient-id", type=str, default="chb01")
    parser.add_argument(
        "--split-manifest-a1",
        type=Path,
        default=REPO_ROOT / "artifacts" / "phase01" / "chb01_split_manifest_A1.json",
    )
    parser.add_argument(
        "--split-manifest-a0",
        type=Path,
        default=REPO_ROOT / "artifacts" / "phase01" / "chb01_split_manifest_A0.json",
    )
    parser.add_argument(
        "--records-json",
        type=Path,
        default=REPO_ROOT / "data_manifests" / "chb01_records.json",
    )
    parser.add_argument(
        "--events-csv",
        type=Path,
        default=REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv",
    )
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase04_evaluation.yaml",
    )
    parser.add_argument("--cache-root", type=Path, default=REPO_ROOT / "cache")
    parser.add_argument("--temporal-layer-rel", type=str, default=None)
    parser.add_argument("--entropy-layer-rel", type=str, default=None)
    parser.add_argument("--temporal-array-name", type=str, default="X_multiband")
    parser.add_argument("--m2-dir", type=Path, default=None, help="Local directory containing M2_A1 fold artifacts.")
    parser.add_argument("--abl3-dir", type=Path, default=None, help="Local directory containing ABL3 fold artifacts.")
    parser.add_argument("--m4-dir", type=Path, default=None, help="Optional local directory for M4_A1 fold artifacts.")
    parser.add_argument("--m1-a1-dir", type=Path, default=None, help="Optional local directory for M1_A1 fold artifacts.")
    parser.add_argument("--m1-a0-dir", type=Path, default=None, help="Optional local directory for M1_A0 fold artifacts.")
    parser.add_argument(
        "--download-from-drive",
        action="store_true",
        help="Automatically download existing Phase 05 artifacts & shards read-only from primary Google Drive.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "phase05_1" / "_drive_staged",
        help="Local staging cache when --download-from-drive is set.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "phase05_1",
        help="Directory for p05_1_entropy_mechanism_audit.json & p05_1_threshold_nonstationarity_audit.json.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    records_json = _resolve_path(args.records_json, base=REPO_ROOT)
    events_csv = _resolve_path(args.events_csv, base=REPO_ROOT)
    split_a1_path = _resolve_path(args.split_manifest_a1, base=REPO_ROOT)
    split_a0_path = _resolve_path(args.split_manifest_a0, base=REPO_ROOT) if args.split_manifest_a0 else None
    eval_yaml = _resolve_path(args.eval_config, base=REPO_ROOT)
    cache_root = _resolve_path(args.cache_root, base=REPO_ROOT)
    output_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = read_records_json(records_json)
    seizure_events = read_seizure_events_csv(events_csv)
    reader_a1 = CanonicalSplitReader(
        split_manifest_path=split_a1_path,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
    )
    reader_a0 = (
        CanonicalSplitReader(
            split_manifest_path=split_a0_path,
            records_manifest_path=records_json,
            seizure_events_path=events_csv,
        )
        if (split_a0_path is not None and split_a0_path.is_file())
        else None
    )

    staged: dict[str, Path] = {}
    if args.download_from_drive:
        staged = _stage_artifacts_from_drive(
            work_dir=_resolve_path(args.work_dir, base=REPO_ROOT),
            cache_root=cache_root,
            patient_id=str(args.patient_id),
            records=records,
            need_temporal_layer=True,
        )

    m2_dir = args.m2_dir or staged.get("M2_A1")
    abl3_dir = args.abl3_dir or staged.get("ABL3")
    m4_dir = args.m4_dir or staged.get("M4_A1")
    m1_a1_dir = args.m1_a1_dir or staged.get("M1_A1")
    m1_a0_dir = args.m1_a0_dir or staged.get("M1_A0")

    temp_rel = args.temporal_layer_rel or f"branch_a/model_ready/xds_128hz_bands_channels_time/{args.patient_id}"
    ent_rel = args.entropy_layer_rel or f"branch_a/window_features/{args.patient_id}"
    temporal_dir = cache_root / temp_rel
    entropy_dir = cache_root / ent_rel

    f0_a1 = reader_a1.load_fold(0)
    eval_cfg_a1 = _load_eval_config_from_yaml(
        eval_yaml,
        protocol_id="A1",
        window_s=float(reader_a1.window_s),
        step_s=float(reader_a1.step_s),
        preictal_horizon_s=float(f0_a1.preictal_horizon_s),
        sph_s=float(f0_a1.sph_s),
    )

    # ── Artifact A: Entropy Mechanism Audit (Section 3 & Section 8) ───────────
    ent_profiles = analyze_entropy_feature_profiles(
        reader=reader_a1,
        records=records,
        entropy_layer_dir=entropy_dir,
    )
    counterfactual = None
    if m2_dir is not None and abl3_dir is not None:
        counterfactual = run_six_mechanism_counterfactual_decomposition(
            reader=reader_a1,
            seizure_events=seizure_events,
            eval_cfg=eval_cfg_a1,
            m2_exp_dir=_resolve_path(m2_dir, base=REPO_ROOT),
            abl3_exp_dir=_resolve_path(abl3_dir, base=REPO_ROOT),
            m4_exp_dir=_resolve_path(m4_dir, base=REPO_ROOT) if m4_dir is not None else None,
            temporal_layer_dir=temporal_dir,
            entropy_layer_dir=entropy_dir,
            temporal_array_name=str(args.temporal_array_name),
            seed=int(args.seed),
            device=str(args.device),
        )

    artifact_a = sanitize_json_value(
        {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "patient_id": str(args.patient_id),
            "protocol_id": "A1",
            "zero_retraining_verified": True,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "entropy_feature_profiles": ent_profiles,
            "six_mechanism_counterfactual_m2_vs_abl3": counterfactual,
        }
    )
    art_a_path = output_dir / "p05_1_entropy_mechanism_audit.json"
    write_verified_json_artifact(art_a_path, artifact_a)

    # ── Artifact B: Threshold Non-Stationarity Audit (Section 7) ──────────────
    exp_map: dict[str, dict[str, Any]] = {}
    for label, dpath, rdr, proto in (
        ("M4_A1", m4_dir, reader_a1, "A1"),
        ("M2_A1", m2_dir, reader_a1, "A1"),
        ("ABL3", abl3_dir, reader_a1, "A1"),
        ("M1_A1", m1_a1_dir, reader_a1, "A1"),
        ("M1_A0", m1_a0_dir, reader_a0, "A0"),
    ):
        if dpath is not None and rdr is not None:
            exp_map[label] = {
                "reader": rdr,
                "exp_dir": _resolve_path(dpath, base=REPO_ROOT),
                "protocol_id": proto,
            }

    artifact_b = sanitize_json_value(
        {
            "patient_id": str(args.patient_id),
            "zero_retraining_verified": True,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            **run_threshold_nonstationarity_audit(
                experiments=exp_map,
                eval_yaml=eval_yaml,
                seizure_events=seizure_events,
                seed=int(args.seed),
            ),
        }
    )
    art_b_path = output_dir / "p05_1_threshold_nonstationarity_audit.json"
    write_verified_json_artifact(art_b_path, artifact_b)

    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "entropy_mechanism_audit_path": str(art_a_path),
                "threshold_nonstationarity_audit_path": str(art_b_path),
                "experiments_audited": list(exp_map.keys()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
