"""Phase 04 Evaluation Artifact Writers, Headless Diagnostic Plots, Summary Tables & Durable Sync.

Provides production-grade output exports for `Phase04Evaluator` and `colab/05_evaluate.ipynb`:
  - Atomic verified CSV writers (`event_ledger.csv`, `alarm_episode_ledger.csv` + `.sha256.json`)
  - Atomic verified NPZ sequence writer (`alarm_sequence.npz` + `.sha256.json`)
  - Compact verified `metrics.json` writer (+ `.sha256.json`)
  - Atomic `effective_evaluation_config.yaml` and structured JSONL `evaluation.log` writers
  - Headless (`matplotlib` `Agg`) diagnostic figures:
      * `figures/roc_pr_calibration.png` (ROC, exact AP vs trapezoidal PR-AUC, reliability diagram)
      * `figures/alarm_timeline_apt_vs_ltt.png` (chronological `outer_test` APT vs LTT timeline)
  - Formatted Markdown clinical comparison, DOCX-vs-target reference, and 18-field provenance tables
  - Two-phase verified durable cloud sync (`sync_evaluation_tree_durable`) committing
    `evaluation_manifest.json` strictly LAST after all sub-artifacts and figures pass SHA-256 checks.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve
import yaml

from src.data.schema import LabelClass, SeizureEvent
from src.evaluation.alarm_policy import AlarmPolicyConfig, AlarmPolicyOutput, DecoupledAlarmPolicy
from src.evaluation.metrics import EXCLUDED_WINDOW_CLASSES
from src.evaluation.validator import (
    EVALUATION_SCHEMA_VERSION,
    PredictionBundle,
    PredictionRow,
    sanitize_json_value,
    sha256_file,
    write_json_atomic,
    write_verified_json_artifact,
)

EVENT_LEDGER_COLUMNS: tuple[str, ...] = (
    "event_id",
    "record_id",
    "patient_onset_s",
    "patient_offset_s",
    "preictal_window_start_s",
    "sph_start_s",
    "outcome",
    "warning_time_s",
    "first_valid_alarm_episode_id",
    "first_valid_alarm_onset_s",
    "first_valid_alarm_record_id",
    "late_alarm_episode_ids",
    "has_eligible_preictal_coverage",
    "n_eligible_preictal_windows",
    "n_preictal_continuity_segments",
)

ALARM_EPISODE_LEDGER_COLUMNS: tuple[str, ...] = (
    "episode_id",
    "classification",
    "start_idx",
    "end_idx",
    "onset_decision_time",
    "last_active_decision_time",
    "deactivation_decision_time",
    "termination_reason",
    "duration_s",
    "n_active_windows",
    "onset_record_id",
    "onset_segment_id",
    "onset_window_id",
    "onset_label_class",
    "matched_tp_event_ids",
    "matched_late_event_ids",
    "overlapping_horizon_event_ids",
    "deactivated_by_gap",
    "dragged_across_preictal_boundary",
)

# Historical archival DOCX (29-EDF subset, non-comparable protocol) & project multi-fold targets.
DOCX_HISTORICAL_29EDF_REFERENCE: dict[str, Any] = {
    "label": "DOCX Historical (29-EDF subset, archival context)",
    "sensitivity_pct": 71.4,
    "far_per_h": 0.410,
    "roc_auc": 0.792,
    "pr_auc": 0.272,
    "median_warning_s": 570.0,
}

PROJECT_CLINICAL_TARGETS: dict[str, Any] = {
    "label": "Project Target (Full Multi-Fold Protocol)",
    "sensitivity_pct_min": 80.0,
    "far_per_h_max": 0.500,
    "roc_auc_min": 0.750,
    "pr_auc_min": 0.500,
    "median_warning_s_min": 120.0,
}


def write_bytes_atomic(path: Path, payload_bytes: bytes) -> tuple[str, int]:
    """Atomically write raw bytes with fsync and return `(sha256, byte_size)`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        return hashlib.sha256(payload_bytes).hexdigest(), len(payload_bytes)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def write_verified_bytes_artifact(
    artifact_path: Path | str,
    payload_bytes: bytes,
    *,
    identity_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Atomically write binary/CSV/NPZ bytes alongside a `.sha256.json` integrity sidecar."""
    dest = Path(artifact_path)
    sha, byte_size = write_bytes_atomic(dest, payload_bytes)
    sidecar_path = dest.with_name(f"{dest.name}.sha256.json")
    sidecar = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "artifact_file": dest.name,
        "sha256": sha,
        "byte_size": byte_size,
        "identity_fingerprints": dict(identity_fingerprints or {}),
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(sidecar_path, sidecar)
    return {
        "artifact_path": str(dest),
        "sidecar_path": str(sidecar_path),
        "sha256": sha,
        "byte_size": byte_size,
    }


def can_resume_verified_file_artifact(
    artifact_path: Path | str,
    *,
    expected_fingerprints: Mapping[str, str],
) -> bool:
    """Verify an arbitrary on-disk artifact against its `.sha256.json` sidecar and identity fingerprints."""
    dest = Path(artifact_path)
    sidecar_path = dest.with_name(f"{dest.name}.sha256.json")
    if not dest.is_file() or not sidecar_path.is_file():
        return False
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(sidecar, Mapping):
            return False
        if int(dest.stat().st_size) != int(sidecar.get("byte_size", -1)):
            return False
        if sha256_file(dest).lower() != str(sidecar.get("sha256", "")).lower():
            return False
        stored_fps = sidecar.get("identity_fingerprints")
        if not isinstance(stored_fps, Mapping):
            return False
        for key, exp_val in expected_fingerprints.items():
            if str(stored_fps.get(key, "")) != str(exp_val):
                return False
        return True
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return False


def _format_csv_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return ""
    if isinstance(val, (list, tuple)):
        return ";".join(str(x) for x in val)
    return str(val)


def write_event_ledger_csv(
    csv_path: Path | str,
    event_ledger: Sequence[Mapping[str, Any]],
    *,
    identity_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write `event_ledger.csv` (+ `.sha256.json`) with canonical 15-column schema."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EVENT_LEDGER_COLUMNS)
    for entry in event_ledger:
        writer.writerow([_format_csv_cell(entry.get(col)) for col in EVENT_LEDGER_COLUMNS])
    return write_verified_bytes_artifact(
        csv_path,
        buf.getvalue().encode("utf-8"),
        identity_fingerprints=identity_fingerprints,
    )


def write_alarm_episode_ledger_csv(
    csv_path: Path | str,
    alarm_episode_ledger: Sequence[Mapping[str, Any]],
    *,
    identity_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write `alarm_episode_ledger.csv` (+ `.sha256.json`) with canonical 16-column schema."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(ALARM_EPISODE_LEDGER_COLUMNS)
    for entry in alarm_episode_ledger:
        writer.writerow([_format_csv_cell(entry.get(col)) for col in ALARM_EPISODE_LEDGER_COLUMNS])
    return write_verified_bytes_artifact(
        csv_path,
        buf.getvalue().encode("utf-8"),
        identity_fingerprints=identity_fingerprints,
    )


def compute_method_policy_output(
    rows: Sequence[PredictionRow],
    scores: np.ndarray,
    *,
    method_payload: Mapping[str, Any],
    protocol_id: str,
) -> AlarmPolicyOutput:
    """Deterministically reconstruct `AlarmPolicyOutput` for an active/resumed method payload."""
    pol_raw = dict(method_payload["threshold_selection"]["alarm_policy_config"])
    thr_raw = pol_raw.get("score_threshold")
    score_thr = float("inf") if (thr_raw == "inf" or thr_raw is None) else float(thr_raw)
    proto = str(protocol_id).strip().upper()
    cfg = AlarmPolicyConfig(
        score_threshold=score_thr,
        fp_thr_on=float(pol_raw["fp_thr_on"]),
        fp_thr_off=float(pol_raw["fp_thr_off"]),
        fp_window_s=float(pol_raw["fp_window_s"]),
        step_s=float(pol_raw["step_s"]),
        suppression_s=float(pol_raw["suppression_s"]),
        suppression_anchor=str(pol_raw["suppression_anchor"]),
        gap_factor=float(pol_raw["gap_factor"]),
        fp_warmup_policy=str(pol_raw["fp_warmup_policy"]),
        reset_on_record_boundary=(proto == "A0") or bool(pol_raw.get("reset_on_record_boundary", False)),
    )
    return DecoupledAlarmPolicy(cfg).apply_to_rows(rows, scores=scores)


def write_alarm_sequence_npz(
    npz_path: Path | str,
    rows: Sequence[PredictionRow],
    scores: np.ndarray,
    policy_output: AlarmPolicyOutput,
    *,
    identity_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write `alarm_sequence.npz` (+ `.sha256.json`) containing per-window calibrated scores & alarm state."""
    bio = io.BytesIO()
    np.savez_compressed(
        bio,
        window_id=np.array([r.window_id for r in rows], dtype=np.str_),
        record_id=np.array([r.record_id for r in rows], dtype=np.str_),
        segment_id=np.array([r.segment_id for r in rows], dtype=np.str_),
        patient_start_time=np.array([r.patient_start_time for r in rows], dtype=np.float64),
        window_end_decision_time=np.array([r.window_end_decision_time for r in rows], dtype=np.float64),
        continuous_target=np.array([r.continuous_target for r in rows], dtype=np.float64),
        label_class=np.array([r.label_class for r in rows], dtype=np.str_),
        raw_logit=np.array([r.raw_logit for r in rows], dtype=np.float64),
        raw_prediction=np.array([r.raw_prediction for r in rows], dtype=np.float64),
        calibrated_score=np.asarray(scores, dtype=np.float64),
        binary_exceedance=np.asarray(policy_output.binary_exceedance, dtype=np.int8),
        firing_power=np.asarray(policy_output.firing_power, dtype=np.float64),
        alarm=np.asarray(policy_output.alarm, dtype=np.int8),
        suppressed=np.asarray(policy_output.suppressed, dtype=bool),
        onset_eligible=np.asarray(policy_output.onset_eligible, dtype=bool),
        segment_breaks=np.asarray(policy_output.segment_breaks, dtype=bool),
    )
    return write_verified_bytes_artifact(
        npz_path,
        bio.getvalue(),
        identity_fingerprints=identity_fingerprints,
    )


def write_method_metrics_json(
    metrics_path: Path | str,
    method_payload: Mapping[str, Any],
    *,
    identity_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write standalone compact `metrics.json` (+ `.sha256.json`) without duplicating full CSV ledgers."""
    outer_clean = {
        k: v
        for k, v in dict(method_payload["outer_test_evaluation"]).items()
        if k not in ("event_ledger", "alarm_episode_ledger")
    }
    calib_clean = {
        k: v
        for k, v in dict(method_payload["calibration_diagnostic_evaluation"]).items()
        if k not in ("event_ledger", "alarm_episode_ledger")
    }
    compact_payload = sanitize_json_value(
        {
            "schema_version": method_payload.get("schema_version", EVALUATION_SCHEMA_VERSION),
            "method": method_payload.get("method"),
            "identity": method_payload.get("identity"),
            "threshold_selection": method_payload.get("threshold_selection"),
            "outer_test_metrics": outer_clean,
            "calibration_diagnostic_metrics": calib_clean,
        }
    )
    return write_verified_json_artifact(
        metrics_path,
        compact_payload,
        identity_fingerprints=identity_fingerprints,
    )


def write_effective_evaluation_config_yaml(
    yaml_path: Path | str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically write `effective_evaluation_config.yaml` and return `(sha256, byte_size)` metadata."""
    dest = Path(yaml_path)
    clean_payload = sanitize_json_value(dict(payload))
    encoded = yaml.safe_dump(clean_payload, sort_keys=False).encode("utf-8")
    sha, byte_size = write_bytes_atomic(dest, encoded)
    return {"artifact_path": str(dest), "sha256": sha, "byte_size": byte_size}


def append_evaluation_log_jsonl(
    log_path: Path | str,
    event_type: str,
    details: Mapping[str, Any] | None = None,
) -> None:
    """Append one structured JSONL event with `flush()` + `os.fsync()` to `evaluation.log`."""
    dest = Path(log_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = sanitize_json_value(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": str(event_type),
            **(dict(details or {})),
        }
    )
    line = (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with dest.open("ab") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _extract_ranked_y_and_scores(
    rows: Sequence[PredictionRow],
    scores: np.ndarray,
    *,
    sph_mode: str = "exclude",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(y_bin, cal_scores, raw_scores)` over ranked `outer_test` windows."""
    y_list: list[int] = []
    cal_list: list[float] = []
    raw_list: list[float] = []
    for idx, r in enumerate(rows):
        if r.label_class in EXCLUDED_WINDOW_CLASSES:
            continue
        if r.label_class == LabelClass.SPH.value and sph_mode == "exclude":
            continue
        is_pos = (
            r.label_class == LabelClass.PREICTAL.value
            or (r.label_class == LabelClass.SPH.value and sph_mode != "exclude")
        )
        y_list.append(1 if is_pos else 0)
        cal_list.append(float(scores[idx]))
        raw_list.append(float(r.raw_prediction))
    return (
        np.asarray(y_list, dtype=np.int32),
        np.asarray(cal_list, dtype=np.float64),
        np.asarray(raw_list, dtype=np.float64),
    )


def render_evaluation_figures(
    figures_dir: Path | str,
    *,
    patient_id: str,
    fold_id: int,
    protocol_id: str,
    outer_rows: Sequence[PredictionRow],
    outer_scores: np.ndarray,
    calibrator_summary: Mapping[str, Any],
    window_ranking_sph_mode: str,
    preictal_horizon_s: float,
    sph_s: float,
    outer_events: Sequence[SeizureEvent],
    apt_payload: Mapping[str, Any] | None,
    apt_policy_out: AlarmPolicyOutput | None,
    ltt_payload: Mapping[str, Any] | None,
    ltt_policy_out: AlarmPolicyOutput | None,
) -> dict[str, dict[str, Any]]:
    """Render headless (`Agg`) publication diagnostic PNGs atomically into `evaluation/figures/`."""
    fig_root = Path(figures_dir)
    fig_root.mkdir(parents=True, exist_ok=True)
    receipts: dict[str, dict[str, Any]] = {}

    # ── Figure 1: ROC, Precision-Recall (Exact AP vs Trap PR-AUC), Reliability ─
    roc_pr_path = fig_root / "roc_pr_calibration.png"
    y_bin, s_cal, s_raw = _extract_ranked_y_and_scores(
        outer_rows,
        outer_scores,
        sph_mode=window_ranking_sph_mode,
    )
    has_both_classes = (len(y_bin) > 0) and (0 < int(np.sum(y_bin == 1)) < len(y_bin))

    ref_eval: Mapping[str, Any] | None = None
    if apt_payload is not None:
        ref_eval = apt_payload.get("outer_test_evaluation")
    elif ltt_payload is not None:
        ref_eval = ltt_payload.get("outer_test_evaluation")

    fig1, axes1 = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=140)
    fig1.suptitle(
        f"Phase 04 Locked Outer-Test Ranking & Score Calibration — {patient_id} | Fold {fold_id} | Protocol {protocol_id}",
        fontsize=11.5,
        fontweight="bold",
    )

    # Panel A: ROC
    ax_roc = axes1[0]
    ax_roc.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#888888", linewidth=1.1, label="Chance (0.500)")
    if has_both_classes:
        fpr, tpr, _ = roc_curve(y_bin, s_cal)
        roc_val = ref_eval.get("roc_auc") if ref_eval is not None else None
        roc_txt = f"{float(roc_val):.4f}" if isinstance(roc_val, (int, float)) and math.isfinite(float(roc_val)) else "N/A"
        ax_roc.plot(fpr, tpr, color="#1b5e20", linewidth=2.0, label=f"ROC-AUC = {roc_txt}")
    else:
        ax_roc.text(0.5, 0.5, "Single-class outer_test\n(ROC undefined)", ha="center", va="center", fontsize=10)
    ax_roc.set_title("A. Outer-Test ROC Curve", fontsize=10.5)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.grid(True, alpha=0.25)
    ax_roc.legend(loc="lower right", fontsize=8.5)

    # Panel B: Precision-Recall (Exact Step-Wise AP vs Trapezoidal PR-AUC)
    ax_pr = axes1[1]
    if has_both_classes:
        prec, rec, _ = precision_recall_curve(y_bin, s_cal)
        prev = float(np.mean(y_bin))
        ap_val = ref_eval.get("average_precision") if ref_eval is not None else None
        pr_val = ref_eval.get("pr_auc_trapezoidal") if ref_eval is not None else None
        ap_txt = f"{float(ap_val):.4f}" if isinstance(ap_val, (int, float)) and math.isfinite(float(ap_val)) else "N/A"
        pr_txt = f"{float(pr_val):.4f}" if isinstance(pr_val, (int, float)) and math.isfinite(float(pr_val)) else "N/A"
        ax_pr.step(
            rec,
            prec,
            where="post",
            color="#0d47a1",
            linewidth=1.9,
            label=f"Exact AP = {ap_txt}\nTrap PR-AUC = {pr_txt}",
        )
        ax_pr.axhline(prev, linestyle="--", color="#888888", linewidth=1.1, label=f"Prevalence = {prev:.4f}")
    else:
        ax_pr.text(0.5, 0.5, "Single-class outer_test\n(PR curve undefined)", ha="center", va="center", fontsize=10)
    ax_pr.set_title("B. Precision-Recall (AP vs PR-AUC)", fontsize=10.5)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.02)
    ax_pr.grid(True, alpha=0.25)
    if ax_pr.get_legend_handles_labels()[0]:
        ax_pr.legend(loc="upper right", fontsize=8.5)

    # Panel C: Reliability Diagram (Raw Urgency vs Calibrated Score)
    ax_rel = axes1[2]
    ax_rel.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#888888", linewidth=1.1, label="Perfect calibration")
    if len(y_bin) > 0:
        edges = np.linspace(0.0, 1.0, 11)
        for series, lbl, clr, mkr in (
            (s_raw, "Raw urgency", "#ef6c00", "s"),
            (s_cal, f"Calibrated ({calibrator_summary.get('method', 'unknown')})", "#6a1b9a", "o"),
        ):
            xs: list[float] = []
            ys: list[float] = []
            for b in range(10):
                lo, hi = edges[b], edges[b + 1]
                mask = (series >= lo) & (series <= hi if b == 9 else series < hi)
                if int(np.sum(mask)) > 0:
                    xs.append(float(np.mean(series[mask])))
                    ys.append(float(np.mean(y_bin[mask])))
            if xs:
                ax_rel.plot(xs, ys, marker=mkr, markersize=4.5, linewidth=1.6, color=clr, label=lbl)
    cal_status = str(calibrator_summary.get("status", "UNKNOWN"))
    fit_role = str(calibrator_summary.get("fit_role", ""))
    ax_rel.set_title(f"C. Reliability ({cal_status}, fit={fit_role})", fontsize=10.0)
    ax_rel.set_xlabel("Mean Predicted Score")
    ax_rel.set_ylabel("Empirical Preictal Fraction")
    ax_rel.set_xlim(-0.02, 1.02)
    ax_rel.set_ylim(-0.02, 1.02)
    ax_rel.grid(True, alpha=0.25)
    ax_rel.legend(loc="upper left", fontsize=8.0)

    fig1.tight_layout()
    buf1 = io.BytesIO()
    fig1.savefig(buf1, format="png")
    plt.close(fig1)
    sha1, size1 = write_bytes_atomic(roc_pr_path, buf1.getvalue())
    receipts["figures/roc_pr_calibration.png"] = {"sha256": sha1, "byte_size": size1}

    # ── Figure 2: Chronological Outer-Test Alarm Timeline (APT vs LTT) ─────────
    timeline_path = fig_root / "alarm_timeline_apt_vs_ltt.png"
    t_hours = (
        np.array([r.window_end_decision_time / 3600.0 for r in outer_rows], dtype=np.float64)
        if outer_rows
        else np.zeros(0, dtype=np.float64)
    )

    fig2, axes2 = plt.subplots(2, 1, figsize=(15.5, 6.8), dpi=140, sharex=True)
    fig2.suptitle(
        f"Phase 04 Chronological Outer-Test Alarm Timeline (APT vs LTT) — {patient_id} | Fold {fold_id} | Protocol {protocol_id}",
        fontsize=11.5,
        fontweight="bold",
    )

    panel_specs = [
        ("A. APT (Heuristic Interictal Quantile)", apt_payload, apt_policy_out, axes2[0]),
        ("B. LTT (Fixed-Sequence Multiple Testing)", ltt_payload, ltt_policy_out, axes2[1]),
    ]
    for title_prefix, payload, pol_out, ax in panel_specs:
        if payload is None or pol_out is None or len(t_hours) == 0:
            ax.text(
                0.5,
                0.5,
                f"{title_prefix}: method not executed in current subset or empty outer_test",
                ha="center",
                va="center",
                fontsize=10.5,
                transform=ax.transAxes,
            )
            ax.set_title(title_prefix, fontsize=10.5)
            ax.grid(True, alpha=0.25)
            continue

        for ev_idx, ev in enumerate(outer_events):
            t_sz_h = float(ev.patient_onset_s) / 3600.0
            t_pre_h = (float(ev.patient_onset_s) - float(preictal_horizon_s)) / 3600.0
            t_sph_h = (float(ev.patient_onset_s) - float(sph_s)) / 3600.0
            ax.axvspan(
                t_pre_h,
                t_sph_h,
                color="#fff59d",
                alpha=0.45,
                label="SOP valid warning zone" if ev_idx == 0 else None,
            )
            ax.axvspan(
                t_sph_h,
                t_sz_h,
                color="#ffccbc",
                alpha=0.55,
                label="SPH intervention zone" if ev_idx == 0 else None,
            )
            ax.axvline(
                t_sz_h,
                color="#b71c1c",
                linewidth=1.8,
                linestyle="-",
                label="Seizure onset" if ev_idx == 0 else None,
            )

        ax.plot(t_hours, outer_scores, color="#90caf9", linewidth=0.9, alpha=0.75, label="Calibrated score")
        ax.plot(t_hours, pol_out.firing_power, color="#1565c0", linewidth=1.4, label="Firing Power (FP_t)")

        thr_sel = payload.get("threshold_selection", {})
        pol_cfg = thr_sel.get("alarm_policy_config", {})
        raw_thr = thr_sel.get("selected_score_threshold")
        if raw_thr != "inf" and raw_thr is not None:
            ax.axhline(
                float(raw_thr),
                color="#6a1b9a",
                linestyle=":",
                linewidth=1.2,
                label=f"score_thr = {float(raw_thr):.4f}",
            )
        fp_on = float(pol_cfg.get("fp_thr_on", 0.50))
        fp_off = float(pol_cfg.get("fp_thr_off", 0.25))
        ax.axhline(fp_on, color="#2e7d32", linestyle="--", linewidth=1.2, label=f"FP_on = {fp_on:.2f}")
        ax.axhline(fp_off, color="#558b2f", linestyle="-.", linewidth=1.0, label=f"FP_off = {fp_off:.2f}")

        for ep_i, ep in enumerate(pol_out.episodes):
            ax.axvspan(
                float(ep.onset_decision_time) / 3600.0,
                float(ep.deactivation_decision_time) / 3600.0,
                color="#ef5350",
                alpha=0.28,
                label="Active alarm episode" if ep_i == 0 else None,
            )

        ev_metrics = payload.get("outer_test_evaluation", {})
        g_status = thr_sel.get("guarantee_status", thr_sel.get("status", "SELECTED"))
        tp_v = ev_metrics.get("tp", 0)
        ne_v = ev_metrics.get("n_events", 0)
        fa_v = ev_metrics.get("fa_episodes", 0)
        far_v = ev_metrics.get("far_per_h")
        far_txt = f"{float(far_v):.3f}" if isinstance(far_v, (int, float)) and math.isfinite(float(far_v)) else "N/A"
        ax.set_title(
            f"{title_prefix} | status={g_status} | TP={tp_v}/{ne_v} | FA={fa_v} (FAR/h={far_txt})",
            fontsize=10.0,
        )
        ax.set_ylabel("Score / FP")
        ax.set_ylim(-0.04, 1.06)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", ncol=4, fontsize=7.5)

    axes2[1].set_xlabel("Patient Continuous Timeline Decision Time (hours)")
    fig2.tight_layout()
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png")
    plt.close(fig2)
    sha2, size2 = write_bytes_atomic(timeline_path, buf2.getvalue())
    receipts["figures/alarm_timeline_apt_vs_ltt.png"] = {"sha256": sha2, "byte_size": size2}
    return receipts


def _fmt_num(val: Any, fmt: str = ".4f", suffix: str = "", na: str = "N/A") -> str:
    if val is None or val == "inf":
        return "inf" if val == "inf" else na
    try:
        f = float(val)
    except (TypeError, ValueError):
        return na
    if not math.isfinite(f):
        return "inf" if math.isinf(f) and f > 0 else na
    return f"{f:{fmt}}{suffix}"


def _fmt_pct(val: Any, decimals: int = 1, na: str = "N/A") -> str:
    if val is None:
        return na
    try:
        f = float(val)
    except (TypeError, ValueError):
        return na
    if not math.isfinite(f):
        return na
    return f"{100.0 * f:.{decimals}f}%"


def format_evaluation_summary_markdown(
    *,
    bundle: PredictionBundle,
    calibration_payload: Mapping[str, Any],
    apt_payload: Mapping[str, Any] | None,
    ltt_payload: Mapping[str, Any] | None,
    comparison_payload: Mapping[str, Any],
    total_protocol_folds: int | None = None,
    ltt_heuristic_payload: Mapping[str, Any] | None = None,
) -> str:
    """Format the required 12-column clinical table, DOCX-vs-target reference table, and 18-field provenance table."""
    lines: list[str] = []
    proto = str(comparison_payload.get("protocol_id", "A1"))
    fold_str = f"Fold {bundle.fold_id}"
    exp_id = str(bundle.experiment_id)

    is_single_fold_pilot = (total_protocol_folds is None) or (int(total_protocol_folds) > 1)
    if is_single_fold_pilot:
        n_out_ev = 0
        if apt_payload is not None:
            n_out_ev = int(apt_payload.get("outer_test_evaluation", {}).get("n_events", 0))
        elif ltt_payload is not None:
            n_out_ev = int(ltt_payload.get("outer_test_evaluation", {}).get("n_events", 0))
        elif ltt_heuristic_payload is not None:
            n_out_ev = int(ltt_heuristic_payload.get("outer_test_evaluation", {}).get("n_events", 0))
        lines.append(
            f"> **Pilot Scope Notice (`{bundle.patient_id}` `{proto}` `{fold_str}`, `n_events={n_out_ev}` in `outer_test`):** "
            "Single-fold pilot results validate end-to-end zero-leakage calibration, decoupled alarm hysteresis, "
            "and statistical risk-control mechanics; clinical target achievement requires full pooled multi-fold evaluation."
        )
        lines.append("")

    # 1. Exact Required 12-Column Primary Evaluation Summary Table
    lines.append("### 1. Outer-Test Clinical & Window-Level Evaluation Summary")
    lines.append(
        "| Experiment | Protocol | Fold | Threshold | TP/Events | Sensitivity | FAR/h | ROC-AUC | AP | PR-AUC | Median Warning | TIW |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")

    method_entries: list[tuple[str, Mapping[str, Any]]] = []
    if apt_payload is not None:
        method_entries.append(("APT", apt_payload))
    if ltt_payload is not None:
        method_entries.append(("LTT", ltt_payload))
    if ltt_heuristic_payload is not None:
        method_entries.append(("LTT-Heuristic", ltt_heuristic_payload))

    for label, payload in method_entries:
        thr_sel = payload.get("threshold_selection", {})
        ev = payload.get("outer_test_evaluation", {})
        raw_thr = thr_sel.get("selected_score_threshold")
        thr_cell = f"{label} (inf / abstained)" if raw_thr == "inf" else f"{label} ({_fmt_num(raw_thr, '.4f')})"
        tp_cell = f"{int(ev.get('tp', 0))}/{int(ev.get('n_events', 0))}"
        lines.append(
            f"| `{exp_id}` | `{proto}` | `{bundle.fold_id}` | {thr_cell} | {tp_cell} | "
            f"{_fmt_pct(ev.get('sensitivity'), 1)} | {_fmt_num(ev.get('far_per_h'), '.3f')} | "
            f"{_fmt_num(ev.get('roc_auc'), '.4f')} | {_fmt_num(ev.get('average_precision'), '.4f')} | "
            f"{_fmt_num(ev.get('pr_auc_trapezoidal'), '.4f')} | "
            f"{_fmt_num(ev.get('median_warning_time_s'), '.1f', 's')} | "
            f"{_fmt_pct(ev.get('tiw_interictal'), 2)} |"
        )

    lines.append("")

    # 2. Historical DOCX (29-EDF Archival Context) vs Project Target Reference Table
    lines.append("### 2. Historical DOCX (`29-EDF` Archival Context) vs Project Multi-Fold Targets")
    lines.append("| Reference Benchmark | Sensitivity | FAR/h | ROC-AUC | AUC-PR | Median Warning | Comparability Note |")
    lines.append("|---|---|---|---|---|---|---|")
    lines.append(
        f"| {DOCX_HISTORICAL_29EDF_REFERENCE['label']} | "
        f"{DOCX_HISTORICAL_29EDF_REFERENCE['sensitivity_pct']:.1f}% | "
        f"{DOCX_HISTORICAL_29EDF_REFERENCE['far_per_h']:.3f} | "
        f"{DOCX_HISTORICAL_29EDF_REFERENCE['roc_auc']:.3f} | "
        f"{DOCX_HISTORICAL_29EDF_REFERENCE['pr_auc']:.3f} | "
        f"{DOCX_HISTORICAL_29EDF_REFERENCE['median_warning_s']:.1f}s | "
        "Archival 29-EDF subset & legacy post-processing (non-comparable to 42-EDF `A1`) |"
    )
    lines.append(
        f"| {PROJECT_CLINICAL_TARGETS['label']} | "
        f">={PROJECT_CLINICAL_TARGETS['sensitivity_pct_min']:.1f}% | "
        f"<={PROJECT_CLINICAL_TARGETS['far_per_h_max']:.3f} | "
        f">={PROJECT_CLINICAL_TARGETS['roc_auc_min']:.3f} | "
        f">={PROJECT_CLINICAL_TARGETS['pr_auc_min']:.3f} | "
        f">={PROJECT_CLINICAL_TARGETS['median_warning_s_min']:.1f}s | "
        "Assessed on pooled multi-fold `outer_test` (not single-fold pilot) |"
    )
    lines.append("")

    # 3. Complete 18-Field Auxiliary Clinical & Statistical Provenance Table
    cal_info = calibration_payload.get("calibrator", {})
    cal_desc = f"{cal_info.get('method', 'unknown')} ({cal_info.get('status', 'UNKNOWN')}, fit={cal_info.get('fit_role', 'n/a')})"
    outer_rows = bundle.role_rows("outer_test")
    n_excluded_windows = sum(
        1 for r in outer_rows if r.label_class in EXCLUDED_WINDOW_CLASSES or r.label_class == LabelClass.SPH.value
    )
    invalid_missing_str = f"0 invalid/missing ({len(bundle.errors)} bundle errors; {n_excluded_windows} SPH/ictal/postictal excluded from ranking)"

    lines.append("### 3. Complete Clinical Alarm Policy, Exposure & Statistical Guarantee Provenance")
    headers = ["Field"] + [lbl for lbl, _ in method_entries]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    def _aux_val(lbl: str, payload: Mapping[str, Any], field_key: str) -> str:
        thr_sel = payload.get("threshold_selection", {})
        ev = payload.get("outer_test_evaluation", {})
        pol = ev.get("alarm_policy_config", thr_sel.get("alarm_policy_config", {}))
        sny = ev.get("snyder_chance_tests", {})
        ci = ev.get("clopper_pearson_95_ci", [None, None])
        if field_key == "calibration_method":
            return f"`{cal_desc}`"
        if field_key == "score_threshold":
            return f"`{_fmt_num(thr_sel.get('selected_score_threshold'), '.6f')}`"
        if field_key == "fp_on":
            return _fmt_num(pol.get("fp_thr_on"), ".2f")
        if field_key == "fp_off":
            return _fmt_num(pol.get("fp_thr_off"), ".2f")
        if field_key == "fp_duration":
            return _fmt_num(pol.get("fp_window_s"), ".1f", "s")
        if field_key == "suppression_duration":
            return f"{_fmt_num(pol.get('suppression_s'), '.1f', 's')} ({pol.get('suppression_anchor', 'post_deactivation')})"
        if field_key == "actual_monitored_hours":
            return _fmt_num(ev.get("actual_monitored_hours"), ".4f", "h")
        if field_key == "interictal_hours":
            return _fmt_num(ev.get("interictal_exposure_hours"), ".4f", "h")
        if field_key == "alarm_eligible_hours":
            return _fmt_num(ev.get("alarm_eligible_interictal_hours"), ".4f", "h")
        if field_key == "fa_count":
            return str(int(ev.get("fa_episodes", 0)))
        if field_key == "fn_late":
            return str(int(ev.get("fn_late", 0)))
        if field_key == "fn_miss":
            return str(int(ev.get("fn_miss", 0)))
        if field_key == "events_without_coverage":
            return str(int(ev.get("events_without_eligible_coverage", 0)))
        if field_key == "invalid_missing_windows":
            return invalid_missing_str
        if field_key == "clopper_pearson_ci":
            lo = _fmt_pct(ci[0] if isinstance(ci, Sequence) and len(ci) > 0 else None, 1)
            hi = _fmt_pct(ci[1] if isinstance(ci, Sequence) and len(ci) > 1 else None, 1)
            return f"[{lo}, {hi}]"
        if field_key == "snyder_p_values":
            p_pois = _fmt_num(sny.get("snyder_poisson_p_value"), ".4g")
            p_tiw = _fmt_num(sny.get("snyder_tiw_p_value"), ".4g")
            return f"Poisson p={p_pois}; TIW p={p_tiw}"
        if field_key == "guarantee_status":
            if lbl == "APT":
                st = str(thr_sel.get("status", "SELECTED"))
                return f"`APT_{st}_HEURISTIC_NO_FORMAL_RISK_BOUND`"
            gs = str(thr_sel.get("guarantee_status", "UNKNOWN"))
            dv = str(thr_sel.get("deployment_validity", ""))
            return f"`{gs}` ({dv})" if dv else f"`{gs}`"
        return "N/A"

    aux_fields = [
        ("Calibration method", "calibration_method"),
        ("Score threshold", "score_threshold"),
        ("FP-on", "fp_on"),
        ("FP-off", "fp_off"),
        ("FP duration", "fp_duration"),
        ("Suppression duration", "suppression_duration"),
        ("Actual monitored hours", "actual_monitored_hours"),
        ("Interictal hours", "interictal_hours"),
        ("Alarm-eligible hours", "alarm_eligible_hours"),
        ("FA count", "fa_count"),
        ("FN_LATE", "fn_late"),
        ("FN_MISS", "fn_miss"),
        ("Events without eligible coverage", "events_without_coverage"),
        ("Invalid/missing windows", "invalid_missing_windows"),
        ("Clopper-Pearson 95% CI", "clopper_pearson_ci"),
        ("Snyder Poisson & TIW p-values", "snyder_p_values"),
        ("Statistical guarantee status", "guarantee_status"),
    ]
    for display_name, fkey in aux_fields:
        row_cells = [display_name] + [_aux_val(lbl, pay, fkey) for lbl, pay in method_entries]
        lines.append("| " + " | ".join(row_cells) + " |")

    return "\n".join(lines)


def collect_evaluation_files_inventory(eval_root: Path) -> dict[str, dict[str, Any]]:
    """Collect relative POSIX paths, byte sizes, and SHA-256 checksums for every file under `evaluation/`."""
    files_map: dict[str, dict[str, Any]] = {}
    for p in sorted(eval_root.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "evaluation_manifest.json" or ".tmp." in p.name or ".part." in p.name:
            continue
        rel = p.relative_to(eval_root).as_posix()
        files_map[rel] = {
            "byte_size": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    return files_map


def restore_evaluation_tree_if_needed(
    eval_root: Path,
    durable_sync_manager: Any,
) -> dict[str, Any]:
    """Restore verified evaluation sub-artifacts from durable filesystem mirror or Drive v3 if local dir is empty."""
    restored: list[str] = []
    if durable_sync_manager is None:
        return {"restored_count": 0, "restored_files": restored}

    # 1. Durable filesystem mirror restore
    dur_dir: Path | None = getattr(durable_sync_manager, "durable_sync_dir", None)
    if dur_dir is not None and dur_dir.is_dir():
        for src in sorted(dur_dir.rglob("*")):
            if not src.is_file() or ".part." in src.name or ".tmp." in src.name:
                continue
            rel = src.relative_to(dur_dir).as_posix()
            dst = eval_root / rel
            if not dst.is_file():
                write_bytes_atomic(dst, src.read_bytes())
                restored.append(rel)

    # 2. DriveApiV3Backend restore when local evaluation_manifest.json is absent
    drive_backend = getattr(durable_sync_manager, "drive_backend", None)
    remote_base = str(getattr(durable_sync_manager, "remote_rel_dir", "")).strip("/")
    if drive_backend is not None and not (eval_root / "evaluation_manifest.json").is_file():
        if hasattr(drive_backend, "list_folder_inventory"):
            subdirs = ("", "calibration", "apt", "ltt", "ltt_heuristic", "comparison", "figures")
            for sub in subdirs:
                rem_folder = f"{remote_base}/{sub}".strip("/") if sub else remote_base
                inv = drive_backend.list_folder_inventory(rem_folder)
                for fname in sorted(inv.keys()):
                    rel = f"{sub}/{fname}".strip("/") if sub else fname
                    dst = eval_root / rel
                    if not dst.is_file():
                        rem_file_rel = f"{rem_folder}/{fname}".strip("/")
                        if hasattr(drive_backend, "download_and_verify_file"):
                            try:
                                drive_backend.download_and_verify_file(rem_file_rel, dst)
                                restored.append(rel)
                            except FileNotFoundError:
                                pass
                        elif hasattr(drive_backend, "download_file") and drive_backend.download_file(rem_file_rel, dst):
                            restored.append(rel)

    return {"restored_count": len(restored), "restored_files": sorted(set(restored))}


def sync_evaluation_tree_durable(
    eval_root: Path,
    durable_sync_manager: Any,
    *,
    files_inventory: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Two-phase verified durable upload of `evaluation/`: sub-artifacts & figures FIRST, `evaluation_manifest.json` LAST."""
    if durable_sync_manager is None:
        return {"enabled": False, "synced_files": [], "manifest_committed_last": False}

    inv = dict(files_inventory) if files_inventory is not None else collect_evaluation_files_inventory(eval_root)
    synced_receipts: list[dict[str, Any]] = []

    for rel in sorted(inv.keys()):
        if rel == "evaluation_manifest.json":
            continue
        local_p = eval_root / rel
        exp_sha = str(inv[rel]["sha256"])
        rec = durable_sync_manager.sync_file_verified(
            local_p,
            rel,
            expected_sha256=exp_sha,
        )
        synced_receipts.append(rec)

    manifest_path = eval_root / "evaluation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot commit missing evaluation_manifest.json: {manifest_path}")
    manifest_rec = durable_sync_manager.sync_file_verified(
        manifest_path,
        "evaluation_manifest.json",
        expected_sha256=sha256_file(manifest_path),
    )
    synced_receipts.append(manifest_rec)

    return {
        "enabled": True,
        "backend_mode": getattr(durable_sync_manager, "backend_mode", "unknown"),
        "n_files_synced": len(synced_receipts),
        "manifest_committed_last": synced_receipts[-1]["rel_path"] == "evaluation_manifest.json",
        "manifest_sha256": manifest_rec["sha256"],
        "synced_files": synced_receipts,
    }
