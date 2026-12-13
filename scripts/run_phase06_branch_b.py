#!/usr/bin/env python
"""Phase 06 Branch B Causal Real-Time Streaming Orchestrator (`P06-D, P06-E, P06-F, P06-G, P06-I, P06-J`).

Unified CLI supporting all 6 Phase 06 Branch B workflows:
  1. `--action build-cache`:
     Builds Branch B causal cache layers (`B_causal_sosfilt_256hz`, `B_causal_broadband_128hz`,
     `xds_128hz_causal_bands_channels_time`, `branch_b/window_features`) directly from shared
     Layer-1 raw EDF shards without touching Branch A caches, preserving causal filter state
     across `0.0 s` contiguous same-role EDFs and resetting cleanly at physical gaps / split
     role boundaries.
  2. `--action verify-perturbation`:
     Executes `P06-D` Real-EDF (or synthetic) future perturbation, chunk-boundary invariance,
     mid-stream checkpoint/resume (`max_abs_diff == 0.0`), and no-oracle contract verification,
     comparing Branch A zero-phase MNE filtering vs Branch B causal streaming.
  3. `--action zero-shot-a-to-b` (`P06-F.1`):
     Evaluates existing trained Branch A checkpoints (`M4_A1`, `SR1`, `ABL3`) zero-shot on
     Branch B causal caches without retraining to quantify filter distribution shift.
  4. `--action train-eval-b` (`P06-F.2` & `P06-G`):
     Orchestrates matched Branch B training, streaming inference, and 3-method clinical
     evaluation (`apt,ltt,ltt_heuristic`) across folds & seeds (`42, 123, 2026`), reporting
     both native coverage and common `A ∩ B` eligible coverage when Branch A summaries exist.
  5. `--action walk-forward-chrono` (`P06-J`):
     Constructs and executes the strictly chronological expanding walk-forward
     (pseudo-prospective) protocol separately from headline `A1` LOSO, with explicit warm-up
     disclosure (`3/7` future test seizures on `chb01`: `grp_03..grp_05` + trailing interictal).
  6. `--action benchmark-streaming` (`P06-I`):
     Runs `batch_size=1` end-to-end `CausalStreamingEngine` latency & deadline benchmark in
     both `accelerated` and `wall_clock_paced` modes (+ optional `< 250 KB` replay demo PNG).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import mne
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.channels import apply_channel_mapping
from src.data.manifest import read_channel_spec_json, read_records_json, read_seizure_events_csv
from src.data.schema import BranchMode, ChannelMappingSpec, LabelClass, RecordMetadata, SeizureEvent
from src.data.timeline import build_patient_timeline
from src.evaluation.alarm_policy import AlarmPolicyConfig, DecoupledAlarmPolicy
from src.evaluation.apt import APTConfig, AdaptivePercentileThresholdSelector
from src.evaluation.calibration import PARAMETRIC_CALIBRATION_METHODS, build_calibrator
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig, LearnThenTestThresholdSelector
from src.evaluation.metrics import (
    aggregate_fold_evaluations,
    compute_window_ranking_metrics,
    evaluate_clinical_predictions,
)
from src.evaluation.validator import (
    PredictionBundleValidator,
    PredictionRow,
    sanitize_json_value,
    write_verified_json_artifact,
)
from src.models import build_model_from_config
from src.preprocessing.storage import open_verified_shard_array
from src.streaming.demo_viz import render_streaming_replay_demo
from src.streaming.engine import (
    CausalStreamingEngine,
    CausalStreamingEngineConfig,
    NoOracleViolationError,
    RawEEGStreamPacket,
    run_streaming_benchmark,
)
from src.streaming.online_threshold import OnlineThresholdConfig
from src.training.checkpoints import (
    CheckpointMode,
    load_checkpoint_with_mode,
    verify_checkpoint_integrity,
)
from src.training.datasets import (
    RobustEntropyNormalizer,
    SharedRecordTensorCache,
    load_shard_metadata,
    per_window_zscore_2d,
    per_window_zscore_batch_3d,
    validate_branch_provenance,
)
from src.training.identity import ExperimentConfigResolver
from src.training.split_reader import CanonicalSplitReader

PHASE06_CLI_SCHEMA_VERSION: str = "6.1.0"

PHASE06_BASELINE_CONFIGS: dict[str, Path] = {
    "B1": REPO_ROOT / "configs" / "phase06_b1_eeg_vit_broadband_256hz_a1.yaml",
    "B2": REPO_ROOT / "configs" / "phase06_b2_eeg_vit_broadband_128hz_a1.yaml",
    "B2_S2": REPO_ROOT / "configs" / "phase06_b2_s2_eeg_vit_zero_entropy_ewma_128hz_a1.yaml",
    "B3": REPO_ROOT / "configs" / "phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml",
    "B3_S2": REPO_ROOT / "configs" / "phase06_b3_s2_cnn_tcn_causal_pad_ewma_128hz_a1.yaml",
}


def resolve_trained_fold_dir(
    root_dir: Path | str,
    fold_id: int,
    *,
    seed: int | None = None,
    protocol_id: str = "A1",
    require_checkpoint: bool = False,
    require_predictions: bool = False,
    require_sidecars: bool = False,
) -> Path | None:
    """Resolve trained fold directory across all canonical Phase 05/06/06.1 layouts.

    Checks in order:
      0. Direct fold directory (`root_dir` itself)
      1. `root_dir/<PROTOCOL>/seed_<S>/fold_<F>`
      2. `root_dir/<PROTOCOL>/seed_<S>/fold_<F>_seed_<S>`
      3. `root_dir/seed_<S>/fold_<F>`
      4. `root_dir/seed_<S>/fold_<F>_seed_<S>`
      5. `root_dir/fold_<F>_seed_<S>`
      6. `root_dir/fold_<F>` and `root_dir/fold_<F:02d>`
    """
    base = Path(root_dir)
    if not base.exists():
        return None
    proto = str(protocol_id).strip().upper()
    fid = int(fold_id)
    cands: list[Path] = [base]
    if seed is not None:
        s = int(seed)
        cands.extend(
            [
                base / proto / f"seed_{s}" / f"fold_{fid}",
                base / proto / f"seed_{s}" / f"fold_{fid}_seed_{s}",
                base / f"seed_{s}" / f"fold_{fid}",
                base / f"seed_{s}" / f"fold_{fid}_seed_{s}",
                base / f"fold_{fid}_seed_{s}",
            ]
        )
    else:
        for sub_seed in sorted(base.glob(f"{proto}/seed_*")):
            cands.append(sub_seed / f"fold_{fid}")
        for sub_seed in sorted(base.glob("seed_*")):
            cands.append(sub_seed / f"fold_{fid}")
    cands.extend([base / f"fold_{fid}", base / f"fold_{fid:02d}"])

    seen: set[Path] = set()
    for cand in cands:
        resolved = cand.resolve()
        if resolved in seen or not cand.is_dir():
            continue
        seen.add(resolved)
        ckpt_ok = (cand / "checkpoints" / "best_inner_val.pt").is_file()
        ckpt_sc_ok = (cand / "checkpoints" / "best_inner_val.pt.sha256.json").is_file()
        pred_ok = (cand / "predictions" / "predictions.npz").is_file()
        pred_sc_ok = (cand / "predictions" / "predictions_manifest.sha256.json").is_file()
        if require_checkpoint and not ckpt_ok:
            continue
        if require_checkpoint and require_sidecars and not ckpt_sc_ok:
            continue
        if require_predictions and not pred_ok:
            continue
        if require_predictions and require_sidecars and not pred_sc_ok:
            continue
        if not require_checkpoint and not require_predictions:
            if not (ckpt_ok or pred_ok or (cand / "evaluation").is_dir()):
                continue
        return cand
    return None


def _extract_suite_metrics_and_meta(
    payload: Mapping[str, Any],
    *,
    source_path: Path,
    baseline_id: str | None = None,
    branch_hint: str | None = None,
) -> dict[str, Any]:
    """Parse normalized metrics & compatibility metadata from suite_summary or Phase 06 aggregate JSON."""
    # Case 1: Individual Phase 05/06 suite_summary.json
    if "pooled_evaluation_summary" in payload or "apt_pooled" in payload:
        pooled_wrap = payload.get("pooled_evaluation_summary") or payload
        apt_blk = pooled_wrap.get("apt_pooled") or {}
        pooled = apt_blk.get("pooled") if isinstance(apt_blk.get("pooled"), Mapping) else apt_blk
        per_fold_dist = apt_blk.get("per_fold_distributions") or {}
        if not isinstance(pooled, Mapping) or "sensitivity" not in pooled or "far_per_h" not in pooled:
            raise ValueError(
                f"Summary '{source_path}' lacks required APT pooled clinical metrics ('sensitivity', 'far_per_h')."
            )
        completed_folds = payload.get("completed_folds") or pooled_wrap.get("completed_folds") or []
        total_folds = int(payload.get("total_protocol_folds") or pooled_wrap.get("total_protocol_folds") or len(completed_folds))
        model_id = str(payload.get("model_id") or pooled_wrap.get("model_id") or "").strip().lower()
        branch = str(payload.get("branch") or pooled_wrap.get("branch") or branch_hint or "").strip().lower()
        patient_id = str(payload.get("patient_id") or pooled_wrap.get("patient_id") or "").strip().lower()
        protocol_id = str(payload.get("protocol_id") or pooled_wrap.get("protocol_id") or "").strip().upper()
        seed_val = payload.get("seed", pooled_wrap.get("seed"))
        seeds = [int(seed_val)] if seed_val is not None else []
        sfreq = payload.get("temporal_sfreq_hz") or pooled_wrap.get("temporal_sfreq_hz")
        if sfreq is None:
            sem = apt_blk.get("semantic_guard") or {}
            sfreq = sem.get("temporal_sfreq_hz")
        roc_m = (per_fold_dist.get("roc_auc") or {}).get("mean")
        ap_m = (per_fold_dist.get("average_precision") or {}).get("mean")
        trap_m = (per_fold_dist.get("pr_auc_trapezoidal") or {}).get("mean")
        return {
            "source_kind": "suite_summary",
            "source_path": str(source_path),
            "patient_id": patient_id,
            "protocol_id": protocol_id,
            "branch": branch,
            "model_id": model_id,
            "temporal_sfreq_hz": None if sfreq is None else float(sfreq),
            "n_folds": len(completed_folds) if completed_folds else total_folds,
            "total_protocol_folds": total_folds,
            "n_events": int(pooled.get("n_events", 0)),
            "seeds": seeds,
            "metrics": {
                "tp": float(pooled["tp"]) if "tp" in pooled else None,
                "sensitivity": float(pooled["sensitivity"]),
                "far_per_h": float(pooled["far_per_h"]),
                "tiw_interictal": float(pooled["tiw_interictal"]) if pooled.get("tiw_interictal") is not None else None,
                "mean_fold_roc_auc": None if roc_m is None else float(roc_m),
                "mean_fold_ap": None if ap_m is None else float(ap_m),
                "mean_fold_pr_auc_trapezoidal": None if trap_m is None else float(trap_m),
                "median_warning_time_s": (
                    float(pooled["median_warning_time_s"])
                    if pooled.get("median_warning_time_s") is not None
                    and math.isfinite(float(pooled["median_warning_time_s"]))
                    else None
                ),
            },
        }

    # Case 2: Phase 06 Stage-1 matched aggregate summary (`p06_f_stage1_matched_ab_45folds_summary.json`)
    if "three_seed_matched_pairs" in payload:
        pair_map = {
            "B1": ("pair_1_M4_A1_vs_B1_256hz", "eeg_vit", 256.0),
            "B2": ("pair_2_SR1_A_vs_B2_128hz", "eeg_vit", 128.0),
            "B2_S2": ("pair_2_SR1_A_vs_B2_128hz", "eeg_vit", 128.0),
            "B3": ("pair_3_ABL3_A_vs_B3_128hz", "cnn_tcn", 128.0),
            "B3_S2": ("pair_3_ABL3_A_vs_B3_128hz", "cnn_tcn", 128.0),
        }
        bid = str(baseline_id or "B3").upper()
        if bid not in pair_map:
            raise ValueError(f"Unsupported baseline_id={bid!r} for p06_f aggregate summary.")
        pair_key, model_id, sfreq_hz = pair_map[bid]
        pair_blk = payload["three_seed_matched_pairs"].get(pair_key)
        if not isinstance(pair_blk, Mapping):
            raise ValueError(f"Aggregate summary '{source_path}' missing '{pair_key}'.")
        side_key = "branch_a_3seed_apt" if str(branch_hint).lower() == "branch_a" else "branch_b_3seed_apt"
        side = pair_blk.get(side_key) or {}
        if "sensitivity" not in side or "far_per_h" not in side:
            raise ValueError(f"Aggregate summary '{source_path}' missing metrics in '{pair_key}.{side_key}'.")

        def _m(key: str) -> float | None:
            v = side.get(key)
            if isinstance(v, Mapping) and v.get("mean") is not None:
                return float(v["mean"])
            return None if v is None else float(v)

        return {
            "source_kind": "p06_f_aggregate",
            "source_path": str(source_path),
            "pair_key": pair_key,
            "patient_id": "chb01",
            "protocol_id": "A1",
            "branch": str(branch_hint or "branch_b").lower(),
            "model_id": model_id,
            "temporal_sfreq_hz": sfreq_hz,
            "n_folds": 5,
            "total_protocol_folds": 5,
            "n_events": 7,
            "seeds": [int(s) for s in payload.get("seeds", [42, 123, 2026])],
            "metrics": {
                "tp": _m("tp"),
                "sensitivity": _m("sensitivity"),
                "far_per_h": _m("far_per_h"),
                "tiw_interictal": _m("tiw_interictal"),
                "mean_fold_roc_auc": _m("mean_fold_roc_auc"),
                "mean_fold_ap": _m("mean_fold_ap"),
                "mean_fold_pr_auc_trapezoidal": _m("mean_fold_pr_auc_trapezoidal"),
                "median_warning_time_s": _m("median_warning_time_s"),
            },
        }

    # Case 3: Phase 06 Stage-2 summary (`p06_g_h_stage2_streaming_and_online_threshold_summary.json`)
    if "p06_g_stage1_vs_stage2_disentanglement" in payload:
        s2_map = {
            "B2_S2": ("B2_S2_stage2_zero_entropy_constant_stft_causal_ewma_128hz", "eeg_vit", 128.0),
            "B2": ("B2_stage1_window_end_causal_128hz_with_entropy", "eeg_vit", 128.0),
            "B3_S2": ("B3_S2_stage2_causal_padding_true_causal_ewma_5band_128hz", "cnn_tcn", 128.0),
            "B3": ("B3_stage1_window_end_causal_5band_128hz", "cnn_tcn", 128.0),
        }
        bid = str(baseline_id or "B2_S2").upper()
        if bid not in s2_map:
            raise ValueError(f"Stage-2 summary '{source_path}' has no entry for baseline_id={bid!r}.")
        s2_key, model_id, sfreq_hz = s2_map[bid]
        entry = payload["p06_g_stage1_vs_stage2_disentanglement"].get(s2_key)
        if not isinstance(entry, Mapping) or "apt_pooled" not in entry:
            raise ValueError(f"Stage-2 summary '{source_path}' missing '{s2_key}.apt_pooled'.")
        pooled = entry["apt_pooled"]
        pfd = entry.get("per_fold_distributions_apt") or {}
        return {
            "source_kind": "p06_g_stage2_summary",
            "source_path": str(source_path),
            "stage2_key": s2_key,
            "patient_id": "chb01",
            "protocol_id": "A1",
            "branch": "branch_b",
            "model_id": model_id,
            "temporal_sfreq_hz": sfreq_hz,
            "n_folds": 5,
            "total_protocol_folds": 5,
            "n_events": int(pooled.get("n_events", 7)),
            "seeds": [42],
            "metrics": {
                "tp": float(pooled["tp"]),
                "sensitivity": float(pooled["sensitivity"]),
                "far_per_h": float(pooled["far_per_h"]),
                "tiw_interictal": float(pooled["tiw_interictal"]),
                "mean_fold_roc_auc": float((pfd.get("roc_auc") or {}).get("mean", math.nan)),
                "mean_fold_ap": float((pfd.get("average_precision") or {}).get("mean", math.nan)),
                "mean_fold_pr_auc_trapezoidal": float((pfd.get("pr_auc_trapezoidal") or {}).get("mean", math.nan)),
                "median_warning_time_s": float(pooled["median_warning_time_s"]),
            },
        }

    raise ValueError(
        f"Unrecognized summary JSON format at '{source_path}': keys={sorted(payload.keys())[:10]}. "
        "Expected suite_summary.json, p06_f_stage1_matched_ab_45folds_summary.json, or "
        "p06_g_h_stage2_streaming_and_online_threshold_summary.json."
    )


def compare_matched_a_vs_b_summaries(
    *,
    branch_a_path: Path | str,
    branch_b_path: Path | str,
    baseline_id: str = "B3",
) -> dict[str, Any]:
    """Genuinely parse, validate compatibility, and compute paired `Δ (B - A)` metrics.

    Refuses `verdict == 'PASS'` on missing files, malformed schemas, same-branch comparisons,
    or incompatible patient/protocol/folds/events/architecture/sampling-rate contracts.
    """
    pa = Path(branch_a_path)
    pb = Path(branch_b_path)
    incompatibilities: list[str] = []
    caveats: list[str] = []

    if not pa.is_file():
        return {
            "verdict": "FAILED",
            "compatible": False,
            "incompatibilities": [f"Branch A summary file not found: {pa}"],
            "caveats": [],
        }
    if not pb.is_file():
        return {
            "verdict": "FAILED",
            "compatible": False,
            "incompatibilities": [f"Branch B summary file not found: {pb}"],
            "caveats": [],
        }

    try:
        raw_a = json.loads(pa.read_text(encoding="utf-8"))
        raw_b = json.loads(pb.read_text(encoding="utf-8"))
        a_info = _extract_suite_metrics_and_meta(raw_a, source_path=pa, baseline_id=baseline_id, branch_hint="branch_a")
        b_info = _extract_suite_metrics_and_meta(raw_b, source_path=pb, baseline_id=baseline_id, branch_hint="branch_b")
    except Exception as exc:
        return {
            "verdict": "FAILED",
            "compatible": False,
            "incompatibilities": [f"Failed parsing matched A/B summaries: {exc}"],
            "caveats": [],
        }

    if a_info["branch"] == b_info["branch"]:
        incompatibilities.append(
            f"Branch contrast invalid: both summaries declare branch='{a_info['branch']}' (must compare branch_a vs branch_b)."
        )
    if a_info["branch"] != "branch_a":
        incompatibilities.append(f"Expected Branch A summary to have branch='branch_a', got '{a_info['branch']}'.")
    if b_info["branch"] != "branch_b":
        incompatibilities.append(f"Expected Branch B summary to have branch='branch_b', got '{b_info['branch']}'.")
    if a_info["patient_id"] != b_info["patient_id"]:
        incompatibilities.append(
            f"Patient mismatch: Branch A '{a_info['patient_id']}' vs Branch B '{b_info['patient_id']}'."
        )
    if a_info["protocol_id"] != b_info["protocol_id"]:
        incompatibilities.append(
            f"Protocol mismatch: Branch A '{a_info['protocol_id']}' vs Branch B '{b_info['protocol_id']}'."
        )
    if a_info["n_folds"] != b_info["n_folds"]:
        incompatibilities.append(
            f"Fold count mismatch: Branch A {a_info['n_folds']} vs Branch B {b_info['n_folds']}."
        )
    if a_info["n_events"] != b_info["n_events"] or a_info["n_events"] <= 0:
        incompatibilities.append(
            f"Seizure event count mismatch: Branch A {a_info['n_events']} vs Branch B {b_info['n_events']}."
        )
    if a_info["model_id"] and b_info["model_id"] and a_info["model_id"] != b_info["model_id"]:
        incompatibilities.append(
            f"Architecture mismatch: Branch A '{a_info['model_id']}' vs Branch B '{b_info['model_id']}'."
        )
    if (
        a_info["temporal_sfreq_hz"] is not None
        and b_info["temporal_sfreq_hz"] is not None
        and not math.isclose(a_info["temporal_sfreq_hz"], b_info["temporal_sfreq_hz"], abs_tol=1e-3)
    ):
        incompatibilities.append(
            f"Temporal sampling-rate mismatch: Branch A {a_info['temporal_sfreq_hz']} Hz vs Branch B {b_info['temporal_sfreq_hz']} Hz."
        )

    # Seed coverage disclosure (warn / caveat if 3-seed vs 1-seed, fail if disjoint non-empty seeds!)
    seeds_a = set(a_info["seeds"])
    seeds_b = set(b_info["seeds"])
    common_seeds = sorted(seeds_a & seeds_b)
    if seeds_a and seeds_b and not common_seeds:
        incompatibilities.append(
            f"Zero overlapping seeds between Branch A ({sorted(seeds_a)}) and Branch B ({sorted(seeds_b)})."
        )
    elif seeds_a != seeds_b:
        caveats.append(
            f"Seed coverage differs (Branch A seeds={sorted(seeds_a)} vs Branch B seeds={sorted(seeds_b)}; "
            f"overlapping seeds={common_seeds}). Interpret deltas strictly on overlapping coverage."
        )

    bid_up = str(baseline_id).upper()
    if bid_up in ("B3", "B3_S2"):
        caveats.append(
            "3-factor DSP caveat (B3 vs ABL3): switches Layer-2 filter (MNE zero-phase -> causal SOS IIR), "
            "5-band filterbank (sosfiltfilt -> causal SOS), AND 2x decimator (zero-phase -> causal Hamming-41 polyphase)."
        )
    if bid_up == "B2_S2":
        caveats.append(
            "Stage-2 multi-factor caveat (B2_S2 vs SR1): removes 66-D entropy, adds causal online EWMA (tau=30s), "
            "and switches STFT padding to constant alongside causal SOS filtering."
        )

    metric_keys = (
        "tp",
        "sensitivity",
        "far_per_h",
        "tiw_interictal",
        "mean_fold_roc_auc",
        "mean_fold_ap",
        "mean_fold_pr_auc_trapezoidal",
        "median_warning_time_s",
    )
    deltas: dict[str, float | None] = {}
    table_lines = [
        f"| Metric | Branch A ({a_info['model_id']}, seeds={a_info['seeds']}) | Branch B ({bid_up}, seeds={b_info['seeds']}) | Delta (B - A) |",
        "|---|---:|---:|---:|",
    ]
    for mk in metric_keys:
        va = a_info["metrics"].get(mk)
        vb = b_info["metrics"].get(mk)
        if va is not None and vb is not None and math.isfinite(va) and math.isfinite(vb):
            dv = float(vb - va)
            deltas[mk] = dv
            table_lines.append(f"| {mk} | {va:.4f} | {vb:.4f} | {dv:+.4f} |")
        else:
            deltas[mk] = None
            sa = "N/A" if va is None else f"{va:.4f}"
            sb = "N/A" if vb is None else f"{vb:.4f}"
            table_lines.append(f"| {mk} | {sa} | {sb} | N/A |")

    compatible = len(incompatibilities) == 0
    return {
        "verdict": "PASS" if compatible else "FAILED",
        "compatible": compatible,
        "baseline_id": bid_up,
        "branch_a": a_info,
        "branch_b": b_info,
        "common_seeds": common_seeds,
        "deltas_b_minus_a": deltas,
        "incompatibilities": incompatibilities,
        "caveats": caveats,
        "formatted_markdown_table": "\n".join(table_lines),
    }


def _resolve_path(raw: str | Path, *, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _load_eval_cfg(
    eval_yaml: Path,
    *,
    protocol_id: str,
    window_s: float = 10.0,
    step_s: float = 5.0,
    preictal_horizon_s: float = 1800.0,
    sph_s: float = 60.0,
) -> Phase04EvaluationConfig:
    raw = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))
    cal = dict(raw.get("calibration", {}))
    apt_y = dict(raw.get("apt", {}))
    ltt_y = dict(raw.get("ltt", {}))
    pol = dict(raw.get("alarm_policy", {}))
    proto_y = dict(raw.get("protocol", {}))
    return Phase04EvaluationConfig(
        protocol_id=str(protocol_id).upper(),
        preictal_horizon_s=float(preictal_horizon_s),
        sph_s=float(sph_s),
        window_s=float(window_s),
        step_s=float(step_s),
        window_ranking_sph_mode=str(proto_y.get("window_ranking_sph_mode", "exclude")),
        multi_seizure_horizon_policy=str(
            proto_y.get("multi_seizure_horizon_policy", "consume_earliest_unpredicted")
        ),
        calibration_method=str(cal.get("method", "temperature_scaling")),
        calibration_fit_role=str(cal.get("fit_role", "inner_validation")),
        threshold_selection_role=str(cal.get("threshold_selection_role", "calibration")),
        calibration_sph_mode=str(cal.get("sph_mode", "exclude")),
        calibration_min_class_n=int(cal.get("min_class_n", 30)),
        calibration_min_range=float(cal.get("min_calibrated_range", 0.05)),
        calibration_t_min=float(cal.get("t_min", 0.05)),
        calibration_t_max=float(cal.get("t_max", 20.0)),
        apt=APTConfig(
            interictal_fa_pct=float(apt_y.get("interictal_fa_pct", 3.0)),
            min_interictal_samples=int(apt_y.get("min_interictal_samples", 30)),
            tie_policy=str(apt_y.get("tie_policy", "abstain_on_upper_ceiling_collapse")),
            fp_thr_on=float(pol.get("fp_thr_on", 0.50)),
            fp_thr_off=float(pol.get("fp_thr_off", 0.25)),
            fp_window_s=float(pol.get("fp_window_s", 60.0)),
            step_s=float(step_s),
            suppression_s=float(pol.get("suppression_s", 900.0)),
            suppression_anchor=str(pol.get("suppression_anchor", "post_deactivation")),
            gap_factor=float(pol.get("gap_factor", 1.5)),
            fp_warmup_policy=str(pol.get("fp_warmup_policy", "fixed_denominator")),
            reset_on_record_boundary=bool(pol.get("reset_on_record_boundary", False)),
        ),
        ltt=LTTConfig(
            alpha=float(ltt_y.get("alpha", 0.03)),
            delta=float(ltt_y.get("delta", 0.10)),
            pvalue_mode=str(ltt_y.get("pvalue_mode", "exact_binomial_tail")),
            observation_unit=str(ltt_y.get("observation_unit", "contiguous_block")),
            block_duration_s=float(ltt_y.get("block_duration_s", 900.0)),
            block_loss_aggregation=str(
                ltt_y.get("block_loss_aggregation", ltt_y.get("block_aggregation", "auto"))
            ),
            partial_block_policy=str(ltt_y.get("partial_block_policy", "drop_under_min_fraction")),
            min_block_duration_fraction=float(
                ltt_y.get("min_block_duration_fraction", ltt_y.get("min_block_fraction", 0.5))
            ),
            grid_mode=str(ltt_y.get("grid_mode", "fixed_uniform")),
            grid_size=int(ltt_y.get("grid_size", 201)),
            window_s=float(window_s),
            step_s=float(step_s),
            allow_heuristic_fallback=bool(ltt_y.get("allow_heuristic_fallback", False)),
            assume_verified_exchangeable_sampling=bool(
                ltt_y.get("assume_verified_exchangeable_sampling", False)
            ),
            ljung_box_alpha=float(ltt_y.get("ljung_box_alpha", 0.05)),
            fp_thr_on=float(pol.get("fp_thr_on", 0.50)),
            fp_thr_off=float(pol.get("fp_thr_off", 0.25)),
            fp_window_s=float(pol.get("fp_window_s", 60.0)),
            suppression_s=float(pol.get("suppression_s", 900.0)),
            suppression_anchor=str(pol.get("suppression_anchor", "post_deactivation")),
            gap_factor=float(pol.get("gap_factor", 1.5)),
            fp_warmup_policy=str(pol.get("fp_warmup_policy", "fixed_denominator")),
            reset_on_record_boundary=bool(pol.get("reset_on_record_boundary", False)),
        ),
    )


# ==============================================================================
# ACTION 1: BUILD-CACHE (DELEGATES TO branch_b_pipeline.py WHEN PRESENT)
# ==============================================================================
def action_build_cache(args: argparse.Namespace) -> dict[str, Any]:
    """Build Branch B causal caches from Layer-1 shared raw shards without touching Branch A."""
    from src.preprocessing.branch_b_pipeline import (
        BranchBPipelineConfig,
        build_branch_b_causal_caches,
    )
    from src.preprocessing.causal_dsp import CausalFilterConfig

    cache_root = _resolve_path(args.cache_root, base=REPO_ROOT)
    records_json = _resolve_path(args.records_json, base=REPO_ROOT)
    out_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = read_records_json(records_json)
    b_cfg = BranchBPipelineConfig(
        patient_id=str(args.patient_id),
        cache_root=cache_root,
        filter_cfg=CausalFilterConfig(filter_family=str(args.filter_family)),
        continuity_policy=str(args.continuity_mode),
        n_workers=int(args.max_workers),
        resume=bool(args.resume),
        build_broadband_256hz=True,
        build_broadband_128hz=bool(args.build_broadband_128hz),
        build_multiband_128hz=bool(args.build_multiband),
        build_entropy=bool(args.build_entropy),
    )
    out_path = out_dir / f"p06_e_build_cache_{args.patient_id}_{args.filter_family}.json"
    result = build_branch_b_causal_caches(
        records,
        b_cfg,
        summary_output_path=None,
    )
    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "build-cache",
        "patient_id": str(args.patient_id),
        "filter_family": str(args.filter_family),
        "continuity_mode": str(args.continuity_mode),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "result": result,
    }
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


# ==============================================================================
# ACTION 2: VERIFY-PERTURBATION (P06-D TESTS 2, 3, 4, 5, 6 ON REAL EDF OR SYNTH)
# ==============================================================================
def _load_real_or_synthetic_segment(
    *,
    edf_path: Path | None,
    n_channels: int,
    sfreq_hz: float,
    duration_s: float,
    seed: int = 42,
) -> tuple[np.ndarray, tuple[str, ...], str]:
    """Load real EDF prefix (in uV) when available, else deterministic multi-frequency synthetic EEG."""
    n_samp = int(round(float(duration_s) * float(sfreq_hz)))
    if edf_path is not None and edf_path.is_file():
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
        data_uv = raw.get_data()[:n_channels, :n_samp].astype(np.float64) * 1e6
        ch_names = tuple(str(c) for c in raw.ch_names[: data_uv.shape[0]])
        return data_uv, ch_names, str(edf_path.name)

    rng = np.random.default_rng(seed)
    t = np.arange(n_samp, dtype=np.float64) / float(sfreq_hz)
    data_uv = np.zeros((n_channels, n_samp), dtype=np.float64)
    for c in range(n_channels):
        data_uv[c] = (
            18.0 * np.sin(2.0 * math.pi * (8.0 + 0.3 * c) * t)
            + 9.0 * np.sin(2.0 * math.pi * 22.0 * t + 0.2 * c)
            + 5.0 * np.sin(2.0 * math.pi * 60.0 * t)
            + rng.normal(0.0, 4.0, size=n_samp)
        )
    ch_names = tuple(f"CH{c:02d}" for c in range(n_channels))
    return data_uv, ch_names, "synthetic_256hz_eeg"


def action_verify_perturbation(args: argparse.Namespace) -> dict[str, Any]:
    """Execute P06-D Tests 2, 4, 5 & 6 comparing Branch A offline MNE vs Branch B CausalStreamingEngine."""
    sfreq = 256.0
    duration_s = float(args.duration_s)
    cutoff_s = float(args.cutoff_s)
    edf_path = _resolve_path(args.edf_path, base=REPO_ROOT) if args.edf_path else None
    n_ch = int(args.n_channels)

    sig_clean, ch_names, source_name = _load_real_or_synthetic_segment(
        edf_path=edf_path,
        n_channels=n_ch,
        sfreq_hz=sfreq,
        duration_s=duration_s,
        seed=int(args.seed),
    )
    n_ch = int(sig_clean.shape[0])
    cutoff_idx = int(round(cutoff_s * sfreq))
    if cutoff_idx <= int(10.0 * sfreq) or cutoff_idx >= sig_clean.shape[1] - 32:
        cutoff_idx = sig_clean.shape[1] // 2
        cutoff_s = float(cutoff_idx) / sfreq

    # Future perturbation strictly at t' > cutoff_s (spike + chirp + broadband surge)
    sig_pert = sig_clean.copy()
    n_after = sig_pert.shape[1] - cutoff_idx
    t_after = np.arange(n_after, dtype=np.float64) / sfreq
    sig_pert[:, cutoff_idx:] += 2500.0 * np.sin(2.0 * math.pi * (12.0 + 18.0 * t_after) * t_after)
    sig_pert[:, cutoff_idx : min(sig_pert.shape[1], cutoff_idx + 16)] += 5000.0

    # 1. Branch A offline MNE reference (0.5-70 Hz zero-phase FIR + 50/60 Hz notch)
    bp_a_clean = mne.filter.filter_data(
        sig_clean.copy(), sfreq=sfreq, l_freq=0.5, h_freq=70.0, verbose="ERROR"
    )
    bp_a_clean = mne.filter.notch_filter(
        bp_a_clean, Fs=sfreq, freqs=[50.0, 60.0], verbose="ERROR"
    )
    bp_a_pert = mne.filter.filter_data(
        sig_pert.copy(), sfreq=sfreq, l_freq=0.5, h_freq=70.0, verbose="ERROR"
    )
    bp_a_pert = mne.filter.notch_filter(
        bp_a_pert, Fs=sfreq, freqs=[50.0, 60.0], verbose="ERROR"
    )
    diff_a_prefix = np.abs(bp_a_clean[:, :cutoff_idx] - bp_a_pert[:, :cutoff_idx])
    max_diff_a = float(np.max(diff_a_prefix))
    leaked_a_cols = np.where(np.max(diff_a_prefix, axis=0) > 1e-9)[0]
    leak_radius_a_samples = int(cutoff_idx - int(leaked_a_cols[0])) if len(leaked_a_cols) > 0 else 0
    leak_radius_a_s = float(leak_radius_a_samples) / sfreq

    # 2. Branch B CausalStreamingEngine end-to-end (CNN-TCN 5-band 128Hz & EEG-ViT 256Hz)
    torch.manual_seed(int(args.seed))
    model_tcn = build_model_from_config(
        {
            "model_id": "cnn_tcn",
            "n_bands": 5,
            "n_channels": n_ch,
            "use_entropy": False,
            "causal_padding": False,
        }
    )
    model_tcn.eval()
    eng_cfg = CausalStreamingEngineConfig(
        n_channels=n_ch,
        sfreq_hz=sfreq,
        window_s=10.0,
        step_s=5.0,
        representation_mode="multiband_128hz",
        use_entropy=False,
        device="cpu",
        record_window_checksums=True,
    )

    def _run_chunks(arr: np.ndarray, chunk_size: int) -> list[Any]:
        eng = CausalStreamingEngine(config=eng_cfg, model=model_tcn)
        out: list[Any] = []
        for s_i in range(0, arr.shape[1], chunk_size):
            sub = arr[:, s_i : s_i + chunk_size]
            pkt = RawEEGStreamPacket(
                record_id="verify_rec",
                ch_names=ch_names,
                sfreq_hz=sfreq,
                start_sample=s_i,
                samples_uv_or_volts=sub,
                physical_start_time_s=float(s_i) / sfreq,
            )
            out.extend(eng.process_packet(pkt))
        eng.finalize_stream()
        return out

    dec_clean = _run_chunks(sig_clean, chunk_size=256)
    dec_pert = _run_chunks(sig_pert, chunk_size=256)
    pre_cut_clean = [d for d in dec_clean if d.decision_time_s <= cutoff_s + 1e-9]
    pre_cut_pert = [d for d in dec_pert if d.decision_time_s <= cutoff_s + 1e-9]
    max_logit_diff_b = max(
        (abs(a.raw_logit - b.raw_logit) for a, b in zip(pre_cut_clean, pre_cut_pert)),
        default=0.0,
    )
    max_fp_diff_b = max(
        (abs(a.firing_power - b.firing_power) for a, b in zip(pre_cut_clean, pre_cut_pert)),
        default=0.0,
    )
    checksum_exact_b = all(
        a.window_feature_checksum_sha256 == b.window_feature_checksum_sha256
        for a, b in zip(pre_cut_clean, pre_cut_pert)
    )

    # 3. Chunk-boundary invariance across [32, 256, 333]
    chunk_diffs: dict[str, float] = {}
    for csz in (32, 333):
        dec_c = _run_chunks(sig_clean, chunk_size=csz)
        chunk_diffs[f"chunk_{csz}_vs_256_max_logit_diff"] = max(
            (abs(a.raw_logit - b.raw_logit) for a, b in zip(dec_clean, dec_c)),
            default=0.0,
        )

    # 4. Mid-stream checkpoint/resume exactness (P06-D Test 5)
    out_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = out_dir / "_verify_midstream_ckpt.json"
    split_idx = (sig_clean.shape[1] // 2) + 73  # Deliberately unaligned mid-chunk split
    eng_part1 = CausalStreamingEngine(config=eng_cfg, model=model_tcn)
    dec_p1 = eng_part1.process_packet(
        RawEEGStreamPacket(
            record_id="verify_rec",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=0,
            samples_uv_or_volts=sig_clean[:, :split_idx],
            physical_start_time_s=0.0,
        )
    )
    eng_part1.save_stream_checkpoint(tmp_ckpt)
    del eng_part1

    eng_part2 = CausalStreamingEngine(config=eng_cfg, model=model_tcn)
    eng_part2.load_stream_checkpoint(tmp_ckpt)
    dec_p2 = eng_part2.process_packet(
        RawEEGStreamPacket(
            record_id="verify_rec",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=split_idx,
            samples_uv_or_volts=sig_clean[:, split_idx:],
            physical_start_time_s=float(split_idx) / sfreq,
        )
    )
    eng_part2.finalize_stream()
    dec_resumed = dec_p1 + dec_p2
    resume_max_logit_diff = max(
        (abs(a.raw_logit - b.raw_logit) for a, b in zip(dec_clean, dec_resumed)),
        default=0.0,
    )
    resume_checksum_exact = all(
        a.window_feature_checksum_sha256 == b.window_feature_checksum_sha256
        for a, b in zip(dec_clean, dec_resumed)
    )
    # Cleanup temporary verification checkpoint files
    for p_rm in (
        tmp_ckpt,
        tmp_ckpt.with_suffix(".state.npz"),
        tmp_ckpt.with_name(f"{tmp_ckpt.name}.sha256.json"),
    ):
        p_rm.unlink(missing_ok=True)

    # 5. No-oracle rejection test (P06-D Test 6)
    no_oracle_rejected = False
    try:
        RawEEGStreamPacket.from_mapping(
            {
                "record_id": "verify_rec",
                "ch_names": ch_names,
                "sfreq_hz": sfreq,
                "start_sample": 0,
                "samples_uv_or_volts": sig_clean[:, :16],
                "physical_start_time_s": 0.0,
                "tts": 120.0,
            }
        )
    except NoOracleViolationError:
        no_oracle_rejected = True

    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "verify-perturbation",
        "source_signal": source_name,
        "n_channels": n_ch,
        "sfreq_hz": sfreq,
        "duration_s": float(sig_clean.shape[1]) / sfreq,
        "cutoff_s": cutoff_s,
        "n_decisions_pre_cutoff": len(pre_cut_clean),
        "branch_a_offline_mne_perturbation": {
            "max_abs_diff_uv_before_cutoff": max_diff_a,
            "lookahead_leakage_radius_samples": leak_radius_a_samples,
            "lookahead_leakage_radius_s": leak_radius_a_s,
            "future_leakage_detected": bool(max_diff_a > 1e-6),
        },
        "branch_b_causal_streaming_perturbation": {
            "max_abs_logit_diff_before_cutoff": float(max_logit_diff_b),
            "max_abs_fp_diff_before_cutoff": float(max_fp_diff_b),
            "window_feature_checksum_exact": bool(checksum_exact_b),
            "zero_future_leakage_verified": bool(max_logit_diff_b == 0.0 and checksum_exact_b),
        },
        "chunk_boundary_invariance": chunk_diffs,
        "mid_stream_checkpoint_resume": {
            "split_sample_idx": int(split_idx),
            "max_abs_logit_diff": float(resume_max_logit_diff),
            "window_feature_checksum_exact": bool(resume_checksum_exact),
            "bit_exact_resume_verified": bool(resume_max_logit_diff == 0.0 and resume_checksum_exact),
        },
        "no_oracle_rejection_verified": bool(no_oracle_rejected),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = out_dir / "p06_d_real_edf_perturbation_and_streaming_audit.json"
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


# ==============================================================================
# ACTION 3: ZERO-SHOT A->B EVALUATION (P06-F.1)
# ==============================================================================
def _locate_fold_dir(exp_root: Path, fold_id: int) -> Path | None:
    cands = [
        exp_root / f"fold_{fold_id}",
        exp_root / f"fold_{fold_id:02d}",
        *sorted(exp_root.glob(f"fold_{fold_id}_seed_*")),
        *sorted(exp_root.glob(f"fold_{fold_id:02d}_seed_*")),
    ]
    for c in cands:
        if (c / "checkpoints" / "best_inner_val.pt").is_file():
            return c
    return None


def action_zero_shot_a_to_b(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate trained Branch A checkpoints zero-shot on Branch B causal shards (zero retraining)."""
    split_path = _resolve_path(args.split_manifest, base=REPO_ROOT)
    records_json = _resolve_path(args.records_json, base=REPO_ROOT)
    events_csv = _resolve_path(args.events_csv, base=REPO_ROOT)
    eval_yaml = _resolve_path(args.eval_config, base=REPO_ROOT)
    exp_dir = _resolve_path(args.branch_a_exp_dir, base=REPO_ROOT)
    temporal_dir = _resolve_path(args.branch_b_temporal_dir, base=REPO_ROOT)
    entropy_dir = (
        _resolve_path(args.branch_b_entropy_dir, base=REPO_ROOT)
        if args.branch_b_entropy_dir
        else None
    )

    reader = CanonicalSplitReader(
        split_manifest_path=split_path,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
    )
    events = read_seizure_events_csv(events_csv)
    ev_by_id = {str(e.event_id): e for e in events}
    f0 = reader.load_fold(0)
    eval_cfg = _load_eval_cfg(
        eval_yaml,
        protocol_id=f0.protocol_id,
        window_s=reader.window_s,
        step_s=reader.step_s,
        preictal_horizon_s=f0.preictal_horizon_s,
        sph_s=f0.sph_s,
    )

    eval_methods = Phase04Evaluator._normalize_methods(str(getattr(args, "methods", "apt,ltt,ltt_heuristic")))
    raw_folds = str(getattr(args, "folds", "all")).strip()
    if not raw_folds or raw_folds.lower() == "all":
        target_folds = list(range(reader.n_folds))
    else:
        target_folds = [int(tok.strip()) for tok in raw_folds.split(",") if tok.strip()]

    dev = torch.device(str(args.device))
    array_name = str(args.temporal_array_name)
    apply_zscore = bool(getattr(args, "per_window_zscore", True))

    fold_clins_by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in eval_methods}
    per_fold_by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in eval_methods}

    # Share RAM-cached read-only record tensors & validated shard metadata across all folds.
    shared_cache = (
        SharedRecordTensorCache()
        if bool(getattr(args, "preload_records_to_ram", True))
        else None
    )
    temp_sfreq_by_rec: dict[str, float | None] = {}
    temp_path_by_rec: dict[str, Path] = {}
    ent_paths_by_rec: dict[str, tuple[Path, Path, Path]] = {}

    def _get_temporal_record(rid: str) -> tuple[np.ndarray, float | None]:
        if rid not in temp_path_by_rec:
            t_meta = load_shard_metadata(temporal_dir, rid)
            validate_branch_provenance(
                BranchMode.BRANCH_B_CAUSAL_STREAMING,
                t_meta,
                require_complete=True,
                is_entropy_layer=False,
            )
            if array_name not in t_meta.arrays:
                raise KeyError(
                    f"Temporal array '{array_name}' missing in shard '{t_meta.shard_id}'. "
                    f"Available: {sorted(t_meta.arrays.keys())}"
                )
            raw_sf = t_meta.extra.get("sfreq_hz")
            if raw_sf is None and (
                "128hz" in array_name.lower() or "128hz" in temporal_dir.name.lower()
            ):
                raw_sf = 128.0
            temp_sfreq_by_rec[rid] = None if raw_sf is None else float(raw_sf)
            temp_path_by_rec[rid] = temporal_dir / t_meta.arrays[array_name].filename

        t_path = temp_path_by_rec[rid]
        if shared_cache is not None:
            cached = shared_cache.get(t_path)
            if cached is not None:
                return cached, temp_sfreq_by_rec[rid]
        arr_t = open_verified_shard_array(temporal_dir, rid, array_name)
        return np.asarray(arr_t, dtype=np.float32), temp_sfreq_by_rec[rid]

    def _get_entropy_record(rid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert entropy_dir is not None
        if rid not in ent_paths_by_rec:
            e_meta = load_shard_metadata(entropy_dir, rid)
            validate_branch_provenance(
                BranchMode.BRANCH_B_CAUSAL_STREAMING,
                e_meta,
                require_complete=True,
                is_entropy_layer=True,
            )
            ent_paths_by_rec[rid] = (
                entropy_dir / e_meta.arrays["SE"].filename,
                entropy_dir / e_meta.arrays["SPE"].filename,
                entropy_dir / e_meta.arrays["PE"].filename,
            )
        p_se, p_spe, p_pe = ent_paths_by_rec[rid]
        if shared_cache is not None:
            se_c = shared_cache.get(p_se)
            spe_c = shared_cache.get(p_spe)
            pe_c = shared_cache.get(p_pe)
            if se_c is not None and spe_c is not None and pe_c is not None:
                return se_c, spe_c, pe_c
        return (
            np.asarray(open_verified_shard_array(entropy_dir, rid, "SE"), dtype=np.float32),
            np.asarray(open_verified_shard_array(entropy_dir, rid, "SPE"), dtype=np.float32),
            np.asarray(open_verified_shard_array(entropy_dir, rid, "PE"), dtype=np.float32),
        )

    for fid in target_folds:
        f_spec = reader.load_fold(fid)
        f_dir = _locate_fold_dir(exp_dir, fid)
        if f_dir is None:
            raise FileNotFoundError(f"Missing fold_{fid}/checkpoints/best_inner_val.pt under {exp_dir}")
        ckpt_path = f_dir / "checkpoints" / "best_inner_val.pt"
        verify_checkpoint_integrity(ckpt_path)
        raw_probe = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        extra_meta = dict(raw_probe.get("extra_metadata") or {})
        model_cfg = dict(extra_meta.get("model_cfg") or {})
        if not model_cfg:
            raise ValueError(f"Checkpoint '{ckpt_path}' missing extra_metadata.model_cfg")
        use_ent = bool(model_cfg.get("use_entropy", True))
        if use_ent and entropy_dir is None:
            raise ValueError("Checkpoint requires entropy (`use_entropy=True`), supply --branch-b-entropy-dir.")

        model = build_model_from_config(model_cfg).to(dev)
        load_meta = load_checkpoint_with_mode(
            ckpt_path,
            mode=CheckpointMode.MODEL_LOAD,
            model=model,
            map_location=dev,
            use_best_model_state=True,
        )
        model.eval()

        norm_state = load_meta.get("normalizer_state")
        normalizer = (
            RobustEntropyNormalizer.from_dict(norm_state)
            if (use_ent and isinstance(norm_state, Mapping) and norm_state)
            else None
        )

        def _predict_role(role_name: str) -> tuple[PredictionRow, ...]:
            samples = f_spec.samples_for_role(role_name, sph_mode="countdown")
            rows_out: list[PredictionRow] = []
            bsz = int(args.batch_size)
            with torch.inference_mode():
                for start in range(0, len(samples), bsz):
                    batch = samples[start : start + bsz]
                    # Fast vectorized path when entire batch comes from one record
                    same_rec = len({str(s.record_id) for s in batch}) == 1
                    if same_rec:
                        rid0 = str(batch[0].record_id)
                        arr_rec, shard_sf = _get_temporal_record(rid0)
                        if arr_rec.ndim == 2:
                            bounds: list[tuple[int, int]] = []
                            for s in batch:
                                ref_sf = float(s.sampling_rate) if float(s.sampling_rate) > 0.0 else 256.0
                                if shard_sf is not None and abs(shard_sf - ref_sf) > 1e-3:
                                    scale = shard_sf / ref_sf
                                    s0 = int(round(s.start_sample * scale))
                                    s1 = s0 + int(round((s.end_sample - s.start_sample) * scale))
                                else:
                                    s0 = int(s.start_sample)
                                    s1 = int(s.end_sample)
                                if s0 < 0 or s1 > int(arr_rec.shape[1]) or s1 <= s0:
                                    raise IndexError(
                                        f"Continuous slice [{s0}:{s1}] out of bounds for record '{rid0}' "
                                        f"with shape {arr_rec.shape} (shard_sf={shard_sf}, ref_sf={ref_sf})."
                                    )
                                bounds.append((s0, s1))
                            win_len = bounds[0][1] - bounds[0][0]
                            raw_b = np.empty((len(batch), int(arr_rec.shape[0]), win_len), dtype=np.float32)
                            for bi, (s0, s1) in enumerate(bounds):
                                raw_b[bi] = arr_rec[:, s0:s1]
                            xt_np = per_window_zscore_batch_3d(raw_b, eps=1e-6) if apply_zscore else raw_b
                        else:
                            lidxs = [int(s.local_window_idx) for s in batch]
                            xt_np = np.array(arr_rec[lidxs], dtype=np.float32, copy=True, order="C")
                        xt_t = torch.from_numpy(xt_np).to(dev)
                        xe_t = None
                        if use_ent and entropy_dir is not None:
                            se_a, spe_a, pe_a = _get_entropy_record(rid0)
                            lidxs = [int(s.local_window_idx) for s in batch]
                            xe_np = np.concatenate(
                                [
                                    np.array(se_a[lidxs], dtype=np.float32).reshape(len(batch), -1),
                                    np.array(spe_a[lidxs], dtype=np.float32).reshape(len(batch), -1),
                                    np.array(pe_a[lidxs], dtype=np.float32).reshape(len(batch), -1),
                                ],
                                axis=1,
                            )
                            if normalizer is not None:
                                xe_np = normalizer.transform(xe_np).astype(np.float32)
                            xe_t = torch.from_numpy(np.ascontiguousarray(xe_np, dtype=np.float32)).to(dev)
                    else:
                        xt_list: list[np.ndarray] = []
                        xe_list: list[np.ndarray] = []
                        for s in batch:
                            rid = str(s.record_id)
                            arr_rec, shard_sf = _get_temporal_record(rid)
                            if arr_rec.ndim == 2:
                                ref_sf = float(s.sampling_rate) if float(s.sampling_rate) > 0.0 else 256.0
                                if shard_sf is not None and abs(shard_sf - ref_sf) > 1e-3:
                                    scale = shard_sf / ref_sf
                                    s0 = int(round(s.start_sample * scale))
                                    s1 = s0 + int(round((s.end_sample - s.start_sample) * scale))
                                else:
                                    s0 = int(s.start_sample)
                                    s1 = int(s.end_sample)
                                if s0 < 0 or s1 > int(arr_rec.shape[1]) or s1 <= s0:
                                    raise IndexError(
                                        f"Continuous slice [{s0}:{s1}] out of bounds for record '{rid}' "
                                        f"with shape {arr_rec.shape} (shard_sf={shard_sf}, ref_sf={ref_sf})."
                                    )
                                sl = np.array(arr_rec[:, s0:s1], dtype=np.float32, copy=True)
                                xt_list.append(per_window_zscore_2d(sl, eps=1e-6) if apply_zscore else sl)
                            else:
                                xt_list.append(np.array(arr_rec[int(s.local_window_idx)], dtype=np.float32, copy=True))
                            if use_ent and entropy_dir is not None:
                                se_a, spe_a, pe_a = _get_entropy_record(rid)
                                li = int(s.local_window_idx)
                                xe_list.append(
                                    np.concatenate(
                                        [
                                            np.asarray(se_a[li], dtype=np.float32).reshape(-1),
                                            np.asarray(spe_a[li], dtype=np.float32).reshape(-1),
                                            np.asarray(pe_a[li], dtype=np.float32).reshape(-1),
                                        ],
                                        axis=0,
                                    )
                                )
                        xt_t = torch.from_numpy(np.stack(xt_list, axis=0)).to(dev)
                        xe_t = None
                        if use_ent:
                            xe_np = np.stack(xe_list, axis=0)
                            if normalizer is not None:
                                xe_np = normalizer.transform(xe_np).astype(np.float32)
                            xe_t = torch.from_numpy(np.ascontiguousarray(xe_np, dtype=np.float32)).to(dev)

                    out = model(xt_t, xe_t)
                    logits = out.logits.detach().cpu().numpy().reshape(-1).astype(np.float64)
                    urgs = out.urgency.detach().cpu().numpy().reshape(-1).astype(np.float64)
                    for s, lg, ur in zip(batch, logits, urgs):
                        rows_out.append(
                            PredictionRow(
                                patient_id=str(s.patient_id),
                                branch="branch_b",
                                model_id=str(model_cfg.get("model_id", "unknown")),
                                experiment_id=f"zero_shot_a_to_b_{exp_dir.name}",
                                fold_id=int(fid),
                                split_role=role_name,
                                seed=int(extra_meta.get("seed", args.seed)),
                                dataset_fingerprint=str(f_spec.dataset_fingerprint),
                                split_fingerprint=str(f_spec.split_fingerprint),
                                checkpoint_fingerprint=str(load_meta.get("payload_sha256", "")),
                                window_id=str(s.window_id),
                                record_id=str(s.record_id),
                                segment_id=str(s.segment_id),
                                event_id=s.event_id,
                                window_start_sample=int(s.start_sample),
                                window_end_sample=int(s.end_sample),
                                patient_start_time=float(s.patient_start_time),
                                window_end_decision_time=float(s.patient_end_time),
                                continuous_target=float(s.label),
                                label_class=str(s.label_class),
                                tts=float(s.tts),
                                raw_logit=float(lg),
                                raw_prediction=float(ur),
                            )
                        )
            return tuple(rows_out)

        val_rows = _predict_role("inner_validation")
        cal_rows = _predict_role("calibration")
        outer_rows = _predict_role("outer_test")
        outer_events = [ev_by_id[str(eid)] for eid in f_spec.role_event_ids["outer_test"] if str(eid) in ev_by_id]

        calibrator = build_calibrator(
            eval_cfg.calibration_method,
            min_class_n=eval_cfg.calibration_min_class_n,
            min_calibrated_range=eval_cfg.calibration_min_range,
            t_min=eval_cfg.calibration_t_min,
            t_max=eval_cfg.calibration_t_max,
        )
        calibrator.fit(val_rows, fit_role="inner_validation", sph_mode=eval_cfg.calibration_sph_mode)
        val_scores = calibrator.transform_rows(val_rows)
        cal_scores = calibrator.transform_rows(cal_rows)
        outer_scores = calibrator.transform_rows(outer_rows)

        cal_fit_wids = (
            calibrator.fitted_window_ids
            if calibrator.method in PARAMETRIC_CALIBRATION_METHODS
            else ()
        )
        ref_scores_grid = (
            val_scores if eval_cfg.ltt.grid_mode == "disjoint_reference_quantiles" else None
        )
        ref_wids_grid = (
            [r.window_id for r in val_rows]
            if eval_cfg.ltt.grid_mode == "disjoint_reference_quantiles"
            else ()
        )

        for method_name in eval_methods:
            if method_name == "apt":
                sel_res = AdaptivePercentileThresholdSelector(eval_cfg.apt).select(
                    cal_rows, scores=cal_scores, selection_role="calibration"
                )
            elif method_name == "ltt":
                sel_res = LearnThenTestThresholdSelector(eval_cfg.ltt).select(
                    cal_rows,
                    scores=cal_scores,
                    selection_role="calibration",
                    calibrator_method=calibrator.method,
                    calibrator_fit_window_ids=cal_fit_wids,
                    disjoint_reference_scores=ref_scores_grid,
                    disjoint_reference_window_ids=ref_wids_grid,
                )
            elif method_name == "ltt_heuristic":
                ltt_heur_cfg = replace(
                    eval_cfg.ltt,
                    allow_heuristic_fallback=True,
                    assume_verified_exchangeable_sampling=False,
                )
                sel_res = LearnThenTestThresholdSelector(ltt_heur_cfg).select(
                    cal_rows,
                    scores=cal_scores,
                    selection_role="calibration",
                    calibrator_method=calibrator.method,
                    calibrator_fit_window_ids=cal_fit_wids,
                    disjoint_reference_scores=ref_scores_grid,
                    disjoint_reference_window_ids=ref_wids_grid,
                )
            else:
                raise ValueError(f"Unsupported zero-shot evaluation method: {method_name!r}")

            clin = evaluate_clinical_predictions(
                outer_rows,
                outer_scores,
                events=outer_events,
                alarm_policy_config=sel_res.alarm_policy_config,
                protocol_id=eval_cfg.protocol_id,
                preictal_horizon_s=eval_cfg.preictal_horizon_s,
                sph_s=eval_cfg.sph_s,
                window_ranking_sph_mode=eval_cfg.window_ranking_sph_mode,
                multi_seizure_horizon_policy=eval_cfg.multi_seizure_horizon_policy,
            )
            fold_clins_by_method[method_name].append(clin)
            thr_val = sel_res.selected_score_threshold
            per_fold_by_method[method_name].append(
                {
                    "fold_id": int(fid),
                    "method": method_name,
                    "selector_status": str(sel_res.status),
                    "guarantee_status": getattr(sel_res, "guarantee_status", None),
                    "selected_threshold": None if math.isinf(float(thr_val)) else float(thr_val),
                    "tp": int(clin["tp"]),
                    "n_events": int(clin["n_events"]),
                    "fa_episodes": int(clin["fa_episodes"]),
                    "far_per_h": clin["far_per_h"],
                    "roc_auc": clin["roc_auc"],
                    "average_precision": clin["average_precision"],
                    "pr_auc_trapezoidal": clin["pr_auc_trapezoidal"],
                    "apt_threshold": (
                        None if math.isinf(float(thr_val)) else float(thr_val)
                    )
                    if method_name == "apt"
                    else None,
                }
            )

    by_method: dict[str, Any] = {}
    for method_name in eval_methods:
        agg_m = aggregate_fold_evaluations(fold_clins_by_method[method_name])
        by_method[method_name] = {
            "pooled": agg_m["pooled"],
            "per_fold_distributions": agg_m["per_fold_distributions"],
            "per_fold": per_fold_by_method[method_name],
        }

    primary_method = "apt" if "apt" in by_method else eval_methods[0]
    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "zero-shot-a-to-b",
        "branch_a_exp_dir": str(exp_dir),
        "branch_b_temporal_dir": str(temporal_dir),
        "branch_b_entropy_dir": None if entropy_dir is None else str(entropy_dir),
        "temporal_array_name": array_name,
        "per_window_zscore": apply_zscore,
        "methods": list(eval_methods),
        "target_folds": target_folds,
        "zero_retraining_verified": True,
        "branch_b_provenance_verified": True,
        "by_method": by_method,
        "pooled": by_method[primary_method]["pooled"],
        "per_fold_distributions": by_method[primary_method]["per_fold_distributions"],
        "per_fold": by_method[primary_method]["per_fold"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"p06_f1_zero_shot_a_to_b_{exp_dir.name}.json"
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


# ==============================================================================
# ACTION 4: TRAIN-EVAL-B (DELEGATES TO run_phase05_suite.py + A ∩ B COVERAGE)
# ==============================================================================
def action_train_eval_b(args: argparse.Namespace) -> dict[str, Any]:
    """Train & evaluate Branch B matched baselines (`B1`, `B2`, `B3`) across folds & seeds."""
    cfg_path = (
        _resolve_path(args.train_config, base=REPO_ROOT)
        if args.train_config
        else PHASE06_BASELINE_CONFIGS[str(args.baseline_id).upper()]
    )
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Branch B training config not found: {cfg_path}")

    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    out_root = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_root.mkdir(parents=True, exist_ok=True)
    run_records: list[dict[str, Any]] = []

    for seed in seeds:
        exp_id = f"{args.experiment_prefix}_seed{seed}"
        seed_out = out_root / f"seed_{seed}"
        suite_args = [
            str(REPO_ROOT / "scripts" / "run_phase05_suite.py"),
            "--mode",
            "locked-experiment",
            "--config",
            str(cfg_path),
            "--eval-config",
            str(_resolve_path(args.eval_config, base=REPO_ROOT)),
            "--experiment-id",
            exp_id,
            "--folds",
            str(args.folds),
            "--seed",
            str(seed),
            "--output-dir",
            str(seed_out),
            "--eval-methods",
            str(args.methods),
            "--device",
            str(args.device),
            "--preload-to-ram" if bool(getattr(args, "preload_records_to_ram", True)) else "--no-preload-to-ram",
            "--step-telemetry" if bool(getattr(args, "step_telemetry", False)) else "--no-step-telemetry",
        ]
        if not bool(getattr(args, "strict_env", True)):
            suite_args.append("--no-strict-env")
        if args.cache_root:
            suite_args.extend(["--cache-root", str(_resolve_path(args.cache_root, base=REPO_ROOT))])
        if args.durable_sync_dir:
            suite_args.extend(
                ["--durable-sync-dir", str(_resolve_path(args.durable_sync_dir, base=REPO_ROOT) / f"seed_{seed}")]
            )
        if args.max_runtime_seconds is not None:
            suite_args.extend(["--max-runtime-seconds", str(int(args.max_runtime_seconds))])

        if bool(getattr(args, "in_process", False)):
            suite_args.append("--in-process")
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_deterministic.py"),
                "--seed",
                str(seed),
                "--",
                *suite_args,
            ]
        else:
            cmd = [sys.executable, *suite_args]

        if args.dry_run:
            run_records.append({"seed": seed, "experiment_id": exp_id, "dry_run_cmd": cmd})
            continue

        proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Branch B suite failed for seed={seed} with exit code {proc.returncode}")
        run_records.append(
            {
                "seed": seed,
                "experiment_id": exp_id,
                "output_dir": str(seed_out),
                "returncode": int(proc.returncode),
            }
        )

    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "train-eval-b",
        "baseline_id": str(args.baseline_id).upper(),
        "train_config": str(cfg_path),
        "seeds": seeds,
        "folds": str(args.folds),
        "dry_run": bool(args.dry_run),
        "runs": run_records,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = out_root / f"p06_f2_train_eval_{args.baseline_id.lower()}_summary.json"
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


# ==============================================================================
# ACTION 5: WALK-FORWARD CHRONOLOGICAL PSEUDO-PROSPECTIVE PROTOCOL (P06-J)
# ==============================================================================
def build_chronological_walk_forward_manifest(
    *,
    records: Sequence[RecordMetadata],
    seizure_events: Sequence[SeizureEvent],
    preictal_horizon_s: float = 1800.0,
    sph_s: float = 60.0,
    post_ictal_s: float = 120.0,
    gap_tolerance_s: float = 30.0,
    split_seed: int = 42,
) -> dict[str, Any]:
    """Construct strict expanding chronological walk-forward folds (`0` future training records!).

    Clusters chronological seizure events whose preictal/postictal horizons overlap (`A1`
    dependency groups), reserves the earliest 2 clusters as warm-up (`grp_01` -> initial
    `fit_train`, `grp_02` -> initial `inner_validation`/`calibration`), and evaluates ONLY
    strictly future clusters (`grp_03..grp_K`, i.e., `3/7` future seizures on `chb01` +
    trailing future interictal recordings) with explicit warm-up disclosure.
    """
    timeline = build_patient_timeline(records, seizure_events, gap_tolerance_s=gap_tolerance_s)
    ordered_recs = list(timeline.records)
    ordered_evs = sorted(timeline.seizure_events, key=lambda e: float(e.patient_onset_s or 0.0))
    if len(ordered_evs) < 3:
        raise ValueError(f"Chronological walk-forward requires >= 3 seizure events, got {len(ordered_evs)}")

    # Map each event to all EDF records overlapping its [onset - preictal_horizon, offset + post_ictal] zone,
    # then merge chronological events sharing ANY EDF record or overlapping zone (matching Phase 01 A1 groups!).
    def _records_overlapping_zone(z_start: float, z_end: float) -> list[str]:
        return [
            str(r.record_id)
            for r in ordered_recs
            if float(r.patient_end_s) >= z_start - 1e-6 and float(r.patient_start_s) <= z_end + 1e-6
        ]

    clusters: list[dict[str, Any]] = []
    for ev in ordered_evs:
        on_s = float(ev.patient_onset_s or 0.0)
        off_s = float(ev.patient_offset_s or on_s)
        win_start = on_s - float(preictal_horizon_s)
        win_end = off_s + float(post_ictal_s)
        ev_rids = _records_overlapping_zone(win_start, win_end)
        if clusters and (
            win_start <= clusters[-1]["zone_end_s"] + 1e-6
            or bool(set(ev_rids) & set(clusters[-1]["record_ids"]))
        ):
            clusters[-1]["events"].append(ev)
            clusters[-1]["zone_end_s"] = max(clusters[-1]["zone_end_s"], win_end)
            merged_rids = list(dict.fromkeys(clusters[-1]["record_ids"] + ev_rids))
            clusters[-1]["record_ids"] = merged_rids
        else:
            clusters.append(
                {
                    "cluster_idx": len(clusters) + 1,
                    "group_id": f"{timeline.patient_id}_chrono_grp_{len(clusters) + 1:02d}",
                    "events": [ev],
                    "zone_start_s": win_start,
                    "zone_end_s": win_end,
                    "record_ids": ev_rids,
                }
            )

    if len(clusters) < 3:
        raise ValueError(
            f"Chronological walk-forward requires >= 3 non-overlapping seizure clusters, got {len(clusters)}"
        )

    for cl in clusters:
        cl["first_onset_s"] = min(float(e.patient_onset_s or 0.0) for e in cl["events"])
        cl["last_offset_s"] = max(float(e.patient_offset_s or 0.0) for e in cl["events"])

    rec_start_by_id = {str(r.record_id): float(r.patient_start_s) for r in ordered_recs}
    rec_end_by_id = {str(r.record_id): float(r.patient_end_s) for r in ordered_recs}
    rec_fn_by_id = {str(r.record_id): str(r.filename) for r in ordered_recs}

    # Build expanding walk-forward steps starting from cluster index 2 (3rd cluster = grp_03)
    folds: list[dict[str, Any]] = []
    for test_c_idx in range(2, len(clusters)):
        test_cl = clusters[test_c_idx]
        dev_cl = clusters[test_c_idx - 1]
        fit_cls = clusters[: test_c_idx - 1]

        # Test horizon runs from start of test_cl records until start of next cluster (or end of patient for last step)
        test_start_s = min(rec_start_by_id[rid] for rid in test_cl["record_ids"])
        if test_c_idx + 1 < len(clusters):
            next_cl_start_s = min(rec_start_by_id[rid] for rid in clusters[test_c_idx + 1]["record_ids"])
            outer_rids = [
                str(r.record_id)
                for r in ordered_recs
                if float(r.patient_start_s) >= test_start_s - 1e-6
                and float(r.patient_start_s) < next_cl_start_s - 1e-6
            ]
        else:
            outer_rids = [
                str(r.record_id)
                for r in ordered_recs
                if float(r.patient_start_s) >= test_start_s - 1e-6
            ]

        # Strictly past records (ending <= test_start_s)
        past_rids = [
            str(r.record_id)
            for r in ordered_recs
            if str(r.record_id) not in set(outer_rids) and float(r.patient_end_s) <= test_start_s + 1e-6
        ]

        # Partition strictly past records chronologically:
        #   - fit_train: all records up through last fit cluster
        #   - inner_validation: dev_cl seizure/preictal records
        #   - calibration: remaining strictly-past interictal records (before test_start_s)
        val_set = set(dev_cl["record_ids"]) & set(past_rids)
        fit_cluster_rids = {rid for c in fit_cls for rid in c["record_ids"]} & set(past_rids)
        remaining_past = [rid for rid in past_rids if rid not in val_set and rid not in fit_cluster_rids]

        # Keep earliest half of remaining past interictal in fit_train and latest half (immediately preceding test) in calibration
        split_pt = max(1, len(remaining_past) // 2) if len(remaining_past) >= 2 else 0
        fit_rids = sorted(
            fit_cluster_rids | set(remaining_past[:split_pt]),
            key=lambda rid: rec_start_by_id[rid],
        )
        cal_rids = sorted(
            set(remaining_past[split_pt:]),
            key=lambda rid: rec_start_by_id[rid],
        )
        val_rids = sorted(val_set, key=lambda rid: rec_start_by_id[rid])

        # Verify strict chronological causality: max(past_end_s) <= min(outer_start_s)
        max_past_end_s = max(
            (rec_end_by_id[rid] for rid in (fit_rids + val_rids + cal_rids)),
            default=0.0,
        )
        min_outer_start_s = min((rec_start_by_id[rid] for rid in outer_rids), default=0.0)
        if max_past_end_s > min_outer_start_s + 1e-3:
            raise AssertionError(
                f"Walk-forward causality violated on step {len(folds)}: "
                f"max_past_end_s={max_past_end_s} > min_outer_start_s={min_outer_start_s}"
            )

        folds.append(
            {
                "fold_id": len(folds),
                "walk_forward_step": len(folds) + 1,
                "future_training_hours_after_test_onset": 0.0,
                "max_dev_end_time_s": float(max_past_end_s),
                "min_outer_test_start_time_s": float(min_outer_start_s),
                "roles": {
                    "fit_train": {
                        "record_ids": fit_rids,
                        "filenames": [rec_fn_by_id[r] for r in fit_rids],
                        "event_ids": [str(e.event_id) for c in fit_cls for e in c["events"]],
                        "dependency_group_ids": [str(c["group_id"]) for c in fit_cls],
                    },
                    "inner_validation": {
                        "record_ids": val_rids,
                        "filenames": [rec_fn_by_id[r] for r in val_rids],
                        "event_ids": [str(e.event_id) for e in dev_cl["events"]],
                        "dependency_group_ids": [str(dev_cl["group_id"])],
                    },
                    "calibration": {
                        "record_ids": cal_rids,
                        "filenames": [rec_fn_by_id[r] for r in cal_rids],
                        "event_ids": [],
                        "dependency_group_ids": [],
                    },
                    "outer_test": {
                        "record_ids": outer_rids,
                        "filenames": [rec_fn_by_id[r] for r in outer_rids],
                        "event_ids": [str(e.event_id) for e in test_cl["events"]],
                        "dependency_group_ids": [str(test_cl["group_id"])],
                    },
                },
            }
        )

    warmup_events = [str(e.event_id) for c in clusters[:2] for e in c["events"]]
    evaluated_future_events = [str(e.event_id) for c in clusters[2:] for e in c["events"]]
    return {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "patient_id": timeline.patient_id,
        "protocol_id": "A1",
        "split_protocol_type": "expanding_chronological_walk_forward_pseudoprospective",
        "preictal_horizon_s": float(preictal_horizon_s),
        "sph_s": float(sph_s),
        "post_ictal_s": float(post_ictal_s),
        "split_seed": int(split_seed),
        "total_patient_seizures": len(ordered_evs),
        "warmup_untested_seizure_event_ids": warmup_events,
        "evaluated_future_seizure_event_ids": evaluated_future_events,
        "warmup_disclosure": (
            f"Earliest {len(warmup_events)}/{len(ordered_evs)} seizures ({warmup_events}) serve strictly "
            f"as chronological warm-up/initialization; ONLY {len(evaluated_future_events)}/{len(ordered_evs)} "
            f"strictly future seizures ({evaluated_future_events}) are evaluated prospectively "
            "with 0.0 hours of future training data."
        ),
        "folds": folds,
    }


def action_walk_forward_chrono(args: argparse.Namespace) -> dict[str, Any]:
    """Build and optionally execute the strict chronological walk-forward protocol (`P06-J`)."""
    records = read_records_json(_resolve_path(args.records_json, base=REPO_ROOT))
    events = read_seizure_events_csv(_resolve_path(args.events_csv, base=REPO_ROOT))
    manifest = build_chronological_walk_forward_manifest(
        records=records,
        seizure_events=events,
        preictal_horizon_s=float(args.preictal_horizon_s),
        sph_s=float(args.sph_s),
        post_ictal_s=float(args.post_ictal_s),
        split_seed=int(args.seed),
    )
    out_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / f"{args.patient_id}_walk_forward_chrono_manifest.json"
    write_verified_json_artifact(manifest_path, sanitize_json_value(manifest))

    exec_summary: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "n_walk_forward_steps": len(manifest["folds"]),
        "warmup_untested_seizure_event_ids": manifest["warmup_untested_seizure_event_ids"],
        "evaluated_future_seizure_event_ids": manifest["evaluated_future_seizure_event_ids"],
        "executed_training": False,
    }
    if args.execute_suite:
        cfg_path = (
            _resolve_path(args.train_config, base=REPO_ROOT)
            if args.train_config
            else PHASE06_BASELINE_CONFIGS[str(args.baseline_id).upper()]
        )
        suite_out = out_dir / f"walk_forward_{args.baseline_id.lower()}_seed{args.seed}"
        suite_args = [
            str(REPO_ROOT / "scripts" / "run_phase05_suite.py"),
            "--mode",
            "locked-experiment",
            "--config",
            str(cfg_path),
            "--eval-config",
            str(_resolve_path(args.eval_config, base=REPO_ROOT)),
            "--split-manifest",
            str(manifest_path),
            "--experiment-id",
            f"phase06_j_walk_forward_{args.baseline_id.lower()}_seed{args.seed}",
            "--folds",
            "all",
            "--seed",
            str(int(args.seed)),
            "--output-dir",
            str(suite_out),
            "--eval-methods",
            str(args.methods),
            "--device",
            str(args.device),
            "--preload-to-ram" if bool(getattr(args, "preload_records_to_ram", True)) else "--no-preload-to-ram",
            "--step-telemetry" if bool(getattr(args, "step_telemetry", False)) else "--no-step-telemetry",
        ]
        if not bool(getattr(args, "strict_env", True)):
            suite_args.append("--no-strict-env")
        if args.cache_root:
            suite_args.extend(["--cache-root", str(_resolve_path(args.cache_root, base=REPO_ROOT))])
        if args.durable_sync_dir:
            suite_args.extend(["--durable-sync-dir", str(_resolve_path(args.durable_sync_dir, base=REPO_ROOT))])
        if bool(getattr(args, "in_process", False)):
            suite_args.append("--in-process")
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_deterministic.py"),
                "--seed",
                str(int(args.seed)),
                "--",
                *suite_args,
            ]
        else:
            cmd = [sys.executable, *suite_args]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Walk-forward suite execution failed with exit code {proc.returncode}")
        exec_summary["executed_training"] = True
        exec_summary["suite_output_dir"] = str(suite_out)

    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "walk-forward-chrono",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **exec_summary,
    }
    out_path = out_dir / "p06_j_walk_forward_results.json"
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


# ==============================================================================
# ACTION 6: BENCHMARK-STREAMING (P06-I batch_size=1 ACCELERATED & WALL-CLOCK PACED)
# ==============================================================================
def _build_engineering_random_init_spec(bid: str, n_ch: int) -> tuple[dict[str, Any], str, bool, str]:
    """Return `(model_cfg, representation_mode, use_entropy, normalization_mode)` for engineering random-init benchmarks."""
    key = str(bid).strip().upper()
    if key == "B1":
        return (
            {
                "model_id": "eeg_vit",
                "n_bands": 1,
                "n_channels": n_ch,
                "use_entropy": True,
                "temporal_sfreq_hz": 256.0,
            },
            "raw_256hz",
            True,
            "window_end_zscore",
        )
    if key == "B2":
        return (
            {
                "model_id": "eeg_vit",
                "n_bands": 1,
                "n_channels": n_ch,
                "use_entropy": True,
                "temporal_sfreq_hz": 128.0,
            },
            "broadband_128hz",
            True,
            "window_end_zscore",
        )
    if key == "B2_S2":
        return (
            {
                "model_id": "eeg_vit",
                "n_bands": 1,
                "n_channels": n_ch,
                "use_entropy": False,
                "temporal_sfreq_hz": 128.0,
                "stft_pad_mode": "constant",
            },
            "broadband_128hz",
            False,
            "causal_ewma_zscore",
        )
    if key == "B3_S2":
        return (
            {
                "model_id": "cnn_tcn",
                "n_bands": 5,
                "n_channels": n_ch,
                "use_entropy": False,
                "causal_padding": True,
            },
            "multiband_128hz",
            False,
            "causal_ewma_zscore",
        )
    return (
        {
            "model_id": "cnn_tcn",
            "n_bands": 5,
            "n_channels": n_ch,
            "use_entropy": False,
            "causal_padding": False,
        },
        "multiband_128hz",
        False,
        "window_end_zscore",
    )


def _stamp_honest_pacing_metadata(rep_paced: dict[str, Any], *, speedup: float) -> dict[str, Any]:
    """Attach explicit non-misleading pacing label (`true_1x_wall_clock_paced` vs `accelerated_paced_replay_<N>x`)."""
    sp = float(speedup)
    is_true_1x = math.isclose(sp, 1.0, rel_tol=0.0, abs_tol=1e-6)
    pacing_label = "true_1x_wall_clock_paced" if is_true_1x else f"accelerated_paced_replay_{sp:g}x"
    enriched = dict(rep_paced)
    enriched["pacing_label"] = pacing_label
    enriched["is_true_1x_wall_clock"] = bool(is_true_1x)
    enriched["pacing_speedup_factor"] = sp
    return enriched


def action_benchmark_streaming(args: argparse.Namespace) -> dict[str, Any]:
    """Run end-to-end `batch_size=1` streaming latency benchmark (random-init OR fail-closed trained replay)."""
    weight_mode = str(getattr(args, "streaming_weight_mode", "engineering_random_init")).strip().lower()
    if weight_mode not in ("engineering_random_init", "trained_checkpoint"):
        raise ValueError(
            f"Unsupported --streaming-weight-mode={weight_mode!r}; "
            "expected 'engineering_random_init' or 'trained_checkpoint'."
        )

    sfreq = 256.0
    n_ch = int(args.n_channels)
    edf_path = _resolve_path(args.edf_path, base=REPO_ROOT) if args.edf_path else None
    sig_uv, ch_names, src_name = _load_real_or_synthetic_segment(
        edf_path=edf_path,
        n_channels=n_ch,
        sfreq_hz=sfreq,
        duration_s=float(args.duration_s),
        seed=int(args.seed),
    )
    n_ch = int(sig_uv.shape[0])
    chunk_samples = max(1, int(round(float(args.chunk_s) * sfreq)))
    packets = [
        RawEEGStreamPacket(
            record_id=src_name,
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=s_i,
            samples_uv_or_volts=sig_uv[:, s_i : s_i + chunk_samples],
            physical_start_time_s=float(s_i) / sfreq,
        )
        for s_i in range(0, sig_uv.shape[1], chunk_samples)
    ]

    dev_str = str(args.device)
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "cpu"

    results: dict[str, Any] = {}
    out_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    if weight_mode == "trained_checkpoint":
        execution_mode = "TRAINED_MODEL_REPLAY"
        predictive_claims_valid = True
        fold_id = int(getattr(args, "fold_id", 0))
        if getattr(args, "trained_fold_dir", None):
            fold_dir = _resolve_path(args.trained_fold_dir, base=REPO_ROOT)
        elif getattr(args, "trained_suite_dir", None):
            resolved_fd = resolve_trained_fold_dir(
                _resolve_path(args.trained_suite_dir, base=REPO_ROOT),
                fold_id,
                seed=int(args.seed),
                require_checkpoint=True,
                require_sidecars=True,
            )
            if resolved_fd is None:
                raise FileNotFoundError(
                    f"Trained fold_{fold_id} with verified checkpoint sidecar not found under "
                    f"{args.trained_suite_dir}. Refusing fallback to random initialization."
                )
            fold_dir = resolved_fd
        else:
            raise ValueError(
                "--streaming-weight-mode=trained_checkpoint requires --trained-fold-dir or --trained-suite-dir "
                "(fail-closed; never falls back to random weights or threshold=0.5)."
            )

        train_cfg_p = (
            _resolve_path(args.train_config, base=REPO_ROOT) if getattr(args, "train_config", None) else None
        )
        eval_cfg_p = _resolve_path(args.eval_config, base=REPO_ROOT) if getattr(args, "eval_config", None) else None
        split_p = _resolve_path(args.split_manifest, base=REPO_ROOT) if getattr(args, "split_manifest", None) else None
        cache_p = _resolve_path(args.cache_root, base=REPO_ROOT) if getattr(args, "cache_root", None) else None
        thr_method = str(getattr(args, "threshold_method", "apt")).strip().lower()

        eng_acc, trained_prov = CausalStreamingEngine.from_trained_fold(
            fold_dir,
            train_config_path=train_cfg_p,
            eval_config_path=eval_cfg_p,
            split_manifest_path=split_p,
            cache_root=cache_p,
            threshold_method=thr_method,
            device=dev_str,
        )
        bid_label = str(getattr(args, "baseline_id", "TRAINED")).upper()
        decs_acc, rep_acc = run_streaming_benchmark(
            engine=eng_acc,
            packets=packets,
            pacing_mode="accelerated",
        )
        entry: dict[str, Any] = {
            "execution_mode": execution_mode,
            "predictive_claims_valid": predictive_claims_valid,
            "trained_fold_dir": str(fold_dir),
            "trained_provenance": trained_prov,
            "accelerated": rep_acc,
        }
        if args.run_wall_clock_paced:
            paced_pkts = packets[: max(3, min(len(packets), int(args.paced_max_packets)))]
            eng_paced, _ = CausalStreamingEngine.from_trained_fold(
                fold_dir,
                train_config_path=train_cfg_p,
                eval_config_path=eval_cfg_p,
                split_manifest_path=split_p,
                cache_root=cache_p,
                threshold_method=thr_method,
                device=dev_str,
            )
            _, rep_paced = run_streaming_benchmark(
                engine=eng_paced,
                packets=paced_pkts,
                pacing_mode="wall_clock_paced",
                pacing_speedup_factor=float(args.pacing_speedup_factor),
            )
            entry["wall_clock_paced"] = _stamp_honest_pacing_metadata(
                rep_paced, speedup=float(args.pacing_speedup_factor)
            )
        if args.render_demo_png and decs_acc:
            t_eeg = np.arange(sig_uv.shape[1], dtype=np.float64) / sfreq
            demo_meta = render_streaming_replay_demo(
                output_path=out_dir / f"demo_trained_streaming_{bid_label.lower()}_{dev_str}.png",
                decisions=[d.to_dict() for d in decs_acc],
                eeg_excerpt_uv=sig_uv,
                eeg_excerpt_times_s=t_eeg,
                eeg_channel_names=ch_names,
                title=f"[RETROSPECTIVE TRAINED-MODEL REPLAY — NO ORACLE] {bid_label} Fold {fold_id} ({dev_str}, batch_size=1)",
            )
            entry["demo_png"] = demo_meta
        results[bid_label] = entry
    else:
        execution_mode = "ENGINEERING_BENCHMARK_RANDOM_INIT"
        predictive_claims_valid = False
        baselines_req = [b.strip().upper() for b in str(args.benchmark_baselines).split(",") if b.strip()]
        for bid in baselines_req:
            torch.manual_seed(int(args.seed))
            m_cfg, rep_mode, use_ent, norm_mode = _build_engineering_random_init_spec(bid, n_ch)
            model = build_model_from_config(m_cfg)
            model.eval()
            eng_cfg = CausalStreamingEngineConfig(
                n_channels=n_ch,
                sfreq_hz=sfreq,
                window_s=10.0,
                step_s=5.0,
                representation_mode=rep_mode,
                use_entropy=use_ent,
                normalization_mode=norm_mode,
                threshold_mode=str(args.threshold_mode),
                online_threshold_config=(
                    OnlineThresholdConfig(tau_init=0.5, step_s=5.0, min_quiescent_samples=5, guard_delay_s=10.0)
                    if args.threshold_mode == "past_only_adaptive"
                    else None
                ),
                device=dev_str,
            )

            eng_acc = CausalStreamingEngine(config=eng_cfg, model=model)
            decs_acc, rep_acc = run_streaming_benchmark(
                engine=eng_acc,
                packets=packets,
                pacing_mode="accelerated",
            )
            entry = {
                "execution_mode": execution_mode,
                "predictive_claims_valid": predictive_claims_valid,
                "accelerated": rep_acc,
            }

            if args.run_wall_clock_paced:
                paced_pkts = packets[: max(3, min(len(packets), int(args.paced_max_packets)))]
                eng_paced = CausalStreamingEngine(config=eng_cfg, model=model)
                _, rep_paced = run_streaming_benchmark(
                    engine=eng_paced,
                    packets=paced_pkts,
                    pacing_mode="wall_clock_paced",
                    pacing_speedup_factor=float(args.pacing_speedup_factor),
                )
                entry["wall_clock_paced"] = _stamp_honest_pacing_metadata(
                    rep_paced, speedup=float(args.pacing_speedup_factor)
                )

            if args.render_demo_png and decs_acc:
                t_eeg = np.arange(sig_uv.shape[1], dtype=np.float64) / sfreq
                demo_meta = render_streaming_replay_demo(
                    output_path=out_dir / f"demo_engineering_random_init_{bid.lower()}_{dev_str}.png",
                    decisions=[d.to_dict() for d in decs_acc],
                    eeg_excerpt_uv=sig_uv,
                    eeg_excerpt_times_s=t_eeg,
                    eeg_channel_names=ch_names,
                    title=f"[ENGINEERING BENCHMARK — RANDOM INIT, NOT SEIZURE PREDICTIONS] {bid} ({dev_str}, batch_size=1)",
                )
                entry["demo_png"] = demo_meta

            results[bid] = entry

    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "benchmark-streaming",
        "execution_mode": execution_mode,
        "predictive_claims_valid": predictive_claims_valid,
        "streaming_weight_mode": weight_mode,
        "source_signal": src_name,
        "device": dev_str,
        "chunk_s": float(args.chunk_s),
        "duration_s": float(sig_uv.shape[1]) / sfreq,
        "benchmarks": results,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    mode_tag = "trained" if weight_mode == "trained_checkpoint" else "engineering_random_init"
    out_path = out_dir / f"p06_i_streaming_latency_benchmark_{mode_tag}_{dev_str}.json"
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


# ==============================================================================
# ACTION 7: VERIFY-TRAINED-HEADLINE (SECTION 3 — FRESH FORWARD + FULL RE-EVAL)
# ==============================================================================
def _resolve_suite_train_config(
    *,
    suite_dir: Path,
    train_config_arg: Path | None,
    baseline_id: str,
) -> Path:
    if train_config_arg is not None:
        p = _resolve_path(train_config_arg, base=REPO_ROOT)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --train-config not found: {p}")
        return p
    for cand in (
        suite_dir / "effective_experiment_config.yaml",
        suite_dir / "effective_config.yaml",
        suite_dir.parent / "effective_experiment_config.yaml",
    ):
        if cand.is_file():
            return cand
    bid = str(baseline_id).strip().upper()
    if bid in PHASE06_BASELINE_CONFIGS and PHASE06_BASELINE_CONFIGS[bid].is_file():
        return PHASE06_BASELINE_CONFIGS[bid]
    raise FileNotFoundError(
        f"Could not resolve training config under '{suite_dir}' or baseline '{bid}'. Pass --train-config."
    )


def _forward_role_from_causal_cache(
    *,
    model: torch.nn.Module,
    normalizer: RobustEntropyNormalizer | None,
    use_entropy: bool,
    f_spec: Any,
    role_name: str,
    temporal_dir: Path,
    entropy_dir: Path | None,
    array_name: str,
    apply_zscore: bool,
    model_id: str,
    experiment_id: str,
    fold_id: int,
    seed: int,
    checkpoint_sha: str,
    batch_size: int,
    device: torch.device,
    capture_tensors: dict[str, tuple[np.ndarray, np.ndarray | None]] | None = None,
) -> tuple[PredictionRow, ...]:
    """Run fresh PyTorch `model.eval()` forward pass over causal cache shards for one split role."""
    samples = f_spec.samples_for_role(role_name, sph_mode="countdown")
    temp_cache: dict[str, tuple[np.ndarray, float | None]] = {}
    ent_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_temp(rid: str) -> tuple[np.ndarray, float | None]:
        if rid not in temp_cache:
            meta = load_shard_metadata(temporal_dir, rid)
            extra = meta.extra if isinstance(meta.extra, Mapping) else {}
            sf_val = extra.get("sfreq_hz", extra.get("effective_sfreq_hz"))
            arr = np.asarray(open_verified_shard_array(temporal_dir, rid, array_name), dtype=np.float32)
            temp_cache[rid] = (arr, None if sf_val is None else float(sf_val))
        return temp_cache[rid]

    def _get_ent(rid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert entropy_dir is not None
        if rid not in ent_cache:
            ent_cache[rid] = (
                np.asarray(open_verified_shard_array(entropy_dir, rid, "SE"), dtype=np.float32),
                np.asarray(open_verified_shard_array(entropy_dir, rid, "SPE"), dtype=np.float32),
                np.asarray(open_verified_shard_array(entropy_dir, rid, "PE"), dtype=np.float32),
            )
        return ent_cache[rid]

    rows_out: list[PredictionRow] = []
    with torch.inference_mode():
        for start in range(0, len(samples), max(1, int(batch_size))):
            batch = samples[start : start + max(1, int(batch_size))]
            xt_list: list[np.ndarray] = []
            xe_list: list[np.ndarray] = []
            for s in batch:
                rid = str(s.record_id)
                arr_rec, shard_sf = _get_temp(rid)
                if arr_rec.ndim == 2:
                    ref_sf = float(s.sampling_rate) if float(s.sampling_rate) > 0.0 else 256.0
                    if shard_sf is not None and abs(shard_sf - ref_sf) > 1e-3:
                        scale = shard_sf / ref_sf
                        s0 = int(round(s.start_sample * scale))
                        s1 = s0 + int(round((s.end_sample - s.start_sample) * scale))
                    else:
                        s0 = int(s.start_sample)
                        s1 = int(s.end_sample)
                    sl = np.array(arr_rec[:, s0:s1], dtype=np.float32, copy=True)
                    xt_w = per_window_zscore_2d(sl, eps=1e-6) if apply_zscore else sl
                else:
                    xt_w = np.array(arr_rec[int(s.local_window_idx)], dtype=np.float32, copy=True)
                xt_list.append(xt_w)

                if use_entropy and entropy_dir is not None:
                    se_a, spe_a, pe_a = _get_ent(rid)
                    li = int(s.local_window_idx)
                    xe_list.append(
                        np.concatenate(
                            [
                                np.asarray(se_a[li], dtype=np.float32).reshape(-1),
                                np.asarray(spe_a[li], dtype=np.float32).reshape(-1),
                                np.asarray(pe_a[li], dtype=np.float32).reshape(-1),
                            ],
                            axis=0,
                        )
                    )

            xt_np = np.stack(xt_list, axis=0)
            xt_t = torch.from_numpy(xt_np).to(device)
            xe_np_norm: np.ndarray | None = None
            xe_t = None
            if use_entropy:
                xe_raw = np.stack(xe_list, axis=0)
                xe_np_norm = (
                    normalizer.transform(xe_raw).astype(np.float32)
                    if normalizer is not None
                    else xe_raw.astype(np.float32)
                )
                xe_t = torch.from_numpy(np.ascontiguousarray(xe_np_norm, dtype=np.float32)).to(device)

            if capture_tensors is not None:
                for bi, s in enumerate(batch):
                    capture_tensors[str(s.window_id)] = (
                        xt_np[bi].copy(),
                        None if xe_np_norm is None else xe_np_norm[bi].copy(),
                    )

            out = model(xt_t, xe_t)
            logits = out.logits.detach().cpu().numpy().reshape(-1).astype(np.float64)
            urgs = out.urgency.detach().cpu().numpy().reshape(-1).astype(np.float64)
            for s, lg, ur in zip(batch, logits, urgs):
                rows_out.append(
                    PredictionRow(
                        patient_id=str(s.patient_id),
                        branch="branch_b",
                        model_id=model_id,
                        experiment_id=experiment_id,
                        fold_id=int(fold_id),
                        split_role=role_name,
                        seed=int(seed),
                        dataset_fingerprint=str(f_spec.dataset_fingerprint),
                        split_fingerprint=str(f_spec.split_fingerprint),
                        checkpoint_fingerprint=checkpoint_sha,
                        window_id=str(s.window_id),
                        record_id=str(s.record_id),
                        segment_id=str(s.segment_id),
                        event_id=s.event_id,
                        window_start_sample=int(s.start_sample),
                        window_end_sample=int(s.end_sample),
                        patient_start_time=float(s.patient_start_time),
                        window_end_decision_time=float(s.patient_end_time),
                        continuous_target=float(s.label),
                        label_class=str(s.label_class),
                        tts=float(s.tts),
                        raw_logit=float(lg),
                        raw_prediction=float(ur),
                    )
                )
    return tuple(rows_out)


def action_verify_trained_headline(args: argparse.Namespace) -> dict[str, Any]:
    """Re-run trained checkpoints fresh over causal cache shards & recompute all 9 headline metrics from scratch."""
    if not getattr(args, "trained_suite_dir", None):
        raise ValueError("--action verify-trained-headline requires --trained-suite-dir.")
    suite_dir = _resolve_path(args.trained_suite_dir, base=REPO_ROOT)
    train_cfg_path = _resolve_suite_train_config(
        suite_dir=suite_dir,
        train_config_arg=getattr(args, "train_config", None),
        baseline_id=str(args.baseline_id),
    )
    resolved_cfg = ExperimentConfigResolver.resolve_experiment_config(train_cfg_path)
    paths_cfg = dict(resolved_cfg.get("paths", {}))
    ds_cfg = dict(resolved_cfg.get("dataset", {}))
    model_cfg_default = dict(resolved_cfg.get("model", {}))

    cache_root = _resolve_path(args.cache_root, base=REPO_ROOT)
    temporal_dir = cache_root / str(paths_cfg["temporal_layer_rel"])
    ent_rel = paths_cfg.get("entropy_layer_rel")
    entropy_dir = (cache_root / str(ent_rel)) if ent_rel else None
    array_name = str(ds_cfg.get("temporal_array_name", args.temporal_array_name))
    apply_zscore = bool(ds_cfg.get("per_window_zscore_on_raw_256hz", False))

    split_path = _resolve_path(args.split_manifest, base=REPO_ROOT)
    records_json = _resolve_path(args.records_json, base=REPO_ROOT)
    events_csv = _resolve_path(args.events_csv, base=REPO_ROOT)
    eval_yaml = _resolve_path(args.eval_config, base=REPO_ROOT)

    reader = CanonicalSplitReader(
        split_manifest_path=split_path,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
    )
    events = read_seizure_events_csv(events_csv)
    ev_by_id = {str(e.event_id): e for e in events}
    f0 = reader.load_fold(0)
    eval_cfg = _load_eval_cfg(
        eval_yaml,
        protocol_id=f0.protocol_id,
        window_s=reader.window_s,
        step_s=reader.step_s,
        preictal_horizon_s=f0.preictal_horizon_s,
        sph_s=f0.sph_s,
    )

    if str(args.folds).strip().lower() == "all":
        target_folds = list(range(reader.n_folds))
    else:
        target_folds = [int(x.strip()) for x in str(args.folds).split(",") if x.strip()]

    eval_methods = Phase04Evaluator._normalize_methods(
        [m.strip() for m in str(args.methods).split(",") if m.strip()]
    )
    dev_str = str(args.device)
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "cpu"
    dev = torch.device(dev_str)

    fold_clins_by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in eval_methods}
    oof_outer_rows: list[PredictionRow] = []
    oof_outer_scores: list[np.ndarray] = []
    per_fold_parity: list[dict[str, Any]] = []
    global_max_logit_diff = 0.0
    global_max_prob_diff = 0.0
    all_window_ids_exact = True

    for fid in target_folds:
        fold_dir = resolve_trained_fold_dir(
            suite_dir,
            fid,
            seed=int(args.seed),
            protocol_id=f0.protocol_id,
            require_checkpoint=True,
            require_sidecars=True,
        )
        if fold_dir is None:
            raise FileNotFoundError(
                f"Verified trained fold_{fid} checkpoint missing under '{suite_dir}'."
            )
        ckpt_path = fold_dir / "checkpoints" / "best_inner_val.pt"
        verify_checkpoint_integrity(ckpt_path)
        raw_probe = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        extra_meta = dict(raw_probe.get("extra_metadata") or {})
        model_cfg = dict(extra_meta.get("model_cfg") or model_cfg_default)
        use_ent = bool(model_cfg.get("use_entropy", False))

        f_spec = reader.load_fold(fid)
        if str(ds_cfg.get("branch_mode", "")).strip().lower() == BranchMode.BRANCH_B_CAUSAL_STREAMING.value:
            for check_rid in f_spec.outer_test_record_ids[:1]:
                validate_branch_provenance(
                    BranchMode.BRANCH_B_CAUSAL_STREAMING,
                    load_shard_metadata(temporal_dir, check_rid),
                    is_entropy_layer=False,
                )
                if use_ent and entropy_dir is not None:
                    validate_branch_provenance(
                        BranchMode.BRANCH_B_CAUSAL_STREAMING,
                        load_shard_metadata(entropy_dir, check_rid),
                        is_entropy_layer=True,
                    )

        model = build_model_from_config(model_cfg).to(dev)
        load_meta = load_checkpoint_with_mode(
            ckpt_path,
            mode=CheckpointMode.MODEL_LOAD,
            model=model,
            map_location=dev,
            use_best_model_state=True,
        )
        model.eval()
        norm_state = load_meta.get("normalizer_state")
        normalizer = (
            RobustEntropyNormalizer.from_dict(norm_state)
            if (use_ent and isinstance(norm_state, Mapping) and norm_state)
            else None
        )
        ckpt_sha = str(load_meta.get("payload_sha256", ""))
        exp_id = str(resolved_cfg.get("experiment_id", suite_dir.name))
        model_id = str(model_cfg.get("model_id", "unknown"))

        fresh_by_role: dict[str, tuple[PredictionRow, ...]] = {}
        for role_name in ("inner_validation", "calibration", "outer_test"):
            fresh_by_role[role_name] = _forward_role_from_causal_cache(
                model=model,
                normalizer=normalizer,
                use_entropy=use_ent,
                f_spec=f_spec,
                role_name=role_name,
                temporal_dir=temporal_dir,
                entropy_dir=entropy_dir,
                array_name=array_name,
                apply_zscore=apply_zscore,
                model_id=model_id,
                experiment_id=exp_id,
                fold_id=fid,
                seed=int(args.seed),
                checkpoint_sha=ckpt_sha,
                batch_size=int(args.batch_size),
                device=dev,
            )

        # Compare fresh forward vs persisted predictions.npz
        pred_dir = fold_dir / "predictions"
        persisted_bundle = PredictionBundleValidator.validate_directory(
            pred_dir,
            split_fold=f_spec,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode="countdown",
            verify_checksums=True,
            strict=True,
        )
        role_diffs: dict[str, Any] = {}
        for role_name in ("inner_validation", "calibration", "outer_test"):
            f_rows = fresh_by_role[role_name]
            p_rows = persisted_bundle.role_rows(role_name)
            w_exact = [r.window_id for r in f_rows] == [r.window_id for r in p_rows]
            if not w_exact:
                all_window_ids_exact = False
            f_lg = np.asarray([r.raw_logit for r in f_rows], dtype=np.float64)
            p_lg = np.asarray([r.raw_logit for r in p_rows], dtype=np.float64)
            f_pr = np.asarray([r.raw_prediction for r in f_rows], dtype=np.float64)
            p_pr = np.asarray([r.raw_prediction for r in p_rows], dtype=np.float64)
            m_lg = float(np.max(np.abs(f_lg - p_lg))) if len(f_lg) == len(p_lg) and len(f_lg) > 0 else float("inf")
            m_pr = float(np.max(np.abs(f_pr - p_pr))) if len(f_pr) == len(p_pr) and len(f_pr) > 0 else float("inf")
            global_max_logit_diff = max(global_max_logit_diff, m_lg)
            global_max_prob_diff = max(global_max_prob_diff, m_pr)
            role_diffs[role_name] = {
                "n_windows": len(f_rows),
                "exact_window_id_match": w_exact,
                "max_abs_logit_diff": m_lg,
                "max_abs_prob_diff": m_pr,
            }

        # Recompute TemperatureScaling + APT + Strict LTT + Heuristic LTT from scratch
        val_rows = fresh_by_role["inner_validation"]
        cal_rows = fresh_by_role["calibration"]
        outer_rows = fresh_by_role["outer_test"]
        outer_events = [ev_by_id[str(eid)] for eid in f_spec.role_event_ids["outer_test"] if str(eid) in ev_by_id]

        calibrator = build_calibrator(
            eval_cfg.calibration_method,
            min_class_n=eval_cfg.calibration_min_class_n,
            min_calibrated_range=eval_cfg.calibration_min_range,
            t_min=eval_cfg.calibration_t_min,
            t_max=eval_cfg.calibration_t_max,
        )
        calibrator.fit(val_rows, fit_role="inner_validation", sph_mode=eval_cfg.calibration_sph_mode)
        val_scores = calibrator.transform_rows(val_rows)
        cal_scores = calibrator.transform_rows(cal_rows)
        outer_scores = calibrator.transform_rows(outer_rows)
        oof_outer_rows.extend(outer_rows)
        oof_outer_scores.append(outer_scores)

        cal_fit_wids = (
            calibrator.fitted_window_ids
            if calibrator.method in PARAMETRIC_CALIBRATION_METHODS
            else ()
        )
        ref_scores_grid = val_scores if eval_cfg.ltt.grid_mode == "disjoint_reference_quantiles" else None
        ref_wids_grid = (
            [r.window_id for r in val_rows]
            if eval_cfg.ltt.grid_mode == "disjoint_reference_quantiles"
            else ()
        )

        fold_methods_out: dict[str, Any] = {}
        for m in eval_methods:
            if m == "apt":
                sel_res = AdaptivePercentileThresholdSelector(eval_cfg.apt).select(
                    cal_rows, scores=cal_scores, selection_role="calibration"
                )
            elif m == "ltt":
                sel_res = LearnThenTestThresholdSelector(eval_cfg.ltt).select(
                    cal_rows,
                    scores=cal_scores,
                    selection_role="calibration",
                    calibrator_method=calibrator.method,
                    calibrator_fit_window_ids=cal_fit_wids,
                    disjoint_reference_scores=ref_scores_grid,
                    disjoint_reference_window_ids=ref_wids_grid,
                )
            elif m == "ltt_heuristic":
                ltt_heur_cfg = replace(
                    eval_cfg.ltt,
                    allow_heuristic_fallback=True,
                    assume_verified_exchangeable_sampling=False,
                )
                sel_res = LearnThenTestThresholdSelector(ltt_heur_cfg).select(
                    cal_rows,
                    scores=cal_scores,
                    selection_role="calibration",
                    calibrator_method=calibrator.method,
                    calibrator_fit_window_ids=cal_fit_wids,
                    disjoint_reference_scores=ref_scores_grid,
                    disjoint_reference_window_ids=ref_wids_grid,
                )
            else:
                raise ValueError(f"Unsupported evaluation method: {m!r}")

            clin = evaluate_clinical_predictions(
                outer_rows,
                outer_scores,
                events=outer_events,
                alarm_policy_config=sel_res.alarm_policy_config,
                protocol_id=eval_cfg.protocol_id,
                preictal_horizon_s=eval_cfg.preictal_horizon_s,
                sph_s=eval_cfg.sph_s,
                window_ranking_sph_mode=eval_cfg.window_ranking_sph_mode,
                multi_seizure_horizon_policy=eval_cfg.multi_seizure_horizon_policy,
            )
            fold_clins_by_method[m].append(clin)
            thr_v = float(sel_res.selected_score_threshold)
            fold_methods_out[m] = {
                "status": str(sel_res.status),
                "selected_threshold": None if math.isinf(thr_v) else thr_v,
                "tp": int(clin["tp"]),
                "n_events": int(clin["n_events"]),
                "fa_episodes": int(clin["fa_episodes"]),
                "far_per_h": clin["far_per_h"],
                "roc_auc": clin["roc_auc"],
                "average_precision": clin["average_precision"],
                "pr_auc_trapezoidal": clin["pr_auc_trapezoidal"],
            }

        per_fold_parity.append(
            {
                "fold_id": int(fid),
                "fold_dir": str(fold_dir),
                "checkpoint_sha256": ckpt_sha,
                "calibrator": calibrator.to_dict(),
                "prediction_parity_by_role": role_diffs,
                "recomputed_methods": fold_methods_out,
            }
        )

    by_method: dict[str, Any] = {}
    for m in eval_methods:
        by_method[m] = aggregate_fold_evaluations(fold_clins_by_method[m])

    oof_ranking = compute_window_ranking_metrics(
        oof_outer_rows,
        np.concatenate(oof_outer_scores, axis=0) if oof_outer_scores else np.zeros(0, dtype=np.float64),
        sph_mode=eval_cfg.window_ranking_sph_mode,
    )
    apt_agg = by_method["apt"] if "apt" in by_method else by_method[eval_methods[0]]
    apt_pooled = apt_agg["pooled"]
    apt_dist = apt_agg["per_fold_distributions"]
    nine_headline_metrics = {
        "tp": int(apt_pooled["tp"]),
        "n_events": int(apt_pooled["n_events"]),
        "sensitivity": float(apt_pooled["sensitivity"]),
        "fa_episodes": int(apt_pooled["fa_episodes"]),
        "interictal_exposure_hours": float(apt_pooled["interictal_exposure_hours"]),
        "far_per_h": float(apt_pooled["far_per_h"]),
        "mean_fold_roc_auc": float(apt_dist["roc_auc"]["mean"]),
        "mean_fold_ap": float(apt_dist["average_precision"]["mean"]),
        "mean_fold_pr_auc_trapezoidal": float(apt_dist["pr_auc_trapezoidal"]["mean"]),
        "median_warning_time_s": apt_pooled["median_warning_time_s"],
        "min_warning_time_s": apt_pooled["min_warning_time_s"],
    }

    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "verify-trained-headline",
        "trained_suite_dir": str(suite_dir),
        "train_config_path": str(train_cfg_path),
        "target_folds": target_folds,
        "device": dev_str,
        "fresh_vs_persisted_predictions": {
            "all_window_ids_exact": bool(all_window_ids_exact),
            "global_max_abs_logit_diff": float(global_max_logit_diff),
            "global_max_abs_prob_diff": float(global_max_prob_diff),
            "fp32_parity_lt_1e_4": bool(global_max_logit_diff < 1e-4 and global_max_prob_diff < 1e-4),
        },
        "nine_headline_metrics": nine_headline_metrics,
        "pooled_oof_ranking": oof_ranking,
        "by_method": by_method,
        "per_fold": per_fold_parity,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"p06_1_verify_trained_headline_{suite_dir.name}.json"
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


# ==============================================================================
# ACTION 8: COMPARE-CACHE-VS-STREAMING (SECTION 2 — 13-CHECKPOINT PATH A vs B)
# ==============================================================================
def _score_path_b_episodes_posthoc(
    *,
    decisions: Sequence[Any],
    episodes: Sequence[Mapping[str, Any]],
    outer_events: Sequence[SeizureEvent],
    window_class_by_time: Mapping[float, tuple[str, str | None]],
    preictal_horizon_s: float,
    sph_s: float,
    step_s: float,
    protocol_id: str,
) -> dict[str, Any]:
    """Score Path B's true no-oracle emitted episodes strictly post-hoc against SeizureEvent ground truth."""
    tol_s = 1e-3
    ordered_evs = sorted(outer_events, key=lambda e: float(e.patient_onset_s or e.file_onset_s))
    tp_by_ev: dict[str, list[Mapping[str, Any]]] = {str(e.event_id): [] for e in ordered_evs}
    late_by_ev: dict[str, list[Mapping[str, Any]]] = {str(e.event_id): [] for e in ordered_evs}
    fa_eps: list[Mapping[str, Any]] = []

    for ep in episodes:
        t_on = float(ep["onset_decision_time"])
        rid_on = str(ep.get("onset_record_id", ""))
        matched_tp = False
        matched_late = False
        for ev in ordered_evs:
            if str(protocol_id).upper() == "A0" and rid_on != str(ev.record_id):
                continue
            t_sz = float(ev.patient_onset_s if ev.patient_onset_s is not None else ev.file_onset_s)
            pre_s = t_sz - float(preictal_horizon_s)
            sph_start = t_sz - float(sph_s)
            if (pre_s - tol_s) <= t_on <= (sph_start + tol_s):
                tp_by_ev[str(ev.event_id)].append(ep)
                matched_tp = True
                break
            if (sph_start + tol_s) < t_on <= (t_sz + tol_s):
                late_by_ev[str(ev.event_id)].append(ep)
                matched_late = True
                break
        if not matched_tp and not matched_late:
            # Count FA strictly when onset falls on a post-hoc interictal window outside all seizure horizons
            w_meta = window_class_by_time.get(round(t_on, 3))
            lbl_cls = w_meta[0] if w_meta is not None else LabelClass.INTERICTAL.value
            if lbl_cls == LabelClass.INTERICTAL.value:
                fa_eps.append(ep)

    tp = 0
    fn_late = 0
    fn_miss = 0
    warn_times: list[float] = []
    ledger: list[dict[str, Any]] = []
    for ev in ordered_evs:
        eid = str(ev.event_id)
        t_sz = float(ev.patient_onset_s if ev.patient_onset_s is not None else ev.file_onset_s)
        if tp_by_ev[eid]:
            first_ep = sorted(tp_by_ev[eid], key=lambda x: float(x["onset_decision_time"]))[0]
            wt = float(t_sz - float(first_ep["onset_decision_time"]))
            tp += 1
            warn_times.append(wt)
            ledger.append(
                {
                    "event_id": eid,
                    "record_id": str(ev.record_id),
                    "outcome": "TP",
                    "warning_time_s": wt,
                    "first_valid_alarm_onset_s": float(first_ep["onset_decision_time"]),
                }
            )
        elif late_by_ev[eid]:
            fn_late += 1
            ledger.append({"event_id": eid, "record_id": str(ev.record_id), "outcome": "FN_LATE", "warning_time_s": None})
        else:
            fn_miss += 1
            ledger.append({"event_id": eid, "record_id": str(ev.record_id), "outcome": "FN_MISS", "warning_time_s": None})

    n_inter = 0
    n_inter_alarm = 0
    for d in decisions:
        w_meta = window_class_by_time.get(round(float(d.decision_time_s), 3))
        if w_meta is not None and w_meta[0] == LabelClass.INTERICTAL.value:
            n_inter += 1
            if int(d.alarm_active) == 1:
                n_inter_alarm += 1

    inter_h = float(n_inter) * float(step_s) / 3600.0
    far_per_h = float(len(fa_eps)) / inter_h if inter_h > 0.0 else float("nan")
    tiw_inter = float(n_inter_alarm) / float(n_inter) if n_inter > 0 else float("nan")
    return {
        "tp": int(tp),
        "fn_late": int(fn_late),
        "fn_miss": int(fn_miss),
        "n_events": len(ordered_evs),
        "sensitivity": float(tp) / float(len(ordered_evs)) if ordered_evs else float("nan"),
        "fa_episodes": len(fa_eps),
        "interictal_exposure_hours": inter_h,
        "far_per_h": far_per_h,
        "tiw_interictal": tiw_inter,
        "warning_times_s": warn_times,
        "median_warning_time_s": float(np.median(warn_times)) if warn_times else float("nan"),
        "min_warning_time_s": float(np.min(warn_times)) if warn_times else float("nan"),
        "event_ledger": ledger,
        "n_alarm_episodes_total": len(episodes),
        "n_decisions_total_including_ictal_postictal": len(decisions),
    }


def action_compare_cache_vs_streaming(args: argparse.Namespace) -> dict[str, Any]:
    """Audit Path A (cached causal) vs Path B (raw EDF no-oracle streaming) across all 13 checkpoints (`Section 2`)."""
    if not getattr(args, "trained_suite_dir", None) and not getattr(args, "trained_fold_dir", None):
        raise ValueError(
            "--action compare-cache-vs-streaming requires --trained-suite-dir or --trained-fold-dir."
        )
    suite_or_fold = _resolve_path(
        args.trained_suite_dir or args.trained_fold_dir, base=REPO_ROOT
    )
    train_cfg_path = _resolve_suite_train_config(
        suite_dir=suite_or_fold,
        train_config_arg=getattr(args, "train_config", None),
        baseline_id=str(args.baseline_id),
    )
    resolved_cfg = ExperimentConfigResolver.resolve_experiment_config(train_cfg_path)
    paths_cfg = dict(resolved_cfg.get("paths", {}))
    ds_cfg = dict(resolved_cfg.get("dataset", {}))

    cache_root = _resolve_path(args.cache_root, base=REPO_ROOT)
    temporal_dir = cache_root / str(paths_cfg["temporal_layer_rel"])
    ent_rel = paths_cfg.get("entropy_layer_rel")
    entropy_dir = (cache_root / str(ent_rel)) if ent_rel else None
    array_name = str(ds_cfg.get("temporal_array_name", args.temporal_array_name))
    apply_zscore = bool(ds_cfg.get("per_window_zscore_on_raw_256hz", False))

    split_path = _resolve_path(args.split_manifest, base=REPO_ROOT)
    records_json = _resolve_path(args.records_json, base=REPO_ROOT)
    events_csv = _resolve_path(args.events_csv, base=REPO_ROOT)
    eval_yaml = _resolve_path(args.eval_config, base=REPO_ROOT)
    edf_dir = (
        _resolve_path(args.edf_dir, base=REPO_ROOT)
        if getattr(args, "edf_dir", None)
        else _resolve_path(paths_cfg.get("raw_data_dir", "EEG dataset"), base=REPO_ROOT)
    )
    layer1_dir = cache_root / "shared_raw" / str(args.patient_id)
    allow_l1_fallback = bool(getattr(args, "allow_layer1_raw_fallback", False))

    records = read_records_json(records_json)
    events = read_seizure_events_csv(events_csv)
    ev_by_id = {str(e.event_id): e for e in events}
    rec_by_id = {str(r.record_id): r for r in records}
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    trec_by_id = {str(tr.record_id): tr for tr in timeline.records}

    ch_map_spec: ChannelMappingSpec | None = None
    for ch_map_cand in (
        REPO_ROOT / "data_manifests" / f"{args.patient_id}_channel_spec.json",
        REPO_ROOT / "data_manifests" / f"{args.patient_id}_channel_mapping.json",
        REPO_ROOT / "artifacts" / "phase01" / f"{args.patient_id}_channel_spec.json",
    ):
        if ch_map_cand.is_file():
            ch_map_spec = read_channel_spec_json(ch_map_cand)
            break

    reader = CanonicalSplitReader(
        split_manifest_path=split_path,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
    )
    f0 = reader.load_fold(0)
    eval_cfg = _load_eval_cfg(
        eval_yaml,
        protocol_id=f0.protocol_id,
        window_s=reader.window_s,
        step_s=reader.step_s,
        preictal_horizon_s=f0.preictal_horizon_s,
        sph_s=f0.sph_s,
    )
    if getattr(args, "trained_fold_dir", None):
        target_folds = [int(getattr(args, "fold_id", 0))]
    elif str(args.folds).strip().lower() == "all":
        target_folds = list(range(reader.n_folds))
    else:
        target_folds = [int(x.strip()) for x in str(args.folds).split(",") if x.strip()]

    dev_str = str(args.device)
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "cpu"
    dev = torch.device(dev_str)
    thr_method = str(getattr(args, "threshold_method", "apt")).strip().lower()

    path_a_fold_clins: list[dict[str, Any]] = []
    path_b_fold_clins: list[dict[str, Any]] = []
    per_fold_reports: list[dict[str, Any]] = []
    demo_png_meta: dict[str, Any] | None = None
    out_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fid in target_folds:
        fold_dir = (
            _resolve_path(args.trained_fold_dir, base=REPO_ROOT)
            if getattr(args, "trained_fold_dir", None)
            else resolve_trained_fold_dir(
                suite_or_fold,
                fid,
                seed=int(args.seed),
                protocol_id=f0.protocol_id,
                require_checkpoint=True,
                require_sidecars=True,
            )
        )
        if fold_dir is None:
            raise FileNotFoundError(f"Trained fold_{fid} not found under '{suite_or_fold}'.")

        f_spec = reader.load_fold(fid)
        outer_events = [ev_by_id[str(eid)] for eid in f_spec.role_event_ids["outer_test"] if str(eid) in ev_by_id]

        # Build trained streaming engine fail-closed via from_trained_fold(...)
        engine, trained_prov = CausalStreamingEngine.from_trained_fold(
            fold_dir,
            train_config_path=train_cfg_path,
            eval_config_path=eval_yaml,
            split_manifest_path=split_path,
            cache_root=cache_root,
            threshold_method=thr_method,
            device=dev_str,
        )

        # ── PATH A: Cached causal shards -> model -> calibrator -> APT DecoupledAlarmPolicy ──
        path_a_tensors: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        outer_rows_a = _forward_role_from_causal_cache(
            model=engine.model,
            normalizer=engine.entropy_normalizer,
            use_entropy=bool(engine.config.use_entropy),
            f_spec=f_spec,
            role_name="outer_test",
            temporal_dir=temporal_dir,
            entropy_dir=entropy_dir,
            array_name=array_name,
            apply_zscore=apply_zscore,
            model_id=str(trained_prov.get("model_id", "unknown")),
            experiment_id=str(resolved_cfg.get("experiment_id", suite_or_fold.name)),
            fold_id=fid,
            seed=int(args.seed),
            checkpoint_sha=str(trained_prov.get("checkpoint_sha256", "")),
            batch_size=int(args.batch_size),
            device=dev,
            capture_tensors=path_a_tensors,
        )
        outer_scores_a = engine.calibrator.transform_rows(outer_rows_a)
        pol_cfg_a = engine.config.alarm_policy
        pol_out_a = DecoupledAlarmPolicy(pol_cfg_a).apply_to_rows(outer_rows_a, scores=outer_scores_a)
        clin_a = evaluate_clinical_predictions(
            outer_rows_a,
            outer_scores_a,
            events=outer_events,
            alarm_policy_config=pol_cfg_a,
            protocol_id=eval_cfg.protocol_id,
            preictal_horizon_s=eval_cfg.preictal_horizon_s,
            sph_s=eval_cfg.sph_s,
            window_ranking_sph_mode=eval_cfg.window_ranking_sph_mode,
            multi_seizure_horizon_policy=eval_cfg.multi_seizure_horizon_policy,
        )
        path_a_fold_clins.append(clin_a)

        # ── PATH B: Raw chronological EDF replay (ZERO oracle fields, uninterrupted ictal/postictal) ──
        captured_b_tensors: list[tuple[np.ndarray, np.ndarray | None]] = []

        def _capture_pre_hook(_mod: torch.nn.Module, inp: tuple[Any, ...]) -> None:
            xt_in = inp[0].detach().cpu().numpy()[0].copy()
            xe_in = inp[1].detach().cpu().numpy()[0].copy() if (len(inp) > 1 and inp[1] is not None) else None
            captured_b_tensors.append((xt_in, xe_in))

        hook_handle = engine.model.register_forward_pre_hook(_capture_pre_hook)
        outer_rids = sorted(
            list(f_spec.outer_test_record_ids),
            key=lambda rid: float(trec_by_id[rid].patient_start_s),
        )
        raw_source_used = "raw_edf_mne"
        decs_b: list[Any] = []
        demo_eeg_uv: np.ndarray | None = None
        demo_eeg_times: np.ndarray | None = None
        demo_ch_names: tuple[str, ...] = ()

        try:
            for rid in outer_rids:
                rec_m = rec_by_id[rid]
                trec = trec_by_id[rid]
                edf_cand = edf_dir / rec_m.relative_path
                if not edf_cand.is_file():
                    edf_cand = edf_dir / rec_m.filename

                if edf_cand.is_file():
                    raw = mne.io.read_raw_edf(str(edf_cand), preload=True, verbose="ERROR")
                    raw_volts = raw.get_data()
                    raw_ch = tuple(str(c) for c in raw.ch_names)
                    if ch_map_spec is not None:
                        mapped_uv, canon_ch = apply_channel_mapping(
                            raw_volts,
                            raw_ch,
                            ch_map_spec,
                            sfreq=float(raw.info["sfreq"]),
                            strict_sfreq=True,
                            scale_from_volts=True,
                        )
                        sig_uv = np.asarray(mapped_uv, dtype=np.float64)
                        ch_names = tuple(canon_ch)
                    else:
                        sig_uv = np.asarray(raw_volts[: engine.config.n_channels], dtype=np.float64) * 1e6
                        ch_names = raw_ch[: sig_uv.shape[0]]
                    sfreq_rec = float(raw.info["sfreq"])
                elif allow_l1_fallback and (layer1_dir / f"{rid}.meta.json").is_file():
                    raw_source_used = "layer1_shared_raw_fallback"
                    meta_l1 = load_shard_metadata(layer1_dir, rid)
                    arr_keys = list(meta_l1.arrays.keys())
                    ak = "eeg" if "eeg" in arr_keys else arr_keys[0]
                    sig_uv = np.asarray(open_verified_shard_array(layer1_dir, rid, ak), dtype=np.float64)
                    l1_extra = meta_l1.extra if isinstance(meta_l1.extra, Mapping) else {}
                    ch_names = tuple(
                        l1_extra.get(
                            "canonical_channels", [f"CH{c:02d}" for c in range(sig_uv.shape[0])]
                        )
                    )
                    sfreq_rec = float(l1_extra.get("sfreq_hz", 256.0))
                else:
                    raise FileNotFoundError(
                        f"Raw EDF '{edf_cand}' not found for outer_test record '{rid}'. "
                        "Pass --edf-dir pointing to raw .edf files (or --allow-layer1-raw-fallback in synthetic CI)."
                    )

                if demo_eeg_uv is None:
                    demo_eeg_uv = sig_uv
                    demo_eeg_times = float(trec.patient_start_s) + np.arange(sig_uv.shape[1], dtype=np.float64) / sfreq_rec
                    demo_ch_names = ch_names

                chunk_n = max(1, int(round(float(args.chunk_s) * sfreq_rec)))
                for s0 in range(0, sig_uv.shape[1], chunk_n):
                    sub = sig_uv[:, s0 : s0 + chunk_n]
                    pkt = RawEEGStreamPacket(
                        record_id=rid,
                        ch_names=ch_names,
                        sfreq_hz=sfreq_rec,
                        start_sample=s0,
                        samples_uv_or_volts=sub,
                        physical_start_time_s=float(trec.patient_start_s) + float(s0) / sfreq_rec,
                        is_volts=False,
                        segment_id=str(trec.segment_id),
                    )
                    decs_b.extend(engine.process_packet(pkt))
            eps_b = engine.finalize_stream()
        finally:
            hook_handle.remove()

        # ── Build Post-Hoc Window Mapping (NEVER used during Path B replay!) ──
        all_outer_samples = f_spec.samples_for_role("outer_test", sph_mode="countdown", include_excluded=True)
        win_class_by_time: dict[float, tuple[str, str | None]] = {
            round(float(s.patient_end_time), 3): (str(s.label_class), s.event_id) for s in all_outer_samples
        }
        clin_b = _score_path_b_episodes_posthoc(
            decisions=decs_b,
            episodes=eps_b,
            outer_events=outer_events,
            window_class_by_time=win_class_by_time,
            preictal_horizon_s=eval_cfg.preictal_horizon_s,
            sph_s=eval_cfg.sph_s,
            step_s=eval_cfg.step_s,
            protocol_id=eval_cfg.protocol_id,
        )
        path_b_fold_clins.append(clin_b)

        # ── Align Path A vs Path B windows on decision_time_s & audit ALL 13 checkpoints ──
        b_by_time: dict[float, tuple[int, Any]] = {
            round(float(d.decision_time_s), 3): (idx, d) for idx, d in enumerate(decs_b)
        }
        a_times = {round(float(r.window_end_decision_time), 3): idx for idx, r in enumerate(outer_rows_a)}
        b_times_set = set(b_by_time.keys())
        a_times_set = set(a_times.keys())
        matched_times = sorted(a_times_set & b_times_set)
        b_only_times = sorted(b_times_set - a_times_set)
        a_only_times = sorted(a_times_set - b_times_set)

        # Separate strictly uninterrupted pre-seizure/interictal windows (before first ictal excision)
        first_ictal_t = min(
            (float(e.patient_onset_s or e.file_onset_s) for e in outer_events),
            default=float("inf"),
        )
        pre_ictal_matched = [t for t in matched_times if t < first_ictal_t - 1e-3]
        post_ictal_matched = [t for t in matched_times if t >= first_ictal_t - 1e-3]

        def _window_diffs(time_subset: Sequence[float]) -> dict[str, Any]:
            if not time_subset:
                return {
                    "n_windows": 0,
                    "max_abs_time_diff_s": 0.0,
                    "max_abs_temporal_diff": 0.0,
                    "max_abs_entropy_diff": 0.0,
                    "max_abs_logit_diff": 0.0,
                    "max_abs_score_diff": 0.0,
                    "max_abs_fp_diff": 0.0,
                }
            t_diffs: list[float] = []
            temp_diffs: list[float] = []
            ent_diffs: list[float] = []
            lg_diffs: list[float] = []
            sc_diffs: list[float] = []
            fp_diffs: list[float] = []
            for tk in time_subset:
                ai = a_times[tk]
                bi, db = b_by_time[tk]
                ra = outer_rows_a[ai]
                t_diffs.append(abs(float(ra.window_end_decision_time) - float(db.decision_time_s)))
                lg_diffs.append(abs(float(ra.raw_logit) - float(db.raw_logit)))
                sc_diffs.append(abs(float(outer_scores_a[ai]) - float(db.calibrated_score)))
                fp_diffs.append(abs(float(pol_out_a.firing_power[ai]) - float(db.firing_power)))
                xt_a, xe_a = path_a_tensors[str(ra.window_id)]
                xt_b, xe_b = captured_b_tensors[bi]
                if xt_a.shape == xt_b.shape:
                    temp_diffs.append(float(np.max(np.abs(xt_a.astype(np.float64) - xt_b.astype(np.float64)))))
                if xe_a is not None and xe_b is not None and xe_a.shape == xe_b.shape:
                    ent_diffs.append(float(np.max(np.abs(xe_a.astype(np.float64) - xe_b.astype(np.float64)))))
            return {
                "n_windows": len(time_subset),
                "max_abs_time_diff_s": max(t_diffs, default=0.0),
                "max_abs_temporal_diff": max(temp_diffs, default=0.0),
                "max_abs_entropy_diff": max(ent_diffs, default=0.0),
                "max_abs_logit_diff": max(lg_diffs, default=0.0),
                "max_abs_score_diff": max(sc_diffs, default=0.0),
                "max_abs_fp_diff": max(fp_diffs, default=0.0),
            }

        pre_diffs = _window_diffs(pre_ictal_matched)
        post_diffs = _window_diffs(post_ictal_matched)
        all_diffs = _window_diffs(matched_times)

        # Cache metadata for checkpoints 3 & 4
        sample_cache_meta = load_shard_metadata(temporal_dir, outer_rids[0]) if outer_rids else None
        cache_extra = (
            sample_cache_meta.extra
            if (sample_cache_meta is not None and isinstance(sample_cache_meta.extra, Mapping))
            else {}
        )
        a_onsets = [round(float(ep.onset_decision_time), 3) for ep in pol_out_a.episodes]
        b_onsets = [round(float(ep["onset_decision_time"]), 3) for ep in eps_b]
        matched_onsets = sorted(set(a_onsets) & set(b_onsets))

        stft_info: dict[str, Any] = {"model_id": str(trained_prov.get("model_id", "unknown"))}
        if hasattr(engine.model, "config"):
            mc = engine.model.config
            for attr in ("temporal_sfreq_hz", "stft_pad_mode", "stft_n_fft_128hz", "stft_hop_128hz", "causal_padding", "use_entropy"):
                if hasattr(mc, attr):
                    stft_info[attr] = getattr(mc, attr)

        checkpoints_13 = {
            "01_exact_window_ids": {
                "path_a_n_windows_excised_ictal_postictal": len(outer_rows_a),
                "path_b_n_windows_uninterrupted_no_oracle": len(decs_b),
                "n_matched_eligible_windows": len(matched_times),
                "n_path_b_only_ictal_postictal_windows": len(b_only_times),
                "n_path_a_only_windows": len(a_only_times),
                "eligible_window_coverage_exact": len(a_only_times) == 0,
            },
            "02_decision_timestamps": {
                "max_abs_decision_time_diff_s": all_diffs["max_abs_time_diff_s"],
            },
            "03_filter_coefficients_and_zi_init": {
                "cache_filter_family": cache_extra.get("filter_family", ds_cfg.get("filter_family")),
                "cache_filter_coefficients_sha256": cache_extra.get("filter_coefficients_sha256"),
                "engine_filter_family": engine.config.filter_family,
                "engine_filter_init_mode": engine.config.filter_init_mode,
                "engine_use_canonical_cache_dsp": getattr(engine.config, "use_canonical_cache_dsp", True),
            },
            "04_resampling_phase": {
                "cache_resampling_semantics": ds_cfg.get("resampling_semantics"),
                "engine_representation_mode": engine.config.representation_mode,
                "engine_effective_sfreq_hz": engine.config.effective_model_sfreq_hz,
            },
            "05_temporal_tensors": {
                "pre_ictal_uninterrupted_max_abs_diff": pre_diffs["max_abs_temporal_diff"],
                "post_ictal_matched_max_abs_diff": post_diffs["max_abs_temporal_diff"],
                "all_matched_max_abs_diff": all_diffs["max_abs_temporal_diff"],
                "fp32_parity_lt_1e_5_uninterrupted": bool(pre_diffs["max_abs_temporal_diff"] < 1e-5),
            },
            "06_ewma_normalization": {
                "cache_normalization_semantics": ds_cfg.get("normalization_semantics"),
                "engine_normalization_mode": engine.config.normalization_mode,
                "engine_ewma_tau_s": getattr(engine.config, "ewma_tau_s", None),
                "engine_ewma_clip_z": getattr(engine.config, "ewma_clip_z", None),
                "engine_ewma_min_warmup_samples": getattr(engine.config, "ewma_min_warmup_samples", None),
            },
            "07_entropy_features": {
                "use_entropy": bool(engine.config.use_entropy),
                "zero_entropy_bypass_verified": (not bool(engine.config.use_entropy)),
                "matched_max_abs_entropy_diff": all_diffs["max_abs_entropy_diff"],
            },
            "08_stft_geometry_and_padding": stft_info,
            "09_raw_logits": {
                "pre_ictal_uninterrupted_max_abs_diff": pre_diffs["max_abs_logit_diff"],
                "post_ictal_matched_max_abs_diff": post_diffs["max_abs_logit_diff"],
                "all_matched_max_abs_diff": all_diffs["max_abs_logit_diff"],
            },
            "10_calibrated_scores": {
                "calibrator": engine.calibrator.to_dict(),
                "pre_ictal_uninterrupted_max_abs_diff": pre_diffs["max_abs_score_diff"],
                "post_ictal_matched_max_abs_diff": post_diffs["max_abs_score_diff"],
                "all_matched_max_abs_diff": all_diffs["max_abs_score_diff"],
            },
            "11_firing_power": {
                "pre_ictal_uninterrupted_max_abs_diff": pre_diffs["max_abs_fp_diff"],
                "post_ictal_matched_max_abs_diff": post_diffs["max_abs_fp_diff"],
                "semantic_difference_note": (
                    "Path B traverses ictal/postictal intervals continuously without oracle excision, "
                    "whereas Path A excises ictal/postictal rows before DecoupledAlarmPolicy (>7.5s gap reset)."
                ),
            },
            "12_alarm_onsets": {
                "path_a_onsets_s": a_onsets,
                "path_b_onsets_s": b_onsets,
                "matched_onsets_s": matched_onsets,
                "path_a_only_onsets_s": sorted(set(a_onsets) - set(b_onsets)),
                "path_b_only_onsets_s": sorted(set(b_onsets) - set(a_onsets)),
            },
            "13_event_level_metrics": {
                "path_a_cached": {
                    "tp": clin_a["tp"],
                    "n_events": clin_a["n_events"],
                    "fa_episodes": clin_a["fa_episodes"],
                    "far_per_h": clin_a["far_per_h"],
                    "tiw_interictal": clin_a["tiw_interictal"],
                    "event_ledger": clin_a["event_ledger"],
                },
                "path_b_no_oracle_streaming": clin_b,
            },
        }

        if args.render_demo_png and demo_png_meta is None and decs_b and demo_eeg_uv is not None:
            demo_png_meta = render_streaming_replay_demo(
                output_path=out_dir / f"demo_trained_cache_vs_streaming_fold{fid}.png",
                decisions=[d.to_dict() for d in decs_b],
                eeg_excerpt_uv=demo_eeg_uv,
                eeg_excerpt_times_s=demo_eeg_times,
                eeg_channel_names=demo_ch_names,
                retrospective_seizure_events=outer_events,
                preictal_horizon_s=eval_cfg.preictal_horizon_s,
                sph_s=eval_cfg.sph_s,
                title=f"[RETROSPECTIVE TRAINED-MODEL REPLAY — NO ORACLE] Fold {fid} ({str(args.baseline_id).upper()})",
            )

        per_fold_reports.append(
            {
                "fold_id": int(fid),
                "fold_dir": str(fold_dir),
                "raw_source_used": raw_source_used,
                "trained_provenance": trained_prov,
                "checkpoints_1_to_13": checkpoints_13,
            }
        )

    agg_a = aggregate_fold_evaluations(path_a_fold_clins)
    total_tp_b = sum(int(c["tp"]) for c in path_b_fold_clins)
    total_ev_b = sum(int(c["n_events"]) for c in path_b_fold_clins)
    total_fa_b = sum(int(c["fa_episodes"]) for c in path_b_fold_clins)
    total_ih_b = sum(float(c["interictal_exposure_hours"]) for c in path_b_fold_clins)
    all_wt_b = [float(w) for c in path_b_fold_clins for w in c.get("warning_times_s", []) if math.isfinite(float(w))]

    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "compare-cache-vs-streaming",
        "baseline_id": str(args.baseline_id).upper(),
        "trained_suite_or_fold_dir": str(suite_or_fold),
        "train_config_path": str(train_cfg_path),
        "target_folds": target_folds,
        "threshold_adjusted_for_test": False,
        "path_a_pooled_cached": agg_a["pooled"],
        "path_b_pooled_no_oracle_streaming": {
            "tp": total_tp_b,
            "n_events": total_ev_b,
            "sensitivity": float(total_tp_b) / float(total_ev_b) if total_ev_b > 0 else float("nan"),
            "fa_episodes": total_fa_b,
            "interictal_exposure_hours": total_ih_b,
            "far_per_h": float(total_fa_b) / total_ih_b if total_ih_b > 0.0 else float("nan"),
            "median_warning_time_s": float(np.median(all_wt_b)) if all_wt_b else float("nan"),
            "min_warning_time_s": float(np.min(all_wt_b)) if all_wt_b else float("nan"),
        },
        "semantic_difference_taxonomy": {
            "fp32_numerical_tolerance_target": "< 1e-5 on uninterrupted pre-seizure/interictal windows",
            "no_oracle_ictal_postictal_semantics": (
                "Path B continuously filters and scores ictal/postictal windows without oracle excision, "
                "whereas Path A excises ictal/postictal windows before DecoupledAlarmPolicy triggers a >7.5s gap reset."
            ),
            "b3_three_factor_dsp_note": (
                "B3 differs from ABL3 on 3 DSP factors (Layer-2 causal SOS, 5-band causal SOS, and causal Hamming-41 polyphase 2x)."
            ),
        },
        "demo_png": demo_png_meta,
        "per_fold": per_fold_reports,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = out_dir / f"p06_1_cache_vs_streaming_parity_{suite_or_fold.name}.json"
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 06 / 06.1 Branch B Causal Real-Time Streaming Unified CLI"
    )
    parser.add_argument(
        "--action",
        type=str,
        required=True,
        choices=(
            "build-cache",
            "verify-perturbation",
            "zero-shot-a-to-b",
            "train-eval-b",
            "walk-forward-chrono",
            "benchmark-streaming",
            "verify-trained-headline",
            "compare-cache-vs-streaming",
        ),
    )
    parser.add_argument("--patient-id", type=str, default="chb01")
    parser.add_argument("--cache-root", type=Path, default=REPO_ROOT / "cache")
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=REPO_ROOT / "artifacts" / "phase01" / "chb01_split_manifest_A1.json",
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
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts" / "phase06")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default="42,123,2026")
    parser.add_argument("--folds", type=str, default="all")
    parser.add_argument("--methods", type=str, default="apt,ltt,ltt_heuristic")
    parser.add_argument("--device", type=str, default="cpu")

    # build-cache args
    parser.add_argument("--filter-family", type=str, default="scipy_sosfilt_iir_butter4_notch_v1")
    parser.add_argument("--continuity-mode", type=str, default="split_isolated_physical_continuity")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--build-entropy", action="store_true", default=True)
    parser.add_argument("--no-build-entropy", dest="build_entropy", action="store_false")
    parser.add_argument("--build-multiband", action="store_true", default=True)
    parser.add_argument("--build-broadband-128hz", action="store_true", default=True)

    # verify-perturbation, benchmark-streaming, verify-trained-headline & compare-cache-vs-streaming args
    parser.add_argument("--edf-path", type=Path, default=None)
    parser.add_argument("--edf-dir", type=Path, default=None)
    parser.add_argument("--allow-layer1-raw-fallback", action="store_true", default=False)
    parser.add_argument("--n-channels", type=int, default=22)
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--cutoff-s", type=float, default=30.0)
    parser.add_argument("--chunk-s", type=float, default=1.0)
    parser.add_argument("--benchmark-baselines", type=str, default="B3,B2,B1")
    parser.add_argument(
        "--streaming-weight-mode",
        type=str,
        default="engineering_random_init",
        choices=("engineering_random_init", "trained_checkpoint"),
    )
    parser.add_argument("--trained-fold-dir", type=Path, default=None)
    parser.add_argument("--trained-suite-dir", type=Path, default=None)
    parser.add_argument("--fold-id", type=int, default=0)
    parser.add_argument("--threshold-method", type=str, default="apt")
    parser.add_argument("--threshold-mode", type=str, default="frozen_apt", choices=("frozen_apt", "past_only_adaptive"))
    parser.add_argument("--run-wall-clock-paced", action="store_true", default=False)
    parser.add_argument("--pacing-speedup-factor", type=float, default=20.0)
    parser.add_argument("--paced-max-packets", type=int, default=15)
    parser.add_argument("--render-demo-png", action="store_true", default=False)

    # zero-shot-a-to-b args
    parser.add_argument("--branch-a-exp-dir", type=Path, default=None)
    parser.add_argument("--branch-b-temporal-dir", type=Path, default=None)
    parser.add_argument("--branch-b-entropy-dir", type=Path, default=None)
    parser.add_argument("--temporal-array-name", type=str, default="X_multiband")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--per-window-zscore", dest="per_window_zscore", action="store_true", default=True)
    parser.add_argument("--no-per-window-zscore", dest="per_window_zscore", action="store_false")

    # train-eval-b & walk-forward-chrono args
    parser.add_argument(
        "--baseline-id",
        type=str,
        default="B3",
        choices=("B1", "B2", "B2_S2", "B3", "B3_S2"),
    )
    parser.add_argument("--train-config", type=Path, default=None)
    parser.add_argument("--experiment-prefix", type=str, default="phase06_b3_tcn")
    parser.add_argument("--durable-sync-dir", type=Path, default=None)
    parser.add_argument("--max-runtime-seconds", type=int, default=None)
    parser.add_argument("--in-process", action="store_true", default=False)
    parser.add_argument("--preload-to-ram", dest="preload_records_to_ram", action="store_true", default=True)
    parser.add_argument("--no-preload-to-ram", dest="preload_records_to_ram", action="store_false")
    parser.add_argument("--step-telemetry", dest="step_telemetry", action="store_true", default=False)
    parser.add_argument("--no-step-telemetry", dest="step_telemetry", action="store_false")
    parser.add_argument("--strict-env", dest="strict_env", action="store_true", default=True)
    parser.add_argument("--no-strict-env", dest="strict_env", action="store_false")
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--execute-suite", action="store_true", default=False)
    parser.add_argument("--preictal-horizon-s", type=float, default=1800.0)
    parser.add_argument("--sph-s", type=float, default=60.0)
    parser.add_argument("--post-ictal-s", type=float, default=120.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dispatch = {
        "build-cache": action_build_cache,
        "verify-perturbation": action_verify_perturbation,
        "zero-shot-a-to-b": action_zero_shot_a_to_b,
        "train-eval-b": action_train_eval_b,
        "walk-forward-chrono": action_walk_forward_chrono,
        "benchmark-streaming": action_benchmark_streaming,
        "verify-trained-headline": action_verify_trained_headline,
        "compare-cache-vs-streaming": action_compare_cache_vs_streaming,
    }
    receipt = dispatch[args.action](args)
    print(json.dumps(sanitize_json_value(receipt), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
