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

from src.data.manifest import read_records_json, read_seizure_events_csv
from src.data.schema import LabelClass, RecordMetadata, SeizureEvent
from src.data.timeline import build_patient_timeline
from src.evaluation.alarm_policy import AlarmPolicyConfig
from src.evaluation.apt import APTConfig, AdaptivePercentileThresholdSelector
from src.evaluation.calibration import build_calibrator
from src.evaluation.evaluator import Phase04EvaluationConfig
from src.evaluation.ltt import LTTConfig
from src.evaluation.metrics import (
    aggregate_fold_evaluations,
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
from src.training.datasets import RobustEntropyNormalizer
from src.training.split_reader import CanonicalSplitReader

PHASE06_CLI_SCHEMA_VERSION: str = "6.0.0"

PHASE06_BASELINE_CONFIGS: dict[str, Path] = {
    "B1": REPO_ROOT / "configs" / "phase06_b1_eeg_vit_broadband_256hz_a1.yaml",
    "B2": REPO_ROOT / "configs" / "phase06_b2_eeg_vit_broadband_128hz_a1.yaml",
    "B3": REPO_ROOT / "configs" / "phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml",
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
            min_interictal_samples=int(apt_y.get("min_interictal_samples", 100)),
            tie_policy=str(apt_y.get("tie_policy", "conservative_strict_gt")),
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
            pvalue_mode=str(ltt_y.get("pvalue_mode", "hb")),
            observation_unit=str(ltt_y.get("observation_unit", "disjoint_blocks")),
            block_duration_s=float(ltt_y.get("block_duration_s", 600.0)),
            step_s=float(step_s),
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

    dev = torch.device(str(args.device))
    fold_clins: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []
    array_name = str(args.temporal_array_name)

    for fid in range(reader.n_folds):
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

        temp_cache: dict[str, np.ndarray] = {}
        ent_cache: dict[str, np.ndarray] = {}

        def _predict_role(role_name: str) -> tuple[PredictionRow, ...]:
            samples = f_spec.samples_for_role(role_name, sph_mode="countdown")
            rows_out: list[PredictionRow] = []
            bsz = int(args.batch_size)
            with torch.inference_mode():
                for start in range(0, len(samples), bsz):
                    batch = samples[start : start + bsz]
                    xt_list: list[np.ndarray] = []
                    xe_list: list[np.ndarray] = []
                    for s in batch:
                        rid = str(s.record_id)
                        if rid not in temp_cache:
                            arr_t = open_verified_shard_array(temporal_dir, rid, array_name)
                            temp_cache[rid] = np.asarray(arr_t, dtype=np.float32)
                        arr_rec = temp_cache[rid]
                        if arr_rec.ndim == 2:
                            # Continuous [C, N] shard -> slice [start_sample:end_sample] & per-window z-score
                            sl = arr_rec[:, int(s.start_sample) : int(s.end_sample)].astype(np.float64)
                            mu = np.mean(sl, axis=-1, keepdims=True)
                            sd = np.std(sl, axis=-1, ddof=0, keepdims=True)
                            xt_list.append(((sl - mu) / (sd + 1e-6)).astype(np.float32))
                        else:
                            xt_list.append(arr_rec[int(s.local_window_idx)])

                        if use_ent and entropy_dir is not None:
                            if rid not in ent_cache:
                                se = np.asarray(open_verified_shard_array(entropy_dir, rid, "SE"), dtype=np.float32)
                                spe = np.asarray(open_verified_shard_array(entropy_dir, rid, "SPE"), dtype=np.float32)
                                pe = np.asarray(open_verified_shard_array(entropy_dir, rid, "PE"), dtype=np.float32)
                                ent_cache[rid] = np.concatenate([se, spe, pe], axis=1)
                            xe_list.append(ent_cache[rid][int(s.local_window_idx)])

                    xt_t = torch.from_numpy(np.stack(xt_list, axis=0)).to(dev)
                    xe_t = None
                    if use_ent:
                        xe_np = np.stack(xe_list, axis=0)
                        if normalizer is not None:
                            xe_np = normalizer.transform(xe_np).astype(np.float32)
                        xe_t = torch.from_numpy(xe_np).to(dev)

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
                                record_id=str(s.record_id),
                                segment_id=str(s.segment_id),
                                window_id=str(s.window_id),
                                local_window_idx=int(s.local_window_idx),
                                start_sample=int(s.start_sample),
                                end_sample=int(s.end_sample),
                                sampling_rate=float(s.sampling_rate),
                                patient_start_time=float(s.patient_start_time),
                                patient_end_time=float(s.patient_end_time),
                                window_end_decision_time=float(s.patient_end_time),
                                label_target=float(s.label),
                                label_class=str(s.label_class),
                                tts=float(s.tts),
                                event_id=s.event_id,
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
        cal_scores = calibrator.transform_rows(cal_rows)
        outer_scores = calibrator.transform_rows(outer_rows)
        apt_res = AdaptivePercentileThresholdSelector(eval_cfg.apt).select(
            cal_rows, scores=cal_scores, selection_role="calibration"
        )
        clin = evaluate_clinical_predictions(
            outer_rows,
            outer_scores,
            events=outer_events,
            alarm_policy_config=apt_res.alarm_policy_config,
            protocol_id=eval_cfg.protocol_id,
            preictal_horizon_s=eval_cfg.preictal_horizon_s,
            sph_s=eval_cfg.sph_s,
            window_ranking_sph_mode=eval_cfg.window_ranking_sph_mode,
            multi_seizure_horizon_policy=eval_cfg.multi_seizure_horizon_policy,
        )
        fold_clins.append(clin)
        per_fold_rows.append(
            {
                "fold_id": int(fid),
                "tp": int(clin["tp"]),
                "n_events": int(clin["n_events"]),
                "fa_episodes": int(clin["fa_episodes"]),
                "far_per_h": clin["far_per_h"],
                "roc_auc": clin["roc_auc"],
                "average_precision": clin["average_precision"],
                "pr_auc_trapezoidal": clin["pr_auc_trapezoidal"],
                "apt_threshold": apt_res.selected_score_threshold,
            }
        )

    agg = aggregate_fold_evaluations(fold_clins)
    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "zero-shot-a-to-b",
        "branch_a_exp_dir": str(exp_dir),
        "branch_b_temporal_dir": str(temporal_dir),
        "branch_b_entropy_dir": None if entropy_dir is None else str(entropy_dir),
        "zero_retraining_verified": True,
        "pooled": agg["pooled"],
        "per_fold_distributions": agg["per_fold_distributions"],
        "per_fold": per_fold_rows,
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
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_phase05_suite.py"),
            "--mode",
            "locked-experiment",
            "--train-config",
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
            "--methods",
            str(args.methods),
            "--device",
            str(args.device),
        ]
        if args.cache_root:
            cmd.extend(["--cache-root", str(_resolve_path(args.cache_root, base=REPO_ROOT))])
        if args.durable_sync_dir:
            cmd.extend(["--durable-sync-dir", str(_resolve_path(args.durable_sync_dir, base=REPO_ROOT) / f"seed_{seed}")])
        if args.max_runtime_seconds is not None:
            cmd.extend(["--max-runtime-seconds", str(int(args.max_runtime_seconds))])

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
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_phase05_suite.py"),
            "--mode",
            "locked-experiment",
            "--train-config",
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
            "--methods",
            str(args.methods),
            "--device",
            str(args.device),
        ]
        if args.cache_root:
            cmd.extend(["--cache-root", str(_resolve_path(args.cache_root, base=REPO_ROOT))])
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
def action_benchmark_streaming(args: argparse.Namespace) -> dict[str, Any]:
    """Run end-to-end `batch_size=1` streaming latency benchmark in accelerated & wall-clock paced modes."""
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

    baselines_req = [b.strip().upper() for b in str(args.benchmark_baselines).split(",") if b.strip()]
    dev_str = str(args.device)
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "cpu"

    results: dict[str, Any] = {}
    out_dir = _resolve_path(args.output_dir, base=REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    for bid in baselines_req:
        torch.manual_seed(int(args.seed))
        if bid == "B1":
            m_cfg = {"model_id": "eeg_vit", "n_bands": 1, "n_channels": n_ch, "use_entropy": True, "temporal_sfreq_hz": 256.0}
            rep_mode = "raw_256hz"
            use_ent = True
        elif bid == "B2":
            m_cfg = {"model_id": "eeg_vit", "n_bands": 1, "n_channels": n_ch, "use_entropy": True, "temporal_sfreq_hz": 128.0}
            rep_mode = "broadband_128hz"
            use_ent = True
        else:
            m_cfg = {"model_id": "cnn_tcn", "n_bands": 5, "n_channels": n_ch, "use_entropy": False, "causal_padding": False}
            rep_mode = "multiband_128hz"
            use_ent = False

        model = build_model_from_config(m_cfg)
        model.eval()
        eng_cfg = CausalStreamingEngineConfig(
            n_channels=n_ch,
            sfreq_hz=sfreq,
            window_s=10.0,
            step_s=5.0,
            representation_mode=rep_mode,
            use_entropy=use_ent,
            threshold_mode=str(args.threshold_mode),
            online_threshold_config=(
                OnlineThresholdConfig(tau_init=0.5, step_s=5.0, min_quiescent_samples=5, guard_delay_s=10.0)
                if args.threshold_mode == "past_only_adaptive"
                else None
            ),
            device=dev_str,
        )

        # 1. Accelerated replay benchmark
        eng_acc = CausalStreamingEngine(config=eng_cfg, model=model)
        decs_acc, rep_acc = run_streaming_benchmark(
            engine=eng_acc,
            packets=packets,
            pacing_mode="accelerated",
        )
        entry: dict[str, Any] = {"accelerated": rep_acc}

        # 2. Optional wall-clock paced benchmark
        if args.run_wall_clock_paced:
            paced_pkts = packets[: max(3, min(len(packets), int(args.paced_max_packets)))]
            eng_paced = CausalStreamingEngine(config=eng_cfg, model=model)
            _, rep_paced = run_streaming_benchmark(
                engine=eng_paced,
                packets=paced_pkts,
                pacing_mode="wall_clock_paced",
                pacing_speedup_factor=float(args.pacing_speedup_factor),
            )
            entry["wall_clock_paced"] = rep_paced

        # 3. Optional retrospective demo PNG
        if args.render_demo_png and decs_acc:
            t_eeg = np.arange(sig_uv.shape[1], dtype=np.float64) / sfreq
            demo_meta = render_streaming_replay_demo(
                output_path=out_dir / f"demo_streaming_{bid.lower()}_{dev_str}.png",
                decisions=[d.to_dict() for d in decs_acc],
                eeg_excerpt_uv=sig_uv,
                eeg_excerpt_times_s=t_eeg,
                eeg_channel_names=ch_names,
                title=f"Phase 06 Branch B Streaming Replay Demo ({bid}, {dev_str}, batch_size=1)",
            )
            entry["demo_png"] = demo_meta

        results[bid] = entry

    receipt = {
        "schema_version": PHASE06_CLI_SCHEMA_VERSION,
        "action": "benchmark-streaming",
        "source_signal": src_name,
        "device": dev_str,
        "chunk_s": float(args.chunk_s),
        "duration_s": float(sig_uv.shape[1]) / sfreq,
        "benchmarks": results,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = out_dir / f"p06_i_streaming_latency_benchmark_{dev_str}.json"
    write_verified_json_artifact(out_path, sanitize_json_value(receipt))
    receipt["receipt_path"] = str(out_path)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 06 Branch B Causal Real-Time Streaming Unified CLI"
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

    # verify-perturbation & benchmark-streaming args
    parser.add_argument("--edf-path", type=Path, default=None)
    parser.add_argument("--n-channels", type=int, default=22)
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--cutoff-s", type=float, default=30.0)
    parser.add_argument("--chunk-s", type=float, default=1.0)
    parser.add_argument("--benchmark-baselines", type=str, default="B3,B2,B1")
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

    # train-eval-b & walk-forward-chrono args
    parser.add_argument("--baseline-id", type=str, default="B3", choices=("B1", "B2", "B3"))
    parser.add_argument("--train-config", type=Path, default=None)
    parser.add_argument("--experiment-prefix", type=str, default="phase06_b3_tcn")
    parser.add_argument("--durable-sync-dir", type=Path, default=None)
    parser.add_argument("--max-runtime-seconds", type=int, default=None)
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
    }
    receipt = dispatch[args.action](args)
    print(json.dumps(sanitize_json_value(receipt), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
