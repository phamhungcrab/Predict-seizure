#!/usr/bin/env python
"""Phase 06 Wave 2.1B Exact Before/After Bottleneck Optimization Benchmark.

Runs lightweight, laptop-safe (< 45 s) real-tensor micro- and end-to-end benchmarks across
all 4 Wave 2.1B engineering optimizations with exact `max_abs_diff == 0.0` proofs:
  1. Opt 1: RAM-budgeted `SharedRecordTensorCache` + auto `num_workers=0` vs legacy memmap
     DataLoader (`preload_to_ram=False, num_workers=2`) on realistic 22-channel 4D multiband
     (`5 x 22 x 1280`) and 2D continuous (`22 x 128*T`) shards.
  2. Opt 2: Vectorized `iter_streaming_record_windows` + `per_window_zscore_batch_3d` vs
     legacy per-window memmap gather + per-window `per_window_zscore_2d` + per-window
     `RobustEntropyNormalizer.transform`.
  3. Opt 3: Single-sync `_flatten_model_param_norm` vs legacy per-parameter `.item()` loop,
     plus `TrainingEngine` with `record_step_telemetry=False` vs `True`.
  4. Opt 4: Parallel Numba `@njit(parallel=True)` `prange` SE/PE on `(1, 22, 2560)` EEG
     windows (post-`warmup_entropy_jit()`) vs serial, plus 2-fold `run_phase05_suite.py`
     `--in-process` warm-context execution vs subprocess execution.

Writes verified JSON + `.sha256.json` artifact via `write_verified_json_artifact` to:
    artifacts/phase06/p06_bottleneck_optimization_benchmark.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.manifest import write_records_json, write_seizure_events_csv
from src.data.schema import BranchMode, ProtocolId, RecordMetadata, SeizureEvent
from src.data.splits import SplitConfig, generate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from src.evaluation.validator import sanitize_json_value, write_verified_json_artifact
from src.models import build_model_from_config
from src.preprocessing.entropy import (
    EntropyConfig,
    compute_entropy_batch_fast,
    warmup_entropy_jit,
)
from src.preprocessing.storage import write_shard_atomic
from src.repro.seed import SeedManager
from src.training.datasets import (
    EEGModelInputAdapter,
    EEGWindowDataset,
    EpochAwareDeterministicSampler,
    RepresentationMode,
    RobustEntropyNormalizer,
    SharedRecordTensorCache,
    create_eeg_dataloader,
    iter_streaming_record_windows,
    per_window_zscore_2d,
    per_window_zscore_batch_3d,
)
from src.training.engine import TrainingEngine, TrainingEngineConfig, _flatten_model_param_norm
from src.training.split_reader import CanonicalSplitReader

BENCHMARK_SCHEMA_VERSION: str = "6.1.0"


def _legacy_flatten_model_param_norm(model: torch.nn.Module) -> float:
    total_sq = 0.0
    for p in model.parameters():
        total_sq += float(p.detach().float().pow(2).sum().item())
    return float(np.sqrt(total_sq))


def _legacy_iter_streaming_reference(
    samples: list[Any],
    *,
    temporal_layer_dir: Path,
    temporal_array_name: str,
    representation_mode: RepresentationMode,
    entropy_layer_dir: Path | None,
    entropy_normalizer: RobustEntropyNormalizer | None,
    batch_size: int,
    per_window_zscore: bool,
    shard_sf: float | None,
) -> list[dict[str, torch.Tensor]]:
    """Pre-optimization per-window memmap gather reference for exact A/B timing & parity."""
    from src.training.datasets import _close_mmap_handle, load_shard_metadata

    adp = EEGModelInputAdapter(representation_mode)
    grouped: dict[str, list[Any]] = {}
    for ref in samples:
        grouped.setdefault(ref.record_id, []).append(ref)

    outputs: list[dict[str, torch.Tensor]] = []
    for rec_id, rec_refs in grouped.items():
        ordered = sorted(rec_refs, key=lambda r: (r.start_sample, r.local_window_idx))
        meta = load_shard_metadata(temporal_layer_dir, rec_id)
        spec = meta.arrays[temporal_array_name]
        is_cont = len(spec.shape) == 2
        t_mm = np.load(temporal_layer_dir / spec.filename, mmap_mode="r", allow_pickle=False)
        e_mms: list[np.ndarray] = []
        try:
            if entropy_layer_dir is not None:
                e_meta = load_shard_metadata(entropy_layer_dir, rec_id)
                for name in ("SE", "SPE", "PE"):
                    e_mms.append(
                        np.load(
                            entropy_layer_dir / e_meta.arrays[name].filename,
                            mmap_mode="r",
                            allow_pickle=False,
                        )
                    )
            for start in range(0, len(ordered), batch_size):
                chunk = ordered[start : start + batch_size]
                t_list = []
                e_list = []
                for ref in chunk:
                    if is_cont:
                        ref_sf = float(ref.sampling_rate) if float(ref.sampling_rate) > 0.0 else 256.0
                        if shard_sf is not None and abs(shard_sf - ref_sf) > 1e-3:
                            scale = shard_sf / ref_sf
                            s0 = int(round(ref.start_sample * scale))
                            s1 = s0 + int(round((ref.end_sample - ref.start_sample) * scale))
                        else:
                            s0 = int(ref.start_sample)
                            s1 = int(ref.end_sample)
                        arr_t = np.array(t_mm[:, s0:s1], dtype=np.float32, copy=True)
                    else:
                        arr_t = np.array(t_mm[ref.local_window_idx], dtype=np.float32, copy=True)
                    if is_cont and per_window_zscore:
                        arr_t = per_window_zscore_2d(arr_t, eps=1e-6)
                    t_list.append(adp.adapt_sample(arr_t))
                    if e_mms:
                        vec = np.concatenate(
                            [
                                np.array(m[ref.local_window_idx], dtype=np.float32, copy=True).reshape(-1)
                                for m in e_mms
                            ],
                            axis=0,
                        )
                        if entropy_normalizer is not None:
                            vec = entropy_normalizer.transform(vec[None, :])[0]
                        e_list.append(vec)
                entry: dict[str, torch.Tensor] = {
                    "temporal": torch.from_numpy(np.stack(t_list, axis=0).astype(np.float32))
                }
                if e_list:
                    entry["entropy"] = torch.from_numpy(np.stack(e_list, axis=0).astype(np.float32))
                outputs.append(entry)
        finally:
            _close_mmap_handle(t_mm)
            for m in e_mms:
                _close_mmap_handle(m)
    return outputs


def _build_benchmark_workspace(work_dir: Path, *, n_channels: int = 22) -> dict[str, Any]:
    """Create a realistic 22-channel 5-record Branch B workspace (~100 MB total, laptop-safe)."""
    patient_id = "bench22"
    sfreq = 256.0
    edf_duration_s = 120.0  # 23 windows per record (step=5s, win=10s) -> 115 total windows
    preictal_horizon_s = 40.0
    sph_s = 10.0
    post_ictal_s = 10.0
    seizure_onset_s = 90.0
    seizure_offset_s = 100.0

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
                sha256=f"{(idx + 500):064x}",
                edf_start_date="01.01.26",
                edf_start_time=f"{start_h:02d}.00.00",
                edf_start_iso=f"2026-01-01T{start_h:02d}:00:00+00:00",
                n_records=int(edf_duration_s),
                record_duration_s=1.0,
                edf_duration_s=float(edf_duration_s),
                sampling_rate_hz=sfreq,
                n_samples=int(round(edf_duration_s * sfreq)),
                n_raw_channels=n_channels,
                raw_channel_names=tuple(f"CH{c}" for c in range(n_channels)),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{start_h:02d}:00:00",
                summary_end_time=f"{start_h:02d}:02:00",
                summary_duration_s=float(edf_duration_s),
                duration_mismatch_s=0.0,
                n_canonical_channels=n_channels,
                channel_mapping_id=f"{patient_id}_{n_channels}ch_256hz",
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

    rec_json = work_dir / f"{patient_id}_records.json"
    ev_csv = work_dir / f"{patient_id}_events.csv"
    write_records_json(rec_json, records)
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    write_seizure_events_csv(ev_csv, timeline.seizure_events)

    windows = index_windows(
        timeline,
        channel_mapping_id=f"{patient_id}_{n_channels}ch_256hz",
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
    manifest_json = work_dir / f"{patient_id}_split_manifest_A1.json"
    manifest_json.write_text(json.dumps(split_manifest.to_dict(), indent=2), encoding="utf-8")

    cache_root = work_dir / "cache"
    rel_raw128 = f"branch_b/B_causal_broadband_128hz/{patient_id}"
    rel_mb128 = f"branch_b/model_ready/xds_128hz_causal_bands_channels_time/{patient_id}"
    rel_ent = f"branch_b/window_features/{patient_id}"

    win_by_rec: dict[str, list[Any]] = {}
    for w in windows:
        win_by_rec.setdefault(w.record_id, []).append(w)

    rng = np.random.default_rng(2026)
    for idx, rec in enumerate(records):
        wlist = sorted(win_by_rec[rec.record_id], key=lambda x: x.window_start_sample)
        n_w = len(wlist)
        sig_128 = rng.normal(0.0, 30.0, size=(n_channels, int(round(edf_duration_s * 128.0)))).astype(
            np.float32
        )
        mb_128 = rng.normal(0.0, 1.0, size=(n_w, 5, n_channels, 1280)).astype(np.float32)
        se = rng.uniform(0.5, 2.0, size=(n_w, n_channels)).astype(np.float32)
        spe = rng.uniform(0.3, 0.9, size=(n_w, n_channels)).astype(np.float32)
        pe = rng.uniform(0.4, 0.95, size=(n_w, n_channels)).astype(np.float32)

        write_shard_atomic(
            cache_root / rel_raw128,
            layer="branch_b_causal_broadband_128hz",
            patient_id=patient_id,
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag="CAUSAL_ZERO_LOOKAHEAD",
            fingerprint=f"fp_bench_128_{idx:02d}",
            upstream_fingerprint=f"up_{idx:02d}",
            arrays={"broadband_128hz_uv": sig_128},
            extra={"sfreq_hz": 128.0},
        )
        write_shard_atomic(
            cache_root / rel_mb128,
            layer="branch_b_causal_multiband_128hz",
            patient_id=patient_id,
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag="CAUSAL_ZERO_LOOKAHEAD",
            fingerprint=f"fp_bench_mb_{idx:02d}",
            upstream_fingerprint=f"up_{idx:02d}",
            arrays={"X_multiband": mb_128},
            extra={"sfreq_hz": 128.0},
        )
        write_shard_atomic(
            cache_root / rel_ent,
            layer="branch_b_causal_entropy",
            patient_id=patient_id,
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag="CAUSAL_ZERO_LOOKAHEAD",
            fingerprint=f"fp_bench_ent_{idx:02d}",
            upstream_fingerprint=f"up_{idx:02d}",
            arrays={"SE": se, "SPE": spe, "PE": pe},
            extra={"sfreq_hz": 256.0},
        )

    eval_yaml = work_dir / "eval_cfg.yaml"
    eval_yaml.write_text(
        yaml.safe_dump(
            {
                "protocol": {
                    "protocol_id": "A1",
                    "preictal_horizon_s": preictal_horizon_s,
                    "sph_s": sph_s,
                    "window_s": 10.0,
                    "step_s": 5.0,
                    "window_ranking_sph_mode": "exclude",
                },
                "calibration": {
                    "method": "temperature_scaling",
                    "fit_role": "inner_validation",
                    "sph_mode": "exclude",
                    "min_class_n": 2,
                    "min_calibrated_range": 0.01,
                },
                "threshold_selection": {"role": "calibration"},
                "alarm_policy": {
                    "fp_thr_on": 0.50,
                    "fp_thr_off": 0.25,
                    "fp_window_s": 20.0,
                    "step_s": 5.0,
                    "suppression_s": 30.0,
                },
                "apt": {"interictal_fa_pct": 5.0, "min_interictal_samples": 3},
                "ltt": {"alpha": 0.10, "delta": 0.10, "block_duration_s": 30.0, "grid_size": 21},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    suite_yaml = work_dir / "suite_b1_raw128.yaml"
    suite_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "bench_p06_b1_raw128",
                "branch": "branch_b",
                "paths": {
                    "cache_dir": str(cache_root),
                    "temporal_layer_rel": rel_raw128,
                    "entropy_layer_rel": None,
                    "split_manifest": str(manifest_json),
                    "records_json": str(rec_json),
                    "events_csv": str(ev_csv),
                    "artifacts_dir": str(work_dir / "artifacts"),
                },
                "dataset": {
                    "patient_id": patient_id,
                    "protocol_id": "A1",
                    "branch_mode": BranchMode.BRANCH_B_CAUSAL_STREAMING.value,
                    "representation_mode": "raw_128hz",
                    "temporal_array_name": "broadband_128hz_uv",
                    "temporal_sfreq_hz": 128.0,
                    "per_window_zscore_on_raw_256hz": True,
                    "window_s": 10.0,
                    "step_s": 5.0,
                    "label_smooth": 0.03,
                    "filter_causality": "causal_zero_lookahead",
                    "filter_family": "scipy_sosfilt_iir_butter4_notch_v1",
                },
                "reproducibility": {
                    "master_seed": 42,
                    "split_seed": 42,
                    "train_seed": 42,
                    "cublas_workspace_config": ":4096:8",
                },
                "model": {
                    "model_id": "eeg_vit",
                    "n_bands": 1,
                    "n_channels": n_channels,
                    "use_entropy": False,
                    "temporal_sfreq_hz": 128.0,
                    "d_model": 32,
                    "n_heads": 4,
                    "n_layers": 1,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 16,
                    "eval_batch_size": 16,
                    "sph_mode": "exclude",
                    "imbalance_policy": "epoch_resampled_2to1",
                    "augmentation_version": "none",
                    "precision_mode": "fp32",
                    "use_entropy": False,
                    "record_step_telemetry": False,
                },
                "dataloader": {
                    "num_workers": 0,
                    "prefetch_factor": 2,
                    "persistent_workers": False,
                    "pin_memory": False,
                },
                "inference": {
                    "batch_size": 16,
                    "sph_mode": "countdown",
                    "use_best_model_state": True,
                    "roles": ["inner_validation", "calibration", "outer_test"],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    return {
        "patient_id": patient_id,
        "n_channels": n_channels,
        "records_json": rec_json,
        "events_csv": ev_csv,
        "split_manifest": manifest_json,
        "eval_yaml": eval_yaml,
        "suite_yaml": suite_yaml,
        "cache_root": cache_root,
        "dir_raw128": cache_root / rel_raw128,
        "dir_mb128": cache_root / rel_mb128,
        "dir_ent": cache_root / rel_ent,
    }


def run_all_benchmarks(work_dir: Path) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    ws = _build_benchmark_workspace(work_dir, n_channels=22)
    reader = CanonicalSplitReader(
        split_manifest_path=ws["split_manifest"],
        records_manifest_path=ws["records_json"],
        seizure_events_path=ws["events_csv"],
    )
    fold0 = reader.load_fold(0)
    all_samples = list(fold0.samples_for_role("fit_train", sph_mode="countdown")) + list(
        fold0.samples_for_role("outer_test", sph_mode="countdown")
    )

    # ------------------------------------------------------------------
    # Benchmark 1: Opt 1 — SharedRecordTensorCache + Auto num_workers=0
    # ------------------------------------------------------------------
    seed_mgr = SeedManager.from_master_seed(42, split_seed=42, train_seed=42)
    sampler = EpochAwareDeterministicSampler(
        all_samples,
        batch_size=16,
        seed_manager=seed_mgr,
        patient_id=ws["patient_id"],
        fold_id=0,
        imbalance_policy="full_unbalanced",
    )
    ds_legacy = EEGWindowDataset(
        all_samples,
        temporal_layer_dir=ws["dir_mb128"],
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
        representation_mode=RepresentationMode.MULTIBAND_128HZ,
        temporal_array_name="X_multiband",
        entropy_layer_dir=ws["dir_ent"],
        use_entropy=True,
        preload_to_ram=False,
    )
    shared_cache = SharedRecordTensorCache()
    ds_opt = EEGWindowDataset(
        all_samples,
        temporal_layer_dir=ws["dir_mb128"],
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
        representation_mode=RepresentationMode.MULTIBAND_128HZ,
        temporal_array_name="X_multiband",
        entropy_layer_dir=ws["dir_ent"],
        use_entropy=True,
        shared_cache=shared_cache,
        preload_to_ram=True,
    )
    assert ds_opt.all_records_ram_resident is True

    loader_legacy = create_eeg_dataloader(
        ds_legacy,
        batch_sampler=sampler,
        num_workers=2,
        persistent_workers=False,
        prefetch_factor=2,
        seed_manager=seed_mgr,
        patient_id=ws["patient_id"],
        fold_id=0,
        epoch=0,
    )
    loader_opt = create_eeg_dataloader(
        ds_opt,
        batch_sampler=sampler,
        num_workers=0,
        seed_manager=seed_mgr,
        patient_id=ws["patient_id"],
        fold_id=0,
        epoch=0,
    )

    # Warm-up 1 batch pair + verify exact parity
    sampler.set_epoch(0)
    b_leg = [b["inputs"]["temporal"] for b in loader_legacy]
    sampler.set_epoch(0)
    b_opt = [b["inputs"]["temporal"] for b in loader_opt]
    opt1_max_diff = max(
        float((tl - to).abs().max().item()) for tl, to in zip(b_leg, b_opt)
    )

    n_dl_epochs = 2
    t0 = time.perf_counter()
    for ep in range(n_dl_epochs):
        sampler.set_epoch(ep)
        for _ in loader_legacy:
            pass
    opt1_legacy_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for ep in range(n_dl_epochs):
        sampler.set_epoch(ep)
        for _ in loader_opt:
            pass
    opt1_opt_s = time.perf_counter() - t0
    ds_legacy.close()
    ds_opt.close()

    opt1_res = {
        "n_windows": len(all_samples),
        "n_epochs": n_dl_epochs,
        "legacy_memmap_workers2_s": round(opt1_legacy_s, 4),
        "optimized_ram_cache_workers0_s": round(opt1_opt_s, 4),
        "speedup_x": round(opt1_legacy_s / max(opt1_opt_s, 1e-9), 2),
        "max_abs_diff": opt1_max_diff,
        "shared_cache_stats": shared_cache.stats(),
    }

    # ------------------------------------------------------------------
    # Benchmark 2: Opt 2 — Vectorized Streaming Gather + 3D Z-score
    # ------------------------------------------------------------------
    norm = RobustEntropyNormalizer().fit(
        np.random.default_rng(7).uniform(0.2, 1.8, size=(32, 22 * 3)).astype(np.float32)
    )
    stream_cache = SharedRecordTensorCache()

    # 2A: 2D Continuous 128 Hz + 3D Z-score
    ref_2d = _legacy_iter_streaming_reference(
        all_samples,
        temporal_layer_dir=ws["dir_raw128"],
        temporal_array_name="broadband_128hz_uv",
        representation_mode=RepresentationMode.RAW_128HZ,
        entropy_layer_dir=None,
        entropy_normalizer=None,
        batch_size=32,
        per_window_zscore=True,
        shard_sf=128.0,
    )
    opt_2d = list(
        iter_streaming_record_windows(
            all_samples,
            temporal_layer_dir=ws["dir_raw128"],
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.RAW_128HZ,
            temporal_array_name="broadband_128hz_uv",
            batch_size=32,
            per_window_zscore_on_raw_256hz=True,
            use_entropy=False,
            shared_cache=stream_cache,
            preload_to_ram=True,
        )
    )
    opt2_2d_diff = max(
        float((rl["temporal"] - ro["inputs"]["temporal"]).abs().max().item())
        for rl, ro in zip(ref_2d, opt_2d)
    )

    n_stream_iters = 5
    t0 = time.perf_counter()
    for _ in range(n_stream_iters):
        _legacy_iter_streaming_reference(
            all_samples,
            temporal_layer_dir=ws["dir_raw128"],
            temporal_array_name="broadband_128hz_uv",
            representation_mode=RepresentationMode.RAW_128HZ,
            entropy_layer_dir=None,
            entropy_normalizer=None,
            batch_size=32,
            per_window_zscore=True,
            shard_sf=128.0,
        )
    opt2_2d_leg_ms = (time.perf_counter() - t0) * 1000.0 / n_stream_iters

    t0 = time.perf_counter()
    for _ in range(n_stream_iters):
        for _ in iter_streaming_record_windows(
            all_samples,
            temporal_layer_dir=ws["dir_raw128"],
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.RAW_128HZ,
            temporal_array_name="broadband_128hz_uv",
            batch_size=32,
            per_window_zscore_on_raw_256hz=True,
            use_entropy=False,
            shared_cache=stream_cache,
            preload_to_ram=True,
        ):
            pass
    opt2_2d_opt_ms = (time.perf_counter() - t0) * 1000.0 / n_stream_iters

    # 2B: 4D Multiband + Vectorized Entropy Normalizer
    ref_4d = _legacy_iter_streaming_reference(
        all_samples,
        temporal_layer_dir=ws["dir_mb128"],
        temporal_array_name="X_multiband",
        representation_mode=RepresentationMode.MULTIBAND_128HZ,
        entropy_layer_dir=ws["dir_ent"],
        entropy_normalizer=norm,
        batch_size=32,
        per_window_zscore=False,
        shard_sf=128.0,
    )
    opt_4d = list(
        iter_streaming_record_windows(
            all_samples,
            temporal_layer_dir=ws["dir_mb128"],
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            temporal_array_name="X_multiband",
            entropy_layer_dir=ws["dir_ent"],
            entropy_normalizer=norm,
            batch_size=32,
            use_entropy=True,
            shared_cache=stream_cache,
            preload_to_ram=True,
        )
    )
    opt2_4d_t_diff = max(
        float((rl["temporal"] - ro["inputs"]["temporal"]).abs().max().item())
        for rl, ro in zip(ref_4d, opt_4d)
    )
    opt2_4d_e_diff = max(
        float((rl["entropy"] - ro["inputs"]["entropy"]).abs().max().item())
        for rl, ro in zip(ref_4d, opt_4d)
    )

    t0 = time.perf_counter()
    for _ in range(n_stream_iters):
        _legacy_iter_streaming_reference(
            all_samples,
            temporal_layer_dir=ws["dir_mb128"],
            temporal_array_name="X_multiband",
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            entropy_layer_dir=ws["dir_ent"],
            entropy_normalizer=norm,
            batch_size=32,
            per_window_zscore=False,
            shard_sf=128.0,
        )
    opt2_4d_leg_ms = (time.perf_counter() - t0) * 1000.0 / n_stream_iters

    t0 = time.perf_counter()
    for _ in range(n_stream_iters):
        for _ in iter_streaming_record_windows(
            all_samples,
            temporal_layer_dir=ws["dir_mb128"],
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            temporal_array_name="X_multiband",
            entropy_layer_dir=ws["dir_ent"],
            entropy_normalizer=norm,
            batch_size=32,
            use_entropy=True,
            shared_cache=stream_cache,
            preload_to_ram=True,
        ):
            pass
    opt2_4d_opt_ms = (time.perf_counter() - t0) * 1000.0 / n_stream_iters

    opt2_res = {
        "raw_128hz_2d_with_zscore": {
            "legacy_per_window_ms": round(opt2_2d_leg_ms, 3),
            "optimized_vectorized_ms": round(opt2_2d_opt_ms, 3),
            "speedup_x": round(opt2_2d_leg_ms / max(opt2_2d_opt_ms, 1e-9), 2),
            "max_abs_diff": opt2_2d_diff,
        },
        "multiband_4d_with_entropy": {
            "legacy_per_window_ms": round(opt2_4d_leg_ms, 3),
            "optimized_vectorized_ms": round(opt2_4d_opt_ms, 3),
            "speedup_x": round(opt2_4d_leg_ms / max(opt2_4d_opt_ms, 1e-9), 2),
            "max_abs_temporal_diff": opt2_4d_t_diff,
            "max_abs_entropy_diff": opt2_4d_e_diff,
        },
    }

    # ------------------------------------------------------------------
    # Benchmark 3: Opt 3 — Single-Sync Param Norm + Step Telemetry Off
    # ------------------------------------------------------------------
    vit_model = build_model_from_config(
        {
            "model_id": "eeg_vit",
            "n_bands": 1,
            "n_channels": 22,
            "use_entropy": False,
            "temporal_sfreq_hz": 128.0,
        }
    )
    # Warm-up
    _ = _legacy_flatten_model_param_norm(vit_model)
    _ = _flatten_model_param_norm(vit_model)
    n_norm_calls = 200
    t0 = time.perf_counter()
    leg_norm_val = 0.0
    for _ in range(n_norm_calls):
        leg_norm_val = _legacy_flatten_model_param_norm(vit_model)
    norm_leg_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    opt_norm_val = 0.0
    for _ in range(n_norm_calls):
        opt_norm_val = _flatten_model_param_norm(vit_model)
    norm_opt_ms = (time.perf_counter() - t0) * 1000.0

    # End-to-end 2-epoch TrainingEngine comparison (telemetry ON + memmap vs telemetry OFF + RAM cache)
    tr_base = dict(
        experiment_id="bench_opt3_vit",
        branch="branch_b",
        model_cfg={
            "model_id": "eeg_vit",
            "n_bands": 1,
            "n_channels": 22,
            "use_entropy": False,
            "temporal_sfreq_hz": 128.0,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 1,
        },
        epochs=2,
        batch_size=16,
        eval_batch_size=16,
        augmentation_version="none",
        precision_mode="fp32",
        temporal_array_name="broadband_128hz_uv",
        representation_mode=RepresentationMode.RAW_128HZ.value,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING.value,
        temporal_sfreq_hz=128.0,
        use_entropy=False,
        num_workers=0,
    )
    t0 = time.perf_counter()
    s_leg_tr = TrainingEngine(
        config=TrainingEngineConfig(**tr_base, record_step_telemetry=True, preload_records_to_ram=False),
        fold=fold0,
        temporal_layer_dir=ws["dir_raw128"],
        output_dir=work_dir / "tr_leg",
        seed_manager=SeedManager.from_master_seed(42, split_seed=42, train_seed=42),
        device="cpu",
    ).run(resume=False)
    tr_leg_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    s_opt_tr = TrainingEngine(
        config=TrainingEngineConfig(**tr_base, record_step_telemetry=False, preload_records_to_ram=True),
        fold=fold0,
        temporal_layer_dir=ws["dir_raw128"],
        output_dir=work_dir / "tr_opt",
        seed_manager=SeedManager.from_master_seed(42, split_seed=42, train_seed=42),
        device="cpu",
        shared_record_cache=stream_cache,
    ).run(resume=False)
    tr_opt_s = time.perf_counter() - t0

    p_leg = torch.load(work_dir / "tr_leg" / "checkpoints" / "best_inner_val.pt", map_location="cpu", weights_only=True)["best_model_state"]
    p_opt = torch.load(work_dir / "tr_opt" / "checkpoints" / "best_inner_val.pt", map_location="cpu", weights_only=True)["best_model_state"]
    tr_max_w_diff = max(float((p_leg[k].float() - p_opt[k].float()).abs().max().item()) for k in p_leg)

    opt3_res = {
        "flatten_param_norm_200_calls": {
            "n_parameters": sum(1 for _ in vit_model.parameters()),
            "legacy_per_param_sync_ms": round(norm_leg_ms, 3),
            "optimized_single_sync_ms": round(norm_opt_ms, 3),
            "speedup_x": round(norm_leg_ms / max(norm_opt_ms, 1e-9), 2),
            "abs_norm_diff": float(abs(leg_norm_val - opt_norm_val)),
        },
        "training_engine_2_epochs": {
            "legacy_telemetry_on_memmap_s": round(tr_leg_s, 4),
            "optimized_telemetry_off_ram_s": round(tr_opt_s, 4),
            "speedup_x": round(tr_leg_s / max(tr_opt_s, 1e-9), 2),
            "legacy_steps_logged": int(s_leg_tr["n_step_telemetry_logged"]),
            "optimized_steps_logged": int(s_opt_tr["n_step_telemetry_logged"]),
            "max_abs_weight_diff": tr_max_w_diff,
        },
    }

    # ------------------------------------------------------------------
    # Benchmark 4: Opt 4 — Parallel Numba Entropy + --in-process 2-Fold Suite
    # ------------------------------------------------------------------
    t_warm0 = time.perf_counter()
    warmup_entropy_jit(include_parallel=True)
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0
    ent_cfg = EntropyConfig()
    eeg_win = np.random.default_rng(99).normal(0.0, 35.0, size=(1, 22, 2560)).astype(np.float32)

    out_ser = compute_entropy_batch_fast(eeg_win, ent_cfg, parallel=False)
    out_par = compute_entropy_batch_fast(eeg_win, ent_cfg, parallel=True)
    ent_diffs = {
        key: float(np.max(np.abs(getattr(out_ser, attr) - getattr(out_par, attr))))
        for key, attr in (("SE", "se"), ("SPE", "spe"), ("PE", "pe"))
    }

    n_ent_runs = 20
    ser_times_ms: list[float] = []
    par_times_ms: list[float] = []
    for _ in range(n_ent_runs):
        t0 = time.perf_counter()
        compute_entropy_batch_fast(eeg_win, ent_cfg, parallel=False)
        ser_times_ms.append((time.perf_counter() - t0) * 1000.0)
    for _ in range(n_ent_runs):
        t0 = time.perf_counter()
        compute_entropy_batch_fast(eeg_win, ent_cfg, parallel=True)
        par_times_ms.append((time.perf_counter() - t0) * 1000.0)

    ser_med = float(np.median(ser_times_ms))
    par_med = float(np.median(par_times_ms))

    # 2-fold locked-experiment suite: subprocess (6 child spawns) vs --in-process (1 warm process)
    sub_dir = work_dir / "suite_sub"
    inp_dir = work_dir / "suite_inp"
    base_suite_args = [
        str(REPO_ROOT / "scripts" / "run_phase05_suite.py"),
        "--mode", "locked-experiment",
        "--config", str(ws["suite_yaml"]),
        "--eval-config", str(ws["eval_yaml"]),
        "--folds", "0,1",
        "--seed", "42",
        "--eval-methods", "apt,ltt,ltt_heuristic",
        "--device", "cpu",
    ]
    t0 = time.perf_counter()
    p_sub = subprocess.run(
        [sys.executable, *base_suite_args, "--output-dir", str(sub_dir), "--no-preload-to-ram"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    sub_suite_s = time.perf_counter() - t0
    if p_sub.returncode != 0:
        raise RuntimeError(f"Subprocess suite benchmark failed:\n{p_sub.stderr}")

    t0 = time.perf_counter()
    p_inp = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed", "42",
            "--",
            *base_suite_args,
            "--output-dir", str(inp_dir),
            "--in-process",
            "--preload-to-ram",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    inp_suite_s = time.perf_counter() - t0
    if p_inp.returncode != 0:
        raise RuntimeError(f"In-process suite benchmark failed:\n{p_inp.stderr}")

    max_logit_diff = 0.0
    max_pred_diff = 0.0
    for fid in (0, 1):
        a = np.load(sub_dir / f"fold_{fid}_seed_42" / "predictions" / "predictions.npz")
        b = np.load(inp_dir / f"fold_{fid}_seed_42" / "predictions" / "predictions.npz")
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(a["raw_logit"] - b["raw_logit"]))))
        max_pred_diff = max(max_pred_diff, float(np.max(np.abs(a["raw_prediction"] - b["raw_prediction"]))))

    inp_sum = json.loads((inp_dir / "suite_summary.json").read_text(encoding="utf-8"))
    opt4_res = {
        "parallel_entropy_single_window_22ch_10s": {
            "shape": list(eeg_win.shape),
            "jit_warmup_ms": round(warmup_ms, 2),
            "n_timed_runs": n_ent_runs,
            "serial_median_ms": round(ser_med, 3),
            "parallel_median_ms": round(par_med, 3),
            "serial_p95_ms": round(float(np.percentile(ser_times_ms, 95)), 3),
            "parallel_p95_ms": round(float(np.percentile(par_times_ms, 95)), 3),
            "speedup_x": round(ser_med / max(par_med, 1e-9), 2),
            "max_abs_diff": ent_diffs,
        },
        "in_process_multi_fold_suite_2_folds": {
            "subprocess_s": round(sub_suite_s, 4),
            "in_process_s": round(inp_suite_s, 4),
            "speedup_x": round(sub_suite_s / max(inp_suite_s, 1e-9), 2),
            "max_abs_logit_diff": max_logit_diff,
            "max_abs_prediction_diff": max_pred_diff,
            "shared_cache_stats": inp_sum.get("shared_cache_stats"),
        },
    }

    total_wall_s = time.perf_counter() - t_total0
    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "total_benchmark_wall_s": round(total_wall_s, 3),
        "all_zero_diff_verified": bool(
            opt1_max_diff == 0.0
            and opt2_2d_diff == 0.0
            and opt2_4d_t_diff == 0.0
            and opt2_4d_e_diff == 0.0
            and tr_max_w_diff == 0.0
            and all(v == 0.0 for v in ent_diffs.values())
            and max_logit_diff == 0.0
            and max_pred_diff == 0.0
        ),
        "opt1_ram_cache_and_auto_workers": opt1_res,
        "opt2_vectorized_streaming_and_zscore": opt2_res,
        "opt3_single_sync_param_norm_and_telemetry_off": opt3_res,
        "opt4_parallel_entropy_and_in_process_suite": opt4_res,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 06 Wave 2.1B Exact Before/After Bottleneck Optimization Benchmark"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "phase06" / "p06_bottleneck_optimization_benchmark.json",
        help="Destination path for verified benchmark JSON (+ .sha256.json).",
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="p06_opt_bench_") as tmp_dir:
        report = run_all_benchmarks(Path(tmp_dir))

    out_path = args.output_json if args.output_json.is_absolute() else (REPO_ROOT / args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_verified_json_artifact(out_path, sanitize_json_value(report))
    print(json.dumps(sanitize_json_value(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
