"""Unit & integration tests for Phase 06 Wave 2.1B bottleneck optimizations & 4 pre-flight bug fixes.

Verifies:
  1. Bit-exact training parity (`max_abs_weight_diff == 0.0`, identical `final_param_l2_norm` & losses):
     Legacy (`preload_records_to_ram=False`, `record_step_telemetry=True`) vs
     Optimized (`preload_records_to_ram=True`, `SharedRecordTensorCache`, auto `num_workers=0`,
     `record_step_telemetry=False`) for BOTH `eeg_vit` (`raw_128hz`) and `cnn_tcn` (`multiband_128hz`).
  2. Bit-exact streaming inference parity (`max_abs_logit_diff == 0.0`, `max_abs_prediction_diff == 0.0`)
     on 2D continuous (`128 Hz` & `256 Hz`) and 4D multiband (`[W, 5, C, T]` + entropy) shards,
     including `SharedRecordTensorCache` budget fallback (`max_ram_bytes=0`).
  3. Bit-exact parallel Numba `prange` entropy parity (`max_abs_diff == 0.0` for SE, SPE, PE on
     `(1, 22, 2560)` EEG windows), cache fingerprint preservation (`EntropyConfig.to_dict()`),
     `NUMBA_NUM_THREADS=1` oversubscription guard, and `CausalStreamingEngine` JIT warm-up.
  4. All 4 pre-flight bug-fix regressions & `--in-process` multi-fold parity:
     - BUG-P06-01: `--representation-mode raw_128hz` accepted across training/inference/suite CLIs.
     - BUG-P06-02: `paths.entropy_layer_rel: null` with `use_entropy: false` never resolves `cache/None`.
     - BUG-P06-03: `action_zero_shot_a_to_b` on `128 Hz` continuous 2D shards past midpoint (`0.5x`
       index scaling + Branch B provenance rejection + side-by-side `apt`/`ltt`/`ltt_heuristic`).
     - BUG-P06-04: Distinct `preprocessing_semantic_fingerprint` for `scipy_minphase_fir_same_mag_v1`
       vs `scipy_sosfilt_iir_butter4_notch_v1` in both training and streaming inference.
     - Opt 4: `run_phase05_suite.py --in-process` bit-exact parity vs subprocess across 2 folds,
       and `action_train_eval_b --in-process --dry-run` canonical flag & `run_deterministic.py` check.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.manifest import write_records_json, write_seizure_events_csv
from src.data.schema import BranchMode, ProtocolId, RecordMetadata, SeizureEvent
from src.data.splits import SplitConfig, generate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from src.preprocessing.entropy import (
    EntropyConfig,
    _should_use_parallel_entropy,
    compute_entropy_batch_fast,
    warmup_entropy_jit,
)
from src.preprocessing.storage import write_shard_atomic
from src.repro.seed import SeedManager
from src.streaming.engine import CausalStreamingEngine, CausalStreamingEngineConfig
from src.training.datasets import (
    BranchProvenanceError,
    EEGModelInputAdapter,
    EEGWindowDataset,
    RepresentationMode,
    RobustEntropyNormalizer,
    SharedRecordTensorCache,
    iter_streaming_record_windows,
    per_window_zscore_2d,
    per_window_zscore_batch_3d,
)
from src.training.engine import TrainingEngine, TrainingEngineConfig, _flatten_model_param_norm
from src.training.inference import StreamingInferenceConfig, StreamingInferenceEngine
from src.training.split_reader import CanonicalSplitReader


def _build_branch_b_mini_workspace(
    tmp_path: Path,
    *,
    patient_id: str = "pat99",
    n_channels: int = 4,
    edf_duration_s: float = 120.0,
) -> dict[str, Any]:
    """Create a generalized 5-record synthetic Branch B dataset with 22/4-ch causal shards."""
    sfreq = 256.0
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
                sha256=f"{(idx + 200):064x}",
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

    rec_json = tmp_path / f"{patient_id}_records.json"
    ev_csv = tmp_path / f"{patient_id}_events.csv"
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
    manifest_json = tmp_path / f"{patient_id}_split_manifest_A1.json"
    manifest_json.write_text(json.dumps(split_manifest.to_dict(), indent=2), encoding="utf-8")

    cache_root = tmp_path / "cache"
    rel_raw128 = f"branch_b/B_causal_broadband_128hz/{patient_id}"
    rel_raw256 = f"branch_b/B_causal_sosfilt_256hz/{patient_id}"
    rel_mb128 = f"branch_b/model_ready/xds_128hz_causal_bands_channels_time/{patient_id}"
    rel_ent = f"branch_b/window_features/{patient_id}"
    rel_branch_a_bad = f"branch_a/B_non_causal/{patient_id}"

    win_by_rec: dict[str, list[Any]] = {}
    for w in windows:
        win_by_rec.setdefault(w.record_id, []).append(w)

    rng = np.random.default_rng(12345)
    for idx, rec in enumerate(records):
        wlist = sorted(win_by_rec[rec.record_id], key=lambda x: x.window_start_sample)
        n_w = len(wlist)
        n_256 = int(round(edf_duration_s * 256.0))
        n_128 = int(round(edf_duration_s * 128.0))

        sig_128 = rng.normal(0.0, 25.0, size=(n_channels, n_128)).astype(np.float32)
        sig_256 = rng.normal(0.0, 25.0, size=(n_channels, n_256)).astype(np.float32)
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
            fingerprint=f"fp_b_128_{idx:02d}",
            upstream_fingerprint=f"up_{idx:02d}",
            arrays={"broadband_128hz_uv": sig_128},
            extra={"sfreq_hz": 128.0},
        )
        write_shard_atomic(
            cache_root / rel_raw256,
            layer="branch_b_causal_sosfilt_256hz",
            patient_id=patient_id,
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag="CAUSAL_ZERO_LOOKAHEAD",
            fingerprint=f"fp_b_256_{idx:02d}",
            upstream_fingerprint=f"up_{idx:02d}",
            arrays={"filtered_eeg_uv": sig_256},
            extra={"sfreq_hz": 256.0},
        )
        write_shard_atomic(
            cache_root / rel_mb128,
            layer="branch_b_causal_multiband_128hz",
            patient_id=patient_id,
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag="CAUSAL_ZERO_LOOKAHEAD",
            fingerprint=f"fp_b_mb_{idx:02d}",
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
            fingerprint=f"fp_b_ent_{idx:02d}",
            upstream_fingerprint=f"up_{idx:02d}",
            arrays={"SE": se, "SPE": spe, "PE": pe},
            extra={"sfreq_hz": 256.0},
        )
        write_shard_atomic(
            cache_root / rel_branch_a_bad,
            layer="branch_a_offline_filtered",
            patient_id=patient_id,
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
            fingerprint=f"fp_a_bad_{idx:02d}",
            upstream_fingerprint=f"up_{idx:02d}",
            arrays={"broadband_128hz_uv": sig_128},
            extra={"sfreq_hz": 128.0},
        )

    eval_yaml = tmp_path / "eval_cfg.yaml"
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
                "ltt": {
                    "alpha": 0.10,
                    "delta": 0.10,
                    "block_duration_s": 30.0,
                    "grid_size": 21,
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
        "cache_root": cache_root,
        "rel_raw128": rel_raw128,
        "rel_raw256": rel_raw256,
        "rel_mb128": rel_mb128,
        "rel_ent": rel_ent,
        "rel_branch_a_bad": rel_branch_a_bad,
        "dir_raw128": cache_root / rel_raw128,
        "dir_raw256": cache_root / rel_raw256,
        "dir_mb128": cache_root / rel_mb128,
        "dir_ent": cache_root / rel_ent,
        "dir_branch_a_bad": cache_root / rel_branch_a_bad,
    }


def _max_state_dict_abs_diff(path_a: Path, path_b: Path) -> float:
    pa = torch.load(path_a, map_location="cpu", weights_only=True)
    pb = torch.load(path_b, map_location="cpu", weights_only=True)
    sa = pa.get("best_model_state") or pa.get("model_state_dict")
    sb = pb.get("best_model_state") or pb.get("model_state_dict")
    assert sa is not None and sb is not None
    assert set(sa.keys()) == set(sb.keys())
    max_diff = 0.0
    for k in sorted(sa.keys()):
        d = float((sa[k].float() - sb[k].float()).abs().max().item())
        if d > max_diff:
            max_diff = d
    return max_diff


# ---------------------------------------------------------------------------
# 1. Bit-Exact Training Parity: Legacy vs Optimized (EEG-ViT & CNN-TCN)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_case", ["eeg_vit_raw128", "cnn_tcn_mb128"])
def test_01_bit_exact_training_parity_legacy_vs_optimized(
    tmp_path: Path, arch_case: str
) -> None:
    ws = _build_branch_b_mini_workspace(tmp_path)
    reader = CanonicalSplitReader(
        split_manifest_path=ws["split_manifest"],
        records_manifest_path=ws["records_json"],
        seizure_events_path=ws["events_csv"],
    )
    fold = reader.load_fold(0)
    n_ch = ws["n_channels"]

    if arch_case == "eeg_vit_raw128":
        model_cfg: dict[str, Any] = {
            "model_id": "eeg_vit",
            "n_bands": 1,
            "n_channels": n_ch,
            "use_entropy": False,
            "temporal_sfreq_hz": 128.0,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 1,
        }
        temporal_dir = ws["dir_raw128"]
        entropy_dir = None
        rep_mode = RepresentationMode.RAW_128HZ.value
        arr_name = "broadband_128hz_uv"
        use_entropy = False
        temp_sf = 128.0
    else:
        model_cfg = {
            "model_id": "cnn_tcn",
            "n_bands": 5,
            "n_channels": n_ch,
            "use_entropy": True,
            "tcn_channels": 16,
            "causal_padding": True,
        }
        temporal_dir = ws["dir_mb128"]
        entropy_dir = ws["dir_ent"]
        rep_mode = RepresentationMode.MULTIBAND_128HZ.value
        arr_name = "X_multiband"
        use_entropy = True
        temp_sf = 128.0

    base_kwargs: dict[str, Any] = dict(
        experiment_id=f"parity_{arch_case}",
        branch="branch_b",
        model_cfg=model_cfg,
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        sph_mode="exclude",
        imbalance_policy="epoch_resampled_2to1",
        augmentation_version="aug_v1_xds_post_decimate",
        precision_mode="fp32",
        temporal_array_name=arr_name,
        representation_mode=rep_mode,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING.value,
        per_window_zscore_on_raw_256hz=True,
        temporal_sfreq_hz=temp_sf,
        use_entropy=use_entropy,
        filter_family="scipy_sosfilt_iir_butter4_notch_v1",
        filter_causality="causal_zero_lookahead",
    )

    legacy_cfg = TrainingEngineConfig(
        **base_kwargs,
        num_workers=0,
        record_step_telemetry=True,
        preload_records_to_ram=False,
    )
    opt_cfg = TrainingEngineConfig(
        **base_kwargs,
        num_workers=2,  # Must auto-switch to 0 when RAM-resident!
        record_step_telemetry=False,
        preload_records_to_ram=True,
    )

    legacy_dir = tmp_path / f"legacy_{arch_case}"
    opt_dir = tmp_path / f"opt_{arch_case}"

    legacy_eng = TrainingEngine(
        config=legacy_cfg,
        fold=fold,
        temporal_layer_dir=temporal_dir,
        entropy_layer_dir=entropy_dir,
        output_dir=legacy_dir,
        seed_manager=SeedManager.from_master_seed(42, split_seed=42, train_seed=42),
        device="cpu",
    )
    legacy_sum = legacy_eng.run(resume=False)

    shared_cache = SharedRecordTensorCache()
    opt_eng = TrainingEngine(
        config=opt_cfg,
        fold=fold,
        temporal_layer_dir=temporal_dir,
        entropy_layer_dir=entropy_dir,
        output_dir=opt_dir,
        seed_manager=SeedManager.from_master_seed(42, split_seed=42, train_seed=42),
        device="cpu",
        shared_record_cache=shared_cache,
    )
    opt_sum = opt_eng.run(resume=False)

    assert legacy_sum["config_fingerprint"] == opt_sum["config_fingerprint"]
    assert legacy_sum["n_step_telemetry_logged"] > 0
    assert opt_sum["n_step_telemetry_logged"] == 0
    assert shared_cache.stats()["n_arrays"] > 0
    assert abs(legacy_sum["final_param_l2_norm"] - opt_sum["final_param_l2_norm"]) == 0.0

    for h_leg, h_opt in zip(legacy_sum["training_history"], opt_sum["training_history"]):
        assert abs(h_leg["train_loss"] - h_opt["train_loss"]) == 0.0
        assert abs(h_leg["inner_val_loss"] - h_opt["inner_val_loss"]) == 0.0

    best_diff = _max_state_dict_abs_diff(
        legacy_dir / "checkpoints" / "best_inner_val.pt",
        opt_dir / "checkpoints" / "best_inner_val.pt",
    )
    latest_diff = _max_state_dict_abs_diff(
        Path(legacy_sum["latest_checkpoint_path"]),
        Path(opt_sum["latest_checkpoint_path"]),
    )
    assert best_diff == 0.0
    assert latest_diff == 0.0

    # Verify single-sync _flatten_model_param_norm matches naive per-parameter loop
    probe_model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    naive_norm = float(
        np.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in probe_model.parameters()))
    )
    fast_norm = _flatten_model_param_norm(probe_model)
    assert abs(fast_norm - naive_norm) < 1e-6


# ---------------------------------------------------------------------------
# 2. Bit-Exact Streaming Inference Parity (2D Continuous & 4D Multiband)
# ---------------------------------------------------------------------------


def test_02_bit_exact_streaming_inference_and_cache_fallback(tmp_path: Path) -> None:
    ws = _build_branch_b_mini_workspace(tmp_path)
    reader = CanonicalSplitReader(
        split_manifest_path=ws["split_manifest"],
        records_manifest_path=ws["records_json"],
        seizure_events_path=ws["events_csv"],
    )
    fold = reader.load_fold(0)

    # 2A. Bit-exact per_window_zscore_batch_3d vs stacked per_window_zscore_2d
    rng = np.random.default_rng(77)
    batch_bct = rng.normal(5.0, 12.0, size=(16, 22, 1280)).astype(np.float32)
    ref_z = np.stack([per_window_zscore_2d(batch_bct[i], eps=1e-6) for i in range(16)], axis=0)
    vec_z = per_window_zscore_batch_3d(batch_bct, eps=1e-6)
    assert float(np.max(np.abs(vec_z - ref_z))) == 0.0

    # 2B. Vectorized iter_streaming_record_windows parity on 2D (128 Hz & 256 Hz) + 4D multiband + non-contiguous
    outer_refs = fold.samples_for_role("outer_test", sph_mode="countdown")
    non_contig_refs = outer_refs[::2]  # Exercises fancy-index branch!
    for refs_subset in (outer_refs, non_contig_refs):
        # 2D 128 Hz
        legacy_2d = list(
            iter_streaming_record_windows(
                refs_subset,
                temporal_layer_dir=ws["dir_raw128"],
                branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
                representation_mode=RepresentationMode.RAW_128HZ,
                temporal_array_name="broadband_128hz_uv",
                batch_size=8,
                per_window_zscore_on_raw_256hz=True,
                use_entropy=False,
                preload_to_ram=False,
            )
        )
        shared_c = SharedRecordTensorCache()
        opt_2d = list(
            iter_streaming_record_windows(
                refs_subset,
                temporal_layer_dir=ws["dir_raw128"],
                branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
                representation_mode=RepresentationMode.RAW_128HZ,
                temporal_array_name="broadband_128hz_uv",
                batch_size=8,
                per_window_zscore_on_raw_256hz=True,
                use_entropy=False,
                shared_cache=shared_c,
                preload_to_ram=True,
            )
        )
        assert len(legacy_2d) == len(opt_2d)
        for ch_l, ch_o in zip(legacy_2d, opt_2d):
            diff_t = float((ch_l["inputs"]["temporal"] - ch_o["inputs"]["temporal"]).abs().max().item())
            assert diff_t == 0.0
            assert ch_l["window_ids"] == ch_o["window_ids"]

        # 2D 256 Hz
        ds_256 = EEGWindowDataset(
            refs_subset,
            temporal_layer_dir=ws["dir_raw256"],
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.RAW_256HZ,
            temporal_array_name="filtered_eeg_uv",
            per_window_zscore_on_raw_256hz=True,
            use_entropy=False,
            preload_to_ram=False,
        )
        ref_256 = torch.stack([ds_256[i]["inputs"]["temporal"] for i in range(len(ds_256))], dim=0)
        ds_256.close()
        vec_256_chunks = list(
            iter_streaming_record_windows(
                refs_subset,
                temporal_layer_dir=ws["dir_raw256"],
                branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
                representation_mode=RepresentationMode.RAW_256HZ,
                temporal_array_name="filtered_eeg_uv",
                batch_size=8,
                per_window_zscore_on_raw_256hz=True,
                use_entropy=False,
                shared_cache=shared_c,
                preload_to_ram=True,
            )
        )
        vec_256 = torch.cat([c["inputs"]["temporal"] for c in vec_256_chunks], dim=0)
        assert float((vec_256 - ref_256).abs().max().item()) == 0.0

        # 4D Multiband + Entropy + RobustEntropyNormalizer
        norm = RobustEntropyNormalizer().fit(
            rng.uniform(0.1, 2.0, size=(32, ws["n_channels"] * 3)).astype(np.float32)
        )
        ds_mb = EEGWindowDataset(
            refs_subset,
            temporal_layer_dir=ws["dir_mb128"],
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            temporal_array_name="X_multiband",
            entropy_layer_dir=ws["dir_ent"],
            entropy_normalizer=norm,
            use_entropy=True,
            preload_to_ram=False,
        )
        ref_mb_t = torch.stack([ds_mb[i]["inputs"]["temporal"] for i in range(len(ds_mb))], dim=0)
        ref_mb_e = torch.stack([ds_mb[i]["inputs"]["entropy"] for i in range(len(ds_mb))], dim=0)
        ds_mb.close()

        vec_mb_chunks = list(
            iter_streaming_record_windows(
                refs_subset,
                temporal_layer_dir=ws["dir_mb128"],
                branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
                representation_mode=RepresentationMode.MULTIBAND_128HZ,
                temporal_array_name="X_multiband",
                entropy_layer_dir=ws["dir_ent"],
                entropy_normalizer=norm,
                batch_size=8,
                use_entropy=True,
                shared_cache=shared_c,
                preload_to_ram=True,
            )
        )
        vec_mb_t = torch.cat([c["inputs"]["temporal"] for c in vec_mb_chunks], dim=0)
        vec_mb_e = torch.cat([c["inputs"]["entropy"] for c in vec_mb_chunks], dim=0)
        assert float((vec_mb_t - ref_mb_t).abs().max().item()) == 0.0
        assert float((vec_mb_e - ref_mb_e).abs().max().item()) == 0.0

    # 2C. Full StreamingInferenceEngine logit & prediction parity (legacy memmap vs RAM cache + zero-budget fallback)
    train_dir = tmp_path / "train_inf_parity"
    tr_cfg = TrainingEngineConfig(
        experiment_id="inf_parity_tcn",
        branch="branch_b",
        model_cfg={
            "model_id": "cnn_tcn",
            "n_bands": 5,
            "n_channels": ws["n_channels"],
            "use_entropy": True,
            "tcn_channels": 16,
            "causal_padding": True,
        },
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        temporal_array_name="X_multiband",
        representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING.value,
        use_entropy=True,
        record_step_telemetry=False,
        preload_records_to_ram=True,
    )
    TrainingEngine(
        config=tr_cfg,
        fold=fold,
        temporal_layer_dir=ws["dir_mb128"],
        entropy_layer_dir=ws["dir_ent"],
        output_dir=train_dir,
        seed_manager=SeedManager.from_master_seed(42, split_seed=42, train_seed=42),
        device="cpu",
    ).run(resume=False)
    ckpt = train_dir / "checkpoints" / "best_inner_val.pt"

    inf_legacy_dir = tmp_path / "inf_legacy"
    inf_opt_dir = tmp_path / "inf_opt"
    inf_zero_budget_dir = tmp_path / "inf_zero_budget"

    StreamingInferenceEngine(
        config=StreamingInferenceConfig(
            experiment_id="inf_parity_tcn",
            branch="branch_b",
            batch_size=8,
            temporal_array_name="X_multiband",
            representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING.value,
            preload_records_to_ram=False,
        ),
        fold=fold,
        checkpoint_path=ckpt,
        temporal_layer_dir=ws["dir_mb128"],
        entropy_layer_dir=ws["dir_ent"],
        output_dir=inf_legacy_dir,
        device="cpu",
    ).run(resume=False)

    inf_cache = SharedRecordTensorCache()
    StreamingInferenceEngine(
        config=StreamingInferenceConfig(
            experiment_id="inf_parity_tcn",
            branch="branch_b",
            batch_size=8,
            temporal_array_name="X_multiband",
            representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING.value,
            preload_records_to_ram=True,
        ),
        fold=fold,
        checkpoint_path=ckpt,
        temporal_layer_dir=ws["dir_mb128"],
        entropy_layer_dir=ws["dir_ent"],
        output_dir=inf_opt_dir,
        device="cpu",
        shared_record_cache=inf_cache,
    ).run(resume=False)

    zero_budget_cache = SharedRecordTensorCache(max_ram_bytes=0)
    StreamingInferenceEngine(
        config=StreamingInferenceConfig(
            experiment_id="inf_parity_tcn",
            branch="branch_b",
            batch_size=8,
            temporal_array_name="X_multiband",
            representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING.value,
            preload_records_to_ram=True,
        ),
        fold=fold,
        checkpoint_path=ckpt,
        temporal_layer_dir=ws["dir_mb128"],
        entropy_layer_dir=ws["dir_ent"],
        output_dir=inf_zero_budget_dir,
        device="cpu",
        shared_record_cache=zero_budget_cache,
    ).run(resume=False)

    assert inf_cache.stats()["n_arrays"] > 0
    assert zero_budget_cache.stats()["budget_fallbacks"] > 0

    npz_l = np.load(inf_legacy_dir / "predictions.npz")
    npz_o = np.load(inf_opt_dir / "predictions.npz")
    npz_z = np.load(inf_zero_budget_dir / "predictions.npz")
    assert float(np.max(np.abs(npz_l["raw_logit"] - npz_o["raw_logit"]))) == 0.0
    assert float(np.max(np.abs(npz_l["raw_prediction"] - npz_o["raw_prediction"]))) == 0.0
    assert float(np.max(np.abs(npz_l["raw_logit"] - npz_z["raw_logit"]))) == 0.0
    assert float(np.max(np.abs(npz_l["raw_prediction"] - npz_z["raw_prediction"]))) == 0.0


# ---------------------------------------------------------------------------
# 3. Bit-Exact Parallel Numba Entropy Parity & Fingerprint Preservation
# ---------------------------------------------------------------------------


def test_03_parallel_entropy_bit_exact_and_jit_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fingerprint invariance: parallel_channels MUST NOT appear in to_dict()
    cfg_default = EntropyConfig()
    cfg_serial = EntropyConfig(parallel_channels=False)
    assert "parallel_channels" not in cfg_default.to_dict()
    assert cfg_default.to_dict() == cfg_serial.to_dict()
    assert EntropyConfig.from_dict({"parallel_channels": False}).parallel_channels is False

    # Warm up both serial & parallel Numba kernels
    warmup_entropy_jit(include_parallel=True)

    # Bit-exactness on realistic (1, 22, 2560) and (3, 22, 2560) EEG windows
    rng = np.random.default_rng(2026)
    for shape in ((1, 22, 2560), (3, 22, 2560)):
        windows = rng.normal(0.0, 40.0, size=shape).astype(np.float32)
        # Include one flat channel to verify std==0 edge case parity!
        windows[:, 0, :] = 12.5
        out_ser = compute_entropy_batch_fast(windows, cfg_default, parallel=False)
        out_par = compute_entropy_batch_fast(windows, cfg_default, parallel=True)
        for key, attr in (("SE", "se"), ("SPE", "spe"), ("PE", "pe")):
            diff = float(np.max(np.abs(getattr(out_ser, attr) - getattr(out_par, attr))))
            assert diff == 0.0, f"Parallel entropy mismatch on {key} for shape {shape}: {diff}"

    # Verify oversubscription guard when NUMBA_NUM_THREADS=1
    monkeypatch.setenv("NUMBA_NUM_THREADS", "1")
    assert _should_use_parallel_entropy(22, cfg_parallel=True) is False
    monkeypatch.delenv("NUMBA_NUM_THREADS", raising=False)

    # Verify CausalStreamingEngine.__init__ invokes warmup_entropy_jit when use_entropy=True
    called: list[bool] = []
    import src.streaming.engine as streaming_eng_mod

    orig_warmup = streaming_eng_mod.warmup_entropy_jit

    def _spy_warmup(*args: Any, **kwargs: Any) -> float:
        called.append(True)
        return orig_warmup(*args, **kwargs)

    monkeypatch.setattr(streaming_eng_mod, "warmup_entropy_jit", _spy_warmup)
    from src.models import build_model_from_config

    dummy_model = build_model_from_config(
        {"model_id": "eeg_vit", "n_bands": 1, "n_channels": 4, "use_entropy": True, "temporal_sfreq_hz": 256.0, "d_model": 16, "n_heads": 2, "n_layers": 1}
    )
    CausalStreamingEngine(
        config=CausalStreamingEngineConfig(
            n_channels=4,
            sfreq_hz=256.0,
            representation_mode="raw_256hz",
            use_entropy=True,
            device="cpu",
        ),
        model=dummy_model,
    )
    assert len(called) == 1


# ---------------------------------------------------------------------------
# 4. Pre-Flight Bug Fixes (BUG-P06-01..04) & --in-process Multi-Fold Parity
# ---------------------------------------------------------------------------


def test_04_preflight_bug_fixes_and_in_process_suite_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _build_branch_b_mini_workspace(tmp_path)

    # BUG-P06-01: `--representation-mode raw_128hz` accepted across all 3 CLI parsers
    from scripts.run_inference import build_arg_parser as inf_parser, execute_inference_cli
    from scripts.run_phase05_suite import build_arg_parser as suite_parser, main as suite_main
    from scripts.run_phase06_branch_b import action_train_eval_b, action_zero_shot_a_to_b, build_arg_parser as p06_parser
    from scripts.run_training import build_arg_parser as train_parser, execute_training_cli

    assert train_parser().parse_args(["--representation-mode", "raw_128hz"]).representation_mode == "raw_128hz"
    assert (
        inf_parser()
        .parse_args(["--checkpoint", "a.pt", "--output-dir", "o", "--representation-mode", "raw_128hz"])
        .representation_mode
        == "raw_128hz"
    )
    assert (
        suite_parser()
        .parse_args(["--mode", "locked-experiment", "--representation-mode", "raw_128hz"])
        .representation_mode
        == "raw_128hz"
    )

    # BUG-P06-02 & BUG-P06-04: YAML with `entropy_layer_rel: null`, `use_entropy: false`, `raw_128hz`,
    # and distinct `filter_family` values (`scipy_minphase_fir_same_mag_v1` vs `scipy_sosfilt_iir_butter4_notch_v1`)
    b1_cfg_yaml = tmp_path / "b1_raw128_null_entropy.yaml"
    b1_cfg_dict = {
        "experiment_id": "test_p06_b1_raw128",
        "branch": "branch_b",
        "paths": {
            "cache_dir": str(ws["cache_root"]),
            "temporal_layer_rel": ws["rel_raw128"],
            "entropy_layer_rel": None,
            "split_manifest": str(ws["split_manifest"]),
            "records_json": str(ws["records_json"]),
            "events_csv": str(ws["events_csv"]),
            "artifacts_dir": str(tmp_path / "artifacts"),
        },
        "dataset": {
            "patient_id": ws["patient_id"],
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
            "n_channels": ws["n_channels"],
            "use_entropy": False,
            "temporal_sfreq_hz": 128.0,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 1,
        },
        "training": {
            "epochs": 1,
            "batch_size": 8,
            "eval_batch_size": 8,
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
            "batch_size": 8,
            "sph_mode": "countdown",
            "use_best_model_state": True,
            "roles": ["inner_validation", "calibration", "outer_test"],
        },
    }
    b1_cfg_yaml.write_text(yaml.safe_dump(b1_cfg_dict, sort_keys=False), encoding="utf-8")

    # Run training CLI with IIR vs FIR filter_family -> BUG-P06-02 (null entropy) + BUG-P06-04 (distinct semantic fp!)
    out_iir = tmp_path / "train_iir"
    out_fir = tmp_path / "train_fir"
    rc_iir, sum_iir = execute_training_cli(
        [
            "--config", str(b1_cfg_yaml),
            "--fold", "0",
            "--output-dir", str(out_iir),
            "--device", "cpu",
            "--no-strict-env",
            "--filter-family", "scipy_sosfilt_iir_butter4_notch_v1",
        ],
        print_json=False,
    )
    rc_fir, sum_fir = execute_training_cli(
        [
            "--config", str(b1_cfg_yaml),
            "--fold", "0",
            "--output-dir", str(out_fir),
            "--device", "cpu",
            "--no-strict-env",
            "--filter-family", "scipy_minphase_fir_same_mag_v1",
        ],
        print_json=False,
    )
    assert rc_iir == 0 and rc_fir == 0
    assert sum_iir["preprocessing_semantic_spec"]["filter_family"] == "scipy_sosfilt_iir_butter4_notch_v1"
    assert sum_fir["preprocessing_semantic_spec"]["filter_family"] == "scipy_minphase_fir_same_mag_v1"
    assert sum_iir["preprocessing_semantic_fingerprint"] != sum_fir["preprocessing_semantic_fingerprint"]

    # Run inference CLI with null entropy_layer_rel + verify checkpoint filter_family propagation
    inf_fir_dir = tmp_path / "inf_fir"
    rc_inf, _ = execute_inference_cli(
        [
            "--checkpoint", str(out_fir / "checkpoints" / "best_inner_val.pt"),
            "--config", str(b1_cfg_yaml),
            "--fold", "0",
            "--output-dir", str(inf_fir_dir),
            "--device", "cpu",
            "--filter-family", "scipy_minphase_fir_same_mag_v1",
        ],
        print_json=False,
    )
    assert rc_inf == 0
    assert (inf_fir_dir / "predictions.npz").is_file()

    # BUG-P06-03: action_zero_shot_a_to_b on 128 Hz continuous 2D shards past midpoint + Branch B provenance guard
    exp_a_dir = tmp_path / "exp_a_mock"
    for fid in (0, 1):
        rc_f, _ = execute_training_cli(
            [
                "--config", str(b1_cfg_yaml),
                "--fold", str(fid),
                "--output-dir", str(exp_a_dir / f"fold_{fid}_seed_42"),
                "--device", "cpu",
                "--no-strict-env",
            ],
            print_json=False,
        )
        assert rc_f == 0

    zs_out = tmp_path / "zero_shot_out"
    zs_args = p06_parser().parse_args(
        [
            "--action", "zero-shot-a-to-b",
            "--patient-id", ws["patient_id"],
            "--split-manifest", str(ws["split_manifest"]),
            "--records-json", str(ws["records_json"]),
            "--events-csv", str(ws["events_csv"]),
            "--eval-config", str(ws["eval_yaml"]),
            "--branch-a-exp-dir", str(exp_a_dir),
            "--branch-b-temporal-dir", str(ws["dir_raw128"]),
            "--temporal-array-name", "broadband_128hz_uv",
            "--folds", "0,1",
            "--methods", "apt,ltt,ltt_heuristic",
            "--batch-size", "8",
            "--device", "cpu",
            "--output-dir", str(zs_out),
        ]
    )
    zs_receipt = action_zero_shot_a_to_b(zs_args)
    assert zs_receipt["zero_retraining_verified"] is True
    assert zs_receipt["branch_b_provenance_verified"] is True
    assert set(zs_receipt["by_method"].keys()) == {"apt", "ltt", "ltt_heuristic"}
    assert len(zs_receipt["per_fold"]) == 2

    # Verify Branch A non-causal shard is HARD-REJECTED by action_zero_shot_a_to_b!
    bad_zs_args = p06_parser().parse_args(
        [
            "--action", "zero-shot-a-to-b",
            "--patient-id", ws["patient_id"],
            "--split-manifest", str(ws["split_manifest"]),
            "--records-json", str(ws["records_json"]),
            "--events-csv", str(ws["events_csv"]),
            "--eval-config", str(ws["eval_yaml"]),
            "--branch-a-exp-dir", str(exp_a_dir),
            "--branch-b-temporal-dir", str(ws["dir_branch_a_bad"]),
            "--temporal-array-name", "broadband_128hz_uv",
            "--folds", "0",
            "--device", "cpu",
            "--output-dir", str(zs_out),
        ]
    )
    with pytest.raises(BranchProvenanceError):
        action_zero_shot_a_to_b(bad_zs_args)

    # Opt 4: `--in-process` vs subprocess bit-exact parity across 2 folds via run_phase05_suite.py
    sub_suite_dir = tmp_path / "suite_subprocess"
    inp_suite_dir = tmp_path / "suite_in_process"

    sub_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_deterministic.py"),
        "--seed", "42",
        "--",
        str(REPO_ROOT / "scripts" / "run_phase05_suite.py"),
        "--mode", "locked-experiment",
        "--config", str(b1_cfg_yaml),
        "--eval-config", str(ws["eval_yaml"]),
        "--folds", "0,1",
        "--seed", "42",
        "--output-dir", str(sub_suite_dir),
        "--eval-methods", "apt,ltt,ltt_heuristic",
        "--device", "cpu",
        "--no-preload-to-ram",
    ]
    proc_sub = subprocess.run(sub_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc_sub.returncode == 0, f"Subprocess suite failed:\n{proc_sub.stderr}"

    inp_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_deterministic.py"),
        "--seed", "42",
        "--",
        str(REPO_ROOT / "scripts" / "run_phase05_suite.py"),
        "--mode", "locked-experiment",
        "--config", str(b1_cfg_yaml),
        "--eval-config", str(ws["eval_yaml"]),
        "--folds", "0,1",
        "--seed", "42",
        "--output-dir", str(inp_suite_dir),
        "--eval-methods", "apt,ltt,ltt_heuristic",
        "--device", "cpu",
        "--in-process",
        "--preload-to-ram",
    ]
    proc_inp = subprocess.run(inp_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc_inp.returncode == 0, f"In-process suite failed:\n{proc_inp.stderr}"

    inp_summary = json.loads((inp_suite_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert inp_summary["in_process"] is True
    assert inp_summary["shared_cache_stats"]["hits"] > 0

    for fid in (0, 1):
        p_sub = np.load(sub_suite_dir / f"fold_{fid}_seed_42" / "predictions" / "predictions.npz")
        p_inp = np.load(inp_suite_dir / f"fold_{fid}_seed_42" / "predictions" / "predictions.npz")
        assert float(np.max(np.abs(p_sub["raw_logit"] - p_inp["raw_logit"]))) == 0.0
        assert float(np.max(np.abs(p_sub["raw_prediction"] - p_inp["raw_prediction"]))) == 0.0
        s_sub = json.loads((sub_suite_dir / f"fold_{fid}_seed_42" / "training_summary.json").read_text(encoding="utf-8"))
        s_inp = json.loads((inp_suite_dir / f"fold_{fid}_seed_42" / "training_summary.json").read_text(encoding="utf-8"))
        assert abs(s_sub["final_param_l2_norm"] - s_inp["final_param_l2_norm"]) == 0.0

    # Verify action_train_eval_b --in-process --dry-run builds canonical flags wrapped in run_deterministic.py
    te_args = p06_parser().parse_args(
        [
            "--action", "train-eval-b",
            "--baseline-id", "B1",
            "--train-config", str(b1_cfg_yaml),
            "--eval-config", str(ws["eval_yaml"]),
            "--seeds", "42,123",
            "--folds", "0,1",
            "--methods", "apt,ltt,ltt_heuristic",
            "--in-process",
            "--dry-run",
            "--output-dir", str(tmp_path / "train_eval_dry"),
        ]
    )
    te_receipt = action_train_eval_b(te_args)
    assert len(te_receipt["runs"]) == 2
    for run_item, expected_seed in zip(te_receipt["runs"], (42, 123)):
        cmd = run_item["dry_run_cmd"]
        assert any("run_deterministic.py" in tok for tok in cmd)
        assert "--config" in cmd and "--train-config" not in cmd
        assert "--eval-methods" in cmd and "--methods" not in cmd
        assert "--in-process" in cmd
        assert str(expected_seed) in cmd
