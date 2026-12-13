"""Phase 06.1 Wave 1 tests: trained-model CLI, 13-checkpoint cache-vs-streaming audit, headline verifier & notebook (`Sections 1-4, 6`)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest
import yaml

from scripts.run_phase06_branch_b import (
    PHASE06_BASELINE_CONFIGS,
    _stamp_honest_pacing_metadata,
    compare_matched_a_vs_b_summaries,
    main as phase06_cli_main,
    resolve_trained_fold_dir,
)
from src.data.manifest import write_records_json, write_seizure_events_csv
from src.data.schema import (
    ChannelMappingSpec,
    RecordMetadata,
    SeizureEvent,
)
from src.data.timeline import build_patient_timeline
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.preprocessing.branch_b_pipeline import BranchBPipelineConfig, build_branch_b_causal_caches
from src.preprocessing.causal_dsp import (
    CAUSAL_ZERO_LOOKAHEAD_TAG,
    CausalOnlineNormalizerConfig,
)
from src.preprocessing.dsp_parity import BRANCH_NEUTRAL_RAW_TAG
from src.preprocessing.storage import CacheLayout, write_shard_atomic
from src.training.engine import TrainingEngine, TrainingEngineConfig
from src.training.inference import StreamingInferenceConfig, StreamingInferenceEngine
from src.repro.seed import SeedManager
from src.training.split_reader import CanonicalSplitReader

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_tiny_trained_branch_b_b2_s2_workspace(tmp_path: Path) -> dict[str, Any]:
    """Create a lightweight 2-fold B2_S2 (128 Hz causal EWMA, zero-entropy EEG-ViT) workspace."""
    patient_id = "syn061"
    sfreq = 256.0
    n_ch = 4
    ch_names = ("CH0", "CH1", "CH2", "CH3")
    dur_s = 120.0
    n_samp = int(dur_s * sfreq)
    cache_root = tmp_path / "cache"
    layout = CacheLayout(cache_root)
    l1_dir = layout.layer1_dir(patient_id)
    l1_dir.mkdir(parents=True, exist_ok=True)

    # 8 chronological records (2 seizures on rec_01 and rec_05; rec_00->rec_01 is 0.0 s contiguous!)
    start_times = [
        ("00:00:00", "00:02:00"),  # rec_00 (interictal)
        ("00:02:00", "00:04:00"),  # rec_01 (seizure 1 @ 65..80s -> ictal/postictal + preictal!)
        ("00:10:00", "00:12:00"),  # rec_02 (interictal)
        ("00:15:00", "00:17:00"),  # rec_03 (interictal)
        ("00:20:00", "00:22:00"),  # rec_04 (interictal)
        ("00:25:00", "00:27:00"),  # rec_05 (seizure 2 @ 65..80s)
        ("00:35:00", "00:37:00"),  # rec_06 (interictal)
        ("00:40:00", "00:42:00"),  # rec_07 (interictal)
    ]
    seizure_rec_idxs = {1, 5}
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    rng = np.random.default_rng(1234)
    t_arr = np.arange(n_samp, dtype=np.float64) / sfreq

    for idx, (hms0, hms1) in enumerate(start_times):
        rid = f"{patient_id}_rec_{idx:02d}"
        fn = f"{rid}.edf"
        has_sz = idx in seizure_rec_idxs
        raw_uv = np.zeros((n_ch, n_samp), dtype=np.float32)
        for c in range(n_ch):
            sig = (
                20.0 * np.sin(2.0 * math.pi * (8.5 + 0.4 * c) * t_arr)
                + 8.0 * np.sin(2.0 * math.pi * 22.0 * t_arr + 0.2 * c)
                + rng.normal(0.0, 4.0, size=n_samp)
            )
            if has_sz:
                # Subtle preictal + strong ictal burst at 65..80s
                sig[int(20 * sfreq) : int(65 * sfreq)] += 15.0 * np.sin(
                    2.0 * math.pi * 14.0 * t_arr[int(20 * sfreq) : int(65 * sfreq)]
                )
                sig[int(65 * sfreq) : int(80 * sfreq)] += 80.0 * np.sin(
                    2.0 * math.pi * 6.0 * t_arr[int(65 * sfreq) : int(80 * sfreq)]
                )
            raw_uv[c] = sig.astype(np.float32)

        write_shard_atomic(
            l1_dir,
            layer="layer1_shared_raw",
            patient_id=patient_id,
            record_id=rid,
            filename=fn,
            causality_tag=BRANCH_NEUTRAL_RAW_TAG,
            fingerprint=f"fp_l1_{rid}",
            upstream_fingerprint=f"sha_edf_{rid}",
            arrays={"eeg": raw_uv},
            extra={
                "sfreq_hz": sfreq,
                "channel_mapping_id": "syn_map_4ch",
                "canonical_channels": list(ch_names),
                "unit": "uV",
            },
        )
        records.append(
            RecordMetadata(
                record_id=rid,
                patient_id=patient_id,
                filename=fn,
                relative_path=fn,
                byte_size=n_samp * n_ch * 2,
                sha256=f"{idx:064x}",
                edf_start_date="01.01.20",
                edf_start_time=hms0.replace(":", "."),
                edf_start_iso=f"2020-01-01T{hms0}",
                summary_start_time=hms0,
                summary_end_time=hms1,
                n_records=int(dur_s),
                record_duration_s=1.0,
                edf_duration_s=dur_s,
                summary_duration_s=dur_s,
                duration_mismatch_s=0.0,
                sampling_rate_hz=sfreq,
                n_samples=n_samp,
                n_raw_channels=n_ch,
                raw_channel_names=ch_names,
                n_canonical_channels=n_ch,
                channel_mapping_id="syn_map_4ch",
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
            )
        )
        if has_sz:
            ev_num = len(events) + 1
            events.append(
                SeizureEvent(
                    event_id=f"{patient_id}_evt_{ev_num:02d}",
                    patient_id=patient_id,
                    record_id=rid,
                    filename=fn,
                    seizure_index_in_file=1,
                    file_onset_s=65.0,
                    file_offset_s=80.0,
                    patient_onset_s=None,
                    patient_offset_s=None,
                )
            )

    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    records_json = tmp_path / f"{patient_id}_records.json"
    events_csv = tmp_path / f"{patient_id}_seizure_events.csv"
    split_json = tmp_path / f"{patient_id}_split_manifest_A1.json"
    write_records_json(records_json, records)
    write_seizure_events_csv(events_csv, timeline.seizure_events)

    # Custom clean 2-fold A1 split manifest mirroring real chb01_split_manifest_A1.json schema
    split_manifest = {
        "schema_version": "1.0.0",
        "patient_id": patient_id,
        "protocol_id": "A1",
        "preictal_horizon_s": 50.0,
        "sph_s": 10.0,
        "post_ictal_s": 15.0,
        "split_seed": 42,
        "folds": [
            {
                "fold_id": 0,
                "roles": {
                    "fit_train": {
                        "record_ids": [f"{patient_id}_rec_05", f"{patient_id}_rec_02", f"{patient_id}_rec_03"],
                        "filenames": [f"{patient_id}_rec_05.edf", f"{patient_id}_rec_02.edf", f"{patient_id}_rec_03.edf"],
                        "event_ids": [f"{patient_id}_evt_02"],
                        "dependency_group_ids": ["grp_02"],
                    },
                    "inner_validation": {
                        "record_ids": [f"{patient_id}_rec_04"],
                        "filenames": [f"{patient_id}_rec_04.edf"],
                        "event_ids": [],
                        "dependency_group_ids": [],
                    },
                    "calibration": {
                        "record_ids": [f"{patient_id}_rec_06", f"{patient_id}_rec_07"],
                        "filenames": [f"{patient_id}_rec_06.edf", f"{patient_id}_rec_07.edf"],
                        "event_ids": [],
                        "dependency_group_ids": [],
                    },
                    "outer_test": {
                        "record_ids": [f"{patient_id}_rec_00", f"{patient_id}_rec_01"],
                        "filenames": [f"{patient_id}_rec_00.edf", f"{patient_id}_rec_01.edf"],
                        "event_ids": [f"{patient_id}_evt_01"],
                        "dependency_group_ids": ["grp_01"],
                    },
                },
            },
            {
                "fold_id": 1,
                "roles": {
                    "fit_train": {
                        "record_ids": [f"{patient_id}_rec_00", f"{patient_id}_rec_01", f"{patient_id}_rec_02"],
                        "filenames": [f"{patient_id}_rec_00.edf", f"{patient_id}_rec_01.edf", f"{patient_id}_rec_02.edf"],
                        "event_ids": [f"{patient_id}_evt_01"],
                        "dependency_group_ids": ["grp_01"],
                    },
                    "inner_validation": {
                        "record_ids": [f"{patient_id}_rec_03"],
                        "filenames": [f"{patient_id}_rec_03.edf"],
                        "event_ids": [],
                        "dependency_group_ids": [],
                    },
                    "calibration": {
                        "record_ids": [f"{patient_id}_rec_04", f"{patient_id}_rec_06"],
                        "filenames": [f"{patient_id}_rec_04.edf", f"{patient_id}_rec_06.edf"],
                        "event_ids": [],
                        "dependency_group_ids": [],
                    },
                    "outer_test": {
                        "record_ids": [f"{patient_id}_rec_05", f"{patient_id}_rec_07"],
                        "filenames": [f"{patient_id}_rec_05.edf", f"{patient_id}_rec_07.edf"],
                        "event_ids": [f"{patient_id}_evt_02"],
                        "dependency_group_ids": ["grp_02"],
                    },
                },
            },
        ],
    }
    split_json.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    # Build canonical Branch B causal broadband 128 Hz + EWMA cache shards
    ewma_tag = "B_causal_broadband_128hz_ewma"
    b_cfg = BranchBPipelineConfig(
        patient_id=patient_id,
        cache_root=cache_root,
        online_norm_cfg=CausalOnlineNormalizerConfig(
            mode="ewma",
            sfreq=128.0,
            ewma_tau_s=30.0,
            eps=1e-6,
            clip_z=10.0,
            min_warmup_samples=16,
        ),
        continuity_policy="physical_stream_continuity",
        n_workers=1,
        resume=False,
        build_broadband_256hz=True,
        build_broadband_128hz=True,
        build_multiband_128hz=False,
        build_entropy=False,
        layer2_128hz_tag=ewma_tag,
    )
    build_branch_b_causal_caches(records, b_cfg)

    # Materialize EWMA-normalized 128 Hz shards directly if branch_b_pipeline wrote raw 128 Hz
    from src.preprocessing.causal_dsp import CausalOnlineNormalizer

    l2_ewma_dir = layout.layer2_dir(patient_id, branch="branch_b", filter_tag=ewma_tag)
    # Apply exact CausalOnlineNormalizer along contiguous chains onto filtered_eeg_128hz_uv
    norm = CausalOnlineNormalizer(
        CausalOnlineNormalizerConfig(mode="ewma", sfreq=128.0, ewma_tau_s=30.0, eps=1e-6, clip_z=10.0, min_warmup_samples=16)
    )
    prev_end_s: float | None = None
    for tr in timeline.records:
        rid = str(tr.record_id)
        if prev_end_s is not None and (float(tr.patient_start_s) - prev_end_s) > 0.05:
            norm.reset()
        meta = json.loads((l2_ewma_dir / f"{rid}.meta.json").read_text(encoding="utf-8"))
        arr_raw = np.load(l2_ewma_dir / meta["arrays"]["filtered_eeg_128hz_uv"]["filename"], allow_pickle=False)
        arr_ewma = norm.process_chunk(arr_raw.astype(np.float64)).astype(np.float32)
        write_shard_atomic(
            l2_ewma_dir,
            layer="layer2_branch_b_broadband_128hz_ewma",
            patient_id=patient_id,
            record_id=rid,
            filename=tr.filename,
            causality_tag=CAUSAL_ZERO_LOOKAHEAD_TAG,
            fingerprint=f"fp_ewma_{rid}",
            upstream_fingerprint=f"fp_l1_{rid}",
            arrays={"filtered_eeg_128hz_uv": arr_ewma},
            extra={
                **dict(meta.get("extra", {})),
                "sfreq_hz": 128.0,
                "normalization_semantics": "causal_online_ewma_reset_at_gaps",
                "ewma_tau_s": 30.0,
                "ewma_clip_z": 10.0,
                "ewma_min_warmup_samples": 16,
            },
        )
        prev_end_s = float(tr.patient_end_s)

    model_cfg = {
        "model_id": "eeg_vit",
        "n_bands": 1,
        "n_channels": n_ch,
        "entropy_dim": 3 * n_ch,
        "use_entropy": False,
        "temporal_sfreq_hz": 128.0,
        "stft_freq_res_hz": 2.0,
        "stft_hop_s": 0.125,
        "stft_pad_mode": "constant",
        "spec_freq_bins": 36,
        "spec_time_frames": 80,
        "d_model": 16,
        "n_layers": 1,
        "n_heads": 2,
        "ffn_dim": 32,
        "temporal_proj_dim": 16,
        "fusion_hidden": 16,
    }
    train_yaml = tmp_path / "b2_s2_tiny.yaml"
    train_cfg_dict = {
        "schema_version": "6.0.0",
        "preprocessing_contract_version": "6.0.0",
        "experiment_id": "phase06_1_tiny_b2_s2_syn",
        "branch": "branch_b",
        "baseline_code": "B2_S2",
        "paths": {
            "raw_data_dir": str(tmp_path / "raw_edfs"),
            "split_manifest": str(split_json),
            "records_json": str(records_json),
            "events_csv": str(events_csv),
            "cache_dir": str(cache_root),
            "temporal_layer_rel": f"branch_b/{ewma_tag}/{patient_id}",
            "entropy_layer_rel": None,
        },
        "dataset": {
            "name": "SYN",
            "patient_id": patient_id,
            "protocol_id": "A1",
            "n_folds": 2,
            "expected_sfreq_hz": 256.0,
            "temporal_sfreq_hz": 128.0,
            "window_s": 10.0,
            "step_s": 5.0,
            "preictal_horizon_s": 50.0,
            "sph_s": 10.0,
            "post_ictal_s": 15.0,
            "label_smooth": 0.03,
            "branch_mode": "branch_b_causal_streaming",
            "filter_causality": "causal_forward_only",
            "filter_family": "scipy_sosfilt_iir_butter4_notch_v1",
            "resampling_semantics": "causal_fir_hamming41_56hz_stateful_polyphase_2x",
            "normalization_semantics": "causal_online_ewma_reset_at_gaps",
            "representation_mode": "raw_128hz",
            "temporal_array_name": "filtered_eeg_128hz_uv",
            "per_window_zscore_on_raw_256hz": False,
            "ewma_tau_s": 30.0,
            "ewma_eps": 1e-6,
            "ewma_clip_z": 10.0,
            "ewma_min_warmup_samples": 16,
        },
        "reproducibility": {"master_seed": 42, "split_seed": 42, "train_seed": 42},
        "model": model_cfg,
        "training": {
            "epochs": 1,
            "batch_size": 16,
            "eval_batch_size": 32,
            "sph_mode": "exclude",
            "imbalance_policy": "epoch_resampled_2to1",
            "augmentation_version": None,
            "use_entropy": False,
            "optimizer_name": "adamw",
            "lr_init": 1e-3,
            "weight_decay": 1e-4,
            "loss": {"name": "SOPFocusedPairwiseRankHuberLoss"},
        },
    }
    train_yaml.write_text(yaml.safe_dump(train_cfg_dict, sort_keys=False), encoding="utf-8")

    eval_yaml = tmp_path / "eval_tiny.yaml"
    eval_yaml.write_text(
        yaml.safe_dump(
            {
                "protocol": {"window_ranking_sph_mode": "exclude"},
                "calibration": {"method": "temperature_scaling", "min_class_n": 3, "min_calibrated_range": 0.01},
                "apt": {"interictal_fa_pct": 10.0, "min_interictal_samples": 5},
                "ltt": {"alpha": 0.05, "delta": 0.10, "block_duration_s": 30.0, "grid_size": 21},
                "alarm_policy": {
                    "fp_thr_on": 0.50,
                    "fp_thr_off": 0.25,
                    "fp_window_s": 20.0,
                    "suppression_s": 30.0,
                    "fp_warmup_policy": "fixed_denominator",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    reader = CanonicalSplitReader(
        split_manifest_path=split_json,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
    )
    suite_dir = tmp_path / "trained_suite" / "A1" / "seed_42"
    suite_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "effective_experiment_config.yaml").write_text(
        train_yaml.read_text(encoding="utf-8"), encoding="utf-8"
    )

    eval_cfg = Phase04EvaluationConfig(
        protocol_id="A1",
        preictal_horizon_s=50.0,
        sph_s=10.0,
        window_s=10.0,
        step_s=5.0,
        calibration_method="temperature_scaling",
        calibration_min_class_n=3,
        calibration_min_range=0.01,
    )
    from dataclasses import replace as dc_replace
    from src.evaluation.apt import APTConfig
    from src.evaluation.ltt import LTTConfig

    eval_cfg = dc_replace(
        eval_cfg,
        apt=APTConfig(
            interictal_fa_pct=10.0,
            min_interictal_samples=5,
            fp_thr_on=0.50,
            fp_thr_off=0.25,
            fp_window_s=20.0,
            step_s=5.0,
            suppression_s=30.0,
        ),
        ltt=LTTConfig(
            alpha=0.05,
            delta=0.10,
            block_duration_s=30.0,
            grid_size=21,
            window_s=10.0,
            step_s=5.0,
            fp_thr_on=0.50,
            fp_thr_off=0.25,
            fp_window_s=20.0,
            suppression_s=30.0,
        ),
    )

    for fid in range(2):
        fold = reader.load_fold(fid)
        f_dir = suite_dir / f"fold_{fid}"
        smgr = SeedManager.from_master_seed(42, split_seed=42, train_seed=42)
        tr_cfg = TrainingEngineConfig(
            experiment_id="phase06_1_tiny_b2_s2_syn",
            branch="branch_b",
            model_cfg=model_cfg,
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
            use_entropy=False,
            representation_mode="raw_128hz",
            temporal_array_name="filtered_eeg_128hz_uv",
            per_window_zscore_on_raw_256hz=False,
            temporal_sfreq_hz=128.0,
        )
        TrainingEngine(
            config=tr_cfg,
            fold=fold,
            temporal_layer_dir=l2_ewma_dir,
            entropy_layer_dir=None,
            output_dir=f_dir,
            seed_manager=smgr,
            device="cpu",
        ).run(resume=False)

        inf_cfg = StreamingInferenceConfig(
            experiment_id="phase06_1_tiny_b2_s2_syn",
            branch="branch_b",
            model_cfg=model_cfg,
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=32,
            sph_mode="countdown",
            seed=42,
            use_entropy=False,
            representation_mode="raw_128hz",
            temporal_array_name="filtered_eeg_128hz_uv",
            per_window_zscore_on_raw_256hz=False,
            temporal_sfreq_hz=128.0,
        )
        StreamingInferenceEngine(
            config=inf_cfg,
            fold=fold,
            checkpoint_path=f_dir / "checkpoints" / "best_inner_val.pt",
            temporal_layer_dir=l2_ewma_dir,
            entropy_layer_dir=None,
            output_dir=f_dir / "predictions",
            device="cpu",
        ).run(resume=False)

        from src.evaluation.validator import PredictionBundleValidator

        bundle = PredictionBundleValidator.validate_directory(
            f_dir / "predictions",
            split_fold=fold,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode="countdown",
            verify_checksums=True,
            strict=True,
        )
        ev_list = [e for e in timeline.seizure_events if str(e.event_id) in set(fold.role_event_ids["outer_test"])]
        Phase04Evaluator(config=eval_cfg, output_dir=f_dir).evaluate_bundle(
            bundle,
            seizure_events=ev_list,
            outer_test_event_ids=fold.role_event_ids["outer_test"],
            methods=("apt", "ltt", "ltt_heuristic"),
            resume=False,
        )

    return {
        "patient_id": patient_id,
        "cache_root": cache_root,
        "records_json": records_json,
        "events_csv": events_csv,
        "split_json": split_json,
        "train_yaml": train_yaml,
        "eval_yaml": eval_yaml,
        "suite_root": tmp_path / "trained_suite",
        "suite_seed_dir": suite_dir,
    }


# ==============================================================================
# TEST 1: B2_S2/B3_S2 CONFIGS, RANDOM-INIT STAMPS & HONEST PACING LABELS
# ==============================================================================
def test_01_b2_s2_b3_s2_configs_random_init_stamps_and_honest_pacing_labels(tmp_path: Path) -> None:
    """Verify all 5 baseline configs, random-init stamping, honest pacing labels, and trained fail-closed guard."""
    for bid in ("B1", "B2", "B2_S2", "B3", "B3_S2"):
        assert bid in PHASE06_BASELINE_CONFIGS
        assert PHASE06_BASELINE_CONFIGS[bid].is_file()

    # Honest pacing metadata helper: 20x vs 1x
    p20 = _stamp_honest_pacing_metadata({"pacing_mode": "wall_clock_paced"}, speedup=20.0)
    assert p20["pacing_label"] == "accelerated_paced_replay_20x"
    assert p20["is_true_1x_wall_clock"] is False
    p1 = _stamp_honest_pacing_metadata({"pacing_mode": "wall_clock_paced"}, speedup=1.0)
    assert p1["pacing_label"] == "true_1x_wall_clock_paced"
    assert p1["is_true_1x_wall_clock"] is True

    # Engineering random-init benchmark stamps predictive_claims_valid=False and accelerated_paced_replay_20x
    out_dir = tmp_path / "bench_eng"
    rc = phase06_cli_main(
        [
            "--action",
            "benchmark-streaming",
            "--streaming-weight-mode",
            "engineering_random_init",
            "--benchmark-baselines",
            "B2_S2,B3_S2",
            "--n-channels",
            "4",
            "--duration-s",
            "20.0",
            "--run-wall-clock-paced",
            "--pacing-speedup-factor",
            "100.0",
            "--paced-max-packets",
            "12",
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    rec_path = out_dir / "p06_i_streaming_latency_benchmark_engineering_random_init_cpu.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["execution_mode"] == "ENGINEERING_BENCHMARK_RANDOM_INIT"
    assert rec["predictive_claims_valid"] is False
    for bid in ("B2_S2", "B3_S2"):
        blk = rec["benchmarks"][bid]
        assert blk["execution_mode"] == "ENGINEERING_BENCHMARK_RANDOM_INIT"
        assert blk["predictive_claims_valid"] is False
        assert blk["wall_clock_paced"]["pacing_label"] == "accelerated_paced_replay_100x"
        assert blk["wall_clock_paced"]["is_true_1x_wall_clock"] is False

    # Trained checkpoint mode MUST fail closed without --trained-fold-dir / --trained-suite-dir
    with pytest.raises(ValueError, match="requires --trained-fold-dir or --trained-suite-dir"):
        phase06_cli_main(
            [
                "--action",
                "benchmark-streaming",
                "--streaming-weight-mode",
                "trained_checkpoint",
                "--n-channels",
                "4",
                "--duration-s",
                "15.0",
                "--output-dir",
                str(tmp_path / "bench_fail"),
            ]
        )


# ==============================================================================
# TEST 2: END-TO-END TRAINED REPLAY, VERIFY-HEADLINE & 13-CHECKPOINT AUDIT
# ==============================================================================
def test_02_trained_streaming_verify_headline_and_13_checkpoint_cache_vs_streaming(tmp_path: Path) -> None:
    """Verify trained benchmark-streaming, verify-trained-headline (9 metrics), and compare-cache-vs-streaming (13 checkpoints)."""
    ws = _build_tiny_trained_branch_b_b2_s2_workspace(tmp_path)

    # 1. Trained-model streaming benchmark via from_trained_fold(...)
    out_bench = tmp_path / "out_trained_bench"
    rc1 = phase06_cli_main(
        [
            "--action",
            "benchmark-streaming",
            "--streaming-weight-mode",
            "trained_checkpoint",
            "--baseline-id",
            "B2_S2",
            "--trained-suite-dir",
            str(ws["suite_root"]),
            "--fold-id",
            "0",
            "--seed",
            "42",
            "--train-config",
            str(ws["train_yaml"]),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--split-manifest",
            str(ws["split_json"]),
            "--cache-root",
            str(ws["cache_root"]),
            "--n-channels",
            "4",
            "--duration-s",
            "20.0",
            "--render-demo-png",
            "--output-dir",
            str(out_bench),
            "--device",
            "cpu",
        ]
    )
    assert rc1 == 0
    b_rec = json.loads((out_bench / "p06_i_streaming_latency_benchmark_trained_cpu.json").read_text(encoding="utf-8"))
    assert b_rec["execution_mode"] == "TRAINED_MODEL_REPLAY"
    assert b_rec["predictive_claims_valid"] is True
    assert b_rec["benchmarks"]["B2_S2"]["trained_provenance"]["weight_mode"] == "trained_checkpoint"
    assert b_rec["benchmarks"]["B2_S2"]["demo_png"]["within_size_limit"] is True

    # 2. verify-trained-headline: fresh forward vs persisted predictions.npz + 9 headline metrics
    out_vh = tmp_path / "out_verify_headline"
    rc2 = phase06_cli_main(
        [
            "--action",
            "verify-trained-headline",
            "--baseline-id",
            "B2_S2",
            "--trained-suite-dir",
            str(ws["suite_root"]),
            "--train-config",
            str(ws["train_yaml"]),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--split-manifest",
            str(ws["split_json"]),
            "--records-json",
            str(ws["records_json"]),
            "--events-csv",
            str(ws["events_csv"]),
            "--cache-root",
            str(ws["cache_root"]),
            "--folds",
            "all",
            "--seed",
            "42",
            "--output-dir",
            str(out_vh),
            "--device",
            "cpu",
        ]
    )
    assert rc2 == 0
    vh_files = list(out_vh.glob("p06_1_verify_trained_headline_*.json"))
    vh_files = [p for p in vh_files if not p.name.endswith(".sha256.json")]
    assert len(vh_files) == 1
    vh = json.loads(vh_files[0].read_text(encoding="utf-8"))
    assert vh["fresh_vs_persisted_predictions"]["all_window_ids_exact"] is True
    assert vh["fresh_vs_persisted_predictions"]["global_max_abs_logit_diff"] < 1e-4
    assert vh["fresh_vs_persisted_predictions"]["global_max_abs_prob_diff"] < 1e-4
    nine = vh["nine_headline_metrics"]
    for k in (
        "tp",
        "fa_episodes",
        "interictal_exposure_hours",
        "far_per_h",
        "mean_fold_roc_auc",
        "mean_fold_ap",
        "mean_fold_pr_auc_trapezoidal",
        "median_warning_time_s",
        "min_warning_time_s",
    ):
        assert k in nine
    assert nine["n_events"] == 2

    # 3. compare-cache-vs-streaming: all 13 checkpoints + FP32 numerical parity vs no-oracle ictal traversal
    out_cmp = tmp_path / "out_cmp_cache_stream"
    rc3 = phase06_cli_main(
        [
            "--action",
            "compare-cache-vs-streaming",
            "--patient-id",
            ws["patient_id"],
            "--baseline-id",
            "B2_S2",
            "--trained-suite-dir",
            str(ws["suite_root"]),
            "--train-config",
            str(ws["train_yaml"]),
            "--eval-config",
            str(ws["eval_yaml"]),
            "--split-manifest",
            str(ws["split_json"]),
            "--records-json",
            str(ws["records_json"]),
            "--events-csv",
            str(ws["events_csv"]),
            "--cache-root",
            str(ws["cache_root"]),
            "--folds",
            "0",
            "--seed",
            "42",
            "--allow-layer1-raw-fallback",
            "--render-demo-png",
            "--output-dir",
            str(out_cmp),
            "--device",
            "cpu",
        ]
    )
    assert rc3 == 0
    cmp_files = [p for p in out_cmp.glob("p06_1_cache_vs_streaming_parity_*.json") if not p.name.endswith(".sha256.json")]
    assert len(cmp_files) == 1
    cmp_doc = json.loads(cmp_files[0].read_text(encoding="utf-8"))
    assert cmp_doc["threshold_adjusted_for_test"] is False
    assert cmp_doc["demo_png"]["within_size_limit"] is True
    assert cmp_doc["demo_png"]["oracle_used_during_replay"] is False

    ck13 = cmp_doc["per_fold"][0]["checkpoints_1_to_13"]
    expected_13 = (
        "01_exact_window_ids",
        "02_decision_timestamps",
        "03_filter_coefficients_and_zi_init",
        "04_resampling_phase",
        "05_temporal_tensors",
        "06_ewma_normalization",
        "07_entropy_features",
        "08_stft_geometry_and_padding",
        "09_raw_logits",
        "10_calibrated_scores",
        "11_firing_power",
        "12_alarm_onsets",
        "13_event_level_metrics",
    )
    for k in expected_13:
        assert k in ck13
    assert ck13["01_exact_window_ids"]["eligible_window_coverage_exact"] is True
    assert ck13["01_exact_window_ids"]["n_path_b_only_ictal_postictal_windows"] > 0
    assert ck13["02_decision_timestamps"]["max_abs_decision_time_diff_s"] == 0.0
    assert ck13["05_temporal_tensors"]["pre_ictal_uninterrupted_max_abs_diff"] < 1e-4
    assert ck13["09_raw_logits"]["pre_ictal_uninterrupted_max_abs_diff"] < 1e-4


# ==============================================================================
# TEST 3: ALL FIVE FOLD-DIRECTORY LAYOUTS + SIDECAR VERIFICATION
# ==============================================================================
@pytest.mark.parametrize(
    "rel_layout",
    [
        "A1/seed_42/fold_0",
        "seed_42/fold_0",
        "seed_42/fold_0_seed_42",
        "fold_0_seed_42",
        "fold_0",
    ],
)
def test_03_resolve_trained_fold_dir_all_five_layouts_and_sidecars(tmp_path: Path, rel_layout: str) -> None:
    """Verify resolve_trained_fold_dir finds all 5 layouts and enforces sidecars when required."""
    root = tmp_path / "suite"
    target = root / rel_layout
    (target / "checkpoints").mkdir(parents=True, exist_ok=True)
    (target / "predictions").mkdir(parents=True, exist_ok=True)
    (target / "checkpoints" / "best_inner_val.pt").write_bytes(b"dummy")
    (target / "predictions" / "predictions.npz").write_bytes(b"dummy")

    # Missing sidecar rejected when require_sidecars=True
    assert resolve_trained_fold_dir(root, 0, seed=42, require_checkpoint=True, require_sidecars=True) is None
    assert resolve_trained_fold_dir(root, 0, seed=42, require_predictions=True, require_sidecars=True) is None

    # Adding sidecars succeeds across all 5 layouts
    (target / "checkpoints" / "best_inner_val.pt.sha256.json").write_text("{}", encoding="utf-8")
    (target / "predictions" / "predictions_manifest.sha256.json").write_text("{}", encoding="utf-8")
    found_ck = resolve_trained_fold_dir(root, 0, seed=42, require_checkpoint=True, require_sidecars=True)
    found_pr = resolve_trained_fold_dir(root, 0, seed=42, require_predictions=True, require_sidecars=True)
    assert found_ck is not None and found_ck.resolve() == target.resolve()
    assert found_pr is not None and found_pr.resolve() == target.resolve()


# ==============================================================================
# TEST 4: COMPARE-MATCHED-A-VS-B PARSING, DELTAS & FAIL-CLOSED REJECTION
# ==============================================================================
def test_04_compare_matched_a_vs_b_real_receipts_and_fail_closed_guards(tmp_path: Path) -> None:
    """Verify compare_matched_a_vs_b_summaries parses real receipts and refuses PASS on incompatible/dummy files."""
    p6f = REPO_ROOT / "artifacts" / "phase06" / "p06_f_stage1_matched_ab_45folds_summary.json"
    p6gh = REPO_ROOT / "artifacts" / "phase06" / "p06_g_h_stage2_streaming_and_online_threshold_summary.json"
    if p6f.is_file() and p6gh.is_file():
        res_b3 = compare_matched_a_vs_b_summaries(branch_a_path=p6f, branch_b_path=p6f, baseline_id="B3")
        assert res_b3["verdict"] == "PASS"
        assert res_b3["compatible"] is True
        assert any("3-factor DSP" in c for c in res_b3["caveats"])
        assert "| Metric |" in res_b3["formatted_markdown_table"]

        res_b2s2 = compare_matched_a_vs_b_summaries(branch_a_path=p6f, branch_b_path=p6gh, baseline_id="B2_S2")
        assert res_b2s2["verdict"] == "PASS"
        assert res_b2s2["compatible"] is True
        assert any("Seed coverage differs" in c for c in res_b2s2["caveats"])

    def _write_suite(path: Path, *, branch: str, model_id: str, proto: str = "A1", patient: str = "chb01", sens: float = 0.7143, far: float = 0.40) -> None:
        doc = {
            "patient_id": patient,
            "protocol_id": proto,
            "branch": branch,
            "model_id": model_id,
            "seed": 42,
            "completed_folds": [0, 1, 2, 3, 4],
            "total_protocol_folds": 5,
            "temporal_sfreq_hz": 128.0,
            "pooled_evaluation_summary": {
                "apt_pooled": {
                    "pooled": {
                        "tp": round(sens * 7),
                        "n_events": 7,
                        "sensitivity": sens,
                        "far_per_h": far,
                        "tiw_interictal": 0.02,
                        "median_warning_time_s": 600.0,
                    },
                    "per_fold_distributions": {
                        "roc_auc": {"mean": 0.85},
                        "average_precision": {"mean": 0.35},
                        "pr_auc_trapezoidal": {"mean": 0.34},
                    },
                }
            },
        }
        path.write_text(json.dumps(doc), encoding="utf-8")

    a_ok = tmp_path / "suite_a.json"
    b_ok = tmp_path / "suite_b.json"
    _write_suite(a_ok, branch="branch_a", model_id="eeg_vit", sens=5 / 7, far=0.3815)
    _write_suite(b_ok, branch="branch_b", model_id="eeg_vit", sens=7 / 7, far=0.5722)
    ok_cmp = compare_matched_a_vs_b_summaries(branch_a_path=a_ok, branch_b_path=b_ok, baseline_id="B2_S2")
    assert ok_cmp["verdict"] == "PASS"
    assert math.isclose(ok_cmp["deltas_b_minus_a"]["far_per_h"], 0.5722 - 0.3815, abs_tol=1e-6)

    # Incompatible 1: dummy non-schema file MUST refuse PASS (never pass on mere file existence!)
    dummy = tmp_path / "dummy.json"
    dummy.write_text(json.dumps({"exists": True}), encoding="utf-8")
    bad_dummy = compare_matched_a_vs_b_summaries(branch_a_path=dummy, branch_b_path=b_ok, baseline_id="B2")
    assert bad_dummy["verdict"] == "FAILED" and bad_dummy["compatible"] is False

    # Incompatible 2: mismatched model_id
    b_wrong_model = tmp_path / "suite_b_tcn.json"
    _write_suite(b_wrong_model, branch="branch_b", model_id="cnn_tcn")
    bad_model = compare_matched_a_vs_b_summaries(branch_a_path=a_ok, branch_b_path=b_wrong_model, baseline_id="B2")
    assert bad_model["verdict"] == "FAILED"
    assert any("Architecture mismatch" in msg for msg in bad_model["incompatibilities"])

    # Incompatible 3: same-branch comparison
    bad_same_branch = compare_matched_a_vs_b_summaries(branch_a_path=b_ok, branch_b_path=b_ok, baseline_id="B2")
    assert bad_same_branch["verdict"] == "FAILED"
    assert any("Branch contrast invalid" in msg for msg in bad_same_branch["incompatibilities"])

    # Incompatible 4: protocol mismatch
    b_a0 = tmp_path / "suite_b_a0.json"
    _write_suite(b_a0, branch="branch_b", model_id="eeg_vit", proto="A0")
    bad_proto = compare_matched_a_vs_b_summaries(branch_a_path=a_ok, branch_b_path=b_a0, baseline_id="B2")
    assert bad_proto["verdict"] == "FAILED"
    assert any("Protocol mismatch" in msg for msg in bad_proto["incompatibilities"])


# ==============================================================================
# TEST 5: UPGRADED COLAB NOTEBOOK CONTRACT, AST & VERIFICATION MATRIX
# ==============================================================================
def test_05_colab_notebook_phase06_1_contract_ast_and_matrix() -> None:
    """Verify 06_branch_b_causal_streaming.ipynb supports B1..B3_S2, trained demo split, strict A/B & NOT_RUN matrix."""
    nb_path = REPO_ROOT / "colab" / "06_branch_b_causal_streaming.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "file:///" not in all_text
    assert re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]", all_text) is None

    code_cells = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]
    for src in code_cells:
        ast.parse(src)
    full_code = "\n".join(code_cells)

    git_pos = full_code.find("git', 'checkout'")
    src_pos = full_code.find("from src.")
    scripts_pos = full_code.find("from scripts.")
    assert 0 <= git_pos < src_pos
    assert 0 <= git_pos < scripts_pos

    for token in (
        "'B1'",
        "'B2'",
        "'B2_S2'",
        "'B3'",
        "'B3_S2'",
        "STREAMING_DEMO_MODE",
        "ENGINEERING_BENCHMARK_RANDOM_INIT",
        "TRAINED_MODEL_REPLAY",
        "TRAINED_FOLD_DIR",
        "TRAINED_SUITE_DIR",
        "resolve_trained_fold_dir",
        "compare_matched_a_vs_b_summaries",
        "workflow_mode_verification_matrix",
        "'NOT_RUN'",
    ):
        assert token in full_code, f"Missing required Phase 06.1 token {token} in 06_branch_b_causal_streaming.ipynb"
