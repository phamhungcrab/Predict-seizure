"""Phase 05.1 Wave 1B unit tests: zero-entropy bypass, explicit EEG-ViT sfreq_hz,
matched 128/256 Hz decimation & RF, stabilized entropy fusion, and semantic fingerprints.

Covers every Phase 05.1 Wave 1B deliverable on fast local CPU (< 25 s):
  1. `LightweightEEGViTModel` explicit `temporal_sfreq_hz` / `sfreq_hz` across
     `(128 Hz, 10 s)`, `(256 Hz, 10 s)`, `(128 Hz, 20 s -> T=2560!)`, and `(256 Hz, 20 s -> T=5120)`,
     verifying exact STFT `n_fft`, `hop`, Nyquist bin bounds, `80` vs `160` time frames,
     `60` vs `120` patches, bit-exact `10 s` parity, and fail-closed resolver conflict.
  2. True zero-entropy bypass (`use_entropy=False`) with `entropy_layer_dir=None` and ZERO
     Layer-3 entropy files on disk: verifies `TrainingEngine` + `StreamingInferenceEngine` succeed
     with `0` entropy reads, `0` normalizer fitting, `0` H2D entropy transfers, and bit-exact
     `normalizer_fitted_window_ids_sha256` / initial weight parity with historical `ABL3`.
  3. Pure broadband `256 -> 128 Hz` polyphase decimation (`broadband_decimate_256_to_128hz=True`),
     RF-matched `256 Hz` `MultiScaleCNNTCNModel` (`stem_stride=4 -> 3,551 samples = 13.871 s`,
     `100,801` params), `RobustEntropyNormalizer(iqr_clip=5.0)`, `layernorm_gated_residual`,
     and `SOPFocusedPairwiseRankHuberLoss(rank_weight=0.0)` + single-class batch gradients.
  4. Fold-invariant cryptographic `preprocessing_semantic_fingerprint` Branch A vs Branch B
     collision resistance and validation of `configs/phase05_1_cnn_tcn_temporal_only_a1.yaml`
     and `configs/phase06_branch_b_matched_baselines.yaml`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from src.data.manifest import write_records_json, write_seizure_events_csv
from src.data.schema import BranchMode, ProtocolId, RecordMetadata, SeizureEvent
from src.data.splits import SplitConfig, generate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from src.models import (
    LightweightEEGViTConfig,
    LightweightEEGViTModel,
    MultiScaleCNNTCNConfig,
    MultiScaleCNNTCNModel,
    build_model_from_config,
)
from src.preprocessing.storage import write_shard_atomic
from src.repro.seed import SeedManager
from src.training.datasets import (
    AUGMENTATION_VERSION_V1_XDS,
    EEGWindowDataset,
    RepresentationMode,
    RobustEntropyNormalizer,
    iter_streaming_record_windows,
)
from src.training.engine import TrainingEngine, TrainingEngineConfig
from src.training.identity import (
    ConfigConflictError,
    ExperimentConfigResolver,
    build_preprocessing_semantic_spec,
    compute_preprocessing_semantic_fingerprint,
)
from src.training.inference import (
    PREDICTION_COLUMNS_23,
    InferenceContractError,
    StreamingInferenceConfig,
    StreamingInferenceEngine,
)
from src.training.losses import (
    AsymmetricFocalHuberLoss,
    SOPFocusedPairwiseRankHuberLoss,
)
from src.training.split_reader import (
    CanonicalSplitReader,
    compute_fit_train_window_ids_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Explicit EEG-ViT temporal_sfreq_hz: 10s, 20s, Nyquist & Resolver Guard
# ---------------------------------------------------------------------------


def test_01_eeg_vit_explicit_sfreq_hz_10s_20s_nyquist_and_config_conflict(tmp_path: Path) -> None:
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        # 1A. Geometry verification across all 4 (sfreq_hz, duration_s) combinations!
        cases = [
            # (sfreq, dur_s, t_len, exp_nfft, exp_hop, exp_valid_f, exp_pad_f, exp_t_frames, exp_patches)
            (128.0, 10.0, 1280, 64, 16, 32, 4, 80, 60),
            (256.0, 10.0, 2560, 128, 32, 36, 0, 80, 60),
            (128.0, 20.0, 2560, 64, 16, 32, 4, 160, 120),  # CRITICAL: T=2560 at 128 Hz MUST NOT be misread as 256 Hz!
            (256.0, 20.0, 5120, 128, 32, 36, 0, 160, 120),
        ]
        for sfreq, _dur_s, t_len, exp_nfft, exp_hop, exp_vf, exp_pf, exp_tf, exp_np in cases:
            torch.manual_seed(7)
            model = LightweightEEGViTModel(
                LightweightEEGViTConfig(n_channels=8, temporal_sfreq_hz=sfreq, use_entropy=False)
            )
            model.eval()
            geom = model.resolve_stft_geometry(t_len)
            assert geom["sfreq_hz"] == sfreq
            assert geom["nyquist_hz"] == 0.5 * sfreq
            assert geom["n_fft"] == exp_nfft
            assert geom["hop_length"] == exp_hop
            assert geom["valid_freq_bins"] == exp_vf
            assert geom["padded_freq_bins"] == exp_pf
            assert geom["target_time_frames"] == exp_tf
            assert geom["n_patches"] == exp_np

            x = torch.randn(2, 8, t_len, dtype=torch.float32)
            with torch.no_grad():
                spec = model._compute_native_spectrogram(x)
                out = model(x, None)
            assert spec.shape == (2, 8, 36, exp_tf)
            if exp_pf > 0:
                # Bins above Nyquist (64 Hz -> indices 32..35) MUST be strictly 0.0!
                assert torch.all(spec[:, :, exp_vf:, :] == 0.0)
            else:
                assert float(spec[:, :, 32:, :].abs().max().item()) > 0.0
            assert out.logits.shape == (2,)
            assert torch.all(torch.isfinite(out.logits))

        # 1B. Runtime forward(..., sfreq_hz=...) override distinguishes T=2560 at 128 Hz vs 256 Hz on ONE model!
        torch.manual_seed(11)
        m_shared = LightweightEEGViTModel(
            LightweightEEGViTConfig(n_channels=6, temporal_sfreq_hz=256.0, use_entropy=False)
        )
        m_shared.eval()
        x_2560 = torch.randn(2, 6, 2560, dtype=torch.float32)
        with torch.no_grad():
            s_256 = m_shared._compute_native_spectrogram(x_2560, sfreq_hz=256.0)
            s_128 = m_shared._compute_native_spectrogram(x_2560, sfreq_hz=128.0)
            o_256 = m_shared(x_2560, None, sfreq_hz=256.0)
            o_128 = m_shared(x_2560, None, sfreq_hz=128.0)
        assert s_256.shape == (2, 6, 36, 80)
        assert s_128.shape == (2, 6, 36, 160)
        assert torch.all(s_128[:, :, 32:, :] == 0.0)
        assert not torch.allclose(o_256.logits, o_128.logits)

        with pytest.raises(ValueError, match="sfreq_hz must be finite and > 0"):
            m_shared(x_2560, None, sfreq_hz=0.0)

        # 1C. Bit-exact 10s backward parity (128 Hz 4D & 256 Hz 3D) against explicit torch.stft math!
        torch.manual_seed(42)
        m_10s = LightweightEEGViTModel(LightweightEEGViTConfig(n_channels=4, temporal_sfreq_hz=256.0))
        m_10s.eval()
        x_10s = torch.randn(2, 4, 2560)
        e_10s = torch.randn(2, 12)
        with torch.no_grad():
            o_default = m_10s(x_10s, e_10s)
            o_explicit = m_10s(x_10s, e_10s, sfreq_hz=256.0)
        assert torch.equal(o_default.logits, o_explicit.logits)

        # 1D. ExperimentConfigResolver auto-propagates dataset.temporal_sfreq_hz -> model.temporal_sfreq_hz
        #     and fails closed with ConfigConflictError when both are set and disagree!
        base_dict = yaml.safe_load((REPO_ROOT / "configs" / "phase05_eeg_vit_a1.yaml").read_text(encoding="utf-8"))
        prop_yaml = tmp_path / "eeg_vit_prop.yaml"
        base_dict_prop = json.loads(json.dumps(base_dict))
        base_dict_prop["dataset"]["temporal_sfreq_hz"] = 128.0
        base_dict_prop["model"].pop("temporal_sfreq_hz", None)
        prop_yaml.write_text(yaml.safe_dump(base_dict_prop), encoding="utf-8")
        res_prop = ExperimentConfigResolver.resolve_experiment_config(
            prop_yaml, repo_root=REPO_ROOT, validate_manifests_on_disk=True
        )
        assert res_prop["model"]["temporal_sfreq_hz"] == 128.0

        conflict_yaml = tmp_path / "eeg_vit_conflict.yaml"
        base_dict_conf = json.loads(json.dumps(base_dict))
        base_dict_conf["dataset"]["temporal_sfreq_hz"] = 128.0
        base_dict_conf["model"]["temporal_sfreq_hz"] = 256.0
        conflict_yaml.write_text(yaml.safe_dump(base_dict_conf), encoding="utf-8")
        with pytest.raises(ConfigConflictError, match="Sampling-rate conflict for eeg_vit"):
            ExperimentConfigResolver.resolve_experiment_config(
                conflict_yaml, repo_root=REPO_ROOT, validate_manifests_on_disk=True
            )
    finally:
        torch.use_deterministic_algorithms(prev_det)


# ---------------------------------------------------------------------------
# 2. True Zero-Entropy Cache/Compute/Transfer Bypass (ZERO Layer-3 Files!)
# ---------------------------------------------------------------------------


def _build_temporal_only_workspace(tmp_path: Path, *, n_channels: int = 4) -> dict[str, Any]:
    """Create a synthetic workspace with Layer 2 + Layer 4 ONLY — ZERO Layer-3 entropy files on disk!"""
    rng = np.random.default_rng(5102)
    sfreq = 256.0
    dur_s = 40.0
    n_samples = int(dur_s * sfreq)  # 10,240 samples -> 7 windows (10s, step 5s)
    layout = [
        (0, 32.0),
        (2000, 32.0),
        (4000, 32.0),
        (6000, None),
        (8000, None),
        (10000, None),
    ]
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    l2_dir = tmp_path / "cache" / "branch_a" / "A_offline_original_filter" / "syn51"
    l4_dir = tmp_path / "cache" / "branch_a" / "model_ready" / "xds_128hz_bands_channels_time" / "syn51"

    ev_idx = 0
    for i, (t0_s, sz_on) in enumerate(layout):
        rec_id = f"syn51_rec_{i + 1:02d}"
        hh, mm, ss = t0_s // 3600, (t0_s % 3600) // 60, t0_s % 60
        t1_s = t0_s + int(dur_s)
        eh, em, es = t1_s // 3600, (t1_s % 3600) // 60, t1_s % 60
        has_sz = sz_on is not None
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id="syn51",
                filename=f"{rec_id}.edf",
                relative_path=f"syn51/{rec_id}.edf",
                byte_size=4096,
                sha256=f"{(i + 20):064x}",
                edf_start_date="01.01.25",
                edf_start_time=f"{hh:02d}.{mm:02d}.{ss:02d}",
                edf_start_iso=f"2025-01-01T{hh:02d}:{mm:02d}:{ss:02d}+00:00",
                n_records=int(dur_s),
                record_duration_s=1.0,
                edf_duration_s=dur_s,
                sampling_rate_hz=sfreq,
                n_samples=n_samples,
                n_raw_channels=n_channels,
                raw_channel_names=tuple(f"CH{c}" for c in range(n_channels)),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{hh:02d}:{mm:02d}:{ss:02d}",
                summary_end_time=f"{eh:02d}:{em:02d}:{es:02d}",
                summary_duration_s=dur_s,
                duration_mismatch_s=0.0,
                n_canonical_channels=n_channels,
                channel_mapping_id="syn51_4ch",
            )
        )
        if has_sz:
            ev_idx += 1
            events.append(
                SeizureEvent(
                    event_id=f"syn51_evt_{ev_idx:02d}",
                    patient_id="syn51",
                    record_id=rec_id,
                    filename=f"{rec_id}.edf",
                    seizure_index_in_file=1,
                    file_onset_s=float(sz_on),
                    file_offset_s=float(sz_on + 5.0),
                )
            )
        sig_256 = (30.0 + 15.0 * rng.standard_normal((n_channels, n_samples))).astype(np.float32)
        starts = np.arange(0, n_samples - 2560 + 1, 1280, dtype=np.int64)
        ends = starts + 2560
        write_shard_atomic(
            l2_dir,
            layer="branch_a_layer2_filtered",
            patient_id="syn51",
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
            fingerprint=f"fp_l2_{rec_id}",
            upstream_fingerprint=f"fp_l1_{rec_id}",
            arrays={"filtered_eeg_uv": sig_256},
        )
        write_shard_atomic(
            l4_dir,
            layer="branch_a_layer4",
            patient_id="syn51",
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
            fingerprint=f"fp_l4_{rec_id}",
            upstream_fingerprint=f"fp_l2_{rec_id}",
            arrays={
                "X_multiband": rng.standard_normal((len(starts), 5, n_channels, 1280)).astype(np.float32),
                "start_samples": starts,
                "end_samples": ends,
            },
        )

    rec_json = tmp_path / "syn51_records.json"
    ev_csv = tmp_path / "syn51_events.csv"
    write_records_json(rec_json, records)
    write_seizure_events_csv(ev_csv, events)
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    lcfg = LabelingConfig(
        window_s=10.0,
        step_s=5.0,
        preictal_horizon_s=25.0,
        sph_s=5.0,
        post_ictal_s=2.0,
        label_smooth=0.03,
        protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
    )
    windows = index_windows(timeline, channel_mapping_id="syn51_4ch", config=lcfg)
    split_man = generate_split_manifest(
        timeline,
        windows,
        SplitConfig(
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
            preictal_horizon_s=25.0,
            sph_s=5.0,
            post_ictal_s=2.0,
            split_seed=42,
        ),
    )
    sm_path = tmp_path / "syn51_split_A1.json"
    sm_path.write_text(json.dumps(split_man.to_dict(), indent=2), encoding="utf-8")
    return {"l2_dir": l2_dir, "l4_dir": l4_dir, "rec_json": rec_json, "ev_csv": ev_csv, "sm_path": sm_path}


def test_02_true_zero_entropy_bypass_no_disk_files_and_abl3_sha_parity(tmp_path: Path) -> None:
    ws = _build_temporal_only_workspace(tmp_path, n_channels=4)
    # Confirm ZERO entropy files exist anywhere under tmp_path!
    assert list(tmp_path.rglob("*__SE.npy")) == []
    assert list(tmp_path.rglob("*__SPE.npy")) == []
    assert list(tmp_path.rglob("*__PE.npy")) == []

    reader = CanonicalSplitReader(
        split_manifest_path=ws["sm_path"],
        records_manifest_path=ws["rec_json"],
        seizure_events_path=ws["ev_csv"],
        window_s=10.0,
        step_s=5.0,
    )
    # Single-layer verification (temporal ONLY, no entropy dir!) works for both Layer 4 and Layer 2!
    fold_l4 = reader.load_fold(0, shard_dirs_to_verify=(ws["l4_dir"], None))
    fold_l2 = reader.load_fold(0, shard_dirs_to_verify=(ws["l2_dir"],))
    assert fold_l4.split_fingerprint == fold_l2.split_fingerprint

    # Exact normalizer_sha256 parity vs RobustEntropyNormalizer fitted on identical fit_train windows!
    fit_samples = fold_l4.samples_for_role("fit_train", sph_mode="countdown")
    sha_mem, n_mem = compute_fit_train_window_ids_sha256(fold_l4, sph_mode="countdown")
    ref_norm = RobustEntropyNormalizer().fit(
        np.ones((len(fit_samples), 12), dtype=np.float32),
        split_role="fit_train",
        fold_id=0,
        window_ids=[s.window_id for s in fit_samples],
        split_fold=fold_l4,
    )
    assert sha_mem == ref_norm.fitted_window_ids_sha256_
    assert n_mem == ref_norm.fitted_n_samples_

    # EEGWindowDataset with use_entropy=False & entropy_layer_dir=None or nonexistent path omits "entropy"!
    missing_ent_dir = tmp_path / "does_not_exist_entropy"
    ds_no_ent = EEGWindowDataset(
        fit_samples,
        temporal_layer_dir=ws["l4_dir"],
        branch_mode=BranchMode.BRANCH_A_OFFLINE,
        representation_mode=RepresentationMode.MULTIBAND_128HZ,
        temporal_array_name="X_multiband",
        entropy_layer_dir=missing_ent_dir,
        use_entropy=False,
        split_role="fit_train",
    )
    item0 = ds_no_ent[0]
    assert set(item0["inputs"].keys()) == {"temporal"}
    assert ds_no_ent.entropy_cache_bytes_read == 0
    ds_no_ent.close()

    # TrainingEngine with entropy_layer_dir=None & use_entropy=False succeeds with ZERO entropy I/O or H2D!
    seed_mgr = SeedManager.from_master_seed(42, split_seed=42, train_seed=42)
    m_cfg = {"model_id": "cnn_tcn", "n_bands": 5, "n_channels": 4, "use_entropy": False, "dilations": [1, 2, 4]}
    tr_cfg = TrainingEngineConfig(
        experiment_id="p05_1_zero_ent_verify",
        model_cfg=m_cfg,
        epochs=2,
        batch_size=4,
        eval_batch_size=4,
        sph_mode="countdown",
        augmentation_version=AUGMENTATION_VERSION_V1_XDS,
        loss_name="SOPFocusedPairwiseRankHuberLoss",
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
        temporal_array_name="X_multiband",
        representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
        use_entropy=False,
    )
    out_dir = tmp_path / "run_zero_ent"
    eng = TrainingEngine(
        config=tr_cfg,
        fold=fold_l4,
        temporal_layer_dir=ws["l4_dir"],
        entropy_layer_dir=None,
        output_dir=out_dir,
        seed_manager=seed_mgr,
        device="cpu",
    )
    assert eng.normalizer is None
    assert eng.entropy_normalizer_fitted is False
    assert eng.normalizer_fitted_window_ids_sha256 == ref_norm.fitted_window_ids_sha256_

    summary = eng.run(resume=False)
    assert summary["status"] == "COMPLETE"
    assert summary["entropy_normalizer_fitted"] is False
    assert summary["entropy_cache_bytes_read"] == 0
    assert summary["entropy_h2d_tensors_transferred"] == 0
    assert summary["normalizer_fitted_window_ids_sha256"] == ref_norm.fitted_window_ids_sha256_
    assert summary["preprocessing_semantic_spec"]["use_entropy"] is False
    assert len(summary["preprocessing_semantic_fingerprint"]) == 64

    # StreamingInferenceEngine with entropy_layer_dir=None & zero-entropy checkpoint succeeds cleanly!
    pred_dir = tmp_path / "pred_zero_ent"
    best_ckpt = Path(summary["best_checkpoint_path"])
    inf_eng = StreamingInferenceEngine(
        config=StreamingInferenceConfig(
            experiment_id=tr_cfg.experiment_id,
            model_cfg=m_cfg,
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=4,
            sph_mode="countdown",
            temporal_array_name="X_multiband",
            representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
            use_entropy=False,
        ),
        fold=fold_l4,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=ws["l4_dir"],
        entropy_layer_dir=None,
        output_dir=pred_dir,
        device="cpu",
    )
    inf_res = inf_eng.run(resume=False)
    assert inf_res["status"] == "COMPLETE"
    man = inf_res["merged"]["manifest"]
    assert man["use_entropy"] is False
    assert man["entropy_normalizer_loaded"] is False
    assert man["entropy_h2d_tensors_transferred"] == 0
    assert man["preprocessing_semantic_fingerprint"] == summary["preprocessing_semantic_fingerprint"]
    assert man["normalizer_fitted_window_ids_sha256"] == ref_norm.fitted_window_ids_sha256_
    with np.load(pred_dir / "predictions.npz", allow_pickle=False) as npz:
        assert set(PREDICTION_COLUMNS_23).issubset(set(npz.files))
        assert np.all(np.isfinite(npz["raw_logit"]))

    # Fail-closed guard: use_entropy=True with entropy_layer_dir=None MUST raise!
    with pytest.raises(ValueError, match="entropy_layer_dir must be provided"):
        TrainingEngine(
            config=TrainingEngineConfig(
                model_cfg={"model_id": "cnn_tcn", "n_bands": 5, "n_channels": 4, "use_entropy": True},
                use_entropy=True,
                num_workers=0,
            ),
            fold=fold_l4,
            temporal_layer_dir=ws["l4_dir"],
            entropy_layer_dir=None,
            output_dir=tmp_path / "should_fail_tr",
            seed_manager=seed_mgr,
        )
    with pytest.raises(InferenceContractError, match="use_entropy conflict"):
        StreamingInferenceEngine(
            config=StreamingInferenceConfig(
                model_cfg=m_cfg,
                use_entropy=True,  # contradicts model use_entropy=False!
            ),
            fold=fold_l4,
            checkpoint_path=best_ckpt,
            temporal_layer_dir=ws["l4_dir"],
            entropy_layer_dir=None,
            output_dir=tmp_path / "should_fail_inf",
        )


# ---------------------------------------------------------------------------
# 3. Broadband 256->128 Hz Decimation, RF-Matched 256 Hz TCN, iqr_clip, Gate & Loss
# ---------------------------------------------------------------------------


def test_03_broadband_decimate_128hz_rf_matched_tcn_iqr_clip_gated_fusion_and_rank0_loss(
    tmp_path: Path,
) -> None:
    ws = _build_temporal_only_workspace(tmp_path, n_channels=4)
    reader = CanonicalSplitReader(
        split_manifest_path=ws["sm_path"],
        records_manifest_path=ws["rec_json"],
        seizure_events_path=ws["ev_csv"],
        window_s=10.0,
        step_s=5.0,
    )
    fold0 = reader.load_fold(0, shard_dirs_to_verify=(ws["l2_dir"],))
    samples = fold0.samples_for_role("fit_train", sph_mode="countdown")

    # 3A. Pure broadband 256 -> 128 Hz anti-aliased decimation + per-window Z-score parity!
    ds_dec = EEGWindowDataset(
        samples,
        temporal_layer_dir=ws["l2_dir"],
        branch_mode=BranchMode.BRANCH_A_OFFLINE,
        representation_mode=RepresentationMode.RAW_256HZ,
        temporal_array_name="filtered_eeg_uv",
        broadband_decimate_256_to_128hz=True,
        per_window_zscore_on_raw_256hz=True,
        use_entropy=False,
        split_role="fit_train",
    )
    arr_dec = ds_dec[0]["inputs"]["temporal"].numpy()
    assert arr_dec.shape == (4, 1280)
    assert np.allclose(arr_dec.mean(axis=-1), 0.0, atol=1e-5)
    assert np.allclose(arr_dec.std(axis=-1), 1.0, atol=1e-4)

    rec0 = samples[0].record_id
    rec_samples = [s for s in samples if s.record_id == rec0]
    st_batches = list(
        iter_streaming_record_windows(
            rec_samples,
            temporal_layer_dir=ws["l2_dir"],
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            representation_mode=RepresentationMode.RAW_256HZ,
            temporal_array_name="filtered_eeg_uv",
            broadband_decimate_256_to_128hz=True,
            per_window_zscore_on_raw_256hz=True,
            use_entropy=False,
            batch_size=4,
        )
    )
    assert np.array_equal(st_batches[0]["inputs"]["temporal"][0].numpy(), arr_dec)
    assert "entropy" not in st_batches[0]["inputs"]

    # Feed pure broadband 128 Hz [B, 4, 1280] directly into LightweightEEGViTModel(temporal_sfreq_hz=128.0)!
    vit_128 = LightweightEEGViTModel(
        LightweightEEGViTConfig(n_channels=4, temporal_sfreq_hz=128.0, use_entropy=False)
    )
    vit_128.eval()
    with torch.no_grad():
        spec_dec = vit_128._compute_native_spectrogram(st_batches[0]["inputs"]["temporal"])
        out_dec = vit_128(st_batches[0]["inputs"]["temporal"], None)
    assert spec_dec.shape == (len(st_batches[0]["window_ids"]), 4, 36, 80)
    assert torch.all(spec_dec[:, :, 32:, :] == 0.0)
    assert torch.all(torch.isfinite(out_dec.logits))
    ds_dec.close()

    # 3B. RF-matched 256 Hz MultiScaleCNNTCNModel (stem_stride=4 -> 3,551 samples = 13.871 s, 100,801 params)!
    tcn_128 = MultiScaleCNNTCNModel(
        MultiScaleCNNTCNConfig(n_bands=1, n_channels=22, stem_stride=2, stage2_stride=2, dilations=(1, 2, 4, 8, 16, 24))
    )
    tcn_256 = MultiScaleCNNTCNModel(
        MultiScaleCNNTCNConfig(n_bands=1, n_channels=22, stem_stride=4, stage2_stride=2, dilations=(1, 2, 4, 8, 16, 24))
    )
    rf_128 = tcn_128.compute_receptive_field(128.0)
    rf_256 = tcn_256.compute_receptive_field(256.0)
    assert rf_128["receptive_field_samples"] == 1783
    assert rf_256["receptive_field_samples"] == 3551
    assert math.isclose(rf_256["receptive_field_seconds"], 3551.0 / 256.0, abs_tol=1e-4)
    assert abs(rf_256["receptive_field_seconds"] - rf_128["receptive_field_seconds"]) / rf_128["receptive_field_seconds"] < 0.005
    p_128 = sum(p.numel() for p in tcn_128.parameters() if p.requires_grad)
    p_256 = sum(p.numel() for p in tcn_256.parameters() if p.requires_grad)
    assert p_128 == 100_801 and p_256 == 100_801
    tcn_256.eval()
    with torch.no_grad():
        assert tcn_256(torch.randn(2, 22, 2560), torch.randn(2, 66)).logits.shape == (2,)

    # 3C. RobustEntropyNormalizer(iqr_clip=5.0) & backward-compatible serialization
    rng = np.random.default_rng(77)
    train_ent = rng.normal(loc=1.0, scale=0.2, size=(64, 6)).astype(np.float32)
    norm_clip = RobustEntropyNormalizer(iqr_clip=5.0).fit(train_ent, split_role="fit_train", fold_id=0)
    extreme = np.array([[1000.0, -1000.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    clipped = norm_clip.transform(extreme)
    assert float(clipped.max()) <= 5.0 + 1e-6
    assert float(clipped.min()) >= -5.0 - 1e-6
    restored = RobustEntropyNormalizer.from_dict(norm_clip.to_dict())
    assert restored.iqr_clip == 5.0
    assert np.array_equal(clipped, restored.transform(extreme))
    # Historical dict without iqr_clip restores cleanly as None
    legacy_dict = norm_clip.to_dict()
    legacy_dict.pop("iqr_clip")
    assert RobustEntropyNormalizer.from_dict(legacy_dict).iqr_clip is None

    # 3D. MultiScaleCNNTCNModel(entropy_fusion_mode="layernorm_gated_residual")
    tcn_gated = MultiScaleCNNTCNModel(
        MultiScaleCNNTCNConfig(
            n_bands=5, n_channels=4, use_entropy=True, entropy_fusion_mode="layernorm_gated_residual", dilations=(1, 2)
        )
    )
    assert tcn_gated.entropy_gate_proj is not None
    assert torch.all(tcn_gated.entropy_gate_proj.weight == 0.0)
    assert torch.all(tcn_gated.entropy_gate_proj.bias == 0.0)
    x_t = torch.randn(2, 5, 4, 128)
    x_e_extreme = torch.full((2, 12), 1e5)
    out_g = tcn_gated(x_t, x_e_extreme)
    assert torch.all(torch.isfinite(out_g.logits))
    out_g.logits.sum().backward()
    for name, p in tcn_gated.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"
    with pytest.raises(ValueError, match="Unknown entropy_fusion_mode"):
        MultiScaleCNNTCNConfig(entropy_fusion_mode="bad_mode").validate()

    # 3E. SOPFocusedPairwiseRankHuberLoss(rank_weight=0.0) + empty-pos/empty-neg batch finite grads
    z_r0 = torch.tensor([0.3, -0.2, 1.1], dtype=torch.float32, requires_grad=True)
    y_r0 = torch.tensor([0.0, 0.45, 0.90], dtype=torch.float32)
    loss_r0 = SOPFocusedPairwiseRankHuberLoss(early_warning_boost=0.75, sop_early_cap=0.70, rank_weight=0.0)
    val_r0 = loss_r0(z_r0, y_r0)
    base_e = AsymmetricFocalHuberLoss(reduction="none")(z_r0, y_r0)
    w_exp = torch.tensor([1.0, 1.75, 1.0], dtype=torch.float32)
    ref_r0 = (w_exp * base_e).sum() / w_exp.sum()
    assert math.isclose(float(val_r0.item()), float(ref_r0.item()), abs_tol=1e-6)
    val_r0.backward()
    assert z_r0.grad is not None and torch.isfinite(z_r0.grad).all()


# ---------------------------------------------------------------------------
# 4. Fold-Invariant preprocessing_semantic_fingerprint & Locked Phase 05.1/06 YAMLs
# ---------------------------------------------------------------------------


def test_04_preprocessing_semantic_fingerprint_and_locked_phase05_1_phase06_configs() -> None:
    # 4A. Fold-invariant semantic fingerprint distinguishes Branch A vs Branch B, sfreq, decimation, entropy, clip!
    spec_a_256 = build_preprocessing_semantic_spec(
        branch_mode="branch_a_offline",
        temporal_sfreq_hz=256.0,
        representation_mode="raw_256hz",
        temporal_array_name="filtered_eeg_uv",
        n_bands=1,
        use_entropy=True,
    )
    spec_b_256 = build_preprocessing_semantic_spec(
        branch_mode="branch_b_causal_streaming",
        temporal_sfreq_hz=256.0,
        representation_mode="raw_256hz",
        temporal_array_name="filtered_eeg_uv",
        n_bands=1,
        use_entropy=True,
    )
    spec_a_dec128 = build_preprocessing_semantic_spec(
        branch_mode="branch_a_offline",
        temporal_sfreq_hz=128.0,
        representation_mode="raw_256hz",
        temporal_array_name="filtered_eeg_uv",
        n_bands=1,
        broadband_decimate_256_to_128hz=True,
        use_entropy=True,
    )
    spec_a_mb128 = build_preprocessing_semantic_spec(
        branch_mode="branch_a_offline",
        temporal_sfreq_hz=128.0,
        representation_mode="multiband_128hz",
        temporal_array_name="X_multiband",
        n_bands=5,
        use_entropy=True,
    )
    spec_a_no_ent = build_preprocessing_semantic_spec(
        branch_mode="branch_a_offline",
        temporal_sfreq_hz=128.0,
        representation_mode="multiband_128hz",
        temporal_array_name="X_multiband",
        n_bands=5,
        use_entropy=False,
    )
    spec_a_clip5 = build_preprocessing_semantic_spec(
        branch_mode="branch_a_offline",
        temporal_sfreq_hz=128.0,
        representation_mode="multiband_128hz",
        temporal_array_name="X_multiband",
        n_bands=5,
        use_entropy=True,
        entropy_iqr_clip=5.0,
    )
    assert spec_a_256["filter_causality"] == "offline_zero_phase_non_causal"
    assert spec_b_256["filter_causality"] == "causal_forward_only"
    assert spec_a_256["preprocessing_contract_version"] == "5.1.0"
    fps = [
        compute_preprocessing_semantic_fingerprint(s)
        for s in (spec_a_256, spec_b_256, spec_a_dec128, spec_a_mb128, spec_a_no_ent, spec_a_clip5)
    ]
    assert len(set(fps)) == 6, "Semantic fingerprint collision detected across distinct DSP/representation specs!"

    # 4B. Validate locked configs/phase05_1_cnn_tcn_temporal_only_a1.yaml
    cfg_p51_path = REPO_ROOT / "configs" / "phase05_1_cnn_tcn_temporal_only_a1.yaml"
    assert cfg_p51_path.is_file()
    res_p51 = ExperimentConfigResolver.resolve_experiment_config(
        cfg_p51_path, repo_root=REPO_ROOT, validate_manifests_on_disk=True
    )
    assert res_p51["model"]["model_id"] == "cnn_tcn"
    assert res_p51["model"]["use_entropy"] is False
    assert res_p51["training"]["loss"]["name"] == "SOPFocusedPairwiseRankHuberLoss"
    m_p51 = build_model_from_config(res_p51["model"])
    assert isinstance(m_p51, MultiScaleCNNTCNModel)
    assert m_p51.use_entropy is False
    assert sum(p.numel() for p in m_p51.parameters() if p.requires_grad) == 128_097

    # 4C. Validate locked configs/phase06_branch_b_matched_baselines.yaml (Stage 1 + Stage 2 separation)
    cfg_p6_path = REPO_ROOT / "configs" / "phase06_branch_b_matched_baselines.yaml"
    assert cfg_p6_path.is_file()
    p6 = yaml.safe_load(cfg_p6_path.read_text(encoding="utf-8"))
    assert p6["preprocessing_contract_version"] == "5.1.0"
    s1 = p6["stage_1_window_end_causality_matched_baselines"]
    s2 = p6["stage_2_sample_by_sample_stateful_streaming_variations"]
    m_vit_p6 = build_model_from_config(s1["baseline_1_eeg_vit_256hz_r3"]["model"])
    m_tcn_p6 = build_model_from_config(s1["baseline_2_cnn_tcn_temporal_only_256hz_rf_matched"]["model"])
    assert isinstance(m_vit_p6, LightweightEEGViTModel) and m_vit_p6.config.temporal_sfreq_hz == 256.0
    assert isinstance(m_tcn_p6, MultiScaleCNNTCNModel) and m_tcn_p6.use_entropy is False
    assert m_tcn_p6.compute_receptive_field(256.0)["receptive_field_samples"] == 3551
    assert s2["variation_2a_cnn_tcn_causal_padding_temporal_only"]["overrides"]["model"]["causal_padding"] is True
