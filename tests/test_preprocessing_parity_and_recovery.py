"""Section 21 Reproducibility Tests (Tests 3, 4, 5, 6, 7, 8) for 4-layer preprocessing & recovery.

Verifies on BOTH synthetic test waveforms and REAL `chb01` EDF recordings:
  - Test 3: 1-worker vs multi-worker persistent pool bit-exact identity & zero DL imports in workers
  - Test 4: Fast Numba/vectorized entropy engine vs verbatim `antropy 0.2.3` + zero silent failures
  - Test 5: Branch A OFFLINE_NON_CAUSAL_REFERENCE DSP parity vs verbatim `pipeline_3e_v17`
  - Test 6: 4-layer storage invariants & `.npy` memmap vs chunked HDF5 materialized batch identity
  - Test 7: Atomic crash recovery, stale `.tmp` cleanup, corrupt shard rebuild, and cached skip
  - Test 8: Decoupled 6-fingerprint DAG cache invalidation rules
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from src.data.annotations import parse_summary_file
from src.data.channels import build_canonical_channel_spec
from src.data.integrity import compute_sha256
from src.data.schema import RecordMetadata
from src.preprocessing.dsp_parity import (
    BRANCH_NEUTRAL_RAW_TAG,
    OFFLINE_NON_CAUSAL_REFERENCE,
    BranchAReferenceConfig,
    compute_broadband_energy,
    compute_model_ready_multiband,
    compute_multiband_zscore_batch,
    compute_numerical_parity_metrics,
    convert_multiband_layout,
    design_band_filters,
    extract_canonical_raw_uv,
    filter_continuous_mne_reference,
    load_and_filter_edf_v17_verbatim,
    slice_sliding_windows,
)
from src.preprocessing.entropy import (
    CorruptSignalError,
    EntropyConfig,
    compute_entropy_antropy_reference,
    compute_entropy_batch_fast,
    sample_entropy_fast,
    warmup_entropy_jit,
)
from src.preprocessing.fingerprints import (
    compute_entropy_feature_fingerprint,
    compute_feature_representation_fingerprint,
    compute_labeling_protocol_fingerprint,
    compute_layer1_raw_fingerprint,
    compute_multiband_feature_fingerprint,
    compute_signal_preprocessing_fingerprint,
    compute_split_fingerprint,
    compute_training_fingerprint,
    compute_window_geometry_fingerprint,
)
from src.preprocessing.pipeline import (
    PersistentPreprocessingPool,
    PreprocessingPipelineConfig,
    run_patient_preprocessing,
)
from src.preprocessing.storage import (
    BranchMixError,
    CacheLayout,
    ShardState,
    materialize_batch_from_hdf5,
    materialize_batch_from_npy_memmap,
    open_shard_array_memmap,
    open_verified_shard_array,
    shard_meta_path,
    verify_shard_integrity,
    write_hdf5_shard_atomic,
)
from tests.test_annotations import write_synthetic_edf

REPO_ROOT = Path(__file__).resolve().parents[1]
CHB01_DIR = REPO_ROOT / "EEG dataset" / "chb01"
CHB01_01_EDF = CHB01_DIR / "chb01_01.edf"
CHB01_03_EDF = CHB01_DIR / "chb01_03.edf"
CHB01_SUMMARY = CHB01_DIR / "chb01-summary.txt"


def _chb01_canonical_spec():
    doc = parse_summary_file(CHB01_SUMMARY)
    return build_canonical_channel_spec(
        doc.channel_blocks[0],
        expected_sampling_rate_hz=256.0,
        patient_id="chb01",
        dedup_policy="keep_first_occurrence",
    )


def _make_mini_real_or_synth_edfs(tmp_path: Path, n_files: int = 2, duration_s: int = 45) -> tuple[list[RecordMetadata], dict[str, Path], list[str]]:
    """Create small deterministic EDFs (populated from real chb01_01 samples when available)."""
    labels = ["FP1-F7", "F7-T7", "T7-P7", "T8-P8", "T8-P8"]
    sf = 256
    n_samples = duration_s * sf
    rng = np.random.default_rng(2026)

    real_slice: np.ndarray | None = None
    if CHB01_01_EDF.is_file():
        spec = _chb01_canonical_spec()
        raw_uv, _ = extract_canonical_raw_uv(CHB01_01_EDF, spec)
        # Pick 4 distinct real chb01 channels and duplicate the 4th to exercise dedup too.
        real_slice = raw_uv[:4, : n_samples * n_files].astype(np.float64)

    records: list[RecordMetadata] = []
    edf_paths: dict[str, Path] = {}
    for i in range(n_files):
        fname = f"chb99_{i + 1:02d}.edf"
        rid = f"chb99_rec_{i + 1:03d}"
        if real_slice is not None and real_slice.shape[1] >= (i + 1) * n_samples:
            seg = real_slice[:, i * n_samples : (i + 1) * n_samples]
            sigs = np.vstack([seg[:4], seg[3:4]])
        else:
            t = np.arange(n_samples, dtype=np.float64) / float(sf)
            base = np.stack(
                [35.0 * np.sin(2.0 * np.pi * (4.0 + 3.0 * k) * t) + rng.normal(0, 8.0, n_samples) for k in range(4)],
                axis=0,
            )
            sigs = np.vstack([base, base[3:4]])

        edf_p = write_synthetic_edf(
            tmp_path / "raw" / fname,
            channel_labels=labels,
            sfreq=sf,
            n_records=duration_s,
            record_duration_s=1,
            start_date="06.11.76",
            start_time=f"{10 + i:02d}.00.00",
            signals_uv=sigs,
        )
        sha = compute_sha256(edf_p)
        edf_paths[fname] = edf_p
        records.append(
            RecordMetadata(
                record_id=rid,
                patient_id="chb99",
                filename=fname,
                relative_path=fname,
                byte_size=edf_p.stat().st_size,
                sha256=sha,
                edf_start_date="06.11.76",
                edf_start_time=f"{10 + i:02d}.00.00",
                summary_start_time=f"{10 + i:02d}:00:00",
                summary_end_time=f"{10 + i:02d}:00:{duration_s:02d}",
                n_records=duration_s,
                record_duration_s=1.0,
                edf_duration_s=float(duration_s),
                summary_duration_s=float(duration_s),
                sampling_rate_hz=256.0,
                n_samples=n_samples,
                n_raw_channels=len(labels),
                raw_channel_names=tuple(labels),
                n_seizures=0,
                has_seizure_file=False,
                integrity_ok=True,
            )
        )
    return records, edf_paths, labels


# ---------------------------------------------------------------------------
# TEST 3: 1-Worker vs Multi-Worker Output Identity + Zero DL Imports in Workers
# ---------------------------------------------------------------------------


def test_03_single_vs_multi_worker_exact_identity_and_worker_hygiene(tmp_path: Path) -> None:
    records, edf_paths, labels = _make_mini_real_or_synth_edfs(tmp_path, n_files=2, duration_s=45)
    spec = build_canonical_channel_spec(
        labels,
        expected_sampling_rate_hz=256.0,
        patient_id="chb99",
        dedup_policy="keep_first_occurrence",
    )

    # Probe worker hygiene inside PersistentPreprocessingPool(n_workers=2).
    with PersistentPreprocessingPool(n_workers=2) as pool:
        probes = pool.probe_workers()
        assert len(probes) == 2
        for p in probes:
            assert p["torch_loaded"] is False
            assert p["tensorflow_loaded"] is False
            assert p["OMP_NUM_THREADS"] == "1"
            assert p["OPENBLAS_NUM_THREADS"] == "1"
            assert p["MKL_NUM_THREADS"] == "1"

    cfg_1w = PreprocessingPipelineConfig(
        patient_id="chb99",
        cache_root=tmp_path / "cache_1w",
        n_workers=1,
        entropy_chunk_size=3,
        multiband_chunk_size=3,
        materialize_layer4=True,
        layer4_ds_factor=2,
        layer4_axis_layout="bands_channels_time",
    )
    cfg_2w = PreprocessingPipelineConfig(
        patient_id="chb99",
        cache_root=tmp_path / "cache_2w",
        n_workers=2,
        entropy_chunk_size=3,
        multiband_chunk_size=3,
        materialize_layer4=True,
        layer4_ds_factor=2,
        layer4_axis_layout="bands_channels_time",
    )

    rep_1w = run_patient_preprocessing(records, edf_paths, spec, cfg_1w, repo_root=REPO_ROOT)
    rep_2w = run_patient_preprocessing(records, edf_paths, spec, cfg_2w, repo_root=REPO_ROOT)
    assert rep_1w.total_raw_windows == rep_2w.total_raw_windows == 16  # 8 windows per 45s file

    lay1 = CacheLayout(tmp_path / "cache_1w")
    lay2 = CacheLayout(tmp_path / "cache_2w")

    for rec in records:
        # Compare Layer 3 entropy arrays and Layer 4 multiband arrays for exact bit-for-bit equality!
        for arr_name in ("SE", "SPE", "PE", "broadband_energy"):
            a1 = np.array(open_shard_array_memmap(lay1.layer3_dir("chb99"), rec.record_id, arr_name))
            a2 = np.array(open_shard_array_memmap(lay2.layer3_dir("chb99"), rec.record_id, arr_name))
            m = compute_numerical_parity_metrics(a1, a2, atol=0.0, rtol=0.0)
            assert m["exact_equality"] is True
            assert m["max_abs_err"] == 0.0
            assert m["mismatched_elements"] == 0

        x1 = np.array(open_shard_array_memmap(lay1.layer4_dir("chb99", repr_tag=cfg_1w.effective_layer4_repr_tag()), rec.record_id, "X_multiband"))
        x2 = np.array(open_shard_array_memmap(lay2.layer4_dir("chb99", repr_tag=cfg_2w.effective_layer4_repr_tag()), rec.record_id, "X_multiband"))
        mx = compute_numerical_parity_metrics(x1, x2, atol=0.0, rtol=0.0)
        assert mx["exact_equality"] is True
        assert mx["max_abs_err"] == 0.0
        assert mx["mismatched_elements"] == 0

        # Also assert identical SHA-256 hashes in shard metadata!
        idx_1w = rep_1w.build_cache_artifact_index()
        idx_2w = rep_2w.build_cache_artifact_index()
        for layer_key in ("layer1_shared_raw", "layer2_filtered", "layer3_window_features", "layer4_model_ready"):
            shas_1 = {e["record_id"]: {k: v["sha256"] for k, v in e["arrays"].items()} for e in idx_1w["layers"][layer_key]}
            shas_2 = {e["record_id"]: {k: v["sha256"] for k, v in e["arrays"].items()} for e in idx_2w["layers"][layer_key]}
            assert shas_1 == shas_2


# ---------------------------------------------------------------------------
# TEST 4: Fast Entropy Engine vs Verbatim `antropy 0.2.3` + No Silent Failures
# ---------------------------------------------------------------------------


def test_04_entropy_engine_parity_synthetic_and_real_chb01_and_no_silent_failures() -> None:
    warmup_entropy_jit()
    rng = np.random.default_rng(42)
    sf = 256.0
    n_time = 2560  # 10s @ 256 Hz
    t = np.arange(n_time, dtype=np.float64) / sf

    # 1. Synthetic diverse test signals (sine, white noise, mixed frequencies, monotonic ramp, constant channel)
    synth_ch = np.stack(
        [
            40.0 * np.sin(2.0 * np.pi * 10.0 * t),
            rng.normal(0.0, 20.0, size=n_time),
            20.0 * np.sin(2.0 * np.pi * 3.0 * t) + 12.0 * np.cos(2.0 * np.pi * 18.0 * t) + rng.normal(0.0, 2.0, n_time),
            np.linspace(-50.0, 50.0, n_time),
            np.full(n_time, 12.5),  # Constant zero-variance edge case!
        ],
        axis=0,
    )
    # Test float64 precision (tol < 1e-6) on non-constant channels
    for ch_idx in range(4):
        sig64 = synth_ch[ch_idx]
        import antropy as ant

        ref_se = float(ant.sample_entropy(sig64, order=2))
        fast_se = sample_entropy_fast(sig64, order=2)
        assert abs(ref_se - fast_se) < 1e-12

    # Test full batch on float32 synthetic windows (including constant channel -> MATH_EDGE_CASE)
    synth_win_f32 = synth_ch.astype(np.float32)[None, :, :]
    ecfg = EntropyConfig(sfreq=sf, replace_math_edge_cases_with_zero=True)
    res_synth = compute_entropy_batch_fast(synth_win_f32, ecfg, record_id="synth_rec")
    ref_se, ref_spe, ref_pe = compute_entropy_antropy_reference(synth_win_f32, ecfg)

    for name, ref_arr, fast_arr in (("SE", ref_se, res_synth.se), ("SPE", ref_spe, res_synth.spe), ("PE", ref_pe, res_synth.pe)):
        metrics = compute_numerical_parity_metrics(ref_arr, fast_arr, atol=1e-5, rtol=1e-5)
        assert metrics["passed_tolerance"], f"{name} synthetic parity failed: {metrics}"
        assert metrics["max_abs_err"] < 1e-5

    # Verify constant channel (idx 4) is explicitly tracked as MATH_EDGE_CASE (SE & SPE invalid -> replaced with 0.0)!
    assert res_synth.valid_mask[0, 0, 4] == False  # noqa: E712 (SE undefined for std==0)
    assert res_synth.valid_mask[0, 1, 4] == False  # noqa: E712 (SPE undefined for zero-power detrended signal)
    assert res_synth.stats.math_edge_case >= 2
    assert res_synth.stats.replaced >= 2
    assert res_synth.stats.failed == 0

    # Verify CORRUPT_INPUT (NaN / Inf) raises CorruptSignalError instead of silently writing 0.0!
    corrupt_win = synth_win_f32.copy()
    corrupt_win[0, 1, 100] = np.nan
    with pytest.raises(CorruptSignalError, match="CORRUPT_INPUT"):
        compute_entropy_batch_fast(corrupt_win, ecfg, record_id="corrupt_rec")

    # 2. REAL chb01_01.edf & chb01_03.edf EEG windows parity check!
    if CHB01_01_EDF.is_file() and CHB01_03_EDF.is_file():
        spec = _chb01_canonical_spec()
        dsp_cfg = BranchAReferenceConfig()
        real_windows_list = []
        for edf_p in (CHB01_01_EDF, CHB01_03_EDF):
            raw_uv, sfreq = extract_canonical_raw_uv(edf_p, spec)
            # Filter a 60s slice for rapid real-EEG parity verification across all 22 channels!
            filt_uv = filter_continuous_mne_reference(raw_uv[:, : 60 * 256], sfreq, dsp_cfg, n_jobs=1)
            wins, _, _ = slice_sliding_windows(filt_uv, sfreq=sfreq, window_s=10.0, step_s=5.0)
            real_windows_list.append(wins[:2])
        real_wins = np.concatenate(real_windows_list, axis=0)  # (4, 22, 2560) float32

        res_real = compute_entropy_batch_fast(real_wins, ecfg, record_id="chb01_real_parity")
        r_se, r_spe, r_pe = compute_entropy_antropy_reference(real_wins, ecfg)

        for name, ref_arr, fast_arr in (("SE", r_se, res_real.se), ("SPE", r_spe, res_real.spe), ("PE", r_pe, res_real.pe)):
            m = compute_numerical_parity_metrics(ref_arr, fast_arr, atol=1e-5, rtol=1e-5)
            assert m["passed_tolerance"], f"Real chb01 {name} parity failed: {m}"
            assert m["max_abs_err"] < 1e-5
            assert m["mismatched_elements"] == 0
        assert res_real.stats.failed == 0
        assert res_real.stats.corrupt_input == 0


# ---------------------------------------------------------------------------
# TEST 5: Branch A OFFLINE_NON_CAUSAL_REFERENCE DSP Parity vs Verbatim v17
# ---------------------------------------------------------------------------


def test_05_branch_a_dsp_parity_vs_verbatim_pipeline_v17(tmp_path: Path) -> None:
    dsp_cfg = BranchAReferenceConfig()

    if CHB01_01_EDF.is_file():
        edf_path = CHB01_01_EDF
        spec = _chb01_canonical_spec()
    else:
        records, edf_paths, labels = _make_mini_real_or_synth_edfs(tmp_path, n_files=1, duration_s=30)
        edf_path = edf_paths[records[0].filename]
        spec = build_canonical_channel_spec(labels, expected_sampling_rate_hz=256.0, patient_id="chb99")

    # 1. Compare verbatim v17 load_edf vs Layer 1 (uV float32) -> Layer 2 (MNE filter_data + notch_filter).
    v17_filt, v17_ch, v17_sf = load_and_filter_edf_v17_verbatim(edf_path, dsp_cfg, n_jobs=1)
    l1_raw_uv, l1_sf = extract_canonical_raw_uv(edf_path, spec)
    l2_filt = filter_continuous_mne_reference(l1_raw_uv, l1_sf, dsp_cfg, n_jobs=1)

    assert v17_sf == l1_sf == 256.0
    assert v17_filt.shape == l2_filt.shape
    assert len(v17_ch) == spec.n_channels
    # Quantization error from Layer 1 float32 storage before linear FIR filter is tiny (~1e-4 uV on ~100 uV EEG).
    m_l2 = compute_numerical_parity_metrics(v17_filt, l2_filt, atol=5e-3, rtol=1e-4)
    assert m_l2["passed_tolerance"], f"Layer 2 vs v17 load_edf parity failed: {m_l2}"
    assert m_l2["rmse"] < 1e-4

    # Verify Layer 1 is genuinely UNFILTERED (differs substantially from Layer 2 bandpass+notch output!).
    m_raw_vs_filt = compute_numerical_parity_metrics(l1_raw_uv[:, : 30 * 256], l2_filt[:, : 30 * 256], atol=1e-3, rtol=1e-3)
    assert m_raw_vs_filt["max_abs_err"] > 1.0

    # 2. Window slicing + 5-band Butterworth sosfiltfilt + per-window z-score + 128 Hz FIR decimation vs verbatim v17.
    # Take first 4 windows of v17_filt to test EXACT zero-error parity on Module 4 & Module 6 transforms.
    wins, starts, ends = slice_sliding_windows(v17_filt[:, : 30 * 256], sfreq=256.0, window_s=10.0, step_s=5.0)
    assert wins.shape[0] == 5

    sos_list = design_band_filters(dsp_cfg.bands, dsp_cfg.sfreq, dsp_cfg.band_filter_order)
    from scipy.signal import decimate as sp_decimate, sosfiltfilt

    # Verbatim v17 loop (lines 352-365 & 546-549)
    v17_mb_raw = np.stack(
        [np.stack([sosfiltfilt(s, w.astype(np.float64), axis=-1).astype(np.float32) for s in sos_list], axis=0) for w in wins],
        axis=0,
    )
    m_v17 = v17_mb_raw.mean(axis=3, keepdims=True)
    s_v17 = v17_mb_raw.std(axis=3, keepdims=True)
    v17_z = ((v17_mb_raw - m_v17) / (s_v17 + 1e-6)).astype(np.float32)
    v17_xds = np.stack(
        [
            sp_decimate(x, 2, axis=2, ftype="fir", zero_phase=True).transpose(2, 0, 1).reshape(1280, -1).astype(np.float32)
            for x in v17_z
        ],
        axis=0,
    )

    # New batched implementation
    new_z = compute_multiband_zscore_batch(wins, sos_list, zscore_eps=1e-6)
    m_z = compute_numerical_parity_metrics(v17_z, new_z, atol=1e-6, rtol=1e-6)
    assert m_z["passed_tolerance"]
    assert m_z["max_abs_err"] < 1e-6

    new_xds_tm = compute_model_ready_multiband(wins, dsp_cfg, ds_factor=2, axis_layout="time_major_flat")
    m_xds = compute_numerical_parity_metrics(v17_xds, new_xds_tm, atol=1e-5, rtol=1e-5)
    assert m_xds["passed_tolerance"]
    assert m_xds["max_abs_err"] < 1e-5

    # Verify round-trip layout conversion (bands_channels_time <-> time_major_flat) is bit-exact!
    new_xds_bct = compute_model_ready_multiband(wins, dsp_cfg, ds_factor=2, axis_layout="bands_channels_time")
    conv_tm = convert_multiband_layout(
        new_xds_bct,
        src_layout="bands_channels_time",
        dst_layout="time_major_flat",
        n_bands=5,
        n_channels=spec.n_channels,
    )
    assert np.array_equal(new_xds_tm, conv_tm)

    # Verify 256 Hz full-rate Layer 4 mode (ds_factor=1) keeps all 2560 samples cleanly!
    full_256 = compute_model_ready_multiband(wins, dsp_cfg, ds_factor=1, axis_layout="bands_channels_time")
    assert full_256.shape == (5, 5, spec.n_channels, 2560)
    assert np.array_equal(full_256, new_z)

    # Broadband energy parity
    ref_en = np.log1p(np.mean(wins.astype(np.float64) ** 2, axis=(1, 2))).astype(np.float32)
    assert np.array_equal(ref_en, compute_broadband_energy(wins))


# ---------------------------------------------------------------------------
# TEST 6: 4-Layer Storage Integrity & `.npy` Memmap vs Chunked HDF5 Equivalence
# ---------------------------------------------------------------------------


def test_06_four_layer_storage_and_npy_memmap_vs_hdf5_batch_parity(tmp_path: Path) -> None:
    records, edf_paths, labels = _make_mini_real_or_synth_edfs(tmp_path, n_files=1, duration_s=50)
    spec = build_canonical_channel_spec(labels, expected_sampling_rate_hz=256.0, patient_id="chb99")

    cfg = PreprocessingPipelineConfig(
        patient_id="chb99",
        cache_root=tmp_path / "cache",
        n_workers=1,
        materialize_layer4=True,
        layer4_ds_factor=2,
        layer4_axis_layout="bands_channels_time",
    )
    rep = run_patient_preprocessing(records, edf_paths, spec, cfg, repo_root=REPO_ROOT)
    assert rep.n_records == 1
    rec_id = records[0].record_id

    layout = CacheLayout(tmp_path / "cache")
    l1_ver = verify_shard_integrity(layout.layer1_dir("chb99"), rec_id, verify_sha256=True, verify_finite=True)
    l2_ver = verify_shard_integrity(layout.layer2_dir("chb99"), rec_id, verify_sha256=True, verify_finite=True)
    l3_ver = verify_shard_integrity(layout.layer3_dir("chb99"), rec_id, verify_sha256=True, verify_finite=True)
    l4_dir = layout.layer4_dir("chb99", repr_tag=cfg.effective_layer4_repr_tag())
    l4_ver = verify_shard_integrity(l4_dir, rec_id, verify_sha256=True, verify_finite=True)

    assert l1_ver.valid and l1_ver.metadata is not None and l1_ver.metadata.causality_tag == BRANCH_NEUTRAL_RAW_TAG
    assert l2_ver.valid and l2_ver.metadata is not None and l2_ver.metadata.causality_tag == OFFLINE_NON_CAUSAL_REFERENCE
    assert l3_ver.valid and l3_ver.metadata is not None and l3_ver.metadata.extra["raw_unnormalized"] is True
    assert l4_ver.valid and l4_ver.metadata is not None

    # Test 12 storage guard: Branch B requesting CAUSAL_STREAMING MUST reject Branch A non-causal shards!
    with pytest.raises(BranchMixError, match="causality_tag_mismatch"):
        open_verified_shard_array(
            layout.layer2_dir("chb99"),
            rec_id,
            "filtered_eeg_uv",
            expected_causality_tag="CAUSAL_STREAMING",
        )

    # Compare materialized random batch from `.npy` memmap vs chunked HDF5!
    x_npy_path = l4_dir / f"{rec_id}__X_multiband.npy"
    x_full = np.load(x_npy_path, allow_pickle=False)
    h5_path = write_hdf5_shard_atomic(tmp_path / "bench" / f"{rec_id}.h5", {"X_multiband": x_full}, chunk_rows=1)

    batch_indices = np.array([7, 0, 5, 2, 7, 1, 8, 3], dtype=np.int64)
    batch_npy = materialize_batch_from_npy_memmap(x_npy_path, batch_indices)
    batch_h5 = materialize_batch_from_hdf5(h5_path, "X_multiband", batch_indices)

    m = compute_numerical_parity_metrics(batch_npy, batch_h5, atol=0.0, rtol=0.0)
    assert m["exact_equality"] is True
    assert m["max_abs_err"] == 0.0
    assert m["mismatched_elements"] == 0


# ---------------------------------------------------------------------------
# TEST 7: Crash Recovery, Stale `.tmp` Cleanup, Corrupt Rebuild & Cached Skip
# ---------------------------------------------------------------------------


def test_07_atomic_crash_recovery_corrupt_shard_and_stale_tmp_cleanup(tmp_path: Path) -> None:
    records, edf_paths, labels = _make_mini_real_or_synth_edfs(tmp_path, n_files=2, duration_s=40)
    spec = build_canonical_channel_spec(labels, expected_sampling_rate_hz=256.0, patient_id="chb99")

    cfg = PreprocessingPipelineConfig(
        patient_id="chb99",
        cache_root=tmp_path / "cache",
        n_workers=1,
        materialize_layer4=True,
        layer4_ds_factor=2,
        resume=True,
        verify_cached_sha256=True,
    )
    rep1 = run_patient_preprocessing(records, edf_paths, spec, cfg, repo_root=REPO_ROOT)
    assert all(r.layer3_status == "built" for r in rep1.records)

    layout = CacheLayout(tmp_path / "cache")
    r0_id, r1_id = records[0].record_id, records[1].record_id
    l3_dir = layout.layer3_dir("chb99")
    l4_dir = layout.layer4_dir("chb99", repr_tag=cfg.effective_layer4_repr_tag())

    # Capture original SHA-256 & mtime for record 0 (surviving good shard) and record 1 (target for corruption).
    r0_se_path = l3_dir / f"{r0_id}__SE.npy"
    r0_se_sha_orig = compute_sha256(r0_se_path)
    r0_se_mtime_orig = os.path.getmtime(r0_se_path)

    r1_se_path = l3_dir / f"{r1_id}__SE.npy"
    r1_se_sha_orig = compute_sha256(r1_se_path)
    r1_x_path = l4_dir / f"{r1_id}__X_multiband.npy"
    r1_x_sha_orig = compute_sha256(r1_x_path)

    # Inject 3 real failure scenarios simultaneously:
    #   (a) Corrupt record 1 Layer 3 SE.npy bytes (keeping file size identical to test SHA-256 detection!)
    raw_bytes = bytearray(r1_se_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    r1_se_path.write_bytes(bytes(raw_bytes))

    #   (b) Delete record 1 Layer 4 .meta.json completion marker (simulating mid-commit crash)
    shard_meta_path(l4_dir, r1_id).unlink()

    #   (c) Plant orphaned stale .tmp.<pid> files in Layer 3 & Layer 4
    stale_l3 = l3_dir / f"{r1_id}__SE.npy.tmp.999999"
    stale_l4 = l4_dir / f"{r1_id}__X_multiband.npy.tmp.999999"
    stale_l3.write_bytes(b"partial_crash_garbage")
    stale_l4.write_bytes(b"partial_crash_garbage")

    # Verify corrupt shard is caught as INVALID before resume!
    check_bad = verify_shard_integrity(l3_dir, r1_id, verify_sha256=True)
    assert check_bad.valid is False
    assert check_bad.state == ShardState.INVALID
    assert "sha256_mismatch" in check_bad.reason

    # Resume pipeline!
    rep2 = run_patient_preprocessing(records, edf_paths, spec, cfg, repo_root=REPO_ROOT)

    # Stale .tmp files MUST be cleaned up!
    assert not stale_l3.exists()
    assert not stale_l4.exists()
    assert stale_l3.name in rep2.stale_tmp_cleaned["layer3_window_features"]
    assert stale_l4.name in rep2.stale_tmp_cleaned["layer4_model_ready"]

    # Record 0 MUST be skipped untouched (identical SHA-256 AND identical mtime!).
    rec0_res = next(r for r in rep2.records if r.record_id == r0_id)
    assert rec0_res.layer1_status == "skipped_cached"
    assert rec0_res.layer2_status == "skipped_cached"
    assert rec0_res.layer3_status == "skipped_cached"
    assert rec0_res.layer4_status == "skipped_cached"
    assert compute_sha256(r0_se_path) == r0_se_sha_orig
    assert os.path.getmtime(r0_se_path) == r0_se_mtime_orig

    # Record 1 Layer 1 & 2 skipped untouched; Layer 3 & 4 cleanly rebuilt with exact original SHA-256 & window count!
    rec1_res = next(r for r in rep2.records if r.record_id == r1_id)
    assert rec1_res.layer1_status == "skipped_cached"
    assert rec1_res.layer2_status == "skipped_cached"
    assert rec1_res.layer3_status.startswith("rebuilt:")
    assert rec1_res.layer4_status == "built"  # meta was deleted -> PENDING -> built
    assert compute_sha256(r1_se_path) == r1_se_sha_orig
    assert compute_sha256(r1_x_path) == r1_x_sha_orig
    assert rep2.total_raw_windows == rep1.total_raw_windows


# ---------------------------------------------------------------------------
# TEST 8: Decoupled 6-Fingerprint DAG Cache Invalidation Rules
# ---------------------------------------------------------------------------


def test_08_decoupled_dag_fingerprint_invalidation_and_selective_rebuild(tmp_path: Path) -> None:
    edf_sha = "a" * 64
    ch_id = "chb01_22ch_256hz_ed54ec80"
    chs = ("FP1-F7", "F7-T7")

    l1_a = compute_layer1_raw_fingerprint(raw_edf_sha256=edf_sha, channel_mapping_id=ch_id, canonical_channels=chs, sfreq_hz=256.0)
    sig_offline = compute_signal_preprocessing_fingerprint(
        raw_edf_sha256=edf_sha,
        channel_mapping_id=ch_id,
        canonical_channels=chs,
        sfreq_hz=256.0,
        causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
        filter_phase="zero",
    )
    sig_causal = compute_signal_preprocessing_fingerprint(
        raw_edf_sha256=edf_sha,
        channel_mapping_id=ch_id,
        canonical_channels=chs,
        sfreq_hz=256.0,
        causality_tag="CAUSAL_STREAMING",
        filter_phase="minimum_causal",
    )
    assert sig_offline != sig_causal

    win_fp = compute_window_geometry_fingerprint(window_s=10.0, step_s=5.0, sfreq_hz=256.0)
    ent_offline = compute_entropy_feature_fingerprint(signal_preprocessing_fingerprint=sig_offline, window_geometry_fingerprint=win_fp)
    ent_causal = compute_entropy_feature_fingerprint(signal_preprocessing_fingerprint=sig_causal, window_geometry_fingerprint=win_fp)
    mb_offline = compute_multiband_feature_fingerprint(signal_preprocessing_fingerprint=sig_offline, window_geometry_fingerprint=win_fp)
    mb_causal = compute_multiband_feature_fingerprint(signal_preprocessing_fingerprint=sig_causal, window_geometry_fingerprint=win_fp)
    assert ent_offline != ent_causal
    assert mb_offline != mb_causal

    feat_fp = compute_feature_representation_fingerprint(
        signal_preprocessing_fingerprint=sig_offline,
        window_geometry_fingerprint=win_fp,
        entropy_fingerprint=ent_offline,
        multiband_fingerprint=mb_offline,
    )

    lbl_a1 = compute_labeling_protocol_fingerprint(protocol_id="A1", pre_ictal_s=1800.0, sph_s=60.0, post_ictal_s=120.0, label_smooth=0.03)
    lbl_a0 = compute_labeling_protocol_fingerprint(protocol_id="A0", pre_ictal_s=1800.0, sph_s=60.0, post_ictal_s=120.0, label_smooth=0.03)
    assert lbl_a1 != lbl_a0

    split_s42 = compute_split_fingerprint(
        patient_id="chb01",
        protocol_id="A1",
        split_seed=42,
        labeling_protocol_fingerprint=lbl_a1,
        dataset_sha256_fingerprint="b" * 64,
    )
    split_s99 = compute_split_fingerprint(
        patient_id="chb01",
        protocol_id="A1",
        split_seed=99,
        labeling_protocol_fingerprint=lbl_a1,
        dataset_sha256_fingerprint="b" * 64,
    )
    assert split_s42 != split_s99

    # Changing train_seed or alarm threshold changes ONLY training_fingerprint — Layers 1-4 & split remain identical!
    tr_seed42 = compute_training_fingerprint(
        feature_representation_fingerprint=feat_fp,
        labeling_protocol_fingerprint=lbl_a1,
        split_fingerprint=split_s42,
        model_name="cnn_bilstm",
        train_seed=42,
        threshold_config={"thr_on": 0.50},
    )
    tr_seed77 = compute_training_fingerprint(
        feature_representation_fingerprint=feat_fp,
        labeling_protocol_fingerprint=lbl_a1,
        split_fingerprint=split_s42,
        model_name="cnn_bilstm",
        train_seed=77,
        threshold_config={"thr_on": 0.65},
    )
    assert tr_seed42 != tr_seed77
    assert l1_a == compute_layer1_raw_fingerprint(raw_edf_sha256=edf_sha, channel_mapping_id=ch_id, canonical_channels=chs, sfreq_hz=256.0)

    # End-to-end cache invalidation check on disk:
    # Modifying lp_hz (70.0 -> 45.0) MUST keep Layer 1 `skipped_cached` while rebuilding Layers 2, 3, and 4!
    records, edf_paths, labels = _make_mini_real_or_synth_edfs(tmp_path, n_files=1, duration_s=30)
    spec = build_canonical_channel_spec(labels, expected_sampling_rate_hz=256.0, patient_id="chb99")

    cfg_base = PreprocessingPipelineConfig(
        patient_id="chb99",
        cache_root=tmp_path / "dag_cache",
        dsp=BranchAReferenceConfig(lp_hz=70.0),
        n_workers=1,
        materialize_layer4=True,
        resume=True,
    )
    rep_base = run_patient_preprocessing(records, edf_paths, spec, cfg_base, repo_root=REPO_ROOT)
    assert rep_base.records[0].layer1_status == "built"

    cfg_lp45 = PreprocessingPipelineConfig(
        patient_id="chb99",
        cache_root=tmp_path / "dag_cache",
        dsp=BranchAReferenceConfig(lp_hz=45.0),
        n_workers=1,
        materialize_layer4=True,
        resume=True,
    )
    rep_lp45 = run_patient_preprocessing(records, edf_paths, spec, cfg_lp45, repo_root=REPO_ROOT)
    r0 = rep_lp45.records[0]
    assert r0.layer1_status == "skipped_cached"
    assert r0.layer2_status.startswith("rebuilt:fingerprint_mismatch")
    assert r0.layer3_status.startswith("rebuilt:fingerprint_mismatch")
    assert r0.layer4_status.startswith("rebuilt:fingerprint_mismatch")
