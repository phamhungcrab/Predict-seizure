"""Phase 06 Wave 1B tests: zero-lookahead causal DSP (`P06-B/C/D`), Branch B cache builder (`P06-E`),
anti-branch-mixing `DataLeakageError` guards, `v6.0.0` semantic provenance, matched `B1/B2/B3` YAML
contracts, and `CausalIncrementalTCNStreamer` (`P06-G`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.schema import BranchMode, ChannelMappingSpec, RecordMetadata
from src.models import (
    LightweightEEGViTModel,
    MultiScaleCNNTCNConfig,
    MultiScaleCNNTCNModel,
    build_model_from_config,
)
from src.models.cnn_tcn import CausalIncrementalTCNStreamer
from src.preprocessing.branch_b_pipeline import (
    BranchBPipelineConfig,
    build_branch_b_causal_caches,
)
from src.preprocessing.causal_dsp import (
    CAUSAL_ZERO_LOOKAHEAD_TAG,
    CausalDecimatorConfig,
    CausalFilterConfig,
    CausalMinimumPhaseFIRChain,
    CausalMultibandConfig,
    CausalMultibandFilterbank,
    CausalOnlineNormalizer,
    CausalOnlineNormalizerConfig,
    CausalPolyphaseDecimator2x,
    CausalSOSFilterChain,
    FILTER_FAMILY_MINPHASE_FIR_V1,
    FILTER_FAMILY_SOS_IIR_V1,
    build_chb01_continuity_schedule,
    characterize_filter_bank,
)
from src.preprocessing.dsp_parity import (
    BRANCH_NEUTRAL_RAW_TAG,
    BranchAReferenceConfig,
    filter_continuous_mne_reference,
)
from src.preprocessing.storage import write_shard_atomic
from src.training.datasets import (
    BranchProvenanceError,
    EEGWindowDataset,
    RepresentationMode,
    WindowSampleRef,
    iter_streaming_record_windows,
)
from src.training.identity import (
    ConfigConflictError,
    ExperimentConfigResolver,
    PREPROCESSING_CONTRACT_VERSION,
    PREPROCESSING_CONTRACT_VERSION_V6,
    build_preprocessing_semantic_spec,
    compute_preprocessing_semantic_fingerprint,
)
from src.training.split_reader import DataLeakageError

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_eeg(
    *,
    n_channels: int = 4,
    duration_s: float = 20.0,
    sfreq: float = 256.0,
    seed: int = 2026,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * sfreq))
    t = np.arange(n_samples, dtype=np.float64) / float(sfreq)
    sig = np.zeros((n_channels, n_samples), dtype=np.float64)
    for c in range(n_channels):
        sig[c] = (
            40.0 * np.sin(2.0 * np.pi * (3.0 + 0.5 * c) * t + 0.2 * c)
            + 20.0 * np.sin(2.0 * np.pi * 10.5 * t + c)
            + 12.0 * np.sin(2.0 * np.pi * 24.0 * t)
            + 15.0 * np.sin(2.0 * np.pi * 60.0 * t)  # 60 Hz mains interference
            + 5.0 * rng.standard_normal(n_samples)
            + 25.0 * (c + 1)  # DC offset
        )
    return sig


def _apply_future_perturbation(sig: np.ndarray, *, cut_idx: int, mode: str, sfreq: float = 256.0) -> np.ndarray:
    pert = sig.copy()
    n_rem = sig.shape[1] - cut_idx
    t_rem = np.arange(n_rem, dtype=np.float64) / float(sfreq)
    if mode == "pulse":
        pert[:, cut_idx + 1] += 5000.0
    elif mode == "oscillation":
        pert[:, cut_idx + 1 :] += 1500.0 * np.sin(2.0 * np.pi * 18.0 * t_rem[1:])
    elif mode == "noise":
        rng = np.random.default_rng(999)
        pert[:, cut_idx + 1 :] += 2000.0 * rng.standard_normal((sig.shape[0], n_rem - 1))
    elif mode == "chirp":
        phase = 2.0 * np.pi * (3.0 * t_rem[1:] + 4.0 * (t_rem[1:] ** 2))
        pert[:, cut_idx + 1 :] += 1800.0 * np.sin(phase)
    else:
        raise ValueError(f"Unknown perturbation mode: {mode}")
    return pert


# ---------------------------------------------------------------------------
# 1. P06-D Test 1: Synthetic Future Perturbation (Zero Look-Ahead Invariance)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pert_mode", ["pulse", "oscillation", "noise", "chirp"])
def test_01_p06d_synthetic_future_perturbation_zero_lookahead(pert_mode: str) -> None:
    """Perturbing samples strictly after t_cut alters Branch A before t_cut, while ALL Branch B
    causal DSP components achieve exact max_abs_diff == 0.0 for all outputs <= t_cut."""
    sfreq = 256.0
    sig_clean = _make_synthetic_eeg(n_channels=4, duration_s=20.0, sfreq=sfreq, seed=601)
    cut_idx = 2560  # t_cut = 10.0 s (inclusive index 0..cut_idx untouched; cut_idx+1.. perturbed)
    sig_pert = _apply_future_perturbation(sig_clean, cut_idx=cut_idx, mode=pert_mode, sfreq=sfreq)

    # Branch A offline zero-phase MNE filter MUST visibly leak future perturbation into t <= t_cut!
    cfg_a = BranchAReferenceConfig(sfreq=sfreq)
    y_a_clean = filter_continuous_mne_reference(sig_clean.astype(np.float32), sfreq, cfg_a)
    y_a_pert = filter_continuous_mne_reference(sig_pert.astype(np.float32), sfreq, cfg_a)
    branch_a_pre_cut_diff = float(np.max(np.abs(y_a_clean[:, : cut_idx + 1] - y_a_pert[:, : cut_idx + 1])))
    assert branch_a_pre_cut_diff > 1.0, (
        f"Expected Branch A offline zero-phase filter to leak '{pert_mode}' backward before t_cut, "
        f"got max_abs_diff={branch_a_pre_cut_diff}."
    )

    # Branch B #1: CausalSOSFilterChain (BOTH init modes: zero_state & first_sample_step_free)
    for init_mode in ("zero_state", "first_sample_step_free"):
        f_cfg = CausalFilterConfig(sfreq=sfreq, init_mode=init_mode, filter_family=FILTER_FAMILY_SOS_IIR_V1)
        y1 = CausalSOSFilterChain(f_cfg).process_chunk(sig_clean, return_float64=True)
        y2 = CausalSOSFilterChain(f_cfg).process_chunk(sig_pert, return_float64=True)
        assert float(np.max(np.abs(y1[:, : cut_idx + 1] - y2[:, : cut_idx + 1]))) == 0.0
        assert float(np.max(np.abs(y1[:, cut_idx + 1 :] - y2[:, cut_idx + 1 :]))) > 1.0

    # Branch B #2: Paired Same-Magnitude CausalMinimumPhaseFIRChain
    fir_cfg = CausalFilterConfig(sfreq=sfreq, init_mode="first_sample_step_free", filter_family=FILTER_FAMILY_MINPHASE_FIR_V1)
    yf1 = CausalMinimumPhaseFIRChain(fir_cfg).process_chunk(sig_clean, return_float64=True)
    yf2 = CausalMinimumPhaseFIRChain(fir_cfg).process_chunk(sig_pert, return_float64=True)
    assert float(np.max(np.abs(yf1[:, : cut_idx + 1] - yf2[:, : cut_idx + 1]))) == 0.0
    assert float(np.max(np.abs(yf1[:, cut_idx + 1 :] - yf2[:, cut_idx + 1 :]))) > 1.0

    # Branch B #3: CausalPolyphaseDecimator2x (128 Hz output sample idx <= cut_idx // 2)
    d1 = CausalPolyphaseDecimator2x(CausalDecimatorConfig(input_sfreq=sfreq)).process_chunk(sig_clean, return_float64=True)
    d2 = CausalPolyphaseDecimator2x(CausalDecimatorConfig(input_sfreq=sfreq)).process_chunk(sig_pert, return_float64=True)
    cut_128 = cut_idx // 2
    assert float(np.max(np.abs(d1[:, : cut_128 + 1] - d2[:, : cut_128 + 1]))) == 0.0
    assert float(np.max(np.abs(d1[:, cut_128 + 1 :] - d2[:, cut_128 + 1 :]))) > 1.0

    # Branch B #4: CausalMultibandFilterbank (5 bands @ 128 Hz)
    mb1 = CausalMultibandFilterbank(CausalMultibandConfig(sfreq=sfreq, ds_factor=2)).process_chunk(
        sig_clean, return_float64=True
    )
    mb2 = CausalMultibandFilterbank(CausalMultibandConfig(sfreq=sfreq, ds_factor=2)).process_chunk(
        sig_pert, return_float64=True
    )
    assert mb1.shape[0] == 5 and mb1.shape[1] == 4
    assert float(np.max(np.abs(mb1[:, :, : cut_128 + 1] - mb2[:, :, : cut_128 + 1]))) == 0.0
    assert float(np.max(np.abs(mb1[:, :, cut_128 + 1 :] - mb2[:, :, cut_128 + 1 :]))) > 0.5

    # Branch B #5: CausalOnlineNormalizer (both EWMA and Welford modes)
    for norm_mode in ("ewma", "welford"):
        n_cfg = CausalOnlineNormalizerConfig(mode=norm_mode, sfreq=sfreq, ewma_tau_s=10.0)
        z1 = CausalOnlineNormalizer(n_cfg).process_chunk(sig_clean, return_float64=True)
        z2 = CausalOnlineNormalizer(n_cfg).process_chunk(sig_pert, return_float64=True)
        assert float(np.max(np.abs(z1[:, : cut_idx + 1] - z2[:, : cut_idx + 1]))) == 0.0
        assert float(np.max(np.abs(z1[:, cut_idx + 1 :] - z2[:, cut_idx + 1 :]))) > 0.05


# ---------------------------------------------------------------------------
# 2. P06-D Tests 3 & 4: Prefix Equivalence, Chunk-Boundary Invariance, State Resume & Characterization
# ---------------------------------------------------------------------------


def test_02_p06d_prefix_equivalence_chunk_boundary_invariance_and_state_resume() -> None:
    """Verify full-record == prefix == chunked (1, 7, 32, 128, 256, 333) == state-resumed outputs,
    plus BIBO stability & frequency characterization of SOS IIR and Minimum-Phase FIR."""
    sfreq = 256.0
    sig = _make_synthetic_eeg(n_channels=3, duration_s=8.0, sfreq=sfreq, seed=602)
    n_samples = sig.shape[1]
    prefix_len = 1337
    chunk_sizes = (1, 7, 32, 128, 256, 333)

    # 2A. CausalSOSFilterChain: prefix + all chunk sizes + JSON state round-trip
    sos_cfg = CausalFilterConfig(sfreq=sfreq, init_mode="first_sample_step_free", filter_family=FILTER_FAMILY_SOS_IIR_V1)
    ref_full_f64 = CausalSOSFilterChain(sos_cfg).process_chunk(sig, return_float64=True)
    ref_full_f32 = CausalSOSFilterChain(sos_cfg).process_chunk(sig, return_float64=False)
    ref_prefix_f64 = CausalSOSFilterChain(sos_cfg).process_chunk(sig[:, :prefix_len], return_float64=True)
    assert float(np.max(np.abs(ref_full_f64[:, :prefix_len] - ref_prefix_f64))) == 0.0

    for csz in chunk_sizes:
        ch = CausalSOSFilterChain(sos_cfg)
        parts64 = [ch.process_chunk(sig[:, s : s + csz], return_float64=True) for s in range(0, n_samples, csz)]
        merged64 = np.concatenate(parts64, axis=-1)
        assert float(np.max(np.abs(merged64 - ref_full_f64))) < 1e-12
        ch32 = CausalSOSFilterChain(sos_cfg)
        parts32 = [ch32.process_chunk(sig[:, s : s + csz], return_float64=False) for s in range(0, n_samples, csz)]
        merged32 = np.concatenate(parts32, axis=-1)
        assert float(np.max(np.abs(merged32 - ref_full_f32))) < 1e-6

    # Mid-stream checkpoint serialize -> destroy -> restore -> exact 0.0 suffix diff!
    split_at = 911
    c_a = CausalSOSFilterChain(sos_cfg)
    _ = c_a.process_chunk(sig[:, :split_at], return_float64=True)
    saved_json = json.dumps(c_a.get_state())
    del c_a
    c_b = CausalSOSFilterChain(sos_cfg)
    c_b.set_state(json.loads(saved_json))
    suffix_b = c_b.process_chunk(sig[:, split_at:], return_float64=True)
    assert float(np.max(np.abs(suffix_b - ref_full_f64[:, split_at:]))) == 0.0

    # 2B. CausalMinimumPhaseFIRChain: chunk invariance + exact state resume
    fir_cfg = CausalFilterConfig(sfreq=sfreq, init_mode="first_sample_step_free", filter_family=FILTER_FAMILY_MINPHASE_FIR_V1)
    ref_fir = CausalMinimumPhaseFIRChain(fir_cfg).process_chunk(sig[:, :1024], return_float64=True)
    for csz in (7, 128, 333):
        fc = CausalMinimumPhaseFIRChain(fir_cfg)
        m_fir = np.concatenate([fc.process_chunk(sig[:, s : min(s + csz, 1024)], return_float64=True) for s in range(0, 1024, csz)], axis=-1)
        assert float(np.max(np.abs(m_fir - ref_fir))) < 1e-11
    fc1 = CausalMinimumPhaseFIRChain(fir_cfg)
    _ = fc1.process_chunk(sig[:, :500], return_float64=True)
    fir_state = json.loads(json.dumps(fc1.get_state()))
    fc1_suffix = fc1.process_chunk(sig[:, 500:1024], return_float64=True)
    fc2 = CausalMinimumPhaseFIRChain(fir_cfg)
    fc2.set_state(fir_state)
    fc2_suffix = fc2.process_chunk(sig[:, 500:1024], return_float64=True)
    assert float(np.max(np.abs(fc2_suffix - fc1_suffix))) == 0.0
    assert float(np.max(np.abs(fc2_suffix - ref_fir[:, 500:]))) < 1e-11

    # 2C. CausalPolyphaseDecimator2x: chunk invariance (including odd sizes 1, 7, 333!) + state resume
    dec_cfg = CausalDecimatorConfig(input_sfreq=sfreq)
    ref_dec = CausalPolyphaseDecimator2x(dec_cfg).process_chunk(sig, return_float64=True)
    assert ref_dec.shape == (3, n_samples // 2)
    for csz in chunk_sizes:
        dec = CausalPolyphaseDecimator2x(dec_cfg)
        parts = [dec.process_chunk(sig[:, s : s + csz], return_float64=True) for s in range(0, n_samples, csz)]
        merged = np.concatenate(parts, axis=-1)
        assert merged.shape == ref_dec.shape
        assert float(np.max(np.abs(merged - ref_dec))) < 1e-12
    d_a = CausalPolyphaseDecimator2x(dec_cfg)
    out_pre = d_a.process_chunk(sig[:, :777], return_float64=True)  # Odd split boundary!
    d_state = json.loads(json.dumps(d_a.get_state()))
    out_suf_a = d_a.process_chunk(sig[:, 777:], return_float64=True)
    d_b = CausalPolyphaseDecimator2x(dec_cfg)
    d_b.set_state(d_state)
    out_suf = d_b.process_chunk(sig[:, 777:], return_float64=True)
    assert float(np.max(np.abs(out_suf - out_suf_a))) == 0.0
    assert float(np.max(np.abs(np.concatenate([out_pre, out_suf], axis=-1) - ref_dec))) < 1e-12

    # 2D. CausalMultibandFilterbank: chunk invariance (1, 7, 32, 333) + state resume
    mb_cfg = CausalMultibandConfig(sfreq=sfreq, ds_factor=2)
    ref_mb = CausalMultibandFilterbank(mb_cfg).process_chunk(sig, return_float64=True)
    for csz in (1, 7, 32, 333):
        mb = CausalMultibandFilterbank(mb_cfg)
        merged_mb = np.concatenate(
            [mb.process_chunk(sig[:, s : s + csz], return_float64=True) for s in range(0, n_samples, csz)],
            axis=-1,
        )
        assert merged_mb.shape == ref_mb.shape
        assert float(np.max(np.abs(merged_mb - ref_mb))) < 1e-12
    mb_a = CausalMultibandFilterbank(mb_cfg)
    mb_pre = mb_a.process_chunk(sig[:, :513], return_float64=True)
    mb_state = json.loads(json.dumps(mb_a.get_state()))
    mb_suf_a = mb_a.process_chunk(sig[:, 513:], return_float64=True)
    mb_b = CausalMultibandFilterbank(mb_cfg)
    mb_b.set_state(mb_state)
    mb_suf = mb_b.process_chunk(sig[:, 513:], return_float64=True)
    assert float(np.max(np.abs(mb_suf - mb_suf_a))) == 0.0
    assert float(np.max(np.abs(np.concatenate([mb_pre, mb_suf], axis=-1) - ref_mb))) < 1e-12

    # 2E. CausalOnlineNormalizer: exact chunk invariance + state resume
    on_cfg = CausalOnlineNormalizerConfig(mode="ewma", sfreq=sfreq, ewma_tau_s=15.0)
    ref_on = CausalOnlineNormalizer(on_cfg).process_chunk(sig, return_float64=True)
    for csz in (1, 7, 333):
        on = CausalOnlineNormalizer(on_cfg)
        m_on = np.concatenate(
            [on.process_chunk(sig[:, s : s + csz], return_float64=True) for s in range(0, n_samples, csz)],
            axis=-1,
        )
        assert float(np.max(np.abs(m_on - ref_on))) == 0.0
    on_a = CausalOnlineNormalizer(on_cfg)
    _ = on_a.process_chunk(sig[:, :601], return_float64=True)
    on_state = json.loads(json.dumps(on_a.get_state()))
    on_b = CausalOnlineNormalizer(on_cfg)
    on_b.set_state(on_state)
    assert float(np.max(np.abs(on_b.process_chunk(sig[:, 601:], return_float64=True) - ref_on[:, 601:]))) == 0.0

    # 2F. Filter Bank Characterization (SOS IIR vs Minimum-Phase FIR)
    sos_char = characterize_filter_bank(CausalSOSFilterChain(sos_cfg))
    fir_char = characterize_filter_bank(CausalMinimumPhaseFIRChain(fir_cfg))
    assert sos_char["bibo_stable"] is True and sos_char["max_pole_radius"] < 1.0
    assert fir_char["bibo_stable"] is True and fir_char["max_pole_radius"] == 0.0
    assert sos_char["notch_attenuation_db"]["50Hz"] >= 20.0
    assert sos_char["notch_attenuation_db"]["60Hz"] >= 20.0
    assert fir_char["notch_attenuation_db"]["50Hz"] >= 40.0
    assert fir_char["notch_attenuation_db"]["60Hz"] >= 40.0
    assert abs(sos_char["passband_mean_gain_db"]) < 1.0
    assert abs(fir_char["passband_mean_gain_db"]) < 1.0
    assert sos_char["coefficients_sha256"] != fir_char["coefficients_sha256"]


# ---------------------------------------------------------------------------
# 3. Continuity Schedule, Branch B 4-Layer Pipeline & Dataset Loaders (B1/B2/B3)
# ---------------------------------------------------------------------------


def test_03_continuity_schedule_branch_b_pipeline_and_dataset_loaders(tmp_path: Path) -> None:
    """Verify 0.0 s carry-over, physical gap reset, EXPERIMENTAL_SPLIT_BOUNDARY_RESET,
    4-layer Branch B cache generation, and B1 (256 Hz) / B2 (128 Hz) / B3 (5-band) loading."""
    sfreq = 256.0
    n_channels = 4
    dur_s = 30.0
    n_samples = int(round(dur_s * sfreq))

    # rec_01 [0..30s], rec_02 [30..60s] (0.0s contiguous!), rec_03 [303..333s] (243.0s physical gap!)
    starts_s = [0, 30, 303]
    records: list[RecordMetadata] = []
    cache_root = tmp_path / "cache"
    l1_dir = cache_root / "shared_raw" / "syn06"
    raw_arrays: dict[str, np.ndarray] = {}

    for idx, t0 in enumerate(starts_s):
        rec_id = f"syn06_rec_{idx + 1:02d}"
        hh, mm, ss = t0 // 3600, (t0 % 3600) // 60, t0 % 60
        t1 = t0 + int(dur_s)
        eh, em, es = t1 // 3600, (t1 % 3600) // 60, t1 % 60
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id="syn06",
                filename=f"{rec_id}.edf",
                relative_path=f"syn06/{rec_id}.edf",
                byte_size=8192,
                sha256=f"{(idx + 100):064x}",
                edf_start_date="01.01.26",
                edf_start_time=f"{hh:02d}.{mm:02d}.{ss:02d}",
                edf_start_iso=f"2026-01-01T{hh:02d}:{mm:02d}:{ss:02d}+00:00",
                n_records=int(dur_s),
                record_duration_s=1.0,
                edf_duration_s=dur_s,
                sampling_rate_hz=sfreq,
                n_samples=n_samples,
                n_raw_channels=n_channels,
                raw_channel_names=tuple(f"CH{c}" for c in range(n_channels)),
                n_seizures=0,
                has_seizure_file=False,
                integrity_ok=True,
                summary_start_time=f"{hh:02d}:{mm:02d}:{ss:02d}",
                summary_end_time=f"{eh:02d}:{em:02d}:{es:02d}",
                summary_duration_s=dur_s,
                duration_mismatch_s=0.0,
                n_canonical_channels=n_channels,
                channel_mapping_id="syn06_4ch_256hz",
            )
        )
        sig = _make_synthetic_eeg(n_channels=n_channels, duration_s=dur_s, sfreq=sfreq, seed=700 + idx).astype(np.float32)
        raw_arrays[rec_id] = sig
        write_shard_atomic(
            l1_dir,
            layer="layer1_shared_raw",
            patient_id="syn06",
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag=BRANCH_NEUTRAL_RAW_TAG,
            fingerprint=f"fp_l1_{rec_id}",
            upstream_fingerprint=f"edf_{rec_id}",
            arrays={"eeg": sig},
            extra={"sfreq_hz": sfreq},
        )

    # 3A. Continuity schedule policies
    sched_phys = build_chb01_continuity_schedule(records, policy="physical_stream_continuity")
    assert [e.action for e in sched_phys["entries"]] == [
        "RESET_RECORDING_START",
        "CARRY_STATE",
        "RESET_PHYSICAL_GAP",
    ]
    assert sched_phys["n_chains"] == 2
    assert sched_phys["n_carry_transitions"] == 1
    assert sched_phys["n_physical_gap_resets"] == 1

    # Contiguous transition crossing fit_train -> outer_test MUST trigger EXPERIMENTAL_SPLIT_BOUNDARY_RESET!
    fake_split = {
        "fit_train": ["syn06_rec_01"],
        "outer_test": ["syn06_rec_02", "syn06_rec_03"],
    }
    sched_split = build_chb01_continuity_schedule(
        records, split_fold=fake_split, policy="split_isolated_physical_continuity"
    )
    assert [e.action for e in sched_split["entries"]] == [
        "RESET_RECORDING_START",
        "EXPERIMENTAL_SPLIT_BOUNDARY_RESET",
        "RESET_PHYSICAL_GAP",
    ]
    assert sched_split["n_split_boundary_resets"] == 1
    assert sched_split["n_chains"] == 3

    # 3B. Build all 4 Branch B causal cache layers (with physical continuity across rec_01 -> rec_02!)
    ch_spec = ChannelMappingSpec(
        channel_mapping_id="syn06_4ch_256hz",
        montage_scheme="synthetic",
        canonical_channels=("CH0", "CH1", "CH2", "CH3"),
        expected_sampling_rate_hz=sfreq,
        patient_id="syn06",
    )
    pipe_cfg = BranchBPipelineConfig(
        patient_id="syn06",
        cache_root=cache_root,
        continuity_policy="physical_stream_continuity",
        n_workers=2,
        resume=True,
    )
    summary = build_branch_b_causal_caches(
        records, pipe_cfg, channel_spec=ch_spec, summary_output_path=tmp_path / "branch_b_summary.json"
    )
    assert summary["causality_tag"] == CAUSAL_ZERO_LOOKAHEAD_TAG
    assert summary["n_records"] == 3
    assert summary["n_chains"] == 2
    assert summary["n_carry_transitions"] == 1

    # Re-running with resume=True MUST fast-reuse all chains without recomputing!
    summary_resume = build_branch_b_causal_caches(records, pipe_cfg, channel_spec=ch_spec)
    assert all(c["reused_chain"] is True for c in summary_resume["chain_results"])

    # Verify rec_02 Layer-2 256 Hz output matches continuous stream across rec_01 || rec_02 (exact state carry)!
    l2_256_dir = Path(summary["directories"]["layer2_causal_256hz"])
    l2_128_dir = Path(summary["directories"]["layer2_causal_broadband_128hz"])
    l4_mb_dir = Path(summary["directories"]["layer4_causal_multiband_128hz"])
    l3_ent_dir = Path(summary["directories"]["layer3_causal_entropy"])

    cat_12 = np.concatenate([raw_arrays["syn06_rec_01"], raw_arrays["syn06_rec_02"]], axis=-1)
    ref_chain_12 = CausalSOSFilterChain(pipe_cfg.filter_cfg).process_chunk(cat_12, return_float64=False)
    disk_r2 = np.load(l2_256_dir / "syn06_rec_02__filtered_eeg_uv.npy", allow_pickle=False)
    assert float(np.max(np.abs(disk_r2 - ref_chain_12[:, n_samples:]))) < 1e-6

    # 3C. Load through EEGWindowDataset & iter_streaming_record_windows for B1 (256 Hz), B2 (128 Hz), B3 (5-band)
    refs = [
        WindowSampleRef(
            patient_id="syn06",
            record_id="syn06_rec_01",
            window_id=f"syn06_rec_01_win_{i:06d}",
            local_window_idx=i,
            start_sample=i * 1280,
            end_sample=i * 1280 + 2560,
            label=0.0,
            sampling_rate=256.0,
        )
        for i in range(5)
    ]

    # B1: 256 Hz causal broadband + causal Branch B entropy
    ds_b1 = EEGWindowDataset(
        refs,
        temporal_layer_dir=l2_256_dir,
        entropy_layer_dir=l3_ent_dir,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
        representation_mode=RepresentationMode.RAW_256HZ,
        temporal_array_name="filtered_eeg_uv",
        per_window_zscore_on_raw_256hz=True,
        use_entropy=True,
    )
    it_b1 = ds_b1[0]
    assert it_b1["inputs"]["temporal"].shape == (4, 2560)
    assert it_b1["inputs"]["entropy"].shape == (12,)
    assert torch.all(torch.isfinite(it_b1["inputs"]["temporal"]))
    assert torch.all(torch.isfinite(it_b1["inputs"]["entropy"]))
    ds_b1.close()

    # B2: 128 Hz causal broadband (pre-decimated [C, N//2]) + causal Branch B entropy!
    ds_b2 = EEGWindowDataset(
        refs,
        temporal_layer_dir=l2_128_dir,
        entropy_layer_dir=l3_ent_dir,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
        representation_mode=RepresentationMode.RAW_128HZ,
        temporal_array_name="filtered_eeg_128hz_uv",
        per_window_zscore_on_raw_256hz=True,
        use_entropy=True,
    )
    it_b2 = ds_b2[1]
    assert it_b2["inputs"]["temporal"].shape == (4, 1280)
    assert it_b2["inputs"]["entropy"].shape == (12,)
    st_b2 = list(
        iter_streaming_record_windows(
            refs,
            temporal_layer_dir=l2_128_dir,
            entropy_layer_dir=l3_ent_dir,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.RAW_128HZ,
            temporal_array_name="filtered_eeg_128hz_uv",
            per_window_zscore_on_raw_256hz=True,
            use_entropy=True,
            batch_size=2,
        )
    )
    assert np.array_equal(st_b2[0]["inputs"]["temporal"][1].numpy(), it_b2["inputs"]["temporal"].numpy())
    ds_b2.close()

    # B3: 128 Hz causal 5-band multiband with true zero-entropy bypass!
    ds_b3 = EEGWindowDataset(
        refs,
        temporal_layer_dir=l4_mb_dir,
        entropy_layer_dir=None,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
        representation_mode=RepresentationMode.MULTIBAND_128HZ,
        temporal_array_name="X_multiband",
        use_entropy=False,
    )
    it_b3 = ds_b3[0]
    assert it_b3["inputs"]["temporal"].shape == (5, 4, 1280)
    assert "entropy" not in it_b3["inputs"]
    ds_b3.close()


# ---------------------------------------------------------------------------
# 4. P06-E Anti-Branch-Mixing Negative Tests, v6.0.0 Semantic Provenance & Matched YAMLs
# ---------------------------------------------------------------------------


def test_04_p06e_negative_anti_branch_mixing_v6_semantic_fp_and_yaml_contracts(tmp_path: Path) -> None:
    """Prove Branch B rejects Branch A non-causal temporal & entropy shards with DataLeakageError,
    validate v6.0.0 semantic fingerprint uniqueness, and resolve B1/B2/B3 locked YAML configs."""
    rng = np.random.default_rng(604)
    rec_id = "neg06_rec_01"
    ref = [
        WindowSampleRef(
            patient_id="neg06",
            record_id=rec_id,
            window_id=f"{rec_id}_win_000000",
            local_window_idx=0,
            start_sample=0,
            end_sample=2560,
            label=0.0,
            sampling_rate=256.0,
        )
    ]

    b_temp_dir = tmp_path / "branch_b" / "B_causal_sosfilt_256hz" / "neg06"
    a_temp_dir = tmp_path / "branch_a" / "A_offline_original_filter" / "neg06"
    a_ent_dir = tmp_path / "branch_a" / "window_features" / "neg06"

    write_shard_atomic(
        b_temp_dir,
        layer="branch_b_layer2_causal_256hz",
        patient_id="neg06",
        record_id=rec_id,
        filename=f"{rec_id}.edf",
        causality_tag=CAUSAL_ZERO_LOOKAHEAD_TAG,
        fingerprint="fp_b_t",
        upstream_fingerprint="fp_l1",
        arrays={"filtered_eeg_uv": rng.standard_normal((4, 2560)).astype(np.float32)},
    )
    write_shard_atomic(
        a_temp_dir,
        layer="branch_a_layer2_filtered",
        patient_id="neg06",
        record_id=rec_id,
        filename=f"{rec_id}.edf",
        causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
        fingerprint="fp_a_t",
        upstream_fingerprint="fp_l1",
        arrays={"filtered_eeg_uv": rng.standard_normal((4, 2560)).astype(np.float32)},
    )
    write_shard_atomic(
        a_ent_dir,
        layer="branch_a_layer3",
        patient_id="neg06",
        record_id=rec_id,
        filename=f"{rec_id}.edf",
        causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
        fingerprint="fp_a_e",
        upstream_fingerprint="fp_a_t",
        arrays={
            "SE": rng.uniform(0.2, 1.0, (2, 4)).astype(np.float32),
            "SPE": rng.uniform(0.2, 0.9, (2, 4)).astype(np.float32),
            "PE": rng.uniform(0.3, 0.9, (2, 4)).astype(np.float32),
        },
    )

    # 4A. Branch B MUST reject Branch A non-causal temporal shard with DataLeakageError (and BranchProvenanceError)!
    assert issubclass(BranchProvenanceError, DataLeakageError)
    with pytest.raises(DataLeakageError, match="Branch mixing rejected"):
        EEGWindowDataset(
            ref,
            temporal_layer_dir=a_temp_dir,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.RAW_256HZ,
            temporal_array_name="filtered_eeg_uv",
            use_entropy=False,
        )

    # 4B. Branch B MUST reject Branch A non-causal entropy even when temporal shard IS causal!
    with pytest.raises(DataLeakageError, match="Branch mixing rejected"):
        EEGWindowDataset(
            ref,
            temporal_layer_dir=b_temp_dir,
            entropy_layer_dir=a_ent_dir,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.RAW_256HZ,
            temporal_array_name="filtered_eeg_uv",
            use_entropy=True,
        )
    with pytest.raises(DataLeakageError, match="Branch mixing rejected"):
        next(
            iter_streaming_record_windows(
                ref,
                temporal_layer_dir=b_temp_dir,
                entropy_layer_dir=a_ent_dir,
                branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
                representation_mode=RepresentationMode.RAW_256HZ,
                temporal_array_name="filtered_eeg_uv",
                use_entropy=True,
            )
        )

    # 4C. Branch B MUST reject non-causal on-the-fly resample_poly & sosfiltfilt flags!
    with pytest.raises(DataLeakageError, match="resample_poly"):
        EEGWindowDataset(
            ref,
            temporal_layer_dir=b_temp_dir,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.RAW_256HZ,
            temporal_array_name="filtered_eeg_uv",
            broadband_decimate_256_to_128hz=True,
            use_entropy=False,
        )
    with pytest.raises(DataLeakageError, match="sosfiltfilt"):
        next(
            iter_streaming_record_windows(
                ref,
                temporal_layer_dir=b_temp_dir,
                branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
                representation_mode=RepresentationMode.RAW_256HZ,
                temporal_array_name="filtered_eeg_uv",
                on_the_fly_256hz_multiband=True,
                use_entropy=False,
            )
        )

    # 4D. ExperimentConfigResolver MUST reject Branch B pointing entropy_layer_rel to branch_a/!
    b1_yaml = REPO_ROOT / "configs" / "phase06_b1_eeg_vit_broadband_256hz_a1.yaml"
    with pytest.raises(ConfigConflictError, match="entropy_layer_rel"):
        ExperimentConfigResolver.resolve_experiment_config(
            b1_yaml,
            overrides={"entropy_layer_rel": "branch_a/window_features/chb01"},
            repo_root=REPO_ROOT,
            validate_manifests_on_disk=False,
        )

    # 4E. v6.0.0 Preprocessing Semantic Fingerprint (all 13 fields + backward-compat v5.1.0 for Branch A)
    spec_a_legacy = build_preprocessing_semantic_spec(branch_mode="branch_a_offline")
    assert spec_a_legacy["preprocessing_contract_version"] == PREPROCESSING_CONTRACT_VERSION

    spec_b_sos = build_preprocessing_semantic_spec(
        branch_mode="branch_b_causal_streaming",
        filter_family=FILTER_FAMILY_SOS_IIR_V1,
        filter_coefficients_sha256="1" * 64,
        channel_mapping_sha256="2" * 64,
        representation_mode="raw_256hz",
        temporal_sfreq_hz=256.0,
        n_bands=1,
        use_entropy=True,
    )
    required_v6_keys = {
        "filter_coefficients_sha256",
        "filter_family",
        "filter_causality",
        "filtering_scope",
        "filter_state_policy",
        "warmup_policy",
        "resampling_semantics",
        "normalization_semantics",
        "representation_mode",
        "entropy_algorithm_and_input_causality",
        "temporal_sfreq_hz",
        "channel_mapping_sha256",
        "preprocessing_contract_version",
    }
    assert required_v6_keys.issubset(spec_b_sos.keys())
    assert spec_b_sos["preprocessing_contract_version"] == PREPROCESSING_CONTRACT_VERSION_V6

    spec_b_fir = build_preprocessing_semantic_spec(
        branch_mode="branch_b_causal_streaming",
        filter_family=FILTER_FAMILY_MINPHASE_FIR_V1,
        filter_coefficients_sha256="3" * 64,
        channel_mapping_sha256="2" * 64,
        representation_mode="raw_256hz",
        temporal_sfreq_hz=256.0,
        n_bands=1,
        use_entropy=True,
    )
    spec_b_128 = build_preprocessing_semantic_spec(
        branch_mode="branch_b_causal_streaming",
        filter_family=FILTER_FAMILY_SOS_IIR_V1,
        filter_coefficients_sha256="1" * 64,
        channel_mapping_sha256="2" * 64,
        representation_mode="raw_128hz",
        temporal_sfreq_hz=128.0,
        n_bands=1,
        use_entropy=True,
    )
    spec_b_state = build_preprocessing_semantic_spec(
        branch_mode="branch_b_causal_streaming",
        filter_family=FILTER_FAMILY_SOS_IIR_V1,
        filter_coefficients_sha256="1" * 64,
        filter_state_policy="physical_stream_continuity",
        channel_mapping_sha256="2" * 64,
        representation_mode="raw_256hz",
        temporal_sfreq_hz=256.0,
        n_bands=1,
        use_entropy=True,
    )
    fps = [compute_preprocessing_semantic_fingerprint(s) for s in (spec_a_legacy, spec_b_sos, spec_b_fir, spec_b_128, spec_b_state)]
    assert len(set(fps)) == 5

    # 4F. Validate matched baselines master YAML + standalone B1, B2, B3 YAMLs!
    master = yaml.safe_load((REPO_ROOT / "configs" / "phase06_branch_b_matched_baselines.yaml").read_text(encoding="utf-8"))
    assert master["shared_protocol"]["seeds"] == [42, 123, 2026]
    assert master["stage_1_window_end_causality_matched_baselines"]["primary_baseline_ids"] == [
        "B1_eeg_vit_broadband_256hz",
        "B2_eeg_vit_broadband_128hz",
        "B3_cnn_tcn_temporal_only_5band_128hz",
    ]
    assert "SR3_counterpart_cnn_tcn_broadband_256hz_rf_matched" in master["secondary_controls"]
    assert master["secondary_controls"]["SR3_counterpart_cnn_tcn_broadband_256hz_rf_matched"]["primary_baseline"] is False

    for yaml_name, expected_cls, expected_params, expected_sfreq, expected_ent in (
        ("phase06_b1_eeg_vit_broadband_256hz_a1.yaml", LightweightEEGViTModel, 176_481, 256.0, True),
        ("phase06_b2_eeg_vit_broadband_128hz_a1.yaml", LightweightEEGViTModel, 176_481, 128.0, True),
        ("phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml", MultiScaleCNNTCNModel, 128_097, 128.0, False),
    ):
        res = ExperimentConfigResolver.resolve_experiment_config(
            REPO_ROOT / "configs" / yaml_name,
            repo_root=REPO_ROOT,
            validate_manifests_on_disk=True,
        )
        assert res["branch"] == "branch_b"
        assert res["dataset"]["branch_mode"] == "branch_b_causal_streaming"
        assert math.isclose(float(res["dataset"]["temporal_sfreq_hz"]), expected_sfreq, abs_tol=1e-6)
        model = build_model_from_config(res["model"])
        assert isinstance(model, expected_cls)
        assert model.use_entropy is expected_ent
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected_params


# ---------------------------------------------------------------------------
# 5. P06-G: CausalIncrementalTCNStreamer Equivalence & Exact State Resume
# ---------------------------------------------------------------------------


def test_05_p06g_causal_incremental_tcn_streamer_equivalence_and_resume() -> None:
    """Verify causal_padding=True strict future invariance, exact incremental ring-buffer parity vs
    full-sequence causal conv, isolated-window parity, and exact 0.0 mid-stream checkpoint resume."""
    torch.manual_seed(605)
    model = MultiScaleCNNTCNModel(
        MultiScaleCNNTCNConfig(
            n_bands=5,
            n_channels=4,
            use_entropy=False,
            causal_padding=True,
            stem_stride=2,
            stage2_stride=2,
            dilations=(1, 2, 4, 8),
        )
    )
    model.eval()
    # Populate non-trivial running BN stats so BN in eval mode exercises real scaling/shifting.
    with torch.no_grad():
        model.train()
        _ = model(torch.randn(4, 5, 4, 256))
        model.eval()

    x_full = torch.randn(1, 5, 4, 2560)
    x_cf = model._prepare_temporal_channels_first(x_full)

    # 5A. Intra-window causal_padding=True future perturbation invariance
    cut_step = 150  # output stride = 4 -> input index <= 4 * 150 = 600
    x_cf_pert = x_cf.clone()
    x_cf_pert[:, :, 4 * cut_step + 1 :] += 1000.0
    with torch.no_grad():
        h_clean = model.forward_temporal_features(x_cf)
        h_pert = model.forward_temporal_features(x_cf_pert)
    assert float((h_clean[:, :, : cut_step + 1] - h_pert[:, :, : cut_step + 1]).abs().max().item()) == 0.0

    # 5B. Incremental ring-buffer streaming (640-sample 5s steps AND 16-sample tiny steps) matches full sequence!
    for chunk_len in (640, 16):
        streamer = CausalIncrementalTCNStreamer(model, window_samples=1280)
        outs = [streamer.step_features(x_full[:, :, :, s : s + chunk_len]) for s in range(0, 2560, chunk_len)]
        h_inc = torch.cat(outs, dim=-1)
        assert h_inc.shape == h_clean.shape
        assert float((h_inc - h_clean).abs().max().item()) < 1e-4

    # 5C. Isolated 10s window parity (reset -> push 2x 5s chunks -> predict == direct model(x_win))
    x_win = x_full[:, :, :, :1280]
    streamer_win = CausalIncrementalTCNStreamer(model, window_samples=1280)
    streamer_win.step_features(x_win[:, :, :, :640])
    streamer_win.step_features(x_win[:, :, :, 640:])
    out_stream = streamer_win.predict_current_window()
    with torch.no_grad():
        out_direct = model(x_win)
    assert float((out_stream.logits - out_direct.logits).abs().max().item()) < 1e-4
    assert float((out_stream.urgency - out_direct.urgency).abs().max().item()) < 1e-4

    # 5D. Exact mid-stream checkpoint serialization & restore -> max_abs_diff == 0.0!
    s_ref = CausalIncrementalTCNStreamer(model, window_samples=1280)
    _ = s_ref.step_features(x_full[:, :, :, :1280])
    h_ref_tail = s_ref.step_features(x_full[:, :, :, 1280:])
    pred_ref = s_ref.predict_current_window()

    s_a = CausalIncrementalTCNStreamer(model, window_samples=1280)
    _ = s_a.step_features(x_full[:, :, :, :1280])
    ckpt_json = json.dumps(s_a.get_state())
    del s_a

    s_b = CausalIncrementalTCNStreamer(model, window_samples=1280)
    s_b.set_state(json.loads(ckpt_json))
    h_b_tail = s_b.step_features(x_full[:, :, :, 1280:])
    pred_b = s_b.predict_current_window()
    assert float((h_b_tail - h_ref_tail).abs().max().item()) == 0.0
    assert float((pred_b.logits - pred_ref.logits).abs().max().item()) == 0.0
    assert float((pred_b.urgency - pred_ref.urgency).abs().max().item()) == 0.0
