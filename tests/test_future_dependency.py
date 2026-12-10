"""Synthetic future-dependency (look-ahead leakage) audit for EEG DSP pipelines.

Tests and quantifies three distinct causality regimes on synthetic 256 Hz EEG:
  - Case 1 (Full-recording non-causal filtering, as in pipeline_3e_v17 load_edf):
    Perturbations strictly at t >= t_cutoff leak backward into t < t_cutoff.
  - Case 2 (Buffer-causal / window-local non-causal filtering on [t_cutoff - W, t_cutoff)):
    Zero dependency on t >= t_cutoff (max_abs_diff == 0.0), but non-causal inside
    the 10 s window when samples near the right edge of the window are perturbed.
  - Case 3 (Branch B true causal streaming via scipy.signal.sosfilt with zi state):
    Zero dependency on t >= t_cutoff across the entire continuous stream
    (max_abs_diff == 0.0) AND bit-consistent chunked streaming equivalence.

Run pytest:
    pytest tests/test_future_dependency.py -v

Regenerate artifacts/phase01/lookahead_synthetic_audit.json:
    python tests/test_future_dependency.py --write-artifact
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pytest
from scipy.signal import (
    butter,
    decimate as sp_decimate,
    iirnotch,
    sosfilt,
    sosfilt_zi,
    sosfiltfilt,
    tf2sos,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = REPO_ROOT / "artifacts" / "phase01" / "lookahead_synthetic_audit.json"

SFREQ: float = 256.0
DURATION_S: int = 60
N_CHANNELS: int = 4
WINDOW_S: int = 10
T_CUTOFF_S: float = 30.0
WIN_START_S: float = T_CUTOFF_S - WINDOW_S  # 20.0 s
HP_HZ: float = 0.5
LP_HZ: float = 70.0
NOTCH_V17: list[float] = [50.0, 60.0]
NOTCH_US: float = 60.0
DS_FACTOR: int = 2
BANDS: list[tuple[str, float, float]] = [
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 70.0),
]
SEED: int = 42
DIFF_TOL_UV: float = 1e-12


def _make_synthetic_pair(
    sfreq: float = SFREQ,
    duration_s: int = DURATION_S,
    n_channels: int = N_CHANNELS,
    t_cutoff_s: float = T_CUTOFF_S,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (sig_a_volts, sig_b_volts, cutoff_idx) identical for idx < cutoff_idx."""
    n_samples = int(round(duration_s * sfreq))
    cutoff_idx = int(round(t_cutoff_s * sfreq))
    rng = np.random.default_rng(seed)

    t = np.arange(n_samples, dtype=np.float64) / sfreq
    # Realistic multi-frequency background EEG (~20 uV RMS) in Volts (MNE convention)
    base_osc = (
        15e-6 * np.sin(2.0 * np.pi * 10.0 * t)
        + 10e-6 * np.sin(2.0 * np.pi * 2.5 * t)
        + 5e-6 * np.sin(2.0 * np.pi * 22.0 * t)
    )
    noise = rng.standard_normal((n_channels, n_samples)) * 12e-6
    sig_a = base_osc[None, :] + noise

    sig_b = sig_a.copy()
    # Perturb strictly at t >= t_cutoff (idx >= cutoff_idx): step + 25 Hz ictal-like burst
    t_post = t[cutoff_idx:] - t_cutoff_s
    perturbation = 400e-6 + 200e-6 * np.sin(2.0 * np.pi * 25.0 * t_post)
    sig_b[:, cutoff_idx:] += perturbation[None, :]

    assert np.array_equal(sig_a[:, :cutoff_idx], sig_b[:, :cutoff_idx])
    return sig_a, sig_b, cutoff_idx


def _design_band_sos(sfreq: float = SFREQ, order: int = 4) -> dict[str, np.ndarray]:
    nyq = sfreq / 2.0
    out: dict[str, np.ndarray] = {}
    for name, lo, hi in BANDS:
        lo_n = max(lo / nyq, 1e-6)
        hi_n = min(hi / nyq, 0.999)
        out[name] = butter(order, [lo_n, hi_n], btype="bandpass", output="sos")
    return out


def _measure_prefix_leakage(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    cutoff_idx: int,
    sfreq: float = SFREQ,
    tol: float = DIFF_TOL_UV,
) -> dict[str, Any]:
    """Compute max_abs_diff and temporal leakage radius strictly before cutoff_idx."""
    diff = np.abs(arr_a[..., :cutoff_idx] - arr_b[..., :cutoff_idx])
    max_diff = float(np.max(diff))
    # Collapse channel/band axes to find earliest leaked sample index < cutoff_idx
    if diff.ndim > 1:
        diff_time = np.max(diff, axis=tuple(range(diff.ndim - 1)))
    else:
        diff_time = diff
    leaked_indices = np.where(diff_time > tol)[0]
    if len(leaked_indices) == 0:
        radius_samples = 0
        earliest_idx = None
    else:
        earliest_idx = int(leaked_indices[0])
        radius_samples = int(cutoff_idx - earliest_idx)
    return {
        "max_abs_diff": max_diff,
        "leakage_radius_samples": radius_samples,
        "leakage_radius_s": round(radius_samples / sfreq, 6),
        "earliest_leaked_sample_idx": earliest_idx,
        "has_future_leakage": bool(max_diff > tol),
    }


def _normalize_multiband_window(mb: np.ndarray) -> np.ndarray:
    """Exact replica of pipeline_3e_v17.normalize_multiband on a single (B, C, T) window."""
    m = mb.mean(axis=2, keepdims=True)
    s = mb.std(axis=2, keepdims=True)
    return ((mb - m) / (s + 1e-6)).astype(np.float32)


def _causal_preprocess_stream(
    x_uv: np.ndarray,
    sos_bp: np.ndarray,
    sos_notch: np.ndarray,
    band_sos: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Branch B causal streaming filter chain using sosfilt(..., zi=...)."""
    n_ch = x_uv.shape[0]
    zi_bp_unit = sosfilt_zi(sos_bp)
    zi_n_unit = sosfilt_zi(sos_notch)

    bp_out = np.empty_like(x_uv, dtype=np.float64)
    for c in range(n_ch):
        y1, _ = sosfilt(sos_bp, x_uv[c], zi=zi_bp_unit * x_uv[c, 0])
        y2, _ = sosfilt(sos_notch, y1, zi=zi_n_unit * y1[0])
        bp_out[c] = y2

    bands_out: dict[str, np.ndarray] = {}
    for name, sos in band_sos.items():
        zi_b_unit = sosfilt_zi(sos)
        b_arr = np.empty_like(bp_out, dtype=np.float64)
        for c in range(n_ch):
            b_arr[c], _ = sosfilt(sos, bp_out[c], zi=zi_b_unit * bp_out[c, 0])
        bands_out[name] = b_arr

    return bp_out, bands_out


def _causal_preprocess_chunked(
    x_uv: np.ndarray,
    sos_bp: np.ndarray,
    sos_notch: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    """Chunk-by-chunk stateful causal streaming (1 s chunks = 256 samples)."""
    n_ch, n_t = x_uv.shape
    zi_bp = [sosfilt_zi(sos_bp) * x_uv[c, 0] for c in range(n_ch)]
    zi_n = [None for _ in range(n_ch)]
    out = np.empty_like(x_uv, dtype=np.float64)
    for start in range(0, n_t, chunk_size):
        end = min(start + chunk_size, n_t)
        for c in range(n_ch):
            y1, zi_bp[c] = sosfilt(sos_bp, x_uv[c, start:end], zi=zi_bp[c])
            if zi_n[c] is None:
                zi_n[c] = sosfilt_zi(sos_notch) * y1[0]
            y2, zi_n[c] = sosfilt(sos_notch, y1, zi=zi_n[c])
            out[c, start:end] = y2
    return out


def run_synthetic_lookahead_audit() -> dict[str, Any]:
    """Execute the complete synthetic look-ahead leakage benchmark and return structured JSON."""
    sig_a, sig_b, cutoff_idx = _make_synthetic_pair()
    win_start_idx = int(round(WIN_START_S * SFREQ))
    band_sos = _design_band_sos(SFREQ, order=4)

    info = mne.create_info(
        [f"EEG{i}" for i in range(N_CHANNELS)],
        SFREQ,
        ch_types=["eeg"] * N_CHANNELS,
    )

    # Exact MNE FIR filter specification used in pipeline_3e_v17.load_edf (L228-229)
    h_bp = mne.filter.create_filter(sig_a, SFREQ, l_freq=HP_HZ, h_freq=LP_HZ, verbose=False)
    bp_taps = int(len(h_bp))
    bp_half_samples = (bp_taps - 1) // 2

    # --- CASE 1a: MNE raw.filter(0.5, 70.0) on full recording before slicing ---
    raw_a_bp = mne.io.RawArray(sig_a.copy(), info, verbose=False)
    raw_b_bp = mne.io.RawArray(sig_b.copy(), info, verbose=False)
    raw_a_bp.filter(HP_HZ, LP_HZ, verbose=False)
    raw_b_bp.filter(HP_HZ, LP_HZ, verbose=False)
    res_1a = _measure_prefix_leakage(
        raw_a_bp.get_data() * 1e6,
        raw_b_bp.get_data() * 1e6,
        cutoff_idx,
    )
    res_1a["filter_taps"] = bp_taps
    res_1a["theoretical_half_taps"] = bp_half_samples
    res_1a["unit"] = "uV"

    # --- CASE 1b: MNE raw.notch_filter([50, 60]) on full recording ---
    raw_a_n = mne.io.RawArray(sig_a.copy(), info, verbose=False)
    raw_b_n = mne.io.RawArray(sig_b.copy(), info, verbose=False)
    raw_a_n.notch_filter(freqs=NOTCH_V17, verbose=False)
    raw_b_n.notch_filter(freqs=NOTCH_V17, verbose=False)
    res_1b = _measure_prefix_leakage(
        raw_a_n.get_data() * 1e6,
        raw_b_n.get_data() * 1e6,
        cutoff_idx,
    )
    res_1b["unit"] = "uV"

    # --- CASE 1c: Combined pipeline_3e_v17 load_edf (bp + notch [50, 60]) ---
    raw_a_bp.notch_filter(freqs=NOTCH_V17, verbose=False)
    raw_b_bp.notch_filter(freqs=NOTCH_V17, verbose=False)
    data_a_uv = raw_a_bp.get_data() * 1e6
    data_b_uv = raw_b_bp.get_data() * 1e6
    res_1c = _measure_prefix_leakage(data_a_uv, data_b_uv, cutoff_idx)
    res_1c["unit"] = "uV"

    # --- CASE 1d: Full pipeline_3e_v17 chain into window [20s, 30s) ---
    # load_edf (Case 1) -> slice [20s, 30s) -> multiband sosfiltfilt -> z-score -> decimate(q=2, zero_phase=True)
    win_a_v17 = data_a_uv[:, win_start_idx:cutoff_idx]
    win_b_v17 = data_b_uv[:, win_start_idx:cutoff_idx]
    mb_a_v17 = np.stack([sosfiltfilt(sos, win_a_v17, axis=-1) for sos in band_sos.values()], axis=0)
    mb_b_v17 = np.stack([sosfiltfilt(sos, win_b_v17, axis=-1) for sos in band_sos.values()], axis=0)
    per_band_case1d = {}
    for bi, (bname, _, _) in enumerate(BANDS):
        per_band_case1d[bname] = {
            "max_abs_diff_uV": float(np.max(np.abs(mb_a_v17[bi] - mb_b_v17[bi]))),
        }
    norm_a_v17 = _normalize_multiband_window(mb_a_v17)
    norm_b_v17 = _normalize_multiband_window(mb_b_v17)
    dec_a_v17 = sp_decimate(norm_a_v17, DS_FACTOR, axis=2, ftype="fir", zero_phase=True)
    dec_b_v17 = sp_decimate(norm_b_v17, DS_FACTOR, axis=2, ftype="fir", zero_phase=True)
    res_1d = {
        "window_interval_s": [WIN_START_S, T_CUTOFF_S],
        "per_band_raw_uV": per_band_case1d,
        "max_abs_diff_multiband_uV": float(np.max(np.abs(mb_a_v17 - mb_b_v17))),
        "max_abs_diff_normalized_zscore": float(np.max(np.abs(norm_a_v17 - norm_b_v17))),
        "max_abs_diff_decimated_model_input": float(np.max(np.abs(dec_a_v17 - dec_b_v17))),
        "has_future_leakage": bool(np.max(np.abs(dec_a_v17 - dec_b_v17)) > DIFF_TOL_UV),
    }

    # --- CASE 1e: Full-recording sosfiltfilt (order=4 -> effective order=8 IIR) ---
    sig_a_uv = sig_a * 1e6
    sig_b_uv = sig_b * 1e6
    res_1e_bands: dict[str, Any] = {}
    for bname, sos in band_sos.items():
        fa = sosfiltfilt(sos, sig_a_uv, axis=-1)
        fb = sosfiltfilt(sos, sig_b_uv, axis=-1)
        m = _measure_prefix_leakage(fa, fb, cutoff_idx)
        m["unit"] = "uV"
        res_1e_bands[bname] = m

    # --- CASE 2a: Window-local (buffer-causal) sosfiltfilt + decimate on [20s, 30s) ---
    win_a_raw = sig_a_uv[:, win_start_idx:cutoff_idx]
    win_b_raw = sig_b_uv[:, win_start_idx:cutoff_idx]
    mb_a_local = np.stack([sosfiltfilt(sos, win_a_raw, axis=-1) for sos in band_sos.values()], axis=0)
    mb_b_local = np.stack([sosfiltfilt(sos, win_b_raw, axis=-1) for sos in band_sos.values()], axis=0)
    norm_a_local = _normalize_multiband_window(mb_a_local)
    norm_b_local = _normalize_multiband_window(mb_b_local)
    dec_a_local = sp_decimate(norm_a_local, DS_FACTOR, axis=2, ftype="fir", zero_phase=True)
    dec_b_local = sp_decimate(norm_b_local, DS_FACTOR, axis=2, ftype="fir", zero_phase=True)
    res_2a = {
        "window_interval_s": [WIN_START_S, T_CUTOFF_S],
        "max_abs_diff_multiband_uV": float(np.max(np.abs(mb_a_local - mb_b_local))),
        "max_abs_diff_decimated_model_input": float(np.max(np.abs(dec_a_local - dec_b_local))),
        "has_future_leakage_beyond_window_end": bool(
            np.max(np.abs(dec_a_local - dec_b_local)) > DIFF_TOL_UV
        ),
    }

    # --- CASE 2b & 2c: Within-window non-causality (perturbation at last 1s of [20s, 30s)) ---
    inner_cut = int(round((WINDOW_S - 1.0) * SFREQ))  # 9.0 s into the 10 s window
    win_b_inner = win_a_raw.copy()
    win_b_inner[:, inner_cut:] += 500.0  # uV perturbation strictly in [29s, 30s)
    res_2b_bands: dict[str, Any] = {}
    for bname, sos in band_sos.items():
        fa_in = sosfiltfilt(sos, win_a_raw, axis=-1)
        fb_in = sosfiltfilt(sos, win_b_inner, axis=-1)
        m = _measure_prefix_leakage(fa_in, fb_in, inner_cut)
        m["unit"] = "uV"
        res_2b_bands[bname] = m

    dec_in_a = sp_decimate(win_a_raw, DS_FACTOR, axis=-1, ftype="fir", zero_phase=True)
    dec_in_b = sp_decimate(win_b_inner, DS_FACTOR, axis=-1, ftype="fir", zero_phase=True)
    res_2c = _measure_prefix_leakage(
        dec_in_a,
        dec_in_b,
        inner_cut // DS_FACTOR,
        sfreq=SFREQ / DS_FACTOR,
    )
    res_2c["decimated_sfreq_hz"] = SFREQ / DS_FACTOR
    res_2c["fir_taps_resample_poly"] = 2 * (10 * DS_FACTOR) + 1  # 41-tap single-pass Hamming FIR via resample_poly
    res_2c["unit"] = "uV"

    # --- CASE 3: Branch B true causal streaming via sosfilt(..., zi=...) ---
    nyq = SFREQ / 2.0
    sos_bp_causal = butter(4, [HP_HZ / nyq, LP_HZ / nyq], btype="bandpass", output="sos")
    b_n60, a_n60 = iirnotch(NOTCH_US, Q=30.0, fs=SFREQ)
    sos_n60_causal = tf2sos(b_n60, a_n60)

    bp_a_c, bands_a_c = _causal_preprocess_stream(sig_a_uv, sos_bp_causal, sos_n60_causal, band_sos)
    bp_b_c, bands_b_c = _causal_preprocess_stream(sig_b_uv, sos_bp_causal, sos_n60_causal, band_sos)

    res_3_bp = _measure_prefix_leakage(bp_a_c, bp_b_c, cutoff_idx)
    res_3_bp["unit"] = "uV"
    res_3_bands: dict[str, Any] = {}
    for bname in band_sos:
        m = _measure_prefix_leakage(bands_a_c[bname], bands_b_c[bname], cutoff_idx)
        m["unit"] = "uV"
        res_3_bands[bname] = m

    # Causal decimation (zero_phase=False) strictly causal wrt future samples
    dec_a_causal = sp_decimate(bp_a_c, DS_FACTOR, axis=-1, ftype="fir", zero_phase=False)
    dec_b_causal = sp_decimate(bp_b_c, DS_FACTOR, axis=-1, ftype="fir", zero_phase=False)
    res_3_dec = _measure_prefix_leakage(
        dec_a_causal,
        dec_b_causal,
        cutoff_idx // DS_FACTOR,
        sfreq=SFREQ / DS_FACTOR,
    )
    res_3_dec["unit"] = "uV"

    # Chunked streaming equivalence (256-sample / 1 s chunks vs full-stream causal sosfilt)
    bp_a_chunked = _causal_preprocess_chunked(sig_a_uv, sos_bp_causal, sos_n60_causal, chunk_size=256)
    chunk_equiv_diff = float(np.max(np.abs(bp_a_c - bp_a_chunked)))

    return {
        "schema_version": "1.0.0",
        "experiment": "synthetic_eeg_future_dependency_audit",
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "mne": mne.__version__,
        },
        "parameters": {
            "sfreq_hz": SFREQ,
            "duration_s": DURATION_S,
            "n_samples": int(DURATION_S * SFREQ),
            "n_channels": N_CHANNELS,
            "window_s": WINDOW_S,
            "t_cutoff_s": T_CUTOFF_S,
            "cutoff_idx": cutoff_idx,
            "window_interval_s": [WIN_START_S, T_CUTOFF_S],
            "hp_hz": HP_HZ,
            "lp_hz": LP_HZ,
            "notch_v17_hz": NOTCH_V17,
            "notch_branch_b_hz": NOTCH_US,
            "ds_factor": DS_FACTOR,
            "seed": SEED,
            "diff_tolerance_uV": DIFF_TOL_UV,
        },
        "case_1_full_recording_non_causal": {
            "case_1a_mne_raw_filter_0p5_70hz": res_1a,
            "case_1b_mne_notch_50_60hz": res_1b,
            "case_1c_v17_load_edf_cascade": res_1c,
            "case_1d_v17_end_to_end_window_20_30s": res_1d,
            "case_1e_full_recording_sosfiltfilt_by_band": res_1e_bands,
        },
        "case_2_window_local_buffer_causal": {
            "case_2a_external_future_t_ge_30s": res_2a,
            "case_2b_within_window_sosfiltfilt_t_ge_29s": res_2b_bands,
            "case_2c_within_window_decimate_zero_phase_t_ge_29s": res_2c,
        },
        "case_3_branch_b_causal_streaming": {
            "bandpass_plus_notch60_sosfilt_zi": res_3_bp,
            "multiband_sosfilt_zi_by_band": res_3_bands,
            "causal_decimate_zero_phase_false": res_3_dec,
            "chunked_1s_vs_full_stream_max_abs_diff_uV": chunk_equiv_diff,
        },
    }


@pytest.fixture(scope="module")
def audit_report() -> dict[str, Any]:
    return run_synthetic_lookahead_audit()


def test_case1_mne_load_edf_leaks_future_samples(audit_report: dict[str, Any]) -> None:
    c1 = audit_report["case_1_full_recording_non_causal"]
    c1a = c1["case_1a_mne_raw_filter_0p5_70hz"]
    c1b = c1["case_1b_mne_notch_50_60hz"]
    c1c = c1["case_1c_v17_load_edf_cascade"]
    c1d = c1["case_1d_v17_end_to_end_window_20_30s"]

    assert c1a["has_future_leakage"] is True
    assert c1a["max_abs_diff"] > 100.0
    assert c1a["leakage_radius_samples"] == c1a["theoretical_half_taps"]
    assert c1a["leakage_radius_s"] > 3.0

    assert c1b["has_future_leakage"] is True
    assert c1b["max_abs_diff"] > 1.0
    assert c1b["leakage_radius_s"] > 3.0

    # Cascading bandpass + notch doubles symmetric FIR look-ahead support
    assert c1c["has_future_leakage"] is True
    assert c1c["leakage_radius_samples"] == 2 * c1a["theoretical_half_taps"]
    assert c1c["leakage_radius_s"] > 6.5

    # End-to-end v17 window [20s, 30s) tensor is contaminated by perturbation at t >= 30s
    assert c1d["has_future_leakage"] is True
    assert c1d["max_abs_diff_decimated_model_input"] > 0.05
    for bname, _, _ in BANDS:
        assert c1d["per_band_raw_uV"][bname]["max_abs_diff_uV"] > 1.0


def test_case1e_full_recording_sosfiltfilt_leaks_across_prefix(audit_report: dict[str, Any]) -> None:
    c1e = audit_report["case_1_full_recording_non_causal"]["case_1e_full_recording_sosfiltfilt_by_band"]
    assert c1e["delta"]["has_future_leakage"] is True
    assert c1e["delta"]["max_abs_diff"] > 100.0
    # Infinite impulse response backward pass penetrates deep (>10 s) into pre-cutoff delta
    assert c1e["delta"]["leakage_radius_s"] > 10.0


def test_case2_window_local_is_buffer_causal_but_internally_non_causal(
    audit_report: dict[str, Any],
) -> None:
    c2 = audit_report["case_2_window_local_buffer_causal"]
    c2a = c2["case_2a_external_future_t_ge_30s"]
    c2b = c2["case_2b_within_window_sosfiltfilt_t_ge_29s"]
    c2c = c2["case_2c_within_window_decimate_zero_phase_t_ge_29s"]

    # Zero dependency on samples strictly after window_end (t >= 30s)
    assert c2a["max_abs_diff_multiband_uV"] == 0.0
    assert c2a["max_abs_diff_decimated_model_input"] == 0.0
    assert c2a["has_future_leakage_beyond_window_end"] is False

    # Non-causal INSIDE [20s, 30s) when [29s, 30s) is perturbed
    assert c2b["delta"]["has_future_leakage"] is True
    assert c2b["delta"]["max_abs_diff"] > 100.0
    assert c2c["has_future_leakage"] is True
    assert c2c["max_abs_diff"] > 10.0


def test_case3_branch_b_causal_streaming_has_exact_zero_future_leakage(
    audit_report: dict[str, Any],
) -> None:
    c3 = audit_report["case_3_branch_b_causal_streaming"]
    assert c3["bandpass_plus_notch60_sosfilt_zi"]["max_abs_diff"] == 0.0
    assert c3["bandpass_plus_notch60_sosfilt_zi"]["has_future_leakage"] is False

    for bname, _, _ in BANDS:
        assert c3["multiband_sosfilt_zi_by_band"][bname]["max_abs_diff"] == 0.0
        assert c3["multiband_sosfilt_zi_by_band"][bname]["has_future_leakage"] is False

    assert c3["causal_decimate_zero_phase_false"]["max_abs_diff"] == 0.0
    assert c3["causal_decimate_zero_phase_false"]["has_future_leakage"] is False

    # Stateful 1-second chunk streaming must match continuous full-stream sosfilt
    assert c3["chunked_1s_vs_full_stream_max_abs_diff_uV"] < 1e-11


def test_persisted_artifact_matches_live_audit(audit_report: dict[str, Any]) -> None:
    assert ARTIFACT_PATH.exists(), f"Missing artifact: {ARTIFACT_PATH}"
    persisted = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == audit_report["schema_version"]
    assert (
        persisted["case_1_full_recording_non_causal"]["case_1c_v17_load_edf_cascade"][
            "leakage_radius_samples"
        ]
        == audit_report["case_1_full_recording_non_causal"]["case_1c_v17_load_edf_cascade"][
            "leakage_radius_samples"
        ]
    )
    assert (
        persisted["case_2_window_local_buffer_causal"]["case_2a_external_future_t_ge_30s"][
            "max_abs_diff_decimated_model_input"
        ]
        == 0.0
    )
    assert (
        persisted["case_3_branch_b_causal_streaming"]["bandpass_plus_notch60_sosfilt_zi"][
            "max_abs_diff"
        ]
        == 0.0
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic EEG look-ahead audit.")
    parser.add_argument(
        "--write-artifact",
        action="store_true",
        help="Write JSON output to artifacts/phase01/lookahead_synthetic_audit.json",
    )
    args = parser.parse_args()
    report = run_synthetic_lookahead_audit()
    if args.write_artifact:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        ARTIFACT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {ARTIFACT_PATH}")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
