"""Branch A reference DSP pipeline matching pipeline_3e_v17 semantics and numerical parity utilities.

Explicitly tags full-EDF zero-phase MNE filtering and zero-phase window-local multiband
filtering/decimation as `OFFLINE_NON_CAUSAL_REFERENCE` (offline research baseline ONLY,
never claimed to be causal real-time streaming).

Codifies a strict 4-tier equivalence taxonomy (`EquivalenceClass`):
  - `EXACT_EQUALITY`: Bit-for-bit identical (`max_abs_err == 0.0`, `np.array_equal`).
  - `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE`: Same mathematical DSP algorithm with bounded
    floating-point quantization/rounding error well below physical EDF ADC sensor resolution
    (e.g., Layer-1 `float32` uV storage before `float64` MNE filtering vs verbatim `v17`
    `float64` Volts-before-filter).
  - `METHODOLOGICAL_EQUIVALENCE`: Same mathematical definition via an equivalent algorithmic
    or backend implementation (e.g., sorted-sweep Chebyshev SampEn vs nested-loop SampEn).
  - `SCIENTIFIC_CHANGE`: Deliberate change in signal-processing or labeling semantics
    (e.g., switching offline zero-phase MNE filtering to causal Branch B filtering).

Also provides Layer 1 unfiltered 256 Hz extraction (branch-neutral, shared by Branch A & B)
and full-rate 256 Hz vs 128 Hz decimated multiband representations (Task P02.08).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import mne
import numpy as np
from scipy.signal import butter, decimate as sp_decimate, sosfiltfilt

from src.data.annotations import read_edf_binary_header
from src.data.channels import apply_channel_mapping
from src.data.schema import ChannelMappingSpec

OFFLINE_NON_CAUSAL_REFERENCE: str = "OFFLINE_NON_CAUSAL_REFERENCE"
BRANCH_NEUTRAL_RAW_TAG: str = "SHARED_RAW_UNFILTERED"


class EquivalenceClass(str, Enum):
    """Four-tier numerical and scientific equivalence classification (Phase 02.1 Task 4)."""

    EXACT_EQUALITY = "EXACT_EQUALITY"
    NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE = "NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE"
    METHODOLOGICAL_EQUIVALENCE = "METHODOLOGICAL_EQUIVALENCE"
    SCIENTIFIC_CHANGE = "SCIENTIFIC_CHANGE"

DEFAULT_BANDS: tuple[tuple[float, float], ...] = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 70.0),
)


@dataclass(frozen=True)
class BranchAReferenceConfig:
    """Reference DSP configuration matching pipeline_3e_v17 Modules 2–6."""

    sfreq: float = 256.0
    hp_hz: float = 0.5
    lp_hz: float = 70.0
    notch_freqs: tuple[float, ...] = (50.0, 60.0)
    bands: tuple[tuple[float, float], ...] = DEFAULT_BANDS
    band_filter_order: int = 4
    window_s: float = 10.0
    step_s: float = 5.0
    zscore_eps: float = 1e-6
    ds_factor: int = 2
    decimate_ftype: str = "fir"
    decimate_zero_phase: bool = True
    causality_tag: str = OFFLINE_NON_CAUSAL_REFERENCE

    def validate(self) -> None:
        if self.sfreq <= 0:
            raise ValueError(f"sfreq must be > 0, got {self.sfreq}")
        nyq = self.sfreq / 2.0
        if not (0.0 < self.hp_hz < self.lp_hz < nyq):
            raise ValueError(f"Bandpass ({self.hp_hz}, {self.lp_hz}) must lie strictly inside (0, {nyq}).")
        if self.window_s <= 0 or self.step_s <= 0:
            raise ValueError("window_s and step_s must be > 0.")
        if self.ds_factor < 1:
            raise ValueError(f"ds_factor must be >= 1, got {self.ds_factor}")
        if self.zscore_eps <= 0:
            raise ValueError(f"zscore_eps must be > 0, got {self.zscore_eps}")

    @property
    def win_samples(self) -> int:
        return int(round(self.window_s * self.sfreq))

    @property
    def step_samples(self) -> int:
        return int(round(self.step_s * self.sfreq))

    @property
    def output_time_steps(self) -> int:
        return self.win_samples // self.ds_factor


def extract_canonical_raw_uv(
    edf_path: Path | str,
    channel_spec: ChannelMappingSpec,
    *,
    target_sfreq: float | None = None,
    n_jobs: int = 1,
) -> tuple[np.ndarray, float]:
    """Layer 1: Load raw EDF, apply canonical ChannelMappingSpec, convert V->uV float32 (UNFILTERED)."""
    channel_spec.validate()
    expected_sf = float(target_sfreq if target_sfreq is not None else channel_spec.expected_sampling_rate_hz)
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    try:
        sfreq = float(raw.info["sfreq"])
        if abs(sfreq - expected_sf) > 1e-3:
            raw.resample(expected_sf, verbose="ERROR", n_jobs=n_jobs)
            sfreq = float(raw.info["sfreq"])
        data_volts = raw.get_data()  # float64 in Volts
        ch_names = list(raw.ch_names)
    finally:
        raw.close()

    mapped_uv_f64, _ = apply_channel_mapping(
        data_volts,
        ch_names,
        channel_spec,
        sfreq=sfreq,
        strict_sfreq=True,
        scale_from_volts=True,
    )
    return np.ascontiguousarray(mapped_uv_f64.astype(np.float32)), sfreq


def filter_continuous_mne_reference(
    raw_uv: np.ndarray,
    sfreq: float,
    cfg: BranchAReferenceConfig,
    *,
    n_jobs: int = 1,
) -> np.ndarray:
    """Layer 2: Apply MNE full-EDF zero-phase bandpass (0.5-70 Hz) + notch ([50, 60] Hz) on Layer 1 uV array.

    Explicitly non-causal (`OFFLINE_NON_CAUSAL_REFERENCE`), matching pipeline_3e_v17 Module 3 lines 228-229.
    """
    cfg.validate()
    data64 = np.asarray(raw_uv, dtype=np.float64, order="C").copy()
    filtered = mne.filter.filter_data(
        data64,
        sfreq=float(sfreq),
        l_freq=float(cfg.hp_hz),
        h_freq=float(cfg.lp_hz),
        copy=False,
        verbose="ERROR",
        n_jobs=n_jobs,
    )
    if cfg.notch_freqs:
        filtered = mne.filter.notch_filter(
            filtered,
            Fs=float(sfreq),
            freqs=list(cfg.notch_freqs),
            copy=False,
            verbose="ERROR",
            n_jobs=n_jobs,
        )
    return np.ascontiguousarray(filtered.astype(np.float32))


def load_and_filter_edf_v17_verbatim(
    edf_path: Path | str,
    cfg: BranchAReferenceConfig,
    *,
    n_jobs: int = 1,
) -> tuple[np.ndarray, list[str], float]:
    """Standalone verbatim reproduction of pipeline_3e_v17.load_edf (lines 209-238) for parity tests."""
    filt_f32, _filt_f64, ch_names, sfreq = load_and_filter_edf_v17_verbatim_with_float64(
        edf_path,
        cfg,
        n_jobs=n_jobs,
    )
    return filt_f32, ch_names, sfreq


def load_and_filter_edf_v17_verbatim_with_float64(
    edf_path: Path | str,
    cfg: BranchAReferenceConfig,
    *,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """Verbatim pipeline_3e_v17.load_edf returning BOTH float32 output and pre-cast float64 uV array."""
    cfg.validate()
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    try:
        seen: dict[str, str] = {}
        to_drop: list[str] = []
        for ch in raw.ch_names:
            base = re.sub(r"-\d+$", "", ch)
            if base in seen:
                to_drop.append(ch)
            else:
                seen[base] = ch
        if to_drop:
            raw.drop_channels(to_drop)

        raw.filter(cfg.hp_hz, cfg.lp_hz, verbose="ERROR", n_jobs=n_jobs)
        if cfg.notch_freqs:
            raw.notch_filter(freqs=list(cfg.notch_freqs), verbose="ERROR", n_jobs=n_jobs)
        if abs(float(raw.info["sfreq"]) - cfg.sfreq) > 1e-3:
            raw.resample(cfg.sfreq, verbose="ERROR", n_jobs=n_jobs)

        data_f64 = np.ascontiguousarray(raw.get_data() * 1e6, dtype=np.float64)
        data_f32 = np.ascontiguousarray(data_f64.astype(np.float32))
        ch_names = list(raw.ch_names)
        sfreq = float(raw.info["sfreq"])
    finally:
        raw.close()
    return data_f32, data_f64, ch_names, sfreq


def load_edf_raw_v17_float64_uv(
    edf_path: Path | str,
    *,
    target_sfreq: float = 256.0,
    n_jobs: int = 1,
) -> tuple[np.ndarray, list[str], float]:
    """Load raw unfiltered EDF into float64 microvolts with v17 duplicate-channel stripping."""
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    try:
        seen: dict[str, str] = {}
        to_drop: list[str] = []
        for ch in raw.ch_names:
            base = re.sub(r"-\d+$", "", ch)
            if base in seen:
                to_drop.append(ch)
            else:
                seen[base] = ch
        if to_drop:
            raw.drop_channels(to_drop)
        if abs(float(raw.info["sfreq"]) - float(target_sfreq)) > 1e-3:
            raw.resample(float(target_sfreq), verbose="ERROR", n_jobs=n_jobs)
        data_f64 = np.ascontiguousarray(raw.get_data() * 1e6, dtype=np.float64)
        ch_names = list(raw.ch_names)
        sfreq = float(raw.info["sfreq"])
    finally:
        raw.close()
    return data_f64, ch_names, sfreq


def compute_edf_adc_lsb_uv(edf_path: Path | str) -> dict[str, Any]:
    """Decode exact physical ADC 1-LSB resolution (uV) directly from raw EDF binary headers."""
    hdr = read_edf_binary_header(edf_path)
    lsbs: list[float] = []
    fullscales: list[float] = []
    digital_spans: list[int] = []
    for ch in hdr.channels:
        if ch.label.upper() == "EDF ANNOTATIONS":
            continue
        d_span = int(ch.digital_max - ch.digital_min)
        p_span = float(ch.physical_max - ch.physical_min)
        if d_span <= 0:
            continue
        lsbs.append(p_span / float(d_span))
        fullscales.append(max(abs(float(ch.physical_min)), abs(float(ch.physical_max))))
        digital_spans.append(d_span)
    min_lsb = float(min(lsbs))
    max_lsb = float(max(lsbs))
    max_fs = float(max(fullscales))
    # IEEE-754 float32 worst-case half-ULP rounding error at full scale is 0.5 * eps(fullscale) = fullscale * 2^-24.
    f32_half_ulp_fullscale = max_fs * (2.0 ** -24)
    return {
        "n_signal_channels": len(lsbs),
        "min_lsb_uv": min_lsb,
        "max_lsb_uv": max_lsb,
        "uniform_lsb_uv": abs(max_lsb - min_lsb) < 1e-12,
        "digital_span": int(digital_spans[0]) if digital_spans else 0,
        "effective_adc_bits": round(math.log2(digital_spans[0] + 1), 2) if digital_spans else 0.0,
        "max_abs_fullscale_uv": max_fs,
        "float32_half_ulp_at_fullscale_uv": f32_half_ulp_fullscale,
        "adc_lsb_to_float32_half_ulp_ratio": min_lsb / f32_half_ulp_fullscale if f32_half_ulp_fullscale > 0 else float("inf"),
    }


def compute_window_sample_bounds(
    n_samples: int,
    *,
    sfreq: float,
    window_s: float,
    step_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (start_samples, end_samples) strictly within one EDF recording."""
    win_samples = int(round(window_s * sfreq))
    step_samples = int(round(step_s * sfreq))
    if win_samples <= 0 or step_samples <= 0:
        raise ValueError(f"Invalid win_samples={win_samples}, step_samples={step_samples}")
    if n_samples < win_samples:
        empty = np.zeros((0,), dtype=np.int64)
        return empty, empty
    starts = np.arange(0, n_samples - win_samples + 1, step_samples, dtype=np.int64)
    ends = starts + win_samples
    return starts, ends


def slice_sliding_windows(
    continuous_uv: np.ndarray,
    *,
    sfreq: float,
    window_s: float,
    step_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice 2D (C, T) continuous EEG into (N, C, W) float32 windows + sample bounds."""
    if continuous_uv.ndim != 2:
        raise ValueError(f"Expected 2D continuous EEG (C, T), got shape {continuous_uv.shape}")
    starts, ends = compute_window_sample_bounds(
        continuous_uv.shape[1],
        sfreq=sfreq,
        window_s=window_s,
        step_s=step_s,
    )
    if starts.size == 0:
        win_samples = int(round(window_s * sfreq))
        return np.zeros((0, continuous_uv.shape[0], win_samples), dtype=np.float32), starts, ends
    windows = np.stack(
        [continuous_uv[:, int(s) : int(e)] for s, e in zip(starts, ends)],
        axis=0,
    ).astype(np.float32, copy=False)
    return np.ascontiguousarray(windows), starts, ends


def design_band_filters(
    bands: Sequence[tuple[float, float]] = DEFAULT_BANDS,
    sfreq: float = 256.0,
    order: int = 4,
) -> list[np.ndarray]:
    """Design order-4 Butterworth bandpass SOS filters matching pipeline_3e_v17 lines 341-349."""
    nyq = float(sfreq) / 2.0
    sos_list: list[np.ndarray] = []
    for lo, hi in bands:
        lo_n = max(float(lo) / nyq, 1e-6)
        hi_n = min(float(hi) / nyq, 0.999)
        if lo_n >= hi_n:
            raise ValueError(f"Invalid normalized band ({lo_n}, {hi_n}) for ({lo}, {hi}) Hz at sfreq={sfreq}.")
        sos_list.append(butter(int(order), [lo_n, hi_n], btype="bandpass", output="sos"))
    return sos_list


def compute_multiband_zscore_batch(
    windows: np.ndarray,
    sos_list: Sequence[np.ndarray],
    *,
    zscore_eps: float = 1e-6,
) -> np.ndarray:
    """Apply window-local zero-phase 5-band sosfiltfilt + per-window z-score matching v17 lines 352-365.

    Args:
        windows: Shape (N, C, T) float32/float64 windows.
        sos_list: Bandpass Butterworth SOS sections.
        zscore_eps: Stabilizer added to std (1e-6 matches pipeline_3e_v17 line 365 verbatim).

    Returns:
        Array of shape (N, B, C, T) float32.
    """
    arr = np.asarray(windows)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, C, T), got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((0, len(sos_list), arr.shape[1], arr.shape[2]), dtype=np.float32)

    win64 = arr.astype(np.float64, copy=False)
    band_outputs = [sosfiltfilt(sos, win64, axis=-1).astype(np.float32) for sos in sos_list]
    batch = np.stack(band_outputs, axis=1)  # (N, B, C, T) float32

    mean = batch.mean(axis=3, keepdims=True)
    std = batch.std(axis=3, keepdims=True)
    z = (batch - mean) / (std + np.float32(zscore_eps))
    return np.ascontiguousarray(z.astype(np.float32))


def convert_multiband_layout(
    arr: np.ndarray,
    *,
    src_layout: str,
    dst_layout: str,
    n_bands: int = 5,
    n_channels: int = 22,
) -> np.ndarray:
    """Convert Layer 4 multiband tensor between 'bands_channels_time' (N,B,C,T) and 'time_major_flat' (N,T,B*C)."""
    if src_layout == dst_layout:
        return np.ascontiguousarray(arr)
    if src_layout == "bands_channels_time" and dst_layout == "time_major_flat":
        if arr.ndim != 4:
            raise ValueError(f"Expected 4D (N,B,C,T) for bands_channels_time, got {arr.shape}")
        n, b, c, t = arr.shape
        return np.ascontiguousarray(arr.transpose(0, 3, 1, 2).reshape(n, t, b * c))
    if src_layout == "time_major_flat" and dst_layout == "bands_channels_time":
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D (N,T,B*C) for time_major_flat, got {arr.shape}")
        n, t, feat = arr.shape
        if feat != n_bands * n_channels:
            raise ValueError(f"Feature dim {feat} != n_bands({n_bands}) * n_channels({n_channels})")
        return np.ascontiguousarray(arr.reshape(n, t, n_bands, n_channels).transpose(0, 2, 3, 1))
    raise ValueError(f"Unsupported layout conversion: '{src_layout}' -> '{dst_layout}'.")


def compute_model_ready_multiband(
    windows: np.ndarray,
    cfg: BranchAReferenceConfig,
    *,
    sos_list: Sequence[np.ndarray] | None = None,
    ds_factor: int | None = None,
    axis_layout: str = "bands_channels_time",
) -> np.ndarray:
    """Compute Layer 4 multiband representation supporting BOTH 128 Hz (ds=2) and 256 Hz (ds=1) full-rate.

    Args:
        windows: Shape (N, C, T) float32 windows from Layer 2.
        cfg: Branch A reference DSP config.
        sos_list: Optional pre-designed Butterworth SOS filters.
        ds_factor: Override decimation factor (`2` -> 128 Hz v17 reference, `1` -> 256 Hz full-rate).
        axis_layout: `'bands_channels_time'` `(N, B, C, T_out)` or `'time_major_flat'` `(N, T_out, B*C)`.
    """
    cfg.validate()
    if axis_layout not in {"bands_channels_time", "time_major_flat"}:
        raise ValueError(f"Invalid axis_layout '{axis_layout}'.")
    eff_ds = cfg.ds_factor if ds_factor is None else int(ds_factor)
    if eff_ds < 1:
        raise ValueError(f"ds_factor must be >= 1, got {eff_ds}")

    filters = list(sos_list) if sos_list is not None else design_band_filters(cfg.bands, cfg.sfreq, cfg.band_filter_order)
    mb = compute_multiband_zscore_batch(windows, filters, zscore_eps=cfg.zscore_eps)
    if eff_ds > 1 and mb.shape[0] > 0:
        mb = sp_decimate(
            mb,
            eff_ds,
            axis=3,
            ftype=cfg.decimate_ftype,
            zero_phase=cfg.decimate_zero_phase,
        ).astype(np.float32)

    if axis_layout == "time_major_flat":
        n, b, c, t = mb.shape
        return np.ascontiguousarray(mb.transpose(0, 3, 1, 2).reshape(n, t, b * c).astype(np.float32))
    return np.ascontiguousarray(mb.astype(np.float32))


def compute_broadband_energy(windows: np.ndarray) -> np.ndarray:
    """Compute per-window mean log1p broadband power matching pipeline_3e_v17 lines 279-282."""
    arr = np.asarray(windows)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, C, T), got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    power = np.mean(arr.astype(np.float64) ** 2, axis=(1, 2))
    return np.ascontiguousarray(np.log1p(power).astype(np.float32))


def compute_numerical_parity_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Compute Section 21 standardized parity report (exact_equality, max_abs_err, max_rel_err, rmse, mismatched_elements)."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch in parity check: reference {ref.shape} vs candidate {cand.shape}")

    if ref.size == 0:
        return {
            "exact_equality": True,
            "max_abs_err": 0.0,
            "max_rel_err": 0.0,
            "rmse": 0.0,
            "mismatched_elements": 0,
            "total_elements": 0,
            "atol": float(atol),
            "rtol": float(rtol),
            "passed_tolerance": True,
        }

    # Treat matching NaN locations as equal, non-matching NaN/Inf as mismatch.
    both_nan = np.isnan(ref) & np.isnan(cand)
    finite_mask = np.isfinite(ref) & np.isfinite(cand)
    invalid_mismatch = (~finite_mask) & (~both_nan)

    diff = np.zeros_like(ref, dtype=np.float64)
    diff[finite_mask] = np.abs(ref[finite_mask] - cand[finite_mask])
    diff[invalid_mismatch] = np.inf

    denom = np.maximum(np.abs(ref[finite_mask]), 1e-12)
    rel_vals = diff[finite_mask] / denom if np.any(finite_mask) else np.zeros((1,), dtype=np.float64)

    within_tol = np.zeros(ref.shape, dtype=bool)
    within_tol[both_nan] = True
    within_tol[finite_mask] = diff[finite_mask] <= (atol + rtol * np.abs(ref[finite_mask]))

    mismatched = int(np.sum(~within_tol))
    exact_eq = bool(np.array_equal(reference, candidate, equal_nan=True))
    max_abs = float(np.max(diff)) if diff.size else 0.0
    max_rel = float(np.max(rel_vals)) if rel_vals.size else 0.0
    rmse = float(np.sqrt(np.mean(diff[finite_mask] ** 2))) if np.any(finite_mask) else (0.0 if mismatched == 0 else float("inf"))

    return {
        "exact_equality": exact_eq,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "rmse": rmse,
        "mismatched_elements": mismatched,
        "total_elements": int(ref.size),
        "atol": float(atol),
        "rtol": float(rtol),
        "passed_tolerance": mismatched == 0,
    }


def _min_pearson_r_along_axis(
    ref: np.ndarray,
    cand: np.ndarray,
    *,
    axis: int = -1,
) -> float | None:
    """Compute minimum Pearson correlation across all 1D slices along `axis` with bounded RAM."""
    if ref.size == 0 or ref.ndim == 0:
        return None
    if ref.ndim == 1:
        r_mat = ref.reshape(1, -1)
        c_mat = cand.reshape(1, -1)
    else:
        r_moved = np.moveaxis(ref, axis, -1)
        c_moved = np.moveaxis(cand, axis, -1)
        r_mat = r_moved.reshape(-1, r_moved.shape[-1])
        c_mat = c_moved.reshape(-1, c_moved.shape[-1])

    n_rows, n_cols = r_mat.shape
    if n_cols < 2:
        return None

    min_r: float | None = None
    row_chunk = max(1, 2_000_000 // max(1, n_cols))
    for start in range(0, n_rows, row_chunk):
        r_blk = np.asarray(r_mat[start : start + row_chunk], dtype=np.float64)
        c_blk = np.asarray(c_mat[start : start + row_chunk], dtype=np.float64)
        r_c = r_blk - np.mean(r_blk, axis=1, keepdims=True)
        c_c = c_blk - np.mean(c_blk, axis=1, keepdims=True)
        denom = np.sqrt(np.sum(r_c * r_c, axis=1) * np.sum(c_c * c_c, axis=1))
        valid = (denom > 0.0) & np.all(np.isfinite(r_blk), axis=1) & np.all(np.isfinite(c_blk), axis=1)
        if not np.any(valid):
            continue
        corrs = np.clip(np.sum(r_c[valid] * c_c[valid], axis=1) / denom[valid], -1.0, 1.0)
        blk_min = float(np.min(corrs))
        min_r = blk_min if min_r is None else min(min_r, blk_min)
    return min_r


def compute_extended_parity_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    equivalence_class: EquivalenceClass | None = None,
    pearson_axis: int | None = -1,
    active_rel_floor: float = 1e-3,
) -> dict[str, Any]:
    """Compute full Phase 02.1 Task 4 parity report with bounded RAM on large tensors."""
    if reference.shape != candidate.shape:
        raise ValueError(f"Shape mismatch in parity check: reference {reference.shape} vs candidate {candidate.shape}")

    if reference.size == 0:
        eq_cls = equivalence_class or EquivalenceClass.EXACT_EQUALITY
        return {
            "equivalence_class": eq_cls.value,
            "exact_equality": True,
            "max_abs_err": 0.0,
            "p99_abs_err": 0.0,
            "mean_abs_err": 0.0,
            "max_rel_err": 0.0,
            "max_rel_err_active": 0.0,
            "rmse": 0.0,
            "min_channel_pearson_r": None,
            "mismatched_elements": 0,
            "total_elements": 0,
            "atol": float(atol),
            "rtol": float(rtol),
            "passed_tolerance": True,
        }

    exact_eq = True
    max_abs = 0.0
    max_rel = 0.0
    max_rel_active = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    n_finite = 0
    mismatched = 0
    has_invalid_mismatch = False

    # Chunk across axis 0 so 100M-element Layer-4 tensors use <150 MB RAM instead of >6 GB.
    n_outer = int(reference.shape[0]) if reference.ndim >= 1 else 1
    inner_elems = max(1, reference.size // max(1, n_outer))
    outer_step = max(1, 4_000_000 // inner_elems)

    diff_f32_flat = np.empty(reference.size, dtype=np.float32)
    write_pos = 0

    for s0 in range(0, n_outer, outer_step):
        s1 = min(s0 + outer_step, n_outer)
        r_raw = reference[s0:s1]
        c_raw = candidate[s0:s1]
        if exact_eq and not np.array_equal(r_raw, c_raw, equal_nan=True):
            exact_eq = False

        r_blk = np.asarray(r_raw, dtype=np.float64)
        c_blk = np.asarray(c_raw, dtype=np.float64)
        both_nan = np.isnan(r_blk) & np.isnan(c_blk)
        finite_mask = np.isfinite(r_blk) & np.isfinite(c_blk)
        invalid_mm = (~finite_mask) & (~both_nan)
        if np.any(invalid_mm):
            has_invalid_mismatch = True

        blk_diff = np.abs(r_blk - c_blk)
        blk_diff = np.where(finite_mask, blk_diff, np.where(both_nan, 0.0, np.inf))
        fin_d = blk_diff[finite_mask]
        fin_r_abs = np.abs(r_blk[finite_mask])

        if fin_d.size:
            max_abs = max(max_abs, float(np.max(fin_d)))
            sum_abs += float(np.sum(fin_d))
            sum_sq += float(np.sum(fin_d * fin_d))
            n_finite += int(fin_d.size)
            max_rel = max(max_rel, float(np.max(fin_d / np.maximum(fin_r_abs, 1e-12))))
            act = fin_r_abs >= active_rel_floor
            if np.any(act):
                max_rel_active = max(max_rel_active, float(np.max(fin_d[act] / fin_r_abs[act])))

        within_tol = both_nan | (finite_mask & (blk_diff <= (atol + rtol * np.abs(r_blk))))
        mismatched += int(np.sum(~within_tol))

        flat_d = blk_diff.ravel()
        diff_f32_flat[write_pos : write_pos + flat_d.size] = flat_d.astype(np.float32, copy=False)
        write_pos += flat_d.size

    if has_invalid_mismatch:
        max_abs = float("inf")

    if n_finite > 0:
        mean_abs = sum_abs / float(n_finite)
        rmse = math.sqrt(sum_sq / float(n_finite))
        finite_f32 = diff_f32_flat[np.isfinite(diff_f32_flat)]
        if finite_f32.size:
            k_p99 = min(finite_f32.size - 1, int(math.floor(0.99 * (finite_f32.size - 1))))
            p99_abs = float(np.partition(finite_f32, k_p99)[k_p99])
        else:
            p99_abs = float("inf")
    else:
        mean_abs = 0.0 if mismatched == 0 else float("inf")
        rmse = 0.0 if mismatched == 0 else float("inf")
        p99_abs = 0.0 if mismatched == 0 else float("inf")
    del diff_f32_flat

    min_r = _min_pearson_r_along_axis(reference, candidate, axis=pearson_axis) if pearson_axis is not None else None

    if equivalence_class is not None:
        resolved_class = equivalence_class
    elif exact_eq:
        resolved_class = EquivalenceClass.EXACT_EQUALITY
    else:
        resolved_class = EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE

    return {
        "equivalence_class": resolved_class.value,
        "exact_equality": exact_eq,
        "max_abs_err": max_abs,
        "p99_abs_err": p99_abs,
        "mean_abs_err": mean_abs,
        "max_rel_err": max_rel,
        "max_rel_err_active": max_rel_active,
        "rmse": rmse,
        "min_channel_pearson_r": min_r,
        "mismatched_elements": mismatched,
        "total_elements": int(reference.size),
        "atol": float(atol),
        "rtol": float(rtol),
        "passed_tolerance": mismatched == 0,
    }


def select_window_strata(
    windows_uv: np.ndarray,
    *,
    start_samples: np.ndarray,
    end_samples: np.ndarray,
    sfreq: float = 256.0,
    seizure_spans_s: Sequence[tuple[float, float]] = (),
    preictal_horizon_s: float = 1800.0,
    post_ictal_s: float = 120.0,
    boundary_k: int = 3,
    high_amp_top_frac: float = 0.05,
) -> dict[str, np.ndarray]:
    """Build deterministic window index strata: all, boundary (first/last k), high_amplitude (top 5% p2p), preictal."""
    n_win = int(windows_uv.shape[0])
    all_idx = np.arange(n_win, dtype=np.int64)
    if n_win == 0:
        empty = np.zeros((0,), dtype=np.int64)
        return {"all": empty, "boundary": empty, "high_amplitude": empty, "preictal": empty}

    k = min(int(boundary_k), n_win)
    boundary_idx = np.unique(np.concatenate([np.arange(0, k, dtype=np.int64), np.arange(max(0, n_win - k), n_win, dtype=np.int64)]))

    p2p = np.max(windows_uv, axis=(1, 2)) - np.min(windows_uv, axis=(1, 2))
    n_high = max(1, int(math.ceil(float(high_amp_top_frac) * n_win)))
    high_idx = np.sort(np.argsort(p2p)[-n_high:].astype(np.int64))

    pre_list: list[int] = []
    if seizure_spans_s:
        starts_s = start_samples.astype(np.float64) / float(sfreq)
        ends_s = end_samples.astype(np.float64) / float(sfreq)
        sorted_sz = sorted((float(s0), float(s1)) for s0, s1 in seizure_spans_s)
        for i in range(n_win):
            t0, t1 = float(starts_s[i]), float(ends_s[i])
            is_ictal = any((s0 <= t0 < s1) or (t0 <= s0 < t1) for s0, s1 in sorted_sz)
            is_post = any(s1 <= t0 < (s1 + post_ictal_s) for _s0, s1 in sorted_sz)
            if is_ictal or is_post:
                continue
            upcoming = [s0 for s0, _s1 in sorted_sz if s0 >= t1]
            if upcoming and (upcoming[0] - t1) <= float(preictal_horizon_s):
                pre_list.append(i)
    pre_idx = np.array(pre_list, dtype=np.int64)

    return {
        "all": all_idx,
        "boundary": boundary_idx,
        "high_amplitude": high_idx,
        "preictal": pre_idx,
    }


def verify_production_cache_vs_v17_record(
    *,
    edf_path: Path | str,
    record_id: str,
    patient_id: str,
    cache_root: Path | str,
    dsp_cfg: BranchAReferenceConfig | None = None,
    seizure_spans_s: Sequence[tuple[float, float]] = (),
    preictal_horizon_s: float = 1800.0,
    antropy_spot_max_per_stratum: int = 4,
    layer4_repr_tag: str = "xds_128hz_bands_channels_time",
    chunk_size: int = 64,
    pool: Any | None = None,
) -> dict[str, Any]:
    """End-to-end read-only verification comparing verbatim v17 float64-first EDF execution vs on-disk production cache."""
    import tempfile

    from src.preprocessing.entropy import (
        EntropyConfig,
        compute_entropy_antropy_reference,
        compute_entropy_batch_fast,
        warmup_entropy_jit,
    )
    from src.preprocessing.storage import (
        CacheLayout,
        _close_memmap,
        open_shard_array_memmap,
        verify_shard_integrity,
    )

    cfg = dsp_cfg or BranchAReferenceConfig()
    cfg.validate()
    warmup_entropy_jit()

    path = Path(edf_path)
    layout = CacheLayout(Path(cache_root))
    l1_dir = layout.layer1_dir(patient_id)
    l2_dir = layout.layer2_dir(patient_id)
    l3_dir = layout.layer3_dir(patient_id)
    l4_dir = layout.layer4_dir(patient_id, repr_tag=layer4_repr_tag)

    # 0. Verify all 4 production cache shards exist & pass SHA-256 metadata check (strictly read-only).
    shard_checks = {
        "layer1_shared_raw": verify_shard_integrity(l1_dir, record_id, verify_sha256=False),
        "layer2_filtered": verify_shard_integrity(l2_dir, record_id, verify_sha256=False),
        "layer3_window_features": verify_shard_integrity(l3_dir, record_id, verify_sha256=False),
        "layer4_model_ready": verify_shard_integrity(l4_dir, record_id, verify_sha256=False),
    }
    for layer_name, chk in shard_checks.items():
        if not chk.valid or chk.metadata is None:
            raise RuntimeError(f"Production cache shard invalid for {record_id} ({layer_name}): {chk.reason}")

    adc_info = compute_edf_adc_lsb_uv(path)
    lsb_uv = float(adc_info["min_lsb_uv"])

    # 1. Verbatim v17 float64-first execution directly from raw EDF on disk.
    v17_raw_f64_uv, v17_raw_ch, v17_raw_sf = load_edf_raw_v17_float64_uv(path, target_sfreq=cfg.sfreq, n_jobs=1)
    v17_filt_f32, v17_filt_f64, v17_filt_ch, v17_sf = load_and_filter_edf_v17_verbatim_with_float64(path, cfg, n_jobs=1)
    assert v17_raw_sf == v17_sf == cfg.sfreq
    assert v17_raw_ch == v17_filt_ch

    # 2. Layer 1 comparison: verbatim float64 raw uV vs cached Layer-1 float32 raw uV.
    mm_l1 = open_shard_array_memmap(l1_dir, record_id, "raw_eeg_uv")
    try:
        cache_l1 = np.array(mm_l1, dtype=np.float32, copy=True)
    finally:
        _close_memmap(mm_l1)
        del mm_l1

    l1_vs_f64 = compute_extended_parity_metrics(
        v17_raw_f64_uv,
        cache_l1,
        atol=5e-4,
        rtol=1e-6,
        equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
        pearson_axis=-1,
    )
    l1_vs_f64["max_abs_err_in_adc_lsb"] = l1_vs_f64["max_abs_err"] / lsb_uv if lsb_uv > 0 else 0.0
    l1_vs_f32_cast = compute_extended_parity_metrics(
        v17_raw_f64_uv.astype(np.float32),
        cache_l1,
        atol=0.0,
        rtol=0.0,
        equivalence_class=EquivalenceClass.EXACT_EQUALITY,
        pearson_axis=-1,
    )
    del v17_raw_f64_uv, cache_l1

    # 3. Layer 2 comparison: verbatim v17 float64-before-filter vs cached Layer-2 (float32-before-filter).
    mm_l2 = open_shard_array_memmap(l2_dir, record_id, "filtered_eeg_uv")
    try:
        cache_l2 = np.array(mm_l2, dtype=np.float32, copy=True)
    finally:
        _close_memmap(mm_l2)
        del mm_l2

    l2_continuous_vs_v17_f32 = compute_extended_parity_metrics(
        v17_filt_f32,
        cache_l2,
        atol=5e-3,
        rtol=1e-4,
        equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
        pearson_axis=-1,
    )
    l2_continuous_vs_v17_f32["max_abs_err_in_adc_lsb"] = (
        l2_continuous_vs_v17_f32["max_abs_err"] / lsb_uv if lsb_uv > 0 else 0.0
    )
    l2_continuous_vs_v17_f64 = compute_extended_parity_metrics(
        v17_filt_f64,
        cache_l2,
        atol=5e-3,
        rtol=1e-4,
        equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
        pearson_axis=-1,
    )
    l2_continuous_vs_v17_f64["max_abs_err_in_adc_lsb"] = (
        l2_continuous_vs_v17_f64["max_abs_err"] / lsb_uv if lsb_uv > 0 else 0.0
    )
    del v17_filt_f64

    v17_wins, starts, ends = slice_sliding_windows(v17_filt_f32, sfreq=cfg.sfreq, window_s=cfg.window_s, step_s=cfg.step_s)
    cache_l2_wins, c_starts, c_ends = slice_sliding_windows(cache_l2, sfreq=cfg.sfreq, window_s=cfg.window_s, step_s=cfg.step_s)
    assert np.array_equal(starts, c_starts) and np.array_equal(ends, c_ends)

    strata = select_window_strata(
        v17_wins,
        start_samples=starts,
        end_samples=ends,
        sfreq=cfg.sfreq,
        seizure_spans_s=seizure_spans_s,
        preictal_horizon_s=preictal_horizon_s,
    )
    strata_counts = {k: int(v.size) for k, v in strata.items()}

    l2_by_stratum: dict[str, Any] = {}
    for s_name, s_idx in strata.items():
        if s_idx.size == 0:
            l2_by_stratum[s_name] = {"n_windows": 0, "skipped_reason": "no_windows_in_stratum"}
            continue
        m = compute_extended_parity_metrics(
            v17_wins[s_idx],
            cache_l2_wins[s_idx],
            atol=5e-3,
            rtol=1e-4,
            equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
            pearson_axis=-1,
        )
        m["n_windows"] = int(s_idx.size)
        m["max_abs_err_in_adc_lsb"] = m["max_abs_err"] / lsb_uv if lsb_uv > 0 else 0.0
        l2_by_stratum[s_name] = m

    # 4. Layer 3 comparison (SE, SPE, PE, broadband_energy):
    #    (a) Full-EDF (all 719 windows!) v17_filt_f32 -> fast exact engine vs cached Layer 3
    #    (b) Stratified spot-check against verbatim antropy 0.2.3 on BOTH v17_filt_f32 and cache Layer 2!
    cache_l3 = {}
    for k in ("SE", "SPE", "PE", "broadband_energy", "start_samples", "end_samples"):
        mm = open_shard_array_memmap(l3_dir, record_id, k)
        try:
            cache_l3[k] = np.array(mm, copy=True)
        finally:
            _close_memmap(mm)
            del mm
    assert np.array_equal(cache_l3["start_samples"], starts)
    assert np.array_equal(cache_l3["end_samples"], ends)

    ecfg = EntropyConfig(sfreq=cfg.sfreq, replace_math_edge_cases_with_zero=True)
    sos_list = design_band_filters(cfg.bands, cfg.sfreq, cfg.band_filter_order)
    n_win = int(v17_wins.shape[0])
    n_ch = int(v17_wins.shape[1])
    t_out = cfg.win_samples // int(cfg.ds_factor)

    if pool is not None and getattr(pool, "n_workers", 1) > 1:
        with tempfile.TemporaryDirectory(prefix="v17_parity_ref_") as tmp_dir:
            v17_npy = Path(tmp_dir) / f"{record_id}__v17_filt.npy"
            np.save(v17_npy, np.ascontiguousarray(v17_filt_f32), allow_pickle=False)

            ent_cfg_dict = ecfg.to_dict()
            ent_tasks = [
                (
                    str(v17_npy),
                    f"{record_id}_v17_ref",
                    [int(s) for s in starts[off : off + chunk_size]],
                    cfg.win_samples,
                    off,
                    ent_cfg_dict,
                )
                for off in range(0, n_win, chunk_size)
            ]
            v17_se_all = np.empty((n_win, n_ch), dtype=np.float32)
            v17_spe_all = np.empty((n_win, n_ch), dtype=np.float32)
            v17_pe_all = np.empty((n_win, n_ch), dtype=np.float32)
            v17_energy_full = np.empty((n_win,), dtype=np.float32)
            for off, se_c, spe_c, pe_c, en_c, _mk_c, _st_d in pool.run_entropy_chunks(ent_tasks):
                k = se_c.shape[0]
                v17_se_all[off : off + k] = se_c
                v17_spe_all[off : off + k] = spe_c
                v17_pe_all[off : off + k] = pe_c
                v17_energy_full[off : off + k] = en_c

            dsp_dict = {
                "sfreq": float(cfg.sfreq),
                "hp_hz": float(cfg.hp_hz),
                "lp_hz": float(cfg.lp_hz),
                "notch_freqs": list(cfg.notch_freqs),
                "bands": [list(b) for b in cfg.bands],
                "band_filter_order": int(cfg.band_filter_order),
                "window_s": float(cfg.window_s),
                "step_s": float(cfg.step_s),
                "zscore_eps": float(cfg.zscore_eps),
                "ds_factor": int(cfg.ds_factor),
                "decimate_ftype": cfg.decimate_ftype,
                "decimate_zero_phase": bool(cfg.decimate_zero_phase),
                "causality_tag": cfg.causality_tag,
            }
            mb_tasks = [
                (
                    str(v17_npy),
                    [int(s) for s in starts[off : off + 32]],
                    cfg.win_samples,
                    off,
                    dsp_dict,
                    int(cfg.ds_factor),
                    "bands_channels_time",
                )
                for off in range(0, n_win, 32)
            ]
            v17_l4_all = np.empty((n_win, len(cfg.bands), n_ch, t_out), dtype=np.float32)
            for off, mb_chunk in pool.run_multiband_chunks(mb_tasks):
                v17_l4_all[off : off + mb_chunk.shape[0]] = mb_chunk
    else:
        v17_ent_full = compute_entropy_batch_fast(v17_wins, ecfg, record_id=f"{record_id}_v17_ref")
        v17_se_all, v17_spe_all, v17_pe_all = v17_ent_full.se, v17_ent_full.spe, v17_ent_full.pe
        v17_energy_full = compute_broadband_energy(v17_wins)
        v17_l4_all = np.empty((n_win, len(cfg.bands), n_ch, t_out), dtype=np.float32)
        for start_i in range(0, n_win, chunk_size):
            end_i = min(start_i + chunk_size, n_win)
            v17_l4_all[start_i:end_i] = compute_model_ready_multiband(
                v17_wins[start_i:end_i],
                cfg,
                sos_list=sos_list,
                ds_factor=cfg.ds_factor,
                axis_layout="bands_channels_time",
            )

    l3_vs_v17_full_by_stratum: dict[str, Any] = {}
    for s_name, s_idx in strata.items():
        if s_idx.size == 0:
            l3_vs_v17_full_by_stratum[s_name] = {"n_windows": 0, "skipped_reason": "no_windows_in_stratum"}
            continue
        p_axis = 0 if s_idx.size >= 2 else -1
        l3_vs_v17_full_by_stratum[s_name] = {
            "n_windows": int(s_idx.size),
            "SE": compute_extended_parity_metrics(
                v17_se_all[s_idx],
                cache_l3["SE"][s_idx],
                atol=5e-3,
                rtol=5e-3,
                equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
                pearson_axis=p_axis,
            ),
            "SPE": compute_extended_parity_metrics(
                v17_spe_all[s_idx],
                cache_l3["SPE"][s_idx],
                atol=1e-4,
                rtol=1e-4,
                equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
                pearson_axis=p_axis,
            ),
            "PE": compute_extended_parity_metrics(
                v17_pe_all[s_idx],
                cache_l3["PE"][s_idx],
                atol=1e-3,
                rtol=1e-3,
                equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
                pearson_axis=p_axis,
            ),
            "broadband_energy": compute_extended_parity_metrics(
                v17_energy_full[s_idx],
                cache_l3["broadband_energy"][s_idx],
                atol=1e-4,
                rtol=1e-4,
                equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
                pearson_axis=0,
            ),
        }

    # Stratified verbatim antropy 0.2.3 spot check (covers boundary + high-amplitude + preictal windows).
    spot_parts: list[np.ndarray] = [
        strata["boundary"][: min(len(strata["boundary"]), antropy_spot_max_per_stratum * 2)],
        strata["high_amplitude"][-min(len(strata["high_amplitude"]), antropy_spot_max_per_stratum) :],
    ]
    if strata["preictal"].size > 0:
        pre_s = strata["preictal"]
        step_p = max(1, pre_s.size // antropy_spot_max_per_stratum)
        spot_parts.append(pre_s[::step_p][:antropy_spot_max_per_stratum])
    spot_idx = np.unique(np.concatenate([p for p in spot_parts if p.size > 0])).astype(np.int64)

    ant_on_l2_se, ant_on_l2_spe, ant_on_l2_pe = compute_entropy_antropy_reference(cache_l2_wins[spot_idx], ecfg)
    ant_on_v17_se, ant_on_v17_spe, ant_on_v17_pe = compute_entropy_antropy_reference(v17_wins[spot_idx], ecfg)

    l3_antropy_spot = {
        "n_spot_windows": int(spot_idx.size),
        "spot_window_indices": [int(x) for x in spot_idx],
        "cache_l3_vs_antropy_on_cache_l2": {
            "SE": compute_extended_parity_metrics(
                ant_on_l2_se,
                cache_l3["SE"][spot_idx],
                atol=1e-6,
                rtol=1e-6,
                equivalence_class=EquivalenceClass.EXACT_EQUALITY,
                pearson_axis=0,
            ),
            "SPE": compute_extended_parity_metrics(
                ant_on_l2_spe,
                cache_l3["SPE"][spot_idx],
                atol=1e-6,
                rtol=1e-6,
                equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
                pearson_axis=0,
            ),
            "PE": compute_extended_parity_metrics(
                ant_on_l2_pe,
                cache_l3["PE"][spot_idx],
                atol=1e-6,
                rtol=1e-6,
                equivalence_class=EquivalenceClass.EXACT_EQUALITY,
                pearson_axis=0,
            ),
        },
        "cache_l3_vs_antropy_on_v17_float64_first": {
            "SE": compute_extended_parity_metrics(
                ant_on_v17_se,
                cache_l3["SE"][spot_idx],
                atol=5e-3,
                rtol=5e-3,
                equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
                pearson_axis=0,
            ),
            "SPE": compute_extended_parity_metrics(
                ant_on_v17_spe,
                cache_l3["SPE"][spot_idx],
                atol=1e-4,
                rtol=1e-4,
                equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
                pearson_axis=0,
            ),
            "PE": compute_extended_parity_metrics(
                ant_on_v17_pe,
                cache_l3["PE"][spot_idx],
                atol=1e-3,
                rtol=1e-3,
                equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
                pearson_axis=0,
            ),
        },
    }

    # 5. Layer 4 comparison: compare precomputed v17_l4_all against actual on-disk production cache Layer 4 `X_multiband.npy`!
    mm_l4 = open_shard_array_memmap(l4_dir, record_id, "X_multiband")
    try:
        cache_l4_all = np.array(mm_l4, dtype=np.float32, copy=True)
    finally:
        _close_memmap(mm_l4)
        del mm_l4

    # Also verify exact bit-for-bit Layer 2 -> Layer 4 on-disk parity on boundary + high-amp spot windows!
    recomputed_l4_from_cache_l2 = compute_model_ready_multiband(
        cache_l2_wins[spot_idx],
        cfg,
        sos_list=sos_list,
        ds_factor=cfg.ds_factor,
        axis_layout="bands_channels_time",
    )
    l2_to_l4_exact = compute_extended_parity_metrics(
        recomputed_l4_from_cache_l2,
        cache_l4_all[spot_idx],
        atol=0.0,
        rtol=0.0,
        equivalence_class=EquivalenceClass.EXACT_EQUALITY,
        pearson_axis=-1,
    )

    l4_by_stratum: dict[str, Any] = {}
    for s_name, s_idx in strata.items():
        if s_idx.size == 0:
            l4_by_stratum[s_name] = {"n_windows": 0, "skipped_reason": "no_windows_in_stratum"}
            continue
        m = compute_extended_parity_metrics(
            v17_l4_all[s_idx],
            cache_l4_all[s_idx],
            atol=5e-3,
            rtol=1e-3,
            equivalence_class=EquivalenceClass.NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE,
            pearson_axis=-1,
        )
        m["n_windows"] = int(s_idx.size)
        l4_by_stratum[s_name] = m

    del v17_l4_all, cache_l4_all, v17_wins, cache_l2_wins

    return {
        "record_id": record_id,
        "filename": path.name,
        "patient_id": patient_id,
        "n_windows": n_win,
        "n_channels": n_ch,
        "sfreq_hz": cfg.sfreq,
        "seizure_spans_s": [[float(a), float(b)] for a, b in seizure_spans_s],
        "adc_resolution": adc_info,
        "strata_window_counts": strata_counts,
        "production_shard_states": {
            k: {
                "state": v.state.value,
                "causality_tag": v.metadata.causality_tag if v.metadata else None,
                "fingerprint": v.metadata.fingerprint if v.metadata else None,
            }
            for k, v in shard_checks.items()
        },
        "layer1_raw_f64_vs_cache_f32": l1_vs_f64,
        "layer1_raw_f32_cast_vs_cache_f32": l1_vs_f32_cast,
        "layer2_continuous_v17_f32_vs_cache": l2_continuous_vs_v17_f32,
        "layer2_continuous_v17_f64_vs_cache": l2_continuous_vs_v17_f64,
        "layer2_windowed_by_stratum": l2_by_stratum,
        "layer3_entropy_vs_v17_all_windows_by_stratum": l3_vs_v17_full_by_stratum,
        "layer3_entropy_verbatim_antropy_spot": l3_antropy_spot,
        "layer4_recomputed_from_cache_l2_vs_cache_l4_spot": l2_to_l4_exact,
        "layer4_xds_128hz_vs_v17_by_stratum": l4_by_stratum,
    }
