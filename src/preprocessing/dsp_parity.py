"""Branch A reference DSP pipeline matching pipeline_3e_v17 semantics and numerical parity utilities.

Explicitly tags full-EDF zero-phase MNE filtering and zero-phase window-local multiband
filtering/decimation as `OFFLINE_NON_CAUSAL_REFERENCE` (offline research baseline ONLY,
never claimed to be causal real-time streaming).

Also provides Layer 1 unfiltered 256 Hz extraction (branch-neutral, shared by Branch A & B)
and full-rate 256 Hz vs 128 Hz decimated multiband representations (Task P02.08).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mne
import numpy as np
from scipy.signal import butter, decimate as sp_decimate, sosfiltfilt

from src.data.channels import apply_channel_mapping
from src.data.schema import ChannelMappingSpec

OFFLINE_NON_CAUSAL_REFERENCE: str = "OFFLINE_NON_CAUSAL_REFERENCE"
BRANCH_NEUTRAL_RAW_TAG: str = "SHARED_RAW_UNFILTERED"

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

        data = (raw.get_data() * 1e6).astype(np.float32)
        ch_names = list(raw.ch_names)
        sfreq = float(raw.info["sfreq"])
    finally:
        raw.close()
    return np.ascontiguousarray(data), ch_names, sfreq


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
