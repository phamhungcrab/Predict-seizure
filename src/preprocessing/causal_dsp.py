"""Stateful zero-lookahead causal DSP chains, resampling, multiband filterbank, and continuity state machine (Phase 06 Branch B).

Design invariants:
  1. ZERO deep-learning framework imports (`torch`, `tensorflow`) in this module so preprocessing
     workers stay lightweight and Windows `spawn`-safe.
  2. Strict zero-lookahead causality: every filter, decimator, multiband extractor, and online
     normalizer depends ONLY on samples observed up to and including decision timestamp `t`
     (`max_abs_diff == 0.0` for any perturbation at `t' > t`).
  3. Exact chunk-boundary invariance and mid-stream checkpoint serialization: calling
     `process_chunk(...)` on chunk sizes `1, 7, 32, 128, 256, 333` or full records produces
     identical outputs (bit-exact in float64 / `< 1e-6` in float32), and `get_state()` /
     `set_state()` yields `max_abs_diff == 0.0` across destroy-and-restore resume.
  4. Two causal filter families on `256 Hz` canonical raw EEG:
       - Primary: `CausalSOSFilterChain` (`scipy_sosfilt_iir_butter4_notch_v1`) — 4th-order
         Butterworth `0.5–70.0 Hz` SOS bandpass cascaded with `50/60 Hz` Q=30 IIR notches.
       - Diagnostic control: `CausalMinimumPhaseFIRChain` (`mne_fir_minimum_phase_matched_mag_v1`) —
         MNE `phase="minimum"` FIR bandpass + notch cascade matching Branch A's magnitude response.
  5. Patient- and montage-agnostic: never hard-codes `chb01`, `22` channels, `42` files, or `7` seizures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import mne
import numpy as np
from scipy.signal import (
    butter,
    firwin,
    freqz,
    group_delay,
    iirnotch,
    lfilter,
    lfilter_zi,
    sos2zpk,
    sosfilt,
    sosfilt_zi,
    sosfreqz,
    tf2sos,
)

from src.data.schema import RecordMetadata, TimelineRecord
from src.data.timeline import PatientTimeline, build_patient_timeline

CAUSAL_ZERO_LOOKAHEAD_TAG: str = "CAUSAL_ZERO_LOOKAHEAD"
FILTER_FAMILY_SOS_IIR_V1: str = "scipy_sosfilt_iir_butter4_notch_v1"
FILTER_FAMILY_MINPHASE_FIR_V1: str = "mne_fir_minimum_phase_matched_mag_v1"
RESAMPLING_CAUSAL_POLYPHASE_2X: str = "causal_fir_hamming41_56hz_stateful_polyphase_2x"

DEFAULT_BANDS: tuple[tuple[float, float], ...] = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 70.0),
)

VALID_INIT_MODES: frozenset[str] = frozenset({"zero_state", "first_sample_step_free"})
VALID_CONTINUITY_POLICIES: frozenset[str] = frozenset(
    {"physical_stream_continuity", "split_isolated_physical_continuity"}
)


def _sha256_arrays_and_meta(arrays: Sequence[np.ndarray], meta: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over little-endian float64 filter coefficients + metadata."""
    h = hashlib.sha256()
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    h.update(meta_bytes)
    for idx, arr in enumerate(arrays):
        arr_le = np.ascontiguousarray(arr, dtype="<f8")
        h.update(f"|arr_{idx}:{arr_le.shape}|".encode("ascii"))
        h.update(arr_le.tobytes())
    return h.hexdigest()


def _validate_2d_chunk(x_ct: np.ndarray) -> np.ndarray:
    arr = np.asarray(x_ct, dtype=np.float64, order="C")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [C, T] EEG chunk, got shape {arr.shape}.")
    if arr.shape[0] < 1:
        raise ValueError(f"Channel dimension C must be >= 1, got {arr.shape[0]}.")
    return arr


@dataclass(frozen=True)
class CausalFilterConfig:
    """Typed configuration for causal Layer-2 EEG filter chains."""

    sfreq: float = 256.0
    hp_hz: float = 0.5
    lp_hz: float = 70.0
    bandpass_order: int = 4
    notch_freqs: tuple[float, ...] = (50.0, 60.0)
    notch_q: float = 30.0
    notch_trans_bandwidth_hz: float = 1.0
    init_mode: str = "first_sample_step_free"
    filter_family: str = FILTER_FAMILY_SOS_IIR_V1
    warmup_s: float = 2.0
    causality_tag: str = CAUSAL_ZERO_LOOKAHEAD_TAG

    def validate(self) -> None:
        if self.sfreq <= 0.0:
            raise ValueError(f"sfreq must be > 0, got {self.sfreq}")
        nyq = self.sfreq / 2.0
        if not (0.0 < self.hp_hz < self.lp_hz < nyq):
            raise ValueError(f"Bandpass ({self.hp_hz}, {self.lp_hz}) must lie strictly inside (0, {nyq}).")
        if self.bandpass_order < 1:
            raise ValueError(f"bandpass_order must be >= 1, got {self.bandpass_order}")
        for f0 in self.notch_freqs:
            if not (0.0 < float(f0) < nyq):
                raise ValueError(f"Notch frequency {f0} Hz must lie strictly inside (0, {nyq}).")
        if self.notch_q <= 0.0:
            raise ValueError(f"notch_q must be > 0, got {self.notch_q}")
        if self.init_mode not in VALID_INIT_MODES:
            raise ValueError(f"Unknown init_mode={self.init_mode!r}; expected one of {sorted(VALID_INIT_MODES)}.")
        if self.warmup_s < 0.0:
            raise ValueError(f"warmup_s must be >= 0, got {self.warmup_s}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sfreq": float(self.sfreq),
            "hp_hz": float(self.hp_hz),
            "lp_hz": float(self.lp_hz),
            "bandpass_order": int(self.bandpass_order),
            "notch_freqs": [float(f) for f in self.notch_freqs],
            "notch_q": float(self.notch_q),
            "notch_trans_bandwidth_hz": float(self.notch_trans_bandwidth_hz),
            "init_mode": str(self.init_mode),
            "filter_family": str(self.filter_family),
            "warmup_s": float(self.warmup_s),
            "causality_tag": str(self.causality_tag),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CausalFilterConfig:
        cfg = cls(
            sfreq=float(payload.get("sfreq", 256.0)),
            hp_hz=float(payload.get("hp_hz", 0.5)),
            lp_hz=float(payload.get("lp_hz", 70.0)),
            bandpass_order=int(payload.get("bandpass_order", 4)),
            notch_freqs=tuple(float(f) for f in payload.get("notch_freqs", (50.0, 60.0))),
            notch_q=float(payload.get("notch_q", 30.0)),
            notch_trans_bandwidth_hz=float(payload.get("notch_trans_bandwidth_hz", 1.0)),
            init_mode=str(payload.get("init_mode", "first_sample_step_free")),
            filter_family=str(payload.get("filter_family", FILTER_FAMILY_SOS_IIR_V1)),
            warmup_s=float(payload.get("warmup_s", 2.0)),
            causality_tag=str(payload.get("causality_tag", CAUSAL_ZERO_LOOKAHEAD_TAG)),
        )
        cfg.validate()
        return cfg


class CausalSOSFilterChain:
    """Primary stateful causal SOS IIR filter chain (`scipy_sosfilt_iir_butter4_notch_v1`).

    Cascades a 4th-order Butterworth bandpass SOS (`[hp_hz, lp_hz]`) with IIR notch SOS
    sections (`notch_freqs`, `Q=notch_q`) and executes strictly forward via
    `scipy.signal.sosfilt(sos, x, axis=-1, zi=zi)` in internal `float64` precision.
    """

    def __init__(self, config: CausalFilterConfig | None = None, *, n_channels: int | None = None) -> None:
        cfg = config if config is not None else CausalFilterConfig(filter_family=FILTER_FAMILY_SOS_IIR_V1)
        cfg.validate()
        self.config: CausalFilterConfig = cfg

        sos_blocks: list[np.ndarray] = [
            np.asarray(
                butter(
                    int(cfg.bandpass_order),
                    [float(cfg.hp_hz), float(cfg.lp_hz)],
                    btype="bandpass",
                    fs=float(cfg.sfreq),
                    output="sos",
                ),
                dtype=np.float64,
            )
        ]
        for f0 in cfg.notch_freqs:
            b_n, a_n = iirnotch(float(f0), Q=float(cfg.notch_q), fs=float(cfg.sfreq))
            sos_blocks.append(np.asarray(tf2sos(b_n, a_n), dtype=np.float64))

        self.sos: np.ndarray = np.ascontiguousarray(np.vstack(sos_blocks), dtype=np.float64)
        self._base_zi: np.ndarray = np.asarray(sosfilt_zi(self.sos), dtype=np.float64)  # (n_sections, 2)

        _, poles, _ = sos2zpk(self.sos)
        self.max_pole_radius: float = float(np.max(np.abs(poles))) if poles.size > 0 else 0.0
        if not (math.isfinite(self.max_pole_radius) and self.max_pole_radius < 1.0):
            raise RuntimeError(
                f"Unstable CausalSOSFilterChain detected: max_pole_radius={self.max_pole_radius:.8f} >= 1.0."
            )

        self.coefficients_sha256: str = _sha256_arrays_and_meta(
            [self.sos],
            {
                "filter_family": cfg.filter_family,
                "sfreq": float(cfg.sfreq),
                "hp_hz": float(cfg.hp_hz),
                "lp_hz": float(cfg.lp_hz),
                "bandpass_order": int(cfg.bandpass_order),
                "notch_freqs": [float(f) for f in cfg.notch_freqs],
                "notch_q": float(cfg.notch_q),
                "init_mode": str(cfg.init_mode),
            },
        )

        self._n_channels: int | None = None if n_channels is None else int(n_channels)
        self._zi: np.ndarray | None = None
        self._initialized: bool = False
        self.samples_processed: int = 0
        if self._n_channels is not None:
            self.reset(n_channels=self._n_channels)

    @property
    def n_sections(self) -> int:
        return int(self.sos.shape[0])

    @property
    def n_channels(self) -> int | None:
        return self._n_channels

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def reset(self, *, n_channels: int | None = None) -> None:
        """Reset all internal filter states cleanly (called at start and recording gaps)."""
        if n_channels is not None:
            if int(n_channels) < 1:
                raise ValueError(f"n_channels must be >= 1, got {n_channels}")
            self._n_channels = int(n_channels)
        self._zi = None
        self._initialized = False
        self.samples_processed = 0

    def _init_state_from_first_sample(self, x64: np.ndarray) -> None:
        n_ch = int(x64.shape[0])
        self._n_channels = n_ch
        if self.config.init_mode == "zero_state":
            self._zi = np.zeros((self.n_sections, n_ch, 2), dtype=np.float64)
        else:
            # Strictly causal step-free initialization using ONLY sample index 0 (already arrived).
            # base_zi: (S, 2), first_sample: (C,) -> (S, C, 2)
            first_sample = x64[:, 0]
            self._zi = self._base_zi[:, None, :] * first_sample[None, :, None]
        self._initialized = True

    def process_chunk(
        self,
        x_ct: np.ndarray,
        *,
        return_float64: bool = False,
    ) -> np.ndarray:
        """Filter a `[C, T]` EEG chunk strictly forward without future look-ahead."""
        x64 = _validate_2d_chunk(x_ct)
        n_ch, n_t = x64.shape
        if self._n_channels is not None and n_ch != self._n_channels and self._initialized:
            raise ValueError(
                f"Channel count mismatch in CausalSOSFilterChain: expected C={self._n_channels}, got C={n_ch}."
            )
        if n_t == 0:
            dtype = np.float64 if return_float64 else np.float32
            return np.zeros((n_ch, 0), dtype=dtype)

        if not self._initialized or self._zi is None:
            self._init_state_from_first_sample(x64)

        assert self._zi is not None
        y64, self._zi = sosfilt(self.sos, x64, axis=-1, zi=self._zi)
        self.samples_processed += int(n_t)
        if return_float64:
            return np.ascontiguousarray(y64, dtype=np.float64)
        return np.ascontiguousarray(y64, dtype=np.float32)

    def get_state(self) -> dict[str, Any]:
        """Serialize exact float64 internal state for bit-exact (`max_abs_diff == 0.0`) resume."""
        return {
            "kind": "CausalSOSFilterChain",
            "config": self.config.to_dict(),
            "coefficients_sha256": self.coefficients_sha256,
            "n_channels": self._n_channels,
            "initialized": bool(self._initialized),
            "samples_processed": int(self.samples_processed),
            "zi": None if self._zi is None else self._zi.tolist(),
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        """Restore exact float64 internal filter state with fail-closed coefficient hash verification."""
        if str(state.get("kind", "")) != "CausalSOSFilterChain":
            raise ValueError(f"State kind mismatch: expected 'CausalSOSFilterChain', got {state.get('kind')!r}.")
        saved_sha = str(state.get("coefficients_sha256", ""))
        if saved_sha != self.coefficients_sha256:
            raise ValueError(
                f"Filter coefficients SHA-256 mismatch on restore: saved={saved_sha} != active={self.coefficients_sha256}."
            )
        self._n_channels = None if state.get("n_channels") is None else int(state["n_channels"])
        self._initialized = bool(state.get("initialized", False))
        self.samples_processed = int(state.get("samples_processed", 0))
        raw_zi = state.get("zi")
        if raw_zi is None:
            self._zi = None
        else:
            zi_arr = np.asarray(raw_zi, dtype=np.float64)
            if zi_arr.ndim != 3 or zi_arr.shape[0] != self.n_sections or zi_arr.shape[2] != 2:
                raise ValueError(f"Malformed SOS zi shape on restore: {zi_arr.shape}.")
            self._zi = np.ascontiguousarray(zi_arr, dtype=np.float64)


class CausalMinimumPhaseFIRChain:
    """Paired same-magnitude causal minimum-phase FIR control (`mne_fir_minimum_phase_matched_mag_v1`).

    Designs minimum-phase FIR kernels via `mne.filter.create_filter(..., phase="minimum")` so
    that the magnitude frequency response closely matches Branch A's zero-phase MNE FIR while
    executing strictly forward via stateful `scipy.signal.lfilter(..., zi=...)` (`0.0` future look-ahead).
    """

    def __init__(self, config: CausalFilterConfig | None = None, *, n_channels: int | None = None) -> None:
        cfg = (
            config
            if config is not None
            else CausalFilterConfig(filter_family=FILTER_FAMILY_MINPHASE_FIR_V1)
        )
        cfg.validate()
        self.config: CausalFilterConfig = cfg

        h_bp = np.asarray(
            mne.filter.create_filter(
                None,
                sfreq=float(cfg.sfreq),
                l_freq=float(cfg.hp_hz),
                h_freq=float(cfg.lp_hz),
                phase="minimum",
                verbose="ERROR",
            ),
            dtype=np.float64,
        )
        stages: list[tuple[str, np.ndarray]] = [("bandpass", h_bp)]
        tb = float(cfg.notch_trans_bandwidth_hz)
        for f0 in cfg.notch_freqs:
            f_val = float(f0)
            nw = f_val / 200.0
            h_notch = np.asarray(
                mne.filter.create_filter(
                    None,
                    sfreq=float(cfg.sfreq),
                    l_freq=f_val + nw / 2.0 + tb / 2.0,
                    h_freq=f_val - nw / 2.0 - tb / 2.0,
                    l_trans_bandwidth=tb / 2.0,
                    h_trans_bandwidth=tb / 2.0,
                    phase="minimum",
                    verbose="ERROR",
                ),
                dtype=np.float64,
            )
            stages.append((f"notch_{f_val:g}hz", h_notch))

        self.stage_names: tuple[str, ...] = tuple(name for name, _ in stages)
        self.stage_kernels: tuple[np.ndarray, ...] = tuple(np.ascontiguousarray(k, dtype=np.float64) for _, k in stages)
        self._base_zi_stages: tuple[np.ndarray, ...] = tuple(
            np.asarray(lfilter_zi(k, [1.0]), dtype=np.float64) for k in self.stage_kernels
        )
        self.max_pole_radius: float = 0.0  # All-zero FIR filter is unconditionally BIBO-stable.

        self.coefficients_sha256: str = _sha256_arrays_and_meta(
            self.stage_kernels,
            {
                "filter_family": cfg.filter_family,
                "sfreq": float(cfg.sfreq),
                "hp_hz": float(cfg.hp_hz),
                "lp_hz": float(cfg.lp_hz),
                "notch_freqs": [float(f) for f in cfg.notch_freqs],
                "notch_trans_bandwidth_hz": float(cfg.notch_trans_bandwidth_hz),
                "init_mode": str(cfg.init_mode),
                "stage_names": list(self.stage_names),
            },
        )

        self._n_channels: int | None = None if n_channels is None else int(n_channels)
        self._zi_stages: list[np.ndarray] | None = None
        self._initialized: bool = False
        self.samples_processed: int = 0
        if self._n_channels is not None:
            self.reset(n_channels=self._n_channels)

    @property
    def n_channels(self) -> int | None:
        return self._n_channels

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def combined_kernel(self) -> np.ndarray:
        """Compute equivalent single-stage combined causal FIR impulse response via convolution."""
        comb = self.stage_kernels[0].copy()
        for k in self.stage_kernels[1:]:
            comb = np.convolve(comb, k)
        return np.ascontiguousarray(comb, dtype=np.float64)

    def reset(self, *, n_channels: int | None = None) -> None:
        if n_channels is not None:
            if int(n_channels) < 1:
                raise ValueError(f"n_channels must be >= 1, got {n_channels}")
            self._n_channels = int(n_channels)
        self._zi_stages = None
        self._initialized = False
        self.samples_processed = 0

    def process_chunk(
        self,
        x_ct: np.ndarray,
        *,
        return_float64: bool = False,
    ) -> np.ndarray:
        """Filter a `[C, T]` EEG chunk strictly forward across all minimum-phase FIR stages."""
        x64 = _validate_2d_chunk(x_ct)
        n_ch, n_t = x64.shape
        if self._n_channels is not None and n_ch != self._n_channels and self._initialized:
            raise ValueError(
                f"Channel count mismatch in CausalMinimumPhaseFIRChain: expected C={self._n_channels}, got C={n_ch}."
            )
        if n_t == 0:
            dtype = np.float64 if return_float64 else np.float32
            return np.zeros((n_ch, 0), dtype=dtype)

        if not self._initialized or self._zi_stages is None:
            self._n_channels = n_ch
            self._zi_stages = []
            cur_first = x64[:, 0]
            for k, base_zi in zip(self.stage_kernels, self._base_zi_stages):
                if self.config.init_mode == "zero_state":
                    zi_stage = np.zeros((n_ch, len(k) - 1), dtype=np.float64)
                    # Output sample 0 of zero-state FIR stage for causal chaining of next stage init.
                    cur_first = cur_first * k[0]
                else:
                    zi_stage = cur_first[:, None] * base_zi[None, :]
                    # Steady-state DC gain of stage scales first sample causally for downstream stage.
                    cur_first = cur_first * float(np.sum(k))
                self._zi_stages.append(zi_stage)
            self._initialized = True

        assert self._zi_stages is not None
        y = x64
        next_zis: list[np.ndarray] = []
        for k, zi_stage in zip(self.stage_kernels, self._zi_stages):
            y, zi_out = lfilter(k, [1.0], y, axis=-1, zi=zi_stage)
            next_zis.append(np.ascontiguousarray(zi_out, dtype=np.float64))
        self._zi_stages = next_zis
        self.samples_processed += int(n_t)
        if return_float64:
            return np.ascontiguousarray(y, dtype=np.float64)
        return np.ascontiguousarray(y, dtype=np.float32)

    def get_state(self) -> dict[str, Any]:
        return {
            "kind": "CausalMinimumPhaseFIRChain",
            "config": self.config.to_dict(),
            "coefficients_sha256": self.coefficients_sha256,
            "n_channels": self._n_channels,
            "initialized": bool(self._initialized),
            "samples_processed": int(self.samples_processed),
            "zi_stages": None if self._zi_stages is None else [z.tolist() for z in self._zi_stages],
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        if str(state.get("kind", "")) != "CausalMinimumPhaseFIRChain":
            raise ValueError(
                f"State kind mismatch: expected 'CausalMinimumPhaseFIRChain', got {state.get('kind')!r}."
            )
        saved_sha = str(state.get("coefficients_sha256", ""))
        if saved_sha != self.coefficients_sha256:
            raise ValueError(
                f"Filter coefficients SHA-256 mismatch on restore: saved={saved_sha} != active={self.coefficients_sha256}."
            )
        self._n_channels = None if state.get("n_channels") is None else int(state["n_channels"])
        self._initialized = bool(state.get("initialized", False))
        self.samples_processed = int(state.get("samples_processed", 0))
        raw_stages = state.get("zi_stages")
        if raw_stages is None:
            self._zi_stages = None
        else:
            if len(raw_stages) != len(self.stage_kernels):
                raise ValueError(
                    f"Expected {len(self.stage_kernels)} FIR stage states, got {len(raw_stages)}."
                )
            self._zi_stages = [np.ascontiguousarray(np.asarray(z, dtype=np.float64)) for z in raw_stages]


def build_causal_filter_chain(
    config: CausalFilterConfig | None = None,
    *,
    n_channels: int | None = None,
) -> CausalSOSFilterChain | CausalMinimumPhaseFIRChain:
    """Factory instantiating either `CausalSOSFilterChain` or `CausalMinimumPhaseFIRChain`."""
    cfg = config if config is not None else CausalFilterConfig()
    cfg.validate()
    fam = cfg.filter_family.strip().lower()
    if fam in (FILTER_FAMILY_SOS_IIR_V1, "scipy_sosfilt_stateful_v1", "sos_iir"):
        return CausalSOSFilterChain(cfg, n_channels=n_channels)
    if fam in (FILTER_FAMILY_MINPHASE_FIR_V1, "mne_minimum_phase_fir", "minphase_fir"):
        return CausalMinimumPhaseFIRChain(cfg, n_channels=n_channels)
    raise ValueError(
        f"Unknown causal filter_family={cfg.filter_family!r}; expected {FILTER_FAMILY_SOS_IIR_V1!r} "
        f"or {FILTER_FAMILY_MINPHASE_FIR_V1!r}."
    )


def characterize_filter_bank(
    chain: CausalSOSFilterChain | CausalMinimumPhaseFIRChain,
    *,
    sfreq: float | None = None,
    worN: int = 8192,
    probe_freqs_hz: Sequence[float] = (2.0, 6.0, 10.0, 20.0, 40.0, 65.0),
) -> dict[str, Any]:
    """Measure frequency response, ripple, stopband/notch attenuation, group delay, settling, and stability."""
    fs = float(sfreq if sfreq is not None else chain.config.sfreq)
    cfg = chain.config

    probe_arr = np.asarray([float(fp) for fp in probe_freqs_hz], dtype=np.float64)
    if isinstance(chain, CausalSOSFilterChain):
        freqs, h_resp = sosfreqz(chain.sos, worN=int(worN), fs=fs)
        # Evaluate section-wise group delay strictly at passband probe frequencies (avoiding DC/notch unit-circle zeros).
        gd_probe_samples = np.zeros_like(probe_arr, dtype=np.float64)
        for sec in chain.sos:
            b_sec = sec[:3]
            a_sec = sec[3:]
            _, gd_sec = group_delay((b_sec, a_sec), w=probe_arr, fs=fs)
            gd_probe_samples += np.asarray(gd_sec, dtype=np.float64)
        n_taps: int | None = None
        n_sections: int | None = chain.n_sections
    else:
        freqs = np.linspace(0.0, fs / 2.0, int(worN), endpoint=False, dtype=np.float64)
        h_resp = np.ones_like(freqs, dtype=np.complex128)
        gd_samples = np.zeros_like(freqs, dtype=np.float64)
        for k in chain.stage_kernels:
            _, h_k = freqz(k, [1.0], worN=freqs, fs=fs)
            h_resp *= h_k
            # Compute phase-derivative group delay robustly for long FIR kernels.
            phase = np.unwrap(np.angle(h_k))
            omega = 2.0 * np.pi * freqs / fs
            dphi_dw = np.gradient(phase, omega)
            gd_samples += -dphi_dw
        gd_probe_samples = np.asarray(
            [gd_samples[int(np.argmin(np.abs(freqs - fp)))] for fp in probe_arr], dtype=np.float64
        )
        n_taps = int(sum(len(k) for k in chain.stage_kernels))
        n_sections = None

    mag = np.abs(h_resp)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))

    # Passband mask: [1.0, min(65.0, lp_hz - 2.0)] excluding ±3.0 Hz around each notch.
    pb_hi = min(cfg.lp_hz - 2.0, fs / 2.0 - 5.0)
    pb_lo = max(cfg.hp_hz * 2.0, 1.0)
    pb_mask = (freqs >= pb_lo) & (freqs <= pb_hi)
    for f0 in cfg.notch_freqs:
        pb_mask &= np.abs(freqs - float(f0)) >= 3.0
    pb_db = mag_db[pb_mask]
    passband_ripple_db = float(np.max(pb_db) - np.min(pb_db)) if pb_db.size > 0 else 0.0
    passband_mean_db = float(np.mean(pb_db)) if pb_db.size > 0 else 0.0

    # Stopband attenuation below hp/2.5 and above lp + 15 Hz.
    sb_lo_mask = (freqs > 0.0) & (freqs <= cfg.hp_hz * 0.4)
    sb_hi_mask = freqs >= min(cfg.lp_hz + 15.0, fs / 2.0 - 2.0)
    stopband_low_max_db = float(np.max(mag_db[sb_lo_mask])) if np.any(sb_lo_mask) else float("nan")
    stopband_high_max_db = float(np.max(mag_db[sb_hi_mask])) if np.any(sb_hi_mask) else float("nan")

    notch_attenuation_db: dict[str, float] = {}
    for f0 in cfg.notch_freqs:
        idx = int(np.argmin(np.abs(freqs - float(f0))))
        notch_attenuation_db[f"{float(f0):g}Hz"] = float(-mag_db[idx])

    group_delay_ms_by_freq: dict[str, float] = {}
    for fp, gd_s in zip(probe_arr, gd_probe_samples):
        group_delay_ms_by_freq[f"{float(fp):g}Hz"] = float(gd_s * 1000.0 / fs)

    # Empirical impulse & step settling times via fresh zero-state probe (10 s horizon).
    n_probe = int(round(10.0 * fs))
    probe_cfg = CausalFilterConfig.from_dict({**cfg.to_dict(), "init_mode": "zero_state"})
    probe_imp_chain = build_causal_filter_chain(probe_cfg, n_channels=1)
    imp = np.zeros((1, n_probe), dtype=np.float64)
    imp[0, 0] = 1.0
    h_imp = probe_imp_chain.process_chunk(imp, return_float64=True)[0]
    peak_imp = float(np.max(np.abs(h_imp)))
    above_60db = np.where(np.abs(h_imp) > peak_imp * 1e-3)[0]
    impulse_settling_60db_s = float((int(above_60db[-1]) + 1) / fs) if above_60db.size > 0 else 0.0

    # Step response (DC settles to 0 because bandpass rejects DC).
    probe_step_chain = build_causal_filter_chain(probe_cfg, n_channels=1)
    step = np.ones((1, n_probe), dtype=np.float64)
    y_step = probe_step_chain.process_chunk(step, return_float64=True)[0]
    peak_step = float(np.max(np.abs(y_step)))
    above_1pct = np.where(np.abs(y_step) > max(peak_step * 0.01, 1e-9))[0]
    step_settling_99pct_s = float((int(above_1pct[-1]) + 1) / fs) if above_1pct.size > 0 else 0.0

    return {
        "filter_family": cfg.filter_family,
        "causality_tag": cfg.causality_tag,
        "coefficients_sha256": chain.coefficients_sha256,
        "sfreq_hz": fs,
        "n_sections": n_sections,
        "n_taps_total": n_taps,
        "max_pole_radius": float(chain.max_pole_radius),
        "bibo_stable": bool(chain.max_pole_radius < 1.0),
        "passband_window_hz": [float(pb_lo), float(pb_hi)],
        "passband_mean_gain_db": round(passband_mean_db, 4),
        "passband_ripple_db": round(passband_ripple_db, 4),
        "stopband_low_max_db": round(stopband_low_max_db, 4),
        "stopband_high_max_db": round(stopband_high_max_db, 4),
        "notch_attenuation_db": {k: round(v, 4) for k, v in notch_attenuation_db.items()},
        "group_delay_ms_by_freq": {k: round(v, 4) for k, v in group_delay_ms_by_freq.items()},
        "impulse_settling_60db_s": round(impulse_settling_60db_s, 4),
        "step_settling_99pct_s": round(step_settling_99pct_s, 4),
    }


@dataclass(frozen=True)
class CausalDecimatorConfig:
    """Typed configuration for strictly causal stateful 2x polyphase anti-aliasing decimation."""

    input_sfreq: float = 256.0
    decimation_factor: int = 2
    numtaps: int = 41
    cutoff_hz: float = 56.0
    window: str = "hamming"
    init_mode: str = "first_sample_step_free"

    def validate(self) -> None:
        if self.input_sfreq <= 0.0:
            raise ValueError(f"input_sfreq must be > 0, got {self.input_sfreq}")
        if self.decimation_factor != 2:
            raise ValueError(f"CausalPolyphaseDecimator2x requires decimation_factor == 2, got {self.decimation_factor}")
        if self.numtaps < 3:
            raise ValueError(f"numtaps must be >= 3, got {self.numtaps}")
        out_nyq = self.input_sfreq / (2.0 * self.decimation_factor)
        if not (0.0 < self.cutoff_hz < out_nyq):
            raise ValueError(
                f"Anti-aliasing cutoff_hz={self.cutoff_hz} must lie strictly inside (0, {out_nyq} Hz)."
            )
        if self.init_mode not in VALID_INIT_MODES:
            raise ValueError(f"Unknown init_mode={self.init_mode!r}; expected one of {sorted(VALID_INIT_MODES)}.")

    @property
    def output_sfreq(self) -> float:
        return float(self.input_sfreq) / float(self.decimation_factor)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_sfreq": float(self.input_sfreq),
            "decimation_factor": int(self.decimation_factor),
            "numtaps": int(self.numtaps),
            "cutoff_hz": float(self.cutoff_hz),
            "window": str(self.window),
            "init_mode": str(self.init_mode),
        }


class CausalPolyphaseDecimator2x:
    """Strictly causal stateful 2x decimator (Hamming lowpass FIR + `lfilter` + phase parity counter).

    Unlike centered `scipy.signal.resample_poly` or `decimate(zero_phase=True)`, every output
    sample depends strictly on input samples `<= t` (`max_abs_diff == 0.0` for `t' > t`), and
    streaming arbitrary chunk sizes (`1, 7, 32, 128, 256, 333` or full-record) produces identical
    `128 Hz` sample streams down to floating-point machine precision!
    """

    def __init__(self, config: CausalDecimatorConfig | None = None, *, n_channels: int | None = None) -> None:
        cfg = config if config is not None else CausalDecimatorConfig()
        cfg.validate()
        self.config: CausalDecimatorConfig = cfg

        self.kernel: np.ndarray = np.ascontiguousarray(
            firwin(
                numtaps=int(cfg.numtaps),
                cutoff=float(cfg.cutoff_hz),
                fs=float(cfg.input_sfreq),
                window=str(cfg.window),
            ),
            dtype=np.float64,
        )
        self._base_zi: np.ndarray = np.asarray(lfilter_zi(self.kernel, [1.0]), dtype=np.float64)
        self.coefficients_sha256: str = _sha256_arrays_and_meta([self.kernel], cfg.to_dict())

        self._n_channels: int | None = None if n_channels is None else int(n_channels)
        self._zi: np.ndarray | None = None
        self._initialized: bool = False
        self.phase_offset: int = 0
        self.input_samples_processed: int = 0
        self.output_samples_emitted: int = 0
        if self._n_channels is not None:
            self.reset(n_channels=self._n_channels)

    def reset(self, *, n_channels: int | None = None) -> None:
        if n_channels is not None:
            if int(n_channels) < 1:
                raise ValueError(f"n_channels must be >= 1, got {n_channels}")
            self._n_channels = int(n_channels)
        self._zi = None
        self._initialized = False
        self.phase_offset = 0
        self.input_samples_processed = 0
        self.output_samples_emitted = 0

    def process_chunk(
        self,
        x_ct: np.ndarray,
        *,
        return_float64: bool = False,
    ) -> np.ndarray:
        """Apply causal anti-aliasing FIR and decimate by 2x preserving exact global phase parity."""
        x64 = _validate_2d_chunk(x_ct)
        n_ch, n_t = x64.shape
        if self._n_channels is not None and n_ch != self._n_channels and self._initialized:
            raise ValueError(
                f"Channel count mismatch in CausalPolyphaseDecimator2x: expected C={self._n_channels}, got C={n_ch}."
            )
        if n_t == 0:
            dtype = np.float64 if return_float64 else np.float32
            return np.zeros((n_ch, 0), dtype=dtype)

        if not self._initialized or self._zi is None:
            self._n_channels = n_ch
            if self.config.init_mode == "zero_state":
                self._zi = np.zeros((n_ch, len(self.kernel) - 1), dtype=np.float64)
            else:
                self._zi = x64[:, 0:1] * self._base_zi[None, :]
            self._initialized = True

        assert self._zi is not None
        y_lp, self._zi = lfilter(self.kernel, [1.0], x64, axis=-1, zi=self._zi)
        start_idx = 0 if self.phase_offset == 0 else 1
        y_dec = y_lp[:, start_idx::2]
        self.phase_offset = (self.phase_offset + int(n_t)) % 2
        self.input_samples_processed += int(n_t)
        self.output_samples_emitted += int(y_dec.shape[-1])
        if return_float64:
            return np.ascontiguousarray(y_dec, dtype=np.float64)
        return np.ascontiguousarray(y_dec, dtype=np.float32)

    def get_state(self) -> dict[str, Any]:
        return {
            "kind": "CausalPolyphaseDecimator2x",
            "config": self.config.to_dict(),
            "coefficients_sha256": self.coefficients_sha256,
            "n_channels": self._n_channels,
            "initialized": bool(self._initialized),
            "phase_offset": int(self.phase_offset),
            "input_samples_processed": int(self.input_samples_processed),
            "output_samples_emitted": int(self.output_samples_emitted),
            "zi": None if self._zi is None else self._zi.tolist(),
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        if str(state.get("kind", "")) != "CausalPolyphaseDecimator2x":
            raise ValueError(f"State kind mismatch: expected 'CausalPolyphaseDecimator2x', got {state.get('kind')!r}.")
        saved_sha = str(state.get("coefficients_sha256", ""))
        if saved_sha != self.coefficients_sha256:
            raise ValueError(
                f"Decimator coefficients SHA-256 mismatch: saved={saved_sha} != active={self.coefficients_sha256}."
            )
        self._n_channels = None if state.get("n_channels") is None else int(state["n_channels"])
        self._initialized = bool(state.get("initialized", False))
        self.phase_offset = int(state.get("phase_offset", 0)) % 2
        self.input_samples_processed = int(state.get("input_samples_processed", 0))
        self.output_samples_emitted = int(state.get("output_samples_emitted", 0))
        raw_zi = state.get("zi")
        self._zi = None if raw_zi is None else np.ascontiguousarray(np.asarray(raw_zi, dtype=np.float64))


@dataclass(frozen=True)
class CausalMultibandConfig:
    """Configuration for stateful 5-band causal Butterworth SOS filterbank + optional 2x causal decimation."""

    sfreq: float = 256.0
    bands: tuple[tuple[float, float], ...] = DEFAULT_BANDS
    band_filter_order: int = 4
    ds_factor: int = 2
    decimator_numtaps: int = 41
    decimator_cutoff_hz: float = 56.0
    init_mode: str = "first_sample_step_free"
    zscore_eps: float = 1e-6

    def validate(self) -> None:
        if self.sfreq <= 0.0:
            raise ValueError(f"sfreq must be > 0, got {self.sfreq}")
        nyq = self.sfreq / 2.0
        if not self.bands:
            raise ValueError("bands must be non-empty.")
        for lo, hi in self.bands:
            if not (0.0 < float(lo) < float(hi) < nyq):
                raise ValueError(f"Band ({lo}, {hi}) must lie strictly inside (0, {nyq}).")
        if self.band_filter_order < 1:
            raise ValueError(f"band_filter_order must be >= 1, got {self.band_filter_order}")
        if self.ds_factor not in (1, 2):
            raise ValueError(f"CausalMultibandConfig supports ds_factor in {{1, 2}}, got {self.ds_factor}")
        if self.init_mode not in VALID_INIT_MODES:
            raise ValueError(f"Unknown init_mode={self.init_mode!r}")
        if self.zscore_eps <= 0.0:
            raise ValueError(f"zscore_eps must be > 0, got {self.zscore_eps}")

    @property
    def output_sfreq(self) -> float:
        return float(self.sfreq) / float(self.ds_factor)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sfreq": float(self.sfreq),
            "bands": [[float(lo), float(hi)] for lo, hi in self.bands],
            "band_filter_order": int(self.band_filter_order),
            "ds_factor": int(self.ds_factor),
            "decimator_numtaps": int(self.decimator_numtaps),
            "decimator_cutoff_hz": float(self.decimator_cutoff_hz),
            "init_mode": str(self.init_mode),
            "zscore_eps": float(self.zscore_eps),
        }


def normalize_multiband_window_end(window_bct: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Stage-1 window-end per-band per-channel Z-score over already-observed buffer `[t_end - W, t_end]`."""
    arr = np.asarray(window_bct, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"normalize_multiband_window_end expects 3D [B, C, T], got shape {arr.shape}.")
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    return np.ascontiguousarray((arr - mean) / (std + np.float32(eps)), dtype=np.float32)


class CausalMultibandFilterbank:
    """Stateful 5-band causal Butterworth SOS filterbank with paired stateful 2x causal decimation."""

    def __init__(self, config: CausalMultibandConfig | None = None, *, n_channels: int | None = None) -> None:
        cfg = config if config is not None else CausalMultibandConfig()
        cfg.validate()
        self.config: CausalMultibandConfig = cfg

        self.band_sos: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(
                butter(
                    int(cfg.band_filter_order),
                    [float(lo), float(hi)],
                    btype="bandpass",
                    fs=float(cfg.sfreq),
                    output="sos",
                ),
                dtype=np.float64,
            )
            for lo, hi in cfg.bands
        )
        self._band_base_zi: tuple[np.ndarray, ...] = tuple(
            np.asarray(sosfilt_zi(s), dtype=np.float64) for s in self.band_sos
        )
        for idx, s in enumerate(self.band_sos):
            _, poles, _ = sos2zpk(s)
            max_r = float(np.max(np.abs(poles))) if poles.size > 0 else 0.0
            if max_r >= 1.0:
                raise RuntimeError(f"Unstable band {idx} SOS filter: max_pole_radius={max_r:.8f}")

        if cfg.ds_factor == 2:
            dec_cfg = CausalDecimatorConfig(
                input_sfreq=float(cfg.sfreq),
                decimation_factor=2,
                numtaps=int(cfg.decimator_numtaps),
                cutoff_hz=float(cfg.decimator_cutoff_hz),
                window="hamming",
                init_mode=str(cfg.init_mode),
            )
            self._decimators: tuple[CausalPolyphaseDecimator2x, ...] | None = tuple(
                CausalPolyphaseDecimator2x(dec_cfg, n_channels=n_channels) for _ in cfg.bands
            )
        else:
            self._decimators = None

        coeff_arrays: list[np.ndarray] = list(self.band_sos)
        if self._decimators is not None:
            coeff_arrays.append(self._decimators[0].kernel)
        self.coefficients_sha256: str = _sha256_arrays_and_meta(coeff_arrays, cfg.to_dict())

        self._n_channels: int | None = None if n_channels is None else int(n_channels)
        self._band_zi: list[np.ndarray] | None = None
        self._initialized: bool = False
        self.input_samples_processed: int = 0
        self.output_samples_emitted: int = 0
        if self._n_channels is not None:
            self.reset(n_channels=self._n_channels)

    @property
    def n_bands(self) -> int:
        return len(self.band_sos)

    def reset(self, *, n_channels: int | None = None) -> None:
        if n_channels is not None:
            if int(n_channels) < 1:
                raise ValueError(f"n_channels must be >= 1, got {n_channels}")
            self._n_channels = int(n_channels)
        self._band_zi = None
        self._initialized = False
        self.input_samples_processed = 0
        self.output_samples_emitted = 0
        if self._decimators is not None:
            for dec in self._decimators:
                dec.reset(n_channels=self._n_channels)

    def process_chunk(
        self,
        x_ct: np.ndarray,
        *,
        return_float64: bool = False,
    ) -> np.ndarray:
        """Process `[C, T_in]` causal 256 Hz EEG into `[B=5, C, T_out]` causal multiband stream."""
        x64 = _validate_2d_chunk(x_ct)
        n_ch, n_t = x64.shape
        if self._n_channels is not None and n_ch != self._n_channels and self._initialized:
            raise ValueError(
                f"Channel count mismatch in CausalMultibandFilterbank: expected C={self._n_channels}, got C={n_ch}."
            )
        if n_t == 0:
            dtype = np.float64 if return_float64 else np.float32
            return np.zeros((self.n_bands, n_ch, 0), dtype=dtype)

        if not self._initialized or self._band_zi is None:
            self._n_channels = n_ch
            self._band_zi = []
            first_sample = x64[:, 0]
            for sos, base_zi in zip(self.band_sos, self._band_base_zi):
                if self.config.init_mode == "zero_state":
                    zi_b = np.zeros((sos.shape[0], n_ch, 2), dtype=np.float64)
                else:
                    zi_b = base_zi[:, None, :] * first_sample[None, :, None]
                self._band_zi.append(zi_b)
            self._initialized = True

        assert self._band_zi is not None
        band_outputs: list[np.ndarray] = []
        next_zis: list[np.ndarray] = []
        for idx, (sos, zi_b) in enumerate(zip(self.band_sos, self._band_zi)):
            y_b, zi_out = sosfilt(sos, x64, axis=-1, zi=zi_b)
            next_zis.append(np.ascontiguousarray(zi_out, dtype=np.float64))
            if self._decimators is not None:
                y_b = self._decimators[idx].process_chunk(y_b, return_float64=True)
            band_outputs.append(y_b)

        self._band_zi = next_zis
        out64 = np.stack(band_outputs, axis=0)  # (B, C, T_out)
        self.input_samples_processed += int(n_t)
        self.output_samples_emitted += int(out64.shape[-1])
        if return_float64:
            return np.ascontiguousarray(out64, dtype=np.float64)
        return np.ascontiguousarray(out64, dtype=np.float32)

    def get_state(self) -> dict[str, Any]:
        return {
            "kind": "CausalMultibandFilterbank",
            "config": self.config.to_dict(),
            "coefficients_sha256": self.coefficients_sha256,
            "n_channels": self._n_channels,
            "initialized": bool(self._initialized),
            "input_samples_processed": int(self.input_samples_processed),
            "output_samples_emitted": int(self.output_samples_emitted),
            "band_zi": None if self._band_zi is None else [z.tolist() for z in self._band_zi],
            "decimator_states": (
                None if self._decimators is None else [dec.get_state() for dec in self._decimators]
            ),
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        if str(state.get("kind", "")) != "CausalMultibandFilterbank":
            raise ValueError(
                f"State kind mismatch: expected 'CausalMultibandFilterbank', got {state.get('kind')!r}."
            )
        saved_sha = str(state.get("coefficients_sha256", ""))
        if saved_sha != self.coefficients_sha256:
            raise ValueError(
                f"Multiband filterbank SHA-256 mismatch: saved={saved_sha} != active={self.coefficients_sha256}."
            )
        self._n_channels = None if state.get("n_channels") is None else int(state["n_channels"])
        self._initialized = bool(state.get("initialized", False))
        self.input_samples_processed = int(state.get("input_samples_processed", 0))
        self.output_samples_emitted = int(state.get("output_samples_emitted", 0))
        raw_bzi = state.get("band_zi")
        self._band_zi = (
            None if raw_bzi is None else [np.ascontiguousarray(np.asarray(z, dtype=np.float64)) for z in raw_bzi]
        )
        raw_decs = state.get("decimator_states")
        if self._decimators is not None:
            if raw_decs is None or len(raw_decs) != len(self._decimators):
                raise ValueError("Missing or mismatched decimator_states on CausalMultibandFilterbank restore.")
            for dec, d_state in zip(self._decimators, raw_decs):
                dec.set_state(d_state)


@dataclass(frozen=True)
class CausalOnlineNormalizerConfig:
    """Configuration for Stage-2 strictly causal sample-by-sample EWMA / Welford online Z-score."""

    mode: str = "ewma"  # "ewma" or "welford"
    sfreq: float = 256.0
    ewma_tau_s: float = 30.0
    eps: float = 1e-6
    clip_z: float | None = 10.0
    min_warmup_samples: int = 16

    def validate(self) -> None:
        if self.mode not in ("ewma", "welford"):
            raise ValueError(f"Unknown mode={self.mode!r}; expected 'ewma' or 'welford'.")
        if self.sfreq <= 0.0:
            raise ValueError(f"sfreq must be > 0, got {self.sfreq}")
        if self.ewma_tau_s <= 0.0:
            raise ValueError(f"ewma_tau_s must be > 0, got {self.ewma_tau_s}")
        if self.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps}")
        if self.clip_z is not None and self.clip_z <= 0.0:
            raise ValueError(f"clip_z must be > 0 or None, got {self.clip_z}")
        if self.min_warmup_samples < 1:
            raise ValueError(f"min_warmup_samples must be >= 1, got {self.min_warmup_samples}")

    @property
    def ewma_alpha(self) -> float:
        # Discrete exponential decay matching continuous time constant ewma_tau_s.
        return float(1.0 - math.exp(-1.0 / (self.sfreq * self.ewma_tau_s)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": str(self.mode),
            "sfreq": float(self.sfreq),
            "ewma_tau_s": float(self.ewma_tau_s),
            "eps": float(self.eps),
            "clip_z": None if self.clip_z is None else float(self.clip_z),
            "min_warmup_samples": int(self.min_warmup_samples),
        }


class CausalOnlineNormalizer:
    """Strictly causal sample-by-sample EWMA or running Welford normalizer (`P06-G` Stage 2).

    Every normalized output `z[..., t]` uses ONLY samples `<= t` (zero within-window future look-ahead),
    is exact across arbitrary chunk sizes (`1, 7, 32, 128, 256, 333`), and resets cleanly at physical gaps.
    """

    def __init__(self, config: CausalOnlineNormalizerConfig | None = None) -> None:
        cfg = config if config is not None else CausalOnlineNormalizerConfig()
        cfg.validate()
        self.config: CausalOnlineNormalizerConfig = cfg
        self._alpha: float = cfg.ewma_alpha
        self._feature_shape: tuple[int, ...] | None = None
        self._mean: np.ndarray | None = None
        self._var: np.ndarray | None = None  # EWMA variance or Welford M2
        self._count: int = 0

    def reset(self) -> None:
        self._feature_shape = None
        self._mean = None
        self._var = None
        self._count = 0

    def process_chunk(
        self,
        x_feat_t: np.ndarray,
        *,
        return_float64: bool = False,
    ) -> np.ndarray:
        """Normalize `[..., T]` tensor strictly causally sample-by-sample along the last axis."""
        arr = np.asarray(x_feat_t, dtype=np.float64, order="C")
        if arr.ndim < 2:
            raise ValueError(f"CausalOnlineNormalizer expects >=2D [..., T], got shape {arr.shape}.")
        feat_shape = tuple(arr.shape[:-1])
        n_t = int(arr.shape[-1])
        if n_t == 0:
            dtype = np.float64 if return_float64 else np.float32
            return np.zeros(arr.shape, dtype=dtype)

        if self._feature_shape is not None and feat_shape != self._feature_shape:
            raise ValueError(
                f"Feature shape mismatch in CausalOnlineNormalizer: expected {self._feature_shape}, got {feat_shape}."
            )

        out = np.empty_like(arr, dtype=np.float64)
        alpha = self._alpha
        eps = float(self.config.eps)
        mode = self.config.mode
        min_w = int(self.config.min_warmup_samples)
        clip_z = self.config.clip_z

        for t in range(n_t):
            xt = arr[..., t]
            if self._count == 0 or self._mean is None or self._var is None:
                self._feature_shape = feat_shape
                self._mean = xt.copy()
                self._var = np.zeros(feat_shape, dtype=np.float64)
                self._count = 1
                zt = np.zeros(feat_shape, dtype=np.float64)
            else:
                self._count += 1
                if mode == "ewma":
                    delta = xt - self._mean
                    self._mean = self._mean + alpha * delta
                    delta2 = xt - self._mean
                    self._var = (1.0 - alpha) * self._var + alpha * (delta * delta2)
                    std = np.sqrt(np.maximum(self._var, 0.0)) + eps
                else:
                    delta = xt - self._mean
                    self._mean = self._mean + delta / float(self._count)
                    delta2 = xt - self._mean
                    self._var = self._var + delta * delta2
                    var_now = self._var / float(max(self._count - 1, 1))
                    std = np.sqrt(np.maximum(var_now, 0.0)) + eps

                if self._count < min_w:
                    zt = np.zeros(feat_shape, dtype=np.float64)
                else:
                    zt = (xt - self._mean) / std
                    if clip_z is not None:
                        zt = np.clip(zt, -clip_z, clip_z)
            out[..., t] = zt

        if return_float64:
            return np.ascontiguousarray(out, dtype=np.float64)
        return np.ascontiguousarray(out, dtype=np.float32)

    def get_state(self) -> dict[str, Any]:
        return {
            "kind": "CausalOnlineNormalizer",
            "config": self.config.to_dict(),
            "feature_shape": None if self._feature_shape is None else list(self._feature_shape),
            "count": int(self._count),
            "mean": None if self._mean is None else self._mean.tolist(),
            "var": None if self._var is None else self._var.tolist(),
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        if str(state.get("kind", "")) != "CausalOnlineNormalizer":
            raise ValueError(f"State kind mismatch: expected 'CausalOnlineNormalizer', got {state.get('kind')!r}.")
        fs = state.get("feature_shape")
        self._feature_shape = None if fs is None else tuple(int(x) for x in fs)
        self._count = int(state.get("count", 0))
        self._mean = None if state.get("mean") is None else np.ascontiguousarray(np.asarray(state["mean"], dtype=np.float64))
        self._var = None if state.get("var") is None else np.ascontiguousarray(np.asarray(state["var"], dtype=np.float64))


# ---------------------------------------------------------------------------
# Recording Continuity vs Split-Role Boundary State Machine (P06-C)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContinuityScheduleEntry:
    """Explicit filter-state boundary action for one chronologically ordered EDF record."""

    record_id: str
    filename: str
    chronological_index: int
    continuity_chain_id: str
    patient_start_s: float
    patient_end_s: float
    gap_from_previous_s: float
    split_role: str | None
    action: str  # RESET_RECORDING_START | RESET_PHYSICAL_GAP | CARRY_STATE | EXPERIMENTAL_SPLIT_BOUNDARY_RESET
    carry_state_from: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "filename": self.filename,
            "chronological_index": int(self.chronological_index),
            "continuity_chain_id": self.continuity_chain_id,
            "patient_start_s": float(self.patient_start_s),
            "patient_end_s": float(self.patient_end_s),
            "gap_from_previous_s": float(self.gap_from_previous_s),
            "split_role": self.split_role,
            "action": self.action,
            "carry_state_from": self.carry_state_from,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ContinuitySegmentChain:
    """Maximal contiguous chain of records sharing uninterrupted causal filter state."""

    chain_id: str
    entries: tuple[ContinuityScheduleEntry, ...]

    @property
    def record_ids(self) -> tuple[str, ...]:
        return tuple(e.record_id for e in self.entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "record_ids": list(self.record_ids),
            "n_records": len(self.entries),
            "entries": [e.to_dict() for e in self.entries],
        }


def _extract_record_role_map(split_fold: Any | None) -> dict[str, str]:
    """Extract `{record_id: split_role}` cleanly from CanonicalSplitFold, SplitFoldSpec, or mapping."""
    if split_fold is None:
        return {}
    role_map: dict[str, str] = {}
    if hasattr(split_fold, "role_record_ids"):
        for role, rec_ids in split_fold.role_record_ids.items():
            for rid in rec_ids:
                role_map[str(rid)] = str(role)
        return role_map
    if isinstance(split_fold, Mapping):
        if "role_record_ids" in split_fold and isinstance(split_fold["role_record_ids"], Mapping):
            for role, rec_ids in split_fold["role_record_ids"].items():
                for rid in rec_ids:
                    role_map[str(rid)] = str(role)
            return role_map
        for k, v in split_fold.items():
            if isinstance(v, (list, tuple, set)):
                for rid in v:
                    role_map[str(rid)] = str(k)
            else:
                role_map[str(k)] = str(v)
        return role_map
    raise TypeError(f"Unsupported split_fold object for continuity schedule: {type(split_fold)!r}")


def build_chb01_continuity_schedule(
    records: Sequence[RecordMetadata] | Sequence[TimelineRecord] | PatientTimeline,
    *,
    split_fold: Any | None = None,
    gap_tolerance_s: float = 0.05,
    policy: str = "split_isolated_physical_continuity",
) -> dict[str, Any]:
    """Build patient-agnostic chronological filter-state continuity & split-boundary reset schedule (`P06-C`).

    Supports two explicit policies:
      - `physical_stream_continuity`: carries stateful filter `zi`, decimator phase, and online normalizer
        across all truly contiguous (`abs(gap_s) <= gap_tolerance_s`) EDF boundaries, resetting ONLY at
        physical recording gaps (`abs(gap_s) > gap_tolerance_s`).
      - `split_isolated_physical_continuity` (default for offline CV cache building): carries filter state
        across contiguous `0.0 s` EDFs iff adjacent records belong to the same CV split role (or `split_fold`
        is `None`); logs an explicit `EXPERIMENTAL_SPLIT_BOUNDARY_RESET` whenever a contiguous boundary crosses
        between distinct CV roles so `outer_test`/`calibration`/`inner_validation` filter state NEVER bleeds
        into `fit_train`!
    """
    if policy not in VALID_CONTINUITY_POLICIES:
        raise ValueError(f"Unknown continuity policy={policy!r}; expected one of {sorted(VALID_CONTINUITY_POLICIES)}.")
    if gap_tolerance_s < 0.0:
        raise ValueError(f"gap_tolerance_s must be >= 0, got {gap_tolerance_s}")

    if isinstance(records, PatientTimeline):
        tl_records: tuple[TimelineRecord, ...] = tuple(records.records)
        patient_id = str(records.patient_id)
    elif len(records) == 0:
        return {
            "patient_id": "",
            "policy": policy,
            "gap_tolerance_s": float(gap_tolerance_s),
            "n_records": 0,
            "n_chains": 0,
            "n_carry_transitions": 0,
            "n_physical_gap_resets": 0,
            "n_split_boundary_resets": 0,
            "entries": [],
            "chains": [],
        }
    elif isinstance(records[0], TimelineRecord):
        tl_records = tuple(sorted(records, key=lambda r: (float(r.patient_start_s), str(r.record_id))))  # type: ignore[arg-type]
        patient_id = str(tl_records[0].patient_id)
    else:
        tl = build_patient_timeline(list(records), [], gap_tolerance_s=float(gap_tolerance_s))  # type: ignore[arg-type]
        tl_records = tuple(tl.records)
        patient_id = str(tl.patient_id)

    role_map = _extract_record_role_map(split_fold)
    entries: list[ContinuityScheduleEntry] = []
    chains_entries: list[list[ContinuityScheduleEntry]] = []

    chain_idx = 0
    n_carry = 0
    n_gap_reset = 0
    n_split_reset = 0

    prev_rec: TimelineRecord | None = None
    prev_role: str | None = None

    for idx, rec in enumerate(tl_records):
        curr_role = role_map.get(rec.record_id)
        if idx == 0 or prev_rec is None:
            gap_s = 0.0
            action = "RESET_RECORDING_START"
            carry_from: str | None = None
            reason = "first_record_in_timeline"
            chain_idx += 1
            chains_entries.append([])
        else:
            gap_s = float(rec.patient_start_s - prev_rec.patient_end_s)
            if abs(gap_s) > float(gap_tolerance_s):
                action = "RESET_PHYSICAL_GAP"
                carry_from = None
                reason = f"physical_recording_gap_{gap_s:.3f}s_gt_{gap_tolerance_s:.3f}s"
                n_gap_reset += 1
                chain_idx += 1
                chains_entries.append([])
            elif (
                policy == "split_isolated_physical_continuity"
                and split_fold is not None
                and prev_role != curr_role
            ):
                action = "EXPERIMENTAL_SPLIT_BOUNDARY_RESET"
                carry_from = None
                reason = f"contiguous_0s_split_role_transition_{prev_role}_to_{curr_role}"
                n_split_reset += 1
                chain_idx += 1
                chains_entries.append([])
            else:
                action = "CARRY_STATE"
                carry_from = prev_rec.record_id
                reason = (
                    "contiguous_same_split_role"
                    if (policy == "split_isolated_physical_continuity" and split_fold is not None)
                    else "contiguous_physical_stream"
                )
                n_carry += 1

        chain_id = f"{patient_id}_chain_{chain_idx:03d}"
        entry = ContinuityScheduleEntry(
            record_id=rec.record_id,
            filename=rec.filename,
            chronological_index=idx,
            continuity_chain_id=chain_id,
            patient_start_s=float(rec.patient_start_s),
            patient_end_s=float(rec.patient_end_s),
            gap_from_previous_s=float(gap_s),
            split_role=curr_role,
            action=action,
            carry_state_from=carry_from,
            reason=reason,
        )
        entries.append(entry)
        chains_entries[-1].append(entry)
        prev_rec = rec
        prev_role = curr_role

    chains = [
        ContinuitySegmentChain(chain_id=grp[0].continuity_chain_id, entries=tuple(grp))
        for grp in chains_entries
    ]
    return {
        "patient_id": patient_id,
        "policy": policy,
        "gap_tolerance_s": float(gap_tolerance_s),
        "n_records": len(entries),
        "n_chains": len(chains),
        "n_carry_transitions": n_carry,
        "n_physical_gap_resets": n_gap_reset,
        "n_split_boundary_resets": n_split_reset,
        "entries": entries,
        "chains": chains,
        "entry_by_record_id": {e.record_id: e for e in entries},
    }


build_patient_continuity_schedule = build_chb01_continuity_schedule
