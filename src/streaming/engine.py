"""End-to-end No-Oracle Causal Real-Time Streaming Replay Engine (`P06-D` Tests 5 & 6, `P06-I`).

Executes the full 14-stage chronological pipeline sample/chunk-by-chunk strictly at
`batch_size=1` with:
  - Fail-closed `NoOracleViolationError` rejecting any oracle field (`tts`, `label_class`,
    `event_id`, `seizure_onset`, `is_ictal`, `is_postictal`, etc.) at packet ingress.
  - Strictly causal forward-only stateful DSP (`scipy.signal.sosfilt(..., zi=...)` 4th-order
    Butterworth 0.5–70 Hz bandpass + 50/60 Hz Q=30 IIR notch, or matched minimum-phase FIR
    `lfilter`), stateful causal 2x polyphase decimator with phase parity tracking, and
    stateful causal 5-band SOS filterbank for `B3`.
  - Sample-exact 10.0 s causal ring buffer (5.0 s decision step) yielding chunk-size-invariant
    decisions across arbitrary packet chunk lengths (`1, 7, 32, 128, 256, 333, 2560`).
  - Full physical gap detection & synchronized state reset across DSP `zi`, decimator `zi` &
    phase, ring buffer, causal EWMA normalizer, Firing Power buffer, active alarm, and
    refractory suppression.
  - Atomic SHA-256 verified full-state checkpointing (`save_stream_checkpoint` /
    `load_stream_checkpoint`) guaranteeing `max_abs_diff == 0.0` across mid-stream
    interruption, fresh engine instantiation, and suffix replay.
  - Stage-by-stage `batch_size=1` microsecond profiler supporting both `accelerated` and
    `wall_clock_paced` replay modes with explicit latency-budget separation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, is_dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.signal import butter, firwin, group_delay, iirnotch, lfilter, sosfilt, sosfilt_zi, tf2sos
import torch

from src.data.channels import apply_channel_mapping
from src.data.schema import ChannelMappingSpec, TARGET_AND_ORACLE_FIELDS
from src.evaluation.alarm_policy import AlarmPolicyConfig
from src.evaluation.calibration import BaseScoreCalibrator, IdentityCalibrator
from src.evaluation.validator import TimelineOrderError
from src.preprocessing.entropy import EntropyConfig, compute_entropy_batch_fast, warmup_entropy_jit
from src.streaming.online_threshold import (
    OnlineThresholdConfig,
    PastOnlyAdaptiveThresholdController,
)
from src.training.datasets import RobustEntropyNormalizer

STREAM_CHECKPOINT_SCHEMA_VERSION: str = "6.0.0"

CANONICAL_FIVE_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 70.0),
)

FORBIDDEN_ORACLE_FIELDS: frozenset[str] = frozenset(
    {k.lower() for k in TARGET_AND_ORACLE_FIELDS}
    | {
        "seizure_onset",
        "seizure_offset",
        "is_ictal",
        "is_postictal",
        "is_preictal",
        "is_sph",
        "ground_truth",
        "oracle",
        "oracle_mask",
        "ictal_mask",
    }
)


class NoOracleViolationError(ValueError):
    """Raised immediately whenever any oracle or target metadata enters live streaming inference."""


def assert_no_oracle_fields(payload: Any, *, context: str = "RawEEGStreamPacket") -> None:
    """Fail closed if a mapping, dataclass, or object carries any forbidden oracle/target field."""
    keys: set[str] = set()
    if isinstance(payload, Mapping):
        keys = {str(k).strip().lower() for k in payload.keys()}
        nested_extra = payload.get("extra_metadata")
        if isinstance(nested_extra, Mapping):
            keys |= {str(k).strip().lower() for k in nested_extra.keys()}
    else:
        if hasattr(payload, "__dict__"):
            keys |= {str(k).strip().lower() for k in vars(payload).keys()}
        if is_dataclass(payload):
            for f_name in getattr(payload, "__dataclass_fields__", {}).keys():
                keys.add(str(f_name).strip().lower())
        extra = getattr(payload, "extra_metadata", None)
        if isinstance(extra, Mapping):
            keys |= {str(k).strip().lower() for k in extra.keys()}

    leaked = sorted(keys & FORBIDDEN_ORACLE_FIELDS)
    if leaked:
        raise NoOracleViolationError(
            f"No-oracle streaming invariant violated in {context}: forbidden oracle/target field(s) "
            f"{leaked} are strictly prohibited during live Branch B causal streaming inference."
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class RawEEGStreamPacket:
    """Strict oracle-free chronological raw EEG chunk delivered to `CausalStreamingEngine`."""

    record_id: str
    ch_names: tuple[str, ...]
    sfreq_hz: float
    start_sample: int
    samples_uv_or_volts: np.ndarray
    physical_start_time_s: float
    is_volts: bool = False
    segment_id: str = ""
    extra_metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.extra_metadata is not None:
            assert_no_oracle_fields(self.extra_metadata, context="RawEEGStreamPacket.extra_metadata")
        if not str(self.record_id).strip():
            raise ValueError("RawEEGStreamPacket.record_id must be non-empty.")
        if not math.isfinite(float(self.sfreq_hz)) or float(self.sfreq_hz) <= 0.0:
            raise ValueError(f"sfreq_hz must be finite and > 0, got {self.sfreq_hz!r}")
        if int(self.start_sample) < 0:
            raise ValueError(f"start_sample must be >= 0, got {self.start_sample!r}")
        if not math.isfinite(float(self.physical_start_time_s)):
            raise ValueError(
                f"physical_start_time_s must be finite, got {self.physical_start_time_s!r}"
            )
        arr = np.asarray(self.samples_uv_or_volts)
        if arr.ndim != 2:
            raise ValueError(f"samples_uv_or_volts must be 2D [C, N], got shape {arr.shape}")
        if arr.shape[0] != len(self.ch_names):
            raise ValueError(
                f"samples_uv_or_volts channels ({arr.shape[0]}) != len(ch_names) ({len(self.ch_names)})"
            )
        if arr.shape[1] > 0 and not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite NaN/Inf sample detected in RawEEGStreamPacket.")

    @property
    def n_samples(self) -> int:
        return int(self.samples_uv_or_volts.shape[1])

    @property
    def duration_s(self) -> float:
        return float(self.n_samples) / float(self.sfreq_hz)

    @property
    def physical_end_time_s(self) -> float:
        return float(self.physical_start_time_s) + self.duration_s

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> RawEEGStreamPacket:
        """Construct packet from a dict while fail-closing on any forbidden oracle key."""
        assert_no_oracle_fields(payload, context="RawEEGStreamPacket.from_mapping")
        samples = payload.get("samples_uv_or_volts")
        if samples is None:
            samples = payload.get("samples")
        if samples is None:
            raise ValueError("Packet mapping missing 'samples_uv_or_volts' (or 'samples').")
        return cls(
            record_id=str(payload["record_id"]),
            ch_names=tuple(str(c) for c in payload["ch_names"]),
            sfreq_hz=float(payload["sfreq_hz"]),
            start_sample=int(payload["start_sample"]),
            samples_uv_or_volts=np.asarray(samples),
            physical_start_time_s=float(payload["physical_start_time_s"]),
            is_volts=bool(payload.get("is_volts", False)),
            segment_id=str(payload.get("segment_id", "")),
            extra_metadata=payload.get("extra_metadata"),
        )


def _build_causal_sos_cascade(
    *,
    sfreq_hz: float = 256.0,
    l_freq_hz: float = 0.5,
    h_freq_hz: float = 70.0,
    butter_order: int = 4,
    notch_freqs_hz: Sequence[float] = (50.0, 60.0),
    notch_q: float = 30.0,
) -> np.ndarray:
    """Build single cascaded float64 SOS matrix (Butterworth bandpass + 50/60 Hz IIR notches)."""
    nyq = 0.5 * float(sfreq_hz)
    hi = min(float(h_freq_hz), nyq - 1e-3)
    bp_sos = butter(
        int(butter_order),
        [float(l_freq_hz), hi],
        btype="bandpass",
        fs=float(sfreq_hz),
        output="sos",
    )
    sections = [np.asarray(bp_sos, dtype=np.float64)]
    for nf in notch_freqs_hz:
        f0 = float(nf)
        if 0.0 < f0 < nyq:
            b_n, a_n = iirnotch(f0, float(notch_q), fs=float(sfreq_hz))
            sections.append(np.asarray(tf2sos(b_n, a_n), dtype=np.float64))
    return np.vstack(sections).astype(np.float64)


def _build_causal_multiband_sos(
    *,
    sfreq_hz: float = 256.0,
    bands_hz: Sequence[tuple[float, float]] = CANONICAL_FIVE_BANDS_HZ,
    butter_order: int = 4,
) -> tuple[np.ndarray, ...]:
    """Build 5 causal Butterworth SOS filterbanks at 256 Hz."""
    nyq = 0.5 * float(sfreq_hz)
    out: list[np.ndarray] = []
    for lo, hi in bands_hz:
        hi_clamped = min(float(hi), nyq - 1e-3)
        sos = butter(
            int(butter_order),
            [float(lo), hi_clamped],
            btype="bandpass",
            fs=float(sfreq_hz),
            output="sos",
        )
        out.append(np.asarray(sos, dtype=np.float64))
    return tuple(out)


def _build_causal_decimator_fir_2x(
    *,
    numtaps: int = 41,
    cutoff_norm: float = 0.45,
) -> np.ndarray:
    """Build strictly causal forward-only lowpass anti-aliasing FIR kernel for 2x decimation."""
    taps = firwin(int(numtaps), float(cutoff_norm), window="hamming")
    return np.asarray(taps, dtype=np.float64)


def _measure_sos_group_delay_and_warmup(sos: np.ndarray, *, sfreq_hz: float) -> tuple[float, float]:
    """Compute passband group delay at 10 Hz (ms) and -40 dB impulse settling warmup time (s)."""
    # Compute total group delay across SOS sections at 10 Hz
    w_eval = np.array([2.0 * math.pi * 10.0 / float(sfreq_hz)], dtype=np.float64)
    total_gd_samples = 0.0
    for sec in sos:
        _, gd = group_delay((sec[:3], sec[3:]), w=w_eval)
        total_gd_samples += float(gd[0])
    gd_ms = (total_gd_samples / float(sfreq_hz)) * 1000.0

    # Measure impulse response -40 dB (1% peak envelope) settling duration
    n_imp = int(round(10.0 * float(sfreq_hz)))
    imp = np.zeros(n_imp, dtype=np.float64)
    imp[0] = 1.0
    h = sosfilt(sos, imp)
    peak = float(np.max(np.abs(h))) + 1e-12
    above = np.where(np.abs(h) >= 0.01 * peak)[0]
    warmup_s = float(above[-1] + 1) / float(sfreq_hz) if len(above) > 0 else 0.0
    return float(gd_ms), float(warmup_s)


@dataclass(frozen=True)
class StreamingStageLatency:
    """Per-decision-step (`batch_size=1`) microsecond-precision stage breakdown in milliseconds."""

    ingest_ms: float = 0.0
    channel_map_scale_ms: float = 0.0
    gap_detect_ms: float = 0.0
    causal_filter_ms: float = 0.0
    resample_multiband_ms: float = 0.0
    ring_buffer_ms: float = 0.0
    entropy_ms: float = 0.0
    normalize_stft_ms: float = 0.0
    h2d_ms: float = 0.0
    inference_ms: float = 0.0
    calibration_ms: float = 0.0
    threshold_ms: float = 0.0
    alarm_policy_ms: float = 0.0
    emit_checkpoint_ms: float = 0.0

    @property
    def total_compute_ms(self) -> float:
        return float(
            self.ingest_ms
            + self.channel_map_scale_ms
            + self.gap_detect_ms
            + self.causal_filter_ms
            + self.resample_multiband_ms
            + self.ring_buffer_ms
            + self.entropy_ms
            + self.normalize_stft_ms
            + self.h2d_ms
            + self.inference_ms
            + self.calibration_ms
            + self.threshold_ms
            + self.alarm_policy_ms
            + self.emit_checkpoint_ms
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "ingest_ms": float(self.ingest_ms),
            "channel_map_scale_ms": float(self.channel_map_scale_ms),
            "gap_detect_ms": float(self.gap_detect_ms),
            "causal_filter_ms": float(self.causal_filter_ms),
            "resample_multiband_ms": float(self.resample_multiband_ms),
            "ring_buffer_ms": float(self.ring_buffer_ms),
            "entropy_ms": float(self.entropy_ms),
            "normalize_stft_ms": float(self.normalize_stft_ms),
            "h2d_ms": float(self.h2d_ms),
            "inference_ms": float(self.inference_ms),
            "calibration_ms": float(self.calibration_ms),
            "threshold_ms": float(self.threshold_ms),
            "alarm_policy_ms": float(self.alarm_policy_ms),
            "emit_checkpoint_ms": float(self.emit_checkpoint_ms),
            "total_compute_ms": self.total_compute_ms,
        }


@dataclass(frozen=True)
class StreamingDecisionRecord:
    """Single chronological `batch_size=1` decision emitted by `CausalStreamingEngine`."""

    decision_index: int
    record_id: str
    segment_id: str
    window_start_time_s: float
    decision_time_s: float
    raw_logit: float
    raw_prediction: float
    calibrated_score: float
    threshold_used: float
    frozen_apt_threshold: float
    binary_exceedance: int
    firing_power: float
    alarm_active: int
    alarm_onset_emitted: bool
    refractory_active: bool
    gap_reset_triggered: bool
    online_threshold_frozen: bool | None
    online_threshold_freeze_reason: str | None
    stage_latency: StreamingStageLatency
    window_feature_checksum_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_index": int(self.decision_index),
            "record_id": self.record_id,
            "segment_id": self.segment_id,
            "window_start_time_s": float(self.window_start_time_s),
            "decision_time_s": float(self.decision_time_s),
            "raw_logit": float(self.raw_logit),
            "raw_prediction": float(self.raw_prediction),
            "calibrated_score": float(self.calibrated_score),
            "threshold_used": float(self.threshold_used),
            "frozen_apt_threshold": float(self.frozen_apt_threshold),
            "binary_exceedance": int(self.binary_exceedance),
            "firing_power": float(self.firing_power),
            "alarm_active": int(self.alarm_active),
            "alarm_onset_emitted": bool(self.alarm_onset_emitted),
            "refractory_active": bool(self.refractory_active),
            "gap_reset_triggered": bool(self.gap_reset_triggered),
            "online_threshold_frozen": self.online_threshold_frozen,
            "online_threshold_freeze_reason": self.online_threshold_freeze_reason,
            "total_compute_ms": self.stage_latency.total_compute_ms,
            "stage_latency_ms": self.stage_latency.to_dict(),
            "window_feature_checksum_sha256": self.window_feature_checksum_sha256,
        }


@dataclass(frozen=True)
class CausalStreamingEngineConfig:
    """Complete deterministic configuration for `CausalStreamingEngine`."""

    n_channels: int = 22
    sfreq_hz: float = 256.0
    window_s: float = 10.0
    step_s: float = 5.0
    representation_mode: str = "raw_256hz"  # "raw_256hz" | "broadband_128hz" | "multiband_128hz"
    use_entropy: bool = False
    entropy_iqr_clip: float | None = None
    filter_family: str = "scipy_sosfilt_iir_butter4_notch_v1"
    filter_init_mode: str = "first_observed_sample_step_free"  # or "zero_state"
    l_freq_hz: float = 0.5
    h_freq_hz: float = 70.0
    butter_order: int = 4
    notch_freqs_hz: tuple[float, ...] = (50.0, 60.0)
    notch_q: float = 30.0
    decimator_numtaps: int = 41
    decimator_cutoff_norm: float = 0.45
    normalization_mode: str = "window_end_zscore"  # "window_end_zscore" | "causal_ewma_zscore" | "none"
    ewma_norm_alpha: float = 0.002
    gap_tolerance_s: float = 0.05
    alarm_policy: AlarmPolicyConfig = field(
        default_factory=lambda: AlarmPolicyConfig(
            score_threshold=0.5,
            fp_thr_on=0.50,
            fp_thr_off=0.25,
            fp_window_s=60.0,
            step_s=5.0,
            suppression_s=900.0,
            suppression_anchor="post_deactivation",
            fp_warmup_policy="fixed_denominator",
            reset_on_record_boundary=False,
        )
    )
    threshold_mode: str = "frozen_apt"  # "frozen_apt" | "past_only_adaptive"
    online_threshold_config: OnlineThresholdConfig | None = None
    device: str = "cpu"
    deadline_ms: float = 5000.0
    record_window_checksums: bool = False

    def __post_init__(self) -> None:
        if int(self.n_channels) < 1:
            raise ValueError(f"n_channels must be >= 1, got {self.n_channels}")
        if float(self.sfreq_hz) <= 0.0:
            raise ValueError(f"sfreq_hz must be > 0, got {self.sfreq_hz}")
        if float(self.window_s) <= 0.0 or float(self.step_s) <= 0.0:
            raise ValueError("window_s and step_s must be > 0.")
        if self.representation_mode not in {"raw_256hz", "broadband_128hz", "multiband_128hz"}:
            raise ValueError(f"Unsupported representation_mode={self.representation_mode!r}")
        if self.normalization_mode not in {"window_end_zscore", "causal_ewma_zscore", "none"}:
            raise ValueError(f"Unsupported normalization_mode={self.normalization_mode!r}")
        if self.filter_init_mode not in {"zero_state", "first_observed_sample_step_free"}:
            raise ValueError(f"Unsupported filter_init_mode={self.filter_init_mode!r}")
        if self.threshold_mode not in {"frozen_apt", "past_only_adaptive"}:
            raise ValueError(f"Unsupported threshold_mode={self.threshold_mode!r}")

    @property
    def window_samples_256(self) -> int:
        return int(round(float(self.window_s) * float(self.sfreq_hz)))

    @property
    def step_samples_256(self) -> int:
        return int(round(float(self.step_s) * float(self.sfreq_hz)))

    @property
    def effective_model_sfreq_hz(self) -> float:
        return float(self.sfreq_hz) if self.representation_mode == "raw_256hz" else float(self.sfreq_hz) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_channels": int(self.n_channels),
            "sfreq_hz": float(self.sfreq_hz),
            "window_s": float(self.window_s),
            "step_s": float(self.step_s),
            "representation_mode": self.representation_mode,
            "use_entropy": bool(self.use_entropy),
            "entropy_iqr_clip": self.entropy_iqr_clip,
            "filter_family": self.filter_family,
            "filter_init_mode": self.filter_init_mode,
            "l_freq_hz": float(self.l_freq_hz),
            "h_freq_hz": float(self.h_freq_hz),
            "butter_order": int(self.butter_order),
            "notch_freqs_hz": [float(v) for v in self.notch_freqs_hz],
            "notch_q": float(self.notch_q),
            "decimator_numtaps": int(self.decimator_numtaps),
            "decimator_cutoff_norm": float(self.decimator_cutoff_norm),
            "normalization_mode": self.normalization_mode,
            "ewma_norm_alpha": float(self.ewma_norm_alpha),
            "gap_tolerance_s": float(self.gap_tolerance_s),
            "alarm_policy": self.alarm_policy.to_dict(),
            "threshold_mode": self.threshold_mode,
            "online_threshold_config": (
                None if self.online_threshold_config is None else self.online_threshold_config.to_dict()
            ),
            "device": self.device,
            "deadline_ms": float(self.deadline_ms),
            "record_window_checksums": bool(self.record_window_checksums),
        }


class CausalStreamingEngine:
    """14-stage chronological `batch_size=1` causal EEG streaming engine with bit-exact state checkpointing."""

    def __init__(
        self,
        *,
        config: CausalStreamingEngineConfig,
        model: torch.nn.Module,
        calibrator: BaseScoreCalibrator | None = None,
        entropy_normalizer: RobustEntropyNormalizer | None = None,
        channel_mapping_spec: ChannelMappingSpec | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.model = model.to(self.device)
        self.model.eval()
        self.calibrator: BaseScoreCalibrator = calibrator if calibrator is not None else IdentityCalibrator()
        self.entropy_normalizer = entropy_normalizer
        self.channel_mapping_spec = channel_mapping_spec
        self._entropy_cfg = EntropyConfig(sfreq=float(config.sfreq_hz))
        if bool(config.use_entropy):
            warmup_entropy_jit()

        # ── Build deterministic causal DSP kernels (float64) ──────────────────
        self._sos_main: np.ndarray = _build_causal_sos_cascade(
            sfreq_hz=config.sfreq_hz,
            l_freq_hz=config.l_freq_hz,
            h_freq_hz=config.h_freq_hz,
            butter_order=config.butter_order,
            notch_freqs_hz=config.notch_freqs_hz,
            notch_q=config.notch_q,
        )
        self._sos_main_zi_unit: np.ndarray = sosfilt_zi(self._sos_main)  # [n_sec, 2]
        self._filter_group_delay_ms, self._filter_warmup_s = _measure_sos_group_delay_and_warmup(
            self._sos_main, sfreq_hz=config.sfreq_hz
        )

        self._decim_fir: np.ndarray = _build_causal_decimator_fir_2x(
            numtaps=config.decimator_numtaps,
            cutoff_norm=config.decimator_cutoff_norm,
        )
        self._n_decim_zi: int = len(self._decim_fir) - 1

        self._multiband_sos: tuple[np.ndarray, ...] = _build_causal_multiband_sos(
            sfreq_hz=config.sfreq_hz,
            bands_hz=CANONICAL_FIVE_BANDS_HZ,
            butter_order=config.butter_order,
        )
        self._multiband_zi_unit: tuple[np.ndarray, ...] = tuple(
            sosfilt_zi(s) for s in self._multiband_sos
        )
        self._n_bands: int = len(CANONICAL_FIVE_BANDS_HZ)

        # ── Online threshold controller (optional P06-H) ──────────────────────
        self._online_threshold: PastOnlyAdaptiveThresholdController | None = None
        if config.threshold_mode == "past_only_adaptive":
            ot_cfg = config.online_threshold_config or OnlineThresholdConfig(
                tau_init=float(config.alarm_policy.score_threshold),
                step_s=float(config.step_s),
            )
            self._online_threshold = PastOnlyAdaptiveThresholdController(ot_cfg)

        # ── Alarm policy constants ────────────────────────────────────────────
        self._fp_steps: int = config.alarm_policy.fp_steps
        self._supp_steps: int = config.alarm_policy.suppression_steps
        self._fixed_denom: bool = config.alarm_policy.fp_warmup_policy == "fixed_denominator"
        self._min_warmup_steps: int = (
            max(1, int(math.ceil(float(config.alarm_policy.fp_thr_on) * float(self._fp_steps) - 1e-12)))
            if self._fixed_denom
            else 1
        )
        self._post_onset_supp: bool = config.alarm_policy.suppression_anchor == "post_onset"

        # ── Mutable chronological streaming states ────────────────────────────
        self._n_decisions_emitted: int = 0
        self._last_record_id: str = ""
        self._last_segment_id: str = ""
        self._next_expected_time_s: float | None = None
        self._pending_gap_flag: bool = False
        self._n_gap_resets: int = 0
        self._alarm_episodes: list[dict[str, Any]] = []
        self._active_episode: dict[str, Any] | None = None

        # Pending timing accumulators across sub-window chunks so per-decision timing
        # accounts for all chunk processing work since the previous decision.
        self._accum_stage_ms: dict[str, float] = {
            "ingest_ms": 0.0,
            "channel_map_scale_ms": 0.0,
            "gap_detect_ms": 0.0,
            "causal_filter_ms": 0.0,
            "resample_multiband_ms": 0.0,
            "ring_buffer_ms": 0.0,
        }

        self._reset_stream_segment_state(initial=True)

    @property
    def filter_group_delay_ms(self) -> float:
        return float(self._filter_group_delay_ms)

    @property
    def filter_warmup_s(self) -> float:
        return float(self._filter_warmup_s)

    @property
    def firing_power_accumulation_s(self) -> float:
        return float(self._min_warmup_steps) * float(self.config.step_s)

    @property
    def alarm_episodes(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._alarm_episodes)

    def _reset_stream_segment_state(self, *, initial: bool = False) -> None:
        """Reset all stateful DSP, ring-buffer, EWMA norm, and Firing Power / refractory states."""
        c = int(self.config.n_channels)
        n_sec = int(self._sos_main.shape[0])
        self._sos_main_initialized: bool = False
        self._sos_main_zi: np.ndarray = np.zeros((n_sec, c, 2), dtype=np.float64)

        self._decim_bb_zi: np.ndarray = np.zeros((c, self._n_decim_zi), dtype=np.float64)
        self._decim_bb_phase: int = 0

        n_mb_sec = int(self._multiband_sos[0].shape[0])
        self._mb_initialized: bool = False
        self._mb_sos_zi: np.ndarray = np.zeros((self._n_bands, n_mb_sec, c, 2), dtype=np.float64)
        self._mb_decim_zi: np.ndarray = np.zeros((self._n_bands, c, self._n_decim_zi), dtype=np.float64)
        self._mb_decim_phase: int = 0

        # Sample-exact circular/sliding buffers
        self._win_256_len: int = self.config.window_samples_256
        self._step_256_len: int = self.config.step_samples_256
        self._win_128_len: int = self._win_256_len // 2
        self._ring_256: np.ndarray = np.zeros((c, self._win_256_len), dtype=np.float64)
        self._ring_128_bb: np.ndarray = np.zeros((c, self._win_128_len), dtype=np.float64)
        self._ring_128_mb: np.ndarray = np.zeros((self._n_bands, c, self._win_128_len), dtype=np.float64)

        self._samples_256_in_seg: int = 0
        self._samples_128_in_seg: int = 0
        self._next_emit_sample_256: int = self._win_256_len
        self._seg_start_time_s: float | None = None

        # Causal sample-by-sample EWMA Z-score state (Stage 2 P06-G)
        if self.config.representation_mode == "multiband_128hz":
            ewma_shape = (self._n_bands, c)
        else:
            ewma_shape = (c,)
        self._ewma_initialized: bool = False
        self._ewma_mean: np.ndarray = np.zeros(ewma_shape, dtype=np.float64)
        self._ewma_var: np.ndarray = np.ones(ewma_shape, dtype=np.float64)

        # Close any open alarm episode on physical gap
        if not initial and self._active_episode is not None:
            ep = dict(self._active_episode)
            ep["termination_reason"] = "recording_gap"
            ep["deactivated_by_gap"] = True
            self._alarm_episodes.append(ep)
            self._active_episode = None

        # Alarm policy state (matching DecoupledAlarmPolicy)
        self._fp_buf: deque[int] = deque(maxlen=self._fp_steps)
        self._steps_in_seg: int = 0
        self._alarm_state: int = 0
        self._suppress_until_step: int = -1
        self._active_onset_step: int = -1

        if not initial and self._online_threshold is not None:
            self._online_threshold.on_recording_gap()

    def _push_ring_2d(self, buf: np.ndarray, chunk: np.ndarray) -> None:
        """Append 2D [C, K] chunk into fixed-length sliding buffer [C, W] in-place."""
        k = int(chunk.shape[1])
        if k == 0:
            return
        w = int(buf.shape[1])
        if k >= w:
            buf[:, :] = chunk[:, -w:]
        else:
            buf[:, :-k] = buf[:, k:]
            buf[:, -k:] = chunk

    def _push_ring_3d(self, buf: np.ndarray, chunk: np.ndarray) -> None:
        """Append 3D [B, C, K] chunk into fixed-length sliding buffer [B, C, W] in-place."""
        k = int(chunk.shape[2])
        if k == 0:
            return
        w = int(buf.shape[2])
        if k >= w:
            buf[:, :, :] = chunk[:, :, -w:]
        else:
            buf[:, :, :-k] = buf[:, :, k:]
            buf[:, :, -k:] = chunk

    def _apply_causal_ewma_2d(self, chunk_2d: np.ndarray) -> np.ndarray:
        """Strictly causal sample-by-sample EWMA Z-score normalization on [C, K]."""
        alpha = float(self.config.ewma_norm_alpha)
        k = int(chunk_2d.shape[1])
        out = np.empty_like(chunk_2d, dtype=np.float64)
        for i in range(k):
            x = chunk_2d[:, i]
            if not self._ewma_initialized:
                self._ewma_mean[:] = x
                self._ewma_var[:] = 1.0
                self._ewma_initialized = True
                out[:, i] = 0.0
            else:
                diff = x - self._ewma_mean
                self._ewma_mean = self._ewma_mean + alpha * diff
                self._ewma_var = (1.0 - alpha) * (self._ewma_var + alpha * diff * diff)
                out[:, i] = (x - self._ewma_mean) / (np.sqrt(np.maximum(self._ewma_var, 1e-12)) + 1e-6)
        return out

    def _apply_causal_ewma_3d(self, chunk_3d: np.ndarray) -> np.ndarray:
        """Strictly causal sample-by-sample EWMA Z-score normalization on [B, C, K]."""
        alpha = float(self.config.ewma_norm_alpha)
        k = int(chunk_3d.shape[2])
        out = np.empty_like(chunk_3d, dtype=np.float64)
        for i in range(k):
            x = chunk_3d[:, :, i]
            if not self._ewma_initialized:
                self._ewma_mean[:, :] = x
                self._ewma_var[:, :] = 1.0
                self._ewma_initialized = True
                out[:, :, i] = 0.0
            else:
                diff = x - self._ewma_mean
                self._ewma_mean = self._ewma_mean + alpha * diff
                self._ewma_var = (1.0 - alpha) * (self._ewma_var + alpha * diff * diff)
                out[:, :, i] = (x - self._ewma_mean) / (np.sqrt(np.maximum(self._ewma_var, 1e-12)) + 1e-6)
        return out

    def _filter_256_subchunk(self, raw_sub: np.ndarray) -> np.ndarray:
        """Run Stage 4 stateful causal SOS filter on [C, K] float64 subchunk."""
        if raw_sub.shape[1] == 0:
            return np.empty((raw_sub.shape[0], 0), dtype=np.float64)
        if not self._sos_main_initialized:
            if self.config.filter_init_mode == "first_observed_sample_step_free":
                # Uses ONLY sample index 0 (already observed); zero future dependence!
                x0 = raw_sub[:, 0]  # [C]
                self._sos_main_zi = self._sos_main_zi_unit[:, None, :] * x0[None, :, None]
            else:
                self._sos_main_zi.fill(0.0)
            self._sos_main_initialized = True
        y, self._sos_main_zi = sosfilt(self._sos_main, raw_sub, axis=-1, zi=self._sos_main_zi)
        return y

    def _resample_subchunk(self, filt_sub: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Run Stage 5 causal 2x polyphase decimation / 5-band causal filterbank on [C, K]."""
        mode = self.config.representation_mode
        k = int(filt_sub.shape[1])
        if mode == "raw_256hz" or k == 0:
            return None, None

        if mode == "broadband_128hz":
            y_lp, self._decim_bb_zi = lfilter(
                self._decim_fir, 1.0, filt_sub, axis=-1, zi=self._decim_bb_zi
            )
            offset = int(self._decim_bb_phase)
            dec = y_lp[:, offset::2]
            self._decim_bb_phase = (offset + k) % 2
            return dec, None

        # multiband_128hz
        if not self._mb_initialized:
            if self.config.filter_init_mode == "first_observed_sample_step_free":
                x0 = filt_sub[:, 0]
                for b_idx in range(self._n_bands):
                    self._mb_sos_zi[b_idx] = self._multiband_zi_unit[b_idx][:, None, :] * x0[None, :, None]
            else:
                self._mb_sos_zi.fill(0.0)
            self._mb_initialized = True

        offset = int(self._mb_decim_phase)
        n_dec = len(range(offset, k, 2))
        dec_mb = np.empty((self._n_bands, filt_sub.shape[0], n_dec), dtype=np.float64)
        for b_idx in range(self._n_bands):
            yb, self._mb_sos_zi[b_idx] = sosfilt(
                self._multiband_sos[b_idx],
                filt_sub,
                axis=-1,
                zi=self._mb_sos_zi[b_idx],
            )
            yb_lp, self._mb_decim_zi[b_idx] = lfilter(
                self._decim_fir, 1.0, yb, axis=-1, zi=self._mb_decim_zi[b_idx]
            )
            dec_mb[b_idx] = yb_lp[:, offset::2]
        self._mb_decim_phase = (offset + k) % 2
        return None, dec_mb

    def _emit_decision_from_current_ring(
        self,
        *,
        record_id: str,
        segment_id: str,
        decision_time_s: float,
    ) -> StreamingDecisionRecord:
        """Execute Stages 7–14 strictly at `batch_size=1` on the current causal ring buffer."""
        win_256 = self._ring_256  # [C, W_256]

        # ── Stage 7: Optional causal 256 Hz entropy ───────────────────────────
        t7_0 = time.perf_counter()
        x_ent_np: np.ndarray | None = None
        if self.config.use_entropy:
            ent_res = compute_entropy_batch_fast(
                win_256[None, :, :].astype(np.float32),
                self._entropy_cfg,
                record_id=record_id,
                window_id_offset=self._n_decisions_emitted,
            )
            flat_ent = ent_res.flat_3C()  # [1, 3*C]
            if self.entropy_normalizer is not None:
                flat_ent = self.entropy_normalizer.transform(flat_ent).astype(np.float32)
            if self.config.entropy_iqr_clip is not None:
                clip_v = float(self.config.entropy_iqr_clip)
                flat_ent = np.clip(flat_ent, -clip_v, clip_v).astype(np.float32)
            x_ent_np = np.ascontiguousarray(flat_ent, dtype=np.float32)
        entropy_ms = (time.perf_counter() - t7_0) * 1000.0

        # ── Stage 8: Normalization & temporal tensor preparation ──────────────
        t8_0 = time.perf_counter()
        mode = self.config.representation_mode
        if mode == "raw_256hz":
            raw_t = win_256.astype(np.float64, copy=True)
            if self.config.normalization_mode == "window_end_zscore":
                mu = np.mean(raw_t, axis=-1, keepdims=True)
                sd = np.std(raw_t, axis=-1, ddof=0, keepdims=True)
                raw_t = (raw_t - mu) / (sd + 1e-6)
            x_temp_np = np.ascontiguousarray(raw_t[None, :, :], dtype=np.float32)  # [1, C, W_256]
        elif mode == "broadband_128hz":
            raw_t = self._ring_128_bb.astype(np.float64, copy=True)
            if self.config.normalization_mode == "window_end_zscore":
                mu = np.mean(raw_t, axis=-1, keepdims=True)
                sd = np.std(raw_t, axis=-1, ddof=0, keepdims=True)
                raw_t = (raw_t - mu) / (sd + 1e-6)
            x_temp_np = np.ascontiguousarray(raw_t[None, :, :], dtype=np.float32)  # [1, C, W_128]
        else:
            raw_t = self._ring_128_mb.astype(np.float64, copy=True)
            if self.config.normalization_mode == "window_end_zscore":
                mu = np.mean(raw_t, axis=-1, keepdims=True)
                sd = np.std(raw_t, axis=-1, ddof=0, keepdims=True)
                raw_t = (raw_t - mu) / (sd + 1e-6)
            x_temp_np = np.ascontiguousarray(raw_t[None, :, :, :], dtype=np.float32)  # [1, 5, C, W_128]

        win_checksum = ""
        if self.config.record_window_checksums:
            h_win = hashlib.sha256(x_temp_np.tobytes())
            if x_ent_np is not None:
                h_win.update(x_ent_np.tobytes())
            win_checksum = h_win.hexdigest()
        normalize_stft_ms = (time.perf_counter() - t8_0) * 1000.0

        # ── Stage 9: batch_size=1 H2D transfer ────────────────────────────────
        t9_0 = time.perf_counter()
        xt_t = torch.from_numpy(x_temp_np).to(self.device)
        xe_t = torch.from_numpy(x_ent_np).to(self.device) if x_ent_np is not None else None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        h2d_ms = (time.perf_counter() - t9_0) * 1000.0

        # ── Stage 10: batch_size=1 model.eval() inference ─────────────────────
        t10_0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model(xt_t, xe_t)
            raw_logit = float(out.logits.reshape(-1)[0].item())
            raw_pred = float(out.urgency.reshape(-1)[0].item())
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inference_ms = (time.perf_counter() - t10_0) * 1000.0

        # ── Stage 11: Frozen calibration ──────────────────────────────────────
        t11_0 = time.perf_counter()
        cal_arr = self.calibrator.transform_arrays(
            raw_logits=np.array([raw_logit], dtype=np.float64),
            raw_predictions=np.array([raw_pred], dtype=np.float64),
        )
        cal_score = float(cal_arr[0])
        calibration_ms = (time.perf_counter() - t11_0) * 1000.0

        # ── Stage 12: Threshold evaluation (strictly before observing score) ──
        t12_0 = time.perf_counter()
        frozen_apt_tau = float(self.config.alarm_policy.score_threshold)
        if self._online_threshold is not None:
            tau_used = self._online_threshold.prepare_threshold_for_time(decision_time_s)
        else:
            tau_used = frozen_apt_tau
        bin_exc = 1 if cal_score >= tau_used else 0
        threshold_ms = (time.perf_counter() - t12_0) * 1000.0

        # ── Stage 13: Causal Firing Power, Hysteresis & Refractory ────────────
        t13_0 = time.perf_counter()
        step_idx = self._steps_in_seg
        self._fp_buf.append(bin_exc)
        denom = float(self._fp_steps) if self._fixed_denom else float(len(self._fp_buf))
        fp_val = float(sum(self._fp_buf)) / denom

        fp_on = float(self.config.alarm_policy.fp_thr_on)
        fp_off = float(self.config.alarm_policy.fp_thr_off)
        is_suppressed = False
        alarm_onset = False

        if self._alarm_state == 0:
            if step_idx <= self._suppress_until_step:
                is_suppressed = True
            elif fp_val >= fp_on and (step_idx + 1) >= self._min_warmup_steps:
                self._alarm_state = 1
                self._active_onset_step = step_idx
                alarm_onset = True
                self._active_episode = {
                    "episode_id": len(self._alarm_episodes) + 1,
                    "onset_decision_index": int(self._n_decisions_emitted),
                    "onset_decision_time": float(decision_time_s),
                    "onset_record_id": str(record_id),
                    "onset_segment_id": str(segment_id),
                    "last_active_decision_time": float(decision_time_s),
                    "n_active_windows": 1,
                    "deactivated_by_gap": False,
                }
        else:
            if fp_val < fp_off:
                if self._active_episode is not None:
                    ep = dict(self._active_episode)
                    ep["deactivation_decision_time"] = float(decision_time_s)
                    ep["termination_reason"] = "hysteresis_drop"
                    self._alarm_episodes.append(ep)
                    self._active_episode = None
                self._alarm_state = 0
                if self._supp_steps > 0:
                    if self._post_onset_supp and self._active_onset_step >= 0:
                        self._suppress_until_step = max(step_idx, self._active_onset_step + self._supp_steps)
                    else:
                        self._suppress_until_step = step_idx + self._supp_steps
                else:
                    self._suppress_until_step = -1
                self._active_onset_step = -1
            else:
                if self._active_episode is not None:
                    self._active_episode["last_active_decision_time"] = float(decision_time_s)
                    self._active_episode["n_active_windows"] = int(self._active_episode["n_active_windows"]) + 1

        self._steps_in_seg += 1

        ot_frozen: bool | None = None
        ot_reason: str | None = None
        if self._online_threshold is not None:
            ot_rcpt = self._online_threshold.observe_post_decision(
                decision_time_s=decision_time_s,
                score=cal_score,
                tau_used=tau_used,
                firing_power=fp_val,
                alarm_active=(self._alarm_state == 1),
                refractory_active=is_suppressed,
            )
            ot_frozen = ot_rcpt.frozen
            ot_reason = ot_rcpt.freeze_reason
        alarm_policy_ms = (time.perf_counter() - t13_0) * 1000.0

        # ── Stage 14: Emit decision record ────────────────────────────────────
        t14_0 = time.perf_counter()
        gap_triggered = bool(self._pending_gap_flag)
        self._pending_gap_flag = False
        emit_ms = (time.perf_counter() - t14_0) * 1000.0

        latency = StreamingStageLatency(
            ingest_ms=self._accum_stage_ms["ingest_ms"],
            channel_map_scale_ms=self._accum_stage_ms["channel_map_scale_ms"],
            gap_detect_ms=self._accum_stage_ms["gap_detect_ms"],
            causal_filter_ms=self._accum_stage_ms["causal_filter_ms"],
            resample_multiband_ms=self._accum_stage_ms["resample_multiband_ms"],
            ring_buffer_ms=self._accum_stage_ms["ring_buffer_ms"],
            entropy_ms=entropy_ms,
            normalize_stft_ms=normalize_stft_ms,
            h2d_ms=h2d_ms,
            inference_ms=inference_ms,
            calibration_ms=calibration_ms,
            threshold_ms=threshold_ms,
            alarm_policy_ms=alarm_policy_ms,
            emit_checkpoint_ms=emit_ms,
        )
        for k in self._accum_stage_ms:
            self._accum_stage_ms[k] = 0.0

        rec = StreamingDecisionRecord(
            decision_index=int(self._n_decisions_emitted),
            record_id=str(record_id),
            segment_id=str(segment_id),
            window_start_time_s=float(decision_time_s - float(self.config.window_s)),
            decision_time_s=float(decision_time_s),
            raw_logit=raw_logit,
            raw_prediction=raw_pred,
            calibrated_score=cal_score,
            threshold_used=float(tau_used),
            frozen_apt_threshold=frozen_apt_tau,
            binary_exceedance=int(bin_exc),
            firing_power=fp_val,
            alarm_active=int(self._alarm_state),
            alarm_onset_emitted=bool(alarm_onset),
            refractory_active=bool(is_suppressed),
            gap_reset_triggered=gap_triggered,
            online_threshold_frozen=ot_frozen,
            online_threshold_freeze_reason=ot_reason,
            stage_latency=latency,
            window_feature_checksum_sha256=win_checksum,
        )
        self._n_decisions_emitted += 1
        return rec

    def process_packet(
        self,
        packet: RawEEGStreamPacket | Mapping[str, Any],
    ) -> list[StreamingDecisionRecord]:
        """Ingest one chronological EEG chunk and emit all sample-exact `batch_size=1` decisions due."""
        # ── Stage 1: Input chunk ingestion & strict No-Oracle guard ───────────
        t1_0 = time.perf_counter()
        assert_no_oracle_fields(packet, context="CausalStreamingEngine.process_packet")
        pkt = (
            packet
            if isinstance(packet, RawEEGStreamPacket)
            else RawEEGStreamPacket.from_mapping(packet)
        )
        if abs(float(pkt.sfreq_hz) - float(self.config.sfreq_hz)) > 1e-3:
            raise ValueError(
                f"Packet sfreq_hz ({pkt.sfreq_hz}) != engine sfreq_hz ({self.config.sfreq_hz})."
            )
        self._accum_stage_ms["ingest_ms"] += (time.perf_counter() - t1_0) * 1000.0

        if pkt.n_samples == 0:
            return []

        # ── Stage 2: Canonical channel mapping & V -> uV ──────────────────────
        t2_0 = time.perf_counter()
        if self.channel_mapping_spec is not None:
            mapped, _ = apply_channel_mapping(
                pkt.samples_uv_or_volts,
                pkt.ch_names,
                self.channel_mapping_spec,
                sfreq=pkt.sfreq_hz,
                strict_sfreq=True,
                scale_from_volts=pkt.is_volts,
            )
            raw_uv = np.asarray(mapped, dtype=np.float64)
        else:
            raw_uv = np.asarray(pkt.samples_uv_or_volts, dtype=np.float64)
            if raw_uv.shape[0] != int(self.config.n_channels):
                raise ValueError(
                    f"Packet channels ({raw_uv.shape[0]}) != engine n_channels ({self.config.n_channels})."
                )
            if pkt.is_volts:
                raw_uv = raw_uv * 1e6
        self._accum_stage_ms["channel_map_scale_ms"] += (time.perf_counter() - t2_0) * 1000.0

        # ── Stage 3: Recording gap detector & state reset ─────────────────────
        t3_0 = time.perf_counter()
        pkt_start_t = float(pkt.physical_start_time_s)
        reset_rec = bool(self.config.alarm_policy.reset_on_record_boundary)
        if self._next_expected_time_s is not None:
            dt_gap = pkt_start_t - float(self._next_expected_time_s)
            if dt_gap < -1e-4:
                raise TimelineOrderError(
                    f"Out-of-order streaming packet: start={pkt_start_t:.6f}s < expected={self._next_expected_time_s:.6f}s"
                )
            rec_changed = bool(self._last_record_id) and (str(pkt.record_id) != self._last_record_id)
            seg_changed = bool(pkt.segment_id) and bool(self._last_segment_id) and (str(pkt.segment_id) != self._last_segment_id)
            gap_limit = max(float(self.config.gap_tolerance_s), 1.5 / float(self.config.sfreq_hz))
            if dt_gap > gap_limit or seg_changed or (reset_rec and rec_changed):
                self._reset_stream_segment_state(initial=False)
                self._seg_start_time_s = pkt_start_t
                self._pending_gap_flag = True
                self._n_gap_resets += 1
        else:
            self._seg_start_time_s = pkt_start_t

        self._last_record_id = str(pkt.record_id)
        if pkt.segment_id:
            self._last_segment_id = str(pkt.segment_id)
        self._accum_stage_ms["gap_detect_ms"] += (time.perf_counter() - t3_0) * 1000.0

        # ── Process chunk in exact trigger-aligned sub-slices so arbitrary chunk
        # lengths produce sample-exact identical windows & decisions! ─────────
        decisions: list[StreamingDecisionRecord] = []
        n_total = int(raw_uv.shape[1])
        pos = 0
        while pos < n_total:
            samples_until_emit = self._next_emit_sample_256 - self._samples_256_in_seg
            take = min(n_total - pos, max(1, samples_until_emit))
            sub_raw = raw_uv[:, pos : pos + take]

            # Stage 4: Causal stateful filtering (256 Hz)
            t4_0 = time.perf_counter()
            sub_filt_256 = self._filter_256_subchunk(sub_raw)
            self._accum_stage_ms["causal_filter_ms"] += (time.perf_counter() - t4_0) * 1000.0

            # Stage 5: Optional causal 2x decimation / 5-band causal filterbank
            t5_0 = time.perf_counter()
            sub_128_bb, sub_128_mb = self._resample_subchunk(sub_filt_256)
            if self.config.normalization_mode == "causal_ewma_zscore":
                if self.config.representation_mode == "raw_256hz":
                    sub_ring_256 = self._apply_causal_ewma_2d(sub_filt_256)
                    sub_ring_128_bb = sub_128_bb
                    sub_ring_128_mb = sub_128_mb
                elif self.config.representation_mode == "broadband_128hz" and sub_128_bb is not None:
                    sub_ring_256 = sub_filt_256
                    sub_ring_128_bb = self._apply_causal_ewma_2d(sub_128_bb)
                    sub_ring_128_mb = None
                elif self.config.representation_mode == "multiband_128hz" and sub_128_mb is not None:
                    sub_ring_256 = sub_filt_256
                    sub_ring_128_bb = None
                    sub_ring_128_mb = self._apply_causal_ewma_3d(sub_128_mb)
                else:
                    sub_ring_256 = sub_filt_256
                    sub_ring_128_bb = sub_128_bb
                    sub_ring_128_mb = sub_128_mb
            else:
                sub_ring_256 = sub_filt_256
                sub_ring_128_bb = sub_128_bb
                sub_ring_128_mb = sub_128_mb
            self._accum_stage_ms["resample_multiband_ms"] += (time.perf_counter() - t5_0) * 1000.0

            # Stage 6: Causal 10s ring buffer update
            t6_0 = time.perf_counter()
            self._push_ring_2d(self._ring_256, sub_ring_256)
            self._samples_256_in_seg += take
            if sub_ring_128_bb is not None and sub_ring_128_bb.shape[1] > 0:
                self._push_ring_2d(self._ring_128_bb, sub_ring_128_bb)
                self._samples_128_in_seg += int(sub_ring_128_bb.shape[1])
            if sub_ring_128_mb is not None and sub_ring_128_mb.shape[2] > 0:
                self._push_ring_3d(self._ring_128_mb, sub_ring_128_mb)
                self._samples_128_in_seg += int(sub_ring_128_mb.shape[2])
            self._accum_stage_ms["ring_buffer_ms"] += (time.perf_counter() - t6_0) * 1000.0

            pos += take

            if self._samples_256_in_seg == self._next_emit_sample_256:
                assert self._seg_start_time_s is not None
                t_dec = float(self._seg_start_time_s) + float(self._samples_256_in_seg) / float(self.config.sfreq_hz)
                dec_rec = self._emit_decision_from_current_ring(
                    record_id=pkt.record_id,
                    segment_id=pkt.segment_id or self._last_segment_id,
                    decision_time_s=t_dec,
                )
                decisions.append(dec_rec)
                self._next_emit_sample_256 += self._step_256_len

        self._next_expected_time_s = pkt_start_t + float(n_total) / float(self.config.sfreq_hz)
        return decisions

    def finalize_stream(self) -> tuple[dict[str, Any], ...]:
        """Close any open alarm episode cleanly at end of stream and return episode ledger."""
        if self._active_episode is not None:
            ep = dict(self._active_episode)
            ep["deactivation_decision_time"] = float(ep["last_active_decision_time"]) + float(self.config.step_s)
            ep["termination_reason"] = "stream_end"
            self._alarm_episodes.append(ep)
            self._active_episode = None
        return tuple(self._alarm_episodes)

    def save_stream_checkpoint(self, path: Path | str) -> dict[str, Any]:
        """Atomically persist complete SHA-256 verified engine state for bit-exact resume (`P06-D` Test 5)."""
        ckpt_json = Path(path)
        ckpt_json.parent.mkdir(parents=True, exist_ok=True)
        npz_path = ckpt_json.with_suffix(".state.npz")
        tmp_npz = npz_path.with_name(f".{npz_path.name}.tmp.{os.getpid()}.npz")
        tmp_json = ckpt_json.with_name(f".{ckpt_json.name}.tmp.{os.getpid()}")

        try:
            np.savez(
                tmp_npz,
                sos_main_zi=self._sos_main_zi,
                decim_bb_zi=self._decim_bb_zi,
                mb_sos_zi=self._mb_sos_zi,
                mb_decim_zi=self._mb_decim_zi,
                ring_256=self._ring_256,
                ring_128_bb=self._ring_128_bb,
                ring_128_mb=self._ring_128_mb,
                ewma_mean=self._ewma_mean,
                ewma_var=self._ewma_var,
            )
            os.replace(tmp_npz, npz_path)
            npz_sha = _sha256_file(npz_path)

            manifest = {
                "schema_version": STREAM_CHECKPOINT_SCHEMA_VERSION,
                "state_npz_filename": npz_path.name,
                "state_npz_sha256": npz_sha,
                "config": self.config.to_dict(),
                "scalars": {
                    "sos_main_initialized": bool(self._sos_main_initialized),
                    "decim_bb_phase": int(self._decim_bb_phase),
                    "mb_initialized": bool(self._mb_initialized),
                    "mb_decim_phase": int(self._mb_decim_phase),
                    "samples_256_in_seg": int(self._samples_256_in_seg),
                    "samples_128_in_seg": int(self._samples_128_in_seg),
                    "next_emit_sample_256": int(self._next_emit_sample_256),
                    "seg_start_time_s": self._seg_start_time_s,
                    "ewma_initialized": bool(self._ewma_initialized),
                    "fp_buf": [int(v) for v in self._fp_buf],
                    "steps_in_seg": int(self._steps_in_seg),
                    "alarm_state": int(self._alarm_state),
                    "suppress_until_step": int(self._suppress_until_step),
                    "active_onset_step": int(self._active_onset_step),
                    "n_decisions_emitted": int(self._n_decisions_emitted),
                    "last_record_id": self._last_record_id,
                    "last_segment_id": self._last_segment_id,
                    "next_expected_time_s": self._next_expected_time_s,
                    "pending_gap_flag": bool(self._pending_gap_flag),
                    "n_gap_resets": int(self._n_gap_resets),
                },
                "active_episode": self._active_episode,
                "alarm_episodes": self._alarm_episodes,
                "online_threshold_state": (
                    None if self._online_threshold is None else self._online_threshold.get_state()
                ),
            }
            payload_text = json.dumps(manifest, indent=2, sort_keys=True)
            tmp_json.write_text(payload_text, encoding="utf-8")
            os.replace(tmp_json, ckpt_json)
            manifest_sha = _sha256_file(ckpt_json)
            sidecar = ckpt_json.with_name(f"{ckpt_json.name}.sha256.json")
            sidecar.write_text(
                json.dumps(
                    {
                        "filename": ckpt_json.name,
                        "sha256": manifest_sha,
                        "state_npz_filename": npz_path.name,
                        "state_npz_sha256": npz_sha,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            return {
                "checkpoint_path": str(ckpt_json),
                "state_npz_path": str(npz_path),
                "checkpoint_sha256": manifest_sha,
                "state_npz_sha256": npz_sha,
            }
        except Exception:
            tmp_npz.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)
            raise

    def load_stream_checkpoint(self, path: Path | str) -> dict[str, Any]:
        """Verify SHA-256 checksums fail-closed and restore complete engine state bit-for-bit."""
        ckpt_json = Path(path)
        if not ckpt_json.is_file():
            raise FileNotFoundError(f"Stream checkpoint manifest not found: {ckpt_json}")

        sidecar = ckpt_json.with_name(f"{ckpt_json.name}.sha256.json")
        if sidecar.is_file():
            sc = json.loads(sidecar.read_text(encoding="utf-8"))
            actual_json_sha = _sha256_file(ckpt_json)
            if str(sc.get("sha256", "")) != actual_json_sha:
                raise ValueError(
                    f"Stream checkpoint JSON SHA-256 mismatch: expected={sc.get('sha256')} actual={actual_json_sha}"
                )

        manifest = json.loads(ckpt_json.read_text(encoding="utf-8"))
        npz_path = ckpt_json.parent / str(manifest["state_npz_filename"])
        if not npz_path.is_file():
            raise FileNotFoundError(f"Stream checkpoint array archive not found: {npz_path}")
        actual_npz_sha = _sha256_file(npz_path)
        expected_npz_sha = str(manifest["state_npz_sha256"])
        if actual_npz_sha != expected_npz_sha:
            raise ValueError(
                f"Stream checkpoint NPZ SHA-256 mismatch: expected={expected_npz_sha} actual={actual_npz_sha}"
            )

        with np.load(npz_path, allow_pickle=False) as arrs:
            self._sos_main_zi = np.array(arrs["sos_main_zi"], dtype=np.float64, copy=True)
            self._decim_bb_zi = np.array(arrs["decim_bb_zi"], dtype=np.float64, copy=True)
            self._mb_sos_zi = np.array(arrs["mb_sos_zi"], dtype=np.float64, copy=True)
            self._mb_decim_zi = np.array(arrs["mb_decim_zi"], dtype=np.float64, copy=True)
            self._ring_256 = np.array(arrs["ring_256"], dtype=np.float64, copy=True)
            self._ring_128_bb = np.array(arrs["ring_128_bb"], dtype=np.float64, copy=True)
            self._ring_128_mb = np.array(arrs["ring_128_mb"], dtype=np.float64, copy=True)
            self._ewma_mean = np.array(arrs["ewma_mean"], dtype=np.float64, copy=True)
            self._ewma_var = np.array(arrs["ewma_var"], dtype=np.float64, copy=True)

        sc_vals = manifest["scalars"]
        self._sos_main_initialized = bool(sc_vals["sos_main_initialized"])
        self._decim_bb_phase = int(sc_vals["decim_bb_phase"])
        self._mb_initialized = bool(sc_vals["mb_initialized"])
        self._mb_decim_phase = int(sc_vals["mb_decim_phase"])
        self._samples_256_in_seg = int(sc_vals["samples_256_in_seg"])
        self._samples_128_in_seg = int(sc_vals["samples_128_in_seg"])
        self._next_emit_sample_256 = int(sc_vals["next_emit_sample_256"])
        self._seg_start_time_s = (
            None if sc_vals["seg_start_time_s"] is None else float(sc_vals["seg_start_time_s"])
        )
        self._ewma_initialized = bool(sc_vals["ewma_initialized"])
        self._fp_buf = deque((int(v) for v in sc_vals["fp_buf"]), maxlen=self._fp_steps)
        self._steps_in_seg = int(sc_vals["steps_in_seg"])
        self._alarm_state = int(sc_vals["alarm_state"])
        self._suppress_until_step = int(sc_vals["suppress_until_step"])
        self._active_onset_step = int(sc_vals["active_onset_step"])
        self._n_decisions_emitted = int(sc_vals["n_decisions_emitted"])
        self._last_record_id = str(sc_vals["last_record_id"])
        self._last_segment_id = str(sc_vals["last_segment_id"])
        self._next_expected_time_s = (
            None
            if sc_vals["next_expected_time_s"] is None
            else float(sc_vals["next_expected_time_s"])
        )
        self._pending_gap_flag = bool(sc_vals["pending_gap_flag"])
        self._n_gap_resets = int(sc_vals["n_gap_resets"])

        self._active_episode = (
            None if manifest.get("active_episode") is None else dict(manifest["active_episode"])
        )
        self._alarm_episodes = [dict(ep) for ep in manifest.get("alarm_episodes", [])]
        ot_state = manifest.get("online_threshold_state")
        if ot_state is not None:
            if self._online_threshold is None:
                self._online_threshold = PastOnlyAdaptiveThresholdController.from_state(ot_state)
            else:
                self._online_threshold.load_state(ot_state)
        for k in self._accum_stage_ms:
            self._accum_stage_ms[k] = 0.0

        return {
            "restored_from": str(ckpt_json),
            "state_npz_sha256": actual_npz_sha,
            "n_decisions_emitted": int(self._n_decisions_emitted),
            "samples_256_in_seg": int(self._samples_256_in_seg),
        }


def summarize_streaming_benchmark(
    *,
    engine: CausalStreamingEngine,
    decisions: Sequence[StreamingDecisionRecord],
    pacing_mode: str,
    pacing_speedup_factor: float,
    wall_elapsed_s: float,
    dropped_windows: int = 0,
    total_stream_duration_s: float | None = None,
) -> dict[str, Any]:
    """Build explicit `P06-I` latency-budget & deadline report from `batch_size=1` decisions."""
    totals = np.asarray([d.stage_latency.total_compute_ms for d in decisions], dtype=np.float64)
    deadline_ms = float(engine.config.deadline_ms)
    n_dec = len(decisions)
    misses = int(np.sum(totals > deadline_ms)) if n_dec > 0 else 0

    stage_keys = (
        "ingest_ms",
        "channel_map_scale_ms",
        "gap_detect_ms",
        "causal_filter_ms",
        "resample_multiband_ms",
        "ring_buffer_ms",
        "entropy_ms",
        "normalize_stft_ms",
        "h2d_ms",
        "inference_ms",
        "calibration_ms",
        "threshold_ms",
        "alarm_policy_ms",
        "emit_checkpoint_ms",
    )
    per_stage: dict[str, dict[str, float]] = {}
    for sk in stage_keys:
        arr = np.asarray([getattr(d.stage_latency, sk) for d in decisions], dtype=np.float64)
        per_stage[sk] = {
            "mean_ms": float(np.mean(arr)) if n_dec else 0.0,
            "median_ms": float(np.median(arr)) if n_dec else 0.0,
            "p95_ms": float(np.percentile(arr, 95.0)) if n_dec else 0.0,
            "max_ms": float(np.max(arr)) if n_dec else 0.0,
        }

    stream_dur = (
        float(total_stream_duration_s)
        if total_stream_duration_s is not None
        else (float(n_dec) * float(engine.config.step_s))
    )
    return {
        "batch_size": 1,
        "device": str(engine.device),
        "representation_mode": engine.config.representation_mode,
        "use_entropy": bool(engine.config.use_entropy),
        "threshold_mode": engine.config.threshold_mode,
        "pacing_mode": pacing_mode,
        "pacing_speedup_factor": float(pacing_speedup_factor),
        "n_decisions": int(n_dec),
        "total_stream_duration_s": float(stream_dur),
        "wall_elapsed_s": float(wall_elapsed_s),
        "realtime_factor_x": (float(stream_dur) / max(float(wall_elapsed_s), 1e-9)),
        "latency_budget_separation": {
            "initial_10s_window_acquisition_s": float(engine.config.window_s),
            "filter_warmup_s": float(engine.filter_warmup_s),
            "filter_group_delay_ms": float(engine.filter_group_delay_ms),
            "decision_interval_s": float(engine.config.step_s),
            "firing_power_accumulation_s": float(engine.firing_power_accumulation_s),
            "processing_compute_latency_ms": {
                "mean_ms": float(np.mean(totals)) if n_dec else 0.0,
                "median_ms": float(np.median(totals)) if n_dec else 0.0,
                "p95_ms": float(np.percentile(totals, 95.0)) if n_dec else 0.0,
                "p99_ms": float(np.percentile(totals, 99.0)) if n_dec else 0.0,
                "max_ms": float(np.max(totals)) if n_dec else 0.0,
            },
        },
        "deadline_ms": deadline_ms,
        "deadline_misses_gt_5000ms": int(misses),
        "dropped_windows": int(dropped_windows),
        "realtime_deadline_pass": bool(misses == 0 and dropped_windows == 0),
        "stage_breakdown_ms": per_stage,
    }


def run_streaming_benchmark(
    *,
    engine: CausalStreamingEngine,
    packets: Iterable[RawEEGStreamPacket],
    pacing_mode: str = "accelerated",  # "accelerated" | "wall_clock_paced"
    pacing_speedup_factor: float = 1.0,
    warmup_decisions_excluded: int = 0,
) -> tuple[list[StreamingDecisionRecord], dict[str, Any]]:
    """Run `batch_size=1` streaming replay in accelerated or wall-clock paced mode (`P06-I`)."""
    if pacing_mode not in {"accelerated", "wall_clock_paced"}:
        raise ValueError(f"Unsupported pacing_mode={pacing_mode!r}")
    if float(pacing_speedup_factor) <= 0.0:
        raise ValueError(f"pacing_speedup_factor must be > 0, got {pacing_speedup_factor}")

    all_decisions: list[StreamingDecisionRecord] = []
    t_wall_0 = time.perf_counter()
    first_pkt_t: float | None = None
    last_pkt_end_t: float | None = None
    dropped = 0

    for pkt in packets:
        if first_pkt_t is None:
            first_pkt_t = float(pkt.physical_start_time_s)
        if pacing_mode == "wall_clock_paced":
            # Wait until simulated wall-clock arrival of the end of this EEG packet.
            target_wall = (float(pkt.physical_end_time_s) - first_pkt_t) / float(pacing_speedup_factor)
            now_rel = time.perf_counter() - t_wall_0
            sleep_s = target_wall - now_rel
            if sleep_s > 0.0:
                time.sleep(sleep_s)
        emitted = engine.process_packet(pkt)
        all_decisions.extend(emitted)
        last_pkt_end_t = float(pkt.physical_end_time_s)

    wall_elapsed_s = time.perf_counter() - t_wall_0
    engine.finalize_stream()
    measured = all_decisions[int(warmup_decisions_excluded) :] if warmup_decisions_excluded > 0 else all_decisions
    stream_dur = (
        max(0.0, float(last_pkt_end_t - first_pkt_t))
        if (first_pkt_t is not None and last_pkt_end_t is not None)
        else 0.0
    )
    report = summarize_streaming_benchmark(
        engine=engine,
        decisions=measured,
        pacing_mode=pacing_mode,
        pacing_speedup_factor=pacing_speedup_factor,
        wall_elapsed_s=wall_elapsed_s,
        dropped_windows=dropped,
        total_stream_duration_s=stream_dur,
    )
    return all_decisions, report
