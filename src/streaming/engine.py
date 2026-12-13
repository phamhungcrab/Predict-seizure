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
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.signal import butter, firwin, group_delay, iirnotch, lfilter, sosfilt, sosfilt_zi, tf2sos
import torch
import yaml

from src.data.channels import apply_channel_mapping
from src.data.manifest import compute_dataset_fingerprint, read_records_json
from src.data.schema import ChannelMappingSpec, TARGET_AND_ORACLE_FIELDS
from src.evaluation.alarm_policy import AlarmPolicyConfig
from src.evaluation.calibration import (
    BaseScoreCalibrator,
    IdentityCalibrator,
    MonotonicPlattCalibrator,
    TemperatureScalingCalibrator,
)
from src.evaluation.validator import TimelineOrderError
from src.models import build_model_from_config
from src.preprocessing.causal_dsp import (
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
    build_causal_filter_chain,
    normalize_multiband_window_end,
)
from src.preprocessing.entropy import EntropyConfig, compute_entropy_batch_fast, warmup_entropy_jit
from src.streaming.online_threshold import (
    OnlineThresholdConfig,
    PastOnlyAdaptiveThresholdController,
)
from src.training.checkpoints import (
    CheckpointMode,
    checkpoint_sha256_sidecar_path,
    load_checkpoint_with_mode,
    verify_checkpoint_integrity,
)
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.datasets import RobustEntropyNormalizer, per_window_zscore_2d
from src.training.identity import (
    ArtifactIdentityContract,
    compute_model_fingerprint,
    compute_preprocessing_fingerprint,
    compute_seed_fingerprint,
)

STREAM_CHECKPOINT_SCHEMA_VERSION: str = "6.1.0"
_STREAM_GEN_RE = re.compile(r"^stream_gen_(\d+)\.ckpt\.json$")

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


class StreamCheckpointIntegrityError(ValueError):
    """Raised fail-closed when a stream checkpoint fails integrity, identity, or continuity checks."""


class TrainedFoldContractError(ValueError):
    """Raised fail-closed when a trained fold directory lacks verified weights, config, or eval artifacts."""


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


def _sha256_canonical_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_model_state_dict(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for name in sorted(sd.keys()):
        t = sd[name].detach().cpu().contiguous()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode("utf-8"))
        arr = t.numpy()
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _write_bytes_atomic(path: Path, data: bytes) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        return hashlib.sha256(data).hexdigest(), len(data)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> tuple[str, int]:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    return _write_bytes_atomic(path, text.encode("utf-8"))


def _parse_threshold_value(raw: Any, *, field_name: str = "selected_score_threshold") -> float:
    if raw is None:
        raise TrainedFoldContractError(f"Missing required threshold field '{field_name}' (no fallback allowed).")
    if isinstance(raw, str):
        tok = raw.strip().lower()
        if tok in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        try:
            val = float(tok)
        except ValueError as exc:
            raise TrainedFoldContractError(f"Non-numeric threshold '{field_name}': {raw!r}") from exc
    else:
        val = float(raw)
    if math.isnan(val):
        raise TrainedFoldContractError(f"NaN threshold in '{field_name}' is invalid.")
    return val


def _canonical_filter_family_for_dsp(filter_family: str) -> str:
    fam = str(filter_family).strip().lower()
    if fam in (
        FILTER_FAMILY_MINPHASE_FIR_V1,
        "scipy_minphase_fir_same_mag_v1",
        "mne_minimum_phase_fir",
        "minphase_fir",
    ):
        return FILTER_FAMILY_MINPHASE_FIR_V1
    if fam in (FILTER_FAMILY_SOS_IIR_V1, "scipy_sosfilt_stateful_v1", "sos_iir"):
        return FILTER_FAMILY_SOS_IIR_V1
    return str(filter_family).strip()


def _canonical_init_mode_for_dsp(init_mode: str) -> str:
    norm = str(init_mode).strip().lower()
    if norm in ("first_observed_sample_step_free", "first_sample_step_free"):
        return "first_sample_step_free"
    if norm == "zero_state":
        return "zero_state"
    raise ValueError(f"Unsupported filter_init_mode={init_mode!r}")


def _load_verified_eval_artifact_json(json_path: Path, *, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail-closed loader requiring both JSON artifact and verified `.sha256.json` sidecar."""
    if not json_path.is_file():
        raise TrainedFoldContractError(f"Required {label} artifact missing: {json_path}")
    sidecar_path = json_path.with_name(f"{json_path.name}.sha256.json")
    if not sidecar_path.is_file():
        raise TrainedFoldContractError(f"Required {label} SHA-256 sidecar missing: {sidecar_path}")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainedFoldContractError(f"Corrupt {label} sidecar '{sidecar_path}': {exc}") from exc
    if not isinstance(sidecar, Mapping):
        raise TrainedFoldContractError(f"Malformed {label} sidecar '{sidecar_path}'.")
    exp_sha = str(sidecar.get("sha256", "")).strip().lower()
    if not exp_sha:
        raise TrainedFoldContractError(f"{label} sidecar missing 'sha256': {sidecar_path}")
    actual_sha = _sha256_file(json_path).lower()
    if actual_sha != exp_sha:
        raise TrainedFoldContractError(
            f"{label} SHA-256 mismatch for '{json_path.name}': expected={exp_sha}, actual={actual_sha}."
        )
    exp_bytes = sidecar.get("byte_size")
    if exp_bytes is not None and int(json_path.stat().st_size) != int(exp_bytes):
        raise TrainedFoldContractError(
            f"{label} byte_size mismatch for '{json_path.name}': expected={exp_bytes}, actual={json_path.stat().st_size}."
        )
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainedFoldContractError(f"Corrupt {label} JSON '{json_path}': {exc}") from exc
    if not isinstance(payload, dict):
        raise TrainedFoldContractError(f"Malformed {label} JSON '{json_path}': expected object.")
    return payload, dict(sidecar)


def _extract_model_attr(model: torch.nn.Module, attr_name: str, fallback: Any = None) -> Any:
    """Resolve a semantic attribute from a model or its nested `.config` / `.cfg` dataclass."""
    direct = getattr(model, attr_name, None)
    if direct is not None:
        return direct
    for container_name in ("config", "cfg"):
        container = getattr(model, container_name, None)
        if container is None:
            continue
        if isinstance(container, Mapping) and attr_name in container:
            return container[attr_name]
        val = getattr(container, attr_name, None)
        if val is not None:
            return val
    return fallback


def _reconstruct_calibrator_from_dict(cal_dict: Mapping[str, Any]) -> BaseScoreCalibrator:
    """Reconstruct exact fitted (or abstained/passthrough) BaseScoreCalibrator fail-closed."""
    method = str(cal_dict.get("method", "")).strip().lower()
    status = str(cal_dict.get("status", "")).strip().upper()
    params = dict(cal_dict.get("params") or {})
    if status not in ("FITTED", "PASSTHROUGH", "ABSTAINED"):
        raise TrainedFoldContractError(
            f"Refusing to reconstruct calibrator with invalid status={status!r} (method={method!r})."
        )
    if method in ("raw_urgency", "identity", "none"):
        cal: BaseScoreCalibrator = IdentityCalibrator()
        cal.status = status if status in ("PASSTHROUGH", "FITTED") else "PASSTHROUGH"
        cal.fit_role = str(cal_dict.get("fit_role", ""))
        cal.sph_mode = str(cal_dict.get("sph_mode", "exclude"))
        cal.fitted_window_ids_sha256 = str(cal_dict.get("fitted_window_ids_sha256", ""))
        cal.params = params or {"identity": True}
        return cal

    if method == "temperature_scaling":
        t_min = float(params.get("t_min", 0.05))
        t_max = float(params.get("t_max", 20.0))
        min_n = int(params.get("min_class_n", 30))
        cal_t = TemperatureScalingCalibrator(min_class_n=min_n, t_min=t_min, t_max=t_max)
        cal_t.status = status
        cal_t.abstention_reason = cal_dict.get("abstention_reason")
        cal_t.fit_role = str(cal_dict.get("fit_role", ""))
        cal_t.sph_mode = str(cal_dict.get("sph_mode", "exclude"))
        cal_t.fitted_window_ids_sha256 = str(cal_dict.get("fitted_window_ids_sha256", ""))
        cal_t.params = params
        if status == "FITTED":
            raw_temp = params.get("temperature")
            if raw_temp is None or not math.isfinite(float(raw_temp)) or float(raw_temp) <= 0.0:
                raise TrainedFoldContractError(
                    f"Fitted temperature_scaling calibrator missing valid temperature > 0: {raw_temp!r}"
                )
            cal_t.temperature = float(raw_temp)
        else:
            cal_t.temperature = None
        return cal_t

    if method == "monotonic_platt":
        min_n = int(params.get("min_class_n", 30))
        min_rng = float(params.get("min_calibrated_range", 0.05))
        l2_reg = float(params.get("l2_reg", 1e-6))
        cal_p = MonotonicPlattCalibrator(
            min_class_n=min_n,
            min_calibrated_range=min_rng,
            l2_reg=l2_reg,
        )
        cal_p.status = status
        cal_p.abstention_reason = cal_dict.get("abstention_reason")
        cal_p.fit_role = str(cal_dict.get("fit_role", ""))
        cal_p.sph_mode = str(cal_dict.get("sph_mode", "exclude"))
        cal_p.fitted_window_ids_sha256 = str(cal_dict.get("fitted_window_ids_sha256", ""))
        cal_p.params = params
        if status == "FITTED":
            a_raw, b_raw = params.get("a"), params.get("b")
            if a_raw is None or b_raw is None or not (math.isfinite(float(a_raw)) and math.isfinite(float(b_raw))):
                raise TrainedFoldContractError(f"Fitted monotonic_platt missing finite (a, b): {params}")
            if float(a_raw) <= 0.0:
                raise TrainedFoldContractError(f"Fitted monotonic_platt has non-positive slope a={a_raw}")
            cal_p.slope_a = float(a_raw)
            cal_p.intercept_b = float(b_raw)
        else:
            cal_p.slope_a = None
            cal_p.intercept_b = None
        return cal_p

    raise TrainedFoldContractError(f"Unsupported persisted calibration method={method!r}.")


def _reconstruct_alarm_policy_from_threshold_result(thr_sel: Mapping[str, Any]) -> AlarmPolicyConfig:
    """Reconstruct exact AlarmPolicyConfig from verified APT/LTT threshold_selection dict."""
    tau = _parse_threshold_value(thr_sel.get("selected_score_threshold"), field_name="selected_score_threshold")
    pol_raw = thr_sel.get("alarm_policy_config")
    if not isinstance(pol_raw, Mapping):
        raise TrainedFoldContractError("threshold_selection missing required 'alarm_policy_config' mapping.")
    pol_tau = _parse_threshold_value(pol_raw.get("score_threshold"), field_name="alarm_policy_config.score_threshold")
    if math.isinf(tau) != math.isinf(pol_tau) or (not math.isinf(tau) and abs(tau - pol_tau) > 1e-12):
        raise TrainedFoldContractError(
            f"Threshold conflict inside threshold_selection: selected_score_threshold={tau!r} "
            f"!= alarm_policy_config.score_threshold={pol_tau!r}."
        )
    return AlarmPolicyConfig(
        score_threshold=tau,
        fp_thr_on=float(pol_raw["fp_thr_on"]),
        fp_thr_off=float(pol_raw["fp_thr_off"]),
        fp_window_s=float(pol_raw["fp_window_s"]),
        step_s=float(pol_raw["step_s"]),
        suppression_s=float(pol_raw["suppression_s"]),
        suppression_anchor=str(pol_raw.get("suppression_anchor", "post_deactivation")),
        gap_factor=float(pol_raw.get("gap_factor", 1.5)),
        fp_warmup_policy=str(pol_raw.get("fp_warmup_policy", "fixed_denominator")),
        reset_on_record_boundary=bool(pol_raw.get("reset_on_record_boundary", False)),
    )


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
    representation_mode: str = "raw_256hz"  # "raw_256hz" | "broadband_128hz" | "raw_128hz" | "multiband_128hz"
    use_entropy: bool = False
    entropy_iqr_clip: float | None = None
    filter_family: str = "scipy_sosfilt_iir_butter4_notch_v1"
    filter_init_mode: str = "first_observed_sample_step_free"  # or "first_sample_step_free" | "zero_state"
    l_freq_hz: float = 0.5
    h_freq_hz: float = 70.0
    butter_order: int = 4
    notch_freqs_hz: tuple[float, ...] = (50.0, 60.0)
    notch_q: float = 30.0
    decimator_numtaps: int = 41
    decimator_cutoff_norm: float = 0.4375  # 56.0 / (256.0 / 2) = 0.4375 matching CausalPolyphaseDecimator2x
    decimator_cutoff_hz: float = 56.0
    use_canonical_cache_dsp: bool = True
    normalization_mode: str = "window_end_zscore"  # "window_end_zscore" | "causal_ewma_zscore" | "none"
    ewma_norm_alpha: float = 0.002  # Legacy fallback only when use_canonical_cache_dsp=False
    ewma_tau_s: float = 30.0
    ewma_eps: float = 1e-6
    ewma_clip_z: float | None = 10.0
    ewma_min_warmup_samples: int = 16
    per_window_zscore_after_temporal: bool | None = None
    fp32_layer_quantization: bool = True
    carry_state_across_records: bool = True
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
    capture_debug_tensors: bool = False

    def __post_init__(self) -> None:
        if int(self.n_channels) < 1:
            raise ValueError(f"n_channels must be >= 1, got {self.n_channels}")
        if float(self.sfreq_hz) <= 0.0:
            raise ValueError(f"sfreq_hz must be > 0, got {self.sfreq_hz}")
        if float(self.window_s) <= 0.0 or float(self.step_s) <= 0.0:
            raise ValueError("window_s and step_s must be > 0.")
        if self.representation_mode not in {"raw_256hz", "broadband_128hz", "raw_128hz", "multiband_128hz"}:
            raise ValueError(f"Unsupported representation_mode={self.representation_mode!r}")
        if self.normalization_mode not in {"window_end_zscore", "causal_ewma_zscore", "none"}:
            raise ValueError(f"Unsupported normalization_mode={self.normalization_mode!r}")
        if self.filter_init_mode not in {"zero_state", "first_observed_sample_step_free", "first_sample_step_free"}:
            raise ValueError(f"Unsupported filter_init_mode={self.filter_init_mode!r}")
        if self.threshold_mode not in {"frozen_apt", "past_only_adaptive"}:
            raise ValueError(f"Unsupported threshold_mode={self.threshold_mode!r}")
        if float(self.ewma_tau_s) <= 0.0:
            raise ValueError(f"ewma_tau_s must be > 0, got {self.ewma_tau_s}")
        if float(self.ewma_eps) <= 0.0:
            raise ValueError(f"ewma_eps must be > 0, got {self.ewma_eps}")
        if self.ewma_clip_z is not None and float(self.ewma_clip_z) <= 0.0:
            raise ValueError(f"ewma_clip_z must be > 0 or None, got {self.ewma_clip_z}")
        if int(self.ewma_min_warmup_samples) < 1:
            raise ValueError(f"ewma_min_warmup_samples must be >= 1, got {self.ewma_min_warmup_samples}")

    @property
    def normalized_representation_mode(self) -> str:
        return "broadband_128hz" if self.representation_mode == "raw_128hz" else self.representation_mode

    @property
    def effective_per_window_zscore_after_temporal(self) -> bool:
        if self.per_window_zscore_after_temporal is not None:
            return bool(self.per_window_zscore_after_temporal)
        return bool(self.normalization_mode == "window_end_zscore")

    @property
    def window_samples_256(self) -> int:
        return int(round(float(self.window_s) * float(self.sfreq_hz)))

    @property
    def step_samples_256(self) -> int:
        return int(round(float(self.step_s) * float(self.sfreq_hz)))

    @property
    def effective_model_sfreq_hz(self) -> float:
        return float(self.sfreq_hz) if self.normalized_representation_mode == "raw_256hz" else float(self.sfreq_hz) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_channels": int(self.n_channels),
            "sfreq_hz": float(self.sfreq_hz),
            "window_s": float(self.window_s),
            "step_s": float(self.step_s),
            "representation_mode": self.representation_mode,
            "normalized_representation_mode": self.normalized_representation_mode,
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
            "decimator_cutoff_hz": float(self.decimator_cutoff_hz),
            "use_canonical_cache_dsp": bool(self.use_canonical_cache_dsp),
            "normalization_mode": self.normalization_mode,
            "ewma_norm_alpha": float(self.ewma_norm_alpha),
            "ewma_tau_s": float(self.ewma_tau_s),
            "ewma_eps": float(self.ewma_eps),
            "ewma_clip_z": None if self.ewma_clip_z is None else float(self.ewma_clip_z),
            "ewma_min_warmup_samples": int(self.ewma_min_warmup_samples),
            "per_window_zscore_after_temporal": self.per_window_zscore_after_temporal,
            "effective_per_window_zscore_after_temporal": self.effective_per_window_zscore_after_temporal,
            "fp32_layer_quantization": bool(self.fp32_layer_quantization),
            "carry_state_across_records": bool(self.carry_state_across_records),
            "gap_tolerance_s": float(self.gap_tolerance_s),
            "alarm_policy": self.alarm_policy.to_dict(),
            "threshold_mode": self.threshold_mode,
            "online_threshold_config": (
                None if self.online_threshold_config is None else self.online_threshold_config.to_dict()
            ),
            "device": self.device,
            "deadline_ms": float(self.deadline_ms),
            "record_window_checksums": bool(self.record_window_checksums),
            "capture_debug_tensors": bool(self.capture_debug_tensors),
        }

    def semantic_fingerprint(self) -> str:
        """Device-independent SHA-256 over all DSP, windowing, normalization, and threshold settings."""
        d = self.to_dict()
        d.pop("device", None)
        d.pop("deadline_ms", None)
        d.pop("record_window_checksums", None)
        d.pop("capture_debug_tensors", None)
        return _sha256_canonical_json(d)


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
        trained_provenance: Mapping[str, Any] | None = None,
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

        self._model_state_dict_sha256: str = _sha256_model_state_dict(self.model)
        self.trained_provenance: dict[str, Any] = (
            dict(trained_provenance)
            if trained_provenance is not None
            else {
                "weight_mode": "engineering_random_init",
                "predictive_claims_valid": False,
                "checkpoint_sha256": None,
                "model_fingerprint": None,
                "state_dict_sha256": self._model_state_dict_sha256,
            }
        )
        self.trained_provenance.setdefault("state_dict_sha256", self._model_state_dict_sha256)

        # ── Build deterministic causal DSP kernels (float64) ──────────────────
        self._n_bands: int = len(CANONICAL_FIVE_BANDS_HZ)
        canonical_init = _canonical_init_mode_for_dsp(config.filter_init_mode)
        canonical_fam = _canonical_filter_family_for_dsp(config.filter_family)
        self._use_canonical_dsp: bool = bool(config.use_canonical_cache_dsp)

        self._filter_chain: CausalSOSFilterChain | CausalMinimumPhaseFIRChain | None = None
        self._decimator: CausalPolyphaseDecimator2x | None = None
        self._mb_bank: CausalMultibandFilterbank | None = None
        self._online_normalizer: CausalOnlineNormalizer | None = None

        if self._use_canonical_dsp:
            f_cfg = CausalFilterConfig(
                sfreq=float(config.sfreq_hz),
                hp_hz=float(config.l_freq_hz),
                lp_hz=float(config.h_freq_hz),
                bandpass_order=int(config.butter_order),
                notch_freqs=tuple(float(v) for v in config.notch_freqs_hz),
                notch_q=float(config.notch_q),
                init_mode=canonical_init,
                filter_family=canonical_fam,
            )
            self._filter_chain = build_causal_filter_chain(f_cfg, n_channels=int(config.n_channels))
            dec_cfg = CausalDecimatorConfig(
                input_sfreq=float(config.sfreq_hz),
                decimation_factor=2,
                numtaps=int(config.decimator_numtaps),
                cutoff_hz=float(config.decimator_cutoff_hz),
                window="hamming",
                init_mode=canonical_init,
            )
            self._decimator = CausalPolyphaseDecimator2x(dec_cfg, n_channels=int(config.n_channels))
            mb_cfg = CausalMultibandConfig(
                sfreq=float(config.sfreq_hz),
                bands=CANONICAL_FIVE_BANDS_HZ,
                band_filter_order=int(config.butter_order),
                ds_factor=2,
                decimator_numtaps=int(config.decimator_numtaps),
                decimator_cutoff_hz=float(config.decimator_cutoff_hz),
                init_mode=canonical_init,
                zscore_eps=float(config.ewma_eps),
            )
            self._mb_bank = CausalMultibandFilterbank(mb_cfg, n_channels=int(config.n_channels))
            if config.normalization_mode == "causal_ewma_zscore":
                on_cfg = CausalOnlineNormalizerConfig(
                    mode="ewma",
                    sfreq=float(config.effective_model_sfreq_hz),
                    ewma_tau_s=float(config.ewma_tau_s),
                    eps=float(config.ewma_eps),
                    clip_z=config.ewma_clip_z,
                    min_warmup_samples=int(config.ewma_min_warmup_samples),
                )
                self._online_normalizer = CausalOnlineNormalizer(on_cfg)

            if isinstance(self._filter_chain, CausalSOSFilterChain):
                self._sos_main = self._filter_chain.sos
                self._sos_main_zi_unit = sosfilt_zi(self._sos_main)
                self._filter_group_delay_ms, self._filter_warmup_s = _measure_sos_group_delay_and_warmup(
                    self._sos_main, sfreq_hz=config.sfreq_hz
                )
            else:
                self._sos_main = _build_causal_sos_cascade(
                    sfreq_hz=config.sfreq_hz,
                    l_freq_hz=config.l_freq_hz,
                    h_freq_hz=config.h_freq_hz,
                    butter_order=config.butter_order,
                    notch_freqs_hz=config.notch_freqs_hz,
                    notch_q=config.notch_q,
                )
                self._sos_main_zi_unit = sosfilt_zi(self._sos_main)
                # Compute group delay / warmup directly from the FIR chain impulse response.
                comb_k = self._filter_chain.combined_kernel()
                peak_k = float(np.max(np.abs(comb_k))) + 1e-12
                above_k = np.where(np.abs(comb_k) >= 0.01 * peak_k)[0]
                self._filter_warmup_s = float(above_k[-1] + 1) / float(config.sfreq_hz) if len(above_k) > 0 else 0.0
                self._filter_group_delay_ms = float(np.argmax(np.abs(comb_k))) * 1000.0 / float(config.sfreq_hz)

            self._decim_fir = self._decimator.kernel
            self._n_decim_zi = len(self._decim_fir) - 1
            self._multiband_sos = self._mb_bank.band_sos
            self._multiband_zi_unit = tuple(sosfilt_zi(s) for s in self._multiband_sos)
            self._filter_coefficients_sha256: str = _sha256_canonical_json(
                {
                    "dsp_mode": "canonical_cache_dsp",
                    "main_filter_sha256": self._filter_chain.coefficients_sha256,
                    "decimator_sha256": self._decimator.coefficients_sha256,
                    "multiband_sha256": self._mb_bank.coefficients_sha256,
                }
            )
        else:
            self._sos_main = _build_causal_sos_cascade(
                sfreq_hz=config.sfreq_hz,
                l_freq_hz=config.l_freq_hz,
                h_freq_hz=config.h_freq_hz,
                butter_order=config.butter_order,
                notch_freqs_hz=config.notch_freqs_hz,
                notch_q=config.notch_q,
            )
            self._sos_main_zi_unit = sosfilt_zi(self._sos_main)  # [n_sec, 2]
            self._filter_group_delay_ms, self._filter_warmup_s = _measure_sos_group_delay_and_warmup(
                self._sos_main, sfreq_hz=config.sfreq_hz
            )
            self._decim_fir = _build_causal_decimator_fir_2x(
                numtaps=config.decimator_numtaps,
                cutoff_norm=config.decimator_cutoff_norm,
            )
            self._n_decim_zi = len(self._decim_fir) - 1
            self._multiband_sos = _build_causal_multiband_sos(
                sfreq_hz=config.sfreq_hz,
                bands_hz=CANONICAL_FIVE_BANDS_HZ,
                butter_order=config.butter_order,
            )
            self._multiband_zi_unit = tuple(sosfilt_zi(s) for s in self._multiband_sos)
            h_legacy = hashlib.sha256()
            h_legacy.update(np.ascontiguousarray(self._sos_main, dtype="<f8").tobytes())
            h_legacy.update(np.ascontiguousarray(self._decim_fir, dtype="<f8").tobytes())
            for s_mb in self._multiband_sos:
                h_legacy.update(np.ascontiguousarray(s_mb, dtype="<f8").tobytes())
            self._filter_coefficients_sha256 = h_legacy.hexdigest()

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
        self._total_samples_256_ingested: int = 0
        self._last_packet_end_sample: int | None = None
        self._last_packet_end_time_s: float | None = None
        self._pending_gap_flag: bool = False
        self._n_gap_resets: int = 0
        self._alarm_episodes: list[dict[str, Any]] = []
        self._active_episode: dict[str, Any] | None = None
        self.last_decision_debug: dict[str, Any] | None = None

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

    @classmethod
    def from_trained_fold(
        cls,
        fold_dir: Path | str,
        *,
        train_config_path: Path | str | None = None,
        eval_config_path: Path | str | None = None,
        split_manifest_path: Path | str | None = None,
        cache_root: Path | str | None = None,
        threshold_method: str = "apt",
        device: str = "cpu",
        channel_mapping_spec: ChannelMappingSpec | None = None,
        record_window_checksums: bool = False,
        capture_debug_tensors: bool = False,
    ) -> tuple[CausalStreamingEngine, dict[str, Any]]:
        """Fail-closed factory loading verified trained weights, calibrator, and APT/LTT threshold."""
        method_norm = str(threshold_method).strip().lower()
        if method_norm not in ("apt", "ltt", "ltt_heuristic"):
            raise ValueError(
                f"Unsupported threshold_method={threshold_method!r}; expected one of ('apt', 'ltt', 'ltt_heuristic')."
            )

        fold_path = Path(fold_dir)
        if not fold_path.is_dir():
            raise TrainedFoldContractError(f"Trained fold directory does not exist: {fold_path}")

        # 1. Verify best_inner_val.pt + .sha256.json sidecar fail-closed (NEVER fall back to random weights)
        best_ckpt = fold_path / "checkpoints" / "best_inner_val.pt"
        ckpt_sidecar = checkpoint_sha256_sidecar_path(best_ckpt)
        if not best_ckpt.is_file():
            raise TrainedFoldContractError(f"Trained checkpoint missing: {best_ckpt}")
        if not ckpt_sidecar.is_file():
            raise TrainedFoldContractError(f"Trained checkpoint SHA-256 sidecar missing: {ckpt_sidecar}")
        try:
            ckpt_integrity = verify_checkpoint_integrity(best_ckpt)
        except Exception as exc:
            raise TrainedFoldContractError(f"Trained checkpoint integrity verification failed: {exc}") from exc
        ckpt_sha256 = str(ckpt_integrity.get("payload_sha256") or _sha256_file(best_ckpt))

        raw_probe = torch.load(best_ckpt, map_location="cpu", weights_only=True)
        if not isinstance(raw_probe, Mapping):
            raise TrainedFoldContractError(f"Malformed checkpoint payload in {best_ckpt}")
        ckpt_extra = dict(raw_probe.get("extra_metadata") or {})
        ckpt_model_cfg = dict(ckpt_extra.get("model_cfg") or {})
        ckpt_fold_id = int(raw_probe["fold_id"])
        ckpt_dataset_fp = str(raw_probe["dataset_fingerprint"])
        ckpt_split_fp = str(raw_probe["split_fingerprint"])
        ckpt_config_fp = str(raw_probe["config_fingerprint"])

        # 2. Resolve effective training YAML config fail-closed
        resolved_cfg_path: Path | None = None
        if train_config_path is not None:
            cand = Path(train_config_path)
            if not cand.is_file():
                raise TrainedFoldContractError(f"Explicit train_config_path not found: {cand}")
            resolved_cfg_path = cand
        else:
            for cand in (
                fold_path / "effective_config.yaml",
                fold_path / "effective_train_config.yaml",
                fold_path.parent / "effective_experiment_config.yaml",
            ):
                if cand.is_file():
                    resolved_cfg_path = cand
                    break
        if resolved_cfg_path is None:
            raise TrainedFoldContractError(
                f"No effective training YAML found for '{fold_path}' "
                f"(checked effective_config.yaml and parent effective_experiment_config.yaml)."
            )
        cfg_raw = yaml.safe_load(resolved_cfg_path.read_text(encoding="utf-8"))
        if not isinstance(cfg_raw, Mapping):
            raise TrainedFoldContractError(f"Invalid YAML config mapping: {resolved_cfg_path}")

        ds_cfg = dict(cfg_raw.get("dataset") or {})
        yaml_model_cfg = dict(cfg_raw.get("model") or {})
        repro_cfg = dict(cfg_raw.get("reproducibility") or {})
        paths_cfg = dict(cfg_raw.get("paths") or {})

        if not ckpt_model_cfg and not yaml_model_cfg:
            raise TrainedFoldContractError("Neither checkpoint extra_metadata.model_cfg nor YAML model config present.")
        model_cfg = dict(ckpt_model_cfg) if ckpt_model_cfg else dict(yaml_model_cfg)

        # Verify model_cfg agreement between YAML and checkpoint
        if ckpt_model_cfg and yaml_model_cfg:
            for crit_key in ("model_id", "n_bands", "n_channels", "use_entropy", "causal_padding", "stft_pad_mode"):
                if crit_key in ckpt_model_cfg and crit_key in yaml_model_cfg:
                    if ckpt_model_cfg[crit_key] != yaml_model_cfg[crit_key]:
                        raise TrainedFoldContractError(
                            f"Config vs checkpoint mismatch on model.{crit_key}: "
                            f"yaml={yaml_model_cfg[crit_key]!r} != ckpt={ckpt_model_cfg[crit_key]!r}."
                        )
            if "temporal_sfreq_hz" in ckpt_model_cfg and "temporal_sfreq_hz" in yaml_model_cfg:
                if abs(float(ckpt_model_cfg["temporal_sfreq_hz"]) - float(yaml_model_cfg["temporal_sfreq_hz"])) > 1e-6:
                    raise TrainedFoldContractError(
                        f"Config vs checkpoint mismatch on model.temporal_sfreq_hz: "
                        f"yaml={yaml_model_cfg['temporal_sfreq_hz']} != ckpt={ckpt_model_cfg['temporal_sfreq_hz']}."
                    )
            if compute_model_fingerprint(yaml_model_cfg) != compute_model_fingerprint(ckpt_model_cfg):
                raise TrainedFoldContractError(
                    f"model_fingerprint mismatch between YAML '{resolved_cfg_path.name}' "
                    f"({compute_model_fingerprint(yaml_model_cfg)[:12]}) and checkpoint "
                    f"({compute_model_fingerprint(ckpt_model_cfg)[:12]})."
                )

        computed_model_fp = compute_model_fingerprint(model_cfg)

        # Cross-verify ArtifactIdentityContract inside checkpoint (when present)
        ckpt_art_raw = ckpt_extra.get("artifact_identity")
        ckpt_art_id: ArtifactIdentityContract | None = None
        if isinstance(ckpt_art_raw, Mapping):
            ckpt_art_id = ArtifactIdentityContract.from_dict(ckpt_art_raw)
            if ckpt_art_id.model_fingerprint != computed_model_fp:
                raise TrainedFoldContractError(
                    f"ArtifactIdentityContract model_fingerprint mismatch: "
                    f"contract={ckpt_art_id.model_fingerprint} != computed={computed_model_fp}."
                )
            if ckpt_art_id.dataset_fingerprint != ckpt_dataset_fp:
                raise TrainedFoldContractError(
                    f"ArtifactIdentityContract dataset_fingerprint mismatch: "
                    f"contract={ckpt_art_id.dataset_fingerprint} != ckpt={ckpt_dataset_fp}."
                )
            if int(ckpt_art_id.fold_id) != ckpt_fold_id:
                raise TrainedFoldContractError(
                    f"ArtifactIdentityContract fold_id mismatch: {ckpt_art_id.fold_id} != {ckpt_fold_id}."
                )
            if "train_seed" in repro_cfg or "split_seed" in repro_cfg:
                exp_seed_fp = compute_seed_fingerprint(
                    train_seed=int(repro_cfg.get("train_seed", ckpt_art_id.train_seed)),
                    split_seed=int(repro_cfg.get("split_seed", ckpt_art_id.split_seed)),
                )
                if exp_seed_fp != ckpt_art_id.seed_fingerprint:
                    raise TrainedFoldContractError(
                        f"Seed fingerprint mismatch between YAML ({exp_seed_fp[:12]}) "
                        f"and checkpoint contract ({ckpt_art_id.seed_fingerprint[:12]})."
                    )

        # Cross-verify training_summary.json if present on disk
        train_summary_path = fold_path / "training_summary.json"
        if train_summary_path.is_file():
            tr_sum = json.loads(train_summary_path.read_text(encoding="utf-8"))
            if str(tr_sum.get("config_fingerprint", "")) != ckpt_config_fp:
                raise TrainedFoldContractError(
                    f"training_summary.json config_fingerprint mismatch vs checkpoint."
                )
            if str(tr_sum.get("dataset_fingerprint", "")) != ckpt_dataset_fp:
                raise TrainedFoldContractError(
                    f"training_summary.json dataset_fingerprint mismatch vs checkpoint."
                )
            if str(tr_sum.get("split_fingerprint", "")) != ckpt_split_fp:
                raise TrainedFoldContractError(
                    f"training_summary.json split_fingerprint mismatch vs checkpoint."
                )
            if int(tr_sum.get("fold_id", -1)) != ckpt_fold_id:
                raise TrainedFoldContractError(
                    f"training_summary.json fold_id ({tr_sum.get('fold_id')}) != checkpoint ({ckpt_fold_id})."
                )
            if tr_sum.get("best_checkpoint_sha256") and str(tr_sum["best_checkpoint_sha256"]).lower() != ckpt_sha256.lower():
                raise TrainedFoldContractError(
                    f"training_summary.json best_checkpoint_sha256 != actual best_inner_val.pt SHA-256."
                )

        # Cross-verify split manifest & optional cache_root preprocessing_fingerprint
        split_fold_records: list[str] | None = None
        if split_manifest_path is not None:
            sm_path = Path(split_manifest_path)
            if not sm_path.is_file():
                raise TrainedFoldContractError(f"split_manifest_path not found: {sm_path}")
            sm_data = json.loads(sm_path.read_text(encoding="utf-8"))
            computed_split_fp = _sha256_canonical_json(sm_data)
            sm_split_fp = str(sm_data.get("split_fingerprint") or "").strip() or computed_split_fp
            if sm_split_fp != ckpt_split_fp:
                raise TrainedFoldContractError(
                    f"Split manifest fingerprint mismatch ({sm_split_fp}) != checkpoint ({ckpt_split_fp})."
                )
            sm_ds_fp = str(sm_data.get("dataset_fingerprint") or "").strip()
            if sm_ds_fp:
                if sm_ds_fp != ckpt_dataset_fp:
                    raise TrainedFoldContractError(
                        f"Split manifest dataset_fingerprint ({sm_ds_fp}) != checkpoint ({ckpt_dataset_fp})."
                    )
            else:
                rec_json_raw = paths_cfg.get("records_json")
                if rec_json_raw:
                    rec_cands = [Path(str(rec_json_raw))]
                    if not Path(str(rec_json_raw)).is_absolute():
                        rec_cands.append(sm_path.parent / str(rec_json_raw))
                        rec_cands.append(resolved_cfg_path.parent / str(rec_json_raw))
                    for rc in rec_cands:
                        if rc.is_file():
                            recs_loaded = read_records_json(rc)
                            comp_ds_fp = compute_dataset_fingerprint(
                                {r.filename: r.sha256 for r in recs_loaded}
                            )
                            if comp_ds_fp != ckpt_dataset_fp:
                                raise TrainedFoldContractError(
                                    f"records_json dataset_fingerprint ({comp_ds_fp}) != checkpoint ({ckpt_dataset_fp})."
                                )
                            break
            folds_list = sm_data.get("folds", [])
            if folds_list:
                matched_fold = None
                for f_item in folds_list:
                    if int(f_item.get("fold_id", -1)) == ckpt_fold_id:
                        matched_fold = f_item
                        break
                if matched_fold is None:
                    raise TrainedFoldContractError(f"Fold {ckpt_fold_id} not found in split manifest {sm_path}")
                roles_map = matched_fold.get("roles", {})
                rec_ids_set: set[str] = set()
                for r_name in ("fit_train", "inner_validation"):
                    r_entry = roles_map.get(r_name, {})
                    for rid in r_entry.get("record_ids", []):
                        rec_ids_set.add(str(rid))
                split_fold_records = sorted(rec_ids_set)

        # 3. Build model & load exact weights via MODEL_LOAD
        model = build_model_from_config(model_cfg)
        dev_obj = torch.device(device)
        load_meta = load_checkpoint_with_mode(
            best_ckpt,
            mode=CheckpointMode.MODEL_LOAD,
            model=model,
            map_location=dev_obj,
            use_best_model_state=True,
        )
        effective_use_entropy = bool(_extract_model_attr(model, "use_entropy", model_cfg.get("use_entropy", True)))

        # Verify cache_root preprocessing_fingerprint if cache_root + split_fold_records + contract are all available
        preprocessing_fp_verified: bool = False
        if cache_root is not None and ckpt_art_id is not None and split_fold_records:
            c_root = Path(cache_root)
            t_rel = paths_cfg.get("temporal_layer_rel")
            e_rel = paths_cfg.get("entropy_layer_rel")
            t_dir = (c_root / str(t_rel)) if t_rel else None
            e_dir = (
                (c_root / str(e_rel))
                if (effective_use_entropy and e_rel is not None and str(e_rel).strip().lower() not in ("", "none", "null"))
                else None
            )
            if t_dir is not None and t_dir.is_dir():
                actual_prep_fp = compute_preprocessing_fingerprint(
                    split_fold_records,
                    temporal_layer_dir=t_dir,
                    entropy_layer_dir=e_dir,
                )
                if actual_prep_fp != ckpt_art_id.preprocessing_fingerprint:
                    raise TrainedFoldContractError(
                        f"Cache preprocessing_fingerprint mismatch against trained checkpoint: "
                        f"cache={actual_prep_fp[:12]} != ckpt={ckpt_art_id.preprocessing_fingerprint[:12]}."
                    )
                preprocessing_fp_verified = True

        # 4. Require fitted RobustEntropyNormalizer iff use_entropy=True
        entropy_normalizer: RobustEntropyNormalizer | None = None
        if effective_use_entropy:
            norm_state = load_meta.get("normalizer_state")
            if not isinstance(norm_state, Mapping) or not norm_state:
                raise TrainedFoldContractError(
                    f"Trained checkpoint '{best_ckpt}' has use_entropy=True but missing persisted normalizer_state."
                )
            entropy_normalizer = RobustEntropyNormalizer.from_dict(norm_state)

        # 5. Require & verify evaluation/calibration/calibration_result.json + <method>_result.json (+ sidecars!)
        cal_json_path = fold_path / "evaluation" / "calibration" / "calibration_result.json"
        thr_json_path = fold_path / "evaluation" / method_norm / f"{method_norm}_result.json"
        cal_data, cal_sidecar = _load_verified_eval_artifact_json(cal_json_path, label="calibration_result")
        thr_data, thr_sidecar = _load_verified_eval_artifact_json(thr_json_path, label=f"{method_norm}_result")

        cal_pb_fp = str(cal_data.get("prediction_bundle_fingerprint", "")).strip()
        cal_fp = str(cal_data.get("calibration_fingerprint", "")).strip()
        thr_identity = dict(thr_data.get("identity") or {})
        thr_pb_fp = str(thr_identity.get("prediction_bundle_fingerprint", "")).strip()
        thr_cal_fp = str(thr_identity.get("calibration_fingerprint", "")).strip()
        thr_proto_fp = str(thr_identity.get("evaluation_protocol_fingerprint", "")).strip()

        if not cal_pb_fp or not cal_fp or not thr_pb_fp or not thr_cal_fp or not thr_proto_fp:
            raise TrainedFoldContractError(
                "Evaluation artifacts missing required fingerprints "
                "(prediction_bundle_fingerprint, calibration_fingerprint, evaluation_protocol_fingerprint)."
            )
        if thr_pb_fp != cal_pb_fp:
            raise TrainedFoldContractError(
                f"Evaluation prediction_bundle_fingerprint mismatch: {method_norm}={thr_pb_fp} != cal={cal_pb_fp}."
            )
        if thr_cal_fp != cal_fp:
            raise TrainedFoldContractError(
                f"Evaluation calibration_fingerprint mismatch: {method_norm}={thr_cal_fp} != cal={cal_fp}."
            )

        # Verify sidecar identity_fingerprints agree with JSON body
        cal_sc_fps = dict(cal_sidecar.get("identity_fingerprints") or {})
        if cal_sc_fps.get("calibration_fingerprint") and str(cal_sc_fps["calibration_fingerprint"]) != cal_fp:
            raise TrainedFoldContractError("calibration_result.json sidecar calibration_fingerprint mismatch.")
        if cal_sc_fps.get("prediction_bundle_fingerprint") and str(cal_sc_fps["prediction_bundle_fingerprint"]) != cal_pb_fp:
            raise TrainedFoldContractError("calibration_result.json sidecar prediction_bundle_fingerprint mismatch.")

        thr_sc_fps = dict(thr_sidecar.get("identity_fingerprints") or {})
        for fp_key, exp_val in (
            ("prediction_bundle_fingerprint", thr_pb_fp),
            ("calibration_fingerprint", thr_cal_fp),
            ("evaluation_protocol_fingerprint", thr_proto_fp),
        ):
            if thr_sc_fps.get(fp_key) and str(thr_sc_fps[fp_key]) != exp_val:
                raise TrainedFoldContractError(f"{method_norm}_result.json sidecar '{fp_key}' mismatch.")

        # Cross-verify predictions_manifest.sha256.json if present
        pred_manifest_path = fold_path / "predictions" / "predictions_manifest.sha256.json"
        if pred_manifest_path.is_file():
            pred_man = json.loads(pred_manifest_path.read_text(encoding="utf-8"))
            if str(pred_man.get("checkpoint_fingerprint", "")).lower() != ckpt_sha256.lower():
                raise TrainedFoldContractError(
                    f"predictions_manifest checkpoint_fingerprint ({pred_man.get('checkpoint_fingerprint')}) "
                    f"!= best_inner_val.pt SHA-256 ({ckpt_sha256})."
                )

        # Optional eval_config_path verification
        if eval_config_path is not None:
            ec_path = Path(eval_config_path)
            if not ec_path.is_file():
                raise TrainedFoldContractError(f"eval_config_path not found: {ec_path}")
            ec_raw = yaml.safe_load(ec_path.read_text(encoding="utf-8")) or {}
            ec_cal_method = str((ec_raw.get("calibration") or {}).get("method", "")).strip().lower()
            actual_cal_method = str((cal_data.get("calibrator") or {}).get("method", "")).strip().lower()
            if ec_cal_method and actual_cal_method and ec_cal_method != actual_cal_method:
                raise TrainedFoldContractError(
                    f"eval_config calibration.method ({ec_cal_method!r}) != artifact ({actual_cal_method!r})."
                )

        calibrator = _reconstruct_calibrator_from_dict(dict(cal_data.get("calibrator") or {}))
        thr_sel = dict(thr_data.get("threshold_selection") or {})
        alarm_policy = _reconstruct_alarm_policy_from_threshold_result(thr_sel)

        # 6. Construct exact canonical CausalStreamingEngineConfig
        raw_rep = str(ds_cfg.get("representation_mode", "raw_256hz")).strip().lower()
        if raw_rep == "raw_128hz":
            rep_mode = "broadband_128hz"
        elif raw_rep in ("raw_256hz", "broadband_128hz", "multiband_128hz"):
            rep_mode = raw_rep
        else:
            raise TrainedFoldContractError(f"Unsupported dataset.representation_mode={raw_rep!r} for Branch B streaming.")

        norm_sem = str(ds_cfg.get("normalization_semantics", "")).strip().lower()
        per_win_z_cfg = ds_cfg.get("per_window_zscore_on_raw_256hz")
        if "ewma" in norm_sem:
            norm_mode = "causal_ewma_zscore"
            per_win_after = False if per_win_z_cfg is None else bool(per_win_z_cfg)
        elif rep_mode == "multiband_128hz" or bool(True if per_win_z_cfg is None else per_win_z_cfg):
            norm_mode = "window_end_zscore"
            per_win_after = True
        else:
            norm_mode = "none"
            per_win_after = False

        filter_fam = str(
            ds_cfg.get("filter_family")
            or (ckpt_extra.get("preprocessing_semantic_spec") or {}).get("filter_family")
            or FILTER_FAMILY_SOS_IIR_V1
        )
        n_ch = int(model_cfg.get("n_channels", 22))
        sfreq_hz = float(ds_cfg.get("expected_sfreq_hz", 256.0))
        window_s = float(ds_cfg.get("window_s", 10.0))
        step_s = float(ds_cfg.get("step_s", alarm_policy.step_s))
        ent_clip_raw = ds_cfg.get("entropy_iqr_clip", (cfg_raw.get("training") or {}).get("entropy_iqr_clip"))
        ent_clip = None if ent_clip_raw is None else float(ent_clip_raw)

        warmup_raw = str(ds_cfg.get("filter_init_mode") or ds_cfg.get("warmup_policy") or "").strip().lower()
        init_mode_cfg = "zero_state" if "zero" in warmup_raw else "first_sample_step_free"

        eng_cfg = CausalStreamingEngineConfig(
            n_channels=n_ch,
            sfreq_hz=sfreq_hz,
            window_s=window_s,
            step_s=step_s,
            representation_mode=rep_mode,
            use_entropy=effective_use_entropy,
            entropy_iqr_clip=ent_clip,
            filter_family=filter_fam,
            filter_init_mode=init_mode_cfg,
            use_canonical_cache_dsp=True,
            normalization_mode=norm_mode,
            ewma_tau_s=float(ds_cfg.get("ewma_tau_s", 30.0)),
            ewma_eps=float(ds_cfg.get("ewma_eps", 1e-6)),
            ewma_clip_z=(
                None
                if ds_cfg.get("ewma_clip_z", 10.0) is None
                else float(ds_cfg.get("ewma_clip_z", 10.0))
            ),
            ewma_min_warmup_samples=int(ds_cfg.get("ewma_min_warmup_samples", 16)),
            per_window_zscore_after_temporal=per_win_after,
            fp32_layer_quantization=True,
            carry_state_across_records=not bool(alarm_policy.reset_on_record_boundary),
            alarm_policy=alarm_policy,
            threshold_mode="frozen_apt",
            device=str(device),
            record_window_checksums=bool(record_window_checksums),
            capture_debug_tensors=bool(capture_debug_tensors),
        )

        provenance: dict[str, Any] = {
            "weight_mode": "trained_checkpoint",
            "execution_mode": "TRAINED_MODEL_REPLAY",
            "predictive_claims_valid": True,
            "fold_dir": str(fold_path),
            "fold_id": ckpt_fold_id,
            "train_config_path": str(resolved_cfg_path),
            "checkpoint_path": str(best_ckpt),
            "checkpoint_sha256": ckpt_sha256,
            "model_id": str(model_cfg.get("model_id", "")),
            "model_fingerprint": computed_model_fp,
            "config_fingerprint": ckpt_config_fp,
            "dataset_fingerprint": ckpt_dataset_fp,
            "split_fingerprint": ckpt_split_fp,
            "seed_fingerprint": None if ckpt_art_id is None else ckpt_art_id.seed_fingerprint,
            "preprocessing_fingerprint": None if ckpt_art_id is None else ckpt_art_id.preprocessing_fingerprint,
            "preprocessing_fingerprint_verified_on_cache": preprocessing_fp_verified,
            "use_entropy": effective_use_entropy,
            "entropy_normalizer_sha256": (
                None if entropy_normalizer is None else entropy_normalizer.fitted_window_ids_sha256_
            ),
            "stft_pad_mode": _extract_model_attr(model, "stft_pad_mode", model_cfg.get("stft_pad_mode")),
            "causal_padding": _extract_model_attr(model, "causal_padding", model_cfg.get("causal_padding")),
            "calibration_artifact_path": str(cal_json_path),
            "calibration_artifact_sha256": str(cal_sidecar["sha256"]),
            "calibration_fingerprint": cal_fp,
            "calibrator_method": calibrator.method,
            "calibrator_status": calibrator.status,
            "threshold_method": method_norm,
            "threshold_artifact_path": str(thr_json_path),
            "threshold_artifact_sha256": str(thr_sidecar["sha256"]),
            "threshold_status": str(thr_sel.get("status", "")),
            "selected_score_threshold": (
                "inf"
                if math.isinf(alarm_policy.score_threshold)
                else float(alarm_policy.score_threshold)
            ),
            "prediction_bundle_fingerprint": cal_pb_fp,
            "evaluation_protocol_fingerprint": thr_proto_fp,
        }

        engine = cls(
            config=eng_cfg,
            model=model,
            calibrator=calibrator,
            entropy_normalizer=entropy_normalizer,
            channel_mapping_spec=channel_mapping_spec,
            trained_provenance=provenance,
        )
        provenance["state_dict_sha256"] = engine._model_state_dict_sha256
        provenance["filter_coefficients_sha256"] = engine.filter_coefficients_sha256
        provenance["engine_config_fingerprint"] = engine.config.semantic_fingerprint()
        return engine, provenance

    @property
    def filter_coefficients_sha256(self) -> str:
        return str(self._filter_coefficients_sha256)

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

    def dsp_diagnostics(self) -> dict[str, Any]:
        """Expose canonical DSP coefficients, init mode, EWMA, and model padding diagnostics."""
        return {
            "use_canonical_cache_dsp": bool(self._use_canonical_dsp),
            "filter_family": self.config.filter_family,
            "filter_init_mode": self.config.filter_init_mode,
            "filter_coefficients_sha256": self._filter_coefficients_sha256,
            "main_filter_coefficients_sha256": (
                None if self._filter_chain is None else self._filter_chain.coefficients_sha256
            ),
            "decimator_coefficients_sha256": (
                None if self._decimator is None else self._decimator.coefficients_sha256
            ),
            "multiband_coefficients_sha256": (
                None if self._mb_bank is None else self._mb_bank.coefficients_sha256
            ),
            "decimator_numtaps": int(self.config.decimator_numtaps),
            "decimator_cutoff_hz": float(self.config.decimator_cutoff_hz),
            "normalization_mode": self.config.normalization_mode,
            "effective_per_window_zscore_after_temporal": self.config.effective_per_window_zscore_after_temporal,
            "fp32_layer_quantization": bool(self.config.fp32_layer_quantization),
            "ewma_config": (
                None if self._online_normalizer is None else self._online_normalizer.config.to_dict()
            ),
            "stft_pad_mode": _extract_model_attr(self.model, "stft_pad_mode"),
            "causal_padding": _extract_model_attr(self.model, "causal_padding"),
        }

    def identity_manifest(self) -> dict[str, Any]:
        """Return canonical 9-component streaming runtime identity bound into v6.1.0 checkpoints."""
        cal_dict = self.calibrator.to_dict()
        ent_norm_params_sha = (
            _sha256_canonical_json(self.entropy_normalizer.to_dict())
            if (self.entropy_normalizer is not None and self.entropy_normalizer.is_fitted)
            else None
        )
        return {
            "model_checkpoint_identity": {
                "weight_mode": str(self.trained_provenance.get("weight_mode", "engineering_random_init")),
                "checkpoint_sha256": self.trained_provenance.get("checkpoint_sha256"),
                "model_fingerprint": self.trained_provenance.get("model_fingerprint"),
                "state_dict_sha256": self._model_state_dict_sha256,
            },
            "engine_config_fingerprint": self.config.semantic_fingerprint(),
            "filter_coefficients_sha256": self._filter_coefficients_sha256,
            "representation_fingerprint": _sha256_canonical_json(
                {
                    "representation_mode": self.config.normalized_representation_mode,
                    "normalization_mode": self.config.normalization_mode,
                    "effective_per_window_zscore_after_temporal": self.config.effective_per_window_zscore_after_temporal,
                    "fp32_layer_quantization": bool(self.config.fp32_layer_quantization),
                    "use_canonical_cache_dsp": bool(self.config.use_canonical_cache_dsp),
                    "use_entropy": bool(self.config.use_entropy),
                    "stft_pad_mode": _extract_model_attr(self.model, "stft_pad_mode"),
                    "causal_padding": _extract_model_attr(self.model, "causal_padding"),
                }
            ),
            "entropy_normalizer_identity": {
                "use_entropy": bool(self.config.use_entropy),
                "has_normalizer": self.entropy_normalizer is not None,
                "fitted_window_ids_sha256": (
                    None if self.entropy_normalizer is None else self.entropy_normalizer.fitted_window_ids_sha256_
                ),
                "params_sha256": ent_norm_params_sha,
            },
            "calibrator_identity": {
                "method": str(cal_dict.get("method", "")),
                "status": str(cal_dict.get("status", "")),
                "params_sha256": _sha256_canonical_json(cal_dict.get("params", {})),
                "fitted_window_ids_sha256": str(cal_dict.get("fitted_window_ids_sha256", "")),
            },
            "threshold_policy_identity": {
                "threshold_mode": str(self.config.threshold_mode),
                "alarm_policy_sha256": _sha256_canonical_json(self.config.alarm_policy.to_dict()),
                "online_threshold_config_sha256": (
                    None
                    if self.config.online_threshold_config is None
                    else _sha256_canonical_json(self.config.online_threshold_config.to_dict())
                ),
            },
        }

    def reset_stream_state(self, *, clear_episodes: bool = False) -> None:
        """Publicly reset all stateful DSP, EWMA, ring-buffer, alarm, and continuity states."""
        self._reset_stream_segment_state(initial=True)
        self._last_record_id = ""
        self._last_segment_id = ""
        self._next_expected_time_s = None
        self._total_samples_256_ingested = 0
        self._last_packet_end_sample = None
        self._last_packet_end_time_s = None
        self._pending_gap_flag = False
        self.last_decision_debug = None
        for k in self._accum_stage_ms:
            self._accum_stage_ms[k] = 0.0
        if clear_episodes:
            self._alarm_episodes.clear()
            self._active_episode = None
            self._n_decisions_emitted = 0
            self._n_gap_resets = 0
            if self._online_threshold is not None:
                ot_cfg = self.config.online_threshold_config or OnlineThresholdConfig(
                    tau_init=float(self.config.alarm_policy.score_threshold),
                    step_s=float(self.config.step_s),
                )
                self._online_threshold = PastOnlyAdaptiveThresholdController(ot_cfg)

    def _reset_stream_segment_state(self, *, initial: bool = False) -> None:
        """Reset all stateful DSP, ring-buffer, EWMA norm, and Firing Power / refractory states."""
        c = int(self.config.n_channels)
        if self._filter_chain is not None:
            self._filter_chain.reset(n_channels=c)
        if self._decimator is not None:
            self._decimator.reset(n_channels=c)
        if self._mb_bank is not None:
            self._mb_bank.reset(n_channels=c)
        if self._online_normalizer is not None:
            self._online_normalizer.reset()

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

        # Sample-exact circular/sliding buffers (_ring_256 ALWAYS stores un-normalized causal y256 for entropy!)
        self._win_256_len: int = self.config.window_samples_256
        self._step_256_len: int = self.config.step_samples_256
        self._win_128_len: int = self._win_256_len // 2
        self._ring_256: np.ndarray = np.zeros((c, self._win_256_len), dtype=np.float64)
        self._ring_256_ewma: np.ndarray = np.zeros((c, self._win_256_len), dtype=np.float64)
        self._ring_128_bb: np.ndarray = np.zeros((c, self._win_128_len), dtype=np.float64)
        self._ring_128_mb: np.ndarray = np.zeros((self._n_bands, c, self._win_128_len), dtype=np.float64)

        self._samples_256_in_seg: int = 0
        self._samples_128_in_seg: int = 0
        self._next_emit_sample_256: int = self._win_256_len
        self._seg_start_time_s: float | None = None

        # Legacy causal sample-by-sample EWMA Z-score state (used only if use_canonical_cache_dsp=False)
        if self.config.normalized_representation_mode == "multiband_128hz":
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
        """Run Stage 4 stateful causal 256 Hz filter chain on `[C, K]` subchunk."""
        if raw_sub.shape[1] == 0:
            return np.empty((raw_sub.shape[0], 0), dtype=np.float64)
        if self._use_canonical_dsp and self._filter_chain is not None:
            y = self._filter_chain.process_chunk(
                raw_sub,
                return_float64=not bool(self.config.fp32_layer_quantization),
            )
            return np.asarray(y, dtype=np.float64)

        if not self._sos_main_initialized:
            if self.config.filter_init_mode in ("first_observed_sample_step_free", "first_sample_step_free"):
                # Uses ONLY sample index 0 (already observed); zero future dependence!
                x0 = raw_sub[:, 0]  # [C]
                self._sos_main_zi = self._sos_main_zi_unit[:, None, :] * x0[None, :, None]
            else:
                self._sos_main_zi.fill(0.0)
            self._sos_main_initialized = True
        y, self._sos_main_zi = sosfilt(self._sos_main, raw_sub, axis=-1, zi=self._sos_main_zi)
        return y

    def _resample_subchunk(self, filt_sub: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Run Stage 5 causal 2x polyphase decimation / 5-band causal filterbank on `[C, K]`."""
        mode = self.config.normalized_representation_mode
        k = int(filt_sub.shape[1])
        if mode == "raw_256hz" or k == 0:
            return None, None

        if self._use_canonical_dsp:
            ret_f64 = not bool(self.config.fp32_layer_quantization)
            if mode == "broadband_128hz":
                assert self._decimator is not None
                dec = self._decimator.process_chunk(filt_sub, return_float64=ret_f64)
                return np.asarray(dec, dtype=np.float64), None
            assert self._mb_bank is not None
            dec_mb = self._mb_bank.process_chunk(filt_sub, return_float64=ret_f64)
            return None, np.asarray(dec_mb, dtype=np.float64)

        if mode == "broadband_128hz":
            y_lp, self._decim_bb_zi = lfilter(
                self._decim_fir, 1.0, filt_sub, axis=-1, zi=self._decim_bb_zi
            )
            offset = int(self._decim_bb_phase)
            dec = y_lp[:, offset::2]
            self._decim_bb_phase = (offset + k) % 2
            return dec, None

        # Legacy multiband_128hz
        if not self._mb_initialized:
            if self.config.filter_init_mode in ("first_observed_sample_step_free", "first_sample_step_free"):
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
        mode = self.config.normalized_representation_mode
        apply_win_z = self.config.effective_per_window_zscore_after_temporal
        eps_v = float(self.config.ewma_eps)
        if mode == "raw_256hz":
            src_256 = (
                self._ring_256_ewma
                if self.config.normalization_mode == "causal_ewma_zscore"
                else win_256
            )
            if self._use_canonical_dsp:
                arr32 = np.asarray(src_256, dtype=np.float32)
                if apply_win_z:
                    arr32 = per_window_zscore_2d(arr32, eps=eps_v)
                x_temp_np = np.ascontiguousarray(arr32[None, :, :], dtype=np.float32)
            else:
                raw_t = src_256.astype(np.float64, copy=True)
                if apply_win_z:
                    mu = np.mean(raw_t, axis=-1, keepdims=True)
                    sd = np.std(raw_t, axis=-1, ddof=0, keepdims=True)
                    raw_t = (raw_t - mu) / (sd + eps_v)
                x_temp_np = np.ascontiguousarray(raw_t[None, :, :], dtype=np.float32)
        elif mode == "broadband_128hz":
            if self._use_canonical_dsp:
                arr32 = np.asarray(self._ring_128_bb, dtype=np.float32)
                if apply_win_z:
                    arr32 = per_window_zscore_2d(arr32, eps=eps_v)
                x_temp_np = np.ascontiguousarray(arr32[None, :, :], dtype=np.float32)
            else:
                raw_t = self._ring_128_bb.astype(np.float64, copy=True)
                if apply_win_z:
                    mu = np.mean(raw_t, axis=-1, keepdims=True)
                    sd = np.std(raw_t, axis=-1, ddof=0, keepdims=True)
                    raw_t = (raw_t - mu) / (sd + eps_v)
                x_temp_np = np.ascontiguousarray(raw_t[None, :, :], dtype=np.float32)
        else:
            if self._use_canonical_dsp:
                arr32 = np.asarray(self._ring_128_mb, dtype=np.float32)
                if apply_win_z:
                    arr32 = normalize_multiband_window_end(arr32, eps=eps_v)
                x_temp_np = np.ascontiguousarray(arr32[None, :, :, :], dtype=np.float32)
            else:
                raw_t = self._ring_128_mb.astype(np.float64, copy=True)
                if apply_win_z:
                    mu = np.mean(raw_t, axis=-1, keepdims=True)
                    sd = np.std(raw_t, axis=-1, ddof=0, keepdims=True)
                    raw_t = (raw_t - mu) / (sd + eps_v)
                x_temp_np = np.ascontiguousarray(raw_t[None, :, :, :], dtype=np.float32)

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
        if self.config.capture_debug_tensors:
            self.last_decision_debug = {
                "decision_index": int(rec.decision_index),
                "record_id": str(rec.record_id),
                "segment_id": str(rec.segment_id),
                "window_start_time_s": float(rec.window_start_time_s),
                "decision_time_s": float(rec.decision_time_s),
                "temporal_tensor": np.array(x_temp_np, dtype=np.float32, copy=True),
                "entropy_tensor": None if x_ent_np is None else np.array(x_ent_np, dtype=np.float32, copy=True),
                "raw_logit": float(raw_logit),
                "raw_prediction": float(raw_pred),
                "calibrated_score": float(cal_score),
                "threshold_used": float(tau_used),
                "firing_power": float(fp_val),
                "alarm_active": int(self._alarm_state),
            }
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
        if self._use_canonical_dsp and self.config.fp32_layer_quantization:
            # Match Layer-1 shared_raw float32 quantization strictly sample-by-sample.
            raw_uv = np.asarray(raw_uv, dtype=np.float32).astype(np.float64)
        self._accum_stage_ms["channel_map_scale_ms"] += (time.perf_counter() - t2_0) * 1000.0

        # ── Stage 3: Recording gap detector, continuity guard & state reset ───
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
            is_gap_reset = (
                (dt_gap > gap_limit)
                or seg_changed
                or ((reset_rec or not bool(self.config.carry_state_across_records)) and rec_changed)
            )
            if not is_gap_reset and self._last_packet_end_sample is not None:
                if not rec_changed and int(pkt.start_sample) != int(self._last_packet_end_sample):
                    raise StreamCheckpointIntegrityError(
                        f"Discontinuous start_sample={pkt.start_sample} != expected={self._last_packet_end_sample} "
                        f"for record '{pkt.record_id}' without physical recording gap (dt_gap={dt_gap:.6f}s <= {gap_limit:.6f}s)."
                    )
                if rec_changed and int(pkt.start_sample) != 0:
                    raise StreamCheckpointIntegrityError(
                        f"Contiguous record transition '{self._last_record_id}' -> '{pkt.record_id}' "
                        f"must begin at start_sample=0, got {pkt.start_sample}."
                    )
            if is_gap_reset:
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
        mode = self.config.normalized_representation_mode
        ret_f64_ewma = not bool(self.config.fp32_layer_quantization)
        while pos < n_total:
            samples_until_emit = self._next_emit_sample_256 - self._samples_256_in_seg
            take = min(n_total - pos, max(1, samples_until_emit))
            sub_raw = raw_uv[:, pos : pos + take]

            # Stage 4: Causal stateful filtering (256 Hz)
            t4_0 = time.perf_counter()
            sub_filt_256 = self._filter_256_subchunk(sub_raw)
            self._accum_stage_ms["causal_filter_ms"] += (time.perf_counter() - t4_0) * 1000.0

            # Stage 5: Optional causal 2x decimation / 5-band causal filterbank + causal EWMA
            t5_0 = time.perf_counter()
            sub_128_bb, sub_128_mb = self._resample_subchunk(sub_filt_256)
            sub_ring_256_ewma: np.ndarray | None = None
            if self.config.normalization_mode == "causal_ewma_zscore":
                if mode == "raw_256hz":
                    if self._use_canonical_dsp and self._online_normalizer is not None:
                        sub_ring_256_ewma = np.asarray(
                            self._online_normalizer.process_chunk(sub_filt_256, return_float64=ret_f64_ewma),
                            dtype=np.float64,
                        )
                    else:
                        sub_ring_256_ewma = self._apply_causal_ewma_2d(sub_filt_256)
                    sub_ring_128_bb = sub_128_bb
                    sub_ring_128_mb = sub_128_mb
                elif mode == "broadband_128hz" and sub_128_bb is not None:
                    if self._use_canonical_dsp and self._online_normalizer is not None:
                        sub_ring_128_bb = np.asarray(
                            self._online_normalizer.process_chunk(sub_128_bb, return_float64=ret_f64_ewma),
                            dtype=np.float64,
                        )
                    else:
                        sub_ring_128_bb = self._apply_causal_ewma_2d(sub_128_bb)
                    sub_ring_128_mb = None
                elif mode == "multiband_128hz" and sub_128_mb is not None:
                    sub_ring_128_bb = None
                    if self._use_canonical_dsp and self._online_normalizer is not None:
                        sub_ring_128_mb = np.asarray(
                            self._online_normalizer.process_chunk(sub_128_mb, return_float64=ret_f64_ewma),
                            dtype=np.float64,
                        )
                    else:
                        sub_ring_128_mb = self._apply_causal_ewma_3d(sub_128_mb)
                else:
                    sub_ring_128_bb = sub_128_bb
                    sub_ring_128_mb = sub_128_mb
            else:
                sub_ring_128_bb = sub_128_bb
                sub_ring_128_mb = sub_128_mb
            self._accum_stage_ms["resample_multiband_ms"] += (time.perf_counter() - t5_0) * 1000.0

            # Stage 6: Causal 10s ring buffer update (_ring_256 ALWAYS un-normalized for entropy!)
            t6_0 = time.perf_counter()
            self._push_ring_2d(self._ring_256, sub_filt_256)
            if sub_ring_256_ewma is not None:
                self._push_ring_2d(self._ring_256_ewma, sub_ring_256_ewma)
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

        self._total_samples_256_ingested += n_total
        self._last_packet_end_sample = int(pkt.start_sample) + n_total
        self._last_packet_end_time_s = pkt_start_t + float(n_total) / float(self.config.sfreq_hz)
        self._next_expected_time_s = self._last_packet_end_time_s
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

    def _collect_dsp_state_for_checkpoint(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Extract all canonical and legacy float64 DSP arrays & scalars for v6.1.0 checkpointing."""
        arrays: dict[str, np.ndarray] = {
            "sos_main_zi": np.ascontiguousarray(self._sos_main_zi, dtype=np.float64),
            "decim_bb_zi": np.ascontiguousarray(self._decim_bb_zi, dtype=np.float64),
            "mb_sos_zi": np.ascontiguousarray(self._mb_sos_zi, dtype=np.float64),
            "mb_decim_zi": np.ascontiguousarray(self._mb_decim_zi, dtype=np.float64),
            "ring_256": np.ascontiguousarray(self._ring_256, dtype=np.float64),
            "ring_256_ewma": np.ascontiguousarray(self._ring_256_ewma, dtype=np.float64),
            "ring_128_bb": np.ascontiguousarray(self._ring_128_bb, dtype=np.float64),
            "ring_128_mb": np.ascontiguousarray(self._ring_128_mb, dtype=np.float64),
            "ewma_mean": np.ascontiguousarray(self._ewma_mean, dtype=np.float64),
            "ewma_var": np.ascontiguousarray(self._ewma_var, dtype=np.float64),
        }
        dsp_scalars: dict[str, Any] = {
            "use_canonical_dsp": bool(self._use_canonical_dsp),
        }
        if not self._use_canonical_dsp:
            return arrays, dsp_scalars

        if isinstance(self._filter_chain, CausalSOSFilterChain):
            has_zi = self._filter_chain._zi is not None
            dsp_scalars["filter_chain"] = {
                "kind": "CausalSOSFilterChain",
                "coefficients_sha256": self._filter_chain.coefficients_sha256,
                "n_channels": self._filter_chain._n_channels,
                "initialized": bool(self._filter_chain._initialized),
                "samples_processed": int(self._filter_chain.samples_processed),
                "has_zi": bool(has_zi),
            }
            if has_zi and self._filter_chain._zi is not None:
                arrays["canon_sos_zi"] = np.ascontiguousarray(self._filter_chain._zi, dtype=np.float64)
        elif isinstance(self._filter_chain, CausalMinimumPhaseFIRChain):
            has_stages = self._filter_chain._zi_stages is not None
            dsp_scalars["filter_chain"] = {
                "kind": "CausalMinimumPhaseFIRChain",
                "coefficients_sha256": self._filter_chain.coefficients_sha256,
                "n_channels": self._filter_chain._n_channels,
                "initialized": bool(self._filter_chain._initialized),
                "samples_processed": int(self._filter_chain.samples_processed),
                "n_stages": len(self._filter_chain.stage_kernels),
                "has_zi_stages": bool(has_stages),
            }
            if has_stages and self._filter_chain._zi_stages is not None:
                for idx, z_st in enumerate(self._filter_chain._zi_stages):
                    arrays[f"canon_fir_zi_{idx}"] = np.ascontiguousarray(z_st, dtype=np.float64)

        if self._decimator is not None:
            has_dec_zi = self._decimator._zi is not None
            dsp_scalars["decimator"] = {
                "coefficients_sha256": self._decimator.coefficients_sha256,
                "n_channels": self._decimator._n_channels,
                "initialized": bool(self._decimator._initialized),
                "phase_offset": int(self._decimator.phase_offset),
                "input_samples_processed": int(self._decimator.input_samples_processed),
                "output_samples_emitted": int(self._decimator.output_samples_emitted),
                "has_zi": bool(has_dec_zi),
            }
            if has_dec_zi and self._decimator._zi is not None:
                arrays["canon_decim_zi"] = np.ascontiguousarray(self._decimator._zi, dtype=np.float64)

        if self._mb_bank is not None:
            has_bzi = self._mb_bank._band_zi is not None
            dec_meta: list[dict[str, Any]] = []
            if self._mb_bank._decimators is not None:
                for b_idx, b_dec in enumerate(self._mb_bank._decimators):
                    b_has_zi = b_dec._zi is not None
                    dec_meta.append(
                        {
                            "coefficients_sha256": b_dec.coefficients_sha256,
                            "n_channels": b_dec._n_channels,
                            "initialized": bool(b_dec._initialized),
                            "phase_offset": int(b_dec.phase_offset),
                            "input_samples_processed": int(b_dec.input_samples_processed),
                            "output_samples_emitted": int(b_dec.output_samples_emitted),
                            "has_zi": bool(b_has_zi),
                        }
                    )
                    if b_has_zi and b_dec._zi is not None:
                        arrays[f"canon_mb_decim_zi_{b_idx}"] = np.ascontiguousarray(b_dec._zi, dtype=np.float64)
            dsp_scalars["multiband_bank"] = {
                "coefficients_sha256": self._mb_bank.coefficients_sha256,
                "n_channels": self._mb_bank._n_channels,
                "n_bands": int(self._mb_bank.n_bands),
                "initialized": bool(self._mb_bank._initialized),
                "input_samples_processed": int(self._mb_bank.input_samples_processed),
                "output_samples_emitted": int(self._mb_bank.output_samples_emitted),
                "has_band_zi": bool(has_bzi),
                "decimators": dec_meta,
            }
            if has_bzi and self._mb_bank._band_zi is not None:
                for b_idx, z_b in enumerate(self._mb_bank._band_zi):
                    arrays[f"canon_mb_band_zi_{b_idx}"] = np.ascontiguousarray(z_b, dtype=np.float64)

        if self._online_normalizer is not None:
            has_norm = self._online_normalizer._mean is not None and self._online_normalizer._var is not None
            dsp_scalars["online_normalizer"] = {
                "present": True,
                "config": self._online_normalizer.config.to_dict(),
                "feature_shape": (
                    None
                    if self._online_normalizer._feature_shape is None
                    else list(self._online_normalizer._feature_shape)
                ),
                "count": int(self._online_normalizer._count),
                "has_arrays": bool(has_norm),
            }
            if has_norm and self._online_normalizer._mean is not None and self._online_normalizer._var is not None:
                arrays["canon_ewma_mean"] = np.ascontiguousarray(self._online_normalizer._mean, dtype=np.float64)
                arrays["canon_ewma_var"] = np.ascontiguousarray(self._online_normalizer._var, dtype=np.float64)
        else:
            dsp_scalars["online_normalizer"] = {"present": False}

        return arrays, dsp_scalars

    def save_stream_checkpoint(self, path: Path | str) -> dict[str, Any]:
        """Atomically persist hardened v6.1.0 streaming state with mandatory dual SHA-256 sidecars."""
        ckpt_json = Path(path)
        ckpt_json.parent.mkdir(parents=True, exist_ok=True)
        npz_path = ckpt_json.with_suffix(".state.npz")
        npz_sidecar = npz_path.with_name(f"{npz_path.name}.sha256.json")
        manifest_sidecar = ckpt_json.with_name(f"{ckpt_json.name}.sha256.json")

        arrays, dsp_scalars = self._collect_dsp_state_for_checkpoint()
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        npz_sha, npz_size = _write_bytes_atomic(npz_path, buf.getvalue())
        saved_utc = datetime.now(timezone.utc).isoformat()
        _write_json_atomic(
            npz_sidecar,
            {
                "schema_version": STREAM_CHECKPOINT_SCHEMA_VERSION,
                "filename": npz_path.name,
                "sha256": npz_sha,
                "byte_size": int(npz_size),
                "array_keys": sorted(arrays.keys()),
                "saved_utc": saved_utc,
            },
        )

        identity = self.identity_manifest()
        continuity_state = {
            "record_id": str(self._last_record_id),
            "segment_id": str(self._last_segment_id),
            "total_samples_256_ingested": int(self._total_samples_256_ingested),
            "last_packet_end_sample": (
                None if self._last_packet_end_sample is None else int(self._last_packet_end_sample)
            ),
            "last_packet_end_time_s": (
                None if self._last_packet_end_time_s is None else float(self._last_packet_end_time_s)
            ),
            "next_window_end_256": int(self._next_emit_sample_256),
            "decision_index": int(self._n_decisions_emitted),
        }

        manifest = {
            "schema_version": STREAM_CHECKPOINT_SCHEMA_VERSION,
            "saved_utc": saved_utc,
            "state_npz_filename": npz_path.name,
            "state_npz_sha256": npz_sha,
            "state_npz_byte_size": int(npz_size),
            "identity": identity,
            "stream_continuity_state": continuity_state,
            "dsp_scalars": dsp_scalars,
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
        manifest_sha, manifest_size = _write_json_atomic(ckpt_json, manifest)
        _write_json_atomic(
            manifest_sidecar,
            {
                "schema_version": STREAM_CHECKPOINT_SCHEMA_VERSION,
                "filename": ckpt_json.name,
                "sha256": manifest_sha,
                "byte_size": int(manifest_size),
                "state_npz_filename": npz_path.name,
                "state_npz_sha256": npz_sha,
                "state_npz_byte_size": int(npz_size),
                "saved_utc": saved_utc,
            },
        )
        return {
            "schema_version": STREAM_CHECKPOINT_SCHEMA_VERSION,
            "saved_utc": saved_utc,
            "checkpoint_path": str(ckpt_json),
            "checkpoint_sidecar_path": str(manifest_sidecar),
            "state_npz_path": str(npz_path),
            "state_npz_sidecar_path": str(npz_sidecar),
            "checkpoint_sha256": manifest_sha,
            "checkpoint_byte_size": int(manifest_size),
            "state_npz_sha256": npz_sha,
            "state_npz_byte_size": int(npz_size),
        }

    def load_stream_checkpoint(self, path: Path | str) -> dict[str, Any]:
        """Verify all 10 v6.1.0 integrity, identity, and continuity gates fail-closed before restoring state."""
        ckpt_json = Path(path)
        if not ckpt_json.is_file():
            raise FileNotFoundError(f"Stream checkpoint manifest not found: {ckpt_json}")

        # Gate 1: Mandatory manifest `.sha256.json` sidecar + byte size + SHA-256 + schema_version
        sidecar = ckpt_json.with_name(f"{ckpt_json.name}.sha256.json")
        if not sidecar.is_file():
            raise StreamCheckpointIntegrityError(
                f"Missing mandatory stream checkpoint manifest sidecar: {sidecar}"
            )
        try:
            sc = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StreamCheckpointIntegrityError(
                f"Corrupt stream checkpoint manifest sidecar '{sidecar}': {exc}"
            ) from exc
        if str(sc.get("filename", "")) != ckpt_json.name:
            raise StreamCheckpointIntegrityError(
                f"Manifest sidecar filename mismatch: expected={ckpt_json.name!r} actual={sc.get('filename')!r}"
            )
        actual_json_size = int(ckpt_json.stat().st_size)
        if "byte_size" not in sc or int(sc["byte_size"]) != actual_json_size:
            raise StreamCheckpointIntegrityError(
                f"Stream checkpoint JSON byte_size mismatch: expected={sc.get('byte_size')} actual={actual_json_size}"
            )
        actual_json_sha = _sha256_file(ckpt_json)
        if str(sc.get("sha256", "")).lower() != actual_json_sha.lower():
            raise StreamCheckpointIntegrityError(
                f"Stream checkpoint JSON SHA-256 mismatch: expected={sc.get('sha256')} actual={actual_json_sha}"
            )

        try:
            manifest = json.loads(ckpt_json.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StreamCheckpointIntegrityError(
                f"Corrupt stream checkpoint manifest JSON '{ckpt_json}': {exc}"
            ) from exc
        if str(manifest.get("schema_version", "")) != STREAM_CHECKPOINT_SCHEMA_VERSION:
            raise StreamCheckpointIntegrityError(
                f"Unsupported stream checkpoint schema_version={manifest.get('schema_version')!r}; "
                f"expected {STREAM_CHECKPOINT_SCHEMA_VERSION!r}."
            )

        # Gate 2: Mandatory `.state.npz` + `.state.npz.sha256.json` sidecar + byte size + SHA-256
        npz_name = str(manifest.get("state_npz_filename", "")).strip()
        if not npz_name:
            raise StreamCheckpointIntegrityError("Manifest missing 'state_npz_filename'.")
        npz_path = ckpt_json.parent / npz_name
        if not npz_path.is_file():
            raise StreamCheckpointIntegrityError(f"Stream checkpoint array archive not found: {npz_path}")
        npz_sidecar = npz_path.with_name(f"{npz_path.name}.sha256.json")
        if not npz_sidecar.is_file():
            raise StreamCheckpointIntegrityError(
                f"Missing mandatory stream checkpoint NPZ sidecar: {npz_sidecar}"
            )
        try:
            npz_sc = json.loads(npz_sidecar.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StreamCheckpointIntegrityError(
                f"Corrupt stream checkpoint NPZ sidecar '{npz_sidecar}': {exc}"
            ) from exc

        actual_npz_size = int(npz_path.stat().st_size)
        actual_npz_sha = _sha256_file(npz_path)
        expected_npz_sha = str(manifest.get("state_npz_sha256", ""))
        if actual_npz_sha.lower() != expected_npz_sha.lower():
            raise StreamCheckpointIntegrityError(
                f"Stream checkpoint NPZ SHA-256 mismatch: expected={expected_npz_sha} actual={actual_npz_sha}"
            )
        if str(npz_sc.get("sha256", "")).lower() != actual_npz_sha.lower():
            raise StreamCheckpointIntegrityError(
                f"Stream checkpoint NPZ sidecar SHA-256 mismatch: expected={npz_sc.get('sha256')} actual={actual_npz_sha}"
            )
        if str(sc.get("state_npz_sha256", "")).lower() != actual_npz_sha.lower():
            raise StreamCheckpointIntegrityError(
                f"Manifest sidecar NPZ SHA-256 mismatch: expected={sc.get('state_npz_sha256')} actual={actual_npz_sha}"
            )
        if "state_npz_byte_size" not in manifest or int(manifest["state_npz_byte_size"]) != actual_npz_size:
            raise StreamCheckpointIntegrityError(
                f"Stream checkpoint NPZ byte_size mismatch: expected={manifest.get('state_npz_byte_size')} actual={actual_npz_size}"
            )
        if "byte_size" not in npz_sc or int(npz_sc["byte_size"]) != actual_npz_size:
            raise StreamCheckpointIntegrityError(
                f"Stream checkpoint NPZ sidecar byte_size mismatch: expected={npz_sc.get('byte_size')} actual={actual_npz_size}"
            )

        # Gates 3–9: Fail-closed verification of all 7 bound runtime identity blocks
        saved_identity = manifest.get("identity")
        if not isinstance(saved_identity, Mapping):
            raise StreamCheckpointIntegrityError("Stream checkpoint manifest missing required 'identity' block.")
        active_identity = self.identity_manifest()
        for id_key in (
            "model_checkpoint_identity",
            "engine_config_fingerprint",
            "filter_coefficients_sha256",
            "representation_fingerprint",
            "entropy_normalizer_identity",
            "calibrator_identity",
            "threshold_policy_identity",
        ):
            if id_key not in saved_identity:
                raise StreamCheckpointIntegrityError(
                    f"Stream checkpoint identity missing required block '{id_key}'."
                )
            if saved_identity[id_key] != active_identity[id_key]:
                raise StreamCheckpointIntegrityError(
                    f"Stream checkpoint '{id_key}' mismatch on restore: "
                    f"checkpoint={saved_identity[id_key]!r} != active_engine={active_identity[id_key]!r}."
                )

        # Gate 10: Validate continuity cursor & load all arrays cleanly before mutating any state
        cont = manifest.get("stream_continuity_state")
        if not isinstance(cont, Mapping):
            raise StreamCheckpointIntegrityError("Manifest missing required 'stream_continuity_state'.")
        for ck in (
            "record_id",
            "segment_id",
            "total_samples_256_ingested",
            "last_packet_end_sample",
            "last_packet_end_time_s",
            "next_window_end_256",
            "decision_index",
        ):
            if ck not in cont:
                raise StreamCheckpointIntegrityError(
                    f"stream_continuity_state missing required key '{ck}'."
                )

        dsp_sc = manifest.get("dsp_scalars")
        if not isinstance(dsp_sc, Mapping):
            raise StreamCheckpointIntegrityError("Manifest missing required 'dsp_scalars'.")
        if bool(dsp_sc.get("use_canonical_dsp")) != bool(self._use_canonical_dsp):
            raise StreamCheckpointIntegrityError(
                f"DSP mode mismatch: checkpoint use_canonical_dsp={dsp_sc.get('use_canonical_dsp')} "
                f"!= active={self._use_canonical_dsp}."
            )

        loaded_arrs: dict[str, np.ndarray] = {}
        try:
            with np.load(npz_path, allow_pickle=False) as arrs:
                for k in arrs.files:
                    loaded_arrs[k] = np.array(arrs[k], dtype=np.float64, copy=True)
        except Exception as exc:
            raise StreamCheckpointIntegrityError(
                f"Failed to read stream checkpoint NPZ archive '{npz_path}': {exc}"
            ) from exc

        for req_k in (
            "sos_main_zi",
            "decim_bb_zi",
            "mb_sos_zi",
            "mb_decim_zi",
            "ring_256",
            "ring_256_ewma",
            "ring_128_bb",
            "ring_128_mb",
            "ewma_mean",
            "ewma_var",
        ):
            if req_k not in loaded_arrs:
                raise StreamCheckpointIntegrityError(f"Stream checkpoint NPZ missing array '{req_k}'.")

        # Validate canonical DSP sub-states before committing mutations
        if self._use_canonical_dsp:
            fc_meta = dict(dsp_sc.get("filter_chain") or {})
            if isinstance(self._filter_chain, CausalSOSFilterChain):
                if fc_meta.get("kind") != "CausalSOSFilterChain":
                    raise StreamCheckpointIntegrityError(
                        f"Filter chain kind mismatch: checkpoint={fc_meta.get('kind')!r} != 'CausalSOSFilterChain'."
                    )
                if fc_meta.get("coefficients_sha256") != self._filter_chain.coefficients_sha256:
                    raise StreamCheckpointIntegrityError("CausalSOSFilterChain coefficients_sha256 mismatch.")
                if bool(fc_meta.get("has_zi")) and "canon_sos_zi" not in loaded_arrs:
                    raise StreamCheckpointIntegrityError("Missing 'canon_sos_zi' array in checkpoint NPZ.")
            elif isinstance(self._filter_chain, CausalMinimumPhaseFIRChain):
                if fc_meta.get("kind") != "CausalMinimumPhaseFIRChain":
                    raise StreamCheckpointIntegrityError(
                        f"Filter chain kind mismatch: checkpoint={fc_meta.get('kind')!r} != 'CausalMinimumPhaseFIRChain'."
                    )
                if fc_meta.get("coefficients_sha256") != self._filter_chain.coefficients_sha256:
                    raise StreamCheckpointIntegrityError("CausalMinimumPhaseFIRChain coefficients_sha256 mismatch.")
                if bool(fc_meta.get("has_zi_stages")):
                    for idx in range(len(self._filter_chain.stage_kernels)):
                        if f"canon_fir_zi_{idx}" not in loaded_arrs:
                            raise StreamCheckpointIntegrityError(
                                f"Missing 'canon_fir_zi_{idx}' array in checkpoint NPZ."
                            )

            dec_meta = dict(dsp_sc.get("decimator") or {})
            if self._decimator is not None:
                if dec_meta.get("coefficients_sha256") != self._decimator.coefficients_sha256:
                    raise StreamCheckpointIntegrityError("CausalPolyphaseDecimator2x coefficients_sha256 mismatch.")
                if bool(dec_meta.get("has_zi")) and "canon_decim_zi" not in loaded_arrs:
                    raise StreamCheckpointIntegrityError("Missing 'canon_decim_zi' array in checkpoint NPZ.")

            mb_meta = dict(dsp_sc.get("multiband_bank") or {})
            if self._mb_bank is not None:
                if mb_meta.get("coefficients_sha256") != self._mb_bank.coefficients_sha256:
                    raise StreamCheckpointIntegrityError("CausalMultibandFilterbank coefficients_sha256 mismatch.")
                if bool(mb_meta.get("has_band_zi")):
                    for b_idx in range(self._mb_bank.n_bands):
                        if f"canon_mb_band_zi_{b_idx}" not in loaded_arrs:
                            raise StreamCheckpointIntegrityError(
                                f"Missing 'canon_mb_band_zi_{b_idx}' array in checkpoint NPZ."
                            )
                mb_decs_meta = list(mb_meta.get("decimators") or [])
                if (self._mb_bank._decimators is None) != (len(mb_decs_meta) == 0):
                    raise StreamCheckpointIntegrityError(
                        "Multiband decimator presence mismatch between checkpoint and active filterbank."
                    )
                if self._mb_bank._decimators is not None:
                    if len(mb_decs_meta) != len(self._mb_bank._decimators):
                        raise StreamCheckpointIntegrityError("Multiband decimator count mismatch in checkpoint.")
                    for b_idx, bd_m in enumerate(mb_decs_meta):
                        if bool(bd_m.get("has_zi")) and f"canon_mb_decim_zi_{b_idx}" not in loaded_arrs:
                            raise StreamCheckpointIntegrityError(
                                f"Missing 'canon_mb_decim_zi_{b_idx}' array in checkpoint NPZ."
                            )

            on_meta = dict(dsp_sc.get("online_normalizer") or {})
            if bool(on_meta.get("present")) != (self._online_normalizer is not None):
                raise StreamCheckpointIntegrityError("CausalOnlineNormalizer presence mismatch in checkpoint.")
            if self._online_normalizer is not None and bool(on_meta.get("has_arrays")):
                if "canon_ewma_mean" not in loaded_arrs or "canon_ewma_var" not in loaded_arrs:
                    raise StreamCheckpointIntegrityError("Missing canonical EWMA mean/var arrays in checkpoint NPZ.")

        # ── All 10 gates passed: atomically commit restored state ─────────────
        self._sos_main_zi = loaded_arrs["sos_main_zi"]
        self._decim_bb_zi = loaded_arrs["decim_bb_zi"]
        self._mb_sos_zi = loaded_arrs["mb_sos_zi"]
        self._mb_decim_zi = loaded_arrs["mb_decim_zi"]
        self._ring_256 = loaded_arrs["ring_256"]
        self._ring_256_ewma = loaded_arrs["ring_256_ewma"]
        self._ring_128_bb = loaded_arrs["ring_128_bb"]
        self._ring_128_mb = loaded_arrs["ring_128_mb"]
        self._ewma_mean = loaded_arrs["ewma_mean"]
        self._ewma_var = loaded_arrs["ewma_var"]

        if self._use_canonical_dsp:
            fc_meta = dict(dsp_sc.get("filter_chain") or {})
            if isinstance(self._filter_chain, CausalSOSFilterChain):
                self._filter_chain._n_channels = (
                    None if fc_meta.get("n_channels") is None else int(fc_meta["n_channels"])
                )
                self._filter_chain._initialized = bool(fc_meta.get("initialized", False))
                self._filter_chain.samples_processed = int(fc_meta.get("samples_processed", 0))
                self._filter_chain._zi = (
                    loaded_arrs["canon_sos_zi"] if bool(fc_meta.get("has_zi")) else None
                )
            elif isinstance(self._filter_chain, CausalMinimumPhaseFIRChain):
                self._filter_chain._n_channels = (
                    None if fc_meta.get("n_channels") is None else int(fc_meta["n_channels"])
                )
                self._filter_chain._initialized = bool(fc_meta.get("initialized", False))
                self._filter_chain.samples_processed = int(fc_meta.get("samples_processed", 0))
                if bool(fc_meta.get("has_zi_stages")):
                    self._filter_chain._zi_stages = [
                        loaded_arrs[f"canon_fir_zi_{idx}"]
                        for idx in range(len(self._filter_chain.stage_kernels))
                    ]
                else:
                    self._filter_chain._zi_stages = None

            if self._decimator is not None:
                dec_meta = dict(dsp_sc.get("decimator") or {})
                self._decimator._n_channels = (
                    None if dec_meta.get("n_channels") is None else int(dec_meta["n_channels"])
                )
                self._decimator._initialized = bool(dec_meta.get("initialized", False))
                self._decimator.phase_offset = int(dec_meta.get("phase_offset", 0)) % 2
                self._decimator.input_samples_processed = int(dec_meta.get("input_samples_processed", 0))
                self._decimator.output_samples_emitted = int(dec_meta.get("output_samples_emitted", 0))
                self._decimator._zi = (
                    loaded_arrs["canon_decim_zi"] if bool(dec_meta.get("has_zi")) else None
                )

            if self._mb_bank is not None:
                mb_meta = dict(dsp_sc.get("multiband_bank") or {})
                self._mb_bank._n_channels = (
                    None if mb_meta.get("n_channels") is None else int(mb_meta["n_channels"])
                )
                self._mb_bank._initialized = bool(mb_meta.get("initialized", False))
                self._mb_bank.input_samples_processed = int(mb_meta.get("input_samples_processed", 0))
                self._mb_bank.output_samples_emitted = int(mb_meta.get("output_samples_emitted", 0))
                if bool(mb_meta.get("has_band_zi")):
                    self._mb_bank._band_zi = [
                        loaded_arrs[f"canon_mb_band_zi_{b_idx}"]
                        for b_idx in range(self._mb_bank.n_bands)
                    ]
                else:
                    self._mb_bank._band_zi = None
                if self._mb_bank._decimators is not None:
                    for b_idx, (b_dec, bd_m) in enumerate(
                        zip(self._mb_bank._decimators, list(mb_meta.get("decimators") or []))
                    ):
                        b_dec._n_channels = (
                            None if bd_m.get("n_channels") is None else int(bd_m["n_channels"])
                        )
                        b_dec._initialized = bool(bd_m.get("initialized", False))
                        b_dec.phase_offset = int(bd_m.get("phase_offset", 0)) % 2
                        b_dec.input_samples_processed = int(bd_m.get("input_samples_processed", 0))
                        b_dec.output_samples_emitted = int(bd_m.get("output_samples_emitted", 0))
                        b_dec._zi = (
                            loaded_arrs[f"canon_mb_decim_zi_{b_idx}"] if bool(bd_m.get("has_zi")) else None
                        )

            if self._online_normalizer is not None:
                on_meta = dict(dsp_sc.get("online_normalizer") or {})
                fs = on_meta.get("feature_shape")
                self._online_normalizer._feature_shape = None if fs is None else tuple(int(v) for v in fs)
                self._online_normalizer._count = int(on_meta.get("count", 0))
                if bool(on_meta.get("has_arrays")):
                    self._online_normalizer._mean = loaded_arrs["canon_ewma_mean"]
                    self._online_normalizer._var = loaded_arrs["canon_ewma_var"]
                else:
                    self._online_normalizer._mean = None
                    self._online_normalizer._var = None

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
        self._last_record_id = str(cont["record_id"])
        self._last_segment_id = str(cont["segment_id"])
        self._total_samples_256_ingested = int(cont["total_samples_256_ingested"])
        self._last_packet_end_sample = (
            None if cont["last_packet_end_sample"] is None else int(cont["last_packet_end_sample"])
        )
        self._last_packet_end_time_s = (
            None if cont["last_packet_end_time_s"] is None else float(cont["last_packet_end_time_s"])
        )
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
        self.last_decision_debug = None
        for k in self._accum_stage_ms:
            self._accum_stage_ms[k] = 0.0

        return {
            "schema_version": STREAM_CHECKPOINT_SCHEMA_VERSION,
            "restored_from": str(ckpt_json),
            "checkpoint_sha256": actual_json_sha,
            "state_npz_sha256": actual_npz_sha,
            "n_decisions_emitted": int(self._n_decisions_emitted),
            "samples_256_in_seg": int(self._samples_256_in_seg),
            "total_samples_256_ingested": int(self._total_samples_256_ingested),
            "last_record_id": self._last_record_id,
            "last_packet_end_sample": self._last_packet_end_sample,
        }


class StreamGenerationCheckpointManager:
    """Multi-generation atomic streaming checkpoint manager with automatic verified fallback.

    Retains `>= 2` verified generations (`stream_gen_XXXXXX.ckpt.json` + `.state.npz` +
    both `.sha256.json` sidecars), commits `latest_stream_manifest.json` strictly LAST
    (locally and optionally via `DurableCloudSyncManager`), and automatically falls back
    to the newest intact older generation if the latest generation or manifest is corrupt.
    """

    def __init__(
        self,
        checkpoints_dir: Path | str,
        *,
        keep_generations: int = 2,
        durable_sync: DurableCloudSyncManager | None = None,
        sync_label: str = "stream_checkpoints",
    ) -> None:
        if int(keep_generations) < 2:
            raise ValueError(f"keep_generations must be >= 2 for fallback safety, got {keep_generations}.")
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.keep_generations = int(keep_generations)
        self.durable_sync = durable_sync
        self.sync_label = str(sync_label).strip("/") or "stream_checkpoints"
        self.latest_manifest_path = self.checkpoints_dir / "latest_stream_manifest.json"
        self.latest_manifest_sidecar_path = self.checkpoints_dir / "latest_stream_manifest.json.sha256.json"

    def list_generations(self) -> list[tuple[int, Path]]:
        """List on-disk `stream_gen_XXXXXX.ckpt.json` generations sorted ascending by generation number."""
        found: list[tuple[int, Path]] = []
        if not self.checkpoints_dir.is_dir():
            return found
        for p in self.checkpoints_dir.iterdir():
            if not p.is_file():
                continue
            m = _STREAM_GEN_RE.match(p.name)
            if m:
                found.append((int(m.group(1)), p))
        found.sort(key=lambda item: item[0])
        return found

    def _next_generation_num(self) -> int:
        gens = self.list_generations()
        max_num = gens[-1][0] if gens else 0
        if self.latest_manifest_path.is_file():
            try:
                raw = json.loads(self.latest_manifest_path.read_text(encoding="utf-8"))
                max_num = max(max_num, int(raw.get("latest_generation_num", 0)))
            except Exception:
                pass
        return max_num + 1

    def _delete_generation_bundle(self, ckpt_path: Path) -> None:
        npz_path = ckpt_path.with_suffix(".state.npz")
        for target in (
            ckpt_path,
            ckpt_path.with_name(f"{ckpt_path.name}.sha256.json"),
            npz_path,
            npz_path.with_name(f"{npz_path.name}.sha256.json"),
        ):
            target.unlink(missing_ok=True)

    def save_generation(
        self,
        engine: CausalStreamingEngine,
        *,
        reason: str = "periodic",
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save a new verified generation, commit `latest_stream_manifest.json` LAST, then prune."""
        gen_num = self._next_generation_num()
        gen_id = f"stream_gen_{gen_num:06d}"
        ckpt_path = self.checkpoints_dir / f"{gen_id}.ckpt.json"

        # 1. Atomically write `.state.npz` + sidecar + `.ckpt.json` + sidecar
        receipt = engine.save_stream_checkpoint(ckpt_path)
        sync_receipts: list[dict[str, Any]] = []

        # 2. Mirror generation payload & sidecars FIRST (before committing latest_stream_manifest)
        if self.durable_sync is not None:
            for local_str, exp_sha in (
                (receipt["state_npz_path"], receipt["state_npz_sha256"]),
                (receipt["state_npz_sidecar_path"], None),
                (receipt["checkpoint_path"], receipt["checkpoint_sha256"]),
                (receipt["checkpoint_sidecar_path"], None),
            ):
                lp = Path(local_str)
                sync_receipts.append(
                    self.durable_sync.sync_file_verified(
                        lp,
                        f"{self.sync_label}/{lp.name}",
                        expected_sha256=exp_sha,
                    )
                )

        # 3. Build retained generation list and commit `latest_stream_manifest.json` LAST
        all_gens = self.list_generations()
        keep_slice = all_gens[-self.keep_generations :]
        prune_slice = all_gens[: max(0, len(all_gens) - self.keep_generations)]

        gen_records: list[dict[str, Any]] = []
        for g_num, g_path in reversed(keep_slice):
            g_id = f"stream_gen_{g_num:06d}"
            g_npz = g_path.with_suffix(".state.npz")
            gen_records.append(
                {
                    "generation_num": int(g_num),
                    "generation_id": g_id,
                    "checkpoint_filename": g_path.name,
                    "checkpoint_sha256": _sha256_file(g_path),
                    "state_npz_filename": g_npz.name,
                    "state_npz_sha256": _sha256_file(g_npz) if g_npz.is_file() else "",
                }
            )

        latest_manifest = {
            "schema_version": STREAM_CHECKPOINT_SCHEMA_VERSION,
            "latest_generation_num": int(gen_num),
            "latest_generation_id": gen_id,
            "latest_checkpoint_filename": ckpt_path.name,
            "latest_checkpoint_sha256": receipt["checkpoint_sha256"],
            "latest_state_npz_filename": Path(receipt["state_npz_path"]).name,
            "latest_state_npz_sha256": receipt["state_npz_sha256"],
            "reason": str(reason),
            "saved_utc": receipt["saved_utc"],
            "keep_generations": int(self.keep_generations),
            "identity": engine.identity_manifest(),
            "generations": gen_records,
            "metadata": dict(metadata or {}),
        }
        lat_sha, lat_size = _write_json_atomic(self.latest_manifest_path, latest_manifest)
        _write_json_atomic(
            self.latest_manifest_sidecar_path,
            {
                "schema_version": STREAM_CHECKPOINT_SCHEMA_VERSION,
                "filename": self.latest_manifest_path.name,
                "sha256": lat_sha,
                "byte_size": int(lat_size),
                "latest_generation_id": gen_id,
                "latest_checkpoint_sha256": receipt["checkpoint_sha256"],
                "saved_utc": receipt["saved_utc"],
            },
        )

        # 4. Sync `latest_stream_manifest.json` + sidecar LAST
        if self.durable_sync is not None:
            sync_receipts.append(
                self.durable_sync.sync_file_verified(
                    self.latest_manifest_path,
                    f"{self.sync_label}/{self.latest_manifest_path.name}",
                    expected_sha256=lat_sha,
                )
            )
            sync_receipts.append(
                self.durable_sync.sync_file_verified(
                    self.latest_manifest_sidecar_path,
                    f"{self.sync_label}/{self.latest_manifest_sidecar_path.name}",
                )
            )

        # 5. Prune generations strictly older than `keep_generations` ONLY AFTER commit & sync
        pruned_ids: list[str] = []
        for g_num, g_path in prune_slice:
            self._delete_generation_bundle(g_path)
            pruned_ids.append(f"stream_gen_{g_num:06d}")

        return {
            **receipt,
            "generation_num": int(gen_num),
            "generation_id": gen_id,
            "latest_manifest_path": str(self.latest_manifest_path),
            "latest_manifest_sha256": lat_sha,
            "retained_generations": [f"stream_gen_{n:06d}" for n, _ in keep_slice],
            "pruned_generations": pruned_ids,
            "sync_receipts": sync_receipts,
        }

    def load_latest_valid(self, engine: CausalStreamingEngine) -> dict[str, Any]:
        """Load the newest verified generation, automatically falling back to older intact generations."""
        candidates: list[Path] = []
        seen_names: set[str] = set()
        latest_manifest_error: str | None = None

        if self.latest_manifest_path.is_file():
            try:
                if not self.latest_manifest_sidecar_path.is_file():
                    raise StreamCheckpointIntegrityError(
                        f"Missing latest_stream_manifest sidecar: {self.latest_manifest_sidecar_path}"
                    )
                l_sc = json.loads(self.latest_manifest_sidecar_path.read_text(encoding="utf-8"))
                actual_l_sha = _sha256_file(self.latest_manifest_path)
                actual_l_size = int(self.latest_manifest_path.stat().st_size)
                if (
                    str(l_sc.get("sha256", "")).lower() != actual_l_sha.lower()
                    or int(l_sc.get("byte_size", -1)) != actual_l_size
                ):
                    raise StreamCheckpointIntegrityError("latest_stream_manifest.json SHA-256/size mismatch.")
                l_man = json.loads(self.latest_manifest_path.read_text(encoding="utf-8"))
                prim_name = str(l_man.get("latest_checkpoint_filename", "")).strip()
                if prim_name:
                    candidates.append(self.checkpoints_dir / prim_name)
                    seen_names.add(prim_name)
                for g_rec in list(l_man.get("generations") or []):
                    fn = str(g_rec.get("checkpoint_filename", "")).strip()
                    if fn and fn not in seen_names:
                        candidates.append(self.checkpoints_dir / fn)
                        seen_names.add(fn)
            except Exception as exc:
                latest_manifest_error = str(exc)

        # Always append all on-disk generations descending so a corrupted latest manifest still recovers!
        for _, g_path in reversed(self.list_generations()):
            if g_path.name not in seen_names:
                candidates.append(g_path)
                seen_names.add(g_path.name)

        if not candidates:
            raise StreamCheckpointIntegrityError(
                f"No stream checkpoint generations found in {self.checkpoints_dir}."
            )

        fallback_errors: list[dict[str, str]] = []
        for idx, cand in enumerate(candidates):
            try:
                restore_rec = engine.load_stream_checkpoint(cand)
                gen_id = cand.name.removesuffix(".ckpt.json")
                return {
                    **restore_rec,
                    "restored_generation_id": gen_id,
                    "used_fallback": bool(idx > 0 or latest_manifest_error is not None),
                    "latest_manifest_error": latest_manifest_error,
                    "fallback_errors": fallback_errors,
                }
            except (
                StreamCheckpointIntegrityError,
                ValueError,
                FileNotFoundError,
                OSError,
                KeyError,
                json.JSONDecodeError,
            ) as exc:
                fallback_errors.append({"checkpoint": cand.name, "error": str(exc)})

        raise StreamCheckpointIntegrityError(
            f"All {len(candidates)} stream checkpoint generations failed verification: {fallback_errors}"
        )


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
