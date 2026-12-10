"""Versioned shared data contract for offline (Branch A) and causal (Branch B) EEG pipelines.

All core data structures are patient-agnostic and montage-agnostic so any CHB-MIT
patient (or compatible scalp/intracranial EEG cohort) can be processed purely via
configuration without hardcoded patient IDs, channel counts, file counts, or event counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping

DATA_CONTRACT_VERSION: str = "1.0.0"
FEATURE_SCHEMA_VERSION_DEFAULT: str = "1.0.0"

# Explicit sentinel conventions for missing/non-applicable target metadata.
EVENT_ID_NONE: str | None = None
EVENT_ID_CSV_NONE: str = ""
TTS_NONE_SENTINEL: float = math.nan
TTS_CSV_NONE: str = ""
LABEL_EXCLUDED_VALUE: float = -1.0


class BranchMode(str, Enum):
    """Execution branch separating offline research from causal real-time streaming."""

    BRANCH_A_OFFLINE = "branch_a_offline"
    BRANCH_B_CAUSAL_STREAMING = "branch_b_causal_streaming"


class ProtocolId(str, Enum):
    """Labeling and split protocol identifier."""

    A0_FILE_LOCAL = "A0"
    A1_TIMELINE_CROSS_FILE = "A1"


class LabelClass(str, Enum):
    """Semantic window class distinct from continuous urgency target."""

    INTERICTAL = "interictal"
    PREICTAL = "preictal"
    SPH = "sph"
    ICTAL = "ictal"
    POSTICTAL = "postictal"
    EXCLUDED = "excluded"


class SplitRole(str, Enum):
    """Four-way disjoint fold role."""

    FIT_TRAIN = "fit_train"
    INNER_VALIDATION = "inner_validation"
    CALIBRATION = "calibration"
    OUTER_TEST = "outer_test"


class RepresentationKind(str, Enum):
    """Supported EEG tensor representations under the shared data contract."""

    BROADBAND_EEG = "broadband_eeg"
    MULTIBAND_EEG = "multiband_eeg"
    ENTROPY_FEATURES = "entropy_features"
    SPECTROGRAM_2D = "spectrogram_2d"
    VIT_PATCHES = "vit_patches"


class FrameworkTarget(str, Enum):
    """Supported deep-learning / array backend targets."""

    NUMPY = "numpy"
    TENSORFLOW_KERAS = "tensorflow_keras"
    PYTORCH = "pytorch"


# Strict separation between legitimate model inputs and target/oracle metadata.
MODEL_INPUT_FIELDS: frozenset[str] = frozenset(
    {
        "broadband",
        "multiband",
        "temporal",
        "entropy",
        "spectrogram",
        "vit_patches",
        "channel_mask",
        "sampling_rate",
        "window_duration_s",
        "baseline_band_power",
    }
)

TARGET_AND_ORACLE_FIELDS: frozenset[str] = frozenset(
    {
        "label",
        "y",
        "y_true",
        "y_bin",
        "label_class",
        "tts",
        "time_to_seizure",
        "future_tts",
        "event_id",
        "seizure_onset_s",
        "seizure_offset_s",
        "patient_onset_s",
        "patient_offset_s",
        "seizure_times",
        "sop_s",
        "preictal_horizon_s",
        "sph_s",
        "post_ictal_s",
        "is_preictal",
        "is_sph",
        "is_ictal",
        "is_postictal",
        "is_early_warning_eligible",
        "split_role",
        "fold_id",
        "adaptive_sop_s",
    }
)

MANDATORY_WINDOW_INDEX_FIELDS: tuple[str, ...] = (
    "patient_id",
    "record_id",
    "segment_id",
    "event_id",
    "window_id",
    "window_start_sample",
    "window_end_sample",
    "patient_start_time",
    "patient_end_time",
    "sampling_rate",
    "channel_mapping_id",
    "label",
    "label_class",
    "tts",
    "preprocessing_id",
    "feature_schema_version",
)


def serialize_optional_float(value: float | None, *, for_csv: bool = False) -> float | str | None:
    """Serialize float where NaN/None maps to None in JSON and empty string in CSV."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return TTS_CSV_NONE if for_csv else None
    if not math.isfinite(float(value)):
        raise ValueError(f"Non-finite non-NaN float cannot be serialized cleanly: {value!r}")
    return float(value)


def parse_optional_float(raw: Any) -> float:
    """Parse JSON/CSV optional float back into float or math.nan sentinel."""
    if raw is None:
        return math.nan
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped == "" or stripped.lower() in {"nan", "none", "null"}:
            return math.nan
        return float(stripped)
    val = float(raw)
    return math.nan if math.isnan(val) else val


def serialize_optional_str(value: str | None, *, for_csv: bool = False) -> str | None:
    """Serialize optional identifier where None maps to '' in CSV and None in JSON."""
    if value is None or value == "":
        return EVENT_ID_CSV_NONE if for_csv else None
    return str(value)


def parse_optional_str(raw: Any) -> str | None:
    """Parse JSON/CSV optional identifier back into str or None."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() in {"none", "null", "nan"}:
        return None
    return text


def validate_no_target_leakage_in_inputs(input_keys: Iterable[str]) -> None:
    """Reject any model input dictionary/schema containing target or oracle metadata keys."""
    normalized = {str(k).strip().lower() for k in input_keys}
    forbidden_lower = {k.lower() for k in TARGET_AND_ORACLE_FIELDS}
    leaked = sorted(normalized & forbidden_lower)
    if leaked:
        raise ValueError(
            "Target/oracle metadata leakage detected in model inputs: "
            f"{leaked}. Remove these fields from model inputs before inference or training."
        )


def validate_window_input_payload(
    inputs: Mapping[str, Any],
    *,
    require_known_input_keys: bool = False,
) -> None:
    """Validate a model input mapping against target/oracle leakage rules."""
    validate_no_target_leakage_in_inputs(inputs.keys())
    if require_known_input_keys:
        unknown = sorted(set(inputs.keys()) - MODEL_INPUT_FIELDS)
        if unknown:
            raise ValueError(
                f"Unknown model input keys {unknown}; allowed keys: {sorted(MODEL_INPUT_FIELDS)}"
            )


@dataclass(frozen=True)
class TensorRepresentationSpec:
    """Explicit tensor contract bridging Branch A/B, 256 Hz/downsampled, TF/Keras & PyTorch."""

    representation_id: str
    kind: RepresentationKind
    branch_mode: BranchMode
    sampling_rate_hz: float
    window_duration_s: float
    downsample_factor: int
    canonical_axis_order: tuple[str, ...]
    tf_keras_axis_order: tuple[str, ...]
    pytorch_axis_order: tuple[str, ...]
    dtype: str = "float32"
    unit: str = "uV_or_zscore"
    causal_guaranteed: bool = False
    n_bands: int | None = None
    freq_bins: int | None = None
    patch_size: tuple[int, int] | None = None
    feature_schema_version: str = FEATURE_SCHEMA_VERSION_DEFAULT
    contract_version: str = DATA_CONTRACT_VERSION

    def validate(self) -> None:
        if self.sampling_rate_hz <= 0:
            raise ValueError(f"sampling_rate_hz must be > 0, got {self.sampling_rate_hz}")
        if self.window_duration_s <= 0:
            raise ValueError(f"window_duration_s must be > 0, got {self.window_duration_s}")
        if self.downsample_factor < 1:
            raise ValueError(f"downsample_factor must be >= 1, got {self.downsample_factor}")
        if self.branch_mode == BranchMode.BRANCH_B_CAUSAL_STREAMING and not self.causal_guaranteed:
            raise ValueError(
                f"Branch B representation '{self.representation_id}' must set causal_guaranteed=True."
            )
        if not self.canonical_axis_order or not self.tf_keras_axis_order or not self.pytorch_axis_order:
            raise ValueError("Axis orders must be non-empty tuples.")

    @property
    def effective_sampling_rate_hz(self) -> float:
        return self.sampling_rate_hz / float(self.downsample_factor)

    @property
    def n_time_steps(self) -> int:
        return int(round(self.window_duration_s * self.effective_sampling_rate_hz))

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "representation_id": self.representation_id,
            "kind": self.kind.value,
            "branch_mode": self.branch_mode.value,
            "sampling_rate_hz": self.sampling_rate_hz,
            "window_duration_s": self.window_duration_s,
            "downsample_factor": self.downsample_factor,
            "effective_sampling_rate_hz": self.effective_sampling_rate_hz,
            "n_time_steps": self.n_time_steps,
            "canonical_axis_order": list(self.canonical_axis_order),
            "tf_keras_axis_order": list(self.tf_keras_axis_order),
            "pytorch_axis_order": list(self.pytorch_axis_order),
            "dtype": self.dtype,
            "unit": self.unit,
            "causal_guaranteed": self.causal_guaranteed,
            "n_bands": self.n_bands,
            "freq_bins": self.freq_bins,
            "patch_size": list(self.patch_size) if self.patch_size is not None else None,
            "feature_schema_version": self.feature_schema_version,
            "contract_version": self.contract_version,
        }


def default_representation_catalog(
    sampling_rate_hz: float = 256.0,
    window_duration_s: float = 10.0,
    n_bands: int = 5,
) -> dict[str, TensorRepresentationSpec]:
    """Standard catalog covering Branch A offline, Branch B causal, multiband, entropy, and ViT/spectrogram."""
    specs = [
        TensorRepresentationSpec(
            representation_id="broadband_256hz_offline_v1",
            kind=RepresentationKind.BROADBAND_EEG,
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            sampling_rate_hz=sampling_rate_hz,
            window_duration_s=window_duration_s,
            downsample_factor=1,
            canonical_axis_order=("batch", "channels", "time"),
            tf_keras_axis_order=("batch", "time", "channels"),
            pytorch_axis_order=("batch", "channels", "time"),
            unit="uV",
            causal_guaranteed=False,
        ),
        TensorRepresentationSpec(
            representation_id="broadband_256hz_causal_v1",
            kind=RepresentationKind.BROADBAND_EEG,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            sampling_rate_hz=sampling_rate_hz,
            window_duration_s=window_duration_s,
            downsample_factor=1,
            canonical_axis_order=("batch", "channels", "time"),
            tf_keras_axis_order=("batch", "time", "channels"),
            pytorch_axis_order=("batch", "channels", "time"),
            unit="uV",
            causal_guaranteed=True,
        ),
        TensorRepresentationSpec(
            representation_id="multiband_128hz_offline_v1",
            kind=RepresentationKind.MULTIBAND_EEG,
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            sampling_rate_hz=sampling_rate_hz,
            window_duration_s=window_duration_s,
            downsample_factor=2,
            canonical_axis_order=("batch", "bands", "channels", "time"),
            tf_keras_axis_order=("batch", "time", "bands_x_channels"),
            pytorch_axis_order=("batch", "bands", "channels", "time"),
            unit="zscore_with_baseline_context",
            causal_guaranteed=False,
            n_bands=n_bands,
        ),
        TensorRepresentationSpec(
            representation_id="multiband_256hz_causal_v1",
            kind=RepresentationKind.MULTIBAND_EEG,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            sampling_rate_hz=sampling_rate_hz,
            window_duration_s=window_duration_s,
            downsample_factor=1,
            canonical_axis_order=("batch", "bands", "channels", "time"),
            tf_keras_axis_order=("batch", "time", "bands_x_channels"),
            pytorch_axis_order=("batch", "bands", "channels", "time"),
            unit="train_referenced_zscore",
            causal_guaranteed=True,
            n_bands=n_bands,
        ),
        TensorRepresentationSpec(
            representation_id="entropy_3xC_v1",
            kind=RepresentationKind.ENTROPY_FEATURES,
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            sampling_rate_hz=sampling_rate_hz,
            window_duration_s=window_duration_s,
            downsample_factor=1,
            canonical_axis_order=("batch", "features"),
            tf_keras_axis_order=("batch", "features"),
            pytorch_axis_order=("batch", "features"),
            unit="train_robust_scaled",
            causal_guaranteed=True,
        ),
        TensorRepresentationSpec(
            representation_id="spectrogram_2d_vit_adapter_v1",
            kind=RepresentationKind.SPECTROGRAM_2D,
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            sampling_rate_hz=sampling_rate_hz,
            window_duration_s=window_duration_s,
            downsample_factor=1,
            canonical_axis_order=("batch", "channels", "freq_bins", "time_frames"),
            tf_keras_axis_order=("batch", "freq_bins", "time_frames", "channels"),
            pytorch_axis_order=("batch", "channels", "freq_bins", "time_frames"),
            unit="log_power_uV2_per_Hz",
            causal_guaranteed=False,
            freq_bins=64,
            patch_size=(8, 8),
        ),
    ]
    for spec in specs:
        spec.validate()
    return {s.representation_id: s for s in specs}


@dataclass(frozen=True)
class ChannelMappingSpec:
    """Explicit montage and channel ordering specification preventing silent column mismatch."""

    channel_mapping_id: str
    montage_scheme: str
    canonical_channels: tuple[str, ...]
    expected_sampling_rate_hz: float
    unit: str = "uV"
    volts_to_unit_scale: float = 1e6
    dedup_policy: str = "keep_first_occurrence"
    excluded_auxiliary_channels: tuple[str, ...] = ()
    raw_to_canonical_aliases: Mapping[str, str] = field(default_factory=dict)
    patient_id: str | None = None
    contract_version: str = DATA_CONTRACT_VERSION

    def validate(self) -> None:
        if not self.channel_mapping_id.strip():
            raise ValueError("channel_mapping_id must be non-empty.")
        if not self.canonical_channels:
            raise ValueError("canonical_channels must contain at least one channel.")
        if len(set(self.canonical_channels)) != len(self.canonical_channels):
            raise ValueError(f"canonical_channels contains duplicates: {self.canonical_channels}")
        if self.expected_sampling_rate_hz <= 0:
            raise ValueError(
                f"expected_sampling_rate_hz must be > 0, got {self.expected_sampling_rate_hz}"
            )
        if self.volts_to_unit_scale <= 0:
            raise ValueError(f"volts_to_unit_scale must be > 0, got {self.volts_to_unit_scale}")

    @property
    def n_channels(self) -> int:
        return len(self.canonical_channels)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "channel_mapping_id": self.channel_mapping_id,
            "patient_id": self.patient_id,
            "montage_scheme": self.montage_scheme,
            "n_channels": self.n_channels,
            "canonical_channels": list(self.canonical_channels),
            "expected_sampling_rate_hz": self.expected_sampling_rate_hz,
            "unit": self.unit,
            "volts_to_unit_scale": self.volts_to_unit_scale,
            "dedup_policy": self.dedup_policy,
            "excluded_auxiliary_channels": list(self.excluded_auxiliary_channels),
            "raw_to_canonical_aliases": dict(self.raw_to_canonical_aliases),
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ChannelMappingSpec:
        spec = cls(
            channel_mapping_id=str(payload["channel_mapping_id"]),
            montage_scheme=str(payload["montage_scheme"]),
            canonical_channels=tuple(str(c) for c in payload["canonical_channels"]),
            expected_sampling_rate_hz=float(payload["expected_sampling_rate_hz"]),
            unit=str(payload.get("unit", "uV")),
            volts_to_unit_scale=float(payload.get("volts_to_unit_scale", 1e6)),
            dedup_policy=str(payload.get("dedup_policy", "keep_first_occurrence")),
            excluded_auxiliary_channels=tuple(
                str(c) for c in payload.get("excluded_auxiliary_channels", ())
            ),
            raw_to_canonical_aliases={
                str(k): str(v) for k, v in payload.get("raw_to_canonical_aliases", {}).items()
            },
            patient_id=parse_optional_str(payload.get("patient_id")),
            contract_version=str(payload.get("contract_version", DATA_CONTRACT_VERSION)),
        )
        spec.validate()
        return spec


@dataclass(frozen=True)
class SeizureEvent:
    """Canonical annotated seizure event tied to both file-local and patient-timeline coordinates."""

    event_id: str
    patient_id: str
    record_id: str
    filename: str
    seizure_index_in_file: int
    file_onset_s: float
    file_offset_s: float
    patient_onset_s: float | None = None
    patient_offset_s: float | None = None
    source: str = "summary"
    contract_version: str = DATA_CONTRACT_VERSION

    def validate(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event_id must be non-empty.")
        if self.seizure_index_in_file < 1:
            raise ValueError(f"seizure_index_in_file must be >= 1, got {self.seizure_index_in_file}")
        if self.file_onset_s < 0:
            raise ValueError(f"file_onset_s must be >= 0, got {self.file_onset_s}")
        if self.file_offset_s <= self.file_onset_s:
            raise ValueError(
                f"file_offset_s ({self.file_offset_s}) must be > file_onset_s ({self.file_onset_s})"
            )
        if self.patient_onset_s is not None and self.patient_offset_s is not None:
            if self.patient_offset_s <= self.patient_onset_s:
                raise ValueError(
                    f"patient_offset_s ({self.patient_offset_s}) must be > patient_onset_s ({self.patient_onset_s})"
                )

    @property
    def duration_s(self) -> float:
        return float(self.file_offset_s - self.file_onset_s)

    def to_dict(self, *, for_csv: bool = False) -> dict[str, Any]:
        self.validate()
        return {
            "event_id": self.event_id,
            "patient_id": self.patient_id,
            "record_id": self.record_id,
            "filename": self.filename,
            "seizure_index_in_file": self.seizure_index_in_file,
            "file_onset_s": float(self.file_onset_s),
            "file_offset_s": float(self.file_offset_s),
            "duration_s": self.duration_s,
            "patient_onset_s": serialize_optional_float(self.patient_onset_s, for_csv=for_csv),
            "patient_offset_s": serialize_optional_float(self.patient_offset_s, for_csv=for_csv),
            "source": self.source,
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SeizureEvent:
        p_on = parse_optional_float(payload.get("patient_onset_s"))
        p_off = parse_optional_float(payload.get("patient_offset_s"))
        ev = cls(
            event_id=str(payload["event_id"]),
            patient_id=str(payload["patient_id"]),
            record_id=str(payload["record_id"]),
            filename=str(payload["filename"]),
            seizure_index_in_file=int(payload["seizure_index_in_file"]),
            file_onset_s=float(payload["file_onset_s"]),
            file_offset_s=float(payload["file_offset_s"]),
            patient_onset_s=None if math.isnan(p_on) else p_on,
            patient_offset_s=None if math.isnan(p_off) else p_off,
            source=str(payload.get("source", "summary")),
            contract_version=str(payload.get("contract_version", DATA_CONTRACT_VERSION)),
        )
        ev.validate()
        return ev


@dataclass(frozen=True)
class RecordMetadata:
    """Verified per-EDF file metadata uniting binary EDF headers, MNE, summary, and integrity hashes."""

    record_id: str
    patient_id: str
    filename: str
    relative_path: str
    byte_size: int
    sha256: str
    edf_start_date: str
    edf_start_time: str
    n_records: int
    record_duration_s: float
    edf_duration_s: float
    sampling_rate_hz: float
    n_samples: int
    n_raw_channels: int
    raw_channel_names: tuple[str, ...]
    n_seizures: int
    has_seizure_file: bool
    integrity_ok: bool
    upstream_sha256: str | None = None
    upstream_sha256_verified: bool | None = None
    edf_start_iso: str | None = None
    summary_start_time: str | None = None
    summary_end_time: str | None = None
    summary_duration_s: float | None = None
    duration_mismatch_s: float | None = None
    n_canonical_channels: int | None = None
    channel_mapping_id: str | None = None
    integrity_issues: tuple[str, ...] = ()
    contract_version: str = DATA_CONTRACT_VERSION

    def validate(self) -> None:
        if not self.record_id.strip() or not self.patient_id.strip() or not self.filename.strip():
            raise ValueError("record_id, patient_id, and filename must be non-empty.")
        if self.byte_size < 0:
            raise ValueError(f"byte_size must be >= 0, got {self.byte_size}")
        if self.sampling_rate_hz <= 0:
            raise ValueError(f"sampling_rate_hz must be > 0, got {self.sampling_rate_hz}")
        if self.edf_duration_s < 0 or self.n_samples < 0:
            raise ValueError("edf_duration_s and n_samples must be non-negative.")
        if self.n_raw_channels != len(self.raw_channel_names):
            raise ValueError(
                f"n_raw_channels ({self.n_raw_channels}) != len(raw_channel_names) ({len(self.raw_channel_names)})"
            )

    def to_dict(self, *, for_csv: bool = False) -> dict[str, Any]:
        self.validate()
        return {
            "record_id": self.record_id,
            "patient_id": self.patient_id,
            "filename": self.filename,
            "relative_path": self.relative_path,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "upstream_sha256": serialize_optional_str(self.upstream_sha256, for_csv=for_csv),
            "upstream_sha256_verified": (
                "" if (for_csv and self.upstream_sha256_verified is None) else self.upstream_sha256_verified
            ),
            "edf_start_date": self.edf_start_date,
            "edf_start_time": self.edf_start_time,
            "edf_start_iso": serialize_optional_str(self.edf_start_iso, for_csv=for_csv),
            "summary_start_time": serialize_optional_str(self.summary_start_time, for_csv=for_csv),
            "summary_end_time": serialize_optional_str(self.summary_end_time, for_csv=for_csv),
            "n_records": self.n_records,
            "record_duration_s": self.record_duration_s,
            "edf_duration_s": self.edf_duration_s,
            "summary_duration_s": serialize_optional_float(self.summary_duration_s, for_csv=for_csv),
            "duration_mismatch_s": serialize_optional_float(self.duration_mismatch_s, for_csv=for_csv),
            "sampling_rate_hz": self.sampling_rate_hz,
            "n_samples": self.n_samples,
            "n_raw_channels": self.n_raw_channels,
            "raw_channel_names": "|".join(self.raw_channel_names) if for_csv else list(self.raw_channel_names),
            "n_canonical_channels": (
                "" if (for_csv and self.n_canonical_channels is None) else self.n_canonical_channels
            ),
            "channel_mapping_id": serialize_optional_str(self.channel_mapping_id, for_csv=for_csv),
            "n_seizures": self.n_seizures,
            "has_seizure_file": self.has_seizure_file,
            "integrity_ok": self.integrity_ok,
            "integrity_issues": "; ".join(self.integrity_issues) if for_csv else list(self.integrity_issues),
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RecordMetadata:
        raw_ch = payload["raw_channel_names"]
        if isinstance(raw_ch, str):
            raw_ch_tuple = tuple(c for c in raw_ch.split("|") if c)
        else:
            raw_ch_tuple = tuple(str(c) for c in raw_ch)

        raw_issues = payload.get("integrity_issues", ())
        if isinstance(raw_issues, str):
            issues_tuple = tuple(s.strip() for s in raw_issues.split(";") if s.strip())
        else:
            issues_tuple = tuple(str(s) for s in raw_issues)

        sum_dur = parse_optional_float(payload.get("summary_duration_s"))
        dur_mis = parse_optional_float(payload.get("duration_mismatch_s"))
        up_ver_raw = payload.get("upstream_sha256_verified")
        if up_ver_raw in (None, "", "None", "null"):
            up_ver: bool | None = None
        elif isinstance(up_ver_raw, bool):
            up_ver = up_ver_raw
        else:
            up_ver = str(up_ver_raw).strip().lower() == "true"

        n_canon_raw = payload.get("n_canonical_channels")
        n_canon = None if n_canon_raw in (None, "", "None", "null") else int(n_canon_raw)

        rec = cls(
            record_id=str(payload["record_id"]),
            patient_id=str(payload["patient_id"]),
            filename=str(payload["filename"]),
            relative_path=str(payload["relative_path"]),
            byte_size=int(payload["byte_size"]),
            sha256=str(payload["sha256"]),
            upstream_sha256=parse_optional_str(payload.get("upstream_sha256")),
            upstream_sha256_verified=up_ver,
            edf_start_date=str(payload["edf_start_date"]),
            edf_start_time=str(payload["edf_start_time"]),
            edf_start_iso=parse_optional_str(payload.get("edf_start_iso")),
            summary_start_time=parse_optional_str(payload.get("summary_start_time")),
            summary_end_time=parse_optional_str(payload.get("summary_end_time")),
            n_records=int(payload["n_records"]),
            record_duration_s=float(payload["record_duration_s"]),
            edf_duration_s=float(payload["edf_duration_s"]),
            summary_duration_s=None if math.isnan(sum_dur) else sum_dur,
            duration_mismatch_s=None if math.isnan(dur_mis) else dur_mis,
            sampling_rate_hz=float(payload["sampling_rate_hz"]),
            n_samples=int(payload["n_samples"]),
            n_raw_channels=int(payload["n_raw_channels"]),
            raw_channel_names=raw_ch_tuple,
            n_canonical_channels=n_canon,
            channel_mapping_id=parse_optional_str(payload.get("channel_mapping_id")),
            n_seizures=int(payload["n_seizures"]),
            has_seizure_file=(
                payload["has_seizure_file"]
                if isinstance(payload["has_seizure_file"], bool)
                else str(payload["has_seizure_file"]).strip().lower() == "true"
            ),
            integrity_ok=(
                payload["integrity_ok"]
                if isinstance(payload["integrity_ok"], bool)
                else str(payload["integrity_ok"]).strip().lower() == "true"
            ),
            integrity_issues=issues_tuple,
            contract_version=str(payload.get("contract_version", DATA_CONTRACT_VERSION)),
        )
        rec.validate()
        return rec


@dataclass(frozen=True)
class TimelineRecord:
    """Chronological placement of a single EDF recording on the patient timeline."""

    record_id: str
    patient_id: str
    filename: str
    chronological_index: int
    segment_id: str
    patient_start_s: float
    patient_end_s: float
    duration_s: float
    gap_from_previous_s: float | None
    overlaps_previous: bool
    overlap_s: float
    timestamp_source: str
    sampling_rate_hz: float
    n_samples: int
    n_seizures: int
    seizure_event_ids: tuple[str, ...] = ()
    edf_header_clock_diff_s: float | None = None
    contract_version: str = DATA_CONTRACT_VERSION

    def validate(self) -> None:
        if self.chronological_index < 0:
            raise ValueError(f"chronological_index must be >= 0, got {self.chronological_index}")
        if self.patient_end_s < self.patient_start_s:
            raise ValueError(
                f"patient_end_s ({self.patient_end_s}) < patient_start_s ({self.patient_start_s})"
            )
        if abs((self.patient_end_s - self.patient_start_s) - self.duration_s) > 1e-3:
            raise ValueError(
                f"duration_s ({self.duration_s}) inconsistent with patient_end_s - patient_start_s"
            )
        if self.overlap_s < 0:
            raise ValueError(f"overlap_s must be >= 0, got {self.overlap_s}")
        if self.n_seizures != len(self.seizure_event_ids):
            raise ValueError(
                f"n_seizures ({self.n_seizures}) != len(seizure_event_ids) ({len(self.seizure_event_ids)})"
            )

    def to_dict(self, *, for_csv: bool = False) -> dict[str, Any]:
        self.validate()
        return {
            "record_id": self.record_id,
            "patient_id": self.patient_id,
            "filename": self.filename,
            "chronological_index": self.chronological_index,
            "segment_id": self.segment_id,
            "patient_start_s": float(self.patient_start_s),
            "patient_end_s": float(self.patient_end_s),
            "duration_s": float(self.duration_s),
            "gap_from_previous_s": serialize_optional_float(self.gap_from_previous_s, for_csv=for_csv),
            "overlaps_previous": self.overlaps_previous,
            "overlap_s": float(self.overlap_s),
            "timestamp_source": self.timestamp_source,
            "sampling_rate_hz": float(self.sampling_rate_hz),
            "n_samples": self.n_samples,
            "n_seizures": self.n_seizures,
            "seizure_event_ids": "|".join(self.seizure_event_ids) if for_csv else list(self.seizure_event_ids),
            "edf_header_clock_diff_s": serialize_optional_float(
                self.edf_header_clock_diff_s, for_csv=for_csv
            ),
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TimelineRecord:
        gap = parse_optional_float(payload.get("gap_from_previous_s"))
        hdr_diff = parse_optional_float(payload.get("edf_header_clock_diff_s"))
        ev_raw = payload.get("seizure_event_ids", ())
        if isinstance(ev_raw, str):
            ev_tuple = tuple(e for e in ev_raw.split("|") if e)
        else:
            ev_tuple = tuple(str(e) for e in ev_raw)
        rec = cls(
            record_id=str(payload["record_id"]),
            patient_id=str(payload["patient_id"]),
            filename=str(payload["filename"]),
            chronological_index=int(payload["chronological_index"]),
            segment_id=str(payload["segment_id"]),
            patient_start_s=float(payload["patient_start_s"]),
            patient_end_s=float(payload["patient_end_s"]),
            duration_s=float(payload["duration_s"]),
            gap_from_previous_s=None if math.isnan(gap) else gap,
            overlaps_previous=(
                payload["overlaps_previous"]
                if isinstance(payload["overlaps_previous"], bool)
                else str(payload["overlaps_previous"]).strip().lower() == "true"
            ),
            overlap_s=float(payload.get("overlap_s", 0.0)),
            timestamp_source=str(payload["timestamp_source"]),
            sampling_rate_hz=float(payload["sampling_rate_hz"]),
            n_samples=int(payload["n_samples"]),
            n_seizures=int(payload["n_seizures"]),
            seizure_event_ids=ev_tuple,
            edf_header_clock_diff_s=None if math.isnan(hdr_diff) else hdr_diff,
            contract_version=str(payload.get("contract_version", DATA_CONTRACT_VERSION)),
        )
        rec.validate()
        return rec


@dataclass(frozen=True)
class WindowIndexRecord:
    """Metadata row for a single sliding EEG window with strict sentinel & leakage contract."""

    patient_id: str
    record_id: str
    segment_id: str
    event_id: str | None
    window_id: str
    window_start_sample: int
    window_end_sample: int
    patient_start_time: float
    patient_end_time: float
    sampling_rate: float
    channel_mapping_id: str
    label: float
    label_class: str
    tts: float
    preprocessing_id: str
    feature_schema_version: str = FEATURE_SCHEMA_VERSION_DEFAULT
    file_start_time: float = 0.0
    file_end_time: float = 0.0
    protocol_id: str = ProtocolId.A1_TIMELINE_CROSS_FILE.value
    is_early_warning_eligible: bool = False
    contract_version: str = DATA_CONTRACT_VERSION

    def validate(self) -> None:
        if not self.patient_id.strip() or not self.record_id.strip() or not self.window_id.strip():
            raise ValueError("patient_id, record_id, and window_id must be non-empty.")
        if self.window_start_sample < 0 or self.window_end_sample <= self.window_start_sample:
            raise ValueError(
                f"Invalid sample bounds [{self.window_start_sample}, {self.window_end_sample})."
            )
        if self.patient_end_time <= self.patient_start_time:
            raise ValueError(
                f"Invalid patient time bounds [{self.patient_start_time}, {self.patient_end_time})."
            )
        if self.sampling_rate <= 0:
            raise ValueError(f"sampling_rate must be > 0, got {self.sampling_rate}")
        valid_classes = {lc.value for lc in LabelClass}
        if self.label_class not in valid_classes:
            raise ValueError(f"Invalid label_class '{self.label_class}'; expected one of {sorted(valid_classes)}")
        if self.label_class in {LabelClass.ICTAL.value, LabelClass.POSTICTAL.value, LabelClass.EXCLUDED.value}:
            if self.label != LABEL_EXCLUDED_VALUE:
                raise ValueError(
                    f"Excluded/ictal/postictal window must carry label={LABEL_EXCLUDED_VALUE}, got {self.label}"
                )
        elif self.label_class == LabelClass.INTERICTAL.value:
            if self.label != 0.0:
                raise ValueError(f"Interictal window must carry label=0.0, got {self.label}")
        elif self.label_class in {LabelClass.PREICTAL.value, LabelClass.SPH.value}:
            if not (0.0 < self.label <= 1.0):
                raise ValueError(
                    f"Preictal/SPH window must carry label in (0, 1], got {self.label}"
                )
            if self.event_id is None:
                raise ValueError("Preictal/SPH window must carry a non-None event_id.")
            if math.isnan(self.tts) or self.tts < 0.0:
                raise ValueError(f"Preictal/SPH window must have finite tts >= 0, got {self.tts}")
        if not math.isnan(self.tts) and not math.isfinite(self.tts):
            raise ValueError(f"tts must be finite or NaN sentinel, got {self.tts}")

    def to_dict(self, *, for_csv: bool = False) -> dict[str, Any]:
        self.validate()
        return {
            "patient_id": self.patient_id,
            "record_id": self.record_id,
            "segment_id": self.segment_id,
            "event_id": serialize_optional_str(self.event_id, for_csv=for_csv),
            "window_id": self.window_id,
            "window_start_sample": self.window_start_sample,
            "window_end_sample": self.window_end_sample,
            "patient_start_time": float(self.patient_start_time),
            "patient_end_time": float(self.patient_end_time),
            "sampling_rate": float(self.sampling_rate),
            "channel_mapping_id": self.channel_mapping_id,
            "label": float(self.label),
            "label_class": self.label_class,
            "tts": serialize_optional_float(self.tts, for_csv=for_csv),
            "preprocessing_id": self.preprocessing_id,
            "feature_schema_version": self.feature_schema_version,
            "file_start_time": float(self.file_start_time),
            "file_end_time": float(self.file_end_time),
            "protocol_id": self.protocol_id,
            "is_early_warning_eligible": self.is_early_warning_eligible,
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WindowIndexRecord:
        ew_raw = payload.get("is_early_warning_eligible", False)
        ew_bool = ew_raw if isinstance(ew_raw, bool) else str(ew_raw).strip().lower() == "true"
        rec = cls(
            patient_id=str(payload["patient_id"]),
            record_id=str(payload["record_id"]),
            segment_id=str(payload["segment_id"]),
            event_id=parse_optional_str(payload.get("event_id")),
            window_id=str(payload["window_id"]),
            window_start_sample=int(payload["window_start_sample"]),
            window_end_sample=int(payload["window_end_sample"]),
            patient_start_time=float(payload["patient_start_time"]),
            patient_end_time=float(payload["patient_end_time"]),
            sampling_rate=float(payload["sampling_rate"]),
            channel_mapping_id=str(payload["channel_mapping_id"]),
            label=float(payload["label"]),
            label_class=str(payload["label_class"]),
            tts=parse_optional_float(payload.get("tts")),
            preprocessing_id=str(payload["preprocessing_id"]),
            feature_schema_version=str(payload.get("feature_schema_version", FEATURE_SCHEMA_VERSION_DEFAULT)),
            file_start_time=float(payload.get("file_start_time", 0.0)),
            file_end_time=float(payload.get("file_end_time", 0.0)),
            protocol_id=str(payload.get("protocol_id", ProtocolId.A1_TIMELINE_CROSS_FILE.value)),
            is_early_warning_eligible=ew_bool,
            contract_version=str(payload.get("contract_version", DATA_CONTRACT_VERSION)),
        )
        rec.validate()
        return rec


@dataclass(frozen=True)
class SplitManifestEntry:
    """Single role assignment within a deterministic LOSO / grouped-LOSO fold."""

    fold_id: int
    patient_id: str
    protocol_id: str
    split_seed: int
    role: str
    record_ids: tuple[str, ...]
    filenames: tuple[str, ...]
    event_ids: tuple[str, ...] = ()
    dependency_group_ids: tuple[str, ...] = ()
    n_windows_total: int | None = None
    n_windows_valid: int | None = None
    n_windows_preictal: int | None = None
    n_windows_sph: int | None = None
    n_windows_interictal: int | None = None
    contract_version: str = DATA_CONTRACT_VERSION

    def validate(self) -> None:
        valid_roles = {r.value for r in SplitRole}
        if self.role not in valid_roles:
            raise ValueError(f"Invalid split role '{self.role}'; expected one of {sorted(valid_roles)}")
        if len(self.record_ids) != len(self.filenames):
            raise ValueError(
                f"record_ids length ({len(self.record_ids)}) != filenames length ({len(self.filenames)})"
            )
        if len(set(self.record_ids)) != len(self.record_ids):
            raise ValueError(f"Duplicate record_ids within role '{self.role}' of fold {self.fold_id}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "fold_id": self.fold_id,
            "patient_id": self.patient_id,
            "protocol_id": self.protocol_id,
            "split_seed": self.split_seed,
            "role": self.role,
            "record_ids": list(self.record_ids),
            "filenames": list(self.filenames),
            "event_ids": list(self.event_ids),
            "dependency_group_ids": list(self.dependency_group_ids),
            "n_windows_total": self.n_windows_total,
            "n_windows_valid": self.n_windows_valid,
            "n_windows_preictal": self.n_windows_preictal,
            "n_windows_sph": self.n_windows_sph,
            "n_windows_interictal": self.n_windows_interictal,
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SplitManifestEntry:
        entry = cls(
            fold_id=int(payload["fold_id"]),
            patient_id=str(payload["patient_id"]),
            protocol_id=str(payload["protocol_id"]),
            split_seed=int(payload["split_seed"]),
            role=str(payload["role"]),
            record_ids=tuple(str(r) for r in payload["record_ids"]),
            filenames=tuple(str(f) for f in payload["filenames"]),
            event_ids=tuple(str(e) for e in payload.get("event_ids", ())),
            dependency_group_ids=tuple(str(g) for g in payload.get("dependency_group_ids", ())),
            n_windows_total=payload.get("n_windows_total"),
            n_windows_valid=payload.get("n_windows_valid"),
            n_windows_preictal=payload.get("n_windows_preictal"),
            n_windows_sph=payload.get("n_windows_sph"),
            n_windows_interictal=payload.get("n_windows_interictal"),
            contract_version=str(payload.get("contract_version", DATA_CONTRACT_VERSION)),
        )
        entry.validate()
        return entry


@dataclass(frozen=True)
class SplitFoldManifest:
    """Complete four-way disjoint fold specification."""

    fold_id: int
    patient_id: str
    protocol_id: str
    split_seed: int
    test_event_ids: tuple[str, ...]
    calibration_event_ids: tuple[str, ...]
    entries: Mapping[str, SplitManifestEntry]

    def validate(self) -> None:
        required_roles = {r.value for r in SplitRole}
        if set(self.entries.keys()) != required_roles:
            raise ValueError(
                f"Fold {self.fold_id} must define exactly roles {sorted(required_roles)}, "
                f"got {sorted(self.entries.keys())}"
            )
        for role_name, entry in self.entries.items():
            entry.validate()
            if entry.role != role_name:
                raise ValueError(f"Mismatched role key '{role_name}' vs entry.role '{entry.role}'")
            if entry.fold_id != self.fold_id:
                raise ValueError(f"Mismatched fold_id {entry.fold_id} != {self.fold_id}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "fold_id": self.fold_id,
            "patient_id": self.patient_id,
            "protocol_id": self.protocol_id,
            "split_seed": self.split_seed,
            "test_event_ids": list(self.test_event_ids),
            "calibration_event_ids": list(self.calibration_event_ids),
            "roles": {role: self.entries[role].to_dict() for role in (
                SplitRole.FIT_TRAIN.value,
                SplitRole.INNER_VALIDATION.value,
                SplitRole.CALIBRATION.value,
                SplitRole.OUTER_TEST.value,
            )},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SplitFoldManifest:
        roles_raw = payload["roles"]
        entries = {role: SplitManifestEntry.from_dict(val) for role, val in roles_raw.items()}
        fold = cls(
            fold_id=int(payload["fold_id"]),
            patient_id=str(payload["patient_id"]),
            protocol_id=str(payload["protocol_id"]),
            split_seed=int(payload["split_seed"]),
            test_event_ids=tuple(str(e) for e in payload.get("test_event_ids", ())),
            calibration_event_ids=tuple(str(e) for e in payload.get("calibration_event_ids", ())),
            entries=entries,
        )
        fold.validate()
        return fold


@dataclass(frozen=True)
class SplitManifest:
    """Patient-level collection of validated LOSO / dependency-grouped LOSO folds."""

    patient_id: str
    protocol_id: str
    preictal_horizon_s: float
    sph_s: float
    post_ictal_s: float
    split_seed: int
    n_records_total: int
    n_events_total: int
    n_independent_groups: int
    n_folds: int
    merged_event_groups: tuple[dict[str, Any], ...]
    dependency_groups: tuple[dict[str, Any], ...]
    folds: tuple[SplitFoldManifest, ...]
    notes: tuple[str, ...] = ()
    contract_version: str = DATA_CONTRACT_VERSION

    def validate(self) -> None:
        if self.n_folds != len(self.folds):
            raise ValueError(f"n_folds ({self.n_folds}) != len(folds) ({len(self.folds)})")
        for fold in self.folds:
            fold.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "contract_version": self.contract_version,
            "patient_id": self.patient_id,
            "protocol_id": self.protocol_id,
            "preictal_horizon_s": float(self.preictal_horizon_s),
            "sph_s": float(self.sph_s),
            "effective_early_warning_span_s": float(self.preictal_horizon_s - self.sph_s),
            "post_ictal_s": float(self.post_ictal_s),
            "split_seed": self.split_seed,
            "n_records_total": self.n_records_total,
            "n_events_total": self.n_events_total,
            "n_independent_groups": self.n_independent_groups,
            "n_folds": self.n_folds,
            "merged_event_groups": list(self.merged_event_groups),
            "dependency_groups": list(self.dependency_groups),
            "notes": list(self.notes),
            "folds": [f.to_dict() for f in self.folds],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SplitManifest:
        manifest = cls(
            patient_id=str(payload["patient_id"]),
            protocol_id=str(payload["protocol_id"]),
            preictal_horizon_s=float(payload["preictal_horizon_s"]),
            sph_s=float(payload["sph_s"]),
            post_ictal_s=float(payload["post_ictal_s"]),
            split_seed=int(payload["split_seed"]),
            n_records_total=int(payload["n_records_total"]),
            n_events_total=int(payload["n_events_total"]),
            n_independent_groups=int(payload["n_independent_groups"]),
            n_folds=int(payload["n_folds"]),
            merged_event_groups=tuple(dict(g) for g in payload.get("merged_event_groups", ())),
            dependency_groups=tuple(dict(g) for g in payload.get("dependency_groups", ())),
            folds=tuple(SplitFoldManifest.from_dict(f) for f in payload["folds"]),
            notes=tuple(str(n) for n in payload.get("notes", ())),
            contract_version=str(payload.get("contract_version", DATA_CONTRACT_VERSION)),
        )
        manifest.validate()
        return manifest
