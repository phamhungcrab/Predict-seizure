"""Decoupled versioned DAG cache fingerprints for multi-layer EEG preprocessing and training.

Separates six orthogonal SHA-256 cache keys so unrelated edits never trigger redundant
recomputation, while any scientifically material change (such as switching offline
full-EDF filtering to causal filtering) deterministically invalidates all downstream layers.

Git commit SHA is recorded strictly as metadata provenance — never hashed into cache keys.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import antropy
import h5py
import mne
import numba
import numpy as np
import scipy

DSP_CODE_VERSION: str = "1.0.0"
ENTROPY_CODE_VERSION: str = "1.0.0"
STORAGE_SCHEMA_VERSION: str = "1.0.0"
WINDOW_GEOMETRY_VERSION: str = "1.0.0"
FINGERPRINT_SCHEMA_VERSION: str = "1.0.0"


def _normalize_for_json(obj: Any) -> Any:
    """Recursively normalize Python/NumPy/Path/Enum objects for canonical JSON hashing."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if np.isnan(obj):
            return "NaN"
        if np.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        # Round-trip canonical float representation (prevents -0.0 vs 0.0 hash drift).
        return 0.0 if obj == 0.0 else float(f"{obj:.12g}")
    if isinstance(obj, np.generic):
        return _normalize_for_json(obj.item())
    if isinstance(obj, Path):
        return str(obj).replace("\\", "/")
    if isinstance(obj, Mapping):
        return {str(k): _normalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_normalize_for_json(v) for v in obj)
    if hasattr(obj, "value"):
        return _normalize_for_json(obj.value)
    return str(obj)


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize mapping deterministically into compact UTF-8 JSON bytes."""
    normalized = _normalize_for_json(payload)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_canonical(payload: Mapping[str, Any]) -> str:
    """Compute deterministic lowercase SHA-256 hex digest over canonical JSON payload."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def collect_library_versions() -> dict[str, str]:
    """Capture exact runtime versions of core scientific libraries (no DL imports)."""
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy": str(getattr(np, "__version__", "unknown")),
        "scipy": str(getattr(scipy, "__version__", "unknown")),
        "mne": str(getattr(mne, "__version__", "unknown")),
        "antropy": str(getattr(antropy, "__version__", "unknown")),
        "numba": str(getattr(numba, "__version__", "unknown")),
        "h5py": str(getattr(h5py, "__version__", "unknown")),
    }


def read_git_commit_provenance(repo_root: Path | str | None = None) -> str | None:
    """Read HEAD commit SHA directly from .git metadata without spawning git subprocesses."""
    root = Path(repo_root) if repo_root is not None else Path.cwd()
    git_dir = root / ".git"
    if not git_dir.is_dir():
        return None
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    head_text = head_file.read_text(encoding="utf-8", errors="replace").strip()
    if head_text.startswith("ref:"):
        ref_rel = head_text.split(":", 1)[1].strip()
        ref_path = git_dir / ref_rel
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8", errors="replace").strip()
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref_rel:
                    return parts[0]
        return None
    return head_text if len(head_text) >= 7 else None


def utc_now_iso() -> str:
    """Return ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def compute_layer1_raw_fingerprint(
    *,
    raw_edf_sha256: str,
    channel_mapping_id: str,
    canonical_channels: Sequence[str],
    sfreq_hz: float,
    unit: str = "uV",
    volts_to_unit_scale: float = 1e6,
    dtype: str = "float32",
    resample_policy: str = "only_if_mismatch_gt_1e-3",
    storage_schema_version: str = STORAGE_SCHEMA_VERSION,
) -> str:
    """Layer 1 branch-neutral unfiltered raw EEG fingerprint (independent of filtering/splits/seeds)."""
    payload = {
        "kind": "layer1_shared_raw",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "storage_schema_version": storage_schema_version,
        "raw_edf_sha256": raw_edf_sha256.lower(),
        "channel_mapping_id": channel_mapping_id,
        "canonical_channels": list(canonical_channels),
        "sfreq_hz": float(sfreq_hz),
        "unit": unit,
        "volts_to_unit_scale": float(volts_to_unit_scale),
        "dtype": dtype,
        "resample_policy": resample_policy,
    }
    return sha256_canonical(payload)


def compute_signal_preprocessing_fingerprint(
    *,
    raw_edf_sha256: str,
    channel_mapping_id: str,
    canonical_channels: Sequence[str],
    sfreq_hz: float,
    unit: str = "uV",
    causality_tag: str = "OFFLINE_NON_CAUSAL_REFERENCE",
    filter_type: str = "mne_fir_zero_phase_bandpass_plus_notch",
    hp_hz: float = 0.5,
    lp_hz: float = 70.0,
    notch_freqs_hz: Sequence[float] = (50.0, 60.0),
    filter_order: str | int = "mne_default_firwin",
    filter_phase: str = "zero",
    dtype: str = "float32",
    dsp_code_version: str = DSP_CODE_VERSION,
    mne_version: str | None = None,
    scipy_version: str | None = None,
) -> str:
    """Fingerprint #1: signal_preprocessing_fingerprint (Layer 2 filtered EEG cache key)."""
    libs = collect_library_versions()
    payload = {
        "kind": "signal_preprocessing_fingerprint",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "raw_edf_sha256": raw_edf_sha256.lower(),
        "channel_mapping_id": channel_mapping_id,
        "canonical_channels": list(canonical_channels),
        "sfreq_hz": float(sfreq_hz),
        "unit": unit,
        "causality_tag": causality_tag,
        "filter_type": filter_type,
        "hp_hz": float(hp_hz),
        "lp_hz": float(lp_hz),
        "notch_freqs_hz": [float(f) for f in notch_freqs_hz],
        "filter_order": filter_order,
        "filter_phase": filter_phase,
        "dtype": dtype,
        "dsp_code_version": dsp_code_version,
        "mne_version": mne_version or libs["mne"],
        "scipy_version": scipy_version or libs["scipy"],
    }
    return sha256_canonical(payload)


def compute_window_geometry_fingerprint(
    *,
    window_s: float,
    step_s: float,
    sfreq_hz: float,
    indexing_mode: str = "all_within_record_windows_zero_cross_boundary",
    window_geometry_version: str = WINDOW_GEOMETRY_VERSION,
) -> str:
    """Fingerprint #2: window_geometry_fingerprint."""
    payload = {
        "kind": "window_geometry_fingerprint",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "window_geometry_version": window_geometry_version,
        "window_s": float(window_s),
        "step_s": float(step_s),
        "sfreq_hz": float(sfreq_hz),
        "win_samples": int(round(window_s * sfreq_hz)),
        "step_samples": int(round(step_s * sfreq_hz)),
        "indexing_mode": indexing_mode,
    }
    return sha256_canonical(payload)


def compute_labeling_protocol_fingerprint(
    *,
    protocol_id: str,
    pre_ictal_s: float,
    sph_s: float,
    post_ictal_s: float,
    label_smooth: float,
    sph_policy: str = "metadata_preserved",
    seizure_events_digest: str = "",
) -> str:
    """Fingerprint #3: labeling_protocol_fingerprint (decoupled from signal/entropy caches)."""
    payload = {
        "kind": "labeling_protocol_fingerprint",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "protocol_id": str(protocol_id),
        "pre_ictal_s": float(pre_ictal_s),
        "sph_s": float(sph_s),
        "post_ictal_s": float(post_ictal_s),
        "label_smooth": float(label_smooth),
        "sph_policy": sph_policy,
        "seizure_events_digest": seizure_events_digest,
    }
    return sha256_canonical(payload)


def compute_split_fingerprint(
    *,
    patient_id: str,
    protocol_id: str,
    split_seed: int,
    labeling_protocol_fingerprint: str,
    dataset_sha256_fingerprint: str,
    inner_val_frac: float = 0.15,
) -> str:
    """Fingerprint #4: split_fingerprint (depends only on split_seed, dataset & labeling, NEVER train_seed)."""
    payload = {
        "kind": "split_fingerprint",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "patient_id": patient_id,
        "protocol_id": str(protocol_id),
        "split_seed": int(split_seed),
        "labeling_protocol_fingerprint": labeling_protocol_fingerprint,
        "dataset_sha256_fingerprint": dataset_sha256_fingerprint.lower(),
        "inner_val_frac": float(inner_val_frac),
    }
    return sha256_canonical(payload)


def compute_entropy_feature_fingerprint(
    *,
    signal_preprocessing_fingerprint: str,
    window_geometry_fingerprint: str,
    sampen_order: int = 2,
    sampen_tolerance_factor: float = 0.2,
    sampen_metric: str = "chebyshev",
    sampen_ddof: int = 0,
    perm_order: int = 3,
    perm_delay: int = 1,
    perm_normalize: bool = True,
    spe_method: str = "fft",
    spe_normalize: bool = True,
    replace_math_edge_cases_with_zero: bool = True,
    entropy_code_version: str = ENTROPY_CODE_VERSION,
    antropy_version: str | None = None,
) -> str:
    """Fingerprint #5a: Layer 3 raw window-level entropy + broadband energy cache key."""
    libs = collect_library_versions()
    payload = {
        "kind": "feature_representation_fingerprint:entropy_layer3",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "signal_preprocessing_fingerprint": signal_preprocessing_fingerprint,
        "window_geometry_fingerprint": window_geometry_fingerprint,
        "sampen_order": int(sampen_order),
        "sampen_tolerance_factor": float(sampen_tolerance_factor),
        "sampen_metric": sampen_metric,
        "sampen_ddof": int(sampen_ddof),
        "perm_order": int(perm_order),
        "perm_delay": int(perm_delay),
        "perm_normalize": bool(perm_normalize),
        "spe_method": spe_method,
        "spe_normalize": bool(spe_normalize),
        "replace_math_edge_cases_with_zero": bool(replace_math_edge_cases_with_zero),
        "entropy_code_version": entropy_code_version,
        "antropy_version": antropy_version or libs["antropy"],
    }
    return sha256_canonical(payload)


def compute_multiband_feature_fingerprint(
    *,
    signal_preprocessing_fingerprint: str,
    window_geometry_fingerprint: str,
    bands: Sequence[tuple[float, float]] = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 70.0)),
    band_filter_order: int = 4,
    band_filter_phase: str = "zero_phase_sosfiltfilt",
    zscore_eps: float = 1e-6,
    ds_factor: int = 2,
    decimate_ftype: str = "fir",
    decimate_zero_phase: bool = True,
    axis_layout: str = "bands_channels_time",
    dtype: str = "float32",
    dsp_code_version: str = DSP_CODE_VERSION,
    scipy_version: str | None = None,
) -> str:
    """Fingerprint #5b: Layer 4 derived multiband (128 Hz or 256 Hz) model-ready cache key."""
    libs = collect_library_versions()
    payload = {
        "kind": "feature_representation_fingerprint:multiband_layer4",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "signal_preprocessing_fingerprint": signal_preprocessing_fingerprint,
        "window_geometry_fingerprint": window_geometry_fingerprint,
        "bands": [[float(lo), float(hi)] for lo, hi in bands],
        "band_filter_order": int(band_filter_order),
        "band_filter_phase": band_filter_phase,
        "zscore_eps": float(zscore_eps),
        "ds_factor": int(ds_factor),
        "decimate_ftype": decimate_ftype,
        "decimate_zero_phase": bool(decimate_zero_phase),
        "axis_layout": axis_layout,
        "dtype": dtype,
        "dsp_code_version": dsp_code_version,
        "scipy_version": scipy_version or libs["scipy"],
    }
    return sha256_canonical(payload)


def compute_feature_representation_fingerprint(
    *,
    signal_preprocessing_fingerprint: str,
    window_geometry_fingerprint: str,
    entropy_fingerprint: str,
    multiband_fingerprint: str | None = None,
) -> str:
    """Fingerprint #5 (combined): feature_representation_fingerprint."""
    payload = {
        "kind": "feature_representation_fingerprint",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "signal_preprocessing_fingerprint": signal_preprocessing_fingerprint,
        "window_geometry_fingerprint": window_geometry_fingerprint,
        "entropy_fingerprint": entropy_fingerprint,
        "multiband_fingerprint": multiband_fingerprint,
    }
    return sha256_canonical(payload)


def compute_training_fingerprint(
    *,
    feature_representation_fingerprint: str,
    labeling_protocol_fingerprint: str,
    split_fingerprint: str,
    model_name: str,
    train_seed: int,
    optimizer_config: Mapping[str, Any] | None = None,
    loss_config: Mapping[str, Any] | None = None,
    threshold_config: Mapping[str, Any] | None = None,
    framework: str = "pytorch",
) -> str:
    """Fingerprint #6: training_fingerprint (changing train_seed/threshold NEVER invalidates Layers 1–4)."""
    payload = {
        "kind": "training_fingerprint",
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "feature_representation_fingerprint": feature_representation_fingerprint,
        "labeling_protocol_fingerprint": labeling_protocol_fingerprint,
        "split_fingerprint": split_fingerprint,
        "model_name": model_name,
        "train_seed": int(train_seed),
        "optimizer_config": dict(optimizer_config or {}),
        "loss_config": dict(loss_config or {}),
        "threshold_config": dict(threshold_config or {}),
        "framework": framework,
    }
    return sha256_canonical(payload)


@dataclass(frozen=True)
class FingerprintDAG:
    """Complete decoupled 6-fingerprint DAG plus non-hashed metadata provenance."""

    layer1_raw_fingerprint: str
    signal_preprocessing_fingerprint: str
    window_geometry_fingerprint: str
    labeling_protocol_fingerprint: str
    split_fingerprint: str
    entropy_feature_fingerprint: str
    multiband_feature_fingerprint: str | None
    feature_representation_fingerprint: str
    training_fingerprint: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
            "layer1_raw_fingerprint": self.layer1_raw_fingerprint,
            "signal_preprocessing_fingerprint": self.signal_preprocessing_fingerprint,
            "window_geometry_fingerprint": self.window_geometry_fingerprint,
            "labeling_protocol_fingerprint": self.labeling_protocol_fingerprint,
            "split_fingerprint": self.split_fingerprint,
            "entropy_feature_fingerprint": self.entropy_feature_fingerprint,
            "multiband_feature_fingerprint": self.multiband_feature_fingerprint,
            "feature_representation_fingerprint": self.feature_representation_fingerprint,
            "training_fingerprint": self.training_fingerprint,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FingerprintDAG:
        return cls(
            layer1_raw_fingerprint=str(payload["layer1_raw_fingerprint"]),
            signal_preprocessing_fingerprint=str(payload["signal_preprocessing_fingerprint"]),
            window_geometry_fingerprint=str(payload["window_geometry_fingerprint"]),
            labeling_protocol_fingerprint=str(payload["labeling_protocol_fingerprint"]),
            split_fingerprint=str(payload["split_fingerprint"]),
            entropy_feature_fingerprint=str(payload["entropy_feature_fingerprint"]),
            multiband_feature_fingerprint=(
                None if payload.get("multiband_feature_fingerprint") is None else str(payload["multiband_feature_fingerprint"])
            ),
            feature_representation_fingerprint=str(payload["feature_representation_fingerprint"]),
            training_fingerprint=(
                None if payload.get("training_fingerprint") is None else str(payload["training_fingerprint"])
            ),
            provenance=dict(payload.get("provenance", {})),
        )
