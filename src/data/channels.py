"""Channel naming audit, duplicate-channel signal comparison, and canonical montage mapping.

Prevents silent montage column mismatches across recordings or patients by enforcing
explicit ChannelMappingSpec validation, auxiliary channel filtering, Volts->microvolts
verification, and deterministic channel selection/reordering.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import mne
import numpy as np

from src.data.annotations import inspect_edf_with_mne, read_edf_binary_header
from src.data.schema import DATA_CONTRACT_VERSION, ChannelMappingSpec

_MNE_DUP_SUFFIX_RE = re.compile(r"-\d+$")
_AUX_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "-",
        ".",
        "--",
        "ecg",
        "ekg",
        "vns",
        "emg",
        "eog",
        "loc",
        "roc",
        "photic",
        "pulse",
        "resp",
        "spo2",
        "status",
        "stim",
        "sti",
        "marker",
        "trig",
        "trigger",
        "event",
        "dummy",
        "edf annotations",
    }
)
_AUX_PREFIX_RE = re.compile(
    r"^(?:ecg|ekg|vns|emg|eog|loc|roc|photic|pulse|resp|spo2|status|stim|sti|marker|trig|dummy)(?:[\s_\-0-9].*)?$",
    re.IGNORECASE,
)


class ChannelMappingError(ValueError):
    """Raised when an EDF cannot satisfy a strict ChannelMappingSpec contract."""


def strip_mne_duplicate_suffix(channel_name: str) -> str:
    """Strip MNE numeric duplicate suffix ('T8-P8-0' -> 'T8-P8'), matching pipeline_3e_v17."""
    return _MNE_DUP_SUFFIX_RE.sub("", channel_name.strip())


def is_auxiliary_channel(channel_name: str) -> bool:
    """Identify non-EEG / auxiliary / dummy channels (ECG, VNS, EMG, EOG, '-', '.', etc.)."""
    cleaned = channel_name.strip()
    low = cleaned.lower()
    if low in _AUX_EXACT_TOKENS:
        return True
    base_low = strip_mne_duplicate_suffix(cleaned).lower()
    if base_low in _AUX_EXACT_TOKENS:
        return True
    if _AUX_PREFIX_RE.match(cleaned) or _AUX_PREFIX_RE.match(base_low):
        return True
    if all(ch in "-._ " for ch in cleaned):
        return True
    return False


def detect_duplicate_channel_groups(
    mne_channel_names: Sequence[str],
    raw_edf_labels: Sequence[str] | None = None,
) -> dict[str, list[str]]:
    """Map duplicated base channel names to their ordered MNE channel names (e.g. T8-P8 -> [T8-P8-0, T8-P8-1])."""
    groups: dict[str, list[str]] = {}
    if raw_edf_labels is not None and len(raw_edf_labels) == len(mne_channel_names):
        raw_counts: dict[str, int] = {}
        for lbl in raw_edf_labels:
            key = lbl.strip()
            raw_counts[key] = raw_counts.get(key, 0) + 1
        for raw_lbl, mne_lbl in zip(raw_edf_labels, mne_channel_names):
            key = raw_lbl.strip()
            if raw_counts[key] > 1:
                groups.setdefault(key, []).append(mne_lbl)
        return groups

    # Fallback using MNE channel names alone when raw EDF headers are unavailable.
    by_base: dict[str, list[str]] = {}
    for mne_lbl in mne_channel_names:
        base = strip_mne_duplicate_suffix(mne_lbl)
        by_base.setdefault(base, []).append(mne_lbl)
    return {base: names for base, names in by_base.items() if len(names) > 1}


@dataclass(frozen=True)
class DuplicateChannelAudit:
    """Empirical comparison between two duplicate channel occurrences in an EDF."""

    filename: str
    base_name: str
    channel_a: str
    channel_b: str
    n_samples: int
    sfreq: float
    unit: str
    max_abs_diff_uv: float
    mean_abs_diff_uv: float
    rms_a_uv: float
    rms_b_uv: float
    pearson_r: float
    is_bit_identical: bool
    a_all_zero: bool
    b_all_zero: bool
    signal_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "base_name": self.base_name,
            "channel_a": self.channel_a,
            "channel_b": self.channel_b,
            "n_samples": self.n_samples,
            "sfreq": self.sfreq,
            "unit": self.unit,
            "max_abs_diff_uv": self.max_abs_diff_uv,
            "mean_abs_diff_uv": self.mean_abs_diff_uv,
            "rms_a_uv": self.rms_a_uv,
            "rms_b_uv": self.rms_b_uv,
            "pearson_r": None if math.isnan(self.pearson_r) else self.pearson_r,
            "is_bit_identical": self.is_bit_identical,
            "a_all_zero": self.a_all_zero,
            "b_all_zero": self.b_all_zero,
            "signal_verdict": self.signal_verdict,
        }


def compare_duplicate_channel_arrays(
    sig_a_uv: np.ndarray,
    sig_b_uv: np.ndarray,
    *,
    filename: str,
    base_name: str,
    channel_a: str,
    channel_b: str,
    sfreq: float,
    unit: str = "uV",
    near_identical_atol_uv: float = 1e-3,
) -> DuplicateChannelAudit:
    """Compare two duplicate channel waveforms in microvolts for bit-identity, zero-fill, or divergence."""
    a = np.asarray(sig_a_uv, dtype=np.float64).ravel()
    b = np.asarray(sig_b_uv, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Duplicate channel arrays have mismatched shapes: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("Duplicate channel arrays must be non-empty.")

    diff = np.abs(a - b)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    rms_a = float(np.sqrt(np.mean(a**2)))
    rms_b = float(np.sqrt(np.mean(b**2)))
    a_zero = bool(np.all(a == 0.0))
    b_zero = bool(np.all(b == 0.0))
    is_bit_identical = bool(max_abs == 0.0)

    std_a = float(np.std(a))
    std_b = float(np.std(b))
    if std_a == 0.0 and std_b == 0.0:
        pearson_r = 1.0 if is_bit_identical else math.nan
    elif std_a == 0.0 or std_b == 0.0:
        pearson_r = math.nan
    else:
        a_c = a - np.mean(a)
        b_c = b - np.mean(b)
        denom = float(np.sqrt(np.sum(a_c**2) * np.sum(b_c**2)))
        pearson_r = float(np.clip(np.sum(a_c * b_c) / denom, -1.0, 1.0)) if denom > 0 else math.nan

    if is_bit_identical:
        verdict = "both_all_zero" if (a_zero and b_zero) else "bit_identical"
    elif a_zero or b_zero:
        verdict = "one_channel_all_zero"
    elif max_abs <= near_identical_atol_uv and (not math.isnan(pearson_r) and pearson_r > 0.9999):
        verdict = "near_identical"
    else:
        verdict = "distinct_signals"

    return DuplicateChannelAudit(
        filename=filename,
        base_name=base_name,
        channel_a=channel_a,
        channel_b=channel_b,
        n_samples=int(a.size),
        sfreq=float(sfreq),
        unit=unit,
        max_abs_diff_uv=max_abs,
        mean_abs_diff_uv=mean_abs,
        rms_a_uv=rms_a,
        rms_b_uv=rms_b,
        pearson_r=pearson_r,
        is_bit_identical=is_bit_identical,
        a_all_zero=a_zero,
        b_all_zero=b_zero,
        signal_verdict=verdict,
    )


def audit_duplicate_channels_in_edf(
    edf_path: Path | str,
    *,
    unit_scale: float = 1e6,
) -> list[DuplicateChannelAudit]:
    """Load ONLY duplicate channels from an EDF and empirically compare their microvolt waveforms."""
    path = Path(edf_path)
    binary_hdr = read_edf_binary_header(path)
    mne_insp = inspect_edf_with_mne(path)
    raw_labels = binary_hdr.channel_labels if len(binary_hdr.channel_labels) == len(mne_insp.ch_names) else None
    dup_groups = detect_duplicate_channel_groups(mne_insp.ch_names, raw_edf_labels=raw_labels)
    if not dup_groups:
        return []

    target_channels = [ch for names in dup_groups.values() for ch in names]
    raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
    try:
        raw.pick(target_channels)
        raw.load_data()
        data_uv = raw.get_data() * float(unit_scale)
        ch_to_row = {name: idx for idx, name in enumerate(raw.ch_names)}
        audits: list[DuplicateChannelAudit] = []
        for base_name, names in dup_groups.items():
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    ch_a, ch_b = names[i], names[j]
                    audits.append(
                        compare_duplicate_channel_arrays(
                            data_uv[ch_to_row[ch_a]],
                            data_uv[ch_to_row[ch_b]],
                            filename=path.name,
                            base_name=base_name,
                            channel_a=ch_a,
                            channel_b=ch_b,
                            sfreq=float(raw.info["sfreq"]),
                        )
                    )
        return audits
    finally:
        raw.close()


def verify_volts_to_microvolts(
    data_volts: np.ndarray,
    data_uv: np.ndarray,
    *,
    scale: float = 1e6,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Verify exact linear scaling from MNE Volts to microvolts and summarize amplitude range."""
    v = np.asarray(data_volts, dtype=np.float64)
    uv = np.asarray(data_uv, dtype=np.float64)
    expected = v * float(scale)
    max_err = float(np.max(np.abs(uv - expected))) if uv.size > 0 else 0.0
    exact_match = bool(np.allclose(uv, expected, rtol=rtol, atol=atol))
    rms_uv = float(np.sqrt(np.mean(uv**2))) if uv.size > 0 else 0.0
    peak_uv = float(np.max(np.abs(uv))) if uv.size > 0 else 0.0
    return {
        "scale_factor": float(scale),
        "exact_match": exact_match,
        "max_scaling_error_uv": max_err,
        "rms_uv": rms_uv,
        "peak_abs_uv": peak_uv,
        "all_finite": bool(np.all(np.isfinite(uv))),
    }


def build_canonical_channel_spec(
    raw_channel_names: Sequence[str],
    *,
    expected_sampling_rate_hz: float,
    montage_scheme: str = "longitudinal_bipolar_10_20",
    patient_id: str | None = None,
    dedup_policy: str = "keep_first_occurrence",
    channel_mapping_id: str | None = None,
    raw_edf_labels: Sequence[str] | None = None,
    unit: str = "uV",
    volts_to_unit_scale: float = 1e6,
) -> ChannelMappingSpec:
    """Build a deterministic canonical ChannelMappingSpec from reference channels."""
    if dedup_policy not in {"keep_first_occurrence", "keep_all_indexed", "reject_duplicates"}:
        raise ValueError(f"Unsupported dedup_policy '{dedup_policy}'.")

    dup_groups = detect_duplicate_channel_groups(raw_channel_names, raw_edf_labels=raw_edf_labels)
    dup_member_to_base = {member: base for base, members in dup_groups.items() for member in members}

    if dedup_policy == "reject_duplicates" and dup_groups:
        raise ChannelMappingError(f"Duplicate channels rejected by policy: {dup_groups}")

    canonical: list[str] = []
    seen_canonical: set[str] = set()
    excluded_aux: list[str] = []
    aliases: dict[str, str] = {}

    for ch in raw_channel_names:
        cleaned = ch.strip()
        if is_auxiliary_channel(cleaned):
            excluded_aux.append(cleaned)
            continue

        if dedup_policy == "keep_all_indexed":
            target = cleaned
        else:
            target = dup_member_to_base.get(cleaned, cleaned)
            if target != cleaned:
                aliases[cleaned] = target

        if target in seen_canonical:
            continue
        seen_canonical.add(target)
        canonical.append(target)

    if not canonical:
        raise ChannelMappingError("No valid EEG channels remain after excluding auxiliary channels.")

    if channel_mapping_id is None:
        digest = hashlib.sha256("|".join(canonical).encode("utf-8")).hexdigest()[:8]
        prefix = patient_id if patient_id else "eeg"
        channel_mapping_id = f"{prefix}_{len(canonical)}ch_{int(round(expected_sampling_rate_hz))}hz_{digest}"

    spec = ChannelMappingSpec(
        channel_mapping_id=channel_mapping_id,
        patient_id=patient_id,
        montage_scheme=montage_scheme,
        canonical_channels=tuple(canonical),
        expected_sampling_rate_hz=float(expected_sampling_rate_hz),
        unit=unit,
        volts_to_unit_scale=float(volts_to_unit_scale),
        dedup_policy=dedup_policy,
        excluded_auxiliary_channels=tuple(dict.fromkeys(excluded_aux)),
        raw_to_canonical_aliases=aliases,
        contract_version=DATA_CONTRACT_VERSION,
    )
    spec.validate()
    return spec


@dataclass(frozen=True)
class ChannelMappingAuditRow:
    """Per-raw-channel audit row suitable for CSV export (e.g. chb01_channel_mapping.csv)."""

    raw_index: int
    raw_edf_label: str
    mne_label: str
    pipeline_v17_base_label: str
    is_auxiliary: bool
    is_duplicate_occurrence: bool
    duplicate_rank: int
    action: str
    canonical_index: int | None
    canonical_label: str | None
    channel_mapping_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_index": self.raw_index,
            "raw_edf_label": self.raw_edf_label,
            "mne_label": self.mne_label,
            "pipeline_v17_base_label": self.pipeline_v17_base_label,
            "is_auxiliary": self.is_auxiliary,
            "is_duplicate_occurrence": self.is_duplicate_occurrence,
            "duplicate_rank": self.duplicate_rank,
            "action": self.action,
            "canonical_index": "" if self.canonical_index is None else self.canonical_index,
            "canonical_label": "" if self.canonical_label is None else self.canonical_label,
            "channel_mapping_id": self.channel_mapping_id,
        }


def build_channel_mapping_audit_rows(
    mne_channel_names: Sequence[str],
    spec: ChannelMappingSpec,
    *,
    raw_edf_labels: Sequence[str] | None = None,
) -> list[ChannelMappingAuditRow]:
    """Generate an explicit row-by-row channel audit table mapping raw EDF/MNE channels to spec."""
    raw_labels = list(raw_edf_labels) if raw_edf_labels is not None else list(mne_channel_names)
    if len(raw_labels) != len(mne_channel_names):
        raise ValueError("raw_edf_labels and mne_channel_names must have equal length.")

    canonical_index_map = {ch: idx for idx, ch in enumerate(spec.canonical_channels)}
    seen_targets: dict[str, int] = {}
    rows: list[ChannelMappingAuditRow] = []

    for idx, (raw_lbl, mne_lbl) in enumerate(zip(raw_labels, mne_channel_names)):
        v17_base = strip_mne_duplicate_suffix(mne_lbl)
        aux = is_auxiliary_channel(mne_lbl) or is_auxiliary_channel(raw_lbl)

        resolved = _resolve_single_channel_name(mne_lbl, spec)
        rank = 0
        is_dup = False
        if aux:
            action = "drop_auxiliary"
            canon_idx = None
            canon_lbl = None
        elif resolved is None:
            action = "drop_extra_non_canonical"
            canon_idx = None
            canon_lbl = None
        else:
            count = seen_targets.get(resolved, 0)
            seen_targets[resolved] = count + 1
            rank = count
            is_dup = count > 0
            if count == 0:
                action = "keep_canonical"
                canon_idx = canonical_index_map[resolved]
                canon_lbl = resolved
            else:
                action = "drop_duplicate"
                canon_idx = None
                canon_lbl = None

        rows.append(
            ChannelMappingAuditRow(
                raw_index=idx,
                raw_edf_label=raw_lbl,
                mne_label=mne_lbl,
                pipeline_v17_base_label=v17_base,
                is_auxiliary=aux,
                is_duplicate_occurrence=is_dup,
                duplicate_rank=rank,
                action=action,
                canonical_index=canon_idx,
                canonical_label=canon_lbl,
                channel_mapping_id=spec.channel_mapping_id,
            )
        )
    return rows


def _resolve_single_channel_name(raw_name: str, spec: ChannelMappingSpec) -> str | None:
    cleaned = raw_name.strip()
    if is_auxiliary_channel(cleaned):
        return None
    if cleaned in spec.canonical_channels:
        return cleaned
    if cleaned in spec.raw_to_canonical_aliases:
        alias_target = spec.raw_to_canonical_aliases[cleaned]
        if alias_target in spec.canonical_channels:
            return alias_target
    if spec.dedup_policy != "keep_all_indexed":
        stripped = strip_mne_duplicate_suffix(cleaned)
        if stripped in spec.canonical_channels:
            return stripped
    return None


def apply_channel_mapping(
    data: np.ndarray,
    raw_channel_names: Sequence[str],
    spec: ChannelMappingSpec,
    *,
    sfreq: float | None = None,
    strict_sfreq: bool = True,
    scale_from_volts: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Deterministically select, deduplicate, and reorder channels to match spec or raise loudly.

    Args:
        data: Array with shape (n_raw_channels, n_samples).
        raw_channel_names: Ordered channel names matching axis 0 of data.
        spec: Target ChannelMappingSpec contract.
        sfreq: Optional recording sampling rate in Hz to validate against spec.
        strict_sfreq: When True, raise ChannelMappingError if sfreq differs from spec.
        scale_from_volts: When True, multiply mapped data by spec.volts_to_unit_scale (1e6 for uV).

    Returns:
        Tuple of (mapped_data with shape (spec.n_channels, n_samples), canonical_channel_list).
    """
    spec.validate()
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ChannelMappingError(f"Expected 2D EEG array (n_channels, n_samples), got shape {arr.shape}.")
    if arr.shape[0] != len(raw_channel_names):
        raise ChannelMappingError(
            f"Data channel axis ({arr.shape[0]}) != len(raw_channel_names) ({len(raw_channel_names)})."
        )
    if strict_sfreq and sfreq is not None:
        if abs(float(sfreq) - spec.expected_sampling_rate_hz) > 1e-3:
            raise ChannelMappingError(
                f"Sampling rate mismatch: recording has {sfreq} Hz, "
                f"ChannelMappingSpec '{spec.channel_mapping_id}' requires {spec.expected_sampling_rate_hz} Hz."
            )

    resolved_indices: dict[str, list[int]] = {}
    for row_idx, ch_name in enumerate(raw_channel_names):
        canonical_target = _resolve_single_channel_name(ch_name, spec)
        if canonical_target is None:
            continue
        resolved_indices.setdefault(canonical_target, []).append(row_idx)

    if spec.dedup_policy == "reject_duplicates":
        dups = {k: v for k, v in resolved_indices.items() if len(v) > 1}
        if dups:
            raise ChannelMappingError(
                f"Duplicate occurrences found under reject_duplicates policy: {dups}"
            )

    missing = [ch for ch in spec.canonical_channels if ch not in resolved_indices]
    if missing:
        raise ChannelMappingError(
            f"Missing {len(missing)} required canonical channel(s) for spec '{spec.channel_mapping_id}': "
            f"{missing}. Available raw channels: {list(raw_channel_names)}"
        )

    selected_rows = [resolved_indices[ch][0] for ch in spec.canonical_channels]
    mapped = np.array(arr[selected_rows, :], copy=True)
    if scale_from_volts:
        mapped = (mapped.astype(np.float64) * spec.volts_to_unit_scale).astype(arr.dtype)
    return mapped, list(spec.canonical_channels)
