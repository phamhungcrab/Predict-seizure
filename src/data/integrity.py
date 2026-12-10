"""Cryptographic checksums and EDF header/MNE/summary integrity auditing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data.annotations import (
    EdfBinaryHeader,
    MneEdfInspection,
    SummaryDocument,
    SummaryFileEntry,
    inspect_edf_with_mne,
    read_edf_binary_header,
)
from src.data.schema import DATA_CONTRACT_VERSION, RecordMetadata, SeizureEvent


def compute_sha256(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file using streaming reads."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dataset_fingerprint(file_sha256_map: Mapping[str, str]) -> str:
    """Deterministic SHA-256 fingerprint over sorted (filename, sha256) pairs."""
    hasher = hashlib.sha256()
    for fname in sorted(file_sha256_map.keys()):
        line = f"{fname}:{file_sha256_map[fname].lower()}\n".encode("utf-8")
        hasher.update(line)
    return hasher.hexdigest()


def verify_single_edf(
    edf_path: Path | str,
    *,
    patient_id: str,
    record_id: str,
    relative_root: Path | str | None = None,
    summary_entry: SummaryFileEntry | None = None,
    upstream_sha256: str | None = None,
    expected_sfreq_hz: float | None = None,
    seizure_annotation_path: Path | str | None = None,
    duration_tolerance_s: float = 1.0,
    channel_mapping_id: str | None = None,
    n_canonical_channels: int | None = None,
    verify_with_mne: bool = True,
) -> tuple[RecordMetadata, EdfBinaryHeader | None, MneEdfInspection | None]:
    """Audit one EDF file across byte-size, SHA-256, binary header, MNE, and summary metadata."""
    path = Path(edf_path)
    rel_path = (
        str(path.relative_to(Path(relative_root))).replace("\\", "/")
        if relative_root is not None and path.is_relative_to(Path(relative_root))
        else path.name
    )
    has_sz_file = (
        Path(seizure_annotation_path).is_file()
        if seizure_annotation_path is not None
        else path.with_name(f"{path.name}.seizures").is_file()
    )
    issues: list[str] = []

    if not path.is_file():
        issues.append("file_missing")
        meta = RecordMetadata(
            record_id=record_id,
            patient_id=patient_id,
            filename=path.name,
            relative_path=rel_path,
            byte_size=0,
            sha256="",
            upstream_sha256=upstream_sha256,
            upstream_sha256_verified=False if upstream_sha256 is not None else None,
            edf_start_date="",
            edf_start_time="",
            edf_start_iso=None,
            summary_start_time=summary_entry.start_time_hms if summary_entry else None,
            summary_end_time=summary_entry.end_time_hms if summary_entry else None,
            n_records=0,
            record_duration_s=0.0,
            edf_duration_s=0.0,
            summary_duration_s=summary_entry.duration_s if summary_entry else None,
            duration_mismatch_s=None,
            sampling_rate_hz=expected_sfreq_hz or 1.0,
            n_samples=0,
            n_raw_channels=0,
            raw_channel_names=(),
            n_canonical_channels=n_canonical_channels,
            channel_mapping_id=channel_mapping_id,
            n_seizures=len(summary_entry.seizures) if summary_entry else 0,
            has_seizure_file=has_sz_file,
            integrity_ok=False,
            integrity_issues=tuple(issues),
        )
        return meta, None, None

    byte_size = path.stat().st_size
    sha256 = compute_sha256(path)
    upstream_verified: bool | None = None
    if upstream_sha256 is not None:
        upstream_verified = sha256.lower() == upstream_sha256.lower()
        if not upstream_verified:
            issues.append(f"upstream_sha256_mismatch:expected={upstream_sha256}:got={sha256}")

    binary_hdr: EdfBinaryHeader | None = None
    try:
        binary_hdr = read_edf_binary_header(path)
    except Exception as exc:
        issues.append(f"binary_header_error:{exc}")

    mne_insp: MneEdfInspection | None = None
    if verify_with_mne:
        try:
            mne_insp = inspect_edf_with_mne(path)
        except Exception as exc:
            issues.append(f"mne_read_error:{exc}")

    if binary_hdr is not None:
        if not binary_hdr.size_matches_header:
            issues.append(
                f"byte_size_mismatch:actual={binary_hdr.actual_file_bytes}:expected={binary_hdr.expected_file_bytes}"
            )
        if binary_hdr.n_data_records <= 0:
            issues.append(f"invalid_n_data_records:{binary_hdr.n_data_records}")
        if expected_sfreq_hz is not None and abs(binary_hdr.primary_sampling_rate_hz - expected_sfreq_hz) > 1e-3:
            issues.append(
                f"sfreq_mismatch:edf={binary_hdr.primary_sampling_rate_hz}:expected={expected_sfreq_hz}"
            )

    if binary_hdr is not None and mne_insp is not None:
        if mne_insp.n_times != binary_hdr.n_samples:
            issues.append(f"mne_n_times_mismatch:mne={mne_insp.n_times}:binary={binary_hdr.n_samples}")
        if abs(mne_insp.sfreq - binary_hdr.primary_sampling_rate_hz) > 1e-3:
            issues.append(
                f"mne_sfreq_mismatch:mne={mne_insp.sfreq}:binary={binary_hdr.primary_sampling_rate_hz}"
            )
        if not mne_insp.units_all_volts:
            issues.append("mne_non_volt_channel_unit")

    edf_duration_s = (
        binary_hdr.duration_s
        if binary_hdr is not None
        else (mne_insp.duration_s if mne_insp is not None else 0.0)
    )
    summary_duration_s = summary_entry.duration_s if summary_entry is not None else None
    duration_mismatch_s: float | None = None
    if summary_duration_s is not None and binary_hdr is not None:
        duration_mismatch_s = float(edf_duration_s - summary_duration_s)
        if abs(duration_mismatch_s) > duration_tolerance_s:
            issues.append(
                f"summary_duration_mismatch:edf={edf_duration_s}:summary={summary_duration_s}"
            )

    if summary_entry is not None:
        if len(summary_entry.seizures) != summary_entry.n_seizures_declared:
            issues.append(
                f"summary_seizure_count_mismatch:declared={summary_entry.n_seizures_declared}:parsed={len(summary_entry.seizures)}"
            )
        for sz in summary_entry.seizures:
            if sz.start_s < 0 or sz.end_s <= sz.start_s or sz.end_s > edf_duration_s + duration_tolerance_s:
                issues.append(
                    f"seizure_out_of_bounds:idx={sz.seizure_index_in_file}:[{sz.start_s},{sz.end_s}]:dur={edf_duration_s}"
                )
        if summary_entry.n_seizures_declared > 0 and not has_sz_file:
            # Informational warning if .edf.seizures sidecar was not staged locally; not fatal if summary is intact.
            pass

    raw_channels = (
        binary_hdr.channel_labels
        if binary_hdr is not None
        else (mne_insp.ch_names if mne_insp is not None else ())
    )
    sfreq_val = (
        binary_hdr.primary_sampling_rate_hz
        if binary_hdr is not None
        else (mne_insp.sfreq if mne_insp is not None else (expected_sfreq_hz or 1.0))
    )

    meta = RecordMetadata(
        record_id=record_id,
        patient_id=patient_id,
        filename=path.name,
        relative_path=rel_path,
        byte_size=byte_size,
        sha256=sha256,
        upstream_sha256=upstream_sha256,
        upstream_sha256_verified=upstream_verified,
        edf_start_date=binary_hdr.start_date if binary_hdr else "",
        edf_start_time=binary_hdr.start_time if binary_hdr else "",
        edf_start_iso=binary_hdr.start_datetime_iso if binary_hdr else None,
        summary_start_time=summary_entry.start_time_hms if summary_entry else None,
        summary_end_time=summary_entry.end_time_hms if summary_entry else None,
        n_records=binary_hdr.n_data_records if binary_hdr else 0,
        record_duration_s=binary_hdr.record_duration_s if binary_hdr else 0.0,
        edf_duration_s=edf_duration_s,
        summary_duration_s=summary_duration_s,
        duration_mismatch_s=duration_mismatch_s,
        sampling_rate_hz=sfreq_val,
        n_samples=binary_hdr.n_samples if binary_hdr else (mne_insp.n_times if mne_insp else 0),
        n_raw_channels=len(raw_channels),
        raw_channel_names=raw_channels,
        n_canonical_channels=n_canonical_channels,
        channel_mapping_id=channel_mapping_id,
        n_seizures=len(summary_entry.seizures) if summary_entry else 0,
        has_seizure_file=has_sz_file,
        integrity_ok=len(issues) == 0,
        integrity_issues=tuple(issues),
    )
    return meta, binary_hdr, mne_insp


@dataclass(frozen=True)
class DatasetIntegrityReport:
    """Aggregate integrity audit across all expected recordings for one patient."""

    patient_id: str
    contract_version: str
    n_expected_records: int
    n_verified_ok: int
    n_failed: int
    missing_filenames: tuple[str, ...]
    extra_filenames: tuple[str, ...]
    total_bytes: int
    total_duration_s: float
    total_seizures: int
    dataset_sha256_fingerprint: str
    upstream_sha256_available: bool
    upstream_sha256_all_matched: bool | None
    unique_sampling_rates_hz: tuple[float, ...]
    unique_raw_channel_counts: tuple[int, ...]
    unique_raw_channel_layouts: tuple[tuple[str, ...], ...]
    records: tuple[RecordMetadata, ...]
    seizure_events: tuple[SeizureEvent, ...]
    all_integrity_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "contract_version": self.contract_version,
            "n_expected_records": self.n_expected_records,
            "n_verified_ok": self.n_verified_ok,
            "n_failed": self.n_failed,
            "missing_filenames": list(self.missing_filenames),
            "extra_filenames": list(self.extra_filenames),
            "total_bytes": self.total_bytes,
            "total_duration_s": self.total_duration_s,
            "total_duration_h": round(self.total_duration_s / 3600.0, 6),
            "total_seizures": self.total_seizures,
            "dataset_sha256_fingerprint": self.dataset_sha256_fingerprint,
            "upstream_sha256_available": self.upstream_sha256_available,
            "upstream_sha256_all_matched": self.upstream_sha256_all_matched,
            "unique_sampling_rates_hz": list(self.unique_sampling_rates_hz),
            "unique_raw_channel_counts": list(self.unique_raw_channel_counts),
            "unique_raw_channel_layouts": [list(layout) for layout in self.unique_raw_channel_layouts],
            "all_integrity_ok": self.all_integrity_ok,
            "records": [r.to_dict() for r in self.records],
            "seizure_events": [e.to_dict() for e in self.seizure_events],
        }


def verify_patient_dataset(
    patient_id: str,
    ordered_filenames: Sequence[str],
    record_ids: Mapping[str, str],
    edf_paths: Mapping[str, Path],
    *,
    summary_doc: SummaryDocument | None = None,
    upstream_sha256_map: Mapping[str, str] | None = None,
    seizure_annotation_paths: Mapping[str, Path] | None = None,
    extra_filenames: Sequence[str] = (),
    relative_root: Path | str | None = None,
    expected_sfreq_hz: float | None = None,
    duration_tolerance_s: float = 1.0,
    channel_mapping_id: str | None = None,
    n_canonical_channels: int | None = None,
    verify_with_mne: bool = True,
) -> DatasetIntegrityReport:
    """Run full integrity verification over all ordered records for one patient."""
    summary_map = summary_doc.file_map() if summary_doc is not None else {}
    up_map = upstream_sha256_map or {}
    sz_path_map = seizure_annotation_paths or {}

    records: list[RecordMetadata] = []
    seizure_events: list[SeizureEvent] = []
    sha_map: dict[str, str] = {}
    missing: list[str] = []
    evt_counter = 0

    for fname in ordered_filenames:
        rec_id = record_ids[fname]
        sum_entry = summary_map.get(fname)
        edf_path = edf_paths.get(fname)
        if edf_path is None:
            missing.append(fname)
            edf_path = Path(fname)

        sf_expected = expected_sfreq_hz
        if sf_expected is None and sum_entry is not None:
            sf_expected = sum_entry.sampling_rate_hz

        meta, _, _ = verify_single_edf(
            edf_path,
            patient_id=patient_id,
            record_id=rec_id,
            relative_root=relative_root,
            summary_entry=sum_entry,
            upstream_sha256=up_map.get(fname),
            expected_sfreq_hz=sf_expected,
            seizure_annotation_path=sz_path_map.get(fname),
            duration_tolerance_s=duration_tolerance_s,
            channel_mapping_id=channel_mapping_id,
            n_canonical_channels=n_canonical_channels,
            verify_with_mne=verify_with_mne,
        )
        records.append(meta)
        if meta.sha256:
            sha_map[fname] = meta.sha256

        if sum_entry is not None:
            for sz in sum_entry.seizures:
                evt_counter += 1
                seizure_events.append(
                    SeizureEvent(
                        event_id=f"{patient_id}_evt_{evt_counter:02d}",
                        patient_id=patient_id,
                        record_id=rec_id,
                        filename=fname,
                        seizure_index_in_file=sz.seizure_index_in_file,
                        file_onset_s=sz.start_s,
                        file_offset_s=sz.end_s,
                        source="verified_both" if meta.has_seizure_file else "summary",
                    )
                )

    n_ok = sum(1 for r in records if r.integrity_ok)
    n_failed = len(records) - n_ok
    up_flags = [r.upstream_sha256_verified for r in records if r.upstream_sha256_verified is not None]
    up_available = len(up_flags) > 0
    up_all_matched = all(up_flags) if up_available else None

    unique_sfs = tuple(sorted({round(r.sampling_rate_hz, 6) for r in records if r.integrity_ok}))
    unique_ch_counts = tuple(sorted({r.n_raw_channels for r in records if r.integrity_ok}))
    unique_layouts = tuple(dict.fromkeys(r.raw_channel_names for r in records if r.integrity_ok))

    return DatasetIntegrityReport(
        patient_id=patient_id,
        contract_version=DATA_CONTRACT_VERSION,
        n_expected_records=len(ordered_filenames),
        n_verified_ok=n_ok,
        n_failed=n_failed,
        missing_filenames=tuple(missing),
        extra_filenames=tuple(extra_filenames),
        total_bytes=sum(r.byte_size for r in records),
        total_duration_s=sum(r.edf_duration_s for r in records),
        total_seizures=len(seizure_events),
        dataset_sha256_fingerprint=compute_dataset_fingerprint(sha_map),
        upstream_sha256_available=up_available,
        upstream_sha256_all_matched=up_all_matched,
        unique_sampling_rates_hz=unique_sfs,
        unique_raw_channel_counts=unique_ch_counts,
        unique_raw_channel_layouts=unique_layouts,
        records=tuple(records),
        seizure_events=tuple(seizure_events),
        all_integrity_ok=(n_failed == 0 and len(missing) == 0),
    )
