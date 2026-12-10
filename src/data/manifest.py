"""Deterministic CSV, JSON, and SHA-256 manifest writers, readers, and cross-artifact validators."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data.channels import ChannelMappingAuditRow
from src.data.integrity import DatasetIntegrityReport, compute_dataset_fingerprint
from src.data.schema import (
    DATA_CONTRACT_VERSION,
    MANDATORY_WINDOW_INDEX_FIELDS,
    ChannelMappingSpec,
    RecordMetadata,
    SeizureEvent,
    SplitManifest,
    TimelineRecord,
    WindowIndexRecord,
)
from src.data.timeline import PatientTimeline, SeizureCoverageSummary


def _write_json(path: Path | str, payload: Any) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


def _read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_csv(path: Path | str, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return dest


def _read_csv(path: Path | str) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


RECORD_CSV_FIELDS: tuple[str, ...] = (
    "record_id",
    "patient_id",
    "filename",
    "relative_path",
    "byte_size",
    "sha256",
    "upstream_sha256",
    "upstream_sha256_verified",
    "edf_start_date",
    "edf_start_time",
    "edf_start_iso",
    "summary_start_time",
    "summary_end_time",
    "n_records",
    "record_duration_s",
    "edf_duration_s",
    "summary_duration_s",
    "duration_mismatch_s",
    "sampling_rate_hz",
    "n_samples",
    "n_raw_channels",
    "raw_channel_names",
    "n_canonical_channels",
    "channel_mapping_id",
    "n_seizures",
    "has_seizure_file",
    "integrity_ok",
    "integrity_issues",
    "contract_version",
)

SEIZURE_EVENT_CSV_FIELDS: tuple[str, ...] = (
    "event_id",
    "patient_id",
    "record_id",
    "filename",
    "seizure_index_in_file",
    "file_onset_s",
    "file_offset_s",
    "duration_s",
    "patient_onset_s",
    "patient_offset_s",
    "source",
    "contract_version",
)

TIMELINE_CSV_FIELDS: tuple[str, ...] = (
    "record_id",
    "patient_id",
    "filename",
    "chronological_index",
    "segment_id",
    "patient_start_s",
    "patient_end_s",
    "duration_s",
    "gap_from_previous_s",
    "overlaps_previous",
    "overlap_s",
    "timestamp_source",
    "sampling_rate_hz",
    "n_samples",
    "n_seizures",
    "seizure_event_ids",
    "edf_header_clock_diff_s",
    "contract_version",
)

CHANNEL_MAPPING_CSV_FIELDS: tuple[str, ...] = (
    "raw_index",
    "raw_edf_label",
    "mne_label",
    "pipeline_v17_base_label",
    "is_auxiliary",
    "is_duplicate_occurrence",
    "duplicate_rank",
    "action",
    "canonical_index",
    "canonical_label",
    "channel_mapping_id",
)

SEIZURE_COVERAGE_CSV_FIELDS: tuple[str, ...] = (
    "patient_id",
    "event_id",
    "record_id",
    "filename",
    "protocol_id",
    "sop_s",
    "sph_s",
    "effective_early_warning_span_s",
    "file_onset_s",
    "file_offset_s",
    "seizure_duration_s",
    "patient_onset_s",
    "patient_offset_s",
    "in_file_total_pre_onset_s",
    "in_file_preictal_s",
    "prior_file_preictal_s",
    "total_recorded_preictal_s",
    "missing_gap_in_sop_s",
    "before_recording_start_s",
    "preceding_file_gap_s",
    "inter_seizure_interval_s",
    "prior_postictal_overlap_s",
    "prior_ictal_overlap_s",
    "n_valid_preictal_and_sph_windows",
    "n_preictal_early_warning_windows",
    "n_sph_windows",
    "ideal_preictal_and_sph_windows",
    "ideal_early_warning_windows",
    "recorded_coverage_fraction",
    "early_warning_window_coverage_fraction",
    "n_contributing_prior_files",
    "contributing_record_ids",
    "contributing_filenames",
)

WINDOW_INDEX_CSV_FIELDS: tuple[str, ...] = (
    *MANDATORY_WINDOW_INDEX_FIELDS,
    "file_start_time",
    "file_end_time",
    "protocol_id",
    "is_early_warning_eligible",
    "contract_version",
)


def write_records_csv(path: Path | str, records: Sequence[RecordMetadata]) -> Path:
    return _write_csv(path, [r.to_dict(for_csv=True) for r in records], RECORD_CSV_FIELDS)


def read_records_csv(path: Path | str) -> list[RecordMetadata]:
    return [RecordMetadata.from_dict(row) for row in _read_csv(path)]


def write_records_json(
    path: Path | str,
    records: Sequence[RecordMetadata],
    *,
    patient_id: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    pid = patient_id or (records[0].patient_id if records else "unknown")
    sha_map = {r.filename: r.sha256 for r in records if r.sha256}
    payload: dict[str, Any] = {
        "contract_version": DATA_CONTRACT_VERSION,
        "patient_id": pid,
        "n_records": len(records),
        "total_bytes": sum(r.byte_size for r in records),
        "total_duration_s": sum(r.edf_duration_s for r in records),
        "dataset_sha256_fingerprint": compute_dataset_fingerprint(sha_map),
        "records": [r.to_dict(for_csv=False) for r in records],
    }
    if extra_metadata:
        payload.update(extra_metadata)
    return _write_json(path, payload)


def read_records_json(path: Path | str) -> list[RecordMetadata]:
    payload = _read_json(path)
    return [RecordMetadata.from_dict(item) for item in payload["records"]]


def write_checksums_sha256(path: Path | str, records: Sequence[RecordMetadata]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{r.sha256}  {r.filename}" for r in records if r.sha256]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return dest


def read_checksums_sha256(path: Path | str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            mapping[Path(parts[1].lstrip("*")).name] = parts[0].lower()
    return mapping


def write_integrity_report_json(path: Path | str, report: DatasetIntegrityReport) -> Path:
    return _write_json(path, report.to_dict())


def write_channel_mapping_csv(path: Path | str, rows: Sequence[ChannelMappingAuditRow]) -> Path:
    return _write_csv(path, [r.to_dict() for r in rows], CHANNEL_MAPPING_CSV_FIELDS)


def write_channel_spec_json(path: Path | str, spec: ChannelMappingSpec) -> Path:
    return _write_json(path, spec.to_dict())


def read_channel_spec_json(path: Path | str) -> ChannelMappingSpec:
    return ChannelMappingSpec.from_dict(_read_json(path))


def write_seizure_events_csv(path: Path | str, events: Sequence[SeizureEvent]) -> Path:
    return _write_csv(path, [e.to_dict(for_csv=True) for e in events], SEIZURE_EVENT_CSV_FIELDS)


def read_seizure_events_csv(path: Path | str) -> list[SeizureEvent]:
    return [SeizureEvent.from_dict(row) for row in _read_csv(path)]


def write_timeline_csv(path: Path | str, timeline: PatientTimeline) -> Path:
    return _write_csv(path, [r.to_dict(for_csv=True) for r in timeline.records], TIMELINE_CSV_FIELDS)


def read_timeline_csv(path: Path | str) -> list[TimelineRecord]:
    return [TimelineRecord.from_dict(row) for row in _read_csv(path)]


def write_timeline_json(path: Path | str, timeline: PatientTimeline) -> Path:
    return _write_json(path, timeline.to_dict())


def write_seizure_coverage_csv(path: Path | str, summaries: Sequence[SeizureCoverageSummary]) -> Path:
    return _write_csv(path, [s.to_dict(for_csv=True) for s in summaries], SEIZURE_COVERAGE_CSV_FIELDS)


def write_seizure_coverage_json(
    path: Path | str,
    summaries: Sequence[SeizureCoverageSummary],
    *,
    patient_id: str | None = None,
) -> Path:
    pid = patient_id or (summaries[0].patient_id if summaries else "unknown")
    return _write_json(
        path,
        {
            "contract_version": DATA_CONTRACT_VERSION,
            "patient_id": pid,
            "n_rows": len(summaries),
            "rows": [s.to_dict(for_csv=False) for s in summaries],
        },
    )


def write_window_index_csv(path: Path | str, windows: Sequence[WindowIndexRecord]) -> Path:
    return _write_csv(path, [w.to_dict(for_csv=True) for w in windows], WINDOW_INDEX_CSV_FIELDS)


def read_window_index_csv(path: Path | str) -> list[WindowIndexRecord]:
    return [WindowIndexRecord.from_dict(row) for row in _read_csv(path)]


def write_split_manifest_json(path: Path | str, manifest: SplitManifest) -> Path:
    return _write_json(path, manifest.to_dict())


def read_split_manifest_json(path: Path | str) -> SplitManifest:
    return SplitManifest.from_dict(_read_json(path))


@dataclass(frozen=True)
class ManifestBundleValidation:
    """Cross-artifact consistency audit over written CSV/JSON/SHA256 manifests."""

    ok: bool
    n_records: int
    n_seizure_events: int
    dataset_sha256_fingerprint: str
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "n_records": self.n_records,
            "n_seizure_events": self.n_seizure_events,
            "dataset_sha256_fingerprint": self.dataset_sha256_fingerprint,
            "error_count": len(self.errors),
            "errors": list(self.errors),
        }


def validate_manifest_bundle(
    *,
    records_csv: Path | str,
    records_json: Path | str,
    checksums_sha256: Path | str,
    seizure_events_csv: Path | str,
    timeline_csv: Path | str | None = None,
    split_manifests_json: Sequence[Path | str] = (),
) -> ManifestBundleValidation:
    """Validate internal and cross-file consistency across all generated Phase 01 manifests."""
    errors: list[str] = []

    recs_csv = read_records_csv(records_csv)
    recs_json = read_records_json(records_json)
    checksums = read_checksums_sha256(checksums_sha256)
    events = read_seizure_events_csv(seizure_events_csv)

    if len(recs_csv) != len(recs_json):
        errors.append(f"records_count_mismatch:csv={len(recs_csv)}:json={len(recs_json)}")

    csv_by_id = {r.record_id: r for r in recs_csv}
    json_by_id = {r.record_id: r for r in recs_json}
    if set(csv_by_id.keys()) != set(json_by_id.keys()):
        errors.append("record_id_set_mismatch_between_csv_and_json")

    for rid, r_csv in csv_by_id.items():
        r_json = json_by_id.get(rid)
        if r_json is None:
            continue
        if r_csv.sha256 != r_json.sha256 or r_csv.filename != r_json.filename:
            errors.append(f"record_mismatch_csv_vs_json:{rid}")
        if checksums.get(r_csv.filename) != r_csv.sha256:
            errors.append(f"checksum_mismatch:{r_csv.filename}")
        if not r_csv.integrity_ok:
            errors.append(f"record_integrity_not_ok:{r_csv.filename}:{r_csv.integrity_issues}")

    if len(checksums) != len(recs_csv):
        errors.append(f"checksum_count_mismatch:sha256={len(checksums)}:records={len(recs_csv)}")

    declared_sz_total = sum(r.n_seizures for r in recs_csv)
    if len(events) != declared_sz_total:
        errors.append(f"seizure_event_count_mismatch:events_csv={len(events)}:records_sum={declared_sz_total}")

    for ev in events:
        if ev.record_id not in csv_by_id:
            errors.append(f"seizure_event_unknown_record_id:{ev.event_id}:{ev.record_id}")

    if timeline_csv is not None:
        t_recs = read_timeline_csv(timeline_csv)
        if {t.record_id for t in t_recs} != set(csv_by_id.keys()):
            errors.append("timeline_record_ids_mismatch_records_csv")

    for sp_path in split_manifests_json:
        sp = read_split_manifest_json(sp_path)
        sp_rids = {
            rid
            for fold in sp.folds
            for entry in fold.entries.values()
            for rid in entry.record_ids
        }
        if sp_rids != set(csv_by_id.keys()):
            errors.append(f"split_manifest_record_ids_mismatch:{Path(sp_path).name}")

    fp = compute_dataset_fingerprint({r.filename: r.sha256 for r in recs_csv if r.sha256})
    return ManifestBundleValidation(
        ok=len(errors) == 0,
        n_records=len(recs_csv),
        n_seizure_events=len(events),
        dataset_sha256_fingerprint=fp,
        errors=tuple(errors),
    )
