"""Seizure event, recording-gap, and multi-SOP preictal coverage inspector CLI.

Prints structured event tables across all annotated seizures (both actual EDF filename
e.g. `chb01_21.edf` and canonical `record_id` e.g. `chb01_rec_021`), detailing:
  - Wall-clock chronology, recording gaps, and `chb01_20.edf` -> `chb01_21.edf` 243s gap anatomy.
  - Preictal coverage across `[600, 900, 1200, 1800, 2400, 3000]` seconds under `A0` vs `A1`.
  - Inter-seizure proximity, prior postictal/ictal overlaps, and event-dependency merges.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (
    ProtocolId,
    analyze_seizure_coverage,
    build_patient_timeline,
    read_channel_spec_json,
    read_records_json,
    read_seizure_events_csv,
    read_split_manifest_json,
)

DEFAULT_SOPS: tuple[float, ...] = (600.0, 900.0, 1200.0, 1800.0, 2400.0, 3000.0)


def inspect_patient_events(
    *,
    patient_id: str = "chb01",
    workspace_root: Path = REPO_ROOT,
    sops_s: Sequence[float] = DEFAULT_SOPS,
    sph_s: float = 60.0,
    post_ictal_s: float = 120.0,
) -> dict[str, Any]:
    """Load verified manifests and summarize all seizure events, gaps, and A0/A1 SOP coverage."""
    manifests_dir = workspace_root / "data_manifests"
    artifacts_dir = workspace_root / "artifacts" / "phase01"

    records = read_records_json(manifests_dir / f"{patient_id}_records.json")
    events = read_seizure_events_csv(manifests_dir / f"{patient_id}_seizure_events.csv")
    ch_spec = read_channel_spec_json(artifacts_dir / f"{patient_id}_channel_spec.json")
    timeline = build_patient_timeline(records, events, patient_id=patient_id)
    rec_map = timeline.record_map()

    coverage = analyze_seizure_coverage(
        timeline,
        candidate_sops_s=sops_s,
        sph_s=sph_s,
        post_ictal_s=post_ictal_s,
        channel_mapping_id=ch_spec.channel_mapping_id,
    )
    cov_lookup = {(c.protocol_id, c.event_id, int(round(c.sop_s))): c for c in coverage}

    event_catalog: list[dict[str, Any]] = []
    for ev in timeline.seizure_events:
        trec = rec_map[ev.record_id]
        c_a0_1800 = cov_lookup.get((ProtocolId.A0_FILE_LOCAL.value, ev.event_id, 1800))
        c_a1_1800 = cov_lookup.get((ProtocolId.A1_TIMELINE_CROSS_FILE.value, ev.event_id, 1800))
        event_catalog.append(
            {
                "event_id": ev.event_id,
                "record_id": ev.record_id,
                "filename": ev.filename,
                "segment_id": trec.segment_id,
                "file_onset_s": ev.file_onset_s,
                "file_offset_s": ev.file_offset_s,
                "duration_s": ev.duration_s,
                "patient_onset_s": ev.patient_onset_s,
                "patient_offset_s": ev.patient_offset_s,
                "preceding_file_gap_s": trec.gap_from_previous_s,
                "inter_seizure_interval_s": c_a1_1800.inter_seizure_interval_s if c_a1_1800 else None,
                "A0_1800s_ew_windows": c_a0_1800.n_preictal_early_warning_windows if c_a0_1800 else None,
                "A1_1800s_ew_windows": c_a1_1800.n_preictal_early_warning_windows if c_a1_1800 else None,
                "A1_1800s_contributing_files": list(c_a1_1800.contributing_filenames) if c_a1_1800 else [ev.filename],
            }
        )

    gap_discontinuities = [
        {
            "record_id": r.record_id,
            "filename": r.filename,
            "segment_id": r.segment_id,
            "gap_from_previous_s": r.gap_from_previous_s,
            "patient_start_s": r.patient_start_s,
            "duration_s": r.duration_s,
        }
        for r in timeline.records
        if r.gap_from_previous_s is not None and r.gap_from_previous_s > timeline.gap_tolerance_s
    ]

    split_a1_path = artifacts_dir / f"{patient_id}_split_manifest_A1.json"
    merged_groups = (
        list(read_split_manifest_json(split_a1_path).merged_event_groups)
        if split_a1_path.is_file()
        else []
    )

    return {
        "patient_id": patient_id,
        "n_records": len(timeline.records),
        "n_seizure_events": len(timeline.seizure_events),
        "n_segments": timeline.n_segments,
        "total_recorded_s": timeline.total_recorded_s,
        "total_timeline_span_s": timeline.total_timeline_span_s,
        "total_gap_s": timeline.total_gap_s,
        "major_recording_gaps": gap_discontinuities,
        "event_catalog": event_catalog,
        "A1_merged_dependency_groups": merged_groups,
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Format human-readable CLI summary table."""
    lines = [
        f"=== {report['patient_id']} Seizure Event & Timeline Inspection ===",
        (
            f"Records: {report['n_records']} | Seizures: {report['n_seizure_events']} | "
            f"Segments: {report['n_segments']} | Recorded: {report['total_recorded_s']:.1f}s "
            f"({report['total_recorded_s'] / 3600.0:.2f}h) | Total Gap: {report['total_gap_s']:.1f}s"
        ),
        "",
        "Event ID      | Record ID     | EDF File     | Onset..Offset (Dur) | Prev Gap | ISI (s) | A0 EW@1800 | A1 EW@1800 | A1 Files @1800s",
        "-" * 126,
    ]
    for ev in report["event_catalog"]:
        isi_str = f"{ev['inter_seizure_interval_s']:.0f}" if ev["inter_seizure_interval_s"] is not None else "-"
        gap_str = f"{ev['preceding_file_gap_s']:.0f}s" if ev["preceding_file_gap_s"] is not None else "0s"
        files_str = ", ".join(ev["A1_1800s_contributing_files"])
        lines.append(
            f"{ev['event_id']:<13} | {ev['record_id']:<13} | {ev['filename']:<12} | "
            f"{int(ev['file_onset_s']):>4}..{int(ev['file_offset_s']):<4} ({int(ev['duration_s']):>3}s)  | "
            f"{gap_str:>8} | {isi_str:>7} | {ev['A0_1800s_ew_windows']:>10} | "
            f"{ev['A1_1800s_ew_windows']:>10} | {files_str}"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect seizure events, gaps, and multi-SOP coverage.")
    parser.add_argument("--patient", default="chb01", help="Target patient ID (default: chb01).")
    parser.add_argument("--workspace-root", type=Path, default=REPO_ROOT, help="Repository root directory.")
    parser.add_argument("--json", action="store_true", help="Emit full JSON payload instead of formatted table.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = inspect_patient_events(
        patient_id=args.patient,
        workspace_root=args.workspace_root.resolve(),
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
