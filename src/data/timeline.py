"""Patient-level chronological timeline builder, dual-protocol (A0/A1) window indexer, and SOP coverage audit.

Key invariants:
  - Handles midnight rollover (24:xx:xx / 25:xx:xx and 23:xx -> 00:xx) and multi-day spans.
  - Preserves true recording gaps explicitly; NEVER concatenates signals across gaps and
    NEVER creates windows crossing an EDF file boundary or recording gap.
  - Implements BOTH Protocol A0 (file_local_reference, matching pipeline_3e_v17 Module 3)
    and Protocol A1 (timeline_cross_file, computing TTS across prior/contiguous files).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Sequence

from src.data.annotations import parse_clock_hms_to_seconds, parse_edf_start_datetime
from src.data.schema import (
    DATA_CONTRACT_VERSION,
    FEATURE_SCHEMA_VERSION_DEFAULT,
    LABEL_EXCLUDED_VALUE,
    LabelClass,
    ProtocolId,
    RecordMetadata,
    SeizureEvent,
    TimelineRecord,
    WindowIndexRecord,
)


@dataclass(frozen=True)
class PatientTimeline:
    """Complete chronological patient timeline uniting recordings, gaps, segments, and seizures."""

    patient_id: str
    gap_tolerance_s: float
    records: tuple[TimelineRecord, ...]
    seizure_events: tuple[SeizureEvent, ...]
    total_recorded_s: float
    total_timeline_span_s: float
    total_gap_s: float
    n_segments: int
    n_overlaps: int
    contract_version: str = DATA_CONTRACT_VERSION

    def record_map(self) -> dict[str, TimelineRecord]:
        return {r.record_id: r for r in self.records}

    def filename_map(self) -> dict[str, TimelineRecord]:
        return {r.filename: r for r in self.records}

    def event_map(self) -> dict[str, SeizureEvent]:
        return {e.event_id: e for e in self.seizure_events}

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "patient_id": self.patient_id,
            "gap_tolerance_s": self.gap_tolerance_s,
            "n_records": len(self.records),
            "n_seizure_events": len(self.seizure_events),
            "n_segments": self.n_segments,
            "n_overlaps": self.n_overlaps,
            "total_recorded_s": self.total_recorded_s,
            "total_recorded_h": round(self.total_recorded_s / 3600.0, 6),
            "total_timeline_span_s": self.total_timeline_span_s,
            "total_gap_s": self.total_gap_s,
            "records": [r.to_dict() for r in self.records],
            "seizure_events": [e.to_dict() for e in self.seizure_events],
        }


def _extract_edf_datetime(rec: RecordMetadata) -> datetime | None:
    if rec.edf_start_iso:
        try:
            return datetime.fromisoformat(rec.edf_start_iso)
        except ValueError:
            pass
    if rec.edf_start_date and rec.edf_start_time:
        return parse_edf_start_datetime(rec.edf_start_date, rec.edf_start_time)
    return None


def _clock_mod_86400(hms: str) -> int:
    return parse_clock_hms_to_seconds(hms) % 86400


def _compute_abs_start_seconds(
    records: Sequence[RecordMetadata],
    *,
    prefer_edf_header_dates: bool = True,
) -> tuple[list[float], list[str], list[float | None]]:
    """Resolve monotonic wall-clock start offsets (seconds) handling 24:xx:xx rollover & EDF dates."""
    if not records:
        return [], [], []

    abs_starts: list[float] = []
    sources: list[str] = []
    clock_diffs: list[float | None] = []

    day_offset = 0
    prev_end_abs: float | None = None
    prev_edf_dt: datetime | None = None

    for idx, rec in enumerate(records):
        edf_dt = _extract_edf_datetime(rec)
        has_summary_time = bool(rec.summary_start_time)
        has_edf_time = bool(rec.edf_start_time)

        # Compute cross-check difference between EDF header time-of-day and summary time-of-day.
        clock_diff: float | None = None
        if has_summary_time and has_edf_time:
            try:
                s_mod = _clock_mod_86400(rec.summary_start_time or "")
                e_mod = _clock_mod_86400(rec.edf_start_time)
                raw_diff = float(e_mod - s_mod)
                # Wrap circularly to [-43200, 43200].
                if raw_diff > 43200:
                    raw_diff -= 86400
                elif raw_diff < -43200:
                    raw_diff += 86400
                clock_diff = raw_diff
            except ValueError:
                clock_diff = None
        clock_diffs.append(clock_diff)

        # Determine raw seconds-in-day from summary (preferred for CHB-MIT 24:xx consistency) or EDF header.
        if has_summary_time:
            raw_sec = float(parse_clock_hms_to_seconds(rec.summary_start_time or ""))
            src = "summary+edf_header" if edf_dt is not None else "summary"
        elif edf_dt is not None:
            raw_sec = float(edf_dt.hour * 3600 + edf_dt.minute * 60 + edf_dt.second)
            src = "edf_header"
        elif has_edf_time:
            raw_sec = float(parse_clock_hms_to_seconds(rec.edf_start_time))
            src = "edf_header_time"
        else:
            # Fallback: place immediately after previous record with zero assumed gap.
            raw_sec = prev_end_abs if prev_end_abs is not None else 0.0
            abs_starts.append(raw_sec)
            sources.append("synthetic_contiguous")
            prev_end_abs = raw_sec + float(rec.edf_duration_s)
            prev_edf_dt = edf_dt
            continue

        if idx == 0:
            candidate = raw_sec
        else:
            assert prev_end_abs is not None
            candidate = day_offset * 86400.0 + raw_sec

            # Use EDF header calendar delta if valid and strictly informative for multi-day jumps.
            used_edf_delta = False
            if prefer_edf_header_dates and edf_dt is not None and prev_edf_dt is not None:
                edf_delta_s = (edf_dt - prev_edf_dt).total_seconds()
                if edf_delta_s >= -3600.0:
                    edf_based_start = abs_starts[-1] + edf_delta_s
                    # Only adopt EDF calendar date jump when EDF header clock aligns closely with summary clock
                    # (or when summary clock is absent).
                    if clock_diff is None or abs(clock_diff) <= 5.0:
                        # Check if EDF header calendar delta agrees with raw_sec modulo 86400.
                        delta_mod = abs(((edf_based_start - candidate) + 43200.0) % 86400.0 - 43200.0)
                        if delta_mod <= 5.0 and edf_based_start >= prev_end_abs - 3600.0:
                            day_offset = int(round((edf_based_start - raw_sec) / 86400.0))
                            candidate = day_offset * 86400.0 + raw_sec
                            src = "edf_header+summary_verified" if has_summary_time else "edf_header"
                            used_edf_delta = True

            if not used_edf_delta:
                # Midnight rollover: if candidate appears > 12h earlier than previous end, advance calendar day.
                while (prev_end_abs - candidate) > 43200.0:
                    day_offset += 1
                    candidate = day_offset * 86400.0 + raw_sec

        abs_starts.append(candidate)
        sources.append(src)
        prev_end_abs = candidate + float(rec.edf_duration_s)
        prev_edf_dt = edf_dt

    origin = abs_starts[0]
    rel_starts = [float(s - origin) for s in abs_starts]
    return rel_starts, sources, clock_diffs


def build_patient_timeline(
    records: Sequence[RecordMetadata],
    seizure_events: Sequence[SeizureEvent],
    *,
    patient_id: str | None = None,
    gap_tolerance_s: float = 30.0,
    prefer_edf_header_dates: bool = True,
) -> PatientTimeline:
    """Build chronological patient timeline with gaps, overlaps, contiguous segments, and patient-clock seizures."""
    if not records:
        pid = patient_id or "unknown"
        return PatientTimeline(
            patient_id=pid,
            gap_tolerance_s=gap_tolerance_s,
            records=(),
            seizure_events=(),
            total_recorded_s=0.0,
            total_timeline_span_s=0.0,
            total_gap_s=0.0,
            n_segments=0,
            n_overlaps=0,
        )

    pid = patient_id or records[0].patient_id
    rel_starts, sources, clock_diffs = _compute_abs_start_seconds(
        records,
        prefer_edf_header_dates=prefer_edf_header_dates,
    )

    # Index raw seizures by record_id before chronological ordering.
    seizures_by_record: dict[str, list[SeizureEvent]] = {}
    for ev in seizure_events:
        seizures_by_record.setdefault(ev.record_id, []).append(ev)

    # Build preliminary items and sort chronologically if timestamps ever arrived out of order.
    indexed_records = list(enumerate(records))
    indexed_records.sort(key=lambda pair: (rel_starts[pair[0]], pair[0]))

    # Re-zero origin in case sorting moved an earlier record to index 0.
    min_start = min(rel_starts[i] for i, _ in indexed_records)

    timeline_records: list[TimelineRecord] = []
    updated_events: list[SeizureEvent] = []
    seg_idx = 1
    n_overlaps = 0
    total_gap = 0.0
    prev_end: float | None = None
    evt_counter = 0

    for chrono_idx, (orig_idx, rec) in enumerate(indexed_records):
        p_start = float(rel_starts[orig_idx] - min_start)
        dur = float(rec.edf_duration_s)
        p_end = p_start + dur

        gap: float | None = None
        overlaps_prev = False
        overlap_s = 0.0
        if prev_end is not None:
            gap = float(p_start - prev_end)
            if gap < -1e-6:
                overlaps_prev = True
                overlap_s = float(-gap)
                n_overlaps += 1
                seg_idx += 1
            else:
                if gap < 0.0:
                    gap = 0.0
                if gap > gap_tolerance_s:
                    seg_idx += 1
                total_gap += gap

        seg_id = f"{pid}_seg_{seg_idx:03d}"

        # Map seizures inside this recording onto patient timeline coordinates.
        rec_ev_list = sorted(seizures_by_record.get(rec.record_id, []), key=lambda e: e.file_onset_s)
        rec_ev_ids: list[str] = []
        for ev in rec_ev_list:
            evt_counter += 1
            stable_ev_id = f"{pid}_evt_{evt_counter:02d}"
            rec_ev_ids.append(stable_ev_id)
            updated_events.append(
                SeizureEvent(
                    event_id=stable_ev_id,
                    patient_id=pid,
                    record_id=rec.record_id,
                    filename=rec.filename,
                    seizure_index_in_file=ev.seizure_index_in_file,
                    file_onset_s=ev.file_onset_s,
                    file_offset_s=ev.file_offset_s,
                    patient_onset_s=p_start + ev.file_onset_s,
                    patient_offset_s=p_start + ev.file_offset_s,
                    source=ev.source,
                )
            )

        trec = TimelineRecord(
            record_id=rec.record_id,
            patient_id=pid,
            filename=rec.filename,
            chronological_index=chrono_idx,
            segment_id=seg_id,
            patient_start_s=p_start,
            patient_end_s=p_end,
            duration_s=dur,
            gap_from_previous_s=gap,
            overlaps_previous=overlaps_prev,
            overlap_s=overlap_s,
            timestamp_source=sources[orig_idx],
            sampling_rate_hz=rec.sampling_rate_hz,
            n_samples=rec.n_samples,
            n_seizures=len(rec_ev_ids),
            seizure_event_ids=tuple(rec_ev_ids),
            edf_header_clock_diff_s=clock_diffs[orig_idx],
        )
        trec.validate()
        timeline_records.append(trec)
        prev_end = p_end

    total_recorded = sum(r.duration_s for r in timeline_records)
    total_span = timeline_records[-1].patient_end_s - timeline_records[0].patient_start_s
    n_segments = len({r.segment_id for r in timeline_records})

    return PatientTimeline(
        patient_id=pid,
        gap_tolerance_s=gap_tolerance_s,
        records=tuple(timeline_records),
        seizure_events=tuple(updated_events),
        total_recorded_s=float(total_recorded),
        total_timeline_span_s=float(total_span),
        total_gap_s=float(total_gap),
        n_segments=n_segments,
        n_overlaps=n_overlaps,
    )


@dataclass(frozen=True)
class LabelingConfig:
    """Explicit configuration for window generation and A0/A1 boundary labeling."""

    window_s: float = 10.0
    step_s: float = 5.0
    preictal_horizon_s: float = 1800.0
    sph_s: float = 60.0
    post_ictal_s: float = 120.0
    label_smooth: float = 0.03
    protocol: ProtocolId = ProtocolId.A1_TIMELINE_CROSS_FILE
    preprocessing_id: str = "raw_index_v1"
    feature_schema_version: str = FEATURE_SCHEMA_VERSION_DEFAULT

    def validate(self) -> None:
        if self.window_s <= 0 or self.step_s <= 0:
            raise ValueError(f"window_s ({self.window_s}) and step_s ({self.step_s}) must be > 0.")
        if self.preictal_horizon_s <= 0:
            raise ValueError(f"preictal_horizon_s must be > 0, got {self.preictal_horizon_s}")
        if self.sph_s < 0 or self.sph_s > self.preictal_horizon_s:
            raise ValueError(
                f"sph_s ({self.sph_s}) must satisfy 0 <= sph_s <= preictal_horizon_s ({self.preictal_horizon_s})."
            )
        if self.post_ictal_s < 0:
            raise ValueError(f"post_ictal_s must be >= 0, got {self.post_ictal_s}")
        if not (0.0 <= self.label_smooth < 1.0):
            raise ValueError(f"label_smooth must lie in [0, 1), got {self.label_smooth}")


def classify_window_interval(
    window_start_s: float,
    window_end_s: float,
    seizure_spans: Sequence[tuple[str, float, float]],
    *,
    preictal_horizon_s: float,
    sph_s: float,
    post_ictal_s: float,
    label_smooth: float = 0.03,
    per_event_horizon_map: Mapping[str, float] | None = None,
) -> tuple[float, str, float, str | None, bool]:
    """Classify a single window [window_start_s, window_end_s] against chronologically sorted seizure spans.

    Args:
        window_start_s: Window start in active coordinate system (file-local for A0, patient clock for A1).
        window_end_s: Window end (window_start_s + window_s).
        seizure_spans: Sorted sequence of (event_id, onset_s, offset_s).
        preictal_horizon_s: Outer preictal horizon H in seconds (TTS <= H is labeled positive).
        sph_s: Seizure Prediction Horizon in seconds (0 <= TTS < sph_s is SPH dead-zone).
        post_ictal_s: Postictal exclusion duration in seconds after offset.
        label_smooth: Continuous urgency smoothing factor matching pipeline_3e_v17 Module 3.
        per_event_horizon_map: Optional per-event horizon override (e.g. for train-only SOP comparisons).

    Returns:
        (label, label_class, tts, event_id, is_early_warning_eligible)
    """
    # 1. Ictal overlap check (exact Module 3 semantics: onset <= t < offset OR t <= onset < we).
    for ev_id, onset_s, offset_s in seizure_spans:
        if (onset_s <= window_start_s < offset_s) or (window_start_s <= onset_s < window_end_s):
            return LABEL_EXCLUDED_VALUE, LabelClass.ICTAL.value, math.nan, ev_id, False

    # 2. Postictal exclusion check (takes strict precedence over any subsequent seizure's preictal span).
    for ev_id, _onset_s, offset_s in seizure_spans:
        if offset_s <= window_start_s < (offset_s + post_ictal_s):
            return LABEL_EXCLUDED_VALUE, LabelClass.POSTICTAL.value, math.nan, ev_id, False

    # 3. Nearest upcoming seizure with onset >= window_end_s.
    upcoming = [(ev_id, onset_s, offset_s) for (ev_id, onset_s, offset_s) in seizure_spans if onset_s >= window_end_s]
    if not upcoming:
        return 0.0, LabelClass.INTERICTAL.value, math.nan, None, False

    next_ev_id, next_onset_s, _ = upcoming[0]
    tts = float(next_onset_s - window_end_s)
    horizon = (
        float(per_event_horizon_map.get(next_ev_id, preictal_horizon_s))
        if per_event_horizon_map is not None
        else float(preictal_horizon_s)
    )

    if tts <= horizon:
        raw_score = 1.0 - (tts / horizon)
        label = float(raw_score * (1.0 - label_smooth) + label_smooth * 0.5)
        if tts < sph_s:
            return label, LabelClass.SPH.value, tts, next_ev_id, False
        return label, LabelClass.PREICTAL.value, tts, next_ev_id, True

    return 0.0, LabelClass.INTERICTAL.value, tts, None, False


def index_windows(
    timeline: PatientTimeline,
    *,
    channel_mapping_id: str,
    config: LabelingConfig,
    per_event_horizon_map: Mapping[str, float] | None = None,
) -> list[WindowIndexRecord]:
    """Generate sliding window metadata strictly within each EDF under Protocol A0 or A1.

    Windows NEVER cross EDF file boundaries or recording gaps.
    """
    config.validate()
    protocol = config.protocol if isinstance(config.protocol, ProtocolId) else ProtocolId(config.protocol)

    # Pre-build sorted seizure lists for A0 (per record, file-local) and A1 (global patient timeline).
    a0_spans_by_record: dict[str, list[tuple[str, float, float]]] = {}
    a1_spans: list[tuple[str, float, float]] = []
    for ev in sorted(timeline.seizure_events, key=lambda e: (e.patient_onset_s or 0.0, e.file_onset_s)):
        a0_spans_by_record.setdefault(ev.record_id, []).append((ev.event_id, ev.file_onset_s, ev.file_offset_s))
        if ev.patient_onset_s is None or ev.patient_offset_s is None:
            raise ValueError(f"SeizureEvent '{ev.event_id}' lacks patient timeline coordinates.")
        a1_spans.append((ev.event_id, ev.patient_onset_s, ev.patient_offset_s))

    windows: list[WindowIndexRecord] = []
    for rec in timeline.records:
        sf = float(rec.sampling_rate_hz)
        win_samples = int(round(config.window_s * sf))
        step_samples = int(round(config.step_s * sf))
        if win_samples <= 0 or step_samples <= 0:
            raise ValueError(f"Non-positive sample window/step for record '{rec.record_id}'.")
        if rec.n_samples < win_samples:
            continue

        file_spans = sorted(a0_spans_by_record.get(rec.record_id, []), key=lambda x: x[1])
        win_idx = 0
        for start_sample in range(0, rec.n_samples - win_samples + 1, step_samples):
            end_sample = start_sample + win_samples
            file_start_s = float(start_sample) / sf
            file_end_s = float(end_sample) / sf
            pat_start_s = float(rec.patient_start_s + file_start_s)
            pat_end_s = float(rec.patient_start_s + file_end_s)

            if protocol == ProtocolId.A0_FILE_LOCAL:
                label, label_class, tts, event_id, ew_ok = classify_window_interval(
                    file_start_s,
                    file_end_s,
                    file_spans,
                    preictal_horizon_s=config.preictal_horizon_s,
                    sph_s=config.sph_s,
                    post_ictal_s=config.post_ictal_s,
                    label_smooth=config.label_smooth,
                    per_event_horizon_map=per_event_horizon_map,
                )
            else:
                label, label_class, tts, event_id, ew_ok = classify_window_interval(
                    pat_start_s,
                    pat_end_s,
                    a1_spans,
                    preictal_horizon_s=config.preictal_horizon_s,
                    sph_s=config.sph_s,
                    post_ictal_s=config.post_ictal_s,
                    label_smooth=config.label_smooth,
                    per_event_horizon_map=per_event_horizon_map,
                )

            win_rec = WindowIndexRecord(
                patient_id=timeline.patient_id,
                record_id=rec.record_id,
                segment_id=rec.segment_id,
                event_id=event_id,
                window_id=f"{rec.record_id}_win_{win_idx:06d}",
                window_start_sample=start_sample,
                window_end_sample=end_sample,
                patient_start_time=pat_start_s,
                patient_end_time=pat_end_s,
                sampling_rate=sf,
                channel_mapping_id=channel_mapping_id,
                label=label,
                label_class=label_class,
                tts=tts,
                preprocessing_id=config.preprocessing_id,
                feature_schema_version=config.feature_schema_version,
                file_start_time=file_start_s,
                file_end_time=file_end_s,
                protocol_id=protocol.value,
                is_early_warning_eligible=ew_ok,
            )
            windows.append(win_rec)
            win_idx += 1

    return windows


@dataclass(frozen=True)
class SeizureCoverageSummary:
    """Exact preictal availability, gap breakdown, and window counts for one (event, SOP, protocol)."""

    patient_id: str
    event_id: str
    record_id: str
    filename: str
    protocol_id: str
    sop_s: float
    sph_s: float
    effective_early_warning_span_s: float
    file_onset_s: float
    file_offset_s: float
    seizure_duration_s: float
    patient_onset_s: float
    patient_offset_s: float
    in_file_total_pre_onset_s: float
    in_file_preictal_s: float
    prior_file_preictal_s: float
    total_recorded_preictal_s: float
    missing_gap_in_sop_s: float
    before_recording_start_s: float
    preceding_file_gap_s: float | None
    inter_seizure_interval_s: float | None
    prior_postictal_overlap_s: float
    prior_ictal_overlap_s: float
    n_valid_preictal_and_sph_windows: int
    n_preictal_early_warning_windows: int
    n_sph_windows: int
    ideal_preictal_and_sph_windows: int
    ideal_early_warning_windows: int
    recorded_coverage_fraction: float
    early_warning_window_coverage_fraction: float
    n_contributing_prior_files: int
    contributing_record_ids: tuple[str, ...]
    contributing_filenames: tuple[str, ...]

    def to_dict(self, *, for_csv: bool = False) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "event_id": self.event_id,
            "record_id": self.record_id,
            "filename": self.filename,
            "protocol_id": self.protocol_id,
            "sop_s": self.sop_s,
            "sph_s": self.sph_s,
            "effective_early_warning_span_s": self.effective_early_warning_span_s,
            "file_onset_s": self.file_onset_s,
            "file_offset_s": self.file_offset_s,
            "seizure_duration_s": self.seizure_duration_s,
            "patient_onset_s": self.patient_onset_s,
            "patient_offset_s": self.patient_offset_s,
            "in_file_total_pre_onset_s": self.in_file_total_pre_onset_s,
            "in_file_preictal_s": self.in_file_preictal_s,
            "prior_file_preictal_s": self.prior_file_preictal_s,
            "total_recorded_preictal_s": self.total_recorded_preictal_s,
            "missing_gap_in_sop_s": self.missing_gap_in_sop_s,
            "before_recording_start_s": self.before_recording_start_s,
            "preceding_file_gap_s": "" if (for_csv and self.preceding_file_gap_s is None) else self.preceding_file_gap_s,
            "inter_seizure_interval_s": (
                "" if (for_csv and self.inter_seizure_interval_s is None) else self.inter_seizure_interval_s
            ),
            "prior_postictal_overlap_s": self.prior_postictal_overlap_s,
            "prior_ictal_overlap_s": self.prior_ictal_overlap_s,
            "n_valid_preictal_and_sph_windows": self.n_valid_preictal_and_sph_windows,
            "n_preictal_early_warning_windows": self.n_preictal_early_warning_windows,
            "n_sph_windows": self.n_sph_windows,
            "ideal_preictal_and_sph_windows": self.ideal_preictal_and_sph_windows,
            "ideal_early_warning_windows": self.ideal_early_warning_windows,
            "recorded_coverage_fraction": round(self.recorded_coverage_fraction, 6),
            "early_warning_window_coverage_fraction": round(self.early_warning_window_coverage_fraction, 6),
            "n_contributing_prior_files": self.n_contributing_prior_files,
            "contributing_record_ids": (
                "|".join(self.contributing_record_ids) if for_csv else list(self.contributing_record_ids)
            ),
            "contributing_filenames": (
                "|".join(self.contributing_filenames) if for_csv else list(self.contributing_filenames)
            ),
        }


def _interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def analyze_seizure_coverage(
    timeline: PatientTimeline,
    *,
    candidate_sops_s: Sequence[float] = (600.0, 900.0, 1200.0, 1800.0, 2400.0, 3000.0),
    window_s: float = 10.0,
    step_s: float = 5.0,
    sph_s: float = 60.0,
    post_ictal_s: float = 120.0,
    label_smooth: float = 0.03,
    protocols: Sequence[ProtocolId] = (ProtocolId.A0_FILE_LOCAL, ProtocolId.A1_TIMELINE_CROSS_FILE),
    channel_mapping_id: str = "coverage_audit",
) -> list[SeizureCoverageSummary]:
    """Compute exact preictal coverage, recording-gap loss, and window counts across all (event, SOP, protocol)."""
    rec_by_id = timeline.record_map()
    events_sorted = sorted(timeline.seizure_events, key=lambda e: (e.patient_onset_s or 0.0, e.file_onset_s))
    timeline_origin = timeline.records[0].patient_start_s if timeline.records else 0.0

    summaries: list[SeizureCoverageSummary] = []

    for protocol in protocols:
        proto_enum = protocol if isinstance(protocol, ProtocolId) else ProtocolId(protocol)
        for sop_s in candidate_sops_s:
            cfg = LabelingConfig(
                window_s=window_s,
                step_s=step_s,
                preictal_horizon_s=float(sop_s),
                sph_s=sph_s,
                post_ictal_s=post_ictal_s,
                label_smooth=label_smooth,
                protocol=proto_enum,
            )
            windows = index_windows(timeline, channel_mapping_id=channel_mapping_id, config=cfg)
            wins_by_event: dict[str, list[WindowIndexRecord]] = {}
            for w in windows:
                if w.event_id is not None and w.label_class in {LabelClass.PREICTAL.value, LabelClass.SPH.value}:
                    wins_by_event.setdefault(w.event_id, []).append(w)

            # Ideal continuous-recording window counts for an unbroken span of length sop_s (with window_s before onset).
            ideal_total_wins = max(0, int(math.floor(sop_s / step_s)) + 1)
            ideal_ew_wins = max(0, int(math.floor((sop_s - sph_s) / step_s)) + 1) if sop_s >= sph_s else 0

            for idx, ev in enumerate(events_sorted):
                assert ev.patient_onset_s is not None and ev.patient_offset_s is not None
                home_rec = rec_by_id[ev.record_id]
                win_lo = ev.patient_onset_s - float(sop_s)
                win_hi = ev.patient_onset_s

                in_file_pre = _interval_overlap(home_rec.patient_start_s, home_rec.patient_end_s, win_lo, win_hi)
                prior_pre = 0.0
                if proto_enum == ProtocolId.A1_TIMELINE_CROSS_FILE:
                    for other_rec in timeline.records:
                        if other_rec.record_id == home_rec.record_id:
                            continue
                        if other_rec.patient_start_s >= win_hi:
                            continue
                        prior_pre += _interval_overlap(
                            other_rec.patient_start_s, other_rec.patient_end_s, win_lo, win_hi
                        )

                total_rec_pre = in_file_pre + prior_pre
                before_start = max(0.0, timeline_origin - win_lo) if proto_enum == ProtocolId.A1_TIMELINE_CROSS_FILE else max(0.0, home_rec.patient_start_s - win_lo)
                if proto_enum == ProtocolId.A1_TIMELINE_CROSS_FILE:
                    missing_gap = max(0.0, float(sop_s) - total_rec_pre - before_start)
                else:
                    missing_gap = 0.0

                isi: float | None = None
                if idx > 0:
                    prev_ev = events_sorted[idx - 1]
                    assert prev_ev.patient_offset_s is not None
                    isi = float(ev.patient_onset_s - prev_ev.patient_offset_s)

                prior_post_ov = 0.0
                prior_ictal_ov = 0.0
                for prev_ev in events_sorted[:idx]:
                    assert prev_ev.patient_onset_s is not None and prev_ev.patient_offset_s is not None
                    if proto_enum == ProtocolId.A0_FILE_LOCAL and prev_ev.record_id != ev.record_id:
                        continue
                    prior_ictal_ov += _interval_overlap(prev_ev.patient_onset_s, prev_ev.patient_offset_s, win_lo, win_hi)
                    prior_post_ov += _interval_overlap(
                        prev_ev.patient_offset_s,
                        prev_ev.patient_offset_s + post_ictal_s,
                        win_lo,
                        win_hi,
                    )

                ev_wins = wins_by_event.get(ev.event_id, [])
                n_sph = sum(1 for w in ev_wins if w.label_class == LabelClass.SPH.value)
                n_ew = sum(1 for w in ev_wins if w.label_class == LabelClass.PREICTAL.value)
                n_valid = n_sph + n_ew

                contrib_rec_ids_ordered: list[str] = []
                for w in ev_wins:
                    if w.record_id not in contrib_rec_ids_ordered:
                        contrib_rec_ids_ordered.append(w.record_id)
                if ev.record_id not in contrib_rec_ids_ordered:
                    contrib_rec_ids_ordered.append(ev.record_id)
                contrib_filenames = [rec_by_id[rid].filename for rid in contrib_rec_ids_ordered]
                n_prior_files = sum(1 for rid in contrib_rec_ids_ordered if rid != ev.record_id)

                summaries.append(
                    SeizureCoverageSummary(
                        patient_id=timeline.patient_id,
                        event_id=ev.event_id,
                        record_id=ev.record_id,
                        filename=ev.filename,
                        protocol_id=proto_enum.value,
                        sop_s=float(sop_s),
                        sph_s=float(sph_s),
                        effective_early_warning_span_s=float(sop_s - sph_s),
                        file_onset_s=ev.file_onset_s,
                        file_offset_s=ev.file_offset_s,
                        seizure_duration_s=ev.duration_s,
                        patient_onset_s=ev.patient_onset_s,
                        patient_offset_s=ev.patient_offset_s,
                        in_file_total_pre_onset_s=ev.file_onset_s,
                        in_file_preictal_s=in_file_pre,
                        prior_file_preictal_s=prior_pre,
                        total_recorded_preictal_s=total_rec_pre,
                        missing_gap_in_sop_s=missing_gap,
                        before_recording_start_s=before_start,
                        preceding_file_gap_s=home_rec.gap_from_previous_s,
                        inter_seizure_interval_s=isi,
                        prior_postictal_overlap_s=prior_post_ov,
                        prior_ictal_overlap_s=prior_ictal_ov,
                        n_valid_preictal_and_sph_windows=n_valid,
                        n_preictal_early_warning_windows=n_ew,
                        n_sph_windows=n_sph,
                        ideal_preictal_and_sph_windows=ideal_total_wins,
                        ideal_early_warning_windows=ideal_ew_wins,
                        recorded_coverage_fraction=(total_rec_pre / float(sop_s)) if sop_s > 0 else 0.0,
                        early_warning_window_coverage_fraction=(
                            n_ew / float(ideal_ew_wins) if ideal_ew_wins > 0 else 0.0
                        ),
                        n_contributing_prior_files=n_prior_files,
                        contributing_record_ids=tuple(contrib_rec_ids_ordered),
                        contributing_filenames=tuple(contrib_filenames),
                    )
                )

    return summaries
