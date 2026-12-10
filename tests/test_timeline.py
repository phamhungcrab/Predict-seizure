"""Unit tests for patient-level timeline reconstruction, midnight rollover, gaps, overlaps, and SOP coverage."""

from __future__ import annotations

from pathlib import Path

from src.data.annotations import parse_summary_file
from src.data.discovery import assign_canonical_record_ids
from src.data.schema import ProtocolId, RecordMetadata, SeizureEvent
from src.data.timeline import LabelingConfig, analyze_seizure_coverage, build_patient_timeline, index_windows

REPO_ROOT = Path(__file__).resolve().parents[1]
CHB01_SUMMARY = REPO_ROOT / "EEG dataset" / "chb01" / "chb01-summary.txt"


def _summary_to_records_and_events(summary_path: Path) -> tuple[list[RecordMetadata], list[SeizureEvent]]:
    doc = parse_summary_file(summary_path)
    rec_ids = assign_canonical_record_ids(doc.patient_id, [f.filename for f in doc.files])
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    evt_idx = 0
    for f in doc.files:
        sf = f.sampling_rate_hz or 256.0
        dur = f.duration_s or 0.0
        rid = rec_ids[f.filename]
        records.append(
            RecordMetadata(
                record_id=rid,
                patient_id=doc.patient_id,
                filename=f.filename,
                relative_path=f.filename,
                byte_size=0,
                sha256="",
                edf_start_date="",
                edf_start_time="",
                summary_start_time=f.start_time_hms,
                summary_end_time=f.end_time_hms,
                n_records=int(round(dur)),
                record_duration_s=1.0,
                edf_duration_s=dur,
                summary_duration_s=dur,
                duration_mismatch_s=0.0,
                sampling_rate_hz=sf,
                n_samples=int(round(dur * sf)),
                n_raw_channels=len(f.channels),
                raw_channel_names=f.channels,
                n_seizures=len(f.seizures),
                has_seizure_file=False,
                integrity_ok=True,
            )
        )
        for sz in f.seizures:
            evt_idx += 1
            events.append(
                SeizureEvent(
                    event_id=f"{doc.patient_id}_evt_{evt_idx:02d}",
                    patient_id=doc.patient_id,
                    record_id=rid,
                    filename=f.filename,
                    seizure_index_in_file=sz.seizure_index_in_file,
                    file_onset_s=sz.start_s,
                    file_offset_s=sz.end_s,
                )
            )
    return records, events


def test_real_chb01_timeline_midnight_rollovers_and_gaps() -> None:
    records, events = _summary_to_records_and_events(CHB01_SUMMARY)
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)

    assert len(timeline.records) == 42
    assert len(timeline.seizure_events) == 7
    assert timeline.n_overlaps == 0

    fmap = timeline.filename_map()
    # First midnight rollover: chb01_13 (23:44:29..24:44:29) -> chb01_14 (00:44:37..01:44:37) = 8s gap.
    assert fmap["chb01_14.edf"].gap_from_previous_s == 8.0
    assert fmap["chb01_14.edf"].segment_id == fmap["chb01_13.edf"].segment_id

    # Critical chb01_20 -> chb01_21 243s gap!
    assert fmap["chb01_20.edf"].duration_s == 2663.0
    assert fmap["chb01_21.edf"].gap_from_previous_s == 243.0
    assert fmap["chb01_21.edf"].segment_id != fmap["chb01_20.edf"].segment_id

    # Large gaps split segments: chb01_27->29 (47s), chb01_34->36 (10197s), chb01_43->46 (7222s).
    assert fmap["chb01_29.edf"].gap_from_previous_s == 47.0
    assert fmap["chb01_29.edf"].segment_id != fmap["chb01_27.edf"].segment_id
    assert fmap["chb01_36.edf"].gap_from_previous_s == 10197.0
    assert fmap["chb01_36.edf"].segment_id != fmap["chb01_34.edf"].segment_id

    # Second midnight rollover: chb01_37 (23:14:46..24:14:46) -> chb01_38 (00:14:53..01:14:53) = 7s gap.
    assert fmap["chb01_38.edf"].gap_from_previous_s == 7.0
    assert fmap["chb01_38.edf"].segment_id == fmap["chb01_37.edf"].segment_id

    # Final large gap: chb01_43 (end 6:15:29) -> chb01_46 (start 8:15:51) = 7222s.
    assert fmap["chb01_46.edf"].gap_from_previous_s == 7222.0
    assert fmap["chb01_46.edf"].segment_id != fmap["chb01_43.edf"].segment_id

    # Total recorded duration of all 42 chb01 files:
    # 39 full 3600s files + chb01_20 (2663s) + chb01_26 (2325s) + chb01_27 (600s) = 145988s.
    assert timeline.total_recorded_s == 145988.0


def test_chb01_20_21_exact_1800s_preictal_anatomy_and_6_sops() -> None:
    records, events = _summary_to_records_and_events(CHB01_SUMMARY)
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    cov = analyze_seizure_coverage(
        timeline,
        candidate_sops_s=(600.0, 900.0, 1200.0, 1800.0, 2400.0, 3000.0),
        window_s=10.0,
        step_s=5.0,
        sph_s=60.0,
        post_ictal_s=120.0,
    )
    assert len(cov) == 7 * 6 * 2

    # Check chb01_21 (chb01_evt_06) at SOP=1800s under A1: 1230s (chb01_20) + 243s (gap) + 327s (chb01_21) = 1800s!
    evt6_a1_1800 = next(c for c in cov if c.filename == "chb01_21.edf" and c.protocol_id == "A1" and c.sop_s == 1800.0)
    assert evt6_a1_1800.in_file_preictal_s == 327.0
    assert evt6_a1_1800.missing_gap_in_sop_s == 243.0
    assert evt6_a1_1800.prior_file_preictal_s == 1230.0
    assert evt6_a1_1800.in_file_preictal_s + evt6_a1_1800.missing_gap_in_sop_s + evt6_a1_1800.prior_file_preictal_s == 1800.0
    assert evt6_a1_1800.contributing_filenames == ("chb01_20.edf", "chb01_21.edf")

    # Under A0 (file-local), chb01_21 only gets 327s of in-file preictal history and 0 prior files!
    evt6_a0_1800 = next(c for c in cov if c.filename == "chb01_21.edf" and c.protocol_id == "A0" and c.sop_s == 1800.0)
    assert evt6_a0_1800.in_file_preictal_s == 327.0
    assert evt6_a0_1800.prior_file_preictal_s == 0.0
    assert evt6_a0_1800.contributing_filenames == ("chb01_21.edf",)


def test_synthetic_25h_rollover_overlap_and_zero_cross_boundary_windows() -> None:
    r1 = RecordMetadata(
        record_id="chb99_rec_001",
        patient_id="chb99",
        filename="chb99_01.edf",
        relative_path="chb99_01.edf",
        byte_size=100,
        sha256="0" * 64,
        edf_start_date="",
        edf_start_time="",
        summary_start_time="23:50:00",
        summary_end_time="25:00:00",
        n_records=4200,
        record_duration_s=1.0,
        edf_duration_s=4200.0,
        summary_duration_s=4200.0,
        sampling_rate_hz=256.0,
        n_samples=4200 * 256,
        n_raw_channels=4,
        raw_channel_names=("A", "B", "C", "D"),
        n_seizures=0,
        has_seizure_file=False,
        integrity_ok=True,
    )
    # File 2 starts at 00:59:30 -> 30s overlap with File 1 ending at 25:00:00 (= day1 01:00:00)!
    r2 = RecordMetadata(
        record_id="chb99_rec_002",
        patient_id="chb99",
        filename="chb99_02.edf",
        relative_path="chb99_02.edf",
        byte_size=100,
        sha256="1" * 64,
        edf_start_date="",
        edf_start_time="",
        summary_start_time="00:59:30",
        summary_end_time="01:19:30",
        n_records=1200,
        record_duration_s=1.0,
        edf_duration_s=1200.0,
        summary_duration_s=1200.0,
        sampling_rate_hz=256.0,
        n_samples=1200 * 256,
        n_raw_channels=4,
        raw_channel_names=("A", "B", "C", "D"),
        n_seizures=0,
        has_seizure_file=False,
        integrity_ok=True,
    )
    # File 3 starts at 01:25:00 -> 330s gap after File 2 ends at 01:19:30.
    r3 = RecordMetadata(
        record_id="chb99_rec_003",
        patient_id="chb99",
        filename="chb99_03.edf",
        relative_path="chb99_03.edf",
        byte_size=100,
        sha256="2" * 64,
        edf_start_date="",
        edf_start_time="",
        summary_start_time="01:25:00",
        summary_end_time="01:35:00",
        n_records=600,
        record_duration_s=1.0,
        edf_duration_s=600.0,
        summary_duration_s=600.0,
        sampling_rate_hz=256.0,
        n_samples=600 * 256,
        n_raw_channels=4,
        raw_channel_names=("A", "B", "C", "D"),
        n_seizures=1,
        has_seizure_file=False,
        integrity_ok=True,
    )
    ev = SeizureEvent(
        event_id="chb99_evt_01",
        patient_id="chb99",
        record_id="chb99_rec_003",
        filename="chb99_03.edf",
        seizure_index_in_file=1,
        file_onset_s=100.0,
        file_offset_s=140.0,
    )

    tl = build_patient_timeline([r1, r2, r3], [ev], gap_tolerance_s=30.0)
    assert tl.n_overlaps == 1
    assert tl.records[1].overlaps_previous is True
    assert tl.records[1].overlap_s == 30.0
    assert tl.records[1].gap_from_previous_s == -30.0
    assert tl.records[2].gap_from_previous_s == 330.0
    assert tl.n_segments == 3  # Overlap splits seg 1->2, 330s gap splits seg 2->3.

    # Verify zero windows ever cross any EDF boundary or gap.
    wins = index_windows(
        tl,
        channel_mapping_id="chb99_4ch",
        config=LabelingConfig(window_s=10.0, step_s=5.0, preictal_horizon_s=600.0, protocol=ProtocolId.A1_TIMELINE_CROSS_FILE),
    )
    rmap = tl.record_map()
    for w in wins:
        rec = rmap[w.record_id]
        assert 0 <= w.window_start_sample < w.window_end_sample <= rec.n_samples
        assert rec.patient_start_s <= w.patient_start_time < w.patient_end_time <= rec.patient_end_s
