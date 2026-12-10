"""Unit tests for A0/A1 split manifest generation, dependency grouping, leakage rejection, and manifest I/O."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.data.manifest import (
    read_records_csv,
    read_records_json,
    read_split_manifest_json,
    read_window_index_csv,
    validate_manifest_bundle,
    write_checksums_sha256,
    write_records_csv,
    write_records_json,
    write_seizure_events_csv,
    write_split_manifest_json,
    write_timeline_csv,
    write_window_index_csv,
)
from src.data.schema import ProtocolId, RecordMetadata, SeizureEvent, SplitFoldManifest, SplitManifest, SplitRole
from src.data.splits import SplitConfig, generate_split_manifest, validate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from tests.test_timeline import CHB01_SUMMARY, _summary_to_records_and_events


def test_a0_and_a1_splits_on_real_chb01_summary_zero_leakage() -> None:
    records, events = _summary_to_records_and_events(CHB01_SUMMARY)
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)

    # --- Protocol A0 (file-local LOSO -> 7 independent folds) ---
    wins_a0 = index_windows(
        timeline,
        channel_mapping_id="chb01_22ch_256hz",
        config=LabelingConfig(protocol=ProtocolId.A0_FILE_LOCAL, preictal_horizon_s=1800.0),
    )
    split_a0 = generate_split_manifest(
        timeline,
        wins_a0,
        SplitConfig(protocol=ProtocolId.A0_FILE_LOCAL, preictal_horizon_s=1800.0, split_seed=42),
    )
    assert split_a0.n_events_total == 7
    assert split_a0.n_independent_groups == 7
    assert split_a0.n_folds == 7
    assert len(split_a0.merged_event_groups) == 0

    rep_a0 = validate_split_manifest(split_a0, wins_a0, timeline, raise_on_error=True)
    assert rep_a0.ok is True
    assert rep_a0.n_folds_checked == 7

    # --- Protocol A1 (event-dependency-grouped LOSO @ SOP=1800s -> 5 independent folds!) ---
    wins_a1 = index_windows(
        timeline,
        channel_mapping_id="chb01_22ch_256hz",
        config=LabelingConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, preictal_horizon_s=1800.0),
    )
    split_a1 = generate_split_manifest(
        timeline,
        wins_a1,
        SplitConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, preictal_horizon_s=1800.0, split_seed=42),
    )
    assert split_a1.n_events_total == 7
    # Honest merge audit:
    #   evt_01 (chb01_03) & evt_02 (chb01_04) share chb01_03.edf -> merged!
    #   evt_03 (chb01_15) & evt_04 (chb01_16) share chb01_15.edf -> merged!
    #   evt_05 binds {chb01_17, chb01_18}, evt_06 binds {chb01_20, chb01_21}, evt_07 binds {chb01_26}.
    assert split_a1.n_independent_groups == 5
    assert split_a1.n_folds == 5
    assert len(split_a1.merged_event_groups) == 2
    merged_shared = {tuple(m["shared_filenames"]) for m in split_a1.merged_event_groups}
    assert merged_shared == {("chb01_03.edf",), ("chb01_15.edf",)}

    # Verify chb01_20 and chb01_21 ALWAYS travel together in every A1 fold!
    for fold in split_a1.folds:
        role_of = {
            fname: role
            for role, entry in fold.entries.items()
            for fname in entry.filenames
        }
        assert role_of["chb01_20.edf"] == role_of["chb01_21.edf"]
        assert role_of["chb01_17.edf"] == role_of["chb01_18.edf"]
        assert role_of["chb01_03.edf"] == role_of["chb01_04.edf"]
        assert role_of["chb01_15.edf"] == role_of["chb01_16.edf"]

    rep_a1 = validate_split_manifest(split_a1, wins_a1, timeline, raise_on_error=True)
    assert rep_a1.ok is True
    assert rep_a1.n_folds_checked == 5

    # CRITICAL LEAKAGE CATCH TEST:
    # Passing naive A0 file-level splits against A1 cross-file windows MUST BE REJECTED!
    rep_cross_leak = validate_split_manifest(split_a0, wins_a1, timeline, raise_on_error=False)
    assert rep_cross_leak.ok is False
    assert any("cross_file_event_history_leakage" in err for err in rep_cross_leak.errors)


def test_split_reproducibility_and_global_rng_isolation() -> None:
    records, events = _summary_to_records_and_events(CHB01_SUMMARY)
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    wins = index_windows(
        timeline,
        channel_mapping_id="chb01_22ch_256hz",
        config=LabelingConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, preictal_horizon_s=1800.0),
    )

    np.random.seed(999)
    state_before = np.random.get_state()[1].copy()
    m1 = generate_split_manifest(timeline, wins, SplitConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, split_seed=77))
    state_after = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(state_before, state_after)

    m2 = generate_split_manifest(timeline, wins, SplitConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, split_seed=77))
    assert m1.to_dict() == m2.to_dict()

    m3 = generate_split_manifest(timeline, wins, SplitConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, split_seed=78))
    assert m1.to_dict() != m3.to_dict()


def test_split_validator_rejects_record_overlap_and_missing_record() -> None:
    # Build small generalized patient chb99 (18 channels, 512 Hz, 6 files, 4 seizures).
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    for i in range(6):
        has_sz = i in (1, 2, 4, 5)
        rid = f"chb99_rec_{i + 1:03d}"
        fname = f"chb99_{i + 1:02d}.edf"
        records.append(
            RecordMetadata(
                record_id=rid,
                patient_id="chb99",
                filename=fname,
                relative_path=fname,
                byte_size=1024,
                sha256=f"{i:064x}",
                edf_start_date="",
                edf_start_time="",
                summary_start_time=f"{10 + i:02d}:00:00",
                summary_end_time=f"{10 + i:02d}:30:00",
                n_records=1800,
                record_duration_s=1.0,
                edf_duration_s=1800.0,
                summary_duration_s=1800.0,
                sampling_rate_hz=512.0,
                n_samples=1800 * 512,
                n_raw_channels=18,
                raw_channel_names=tuple(f"E{c}" for c in range(18)),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
            )
        )
        if has_sz:
            events.append(
                SeizureEvent(
                    event_id=f"chb99_evt_{len(events) + 1:02d}",
                    patient_id="chb99",
                    record_id=rid,
                    filename=fname,
                    seizure_index_in_file=1,
                    file_onset_s=1200.0,
                    file_offset_s=1240.0,
                )
            )

    tl = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    wins = index_windows(
        tl,
        channel_mapping_id="chb99_18ch_512hz",
        config=LabelingConfig(protocol=ProtocolId.A0_FILE_LOCAL, preictal_horizon_s=600.0),
    )
    good = generate_split_manifest(
        tl, wins, SplitConfig(protocol=ProtocolId.A0_FILE_LOCAL, preictal_horizon_s=600.0, split_seed=7)
    )
    assert validate_split_manifest(good, wins, tl).ok is True

    # 1. Inject seizure-bearing record overlap between fit_train and outer_test in fold 0.
    f0 = good.folds[0]
    ev_map = tl.event_map()
    test_sz_rid = ev_map[f0.test_event_ids[0]].record_id
    test_sz_fn = tl.record_map()[test_sz_rid].filename
    corrupted_ft = replace(
        f0.entries[SplitRole.FIT_TRAIN.value],
        record_ids=(*f0.entries[SplitRole.FIT_TRAIN.value].record_ids, test_sz_rid),
        filenames=(*f0.entries[SplitRole.FIT_TRAIN.value].filenames, test_sz_fn),
    )
    bad_f0 = SplitFoldManifest(
        fold_id=f0.fold_id,
        patient_id=f0.patient_id,
        protocol_id=f0.protocol_id,
        split_seed=f0.split_seed,
        test_event_ids=f0.test_event_ids,
        calibration_event_ids=f0.calibration_event_ids,
        entries={**f0.entries, SplitRole.FIT_TRAIN.value: corrupted_ft},
    )
    bad_manifest = replace(good, folds=(bad_f0, *good.folds[1:]))
    rep_ov = validate_split_manifest(bad_manifest, wins, tl, raise_on_error=False)
    assert rep_ov.ok is False
    assert any("record_overlap" in e for e in rep_ov.errors)
    assert any("window_overlap" in e for e in rep_ov.errors)
    assert any("seizure_event_overlap" in e for e in rep_ov.errors)

    # 2. Drop a record from calibration so total coverage is incomplete.
    cal_entry = f0.entries[SplitRole.CALIBRATION.value]
    short_cal = replace(cal_entry, record_ids=cal_entry.record_ids[1:], filenames=cal_entry.filenames[1:])
    missing_f0 = SplitFoldManifest(
        fold_id=f0.fold_id,
        patient_id=f0.patient_id,
        protocol_id=f0.protocol_id,
        split_seed=f0.split_seed,
        test_event_ids=f0.test_event_ids,
        calibration_event_ids=f0.calibration_event_ids,
        entries={**f0.entries, SplitRole.CALIBRATION.value: short_cal},
    )
    missing_manifest = replace(good, folds=(missing_f0, *good.folds[1:]))
    rep_miss = validate_split_manifest(missing_manifest, wins, tl, raise_on_error=False)
    assert rep_miss.ok is False
    assert any("missing_records_from_split" in e for e in rep_miss.errors)


def test_manifest_roundtrip_and_bundle_validator(tmp_path: Path) -> None:
    records, events = _summary_to_records_and_events(CHB01_SUMMARY)
    # Assign deterministic dummy sha256 hashes for round-trip manifest test.
    recs_with_sha = [replace(r, sha256=f"{i:064x}") for i, r in enumerate(records, start=1)]
    tl = build_patient_timeline(recs_with_sha, events, gap_tolerance_s=30.0)
    wins = index_windows(
        tl,
        channel_mapping_id="chb01_22ch_256hz",
        config=LabelingConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, preictal_horizon_s=1800.0),
    )
    sp = generate_split_manifest(
        tl, wins, SplitConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, preictal_horizon_s=1800.0, split_seed=42)
    )

    rec_csv = write_records_csv(tmp_path / "records.csv", recs_with_sha)
    rec_json = write_records_json(tmp_path / "records.json", recs_with_sha)
    chk = write_checksums_sha256(tmp_path / "checksums.sha256", recs_with_sha)
    ev_csv = write_seizure_events_csv(tmp_path / "events.csv", tl.seizure_events)
    tl_csv = write_timeline_csv(tmp_path / "timeline.csv", tl)
    sp_json = write_split_manifest_json(tmp_path / "split_A1.json", sp)
    win_csv = write_window_index_csv(tmp_path / "windows_sample.csv", wins[:20])

    assert len(read_records_csv(rec_csv)) == 42
    assert len(read_records_json(rec_json)) == 42
    assert read_split_manifest_json(sp_json).to_dict() == sp.to_dict()
    assert len(read_window_index_csv(win_csv)) == 20

    bundle = validate_manifest_bundle(
        records_csv=rec_csv,
        records_json=rec_json,
        checksums_sha256=chk,
        seizure_events_csv=ev_csv,
        timeline_csv=tl_csv,
        split_manifests_json=[sp_json],
    )
    assert bundle.ok is True
    assert bundle.n_records == 42
    assert bundle.n_seizure_events == 7
