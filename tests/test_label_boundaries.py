"""Hand-calculable unit tests covering all 11 labeling boundary cases under Protocol A0 and A1."""

from __future__ import annotations

import math

import pytest

from src.data.schema import LABEL_EXCLUDED_VALUE, LabelClass, ProtocolId, RecordMetadata, SeizureEvent
from src.data.timeline import (
    LabelingConfig,
    build_patient_timeline,
    classify_window_interval,
    index_windows,
)


def _reference_v17_urgency(tts: float, sop: float, eps: float = 0.03) -> float:
    raw = 1.0 - tts / sop
    return raw * (1.0 - eps) + eps * 0.5


def test_all_9_core_interval_boundary_cases() -> None:
    """Exact hand-calculated checks for boundary cases 1 through 9."""
    # Seizure 1: [2000, 2040], Seizure 2 (clustered): [2400, 2450]
    spans = [("evt_01", 2000.0, 2040.0), ("evt_02", 2400.0, 2450.0)]
    sop = 1800.0
    sph = 60.0
    post = 120.0
    eps = 0.03

    # Case 1: Window ending EXACTLY at seizure onset [1990, 2000] -> NOT ictal, tts == 0.0 -> SPH!
    lbl, lcls, tts, eid, ew = classify_window_interval(
        1990.0, 2000.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lcls == LabelClass.SPH.value
    assert tts == 0.0
    assert eid == "evt_01"
    assert ew is False
    assert lbl == pytest.approx(_reference_v17_urgency(0.0, sop, eps))

    # Case 2: Window containing seizure onset [1995, 2005] -> ictal (-1.0)
    lbl, lcls, tts, eid, ew = classify_window_interval(
        1995.0, 2005.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lbl == LABEL_EXCLUDED_VALUE
    assert lcls == LabelClass.ICTAL.value
    assert math.isnan(tts)
    assert eid == "evt_01"
    assert ew is False

    # Case 3: Window wholly inside ictal period [2010, 2020] -> ictal (-1.0)
    lbl, lcls, tts, eid, ew = classify_window_interval(
        2010.0, 2020.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lbl == LABEL_EXCLUDED_VALUE
    assert lcls == LabelClass.ICTAL.value
    assert math.isnan(tts)
    assert eid == "evt_01"

    # Case 4: Window containing seizure offset [2035, 2045] -> ictal (-1.0)
    lbl, lcls, tts, eid, ew = classify_window_interval(
        2035.0, 2045.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lbl == LABEL_EXCLUDED_VALUE
    assert lcls == LabelClass.ICTAL.value
    assert math.isnan(tts)
    assert eid == "evt_01"

    # Case 5: Postictal boundaries [2040, 2050] & [2155, 2165] -> postictal; [2160, 2170] -> past postictal!
    lbl, lcls, tts, eid, _ = classify_window_interval(
        2040.0, 2050.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lbl == LABEL_EXCLUDED_VALUE and lcls == LabelClass.POSTICTAL.value and eid == "evt_01"

    lbl, lcls, tts, eid, _ = classify_window_interval(
        2155.0, 2165.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lbl == LABEL_EXCLUDED_VALUE and lcls == LabelClass.POSTICTAL.value and eid == "evt_01"

    # Case 6: SPH boundary: tts == 55s ([1935, 1945]) -> sph; tts == 60s ([1930, 1940]) -> preictal!
    lbl_sph, cls_sph, tts_sph, eid_sph, ew_sph = classify_window_interval(
        1935.0, 1945.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert cls_sph == LabelClass.SPH.value and tts_sph == 55.0 and eid_sph == "evt_01" and ew_sph is False
    assert lbl_sph == pytest.approx(_reference_v17_urgency(55.0, sop, eps))

    lbl_pre, cls_pre, tts_pre, eid_pre, ew_pre = classify_window_interval(
        1930.0, 1940.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert cls_pre == LabelClass.PREICTAL.value and tts_pre == 60.0 and eid_pre == "evt_01" and ew_pre is True
    assert lbl_pre == pytest.approx(_reference_v17_urgency(60.0, sop, eps))

    # Case 7: Preictal outer SOP boundary: tts == 1800s ([190, 200]) -> preictal; tts == 1805s ([185, 195]) -> interictal!
    lbl_in, cls_in, tts_in, eid_in, ew_in = classify_window_interval(
        190.0, 200.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert cls_in == LabelClass.PREICTAL.value and tts_in == 1800.0 and eid_in == "evt_01" and ew_in is True
    assert lbl_in == pytest.approx(0.5 * eps)

    lbl_out, cls_out, tts_out, eid_out, ew_out = classify_window_interval(
        185.0, 195.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lbl_out == 0.0 and cls_out == LabelClass.INTERICTAL.value
    assert tts_out == 1805.0 and eid_out is None and ew_out is False

    # Case 8: No future seizure (after Seizure 2 postictal [2570, 2580]) -> interictal, event_id=None, tts=NaN!
    lbl_nf, cls_nf, tts_nf, eid_nf, ew_nf = classify_window_interval(
        2570.0, 2580.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lbl_nf == 0.0 and cls_nf == LabelClass.INTERICTAL.value
    assert math.isnan(tts_nf) and eid_nf is None and ew_nf is False

    # Case 9: Clustered seizures — [2100, 2110] lies inside evt_01 postictal [2040, 2160) AND within evt_02 SOP!
    # Postictal MUST take precedence over evt_02 preictal.
    lbl_cl, cls_cl, tts_cl, eid_cl, ew_cl = classify_window_interval(
        2100.0, 2110.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert lbl_cl == LABEL_EXCLUDED_VALUE and cls_cl == LabelClass.POSTICTAL.value and eid_cl == "evt_01"
    # Immediately after evt_01 postictal ends ([2160, 2170]), window belongs to evt_02 preictal with tts = 2400 - 2170 = 230s!
    lbl_cl2, cls_cl2, tts_cl2, eid_cl2, ew_cl2 = classify_window_interval(
        2160.0, 2170.0, spans, preictal_horizon_s=sop, sph_s=sph, post_ictal_s=post, label_smooth=eps
    )
    assert cls_cl2 == LabelClass.PREICTAL.value and eid_cl2 == "evt_02" and tts_cl2 == 230.0 and ew_cl2 is True
    assert lbl_cl2 == pytest.approx(_reference_v17_urgency(230.0, sop, eps))


def test_cases_10_and_11_recording_gap_and_chb01_20_21_exact_anatomy() -> None:
    """Boundary Cases 10 & 11: Recording gap (243s) + seizure near file start (chb01_21 @ 327s)."""
    rec20 = RecordMetadata(
        record_id="chb01_rec_020",
        patient_id="chb01",
        filename="chb01_20.edf",
        relative_path="chb01_20.edf",
        byte_size=100,
        sha256="0" * 64,
        edf_start_date="",
        edf_start_time="",
        summary_start_time="06:45:20",
        summary_end_time="07:29:43",
        n_records=2663,
        record_duration_s=1.0,
        edf_duration_s=2663.0,
        summary_duration_s=2663.0,
        sampling_rate_hz=256.0,
        n_samples=2663 * 256,
        n_raw_channels=23,
        raw_channel_names=tuple(f"CH{i}" for i in range(23)),
        n_seizures=0,
        has_seizure_file=False,
        integrity_ok=True,
    )
    rec21 = RecordMetadata(
        record_id="chb01_rec_021",
        patient_id="chb01",
        filename="chb01_21.edf",
        relative_path="chb01_21.edf",
        byte_size=100,
        sha256="1" * 64,
        edf_start_date="",
        edf_start_time="",
        summary_start_time="07:33:46",
        summary_end_time="08:33:46",
        n_records=3600,
        record_duration_s=1.0,
        edf_duration_s=3600.0,
        summary_duration_s=3600.0,
        sampling_rate_hz=256.0,
        n_samples=3600 * 256,
        n_raw_channels=23,
        raw_channel_names=tuple(f"CH{i}" for i in range(23)),
        n_seizures=1,
        has_seizure_file=True,
        integrity_ok=True,
    )
    ev = SeizureEvent(
        event_id="chb01_evt_01",
        patient_id="chb01",
        record_id="chb01_rec_021",
        filename="chb01_21.edf",
        seizure_index_in_file=1,
        file_onset_s=327.0,
        file_offset_s=420.0,
    )
    tl = build_patient_timeline([rec20, rec21], [ev], gap_tolerance_s=30.0)
    assert tl.records[1].gap_from_previous_s == 243.0
    # Patient onset = 2663 + 243 + 327 = 3233s!
    assert tl.seizure_events[0].patient_onset_s == 3233.0
    assert tl.seizure_events[0].patient_offset_s == 3326.0

    # --- Protocol A0 (file-local): chb01_20 has ZERO preictal windows; chb01_21 has exact hand-calculated count ---
    wins_a0 = index_windows(
        tl,
        channel_mapping_id="chb01_22ch",
        config=LabelingConfig(
            window_s=10.0,
            step_s=5.0,
            preictal_horizon_s=1800.0,
            sph_s=60.0,
            post_ictal_s=120.0,
            label_smooth=0.03,
            protocol=ProtocolId.A0_FILE_LOCAL,
        ),
    )
    w20_a0 = [w for w in wins_a0 if w.record_id == "chb01_rec_020"]
    w21_a0 = [w for w in wins_a0 if w.record_id == "chb01_rec_021"]

    # chb01_20 has no local seizure -> ALL windows interictal with tts=NaN and event_id=None.
    assert all(w.label == 0.0 and w.label_class == LabelClass.INTERICTAL.value and math.isnan(w.tts) for w in w20_a0)

    # Hand calculation for chb01_21 (onset = 327s, window_s = 10s, step_s = 5s):
    # Window start t in {0, 5, ..., 315} -> we = t + 10 in {10, 15, ..., 325} <= 327.
    # Total preictal + SPH windows in chb01_21 = (315 / 5) + 1 = 64 windows!
    # SPH (0 <= tts < 60): tts = 327 - we < 60 => we > 267 => we in {270, 275, ..., 325} => 12 windows!
    # Early-warning preictal (60 <= tts <= 1800): we in {10, 15, ..., 265} => 52 windows!
    w21_pos_a0 = [w for w in w21_a0 if w.label > 0.0]
    w21_sph_a0 = [w for w in w21_a0 if w.label_class == LabelClass.SPH.value]
    w21_pre_a0 = [w for w in w21_a0 if w.label_class == LabelClass.PREICTAL.value]
    assert len(w21_pos_a0) == 64
    assert len(w21_sph_a0) == 12
    assert len(w21_pre_a0) == 52
    # Window [320, 330] contains onset 327 -> ictal!
    w_onset = next(w for w in w21_a0 if w.file_start_time == 320.0)
    assert w_onset.label_class == LabelClass.ICTAL.value and w_onset.label == -1.0

    # --- Protocol A1 (timeline cross-file): chb01_20 recovers tail preictal windows across the 243s gap! ---
    wins_a1 = index_windows(
        tl,
        channel_mapping_id="chb01_22ch",
        config=LabelingConfig(
            window_s=10.0,
            step_s=5.0,
            preictal_horizon_s=1800.0,
            sph_s=60.0,
            post_ictal_s=120.0,
            label_smooth=0.03,
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
        ),
    )
    w20_a1 = [w for w in wins_a1 if w.record_id == "chb01_rec_020"]
    w21_a1 = [w for w in wins_a1 if w.record_id == "chb01_rec_021"]

    # Hand calculation for chb01_20 (dur = 2663s, patient_onset = 3233s):
    # Windows inside chb01_20 have start t in {0, 5, ..., 2650}, we = t + 10 in {10, 15, ..., 2660} <= 2663.
    # For preictal (tts <= 1800): 3233 - we <= 1800 => we >= 1433 => we in {1435, 1440, ..., 2660}.
    # Count = (2660 - 1435) / 5 + 1 = 246 preictal windows in chb01_20!
    # Last window in chb01_20 ends at 2660s -> tts = 3233 - 2660 = 573s (exact gap preserved, NO window in [2663, 2906]!).
    w20_pre_a1 = [w for w in w20_a1 if w.label_class == LabelClass.PREICTAL.value]
    assert len(w20_pre_a1) == 246
    assert w20_pre_a1[0].patient_end_time == 1435.0
    assert w20_pre_a1[0].tts == 1798.0
    assert w20_pre_a1[-1].patient_end_time == 2660.0
    assert w20_pre_a1[-1].tts == 573.0
    assert all(w.event_id == "chb01_evt_01" for w in w20_pre_a1)
    # Zero windows exist inside the 243s gap (2663s .. 2906s):
    assert not any(w.patient_end_time > 2663.0 and w.patient_start_time < 2906.0 for w in wins_a1)
    # chb01_21 keeps the exact same 64 windows (12 SPH + 52 preictal):
    assert sum(1 for w in w21_a1 if w.label > 0.0) == 64
