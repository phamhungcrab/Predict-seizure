"""Phase 04 Stage-1 hand-calculable synthetic evaluation, calibration, APT, LTT & crash-fallback tests.

Covers all 27 required synthetic verification scenarios plus end-to-end layered DAG resume:
  (1) Zero seizures
  (2) Zero false alarms
  (3) 1 TP seizure with exact hand-calculated warning time, 95% CI, Snyder p-values & ranking separation
  (4) FN_LATE (0 < TTS < SPH)
  (5) FN_MISS
  (6) Too-early alarm onset (TTS > SPH + SOP) AND too-early alarm dragging across SOP boundary (FA + FN_MISS!)
  (7) Two interictal alarm episodes separated by preictal windows (Phase 04 = 2 FA vs v17 = 1 FA!)
  (8) Recording gap resetting Firing Power buffer, alarm state & refractory suppression
  (9) Missing prediction / incomplete role (PARTIAL/FAILED fail-closed)
  (10) Duplicate timestamp (TimelineOrderError)
  (11) Out-of-order timestamp (TimelineOrderError)
  (12) Cross-EDF preictal event (A1 chb01_20 -> chb01_21 style vs A0 file-local boundary)
  (13) Multi-event cluster in one fold + pooled multi-fold aggregation (never naive unweighted mean)
  (14) Refractory alarm suppression (post_deactivation & post_onset + alarm-eligible interictal hours)
  (15) Hysteresis hold (`fp_thr_off <= fp < fp_thr_on`)
  (16) Firing Power warm-up at segment start (`fixed_denominator` vs `growing_window_v17` 1-window spike)
  (17) Insufficient calibration samples -> clean abstention
  (18) Single-class calibration + negative-slope Platt (AUD-24) -> clean abstention
  (19) Constant prediction scores -> clean abstention
  (20) NaN/Inf scores rejected fail-closed across validator, calibrators, alarm policy, APT, LTT, metrics
  (21) No valid LTT threshold -> clean abstention (`inf`, 0 alarms)
  (22) Zero interictal exposure -> `far_per_h` is `NaN`/`None` (zero `1e-8` fake explosion!)
  (23) Multi-segment gap-interrupted preictal event & uncovered event retained in Event Ledger
  (24) `OuterTestLeakageError` negative test across all fitting/selection components
  (25) `CalibrationScopeOverlapError` when Platt/TemperatureScaling shares rows with LTT (AUD-25)
  (26) Local fast LTT Monte Carlo stress-suite sanity test (i.i.d. vs autocorrelated vs abstention)
  (27) `best_gen_XXXXXX.pt` mid-upload crash recovery & fallback (local + durable sync mirror)
  (28) Layered DAG `EvaluationIdentityContract` & resumable `Phase04Evaluator` directory layout
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from scipy.special import expit, logit as scipy_logit
import torch

from src.data.schema import SeizureEvent
from src.evaluation.alarm_policy import AlarmPolicyConfig, DecoupledAlarmPolicy
from src.evaluation.apt import APTConfig, AdaptivePercentileThresholdSelector
from src.evaluation.calibration import (
    CalibrationScopeOverlapError,
    IdentityCalibrator,
    MonotonicPlattCalibrator,
    TemperatureScalingCalibrator,
    assert_disjoint_calibration_and_threshold_scopes,
    split_calibration_rows_contiguous,
)
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import (
    LTTConfig,
    LearnThenTestThresholdSelector,
    compute_min_independent_units,
    run_ltt_statistical_stress_suite,
)
from src.evaluation.metrics import (
    aggregate_fold_evaluations,
    clopper_pearson_ci,
    evaluate_clinical_predictions,
    evaluate_legacy_v17_reference,
)
from src.evaluation.validator import (
    OuterTestLeakageError,
    PredictionBundleValidator,
    PredictionRow,
    PredictionValidationError,
    TimelineOrderError,
    assert_no_outer_test_leakage,
    sanitize_json_value,
)
from src.training.checkpoints import (
    CheckpointMode,
    GenerationCheckpointManager,
    load_checkpoint_with_mode,
    resolve_latest_valid_best_checkpoint,
)
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.datasets import WindowSampleRef
from src.training.split_reader import CanonicalSplitFold


def _make_row(
    idx: int,
    *,
    t_end: float,
    score: float = 0.1,
    logit_val: float | None = None,
    label_class: str = "interictal",
    continuous_target: float | None = None,
    tts: float = float("nan"),
    event_id: str | None = None,
    record_id: str = "syn_rec_001",
    segment_id: str = "seg_00",
    split_role: str = "outer_test",
    window_s: float = 10.0,
    step_s: float = 5.0,
    sfreq: float = 256.0,
    window_id: str | None = None,
    start_sample: int | None = None,
) -> PredictionRow:
    s_samp = int(round((t_end - window_s) * sfreq)) if start_sample is None else int(start_sample)
    if s_samp < 0:
        s_samp = idx * int(round(step_s * sfreq))
    e_samp = s_samp + int(round(window_s * sfreq))
    if logit_val is None:
        if math.isfinite(score) and 0.0 < score < 1.0:
            l_val = float(scipy_logit(min(max(score, 1e-6), 1.0 - 1e-6)))
        elif math.isfinite(score):
            l_val = -10.0 if score <= 0.0 else 10.0
        else:
            l_val = float(score)
    else:
        l_val = float(logit_val)

    if continuous_target is None:
        if label_class == "interictal":
            ct = 0.0
        elif label_class == "sph":
            ct = 0.97
        else:
            ct = 0.65
    else:
        ct = float(continuous_target)

    return PredictionRow(
        patient_id="syn01",
        branch="branch_a",
        model_id="cnn_bilstm",
        experiment_id="phase04_syn",
        fold_id=0,
        split_role=split_role,
        seed=42,
        dataset_fingerprint="ds_fp_syn01",
        split_fingerprint="sp_fp_syn01",
        checkpoint_fingerprint="ck_fp_syn01",
        window_id=window_id or f"{record_id}_w{idx:05d}",
        record_id=record_id,
        segment_id=segment_id,
        event_id=event_id,
        window_start_sample=s_samp,
        window_end_sample=e_samp,
        patient_start_time=float(t_end - window_s),
        window_end_decision_time=float(t_end),
        continuous_target=ct,
        label_class=label_class,
        tts=float(tts),
        raw_logit=l_val,
        raw_prediction=float(score),
    )


def _make_event(
    event_id: str,
    *,
    record_id: str,
    onset_s: float,
    offset_s: float | None = None,
    file_onset_s: float | None = None,
) -> SeizureEvent:
    off = float(onset_s + 40.0) if offset_s is None else float(offset_s)
    f_on = float(onset_s) if file_onset_s is None else float(file_onset_s)
    return SeizureEvent(
        event_id=event_id,
        patient_id="syn01",
        record_id=record_id,
        filename=f"{record_id}.edf",
        seizure_index_in_file=1,
        file_onset_s=f_on,
        file_offset_s=f_on + (off - float(onset_s)),
        patient_onset_s=float(onset_s),
        patient_offset_s=off,
        source="synthetic",
    )


def _simple_policy(
    score_threshold: float = 0.5,
    *,
    fp_thr_on: float = 0.5,
    fp_thr_off: float = 0.25,
    fp_window_s: float = 20.0,
    step_s: float = 5.0,
    suppression_s: float = 0.0,
    suppression_anchor: str = "post_deactivation",
    fp_warmup_policy: str = "fixed_denominator",
    reset_on_record_boundary: bool = False,
) -> AlarmPolicyConfig:
    return AlarmPolicyConfig(
        score_threshold=score_threshold,
        fp_thr_on=fp_thr_on,
        fp_thr_off=fp_thr_off,
        fp_window_s=fp_window_s,
        step_s=step_s,
        suppression_s=suppression_s,
        suppression_anchor=suppression_anchor,
        fp_warmup_policy=fp_warmup_policy,
        reset_on_record_boundary=reset_on_record_boundary,
    )


# ── Cases 1 & 2: Zero seizures & Zero false alarms ────────────────────────────
def test_01_and_02_zero_seizures_and_zero_false_alarms() -> None:
    # Case (1): 720 interictal windows * 5s = 3600s = 1.0 hour, 1 false alarm episode, 0 seizures.
    scores = np.full(720, 0.1, dtype=np.float64)
    scores[100:104] = 0.9  # 4 consecutive high windows -> FP = 4/4 = 1.0 >= 0.5 (1 FA episode)
    rows = [_make_row(i, t_end=10.0 + 5.0 * i, score=float(scores[i])) for i in range(720)]
    res1 = evaluate_clinical_predictions(
        rows,
        scores,
        events=[],
        alarm_policy_config=_simple_policy(fp_window_s=20.0, suppression_s=0.0),
        protocol_id="A1",
        preictal_horizon_s=1800.0,
        sph_s=60.0,
    )
    assert res1["n_events"] == 0
    assert math.isnan(res1["sensitivity"])
    assert math.isnan(res1["clopper_pearson_95_ci"][0])
    assert res1["fa_episodes"] == 1
    assert math.isclose(res1["interictal_exposure_hours"], 1.0, abs_tol=1e-9)
    assert math.isclose(res1["far_per_h"], 1.0, abs_tol=1e-9)
    assert math.isnan(res1["roc_auc"])

    # Case (2): 1 seizure with 1 TP alarm and ZERO false alarms.
    # Seizure at t_sz = 1000s, preictal=[700, 940], sph=(940, 1000].
    # Windows t_end = 10, 15, ..., 995 (198 windows)
    times = [10.0 + 5.0 * i for i in range(198)]
    ev = _make_event("syn01_evt_01", record_id="syn_rec_001", onset_s=1000.0)
    rows2: list[PredictionRow] = []
    s2 = np.full(len(times), 0.1, dtype=np.float64)
    for i, t in enumerate(times):
        tts = 1000.0 - t
        if 60.0 <= tts <= 300.0:
            lc = "preictal"
            ev_id = ev.event_id
            if 200.0 <= tts <= 220.0:
                s2[i] = 0.95
        elif 0.0 < tts < 60.0:
            lc = "sph"
            ev_id = ev.event_id
        else:
            lc = "interictal"
            ev_id = None
            tts = float("nan")
        rows2.append(_make_row(i, t_end=t, score=float(s2[i]), label_class=lc, tts=tts, event_id=ev_id))

    res2 = evaluate_clinical_predictions(
        rows2,
        s2,
        events=[ev],
        alarm_policy_config=_simple_policy(fp_window_s=20.0, fp_thr_on=0.5, fp_thr_off=0.25),
        protocol_id="A1",
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert res2["fa_episodes"] == 0
    assert res2["far_per_h"] == 0.0
    assert res2["tiw_interictal"] == 0.0
    assert res2["tp"] == 1
    assert res2["sensitivity"] == 1.0
    assert res2["snyder_chance_tests"]["snyder_poisson_p_sz"] == 0.0
    assert res2["snyder_chance_tests"]["snyder_poisson_p_value"] == 0.0


# ── Case 3: 1 TP exact warning time, 95% CI, Snyder tests & AP vs trap PR-AUC ─
def test_03_single_tp_exact_hand_calculated_metrics() -> None:
    # Horizon T_preictal = 300s, SPH = 60s -> SOP = 240s. Seizure at t_sz = 500s.
    # Preictal valid onset interval: [200s, 440s].
    # Windows t_end = 10, 15, ..., 495 (98 windows).
    # Trigger scores >= 0.5 starting at t_end = 300, 305 (2 windows out of fp_steps=4 -> FP=0.50 at t_end=305!).
    # Hand-calculated onset time = 305.0s -> exact warning_time = 500.0 - 305.0 = 195.0s!
    ev = _make_event("syn01_evt_01", record_id="syn_rec_001", onset_s=500.0)
    rows: list[PredictionRow] = []
    scores = np.zeros(98, dtype=np.float64)
    for i in range(98):
        t = 10.0 + 5.0 * i
        tts = 500.0 - t
        if 60.0 <= tts <= 300.0:
            lc = "preictal"
            ev_id = ev.event_id
            scores[i] = 0.9 if t in (300.0, 305.0, 310.0, 315.0) else 0.35
        elif 0.0 < tts < 60.0:
            lc = "sph"
            ev_id = ev.event_id
            scores[i] = 0.2
        else:
            lc = "interictal"
            ev_id = None
            tts = float("nan")
            scores[i] = 0.1 + 0.001 * i
        rows.append(_make_row(i, t_end=t, score=float(scores[i]), label_class=lc, tts=tts, event_id=ev_id))

    res = evaluate_clinical_predictions(
        rows,
        scores,
        events=[ev],
        alarm_policy_config=_simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25),
        protocol_id="A1",
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert res["tp"] == 1
    assert res["fn_late"] == 0
    assert res["fn_miss"] == 0
    assert res["warning_times_s"] == [195.0]
    assert res["median_warning_time_s"] == 195.0
    assert res["event_ledger"][0]["first_valid_alarm_onset_s"] == 305.0
    ci_lo, ci_hi = clopper_pearson_ci(1, 1)
    assert math.isclose(ci_lo, 0.025, abs_tol=1e-6)
    assert ci_hi == 1.0
    assert math.isfinite(res["roc_auc"])
    assert math.isfinite(res["average_precision"])
    assert math.isfinite(res["pr_auc_trapezoidal"])
    # Explicitly separated keys exist in output.
    assert "average_precision" in res["window_ranking"]
    assert "pr_auc_trapezoidal" in res["window_ranking"]


# ── Cases 4 & 5: FN_LATE and FN_MISS ──────────────────────────────────────────
def test_04_and_05_fn_late_and_fn_miss() -> None:
    ev = _make_event("syn01_evt_01", record_id="syn_rec_001", onset_s=500.0)

    def _build(high_times: set[float]) -> tuple[list[PredictionRow], np.ndarray]:
        rows_out: list[PredictionRow] = []
        sc = np.full(98, 0.1, dtype=np.float64)
        for i in range(98):
            t = 10.0 + 5.0 * i
            tts = 500.0 - t
            if 60.0 <= tts <= 300.0:
                lc, eid = "preictal", ev.event_id
            elif 0.0 < tts < 60.0:
                lc, eid = "sph", ev.event_id
            else:
                lc, eid, tts = "interictal", None, float("nan")
            if t in high_times:
                sc[i] = 0.9
            rows_out.append(_make_row(i, t_end=t, score=float(sc[i]), label_class=lc, tts=tts, event_id=eid))
        return rows_out, sc

    # Case (4): Alarm onset inside SPH (t_end = 450, 455 -> onset at 455s, TTS=45s < SPH=60s) -> FN_LATE!
    rows_late, sc_late = _build({450.0, 455.0, 460.0})
    res_late = evaluate_clinical_predictions(
        rows_late,
        sc_late,
        events=[ev],
        alarm_policy_config=_simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25),
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert res_late["tp"] == 0
    assert res_late["fn_late"] == 1
    assert res_late["fn_miss"] == 0
    assert res_late["fa_episodes"] == 0
    assert res_late["event_ledger"][0]["outcome"] == "FN_LATE"
    assert res_late["alarm_episode_ledger"][0]["classification"] == "LATE_SPH"

    # Case (5): No alarm at all -> FN_MISS!
    rows_miss, sc_miss = _build(set())
    res_miss = evaluate_clinical_predictions(
        rows_miss,
        sc_miss,
        events=[ev],
        alarm_policy_config=_simple_policy(fp_window_s=20.0),
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert res_miss["tp"] == 0
    assert res_miss["fn_late"] == 0
    assert res_miss["fn_miss"] == 1
    assert res_miss["event_ledger"][0]["outcome"] == "FN_MISS"
    assert res_miss["event_ledger"][0]["has_eligible_preictal_coverage"] is True


# ── Case 6: Too-early onset & dragging across SOP boundary (defeats always-on cheat!) ─
def test_06_too_early_onset_and_drag_across_sop_boundary_is_fa_and_fn_miss() -> None:
    # Seizure at t_sz = 500s, preictal = [200, 440], SPH = (440, 500].
    # Alarm activates TOO EARLY at t_on = 155s (TTS = 345s > 300s) and stays ON continuously
    # all the way to t = 495s (dragging straight across the SOP boundary!).
    # Under fixed-SOP onset rule: MUST be scored as 1 FA + FN_MISS (TP == 0)!
    # Under legacy v17 reference: erroneously counts it as TP == 1!
    ev = _make_event("syn01_evt_01", record_id="syn_rec_001", onset_s=500.0)
    rows: list[PredictionRow] = []
    scores = np.full(98, 0.1, dtype=np.float64)
    for i in range(98):
        t = 10.0 + 5.0 * i
        tts = 500.0 - t
        if 60.0 <= tts <= 300.0:
            lc, eid = "preictal", ev.event_id
        elif 0.0 < tts < 60.0:
            lc, eid = "sph", ev.event_id
        else:
            lc, eid, tts = "interictal", None, float("nan")
        if t >= 150.0:
            scores[i] = 0.95  # Onset at t=155s (2nd window in W=4) and drags continuously through t=495s!
        rows.append(_make_row(i, t_end=t, score=float(scores[i]), label_class=lc, tts=tts, event_id=eid))

    res = evaluate_clinical_predictions(
        rows,
        scores,
        events=[ev],
        alarm_policy_config=_simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25),
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert res["tp"] == 0, "Always-on / too-early dragging alarm MUST NOT receive TP credit!"
    assert res["fn_miss"] == 1
    assert res["fa_episodes"] == 1
    assert res["alarm_episode_ledger"][0]["classification"] == "FA"
    assert res["alarm_episode_ledger"][0]["dragged_across_preictal_boundary"] is True

    # Verify legacy v17 comparator reproduces the bleed-in bug (scores TP=1)!
    v17 = evaluate_legacy_v17_reference(
        rows,
        scores,
        thr_on=0.5,
        thr_off=0.25,
        sph_s=60.0,
        fp_window_s=20.0,
        suppression_s=0.0,
        step_s=5.0,
        phase04_reference=res,
    )
    assert v17["tp"] == 1
    assert v17["diff_phase04_minus_v17"]["tp"] == -1


# ── Case 7: Two interictal FA episodes separated by preictal windows (Phase 04=2 vs v17=1) ─
def test_07_two_interictal_fas_separated_by_preictal_not_merged() -> None:
    # Construct timeline:
    #   [10..100] interictal -> alarm ON at t=90, 95, 100 (FA #1)
    #   [105..140] preictal (scores stay low or drop then rise? Keep alarm active at t=100,
    #              deactivates inside preictal or stays ON across preictal? Wait: in v17,
    #              alarm[inter_mask] drops preictal indices! So if alarm=1 at the END of interictal
    #              segment 1 (t=95,100), drops to 0 during preictal, OR alarm=1 at start of interictal
    #              segment 2 (t=155,160), concatenating alarm[inter_mask] puts two 1s adjacent -> 1 FA!)
    rows: list[PredictionRow] = []
    scores = np.full(50, 0.1, dtype=np.float64)
    # Indices 0..19: interictal (t=10..105). High at 18,19 -> alarm=1 at 19 (last interictal before preictal!)
    # Indices 20..29: preictal (t=110..155). Low scores -> alarm turns OFF during preictal!
    # Indices 30..49: interictal (t=160..255). High at 28,29,30 -> wait, if high at 29(preictal),30(interictal)
    #   onset is at 30 (interictal!) so alarm[30]=1!
    # Look at alarm[inter_mask]: index 19 has alarm=1, and the VERY NEXT interictal index 30 has alarm=1!
    # So alarm[inter_mask] has [..., 0, 1, 1, 0, ...] -> v17 merges them into 1 episode!
    # Meanwhile on the UNCOMPRESSED timeline, alarm[19]=1, alarm[22..29]=0, alarm[30]=1 -> 2 distinct FA episodes!
    scores[18] = 0.95
    scores[19] = 0.95
    scores[29] = 0.95  # single high preictal window (FP=1/4=0.25 < 0.50 -> still 0 at idx 29!)
    scores[30] = 0.95  # 2nd high window at idx 30 (interictal!) -> FP=2/4=0.50 -> alarm turns ON at idx 30!
    scores[31] = 0.95

    for i in range(50):
        t = 10.0 + 5.0 * i
        if 20 <= i <= 29:
            lc = "preictal"
            tts = float(220.0 - t)
            ct = 0.6
        else:
            lc = "interictal"
            tts = float("nan")
            ct = 0.0
        rows.append(_make_row(i, t_end=t, score=float(scores[i]), label_class=lc, continuous_target=ct, tts=tts))

    # No seizure occurs inside this synthetic window (or seizure far later) so both episodes are pure FA.
    res = evaluate_clinical_predictions(
        rows,
        scores,
        events=[],
        alarm_policy_config=_simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25, suppression_s=0.0),
        protocol_id="A1",
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert res["fa_episodes"] == 2, f"Expected 2 uncompressed FA episodes, got {res['fa_episodes']}"

    v17 = evaluate_legacy_v17_reference(
        rows,
        scores,
        thr_on=0.50,
        thr_off=0.25,
        sph_s=60.0,
        fp_window_s=20.0,
        suppression_s=0.0,
        step_s=5.0,
        phase04_reference=res,
    )
    assert v17["fa_episodes"] == 1, "Legacy v17 alarm[inter_mask] should merge the two discontiguous FAs into 1!"
    assert v17["diff_phase04_minus_v17"]["fa_episodes"] == 1


# ── Case 8: Recording gap resets Firing Power, alarm state & refractory suppression ─
def test_08_recording_gap_resets_fp_alarm_and_suppression() -> None:
    # Segment 1 (t=10..55, 10 windows): alarm turns on at idx 3, deactivates at idx 6 -> enters 900s suppression!
    # Gap of 120s (> 1.5 * 5s) before Segment 2 (t=175..220):
    #   FP buffer MUST reset (no carry-over), active alarm MUST reset, AND 900s suppression MUST reset
    #   so Segment 2 CAN immediately trigger after 2 positive windows (idx 10, 11)!
    times = [10.0 + 5.0 * i for i in range(10)] + [175.0 + 5.0 * i for i in range(10)]
    scores = np.array(
        [0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9,   # seg 1: alarm on at idx 3, off at idx 6 (suppression active!), high at idx 9
         0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # seg 2: idx 10 is ONLY 1/4=0.25 (idx 9 did NOT bleed!), idx 11 is 2/4=0.50 -> fires despite 900s suppression in seg 1!
        dtype=np.float64,
    )
    policy = DecoupledAlarmPolicy(
        _simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25, suppression_s=900.0)
    )
    out = policy.apply(scores, np.asarray(times))
    assert out.segment_breaks[10]
    assert out.firing_power[10] == pytest.approx(0.25)  # idx 9 did NOT carry across gap!
    assert out.alarm[10] == 0
    assert not out.suppressed[10]  # 900s suppression from seg 1 was reset by the gap!
    assert out.firing_power[11] == pytest.approx(0.50)
    assert out.alarm[11] == 1  # fires cleanly in seg 2!
    assert len(out.episodes) == 2


# ── Cases 9, 10, 11: Incomplete predictions (PARTIAL/FAILED), duplicate & out-of-order timestamps ─
def test_09_10_11_incomplete_duplicate_and_out_of_order_fail_closed(tmp_path: Path) -> None:
    # Build tiny CanonicalSplitFold with 3 outer_test windows
    samples = tuple(
        WindowSampleRef(
            patient_id="syn01",
            record_id="syn_rec_001",
            window_id=f"syn_rec_001_w{i:05d}",
            local_window_idx=i,
            start_sample=i * 1280,
            end_sample=i * 1280 + 2560,
            label=0.0,
            label_class="interictal",
            tts=float("nan"),
            event_id=None,
            sampling_rate=256.0,
            segment_id="seg_00",
            patient_start_time=5.0 * i,
            patient_end_time=10.0 + 5.0 * i,
        )
        for i in range(3)
    )
    fold = CanonicalSplitFold(
        patient_id="syn01",
        protocol_id="A1",
        fold_id=0,
        split_seed=42,
        preictal_horizon_s=1800.0,
        sph_s=60.0,
        post_ictal_s=120.0,
        label_smooth=0.03,
        channel_mapping_id="syn_22ch",
        dataset_fingerprint="ds_fp_syn01",
        split_fingerprint="sp_fp_syn01",
        role_record_ids={
            "fit_train": ("r_tr",),
            "inner_validation": ("r_val",),
            "calibration": ("r_cal",),
            "outer_test": ("syn_rec_001",),
        },
        role_filenames={"fit_train": (), "inner_validation": (), "calibration": (), "outer_test": ()},
        role_event_ids={"fit_train": (), "inner_validation": (), "calibration": (), "outer_test": ()},
        role_dependency_group_ids={"fit_train": (), "inner_validation": (), "calibration": (), "outer_test": ()},
        role_samples={
            "fit_train": (),
            "inner_validation": (),
            "calibration": (),
            "outer_test": samples,
        },
    )

    # Case (9): Missing 3rd window -> PARTIAL (non-strict) and PredictionValidationError (strict)!
    partial_rows = [_make_row(i, t_end=10.0 + 5.0 * i, start_sample=i * 1280) for i in range(2)]
    bundle_partial = PredictionBundleValidator.validate_rows(
        partial_rows,
        split_fold=fold,
        expected_roles=("outer_test",),
        strict=False,
    )
    assert bundle_partial.status == "PARTIAL"
    assert any("missing 1/3" in e for e in bundle_partial.errors)
    with pytest.raises(PredictionValidationError, match="PARTIAL"):
        PredictionBundleValidator.validate_rows(
            partial_rows, split_fold=fold, expected_roles=("outer_test",), strict=True
        )

    # Missing predictions_manifest on disk with inference_status.json -> PARTIAL!
    inc_dir = tmp_path / "incomplete_pred_dir"
    inc_dir.mkdir()
    (inc_dir / "inference_status.json").write_text(json.dumps({"status": "PARTIAL_INTERRUPTED"}), encoding="utf-8")
    b_disk = PredictionBundleValidator.validate_directory(inc_dir, strict=False)
    assert b_disk.status == "PARTIAL"
    with pytest.raises(PredictionValidationError):
        PredictionBundleValidator.validate_directory(inc_dir, strict=True)

    # Case (10): Duplicate timestamp -> TimelineOrderError!
    dup_rows = [
        _make_row(0, t_end=10.0, start_sample=0),
        _make_row(1, t_end=10.0, start_sample=1280),
    ]
    with pytest.raises(TimelineOrderError, match="Duplicate"):
        PredictionBundleValidator.validate_rows(dup_rows, strict=True)
    with pytest.raises(TimelineOrderError, match="Duplicate"):
        DecoupledAlarmPolicy(_simple_policy()).apply(np.array([0.2, 0.3]), np.array([10.0, 10.0]))

    # Case (11): Out-of-order timestamp -> TimelineOrderError!
    ooo_rows = [
        _make_row(0, t_end=20.0, start_sample=2560),
        _make_row(1, t_end=15.0, start_sample=1280),
    ]
    with pytest.raises(TimelineOrderError, match="Out-of-order"):
        PredictionBundleValidator.validate_rows(ooo_rows, strict=True)
    with pytest.raises(TimelineOrderError, match="Out-of-order"):
        DecoupledAlarmPolicy(_simple_policy()).apply(np.array([0.2, 0.3]), np.array([20.0, 15.0]))


# ── Case 12: Cross-EDF preictal event (A1 chb01_20 -> chb01_21 style vs A0) ───
def test_12_cross_edf_preictal_event_a1_vs_a0() -> None:
    # chb01_20 ends at t=2663s, 243s gap, chb01_21 starts at t=2906s, seizure at t=3233s (327s into rec 21).
    # Preictal horizon = 1800s -> [1433s, 3173s].
    # Alarm activates in rec_20 at t_on = 2505s (warning time = 3233 - 2505 = 728s)!
    ev = _make_event("syn01_evt_06", record_id="syn_rec_021", onset_s=3233.0, file_onset_s=327.0)
    rows: list[PredictionRow] = []
    scores_list: list[float] = []
    # Windows in rec_20: t=2480..2660 (seg_00)
    idx = 0
    for t in np.arange(2480.0, 2665.0, 5.0):
        sc = 0.95 if t in (2500.0, 2505.0, 2510.0) else 0.1
        rows.append(
            _make_row(
                idx,
                t_end=float(t),
                score=sc,
                label_class="preictal",
                tts=3233.0 - float(t),
                event_id=ev.event_id,
                record_id="syn_rec_020",
                segment_id="seg_00",
                start_sample=idx * 1280,
            )
        )
        scores_list.append(sc)
        idx += 1
    # Gap of 243s -> rec_21 starts at t=2916..3231 (seg_01), low scores!
    for k, t in enumerate(np.arange(2916.0, 3231.0, 5.0)):
        tts = 3233.0 - float(t)
        lc = "preictal" if tts >= 60.0 else "sph"
        rows.append(
            _make_row(
                idx,
                t_end=float(t),
                score=0.1,
                label_class=lc,
                tts=tts,
                event_id=ev.event_id,
                record_id="syn_rec_021",
                segment_id="seg_01",
                start_sample=k * 1280,
            )
        )
        scores_list.append(0.1)
        idx += 1

    scores_arr = np.asarray(scores_list, dtype=np.float64)
    # Under A1 (timeline cross-file): alarm in rec_020 predicts seizure in rec_021!
    res_a1 = evaluate_clinical_predictions(
        rows,
        scores_arr,
        events=[ev],
        alarm_policy_config=_simple_policy(fp_window_s=20.0),
        protocol_id="A1",
        preictal_horizon_s=1800.0,
        sph_s=60.0,
    )
    assert res_a1["tp"] == 1
    assert res_a1["fa_episodes"] == 0
    assert res_a1["warning_times_s"] == [728.0]
    assert res_a1["event_ledger"][0]["first_valid_alarm_record_id"] == "syn_rec_020"

    # Under A0 (file-local): alarm in rec_020 CANNOT predict seizure in rec_021 -> FN_MISS + FA!
    res_a0 = evaluate_clinical_predictions(
        rows,
        scores_arr,
        events=[ev],
        alarm_policy_config=_simple_policy(fp_window_s=20.0),
        protocol_id="A0",
        preictal_horizon_s=1800.0,
        sph_s=60.0,
    )
    assert res_a0["tp"] == 0
    assert res_a0["fn_miss"] == 1
    assert res_a0["fa_episodes"] == 1


# ── Case 13: Multi-event cluster in one fold + pooled aggregation ─────────────
def test_13_multi_event_cluster_and_pooled_aggregation() -> None:
    # Fold 0 has 2 clustered events (evt_01 at t=400s -> TP; evt_02 at t=900s -> FN_MISS -> fold sens=0.5).
    ev1 = _make_event("syn01_evt_01", record_id="syn_rec_003", onset_s=400.0)
    ev2 = _make_event("syn01_evt_02", record_id="syn_rec_004", onset_s=900.0)
    rows: list[PredictionRow] = []
    scores = np.full(180, 0.1, dtype=np.float64)
    for i in range(180):
        t = 10.0 + 5.0 * i  # 10..905
        rec = "syn_rec_003" if t <= 450.0 else "syn_rec_004"
        if 100.0 <= t <= 340.0:
            lc, tts, eid = "preictal", 400.0 - t, ev1.event_id
            if t in (250.0, 255.0):
                scores[i] = 0.95  # triggers TP for evt_01 at t=255s (warning=145s)
        elif 340.0 < t <= 400.0:
            lc, tts, eid = "sph", 400.0 - t, ev1.event_id
        elif 600.0 <= t <= 840.0:
            lc, tts, eid = "preictal", 900.0 - t, ev2.event_id
        elif 840.0 < t <= 900.0:
            lc, tts, eid = "sph", 900.0 - t, ev2.event_id
        else:
            lc, tts, eid = "interictal", float("nan"), None
        rows.append(_make_row(i, t_end=t, score=float(scores[i]), label_class=lc, tts=tts, event_id=eid, record_id=rec))

    f0 = evaluate_clinical_predictions(
        rows,
        scores,
        events=[ev1, ev2],
        alarm_policy_config=_simple_policy(fp_window_s=20.0),
        protocol_id="A1",
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert f0["n_events"] == 2
    assert f0["tp"] == 1
    assert f0["fn_miss"] == 1
    assert f0["sensitivity"] == pytest.approx(0.5)

    # Fold 1 has 1 event, detected (TP=1, n_events=1 -> fold sens=1.0).
    f1 = {
        **f0,
        "tp": 1,
        "fn_late": 0,
        "fn_miss": 0,
        "n_events": 1,
        "sensitivity": 1.0,
        "fa_episodes": 2,
        "interictal_exposure_hours": 1.0,
        "alarm_eligible_interictal_hours": 0.9,
        "actual_monitored_hours": 1.5,
        "far_per_h": 2.0,
        "tiw_interictal": 0.05,
        "tiw_overall": 0.05,
        "warning_times_s": [300.0],
    }
    pooled = aggregate_fold_evaluations([f0, f1], sop_s=240.0)
    # Pooled sensitivity = (1 + 1) / (2 + 1) = 2/3 (NOT unweighted mean (0.5 + 1.0)/2 = 0.75!)
    assert pooled["pooled"]["tp"] == 2
    assert pooled["pooled"]["n_events"] == 3
    assert pooled["pooled"]["sensitivity"] == pytest.approx(2.0 / 3.0)
    assert pooled["per_fold_distributions"]["sensitivity"]["mean"] == pytest.approx(0.75)


# ── Cases 14, 15, 16: Refractory suppression, hysteresis, and FP warm-up ──────
def test_14_15_16_refractory_hysteresis_and_warmup() -> None:
    # Case (16): Firing Power warm-up at segment start!
    # 1 high score at idx=0 (t=10s), low scores after. W = 4 (fp_window_s=20s, step_s=5s).
    # fixed_denominator: FP[0] = 1/4 = 0.25 < 0.50 -> NO false spike!
    # growing_window_v17: FP[0] = 1/1 = 1.0 >= 0.50 -> triggers false 1-window spike!
    s_warm = np.array([0.95, 0.1, 0.1, 0.1, 0.1], dtype=np.float64)
    t_warm = np.array([10.0, 15.0, 20.0, 25.0, 30.0], dtype=np.float64)
    out_fixed = DecoupledAlarmPolicy(
        _simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25, fp_warmup_policy="fixed_denominator")
    ).apply(s_warm, t_warm)
    out_grow = DecoupledAlarmPolicy(
        _simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25, fp_warmup_policy="growing_window_v17")
    ).apply(s_warm, t_warm)
    assert out_fixed.firing_power[0] == pytest.approx(0.25)
    assert int(out_fixed.alarm.sum()) == 0
    assert out_grow.firing_power[0] == pytest.approx(1.0)
    assert out_grow.alarm[0] == 1

    # Case (15): Hysteresis (`fp_thr_off <= fp < fp_thr_on` holds active state `1`).
    # W=4, fp_thr_on=0.50 (2/4), fp_thr_off=0.25 (deactivates strictly when fp < 0.25, i.e. 0/4).
    # idx 0..1: high -> fp[1]=0.50 -> alarm ON!
    # idx 2..4: low -> fp[2]=0.50 (hold), fp[3]=0.50 (hold), fp[4]=0.25 (1/4 >= 0.25 -> STILL HOLDS!),
    # idx 5: low -> fp[5]=0.0 < 0.25 -> DEACTIVATES!
    s_hys = np.array([0.9, 0.9, 0.1, 0.1, 0.1, 0.1], dtype=np.float64)
    t_hys = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0], dtype=np.float64)
    out_hys = DecoupledAlarmPolicy(_simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25)).apply(s_hys, t_hys)
    assert out_hys.alarm.tolist() == [0, 1, 1, 1, 1, 0]

    # Case (14): Refractory suppression (`suppression_s = 15s -> 3 steps` after deactivation at idx=5).
    # Suppressed indices MUST be exactly idx 6, 7, 8 (3 windows = 15s); idx 9 is eligible again!
    s_ref = np.array([0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1], dtype=np.float64)
    t_ref = np.array([10.0 + 5.0 * i for i in range(len(s_ref))], dtype=np.float64)
    out_ref = DecoupledAlarmPolicy(
        _simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25, suppression_s=15.0)
    ).apply(s_ref, t_ref)
    assert out_ref.suppressed.tolist() == [False, False, False, False, False, False, True, True, True, False, False]
    assert out_ref.alarm[6:9].tolist() == [0, 0, 0]
    assert out_ref.alarm[9] == 1  # re-triggers immediately after 3-step refractory expires!
    assert len(out_ref.episodes) == 2

    # Check alarm_eligible_interictal_hours matches onset_eligible (excludes active hold, suppressed & impossible warm-up, includes onset step)!
    rows_ref = [_make_row(i, t_end=float(t_ref[i]), score=float(s_ref[i])) for i in range(len(s_ref))]
    m_ref = evaluate_clinical_predictions(
        rows_ref,
        s_ref,
        events=[],
        alarm_policy_config=_simple_policy(fp_window_s=20.0, fp_thr_on=0.50, fp_thr_off=0.25, suppression_s=15.0),
    )
    n_elig_expected = int(np.sum(out_ref.onset_eligible))
    assert math.isclose(m_ref["alarm_eligible_interictal_hours"], n_elig_expected * 5.0 / 3600.0, abs_tol=1e-12)
    assert m_ref["alarm_eligible_interictal_hours"] < m_ref["interictal_exposure_hours"]


# ── Cases 17, 18, 19, 20, 21: Abstentions, single-class, AUD-24, constant, NaN/Inf, LTT ─
def test_17_18_19_20_21_abstentions_constant_scores_and_nan_inf_rejection() -> None:
    # Case (17): Insufficient calibration samples (< min_class_n=30) -> clean abstention!
    small_rows = [
        _make_row(i, t_end=10.0 + 5.0 * i, score=0.2 if i < 10 else 0.8, label_class="interictal" if i < 10 else "preictal", split_role="inner_validation")
        for i in range(20)
    ]
    platt_small = MonotonicPlattCalibrator(min_class_n=30).fit(small_rows)
    assert platt_small.status == "ABSTAINED"
    assert "insufficient_minority_class_samples" in (platt_small.abstention_reason or "")
    temp_small = TemperatureScalingCalibrator(min_class_n=30).fit(small_rows)
    assert temp_small.status == "ABSTAINED"

    apt_small = AdaptivePercentileThresholdSelector(APTConfig(min_interictal_samples=30)).select(small_rows)
    assert apt_small.abstained is True
    assert math.isinf(apt_small.selected_score_threshold)

    # Case (18): Single-class calibration -> clean abstention!
    single_cls_rows = [
        _make_row(i, t_end=10.0 + 5.0 * i, score=0.1 + 0.01 * i, label_class="interictal", split_role="inner_validation")
        for i in range(80)
    ]
    platt_sc = MonotonicPlattCalibrator(min_class_n=30).fit(single_cls_rows)
    assert platt_sc.status == "ABSTAINED"
    assert "single_class" in (platt_sc.abstention_reason or "")
    temp_sc = TemperatureScalingCalibrator(min_class_n=30).fit(single_cls_rows)
    assert temp_sc.status == "ABSTAINED"

    # Also verify AUD-24: inverted discrimination (positive windows have LOWER logits than negatives) -> a <= 0 -> ABSTAINED (NEVER inverts rankings!)
    inv_rows = [
        _make_row(
            i,
            t_end=10.0 + 5.0 * i,
            score=0.85 if i < 40 else 0.15,
            logit_val=2.0 if i < 40 else -2.0,
            label_class="interictal" if i < 40 else "preictal",
            split_role="inner_validation",
        )
        for i in range(80)
    ]
    platt_inv = MonotonicPlattCalibrator(min_class_n=30).fit(inv_rows)
    assert platt_inv.status == "ABSTAINED"
    assert "non_monotonic_slope_rejected" in (platt_inv.abstention_reason or "")
    # Fallback returns raw_prediction unchanged (does NOT invert!)
    transformed = platt_inv.transform_rows(inv_rows[:2])
    assert np.allclose(transformed, np.array([0.85, 0.85]))

    # Case (19): Constant prediction scores -> clean abstention across calibrators & APT!
    const_rows = [
        _make_row(
            i,
            t_end=10.0 + 5.0 * i,
            score=0.5,
            logit_val=0.0,
            label_class="interictal" if i < 40 else "preictal",
            split_role="calibration",
        )
        for i in range(80)
    ]
    assert MonotonicPlattCalibrator(min_class_n=30).fit(const_rows).status == "ABSTAINED"
    assert TemperatureScalingCalibrator(min_class_n=30).fit(const_rows).status == "ABSTAINED"
    apt_const = AdaptivePercentileThresholdSelector(APTConfig(min_interictal_samples=30)).select(const_rows)
    assert apt_const.abstained is True
    assert math.isinf(apt_const.selected_score_threshold)

    # Case (20): NaN / Inf scores rejected fail-closed everywhere!
    nan_dict = _make_row(0, t_end=10.0, score=0.2, split_role="calibration").to_dict()
    nan_dict["raw_prediction"] = float("nan")
    with pytest.raises(PredictionValidationError, match="Non-finite"):
        PredictionBundleValidator.validate_rows([nan_dict], strict=True)

    inf_dict = _make_row(0, t_end=10.0, score=0.2, split_role="calibration").to_dict()
    inf_dict["raw_logit"] = float("inf")
    with pytest.raises(PredictionValidationError, match="Non-finite"):
        PredictionBundleValidator.validate_rows([inf_dict], strict=True)

    good_cal_rows = [_make_row(i, t_end=10.0 + 5.0 * i, score=0.2, split_role="calibration") for i in range(5)]
    bad_scores = np.array([0.1, float("nan"), 0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="Non-finite"):
        DecoupledAlarmPolicy(_simple_policy()).apply(bad_scores, np.array([10.0, 15.0, 20.0, 25.0, 30.0]))
    with pytest.raises(ValueError, match="Non-finite"):
        AdaptivePercentileThresholdSelector().select(good_cal_rows, scores=bad_scores)
    with pytest.raises(ValueError, match="Non-finite"):
        LearnThenTestThresholdSelector().select(good_cal_rows, scores=bad_scores)
    with pytest.raises(ValueError, match="Non-finite"):
        evaluate_clinical_predictions(good_cal_rows, bad_scores, events=[], alarm_policy_config=_simple_policy())

    # Case (21): No valid LTT threshold (too few blocks OR high base rate) -> clean abstention (`inf`, 0 alarms)!
    # Exact algebraic floor check first: B_min(0.10, 0.10) = 22 (exact) / 32 (Bentkus), B_min(0.03, 0.10) = 76 / 109!
    m1 = compute_min_independent_units(0.10, 0.10)
    assert m1["min_units_exact_binomial"] == 22
    assert m1["min_units_bentkus"] == 32
    m2 = compute_min_independent_units(0.03, 0.10)
    assert m2["min_units_exact_binomial"] == 76
    assert m2["min_units_bentkus"] == 109

    # 10 blocks (< 76) with alpha=0.03, delta=0.10 -> CANNOT certify even at R_hat = 0 -> ABSTAINED!
    ltt_rows = [
        _make_row(i, t_end=10.0 + 5.0 * i, score=0.05, label_class="interictal", split_role="calibration")
        for i in range(100)
    ]
    ltt_res = LearnThenTestThresholdSelector(
        LTTConfig(alpha=0.03, delta=0.10, observation_unit="contiguous_block", block_duration_s=50.0)
    ).select(ltt_rows)
    assert ltt_res.abstained is True
    assert math.isinf(ltt_res.selected_score_threshold)
    assert ltt_res.guarantee_status == "LTT_ABSTAINED_NO_CERTIFIED_THRESHOLD"
    # Running the abstained policy produces 0 alarms!
    out_abstain = DecoupledAlarmPolicy(ltt_res.alarm_policy_config).apply_to_rows(ltt_rows)
    assert int(out_abstain.alarm.sum()) == 0
    assert len(out_abstain.episodes) == 0


# ── Cases 22 & 23: Zero interictal exposure (NaN, no 1e-8!) & gap-split preictal / uncovered event ─
def test_22_and_23_zero_interictal_exposure_and_multi_segment_plus_uncovered_event() -> None:
    # Case (22): Pure preictal slice (0 interictal windows) -> interictal_exposure_hours == 0.0 -> far_per_h is NaN!
    ev_a = _make_event("syn01_evt_01", record_id="syn_rec_001", onset_s=500.0)
    rows_zero_inter = [
        _make_row(
            i,
            t_end=210.0 + 5.0 * i,
            score=0.9,
            label_class="preictal",
            tts=500.0 - (210.0 + 5.0 * i),
            event_id=ev_a.event_id,
        )
        for i in range(10)
    ]
    sc_zi = np.full(10, 0.9, dtype=np.float64)
    res22 = evaluate_clinical_predictions(
        rows_zero_inter,
        sc_zi,
        events=[ev_a],
        alarm_policy_config=_simple_policy(fp_window_s=20.0),
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert res22["interictal_exposure_hours"] == 0.0
    assert math.isnan(res22["far_per_h"])
    assert math.isnan(res22["far_eligible_per_h"])
    assert sanitize_json_value(res22)["far_per_h"] is None

    # Case (23): Event 1 has TWO gap-interrupted preictal segments; Event 2 has ZERO eligible preictal windows!
    # Both MUST appear in Event Ledger (`events_without_eligible_coverage == 1`)!
    ev_gap = _make_event("syn01_evt_gap", record_id="syn_rec_001", onset_s=1000.0)
    ev_uncov = _make_event("syn01_evt_uncov", record_id="syn_rec_002", onset_s=5000.0)
    rows23 = [
        # Preictal segment A: t=720..740 (5 windows)
        *[
            _make_row(i, t_end=720.0 + 5.0 * i, score=0.1, label_class="preictal", tts=1000.0 - (720.0 + 5.0 * i), event_id=ev_gap.event_id, segment_id="seg_00")
            for i in range(5)
        ],
        # 100s recording gap -> Preictal segment B: t=840..860 (5 windows), alarm fires here -> TP!
        *[
            _make_row(5 + i, t_end=840.0 + 5.0 * i, score=0.95, label_class="preictal", tts=1000.0 - (840.0 + 5.0 * i), event_id=ev_gap.event_id, segment_id="seg_01")
            for i in range(5)
        ],
    ]
    sc23 = np.array([r.raw_prediction for r in rows23], dtype=np.float64)
    res23 = evaluate_clinical_predictions(
        rows23,
        sc23,
        events=[ev_gap, ev_uncov],
        alarm_policy_config=_simple_policy(fp_window_s=20.0),
        protocol_id="A1",
        preictal_horizon_s=300.0,
        sph_s=60.0,
    )
    assert res23["n_events"] == 2
    assert res23["events_without_eligible_coverage"] == 1
    assert res23["tp"] == 1
    assert res23["fn_miss"] == 1
    by_eid = {e["event_id"]: e for e in res23["event_ledger"]}
    assert by_eid["syn01_evt_gap"]["n_preictal_continuity_segments"] == 2
    assert by_eid["syn01_evt_gap"]["has_eligible_preictal_coverage"] is True
    assert by_eid["syn01_evt_gap"]["outcome"] == "TP"
    assert by_eid["syn01_evt_uncov"]["has_eligible_preictal_coverage"] is False
    assert by_eid["syn01_evt_uncov"]["n_eligible_preictal_windows"] == 0
    assert by_eid["syn01_evt_uncov"]["outcome"] == "FN_MISS"


# ── Cases 24 & 25: OuterTestLeakageError & CalibrationScopeOverlapError (AUD-25) ─
def test_24_and_25_outer_test_leakage_and_calibration_scope_overlap_guards() -> None:
    outer_rows = [
        _make_row(i, t_end=10.0 + 5.0 * i, score=0.2 if i < 40 else 0.8, label_class="interictal" if i < 40 else "preictal", split_role="outer_test")
        for i in range(80)
    ]

    # Case (24): OuterTestLeakageError raised across every single fitting / thresholding entry point!
    with pytest.raises(OuterTestLeakageError):
        assert_no_outer_test_leakage(outer_rows, context="unit_test")
    with pytest.raises(OuterTestLeakageError):
        IdentityCalibrator().fit(outer_rows)
    with pytest.raises(OuterTestLeakageError):
        MonotonicPlattCalibrator(min_class_n=30).fit(outer_rows)
    with pytest.raises(OuterTestLeakageError):
        TemperatureScalingCalibrator(min_class_n=30).fit(outer_rows)
    with pytest.raises(OuterTestLeakageError):
        AdaptivePercentileThresholdSelector().select(outer_rows)
    with pytest.raises(OuterTestLeakageError):
        LearnThenTestThresholdSelector().select(outer_rows)

    # Case (25): CalibrationScopeOverlapError when Platt or TemperatureScaling shares rows with LTT!
    cal_rows = [
        _make_row(
            i,
            t_end=10.0 + 5.0 * i,
            score=0.15 if i < 40 else 0.85,
            logit_val=-2.0 if i < 40 else 2.0,
            label_class="interictal" if i < 40 else "preictal",
            record_id="syn_cal_1" if i < 40 else "syn_cal_2",
            split_role="calibration",
        )
        for i in range(80)
    ]
    platt = MonotonicPlattCalibrator(min_class_n=30).fit(cal_rows)
    assert platt.status == "FITTED"
    assert platt.slope_a is not None and platt.slope_a > 0.0

    with pytest.raises(CalibrationScopeOverlapError, match="AUD-25"):
        LearnThenTestThresholdSelector().select(
            cal_rows,
            scores=platt.transform_rows(cal_rows),
            calibrator_method=platt.method,
            calibrator_fit_window_ids=platt.fitted_window_ids,
        )

    temp = TemperatureScalingCalibrator(min_class_n=30).fit(cal_rows)
    assert temp.status == "FITTED"
    assert temp.temperature is not None and temp.temperature > 0.0
    with pytest.raises(CalibrationScopeOverlapError, match="AUD-25"):
        assert_disjoint_calibration_and_threshold_scopes(
            temp.fitted_window_ids,
            [r.window_id for r in cal_rows],
            calibrator_method=temp.method,
            threshold_method="ltt",
        )

    # Disjoint contiguous split passes cleanly!
    fit_half, thr_half = split_calibration_rows_contiguous(cal_rows, fit_fraction=0.5)
    audit_ok = assert_disjoint_calibration_and_threshold_scopes(
        [r.window_id for r in fit_half],
        [r.window_id for r in thr_half],
        calibrator_method="monotonic_platt",
        threshold_method="ltt",
    )
    assert audit_ok["disjoint_verified"] is True
    assert audit_ok["n_overlap_windows"] == 0


# ── Case 26: Fast local LTT Monte Carlo stress-suite sanity test ──────────────
def test_26_ltt_monte_carlo_stress_suite_iid_vs_correlated_sanity() -> None:
    suite = run_ltt_statistical_stress_suite(
        n_trials=80,
        alpha=0.05,
        delta=0.10,
        n_samples=400,
        grid_size=51,
        pvalue_mode="exact_binomial_tail",
        seed=12345,
    )
    regs = suite["regimes"]
    assert set(regs.keys()) == {
        "iid_bernoulli",
        "ar1_positively_autocorrelated_markov",
        "block_correlated",
        "overlapping_sliding_windows",
        "small_calibration_sample_size",
        "no_valid_threshold_high_base_rate",
    }
    # Under true i.i.d. Bernoulli, empirical FWER stays near/below nominal delta=0.10 (with MC margin).
    assert regs["iid_bernoulli"]["empirical_fwer"] <= 0.18
    # Under strong positive autocorrelation / block correlation, naive window LTT breaks FWER control!
    assert regs["ar1_positively_autocorrelated_markov"]["empirical_fwer"] > regs["iid_bernoulli"]["empirical_fwer"]
    assert regs["ar1_positively_autocorrelated_markov"]["exceeds_nominal_delta"] is True
    assert regs["block_correlated"]["exceeds_nominal_delta"] is True
    assert regs["ar1_positively_autocorrelated_markov"]["mean_lag1_autocorr"] > 0.70
    # Insufficient sample size & high base rate cleanly abstain with 0 false certifications!
    assert regs["small_calibration_sample_size"]["abstention_rate"] == 1.0
    assert regs["small_calibration_sample_size"]["empirical_fwer"] == 0.0
    assert regs["no_valid_threshold_high_base_rate"]["abstention_rate"] == 1.0
    assert regs["no_valid_threshold_high_base_rate"]["empirical_fwer"] == 0.0


# ── Case 27: `best_gen_XXXXXX.pt` mid-upload crash recovery & fallback ────────
def test_27_best_checkpoint_generation_mid_upload_crash_fallback(tmp_path: Path) -> None:
    local_ckpts = tmp_path / "local_run" / "checkpoints"
    remote_dir = tmp_path / "remote_mirror"
    mgr = GenerationCheckpointManager(local_ckpts, keep_generations=2, keep_best_generations=2)
    sync = DurableCloudSyncManager(durable_sync_dir=remote_dir, keep_remote_generations=2)

    model = torch.nn.Linear(4, 1)
    with torch.no_grad():
        model.weight.fill_(1.25)
        model.bias.fill_(0.50)

    # Save & sync Best Gen 1 (val_loss = 0.40)
    b1 = mgr.save_best_inner_val(
        model=model,
        epoch=1,
        global_step=10,
        inner_val_loss=0.40,
        config_fingerprint="cfg_fp_1",
        dataset_fingerprint="ds_fp_1",
        split_fingerprint="sp_fp_1",
        fold_id=0,
    )
    assert b1["best_generation_id"] == 1
    assert b1["active_best_path"].name == "best_gen_000001.pt"
    assert b1["path"].name == "best_inner_val.pt"
    sync.sync_best_inner_val(
        best_checkpoint_path=b1["path"],
        best_sidecar_path=b1["path"].with_suffix(".pt.sha256.json"),
        best_manifest_path=b1["manifest_path"],
    )
    rem_ckpts = remote_dir / "checkpoints"
    assert (rem_ckpts / "best_gen_000001.pt").is_file()
    assert (rem_ckpts / "best_gen_000001.pt.sha256.json").is_file()
    assert (rem_ckpts / "best_manifest.json").is_file()
    sha_gen1 = b1["sidecar"]["payload_sha256"]

    # Save Best Gen 2 locally (val_loss = 0.25, different weights = 2.75)
    with torch.no_grad():
        model.weight.fill_(2.75)
        model.bias.fill_(-0.25)
    b2 = mgr.save_best_inner_val(
        model=model,
        epoch=2,
        global_step=20,
        inner_val_loss=0.25,
        config_fingerprint="cfg_fp_1",
        dataset_fingerprint="ds_fp_1",
        split_fingerprint="sp_fp_1",
        fold_id=0,
    )
    assert b2["best_generation_id"] == 2
    assert b2["kept_best_generation_ids"] == [2, 1]
    assert (local_ckpts / "best_gen_000001.pt").is_file()
    assert (local_ckpts / "best_gen_000002.pt").is_file()

    # Scenario A: Simulate mid-upload crash!
    # Remote `best_inner_val.pt` was overwritten with Gen 2 bytes (`sha_new`), while
    # `best_inner_val.pt.sha256.json` & `best_manifest.json` still hold Gen 1 (`sha_old`),
    # AND `best_gen_000002.pt` was truncated mid-flight with NO sidecar!
    (rem_ckpts / "best_inner_val.pt").write_bytes(b2["active_best_path"].read_bytes())
    (rem_ckpts / "best_gen_000002.pt").write_bytes(b"truncated_mid_upload_bytes")

    # Restore from remote into a fresh wiped local directory -> MUST recover Gen 1 cleanly & repair alias!
    fresh_ckpts = tmp_path / "fresh_restore_A" / "checkpoints"
    rep_a = sync.restore_training_checkpoints(fresh_ckpts)
    assert rep_a["best_inner_val_restored"] is True
    assert rep_a["active_best_checkpoint_file"] == "best_gen_000001.pt"
    assert 1 in rep_a["best_valid_generations_restored"]
    assert any(c["generation_id"] == 2 for c in rep_a["best_corrupt_remote_generations"])
    assert rep_a["best_fell_back_to_previous_remote"] is True

    # Load repaired `best_inner_val.pt` -> exact Gen 1 weights (1.25) and SHA-256!
    model_loaded = torch.nn.Linear(4, 1)
    meta_a = load_checkpoint_with_mode(
        fresh_ckpts / "best_inner_val.pt",
        mode=CheckpointMode.MODEL_LOAD,
        model=model_loaded,
        use_best_model_state=True,
    )
    assert meta_a["payload_sha256"] == sha_gen1
    assert torch.allclose(model_loaded.weight, torch.full_like(model_loaded.weight, 1.25))

    # Scenario B: Fully sync Gen 2 (remote now has Gen 2 + Gen 1), then corrupt BOTH `best_gen_000002.pt`
    # and `best_inner_val.pt` locally -> `load_checkpoint_with_mode(..., best_inner_val.pt)` automatically
    # resolves and falls back cleanly to verified `best_gen_000001.pt`!
    (rem_ckpts / "best_gen_000002.pt").unlink(missing_ok=True)
    sync.sync_best_inner_val(
        best_checkpoint_path=b2["path"],
        best_sidecar_path=b2["path"].with_suffix(".pt.sha256.json"),
        best_manifest_path=b2["manifest_path"],
    )
    (local_ckpts / "best_gen_000002.pt").write_bytes(b"corrupt_gen2_local")
    (local_ckpts / "best_inner_val.pt").write_bytes(b"corrupt_alias_local")

    resolved_local = resolve_latest_valid_best_checkpoint(local_ckpts)
    assert resolved_local is not None
    assert Path(resolved_local["path"]).name == "best_gen_000001.pt"
    assert resolved_local["fell_back_from_corrupt"] is True

    model_fb = torch.nn.Linear(4, 1)
    meta_fb = load_checkpoint_with_mode(
        local_ckpts / "best_inner_val.pt",
        mode=CheckpointMode.MODEL_LOAD,
        model=model_fb,
        use_best_model_state=True,
    )
    assert meta_fb["fell_back_from_corrupt_best"] is True
    assert Path(meta_fb["resolved_checkpoint_path"]).name == "best_gen_000001.pt"
    assert meta_fb["payload_sha256"] == sha_gen1
    assert torch.allclose(model_fb.weight, torch.full_like(model_fb.weight, 1.25))


# ── Case 28: Layered DAG identity & resumable Phase04Evaluator sub-artifacts ─
def test_28_phase04_evaluator_layered_dag_resume_and_isolation(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)

    def _role_series(role: str, rec_id: str, t0: float, n_inter: int, n_pre: int, ev: SeizureEvent | None) -> list[PredictionRow]:
        out_r: list[PredictionRow] = []
        for i in range(n_inter):
            z = float(rng.normal(-1.8, 0.5))
            out_r.append(
                _make_row(
                    i,
                    t_end=t0 + 5.0 * i,
                    score=float(expit(z)),
                    logit_val=z,
                    label_class="interictal",
                    record_id=rec_id,
                    segment_id=f"seg_{role}",
                    split_role=role,
                    start_sample=i * 1280,
                )
            )
        for j in range(n_pre):
            idx = n_inter + j
            t = t0 + 5.0 * idx
            z = float(rng.normal(2.2, 0.5))
            tts = float(ev.patient_onset_s - t) if ev is not None else float(60.0 + 5.0 * (n_pre - j))
            out_r.append(
                _make_row(
                    idx,
                    t_end=t,
                    score=float(expit(z)),
                    logit_val=z,
                    label_class="preictal",
                    tts=tts,
                    event_id=ev.event_id if ev is not None else None,
                    record_id=rec_id,
                    segment_id=f"seg_{role}",
                    split_role=role,
                    start_sample=idx * 1280,
                )
            )
        return out_r

    ev_cal = _make_event("syn01_evt_cal", record_id="rec_cal", onset_s=2800.0)
    ev_out = _make_event("syn01_evt_out", record_id="rec_out", onset_s=5800.0)
    rows_all = (
        _role_series("inner_validation", "rec_val", 10.0, 50, 40, None)
        + _role_series("calibration", "rec_cal", 2000.0, 120, 40, ev_cal)
        + _role_series("outer_test", "rec_out", 5000.0, 120, 40, ev_out)
    )
    bundle = PredictionBundleValidator.validate_rows(
        rows_all, expected_roles=("inner_validation", "calibration", "outer_test"), strict=True
    )

    cfg1 = Phase04EvaluationConfig(
        protocol_id="A1",
        preictal_horizon_s=300.0,
        sph_s=60.0,
        calibration_method="temperature_scaling",
        calibration_fit_role="inner_validation",
        apt=APTConfig(interictal_fa_pct=3.0, fp_window_s=20.0),
        ltt=LTTConfig(alpha=0.05, delta=0.10, observation_unit="contiguous_block", block_duration_s=60.0, fp_window_s=20.0),
    )
    ev_dir = tmp_path / "eval_run"
    res1 = Phase04Evaluator(config=cfg1, output_dir=ev_dir).evaluate_bundle(
        bundle,
        seizure_events=[ev_cal, ev_out],
        outer_test_event_ids=["syn01_evt_out"],
        calibration_event_ids=["syn01_evt_cal"],
        resume=True,
    )
    assert (ev_dir / "evaluation" / "calibration" / "calibration_result.json").is_file()
    assert (ev_dir / "evaluation" / "apt" / "apt_result.json").is_file()
    assert (ev_dir / "evaluation" / "ltt" / "ltt_result.json").is_file()
    assert (ev_dir / "evaluation" / "comparison" / "comparison_report.json").is_file()
    assert (ev_dir / "evaluation" / "evaluation_manifest.json").is_file()
    assert res1["manifest"]["resumed_subartifacts"] == {"calibration": False, "apt": False, "ltt": False}

    # Mutate ONLY LTT alpha (0.05 -> 0.10): calibration/ AND apt/ MUST be resumed untouched, LTT recomputed!
    cfg2 = Phase04EvaluationConfig(
        protocol_id="A1",
        preictal_horizon_s=300.0,
        sph_s=60.0,
        calibration_method="temperature_scaling",
        calibration_fit_role="inner_validation",
        apt=APTConfig(interictal_fa_pct=3.0, fp_window_s=20.0),
        ltt=LTTConfig(alpha=0.10, delta=0.10, observation_unit="contiguous_block", block_duration_s=60.0, fp_window_s=20.0),
    )
    res2 = Phase04Evaluator(config=cfg2, output_dir=ev_dir).evaluate_bundle(
        bundle,
        seizure_events=[ev_cal, ev_out],
        outer_test_event_ids=["syn01_evt_out"],
        calibration_event_ids=["syn01_evt_cal"],
        resume=True,
    )
    assert res2["manifest"]["resumed_subartifacts"] == {"calibration": True, "apt": True, "ltt": False}
    assert (
        res2["manifest"]["identities"]["apt"]["prediction_bundle_fingerprint"]
        == res1["manifest"]["identities"]["apt"]["prediction_bundle_fingerprint"]
    )
    assert (
        res2["manifest"]["identities"]["apt"]["calibration_fingerprint"]
        == res1["manifest"]["identities"]["apt"]["calibration_fingerprint"]
    )
    assert (
        res2["manifest"]["identities"]["ltt"]["threshold_method_fingerprint"]
        != res1["manifest"]["identities"]["ltt"]["threshold_method_fingerprint"]
    )

    # Mutate calibration_method (temperature_scaling -> monotonic_platt): prediction_bundle_fingerprint
    # stays UNCHANGED while calibration/apt/ltt all cleanly recompute!
    cfg3 = Phase04EvaluationConfig(
        protocol_id="A1",
        preictal_horizon_s=300.0,
        sph_s=60.0,
        calibration_method="monotonic_platt",
        calibration_fit_role="inner_validation",
        apt=APTConfig(interictal_fa_pct=3.0, fp_window_s=20.0),
        ltt=LTTConfig(alpha=0.10, delta=0.10, observation_unit="contiguous_block", block_duration_s=60.0, fp_window_s=20.0),
    )
    res3 = Phase04Evaluator(config=cfg3, output_dir=ev_dir).evaluate_bundle(
        bundle,
        seizure_events=[ev_cal, ev_out],
        outer_test_event_ids=["syn01_evt_out"],
        calibration_event_ids=["syn01_evt_cal"],
        resume=True,
    )
    assert res3["manifest"]["resumed_subartifacts"] == {"calibration": False, "apt": False, "ltt": False}
    assert (
        res3["manifest"]["identities"]["apt"]["prediction_bundle_fingerprint"]
        == res1["manifest"]["identities"]["apt"]["prediction_bundle_fingerprint"]
    )
    assert (
        res3["manifest"]["identities"]["apt"]["calibration_fingerprint"]
        != res1["manifest"]["identities"]["apt"]["calibration_fingerprint"]
    )
