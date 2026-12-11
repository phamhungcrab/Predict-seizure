"""Phase 04.1 hardening unit tests: LTT strict abstention, multi-fold aggregation, 11-field metadata & boundaries.

Covers all 4 mandatory Phase 04.1 hardening suites:
  1. LTT strict abstention vs optional heuristic fallback & conservative exchangeability gate.
  2. Fail-closed multi-fold aggregation (duplicate fold/event, protocol/model/seed/policy mixing,
     corrupt sidecar, PARTIAL vs COMPLETE coverage against CanonicalSplitReader for 5-fold A1 & 7-fold A0).
  3. Canonical 11-field prediction metadata validation (global timestamp shift, tts, event_id,
     segment_id, sample-span-to-timestamp mismatch, manifest identity checks).
  4. Final scientific metric boundary suite (SOP/SPH exact edges, onset < deactivation time,
     exact 900s refractory & gap reset, warm-up vs FA-onset eligible risk scope invariant,
     decision_step vs physical_recording_union hours, APT upper-ceiling ties, LTT partial blocks,
     overlapping multi-seizure prediction horizons, and explicit assumption/comparison metadata).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import expit, ndtr

from src.data.manifest import write_records_json, write_seizure_events_csv
from src.data.schema import ProtocolId, RecordMetadata, SeizureEvent
from src.data.splits import SplitConfig, generate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from src.evaluation.alarm_policy import AlarmPolicyConfig, DecoupledAlarmPolicy
from src.evaluation.apt import APTConfig, AdaptivePercentileThresholdSelector
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig, LearnThenTestThresholdSelector
from src.evaluation.metrics import (
    AggregationValidationError,
    evaluate_clinical_predictions,
    evaluate_legacy_v17_reference,
    validate_and_aggregate_fold_directories,
)
from src.evaluation.validator import (
    PredictionBundleValidator,
    PredictionRow,
    PredictionValidationError,
)
from src.training.split_reader import CanonicalSplitReader


def _row(
    idx: int,
    *,
    t_end: float,
    score: float = 0.1,
    logit_val: float | None = None,
    label_class: str = "interictal",
    continuous_target: float | None = None,
    tts: float = float("nan"),
    event_id: str | None = None,
    record_id: str = "h41_rec_001",
    segment_id: str = "seg_00",
    split_role: str = "outer_test",
    window_s: float = 10.0,
    step_s: float = 5.0,
    sfreq: float = 256.0,
    start_sample: int | None = None,
    window_id: str | None = None,
) -> PredictionRow:
    s_samp = int(round((t_end - window_s) * sfreq)) if start_sample is None else int(start_sample)
    if s_samp < 0:
        s_samp = idx * int(round(step_s * sfreq))
    e_samp = s_samp + int(round(window_s * sfreq))
    ct = 0.0 if label_class == "interictal" else (0.97 if label_class == "sph" else 0.65)
    if continuous_target is not None:
        ct = float(continuous_target)
    lv = float(logit_val) if logit_val is not None else float(math.log(max(score, 1e-6) / max(1.0 - score, 1e-6)))
    return PredictionRow(
        patient_id="h41",
        branch="branch_a",
        model_id="cnn_bilstm",
        experiment_id="phase04_1_hardening",
        fold_id=0,
        split_role=split_role,
        seed=42,
        dataset_fingerprint="ds_fp_h41",
        split_fingerprint="sp_fp_h41",
        checkpoint_fingerprint="ck_fp_h41",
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
        raw_logit=lv,
        raw_prediction=float(score),
    )


def _event(event_id: str, *, record_id: str, onset_s: float, offset_s: float | None = None) -> SeizureEvent:
    off = float(onset_s + 40.0) if offset_s is None else float(offset_s)
    return SeizureEvent(
        event_id=event_id,
        patient_id="h41",
        record_id=record_id,
        filename=f"{record_id}.edf",
        seizure_index_in_file=1,
        file_onset_s=float(onset_s),
        file_offset_s=off,
        patient_onset_s=float(onset_s),
        patient_offset_s=off,
        source="synthetic",
    )


# ==============================================================================
# TEST 1: LTT Strict Abstention Contract & Conservative Exchangeability Gate
# ==============================================================================
def test_01_ltt_strict_abstention_vs_heuristic_and_exchangeability_gate(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)

    # Generate 100 contiguous 20s blocks (4 windows/block = 400 interictal windows) with strong AR(1) rho ~ 0.90
    # scaled into [0.0, 0.35] so FST finds a finite candidate threshold < 1.0 even at alpha=0.10, delta=0.10 (N_min=22)!
    n_blocks = 100
    w_per_blk = 4
    n_win = n_blocks * w_per_blk
    eps = rng.standard_normal(n_win)
    z = np.empty(n_win, dtype=np.float64)
    z[0] = eps[0]
    for i in range(1, n_win):
        z[i] = 0.92 * z[i - 1] + math.sqrt(1.0 - 0.92**2) * eps[i]
    dep_scores = 0.35 * np.asarray(ndtr(z), dtype=np.float64)

    cal_rows = [
        _row(
            i,
            t_end=10.0 + 5.0 * i,
            score=float(dep_scores[i]),
            label_class="interictal",
            record_id="h41_cal",
            segment_id="seg_cal",
            split_role="calibration",
            start_sample=i * 1280,
        )
        for i in range(n_win)
    ]

    # 1A. Strict LTT (allow_heuristic_fallback=False): FST finds candidate, BUT dependence & unverified sampling
    # violate statistical assumptions -> MUST STRICTLY ABSTAIN (`inf`, `ABSTAINED`, 0 alarms)!
    strict_cfg = LTTConfig(
        alpha=0.10,
        delta=0.10,
        observation_unit="contiguous_block",
        block_duration_s=20.0,
        grid_size=101,
        allow_heuristic_fallback=False,
        assume_verified_exchangeable_sampling=False,
        fp_window_s=20.0,
    )
    res_strict = LearnThenTestThresholdSelector(strict_cfg).select(cal_rows)
    assert res_strict.n_risk_units == n_blocks >= res_strict.min_independent_units_info["min_units_active"]
    assert res_strict.fst_candidate_threshold is not None and math.isfinite(res_strict.fst_candidate_threshold)
    assert res_strict.statistical_assumptions_met is False
    assert res_strict.abstained is True
    assert math.isinf(res_strict.selected_score_threshold)
    assert res_strict.status == "ABSTAINED"
    assert res_strict.guarantee_status == "LTT_STRICT_ABSTAINED_ASSUMPTIONS_VIOLATED"
    assert res_strict.deployment_validity == "STRICT_ABSTAINED"
    assert "unverified_longitudinal_sampling_not_proven_exchangeable" in res_strict.guarantee_failure_reasons
    assert any("positive_temporal_autocorrelation" in r for r in res_strict.guarantee_failure_reasons)

    # 1B. Optional Heuristic LTT (allow_heuristic_fallback=True): uses finite candidate, NEVER claims CERTIFIED!
    heur_cfg = LTTConfig(
        alpha=0.10,
        delta=0.10,
        observation_unit="contiguous_block",
        block_duration_s=20.0,
        grid_size=101,
        allow_heuristic_fallback=True,
        assume_verified_exchangeable_sampling=False,
        fp_window_s=20.0,
    )
    res_heur = LearnThenTestThresholdSelector(heur_cfg).select(cal_rows)
    assert res_heur.abstained is False
    assert res_heur.selected_score_threshold == res_heur.fst_candidate_threshold
    assert res_heur.status == "HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED"
    assert res_heur.status != "CERTIFIED_CANDIDATE_FOUND"
    assert res_heur.guarantee_status == "LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE"
    assert res_heur.deployment_validity == "HEURISTIC_UNCERTIFIED"

    # 1C. Ljung-Box p > 0.05 (does NOT reject) on uncorrelated i.i.d. data with assume_verified_exchangeable_sampling=False:
    # STILL refuses CERTIFIED_CANDIDATE_FOUND and strictly abstains!
    iid_scores = rng.uniform(0.0, 0.30, size=n_win)
    iid_rows = [
        _row(
            i,
            t_end=10.0 + 5.0 * i,
            score=float(iid_scores[i]),
            label_class="interictal",
            record_id="h41_iid",
            segment_id="seg_iid",
            split_role="calibration",
            start_sample=i * 1280,
        )
        for i in range(n_win)
    ]
    res_unverified_iid = LearnThenTestThresholdSelector(strict_cfg).select(iid_rows)
    assert res_unverified_iid.dependence_diagnostics["ljung_box_p_value"] is not None
    assert res_unverified_iid.dependence_diagnostics["ljung_box_p_value"] >= 0.05
    assert (
        res_unverified_iid.dependence_diagnostics[
            "ljung_box_non_rejection_is_not_proof_of_independence_or_exchangeability"
        ]
        is True
    )
    assert res_unverified_iid.status == "ABSTAINED"
    assert res_unverified_iid.status != "CERTIFIED_CANDIDATE_FOUND"
    assert res_unverified_iid.guarantee_status == "LTT_STRICT_ABSTAINED_ASSUMPTIONS_VIOLATED"

    # 1D. Verified exchangeable synthetic benchmark (`assume_verified_exchangeable_sampling=True`) with clean i.i.d. blocks:
    # NOW and ONLY now may LTT emit CERTIFIED_CANDIDATE_FOUND!
    cert_cfg = LTTConfig(
        alpha=0.10,
        delta=0.10,
        observation_unit="contiguous_block",
        block_duration_s=20.0,
        grid_size=101,
        allow_heuristic_fallback=False,
        assume_verified_exchangeable_sampling=True,
        autocorr_warning_threshold=0.25,
        fp_window_s=20.0,
    )
    res_cert = LearnThenTestThresholdSelector(cert_cfg).select(iid_rows)
    assert res_cert.statistical_assumptions_met is True
    assert res_cert.abstained is False
    assert res_cert.status == "CERTIFIED_CANDIDATE_FOUND"
    assert res_cert.guarantee_status == "LTT_FORMAL_RISK_GUARANTEE_VERIFIED_SAMPLING"
    assert res_cert.deployment_validity == "FORMALLY_CERTIFIED_UNDER_VERIFIED_SAMPLING"

    # 1E. Verify Phase04Evaluator emits 0 alarms under Strict LTT AND distinct DAG fingerprints vs Heuristic LTT!
    val_rows = [
        _row(i, t_end=10.0 + 5.0 * i, score=0.2 if i < 20 else 0.85, label_class="interictal" if i < 20 else "preictal", record_id="h41_val", segment_id="seg_val", split_role="inner_validation", start_sample=i * 1280)
        for i in range(40)
    ]
    out_ev = _event("h41_evt_out", record_id="h41_out", onset_s=5000.0)
    out_rows = [
        _row(i, t_end=4700.0 + 5.0 * i, score=0.95, label_class="preictal" if (4700.0 + 5.0 * i) <= 4940.0 else "sph", tts=5000.0 - (4700.0 + 5.0 * i), event_id=out_ev.event_id, record_id="h41_out", segment_id="seg_out", split_role="outer_test", start_sample=i * 1280)
        for i in range(55)
    ]
    bundle = PredictionBundleValidator.validate_rows(
        val_rows + cal_rows + out_rows,
        expected_roles=("inner_validation", "calibration", "outer_test"),
        strict=True,
    )
    ev_strict_dir = tmp_path / "ev_strict"
    ev_heur_dir = tmp_path / "ev_heur"
    res_ev_strict = Phase04Evaluator(
        config=Phase04EvaluationConfig(
            protocol_id="A1",
            preictal_horizon_s=300.0,
            sph_s=60.0,
            calibration_method="raw_urgency",
            apt=APTConfig(fp_window_s=20.0),
            ltt=strict_cfg,
        ),
        output_dir=ev_strict_dir,
    ).evaluate_bundle(bundle, seizure_events=[out_ev], outer_test_event_ids=[out_ev.event_id])
    res_ev_heur = Phase04Evaluator(
        config=Phase04EvaluationConfig(
            protocol_id="A1",
            preictal_horizon_s=300.0,
            sph_s=60.0,
            calibration_method="raw_urgency",
            apt=APTConfig(fp_window_s=20.0),
            ltt=heur_cfg,
        ),
        output_dir=ev_heur_dir,
    ).evaluate_bundle(bundle, seizure_events=[out_ev], outer_test_event_ids=[out_ev.event_id])

    assert res_ev_strict["ltt"]["outer_test_evaluation"]["n_alarm_episodes_total"] == 0
    assert res_ev_strict["comparison"]["ltt_outer_test_summary"]["abstained"] is True
    assert "LTT_STRICT_ABSTAINED_ASSUMPTIONS_VIOLATED" in res_ev_strict["summary_markdown"]
    assert res_ev_heur["ltt"]["outer_test_evaluation"]["n_alarm_episodes_total"] >= 1
    assert (
        res_ev_strict["manifest"]["identities"]["ltt"]["threshold_method_fingerprint"]
        != res_ev_heur["manifest"]["identities"]["ltt"]["threshold_method_fingerprint"]
    )


# ==============================================================================
# TEST 2: Fail-Closed Multi-Fold Aggregation & Full A1 (5-fold) / A0 (7-fold) Coverage
# ==============================================================================
def _build_patient_protocol_workspace(
    tmp_path: Path,
    *,
    protocol: ProtocolId,
    seed: int = 42,
    experiment_id: str = "agg_exp",
    model_id: str = "cnn_bilstm",
    calibration_method: str = "raw_urgency",
    ltt_allow_heuristic: bool = False,
) -> tuple[CanonicalSplitReader, list[Path]]:
    """Build synthetic 12-record / 7-seizure patient producing 5 A1 cluster folds OR 7 A0 folds!"""
    rng = np.random.default_rng(seed + (100 if protocol == ProtocolId.A0_FILE_LOCAL else 0))
    # 7 seizure records + 5 pure interictal records.
    # For A1 cluster folds: place (rec0, rec1) contiguous (<120s gap -> cluster 1 of 2 events),
    # (rec2, rec3) contiguous -> cluster 2 of 2 events, and rec4, rec5, rec6 well-separated -> 3 singleton clusters!
    # Total A1 folds = 5 covering 7 seizures! Total A0 folds = 7 covering 7 seizures!
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []

    # Start offsets in seconds (120s per record, preictal_horizon_s=120s, sph_s=20s, post_ictal_s=15s):
    # rec 0 (0..120, sz@65..80, postictal@80..90), rec 1 (120..240, sz@35 -> patient_onset=155 -> preictal [95..140] crosses into rec 0 -> cluster {0,1}!)
    # rec 2 (2000..2120, sz@65..80), rec 3 (2120..2240, sz@35 -> cross-file preictal into rec 2 -> cluster {2,3}!)
    # rec 4 (4000..4120, sz@95 -> singleton)
    # rec 5 (6000..6120, sz@95 -> singleton)
    # rec 6 (8000..8120, sz@95 -> singleton)
    # rec 7..11 (10000, 12000, 14000, 16000, 18000 -> 5 pure interictal files)
    layout = [
        (0, 65.0),
        (120, 35.0),
        (2000, 65.0),
        (2120, 35.0),
        (4000, 95.0),
        (6000, 95.0),
        (8000, 95.0),
        (10000, None),
        (12000, None),
        (14000, None),
        (16000, None),
        (18000, None),
    ]
    ev_counter = 0
    for idx, (t_start_s, sz_file_on) in enumerate(layout):
        rec_id = f"syn7_rec_{idx + 1:02d}"
        hh = t_start_s // 3600
        mm = (t_start_s % 3600) // 60
        ss = t_start_s % 60
        end_s = t_start_s + 120
        eh = end_s // 3600
        em = (end_s % 3600) // 60
        es = end_s % 60
        has_sz = sz_file_on is not None
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id="syn7",
                filename=f"{rec_id}.edf",
                relative_path=f"syn7/{rec_id}.edf",
                byte_size=4096,
                sha256=f"{(idx + 50):064x}",
                edf_start_date="01.01.25",
                edf_start_time=f"{hh:02d}.{mm:02d}.{ss:02d}",
                edf_start_iso=f"2025-01-01T{hh:02d}:{mm:02d}:{ss:02d}+00:00",
                n_records=120,
                record_duration_s=1.0,
                edf_duration_s=120.0,
                sampling_rate_hz=256.0,
                n_samples=30720,
                n_raw_channels=4,
                raw_channel_names=("C0", "C1", "C2", "C3"),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{hh:02d}:{mm:02d}:{ss:02d}",
                summary_end_time=f"{eh:02d}:{em:02d}:{es:02d}",
                summary_duration_s=120.0,
                duration_mismatch_s=0.0,
                n_canonical_channels=4,
                channel_mapping_id="syn7_4ch",
            )
        )
        if has_sz:
            ev_counter += 1
            events.append(
                SeizureEvent(
                    event_id=f"syn7_evt_{ev_counter:02d}",
                    patient_id="syn7",
                    record_id=rec_id,
                    filename=f"{rec_id}.edf",
                    seizure_index_in_file=1,
                    file_onset_s=float(sz_file_on),
                    file_offset_s=float(sz_file_on + 15.0),
                )
            )

    root = tmp_path / f"ws_{protocol.value}_{experiment_id}_{seed}_{model_id}_{int(ltt_allow_heuristic)}"
    root.mkdir(parents=True, exist_ok=True)
    rec_json = root / "records.json"
    ev_csv = root / "events.csv"
    write_records_json(rec_json, records)
    write_seizure_events_csv(ev_csv, events)

    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    windows = index_windows(
        timeline,
        channel_mapping_id="syn7_4ch",
        config=LabelingConfig(
            window_s=10.0,
            step_s=5.0,
            preictal_horizon_s=60.0,
            sph_s=15.0,
            post_ictal_s=10.0,
            label_smooth=0.03,
            protocol=protocol,
        ),
    )
    split_man = generate_split_manifest(
        timeline,
        windows,
        SplitConfig(
            protocol=protocol,
            preictal_horizon_s=60.0,
            sph_s=15.0,
            post_ictal_s=10.0,
            split_seed=42,
        ),
    )
    sm_path = root / f"split_{protocol.value}.json"
    sm_path.write_text(json.dumps(split_man.to_dict(), indent=2), encoding="utf-8")

    reader = CanonicalSplitReader(
        split_manifest_path=sm_path,
        records_manifest_path=rec_json,
        seizure_events_path=ev_csv,
        window_s=10.0,
        step_s=5.0,
        label_smooth=0.03,
    )

    fold_dirs: list[Path] = []
    for fid in reader.available_fold_ids():
        fold = reader.load_fold(fid)
        rows: list[PredictionRow] = []
        for role in ("inner_validation", "calibration", "outer_test"):
            for s in fold.samples_for_role(role, sph_mode="countdown"):
                is_pos = s.label_class in ("preictal", "sph")
                z = float(rng.normal(2.0 if is_pos else -2.0, 0.5))
                rows.append(
                    PredictionRow(
                        patient_id=fold.patient_id,
                        branch="branch_a",
                        model_id=model_id,
                        experiment_id=experiment_id,
                        fold_id=fid,
                        split_role=role,
                        seed=seed,
                        dataset_fingerprint=fold.dataset_fingerprint,
                        split_fingerprint=fold.split_fingerprint,
                        checkpoint_fingerprint=f"{fid:064x}",  # distinct weights per fold!
                        window_id=s.window_id,
                        record_id=s.record_id,
                        segment_id=s.segment_id,
                        event_id=s.event_id,
                        window_start_sample=int(s.start_sample),
                        window_end_sample=int(s.end_sample),
                        patient_start_time=float(s.patient_start_time),
                        window_end_decision_time=float(s.patient_end_time),
                        continuous_target=float(s.label),
                        label_class=str(s.label_class),
                        tts=float(s.tts),
                        raw_logit=z,
                        raw_prediction=float(expit(z)),
                    )
                )
        bundle = PredictionBundleValidator.validate_rows(
            rows,
            split_fold=fold,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode="countdown",
            strict=True,
        )
        fdir = root / f"fold_{fid}"
        eval_cfg = Phase04EvaluationConfig(
            protocol_id=protocol.value,
            preictal_horizon_s=60.0,
            sph_s=15.0,
            calibration_method=calibration_method,
            calibration_fit_role="inner_validation",
            calibration_min_class_n=2,
            apt=APTConfig(interictal_fa_pct=5.0, min_interictal_samples=5, fp_window_s=15.0, suppression_s=20.0),
            ltt=LTTConfig(
                alpha=0.10,
                delta=0.10,
                observation_unit="contiguous_block",
                block_duration_s=20.0,
                grid_size=51,
                allow_heuristic_fallback=ltt_allow_heuristic,
                fp_window_s=15.0,
                suppression_s=20.0,
            ),
            run_legacy_v17_comparator=False,
        )
        Phase04Evaluator(config=eval_cfg, output_dir=fdir).evaluate_bundle(
            bundle,
            seizure_events=timeline.seizure_events,
            outer_test_event_ids=fold.role_event_ids["outer_test"],
            calibration_event_ids=fold.role_event_ids["calibration"],
            resume=False,
        )
        fold_dirs.append(fdir)

    return reader, fold_dirs


def test_02_multifold_aggregation_fail_closed_and_full_a1_a0_completeness(tmp_path: Path) -> None:
    reader_a1, dirs_a1 = _build_patient_protocol_workspace(tmp_path, protocol=ProtocolId.A1_TIMELINE_CROSS_FILE)
    reader_a0, dirs_a0 = _build_patient_protocol_workspace(tmp_path, protocol=ProtocolId.A0_FILE_LOCAL)
    assert len(dirs_a1) == 5, f"Expected 5 A1 cluster folds, got {len(dirs_a1)}"
    assert len(dirs_a0) == 7, f"Expected 7 A0 folds, got {len(dirs_a0)}"

    # 2A. Complete 5/5 A1 (7/7 events) & 7/7 A0 (7/7 events) -> COMPLETE + full patient!
    agg_a1 = validate_and_aggregate_fold_directories(
        dirs_a1,
        split_reader=reader_a1,
        method="apt",
        require_full_patient=True,
        compute_pooled_oof_ranking=True,
    )
    assert agg_a1["aggregation_status"] == "COMPLETE"
    assert agg_a1["is_full_patient_evaluation"] is True
    assert agg_a1["pooled"]["n_events"] == 7
    assert agg_a1["coverage_fraction_folds"] == 1.0
    assert agg_a1["coverage_fraction_events"] == 1.0
    assert agg_a1["coverage_fraction_outer_windows"] == 1.0
    assert agg_a1["pooled_out_of_fold_ranking"] is not None
    assert "score_scale_heterogeneity_warning" in agg_a1["pooled_out_of_fold_ranking"]

    agg_a0 = validate_and_aggregate_fold_directories(
        dirs_a0,
        split_reader=reader_a0,
        method="apt",
        require_full_patient=True,
    )
    assert agg_a0["aggregation_status"] == "COMPLETE"
    assert agg_a0["is_full_patient_evaluation"] is True
    assert agg_a0["pooled"]["n_events"] == 7
    assert len(agg_a0["included_fold_ids"]) == 7

    # 2B. Missing fold (1/5 A1) -> PARTIAL when allow_partial=True, REJECTED when require_full_patient=True!
    agg_partial = validate_and_aggregate_fold_directories(
        [dirs_a1[0]],
        split_reader=reader_a1,
        method="apt",
        allow_partial=True,
        require_full_patient=False,
    )
    assert agg_partial["aggregation_status"] == "PARTIAL"
    assert agg_partial["is_full_patient_evaluation"] is False
    assert agg_partial["scientific_scope_notice"] == "PARTIAL_PROGRESS_ONLY_NOT_FULL_PATIENT_PERFORMANCE"
    assert agg_partial["missing_fold_ids"] == [1, 2, 3, 4]
    assert agg_partial["coverage_fraction_folds"] == pytest.approx(0.2)
    with pytest.raises(AggregationValidationError, match="Incomplete multi-fold"):
        validate_and_aggregate_fold_directories(
            [dirs_a1[0]], split_reader=reader_a1, method="apt", require_full_patient=True
        )

    # 2C. Duplicate fold rejected!
    with pytest.raises(AggregationValidationError, match="Duplicate fold_id"):
        validate_and_aggregate_fold_directories([dirs_a1[0], dirs_a1[0]], split_reader=reader_a1, method="apt")

    # 2D. Mixed A0/A1 protocol rejected!
    with pytest.raises(AggregationValidationError, match="protocol_id"):
        validate_and_aggregate_fold_directories([dirs_a1[0], dirs_a0[1]], method="apt")

    # 2E. Mixed seed, model_id, and Strict LTT vs Heuristic LTT policy rejected!
    _, dirs_seed99 = _build_patient_protocol_workspace(
        tmp_path, protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, seed=99
    )
    with pytest.raises(AggregationValidationError, match="seed"):
        validate_and_aggregate_fold_directories([dirs_a1[0], dirs_seed99[1]], method="apt")

    _, dirs_other_model = _build_patient_protocol_workspace(
        tmp_path, protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, model_id="eegnet_v2"
    )
    with pytest.raises(AggregationValidationError, match="model_id"):
        validate_and_aggregate_fold_directories([dirs_a1[0], dirs_other_model[1]], method="apt")

    _, dirs_heur_ltt = _build_patient_protocol_workspace(
        tmp_path, protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, ltt_allow_heuristic=True
    )
    with pytest.raises(AggregationValidationError, match="method_config"):
        validate_and_aggregate_fold_directories([dirs_a1[0], dirs_heur_ltt[1]], method="ltt")

    # 2F. Duplicate outer_test event_id across folds rejected (even with distinct fold_id)!
    dup_ev_dir = tmp_path / "dup_event_fold"
    dup_ev_root = dup_ev_dir / "evaluation"
    import shutil
    shutil.copytree(dirs_a1[1] / "evaluation", dup_ev_root)
    # Inject fold 0's first event_id into fold 1's apt_result.json and recompute sidecars/manifest so only event dup triggers!
    f0_ev_id = json.loads((dirs_a1[0] / "evaluation" / "apt" / "apt_result.json").read_text(encoding="utf-8"))[
        "outer_test_evaluation"
    ]["event_ledger"][0]["event_id"]
    apt_p = dup_ev_root / "apt" / "apt_result.json"
    apt_obj = json.loads(apt_p.read_text(encoding="utf-8"))
    apt_obj["outer_test_evaluation"]["event_ledger"][0]["event_id"] = f0_ev_id
    from src.evaluation.validator import sha256_file, write_verified_json_artifact
    write_verified_json_artifact(apt_p, apt_obj, identity_fingerprints=apt_obj["identity"])
    man_p = dup_ev_root / "evaluation_manifest.json"
    man_obj = json.loads(man_p.read_text(encoding="utf-8"))
    man_obj["files"]["apt/apt_result.json"] = {
        "byte_size": int(apt_p.stat().st_size),
        "sha256": sha256_file(apt_p),
    }
    sc_p = dup_ev_root / "apt" / "apt_result.json.sha256.json"
    man_obj["files"]["apt/apt_result.json.sha256.json"] = {
        "byte_size": int(sc_p.stat().st_size),
        "sha256": sha256_file(sc_p),
    }
    man_p.write_text(json.dumps(man_obj, indent=2), encoding="utf-8")
    with pytest.raises(AggregationValidationError, match="Duplicate outer_test seizure event_id"):
        validate_and_aggregate_fold_directories([dirs_a1[0], dup_ev_dir], method="apt")

    # 2G. Corrupt SHA-256 sidecar rejected fail-closed!
    corrupt_dir = tmp_path / "corrupt_sidecar_fold"
    shutil.copytree(dirs_a1[2] / "evaluation", corrupt_dir / "evaluation")
    (corrupt_dir / "evaluation" / "apt" / "apt_result.json.sha256.json").write_text(
        json.dumps({"sha256": "0" * 64, "byte_size": 1}), encoding="utf-8"
    )
    with pytest.raises(AggregationValidationError, match="mismatch"):
        validate_and_aggregate_fold_directories([corrupt_dir], method="apt")


# ==============================================================================
# TEST 3: Canonical 11-Field Prediction Metadata Validator
# ==============================================================================
def test_03_eleven_field_canonical_metadata_validator(tmp_path: Path) -> None:
    reader, _ = _build_patient_protocol_workspace(tmp_path, protocol=ProtocolId.A1_TIMELINE_CROSS_FILE)
    fold0 = reader.load_fold(0)

    def _canonical_rows() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for role in ("inner_validation", "calibration", "outer_test"):
            for s in fold0.samples_for_role(role, sph_mode="countdown"):
                out.append(
                    {
                        "patient_id": fold0.patient_id,
                        "branch": "branch_a",
                        "model_id": "cnn_bilstm",
                        "experiment_id": "meta_test",
                        "fold_id": 0,
                        "split_role": role,
                        "seed": 42,
                        "dataset_fingerprint": fold0.dataset_fingerprint,
                        "split_fingerprint": fold0.split_fingerprint,
                        "checkpoint_fingerprint": "a" * 64,
                        "window_id": s.window_id,
                        "record_id": s.record_id,
                        "segment_id": s.segment_id,
                        "event_id": "" if s.event_id is None else s.event_id,
                        "window_start_sample": int(s.start_sample),
                        "window_end_sample": int(s.end_sample),
                        "patient_start_time": float(s.patient_start_time),
                        "window_end_decision_time": float(s.patient_end_time),
                        "continuous_target": float(s.label),
                        "label_class": s.label_class,
                        "tts": None if math.isnan(float(s.tts)) else float(s.tts),
                        "raw_logit": 0.1,
                        "raw_prediction": float(expit(0.1)),
                    }
                )
        return out

    # 3A. Valid canonical metadata passes!
    valid_bundle = PredictionBundleValidator.validate_rows(
        _canonical_rows(),
        split_fold=fold0,
        expected_roles=("inner_validation", "calibration", "outer_test"),
        sph_mode="countdown",
        strict=True,
    )
    assert valid_bundle.status == "COMPLETE"

    # 3B. Global shifted timestamps (+300s on EVERY row — still strictly monotonic!) REJECTED!
    shifted = _canonical_rows()
    for r in shifted:
        r["patient_start_time"] += 300.0
        r["window_end_decision_time"] += 300.0
    with pytest.raises(PredictionValidationError, match="patient_start_time mismatch"):
        PredictionBundleValidator.validate_rows(shifted, split_fold=fold0, strict=True)

    # 3C. Wrong tts REJECTED!
    bad_tts = _canonical_rows()
    pre_idx = next(i for i, r in enumerate(bad_tts) if r["tts"] is not None)
    bad_tts[pre_idx]["tts"] += 5.0
    with pytest.raises(PredictionValidationError, match="tts mismatch"):
        PredictionBundleValidator.validate_rows(bad_tts, split_fold=fold0, strict=True)

    # 3D. Wrong event_id REJECTED!
    bad_ev = _canonical_rows()
    ev_idx = next(i for i, r in enumerate(bad_ev) if r["event_id"] != "")
    bad_ev[ev_idx]["event_id"] = "wrong_evt_99"
    with pytest.raises(PredictionValidationError, match="event_id mismatch"):
        PredictionBundleValidator.validate_rows(bad_ev, split_fold=fold0, strict=True)

    # 3E. Wrong segment_id REJECTED!
    bad_seg = _canonical_rows()
    bad_seg[0]["segment_id"] = "corrupted_seg_99"
    with pytest.raises(PredictionValidationError, match="segment_id mismatch"):
        PredictionBundleValidator.validate_rows(bad_seg, split_fold=fold0, strict=True)

    # 3F. Sample-index-to-timestamp span mismatch REJECTED!
    bad_span = _canonical_rows()
    bad_span[0]["window_end_decision_time"] = bad_span[0]["patient_start_time"] + 12.5
    with pytest.raises(PredictionValidationError, match="Sample-span-to-timestamp mismatch"):
        PredictionBundleValidator.validate_rows(bad_span, split_fold=fold0, strict=True)


# ==============================================================================
# TEST 4: Comprehensive Scientific Metric Boundaries, Ties, Blocks & Horizons
# ==============================================================================
def test_04_metric_boundaries_warmup_ties_partial_blocks_and_overlapping_horizons() -> None:
    # 4A. Exact SOP/SPH boundaries: T_preictal=1800.0s, SPH=60.0s, seizure at t_sz=3000.0s!
    # Valid TP onset interval = [1200.0, 2940.0].
    #   - onset at t=1195.0 (TTS=1805.0 > 1800.0) -> FA + FN_MISS
    #   - onset at t=1200.0 (TTS=1800.0 == T_preictal) -> TP (warning=1800.0s)
    #   - onset at t=2940.0 (TTS=60.0 == SPH) -> TP (warning=60.0s)
    #   - onset at t=2945.0 (TTS=55.0 < SPH) -> FN_LATE
    ev_b = _event("b_evt", record_id="h41_rec_001", onset_s=3000.0)

    def _run_onset_at(target_onset_t: float) -> dict[str, Any]:
        # Build windows around target_onset_t (fp_window_s=10s -> W=2, fp_thr_on=0.50 -> 1 window triggers!).
        ts = np.arange(1180.0, 3000.0, 5.0)
        sc = np.full(len(ts), 0.1, dtype=np.float64)
        rows_b: list[PredictionRow] = []
        for i, t in enumerate(ts):
            if math.isclose(float(t), target_onset_t, abs_tol=1e-6):
                sc[i] = 0.95
            tts = 3000.0 - float(t)
            if 60.0 <= tts <= 1800.0:
                lc, eid = "preictal", ev_b.event_id
            elif 0.0 < tts < 60.0:
                lc, eid = "sph", ev_b.event_id
            else:
                lc, eid, tts = "interictal", None, float("nan")
            rows_b.append(_row(i, t_end=float(t), score=float(sc[i]), label_class=lc, tts=tts, event_id=eid, start_sample=i * 1280))
        pol = AlarmPolicyConfig(score_threshold=0.5, fp_thr_on=0.50, fp_thr_off=0.25, fp_window_s=10.0, step_s=5.0, suppression_s=0.0)
        return evaluate_clinical_predictions(rows_b, sc, events=[ev_b], alarm_policy_config=pol, preictal_horizon_s=1800.0, sph_s=60.0)

    r_1805 = _run_onset_at(1195.0)
    assert r_1805["tp"] == 0 and r_1805["fn_miss"] == 1 and r_1805["fa_episodes"] == 1
    r_1800 = _run_onset_at(1200.0)
    assert r_1800["tp"] == 1 and r_1800["fa_episodes"] == 0 and r_1800["warning_times_s"] == [1800.0]
    r_60 = _run_onset_at(2940.0)
    assert r_60["tp"] == 1 and r_60["fa_episodes"] == 0 and r_60["warning_times_s"] == [60.0]
    r_55 = _run_onset_at(2945.0)
    assert r_55["tp"] == 0 and r_55["fn_late"] == 1 and r_55["fa_episodes"] == 0

    # 4B. onset_decision_time < deactivation_decision_time for hysteresis_drop, recording_gap, and stream_end!
    # Also verify exact 900s refractory boundary: (t_deact, t_deact + 900s] suppressed, t_deact + 905s eligible!
    pol_900 = AlarmPolicyConfig(score_threshold=0.5, fp_thr_on=0.50, fp_thr_off=0.25, fp_window_s=10.0, step_s=5.0, suppression_s=900.0)
    # 200 windows (t = 10..1005): fire at idx=1 (t=15s), stay ON at idx=2 (t=20s), deactivate at idx=3 (t=25s -> t_deact=25s).
    # Suppressed steps = 180 -> idx 4..183 (t=30..925s = t_deact + 900s!). idx=184 (t=930s = t_deact + 905s) eligible!
    ts_ref = np.array([10.0 + 5.0 * i for i in range(200)], dtype=np.float64)
    sc_ref = np.full(200, 0.1, dtype=np.float64)
    sc_ref[1] = 0.95  # onset at idx=1 (t=15), fp[1]=0.5, fp[2]=0.5 (hold), fp[3]=0.0 -> deactivates at idx=3 (t=25)!
    sc_ref[183] = 0.95  # t=925s == t_deact + 900s -> STILL SUPPRESSED!
    sc_ref[184] = 0.95  # t=930s == t_deact + 905s -> ELIGIBLE -> fires!
    out_900 = DecoupledAlarmPolicy(pol_900).apply(sc_ref, ts_ref)
    ep0 = out_900.episodes[0]
    assert ep0.onset_decision_time == 15.0
    assert ep0.last_active_decision_time == 20.0
    assert ep0.deactivation_decision_time == 25.0
    assert ep0.onset_decision_time < ep0.deactivation_decision_time
    assert ep0.termination_reason == "hysteresis_drop"
    assert bool(out_900.suppressed[183]) is True and out_900.alarm[183] == 0
    assert bool(out_900.suppressed[184]) is False and out_900.alarm[184] == 1

    # Gap & stream_end termination_reason + strict onset < deactivation!
    t_gap = np.array([10.0, 15.0, 20.0, 200.0, 205.0], dtype=np.float64)
    s_gap = np.array([0.1, 0.95, 0.95, 0.1, 0.95], dtype=np.float64)
    out_gap = DecoupledAlarmPolicy(
        AlarmPolicyConfig(score_threshold=0.5, fp_thr_on=0.50, fp_thr_off=0.25, fp_window_s=10.0, step_s=5.0, suppression_s=0.0)
    ).apply(s_gap, t_gap)
    assert out_gap.episodes[0].termination_reason == "recording_gap"
    assert out_gap.episodes[0].deactivation_decision_time == 25.0 > out_gap.episodes[0].onset_decision_time
    assert out_gap.episodes[1].termination_reason == "stream_end"
    assert out_gap.episodes[1].deactivation_decision_time == 210.0 > out_gap.episodes[1].onset_decision_time

    # 4C. Monitored duration basis (`decision_step_intervals` vs `physical_recording_union_hours`, NEVER n * window_s!)
    # Two contiguous segments of 10 windows each separated by a 500s gap (window_s=10s, step_s=5s):
    #   Seg 1: [0,10], [5,15], ..., [45,55] -> union = 55s; step-intervals = 10 * 5 = 50s
    #   Seg 2: [555,565], ..., [600,610] -> union = 55s; step-intervals = 10 * 5 = 50s
    #   Total: actual_monitored_hours = 100/3600 (NOT 20*10=200/3600!), physical_union = 110/3600!
    rows_dur = [
        *[_row(i, t_end=10.0 + 5.0 * i, score=0.1, segment_id="seg_0", start_sample=i * 1280) for i in range(10)],
        *[_row(10 + i, t_end=565.0 + 5.0 * i, score=0.1, segment_id="seg_1", start_sample=(10 + i) * 1280) for i in range(10)],
    ]
    sc_dur = np.full(20, 0.1, dtype=np.float64)
    sc_dur[5] = 0.95  # 6th window in seg_0 (W=6, fp_on=0.50 -> min_warmup=3 -> idx 0,1 impossible!)
    sc_dur[6] = 0.95
    sc_dur[7] = 0.95  # onset at idx=7 -> FA #1
    pol_w6 = AlarmPolicyConfig(score_threshold=0.5, fp_thr_on=0.50, fp_thr_off=0.25, fp_window_s=30.0, step_s=5.0, suppression_s=0.0)
    res_dur = evaluate_clinical_predictions(rows_dur, sc_dur, events=[], alarm_policy_config=pol_w6)
    assert res_dur["exposure_duration_basis"] == "decision_step_intervals"
    assert res_dur["actual_monitored_hours"] == pytest.approx(100.0 / 3600.0, abs=1e-12)
    assert res_dur["physical_recording_union_hours"] == pytest.approx(110.0 / 3600.0, abs=1e-12)
    assert res_dur["actual_monitored_hours"] < (20.0 * 10.0 / 3600.0)
    assert res_dur["fa_onset_scope_invariant_verified"] is True
    # Fixed-denominator warm-up steps (idx 0, 1 in seg_0 and idx 10, 11 in seg_1) are EXCLUDED from alarm_eligible_interictal_hours,
    # while FA onset step idx=7 IS INCLUDED!
    out_w6 = DecoupledAlarmPolicy(pol_w6).apply_to_rows(rows_dur, scores=sc_dur)
    assert list(out_w6.onset_eligible[:3]) == [False, False, True]
    assert list(out_w6.onset_eligible[10:13]) == [False, False, True]
    assert bool(out_w6.onset_eligible[7]) is True

    # 4D. Zero exposure -> NaN (no 1e-8 fake explosion) & disclaimers present!
    res_zero = evaluate_clinical_predictions(
        [_row(0, t_end=10.0, score=0.9, label_class="preictal")],
        np.array([0.9]),
        events=[],
        alarm_policy_config=pol_w6,
    )
    assert math.isnan(res_zero["far_per_h"]) and math.isnan(res_zero["far_eligible_per_h"])
    assert "statistical_assumptions_disclaimer" in res_zero["clopper_pearson"]
    assert "statistical_assumptions_disclaimer" in res_zero["snyder_chance_tests"]
    v17_ref = evaluate_legacy_v17_reference(
        rows_dur, sc_dur, thr_on=0.5, thr_off=0.25, fp_window_s=30.0, suppression_s=0.0, step_s=5.0
    )
    assert (
        v17_ref["comparison_scope"]
        == "legacy_v17_module_8_9_evaluation_logic_applied_to_A1_predictions_not_original_29_edf_DOCX_reproduction"
    )

    # 4E. APT upper-ceiling percentile tie pile-up audit!
    # 70% at 0.1, 30% tied at ceiling 0.9 -> 97th percentile == 0.9 == max -> weak >= fires on 30% (>25%)!
    tie_scores = np.array([0.1] * 70 + [0.9] * 30, dtype=np.float64)
    tie_rows = [
        _row(i, t_end=10.0 + 5.0 * i, score=float(tie_scores[i]), label_class="interictal", split_role="calibration", start_sample=i * 1280)
        for i in range(100)
    ]
    apt_abstain = AdaptivePercentileThresholdSelector(
        APTConfig(interictal_fa_pct=3.0, min_interictal_samples=30, tie_policy="abstain_on_upper_ceiling_collapse")
    ).select(tie_rows)
    assert apt_abstain.abstained is True
    assert math.isinf(apt_abstain.selected_score_threshold)
    assert "upper_ceiling_tie_collapse" in (apt_abstain.abstention_reason or "")
    assert apt_abstain.tie_count_at_threshold == 30
    assert apt_abstain.strict_gt_exceedance_rate == 0.0
    assert apt_abstain.weak_ge_exceedance_rate == pytest.approx(0.30)

    apt_allow = AdaptivePercentileThresholdSelector(
        APTConfig(interictal_fa_pct=3.0, min_interictal_samples=30, tie_policy="allow_ties_with_warning")
    ).select(tie_rows)
    assert apt_allow.abstained is False
    assert apt_allow.selected_score_threshold == pytest.approx(0.9)

    # 4F. LTT partial/unequal trailing blocks audit!
    # 2 full 100s blocks (20 windows each) + 1 trailing 15s sliver (3 windows) = 43 windows!
    blk_rows = [
        _row(i, t_end=10.0 + 5.0 * i, score=0.1, label_class="interictal", split_role="calibration", start_sample=i * 1280)
        for i in range(43)
    ]
    ltt_drop = LearnThenTestThresholdSelector(
        LTTConfig(
            alpha=0.10,
            delta=0.10,
            observation_unit="contiguous_block",
            block_duration_s=100.0,
            partial_block_policy="drop_under_min_fraction",
            min_block_duration_fraction=0.5,
        )
    ).select(blk_rows)
    assert ltt_drop.n_partial_blocks_dropped == 1
    assert ltt_drop.n_risk_units == 2
    assert ltt_drop.block_duration_stats["dropped_block_durations_s"] == [15.0]

    ltt_retain = LearnThenTestThresholdSelector(
        LTTConfig(
            alpha=0.10,
            delta=0.10,
            observation_unit="contiguous_block",
            block_duration_s=100.0,
            partial_block_policy="retain_all_with_warning",
            min_block_duration_fraction=0.5,
        )
    ).select(blk_rows)
    assert ltt_retain.n_partial_blocks_dropped == 0
    assert ltt_retain.n_risk_units == 3
    assert "unequal_partial_block_durations_bias_unweighted_risk" in ltt_retain.guarantee_failure_reasons

    # 4G. Overlapping multi-seizure prediction horizons!
    # e1 at 2000s (valid [200, 1940]), e2 at 2400s (valid [600, 2340]); single alarm onset at t=1500s overlaps BOTH!
    ev1 = _event("ov_evt_1", record_id="h41_rec_001", onset_s=2000.0)
    ev2 = _event("ov_evt_2", record_id="h41_rec_001", onset_s=2400.0)
    ts_ov = np.arange(1480.0, 2400.0, 5.0)
    sc_ov = np.full(len(ts_ov), 0.1, dtype=np.float64)
    sc_ov[4] = 0.95  # t=1500.0s -> onset at 1500.0s with W=2, fp_on=0.50!
    rows_ov = [
        _row(i, t_end=float(t), score=float(sc_ov[i]), label_class="preictal", tts=2000.0 - float(t) if t <= 2000 else 2400.0 - float(t), start_sample=i * 1280)
        for i, t in enumerate(ts_ov)
    ]
    pol_ov = AlarmPolicyConfig(score_threshold=0.5, fp_thr_on=0.50, fp_thr_off=0.25, fp_window_s=10.0, step_s=5.0, suppression_s=0.0)

    res_consume = evaluate_clinical_predictions(
        rows_ov,
        sc_ov,
        events=[ev1, ev2],
        alarm_policy_config=pol_ov,
        preictal_horizon_s=1800.0,
        sph_s=60.0,
        multi_seizure_horizon_policy="consume_earliest_unpredicted",
    )
    assert res_consume["tp"] == 1
    assert res_consume["fn_miss"] == 1
    assert res_consume["alarm_episode_ledger"][0]["matched_tp_event_ids"] == ["ov_evt_1"]
    assert res_consume["alarm_episode_ledger"][0]["overlapping_horizon_event_ids"] == ["ov_evt_1", "ov_evt_2"]

    res_credit_all = evaluate_clinical_predictions(
        rows_ov,
        sc_ov,
        events=[ev1, ev2],
        alarm_policy_config=pol_ov,
        preictal_horizon_s=1800.0,
        sph_s=60.0,
        multi_seizure_horizon_policy="credit_all_overlapping",
    )
    assert res_credit_all["tp"] == 2
    assert res_credit_all["fn_miss"] == 0
    assert res_credit_all["alarm_episode_ledger"][0]["matched_tp_event_ids"] == ["ov_evt_1", "ov_evt_2"]
