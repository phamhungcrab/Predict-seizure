"""Clinical seizure-prediction event metrics, Event/Alarm Ledgers, Snyder chance tests & v17 comparator (Phase 04).

Implements strict Winterhalder (2003) / Maiwald (2004) / Snyder (2008) / Kuhlmann (2018) evaluation:
  1. Ground-truth seizures loaded explicitly from canonical `SeizureEvent` metadata so events with
     zero eligible preictal coverage are ALWAYS retained in the Event Ledger (`FN_MISS`, never omitted).
  2. Strict fixed-SOP alarm-onset matching (`AUD-23` fixed):
       - An alarm episode with onset `t_on` predicts seizure `e` (`TP`) iff
         `t_sz - T_preictal <= t_on <= t_sz - SPH` (within the same `record_id` for `A0`, or across
         the full patient timeline for `A1`).
       - Too-early alarms (`t_on < t_sz - T_preictal`), even if dragging across the SOP boundary,
         have their fixed SOP expire before `t_sz` and are scored as `FA` on interictal onset
         (defeating the always-on cheat!).
       - Onset inside `(t_sz - SPH, t_sz]` with no prior valid `TP` -> `FN_LATE`; else `FN_MISS`.
  3. Uncompressed Alarm Episode Ledger (never compresses via `alarm[inter_mask]` which merges
     discontiguous interictal false alarms separated by preictal windows).
  4. Explicit exposure metrics (`actual_monitored_hours`, `interictal_exposure_hours`,
     `alarm_eligible_interictal_hours`, `far_per_h` = `NaN` when exposure == 0 with ZERO `1e-8` hack,
     `far_eligible_per_h`, `tiw_interictal`, `tiw_overall`).
  5. Separated window ranking metrics (`roc_auc`, `average_precision` AP, `pr_auc_trapezoidal`).
  6. Exact `Clopper-Pearson 95% CI`, `Snyder (2008)` Poisson chance p-value AND `TIW`-matched
     duty-cycle Binomial chance p-value, plus pooled multi-fold aggregation.
  7. `evaluate_legacy_v17_reference(...)` reproducing `pipeline_3e_v17` Module 8/9 for exact diffs.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as scipy_beta, binom as scipy_binom
from sklearn.metrics import auc as sklearn_auc, average_precision_score, precision_recall_curve, roc_auc_score

from src.data.schema import LabelClass, SeizureEvent
from src.evaluation.alarm_policy import AlarmEpisode, AlarmPolicyConfig, AlarmPolicyOutput, DecoupledAlarmPolicy
from src.evaluation.validator import PredictionRow, sha256_canonical_json, sha256_file

EXCLUDED_WINDOW_CLASSES: frozenset[str] = frozenset(
    {LabelClass.ICTAL.value, LabelClass.POSTICTAL.value, LabelClass.EXCLUDED.value}
)

MULTI_SEIZURE_HORIZON_POLICIES: frozenset[str] = frozenset(
    {"consume_earliest_unpredicted", "credit_all_overlapping"}
)

CLOPPER_PEARSON_ASSUMPTIONS_DISCLAIMER: str = (
    "Exact Clopper-Pearson binomial CI assumes independent Bernoulli seizure-detection trials "
    "with homogeneous detection probability; on small single-patient cohorts (e.g., N=7 seizures "
    "with intra-patient clustering), intervals are wide and descriptive."
)

SNYDER_ASSUMPTIONS_DISCLAIMER: str = (
    "Snyder (2008) Poisson and TIW chance tests assume a stationary memoryless random predictor "
    "independent of circadian/sleep-stage seizure risk; non-stationarity or seizure clustering "
    "violates homogeneity, so p-values serve as minimum necessary chance baselines, not clinical proof."
)


class AggregationValidationError(ValueError):
    """Raised fail-closed whenever multi-fold evaluation aggregation violates integrity or compatibility."""


@dataclass(frozen=True)
class EventLedgerEntry:
    """One ground-truth seizure event row in the canonical clinical Event Ledger."""

    event_id: str
    record_id: str
    patient_onset_s: float
    patient_offset_s: float
    preictal_window_start_s: float
    sph_start_s: float
    outcome: str  # "TP" | "FN_LATE" | "FN_MISS"
    warning_time_s: float | None
    first_valid_alarm_episode_id: int | None
    first_valid_alarm_onset_s: float | None
    first_valid_alarm_record_id: str | None
    late_alarm_episode_ids: tuple[int, ...]
    has_eligible_preictal_coverage: bool
    n_eligible_preictal_windows: int
    n_preictal_continuity_segments: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "record_id": self.record_id,
            "patient_onset_s": float(self.patient_onset_s),
            "patient_offset_s": float(self.patient_offset_s),
            "preictal_window_start_s": float(self.preictal_window_start_s),
            "sph_start_s": float(self.sph_start_s),
            "outcome": self.outcome,
            "warning_time_s": self.warning_time_s,
            "first_valid_alarm_episode_id": self.first_valid_alarm_episode_id,
            "first_valid_alarm_onset_s": self.first_valid_alarm_onset_s,
            "first_valid_alarm_record_id": self.first_valid_alarm_record_id,
            "late_alarm_episode_ids": list(self.late_alarm_episode_ids),
            "has_eligible_preictal_coverage": bool(self.has_eligible_preictal_coverage),
            "n_eligible_preictal_windows": int(self.n_eligible_preictal_windows),
            "n_preictal_continuity_segments": int(self.n_preictal_continuity_segments),
        }


@dataclass(frozen=True)
class AlarmEpisodeLedgerEntry:
    """One uncompressed alarm episode row classified strictly by its onset decision time."""

    episode_id: int
    classification: str  # "TP" | "LATE_SPH" | "FA"
    start_idx: int
    end_idx: int
    onset_decision_time: float
    last_active_decision_time: float
    deactivation_decision_time: float
    termination_reason: str
    duration_s: float
    n_active_windows: int
    onset_record_id: str
    onset_segment_id: str
    onset_window_id: str
    onset_label_class: str
    matched_tp_event_ids: tuple[str, ...]
    matched_late_event_ids: tuple[str, ...]
    overlapping_horizon_event_ids: tuple[str, ...]
    deactivated_by_gap: bool
    dragged_across_preictal_boundary: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": int(self.episode_id),
            "classification": self.classification,
            "start_idx": int(self.start_idx),
            "end_idx": int(self.end_idx),
            "onset_decision_time": float(self.onset_decision_time),
            "last_active_decision_time": float(self.last_active_decision_time),
            "deactivation_decision_time": float(self.deactivation_decision_time),
            "termination_reason": self.termination_reason,
            "duration_s": float(self.duration_s),
            "n_active_windows": int(self.n_active_windows),
            "onset_record_id": self.onset_record_id,
            "onset_segment_id": self.onset_segment_id,
            "onset_window_id": self.onset_window_id,
            "onset_label_class": self.onset_label_class,
            "matched_tp_event_ids": list(self.matched_tp_event_ids),
            "matched_late_event_ids": list(self.matched_late_event_ids),
            "overlapping_horizon_event_ids": list(self.overlapping_horizon_event_ids),
            "deactivated_by_gap": bool(self.deactivated_by_gap),
            "dragged_across_preictal_boundary": bool(self.dragged_across_preictal_boundary),
        }


def clopper_pearson_ci(tp: int, n_events: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson `(1 - alpha)` Binomial confidence interval for `tp / n_events`."""
    if int(n_events) <= 0:
        return float("nan"), float("nan")
    k = int(tp)
    n = int(n_events)
    if not (0 <= k <= n):
        raise ValueError(f"Invalid Clopper-Pearson inputs: tp={k}, n_events={n}")
    half = float(alpha) / 2.0
    lo = 0.0 if k == 0 else float(scipy_beta.ppf(half, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy_beta.ppf(1.0 - half, k + 1, n - k))
    return lo, hi


def binomial_upper_tail_inclusive(k: int, n: int, p: float) -> float:
    """Exact one-sided upper tail `P(X >= k)` for `X ~ Binomial(n, p)`."""
    if n <= 0:
        return float("nan")
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    prob = min(1.0, max(0.0, float(p)))
    if prob <= 0.0:
        return 0.0
    if prob >= 1.0:
        return 1.0
    return float(min(1.0, max(0.0, float(scipy_binom.sf(int(k) - 1, int(n), prob)))))


def compute_snyder_chance_tests(
    *,
    tp: int,
    n_events: int,
    far_per_h: float,
    sop_s: float,
    tiw_interictal: float,
) -> dict[str, Any]:
    """Compute both Snyder (2008) Poisson FAR*SOP chance test and TIW-matched Binomial chance test."""
    if int(n_events) <= 0:
        return {
            "sop_s": float(sop_s),
            "sop_h": float(sop_s) / 3600.0,
            "snyder_poisson_p_sz": float("nan"),
            "snyder_poisson_p_value": float("nan"),
            "beats_chance_poisson_0_05": None,
            "snyder_tiw_p_sz": float("nan"),
            "snyder_tiw_p_value": float("nan"),
            "beats_chance_tiw_0_05": None,
            "statistical_assumptions_disclaimer": SNYDER_ASSUMPTIONS_DISCLAIMER,
        }
    if float(sop_s) <= 0.0:
        raise ValueError(f"sop_s must be > 0, got {sop_s}")

    sop_h = float(sop_s) / 3600.0
    if math.isfinite(float(far_per_h)) and float(far_per_h) >= 0.0:
        p_sz_poisson = 1.0 - math.exp(-float(far_per_h) * sop_h)
        p_val_poisson = binomial_upper_tail_inclusive(int(tp), int(n_events), p_sz_poisson)
        beats_poisson: bool | None = bool(p_val_poisson < 0.05)
    else:
        p_sz_poisson = float("nan")
        p_val_poisson = float("nan")
        beats_poisson = None

    if math.isfinite(float(tiw_interictal)):
        p_sz_tiw = min(1.0, max(0.0, float(tiw_interictal)))
        p_val_tiw = binomial_upper_tail_inclusive(int(tp), int(n_events), p_sz_tiw)
        beats_tiw: bool | None = bool(p_val_tiw < 0.05)
    else:
        p_sz_tiw = float("nan")
        p_val_tiw = float("nan")
        beats_tiw = None

    return {
        "sop_s": float(sop_s),
        "sop_h": sop_h,
        "snyder_poisson_p_sz": p_sz_poisson,
        "snyder_poisson_p_value": p_val_poisson,
        "beats_chance_poisson_0_05": beats_poisson,
        "snyder_tiw_p_sz": p_sz_tiw,
        "snyder_tiw_p_value": p_val_tiw,
        "beats_chance_tiw_0_05": beats_tiw,
        "statistical_assumptions_disclaimer": SNYDER_ASSUMPTIONS_DISCLAIMER,
    }


def compute_window_ranking_metrics(
    rows: Sequence[PredictionRow],
    scores: np.ndarray,
    *,
    sph_mode: str = "exclude",
) -> dict[str, Any]:
    """Compute window-level ROC-AUC, exact step-wise Average Precision (AP), and trapezoidal PR-AUC."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(s) != len(rows):
        raise ValueError(f"scores length ({len(s)}) != rows length ({len(rows)}).")

    y_list: list[int] = []
    s_list: list[float] = []
    for idx, r in enumerate(rows):
        if r.label_class in EXCLUDED_WINDOW_CLASSES:
            continue
        if r.label_class == LabelClass.SPH.value and sph_mode == "exclude":
            continue
        is_pos = (
            r.label_class == LabelClass.PREICTAL.value
            or (r.label_class == LabelClass.SPH.value and sph_mode != "exclude")
        )
        y_list.append(1 if is_pos else 0)
        s_list.append(float(s[idx]))

    y_arr = np.asarray(y_list, dtype=np.int32)
    s_arr = np.asarray(s_list, dtype=np.float64)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))

    if n_pos == 0 or n_neg == 0:
        return {
            "sph_mode": sph_mode,
            "n_ranked_windows": int(len(y_arr)),
            "n_positive_windows": n_pos,
            "n_negative_windows": n_neg,
            "roc_auc": float("nan"),
            "average_precision": float("nan"),
            "pr_auc_trapezoidal": float("nan"),
        }

    roc = float(roc_auc_score(y_arr, s_arr))
    ap = float(average_precision_score(y_arr, s_arr))
    prec, rec, _ = precision_recall_curve(y_arr, s_arr)
    pr_trap = float(sklearn_auc(rec, prec))
    return {
        "sph_mode": sph_mode,
        "n_ranked_windows": int(len(y_arr)),
        "n_positive_windows": n_pos,
        "n_negative_windows": n_neg,
        "roc_auc": roc,
        "average_precision": ap,
        "pr_auc_trapezoidal": pr_trap,
    }


def _episode_matches_event_tp(
    ep: AlarmEpisode,
    ev: SeizureEvent,
    *,
    preictal_horizon_s: float,
    sph_s: float,
    protocol_id: str,
    tol_s: float = 1e-6,
) -> bool:
    if protocol_id == "A0" and ep.onset_record_id != ev.record_id:
        return False
    t_sz = float(ev.patient_onset_s)
    t_on = float(ep.onset_decision_time)
    return (t_sz - float(preictal_horizon_s) - tol_s) <= t_on <= (t_sz - float(sph_s) + tol_s)


def _episode_matches_event_late(
    ep: AlarmEpisode,
    ev: SeizureEvent,
    *,
    sph_s: float,
    protocol_id: str,
    tol_s: float = 1e-6,
) -> bool:
    if protocol_id == "A0" and ep.onset_record_id != ev.record_id:
        return False
    t_sz = float(ev.patient_onset_s)
    t_on = float(ep.onset_decision_time)
    return (t_sz - float(sph_s) + tol_s) < t_on <= (t_sz + tol_s)


def _compute_physical_recording_union_hours(rows: Sequence[PredictionRow]) -> float:
    """Compute exact union duration of `[patient_start_time, window_end_decision_time]` without double-counting overlap or bridging gaps."""
    if not rows:
        return 0.0
    intervals = sorted(
        (float(r.patient_start_time), float(r.window_end_decision_time))
        for r in rows
        if float(r.window_end_decision_time) > float(r.patient_start_time)
    )
    if not intervals:
        return 0.0
    total_s = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e + 1e-9:
            if e > cur_e:
                cur_e = e
        else:
            total_s += cur_e - cur_s
            cur_s, cur_e = s, e
    total_s += cur_e - cur_s
    return float(total_s) / 3600.0


def _time_matches_event_tp_or_late(
    *,
    record_id: str,
    decision_time: float,
    ev: SeizureEvent,
    preictal_horizon_s: float,
    protocol_id: str,
    tol_s: float = 1e-6,
) -> bool:
    if protocol_id == "A0" and record_id != ev.record_id:
        return False
    t_sz = float(ev.patient_onset_s)
    return (t_sz - float(preictal_horizon_s) - tol_s) <= float(decision_time) <= (t_sz + tol_s)


def evaluate_clinical_predictions(
    rows: Sequence[PredictionRow],
    scores: np.ndarray,
    *,
    events: Sequence[SeizureEvent],
    alarm_policy_config: AlarmPolicyConfig,
    protocol_id: str = "A1",
    preictal_horizon_s: float = 1800.0,
    sph_s: float = 60.0,
    window_ranking_sph_mode: str = "exclude",
    multi_seizure_horizon_policy: str = "consume_earliest_unpredicted",
    tol_s: float = 1e-6,
) -> dict[str, Any]:
    """Evaluate predictions under strict fixed-SOP alarm-onset matching and explicit ledgers."""
    proto = str(protocol_id).strip().upper()
    if proto not in ("A0", "A1"):
        raise ValueError(f"Unsupported protocol_id={protocol_id!r}; expected 'A0' or 'A1'.")
    if multi_seizure_horizon_policy not in MULTI_SEIZURE_HORIZON_POLICIES:
        raise ValueError(
            f"Unsupported multi_seizure_horizon_policy={multi_seizure_horizon_policy!r}; "
            f"expected one of {sorted(MULTI_SEIZURE_HORIZON_POLICIES)}."
        )
    sop_s = float(preictal_horizon_s) - float(sph_s)
    if sop_s <= 0.0:
        raise ValueError(
            f"SOP = preictal_horizon_s ({preictal_horizon_s}) - sph_s ({sph_s}) must be > 0."
        )

    score_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(score_arr) != len(rows):
        raise ValueError(f"scores length ({len(score_arr)}) != rows length ({len(rows)}).")
    if len(score_arr) > 0 and not np.all(np.isfinite(score_arr)):
        raise ValueError("Non-finite prediction scores supplied to evaluate_clinical_predictions.")

    # Ensure alarm policy record-boundary reset aligns with protocol (A0 resets per record, A1 carries across contiguous files).
    eff_policy_cfg = AlarmPolicyConfig(
        score_threshold=alarm_policy_config.score_threshold,
        fp_thr_on=alarm_policy_config.fp_thr_on,
        fp_thr_off=alarm_policy_config.fp_thr_off,
        fp_window_s=alarm_policy_config.fp_window_s,
        step_s=alarm_policy_config.step_s,
        suppression_s=alarm_policy_config.suppression_s,
        suppression_anchor=alarm_policy_config.suppression_anchor,
        gap_factor=alarm_policy_config.gap_factor,
        fp_warmup_policy=alarm_policy_config.fp_warmup_policy,
        reset_on_record_boundary=(proto == "A0") or bool(alarm_policy_config.reset_on_record_boundary),
    )

    policy = DecoupledAlarmPolicy(eff_policy_cfg)
    policy_out: AlarmPolicyOutput = policy.apply_to_rows(rows, scores=score_arr)
    alarm = policy_out.alarm
    onset_eligible = policy_out.onset_eligible
    breaks = policy_out.segment_breaks

    ordered_events = sorted(events, key=lambda e: (float(e.patient_onset_s), str(e.event_id)))
    step_s = float(eff_policy_cfg.step_s)
    gap_limit = float(eff_policy_cfg.gap_factor) * step_s

    # Build continuity segment index per row for preictal segment counting.
    cont_seg_idx = np.cumsum(breaks.astype(np.int64)) if len(breaks) > 0 else np.zeros(0, dtype=np.int64)

    # 1. Classify every uncompressed alarm episode strictly by its onset decision time.
    episode_ledger: list[AlarmEpisodeLedgerEntry] = []
    tp_episodes_by_event: dict[str, list[AlarmEpisode]] = {ev.event_id: [] for ev in ordered_events}
    late_episodes_by_event: dict[str, list[AlarmEpisode]] = {ev.event_id: [] for ev in ordered_events}

    for ep in policy_out.episodes:
        candidate_tp_events: list[SeizureEvent] = []
        matched_late: list[str] = []
        for ev in ordered_events:
            if _episode_matches_event_tp(
                ep,
                ev,
                preictal_horizon_s=preictal_horizon_s,
                sph_s=sph_s,
                protocol_id=proto,
                tol_s=tol_s,
            ):
                candidate_tp_events.append(ev)
            elif _episode_matches_event_late(
                ep,
                ev,
                sph_s=sph_s,
                protocol_id=proto,
                tol_s=tol_s,
            ):
                matched_late.append(ev.event_id)
                late_episodes_by_event[ev.event_id].append(ep)

        overlapping_ids = (
            tuple(ev.event_id for ev in candidate_tp_events)
            if len(candidate_tp_events) > 1
            else ()
        )

        matched_tp: list[str] = []
        if candidate_tp_events:
            if multi_seizure_horizon_policy == "credit_all_overlapping":
                for ev in candidate_tp_events:
                    matched_tp.append(ev.event_id)
                    tp_episodes_by_event[ev.event_id].append(ep)
            else:
                # "consume_earliest_unpredicted": one alarm episode credits at most the earliest
                # unpredicted seizure whose horizon it enters (preventing free credit for later seizures).
                unpredicted = [ev for ev in candidate_tp_events if not tp_episodes_by_event[ev.event_id]]
                chosen_ev = unpredicted[0] if unpredicted else candidate_tp_events[0]
                matched_tp.append(chosen_ev.event_id)
                tp_episodes_by_event[chosen_ev.event_id].append(ep)

        if matched_tp:
            ep_cls = "TP"
        elif matched_late:
            ep_cls = "LATE_SPH"
        else:
            ep_cls = "FA"

        spanned_classes = {rows[k].label_class for k in range(ep.start_idx, ep.end_idx)}
        dragged = (ep_cls == "FA") and bool(
            spanned_classes & {LabelClass.PREICTAL.value, LabelClass.SPH.value}
        )

        episode_ledger.append(
            AlarmEpisodeLedgerEntry(
                episode_id=ep.episode_id,
                classification=ep_cls,
                start_idx=ep.start_idx,
                end_idx=ep.end_idx,
                onset_decision_time=ep.onset_decision_time,
                last_active_decision_time=ep.last_active_decision_time,
                deactivation_decision_time=ep.deactivation_decision_time,
                termination_reason=ep.termination_reason,
                duration_s=ep.duration_s,
                n_active_windows=ep.n_active_windows,
                onset_record_id=ep.onset_record_id,
                onset_segment_id=ep.onset_segment_id,
                onset_window_id=ep.onset_window_id,
                onset_label_class=ep.onset_label_class,
                matched_tp_event_ids=tuple(matched_tp),
                matched_late_event_ids=tuple(matched_late),
                overlapping_horizon_event_ids=overlapping_ids,
                deactivated_by_gap=ep.deactivated_by_gap,
                dragged_across_preictal_boundary=dragged,
            )
        )

    # 2. Build canonical Event Ledger retaining ALL ground-truth events (even with 0 eligible windows!).
    event_ledger: list[EventLedgerEntry] = []
    tp = 0
    fn_late = 0
    fn_miss = 0
    warn_times: list[float] = []
    events_without_coverage = 0

    for ev in ordered_events:
        t_sz = float(ev.patient_onset_s)
        pre_start = t_sz - float(preictal_horizon_s)
        sph_start = t_sz - float(sph_s)

        elig_indices: list[int] = []
        for idx, r in enumerate(rows):
            if proto == "A0" and r.record_id != ev.record_id:
                continue
            if r.label_class != LabelClass.PREICTAL.value:
                continue
            t_dec = float(r.window_end_decision_time)
            if (pre_start - tol_s) <= t_dec <= (sph_start + tol_s):
                if r.event_id is None or r.event_id == "" or r.event_id == ev.event_id:
                    elig_indices.append(idx)

        n_elig = len(elig_indices)
        has_cov = n_elig > 0
        if not has_cov:
            events_without_coverage += 1

        # Count distinct gap-interrupted preictal continuity segments for this event.
        if n_elig == 0:
            n_pre_segs = 0
        else:
            n_pre_segs = 1
            for k in range(1, n_elig):
                i_prev = elig_indices[k - 1]
                i_cur = elig_indices[k]
                dt_pre = float(rows[i_cur].window_end_decision_time - rows[i_prev].window_end_decision_time)
                if cont_seg_idx[i_cur] != cont_seg_idx[i_prev] or dt_pre > gap_limit:
                    n_pre_segs += 1

        valid_eps = sorted(tp_episodes_by_event[ev.event_id], key=lambda x: x.onset_decision_time)
        late_eps = sorted(late_episodes_by_event[ev.event_id], key=lambda x: x.onset_decision_time)

        if valid_eps:
            first_ep = valid_eps[0]
            w_time = float(t_sz - first_ep.onset_decision_time)
            tp += 1
            warn_times.append(w_time)
            event_ledger.append(
                EventLedgerEntry(
                    event_id=ev.event_id,
                    record_id=ev.record_id,
                    patient_onset_s=t_sz,
                    patient_offset_s=float(ev.patient_offset_s),
                    preictal_window_start_s=pre_start,
                    sph_start_s=sph_start,
                    outcome="TP",
                    warning_time_s=w_time,
                    first_valid_alarm_episode_id=first_ep.episode_id,
                    first_valid_alarm_onset_s=first_ep.onset_decision_time,
                    first_valid_alarm_record_id=first_ep.onset_record_id,
                    late_alarm_episode_ids=tuple(e.episode_id for e in late_eps),
                    has_eligible_preictal_coverage=has_cov,
                    n_eligible_preictal_windows=n_elig,
                    n_preictal_continuity_segments=n_pre_segs,
                )
            )
        elif late_eps:
            fn_late += 1
            event_ledger.append(
                EventLedgerEntry(
                    event_id=ev.event_id,
                    record_id=ev.record_id,
                    patient_onset_s=t_sz,
                    patient_offset_s=float(ev.patient_offset_s),
                    preictal_window_start_s=pre_start,
                    sph_start_s=sph_start,
                    outcome="FN_LATE",
                    warning_time_s=None,
                    first_valid_alarm_episode_id=None,
                    first_valid_alarm_onset_s=None,
                    first_valid_alarm_record_id=None,
                    late_alarm_episode_ids=tuple(e.episode_id for e in late_eps),
                    has_eligible_preictal_coverage=has_cov,
                    n_eligible_preictal_windows=n_elig,
                    n_preictal_continuity_segments=n_pre_segs,
                )
            )
        else:
            fn_miss += 1
            event_ledger.append(
                EventLedgerEntry(
                    event_id=ev.event_id,
                    record_id=ev.record_id,
                    patient_onset_s=t_sz,
                    patient_offset_s=float(ev.patient_offset_s),
                    preictal_window_start_s=pre_start,
                    sph_start_s=sph_start,
                    outcome="FN_MISS",
                    warning_time_s=None,
                    first_valid_alarm_episode_id=None,
                    first_valid_alarm_onset_s=None,
                    first_valid_alarm_record_id=None,
                    late_alarm_episode_ids=(),
                    has_eligible_preictal_coverage=has_cov,
                    n_eligible_preictal_windows=n_elig,
                    n_preictal_continuity_segments=n_pre_segs,
                )
            )

    # 3. Explicit exposure, FA onset-eligible scope invariant, FAR/h (ZERO 1e-8!), TIW, ranking & Snyder.
    n_events = len(ordered_events)
    sensitivity = float(tp) / float(n_events) if n_events > 0 else float("nan")
    ci_lo, ci_hi = clopper_pearson_ci(tp, n_events, alpha=0.05)

    inter_mask = np.asarray([r.label_class == LabelClass.INTERICTAL.value for r in rows], dtype=bool)
    outside_seizure_horizon_mask = np.zeros(len(rows), dtype=bool)
    for idx, r in enumerate(rows):
        if r.label_class in EXCLUDED_WINDOW_CLASSES:
            continue
        in_any_horizon = any(
            _time_matches_event_tp_or_late(
                record_id=r.record_id,
                decision_time=r.window_end_decision_time,
                ev=ev,
                preictal_horizon_s=preictal_horizon_s,
                protocol_id=proto,
                tol_s=tol_s,
            )
            for ev in ordered_events
        )
        outside_seizure_horizon_mask[idx] = not in_any_horizon

    n_total = len(rows)
    n_inter = int(np.sum(inter_mask))

    actual_monitored_hours = float(n_total) * step_s / 3600.0
    physical_recording_union_hours = _compute_physical_recording_union_hours(rows)
    interictal_exposure_hours = float(n_inter) * step_s / 3600.0

    if n_total > 0:
        elig_inter_mask = inter_mask & onset_eligible & outside_seizure_horizon_mask
        alarm_eligible_interictal_hours = float(np.sum(elig_inter_mask)) * step_s / 3600.0
        tiw_overall = float(np.mean(alarm == 1))
        tiw_interictal = float(np.mean(alarm[inter_mask] == 1)) if n_inter > 0 else float("nan")
    else:
        elig_inter_mask = np.zeros(0, dtype=bool)
        alarm_eligible_interictal_hours = 0.0
        tiw_overall = float("nan")
        tiw_interictal = float("nan")

    # Mathematical numerator/denominator scope invariant: every FA episode's onset step MUST be onset_eligible
    # and outside any ground-truth seizure prediction/SPH horizon (and in elig_inter_mask when interictal).
    for ep_entry in episode_ledger:
        if ep_entry.classification == "FA":
            s_i = ep_entry.start_idx
            if not (bool(onset_eligible[s_i]) and bool(outside_seizure_horizon_mask[s_i])):
                raise AssertionError(
                    f"FA episode #{ep_entry.episode_id} start_idx={s_i} violated eligible FA-onset scope invariant!"
                )
            if ep_entry.onset_label_class == LabelClass.INTERICTAL.value and not bool(elig_inter_mask[s_i]):
                raise AssertionError(
                    f"Interictal FA episode #{ep_entry.episode_id} start_idx={s_i} missing from alarm_eligible_interictal_hours!"
                )

    fa_episodes = sum(1 for ep in episode_ledger if ep.classification == "FA")
    far_per_h = (
        float(fa_episodes) / interictal_exposure_hours
        if interictal_exposure_hours > 0.0
        else float("nan")
    )
    far_eligible_per_h = (
        float(fa_episodes) / alarm_eligible_interictal_hours
        if alarm_eligible_interictal_hours > 0.0
        else float("nan")
    )

    snyder = compute_snyder_chance_tests(
        tp=tp,
        n_events=n_events,
        far_per_h=far_per_h,
        sop_s=sop_s,
        tiw_interictal=tiw_interictal,
    )
    ranking = compute_window_ranking_metrics(
        rows,
        score_arr,
        sph_mode=window_ranking_sph_mode,
    )

    return {
        "protocol_id": proto,
        "preictal_horizon_s": float(preictal_horizon_s),
        "sph_s": float(sph_s),
        "sop_s": float(sop_s),
        "step_s": step_s,
        "exposure_duration_basis": "decision_step_intervals",
        "multi_seizure_horizon_policy": multi_seizure_horizon_policy,
        "alarm_policy_config": eff_policy_cfg.to_dict(),
        "n_windows_total": n_total,
        "n_interictal_windows": n_inter,
        "n_events": n_events,
        "events_without_eligible_coverage": events_without_coverage,
        "tp": tp,
        "fn_late": fn_late,
        "fn_miss": fn_miss,
        "sensitivity": sensitivity,
        "clopper_pearson_95_ci": [ci_lo, ci_hi],
        "clopper_pearson": {
            "alpha": 0.05,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "statistical_assumptions_disclaimer": CLOPPER_PEARSON_ASSUMPTIONS_DISCLAIMER,
        },
        "warning_times_s": warn_times,
        "n_warning_times": len(warn_times),
        "median_warning_time_s": float(np.median(warn_times)) if warn_times else float("nan"),
        "mean_warning_time_s": float(np.mean(warn_times)) if warn_times else float("nan"),
        "min_warning_time_s": float(np.min(warn_times)) if warn_times else float("nan"),
        "max_warning_time_s": float(np.max(warn_times)) if warn_times else float("nan"),
        "n_alarm_episodes_total": len(episode_ledger),
        "fa_episodes": fa_episodes,
        "actual_monitored_hours": actual_monitored_hours,
        "physical_recording_union_hours": physical_recording_union_hours,
        "interictal_exposure_hours": interictal_exposure_hours,
        "alarm_eligible_interictal_hours": alarm_eligible_interictal_hours,
        "fa_onset_scope_invariant_verified": True,
        "far_per_h": far_per_h,
        "far_eligible_per_h": far_eligible_per_h,
        "tiw_interictal": tiw_interictal,
        "tiw_overall": tiw_overall,
        "window_ranking": ranking,
        "roc_auc": ranking["roc_auc"],
        "average_precision": ranking["average_precision"],
        "pr_auc_trapezoidal": ranking["pr_auc_trapezoidal"],
        "snyder_chance_tests": snyder,
        "event_ledger": [e.to_dict() for e in event_ledger],
        "alarm_episode_ledger": [e.to_dict() for e in episode_ledger],
    }


def aggregate_fold_evaluations(
    fold_results: Sequence[Mapping[str, Any]],
    *,
    sop_s: float | None = None,
) -> dict[str, Any]:
    """Pool event-level clinical metrics across folds cleanly (never naively averaging A1 cluster sensitivities)."""
    if not fold_results:
        raise ValueError("fold_results must be non-empty.")

    eff_sop_s = float(sop_s) if sop_s is not None else float(fold_results[0].get("sop_s", 1740.0))

    total_tp = sum(int(r["tp"]) for r in fold_results)
    total_fn_late = sum(int(r["fn_late"]) for r in fold_results)
    total_fn_miss = sum(int(r["fn_miss"]) for r in fold_results)
    total_events = sum(int(r["n_events"]) for r in fold_results)
    total_uncovered = sum(int(r.get("events_without_eligible_coverage", 0)) for r in fold_results)
    total_fa = sum(int(r["fa_episodes"]) for r in fold_results)
    total_mon_h = sum(float(r["actual_monitored_hours"]) for r in fold_results)
    total_phys_h = sum(
        float(r.get("physical_recording_union_hours", r["actual_monitored_hours"]))
        for r in fold_results
    )
    total_inter_h = sum(float(r["interictal_exposure_hours"]) for r in fold_results)
    total_elig_h = sum(float(r["alarm_eligible_interictal_hours"]) for r in fold_results)

    all_warns: list[float] = [
        float(w) for r in fold_results for w in r.get("warning_times_s", []) if math.isfinite(float(w))
    ]

    pooled_sens = float(total_tp) / float(total_events) if total_events > 0 else float("nan")
    pooled_far = float(total_fa) / total_inter_h if total_inter_h > 0.0 else float("nan")
    pooled_far_elig = float(total_fa) / total_elig_h if total_elig_h > 0.0 else float("nan")

    # Exposure-weighted pooled TIW.
    tiw_inter_num = 0.0
    tiw_inter_den = 0.0
    tiw_all_num = 0.0
    tiw_all_den = 0.0
    for r in fold_results:
        ih = float(r["interictal_exposure_hours"])
        ti = r.get("tiw_interictal")
        if ih > 0.0 and ti is not None and math.isfinite(float(ti)):
            tiw_inter_num += float(ti) * ih
            tiw_inter_den += ih
        mh = float(r["actual_monitored_hours"])
        ta = r.get("tiw_overall")
        if mh > 0.0 and ta is not None and math.isfinite(float(ta)):
            tiw_all_num += float(ta) * mh
            tiw_all_den += mh

    pooled_tiw_inter = tiw_inter_num / tiw_inter_den if tiw_inter_den > 0.0 else float("nan")
    pooled_tiw_all = tiw_all_num / tiw_all_den if tiw_all_den > 0.0 else float("nan")

    ci_lo, ci_hi = clopper_pearson_ci(total_tp, total_events, alpha=0.05)
    snyder = compute_snyder_chance_tests(
        tp=total_tp,
        n_events=total_events,
        far_per_h=pooled_far,
        sop_s=eff_sop_s,
        tiw_interictal=pooled_tiw_inter,
    )

    def _dist_summary(vals: Sequence[float | None]) -> dict[str, Any]:
        finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if not finite:
            return {"n_valid_folds": 0, "values": [], "mean": float("nan"), "std": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
        arr = np.asarray(finite, dtype=np.float64)
        return {
            "n_valid_folds": len(finite),
            "values": finite,
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {
        "n_folds": len(fold_results),
        "pooling_policy": "event_and_exposure_pooled_primary_never_unweighted_cluster_mean",
        "exposure_duration_basis": "decision_step_intervals",
        "pooled": {
            "tp": total_tp,
            "fn_late": total_fn_late,
            "fn_miss": total_fn_miss,
            "n_events": total_events,
            "events_without_eligible_coverage": total_uncovered,
            "sensitivity": pooled_sens,
            "clopper_pearson_95_ci": [ci_lo, ci_hi],
            "clopper_pearson": {
                "alpha": 0.05,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "statistical_assumptions_disclaimer": CLOPPER_PEARSON_ASSUMPTIONS_DISCLAIMER,
            },
            "fa_episodes": total_fa,
            "actual_monitored_hours": total_mon_h,
            "physical_recording_union_hours": total_phys_h,
            "interictal_exposure_hours": total_inter_h,
            "alarm_eligible_interictal_hours": total_elig_h,
            "far_per_h": pooled_far,
            "far_eligible_per_h": pooled_far_elig,
            "tiw_interictal": pooled_tiw_inter,
            "tiw_overall": pooled_tiw_all,
            "median_warning_time_s": float(np.median(all_warns)) if all_warns else float("nan"),
            "mean_warning_time_s": float(np.mean(all_warns)) if all_warns else float("nan"),
            "min_warning_time_s": float(np.min(all_warns)) if all_warns else float("nan"),
            "max_warning_time_s": float(np.max(all_warns)) if all_warns else float("nan"),
            "warning_times_s": all_warns,
            "snyder_chance_tests": snyder,
        },
        "per_fold_distributions": {
            "sensitivity": _dist_summary([r.get("sensitivity") for r in fold_results]),
            "far_per_h": _dist_summary([r.get("far_per_h") for r in fold_results]),
            "tiw_interictal": _dist_summary([r.get("tiw_interictal") for r in fold_results]),
            "roc_auc": _dist_summary([r.get("roc_auc") for r in fold_results]),
            "average_precision": _dist_summary([r.get("average_precision") for r in fold_results]),
            "pr_auc_trapezoidal": _dist_summary([r.get("pr_auc_trapezoidal") for r in fold_results]),
        },
    }


def _verify_json_sidecar_strict(artifact_path: Path, *, label: str) -> dict[str, Any]:
    """Verify an evaluation artifact against its `.sha256.json` sidecar fail-closed."""
    sidecar_path = artifact_path.with_name(f"{artifact_path.name}.sha256.json")
    if not artifact_path.is_file():
        raise AggregationValidationError(f"Missing required {label} artifact: {artifact_path}")
    if not sidecar_path.is_file():
        raise AggregationValidationError(f"Missing required {label} SHA-256 sidecar: {sidecar_path}")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AggregationValidationError(f"Corrupt {label} sidecar '{sidecar_path}': {exc}") from exc
    if not isinstance(sidecar, Mapping):
        raise AggregationValidationError(f"Malformed {label} sidecar '{sidecar_path}'.")
    act_size = int(artifact_path.stat().st_size)
    exp_size = int(sidecar.get("byte_size", -1))
    if act_size != exp_size:
        raise AggregationValidationError(
            f"Byte-size mismatch for {label} '{artifact_path.name}': actual={act_size} != sidecar={exp_size}."
        )
    act_sha = sha256_file(artifact_path).lower()
    exp_sha = str(sidecar.get("sha256", "")).lower()
    if not exp_sha or act_sha != exp_sha:
        raise AggregationValidationError(
            f"SHA-256 mismatch for {label} '{artifact_path.name}': actual={act_sha} != sidecar={exp_sha}."
        )
    return dict(sidecar)


def _extract_method_config_signature(
    *,
    method: str,
    cal_payload: Mapping[str, Any],
    method_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Build fold-invariant evaluation/calibration/threshold/policy compatibility signature."""
    thr_sel = dict(method_payload.get("threshold_selection") or {})
    outer_eval = dict(method_payload.get("outer_test_evaluation") or {})
    pol_cfg = dict(outer_eval.get("alarm_policy_config") or thr_sel.get("alarm_policy_config") or {})
    # Exclude fold-specific learned score_threshold from cross-fold config compatibility!
    pol_cfg_invariant = {k: v for k, v in pol_cfg.items() if k != "score_threshold"}

    if method == "apt":
        thr_sig: dict[str, Any] = {
            "method": "apt",
            "interictal_fa_pct": thr_sel.get("interictal_fa_pct"),
            "target_percentile": thr_sel.get("target_percentile"),
            "tie_policy": thr_sel.get("tie_policy"),
            "selection_role": thr_sel.get("selection_role"),
        }
    else:
        thr_sig = {
            "method": str(method).strip().lower(),
            "alpha": thr_sel.get("alpha"),
            "delta": thr_sel.get("delta"),
            "pvalue_mode": thr_sel.get("pvalue_mode"),
            "observation_unit": thr_sel.get("observation_unit"),
            "block_loss_aggregation": thr_sel.get("block_loss_aggregation"),
            "grid_mode": thr_sel.get("grid_mode"),
            "n_candidates_grid": thr_sel.get("n_candidates_grid"),
            "allow_heuristic_fallback": thr_sel.get("allow_heuristic_fallback"),
            "assume_verified_exchangeable_sampling": thr_sel.get("assume_verified_exchangeable_sampling"),
            "partial_block_policy": thr_sel.get("partial_block_policy"),
            "selection_role": thr_sel.get("selection_role"),
        }

    return {
        "method": method,
        "calibration_spec": dict(cal_payload.get("config") or {}),
        "threshold_method_spec": thr_sig,
        "alarm_policy_spec": pol_cfg_invariant,
        "evaluation_protocol_spec": {
            "protocol_id": outer_eval.get("protocol_id"),
            "preictal_horizon_s": outer_eval.get("preictal_horizon_s"),
            "sph_s": outer_eval.get("sph_s"),
            "step_s": outer_eval.get("step_s"),
            "window_ranking_sph_mode": (outer_eval.get("window_ranking") or {}).get("sph_mode"),
            "multi_seizure_horizon_policy": outer_eval.get("multi_seizure_horizon_policy"),
        },
    }


def resolve_preprocessing_semantic_fields(
    manifest: Mapping[str, Any] | None,
    *,
    fallback_branch: str | None = None,
    fallback_effective_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract or deterministically derive fold-invariant preprocessing semantic fields.

    Supports both Phase 05.1 manifests carrying explicit `preprocessing_semantic_spec` /
    `preprocessing_semantic_fingerprint` and historical Phase 04/05 v4.1.0 manifests so
    all 67 historical folds remain 100% backward-compatible while still catching cross-branch,
    cross-causality, cross-sfreq, or cross-decimation mixing fail-closed.
    """
    m = dict(manifest) if isinstance(manifest, Mapping) else {}
    art_id = dict(m.get("artifact_identity") or {}) if isinstance(m.get("artifact_identity"), Mapping) else {}
    sem_spec = (
        dict(m.get("preprocessing_semantic_spec") or {})
        if isinstance(m.get("preprocessing_semantic_spec"), Mapping)
        else (
            dict(art_id.get("preprocessing_semantic_spec") or {})
            if isinstance(art_id.get("preprocessing_semantic_spec"), Mapping)
            else {}
        )
    )
    eff_ds = (
        dict(fallback_effective_config.get("dataset") or {})
        if isinstance(fallback_effective_config, Mapping)
        and isinstance(fallback_effective_config.get("dataset"), Mapping)
        else {}
    )

    branch_raw = str(m.get("branch") or fallback_branch or "").strip().lower()
    branch_mode_raw = (
        m.get("branch_mode")
        or sem_spec.get("branch_mode")
        or art_id.get("branch_mode")
        or eff_ds.get("branch_mode")
    )
    if branch_mode_raw:
        branch_mode = str(branch_mode_raw).strip().lower()
    elif branch_raw == "branch_b":
        branch_mode = "branch_b_causal_streaming"
    else:
        branch_mode = "branch_a_offline"

    causality_raw = (
        m.get("filter_causality")
        or sem_spec.get("filter_causality")
        or art_id.get("filter_causality")
        or eff_ds.get("filter_causality")
    )
    if causality_raw:
        filter_causality = str(causality_raw).strip().lower()
    elif branch_mode == "branch_b_causal_streaming" or branch_raw == "branch_b":
        filter_causality = "causal_forward_only"
    else:
        filter_causality = "offline_zero_phase_non_causal"

    rep_raw = (
        m.get("representation_mode")
        or sem_spec.get("representation_mode")
        or art_id.get("representation_mode")
        or eff_ds.get("representation_mode")
    )
    representation_mode = str(rep_raw).strip().lower() if rep_raw not in (None, "") else None

    bb_dec_raw = m.get("broadband_decimate_256_to_128hz")
    if bb_dec_raw is None:
        bb_dec_raw = sem_spec.get("broadband_decimate_256_to_128hz")
    if bb_dec_raw is None:
        bb_dec_raw = eff_ds.get("broadband_decimate_256_to_128hz")
    broadband_decimate_256_to_128hz = bool(bb_dec_raw) if bb_dec_raw is not None else False

    sfreq_raw = m.get("temporal_sfreq_hz")
    if sfreq_raw is None:
        sfreq_raw = sem_spec.get("temporal_sfreq_hz")
    if sfreq_raw is None:
        sfreq_raw = eff_ds.get("temporal_sfreq_hz")
    if sfreq_raw is not None:
        temporal_sfreq_hz: float | None = float(sfreq_raw)
    elif broadband_decimate_256_to_128hz:
        temporal_sfreq_hz = 128.0
    elif representation_mode in ("raw_256hz", "multiband_256hz"):
        temporal_sfreq_hz = 256.0
    elif representation_mode == "multiband_128hz":
        temporal_sfreq_hz = 128.0
    else:
        temporal_sfreq_hz = None

    explicit_fp = m.get("preprocessing_semantic_fingerprint") or art_id.get(
        "preprocessing_semantic_fingerprint"
    )
    canonical_spec: dict[str, Any] = dict(sem_spec)
    canonical_spec.setdefault("branch_mode", branch_mode)
    canonical_spec.setdefault("filter_causality", filter_causality)
    canonical_spec.setdefault("temporal_sfreq_hz", temporal_sfreq_hz)
    canonical_spec.setdefault("representation_mode", representation_mode)
    canonical_spec.setdefault("broadband_decimate_256_to_128hz", broadband_decimate_256_to_128hz)

    semantic_fp = (
        str(explicit_fp)
        if explicit_fp not in (None, "")
        else sha256_canonical_json(
            {
                "schema": "preprocessing_semantic_fallback_v5_1",
                "branch_mode": branch_mode,
                "filter_causality": filter_causality,
                "temporal_sfreq_hz": temporal_sfreq_hz,
                "representation_mode": representation_mode,
                "broadband_decimate_256_to_128hz": broadband_decimate_256_to_128hz,
                "spec": canonical_spec,
            }
        )
    )
    return {
        "branch_mode": branch_mode,
        "filter_causality": filter_causality,
        "temporal_sfreq_hz": temporal_sfreq_hz,
        "representation_mode": representation_mode,
        "broadband_decimate_256_to_128hz": broadband_decimate_256_to_128hz,
        "preprocessing_semantic_spec": canonical_spec,
        "preprocessing_semantic_fingerprint": semantic_fp,
    }


def validate_and_aggregate_fold_directories(
    eval_dirs: Sequence[Path | str],
    *,
    split_reader: Any | None = None,
    method: str = "apt",
    allow_partial: bool = True,
    require_full_patient: bool = False,
    expected_experiment_family: str | None = None,
    compute_pooled_oof_ranking: bool = False,
    allow_heterogeneous_nested_fold_configs: bool = False,
) -> dict[str, Any]:
    """Fail-closed multi-fold aggregation verifying integrity, provenance, semantic DSP parity, disjointness & patient coverage."""
    method_norm = str(method).strip().lower()
    if method_norm not in ("apt", "ltt", "ltt_heuristic"):
        raise AggregationValidationError(
            f"Unsupported aggregation method={method!r}; expected one of ('apt', 'ltt', 'ltt_heuristic')."
        )
    if not eval_dirs:
        raise AggregationValidationError("eval_dirs must contain at least one fold evaluation directory.")

    fold_records: list[dict[str, Any]] = []
    seen_fold_ids: set[int] = set()
    seen_outer_events: dict[str, int] = {}
    seen_outer_records: dict[str, int] = {}
    seen_outer_windows: dict[str, int] = {}
    baseline_compat: dict[str, Any] | None = None
    per_fold_selected_configs: dict[str, dict[str, Any]] = {}
    oof_y_chunks: list[np.ndarray] = []
    oof_score_chunks: list[np.ndarray] = []
    oof_available_all = True

    for raw_dir in eval_dirs:
        d = Path(raw_dir)
        ev_root = d / "evaluation" if (d / "evaluation").is_dir() else d
        manifest_path = ev_root / "evaluation_manifest.json"
        if not manifest_path.is_file():
            raise AggregationValidationError(
                f"Missing evaluation_manifest.json in fold directory '{ev_root}'."
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AggregationValidationError(
                f"Corrupt evaluation_manifest.json in '{ev_root}': {exc}"
            ) from exc
        if not isinstance(manifest, Mapping):
            raise AggregationValidationError(f"Malformed evaluation_manifest.json in '{ev_root}'.")
        if manifest.get("completed") is not True or str(manifest.get("status", "")) != "COMPLETE":
            raise AggregationValidationError(
                f"Fold directory '{ev_root}' is not COMPLETE "
                f"(completed={manifest.get('completed')!r}, status={manifest.get('status')!r})."
            )

        # Verify cryptographic sidecars on required core sub-artifacts.
        cal_path = ev_root / "calibration" / "calibration_result.json"
        method_path = ev_root / method_norm / f"{method_norm}_result.json"
        cmp_path = ev_root / "comparison" / "comparison_report.json"

        _verify_json_sidecar_strict(cal_path, label="calibration_result.json")
        _verify_json_sidecar_strict(method_path, label=f"{method_norm}_result.json")
        _verify_json_sidecar_strict(cmp_path, label="comparison_report.json")

        # Verify companion artifacts if present on disk or listed in manifest["files"].
        files_inv = manifest.get("files")
        if isinstance(files_inv, Mapping):
            for rel_key, fmeta in files_inv.items():
                if not isinstance(fmeta, Mapping):
                    continue
                target_f = ev_root / str(rel_key)
                if not target_f.is_file():
                    raise AggregationValidationError(
                        f"Manifest-listed file missing in '{ev_root}': {rel_key}"
                    )
                if int(target_f.stat().st_size) != int(fmeta.get("byte_size", -1)):
                    raise AggregationValidationError(
                        f"Manifest byte_size mismatch for '{rel_key}' in '{ev_root}'."
                    )
                if sha256_file(target_f).lower() != str(fmeta.get("sha256", "")).lower():
                    raise AggregationValidationError(
                        f"Manifest SHA-256 mismatch for '{rel_key}' in '{ev_root}'."
                    )

        for companion in ("metrics.json", "event_ledger.csv", "alarm_episode_ledger.csv", "alarm_sequence.npz"):
            comp_p = ev_root / method_norm / companion
            comp_sc = comp_p.with_name(f"{comp_p.name}.sha256.json")
            if comp_p.is_file() or comp_sc.is_file():
                _verify_json_sidecar_strict(comp_p, label=f"{method_norm}/{companion}")

        try:
            cal_payload = json.loads(cal_path.read_text(encoding="utf-8"))
            method_payload = json.loads(method_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AggregationValidationError(f"Corrupt JSON payload in '{ev_root}': {exc}") from exc

        actual_method = str(method_payload.get("method", "")).strip().lower()
        if actual_method != method_norm:
            raise AggregationValidationError(
                f"Method mismatch in '{ev_root}': expected {method_norm!r}, got {actual_method!r}."
            )

        # Verify internal prediction_bundle_fingerprint consistency.
        man_pred_fp = str(manifest.get("prediction_bundle_fingerprint", ""))
        cal_pred_fp = str(cal_payload.get("prediction_bundle_fingerprint", ""))
        meth_pred_fp = str((method_payload.get("identity") or {}).get("prediction_bundle_fingerprint", ""))
        if not man_pred_fp or man_pred_fp != cal_pred_fp or man_pred_fp != meth_pred_fp:
            raise AggregationValidationError(
                f"prediction_bundle_fingerprint mismatch inside '{ev_root}': "
                f"manifest={man_pred_fp!r}, cal={cal_pred_fp!r}, method={meth_pred_fp!r}."
            )

        fold_id = int(manifest["fold_id"])
        if fold_id in seen_fold_ids:
            raise AggregationValidationError(
                f"Duplicate fold_id={fold_id} detected across aggregation inputs ('{ev_root}')."
            )
        seen_fold_ids.add(fold_id)

        # Build compatibility vector (excluding fold-specific checkpoint_fingerprint & learned score_threshold!).
        exp_id = str(manifest.get("experiment_id", ""))
        if expected_experiment_family is not None:
            if not exp_id.startswith(str(expected_experiment_family)):
                raise AggregationValidationError(
                    f"Experiment ID '{exp_id}' in fold {fold_id} does not match expected family '{expected_experiment_family}'."
                )

        sem = resolve_preprocessing_semantic_fields(manifest)
        per_fold_selected_configs[str(fold_id)] = {
            "model_id": str(manifest.get("model_id", "")),
            "model_fingerprint": manifest.get("model_fingerprint"),
            "experiment_id": exp_id,
            "representation_mode": sem["representation_mode"],
            "temporal_sfreq_hz": sem["temporal_sfreq_hz"],
            "branch_mode": sem["branch_mode"],
            "filter_causality": sem["filter_causality"],
            "preprocessing_semantic_fingerprint": sem["preprocessing_semantic_fingerprint"],
        }

        compat_vec: dict[str, Any] = {
            "patient_id": str(manifest.get("patient_id", "")),
            "branch": str(manifest.get("branch", "")),
            "branch_mode": sem["branch_mode"],
            "filter_causality": sem["filter_causality"],
            "seed": int(manifest.get("seed", -1)),
            "dataset_fingerprint": str(manifest.get("dataset_fingerprint", "")),
            "protocol_id": str(manifest.get("protocol_id", "")).strip().upper(),
            "schema_version": str(manifest.get("schema_version", "")),
            "evaluation_implementation_version": manifest.get("evaluation_implementation_version"),
            "method_config": _extract_method_config_signature(
                method=method_norm,
                cal_payload=cal_payload,
                method_payload=method_payload,
            ),
        }
        if not allow_heterogeneous_nested_fold_configs:
            compat_vec.update(
                {
                    "model_id": str(manifest.get("model_id", "")),
                    "model_fingerprint": manifest.get("model_fingerprint"),
                    "experiment_id": (
                        str(expected_experiment_family)
                        if expected_experiment_family is not None
                        else exp_id
                    ),
                    "inference_policy_fingerprint": manifest.get("inference_policy_fingerprint"),
                    "representation_mode": sem["representation_mode"],
                    "temporal_sfreq_hz": sem["temporal_sfreq_hz"],
                    "broadband_decimate_256_to_128hz": sem["broadband_decimate_256_to_128hz"],
                    "preprocessing_semantic_fingerprint": sem["preprocessing_semantic_fingerprint"],
                }
            )
        if baseline_compat is None:
            baseline_compat = compat_vec
        else:
            for k, exp_v in baseline_compat.items():
                act_v = compat_vec[k]
                if act_v != exp_v:
                    raise AggregationValidationError(
                        f"Cross-fold compatibility mismatch on '{k}' at fold {fold_id} ('{ev_root}'): "
                        f"expected={exp_v!r} != actual={act_v!r}."
                    )

        outer_eval = dict(method_payload["outer_test_evaluation"])
        ev_ledger = list(outer_eval.get("event_ledger") or [])
        fold_event_ids: list[str] = []
        for ev_entry in ev_ledger:
            eid = str(ev_entry["event_id"])
            fold_event_ids.append(eid)
            if eid in seen_outer_events:
                raise AggregationValidationError(
                    f"Duplicate outer_test seizure event_id='{eid}' across folds "
                    f"{seen_outer_events[eid]} and {fold_id}."
                )
            seen_outer_events[eid] = fold_id

        # Check outer_test record & window disjointness via alarm_sequence.npz (and/or split_reader below).
        seq_npz_path = ev_root / method_norm / "alarm_sequence.npz"
        fold_rec_ids_from_npz: set[str] = set()
        fold_win_ids_from_npz: set[str] = set()
        if seq_npz_path.is_file():
            with np.load(seq_npz_path, allow_pickle=False) as seq_data:
                if "record_id" in seq_data.files:
                    fold_rec_ids_from_npz = {str(x) for x in seq_data["record_id"].tolist()}
                if "window_id" in seq_data.files:
                    fold_win_ids_from_npz = {str(x) for x in seq_data["window_id"].tolist()}
                if compute_pooled_oof_ranking and "calibrated_score" in seq_data.files and "label_class" in seq_data.files:
                    sph_m = str((outer_eval.get("window_ranking") or {}).get("sph_mode", "exclude"))
                    lcs = seq_data["label_class"].tolist()
                    sc_arr = np.asarray(seq_data["calibrated_score"], dtype=np.float64)
                    y_l: list[int] = []
                    s_l: list[float] = []
                    for i_w, lc in enumerate(lcs):
                        lc_s = str(lc)
                        if lc_s in EXCLUDED_WINDOW_CLASSES:
                            continue
                        if lc_s == LabelClass.SPH.value and sph_m == "exclude":
                            continue
                        is_pos = lc_s == LabelClass.PREICTAL.value or (
                            lc_s == LabelClass.SPH.value and sph_m != "exclude"
                        )
                        y_l.append(1 if is_pos else 0)
                        s_l.append(float(sc_arr[i_w]))
                    if y_l:
                        oof_y_chunks.append(np.asarray(y_l, dtype=np.int32))
                        oof_score_chunks.append(np.asarray(s_l, dtype=np.float64))
        else:
            oof_available_all = False

        for rid in sorted(fold_rec_ids_from_npz):
            if rid in seen_outer_records:
                raise AggregationValidationError(
                    f"Duplicate outer_test record_id='{rid}' across folds {seen_outer_records[rid]} and {fold_id}."
                )
            seen_outer_records[rid] = fold_id
        for wid in fold_win_ids_from_npz:
            if wid in seen_outer_windows:
                raise AggregationValidationError(
                    f"Duplicate outer_test window_id='{wid}' across folds {seen_outer_windows[wid]} and {fold_id}."
                )
            seen_outer_windows[wid] = fold_id

        fold_records.append(
            {
                "fold_id": fold_id,
                "eval_root": str(ev_root),
                "manifest": dict(manifest),
                "outer_test_evaluation": outer_eval,
                "outer_event_ids": fold_event_ids,
                "outer_record_ids_npz": sorted(fold_rec_ids_from_npz),
                "n_outer_windows_eval": int(outer_eval.get("n_windows_total", 0)),
            }
        )

    assert baseline_compat is not None
    fold_records.sort(key=lambda x: int(x["fold_id"]))
    included_fold_ids = [int(fr["fold_id"]) for fr in fold_records]
    covered_event_ids = sorted(seen_outer_events.keys())

    # Reconcile completeness & exact outer_test disjointness against CanonicalSplitReader when provided!
    planned_fold_ids: list[int] | None = None
    planned_event_ids: list[str] | None = None
    missing_fold_ids: list[int] = []
    missing_event_ids: list[str] = []
    planned_outer_windows_total: int | None = None
    covered_outer_windows_total = sum(int(fr["n_outer_windows_eval"]) for fr in fold_records)

    if split_reader is not None:
        if str(split_reader.patient_id) != str(baseline_compat["patient_id"]):
            raise AggregationValidationError(
                f"CanonicalSplitReader patient_id={split_reader.patient_id!r} != "
                f"fold patient_id={baseline_compat['patient_id']!r}."
            )
        if str(split_reader.protocol_id).strip().upper() != str(baseline_compat["protocol_id"]):
            raise AggregationValidationError(
                f"CanonicalSplitReader protocol_id={split_reader.protocol_id!r} != "
                f"fold protocol_id={baseline_compat['protocol_id']!r}."
            )

        planned_fold_ids = sorted(int(fid) for fid in split_reader.available_fold_ids())
        unknown_fids = [fid for fid in included_fold_ids if fid not in set(planned_fold_ids)]
        if unknown_fids:
            raise AggregationValidationError(
                f"Included fold_ids {unknown_fids} do not exist in CanonicalSplitReader ({planned_fold_ids})."
            )

        planned_events_set: set[str] = set()
        planned_win_sum = 0
        reader_seen_records: dict[str, int] = {}
        reader_seen_windows: dict[str, int] = {}
        included_set = set(included_fold_ids)
        fold_rec_map = {int(fr["fold_id"]): fr for fr in fold_records}

        for fid in planned_fold_ids:
            cf = split_reader.load_fold(fid)
            planned_events_set.update(str(e) for e in cf.role_event_ids["outer_test"])
            exp_outer_samples = cf.samples_for_role("outer_test", sph_mode="countdown")
            planned_win_sum += len(exp_outer_samples)

            if fid in included_set:
                fr = fold_rec_map[fid]
                exp_eids = sorted(str(e) for e in cf.role_event_ids["outer_test"])
                act_eids = sorted(fr["outer_event_ids"])
                if act_eids != exp_eids:
                    raise AggregationValidationError(
                        f"Fold {fid} outer_test event_ids {act_eids} != canonical {exp_eids}."
                    )
                if int(fr["n_outer_windows_eval"]) != len(exp_outer_samples):
                    raise AggregationValidationError(
                        f"Fold {fid} outer_test window count {fr['n_outer_windows_eval']} != "
                        f"canonical {len(exp_outer_samples)}."
                    )
                for rid in cf.role_record_ids["outer_test"]:
                    if rid in reader_seen_records:
                        raise AggregationValidationError(
                            f"Canonical outer_test record overlap '{rid}' across folds "
                            f"{reader_seen_records[rid]} and {fid}."
                        )
                    reader_seen_records[rid] = fid
                for s in exp_outer_samples:
                    if s.window_id in reader_seen_windows:
                        raise AggregationValidationError(
                            f"Canonical outer_test window overlap '{s.window_id}' across folds "
                            f"{reader_seen_windows[s.window_id]} and {fid}."
                        )
                    reader_seen_windows[s.window_id] = fid

        planned_event_ids = sorted(planned_events_set)
        planned_outer_windows_total = planned_win_sum
        missing_fold_ids = [fid for fid in planned_fold_ids if fid not in included_set]
        missing_event_ids = [eid for eid in planned_event_ids if eid not in seen_outer_events]

        cov_folds = float(len(included_fold_ids)) / float(len(planned_fold_ids)) if planned_fold_ids else 1.0
        cov_events = (
            float(len(covered_event_ids)) / float(len(planned_event_ids))
            if planned_event_ids
            else 1.0
        )
        cov_windows = (
            float(covered_outer_windows_total) / float(planned_outer_windows_total)
            if planned_outer_windows_total > 0
            else 1.0
        )
        is_complete = (
            len(missing_fold_ids) == 0
            and len(missing_event_ids) == 0
            and covered_outer_windows_total == planned_outer_windows_total
        )
    else:
        cov_folds = None
        cov_events = None
        cov_windows = None
        is_complete = False

    if not is_complete:
        if require_full_patient or not allow_partial:
            raise AggregationValidationError(
                f"Incomplete multi-fold patient evaluation rejected (require_full_patient={require_full_patient}, "
                f"allow_partial={allow_partial}): included_folds={included_fold_ids}, "
                f"missing_folds={missing_fold_ids}, missing_events={missing_event_ids}."
            )
        aggregation_status = "PARTIAL"
        is_full_patient = False
        scope_notice: str | None = "PARTIAL_PROGRESS_ONLY_NOT_FULL_PATIENT_PERFORMANCE"
    else:
        aggregation_status = "COMPLETE"
        is_full_patient = True
        scope_notice = None

    agg_metrics = aggregate_fold_evaluations([fr["outer_test_evaluation"] for fr in fold_records])

    pooled_oof_block: dict[str, Any] | None = None
    if compute_pooled_oof_ranking and oof_available_all and oof_y_chunks:
        y_all = np.concatenate(oof_y_chunks, axis=0)
        s_all = np.concatenate(oof_score_chunks, axis=0)
        n_pos = int(np.sum(y_all == 1))
        n_neg = int(np.sum(y_all == 0))
        if n_pos > 0 and n_neg > 0:
            prec, rec, _ = precision_recall_curve(y_all, s_all)
            oof_roc = float(roc_auc_score(y_all, s_all))
            oof_ap = float(average_precision_score(y_all, s_all))
            oof_trap = float(sklearn_auc(rec, prec))
        else:
            oof_roc = oof_ap = oof_trap = float("nan")
        pooled_oof_block = {
            "n_windows": int(len(y_all)),
            "n_positive_windows": n_pos,
            "n_negative_windows": n_neg,
            "roc_auc": oof_roc,
            "average_precision": oof_ap,
            "pr_auc_trapezoidal": oof_trap,
            "score_scale_heterogeneity_warning": (
                "Out-of-fold pooled ranking combines scores from separately trained and calibrated "
                "fold models whose score scales may differ; NEVER conflate this diagnostic block "
                "with the primary per-fold ranking summary (per_fold_distributions mean +/- std)."
            ),
        }

    return {
        "aggregation_status": aggregation_status,
        "is_full_patient_evaluation": is_full_patient,
        "scientific_scope_notice": scope_notice,
        "method": method_norm,
        "patient_id": baseline_compat["patient_id"],
        "protocol_id": baseline_compat["protocol_id"],
        "branch": baseline_compat["branch"],
        "branch_mode": baseline_compat["branch_mode"],
        "filter_causality": baseline_compat["filter_causality"],
        "model_id": (
            "HETEROGENEOUS_NESTED_SELECTION"
            if allow_heterogeneous_nested_fold_configs
            else baseline_compat["model_id"]
        ),
        "experiment_id": (
            str(expected_experiment_family or "HETEROGENEOUS_NESTED_SELECTION")
            if allow_heterogeneous_nested_fold_configs
            else baseline_compat["experiment_id"]
        ),
        "heterogeneous_nested_fold_configs": bool(allow_heterogeneous_nested_fold_configs),
        "per_fold_selected_configs": per_fold_selected_configs,
        "seed": baseline_compat["seed"],
        "dataset_fingerprint": baseline_compat["dataset_fingerprint"],
        "included_fold_ids": included_fold_ids,
        "planned_fold_ids": planned_fold_ids,
        "missing_fold_ids": missing_fold_ids,
        "covered_event_ids": covered_event_ids,
        "planned_event_ids": planned_event_ids,
        "missing_event_ids": missing_event_ids,
        "coverage_fraction_folds": cov_folds,
        "coverage_fraction_events": cov_events,
        "coverage_fraction_outer_windows": cov_windows,
        "covered_outer_windows_total": covered_outer_windows_total,
        "planned_outer_windows_total": planned_outer_windows_total,
        "compatibility_signature": baseline_compat,
        **agg_metrics,
        "pooled_out_of_fold_ranking": pooled_oof_block,
    }


# ==============================================================================
# LEGACY `pipeline_3e_v17` MODULE 8/9 REFERENCE COMPARATOR (AUDIT DIFF ONLY)
# ==============================================================================
def _legacy_v17_find_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, v in enumerate(mask):
        if bool(v) and start is None:
            start = i
        elif not bool(v) and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _legacy_v17_find_event_runs(
    mask: np.ndarray,
    tts_arr: np.ndarray,
    step_s: float,
) -> list[tuple[int, int]]:
    raw_runs = _legacy_v17_find_runs(mask)
    event_runs: list[tuple[int, int]] = []
    for s, e in raw_runs:
        seg_start = s
        for i in range(s + 1, e):
            expected = tts_arr[i - 1] - step_s
            if not np.isclose(tts_arr[i], expected, atol=step_s / 2.0, equal_nan=False):
                event_runs.append((seg_start, i))
                seg_start = i
        event_runs.append((seg_start, e))
    return event_runs


def _legacy_v17_voter_predict(
    scores: np.ndarray,
    thr_on: float,
    thr_off: float,
    *,
    t: np.ndarray | None,
    fp_window_s: float,
    suppression_s: float,
    step_s: float,
) -> np.ndarray:
    """Faithful reproduction of `pipeline_3e_v17` Module 8 `DualThresholdVoter.predict`."""
    fp_steps = max(1, int(round(fp_window_s / step_s)))
    supp_steps = max(1, int(round(suppression_s / step_s)))
    pos = (scores >= thr_on).astype(np.float64)
    n = len(scores)
    csum = np.concatenate(([0.0], np.cumsum(pos)))

    seg: np.ndarray | None = None
    if t is None:
        idx = np.arange(n)
        s = np.maximum(0, idx - fp_steps + 1)
        fp = (csum[idx + 1] - csum[s]) / (idx - s + 1).astype(np.float64)
    else:
        seg = np.zeros(n, dtype=np.int64)
        for i in range(1, n):
            seg[i] = seg[i - 1] + 1 if (t[i] - t[i - 1]) > step_s * 1.5 else seg[i - 1]
        fp = np.zeros(n, dtype=np.float64)
        seg_start = 0
        for i in range(n):
            if i > 0 and seg[i] != seg[i - 1]:
                seg_start = i
            s_i = max(seg_start, i - fp_steps + 1)
            fp[i] = (csum[i + 1] - csum[s_i]) / float(i - s_i + 1)

    alarm = np.zeros(n, dtype=np.int32)
    state = 0
    suppress_until = -1
    for i in range(n):
        if seg is not None and i > 0 and seg[i] != seg[i - 1]:
            state = 0
            suppress_until = -1
        if state == 0:
            if fp[i] >= thr_on and i > suppress_until:
                state = 1
        else:
            if fp[i] < thr_off:
                state = 0
                suppress_until = i + supp_steps
        alarm[i] = state
    return alarm


def _legacy_v17_count_episodes(alarm: np.ndarray) -> int:
    n_ep = 0
    in_alarm = False
    for v in alarm:
        if int(v) == 1 and not in_alarm:
            n_ep += 1
            in_alarm = True
        elif int(v) == 0:
            in_alarm = False
    return n_ep


def evaluate_legacy_v17_reference(
    rows: Sequence[PredictionRow],
    scores: np.ndarray,
    *,
    thr_on: float,
    thr_off: float,
    sph_s: float = 60.0,
    fp_window_s: float = 60.0,
    suppression_s: float = 900.0,
    step_s: float = 5.0,
    phase04_reference: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reproduce `pipeline_3e_v17` Module 8/9 (`DualThresholdVoter` + `alarm[inter_mask]` + per-file loop).

    Strictly an audit comparator showing exact numerical diffs caused by `v17` coupled `thr_on`,
    growing-window FP warm-up, compressed `alarm[inter_mask]`, `1e-8` denominator hack, and
    bleed-in TP matching vs the hardened Phase 04 evaluator.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(s) != len(rows):
        raise ValueError(f"scores length ({len(s)}) != rows length ({len(rows)}).")

    y_true = np.asarray([float(r.continuous_target) for r in rows], dtype=np.float64)
    tts_arr = np.asarray([float(r.tts) for r in rows], dtype=np.float64)
    t_arr = np.asarray([float(r.window_end_decision_time) for r in rows], dtype=np.float64)
    fids = np.asarray([str(r.record_id) for r in rows], dtype=np.str_)

    alarm_full = np.zeros(len(rows), dtype=np.int32)
    tp = fn_late = fn_miss = n_events = fa_episodes = 0
    inter_h = 0.0
    warn_times: list[float] = []

    unique_fids = list(dict.fromkeys(str(r.record_id) for r in rows))
    for fid in unique_fids:
        g = np.where(fids == fid)[0]
        al = _legacy_v17_voter_predict(
            s[g],
            float(thr_on),
            float(thr_off),
            t=t_arr[g],
            fp_window_s=fp_window_s,
            suppression_s=suppression_s,
            step_s=step_s,
        )
        alarm_full[g] = al
        y_g = y_true[g]
        tts_g = tts_arr[g]
        y_bin = (y_g > 0.0).astype(int)
        runs = _legacy_v17_find_event_runs(y_bin == 1, tts_g, step_s)
        for rs, re_idx in runs:
            r_alarm = al[rs:re_idx]
            r_tts = tts_g[rs:re_idx]
            valid = np.where((r_alarm == 1) & (r_tts >= sph_s))[0]
            any_hit = np.where(r_alarm == 1)[0]
            if len(valid) > 0:
                tp += 1
                tts_at = float(r_tts[valid[0]])
                if math.isfinite(tts_at):
                    warn_times.append(tts_at)
            elif len(any_hit) > 0:
                fn_late += 1
            else:
                fn_miss += 1
        n_events += len(runs)

        inter_mask = y_g == 0.0
        inter_h += float(np.sum(inter_mask)) * step_s / 3600.0
        fa_episodes += _legacy_v17_count_episodes(al[inter_mask])

    sensitivity = float(tp) / float(n_events) if n_events > 0 else float("nan")
    far_per_h = float(fa_episodes) / (inter_h + 1e-8)

    result: dict[str, Any] = {
        "comparator": "legacy_v17_module_8_9_reference",
        "comparison_scope": (
            "legacy_v17_module_8_9_evaluation_logic_applied_to_A1_predictions_"
            "not_original_29_edf_DOCX_reproduction"
        ),
        "thr_on_coupled": float(thr_on),
        "thr_off_coupled": float(thr_off),
        "n_files": len(unique_fids),
        "tp": tp,
        "fn_late": fn_late,
        "fn_miss": fn_miss,
        "n_events": n_events,
        "sensitivity": sensitivity,
        "fa_episodes": fa_episodes,
        "inter_h": inter_h,
        "far_per_h": far_per_h,
        "warn_times": warn_times,
        "median_warn": float(np.median(warn_times)) if warn_times else float("nan"),
        "mean_warn": float(np.mean(warn_times)) if warn_times else float("nan"),
        "known_v17_defects_reproduced": [
            "coupled_thr_on_binarization_and_fp",
            "growing_window_warmup_spike",
            "compressed_alarm_inter_mask_merges_discontiguous_fas",
            "too_early_bleed_in_counted_as_tp",
            "1e-8_denominator_hack_on_zero_interictal_hours",
            "per_file_loop_splits_cross_file_a1_events",
        ],
    }

    if phase04_reference is not None:
        def _delta(a: Any, b: Any) -> float | None:
            if a is None or b is None:
                return None
            fa, fb = float(a), float(b)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                return None
            return fa - fb

        result["diff_phase04_minus_v17"] = {
            "tp": int(phase04_reference["tp"]) - tp,
            "fn_late": int(phase04_reference["fn_late"]) - fn_late,
            "fn_miss": int(phase04_reference["fn_miss"]) - fn_miss,
            "n_events": int(phase04_reference["n_events"]) - n_events,
            "fa_episodes": int(phase04_reference["fa_episodes"]) - fa_episodes,
            "sensitivity": _delta(phase04_reference.get("sensitivity"), sensitivity),
            "far_per_h": _delta(phase04_reference.get("far_per_h"), far_per_h),
        }
    return result
