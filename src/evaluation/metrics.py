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
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as scipy_beta, binom as scipy_binom
from sklearn.metrics import auc as sklearn_auc, average_precision_score, precision_recall_curve, roc_auc_score

from src.data.schema import LabelClass, SeizureEvent
from src.evaluation.alarm_policy import AlarmEpisode, AlarmPolicyConfig, AlarmPolicyOutput, DecoupledAlarmPolicy
from src.evaluation.validator import PredictionRow

EXCLUDED_WINDOW_CLASSES: frozenset[str] = frozenset(
    {LabelClass.ICTAL.value, LabelClass.POSTICTAL.value, LabelClass.EXCLUDED.value}
)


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
    deactivation_decision_time: float
    duration_s: float
    n_active_windows: int
    onset_record_id: str
    onset_segment_id: str
    onset_window_id: str
    onset_label_class: str
    matched_tp_event_ids: tuple[str, ...]
    matched_late_event_ids: tuple[str, ...]
    deactivated_by_gap: bool
    dragged_across_preictal_boundary: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": int(self.episode_id),
            "classification": self.classification,
            "start_idx": int(self.start_idx),
            "end_idx": int(self.end_idx),
            "onset_decision_time": float(self.onset_decision_time),
            "deactivation_decision_time": float(self.deactivation_decision_time),
            "duration_s": float(self.duration_s),
            "n_active_windows": int(self.n_active_windows),
            "onset_record_id": self.onset_record_id,
            "onset_segment_id": self.onset_segment_id,
            "onset_window_id": self.onset_window_id,
            "onset_label_class": self.onset_label_class,
            "matched_tp_event_ids": list(self.matched_tp_event_ids),
            "matched_late_event_ids": list(self.matched_late_event_ids),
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
    tol_s: float = 1e-6,
) -> dict[str, Any]:
    """Evaluate predictions under strict fixed-SOP alarm-onset matching and explicit ledgers."""
    proto = str(protocol_id).strip().upper()
    if proto not in ("A0", "A1"):
        raise ValueError(f"Unsupported protocol_id={protocol_id!r}; expected 'A0' or 'A1'.")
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
    suppressed = policy_out.suppressed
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
        matched_tp: list[str] = []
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
                matched_tp.append(ev.event_id)
                tp_episodes_by_event[ev.event_id].append(ep)
            elif _episode_matches_event_late(
                ep,
                ev,
                sph_s=sph_s,
                protocol_id=proto,
                tol_s=tol_s,
            ):
                matched_late.append(ev.event_id)
                late_episodes_by_event[ev.event_id].append(ep)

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
                deactivation_decision_time=ep.deactivation_decision_time,
                duration_s=ep.duration_s,
                n_active_windows=ep.n_active_windows,
                onset_record_id=ep.onset_record_id,
                onset_segment_id=ep.onset_segment_id,
                onset_window_id=ep.onset_window_id,
                onset_label_class=ep.onset_label_class,
                matched_tp_event_ids=tuple(matched_tp),
                matched_late_event_ids=tuple(matched_late),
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

    # 3. Explicit exposure, FAR/h (ZERO 1e-8 fake explosion!), TIW, ranking, CI & Snyder tests.
    n_events = len(ordered_events)
    sensitivity = float(tp) / float(n_events) if n_events > 0 else float("nan")
    ci_lo, ci_hi = clopper_pearson_ci(tp, n_events, alpha=0.05)

    inter_mask = np.asarray([r.label_class == LabelClass.INTERICTAL.value for r in rows], dtype=bool)
    n_total = len(rows)
    n_inter = int(np.sum(inter_mask))

    actual_monitored_hours = float(n_total) * step_s / 3600.0
    interictal_exposure_hours = float(n_inter) * step_s / 3600.0

    if n_total > 0:
        elig_inter_mask = inter_mask & (alarm == 0) & (~suppressed)
        alarm_eligible_interictal_hours = float(np.sum(elig_inter_mask)) * step_s / 3600.0
        tiw_overall = float(np.mean(alarm == 1))
        tiw_interictal = float(np.mean(alarm[inter_mask] == 1)) if n_inter > 0 else float("nan")
    else:
        alarm_eligible_interictal_hours = 0.0
        tiw_overall = float("nan")
        tiw_interictal = float("nan")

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
        "warning_times_s": warn_times,
        "n_warning_times": len(warn_times),
        "median_warning_time_s": float(np.median(warn_times)) if warn_times else float("nan"),
        "mean_warning_time_s": float(np.mean(warn_times)) if warn_times else float("nan"),
        "n_alarm_episodes_total": len(episode_ledger),
        "fa_episodes": fa_episodes,
        "actual_monitored_hours": actual_monitored_hours,
        "interictal_exposure_hours": interictal_exposure_hours,
        "alarm_eligible_interictal_hours": alarm_eligible_interictal_hours,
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
        "pooled": {
            "tp": total_tp,
            "fn_late": total_fn_late,
            "fn_miss": total_fn_miss,
            "n_events": total_events,
            "events_without_eligible_coverage": total_uncovered,
            "sensitivity": pooled_sens,
            "clopper_pearson_95_ci": [ci_lo, ci_hi],
            "fa_episodes": total_fa,
            "actual_monitored_hours": total_mon_h,
            "interictal_exposure_hours": total_inter_h,
            "alarm_eligible_interictal_hours": total_elig_h,
            "far_per_h": pooled_far,
            "far_eligible_per_h": pooled_far_elig,
            "tiw_interictal": pooled_tiw_inter,
            "tiw_overall": pooled_tiw_all,
            "median_warning_time_s": float(np.median(all_warns)) if all_warns else float("nan"),
            "mean_warning_time_s": float(np.mean(all_warns)) if all_warns else float("nan"),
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
