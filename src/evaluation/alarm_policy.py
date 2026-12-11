"""Decoupled 3-threshold Firing Power alarm policy & uncompressed episode extractor (Phase 04).

Fixes `AUD-22` from `pipeline_3e_v17` Module 8 (`DualThresholdVoter`):
  1. Strictly decouples:
     - `score_threshold` (tau_score): binarizes per-window score `b_t = I(s_t >= tau_score)`
     - `fp_thr_on` (tau_fp_on in (0, 1]): triggers alarm when sliding Firing Power `FP_t >= tau_fp_on`
     - `fp_thr_off` (0 < tau_fp_off < tau_fp_on): hysteresis deactivation when `FP_t < tau_fp_off`
  2. Segment & physical gap handling: resets Firing Power buffer, active alarm state (`state -> 0`),
     and refractory suppression cleanly whenever `dt > gap_factor * step_s` (default `gap_factor=1.5`)
     OR `segment_id` changes (and optionally on `record_id` boundaries for file-local `A0` mode,
     while carrying smoothly across zero-gap EDF boundaries under `A1`).
  3. Rejects duplicate (`dt == 0`) or out-of-order (`dt < 0`) timestamps fail-closed (`TimelineOrderError`).
  4. Default Firing Power warm-up policy `fixed_denominator` (`FP_t = count / fp_steps`) prevents
     a single noisy window immediately after recording start or gap from spiking to `FP = 1/1 = 1.0`,
     while retaining optional `growing_window_v17` mode for exact before/after audit diffs.
  5. Extracts alarm episodes on the UNCOMPRESSED timeline with explicit onset decision time
     (`window_end_decision_time` of the 0->1 transition), duration, and refractory suppression mask.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from src.evaluation.validator import PredictionRow, TimelineOrderError

FP_WARMUP_POLICIES: frozenset[str] = frozenset({"fixed_denominator", "growing_window_v17"})
SUPPRESSION_ANCHORS: frozenset[str] = frozenset({"post_deactivation", "post_onset"})


@dataclass(frozen=True)
class AlarmPolicyConfig:
    """Configuration for the decoupled 3-threshold Firing Power & hysteresis alarm policy."""

    score_threshold: float
    fp_thr_on: float = 0.50
    fp_thr_off: float = 0.25
    fp_window_s: float = 60.0
    step_s: float = 5.0
    suppression_s: float = 900.0
    suppression_anchor: str = "post_deactivation"
    gap_factor: float = 1.5
    fp_warmup_policy: str = "fixed_denominator"
    reset_on_record_boundary: bool = False

    def __post_init__(self) -> None:
        if math.isnan(float(self.score_threshold)):
            raise ValueError("score_threshold cannot be NaN (use float('inf') for abstention).")
        if not (0.0 < float(self.fp_thr_on) <= 1.0):
            raise ValueError(f"fp_thr_on must lie in (0, 1], got {self.fp_thr_on}")
        if not (0.0 < float(self.fp_thr_off) < float(self.fp_thr_on)):
            raise ValueError(
                f"fp_thr_off must satisfy 0 < fp_thr_off < fp_thr_on, got "
                f"fp_thr_off={self.fp_thr_off}, fp_thr_on={self.fp_thr_on}"
            )
        if float(self.step_s) <= 0.0:
            raise ValueError(f"step_s must be > 0, got {self.step_s}")
        if float(self.fp_window_s) < float(self.step_s):
            raise ValueError(f"fp_window_s ({self.fp_window_s}) must be >= step_s ({self.step_s})")
        if float(self.suppression_s) < 0.0:
            raise ValueError(f"suppression_s must be >= 0, got {self.suppression_s}")
        if float(self.gap_factor) <= 1.0:
            raise ValueError(f"gap_factor must be > 1.0, got {self.gap_factor}")
        if self.fp_warmup_policy not in FP_WARMUP_POLICIES:
            raise ValueError(
                f"Unsupported fp_warmup_policy={self.fp_warmup_policy!r}; expected one of {sorted(FP_WARMUP_POLICIES)}."
            )
        if self.suppression_anchor not in SUPPRESSION_ANCHORS:
            raise ValueError(
                f"Unsupported suppression_anchor={self.suppression_anchor!r}; expected one of {sorted(SUPPRESSION_ANCHORS)}."
            )

    @property
    def fp_steps(self) -> int:
        return max(1, int(round(float(self.fp_window_s) / float(self.step_s))))

    @property
    def suppression_steps(self) -> int:
        return max(0, int(round(float(self.suppression_s) / float(self.step_s))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_threshold": (
                "inf"
                if math.isinf(float(self.score_threshold)) and float(self.score_threshold) > 0
                else float(self.score_threshold)
            ),
            "fp_thr_on": float(self.fp_thr_on),
            "fp_thr_off": float(self.fp_thr_off),
            "fp_window_s": float(self.fp_window_s),
            "fp_steps": self.fp_steps,
            "step_s": float(self.step_s),
            "suppression_s": float(self.suppression_s),
            "suppression_steps": self.suppression_steps,
            "suppression_anchor": self.suppression_anchor,
            "gap_factor": float(self.gap_factor),
            "fp_warmup_policy": self.fp_warmup_policy,
            "reset_on_record_boundary": bool(self.reset_on_record_boundary),
        }


@dataclass(frozen=True)
class AlarmEpisode:
    """One contiguous alarm episode extracted directly on the uncompressed chronological timeline."""

    episode_id: int
    start_idx: int
    end_idx: int
    onset_decision_time: float
    last_active_decision_time: float
    deactivation_decision_time: float
    termination_reason: str  # "hysteresis_drop" | "recording_gap" | "stream_end"
    duration_s: float
    n_active_windows: int
    onset_record_id: str
    onset_segment_id: str
    onset_window_id: str
    onset_label_class: str
    onset_event_id: str | None
    onset_tts: float
    record_ids_spanned: tuple[str, ...]
    deactivated_by_gap: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": int(self.episode_id),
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
            "onset_event_id": self.onset_event_id,
            "onset_tts": None if math.isnan(self.onset_tts) else float(self.onset_tts),
            "record_ids_spanned": list(self.record_ids_spanned),
            "deactivated_by_gap": bool(self.deactivated_by_gap),
        }


@dataclass(frozen=True)
class AlarmPolicyOutput:
    """Full window-level trace and uncompressed episode ledger from `DecoupledAlarmPolicy`."""

    config: AlarmPolicyConfig
    binary_exceedance: np.ndarray
    firing_power: np.ndarray
    alarm: np.ndarray
    suppressed: np.ndarray
    onset_eligible: np.ndarray
    segment_breaks: np.ndarray
    episodes: tuple[AlarmEpisode, ...]


class DecoupledAlarmPolicy:
    """Causal decoupled 3-threshold Firing Power, hysteresis & refractory alarm engine."""

    def __init__(self, config: AlarmPolicyConfig) -> None:
        self.config = config

    def _compute_continuity_breaks(
        self,
        times: np.ndarray,
        *,
        record_ids: Sequence[str] | None = None,
        segment_ids: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Detect physical gaps & segment breaks while rejecting duplicate/out-of-order timestamps."""
        n = len(times)
        breaks = np.zeros(n, dtype=bool)
        if n == 0:
            return breaks
        if not np.all(np.isfinite(times)):
            raise TimelineOrderError("Non-finite timestamp encountered in DecoupledAlarmPolicy.")

        breaks[0] = True
        gap_limit = float(self.config.gap_factor) * float(self.config.step_s)
        reset_rec = bool(self.config.reset_on_record_boundary)

        for i in range(1, n):
            rec_changed = (
                record_ids is not None and str(record_ids[i]) != str(record_ids[i - 1])
            )
            seg_changed = (
                segment_ids is not None and str(segment_ids[i]) != str(segment_ids[i - 1])
            )

            if reset_rec and rec_changed:
                breaks[i] = True
                continue

            dt = float(times[i] - times[i - 1])
            if dt == 0.0:
                raise TimelineOrderError(
                    f"Duplicate timestamp {times[i]} at indices {i - 1} and {i}."
                )
            if dt < 0.0:
                raise TimelineOrderError(
                    f"Out-of-order timestamp at index {i}: t[{i}]={times[i]} < t[{i - 1}]={times[i - 1]}."
                )

            if dt > gap_limit or seg_changed:
                breaks[i] = True

        return breaks

    def compute_firing_power(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        record_ids: Sequence[str] | None = None,
        segment_ids: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(binary_exceedance, firing_power, segment_breaks)` strictly per continuity segment."""
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        t = np.asarray(times, dtype=np.float64).reshape(-1)
        if len(s) != len(t):
            raise ValueError(f"Length mismatch: scores={len(s)} vs times={len(t)}")
        if len(s) == 0:
            return (
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=bool),
            )
        if not np.all(np.isfinite(s)):
            raise ValueError("Non-finite prediction scores passed to DecoupledAlarmPolicy.")

        breaks = self._compute_continuity_breaks(t, record_ids=record_ids, segment_ids=segment_ids)
        pos = (s >= float(self.config.score_threshold)).astype(np.int32)
        csum = np.concatenate(([0], np.cumsum(pos, dtype=np.int64)))

        fp = np.zeros(len(s), dtype=np.float64)
        fp_steps = self.config.fp_steps
        fixed_denom = self.config.fp_warmup_policy == "fixed_denominator"

        seg_start = 0
        for i in range(len(s)):
            if breaks[i]:
                seg_start = i
            win_start = max(seg_start, i - fp_steps + 1)
            count = float(csum[i + 1] - csum[win_start])
            denom = float(fp_steps) if fixed_denom else float(i - win_start + 1)
            fp[i] = count / denom

        return pos, fp, breaks

    def apply(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        record_ids: Sequence[str] | None = None,
        segment_ids: Sequence[str] | None = None,
        window_ids: Sequence[str] | None = None,
        label_classes: Sequence[str] | None = None,
        event_ids: Sequence[str | None] | None = None,
        tts: np.ndarray | None = None,
    ) -> AlarmPolicyOutput:
        """Run the decoupled causal state machine and extract uncompressed alarm episodes."""
        pos, fp, breaks = self.compute_firing_power(
            scores,
            times,
            record_ids=record_ids,
            segment_ids=segment_ids,
        )
        n = len(pos)
        alarm = np.zeros(n, dtype=np.int32)
        suppressed = np.zeros(n, dtype=bool)
        onset_eligible = np.zeros(n, dtype=bool)

        fp_on = float(self.config.fp_thr_on)
        fp_off = float(self.config.fp_thr_off)
        supp_steps = self.config.suppression_steps
        post_onset_mode = self.config.suppression_anchor == "post_onset"
        fixed_denom = self.config.fp_warmup_policy == "fixed_denominator"
        min_warmup_steps = (
            max(1, int(math.ceil(fp_on * float(self.config.fp_steps) - 1e-12)))
            if fixed_denom
            else 1
        )

        state = 0
        suppress_until = -1
        active_onset_idx = -1
        seg_start = 0

        episodes: list[AlarmEpisode] = []
        ep_start_idx: int | None = None

        def _close_episode(end_exclusive: int, *, termination_reason: str) -> None:
            nonlocal ep_start_idx
            if ep_start_idx is None:
                return
            s_idx = ep_start_idx
            e_idx = end_exclusive
            last_active = e_idx - 1
            n_active = e_idx - s_idx
            by_gap = termination_reason == "recording_gap"
            last_active_t = float(times[last_active])
            if termination_reason == "hysteresis_drop" and e_idx < n:
                deact_t = float(times[e_idx])
            else:
                deact_t = last_active_t + float(self.config.step_s)
            ep_records = (
                tuple(dict.fromkeys(str(record_ids[k]) for k in range(s_idx, e_idx)))
                if record_ids is not None
                else ("",)
            )
            onset_ev: str | None = None
            if event_ids is not None:
                raw_ev = event_ids[s_idx]
                onset_ev = None if raw_ev is None or str(raw_ev).strip() == "" else str(raw_ev)
            onset_tts_val = float(tts[s_idx]) if tts is not None else float("nan")
            episodes.append(
                AlarmEpisode(
                    episode_id=len(episodes) + 1,
                    start_idx=s_idx,
                    end_idx=e_idx,
                    onset_decision_time=float(times[s_idx]),
                    last_active_decision_time=last_active_t,
                    deactivation_decision_time=deact_t,
                    termination_reason=termination_reason,
                    duration_s=float(n_active) * float(self.config.step_s),
                    n_active_windows=n_active,
                    onset_record_id=str(record_ids[s_idx]) if record_ids is not None else "",
                    onset_segment_id=str(segment_ids[s_idx]) if segment_ids is not None else "",
                    onset_window_id=str(window_ids[s_idx]) if window_ids is not None else f"idx_{s_idx}",
                    onset_label_class=str(label_classes[s_idx]) if label_classes is not None else "",
                    onset_event_id=onset_ev,
                    onset_tts=onset_tts_val,
                    record_ids_spanned=ep_records,
                    deactivated_by_gap=by_gap,
                )
            )
            ep_start_idx = None

        for i in range(n):
            if breaks[i]:
                seg_start = i
            if i > 0 and breaks[i]:
                if state == 1:
                    _close_episode(i, termination_reason="recording_gap")
                state = 0
                suppress_until = -1
                active_onset_idx = -1

            warmup_ready = (i - seg_start + 1) >= min_warmup_steps
            onset_eligible[i] = (state == 0) and (i > suppress_until) and warmup_ready

            if state == 0:
                if i <= suppress_until:
                    suppressed[i] = True
                elif fp[i] >= fp_on:
                    state = 1
                    active_onset_idx = i
                    ep_start_idx = i
            else:
                if fp[i] < fp_off:
                    _close_episode(i, termination_reason="hysteresis_drop")
                    state = 0
                    if supp_steps > 0:
                        if post_onset_mode and active_onset_idx >= 0:
                            suppress_until = max(i, active_onset_idx + supp_steps)
                        else:
                            suppress_until = i + supp_steps
                    else:
                        suppress_until = -1
                    active_onset_idx = -1

            alarm[i] = state

        if state == 1:
            _close_episode(n, termination_reason="stream_end")

        return AlarmPolicyOutput(
            config=self.config,
            binary_exceedance=pos,
            firing_power=fp,
            alarm=alarm,
            suppressed=suppressed,
            onset_eligible=onset_eligible,
            segment_breaks=breaks,
            episodes=tuple(episodes),
        )

    def apply_to_rows(
        self,
        rows: Sequence[PredictionRow],
        *,
        scores: np.ndarray | None = None,
    ) -> AlarmPolicyOutput:
        """Apply the decoupled alarm policy directly to a chronological sequence of `PredictionRow`s."""
        s = (
            np.asarray([r.raw_prediction for r in rows], dtype=np.float64)
            if scores is None
            else np.asarray(scores, dtype=np.float64).reshape(-1)
        )
        if len(s) != len(rows):
            raise ValueError(f"scores length ({len(s)}) != rows length ({len(rows)}).")
        times = np.asarray([r.window_end_decision_time for r in rows], dtype=np.float64)
        tts_arr = np.asarray([r.tts for r in rows], dtype=np.float64)
        return self.apply(
            s,
            times,
            record_ids=[r.record_id for r in rows],
            segment_ids=[r.segment_id for r in rows],
            window_ids=[r.window_id for r in rows],
            label_classes=[r.label_class for r in rows],
            event_ids=[r.event_id for r in rows],
            tts=tts_arr,
        )
