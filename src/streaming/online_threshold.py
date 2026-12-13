"""Past-only causal threshold adaptation without future or oracle information (`P06-H`).

Keeps frozen development `APT`, strict `LTT` (`alpha=0.03, delta=0.10`), and `LTT-Heuristic`
completely intact and separate, while providing a pre-specified strictly causal streaming
threshold policy (`PastOnlyAdaptiveThresholdController`) that:
  1. Warm-starts from the frozen development/calibration `APT` threshold `tau_init`.
  2. Maintains a strictly past-only rolling baseline buffer of already-emitted quiescent
     window scores `{s(t_j) : t_j <= t_decision - guard_delay_s}` (NEVER reading future
     scores and NEVER reading oracle `label_class`, `tts`, or `event_id`).
  3. Applies an observable anti-preictal-absorption freeze guard: freezes baseline updates
     whenever observable model state is elevated (`firing_power >= fp_freeze_ceiling`,
     `score >= tau_current`, active alarm, or post-alarm refractory suppression), so genuine
     rising preictal plateaus cannot be absorbed into the background threshold.
  4. Supports exact full-state serialization (`get_state` / `load_state`) for bit-exact
     mid-stream checkpointing and resumption (`max_abs_diff == 0.0`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class OnlineThresholdConfig:
    """Pre-specified configuration for `PastOnlyAdaptiveThresholdController`."""

    tau_init: float
    target_percentile: float = 97.0
    rolling_window_s: float = 3600.0
    step_s: float = 5.0
    guard_delay_s: float = 60.0
    min_quiescent_samples: int = 60
    ewma_alpha: float = 0.05
    fp_freeze_ceiling: float = 0.20
    freeze_on_score_ge_tau: bool = True
    freeze_during_alarm_or_refractory: bool = True
    tau_min: float = 0.05
    tau_max: float = 0.995
    clear_pending_on_gap: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.tau_init)):
            raise ValueError(f"tau_init must be finite, got {self.tau_init!r}")
        if not (0.0 < float(self.target_percentile) < 100.0):
            raise ValueError(
                f"target_percentile must lie in (0, 100), got {self.target_percentile!r}"
            )
        if float(self.rolling_window_s) <= 0.0:
            raise ValueError(f"rolling_window_s must be > 0, got {self.rolling_window_s!r}")
        if float(self.step_s) <= 0.0:
            raise ValueError(f"step_s must be > 0, got {self.step_s!r}")
        if float(self.guard_delay_s) < 0.0:
            raise ValueError(f"guard_delay_s must be >= 0, got {self.guard_delay_s!r}")
        if int(self.min_quiescent_samples) < 1:
            raise ValueError(
                f"min_quiescent_samples must be >= 1, got {self.min_quiescent_samples!r}"
            )
        if not (0.0 < float(self.ewma_alpha) <= 1.0):
            raise ValueError(f"ewma_alpha must lie in (0, 1], got {self.ewma_alpha!r}")
        if not (0.0 < float(self.fp_freeze_ceiling) <= 1.0):
            raise ValueError(
                f"fp_freeze_ceiling must lie in (0, 1], got {self.fp_freeze_ceiling!r}"
            )
        if not (0.0 <= float(self.tau_min) <= float(self.tau_max) <= 1.0):
            raise ValueError(
                f"Invalid bounds: tau_min={self.tau_min}, tau_max={self.tau_max}"
            )

    @property
    def max_baseline_samples(self) -> int:
        return max(
            int(self.min_quiescent_samples),
            int(round(float(self.rolling_window_s) / float(self.step_s))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau_init": float(self.tau_init),
            "target_percentile": float(self.target_percentile),
            "rolling_window_s": float(self.rolling_window_s),
            "step_s": float(self.step_s),
            "guard_delay_s": float(self.guard_delay_s),
            "min_quiescent_samples": int(self.min_quiescent_samples),
            "ewma_alpha": float(self.ewma_alpha),
            "fp_freeze_ceiling": float(self.fp_freeze_ceiling),
            "freeze_on_score_ge_tau": bool(self.freeze_on_score_ge_tau),
            "freeze_during_alarm_or_refractory": bool(self.freeze_during_alarm_or_refractory),
            "tau_min": float(self.tau_min),
            "tau_max": float(self.tau_max),
            "clear_pending_on_gap": bool(self.clear_pending_on_gap),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> OnlineThresholdConfig:
        return cls(
            tau_init=float(payload["tau_init"]),
            target_percentile=float(payload.get("target_percentile", 97.0)),
            rolling_window_s=float(payload.get("rolling_window_s", 3600.0)),
            step_s=float(payload.get("step_s", 5.0)),
            guard_delay_s=float(payload.get("guard_delay_s", 60.0)),
            min_quiescent_samples=int(payload.get("min_quiescent_samples", 60)),
            ewma_alpha=float(payload.get("ewma_alpha", 0.05)),
            fp_freeze_ceiling=float(payload.get("fp_freeze_ceiling", 0.20)),
            freeze_on_score_ge_tau=bool(payload.get("freeze_on_score_ge_tau", True)),
            freeze_during_alarm_or_refractory=bool(
                payload.get("freeze_during_alarm_or_refractory", True)
            ),
            tau_min=float(payload.get("tau_min", 0.05)),
            tau_max=float(payload.get("tau_max", 0.995)),
            clear_pending_on_gap=bool(payload.get("clear_pending_on_gap", True)),
        )


@dataclass(frozen=True)
class ThresholdUpdateReceipt:
    """Per-decision-step causal audit receipt emitted by `PastOnlyAdaptiveThresholdController`."""

    decision_time_s: float
    tau_used: float
    tau_after: float
    admitted_to_pending: bool
    baseline_updated: bool
    frozen: bool
    freeze_reason: str | None
    n_pending_guard: int
    n_quiescent_baseline: int
    empirical_quantile: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_time_s": float(self.decision_time_s),
            "tau_used": float(self.tau_used),
            "tau_after": float(self.tau_after),
            "admitted_to_pending": bool(self.admitted_to_pending),
            "baseline_updated": bool(self.baseline_updated),
            "frozen": bool(self.frozen),
            "freeze_reason": self.freeze_reason,
            "n_pending_guard": int(self.n_pending_guard),
            "n_quiescent_baseline": int(self.n_quiescent_baseline),
            "empirical_quantile": (
                None if self.empirical_quantile is None else float(self.empirical_quantile)
            ),
        }


class PastOnlyAdaptiveThresholdController:
    """Strictly past-only causal adaptive threshold controller with anti-preictal-absorption guard.

    Ordering invariant at decision time `t`:
      1. `prepare_threshold_for_time(t)` matures previously buffered quiescent scores with
         `t_j <= t - guard_delay_s` and returns `tau_used(t)` BEFORE observing `s(t)`.
      2. Downstream caller computes binary exceedance `I(s(t) >= tau_used(t))` and updates
         causal Firing Power / hysteresis / refractory state using ONLY `<= t`.
      3. `observe_post_decision(t, score_t, firing_power_t, alarm_active_t, refractory_active_t)`
         applies the observable freeze guard and, strictly when quiescent, records `(t, score_t)`
         for future maturation and updates `tau` via bounded EWMA for step `t + step_s`.
    """

    def __init__(self, config: OnlineThresholdConfig) -> None:
        self.config = config
        self._tau_current: float = self._clamp(float(config.tau_init))
        self._pending_guard: deque[tuple[float, float]] = deque()
        self._baseline_buffer: deque[tuple[float, float]] = deque()
        self._last_decision_time_s: float | None = None
        self._n_steps_seen: int = 0
        self._n_updates: int = 0
        self._n_frozen_steps: int = 0

    def _clamp(self, value: float) -> float:
        return float(min(max(float(value), float(self.config.tau_min)), float(self.config.tau_max)))

    @property
    def tau_current(self) -> float:
        return float(self._tau_current)

    @property
    def n_quiescent_baseline(self) -> int:
        return len(self._baseline_buffer)

    @property
    def n_pending_guard(self) -> int:
        return len(self._pending_guard)

    def on_recording_gap(self) -> None:
        """Handle a physical recording discontinuity safely without discarding long-term warm prior."""
        if self.config.clear_pending_on_gap:
            self._pending_guard.clear()

    def _mature_past_samples(self, decision_time_s: float) -> None:
        """Promote past quiescent samples satisfying `t_j <= decision_time_s - guard_delay_s`."""
        cutoff = float(decision_time_s) - float(self.config.guard_delay_s) + 1e-9
        while self._pending_guard and self._pending_guard[0][0] <= cutoff:
            self._baseline_buffer.append(self._pending_guard.popleft())

        # Expire samples older than rolling_window_s + guard_delay_s or exceeding max capacity
        min_keep_t = float(decision_time_s) - (
            float(self.config.rolling_window_s) + float(self.config.guard_delay_s)
        )
        max_len = self.config.max_baseline_samples
        while self._baseline_buffer and (
            len(self._baseline_buffer) > max_len or self._baseline_buffer[0][0] < min_keep_t - 1e-9
        ):
            self._baseline_buffer.popleft()

    def prepare_threshold_for_time(self, decision_time_s: float) -> float:
        """Return strictly past-only threshold `tau_used(t)` BEFORE observing `score(t)`."""
        t = float(decision_time_s)
        if not math.isfinite(t):
            raise ValueError(f"Non-finite decision_time_s: {decision_time_s!r}")
        if self._last_decision_time_s is not None and t < self._last_decision_time_s - 1e-9:
            raise ValueError(
                f"Non-monotonic decision_time_s in PastOnlyAdaptiveThresholdController: "
                f"{t} < {self._last_decision_time_s}."
            )
        self._mature_past_samples(t)
        return float(self._tau_current)

    def observe_post_decision(
        self,
        *,
        decision_time_s: float,
        score: float,
        tau_used: float,
        firing_power: float,
        alarm_active: bool,
        refractory_active: bool,
    ) -> ThresholdUpdateReceipt:
        """Apply observable freeze guard after step `t` and update `tau` strictly for `t + step_s`."""
        t = float(decision_time_s)
        s = float(score)
        fp = float(firing_power)
        if not (math.isfinite(t) and math.isfinite(s) and math.isfinite(fp)):
            raise ValueError(
                f"Non-finite inputs to observe_post_decision: t={t}, score={s}, fp={fp}"
            )
        if self._last_decision_time_s is not None and t < self._last_decision_time_s - 1e-9:
            raise ValueError(
                f"Non-monotonic decision_time_s in observe_post_decision: "
                f"{t} < {self._last_decision_time_s}."
            )

        self._last_decision_time_s = t
        self._n_steps_seen += 1

        freeze_reason: str | None = None
        if self.config.freeze_during_alarm_or_refractory and (bool(alarm_active) or bool(refractory_active)):
            freeze_reason = "alarm_or_refractory_active"
        elif fp >= float(self.config.fp_freeze_ceiling):
            freeze_reason = "firing_power_ge_freeze_ceiling"
        elif self.config.freeze_on_score_ge_tau and s >= float(tau_used):
            freeze_reason = "score_ge_tau_current"

        frozen = freeze_reason is not None
        admitted = False
        baseline_updated = False
        empirical_q: float | None = None

        if frozen:
            self._n_frozen_steps += 1
        else:
            # Admit strictly quiescent sample; wait guard_delay_s before it can influence baseline.
            self._pending_guard.append((t, s))
            admitted = True
            if float(self.config.guard_delay_s) == 0.0:
                self._mature_past_samples(t)

            if len(self._baseline_buffer) >= int(self.config.min_quiescent_samples):
                vals = np.fromiter(
                    (v for _, v in self._baseline_buffer),
                    dtype=np.float64,
                    count=len(self._baseline_buffer),
                )
                empirical_q = float(np.percentile(vals, float(self.config.target_percentile)))
                eta = float(self.config.ewma_alpha)
                updated_tau = (1.0 - eta) * float(self._tau_current) + eta * empirical_q
                self._tau_current = self._clamp(updated_tau)
                baseline_updated = True
                self._n_updates += 1

        return ThresholdUpdateReceipt(
            decision_time_s=t,
            tau_used=float(tau_used),
            tau_after=float(self._tau_current),
            admitted_to_pending=admitted,
            baseline_updated=baseline_updated,
            frozen=frozen,
            freeze_reason=freeze_reason,
            n_pending_guard=len(self._pending_guard),
            n_quiescent_baseline=len(self._baseline_buffer),
            empirical_quantile=empirical_q,
        )

    def step(
        self,
        *,
        decision_time_s: float,
        score: float,
        firing_power: float,
        alarm_active: bool,
        refractory_active: bool,
    ) -> ThresholdUpdateReceipt:
        """Convenience single-call wrapper executing prepare -> post-decision observe in causal order."""
        tau_used = self.prepare_threshold_for_time(decision_time_s)
        return self.observe_post_decision(
            decision_time_s=decision_time_s,
            score=score,
            tau_used=tau_used,
            firing_power=firing_power,
            alarm_active=alarm_active,
            refractory_active=refractory_active,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "tau_current": float(self._tau_current),
            "n_steps_seen": int(self._n_steps_seen),
            "n_updates": int(self._n_updates),
            "n_frozen_steps": int(self._n_frozen_steps),
            "n_pending_guard": len(self._pending_guard),
            "n_quiescent_baseline": len(self._baseline_buffer),
            "last_decision_time_s": self._last_decision_time_s,
        }

    def get_state(self) -> dict[str, Any]:
        """Serialize complete controller state for bit-exact checkpoint/resume (`max_abs_diff == 0.0`)."""
        return {
            "config": self.config.to_dict(),
            "tau_current": float(self._tau_current),
            "pending_guard": [[float(t), float(v)] for t, v in self._pending_guard],
            "baseline_buffer": [[float(t), float(v)] for t, v in self._baseline_buffer],
            "last_decision_time_s": self._last_decision_time_s,
            "n_steps_seen": int(self._n_steps_seen),
            "n_updates": int(self._n_updates),
            "n_frozen_steps": int(self._n_frozen_steps),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore exact serialized controller state."""
        self.config = OnlineThresholdConfig.from_dict(state["config"])
        self._tau_current = float(state["tau_current"])
        self._pending_guard = deque(
            (float(pair[0]), float(pair[1])) for pair in state.get("pending_guard", [])
        )
        self._baseline_buffer = deque(
            (float(pair[0]), float(pair[1])) for pair in state.get("baseline_buffer", [])
        )
        last_t = state.get("last_decision_time_s")
        self._last_decision_time_s = None if last_t is None else float(last_t)
        self._n_steps_seen = int(state.get("n_steps_seen", 0))
        self._n_updates = int(state.get("n_updates", 0))
        self._n_frozen_steps = int(state.get("n_frozen_steps", 0))

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> PastOnlyAdaptiveThresholdController:
        ctrl = cls(OnlineThresholdConfig.from_dict(state["config"]))
        ctrl.load_state(state)
        return ctrl
