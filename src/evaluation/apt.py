"""Standalone Adaptive Percentile Thresholding (`APT`) module (Phase 04).

Selects the per-window score binarization threshold `score_threshold` strictly from interictal
development/calibration scores via a pre-specified target interictal exceedance percentile
(e.g., `interictal_fa_pct = 3.0 -> 97th percentile`) and pairs it with explicitly decoupled
Firing Power thresholds `(fp_thr_on, fp_thr_off)`.

Design invariants:
  1. Never inspects `outer_test` (`assert_no_outer_test_leakage` -> `OuterTestLeakageError`).
  2. Rejects `NaN`/`Inf` scores fail-closed.
  3. Never silently mixes preictal windows into the interictal quantile pool when interictal count
     is insufficient; abstains cleanly (`selected_score_threshold = float("inf")`, 0 alarms).
  4. Detects constant interictal score collapse and abstains cleanly instead of triggering 100% alarms.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from src.data.schema import LabelClass
from src.evaluation.alarm_policy import AlarmPolicyConfig
from src.evaluation.validator import (
    PredictionRow,
    assert_no_outer_test_leakage,
    sha256_canonical_json,
)


APT_TIE_POLICIES: frozenset[str] = frozenset(
    {"abstain_on_upper_ceiling_collapse", "allow_ties_with_warning"}
)


@dataclass(frozen=True)
class APTConfig:
    """Configuration for standalone Adaptive Percentile Thresholding (`APT`)."""

    interictal_fa_pct: float = 3.0
    min_interictal_samples: int = 30
    tie_policy: str = "abstain_on_upper_ceiling_collapse"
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
        if not (0.0 < float(self.interictal_fa_pct) < 100.0):
            raise ValueError(
                f"interictal_fa_pct must lie strictly in (0, 100), got {self.interictal_fa_pct}"
            )
        if int(self.min_interictal_samples) < 1:
            raise ValueError(f"min_interictal_samples must be >= 1, got {self.min_interictal_samples}")
        if self.tie_policy not in APT_TIE_POLICIES:
            raise ValueError(
                f"Unsupported tie_policy={self.tie_policy!r}; expected one of {sorted(APT_TIE_POLICIES)}."
            )
        # Validate decoupled alarm policy invariants upfront.
        AlarmPolicyConfig(
            score_threshold=0.5,
            fp_thr_on=self.fp_thr_on,
            fp_thr_off=self.fp_thr_off,
            fp_window_s=self.fp_window_s,
            step_s=self.step_s,
            suppression_s=self.suppression_s,
            suppression_anchor=self.suppression_anchor,
            gap_factor=self.gap_factor,
            fp_warmup_policy=self.fp_warmup_policy,
            reset_on_record_boundary=self.reset_on_record_boundary,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "apt",
            "interictal_fa_pct": float(self.interictal_fa_pct),
            "target_percentile": float(100.0 - float(self.interictal_fa_pct)),
            "min_interictal_samples": int(self.min_interictal_samples),
            "tie_policy": self.tie_policy,
            "fp_thr_on": float(self.fp_thr_on),
            "fp_thr_off": float(self.fp_thr_off),
            "fp_window_s": float(self.fp_window_s),
            "step_s": float(self.step_s),
            "suppression_s": float(self.suppression_s),
            "suppression_anchor": self.suppression_anchor,
            "gap_factor": float(self.gap_factor),
            "fp_warmup_policy": self.fp_warmup_policy,
            "reset_on_record_boundary": bool(self.reset_on_record_boundary),
        }


@dataclass(frozen=True)
class APTResult:
    """Full provenance result emitted by `AdaptivePercentileThresholdSelector`."""

    method: str
    status: str  # "SELECTED" | "ABSTAINED"
    abstained: bool
    abstention_reason: str | None
    selected_score_threshold: float
    target_percentile: float
    interictal_fa_pct: float
    empirical_interictal_exceedance_rate: float | None
    strict_gt_exceedance_rate: float | None
    weak_ge_exceedance_rate: float | None
    tie_count_at_threshold: int
    tie_fraction_at_threshold: float
    tie_policy: str
    n_total_samples: int
    n_interictal_samples: int
    interictal_quantiles: dict[str, float | None]
    selection_role: str
    selection_window_ids_sha256: str
    alarm_policy_config: AlarmPolicyConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "status": self.status,
            "abstained": bool(self.abstained),
            "abstention_reason": self.abstention_reason,
            "selected_score_threshold": (
                "inf"
                if math.isinf(self.selected_score_threshold) and self.selected_score_threshold > 0
                else float(self.selected_score_threshold)
            ),
            "target_percentile": float(self.target_percentile),
            "interictal_fa_pct": float(self.interictal_fa_pct),
            "empirical_interictal_exceedance_rate": self.empirical_interictal_exceedance_rate,
            "strict_gt_exceedance_rate": self.strict_gt_exceedance_rate,
            "weak_ge_exceedance_rate": self.weak_ge_exceedance_rate,
            "tie_count_at_threshold": int(self.tie_count_at_threshold),
            "tie_fraction_at_threshold": float(self.tie_fraction_at_threshold),
            "tie_policy": self.tie_policy,
            "n_total_samples": int(self.n_total_samples),
            "n_interictal_samples": int(self.n_interictal_samples),
            "interictal_quantiles": dict(self.interictal_quantiles),
            "selection_role": self.selection_role,
            "selection_window_ids_sha256": self.selection_window_ids_sha256,
            "alarm_policy_config": self.alarm_policy_config.to_dict(),
        }


class AdaptivePercentileThresholdSelector:
    """Standalone Adaptive Percentile Thresholding (`APT`) selector with fail-closed guards."""

    def __init__(self, config: APTConfig | None = None) -> None:
        self.config = config or APTConfig()

    def _build_alarm_policy_config(self, score_threshold: float) -> AlarmPolicyConfig:
        return AlarmPolicyConfig(
            score_threshold=float(score_threshold),
            fp_thr_on=self.config.fp_thr_on,
            fp_thr_off=self.config.fp_thr_off,
            fp_window_s=self.config.fp_window_s,
            step_s=self.config.step_s,
            suppression_s=self.config.suppression_s,
            suppression_anchor=self.config.suppression_anchor,
            gap_factor=self.config.gap_factor,
            fp_warmup_policy=self.config.fp_warmup_policy,
            reset_on_record_boundary=self.config.reset_on_record_boundary,
        )

    def select(
        self,
        rows: Sequence[PredictionRow],
        *,
        scores: np.ndarray | None = None,
        selection_role: str | None = None,
    ) -> APTResult:
        """Select decoupled `score_threshold` from interictal rows in development/calibration split."""
        assert_no_outer_test_leakage(rows, context="AdaptivePercentileThresholdSelector.select")

        if scores is None:
            score_arr = np.asarray([r.raw_prediction for r in rows], dtype=np.float64)
        else:
            score_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
            if len(score_arr) != len(rows):
                raise ValueError(f"scores length ({len(score_arr)}) != rows length ({len(rows)}).")

        if len(score_arr) > 0 and not np.all(np.isfinite(score_arr)):
            raise ValueError("Non-finite prediction scores supplied to AdaptivePercentileThresholdSelector.")

        role_name = selection_role or (rows[0].split_role if rows else "")
        inter_indices = [
            idx for idx, r in enumerate(rows) if r.label_class == LabelClass.INTERICTAL.value
        ]
        inter_scores = score_arr[inter_indices] if inter_indices else np.zeros(0, dtype=np.float64)
        inter_wids = [rows[idx].window_id for idx in inter_indices]
        wids_sha = sha256_canonical_json(inter_wids)

        target_pct = float(100.0 - float(self.config.interictal_fa_pct))

        def _quantiles_summary(arr: np.ndarray) -> dict[str, float | None]:
            if len(arr) == 0:
                return {k: None for k in ("min", "p50", "p75", "p90", "p95", "p97", "p99", "max")}
            return {
                "min": float(np.min(arr)),
                "p50": float(np.percentile(arr, 50.0)),
                "p75": float(np.percentile(arr, 75.0)),
                "p90": float(np.percentile(arr, 90.0)),
                "p95": float(np.percentile(arr, 95.0)),
                "p97": float(np.percentile(arr, 97.0)),
                "p99": float(np.percentile(arr, 99.0)),
                "max": float(np.max(arr)),
            }

        quantiles = _quantiles_summary(inter_scores)

        if len(inter_scores) < int(self.config.min_interictal_samples):
            reason = (
                f"insufficient_interictal_samples(n={len(inter_scores)} < "
                f"min_interictal_samples={self.config.min_interictal_samples})"
            )
            return APTResult(
                method="apt",
                status="ABSTAINED",
                abstained=True,
                abstention_reason=reason,
                selected_score_threshold=float("inf"),
                target_percentile=target_pct,
                interictal_fa_pct=float(self.config.interictal_fa_pct),
                empirical_interictal_exceedance_rate=0.0 if len(inter_scores) > 0 else None,
                strict_gt_exceedance_rate=0.0 if len(inter_scores) > 0 else None,
                weak_ge_exceedance_rate=0.0 if len(inter_scores) > 0 else None,
                tie_count_at_threshold=0,
                tie_fraction_at_threshold=0.0,
                tie_policy=self.config.tie_policy,
                n_total_samples=len(rows),
                n_interictal_samples=len(inter_scores),
                interictal_quantiles=quantiles,
                selection_role=role_name,
                selection_window_ids_sha256=wids_sha,
                alarm_policy_config=self._build_alarm_policy_config(float("inf")),
            )

        if float(np.ptp(inter_scores)) < 1e-12:
            reason = f"constant_interictal_scores(value={float(inter_scores[0]):.6g})"
            return APTResult(
                method="apt",
                status="ABSTAINED",
                abstained=True,
                abstention_reason=reason,
                selected_score_threshold=float("inf"),
                target_percentile=target_pct,
                interictal_fa_pct=float(self.config.interictal_fa_pct),
                empirical_interictal_exceedance_rate=0.0,
                strict_gt_exceedance_rate=0.0,
                weak_ge_exceedance_rate=1.0,
                tie_count_at_threshold=len(inter_scores),
                tie_fraction_at_threshold=1.0,
                tie_policy=self.config.tie_policy,
                n_total_samples=len(rows),
                n_interictal_samples=len(inter_scores),
                interictal_quantiles=quantiles,
                selection_role=role_name,
                selection_window_ids_sha256=wids_sha,
                alarm_policy_config=self._build_alarm_policy_config(float("inf")),
            )

        selected_tau = float(np.percentile(inter_scores, target_pct))
        tie_mask = np.isclose(inter_scores, selected_tau, rtol=0.0, atol=1e-12)
        tie_count = int(np.sum(tie_mask))
        tie_fraction = float(tie_count) / float(len(inter_scores))
        strict_gt_exceed = float(np.mean(inter_scores > selected_tau))
        weak_ge_exceed = float(np.mean(inter_scores >= selected_tau))

        # Severe upper-ceiling tie collapse audit: if tau == max(inter_scores) and weak >= fires on
        # > max(0.25, 3 * target_fa_rate) while strict > fires on 0%, abstain cleanly under strict tie policy!
        max_inter = float(np.max(inter_scores))
        collapse_floor = max(0.25, 3.0 * float(self.config.interictal_fa_pct) / 100.0)
        is_upper_ceiling_collapse = (
            math.isclose(selected_tau, max_inter, rel_tol=0.0, abs_tol=1e-12)
            and weak_ge_exceed > collapse_floor
        )
        if (
            is_upper_ceiling_collapse
            and self.config.tie_policy == "abstain_on_upper_ceiling_collapse"
        ):
            reason = (
                f"upper_ceiling_tie_collapse(tau={selected_tau:.6g},weak_ge={weak_ge_exceed:.4f},"
                f"strict_gt={strict_gt_exceed:.4f},tie_fraction={tie_fraction:.4f})"
            )
            return APTResult(
                method="apt",
                status="ABSTAINED",
                abstained=True,
                abstention_reason=reason,
                selected_score_threshold=float("inf"),
                target_percentile=target_pct,
                interictal_fa_pct=float(self.config.interictal_fa_pct),
                empirical_interictal_exceedance_rate=0.0,
                strict_gt_exceedance_rate=strict_gt_exceed,
                weak_ge_exceedance_rate=weak_ge_exceed,
                tie_count_at_threshold=tie_count,
                tie_fraction_at_threshold=tie_fraction,
                tie_policy=self.config.tie_policy,
                n_total_samples=len(rows),
                n_interictal_samples=len(inter_scores),
                interictal_quantiles=quantiles,
                selection_role=role_name,
                selection_window_ids_sha256=wids_sha,
                alarm_policy_config=self._build_alarm_policy_config(float("inf")),
            )

        return APTResult(
            method="apt",
            status="SELECTED",
            abstained=False,
            abstention_reason=None,
            selected_score_threshold=selected_tau,
            target_percentile=target_pct,
            interictal_fa_pct=float(self.config.interictal_fa_pct),
            empirical_interictal_exceedance_rate=weak_ge_exceed,
            strict_gt_exceedance_rate=strict_gt_exceed,
            weak_ge_exceedance_rate=weak_ge_exceed,
            tie_count_at_threshold=tie_count,
            tie_fraction_at_threshold=tie_fraction,
            tie_policy=self.config.tie_policy,
            n_total_samples=len(rows),
            n_interictal_samples=len(inter_scores),
            interictal_quantiles=quantiles,
            selection_role=role_name,
            selection_window_ids_sha256=wids_sha,
            alarm_policy_config=self._build_alarm_policy_config(selected_tau),
        )
