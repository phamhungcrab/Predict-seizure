"""Standalone Learn-Then-Test (`LTT`) risk-control selector & Stage-4 Monte Carlo stress suite (Phase 04).

Fixes `AUD-26` from `pipeline_3e_v17` Module 9 (`select_threshold_ltt`):
  1. **A-Priori / Disjoint Candidate Grid**: Builds descending grid `Lambda = {l_1 > l_2 > ... > l_M}`
     deterministically (`fixed_uniform` on `[0, 1]` or quantiles of strictly disjoint `inner_validation`),
     NEVER from `np.unique(calib_inter_scores)` of the risk-testing set itself.
  2. **Fixed-Sequence Testing (`Angelopoulos et al. 2021, arXiv:2110.01052`)**: Steps monotonically
     from strictest `l_1` downward and stops at the FIRST `l_k` where `p_k > delta` (controlling
     FWER <= delta under valid super-uniform p-values without Bonferroni penalty). If `p_1 > delta`,
     explicitly abstains (`abstained=True`, `selected_score_threshold=float("inf")`, 0 alarms).
  3. **Exact Binomial Tail & Hoeffding-Bentkus P-Values** across both `contiguous_block` and
     `window_naive_iid` risk-testing units.
  4. **Mandatory Statistical Guarantee Audit Gate**: Computes minimum independent unit count
     `N_min(alpha, delta)`, lag-1 autocorrelation `rho_1`, Ljung-Box Q p-value, and diagnostic AR(1)
     `n_eff` (NEVER substituted into Hoeffding-Bentkus to claim a formal guarantee!). Emits
     `LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE` whenever temporal dependence or insufficient independent
     units violate i.i.d./exchangeable assumptions, and `LTT_ABSTAINED_NO_CERTIFIED_THRESHOLD` when
     zero thresholds are certified.
  5. **Stage-4 Monte Carlo Stress Suite (`run_ltt_statistical_stress_suite`)**: Evaluates empirical
     FWER across 6 synthetic regimes (`iid_bernoulli`, `ar1_positively_autocorrelated_markov`,
     `block_correlated`, `overlapping_sliding_windows`, `small_calibration_sample_size`,
     `no_valid_threshold_high_base_rate`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom as scipy_binom, chi2 as scipy_chi2

from src.data.schema import LabelClass
from src.evaluation.alarm_policy import AlarmPolicyConfig
from src.evaluation.calibration import assert_disjoint_calibration_and_threshold_scopes
from src.evaluation.validator import (
    PredictionRow,
    assert_no_outer_test_leakage,
    sha256_canonical_json,
)

LTT_PVALUE_MODES: frozenset[str] = frozenset({"exact_binomial_tail", "hoeffding_bentkus"})
LTT_OBSERVATION_UNITS: frozenset[str] = frozenset({"contiguous_block", "window_naive_iid"})
LTT_GRID_MODES: frozenset[str] = frozenset({"fixed_uniform", "disjoint_reference_quantiles"})
LTT_BLOCK_AGGREGATIONS: frozenset[str] = frozenset({"auto", "mean", "any"})
LTT_PARTIAL_BLOCK_POLICIES: frozenset[str] = frozenset(
    {"drop_under_min_fraction", "retain_all_with_warning"}
)


def exact_binomial_tail_pvalue(k: int, n: int, alpha: float) -> float:
    """Exact super-uniform Binomial tail p-value `P(Bin(n, alpha) <= k)` for binary `{0, 1}` losses."""
    if n <= 0:
        return 1.0
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return float(min(1.0, max(0.0, float(scipy_binom.cdf(int(k), int(n), float(alpha))))))


def hoeffding_bentkus_pvalue(r_hat: float, n: int, alpha: float) -> float:
    """Hoeffding-Bentkus p-value for i.i.d. bounded `[0, 1]` losses (Angelopoulos et al. 2021)."""
    if n <= 0:
        return 1.0
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    r = float(r_hat)
    a = float(alpha)
    if r >= a:
        return 1.0
    r_clamped = max(0.0, r)
    bentkus_p = math.e * float(scipy_binom.cdf(int(math.ceil(int(n) * r_clamped)), int(n), a))
    if r_clamped <= 0.0:
        h1 = -math.log(1.0 - a)
    else:
        h1 = r_clamped * math.log(r_clamped / a) + (1.0 - r_clamped) * math.log(
            (1.0 - r_clamped) / (1.0 - a)
        )
    hoeffding_p = math.exp(-float(n) * h1)
    return float(min(1.0, max(0.0, min(bentkus_p, hoeffding_p))))


def compute_min_independent_units(
    alpha: float,
    delta: float,
    *,
    pvalue_mode: str = "exact_binomial_tail",
) -> dict[str, int]:
    """Exact algebraic minimum sample size N_min(alpha, delta) required to ever certify at R_hat=0.

    Returns both:
      - `min_units_exact_binomial`: ceil(ln(delta) / ln(1 - alpha))
        (equals Hoeffding KL bound at R_hat = 0: (1 - alpha)^N <= delta)
      - `min_units_bentkus`: ceil(ln(delta / e) / ln(1 - alpha))
        (pure Bentkus bound e * (1 - alpha)^N <= delta)
      - `min_units_active`: effective minimum units for the selected `pvalue_mode`
    """
    a = float(alpha)
    d = float(delta)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not (0.0 < d < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    if pvalue_mode not in LTT_PVALUE_MODES:
        raise ValueError(f"Unsupported pvalue_mode={pvalue_mode!r}")

    denom = math.log(1.0 - a)
    n_exact = int(math.ceil(math.log(d) / denom))
    n_bentkus = int(math.ceil(math.log(d / math.e) / denom))
    # Note: Hoeffding-Bentkus = min(Hoeffding, Bentkus), so at R_hat=0 Hoeffding matches (1-alpha)^N.
    # For conservative audit gate reporting, we expose both exact/Hoeffding and pure-Bentkus floors.
    return {
        "min_units_exact_binomial": max(1, n_exact),
        "min_units_hoeffding_kl": max(1, n_exact),
        "min_units_bentkus": max(1, n_bentkus),
        "min_units_active": max(1, n_exact),
    }


def compute_dependence_diagnostics(
    values: np.ndarray,
    *,
    max_lag: int = 10,
    ljung_box_alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute lag-1 autocorrelation, Ljung-Box Q p-value, and diagnostic-only AR(1) n_eff.

    IMPORTANT:
      - `diagnostic_ar1_n_eff` is strictly an audit diagnostic illustrating dependence loss;
        it is NEVER substituted into Hoeffding-Bentkus or Binomial p-values to claim formal risk control.
      - Ljung-Box non-rejection (`p >= ljung_box_alpha`) is NEVER proof of independence or exchangeability!
    """
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    n = len(x)
    if n < 3:
        return {
            "n_units": n,
            "lag1_autocorr": None,
            "ljung_box_q": None,
            "ljung_box_lags": 0,
            "ljung_box_p_value": None,
            "ljung_box_rejected_iid": False,
            "ljung_box_non_rejection_is_not_proof_of_independence_or_exchangeability": True,
            "diagnostic_ar1_n_eff": float(n),
            "diagnostic_only_never_substituted_into_hb": True,
        }

    xc = x - float(np.mean(x))
    denom = float(np.dot(xc, xc))
    if denom <= 1e-15:
        return {
            "n_units": n,
            "lag1_autocorr": 0.0,
            "ljung_box_q": 0.0,
            "ljung_box_lags": 0,
            "ljung_box_p_value": 1.0,
            "ljung_box_rejected_iid": False,
            "ljung_box_non_rejection_is_not_proof_of_independence_or_exchangeability": True,
            "diagnostic_ar1_n_eff": float(n),
            "diagnostic_only_never_substituted_into_hb": True,
        }

    h = min(int(max_lag), max(1, n // 4), n - 2)
    acf: list[float] = []
    q_stat = 0.0
    for lag in range(1, h + 1):
        r_k = float(np.dot(xc[:-lag], xc[lag:]) / denom)
        acf.append(r_k)
        q_stat += (r_k * r_k) / float(n - lag)
    q_stat *= float(n * (n + 2))
    lb_p = float(scipy_chi2.sf(q_stat, df=h)) if h >= 1 else 1.0

    rho1 = float(acf[0])
    rho_clamped = max(-0.999, min(0.999, rho1))
    n_eff = max(1.0, float(n) * (1.0 - rho_clamped) / (1.0 + rho_clamped))
    rejected_iid = bool(lb_p < float(ljung_box_alpha))

    return {
        "n_units": n,
        "lag1_autocorr": rho1,
        "ljung_box_q": float(q_stat),
        "ljung_box_lags": h,
        "ljung_box_p_value": lb_p,
        "ljung_box_rejected_iid": rejected_iid,
        "ljung_box_non_rejection_is_not_proof_of_independence_or_exchangeability": not rejected_iid,
        "diagnostic_ar1_n_eff": float(n_eff),
        "diagnostic_only_never_substituted_into_hb": True,
    }


@dataclass(frozen=True)
class LTTConfig:
    """Configuration for standalone Learn-Then-Test (`LTT`) with Fixed-Sequence Testing."""

    alpha: float = 0.03
    delta: float = 0.10
    pvalue_mode: str = "exact_binomial_tail"
    observation_unit: str = "contiguous_block"
    block_duration_s: float = 900.0
    block_loss_aggregation: str = "auto"
    grid_mode: str = "fixed_uniform"
    grid_size: int = 201
    window_s: float = 10.0
    step_s: float = 5.0
    gap_factor: float = 1.5
    autocorr_warning_threshold: float = 0.10
    ljung_box_alpha: float = 0.05
    allow_heuristic_fallback: bool = False
    assume_verified_exchangeable_sampling: bool = False
    partial_block_policy: str = "drop_under_min_fraction"
    min_block_duration_fraction: float = 0.5
    fp_thr_on: float = 0.50
    fp_thr_off: float = 0.25
    fp_window_s: float = 60.0
    suppression_s: float = 900.0
    suppression_anchor: str = "post_deactivation"
    fp_warmup_policy: str = "fixed_denominator"
    reset_on_record_boundary: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < float(self.alpha) < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {self.alpha}")
        if not (0.0 < float(self.delta) < 1.0):
            raise ValueError(f"delta must lie strictly in (0, 1), got {self.delta}")
        if self.pvalue_mode not in LTT_PVALUE_MODES:
            raise ValueError(f"Unsupported pvalue_mode={self.pvalue_mode!r}")
        if self.observation_unit not in LTT_OBSERVATION_UNITS:
            raise ValueError(f"Unsupported observation_unit={self.observation_unit!r}")
        if self.grid_mode not in LTT_GRID_MODES:
            raise ValueError(f"Unsupported grid_mode={self.grid_mode!r}")
        if self.block_loss_aggregation not in LTT_BLOCK_AGGREGATIONS:
            raise ValueError(f"Unsupported block_loss_aggregation={self.block_loss_aggregation!r}")
        if self.partial_block_policy not in LTT_PARTIAL_BLOCK_POLICIES:
            raise ValueError(f"Unsupported partial_block_policy={self.partial_block_policy!r}")
        if not (0.0 < float(self.min_block_duration_fraction) <= 1.0):
            raise ValueError(
                f"min_block_duration_fraction must lie in (0, 1], got {self.min_block_duration_fraction}"
            )
        if (
            self.observation_unit == "contiguous_block"
            and self.pvalue_mode == "exact_binomial_tail"
            and self.block_loss_aggregation == "mean"
        ):
            raise ValueError(
                "exact_binomial_tail requires binary {0, 1} block losses (use block_loss_aggregation='any' "
                "or 'auto', or switch pvalue_mode='hoeffding_bentkus' for fractional [0, 1] mean block losses)."
            )
        if int(self.grid_size) < 2:
            raise ValueError(f"grid_size must be >= 2, got {self.grid_size}")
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

    @property
    def resolved_block_loss_aggregation(self) -> str:
        if self.block_loss_aggregation != "auto":
            return self.block_loss_aggregation
        return "any" if self.pvalue_mode == "exact_binomial_tail" else "mean"

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "ltt",
            "alpha": float(self.alpha),
            "delta": float(self.delta),
            "pvalue_mode": self.pvalue_mode,
            "observation_unit": self.observation_unit,
            "block_duration_s": float(self.block_duration_s),
            "block_loss_aggregation": self.resolved_block_loss_aggregation,
            "grid_mode": self.grid_mode,
            "grid_size": int(self.grid_size),
            "window_s": float(self.window_s),
            "step_s": float(self.step_s),
            "gap_factor": float(self.gap_factor),
            "autocorr_warning_threshold": float(self.autocorr_warning_threshold),
            "ljung_box_alpha": float(self.ljung_box_alpha),
            "allow_heuristic_fallback": bool(self.allow_heuristic_fallback),
            "assume_verified_exchangeable_sampling": bool(self.assume_verified_exchangeable_sampling),
            "partial_block_policy": self.partial_block_policy,
            "min_block_duration_fraction": float(self.min_block_duration_fraction),
            "fp_thr_on": float(self.fp_thr_on),
            "fp_thr_off": float(self.fp_thr_off),
            "fp_window_s": float(self.fp_window_s),
            "suppression_s": float(self.suppression_s),
            "suppression_anchor": self.suppression_anchor,
            "fp_warmup_policy": self.fp_warmup_policy,
            "reset_on_record_boundary": bool(self.reset_on_record_boundary),
        }


@dataclass(frozen=True)
class LTTResult:
    """Full provenance and statistical guarantee audit result from `LearnThenTestThresholdSelector`."""

    method: str
    status: str  # "CERTIFIED_CANDIDATE_FOUND" | "HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED" | "ABSTAINED"
    guarantee_status: str
    deployment_validity: str  # "STRICT_ABSTAINED" | "HEURISTIC_UNCERTIFIED" | "FORMALLY_CERTIFIED_UNDER_VERIFIED_SAMPLING"
    statistical_assumptions_met: bool
    guarantee_failure_reasons: tuple[str, ...]
    abstained: bool
    abstention_reason: str | None
    selected_score_threshold: float
    fst_candidate_threshold: float | None
    fst_candidate_empirical_risk: float | None
    fst_candidate_pvalue: float | None
    allow_heuristic_fallback: bool
    assume_verified_exchangeable_sampling: bool
    partial_block_policy: str
    n_partial_blocks_dropped: int
    block_duration_stats: dict[str, Any]
    alpha: float
    delta: float
    pvalue_mode: str
    observation_unit: str
    block_loss_aggregation: str
    grid_mode: str
    n_candidates_grid: int
    n_tested: int
    n_accepted: int
    n_interictal_windows: int
    n_risk_units: int
    min_independent_units_info: dict[str, int]
    dependence_diagnostics: dict[str, Any]
    selected_empirical_risk: float | None
    selected_pvalue: float | None
    first_rejected_threshold: float | None
    first_rejected_pvalue: float | None
    selection_role: str
    selection_window_ids_sha256: str
    calibration_scope_audit: dict[str, Any] | None
    alarm_policy_config: AlarmPolicyConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "status": self.status,
            "guarantee_status": self.guarantee_status,
            "deployment_validity": self.deployment_validity,
            "statistical_assumptions_met": bool(self.statistical_assumptions_met),
            "guarantee_failure_reasons": list(self.guarantee_failure_reasons),
            "abstained": bool(self.abstained),
            "abstention_reason": self.abstention_reason,
            "selected_score_threshold": (
                "inf"
                if math.isinf(self.selected_score_threshold) and self.selected_score_threshold > 0
                else float(self.selected_score_threshold)
            ),
            "fst_candidate_threshold": self.fst_candidate_threshold,
            "fst_candidate_empirical_risk": self.fst_candidate_empirical_risk,
            "fst_candidate_pvalue": self.fst_candidate_pvalue,
            "allow_heuristic_fallback": bool(self.allow_heuristic_fallback),
            "assume_verified_exchangeable_sampling": bool(self.assume_verified_exchangeable_sampling),
            "partial_block_policy": self.partial_block_policy,
            "n_partial_blocks_dropped": int(self.n_partial_blocks_dropped),
            "block_duration_stats": dict(self.block_duration_stats),
            "alpha": float(self.alpha),
            "delta": float(self.delta),
            "pvalue_mode": self.pvalue_mode,
            "observation_unit": self.observation_unit,
            "block_loss_aggregation": self.block_loss_aggregation,
            "grid_mode": self.grid_mode,
            "n_candidates_grid": int(self.n_candidates_grid),
            "n_tested": int(self.n_tested),
            "n_accepted": int(self.n_accepted),
            "n_interictal_windows": int(self.n_interictal_windows),
            "n_risk_units": int(self.n_risk_units),
            "min_independent_units_info": dict(self.min_independent_units_info),
            "dependence_diagnostics": dict(self.dependence_diagnostics),
            "selected_empirical_risk": self.selected_empirical_risk,
            "selected_pvalue": self.selected_pvalue,
            "first_rejected_threshold": self.first_rejected_threshold,
            "first_rejected_pvalue": self.first_rejected_pvalue,
            "selection_role": self.selection_role,
            "selection_window_ids_sha256": self.selection_window_ids_sha256,
            "calibration_scope_audit": self.calibration_scope_audit,
            "alarm_policy_config": self.alarm_policy_config.to_dict(),
        }


def build_apriori_candidate_grid(
    *,
    grid_mode: str = "fixed_uniform",
    grid_size: int = 201,
    disjoint_reference_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Build strictly descending candidate grid Lambda = {l_1 > l_2 > ... > l_M} independent of test data.

    NEVER uses the risk-testing sample's own order statistics (`AUD-26` fixed).
    """
    m = int(grid_size)
    if m < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}")
    if grid_mode == "fixed_uniform":
        # Strictest finite threshold 1.0 down to 0.0; prepend slightly > 1.0 (1.0 + 1e-6) only if desired?
        # Keep exact closed [1.0, 0.0] descending grid so l_1 = 1.0 is the strictest candidate in [0, 1].
        return np.linspace(1.0, 0.0, m, dtype=np.float64)
    if grid_mode == "disjoint_reference_quantiles":
        if disjoint_reference_scores is None or len(disjoint_reference_scores) == 0:
            raise ValueError(
                "grid_mode='disjoint_reference_quantiles' requires non-empty disjoint_reference_scores."
            )
        ref = np.asarray(disjoint_reference_scores, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(ref)):
            raise ValueError("Non-finite values in disjoint_reference_scores.")
        probs = np.linspace(1.0, 0.0, m, dtype=np.float64)
        grid = np.quantile(ref, probs)
        # Deduplicate while preserving strict descending order.
        uniq_desc = np.unique(grid)[::-1]
        return uniq_desc.astype(np.float64)
    raise ValueError(f"Unsupported grid_mode={grid_mode!r}")


def _group_interictal_contiguous_blocks(
    inter_rows: Sequence[PredictionRow],
    inter_scores: np.ndarray,
    *,
    block_duration_s: float,
    step_s: float,
    gap_factor: float,
    partial_block_policy: str = "drop_under_min_fraction",
    min_block_duration_fraction: float = 0.5,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Group chronologically ordered interictal rows into non-overlapping contiguous blocks with duration audit."""
    if partial_block_policy not in LTT_PARTIAL_BLOCK_POLICIES:
        raise ValueError(f"Unsupported partial_block_policy={partial_block_policy!r}")
    if len(inter_rows) == 0:
        return [], {
            "partial_block_policy": partial_block_policy,
            "min_block_duration_fraction": float(min_block_duration_fraction),
            "target_block_duration_s": float(block_duration_s),
            "n_raw_blocks": 0,
            "n_retained_blocks": 0,
            "n_partial_blocks_dropped": 0,
            "has_unequal_partial_blocks": False,
            "block_durations_s": [],
            "block_window_counts": [],
            "dropped_block_durations_s": [],
            "min_retained_duration_s": None,
            "max_retained_duration_s": None,
            "mean_retained_duration_s": None,
            "median_retained_duration_s": None,
        }

    gap_limit = float(gap_factor) * float(step_s)
    raw_blocks: list[list[float]] = []
    cur_scores: list[float] = [float(inter_scores[0])]
    cur_block_start_t = float(inter_rows[0].window_end_decision_time)
    prev_t = cur_block_start_t
    prev_rec = inter_rows[0].record_id
    prev_seg = inter_rows[0].segment_id

    for idx in range(1, len(inter_rows)):
        r = inter_rows[idx]
        t_cur = float(r.window_end_decision_time)
        dt = t_cur - prev_t
        new_contiguity = (
            r.record_id != prev_rec
            or r.segment_id != prev_seg
            or dt > gap_limit
            or dt < 0.0
        )
        duration_reached = (
            float(block_duration_s) > 0.0
            and (t_cur - cur_block_start_t) >= float(block_duration_s)
        )
        if new_contiguity or duration_reached:
            raw_blocks.append(cur_scores)
            cur_scores = [float(inter_scores[idx])]
            cur_block_start_t = t_cur
        else:
            cur_scores.append(float(inter_scores[idx]))
        prev_t = t_cur
        prev_rec = r.record_id
        prev_seg = r.segment_id

    if cur_scores:
        raw_blocks.append(cur_scores)

    raw_counts = [len(b) for b in raw_blocks]
    raw_durations = [float(cnt) * float(step_s) for cnt in raw_counts]

    min_req_dur = (
        float(block_duration_s) * float(min_block_duration_fraction)
        if float(block_duration_s) > 0.0
        else 0.0
    )

    retained_blocks: list[np.ndarray] = []
    retained_durations: list[float] = []
    retained_counts: list[int] = []
    dropped_durations: list[float] = []

    for blk, cnt, dur in zip(raw_blocks, raw_counts, raw_durations):
        is_short_sliver = (float(block_duration_s) > 0.0) and (dur < min_req_dur - 1e-9)
        if is_short_sliver and partial_block_policy == "drop_under_min_fraction":
            dropped_durations.append(dur)
            continue
        retained_blocks.append(np.asarray(blk, dtype=np.float64))
        retained_durations.append(dur)
        retained_counts.append(cnt)

    has_unequal_partial = False
    if retained_durations:
        min_d = min(retained_durations)
        max_d = max(retained_durations)
        if float(block_duration_s) > 0.0 and any(d < min_req_dur - 1e-9 for d in retained_durations):
            has_unequal_partial = True
        elif len(retained_durations) >= 2 and max_d > 0.0 and (min_d / max_d) < float(min_block_duration_fraction):
            has_unequal_partial = True

    stats: dict[str, Any] = {
        "partial_block_policy": partial_block_policy,
        "min_block_duration_fraction": float(min_block_duration_fraction),
        "target_block_duration_s": float(block_duration_s),
        "n_raw_blocks": len(raw_blocks),
        "n_retained_blocks": len(retained_blocks),
        "n_partial_blocks_dropped": len(dropped_durations),
        "has_unequal_partial_blocks": bool(has_unequal_partial),
        "block_durations_s": retained_durations,
        "block_window_counts": retained_counts,
        "dropped_block_durations_s": dropped_durations,
        "min_retained_duration_s": float(min(retained_durations)) if retained_durations else None,
        "max_retained_duration_s": float(max(retained_durations)) if retained_durations else None,
        "mean_retained_duration_s": float(np.mean(retained_durations)) if retained_durations else None,
        "median_retained_duration_s": float(np.median(retained_durations)) if retained_durations else None,
    }
    return retained_blocks, stats


def run_fst_on_units(
    unit_scores: Sequence[np.ndarray] | np.ndarray,
    candidates_desc: np.ndarray,
    *,
    alpha: float,
    delta: float,
    pvalue_mode: str = "exact_binomial_tail",
    block_loss_aggregation: str = "mean",
    is_block_units: bool = False,
) -> dict[str, Any]:
    """Run Fixed-Sequence Testing (FST) from strictest candidate downward, stopping at first p > delta."""
    n_units = len(unit_scores)
    if n_units == 0 or len(candidates_desc) == 0:
        return {
            "abstained": True,
            "selected_score_threshold": float("inf"),
            "n_tested": 0,
            "n_accepted": 0,
            "selected_empirical_risk": None,
            "selected_pvalue": None,
            "first_rejected_threshold": None,
            "first_rejected_pvalue": None,
        }

    n_accepted = 0
    n_tested = 0
    best_thr = float("inf")
    best_r_hat: float | None = None
    best_p: float | None = None
    rej_thr: float | None = None
    rej_p: float | None = None

    if not is_block_units:
        arr = np.asarray(unit_scores, dtype=np.float64).reshape(-1)
        for lam in candidates_desc:
            n_tested += 1
            k = int(np.sum(arr >= float(lam)))
            r_hat = float(k) / float(n_units)
            if pvalue_mode == "exact_binomial_tail":
                p_val = exact_binomial_tail_pvalue(k, n_units, alpha)
            else:
                p_val = hoeffding_bentkus_pvalue(r_hat, n_units, alpha)
            if p_val <= float(delta):
                n_accepted += 1
                best_thr = float(lam)
                best_r_hat = r_hat
                best_p = p_val
            else:
                rej_thr = float(lam)
                rej_p = p_val
                break
    else:
        blocks = list(unit_scores)
        agg_any = block_loss_aggregation == "any"
        for lam in candidates_desc:
            n_tested += 1
            if agg_any:
                k = sum(1 for blk in blocks if bool(np.any(blk >= float(lam))))
                r_hat = float(k) / float(n_units)
                if pvalue_mode == "exact_binomial_tail":
                    p_val = exact_binomial_tail_pvalue(k, n_units, alpha)
                else:
                    p_val = hoeffding_bentkus_pvalue(r_hat, n_units, alpha)
            else:
                losses = np.asarray([float(np.mean(blk >= float(lam))) for blk in blocks], dtype=np.float64)
                r_hat = float(np.mean(losses))
                p_val = hoeffding_bentkus_pvalue(r_hat, n_units, alpha)
            if p_val <= float(delta):
                n_accepted += 1
                best_thr = float(lam)
                best_r_hat = r_hat
                best_p = p_val
            else:
                rej_thr = float(lam)
                rej_p = p_val
                break

    return {
        "abstained": n_accepted == 0,
        "selected_score_threshold": best_thr if n_accepted > 0 else float("inf"),
        "n_tested": n_tested,
        "n_accepted": n_accepted,
        "selected_empirical_risk": best_r_hat,
        "selected_pvalue": best_p,
        "first_rejected_threshold": rej_thr,
        "first_rejected_pvalue": rej_p,
    }


class LearnThenTestThresholdSelector:
    """Standalone Learn-Then-Test (`LTT`) selector with FST, scope checks, and statistical audit gate."""

    def __init__(self, config: LTTConfig | None = None) -> None:
        self.config = config or LTTConfig()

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
        calibrator_method: str = "raw_urgency",
        calibrator_fit_window_ids: Sequence[str] = (),
        disjoint_reference_scores: np.ndarray | None = None,
        disjoint_reference_window_ids: Sequence[str] = (),
    ) -> LTTResult:
        """Run LTT Fixed-Sequence Testing on interictal risk units with strict statistical audit."""
        assert_no_outer_test_leakage(rows, context="LearnThenTestThresholdSelector.select")

        if scores is None:
            score_arr = np.asarray([r.raw_prediction for r in rows], dtype=np.float64)
        else:
            score_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
            if len(score_arr) != len(rows):
                raise ValueError(f"scores length ({len(score_arr)}) != rows length ({len(rows)}).")

        if len(score_arr) > 0 and not np.all(np.isfinite(score_arr)):
            raise ValueError("Non-finite prediction scores supplied to LearnThenTestThresholdSelector.")

        all_wids = [r.window_id for r in rows]
        scope_audit = assert_disjoint_calibration_and_threshold_scopes(
            calibrator_fit_window_ids,
            all_wids,
            calibrator_method=calibrator_method,
            threshold_method="ltt",
        )

        # If grid uses disjoint reference quantiles, verify zero window overlap with LTT testing rows!
        if self.config.grid_mode == "disjoint_reference_quantiles" and disjoint_reference_window_ids:
            grid_overlap = sorted(set(disjoint_reference_window_ids) & set(all_wids))
            if grid_overlap:
                raise ValueError(
                    f"LTT candidate grid reference windows overlap with risk-testing rows "
                    f"({len(grid_overlap)} overlapping windows, e.g. {grid_overlap[:3]})."
                )

        role_name = selection_role or (rows[0].split_role if rows else "")
        inter_indices = [
            idx for idx, r in enumerate(rows) if r.label_class == LabelClass.INTERICTAL.value
        ]
        inter_rows = [rows[idx] for idx in inter_indices]
        inter_scores = score_arr[inter_indices] if inter_indices else np.zeros(0, dtype=np.float64)
        wids_sha = sha256_canonical_json([r.window_id for r in inter_rows])

        min_units_info = compute_min_independent_units(
            self.config.alpha,
            self.config.delta,
            pvalue_mode=self.config.pvalue_mode,
        )

        candidates = build_apriori_candidate_grid(
            grid_mode=self.config.grid_mode,
            grid_size=self.config.grid_size,
            disjoint_reference_scores=disjoint_reference_scores,
        )

        block_agg = self.config.resolved_block_loss_aggregation
        block_stats: dict[str, Any]
        if self.config.observation_unit == "contiguous_block":
            blocks, block_stats = _group_interictal_contiguous_blocks(
                inter_rows,
                inter_scores,
                block_duration_s=self.config.block_duration_s,
                step_s=self.config.step_s,
                gap_factor=self.config.gap_factor,
                partial_block_policy=self.config.partial_block_policy,
                min_block_duration_fraction=self.config.min_block_duration_fraction,
            )
            n_units = len(blocks)
            unit_series = (
                np.asarray([float(np.max(b) if block_agg == "any" else np.mean(b)) for b in blocks], dtype=np.float64)
                if n_units > 0
                else np.zeros(0, dtype=np.float64)
            )
            dep_diag = compute_dependence_diagnostics(
                unit_series, ljung_box_alpha=self.config.ljung_box_alpha
            )
            fst_out = run_fst_on_units(
                blocks,
                candidates,
                alpha=self.config.alpha,
                delta=self.config.delta,
                pvalue_mode=self.config.pvalue_mode,
                block_loss_aggregation=block_agg,
                is_block_units=True,
            )
        else:
            n_units = len(inter_scores)
            block_stats = {
                "partial_block_policy": self.config.partial_block_policy,
                "min_block_duration_fraction": float(self.config.min_block_duration_fraction),
                "target_block_duration_s": float(self.config.block_duration_s),
                "n_raw_blocks": 0,
                "n_retained_blocks": 0,
                "n_partial_blocks_dropped": 0,
                "has_unequal_partial_blocks": False,
                "block_durations_s": [],
                "block_window_counts": [],
                "dropped_block_durations_s": [],
                "min_retained_duration_s": None,
                "max_retained_duration_s": None,
                "mean_retained_duration_s": None,
                "median_retained_duration_s": None,
            }
            dep_diag = compute_dependence_diagnostics(
                inter_scores, ljung_box_alpha=self.config.ljung_box_alpha
            )
            fst_out = run_fst_on_units(
                inter_scores,
                candidates,
                alpha=self.config.alpha,
                delta=self.config.delta,
                pvalue_mode=self.config.pvalue_mode,
                block_loss_aggregation=block_agg,
                is_block_units=False,
            )

        # Mandatory Conservative Statistical Guarantee Audit Gate!
        failure_reasons: list[str] = []
        if not bool(self.config.assume_verified_exchangeable_sampling):
            failure_reasons.append("unverified_longitudinal_sampling_not_proven_exchangeable")
        if n_units < min_units_info["min_units_active"]:
            failure_reasons.append(
                f"insufficient_independent_units(n_units={n_units} < N_min={min_units_info['min_units_active']})"
            )
        if self.config.observation_unit == "window_naive_iid" and float(self.config.step_s) < float(self.config.window_s):
            failure_reasons.append(
                f"overlapping_sliding_windows_violate_iid(window_s={self.config.window_s},step_s={self.config.step_s})"
            )
        rho1 = dep_diag.get("lag1_autocorr")
        if rho1 is not None and float(rho1) > float(self.config.autocorr_warning_threshold):
            failure_reasons.append(
                f"positive_temporal_autocorrelation(rho1={float(rho1):.4f} > {self.config.autocorr_warning_threshold})"
            )
        lb_p = dep_diag.get("ljung_box_p_value")
        if lb_p is not None and float(lb_p) < float(self.config.ljung_box_alpha):
            failure_reasons.append(
                f"ljung_box_serial_dependence_rejected_iid(p={float(lb_p):.4e} < {self.config.ljung_box_alpha})"
            )
        if (
            self.config.observation_unit == "contiguous_block"
            and self.config.partial_block_policy == "retain_all_with_warning"
            and bool(block_stats.get("has_unequal_partial_blocks", False))
        ):
            failure_reasons.append("unequal_partial_block_durations_bias_unweighted_risk")

        fst_abstained = bool(fst_out["abstained"])
        fst_cand_thr = (
            None if fst_abstained else float(fst_out["selected_score_threshold"])
        )
        fst_cand_risk = None if fst_abstained else fst_out["selected_empirical_risk"]
        fst_cand_p = None if fst_abstained else fst_out["selected_pvalue"]
        statistical_assumptions_met = (len(failure_reasons) == 0) and bool(
            self.config.assume_verified_exchangeable_sampling
        )

        abstention_reason: str | None = None
        if n_units == 0 or fst_abstained:
            abstained = True
            selected_thr = float("inf")
            status = "ABSTAINED"
            guarantee_status = "LTT_ABSTAINED_NO_CERTIFIED_THRESHOLD"
            deployment_validity = "STRICT_ABSTAINED"
            selected_emp_risk = None
            selected_pval = None
            if n_units == 0:
                abstention_reason = "no_interictal_risk_units_available"
            else:
                abstention_reason = (
                    f"no_candidate_certified_at_alpha={self.config.alpha}_delta={self.config.delta}"
                    f"(n_units={n_units},min_units_required={min_units_info['min_units_active']})"
                )
        elif not statistical_assumptions_met:
            if not bool(self.config.allow_heuristic_fallback):
                # Strict LTT default: MUST abstain when statistical assumptions are not met!
                abstained = True
                selected_thr = float("inf")
                status = "ABSTAINED"
                guarantee_status = "LTT_STRICT_ABSTAINED_ASSUMPTIONS_VIOLATED"
                deployment_validity = "STRICT_ABSTAINED"
                abstention_reason = (
                    "statistical_assumptions_violated_under_strict_ltt("
                    + ";".join(failure_reasons)
                    + ")"
                )
                selected_emp_risk = None
                selected_pval = None
            else:
                # Optional Heuristic LTT fallback: NEVER claims CERTIFIED_CANDIDATE_FOUND!
                abstained = False
                assert fst_cand_thr is not None
                selected_thr = float(fst_cand_thr)
                status = "HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED"
                guarantee_status = "LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE"
                deployment_validity = "HEURISTIC_UNCERTIFIED"
                abstention_reason = None
                selected_emp_risk = fst_cand_risk
                selected_pval = fst_cand_p
        else:
            abstained = False
            assert fst_cand_thr is not None
            selected_thr = float(fst_cand_thr)
            status = "CERTIFIED_CANDIDATE_FOUND"
            guarantee_status = "LTT_FORMAL_RISK_GUARANTEE_VERIFIED_SAMPLING"
            deployment_validity = "FORMALLY_CERTIFIED_UNDER_VERIFIED_SAMPLING"
            abstention_reason = None
            selected_emp_risk = fst_cand_risk
            selected_pval = fst_cand_p

        return LTTResult(
            method="ltt",
            status=status,
            guarantee_status=guarantee_status,
            deployment_validity=deployment_validity,
            statistical_assumptions_met=statistical_assumptions_met,
            guarantee_failure_reasons=tuple(failure_reasons),
            abstained=abstained,
            abstention_reason=abstention_reason,
            selected_score_threshold=selected_thr,
            fst_candidate_threshold=fst_cand_thr,
            fst_candidate_empirical_risk=fst_cand_risk,
            fst_candidate_pvalue=fst_cand_p,
            allow_heuristic_fallback=bool(self.config.allow_heuristic_fallback),
            assume_verified_exchangeable_sampling=bool(self.config.assume_verified_exchangeable_sampling),
            partial_block_policy=self.config.partial_block_policy,
            n_partial_blocks_dropped=int(block_stats.get("n_partial_blocks_dropped", 0)),
            block_duration_stats=block_stats,
            alpha=float(self.config.alpha),
            delta=float(self.config.delta),
            pvalue_mode=self.config.pvalue_mode,
            observation_unit=self.config.observation_unit,
            block_loss_aggregation=block_agg,
            grid_mode=self.config.grid_mode,
            n_candidates_grid=len(candidates),
            n_tested=int(fst_out["n_tested"]),
            n_accepted=int(fst_out["n_accepted"]),
            n_interictal_windows=len(inter_scores),
            n_risk_units=n_units,
            min_independent_units_info=min_units_info,
            dependence_diagnostics=dep_diag,
            selected_empirical_risk=selected_emp_risk,
            selected_pvalue=selected_pval,
            first_rejected_threshold=fst_out["first_rejected_threshold"],
            first_rejected_pvalue=fst_out["first_rejected_pvalue"],
            selection_role=role_name,
            selection_window_ids_sha256=wids_sha,
            calibration_scope_audit=scope_audit,
            alarm_policy_config=self._build_alarm_policy_config(selected_thr),
        )


def _simulate_ar1_uniform(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    """Stationary AR(1) Gaussian mapped through Phi -> exact Uniform(0, 1) marginal with lag-1 corr ~ rho."""
    eps = rng.standard_normal(n)
    z = np.empty(n, dtype=np.float64)
    z[0] = eps[0]
    scale = math.sqrt(max(0.0, 1.0 - rho * rho))
    for i in range(1, n):
        z[i] = rho * z[i - 1] + scale * eps[i]
    return np.asarray(ndtr(z), dtype=np.float64)


def _simulate_block_correlated_uniform(
    rng: np.random.Generator,
    n_blocks: int,
    block_len: int,
    intra_corr: float,
) -> np.ndarray:
    """Block-correlated Gaussian mapped through Phi -> exact Uniform(0, 1) marginal."""
    shared = rng.standard_normal((n_blocks, 1))
    indep = rng.standard_normal((n_blocks, block_len))
    z = math.sqrt(intra_corr) * shared + math.sqrt(max(0.0, 1.0 - intra_corr)) * indep
    return np.asarray(ndtr(z.reshape(-1)), dtype=np.float64)


def _simulate_overlapping_windows_uniform(
    rng: np.random.Generator,
    n_windows: int,
    overlap_width: int = 12,
) -> np.ndarray:
    """Sliding-window moving average of i.i.d. Gaussians normalized to N(0,1) -> Uniform(0,1) marginal."""
    raw = rng.standard_normal(n_windows + overlap_width - 1)
    csum = np.concatenate(([0.0], np.cumsum(raw)))
    z = (csum[overlap_width:] - csum[:-overlap_width]) / math.sqrt(float(overlap_width))
    return np.asarray(ndtr(z), dtype=np.float64)


def run_ltt_statistical_stress_suite(
    *,
    n_trials: int = 500,
    alpha: float = 0.05,
    delta: float = 0.10,
    n_samples: int = 1000,
    grid_size: int = 101,
    pvalue_mode: str = "exact_binomial_tail",
    seed: int = 42,
) -> dict[str, Any]:
    """Stage-4 Monte Carlo stress suite evaluating empirical LTT FWER across 6 dependence regimes.

    For regimes 1–4, each trial produces scores with EXACT marginal `Uniform(0, 1)`, so the true
    marginal exceedance risk at any threshold `lam in [0, 1]` is analytically `R_true(lam) = 1 - lam`
    (and `R_true(inf) = 0.0`). Empirical FWER = `P(R_true(lambda_hat) > alpha)`.
    """
    rng = np.random.default_rng(int(seed))
    candidates = build_apriori_candidate_grid(grid_mode="fixed_uniform", grid_size=grid_size)
    min_info = compute_min_independent_units(alpha, delta, pvalue_mode=pvalue_mode)

    def _eval_regime(
        name: str,
        sampler_fn: Any,
        true_risk_fn: Any,
    ) -> dict[str, Any]:
        violations = 0
        abstentions = 0
        rhos: list[float] = []
        selected_risks: list[float] = []
        for _ in range(int(n_trials)):
            s = sampler_fn()
            diag = compute_dependence_diagnostics(s, max_lag=5)
            if diag["lag1_autocorr"] is not None:
                rhos.append(float(diag["lag1_autocorr"]))
            res = run_fst_on_units(
                s,
                candidates,
                alpha=alpha,
                delta=delta,
                pvalue_mode=pvalue_mode,
                is_block_units=False,
            )
            if res["abstained"]:
                abstentions += 1
                selected_risks.append(0.0)
            else:
                tr = float(true_risk_fn(float(res["selected_score_threshold"])))
                selected_risks.append(tr)
                if tr > float(alpha) + 1e-12:
                    violations += 1
        emp_fwer = float(violations) / float(n_trials)
        return {
            "regime": name,
            "n_trials": int(n_trials),
            "alpha": float(alpha),
            "delta": float(delta),
            "pvalue_mode": pvalue_mode,
            "empirical_fwer": emp_fwer,
            "fwer_violations": int(violations),
            "abstention_rate": float(abstentions) / float(n_trials),
            "mean_selected_true_risk": float(np.mean(selected_risks)),
            "mean_lag1_autocorr": float(np.mean(rhos)) if rhos else None,
            "exceeds_nominal_delta": bool(emp_fwer > float(delta)),
        }

    # Exact Uniform(0, 1) marginal -> true risk = 1 - lam
    unif_risk = lambda lam: 0.0 if math.isinf(lam) else max(0.0, min(1.0, 1.0 - lam))

    small_n = max(5, min(15, min_info["min_units_active"] - 5))
    n_blocks = max(10, int(n_samples) // 25)
    block_len = max(2, int(n_samples) // n_blocks)

    regimes: dict[str, dict[str, Any]] = {
        "iid_bernoulli": _eval_regime(
            "iid_bernoulli",
            lambda: rng.uniform(0.0, 1.0, size=int(n_samples)),
            unif_risk,
        ),
        "ar1_positively_autocorrelated_markov": _eval_regime(
            "ar1_positively_autocorrelated_markov",
            lambda: _simulate_ar1_uniform(rng, int(n_samples), rho=0.92),
            unif_risk,
        ),
        "block_correlated": _eval_regime(
            "block_correlated",
            lambda: _simulate_block_correlated_uniform(
                rng, n_blocks=n_blocks, block_len=block_len, intra_corr=0.85
            ),
            unif_risk,
        ),
        "overlapping_sliding_windows": _eval_regime(
            "overlapping_sliding_windows",
            lambda: _simulate_overlapping_windows_uniform(rng, int(n_samples), overlap_width=12),
            unif_risk,
        ),
        "small_calibration_sample_size": _eval_regime(
            "small_calibration_sample_size",
            lambda: rng.uniform(0.0, 1.0, size=small_n),
            unif_risk,
        ),
        "no_valid_threshold_high_base_rate": _eval_regime(
            "no_valid_threshold_high_base_rate",
            # Scores equal 1.0 with probability 0.50 (exceeding even strictest finite grid point 1.0!)
            lambda: np.where(rng.uniform(0.0, 1.0, size=int(n_samples)) < 0.50, 1.0, 0.2),
            lambda lam: 0.0 if math.isinf(lam) else (0.50 if lam <= 1.0 else 0.0),
        ),
    }

    return {
        "seed": int(seed),
        "n_trials": int(n_trials),
        "n_samples": int(n_samples),
        "small_sample_n": int(small_n),
        "alpha": float(alpha),
        "delta": float(delta),
        "grid_size": int(grid_size),
        "pvalue_mode": pvalue_mode,
        "min_independent_units_info": min_info,
        "regimes": regimes,
    }
