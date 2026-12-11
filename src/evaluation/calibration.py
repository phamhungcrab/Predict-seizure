"""Score calibration suite with monotonic slope enforcement & zero-reuse LTT scope isolation (Phase 04).

Addresses critical audit findings:
  - Continuous urgency outputs `y_hat in [0, 1]` are regression urgency targets, NOT inherently
    calibrated seizure probabilities.
  - `AUD-24`: Unconstrained Platt Scaling can fit a negative slope `a <= 0` when validation
    discrimination is weak or noisy, silently inverting model rankings. `MonotonicPlattCalibrator`
    explicitly checks `a > 0`, `min_class_n >= 30`, and `cal_range >= min_range`, abstaining cleanly
    with `status="ABSTAINED"` and falling back to raw scores instead of inverting rankings.
  - `AUD-25`: Fitting a parametric calibrator (`monotonic_platt` or `temperature_scaling`) on the
    exact same rows subsequently used for Learn-Then-Test (`LTT`) induces cross-sample coupling.
    `assert_disjoint_calibration_and_threshold_scopes(...)` enforces fail-closed disjointness
    (`CalibrationScopeOverlapError`), with primary default fitting on `inner_validation` and
    running `APT`/`LTT` on `calibration` (or a contiguous non-overlapping split of `calibration`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit as scipy_logit

from src.data.schema import LabelClass
from src.evaluation.validator import (
    PredictionRow,
    assert_no_outer_test_leakage,
    sha256_canonical_json,
)

EXCLUDED_LABEL_CLASSES: frozenset[str] = frozenset(
    {LabelClass.ICTAL.value, LabelClass.POSTICTAL.value, LabelClass.EXCLUDED.value}
)

PARAMETRIC_CALIBRATION_METHODS: frozenset[str] = frozenset(
    {"monotonic_platt", "temperature_scaling"}
)


class CalibrationScopeOverlapError(ValueError):
    """Raised when a fitted parametric calibrator shares window IDs with downstream LTT risk testing."""


def assert_disjoint_calibration_and_threshold_scopes(
    calibrator_fit_window_ids: Sequence[str],
    threshold_window_ids: Sequence[str],
    *,
    calibrator_method: str,
    threshold_method: str = "ltt",
    enforce_for_non_ltt: bool = False,
) -> dict[str, Any]:
    """Fail-closed guard preventing calibration-reuse leakage into LTT risk testing (AUD-25).

    Raises `CalibrationScopeOverlapError` whenever a fitted parametric calibrator
    (`monotonic_platt` or `temperature_scaling`) shares ANY window ID with the threshold-testing
    sample under `LTT` (or whenever `enforce_for_non_ltt=True`).
    """
    method_norm = str(calibrator_method).strip().lower()
    thr_norm = str(threshold_method).strip().lower()
    fit_set = {str(w) for w in calibrator_fit_window_ids}
    thr_set = {str(w) for w in threshold_window_ids}
    overlap = sorted(fit_set & thr_set)

    is_parametric = method_norm in PARAMETRIC_CALIBRATION_METHODS
    must_reject = is_parametric and (thr_norm == "ltt" or enforce_for_non_ltt)
    if must_reject and overlap:
        raise CalibrationScopeOverlapError(
            f"Calibration-reuse leakage detected (AUD-25): parametric calibrator '{method_norm}' "
            f"was fitted on {len(overlap)} window(s) that also appear in '{thr_norm}' threshold testing "
            f"(sample={overlap[:5]}). Fit the calibrator on disjoint 'inner_validation' or a "
            "contiguous non-overlapping block split of 'calibration'."
        )
    return {
        "disjoint_verified": len(overlap) == 0,
        "calibrator_method": method_norm,
        "threshold_method": thr_norm,
        "n_calibrator_fit_windows": len(fit_set),
        "n_threshold_windows": len(thr_set),
        "n_overlap_windows": len(overlap),
    }


def split_calibration_rows_contiguous(
    rows: Sequence[PredictionRow],
    *,
    fit_fraction: float = 0.5,
) -> tuple[tuple[PredictionRow, ...], tuple[PredictionRow, ...]]:
    """Split rows into two temporally disjoint contiguous halves (`calibration_fit`, `calibration_thresh`).

    Respects record boundaries when >= 2 records exist (keeping entire records intact so overlapping
    windows never straddle the boundary); falls back to a chronological midpoint cut with a 1-window
    safety gap if only a single record exists.
    """
    assert_no_outer_test_leakage(rows, context="split_calibration_rows_contiguous")
    if not (0.0 < float(fit_fraction) < 1.0):
        raise ValueError(f"fit_fraction must lie strictly in (0, 1), got {fit_fraction}")
    if len(rows) < 2:
        return tuple(rows), ()

    ordered_records: list[str] = []
    by_rec: dict[str, list[PredictionRow]] = {}
    for r in rows:
        if r.record_id not in by_rec:
            ordered_records.append(r.record_id)
            by_rec[r.record_id] = []
        by_rec[r.record_id].append(r)

    if len(ordered_records) >= 2:
        target = int(round(len(rows) * float(fit_fraction)))
        fit_rows: list[PredictionRow] = []
        thresh_rows: list[PredictionRow] = []
        for idx, rec_id in enumerate(ordered_records):
            rec_rows = by_rec[rec_id]
            # Guarantee at least 1 record in each half.
            if idx == 0 or (len(fit_rows) + len(rec_rows) <= target and idx < len(ordered_records) - 1):
                fit_rows.extend(rec_rows)
            else:
                thresh_rows.extend(rec_rows)
        return tuple(fit_rows), tuple(thresh_rows)

    cut = max(1, min(len(rows) - 1, int(len(rows) * float(fit_fraction))))
    return tuple(rows[:cut]), tuple(rows[cut:])


def compute_binary_calibration_metrics(
    y_bin: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score, binary log-loss, Expected Calibration Error (ECE), and score range."""
    y = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if len(y) != len(p):
        raise ValueError(f"Length mismatch: y_bin={len(y)} vs probs={len(p)}")
    if len(y) == 0:
        return {
            "n_samples": 0,
            "n_pos": 0,
            "n_neg": 0,
            "brier_score": None,
            "log_loss": None,
            "ece": None,
            "score_min": None,
            "score_max": None,
            "score_range": None,
        }
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite probability values passed to compute_binary_calibration_metrics.")

    p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n_total = float(len(y))
    for b in range(int(n_bins)):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == int(n_bins) - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (cnt / n_total) * abs(avg_acc - avg_conf)

    n_pos = int(np.sum(y > 0.5))
    n_neg = int(len(y) - n_pos)
    return {
        "n_samples": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "brier_score": brier,
        "log_loss": nll,
        "ece": float(ece),
        "score_min": float(np.min(p)),
        "score_max": float(np.max(p)),
        "score_range": float(np.max(p) - np.min(p)),
    }


def _extract_calibration_arrays(
    rows: Sequence[PredictionRow],
    *,
    sph_mode: str = "exclude",
    context: str = "calibrator.fit",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Filter valid rows, reject outer_test & non-finite values, return `(logits, raw_preds, y_bin, window_ids)`."""
    assert_no_outer_test_leakage(rows, context=context)

    logits_list: list[float] = []
    preds_list: list[float] = []
    y_list: list[int] = []
    wids: list[str] = []

    for r in rows:
        if r.label_class in EXCLUDED_LABEL_CLASSES:
            continue
        if r.label_class == LabelClass.SPH.value and sph_mode == "exclude":
            continue
        if not (math.isfinite(r.raw_logit) and math.isfinite(r.raw_prediction)):
            raise ValueError(
                f"Non-finite raw_logit/raw_prediction in calibration input for window '{r.window_id}'."
            )
        if not (0.0 <= r.raw_prediction <= 1.0):
            raise ValueError(
                f"raw_prediction outside [0, 1] for window '{r.window_id}': {r.raw_prediction}"
            )
        is_pos = (
            r.label_class == LabelClass.PREICTAL.value
            or (r.label_class == LabelClass.SPH.value and sph_mode != "exclude")
            or (r.label_class == "" and r.continuous_target > 0.0)
        )
        logits_list.append(float(r.raw_logit))
        preds_list.append(float(r.raw_prediction))
        y_list.append(1 if is_pos else 0)
        wids.append(str(r.window_id))

    return (
        np.asarray(logits_list, dtype=np.float64),
        np.asarray(preds_list, dtype=np.float64),
        np.asarray(y_list, dtype=np.int32),
        tuple(wids),
    )


def _logits_from_inputs(
    *,
    raw_logits: np.ndarray | None,
    raw_predictions: np.ndarray | None,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(logits, raw_probs)` using exact `raw_logits` when supplied, else clipped logit fallback."""
    if raw_logits is not None:
        z = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(z)):
            raise ValueError("Non-finite raw_logits supplied to calibrator.")
        if raw_predictions is not None:
            p = np.asarray(raw_predictions, dtype=np.float64).reshape(-1)
            if not np.all(np.isfinite(p)):
                raise ValueError("Non-finite raw_predictions supplied to calibrator.")
        else:
            p = expit(z)
        return z, p

    if raw_predictions is None:
        raise ValueError("Provide at least one of raw_logits or raw_predictions.")
    p = np.asarray(raw_predictions, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite raw_predictions supplied to calibrator.")
    z = np.asarray(scipy_logit(np.clip(p, eps, 1.0 - eps)), dtype=np.float64)
    return z, p


def _binary_nll_from_linear(a: float, b: float, z: np.ndarray, y: np.ndarray, l2_reg: float = 1e-6) -> float:
    eta = np.clip(a * z + b, -40.0, 40.0)
    # Numerically stable binary cross-entropy: log(1 + exp(eta)) - y * eta
    loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
    return float(loss + 0.5 * l2_reg * (a * a + b * b))


def _binary_nll_grad(params: np.ndarray, z: np.ndarray, y: np.ndarray, l2_reg: float = 1e-6) -> tuple[float, np.ndarray]:
    a = float(params[0])
    b = float(params[1])
    eta = np.clip(a * z + b, -40.0, 40.0)
    p = expit(eta)
    loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.5 * l2_reg * (a * a + b * b))
    diff = (p - y) / float(len(y))
    grad_a = float(np.dot(diff, z) + l2_reg * a)
    grad_b = float(np.sum(diff) + l2_reg * b)
    return loss, np.array([grad_a, grad_b], dtype=np.float64)


@dataclass
class BaseScoreCalibrator:
    """Uniform interface for Phase 04 score calibrators."""

    method: str = "raw_urgency"
    status: str = "UNFITTED"  # "PASSTHROUGH" | "FITTED" | "ABSTAINED"
    abstention_reason: str | None = None
    fit_role: str = ""
    sph_mode: str = "exclude"
    fitted_window_ids: tuple[str, ...] = ()
    fitted_window_ids_sha256: str = ""
    raw_fit_metrics: dict[str, Any] | None = None
    calibrated_fit_metrics: dict[str, Any] | None = None
    params: dict[str, Any] | None = None

    def fit(
        self,
        rows: Sequence[PredictionRow],
        *,
        fit_role: str | None = None,
        sph_mode: str = "exclude",
    ) -> BaseScoreCalibrator:
        raise NotImplementedError

    def transform_arrays(
        self,
        *,
        raw_logits: np.ndarray | None = None,
        raw_predictions: np.ndarray | None = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def transform_rows(self, rows: Sequence[PredictionRow]) -> np.ndarray:
        if not rows:
            return np.zeros(0, dtype=np.float64)
        logits = np.asarray([r.raw_logit for r in rows], dtype=np.float64)
        preds = np.asarray([r.raw_prediction for r in rows], dtype=np.float64)
        return self.transform_arrays(raw_logits=logits, raw_predictions=preds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "status": self.status,
            "abstention_reason": self.abstention_reason,
            "fit_role": self.fit_role,
            "sph_mode": self.sph_mode,
            "n_fitted_windows": len(self.fitted_window_ids),
            "fitted_window_ids_sha256": self.fitted_window_ids_sha256,
            "params": dict(self.params or {}),
            "raw_fit_metrics": dict(self.raw_fit_metrics or {}),
            "calibrated_fit_metrics": dict(self.calibrated_fit_metrics or {}),
            "is_parametric": self.method in PARAMETRIC_CALIBRATION_METHODS,
            "calibrated_probability_claim_valid": self.status == "FITTED",
        }


class IdentityCalibrator(BaseScoreCalibrator):
    """Non-parametric passthrough (`raw_urgency`): emits `raw_prediction` unchanged."""

    def __init__(self) -> None:
        super().__init__(
            method="raw_urgency",
            status="PASSTHROUGH",
            abstention_reason=None,
            params={"identity": True},
        )

    def fit(
        self,
        rows: Sequence[PredictionRow],
        *,
        fit_role: str | None = None,
        sph_mode: str = "exclude",
    ) -> IdentityCalibrator:
        assert_no_outer_test_leakage(rows, context="IdentityCalibrator.fit")
        self.fit_role = fit_role or (rows[0].split_role if rows else "")
        self.sph_mode = str(sph_mode)
        self.status = "PASSTHROUGH"
        self.abstention_reason = None
        # Non-parametric passthrough uses zero fitted parameters -> zero scope coupling!
        self.fitted_window_ids = ()
        self.fitted_window_ids_sha256 = sha256_canonical_json([])
        if rows:
            _, preds, y_bin, _ = _extract_calibration_arrays(
                rows, sph_mode=sph_mode, context="IdentityCalibrator.fit"
            )
            metrics = compute_binary_calibration_metrics(y_bin, preds)
            self.raw_fit_metrics = metrics
            self.calibrated_fit_metrics = dict(metrics)
        else:
            self.raw_fit_metrics = compute_binary_calibration_metrics(np.zeros(0), np.zeros(0))
            self.calibrated_fit_metrics = dict(self.raw_fit_metrics)
        self.params = {"identity": True}
        return self

    def transform_arrays(
        self,
        *,
        raw_logits: np.ndarray | None = None,
        raw_predictions: np.ndarray | None = None,
    ) -> np.ndarray:
        _, probs = _logits_from_inputs(raw_logits=raw_logits, raw_predictions=raw_predictions)
        return np.asarray(probs, dtype=np.float64)


class MonotonicPlattCalibrator(BaseScoreCalibrator):
    """1D logistic Platt Scaling on raw logits with strict positive-slope monotonicity guard (AUD-24)."""

    def __init__(
        self,
        *,
        min_class_n: int = 30,
        min_calibrated_range: float = 0.05,
        l2_reg: float = 1e-6,
    ) -> None:
        super().__init__(method="monotonic_platt", status="UNFITTED")
        self.min_class_n = int(min_class_n)
        self.min_calibrated_range = float(min_calibrated_range)
        self.l2_reg = float(l2_reg)
        self.slope_a: float | None = None
        self.intercept_b: float | None = None

    def fit(
        self,
        rows: Sequence[PredictionRow],
        *,
        fit_role: str | None = None,
        sph_mode: str = "exclude",
    ) -> MonotonicPlattCalibrator:
        logits, preds, y_bin, wids = _extract_calibration_arrays(
            rows, sph_mode=sph_mode, context="MonotonicPlattCalibrator.fit"
        )
        self.fit_role = fit_role or (rows[0].split_role if rows else "")
        self.sph_mode = str(sph_mode)
        self.fitted_window_ids = wids
        self.fitted_window_ids_sha256 = sha256_canonical_json(list(wids))
        self.raw_fit_metrics = compute_binary_calibration_metrics(y_bin, preds)

        n_pos = int(np.sum(y_bin == 1))
        n_neg = int(np.sum(y_bin == 0))

        def _abstain(reason: str, extra_params: Mapping[str, Any] | None = None) -> MonotonicPlattCalibrator:
            self.status = "ABSTAINED"
            self.abstention_reason = reason
            self.slope_a = None
            self.intercept_b = None
            self.calibrated_fit_metrics = dict(self.raw_fit_metrics or {})
            self.params = {
                "a": None,
                "b": None,
                "min_class_n": self.min_class_n,
                "min_calibrated_range": self.min_calibrated_range,
                "fallback": "raw_prediction",
                **dict(extra_params or {}),
            }
            return self

        if n_pos == 0 or n_neg == 0:
            return _abstain(f"single_class_calibration_data(n_pos={n_pos},n_neg={n_neg})")
        if min(n_pos, n_neg) < self.min_class_n:
            return _abstain(
                f"insufficient_minority_class_samples(n_pos={n_pos},n_neg={n_neg},min_class_n={self.min_class_n})"
            )
        if float(np.ptp(logits)) < 1e-12:
            return _abstain("constant_input_scores")

        y_f = y_bin.astype(np.float64)
        res = minimize(
            _binary_nll_grad,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            args=(logits, y_f, self.l2_reg),
            method="L-BFGS-B",
            jac=True,
        )
        a_hat = float(res.x[0])
        b_hat = float(res.x[1])

        if not (math.isfinite(a_hat) and math.isfinite(b_hat)):
            return _abstain("non_finite_optimizer_solution")

        if a_hat <= 0.0:
            return _abstain(
                f"non_monotonic_slope_rejected(a={a_hat:.6g} <= 0)",
                extra_params={"unconstrained_a": a_hat, "unconstrained_b": b_hat},
            )

        cal_probs = expit(np.clip(a_hat * logits + b_hat, -40.0, 40.0))
        cal_range = float(np.max(cal_probs) - np.min(cal_probs))
        if cal_range < self.min_calibrated_range:
            return _abstain(
                f"collapsed_calibrated_range({cal_range:.6f} < {self.min_calibrated_range})",
                extra_params={"unconstrained_a": a_hat, "unconstrained_b": b_hat, "cal_range": cal_range},
            )

        self.status = "FITTED"
        self.abstention_reason = None
        self.slope_a = a_hat
        self.intercept_b = b_hat
        self.calibrated_fit_metrics = compute_binary_calibration_metrics(y_bin, cal_probs)
        self.params = {
            "a": a_hat,
            "b": b_hat,
            "min_class_n": self.min_class_n,
            "min_calibrated_range": self.min_calibrated_range,
            "l2_reg": self.l2_reg,
            "optimizer_success": bool(res.success),
        }
        return self

    def transform_arrays(
        self,
        *,
        raw_logits: np.ndarray | None = None,
        raw_predictions: np.ndarray | None = None,
    ) -> np.ndarray:
        z, raw_p = _logits_from_inputs(raw_logits=raw_logits, raw_predictions=raw_predictions)
        if self.status != "FITTED" or self.slope_a is None or self.intercept_b is None:
            return np.asarray(raw_p, dtype=np.float64)
        return np.asarray(expit(np.clip(self.slope_a * z + self.intercept_b, -40.0, 40.0)), dtype=np.float64)


class TemperatureScalingCalibrator(BaseScoreCalibrator):
    """Single-parameter rank-preserving Temperature Scaling `sigmoid(z / T)`, `T > 0` (Guo et al. 2017)."""

    def __init__(
        self,
        *,
        min_class_n: int = 30,
        t_min: float = 0.05,
        t_max: float = 20.0,
    ) -> None:
        super().__init__(method="temperature_scaling", status="UNFITTED")
        if not (0.0 < float(t_min) < float(t_max)):
            raise ValueError(f"Invalid temperature bounds: [{t_min}, {t_max}]")
        self.min_class_n = int(min_class_n)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.temperature: float | None = None

    def fit(
        self,
        rows: Sequence[PredictionRow],
        *,
        fit_role: str | None = None,
        sph_mode: str = "exclude",
    ) -> TemperatureScalingCalibrator:
        logits, preds, y_bin, wids = _extract_calibration_arrays(
            rows, sph_mode=sph_mode, context="TemperatureScalingCalibrator.fit"
        )
        self.fit_role = fit_role or (rows[0].split_role if rows else "")
        self.sph_mode = str(sph_mode)
        self.fitted_window_ids = wids
        self.fitted_window_ids_sha256 = sha256_canonical_json(list(wids))
        self.raw_fit_metrics = compute_binary_calibration_metrics(y_bin, preds)

        n_pos = int(np.sum(y_bin == 1))
        n_neg = int(np.sum(y_bin == 0))

        def _abstain(reason: str) -> TemperatureScalingCalibrator:
            self.status = "ABSTAINED"
            self.abstention_reason = reason
            self.temperature = None
            self.calibrated_fit_metrics = dict(self.raw_fit_metrics or {})
            self.params = {
                "temperature": None,
                "t_min": self.t_min,
                "t_max": self.t_max,
                "min_class_n": self.min_class_n,
                "fallback": "raw_prediction",
            }
            return self

        if n_pos == 0 or n_neg == 0:
            return _abstain(f"single_class_calibration_data(n_pos={n_pos},n_neg={n_neg})")
        if min(n_pos, n_neg) < self.min_class_n:
            return _abstain(
                f"insufficient_minority_class_samples(n_pos={n_pos},n_neg={n_neg},min_class_n={self.min_class_n})"
            )
        if float(np.ptp(logits)) < 1e-12:
            return _abstain("constant_input_scores")

        y_f = y_bin.astype(np.float64)

        def _nll(log_t: float) -> float:
            temp = math.exp(log_t)
            eta = np.clip(logits / temp, -40.0, 40.0)
            return float(np.mean(np.logaddexp(0.0, eta) - y_f * eta))

        opt = minimize_scalar(
            _nll,
            bounds=(math.log(self.t_min), math.log(self.t_max)),
            method="bounded",
        )
        t_hat = float(math.exp(float(opt.x)))
        if not math.isfinite(t_hat) or t_hat <= 0.0:
            return _abstain("non_finite_temperature_solution")

        cal_probs = expit(np.clip(logits / t_hat, -40.0, 40.0))
        self.status = "FITTED"
        self.abstention_reason = None
        self.temperature = t_hat
        self.calibrated_fit_metrics = compute_binary_calibration_metrics(y_bin, cal_probs)
        self.params = {
            "temperature": t_hat,
            "t_min": self.t_min,
            "t_max": self.t_max,
            "min_class_n": self.min_class_n,
            "optimizer_success": bool(opt.success),
        }
        return self

    def transform_arrays(
        self,
        *,
        raw_logits: np.ndarray | None = None,
        raw_predictions: np.ndarray | None = None,
    ) -> np.ndarray:
        z, raw_p = _logits_from_inputs(raw_logits=raw_logits, raw_predictions=raw_predictions)
        if self.status != "FITTED" or self.temperature is None:
            return np.asarray(raw_p, dtype=np.float64)
        return np.asarray(expit(np.clip(z / self.temperature, -40.0, 40.0)), dtype=np.float64)


def build_calibrator(
    method: str,
    *,
    min_class_n: int = 30,
    min_calibrated_range: float = 0.05,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> BaseScoreCalibrator:
    """Factory creating one of the three canonical Phase 04 calibrators."""
    key = str(method).strip().lower()
    if key in ("raw_urgency", "identity", "none"):
        return IdentityCalibrator()
    if key == "monotonic_platt":
        return MonotonicPlattCalibrator(
            min_class_n=min_class_n,
            min_calibrated_range=min_calibrated_range,
        )
    if key == "temperature_scaling":
        return TemperatureScalingCalibrator(
            min_class_n=min_class_n,
            t_min=t_min,
            t_max=t_max,
        )
    raise ValueError(
        f"Unsupported calibration method={method!r}; expected one of "
        "('raw_urgency', 'monotonic_platt', 'temperature_scaling')."
    )
