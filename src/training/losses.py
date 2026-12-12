"""Elementwise Asymmetric Focal Huber Loss fixing pipeline_3e_v17's (B, B) broadcasting bug (Task P03.04).

Scientific & Engineering Audit (`pipeline_3e_v17` lines 714–723, `AUD-20`):
  In `pipeline_3e_v17`, `tf.keras.losses.huber(y_true, y_pred)` reduced the trailing axis to `(B,)`
  while `focal_w` and `asym_w` remained `(B, 1)` (or `(B, B)` when `y_true` was 1D), silently
  broadcasting `asym_w * focal_w * h` into a `(B, B)` outer product and corrupting both loss values
  and gradients (42.3% verified error in Phase 01 `SOURCE_AUDIT.md`).

This PyTorch implementation enforces:
  1. Strict elementwise shape matching: accepts matching `(B,)` & `(B,)` OR matching `(B, 1)` & `(B, 1)`.
     Explicitly rejects mismatched ranks/shapes (e.g., `(B, 1)` vs `(B,)`, `ndim > 2`, `(B, 2)`),
     empty batches (`B == 0`), and any `NaN`/`Inf` inputs with `ValueError`.
  2. Always computes in `float32` (disabling `torch.amp.autocast` internally) for AMP FP16/BF16 stability.
  3. Applies `torch.sigmoid` ONCE when `from_logits=True`.
  4. Exact elementwise formula:
       `e = y - p`
       `H(e) = 0.5 * e^2` if `|e| <= delta` else `delta * (|e| - 0.5 * delta)`
       `f(e) = |e|^gamma` (computed via double-`torch.where` safe base so backward at exact `e == 0.0`
       produces guaranteed finite `grad == 0.0` for all `gamma >= 0`, never `NaN`)
       `a(e) = alpha_fn` if `y > p` else `alpha_fp`
       `loss_i = a(e_i) * f(e_i) * H(e_i)`
  5. Optional `sample_weight` support:
       - `reduction == "none"`: returns `w_i * loss_i` matching input shape `(B,)` or `(B, 1)`.
       - `reduction == "mean"`: returns normalized weighted mean `sum(w_i * loss_i) / sum(w_i)`
         (requiring `w_i >= 0` and `sum(w_i) > 0`), invariant to constant weight rescaling.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_LOSS_NAMES: tuple[str, ...] = (
    "AsymmetricFocalHuberLoss",
    "SOPFocusedPairwiseRankHuberLoss",
    "BinaryFocalWithLogitsLoss",
)


class AsymmetricFocalHuberLoss(nn.Module):
    """Elementwise Asymmetric Focal Huber regression loss for continuous seizure urgency forecasting."""

    def __init__(
        self,
        delta: float = 0.5,
        gamma: float = 1.5,
        alpha_fn: float = 3.0,
        alpha_fp: float = 1.0,
        from_logits: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if delta <= 0.0:
            raise ValueError(f"delta must be > 0, got {delta}")
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if alpha_fn <= 0.0 or alpha_fp <= 0.0:
            raise ValueError(f"alpha_fn ({alpha_fn}) and alpha_fp ({alpha_fp}) must be > 0.")
        if reduction not in {"mean", "none"}:
            raise ValueError(f"reduction must be 'mean' or 'none', got '{reduction}'.")

        self.delta = float(delta)
        self.gamma = float(gamma)
        self.alpha_fn = float(alpha_fn)
        self.alpha_fp = float(alpha_fp)
        self.from_logits = bool(from_logits)
        self.reduction = str(reduction)

    @staticmethod
    def _validate_and_flatten(
        predictions_or_logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Size]:
        if not isinstance(predictions_or_logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
            raise TypeError("predictions_or_logits and targets must be torch.Tensor instances.")

        if predictions_or_logits.shape != targets.shape:
            raise ValueError(
                f"Strict shape equality required to prevent accidental (B, B) broadcasting: "
                f"predictions shape {tuple(predictions_or_logits.shape)} != targets shape {tuple(targets.shape)}."
            )

        orig_shape = predictions_or_logits.shape
        if predictions_or_logits.ndim == 1:
            if orig_shape[0] == 0:
                raise ValueError("Empty batch (B == 0) is not allowed.")
            pred_1d = predictions_or_logits
            targ_1d = targets
        elif predictions_or_logits.ndim == 2:
            if orig_shape[0] == 0 or orig_shape[1] != 1:
                raise ValueError(
                    f"2D inputs must have shape (B, 1) with B >= 1, got {tuple(orig_shape)}."
                )
            pred_1d = predictions_or_logits.squeeze(1)
            targ_1d = targets.squeeze(1)
        else:
            raise ValueError(
                f"Inputs must be 1D (B,) or 2D (B, 1), got {predictions_or_logits.ndim}D shape {tuple(orig_shape)}."
            )

        if not torch.isfinite(pred_1d).all():
            raise ValueError("Non-finite values (NaN or Inf) detected in predictions_or_logits.")
        if not torch.isfinite(targ_1d).all():
            raise ValueError("Non-finite values (NaN or Inf) detected in targets.")

        w_1d: torch.Tensor | None = None
        if sample_weight is not None:
            if not isinstance(sample_weight, torch.Tensor):
                raise TypeError("sample_weight must be a torch.Tensor or None.")
            if sample_weight.shape == orig_shape:
                w_1d = sample_weight.reshape(-1)
            elif sample_weight.ndim == 1 and sample_weight.shape[0] == pred_1d.shape[0]:
                w_1d = sample_weight
            else:
                raise ValueError(
                    f"sample_weight shape {tuple(sample_weight.shape)} incompatible with batch shape {tuple(orig_shape)}."
                )
            if not torch.isfinite(w_1d).all():
                raise ValueError("Non-finite values (NaN or Inf) detected in sample_weight.")
            if bool((w_1d < 0.0).any()):
                raise ValueError("sample_weight must be non-negative (>= 0).")

        return pred_1d, targ_1d, w_1d, orig_shape

    def forward(
        self,
        predictions_or_logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute strictly elementwise Asymmetric Focal Huber loss in float32."""
        pred_1d, targ_1d, w_1d, orig_shape = self._validate_and_flatten(
            predictions_or_logits,
            targets,
            sample_weight,
        )

        dev_type = pred_1d.device.type if pred_1d.device.type in {"cuda", "cpu"} else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            p_in = pred_1d.float()
            y = targ_1d.float()
            p = torch.sigmoid(p_in) if self.from_logits else p_in

            err = y - p
            abs_e = torch.abs(err)

            # Huber component H_delta(e)
            huber = torch.where(
                abs_e <= self.delta,
                0.5 * err * err,
                self.delta * (abs_e - 0.5 * self.delta),
            )

            # Autodiff-safe focal weight |e|^gamma: double-where prevents NaN gradient at exact e == 0.0
            if self.gamma == 0.0:
                focal_w = torch.ones_like(abs_e)
            else:
                nonzero = abs_e > 0.0
                safe_abs_e = torch.where(nonzero, abs_e, torch.ones_like(abs_e))
                focal_w = torch.where(nonzero, safe_abs_e.pow(self.gamma), torch.zeros_like(abs_e))

            # Asymmetric FN / FP penalty weight
            asym_w = torch.where(y > p, self.alpha_fn, self.alpha_fp)

            elem_loss = asym_w * focal_w * huber  # [B] float32

            if w_1d is not None:
                w = w_1d.to(device=elem_loss.device, dtype=torch.float32)
                if self.reduction == "none":
                    return (w * elem_loss).reshape(orig_shape)
                w_sum = w.sum()
                if float(w_sum.item()) <= 0.0:
                    raise ValueError("sample_weight sum must be > 0 when reduction='mean'.")
                return (w * elem_loss).sum() / w_sum

            if self.reduction == "none":
                return elem_loss.reshape(orig_shape)
            return elem_loss.mean()


class SOPFocusedPairwiseRankHuberLoss(nn.Module):
    """Early-warning SOP-reweighted Asymmetric Focal Huber + pairwise margin ranking surrogate loss.

    Addresses two key clinical failure modes on continuous seizure urgency forecasting:
      1. Boosts early preictal windows (`0 < y <= sop_early_cap`, e.g., `[600s..1800s]` before onset)
         by `1.0 + early_warning_boost` so near-SPH `y ~ 0.95` windows do not dominate gradients.
      2. Adds an optional all-pairs positive-vs-negative margin hinge ranking surrogate
         `rank_weight * mean(relu(rank_margin - (logit_pos - logit_neg)))` computed in `float32`.
         Note: this pairwise margin hinge loss is a convex upper-bound surrogate on pairwise 0-1
         ranking error (`1 - ROC-AUC`), NOT a direct Average Precision (`AP` / `PR-AUC`) optimizer.
         When `rank_weight == 0.0`, the pairwise term is skipped completely (`O(0)` pair overhead).
    """

    def __init__(
        self,
        delta: float = 0.5,
        gamma: float = 1.5,
        alpha_fn: float = 3.0,
        alpha_fp: float = 1.0,
        early_warning_boost: float = 0.75,
        sop_early_cap: float = 0.70,
        rank_weight: float = 0.25,
        rank_margin: float = 1.0,
        pos_threshold: float = 0.0,
        from_logits: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if early_warning_boost < 0.0:
            raise ValueError(f"early_warning_boost must be >= 0, got {early_warning_boost}")
        if not (0.0 < sop_early_cap <= 1.0):
            raise ValueError(f"sop_early_cap must lie in (0, 1], got {sop_early_cap}")
        if rank_weight < 0.0:
            raise ValueError(f"rank_weight must be >= 0, got {rank_weight}")
        if rank_margin < 0.0:
            raise ValueError(f"rank_margin must be >= 0, got {rank_margin}")
        if reduction not in {"mean", "none"}:
            raise ValueError(f"reduction must be 'mean' or 'none', got '{reduction}'.")

        self.base_huber = AsymmetricFocalHuberLoss(
            delta=delta,
            gamma=gamma,
            alpha_fn=alpha_fn,
            alpha_fp=alpha_fp,
            from_logits=from_logits,
            reduction="none",
        )
        self.delta = float(delta)
        self.gamma = float(gamma)
        self.alpha_fn = float(alpha_fn)
        self.alpha_fp = float(alpha_fp)
        self.early_warning_boost = float(early_warning_boost)
        self.sop_early_cap = float(sop_early_cap)
        self.rank_weight = float(rank_weight)
        self.rank_margin = float(rank_margin)
        self.pos_threshold = float(pos_threshold)
        self.from_logits = bool(from_logits)
        self.reduction = str(reduction)

    def forward(
        self,
        predictions_or_logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred_1d, targ_1d, w_1d, orig_shape = AsymmetricFocalHuberLoss._validate_and_flatten(
            predictions_or_logits,
            targets,
            sample_weight,
        )
        dev_type = pred_1d.device.type if pred_1d.device.type in {"cuda", "cpu"} else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            p_in = pred_1d.float()
            y = targ_1d.float()

            elem_base = self.base_huber(p_in, y)  # [B] float32
            early_mask = (y > self.pos_threshold) & (y <= self.sop_early_cap)
            sop_w = 1.0 + self.early_warning_boost * early_mask.float()
            if w_1d is not None:
                eff_w = sop_w * w_1d.to(device=elem_base.device, dtype=torch.float32)
            else:
                eff_w = sop_w

            if self.reduction == "none":
                return (eff_w * elem_base).reshape(orig_shape)

            w_sum = eff_w.sum()
            if float(w_sum.item()) <= 0.0:
                raise ValueError("Effective sample weight sum must be > 0 when reduction='mean'.")
            reg_loss = (eff_w * elem_base).sum() / w_sum

            rank_loss = torch.zeros((), device=p_in.device, dtype=torch.float32)
            if self.rank_weight > 0.0:
                pos_mask = y > self.pos_threshold
                neg_mask = ~pos_mask
                if bool(pos_mask.any()) and bool(neg_mask.any()):
                    score_for_rank = p_in if self.from_logits else torch.logit(p_in.clamp(1e-6, 1.0 - 1e-6))
                    pos_scores = score_for_rank[pos_mask]  # [P]
                    neg_scores = score_for_rank[neg_mask]  # [N]
                    pairwise_diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)  # [P, N]
                    rank_loss = F.relu(self.rank_margin - pairwise_diff).mean()

            return reg_loss + self.rank_weight * rank_loss


class BinaryFocalWithLogitsLoss(nn.Module):
    """Binary Focal Loss (`target_bin = (y > pos_threshold).float()`) in float32 for clean objective comparison."""

    def __init__(
        self,
        alpha_pos: float = 0.75,
        gamma: float = 2.0,
        pos_threshold: float = 0.0,
        from_logits: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if not (0.0 < alpha_pos < 1.0):
            raise ValueError(f"alpha_pos must lie in (0, 1), got {alpha_pos}")
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if reduction not in {"mean", "none"}:
            raise ValueError(f"reduction must be 'mean' or 'none', got '{reduction}'.")

        self.alpha_pos = float(alpha_pos)
        self.gamma = float(gamma)
        self.pos_threshold = float(pos_threshold)
        self.from_logits = bool(from_logits)
        self.reduction = str(reduction)

    def forward(
        self,
        predictions_or_logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred_1d, targ_1d, w_1d, orig_shape = AsymmetricFocalHuberLoss._validate_and_flatten(
            predictions_or_logits,
            targets,
            sample_weight,
        )
        dev_type = pred_1d.device.type if pred_1d.device.type in {"cuda", "cpu"} else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            p_in = pred_1d.float()
            y_bin = (targ_1d.float() > self.pos_threshold).float()

            if self.from_logits:
                bce = F.binary_cross_entropy_with_logits(p_in, y_bin, reduction="none")
                p = torch.sigmoid(p_in)
            else:
                p = p_in.clamp(1e-6, 1.0 - 1e-6)
                bce = F.binary_cross_entropy(p, y_bin, reduction="none")

            p_t = y_bin * p + (1.0 - y_bin) * (1.0 - p)
            alpha_t = y_bin * self.alpha_pos + (1.0 - y_bin) * (1.0 - self.alpha_pos)

            if self.gamma == 0.0:
                modulating = torch.ones_like(p_t)
            else:
                one_minus_pt = (1.0 - p_t).clamp(min=0.0)
                nonzero = one_minus_pt > 0.0
                safe_base = torch.where(nonzero, one_minus_pt, torch.ones_like(one_minus_pt))
                modulating = torch.where(nonzero, safe_base.pow(self.gamma), torch.zeros_like(one_minus_pt))

            elem_loss = alpha_t * modulating * bce
            if w_1d is not None:
                w = w_1d.to(device=elem_loss.device, dtype=torch.float32)
                if self.reduction == "none":
                    return (w * elem_loss).reshape(orig_shape)
                w_sum = w.sum()
                if float(w_sum.item()) <= 0.0:
                    raise ValueError("sample_weight sum must be > 0 when reduction='mean'.")
                return (w * elem_loss).sum() / w_sum

            if self.reduction == "none":
                return elem_loss.reshape(orig_shape)
            return elem_loss.mean()


def build_loss_from_config(loss_cfg: Mapping[str, Any] | None = None) -> nn.Module:
    """Instantiate a validated Phase 03–06 loss module from a config dictionary."""
    cfg = dict(loss_cfg or {})
    name = str(cfg.get("name", cfg.get("loss_name", "AsymmetricFocalHuberLoss"))).strip()
    if name == "AsymmetricFocalHuberLoss":
        return AsymmetricFocalHuberLoss(
            delta=float(cfg.get("delta", 0.5)),
            gamma=float(cfg.get("gamma", 1.5)),
            alpha_fn=float(cfg.get("alpha_fn", 3.0)),
            alpha_fp=float(cfg.get("alpha_fp", 1.0)),
            from_logits=bool(cfg.get("from_logits", True)),
            reduction=str(cfg.get("reduction", "mean")),
        )
    if name == "SOPFocusedPairwiseRankHuberLoss":
        return SOPFocusedPairwiseRankHuberLoss(
            delta=float(cfg.get("delta", 0.5)),
            gamma=float(cfg.get("gamma", 1.5)),
            alpha_fn=float(cfg.get("alpha_fn", 3.0)),
            alpha_fp=float(cfg.get("alpha_fp", 1.0)),
            early_warning_boost=float(cfg.get("early_warning_boost", 0.75)),
            sop_early_cap=float(cfg.get("sop_early_cap", 0.70)),
            rank_weight=float(cfg.get("rank_weight", 0.25)),
            rank_margin=float(cfg.get("rank_margin", 1.0)),
            pos_threshold=float(cfg.get("pos_threshold", 0.0)),
            from_logits=bool(cfg.get("from_logits", True)),
            reduction=str(cfg.get("reduction", "mean")),
        )
    if name == "BinaryFocalWithLogitsLoss":
        return BinaryFocalWithLogitsLoss(
            alpha_pos=float(cfg.get("alpha_pos", 0.75)),
            gamma=float(cfg.get("gamma", 2.0)),
            pos_threshold=float(cfg.get("pos_threshold", 0.0)),
            from_logits=bool(cfg.get("from_logits", True)),
            reduction=str(cfg.get("reduction", "mean")),
        )
    raise ValueError(
        f"Unknown loss name {name!r}; supported losses: {SUPPORTED_LOSS_NAMES}."
    )
