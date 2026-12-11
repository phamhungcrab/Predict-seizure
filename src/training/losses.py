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

import torch
import torch.nn as nn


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
