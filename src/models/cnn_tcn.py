"""Multi-Scale Dilated Residual CNN-TCN + Entropy MLP architecture (Branch A Model 02 / Phase 05).

Paper-grounded design (`Bai et al. 2018`, `Ingolfsson et al. 2020` / EEG-TCNet):
  1. **Patient- & Montage-Agnostic Input Contract:**
     Accepts 4D multiband `[B, n_bands, n_channels, T]` (`R1` 128 Hz or `256 Hz`),
     3D channels-first `[B, n_bands*n_channels, T]` (`R2` full-rate 256 Hz `[B, C, 2560]` when `n_bands=1`),
     or 3D time-major `[B, T, n_bands*n_channels]`. Never hard-codes `22` channels.
  2. **Multi-Scale 1D Temporal Stem:**
     Parallel branches with kernels `(3, 7, 15)` at `stride=2` capturing fast ictal spikes (~23 ms),
     beta/gamma spindles (~55 ms), and theta/alpha rhythms (~117 ms at 128 Hz), concatenated and
     projected via `1x1` conv + `BatchNorm1d` + `GELU`, followed by Stage-2 strided conv (`k=5, s=2`).
     Supports `causal_padding=True` (strict left-only padding, zero future lookahead) for direct
     reuse in Phase 06 Branch B causal streaming!
  3. **Depthwise-Separable Dilated Residual TCN Stack:**
     Default `dilations=(1, 2, 4, 8, 16, 24)` with `tcn_kernel=5`, `tcn_channels=64`:
       - Exact analytical receptive field = `1,783` input samples = **`13.93 s >= 10.0 s`** at `128 Hz`
         (covering 100% of every 10s EEG window without recurrence!).
       - Depthwise-separable dilated convolutions keep trainable parameters compact (`~136K` for `C=22, F=5`,
         `~101K` for `C=22, F=1`), strictly inside `[60K, 180K]` to prevent few-seizure overfitting.
  4. **Dual Global Pooling + Optional Entropy MLP Fusion:**
     Concatenates temporal `avg + max` pooling (`128 -> 32`), optionally fuses with Entropy MLP
     (`3*C -> 64 -> 32` when `use_entropy=True`), and emits `ModelForwardOutput(urgency, logits)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cnn_bilstm import compute_tf_same_pad_1d
from src.models.registry import BaseEEGForecastingModel, ModelForwardOutput, register_model

ENTROPY_FUSION_MODES: frozenset[str] = frozenset({"concat", "layernorm_gated_residual"})


class FlexiblePadConv1d(nn.Module):
    """1D convolution supporting either TF/Keras asymmetric `SAME` padding or strict left-only causal padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        causal_padding: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.dilation = int(dilation)
        self.groups = int(groups)
        self.causal_padding = bool(causal_padding)
        self.conv = nn.Conv1d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=0,
            dilation=self.dilation,
            groups=self.groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"FlexiblePadConv1d expects 3D [B, C, T], got shape {tuple(x.shape)}")
        if self.causal_padding:
            eff_k = (self.kernel_size - 1) * self.dilation + 1
            pad_left, pad_right = eff_k - 1, 0
        else:
            pad_left, pad_right = compute_tf_same_pad_1d(
                int(x.shape[-1]),
                self.kernel_size,
                self.stride,
                self.dilation,
            )
        if pad_left > 0 or pad_right > 0:
            x = F.pad(x, (pad_left, pad_right), mode="constant", value=0.0)
        return self.conv(x)


class DilatedSeparableResidualBlock(nn.Module):
    """Two-layer depthwise-separable dilated residual TCN block (`Bai et al. 2018`)."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.15,
        causal_padding: bool = False,
        bn_eps: float = 1e-3,
        bn_momentum: float = 0.05,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.causal_padding = bool(causal_padding)

        self.dw1 = FlexiblePadConv1d(
            channels,
            channels,
            kernel_size,
            stride=1,
            dilation=dilation,
            groups=channels,
            bias=False,
            causal_padding=causal_padding,
        )
        self.pw1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels, eps=bn_eps, momentum=bn_momentum)
        self.drop1 = nn.Dropout(p=dropout)

        self.dw2 = FlexiblePadConv1d(
            channels,
            channels,
            kernel_size,
            stride=1,
            dilation=dilation,
            groups=channels,
            bias=False,
            causal_padding=causal_padding,
        )
        self.pw2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels, eps=bn_eps, momentum=bn_momentum)
        self.drop2 = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(F.gelu(self.bn1(self.pw1(self.dw1(x)))))
        h = self.drop2(F.gelu(self.bn2(self.pw2(self.dw2(h)))))
        return x + h


@dataclass(frozen=True)
class MultiScaleCNNTCNConfig:
    """Typed configuration for `MultiScaleCNNTCNModel` (patient- and montage-agnostic)."""

    n_bands: int = 5
    n_channels: int = 22
    entropy_dim: int | None = None
    use_entropy: bool = True
    entropy_fusion_mode: str = "concat"
    stem_kernels: tuple[int, ...] = (3, 7, 15)
    stem_branch_channels: int = 16
    stem_stride: int = 2
    stem_channels: int = 64
    stage2_kernel: int = 5
    stage2_stride: int = 2
    tcn_channels: int = 64
    tcn_kernel: int = 5
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 24)
    dropout: float = 0.15
    causal_padding: bool = False
    temporal_proj_dim: int = 32
    entropy_hidden1: int = 64
    entropy_dropout: float = 0.3
    entropy_hidden2: int = 32
    fusion_hidden: int = 48
    fusion_dropout: float = 0.25
    bn_eps: float = 1e-3
    bn_momentum: float = 0.05

    @property
    def temporal_in_features(self) -> int:
        return int(self.n_bands) * int(self.n_channels)

    @property
    def resolved_entropy_dim(self) -> int:
        return int(self.entropy_dim) if self.entropy_dim is not None else 3 * int(self.n_channels)

    def validate(self) -> None:
        if self.n_bands < 1 or self.n_channels < 1:
            raise ValueError(f"n_bands ({self.n_bands}) and n_channels ({self.n_channels}) must be >= 1.")
        if self.resolved_entropy_dim < 1:
            raise ValueError(f"entropy_dim must be >= 1, got {self.resolved_entropy_dim}")
        if not self.stem_kernels or any(int(k) < 1 for k in self.stem_kernels):
            raise ValueError(f"stem_kernels must be non-empty positive ints, got {self.stem_kernels}")
        if not self.dilations or any(int(d) < 1 for d in self.dilations):
            raise ValueError(f"dilations must be non-empty positive ints, got {self.dilations}")
        if self.stem_channels < 1 or self.tcn_channels < 1 or self.tcn_kernel < 1:
            raise ValueError("stem_channels, tcn_channels, and tcn_kernel must be >= 1.")
        if self.entropy_fusion_mode not in ENTROPY_FUSION_MODES:
            raise ValueError(
                f"Unknown entropy_fusion_mode={self.entropy_fusion_mode!r}; "
                f"expected one of {sorted(ENTROPY_FUSION_MODES)}."
            )
        if (
            self.use_entropy
            and self.entropy_fusion_mode == "layernorm_gated_residual"
            and int(self.temporal_proj_dim) != int(self.entropy_hidden2)
        ):
            raise ValueError(
                f"layernorm_gated_residual requires temporal_proj_dim ({self.temporal_proj_dim}) "
                f"== entropy_hidden2 ({self.entropy_hidden2})."
            )

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> MultiScaleCNNTCNConfig:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs: dict[str, Any] = {}
        for k, v in cfg.items():
            if k not in allowed:
                continue
            if k in ("stem_kernels", "dilations") and isinstance(v, (list, tuple)):
                kwargs[k] = tuple(int(x) for x in v)
            else:
                kwargs[k] = v
        inst = cls(**kwargs)
        inst.validate()
        return inst


@register_model("cnn_tcn")
class MultiScaleCNNTCNModel(BaseEEGForecastingModel):
    """Multi-scale 1D CNN stem + dilated depthwise-separable residual TCN + optional Entropy MLP."""

    model_id: str = "cnn_tcn"

    def __init__(self, config: MultiScaleCNNTCNConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = MultiScaleCNNTCNConfig.from_mapping(kwargs)
        else:
            config.validate()
        self.config = config
        self.use_entropy: bool = bool(config.use_entropy)

        feat_size = config.temporal_in_features
        ent_dim = config.resolved_entropy_dim

        # ── Multi-Scale Stem (parallel kernels -> concat -> 1x1 projection) ──
        self.stem_branches = nn.ModuleList(
            [
                FlexiblePadConv1d(
                    in_channels=feat_size,
                    out_channels=config.stem_branch_channels,
                    kernel_size=int(k),
                    stride=config.stem_stride,
                    bias=False,
                    causal_padding=config.causal_padding,
                )
                for k in config.stem_kernels
            ]
        )
        stem_concat_ch = config.stem_branch_channels * len(config.stem_kernels)
        self.stem_proj = nn.Conv1d(stem_concat_ch, config.stem_channels, kernel_size=1, bias=False)
        self.stem_bn = nn.BatchNorm1d(config.stem_channels, eps=config.bn_eps, momentum=config.bn_momentum)

        # ── Stage-2 Strided Temporal Downsampling ──
        self.stage2_conv = FlexiblePadConv1d(
            in_channels=config.stem_channels,
            out_channels=config.tcn_channels,
            kernel_size=config.stage2_kernel,
            stride=config.stage2_stride,
            bias=False,
            causal_padding=config.causal_padding,
        )
        self.stage2_bn = nn.BatchNorm1d(config.tcn_channels, eps=config.bn_eps, momentum=config.bn_momentum)

        # ── Dilated Residual TCN Stack ──
        self.tcn_blocks = nn.ModuleList(
            [
                DilatedSeparableResidualBlock(
                    channels=config.tcn_channels,
                    kernel_size=config.tcn_kernel,
                    dilation=int(d),
                    dropout=config.dropout,
                    causal_padding=config.causal_padding,
                    bn_eps=config.bn_eps,
                    bn_momentum=config.bn_momentum,
                )
                for d in config.dilations
            ]
        )

        # ── Dual Global Pooling (avg + max) -> Temporal Projection ──
        self.t_proj = nn.Linear(config.tcn_channels * 2, config.temporal_proj_dim, bias=True)

        # ── Optional Entropy MLP Branch ──
        self.entropy_fusion_mode: str = str(config.entropy_fusion_mode)
        self.t_norm: nn.LayerNorm | None = None
        self.e_norm: nn.LayerNorm | None = None
        self.entropy_gate_proj: nn.Linear | None = None

        if self.use_entropy:
            self.e1: nn.Linear | None = nn.Linear(ent_dim, config.entropy_hidden1, bias=True)
            self.drop_entropy: nn.Dropout | None = nn.Dropout(p=config.entropy_dropout)
            self.e2: nn.Linear | None = nn.Linear(config.entropy_hidden1, config.entropy_hidden2, bias=True)
            if self.entropy_fusion_mode == "layernorm_gated_residual":
                self.t_norm = nn.LayerNorm(config.temporal_proj_dim)
                self.e_norm = nn.LayerNorm(config.entropy_hidden2)
                self.entropy_gate_proj = nn.Linear(
                    config.temporal_proj_dim + config.entropy_hidden2,
                    config.temporal_proj_dim,
                    bias=True,
                )
                fusion_in = config.temporal_proj_dim
            else:
                fusion_in = config.temporal_proj_dim + config.entropy_hidden2
        else:
            self.e1 = None
            self.drop_entropy = None
            self.e2 = None
            fusion_in = config.temporal_proj_dim

        # ── Fusion & Output Head ──
        self.h1 = nn.Linear(fusion_in, config.fusion_hidden, bias=True)
        self.drop_fusion = nn.Dropout(p=config.fusion_dropout)
        self.urgency_head = nn.Linear(config.fusion_hidden, 1, bias=True)

        self.reset_parameters()

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> MultiScaleCNNTCNModel:
        return cls(MultiScaleCNNTCNConfig.from_mapping(cfg))

    def reset_parameters(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Conv1d):
                nn.init.kaiming_normal_(mod.weight, mode="fan_in", nonlinearity="relu")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.BatchNorm1d):
                mod.reset_running_stats()
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Linear):
                if mod is self.entropy_gate_proj:
                    # Zero-initialized gate projection so entropy starts as a bounded, smooth residual refinement.
                    nn.init.zeros_(mod.weight)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif mod is self.urgency_head:
                    nn.init.xavier_uniform_(mod.weight)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                else:
                    nn.init.kaiming_normal_(mod.weight, mode="fan_in", nonlinearity="relu")
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)

    def _prepare_temporal_channels_first(self, x_temporal: torch.Tensor) -> torch.Tensor:
        expected_feat = self.config.temporal_in_features
        if x_temporal.ndim == 4:
            b, nb, nc, t = x_temporal.shape
            if nb != self.config.n_bands or nc != self.config.n_channels:
                raise ValueError(
                    f"4D x_temporal shape {tuple(x_temporal.shape)} does not match "
                    f"(B, n_bands={self.config.n_bands}, n_channels={self.config.n_channels}, T)."
                )
            return x_temporal.reshape(b, nb * nc, t)
        if x_temporal.ndim == 3:
            b, d1, d2 = x_temporal.shape
            if d1 == expected_feat and d2 != expected_feat:
                return x_temporal.contiguous()
            if d2 == expected_feat:
                return x_temporal.transpose(1, 2).contiguous()
            raise ValueError(
                f"3D x_temporal shape {tuple(x_temporal.shape)} does not match "
                f"[B, {expected_feat}, T] or [B, T, {expected_feat}]."
            )
        raise ValueError(
            f"x_temporal must be 4D [B, F, C, T] or 3D [B, F*C, T] / [B, T, F*C], got {x_temporal.ndim}D."
        )

    def compute_receptive_field(self, sfreq_hz: float = 128.0) -> dict[str, Any]:
        """Analytically compute exact temporal receptive field in input samples and seconds."""
        if sfreq_hz <= 0.0:
            raise ValueError(f"sfreq_hz must be > 0, got {sfreq_hz}")
        max_stem_k = max(int(k) for k in self.config.stem_kernels)
        rf = 1 + (max_stem_k - 1)
        jump = int(self.config.stem_stride)
        rf_after_stem = rf

        rf = rf + (int(self.config.stage2_kernel) - 1) * jump
        jump = jump * int(self.config.stage2_stride)
        rf_after_stage2 = rf

        block_rfs: list[dict[str, Any]] = []
        for idx, d in enumerate(self.config.dilations):
            # Each residual block applies two dilated convolutions of kernel `tcn_kernel` and dilation `d`.
            rf = rf + 2 * (int(self.config.tcn_kernel) - 1) * int(d) * jump
            block_rfs.append(
                {
                    "block_index": idx,
                    "dilation": int(d),
                    "receptive_field_samples": int(rf),
                    "receptive_field_seconds": round(float(rf) / float(sfreq_hz), 4),
                }
            )

        return {
            "sfreq_hz": float(sfreq_hz),
            "causal_padding": bool(self.config.causal_padding),
            "stem_receptive_field_samples": int(rf_after_stem),
            "stage2_receptive_field_samples": int(rf_after_stage2),
            "output_stride_samples": int(jump),
            "receptive_field_samples": int(rf),
            "receptive_field_seconds": round(float(rf) / float(sfreq_hz), 4),
            "per_block_receptive_field": block_rfs,
        }

    def forward(
        self,
        x_temporal: torch.Tensor,
        x_entropy: torch.Tensor | None = None,
    ) -> ModelForwardOutput:
        if self.use_entropy:
            if x_entropy is None:
                raise ValueError("x_entropy must be provided when use_entropy=True.")
            if x_entropy.ndim != 2 or x_entropy.shape[1] != self.config.resolved_entropy_dim:
                raise ValueError(
                    f"x_entropy must have shape [B, {self.config.resolved_entropy_dim}], got {tuple(x_entropy.shape)}."
                )
            if x_temporal.shape[0] != x_entropy.shape[0]:
                raise ValueError(
                    f"Batch size mismatch: x_temporal B={x_temporal.shape[0]} vs x_entropy B={x_entropy.shape[0]}."
                )
        elif x_entropy is not None and x_temporal.shape[0] != x_entropy.shape[0]:
            raise ValueError(
                f"Batch size mismatch: x_temporal B={x_temporal.shape[0]} vs x_entropy B={x_entropy.shape[0]}."
            )

        x = self._prepare_temporal_channels_first(x_temporal)
        branch_outs = [branch(x) for branch in self.stem_branches]
        h = torch.cat(branch_outs, dim=1)
        h = F.gelu(self.stem_bn(self.stem_proj(h)))
        h = F.gelu(self.stage2_bn(self.stage2_conv(h)))

        for blk in self.tcn_blocks:
            h = blk(h)

        # Dual global pooling (avg + max): strictly deterministic on CPU and CUDA!
        avg_pool = h.mean(dim=-1)
        max_pool = h.amax(dim=-1)
        t = F.gelu(self.t_proj(torch.cat((avg_pool, max_pool), dim=-1)))

        if self.use_entropy:
            assert self.e1 is not None and self.drop_entropy is not None and self.e2 is not None
            assert x_entropy is not None
            e = F.gelu(self.e1(x_entropy))
            e = self.drop_entropy(e)
            e = F.gelu(self.e2(e))
            if self.entropy_fusion_mode == "layernorm_gated_residual":
                assert (
                    self.t_norm is not None
                    and self.e_norm is not None
                    and self.entropy_gate_proj is not None
                )
                t_n = self.t_norm(t)
                e_n = self.e_norm(e)
                gate = torch.sigmoid(self.entropy_gate_proj(torch.cat((t_n, e_n), dim=-1)))
                m = t_n + gate * e_n
            else:
                m = torch.cat((t, e), dim=-1)
        else:
            m = t

        m = F.gelu(self.h1(m))
        m = self.drop_fusion(m)
        logits = self.urgency_head(m).squeeze(-1)
        urgency = torch.sigmoid(logits)
        return ModelForwardOutput(urgency=urgency, logits=logits)

    def architecture_summary(
        self,
        time_steps: int = 1280,
        n_bands: int | None = None,
        n_channels: int | None = None,
        sfreq_hz: float = 128.0,
    ) -> dict[str, Any]:
        nb = self.config.n_bands if n_bands is None else int(n_bands)
        nc = self.config.n_channels if n_channels is None else int(n_channels)
        t1 = math.ceil(int(time_steps) / int(self.config.stem_stride))
        t2 = math.ceil(t1 / int(self.config.stage2_stride))
        rf_info = self.compute_receptive_field(sfreq_hz=sfreq_hz)

        layer_params = {
            "stem_branches": sum(p.numel() for p in self.stem_branches.parameters() if p.requires_grad),
            "stem_proj_bn": sum(p.numel() for p in self.stem_proj.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.stem_bn.parameters() if p.requires_grad),
            "stage2_conv_bn": sum(p.numel() for p in self.stage2_conv.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.stage2_bn.parameters() if p.requires_grad),
            "tcn_blocks": sum(p.numel() for p in self.tcn_blocks.parameters() if p.requires_grad),
            "t_proj": sum(p.numel() for p in self.t_proj.parameters() if p.requires_grad),
            "entropy_mlp": (
                0
                if not self.use_entropy
                else sum(p.numel() for p in self.e1.parameters() if p.requires_grad)  # type: ignore[union-attr]
                + sum(p.numel() for p in self.e2.parameters() if p.requires_grad)  # type: ignore[union-attr]
                + (0 if self.t_norm is None else sum(p.numel() for p in self.t_norm.parameters() if p.requires_grad))
                + (0 if self.e_norm is None else sum(p.numel() for p in self.e_norm.parameters() if p.requires_grad))
                + (
                    0
                    if self.entropy_gate_proj is None
                    else sum(p.numel() for p in self.entropy_gate_proj.parameters() if p.requires_grad)
                )
            ),
            "fusion_head": sum(p.numel() for p in self.h1.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.urgency_head.parameters() if p.requires_grad),
        }
        trainable_total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        fusion_dim = (
            self.config.temporal_proj_dim + self.config.entropy_hidden2
            if (self.use_entropy and self.entropy_fusion_mode == "concat")
            else self.config.temporal_proj_dim
        )

        return {
            "model_id": self.model_id,
            "use_entropy": self.use_entropy,
            "entropy_fusion_mode": self.entropy_fusion_mode,
            "causal_padding": bool(self.config.causal_padding),
            "input_shapes": {
                "temporal_4d": ["B", nb, nc, int(time_steps)],
                "temporal_3d_channels_first": ["B", nb * nc, int(time_steps)],
                "entropy_2d": ["B", self.config.resolved_entropy_dim] if self.use_entropy else None,
            },
            "shape_flow": {
                "stem_out": ["B", self.config.stem_channels, t1],
                "stage2_out": ["B", self.config.tcn_channels, t2],
                "tcn_out": ["B", self.config.tcn_channels, t2],
                "dual_pool_out": ["B", self.config.tcn_channels * 2],
                "t_proj_out": ["B", self.config.temporal_proj_dim],
                "fusion_out": ["B", fusion_dim],
                "logits_and_urgency": ["B"],
            },
            "receptive_field": rf_info,
            "trainable_params_by_layer": layer_params,
            "trainable_params_pytorch": trainable_total,
            "complexity": {
                "temporal_sequence_len_tcn": int(t2),
                "n_tcn_blocks": len(self.config.dilations),
                "dilations": list(self.config.dilations),
                "asymptotic_temporal_cost": f"O(L * K * C) with L={t2}, K={self.config.tcn_kernel}, C={self.config.tcn_channels}",
            },
        }
