"""Faithful PyTorch port of `pipeline_3e_v17` Module 7 `CNN–BiLSTM + Entropy MLP` (Task P03.03).

Exact architectural parity verified against `pipeline_3e_v17` lines 546–550, 685–711
and installed `tensorflow==2.21.0` / Keras layer defaults:
  1. **Dual Input Formats (Zero Column-Order Drift):**
     Accepts `x_temporal` as EITHER:
       - 4D Layer-4 cache layout `[B, n_bands, n_channels, T]` (e.g., `[B, 5, 22, 1280]`), reshaped
         band-major/channel-minor into `[B, n_bands * n_channels, T]` (`[B, 110, 1280]`), OR
       - 3D `v17` time-major layout `[B, T, n_bands * n_channels]` (`[B, 1280, 110]`), transposed to
         `[B, 110, 1280]`.
     Matches `pipeline_3e_v17._transform` (`x_ds.transpose(2, 0, 1).reshape(T, -1)`) column-for-column.
  2. **Exact TF/Keras Asymmetric Strided `SAME` Padding (`SamePadConv1d`):**
     PyTorch `nn.Conv1d(..., stride=2, padding="same")` raises `ValueError`. `SamePadConv1d` implements
     the exact TensorFlow/Keras padding rule:
       `out_len = ceil(in_len / stride)`,
       `pad_total = max((out_len - 1) * stride + k - in_len, 0)`,
       `pad_left = pad_total // 2`, `pad_right = pad_total - pad_left`.
     For `T=1280`: `c1(k=7, s=2)` pads `(2, 3)` -> `640`; `c2(k=5, s=2)` pads `(1, 2)` -> `320`;
     `MaxPool1d(4)` -> `80`. Works for arbitrary even and odd sequence lengths.
  3. **Keras Normalization Parity:**
     - `BatchNormalization(momentum=0.99, epsilon=1e-3)` -> `nn.BatchNorm1d(..., eps=1e-3, momentum=0.01)`
       (PyTorch uses `1 - keras_momentum`).
     - `LayerNormalization(epsilon=1e-3)` -> `nn.LayerNorm(..., eps=1e-3)`.
  4. **cuDNN-Eligible `Bidirectional(LSTM(32, dropout=0.1, recurrent_dropout=0.0))`:**
     PyTorch `nn.LSTM(..., num_layers=1, dropout=0.1)` silently ignores `dropout`. We apply explicit
     input dropout (`TemporalInputDropout(p=0.1, timestep_locked=True)` matching Keras variational
     timestep-locked input mask `[B, 1, C]` broadcast over `T`, configurable to standard `[B, T, C]`)
     immediately before a fused cuDNN-eligible `nn.LSTM(64, 32, num_layers=1, batch_first=True,
     bidirectional=True, bias=True)`. Direction concatenation `cat([h_n[0], h_n[1]], dim=-1)` matches
     Keras `Bidirectional(..., return_sequences=False, merge_mode="concat")` (`[B, 64]`).
  5. **Initializers & Exact Parameter Audit (`C=22, n_bands=5, T=1280`):**
     - `he_normal` (`kaiming_normal_(mode="fan_in", nonlinearity="relu")`) on `c1`, `c2`, `t_proj`,
       `e1`, `e2`, `h1`; `glorot_uniform` (`xavier_uniform_`) on `urgency` output head.
     - LSTM: `xavier_uniform_` on `weight_ih_*`, `orthogonal_` on `weight_hh_*`, zeros on biases with
       Keras `unit_forget_bias=True` (`bias_ih_*[H:2H] = 1.0` so `bias_ih + bias_hh = 1.0`).
     - Parameter count: Keras `v17` has `71,745` trainable params + `192` BN running stats = `71,937`
       total. PyTorch cuDNN-native `nn.LSTM(bias=True)` stores separate `bias_ih` and `bias_hh`
       (`+256` params = `4 * 32 * 2`), giving `72,001` trainable params (`+ 192` float BN running stats
       = `72,193` float params+buffers; `+ 2` int64 `num_batches_tracked`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.registry import BaseEEGForecastingModel, ModelForwardOutput, register_model


def compute_tf_same_pad_1d(in_len: int, kernel_size: int, stride: int, dilation: int = 1) -> tuple[int, int]:
    """Compute exact TensorFlow/Keras 1D asymmetric `SAME` padding `(pad_left, pad_right)`."""
    if in_len <= 0 or kernel_size <= 0 or stride <= 0 or dilation <= 0:
        raise ValueError(
            f"All conv geometry args must be > 0, got in_len={in_len}, k={kernel_size}, s={stride}, d={dilation}"
        )
    eff_k = (kernel_size - 1) * dilation + 1
    out_len = math.ceil(in_len / stride)
    pad_total = max((out_len - 1) * stride + eff_k - in_len, 0)
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return pad_left, pad_right


class SamePadConv1d(nn.Module):
    """1D convolution implementing exact TensorFlow/Keras `padding='same'` for arbitrary strides."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.dilation = int(dilation)
        self.conv = nn.Conv1d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=0,
            dilation=self.dilation,
            bias=bias,
        )

    @property
    def weight(self) -> nn.Parameter:
        return self.conv.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.conv.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"SamePadConv1d expects 3D [B, C, T], got shape {tuple(x.shape)}")
        pad_left, pad_right = compute_tf_same_pad_1d(
            int(x.shape[-1]),
            self.kernel_size,
            self.stride,
            self.dilation,
        )
        if pad_left > 0 or pad_right > 0:
            x = F.pad(x, (pad_left, pad_right), mode="constant", value=0.0)
        return self.conv(x)


class TemporalInputDropout(nn.Module):
    """Explicit input dropout before cuDNN `nn.LSTM` (solves single-layer `nn.LSTM` ignored-dropout trap).

    When `timestep_locked=True` (default), applies a single variational mask `[B, 1, C]` broadcast
    across all timesteps `T` during training, matching Keras `LSTM(dropout=0.1)` semantics while
    preserving full cuDNN fused-kernel eligibility on CUDA (`recurrent_dropout=0.0`).
    """

    def __init__(self, p: float = 0.1, *, timestep_locked: bool = True) -> None:
        super().__init__()
        if not (0.0 <= p < 1.0):
            raise ValueError(f"Dropout probability p must lie in [0, 1), got {p}")
        self.p = float(p)
        self.timestep_locked = bool(timestep_locked)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        if x.ndim != 3:
            raise ValueError(f"TemporalInputDropout expects 3D [B, T, C], got shape {tuple(x.shape)}")
        if not self.timestep_locked:
            return F.dropout(x, p=self.p, training=True)
        # Variational timestep-locked mask [B, 1, C] scaled by 1 / (1 - p), identical across T.
        keep_prob = 1.0 - self.p
        mask = torch.empty((x.shape[0], 1, x.shape[2]), device=x.device, dtype=x.dtype).bernoulli_(keep_prob)
        return x * (mask / keep_prob)


@dataclass(frozen=True)
class CNNBiLSTMConfig:
    """Typed configuration for `CNNBiLSTMEntropyModel` (patient- and montage-agnostic)."""

    n_bands: int = 5
    n_channels: int = 22
    entropy_dim: int | None = None
    use_entropy: bool = True
    conv1_filters: int = 32
    conv1_kernel: int = 7
    conv1_stride: int = 2
    conv2_filters: int = 64
    conv2_kernel: int = 5
    conv2_stride: int = 2
    pool_size: int = 4
    pre_lstm_dropout: float = 0.2
    lstm_hidden: int = 32
    lstm_input_dropout: float = 0.1
    lstm_dropout_timestep_locked: bool = True
    temporal_proj_dim: int = 32
    entropy_hidden1: int = 64
    entropy_dropout: float = 0.3
    entropy_hidden2: int = 32
    fusion_hidden: int = 48
    fusion_dropout: float = 0.25
    bn_eps: float = 1e-3
    bn_momentum: float = 0.01  # Equals 1 - 0.99 Keras BatchNormalization momentum
    ln_eps: float = 1e-3       # Matches Keras LayerNormalization default epsilon=0.001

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
        if self.pool_size < 1 or self.lstm_hidden < 1:
            raise ValueError("pool_size and lstm_hidden must be >= 1.")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> CNNBiLSTMConfig:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in cfg.items() if k in allowed}
        inst = cls(**kwargs)
        inst.validate()
        return inst


@register_model("cnn_bilstm")
class CNNBiLSTMEntropyModel(BaseEEGForecastingModel):
    """Faithful PyTorch implementation of `pipeline_3e_v17` Module 7 `CNN–BiLSTM + Entropy MLP`."""

    model_id: str = "cnn_bilstm"

    def __init__(self, config: CNNBiLSTMConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = CNNBiLSTMConfig.from_mapping(kwargs)
        else:
            config.validate()
        self.config = config

        feat_size = config.temporal_in_features
        ent_dim = config.resolved_entropy_dim

        # ── Temporal Branch (matching pipeline_3e_v17 lines 688–697) ──
        self.c1 = SamePadConv1d(
            in_channels=feat_size,
            out_channels=config.conv1_filters,
            kernel_size=config.conv1_kernel,
            stride=config.conv1_stride,
            bias=True,
        )
        self.bn1 = nn.BatchNorm1d(
            config.conv1_filters,
            eps=config.bn_eps,
            momentum=config.bn_momentum,
        )
        self.c2 = SamePadConv1d(
            in_channels=config.conv1_filters,
            out_channels=config.conv2_filters,
            kernel_size=config.conv2_kernel,
            stride=config.conv2_stride,
            bias=True,
        )
        self.bn2 = nn.BatchNorm1d(
            config.conv2_filters,
            eps=config.bn_eps,
            momentum=config.bn_momentum,
        )
        self.pool = nn.MaxPool1d(kernel_size=config.pool_size, stride=config.pool_size)
        self.drop_temporal = nn.Dropout(p=config.pre_lstm_dropout)
        self.lstm_in_drop = TemporalInputDropout(
            p=config.lstm_input_dropout,
            timestep_locked=config.lstm_dropout_timestep_locked,
        )
        self.bilstm = nn.LSTM(
            input_size=config.conv2_filters,
            hidden_size=config.lstm_hidden,
            num_layers=1,
            batch_first=True,
            dropout=0.0,  # Explicit lstm_in_drop applied above; keeps cuDNN kernel fused & active
            bidirectional=True,
            bias=True,
        )
        self.ln_lstm = nn.LayerNorm(config.lstm_hidden * 2, eps=config.ln_eps)
        self.t_proj = nn.Linear(config.lstm_hidden * 2, config.temporal_proj_dim, bias=True)

        # ── Entropy MLP Branch (matching pipeline_3e_v17 lines 700–703; optional for ablation) ──
        self.use_entropy: bool = bool(config.use_entropy)
        if self.use_entropy:
            self.e1: nn.Linear | None = nn.Linear(ent_dim, config.entropy_hidden1, bias=True)
            self.drop_entropy: nn.Dropout | None = nn.Dropout(p=config.entropy_dropout)
            self.e2: nn.Linear | None = nn.Linear(config.entropy_hidden1, config.entropy_hidden2, bias=True)
            fusion_in = config.temporal_proj_dim + config.entropy_hidden2
        else:
            self.e1 = None
            self.drop_entropy = None
            self.e2 = None
            fusion_in = config.temporal_proj_dim

        # ── Feature Fusion & Urgency Head (matching pipeline_3e_v17 lines 706–709) ──
        self.h1 = nn.Linear(fusion_in, config.fusion_hidden, bias=True)
        self.drop_fusion = nn.Dropout(p=config.fusion_dropout)
        self.urgency_head = nn.Linear(config.fusion_hidden, 1, bias=True)

        self.reset_parameters()

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> CNNBiLSTMEntropyModel:
        return cls(CNNBiLSTMConfig.from_mapping(cfg))

    def reset_parameters(self) -> None:
        """Apply exact Keras `v17` initializers: he_normal, Glorot+Orthogonal+unit_forget_bias."""
        # He-normal (ReLU fan_in) on Conv1d and hidden ReLU Linear layers (v17 lines 689, 691, 697, 701, 703, 707)
        he_mods: list[nn.Module] = [self.c1.conv, self.c2.conv, self.t_proj]
        if self.e1 is not None and self.e2 is not None:
            he_mods.extend([self.e1, self.e2])
        he_mods.append(self.h1)
        for mod in he_mods:
            nn.init.kaiming_normal_(mod.weight, mode="fan_in", nonlinearity="relu")
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

        # Glorot uniform on sigmoid output head (Keras Dense default, v17 line 709)
        nn.init.xavier_uniform_(self.urgency_head.weight)
        nn.init.zeros_(self.urgency_head.bias)

        # Normalization layers: gamma=1, beta=0, running stats reset
        for bn in (self.bn1, self.bn2):
            bn.reset_running_stats()
            nn.init.ones_(bn.weight)
            nn.init.zeros_(bn.bias)
        nn.init.ones_(self.ln_lstm.weight)
        nn.init.zeros_(self.ln_lstm.bias)

        # BiLSTM: Glorot uniform on weight_ih, Orthogonal on weight_hh, unit_forget_bias=True on [H:2H]
        hidden = self.config.lstm_hidden
        for suffix in ("_l0", "_l0_reverse"):
            w_ih = getattr(self.bilstm, f"weight_ih{suffix}")
            w_hh = getattr(self.bilstm, f"weight_hh{suffix}")
            b_ih = getattr(self.bilstm, f"bias_ih{suffix}")
            b_hh = getattr(self.bilstm, f"bias_hh{suffix}")
            nn.init.xavier_uniform_(w_ih)
            nn.init.orthogonal_(w_hh)
            nn.init.zeros_(b_ih)
            nn.init.zeros_(b_hh)
            # Keras unit_forget_bias=True: forget gate slice [H:2H] sums to 1.0 (bias_ih + bias_hh = 1.0)
            with torch.no_grad():
                b_ih[hidden : 2 * hidden].fill_(1.0)

    def _prepare_temporal_channels_first(self, x_temporal: torch.Tensor) -> torch.Tensor:
        """Accept [B, n_bands, n_channels, T], [B, T, F*C], or channels-first [B, F*C, T] -> [B, F*C, T]."""
        expected_feat = self.config.temporal_in_features
        if x_temporal.ndim == 4:
            b, nb, nc, t = x_temporal.shape
            if nb != self.config.n_bands or nc != self.config.n_channels:
                raise ValueError(
                    f"4D x_temporal shape {tuple(x_temporal.shape)} does not match "
                    f"(B, n_bands={self.config.n_bands}, n_channels={self.config.n_channels}, T)."
                )
            # Band-major, channel-minor flatten matches v17 x_ds.transpose(2,0,1).reshape(T,-1) identically!
            return x_temporal.reshape(b, nb * nc, t)
        if x_temporal.ndim == 3:
            b, d1, d2 = x_temporal.shape
            if d1 == expected_feat and d2 != expected_feat:
                # Channels-first 3D layout (e.g. R2 full-rate 256 Hz [B, C, T] when n_bands=1)
                return x_temporal.contiguous()
            if d2 == expected_feat:
                # Time-major v17 3D layout [B, T, n_bands*n_channels]
                return x_temporal.transpose(1, 2).contiguous()
            raise ValueError(
                f"3D x_temporal shape {tuple(x_temporal.shape)} does not match "
                f"[B, T, {expected_feat}] or [B, {expected_feat}, T]."
            )
        raise ValueError(
            f"x_temporal must be 4D [B, n_bands, n_channels, T] or 3D [B, T, F*C] / [B, F*C, T], "
            f"got {x_temporal.ndim}D shape {tuple(x_temporal.shape)}."
        )

    def forward(
        self,
        x_temporal: torch.Tensor,
        x_entropy: torch.Tensor | None = None,
    ) -> ModelForwardOutput:
        """Run temporal CNN-BiLSTM (+ optional entropy MLP fusion) and return `ModelForwardOutput`."""
        if self.use_entropy:
            if x_entropy is None:
                raise ValueError("x_entropy must be provided when use_entropy=True.")
            if x_entropy.ndim != 2:
                raise ValueError(f"x_entropy must be 2D [B, entropy_dim], got shape {tuple(x_entropy.shape)}")
            if x_entropy.shape[1] != self.config.resolved_entropy_dim:
                raise ValueError(
                    f"x_entropy dim ({x_entropy.shape[1]}) != configured entropy_dim ({self.config.resolved_entropy_dim})."
                )
            if x_temporal.shape[0] != x_entropy.shape[0]:
                raise ValueError(
                    f"Batch size mismatch: x_temporal B={x_temporal.shape[0]} vs x_entropy B={x_entropy.shape[0]}."
                )
        elif x_entropy is not None and x_temporal.shape[0] != x_entropy.shape[0]:
            raise ValueError(
                f"Batch size mismatch: x_temporal B={x_temporal.shape[0]} vs x_entropy B={x_entropy.shape[0]}."
            )

        # Temporal stream: [B, F, T] -> Conv1/BN1/ReLU -> Conv2/BN2/ReLU -> MaxPool(4) -> Drop -> BiLSTM
        t = self._prepare_temporal_channels_first(x_temporal)
        t = F.relu(self.bn1(self.c1(t)))
        t = F.relu(self.bn2(self.c2(t)))
        t = self.pool(t)
        if t.shape[-1] < 1:
            raise ValueError(
                f"Sequence length collapsed to 0 after strided convs + MaxPool({self.config.pool_size}). "
                f"Input temporal length {x_temporal.shape[-1] if x_temporal.ndim == 4 else x_temporal.shape[1]} is too short."
            )
        t = self.drop_temporal(t)
        t = t.transpose(1, 2).contiguous()  # [B, T_pool, 64]
        t = self.lstm_in_drop(t)
        self.bilstm.flatten_parameters()
        _seq_out, (h_n, _c_n) = self.bilstm(t)
        # Concatenate final forward state h_n[0] and final backward state h_n[1] -> [B, 64]
        t = torch.cat((h_n[0], h_n[1]), dim=-1)
        t = self.ln_lstm(t)
        t = F.relu(self.t_proj(t))

        if self.use_entropy:
            assert self.e1 is not None and self.drop_entropy is not None and self.e2 is not None
            assert x_entropy is not None
            # Entropy stream: [B, 3*C] -> Dense(64, relu) -> Drop(0.3) -> Dense(32, relu)
            e = F.relu(self.e1(x_entropy))
            e = self.drop_entropy(e)
            e = F.relu(self.e2(e))
            m = torch.cat((t, e), dim=-1)
        else:
            m = t

        # Fusion & output head: -> Dense(48, relu) -> Drop(0.25) -> Dense(1) -> sigmoid
        m = F.relu(self.h1(m))
        m = self.drop_fusion(m)
        logits = self.urgency_head(m).squeeze(-1)  # [B]
        urgency = torch.sigmoid(logits)            # [B] in (0, 1)
        return ModelForwardOutput(urgency=urgency, logits=logits)

    def architecture_summary(
        self,
        time_steps: int = 1280,
        n_bands: int | None = None,
        n_channels: int | None = None,
        sfreq_hz: float = 128.0,
    ) -> dict[str, Any]:
        """Return exact layer-by-layer shape flow, receptive field, parameter breakdown, and Keras parity audit."""
        nb = self.config.n_bands if n_bands is None else int(n_bands)
        nc = self.config.n_channels if n_channels is None else int(n_channels)
        t1 = math.ceil(time_steps / self.config.conv1_stride)
        t2 = math.ceil(t1 / self.config.conv2_stride)
        t_pool = t2 // self.config.pool_size

        # Exact CNN front-end receptive field prior to full-window BiLSTM aggregation:
        rf_c1 = 1 + (self.config.conv1_kernel - 1)
        j_c1 = self.config.conv1_stride
        rf_c2 = rf_c1 + (self.config.conv2_kernel - 1) * j_c1
        j_c2 = j_c1 * self.config.conv2_stride
        rf_pool = rf_c2 + (self.config.pool_size - 1) * j_c2
        j_pool = j_c2 * self.config.pool_size

        layer_params: dict[str, int] = {}
        for name, mod in (
            ("c1", self.c1),
            ("bn1", self.bn1),
            ("c2", self.c2),
            ("bn2", self.bn2),
            ("bilstm", self.bilstm),
            ("ln_lstm", self.ln_lstm),
            ("t_proj", self.t_proj),
            ("e1", self.e1),
            ("e2", self.e2),
            ("h1", self.h1),
            ("urgency_head", self.urgency_head),
        ):
            layer_params[name] = (
                0 if mod is None else sum(p.numel() for p in mod.parameters() if p.requires_grad)
            )

        trainable_total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        bn_float_buffers = int(
            self.bn1.running_mean.numel()
            + self.bn1.running_var.numel()
            + self.bn2.running_mean.numel()
            + self.bn2.running_var.numel()
        )
        cudnn_dual_bias_delta = 4 * self.config.lstm_hidden * 2  # bias_hh forward + reverse
        keras_v17_trainable_equivalent = trainable_total - cudnn_dual_bias_delta
        keras_v17_total_equivalent = keras_v17_trainable_equivalent + bn_float_buffers
        fusion_dim = (
            self.config.temporal_proj_dim + self.config.entropy_hidden2
            if self.use_entropy
            else self.config.temporal_proj_dim
        )

        return {
            "model_id": self.model_id,
            "use_entropy": self.use_entropy,
            "input_shapes": {
                "temporal_4d_cache": ["B", nb, nc, int(time_steps)],
                "temporal_3d_v17": ["B", int(time_steps), nb * nc],
                "temporal_3d_channels_first": ["B", nb * nc, int(time_steps)],
                "entropy_2d": ["B", self.config.resolved_entropy_dim] if self.use_entropy else None,
            },
            "shape_flow": {
                "c1_out": ["B", self.config.conv1_filters, t1],
                "c2_out": ["B", self.config.conv2_filters, t2],
                "pool_out": ["B", self.config.conv2_filters, t_pool],
                "bilstm_in": ["B", t_pool, self.config.conv2_filters],
                "bilstm_concat_out": ["B", self.config.lstm_hidden * 2],
                "t_proj_out": ["B", self.config.temporal_proj_dim],
                "e2_out": ["B", self.config.entropy_hidden2] if self.use_entropy else None,
                "fusion_out": ["B", fusion_dim],
                "h1_out": ["B", self.config.fusion_hidden],
                "logits_and_urgency": ["B"],
            },
            "receptive_field": {
                "cnn_frontend_samples": int(rf_pool),
                "cnn_frontend_seconds": round(float(rf_pool) / float(sfreq_hz), 4),
                "cnn_frontend_stride_samples": int(j_pool),
                "global_window_samples": int(time_steps),
                "global_window_seconds": round(float(time_steps) / float(sfreq_hz), 4),
                "aggregation_type": "bidirectional_lstm_full_window",
            },
            "trainable_params_by_layer": layer_params,
            "trainable_params_pytorch": trainable_total,
            "bn_float_running_buffers": bn_float_buffers,
            "total_float_params_and_buffers_pytorch": trainable_total + bn_float_buffers,
            "cudnn_dual_bias_extra_params": cudnn_dual_bias_delta,
            "keras_v17_trainable_equivalent": keras_v17_trainable_equivalent,
            "keras_v17_total_equivalent": keras_v17_total_equivalent,
            "parity_notes": {
                "conv1d_padding": "Exact TF/Keras asymmetric SAME 1D padding via SamePadConv1d",
                "batch_norm": f"eps={self.config.bn_eps}, momentum={self.config.bn_momentum} (matches Keras eps=1e-3, momentum=0.99)",
                "layer_norm": f"eps={self.config.ln_eps} (matches Keras default epsilon=1e-3)",
                "lstm_dropout": (
                    f"Explicit TemporalInputDropout(p={self.config.lstm_input_dropout}, "
                    f"timestep_locked={self.config.lstm_dropout_timestep_locked}) before cuDNN-eligible nn.LSTM(dropout=0.0)"
                ),
                "lstm_init": "weight_ih=xavier_uniform, weight_hh=orthogonal, unit_forget_bias=True (bias_ih[H:2H]=1.0)",
                "cudnn_eligible": True,
            },
        }
