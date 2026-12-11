"""Convolutional-Stem Pre-LN Temporal Transformer + Entropy MLP (Branch A Model 03 / Phase 05).

Paper-grounded design (`Vaswani et al. 2017`, `Song et al. 2023` EEG-Conformer style tokenizer):
  1. **3-Stage Strided Convolutional Temporal Tokenizer:**
     Maps arbitrary-montage EEG `[B, F, C, T]` or `[B, C, T]` through 3 strided conv stages
     (`in -> 48 [k=7, s=2] -> 64 [k=5, s=2] -> d_model=64 [k=5, s=4]`, total stride `16`):
       - At `128 Hz` (`T=1280`): yields exact `80` temporal tokens (`125 ms` per token, `0.242 s` local RF).
       - At `256 Hz` (`T=2560`): yields `160` tokens, optionally pooled deterministically to `token_pool_to=80`
         so self-attention remains compact `O(N_tok^2)` (`81 x 81` with `[CLS]`).
  2. **Pre-LayerNorm Transformer Encoder (`norm_first=True`):**
     Prepends learnable `[CLS]` token + fixed sinusoidal positional encoding (`d_model=64`), applies
     `n_layers=2` (configurable) Pre-LN Transformer layers (`n_heads=4, ffn_dim=192, dropout=0.15`),
     with optional strict upper-triangular causal attention mask (`causal_attention=True` for Branch B!).
  3. **Dual `[CLS]` + Mean Readout & Optional Entropy Fusion:**
     `LayerNorm(64)` -> `cat([cls_out, mean_tokens])` (`128 -> 32`) + optional Entropy MLP (`3*C -> 64 -> 32`)
     -> Fusion head (`-> 48 -> 1`), `~170K` trainable params (`C=22, F=5`, strictly within `[80K, 220K]`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cnn_tcn import FlexiblePadConv1d
from src.models.registry import BaseEEGForecastingModel, ModelForwardOutput, register_model


def _build_sinusoidal_positional_encoding(seq_len: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Compute exact `Vaswani et al. 2017` sinusoidal positional encoding `[1, seq_len, d_model]`."""
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / float(d_model))
    )
    pe = torch.zeros((seq_len, d_model), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div_term)
    if d_model % 2 == 0:
        pe[:, 1::2] = torch.cos(pos * div_term)
    else:
        pe[:, 1::2] = torch.cos(pos * div_term[:-1])
    return pe.unsqueeze(0).to(dtype=dtype)


def _deterministic_pool_tokens_1d(x_bct: torch.Tensor, target_len: int) -> torch.Tensor:
    """Deterministically downsample `[B, D, T]` to `[B, D, target_len]` without CUDA non-deterministic adaptive pool."""
    cur_len = int(x_bct.shape[-1])
    if cur_len <= target_len:
        return x_bct
    if cur_len % target_len == 0:
        factor = cur_len // target_len
        return F.avg_pool1d(x_bct, kernel_size=factor, stride=factor)
    # Deterministic piecewise bin-averaging via exact index boundaries.
    chunks: list[torch.Tensor] = []
    for i in range(target_len):
        s0 = (i * cur_len) // target_len
        s1 = max(s0 + 1, ((i + 1) * cur_len) // target_len)
        chunks.append(x_bct[:, :, s0:s1].mean(dim=-1, keepdim=True))
    return torch.cat(chunks, dim=-1)


@dataclass(frozen=True)
class CNNTemporalTransformerConfig:
    """Typed configuration for `CNNTemporalTransformerModel` (patient- and montage-agnostic)."""

    n_bands: int = 5
    n_channels: int = 22
    entropy_dim: int | None = None
    use_entropy: bool = True
    stem_c1: int = 48
    stem_c2: int = 64
    d_model: int = 64
    stem_kernels: tuple[int, int, int] = (7, 5, 5)
    stem_strides: tuple[int, int, int] = (2, 2, 4)
    token_pool_to: int | None = 80
    n_layers: int = 2
    n_heads: int = 4
    ffn_dim: int = 192
    dropout: float = 0.15
    causal_attention: bool = False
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
        if self.d_model < 4 or self.n_heads < 1 or (self.d_model % self.n_heads) != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if len(self.stem_kernels) != 3 or len(self.stem_strides) != 3:
            raise ValueError("stem_kernels and stem_strides must have length 3.")
        if self.token_pool_to is not None and self.token_pool_to < 1:
            raise ValueError(f"token_pool_to must be >= 1 or None, got {self.token_pool_to}")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> CNNTemporalTransformerConfig:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs: dict[str, Any] = {}
        for k, v in cfg.items():
            if k not in allowed:
                continue
            if k in ("stem_kernels", "stem_strides") and isinstance(v, (list, tuple)):
                kwargs[k] = tuple(int(x) for x in v)
            else:
                kwargs[k] = v
        inst = cls(**kwargs)
        inst.validate()
        return inst


@register_model("cnn_transformer")
class CNNTemporalTransformerModel(BaseEEGForecastingModel):
    """3-stage CNN temporal tokenizer + Pre-LN Transformer encoder + optional Entropy MLP."""

    model_id: str = "cnn_transformer"

    def __init__(self, config: CNNTemporalTransformerConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = CNNTemporalTransformerConfig.from_mapping(kwargs)
        else:
            config.validate()
        self.config = config
        self.use_entropy: bool = bool(config.use_entropy)

        feat_size = config.temporal_in_features
        ent_dim = config.resolved_entropy_dim
        k1, k2, k3 = config.stem_kernels
        s1, s2, s3 = config.stem_strides

        # ── 3-Stage Strided Convolutional Tokenizer ──
        self.conv1 = FlexiblePadConv1d(
            feat_size,
            config.stem_c1,
            k1,
            stride=s1,
            bias=False,
            causal_padding=config.causal_attention,
        )
        self.bn1 = nn.BatchNorm1d(config.stem_c1, eps=config.bn_eps, momentum=config.bn_momentum)
        self.conv2 = FlexiblePadConv1d(
            config.stem_c1,
            config.stem_c2,
            k2,
            stride=s2,
            bias=False,
            causal_padding=config.causal_attention,
        )
        self.bn2 = nn.BatchNorm1d(config.stem_c2, eps=config.bn_eps, momentum=config.bn_momentum)
        self.conv3 = FlexiblePadConv1d(
            config.stem_c2,
            config.d_model,
            k3,
            stride=s3,
            bias=False,
            causal_padding=config.causal_attention,
        )
        self.bn3 = nn.BatchNorm1d(config.d_model, eps=config.bn_eps, momentum=config.bn_momentum)

        # ── Pre-LN Transformer Encoder ──
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.pos_drop = nn.Dropout(p=config.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ffn_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=config.n_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(config.d_model, eps=1e-5)
        self.t_proj = nn.Linear(config.d_model * 2, config.temporal_proj_dim, bias=True)

        # ── Optional Entropy MLP Branch ──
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

        # ── Fusion & Output Head ──
        self.h1 = nn.Linear(fusion_in, config.fusion_hidden, bias=True)
        self.drop_fusion = nn.Dropout(p=config.fusion_dropout)
        self.urgency_head = nn.Linear(config.fusion_hidden, 1, bias=True)

        self.reset_parameters()

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> CNNTemporalTransformerModel:
        return cls(CNNTemporalTransformerConfig.from_mapping(cfg))

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for mod in (self.conv1.conv, self.conv2.conv, self.conv3.conv):
            nn.init.kaiming_normal_(mod.weight, mode="fan_in", nonlinearity="relu")
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        for bn in (self.bn1, self.bn2, self.bn3):
            bn.reset_running_stats()
            nn.init.ones_(bn.weight)
            nn.init.zeros_(bn.bias)
        for lin in (self.t_proj, self.e1, self.e2, self.h1):
            if lin is not None:
                nn.init.kaiming_normal_(lin.weight, mode="fan_in", nonlinearity="relu")
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
        nn.init.xavier_uniform_(self.urgency_head.weight)
        nn.init.zeros_(self.urgency_head.bias)
        nn.init.ones_(self.final_norm.weight)
        nn.init.zeros_(self.final_norm.bias)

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
        h = F.gelu(self.bn1(self.conv1(x)))
        h = F.gelu(self.bn2(self.conv2(h)))
        h = F.gelu(self.bn3(self.conv3(h)))  # [B, d_model, N_tok]

        if self.config.token_pool_to is not None and h.shape[-1] > int(self.config.token_pool_to):
            h = _deterministic_pool_tokens_1d(h, int(self.config.token_pool_to))

        tokens = h.transpose(1, 2).contiguous()  # [B, N_tok, d_model]
        bsz, n_tok, _ = tokens.shape
        cls = self.cls_token.expand(bsz, -1, -1)

        if self.config.causal_attention:
            # Place [CLS] at the end under causal masking so it attends to all past tokens 0..N_tok-1
            # while token i attends strictly to j <= i (zero future lookahead).
            seq = torch.cat((tokens, cls), dim=1)  # [B, N_tok + 1, d_model]
            pe = _build_sinusoidal_positional_encoding(n_tok + 1, self.config.d_model, seq.device, seq.dtype)
            seq = self.pos_drop(seq + pe)
            causal_mask = torch.triu(
                torch.ones((n_tok + 1, n_tok + 1), device=seq.device, dtype=torch.bool),
                diagonal=1,
            )
            encoded = self.final_norm(self.transformer(seq, mask=causal_mask))
            cls_out = encoded[:, -1, :]
            mean_tok = encoded[:, :-1, :].mean(dim=1)
        else:
            seq = torch.cat((cls, tokens), dim=1)  # [B, 1 + N_tok, d_model]
            pe = _build_sinusoidal_positional_encoding(n_tok + 1, self.config.d_model, seq.device, seq.dtype)
            seq = self.pos_drop(seq + pe)
            encoded = self.final_norm(self.transformer(seq))
            cls_out = encoded[:, 0, :]
            mean_tok = encoded[:, 1:, :].mean(dim=1)

        t = F.gelu(self.t_proj(torch.cat((cls_out, mean_tok), dim=-1)))

        if self.use_entropy:
            assert self.e1 is not None and self.drop_entropy is not None and self.e2 is not None
            assert x_entropy is not None
            e = F.gelu(self.e1(x_entropy))
            e = self.drop_entropy(e)
            e = F.gelu(self.e2(e))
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
        k1, k2, k3 = self.config.stem_kernels
        s1, s2, s3 = self.config.stem_strides
        t1 = math.ceil(int(time_steps) / s1)
        t2 = math.ceil(t1 / s2)
        t3 = math.ceil(t2 / s3)
        n_tok = min(t3, int(self.config.token_pool_to)) if self.config.token_pool_to is not None else t3

        rf1 = 1 + (k1 - 1)
        j1 = s1
        rf2 = rf1 + (k2 - 1) * j1
        j2 = j1 * s2
        rf3 = rf2 + (k3 - 1) * j2
        j3 = j2 * s3

        layer_params = {
            "cnn_tokenizer": (
                sum(p.numel() for p in self.conv1.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.bn1.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.conv2.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.bn2.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.conv3.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.bn3.parameters() if p.requires_grad)
            ),
            "transformer_encoder": (
                self.cls_token.numel()
                + sum(p.numel() for p in self.transformer.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.final_norm.parameters() if p.requires_grad)
            ),
            "t_proj": sum(p.numel() for p in self.t_proj.parameters() if p.requires_grad),
            "entropy_mlp": (
                0
                if not self.use_entropy
                else sum(p.numel() for p in self.e1.parameters() if p.requires_grad)  # type: ignore[union-attr]
                + sum(p.numel() for p in self.e2.parameters() if p.requires_grad)  # type: ignore[union-attr]
            ),
            "fusion_head": sum(p.numel() for p in self.h1.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.urgency_head.parameters() if p.requires_grad),
        }
        trainable_total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        fusion_dim = (
            self.config.temporal_proj_dim + self.config.entropy_hidden2
            if self.use_entropy
            else self.config.temporal_proj_dim
        )

        return {
            "model_id": self.model_id,
            "use_entropy": self.use_entropy,
            "causal_attention": bool(self.config.causal_attention),
            "input_shapes": {
                "temporal_4d": ["B", nb, nc, int(time_steps)],
                "temporal_3d_channels_first": ["B", nb * nc, int(time_steps)],
                "entropy_2d": ["B", self.config.resolved_entropy_dim] if self.use_entropy else None,
            },
            "shape_flow": {
                "conv1_out": ["B", self.config.stem_c1, t1],
                "conv2_out": ["B", self.config.stem_c2, t2],
                "conv3_out": ["B", self.config.d_model, t3],
                "transformer_seq_in": ["B", n_tok + 1, self.config.d_model],
                "t_proj_out": ["B", self.config.temporal_proj_dim],
                "fusion_out": ["B", fusion_dim],
                "logits_and_urgency": ["B"],
            },
            "receptive_field": {
                "tokenizer_local_rf_samples": int(rf3),
                "tokenizer_local_rf_seconds": round(float(rf3) / float(sfreq_hz), 4),
                "tokenizer_stride_samples": int(j3),
                "token_duration_seconds": round(float(time_steps) / (float(sfreq_hz) * max(1, n_tok)), 4),
                "global_window_samples": int(time_steps),
                "global_window_seconds": round(float(time_steps) / float(sfreq_hz), 4),
                "aggregation_type": "pre_ln_multihead_self_attention_global",
            },
            "trainable_params_by_layer": layer_params,
            "trainable_params_pytorch": trainable_total,
            "complexity": {
                "n_tokens_excluding_cls": int(n_tok),
                "n_tokens_total": int(n_tok + 1),
                "n_layers": int(self.config.n_layers),
                "n_heads": int(self.config.n_heads),
                "d_model": int(self.config.d_model),
                "attention_matrix_entries_per_head": int((n_tok + 1) ** 2),
            },
        }
