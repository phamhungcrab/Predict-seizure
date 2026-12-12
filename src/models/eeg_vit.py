"""Lightweight Native-STFT 2D Spectro-Temporal EEG-ViT + Entropy MLP (Branch A Model 04 / Phase 05).

Paper-grounded design (`Dosovitskiy et al. 2020`, `Xiao et al. 2021` early-conv ViT):
  - **ZERO RGB image resizing, ZERO ImageNet pretrained weights, ZERO 22-channel hardcoding!**
  - **Native EEG Time-Frequency Front-End (`R3` primary + `R1` controlled compatibility):**
      1. Primary `256 Hz` full-rate filtered EEG `[B, C, T=2560]` (`Layer 2` `filtered_eeg_uv`):
         Deterministic `float32` `torch.stft` (`n_fft=128, win_length=128, hop_length=32, center=True,
         pad_mode="reflect"`, Hann window) -> `df = 2.0 Hz`, `dt = 0.125 s`, selecting physical passband
         bins `1..36` = **`2.0–72.0 Hz` (`36` frequency bins)** × **`80` time frames**, log-power
         `log10(|X|^2 + 1e-6)` with per-window per-channel standardization -> `[B, C, 36, 80]`.
      2. Controlled `128 Hz` multiband `[B, 5, C, T=1280]` (`R1` apples-to-apples control):
         Forms an equal-variance band-superposition surrogate `sum(bands) / sqrt(n_bands)` -> `[B, C, 1280]`
         (NOTE: because each sub-band in `X_multiband` is independently Z-scored per window, this equal-variance
         sum is a spectral-superposition surrogate rather than an exact physical broadband reconstruction!),
         then computes deterministic `torch.stft` using explicit `temporal_sfreq_hz` (`n_fft=64, hop=16` at
         `128 Hz` -> `df = 2.0 Hz`, `dt = 0.125 s`, `bins 1..32` = `2.0–64.0 Hz`, zero-padded with `4` bins
         above the `64 Hz` Nyquist ceiling).
      3. Pure Broadband `128 Hz` `[B, C, 1280]` (`broadband_decimate_256_to_128hz=True`) & arbitrary window
         durations (e.g., `20 s` at `128 Hz` [`T=2560`] or `256 Hz` [`T=5120`]): resolved strictly from
         explicit `temporal_sfreq_hz` / `sfreq_hz` (NEVER inferred from sample length `T`!), dynamically
         computing `n_fft = round(sfreq / stft_freq_res_hz)`, `hop = round(sfreq * stft_hop_s)`, and
         `target_t = max(8, round(T / hop))` (`80` frames / `10` time patches for `10 s`; `160` frames /
         `20` time patches for `20 s`).
  - **Spatial-Channel 2D Conv Stem + 2D Patch Embedding + 3-Layer Pre-LN ViT:**
      - `Conv2d(C, 24, 3x3, s=1) + BN + GELU` -> `Conv2d(24, 32, 3x3, s=2) + BN + GELU` (`[36, 80] -> [18, 40]`)
      - Patch projection `Conv2d(32, d_model=64, kernel=(3, 4), stride=(3, 4))` -> **`6` frequency patches
        (`12 Hz` each) × `10` temporal patches (`1.0 s` each) = `60` spectro-temporal tokens**!
      - Factorized 2D learnable positional embeddings (`freq_embed [1, 6, 1, 64] + time_embed [1, 1, 10, 64]`,
        deterministically interpolated if grid shape differs) + `[CLS]` token (`61` tokens) -> `3` Pre-LN
        Transformer layers (`d_model=64, n_heads=4, ffn_dim=192, dropout=0.15`) -> `[CLS] + mean` readout
        -> optional Entropy MLP (`3*C -> 64 -> 32`) -> Fusion head (`-> 48 -> 1`), **`~176K` trainable params**
        (`C=22`, strictly within `[80K, 250K]` for `C=18, 22, 32`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.registry import BaseEEGForecastingModel, ModelForwardOutput, register_model


def _deterministic_interp_1d_embed(embed_1_l_d: torch.Tensor, target_len: int) -> torch.Tensor:
    """Deterministically resample a `[1, L, D]` positional embedding to `[1, target_len, D]` via linear weights."""
    cur_len = int(embed_1_l_d.shape[1])
    if cur_len == target_len:
        return embed_1_l_d
    if target_len == 1:
        return embed_1_l_d.mean(dim=1, keepdim=True)
    coords = torch.linspace(0.0, float(cur_len - 1), steps=target_len, device=embed_1_l_d.device, dtype=torch.float32)
    idx0 = coords.floor().long().clamp(0, cur_len - 1)
    idx1 = (idx0 + 1).clamp(0, cur_len - 1)
    alpha = (coords - idx0.float()).to(dtype=embed_1_l_d.dtype).view(1, target_len, 1)
    v0 = embed_1_l_d[:, idx0, :]
    v1 = embed_1_l_d[:, idx1, :]
    return v0 * (1.0 - alpha) + v1 * alpha


@dataclass(frozen=True)
class LightweightEEGViTConfig:
    """Typed configuration for `LightweightEEGViTModel` (patient- and montage-agnostic)."""

    n_channels: int = 22
    n_bands: int = 1
    entropy_dim: int | None = None
    use_entropy: bool = True
    # Explicit physical sampling-rate & STFT resolution parameters (NEVER inferred from sample count T!)
    temporal_sfreq_hz: float = 256.0
    stft_freq_res_hz: float = 2.0
    stft_hop_s: float = 0.125
    stft_n_fft_256hz: int = 128
    stft_hop_256hz: int = 32
    stft_n_fft_128hz: int = 64
    stft_hop_128hz: int = 16
    stft_pad_mode: str = "reflect"
    spec_freq_bins: int = 36   # Physical 2.0..72.0 Hz at df=2.0 Hz (bins 1..36)
    spec_time_frames: int = 80 # Reference 10.0 s frames at dt=0.125 s (dynamic for other durations)
    spec_log_eps: float = 1e-6
    # Early-Conv Stem + 2D Patch Embedding (effective 6x8 patch over 36x80 -> 6x10 = 60 patches!)
    stem_c1: int = 24
    stem_c2: int = 32
    patch_kernel_after_stem: tuple[int, int] = (3, 4)
    base_freq_patches: int = 6
    base_time_patches: int = 10
    # Pre-LN ViT Encoder
    d_model: int = 64
    n_layers: int = 3
    n_heads: int = 4
    ffn_dim: int = 192
    dropout: float = 0.15
    # Readout & Optional Entropy Fusion
    temporal_proj_dim: int = 32
    entropy_hidden1: int = 64
    entropy_dropout: float = 0.3
    entropy_hidden2: int = 32
    fusion_hidden: int = 48
    fusion_dropout: float = 0.25
    bn_eps: float = 1e-3
    bn_momentum: float = 0.05

    @property
    def resolved_entropy_dim(self) -> int:
        return int(self.entropy_dim) if self.entropy_dim is not None else 3 * int(self.n_channels)

    def validate(self) -> None:
        if self.n_channels < 1 or self.n_bands < 1:
            raise ValueError(f"n_channels ({self.n_channels}) and n_bands ({self.n_bands}) must be >= 1.")
        if float(self.temporal_sfreq_hz) <= 0.0:
            raise ValueError(f"temporal_sfreq_hz must be > 0, got {self.temporal_sfreq_hz}")
        if float(self.stft_freq_res_hz) <= 0.0 or float(self.stft_hop_s) <= 0.0:
            raise ValueError(
                f"stft_freq_res_hz ({self.stft_freq_res_hz}) and stft_hop_s ({self.stft_hop_s}) must be > 0."
            )
        if self.resolved_entropy_dim < 1:
            raise ValueError(f"entropy_dim must be >= 1, got {self.resolved_entropy_dim}")
        if self.d_model < 4 or self.n_heads < 1 or (self.d_model % self.n_heads) != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.spec_freq_bins < 6 or self.spec_time_frames < 8:
            raise ValueError("spec_freq_bins must be >= 6 and spec_time_frames must be >= 8.")
        if self.stft_pad_mode not in ("reflect", "constant"):
            raise ValueError(f"stft_pad_mode must be 'reflect' or 'constant', got {self.stft_pad_mode!r}")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> LightweightEEGViTConfig:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs: dict[str, Any] = {}
        for k, v in cfg.items():
            if k not in allowed:
                continue
            if k == "patch_kernel_after_stem" and isinstance(v, (list, tuple)):
                kwargs[k] = (int(v[0]), int(v[1]))
            else:
                kwargs[k] = v
        inst = cls(**kwargs)
        inst.validate()
        return inst


@register_model("eeg_vit")
class LightweightEEGViTModel(BaseEEGForecastingModel):
    """Native-STFT 2D Spectro-Temporal Early-Conv EEG-ViT + optional Entropy MLP."""

    model_id: str = "eeg_vit"

    def __init__(self, config: LightweightEEGViTConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = LightweightEEGViTConfig.from_mapping(kwargs)
        else:
            config.validate()
        self.config = config
        self.use_entropy: bool = bool(config.use_entropy)
        ent_dim = config.resolved_entropy_dim

        # Registered Hann window buffers (non-trainable, moved automatically with .to(device)).
        self.register_buffer(
            "hann_window_256",
            torch.hann_window(config.stft_n_fft_256hz, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "hann_window_128",
            torch.hann_window(config.stft_n_fft_128hz, periodic=True, dtype=torch.float32),
            persistent=False,
        )

        # ── Spatial-Channel 2D Conv Stem (`[B, C, 36, 80]` -> `[B, 32, 18, 40]`) ──
        self.stem_conv1 = nn.Conv2d(config.n_channels, config.stem_c1, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn1 = nn.BatchNorm2d(config.stem_c1, eps=config.bn_eps, momentum=config.bn_momentum)
        self.stem_conv2 = nn.Conv2d(config.stem_c1, config.stem_c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem_bn2 = nn.BatchNorm2d(config.stem_c2, eps=config.bn_eps, momentum=config.bn_momentum)

        # ── 2D Spectro-Temporal Patch Embedding (`[B, 32, 18, 40]` -> `[B, 64, 6, 10]`) ──
        pf, pt = config.patch_kernel_after_stem
        self.patch_embed = nn.Conv2d(
            config.stem_c2,
            config.d_model,
            kernel_size=(pf, pt),
            stride=(pf, pt),
            bias=True,
        )

        # ── Factorized 2D Learnable Positional Embeddings + [CLS] + 3-Layer Pre-LN ViT ──
        self.freq_embed = nn.Parameter(torch.zeros(1, config.base_freq_patches, 1, config.d_model))
        self.time_embed = nn.Parameter(torch.zeros(1, 1, config.base_time_patches, config.d_model))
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
    def from_config(cls, cfg: Mapping[str, Any]) -> LightweightEEGViTModel:
        return cls(LightweightEEGViTConfig.from_mapping(cfg))

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.freq_embed, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for conv in (self.stem_conv1, self.stem_conv2, self.patch_embed):
            nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
        for bn in (self.stem_bn1, self.stem_bn2):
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

    def resolve_stft_geometry(
        self,
        t_len: int,
        *,
        sfreq_hz: float | None = None,
    ) -> dict[str, Any]:
        """Resolve exact STFT & patch geometry strictly from explicit `sfreq_hz` (never from `t_len`)."""
        eff_sfreq = float(sfreq_hz if sfreq_hz is not None else self.config.temporal_sfreq_hz)
        if not math.isfinite(eff_sfreq) or eff_sfreq <= 0.0:
            raise ValueError(f"sfreq_hz must be finite and > 0, got {eff_sfreq}")
        if int(t_len) < 8:
            raise ValueError(f"Input temporal length t_len must be >= 8, got {t_len}")

        n_fft = max(8, int(round(eff_sfreq / float(self.config.stft_freq_res_hz))))
        hop = max(1, int(round(eff_sfreq * float(self.config.stft_hop_s))))
        if int(t_len) < n_fft:
            # Guard for ultra-short synthetic smoke tensors while preserving deterministic STFT.
            n_fft = max(8, 1 << (int(t_len).bit_length() - 1))
            hop = max(2, n_fft // 4)

        target_f = int(self.config.spec_freq_bins)
        avail_f = max(1, n_fft // 2)  # Non-DC bins 1..(n_fft//2) up to Nyquist eff_sfreq/2
        valid_f = min(target_f, avail_f)
        padded_f = target_f - valid_f
        target_t = max(8, int(round(float(t_len) / float(hop))))

        f_s2 = math.ceil(target_f / 2)
        t_s2 = math.ceil(target_t / 2)
        pf, pt = self.config.patch_kernel_after_stem
        f_p = max(1, f_s2 // pf)
        t_p = max(1, t_s2 // pt)
        return {
            "sfreq_hz": eff_sfreq,
            "nyquist_hz": 0.5 * eff_sfreq,
            "n_fft": int(n_fft),
            "hop_length": int(hop),
            "freq_res_hz": float(eff_sfreq) / float(n_fft),
            "hop_s": float(hop) / float(eff_sfreq),
            "valid_freq_bins": int(valid_f),
            "padded_freq_bins": int(padded_f),
            "target_freq_bins": int(target_f),
            "target_time_frames": int(target_t),
            "max_represented_freq_hz": float(valid_f) * (float(eff_sfreq) / float(n_fft)),
            "freq_patches": int(f_p),
            "time_patches": int(t_p),
            "n_patches": int(f_p * t_p),
        }

    def _compute_native_spectrogram(
        self,
        x_temporal: torch.Tensor,
        *,
        sfreq_hz: float | None = None,
    ) -> torch.Tensor:
        """Compute native physical EEG log-power spectrogram `[B, C, F, T_frames]` in float32.

        Handles:
          - 3D `[B, C, T]` (e.g., R3 full-rate 256 Hz `[B, C, 2560]` or pure broadband 128 Hz `[B, C, 1280]`)
          - 4D `[B, 1, C, T]` (single-band)
          - 4D `[B, F, C, T]` (R1 controlled 128 Hz 5-band `[B, 5, C, 1280]`): forms an equal-variance
            band-superposition surrogate `sum(dim=1) / sqrt(F)` (NOT an exact physical broadband
            reconstruction because individual sub-bands in `X_multiband` are independently Z-scored).
        """
        if x_temporal.ndim == 4:
            bsz, nb, nc, t_len = x_temporal.shape
            if nc != self.config.n_channels:
                raise ValueError(
                    f"4D x_temporal channel count ({nc}) != configured n_channels ({self.config.n_channels})."
                )
            if nb == 1:
                x_bct = x_temporal.squeeze(1)
            else:
                # Equal-variance band-superposition surrogate across independently Z-scored sub-bands.
                x_bct = x_temporal.sum(dim=1) / math.sqrt(float(nb))
        elif x_temporal.ndim == 3:
            bsz, d1, d2 = x_temporal.shape
            if d1 == self.config.n_channels:
                x_bct = x_temporal
                t_len = d2
            elif d2 == self.config.n_channels:
                x_bct = x_temporal.transpose(1, 2).contiguous()
                t_len = d1
            else:
                raise ValueError(
                    f"3D x_temporal shape {tuple(x_temporal.shape)} does not match n_channels={self.config.n_channels}."
                )
        else:
            raise ValueError(
                f"LightweightEEGViTModel expects 3D [B, C, T] or 4D [B, F, C, T], got {x_temporal.ndim}D."
            )

        geom = self.resolve_stft_geometry(int(t_len), sfreq_hz=sfreq_hz)
        n_fft = int(geom["n_fft"])
        hop = int(geom["hop_length"])
        target_f = int(geom["target_freq_bins"])
        take_f = int(geom["valid_freq_bins"])
        target_t = int(geom["target_time_frames"])

        if n_fft == int(self.config.stft_n_fft_256hz):
            win_buf = self.hann_window_256
        elif n_fft == int(self.config.stft_n_fft_128hz):
            win_buf = self.hann_window_128
        else:
            win_buf = torch.hann_window(n_fft, periodic=True, device=x_bct.device, dtype=torch.float32)

        dev_type = x_bct.device.type if x_bct.device.type in {"cuda", "cpu"} else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x_flat = x_bct.float().reshape(bsz * self.config.n_channels, t_len)
            pad_mode = (
                "constant"
                if (x_flat.requires_grad and torch.are_deterministic_algorithms_enabled())
                else self.config.stft_pad_mode
            )
            stft_c = torch.stft(
                x_flat,
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=win_buf.to(device=x_flat.device, dtype=torch.float32),
                center=True,
                pad_mode=pad_mode,
                return_complex=True,
            )  # [B*C, n_fft//2 + 1, n_frames]
            power = stft_c.real.pow(2) + stft_c.imag.pow(2)
            log_spec = torch.log10(power + float(self.config.spec_log_eps))

            # Select physical non-DC passband bins 1..min(spec_freq_bins, n_fft//2) strictly <= Nyquist!
            spec_f = log_spec[:, 1 : 1 + take_f, :]

            # Align time frames deterministically to dynamic target_t = round(t_len / hop).
            cur_t = int(spec_f.shape[2])
            if cur_t > target_t:
                spec_f = spec_f[:, :, :target_t]
            elif cur_t < target_t:
                spec_f = F.pad(spec_f, (0, target_t - cur_t), mode="constant", value=0.0)

            # Per-window, per-channel standardization across valid frequency-time bins BEFORE zero-pad.
            mean = spec_f.mean(dim=(1, 2), keepdim=True)
            std = spec_f.std(dim=(1, 2), unbiased=False, keepdim=True)
            spec_norm = (spec_f - mean) / (std + 1e-6)

            if take_f < target_f:
                spec_norm = F.pad(spec_norm, (0, 0, 0, target_f - take_f), mode="constant", value=0.0)

            return spec_norm.reshape(bsz, self.config.n_channels, target_f, target_t)

    def forward(
        self,
        x_temporal: torch.Tensor,
        x_entropy: torch.Tensor | None = None,
        *,
        sfreq_hz: float | None = None,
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

        # Native EEG time-frequency spectrogram [B, C, 36, target_t]
        spec = self._compute_native_spectrogram(x_temporal, sfreq_hz=sfreq_hz).to(
            dtype=self.stem_conv1.weight.dtype
        )

        # Spatial-channel 2D conv stem + 2D patch embedding
        h = F.gelu(self.stem_bn1(self.stem_conv1(spec)))
        h = F.gelu(self.stem_bn2(self.stem_conv2(h)))
        patches = self.patch_embed(h)  # [B, d_model, F_p, T_p] (default [B, 64, 6, 10])
        bsz, d_model, f_p, t_p = patches.shape

        # Factorized 2D positional embedding (dynamically interpolated if grid differs)
        f_emb = _deterministic_interp_1d_embed(self.freq_embed.squeeze(2), f_p).unsqueeze(2)  # [1, F_p, 1, D]
        t_emb = _deterministic_interp_1d_embed(self.time_embed.squeeze(1), t_p).unsqueeze(1)  # [1, 1, T_p, D]
        pos_2d = (f_emb + t_emb).reshape(1, f_p * t_p, d_model)

        tokens = patches.permute(0, 2, 3, 1).reshape(bsz, f_p * t_p, d_model) + pos_2d
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = self.pos_drop(torch.cat((cls, tokens), dim=1))  # [B, 1 + 60, 64]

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
        time_steps: int | None = None,
        n_bands: int | None = None,
        n_channels: int | None = None,
        sfreq_hz: float | None = None,
    ) -> dict[str, Any]:
        nb = self.config.n_bands if n_bands is None else int(n_bands)
        nc = self.config.n_channels if n_channels is None else int(n_channels)
        eff_sfreq = float(sfreq_hz if sfreq_hz is not None else self.config.temporal_sfreq_hz)
        eff_steps = int(time_steps) if time_steps is not None else int(round(10.0 * eff_sfreq))
        geom = self.resolve_stft_geometry(eff_steps, sfreq_hz=eff_sfreq)
        f_bins = int(geom["target_freq_bins"])
        t_frames = int(geom["target_time_frames"])
        f_s2 = math.ceil(f_bins / 2)
        t_s2 = math.ceil(t_frames / 2)
        f_p = int(geom["freq_patches"])
        t_p = int(geom["time_patches"])
        n_patches = int(geom["n_patches"])

        layer_params = {
            "stem_2d_conv": (
                sum(p.numel() for p in self.stem_conv1.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.stem_bn1.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.stem_conv2.parameters() if p.requires_grad)
                + sum(p.numel() for p in self.stem_bn2.parameters() if p.requires_grad)
            ),
            "patch_embed_2d": sum(p.numel() for p in self.patch_embed.parameters() if p.requires_grad),
            "pos_and_cls_embeds": (
                self.freq_embed.numel() + self.time_embed.numel() + self.cls_token.numel()
            ),
            "vit_transformer": (
                sum(p.numel() for p in self.transformer.parameters() if p.requires_grad)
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
            "native_eeg_stft_frontend": True,
            "imagenet_pretrained": False,
            "temporal_sfreq_hz": eff_sfreq,
            "stft_geometry": geom,
            "input_shapes": {
                "temporal_r3_256hz": ["B", nc, eff_steps],
                "temporal_r1_128hz_multiband": ["B", nb, nc, 1280],
                "entropy_2d": ["B", self.config.resolved_entropy_dim] if self.use_entropy else None,
            },
            "shape_flow": {
                "stft_spectrogram": ["B", nc, f_bins, t_frames],
                "stem_conv1_out": ["B", self.config.stem_c1, f_bins, t_frames],
                "stem_conv2_out": ["B", self.config.stem_c2, f_s2, t_s2],
                "patch_grid": ["B", self.config.d_model, f_p, t_p],
                "vit_seq_in": ["B", n_patches + 1, self.config.d_model],
                "t_proj_out": ["B", self.config.temporal_proj_dim],
                "fusion_out": ["B", fusion_dim],
                "logits_and_urgency": ["B"],
            },
            "receptive_field": {
                "stft_frame_duration_s": round(float(geom["n_fft"]) / eff_sfreq, 4),
                "stft_hop_duration_s": round(float(geom["hop_length"]) / eff_sfreq, 4),
                "patch_freq_span_hz": 12.0,
                "patch_time_span_s": 1.0,
                "global_window_samples": eff_steps,
                "global_window_seconds": round(float(eff_steps) / eff_sfreq, 4),
                "aggregation_type": "2d_spectro_temporal_vit_global_self_attention",
            },
            "trainable_params_by_layer": layer_params,
            "trainable_params_pytorch": trainable_total,
            "complexity": {
                "n_freq_patches": int(f_p),
                "n_time_patches": int(t_p),
                "n_patches": int(n_patches),
                "n_tokens_total": int(n_patches + 1),
                "n_layers": int(self.config.n_layers),
                "n_heads": int(self.config.n_heads),
                "d_model": int(self.config.d_model),
                "attention_matrix_entries_per_head": int((n_patches + 1) ** 2),
            },
        }
