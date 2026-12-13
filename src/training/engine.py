"""Shared PyTorch TrainingEngine with v17 optimizer/LR parity, AMP safety, and exact resume (Tasks P03.09 & P03.10).

Design invariants:
  1. Model-agnostic via `BaseEEGForecastingModel` / `build_model_from_config` (`src.models`).
  2. Exact `pipeline_3e_v17` optimizer & LR schedule parity by default:
       - `torch.optim.Adam(lr=5e-4, betas=(0.9, 0.999), eps=1e-7, weight_decay=0.0)`
         (never silently swapped to `AdamW`).
       - Global gradient clipping `max_norm=1.0` applied AFTER `scaler.unscale_(optimizer)`.
       - Step-wise `CosineDecayLR` matching Keras `CosineDecay(lr_init, decay_steps, alpha=lr_min/lr_init)`
         advanced ONLY when `optimizer.step()` actually executes (never on skipped AMP overflow steps).
  3. Three explicit precision modes (`fp32`, `amp_fp16`, `amp_bf16`):
       - `AsymmetricFocalHuberLoss(from_logits=True)` always executes in `float32`.
       - Explicit NaN/Inf detection and `GradScaler` overflow tracking.
  4. Strict split-role isolation:
       - `RobustEntropyNormalizer`, augmentation (`aug_v1_xds_post_decimate`), and
         `EpochAwareDeterministicSampler` operate ONLY on `fit_train`.
       - `EarlyStopping` (`mode="min"`, `patience=8`) and `best_inner_val.pt` operate ONLY on
         `inner_validation`. `calibration` and `outer_test` are NEVER accessed by `TrainingEngine`.
  5. Durable mid-epoch and epoch-end checkpoint/resume via `GenerationCheckpointManager` (v2.1.0),
     preserving bit-exact trajectories across `persistent_workers=True` and `prefetch_factor >= 2`.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.optim.lr_scheduler import LRScheduler

from src.models import BaseEEGForecastingModel, ModelForwardOutput, build_model_from_config
from src.preprocessing.fingerprints import compute_training_fingerprint
from src.repro.seed import RNGDomain, SeedManager
from src.training.checkpoints import (
    CheckpointContractError,
    CheckpointIntegrityError,
    CheckpointMode,
    EarlyStoppingState,
    GenerationCheckpointManager,
    HardwareProvenance,
    TrainingCheckpointContract,
    checkpoint_sha256_sidecar_path,
    load_checkpoint_with_mode,
)
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.datasets import (
    AUGMENTATION_VERSION_V1_XDS,
    BranchMode,
    EEGWindowDataset,
    EpochAwareDeterministicSampler,
    RepresentationMode,
    RobustEntropyNormalizer,
    SharedRecordTensorCache,
    create_eeg_dataloader,
    resolve_augmentation_fn,
)
from src.training.identity import (
    TRAINING_IDENTITY_AXES,
    ArtifactIdentityContract,
    build_preprocessing_semantic_spec,
    build_training_identity_contract,
    compute_preprocessing_semantic_fingerprint,
)
from src.training.losses import (
    SUPPORTED_LOSS_NAMES,
    AsymmetricFocalHuberLoss,
    build_loss_from_config,
)
from src.training.split_reader import (
    CanonicalSplitFold,
    compute_fit_train_window_ids_sha256,
    fit_fold_entropy_normalizer,
)

PRECISION_MODES: frozenset[str] = frozenset({"fp32", "amp_fp16", "amp_bf16"})
OPTIMIZER_NAMES: frozenset[str] = frozenset({"adam", "adamw"})
EARLY_STOPPING_MONITORS: frozenset[str] = frozenset({"inner_validation_loss", "inner_validation_ap"})


def _binary_roc_auc_and_ap(
    y_true_cont: np.ndarray,
    y_score: np.ndarray,
    *,
    pos_threshold: float = 0.0,
) -> tuple[float | None, float | None]:
    """Compute exact tie-aware ROC-AUC and exact step-function Average Precision on `y > pos_threshold`."""
    y_bin = (np.asarray(y_true_cont, dtype=np.float64) > float(pos_threshold)).astype(np.int64)
    scores = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_bin == 1))
    n_neg = int(len(y_bin) - n_pos)
    if n_pos == 0 or n_neg == 0 or not np.all(np.isfinite(scores)):
        return None, None

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y_bin[order]
    distinct_mask = np.r_[np.where(np.diff(s_sorted) != 0.0)[0], len(s_sorted) - 1]
    tps = np.cumsum(y_sorted, dtype=np.float64)[distinct_mask]
    fps = (distinct_mask + 1).astype(np.float64) - tps

    tpr = np.r_[0.0, tps / float(n_pos)]
    fpr = np.r_[0.0, fps / float(n_neg)]
    roc_auc = float(np.trapezoid(tpr, fpr))

    rec = tps / float(n_pos)
    prec = tps / np.maximum(tps + fps, 1.0)
    rec_prev = np.r_[0.0, rec[:-1]]
    ap = float(np.sum((rec - rec_prev) * prec))
    return roc_auc, ap


class TrainingNumericalError(RuntimeError):
    """Raised on non-finite logits/loss/gradients or persistent AMP GradScaler overflow."""


def _sha256_canonical(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            fh.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _append_jsonl_line(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()


def _shutdown_dataloader_workers(loader: torch.utils.data.DataLoader[Any] | None) -> None:
    """Explicitly tear down persistent multiprocessing workers cleanly on early break or exit."""
    if loader is None:
        return
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()
        loader._iterator = None


def _get_optimizer_total_steps(optimizer: torch.optim.Optimizer) -> int:
    """Return total step count across optimizer param states to detect skipped GradScaler steps."""
    total = 0
    for state in optimizer.state.values():
        step_val = state.get("step")
        if step_val is None:
            continue
        if isinstance(step_val, torch.Tensor):
            total += int(step_val.item())
        else:
            total += int(step_val)
    return total


def _batch_tensor_sha256(tensor: torch.Tensor) -> str:
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


@torch.no_grad()
def _flatten_model_param_norm(model: torch.nn.Module) -> float:
    """Compute global parameter L2 norm with a single device-to-host synchronization."""
    params = [p.detach().float() for p in model.parameters()]
    if not params:
        return 0.0
    first_dev = params[0].device
    if all(p.device == first_dev for p in params) and hasattr(torch, "_foreach_norm"):
        norms = torch._foreach_norm(params, 2.0)
        return float(torch.linalg.vector_norm(torch.stack(norms).to(dtype=torch.float64)).item())
    norms = [torch.linalg.vector_norm(p).to(device=first_dev, dtype=torch.float64) for p in params]
    return float(torch.linalg.vector_norm(torch.stack(norms)).item())


class CosineDecayLR(LRScheduler):
    """Step-wise CosineDecay matching Keras `CosineDecay(lr_init, decay_steps, alpha=lr_min/lr_init)`.

    Pure-primitive `state_dict()` guaranteed compatible with `torch.load(..., weights_only=True)`.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        decay_steps: int,
        lr_min: float = 1e-5,
        last_epoch: int = -1,
    ) -> None:
        if int(decay_steps) < 1:
            raise ValueError(f"decay_steps must be >= 1, got {decay_steps}")
        if float(lr_min) < 0.0:
            raise ValueError(f"lr_min must be >= 0, got {lr_min}")
        self.decay_steps = int(decay_steps)
        self.lr_min = float(lr_min)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        step = max(0, int(self.last_epoch))
        progress = min(step, self.decay_steps) / float(self.decay_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        out: list[float] = []
        for base_lr in self.base_lrs:
            alpha = min(1.0, self.lr_min / max(float(base_lr), 1e-12))
            decayed = (1.0 - alpha) * cosine_decay + alpha
            out.append(float(base_lr) * decayed)
        return out


@dataclass(frozen=True)
class TrainingEngineConfig:
    """Explicit, serializable Phase 03–06 training configuration."""

    experiment_id: str = "phase03_cnn_bilstm_chb01"
    branch: str = "branch_a"
    model_cfg: dict[str, Any] = field(
        default_factory=lambda: {"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 22}
    )
    epochs: int = 20
    batch_size: int = 64
    eval_batch_size: int = 64
    sph_mode: str = "exclude"
    imbalance_policy: str = "epoch_resampled_2to1"
    neg_to_pos_ratio: float = 2.0
    augmentation_version: str | None = AUGMENTATION_VERSION_V1_XDS
    augmentation_positive_only: bool = True
    optimizer_name: str = "adam"
    lr_init: float = 5e-4
    lr_min: float = 1e-5
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-7
    weight_decay: float = 0.0
    clip_grad_norm: float = 1.0
    loss_name: str = "AsymmetricFocalHuberLoss"
    loss_delta: float = 0.5
    loss_gamma: float = 1.5
    loss_alpha_fn: float = 3.0
    loss_alpha_fp: float = 1.0
    loss_early_warning_boost: float = 0.75
    loss_sop_early_cap: float = 0.70
    loss_rank_weight: float = 0.25
    loss_rank_margin: float = 1.0
    loss_alpha_pos: float = 0.75
    early_stopping_monitor: str = "inner_validation_loss"
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 0.0
    precision_mode: str = "fp32"
    num_workers: int = 2
    prefetch_factor: int = 2
    persistent_workers: bool = True
    pin_memory: bool = True
    non_blocking_h2d: bool = False
    drop_last: bool = False
    keep_generations: int = 2
    keep_remote_generations: int = 2
    checkpoint_every_n_steps: int | None = None
    sync_every_n_epochs: int = 1
    sync_every_n_steps: int | None = None
    max_runtime_seconds: float | None = None
    deadline_safety_margin_s: float = 45.0
    max_consecutive_skipped_amp_steps: int = 16
    min_grad_scale: float = 1.0
    record_step_telemetry: bool = True
    preload_records_to_ram: bool = True
    temporal_array_name: str = "X_multiband"
    representation_mode: str = RepresentationMode.MULTIBAND_128HZ.value
    branch_mode: str = BranchMode.BRANCH_A_OFFLINE.value
    per_window_zscore_on_raw_256hz: bool = True
    on_the_fly_256hz_multiband: bool = False
    broadband_decimate_256_to_128hz: bool = False
    temporal_sfreq_hz: float | None = None
    use_entropy: bool = True
    entropy_iqr_clip: float | None = None
    filter_causality: str | None = None
    filter_family: str | None = None

    def resolved_loss_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "loss_name": str(self.loss_name),
            "delta": float(self.loss_delta),
            "gamma": float(self.loss_gamma),
            "alpha_fn": float(self.loss_alpha_fn),
            "alpha_fp": float(self.loss_alpha_fp),
            "from_logits": True,
        }
        if self.loss_name == "SOPFocusedPairwiseRankHuberLoss":
            cfg["early_warning_boost"] = float(self.loss_early_warning_boost)
            cfg["sop_early_cap"] = float(self.loss_sop_early_cap)
            cfg["rank_weight"] = float(self.loss_rank_weight)
            cfg["rank_margin"] = float(self.loss_rank_margin)
        elif self.loss_name == "BinaryFocalWithLogitsLoss":
            cfg["alpha_pos"] = float(self.loss_alpha_pos)
        return cfg

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch_size and eval_batch_size must be >= 1.")
        if self.precision_mode not in PRECISION_MODES:
            raise ValueError(
                f"Unknown precision_mode '{self.precision_mode}'. Allowed: {sorted(PRECISION_MODES)}"
            )
        if self.optimizer_name.lower() not in OPTIMIZER_NAMES:
            raise ValueError(
                f"Unknown optimizer_name '{self.optimizer_name}'. Allowed: {sorted(OPTIMIZER_NAMES)}"
            )
        if self.loss_name not in SUPPORTED_LOSS_NAMES:
            raise ValueError(
                f"Unknown loss_name '{self.loss_name}'. Allowed: {SUPPORTED_LOSS_NAMES}"
            )
        if self.early_stopping_monitor not in EARLY_STOPPING_MONITORS:
            raise ValueError(
                f"Unknown early_stopping_monitor '{self.early_stopping_monitor}'. "
                f"Allowed: {sorted(EARLY_STOPPING_MONITORS)}"
            )
        if self.lr_init <= 0.0 or self.lr_min < 0.0 or self.lr_min > self.lr_init:
            raise ValueError(f"Invalid LR bounds: lr_init={self.lr_init}, lr_min={self.lr_min}")
        if self.clip_grad_norm <= 0.0:
            raise ValueError(f"clip_grad_norm must be > 0, got {self.clip_grad_norm}")
        if self.early_stopping_patience < 1:
            raise ValueError(
                f"early_stopping_patience must be >= 1, got {self.early_stopping_patience}"
            )
        if self.keep_generations < 2:
            raise ValueError(f"keep_generations must be >= 2, got {self.keep_generations}")
        if self.keep_remote_generations < 2:
            raise ValueError(
                f"keep_remote_generations must be >= 2, got {self.keep_remote_generations}"
            )
        if self.sync_every_n_epochs < 1:
            raise ValueError(f"sync_every_n_epochs must be >= 1, got {self.sync_every_n_epochs}")
        if self.max_runtime_seconds is not None and self.max_runtime_seconds <= 0.0:
            raise ValueError(f"max_runtime_seconds must be > 0, got {self.max_runtime_seconds}")
        if self.deadline_safety_margin_s < 0.0:
            raise ValueError(
                f"deadline_safety_margin_s must be >= 0, got {self.deadline_safety_margin_s}"
            )
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["adam_betas"] = [float(self.adam_betas[0]), float(self.adam_betas[1])]
        return raw


def _build_optimizer(model: torch.nn.Module, cfg: TrainingEngineConfig) -> torch.optim.Optimizer:
    opt_key = cfg.optimizer_name.lower()
    if opt_key == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=float(cfg.lr_init),
            betas=(float(cfg.adam_betas[0]), float(cfg.adam_betas[1])),
            eps=float(cfg.adam_eps),
            weight_decay=float(cfg.weight_decay),
        )
    if opt_key == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg.lr_init),
            betas=(float(cfg.adam_betas[0]), float(cfg.adam_betas[1])),
            eps=float(cfg.adam_eps),
            weight_decay=float(cfg.weight_decay),
        )
    raise ValueError(f"Unsupported optimizer_name: {cfg.optimizer_name!r}")


def _resolve_amp_context(
    device: torch.device,
    precision_mode: str,
) -> tuple[Any, torch.amp.GradScaler | None]:
    """Return `(autocast_ctx_factory, grad_scaler)` for the requested precision mode."""
    if precision_mode == "fp32":
        return (lambda: nullcontext()), None
    if precision_mode == "amp_fp16":
        if device.type != "cuda":
            raise ValueError(
                "precision_mode='amp_fp16' requires a CUDA device for FP16 autocast + GradScaler."
            )
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        return (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)), scaler
    if precision_mode == "amp_bf16":
        if device.type == "cuda":
            if not torch.cuda.is_bf16_supported():
                raise ValueError("Current CUDA device does not support BF16 autocast (amp_bf16).")
            return (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)), None
        return (lambda: torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True)), None
    raise ValueError(f"Unsupported precision_mode: {precision_mode!r}")


class TrainingEngine:
    """Shared deterministic PyTorch training engine for Phase 03–06 EEG seizure forecasting."""

    def __init__(
        self,
        *,
        config: TrainingEngineConfig,
        fold: CanonicalSplitFold,
        temporal_layer_dir: Path | str,
        entropy_layer_dir: Path | str | None = None,
        output_dir: Path | str,
        seed_manager: SeedManager,
        device: str | torch.device = "cpu",
        normalizer: RobustEntropyNormalizer | None = None,
        current_hardware_provenance: HardwareProvenance | Mapping[str, Any] | None = None,
        durable_sync_manager: DurableCloudSyncManager | None = None,
        durable_sync_dir: Path | str | None = None,
        shared_record_cache: SharedRecordTensorCache | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.fold = fold
        self.effective_use_entropy: bool = bool(config.model_cfg.get("use_entropy", config.use_entropy))
        self.temporal_layer_dir = Path(temporal_layer_dir)
        self.entropy_layer_dir: Path | None = None if entropy_layer_dir is None else Path(entropy_layer_dir)
        self.output_dir = Path(output_dir)
        self.seed_manager = seed_manager
        self.device = torch.device(device)
        self.shared_record_cache: SharedRecordTensorCache | None = shared_record_cache
        self._effective_record_cache: SharedRecordTensorCache | None = (
            shared_record_cache
            if shared_record_cache is not None
            else (SharedRecordTensorCache() if config.preload_records_to_ram else None)
        )

        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.telemetry_dir = self.output_dir / "telemetry"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)

        self.ckpt_manager = GenerationCheckpointManager(
            self.checkpoints_dir,
            keep_generations=config.keep_generations,
        )
        if durable_sync_manager is not None:
            self.durable_sync: DurableCloudSyncManager | None = durable_sync_manager
        elif durable_sync_dir is not None:
            self.durable_sync = DurableCloudSyncManager(
                durable_sync_dir=durable_sync_dir,
                keep_remote_generations=config.keep_remote_generations,
            )
        else:
            self.durable_sync = None

        # True zero-entropy bypass when effective_use_entropy == False:
        #   - ZERO Layer-3 SE/SPE/PE .npy reads, ZERO normalizer fitting,
        #   - Bit-exact canonical fit_train window_ids SHA-256 preserved in memory!
        self.entropy_normalizer_fitted: bool = False
        self.entropy_cache_bytes_read: int = 0
        self.entropy_h2d_tensors_transferred: int = 0
        if not self.effective_use_entropy:
            self.normalizer: RobustEntropyNormalizer | None = None
            norm_sha, norm_n = compute_fit_train_window_ids_sha256(
                self.fold,
                sph_mode=self.config.sph_mode,
            )
            self.normalizer_fitted_window_ids_sha256: str = norm_sha
            self.normalizer_n_windows: int = norm_n
        elif normalizer is None:
            if self.entropy_layer_dir is None:
                raise ValueError(
                    "entropy_layer_dir must be provided when use_entropy=True and normalizer is None."
                )
            self.normalizer = fit_fold_entropy_normalizer(
                self.fold,
                self.entropy_layer_dir,
                sph_mode=self.config.sph_mode,
                iqr_clip=self.config.entropy_iqr_clip,
            )
            self.entropy_normalizer_fitted = True
            self.normalizer_fitted_window_ids_sha256 = self.normalizer.fitted_window_ids_sha256_
            self.normalizer_n_windows = self.normalizer.fitted_n_samples_
        else:
            self.normalizer = normalizer
            self.entropy_normalizer_fitted = True
            self.normalizer_fitted_window_ids_sha256 = self.normalizer.fitted_window_ids_sha256_
            self.normalizer_n_windows = self.normalizer.fitted_n_samples_

        self.hardware_provenance: HardwareProvenance = (
            current_hardware_provenance
            if isinstance(current_hardware_provenance, HardwareProvenance)
            else (
                HardwareProvenance.from_dict(current_hardware_provenance)
                if current_hardware_provenance is not None
                else HardwareProvenance.capture_current(
                    self.device,
                    precision_mode=self.config.precision_mode,
                )
            )
        )

        self.train_seed: int = int(
            seed_manager.config.train_seed
            if seed_manager.config.train_seed is not None
            else seed_manager.config.master_seed
        )

        # Compute canonical config fingerprint binding representation, protocol, split, model, seed, opt & loss.
        effective_use_entropy = self.effective_use_entropy
        feat_repr_payload: dict[str, Any] = {
            "branch_mode": config.branch_mode,
            "representation_mode": config.representation_mode,
            "temporal_array_name": config.temporal_array_name,
            "normalizer_sha256": self.normalizer_fitted_window_ids_sha256,
        }
        if (
            config.representation_mode in (RepresentationMode.RAW_256HZ.value, RepresentationMode.MULTIBAND_256HZ.value)
            or not config.per_window_zscore_on_raw_256hz
            or config.on_the_fly_256hz_multiband
            or config.broadband_decimate_256_to_128hz
            or not effective_use_entropy
            or config.entropy_iqr_clip is not None
        ):
            feat_repr_payload["per_window_zscore_on_raw_256hz"] = bool(config.per_window_zscore_on_raw_256hz)
            feat_repr_payload["on_the_fly_256hz_multiband"] = bool(config.on_the_fly_256hz_multiband)
            feat_repr_payload["use_entropy"] = effective_use_entropy
        if config.broadband_decimate_256_to_128hz:
            feat_repr_payload["broadband_decimate_256_to_128hz"] = True
        if config.entropy_iqr_clip is not None:
            feat_repr_payload["entropy_iqr_clip"] = float(config.entropy_iqr_clip)
        if config.temporal_sfreq_hz is not None:
            feat_repr_payload["temporal_sfreq_hz"] = float(config.temporal_sfreq_hz)

        opt_cfg_payload: dict[str, Any] = {
            "optimizer_name": config.optimizer_name,
            "lr_init": config.lr_init,
            "lr_min": config.lr_min,
            "adam_betas": list(config.adam_betas),
            "adam_eps": config.adam_eps,
            "weight_decay": config.weight_decay,
            "clip_grad_norm": config.clip_grad_norm,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "imbalance_policy": config.imbalance_policy,
            "neg_to_pos_ratio": config.neg_to_pos_ratio,
            "augmentation_version": config.augmentation_version,
            "augmentation_positive_only": config.augmentation_positive_only,
            "precision_mode": config.precision_mode,
            "model_cfg": config.model_cfg,
        }
        if config.early_stopping_monitor != "inner_validation_loss":
            opt_cfg_payload["early_stopping_monitor"] = config.early_stopping_monitor

        self.config_fingerprint = compute_training_fingerprint(
            feature_representation_fingerprint=_sha256_canonical(feat_repr_payload),
            labeling_protocol_fingerprint=_sha256_canonical(
                {
                    "protocol_id": fold.protocol_id,
                    "preictal_horizon_s": fold.preictal_horizon_s,
                    "sph_s": fold.sph_s,
                    "post_ictal_s": fold.post_ictal_s,
                    "label_smooth": fold.label_smooth,
                    "sph_mode": config.sph_mode,
                }
            ),
            split_fingerprint=fold.split_fingerprint,
            model_name=str(config.model_cfg.get("model_id", "unknown")),
            train_seed=self.train_seed,
            optimizer_config=opt_cfg_payload,
            loss_config=config.resolved_loss_config(),
        )
        self.split_seed: int = int(
            seed_manager.config.split_seed
            if seed_manager.config.split_seed is not None
            else fold.split_seed
        )
        # Fold-invariant cryptographic preprocessing semantic contract (Phase 05.1+)
        self.preprocessing_semantic_spec: dict[str, Any] = build_preprocessing_semantic_spec(
            branch_mode=config.branch_mode,
            filter_causality=config.filter_causality,
            filter_family=config.filter_family,
            temporal_sfreq_hz=config.temporal_sfreq_hz,
            representation_mode=config.representation_mode,
            temporal_array_name=config.temporal_array_name,
            n_bands=int(config.model_cfg.get("n_bands", 5)),
            per_window_zscore_on_raw_256hz=config.per_window_zscore_on_raw_256hz,
            on_the_fly_256hz_multiband=config.on_the_fly_256hz_multiband,
            broadband_decimate_256_to_128hz=config.broadband_decimate_256_to_128hz,
            use_entropy=effective_use_entropy,
            entropy_iqr_clip=config.entropy_iqr_clip,
        )
        self.preprocessing_semantic_fingerprint: str = compute_preprocessing_semantic_fingerprint(
            self.preprocessing_semantic_spec
        )
        self.artifact_identity: ArtifactIdentityContract = build_training_identity_contract(
            fold=self.fold,
            config=self.config,
            temporal_layer_dir=self.temporal_layer_dir,
            entropy_layer_dir=self.entropy_layer_dir if effective_use_entropy else None,
            train_seed=self.train_seed,
            split_seed=self.split_seed,
            config_fingerprint=self.config_fingerprint,
        )

    def _seed_model_init(self) -> None:
        cpu_seed = self.seed_manager.seed_int63(
            RNGDomain.MODEL_INIT,
            patient_id=self.fold.patient_id,
            fold_id=self.fold.fold_id,
            component_id="torch_cpu",
        )
        torch.manual_seed(cpu_seed)
        if torch.cuda.is_available():
            cuda_seed = self.seed_manager.seed_int63(
                RNGDomain.MODEL_INIT,
                patient_id=self.fold.patient_id,
                fold_id=self.fold.fold_id,
                component_id="torch_cuda",
            )
            torch.cuda.manual_seed_all(cuda_seed)

    def _seed_training_loop_rng(self) -> None:
        cpu_seed = self.seed_manager.seed_int63(
            RNGDomain.DROPOUT,
            patient_id=self.fold.patient_id,
            fold_id=self.fold.fold_id,
            component_id="torch_cpu",
        )
        torch.manual_seed(cpu_seed)
        if torch.cuda.is_available():
            cuda_seed = self.seed_manager.seed_int63(
                RNGDomain.DROPOUT,
                patient_id=self.fold.patient_id,
                fold_id=self.fold.fold_id,
                component_id="torch_cuda",
            )
            torch.cuda.manual_seed_all(cuda_seed)
        random.seed(
            self.seed_manager.seed_int32(
                RNGDomain.PYTHON_STDLIB,
                patient_id=self.fold.patient_id,
                fold_id=self.fold.fold_id,
                component_id="training_loop",
            )
        )
        np.random.seed(
            self.seed_manager.seed_int32(
                RNGDomain.NUMPY_LEGACY,
                patient_id=self.fold.patient_id,
                fold_id=self.fold.fold_id,
                component_id="training_loop",
            )
        )

    def _build_datasets_and_sampler(
        self,
    ) -> tuple[EEGWindowDataset, EpochAwareDeterministicSampler, EEGWindowDataset]:
        train_samples = self.fold.samples_for_role("fit_train", sph_mode=self.config.sph_mode)
        val_samples = self.fold.samples_for_role("inner_validation", sph_mode=self.config.sph_mode)
        if not train_samples:
            raise ValueError(f"Fold {self.fold.fold_id} has zero fit_train samples after sph_mode='{self.config.sph_mode}'.")
        if not val_samples:
            raise ValueError(
                f"Fold {self.fold.fold_id} has zero inner_validation samples after sph_mode='{self.config.sph_mode}'."
            )

        effective_use_entropy = self.effective_use_entropy
        effective_entropy_dir = self.entropy_layer_dir if effective_use_entropy else None
        aug_fn = resolve_augmentation_fn(self.config.augmentation_version)
        train_ds = EEGWindowDataset(
            train_samples,
            temporal_layer_dir=self.temporal_layer_dir,
            branch_mode=BranchMode(self.config.branch_mode),
            representation_mode=RepresentationMode(self.config.representation_mode),
            temporal_array_name=self.config.temporal_array_name,
            entropy_layer_dir=effective_entropy_dir,
            entropy_normalizer=self.normalizer,
            seed_manager=self.seed_manager,
            fold_id=self.fold.fold_id,
            epoch=0,
            augment_fn=aug_fn,
            augment_positive_only=self.config.augmentation_positive_only,
            split_role="fit_train",
            per_window_zscore_on_raw_256hz=self.config.per_window_zscore_on_raw_256hz,
            on_the_fly_256hz_multiband=self.config.on_the_fly_256hz_multiband,
            broadband_decimate_256_to_128hz=self.config.broadband_decimate_256_to_128hz,
            use_entropy=effective_use_entropy,
            shared_cache=self._effective_record_cache,
            preload_to_ram=self.config.preload_records_to_ram,
        )
        train_sampler = EpochAwareDeterministicSampler(
            train_samples,
            batch_size=self.config.batch_size,
            seed_manager=self.seed_manager,
            patient_id=self.fold.patient_id,
            fold_id=self.fold.fold_id,
            imbalance_policy=self.config.imbalance_policy,
            neg_to_pos_ratio=self.config.neg_to_pos_ratio,
            drop_last=self.config.drop_last,
            epoch=0,
            start_batch_offset=0,
        )
        val_ds = EEGWindowDataset(
            val_samples,
            temporal_layer_dir=self.temporal_layer_dir,
            branch_mode=BranchMode(self.config.branch_mode),
            representation_mode=RepresentationMode(self.config.representation_mode),
            temporal_array_name=self.config.temporal_array_name,
            entropy_layer_dir=effective_entropy_dir,
            entropy_normalizer=self.normalizer,
            seed_manager=self.seed_manager,
            fold_id=self.fold.fold_id,
            epoch=0,
            augment_fn=None,
            split_role="inner_validation",
            per_window_zscore_on_raw_256hz=self.config.per_window_zscore_on_raw_256hz,
            on_the_fly_256hz_multiband=self.config.on_the_fly_256hz_multiband,
            broadband_decimate_256_to_128hz=self.config.broadband_decimate_256_to_128hz,
            use_entropy=effective_use_entropy,
            shared_cache=self._effective_record_cache,
            preload_to_ram=self.config.preload_records_to_ram,
        )
        return train_ds, train_sampler, val_ds

    @torch.inference_mode()
    def _evaluate_inner_validation(
        self,
        *,
        model: BaseEEGForecastingModel,
        val_loader: torch.utils.data.DataLoader[Any],
        criterion: torch.nn.Module,
        autocast_factory: Any,
    ) -> dict[str, Any]:
        """Compute exact sample-weighted inner_validation loss, regression & ranking diagnostics (ROC-AUC, AP)."""
        model.eval()
        loss_sum = 0.0
        mae_sum = 0.0
        mse_sum = 0.0
        n_total = 0
        n_batches = 0
        y_true_chunks: list[np.ndarray] = []
        pred_chunks: list[np.ndarray] = []

        for batch in val_loader:
            roles = set(batch["split_role"])
            if roles != {"inner_validation"}:
                raise RuntimeError(
                    f"Split isolation violation during validation: expected only inner_validation, got {sorted(roles)}."
                )
            x_temp = batch["inputs"]["temporal"].to(
                self.device,
                dtype=torch.float32,
                non_blocking=self.config.non_blocking_h2d,
            )
            if self.effective_use_entropy and "entropy" in batch["inputs"]:
                x_ent: torch.Tensor | None = batch["inputs"]["entropy"].to(
                    self.device,
                    dtype=torch.float32,
                    non_blocking=self.config.non_blocking_h2d,
                )
                self.entropy_h2d_tensors_transferred += 1
            else:
                x_ent = None
            y_true = batch["target"].to(
                self.device,
                dtype=torch.float32,
                non_blocking=self.config.non_blocking_h2d,
            )
            bs = int(y_true.shape[0])
            with autocast_factory():
                out: ModelForwardOutput = model(x_temp, x_ent)
                if not torch.isfinite(out.logits).all():
                    raise TrainingNumericalError("Non-finite logits detected during inner_validation.")
                loss_t = criterion(out.logits, y_true)
            if not torch.isfinite(loss_t).all():
                raise TrainingNumericalError("Non-finite loss detected during inner_validation.")

            pred_p = out.urgency.float()
            err = y_true.float() - pred_p
            loss_sum += float(loss_t.item()) * bs
            mae_sum += float(err.abs().sum().item())
            mse_sum += float(err.pow(2).sum().item())
            y_true_chunks.append(y_true.detach().cpu().float().numpy())
            pred_chunks.append(pred_p.detach().cpu().float().numpy())
            n_total += bs
            n_batches += 1

        if n_total == 0:
            raise RuntimeError("inner_validation DataLoader yielded 0 samples.")

        y_all = np.concatenate(y_true_chunks, axis=0)
        p_all = np.concatenate(pred_chunks, axis=0)
        val_roc_auc, val_ap = _binary_roc_auc_and_ap(y_all, p_all)

        return {
            "val_loss": loss_sum / float(n_total),
            "val_mae": mae_sum / float(n_total),
            "val_mse": mse_sum / float(n_total),
            "val_roc_auc": val_roc_auc,
            "val_ap": val_ap,
            "val_samples": n_total,
            "val_batches": n_batches,
        }

    def run(
        self,
        *,
        resume: bool = False,
        resume_mode: CheckpointMode | str = CheckpointMode.EXACT_DETERMINISTIC_RESUME,
        resume_checkpoint_path: Path | str | None = None,
        stop_after_global_step: int | None = None,
        stop_after_epoch: int | None = None,
        grad_scaler_override: Any | None = None,
    ) -> dict[str, Any]:
        """Execute deterministic multi-epoch training with durable checkpointing & optional resume."""
        started_utc = datetime.now(timezone.utc).isoformat()
        t_run_start = time.perf_counter()
        t_mono_start = time.monotonic()

        train_ds, train_sampler, val_ds = self._build_datasets_and_sampler()

        # Instantiate model deterministically under MODEL_INIT domain.
        self._seed_model_init()
        model = build_model_from_config(self.config.model_cfg).to(self.device)
        optimizer = _build_optimizer(model, self.config)

        steps_per_epoch = train_sampler.total_batches_in_epoch(0)
        total_decay_steps = max(1, steps_per_epoch * int(self.config.epochs))
        scheduler = CosineDecayLR(
            optimizer,
            decay_steps=total_decay_steps,
            lr_min=float(self.config.lr_min),
        )
        criterion = build_loss_from_config(self.config.resolved_loss_config())
        autocast_factory, grad_scaler = _resolve_amp_context(self.device, self.config.precision_mode)
        if grad_scaler_override is not None:
            grad_scaler = grad_scaler_override

        # Training state variables.
        start_epoch = 0
        start_batch_offset = 0
        global_step = 0
        final_last_completed_batch_idx = -1
        monitor_is_max = self.config.early_stopping_monitor == "inner_validation_ap"
        es_state = EarlyStoppingState(
            best_metric=float("-inf") if monitor_is_max else float("inf"),
            best_epoch=-1,
            bad_epochs=0,
            stopped=False,
            mode="max" if monitor_is_max else "min",
        )
        training_history: list[dict[str, Any]] = []
        in_progress_accum: dict[str, Any] | None = None
        resume_report: dict[str, Any] = {"resumed": False}
        durable_restore_report: dict[str, Any] | None = None
        consecutive_skipped_amp_steps = 0

        if resume:
            ckpt_to_load: Path | None = (
                Path(resume_checkpoint_path) if resume_checkpoint_path is not None else None
            )
            fallback_info: dict[str, Any] = {}
            if ckpt_to_load is None:
                resolved = None
                try:
                    resolved = self.ckpt_manager.resolve_latest_valid_checkpoint()
                except CheckpointIntegrityError:
                    resolved = None

                # Auto-restore from durable remote mirror/Drive when local checkpoints are missing or corrupt.
                if resolved is None and self.durable_sync is not None:
                    durable_restore_report = self.durable_sync.restore_training_checkpoints(
                        self.checkpoints_dir
                    )
                    if durable_restore_report.get("restored"):
                        resolved = self.ckpt_manager.resolve_latest_valid_checkpoint()

                if resolved is not None:
                    ckpt_to_load = Path(resolved["path"])
                    fallback_info = {
                        "resolved_generation_id": resolved["generation_id"],
                        "fell_back_from_corrupt": resolved["fell_back_from_corrupt"],
                        "corrupt_candidates": resolved["corrupt_candidates"],
                    }

            if ckpt_to_load is not None:
                mode_enum = (
                    resume_mode
                    if isinstance(resume_mode, CheckpointMode)
                    else CheckpointMode(str(resume_mode))
                )
                restore_meta = load_checkpoint_with_mode(
                    ckpt_to_load,
                    mode=mode_enum,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    grad_scaler=grad_scaler,
                    sampler=train_sampler,
                    expected_config_fingerprint=self.config_fingerprint,
                    expected_dataset_fingerprint=self.fold.dataset_fingerprint,
                    expected_split_fingerprint=self.fold.split_fingerprint,
                    expected_fold_id=self.fold.fold_id,
                    map_location=self.device,
                    require_sampler_state=True,
                    current_hardware_provenance=self.hardware_provenance,
                    precision_mode=self.config.precision_mode,
                )
                extra_meta = dict(restore_meta.get("extra_metadata") or {})
                ckpt_identity_raw = extra_meta.get("artifact_identity")
                if isinstance(ckpt_identity_raw, Mapping):
                    ckpt_identity = ArtifactIdentityContract.from_dict(ckpt_identity_raw)
                    self.artifact_identity.assert_matches(
                        ckpt_identity,
                        context=f"resume checkpoint '{ckpt_to_load.name}'",
                        axes=TRAINING_IDENTITY_AXES,
                        check_provenance=True,
                    )

                if restore_meta.get("normalizer_state"):
                    self.normalizer = RobustEntropyNormalizer.from_dict(restore_meta["normalizer_state"])
                    train_ds.entropy_normalizer = self.normalizer
                    val_ds.entropy_normalizer = self.normalizer

                global_step = int(restore_meta["global_step"])
                es_state = EarlyStoppingState.from_dict(restore_meta.get("early_stopping_state"))
                training_history = list(restore_meta.get("training_history") or [])
                last_batch_idx = int(restore_meta.get("last_completed_batch_idx", -1))
                final_last_completed_batch_idx = last_batch_idx

                if last_batch_idx >= 0:
                    # Resuming mid-epoch!
                    start_epoch = int(restore_meta["epoch"])
                    start_batch_offset = last_batch_idx + 1
                    in_progress_accum = dict(extra_meta.get("in_progress_epoch_accum") or {})
                else:
                    # Resuming at epoch boundary after completed epoch.
                    start_epoch = int(restore_meta["epoch"]) + 1
                    start_batch_offset = 0
                    in_progress_accum = None

                consecutive_skipped_amp_steps = int(
                    extra_meta.get("consecutive_skipped_amp_steps", 0)
                )
                resume_report = {
                    "resumed": True,
                    "checkpoint_path": str(ckpt_to_load),
                    "mode": mode_enum.value,
                    "resumed_start_epoch": start_epoch,
                    "resumed_start_batch_offset": start_batch_offset,
                    "resumed_global_step": global_step,
                    "rng_restored": bool(restore_meta.get("rng_restored", False)),
                    "hardware_transition": restore_meta.get("hardware_transition"),
                    "durable_restore_report": durable_restore_report,
                    **fallback_info,
                }
            else:
                self._seed_training_loop_rng()
        else:
            self._seed_training_loop_rng()

        eff_train_workers = 0 if train_ds.all_records_ram_resident else int(self.config.num_workers)
        eff_val_workers = (
            0
            if (val_ds.all_records_ram_resident or (self.device.type == "cpu" and len(val_ds) <= 256))
            else int(self.config.num_workers)
        )
        pin_mem = bool(self.config.pin_memory and self.device.type == "cuda")
        use_persistent = bool(self.config.persistent_workers and eff_train_workers > 0)
        train_prefetch = int(self.config.prefetch_factor) if eff_train_workers > 0 else None
        val_prefetch = int(self.config.prefetch_factor) if eff_val_workers > 0 else None

        train_loader = create_eeg_dataloader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=eff_train_workers,
            pin_memory=pin_mem,
            prefetch_factor=train_prefetch,
            persistent_workers=use_persistent,
            seed_manager=self.seed_manager,
            patient_id=self.fold.patient_id,
            fold_id=self.fold.fold_id,
            epoch=start_epoch,
        )
        val_loader = create_eeg_dataloader(
            val_ds,
            batch_size=self.config.eval_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=eff_val_workers,
            pin_memory=pin_mem,
            prefetch_factor=val_prefetch,
            persistent_workers=False,
            seed_manager=self.seed_manager,
            patient_id=self.fold.patient_id,
            fold_id=self.fold.fold_id,
            epoch=0,
        )

        step_telemetry_path = self.telemetry_dir / "step_telemetry.jsonl"
        step_telemetry_records: list[dict[str, Any]] = []
        interrupted_early = False
        interrupt_reason: str | None = None
        interruption_class: str | None = None
        last_gen_info: dict[str, Any] | None = None
        best_ckpt_info: dict[str, Any] | None = None
        ewma_epoch_s: float | None = None
        durable_sync_events_count = 0

        def _sync_generation_if_configured(gen_info: Mapping[str, Any]) -> None:
            nonlocal durable_sync_events_count
            if self.durable_sync is None:
                return
            p_ckpt = Path(gen_info["path"])
            self.durable_sync.sync_training_generation(
                checkpoint_path=p_ckpt,
                sidecar_path=checkpoint_sha256_sidecar_path(p_ckpt),
                latest_manifest_path=Path(gen_info["manifest_path"]),
                generation_id=int(gen_info["generation_id"]),
                kept_generation_ids=list(gen_info.get("kept_generation_ids", [])),
            )
            durable_sync_events_count += 1

        def _sync_best_if_configured(best_info: Mapping[str, Any]) -> None:
            nonlocal durable_sync_events_count
            if self.durable_sync is None:
                return
            p_best = Path(best_info["path"])
            self.durable_sync.sync_best_inner_val(
                best_checkpoint_path=p_best,
                best_sidecar_path=checkpoint_sha256_sidecar_path(p_best),
                best_manifest_path=Path(best_info["manifest_path"]),
            )
            durable_sync_events_count += 1

        def _remaining_budget_s() -> float | None:
            if self.config.max_runtime_seconds is None:
                return None
            return float(self.config.max_runtime_seconds) - (time.monotonic() - t_mono_start)

        try:
            for epoch in range(start_epoch, int(self.config.epochs)):
                if es_state.stopped:
                    break

                offset_for_epoch = start_batch_offset if epoch == start_epoch else 0
                train_sampler.set_epoch(epoch, start_batch_offset=offset_for_epoch)
                total_batches_epoch = train_sampler.total_batches_in_epoch(epoch)
                schedule_hash = train_sampler.schedule_sha256(epoch)

                if epoch == start_epoch and in_progress_accum:
                    epoch_loss_sum = float(in_progress_accum.get("loss_sum", 0.0))
                    epoch_sample_count = int(in_progress_accum.get("sample_count", 0))
                    epoch_opt_steps = int(in_progress_accum.get("opt_steps", 0))
                    epoch_skipped_steps = int(in_progress_accum.get("skipped_steps", 0))
                    epoch_batch_count = int(in_progress_accum.get("batch_count", 0))
                else:
                    epoch_loss_sum = 0.0
                    epoch_sample_count = 0
                    epoch_opt_steps = 0
                    epoch_skipped_steps = 0
                    epoch_batch_count = 0

                t_ep0 = time.perf_counter()
                model.train()

                for batch in train_loader:
                    roles = set(batch["split_role"])
                    if roles != {"fit_train"}:
                        raise RuntimeError(
                            f"Split isolation violation during training: expected only fit_train, got {sorted(roles)}."
                        )

                    batch_idx = int(batch["sampler_batch_idx"][0].item())
                    batch_epoch = int(batch["sampler_epoch"][0].item())
                    if batch_epoch != epoch:
                        raise RuntimeError(
                            f"Epoch stale-worker violation: batch reports epoch={batch_epoch}, expected {epoch}."
                        )

                    x_temp = batch["inputs"]["temporal"].to(
                        self.device,
                        dtype=torch.float32,
                        non_blocking=self.config.non_blocking_h2d,
                    )
                    if self.effective_use_entropy and "entropy" in batch["inputs"]:
                        x_ent: torch.Tensor | None = batch["inputs"]["entropy"].to(
                            self.device,
                            dtype=torch.float32,
                            non_blocking=self.config.non_blocking_h2d,
                        )
                        self.entropy_h2d_tensors_transferred += 1
                    else:
                        x_ent = None
                    y_true = batch["target"].to(
                        self.device,
                        dtype=torch.float32,
                        non_blocking=self.config.non_blocking_h2d,
                    )
                    bs = int(y_true.shape[0])

                    lr_before = float(optimizer.param_groups[0]["lr"])
                    optimizer.zero_grad(set_to_none=True)

                    with autocast_factory():
                        out: ModelForwardOutput = model(x_temp, x_ent)
                        logits_finite = bool(torch.isfinite(out.logits).all().item())
                        if not logits_finite:
                            if grad_scaler is None:
                                raise TrainingNumericalError(
                                    f"Non-finite logits at epoch={epoch}, batch_idx={batch_idx}, global_step={global_step}."
                                )
                            loss_t = out.logits.float().sum()
                        else:
                            loss_t = criterion(out.logits, y_true)

                    loss_val = float(loss_t.detach().float().item())
                    loss_finite = math.isfinite(loss_val)

                    if grad_scaler is not None:
                        scale_before = float(grad_scaler.get_scale())
                        opt_steps_before = _get_optimizer_total_steps(optimizer)
                        grad_scaler.scale(loss_t).backward()
                        grad_scaler.unscale_(optimizer)
                        grad_norm_t = torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=float(self.config.clip_grad_norm),
                        )
                        grad_norm_val = float(grad_norm_t.detach().float().item())
                        grad_scaler.step(optimizer)
                        grad_scaler.update()
                        scale_after = float(grad_scaler.get_scale())
                        opt_steps_after = _get_optimizer_total_steps(optimizer)
                        optimizer_stepped = (opt_steps_after > opt_steps_before) and not (
                            scale_after < scale_before
                        )
                        if optimizer_stepped:
                            scheduler.step()
                            consecutive_skipped_amp_steps = 0
                        else:
                            epoch_skipped_steps += 1
                            consecutive_skipped_amp_steps += 1
                            if (
                                scale_after < float(self.config.min_grad_scale)
                                or consecutive_skipped_amp_steps
                                >= int(self.config.max_consecutive_skipped_amp_steps)
                            ):
                                raise TrainingNumericalError(
                                    f"AMP GradScaler overflow persisted: consecutive_skipped={consecutive_skipped_amp_steps}, "
                                    f"scale={scale_after} < min_grad_scale={self.config.min_grad_scale}."
                                )
                        scaler_scale_logged = scale_after
                    else:
                        if not loss_finite:
                            raise TrainingNumericalError(
                                f"Non-finite loss ({loss_val}) at epoch={epoch}, batch_idx={batch_idx}, global_step={global_step}."
                            )
                        loss_t.backward()
                        grad_norm_t = torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=float(self.config.clip_grad_norm),
                        )
                        grad_norm_val = float(grad_norm_t.detach().float().item())
                        if not math.isfinite(grad_norm_val):
                            raise TrainingNumericalError(
                                f"Non-finite gradient norm ({grad_norm_val}) at epoch={epoch}, batch_idx={batch_idx}."
                            )
                        optimizer.step()
                        scheduler.step()
                        optimizer_stepped = True
                        scaler_scale_logged = 1.0

                    global_step += 1
                    epoch_batch_count += 1
                    if optimizer_stepped and loss_finite:
                        epoch_loss_sum += loss_val * bs
                        epoch_sample_count += bs
                        epoch_opt_steps += 1

                    if self.config.record_step_telemetry:
                        step_rec = {
                            "epoch": epoch,
                            "batch_idx": batch_idx,
                            "global_step": global_step,
                            "batch_size": bs,
                            "window_ids": list(batch["window_id"]),
                            "temporal_sha256": _batch_tensor_sha256(batch["inputs"]["temporal"]),
                            "loss": loss_val if loss_finite else None,
                            "lr_before": lr_before,
                            "lr_after": float(optimizer.param_groups[0]["lr"]),
                            "grad_norm": grad_norm_val if math.isfinite(grad_norm_val) else None,
                            "optimizer_stepped": optimizer_stepped,
                            "scaler_scale": scaler_scale_logged,
                            "param_l2_norm": _flatten_model_param_norm(model),
                        }
                        step_telemetry_records.append(step_rec)
                        _append_jsonl_line(step_telemetry_path, step_rec)

                    rem_step_s = _remaining_budget_s()
                    hit_budget_step = (
                        rem_step_s is not None
                        and rem_step_s <= float(self.config.deadline_safety_margin_s)
                    )
                    should_mid_ckpt = (
                        self.config.checkpoint_every_n_steps is not None
                        and self.config.checkpoint_every_n_steps > 0
                        and (global_step % int(self.config.checkpoint_every_n_steps) == 0)
                    )
                    should_mid_sync_step = (
                        self.config.sync_every_n_steps is not None
                        and self.config.sync_every_n_steps > 0
                        and (global_step % int(self.config.sync_every_n_steps) == 0)
                    )
                    hit_stop_step = (
                        stop_after_global_step is not None
                        and global_step >= int(stop_after_global_step)
                    )

                    if (
                        should_mid_ckpt or should_mid_sync_step or hit_stop_step or hit_budget_step
                    ) and (batch_idx + 1 < total_batches_epoch):
                        mid_accum = {
                            "loss_sum": epoch_loss_sum,
                            "sample_count": epoch_sample_count,
                            "opt_steps": epoch_opt_steps,
                            "skipped_steps": epoch_skipped_steps,
                            "batch_count": epoch_batch_count,
                        }
                        ckpt_reason = (
                            "runtime_budget_deadline"
                            if hit_budget_step
                            else ("stop_after_global_step" if hit_stop_step else "mid_epoch_step")
                        )
                        ckpt_obj = TrainingCheckpointContract.capture(
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            grad_scaler=grad_scaler,
                            epoch=epoch,
                            global_step=global_step,
                            last_completed_batch_idx=batch_idx,
                            config_fingerprint=self.config_fingerprint,
                            dataset_fingerprint=self.fold.dataset_fingerprint,
                            split_fingerprint=self.fold.split_fingerprint,
                            fold_id=self.fold.fold_id,
                            sampler_state=train_sampler.state_dict(last_completed_batch_idx=batch_idx),
                            early_stopping_state=es_state,
                            best_model_state=None,
                            training_history=training_history,
                            hardware_provenance=self.hardware_provenance,
                            precision_mode=self.config.precision_mode,
                            normalizer_state=None if self.normalizer is None else self.normalizer.to_dict(),
                            extra_metadata={
                                "experiment_id": self.config.experiment_id,
                                "model_id": model.model_id,
                                "artifact_identity": self.artifact_identity.to_dict(),
                                "preprocessing_semantic_spec": self.preprocessing_semantic_spec,
                                "preprocessing_semantic_fingerprint": self.preprocessing_semantic_fingerprint,
                                "in_progress_epoch_accum": mid_accum,
                                "consecutive_skipped_amp_steps": consecutive_skipped_amp_steps,
                                "epoch_schedule_sha256": schedule_hash,
                            },
                        )
                        last_gen_info = self.ckpt_manager.save_generation(
                            ckpt_obj,
                            reason=ckpt_reason,
                        )
                        final_last_completed_batch_idx = batch_idx
                        if should_mid_sync_step or should_mid_ckpt or hit_stop_step or hit_budget_step:
                            _sync_generation_if_configured(last_gen_info)

                    if (hit_budget_step or hit_stop_step) and (batch_idx + 1 < total_batches_epoch):
                        interrupted_early = True
                        if hit_budget_step:
                            interruption_class = "runtime_budget_deadline"
                            interrupt_reason = (
                                f"runtime_budget_deadline(remaining_s={rem_step_s:.3f}, "
                                f"safety_margin_s={self.config.deadline_safety_margin_s:.3f})"
                            )
                        else:
                            interruption_class = "controlled_process_stop"
                            interrupt_reason = f"stop_after_global_step={stop_after_global_step}"
                        break

                if interrupted_early:
                    break

                # End of epoch: compute sample-weighted train loss & inner_validation metrics.
                train_loss_epoch = (
                    epoch_loss_sum / float(epoch_sample_count) if epoch_sample_count > 0 else float("nan")
                )
                val_metrics = self._evaluate_inner_validation(
                    model=model,
                    val_loader=val_loader,
                    criterion=criterion,
                    autocast_factory=autocast_factory,
                )
                val_loss = float(val_metrics["val_loss"])
                val_roc_auc = val_metrics.get("val_roc_auc")
                val_ap = val_metrics.get("val_ap")
                epoch_elapsed_s = time.perf_counter() - t_ep0
                ewma_epoch_s = (
                    epoch_elapsed_s
                    if ewma_epoch_s is None
                    else (0.5 * epoch_elapsed_s + 0.5 * ewma_epoch_s)
                )

                if self.config.early_stopping_monitor == "inner_validation_ap":
                    monitored_val = float(val_ap) if val_ap is not None else None
                    improved = (
                        monitored_val is not None
                        and monitored_val > (es_state.best_metric + float(self.config.early_stopping_min_delta))
                    )
                    if monitored_val is None and es_state.best_epoch < 0:
                        # Single-class inner_validation fallback on epoch 0 so a valid best checkpoint still exists.
                        monitored_val = -val_loss
                        improved = True
                else:
                    monitored_val = val_loss
                    improved = val_loss < (es_state.best_metric - float(self.config.early_stopping_min_delta))

                if improved and monitored_val is not None:
                    es_state.best_metric = float(monitored_val)
                    es_state.best_epoch = epoch
                    es_state.bad_epochs = 0
                    best_ckpt_info = self.ckpt_manager.save_best_inner_val(
                        model=model,
                        epoch=epoch,
                        global_step=global_step,
                        inner_val_loss=val_loss,
                        config_fingerprint=self.config_fingerprint,
                        dataset_fingerprint=self.fold.dataset_fingerprint,
                        split_fingerprint=self.fold.split_fingerprint,
                        fold_id=self.fold.fold_id,
                        precision_mode=self.config.precision_mode,
                        hardware_provenance=self.hardware_provenance,
                        normalizer_state=None if self.normalizer is None else self.normalizer.to_dict(),
                        extra_metadata={
                            "experiment_id": self.config.experiment_id,
                            "branch": self.config.branch,
                            "model_id": model.model_id,
                            "patient_id": self.fold.patient_id,
                            "seed": self.train_seed,
                            "model_cfg": self.config.model_cfg,
                            "sph_mode": self.config.sph_mode,
                            "loss_config": self.config.resolved_loss_config(),
                            "per_window_zscore_on_raw_256hz": self.config.per_window_zscore_on_raw_256hz,
                            "on_the_fly_256hz_multiband": self.config.on_the_fly_256hz_multiband,
                            "broadband_decimate_256_to_128hz": self.config.broadband_decimate_256_to_128hz,
                            "temporal_sfreq_hz": self.config.temporal_sfreq_hz,
                            "use_entropy": self.effective_use_entropy,
                            "entropy_iqr_clip": self.config.entropy_iqr_clip,
                            "early_stopping_monitor": self.config.early_stopping_monitor,
                            "inner_val_roc_auc": val_roc_auc,
                            "inner_val_ap": val_ap,
                            "preprocessing_semantic_spec": self.preprocessing_semantic_spec,
                            "preprocessing_semantic_fingerprint": self.preprocessing_semantic_fingerprint,
                            "artifact_identity": self.artifact_identity.to_dict(),
                        },
                    )
                    _sync_best_if_configured(best_ckpt_info)
                else:
                    es_state.bad_epochs += 1
                    if es_state.bad_epochs >= int(self.config.early_stopping_patience):
                        es_state.stopped = True

                epoch_summary = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_loss": train_loss_epoch,
                    "train_samples": epoch_sample_count,
                    "train_batches": epoch_batch_count,
                    "train_opt_steps": epoch_opt_steps,
                    "train_skipped_amp_steps": epoch_skipped_steps,
                    "inner_val_loss": val_loss,
                    "inner_val_mae": float(val_metrics["val_mae"]),
                    "inner_val_mse": float(val_metrics["val_mse"]),
                    "inner_val_roc_auc": val_roc_auc,
                    "inner_val_ap": val_ap,
                    "inner_val_samples": int(val_metrics["val_samples"]),
                    "lr_end": float(optimizer.param_groups[0]["lr"]),
                    "early_stopping_monitor": self.config.early_stopping_monitor,
                    "improved_best_inner_val": improved,
                    "best_monitored_metric": float(es_state.best_metric),
                    "best_inner_val_loss": (
                        float(es_state.best_metric)
                        if self.config.early_stopping_monitor == "inner_validation_loss"
                        else float(min(h["inner_val_loss"] for h in [*training_history, {"inner_val_loss": val_loss}]))
                    ),
                    "best_epoch": int(es_state.best_epoch),
                    "bad_epochs": int(es_state.bad_epochs),
                    "early_stopped": bool(es_state.stopped),
                    "epoch_schedule_sha256": schedule_hash,
                    "elapsed_s": round(epoch_elapsed_s, 4),
                }
                training_history.append(epoch_summary)

                # Save durable epoch-end generation checkpoint (`last_completed_batch_idx = -1`).
                train_sampler.set_epoch(epoch + 1, start_batch_offset=0)
                ckpt_end = TrainingCheckpointContract.capture(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    grad_scaler=grad_scaler,
                    epoch=epoch,
                    global_step=global_step,
                    last_completed_batch_idx=-1,
                    config_fingerprint=self.config_fingerprint,
                    dataset_fingerprint=self.fold.dataset_fingerprint,
                    split_fingerprint=self.fold.split_fingerprint,
                    fold_id=self.fold.fold_id,
                    sampler_state=train_sampler.state_dict(),
                    early_stopping_state=es_state,
                    best_model_state=None,
                    training_history=training_history,
                    hardware_provenance=self.hardware_provenance,
                    precision_mode=self.config.precision_mode,
                    normalizer_state=None if self.normalizer is None else self.normalizer.to_dict(),
                    extra_metadata={
                        "experiment_id": self.config.experiment_id,
                        "model_id": model.model_id,
                        "artifact_identity": self.artifact_identity.to_dict(),
                        "preprocessing_semantic_spec": self.preprocessing_semantic_spec,
                        "preprocessing_semantic_fingerprint": self.preprocessing_semantic_fingerprint,
                        "in_progress_epoch_accum": None,
                        "consecutive_skipped_amp_steps": consecutive_skipped_amp_steps,
                        "epoch_schedule_sha256": schedule_hash,
                    },
                )
                last_gen_info = self.ckpt_manager.save_generation(ckpt_end, reason="epoch_end")
                final_last_completed_batch_idx = -1
                in_progress_accum = None

                more_epochs_remain = (epoch + 1 < int(self.config.epochs)) and (not es_state.stopped)
                rem_ep_s = _remaining_budget_s()
                hit_budget_epoch = (
                    more_epochs_remain
                    and rem_ep_s is not None
                    and (
                        rem_ep_s <= float(self.config.deadline_safety_margin_s)
                        or (
                            ewma_epoch_s is not None
                            and rem_ep_s <= float(self.config.deadline_safety_margin_s) + ewma_epoch_s
                        )
                    )
                )
                hit_stop_after_ep = (
                    more_epochs_remain
                    and (
                        (stop_after_global_step is not None and global_step >= int(stop_after_global_step))
                        or (stop_after_epoch is not None and epoch >= int(stop_after_epoch))
                    )
                )

                should_sync_ep = (
                    ((epoch + 1) % int(self.config.sync_every_n_epochs) == 0)
                    or (not more_epochs_remain)
                    or hit_budget_epoch
                    or hit_stop_after_ep
                )
                if should_sync_ep:
                    _sync_generation_if_configured(last_gen_info)

                if hit_budget_epoch:
                    interrupted_early = True
                    interruption_class = "runtime_budget_deadline"
                    interrupt_reason = (
                        f"runtime_budget_deadline_epoch_boundary(remaining_s={rem_ep_s:.3f}, "
                        f"safety_margin_s={self.config.deadline_safety_margin_s:.3f})"
                    )
                    break

                if stop_after_global_step is not None and global_step >= int(stop_after_global_step):
                    if more_epochs_remain:
                        interrupted_early = True
                        interruption_class = "controlled_process_stop"
                        interrupt_reason = f"stop_after_global_step={stop_after_global_step}"
                    break

                if stop_after_epoch is not None and epoch >= int(stop_after_epoch):
                    if more_epochs_remain:
                        interrupted_early = True
                        interruption_class = "controlled_process_stop"
                        interrupt_reason = f"stop_after_epoch={stop_after_epoch}"
                    break
        finally:
            self.entropy_cache_bytes_read = int(train_ds.entropy_cache_bytes_read) + int(
                val_ds.entropy_cache_bytes_read
            )
            _shutdown_dataloader_workers(train_loader)
            _shutdown_dataloader_workers(val_loader)
            train_ds.close()
            val_ds.close()

        best_sha: str | None = None
        if best_ckpt_info is not None:
            best_sha = str(best_ckpt_info["sidecar"]["payload_sha256"])
        elif self.ckpt_manager.best_manifest_path.is_file():
            try:
                best_m = json.loads(self.ckpt_manager.best_manifest_path.read_text(encoding="utf-8"))
                if isinstance(best_m, Mapping) and isinstance(best_m.get("payload_sha256"), str):
                    best_sha = str(best_m["payload_sha256"])
            except (OSError, json.JSONDecodeError):
                best_sha = None

        genuinely_complete = (not interrupted_early) and (
            len(training_history) >= int(self.config.epochs) or bool(es_state.stopped)
        )
        if genuinely_complete:
            run_status = "COMPLETE"
        elif interruption_class == "runtime_budget_deadline":
            run_status = "PARTIAL_BUDGET_STOP"
        else:
            run_status = "PARTIAL_INTERRUPTED"

        summary_payload: dict[str, Any] = {
            "completed": genuinely_complete,
            "status": run_status,
            "interruption_class": interruption_class,
            "experiment_id": self.config.experiment_id,
            "branch": self.config.branch,
            "model_id": model.model_id,
            "patient_id": self.fold.patient_id,
            "fold_id": self.fold.fold_id,
            "protocol_id": self.fold.protocol_id,
            "seed": self.train_seed,
            "precision_mode": self.config.precision_mode,
            "device": str(self.device),
            "hardware_provenance": self.hardware_provenance.to_dict(),
            "config_fingerprint": self.config_fingerprint,
            "dataset_fingerprint": self.fold.dataset_fingerprint,
            "split_fingerprint": self.fold.split_fingerprint,
            "artifact_identity": self.artifact_identity.to_dict(),
            "preprocessing_semantic_spec": self.preprocessing_semantic_spec,
            "preprocessing_semantic_fingerprint": self.preprocessing_semantic_fingerprint,
            "normalizer_fitted_window_ids_sha256": self.normalizer_fitted_window_ids_sha256,
            "normalizer_n_windows": self.normalizer_n_windows,
            "entropy_normalizer_fitted": self.entropy_normalizer_fitted,
            "entropy_cache_bytes_read": int(self.entropy_cache_bytes_read),
            "entropy_h2d_tensors_transferred": int(self.entropy_h2d_tensors_transferred),
            "started_utc": started_utc,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - t_run_start, 4),
            "interrupted_early": interrupted_early,
            "interrupt_reason": interrupt_reason,
            "resume_report": resume_report,
            "global_step": global_step,
            "last_completed_batch_idx": final_last_completed_batch_idx,
            "epochs_completed": len(training_history),
            "early_stopping_state": es_state.to_dict(),
            "best_checkpoint_path": (
                str(self.ckpt_manager.best_checkpoint_path)
                if self.ckpt_manager.best_checkpoint_path.is_file()
                else None
            ),
            "best_checkpoint_sha256": best_sha,
            "latest_generation_id": (
                last_gen_info["generation_id"] if last_gen_info is not None else None
            ),
            "latest_checkpoint_path": (
                str(last_gen_info["path"]) if last_gen_info is not None else None
            ),
            "durable_sync_receipt": (
                {
                    "enabled": True,
                    "backend_mode": self.durable_sync.backend_mode,
                    "n_sync_events": durable_sync_events_count,
                }
                if self.durable_sync is not None
                else {"enabled": False}
            ),
            "final_param_l2_norm": _flatten_model_param_norm(model),
            "training_history": training_history,
            "n_step_telemetry_logged": len(step_telemetry_records),
            "config": self.config.to_dict(),
        }
        summary_path = self.output_dir / "training_summary.json"
        _write_json_atomic(summary_path, summary_payload)
        if self.durable_sync is not None:
            eff_cfg = self.output_dir / "effective_config.yaml"
            sync_sum = self.durable_sync.sync_training_summary(
                summary_path,
                effective_config_path=eff_cfg if eff_cfg.is_file() else None,
            )
            summary_payload["durable_sync_receipt"]["summary_synced"] = True
            summary_payload["durable_sync_receipt"]["summary_sha256"] = sync_sum["training_summary"]["sha256"]
        return summary_payload
