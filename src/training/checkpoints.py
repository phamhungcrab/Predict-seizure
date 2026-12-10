"""Four-mode PyTorch TrainingCheckpointContract with atomic persistence and RNG capture.

Task P02.17:
  Supports all four explicit restore semantics:
    1. `model_load`: model weights only (inference / evaluation).
    2. `warm_start`: model weights into a fresh optimizer/scheduler starting at epoch 0.
    3. `ordinary_resume`: model, optimizer, scheduler, grad_scaler, epoch, global_step,
       sampler_state, early_stopping_state, and best_model_state.
    4. `exact_deterministic_resume`: everything in `ordinary_resume` PLUS exact CPU/CUDA
       PyTorch RNG states, Python stdlib random state, and NumPy legacy RNG state, with
       strict `config_fingerprint` and `fold_id` verification.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np
import torch

CHECKPOINT_SCHEMA_VERSION: str = "1.0.0"


class CheckpointMode(str, Enum):
    """Explicit checkpoint restore modes preventing silent partial-resume ambiguity."""

    MODEL_LOAD = "model_load"
    WARM_START = "warm_start"
    ORDINARY_RESUME = "ordinary_resume"
    EXACT_DETERMINISTIC_RESUME = "exact_deterministic_resume"


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint's config_fingerprint or fold_id does not match the active run."""


@dataclass
class SamplerState:
    """Serializable sampler cursor state for deterministic mid-epoch or epoch-boundary resume."""

    epoch: int = 0
    batch_index: int = 0
    order_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": int(self.epoch),
            "batch_index": int(self.batch_index),
            "order_indices": [int(i) for i in self.order_indices],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> SamplerState:
        if not payload:
            return cls()
        return cls(
            epoch=int(payload.get("epoch", 0)),
            batch_index=int(payload.get("batch_index", 0)),
            order_indices=[int(i) for i in payload.get("order_indices", [])],
        )


@dataclass
class EarlyStoppingState:
    """Serializable EarlyStopping tracker state."""

    best_metric: float = float("inf")
    best_epoch: int = -1
    bad_epochs: int = 0
    stopped: bool = False
    mode: str = "min"

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_metric": float(self.best_metric),
            "best_epoch": int(self.best_epoch),
            "bad_epochs": int(self.bad_epochs),
            "stopped": bool(self.stopped),
            "mode": str(self.mode),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> EarlyStoppingState:
        if not payload:
            return cls()
        return cls(
            best_metric=float(payload.get("best_metric", float("inf"))),
            best_epoch=int(payload.get("best_epoch", -1)),
            bad_epochs=int(payload.get("bad_epochs", 0)),
            stopped=bool(payload.get("stopped", False)),
            mode=str(payload.get("mode", "min")),
        )


def capture_rng_states() -> dict[str, Any]:
    """Capture exact PyTorch CPU, PyTorch CUDA (all devices), Python stdlib, and NumPy states."""
    cuda_states: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        cuda_states = [s.detach().cpu().clone() for s in torch.cuda.get_rng_state_all()]
    return {
        "cpu_rng_state": torch.random.get_rng_state().detach().cpu().clone(),
        "cuda_rng_states": cuda_states,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
    }


def restore_rng_states(
    *,
    cpu_rng_state: torch.Tensor | None,
    cuda_rng_states: list[torch.Tensor] | None = None,
    python_rng_state: Any | None = None,
    numpy_rng_state: Any | None = None,
) -> None:
    """Restore exact PyTorch CPU/CUDA, Python stdlib, and NumPy RNG states."""
    if cpu_rng_state is not None:
        state_byte = cpu_rng_state.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        torch.random.set_rng_state(state_byte)
    if cuda_rng_states is not None and torch.cuda.is_available():
        n_dev = torch.cuda.device_count()
        if len(cuda_rng_states) != n_dev:
            raise CheckpointCompatibilityError(
                f"CUDA RNG state count ({len(cuda_rng_states)}) != visible devices ({n_dev})."
            )
        restored = [s.detach().to(device="cpu", dtype=torch.uint8).contiguous() for s in cuda_rng_states]
        torch.cuda.set_rng_state_all(restored)
    if python_rng_state is not None:
        random.setstate(python_rng_state)
    if numpy_rng_state is not None:
        np.random.set_state(numpy_rng_state)


def _clone_state_dict_to_cpu(state_dict: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if state_dict is None:
        return None
    cloned: dict[str, Any] = {}
    for key, val in state_dict.items():
        if isinstance(val, torch.Tensor):
            cloned[key] = val.detach().cpu().clone()
        else:
            cloned[key] = copy.deepcopy(val)
    return cloned


@dataclass
class TrainingCheckpointContract:
    """Full Phase 03-06 checkpoint contract supporting all 4 deterministic resume modes."""

    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any] | None
    scheduler_state_dict: dict[str, Any] | None
    grad_scaler_state_dict: dict[str, Any] | None
    epoch: int
    global_step: int
    cpu_rng_state: torch.Tensor | None
    cuda_rng_states: list[torch.Tensor] | None
    sampler_state: dict[str, Any]
    early_stopping_state: dict[str, Any]
    best_model_state: dict[str, Any] | None
    config_fingerprint: str
    fold_id: int | str
    python_rng_state: Any | None = None
    numpy_rng_state: Any | None = None
    schema_version: str = CHECKPOINT_SCHEMA_VERSION
    saved_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler: Any | None,
        grad_scaler: Any | None,
        epoch: int,
        global_step: int,
        config_fingerprint: str,
        fold_id: int | str,
        sampler_state: SamplerState | Mapping[str, Any] | None = None,
        early_stopping_state: EarlyStoppingState | Mapping[str, Any] | None = None,
        best_model_state: Mapping[str, Any] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> TrainingCheckpointContract:
        rng_states = capture_rng_states()
        samp = (
            sampler_state.to_dict()
            if isinstance(sampler_state, SamplerState)
            else dict(sampler_state or {})
        )
        es = (
            early_stopping_state.to_dict()
            if isinstance(early_stopping_state, EarlyStoppingState)
            else dict(early_stopping_state or {})
        )
        return cls(
            model_state_dict=_clone_state_dict_to_cpu(model.state_dict()) or {},
            optimizer_state_dict=copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None,
            scheduler_state_dict=copy.deepcopy(scheduler.state_dict()) if scheduler is not None else None,
            grad_scaler_state_dict=(
                copy.deepcopy(grad_scaler.state_dict()) if grad_scaler is not None else None
            ),
            epoch=int(epoch),
            global_step=int(global_step),
            cpu_rng_state=rng_states["cpu_rng_state"],
            cuda_rng_states=rng_states["cuda_rng_states"],
            sampler_state=samp,
            early_stopping_state=es,
            best_model_state=_clone_state_dict_to_cpu(best_model_state),
            config_fingerprint=str(config_fingerprint),
            fold_id=fold_id,
            python_rng_state=rng_states["python_rng_state"],
            numpy_rng_state=rng_states["numpy_rng_state"],
            extra_metadata=dict(extra_metadata or {}),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "saved_utc": self.saved_utc,
            "model_state_dict": self.model_state_dict,
            "optimizer_state_dict": self.optimizer_state_dict,
            "scheduler_state_dict": self.scheduler_state_dict,
            "grad_scaler_state_dict": self.grad_scaler_state_dict,
            "epoch": int(self.epoch),
            "global_step": int(self.global_step),
            "cpu_rng_state": self.cpu_rng_state,
            "cuda_rng_states": self.cuda_rng_states,
            "python_rng_state": self.python_rng_state,
            "numpy_rng_state": self.numpy_rng_state,
            "sampler_state": dict(self.sampler_state),
            "early_stopping_state": dict(self.early_stopping_state),
            "best_model_state": self.best_model_state,
            "config_fingerprint": str(self.config_fingerprint),
            "fold_id": self.fold_id,
            "extra_metadata": dict(self.extra_metadata),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> TrainingCheckpointContract:
        required = (
            "model_state_dict",
            "epoch",
            "global_step",
            "config_fingerprint",
            "fold_id",
        )
        missing = [k for k in required if k not in payload]
        if missing:
            raise CheckpointCompatibilityError(f"Checkpoint payload missing required keys: {missing}")
        return cls(
            model_state_dict=dict(payload["model_state_dict"]),
            optimizer_state_dict=payload.get("optimizer_state_dict"),
            scheduler_state_dict=payload.get("scheduler_state_dict"),
            grad_scaler_state_dict=payload.get("grad_scaler_state_dict"),
            epoch=int(payload["epoch"]),
            global_step=int(payload["global_step"]),
            cpu_rng_state=payload.get("cpu_rng_state"),
            cuda_rng_states=payload.get("cuda_rng_states"),
            sampler_state=dict(payload.get("sampler_state", {})),
            early_stopping_state=dict(payload.get("early_stopping_state", {})),
            best_model_state=payload.get("best_model_state"),
            config_fingerprint=str(payload["config_fingerprint"]),
            fold_id=payload["fold_id"],
            python_rng_state=payload.get("python_rng_state"),
            numpy_rng_state=payload.get("numpy_rng_state"),
            schema_version=str(payload.get("schema_version", CHECKPOINT_SCHEMA_VERSION)),
            saved_utc=str(payload.get("saved_utc", "")),
            extra_metadata=dict(payload.get("extra_metadata", {})),
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint_atomic(
    checkpoint: TrainingCheckpointContract,
    dest_path: Path | str,
) -> dict[str, Any]:
    """Atomically save a PyTorch checkpoint + verified sidecar metadata JSON."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    meta_path = dest.with_suffix(dest.suffix + ".meta.json")
    tmp_meta = meta_path.with_name(f"{meta_path.name}.tmp.{os.getpid()}")

    try:
        with tmp_path.open("wb") as fh:
            torch.save(checkpoint.to_payload(), fh)
            fh.flush()
            os.fsync(fh.fileno())

        # Read-back verification before atomic promotion.
        loaded = torch.load(tmp_path, map_location="cpu", weights_only=False)
        TrainingCheckpointContract.from_payload(loaded)

        digest = _sha256_file(tmp_path)
        byte_size = tmp_path.stat().st_size
        os.replace(tmp_path, dest)

        sidecar = {
            "schema_version": checkpoint.schema_version,
            "checkpoint_file": dest.name,
            "sha256": digest,
            "byte_size": byte_size,
            "epoch": int(checkpoint.epoch),
            "global_step": int(checkpoint.global_step),
            "config_fingerprint": checkpoint.config_fingerprint,
            "fold_id": checkpoint.fold_id,
            "saved_utc": checkpoint.saved_utc,
            "has_rng_states": checkpoint.cpu_rng_state is not None,
        }
        with tmp_meta.open("wb") as mfh:
            mfh.write((json.dumps(sidecar, indent=2) + "\n").encode("utf-8"))
            mfh.flush()
            os.fsync(mfh.fileno())
        os.replace(tmp_meta, meta_path)
        return sidecar
    except Exception:
        tmp_path.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)
        raise


def load_checkpoint_with_mode(
    checkpoint_path: Path | str,
    *,
    mode: CheckpointMode | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    grad_scaler: Any | None = None,
    expected_config_fingerprint: str | None = None,
    expected_fold_id: int | str | None = None,
    map_location: str | torch.device = "cpu",
    use_best_weights: bool = False,
) -> dict[str, Any]:
    """Restore a TrainingCheckpointContract strictly honoring the requested CheckpointMode."""
    ckpt_mode = mode if isinstance(mode, CheckpointMode) else CheckpointMode(str(mode))
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    raw_payload = torch.load(path, map_location=map_location, weights_only=False)
    ckpt = TrainingCheckpointContract.from_payload(raw_payload)

    if ckpt_mode in (CheckpointMode.ORDINARY_RESUME, CheckpointMode.EXACT_DETERMINISTIC_RESUME):
        if (
            expected_config_fingerprint is not None
            and ckpt.config_fingerprint != expected_config_fingerprint
        ):
            raise CheckpointCompatibilityError(
                f"Config fingerprint mismatch on {ckpt_mode.value}: "
                f"checkpoint={ckpt.config_fingerprint!r} != expected={expected_config_fingerprint!r}."
            )
        if expected_fold_id is not None and str(ckpt.fold_id) != str(expected_fold_id):
            raise CheckpointCompatibilityError(
                f"Fold ID mismatch on {ckpt_mode.value}: "
                f"checkpoint={ckpt.fold_id!r} != expected={expected_fold_id!r}."
            )

    weights_to_load = (
        ckpt.best_model_state
        if (use_best_weights and ckpt.best_model_state is not None)
        else ckpt.model_state_dict
    )
    model.load_state_dict(weights_to_load)

    if ckpt_mode == CheckpointMode.MODEL_LOAD:
        return {
            "mode": ckpt_mode.value,
            "loaded_best_weights": bool(use_best_weights and ckpt.best_model_state is not None),
            "source_epoch": ckpt.epoch,
            "source_global_step": ckpt.global_step,
            "config_fingerprint": ckpt.config_fingerprint,
            "fold_id": ckpt.fold_id,
        }

    if ckpt_mode == CheckpointMode.WARM_START:
        # Weights initialized from checkpoint; optimizer/scheduler/counters start fresh.
        return {
            "mode": ckpt_mode.value,
            "epoch": 0,
            "global_step": 0,
            "sampler_state": SamplerState().to_dict(),
            "early_stopping_state": EarlyStoppingState().to_dict(),
            "best_model_state": None,
            "source_config_fingerprint": ckpt.config_fingerprint,
            "source_fold_id": ckpt.fold_id,
        }

    # ORDINARY_RESUME or EXACT_DETERMINISTIC_RESUME
    if optimizer is not None and ckpt.optimizer_state_dict is not None:
        optimizer.load_state_dict(ckpt.optimizer_state_dict)
    if scheduler is not None and ckpt.scheduler_state_dict is not None:
        scheduler.load_state_dict(ckpt.scheduler_state_dict)
    if grad_scaler is not None and ckpt.grad_scaler_state_dict is not None:
        grad_scaler.load_state_dict(ckpt.grad_scaler_state_dict)

    if ckpt_mode == CheckpointMode.EXACT_DETERMINISTIC_RESUME:
        if ckpt.cpu_rng_state is None:
            raise CheckpointCompatibilityError(
                "exact_deterministic_resume requires cpu_rng_state in checkpoint."
            )
        restore_rng_states(
            cpu_rng_state=ckpt.cpu_rng_state,
            cuda_rng_states=ckpt.cuda_rng_states,
            python_rng_state=ckpt.python_rng_state,
            numpy_rng_state=ckpt.numpy_rng_state,
        )

    return {
        "mode": ckpt_mode.value,
        "epoch": ckpt.epoch,
        "global_step": ckpt.global_step,
        "sampler_state": dict(ckpt.sampler_state),
        "early_stopping_state": dict(ckpt.early_stopping_state),
        "best_model_state": ckpt.best_model_state,
        "config_fingerprint": ckpt.config_fingerprint,
        "fold_id": ckpt.fold_id,
        "rng_restored": ckpt_mode == CheckpointMode.EXACT_DETERMINISTIC_RESUME,
    }
