"""Hardened four-mode PyTorch TrainingCheckpointContract with SHA-256 & weights_only=True.

Phase 02.1 Task 5 invariants:
  1. Four explicit restore modes:
     - `model_load`: model weights only (supports `use_best_model_state=True`, CPU<->CUDA).
     - `warm_start`: model weights into fresh optimizer/scheduler at epoch=0 (supports
       `use_best_model_state=True` ONLY when `optimizer is None`, CPU<->CUDA).
     - `ordinary_resume`: model_state_dict paired with optimizer/scheduler/grad_scaler/
       epoch/global_step/sampler_state/early_stopping_state/best_model_state; requires &
       verifies config_fingerprint, dataset_fingerprint, split_fingerprint, and fold_id;
       supports CPU<->CUDA via `map_location`.
     - `exact_deterministic_resume`: strict completeness gate rejecting (`CheckpointContractError`)
       any missing optimizer/cpu_rng/python_rng/numpy_rng/sampler/scheduler/grad_scaler/
       cuda_rng state OR any CPU<->CUDA cross-device mismatch. Never silently downgrades.
  2. Structural anti-mixing guard: forbids combining `use_best_model_state=True` with any
     `optimizer` or resume mode so `best_model_state` can NEVER be mixed with latest
     `optimizer_state_dict`.
  3. Cryptographic pre-load integrity & trusted deserialization: `save_checkpoint_atomic`
     writes an atomic `.sha256.json` sidecar; `load_checkpoint_with_mode` verifies disk
     byte size and SHA-256 BEFORE invoking `torch.load(..., weights_only=True)` on pure
     primitive + `torch.Tensor` payloads (zero arbitrary pickle execution).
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

CHECKPOINT_SCHEMA_VERSION: str = "2.0.0"


class CheckpointMode(str, Enum):
    """Explicit checkpoint restore modes preventing silent partial-resume ambiguity."""

    MODEL_LOAD = "model_load"
    WARM_START = "warm_start"
    ORDINARY_RESUME = "ordinary_resume"
    EXACT_DETERMINISTIC_RESUME = "exact_deterministic_resume"


class CheckpointContractError(ValueError):
    """Raised when a checkpoint violates resume completeness, fingerprint, device, or mode rules."""


class CheckpointCompatibilityError(CheckpointContractError):
    """Backward-compatible subclass of CheckpointContractError for fingerprint/fold mismatches."""


class CheckpointIntegrityError(CheckpointContractError):
    """Raised when pre-load SHA-256/byte-size verification or safe weights_only=True load fails."""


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


def _serialize_python_rng_state(state: Any) -> dict[str, Any] | None:
    """Convert random.getstate() into pure weights_only=True-safe primitives."""
    if state is None:
        return None
    if isinstance(state, Mapping) and "version" in state and "state" in state:
        return {
            "version": int(state["version"]),
            "state": [int(x) for x in state["state"]],
            "gauss_next": None if state.get("gauss_next") is None else float(state["gauss_next"]),
        }
    version, internal_tuple, gauss_next = state
    return {
        "version": int(version),
        "state": [int(x) for x in internal_tuple],
        "gauss_next": None if gauss_next is None else float(gauss_next),
    }


def _deserialize_python_rng_state(payload: Any) -> tuple[Any, ...]:
    if isinstance(payload, Mapping):
        return (
            int(payload["version"]),
            tuple(int(x) for x in payload["state"]),
            None if payload.get("gauss_next") is None else float(payload["gauss_next"]),
        )
    version, internal_seq, gauss_next = payload
    return (int(version), tuple(int(x) for x in internal_seq), gauss_next)


def _serialize_numpy_rng_state(state: Any) -> dict[str, Any] | None:
    """Convert np.random.get_state() into pure weights_only=True-safe primitives (no ndarray)."""
    if state is None:
        return None
    if isinstance(state, Mapping) and "bit_generator" in state and "keys_u32" in state:
        return {
            "bit_generator": str(state["bit_generator"]),
            "keys_u32": [int(x) for x in state["keys_u32"]],
            "pos": int(state["pos"]),
            "has_gauss": int(state["has_gauss"]),
            "cached_gaussian": float(state["cached_gaussian"]),
        }
    bit_gen, keys, pos, has_gauss, cached_gauss = state
    keys_arr = np.asarray(keys, dtype=np.uint32)
    return {
        "bit_generator": str(bit_gen),
        "keys_u32": [int(x) for x in keys_arr.tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gauss),
    }


def _deserialize_numpy_rng_state(payload: Any) -> tuple[Any, ...]:
    if isinstance(payload, Mapping):
        return (
            str(payload["bit_generator"]),
            np.asarray(payload["keys_u32"], dtype=np.uint32),
            int(payload["pos"]),
            int(payload["has_gauss"]),
            float(payload["cached_gaussian"]),
        )
    bit_gen, keys, pos, has_gauss, cached_gauss = payload
    return (
        str(bit_gen),
        np.asarray(keys, dtype=np.uint32),
        int(pos),
        int(has_gauss),
        float(cached_gauss),
    )


def _infer_model_device(model: torch.nn.Module) -> str:
    for param in model.parameters():
        return str(param.device)
    for buf in model.buffers():
        return str(buf.device)
    return "cpu"


def _device_kind(device: str | torch.device | None) -> str:
    if device is None:
        return "cpu"
    text = str(device).strip().lower()
    if text.startswith("cuda"):
        return "cuda"
    if text.startswith("cpu"):
        return "cpu"
    return text.split(":", 1)[0]


def _move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for k, v in list(state.items()):
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device=device)


def capture_rng_states() -> dict[str, Any]:
    """Capture PyTorch CPU/CUDA, Python stdlib, and NumPy RNG states in weights_only-safe form."""
    cuda_states: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        cuda_states = [s.detach().cpu().clone() for s in torch.cuda.get_rng_state_all()]
    return {
        "cpu_rng_state": torch.random.get_rng_state().detach().cpu().clone(),
        "cuda_rng_states": cuda_states,
        "python_rng_state": _serialize_python_rng_state(random.getstate()),
        "numpy_rng_state": _serialize_numpy_rng_state(np.random.get_state()),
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
            raise CheckpointContractError(
                f"CUDA RNG state count ({len(cuda_rng_states)}) != visible devices ({n_dev})."
            )
        restored = [s.detach().to(device="cpu", dtype=torch.uint8).contiguous() for s in cuda_rng_states]
        torch.cuda.set_rng_state_all(restored)
    if python_rng_state is not None:
        random.setstate(_deserialize_python_rng_state(python_rng_state))
    if numpy_rng_state is not None:
        np.random.set_state(_deserialize_numpy_rng_state(numpy_rng_state))


def _sanitize_to_cpu_primitives(obj: Any) -> Any:
    """Recursively detach/move tensors to CPU and convert numpy scalars for weights_only=True."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _sanitize_to_cpu_primitives(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_to_cpu_primitives(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_to_cpu_primitives(v) for v in obj)
    return copy.deepcopy(obj)


def _clone_state_dict_to_cpu(state_dict: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if state_dict is None:
        return None
    return {str(k): _sanitize_to_cpu_primitives(v) for k, v in state_dict.items()}


def checkpoint_sha256_sidecar_path(checkpoint_path: Path | str) -> Path:
    """Canonical SHA-256 verification sidecar path `<checkpoint>.sha256.json`."""
    dest = Path(checkpoint_path)
    return dest.with_suffix(dest.suffix + ".sha256.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class TrainingCheckpointContract:
    """Hardened Phase 03-06 checkpoint contract supporting all 4 deterministic resume modes."""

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
    dataset_fingerprint: str
    split_fingerprint: str
    fold_id: int | str
    source_device: str = "cpu"
    has_optimizer: bool = False
    has_scheduler: bool = False
    has_grad_scaler: bool = False
    has_sampler: bool = False
    has_cuda_rng: bool = False
    python_rng_state: dict[str, Any] | None = None
    numpy_rng_state: dict[str, Any] | None = None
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
        dataset_fingerprint: str,
        split_fingerprint: str,
        fold_id: int | str,
        sampler_state: SamplerState | Mapping[str, Any] | None = None,
        early_stopping_state: EarlyStoppingState | Mapping[str, Any] | None = None,
        best_model_state: Mapping[str, Any] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> TrainingCheckpointContract:
        for fname, fval in (
            ("config_fingerprint", config_fingerprint),
            ("dataset_fingerprint", dataset_fingerprint),
            ("split_fingerprint", split_fingerprint),
        ):
            if not isinstance(fval, str) or not fval.strip():
                raise CheckpointContractError(f"{fname} must be a non-empty string at capture.")

        rng_states = capture_rng_states()
        src_device = _infer_model_device(model)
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
        opt_sd = _sanitize_to_cpu_primitives(optimizer.state_dict()) if optimizer is not None else None
        sched_sd = _sanitize_to_cpu_primitives(scheduler.state_dict()) if scheduler is not None else None
        scaler_sd = (
            _sanitize_to_cpu_primitives(grad_scaler.state_dict()) if grad_scaler is not None else None
        )
        has_cuda = bool(rng_states["cuda_rng_states"]) and _device_kind(src_device) == "cuda"

        return cls(
            model_state_dict=_clone_state_dict_to_cpu(model.state_dict()) or {},
            optimizer_state_dict=opt_sd,
            scheduler_state_dict=sched_sd,
            grad_scaler_state_dict=scaler_sd,
            epoch=int(epoch),
            global_step=int(global_step),
            cpu_rng_state=rng_states["cpu_rng_state"],
            cuda_rng_states=rng_states["cuda_rng_states"],
            sampler_state=_sanitize_to_cpu_primitives(samp),
            early_stopping_state=_sanitize_to_cpu_primitives(es),
            best_model_state=_clone_state_dict_to_cpu(best_model_state),
            config_fingerprint=str(config_fingerprint),
            dataset_fingerprint=str(dataset_fingerprint),
            split_fingerprint=str(split_fingerprint),
            fold_id=fold_id,
            source_device=src_device,
            has_optimizer=optimizer is not None,
            has_scheduler=scheduler is not None,
            has_grad_scaler=grad_scaler is not None,
            has_sampler=bool(samp),
            has_cuda_rng=has_cuda,
            python_rng_state=rng_states["python_rng_state"],
            numpy_rng_state=rng_states["numpy_rng_state"],
            extra_metadata=_sanitize_to_cpu_primitives(dict(extra_metadata or {})),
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
            "python_rng_state": _serialize_python_rng_state(self.python_rng_state),
            "numpy_rng_state": _serialize_numpy_rng_state(self.numpy_rng_state),
            "sampler_state": dict(self.sampler_state),
            "early_stopping_state": dict(self.early_stopping_state),
            "best_model_state": self.best_model_state,
            "config_fingerprint": str(self.config_fingerprint),
            "dataset_fingerprint": str(self.dataset_fingerprint),
            "split_fingerprint": str(self.split_fingerprint),
            "fold_id": self.fold_id,
            "source_device": str(self.source_device),
            "has_optimizer": bool(self.has_optimizer),
            "has_scheduler": bool(self.has_scheduler),
            "has_grad_scaler": bool(self.has_grad_scaler),
            "has_sampler": bool(self.has_sampler),
            "has_cuda_rng": bool(self.has_cuda_rng),
            "extra_metadata": dict(self.extra_metadata),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> TrainingCheckpointContract:
        required = (
            "model_state_dict",
            "epoch",
            "global_step",
            "config_fingerprint",
            "dataset_fingerprint",
            "split_fingerprint",
            "fold_id",
        )
        missing = [k for k in required if k not in payload]
        if missing:
            raise CheckpointContractError(f"Checkpoint payload missing required keys: {missing}")

        opt_sd = payload.get("optimizer_state_dict")
        sched_sd = payload.get("scheduler_state_dict")
        scaler_sd = payload.get("grad_scaler_state_dict")
        samp_raw = payload.get("sampler_state")
        samp = dict(samp_raw) if isinstance(samp_raw, Mapping) else {}
        cuda_rng = payload.get("cuda_rng_states")

        return cls(
            model_state_dict=dict(payload["model_state_dict"]),
            optimizer_state_dict=opt_sd,
            scheduler_state_dict=sched_sd,
            grad_scaler_state_dict=scaler_sd,
            epoch=int(payload["epoch"]),
            global_step=int(payload["global_step"]),
            cpu_rng_state=payload.get("cpu_rng_state"),
            cuda_rng_states=cuda_rng,
            sampler_state=samp,
            early_stopping_state=dict(payload.get("early_stopping_state") or {}),
            best_model_state=payload.get("best_model_state"),
            config_fingerprint=str(payload["config_fingerprint"]),
            dataset_fingerprint=str(payload["dataset_fingerprint"]),
            split_fingerprint=str(payload["split_fingerprint"]),
            fold_id=payload["fold_id"],
            source_device=str(payload.get("source_device", "cpu")),
            has_optimizer=bool(payload.get("has_optimizer", opt_sd is not None)),
            has_scheduler=bool(payload.get("has_scheduler", sched_sd is not None)),
            has_grad_scaler=bool(payload.get("has_grad_scaler", scaler_sd is not None)),
            has_sampler=bool(payload.get("has_sampler", bool(samp))),
            has_cuda_rng=bool(payload.get("has_cuda_rng", bool(cuda_rng))),
            python_rng_state=_serialize_python_rng_state(payload.get("python_rng_state")),
            numpy_rng_state=_serialize_numpy_rng_state(payload.get("numpy_rng_state")),
            schema_version=str(payload.get("schema_version", CHECKPOINT_SCHEMA_VERSION)),
            saved_utc=str(payload.get("saved_utc", "")),
            extra_metadata=dict(payload.get("extra_metadata") or {}),
        )


def save_checkpoint_atomic(
    checkpoint: TrainingCheckpointContract,
    dest_path: Path | str,
) -> dict[str, Any]:
    """Atomically save a PyTorch checkpoint + `.sha256.json` integrity sidecar."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    sidecar_path = checkpoint_sha256_sidecar_path(dest)
    tmp_sidecar = sidecar_path.with_name(f"{sidecar_path.name}.tmp.{os.getpid()}")

    try:
        with tmp_path.open("wb") as fh:
            torch.save(checkpoint.to_payload(), fh)
            fh.flush()
            os.fsync(fh.fileno())

        # Strict weights_only=True read-back verification before atomic promotion.
        loaded = torch.load(tmp_path, map_location="cpu", weights_only=True)
        TrainingCheckpointContract.from_payload(loaded)

        digest = _sha256_file(tmp_path)
        byte_size = int(tmp_path.stat().st_size)
        os.replace(tmp_path, dest)

        sidecar = {
            "schema_version": checkpoint.schema_version,
            "checkpoint_file": dest.name,
            "payload_sha256": digest,
            "sha256": digest,
            "byte_size": byte_size,
            "saved_utc": checkpoint.saved_utc,
            "epoch": int(checkpoint.epoch),
            "global_step": int(checkpoint.global_step),
            "config_fingerprint": checkpoint.config_fingerprint,
            "dataset_fingerprint": checkpoint.dataset_fingerprint,
            "split_fingerprint": checkpoint.split_fingerprint,
            "fold_id": checkpoint.fold_id,
            "source_device": checkpoint.source_device,
            "has_rng_states": checkpoint.cpu_rng_state is not None,
            "has_optimizer": checkpoint.has_optimizer,
            "has_scheduler": checkpoint.has_scheduler,
            "has_grad_scaler": checkpoint.has_grad_scaler,
            "has_sampler": checkpoint.has_sampler,
            "has_cuda_rng": checkpoint.has_cuda_rng,
        }
        with tmp_sidecar.open("wb") as mfh:
            mfh.write((json.dumps(sidecar, indent=2) + "\n").encode("utf-8"))
            mfh.flush()
            os.fsync(mfh.fileno())
        os.replace(tmp_sidecar, sidecar_path)
        return sidecar
    except Exception:
        tmp_path.unlink(missing_ok=True)
        tmp_sidecar.unlink(missing_ok=True)
        raise


def verify_checkpoint_integrity(
    checkpoint_path: Path | str,
    *,
    expected_sha256: str | None = None,
    sidecar_path: Path | str | None = None,
) -> dict[str, Any]:
    """Verify disk byte_size and SHA-256 BEFORE invoking torch.load().

    Refuses untrusted/unverified files lacking both a valid `.sha256.json` sidecar and an
    explicit `expected_sha256` digest.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    sc_path = Path(sidecar_path) if sidecar_path is not None else checkpoint_sha256_sidecar_path(path)
    has_sidecar = sc_path.is_file()
    if not has_sidecar and not expected_sha256:
        raise CheckpointIntegrityError(
            f"Refusing to load unverified checkpoint '{path.name}': missing '{sc_path.name}' "
            "sidecar and no expected_sha256 provided."
        )

    actual_bytes = int(path.stat().st_size)
    actual_sha = _sha256_file(path)

    sidecar_data: dict[str, Any] | None = None
    if has_sidecar:
        try:
            sidecar_data = json.loads(sc_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CheckpointIntegrityError(
                f"Corrupt checkpoint integrity sidecar '{sc_path.name}': {exc}"
            ) from exc

        if not isinstance(sidecar_data, dict):
            raise CheckpointIntegrityError(f"Invalid sidecar structure in '{sc_path.name}'.")
        sc_sha = sidecar_data.get("payload_sha256")
        sc_bytes = sidecar_data.get("byte_size")
        if not isinstance(sc_sha, str) or len(sc_sha) != 64 or not isinstance(sc_bytes, int):
            raise CheckpointIntegrityError(
                f"Sidecar '{sc_path.name}' missing valid payload_sha256 or byte_size."
            )
        if actual_bytes != sc_bytes:
            raise CheckpointIntegrityError(
                f"Checkpoint byte_size mismatch for '{path.name}': "
                f"actual={actual_bytes} != sidecar={sc_bytes}."
            )
        if actual_sha.lower() != sc_sha.lower():
            raise CheckpointIntegrityError(
                f"Checkpoint SHA-256 mismatch for '{path.name}': "
                f"actual={actual_sha} != sidecar={sc_sha}."
            )

    if expected_sha256 is not None:
        if actual_sha.lower() != str(expected_sha256).strip().lower():
            raise CheckpointIntegrityError(
                f"Checkpoint SHA-256 mismatch against expected_sha256 for '{path.name}': "
                f"actual={actual_sha} != expected={expected_sha256}."
            )

    return {
        "verified": True,
        "payload_sha256": actual_sha,
        "byte_size": actual_bytes,
        "sidecar_verified": has_sidecar,
        "sidecar": sidecar_data,
    }


def _validate_resume_fingerprints(
    ckpt: TrainingCheckpointContract,
    *,
    ckpt_mode: CheckpointMode,
    expected_config_fingerprint: str | None,
    expected_dataset_fingerprint: str | None,
    expected_split_fingerprint: str | None,
    expected_fold_id: int | str | None,
) -> None:
    checks = (
        ("config_fingerprint", expected_config_fingerprint, ckpt.config_fingerprint),
        ("dataset_fingerprint", expected_dataset_fingerprint, ckpt.dataset_fingerprint),
        ("split_fingerprint", expected_split_fingerprint, ckpt.split_fingerprint),
    )
    for label, expected, actual in checks:
        if expected is None or not str(expected).strip():
            raise CheckpointCompatibilityError(
                f"{ckpt_mode.value} requires expected_{label} to be supplied and non-empty."
            )
        if not str(actual).strip():
            raise CheckpointCompatibilityError(
                f"Checkpoint missing non-empty {label} required for {ckpt_mode.value}."
            )
        if str(actual) != str(expected):
            raise CheckpointCompatibilityError(
                f"{label} mismatch on {ckpt_mode.value}: "
                f"checkpoint={actual!r} != expected={expected!r}."
            )

    if expected_fold_id is None or str(expected_fold_id).strip() == "":
        raise CheckpointCompatibilityError(
            f"{ckpt_mode.value} requires expected_fold_id to be supplied."
        )
    if str(ckpt.fold_id) != str(expected_fold_id):
        raise CheckpointCompatibilityError(
            f"Fold ID mismatch on {ckpt_mode.value}: "
            f"checkpoint={ckpt.fold_id!r} != expected={expected_fold_id!r}."
        )


def _validate_exact_deterministic_completeness(
    ckpt: TrainingCheckpointContract,
    *,
    target_device: str,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    grad_scaler: Any | None,
    sampler: Any | None,
    require_sampler_state: bool,
) -> None:
    """Enforce zero-compromise state completeness and device parity for exact resume."""
    src_kind = _device_kind(ckpt.source_device)
    dst_kind = _device_kind(target_device)
    if src_kind != dst_kind:
        raise CheckpointContractError(
            f"exact_deterministic_resume forbids cross-device restore "
            f"(checkpoint source_device={ckpt.source_device!r} vs target_device={target_device!r}); "
            "use ordinary_resume or warm_start for CPU<->CUDA transfers."
        )

    if optimizer is None or ckpt.optimizer_state_dict is None:
        raise CheckpointContractError(
            "exact_deterministic_resume requires both an optimizer instance and optimizer_state_dict."
        )
    if ckpt.cpu_rng_state is None:
        raise CheckpointContractError(
            "exact_deterministic_resume requires cpu_rng_state in checkpoint."
        )
    if ckpt.python_rng_state is None or ckpt.numpy_rng_state is None:
        raise CheckpointContractError(
            "exact_deterministic_resume requires python_rng_state and numpy_rng_state in checkpoint."
        )

    needs_sampler = (sampler is not None) or ckpt.has_sampler or bool(require_sampler_state)
    if needs_sampler and (not isinstance(ckpt.sampler_state, Mapping) or len(ckpt.sampler_state) == 0):
        raise CheckpointContractError(
            "exact_deterministic_resume requires a non-empty sampler_state dict "
            "(sampler passed, has_sampler=True at capture, or require_sampler_state=True)."
        )

    needs_scheduler = (scheduler is not None) or ckpt.has_scheduler
    if needs_scheduler and (scheduler is None or ckpt.scheduler_state_dict is None):
        raise CheckpointContractError(
            "exact_deterministic_resume requires both scheduler and scheduler_state_dict "
            "whenever a scheduler is active or was captured (has_scheduler=True)."
        )

    needs_scaler = (grad_scaler is not None) or ckpt.has_grad_scaler
    if needs_scaler and (grad_scaler is None or ckpt.grad_scaler_state_dict is None):
        raise CheckpointContractError(
            "exact_deterministic_resume requires both grad_scaler and grad_scaler_state_dict "
            "whenever a grad_scaler is active or was captured (has_grad_scaler=True)."
        )

    needs_cuda_rng = (dst_kind == "cuda") or ckpt.has_cuda_rng
    if needs_cuda_rng:
        if not ckpt.cuda_rng_states:
            raise CheckpointContractError(
                "exact_deterministic_resume requires cuda_rng_states for CUDA runs "
                "(target device is CUDA or has_cuda_rng=True at capture)."
            )
        if not torch.cuda.is_available():
            raise CheckpointContractError(
                "exact_deterministic_resume requires an active CUDA runtime to restore cuda_rng_states."
            )


def load_checkpoint_with_mode(
    checkpoint_path: Path | str,
    *,
    mode: CheckpointMode | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    grad_scaler: Any | None = None,
    sampler: Any | None = None,
    expected_config_fingerprint: str | None = None,
    expected_dataset_fingerprint: str | None = None,
    expected_split_fingerprint: str | None = None,
    expected_fold_id: int | str | None = None,
    expected_sha256: str | None = None,
    sidecar_path: Path | str | None = None,
    map_location: str | torch.device = "cpu",
    use_best_model_state: bool = False,
    use_best_weights: bool = False,
    require_sampler_state: bool = False,
) -> dict[str, Any]:
    """Verify SHA-256, load safely via weights_only=True, and restore strictly per CheckpointMode."""
    ckpt_mode = mode if isinstance(mode, CheckpointMode) else CheckpointMode(str(mode))
    effective_use_best = bool(use_best_model_state or use_best_weights)

    # Structural anti-mixing guard: NEVER pair best_model_state with optimizer_state_dict!
    if effective_use_best and optimizer is not None:
        raise CheckpointContractError(
            "Forbidden checkpoint mix: cannot pass use_best_model_state=True alongside an optimizer. "
            "best_model_state must NEVER be combined with latest optimizer_state_dict."
        )
    if effective_use_best and ckpt_mode in (
        CheckpointMode.ORDINARY_RESUME,
        CheckpointMode.EXACT_DETERMINISTIC_RESUME,
    ):
        raise CheckpointContractError(
            f"Forbidden checkpoint mix: {ckpt_mode.value} MUST always restore model_state_dict "
            "paired with optimizer_state_dict; use_best_model_state=True is only allowed in "
            "model_load or warm_start (with optimizer=None)."
        )

    # Step 1: Pre-load cryptographic SHA-256 and byte-size integrity gate.
    integrity = verify_checkpoint_integrity(
        checkpoint_path,
        expected_sha256=expected_sha256,
        sidecar_path=sidecar_path,
    )

    # Step 2: Safe trusted load via weights_only=True (zero arbitrary pickle execution).
    path = Path(checkpoint_path)
    try:
        raw_payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise CheckpointIntegrityError(
            f"Trusted weights_only=True load failed for '{path.name}': {exc}"
        ) from exc

    if not isinstance(raw_payload, Mapping):
        raise CheckpointIntegrityError(f"Checkpoint payload in '{path.name}' is not a mapping.")
    ckpt = TrainingCheckpointContract.from_payload(raw_payload)

    # Step 3: Resume fingerprint & fold verification.
    if ckpt_mode in (CheckpointMode.ORDINARY_RESUME, CheckpointMode.EXACT_DETERMINISTIC_RESUME):
        _validate_resume_fingerprints(
            ckpt,
            ckpt_mode=ckpt_mode,
            expected_config_fingerprint=expected_config_fingerprint,
            expected_dataset_fingerprint=expected_dataset_fingerprint,
            expected_split_fingerprint=expected_split_fingerprint,
            expected_fold_id=expected_fold_id,
        )

    # Step 4: Exact deterministic completeness & device parity gate (before mutating model/RNG!).
    target_device = _infer_model_device(model)
    if ckpt_mode == CheckpointMode.EXACT_DETERMINISTIC_RESUME:
        _validate_exact_deterministic_completeness(
            ckpt,
            target_device=target_device,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=grad_scaler,
            sampler=sampler,
            require_sampler_state=require_sampler_state,
        )

    # Step 5: Restore weights cleanly according to mode.
    if effective_use_best:
        if ckpt.best_model_state is None:
            raise CheckpointContractError(
                "use_best_model_state=True requested, but checkpoint has best_model_state=None."
            )
        weights_to_load = ckpt.best_model_state
    else:
        weights_to_load = ckpt.model_state_dict
    model.load_state_dict(weights_to_load)

    if ckpt_mode == CheckpointMode.MODEL_LOAD:
        return {
            "mode": ckpt_mode.value,
            "loaded_best_weights": effective_use_best,
            "source_epoch": ckpt.epoch,
            "source_global_step": ckpt.global_step,
            "source_device": ckpt.source_device,
            "target_device": target_device,
            "config_fingerprint": ckpt.config_fingerprint,
            "dataset_fingerprint": ckpt.dataset_fingerprint,
            "split_fingerprint": ckpt.split_fingerprint,
            "fold_id": ckpt.fold_id,
            "payload_sha256": integrity["payload_sha256"],
        }

    if ckpt_mode == CheckpointMode.WARM_START:
        return {
            "mode": ckpt_mode.value,
            "loaded_best_weights": effective_use_best,
            "epoch": 0,
            "global_step": 0,
            "source_device": ckpt.source_device,
            "target_device": target_device,
            "sampler_state": SamplerState().to_dict(),
            "early_stopping_state": EarlyStoppingState().to_dict(),
            "best_model_state": None,
            "source_config_fingerprint": ckpt.config_fingerprint,
            "source_dataset_fingerprint": ckpt.dataset_fingerprint,
            "source_split_fingerprint": ckpt.split_fingerprint,
            "source_fold_id": ckpt.fold_id,
            "payload_sha256": integrity["payload_sha256"],
        }

    # ORDINARY_RESUME or EXACT_DETERMINISTIC_RESUME
    if optimizer is not None and ckpt.optimizer_state_dict is not None:
        optimizer.load_state_dict(ckpt.optimizer_state_dict)
        _move_optimizer_state_to_device(optimizer, torch.device(target_device))
    if scheduler is not None and ckpt.scheduler_state_dict is not None:
        scheduler.load_state_dict(ckpt.scheduler_state_dict)
    if grad_scaler is not None and ckpt.grad_scaler_state_dict is not None:
        grad_scaler.load_state_dict(ckpt.grad_scaler_state_dict)
    if sampler is not None and hasattr(sampler, "load_state_dict"):
        sampler.load_state_dict(dict(ckpt.sampler_state))

    if ckpt_mode == CheckpointMode.EXACT_DETERMINISTIC_RESUME:
        restore_rng_states(
            cpu_rng_state=ckpt.cpu_rng_state,
            cuda_rng_states=ckpt.cuda_rng_states if _device_kind(target_device) == "cuda" else None,
            python_rng_state=ckpt.python_rng_state,
            numpy_rng_state=ckpt.numpy_rng_state,
        )

    return {
        "mode": ckpt_mode.value,
        "epoch": ckpt.epoch,
        "global_step": ckpt.global_step,
        "source_device": ckpt.source_device,
        "target_device": target_device,
        "sampler_state": dict(ckpt.sampler_state),
        "early_stopping_state": dict(ckpt.early_stopping_state),
        "best_model_state": ckpt.best_model_state,
        "config_fingerprint": ckpt.config_fingerprint,
        "dataset_fingerprint": ckpt.dataset_fingerprint,
        "split_fingerprint": ckpt.split_fingerprint,
        "fold_id": ckpt.fold_id,
        "rng_restored": ckpt_mode == CheckpointMode.EXACT_DETERMINISTIC_RESUME,
        "payload_sha256": integrity["payload_sha256"],
    }
