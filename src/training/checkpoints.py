"""Hardened four-mode PyTorch TrainingCheckpointContract v2.1.0 & GenerationCheckpointManager.

Phase 02.1 + Phase 03 (Task P03.11) invariants:
  1. Four explicit restore modes:
     - `model_load`: model weights only (supports `use_best_model_state=True`, CPU<->CUDA).
     - `warm_start`: model weights into fresh optimizer/scheduler at epoch=0 (supports
       `use_best_model_state=True` ONLY when `optimizer is None`, CPU<->CUDA).
     - `ordinary_resume`: model_state_dict paired with optimizer/scheduler/grad_scaler/
       epoch/global_step/last_completed_batch_idx/sampler_state/early_stopping_state/
       training_history/normalizer_state; requires & verifies config_fingerprint,
       dataset_fingerprint, split_fingerprint, and fold_id; allows cross-GPU (e.g. T4->L4)
       or CPU<->CUDA transitions and returns a structured `hardware_transition` audit log.
     - `exact_deterministic_resume`: strict completeness gate rejecting (`CheckpointContractError`)
       any missing optimizer/cpu_rng/python_rng/numpy_rng/sampler/scheduler/grad_scaler/
       cuda_rng state OR any hardware/precision mismatch (`device_kind`, `gpu_name`,
       `gpu_arch_sm`, `cuda_version`, `cudnn_version`, `precision_mode`). Never silently downgrades.
  2. Structural anti-mixing guard: forbids combining `use_best_model_state=True` with any
     `optimizer` or resume mode, and persists `best_inner_val.pt` with weights+metric+normalizer
     ONLY (zero optimizer/scheduler/scaler state) so `best` and `latest` can NEVER be mixed.
  3. Durable GenerationCheckpointManager: keeps >= 2 valid generations (`latest` + `previous`),
     commits `latest_manifest.json` LAST only after atomic `.pt` + `.sha256.json` verification,
     prunes older generations only AFTER new generation + manifest are verified, and falls back
     automatically to `previous` if `latest` is corrupted/truncated.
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
import re
from typing import Any, Mapping, Sequence

import numpy as np
import torch

CHECKPOINT_SCHEMA_VERSION: str = "2.1.0"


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


@dataclass(frozen=True)
class HardwareProvenance:
    """Explicit hardware & precision provenance enforcing the cross-GPU deterministic resume rule."""

    device_kind: str = "cpu"
    gpu_name: str = ""
    gpu_arch_sm: str = ""
    cuda_version: str = ""
    cudnn_version: str = ""
    torch_version: str = ""
    precision_mode: str = "fp32"

    def to_dict(self) -> dict[str, str]:
        return {
            "device_kind": str(self.device_kind),
            "gpu_name": str(self.gpu_name),
            "gpu_arch_sm": str(self.gpu_arch_sm),
            "cuda_version": str(self.cuda_version),
            "cudnn_version": str(self.cudnn_version),
            "torch_version": str(self.torch_version),
            "precision_mode": str(self.precision_mode),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> HardwareProvenance:
        if not payload:
            return cls()
        return cls(
            device_kind=str(payload.get("device_kind", "cpu")),
            gpu_name=str(payload.get("gpu_name", "")),
            gpu_arch_sm=str(payload.get("gpu_arch_sm", "")),
            cuda_version=str(payload.get("cuda_version", "")),
            cudnn_version=str(payload.get("cudnn_version", "")),
            torch_version=str(payload.get("torch_version", "")),
            precision_mode=str(payload.get("precision_mode", "fp32")),
        )

    @classmethod
    def capture_current(
        cls,
        device: str | torch.device = "cpu",
        *,
        precision_mode: str = "fp32",
    ) -> HardwareProvenance:
        dev_str = str(device).strip().lower()
        kind = "cuda" if dev_str.startswith("cuda") else ("cpu" if dev_str.startswith("cpu") else dev_str.split(":", 1)[0])
        gpu_name = ""
        gpu_arch_sm = ""
        cuda_ver = ""
        cudnn_ver = ""
        if kind == "cuda" and torch.cuda.is_available():
            try:
                dev_obj = torch.device(device)
                idx = dev_obj.index if dev_obj.index is not None else torch.cuda.current_device()
                props = torch.cuda.get_device_properties(idx)
                gpu_name = str(props.name)
                gpu_arch_sm = f"sm_{props.major}{props.minor}"
            except Exception:
                gpu_name = "unknown_cuda"
                gpu_arch_sm = "unknown_sm"
            cuda_ver = str(torch.version.cuda or "")
            cudnn_raw = torch.backends.cudnn.version()
            cudnn_ver = str(cudnn_raw) if cudnn_raw is not None else ""
        return cls(
            device_kind=kind,
            gpu_name=gpu_name,
            gpu_arch_sm=gpu_arch_sm,
            cuda_version=cuda_ver,
            cudnn_version=cudnn_ver,
            torch_version=str(torch.__version__),
            precision_mode=str(precision_mode),
        )


def compare_hardware_provenance(
    source: Mapping[str, Any] | HardwareProvenance | None,
    target: Mapping[str, Any] | HardwareProvenance | None,
) -> dict[str, Any]:
    """Compare hardware/precision provenance between checkpoint source and current runtime."""
    src_d = (
        source.to_dict()
        if isinstance(source, HardwareProvenance)
        else (HardwareProvenance.from_dict(source).to_dict() if source else {})
    )
    dst_d = (
        target.to_dict()
        if isinstance(target, HardwareProvenance)
        else (HardwareProvenance.from_dict(target).to_dict() if target else {})
    )
    if not src_d or not dst_d:
        return {"changed": False, "changed_fields": [], "from": src_d, "to": dst_d}

    keys_to_check = (
        "device_kind",
        "gpu_name",
        "gpu_arch_sm",
        "cuda_version",
        "cudnn_version",
        "precision_mode",
    )
    changed_fields = [k for k in keys_to_check if str(src_d.get(k, "")) != str(dst_d.get(k, ""))]
    return {
        "changed": bool(changed_fields),
        "changed_fields": changed_fields,
        "from": src_d,
        "to": dst_d,
    }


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
    last_completed_batch_idx: int = -1
    training_history: list[dict[str, Any]] = field(default_factory=list)
    hardware_provenance: dict[str, Any] = field(default_factory=dict)
    normalizer_state: dict[str, Any] | None = None
    is_best_weights_only: bool = False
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
        last_completed_batch_idx: int = -1,
        training_history: Sequence[Mapping[str, Any]] | None = None,
        hardware_provenance: HardwareProvenance | Mapping[str, Any] | None = None,
        precision_mode: str = "fp32",
        normalizer_state: Mapping[str, Any] | None = None,
        is_best_weights_only: bool = False,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> TrainingCheckpointContract:
        for fname, fval in (
            ("config_fingerprint", config_fingerprint),
            ("dataset_fingerprint", dataset_fingerprint),
            ("split_fingerprint", split_fingerprint),
        ):
            if not isinstance(fval, str) or not fval.strip():
                raise CheckpointContractError(f"{fname} must be a non-empty string at capture.")

        if is_best_weights_only and (
            optimizer is not None or scheduler is not None or grad_scaler is not None
        ):
            raise CheckpointContractError(
                "is_best_weights_only=True forbids attaching optimizer, scheduler, or grad_scaler states."
            )

        rng_states = capture_rng_states()
        src_device = _infer_model_device(model)
        hw_prov = (
            hardware_provenance.to_dict()
            if isinstance(hardware_provenance, HardwareProvenance)
            else (
                HardwareProvenance.from_dict(hardware_provenance).to_dict()
                if hardware_provenance is not None
                else HardwareProvenance.capture_current(src_device, precision_mode=precision_mode).to_dict()
            )
        )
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
        hist_clean = [_sanitize_to_cpu_primitives(dict(item)) for item in (training_history or ())]
        norm_clean = (
            _sanitize_to_cpu_primitives(dict(normalizer_state)) if normalizer_state is not None else None
        )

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
            last_completed_batch_idx=int(last_completed_batch_idx),
            training_history=hist_clean,
            hardware_provenance=_sanitize_to_cpu_primitives(hw_prov),
            normalizer_state=norm_clean,
            is_best_weights_only=bool(is_best_weights_only),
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
            "last_completed_batch_idx": int(self.last_completed_batch_idx),
            "cpu_rng_state": self.cpu_rng_state,
            "cuda_rng_states": self.cuda_rng_states,
            "python_rng_state": _serialize_python_rng_state(self.python_rng_state),
            "numpy_rng_state": _serialize_numpy_rng_state(self.numpy_rng_state),
            "sampler_state": dict(self.sampler_state),
            "early_stopping_state": dict(self.early_stopping_state),
            "best_model_state": self.best_model_state,
            "training_history": list(self.training_history),
            "hardware_provenance": dict(self.hardware_provenance),
            "normalizer_state": self.normalizer_state,
            "is_best_weights_only": bool(self.is_best_weights_only),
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
        hw_raw = payload.get("hardware_provenance")
        hw = dict(hw_raw) if isinstance(hw_raw, Mapping) else {}
        hist_raw = payload.get("training_history")
        hist = [dict(item) for item in hist_raw] if isinstance(hist_raw, list) else []
        norm_raw = payload.get("normalizer_state")
        norm = dict(norm_raw) if isinstance(norm_raw, Mapping) else None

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
            last_completed_batch_idx=int(payload.get("last_completed_batch_idx", -1)),
            training_history=hist,
            hardware_provenance=hw,
            normalizer_state=norm,
            is_best_weights_only=bool(payload.get("is_best_weights_only", False)),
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
            "last_completed_batch_idx": int(checkpoint.last_completed_batch_idx),
            "config_fingerprint": checkpoint.config_fingerprint,
            "dataset_fingerprint": checkpoint.dataset_fingerprint,
            "split_fingerprint": checkpoint.split_fingerprint,
            "fold_id": checkpoint.fold_id,
            "source_device": checkpoint.source_device,
            "hardware_provenance": dict(checkpoint.hardware_provenance),
            "is_best_weights_only": bool(checkpoint.is_best_weights_only),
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
    target_hardware_provenance: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    grad_scaler: Any | None,
    sampler: Any | None,
    require_sampler_state: bool,
) -> None:
    """Enforce zero-compromise state completeness and exact hardware/precision parity."""
    src_kind = _device_kind(ckpt.source_device)
    dst_kind = _device_kind(target_device)
    if src_kind != dst_kind:
        raise CheckpointContractError(
            f"exact_deterministic_resume forbids cross-device restore "
            f"(checkpoint source_device={ckpt.source_device!r} vs target_device={target_device!r}); "
            "use ordinary_resume or warm_start for CPU<->CUDA transfers."
        )

    if ckpt.hardware_provenance:
        hw_diff = compare_hardware_provenance(ckpt.hardware_provenance, target_hardware_provenance)
        if hw_diff["changed"]:
            raise CheckpointContractError(
                "exact_deterministic_resume forbids cross-GPU / hardware / precision transitions "
                f"(changed_fields={hw_diff['changed_fields']}, "
                f"from={hw_diff['from']}, to={hw_diff['to']}). "
                "Use ordinary_resume to continue training across GPU/CUDA/precision boundaries."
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
    current_hardware_provenance: HardwareProvenance | Mapping[str, Any] | None = None,
    precision_mode: str | None = None,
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
    path = Path(checkpoint_path)
    fell_back_from_corrupt_best = False
    try:
        integrity = verify_checkpoint_integrity(
            path,
            expected_sha256=expected_sha256,
            sidecar_path=sidecar_path,
        )
    except (FileNotFoundError, CheckpointIntegrityError):
        # Automatic mid-upload crash fallback for generation-backed best_inner_val.pt alias
        # ONLY when no explicit expected_sha256 or sidecar_path override was pinned.
        if (
            path.name == "best_inner_val.pt"
            and expected_sha256 is None
            and sidecar_path is None
            and path.parent.is_dir()
        ):
            fallback = resolve_latest_valid_best_checkpoint(path.parent)
            if fallback is not None and Path(fallback["path"]).name != "best_inner_val.pt":
                path = Path(fallback["path"])
                integrity = dict(fallback["integrity"])
                fell_back_from_corrupt_best = True
            else:
                raise
        else:
            raise

    # Step 2: Safe trusted load via weights_only=True (zero arbitrary pickle execution).
    try:
        raw_payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise CheckpointIntegrityError(
            f"Trusted weights_only=True load failed for '{path.name}': {exc}"
        ) from exc

    if not isinstance(raw_payload, Mapping):
        raise CheckpointIntegrityError(f"Checkpoint payload in '{path.name}' is not a mapping.")
    ckpt = TrainingCheckpointContract.from_payload(raw_payload)

    if ckpt.is_best_weights_only and ckpt_mode in (
        CheckpointMode.ORDINARY_RESUME,
        CheckpointMode.EXACT_DETERMINISTIC_RESUME,
    ):
        raise CheckpointContractError(
            f"Cannot perform {ckpt_mode.value} from best-weights-only checkpoint '{path.name}'. "
            "Use a generation checkpoint (gen_XXXXXX.pt) to resume training."
        )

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

    # Step 4: Resolve target hardware provenance & run exact completeness/hardware gate.
    target_device = _infer_model_device(model)
    ckpt_prec = str(ckpt.hardware_provenance.get("precision_mode", "fp32"))
    if current_hardware_provenance is not None:
        target_hw = (
            current_hardware_provenance.to_dict()
            if isinstance(current_hardware_provenance, HardwareProvenance)
            else HardwareProvenance.from_dict(current_hardware_provenance).to_dict()
        )
    else:
        target_hw = HardwareProvenance.capture_current(
            target_device,
            precision_mode=precision_mode if precision_mode is not None else ckpt_prec,
        ).to_dict()

    hw_transition = compare_hardware_provenance(ckpt.hardware_provenance, target_hw)

    if ckpt_mode == CheckpointMode.EXACT_DETERMINISTIC_RESUME:
        _validate_exact_deterministic_completeness(
            ckpt,
            target_device=target_device,
            target_hardware_provenance=target_hw,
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
            "is_best_weights_only": ckpt.is_best_weights_only,
            "resolved_checkpoint_path": str(path),
            "fell_back_from_corrupt_best": fell_back_from_corrupt_best,
            "source_epoch": ckpt.epoch,
            "source_global_step": ckpt.global_step,
            "source_device": ckpt.source_device,
            "target_device": target_device,
            "hardware_provenance": dict(ckpt.hardware_provenance),
            "hardware_transition": hw_transition,
            "normalizer_state": ckpt.normalizer_state,
            "config_fingerprint": ckpt.config_fingerprint,
            "dataset_fingerprint": ckpt.dataset_fingerprint,
            "split_fingerprint": ckpt.split_fingerprint,
            "fold_id": ckpt.fold_id,
            "extra_metadata": dict(ckpt.extra_metadata),
            "payload_sha256": integrity["payload_sha256"],
        }

    if ckpt_mode == CheckpointMode.WARM_START:
        return {
            "mode": ckpt_mode.value,
            "loaded_best_weights": effective_use_best,
            "resolved_checkpoint_path": str(path),
            "fell_back_from_corrupt_best": fell_back_from_corrupt_best,
            "epoch": 0,
            "global_step": 0,
            "last_completed_batch_idx": -1,
            "source_device": ckpt.source_device,
            "target_device": target_device,
            "hardware_provenance": dict(ckpt.hardware_provenance),
            "hardware_transition": hw_transition,
            "normalizer_state": ckpt.normalizer_state,
            "sampler_state": SamplerState().to_dict(),
            "early_stopping_state": EarlyStoppingState().to_dict(),
            "best_model_state": None,
            "training_history": [],
            "source_config_fingerprint": ckpt.config_fingerprint,
            "source_dataset_fingerprint": ckpt.dataset_fingerprint,
            "source_split_fingerprint": ckpt.split_fingerprint,
            "source_fold_id": ckpt.fold_id,
            "extra_metadata": dict(ckpt.extra_metadata),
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
        "last_completed_batch_idx": ckpt.last_completed_batch_idx,
        "source_device": ckpt.source_device,
        "target_device": target_device,
        "hardware_provenance": dict(ckpt.hardware_provenance),
        "hardware_transition": hw_transition,
        "normalizer_state": ckpt.normalizer_state,
        "training_history": list(ckpt.training_history),
        "sampler_state": dict(ckpt.sampler_state),
        "early_stopping_state": dict(ckpt.early_stopping_state),
        "best_model_state": ckpt.best_model_state,
        "config_fingerprint": ckpt.config_fingerprint,
        "dataset_fingerprint": ckpt.dataset_fingerprint,
        "split_fingerprint": ckpt.split_fingerprint,
        "fold_id": ckpt.fold_id,
        "rng_restored": ckpt_mode == CheckpointMode.EXACT_DETERMINISTIC_RESUME,
        "extra_metadata": dict(ckpt.extra_metadata),
        "payload_sha256": integrity["payload_sha256"],
    }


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


def _copy_bytes_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        with src.open("rb") as rfh, tmp.open("wb") as wfh:
            while True:
                blk = rfh.read(1024 * 1024)
                if not blk:
                    break
                wfh.write(blk)
            wfh.flush()
            os.fsync(wfh.fileno())
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


_GEN_FILE_RE = re.compile(r"^gen_(\d+)\.pt$")
_BEST_GEN_FILE_RE = re.compile(r"^best_gen_(\d+)\.pt$")


class GenerationCheckpointManager:
    """Durable multi-generation checkpoint manager with atomic manifest commit and best isolation.

    Invariants (Task P03.11 + P04.01):
      1. Retains at least `keep_generations >= 2` valid training generations (`latest` + `previous`).
      2. Writes `gen_XXXXXX.pt` + `.sha256.json` atomically -> verifies integrity -> atomically
         commits `latest_manifest.json` LAST -> only then prunes older generations.
      3. `resolve_latest_valid_checkpoint()` falls back cleanly to `previous` if `latest` is
         missing, truncated, or fails SHA-256 / `weights_only=True` verification.
      4. `save_best_inner_val()` persists generation-backed optimizer-free `best_gen_XXXXXX.pt`
         + `.sha256.json` (retaining `keep_best_generations >= 2`), updates backward-compatible
         `best_inner_val.pt` + sidecar, commits `best_manifest.json` LAST, and prunes older best
         generations only afterward. `resolve_latest_valid_best_checkpoint()` recovers cleanly
         if an upload/write aborts mid-flight between payload, sidecar, alias, and manifest.
    """

    def __init__(
        self,
        checkpoint_dir: Path | str,
        *,
        keep_generations: int = 2,
        keep_best_generations: int | None = None,
    ) -> None:
        if int(keep_generations) < 2:
            raise ValueError(f"keep_generations must be >= 2 (latest + previous), got {keep_generations}.")
        eff_keep_best = int(keep_generations) if keep_best_generations is None else int(keep_best_generations)
        if eff_keep_best < 2:
            raise ValueError(
                f"keep_best_generations must be >= 2 (latest + previous best), got {eff_keep_best}."
            )
        self.checkpoint_dir = Path(checkpoint_dir)
        self.keep_generations = int(keep_generations)
        self.keep_best_generations = eff_keep_best
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @property
    def latest_manifest_path(self) -> Path:
        return self.checkpoint_dir / "latest_manifest.json"

    @property
    def best_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "best_inner_val.pt"

    @property
    def best_manifest_path(self) -> Path:
        return self.checkpoint_dir / "best_manifest.json"

    def _generation_path(self, gen_id: int) -> Path:
        return self.checkpoint_dir / f"gen_{int(gen_id):06d}.pt"

    def _best_generation_path(self, best_gen_id: int) -> Path:
        return self.checkpoint_dir / f"best_gen_{int(best_gen_id):06d}.pt"

    def _read_best_manifest_raw(self) -> dict[str, Any] | None:
        if not self.best_manifest_path.is_file():
            return None
        try:
            data = json.loads(self.best_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _scan_best_generation_ids_desc(self) -> list[int]:
        ids: list[int] = []
        if not self.checkpoint_dir.is_dir():
            return ids
        for entry in self.checkpoint_dir.iterdir():
            m = _BEST_GEN_FILE_RE.match(entry.name)
            if m:
                ids.append(int(m.group(1)))
        return sorted(set(ids), reverse=True)

    def _next_best_generation_id(self) -> int:
        max_id = 0
        manifest = self._read_best_manifest_raw()
        if manifest is not None:
            raw_active = manifest.get("active_best_generation_id")
            if isinstance(raw_active, int):
                max_id = max(max_id, raw_active)
            for item in manifest.get("kept_best_generations", []):
                if isinstance(item, Mapping) and isinstance(item.get("generation_id"), int):
                    max_id = max(max_id, int(item["generation_id"]))
        scanned = self._scan_best_generation_ids_desc()
        if scanned:
            max_id = max(max_id, scanned[0])
        return max_id + 1

    def _read_latest_manifest_raw(self) -> dict[str, Any] | None:
        if not self.latest_manifest_path.is_file():
            return None
        try:
            data = json.loads(self.latest_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _scan_generation_ids_desc(self) -> list[int]:
        ids: list[int] = []
        if not self.checkpoint_dir.is_dir():
            return ids
        for entry in self.checkpoint_dir.iterdir():
            m = _GEN_FILE_RE.match(entry.name)
            if m:
                ids.append(int(m.group(1)))
        return sorted(set(ids), reverse=True)

    def _next_generation_id(self) -> int:
        max_id = 0
        manifest = self._read_latest_manifest_raw()
        if manifest is not None:
            raw_latest = manifest.get("latest_generation_id")
            if isinstance(raw_latest, int):
                max_id = max(max_id, raw_latest)
            for item in manifest.get("generations", []):
                if isinstance(item, Mapping) and isinstance(item.get("generation_id"), int):
                    max_id = max(max_id, int(item["generation_id"]))
        scanned = self._scan_generation_ids_desc()
        if scanned:
            max_id = max(max_id, scanned[0])
        return max_id + 1

    def save_generation(
        self,
        checkpoint: TrainingCheckpointContract,
        *,
        reason: str = "epoch_end",
    ) -> dict[str, Any]:
        """Atomically save a new generation, commit latest_manifest.json LAST, then prune old ones."""
        if checkpoint.is_best_weights_only:
            raise CheckpointContractError(
                "save_generation requires a resumable training checkpoint, not best_weights_only."
            )

        gen_id = self._next_generation_id()
        gen_path = self._generation_path(gen_id)
        sidecar = save_checkpoint_atomic(checkpoint, gen_path)

        # Verify on-disk artifact before updating manifest pointer.
        verify_checkpoint_integrity(gen_path, expected_sha256=sidecar["payload_sha256"])

        existing = self._read_latest_manifest_raw()
        prev_entries: list[dict[str, Any]] = []
        if existing is not None and isinstance(existing.get("generations"), list):
            for entry in existing["generations"]:
                if isinstance(entry, Mapping) and int(entry.get("generation_id", -1)) != gen_id:
                    prev_entries.append(dict(entry))

        new_entry = {
            "generation_id": gen_id,
            "checkpoint_file": gen_path.name,
            "sidecar_file": checkpoint_sha256_sidecar_path(gen_path).name,
            "payload_sha256": sidecar["payload_sha256"],
            "byte_size": sidecar["byte_size"],
            "epoch": int(checkpoint.epoch),
            "global_step": int(checkpoint.global_step),
            "last_completed_batch_idx": int(checkpoint.last_completed_batch_idx),
            "reason": str(reason),
            "saved_utc": checkpoint.saved_utc,
        }
        all_entries = [new_entry] + sorted(
            prev_entries,
            key=lambda e: int(e.get("generation_id", 0)),
            reverse=True,
        )
        kept_entries = all_entries[: self.keep_generations]
        prune_entries = all_entries[self.keep_generations :]

        manifest_payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "latest_generation_id": gen_id,
            "latest_checkpoint": gen_path.name,
            "latest_sha256": sidecar["payload_sha256"],
            "keep_generations": self.keep_generations,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "generations": kept_entries,
        }
        # Commit latest_manifest.json LAST after new generation is verified.
        _write_json_atomic(self.latest_manifest_path, manifest_payload)

        # Prune older generations ONLY AFTER new generation & manifest are committed.
        kept_ids = {int(e["generation_id"]) for e in kept_entries}
        pruned_files: list[str] = []
        for old in prune_entries:
            old_id = int(old.get("generation_id", -1))
            if old_id in kept_ids or old_id < 1:
                continue
            old_path = self._generation_path(old_id)
            old_sidecar = checkpoint_sha256_sidecar_path(old_path)
            if old_path.exists():
                old_path.unlink(missing_ok=True)
                pruned_files.append(old_path.name)
            if old_sidecar.exists():
                old_sidecar.unlink(missing_ok=True)

        # Also clean any stray older gen_*.pt outside kept_ids (leaving >= keep_generations intact).
        for gid in self._scan_generation_ids_desc():
            if gid not in kept_ids and gid < min(kept_ids):
                p = self._generation_path(gid)
                p.unlink(missing_ok=True)
                checkpoint_sha256_sidecar_path(p).unlink(missing_ok=True)

        return {
            "generation_id": gen_id,
            "path": gen_path,
            "sidecar": sidecar,
            "manifest_path": self.latest_manifest_path,
            "kept_generation_ids": sorted(kept_ids, reverse=True),
            "pruned_files": pruned_files,
        }

    def resolve_latest_valid_checkpoint(self) -> dict[str, Any] | None:
        """Resolve newest cryptographically valid generation, falling back to previous if corrupt."""
        candidates: list[tuple[int, Path, str | None]] = []
        seen_ids: set[int] = set()

        manifest = self._read_latest_manifest_raw()
        if manifest is not None and isinstance(manifest.get("generations"), list):
            for entry in sorted(
                manifest["generations"],
                key=lambda e: int(e.get("generation_id", 0)) if isinstance(e, Mapping) else 0,
                reverse=True,
            ):
                if not isinstance(entry, Mapping):
                    continue
                gid = int(entry.get("generation_id", 0))
                fname = str(entry.get("checkpoint_file", ""))
                exp_sha = entry.get("payload_sha256")
                if gid > 0 and fname and gid not in seen_ids:
                    seen_ids.add(gid)
                    candidates.append(
                        (gid, self.checkpoint_dir / fname, str(exp_sha) if isinstance(exp_sha, str) else None)
                    )

        for gid in self._scan_generation_ids_desc():
            if gid not in seen_ids:
                seen_ids.add(gid)
                candidates.append((gid, self._generation_path(gid), None))

        if not candidates:
            return None

        corrupt_candidates: list[dict[str, Any]] = []
        for idx, (gid, path, exp_sha) in enumerate(candidates):
            try:
                integrity = verify_checkpoint_integrity(path, expected_sha256=exp_sha)
                raw = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(raw, Mapping):
                    raise CheckpointIntegrityError("Payload is not a mapping.")
                TrainingCheckpointContract.from_payload(raw)
                return {
                    "generation_id": gid,
                    "path": path,
                    "integrity": integrity,
                    "fell_back_from_corrupt": idx > 0 and len(corrupt_candidates) > 0,
                    "corrupt_candidates": corrupt_candidates,
                }
            except (FileNotFoundError, CheckpointContractError, RuntimeError, ValueError, OSError) as exc:
                corrupt_candidates.append(
                    {"generation_id": gid, "path": str(path), "error": f"{type(exc).__name__}: {exc}"}
                )

        raise CheckpointIntegrityError(
            f"All {len(candidates)} candidate generation checkpoints in '{self.checkpoint_dir}' "
            f"failed integrity verification: {corrupt_candidates}"
        )

    def save_best_inner_val(
        self,
        *,
        model: torch.nn.Module,
        epoch: int,
        global_step: int,
        inner_val_loss: float,
        config_fingerprint: str,
        dataset_fingerprint: str,
        split_fingerprint: str,
        fold_id: int | str,
        precision_mode: str = "fp32",
        hardware_provenance: HardwareProvenance | Mapping[str, Any] | None = None,
        normalizer_state: Mapping[str, Any] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save generation-backed optimizer-free best checkpoint (`best_gen_XXXXXX.pt` + alias).

        Commit protocol (Task P04.01):
          1. Atomically write & verify `best_gen_XXXXXX.pt` + `.sha256.json` FIRST.
          2. Atomically copy verified payload to `best_inner_val.pt` + `.sha256.json` for CLI compat.
          3. Commit `best_manifest.json` (`active_best_file`, `payload_sha256`, `kept_best_generations`) LAST.
          4. Prune older `best_gen_*.pt` generations only AFTER manifest commit, keeping `>= 2`.
        """
        meta = dict(extra_metadata or {})
        meta["best_selection_role"] = "inner_validation"
        meta["inner_val_loss"] = float(inner_val_loss)
        model_sd = _clone_state_dict_to_cpu(model.state_dict()) or {}
        ckpt = TrainingCheckpointContract.capture(
            model=model,
            optimizer=None,
            scheduler=None,
            grad_scaler=None,
            epoch=int(epoch),
            global_step=int(global_step),
            config_fingerprint=config_fingerprint,
            dataset_fingerprint=dataset_fingerprint,
            split_fingerprint=split_fingerprint,
            fold_id=fold_id,
            best_model_state=model_sd,
            last_completed_batch_idx=-1,
            hardware_provenance=hardware_provenance,
            precision_mode=precision_mode,
            normalizer_state=normalizer_state,
            is_best_weights_only=True,
            extra_metadata=meta,
        )

        best_gen_id = self._next_best_generation_id()
        best_gen_path = self._best_generation_path(best_gen_id)
        best_gen_sidecar = save_checkpoint_atomic(ckpt, best_gen_path)
        verify_checkpoint_integrity(
            best_gen_path,
            expected_sha256=best_gen_sidecar["payload_sha256"],
        )

        # Update backward-compatible alias `best_inner_val.pt` + sidecar with identical bytes/SHA-256.
        _copy_bytes_atomic(best_gen_path, self.best_checkpoint_path)
        alias_sidecar = dict(best_gen_sidecar)
        alias_sidecar["checkpoint_file"] = self.best_checkpoint_path.name
        alias_sidecar["active_best_generation_id"] = best_gen_id
        alias_sidecar["active_best_file"] = best_gen_path.name
        _write_json_atomic(checkpoint_sha256_sidecar_path(self.best_checkpoint_path), alias_sidecar)
        verify_checkpoint_integrity(
            self.best_checkpoint_path,
            expected_sha256=best_gen_sidecar["payload_sha256"],
        )

        existing = self._read_best_manifest_raw()
        prev_entries: list[dict[str, Any]] = []
        if existing is not None and isinstance(existing.get("kept_best_generations"), list):
            for entry in existing["kept_best_generations"]:
                if isinstance(entry, Mapping) and int(entry.get("generation_id", -1)) != best_gen_id:
                    prev_entries.append(dict(entry))

        new_entry = {
            "generation_id": best_gen_id,
            "checkpoint_file": best_gen_path.name,
            "sidecar_file": checkpoint_sha256_sidecar_path(best_gen_path).name,
            "payload_sha256": best_gen_sidecar["payload_sha256"],
            "byte_size": best_gen_sidecar["byte_size"],
            "epoch": int(epoch),
            "global_step": int(global_step),
            "inner_val_loss": float(inner_val_loss),
            "saved_utc": ckpt.saved_utc,
        }
        all_entries = [new_entry] + sorted(
            prev_entries,
            key=lambda e: int(e.get("generation_id", 0)),
            reverse=True,
        )
        kept_entries = all_entries[: self.keep_best_generations]
        prune_entries = all_entries[self.keep_best_generations :]

        best_manifest = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "active_best_generation_id": best_gen_id,
            "active_best_file": best_gen_path.name,
            "active_best_sidecar_file": checkpoint_sha256_sidecar_path(best_gen_path).name,
            "checkpoint_file": self.best_checkpoint_path.name,
            "sidecar_file": checkpoint_sha256_sidecar_path(self.best_checkpoint_path).name,
            "payload_sha256": best_gen_sidecar["payload_sha256"],
            "byte_size": best_gen_sidecar["byte_size"],
            "epoch": int(epoch),
            "global_step": int(global_step),
            "inner_val_loss": float(inner_val_loss),
            "best_selection_role": "inner_validation",
            "is_best_weights_only": True,
            "keep_best_generations": self.keep_best_generations,
            "kept_best_generations": kept_entries,
            "saved_utc": ckpt.saved_utc,
        }
        # Commit best_manifest.json LAST after both generation and alias payloads verify!
        _write_json_atomic(self.best_manifest_path, best_manifest)

        # Prune older best generations ONLY AFTER best_manifest.json is committed.
        kept_ids = {int(e["generation_id"]) for e in kept_entries}
        pruned_files: list[str] = []
        for old in prune_entries:
            old_id = int(old.get("generation_id", -1))
            if old_id in kept_ids or old_id < 1:
                continue
            old_path = self._best_generation_path(old_id)
            old_sc = checkpoint_sha256_sidecar_path(old_path)
            if old_path.exists():
                old_path.unlink(missing_ok=True)
                pruned_files.append(old_path.name)
            if old_sc.exists():
                old_sc.unlink(missing_ok=True)

        for gid in self._scan_best_generation_ids_desc():
            if gid not in kept_ids and gid < min(kept_ids):
                p = self._best_generation_path(gid)
                p.unlink(missing_ok=True)
                checkpoint_sha256_sidecar_path(p).unlink(missing_ok=True)

        return {
            "path": self.best_checkpoint_path,
            "active_best_path": best_gen_path,
            "active_best_sidecar_path": checkpoint_sha256_sidecar_path(best_gen_path),
            "best_generation_id": best_gen_id,
            "kept_best_generation_ids": sorted(kept_ids, reverse=True),
            "pruned_best_files": pruned_files,
            "sidecar": alias_sidecar,
            "manifest_path": self.best_manifest_path,
            "inner_val_loss": float(inner_val_loss),
        }

    def resolve_latest_valid_best_checkpoint(
        self,
        *,
        repair_alias: bool = False,
    ) -> dict[str, Any] | None:
        """Resolve newest cryptographically valid best checkpoint across `best_gen_*` & alias.

        Handles mid-upload / mid-write interruptions cleanly:
          - If `best_inner_val.pt` was overwritten (`sha_new`) before its sidecar or `best_manifest.json`
            (`sha_old`), falls back to the verified `active_best_file` / previous `best_gen_*`.
          - If the newest `best_gen_XXXXXX.pt` is corrupt, missing its sidecar, or truncated,
            falls back to the previous verified `best_gen_*` generation.
          - When `repair_alias=True`, atomically repairs `best_inner_val.pt` + `.sha256.json`
            from the resolved verified generation if the alias is missing or mismatched.
        """
        candidates: list[tuple[int, Path, str | None]] = []
        seen_names: set[str] = set()

        manifest = self._read_best_manifest_raw()
        if manifest is not None:
            active_file = manifest.get("active_best_file")
            active_gid = manifest.get("active_best_generation_id")
            active_sha = manifest.get("payload_sha256")
            if isinstance(active_file, str) and active_file and active_file not in seen_names:
                seen_names.add(active_file)
                gid_val = int(active_gid) if isinstance(active_gid, int) else 0
                candidates.append(
                    (
                        gid_val,
                        self.checkpoint_dir / active_file,
                        str(active_sha) if isinstance(active_sha, str) and len(active_sha) == 64 else None,
                    )
                )

            raw_kept = manifest.get("kept_best_generations")
            if isinstance(raw_kept, list):
                for entry in sorted(
                    raw_kept,
                    key=lambda e: int(e.get("generation_id", 0)) if isinstance(e, Mapping) else 0,
                    reverse=True,
                ):
                    if not isinstance(entry, Mapping):
                        continue
                    fname = str(entry.get("checkpoint_file", ""))
                    gid_val = int(entry.get("generation_id", 0))
                    exp_sha = entry.get("payload_sha256")
                    if fname and fname not in seen_names:
                        seen_names.add(fname)
                        candidates.append(
                            (
                                gid_val,
                                self.checkpoint_dir / fname,
                                str(exp_sha) if isinstance(exp_sha, str) and len(exp_sha) == 64 else None,
                            )
                        )

        # Also scan on-disk `best_gen_*.pt` newest -> oldest (handles missing/corrupt manifest).
        for gid in self._scan_best_generation_ids_desc():
            p = self._best_generation_path(gid)
            if p.name not in seen_names:
                seen_names.add(p.name)
                candidates.append((gid, p, None))

        # Finally check legacy standalone `best_inner_val.pt` if present.
        if self.best_checkpoint_path.is_file() and self.best_checkpoint_path.name not in seen_names:
            seen_names.add(self.best_checkpoint_path.name)
            legacy_sha: str | None = None
            if manifest is not None and not manifest.get("active_best_file"):
                raw_sha = manifest.get("payload_sha256")
                if isinstance(raw_sha, str) and len(raw_sha) == 64:
                    legacy_sha = raw_sha
            candidates.append((0, self.best_checkpoint_path, legacy_sha))

        if not candidates:
            return None

        # Detect whether alias `best_inner_val.pt` itself is currently corrupt/desynced.
        alias_corrupt = False
        if self.best_checkpoint_path.is_file():
            try:
                verify_checkpoint_integrity(self.best_checkpoint_path)
            except (FileNotFoundError, CheckpointContractError, OSError):
                alias_corrupt = True

        corrupt_candidates: list[dict[str, Any]] = []
        for idx, (gid, path, exp_sha) in enumerate(candidates):
            try:
                integrity = verify_checkpoint_integrity(path, expected_sha256=exp_sha)
                raw = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(raw, Mapping):
                    raise CheckpointIntegrityError("Best checkpoint payload is not a mapping.")
                ckpt = TrainingCheckpointContract.from_payload(raw)
                if not ckpt.is_best_weights_only:
                    raise CheckpointIntegrityError(
                        f"Candidate best checkpoint '{path.name}' is not marked is_best_weights_only=True."
                    )

                alias_repaired = False
                if repair_alias and path.name != self.best_checkpoint_path.name:
                    need_repair = alias_corrupt or (not self.best_checkpoint_path.is_file())
                    if not need_repair:
                        try:
                            alias_int = verify_checkpoint_integrity(self.best_checkpoint_path)
                            if alias_int["payload_sha256"] != integrity["payload_sha256"]:
                                need_repair = True
                        except Exception:
                            need_repair = True
                    if need_repair:
                        _copy_bytes_atomic(path, self.best_checkpoint_path)
                        sc_src = dict(integrity.get("sidecar") or {})
                        sc_src["checkpoint_file"] = self.best_checkpoint_path.name
                        sc_src["payload_sha256"] = integrity["payload_sha256"]
                        sc_src["sha256"] = integrity["payload_sha256"]
                        sc_src["byte_size"] = integrity["byte_size"]
                        sc_src["active_best_generation_id"] = gid
                        sc_src["active_best_file"] = path.name
                        _write_json_atomic(
                            checkpoint_sha256_sidecar_path(self.best_checkpoint_path),
                            sc_src,
                        )
                        alias_repaired = True

                return {
                    "generation_id": gid,
                    "path": path,
                    "integrity": integrity,
                    "fell_back_from_corrupt": (idx > 0 and len(corrupt_candidates) > 0) or alias_corrupt,
                    "alias_was_corrupt": alias_corrupt,
                    "alias_repaired": alias_repaired,
                    "corrupt_candidates": corrupt_candidates,
                }
            except (FileNotFoundError, CheckpointContractError, RuntimeError, ValueError, OSError) as exc:
                corrupt_candidates.append(
                    {"generation_id": gid, "path": str(path), "error": f"{type(exc).__name__}: {exc}"}
                )

        raise CheckpointIntegrityError(
            f"All {len(candidates)} candidate best checkpoints in '{self.checkpoint_dir}' "
            f"failed integrity verification: {corrupt_candidates}"
        )


def resolve_latest_valid_best_checkpoint(
    checkpoint_dir: Path | str,
    *,
    repair_alias: bool = False,
) -> dict[str, Any] | None:
    """Resolve the newest cryptographically valid best checkpoint in `checkpoint_dir`."""
    mgr = GenerationCheckpointManager(checkpoint_dir)
    return mgr.resolve_latest_valid_best_checkpoint(repair_alias=repair_alias)
