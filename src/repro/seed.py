"""Centralized, domain-isolated deterministic RNG & seed management (Task P02.01).

Guarantees:
  - Zero scattered hardcoded seeds; single configurable SeedConfig (default master_seed=42).
  - Strict separation of split_seed from train_seed (mutating train_seed never alters
    split/fold manifests).
  - Cryptographic BLAKE2b-128 entropy derivation from explicit stable tuples fed into
    numpy.random.SeedSequence (never uses Python's randomized built-in hash()).
  - Independent streams per (domain, patient_id, fold_id, component_id, epoch, sample_id,
    draw_idx): Fold k's RNG never depends on how many random numbers Fold 0..k-1 drew.
  - Stateless per-(epoch, sample_id, draw_idx) augmentation RNG: varies across epochs,
    bit-identical regardless of DataLoader num_workers.
  - Auditable JSON SeedManifest export.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Iterator, Mapping

import numpy as np

DEFAULT_MASTER_SEED: int = 42
SEED_MANIFEST_SCHEMA_VERSION: str = "1.0.0"


class RNGDomain(str, Enum):
    """Explicit RNG domains isolating split, training, loader, and feature streams."""

    DATA_SPLIT = "data_split"
    FOLD = "fold"
    MODEL_INIT = "model_init"
    DROPOUT = "dropout"
    DATALOADER_WORKER = "dataloader_worker"
    SAMPLING = "sampling"
    BATCH_SHUFFLE = "batch_shuffle"
    AUGMENTATION = "augmentation"
    FEATURE_EXTRACTION = "feature_extraction"
    PYTHON_STDLIB = "python_stdlib"
    NUMPY_LEGACY = "numpy_legacy"
    TORCH_CPU = "torch_cpu"
    TORCH_CUDA = "torch_cuda"


# Domains governed strictly by split_seed (invariant to train_seed changes).
_SPLIT_GOVERNED_DOMAINS: frozenset[RNGDomain] = frozenset({RNGDomain.DATA_SPLIT})


def _normalize_domain(domain: RNGDomain | str) -> str:
    if isinstance(domain, RNGDomain):
        return domain.value
    text = str(domain).strip()
    if not text:
        raise ValueError("RNG domain must be a non-empty string or RNGDomain.")
    return text


def derive_entropy_128(
    base_seed: int,
    domain: RNGDomain | str,
    *,
    patient_id: str = "",
    fold_id: int | str = "",
    component_id: str = "",
    epoch: int = 0,
    sample_id: int | str = "",
    draw_idx: int = 0,
) -> int:
    """Derive a stable 128-bit unsigned integer via BLAKE2b from an explicit tuple.

    Never uses Python's built-in hash(), so outputs are identical across Python
    processes, OSes, and PYTHONHASHSEED values.
    """
    payload = json.dumps(
        [
            int(base_seed),
            _normalize_domain(domain),
            str(patient_id),
            str(fold_id),
            str(component_id),
            int(epoch),
            str(sample_id),
            int(draw_idx),
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=16, person=b"eeg_seiz_seedv1").digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def derive_seed_sequence(
    base_seed: int,
    domain: RNGDomain | str,
    *,
    patient_id: str = "",
    fold_id: int | str = "",
    component_id: str = "",
    epoch: int = 0,
    sample_id: int | str = "",
    draw_idx: int = 0,
) -> np.random.SeedSequence:
    """Create a numpy.random.SeedSequence seeded by 128-bit BLAKE2b entropy."""
    entropy = derive_entropy_128(
        base_seed,
        domain,
        patient_id=patient_id,
        fold_id=fold_id,
        component_id=component_id,
        epoch=epoch,
        sample_id=sample_id,
        draw_idx=draw_idx,
    )
    return np.random.SeedSequence(entropy=entropy)


def derive_seed_uint32(
    base_seed: int,
    domain: RNGDomain | str,
    *,
    patient_id: str = "",
    fold_id: int | str = "",
    component_id: str = "",
    epoch: int = 0,
    sample_id: int | str = "",
    draw_idx: int = 0,
) -> int:
    """Derive a deterministic 32-bit unsigned integer seed via SeedSequence."""
    seq = derive_seed_sequence(
        base_seed,
        domain,
        patient_id=patient_id,
        fold_id=fold_id,
        component_id=component_id,
        epoch=epoch,
        sample_id=sample_id,
        draw_idx=draw_idx,
    )
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def derive_seed_uint64(
    base_seed: int,
    domain: RNGDomain | str,
    *,
    patient_id: str = "",
    fold_id: int | str = "",
    component_id: str = "",
    epoch: int = 0,
    sample_id: int | str = "",
    draw_idx: int = 0,
) -> int:
    """Derive a deterministic 63-bit non-negative integer seed (safe for torch.manual_seed)."""
    seq = derive_seed_sequence(
        base_seed,
        domain,
        patient_id=patient_id,
        fold_id=fold_id,
        component_id=component_id,
        epoch=epoch,
        sample_id=sample_id,
        draw_idx=draw_idx,
    )
    # Mask to 63 bits so signed int64 consumers (PyTorch manual_seed) never overflow.
    return int(seq.generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)


@dataclass(frozen=True)
class SeedConfig:
    """Top-level seed configuration decoupling split_seed from train_seed."""

    master_seed: int = DEFAULT_MASTER_SEED
    split_seed: int | None = None
    train_seed: int | None = None

    def __post_init__(self) -> None:
        if int(self.master_seed) < 0:
            raise ValueError(f"master_seed must be >= 0, got {self.master_seed}")
        if self.split_seed is not None and int(self.split_seed) < 0:
            raise ValueError(f"split_seed must be >= 0, got {self.split_seed}")
        if self.train_seed is not None and int(self.train_seed) < 0:
            raise ValueError(f"train_seed must be >= 0, got {self.train_seed}")

    @property
    def effective_split_seed(self) -> int:
        return int(self.split_seed if self.split_seed is not None else self.master_seed)

    @property
    def effective_train_seed(self) -> int:
        return int(self.train_seed if self.train_seed is not None else self.master_seed)

    def to_dict(self) -> dict[str, int]:
        return {
            "master_seed": int(self.master_seed),
            "split_seed": self.effective_split_seed,
            "train_seed": self.effective_train_seed,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> SeedConfig:
        master = int(payload.get("master_seed", DEFAULT_MASTER_SEED))
        split_raw = payload.get("split_seed", None)
        train_raw = payload.get("train_seed", None)
        return cls(
            master_seed=master,
            split_seed=None if split_raw is None else int(split_raw),
            train_seed=None if train_raw is None else int(train_raw),
        )


@dataclass(frozen=True)
class SeedStreamRecord:
    """Auditable record of a derived RNG stream."""

    domain: str
    base_seed: int
    patient_id: str
    fold_id: str
    component_id: str
    epoch: int
    sample_id: str
    draw_idx: int
    entropy_hex_128: str
    seed_u32: int
    seed_u63: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "base_seed": self.base_seed,
            "patient_id": self.patient_id,
            "fold_id": self.fold_id,
            "component_id": self.component_id,
            "epoch": self.epoch,
            "sample_id": self.sample_id,
            "draw_idx": self.draw_idx,
            "entropy_hex_128": self.entropy_hex_128,
            "seed_u32": self.seed_u32,
            "seed_u63": self.seed_u63,
        }


@dataclass(frozen=True)
class SeedManifest:
    """Serializable audit manifest of all seed streams materialized in a run."""

    schema_version: str
    master_seed: int
    split_seed: int
    train_seed: int
    pythonhashseed_env: str | None
    streams: tuple[SeedStreamRecord, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "schema_version": self.schema_version,
            "master_seed": self.master_seed,
            "split_seed": self.split_seed,
            "train_seed": self.train_seed,
            "pythonhashseed_env": self.pythonhashseed_env,
            "n_streams": len(self.streams),
            "streams": [s.to_dict() for s in self.streams],
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        body["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
        return body

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path


@dataclass(frozen=True)
class WorkerInitFn:
    """Picklable DataLoader worker_init_fn compatible with Windows spawn multiprocessing."""

    train_seed: int
    patient_id: str = ""
    fold_id: int | str = ""
    epoch: int = 0

    def __call__(self, worker_id: int) -> None:
        u32 = derive_seed_uint32(
            self.train_seed,
            RNGDomain.DATALOADER_WORKER,
            patient_id=self.patient_id,
            fold_id=self.fold_id,
            component_id=f"worker_{worker_id}",
            epoch=self.epoch,
        )
        u63 = derive_seed_uint64(
            self.train_seed,
            RNGDomain.DATALOADER_WORKER,
            patient_id=self.patient_id,
            fold_id=self.fold_id,
            component_id=f"worker_{worker_id}",
            epoch=self.epoch,
        )
        random.seed(u32)
        np.random.seed(u32)
        try:
            import torch

            torch.manual_seed(u63)
        except ImportError:
            pass


class SeedManager:
    """Central authority for all RNG streams across splitting, preprocessing, and training."""

    def __init__(self, config: SeedConfig | None = None, *, record_streams: bool = True) -> None:
        self.config = config if config is not None else SeedConfig()
        self._record_streams = record_streams
        self._records: list[SeedStreamRecord] = []
        self._seen_keys: set[tuple[Any, ...]] = set()

    @classmethod
    def from_master_seed(
        cls,
        master_seed: int = DEFAULT_MASTER_SEED,
        *,
        split_seed: int | None = None,
        train_seed: int | None = None,
    ) -> SeedManager:
        return cls(
            SeedConfig(master_seed=master_seed, split_seed=split_seed, train_seed=train_seed)
        )

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> SeedManager:
        import yaml

        data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        seed_section = data.get("reproducibility", data)
        return cls(SeedConfig.from_mapping(seed_section))

    def _base_seed_for(self, domain: RNGDomain | str, explicit_base: int | None = None) -> int:
        if explicit_base is not None:
            return int(explicit_base)
        if isinstance(domain, RNGDomain) and domain in _SPLIT_GOVERNED_DOMAINS:
            return self.config.effective_split_seed
        if isinstance(domain, str) and domain.strip() == RNGDomain.DATA_SPLIT.value:
            return self.config.effective_split_seed
        return self.config.effective_train_seed

    def _derive_record(
        self,
        domain: RNGDomain | str,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        component_id: str = "",
        epoch: int = 0,
        sample_id: int | str = "",
        draw_idx: int = 0,
        explicit_base: int | None = None,
    ) -> tuple[SeedStreamRecord, np.random.SeedSequence]:
        dom_str = _normalize_domain(domain)
        base = self._base_seed_for(domain, explicit_base=explicit_base)
        entropy = derive_entropy_128(
            base,
            dom_str,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
            sample_id=sample_id,
            draw_idx=draw_idx,
        )
        seq = np.random.SeedSequence(entropy=entropy)
        u32 = int(seq.generate_state(1, dtype=np.uint32)[0])
        u63 = int(seq.generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)
        rec = SeedStreamRecord(
            domain=dom_str,
            base_seed=base,
            patient_id=str(patient_id),
            fold_id=str(fold_id),
            component_id=str(component_id),
            epoch=int(epoch),
            sample_id=str(sample_id),
            draw_idx=int(draw_idx),
            entropy_hex_128=f"{entropy:032x}",
            seed_u32=u32,
            seed_u63=u63,
        )
        if self._record_streams:
            key = (
                rec.domain,
                rec.base_seed,
                rec.patient_id,
                rec.fold_id,
                rec.component_id,
                rec.epoch,
                rec.sample_id,
                rec.draw_idx,
            )
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                self._records.append(rec)
        return rec, seq

    def seed_int32(
        self,
        domain: RNGDomain | str,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        component_id: str = "",
        epoch: int = 0,
        sample_id: int | str = "",
        draw_idx: int = 0,
    ) -> int:
        rec, _ = self._derive_record(
            domain,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
            sample_id=sample_id,
            draw_idx=draw_idx,
        )
        return rec.seed_u32

    def seed_int63(
        self,
        domain: RNGDomain | str,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        component_id: str = "",
        epoch: int = 0,
        sample_id: int | str = "",
        draw_idx: int = 0,
    ) -> int:
        rec, _ = self._derive_record(
            domain,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
            sample_id=sample_id,
            draw_idx=draw_idx,
        )
        return rec.seed_u63

    def python_rng(
        self,
        domain: RNGDomain | str = RNGDomain.PYTHON_STDLIB,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        component_id: str = "",
        epoch: int = 0,
        sample_id: int | str = "",
        draw_idx: int = 0,
    ) -> random.Random:
        rec, _ = self._derive_record(
            domain,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
            sample_id=sample_id,
            draw_idx=draw_idx,
        )
        return random.Random(rec.seed_u63)

    def numpy_generator(
        self,
        domain: RNGDomain | str,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        component_id: str = "",
        epoch: int = 0,
        sample_id: int | str = "",
        draw_idx: int = 0,
    ) -> np.random.Generator:
        _, seq = self._derive_record(
            domain,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
            sample_id=sample_id,
            draw_idx=draw_idx,
        )
        return np.random.default_rng(seq)

    def seed_legacy_numpy(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        component_id: str = "legacy_global",
        epoch: int = 0,
    ) -> int:
        """Explicitly seed global np.random only for legacy third-party routines."""
        seed = self.seed_int32(
            RNGDomain.NUMPY_LEGACY,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
        )
        np.random.seed(seed)
        return seed

    def torch_cpu_generator(
        self,
        domain: RNGDomain | str = RNGDomain.TORCH_CPU,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        component_id: str = "",
        epoch: int = 0,
        sample_id: int | str = "",
        draw_idx: int = 0,
    ) -> Any:
        import torch

        rec, _ = self._derive_record(
            domain,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
            sample_id=sample_id,
            draw_idx=draw_idx,
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(rec.seed_u63)
        return gen

    def torch_cuda_generator(
        self,
        device: int | str | None = None,
        domain: RNGDomain | str = RNGDomain.TORCH_CUDA,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        component_id: str = "",
        epoch: int = 0,
        sample_id: int | str = "",
        draw_idx: int = 0,
    ) -> Any:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; cannot construct CUDA torch.Generator.")
        dev_str = "cuda" if device is None else (f"cuda:{device}" if isinstance(device, int) else str(device))
        rec, _ = self._derive_record(
            domain,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
            sample_id=sample_id,
            draw_idx=draw_idx,
        )
        gen = torch.Generator(device=dev_str)
        gen.manual_seed(rec.seed_u63)
        return gen

    def split_generator(
        self,
        *,
        patient_id: str = "",
        component_id: str = "split_manifest",
    ) -> np.random.Generator:
        """Split-only Generator governed strictly by split_seed (invariant to train_seed)."""
        return self.numpy_generator(
            RNGDomain.DATA_SPLIT,
            patient_id=patient_id,
            component_id=component_id,
        )

    def fold_seed(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = 0,
        component_id: str = "fold_train",
    ) -> int:
        return self.seed_int63(
            RNGDomain.FOLD,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
        )

    def model_init_seed(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = 0,
        component_id: str = "model",
    ) -> int:
        return self.seed_int63(
            RNGDomain.MODEL_INIT,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
        )

    @contextmanager
    def model_init_scope(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = 0,
        component_id: str = "model",
    ) -> Iterator[int]:
        """Deterministically isolate model parameter initialization per fold/component."""
        import torch

        seed = self.model_init_seed(
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
        )
        cpu_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            yield seed
        finally:
            torch.random.set_rng_state(cpu_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

    def dropout_seed(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = 0,
        epoch: int = 0,
        component_id: str = "dropout",
    ) -> int:
        return self.seed_int63(
            RNGDomain.DROPOUT,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
        )

    def sampling_generator(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = 0,
        epoch: int = 0,
        component_id: str = "sampler",
    ) -> np.random.Generator:
        return self.numpy_generator(
            RNGDomain.SAMPLING,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
        )

    def batch_shuffle_generator(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = 0,
        epoch: int = 0,
        component_id: str = "dataloader_shuffle",
    ) -> Any:
        return self.torch_cpu_generator(
            RNGDomain.BATCH_SHUFFLE,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
        )

    def augmentation_generator(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = 0,
        epoch: int = 0,
        sample_id: int | str = "",
        draw_idx: int = 0,
        component_id: str = "augment",
    ) -> np.random.Generator:
        """Stateless per-(epoch, sample_id, draw_idx) Generator invariant to num_workers."""
        return self.numpy_generator(
            RNGDomain.AUGMENTATION,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id=component_id,
            epoch=epoch,
            sample_id=sample_id,
            draw_idx=draw_idx,
        )

    def feature_extraction_generator(
        self,
        *,
        patient_id: str = "",
        component_id: str = "feature_extraction",
        sample_id: int | str = "",
    ) -> np.random.Generator:
        return self.numpy_generator(
            RNGDomain.FEATURE_EXTRACTION,
            patient_id=patient_id,
            component_id=component_id,
            sample_id=sample_id,
        )

    def make_worker_init_fn(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = 0,
        epoch: int = 0,
    ) -> WorkerInitFn:
        # Record representative stream intent while returning a picklable worker callable.
        self._derive_record(
            RNGDomain.DATALOADER_WORKER,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id="worker_init_factory",
            epoch=epoch,
        )
        return WorkerInitFn(
            train_seed=self.config.effective_train_seed,
            patient_id=str(patient_id),
            fold_id=fold_id,
            epoch=int(epoch),
        )

    def seed_global_runtime(
        self,
        *,
        patient_id: str = "",
        fold_id: int | str = "",
        epoch: int = 0,
        seed_cuda: bool = True,
    ) -> dict[str, int]:
        """Seed Python stdlib, legacy NumPy, PyTorch CPU, and CUDA from separate streams."""
        py_seed = self.seed_int32(
            RNGDomain.PYTHON_STDLIB,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id="global_random",
            epoch=epoch,
        )
        np_seed = self.seed_int32(
            RNGDomain.NUMPY_LEGACY,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id="global_numpy",
            epoch=epoch,
        )
        torch_cpu_seed = self.seed_int63(
            RNGDomain.TORCH_CPU,
            patient_id=patient_id,
            fold_id=fold_id,
            component_id="global_torch_cpu",
            epoch=epoch,
        )
        random.seed(py_seed)
        np.random.seed(np_seed)
        applied: dict[str, int] = {
            "python_stdlib": py_seed,
            "numpy_legacy": np_seed,
            "torch_cpu": torch_cpu_seed,
        }
        try:
            import torch

            torch.manual_seed(torch_cpu_seed)
            if seed_cuda and torch.cuda.is_available():
                torch_cuda_seed = self.seed_int63(
                    RNGDomain.TORCH_CUDA,
                    patient_id=patient_id,
                    fold_id=fold_id,
                    component_id="global_torch_cuda",
                    epoch=epoch,
                )
                torch.cuda.manual_seed_all(torch_cuda_seed)
                applied["torch_cuda"] = torch_cuda_seed
        except ImportError:
            pass
        return applied

    def export_manifest(self, path: Path | None = None) -> SeedManifest:
        manifest = SeedManifest(
            schema_version=SEED_MANIFEST_SCHEMA_VERSION,
            master_seed=int(self.config.master_seed),
            split_seed=self.config.effective_split_seed,
            train_seed=self.config.effective_train_seed,
            pythonhashseed_env=os.environ.get("PYTHONHASHSEED"),
            streams=tuple(self._records),
        )
        if path is not None:
            manifest.write_json(path)
        return manifest
