"""RAM-bounded PyTorch dataset, DataLoader, streaming iterator, and Branch Provenance Guard.

Task P02.17:
  - Interfaces cleanly with the 4-layer sharded memory-mapped store in
    `src/preprocessing/storage.py` without ever preloading full X or Xds into RAM.
  - Enforces strict Branch Provenance Guard: raises BranchProvenanceError whenever a
    Branch B causal consumer attempts to load an OFFLINE_NON_CAUSAL_REFERENCE cache.
  - Provides fold-specific fit_train-only RobustEntropyNormalizer (Median/IQR with zero-IQR
    explosion guard, rejecting non-fit_train roles).
  - Provides stateless per-(epoch, sample_id) worker-count-invariant augmentation hooks.
  - Supports both 128 Hz reference and 256 Hz full-rate representations and model adapters.
  - Enforces target/oracle exclusion from model input dictionaries on every sample/batch.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.schema import (
    BranchMode,
    SplitRole,
    validate_no_target_leakage_in_inputs,
)
from src.preprocessing.storage import (
    ShardMetadata,
    ShardState,
    shard_meta_path,
)
from src.repro.seed import SeedManager


BRANCH_B_ALLOWED_CAUSALITY_TAGS: frozenset[str] = frozenset(
    {
        "SHARED_RAW_UNFILTERED",
        "BRANCH_NEUTRAL_RAW",
        "CAUSAL_ZERO_LOOKAHEAD",
        "CAUSAL_STREAMING",
    }
)

NON_CAUSAL_CAUSALITY_TAGS: frozenset[str] = frozenset(
    {
        "OFFLINE_NON_CAUSAL_REFERENCE",
        "OFFLINE_NON_CAUSAL",
        "NON_CAUSAL",
    }
)


class BranchProvenanceError(ValueError):
    """Raised when a causal Branch B consumer is handed a non-causal Branch A cache."""


class RepresentationMode(str, Enum):
    """Supported temporal input representations for Phase 03-06 PyTorch models."""

    RAW_256HZ = "raw_256hz"
    MULTIBAND_128HZ = "multiband_128hz"
    MULTIBAND_256HZ = "multiband_256hz"


def _close_mmap_handle(arr: np.ndarray) -> None:
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def load_shard_metadata(layer_dir: Path | str, record_id: str) -> ShardMetadata:
    """Read and parse one per-record `.meta.json` sidecar from a sharded layer directory."""
    meta_file = shard_meta_path(layer_dir, record_id)
    if not meta_file.is_file():
        raise FileNotFoundError(f"Shard metadata missing: {meta_file}")
    payload = json.loads(meta_file.read_text(encoding="utf-8"))
    return ShardMetadata.from_dict(payload)


def validate_branch_provenance(
    branch_mode: BranchMode,
    shard_meta: ShardMetadata,
    *,
    require_complete: bool = True,
) -> None:
    """Reject non-causal Branch A caches when loading for Branch B causal pipelines."""
    if require_complete and shard_meta.state != ShardState.COMPLETE:
        raise RuntimeError(
            f"Refusing to load non-COMPLETE shard '{shard_meta.shard_id}' "
            f"(state={shard_meta.state.value})."
        )

    tag = shard_meta.causality_tag.strip()
    layer_norm = shard_meta.layer.strip().lower()

    if branch_mode == BranchMode.BRANCH_B_CAUSAL_STREAMING:
        if (
            tag in NON_CAUSAL_CAUSALITY_TAGS
            or tag not in BRANCH_B_ALLOWED_CAUSALITY_TAGS
            or layer_norm.startswith("branch_a")
        ):
            raise BranchProvenanceError(
                f"Branch mixing rejected: Branch B consumer requires causal/branch-neutral "
                f"provenance in {sorted(BRANCH_B_ALLOWED_CAUSALITY_TAGS)}, but shard "
                f"'{shard_meta.shard_id}' has layer='{shard_meta.layer}', "
                f"causality_tag='{shard_meta.causality_tag}'."
            )


class RobustEntropyNormalizer:
    """Fold-specific fit_train-only Median/IQR entropy normalizer (fixes LK-02 & AUD-15)."""

    def __init__(self, *, iqr_floor: float = 1e-6) -> None:
        if iqr_floor <= 0:
            raise ValueError(f"iqr_floor must be > 0, got {iqr_floor}")
        self.iqr_floor: float = float(iqr_floor)
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None
        self.safe_iqr_: np.ndarray | None = None
        self.zero_iqr_mask_: np.ndarray | None = None
        self.fitted_n_samples_: int = 0
        self.fitted_fold_id_: str = ""

    @property
    def is_fitted(self) -> bool:
        return self.median_ is not None and self.safe_iqr_ is not None

    def fit(
        self,
        entropy_fit_train: np.ndarray,
        *,
        split_role: SplitRole | str = SplitRole.FIT_TRAIN,
        fold_id: int | str = "",
    ) -> RobustEntropyNormalizer:
        """Fit Median and IQR strictly on fit_train samples (rejects val/calib/test)."""
        role_val = split_role.value if isinstance(split_role, SplitRole) else str(split_role).strip()
        if role_val != SplitRole.FIT_TRAIN.value:
            raise ValueError(
                f"LK-02 leakage guard: RobustEntropyNormalizer.fit() MUST only be called "
                f"with split_role='fit_train', got {role_val!r}."
            )
        arr = np.asarray(entropy_fit_train, dtype=np.float64)
        if arr.ndim < 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty >=2D entropy array, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values detected in fit_train entropy array.")

        med = np.median(arr, axis=0)
        q75 = np.percentile(arr, 75.0, axis=0)
        q25 = np.percentile(arr, 25.0, axis=0)
        iqr = q75 - q25
        zero_mask = iqr < self.iqr_floor
        # Guard against dead/constant channels exploding by 1e6 (AUD-15).
        safe_iqr = np.where(zero_mask, 1.0, iqr)

        self.median_ = med.astype(np.float32)
        self.iqr_ = iqr.astype(np.float32)
        self.safe_iqr_ = safe_iqr.astype(np.float32)
        self.zero_iqr_mask_ = zero_mask.astype(bool)
        self.fitted_n_samples_ = int(arr.shape[0])
        self.fitted_fold_id_ = str(fold_id)
        return self

    def transform(self, entropy: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("RobustEntropyNormalizer must be fitted on fit_train first.")
        assert self.median_ is not None and self.safe_iqr_ is not None and self.zero_iqr_mask_ is not None
        arr = np.asarray(entropy, dtype=np.float32)
        out = (arr - self.median_) / self.safe_iqr_
        # Constant channels remain finite & bounded rather than amplifying numerical noise.
        if np.any(self.zero_iqr_mask_):
            out = np.where(self.zero_iqr_mask_, 0.0, out)
        return np.asarray(out, dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize unfitted RobustEntropyNormalizer.")
        assert self.median_ is not None and self.iqr_ is not None and self.zero_iqr_mask_ is not None
        return {
            "iqr_floor": self.iqr_floor,
            "fitted_n_samples": self.fitted_n_samples_,
            "fitted_fold_id": self.fitted_fold_id_,
            "median": self.median_.tolist(),
            "iqr": self.iqr_.tolist(),
            "zero_iqr_mask": self.zero_iqr_mask_.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RobustEntropyNormalizer:
        norm = cls(iqr_floor=float(payload["iqr_floor"]))
        norm.median_ = np.asarray(payload["median"], dtype=np.float32)
        norm.iqr_ = np.asarray(payload["iqr"], dtype=np.float32)
        norm.zero_iqr_mask_ = np.asarray(payload["zero_iqr_mask"], dtype=bool)
        norm.safe_iqr_ = np.where(norm.zero_iqr_mask_, 1.0, norm.iqr_).astype(np.float32)
        norm.fitted_n_samples_ = int(payload["fitted_n_samples"])
        norm.fitted_fold_id_ = str(payload.get("fitted_fold_id", ""))
        return norm


@dataclass(frozen=True)
class WindowSampleRef:
    """Lightweight index entry pointing to one window inside a sharded record (zero array RAM)."""

    patient_id: str
    record_id: str
    window_id: str
    local_window_idx: int
    start_sample: int
    end_sample: int
    label: float
    label_class: str = "interictal"
    tts: float = float("nan")
    event_id: str | None = None
    sampling_rate: float = 256.0


StatelessAugmentationFn = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def gaussian_jitter_and_gain_augment(
    temporal: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_std_rel: float = 0.01,
    gain_low: float = 0.90,
    gain_high: float = 1.10,
) -> np.ndarray:
    """Physically safe stateless EEG augmentation (no circular np.roll or polarity inversion)."""
    x = np.array(temporal, dtype=np.float32, copy=True)
    gain = np.float32(rng.uniform(gain_low, gain_high))
    scale = float(np.std(x)) + 1e-6
    noise = rng.normal(0.0, noise_std_rel * scale, size=x.shape).astype(np.float32)
    return (x * gain + noise).astype(np.float32)


class _BoundedMemmapPool:
    """LRU cache of read-only NumPy memmaps with explicit Windows handle cleanup."""

    def __init__(self, max_open: int = 8) -> None:
        if max_open < 1:
            raise ValueError(f"max_open must be >= 1, got {max_open}")
        self.max_open = int(max_open)
        self._pool: OrderedDict[Path, np.ndarray] = OrderedDict()

    def get(self, npy_path: Path) -> np.ndarray:
        path = Path(npy_path)
        if path in self._pool:
            self._pool.move_to_end(path)
            return self._pool[path]
        if len(self._pool) >= self.max_open:
            _, evicted = self._pool.popitem(last=False)
            _close_mmap_handle(evicted)
        mm = np.load(path, mmap_mode="r", allow_pickle=False)
        self._pool[path] = mm
        return mm

    def close_all(self) -> None:
        while self._pool:
            _, arr = self._pool.popitem(last=False)
            _close_mmap_handle(arr)

    def __len__(self) -> int:
        return len(self._pool)


class EEGModelInputAdapter:
    """Adapts canonical memmap window tensors into Phase 03-06 PyTorch model layouts."""

    def __init__(
        self,
        representation_mode: RepresentationMode,
        *,
        flatten_bands_channels: bool = False,
        time_first: bool = False,
    ) -> None:
        self.representation_mode = representation_mode
        self.flatten_bands_channels = bool(flatten_bands_channels)
        self.time_first = bool(time_first)

    def adapt_sample(self, temporal: np.ndarray) -> np.ndarray:
        arr = np.asarray(temporal, dtype=np.float32)
        if self.representation_mode == RepresentationMode.RAW_256HZ:
            # Canonical continuous slice is [C, T]
            if arr.ndim != 2:
                raise ValueError(f"RAW_256HZ expects 2D [C, T] window, got shape {arr.shape}")
            return np.ascontiguousarray(arr.T if self.time_first else arr, dtype=np.float32)

        # Multiband window can be [F, C, T] or pre-flattened [T, F*C] (legacy Xds layout)
        if arr.ndim == 3:
            # [F, C, T]
            if self.flatten_bands_channels:
                f_dim, c_dim, t_dim = arr.shape
                flat = arr.reshape(f_dim * c_dim, t_dim)
                return np.ascontiguousarray(flat.T if self.time_first else flat, dtype=np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            # Already 2D [T, F*C] or [F*C, T]
            return np.ascontiguousarray(arr, dtype=np.float32)
        raise ValueError(f"Unsupported temporal tensor rank {arr.ndim} with shape {arr.shape}")


class EEGWindowDataset(Dataset):
    """RAM-bounded PyTorch Dataset reading single windows lazily from sharded .npy memmaps.

    Never preloads full X or Xds arrays into memory; enforces BranchProvenanceGuard at
    initialization and target/oracle exclusion on every returned `inputs` dictionary.
    """

    def __init__(
        self,
        samples: Sequence[WindowSampleRef],
        *,
        temporal_layer_dir: Path | str,
        branch_mode: BranchMode,
        representation_mode: RepresentationMode = RepresentationMode.RAW_256HZ,
        temporal_array_name: str = "eeg",
        entropy_layer_dir: Path | str | None = None,
        entropy_array_names: Sequence[str] = ("SE", "SPE", "PE"),
        entropy_normalizer: RobustEntropyNormalizer | None = None,
        adapter: EEGModelInputAdapter | None = None,
        seed_manager: SeedManager | None = None,
        augment_fn: StatelessAugmentationFn | None = None,
        augment_positive_only: bool = False,
        fold_id: int | str = 0,
        epoch: int = 0,
        max_open_memmaps: int = 8,
    ) -> None:
        self.samples: tuple[WindowSampleRef, ...] = tuple(samples)
        self.temporal_layer_dir = Path(temporal_layer_dir)
        self.branch_mode = branch_mode
        self.representation_mode = representation_mode
        self.temporal_array_name = temporal_array_name
        self.entropy_layer_dir = None if entropy_layer_dir is None else Path(entropy_layer_dir)
        self.entropy_array_names = tuple(entropy_array_names)
        self.entropy_normalizer = entropy_normalizer
        self.adapter = adapter if adapter is not None else EEGModelInputAdapter(representation_mode)
        self.seed_manager = seed_manager
        self.augment_fn = augment_fn
        self.augment_positive_only = bool(augment_positive_only)
        self.fold_id = fold_id
        self._epoch = int(epoch)
        self._max_open_memmaps = int(max_open_memmaps)
        self._memmap_pool: _BoundedMemmapPool | None = None

        # Validate every referenced shard's COMPLETE status and Branch Provenance up front.
        self._temporal_paths: dict[str, Path] = {}
        self._temporal_is_continuous: dict[str, bool] = {}
        self._entropy_paths: dict[str, tuple[Path, ...]] = {}
        self._shard_provenance: dict[str, str] = {}

        unique_records = sorted({s.record_id for s in self.samples})
        for rec_id in unique_records:
            meta = load_shard_metadata(self.temporal_layer_dir, rec_id)
            validate_branch_provenance(self.branch_mode, meta, require_complete=True)
            if self.temporal_array_name not in meta.arrays:
                raise KeyError(
                    f"Logical array '{self.temporal_array_name}' missing in shard '{meta.shard_id}'. "
                    f"Available: {sorted(meta.arrays.keys())}"
                )
            spec = meta.arrays[self.temporal_array_name]
            self._temporal_paths[rec_id] = self.temporal_layer_dir / spec.filename
            self._temporal_is_continuous[rec_id] = (
                self.representation_mode == RepresentationMode.RAW_256HZ and len(spec.shape) == 2
            )
            self._shard_provenance[rec_id] = meta.causality_tag

            if self.entropy_layer_dir is not None:
                ent_meta = load_shard_metadata(self.entropy_layer_dir, rec_id)
                validate_branch_provenance(self.branch_mode, ent_meta, require_complete=True)
                ent_files: list[Path] = []
                for name in self.entropy_array_names:
                    if name not in ent_meta.arrays:
                        raise KeyError(
                            f"Entropy array '{name}' missing in shard '{ent_meta.shard_id}'. "
                            f"Available: {sorted(ent_meta.arrays.keys())}"
                        )
                    ent_files.append(self.entropy_layer_dir / ent_meta.arrays[name].filename)
                self._entropy_paths[rec_id] = tuple(ent_files)

    def _pool(self) -> _BoundedMemmapPool:
        if self._memmap_pool is None:
            self._memmap_pool = _BoundedMemmapPool(max_open=self._max_open_memmaps)
        return self._memmap_pool

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def close(self) -> None:
        if self._memmap_pool is not None:
            self._memmap_pool.close_all()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self) -> dict[str, Any]:
        # Strip open memmap handles before Windows spawn worker pickling.
        state = self.__dict__.copy()
        state["_memmap_pool"] = None
        return state

    def __len__(self) -> int:
        return len(self.samples)

    def _read_temporal_window(self, ref: WindowSampleRef) -> np.ndarray:
        mm = self._pool().get(self._temporal_paths[ref.record_id])
        if self._temporal_is_continuous[ref.record_id]:
            raw_slice = mm[:, ref.start_sample : ref.end_sample]
        else:
            raw_slice = mm[ref.local_window_idx]
        return np.array(raw_slice, dtype=np.float32, copy=True, order="C")

    def _read_entropy_window(self, ref: WindowSampleRef) -> np.ndarray:
        parts = []
        for path in self._entropy_paths[ref.record_id]:
            mm = self._pool().get(path)
            parts.append(np.array(mm[ref.local_window_idx], dtype=np.float32, copy=True).reshape(-1))
        vec = np.concatenate(parts, axis=0).astype(np.float32)
        if self.entropy_normalizer is not None:
            vec = self.entropy_normalizer.transform(vec[None, :])[0]
        return vec

    def __getitem__(self, index: int) -> dict[str, Any]:
        ref = self.samples[index]
        temporal = self._read_temporal_window(ref)
        temporal = self.adapter.adapt_sample(temporal)

        if self.augment_fn is not None:
            should_aug = (ref.label > 0.0) if self.augment_positive_only else True
            if should_aug:
                if self.seed_manager is None:
                    raise RuntimeError(
                        "Stateless deterministic augmentation requires a SeedManager instance."
                    )
                aug_rng = self.seed_manager.augmentation_generator(
                    patient_id=ref.patient_id,
                    fold_id=self.fold_id,
                    epoch=self._epoch,
                    sample_id=ref.window_id,
                    draw_idx=0,
                )
                temporal = np.asarray(self.augment_fn(temporal, aug_rng), dtype=np.float32)

        inputs: dict[str, Any] = {
            "temporal": torch.from_numpy(np.ascontiguousarray(temporal, dtype=np.float32)),
        }
        if self.entropy_layer_dir is not None:
            ent = self._read_entropy_window(ref)
            inputs["entropy"] = torch.from_numpy(np.ascontiguousarray(ent, dtype=np.float32))

        validate_no_target_leakage_in_inputs(inputs.keys())

        return {
            "inputs": inputs,
            "target": torch.tensor(float(ref.label), dtype=torch.float32),
            "window_id": ref.window_id,
            "record_id": ref.record_id,
            "label_class": ref.label_class,
        }


def create_eeg_dataloader(
    dataset: EEGWindowDataset,
    *,
    batch_size: int = 64,
    shuffle: bool = True,
    seed_manager: SeedManager | None = None,
    patient_id: str = "",
    fold_id: int | str = 0,
    epoch: int = 0,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """Create a deterministic PyTorch DataLoader wired to centralized SeedManager streams."""
    dataset.set_epoch(epoch)
    generator = None
    worker_init_fn = None
    if seed_manager is not None:
        if shuffle:
            generator = seed_manager.batch_shuffle_generator(
                patient_id=patient_id,
                fold_id=fold_id,
                epoch=epoch,
            )
        if num_workers > 0:
            worker_init_fn = seed_manager.make_worker_init_fn(
                patient_id=patient_id,
                fold_id=fold_id,
                epoch=epoch,
            )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=bool(drop_last),
        generator=generator,
        worker_init_fn=worker_init_fn,
    )


def iter_streaming_record_windows(
    samples: Sequence[WindowSampleRef],
    *,
    temporal_layer_dir: Path | str,
    branch_mode: BranchMode,
    representation_mode: RepresentationMode = RepresentationMode.RAW_256HZ,
    temporal_array_name: str = "eeg",
    entropy_layer_dir: Path | str | None = None,
    entropy_array_names: Sequence[str] = ("SE", "SPE", "PE"),
    entropy_normalizer: RobustEntropyNormalizer | None = None,
    adapter: EEGModelInputAdapter | None = None,
    batch_size: int = 64,
) -> Iterator[dict[str, Any]]:
    """Chronological streaming validation/inference iterator opening at most 1 record at a time."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    t_dir = Path(temporal_layer_dir)
    e_dir = None if entropy_layer_dir is None else Path(entropy_layer_dir)
    adp = adapter if adapter is not None else EEGModelInputAdapter(representation_mode)

    # Preserve deterministic record order and chronological sample order within each record.
    grouped: OrderedDict[str, list[WindowSampleRef]] = OrderedDict()
    for ref in samples:
        grouped.setdefault(ref.record_id, []).append(ref)

    for rec_id, rec_refs in grouped.items():
        rec_refs_sorted = sorted(rec_refs, key=lambda r: (r.start_sample, r.local_window_idx))
        meta = load_shard_metadata(t_dir, rec_id)
        validate_branch_provenance(branch_mode, meta, require_complete=True)
        spec = meta.arrays[temporal_array_name]
        is_cont = representation_mode == RepresentationMode.RAW_256HZ and len(spec.shape) == 2

        t_mm = np.load(t_dir / spec.filename, mmap_mode="r", allow_pickle=False)
        e_mms: list[np.ndarray] = []
        try:
            if e_dir is not None:
                ent_meta = load_shard_metadata(e_dir, rec_id)
                validate_branch_provenance(branch_mode, ent_meta, require_complete=True)
                for name in entropy_array_names:
                    e_mms.append(
                        np.load(e_dir / ent_meta.arrays[name].filename, mmap_mode="r", allow_pickle=False)
                    )

            for start in range(0, len(rec_refs_sorted), batch_size):
                chunk = rec_refs_sorted[start : start + batch_size]
                t_list = []
                e_list = []
                y_list = []
                w_ids = []
                for ref in chunk:
                    raw_slice = (
                        t_mm[:, ref.start_sample : ref.end_sample]
                        if is_cont
                        else t_mm[ref.local_window_idx]
                    )
                    t_list.append(adp.adapt_sample(np.array(raw_slice, dtype=np.float32, copy=True)))
                    if e_mms:
                        vec = np.concatenate(
                            [np.array(m[ref.local_window_idx], dtype=np.float32, copy=True).reshape(-1) for m in e_mms],
                            axis=0,
                        )
                        if entropy_normalizer is not None:
                            vec = entropy_normalizer.transform(vec[None, :])[0]
                        e_list.append(vec)
                    y_list.append(float(ref.label))
                    w_ids.append(ref.window_id)

                inputs: dict[str, Any] = {
                    "temporal": torch.from_numpy(np.stack(t_list, axis=0).astype(np.float32)),
                }
                if e_list:
                    inputs["entropy"] = torch.from_numpy(np.stack(e_list, axis=0).astype(np.float32))
                validate_no_target_leakage_in_inputs(inputs.keys())
                yield {
                    "record_id": rec_id,
                    "window_ids": w_ids,
                    "inputs": inputs,
                    "targets": torch.tensor(y_list, dtype=torch.float32),
                }
        finally:
            _close_mmap_handle(t_mm)
            for mm in e_mms:
                _close_mmap_handle(mm)
