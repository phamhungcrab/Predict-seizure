"""Four-layer sharded memory-mapped storage, atomic crash recovery, and HDF5 benchmark backend.

Layers:
  - Layer 0: Immutable raw EDF files (`EEG dataset/<patient>/*.edf`).
  - Layer 1 (`shared_raw/<patient>/`): Branch-neutral validated 256 Hz canonical uV float32 raw EEG.
  - Layer 2 (`branch_a/A_offline_original_filter/<patient>/`): Reference MNE filtered 256 Hz float32 EEG.
  - Layer 3 (`branch_a/window_features/<patient>/`): Raw window-level SE/SPE/PE, broadband energy,
    window bounds, validity masks, and failure stats (NEVER globally normalized).
  - Layer 4 (`branch_a/model_ready/<repr_tag>/<patient>/`): Derived multiband 128 Hz or 256 Hz shards.

Every shard follows strict atomic commit semantics:
  write `.tmp.<pid>` -> flush & fsync -> close -> reopen & verify header/shape/dtype/finite
  -> compute SHA-256 & byte size -> close memmap -> atomic `os.replace` -> atomic meta/registry commit.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np

from src.data.integrity import compute_sha256
from src.preprocessing.fingerprints import STORAGE_SCHEMA_VERSION, utc_now_iso


class BranchMixError(ValueError):
    """Raised when a causal Branch B consumer attempts to load a non-causal Branch A shard."""


class ShardState(str, Enum):
    """Lifecycle states for atomic per-record preprocessing shards."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"
    INVALID = "INVALID"


@dataclass(frozen=True)
class CacheLayout:
    """Patient-agnostic 4-layer cache directory layout."""

    cache_root: Path = Path("cache")

    def layer1_dir(self, patient_id: str) -> Path:
        return self.cache_root / "shared_raw" / patient_id

    def layer2_dir(
        self,
        patient_id: str,
        *,
        branch: str = "branch_a",
        filter_tag: str = "A_offline_original_filter",
    ) -> Path:
        return self.cache_root / branch / filter_tag / patient_id

    def layer3_dir(self, patient_id: str, *, branch: str = "branch_a") -> Path:
        return self.cache_root / branch / "window_features" / patient_id

    def layer4_dir(
        self,
        patient_id: str,
        *,
        branch: str = "branch_a",
        repr_tag: str = "xds_128hz",
    ) -> Path:
        return self.cache_root / branch / "model_ready" / repr_tag / patient_id

    def registry_path(self, layer_dir: Path) -> Path:
        return layer_dir / "_shard_registry.json"


@dataclass(frozen=True)
class ArrayArtifactSpec:
    """Verified on-disk `.npy` array descriptor stored in shard metadata."""

    logical_name: str
    filename: str
    shape: tuple[int, ...]
    dtype: str
    byte_size: int
    sha256: str
    all_finite: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "logical_name": self.logical_name,
            "filename": self.filename,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "byte_size": int(self.byte_size),
            "sha256": self.sha256,
            "all_finite": bool(self.all_finite),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ArrayArtifactSpec:
        return cls(
            logical_name=str(payload["logical_name"]),
            filename=str(payload["filename"]),
            shape=tuple(int(x) for x in payload["shape"]),
            dtype=str(payload["dtype"]),
            byte_size=int(payload["byte_size"]),
            sha256=str(payload["sha256"]),
            all_finite=bool(payload["all_finite"]),
        )


@dataclass(frozen=True)
class ShardMetadata:
    """Atomic JSON sidecar descriptor for one per-record shard."""

    shard_id: str
    layer: str
    patient_id: str
    record_id: str
    filename: str
    state: ShardState
    causality_tag: str
    fingerprint: str
    upstream_fingerprint: str | None
    arrays: Mapping[str, ArrayArtifactSpec]
    extra: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    error_message: str | None = None
    storage_schema_version: str = STORAGE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "storage_schema_version": self.storage_schema_version,
            "shard_id": self.shard_id,
            "layer": self.layer,
            "patient_id": self.patient_id,
            "record_id": self.record_id,
            "filename": self.filename,
            "state": self.state.value,
            "causality_tag": self.causality_tag,
            "fingerprint": self.fingerprint,
            "upstream_fingerprint": self.upstream_fingerprint,
            "arrays": {k: v.to_dict() for k, v in self.arrays.items()},
            "extra": dict(self.extra),
            "provenance": dict(self.provenance),
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ShardMetadata:
        arrays_raw = payload.get("arrays", {})
        arrays = {k: ArrayArtifactSpec.from_dict(v) for k, v in arrays_raw.items()}
        return cls(
            shard_id=str(payload["shard_id"]),
            layer=str(payload["layer"]),
            patient_id=str(payload["patient_id"]),
            record_id=str(payload["record_id"]),
            filename=str(payload["filename"]),
            state=ShardState(str(payload["state"])),
            causality_tag=str(payload["causality_tag"]),
            fingerprint=str(payload["fingerprint"]),
            upstream_fingerprint=(
                None if payload.get("upstream_fingerprint") is None else str(payload["upstream_fingerprint"])
            ),
            arrays=arrays,
            extra=dict(payload.get("extra", {})),
            provenance=dict(payload.get("provenance", {})),
            error_message=(
                None if payload.get("error_message") is None else str(payload["error_message"])
            ),
            storage_schema_version=str(payload.get("storage_schema_version", STORAGE_SCHEMA_VERSION)),
        )


def _close_memmap(arr: np.ndarray) -> None:
    """Explicitly close underlying mmap handle so Windows permits atomic os.replace."""
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def _check_array_finite_chunked(arr: np.ndarray, *, max_elems_per_chunk: int = 8_000_000) -> bool:
    """Verify finiteness across an entire array (including large memmaps) with bounded RAM."""
    if not np.issubdtype(arr.dtype, np.floating):
        return True
    if arr.size == 0:
        return True
    if arr.size <= max_elems_per_chunk or arr.ndim == 0:
        return bool(np.all(np.isfinite(arr)))
    axis0 = arr.shape[0]
    row_elems = max(1, arr.size // max(1, axis0))
    step = max(1, max_elems_per_chunk // row_elems)
    for start in range(0, axis0, step):
        if not bool(np.all(np.isfinite(arr[start : start + step]))):
            return False
    return True


def atomic_write_json(dest_path: Path | str, payload: Any) -> Path:
    """Write JSON atomically via .tmp.<pid>, flush + fsync, verify parse, then os.replace."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        # Verify JSON round-trip readability before atomic promotion.
        json.loads(tmp_path.read_text(encoding="utf-8"))
        os.replace(tmp_path, dest)
        return dest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_npy(
    dest_path: Path | str,
    array: np.ndarray,
    *,
    logical_name: str,
    require_finite: bool = True,
) -> ArrayArtifactSpec:
    """Write a single .npy shard atomically with fsync, memmap read-back verification, and SHA-256."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(array)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as fh:
            np.save(fh, arr, allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())

        # Reopen written .tmp file as read-only memmap and verify header/shape/dtype/finiteness.
        mm = np.load(tmp_path, mmap_mode="r", allow_pickle=False)
        try:
            if tuple(mm.shape) != tuple(arr.shape):
                raise IOError(f"Read-back shape mismatch for '{dest.name}': {mm.shape} != {arr.shape}")
            if str(mm.dtype) != str(arr.dtype):
                raise IOError(f"Read-back dtype mismatch for '{dest.name}': {mm.dtype} != {arr.dtype}")
            is_finite = _check_array_finite_chunked(mm)
        finally:
            _close_memmap(mm)
            del mm

        if require_finite and not is_finite:
            raise ValueError(f"Non-finite values (NaN/Inf) detected in array '{logical_name}' for '{dest.name}'.")

        digest = compute_sha256(tmp_path)
        byte_size = tmp_path.stat().st_size
        os.replace(tmp_path, dest)
        return ArrayArtifactSpec(
            logical_name=logical_name,
            filename=dest.name,
            shape=tuple(int(x) for x in arr.shape),
            dtype=str(arr.dtype),
            byte_size=byte_size,
            sha256=digest,
            all_finite=is_finite,
        )
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def shard_meta_path(layer_dir: Path | str, record_id: str) -> Path:
    """Canonical sidecar metadata JSON path for one per-record shard."""
    return Path(layer_dir) / f"{record_id}.meta.json"


def cleanup_stale_tmp_files(layer_dir: Path | str) -> list[str]:
    """Remove orphaned *.tmp.* files left by interrupted runs without touching COMPLETE shards."""
    directory = Path(layer_dir)
    if not directory.is_dir():
        return []
    removed: list[str] = []
    for item in sorted(directory.iterdir()):
        if item.is_file() and ".tmp." in item.name:
            item.unlink(missing_ok=True)
            removed.append(item.name)
    return removed


def update_registry_entry_atomic(
    layer_dir: Path | str,
    meta: ShardMetadata,
) -> Path:
    """Atomically upsert one shard status entry inside `_shard_registry.json`."""
    directory = Path(layer_dir)
    directory.mkdir(parents=True, exist_ok=True)
    reg_path = directory / "_shard_registry.json"
    registry: dict[str, Any] = {
        "storage_schema_version": STORAGE_SCHEMA_VERSION,
        "layer": meta.layer,
        "patient_id": meta.patient_id,
        "updated_utc": utc_now_iso(),
        "shards": {},
    }
    if reg_path.is_file():
        try:
            existing = json.loads(reg_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("shards"), dict):
                registry["shards"] = existing["shards"]
        except Exception:
            # Recover gracefully if a previous crash truncated the registry file.
            registry["shards"] = {}

    registry["updated_utc"] = utc_now_iso()
    registry["shards"][meta.record_id] = {
        "shard_id": meta.shard_id,
        "filename": meta.filename,
        "state": meta.state.value,
        "fingerprint": meta.fingerprint,
        "causality_tag": meta.causality_tag,
        "meta_file": shard_meta_path(directory, meta.record_id).name,
        "array_files": {k: v.filename for k, v in meta.arrays.items()},
        "total_bytes": sum(v.byte_size for v in meta.arrays.values()),
        "error_message": meta.error_message,
    }
    return atomic_write_json(reg_path, registry)


def write_shard_atomic(
    layer_dir: Path | str,
    *,
    layer: str,
    patient_id: str,
    record_id: str,
    filename: str,
    causality_tag: str,
    fingerprint: str,
    upstream_fingerprint: str | None,
    arrays: Mapping[str, np.ndarray],
    require_finite_keys: set[str] | None = None,
    extra: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> ShardMetadata:
    """Atomically write all arrays, verify read-back + SHA-256, and commit COMPLETE metadata + registry."""
    directory = Path(layer_dir)
    directory.mkdir(parents=True, exist_ok=True)
    meta_file = shard_meta_path(directory, record_id)

    # First record RUNNING state ONLY if no valid COMPLETE shard is being overwritten with a broken state;
    # better yet, keep the existing final files untouched until EVERY new .npy passes verification,
    # then atomically replace all .npy files and the .meta.json sidecar!
    pid = os.getpid()
    staged_tmps: list[tuple[Path, Path, ArrayArtifactSpec]] = []
    specs: dict[str, ArrayArtifactSpec] = {}
    finite_required = require_finite_keys if require_finite_keys is not None else set(arrays.keys())

    try:
        for logical_name, raw_arr in arrays.items():
            arr = np.ascontiguousarray(raw_arr)
            final_name = f"{record_id}__{logical_name}.npy"
            final_path = directory / final_name
            tmp_path = directory / f"{final_name}.tmp.{pid}"

            with tmp_path.open("wb") as fh:
                np.save(fh, arr, allow_pickle=False)
                fh.flush()
                os.fsync(fh.fileno())

            mm = np.load(tmp_path, mmap_mode="r", allow_pickle=False)
            try:
                if tuple(mm.shape) != tuple(arr.shape) or str(mm.dtype) != str(arr.dtype):
                    raise IOError(f"Memmap read-back header mismatch for '{final_name}'.")
                is_finite = _check_array_finite_chunked(mm)
            finally:
                _close_memmap(mm)
                del mm

            if logical_name in finite_required and not is_finite:
                raise ValueError(f"Non-finite values detected in '{logical_name}' for shard '{record_id}'.")

            digest = compute_sha256(tmp_path)
            byte_size = tmp_path.stat().st_size
            spec = ArrayArtifactSpec(
                logical_name=logical_name,
                filename=final_name,
                shape=tuple(int(x) for x in arr.shape),
                dtype=str(arr.dtype),
                byte_size=byte_size,
                sha256=digest,
                all_finite=is_finite,
            )
            staged_tmps.append((tmp_path, final_path, spec))
            specs[logical_name] = spec

        # Promote all verified temporary arrays atomically.
        for tmp_path, final_path, _spec in staged_tmps:
            os.replace(tmp_path, final_path)

        prov = dict(provenance or {})
        prov.setdefault("completed_utc", utc_now_iso())
        prov["pid"] = pid

        meta = ShardMetadata(
            shard_id=f"{layer}:{record_id}",
            layer=layer,
            patient_id=patient_id,
            record_id=record_id,
            filename=filename,
            state=ShardState.COMPLETE,
            causality_tag=causality_tag,
            fingerprint=fingerprint,
            upstream_fingerprint=upstream_fingerprint,
            arrays=specs,
            extra=dict(extra or {}),
            provenance=prov,
            error_message=None,
        )
        atomic_write_json(meta_file, meta.to_dict())
        update_registry_entry_atomic(directory, meta)
        return meta
    except Exception:
        for tmp_path, _final_path, _spec in staged_tmps:
            tmp_path.unlink(missing_ok=True)
        raise


def record_failed_shard(
    layer_dir: Path | str,
    *,
    layer: str,
    patient_id: str,
    record_id: str,
    filename: str,
    causality_tag: str,
    fingerprint: str,
    upstream_fingerprint: str | None,
    error_message: str,
    provenance: Mapping[str, Any] | None = None,
) -> ShardMetadata:
    """Persist FAILED state atomically without overwriting any prior COMPLETE array files."""
    directory = Path(layer_dir)
    directory.mkdir(parents=True, exist_ok=True)
    prov = dict(provenance or {})
    prov["failed_utc"] = utc_now_iso()
    prov["pid"] = os.getpid()
    meta = ShardMetadata(
        shard_id=f"{layer}:{record_id}",
        layer=layer,
        patient_id=patient_id,
        record_id=record_id,
        filename=filename,
        state=ShardState.FAILED,
        causality_tag=causality_tag,
        fingerprint=fingerprint,
        upstream_fingerprint=upstream_fingerprint,
        arrays={},
        extra={},
        provenance=prov,
        error_message=error_message,
    )
    atomic_write_json(shard_meta_path(directory, record_id), meta.to_dict())
    update_registry_entry_atomic(directory, meta)
    return meta


@dataclass(frozen=True)
class ShardVerificationResult:
    """Result of validating an existing shard on disk for crash-safe resume."""

    state: ShardState
    valid: bool
    reason: str
    metadata: ShardMetadata | None = None


def verify_shard_integrity(
    layer_dir: Path | str,
    record_id: str,
    *,
    expected_fingerprint: str | None = None,
    expected_causality_tag: str | None = None,
    expected_array_names: Sequence[str] | None = None,
    verify_sha256: bool = True,
    verify_finite: bool = False,
) -> ShardVerificationResult:
    """Inspect a shard on disk and verify COMPLETE marker, causality tag, fingerprint, shapes, dtypes, and SHA-256."""
    directory = Path(layer_dir)
    meta_file = shard_meta_path(directory, record_id)
    if not meta_file.is_file():
        return ShardVerificationResult(state=ShardState.PENDING, valid=False, reason="meta_missing")

    try:
        raw_payload = json.loads(meta_file.read_text(encoding="utf-8"))
        meta = ShardMetadata.from_dict(raw_payload)
    except Exception as exc:
        return ShardVerificationResult(state=ShardState.INVALID, valid=False, reason=f"corrupt_meta:{exc}")

    if meta.state != ShardState.COMPLETE:
        return ShardVerificationResult(
            state=meta.state,
            valid=False,
            reason=f"shard_state_not_complete:{meta.state.value}",
            metadata=meta,
        )

    if expected_causality_tag is not None and meta.causality_tag != expected_causality_tag:
        return ShardVerificationResult(
            state=ShardState.INVALID,
            valid=False,
            reason=f"causality_tag_mismatch:actual={meta.causality_tag}:expected={expected_causality_tag}",
            metadata=meta,
        )

    if expected_fingerprint is not None and meta.fingerprint != expected_fingerprint:
        return ShardVerificationResult(
            state=ShardState.INVALID,
            valid=False,
            reason=f"fingerprint_mismatch:actual={meta.fingerprint[:12]}:expected={expected_fingerprint[:12]}",
            metadata=meta,
        )

    if expected_array_names is not None:
        missing_names = [n for n in expected_array_names if n not in meta.arrays]
        if missing_names:
            return ShardVerificationResult(
                state=ShardState.INVALID,
                valid=False,
                reason=f"missing_array_specs:{missing_names}",
                metadata=meta,
            )

    for logical_name, spec in meta.arrays.items():
        arr_path = directory / spec.filename
        if not arr_path.is_file():
            return ShardVerificationResult(
                state=ShardState.INVALID,
                valid=False,
                reason=f"missing_array_file:{spec.filename}",
                metadata=meta,
            )
        actual_bytes = arr_path.stat().st_size
        if actual_bytes != spec.byte_size:
            return ShardVerificationResult(
                state=ShardState.INVALID,
                valid=False,
                reason=f"byte_size_mismatch:{spec.filename}:actual={actual_bytes}:expected={spec.byte_size}",
                metadata=meta,
            )
        try:
            mm = np.load(arr_path, mmap_mode="r", allow_pickle=False)
            try:
                if tuple(mm.shape) != tuple(spec.shape) or str(mm.dtype) != spec.dtype:
                    return ShardVerificationResult(
                        state=ShardState.INVALID,
                        valid=False,
                        reason=f"header_mismatch:{spec.filename}:got=({mm.shape},{mm.dtype})",
                        metadata=meta,
                    )
                if verify_finite and spec.all_finite and not _check_array_finite_chunked(mm):
                    return ShardVerificationResult(
                        state=ShardState.INVALID,
                        valid=False,
                        reason=f"non_finite_values:{spec.filename}",
                        metadata=meta,
                    )
            finally:
                _close_memmap(mm)
                del mm
        except Exception as exc:
            return ShardVerificationResult(
                state=ShardState.INVALID,
                valid=False,
                reason=f"corrupt_npy:{spec.filename}:{exc}",
                metadata=meta,
            )

        if verify_sha256:
            actual_sha = compute_sha256(arr_path)
            if actual_sha.lower() != spec.sha256.lower():
                return ShardVerificationResult(
                    state=ShardState.INVALID,
                    valid=False,
                    reason=f"sha256_mismatch:{spec.filename}",
                    metadata=meta,
                )

    return ShardVerificationResult(state=ShardState.COMPLETE, valid=True, reason="ok", metadata=meta)


def open_shard_array_memmap(layer_dir: Path | str, record_id: str, logical_name: str) -> np.ndarray:
    """Open one verified array from a shard as a read-only NumPy memmap."""
    path = Path(layer_dir) / f"{record_id}__{logical_name}.npy"
    return np.load(path, mmap_mode="r", allow_pickle=False)


def open_verified_shard_array(
    layer_dir: Path | str,
    record_id: str,
    logical_name: str,
    *,
    expected_causality_tag: str | None = None,
    expected_fingerprint: str | None = None,
    verify_sha256: bool = False,
) -> np.ndarray:
    """Open a shard array as read-only memmap ONLY after verifying COMPLETE status and causality tag."""
    ver = verify_shard_integrity(
        layer_dir,
        record_id,
        expected_fingerprint=expected_fingerprint,
        expected_causality_tag=expected_causality_tag,
        expected_array_names=(logical_name,),
        verify_sha256=verify_sha256,
    )
    if not ver.valid:
        if "causality_tag_mismatch" in ver.reason:
            raise BranchMixError(
                f"Branch causality mismatch for '{record_id}' ({logical_name}): {ver.reason}"
            )
        raise ValueError(f"Shard '{record_id}' failed verification before open: {ver.reason}")
    return open_shard_array_memmap(layer_dir, record_id, logical_name)


# ---------------------------------------------------------------------------
# Per-record chunked HDF5 benchmark helper & end-to-end batch materializers
# ---------------------------------------------------------------------------


def write_hdf5_shard_atomic(
    dest_h5_path: Path | str,
    datasets: Mapping[str, np.ndarray],
    *,
    chunk_rows: int = 1,
    compression: str | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> Path:
    """Write a per-record chunked HDF5 shard atomically for apples-to-apples storage benchmarking."""
    dest = Path(dest_h5_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    try:
        with h5py.File(tmp_path, "w") as hf:
            for name, raw_arr in datasets.items():
                arr = np.ascontiguousarray(raw_arr)
                chunks: tuple[int, ...] | None = None
                if arr.ndim >= 1 and arr.shape[0] > 0:
                    c0 = max(1, min(int(chunk_rows), int(arr.shape[0])))
                    chunks = (c0, *arr.shape[1:])
                hf.create_dataset(name, data=arr, chunks=chunks, compression=compression)
            if attrs:
                for k, v in attrs.items():
                    hf.attrs[str(k)] = v
            hf.flush()
        os.replace(tmp_path, dest)
        return dest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def materialize_batch_from_npy_memmap(
    npy_path: Path | str,
    indices: Sequence[int] | np.ndarray,
    *,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
) -> np.ndarray:
    """End-to-end materialized batch read (indexing + contiguous RAM copy) from a .npy memmap."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    mm = np.load(Path(npy_path), mmap_mode="r", allow_pickle=False)
    try:
        batch = np.array(mm[idx_arr], dtype=dtype, copy=True, order="C")
        return batch
    finally:
        _close_memmap(mm)
        del mm


def materialize_batch_from_hdf5(
    h5_path: Path | str,
    dataset_name: str,
    indices: Sequence[int] | np.ndarray,
    *,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
    rdcc_nbytes: int = 64 * 1024 * 1024,
) -> np.ndarray:
    """End-to-end materialized batch read (h5py fancy index sorted + restore order) from chunked HDF5."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    unique_idx, inv = np.unique(idx_arr, return_inverse=True)
    with h5py.File(Path(h5_path), "r", rdcc_nbytes=rdcc_nbytes) as hf:
        subset = np.asarray(hf[dataset_name][unique_idx], dtype=dtype)
    return np.ascontiguousarray(subset[inv], dtype=dtype)
