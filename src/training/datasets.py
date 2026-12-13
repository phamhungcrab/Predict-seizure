"""RAM-bounded PyTorch dataset, EpochAwareDeterministicSampler, normalizer, and provenance guard.

Tasks P02.17, P03.02, P03.05, P03.06:
  - Interfaces cleanly with the 4-layer sharded memory-mapped store in
    `src/preprocessing/storage.py` without ever preloading full X or Xds into RAM.
  - Enforces strict Branch Provenance Guard (`BranchProvenanceError`).
  - `RobustEntropyNormalizer`: fit_train-only Median/IQR with zero-IQR guard (`AUD-15`),
    mandatory `CanonicalSplitFold` window_id leakage rejection (`DataLeakageError`), and
    persisted sorted `fitted_window_ids` + SHA-256 digest.
  - `aug_v1_xds_post_decimate`: explicitly versioned post-decimation 128 Hz augmentation
    applied ONLY on `fit_train` (refused on validation/calibration/outer_test).
  - `EpochAwareDeterministicSampler`: solves `persistent_workers=True` epoch staleness and
    DataLoader prefetch mid-epoch resume by yielding structured `SampleRequest` tuples
    `(epoch, batch_idx, sample_idx, draw_idx)` and supporting exact
    `start_batch_offset = last_completed_batch_idx + 1`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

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
from src.training.split_reader import CanonicalSplitFold, DataLeakageError


AUGMENTATION_VERSION_V1_XDS: str = "aug_v1_xds_post_decimate"
AUGMENTATION_VERSION_V0_V17_REF: str = "aug_v0_v17_reference_128hz"
AUGMENTATION_VERSION_V2_RAW256: str = "aug_v2_raw_256hz"
IMBALANCE_POLICIES: frozenset[str] = frozenset(
    {
        "epoch_resampled_2to1",
        "static_v17_2to1",
        "full_unbalanced",
    }
)

BRANCH_B_STRICT_CAUSAL_TAGS: frozenset[str] = frozenset(
    {
        "CAUSAL_ZERO_LOOKAHEAD",
    }
)

BRANCH_B_RAW_NEUTRAL_TAGS: frozenset[str] = frozenset(
    {
        "SHARED_RAW_UNFILTERED",
        "BRANCH_NEUTRAL_RAW",
    }
)

BRANCH_B_ALLOWED_CAUSALITY_TAGS: frozenset[str] = (
    BRANCH_B_STRICT_CAUSAL_TAGS | BRANCH_B_RAW_NEUTRAL_TAGS | frozenset({"CAUSAL_STREAMING"})
)

NON_CAUSAL_CAUSALITY_TAGS: frozenset[str] = frozenset(
    {
        "OFFLINE_NON_CAUSAL_REFERENCE",
        "OFFLINE_NON_CAUSAL",
        "NON_CAUSAL",
    }
)


class BranchProvenanceError(DataLeakageError):
    """Raised (as a DataLeakageError subclass) when a causal Branch B consumer is handed a non-causal Branch A cache."""


class RepresentationMode(str, Enum):
    """Supported temporal input representations for Phase 03-06 PyTorch models."""

    RAW_256HZ = "raw_256hz"
    RAW_128HZ = "raw_128hz"
    MULTIBAND_128HZ = "multiband_128hz"
    MULTIBAND_256HZ = "multiband_256hz"


class SampleRequest(NamedTuple):
    """Structured per-sample index emitted by EpochAwareDeterministicSampler.

    Passing `epoch` and `draw_idx` through the sampler into `Dataset.__getitem__` guarantees
    that `persistent_workers=True` DataLoader worker copies NEVER suffer stale epoch state.
    """

    epoch: int
    batch_idx: int
    sample_idx: int
    draw_idx: int = 0


def _close_mmap_handle(arr: np.ndarray) -> None:
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def _sha256_window_ids(sorted_window_ids: Sequence[str]) -> str:
    payload = json.dumps(
        {"count": len(sorted_window_ids), "window_ids": list(sorted_window_ids)},
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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
    is_entropy_layer: bool = False,
) -> None:
    """Reject non-causal Branch A caches when loading for Branch B causal pipelines (`P06-E`).

    For `BranchMode.BRANCH_B_CAUSAL_STREAMING`:
      - Any shard carrying `branch_a` layer provenance or a non-causal tag is hard-rejected
        with `BranchProvenanceError` (subclass of `DataLeakageError`).
      - Entropy layers (`is_entropy_layer=True`) and all filtered/derived Branch B temporal
        layers STRICTLY require `causality_tag == "CAUSAL_ZERO_LOOKAHEAD"`.
      - Unfiltered branch-neutral Layer-1 shards (`layer1_shared_raw` with
        `SHARED_RAW_UNFILTERED`) remain permitted exclusively as raw temporal inputs.
    """
    if require_complete and shard_meta.state != ShardState.COMPLETE:
        raise RuntimeError(
            f"Refusing to load non-COMPLETE shard '{shard_meta.shard_id}' "
            f"(state={shard_meta.state.value})."
        )

    tag = shard_meta.causality_tag.strip()
    layer_norm = shard_meta.layer.strip().lower()

    if branch_mode == BranchMode.BRANCH_B_CAUSAL_STREAMING:
        if tag in NON_CAUSAL_CAUSALITY_TAGS or layer_norm.startswith("branch_a"):
            raise BranchProvenanceError(
                f"Branch mixing rejected: Branch B consumer requires causal provenance "
                f"('CAUSAL_ZERO_LOOKAHEAD'), but shard '{shard_meta.shard_id}' has "
                f"layer='{shard_meta.layer}', causality_tag='{shard_meta.causality_tag}'."
            )
        if is_entropy_layer:
            if tag not in BRANCH_B_STRICT_CAUSAL_TAGS:
                raise BranchProvenanceError(
                    f"Branch mixing rejected: Branch B causal entropy layer MUST carry "
                    f"causality_tag='CAUSAL_ZERO_LOOKAHEAD', but shard '{shard_meta.shard_id}' "
                    f"has layer='{shard_meta.layer}', causality_tag='{shard_meta.causality_tag}'."
                )
        else:
            is_shared_raw = (
                tag in BRANCH_B_RAW_NEUTRAL_TAGS
                and ("shared_raw" in layer_norm or "layer1" in layer_norm or layer_norm == "raw")
            )
            if not is_shared_raw and tag not in BRANCH_B_STRICT_CAUSAL_TAGS:
                raise BranchProvenanceError(
                    f"Branch mixing rejected: Branch B temporal consumer requires "
                    f"causality_tag='CAUSAL_ZERO_LOOKAHEAD' (or branch-neutral Layer-1 "
                    f"'SHARED_RAW_UNFILTERED'), but shard '{shard_meta.shard_id}' has "
                    f"layer='{shard_meta.layer}', causality_tag='{shard_meta.causality_tag}'."
                )


class RobustEntropyNormalizer:
    """Fold-specific fit_train-only Median/IQR entropy normalizer (fixes LK-02 & AUD-15)."""

    def __init__(self, *, iqr_floor: float = 1e-6, iqr_clip: float | None = None) -> None:
        if iqr_floor <= 0:
            raise ValueError(f"iqr_floor must be > 0, got {iqr_floor}")
        if iqr_clip is not None and float(iqr_clip) <= 0.0:
            raise ValueError(f"iqr_clip must be > 0 or None, got {iqr_clip}")
        self.iqr_floor: float = float(iqr_floor)
        self.iqr_clip: float | None = None if iqr_clip is None else float(iqr_clip)
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None
        self.safe_iqr_: np.ndarray | None = None
        self.zero_iqr_mask_: np.ndarray | None = None
        self.fitted_n_samples_: int = 0
        self.fitted_fold_id_: str = ""
        self.fitted_window_ids_: tuple[str, ...] = ()
        self.fitted_window_ids_sha256_: str = ""

    @property
    def is_fitted(self) -> bool:
        return self.median_ is not None and self.safe_iqr_ is not None

    def fit(
        self,
        entropy_fit_train: np.ndarray,
        *,
        split_role: SplitRole | str = SplitRole.FIT_TRAIN,
        fold_id: int | str = "",
        window_ids: Sequence[str] | None = None,
        split_fold: CanonicalSplitFold | None = None,
    ) -> RobustEntropyNormalizer:
        """Fit Median and IQR strictly on fit_train samples, rejecting any non-fit_train leakage."""
        role_val = split_role.value if isinstance(split_role, SplitRole) else str(split_role).strip()
        if role_val != SplitRole.FIT_TRAIN.value:
            raise DataLeakageError(
                f"LK-02 leakage guard: RobustEntropyNormalizer.fit() MUST only be called "
                f"with split_role='fit_train', got {role_val!r}."
            )
        arr = np.asarray(entropy_fit_train, dtype=np.float64)
        if arr.ndim < 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty >=2D entropy array, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values detected in fit_train entropy array.")

        sorted_ids: tuple[str, ...] = ()
        ids_sha = ""
        if split_fold is not None:
            if window_ids is None:
                raise DataLeakageError(
                    "When split_fold is provided, window_ids MUST be supplied for LK-02 verification."
                )
            if len(window_ids) != arr.shape[0]:
                raise ValueError(
                    f"window_ids length ({len(window_ids)}) != entropy rows ({arr.shape[0]})."
                )
            w_set = {str(w) for w in window_ids}
            forbidden = sorted(w_set & split_fold.non_fit_train_window_ids())
            if forbidden:
                raise DataLeakageError(
                    f"LK-02 leakage detected in RobustEntropyNormalizer.fit(): {len(forbidden)} "
                    f"non-fit_train window_id(s) supplied (e.g., {forbidden[:5]})."
                )
            unknown = sorted(w_set - split_fold.fit_train_window_ids)
            if unknown:
                raise DataLeakageError(
                    f"LK-02 provenance error: {len(unknown)} window_id(s) do not belong to "
                    f"fold {split_fold.fold_id} fit_train (e.g., {unknown[:5]})."
                )
            sorted_ids = tuple(sorted(str(w) for w in window_ids))
            ids_sha = _sha256_window_ids(sorted_ids)
            if not str(fold_id):
                fold_id = split_fold.fold_id
        elif window_ids is not None:
            if len(window_ids) != arr.shape[0]:
                raise ValueError(
                    f"window_ids length ({len(window_ids)}) != entropy rows ({arr.shape[0]})."
                )
            sorted_ids = tuple(sorted(str(w) for w in window_ids))
            ids_sha = _sha256_window_ids(sorted_ids)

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
        self.fitted_window_ids_ = sorted_ids
        self.fitted_window_ids_sha256_ = ids_sha
        return self

    def transform(self, entropy: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("RobustEntropyNormalizer must be fitted on fit_train first.")
        assert self.median_ is not None and self.safe_iqr_ is not None and self.zero_iqr_mask_ is not None
        arr = np.asarray(entropy, dtype=np.float32)
        out = (arr - self.median_) / self.safe_iqr_
        if np.any(self.zero_iqr_mask_):
            out = np.where(self.zero_iqr_mask_, 0.0, out)
        if self.iqr_clip is not None:
            out = np.clip(out, -self.iqr_clip, self.iqr_clip)
        return np.asarray(out, dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize unfitted RobustEntropyNormalizer.")
        assert self.median_ is not None and self.iqr_ is not None and self.zero_iqr_mask_ is not None
        payload: dict[str, Any] = {
            "iqr_floor": self.iqr_floor,
            "iqr_clip": self.iqr_clip,
            "fitted_n_samples": self.fitted_n_samples_,
            "fitted_fold_id": self.fitted_fold_id_,
            "fitted_window_ids": list(self.fitted_window_ids_),
            "fitted_window_ids_sha256": self.fitted_window_ids_sha256_,
            "median": self.median_.tolist(),
            "iqr": self.iqr_.tolist(),
            "zero_iqr_mask": self.zero_iqr_mask_.tolist(),
        }
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RobustEntropyNormalizer:
        raw_clip = payload.get("iqr_clip")
        norm = cls(
            iqr_floor=float(payload["iqr_floor"]),
            iqr_clip=None if raw_clip is None else float(raw_clip),
        )
        norm.median_ = np.asarray(payload["median"], dtype=np.float32)
        norm.iqr_ = np.asarray(payload["iqr"], dtype=np.float32)
        norm.zero_iqr_mask_ = np.asarray(payload["zero_iqr_mask"], dtype=bool)
        norm.safe_iqr_ = np.where(norm.zero_iqr_mask_, 1.0, norm.iqr_).astype(np.float32)
        norm.fitted_n_samples_ = int(payload["fitted_n_samples"])
        norm.fitted_fold_id_ = str(payload.get("fitted_fold_id", ""))
        raw_ids = payload.get("fitted_window_ids") or []
        norm.fitted_window_ids_ = tuple(str(w) for w in raw_ids)
        norm.fitted_window_ids_sha256_ = str(payload.get("fitted_window_ids_sha256", ""))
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
    segment_id: str = ""
    patient_start_time: float = float("nan")
    patient_end_time: float = float("nan")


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


def aug_v1_xds_post_decimate(
    temporal: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_std_rel: float = 0.01,
    gain_low: float = 0.85,
    gain_high: float = 1.15,
    max_shift_samples: int = 5,
) -> np.ndarray:
    """Versioned post-decimation 128 Hz Xds augmentation (`aug_v1_xds_post_decimate`).

    Applied strictly on `fit_train` post-decimation multiband tensors (`[F, C, T]` or `[F*C, T]`).
    Explicitly distinct from `pipeline_3e_v17`'s pre-decimation 256 Hz `_augment_window` and
    avoids circular `np.roll` discontinuity and polarity inversion by using edge-replicated shift.
    """
    x = np.array(temporal, dtype=np.float32, copy=True)
    op = int(rng.integers(0, 4))
    if op == 0:
        scale = float(np.std(x)) + 1e-6
        x += rng.normal(0.0, noise_std_rel * scale, size=x.shape).astype(np.float32)
    elif op == 1:
        x *= np.float32(rng.uniform(gain_low, gain_high))
    elif op == 2 and max_shift_samples > 0 and x.shape[-1] > 2 * max_shift_samples:
        shift = int(rng.integers(-max_shift_samples, max_shift_samples + 1))
        if shift > 0:
            pad_edge = np.repeat(x[..., :1], shift, axis=-1)
            x = np.concatenate([pad_edge, x[..., :-shift]], axis=-1)
        elif shift < 0:
            k = -shift
            pad_edge = np.repeat(x[..., -1:], k, axis=-1)
            x = np.concatenate([x[..., k:], pad_edge], axis=-1)
    else:
        scale = float(np.std(x)) + 1e-6
        gain = np.float32(rng.uniform(0.95, 1.05))
        x = (x * gain + rng.normal(0.0, 0.5 * noise_std_rel * scale, size=x.shape)).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def aug_v0_v17_reference_128hz(
    temporal: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_std_rel: float = 0.01,
    gain_low: float = 0.85,
    gain_high: float = 1.15,
    roll_low: int = -5,
    roll_high: int = 5,
    polarity_flip_prob: float = 0.25,
) -> np.ndarray:
    """Upstream-aligned `pipeline_3e_v17` (L552-565) 4-operator augmentation on 128 Hz `Xds`.

    Explicitly versioned (`aug_v0_v17_reference_128hz`) for the Branch A Architecture 1 `A0`
    upstream-aligned PyTorch reference configuration (NOT exact legacy pre-decimation Keras
    reproduction: applies post-decimation on 128 Hz `[F, C, T]` `fit_train` positive windows
    under deterministic PyTorch `SeedManager` rather than pre-decimation 256 Hz NumPy
    `RandomState`). Preserves all 4 equal-probability upstream operators:
      - `op=0`: Gaussian noise `N(0, 0.01 * (std + 1e-6))`
      - `op=1`: Uniform amplitude scaling `U(0.85, 1.15)`
      - `op=2`: Circular `np.roll` by `[-5, 5)` samples at 128 Hz (matching `[-10, 10)` at 256 Hz)
      - `op=3`: Independent 25% per-channel polarity flip (`x[:, flip, :] *= -1` on `[F, C, T]`)
    """
    x = np.array(temporal, dtype=np.float32, copy=True)
    op = int(rng.integers(0, 4))
    if op == 0:
        scale = float(np.std(x)) + 1e-6
        x += rng.normal(0.0, noise_std_rel * scale, size=x.shape).astype(np.float32)
    elif op == 1:
        x *= np.float32(rng.uniform(gain_low, gain_high))
    elif op == 2:
        shift = int(rng.integers(roll_low, roll_high))
        x = np.roll(x, shift, axis=-1)
    else:
        if x.ndim == 3:
            flip = rng.random(x.shape[1]) < polarity_flip_prob
            x[:, flip, :] *= np.float32(-1.0)
        elif x.ndim == 2:
            flip = rng.random(x.shape[0]) < polarity_flip_prob
            x[flip, :] *= np.float32(-1.0)
        else:
            raise ValueError(f"aug_v0_v17_reference_128hz expects 2D or 3D array, got {x.shape}")
    return np.ascontiguousarray(x, dtype=np.float32)


def aug_v2_raw_256hz(
    temporal: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_std_rel: float = 0.01,
    gain_low: float = 0.85,
    gain_high: float = 1.15,
    max_shift_samples: int = 10,
) -> np.ndarray:
    """Versioned full-rate 256 Hz EEG augmentation (`aug_v2_raw_256hz`).

    Physically safe edge-replicated temporal shift (`±10` samples ≈ `±39 ms` at 256 Hz,
    matching `±5` samples at 128 Hz), Gaussian jitter, and amplitude scaling on `[C, T]`
    or `[F, C, T]` `fit_train` windows without circular wrap-around or polarity inversion.
    """
    return aug_v1_xds_post_decimate(
        temporal,
        rng,
        noise_std_rel=noise_std_rel,
        gain_low=gain_low,
        gain_high=gain_high,
        max_shift_samples=max_shift_samples,
    )


def decimate_broadband_256_to_128hz(window_ct: np.ndarray) -> np.ndarray:
    """Anti-aliased polyphase decimation (`up=1, down=2`) of `[C, T]` 256 Hz EEG to pure broadband 128 Hz."""
    from scipy.signal import resample_poly

    arr = np.asarray(window_ct, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"decimate_broadband_256_to_128hz expects 2D [C, T], got shape {arr.shape}.")
    dec = resample_poly(arr, up=1, down=2, axis=-1)
    return np.ascontiguousarray(dec, dtype=np.float32)


def per_window_zscore_2d(window_ct: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Apply zero-leakage per-window, per-channel Z-score normalization on `[C, T]` EEG."""
    arr = np.asarray(window_ct, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"per_window_zscore_2d expects 2D [C, T], got shape {arr.shape}.")
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    return np.ascontiguousarray((arr - mean) / (std + np.float32(eps)), dtype=np.float32)


def per_window_zscore_batch_3d(batch_bct: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Vectorized zero-leakage per-window, per-channel Z-score on `[B, C, T]` EEG (bit-exact with 2D)."""
    arr = np.asarray(batch_bct, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"per_window_zscore_batch_3d expects 3D [B, C, T], got shape {arr.shape}.")
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    return np.ascontiguousarray((arr - mean) / (std + np.float32(eps)), dtype=np.float32)


def _compute_on_the_fly_multiband_256hz(
    window_ct: np.ndarray,
    *,
    sfreq: float = 256.0,
    zscore_eps: float = 1e-6,
    sos_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute per-window 5-band 256 Hz Z-scored tensor `[5, C, T]` from continuous Layer 2 EEG."""
    from src.preprocessing.dsp_parity import (
        BranchAReferenceConfig,
        compute_model_ready_multiband,
        design_band_filters,
    )

    cfg = BranchAReferenceConfig(
        sfreq=float(sfreq),
        zscore_eps=float(zscore_eps),
        ds_factor=1,
    )
    resolved_sos = (
        sos_list
        if sos_list is not None
        else design_band_filters(cfg.bands, cfg.sfreq, cfg.band_filter_order)
    )
    mb = compute_model_ready_multiband(
        np.asarray(window_ct, dtype=np.float32)[None, :, :],
        cfg,
        sos_list=resolved_sos,
        ds_factor=1,
        axis_layout="bands_channels_time",
    )[0]
    return np.ascontiguousarray(mb, dtype=np.float32), resolved_sos


def resolve_augmentation_fn(version: str | None) -> StatelessAugmentationFn | None:
    """Map an explicit versioned augmentation identifier to its stateless function."""
    if version is None or str(version).strip().lower() in ("", "none", "off"):
        return None
    ver = str(version).strip()
    if ver == AUGMENTATION_VERSION_V1_XDS:
        return aug_v1_xds_post_decimate
    if ver == AUGMENTATION_VERSION_V0_V17_REF:
        return aug_v0_v17_reference_128hz
    if ver == AUGMENTATION_VERSION_V2_RAW256:
        return aug_v2_raw_256hz
    if ver == "gaussian_jitter_and_gain":
        return gaussian_jitter_and_gain_augment
    raise ValueError(
        f"Unknown augmentation version {version!r}; supported: "
        f"None, {AUGMENTATION_VERSION_V1_XDS!r}, {AUGMENTATION_VERSION_V0_V17_REF!r}, "
        f"{AUGMENTATION_VERSION_V2_RAW256!r}, 'gaussian_jitter_and_gain'."
    )


class EpochAwareDeterministicSampler(Sampler[list[SampleRequest]]):
    """Epoch-aware deterministic batch sampler resilient to persistent_workers & prefetch resume.

    Solves two subtle PyTorch DataLoader pitfalls:
      1. With `persistent_workers=True`, calling `dataset.set_epoch(e)` in the parent process
         does NOT mutate spawned/forked worker copies. This sampler encodes `epoch` and
         `draw_idx` directly inside each yielded `SampleRequest` tuple so every worker
         always derives the true epoch's stateless augmentation RNG.
      2. When training crashes or stops mid-epoch while workers have prefetched future batches,
         resuming with `start_batch_offset = last_completed_batch_idx + 1` reconstructs the
         exact deterministic epoch batch schedule and slices from the exact next uncompleted
         optimizer step — never skipping prefetched batches!
    """

    def __init__(
        self,
        samples: Sequence[WindowSampleRef],
        *,
        batch_size: int,
        seed_manager: SeedManager,
        patient_id: str,
        fold_id: int | str,
        imbalance_policy: str = "epoch_resampled_2to1",
        neg_to_pos_ratio: float = 2.0,
        drop_last: bool = False,
        shuffle: bool = True,
        epoch: int = 0,
        start_batch_offset: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if imbalance_policy not in IMBALANCE_POLICIES:
            raise ValueError(
                f"Unknown imbalance_policy={imbalance_policy!r}; expected one of {sorted(IMBALANCE_POLICIES)}."
            )
        if start_batch_offset < 0:
            raise ValueError(f"start_batch_offset must be >= 0, got {start_batch_offset}")

        self.samples = tuple(samples)
        self.batch_size = int(batch_size)
        self.seed_manager = seed_manager
        self.patient_id = str(patient_id)
        self.fold_id = fold_id
        self.imbalance_policy = imbalance_policy
        self.neg_to_pos_ratio = float(neg_to_pos_ratio)
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.epoch = int(epoch)
        self.start_batch_offset = int(start_batch_offset)

        self._pos_indices = np.asarray(
            [i for i, s in enumerate(self.samples) if s.label > 0.0], dtype=np.int64
        )
        self._neg_indices = np.asarray(
            [i for i, s in enumerate(self.samples) if s.label <= 0.0], dtype=np.int64
        )
        self._cached_epoch: int | None = None
        self._cached_batches: list[list[SampleRequest]] = []

    def set_epoch(self, epoch: int, *, start_batch_offset: int = 0) -> None:
        self.epoch = int(epoch)
        self.start_batch_offset = int(start_batch_offset)
        self._cached_epoch = None
        self._cached_batches = []

    def _build_epoch_batches(self, epoch: int) -> list[list[SampleRequest]]:
        if self._cached_epoch == epoch and self._cached_batches:
            return self._cached_batches

        if self.imbalance_policy == "full_unbalanced":
            selected = np.arange(len(self.samples), dtype=np.int64)
        else:
            if len(self._pos_indices) == 0:
                selected = np.arange(len(self.samples), dtype=np.int64)
            else:
                samp_epoch = 0 if self.imbalance_policy == "static_v17_2to1" else epoch
                samp_rng = self.seed_manager.sampling_generator(
                    patient_id=self.patient_id,
                    fold_id=self.fold_id,
                    epoch=samp_epoch,
                    component_id=f"imbalance_{self.imbalance_policy}",
                )
                n_neg = min(
                    len(self._neg_indices),
                    int(round(len(self._pos_indices) * self.neg_to_pos_ratio)),
                )
                chosen_neg = (
                    samp_rng.choice(self._neg_indices, size=n_neg, replace=False)
                    if n_neg > 0
                    else np.empty((0,), dtype=np.int64)
                )
                selected = np.concatenate([self._pos_indices, chosen_neg], axis=0)

        if self.shuffle and len(selected) > 1:
            shuf_rng = self.seed_manager.sampling_generator(
                patient_id=self.patient_id,
                fold_id=self.fold_id,
                epoch=epoch,
                component_id="epoch_batch_order",
            )
            order = shuf_rng.permutation(len(selected))
            selected = selected[order]

        batches: list[list[SampleRequest]] = []
        n_total = len(selected)
        batch_idx = 0
        for start in range(0, n_total, self.batch_size):
            chunk = selected[start : start + self.batch_size]
            if self.drop_last and len(chunk) < self.batch_size:
                break
            batches.append(
                [
                    SampleRequest(epoch=epoch, batch_idx=batch_idx, sample_idx=int(sidx), draw_idx=0)
                    for sidx in chunk
                ]
            )
            batch_idx += 1

        self._cached_epoch = epoch
        self._cached_batches = batches
        return batches

    def total_batches_in_epoch(self, epoch: int | None = None) -> int:
        ep = self.epoch if epoch is None else int(epoch)
        return len(self._build_epoch_batches(ep))

    def schedule_sha256(self, epoch: int | None = None) -> str:
        ep = self.epoch if epoch is None else int(epoch)
        batches = self._build_epoch_batches(ep)
        flat = [[r.sample_idx for r in b] for b in batches]
        encoded = json.dumps({"epoch": ep, "batches": flat}, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def state_dict(self, *, last_completed_batch_idx: int = -1) -> dict[str, Any]:
        return {
            "epoch": int(self.epoch),
            "last_completed_batch_idx": int(last_completed_batch_idx),
            "start_batch_offset": int(last_completed_batch_idx + 1),
            "batch_size": int(self.batch_size),
            "drop_last": bool(self.drop_last),
            "shuffle": bool(self.shuffle),
            "imbalance_policy": self.imbalance_policy,
            "neg_to_pos_ratio": float(self.neg_to_pos_ratio),
            "n_total_batches": self.total_batches_in_epoch(self.epoch),
            "schedule_sha256": self.schedule_sha256(self.epoch),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        ep = int(state.get("epoch", 0))
        if "last_completed_batch_idx" in state:
            offset = int(state["last_completed_batch_idx"]) + 1
        else:
            offset = int(state.get("start_batch_offset", 0))
        self.set_epoch(ep, start_batch_offset=max(0, offset))
        expected_sha = state.get("schedule_sha256")
        if expected_sha and self.schedule_sha256(ep) != str(expected_sha):
            raise RuntimeError(
                f"Sampler schedule_sha256 mismatch on resume for epoch {ep}: "
                f"reconstructed={self.schedule_sha256(ep)} != saved={expected_sha}"
            )

    def __iter__(self) -> Iterator[list[SampleRequest]]:
        batches = self._build_epoch_batches(self.epoch)
        for batch in batches[self.start_batch_offset :]:
            yield batch

    def __len__(self) -> int:
        total = self.total_batches_in_epoch(self.epoch)
        return max(0, total - self.start_batch_offset)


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


class SharedRecordTensorCache:
    """RAM-budgeted, read-only, process-wide cache of C-contiguous shard `.npy` arrays.

    Eliminates per-window OS page-fault and disk-seek overhead during random-access training
    and streaming inference across multi-fold runs while capping memory usage and gracefully
    falling back to read-only memory maps when the RAM budget is reached.
    """

    DEFAULT_MAX_CAP_BYTES: int = 18 * 1024 * 1024 * 1024
    DEFAULT_FALLBACK_BYTES: int = 4 * 1024 * 1024 * 1024

    def __init__(self, max_ram_bytes: int | None = None) -> None:
        if max_ram_bytes is None:
            resolved_budget = self._detect_default_budget_bytes()
        else:
            if int(max_ram_bytes) < 0:
                raise ValueError(f"max_ram_bytes must be >= 0, got {max_ram_bytes}")
            resolved_budget = int(max_ram_bytes)
        self.max_ram_bytes: int = resolved_budget
        self._arrays: dict[Path, np.ndarray] = {}
        self._current_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._budget_fallbacks: int = 0

    @classmethod
    def _detect_default_budget_bytes(cls) -> int:
        try:
            import psutil

            avail = int(psutil.virtual_memory().available)
            return min(int(avail * 0.55), cls.DEFAULT_MAX_CAP_BYTES)
        except Exception:
            return cls.DEFAULT_FALLBACK_BYTES

    def contains(self, npy_path: Path | str) -> bool:
        return Path(npy_path).resolve() in self._arrays

    def get(self, npy_path: Path | str) -> np.ndarray | None:
        """Return a read-only C-contiguous RAM array if cached or within budget, else None."""
        key = Path(npy_path).resolve()
        cached = self._arrays.get(key)
        if cached is not None:
            self._hits += 1
            return cached

        self._misses += 1
        if self.max_ram_bytes <= 0:
            self._budget_fallbacks += 1
            return None

        mm = np.load(key, mmap_mode="r", allow_pickle=False)
        try:
            nbytes = int(mm.nbytes)
            if self._current_bytes + nbytes > self.max_ram_bytes:
                self._budget_fallbacks += 1
                return None
            # Always force an independent RAM copy so closing the mmap handle never invalidates `arr`.
            arr = np.array(mm, copy=True, order="C")
        finally:
            _close_mmap_handle(mm)

        arr.flags.writeable = False
        self._arrays[key] = arr
        self._current_bytes += int(arr.nbytes)
        return arr

    def preload_paths(self, paths: Sequence[Path | str]) -> dict[str, int]:
        loaded = 0
        skipped = 0
        for p in paths:
            if self.get(p) is not None:
                loaded += 1
            else:
                skipped += 1
        return {
            "loaded": loaded,
            "skipped": skipped,
            "current_bytes": self._current_bytes,
            "max_ram_bytes": self.max_ram_bytes,
        }

    def stats(self) -> dict[str, int]:
        return {
            "max_ram_bytes": int(self.max_ram_bytes),
            "current_bytes": int(self._current_bytes),
            "n_arrays": len(self._arrays),
            "hits": int(self._hits),
            "misses": int(self._misses),
            "budget_fallbacks": int(self._budget_fallbacks),
        }

    def clear(self) -> None:
        self._arrays.clear()
        self._current_bytes = 0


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
        if self.representation_mode in (RepresentationMode.RAW_256HZ, RepresentationMode.RAW_128HZ):
            if arr.ndim != 2:
                raise ValueError(
                    f"{self.representation_mode.value} expects 2D [C, T] window, got shape {arr.shape}"
                )
            return np.ascontiguousarray(arr.T if self.time_first else arr, dtype=np.float32)

        if arr.ndim == 3:
            if self.flatten_bands_channels:
                f_dim, c_dim, t_dim = arr.shape
                flat = arr.reshape(f_dim * c_dim, t_dim)
                return np.ascontiguousarray(flat.T if self.time_first else flat, dtype=np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            return np.ascontiguousarray(arr, dtype=np.float32)
        raise ValueError(f"Unsupported temporal tensor rank {arr.ndim} with shape {arr.shape}")

    def adapt_batch(self, temporal_batch: np.ndarray) -> np.ndarray:
        """Vectorized batch layout adapter bit-exact with stacking `adapt_sample`."""
        arr = np.asarray(temporal_batch, dtype=np.float32)
        if self.representation_mode in (RepresentationMode.RAW_256HZ, RepresentationMode.RAW_128HZ):
            if arr.ndim != 3:
                raise ValueError(
                    f"{self.representation_mode.value} batch expects 3D [B, C, T], got shape {arr.shape}"
                )
            if self.time_first:
                return np.ascontiguousarray(np.swapaxes(arr, 1, 2), dtype=np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32)

        if arr.ndim == 4:
            if self.flatten_bands_channels:
                b_dim, f_dim, c_dim, t_dim = arr.shape
                flat = arr.reshape(b_dim, f_dim * c_dim, t_dim)
                if self.time_first:
                    return np.ascontiguousarray(np.swapaxes(flat, 1, 2), dtype=np.float32)
                return np.ascontiguousarray(flat, dtype=np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 3:
            return np.ascontiguousarray(arr, dtype=np.float32)
        raise ValueError(f"Unsupported temporal batch rank {arr.ndim} with shape {arr.shape}")


class EEGWindowDataset(Dataset):
    """RAM-bounded PyTorch Dataset reading single windows lazily from sharded .npy memmaps.

    Supports both legacy integer indexing (`dataset[i]`) and `EpochAwareDeterministicSampler`
    `SampleRequest(epoch, batch_idx, sample_idx, draw_idx)` indexing so `persistent_workers=True`
    always receives the exact current epoch for stateless augmentation.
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
        split_role: SplitRole | str = SplitRole.FIT_TRAIN,
        fold_id: int | str = 0,
        epoch: int = 0,
        max_open_memmaps: int = 8,
        per_window_zscore_on_raw_256hz: bool | None = None,
        on_the_fly_256hz_multiband: bool = False,
        broadband_decimate_256_to_128hz: bool = False,
        use_entropy: bool = True,
        zscore_eps: float = 1e-6,
        shared_cache: SharedRecordTensorCache | None = None,
        preload_to_ram: bool | None = None,
    ) -> None:
        role_val = split_role.value if isinstance(split_role, SplitRole) else str(split_role).strip()
        if augment_fn is not None and role_val != SplitRole.FIT_TRAIN.value:
            raise DataLeakageError(
                f"Augmentation is strictly forbidden on split_role={role_val!r}; only 'fit_train' may augment."
            )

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
        self.split_role = role_val
        self.fold_id = fold_id
        self._epoch = int(epoch)
        self._max_open_memmaps = int(max_open_memmaps)
        # Default per-window Z-score ON strictly for offline Branch A R2/R3 (matches Module 4
        # amplitude invariance) and OFF for causal Branch B raw passthrough (prevents within-window
        # non-causal lookahead across future samples inside a 10s window).
        self.per_window_zscore_on_raw_256hz = (
            bool(branch_mode == BranchMode.BRANCH_A_OFFLINE)
            if per_window_zscore_on_raw_256hz is None
            else bool(per_window_zscore_on_raw_256hz)
        )
        self.on_the_fly_256hz_multiband = bool(on_the_fly_256hz_multiband)
        self.broadband_decimate_256_to_128hz = bool(broadband_decimate_256_to_128hz)
        if self.branch_mode == BranchMode.BRANCH_B_CAUSAL_STREAMING:
            if self.broadband_decimate_256_to_128hz:
                raise BranchProvenanceError(
                    "Branch mixing rejected: on-the-fly scipy.signal.resample_poly decimation is non-causal "
                    "and forbidden under BranchMode.BRANCH_B_CAUSAL_STREAMING; use precomputed causal "
                    "branch_b/B_causal_broadband_128hz shards instead."
                )
            if self.on_the_fly_256hz_multiband or self.representation_mode == RepresentationMode.MULTIBAND_256HZ:
                raise BranchProvenanceError(
                    "Branch mixing rejected: on-the-fly sosfiltfilt multiband extraction is non-causal "
                    "and forbidden under BranchMode.BRANCH_B_CAUSAL_STREAMING; use CausalMultibandFilterbank shards."
                )
        self.use_entropy = bool(use_entropy)
        self.zscore_eps = float(zscore_eps)
        self.entropy_cache_bytes_read: int = 0
        self._memmap_pool: _BoundedMemmapPool | None = None
        self._sos_256_cache: list[np.ndarray] | None = None
        self._entropy_dim_inferred: int | None = None
        # True zero-entropy I/O bypass when use_entropy=False and no existing entropy_layer_dir is bound.
        self._emit_entropy: bool = bool(
            self.entropy_layer_dir is not None
            and (self.use_entropy or self.entropy_layer_dir.exists())
        )

        self._temporal_paths: dict[str, Path] = {}
        self._temporal_is_continuous: dict[str, bool] = {}
        self._temporal_sfreq_hz: dict[str, float | None] = {}
        self._entropy_paths: dict[str, tuple[Path, ...]] = {}
        self._shard_provenance: dict[str, str] = {}
        self._shared_cache: SharedRecordTensorCache | None = shared_cache
        self.preload_to_ram: bool = (
            (shared_cache is not None) if preload_to_ram is None else bool(preload_to_ram)
        )
        self._ram_arrays: dict[Path, np.ndarray] = {}
        self._all_records_ram_resident: bool = False

        unique_records = sorted({s.record_id for s in self.samples})
        for rec_id in unique_records:
            meta = load_shard_metadata(self.temporal_layer_dir, rec_id)
            validate_branch_provenance(
                self.branch_mode, meta, require_complete=True, is_entropy_layer=False
            )
            if self.temporal_array_name not in meta.arrays:
                raise KeyError(
                    f"Logical array '{self.temporal_array_name}' missing in shard '{meta.shard_id}'. "
                    f"Available: {sorted(meta.arrays.keys())}"
                )
            spec = meta.arrays[self.temporal_array_name]
            self._temporal_paths[rec_id] = self.temporal_layer_dir / spec.filename
            self._temporal_is_continuous[rec_id] = (
                self.representation_mode
                in (
                    RepresentationMode.RAW_256HZ,
                    RepresentationMode.RAW_128HZ,
                    RepresentationMode.MULTIBAND_256HZ,
                )
                and len(spec.shape) == 2
            )
            raw_sf = meta.extra.get("sfreq_hz")
            if raw_sf is None and self.representation_mode == RepresentationMode.RAW_128HZ:
                raw_sf = 128.0
            self._temporal_sfreq_hz[rec_id] = None if raw_sf is None else float(raw_sf)
            self._shard_provenance[rec_id] = meta.causality_tag

            if self._emit_entropy and self.entropy_layer_dir is not None:
                ent_meta = load_shard_metadata(self.entropy_layer_dir, rec_id)
                validate_branch_provenance(
                    self.branch_mode, ent_meta, require_complete=True, is_entropy_layer=True
                )
                ent_files: list[Path] = []
                dim_sum = 0
                for name in self.entropy_array_names:
                    if name not in ent_meta.arrays:
                        raise KeyError(
                            f"Entropy array '{name}' missing in shard '{ent_meta.shard_id}'. "
                            f"Available: {sorted(ent_meta.arrays.keys())}"
                        )
                    arr_spec = ent_meta.arrays[name]
                    ent_files.append(self.entropy_layer_dir / arr_spec.filename)
                    dim_sum += int(np.prod(arr_spec.shape[1:])) if len(arr_spec.shape) > 1 else 1
                self._entropy_paths[rec_id] = tuple(ent_files)
                if self._entropy_dim_inferred is None:
                    self._entropy_dim_inferred = dim_sum

        if self.preload_to_ram and unique_records:
            cache = (
                self._shared_cache
                if self._shared_cache is not None
                else SharedRecordTensorCache()
            )
            all_loaded = True
            for rec_id in unique_records:
                t_path = self._temporal_paths[rec_id]
                t_arr = cache.get(t_path)
                if t_arr is not None:
                    self._ram_arrays[t_path] = t_arr
                else:
                    all_loaded = False
                if self._emit_entropy and self.use_entropy:
                    for e_path in self._entropy_paths.get(rec_id, ()):
                        e_arr = cache.get(e_path)
                        if e_arr is not None:
                            self._ram_arrays[e_path] = e_arr
                        else:
                            all_loaded = False
            self._all_records_ram_resident = all_loaded

    @property
    def all_records_ram_resident(self) -> bool:
        return bool(self._all_records_ram_resident)

    def _get_array(self, path: Path) -> np.ndarray:
        ram_arr = self._ram_arrays.get(path)
        if ram_arr is not None:
            return ram_arr
        return self._pool().get(path)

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
        state = self.__dict__.copy()
        state["_memmap_pool"] = None
        state["_sos_256_cache"] = None
        state["_ram_arrays"] = {}
        state["_shared_cache"] = None
        return state

    def __len__(self) -> int:
        return len(self.samples)

    def _read_temporal_window(self, ref: WindowSampleRef) -> np.ndarray:
        mm = self._get_array(self._temporal_paths[ref.record_id])
        if self._temporal_is_continuous[ref.record_id]:
            shard_sf = self._temporal_sfreq_hz.get(ref.record_id)
            ref_sf = float(ref.sampling_rate) if float(ref.sampling_rate) > 0.0 else 256.0
            if shard_sf is not None and abs(shard_sf - ref_sf) > 1e-3:
                scale = shard_sf / ref_sf
                s0 = int(round(ref.start_sample * scale))
                s1 = s0 + int(round((ref.end_sample - ref.start_sample) * scale))
            else:
                s0 = int(ref.start_sample)
                s1 = int(ref.end_sample)
            raw_slice = mm[:, s0:s1]
            arr = np.array(raw_slice, dtype=np.float32, copy=True, order="C")
            if self.on_the_fly_256hz_multiband or self.representation_mode == RepresentationMode.MULTIBAND_256HZ:
                mb, self._sos_256_cache = _compute_on_the_fly_multiband_256hz(
                    arr,
                    sfreq=ref_sf,
                    zscore_eps=self.zscore_eps,
                    sos_list=self._sos_256_cache,
                )
                return mb
            if self.broadband_decimate_256_to_128hz and arr.ndim == 2:
                arr = decimate_broadband_256_to_128hz(arr)
            if (
                self.representation_mode in (RepresentationMode.RAW_256HZ, RepresentationMode.RAW_128HZ)
                and self.per_window_zscore_on_raw_256hz
            ):
                return per_window_zscore_2d(arr, eps=self.zscore_eps)
            return arr
        raw_slice = mm[ref.local_window_idx]
        arr = np.array(raw_slice, dtype=np.float32, copy=True, order="C")
        if self.broadband_decimate_256_to_128hz and arr.ndim == 2:
            arr = decimate_broadband_256_to_128hz(arr)
        if (
            self.representation_mode in (RepresentationMode.RAW_256HZ, RepresentationMode.RAW_128HZ)
            and arr.ndim == 2
            and self.per_window_zscore_on_raw_256hz
        ):
            return per_window_zscore_2d(arr, eps=self.zscore_eps)
        return arr

    def _read_entropy_window(self, ref: WindowSampleRef) -> np.ndarray:
        if not self.use_entropy:
            dim = int(self._entropy_dim_inferred or 0)
            return np.zeros((dim,), dtype=np.float32)
        parts = []
        for path in self._entropy_paths[ref.record_id]:
            mm = self._get_array(path)
            part = np.array(mm[ref.local_window_idx], dtype=np.float32, copy=True).reshape(-1)
            self.entropy_cache_bytes_read += int(part.nbytes)
            parts.append(part)
        vec = np.concatenate(parts, axis=0).astype(np.float32)
        if self.entropy_normalizer is not None:
            vec = self.entropy_normalizer.transform(vec[None, :])[0]
        return vec

    def __getitem__(self, index: int | SampleRequest) -> dict[str, Any]:
        if isinstance(index, SampleRequest):
            req_epoch = int(index.epoch)
            req_batch_idx = int(index.batch_idx)
            sample_idx = int(index.sample_idx)
            draw_idx = int(index.draw_idx)
        else:
            req_epoch = self._epoch
            req_batch_idx = -1
            sample_idx = int(index)
            draw_idx = 0

        ref = self.samples[sample_idx]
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
                    epoch=req_epoch,
                    sample_id=ref.window_id,
                    draw_idx=draw_idx,
                )
                temporal = np.asarray(self.augment_fn(temporal, aug_rng), dtype=np.float32)

        inputs: dict[str, Any] = {
            "temporal": torch.from_numpy(np.ascontiguousarray(temporal, dtype=np.float32)),
        }
        if self._emit_entropy:
            ent = self._read_entropy_window(ref)
            inputs["entropy"] = torch.from_numpy(np.ascontiguousarray(ent, dtype=np.float32))

        validate_no_target_leakage_in_inputs(inputs.keys())

        return {
            "inputs": inputs,
            "target": torch.tensor(float(ref.label), dtype=torch.float32),
            "window_id": ref.window_id,
            "record_id": ref.record_id,
            "label_class": ref.label_class,
            "split_role": self.split_role,
            "sampler_epoch": req_epoch,
            "sampler_batch_idx": req_batch_idx,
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
    batch_sampler: EpochAwareDeterministicSampler | None = None,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
) -> DataLoader:
    """Create a deterministic PyTorch DataLoader supporting EpochAwareDeterministicSampler."""
    dataset.set_epoch(epoch)
    worker_init_fn = None
    if seed_manager is not None and num_workers > 0:
        worker_init_fn = seed_manager.make_worker_init_fn(
            patient_id=patient_id,
            fold_id=fold_id,
            epoch=epoch,
        )

    dl_kwargs: dict[str, Any] = {
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "worker_init_fn": worker_init_fn,
    }
    if num_workers > 0:
        dl_kwargs["persistent_workers"] = bool(persistent_workers)
        if prefetch_factor is not None:
            dl_kwargs["prefetch_factor"] = int(prefetch_factor)

    generator = None
    if seed_manager is not None:
        # Always supply an isolated torch.Generator to DataLoader (even when batch_sampler is used
        # or shuffle=False) so PyTorch's _BaseDataLoaderIter NEVER mutates the global torch CPU RNG
        # on iter(loader) — guaranteeing bit-exact num_workers=0 vs >0 and mid-epoch resume parity!
        generator = seed_manager.batch_shuffle_generator(
            patient_id=patient_id,
            fold_id=fold_id,
            epoch=epoch,
        )

    if batch_sampler is not None:
        return DataLoader(dataset, batch_sampler=batch_sampler, generator=generator, **dl_kwargs)

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=bool(drop_last),
        generator=generator,
        **dl_kwargs,
    )


def _is_contiguous_indices(indices: Sequence[int]) -> bool:
    n = len(indices)
    if n == 0:
        return False
    first = indices[0]
    if indices[-1] - first + 1 != n:
        return False
    for k in range(1, n):
        if indices[k] != first + k:
            return False
    return True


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
    per_window_zscore_on_raw_256hz: bool | None = None,
    on_the_fly_256hz_multiband: bool = False,
    broadband_decimate_256_to_128hz: bool = False,
    use_entropy: bool = True,
    zscore_eps: float = 1e-6,
    shared_cache: SharedRecordTensorCache | None = None,
    preload_to_ram: bool | None = None,
) -> Iterator[dict[str, Any]]:
    """Chronological streaming validation/inference iterator with vectorized batch gather."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if branch_mode == BranchMode.BRANCH_B_CAUSAL_STREAMING:
        if broadband_decimate_256_to_128hz:
            raise BranchProvenanceError(
                "Branch mixing rejected: on-the-fly scipy.signal.resample_poly decimation is non-causal "
                "and forbidden under BranchMode.BRANCH_B_CAUSAL_STREAMING."
            )
        if on_the_fly_256hz_multiband or representation_mode == RepresentationMode.MULTIBAND_256HZ:
            raise BranchProvenanceError(
                "Branch mixing rejected: on-the-fly sosfiltfilt multiband extraction is non-causal "
                "and forbidden under BranchMode.BRANCH_B_CAUSAL_STREAMING."
            )
    effective_zscore_raw = (
        bool(branch_mode == BranchMode.BRANCH_A_OFFLINE)
        if per_window_zscore_on_raw_256hz is None
        else bool(per_window_zscore_on_raw_256hz)
    )
    eff_preload = (shared_cache is not None) if preload_to_ram is None else bool(preload_to_ram)
    local_cache: SharedRecordTensorCache | None = (
        shared_cache
        if shared_cache is not None
        else (SharedRecordTensorCache() if eff_preload else None)
    )
    t_dir = Path(temporal_layer_dir)
    # True zero-entropy I/O bypass: never open entropy_layer_dir when use_entropy=False!
    e_dir = None if (entropy_layer_dir is None or not use_entropy) else Path(entropy_layer_dir)
    adp = adapter if adapter is not None else EEGModelInputAdapter(representation_mode)
    sos_256_cache: list[np.ndarray] | None = None

    grouped: OrderedDict[str, list[WindowSampleRef]] = OrderedDict()
    for ref in samples:
        grouped.setdefault(ref.record_id, []).append(ref)

    for rec_id, rec_refs in grouped.items():
        rec_refs_sorted = sorted(rec_refs, key=lambda r: (r.start_sample, r.local_window_idx))
        meta = load_shard_metadata(t_dir, rec_id)
        validate_branch_provenance(branch_mode, meta, require_complete=True, is_entropy_layer=False)
        spec = meta.arrays[temporal_array_name]
        is_cont = (
            representation_mode
            in (
                RepresentationMode.RAW_256HZ,
                RepresentationMode.RAW_128HZ,
                RepresentationMode.MULTIBAND_256HZ,
            )
            and len(spec.shape) == 2
        )
        raw_sf = meta.extra.get("sfreq_hz")
        if raw_sf is None and representation_mode == RepresentationMode.RAW_128HZ:
            raw_sf = 128.0
        shard_sf: float | None = None if raw_sf is None else float(raw_sf)

        t_path = t_dir / spec.filename
        opened_mmaps: list[np.ndarray] = []
        t_src: np.ndarray | None = local_cache.get(t_path) if (eff_preload and local_cache is not None) else None
        if t_src is None:
            t_src = np.load(t_path, mmap_mode="r", allow_pickle=False)
            opened_mmaps.append(t_src)

        e_srcs: list[np.ndarray] = []
        try:
            if e_dir is not None and use_entropy:
                ent_meta = load_shard_metadata(e_dir, rec_id)
                validate_branch_provenance(branch_mode, ent_meta, require_complete=True, is_entropy_layer=True)
                for name in entropy_array_names:
                    arr_spec = ent_meta.arrays[name]
                    e_path = e_dir / arr_spec.filename
                    e_arr: np.ndarray | None = (
                        local_cache.get(e_path) if (eff_preload and local_cache is not None) else None
                    )
                    if e_arr is None:
                        e_arr = np.load(e_path, mmap_mode="r", allow_pickle=False)
                        opened_mmaps.append(e_arr)
                    e_srcs.append(e_arr)

            use_per_sample_temporal = bool(
                on_the_fly_256hz_multiband
                or representation_mode == RepresentationMode.MULTIBAND_256HZ
                or broadband_decimate_256_to_128hz
            )

            for start in range(0, len(rec_refs_sorted), batch_size):
                chunk = rec_refs_sorted[start : start + batch_size]
                n_chunk = len(chunk)
                local_idxs = [int(ref.local_window_idx) for ref in chunk]
                contig_idxs = _is_contiguous_indices(local_idxs)

                if not is_cont and not use_per_sample_temporal:
                    if contig_idxs:
                        i0 = local_idxs[0]
                        raw_batch = np.array(
                            t_src[i0 : i0 + n_chunk], dtype=np.float32, copy=True, order="C"
                        )
                    else:
                        raw_batch = np.array(
                            t_src[local_idxs], dtype=np.float32, copy=True, order="C"
                        )
                    if (
                        representation_mode in (RepresentationMode.RAW_256HZ, RepresentationMode.RAW_128HZ)
                        and raw_batch.ndim == 3
                        and effective_zscore_raw
                    ):
                        raw_batch = per_window_zscore_batch_3d(raw_batch, eps=float(zscore_eps))
                    temporal_np = adp.adapt_batch(raw_batch)
                elif is_cont and not use_per_sample_temporal:
                    bounds: list[tuple[int, int]] = []
                    for ref in chunk:
                        ref_sf = float(ref.sampling_rate) if float(ref.sampling_rate) > 0.0 else 256.0
                        if shard_sf is not None and abs(shard_sf - ref_sf) > 1e-3:
                            scale = shard_sf / ref_sf
                            s0 = int(round(ref.start_sample * scale))
                            s1 = s0 + int(round((ref.end_sample - ref.start_sample) * scale))
                        else:
                            s0 = int(ref.start_sample)
                            s1 = int(ref.end_sample)
                        bounds.append((s0, s1))
                    win_len = bounds[0][1] - bounds[0][0]
                    if all((b1 - b0) == win_len for b0, b1 in bounds):
                        raw_batch = np.empty((n_chunk, int(t_src.shape[0]), win_len), dtype=np.float32)
                        for idx_i, (s0, s1) in enumerate(bounds):
                            raw_batch[idx_i] = t_src[:, s0:s1]
                        if (
                            representation_mode in (RepresentationMode.RAW_256HZ, RepresentationMode.RAW_128HZ)
                            and effective_zscore_raw
                        ):
                            raw_batch = per_window_zscore_batch_3d(raw_batch, eps=float(zscore_eps))
                        temporal_np = adp.adapt_batch(raw_batch)
                    else:
                        t_list_var = []
                        for s0, s1 in bounds:
                            arr_t = np.array(t_src[:, s0:s1], dtype=np.float32, copy=True)
                            if (
                                representation_mode in (RepresentationMode.RAW_256HZ, RepresentationMode.RAW_128HZ)
                                and effective_zscore_raw
                            ):
                                arr_t = per_window_zscore_2d(arr_t, eps=float(zscore_eps))
                            t_list_var.append(adp.adapt_sample(arr_t))
                        temporal_np = np.stack(t_list_var, axis=0).astype(np.float32)
                else:
                    t_list = []
                    for ref in chunk:
                        if is_cont:
                            ref_sf = float(ref.sampling_rate) if float(ref.sampling_rate) > 0.0 else 256.0
                            if shard_sf is not None and abs(shard_sf - ref_sf) > 1e-3:
                                scale = shard_sf / ref_sf
                                s0 = int(round(ref.start_sample * scale))
                                s1 = s0 + int(round((ref.end_sample - ref.start_sample) * scale))
                            else:
                                s0 = int(ref.start_sample)
                                s1 = int(ref.end_sample)
                            raw_slice = t_src[:, s0:s1]
                        else:
                            raw_slice = t_src[ref.local_window_idx]
                        arr_t = np.array(raw_slice, dtype=np.float32, copy=True)
                        if is_cont and (
                            on_the_fly_256hz_multiband
                            or representation_mode == RepresentationMode.MULTIBAND_256HZ
                        ):
                            arr_t, sos_256_cache = _compute_on_the_fly_multiband_256hz(
                                arr_t,
                                sfreq=float(ref.sampling_rate) if ref.sampling_rate > 0 else 256.0,
                                zscore_eps=float(zscore_eps),
                                sos_list=sos_256_cache,
                            )
                        else:
                            if broadband_decimate_256_to_128hz and arr_t.ndim == 2:
                                arr_t = decimate_broadband_256_to_128hz(arr_t)
                            if (
                                representation_mode in (RepresentationMode.RAW_256HZ, RepresentationMode.RAW_128HZ)
                                and arr_t.ndim == 2
                                and effective_zscore_raw
                            ):
                                arr_t = per_window_zscore_2d(arr_t, eps=float(zscore_eps))
                        t_list.append(adp.adapt_sample(arr_t))
                    temporal_np = np.stack(t_list, axis=0).astype(np.float32)

                inputs: dict[str, Any] = {
                    "temporal": torch.from_numpy(np.ascontiguousarray(temporal_np, dtype=np.float32)),
                }

                if use_entropy and e_srcs:
                    e_parts: list[np.ndarray] = []
                    for m in e_srcs:
                        if contig_idxs:
                            i0 = local_idxs[0]
                            part_b = np.array(m[i0 : i0 + n_chunk], dtype=np.float32, copy=True)
                        else:
                            part_b = np.array(m[local_idxs], dtype=np.float32, copy=True)
                        e_parts.append(part_b.reshape(n_chunk, -1))
                    e_batch = np.concatenate(e_parts, axis=1).astype(np.float32, copy=False)
                    if entropy_normalizer is not None:
                        e_batch = entropy_normalizer.transform(e_batch)
                    inputs["entropy"] = torch.from_numpy(np.ascontiguousarray(e_batch, dtype=np.float32))

                w_ids = [ref.window_id for ref in chunk]
                y_list = [float(ref.label) for ref in chunk]
                validate_no_target_leakage_in_inputs(inputs.keys())
                yield {
                    "record_id": rec_id,
                    "window_ids": w_ids,
                    "sample_refs": chunk,
                    "inputs": inputs,
                    "targets": torch.tensor(y_list, dtype=torch.float32),
                }
        finally:
            for mm in opened_mmaps:
                _close_mmap_handle(mm)
