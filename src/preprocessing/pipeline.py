"""Persistent multi-worker 4-layer EEG preprocessing pipeline with atomic crash recovery.

Design invariants:
  - ZERO deep-learning framework imports (`torch`, `tensorflow`) in this module or workers.
  - Persistent `ProcessPoolExecutor` reused across all EDF records (Windows `spawn`-safe).
  - Worker initializer pins BLAS/OpenMP/Numba threads to 1 inside workers only and warms Numba JIT once.
  - Workers read Layer 2 `.npy` files via `mmap_mode="r"` directly from disk paths (zero big-array IPC pickling).
  - Deterministic `(record_id, window_idx)` reassembly guarantees exact bit-for-bit identity between
    1-worker and multi-worker executions.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.integrity import compute_sha256
from src.data.schema import ChannelMappingSpec, LabelClass, ProtocolId, RecordMetadata
from src.data.timeline import LabelingConfig, PatientTimeline, index_windows
from src.preprocessing.dsp_parity import (
    BRANCH_NEUTRAL_RAW_TAG,
    BranchAReferenceConfig,
    compute_broadband_energy,
    compute_model_ready_multiband,
    compute_window_sample_bounds,
    design_band_filters,
    extract_canonical_raw_uv,
    filter_continuous_mne_reference,
)
from src.preprocessing.entropy import (
    EntropyConfig,
    EntropyFailureStats,
    compute_entropy_batch_fast,
    warmup_entropy_jit,
)
from src.preprocessing.fingerprints import (
    collect_library_versions,
    compute_entropy_feature_fingerprint,
    compute_feature_representation_fingerprint,
    compute_labeling_protocol_fingerprint,
    compute_layer1_raw_fingerprint,
    compute_multiband_feature_fingerprint,
    compute_signal_preprocessing_fingerprint,
    compute_split_fingerprint,
    compute_window_geometry_fingerprint,
    read_git_commit_provenance,
    utc_now_iso,
)
from src.preprocessing.storage import (
    ArrayArtifactSpec,
    CacheLayout,
    ShardMetadata,
    ShardState,
    _check_array_finite_chunked,
    _close_memmap,
    atomic_write_json,
    cleanup_stale_tmp_files,
    open_shard_array_memmap,
    record_failed_shard,
    shard_meta_path,
    update_registry_entry_atomic,
    verify_shard_integrity,
    write_shard_atomic,
)

log = logging.getLogger("eeg.pipeline")


# ---------------------------------------------------------------------------
# Windows spawn-safe top-level worker hooks (NO torch / tensorflow imports!)
# ---------------------------------------------------------------------------


_WORKER_SINGLE_THREAD_ENV: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _worker_init() -> None:
    """Confirm single-thread BLAS/OpenMP inside worker subprocesses and warm JIT once."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[env_var] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass
    warmup_entropy_jit()


def _entropy_worker_chunk(
    args: tuple[str, str, list[int], int, int, dict[str, Any]],
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Worker task: read Layer 2 memmap slice from path, compute raw SE/SPE/PE + energy."""
    npy_path_str, record_id, start_samples_list, win_samples, window_idx_offset, entropy_cfg_dict = args
    cfg = EntropyConfig.from_dict(entropy_cfg_dict)

    mm = np.load(npy_path_str, mmap_mode="r", allow_pickle=False)
    try:
        n_win = len(start_samples_list)
        n_ch = int(mm.shape[0])
        windows = np.empty((n_win, n_ch, win_samples), dtype=np.float32)
        for i, s0 in enumerate(start_samples_list):
            windows[i] = mm[:, s0 : s0 + win_samples]
    finally:
        _close_memmap(mm)
        del mm

    ent_res = compute_entropy_batch_fast(
        windows,
        cfg,
        record_id=record_id,
        window_id_offset=window_idx_offset,
    )
    energy = compute_broadband_energy(windows)
    return (
        window_idx_offset,
        ent_res.se,
        ent_res.spe,
        ent_res.pe,
        energy,
        ent_res.valid_mask,
        ent_res.stats.to_dict(),
    )


def _multiband_worker_chunk(
    args: tuple[str, list[int], int, int, dict[str, Any], int, str],
) -> tuple[int, np.ndarray]:
    """Worker task: read Layer 2 memmap slice from path, compute Layer 4 multiband tensor."""
    npy_path_str, start_samples_list, win_samples, window_idx_offset, dsp_cfg_dict, ds_factor, axis_layout = args
    dsp_cfg = BranchAReferenceConfig(
        sfreq=float(dsp_cfg_dict["sfreq"]),
        hp_hz=float(dsp_cfg_dict["hp_hz"]),
        lp_hz=float(dsp_cfg_dict["lp_hz"]),
        notch_freqs=tuple(float(f) for f in dsp_cfg_dict["notch_freqs"]),
        bands=tuple((float(lo), float(hi)) for lo, hi in dsp_cfg_dict["bands"]),
        band_filter_order=int(dsp_cfg_dict["band_filter_order"]),
        window_s=float(dsp_cfg_dict["window_s"]),
        step_s=float(dsp_cfg_dict["step_s"]),
        zscore_eps=float(dsp_cfg_dict["zscore_eps"]),
        ds_factor=int(ds_factor),
        decimate_ftype=str(dsp_cfg_dict["decimate_ftype"]),
        decimate_zero_phase=bool(dsp_cfg_dict["decimate_zero_phase"]),
        causality_tag=str(dsp_cfg_dict["causality_tag"]),
    )
    sos_list = design_band_filters(dsp_cfg.bands, dsp_cfg.sfreq, dsp_cfg.band_filter_order)

    mm = np.load(npy_path_str, mmap_mode="r", allow_pickle=False)
    try:
        n_win = len(start_samples_list)
        n_ch = int(mm.shape[0])
        windows = np.empty((n_win, n_ch, win_samples), dtype=np.float32)
        for i, s0 in enumerate(start_samples_list):
            windows[i] = mm[:, s0 : s0 + win_samples]
    finally:
        _close_memmap(mm)
        del mm

    mb_chunk = compute_model_ready_multiband(
        windows,
        dsp_cfg,
        sos_list=sos_list,
        ds_factor=ds_factor,
        axis_layout=axis_layout,
    )
    return window_idx_offset, mb_chunk


def _worker_probe_modules(_dummy: int) -> dict[str, Any]:
    """Diagnostic helper verifying zero torch/tensorflow imports and BLAS pinning inside workers."""
    import sys

    return {
        "pid": os.getpid(),
        "torch_loaded": "torch" in sys.modules,
        "tensorflow_loaded": "tensorflow" in sys.modules,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


class PersistentPreprocessingPool:
    """Reusable Windows-spawn-safe ProcessPoolExecutor across all EDF records."""

    def __init__(self, n_workers: int = 1) -> None:
        if n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {n_workers}")
        self.n_workers = int(n_workers)
        self._executor: ProcessPoolExecutor | None = None
        self.startup_time_s: float = 0.0

    def __enter__(self) -> PersistentPreprocessingPool:
        t0 = time.perf_counter()
        if self.n_workers == 1:
            warmup_entropy_jit()
            self.startup_time_s = time.perf_counter() - t0
            return self

        # Temporarily set single-thread env vars strictly while spawning worker processes so
        # Windows `spawn` children inherit them BEFORE importing NumPy/SciPy/Numba, then restore
        # parent process environment immediately so host/parent runtime is never mutated globally.
        saved_env: dict[str, str | None] = {k: os.environ.get(k) for k in _WORKER_SINGLE_THREAD_ENV}
        try:
            for k in _WORKER_SINGLE_THREAD_ENV:
                os.environ[k] = "1"
            self._executor = ProcessPoolExecutor(max_workers=self.n_workers, initializer=_worker_init)
            # Force all workers to finish spawn + JIT warmup cleanly so startup cost is measurable.
            futs = [self._executor.submit(_worker_probe_modules, i) for i in range(self.n_workers)]
            for fut in futs:
                fut.result()
        finally:
            for k, old_val in saved_env.items():
                if old_val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_val
        self.startup_time_s = time.perf_counter() - t0
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None

    def probe_workers(self) -> list[dict[str, Any]]:
        if self.n_workers == 1 or self._executor is None:
            return [_worker_probe_modules(0)]
        futs = [self._executor.submit(_worker_probe_modules, i) for i in range(self.n_workers)]
        return [f.result() for f in futs]

    def run_entropy_chunks(
        self,
        tasks: Sequence[tuple[str, str, list[int], int, int, dict[str, Any]]],
    ) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]]:
        if not tasks:
            return []
        if self.n_workers == 1 or self._executor is None:
            return [_entropy_worker_chunk(t) for t in tasks]
        futs = [self._executor.submit(_entropy_worker_chunk, t) for t in tasks]
        results = [fut.result() for fut in as_completed(futs)]
        results.sort(key=lambda item: item[0])
        return results

    def run_multiband_chunks(
        self,
        tasks: Sequence[tuple[str, list[int], int, int, dict[str, Any], int, str]],
    ) -> list[tuple[int, np.ndarray]]:
        if not tasks:
            return []
        if self.n_workers == 1 or self._executor is None:
            return [_multiband_worker_chunk(t) for t in tasks]
        futs = [self._executor.submit(_multiband_worker_chunk, t) for t in tasks]
        results = [fut.result() for fut in as_completed(futs)]
        results.sort(key=lambda item: item[0])
        return results


@dataclass(frozen=True)
class PreprocessingPipelineConfig:
    """Master configuration for 4-layer sharded preprocessing execution."""

    patient_id: str
    cache_root: Path = Path("cache")
    dsp: BranchAReferenceConfig = field(default_factory=BranchAReferenceConfig)
    entropy: EntropyConfig = field(default_factory=EntropyConfig)
    n_workers: int = 4
    entropy_chunk_size: int = 64
    multiband_chunk_size: int = 32
    materialize_layer4: bool = True
    layer4_ds_factor: int = 2
    layer4_axis_layout: str = "bands_channels_time"
    resume: bool = True
    verify_cached_sha256: bool = True
    branch: str = "branch_a"
    filter_tag: str = "A_offline_original_filter"
    layer4_repr_tag: str | None = None

    def effective_layer4_repr_tag(self) -> str:
        if self.layer4_repr_tag:
            return self.layer4_repr_tag
        eff_hz = int(round(self.dsp.sfreq / float(self.layer4_ds_factor)))
        return f"xds_{eff_hz}hz_{self.layer4_axis_layout}"

    def dsp_dict(self) -> dict[str, Any]:
        return {
            "sfreq": float(self.dsp.sfreq),
            "hp_hz": float(self.dsp.hp_hz),
            "lp_hz": float(self.dsp.lp_hz),
            "notch_freqs": list(self.dsp.notch_freqs),
            "bands": [list(b) for b in self.dsp.bands],
            "band_filter_order": int(self.dsp.band_filter_order),
            "window_s": float(self.dsp.window_s),
            "step_s": float(self.dsp.step_s),
            "zscore_eps": float(self.dsp.zscore_eps),
            "ds_factor": int(self.layer4_ds_factor),
            "decimate_ftype": self.dsp.decimate_ftype,
            "decimate_zero_phase": bool(self.dsp.decimate_zero_phase),
            "causality_tag": self.dsp.causality_tag,
        }


def _write_layer4_streaming_atomic(
    layer4_dir: Path,
    *,
    patient_id: str,
    record_id: str,
    filename: str,
    causality_tag: str,
    fingerprint: str,
    upstream_fingerprint: str,
    layer2_npy_path: Path,
    start_samples: np.ndarray,
    end_samples: np.ndarray,
    n_channels: int,
    cfg: PreprocessingPipelineConfig,
    pool: PersistentPreprocessingPool,
    provenance: Mapping[str, Any],
) -> ShardMetadata:
    """Stream Layer 4 multiband chunks straight to a .tmp memmap so peak RAM remains small."""
    layer4_dir.mkdir(parents=True, exist_ok=True)
    n_win = int(start_samples.size)
    n_bands = len(cfg.dsp.bands)
    win_samples = cfg.dsp.win_samples
    t_out = win_samples // int(cfg.layer4_ds_factor)

    if cfg.layer4_axis_layout == "time_major_flat":
        out_shape: tuple[int, ...] = (n_win, t_out, n_bands * n_channels)
    else:
        out_shape = (n_win, n_bands, n_channels, t_out)

    pid = os.getpid()
    x_final_name = f"{record_id}__X_multiband.npy"
    x_final_path = layer4_dir / x_final_name
    x_tmp_path = layer4_dir / f"{x_final_name}.tmp.{pid}"

    s_final_name = f"{record_id}__start_samples.npy"
    s_final_path = layer4_dir / s_final_name
    s_tmp_path = layer4_dir / f"{s_final_name}.tmp.{pid}"

    e_final_name = f"{record_id}__end_samples.npy"
    e_final_path = layer4_dir / e_final_name
    e_tmp_path = layer4_dir / f"{e_final_name}.tmp.{pid}"

    dsp_dict = cfg.dsp_dict()
    tasks: list[tuple[str, list[int], int, int, dict[str, Any], int, str]] = []
    for offset in range(0, n_win, cfg.multiband_chunk_size):
        chunk_starts = [int(s) for s in start_samples[offset : offset + cfg.multiband_chunk_size]]
        tasks.append(
            (
                str(layer2_npy_path),
                chunk_starts,
                win_samples,
                offset,
                dsp_dict,
                int(cfg.layer4_ds_factor),
                cfg.layer4_axis_layout,
            )
        )

    try:
        # Allocate output .npy directly on disk via open_memmap (bounded parent RAM).
        out_mm = np.lib.format.open_memmap(x_tmp_path, mode="w+", dtype=np.float32, shape=out_shape)
        try:
            # Execute in bounded waves so worker result queues never accumulate huge buffers in parent RAM.
            wave_size = max(1, pool.n_workers * 2)
            for wave_start in range(0, len(tasks), wave_size):
                wave_results = pool.run_multiband_chunks(tasks[wave_start : wave_start + wave_size])
                for offset, mb_chunk in wave_results:
                    out_mm[offset : offset + mb_chunk.shape[0]] = mb_chunk
            out_mm.flush()
            mm_obj = getattr(out_mm, "_mmap", None)
            if mm_obj is not None:
                mm_obj.flush()
        finally:
            _close_memmap(out_mm)
            del out_mm

        # fsync finalized temp array before verification.
        with x_tmp_path.open("rb+") as fh:
            os.fsync(fh.fileno())

        # Reopen read-only memmap and verify header/shape/dtype/finite.
        check_mm = np.load(x_tmp_path, mmap_mode="r", allow_pickle=False)
        try:
            if tuple(check_mm.shape) != out_shape or str(check_mm.dtype) != "float32":
                raise IOError(f"Layer 4 memmap header mismatch for '{record_id}': {check_mm.shape}, {check_mm.dtype}")
            is_finite = _check_array_finite_chunked(check_mm)
        finally:
            _close_memmap(check_mm)
            del check_mm

        if not is_finite:
            raise ValueError(f"Non-finite values detected in Layer 4 X_multiband for '{record_id}'.")

        # Write small start/end index arrays atomically alongside X_multiband.
        for tmp_p, arr in ((s_tmp_path, start_samples.astype(np.int64)), (e_tmp_path, end_samples.astype(np.int64))):
            with tmp_p.open("wb") as fh:
                np.save(fh, np.ascontiguousarray(arr), allow_pickle=False)
                fh.flush()
                os.fsync(fh.fileno())

        specs = {
            "X_multiband": ArrayArtifactSpec(
                logical_name="X_multiband",
                filename=x_final_name,
                shape=out_shape,
                dtype="float32",
                byte_size=x_tmp_path.stat().st_size,
                sha256=compute_sha256(x_tmp_path),
                all_finite=True,
            ),
            "start_samples": ArrayArtifactSpec(
                logical_name="start_samples",
                filename=s_final_name,
                shape=(n_win,),
                dtype="int64",
                byte_size=s_tmp_path.stat().st_size,
                sha256=compute_sha256(s_tmp_path),
                all_finite=True,
            ),
            "end_samples": ArrayArtifactSpec(
                logical_name="end_samples",
                filename=e_final_name,
                shape=(n_win,),
                dtype="int64",
                byte_size=e_tmp_path.stat().st_size,
                sha256=compute_sha256(e_tmp_path),
                all_finite=True,
            ),
        }

        os.replace(x_tmp_path, x_final_path)
        os.replace(s_tmp_path, s_final_path)
        os.replace(e_tmp_path, e_final_path)

        prov = dict(provenance)
        prov["completed_utc"] = utc_now_iso()
        prov["pid"] = pid
        meta = ShardMetadata(
            shard_id=f"layer4_model_ready:{record_id}",
            layer="layer4_model_ready",
            patient_id=patient_id,
            record_id=record_id,
            filename=filename,
            state=ShardState.COMPLETE,
            causality_tag=causality_tag,
            fingerprint=fingerprint,
            upstream_fingerprint=upstream_fingerprint,
            arrays=specs,
            extra={
                "sfreq_in_hz": float(cfg.dsp.sfreq),
                "ds_factor": int(cfg.layer4_ds_factor),
                "sfreq_out_hz": float(cfg.dsp.sfreq / float(cfg.layer4_ds_factor)),
                "axis_layout": cfg.layer4_axis_layout,
                "n_windows": n_win,
                "n_bands": n_bands,
                "n_channels": n_channels,
                "output_time_steps": t_out,
            },
            provenance=prov,
            error_message=None,
        )
        atomic_write_json(shard_meta_path(layer4_dir, record_id), meta.to_dict())
        update_registry_entry_atomic(layer4_dir, meta)
        return meta
    except Exception:
        for p in (x_tmp_path, s_tmp_path, e_tmp_path):
            p.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class RecordPreprocessingResult:
    """Execution telemetry for a single EDF across Layers 1–4."""

    record_id: str
    filename: str
    n_samples: int
    n_channels: int
    n_windows: int
    layer1_status: str
    layer2_status: str
    layer3_status: str
    layer4_status: str
    layer1_s: float
    layer2_s: float
    layer3_s: float
    layer4_s: float
    entropy_stats: dict[str, int]
    fingerprints: dict[str, str | None]
    shard_metas: dict[str, dict[str, Any] | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "filename": self.filename,
            "n_samples": self.n_samples,
            "n_channels": self.n_channels,
            "n_windows": self.n_windows,
            "layer1_status": self.layer1_status,
            "layer2_status": self.layer2_status,
            "layer3_status": self.layer3_status,
            "layer4_status": self.layer4_status,
            "layer1_s": round(self.layer1_s, 4),
            "layer2_s": round(self.layer2_s, 4),
            "layer3_s": round(self.layer3_s, 4),
            "layer4_s": round(self.layer4_s, 4),
            "entropy_stats": dict(self.entropy_stats),
            "fingerprints": dict(self.fingerprints),
        }


@dataclass(frozen=True)
class PreprocessingRunReport:
    """Aggregate report across all processed records ready for Phase 02 JSON artifact export."""

    patient_id: str
    n_records: int
    n_workers: int
    pool_startup_s: float
    total_wall_s: float
    total_raw_windows: int
    label_reconciliation: dict[str, int] | None
    aggregate_entropy_stats: dict[str, int]
    stale_tmp_cleaned: dict[str, list[str]]
    records: tuple[RecordPreprocessingResult, ...]
    provenance: dict[str, Any]
    layer_dirs: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "n_records": self.n_records,
            "n_workers": self.n_workers,
            "pool_startup_s": round(self.pool_startup_s, 4),
            "total_wall_s": round(self.total_wall_s, 4),
            "windows_per_sec_overall": round(
                self.total_raw_windows / self.total_wall_s, 2
            ) if self.total_wall_s > 0 else 0.0,
            "total_raw_windows": self.total_raw_windows,
            "label_reconciliation": self.label_reconciliation,
            "aggregate_entropy_stats": dict(self.aggregate_entropy_stats),
            "stale_tmp_cleaned": dict(self.stale_tmp_cleaned),
            "layer_dirs": dict(self.layer_dirs),
            "provenance": dict(self.provenance),
            "records": [r.to_dict() for r in self.records],
        }

    def build_cache_artifact_index(self) -> dict[str, Any]:
        """Build complete machine-readable SHA-256 & byte-size index for all generated shards."""
        layers_index: dict[str, list[dict[str, Any]]] = {
            "layer1_shared_raw": [],
            "layer2_filtered": [],
            "layer3_window_features": [],
            "layer4_model_ready": [],
        }
        totals_bytes: dict[str, int] = {k: 0 for k in layers_index}

        for rec in self.records:
            for layer_key in layers_index:
                meta = rec.shard_metas.get(layer_key)
                if meta is None:
                    continue
                arr_bytes = sum(int(v["byte_size"]) for v in meta.get("arrays", {}).values())
                totals_bytes[layer_key] += arr_bytes
                layers_index[layer_key].append(
                    {
                        "record_id": rec.record_id,
                        "filename": rec.filename,
                        "state": meta.get("state"),
                        "causality_tag": meta.get("causality_tag"),
                        "fingerprint": meta.get("fingerprint"),
                        "total_bytes": arr_bytes,
                        "arrays": meta.get("arrays", {}),
                    }
                )

        return {
            "patient_id": self.patient_id,
            "n_records": self.n_records,
            "provenance": dict(self.provenance),
            "layer_total_bytes": totals_bytes,
            "grand_total_bytes": sum(totals_bytes.values()),
            "layers": layers_index,
        }


def run_patient_preprocessing(
    records: Sequence[RecordMetadata],
    edf_paths: Mapping[str, Path | str],
    channel_spec: ChannelMappingSpec,
    cfg: PreprocessingPipelineConfig,
    *,
    timeline: PatientTimeline | None = None,
    labeling_config: LabelingConfig | None = None,
    split_seed: int = 42,
    repo_root: Path | str | None = None,
) -> PreprocessingRunReport:
    """Execute crash-safe 4-layer sharded preprocessing across all records using one persistent pool."""
    cfg.dsp.validate()
    cfg.entropy.validate()
    channel_spec.validate()

    t_run_start = time.perf_counter()
    layout = CacheLayout(cache_root=Path(cfg.cache_root))
    l1_dir = layout.layer1_dir(cfg.patient_id)
    l2_dir = layout.layer2_dir(cfg.patient_id, branch=cfg.branch, filter_tag=cfg.filter_tag)
    l3_dir = layout.layer3_dir(cfg.patient_id, branch=cfg.branch)
    l4_dir = layout.layer4_dir(cfg.patient_id, branch=cfg.branch, repr_tag=cfg.effective_layer4_repr_tag())

    stale_cleaned = {
        "layer1_shared_raw": cleanup_stale_tmp_files(l1_dir),
        "layer2_filtered": cleanup_stale_tmp_files(l2_dir),
        "layer3_window_features": cleanup_stale_tmp_files(l3_dir),
        "layer4_model_ready": cleanup_stale_tmp_files(l4_dir),
    }

    provenance = {
        "started_utc": utc_now_iso(),
        "git_commit_sha": read_git_commit_provenance(repo_root),
        "library_versions": collect_library_versions(),
        "channel_mapping_id": channel_spec.channel_mapping_id,
        "causality_tag": cfg.dsp.causality_tag,
    }

    win_geo_fp = compute_window_geometry_fingerprint(
        window_s=cfg.dsp.window_s,
        step_s=cfg.dsp.step_s,
        sfreq_hz=cfg.dsp.sfreq,
    )

    # Optional label reconciliation (strictly decoupled from Layer 1-4 fingerprints!).
    label_reconciliation: dict[str, int] | None = None
    label_fp: str | None = None
    split_fp: str | None = None
    if timeline is not None:
        l_cfg = labeling_config or LabelingConfig(
            window_s=cfg.dsp.window_s,
            step_s=cfg.dsp.step_s,
            preictal_horizon_s=1800.0,
            sph_s=60.0,
            post_ictal_s=120.0,
            label_smooth=0.03,
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
        )
        indexed = index_windows(timeline, channel_mapping_id=channel_spec.channel_mapping_id, config=l_cfg)
        label_reconciliation = {
            "total_raw_windows": len(indexed),
            "valid_windows": sum(1 for w in indexed if w.label >= 0.0),
            "preictal_early_warning_windows": sum(1 for w in indexed if w.label_class == LabelClass.PREICTAL.value),
            "sph_windows_retained": sum(1 for w in indexed if w.label_class == LabelClass.SPH.value),
            "interictal_windows": sum(1 for w in indexed if w.label_class == LabelClass.INTERICTAL.value),
            "ictal_windows": sum(1 for w in indexed if w.label_class == LabelClass.ICTAL.value),
            "postictal_windows": sum(1 for w in indexed if w.label_class == LabelClass.POSTICTAL.value),
        }
        label_fp = compute_labeling_protocol_fingerprint(
            protocol_id=l_cfg.protocol.value,
            pre_ictal_s=l_cfg.preictal_horizon_s,
            sph_s=l_cfg.sph_s,
            post_ictal_s=l_cfg.post_ictal_s,
            label_smooth=l_cfg.label_smooth,
        )
        sha_digest = "".join(r.sha256 for r in records)
        split_fp = compute_split_fingerprint(
            patient_id=cfg.patient_id,
            protocol_id=l_cfg.protocol.value,
            split_seed=split_seed,
            labeling_protocol_fingerprint=label_fp,
            dataset_sha256_fingerprint=sha_digest[:64] if sha_digest else "synthetic",
        )

    agg_entropy_stats = EntropyFailureStats()
    record_results: list[RecordPreprocessingResult] = []
    total_raw_windows = 0

    with PersistentPreprocessingPool(n_workers=cfg.n_workers) as pool:
        pool_startup_s = pool.startup_time_s

        for rec in sorted(records, key=lambda r: r.record_id):
            edf_path = Path(edf_paths[rec.filename])
            edf_sha = rec.sha256 if rec.sha256 else compute_sha256(edf_path)

            l1_fp = compute_layer1_raw_fingerprint(
                raw_edf_sha256=edf_sha,
                channel_mapping_id=channel_spec.channel_mapping_id,
                canonical_channels=channel_spec.canonical_channels,
                sfreq_hz=cfg.dsp.sfreq,
                unit=channel_spec.unit,
                volts_to_unit_scale=channel_spec.volts_to_unit_scale,
            )
            l2_fp = compute_signal_preprocessing_fingerprint(
                raw_edf_sha256=edf_sha,
                channel_mapping_id=channel_spec.channel_mapping_id,
                canonical_channels=channel_spec.canonical_channels,
                sfreq_hz=cfg.dsp.sfreq,
                unit=channel_spec.unit,
                causality_tag=cfg.dsp.causality_tag,
                hp_hz=cfg.dsp.hp_hz,
                lp_hz=cfg.dsp.lp_hz,
                notch_freqs_hz=cfg.dsp.notch_freqs,
            )
            l3_fp = compute_entropy_feature_fingerprint(
                signal_preprocessing_fingerprint=l2_fp,
                window_geometry_fingerprint=win_geo_fp,
                sampen_order=cfg.entropy.sampen_order,
                sampen_tolerance_factor=cfg.entropy.sampen_tolerance_factor,
                sampen_metric=cfg.entropy.sampen_metric,
                sampen_ddof=cfg.entropy.sampen_ddof,
                perm_order=cfg.entropy.perm_order,
                perm_delay=cfg.entropy.perm_delay,
                perm_normalize=cfg.entropy.perm_normalize,
                spe_method=cfg.entropy.spe_method,
                spe_normalize=cfg.entropy.spe_normalize,
                replace_math_edge_cases_with_zero=cfg.entropy.replace_math_edge_cases_with_zero,
            )
            l4_fp = (
                compute_multiband_feature_fingerprint(
                    signal_preprocessing_fingerprint=l2_fp,
                    window_geometry_fingerprint=win_geo_fp,
                    bands=cfg.dsp.bands,
                    band_filter_order=cfg.dsp.band_filter_order,
                    zscore_eps=cfg.dsp.zscore_eps,
                    ds_factor=cfg.layer4_ds_factor,
                    decimate_ftype=cfg.dsp.decimate_ftype,
                    decimate_zero_phase=cfg.dsp.decimate_zero_phase,
                    axis_layout=cfg.layer4_axis_layout,
                )
                if cfg.materialize_layer4
                else None
            )
            feat_fp = compute_feature_representation_fingerprint(
                signal_preprocessing_fingerprint=l2_fp,
                window_geometry_fingerprint=win_geo_fp,
                entropy_fingerprint=l3_fp,
                multiband_fingerprint=l4_fp,
            )

            # ---- LAYER 1: shared_raw (branch-neutral unfiltered 256 Hz uV float32) ----
            t0 = time.perf_counter()
            l1_meta: ShardMetadata
            l1_check = (
                verify_shard_integrity(
                    l1_dir,
                    rec.record_id,
                    expected_fingerprint=l1_fp,
                    expected_array_names=("raw_eeg_uv",),
                    verify_sha256=cfg.verify_cached_sha256,
                )
                if cfg.resume
                else None
            )
            if l1_check is not None and l1_check.valid and l1_check.metadata is not None:
                l1_meta = l1_check.metadata
                l1_status = "skipped_cached"
            else:
                try:
                    raw_uv, actual_sf = extract_canonical_raw_uv(edf_path, channel_spec, target_sfreq=cfg.dsp.sfreq, n_jobs=1)
                    l1_meta = write_shard_atomic(
                        l1_dir,
                        layer="layer1_shared_raw",
                        patient_id=cfg.patient_id,
                        record_id=rec.record_id,
                        filename=rec.filename,
                        causality_tag=BRANCH_NEUTRAL_RAW_TAG,
                        fingerprint=l1_fp,
                        upstream_fingerprint=edf_sha,
                        arrays={"raw_eeg_uv": raw_uv},
                        extra={
                            "sfreq_hz": actual_sf,
                            "n_channels": int(raw_uv.shape[0]),
                            "n_samples": int(raw_uv.shape[1]),
                            "channel_mapping_id": channel_spec.channel_mapping_id,
                            "canonical_channels": list(channel_spec.canonical_channels),
                            "unit": channel_spec.unit,
                        },
                        provenance=provenance,
                    )
                    del raw_uv
                    l1_status = "built" if (l1_check is None or l1_check.state == ShardState.PENDING) else f"rebuilt:{l1_check.reason}"
                except Exception as exc:
                    record_failed_shard(
                        l1_dir,
                        layer="layer1_shared_raw",
                        patient_id=cfg.patient_id,
                        record_id=rec.record_id,
                        filename=rec.filename,
                        causality_tag=BRANCH_NEUTRAL_RAW_TAG,
                        fingerprint=l1_fp,
                        upstream_fingerprint=edf_sha,
                        error_message=str(exc),
                        provenance=provenance,
                    )
                    raise
            l1_s = time.perf_counter() - t0
            n_ch = int(l1_meta.arrays["raw_eeg_uv"].shape[0])
            n_samples = int(l1_meta.arrays["raw_eeg_uv"].shape[1])

            # ---- LAYER 2: Branch A OFFLINE_NON_CAUSAL_REFERENCE filtered 256 Hz uV float32 ----
            t0 = time.perf_counter()
            l2_meta: ShardMetadata
            l2_check = (
                verify_shard_integrity(
                    l2_dir,
                    rec.record_id,
                    expected_fingerprint=l2_fp,
                    expected_array_names=("filtered_eeg_uv",),
                    verify_sha256=cfg.verify_cached_sha256,
                )
                if cfg.resume
                else None
            )
            if l2_check is not None and l2_check.valid and l2_check.metadata is not None:
                l2_meta = l2_check.metadata
                l2_status = "skipped_cached"
            else:
                try:
                    mm_l1 = open_shard_array_memmap(l1_dir, rec.record_id, "raw_eeg_uv")
                    try:
                        filt_uv = filter_continuous_mne_reference(mm_l1, cfg.dsp.sfreq, cfg.dsp, n_jobs=1)
                    finally:
                        _close_memmap(mm_l1)
                        del mm_l1

                    l2_meta = write_shard_atomic(
                        l2_dir,
                        layer="layer2_filtered",
                        patient_id=cfg.patient_id,
                        record_id=rec.record_id,
                        filename=rec.filename,
                        causality_tag=cfg.dsp.causality_tag,
                        fingerprint=l2_fp,
                        upstream_fingerprint=l1_fp,
                        arrays={"filtered_eeg_uv": filt_uv},
                        extra={
                            "sfreq_hz": float(cfg.dsp.sfreq),
                            "n_channels": n_ch,
                            "n_samples": n_samples,
                            "hp_hz": float(cfg.dsp.hp_hz),
                            "lp_hz": float(cfg.dsp.lp_hz),
                            "notch_freqs": list(cfg.dsp.notch_freqs),
                        },
                        provenance=provenance,
                    )
                    del filt_uv
                    l2_status = "built" if (l2_check is None or l2_check.state == ShardState.PENDING) else f"rebuilt:{l2_check.reason}"
                except Exception as exc:
                    record_failed_shard(
                        l2_dir,
                        layer="layer2_filtered",
                        patient_id=cfg.patient_id,
                        record_id=rec.record_id,
                        filename=rec.filename,
                        causality_tag=cfg.dsp.causality_tag,
                        fingerprint=l2_fp,
                        upstream_fingerprint=l1_fp,
                        error_message=str(exc),
                        provenance=provenance,
                    )
                    raise
            l2_s = time.perf_counter() - t0
            l2_npy_path = l2_dir / l2_meta.arrays["filtered_eeg_uv"].filename

            start_samples, end_samples = compute_window_sample_bounds(
                n_samples,
                sfreq=cfg.dsp.sfreq,
                window_s=cfg.dsp.window_s,
                step_s=cfg.dsp.step_s,
            )
            n_win = int(start_samples.size)
            total_raw_windows += n_win

            # ---- LAYER 3: Raw window-level Entropy (SE, SPE, PE) + broadband energy ----
            t0 = time.perf_counter()
            l3_meta: ShardMetadata
            l3_check = (
                verify_shard_integrity(
                    l3_dir,
                    rec.record_id,
                    expected_fingerprint=l3_fp,
                    expected_array_names=(
                        "SE",
                        "SPE",
                        "PE",
                        "broadband_energy",
                        "entropy_valid_mask",
                        "start_samples",
                        "end_samples",
                    ),
                    verify_sha256=cfg.verify_cached_sha256,
                )
                if cfg.resume
                else None
            )
            rec_ent_stats = EntropyFailureStats()
            if l3_check is not None and l3_check.valid and l3_check.metadata is not None:
                l3_meta = l3_check.metadata
                l3_status = "skipped_cached"
                rec_ent_stats = EntropyFailureStats.from_dict(l3_meta.extra.get("entropy_failure_stats", {}))
            else:
                try:
                    ent_cfg_dict = cfg.entropy.to_dict()
                    tasks: list[tuple[str, str, list[int], int, int, dict[str, Any]]] = []
                    for offset in range(0, n_win, cfg.entropy_chunk_size):
                        chunk_starts = [int(s) for s in start_samples[offset : offset + cfg.entropy_chunk_size]]
                        tasks.append(
                            (
                                str(l2_npy_path),
                                rec.record_id,
                                chunk_starts,
                                cfg.dsp.win_samples,
                                offset,
                                ent_cfg_dict,
                            )
                        )

                    se_all = np.empty((n_win, n_ch), dtype=np.float32)
                    spe_all = np.empty((n_win, n_ch), dtype=np.float32)
                    pe_all = np.empty((n_win, n_ch), dtype=np.float32)
                    energy_all = np.empty((n_win,), dtype=np.float32)
                    mask_all = np.empty((n_win, 3, n_ch), dtype=bool)

                    chunk_results = pool.run_entropy_chunks(tasks)
                    for offset, se_c, spe_c, pe_c, en_c, mk_c, st_dict in chunk_results:
                        k = se_c.shape[0]
                        se_all[offset : offset + k] = se_c
                        spe_all[offset : offset + k] = spe_c
                        pe_all[offset : offset + k] = pe_c
                        energy_all[offset : offset + k] = en_c
                        mask_all[offset : offset + k] = mk_c
                        rec_ent_stats.merge(EntropyFailureStats.from_dict(st_dict))

                    finite_req = (
                        {"SE", "SPE", "PE", "broadband_energy"}
                        if cfg.entropy.replace_math_edge_cases_with_zero
                        else {"broadband_energy"}
                    )
                    l3_meta = write_shard_atomic(
                        l3_dir,
                        layer="layer3_window_features",
                        patient_id=cfg.patient_id,
                        record_id=rec.record_id,
                        filename=rec.filename,
                        causality_tag=cfg.dsp.causality_tag,
                        fingerprint=l3_fp,
                        upstream_fingerprint=l2_fp,
                        arrays={
                            "SE": se_all,
                            "SPE": spe_all,
                            "PE": pe_all,
                            "broadband_energy": energy_all,
                            "entropy_valid_mask": mask_all,
                            "start_samples": start_samples,
                            "end_samples": end_samples,
                        },
                        require_finite_keys=finite_req,
                        extra={
                            "sfreq_hz": float(cfg.dsp.sfreq),
                            "window_s": float(cfg.dsp.window_s),
                            "step_s": float(cfg.dsp.step_s),
                            "n_windows": n_win,
                            "n_channels": n_ch,
                            "raw_unnormalized": True,
                            "window_geometry_fingerprint": win_geo_fp,
                            "entropy_failure_stats": rec_ent_stats.to_dict(),
                        },
                        provenance=provenance,
                    )
                    l3_status = "built" if (l3_check is None or l3_check.state == ShardState.PENDING) else f"rebuilt:{l3_check.reason}"
                except Exception as exc:
                    record_failed_shard(
                        l3_dir,
                        layer="layer3_window_features",
                        patient_id=cfg.patient_id,
                        record_id=rec.record_id,
                        filename=rec.filename,
                        causality_tag=cfg.dsp.causality_tag,
                        fingerprint=l3_fp,
                        upstream_fingerprint=l2_fp,
                        error_message=str(exc),
                        provenance=provenance,
                    )
                    raise
            l3_s = time.perf_counter() - t0
            agg_entropy_stats.merge(rec_ent_stats)

            # ---- LAYER 4 (Optional): Derived multiband 128 Hz or 256 Hz shards ----
            t0 = time.perf_counter()
            l4_meta: ShardMetadata | None = None
            if not cfg.materialize_layer4 or l4_fp is None:
                l4_status = "disabled"
            else:
                l4_check = (
                    verify_shard_integrity(
                        l4_dir,
                        rec.record_id,
                        expected_fingerprint=l4_fp,
                        expected_array_names=("X_multiband", "start_samples", "end_samples"),
                        verify_sha256=cfg.verify_cached_sha256,
                    )
                    if cfg.resume
                    else None
                )
                if l4_check is not None and l4_check.valid and l4_check.metadata is not None:
                    l4_meta = l4_check.metadata
                    l4_status = "skipped_cached"
                else:
                    try:
                        l4_meta = _write_layer4_streaming_atomic(
                            l4_dir,
                            patient_id=cfg.patient_id,
                            record_id=rec.record_id,
                            filename=rec.filename,
                            causality_tag=cfg.dsp.causality_tag,
                            fingerprint=l4_fp,
                            upstream_fingerprint=l2_fp,
                            layer2_npy_path=l2_npy_path,
                            start_samples=start_samples,
                            end_samples=end_samples,
                            n_channels=n_ch,
                            cfg=cfg,
                            pool=pool,
                            provenance=provenance,
                        )
                        l4_status = (
                            "built"
                            if (l4_check is None or l4_check.state == ShardState.PENDING)
                            else f"rebuilt:{l4_check.reason}"
                        )
                    except Exception as exc:
                        record_failed_shard(
                            l4_dir,
                            layer="layer4_model_ready",
                            patient_id=cfg.patient_id,
                            record_id=rec.record_id,
                            filename=rec.filename,
                            causality_tag=cfg.dsp.causality_tag,
                            fingerprint=l4_fp,
                            upstream_fingerprint=l2_fp,
                            error_message=str(exc),
                            provenance=provenance,
                        )
                        raise
            l4_s = time.perf_counter() - t0

            record_results.append(
                RecordPreprocessingResult(
                    record_id=rec.record_id,
                    filename=rec.filename,
                    n_samples=n_samples,
                    n_channels=n_ch,
                    n_windows=n_win,
                    layer1_status=l1_status,
                    layer2_status=l2_status,
                    layer3_status=l3_status,
                    layer4_status=l4_status,
                    layer1_s=l1_s,
                    layer2_s=l2_s,
                    layer3_s=l3_s,
                    layer4_s=l4_s,
                    entropy_stats=rec_ent_stats.to_dict(),
                    fingerprints={
                        "layer1_raw_fingerprint": l1_fp,
                        "signal_preprocessing_fingerprint": l2_fp,
                        "window_geometry_fingerprint": win_geo_fp,
                        "entropy_feature_fingerprint": l3_fp,
                        "multiband_feature_fingerprint": l4_fp,
                        "feature_representation_fingerprint": feat_fp,
                        "labeling_protocol_fingerprint": label_fp,
                        "split_fingerprint": split_fp,
                    },
                    shard_metas={
                        "layer1_shared_raw": l1_meta.to_dict(),
                        "layer2_filtered": l2_meta.to_dict(),
                        "layer3_window_features": l3_meta.to_dict(),
                        "layer4_model_ready": l4_meta.to_dict() if l4_meta is not None else None,
                    },
                )
            )

    provenance["completed_utc"] = utc_now_iso()
    total_wall = time.perf_counter() - t_run_start

    return PreprocessingRunReport(
        patient_id=cfg.patient_id,
        n_records=len(record_results),
        n_workers=cfg.n_workers,
        pool_startup_s=pool_startup_s,
        total_wall_s=total_wall,
        total_raw_windows=total_raw_windows,
        label_reconciliation=label_reconciliation,
        aggregate_entropy_stats=agg_entropy_stats.to_dict(),
        stale_tmp_cleaned=stale_cleaned,
        records=tuple(record_results),
        provenance=provenance,
        layer_dirs={
            "layer1_shared_raw": str(l1_dir).replace("\\", "/"),
            "layer2_filtered": str(l2_dir).replace("\\", "/"),
            "layer3_window_features": str(l3_dir).replace("\\", "/"),
            "layer4_model_ready": str(l4_dir).replace("\\", "/"),
        },
    )
