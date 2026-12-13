"""Branch B zero-lookahead causal preprocessing cache builder (`P06-E`).

Builds all 4 Branch B causal cache layers strictly from branch-neutral Layer 1
(`shared_raw/<patient_id>`) without ever reading or mutating Branch A offline caches:
  1. `branch_b/B_causal_sosfilt_256hz/<patient_id>` (or `B_causal_minphase_fir_256hz/<patient_id>`):
     - `filtered_eeg_uv` `[C, N_samples]` @ `256 Hz`, `causality_tag="CAUSAL_ZERO_LOOKAHEAD"`
  2. `branch_b/B_causal_broadband_128hz/<patient_id>`:
     - `filtered_eeg_128hz_uv` `[C, N_samples // 2]` @ `128 Hz` via stateful `CausalPolyphaseDecimator2x`
     - `causality_tag="CAUSAL_ZERO_LOOKAHEAD"`
  3. `branch_b/model_ready/xds_128hz_causal_bands_channels_time/<patient_id>`:
     - `X_multiband` `[W, 5, C, 1280]` @ `128 Hz`, `start_samples`, `end_samples`
     - Stateful `CausalMultibandFilterbank` + window-end Z-score (or optional Stage-2 online EWMA/Welford)
     - `causality_tag="CAUSAL_ZERO_LOOKAHEAD"`
  4. `branch_b/window_features/<patient_id>`:
     - `SE`, `SPE`, `PE`, `broadband_energy`, `start_samples`, `end_samples`, `valid_mask`
     - Computed strictly on causal `256 Hz` filtered windows, `causality_tag="CAUSAL_ZERO_LOOKAHEAD"`

Concurrency invariant:
  - Parallelizes across independent `ContinuitySegmentChain`s via Windows `spawn`-safe
    `ProcessPoolExecutor` (single-thread BLAS/OpenMP/Numba inside workers, ZERO `torch`/`tensorflow`
    imports). NEVER splits a contiguous `0.0 s` chain mid-filter-state!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.schema import ChannelMappingSpec, RecordMetadata
from src.preprocessing.causal_dsp import (
    CAUSAL_ZERO_LOOKAHEAD_TAG,
    CausalDecimatorConfig,
    CausalFilterConfig,
    CausalMultibandConfig,
    CausalMultibandFilterbank,
    CausalOnlineNormalizer,
    CausalOnlineNormalizerConfig,
    CausalPolyphaseDecimator2x,
    ContinuitySegmentChain,
    FILTER_FAMILY_MINPHASE_FIR_V1,
    FILTER_FAMILY_SOS_IIR_V1,
    RESAMPLING_CAUSAL_POLYPHASE_2X,
    build_causal_filter_chain,
    build_chb01_continuity_schedule,
    normalize_multiband_window_end,
)
from src.preprocessing.dsp_parity import (
    BRANCH_NEUTRAL_RAW_TAG,
    compute_broadband_energy,
    compute_window_sample_bounds,
    extract_canonical_raw_uv,
)
from src.preprocessing.entropy import (
    EntropyConfig,
    compute_entropy_batch_fast,
    warmup_entropy_jit,
)
from src.preprocessing.fingerprints import (
    collect_library_versions,
    compute_layer1_raw_fingerprint,
    read_git_commit_provenance,
    sha256_canonical,
    utc_now_iso,
)
from src.preprocessing.storage import (
    ArrayArtifactSpec,
    CacheLayout,
    ShardMetadata,
    ShardState,
    _close_memmap,
    atomic_write_json,
    atomic_write_npy,
    cleanup_stale_tmp_files,
    shard_meta_path,
    update_registry_entry_atomic,
    verify_shard_integrity,
    write_shard_atomic,
)

BRANCH_B_PIPELINE_VERSION: str = "6.0.0"

_WORKER_SINGLE_THREAD_ENV: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _branch_b_worker_init() -> None:
    """Pin BLAS/OpenMP threads to 1 inside worker subprocesses and warm Numba entropy JIT."""
    for env_var in _WORKER_SINGLE_THREAD_ENV[:5]:
        os.environ[env_var] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass
    warmup_entropy_jit()


def compute_channel_mapping_sha256(
    channel_spec: ChannelMappingSpec | None = None,
    *,
    canonical_channels: Sequence[str] | None = None,
    channel_mapping_id: str = "",
) -> str:
    """Compute canonical SHA-256 digest binding exact montage channel order and sampling rate."""
    if channel_spec is not None:
        payload: dict[str, Any] = {
            "channel_mapping_id": str(channel_spec.channel_mapping_id),
            "montage_scheme": str(channel_spec.montage_scheme),
            "canonical_channels": list(channel_spec.canonical_channels),
            "expected_sampling_rate_hz": float(channel_spec.expected_sampling_rate_hz),
            "volts_to_unit_scale": float(channel_spec.volts_to_unit_scale),
        }
    else:
        payload = {
            "channel_mapping_id": str(channel_mapping_id),
            "canonical_channels": list(canonical_channels or ()),
        }
    return sha256_canonical(payload)


@dataclass(frozen=True)
class BranchBPipelineConfig:
    """Master configuration for Branch B 4-layer causal preprocessing cache generation."""

    patient_id: str
    cache_root: Path = Path("cache")
    filter_cfg: CausalFilterConfig = field(
        default_factory=lambda: CausalFilterConfig(filter_family=FILTER_FAMILY_SOS_IIR_V1)
    )
    decimator_cfg: CausalDecimatorConfig = field(default_factory=CausalDecimatorConfig)
    multiband_cfg: CausalMultibandConfig = field(default_factory=CausalMultibandConfig)
    entropy_cfg: EntropyConfig = field(default_factory=EntropyConfig)
    online_norm_cfg: CausalOnlineNormalizerConfig | None = None
    window_s: float = 10.0
    step_s: float = 5.0
    gap_tolerance_s: float = 0.05
    continuity_policy: str = "split_isolated_physical_continuity"
    n_workers: int = 2
    resume: bool = True
    verify_cached_sha256: bool = True
    build_broadband_256hz: bool = True
    build_broadband_128hz: bool = True
    build_multiband_128hz: bool = True
    build_entropy: bool = True
    layer2_256hz_tag: str | None = None
    layer2_128hz_tag: str = "B_causal_broadband_128hz"
    layer4_multiband_repr_tag: str = "xds_128hz_causal_bands_channels_time"
    multiband_normalization: str = "window_end_zscore"  # "window_end_zscore" | "causal_online_ewma" | "causal_online_welford"

    def effective_layer2_256hz_tag(self) -> str:
        if self.layer2_256hz_tag:
            return str(self.layer2_256hz_tag)
        if self.filter_cfg.filter_family == FILTER_FAMILY_MINPHASE_FIR_V1:
            return "B_causal_minphase_fir_256hz"
        return "B_causal_sosfilt_256hz"

    def validate(self) -> None:
        if not str(self.patient_id).strip():
            raise ValueError("patient_id must be non-empty.")
        self.filter_cfg.validate()
        self.decimator_cfg.validate()
        self.multiband_cfg.validate()
        if self.online_norm_cfg is not None:
            self.online_norm_cfg.validate()
        if self.window_s <= 0.0 or self.step_s <= 0.0:
            raise ValueError("window_s and step_s must be > 0.")
        if self.n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {self.n_workers}")
        if self.multiband_normalization not in ("window_end_zscore", "causal_online_ewma", "causal_online_welford"):
            raise ValueError(f"Unknown multiband_normalization={self.multiband_normalization!r}")

    def to_worker_dict(self) -> dict[str, Any]:
        return {
            "patient_id": str(self.patient_id),
            "cache_root": str(self.cache_root),
            "filter_cfg": self.filter_cfg.to_dict(),
            "decimator_cfg": self.decimator_cfg.to_dict(),
            "multiband_cfg": self.multiband_cfg.to_dict(),
            "entropy_cfg": self.entropy_cfg.to_dict(),
            "online_norm_cfg": None if self.online_norm_cfg is None else self.online_norm_cfg.to_dict(),
            "window_s": float(self.window_s),
            "step_s": float(self.step_s),
            "gap_tolerance_s": float(self.gap_tolerance_s),
            "continuity_policy": str(self.continuity_policy),
            "resume": bool(self.resume),
            "verify_cached_sha256": bool(self.verify_cached_sha256),
            "build_broadband_256hz": bool(self.build_broadband_256hz),
            "build_broadband_128hz": bool(self.build_broadband_128hz),
            "build_multiband_128hz": bool(self.build_multiband_128hz),
            "build_entropy": bool(self.build_entropy),
            "layer2_256hz_tag": self.effective_layer2_256hz_tag(),
            "layer2_128hz_tag": str(self.layer2_128hz_tag),
            "layer4_multiband_repr_tag": str(self.layer4_multiband_repr_tag),
            "multiband_normalization": str(self.multiband_normalization),
        }


def _load_layer1_raw_array(layer1_dir: Path, record_id: str) -> tuple[np.ndarray, str, dict[str, Any]]:
    """Read Layer-1 shared_raw shard array `[C, N]` float32 and its fingerprint/meta."""
    meta_file = shard_meta_path(layer1_dir, record_id)
    if not meta_file.is_file():
        raise FileNotFoundError(
            f"Layer-1 shared_raw shard metadata missing for '{record_id}': {meta_file}. "
            "Materialize shared_raw first or pass edf_paths + channel_spec."
        )
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if str(meta.get("state", "")) != ShardState.COMPLETE.value:
        raise RuntimeError(f"Layer-1 shard '{record_id}' is not COMPLETE (state={meta.get('state')}).")
    arrays = meta.get("arrays", {})
    arr_key = "eeg" if "eeg" in arrays else ("raw_eeg_uv" if "raw_eeg_uv" in arrays else next(iter(arrays.keys())))
    npy_path = layer1_dir / str(arrays[arr_key]["filename"])
    mm = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    try:
        arr = np.array(mm, dtype=np.float32, copy=True, order="C")
    finally:
        _close_memmap(mm)
        del mm
    return arr, str(meta.get("fingerprint", "")), meta


def _compute_chain_record_fingerprints(
    *,
    chain_entries: Sequence[Mapping[str, Any]],
    layer1_fps: Mapping[str, str],
    filter_coeff_sha: str,
    dec_coeff_sha: str,
    mb_coeff_sha: str,
    cfg_dict: Mapping[str, Any],
    channel_mapping_sha: str,
) -> dict[str, dict[str, str]]:
    """Compute chain-position-aware SHA-256 fingerprints for all 4 Branch B layers per record.

    Because causal stateful filtering carries `zi` across `CARRY_STATE` transitions within a
    chain, each record's Layer-2/3/4 fingerprint chains cleanly on its upstream chain prefix!
    """
    out: dict[str, dict[str, str]] = {}
    prefix_chain_fp = ""
    for entry in chain_entries:
        rid = str(entry["record_id"])
        l1_fp = str(layer1_fps[rid])
        l2_256_fp = sha256_canonical(
            {
                "kind": "branch_b_layer2_causal_256hz",
                "pipeline_version": BRANCH_B_PIPELINE_VERSION,
                "causality_tag": CAUSAL_ZERO_LOOKAHEAD_TAG,
                "record_id": rid,
                "layer1_fingerprint": l1_fp,
                "previous_chain_fingerprint": prefix_chain_fp if entry["action"] == "CARRY_STATE" else "",
                "continuity_action": str(entry["action"]),
                "continuity_policy": str(cfg_dict["continuity_policy"]),
                "filter_cfg": cfg_dict["filter_cfg"],
                "filter_coefficients_sha256": filter_coeff_sha,
                "channel_mapping_sha256": channel_mapping_sha,
            }
        )
        prefix_chain_fp = l2_256_fp

        l2_128_fp = sha256_canonical(
            {
                "kind": "branch_b_layer2_causal_broadband_128hz",
                "pipeline_version": BRANCH_B_PIPELINE_VERSION,
                "causality_tag": CAUSAL_ZERO_LOOKAHEAD_TAG,
                "upstream_l2_256_fp": l2_256_fp,
                "decimator_cfg": cfg_dict["decimator_cfg"],
                "decimator_coefficients_sha256": dec_coeff_sha,
            }
        )
        l4_mb_fp = sha256_canonical(
            {
                "kind": "branch_b_layer4_causal_multiband_128hz",
                "pipeline_version": BRANCH_B_PIPELINE_VERSION,
                "causality_tag": CAUSAL_ZERO_LOOKAHEAD_TAG,
                "upstream_l2_256_fp": l2_256_fp,
                "multiband_cfg": cfg_dict["multiband_cfg"],
                "multiband_coefficients_sha256": mb_coeff_sha,
                "multiband_normalization": str(cfg_dict["multiband_normalization"]),
                "online_norm_cfg": cfg_dict["online_norm_cfg"],
                "window_s": float(cfg_dict["window_s"]),
                "step_s": float(cfg_dict["step_s"]),
            }
        )
        l3_ent_fp = sha256_canonical(
            {
                "kind": "branch_b_layer3_causal_entropy",
                "pipeline_version": BRANCH_B_PIPELINE_VERSION,
                "causality_tag": CAUSAL_ZERO_LOOKAHEAD_TAG,
                "upstream_l2_256_fp": l2_256_fp,
                "entropy_cfg": cfg_dict["entropy_cfg"],
                "window_s": float(cfg_dict["window_s"]),
                "step_s": float(cfg_dict["step_s"]),
            }
        )
        out[rid] = {
            "l1": l1_fp,
            "l2_256": l2_256_fp,
            "l2_128": l2_128_fp,
            "l4_mb": l4_mb_fp,
            "l3_ent": l3_ent_fp,
        }
    return out


def _write_worker_shard_atomic_no_registry(
    layer_dir: Path,
    *,
    layer: str,
    patient_id: str,
    record_id: str,
    filename: str,
    causality_tag: str,
    fingerprint: str,
    upstream_fingerprint: str | None,
    arrays: Mapping[str, np.ndarray],
    extra: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write per-record .npy + .meta.json atomically inside parallel workers without racing on _shard_registry.json."""
    layer_dir.mkdir(parents=True, exist_ok=True)
    specs: dict[str, ArrayArtifactSpec] = {}
    for logical_name, raw_arr in arrays.items():
        final_path = layer_dir / f"{record_id}__{logical_name}.npy"
        specs[logical_name] = atomic_write_npy(
            final_path,
            raw_arr,
            logical_name=logical_name,
            require_finite=True,
        )
    prov = dict(provenance or {})
    prov.setdefault("completed_utc", utc_now_iso())
    prov["pid"] = os.getpid()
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
    atomic_write_json(shard_meta_path(layer_dir, record_id), meta.to_dict())
    return meta.to_dict()


def _shard_is_reusable(
    layer_dir: Path,
    record_id: str,
    expected_fp: str,
    *,
    verify_sha: bool,
    expected_causality_tag: str | None = None,
) -> bool:
    meta_file = shard_meta_path(layer_dir, record_id)
    if not meta_file.is_file():
        return False
    check = verify_shard_integrity(
        layer_dir,
        record_id,
        expected_fingerprint=expected_fp,
        expected_causality_tag=expected_causality_tag,
        verify_sha256=verify_sha,
        verify_finite=False,
    )
    return bool(check.valid)


def _process_continuity_chain_worker(
    args: tuple[
        dict[str, Any],
        dict[str, Any],
        str,
        dict[str, Any],
    ],
) -> dict[str, Any]:
    """Windows-spawn-safe worker executing ONE entire contiguous chain sequentially.

    Preserves exact causal filter `zi`, decimator `zi` + phase parity, multiband filterbank `zi`,
    and optional Stage-2 online normalizer across `0.0 s` contiguous EDFs inside the chain while
    enforcing clean state resets at chain boundaries (physical gaps / split-role boundaries).
    """
    chain_dict, cfg_dict, channel_mapping_sha, provenance = args
    t_start = time.perf_counter()

    patient_id = str(cfg_dict["patient_id"])
    layout = CacheLayout(Path(cfg_dict["cache_root"]))
    layer1_dir = layout.layer1_dir(patient_id)
    l2_256_dir = layout.layer2_dir(patient_id, branch="branch_b", filter_tag=str(cfg_dict["layer2_256hz_tag"]))
    l2_128_dir = layout.layer2_dir(patient_id, branch="branch_b", filter_tag=str(cfg_dict["layer2_128hz_tag"]))
    l4_mb_dir = layout.layer4_dir(patient_id, branch="branch_b", repr_tag=str(cfg_dict["layer4_multiband_repr_tag"]))
    l3_ent_dir = layout.layer3_dir(patient_id, branch="branch_b")

    filter_cfg = CausalFilterConfig.from_dict(cfg_dict["filter_cfg"])
    dec_cfg = CausalDecimatorConfig(
        input_sfreq=float(cfg_dict["decimator_cfg"]["input_sfreq"]),
        decimation_factor=int(cfg_dict["decimator_cfg"]["decimation_factor"]),
        numtaps=int(cfg_dict["decimator_cfg"]["numtaps"]),
        cutoff_hz=float(cfg_dict["decimator_cfg"]["cutoff_hz"]),
        window=str(cfg_dict["decimator_cfg"]["window"]),
        init_mode=str(cfg_dict["decimator_cfg"]["init_mode"]),
    )
    mb_cfg = CausalMultibandConfig(
        sfreq=float(cfg_dict["multiband_cfg"]["sfreq"]),
        bands=tuple((float(lo), float(hi)) for lo, hi in cfg_dict["multiband_cfg"]["bands"]),
        band_filter_order=int(cfg_dict["multiband_cfg"]["band_filter_order"]),
        ds_factor=int(cfg_dict["multiband_cfg"]["ds_factor"]),
        decimator_numtaps=int(cfg_dict["multiband_cfg"]["decimator_numtaps"]),
        decimator_cutoff_hz=float(cfg_dict["multiband_cfg"]["decimator_cutoff_hz"]),
        init_mode=str(cfg_dict["multiband_cfg"]["init_mode"]),
        zscore_eps=float(cfg_dict["multiband_cfg"]["zscore_eps"]),
    )
    ent_cfg = EntropyConfig.from_dict(cfg_dict["entropy_cfg"])

    filter_chain = build_causal_filter_chain(filter_cfg)
    decimator = CausalPolyphaseDecimator2x(dec_cfg)
    mb_bank = CausalMultibandFilterbank(mb_cfg)
    mb_online_norm: CausalOnlineNormalizer | None = None
    if cfg_dict["multiband_normalization"] in ("causal_online_ewma", "causal_online_welford"):
        if cfg_dict["online_norm_cfg"] is not None:
            on_cfg = CausalOnlineNormalizerConfig(
                mode=str(cfg_dict["online_norm_cfg"]["mode"]),
                sfreq=float(cfg_dict["online_norm_cfg"]["sfreq"]),
                ewma_tau_s=float(cfg_dict["online_norm_cfg"]["ewma_tau_s"]),
                eps=float(cfg_dict["online_norm_cfg"]["eps"]),
                clip_z=cfg_dict["online_norm_cfg"]["clip_z"],
                min_warmup_samples=int(cfg_dict["online_norm_cfg"]["min_warmup_samples"]),
            )
        else:
            mode_str = "ewma" if cfg_dict["multiband_normalization"] == "causal_online_ewma" else "welford"
            on_cfg = CausalOnlineNormalizerConfig(mode=mode_str, sfreq=mb_cfg.output_sfreq)
        mb_online_norm = CausalOnlineNormalizer(on_cfg)

    entries: list[dict[str, Any]] = list(chain_dict["entries"])

    # Pre-read Layer-1 fingerprints for this chain to check whether the entire chain is already cached.
    l1_fps: dict[str, str] = {}
    for entry in entries:
        rid = str(entry["record_id"])
        meta_file = shard_meta_path(layer1_dir, rid)
        if not meta_file.is_file():
            raise FileNotFoundError(f"Missing Layer-1 shared_raw metadata for '{rid}': {meta_file}")
        meta_l1 = json.loads(meta_file.read_text(encoding="utf-8"))
        l1_fps[rid] = str(meta_l1.get("fingerprint", ""))

    fp_map = _compute_chain_record_fingerprints(
        chain_entries=entries,
        layer1_fps=l1_fps,
        filter_coeff_sha=filter_chain.coefficients_sha256,
        dec_coeff_sha=decimator.coefficients_sha256,
        mb_coeff_sha=mb_bank.coefficients_sha256,
        cfg_dict=cfg_dict,
        channel_mapping_sha=channel_mapping_sha,
    )

    resume = bool(cfg_dict["resume"])
    verify_sha = bool(cfg_dict["verify_cached_sha256"])

    # If ALL enabled layers for ALL records in this chain are already verified on disk, fast-skip entire chain!
    if resume:
        all_cached = True
        for entry in entries:
            rid = str(entry["record_id"])
            fps = fp_map[rid]
            if cfg_dict["build_broadband_256hz"] and not _shard_is_reusable(
                l2_256_dir, rid, fps["l2_256"], verify_sha=verify_sha
            ):
                all_cached = False
                break
            if cfg_dict["build_broadband_128hz"] and not _shard_is_reusable(
                l2_128_dir, rid, fps["l2_128"], verify_sha=verify_sha
            ):
                all_cached = False
                break
            if cfg_dict["build_multiband_128hz"] and not _shard_is_reusable(
                l4_mb_dir, rid, fps["l4_mb"], verify_sha=verify_sha
            ):
                all_cached = False
                break
            if cfg_dict["build_entropy"] and not _shard_is_reusable(
                l3_ent_dir, rid, fps["l3_ent"], verify_sha=verify_sha
            ):
                all_cached = False
                break
        if all_cached:
            return {
                "chain_id": str(chain_dict["chain_id"]),
                "records_processed": len(entries),
                "reused_chain": True,
                "wall_s": round(time.perf_counter() - t_start, 4),
                "record_summaries": [
                    {
                        "record_id": str(e["record_id"]),
                        "continuity_action": str(e["action"]),
                        "reused": True,
                    }
                    for e in entries
                ],
            }

    # Execute chain sequentially from record 0 -> record K-1, preserving causal filter state across CARRY_STATE!
    filter_chain.reset()
    decimator.reset()
    mb_bank.reset()
    if mb_online_norm is not None:
        mb_online_norm.reset()

    window_s = float(cfg_dict["window_s"])
    step_s = float(cfg_dict["step_s"])
    sfreq = float(filter_cfg.sfreq)
    ds_factor = int(mb_cfg.ds_factor)
    win_256 = int(round(window_s * sfreq))
    win_128 = win_256 // ds_factor

    record_summaries: list[dict[str, Any]] = []
    committed_metas: list[tuple[str, dict[str, Any]]] = []
    for entry in entries:
        rid = str(entry["record_id"])
        fname = str(entry["filename"])
        fps = fp_map[rid]
        raw_uv, l1_fp, _ = _load_layer1_raw_array(layer1_dir, rid)
        n_channels, n_samples = int(raw_uv.shape[0]), int(raw_uv.shape[1])

        # 1. Layer-2 Causal 256 Hz Broadband Filtering (carries `zi` across CARRY_STATE!)
        y256 = filter_chain.process_chunk(raw_uv, return_float64=False)
        common_extra: dict[str, Any] = {
            "pipeline_version": BRANCH_B_PIPELINE_VERSION,
            "filter_family": filter_cfg.filter_family,
            "filter_causality": "causal_forward_only",
            "filter_coefficients_sha256": filter_chain.coefficients_sha256,
            "filter_init_mode": filter_cfg.init_mode,
            "filter_state_policy": str(cfg_dict["continuity_policy"]),
            "continuity_chain_id": str(chain_dict["chain_id"]),
            "continuity_action": str(entry["action"]),
            "carry_state_from": entry["carry_state_from"],
            "warmup_s": float(filter_cfg.warmup_s),
            "channel_mapping_sha256": channel_mapping_sha,
            "sfreq_hz": sfreq,
            "n_channels": n_channels,
            "n_samples": n_samples,
        }

        if cfg_dict["build_broadband_256hz"] and not (
            resume and _shard_is_reusable(l2_256_dir, rid, fps["l2_256"], verify_sha=verify_sha)
        ):
            m_dict = _write_worker_shard_atomic_no_registry(
                l2_256_dir,
                layer="branch_b_layer2_causal_256hz",
                patient_id=patient_id,
                record_id=rid,
                filename=fname,
                causality_tag=CAUSAL_ZERO_LOOKAHEAD_TAG,
                fingerprint=fps["l2_256"],
                upstream_fingerprint=l1_fp,
                arrays={"filtered_eeg_uv": y256},
                extra={
                    **common_extra,
                    "filtering_scope": "continuous_causal_stream_256hz",
                    "resampling_semantics": "none_native_256hz",
                },
                provenance=provenance,
            )
            committed_metas.append((str(l2_256_dir), m_dict))

        # 2. Layer-2 Causal 128 Hz Anti-Aliased Broadband (carries decimator `zi` + phase parity!)
        if cfg_dict["build_broadband_128hz"]:
            y128 = decimator.process_chunk(y256, return_float64=False)
            if not (resume and _shard_is_reusable(l2_128_dir, rid, fps["l2_128"], verify_sha=verify_sha)):
                m_dict = _write_worker_shard_atomic_no_registry(
                    l2_128_dir,
                    layer="branch_b_layer2_causal_broadband_128hz",
                    patient_id=patient_id,
                    record_id=rid,
                    filename=fname,
                    causality_tag=CAUSAL_ZERO_LOOKAHEAD_TAG,
                    fingerprint=fps["l2_128"],
                    upstream_fingerprint=fps["l2_256"],
                    arrays={"filtered_eeg_128hz_uv": y128},
                    extra={
                        **common_extra,
                        "sfreq_hz": float(dec_cfg.output_sfreq),
                        "source_sfreq_hz": sfreq,
                        "decimation_factor": int(dec_cfg.decimation_factor),
                        "decimator_coefficients_sha256": decimator.coefficients_sha256,
                        "filtering_scope": "continuous_causal_stream_decimated_128hz",
                        "resampling_semantics": RESAMPLING_CAUSAL_POLYPHASE_2X,
                        "n_samples_128hz": int(y128.shape[-1]),
                    },
                    provenance=provenance,
                )
                committed_metas.append((str(l2_128_dir), m_dict))

        starts, ends = compute_window_sample_bounds(
            n_samples,
            sfreq=sfreq,
            window_s=window_s,
            step_s=step_s,
        )
        n_win = int(starts.size)

        # 3. Layer-4 Causal 5-Band 128 Hz Multiband Tensor `[W, 5, C, 1280]`
        if cfg_dict["build_multiband_128hz"]:
            mb_stream = mb_bank.process_chunk(y256, return_float64=False)  # (B, C, T_out)
            if mb_online_norm is not None:
                mb_stream = mb_online_norm.process_chunk(mb_stream, return_float64=False)
            if not (resume and _shard_is_reusable(l4_mb_dir, rid, fps["l4_mb"], verify_sha=verify_sha)):
                n_bands = int(mb_stream.shape[0])
                t_out_avail = int(mb_stream.shape[-1])
                x_mb = np.zeros((n_win, n_bands, n_channels, win_128), dtype=np.float32)
                use_win_end_z = cfg_dict["multiband_normalization"] == "window_end_zscore"
                for wi, s0_256 in enumerate(starts):
                    s0_out = int(s0_256) // ds_factor
                    s1_out = s0_out + win_128
                    if s1_out > t_out_avail:
                        # Handle rare odd-length tail cleanly without ever reading past record boundary.
                        pad_need = s1_out - t_out_avail
                        piece = mb_stream[:, :, s0_out:t_out_avail]
                        win_bct = np.concatenate(
                            [piece, np.repeat(piece[:, :, -1:], pad_need, axis=-1)], axis=-1
                        )
                    else:
                        win_bct = mb_stream[:, :, s0_out:s1_out]
                    if use_win_end_z:
                        win_bct = normalize_multiband_window_end(win_bct, eps=float(mb_cfg.zscore_eps))
                    x_mb[wi] = win_bct

                m_dict = _write_worker_shard_atomic_no_registry(
                    l4_mb_dir,
                    layer="branch_b_layer4_causal_multiband_128hz",
                    patient_id=patient_id,
                    record_id=rid,
                    filename=fname,
                    causality_tag=CAUSAL_ZERO_LOOKAHEAD_TAG,
                    fingerprint=fps["l4_mb"],
                    upstream_fingerprint=fps["l2_256"],
                    arrays={
                        "X_multiband": x_mb,
                        "start_samples": starts,
                        "end_samples": ends,
                    },
                    extra={
                        **common_extra,
                        "sfreq_hz": float(mb_cfg.output_sfreq),
                        "source_sfreq_hz": sfreq,
                        "ds_factor": ds_factor,
                        "n_bands": n_bands,
                        "n_windows": n_win,
                        "multiband_coefficients_sha256": mb_bank.coefficients_sha256,
                        "filtering_scope": "continuous_causal_5band_sos_stream",
                        "resampling_semantics": (
                            RESAMPLING_CAUSAL_POLYPHASE_2X if ds_factor == 2 else "none_native_256hz"
                        ),
                        "normalization_semantics": str(cfg_dict["multiband_normalization"]),
                    },
                    provenance=provenance,
                )
                committed_metas.append((str(l4_mb_dir), m_dict))

        # 4. Layer-3 Causal Entropy Features (`SE`, `SPE`, `PE` strictly from causal 256 Hz windows)
        if cfg_dict["build_entropy"] and not (
            resume and _shard_is_reusable(l3_ent_dir, rid, fps["l3_ent"], verify_sha=verify_sha)
        ):
            if n_win > 0:
                windows_256 = np.stack(
                    [y256[:, int(s0) : int(s1)] for s0, s1 in zip(starts, ends)], axis=0
                ).astype(np.float32, copy=False)
                ent_res = compute_entropy_batch_fast(windows_256, ent_cfg, record_id=rid, window_id_offset=0)
                energy = compute_broadband_energy(windows_256)
                se_arr, spe_arr, pe_arr = ent_res.se, ent_res.spe, ent_res.pe
                valid_mask = ent_res.valid_mask
                ent_stats = ent_res.stats.to_dict()
            else:
                se_arr = np.zeros((0, n_channels), dtype=np.float32)
                spe_arr = np.zeros((0, n_channels), dtype=np.float32)
                pe_arr = np.zeros((0, n_channels), dtype=np.float32)
                energy = np.zeros((0, n_channels), dtype=np.float32)
                valid_mask = np.zeros((0, n_channels), dtype=bool)
                ent_stats = {"total_channel_windows": 0}

            m_dict = _write_worker_shard_atomic_no_registry(
                l3_ent_dir,
                layer="branch_b_layer3_causal_entropy",
                patient_id=patient_id,
                record_id=rid,
                filename=fname,
                causality_tag=CAUSAL_ZERO_LOOKAHEAD_TAG,
                fingerprint=fps["l3_ent"],
                upstream_fingerprint=fps["l2_256"],
                arrays={
                    "SE": se_arr,
                    "SPE": spe_arr,
                    "PE": pe_arr,
                    "broadband_energy": energy,
                    "start_samples": starts,
                    "end_samples": ends,
                    "valid_mask": valid_mask,
                },
                extra={
                    **common_extra,
                    "n_windows": n_win,
                    "entropy_algorithm_and_input_causality": "antropy_numba_se_spe_pe_on_causal_sosfilt_256hz_windows",
                    "entropy_failure_stats": ent_stats,
                },
                provenance=provenance,
            )
            committed_metas.append((str(l3_ent_dir), m_dict))

        record_summaries.append(
            {
                "record_id": rid,
                "continuity_action": str(entry["action"]),
                "n_samples": n_samples,
                "n_windows": n_win,
                "reused": False,
            }
        )

    return {
        "chain_id": str(chain_dict["chain_id"]),
        "records_processed": len(entries),
        "reused_chain": False,
        "wall_s": round(time.perf_counter() - t_start, 4),
        "record_summaries": record_summaries,
        "committed_metas": committed_metas,
    }


def ensure_layer1_shared_raw(
    records: Sequence[RecordMetadata],
    *,
    cache_root: Path | str,
    edf_root: Path | str,
    channel_spec: ChannelMappingSpec,
    resume: bool = True,
    verify_cached_sha256: bool = True,
) -> dict[str, str]:
    """Ensure branch-neutral Layer-1 `shared_raw/<patient_id>` shards exist without touching Branch A."""
    channel_spec.validate()
    if not records:
        return {}
    patient_id = str(records[0].patient_id)
    layout = CacheLayout(Path(cache_root))
    layer1_dir = layout.layer1_dir(patient_id)
    layer1_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_tmp_files(layer1_dir)

    provenance = {
        "created_utc": utc_now_iso(),
        "git_commit": read_git_commit_provenance(),
        "libraries": collect_library_versions(),
    }
    edf_base = Path(edf_root)
    fingerprints: dict[str, str] = {}

    for rec in records:
        fp1 = compute_layer1_raw_fingerprint(
            raw_edf_sha256=rec.sha256,
            channel_mapping_id=channel_spec.channel_mapping_id,
            canonical_channels=channel_spec.canonical_channels,
            sfreq_hz=channel_spec.expected_sampling_rate_hz,
        )
        fingerprints[rec.record_id] = fp1
        if resume and _shard_is_reusable(layer1_dir, rec.record_id, fp1, verify_sha=verify_cached_sha256):
            continue
        edf_path = edf_base / rec.relative_path
        if not edf_path.is_file():
            alt = edf_base / rec.filename
            if alt.is_file():
                edf_path = alt
            else:
                raise FileNotFoundError(f"Raw EDF not found for '{rec.record_id}': {edf_path}")
        raw_uv, eff_sfreq = extract_canonical_raw_uv(edf_path, channel_spec)
        write_shard_atomic(
            layer1_dir,
            layer="layer1_shared_raw",
            patient_id=patient_id,
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag=BRANCH_NEUTRAL_RAW_TAG,
            fingerprint=fp1,
            upstream_fingerprint=rec.sha256,
            arrays={"eeg": raw_uv},
            extra={
                "sfreq_hz": float(eff_sfreq),
                "channel_mapping_id": channel_spec.channel_mapping_id,
                "canonical_channels": list(channel_spec.canonical_channels),
                "unit": "uV",
            },
            provenance=provenance,
        )
    return fingerprints


def build_branch_b_causal_caches(
    records: Sequence[RecordMetadata],
    config: BranchBPipelineConfig,
    *,
    split_fold: Any | None = None,
    channel_spec: ChannelMappingSpec | None = None,
    edf_root: Path | str | None = None,
    summary_output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build all enabled Branch B causal caches from Layer-1 `shared_raw` in chain-safe parallel waves."""
    config.validate()
    t0 = time.perf_counter()

    if edf_root is not None and channel_spec is not None:
        ensure_layer1_shared_raw(
            records,
            cache_root=config.cache_root,
            edf_root=edf_root,
            channel_spec=channel_spec,
            resume=config.resume,
            verify_cached_sha256=config.verify_cached_sha256,
        )

    schedule = build_chb01_continuity_schedule(
        records,
        split_fold=split_fold,
        gap_tolerance_s=config.gap_tolerance_s,
        policy=config.continuity_policy,
    )
    chains: list[ContinuitySegmentChain] = list(schedule["chains"])

    layout = CacheLayout(Path(config.cache_root))
    pid = config.patient_id
    l2_256_dir = layout.layer2_dir(pid, branch="branch_b", filter_tag=config.effective_layer2_256hz_tag())
    l2_128_dir = layout.layer2_dir(pid, branch="branch_b", filter_tag=config.layer2_128hz_tag)
    l4_mb_dir = layout.layer4_dir(pid, branch="branch_b", repr_tag=config.layer4_multiband_repr_tag)
    l3_ent_dir = layout.layer3_dir(pid, branch="branch_b")
    for d, enabled in (
        (l2_256_dir, config.build_broadband_256hz),
        (l2_128_dir, config.build_broadband_128hz),
        (l4_mb_dir, config.build_multiband_128hz),
        (l3_ent_dir, config.build_entropy),
    ):
        if enabled:
            d.mkdir(parents=True, exist_ok=True)
            cleanup_stale_tmp_files(d)

    ch_sha = compute_channel_mapping_sha256(
        channel_spec,
        canonical_channels=records[0].raw_channel_names if (channel_spec is None and records) else None,
        channel_mapping_id=records[0].channel_mapping_id if (channel_spec is None and records) else "",
    )
    provenance = {
        "created_utc": utc_now_iso(),
        "pipeline_version": BRANCH_B_PIPELINE_VERSION,
        "git_commit": read_git_commit_provenance(),
        "libraries": collect_library_versions(),
    }
    cfg_dict = config.to_worker_dict()
    tasks = [(chain.to_dict(), cfg_dict, ch_sha, provenance) for chain in chains]

    chain_results: list[dict[str, Any]] = []
    eff_workers = min(int(config.n_workers), max(1, len(tasks)))
    if eff_workers <= 1 or len(tasks) <= 1:
        if config.build_entropy:
            warmup_entropy_jit()
        chain_results = [_process_continuity_chain_worker(t) for t in tasks]
    else:
        saved_env: dict[str, str | None] = {k: os.environ.get(k) for k in _WORKER_SINGLE_THREAD_ENV}
        try:
            for k in _WORKER_SINGLE_THREAD_ENV:
                os.environ[k] = "1"
            with ProcessPoolExecutor(max_workers=eff_workers, initializer=_branch_b_worker_init) as ex:
                futs = [ex.submit(_process_continuity_chain_worker, t) for t in tasks]
                for fut in as_completed(futs):
                    chain_results.append(fut.result())
        finally:
            for k, old_val in saved_env.items():
                if old_val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_val
        chain_results.sort(key=lambda r: str(r["chain_id"]))

    # Update shared `_shard_registry.json` files sequentially in the parent process (zero Windows/POSIX races!).
    for cres in chain_results:
        committed = cres.pop("committed_metas", None) or []
        for ldir_str, meta_dict in committed:
            update_registry_entry_atomic(Path(ldir_str), ShardMetadata.from_dict(meta_dict))

    # Probe exact filter coefficient SHA-256 digests for the summary manifest.
    f_probe = build_causal_filter_chain(config.filter_cfg)
    d_probe = CausalPolyphaseDecimator2x(config.decimator_cfg)
    m_probe = CausalMultibandFilterbank(config.multiband_cfg)

    summary = {
        "schema_version": BRANCH_B_PIPELINE_VERSION,
        "patient_id": pid,
        "branch": "branch_b",
        "branch_mode": "branch_b_causal_streaming",
        "causality_tag": CAUSAL_ZERO_LOOKAHEAD_TAG,
        "continuity_policy": config.continuity_policy,
        "gap_tolerance_s": float(config.gap_tolerance_s),
        "n_records": int(schedule["n_records"]),
        "n_chains": int(schedule["n_chains"]),
        "n_carry_transitions": int(schedule["n_carry_transitions"]),
        "n_physical_gap_resets": int(schedule["n_physical_gap_resets"]),
        "n_split_boundary_resets": int(schedule["n_split_boundary_resets"]),
        "filter_family": config.filter_cfg.filter_family,
        "filter_coefficients_sha256": f_probe.coefficients_sha256,
        "decimator_coefficients_sha256": d_probe.coefficients_sha256,
        "multiband_coefficients_sha256": m_probe.coefficients_sha256,
        "channel_mapping_sha256": ch_sha,
        "directories": {
            "layer1_shared_raw": str(layout.layer1_dir(pid)).replace("\\", "/"),
            "layer2_causal_256hz": str(l2_256_dir).replace("\\", "/") if config.build_broadband_256hz else None,
            "layer2_causal_broadband_128hz": str(l2_128_dir).replace("\\", "/") if config.build_broadband_128hz else None,
            "layer4_causal_multiband_128hz": str(l4_mb_dir).replace("\\", "/") if config.build_multiband_128hz else None,
            "layer3_causal_entropy": str(l3_ent_dir).replace("\\", "/") if config.build_entropy else None,
        },
        "continuity_schedule": [e.to_dict() for e in schedule["entries"]],
        "chain_results": chain_results,
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }
    if summary_output_path is not None:
        atomic_write_json(summary_output_path, summary)
    return summary
