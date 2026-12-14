#!/usr/bin/env python
"""Canonical decoupled CLI runner for Phase 03–06 chronological StreamingInferenceEngine.

Integrates:
  - Single-source-of-truth `ExperimentConfigResolver` (fails closed on config/manifest conflicts)
  - 9-axis `ArtifactIdentityContract` & optional `--skip-if-complete` reuse gate
  - Periodic in-loop durable chunk & merged-prediction sync (`--durable-sync-dir`, `--sync-every-n-records`)
  - Deadline-aware runtime budget stop (`--max-runtime-seconds`, `--deadline-safety-margin-s`)

Example invocation:
    python scripts/run_deterministic.py --seed 42 -- scripts/run_inference.py \\
        --config configs/phase03_cnn_bilstm.yaml --fold 0 \\
        --checkpoint artifacts/phase03/runs/fold_0_seed_42/checkpoints/best_inner_val.pt \\
        --cache-root cache --output-dir artifacts/phase03/predictions/fold_0_seed_42
"""

from __future__ import annotations

import argparse
from dataclasses import fields as dataclass_fields
import json
from pathlib import Path
import sys

from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.repro.runtime import RuntimeConfig, configure_deterministic_runtime, verify_prelaunch_env
from src.training.datasets import SharedRecordTensorCache
from src.training.identity import (
    ExperimentConfigResolver,
    can_reuse_completed_predictions,
)
from src.training.inference import StreamingInferenceConfig, StreamingInferenceEngine
from src.training.split_reader import CanonicalSplitReader


def _resolve_path(raw: str | Path, *, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _parse_roles(raw_roles: str | None, default_roles: list[str]) -> tuple[str, ...]:
    if raw_roles is None or not raw_roles.strip():
        return tuple(default_roles)
    return tuple(r.strip() for r in raw_roles.split(",") if r.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Decoupled Chronological Streaming Inference CLI (23-Column Prediction Schema)"
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Audited checkpoint (.pt) path.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase05_1_cnn_tcn_temporal_only_a1.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument("--experiment-id", type=str, default=None, help="Override experiment_id.")
    parser.add_argument("--patient-id", type=str, default=None, help="Override/assert dataset.patient_id.")
    parser.add_argument("--branch", type=str, default=None, help="Override/assert branch ('branch_a'|'branch_b').")
    parser.add_argument("--model-id", type=str, default=None, help="Override/assert model.model_id.")
    parser.add_argument("--fold", type=int, default=0, help="Canonical fold ID (0..4 for A1, 0..6 for A0).")
    parser.add_argument(
        "--roles",
        type=str,
        default=None,
        help="Comma-separated split roles (default: inner_validation,calibration,outer_test).",
    )
    parser.add_argument("--cache-root", type=Path, default=None, help="Override 4-layer cache root.")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Override split manifest JSON.")
    parser.add_argument("--records-json", type=Path, default=None, help="Override records JSON.")
    parser.add_argument("--events-csv", type=Path, default=None, help="Override seizure events CSV.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for predictions.")
    parser.add_argument(
        "--durable-sync-dir",
        type=Path,
        default=None,
        help="Optional durable mirror directory for periodic chunk sync, restore, and final manifest sync.",
    )
    parser.add_argument("--sync-every-n-records", type=int, default=1, help="Periodic durable chunk sync cadence.")
    parser.add_argument(
        "--max-runtime-seconds",
        type=float,
        default=None,
        help="Optional deadline-aware wall-clock budget in seconds before clean PARTIAL_BUDGET_STOP.",
    )
    parser.add_argument(
        "--deadline-safety-margin-s",
        type=float,
        default=45.0,
        help="Safety margin in seconds before hard budget deadline (default: 45.0).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override streaming chunk batch size.")
    parser.add_argument(
        "--sph-mode",
        type=str,
        default=None,
        choices=["exclude", "countdown", "plateau"],
        help="SPH mode for inference timeline (default: countdown, keeping all SPH windows chronologically).",
    )
    parser.add_argument(
        "--representation-mode",
        type=str,
        default=None,
        choices=["multiband_128hz", "raw_128hz", "raw_256hz", "multiband_256hz"],
        help="Override temporal input representation mode (R1/R2/R3/Branch-B raw_128hz).",
    )
    parser.add_argument(
        "--filter-family",
        type=str,
        default=None,
        help="Override canonical DSP filter_family for preprocessing_semantic_spec.",
    )
    parser.add_argument(
        "--filter-causality",
        type=str,
        default=None,
        help="Override canonical DSP filter_causality for preprocessing_semantic_spec.",
    )
    parser.add_argument(
        "--temporal-array-name",
        type=str,
        default=None,
        help="Override temporal shard logical array name (e.g. 'X_multiband', 'filtered_eeg_uv').",
    )
    parser.add_argument(
        "--temporal-layer-rel",
        type=str,
        default=None,
        help="Override relative cache path for temporal layer.",
    )
    parser.add_argument(
        "--use-entropy",
        dest="use_entropy",
        action="store_true",
        default=None,
        help="Enable Entropy MLP stream fusion.",
    )
    parser.add_argument(
        "--no-use-entropy",
        dest="use_entropy",
        action="store_false",
        help="Disable Entropy MLP stream fusion (Temporal-only ablation).",
    )
    parser.add_argument(
        "--temporal-sfreq-hz",
        type=float,
        default=None,
        help="Override explicit temporal sampling rate in Hz (e.g. 128.0 or 256.0).",
    )
    parser.add_argument(
        "--broadband-decimate-128hz",
        dest="broadband_decimate_128hz",
        action="store_true",
        default=None,
        help="Enable anti-aliased broadband 256->128 Hz decimation on Layer-2 shards.",
    )
    parser.add_argument(
        "--no-broadband-decimate-128hz",
        dest="broadband_decimate_128hz",
        action="store_false",
        help="Disable broadband 256->128 Hz decimation.",
    )
    parser.add_argument(
        "--entropy-fusion-mode",
        type=str,
        default=None,
        choices=["concat", "layernorm_gated_residual"],
        help="Override MultiScaleCNNTCN entropy fusion mode.",
    )
    parser.add_argument(
        "--entropy-iqr-clip",
        type=float,
        default=None,
        help="Optional train-only RobustEntropyNormalizer IQR clipping bound.",
    )
    parser.add_argument(
        "--stem-stride",
        type=int,
        default=None,
        help="Override temporal CNN stem stride.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed provenance override.")
    parser.add_argument("--device", type=str, default="auto", help="Execution device ('auto', 'cpu', 'cuda:0').")
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Resume from verified per-record chunks (default).",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Recompute all records even if valid chunks exist.",
    )
    parser.add_argument(
        "--skip-if-complete",
        action="store_true",
        help="Skip inference only if output_dir passes strict 9-axis ArtifactIdentityContract completion gate.",
    )
    parser.add_argument(
        "--stop-after-records",
        type=int,
        default=None,
        help="Interrupt after computing N records (for resumable inference verification).",
    )
    parser.add_argument(
        "--preload-to-ram",
        dest="preload_records_to_ram",
        action="store_true",
        default=None,
        help="Preload shard .npy arrays into bounded RAM cache (default: enabled).",
    )
    parser.add_argument(
        "--no-preload-to-ram",
        dest="preload_records_to_ram",
        action="store_false",
        help="Disable RAM preloading and use read-only memmap.",
    )
    parser.add_argument(
        "--strict-env",
        dest="strict_env",
        action="store_true",
        default=False,
        help="Enforce PYTHONHASHSEED and CUBLAS_WORKSPACE_CONFIG pre-launch invariants.",
    )
    return parser


def execute_inference_cli(
    argv: list[str] | None = None,
    *,
    shared_record_cache: SharedRecordTensorCache | None = None,
    print_json: bool = True,
) -> tuple[int, dict[str, Any]]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    overrides = {
        "experiment_id": args.experiment_id,
        "patient_id": args.patient_id,
        "branch": args.branch,
        "model_id": args.model_id,
        "seed": args.seed,
        "cache_root": str(args.cache_root) if args.cache_root is not None else None,
        "split_manifest": str(args.split_manifest) if args.split_manifest is not None else None,
        "records_json": str(args.records_json) if args.records_json is not None else None,
        "events_csv": str(args.events_csv) if args.events_csv is not None else None,
        "inference_batch_size": args.batch_size,
        "inference_sph_mode": args.sph_mode,
        "representation_mode": args.representation_mode,
        "temporal_array_name": args.temporal_array_name,
        "temporal_layer_rel": args.temporal_layer_rel,
        "use_entropy": args.use_entropy,
        "temporal_sfreq_hz": args.temporal_sfreq_hz,
        "broadband_decimate_256_to_128hz": args.broadband_decimate_128hz,
        "entropy_fusion_mode": args.entropy_fusion_mode,
        "entropy_iqr_clip": args.entropy_iqr_clip,
        "stem_stride": args.stem_stride,
    }
    cfg = ExperimentConfigResolver.resolve_experiment_config(
        args.config,
        overrides=overrides,
        repo_root=REPO_ROOT,
        validate_manifests_on_disk=True,
    )

    paths_cfg = cfg["paths"]
    ds_cfg = cfg["dataset"]
    repro_cfg = cfg["reproducibility"]
    model_cfg = dict(cfg["model"])
    inf_cfg = cfg["inference"]
    train_cfg = dict(cfg.get("training") or {})

    if args.broadband_decimate_128hz is not None:
        ds_cfg["broadband_decimate_256_to_128hz"] = bool(args.broadband_decimate_128hz)
        if args.broadband_decimate_128hz and args.temporal_sfreq_hz is None:
            ds_cfg["temporal_sfreq_hz"] = 128.0
    if args.temporal_sfreq_hz is not None:
        ds_cfg["temporal_sfreq_hz"] = float(args.temporal_sfreq_hz)
    if args.filter_family is not None:
        ds_cfg["filter_family"] = str(args.filter_family)
    if args.filter_causality is not None:
        ds_cfg["filter_causality"] = str(args.filter_causality)
    if str(model_cfg.get("model_id", "")).strip().lower() == "eeg_vit" and ds_cfg.get("temporal_sfreq_hz") is not None:
        model_cfg["temporal_sfreq_hz"] = float(ds_cfg["temporal_sfreq_hz"])
    if args.entropy_fusion_mode is not None:
        model_cfg["entropy_fusion_mode"] = str(args.entropy_fusion_mode)
    if args.entropy_iqr_clip is not None:
        ds_cfg["entropy_iqr_clip"] = float(args.entropy_iqr_clip)
    if args.stem_stride is not None:
        model_cfg["stem_stride"] = int(args.stem_stride)
    cfg["model"] = model_cfg

    seed = int(repro_cfg.get("train_seed", 42))
    device = _resolve_device(args.device)

    if args.strict_env:
        env_check = verify_prelaunch_env(
            expected_hash_seed=seed,
            require_cublas_workspace=(device.type == "cuda"),
        )
        if not env_check.ok:
            raise RuntimeError(f"Pre-launch determinism check failed: {env_check.issues}")

    configure_deterministic_runtime(
        RuntimeConfig(
            master_seed=seed,
            split_seed=int(repro_cfg.get("split_seed", seed)),
            train_seed=seed,
            cublas_workspace_config=str(repro_cfg.get("cublas_workspace_config", ":4096:8")),
        ),
        strict_env=args.strict_env,
    )

    cache_root = _resolve_path(paths_cfg.get("cache_dir", "cache"), base=REPO_ROOT)
    temporal_dir = cache_root / str(
        paths_cfg.get(
            "temporal_layer_rel",
            f"branch_a/model_ready/xds_128hz_bands_channels_time/{ds_cfg.get('patient_id', 'chb01')}",
        )
    )
    raw_entropy_rel = paths_cfg.get("entropy_layer_rel")
    if raw_entropy_rel is not None and str(raw_entropy_rel).strip().lower() not in ("", "none", "null"):
        entropy_dir: Path | None = cache_root / str(raw_entropy_rel)
    elif "entropy_layer_rel" in paths_cfg:
        entropy_dir = None
    else:
        entropy_dir = cache_root / f"branch_a/window_features/{ds_cfg.get('patient_id', 'chb01')}"
    split_manifest = _resolve_path(paths_cfg["split_manifest"], base=REPO_ROOT)
    records_json = _resolve_path(paths_cfg["records_json"], base=REPO_ROOT)
    events_csv = _resolve_path(paths_cfg["events_csv"], base=REPO_ROOT)

    roles = _parse_roles(
        args.roles,
        list(inf_cfg.get("roles", ["inner_validation", "calibration", "outer_test"])),
    )

    effective_use_entropy = bool(model_cfg.get("use_entropy", train_cfg.get("use_entropy", True)))
    if effective_use_entropy and entropy_dir is None:
        raise ValueError(
            "paths.entropy_layer_rel is null/empty while use_entropy=True; "
            "provide a valid entropy_layer_rel or disable use_entropy."
        )
    reader = CanonicalSplitReader(
        split_manifest_path=split_manifest,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
        window_s=float(ds_cfg.get("window_s", 10.0)),
        step_s=float(ds_cfg.get("step_s", 5.0)),
        label_smooth=float(ds_cfg.get("label_smooth", 0.03)),
    )
    shard_dirs_check = (
        (temporal_dir, entropy_dir) if (effective_use_entropy and entropy_dir is not None) else (temporal_dir,)
    )
    fold = reader.load_fold(
        args.fold,
        shard_dirs_to_verify=shard_dirs_check,
        roles_to_verify_on_disk=roles,
    )

    stream_kwargs: dict[str, object] = {
        "experiment_id": str(cfg.get("experiment_id", "phase03_cnn_bilstm")),
        "branch": str(cfg.get("branch", "branch_a")),
        "model_cfg": model_cfg if model_cfg else None,
        "roles": roles,
        "batch_size": int(inf_cfg.get("batch_size", 128)),
        "sph_mode": str(inf_cfg.get("sph_mode", "countdown")),
        "use_best_model_state": bool(inf_cfg.get("use_best_model_state", True)),
        "temporal_array_name": str(ds_cfg.get("temporal_array_name", "X_multiband")),
        "representation_mode": str(ds_cfg.get("representation_mode", "multiband_128hz")),
        "branch_mode": str(ds_cfg.get("branch_mode", "branch_a_offline")),
        "seed": seed,
        "preload_records_to_ram": (
            bool(inf_cfg.get("preload_records_to_ram", True))
            if args.preload_records_to_ram is None
            else bool(args.preload_records_to_ram)
        ),
        "sync_every_n_records": int(args.sync_every_n_records),
        "max_runtime_seconds": args.max_runtime_seconds,
        "deadline_safety_margin_s": float(args.deadline_safety_margin_s),
    }
    supported_stream_fields = {f.name for f in dataclass_fields(StreamingInferenceConfig)}
    for opt_k, opt_v in (
        ("broadband_decimate_256_to_128hz", bool(ds_cfg.get("broadband_decimate_256_to_128hz", False))),
        (
            "per_window_zscore_on_raw_256hz",
            bool(ds_cfg["per_window_zscore_on_raw_256hz"])
            if ds_cfg.get("per_window_zscore_on_raw_256hz") is not None
            else None,
        ),
        ("on_the_fly_256hz_multiband", bool(ds_cfg.get("on_the_fly_256hz_multiband", False))),
        ("use_entropy", effective_use_entropy),
        (
            "temporal_sfreq_hz",
            float(ds_cfg["temporal_sfreq_hz"]) if ds_cfg.get("temporal_sfreq_hz") is not None else None,
        ),
        (
            "entropy_iqr_clip",
            float(ds_cfg["entropy_iqr_clip"]) if ds_cfg.get("entropy_iqr_clip") is not None else None,
        ),
        (
            "filter_family",
            str(ds_cfg["filter_family"]) if ds_cfg.get("filter_family") is not None else None,
        ),
        (
            "filter_causality",
            str(ds_cfg["filter_causality"]) if ds_cfg.get("filter_causality") is not None else None,
        ),
    ):
        if opt_k in supported_stream_fields and opt_v is not None:
            stream_kwargs[opt_k] = opt_v
    stream_cfg = StreamingInferenceConfig(**stream_kwargs)

    engine = StreamingInferenceEngine(
        config=stream_cfg,
        fold=fold,
        checkpoint_path=args.checkpoint,
        temporal_layer_dir=temporal_dir,
        entropy_layer_dir=entropy_dir if effective_use_entropy else None,
        output_dir=args.output_dir,
        device=device,
        durable_sync_dir=args.durable_sync_dir,
        shared_record_cache=shared_record_cache,
    )

    if args.skip_if_complete:
        can_reuse, reuse_details = can_reuse_completed_predictions(
            args.output_dir,
            engine.artifact_identity,
            expected_checkpoint_fingerprint=engine.checkpoint_fingerprint,
        )
        if can_reuse:
            reuse_payload = {"reused_completed_predictions": True, "details": reuse_details}
            if print_json:
                print(json.dumps(reuse_payload, indent=2, sort_keys=True))
            return 0, reuse_payload

    ExperimentConfigResolver.write_effective_config_yaml(cfg, args.output_dir / "effective_config.yaml")

    result = engine.run(
        resume=bool(args.resume),
        stop_after_records=args.stop_after_records,
    )
    if print_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0, result


def main(argv: list[str] | None = None) -> int:
    rc, _ = execute_inference_cli(argv, print_json=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
