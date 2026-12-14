#!/usr/bin/env python
"""Canonical CLI runner for deterministic Phase 03–06 PyTorch EEG model training.

Integrates:
  - Single-source-of-truth `ExperimentConfigResolver` (fails closed on config/manifest conflicts)
  - 9-axis `ArtifactIdentityContract` & optional `--skip-if-complete` reuse gate
  - In-loop periodic durable sync (`--durable-sync-dir`, `--sync-every-n-epochs`, `--sync-every-n-steps`)
  - Deadline-aware runtime budget stop (`--max-runtime-seconds`, `--deadline-safety-margin-s`)

Recommended invocation via pre-launch determinism wrapper:
    python scripts/run_deterministic.py --seed 42 -- scripts/run_training.py \\
        --config configs/phase03_cnn_bilstm.yaml --fold 0 --cache-root cache \\
        --output-dir artifacts/phase03/runs/fold_0_seed_42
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
from src.repro.seed import SeedManager
from src.training.checkpoints import CheckpointMode
from src.training.datasets import SharedRecordTensorCache
from src.training.engine import TrainingEngine, TrainingEngineConfig
from src.training.identity import (
    ExperimentConfigResolver,
    can_reuse_completed_training_fold,
)
from src.training.split_reader import CanonicalSplitReader


def _resolve_path(raw: str | Path, *, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic Phase 03–06 PyTorch EEG Seizure Forecasting Training CLI"
    )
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
    parser.add_argument("--seed", type=int, default=None, help="Override train_seed/master_seed.")
    parser.add_argument("--split-seed", type=int, default=None, help="Override split_seed.")
    parser.add_argument("--cache-root", type=Path, default=None, help="Override 4-layer cache root.")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Override split manifest JSON.")
    parser.add_argument("--records-json", type=Path, default=None, help="Override records JSON.")
    parser.add_argument("--events-csv", type=Path, default=None, help="Override seizure events CSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for checkpoints & telemetry.")
    parser.add_argument(
        "--durable-sync-dir",
        type=Path,
        default=None,
        help="Optional durable mirror directory (e.g. mounted Google Drive) for periodic in-loop sync & auto-restore.",
    )
    parser.add_argument("--sync-every-n-epochs", type=int, default=None, help="Durable sync cadence in epochs.")
    parser.add_argument("--sync-every-n-steps", type=int, default=None, help="Optional mid-epoch durable sync step cadence.")
    parser.add_argument("--keep-remote-generations", type=int, default=None, help="Minimum verified remote generations (>=2).")
    parser.add_argument(
        "--max-runtime-seconds",
        type=float,
        default=None,
        help="Optional deadline-aware wall-clock budget in seconds before clean PARTIAL_BUDGET_STOP.",
    )
    parser.add_argument(
        "--deadline-safety-margin-s",
        type=float,
        default=None,
        help="Safety margin in seconds before hard budget deadline (default: 45.0).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override fit_train batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Override inner_val batch size.")
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=["fp32", "amp_fp16", "amp_bf16"],
        help="Override precision mode.",
    )
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers.")
    parser.add_argument("--prefetch-factor", type=int, default=None, help="Override DataLoader prefetch_factor.")
    parser.add_argument(
        "--persistent-workers",
        dest="persistent_workers",
        action="store_true",
        default=None,
        help="Enable DataLoader persistent_workers.",
    )
    parser.add_argument(
        "--no-persistent-workers",
        dest="persistent_workers",
        action="store_false",
        help="Disable DataLoader persistent_workers.",
    )
    parser.add_argument(
        "--imbalance-policy",
        type=str,
        default=None,
        choices=["epoch_resampled_2to1", "static_v17_2to1", "full_unbalanced"],
        help="Override fit_train class-imbalance policy.",
    )
    parser.add_argument(
        "--sph-mode",
        type=str,
        default=None,
        choices=["exclude", "countdown", "plateau"],
        help="Override SPH supervision mode.",
    )
    parser.add_argument(
        "--augmentation",
        type=str,
        default=None,
        help="Override augmentation version ('aug_v1_xds_post_decimate', 'aug_v0_v17_reference_128hz', 'aug_v2_raw_256hz', or 'none').",
    )
    parser.add_argument(
        "--loss-name",
        type=str,
        default=None,
        choices=["AsymmetricFocalHuberLoss", "SOPFocusedPairwiseRankHuberLoss", "BinaryFocalWithLogitsLoss"],
        help="Override training loss function class.",
    )
    parser.add_argument(
        "--early-stopping-monitor",
        type=str,
        default=None,
        choices=["inner_validation_loss", "inner_validation_ap"],
        help="Override development-only early stopping monitor.",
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
        "--optimizer-name",
        type=str,
        default=None,
        choices=["adam", "adamw"],
        help="Override optimizer ('adam' or 'adamw').",
    )
    parser.add_argument("--lr-init", type=float, default=None, help="Override initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=None, help="Override optimizer weight decay.")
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
        "--loss-rank-weight",
        type=float,
        default=None,
        help="Override SOPFocusedPairwiseRankHuberLoss rank_weight (0.0 disables pairwise rank term).",
    )
    parser.add_argument(
        "--loss-early-warning-boost",
        type=float,
        default=None,
        help="Override SOPFocusedPairwiseRankHuberLoss early_warning_boost.",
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
        help="Optional train-only RobustEntropyNormalizer IQR clipping bound (e.g. 5.0).",
    )
    parser.add_argument(
        "--stem-stride",
        type=int,
        default=None,
        help="Override temporal CNN stem stride (e.g. 4 for RF-matched 256 Hz CNN-TCN).",
    )
    parser.add_argument("--device", type=str, default="auto", help="Execution device ('auto', 'cpu', 'cuda:0').")
    parser.add_argument("--resume", action="store_true", help="Resume from latest valid generation checkpoint.")
    parser.add_argument(
        "--skip-if-complete",
        action="store_true",
        help="Skip training only if output_dir passes strict 9-axis ArtifactIdentityContract completion gate.",
    )
    parser.add_argument(
        "--resume-mode",
        type=str,
        default=CheckpointMode.EXACT_DETERMINISTIC_RESUME.value,
        choices=[
            CheckpointMode.EXACT_DETERMINISTIC_RESUME.value,
            CheckpointMode.ORDINARY_RESUME.value,
        ],
        help="Checkpoint resume mode.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Explicit checkpoint .pt path to resume from (defaults to latest valid generation).",
    )
    parser.add_argument(
        "--checkpoint-every-n-steps",
        type=int,
        default=None,
        help="Optional mid-epoch checkpoint cadence in global steps.",
    )
    parser.add_argument(
        "--stop-after-global-step",
        type=int,
        default=None,
        help="Interrupt cleanly after reaching this global_step (for mid-epoch resume tests).",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="Interrupt cleanly after completing this epoch index.",
    )
    parser.add_argument(
        "--step-telemetry",
        dest="step_telemetry",
        action="store_true",
        default=None,
        help="Enable per-step JSONL telemetry logging.",
    )
    parser.add_argument(
        "--no-step-telemetry",
        dest="step_telemetry",
        action="store_false",
        help="Disable per-step JSONL telemetry logging.",
    )
    parser.add_argument(
        "--preload-to-ram",
        dest="preload_records_to_ram",
        action="store_true",
        default=None,
        help="Preload fold shard .npy arrays into bounded RAM cache (default: enabled).",
    )
    parser.add_argument(
        "--no-preload-to-ram",
        dest="preload_records_to_ram",
        action="store_false",
        help="Disable RAM preloading and use read-only memmap pool.",
    )
    parser.add_argument(
        "--strict-env",
        dest="strict_env",
        action="store_true",
        default=True,
        help="Enforce PYTHONHASHSEED and CUBLAS_WORKSPACE_CONFIG pre-launch invariants (default).",
    )
    parser.add_argument(
        "--no-strict-env",
        dest="strict_env",
        action="store_false",
        help="Relax pre-launch env check (local ad-hoc debugging only).",
    )
    return parser


def execute_training_cli(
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
        "split_seed": args.split_seed,
        "cache_root": str(args.cache_root) if args.cache_root is not None else None,
        "split_manifest": str(args.split_manifest) if args.split_manifest is not None else None,
        "records_json": str(args.records_json) if args.records_json is not None else None,
        "events_csv": str(args.events_csv) if args.events_csv is not None else None,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "precision": args.precision,
        "sph_mode": args.sph_mode,
        "imbalance_policy": args.imbalance_policy,
        "augmentation": args.augmentation,
        "loss_name": args.loss_name,
        "early_stopping_monitor": args.early_stopping_monitor,
        "representation_mode": args.representation_mode,
        "temporal_array_name": args.temporal_array_name,
        "temporal_layer_rel": args.temporal_layer_rel,
        "use_entropy": args.use_entropy,
        "optimizer_name": args.optimizer_name,
        "lr_init": args.lr_init,
        "weight_decay": args.weight_decay,
        "temporal_sfreq_hz": args.temporal_sfreq_hz,
        "broadband_decimate_256_to_128hz": args.broadband_decimate_128hz,
        "loss_rank_weight": args.loss_rank_weight,
        "loss_early_warning_boost": args.loss_early_warning_boost,
        "entropy_fusion_mode": args.entropy_fusion_mode,
        "entropy_iqr_clip": args.entropy_iqr_clip,
        "stem_stride": args.stem_stride,
        "num_workers": args.num_workers,
        "prefetch_factor": args.prefetch_factor,
        "persistent_workers": args.persistent_workers,
        "sync_every_n_epochs": args.sync_every_n_epochs,
        "sync_every_n_steps": args.sync_every_n_steps,
        "keep_remote_generations": args.keep_remote_generations,
        "max_runtime_seconds": args.max_runtime_seconds,
        "deadline_safety_margin_s": args.deadline_safety_margin_s,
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
    train_cfg = cfg["training"]
    loss_cfg = dict(train_cfg.get("loss", {}))
    es_cfg = train_cfg.get("early_stopping", {})
    dl_cfg = cfg["dataloader"]

    # Ensure Phase 05.1/06 CLI overrides take effect even if base resolver leaves extra keys untouched.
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
    if args.loss_rank_weight is not None:
        loss_cfg["rank_weight"] = float(args.loss_rank_weight)
    if args.loss_early_warning_boost is not None:
        loss_cfg["early_warning_boost"] = float(args.loss_early_warning_boost)
    if args.entropy_fusion_mode is not None:
        model_cfg["entropy_fusion_mode"] = str(args.entropy_fusion_mode)
    if args.entropy_iqr_clip is not None:
        train_cfg["entropy_iqr_clip"] = float(args.entropy_iqr_clip)
        ds_cfg["entropy_iqr_clip"] = float(args.entropy_iqr_clip)
    if args.stem_stride is not None:
        model_cfg["stem_stride"] = int(args.stem_stride)
    train_cfg["loss"] = loss_cfg
    cfg["model"] = model_cfg

    train_seed = int(repro_cfg.get("train_seed", 42))
    split_seed = int(repro_cfg.get("split_seed", 42))
    device = _resolve_device(args.device)

    if args.strict_env:
        env_check = verify_prelaunch_env(
            expected_hash_seed=train_seed,
            require_cublas_workspace=(device.type == "cuda"),
        )
        if not env_check.ok:
            raise RuntimeError(
                f"Pre-launch determinism environment check failed: {env_check.issues}. "
                f"Launch via scripts/run_deterministic.py --seed {train_seed} -- scripts/run_training.py ..."
            )

    configure_deterministic_runtime(
        RuntimeConfig(
            master_seed=train_seed,
            split_seed=split_seed,
            train_seed=train_seed,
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

    exp_id = str(cfg.get("experiment_id", "phase03_cnn_bilstm"))
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else _resolve_path(paths_cfg.get("artifacts_dir", "artifacts/phase03"), base=REPO_ROOT)
        / exp_id
        / f"fold_{args.fold}_seed_{train_seed}"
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
        roles_to_verify_on_disk=("fit_train", "inner_validation"),
    )

    betas_raw = train_cfg.get("adam_betas", [0.9, 0.999])
    engine_kwargs: dict[str, object] = {
        "experiment_id": exp_id,
        "branch": str(cfg.get("branch", "branch_a")),
        "model_cfg": model_cfg,
        "epochs": int(train_cfg.get("epochs", 20)),
        "batch_size": int(train_cfg.get("batch_size", 64)),
        "eval_batch_size": int(train_cfg.get("eval_batch_size", 64)),
        "sph_mode": str(train_cfg.get("sph_mode", "exclude")),
        "imbalance_policy": str(train_cfg.get("imbalance_policy", "epoch_resampled_2to1")),
        "neg_to_pos_ratio": float(train_cfg.get("neg_to_pos_ratio", 2.0)),
        "augmentation_version": train_cfg.get("augmentation_version", "aug_v1_xds_post_decimate"),
        "augmentation_positive_only": bool(train_cfg.get("augmentation_positive_only", True)),
        "optimizer_name": str(train_cfg.get("optimizer_name", "adam")),
        "lr_init": float(train_cfg.get("lr_init", 5e-4)),
        "lr_min": float(train_cfg.get("lr_min", 1e-5)),
        "adam_betas": (float(betas_raw[0]), float(betas_raw[1])),
        "adam_eps": float(train_cfg.get("adam_eps", 1e-7)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0)),
        "clip_grad_norm": float(train_cfg.get("clip_grad_norm", 1.0)),
        "loss_name": str(loss_cfg.get("name", loss_cfg.get("loss_name", "AsymmetricFocalHuberLoss"))),
        "loss_delta": float(loss_cfg.get("delta", 0.5)),
        "loss_gamma": float(loss_cfg.get("gamma", 1.5)),
        "loss_alpha_fn": float(loss_cfg.get("alpha_fn", 3.0)),
        "loss_alpha_fp": float(loss_cfg.get("alpha_fp", 1.0)),
        "loss_early_warning_boost": float(loss_cfg.get("early_warning_boost", 0.75)),
        "loss_sop_early_cap": float(loss_cfg.get("sop_early_cap", 0.70)),
        "loss_rank_weight": float(loss_cfg.get("rank_weight", 0.25)),
        "loss_rank_margin": float(loss_cfg.get("rank_margin", 1.0)),
        "loss_alpha_pos": float(loss_cfg.get("alpha_pos", 0.75)),
        "early_stopping_monitor": str(es_cfg.get("monitor", "inner_validation_loss")),
        "early_stopping_patience": int(es_cfg.get("patience", 8)),
        "early_stopping_min_delta": float(es_cfg.get("min_delta", 0.0)),
        "precision_mode": str(train_cfg.get("precision_mode", "fp32")),
        "num_workers": int(dl_cfg.get("num_workers", 2)),
        "prefetch_factor": int(dl_cfg.get("prefetch_factor", 2)),
        "persistent_workers": bool(dl_cfg.get("persistent_workers", True)),
        "pin_memory": bool(dl_cfg.get("pin_memory", True)),
        "non_blocking_h2d": bool(dl_cfg.get("non_blocking_h2d", False)),
        "drop_last": bool(dl_cfg.get("drop_last", False)),
        "keep_generations": int(train_cfg.get("keep_generations", 2)),
        "keep_remote_generations": int(train_cfg.get("keep_remote_generations", 2)),
        "checkpoint_every_n_steps": args.checkpoint_every_n_steps,
        "sync_every_n_epochs": int(train_cfg.get("sync_every_n_epochs", 1)),
        "sync_every_n_steps": (
            int(train_cfg["sync_every_n_steps"])
            if train_cfg.get("sync_every_n_steps") is not None
            else None
        ),
        "max_runtime_seconds": (
            float(train_cfg["max_runtime_seconds"])
            if train_cfg.get("max_runtime_seconds") is not None
            else None
        ),
        "deadline_safety_margin_s": float(train_cfg.get("deadline_safety_margin_s", 45.0)),
        "record_step_telemetry": (
            bool(train_cfg.get("record_step_telemetry", True))
            if args.step_telemetry is None
            else bool(args.step_telemetry)
        ),
        "preload_records_to_ram": (
            bool(dl_cfg.get("preload_records_to_ram", True))
            if args.preload_records_to_ram is None
            else bool(args.preload_records_to_ram)
        ),
        "temporal_array_name": str(ds_cfg.get("temporal_array_name", "X_multiband")),
        "representation_mode": str(ds_cfg.get("representation_mode", "multiband_128hz")),
        "branch_mode": str(ds_cfg.get("branch_mode", "branch_a_offline")),
        "per_window_zscore_on_raw_256hz": bool(ds_cfg.get("per_window_zscore_on_raw_256hz", True)),
        "on_the_fly_256hz_multiband": bool(ds_cfg.get("on_the_fly_256hz_multiband", False)),
        "use_entropy": effective_use_entropy,
    }
    supported_engine_fields = {f.name for f in dataclass_fields(TrainingEngineConfig)}
    for opt_k, opt_v in (
        ("broadband_decimate_256_to_128hz", bool(ds_cfg.get("broadband_decimate_256_to_128hz", False))),
        (
            "entropy_iqr_clip",
            float(train_cfg["entropy_iqr_clip"])
            if train_cfg.get("entropy_iqr_clip") is not None
            else (float(ds_cfg["entropy_iqr_clip"]) if ds_cfg.get("entropy_iqr_clip") is not None else None),
        ),
        (
            "temporal_sfreq_hz",
            float(ds_cfg["temporal_sfreq_hz"]) if ds_cfg.get("temporal_sfreq_hz") is not None else None,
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
        if opt_k in supported_engine_fields and opt_v is not None:
            engine_kwargs[opt_k] = opt_v
    engine_cfg = TrainingEngineConfig(**engine_kwargs)

    seed_mgr = SeedManager.from_master_seed(
        train_seed,
        split_seed=split_seed,
        train_seed=train_seed,
    )
    engine = TrainingEngine(
        config=engine_cfg,
        fold=fold,
        temporal_layer_dir=temporal_dir,
        entropy_layer_dir=entropy_dir if effective_use_entropy else None,
        output_dir=output_dir,
        seed_manager=seed_mgr,
        device=device,
        durable_sync_dir=args.durable_sync_dir,
        shared_record_cache=shared_record_cache,
    )

    if args.skip_if_complete:
        can_reuse, reuse_details = can_reuse_completed_training_fold(
            output_dir,
            engine.artifact_identity,
            require_best_checkpoint=True,
        )
        if can_reuse:
            reuse_payload = {"reused_completed_fold": True, "details": reuse_details}
            if print_json:
                print(json.dumps(reuse_payload, indent=2, sort_keys=True))
            return 0, reuse_payload

    ExperimentConfigResolver.write_effective_config_yaml(cfg, output_dir / "effective_config.yaml")

    summary = engine.run(
        resume=bool(args.resume),
        resume_mode=args.resume_mode,
        resume_checkpoint_path=args.resume_checkpoint,
        stop_after_global_step=args.stop_after_global_step,
        stop_after_epoch=args.stop_after_epoch,
    )
    if print_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0, summary


def main(argv: list[str] | None = None) -> int:
    rc, _ = execute_training_cli(argv, print_json=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
