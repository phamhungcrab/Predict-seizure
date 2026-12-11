#!/usr/bin/env python
"""Canonical CLI runner for deterministic Phase 03–06 PyTorch EEG model training.

Recommended invocation via pre-launch determinism wrapper:
    python scripts/run_deterministic.py --seed 42 -- scripts/run_training.py \\
        --config configs/phase03_cnn_bilstm.yaml --fold 0 --cache-root cache \\
        --output-dir artifacts/phase03/runs/fold_0_seed_42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.repro.runtime import RuntimeConfig, configure_deterministic_runtime, verify_prelaunch_env
from src.repro.seed import SeedManager
from src.training.checkpoints import CheckpointMode
from src.training.engine import TrainingEngine, TrainingEngineConfig
from src.training.split_reader import CanonicalSplitReader


def _resolve_path(raw: str | Path, *, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _load_yaml_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config YAML '{path}' must decode to a top-level mapping.")
    return raw


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic Phase 03–06 PyTorch EEG Seizure Forecasting Training CLI"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase03_cnn_bilstm.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument("--fold", type=int, default=0, help="Canonical fold ID (0..4 for A1).")
    parser.add_argument("--seed", type=int, default=None, help="Override train_seed/master_seed.")
    parser.add_argument("--split-seed", type=int, default=None, help="Override split_seed.")
    parser.add_argument("--cache-root", type=Path, default=None, help="Override 4-layer cache root.")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Override split manifest JSON.")
    parser.add_argument("--records-json", type=Path, default=None, help="Override records JSON.")
    parser.add_argument("--events-csv", type=Path, default=None, help="Override seizure events CSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for checkpoints & telemetry.")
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
        help="Override augmentation version ('aug_v1_xds_post_decimate' or 'none').",
    )
    parser.add_argument("--device", type=str, default="auto", help="Execution device ('auto', 'cpu', 'cuda:0').")
    parser.add_argument("--resume", action="store_true", help="Resume from latest valid generation checkpoint.")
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
        "--no-step-telemetry",
        action="store_true",
        help="Disable per-step JSONL telemetry logging.",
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


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = _load_yaml_config(args.config)
    paths_cfg = cfg.get("paths", {})
    ds_cfg = cfg.get("dataset", {})
    repro_cfg = cfg.get("reproducibility", {})
    model_cfg = dict(cfg.get("model", {}))
    train_cfg = cfg.get("training", {})
    loss_cfg = train_cfg.get("loss", {})
    es_cfg = train_cfg.get("early_stopping", {})
    dl_cfg = cfg.get("dataloader", {})

    train_seed = int(args.seed if args.seed is not None else repro_cfg.get("train_seed", 42))
    split_seed = int(args.split_seed if args.split_seed is not None else repro_cfg.get("split_seed", 42))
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

    cache_root = (
        args.cache_root
        if args.cache_root is not None
        else _resolve_path(paths_cfg.get("cache_dir", "cache"), base=REPO_ROOT)
    )
    temporal_dir = cache_root / str(
        paths_cfg.get(
            "temporal_layer_rel",
            f"branch_a/model_ready/xds_128hz_bands_channels_time/{ds_cfg.get('patient_id', 'chb01')}",
        )
    )
    entropy_dir = cache_root / str(
        paths_cfg.get("entropy_layer_rel", f"branch_a/window_features/{ds_cfg.get('patient_id', 'chb01')}")
    )
    split_manifest = (
        args.split_manifest
        if args.split_manifest is not None
        else _resolve_path(paths_cfg["split_manifest"], base=REPO_ROOT)
    )
    records_json = (
        args.records_json
        if args.records_json is not None
        else _resolve_path(paths_cfg["records_json"], base=REPO_ROOT)
    )
    events_csv = (
        args.events_csv
        if args.events_csv is not None
        else _resolve_path(paths_cfg["events_csv"], base=REPO_ROOT)
    )

    exp_id = str(cfg.get("experiment_id", "phase03_cnn_bilstm"))
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else _resolve_path(paths_cfg.get("artifacts_dir", "artifacts/phase03"), base=REPO_ROOT)
        / exp_id
        / f"fold_{args.fold}_seed_{train_seed}"
    )

    reader = CanonicalSplitReader(
        split_manifest_path=split_manifest,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
        window_s=float(ds_cfg.get("window_s", 10.0)),
        step_s=float(ds_cfg.get("step_s", 5.0)),
        label_smooth=float(ds_cfg.get("label_smooth", 0.03)),
    )
    fold = reader.load_fold(
        args.fold,
        shard_dirs_to_verify=(temporal_dir, entropy_dir),
        roles_to_verify_on_disk=("fit_train", "inner_validation"),
    )

    aug_ver = train_cfg.get("augmentation_version", "aug_v1_xds_post_decimate")
    if args.augmentation is not None:
        aug_ver = None if args.augmentation.strip().lower() == "none" else args.augmentation

    betas_raw = train_cfg.get("adam_betas", [0.9, 0.999])
    engine_cfg = TrainingEngineConfig(
        experiment_id=exp_id,
        branch=str(cfg.get("branch", "branch_a")),
        model_cfg=model_cfg,
        epochs=int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 20)),
        batch_size=int(args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 64)),
        eval_batch_size=int(
            args.eval_batch_size if args.eval_batch_size is not None else train_cfg.get("eval_batch_size", 64)
        ),
        sph_mode=str(args.sph_mode if args.sph_mode is not None else train_cfg.get("sph_mode", "exclude")),
        imbalance_policy=str(
            args.imbalance_policy
            if args.imbalance_policy is not None
            else train_cfg.get("imbalance_policy", "epoch_resampled_2to1")
        ),
        neg_to_pos_ratio=float(train_cfg.get("neg_to_pos_ratio", 2.0)),
        augmentation_version=aug_ver,
        augmentation_positive_only=bool(train_cfg.get("augmentation_positive_only", True)),
        optimizer_name=str(train_cfg.get("optimizer_name", "adam")),
        lr_init=float(train_cfg.get("lr_init", 5e-4)),
        lr_min=float(train_cfg.get("lr_min", 1e-5)),
        adam_betas=(float(betas_raw[0]), float(betas_raw[1])),
        adam_eps=float(train_cfg.get("adam_eps", 1e-7)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        clip_grad_norm=float(train_cfg.get("clip_grad_norm", 1.0)),
        loss_delta=float(loss_cfg.get("delta", 0.5)),
        loss_gamma=float(loss_cfg.get("gamma", 1.5)),
        loss_alpha_fn=float(loss_cfg.get("alpha_fn", 3.0)),
        loss_alpha_fp=float(loss_cfg.get("alpha_fp", 1.0)),
        early_stopping_patience=int(es_cfg.get("patience", 8)),
        early_stopping_min_delta=float(es_cfg.get("min_delta", 0.0)),
        precision_mode=str(
            args.precision if args.precision is not None else train_cfg.get("precision_mode", "fp32")
        ),
        num_workers=int(args.num_workers if args.num_workers is not None else dl_cfg.get("num_workers", 2)),
        prefetch_factor=int(
            args.prefetch_factor if args.prefetch_factor is not None else dl_cfg.get("prefetch_factor", 2)
        ),
        persistent_workers=bool(
            args.persistent_workers
            if args.persistent_workers is not None
            else dl_cfg.get("persistent_workers", True)
        ),
        pin_memory=bool(dl_cfg.get("pin_memory", True)),
        non_blocking_h2d=bool(dl_cfg.get("non_blocking_h2d", False)),
        drop_last=bool(dl_cfg.get("drop_last", False)),
        keep_generations=int(train_cfg.get("keep_generations", 2)),
        checkpoint_every_n_steps=args.checkpoint_every_n_steps,
        record_step_telemetry=not args.no_step_telemetry and bool(train_cfg.get("record_step_telemetry", True)),
        temporal_array_name=str(ds_cfg.get("temporal_array_name", "X_multiband")),
        representation_mode=str(ds_cfg.get("representation_mode", "multiband_128hz")),
        branch_mode=str(ds_cfg.get("branch_mode", "branch_a_offline")),
    )

    seed_mgr = SeedManager.from_master_seed(
        train_seed,
        split_seed=split_seed,
        train_seed=train_seed,
    )
    engine = TrainingEngine(
        config=engine_cfg,
        fold=fold,
        temporal_layer_dir=temporal_dir,
        entropy_layer_dir=entropy_dir,
        output_dir=output_dir,
        seed_manager=seed_mgr,
        device=device,
    )
    summary = engine.run(
        resume=bool(args.resume),
        resume_mode=args.resume_mode,
        resume_checkpoint_path=args.resume_checkpoint,
        stop_after_global_step=args.stop_after_global_step,
        stop_after_epoch=args.stop_after_epoch,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
