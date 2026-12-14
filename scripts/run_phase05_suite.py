#!/usr/bin/env python
"""Canonical Phase 05 Multi-Model Zero-Leakage Suite Orchestrator (Wave 2A).

Supports two strict scientific execution modes:
  1. `--mode dev-screen` (Milestone 05-F — STRICT ZERO `outer_test` ACCESS):
     - Runs deterministic training (`fit_train`, `inner_validation`) and decoupled streaming
       inference ONLY on `inner_validation,calibration`.
     - Fails closed (`OuterTestLeakageError`) if `outer_test` is ever requested or encountered.
     - Fits score calibration strictly on `inner_validation`, runs `APT` and `LTT` diagnostics
       strictly on `calibration`, and writes a compact verified development scorecard JSON
       (`dev_screen_scorecard.json` + `.sha256.json`) with `outer_test_accessed: false`.
  2. `--mode locked-experiment` (Milestones 05-H, 05-I, 05-J — Full Multi-Fold Locked Suite):
     - Resolves single-source `effective_experiment_config.yaml` once via `ExperimentConfigResolver`.
     - Iterates target folds (`--folds all` -> `[0..6]` for `A0`, `[0..4]` for `A1`) under a
       shared monotonic deadline budget (`--max-runtime-seconds`, `--deadline-safety-margin-s`):
         a) `scripts/run_deterministic.py -- scripts/run_training.py --skip-if-complete`
         b) `scripts/run_deterministic.py -- scripts/run_inference.py --skip-if-complete`
         c) `scripts/run_evaluation.py --methods apt,ltt,ltt_heuristic`
     - Automatically runs pooled patient-level aggregation (`apt_pooled`, `ltt_pooled`,
       `ltt_heuristic_pooled`) across completed folds (`require_full_patient=True` when all
       canonical protocol folds complete; partial aggregation on clean `PARTIAL_BUDGET_STOP`)
       and mirrors summaries & pooled artifacts atomically to `--durable-sync-dir`.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.manifest import read_seizure_events_csv
from src.evaluation.apt import APTConfig, AdaptivePercentileThresholdSelector
from src.evaluation.calibration import (
    PARAMETRIC_CALIBRATION_METHODS,
    build_calibrator,
)
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig, LearnThenTestThresholdSelector
from src.evaluation.metrics import (
    compute_window_ranking_metrics,
    evaluate_clinical_predictions,
    validate_and_aggregate_fold_directories,
)
from src.evaluation.validator import (
    EVALUATION_SCHEMA_VERSION,
    OUTER_TEST_ROLE,
    OuterTestLeakageError,
    PredictionBundleValidator,
    assert_no_outer_test_leakage,
    sanitize_json_value,
    write_verified_json_artifact,
)
from src.training.datasets import SharedRecordTensorCache
from src.training.identity import ExperimentConfigResolver
from src.training.split_reader import CanonicalSplitReader

SUITE_SCHEMA_VERSION: str = "5.0.0"
DEV_SCREEN_ALLOWED_ROLES: frozenset[str] = frozenset({"inner_validation", "calibration"})


def _resolve_path(raw: str | Path, *, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _sync_verified_file_pair(local_path: Path, durable_path: Path) -> None:
    """Sync a file and its `.sha256.json` sidecar atomically if present."""
    if local_path.is_file():
        _atomic_copy_file(local_path, durable_path)
    sidecar = local_path.with_name(f"{local_path.name}.sha256.json")
    if sidecar.is_file():
        _atomic_copy_file(sidecar, durable_path.with_name(f"{durable_path.name}.sha256.json"))


def _parse_folds_arg(raw_folds: str, *, total_protocol_folds: int) -> list[int]:
    token = str(raw_folds).strip()
    if not token or token.lower() == "all":
        return list(range(int(total_protocol_folds)))
    folds: list[int] = []
    for part in token.split(","):
        p = part.strip()
        if not p:
            continue
        fid = int(p)
        if fid < 0 or fid >= int(total_protocol_folds):
            raise ValueError(
                f"Fold {fid} out of range for protocol with {total_protocol_folds} folds."
            )
        if fid not in folds:
            folds.append(fid)
    if not folds:
        raise ValueError(f"No valid folds parsed from --folds={raw_folds!r}")
    return folds


def assert_dev_screen_roles_safe(roles: Sequence[str]) -> tuple[str, ...]:
    """Fail closed with OuterTestLeakageError if `outer_test` appears in dev-screen roles."""
    cleaned = tuple(str(r).strip() for r in roles if str(r).strip())
    if not cleaned:
        raise ValueError("dev-screen requires non-empty development roles ('inner_validation,calibration').")
    if OUTER_TEST_ROLE in cleaned:
        raise OuterTestLeakageError(
            "Zero-leakage violation: `--mode dev-screen` strictly forbids accessing `outer_test`. "
            "Remove `outer_test` from --roles (allowed: 'inner_validation,calibration')."
        )
    disallowed = [r for r in cleaned if r not in DEV_SCREEN_ALLOWED_ROLES]
    if disallowed:
        raise ValueError(
            f"Unsupported dev-screen roles {disallowed}; allowed: {sorted(DEV_SCREEN_ALLOWED_ROLES)}."
        )
    if "inner_validation" not in cleaned or "calibration" not in cleaned:
        raise ValueError(
            "dev-screen requires both 'inner_validation' and 'calibration' roles for disjoint "
            "calibration fitting and APT/LTT development diagnostics."
        )
    return cleaned


def _load_eval_config(
    eval_yaml_path: Path,
    *,
    protocol_id: str,
    window_s: float,
    step_s: float,
    preictal_horizon_s: float,
    sph_s: float,
) -> Phase04EvaluationConfig:
    raw = yaml.safe_load(eval_yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Evaluation YAML must be a mapping: {eval_yaml_path}")
    cal_cfg = dict(raw.get("calibration", {}))
    thr_cfg = dict(raw.get("threshold_selection", {}))
    alarm_cfg = dict(raw.get("alarm_policy", {}))
    apt_raw = dict(raw.get("apt", {}))
    ltt_raw = dict(raw.get("ltt", {}))
    proto_cfg = dict(raw.get("protocol", {}))

    shared_alarm = {
        "fp_thr_on": float(alarm_cfg.get("fp_thr_on", 0.50)),
        "fp_thr_off": float(alarm_cfg.get("fp_thr_off", 0.25)),
        "fp_window_s": float(alarm_cfg.get("fp_window_s", 60.0)),
        "step_s": float(alarm_cfg.get("step_s", step_s)),
        "suppression_s": float(alarm_cfg.get("suppression_s", 900.0)),
        "suppression_anchor": str(alarm_cfg.get("suppression_anchor", "post_deactivation")),
        "gap_factor": float(alarm_cfg.get("gap_factor", 1.5)),
        "fp_warmup_policy": str(alarm_cfg.get("fp_warmup_policy", "fixed_denominator")),
        "reset_on_record_boundary": bool(alarm_cfg.get("reset_on_record_boundary", False)),
    }
    apt_cfg = APTConfig(
        interictal_fa_pct=float(apt_raw.get("interictal_fa_pct", 3.0)),
        min_interictal_samples=int(apt_raw.get("min_interictal_samples", 30)),
        tie_policy=str(apt_raw.get("tie_policy", "abstain_on_upper_ceiling_collapse")),
        **shared_alarm,
    )
    ltt_cfg = LTTConfig(
        alpha=float(ltt_raw.get("alpha", 0.05)),
        delta=float(ltt_raw.get("delta", 0.10)),
        pvalue_mode=str(ltt_raw.get("pvalue_mode", "exact_binomial_tail")),
        observation_unit=str(ltt_raw.get("observation_unit", "contiguous_block")),
        block_duration_s=float(ltt_raw.get("block_duration_s", 300.0)),
        block_loss_aggregation=str(ltt_raw.get("block_loss_aggregation", ltt_raw.get("block_aggregation", "auto"))),
        partial_block_policy=str(ltt_raw.get("partial_block_policy", "drop_under_min_fraction")),
        min_block_duration_fraction=float(
            ltt_raw.get("min_block_duration_fraction", ltt_raw.get("min_block_fraction", 0.5))
        ),
        grid_mode=str(ltt_raw.get("grid_mode", "fixed_uniform")),
        grid_size=int(ltt_raw.get("grid_size", 101)),
        window_s=float(window_s),
        allow_heuristic_fallback=bool(ltt_raw.get("allow_heuristic_fallback", False)),
        assume_verified_exchangeable_sampling=bool(
            ltt_raw.get("assume_verified_exchangeable_sampling", False)
        ),
        ljung_box_alpha=float(ltt_raw.get("ljung_box_alpha", 0.05)),
        **shared_alarm,
    )
    return Phase04EvaluationConfig(
        protocol_id=str(protocol_id).upper(),
        preictal_horizon_s=float(preictal_horizon_s),
        sph_s=float(sph_s),
        window_s=float(window_s),
        step_s=float(step_s),
        window_ranking_sph_mode=str(proto_cfg.get("window_ranking_sph_mode", "exclude")),
        calibration_method=str(cal_cfg.get("method", "temperature_scaling")),
        calibration_fit_role=str(cal_cfg.get("fit_role", "inner_validation")),
        calibration_sph_mode=str(cal_cfg.get("sph_mode", "exclude")),
        calibration_min_class_n=int(cal_cfg.get("min_class_n", 30)),
        calibration_min_range=float(cal_cfg.get("min_calibrated_range", 0.05)),
        threshold_selection_role=str(thr_cfg.get("role", "calibration")),
        apt=apt_cfg,
        ltt=ltt_cfg,
    )


def _fit_dev_calibrator(eval_cfg: Phase04EvaluationConfig, fit_rows: Sequence[Any]) -> Any:
    assert_no_outer_test_leakage(fit_rows, context="dev_screen_calibrator_fit")
    cal = build_calibrator(
        eval_cfg.calibration_method,
        min_class_n=eval_cfg.calibration_min_class_n,
        min_calibrated_range=eval_cfg.calibration_min_range,
        t_min=eval_cfg.calibration_t_min,
        t_max=eval_cfg.calibration_t_max,
    )
    cal.fit(
        fit_rows,
        fit_role="inner_validation",
        sph_mode=eval_cfg.calibration_sph_mode,
    )
    return cal


def _parse_json_stdout(out_text: str) -> dict[str, Any]:
    out = out_text.strip()
    if not out:
        return {}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        start = out.find("{")
        if start >= 0:
            return json.loads(out[start:])
        raise


def _run_subprocess_json(cmd: list[str], *, cwd: Path, stage_label: str) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{stage_label} failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\n"
            f"STDERR:\n{proc.stderr[-2000:]}"
        )
    return _parse_json_stdout(proc.stdout)


def _remaining_budget_s(
    *,
    t0: float,
    max_runtime_seconds: float | None,
) -> float | None:
    if max_runtime_seconds is None:
        return None
    return float(max_runtime_seconds) - (time.monotonic() - t0)


def _mean_finite(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not valid:
        return None
    return float(np.mean(valid))


def _build_training_argv(
    *,
    effective_cfg_path: Path,
    fid: int,
    seed: int,
    cache_root: Path,
    fold_dir: Path,
    durable_fold_dir: Path | None,
    sync_every_n_epochs: int,
    remaining_s: float | None,
    deadline_safety_margin_s: float,
    device: str,
    resume: bool,
    strict_env: bool,
    preload_records_to_ram: bool = True,
    step_telemetry: bool = False,
    filter_family: str | None = None,
    filter_causality: str | None = None,
) -> list[str]:
    argv = [
        "--config",
        str(effective_cfg_path),
        "--fold",
        str(fid),
        "--seed",
        str(seed),
        "--cache-root",
        str(cache_root),
        "--output-dir",
        str(fold_dir),
        "--sync-every-n-epochs",
        str(int(sync_every_n_epochs)),
        "--keep-remote-generations",
        "2",
        "--deadline-safety-margin-s",
        str(float(deadline_safety_margin_s)),
        "--device",
        str(device),
        "--skip-if-complete",
        "--preload-to-ram" if preload_records_to_ram else "--no-preload-to-ram",
        "--step-telemetry" if step_telemetry else "--no-step-telemetry",
    ]
    if filter_family is not None:
        argv.extend(["--filter-family", str(filter_family)])
    if filter_causality is not None:
        argv.extend(["--filter-causality", str(filter_causality)])
    if durable_fold_dir is not None:
        argv.extend(["--durable-sync-dir", str(durable_fold_dir)])
    if remaining_s is not None:
        argv.extend(["--max-runtime-seconds", str(max(0.1, round(remaining_s, 3)))])
    if resume:
        argv.append("--resume")
    if not strict_env:
        argv.append("--no-strict-env")
    return argv


def _build_training_cmd(
    *,
    effective_cfg_path: Path,
    fid: int,
    seed: int,
    cublas_config: str,
    cache_root: Path,
    fold_dir: Path,
    durable_fold_dir: Path | None,
    sync_every_n_epochs: int,
    remaining_s: float | None,
    deadline_safety_margin_s: float,
    device: str,
    resume: bool,
    strict_env: bool,
    preload_records_to_ram: bool = True,
    step_telemetry: bool = False,
    filter_family: str | None = None,
    filter_causality: str | None = None,
) -> list[str]:
    argv = _build_training_argv(
        effective_cfg_path=effective_cfg_path,
        fid=fid,
        seed=seed,
        cache_root=cache_root,
        fold_dir=fold_dir,
        durable_fold_dir=durable_fold_dir,
        sync_every_n_epochs=sync_every_n_epochs,
        remaining_s=remaining_s,
        deadline_safety_margin_s=deadline_safety_margin_s,
        device=device,
        resume=resume,
        strict_env=strict_env,
        preload_records_to_ram=preload_records_to_ram,
        step_telemetry=step_telemetry,
        filter_family=filter_family,
        filter_causality=filter_causality,
    )
    return [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_deterministic.py"),
        "--seed",
        str(seed),
        "--cublas-config",
        str(cublas_config),
        "--",
        str(REPO_ROOT / "scripts" / "run_training.py"),
        *argv,
    ]


def _build_inference_argv(
    *,
    effective_cfg_path: Path,
    checkpoint_path: Path,
    fid: int,
    seed: int,
    roles: Sequence[str],
    cache_root: Path,
    pred_dir: Path,
    durable_pred_dir: Path | None,
    sync_every_n_records: int,
    remaining_s: float | None,
    deadline_safety_margin_s: float,
    device: str,
    resume: bool,
    strict_env: bool,
    preload_records_to_ram: bool = True,
    filter_family: str | None = None,
    filter_causality: str | None = None,
) -> list[str]:
    argv = [
        "--checkpoint",
        str(checkpoint_path),
        "--config",
        str(effective_cfg_path),
        "--fold",
        str(fid),
        "--roles",
        ",".join(roles),
        "--cache-root",
        str(cache_root),
        "--output-dir",
        str(pred_dir),
        "--seed",
        str(seed),
        "--sync-every-n-records",
        str(int(sync_every_n_records)),
        "--deadline-safety-margin-s",
        str(float(deadline_safety_margin_s)),
        "--device",
        str(device),
        "--skip-if-complete",
        "--preload-to-ram" if preload_records_to_ram else "--no-preload-to-ram",
    ]
    if filter_family is not None:
        argv.extend(["--filter-family", str(filter_family)])
    if filter_causality is not None:
        argv.extend(["--filter-causality", str(filter_causality)])
    if durable_pred_dir is not None:
        argv.extend(["--durable-sync-dir", str(durable_pred_dir)])
    if remaining_s is not None:
        argv.extend(["--max-runtime-seconds", str(max(0.1, round(remaining_s, 3)))])
    argv.append("--resume" if resume else "--no-resume")
    if strict_env:
        argv.append("--strict-env")
    return argv


def _build_inference_cmd(
    *,
    effective_cfg_path: Path,
    checkpoint_path: Path,
    fid: int,
    seed: int,
    cublas_config: str,
    roles: Sequence[str],
    cache_root: Path,
    pred_dir: Path,
    durable_pred_dir: Path | None,
    sync_every_n_records: int,
    remaining_s: float | None,
    deadline_safety_margin_s: float,
    device: str,
    resume: bool,
    strict_env: bool,
    preload_records_to_ram: bool = True,
    filter_family: str | None = None,
    filter_causality: str | None = None,
) -> list[str]:
    argv = _build_inference_argv(
        effective_cfg_path=effective_cfg_path,
        checkpoint_path=checkpoint_path,
        fid=fid,
        seed=seed,
        roles=roles,
        cache_root=cache_root,
        pred_dir=pred_dir,
        durable_pred_dir=durable_pred_dir,
        sync_every_n_records=sync_every_n_records,
        remaining_s=remaining_s,
        deadline_safety_margin_s=deadline_safety_margin_s,
        device=device,
        resume=resume,
        strict_env=strict_env,
        preload_records_to_ram=preload_records_to_ram,
        filter_family=filter_family,
        filter_causality=filter_causality,
    )
    return [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_deterministic.py"),
        "--seed",
        str(seed),
        "--cublas-config",
        str(cublas_config),
        "--",
        str(REPO_ROOT / "scripts" / "run_inference.py"),
        *argv,
    ]


def _build_eval_argv(
    *,
    eval_config_path: Path,
    pred_dir: Path,
    fid: int,
    fold_dir: Path,
    split_manifest: Path,
    records_json: Path,
    events_csv: Path,
    protocol_id: str,
    eval_methods: Sequence[str],
    sph_mode: str,
    patient_id: str,
    branch: str,
    model_id: str,
    experiment_id: str,
    durable_eval_dir: Path | None,
    resume: bool,
) -> list[str]:
    md_out = fold_dir / "evaluation" / "summary_tables.md"
    argv = [
        "--config",
        str(eval_config_path),
        "--predictions-dir",
        str(pred_dir),
        "--fold",
        str(fid),
        "--output-dir",
        str(fold_dir),
        "--split-manifest",
        str(split_manifest),
        "--records-json",
        str(records_json),
        "--events-csv",
        str(events_csv),
        "--protocol",
        str(protocol_id),
        "--methods",
        ",".join(eval_methods),
        "--sph-mode",
        str(sph_mode),
        "--patient-id",
        str(patient_id),
        "--branch",
        str(branch),
        "--model-id",
        str(model_id),
        "--experiment-id",
        str(experiment_id),
        "--summary-markdown-out",
        str(md_out),
    ]
    if durable_eval_dir is not None:
        argv.extend(["--durable-sync-dir", str(durable_eval_dir)])
    argv.append("--resume" if resume else "--no-resume")
    return argv


def _build_eval_cmd(
    *,
    eval_config_path: Path,
    pred_dir: Path,
    fid: int,
    fold_dir: Path,
    split_manifest: Path,
    records_json: Path,
    events_csv: Path,
    protocol_id: str,
    eval_methods: Sequence[str],
    sph_mode: str,
    patient_id: str,
    branch: str,
    model_id: str,
    experiment_id: str,
    durable_eval_dir: Path | None,
    resume: bool,
) -> list[str]:
    argv = _build_eval_argv(
        eval_config_path=eval_config_path,
        pred_dir=pred_dir,
        fid=fid,
        fold_dir=fold_dir,
        split_manifest=split_manifest,
        records_json=records_json,
        events_csv=events_csv,
        protocol_id=protocol_id,
        eval_methods=eval_methods,
        sph_mode=sph_mode,
        patient_id=patient_id,
        branch=branch,
        model_id=model_id,
        experiment_id=experiment_id,
        durable_eval_dir=durable_eval_dir,
        resume=resume,
    )
    return [sys.executable, str(REPO_ROOT / "scripts" / "run_evaluation.py"), *argv]


def _execute_training_stage(
    *,
    in_process: bool,
    shared_record_cache: SharedRecordTensorCache | None,
    stage_label: str,
    cublas_config: str,
    **kwargs: Any,
) -> dict[str, Any]:
    if in_process:
        from scripts.run_training import execute_training_cli

        argv = _build_training_argv(**kwargs)
        rc, payload = execute_training_cli(
            argv,
            shared_record_cache=shared_record_cache,
            print_json=False,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if rc != 0:
            raise RuntimeError(f"{stage_label} (in-process) failed with rc={rc}")
        return payload
    cmd = _build_training_cmd(cublas_config=cublas_config, **kwargs)
    return _run_subprocess_json(cmd, cwd=REPO_ROOT, stage_label=stage_label)


def _execute_inference_stage(
    *,
    in_process: bool,
    shared_record_cache: SharedRecordTensorCache | None,
    stage_label: str,
    cublas_config: str,
    **kwargs: Any,
) -> dict[str, Any]:
    if in_process:
        from scripts.run_inference import execute_inference_cli

        argv = _build_inference_argv(**kwargs)
        rc, payload = execute_inference_cli(
            argv,
            shared_record_cache=shared_record_cache,
            print_json=False,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if rc != 0:
            raise RuntimeError(f"{stage_label} (in-process) failed with rc={rc}")
        return payload
    cmd = _build_inference_cmd(cublas_config=cublas_config, **kwargs)
    return _run_subprocess_json(cmd, cwd=REPO_ROOT, stage_label=stage_label)


def _execute_evaluation_stage(
    *,
    in_process: bool,
    stage_label: str,
    **kwargs: Any,
) -> dict[str, Any]:
    if in_process:
        from scripts.run_evaluation import main as run_evaluation_main

        argv = _build_eval_argv(**kwargs)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = int(run_evaluation_main(argv))
        if rc != 0:
            raise RuntimeError(f"{stage_label} (in-process) failed with rc={rc}")
        return _parse_json_stdout(buf.getvalue())
    cmd = _build_eval_cmd(**kwargs)
    return _run_subprocess_json(cmd, cwd=REPO_ROOT, stage_label=stage_label)


def _run_dev_screen_mode(
    *,
    args: argparse.Namespace,
    cfg: dict[str, Any],
    effective_cfg_path: Path,
    output_dir: Path,
    durable_root: Path | None,
    reader: CanonicalSplitReader,
    target_folds: list[int],
    cache_root: Path,
    events_csv: Path,
    t0: float,
    shared_record_cache: SharedRecordTensorCache | None = None,
) -> dict[str, Any]:
    raw_roles = (
        [r.strip() for r in str(args.roles).split(",") if r.strip()]
        if args.roles is not None
        else ["inner_validation", "calibration"]
    )
    dev_roles = assert_dev_screen_roles_safe(raw_roles)

    ds_cfg = cfg["dataset"]
    repro_cfg = cfg["reproducibility"]
    inf_cfg = cfg["inference"]
    seed = int(repro_cfg.get("train_seed", 42))
    cublas_cfg = str(repro_cfg.get("cublas_workspace_config", ":4096:8"))
    inf_sph_mode = str(inf_cfg.get("sph_mode", "countdown"))
    protocol_id = str(ds_cfg.get("protocol_id", "A1")).upper()

    eval_cfg = _load_eval_config(
        _resolve_path(args.eval_config, base=REPO_ROOT),
        protocol_id=protocol_id,
        window_s=float(ds_cfg.get("window_s", 10.0)),
        step_s=float(ds_cfg.get("step_s", 5.0)),
        preictal_horizon_s=float(ds_cfg.get("preictal_horizon_s", 1800.0)),
        sph_s=float(ds_cfg.get("sph_s", 60.0)),
    )
    seizure_events = read_seizure_events_csv(events_csv)

    fold_scorecards: list[dict[str, Any]] = []
    completed_folds: list[int] = []
    partial_folds: list[int] = []
    deferred_folds: list[int] = []
    budget_stopped = False

    for idx_f, fid in enumerate(target_folds):
        rem_s = _remaining_budget_s(t0=t0, max_runtime_seconds=args.max_runtime_seconds)
        if idx_f > 0 and rem_s is not None and rem_s <= float(args.deadline_safety_margin_s):
            deferred_folds.extend(target_folds[idx_f:])
            budget_stopped = True
            break

        fold_dir = output_dir / f"fold_{fid}_seed_{seed}"
        pred_dir = fold_dir / "predictions"
        dur_fold = None if durable_root is None else (durable_root / f"fold_{fid}")
        dur_pred = None if dur_fold is None else (dur_fold / "predictions")

        # 1. Train on fit_train + inner_validation ONLY
        _execute_training_stage(
            in_process=bool(getattr(args, "in_process", False)),
            shared_record_cache=shared_record_cache,
            stage_label=f"dev-screen train fold {fid}",
            effective_cfg_path=effective_cfg_path,
            fid=fid,
            seed=seed,
            cublas_config=cublas_cfg,
            cache_root=cache_root,
            fold_dir=fold_dir,
            durable_fold_dir=dur_fold,
            sync_every_n_epochs=int(args.sync_every_n_epochs),
            remaining_s=rem_s,
            deadline_safety_margin_s=float(args.deadline_safety_margin_s),
            device=str(args.device),
            resume=bool(args.resume),
            strict_env=bool(args.strict_env),
            preload_records_to_ram=bool(getattr(args, "preload_records_to_ram", True)),
            step_telemetry=bool(getattr(args, "step_telemetry", False)),
            filter_family=getattr(args, "filter_family", None),
            filter_causality=getattr(args, "filter_causality", None),
        )
        train_summ = json.loads((fold_dir / "training_summary.json").read_text(encoding="utf-8"))
        tr_status = str(train_summ.get("status", "FAILED"))
        if tr_status in ("PARTIAL_BUDGET_STOP", "PARTIAL_INTERRUPTED"):
            partial_folds.append(fid)
            deferred_folds.extend(target_folds[idx_f + 1 :])
            budget_stopped = True
            break
        if tr_status != "COMPLETE":
            raise RuntimeError(f"Unexpected training status on fold {fid}: {tr_status}")

        # 2. Inference strictly on inner_validation,calibration (NEVER outer_test!)
        rem_s = _remaining_budget_s(t0=t0, max_runtime_seconds=args.max_runtime_seconds)
        if rem_s is not None and rem_s <= float(args.deadline_safety_margin_s):
            partial_folds.append(fid)
            deferred_folds.extend(target_folds[idx_f + 1 :])
            budget_stopped = True
            break

        best_ckpt = fold_dir / "checkpoints" / "best_inner_val.pt"
        inf_out = _execute_inference_stage(
            in_process=bool(getattr(args, "in_process", False)),
            shared_record_cache=shared_record_cache,
            stage_label=f"dev-screen infer fold {fid}",
            effective_cfg_path=effective_cfg_path,
            checkpoint_path=best_ckpt,
            fid=fid,
            seed=seed,
            cublas_config=cublas_cfg,
            roles=dev_roles,
            cache_root=cache_root,
            pred_dir=pred_dir,
            durable_pred_dir=dur_pred,
            sync_every_n_records=int(args.sync_every_n_records),
            remaining_s=rem_s,
            deadline_safety_margin_s=float(args.deadline_safety_margin_s),
            device=str(args.device),
            resume=bool(args.resume),
            strict_env=bool(args.strict_env),
            preload_records_to_ram=bool(getattr(args, "preload_records_to_ram", True)),
            filter_family=getattr(args, "filter_family", None),
            filter_causality=getattr(args, "filter_causality", None),
        )
        inf_status = (
            "COMPLETE"
            if inf_out.get("reused_completed_predictions")
            else str(inf_out.get("status", "COMPLETE"))
        )
        if inf_status in ("PARTIAL_BUDGET_STOP", "PARTIAL_INTERRUPTED"):
            partial_folds.append(fid)
            deferred_folds.extend(target_folds[idx_f + 1 :])
            budget_stopped = True
            break

        # 3. Validate bundle strictly on dev roles and enforce zero outer_test rows
        f_spec = reader.load_fold(fid)
        bundle = PredictionBundleValidator.validate_directory(
            pred_dir,
            split_fold=f_spec,
            expected_roles=dev_roles,
            sph_mode=inf_sph_mode,
            verify_checksums=True,
            strict=True,
        )
        assert_no_outer_test_leakage(bundle.rows, context=f"dev_screen_fold_{fid}")
        outer_rows = bundle.role_rows(OUTER_TEST_ROLE)
        if len(outer_rows) > 0:
            raise OuterTestLeakageError(
                f"dev-screen fold {fid} unexpectedly contains {len(outer_rows)} outer_test rows!"
            )

        val_rows = bundle.role_rows("inner_validation")
        cal_rows = bundle.role_rows("calibration")

        # 4. Fit calibrator strictly on inner_validation, evaluate diagnostics on inner_val & calibration
        calibrator = _fit_dev_calibrator(eval_cfg, val_rows)
        val_scores = calibrator.transform_rows(val_rows)
        cal_scores = calibrator.transform_rows(cal_rows)

        val_ranking = compute_window_ranking_metrics(
            val_rows, val_scores, sph_mode=eval_cfg.window_ranking_sph_mode
        )
        cal_ranking = compute_window_ranking_metrics(
            cal_rows, cal_scores, sph_mode=eval_cfg.window_ranking_sph_mode
        )

        # 5. Select APT strictly on calibration and compute calibration-set clinical diagnostics
        apt_res = AdaptivePercentileThresholdSelector(eval_cfg.apt).select(
            cal_rows, scores=cal_scores, selection_role="calibration"
        )
        cal_event_id_set = {str(eid) for eid in f_spec.role_event_ids["calibration"]}
        cal_events = [ev for ev in seizure_events if str(ev.event_id) in cal_event_id_set]
        apt_cal_metrics = evaluate_clinical_predictions(
            cal_rows,
            cal_scores,
            events=cal_events,
            alarm_policy_config=apt_res.alarm_policy_config,
            protocol_id=eval_cfg.protocol_id,
            preictal_horizon_s=eval_cfg.preictal_horizon_s,
            sph_s=eval_cfg.sph_s,
            window_ranking_sph_mode=eval_cfg.window_ranking_sph_mode,
            multi_seizure_horizon_policy=eval_cfg.multi_seizure_horizon_policy,
        )

        # 6. Strict LTT & Heuristic LTT diagnostics on calibration (disjoint from inner_validation calibrator)
        cal_fit_wids = (
            calibrator.fitted_window_ids
            if calibrator.method in PARAMETRIC_CALIBRATION_METHODS
            else ()
        )
        ref_scores_grid = (
            val_scores if eval_cfg.ltt.grid_mode == "disjoint_reference_quantiles" else None
        )
        ref_wids_grid = (
            [r.window_id for r in val_rows]
            if eval_cfg.ltt.grid_mode == "disjoint_reference_quantiles"
            else ()
        )
        ltt_strict = LearnThenTestThresholdSelector(eval_cfg.ltt).select(
            cal_rows,
            scores=cal_scores,
            selection_role="calibration",
            calibrator_method=calibrator.method,
            calibrator_fit_window_ids=cal_fit_wids,
            disjoint_reference_scores=ref_scores_grid,
            disjoint_reference_window_ids=ref_wids_grid,
        )
        ltt_heur_cfg = replace(
            eval_cfg.ltt,
            allow_heuristic_fallback=True,
            assume_verified_exchangeable_sampling=False,
        )
        ltt_heur = LearnThenTestThresholdSelector(ltt_heur_cfg).select(
            cal_rows,
            scores=cal_scores,
            selection_role="calibration",
            calibrator_method=calibrator.method,
            calibrator_fit_window_ids=cal_fit_wids,
            disjoint_reference_scores=ref_scores_grid,
            disjoint_reference_window_ids=ref_wids_grid,
        )

        es_state = dict(train_summ.get("early_stopping_state", {}))
        best_val_loss = train_summ.get("best_inner_val_loss", es_state.get("best_metric"))
        fold_scorecards.append(
            {
                "fold_id": int(fid),
                "epochs_completed": int(train_summ.get("epochs_completed", 0)),
                "early_stopping_monitor": str(es_state.get("monitor", "inner_validation_loss")),
                "inner_val_best_loss": float(best_val_loss) if best_val_loss is not None else None,
                "inner_val_best_metric": es_state.get("best_metric"),
                "calibrator_method": eval_cfg.calibration_method,
                "calibrator_status": str(getattr(calibrator, "status", "UNKNOWN")),
                "inner_val_roc_auc": val_ranking.get("roc_auc"),
                "inner_val_ap": val_ranking.get("average_precision"),
                "calibration_roc_auc": cal_ranking.get("roc_auc"),
                "calibration_ap": cal_ranking.get("average_precision"),
                "calibration_apt_status": apt_res.status,
                "calibration_apt_threshold": (
                    None if math.isinf(apt_res.selected_score_threshold) else float(apt_res.selected_score_threshold)
                ),
                "calibration_apt_far_per_h": apt_cal_metrics.get("far_per_h"),
                "calibration_apt_far_eligible_per_h": apt_cal_metrics.get("far_eligible_per_h"),
                "calibration_apt_tiw": apt_cal_metrics.get("tiw_interictal"),
                "calibration_apt_event_sensitivity": apt_cal_metrics.get("sensitivity"),
                "calibration_ltt_status": ltt_strict.status,
                "calibration_ltt_guarantee_status": ltt_strict.guarantee_status,
                "calibration_ltt_heuristic_status": ltt_heur.status,
                "calibration_ltt_heuristic_guarantee_status": ltt_heur.guarantee_status,
                "n_inner_validation_rows": len(val_rows),
                "n_calibration_rows": len(cal_rows),
                "outer_test_rows_present": 0,
                "outer_test_accessed": False,
            }
        )
        completed_folds.append(fid)

    suite_status = "PARTIAL_BUDGET_STOP" if budget_stopped else "COMPLETE"
    scorecard = sanitize_json_value(
        {
            "schema_version": SUITE_SCHEMA_VERSION,
            "mode": "dev-screen",
            "status": suite_status,
            "completed": (suite_status == "COMPLETE" and len(completed_folds) == len(target_folds)),
            "outer_test_accessed": False,
            "roles_evaluated": list(dev_roles),
            "experiment_id": str(cfg.get("experiment_id", "")),
            "patient_id": str(ds_cfg.get("patient_id", "")),
            "branch": str(cfg.get("branch", "")),
            "model_id": str(cfg["model"].get("model_id", "")),
            "protocol_id": protocol_id,
            "seed": seed,
            "effective_config_sha256": str(cfg.get("_resolved_meta", {}).get("effective_config_sha256", "")),
            "target_folds": target_folds,
            "completed_folds": completed_folds,
            "partial_folds": partial_folds,
            "deferred_folds": deferred_folds,
            "wall_seconds": round(time.monotonic() - t0, 4),
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "aggregate_dev_summary": {
                "n_folds_completed": len(fold_scorecards),
                "mean_inner_val_best_loss": _mean_finite([f["inner_val_best_loss"] for f in fold_scorecards]),
                "mean_inner_val_roc_auc": _mean_finite([f["inner_val_roc_auc"] for f in fold_scorecards]),
                "mean_inner_val_ap": _mean_finite([f["inner_val_ap"] for f in fold_scorecards]),
                "mean_calibration_roc_auc": _mean_finite([f["calibration_roc_auc"] for f in fold_scorecards]),
                "mean_calibration_ap": _mean_finite([f["calibration_ap"] for f in fold_scorecards]),
                "mean_calibration_apt_far_per_h": _mean_finite(
                    [f["calibration_apt_far_per_h"] for f in fold_scorecards]
                ),
                "mean_calibration_apt_tiw": _mean_finite([f["calibration_apt_tiw"] for f in fold_scorecards]),
            },
            "folds": fold_scorecards,
        }
    )
    scorecard_path = output_dir / "dev_screen_scorecard.json"
    write_verified_json_artifact(scorecard_path, scorecard)
    if durable_root is not None:
        _atomic_copy_file(effective_cfg_path, durable_root / effective_cfg_path.name)
        _sync_verified_file_pair(scorecard_path, durable_root / scorecard_path.name)
    return scorecard


def _run_locked_experiment_mode(
    *,
    args: argparse.Namespace,
    cfg: dict[str, Any],
    effective_cfg_path: Path,
    output_dir: Path,
    durable_root: Path | None,
    reader: CanonicalSplitReader,
    target_folds: list[int],
    cache_root: Path,
    split_manifest: Path,
    records_json: Path,
    events_csv: Path,
    t0: float,
    shared_record_cache: SharedRecordTensorCache | None = None,
) -> dict[str, Any]:
    ds_cfg = cfg["dataset"]
    repro_cfg = cfg["reproducibility"]
    inf_cfg = cfg["inference"]
    seed = int(repro_cfg.get("train_seed", 42))
    cublas_cfg = str(repro_cfg.get("cublas_workspace_config", ":4096:8"))
    inf_sph_mode = str(inf_cfg.get("sph_mode", "countdown"))
    protocol_id = str(ds_cfg.get("protocol_id", "A1")).upper()
    patient_id = str(ds_cfg.get("patient_id", "chb01"))
    branch = str(cfg.get("branch", "branch_a"))
    model_id = str(cfg["model"].get("model_id", ""))
    experiment_id = str(cfg.get("experiment_id", ""))
    eval_methods = Phase04Evaluator._normalize_methods(args.eval_methods)
    eval_cfg_path = _resolve_path(args.eval_config, base=REPO_ROOT)

    completed_folds: list[int] = []
    partial_folds: list[int] = []
    deferred_folds: list[int] = []
    fold_records: list[dict[str, Any]] = []
    fold_eval_dirs: list[Path] = []
    budget_stopped = False

    for idx_f, fid in enumerate(target_folds):
        rem_s = _remaining_budget_s(t0=t0, max_runtime_seconds=args.max_runtime_seconds)
        if idx_f > 0 and rem_s is not None and rem_s <= float(args.deadline_safety_margin_s):
            deferred_folds.extend(target_folds[idx_f:])
            budget_stopped = True
            break

        fold_dir = output_dir / f"fold_{fid}_seed_{seed}"
        pred_dir = fold_dir / "predictions"
        dur_fold = None if durable_root is None else (durable_root / f"fold_{fid}")
        dur_pred = None if dur_fold is None else (dur_fold / "predictions")
        dur_eval = None if dur_fold is None else (dur_fold / "evaluation")

        # 1. Deterministic training (skip-if-complete + resume + in-loop durable sync)
        _execute_training_stage(
            in_process=bool(getattr(args, "in_process", False)),
            shared_record_cache=shared_record_cache,
            stage_label=f"locked train fold {fid}",
            effective_cfg_path=effective_cfg_path,
            fid=fid,
            seed=seed,
            cublas_config=cublas_cfg,
            cache_root=cache_root,
            fold_dir=fold_dir,
            durable_fold_dir=dur_fold,
            sync_every_n_epochs=int(args.sync_every_n_epochs),
            remaining_s=rem_s,
            deadline_safety_margin_s=float(args.deadline_safety_margin_s),
            device=str(args.device),
            resume=bool(args.resume),
            strict_env=bool(args.strict_env),
            preload_records_to_ram=bool(getattr(args, "preload_records_to_ram", True)),
            step_telemetry=bool(getattr(args, "step_telemetry", False)),
            filter_family=getattr(args, "filter_family", None),
            filter_causality=getattr(args, "filter_causality", None),
        )
        train_summ = json.loads((fold_dir / "training_summary.json").read_text(encoding="utf-8"))
        tr_status = str(train_summ.get("status", "FAILED"))
        if tr_status in ("PARTIAL_BUDGET_STOP", "PARTIAL_INTERRUPTED"):
            partial_folds.append(fid)
            deferred_folds.extend(target_folds[idx_f + 1 :])
            fold_records.append({"fold_id": fid, "stage_stopped": "training", "status": tr_status})
            budget_stopped = True
            break
        if tr_status != "COMPLETE":
            raise RuntimeError(f"Unexpected training status on fold {fid}: {tr_status}")

        # 2. Deterministic streaming inference (all 3 evaluation roles)
        rem_s = _remaining_budget_s(t0=t0, max_runtime_seconds=args.max_runtime_seconds)
        if rem_s is not None and rem_s <= float(args.deadline_safety_margin_s):
            partial_folds.append(fid)
            deferred_folds.extend(target_folds[idx_f + 1 :])
            fold_records.append({"fold_id": fid, "stage_stopped": "pre_inference", "status": "PARTIAL_BUDGET_STOP"})
            budget_stopped = True
            break

        best_ckpt = fold_dir / "checkpoints" / "best_inner_val.pt"
        inf_out = _execute_inference_stage(
            in_process=bool(getattr(args, "in_process", False)),
            shared_record_cache=shared_record_cache,
            stage_label=f"locked inference fold {fid}",
            effective_cfg_path=effective_cfg_path,
            checkpoint_path=best_ckpt,
            fid=fid,
            seed=seed,
            cublas_config=cublas_cfg,
            roles=("inner_validation", "calibration", "outer_test"),
            cache_root=cache_root,
            pred_dir=pred_dir,
            durable_pred_dir=dur_pred,
            sync_every_n_records=int(args.sync_every_n_records),
            remaining_s=rem_s,
            deadline_safety_margin_s=float(args.deadline_safety_margin_s),
            device=str(args.device),
            resume=bool(args.resume),
            strict_env=bool(args.strict_env),
            preload_records_to_ram=bool(getattr(args, "preload_records_to_ram", True)),
            filter_family=getattr(args, "filter_family", None),
            filter_causality=getattr(args, "filter_causality", None),
        )
        inf_status = (
            "COMPLETE"
            if inf_out.get("reused_completed_predictions")
            else str(inf_out.get("status", "COMPLETE"))
        )
        if inf_status in ("PARTIAL_BUDGET_STOP", "PARTIAL_INTERRUPTED"):
            partial_folds.append(fid)
            deferred_folds.extend(target_folds[idx_f + 1 :])
            fold_records.append({"fold_id": fid, "stage_stopped": "inference", "status": inf_status})
            budget_stopped = True
            break

        # 3. Locked 3-method clinical evaluation (apt, ltt, ltt_heuristic)
        eval_man = _execute_evaluation_stage(
            in_process=bool(getattr(args, "in_process", False)),
            stage_label=f"locked evaluation fold {fid}",
            eval_config_path=eval_cfg_path,
            pred_dir=pred_dir,
            fid=fid,
            fold_dir=fold_dir,
            split_manifest=split_manifest,
            records_json=records_json,
            events_csv=events_csv,
            protocol_id=protocol_id,
            eval_methods=eval_methods,
            sph_mode=inf_sph_mode,
            patient_id=patient_id,
            branch=branch,
            model_id=model_id,
            experiment_id=experiment_id,
            durable_eval_dir=dur_eval,
            resume=bool(args.resume),
        )
        completed_folds.append(fid)
        fold_eval_dirs.append(fold_dir)
        fold_records.append(
            {
                "fold_id": int(fid),
                "status": str(eval_man.get("status", "COMPLETE")),
                "training_epochs_completed": int(train_summ.get("epochs_completed", 0)),
                "active_methods": list(eval_methods),
                "fold_dir": str(fold_dir),
                "eval_root": str(fold_dir / "evaluation"),
                "durable_fold_dir": str(dur_fold) if dur_fold is not None else None,
            }
        )

    # 4. Pooled multi-fold aggregation across all active methods
    all_canonical_folds_done = (
        len(completed_folds) == reader.n_folds and set(completed_folds) == set(range(reader.n_folds))
    )
    pooled_summary_path: Path | None = None
    pooled_payload: dict[str, Any] | None = None
    if fold_eval_dirs:
        pooled_dir = output_dir / "pooled_evaluation"
        pooled_dir.mkdir(parents=True, exist_ok=True)
        pooled_by_method: dict[str, Any] = {}
        for m in eval_methods:
            pooled_by_method[f"{m}_pooled"] = validate_and_aggregate_fold_directories(
                fold_eval_dirs,
                split_reader=reader,
                method=m,
                allow_partial=not all_canonical_folds_done,
                require_full_patient=all_canonical_folds_done,
                compute_pooled_oof_ranking=True,
            )
        pooled_payload = sanitize_json_value(
            {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "mode": "multi_fold_pooled_aggregation",
                "experiment_id": experiment_id,
                "patient_id": patient_id,
                "branch": branch,
                "model_id": model_id,
                "protocol_id": protocol_id,
                "seed": seed,
                "methods": list(eval_methods),
                "full_patient_complete": all_canonical_folds_done,
                "total_protocol_folds": reader.n_folds,
                "completed_folds": completed_folds,
                "source_eval_dirs": [str(d) for d in fold_eval_dirs],
                **pooled_by_method,
            }
        )
        pooled_summary_path = pooled_dir / "pooled_evaluation_summary.json"
        write_verified_json_artifact(pooled_summary_path, pooled_payload)

    suite_status = "PARTIAL_BUDGET_STOP" if budget_stopped else "COMPLETE"
    suite_summary = sanitize_json_value(
        {
            "schema_version": SUITE_SCHEMA_VERSION,
            "mode": "locked-experiment",
            "status": suite_status,
            "completed": (suite_status == "COMPLETE" and len(completed_folds) == len(target_folds)),
            "full_patient_complete": all_canonical_folds_done,
            "in_process": bool(getattr(args, "in_process", False)),
            "shared_cache_stats": (
                shared_record_cache.stats() if shared_record_cache is not None else None
            ),
            "experiment_id": experiment_id,
            "patient_id": patient_id,
            "branch": branch,
            "model_id": model_id,
            "protocol_id": protocol_id,
            "seed": seed,
            "eval_methods": list(eval_methods),
            "effective_config_sha256": str(cfg.get("_resolved_meta", {}).get("effective_config_sha256", "")),
            "target_folds": target_folds,
            "completed_folds": completed_folds,
            "partial_folds": partial_folds,
            "deferred_folds": deferred_folds,
            "total_protocol_folds": reader.n_folds,
            "wall_seconds": round(time.monotonic() - t0, 4),
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "pooled_evaluation_summary_path": str(pooled_summary_path) if pooled_summary_path is not None else None,
            "pooled_evaluation_summary": pooled_payload,
            "folds": fold_records,
        }
    )
    suite_summary_path = output_dir / "suite_summary.json"
    write_verified_json_artifact(suite_summary_path, suite_summary)

    if durable_root is not None:
        _atomic_copy_file(effective_cfg_path, durable_root / effective_cfg_path.name)
        if pooled_summary_path is not None:
            _sync_verified_file_pair(
                pooled_summary_path,
                durable_root / "pooled_evaluation" / pooled_summary_path.name,
            )
        _sync_verified_file_pair(suite_summary_path, durable_root / suite_summary_path.name)

    return suite_summary


def assert_fold_local_dev_outer_disjoint(fold: Any) -> dict[str, Any]:
    """Fail-closed proof that fold k's development partitions are 100% disjoint from outer_test_k."""
    dev_roles = ("fit_train", "inner_validation", "calibration")
    dev_events: set[str] = set()
    dev_records: set[str] = set()
    dev_windows: set[str] = set()
    for role in dev_roles:
        dev_events.update(str(e) for e in fold.role_event_ids.get(role, ()))
        dev_records.update(str(r) for r in fold.role_record_ids.get(role, ()))
        dev_windows.update(str(s.window_id) for s in fold.samples_for_role(role, sph_mode="countdown"))

    outer_events = {str(e) for e in fold.role_event_ids.get(OUTER_TEST_ROLE, ())}
    outer_records = {str(r) for r in fold.role_record_ids.get(OUTER_TEST_ROLE, ())}
    outer_windows = {str(s.window_id) for s in fold.samples_for_role(OUTER_TEST_ROLE, sph_mode="countdown")}

    ev_overlap = sorted(dev_events & outer_events)
    rec_overlap = sorted(dev_records & outer_records)
    win_overlap = sorted(dev_windows & outer_windows)
    if ev_overlap or rec_overlap or win_overlap:
        raise OuterTestLeakageError(
            f"Fold-local nested disjointness violation on fold {fold.fold_id}: "
            f"event_overlap={ev_overlap[:5]}, record_overlap={rec_overlap[:5]}, "
            f"window_overlap={win_overlap[:5]}."
        )

    n_inner_val_events = len(fold.role_event_ids.get("inner_validation", ()))
    n_calib_events = len(fold.role_event_ids.get("calibration", ()))
    n_outer_events = len(outer_events)
    small_cluster_warning = (
        f"Small-cluster finite-sample warning on fold {fold.fold_id}: "
        f"inner_validation has {n_inner_val_events} seizure event(s) and calibration has "
        f"{n_calib_events} seizure event(s); fold-local nested ranking has high variance."
        if (n_inner_val_events <= 2 or n_calib_events <= 2)
        else None
    )
    return {
        "fold_id": int(fold.fold_id),
        "disjoint_verified": True,
        "event_overlap_count": 0,
        "record_overlap_count": 0,
        "window_overlap_count": 0,
        "n_dev_events": len(dev_events),
        "n_outer_test_events": n_outer_events,
        "n_inner_val_events": n_inner_val_events,
        "n_calibration_events": n_calib_events,
        "n_dev_records": len(dev_records),
        "n_outer_test_records": len(outer_records),
        "n_dev_windows": len(dev_windows),
        "n_outer_test_windows": len(outer_windows),
        "small_cluster_warning": small_cluster_warning,
    }


def _apply_phase05_1_cfg_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply Phase 05.1 CLI overrides consistently onto resolved experiment config dicts."""
    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    loss_cfg = dict(train_cfg.get("loss", {}))

    if getattr(args, "broadband_decimate_128hz", None) is not None:
        ds_cfg["broadband_decimate_256_to_128hz"] = bool(args.broadband_decimate_128hz)
        if args.broadband_decimate_128hz and getattr(args, "temporal_sfreq_hz", None) is None:
            ds_cfg["temporal_sfreq_hz"] = 128.0
    if getattr(args, "temporal_sfreq_hz", None) is not None:
        ds_cfg["temporal_sfreq_hz"] = float(args.temporal_sfreq_hz)
    if getattr(args, "filter_family", None) is not None:
        ds_cfg["filter_family"] = str(args.filter_family)
    if getattr(args, "filter_causality", None) is not None:
        ds_cfg["filter_causality"] = str(args.filter_causality)
    if str(model_cfg.get("model_id", "")).strip().lower() == "eeg_vit" and ds_cfg.get("temporal_sfreq_hz") is not None:
        model_cfg["temporal_sfreq_hz"] = float(ds_cfg["temporal_sfreq_hz"])
    if getattr(args, "loss_rank_weight", None) is not None:
        loss_cfg["rank_weight"] = float(args.loss_rank_weight)
    if getattr(args, "loss_early_warning_boost", None) is not None:
        loss_cfg["early_warning_boost"] = float(args.loss_early_warning_boost)
    if getattr(args, "entropy_fusion_mode", None) is not None:
        model_cfg["entropy_fusion_mode"] = str(args.entropy_fusion_mode)
    if getattr(args, "entropy_iqr_clip", None) is not None:
        train_cfg["entropy_iqr_clip"] = float(args.entropy_iqr_clip)
        ds_cfg["entropy_iqr_clip"] = float(args.entropy_iqr_clip)
    if getattr(args, "stem_stride", None) is not None:
        model_cfg["stem_stride"] = int(args.stem_stride)
    train_cfg["loss"] = loss_cfg
    return cfg


def _nested_candidate_sort_key(rec: Mapping[str, Any]) -> tuple[float, float, float, int]:
    """Deterministic fold-local selection ranking: +calibration_ap, +inner_val_ap, -inner_val_best_loss."""
    cal_ap_raw = rec.get("calibration_ap")
    val_ap_raw = rec.get("inner_val_ap")
    val_loss_raw = rec.get("inner_val_best_loss")
    cal_ap = float(cal_ap_raw) if (cal_ap_raw is not None and math.isfinite(float(cal_ap_raw))) else -1.0
    val_ap = float(val_ap_raw) if (val_ap_raw is not None and math.isfinite(float(val_ap_raw))) else -1.0
    val_loss = float(val_loss_raw) if (val_loss_raw is not None and math.isfinite(float(val_loss_raw))) else 1e9
    return (cal_ap, val_ap, -val_loss, -int(rec.get("candidate_index", 0)))


def _run_fold_local_nested_mode(
    *,
    args: argparse.Namespace,
    candidate_paths: Sequence[Path],
    base_overrides: Mapping[str, Any],
    output_dir: Path,
    durable_root: Path | None,
    reader: CanonicalSplitReader,
    target_folds: list[int],
    cache_root: Path,
    split_manifest: Path,
    records_json: Path,
    events_csv: Path,
    t0: float,
    shared_record_cache: SharedRecordTensorCache | None = None,
) -> dict[str, Any]:
    """Strict fold-local grouped nested model selection (Varma & Simon 2006 / Cawley & Talbot 2010).

    For each outer fold k independently:
      1. Proves dev_k ∩ outer_test_k == ∅ across events, records, and windows (fail-closed).
      2. Screens all candidate configs strictly on fold k's development roles (fit_train_k,
         inner_validation_k, calibration_k) with ZERO outer_test_k generation or inspection.
      3. Locks fold k's winner by (+calibration_ap, +inner_val_ap, -inner_val_best_loss).
      4. Runs outer_test_k inference and 3-method evaluation ONCE for the single locked winner.
    """
    if len(candidate_paths) < 2:
        raise ValueError(
            f"--mode fold-local-nested requires at least 2 --candidate-configs, got {len(candidate_paths)}."
        )

    eval_methods = Phase04Evaluator._normalize_methods(args.eval_methods)
    eval_cfg_path = _resolve_path(args.eval_config, base=REPO_ROOT)

    completed_folds: list[int] = []
    partial_folds: list[int] = []
    deferred_folds: list[int] = []
    selected_fold_eval_dirs: list[Path] = []
    per_fold_nested_records: list[dict[str, Any]] = []
    budget_stopped = False

    for idx_f, fid in enumerate(target_folds):
        rem_s = _remaining_budget_s(t0=t0, max_runtime_seconds=args.max_runtime_seconds)
        if idx_f > 0 and rem_s is not None and rem_s <= float(args.deadline_safety_margin_s):
            deferred_folds.extend(target_folds[idx_f:])
            budget_stopped = True
            break

        # 1. Fail-closed fold-local disjointness proof BEFORE screening any candidate
        f_spec = reader.load_fold(fid)
        disjoint_proof = assert_fold_local_dev_outer_disjoint(f_spec)

        fold_nested_dir = output_dir / f"fold_{fid}_nested"
        cand_root = fold_nested_dir / "candidates"
        cand_root.mkdir(parents=True, exist_ok=True)
        dur_fold_nested = None if durable_root is None else (durable_root / f"fold_{fid}_nested")

        candidate_table: list[dict[str, Any]] = []
        cand_artifacts: dict[int, dict[str, Any]] = {}
        fold_budget_hit = False

        # 2. Strictly fold-k-local dev-screen across all candidates (ZERO outer_test_k access!)
        for c_idx, c_path in enumerate(candidate_paths):
            rem_c = _remaining_budget_s(t0=t0, max_runtime_seconds=args.max_runtime_seconds)
            if c_idx > 0 and rem_c is not None and rem_c <= float(args.deadline_safety_margin_s):
                fold_budget_hit = True
                break

            cand_ov = dict(base_overrides)
            # Let each candidate keep its own YAML model_id/experiment_id unless explicitly forced single-model
            cand_ov["model_id"] = None
            cand_ov["experiment_id"] = None
            cand_cfg = ExperimentConfigResolver.resolve_experiment_config(
                _resolve_path(c_path, base=REPO_ROOT),
                overrides=cand_ov,
                repo_root=REPO_ROOT,
                validate_manifests_on_disk=True,
            )
            cand_cfg = _apply_phase05_1_cfg_overrides(cand_cfg, args)
            cand_slug = f"cand_{c_idx:02d}_{Path(c_path).stem}"
            cand_out_dir = cand_root / cand_slug
            cand_out_dir.mkdir(parents=True, exist_ok=True)
            cand_eff_cfg_path = ExperimentConfigResolver.write_effective_config_yaml(
                cand_cfg,
                cand_out_dir / "effective_dev_screen_config.yaml",
            )
            cand_dur = None if dur_fold_nested is None else (dur_fold_nested / "candidates" / cand_slug)

            # Force dev-screen roles strictly to inner_validation,calibration
            dev_args = argparse.Namespace(**vars(args))
            dev_args.roles = "inner_validation,calibration"
            sc = _run_dev_screen_mode(
                args=dev_args,
                cfg=cand_cfg,
                effective_cfg_path=cand_eff_cfg_path,
                output_dir=cand_out_dir,
                durable_root=cand_dur,
                reader=reader,
                target_folds=[fid],
                cache_root=cache_root,
                events_csv=events_csv,
                t0=t0,
                shared_record_cache=shared_record_cache,
            )
            if sc.get("status") != "COMPLETE" or not sc.get("folds"):
                fold_budget_hit = True
                break
            if sc.get("outer_test_accessed") is not False:
                raise OuterTestLeakageError(
                    f"Nested dev-screen candidate {cand_slug} on fold {fid} reported outer_test_accessed!=False."
                )
            f_sc = dict(sc["folds"][0])
            if int(f_sc.get("outer_test_rows_present", -1)) != 0:
                raise OuterTestLeakageError(
                    f"Nested dev-screen candidate {cand_slug} on fold {fid} leaked outer_test rows."
                )

            seed_c = int(cand_cfg["reproducibility"].get("train_seed", 42))
            cand_entry = {
                "candidate_index": int(c_idx),
                "candidate_slug": cand_slug,
                "candidate_config_path": str(c_path),
                "experiment_id": str(cand_cfg.get("experiment_id", cand_slug)),
                "model_id": str(cand_cfg["model"].get("model_id", "")),
                "representation_mode": str(cand_cfg["dataset"].get("representation_mode", "")),
                "effective_config_sha256": str(
                    cand_cfg.get("_resolved_meta", {}).get("effective_config_sha256", "")
                ),
                "inner_val_best_loss": f_sc.get("inner_val_best_loss"),
                "inner_val_roc_auc": f_sc.get("inner_val_roc_auc"),
                "inner_val_ap": f_sc.get("inner_val_ap"),
                "calibration_roc_auc": f_sc.get("calibration_roc_auc"),
                "calibration_ap": f_sc.get("calibration_ap"),
                "calibration_apt_far_per_h": f_sc.get("calibration_apt_far_per_h"),
                "calibration_apt_tiw": f_sc.get("calibration_apt_tiw"),
                "outer_test_accessed": False,
                "outer_test_rows_present": 0,
            }
            candidate_table.append(cand_entry)
            cand_artifacts[c_idx] = {
                "cfg": cand_cfg,
                "effective_cfg_path": cand_eff_cfg_path,
                "best_checkpoint_path": cand_out_dir / f"fold_{fid}_seed_{seed_c}" / "checkpoints" / "best_inner_val.pt",
            }

        if fold_budget_hit or len(candidate_table) < len(candidate_paths):
            partial_folds.append(fid)
            deferred_folds.extend(target_folds[idx_f + 1 :])
            budget_stopped = True
            break

        # 3. Lock fold-k winner strictly from fold-k development metrics BEFORE touching outer_test_k
        ranked = sorted(candidate_table, key=_nested_candidate_sort_key, reverse=True)
        winner = dict(ranked[0])
        win_idx = int(winner["candidate_index"])
        win_art = cand_artifacts[win_idx]
        win_cfg = win_art["cfg"]
        win_eff_cfg_path: Path = win_art["effective_cfg_path"]
        win_ckpt_path: Path = win_art["best_checkpoint_path"]

        selection_lock_payload = sanitize_json_value(
            {
                "schema_version": SUITE_SCHEMA_VERSION,
                "fold_id": int(fid),
                "selection_criterion": "lexicographic(+calibration_ap, +inner_val_ap, -inner_val_best_loss)",
                "disjointness_proof": disjoint_proof,
                "outer_test_accessed_during_selection": False,
                "n_candidates_screened": len(candidate_table),
                "selected_candidate": winner,
                "candidate_ranking_table": ranked,
                "locked_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        lock_path = fold_nested_dir / "fold_selection_lock.json"
        write_verified_json_artifact(lock_path, selection_lock_payload)

        # 4. Single-shot outer_test_k inference & 3-method evaluation for the locked winner ONLY
        sel_outer_dir = fold_nested_dir / "selected_outer_eval"
        sel_pred_dir = sel_outer_dir / "predictions"
        sel_dur_dir = None if dur_fold_nested is None else (dur_fold_nested / "selected_outer_eval")
        sel_dur_pred = None if sel_dur_dir is None else (sel_dur_dir / "predictions")
        sel_dur_eval = None if sel_dur_dir is None else (sel_dur_dir / "evaluation")

        win_ds = win_cfg["dataset"]
        win_repro = win_cfg["reproducibility"]
        win_inf = win_cfg["inference"]
        win_seed = int(win_repro.get("train_seed", 42))
        win_cublas = str(win_repro.get("cublas_workspace_config", ":4096:8"))
        win_sph_mode = str(win_inf.get("sph_mode", "countdown"))
        win_proto = str(win_ds.get("protocol_id", "A1")).upper()
        win_patient = str(win_ds.get("patient_id", "chb01"))
        win_branch = str(win_cfg.get("branch", "branch_a"))
        win_model_id = str(win_cfg["model"].get("model_id", ""))
        win_exp_id = str(win_cfg.get("experiment_id", winner["candidate_slug"]))

        rem_inf = _remaining_budget_s(t0=t0, max_runtime_seconds=args.max_runtime_seconds)
        inf_out = _execute_inference_stage(
            in_process=bool(getattr(args, "in_process", False)),
            shared_record_cache=shared_record_cache,
            stage_label=f"nested outer infer fold {fid}",
            effective_cfg_path=win_eff_cfg_path,
            checkpoint_path=win_ckpt_path,
            fid=fid,
            seed=win_seed,
            cublas_config=win_cublas,
            roles=("inner_validation", "calibration", "outer_test"),
            cache_root=cache_root,
            pred_dir=sel_pred_dir,
            durable_pred_dir=sel_dur_pred,
            sync_every_n_records=int(args.sync_every_n_records),
            remaining_s=rem_inf,
            deadline_safety_margin_s=float(args.deadline_safety_margin_s),
            device=str(args.device),
            resume=bool(args.resume),
            strict_env=bool(args.strict_env),
            preload_records_to_ram=bool(getattr(args, "preload_records_to_ram", True)),
            filter_family=getattr(args, "filter_family", None),
            filter_causality=getattr(args, "filter_causality", None),
        )
        inf_status = (
            "COMPLETE"
            if inf_out.get("reused_completed_predictions")
            else str(inf_out.get("status", "COMPLETE"))
        )
        if inf_status in ("PARTIAL_BUDGET_STOP", "PARTIAL_INTERRUPTED"):
            partial_folds.append(fid)
            deferred_folds.extend(target_folds[idx_f + 1 :])
            budget_stopped = True
            break

        eval_man = _execute_evaluation_stage(
            in_process=bool(getattr(args, "in_process", False)),
            stage_label=f"nested outer eval fold {fid}",
            eval_config_path=eval_cfg_path,
            pred_dir=sel_pred_dir,
            fid=fid,
            fold_dir=sel_outer_dir,
            split_manifest=split_manifest,
            records_json=records_json,
            events_csv=events_csv,
            protocol_id=win_proto,
            eval_methods=eval_methods,
            sph_mode=win_sph_mode,
            patient_id=win_patient,
            branch=win_branch,
            model_id=win_model_id,
            experiment_id=win_exp_id,
            durable_eval_dir=sel_dur_eval,
            resume=bool(args.resume),
        )
        if dur_fold_nested is not None:
            _sync_verified_file_pair(lock_path, dur_fold_nested / lock_path.name)

        completed_folds.append(fid)
        selected_fold_eval_dirs.append(sel_outer_dir)
        per_fold_nested_records.append(
            {
                "fold_id": int(fid),
                "status": str(eval_man.get("status", "COMPLETE")),
                "disjointness_proof": disjoint_proof,
                "selected_candidate": winner,
                "candidate_ranking_table": ranked,
                "selected_outer_eval_dir": str(sel_outer_dir),
                "selection_lock_path": str(lock_path),
            }
        )

    # 5. Nested out-of-fold pooling across completed outer folds (allowing heterogeneous per-fold selection!)
    all_canonical_folds_done = (
        len(completed_folds) == reader.n_folds and set(completed_folds) == set(range(reader.n_folds))
    )
    pooled_summary_path: Path | None = None
    pooled_payload: dict[str, Any] | None = None
    if selected_fold_eval_dirs:
        pooled_dir = output_dir / "pooled_evaluation"
        pooled_dir.mkdir(parents=True, exist_ok=True)
        pooled_by_method: dict[str, Any] = {}
        for m in eval_methods:
            pooled_by_method[f"{m}_pooled"] = validate_and_aggregate_fold_directories(
                selected_fold_eval_dirs,
                split_reader=reader,
                method=m,
                allow_partial=not all_canonical_folds_done,
                require_full_patient=all_canonical_folds_done,
                compute_pooled_oof_ranking=True,
                allow_heterogeneous_nested_fold_configs=True,
            )
        pooled_payload = sanitize_json_value(
            {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "mode": "fold_local_nested_pooled_aggregation",
                "heterogeneous_nested_fold_configs": True,
                "methods": list(eval_methods),
                "full_patient_complete": all_canonical_folds_done,
                "total_protocol_folds": reader.n_folds,
                "completed_folds": completed_folds,
                "selected_model_per_fold": {
                    str(r["fold_id"]): r["selected_candidate"]["model_id"]
                    for r in per_fold_nested_records
                },
                "source_eval_dirs": [str(d) for d in selected_fold_eval_dirs],
                **pooled_by_method,
            }
        )
        pooled_summary_path = pooled_dir / "nested_pooled_evaluation_summary.json"
        write_verified_json_artifact(pooled_summary_path, pooled_payload)

    suite_status = "PARTIAL_BUDGET_STOP" if budget_stopped else "COMPLETE"
    nested_summary = sanitize_json_value(
        {
            "schema_version": SUITE_SCHEMA_VERSION,
            "mode": "fold-local-nested",
            "status": suite_status,
            "completed": (suite_status == "COMPLETE" and len(completed_folds) == len(target_folds)),
            "full_patient_complete": all_canonical_folds_done,
            "outer_test_accessed_during_model_selection": False,
            "candidate_configs": [str(p) for p in candidate_paths],
            "eval_methods": list(eval_methods),
            "target_folds": target_folds,
            "completed_folds": completed_folds,
            "partial_folds": partial_folds,
            "deferred_folds": deferred_folds,
            "total_protocol_folds": reader.n_folds,
            "wall_seconds": round(time.monotonic() - t0, 4),
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "nested_pooled_evaluation_summary_path": (
                str(pooled_summary_path) if pooled_summary_path is not None else None
            ),
            "nested_pooled_evaluation_summary": pooled_payload,
            "folds": per_fold_nested_records,
        }
    )
    nested_summary_path = output_dir / "nested_suite_summary.json"
    write_verified_json_artifact(nested_summary_path, nested_summary)
    if durable_root is not None:
        if pooled_summary_path is not None:
            _sync_verified_file_pair(
                pooled_summary_path,
                durable_root / "pooled_evaluation" / pooled_summary_path.name,
            )
        _sync_verified_file_pair(nested_summary_path, durable_root / nested_summary_path.name)
    return nested_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 05 Zero-Leakage Development Screen & Locked Multi-Fold Suite Orchestrator"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["dev-screen", "locked-experiment", "fold-local-nested"],
        help="Execution mode: 'dev-screen' (zero outer_test access), 'locked-experiment', or 'fold-local-nested'.",
    )
    parser.add_argument(
        "--candidate-configs",
        type=Path,
        nargs="+",
        default=None,
        help="Candidate experiment YAML paths for --mode fold-local-nested (screened strictly per outer fold).",
    )
    parser.add_argument(
        "--config",
        "--train-config",
        dest="config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase05_1_cnn_tcn_temporal_only_a1.yaml",
        help="Experiment YAML configuration path.",
    )
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase04_evaluation.yaml",
        help="Locked Phase 04 clinical evaluation YAML path.",
    )
    parser.add_argument("--experiment-id", type=str, default=None, help="Override experiment_id.")
    parser.add_argument("--patient-id", type=str, default=None, help="Override/assert dataset.patient_id.")
    parser.add_argument("--branch", type=str, default=None, help="Override/assert branch.")
    parser.add_argument("--model-id", type=str, default=None, help="Override/assert model.model_id.")
    parser.add_argument("--seed", type=int, default=None, help="Override train_seed/master_seed.")
    parser.add_argument("--split-seed", type=int, default=None, help="Override split_seed.")
    parser.add_argument(
        "--folds",
        type=str,
        default="all",
        help="Target folds: 'all' (resolves 0..6 for A0 / 0..4 for A1) or comma-separated IDs (e.g. '0,1').",
    )
    parser.add_argument(
        "--roles",
        type=str,
        default=None,
        help="Dev-screen roles override (default: 'inner_validation,calibration'; outer_test is strictly forbidden).",
    )
    parser.add_argument(
        "--eval-methods",
        "--methods",
        dest="eval_methods",
        type=str,
        default="apt,ltt,ltt_heuristic",
        help="Comma-separated evaluation methods for locked-experiment (default: 'apt,ltt,ltt_heuristic').",
    )
    parser.add_argument("--cache-root", type=Path, default=None, help="Override 4-layer cache root.")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Override split manifest JSON.")
    parser.add_argument("--records-json", type=Path, default=None, help="Override records JSON.")
    parser.add_argument("--events-csv", type=Path, default=None, help="Override seizure events CSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Local experiment output root.")
    parser.add_argument(
        "--durable-sync-dir",
        type=Path,
        default=None,
        help="Optional durable filesystem/Drive root for per-fold and pooled summary sync.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Override inner_val batch size.")
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=["fp32", "amp_fp16", "amp_bf16"],
        help="Override precision mode.",
    )
    parser.add_argument(
        "--sph-mode",
        type=str,
        default=None,
        choices=["exclude", "countdown", "plateau"],
        help="Override training SPH supervision mode.",
    )
    parser.add_argument(
        "--imbalance-policy",
        type=str,
        default=None,
        choices=["epoch_resampled_2to1", "static_v17_2to1", "full_unbalanced"],
        help="Override fit_train class-imbalance policy.",
    )
    parser.add_argument("--augmentation", type=str, default=None, help="Override augmentation version.")
    parser.add_argument(
        "--loss-name",
        type=str,
        default=None,
        choices=["AsymmetricFocalHuberLoss", "SOPFocusedPairwiseRankHuberLoss", "BinaryFocalWithLogitsLoss"],
        help="Override training loss function.",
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
    parser.add_argument("--temporal-array-name", type=str, default=None, help="Override temporal array name.")
    parser.add_argument("--temporal-layer-rel", type=str, default=None, help="Override relative temporal cache path.")
    parser.add_argument("--use-entropy", dest="use_entropy", action="store_true", default=None)
    parser.add_argument("--no-use-entropy", dest="use_entropy", action="store_false")
    parser.add_argument("--optimizer-name", type=str, default=None, choices=["adam", "adamw"])
    parser.add_argument("--lr-init", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--temporal-sfreq-hz", type=float, default=None)
    parser.add_argument(
        "--broadband-decimate-128hz",
        dest="broadband_decimate_128hz",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--no-broadband-decimate-128hz",
        dest="broadband_decimate_128hz",
        action="store_false",
    )
    parser.add_argument("--loss-rank-weight", type=float, default=None)
    parser.add_argument("--loss-early-warning-boost", type=float, default=None)
    parser.add_argument(
        "--entropy-fusion-mode",
        type=str,
        default=None,
        choices=["concat", "layernorm_gated_residual"],
    )
    parser.add_argument("--entropy-iqr-clip", type=float, default=None)
    parser.add_argument("--stem-stride", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--persistent-workers", dest="persistent_workers", action="store_true", default=None)
    parser.add_argument("--no-persistent-workers", dest="persistent_workers", action="store_false")
    parser.add_argument("--sync-every-n-epochs", type=int, default=5)
    parser.add_argument("--sync-every-n-records", type=int, default=8)
    parser.add_argument("--max-runtime-seconds", type=float, default=None)
    parser.add_argument("--deadline-safety-margin-s", type=float, default=45.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--strict-env", dest="strict_env", action="store_true", default=True)
    parser.add_argument("--no-strict-env", dest="strict_env", action="store_false")
    parser.add_argument(
        "--preload-to-ram",
        dest="preload_records_to_ram",
        action="store_true",
        default=True,
        help="Preload fold shard .npy arrays into bounded RAM cache (default: enabled).",
    )
    parser.add_argument(
        "--no-preload-to-ram",
        dest="preload_records_to_ram",
        action="store_false",
        help="Disable RAM preloading and use read-only memmap pool.",
    )
    parser.add_argument(
        "--step-telemetry",
        dest="step_telemetry",
        action="store_true",
        default=False,
        help="Enable per-step JSONL telemetry during multi-fold suite runs (default: disabled).",
    )
    parser.add_argument(
        "--no-step-telemetry",
        dest="step_telemetry",
        action="store_false",
        help="Disable per-step JSONL telemetry (default in multi-fold suite runs).",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        default=False,
        help="Execute folds in a single warm Python/PyTorch process sharing one SharedRecordTensorCache.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    t0 = time.monotonic()

    if args.mode == "dev-screen" and args.roles is not None:
        assert_dev_screen_roles_safe([r.strip() for r in str(args.roles).split(",") if r.strip()])

    overrides: dict[str, Any] = {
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
        "persistent_workers": args.persistent_workers,
        "sync_every_n_epochs": args.sync_every_n_epochs,
        "keep_remote_generations": 2,
        "deadline_safety_margin_s": args.deadline_safety_margin_s,
    }
    base_cfg_source = (
        args.candidate_configs[0]
        if (args.mode == "fold-local-nested" and args.candidate_configs)
        else args.config
    )
    cfg = ExperimentConfigResolver.resolve_experiment_config(
        _resolve_path(base_cfg_source, base=REPO_ROOT),
        overrides=overrides,
        repo_root=REPO_ROOT,
        validate_manifests_on_disk=True,
    )
    cfg = _apply_phase05_1_cfg_overrides(cfg, args)

    paths_cfg = cfg["paths"]
    ds_cfg = cfg["dataset"]
    cache_root = _resolve_path(paths_cfg.get("cache_dir", "cache"), base=REPO_ROOT)
    split_manifest = _resolve_path(paths_cfg["split_manifest"], base=REPO_ROOT)
    records_json = _resolve_path(paths_cfg["records_json"], base=REPO_ROOT)
    events_csv = _resolve_path(paths_cfg["events_csv"], base=REPO_ROOT)
    exp_id = str(cfg.get("experiment_id", "phase05_experiment"))

    default_subdir = (
        "dev_screen"
        if args.mode == "dev-screen"
        else ("fold_local_nested" if args.mode == "fold-local-nested" else "locked_experiments")
    )
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else _resolve_path(paths_cfg.get("artifacts_dir", "artifacts/phase05"), base=REPO_ROOT)
        / default_subdir
        / exp_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_cfg_name = (
        "effective_dev_screen_config.yaml"
        if args.mode == "dev-screen"
        else "effective_experiment_config.yaml"
    )
    effective_cfg_path = ExperimentConfigResolver.write_effective_config_yaml(
        cfg,
        output_dir / effective_cfg_name,
    )

    reader = CanonicalSplitReader(
        split_manifest_path=split_manifest,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
        window_s=float(ds_cfg.get("window_s", 10.0)),
        step_s=float(ds_cfg.get("step_s", 5.0)),
        label_smooth=float(ds_cfg.get("label_smooth", 0.03)),
    )
    target_folds = _parse_folds_arg(args.folds, total_protocol_folds=reader.n_folds)
    durable_root = args.durable_sync_dir.resolve() if args.durable_sync_dir is not None else None
    shared_record_cache: SharedRecordTensorCache | None = (
        SharedRecordTensorCache()
        if (bool(args.in_process) and bool(args.preload_records_to_ram))
        else None
    )

    if args.mode == "dev-screen":
        result = _run_dev_screen_mode(
            args=args,
            cfg=cfg,
            effective_cfg_path=effective_cfg_path,
            output_dir=output_dir,
            durable_root=durable_root,
            reader=reader,
            target_folds=target_folds,
            cache_root=cache_root,
            events_csv=events_csv,
            t0=t0,
            shared_record_cache=shared_record_cache,
        )
    elif args.mode == "fold-local-nested":
        if not args.candidate_configs:
            parser.error("--mode fold-local-nested requires --candidate-configs with >= 2 YAML configs.")
        result = _run_fold_local_nested_mode(
            args=args,
            candidate_paths=list(args.candidate_configs),
            base_overrides=overrides,
            output_dir=output_dir,
            durable_root=durable_root,
            reader=reader,
            target_folds=target_folds,
            cache_root=cache_root,
            split_manifest=split_manifest,
            records_json=records_json,
            events_csv=events_csv,
            t0=t0,
            shared_record_cache=shared_record_cache,
        )
    else:
        result = _run_locked_experiment_mode(
            args=args,
            cfg=cfg,
            effective_cfg_path=effective_cfg_path,
            output_dir=output_dir,
            durable_root=durable_root,
            reader=reader,
            target_folds=target_folds,
            cache_root=cache_root,
            split_manifest=split_manifest,
            records_json=records_json,
            events_csv=events_csv,
            t0=t0,
            shared_record_cache=shared_record_cache,
        )

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
