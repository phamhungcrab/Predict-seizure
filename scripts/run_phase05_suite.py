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
from dataclasses import replace
from datetime import datetime, timezone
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


def _run_subprocess_json(cmd: list[str], *, cwd: Path, stage_label: str) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{stage_label} failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\n"
            f"STDERR:\n{proc.stderr[-2000:]}"
        )
    out = proc.stdout.strip()
    if not out:
        return {}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        # Handle occasional leading log lines before final JSON object.
        start = out.find("{")
        if start >= 0:
            return json.loads(out[start:])
        raise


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
) -> list[str]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_deterministic.py"),
        "--seed",
        str(seed),
        "--cublas-config",
        str(cublas_config),
        "--",
        str(REPO_ROOT / "scripts" / "run_training.py"),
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
    ]
    if durable_fold_dir is not None:
        cmd.extend(["--durable-sync-dir", str(durable_fold_dir)])
    if remaining_s is not None:
        cmd.extend(["--max-runtime-seconds", str(max(0.1, round(remaining_s, 3)))])
    if resume:
        cmd.append("--resume")
    if not strict_env:
        cmd.append("--no-strict-env")
    return cmd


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
) -> list[str]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_deterministic.py"),
        "--seed",
        str(seed),
        "--cublas-config",
        str(cublas_config),
        "--",
        str(REPO_ROOT / "scripts" / "run_inference.py"),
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
    ]
    if durable_pred_dir is not None:
        cmd.extend(["--durable-sync-dir", str(durable_pred_dir)])
    if remaining_s is not None:
        cmd.extend(["--max-runtime-seconds", str(max(0.1, round(remaining_s, 3)))])
    cmd.append("--resume" if resume else "--no-resume")
    if strict_env:
        cmd.append("--strict-env")
    return cmd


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
    md_out = fold_dir / "evaluation" / "summary_tables.md"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_evaluation.py"),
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
        cmd.extend(["--durable-sync-dir", str(durable_eval_dir)])
    cmd.append("--resume" if resume else "--no-resume")
    return cmd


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
        train_cmd = _build_training_cmd(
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
        )
        _run_subprocess_json(train_cmd, cwd=REPO_ROOT, stage_label=f"dev-screen train fold {fid}")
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
        infer_cmd = _build_inference_cmd(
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
        )
        inf_out = _run_subprocess_json(infer_cmd, cwd=REPO_ROOT, stage_label=f"dev-screen infer fold {fid}")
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
        train_cmd = _build_training_cmd(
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
        )
        _run_subprocess_json(train_cmd, cwd=REPO_ROOT, stage_label=f"locked train fold {fid}")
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
        infer_cmd = _build_inference_cmd(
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
        )
        inf_out = _run_subprocess_json(infer_cmd, cwd=REPO_ROOT, stage_label=f"locked inference fold {fid}")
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
        eval_cmd = _build_eval_cmd(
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
        eval_man = _run_subprocess_json(eval_cmd, cwd=REPO_ROOT, stage_label=f"locked evaluation fold {fid}")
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 05 Zero-Leakage Development Screen & Locked Multi-Fold Suite Orchestrator"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["dev-screen", "locked-experiment"],
        help="Execution mode: 'dev-screen' (zero outer_test access) or 'locked-experiment' (full multi-fold suite).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase05_cnn_bilstm_a1.yaml",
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
        choices=["multiband_128hz", "raw_256hz", "multiband_256hz"],
        help="Override temporal input representation mode (R1/R2/R3).",
    )
    parser.add_argument("--temporal-array-name", type=str, default=None, help="Override temporal array name.")
    parser.add_argument("--temporal-layer-rel", type=str, default=None, help="Override relative temporal cache path.")
    parser.add_argument("--use-entropy", dest="use_entropy", action="store_true", default=None)
    parser.add_argument("--no-use-entropy", dest="use_entropy", action="store_false")
    parser.add_argument("--optimizer-name", type=str, default=None, choices=["adam", "adamw"])
    parser.add_argument("--lr-init", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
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
        "num_workers": args.num_workers,
        "persistent_workers": args.persistent_workers,
        "sync_every_n_epochs": args.sync_every_n_epochs,
        "keep_remote_generations": 2,
        "deadline_safety_margin_s": args.deadline_safety_margin_s,
    }
    cfg = ExperimentConfigResolver.resolve_experiment_config(
        _resolve_path(args.config, base=REPO_ROOT),
        overrides=overrides,
        repo_root=REPO_ROOT,
        validate_manifests_on_disk=True,
    )

    paths_cfg = cfg["paths"]
    ds_cfg = cfg["dataset"]
    cache_root = _resolve_path(paths_cfg.get("cache_dir", "cache"), base=REPO_ROOT)
    split_manifest = _resolve_path(paths_cfg["split_manifest"], base=REPO_ROOT)
    records_json = _resolve_path(paths_cfg["records_json"], base=REPO_ROOT)
    events_csv = _resolve_path(paths_cfg["events_csv"], base=REPO_ROOT)
    exp_id = str(cfg.get("experiment_id", "phase05_experiment"))

    default_subdir = "dev_screen" if args.mode == "dev-screen" else "locked_experiments"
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
        )

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
