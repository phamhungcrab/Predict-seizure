#!/usr/bin/env python3
"""Live Google Colab CPU + Google Drive v3 Evaluation & Statistical Stress Suite (Phase 04 Stages 1–5).

Executes on a clean published GitHub commit checkout (`worktree_dirty == False`) on a CPU-only
Google Colab runtime (`torch.cuda.is_available() == False` — zero GPU quota burn!):
  - Stage 1: Synthetic & Notebook Contract Pytest Suite (`test_phase04_evaluation_synthetic.py` +
    `test_phase04_notebook.py`) on Colab CPU.
  - Stage 2 (`P04.01`): Live Google Drive v3 prediction & checkpoint forensics across both
    `phase03_1_durable_verify_fold0_seed42` and `phase03_cnn_bilstm_fold0_seed42` (`15,570` 23-col
    Fold-0 rows) + 6/6 negative `OuterTestLeakageError` tests on real `chb01` `outer_test` windows.
  - Stage 3: Development-only calibration comparison (`raw_urgency`, `monotonic_platt`,
    `temperature_scaling` fit on `inner_validation=3,363` and evaluated strictly on
    `calibration=6,401` — zero `outer_test` access!).
  - Stage 4: Monte Carlo LTT statistical stress suite (`n_trials=2000, n_samples=1000, alpha=0.05,
    delta=0.10, seed=42`) for BOTH `exact_binomial_tail` and `hoeffding_bentkus` across all 6
    statistical dependence regimes.
  - Stage 5: Locked Fold-0 pilot clinical evaluation (`configs/phase04_evaluation.yaml`), legacy
    `pipeline_3e_v17` audit diff, development-only `contiguous_block` vs `window_naive_iid`
    dependence diagnostics, two-phase verified Google Drive v3 upload (`evaluation_manifest.json`
    committed LAST), and live `nbclient` cold + warm-resume execution of `colab/05_evaluate.ipynb`.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Mapping, Sequence

_EARLY_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_EARLY_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_EARLY_REPO_ROOT))

# Read & immediately unlink ephemeral RAM-disk (/dev/shm) Drive OAuth payload on line 1
_EPHEM_SHM = Path("/dev/shm/eeg_ephem_p04.b64")
if _EPHEM_SHM.is_file():
    _EPHEMERAL_B64 = _EPHEM_SHM.read_text(encoding="ascii").strip()
    _EPHEM_SHM.unlink(missing_ok=True)
else:
    _EPHEMERAL_B64 = ""

import nbformat
from nbclient import NotebookClient
import numpy as np
import psutil
import torch
import yaml

from src.data.manifest import read_seizure_events_csv
from src.data.schema import LabelClass, SplitRole
from src.evaluation.apt import AdaptivePercentileThresholdSelector
from src.evaluation.calibration import (
    EXCLUDED_LABEL_CLASSES,
    IdentityCalibrator,
    MonotonicPlattCalibrator,
    TemperatureScalingCalibrator,
    build_calibrator,
    compute_binary_calibration_metrics,
)
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import (
    LTTConfig,
    LearnThenTestThresholdSelector,
    run_ltt_statistical_stress_suite,
)
from src.evaluation.validator import (
    OuterTestLeakageError,
    PredictionBundle,
    PredictionBundleValidator,
    PredictionRow,
    PredictionValidationError,
    _load_rows_from_npz,
    assert_no_outer_test_leakage,
    sanitize_json_value,
    sha256_file,
    write_verified_json_artifact,
)
from src.preprocessing.drive_sync import DriveApiV3Backend, assert_zero_secrets_in_payload
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.split_reader import CanonicalSplitFold, CanonicalSplitReader
from scripts.run_evaluation import _build_eval_config_from_yaml

REPO_ROOT = _EARLY_REPO_ROOT
WINDOWS_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))")


class _EphemeralColabDriveApiV3Backend(DriveApiV3Backend):
    """In-memory Google Drive v3 `drive.file` backend initialized from ephemeral RAM-only token."""

    def __init__(self, b64_payload: str, project_root_name: str = "EEG_Research") -> None:
        if not b64_payload:
            raise RuntimeError("Missing in-memory ephemeral Drive v3 authorization payload.")
        self._ephem_payload = json.loads(base64.b64decode(b64_payload.encode("ascii")).decode("utf-8"))
        super().__init__(project_root_name=project_root_name)

    def _build_verified_drive_service(self) -> Any:
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        creds = Credentials(
            token=str(self._ephem_payload["access_token"]),
            quota_project_id=(
                str(self._ephem_payload["quota_project"])
                if self._ephem_payload.get("quota_project")
                else None
            ),
        )
        self._verified_creds = creds
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    def clear_ephemeral_secret(self) -> None:
        self._ephem_payload.clear()
        self._verified_creds = None


def _collect_cpu_environment_and_git_provenance(
    *,
    expected_commit_sha: str | None,
    allow_gpu: bool,
) -> dict[str, Any]:
    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    git_branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    git_status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
    ).strip()
    worktree_dirty = len(git_status) > 0
    if worktree_dirty:
        raise RuntimeError(f"Refusing dirty git worktree on Colab VM:\n{git_status}")
    if expected_commit_sha and not git_head.lower().startswith(expected_commit_sha.lower()):
        raise RuntimeError(f"Git HEAD mismatch: actual={git_head} != expected={expected_commit_sha}")

    cuda_avail = bool(torch.cuda.is_available())
    if cuda_avail and not allow_gpu:
        raise RuntimeError(
            "Phase 04 Colab suite MUST run on a CPU-only Colab runtime (--accelerator=none); CUDA detected!"
        )

    cpu_model = platform.processor() or "unknown"
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    vm = psutil.virtual_memory()
    du = shutil.disk_usage(Path("/content") if Path("/content").is_dir() else REPO_ROOT)
    pkgs = {}
    for pkg in ("torch", "numpy", "scipy", "scikit-learn", "matplotlib", "PyYAML", "pytest", "nbclient"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkgs[pkg] = "not_installed"

    return {
        "git_commit_sha": git_head,
        "expected_commit_sha_verified": (
            True if expected_commit_sha else None
        ),
        "git_branch": git_branch,
        "worktree_dirty": worktree_dirty,
        "os_platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_model": cpu_model,
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cuda_available": cuda_avail,
        "accelerator_mode": "CPU_ONLY" if not cuda_avail else "GPU",
        "ram_total_gib": round(vm.total / (1024**3), 3),
        "ram_available_gib": round(vm.available / (1024**3), 3),
        "disk_free_gib": round(du.free / (1024**3), 3),
        "package_versions": pkgs,
    }


def _run_stage1_colab_cpu_pytest() -> dict[str, Any]:
    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_phase04_evaluation_synthetic.py",
        "tests/test_phase04_notebook.py",
        "-v",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    elapsed = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Stage 1 pytest failed on Colab CPU (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )

    passed_tests: list[str] = []
    for line in proc.stdout.splitlines():
        if " PASSED " in line or line.rstrip().endswith(" PASSED"):
            passed_tests.append(line.split(" PASSED")[0].strip())

    m = re.search(r"(\d+)\s+passed", proc.stdout)
    n_passed = int(m.group(1)) if m else len(passed_tests)
    if n_passed < 20:
        raise RuntimeError(f"Expected >= 20 passed tests in Stage 1, got {n_passed}:\n{proc.stdout}")

    return {
        "status": "PASS",
        "return_code": proc.returncode,
        "n_passed": n_passed,
        "wall_seconds": elapsed,
        "passed_tests": passed_tests,
    }


def _sanitize_drive_inventory(inv: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Strip opaque Google Drive `id` fields, keeping only file sizes, MD5s, and timestamps."""
    out: dict[str, dict[str, Any]] = {}
    for fname, meta in sorted(inv.items()):
        out[str(fname)] = {
            "byte_size": int(meta.get("size", -1)),
            "md5": str(meta.get("md5Checksum", "")),
            "modified_time": str(meta.get("modifiedTime", "")),
        }
    return out


def _download_and_validate_drive_bundle(
    drive_v3: DriveApiV3Backend,
    *,
    bundle_key: str,
    remote_pred_dir: str,
    remote_ckpt_dir: str,
    remote_exp_root: str | None,
    local_stage_root: Path,
    split_fold: CanonicalSplitFold,
) -> tuple[PredictionBundle, Path, dict[str, Any]]:
    stage_dir = local_stage_root / bundle_key
    pred_local_dir = stage_dir / "predictions"
    ckpt_local_dir = stage_dir / "checkpoints"
    pred_local_dir.mkdir(parents=True, exist_ok=True)
    ckpt_local_dir.mkdir(parents=True, exist_ok=True)

    pred_inv = drive_v3.list_folder_inventory(remote_pred_dir)
    ckpt_inv = drive_v3.list_folder_inventory(remote_ckpt_dir)

    for req_pred_file in (
        "predictions_manifest.sha256.json",
        "predictions.csv",
        "predictions.jsonl",
        "predictions.npz",
    ):
        if req_pred_file not in pred_inv:
            raise FileNotFoundError(
                f"Remote Drive folder 'gdrive://EEG_Research/{remote_pred_dir}' missing '{req_pred_file}'."
            )
        drive_v3.download_and_verify_file(
            f"{remote_pred_dir}/{req_pred_file}",
            pred_local_dir / req_pred_file,
        )
    if "inference_status.json" in pred_inv:
        drive_v3.download_and_verify_file(
            f"{remote_pred_dir}/inference_status.json",
            pred_local_dir / "inference_status.json",
        )

    ckpt_manifests_loaded: dict[str, Any] = {}
    for ckpt_meta_file in ("best_manifest.json", "latest_manifest.json", "best_inner_val.pt.sha256.json"):
        if ckpt_meta_file in ckpt_inv:
            dst_m = ckpt_local_dir / ckpt_meta_file
            drive_v3.download_and_verify_file(f"{remote_ckpt_dir}/{ckpt_meta_file}", dst_m)
            ckpt_manifests_loaded[ckpt_meta_file] = json.loads(dst_m.read_text(encoding="utf-8"))

    training_summary_loaded: dict[str, Any] | None = None
    if remote_exp_root:
        exp_inv = drive_v3.list_folder_inventory(remote_exp_root)
        if "training_summary.json" in exp_inv:
            ts_dst = stage_dir / "training_summary.json"
            drive_v3.download_and_verify_file(f"{remote_exp_root}/training_summary.json", ts_dst)
            training_summary_loaded = json.loads(ts_dst.read_text(encoding="utf-8"))

    pred_manifest = json.loads(
        (pred_local_dir / "predictions_manifest.sha256.json").read_text(encoding="utf-8")
    )
    art_id = pred_manifest.get("artifact_identity")
    detected_sph_mode = (
        str(art_id.get("sph_mode", "countdown"))
        if isinstance(art_id, Mapping) and art_id.get("sph_mode")
        else str(pred_manifest.get("sph_mode", "countdown"))
    )

    strict_directory_validation_passed = True
    manifest_schema_forensic_note: str | None = None
    try:
        bundle = PredictionBundleValidator.validate_directory(
            pred_local_dir,
            split_fold=split_fold,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode=detected_sph_mode,
            verify_checksums=True,
            strict=True,
        )
    except PredictionValidationError as exc:
        is_legacy_v1_manifest = (
            pred_manifest.get("completed") is None and pred_manifest.get("status") is None
        )
        if not is_legacy_v1_manifest:
            raise
        strict_directory_validation_passed = False
        manifest_schema_forensic_note = (
            f"Legacy Phase 03 v1.0.0 manifest caught by strict directory gate ({exc}); "
            "verified all 3 file SHA-256 checksums + strict 15,570-row CanonicalSplitFold reconciliation via validate_rows(strict=True)."
        )
        files_meta = pred_manifest.get("files")
        if not isinstance(files_meta, Mapping):
            raise
        for fname in ("predictions.csv", "predictions.jsonl", "predictions.npz"):
            fmeta = files_meta[fname]
            fpath = pred_local_dir / fname
            if int(fpath.stat().st_size) != int(fmeta["byte_size"]) or sha256_file(fpath).lower() != str(fmeta["sha256"]).lower():
                raise PredictionValidationError(f"Checksum mismatch on legacy bundle '{bundle_key}' file '{fname}'.")
        raw_rows = _load_rows_from_npz(pred_local_dir / "predictions.npz")
        if pred_manifest.get("n_rows_total") is not None and len(raw_rows) != int(pred_manifest["n_rows_total"]):
            raise PredictionValidationError(f"Row count mismatch on legacy bundle '{bundle_key}'.")
        bundle = PredictionBundleValidator.validate_rows(
            raw_rows,
            split_fold=split_fold,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode=detected_sph_mode,
            manifest=pred_manifest,
            source_dir=str(pred_local_dir),
            strict=True,
        )

    role_class_breakdown: dict[str, dict[str, int]] = {}
    for role in ("inner_validation", "calibration", "outer_test"):
        r_rows = bundle.role_rows(role)
        cnt = Counter(r.label_class for r in r_rows)
        role_class_breakdown[role] = {
            "n_rows": len(r_rows),
            "label_classes": dict(sorted(cnt.items())),
            "n_records": len({r.record_id for r in r_rows}),
        }

    best_man = ckpt_manifests_loaded.get("best_manifest.json", {})
    latest_man = ckpt_manifests_loaded.get("latest_manifest.json", {})
    forensics = {
        "bundle_key": bundle_key,
        "logical_predictions_uri": f"gdrive://EEG_Research/{remote_pred_dir}",
        "logical_checkpoints_uri": f"gdrive://EEG_Research/{remote_ckpt_dir}",
        "remote_predictions_inventory": _sanitize_drive_inventory(pred_inv),
        "remote_checkpoints_inventory": _sanitize_drive_inventory(ckpt_inv),
        "strict_v1_1_directory_gate_passed": strict_directory_validation_passed,
        "manifest_schema_version": pred_manifest.get("schema_version"),
        "manifest_schema_forensic_note": manifest_schema_forensic_note,
        "validation_status": bundle.status,
        "detected_sph_mode": detected_sph_mode,
        "patient_id": bundle.patient_id,
        "fold_id": bundle.fold_id,
        "protocol_id": split_fold.protocol_id,
        "experiment_id": bundle.experiment_id,
        "branch": bundle.branch,
        "model_id": bundle.model_id,
        "seed": bundle.seed,
        "n_rows_total": len(bundle.rows),
        "role_breakdown": role_class_breakdown,
        "dataset_fingerprint": bundle.dataset_fingerprint,
        "split_fingerprint": bundle.split_fingerprint,
        "checkpoint_fingerprint": bundle.checkpoint_fingerprint,
        "prediction_bundle_fingerprint": bundle.prediction_bundle_fingerprint,
        "artifact_identity_9axis": art_id if isinstance(art_id, Mapping) else None,
        "prediction_files_verified": pred_manifest.get("files"),
        "checkpoint_provenance": {
            "best_manifest": best_man or None,
            "latest_manifest_epoch": latest_man.get("epoch") if isinstance(latest_man, Mapping) else None,
            "latest_manifest_global_step": (
                latest_man.get("global_step") if isinstance(latest_man, Mapping) else None
            ),
            "training_summary_status": (
                training_summary_loaded.get("status") if isinstance(training_summary_loaded, Mapping) else None
            ),
            "training_epochs_completed": (
                training_summary_loaded.get("epochs_completed")
                if isinstance(training_summary_loaded, Mapping)
                else (int(latest_man["epoch"]) + 1 if isinstance(latest_man, Mapping) and "epoch" in latest_man else None)
            ),
            "best_epoch": (
                training_summary_loaded.get("best_epoch")
                if isinstance(training_summary_loaded, Mapping)
                else best_man.get("epoch")
            ),
            "best_inner_val_loss": (
                training_summary_loaded.get("best_val_loss")
                if isinstance(training_summary_loaded, Mapping)
                else best_man.get("best_val_loss")
            ),
            "best_checkpoint_sha256": (
                training_summary_loaded.get("best_checkpoint_sha256")
                if isinstance(training_summary_loaded, Mapping)
                else best_man.get("payload_sha256")
            ),
        },
    }
    return bundle, pred_local_dir, forensics


def _run_stage2_negative_outer_test_leakage_tests(
    primary_bundle: PredictionBundle,
    eval_cfg: Phase04EvaluationConfig,
) -> dict[str, Any]:
    outer_rows = primary_bundle.role_rows(SplitRole.OUTER_TEST)
    calib_rows = primary_bundle.role_rows(SplitRole.CALIBRATION)
    raw_outer_scores = np.array([r.raw_prediction for r in outer_rows], dtype=np.float64)
    contaminated_rows = list(calib_rows) + [outer_rows[0]]
    contaminated_scores = np.array([r.raw_prediction for r in contaminated_rows], dtype=np.float64)

    attempts: list[tuple[str, Any]] = [
        ("IdentityCalibrator.fit(outer_test)", lambda: IdentityCalibrator().fit(outer_rows)),
        ("MonotonicPlattCalibrator.fit(outer_test)", lambda: MonotonicPlattCalibrator().fit(outer_rows)),
        (
            "TemperatureScalingCalibrator.fit(outer_test)",
            lambda: TemperatureScalingCalibrator().fit(outer_rows),
        ),
        (
            "AdaptivePercentileThresholdSelector.select(outer_test)",
            lambda: AdaptivePercentileThresholdSelector(eval_cfg.apt).select(
                outer_rows, scores=raw_outer_scores
            ),
        ),
        (
            "LearnThenTestThresholdSelector.select(outer_test)",
            lambda: LearnThenTestThresholdSelector(eval_cfg.ltt).select(
                outer_rows, scores=raw_outer_scores
            ),
        ),
        (
            "LearnThenTestThresholdSelector.select(calibration + 1 outer_test row)",
            lambda: LearnThenTestThresholdSelector(eval_cfg.ltt).select(
                contaminated_rows, scores=contaminated_scores
            ),
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, fn in attempts:
        blocked = False
        err_msg = ""
        try:
            fn()
        except OuterTestLeakageError as exc:
            blocked = True
            err_msg = str(exc)
        if not blocked:
            raise RuntimeError(f"Negative outer_test leakage guard FAILED to abort: {name}")
        results.append({"attempt": name, "aborted_with_OuterTestLeakageError": True, "message": err_msg})

    return {
        "status": "PASS",
        "n_outer_test_rows_probed": len(outer_rows),
        "n_attempts": len(results),
        "n_blocked_fail_closed": len(results),
        "attempts": results,
    }


def _extract_dev_binary_labels_and_logits(
    rows: Sequence[PredictionRow],
    *,
    sph_mode: str = "exclude",
    context: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(y_bin, logits, raw_preds)` strictly from non-outer_test development rows."""
    assert_no_outer_test_leakage(rows, context=context)
    y_l: list[int] = []
    z_l: list[float] = []
    p_l: list[float] = []
    for r in rows:
        if r.label_class in EXCLUDED_LABEL_CLASSES:
            continue
        if r.label_class == LabelClass.SPH.value and sph_mode == "exclude":
            continue
        is_pos = (
            r.label_class == LabelClass.PREICTAL.value
            or (r.label_class == LabelClass.SPH.value and sph_mode != "exclude")
        )
        y_l.append(1 if is_pos else 0)
        z_l.append(float(r.raw_logit))
        p_l.append(float(r.raw_prediction))
    return (
        np.asarray(y_l, dtype=np.int32),
        np.asarray(z_l, dtype=np.float64),
        np.asarray(p_l, dtype=np.float64),
    )


def _evaluate_dev_calibration_for_bundle(
    bundle: PredictionBundle,
    eval_cfg: Phase04EvaluationConfig,
) -> dict[str, Any]:
    """Fit all 3 calibrators on `inner_validation` and evaluate strictly on `calibration` (ZERO `outer_test` peek!)."""
    inner_rows = bundle.role_rows(SplitRole.INNER_VALIDATION)
    calib_rows = bundle.role_rows(SplitRole.CALIBRATION)
    assert_no_outer_test_leakage(inner_rows, context="stage3_inner_validation_fit")
    assert_no_outer_test_leakage(calib_rows, context="stage3_calibration_eval")

    y_cal, z_cal, p_raw_cal = _extract_dev_binary_labels_and_logits(
        calib_rows,
        sph_mode=eval_cfg.calibration_sph_mode,
        context="stage3_calibration_metrics",
    )
    order_idx = np.argsort(z_cal)

    methods_report: dict[str, Any] = {}
    for method in ("raw_urgency", "monotonic_platt", "temperature_scaling"):
        cal = build_calibrator(
            method,
            min_class_n=eval_cfg.calibration_min_class_n,
            min_calibrated_range=eval_cfg.calibration_min_range,
            t_min=eval_cfg.calibration_t_min,
            t_max=eval_cfg.calibration_t_max,
        )
        cal.fit(
            inner_rows,
            fit_role="inner_validation",
            sph_mode=eval_cfg.calibration_sph_mode,
        )
        s_cal = cal.transform_arrays(raw_logits=z_cal, raw_predictions=p_raw_cal)
        sorted_scores = s_cal[order_idx]
        monotone_non_decreasing = bool(np.all(np.diff(sorted_scores) >= -1e-12))
        if not monotone_non_decreasing:
            raise RuntimeError(f"Monotonicity violation detected in calibrator '{method}' on calibration split!")

        cal_metrics = compute_binary_calibration_metrics(y_cal, s_cal, n_bins=10)
        methods_report[method] = {
            "calibrator_state": cal.to_dict(),
            "heldout_calibration_split_metrics": cal_metrics,
            "monotone_order_preserved_on_calibration": monotone_non_decreasing,
        }

    return {
        "fit_role": "inner_validation",
        "evaluation_role": "calibration",
        "outer_test_accessed": False,
        "n_inner_validation_rows_total": len(inner_rows),
        "n_calibration_rows_total": len(calib_rows),
        "n_calibration_ranked_binary_rows": int(len(y_cal)),
        "pre_frozen_primary_method": eval_cfg.calibration_method,
        "methods": methods_report,
    }


def _run_stage4_ltt_monte_carlo_stress_suite(output_dir: Path) -> tuple[Path, dict[str, Any]]:
    t0 = time.perf_counter()
    exact_bin = run_ltt_statistical_stress_suite(
        n_trials=2000,
        alpha=0.05,
        delta=0.10,
        n_samples=1000,
        grid_size=101,
        pvalue_mode="exact_binomial_tail",
        seed=42,
    )
    hb_bound = run_ltt_statistical_stress_suite(
        n_trials=2000,
        alpha=0.05,
        delta=0.10,
        n_samples=1000,
        grid_size=101,
        pvalue_mode="hoeffding_bentkus",
        seed=42,
    )
    wall_s = round(time.perf_counter() - t0, 4)

    # Sanity assertions on finite-sample guarantees vs dependence breakdown
    for mode_name, res in (("exact_binomial_tail", exact_bin), ("hoeffding_bentkus", hb_bound)):
        iid_fwer = float(res["regimes"]["iid_bernoulli"]["empirical_fwer"])
        if iid_fwer > 0.135:  # delta=0.10 + >3.5 SE Monte Carlo tolerance at 2000 trials
            raise RuntimeError(f"Unexpectedly high i.i.d. FWER in {mode_name}: {iid_fwer}")
        small_fwer = float(res["regimes"]["small_calibration_sample_size"]["empirical_fwer"])
        high_base_fwer = float(res["regimes"]["no_valid_threshold_high_base_rate"]["empirical_fwer"])
        if small_fwer != 0.0:
            raise RuntimeError(f"Expected 0.0 FWER under small_calibration_sample_size in {mode_name}, got {small_fwer}")
        if high_base_fwer > 0.135:
            raise RuntimeError(f"Unexpectedly high FWER under no_valid_threshold_high_base_rate in {mode_name}: {high_base_fwer}")

    combined_payload = sanitize_json_value(
        {
            "schema_version": "1.0.0",
            "status": "PASS",
            "n_trials_per_regime": 2000,
            "n_samples": 1000,
            "alpha": 0.05,
            "delta": 0.10,
            "grid_size": 101,
            "seed": 42,
            "wall_seconds": wall_s,
            "modes": {
                "exact_binomial_tail": exact_bin,
                "hoeffding_bentkus": hb_bound,
            },
        }
    )
    stress_json_path = output_dir / "ltt_stress_suite.json"
    write_verified_json_artifact(
        stress_json_path,
        combined_payload,
        identity_fingerprints={"suite": "phase04_stage4_ltt_monte_carlo_2000x1000_dual_mode_seed42"},
    )
    return stress_json_path, combined_payload


def _compute_calibration_only_ltt_unit_diagnostics(
    bundle: PredictionBundle,
    eval_cfg: Phase04EvaluationConfig,
) -> dict[str, Any]:
    """Compare `contiguous_block` vs `window_naive_iid` dependence diagnostics strictly on `calibration`."""
    inner_rows = bundle.role_rows(SplitRole.INNER_VALIDATION)
    calib_rows = bundle.role_rows(SplitRole.CALIBRATION)
    assert_no_outer_test_leakage(inner_rows, context="stage5_ltt_diag_fit")
    assert_no_outer_test_leakage(calib_rows, context="stage5_ltt_diag_calib")

    cal = build_calibrator(
        eval_cfg.calibration_method,
        min_class_n=eval_cfg.calibration_min_class_n,
        min_calibrated_range=eval_cfg.calibration_min_range,
        t_min=eval_cfg.calibration_t_min,
        t_max=eval_cfg.calibration_t_max,
    )
    cal.fit(inner_rows, fit_role="inner_validation", sph_mode=eval_cfg.calibration_sph_mode)
    calib_scores = cal.transform_rows(calib_rows)

    out: dict[str, Any] = {"outer_test_accessed": False, "units": {}}
    for unit in ("contiguous_block", "window_naive_iid"):
        unit_cfg = LTTConfig(
            alpha=eval_cfg.ltt.alpha,
            delta=eval_cfg.ltt.delta,
            pvalue_mode=eval_cfg.ltt.pvalue_mode,
            observation_unit=unit,
            block_duration_s=eval_cfg.ltt.block_duration_s,
            block_loss_aggregation=eval_cfg.ltt.block_loss_aggregation,
            grid_mode=eval_cfg.ltt.grid_mode,
            grid_size=eval_cfg.ltt.grid_size,
            window_s=eval_cfg.window_s,
            step_s=eval_cfg.step_s,
            gap_factor=eval_cfg.ltt.gap_factor,
            autocorr_warning_threshold=eval_cfg.ltt.autocorr_warning_threshold,
            ljung_box_alpha=eval_cfg.ltt.ljung_box_alpha,
            allow_heuristic_fallback=False,
            fp_thr_on=eval_cfg.ltt.fp_thr_on,
            fp_thr_off=eval_cfg.ltt.fp_thr_off,
            fp_window_s=eval_cfg.ltt.fp_window_s,
            suppression_s=eval_cfg.ltt.suppression_s,
            suppression_anchor=eval_cfg.ltt.suppression_anchor,
            fp_warmup_policy=eval_cfg.ltt.fp_warmup_policy,
            reset_on_record_boundary=eval_cfg.ltt.reset_on_record_boundary,
        )
        res = LearnThenTestThresholdSelector(unit_cfg).select(
            calib_rows,
            scores=calib_scores,
            selection_role="calibration",
            calibrator_method=cal.method,
            calibrator_fit_window_ids=cal.fitted_window_ids,
        )
        out["units"][unit] = res.to_dict()
    return out


def _execute_05_evaluate_notebook_live(
    *,
    pred_dir: Path,
    eval_out_dir: Path,
    durable_mirror_dir: Path,
    experiment_id: str,
    sph_mode: str,
) -> dict[str, Any]:
    nb_path = REPO_ROOT / "colab" / "05_evaluate.ipynb"

    def _run_once() -> dict[str, Any]:
        nb = nbformat.read(nb_path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=300,
            kernel_name="python3",
            resources={"metadata": {"path": str(REPO_ROOT / "colab")}},
        )
        t0 = time.perf_counter()
        client.execute()
        wall_s = round(time.perf_counter() - t0, 4)
        last_out = "".join(
            o.get("text", "") for o in nb.cells[-1].get("outputs", []) if o.get("output_type") == "stream"
        )
        parsed = json.loads(last_out)
        parsed["nbclient_wall_seconds"] = wall_s
        return parsed

    env_keys = {
        "EEG_WORKSPACE_ROOT": str(REPO_ROOT),
        "EEG_AUTO_MOUNT_DRIVE": "0",
        "EEG_PHASE04_PATIENT": "chb01",
        "EEG_PHASE04_BRANCH": "branch_a",
        "EEG_PHASE04_MODEL": "cnn_bilstm",
        "EEG_PHASE04_EXPERIMENT_ID": experiment_id,
        "EEG_PHASE04_FOLDS": "0",
        "EEG_PHASE04_PROTOCOL": "A1",
        "EEG_PHASE04_METHODS": "apt,ltt",
        "EEG_PHASE04_CALIBRATION_METHOD": "temperature_scaling",
        "EEG_PHASE04_CALIBRATION_FIT_ROLE": "inner_validation",
        "EEG_PHASE04_SPH_MODE": sph_mode,
        "EEG_PHASE04_PREDICTIONS_DIR": str(pred_dir),
        "EEG_PHASE04_OUTPUT_DIR": str(eval_out_dir),
        "EEG_PHASE04_DURABLE_SYNC_DIR": str(durable_mirror_dir),
        "EEG_PHASE04_RESUME": "true",
    }
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        for k, v in env_keys.items():
            os.environ[k] = v

        shutil.rmtree(eval_out_dir, ignore_errors=True)
        shutil.rmtree(durable_mirror_dir, ignore_errors=True)

        cold_res = _run_once()
        if cold_res.get("execution_verdict") != "PASS":
            raise RuntimeError(f"Live Colab CPU cold run of 05_evaluate.ipynb failed: {cold_res}")
        if cold_res["fold_evaluations"][0]["resumed_subartifacts"] != {
            "calibration": False,
            "apt": False,
            "ltt": False,
        }:
            raise RuntimeError(f"Unexpected cold resumed_subartifacts: {cold_res}")

        # Wipe local output completely to verify durable mirror restore + full DAG reuse!
        shutil.rmtree(eval_out_dir)
        warm_res = _run_once()
        if warm_res.get("execution_verdict") != "PASS":
            raise RuntimeError(f"Live Colab CPU warm-resume run of 05_evaluate.ipynb failed: {warm_res}")
        if warm_res["fold_evaluations"][0]["resumed_subartifacts"] != {
            "calibration": True,
            "apt": True,
            "ltt": True,
        }:
            raise RuntimeError(f"Unexpected warm resumed_subartifacts: {warm_res}")

        return {
            "status": "PASS",
            "cold_run": cold_res,
            "warm_wiped_durable_resume_run": warm_res,
        }
    finally:
        for k, old_v in prev_env.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v


def _stage_compact_download_archive(
    *,
    primary_eval_root: Path,
    primary_pred_dir: Path,
    stress_json_path: Path,
    archive_out_path: Path,
) -> dict[str, Any]:
    bundle_root = archive_out_path.parent / "_fold0_pilot_eval_stage"
    shutil.rmtree(bundle_root, ignore_errors=True)
    bundle_root.mkdir(parents=True, exist_ok=True)

    rel_files_to_copy = [
        "effective_evaluation_config.yaml",
        "evaluation.log",
        "evaluation_manifest.json",
        "calibration/calibration_result.json",
        "calibration/calibration_result.json.sha256.json",
        "comparison/comparison_report.json",
        "comparison/comparison_report.json.sha256.json",
        "apt/apt_result.json",
        "apt/apt_result.json.sha256.json",
        "apt/metrics.json",
        "apt/metrics.json.sha256.json",
        "apt/event_ledger.csv",
        "apt/event_ledger.csv.sha256.json",
        "apt/alarm_episode_ledger.csv",
        "apt/alarm_episode_ledger.csv.sha256.json",
        "apt/alarm_sequence.npz",
        "apt/alarm_sequence.npz.sha256.json",
        "ltt/ltt_result.json",
        "ltt/ltt_result.json.sha256.json",
        "ltt/metrics.json",
        "ltt/metrics.json.sha256.json",
        "ltt/event_ledger.csv",
        "ltt/event_ledger.csv.sha256.json",
        "ltt/alarm_episode_ledger.csv",
        "ltt/alarm_episode_ledger.csv.sha256.json",
        "ltt/alarm_sequence.npz",
        "ltt/alarm_sequence.npz.sha256.json",
        "figures/roc_pr_calibration.png",
        "figures/alarm_timeline_apt_vs_ltt.png",
    ]
    if (primary_eval_root / "summary_tables.md").is_file():
        rel_files_to_copy.append("summary_tables.md")

    copied_manifest: dict[str, dict[str, Any]] = {}
    for rel in rel_files_to_copy:
        src = primary_eval_root / rel
        dst = bundle_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied_manifest[rel] = {"byte_size": int(dst.stat().st_size), "sha256": sha256_file(dst)}

    for stress_fn in ("ltt_stress_suite.json", "ltt_stress_suite.json.sha256.json"):
        src_s = stress_json_path.parent / stress_fn
        dst_s = bundle_root / stress_fn
        shutil.copy2(src_s, dst_s)
        copied_manifest[stress_fn] = {"byte_size": int(dst_s.stat().st_size), "sha256": sha256_file(dst_s)}

    # Include compact predictions.npz + predictions_manifest.sha256.json for Stage 6 independent recalculation!
    pred_sub = bundle_root / "predictions_source"
    pred_sub.mkdir(parents=True, exist_ok=True)
    for pfn in ("predictions.npz", "predictions_manifest.sha256.json"):
        src_p = primary_pred_dir / pfn
        dst_p = pred_sub / pfn
        shutil.copy2(src_p, dst_p)
        copied_manifest[f"predictions_source/{pfn}"] = {
            "byte_size": int(dst_p.stat().st_size),
            "sha256": sha256_file(dst_p),
        }

    archive_out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_out_path, "w:gz") as tf:
        for p in sorted(bundle_root.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(bundle_root).as_posix())

    return {
        "archive_filename": archive_out_path.name,
        "archive_byte_size": int(archive_out_path.stat().st_size),
        "archive_sha256": sha256_file(archive_out_path),
        "files": copied_manifest,
    }


def _assert_no_windows_drive_paths(payload: Any) -> None:
    dumped = json.dumps(payload, sort_keys=True)
    m = WINDOWS_DRIVE_RE.search(dumped)
    if m:
        raise RuntimeError(f"Windows drive path leaked into Phase 04 evidence payload near: {m.group(0)!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Phase 04 Stages 1-5 on Google Colab CPU + Google Drive v3.")
    p.add_argument("--expected-commit-sha", type=str, default=None, help="Expected clean published git commit SHA.")
    p.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/phase04_colab_cpu_work"),
        help="Scratch working directory on Colab CPU VM.",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        default=Path("/tmp/p04_colab_cpu_evaluation_and_stress_evidence.json"),
        help="Destination path for sanitized Phase 04 evidence JSON.",
    )
    p.add_argument(
        "--output-archive",
        type=Path,
        default=Path("/tmp/phase04_fold0_pilot_eval.tar.gz"),
        help="Destination tar.gz archive of compact Fold-0 pilot evaluation artifacts.",
    )
    p.add_argument("--allow-gpu", action="store_true", help="Do NOT set on Colab Phase 04 (CPU-only required).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_suite0 = time.perf_counter()

    shutil.rmtree(args.work_dir, ignore_errors=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    drive_v3 = _EphemeralColabDriveApiV3Backend(_EPHEMERAL_B64, project_root_name="EEG_Research")
    try:
        env_prov = _collect_cpu_environment_and_git_provenance(
            expected_commit_sha=args.expected_commit_sha,
            allow_gpu=bool(args.allow_gpu),
        )

        # Load frozen locked Phase 04 YAML config BEFORE inspecting any real predictions!
        locked_yaml_path = REPO_ROOT / "configs" / "phase04_evaluation.yaml"
        locked_raw_cfg = yaml.safe_load(locked_yaml_path.read_text(encoding="utf-8"))
        dummy_ns = argparse.Namespace(
            protocol=None,
            apt_fa_pct=None,
            ltt_alpha=None,
            ltt_delta=None,
            ltt_pvalue_mode=None,
            ltt_unit=None,
            calibration_method=None,
            calibration_fit_role=None,
            no_legacy_comparator=False,
        )
        locked_eval_cfg = _build_eval_config_from_yaml(locked_raw_cfg, dummy_ns)
        locked_yaml_sha256 = sha256_file(locked_yaml_path)

        # ── Stage 1: Colab CPU Synthetic & Notebook Pytest Suite ──────────────
        stage1 = _run_stage1_colab_cpu_pytest()

        # ── Stage 2: Live Google Drive Prediction Forensics & Negative Leakage ─
        split_reader = CanonicalSplitReader(
            split_manifest_path=REPO_ROOT / "artifacts" / "phase01" / "chb01_split_manifest_A1.json",
            records_manifest_path=REPO_ROOT / "data_manifests" / "chb01_records.json",
            seizure_events_path=REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv",
            window_s=locked_eval_cfg.window_s,
            step_s=locked_eval_cfg.step_s,
        )
        fold0 = split_reader.load_fold(0)
        seizure_events = read_seizure_events_csv(REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv")

        primary_bundle, primary_pred_dir, primary_forensics = _download_and_validate_drive_bundle(
            drive_v3,
            bundle_key="phase03_1_durable_verify_fold0_seed42",
            remote_pred_dir="experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/predictions",
            remote_ckpt_dir="experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/checkpoints",
            remote_exp_root="experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42",
            local_stage_root=args.work_dir / "drive_bundles",
            split_fold=fold0,
        )
        secondary_bundle, secondary_pred_dir, secondary_forensics = _download_and_validate_drive_bundle(
            drive_v3,
            bundle_key="phase03_cnn_bilstm_fold0_seed42",
            remote_pred_dir="experiments/phase03_cnn_bilstm_fold0_seed42/predictions",
            remote_ckpt_dir="checkpoints/phase03_cnn_bilstm_fold0_seed42",
            remote_exp_root="experiments/phase03_cnn_bilstm_fold0_seed42",
            local_stage_root=args.work_dir / "drive_bundles",
            split_fold=fold0,
        )
        neg_leakage = _run_stage2_negative_outer_test_leakage_tests(primary_bundle, locked_eval_cfg)

        stage2 = {
            "status": "PASS",
            "primary_bundle_forensics": primary_forensics,
            "secondary_reference_bundle_forensics": secondary_forensics,
            "negative_outer_test_leakage_tests": neg_leakage,
        }

        # ── Stage 3: Development-Only Calibration Comparison (Zero outer_test Peek) ─
        stage3 = {
            "status": "PASS",
            "locked_config_yaml_sha256": locked_yaml_sha256,
            "primary_bundle_calibration_comparison": _evaluate_dev_calibration_for_bundle(
                primary_bundle, locked_eval_cfg
            ),
            "secondary_reference_bundle_calibration_comparison": _evaluate_dev_calibration_for_bundle(
                secondary_bundle, locked_eval_cfg
            ),
        }

        # ── Stage 4: Dual-Mode 2000-Trial Monte Carlo LTT Stress Suite on CPU ──
        stress_dir = args.work_dir / "stress_suite"
        stress_json_path, stage4 = _run_stage4_ltt_monte_carlo_stress_suite(stress_dir)

        # ── Stage 5: Locked Fold-0 Pilot Evaluation + Drive v3 Upload + Live Notebook ─
        primary_remote_eval_rel = "experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/evaluation"
        primary_eval_out = args.work_dir / "eval_primary"
        primary_local_mirror = args.work_dir / "mirror_primary_eval"
        primary_sync_mgr = DurableCloudSyncManager(
            durable_sync_dir=primary_local_mirror,
            drive_backend=drive_v3,
            remote_rel_dir=primary_remote_eval_rel,
        )
        primary_evaluator = Phase04Evaluator(
            config=locked_eval_cfg,
            output_dir=primary_eval_out,
            durable_sync_manager=primary_sync_mgr,
        )
        primary_eval_res = primary_evaluator.evaluate_bundle(
            primary_bundle,
            seizure_events=seizure_events,
            outer_test_event_ids=fold0.role_event_ids["outer_test"],
            calibration_event_ids=fold0.role_event_ids["calibration"],
            resume=False,
            methods=("apt", "ltt"),
            total_protocol_folds=split_reader.n_folds,
        )
        (primary_eval_out / "evaluation" / "summary_tables.md").write_text(
            primary_eval_res["summary_markdown"] + "\n",
            encoding="utf-8",
        )
        primary_sync_mgr.sync_file_verified(
            primary_eval_out / "evaluation" / "summary_tables.md",
            "summary_tables.md",
        )

        # Upload Stage-4 LTT stress suite JSON + sidecar to Drive evaluation folder
        stress_up_rec = drive_v3.upload_and_verify_file(
            stress_json_path,
            f"{primary_remote_eval_rel}/ltt_stress_suite.json",
        )
        stress_sc_rec = drive_v3.upload_and_verify_file(
            stress_json_path.with_name("ltt_stress_suite.json.sha256.json"),
            f"{primary_remote_eval_rel}/ltt_stress_suite.json.sha256.json",
        )
        # Re-commit evaluation_manifest.json LAST on Drive so its modifiedTime is strictly newest!
        manifest_final_rec = primary_sync_mgr.sync_file_verified(
            primary_eval_out / "evaluation" / "evaluation_manifest.json",
            "evaluation_manifest.json",
        )

        # Verify remote Drive folder inventory across all evaluation subdirectories
        remote_drive_eval_inventory: dict[str, Any] = {}
        for sub in ("", "calibration", "apt", "ltt", "comparison", "figures"):
            rem_p = f"{primary_remote_eval_rel}/{sub}".strip("/") if sub else primary_remote_eval_rel
            remote_drive_eval_inventory[sub or "root"] = _sanitize_drive_inventory(
                drive_v3.list_folder_inventory(rem_p)
            )

        # Audited pilot provenance cross-check on 4-epoch Phase 03 Fold-0 prediction bundle
        secondary_remote_eval_rel = "experiments/phase03_cnn_bilstm_fold0_seed42/fold_0_seed_42/evaluation"
        secondary_eval_out = args.work_dir / "eval_secondary_4epoch"
        secondary_sync_mgr = DurableCloudSyncManager(
            drive_backend=drive_v3,
            remote_rel_dir=secondary_remote_eval_rel,
        )
        secondary_eval_res = Phase04Evaluator(
            config=locked_eval_cfg,
            output_dir=secondary_eval_out,
            durable_sync_manager=secondary_sync_mgr,
        ).evaluate_bundle(
            secondary_bundle,
            seizure_events=seizure_events,
            outer_test_event_ids=fold0.role_event_ids["outer_test"],
            calibration_event_ids=fold0.role_event_ids["calibration"],
            resume=False,
            methods=("apt", "ltt"),
            total_protocol_folds=split_reader.n_folds,
        )

        # Development-only LTT observation unit diagnostics (`contiguous_block` vs `window_naive_iid`)
        ltt_calib_unit_diagnostics = _compute_calibration_only_ltt_unit_diagnostics(
            primary_bundle, locked_eval_cfg
        )

        # Live Colab CPU nbclient execution of `colab/05_evaluate.ipynb` (cold + wiped warm resume)
        nb_live_res = _execute_05_evaluate_notebook_live(
            pred_dir=primary_pred_dir,
            eval_out_dir=args.work_dir / "nb05_live_out",
            durable_mirror_dir=args.work_dir / "nb05_live_mirror",
            experiment_id=primary_bundle.experiment_id,
            sph_mode=primary_forensics["detected_sph_mode"],
        )

        archive_receipt = _stage_compact_download_archive(
            primary_eval_root=primary_eval_out / "evaluation",
            primary_pred_dir=primary_pred_dir,
            stress_json_path=stress_json_path,
            archive_out_path=args.output_archive,
        )

        stage5 = {
            "status": "PASS",
            "locked_config_yaml_rel": "configs/phase04_evaluation.yaml",
            "locked_config_yaml_sha256": locked_yaml_sha256,
            "primary_fold0_pilot": {
                "experiment_id": primary_bundle.experiment_id,
                "remote_drive_evaluation_uri": f"gdrive://EEG_Research/{primary_remote_eval_rel}",
                "manifest": primary_eval_res["manifest"],
                "calibration": primary_eval_res["calibration"],
                "apt_threshold_selection": primary_eval_res["apt"]["threshold_selection"],
                "apt_outer_test_evaluation": primary_eval_res["apt"]["outer_test_evaluation"],
                "apt_calibration_diagnostic_evaluation": primary_eval_res["apt"][
                    "calibration_diagnostic_evaluation"
                ],
                "ltt_threshold_selection": primary_eval_res["ltt"]["threshold_selection"],
                "ltt_outer_test_evaluation": primary_eval_res["ltt"]["outer_test_evaluation"],
                "ltt_calibration_diagnostic_evaluation": primary_eval_res["ltt"][
                    "calibration_diagnostic_evaluation"
                ],
                "comparison": primary_eval_res["comparison"],
                "summary_markdown": primary_eval_res["summary_markdown"],
                "durable_sync_manifest_committed_last": bool(
                    primary_eval_res["durable_sync"]["manifest_committed_last"]
                    and manifest_final_rec["rel_path"] == "evaluation_manifest.json"
                ),
                "durable_sync_n_files": primary_eval_res["durable_sync"]["n_files_synced"],
                "ltt_stress_suite_drive_upload_sha256": stress_up_rec.readback_sha256,
                "ltt_stress_suite_sidecar_drive_upload_sha256": stress_sc_rec.readback_sha256,
                "remote_drive_evaluation_inventory": remote_drive_eval_inventory,
            },
            "secondary_4epoch_fold0_pilot_crosscheck": {
                "experiment_id": secondary_bundle.experiment_id,
                "remote_drive_evaluation_uri": f"gdrive://EEG_Research/{secondary_remote_eval_rel}",
                "manifest": secondary_eval_res["manifest"],
                "comparison": secondary_eval_res["comparison"],
                "apt_threshold_selection": secondary_eval_res["apt"]["threshold_selection"],
                "ltt_threshold_selection": secondary_eval_res["ltt"]["threshold_selection"],
                "summary_markdown": secondary_eval_res["summary_markdown"],
            },
            "calibration_only_ltt_unit_diagnostics": ltt_calib_unit_diagnostics,
            "live_notebook_05_evaluate_execution": nb_live_res,
            "compact_download_archive": archive_receipt,
        }

        evidence_payload = sanitize_json_value(
            {
                "schema_version": "1.0.0",
                "phase": "phase04_colab_cpu_evaluation_and_stress_suite",
                "overall_status": "PASS",
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "total_wall_seconds": round(time.perf_counter() - t_suite0, 4),
                "environment_and_git_provenance": env_prov,
                "stage1_colab_cpu_synthetic_and_notebook_pytest": stage1,
                "stage2_drive_prediction_forensics_and_negative_leakage": stage2,
                "stage3_development_only_calibration_comparison": stage3,
                "stage4_monte_carlo_ltt_stress_suite": stage4,
                "stage5_locked_fold0_evaluation_drive_sync_and_live_notebook": stage5,
            }
        )

        assert_zero_secrets_in_payload(evidence_payload)
        _assert_no_windows_drive_paths(evidence_payload)

        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(evidence_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "output_json": str(args.output_json),
                    "output_json_sha256": sha256_file(args.output_json),
                    "output_archive": str(args.output_archive),
                    "output_archive_sha256": sha256_file(args.output_archive),
                    "total_wall_seconds": evidence_payload["total_wall_seconds"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        print("PHASE04_COLAB_CPU_SUITE_COMPLETE_OK", flush=True)
        return 0
    finally:
        drive_v3.clear_ephemeral_secret()


if __name__ == "__main__":
    raise SystemExit(main())
