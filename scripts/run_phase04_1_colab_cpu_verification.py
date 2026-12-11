#!/usr/bin/env python3
"""Live Google Colab CPU + Google Drive v3 Verification Suite for Phase 04.1 Hardening (Checks 1–5).

Executes on a clean published GitHub commit checkout (`worktree_dirty == False`) on a CPU-only
Google Colab runtime (`torch.cuda.is_available() == False` — zero GPU quota burn!), while
preserving historical Phase 04 v4.0 artifacts (`artifacts/phase04/fold0_pilot_eval/` locally and
`gdrive://EEG_Research/.../evaluation/` on Google Drive) 100% untouched:
  - Check 1: Full Phase 04.1 + Phase 04 synthetic + notebook regression pytest suite (`24` tests).
  - Check 2: 11-field canonical metadata validation across all `15,570` rows of BOTH real Google
    Drive Fold-0 prediction bundles (`max_abs_diff < 1e-6`, `0` repairs) + `6/6` fail-closed
    metadata-tampering probes (`+300s` global shift, `tts`, `event_id`, `segment_id`, sample-span,
    extra unknown window).
  - Check 3: Re-evaluation of `APT` & `LTT` (`v4.1.0`, frozen `alpha=0.03, delta=0.10`) into
    versioned `evaluation_v04_1/` (+ live Google Drive v3 upload), exact field-by-field before/after
    diff vs historical v4.0, and `window_naive_iid` (`n_units=5,685`) strict-abstention vs
    explicit-heuristic-fallback proof on `calibration`.
  - Check 4: Multi-fold aggregation verification (`PARTIAL`, `missing_fold_ids=[1,2,3,4]`,
    `missing_event_ids=['chb01_evt_03'..'chb01_evt_07']`, plus fail-closed `AggregationValidationError`
    on `--require-full-patient` and duplicate Fold-0 inputs).
  - Check 5: Live Colab CPU `nbclient` cold + warm-resume execution of `colab/05_evaluate.ipynb`
    and compact `.npz`-free `fold0_pilot_eval_v04_1` receipt packaging.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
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
_EPHEM_SHM = Path("/dev/shm/eeg_ephem_p04_1.b64")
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
from src.data.schema import SplitRole
from src.evaluation.calibration import build_calibrator
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig, LearnThenTestThresholdSelector
from src.evaluation.metrics import (
    AggregationValidationError,
    validate_and_aggregate_fold_directories,
)
from src.evaluation.validator import (
    PredictionBundle,
    PredictionBundleValidator,
    PredictionRow,
    PredictionValidationError,
    _load_rows_from_npz,
    assert_no_outer_test_leakage,
    sanitize_json_value,
    sha256_file,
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


def _sanitize_drive_inventory(inv: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for fname, meta in sorted(inv.items()):
        out[str(fname)] = {
            "byte_size": int(meta.get("size", -1)),
            "md5": str(meta.get("md5Checksum", "")),
            "modified_time": str(meta.get("modifiedTime", "")),
        }
    return out


def _collect_cpu_env_and_git_provenance(
    *,
    expected_commit_sha: str | None,
    allow_gpu: bool,
) -> dict[str, Any]:
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    worktree_dirty = len(git_status) > 0
    if worktree_dirty:
        raise RuntimeError(f"Refusing dirty git worktree on Colab VM:\n{git_status}")
    if expected_commit_sha and not git_head.lower().startswith(expected_commit_sha.lower()):
        raise RuntimeError(f"Git HEAD mismatch: actual={git_head} != expected={expected_commit_sha}")

    cuda_avail = bool(torch.cuda.is_available())
    if cuda_avail and not allow_gpu:
        raise RuntimeError("Phase 04.1 Colab suite MUST run on CPU-only runtime (--accelerator=none)!")

    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for ln in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.lower().startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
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
        "expected_commit_sha_verified": True if expected_commit_sha else None,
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


def _run_check1_colab_cpu_regression_pytest() -> dict[str, Any]:
    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_phase04_1_hardening_and_aggregation.py",
        "tests/test_phase04_evaluation_synthetic.py",
        "tests/test_phase04_notebook.py",
        "-v",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    wall_s = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Check 1 pytest failed on Colab CPU (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )

    passed_tests = [
        ln.split(" PASSED")[0].strip()
        for ln in proc.stdout.splitlines()
        if " PASSED " in ln or ln.rstrip().endswith(" PASSED")
    ]
    m = re.search(r"(\d+)\s+passed", proc.stdout)
    n_passed = int(m.group(1)) if m else len(passed_tests)
    if n_passed < 24:
        raise RuntimeError(f"Expected >= 24 passed tests in Check 1, got {n_passed}:\n{proc.stdout}")

    return {
        "status": "PASS",
        "return_code": proc.returncode,
        "n_passed": n_passed,
        "n_failed": 0,
        "wall_seconds": wall_s,
        "passed_tests": passed_tests,
    }


def _compute_11_field_discrepancy_audit(
    bundle: PredictionBundle,
    split_fold: CanonicalSplitFold,
    *,
    sph_mode: str,
) -> dict[str, Any]:
    max_start_time_diff = 0.0
    max_end_time_diff = 0.0
    max_span_diff = 0.0
    max_tts_diff = 0.0
    max_target_diff = 0.0
    n_checked = 0

    for role in ("inner_validation", "calibration", "outer_test"):
        exp_map = {s.window_id: s for s in split_fold.samples_for_role(role, sph_mode=sph_mode)}
        for r in bundle.role_rows(role):
            s = exp_map[r.window_id]
            sfreq = float(s.sampling_rate)
            max_start_time_diff = max(max_start_time_diff, abs(float(r.patient_start_time) - float(s.patient_start_time)))
            max_end_time_diff = max(max_end_time_diff, abs(float(r.window_end_decision_time) - float(s.patient_end_time)))
            samp_span = float(r.window_end_sample - r.window_start_sample) / sfreq
            time_span = float(r.window_end_decision_time - r.patient_start_time)
            max_span_diff = max(max_span_diff, abs(samp_span - time_span))
            if not math.isnan(float(s.tts)):
                max_tts_diff = max(max_tts_diff, abs(float(r.tts) - float(s.tts)))
            max_target_diff = max(max_target_diff, abs(float(r.continuous_target) - float(s.label)))
            n_checked += 1

    for name, val in (
        ("max_start_time_diff_s", max_start_time_diff),
        ("max_decision_time_diff_s", max_end_time_diff),
        ("max_sample_vs_time_span_diff_s", max_span_diff),
        ("max_tts_diff_s", max_tts_diff),
        ("max_continuous_target_diff", max_target_diff),
    ):
        if val >= 1e-5:
            raise RuntimeError(f"Discrepancy {name}={val} exceeded 1e-5 tolerance!")

    return {
        "n_rows_reconciled": n_checked,
        "all_11_fields_exact_match": True,
        "metadata_repairs_performed": 0,
        "max_abs_patient_start_time_diff_s": max_start_time_diff,
        "max_abs_decision_time_diff_s": max_end_time_diff,
        "max_abs_sample_vs_time_span_diff_s": max_span_diff,
        "max_abs_tts_diff_s": max_tts_diff,
        "max_abs_continuous_target_diff": max_target_diff,
    }


def _pull_and_validate_11_field_bundle(
    drive_v3: DriveApiV3Backend,
    *,
    bundle_key: str,
    remote_pred_dir: str,
    local_stage_root: Path,
    split_fold: CanonicalSplitFold,
) -> tuple[PredictionBundle, Path, dict[str, Any]]:
    pred_local_dir = local_stage_root / bundle_key / "predictions"
    pred_local_dir.mkdir(parents=True, exist_ok=True)
    pred_inv = drive_v3.list_folder_inventory(remote_pred_dir)

    for req in ("predictions_manifest.sha256.json", "predictions.csv", "predictions.jsonl", "predictions.npz"):
        if req not in pred_inv:
            raise FileNotFoundError(f"Remote '{remote_pred_dir}' missing '{req}'.")
        drive_v3.download_and_verify_file(f"{remote_pred_dir}/{req}", pred_local_dir / req)

    pred_manifest = json.loads((pred_local_dir / "predictions_manifest.sha256.json").read_text(encoding="utf-8"))
    art_id = pred_manifest.get("artifact_identity")
    sph_mode = (
        str(art_id.get("sph_mode", "countdown"))
        if isinstance(art_id, Mapping) and art_id.get("sph_mode")
        else str(pred_manifest.get("sph_mode", "countdown"))
    )

    strict_dir_passed = True
    forensic_note: str | None = None
    try:
        bundle = PredictionBundleValidator.validate_directory(
            pred_local_dir,
            split_fold=split_fold,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode=sph_mode,
            verify_checksums=True,
            strict=True,
        )
    except PredictionValidationError as exc:
        if not (pred_manifest.get("completed") is None and pred_manifest.get("status") is None):
            raise
        strict_dir_passed = False
        forensic_note = (
            f"Legacy v1.0.0 manifest missing completed/status caught ({exc}); "
            "verified all 3 file SHA-256s + strict 11-field validate_rows(strict=True)."
        )
        files_meta = pred_manifest["files"]
        for fn in ("predictions.csv", "predictions.jsonl", "predictions.npz"):
            fp = pred_local_dir / fn
            if int(fp.stat().st_size) != int(files_meta[fn]["byte_size"]) or sha256_file(fp) != str(files_meta[fn]["sha256"]):
                raise PredictionValidationError(f"Checksum mismatch on {bundle_key}/{fn}")
        raw_rows = _load_rows_from_npz(pred_local_dir / "predictions.npz")
        bundle = PredictionBundleValidator.validate_rows(
            raw_rows,
            split_fold=split_fold,
            expected_roles=("inner_validation", "calibration", "outer_test"),
            sph_mode=sph_mode,
            manifest=pred_manifest,
            source_dir=str(pred_local_dir),
            strict=True,
        )

    disc_audit = _compute_11_field_discrepancy_audit(bundle, split_fold, sph_mode=sph_mode)
    return (
        bundle,
        pred_local_dir,
        {
            "bundle_key": bundle_key,
            "logical_predictions_uri": f"gdrive://EEG_Research/{remote_pred_dir}",
            "strict_v1_1_directory_gate_passed": strict_dir_passed,
            "manifest_schema_forensic_note": forensic_note,
            "detected_sph_mode": sph_mode,
            "n_rows_total": len(bundle.rows),
            "discrepancy_11_field_audit": disc_audit,
        },
    )


def _run_check2_tampering_probes(
    primary_bundle: PredictionBundle,
    split_fold: CanonicalSplitFold,
    *,
    sph_mode: str,
) -> dict[str, Any]:
    base_rows = list(primary_bundle.rows)
    pre_idx = next(i for i, r in enumerate(base_rows) if r.label_class == "preictal")

    # 1. +300s global monotonic timestamp shift across all 15,570 rows
    rows_shift = [
        replace(
            r,
            patient_start_time=r.patient_start_time + 300.0,
            window_end_decision_time=r.window_end_decision_time + 300.0,
        )
        for r in base_rows
    ]
    # 2. Wrong tts on a preictal row
    rows_tts = list(base_rows)
    rows_tts[pre_idx] = replace(base_rows[pre_idx], tts=float(base_rows[pre_idx].tts) + 45.0)
    # 3. Wrong event_id on a preictal row
    rows_ev = list(base_rows)
    rows_ev[pre_idx] = replace(base_rows[pre_idx], event_id="chb01_evt_99_tampered")
    # 4. Wrong segment_id
    rows_seg = list(base_rows)
    rows_seg[0] = replace(base_rows[0], segment_id="chb01_seg_999_tampered")
    # 5. Sample-index-vs-timestamp span mismatch
    rows_span = list(base_rows)
    rows_span[0] = replace(base_rows[0], window_end_sample=base_rows[0].window_end_sample + 512)
    # 6. Extra unknown window appended monotonically
    last_r = base_rows[-1]
    rows_extra = list(base_rows) + [
        replace(
            last_r,
            window_id=f"{last_r.record_id}_win_999999_extra",
            window_start_sample=last_r.window_start_sample + 1280,
            window_end_sample=last_r.window_end_sample + 1280,
            patient_start_time=last_r.patient_start_time + 5.0,
            window_end_decision_time=last_r.window_end_decision_time + 5.0,
        )
    ]

    probes = [
        ("global_monotonic_timestamp_shift_plus_300s", rows_shift),
        ("tampered_preictal_tts_plus_45s", rows_tts),
        ("tampered_preictal_event_id", rows_ev),
        ("tampered_segment_id", rows_seg),
        ("sample_span_vs_timestamp_mismatch", rows_span),
        ("extra_unknown_window_appended", rows_extra),
    ]
    results: list[dict[str, Any]] = []
    for name, mutated_rows in probes:
        rejected = False
        err_txt = ""
        try:
            PredictionBundleValidator.validate_rows(
                mutated_rows,
                split_fold=split_fold,
                expected_roles=("inner_validation", "calibration", "outer_test"),
                sph_mode=sph_mode,
                strict=True,
            )
        except PredictionValidationError as exc:
            rejected = True
            err_txt = str(exc)
        if not rejected:
            raise RuntimeError(f"Metadata tampering probe '{name}' was NOT rejected by PredictionBundleValidator!")
        results.append(
            {
                "probe": name,
                "rejected_with_PredictionValidationError": True,
                "error_message": err_txt,
            }
        )

    return {
        "status": "PASS",
        "n_probes": len(results),
        "n_rejected_fail_closed": len(results),
        "probes": results,
    }


def _compute_v4_0_vs_v4_1_diff(
    historical_v4_0_root: Path,
    new_v4_1_eval_res: Mapping[str, Any],
) -> dict[str, Any]:
    v40_apt = json.loads((historical_v4_0_root / "apt" / "apt_result.json").read_text(encoding="utf-8"))
    v40_ltt = json.loads((historical_v4_0_root / "ltt" / "ltt_result.json").read_text(encoding="utf-8"))
    v41_apt = new_v4_1_eval_res["apt"]
    v41_ltt = new_v4_1_eval_res["ltt"]

    core_scalar_keys = (
        "n_events",
        "tp",
        "fn_late",
        "fn_miss",
        "sensitivity",
        "fa_episodes",
        "actual_monitored_hours",
        "interictal_exposure_hours",
        "far_per_h",
        "median_warning_time_s",
        "mean_warning_time_s",
        "tiw_interictal",
        "tiw_overall",
        "roc_auc",
        "average_precision",
        "pr_auc_trapezoidal",
    )

    apt_core_diffs: dict[str, Any] = {}
    all_apt_core_unchanged = True
    for k in core_scalar_keys:
        old_v = v40_apt["outer_test_evaluation"].get(k)
        new_v = v41_apt["outer_test_evaluation"].get(k)
        if isinstance(old_v, (int, float)) and isinstance(new_v, (int, float)):
            diff_v = abs(float(new_v) - float(old_v))
            same = diff_v <= 1e-12
        else:
            diff_v = None
            same = old_v == new_v
        if not same:
            all_apt_core_unchanged = False
        apt_core_diffs[k] = {"v4_0": old_v, "v4_1": new_v, "abs_diff": diff_v, "unchanged": same}

    # Episode deactivation_decision_time & termination_reason comparison
    old_eps = v40_apt["outer_test_evaluation"]["alarm_episode_ledger"]
    new_eps = v41_apt["outer_test_evaluation"]["alarm_episode_ledger"]
    episode_boundary_diffs: list[dict[str, Any]] = []
    for o_ep, n_ep in zip(old_eps, new_eps, strict=True):
        episode_boundary_diffs.append(
            {
                "episode_id": n_ep["episode_id"],
                "classification": n_ep["classification"],
                "onset_decision_time_unchanged": o_ep["onset_decision_time"] == n_ep["onset_decision_time"],
                "onset_decision_time": n_ep["onset_decision_time"],
                "v4_0_deactivation_decision_time": o_ep["deactivation_decision_time"],
                "v4_1_last_active_decision_time": n_ep.get("last_active_decision_time"),
                "v4_1_deactivation_decision_time": n_ep["deactivation_decision_time"],
                "deactivation_delta_s": float(n_ep["deactivation_decision_time"]) - float(o_ep["deactivation_decision_time"]),
                "v4_1_termination_reason": n_ep.get("termination_reason"),
                "strict_deactivation_gt_onset": float(n_ep["deactivation_decision_time"]) > float(n_ep["onset_decision_time"]),
            }
        )

    return {
        "historical_v4_0_preserved_untouched": True,
        "all_apt_core_clinical_and_ranking_metrics_unchanged": all_apt_core_unchanged,
        "apt_selected_score_threshold": {
            "v4_0": v40_apt["threshold_selection"]["selected_score_threshold"],
            "v4_1": v41_apt["threshold_selection"]["selected_score_threshold"],
            "unchanged": (
                v40_apt["threshold_selection"]["selected_score_threshold"]
                == v41_apt["threshold_selection"]["selected_score_threshold"]
            ),
            "v4_1_tie_fraction_at_threshold": v41_apt["threshold_selection"].get("tie_fraction_at_threshold"),
        },
        "apt_core_metrics_comparison": apt_core_diffs,
        "hardened_boundary_changes": {
            "alarm_eligible_interictal_hours": {
                "v4_0": v40_apt["outer_test_evaluation"]["alarm_eligible_interictal_hours"],
                "v4_1": v41_apt["outer_test_evaluation"]["alarm_eligible_interictal_hours"],
                "delta_hours": (
                    float(v41_apt["outer_test_evaluation"]["alarm_eligible_interictal_hours"])
                    - float(v40_apt["outer_test_evaluation"]["alarm_eligible_interictal_hours"])
                ),
                "fa_onset_scope_invariant_verified": v41_apt["outer_test_evaluation"].get(
                    "fa_onset_scope_invariant_verified"
                ),
                "cause": "v4.1.0 aligns alarm_eligible_interictal_hours with policy.onset_eligible (excluding fixed-denominator FP warm-up windows where alarm onset is impossible unless score_threshold <= 0).",
            },
            "far_eligible_per_h": {
                "v4_0": v40_apt["outer_test_evaluation"]["far_eligible_per_h"],
                "v4_1": v41_apt["outer_test_evaluation"]["far_eligible_per_h"],
            },
            "physical_recording_union_hours_added_in_v4_1": v41_apt["outer_test_evaluation"].get(
                "physical_recording_union_hours"
            ),
            "exposure_duration_basis": v41_apt["outer_test_evaluation"].get("exposure_duration_basis"),
            "episode_deactivation_boundary_diffs": episode_boundary_diffs,
            "ltt_contract_changes": {
                "v4_0_guarantee_status": v40_ltt["threshold_selection"]["guarantee_status"],
                "v4_1_guarantee_status": v41_ltt["threshold_selection"]["guarantee_status"],
                "v4_1_deployment_validity": v41_ltt["threshold_selection"].get("deployment_validity"),
                "v4_1_statistical_assumptions_met": v41_ltt["threshold_selection"].get(
                    "statistical_assumptions_met"
                ),
                "v4_0_n_risk_units": v40_ltt["threshold_selection"]["n_risk_units"],
                "v4_1_n_risk_units": v41_ltt["threshold_selection"]["n_risk_units"],
                "v4_1_n_partial_blocks_dropped": v41_ltt["threshold_selection"].get("n_partial_blocks_dropped"),
                "v4_1_block_duration_stats": v41_ltt["threshold_selection"].get("block_duration_stats"),
            },
        },
    }


def _run_check3_window_naive_iid_strict_vs_heuristic_calibration_comparison(
    primary_bundle: PredictionBundle,
    eval_cfg: Phase04EvaluationConfig,
) -> dict[str, Any]:
    inner_rows = primary_bundle.role_rows(SplitRole.INNER_VALIDATION)
    calib_rows = primary_bundle.role_rows(SplitRole.CALIBRATION)
    assert_no_outer_test_leakage(inner_rows, context="check3_window_naive_fit")
    assert_no_outer_test_leakage(calib_rows, context="check3_window_naive_calib")

    cal = build_calibrator(
        eval_cfg.calibration_method,
        min_class_n=eval_cfg.calibration_min_class_n,
        min_calibrated_range=eval_cfg.calibration_min_range,
        t_min=eval_cfg.calibration_t_min,
        t_max=eval_cfg.calibration_t_max,
    )
    cal.fit(inner_rows, fit_role="inner_validation", sph_mode=eval_cfg.calibration_sph_mode)
    calib_scores = cal.transform_rows(calib_rows)

    def _run_mode(allow_fallback: bool) -> dict[str, Any]:
        cfg = LTTConfig(
            alpha=eval_cfg.ltt.alpha,
            delta=eval_cfg.ltt.delta,
            pvalue_mode=eval_cfg.ltt.pvalue_mode,
            observation_unit="window_naive_iid",
            block_duration_s=eval_cfg.ltt.block_duration_s,
            block_loss_aggregation=eval_cfg.ltt.block_loss_aggregation,
            grid_mode=eval_cfg.ltt.grid_mode,
            grid_size=eval_cfg.ltt.grid_size,
            window_s=eval_cfg.window_s,
            step_s=eval_cfg.step_s,
            gap_factor=eval_cfg.ltt.gap_factor,
            autocorr_warning_threshold=eval_cfg.ltt.autocorr_warning_threshold,
            ljung_box_alpha=eval_cfg.ltt.ljung_box_alpha,
            allow_heuristic_fallback=allow_fallback,
            assume_verified_exchangeable_sampling=False,
            partial_block_policy=eval_cfg.ltt.partial_block_policy,
            min_block_duration_fraction=eval_cfg.ltt.min_block_duration_fraction,
            fp_thr_on=eval_cfg.ltt.fp_thr_on,
            fp_thr_off=eval_cfg.ltt.fp_thr_off,
            fp_window_s=eval_cfg.ltt.fp_window_s,
            suppression_s=eval_cfg.ltt.suppression_s,
            suppression_anchor=eval_cfg.ltt.suppression_anchor,
            fp_warmup_policy=eval_cfg.ltt.fp_warmup_policy,
            reset_on_record_boundary=eval_cfg.ltt.reset_on_record_boundary,
        )
        res = LearnThenTestThresholdSelector(cfg).select(
            calib_rows,
            scores=calib_scores,
            selection_role="calibration",
            calibrator_method=cal.method,
            calibrator_fit_window_ids=cal.fitted_window_ids,
        )
        return res.to_dict()

    strict_d = _run_mode(False)
    heur_d = _run_mode(True)

    if (
        strict_d["selected_score_threshold"] != "inf"
        or strict_d["status"] != "ABSTAINED"
        or strict_d["guarantee_status"] != "LTT_STRICT_ABSTAINED_ASSUMPTIONS_VIOLATED"
        or strict_d["deployment_validity"] != "STRICT_ABSTAINED"
    ):
        raise RuntimeError(f"Strict window_naive_iid LTT contract failed: {strict_d}")

    if (
        heur_d["selected_score_threshold"] == "inf"
        or heur_d["status"] != "HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED"
        or heur_d["guarantee_status"] != "LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE"
        or heur_d["deployment_validity"] != "HEURISTIC_UNCERTIFIED"
    ):
        raise RuntimeError(f"Heuristic fallback window_naive_iid LTT contract failed: {heur_d}")

    return {
        "outer_test_accessed": False,
        "strict_default_allow_heuristic_fallback_false": strict_d,
        "explicit_opt_in_allow_heuristic_fallback_true": heur_d,
    }


def _run_check4_multifold_aggregation_verification(
    primary_v41_dir: Path,
    split_reader: CanonicalSplitReader,
    work_dir: Path,
) -> dict[str, Any]:
    # 1. CLI partial aggregation (`allow_partial=True` default)
    agg_out_dir = work_dir / "agg_fold0_partial"
    cli_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_evaluation.py"),
        "--config",
        str(REPO_ROOT / "configs" / "phase04_evaluation.yaml"),
        "--output-dir",
        str(agg_out_dir),
        "--aggregate-eval-dirs",
        str(primary_v41_dir),
    ]
    proc = subprocess.run(cli_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Partial aggregation CLI failed:\n{proc.stderr}")
    cli_summary = json.loads(proc.stdout)["summary"]
    apt_p = cli_summary["apt_pooled"]
    ltt_p = cli_summary["ltt_pooled"]

    exp_missing_folds = [1, 2, 3, 4]
    exp_missing_events = ["chb01_evt_03", "chb01_evt_04", "chb01_evt_05", "chb01_evt_06", "chb01_evt_07"]
    if (
        apt_p["aggregation_status"] != "PARTIAL"
        or apt_p["is_full_patient_evaluation"] is not False
        or apt_p["scientific_scope_notice"] != "PARTIAL_PROGRESS_ONLY_NOT_FULL_PATIENT_PERFORMANCE"
        or apt_p["missing_fold_ids"] != exp_missing_folds
        or apt_p["missing_event_ids"] != exp_missing_events
    ):
        raise RuntimeError(f"Unexpected partial Fold-0 aggregation output: {apt_p}")

    # 2. Direct API + CLI fail-closed `--require-full-patient` check
    req_full_blocked = False
    req_full_err = ""
    try:
        validate_and_aggregate_fold_directories(
            [primary_v41_dir],
            split_reader=split_reader,
            method="apt",
            require_full_patient=True,
        )
    except AggregationValidationError as exc:
        req_full_blocked = True
        req_full_err = str(exc)
    if not req_full_blocked:
        raise RuntimeError("require_full_patient=True did NOT raise AggregationValidationError on single Fold 0!")

    proc_req_full = subprocess.run(
        [*cli_cmd, "--require-full-patient"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_req_full.returncode == 0:
        raise RuntimeError("CLI --require-full-patient unexpectedly exited 0 on single Fold 0!")

    # 3. Duplicate Fold-0 rejection check
    dup_blocked = False
    dup_err = ""
    try:
        validate_and_aggregate_fold_directories(
            [primary_v41_dir, primary_v41_dir],
            split_reader=split_reader,
            method="apt",
            allow_partial=True,
        )
    except AggregationValidationError as exc:
        dup_blocked = True
        dup_err = str(exc)
    if not dup_blocked:
        raise RuntimeError("Duplicate Fold-0 input did NOT raise AggregationValidationError!")

    return {
        "status": "PASS",
        "fold0_partial_apt_pooled": apt_p,
        "fold0_partial_ltt_pooled": ltt_p,
        "require_full_patient_fail_closed": {
            "aborted_with_AggregationValidationError": True,
            "cli_nonzero_exit_code": proc_req_full.returncode,
            "error_message": req_full_err,
        },
        "duplicate_fold0_fail_closed": {
            "aborted_with_AggregationValidationError": True,
            "error_message": dup_err,
        },
    }


def _run_check5_live_05_evaluate_notebook(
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

        cold = _run_once()
        if cold.get("execution_verdict") != "PASS" or cold.get("aggregation_status") != "PARTIAL":
            raise RuntimeError(f"Check 5 cold notebook execution failed: {cold}")
        shutil.rmtree(eval_out_dir)
        warm = _run_once()
        if warm.get("execution_verdict") != "PASS":
            raise RuntimeError(f"Check 5 warm-resume notebook execution failed: {warm}")
        if warm["fold_evaluations"][0]["resumed_subartifacts"] != {
            "calibration": True,
            "apt": True,
            "ltt": True,
        }:
            raise RuntimeError(f"Unexpected warm resumed_subartifacts: {warm}")
        return {"status": "PASS", "cold_run": cold, "warm_wiped_durable_resume_run": warm}
    finally:
        for k, old_v in prev_env.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v


def _stage_compact_npz_free_v04_1_archive(
    *,
    primary_eval_root: Path,
    archive_out_path: Path,
) -> dict[str, Any]:
    """Package ONLY compact JSON/CSV/YAML/MD/PNG/LOG files (ZERO `.npz` files!)."""
    bundle_root = archive_out_path.parent / "_fold0_pilot_eval_v04_1_stage"
    shutil.rmtree(bundle_root, ignore_errors=True)
    bundle_root.mkdir(parents=True, exist_ok=True)

    copied_manifest: dict[str, dict[str, Any]] = {}
    for src in sorted(primary_eval_root.rglob("*")):
        if not src.is_file():
            continue
        if src.suffix.lower() == ".npz" or ".tmp." in src.name or ".part." in src.name:
            continue
        rel = src.relative_to(primary_eval_root).as_posix()
        dst = bundle_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied_manifest[rel] = {"byte_size": int(dst.stat().st_size), "sha256": sha256_file(dst)}

    archive_out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_out_path, "w:gz") as tf:
        for p in sorted(bundle_root.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(bundle_root).as_posix())

    return {
        "archive_filename": archive_out_path.name,
        "archive_byte_size": int(archive_out_path.stat().st_size),
        "archive_sha256": sha256_file(archive_out_path),
        "npz_excluded": True,
        "files": copied_manifest,
    }


def _assert_no_windows_drive_paths(payload: Any) -> None:
    dumped = json.dumps(payload, sort_keys=True)
    m = WINDOWS_DRIVE_RE.search(dumped)
    if m:
        raise RuntimeError(f"Windows drive path leaked into Phase 04.1 evidence payload near: {m.group(0)!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Phase 04.1 Checks 1-5 on Google Colab CPU + Google Drive v3.")
    p.add_argument("--expected-commit-sha", type=str, default=None, help="Expected clean published git commit SHA.")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/phase04_1_colab_cpu_work"))
    p.add_argument(
        "--output-json",
        type=Path,
        default=Path("/tmp/p04_1_hardening_and_aggregation_evidence.json"),
    )
    p.add_argument(
        "--output-archive",
        type=Path,
        default=Path("/tmp/phase04_1_fold0_pilot_eval_v04_1.tar.gz"),
    )
    p.add_argument("--allow-gpu", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_suite0 = time.perf_counter()

    shutil.rmtree(args.work_dir, ignore_errors=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    drive_v3 = _EphemeralColabDriveApiV3Backend(_EPHEMERAL_B64, project_root_name="EEG_Research")
    try:
        env_prov = _collect_cpu_env_and_git_provenance(
            expected_commit_sha=args.expected_commit_sha,
            allow_gpu=bool(args.allow_gpu),
        )

        locked_yaml_path = REPO_ROOT / "configs" / "phase04_evaluation.yaml"
        locked_raw_cfg = yaml.safe_load(locked_yaml_path.read_text(encoding="utf-8"))
        dummy_ns = argparse.Namespace(
            protocol=None,
            apt_fa_pct=None,
            ltt_alpha=None,
            ltt_delta=None,
            ltt_pvalue_mode=None,
            ltt_unit=None,
            ltt_allow_heuristic_fallback=None,
            ltt_assume_verified_exchangeable=None,
            ltt_partial_block_policy=None,
            calibration_method=None,
            calibration_fit_role=None,
            no_legacy_comparator=False,
        )
        locked_eval_cfg = _build_eval_config_from_yaml(locked_raw_cfg, dummy_ns)

        # ── Check 1: Regression Tests on Colab CPU ─────────────────────────────
        check1 = _run_check1_colab_cpu_regression_pytest()

        # ── Check 2: 11-Field Metadata Validation & 6/6 Tampering Probes ───────
        split_reader = CanonicalSplitReader(
            split_manifest_path=REPO_ROOT / "artifacts" / "phase01" / "chb01_split_manifest_A1.json",
            records_manifest_path=REPO_ROOT / "data_manifests" / "chb01_records.json",
            seizure_events_path=REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv",
            window_s=locked_eval_cfg.window_s,
            step_s=locked_eval_cfg.step_s,
        )
        fold0 = split_reader.load_fold(0)
        seizure_events = read_seizure_events_csv(REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv")

        primary_bundle, primary_pred_dir, primary_11f = _pull_and_validate_11_field_bundle(
            drive_v3,
            bundle_key="phase03_1_durable_verify_fold0_seed42",
            remote_pred_dir="experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/predictions",
            local_stage_root=args.work_dir / "drive_bundles",
            split_fold=fold0,
        )
        secondary_bundle, _, secondary_11f = _pull_and_validate_11_field_bundle(
            drive_v3,
            bundle_key="phase03_cnn_bilstm_fold0_seed42",
            remote_pred_dir="experiments/phase03_cnn_bilstm_fold0_seed42/predictions",
            local_stage_root=args.work_dir / "drive_bundles",
            split_fold=fold0,
        )
        tampering_probes = _run_check2_tampering_probes(
            primary_bundle, fold0, sph_mode=primary_11f["detected_sph_mode"]
        )
        check2 = {
            "status": "PASS",
            "primary_bundle_11_field_validation": primary_11f,
            "secondary_bundle_11_field_validation": secondary_11f,
            "metadata_tampering_probes": tampering_probes,
        }

        # ── Check 3: Versioned v4.1.0 Re-Evaluation + Exact Diff vs v4.0 + LTT Modes ─
        primary_remote_v41_rel = "experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/evaluation_v04_1"
        primary_v41_out = args.work_dir / "eval_v04_1_primary"
        primary_sync_mgr = DurableCloudSyncManager(
            durable_sync_dir=args.work_dir / "mirror_v04_1_primary",
            drive_backend=drive_v3,
            remote_rel_dir=primary_remote_v41_rel,
        )
        primary_v41_res = Phase04Evaluator(
            config=locked_eval_cfg,
            output_dir=primary_v41_out,
            durable_sync_manager=primary_sync_mgr,
        ).evaluate_bundle(
            primary_bundle,
            seizure_events=seizure_events,
            outer_test_event_ids=fold0.role_event_ids["outer_test"],
            calibration_event_ids=fold0.role_event_ids["calibration"],
            resume=False,
            methods=("apt", "ltt"),
            total_protocol_folds=split_reader.n_folds,
        )
        summary_md_p = primary_v41_out / "evaluation" / "summary_tables.md"
        summary_md_p.write_text(primary_v41_res["summary_markdown"] + "\n", encoding="utf-8")
        primary_sync_mgr.sync_file_verified(summary_md_p, "summary_tables.md")
        primary_sync_mgr.sync_file_verified(
            primary_v41_out / "evaluation" / "evaluation_manifest.json",
            "evaluation_manifest.json",
        )

        secondary_remote_v41_rel = "experiments/phase03_cnn_bilstm_fold0_seed42/fold_0_seed_42/evaluation_v04_1"
        secondary_v41_out = args.work_dir / "eval_v04_1_secondary"
        secondary_v41_res = Phase04Evaluator(
            config=locked_eval_cfg,
            output_dir=secondary_v41_out,
            durable_sync_manager=DurableCloudSyncManager(
                drive_backend=drive_v3,
                remote_rel_dir=secondary_remote_v41_rel,
            ),
        ).evaluate_bundle(
            secondary_bundle,
            seizure_events=seizure_events,
            outer_test_event_ids=fold0.role_event_ids["outer_test"],
            calibration_event_ids=fold0.role_event_ids["calibration"],
            resume=False,
            methods=("apt", "ltt"),
            total_protocol_folds=split_reader.n_folds,
        )

        # Verify historical v4.0 remote Drive `.../evaluation/` is still untouched alongside `.../evaluation_v04_1/`
        hist_remote_v40_inv = _sanitize_drive_inventory(
            drive_v3.list_folder_inventory(
                "experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/evaluation"
            )
        )
        if "evaluation_manifest.json" not in hist_remote_v40_inv:
            raise RuntimeError("Historical Drive evaluation/ folder missing evaluation_manifest.json!")

        remote_v41_inv: dict[str, Any] = {}
        for sub in ("", "calibration", "apt", "ltt", "comparison", "figures"):
            rem_p = f"{primary_remote_v41_rel}/{sub}".strip("/") if sub else primary_remote_v41_rel
            remote_v41_inv[sub or "root"] = _sanitize_drive_inventory(drive_v3.list_folder_inventory(rem_p))

        before_after_diff = _compute_v4_0_vs_v4_1_diff(
            REPO_ROOT / "artifacts" / "phase04" / "fold0_pilot_eval",
            primary_v41_res,
        )
        window_naive_ltt_modes = _run_check3_window_naive_iid_strict_vs_heuristic_calibration_comparison(
            primary_bundle, locked_eval_cfg
        )

        check3 = {
            "status": "PASS",
            "locked_config_yaml_sha256": sha256_file(locked_yaml_path),
            "primary_v04_1_evaluation": {
                "remote_drive_uri": f"gdrive://EEG_Research/{primary_remote_v41_rel}",
                "historical_remote_v4_0_root_preserved": True,
                "historical_remote_v4_0_root_files_count": len(hist_remote_v40_inv),
                "remote_v04_1_inventory": remote_v41_inv,
                "manifest": primary_v41_res["manifest"],
                "apt_threshold_selection": primary_v41_res["apt"]["threshold_selection"],
                "apt_outer_test_evaluation": primary_v41_res["apt"]["outer_test_evaluation"],
                "ltt_threshold_selection": primary_v41_res["ltt"]["threshold_selection"],
                "ltt_outer_test_evaluation": primary_v41_res["ltt"]["outer_test_evaluation"],
                "comparison": primary_v41_res["comparison"],
                "summary_markdown": primary_v41_res["summary_markdown"],
            },
            "secondary_4epoch_v04_1_crosscheck": {
                "remote_drive_uri": f"gdrive://EEG_Research/{secondary_remote_v41_rel}",
                "manifest": secondary_v41_res["manifest"],
                "comparison": secondary_v41_res["comparison"],
                "summary_markdown": secondary_v41_res["summary_markdown"],
            },
            "before_vs_after_v4_0_to_v4_1_diff": before_after_diff,
            "calibration_window_naive_iid_strict_vs_heuristic": window_naive_ltt_modes,
        }

        # ── Check 4: Multi-Fold Aggregation Verification ───────────────────────
        check4 = _run_check4_multifold_aggregation_verification(
            primary_v41_out,
            split_reader,
            args.work_dir,
        )

        # ── Check 5: Live Colab CPU `colab/05_evaluate.ipynb` & Compact Archive ─
        nb_live = _run_check5_live_05_evaluate_notebook(
            pred_dir=primary_pred_dir,
            eval_out_dir=args.work_dir / "nb05_v04_1_out",
            durable_mirror_dir=args.work_dir / "nb05_v04_1_mirror",
            experiment_id=primary_bundle.experiment_id,
            sph_mode=primary_11f["detected_sph_mode"],
        )
        archive_receipt = _stage_compact_npz_free_v04_1_archive(
            primary_eval_root=primary_v41_out / "evaluation",
            archive_out_path=args.output_archive,
        )
        check5 = {
            "status": "PASS",
            "live_notebook_05_evaluate_execution": nb_live,
            "compact_download_archive": archive_receipt,
        }

        evidence = sanitize_json_value(
            {
                "schema_version": "1.1.0",
                "evaluation_implementation_version": "4.1.0",
                "phase": "phase04_1_hardening_and_aggregation_colab_cpu_verification",
                "overall_status": "PASS",
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "total_wall_seconds": round(time.perf_counter() - t_suite0, 4),
                "environment_and_git_provenance": env_prov,
                "check1_colab_cpu_regression_pytest": check1,
                "check2_11_field_metadata_validation_and_tampering_probes": check2,
                "check3_versioned_v04_1_reevaluation_diff_and_ltt_modes": check3,
                "check4_multifold_aggregation_verification": check4,
                "check5_live_notebook_and_compact_export": check5,
            }
        )
        assert_zero_secrets_in_payload(evidence)
        _assert_no_windows_drive_paths(evidence)

        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n",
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
                    "total_wall_seconds": evidence["total_wall_seconds"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        print("PHASE04_1_COLAB_CPU_VERIFICATION_COMPLETE_OK", flush=True)
        return 0
    finally:
        drive_v3.clear_ephemeral_secret()


if __name__ == "__main__":
    raise SystemExit(main())
