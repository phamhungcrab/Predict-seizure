"""End-to-end Phase 04 Clinical Evaluation Orchestrator with Layered DAG Resume & Separate APT/LTT Trees.

Directory layout created under `<output_dir>/evaluation/`:
  - `calibration/calibration_result.json` + `.sha256.json`
  - `apt/apt_result.json` + `.sha256.json`
  - `ltt/ltt_result.json` + `.sha256.json`
  - `comparison/comparison_report.json` + `.sha256.json`
  - `evaluation_manifest.json` (committed LAST after all sub-artifacts verify!)

Invariants:
  1. Strict anti-outer-test leakage: `outer_test` NEVER enters calibration fitting, APT, or LTT.
  2. Strict zero-calibration-reuse leakage: parametric calibrators (`monotonic_platt`,
     `temperature_scaling`) default to fitting on `inner_validation` (`100%` record- and
     event-group disjoint from `calibration`) or a contiguous split of `calibration`, enforced
     fail-closed via `assert_disjoint_calibration_and_threshold_scopes`.
  3. Granular layered DAG identity (`EvaluationIdentityContract`) allows safe resume:
     - Editing APT/LTT threshold config reuses verified `calibration/` untouched.
     - Editing LTT config reuses verified `calibration/` and `apt/` untouched.
     - Editing calibration invalidates downstream `calibration/`, `apt/`, `ltt/`, `comparison/`,
       never touching upstream checkpoints or raw predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.schema import SeizureEvent, SplitRole
from src.evaluation.alarm_policy import AlarmPolicyConfig
from src.evaluation.apt import APTConfig, APTResult, AdaptivePercentileThresholdSelector
from src.evaluation.calibration import (
    BaseScoreCalibrator,
    PARAMETRIC_CALIBRATION_METHODS,
    build_calibrator,
    split_calibration_rows_contiguous,
)
from src.evaluation.ltt import LTTConfig, LTTResult, LearnThenTestThresholdSelector
from src.evaluation.metrics import (
    evaluate_clinical_predictions,
    evaluate_legacy_v17_reference,
    resolve_preprocessing_semantic_fields,
)
from src.evaluation.reporting import (
    append_evaluation_log_jsonl,
    can_resume_verified_file_artifact,
    collect_evaluation_files_inventory,
    compute_method_policy_output,
    format_evaluation_summary_markdown,
    render_evaluation_figures,
    restore_evaluation_tree_if_needed,
    sync_evaluation_tree_durable,
    write_alarm_episode_ledger_csv,
    write_alarm_sequence_npz,
    write_effective_evaluation_config_yaml,
    write_event_ledger_csv,
    write_method_metrics_json,
)
from src.evaluation.validator import (
    EVALUATION_SCHEMA_VERSION,
    EvaluationIdentityContract,
    PredictionBundle,
    PredictionRow,
    assert_no_outer_test_leakage,
    can_resume_verified_json_artifact,
    sanitize_json_value,
    write_json_atomic,
    write_verified_json_artifact,
)
from src.training.cloud_sync import DurableCloudSyncManager

EVALUATION_IMPLEMENTATION_VERSION: str = "4.1.0"


@dataclass(frozen=True)
class Phase04EvaluationConfig:
    """Pre-specified locked configuration for Phase 04 clinical evaluation."""

    protocol_id: str = "A1"
    preictal_horizon_s: float = 1800.0
    sph_s: float = 60.0
    window_s: float = 10.0
    step_s: float = 5.0
    window_ranking_sph_mode: str = "exclude"
    multi_seizure_horizon_policy: str = "consume_earliest_unpredicted"

    # Calibration config (default fit on disjoint `inner_validation` to prevent AUD-25!)
    calibration_method: str = "temperature_scaling"  # "raw_urgency" | "monotonic_platt" | "temperature_scaling"
    calibration_fit_role: str = "inner_validation"   # "inner_validation" | "calibration_contiguous_fit"
    calibration_sph_mode: str = "exclude"
    calibration_min_class_n: int = 30
    calibration_min_range: float = 0.05
    calibration_t_min: float = 0.05
    calibration_t_max: float = 20.0
    calibration_contiguous_fit_fraction: float = 0.5

    # Threshold selection scope (strictly disjoint from outer_test and parametric calibrator fit!)
    threshold_selection_role: str = "calibration"

    # Independent APT & LTT configurations
    apt: APTConfig = field(default_factory=APTConfig)
    ltt: LTTConfig = field(default_factory=LTTConfig)

    # Audit comparator
    run_legacy_v17_comparator: bool = True
    legacy_v17_relative_pct_margin: float = 2.0
    legacy_v17_thr_off_min: float = 0.05

    def calibration_spec_dict(self) -> dict[str, Any]:
        return {
            "calibration_method": self.calibration_method,
            "calibration_fit_role": self.calibration_fit_role,
            "calibration_sph_mode": self.calibration_sph_mode,
            "calibration_min_class_n": int(self.calibration_min_class_n),
            "calibration_min_range": float(self.calibration_min_range),
            "calibration_t_min": float(self.calibration_t_min),
            "calibration_t_max": float(self.calibration_t_max),
            "calibration_contiguous_fit_fraction": float(self.calibration_contiguous_fit_fraction),
        }

    def evaluation_protocol_spec_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": str(self.protocol_id).strip().upper(),
            "preictal_horizon_s": float(self.preictal_horizon_s),
            "sph_s": float(self.sph_s),
            "window_s": float(self.window_s),
            "step_s": float(self.step_s),
            "window_ranking_sph_mode": str(self.window_ranking_sph_mode),
            "multi_seizure_horizon_policy": str(self.multi_seizure_horizon_policy),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "protocol": self.evaluation_protocol_spec_dict(),
            "calibration": self.calibration_spec_dict(),
            "threshold_selection": {"role": self.threshold_selection_role},
            "apt": self.apt.to_dict(),
            "ltt": self.ltt.to_dict(),
            "legacy_comparator": {
                "enabled": bool(self.run_legacy_v17_comparator),
                "relative_pct_margin": float(self.legacy_v17_relative_pct_margin),
                "thr_off_min": float(self.legacy_v17_thr_off_min),
            },
        }


def _select_role_events(
    events: Sequence[SeizureEvent],
    *,
    role_rows: Sequence[PredictionRow],
    role_event_ids: Sequence[str] | None = None,
) -> list[SeizureEvent]:
    """Select ground-truth SeizureEvents belonging to an evaluated role without omitting uncovered events."""
    if role_event_ids is not None:
        id_set = {str(e) for e in role_event_ids}
        return [ev for ev in events if ev.event_id in id_set]
    rec_set = {r.record_id for r in role_rows}
    ev_ids_in_rows = {r.event_id for r in role_rows if r.event_id}
    return [ev for ev in events if ev.record_id in rec_set or ev.event_id in ev_ids_in_rows]


def _resolve_cal_and_thresh_rows(
    bundle: PredictionBundle,
    config: Phase04EvaluationConfig,
) -> tuple[tuple[PredictionRow, ...], str, tuple[PredictionRow, ...], str]:
    """Resolve calibration-fit rows and threshold-selection rows with fail-closed outer_test guard."""
    if config.calibration_fit_role == "calibration_contiguous_fit":
        cal_all = bundle.role_rows(SplitRole.CALIBRATION)
        assert_no_outer_test_leakage(cal_all, context="calibration_contiguous_split")
        fit_rows, thresh_rows = split_calibration_rows_contiguous(
            cal_all,
            fit_fraction=config.calibration_contiguous_fit_fraction,
        )
        return fit_rows, "calibration_contiguous_fit", thresh_rows, "calibration_contiguous_thresh"

    fit_role = str(config.calibration_fit_role).strip()
    thresh_role = str(config.threshold_selection_role).strip()
    if fit_role == SplitRole.OUTER_TEST.value:
        assert_no_outer_test_leakage([fit_role], context="Phase04EvaluationConfig.calibration_fit_role")
    if thresh_role == SplitRole.OUTER_TEST.value:
        assert_no_outer_test_leakage([thresh_role], context="Phase04EvaluationConfig.threshold_selection_role")

    fit_rows = bundle.role_rows(fit_role)
    thresh_rows = bundle.role_rows(thresh_role)
    assert_no_outer_test_leakage(fit_rows, context=f"calibration_fit({fit_role})")
    assert_no_outer_test_leakage(thresh_rows, context=f"threshold_selection({thresh_role})")
    return fit_rows, fit_role, thresh_rows, thresh_role


def _build_layered_identities(
    bundle: PredictionBundle,
    config: Phase04EvaluationConfig,
) -> tuple[EvaluationIdentityContract, EvaluationIdentityContract]:
    """Build layered DAG `EvaluationIdentityContract` instances for APT and LTT."""
    cal_spec = config.calibration_spec_dict()
    proto_spec = config.evaluation_protocol_spec_dict()

    apt_thr_spec = {
        "method": "apt",
        "threshold_selection_role": config.threshold_selection_role,
        "interictal_fa_pct": float(config.apt.interictal_fa_pct),
        "min_interictal_samples": int(config.apt.min_interictal_samples),
        "tie_policy": config.apt.tie_policy,
    }
    apt_pol_spec = {
        "fp_thr_on": float(config.apt.fp_thr_on),
        "fp_thr_off": float(config.apt.fp_thr_off),
        "fp_window_s": float(config.apt.fp_window_s),
        "step_s": float(config.apt.step_s),
        "suppression_s": float(config.apt.suppression_s),
        "suppression_anchor": config.apt.suppression_anchor,
        "gap_factor": float(config.apt.gap_factor),
        "fp_warmup_policy": config.apt.fp_warmup_policy,
        "reset_on_record_boundary": bool(config.apt.reset_on_record_boundary)
        or (str(config.protocol_id).upper() == "A0"),
    }

    ltt_thr_spec = {
        "method": "ltt",
        "threshold_selection_role": config.threshold_selection_role,
        "alpha": float(config.ltt.alpha),
        "delta": float(config.ltt.delta),
        "pvalue_mode": config.ltt.pvalue_mode,
        "observation_unit": config.ltt.observation_unit,
        "block_duration_s": float(config.ltt.block_duration_s),
        "block_loss_aggregation": config.ltt.resolved_block_loss_aggregation,
        "grid_mode": config.ltt.grid_mode,
        "grid_size": int(config.ltt.grid_size),
        "allow_heuristic_fallback": bool(config.ltt.allow_heuristic_fallback),
        "assume_verified_exchangeable_sampling": bool(config.ltt.assume_verified_exchangeable_sampling),
        "partial_block_policy": config.ltt.partial_block_policy,
        "min_block_duration_fraction": float(config.ltt.min_block_duration_fraction),
    }
    ltt_pol_spec = {
        "fp_thr_on": float(config.ltt.fp_thr_on),
        "fp_thr_off": float(config.ltt.fp_thr_off),
        "fp_window_s": float(config.ltt.fp_window_s),
        "step_s": float(config.ltt.step_s),
        "suppression_s": float(config.ltt.suppression_s),
        "suppression_anchor": config.ltt.suppression_anchor,
        "gap_factor": float(config.ltt.gap_factor),
        "fp_warmup_policy": config.ltt.fp_warmup_policy,
        "reset_on_record_boundary": bool(config.ltt.reset_on_record_boundary)
        or (str(config.protocol_id).upper() == "A0"),
    }

    apt_id = EvaluationIdentityContract.build(
        prediction_bundle_fingerprint=bundle.prediction_bundle_fingerprint,
        calibration_spec=cal_spec,
        threshold_method_spec=apt_thr_spec,
        alarm_policy_spec=apt_pol_spec,
        evaluation_protocol_spec=proto_spec,
    )
    ltt_id = EvaluationIdentityContract.build(
        prediction_bundle_fingerprint=bundle.prediction_bundle_fingerprint,
        calibration_spec=cal_spec,
        threshold_method_spec=ltt_thr_spec,
        alarm_policy_spec=ltt_pol_spec,
        evaluation_protocol_spec=proto_spec,
    )
    return apt_id, ltt_id


def _build_ltt_heuristic_identity(
    bundle: PredictionBundle,
    config: Phase04EvaluationConfig,
) -> tuple[LTTConfig, EvaluationIdentityContract]:
    """Build dedicated `ltt_heuristic` config & layered DAG identity (`allow_heuristic_fallback=True`, never certified)."""
    ltt_heur_cfg = replace(
        config.ltt,
        allow_heuristic_fallback=True,
        assume_verified_exchangeable_sampling=False,
    )
    cal_spec = config.calibration_spec_dict()
    proto_spec = config.evaluation_protocol_spec_dict()
    ltt_heur_thr_spec = {
        "method": "ltt_heuristic",
        "threshold_selection_role": config.threshold_selection_role,
        "alpha": float(ltt_heur_cfg.alpha),
        "delta": float(ltt_heur_cfg.delta),
        "pvalue_mode": ltt_heur_cfg.pvalue_mode,
        "observation_unit": ltt_heur_cfg.observation_unit,
        "block_duration_s": float(ltt_heur_cfg.block_duration_s),
        "block_loss_aggregation": ltt_heur_cfg.resolved_block_loss_aggregation,
        "grid_mode": ltt_heur_cfg.grid_mode,
        "grid_size": int(ltt_heur_cfg.grid_size),
        "allow_heuristic_fallback": True,
        "assume_verified_exchangeable_sampling": False,
        "partial_block_policy": ltt_heur_cfg.partial_block_policy,
        "min_block_duration_fraction": float(ltt_heur_cfg.min_block_duration_fraction),
    }
    ltt_heur_pol_spec = {
        "fp_thr_on": float(ltt_heur_cfg.fp_thr_on),
        "fp_thr_off": float(ltt_heur_cfg.fp_thr_off),
        "fp_window_s": float(ltt_heur_cfg.fp_window_s),
        "step_s": float(ltt_heur_cfg.step_s),
        "suppression_s": float(ltt_heur_cfg.suppression_s),
        "suppression_anchor": ltt_heur_cfg.suppression_anchor,
        "gap_factor": float(ltt_heur_cfg.gap_factor),
        "fp_warmup_policy": ltt_heur_cfg.fp_warmup_policy,
        "reset_on_record_boundary": bool(ltt_heur_cfg.reset_on_record_boundary)
        or (str(config.protocol_id).upper() == "A0"),
    }
    ltt_heur_id = EvaluationIdentityContract.build(
        prediction_bundle_fingerprint=bundle.prediction_bundle_fingerprint,
        calibration_spec=cal_spec,
        threshold_method_spec=ltt_heur_thr_spec,
        alarm_policy_spec=ltt_heur_pol_spec,
        evaluation_protocol_spec=proto_spec,
    )
    return ltt_heur_cfg, ltt_heur_id


class Phase04Evaluator:
    """Resumable Phase 04 Clinical Evaluation Engine writing separated calibration/apt/ltt/comparison trees."""

    def __init__(
        self,
        *,
        config: Phase04EvaluationConfig,
        output_dir: Path | str,
        durable_sync_manager: DurableCloudSyncManager | None = None,
        durable_sync_dir: Path | str | None = None,
    ) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.eval_root = self.output_dir / "evaluation"
        self.cal_dir = self.eval_root / "calibration"
        self.apt_dir = self.eval_root / "apt"
        self.ltt_dir = self.eval_root / "ltt"
        self.ltt_heuristic_dir = self.eval_root / "ltt_heuristic"
        self.cmp_dir = self.eval_root / "comparison"
        self.fig_dir = self.eval_root / "figures"
        self.log_path = self.eval_root / "evaluation.log"
        self.effective_cfg_path = self.eval_root / "effective_evaluation_config.yaml"

        if durable_sync_manager is not None:
            self.durable_sync: DurableCloudSyncManager | None = durable_sync_manager
        elif durable_sync_dir is not None:
            self.durable_sync = DurableCloudSyncManager(durable_sync_dir=Path(durable_sync_dir))
        else:
            self.durable_sync = None

    @staticmethod
    def _normalize_methods(methods: Sequence[str] | str) -> tuple[str, ...]:
        raw_items = [methods] if isinstance(methods, str) else list(methods)
        parsed: list[str] = []
        for item in raw_items:
            for tok in str(item).split(","):
                m = tok.strip().lower()
                if not m:
                    continue
                if m not in ("apt", "ltt", "ltt_heuristic"):
                    raise ValueError(
                        f"Unsupported threshold method {m!r}; expected subset of ('apt', 'ltt', 'ltt_heuristic')."
                    )
                if m not in parsed:
                    parsed.append(m)
        if not parsed:
            raise ValueError("methods must contain at least one of ('apt', 'ltt', 'ltt_heuristic').")
        return tuple(parsed)

    @staticmethod
    def _method_companions_verified(method_dir: Path, expected_fp_map: Mapping[str, str]) -> bool:
        for fname in ("metrics.json", "event_ledger.csv", "alarm_episode_ledger.csv", "alarm_sequence.npz"):
            if not can_resume_verified_file_artifact(method_dir / fname, expected_fingerprints=expected_fp_map):
                return False
        return True

    def evaluate_bundle(
        self,
        bundle: PredictionBundle,
        *,
        seizure_events: Sequence[SeizureEvent],
        outer_test_event_ids: Sequence[str] | None = None,
        calibration_event_ids: Sequence[str] | None = None,
        resume: bool = True,
        methods: Sequence[str] | str = ("apt", "ltt"),
        effective_config_dict: Mapping[str, Any] | None = None,
        total_protocol_folds: int | None = None,
    ) -> dict[str, Any]:
        """Run full calibration -> APT/LTT/LTT-Heuristic -> comparison -> figures evaluation and commit manifest LAST."""
        if bundle.status != "COMPLETE":
            raise ValueError(
                f"Refusing to evaluate non-COMPLETE prediction bundle (status={bundle.status!r}, errors={bundle.errors})."
            )
        active_methods = self._normalize_methods(methods)

        dirs_to_ensure = [self.eval_root, self.cal_dir, self.cmp_dir, self.fig_dir]
        if "apt" in active_methods:
            dirs_to_ensure.append(self.apt_dir)
        if "ltt" in active_methods:
            dirs_to_ensure.append(self.ltt_dir)
        if "ltt_heuristic" in active_methods:
            dirs_to_ensure.append(self.ltt_heuristic_dir)
        for d in dirs_to_ensure:
            d.mkdir(parents=True, exist_ok=True)

        restore_info = {"restored_count": 0, "restored_files": []}
        if resume and self.durable_sync is not None:
            restore_info = restore_evaluation_tree_if_needed(self.eval_root, self.durable_sync)

        eff_cfg_payload: dict[str, Any] = (
            dict(effective_config_dict)
            if effective_config_dict is not None
            else {
                **self.config.to_dict(),
                "active_methods": list(active_methods),
                "patient_id": bundle.patient_id,
                "fold_id": int(bundle.fold_id),
                "experiment_id": bundle.experiment_id,
            }
        )
        write_effective_evaluation_config_yaml(self.effective_cfg_path, eff_cfg_payload)
        append_evaluation_log_jsonl(
            self.log_path,
            "evaluation_started",
            {
                "patient_id": bundle.patient_id,
                "fold_id": int(bundle.fold_id),
                "experiment_id": bundle.experiment_id,
                "protocol_id": self.config.protocol_id,
                "active_methods": list(active_methods),
                "resume": bool(resume),
                "restored_from_durable_count": restore_info["restored_count"],
                "prediction_bundle_fingerprint": bundle.prediction_bundle_fingerprint,
            },
        )

        apt_id, ltt_id = _build_layered_identities(bundle, self.config)
        ltt_heur_cfg, ltt_heur_id = _build_ltt_heuristic_identity(bundle, self.config)
        fit_rows, fit_role_label, thresh_rows, thresh_role_label = _resolve_cal_and_thresh_rows(
            bundle, self.config
        )
        outer_rows = bundle.role_rows(SplitRole.OUTER_TEST)
        outer_events = _select_role_events(
            seizure_events,
            role_rows=outer_rows,
            role_event_ids=outer_test_event_ids,
        )
        calib_events = _select_role_events(
            seizure_events,
            role_rows=thresh_rows,
            role_event_ids=calibration_event_ids,
        )

        # ── Stage 1: Calibration (resumable by calibration_fingerprint) ────────
        cal_art_path = self.cal_dir / "calibration_result.json"
        cal_reused = False
        calibrator: BaseScoreCalibrator = build_calibrator(
            self.config.calibration_method,
            min_class_n=self.config.calibration_min_class_n,
            min_calibrated_range=self.config.calibration_min_range,
            t_min=self.config.calibration_t_min,
            t_max=self.config.calibration_t_max,
        )
        # Fit calibrator deterministically on fit_rows (NEVER outer_test) so transform is exact.
        calibrator.fit(
            fit_rows,
            fit_role=fit_role_label,
            sph_mode=self.config.calibration_sph_mode,
        )

        cal_fp_map = {
            "prediction_bundle_fingerprint": apt_id.prediction_bundle_fingerprint,
            "calibration_fingerprint": apt_id.calibration_fingerprint,
        }
        if resume:
            ok_cal, cached_cal = can_resume_verified_json_artifact(
                cal_art_path, expected_fingerprints=cal_fp_map
            )
            if ok_cal and cached_cal is not None:
                cal_reused = True
                cal_payload = cached_cal
            else:
                cal_payload = {
                    "schema_version": EVALUATION_SCHEMA_VERSION,
                    "calibration_fingerprint": apt_id.calibration_fingerprint,
                    "prediction_bundle_fingerprint": apt_id.prediction_bundle_fingerprint,
                    "config": self.config.calibration_spec_dict(),
                    "calibrator": calibrator.to_dict(),
                }
                write_verified_json_artifact(cal_art_path, cal_payload, identity_fingerprints=cal_fp_map)
        else:
            cal_payload = {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "calibration_fingerprint": apt_id.calibration_fingerprint,
                "prediction_bundle_fingerprint": apt_id.prediction_bundle_fingerprint,
                "config": self.config.calibration_spec_dict(),
                "calibrator": calibrator.to_dict(),
            }
            write_verified_json_artifact(cal_art_path, cal_payload, identity_fingerprints=cal_fp_map)

        # Transform scores with the frozen calibrator (no refitting on calibration or outer_test!).
        thresh_scores = calibrator.transform_rows(thresh_rows)
        outer_scores = calibrator.transform_rows(outer_rows)
        inner_val_rows = bundle.role_rows(SplitRole.INNER_VALIDATION)
        inner_val_scores = calibrator.transform_rows(inner_val_rows) if inner_val_rows else np.zeros(0, dtype=np.float64)

        # ── Stage 2: Standalone APT (resumable by apt evaluation_protocol_fingerprint) ─
        apt_art_path = self.apt_dir / "apt_result.json"
        apt_fp_map = apt_id.to_dict()
        apt_reused = False
        apt_payload: dict[str, Any] | None = None
        apt_policy_out = None

        if "apt" in active_methods:
            if resume:
                ok_apt, cached_apt = can_resume_verified_json_artifact(
                    apt_art_path, expected_fingerprints=apt_fp_map
                )
                if ok_apt and cached_apt is not None and self._method_companions_verified(self.apt_dir, apt_fp_map):
                    apt_reused = True
                    apt_payload = cached_apt

            if apt_payload is None:
                apt_selector = AdaptivePercentileThresholdSelector(self.config.apt)
                apt_sel: APTResult = apt_selector.select(
                    thresh_rows,
                    scores=thresh_scores,
                    selection_role=thresh_role_label,
                )
                apt_outer_eval = evaluate_clinical_predictions(
                    outer_rows,
                    outer_scores,
                    events=outer_events,
                    alarm_policy_config=apt_sel.alarm_policy_config,
                    protocol_id=self.config.protocol_id,
                    preictal_horizon_s=self.config.preictal_horizon_s,
                    sph_s=self.config.sph_s,
                    window_ranking_sph_mode=self.config.window_ranking_sph_mode,
                    multi_seizure_horizon_policy=self.config.multi_seizure_horizon_policy,
                )
                apt_calib_diag = evaluate_clinical_predictions(
                    thresh_rows,
                    thresh_scores,
                    events=calib_events,
                    alarm_policy_config=apt_sel.alarm_policy_config,
                    protocol_id=self.config.protocol_id,
                    preictal_horizon_s=self.config.preictal_horizon_s,
                    sph_s=self.config.sph_s,
                    window_ranking_sph_mode=self.config.window_ranking_sph_mode,
                    multi_seizure_horizon_policy=self.config.multi_seizure_horizon_policy,
                )
                apt_payload = sanitize_json_value(
                    {
                        "schema_version": EVALUATION_SCHEMA_VERSION,
                        "method": "apt",
                        "identity": apt_id.to_dict(),
                        "threshold_selection": apt_sel.to_dict(),
                        "outer_test_evaluation": apt_outer_eval,
                        "calibration_diagnostic_evaluation": apt_calib_diag,
                    }
                )
                apt_policy_out = compute_method_policy_output(
                    outer_rows,
                    outer_scores,
                    method_payload=apt_payload,
                    protocol_id=self.config.protocol_id,
                )
                write_verified_json_artifact(apt_art_path, apt_payload, identity_fingerprints=apt_fp_map)
                write_method_metrics_json(self.apt_dir / "metrics.json", apt_payload, identity_fingerprints=apt_fp_map)
                write_event_ledger_csv(
                    self.apt_dir / "event_ledger.csv",
                    apt_payload["outer_test_evaluation"]["event_ledger"],
                    identity_fingerprints=apt_fp_map,
                )
                write_alarm_episode_ledger_csv(
                    self.apt_dir / "alarm_episode_ledger.csv",
                    apt_payload["outer_test_evaluation"]["alarm_episode_ledger"],
                    identity_fingerprints=apt_fp_map,
                )
                write_alarm_sequence_npz(
                    self.apt_dir / "alarm_sequence.npz",
                    outer_rows,
                    outer_scores,
                    apt_policy_out,
                    identity_fingerprints=apt_fp_map,
                )
            else:
                apt_policy_out = compute_method_policy_output(
                    outer_rows,
                    outer_scores,
                    method_payload=apt_payload,
                    protocol_id=self.config.protocol_id,
                )
        elif apt_art_path.is_file():
            # Read-only load of pre-existing verified APT tree without touching/overwriting `apt/`!
            ok_apt_ro, cached_apt_ro = can_resume_verified_json_artifact(
                apt_art_path, expected_fingerprints=apt_fp_map
            )
            if ok_apt_ro and cached_apt_ro is not None:
                apt_payload = cached_apt_ro
                apt_policy_out = compute_method_policy_output(
                    outer_rows,
                    outer_scores,
                    method_payload=apt_payload,
                    protocol_id=self.config.protocol_id,
                )

        # ── Stage 3: Standalone LTT (resumable by ltt evaluation_protocol_fingerprint) ─
        ltt_art_path = self.ltt_dir / "ltt_result.json"
        ltt_fp_map = ltt_id.to_dict()
        ltt_reused = False
        ltt_payload: dict[str, Any] | None = None
        ltt_policy_out = None

        if "ltt" in active_methods:
            if resume:
                ok_ltt, cached_ltt = can_resume_verified_json_artifact(
                    ltt_art_path, expected_fingerprints=ltt_fp_map
                )
                if ok_ltt and cached_ltt is not None and self._method_companions_verified(self.ltt_dir, ltt_fp_map):
                    ltt_reused = True
                    ltt_payload = cached_ltt

            if ltt_payload is None:
                ltt_selector = LearnThenTestThresholdSelector(self.config.ltt)
                ref_scores_for_grid = (
                    inner_val_scores
                    if self.config.ltt.grid_mode == "disjoint_reference_quantiles"
                    else None
                )
                ref_wids_for_grid = (
                    [r.window_id for r in inner_val_rows]
                    if self.config.ltt.grid_mode == "disjoint_reference_quantiles"
                    else ()
                )
                ltt_sel: LTTResult = ltt_selector.select(
                    thresh_rows,
                    scores=thresh_scores,
                    selection_role=thresh_role_label,
                    calibrator_method=calibrator.method,
                    calibrator_fit_window_ids=(
                        calibrator.fitted_window_ids
                        if calibrator.method in PARAMETRIC_CALIBRATION_METHODS
                        else ()
                    ),
                    disjoint_reference_scores=ref_scores_for_grid,
                    disjoint_reference_window_ids=ref_wids_for_grid,
                )
                ltt_outer_eval = evaluate_clinical_predictions(
                    outer_rows,
                    outer_scores,
                    events=outer_events,
                    alarm_policy_config=ltt_sel.alarm_policy_config,
                    protocol_id=self.config.protocol_id,
                    preictal_horizon_s=self.config.preictal_horizon_s,
                    sph_s=self.config.sph_s,
                    window_ranking_sph_mode=self.config.window_ranking_sph_mode,
                    multi_seizure_horizon_policy=self.config.multi_seizure_horizon_policy,
                )
                ltt_calib_diag = evaluate_clinical_predictions(
                    thresh_rows,
                    thresh_scores,
                    events=calib_events,
                    alarm_policy_config=ltt_sel.alarm_policy_config,
                    protocol_id=self.config.protocol_id,
                    preictal_horizon_s=self.config.preictal_horizon_s,
                    sph_s=self.config.sph_s,
                    window_ranking_sph_mode=self.config.window_ranking_sph_mode,
                    multi_seizure_horizon_policy=self.config.multi_seizure_horizon_policy,
                )
                ltt_payload = sanitize_json_value(
                    {
                        "schema_version": EVALUATION_SCHEMA_VERSION,
                        "method": "ltt",
                        "identity": ltt_id.to_dict(),
                        "threshold_selection": ltt_sel.to_dict(),
                        "outer_test_evaluation": ltt_outer_eval,
                        "calibration_diagnostic_evaluation": ltt_calib_diag,
                    }
                )
                ltt_policy_out = compute_method_policy_output(
                    outer_rows,
                    outer_scores,
                    method_payload=ltt_payload,
                    protocol_id=self.config.protocol_id,
                )
                write_verified_json_artifact(ltt_art_path, ltt_payload, identity_fingerprints=ltt_fp_map)
                write_method_metrics_json(self.ltt_dir / "metrics.json", ltt_payload, identity_fingerprints=ltt_fp_map)
                write_event_ledger_csv(
                    self.ltt_dir / "event_ledger.csv",
                    ltt_payload["outer_test_evaluation"]["event_ledger"],
                    identity_fingerprints=ltt_fp_map,
                )
                write_alarm_episode_ledger_csv(
                    self.ltt_dir / "alarm_episode_ledger.csv",
                    ltt_payload["outer_test_evaluation"]["alarm_episode_ledger"],
                    identity_fingerprints=ltt_fp_map,
                )
                write_alarm_sequence_npz(
                    self.ltt_dir / "alarm_sequence.npz",
                    outer_rows,
                    outer_scores,
                    ltt_policy_out,
                    identity_fingerprints=ltt_fp_map,
                )
            else:
                ltt_policy_out = compute_method_policy_output(
                    outer_rows,
                    outer_scores,
                    method_payload=ltt_payload,
                    protocol_id=self.config.protocol_id,
                )
        elif ltt_art_path.is_file():
            # Read-only load of pre-existing verified LTT tree without touching/overwriting `ltt/`!
            ok_ltt_ro, cached_ltt_ro = can_resume_verified_json_artifact(
                ltt_art_path, expected_fingerprints=ltt_fp_map
            )
            if ok_ltt_ro and cached_ltt_ro is not None:
                ltt_payload = cached_ltt_ro
                ltt_policy_out = compute_method_policy_output(
                    outer_rows,
                    outer_scores,
                    method_payload=ltt_payload,
                    protocol_id=self.config.protocol_id,
                )

        # ── Stage 3b: Standalone LTT-Heuristic (non-overwriting `ltt_heuristic/` tree) ──
        ltt_heur_art_path = self.ltt_heuristic_dir / "ltt_heuristic_result.json"
        ltt_heur_fp_map = ltt_heur_id.to_dict()
        ltt_heur_reused = False
        ltt_heur_payload: dict[str, Any] | None = None

        if "ltt_heuristic" in active_methods:
            if resume:
                ok_lh, cached_lh = can_resume_verified_json_artifact(
                    ltt_heur_art_path, expected_fingerprints=ltt_heur_fp_map
                )
                if (
                    ok_lh
                    and cached_lh is not None
                    and self._method_companions_verified(self.ltt_heuristic_dir, ltt_heur_fp_map)
                ):
                    ltt_heur_reused = True
                    ltt_heur_payload = cached_lh

            if ltt_heur_payload is None:
                ltt_heur_selector = LearnThenTestThresholdSelector(ltt_heur_cfg)
                ref_scores_h = (
                    inner_val_scores
                    if ltt_heur_cfg.grid_mode == "disjoint_reference_quantiles"
                    else None
                )
                ref_wids_h = (
                    [r.window_id for r in inner_val_rows]
                    if ltt_heur_cfg.grid_mode == "disjoint_reference_quantiles"
                    else ()
                )
                ltt_heur_sel: LTTResult = ltt_heur_selector.select(
                    thresh_rows,
                    scores=thresh_scores,
                    selection_role=thresh_role_label,
                    calibrator_method=calibrator.method,
                    calibrator_fit_window_ids=(
                        calibrator.fitted_window_ids
                        if calibrator.method in PARAMETRIC_CALIBRATION_METHODS
                        else ()
                    ),
                    disjoint_reference_scores=ref_scores_h,
                    disjoint_reference_window_ids=ref_wids_h,
                )
                if ltt_heur_sel.status == "CERTIFIED_CANDIDATE_FOUND":
                    raise RuntimeError(
                        "Invariant violation: ltt_heuristic must NEVER emit CERTIFIED_CANDIDATE_FOUND."
                    )
                ltt_heur_outer_eval = evaluate_clinical_predictions(
                    outer_rows,
                    outer_scores,
                    events=outer_events,
                    alarm_policy_config=ltt_heur_sel.alarm_policy_config,
                    protocol_id=self.config.protocol_id,
                    preictal_horizon_s=self.config.preictal_horizon_s,
                    sph_s=self.config.sph_s,
                    window_ranking_sph_mode=self.config.window_ranking_sph_mode,
                    multi_seizure_horizon_policy=self.config.multi_seizure_horizon_policy,
                )
                ltt_heur_calib_diag = evaluate_clinical_predictions(
                    thresh_rows,
                    thresh_scores,
                    events=calib_events,
                    alarm_policy_config=ltt_heur_sel.alarm_policy_config,
                    protocol_id=self.config.protocol_id,
                    preictal_horizon_s=self.config.preictal_horizon_s,
                    sph_s=self.config.sph_s,
                    window_ranking_sph_mode=self.config.window_ranking_sph_mode,
                    multi_seizure_horizon_policy=self.config.multi_seizure_horizon_policy,
                )
                ltt_heur_sel_dict = ltt_heur_sel.to_dict()
                ltt_heur_payload = sanitize_json_value(
                    {
                        "schema_version": EVALUATION_SCHEMA_VERSION,
                        "method": "ltt_heuristic",
                        "selection_status": ltt_heur_sel_dict["status"],
                        "statistical_guarantee_status": ltt_heur_sel_dict["guarantee_status"],
                        "identity": ltt_heur_id.to_dict(),
                        "threshold_selection": ltt_heur_sel_dict,
                        "outer_test_evaluation": ltt_heur_outer_eval,
                        "calibration_diagnostic_evaluation": ltt_heur_calib_diag,
                    }
                )
                ltt_heur_policy_out = compute_method_policy_output(
                    outer_rows,
                    outer_scores,
                    method_payload=ltt_heur_payload,
                    protocol_id=self.config.protocol_id,
                )
                write_verified_json_artifact(
                    ltt_heur_art_path, ltt_heur_payload, identity_fingerprints=ltt_heur_fp_map
                )
                write_method_metrics_json(
                    self.ltt_heuristic_dir / "metrics.json",
                    ltt_heur_payload,
                    identity_fingerprints=ltt_heur_fp_map,
                )
                write_event_ledger_csv(
                    self.ltt_heuristic_dir / "event_ledger.csv",
                    ltt_heur_payload["outer_test_evaluation"]["event_ledger"],
                    identity_fingerprints=ltt_heur_fp_map,
                )
                write_alarm_episode_ledger_csv(
                    self.ltt_heuristic_dir / "alarm_episode_ledger.csv",
                    ltt_heur_payload["outer_test_evaluation"]["alarm_episode_ledger"],
                    identity_fingerprints=ltt_heur_fp_map,
                )
                write_alarm_sequence_npz(
                    self.ltt_heuristic_dir / "alarm_sequence.npz",
                    outer_rows,
                    outer_scores,
                    ltt_heur_policy_out,
                    identity_fingerprints=ltt_heur_fp_map,
                )
        elif ltt_heur_art_path.is_file():
            ok_lh_ro, cached_lh_ro = can_resume_verified_json_artifact(
                ltt_heur_art_path, expected_fingerprints=ltt_heur_fp_map
            )
            if ok_lh_ro and cached_lh_ro is not None:
                ltt_heur_payload = cached_lh_ro

        # ── Stage 4: Comparison, Legacy v17 Audit Diff & Headless Figures ─────
        cmp_art_path = self.cmp_dir / "comparison_report.json"
        cmp_fp_map: dict[str, str] = {
            "apt_evaluation_protocol_fingerprint": apt_id.evaluation_protocol_fingerprint,
            "ltt_evaluation_protocol_fingerprint": ltt_id.evaluation_protocol_fingerprint,
            "run_legacy_v17_comparator": str(bool(self.config.run_legacy_v17_comparator)),
        }
        if ltt_heur_payload is not None:
            cmp_fp_map["ltt_heuristic_evaluation_protocol_fingerprint"] = (
                ltt_heur_id.evaluation_protocol_fingerprint
            )

        legacy_v17_apt_diff: dict[str, Any] | None = None
        if self.config.run_legacy_v17_comparator and apt_payload is not None:
            apt_thr_raw = apt_payload["threshold_selection"]["selected_score_threshold"]
            if apt_thr_raw == "inf" or apt_thr_raw is None:
                v17_thr_on = float("inf")
                v17_thr_off = float(self.config.legacy_v17_thr_off_min)
            else:
                v17_thr_on = max(float(apt_thr_raw), float(self.config.legacy_v17_thr_off_min) + 0.01)
                inter_th = np.asarray(
                    [
                        thresh_scores[i]
                        for i, r in enumerate(thresh_rows)
                        if r.label_class == "interictal"
                    ],
                    dtype=np.float64,
                )
                pct_on = float(np.clip(100.0 - self.config.apt.interictal_fa_pct, 0.5, 99.5))
                pct_off = float(
                    np.clip(pct_on - self.config.legacy_v17_relative_pct_margin, 0.5, pct_on - 0.01)
                )
                raw_off = (
                    float(np.percentile(inter_th, pct_off))
                    if len(inter_th) > 0
                    else float(self.config.legacy_v17_thr_off_min)
                )
                v17_thr_off = float(
                    np.clip(raw_off, self.config.legacy_v17_thr_off_min, v17_thr_on - 0.01)
                )
            legacy_v17_apt_diff = evaluate_legacy_v17_reference(
                outer_rows,
                outer_scores,
                thr_on=v17_thr_on,
                thr_off=v17_thr_off,
                sph_s=self.config.sph_s,
                fp_window_s=self.config.apt.fp_window_s,
                suppression_s=self.config.apt.suppression_s,
                step_s=self.config.step_s,
                phase04_reference=apt_payload["outer_test_evaluation"],
            )

        summary_keys = (
            "n_events",
            "tp",
            "fn_late",
            "fn_miss",
            "sensitivity",
            "clopper_pearson_95_ci",
            "fa_episodes",
            "actual_monitored_hours",
            "interictal_exposure_hours",
            "alarm_eligible_interictal_hours",
            "far_per_h",
            "far_eligible_per_h",
            "tiw_interictal",
            "tiw_overall",
            "median_warning_time_s",
            "roc_auc",
            "average_precision",
            "pr_auc_trapezoidal",
            "snyder_chance_tests",
        )
        apt_summary_out = (
            {k: apt_payload["outer_test_evaluation"].get(k) for k in summary_keys}
            if apt_payload is not None
            else None
        )
        ltt_summary_out = (
            {
                "status": ltt_payload["threshold_selection"].get("status"),
                "guarantee_status": ltt_payload["threshold_selection"]["guarantee_status"],
                "deployment_validity": ltt_payload["threshold_selection"].get("deployment_validity"),
                "statistical_assumptions_met": ltt_payload["threshold_selection"].get(
                    "statistical_assumptions_met"
                ),
                "fst_candidate_threshold": ltt_payload["threshold_selection"].get(
                    "fst_candidate_threshold"
                ),
                "abstained": ltt_payload["threshold_selection"]["abstained"],
                **{k: ltt_payload["outer_test_evaluation"].get(k) for k in summary_keys},
            }
            if ltt_payload is not None
            else None
        )

        ltt_heur_summary_out = (
            {
                "status": ltt_heur_payload["threshold_selection"].get("status"),
                "selection_status": ltt_heur_payload["threshold_selection"].get("status"),
                "guarantee_status": ltt_heur_payload["threshold_selection"]["guarantee_status"],
                "statistical_guarantee_status": ltt_heur_payload["threshold_selection"]["guarantee_status"],
                "deployment_validity": ltt_heur_payload["threshold_selection"].get("deployment_validity"),
                "statistical_assumptions_met": ltt_heur_payload["threshold_selection"].get(
                    "statistical_assumptions_met"
                ),
                "fst_candidate_threshold": ltt_heur_payload["threshold_selection"].get(
                    "fst_candidate_threshold"
                ),
                "abstained": ltt_heur_payload["threshold_selection"]["abstained"],
                **{k: ltt_heur_payload["outer_test_evaluation"].get(k) for k in summary_keys},
            }
            if ltt_heur_payload is not None
            else None
        )

        cmp_dict: dict[str, Any] = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "patient_id": bundle.patient_id,
            "fold_id": int(bundle.fold_id),
            "protocol_id": self.config.protocol_id,
            "active_methods": list(active_methods),
            "calibration_summary": cal_payload["calibrator"],
            "apt_outer_test_summary": apt_summary_out,
            "ltt_outer_test_summary": ltt_summary_out,
            "legacy_v17_comparator": legacy_v17_apt_diff,
        }
        if ltt_heur_summary_out is not None:
            cmp_dict["ltt_heuristic_outer_test_summary"] = ltt_heur_summary_out
        cmp_payload = sanitize_json_value(cmp_dict)
        cmp_receipt = write_verified_json_artifact(
            cmp_art_path, cmp_payload, identity_fingerprints=cmp_fp_map
        )

        figure_receipts = render_evaluation_figures(
            self.fig_dir,
            patient_id=bundle.patient_id,
            fold_id=int(bundle.fold_id),
            protocol_id=self.config.protocol_id,
            outer_rows=outer_rows,
            outer_scores=outer_scores,
            calibrator_summary=cal_payload["calibrator"],
            window_ranking_sph_mode=self.config.window_ranking_sph_mode,
            preictal_horizon_s=self.config.preictal_horizon_s,
            sph_s=self.config.sph_s,
            outer_events=outer_events,
            apt_payload=apt_payload,
            apt_policy_out=apt_policy_out,
            ltt_payload=ltt_payload,
            ltt_policy_out=ltt_policy_out,
        )

        resumed_map: dict[str, bool] = {
            "calibration": cal_reused,
            "apt": apt_reused,
            "ltt": ltt_reused,
        }
        if "ltt_heuristic" in active_methods or ltt_heur_payload is not None:
            resumed_map["ltt_heuristic"] = ltt_heur_reused

        append_evaluation_log_jsonl(
            self.log_path,
            "subartifacts_and_figures_ready",
            {
                "active_methods": list(active_methods),
                "resumed_subartifacts": resumed_map,
                "figures_generated": sorted(figure_receipts.keys()),
                "comparison_sha256": cmp_receipt["sha256"],
            },
        )

        # ── Stage 5: Inventory ALL files, commit `evaluation_manifest.json` LAST, then Durable Sync ─
        files_inventory = collect_evaluation_files_inventory(self.eval_root)
        manifest_path = self.eval_root / "evaluation_manifest.json"
        subartifacts_map: dict[str, Any] = {
            "effective_config": self.effective_cfg_path.relative_to(self.eval_root).as_posix(),
            "evaluation_log": self.log_path.relative_to(self.eval_root).as_posix(),
            "calibration": cal_art_path.relative_to(self.eval_root).as_posix(),
            "comparison": cmp_art_path.relative_to(self.eval_root).as_posix(),
            "figures": sorted(figure_receipts.keys()),
        }
        if apt_payload is not None and apt_art_path.is_file():
            subartifacts_map["apt"] = apt_art_path.relative_to(self.eval_root).as_posix()
        if ltt_payload is not None and ltt_art_path.is_file():
            subartifacts_map["ltt"] = ltt_art_path.relative_to(self.eval_root).as_posix()
        if ltt_heur_payload is not None and ltt_heur_art_path.is_file():
            subartifacts_map["ltt_heuristic"] = ltt_heur_art_path.relative_to(self.eval_root).as_posix()

        identities_map: dict[str, Any] = {
            "apt": apt_id.to_dict(),
            "ltt": ltt_id.to_dict(),
        }
        if "ltt_heuristic" in active_methods or ltt_heur_payload is not None:
            identities_map["ltt_heuristic"] = ltt_heur_id.to_dict()

        pred_art_id = (
            dict(bundle.manifest.get("artifact_identity") or {})
            if isinstance(bundle.manifest, Mapping)
            else {}
        )
        sem_fields = resolve_preprocessing_semantic_fields(
            bundle.manifest if isinstance(bundle.manifest, Mapping) else None,
            fallback_branch=bundle.branch,
            fallback_effective_config=effective_config_dict,
        )
        manifest_payload = sanitize_json_value(
            {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "evaluation_implementation_version": EVALUATION_IMPLEMENTATION_VERSION,
                "completed": True,
                "status": "COMPLETE",
                "patient_id": bundle.patient_id,
                "fold_id": int(bundle.fold_id),
                "model_id": bundle.model_id,
                "model_fingerprint": pred_art_id.get("model_fingerprint"),
                "branch": bundle.branch,
                "branch_mode": sem_fields["branch_mode"],
                "filter_causality": sem_fields["filter_causality"],
                "temporal_sfreq_hz": sem_fields["temporal_sfreq_hz"],
                "broadband_decimate_256_to_128hz": sem_fields["broadband_decimate_256_to_128hz"],
                "experiment_id": bundle.experiment_id,
                "seed": int(bundle.seed),
                "protocol_id": self.config.protocol_id,
                "active_methods": list(active_methods),
                "dataset_fingerprint": bundle.dataset_fingerprint,
                "split_fingerprint": bundle.split_fingerprint,
                "preprocessing_fingerprint": pred_art_id.get("preprocessing_fingerprint"),
                "preprocessing_semantic_spec": sem_fields["preprocessing_semantic_spec"],
                "preprocessing_semantic_fingerprint": sem_fields["preprocessing_semantic_fingerprint"],
                "inference_policy_fingerprint": pred_art_id.get("inference_policy_fingerprint"),
                "representation_mode": sem_fields["representation_mode"],
                "checkpoint_fingerprint": bundle.checkpoint_fingerprint,
                "prediction_bundle_fingerprint": bundle.prediction_bundle_fingerprint,
                "identities": identities_map,
                "resumed_subartifacts": resumed_map,
                "subartifacts": subartifacts_map,
                "files": files_inventory,
                "comparison_sha256": cmp_receipt["sha256"],
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        write_json_atomic(manifest_path, manifest_payload)

        durable_sync_receipt = sync_evaluation_tree_durable(
            self.eval_root,
            self.durable_sync,
            files_inventory=files_inventory,
        )
        summary_markdown = format_evaluation_summary_markdown(
            bundle=bundle,
            calibration_payload=cal_payload,
            apt_payload=apt_payload,
            ltt_payload=ltt_payload,
            ltt_heuristic_payload=ltt_heur_payload,
            comparison_payload=cmp_payload,
            total_protocol_folds=total_protocol_folds,
        )

        return {
            "manifest_path": str(manifest_path),
            "manifest": manifest_payload,
            "calibration": cal_payload,
            "apt": apt_payload,
            "ltt": ltt_payload,
            "ltt_heuristic": ltt_heur_payload,
            "comparison": cmp_payload,
            "figures": figure_receipts,
            "durable_sync": durable_sync_receipt,
            "summary_markdown": summary_markdown,
        }
