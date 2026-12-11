#!/usr/bin/env python
"""Canonical Phase 04 Clinical Evaluation & Stage-4 LTT Monte Carlo Stress-Suite CLI.

Supports three clean operational modes:
  1. Single-fold clinical evaluation on a validated 23-column streaming prediction directory:
       python scripts/run_evaluation.py \\
           --config configs/phase04_evaluation.yaml \\
           --predictions-dir artifacts/phase03/predictions/fold_0_seed_42 \\
           --fold 0 --output-dir artifacts/phase04/runs/fold_0_seed_42
  2. Multi-fold pooled clinical aggregation (event- & exposure-weighted, never naive cluster mean):
       python scripts/run_evaluation.py \\
           --aggregate-eval-dirs dir_fold0 dir_fold1 ... --output-dir artifacts/phase04/pooled
  3. Stage-4 LTT Monte Carlo statistical stress suite across 6 dependence regimes:
       python scripts/run_evaluation.py \\
           --run-ltt-stress-suite --config configs/phase04_evaluation.yaml \\
           --output-dir artifacts/phase04/stress_suite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.manifest import read_seizure_events_csv
from src.evaluation.apt import APTConfig
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig, run_ltt_statistical_stress_suite
from src.evaluation.metrics import validate_and_aggregate_fold_directories
from src.evaluation.validator import (
    EVALUATION_SCHEMA_VERSION,
    PredictionBundleValidator,
    sanitize_json_value,
    write_verified_json_artifact,
)
from src.training.split_reader import CanonicalSplitReader


def _resolve_path(raw: str | Path, *, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation config YAML not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Evaluation config '{path}' must decode to a top-level mapping.")
    return raw


def _build_eval_config_from_yaml(
    raw_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> Phase04EvaluationConfig:
    proto = dict(raw_cfg.get("protocol", {}))
    cal = dict(raw_cfg.get("calibration", {}))
    thr = dict(raw_cfg.get("threshold_selection", {}))
    pol = dict(raw_cfg.get("alarm_policy", {}))
    apt_d = dict(raw_cfg.get("apt", {}))
    ltt_d = dict(raw_cfg.get("ltt", {}))
    leg = dict(raw_cfg.get("legacy_comparator", {}))

    protocol_id = str(args.protocol or proto.get("protocol_id", "A1")).strip().upper()
    step_s = float(proto.get("step_s", pol.get("step_s", 5.0)))
    window_s = float(proto.get("window_s", 10.0))
    reset_on_rec = protocol_id == "A0"

    apt_cfg = APTConfig(
        interictal_fa_pct=float(
            args.apt_fa_pct if args.apt_fa_pct is not None else apt_d.get("interictal_fa_pct", 3.0)
        ),
        min_interictal_samples=int(apt_d.get("min_interictal_samples", 30)),
        tie_policy=str(apt_d.get("tie_policy", "abstain_on_upper_ceiling_collapse")),
        fp_thr_on=float(pol.get("fp_thr_on", 0.50)),
        fp_thr_off=float(pol.get("fp_thr_off", 0.25)),
        fp_window_s=float(pol.get("fp_window_s", 60.0)),
        step_s=step_s,
        suppression_s=float(pol.get("suppression_s", 900.0)),
        suppression_anchor=str(pol.get("suppression_anchor", "post_deactivation")),
        gap_factor=float(pol.get("gap_factor", 1.5)),
        fp_warmup_policy=str(pol.get("fp_warmup_policy", "fixed_denominator")),
        reset_on_record_boundary=reset_on_rec,
    )

    allow_heur_ltt = (
        bool(args.ltt_allow_heuristic_fallback)
        if args.ltt_allow_heuristic_fallback is not None
        else bool(ltt_d.get("allow_heuristic_fallback", False))
    )
    assume_exch_ltt = (
        bool(args.ltt_assume_verified_exchangeable)
        if args.ltt_assume_verified_exchangeable is not None
        else bool(ltt_d.get("assume_verified_exchangeable_sampling", False))
    )
    partial_blk_policy = str(
        args.ltt_partial_block_policy or ltt_d.get("partial_block_policy", "drop_under_min_fraction")
    )

    ltt_cfg = LTTConfig(
        alpha=float(args.ltt_alpha if args.ltt_alpha is not None else ltt_d.get("alpha", 0.03)),
        delta=float(args.ltt_delta if args.ltt_delta is not None else ltt_d.get("delta", 0.10)),
        pvalue_mode=str(args.ltt_pvalue_mode or ltt_d.get("pvalue_mode", "exact_binomial_tail")),
        observation_unit=str(args.ltt_unit or ltt_d.get("observation_unit", "contiguous_block")),
        block_duration_s=float(ltt_d.get("block_duration_s", 900.0)),
        block_loss_aggregation=str(ltt_d.get("block_loss_aggregation", "auto")),
        grid_mode=str(ltt_d.get("grid_mode", "fixed_uniform")),
        grid_size=int(ltt_d.get("grid_size", 201)),
        window_s=window_s,
        step_s=step_s,
        gap_factor=float(pol.get("gap_factor", 1.5)),
        autocorr_warning_threshold=float(ltt_d.get("autocorr_warning_threshold", 0.10)),
        ljung_box_alpha=float(ltt_d.get("ljung_box_alpha", 0.05)),
        allow_heuristic_fallback=allow_heur_ltt,
        assume_verified_exchangeable_sampling=assume_exch_ltt,
        partial_block_policy=partial_blk_policy,
        min_block_duration_fraction=float(ltt_d.get("min_block_duration_fraction", 0.5)),
        fp_thr_on=float(pol.get("fp_thr_on", 0.50)),
        fp_thr_off=float(pol.get("fp_thr_off", 0.25)),
        fp_window_s=float(pol.get("fp_window_s", 60.0)),
        suppression_s=float(pol.get("suppression_s", 900.0)),
        suppression_anchor=str(pol.get("suppression_anchor", "post_deactivation")),
        fp_warmup_policy=str(pol.get("fp_warmup_policy", "fixed_denominator")),
        reset_on_record_boundary=reset_on_rec,
    )

    return Phase04EvaluationConfig(
        protocol_id=protocol_id,
        preictal_horizon_s=float(proto.get("preictal_horizon_s", 1800.0)),
        sph_s=float(proto.get("sph_s", 60.0)),
        window_s=window_s,
        step_s=step_s,
        window_ranking_sph_mode=str(proto.get("window_ranking_sph_mode", "exclude")),
        multi_seizure_horizon_policy=str(
            proto.get("multi_seizure_horizon_policy", "consume_earliest_unpredicted")
        ),
        calibration_method=str(args.calibration_method or cal.get("method", "temperature_scaling")),
        calibration_fit_role=str(args.calibration_fit_role or cal.get("fit_role", "inner_validation")),
        calibration_sph_mode=str(cal.get("sph_mode", "exclude")),
        calibration_min_class_n=int(cal.get("min_class_n", 30)),
        calibration_min_range=float(cal.get("min_calibrated_range", 0.05)),
        calibration_t_min=float(cal.get("t_min", 0.05)),
        calibration_t_max=float(cal.get("t_max", 20.0)),
        calibration_contiguous_fit_fraction=float(cal.get("contiguous_fit_fraction", 0.5)),
        threshold_selection_role=str(thr.get("role", "calibration")),
        apt=apt_cfg,
        ltt=ltt_cfg,
        run_legacy_v17_comparator=bool(leg.get("enabled", True)) and (not bool(args.no_legacy_comparator)),
        legacy_v17_relative_pct_margin=float(leg.get("relative_pct_margin", 2.0)),
        legacy_v17_thr_off_min=float(leg.get("thr_off_min", 0.05)),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 04 Clinical Seizure Prediction Evaluation, Calibration, APT, LTT & Stress Suite CLI"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "phase04_evaluation.yaml",
        help="Path to Phase 04 locked evaluation YAML config.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for evaluation artifacts.")

    # Single-fold real prediction evaluation options
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=None,
        help="Directory containing validated 23-column predictions (.npz/.csv/.jsonl + manifest).",
    )
    parser.add_argument("--fold", type=int, default=0, help="Canonical fold ID to reconcile & evaluate.")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Override split manifest JSON path.")
    parser.add_argument("--records-json", type=Path, default=None, help="Override patient records JSON path.")
    parser.add_argument("--events-csv", type=Path, default=None, help="Override patient seizure events CSV path.")
    parser.add_argument("--protocol", type=str, choices=["A0", "A1"], default=None, help="Override protocol_id.")
    parser.add_argument(
        "--calibration-method",
        type=str,
        choices=["raw_urgency", "monotonic_platt", "temperature_scaling"],
        default=None,
        help="Override calibration method.",
    )
    parser.add_argument(
        "--calibration-fit-role",
        type=str,
        choices=["inner_validation", "calibration_contiguous_fit"],
        default=None,
        help="Override calibrator fit role (NEVER outer_test).",
    )
    parser.add_argument("--apt-fa-pct", type=float, default=None, help="Override APT interictal exceedance percent.")
    parser.add_argument("--ltt-alpha", type=float, default=None, help="Override LTT target risk alpha.")
    parser.add_argument("--ltt-delta", type=float, default=None, help="Override LTT FWER delta.")
    parser.add_argument(
        "--ltt-unit",
        type=str,
        choices=["contiguous_block", "window_naive_iid"],
        default=None,
        help="Override LTT risk-testing observation unit.",
    )
    parser.add_argument(
        "--ltt-pvalue-mode",
        type=str,
        choices=["exact_binomial_tail", "hoeffding_bentkus"],
        default=None,
        help="Override LTT p-value formula.",
    )
    parser.add_argument(
        "--ltt-allow-heuristic-fallback",
        dest="ltt_allow_heuristic_fallback",
        action="store_true",
        default=None,
        help="Allow uncertified heuristic LTT candidate selection when statistical assumptions are violated.",
    )
    parser.add_argument(
        "--ltt-assume-verified-exchangeable",
        dest="ltt_assume_verified_exchangeable",
        action="store_true",
        default=None,
        help="Explicitly declare verified exchangeable sampling (ONLY for synthetic/randomized benchmarks).",
    )
    parser.add_argument(
        "--ltt-partial-block-policy",
        type=str,
        choices=["drop_under_min_fraction", "retain_all_with_warning"],
        default=None,
        help="Policy for partial trailing contiguous LTT blocks.",
    )
    parser.add_argument(
        "--no-legacy-comparator",
        action="store_true",
        help="Disable legacy pipeline_3e_v17 comparator diff.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="apt,ltt",
        help="Comma-separated threshold methods to run (subset of 'apt,ltt,ltt_heuristic'; default 'apt,ltt').",
    )
    parser.add_argument(
        "--sph-mode",
        type=str,
        choices=["countdown", "plateau", "exclude"],
        default=None,
        help="Override expected inference sph_mode when validating prediction windows.",
    )
    parser.add_argument(
        "--durable-sync-dir",
        type=Path,
        default=None,
        help="Optional durable filesystem/Drive mirror directory for verified two-phase evaluation sync.",
    )
    parser.add_argument("--experiment-id", type=str, default=None, help="Optional expected experiment_id guard.")
    parser.add_argument("--patient-id", type=str, default=None, help="Optional expected patient_id guard.")
    parser.add_argument("--branch", type=str, default=None, help="Optional expected branch guard.")
    parser.add_argument("--model-id", type=str, default=None, help="Optional expected model_id guard.")
    parser.add_argument(
        "--summary-markdown-out",
        type=Path,
        default=None,
        help="Optional file path to write the formatted Markdown evaluation summary tables.",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Resume from verified SHA-256 matching evaluation sub-artifacts (default).",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Force recomputation of all evaluation sub-artifacts.",
    )

    # Multi-fold pooling mode
    parser.add_argument(
        "--aggregate-eval-dirs",
        type=Path,
        nargs="+",
        default=None,
        help="List of completed per-fold evaluation output directories to pool across folds.",
    )
    parser.add_argument(
        "--require-full-patient",
        action="store_true",
        default=False,
        help="Fail closed during --aggregate-eval-dirs if any canonical fold or seizure event is missing.",
    )
    parser.add_argument(
        "--expected-experiment-family",
        type=str,
        default=None,
        help="Optional experiment_id prefix family allowed across folds during multi-fold aggregation.",
    )
    parser.add_argument(
        "--compute-pooled-oof-ranking",
        action="store_true",
        default=False,
        help="Also compute diagnostic out-of-fold pooled ROC/AP/PR-AUC (with scale-heterogeneity warning).",
    )

    # Stage-4 LTT Monte Carlo stress-suite mode
    parser.add_argument(
        "--run-ltt-stress-suite",
        action="store_true",
        help="Run Stage-4 LTT Monte Carlo stress suite across all 6 statistical dependence regimes.",
    )
    parser.add_argument("--stress-trials", type=int, default=None, help="Monte Carlo trials per regime.")
    parser.add_argument("--stress-samples", type=int, default=None, help="Calibration samples per trial.")
    parser.add_argument("--stress-alpha", type=float, default=None, help="Stress suite target risk alpha.")
    parser.add_argument("--stress-delta", type=float, default=None, help="Stress suite FWER budget delta.")
    parser.add_argument(
        "--stress-pvalue-mode",
        type=str,
        choices=["exact_binomial_tail", "hoeffding_bentkus"],
        default=None,
        help="Stress suite p-value mode.",
    )
    parser.add_argument("--stress-seed", type=int, default=None, help="Deterministic RNG seed for stress suite.")
    return parser


def _run_aggregate_mode(
    eval_dirs: list[Path],
    output_dir: Path,
    *,
    methods: tuple[str, ...],
    split_reader: CanonicalSplitReader | None,
    require_full_patient: bool,
    expected_experiment_family: str | None,
    compute_pooled_oof_ranking: bool,
) -> dict[str, Any]:
    results_by_method: dict[str, Any] = {}
    for m in methods:
        results_by_method[f"{m}_pooled"] = validate_and_aggregate_fold_directories(
            eval_dirs,
            split_reader=split_reader,
            method=m,
            allow_partial=not require_full_patient,
            require_full_patient=require_full_patient,
            expected_experiment_family=expected_experiment_family,
            compute_pooled_oof_ranking=compute_pooled_oof_ranking,
        )

    payload = sanitize_json_value(
        {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "mode": "multi_fold_pooled_aggregation",
            "methods": list(methods),
            "source_eval_dirs": [str(d) for d in eval_dirs],
            **results_by_method,
        }
    )
    receipt = write_verified_json_artifact(output_dir / "pooled_evaluation_summary.json", payload)
    return {"receipt": receipt, "summary": payload}


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    raw_cfg = _load_yaml_config(args.config)

    if args.run_ltt_stress_suite:
        st_cfg = dict(raw_cfg.get("ltt_stress_suite", {}))
        suite_result = run_ltt_statistical_stress_suite(
            n_trials=int(args.stress_trials if args.stress_trials is not None else st_cfg.get("n_trials", 1000)),
            alpha=float(args.stress_alpha if args.stress_alpha is not None else st_cfg.get("alpha", 0.05)),
            delta=float(args.stress_delta if args.stress_delta is not None else st_cfg.get("delta", 0.10)),
            n_samples=int(
                args.stress_samples if args.stress_samples is not None else st_cfg.get("n_samples", 1000)
            ),
            grid_size=int(st_cfg.get("grid_size", 101)),
            pvalue_mode=str(
                args.stress_pvalue_mode or st_cfg.get("pvalue_mode", "exact_binomial_tail")
            ),
            seed=int(args.stress_seed if args.stress_seed is not None else st_cfg.get("seed", 42)),
        )
        out_path = args.output_dir / "ltt_stress_suite.json"
        receipt = write_verified_json_artifact(out_path, suite_result)
        print(json.dumps({"receipt": receipt, "stress_suite": suite_result}, indent=2, sort_keys=True))
        return 0

    if args.aggregate_eval_dirs:
        paths_cfg = dict(raw_cfg.get("paths", {}))
        proto_cfg = dict(raw_cfg.get("protocol", {}))
        agg_reader: CanonicalSplitReader | None = None
        sm_raw = args.split_manifest or paths_cfg.get("split_manifest")
        rj_raw = args.records_json or paths_cfg.get("records_json")
        ec_raw = args.events_csv or paths_cfg.get("events_csv")
        if sm_raw and rj_raw and ec_raw:
            sm_p = _resolve_path(sm_raw, base=REPO_ROOT)
            rj_p = _resolve_path(rj_raw, base=REPO_ROOT)
            ec_p = _resolve_path(ec_raw, base=REPO_ROOT)
            if sm_p.is_file() and rj_p.is_file() and ec_p.is_file():
                agg_reader = CanonicalSplitReader(
                    split_manifest_path=sm_p,
                    records_manifest_path=rj_p,
                    seizure_events_path=ec_p,
                    window_s=float(proto_cfg.get("window_s", 10.0)),
                    step_s=float(proto_cfg.get("step_s", 5.0)),
                )
        active_methods = Phase04Evaluator._normalize_methods(args.methods)
        agg_out = _run_aggregate_mode(
            list(args.aggregate_eval_dirs),
            args.output_dir,
            methods=active_methods,
            split_reader=agg_reader,
            require_full_patient=bool(args.require_full_patient),
            expected_experiment_family=args.expected_experiment_family,
            compute_pooled_oof_ranking=bool(args.compute_pooled_oof_ranking),
        )
        print(json.dumps(agg_out, indent=2, sort_keys=True))
        return 0

    if args.predictions_dir is None:
        parser.error("Provide --predictions-dir, --aggregate-eval-dirs, or --run-ltt-stress-suite.")

    eval_cfg = _build_eval_config_from_yaml(raw_cfg, args)
    paths_cfg = dict(raw_cfg.get("paths", {}))
    proto_cfg = dict(raw_cfg.get("protocol", {}))

    split_manifest = _resolve_path(
        args.split_manifest or paths_cfg["split_manifest"], base=REPO_ROOT
    )
    records_json = _resolve_path(args.records_json or paths_cfg["records_json"], base=REPO_ROOT)
    events_csv = _resolve_path(args.events_csv or paths_cfg["events_csv"], base=REPO_ROOT)

    reader = CanonicalSplitReader(
        split_manifest_path=split_manifest,
        records_manifest_path=records_json,
        seizure_events_path=events_csv,
        window_s=eval_cfg.window_s,
        step_s=eval_cfg.step_s,
    )
    fold = reader.load_fold(args.fold)
    if fold.protocol_id.upper() != eval_cfg.protocol_id.upper():
        raise ValueError(
            f"Protocol mismatch: split manifest protocol_id={fold.protocol_id!r} "
            f"!= evaluation config protocol_id={eval_cfg.protocol_id!r}."
        )

    seizure_events = read_seizure_events_csv(events_csv)
    expected_roles = ("inner_validation", "calibration", "outer_test")
    inf_sph_mode = str(args.sph_mode or proto_cfg.get("inference_sph_mode", "countdown"))

    bundle = PredictionBundleValidator.validate_directory(
        args.predictions_dir,
        split_fold=fold,
        expected_roles=expected_roles,
        sph_mode=inf_sph_mode,
        verify_checksums=True,
        strict=True,
    )

    for label, exp_val, act_val in (
        ("patient_id", args.patient_id, bundle.patient_id),
        ("branch", args.branch, bundle.branch),
        ("model_id", args.model_id, bundle.model_id),
        ("experiment_id", args.experiment_id, bundle.experiment_id),
    ):
        if exp_val is not None and str(exp_val).strip().lower() != str(act_val).strip().lower():
            raise ValueError(
                f"Fail-closed provenance mismatch on '{label}': CLI expected {exp_val!r} "
                f"!= prediction bundle {act_val!r}."
            )

    active_methods = Phase04Evaluator._normalize_methods(args.methods)
    eff_cfg_dict = {
        **raw_cfg,
        "_resolved_phase04_evaluation": eval_cfg.to_dict(),
        "_active_methods": list(active_methods),
        "_inference_sph_mode": inf_sph_mode,
        "_fold_id": int(args.fold),
        "_patient_id": bundle.patient_id,
        "_experiment_id": bundle.experiment_id,
    }
    total_folds = reader.n_folds

    evaluator = Phase04Evaluator(
        config=eval_cfg,
        output_dir=args.output_dir,
        durable_sync_dir=args.durable_sync_dir,
    )
    result = evaluator.evaluate_bundle(
        bundle,
        seizure_events=seizure_events,
        outer_test_event_ids=fold.role_event_ids["outer_test"],
        calibration_event_ids=fold.role_event_ids["calibration"],
        resume=bool(args.resume),
        methods=active_methods,
        effective_config_dict=eff_cfg_dict,
        total_protocol_folds=total_folds,
    )
    if args.summary_markdown_out is not None:
        args.summary_markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_markdown_out.write_text(result["summary_markdown"] + "\n", encoding="utf-8")
    print(json.dumps(result["manifest"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
