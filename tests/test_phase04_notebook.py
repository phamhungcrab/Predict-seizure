"""Contract & end-to-end nbclient tests for Phase 04 `colab/05_evaluate.ipynb` and artifact exports."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any

import nbformat
import numpy as np
import pytest
from scipy.special import expit
import yaml

from src.data.manifest import write_records_json, write_seizure_events_csv
from src.data.schema import ProtocolId, RecordMetadata, SeizureEvent
from src.data.splits import SplitConfig, generate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from src.evaluation.apt import APTConfig
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig
from src.evaluation.validator import PredictionBundleValidator
from src.preprocessing.drive_sync import assert_zero_secrets_in_payload
from src.training.inference import PREDICTION_COLUMNS_23
from src.training.split_reader import CanonicalSplitReader

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_EVAL_PATH = REPO_ROOT / "colab" / "05_evaluate.ipynb"

MANDATORY_TOP_EVAL_VARS: tuple[str, ...] = (
    "PATIENT",
    "BRANCH",
    "MODEL",
    "EXPERIMENT_ID",
    "SELECTED_FOLDS",
    "SEED",
    "PROTOCOL_ID",
    "THRESHOLD_METHODS",
    "CALIBRATION_METHOD",
    "DRIVE_ROOT",
    "RESUME",
    "AUTO_MOUNT_DRIVE",
    "REPO_URL",
    "REPO_BRANCH",
    "REPO_COMMIT_SHA",
)

WINDOWS_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_synthetic_phase04_workspace(tmp_path: Path) -> dict[str, Any]:
    """Create a deterministic 5-record synthetic patient split + canonical 23-column prediction bundle."""
    rng = np.random.default_rng(404)
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    for idx in range(5):
        rec_id = f"p04_rec_{idx + 1:02d}"
        has_sz = idx < 4
        start_h = idx * 3
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id="nb04",
                filename=f"{rec_id}.edf",
                relative_path=f"nb04/{rec_id}.edf",
                byte_size=4096,
                sha256=f"{(idx + 10):064x}",
                edf_start_date="01.01.25",
                edf_start_time=f"{start_h:02d}.00.00",
                edf_start_iso=f"2025-01-01T{start_h:02d}:00:00+00:00",
                n_records=300,
                record_duration_s=1.0,
                edf_duration_s=300.0,
                sampling_rate_hz=256.0,
                n_samples=76800,
                n_raw_channels=4,
                raw_channel_names=("CH0", "CH1", "CH2", "CH3"),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{start_h:02d}:00:00",
                summary_end_time=f"{start_h:02d}:05:00",
                summary_duration_s=300.0,
                duration_mismatch_s=0.0,
                n_canonical_channels=4,
                channel_mapping_id="nb04_4ch_256hz",
            )
        )
        if has_sz:
            events.append(
                SeizureEvent(
                    event_id=f"nb04_sz_{idx + 1:02d}",
                    patient_id="nb04",
                    record_id=rec_id,
                    filename=f"{rec_id}.edf",
                    seizure_index_in_file=1,
                    file_onset_s=240.0,
                    file_offset_s=255.0,
                )
            )

    rec_json = tmp_path / "nb04_records.json"
    ev_csv = tmp_path / "nb04_events.csv"
    write_records_json(rec_json, records)

    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    write_seizure_events_csv(ev_csv, timeline.seizure_events)
    windows = index_windows(
        timeline,
        channel_mapping_id="nb04_4ch_256hz",
        config=LabelingConfig(
            window_s=10.0,
            step_s=5.0,
            preictal_horizon_s=120.0,
            sph_s=20.0,
            post_ictal_s=15.0,
            label_smooth=0.03,
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
        ),
    )
    split_manifest = generate_split_manifest(
        timeline,
        windows,
        SplitConfig(
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
            preictal_horizon_s=120.0,
            sph_s=20.0,
            post_ictal_s=15.0,
            split_seed=42,
        ),
    )
    manifest_json = tmp_path / "nb04_split_manifest_A1.json"
    manifest_json.write_text(json.dumps(split_manifest.to_dict(), indent=2), encoding="utf-8")

    reader = CanonicalSplitReader(
        split_manifest_path=manifest_json,
        records_manifest_path=rec_json,
        seizure_events_path=ev_csv,
        window_s=10.0,
        step_s=5.0,
        label_smooth=0.03,
    )
    fold0 = reader.load_fold(0)

    pred_dir = tmp_path / "predictions" / "fold_0_seed_42"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt_fp = "c" * 64
    exp_id = "nb04_phase04_smoke"

    rows_dicts: list[dict[str, Any]] = []
    for role in ("inner_validation", "calibration", "outer_test"):
        samples = fold0.samples_for_role(role, sph_mode="countdown")
        for s in samples:
            is_pos = s.label_class in ("preictal", "sph")
            logit_v = float(rng.normal(2.1 if is_pos else -2.1, 0.45))
            prob_v = float(expit(logit_v))
            rows_dicts.append(
                {
                    "patient_id": "nb04",
                    "branch": "branch_a",
                    "model_id": "cnn_bilstm",
                    "experiment_id": exp_id,
                    "fold_id": 0,
                    "split_role": role,
                    "seed": 42,
                    "dataset_fingerprint": fold0.dataset_fingerprint,
                    "split_fingerprint": fold0.split_fingerprint,
                    "checkpoint_fingerprint": ckpt_fp,
                    "window_id": s.window_id,
                    "record_id": s.record_id,
                    "segment_id": s.segment_id,
                    "event_id": "" if s.event_id is None else str(s.event_id),
                    "window_start_sample": int(s.start_sample),
                    "window_end_sample": int(s.end_sample),
                    "patient_start_time": float(s.patient_start_time),
                    "window_end_decision_time": float(s.patient_end_time),
                    "continuous_target": float(s.label),
                    "label_class": s.label_class,
                    "tts": "" if s.tts is None or np.isnan(s.tts) else float(s.tts),
                    "raw_logit": logit_v,
                    "raw_prediction": prob_v,
                }
            )

    # Write predictions.csv
    csv_buf = io.StringIO()
    cw = csv.DictWriter(csv_buf, fieldnames=list(PREDICTION_COLUMNS_23), lineterminator="\n")
    cw.writeheader()
    for rd in rows_dicts:
        cw.writerow(rd)
    csv_bytes = csv_buf.getvalue().encode("utf-8")
    (pred_dir / "predictions.csv").write_bytes(csv_bytes)

    # Write predictions.jsonl
    jsonl_lines = []
    for rd in rows_dicts:
        j_row = dict(rd)
        j_row["tts"] = None if rd["tts"] == "" else float(rd["tts"])
        jsonl_lines.append(json.dumps(j_row, sort_keys=True))
    jsonl_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")
    (pred_dir / "predictions.jsonl").write_bytes(jsonl_bytes)

    # Write predictions.npz
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        patient_id=np.array([r["patient_id"] for r in rows_dicts], dtype=np.str_),
        branch=np.array([r["branch"] for r in rows_dicts], dtype=np.str_),
        model_id=np.array([r["model_id"] for r in rows_dicts], dtype=np.str_),
        experiment_id=np.array([r["experiment_id"] for r in rows_dicts], dtype=np.str_),
        fold_id=np.array([int(r["fold_id"]) for r in rows_dicts], dtype=np.int32),
        split_role=np.array([r["split_role"] for r in rows_dicts], dtype=np.str_),
        seed=np.array([int(r["seed"]) for r in rows_dicts], dtype=np.int32),
        dataset_fingerprint=np.array([r["dataset_fingerprint"] for r in rows_dicts], dtype=np.str_),
        split_fingerprint=np.array([r["split_fingerprint"] for r in rows_dicts], dtype=np.str_),
        checkpoint_fingerprint=np.array([r["checkpoint_fingerprint"] for r in rows_dicts], dtype=np.str_),
        window_id=np.array([r["window_id"] for r in rows_dicts], dtype=np.str_),
        record_id=np.array([r["record_id"] for r in rows_dicts], dtype=np.str_),
        segment_id=np.array([r["segment_id"] for r in rows_dicts], dtype=np.str_),
        event_id=np.array([r["event_id"] for r in rows_dicts], dtype=np.str_),
        window_start_sample=np.array([int(r["window_start_sample"]) for r in rows_dicts], dtype=np.int64),
        window_end_sample=np.array([int(r["window_end_sample"]) for r in rows_dicts], dtype=np.int64),
        patient_start_time=np.array([float(r["patient_start_time"]) for r in rows_dicts], dtype=np.float64),
        window_end_decision_time=np.array([float(r["window_end_decision_time"]) for r in rows_dicts], dtype=np.float64),
        continuous_target=np.array([float(r["continuous_target"]) for r in rows_dicts], dtype=np.float64),
        label_class=np.array([r["label_class"] for r in rows_dicts], dtype=np.str_),
        tts=np.array(
            [float("nan") if r["tts"] == "" else float(r["tts"]) for r in rows_dicts],
            dtype=np.float64,
        ),
        raw_logit=np.array([float(r["raw_logit"]) for r in rows_dicts], dtype=np.float64),
        raw_prediction=np.array([float(r["raw_prediction"]) for r in rows_dicts], dtype=np.float64),
    )
    npz_bytes = npz_buf.getvalue()
    (pred_dir / "predictions.npz").write_bytes(npz_bytes)

    pred_manifest = {
        "schema_version": "1.1.0",
        "completed": True,
        "status": "COMPLETE",
        "patient_id": "nb04",
        "fold_id": 0,
        "experiment_id": exp_id,
        "n_rows_total": len(rows_dicts),
        "checkpoint_fingerprint": ckpt_fp,
        "files": {
            "predictions.csv": {"byte_size": len(csv_bytes), "sha256": _sha256_bytes(csv_bytes)},
            "predictions.jsonl": {"byte_size": len(jsonl_bytes), "sha256": _sha256_bytes(jsonl_bytes)},
            "predictions.npz": {"byte_size": len(npz_bytes), "sha256": _sha256_bytes(npz_bytes)},
        },
    }
    (pred_dir / "predictions_manifest.sha256.json").write_text(
        json.dumps(pred_manifest, indent=2),
        encoding="utf-8",
    )

    eval_yaml = tmp_path / "nb04_phase04_eval.yaml"
    eval_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0.0",
                "paths": {
                    "split_manifest": str(manifest_json),
                    "records_json": str(rec_json),
                    "events_csv": str(ev_csv),
                },
                "protocol": {
                    "protocol_id": "A1",
                    "preictal_horizon_s": 120.0,
                    "sph_s": 20.0,
                    "window_s": 10.0,
                    "step_s": 5.0,
                    "inference_sph_mode": "countdown",
                    "window_ranking_sph_mode": "exclude",
                },
                "calibration": {
                    "method": "temperature_scaling",
                    "fit_role": "inner_validation",
                    "sph_mode": "exclude",
                    "min_class_n": 5,
                    "min_calibrated_range": 0.02,
                },
                "threshold_selection": {"role": "calibration"},
                "alarm_policy": {
                    "fp_thr_on": 0.50,
                    "fp_thr_off": 0.25,
                    "fp_window_s": 20.0,
                    "step_s": 5.0,
                    "suppression_s": 30.0,
                    "suppression_anchor": "post_deactivation",
                    "gap_factor": 1.5,
                    "fp_warmup_policy": "fixed_denominator",
                },
                "apt": {"interictal_fa_pct": 5.0, "min_interictal_samples": 5},
                "ltt": {
                    "alpha": 0.10,
                    "delta": 0.10,
                    "pvalue_mode": "exact_binomial_tail",
                    "observation_unit": "contiguous_block",
                    "block_duration_s": 25.0,
                    "grid_mode": "fixed_uniform",
                    "grid_size": 51,
                },
                "legacy_comparator": {"enabled": True, "relative_pct_margin": 2.0, "thr_off_min": 0.05},
            }
        ),
        encoding="utf-8",
    )

    train_yaml = tmp_path / "nb04_phase03_train.yaml"
    train_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment_id": exp_id,
                "branch": "branch_a",
                "paths": {
                    "split_manifest": str(manifest_json),
                    "records_json": str(rec_json),
                    "events_csv": str(ev_csv),
                    "temporal_layer_rel": "branch_a/model_ready/xds_128hz_bands_channels_time/nb04",
                    "entropy_layer_rel": "branch_a/window_features/nb04",
                },
                "dataset": {
                    "patient_id": "nb04",
                    "protocol_id": "A1",
                    "window_s": 10.0,
                    "step_s": 5.0,
                    "branch_mode": "branch_a_offline",
                },
                "model": {"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4, "entropy_dim": 12},
            }
        ),
        encoding="utf-8",
    )

    return {
        "records_json": rec_json,
        "events_csv": ev_csv,
        "split_manifest": manifest_json,
        "pred_dir": pred_dir,
        "eval_yaml": eval_yaml,
        "train_yaml": train_yaml,
        "fold0": fold0,
        "events": timeline.seizure_events,
        "experiment_id": exp_id,
    }


def test_01_pre_import_git_checkout_ordering_and_hygiene() -> None:
    assert NB_EVAL_PATH.is_file(), f"Missing notebook: {NB_EVAL_PATH}"
    raw_text = NB_EVAL_PATH.read_text(encoding="utf-8")
    assert not WINDOWS_DRIVE_RE.search(raw_text), "Hardcoded Windows drive path found in colab/05_evaluate.ipynb"
    legacy_handle = "/".join(("myshine2k5", "Predict-seizure"))
    assert legacy_handle not in raw_text

    nb = nbformat.read(NB_EVAL_PATH, as_version=4)
    nbformat.validate(nb)
    assert_zero_secrets_in_payload(dict(nb))

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 3
    for idx, cell in enumerate(code_cells):
        for line in cell.source.splitlines():
            assert not line.lstrip().startswith("!"), f"Disallowed shell magic in cell {idx}: {line}"
        ast.parse(cell.source, filename=f"05_evaluate.ipynb#code_{idx}")

    concatenated_code = "\n".join(c.source for c in code_cells)
    tree = ast.parse(concatenated_code, filename="05_evaluate.ipynb")
    first_src_import_line: int | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "src" or alias.name.startswith("src."):
                    if first_src_import_line is None or node.lineno < first_src_import_line:
                        first_src_import_line = node.lineno
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "src" or mod.startswith("src."):
                if first_src_import_line is None or node.lineno < first_src_import_line:
                    first_src_import_line = node.lineno

    assert first_src_import_line is not None
    lines = concatenated_code.splitlines()
    checkout_lines = [i + 1 for i, ln in enumerate(lines) if "'checkout'" in ln or '"checkout"' in ln]
    bootstrap_calls = [
        i + 1
        for i, ln in enumerate(lines)
        if "_bootstrap_and_pin_repo_stdlib(" in ln and not ln.lstrip().startswith("def ")
    ]
    sys_path_lines = [i + 1 for i, ln in enumerate(lines) if "sys.path.insert(" in ln]
    assert checkout_lines and bootstrap_calls and sys_path_lines
    assert min(checkout_lines) < min(sys_path_lines) < first_src_import_line
    assert min(bootstrap_calls) < min(sys_path_lines) < first_src_import_line


def test_02_top_config_cell_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    nb = nbformat.read(NB_EVAL_PATH, as_version=4)
    first_code = next(c for c in nb.cells if c.cell_type == "code")
    tree = ast.parse(first_code.source, filename="05_evaluate.ipynb#top_cfg")

    assigned = {
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    for req_var in MANDATORY_TOP_EVAL_VARS:
        assert req_var in assigned, f"Missing top-cell config variable: {req_var}"

    for k in (
        "EEG_PHASE04_PATIENT",
        "EEG_PHASE04_BRANCH",
        "EEG_PHASE04_MODEL",
        "EEG_PHASE04_EXPERIMENT_ID",
        "EEG_PHASE04_FOLDS",
        "EEG_PHASE04_METHODS",
        "EEG_PHASE04_CALIBRATION_METHOD",
        "EEG_PHASE04_RESUME",
        "EEG_AUTO_MOUNT_DRIVE",
    ):
        monkeypatch.delenv(k, raising=False)

    ns: dict[str, Any] = {}
    exec(compile(first_code.source, "05_evaluate.ipynb#top_cfg", "exec"), ns)
    assert ns["PATIENT"] == "chb01"
    assert ns["BRANCH"] == "branch_a"
    assert ns["MODEL"] == "cnn_bilstm"
    assert ns["SELECTED_FOLDS"] == [0]
    assert ns["THRESHOLD_METHODS"] == ["apt", "ltt"]
    assert ns["CALIBRATION_METHOD"] == "temperature_scaling"
    assert ns["RESUME"] is True
    assert ns["AUTO_MOUNT_DRIVE"] is True

    monkeypatch.setenv("EEG_PHASE04_METHODS", "ltt")
    monkeypatch.setenv("EEG_PHASE04_CALIBRATION_METHOD", "monotonic_platt")
    monkeypatch.setenv("EEG_PHASE04_RESUME", "0")
    ns_ov: dict[str, Any] = {}
    exec(compile(first_code.source, "05_evaluate.ipynb#top_cfg_ov", "exec"), ns_ov)
    assert ns_ov["THRESHOLD_METHODS"] == ["ltt"]
    assert ns_ov["CALIBRATION_METHOD"] == "monotonic_platt"
    assert ns_ov["RESUME"] is False


def test_03_complete_artifact_tree_non_overwriting_apt_vs_ltt_and_durable_sync(tmp_path: Path) -> None:
    ws = _build_synthetic_phase04_workspace(tmp_path)
    bundle = PredictionBundleValidator.validate_directory(
        ws["pred_dir"],
        split_fold=ws["fold0"],
        expected_roles=("inner_validation", "calibration", "outer_test"),
        sph_mode="countdown",
        verify_checksums=True,
        strict=True,
    )
    cfg = Phase04EvaluationConfig(
        protocol_id="A1",
        preictal_horizon_s=120.0,
        sph_s=20.0,
        calibration_method="temperature_scaling",
        calibration_fit_role="inner_validation",
        calibration_min_class_n=5,
        calibration_min_range=0.02,
        apt=APTConfig(interictal_fa_pct=5.0, min_interictal_samples=5, fp_window_s=20.0, suppression_s=30.0),
        ltt=LTTConfig(
            alpha=0.10,
            delta=0.10,
            observation_unit="contiguous_block",
            block_duration_s=25.0,
            grid_size=51,
            fp_window_s=20.0,
            suppression_s=30.0,
        ),
    )

    out_dir = tmp_path / "eval_out"
    durable_dir = tmp_path / "durable_eval"
    evaluator = Phase04Evaluator(config=cfg, output_dir=out_dir, durable_sync_dir=durable_dir)

    # 1. Run APT only -> verifies apt/ complete and ltt/ untouched!
    res_apt = evaluator.evaluate_bundle(
        bundle,
        seizure_events=ws["events"],
        outer_test_event_ids=ws["fold0"].role_event_ids["outer_test"],
        calibration_event_ids=ws["fold0"].role_event_ids["calibration"],
        methods=("apt",),
        total_protocol_folds=2,
    )
    eval_root = out_dir / "evaluation"
    assert (eval_root / "effective_evaluation_config.yaml").is_file()
    assert (eval_root / "evaluation.log").is_file()
    for fn in ("apt_result.json", "metrics.json", "event_ledger.csv", "alarm_episode_ledger.csv", "alarm_sequence.npz"):
        assert (eval_root / "apt" / fn).is_file()
        assert (eval_root / "apt" / f"{fn}.sha256.json").is_file()
    assert not (eval_root / "ltt").exists()
    assert res_apt["durable_sync"]["manifest_committed_last"] is True

    apt_bytes_before = (eval_root / "apt" / "apt_result.json").read_bytes()
    apt_mtime_before = (eval_root / "apt" / "apt_result.json").stat().st_mtime_ns
    time.sleep(0.02)

    # 2. Run LTT only on the same directory -> verifies apt/ is NEVER overwritten!
    res_ltt = evaluator.evaluate_bundle(
        bundle,
        seizure_events=ws["events"],
        outer_test_event_ids=ws["fold0"].role_event_ids["outer_test"],
        calibration_event_ids=ws["fold0"].role_event_ids["calibration"],
        methods=("ltt",),
        total_protocol_folds=2,
    )
    assert (eval_root / "apt" / "apt_result.json").read_bytes() == apt_bytes_before
    assert (eval_root / "apt" / "apt_result.json").stat().st_mtime_ns == apt_mtime_before
    for fn in ("ltt_result.json", "metrics.json", "event_ledger.csv", "alarm_episode_ledger.csv", "alarm_sequence.npz"):
        assert (eval_root / "ltt" / fn).is_file()
        assert (eval_root / "ltt" / f"{fn}.sha256.json").is_file()
    for fig_fn in ("roc_pr_calibration.png", "alarm_timeline_apt_vs_ltt.png"):
        assert (eval_root / "figures" / fig_fn).stat().st_size > 2048

    # Verify summary markdown tables & required headers
    md_txt = res_ltt["summary_markdown"]
    assert "| Experiment | Protocol | Fold | Threshold | TP/Events | Sensitivity | FAR/h | ROC-AUC | AP | PR-AUC | Median Warning | TIW |" in md_txt
    assert "DOCX Historical (29-EDF subset, archival context)" in md_txt
    assert "Project Target (Full Multi-Fold Protocol)" in md_txt
    for req_field in (
        "Calibration method",
        "Score threshold",
        "FP-on",
        "FP-off",
        "FP duration",
        "Suppression duration",
        "Actual monitored hours",
        "Interictal hours",
        "Alarm-eligible hours",
        "FA count",
        "FN_LATE",
        "FN_MISS",
        "Events without eligible coverage",
        "Invalid/missing windows",
        "Clopper-Pearson 95% CI",
        "Snyder Poisson & TIW p-values",
        "Statistical guarantee status",
    ):
        assert req_field in md_txt, f"Summary markdown missing required auxiliary field: {req_field}"

    # Verify alarm_sequence.npz contents
    with np.load(eval_root / "ltt" / "alarm_sequence.npz", allow_pickle=False) as seq_npz:
        for col in ("window_id", "calibrated_score", "firing_power", "alarm", "suppressed", "segment_breaks"):
            assert col in seq_npz.files
        assert len(seq_npz["calibrated_score"]) == len(bundle.role_rows("outer_test"))


def test_04_nbclient_end_to_end_cold_warm_resume_and_fail_closed_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("nbclient")
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    ws = _build_synthetic_phase04_workspace(tmp_path)
    out_dir = tmp_path / "nb_eval_runs"
    durable_dir = tmp_path / "nb_durable_mirror"

    def _exec_eval_nb() -> dict[str, Any]:
        nb = nbformat.read(NB_EVAL_PATH, as_version=4)
        client = NotebookClient(
            nb,
            timeout=180,
            kernel_name="python3",
            resources={"metadata": {"path": str(REPO_ROOT / "colab")}},
        )
        client.execute()
        last_out = "".join(
            o.get("text", "") for o in nb.cells[-1].get("outputs", []) if o.get("output_type") == "stream"
        )
        return json.loads(last_out)

    monkeypatch.setenv("EEG_WORKSPACE_ROOT", str(REPO_ROOT))
    monkeypatch.setenv("EEG_AUTO_MOUNT_DRIVE", "0")
    monkeypatch.setenv("EEG_PHASE04_BRANCH", "branch_a")
    monkeypatch.setenv("EEG_PHASE04_MODEL", "cnn_bilstm")
    monkeypatch.setenv("EEG_PHASE04_EXPERIMENT_ID", ws["experiment_id"])
    monkeypatch.setenv("EEG_PHASE04_FOLDS", "0")
    monkeypatch.setenv("EEG_PHASE04_PROTOCOL", "A1")
    monkeypatch.setenv("EEG_PHASE04_METHODS", "apt,ltt")
    monkeypatch.setenv("EEG_PHASE04_CALIBRATION_METHOD", "temperature_scaling")
    monkeypatch.setenv("EEG_PHASE04_EVAL_CONFIG_REL", str(ws["eval_yaml"]))
    monkeypatch.setenv("EEG_PHASE04_TRAIN_CONFIG_REL", str(ws["train_yaml"]))
    monkeypatch.setenv("EEG_PHASE04_SPLIT_MANIFEST", str(ws["split_manifest"]))
    monkeypatch.setenv("EEG_PHASE04_RECORDS_JSON", str(ws["records_json"]))
    monkeypatch.setenv("EEG_PHASE04_EVENTS_CSV", str(ws["events_csv"]))
    monkeypatch.setenv("EEG_PHASE04_PREDICTIONS_DIR", str(ws["pred_dir"]))
    monkeypatch.setenv("EEG_PHASE04_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("EEG_PHASE04_DURABLE_SYNC_DIR", str(durable_dir))
    monkeypatch.setenv("EEG_PHASE04_RESUME", "true")

    # 1. Contradictory patient ('chb99') MUST fail closed with ConfigConflictError!
    monkeypatch.setenv("EEG_PHASE04_PATIENT", "chb99")
    with pytest.raises(CellExecutionError) as exc_info:
        _exec_eval_nb()
    assert "ConfigConflictError" in str(exc_info.value)

    # 2. Cold run with valid patient ('nb04') -> PASS + durable mirror synced!
    monkeypatch.setenv("EEG_PHASE04_PATIENT", "nb04")
    cold_report = _exec_eval_nb()
    assert cold_report["execution_verdict"] == "PASS"
    assert cold_report["completed_folds"] == [0]
    assert cold_report["aggregation_status"] == "PARTIAL"
    assert cold_report["scientific_scope_notice"] == "PARTIAL_PROGRESS_ONLY_NOT_FULL_PATIENT_PERFORMANCE"
    assert cold_report["fold_evaluations"][0]["ltt_deployment_validity"] == "STRICT_ABSTAINED"
    assert float(cold_report["fold_evaluations"][0]["physical_recording_union_hours"]) > 0.0
    assert float(cold_report["fold_evaluations"][0]["apt_alarm_eligible_interictal_hours"]) >= 0.0
    assert cold_report["fold_evaluations"][0]["resumed_subartifacts"] == {
        "calibration": False,
        "apt": False,
        "ltt": False,
    }
    assert (durable_dir / "fold_0_seed_42" / "evaluation" / "evaluation_manifest.json").is_file()

    # 3. Wipe local out_dir completely -> RESUME=True restores from durable mirror & reuses all 3 DAG stages!
    shutil.rmtree(out_dir)
    assert not out_dir.exists()
    warm_report = _exec_eval_nb()
    assert warm_report["execution_verdict"] == "PASS"
    assert warm_report["fold_evaluations"][0]["resumed_subartifacts"] == {
        "calibration": True,
        "apt": True,
        "ltt": True,
    }
