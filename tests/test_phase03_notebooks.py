"""Unit & end-to-end nbclient contract tests for Phase 03 / Phase 03.1 portable Colab notebooks."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

from src.preprocessing.colab_runner import ensure_colab_drive_mount
from src.preprocessing.drive_sync import assert_zero_secrets_in_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PREP_PATH = REPO_ROOT / "colab" / "02_preprocessing.ipynb"
NB_TRAIN_PATH = REPO_ROOT / "colab" / "03_train.ipynb"
NB_INFER_PATH = REPO_ROOT / "colab" / "04_inference.ipynb"
SUITE_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_phase03_colab_suite.py"
P03_1_SUITE_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_phase03_1_colab_verification.py"

MANDATORY_TOP_CONFIG_VARS: tuple[str, ...] = (
    "PATIENT",
    "BRANCH",
    "MODEL",
    "EXPERIMENT_ID",
    "SELECTED_FOLDS",
    "SEED",
    "DRIVE_ROOT",
    "CACHE_ROOT",
    "RESUME",
    "RUNTIME_BUDGET_MIN",
    "AUTO_MOUNT_DRIVE",
)

WINDOWS_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))")


@pytest.mark.parametrize("nb_path", [NB_PREP_PATH, NB_TRAIN_PATH, NB_INFER_PATH])
def test_pre_import_git_checkout_ordering_across_all_three_notebooks(nb_path: Path) -> None:
    """Assert pure-stdlib `git checkout` pin verification runs BEFORE `sys.path.insert` and BEFORE `import src`."""
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    concatenated_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    tree = ast.parse(concatenated_code, filename=nb_path.name)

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

    assert first_src_import_line is not None, f"No `src.*` import found in {nb_path.name}"

    lines = concatenated_code.splitlines()
    checkout_call_lines = [
        idx + 1
        for idx, line in enumerate(lines)
        if "'checkout'" in line or '"checkout"' in line
    ]
    bootstrap_call_lines = [
        idx + 1
        for idx, line in enumerate(lines)
        if "_bootstrap_and_pin_repo_stdlib(" in line and not line.lstrip().startswith("def ")
    ]
    sys_path_insert_lines = [
        idx + 1
        for idx, line in enumerate(lines)
        if "sys.path.insert(" in line
    ]

    assert checkout_call_lines, f"Missing pure-stdlib git checkout logic in {nb_path.name}"
    assert bootstrap_call_lines, f"Missing _bootstrap_and_pin_repo_stdlib invocation in {nb_path.name}"
    assert sys_path_insert_lines, f"Missing sys.path.insert in {nb_path.name}"

    assert min(checkout_call_lines) < min(sys_path_insert_lines) < first_src_import_line, (
        f"Ordering violation in {nb_path.name}: git checkout (L{min(checkout_call_lines)}) -> "
        f"sys.path.insert (L{min(sys_path_insert_lines)}) -> import src (L{first_src_import_line})"
    )
    assert min(bootstrap_call_lines) < min(sys_path_insert_lines) < first_src_import_line


def test_ensure_colab_drive_mount_headless_and_mounted_paths(tmp_path: Path) -> None:
    unmounted_mp = tmp_path / "unmounted_drive"
    info_unmounted = ensure_colab_drive_mount("EEG_Research", auto_mount=True, mount_point=unmounted_mp)
    assert info_unmounted["drive_mounted"] is False
    assert info_unmounted["instructions"] is not None
    assert "scripts/sync_drive.py" in str(info_unmounted["instructions"])

    mounted_mp = tmp_path / "mounted_drive"
    (mounted_mp / "MyDrive").mkdir(parents=True)
    info_mounted = ensure_colab_drive_mount("EEG_Research", auto_mount=True, mount_point=mounted_mp)
    assert info_mounted["drive_mounted"] is True
    assert info_mounted["drive_mount_status"] == "mounted_ready"
    assert (mounted_mp / "MyDrive" / "EEG_Research").is_dir()


@pytest.mark.parametrize("nb_path", [NB_TRAIN_PATH, NB_INFER_PATH])
def test_notebook_nbformat_schema_and_code_cell_ast(nb_path: Path) -> None:
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    assert len(code_cells) >= 3
    assert len(md_cells) >= 3

    for idx, cell in enumerate(code_cells):
        tree = ast.parse(cell.source, filename=f"{nb_path.name}#code_{idx}")
        class_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert "CNNBiLSTMEntropyModel" not in class_names
        assert "TrainingEngine" not in class_names
        assert "StreamingInferenceEngine" not in class_names


@pytest.mark.parametrize("nb_path", [NB_TRAIN_PATH, NB_INFER_PATH])
def test_single_top_configuration_cell_defaults_and_env_overrides(
    nb_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nb = nbformat.read(nb_path, as_version=4)
    first_code = next(c for c in nb.cells if c.cell_type == "code")
    tree = ast.parse(first_code.source, filename=f"{nb_path.name}#top_cfg")

    assigned_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned_names.add(target.id)
    for req_var in MANDATORY_TOP_CONFIG_VARS:
        assert req_var in assigned_names, f"{nb_path.name} top config cell missing {req_var}"

    for env_key in (
        "EEG_PHASE03_PATIENT",
        "EEG_PHASE03_BRANCH",
        "EEG_PHASE03_MODEL",
        "EEG_PHASE03_EXPERIMENT_ID",
        "EEG_PHASE03_FOLDS",
        "EEG_PHASE03_SEED",
        "EEG_DRIVE_ROOT_NAME",
        "EEG_CACHE_DIR",
        "EEG_PHASE03_RESUME",
        "EEG_PHASE03_RUNTIME_BUDGET_MIN",
        "EEG_AUTO_MOUNT_DRIVE",
        "EEG_PHASE03_NB_EPOCHS",
    ):
        monkeypatch.delenv(env_key, raising=False)

    ns_default: dict[str, object] = {}
    exec(compile(first_code.source, f"{nb_path.name}#top_cfg", "exec"), ns_default)
    assert ns_default["PATIENT"] == "chb01"
    assert ns_default["BRANCH"] == "branch_a"
    assert ns_default["MODEL"] == "cnn_bilstm"
    assert ns_default["SELECTED_FOLDS"] == [0]
    assert ns_default["SEED"] == 42
    assert ns_default["DRIVE_ROOT"] == "EEG_Research"
    assert isinstance(ns_default["CACHE_ROOT"], Path)
    assert ns_default["RESUME"] is True
    assert ns_default["AUTO_MOUNT_DRIVE"] is True
    assert isinstance(ns_default["RUNTIME_BUDGET_MIN"], int) and ns_default["RUNTIME_BUDGET_MIN"] >= 60

    monkeypatch.setenv("EEG_PHASE03_FOLDS", "0,1,2,3,4")
    monkeypatch.setenv("EEG_PHASE03_RESUME", "false")
    monkeypatch.setenv("EEG_AUTO_MOUNT_DRIVE", "false")
    monkeypatch.setenv("EEG_CACHE_DIR", "/tmp/custom_cache_ssd")
    ns_override: dict[str, object] = {}
    exec(compile(first_code.source, f"{nb_path.name}#top_cfg_override", "exec"), ns_override)
    assert ns_override["SELECTED_FOLDS"] == [0, 1, 2, 3, 4]
    assert ns_override["RESUME"] is False
    assert ns_override["AUTO_MOUNT_DRIVE"] is False
    assert ns_override["CACHE_ROOT"] == Path("/tmp/custom_cache_ssd")


@pytest.mark.parametrize("nb_path", [NB_TRAIN_PATH, NB_INFER_PATH])
def test_five_workflows_and_programmatic_verdict_contract(nb_path: Path) -> None:
    nb = nbformat.read(nb_path, as_version=4)
    full_md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for wf_idx in range(1, 6):
        assert f"Workflow {wf_idx}" in full_md, f"{nb_path.name} missing Workflow {wf_idx} documentation"
    assert "exact_deterministic_resume" in full_md
    assert "ordinary_resume" in full_md
    assert "https://github.com/phamhungcrab/Predict-seizure.git" in full_md

    full_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "run_deterministic.py" in full_code
    assert "ExperimentConfigResolver" in full_code
    assert "--durable-sync-dir" in full_code
    assert "--max-runtime-seconds" in full_code
    if nb_path == NB_TRAIN_PATH:
        assert "run_training.py" in full_code
        assert "can_reuse_completed_training_fold" in full_code
    else:
        assert "run_inference.py" in full_code
        assert "PREDICTION_COLUMNS_23" in full_code
        assert "can_reuse_completed_predictions" in full_code

    last_code = [c for c in nb.cells if c.cell_type == "code"][-1].source
    assert "verdict = 'FAILED'" in last_code
    assert "verdict = 'PASS'" in last_code
    assert "verdict = 'PARTIAL'" in last_code
    assert "'execution_verdict': verdict" in last_code


def test_zero_secrets_zero_windows_paths_and_suite_cli_help() -> None:
    legacy_handle = "/".join(("myshine2k5", "Predict-seizure"))
    email_fragment = "@".join(("myshine2k5", "gmail.com"))

    for path in (NB_PREP_PATH, NB_TRAIN_PATH, NB_INFER_PATH, SUITE_SCRIPT_PATH, P03_1_SUITE_SCRIPT_PATH):
        raw_txt = path.read_text(encoding="utf-8")
        assert WINDOWS_DRIVE_RE.search(raw_txt) is None, f"Windows drive path leaked in {path.name}"
        assert legacy_handle not in raw_txt, f"Legacy repo handle leaked in {path.name}"
        assert email_fragment not in raw_txt, f"Account email leaked in {path.name}"
        if path.suffix == ".ipynb":
            assert_zero_secrets_in_payload(json.loads(raw_txt))

    for script_p in (SUITE_SCRIPT_PATH, P03_1_SUITE_SCRIPT_PATH):
        proc = subprocess.run(
            [sys.executable, str(script_p), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "--expected-commit-sha" in proc.stdout
        assert "--cache-ssd-root" in proc.stdout


def test_live_nbclient_durability_budget_conflict_and_sph_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute 03_train.ipynb & 04_inference.ipynb testing conflict rejection, PARTIAL->wipe->PASS, and SPH invalidation."""
    import numpy as np
    import yaml
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    from src.data.manifest import write_records_json, write_seizure_events_csv
    from src.data.schema import ProtocolId, RecordMetadata, SeizureEvent
    from src.data.splits import SplitConfig, generate_split_manifest
    from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
    from src.preprocessing.storage import write_shard_atomic

    rng = np.random.default_rng(77)
    n_channels = 4
    n_bands = 5
    time_steps = 64
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    for idx in range(5):
        rec_id = f"nb_rec_{idx + 1:02d}"
        has_sz = idx < 4
        start_h = idx * 2
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id="nb01",
                filename=f"{rec_id}.edf",
                relative_path=f"nb01/{rec_id}.edf",
                byte_size=1024,
                sha256=f"{idx:064x}",
                edf_start_date="01.01.25",
                edf_start_time=f"{start_h:02d}.00.00",
                edf_start_iso=f"2025-01-01T{start_h:02d}:00:00+00:00",
                n_records=60,
                record_duration_s=1.0,
                edf_duration_s=60.0,
                sampling_rate_hz=256.0,
                n_samples=15360,
                n_raw_channels=n_channels,
                raw_channel_names=tuple(f"CH{c}" for c in range(n_channels)),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{start_h:02d}:00:00",
                summary_end_time=f"{start_h:02d}:01:00",
                summary_duration_s=60.0,
                duration_mismatch_s=0.0,
                n_canonical_channels=n_channels,
                channel_mapping_id="nb_4ch_256hz",
            )
        )
        if has_sz:
            events.append(
                SeizureEvent(
                    event_id=f"nb01_sz_{idx + 1:02d}",
                    patient_id="nb01",
                    record_id=rec_id,
                    filename=f"{rec_id}.edf",
                    seizure_index_in_file=1,
                    file_onset_s=45.0,
                    file_offset_s=52.0,
                )
            )

    rec_json = tmp_path / "nb01_records.json"
    ev_csv = tmp_path / "nb01_events.csv"
    write_records_json(rec_json, records)
    write_seizure_events_csv(ev_csv, events)
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    windows = index_windows(
        timeline,
        channel_mapping_id="nb_4ch_256hz",
        config=LabelingConfig(
            window_s=10.0,
            step_s=5.0,
            preictal_horizon_s=30.0,
            sph_s=15.0,
            post_ictal_s=5.0,
            label_smooth=0.03,
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
        ),
    )
    split_manifest = generate_split_manifest(
        timeline,
        windows,
        SplitConfig(
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
            preictal_horizon_s=30.0,
            sph_s=15.0,
            post_ictal_s=5.0,
            split_seed=42,
        ),
    )
    manifest_json = tmp_path / "nb01_split_manifest_A1.json"
    manifest_json.write_text(json.dumps(split_manifest.to_dict(), indent=2), encoding="utf-8")

    cache_root = tmp_path / "cache_ssd"
    t_dir = cache_root / "branch_a" / "model_ready" / "xds_128hz_bands_channels_time" / "nb01"
    e_dir = cache_root / "branch_a" / "window_features" / "nb01"
    win_by_rec: dict[str, list[object]] = {}
    for w in windows:
        win_by_rec.setdefault(w.record_id, []).append(w)
    for rec in records:
        wlist = sorted(win_by_rec[rec.record_id], key=lambda x: x.window_start_sample)  # type: ignore[attr-defined]
        n_w = len(wlist)
        starts = np.array([w.window_start_sample for w in wlist], dtype=np.int64)  # type: ignore[attr-defined]
        ends = np.array([w.window_end_sample for w in wlist], dtype=np.int64)  # type: ignore[attr-defined]
        write_shard_atomic(
            t_dir,
            layer="branch_a_layer4",
            patient_id="nb01",
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
            fingerprint=f"fp_t_{rec.record_id}",
            upstream_fingerprint=f"fp_u_{rec.record_id}",
            arrays={
                "X_multiband": rng.standard_normal((n_w, n_bands, n_channels, time_steps)).astype(np.float32),
                "start_samples": starts,
                "end_samples": ends,
            },
        )
        write_shard_atomic(
            e_dir,
            layer="branch_a_layer3",
            patient_id="nb01",
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
            fingerprint=f"fp_e_{rec.record_id}",
            upstream_fingerprint=f"fp_t_{rec.record_id}",
            arrays={
                "SE": rng.uniform(0.2, 1.5, size=(n_w, n_channels)).astype(np.float32),
                "SPE": rng.uniform(0.2, 0.9, size=(n_w, n_channels)).astype(np.float32),
                "PE": rng.uniform(0.3, 0.99, size=(n_w, n_channels)).astype(np.float32),
                "start_samples": starts,
                "end_samples": ends,
            },
        )

    cfg_yaml = tmp_path / "nb_phase03.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "nb_e2e_smoke",
                "branch": "branch_a",
                "paths": {
                    "split_manifest": str(manifest_json),
                    "records_json": str(rec_json),
                    "events_csv": str(ev_csv),
                    "cache_dir": str(cache_root),
                    "temporal_layer_rel": "branch_a/model_ready/xds_128hz_bands_channels_time/nb01",
                    "entropy_layer_rel": "branch_a/window_features/nb01",
                },
                "dataset": {
                    "patient_id": "nb01",
                    "protocol_id": "A1",
                    "window_s": 10.0,
                    "step_s": 5.0,
                    "label_smooth": 0.03,
                    "temporal_array_name": "X_multiband",
                    "representation_mode": "multiband_128hz",
                    "branch_mode": "branch_a_offline",
                },
                "reproducibility": {"master_seed": 42, "split_seed": 42, "train_seed": 42},
                "model": {
                    "model_id": "cnn_bilstm",
                    "n_bands": n_bands,
                    "n_channels": n_channels,
                    "entropy_dim": n_channels * 3,
                },
                "training": {
                    "epochs": 2,
                    "batch_size": 4,
                    "eval_batch_size": 4,
                    "sph_mode": "exclude",
                    "imbalance_policy": "epoch_resampled_2to1",
                    "augmentation_version": "aug_v1_xds_post_decimate",
                    "precision_mode": "fp32",
                },
                "dataloader": {"num_workers": 0, "persistent_workers": False, "pin_memory": False},
                "inference": {
                    "roles": ["inner_validation", "calibration", "outer_test"],
                    "batch_size": 4,
                    "sph_mode": "countdown",
                },
            }
        ),
        encoding="utf-8",
    )

    def _exec_nb(nb_path: Path) -> dict[str, object]:
        nb = nbformat.read(nb_path, as_version=4)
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

    run_dir = tmp_path / "nb03_runs"
    pred_dir = tmp_path / "nb04_preds"
    durable_dir = tmp_path / "durable_cloud_mirror"

    monkeypatch.setenv("EEG_WORKSPACE_ROOT", str(REPO_ROOT))
    monkeypatch.setenv("EEG_AUTO_MOUNT_DRIVE", "0")
    monkeypatch.setenv("EEG_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("EEG_PHASE03_CONFIG_REL", str(cfg_yaml))
    monkeypatch.setenv("EEG_PHASE03_EXPERIMENT_ID", "nb_e2e_smoke")
    monkeypatch.setenv("EEG_PHASE03_NB_EPOCHS", "2")
    monkeypatch.setenv("EEG_PHASE03_BATCH_SIZE", "4")
    monkeypatch.setenv("EEG_PHASE03_RUN_DIR", str(run_dir))
    monkeypatch.setenv("EEG_PHASE03_PRED_DIR", str(pred_dir))
    monkeypatch.setenv("EEG_PHASE03_DURABLE_SYNC_DIR", str(durable_dir))

    # A. Verify PATIENT='chb99' fails closed with ConfigConflictError!
    monkeypatch.setenv("EEG_PHASE03_PATIENT", "chb99")
    with pytest.raises(CellExecutionError) as exc_info:
        _exec_nb(NB_TRAIN_PATH)
    assert "ConfigConflictError" in str(exc_info.value)

    # B. Tight budget -> PARTIAL verdict + in-loop durable sync -> full local wipe -> resume to PASS!
    monkeypatch.setenv("EEG_PHASE03_PATIENT", "nb01")
    monkeypatch.setenv("EEG_PHASE03_RUNTIME_BUDGET_MIN", "0.05")
    monkeypatch.setenv("EEG_PHASE03_DEADLINE_SAFETY_MARGIN_S", "300.0")
    res_partial = _exec_nb(NB_TRAIN_PATH)
    assert res_partial["execution_verdict"] == "PARTIAL"
    assert res_partial["partial_folds"] == [0]
    assert res_partial["completed_folds"] == []
    assert (durable_dir / "fold_0_seed_42" / "checkpoints" / "latest_manifest.json").is_file()

    # Wipe local run_dir completely to simulate Colab VM recycling!
    shutil.rmtree(run_dir)
    assert not run_dir.exists()

    monkeypatch.setenv("EEG_PHASE03_RUNTIME_BUDGET_MIN", "30")
    monkeypatch.setenv("EEG_PHASE03_DEADLINE_SAFETY_MARGIN_S", "1.0")
    res_pass = _exec_nb(NB_TRAIN_PATH)
    assert res_pass["execution_verdict"] == "PASS"
    assert res_pass["completed_folds"] == [0]
    assert res_pass["partial_folds"] == []

    # C. 04_inference.ipynb countdown PASS -> countdown 9-axis reuse -> plateau SPH invalidation!
    monkeypatch.setenv("EEG_PHASE03_INFERENCE_SPH_MODE", "countdown")
    inf_countdown_1 = _exec_nb(NB_INFER_PATH)
    assert inf_countdown_1["execution_verdict"] == "PASS"
    assert inf_countdown_1["fold_predictions"][0]["action"] == "streamed_via_deterministic_subprocess"  # type: ignore[index]

    inf_countdown_2 = _exec_nb(NB_INFER_PATH)
    assert inf_countdown_2["execution_verdict"] == "PASS"
    assert inf_countdown_2["fold_predictions"][0]["action"] == "reused_9axis_verified_predictions"  # type: ignore[index]

    monkeypatch.setenv("EEG_PHASE03_INFERENCE_SPH_MODE", "plateau")
    inf_plateau = _exec_nb(NB_INFER_PATH)
    assert inf_plateau["execution_verdict"] == "PASS"
    fp0 = inf_plateau["fold_predictions"][0]  # type: ignore[index]
    assert fp0["action"] == "streamed_via_deterministic_subprocess"
    assert fp0["reused_records"] == 0
    assert fp0["computed_records"] > 0
