"""Unit & contract tests for Phase 03 portable Colab notebooks & GPU suite (`Task P03.14`)."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

from src.preprocessing.drive_sync import assert_zero_secrets_in_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_TRAIN_PATH = REPO_ROOT / "colab" / "03_train.ipynb"
NB_INFER_PATH = REPO_ROOT / "colab" / "04_inference.ipynb"
SUITE_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_phase03_colab_suite.py"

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
)

WINDOWS_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))")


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
        # Notebooks must remain thin wrappers over src/* and scripts/* — zero inline model/engine class re-definitions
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

    # Verify default evaluation in clean environment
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
    assert isinstance(ns_default["RUNTIME_BUDGET_MIN"], int) and ns_default["RUNTIME_BUDGET_MIN"] >= 60

    # Verify multi-fold & custom env overrides work cleanly
    monkeypatch.setenv("EEG_PHASE03_FOLDS", "0,1,2,3,4")
    monkeypatch.setenv("EEG_PHASE03_RESUME", "false")
    monkeypatch.setenv("EEG_CACHE_DIR", "/tmp/custom_cache_ssd")
    ns_override: dict[str, object] = {}
    exec(compile(first_code.source, f"{nb_path.name}#top_cfg_override", "exec"), ns_override)
    assert ns_override["SELECTED_FOLDS"] == [0, 1, 2, 3, 4]
    assert ns_override["RESUME"] is False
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
    if nb_path == NB_TRAIN_PATH:
        assert "run_training.py" in full_code
        assert "verify_checkpoint_integrity" in full_code
    else:
        assert "run_inference.py" in full_code
        assert "PREDICTION_COLUMNS_23" in full_code
        assert "predictions_manifest.sha256.json" in full_code

    last_code = [c for c in nb.cells if c.cell_type == "code"][-1].source
    assert "verdict = 'FAILED'" in last_code
    assert "verdict = 'PASS'" in last_code
    assert "verdict = 'PARTIAL'" in last_code
    assert "'execution_verdict': verdict" in last_code


def test_zero_secrets_zero_windows_paths_and_suite_cli_help() -> None:
    legacy_handle = "/".join(("myshine2k5", "Predict-seizure"))
    email_fragment = "@".join(("myshine2k5", "gmail.com"))

    for path in (NB_TRAIN_PATH, NB_INFER_PATH, SUITE_SCRIPT_PATH):
        raw_txt = path.read_text(encoding="utf-8")
        assert WINDOWS_DRIVE_RE.search(raw_txt) is None, f"Windows drive path leaked in {path.name}"
        assert legacy_handle not in raw_txt, f"Legacy repo handle leaked in {path.name}"
        assert email_fragment not in raw_txt, f"Account email leaked in {path.name}"
        if path.suffix == ".ipynb":
            assert_zero_secrets_in_payload(json.loads(raw_txt))

    proc = subprocess.run(
        [sys.executable, str(SUITE_SCRIPT_PATH), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--expected-commit-sha" in proc.stdout
    assert "--cache-ssd-root" in proc.stdout


def test_live_nbclient_execution_and_cross_gpu_provenance_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute BOTH colab/03_train.ipynb and colab/04_inference.ipynb end-to-end via nbclient + test T4->L4 guard."""
    import numpy as np
    import torch
    import yaml
    from nbclient import NotebookClient

    from src.data.manifest import write_records_json, write_seizure_events_csv
    from src.data.schema import ProtocolId, RecordMetadata, SeizureEvent
    from src.data.splits import SplitConfig, generate_split_manifest
    from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
    from src.models import build_model_from_config
    from src.preprocessing.storage import write_shard_atomic
    from src.training.checkpoints import (
        CheckpointContractError,
        CheckpointMode,
        HardwareProvenance,
        TrainingCheckpointContract,
        load_checkpoint_with_mode,
        save_checkpoint_atomic,
    )

    # 1. Verify HardwareProvenance(device_kind='cuda', ...) cross-GPU T4 -> L4 rejection vs ORDINARY_RESUME
    m = build_model_from_config({"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4, "entropy_dim": 12})
    opt = torch.optim.Adam(m.parameters(), lr=5e-4, eps=1e-7)
    t4_hw = HardwareProvenance(
        device_kind="cuda",
        gpu_name="Tesla T4",
        gpu_arch_sm="sm_75",
        cuda_version="13.0",
        cudnn_version="92900",
        torch_version=str(torch.__version__),
        precision_mode="fp32",
    )
    l4_hw = HardwareProvenance(
        device_kind="cuda",
        gpu_name="NVIDIA L4",
        gpu_arch_sm="sm_89",
        cuda_version="13.0",
        cudnn_version="92900",
        torch_version=str(torch.__version__),
        precision_mode="fp32",
    )
    ckpt_c = TrainingCheckpointContract.capture(
        model=m,
        optimizer=opt,
        scheduler=None,
        grad_scaler=None,
        epoch=1,
        global_step=10,
        config_fingerprint="cfg_fp",
        dataset_fingerprint="ds_fp",
        split_fingerprint="sp_fp",
        fold_id=0,
        hardware_provenance=t4_hw,
    )
    ckpt_pt = tmp_path / "t4_gen.pt"
    save_checkpoint_atomic(ckpt_c, ckpt_pt)

    with pytest.raises(CheckpointContractError):
        load_checkpoint_with_mode(
            ckpt_pt,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m,
            optimizer=opt,
            expected_config_fingerprint="cfg_fp",
            expected_dataset_fingerprint="ds_fp",
            expected_split_fingerprint="sp_fp",
            expected_fold_id=0,
            current_hardware_provenance=l4_hw,
            require_sampler_state=False,
        )
    ord_meta = load_checkpoint_with_mode(
        ckpt_pt,
        mode=CheckpointMode.ORDINARY_RESUME,
        model=m,
        optimizer=opt,
        expected_config_fingerprint="cfg_fp",
        expected_dataset_fingerprint="ds_fp",
        expected_split_fingerprint="sp_fp",
        expected_fold_id=0,
        current_hardware_provenance=l4_hw,
    )
    assert ord_meta["hardware_transition"]["changed"] is True

    # 2. Build tiny 5-record synthetic sharded fixture & execute BOTH notebooks end-to-end via nbclient!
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
            sph_s=5.0,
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
            sph_s=5.0,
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
                    "epochs": 1,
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

    run_dir = tmp_path / "nb03_runs"
    pred_dir = tmp_path / "nb04_preds"
    monkeypatch.setenv("EEG_WORKSPACE_ROOT", str(REPO_ROOT))
    monkeypatch.setenv("EEG_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("EEG_PHASE03_PATIENT", "nb01")
    monkeypatch.setenv("EEG_PHASE03_CONFIG_REL", str(cfg_yaml))
    monkeypatch.setenv("EEG_PHASE03_NB_EPOCHS", "1")
    monkeypatch.setenv("EEG_PHASE03_BATCH_SIZE", "4")
    monkeypatch.setenv("EEG_PHASE03_RUN_DIR", str(run_dir))
    monkeypatch.setenv("EEG_PHASE03_PRED_DIR", str(pred_dir))

    for nb_path in (NB_TRAIN_PATH, NB_INFER_PATH):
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
        parsed = json.loads(last_out)
        assert parsed["execution_verdict"] == "PASS", f"{nb_path.name} failed: {parsed}"

