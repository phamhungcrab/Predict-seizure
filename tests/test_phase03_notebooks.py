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
