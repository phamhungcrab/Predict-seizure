"""Reproducibility tests for centralized RNG streams and pre-launch runtime determinism.

Covers Phase 02 Section 21:
  - Test 1: Python hash initialization via scripts/run_deterministic.py across independent
    subprocesses (real PYTHONHASHSEED behavior & CUBLAS_WORKSPACE_CONFIG).
  - Test 2: Centralized SeedSequence + BLAKE2b-128 RNG streams (same-seed identity,
    cross-component isolation, split_seed vs train_seed separation, fold independence,
    worker-count-invariant stateless augmentation, and SeedManifest auditability).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.repro.runtime import (
    DEFAULT_CUBLAS_WORKSPACE_CONFIG,
    RuntimeConfig,
    RuntimeDeterminismError,
    configure_deterministic_runtime,
    verify_prelaunch_env,
)
from src.repro.seed import (
    RNGDomain,
    SeedConfig,
    SeedManager,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "run_deterministic.py"


def _numeric_parity_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float | int | bool]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = np.abs(arr_a - arr_b)
    denom = np.maximum(np.abs(arr_b), 1e-12)
    return {
        "exact_equality": bool(np.array_equal(arr_a, arr_b)),
        "max_abs_err": float(np.max(diff)) if diff.size else 0.0,
        "max_rel_err": float(np.max(diff / denom)) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0,
        "mismatched_elements": int(np.count_nonzero(arr_a != arr_b)),
    }


def _run_launcher_witness(seed: int) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONHASHSEED", None)
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    proc = subprocess.run(
        [sys.executable, str(LAUNCHER), "--seed", str(seed), "--check-env"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_01_python_hash_initialization_via_launcher() -> None:
    """Test 1: Two independent subprocesses with the same PYTHONHASHSEED produce identical hashes."""
    run_a = _run_launcher_witness(42)
    run_b = _run_launcher_witness(42)
    run_diff = _run_launcher_witness(99)

    assert run_a["pythonhashseed_env"] == "42"
    assert run_b["pythonhashseed_env"] == "42"
    assert run_a["cublas_workspace_config_env"] == DEFAULT_CUBLAS_WORKSPACE_CONFIG
    assert run_b["cublas_workspace_config_env"] == DEFAULT_CUBLAS_WORKSPACE_CONFIG

    # Exact hash and set-ordering reproducibility across independent interpreter startups.
    assert run_a["hash_witness"] == run_b["hash_witness"]
    assert run_a["set_order_witness"] == run_b["set_order_witness"]

    # Distinct PYTHONHASHSEED must genuinely alter CPython hash randomization.
    assert run_diff["pythonhashseed_env"] == "99"
    assert run_diff["hash_witness"] != run_a["hash_witness"]


def test_01b_runtime_configuration_rejects_unset_env_and_succeeds_via_launcher() -> None:
    """configure_deterministic_runtime must never fake PYTHONHASHSEED mid-process."""
    # Unset PYTHONHASHSEED in an isolated child process -> strict_env=True must raise.
    env_unset = dict(os.environ)
    env_unset.pop("PYTHONHASHSEED", None)
    env_unset["PYTHONPATH"] = str(REPO_ROOT)
    code_fail = (
        "from src.repro.runtime import configure_deterministic_runtime, RuntimeDeterminismError\n"
        "try:\n"
        "    configure_deterministic_runtime(strict_env=True)\n"
        "    raise SystemExit(1)\n"
        "except RuntimeDeterminismError:\n"
        "    print('EXPECTED_STRICT_REJECTION')\n"
    )
    proc_fail = subprocess.run(
        [sys.executable, "-c", code_fail],
        cwd=str(REPO_ROOT),
        env=env_unset,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXPECTED_STRICT_REJECTION" in proc_fail.stdout

    # Launched properly via scripts/run_deterministic.py -> full PyTorch determinism verified.
    code_ok = (
        "import json\n"
        "from src.repro.runtime import RuntimeConfig, configure_deterministic_runtime\n"
        "rep = configure_deterministic_runtime(RuntimeConfig(master_seed=42, cpu_num_threads=2), strict_env=True)\n"
        "print(json.dumps(rep.to_dict()))\n"
    )
    proc_ok = subprocess.run(
        [sys.executable, str(LAUNCHER), "--seed", "42", "--", "-c", code_ok],
        cwd=str(REPO_ROOT),
        env=env_unset,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc_ok.stdout)
    assert report["env_verification"]["ok"] is True
    assert report["env_verification"]["pythonhashseed"] == "42"
    assert report["deterministic_algorithms_enabled"] is True
    assert report["deterministic_algorithms_warn_only"] is False
    assert report["cudnn_benchmark"] is False
    assert report["cudnn_deterministic"] is True
    assert report["cuda_matmul_allow_tf32"] is False
    assert report["cudnn_allow_tf32"] is False
    assert report["torch_num_threads"] == 2


def test_02_rng_streams_isolation_split_separation_and_fold_independence(tmp_path: Path) -> None:
    """Test 2: Same seed -> identical stream; split_seed isolated from train_seed; folds independent."""
    mgr_a = SeedManager(SeedConfig(master_seed=42, split_seed=42, train_seed=42))
    mgr_b = SeedManager(SeedConfig(master_seed=42, split_seed=42, train_seed=42))
    mgr_other_train = SeedManager(SeedConfig(master_seed=42, split_seed=42, train_seed=1337))

    # 1. Identical config -> exact equality across Python, NumPy, and PyTorch streams.
    np_a = mgr_a.sampling_generator(patient_id="chb01", fold_id=1, epoch=0).normal(size=128)
    np_b = mgr_b.sampling_generator(patient_id="chb01", fold_id=1, epoch=0).normal(size=128)
    parity = _numeric_parity_metrics(np_a, np_b)
    assert parity["exact_equality"] is True
    assert parity["max_abs_err"] == 0.0
    assert parity["rmse"] == 0.0
    assert parity["mismatched_elements"] == 0

    py_a = [mgr_a.python_rng(RNGDomain.PYTHON_STDLIB, fold_id=1).random() for _ in range(10)]
    py_b = [mgr_b.python_rng(RNGDomain.PYTHON_STDLIB, fold_id=1).random() for _ in range(10)]
    assert py_a == py_b

    t_a = torch.randn(32, generator=mgr_a.batch_shuffle_generator(patient_id="chb01", fold_id=1, epoch=0))
    t_b = torch.randn(32, generator=mgr_b.batch_shuffle_generator(patient_id="chb01", fold_id=1, epoch=0))
    assert torch.equal(t_a, t_b)

    # 2. Different component/domain -> completely independent streams.
    np_feat = mgr_a.feature_extraction_generator(patient_id="chb01", component_id="pca").normal(size=128)
    assert not np.allclose(np_a, np_feat)

    # 3. Changing train_seed MUST NOT alter DATA_SPLIT stream, while training streams MUST change.
    split_base = mgr_a.split_generator(patient_id="chb01").permutation(42)
    split_other = mgr_other_train.split_generator(patient_id="chb01").permutation(42)
    assert np.array_equal(split_base, split_other)

    train_other = mgr_other_train.sampling_generator(patient_id="chb01", fold_id=1, epoch=0).normal(size=128)
    assert not np.allclose(np_a, train_other)

    # 4. Fold 3 seed MUST NOT depend on how many random numbers Folds 0-2 consumed.
    mgr_fresh = SeedManager.from_master_seed(42)
    fold3_direct = mgr_fresh.sampling_generator(patient_id="chb01", fold_id=3, epoch=2).normal(size=64)

    mgr_heavy = SeedManager.from_master_seed(42)
    for f in (0, 1, 2):
        _ = mgr_heavy.sampling_generator(patient_id="chb01", fold_id=f, epoch=0).normal(size=50_000)
        with mgr_heavy.model_init_scope(patient_id="chb01", fold_id=f):
            _ = torch.randn(10_000)
    fold3_after_heavy = mgr_heavy.sampling_generator(patient_id="chb01", fold_id=3, epoch=2).normal(size=64)
    assert np.array_equal(fold3_direct, fold3_after_heavy)

    # 5. Stateless augmentation: varies across epochs, identical regardless of access order.
    aug_e0 = mgr_a.augmentation_generator(
        patient_id="chb01", fold_id=2, epoch=0, sample_id="rec01_win_00010", draw_idx=0
    ).normal(size=64)
    aug_e0_repeat = mgr_b.augmentation_generator(
        patient_id="chb01", fold_id=2, epoch=0, sample_id="rec01_win_00010", draw_idx=0
    ).normal(size=64)
    aug_e1 = mgr_a.augmentation_generator(
        patient_id="chb01", fold_id=2, epoch=1, sample_id="rec01_win_00010", draw_idx=0
    ).normal(size=64)
    assert np.array_equal(aug_e0, aug_e0_repeat)
    assert not np.allclose(aug_e0, aug_e1)

    # 6. Auditable SeedManifest JSON round-trip & deterministic hash.
    manifest_path = tmp_path / "seed_manifest.json"
    manifest = mgr_a.export_manifest(manifest_path)
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["master_seed"] == 42
    assert loaded["split_seed"] == 42
    assert loaded["train_seed"] == 42
    assert loaded["n_streams"] == len(manifest.streams)
    assert len(loaded["manifest_sha256"]) == 64


def test_verify_prelaunch_env_does_not_mutate_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    """verify_prelaunch_env must strictly inspect without faking PYTHONHASHSEED mid-process."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    res = verify_prelaunch_env()
    assert res.ok is False
    assert "PYTHONHASHSEED" not in os.environ
