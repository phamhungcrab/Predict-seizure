"""Regression tests for `src.preprocessing.colab_runner` & `colab/02_preprocessing.ipynb` (Phase 02.1 Tasks 1 & 2)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.data import read_records_json
from src.data.schema import ChannelMappingSpec
from src.preprocessing import (
    BranchAReferenceConfig,
    EntropyConfig,
    PreprocessingPipelineConfig,
    run_patient_preprocessing,
)
from src.preprocessing.colab_runner import (
    COLAB_PINNED_INSTALL_SPECS,
    DEFAULT_REPO_BRANCH,
    DEFAULT_REPO_URL,
    ExecutionVerdict,
    IncompletePreprocessingError,
    PreprocessingMode,
    RepositoryPinVerificationError,
    ensure_colab_dependencies,
    evaluate_preprocessing_verdict,
    resolve_effective_resume,
    resolve_effective_workers,
    resolve_or_clone_repository,
    select_records_for_mode,
)
from src.preprocessing.storage import CacheLayout, ShardState, write_shard_atomic

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_dummy_complete_4layers(cache_root: Path, patient_id: str, record_id: str, filename: str) -> None:
    layout = CacheLayout(cache_root=cache_root)
    arr = np.zeros((2, 8), dtype=np.float32)
    for layer_name, l_dir, arr_key, tag in (
        ("layer1_shared_raw", layout.layer1_dir(patient_id), "raw_eeg_uv", "SHARED_RAW_UNFILTERED"),
        ("layer2_filtered", layout.layer2_dir(patient_id), "filtered_eeg_uv", "OFFLINE_NON_CAUSAL_REFERENCE"),
        ("layer3_window_features", layout.layer3_dir(patient_id), "SE", "OFFLINE_NON_CAUSAL_REFERENCE"),
        (
            "layer4_model_ready",
            layout.layer4_dir(patient_id, repr_tag="xds_128hz_bands_channels_time"),
            "X_multiband",
            "OFFLINE_NON_CAUSAL_REFERENCE",
        ),
    ):
        write_shard_atomic(
            l_dir,
            layer=layer_name,
            patient_id=patient_id,
            record_id=record_id,
            filename=filename,
            causality_tag=tag,
            fingerprint="a" * 64,
            upstream_fingerprint="b" * 64,
            arrays={arr_key: arr},
        )


def test_default_repo_url_and_zero_legacy_handle() -> None:
    assert DEFAULT_REPO_URL == "https://github.com/phamhungcrab/Predict-seizure.git"
    assert DEFAULT_REPO_BRANCH == "research/chb01"
    assert ("mne", "mne==1.13.2") in COLAB_PINNED_INSTALL_SPECS
    assert ("antropy", "antropy==0.2.3") in COLAB_PINNED_INSTALL_SPECS

    legacy_handle = "/".join(("myshine2k5", "Predict-seizure"))
    nb_path = REPO_ROOT / "colab" / "02_preprocessing.ipynb"
    runner_path = REPO_ROOT / "src" / "preprocessing" / "colab_runner.py"
    assert legacy_handle not in runner_path.read_text(encoding="utf-8")
    if nb_path.is_file():
        nb_txt = nb_path.read_text(encoding="utf-8")
        assert legacy_handle not in nb_txt
        assert "https://github.com/phamhungcrab/Predict-seizure.git" in nb_txt


def test_git_clone_and_exact_commit_sha_pinning(tmp_path: Path) -> None:
    origin_dir = tmp_path / "origin_repo"
    origin_dir.mkdir(parents=True)
    subprocess.check_call(["git", "init", "-b", "research/chb01"], cwd=origin_dir)
    subprocess.check_call(["git", "config", "user.email", "ci@test.local"], cwd=origin_dir)
    subprocess.check_call(["git", "config", "user.name", "CI"], cwd=origin_dir)

    pipe_stub = origin_dir / "src" / "preprocessing" / "pipeline.py"
    pipe_stub.parent.mkdir(parents=True)
    pipe_stub.write_text("# v1\n", encoding="utf-8")
    subprocess.check_call(["git", "add", "."], cwd=origin_dir)
    subprocess.check_call(["git", "commit", "-m", "commit 1"], cwd=origin_dir)
    sha1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=origin_dir, text=True).strip()

    pipe_stub.write_text("# v2\n", encoding="utf-8")
    subprocess.check_call(["git", "add", "."], cwd=origin_dir)
    subprocess.check_call(["git", "commit", "-m", "commit 2"], cwd=origin_dir)
    sha2 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=origin_dir, text=True).strip()
    assert sha1 != sha2

    clone_dst = tmp_path / "cloned_pinned"
    info = resolve_or_clone_repository(
        repo_url=str(origin_dir),
        branch="research/chb01",
        commit_sha=sha1,
        candidate_roots=[],
        clone_destination=clone_dst,
    )
    assert info["cloned_fresh"] is True
    assert info["git_commit_full"] == sha1
    assert info["pinned_commit_verified"] is True
    assert (clone_dst / "src" / "preprocessing" / "pipeline.py").read_text(encoding="utf-8") == "# v1\n"

    with pytest.raises(RepositoryPinVerificationError):
        resolve_or_clone_repository(
            repo_url=str(origin_dir),
            branch="research/chb01",
            commit_sha="deadbeef00000000000000000000000000000000",
            candidate_roots=[clone_dst],
            clone_destination=clone_dst,
        )


def test_resume_default_on_across_all_modes_and_worker_clamping() -> None:
    records = read_records_json(REPO_ROOT / "data_manifests" / "chb01_records.json")
    edf_map = {r.filename: Path(r.filename) for r in records}

    for mode in (
        PreprocessingMode.SINGLE_EDF,
        PreprocessingMode.SUBSET,
        PreprocessingMode.FULL_42_EDF,
        PreprocessingMode.RESUME,
    ):
        plan_default = select_records_for_mode(mode=mode, manifest_records=records, available_edf_map=edf_map)
        assert plan_default.effective_resume is True
        assert plan_default.force_rebuild is False

        plan_forced = select_records_for_mode(
            mode=mode,
            manifest_records=records,
            available_edf_map=edf_map,
            resume=True,
            force_rebuild=True,
        )
        assert plan_forced.effective_resume is False
        assert plan_forced.force_rebuild is True

    assert resolve_effective_resume(resume=True, force_rebuild=False) is True
    assert resolve_effective_resume(resume=True, force_rebuild=True) is False
    assert resolve_effective_workers(6, cpu_logical_cores=2) == 2
    assert resolve_effective_workers(6, cpu_logical_cores=16) == 6

    dep_info = ensure_colab_dependencies(install_if_missing=False)
    assert dep_info["verified_versions"]["mne"] is not None
    assert dep_info["verified_versions"]["antropy"] is not None


def test_full_42_edf_never_passes_on_partial_subset_or_corrupt_shards(tmp_path: Path) -> None:
    records = read_records_json(REPO_ROOT / "data_manifests" / "chb01_records.json")
    assert len(records) == 42

    # Simulate only 2 EDFs present on disk when running `full_42_edf`
    partial_map = {
        "chb01_01.edf": tmp_path / "chb01_01.edf",
        "chb01_03.edf": tmp_path / "chb01_03.edf",
    }
    plan = select_records_for_mode(
        mode=PreprocessingMode.FULL_42_EDF,
        manifest_records=records,
        available_edf_map=partial_map,
    )
    assert plan.expected_records == 42
    assert len(plan.selected_records) == 2
    assert len(plan.missing_manifest_filenames) == 40
    assert plan.is_input_complete is False

    cache_root = tmp_path / "cache"
    for rec in plan.selected_records:
        _write_dummy_complete_4layers(cache_root, "chb01", rec.record_id, rec.filename)

    class _StubReport:
        n_records = 2
        aggregate_entropy_stats = {"failed": 0, "corrupt_input": 0}

    verdict_partial = evaluate_preprocessing_verdict(
        plan=plan,
        report=_StubReport(),  # type: ignore[arg-type]
        cache_root=cache_root,
        patient_id="chb01",
    )
    assert verdict_partial.verdict == ExecutionVerdict.PARTIAL
    assert verdict_partial.expected_total_shards == 168
    assert verdict_partial.verified_complete_shards == 8

    with pytest.raises(IncompletePreprocessingError):
        evaluate_preprocessing_verdict(
            plan=plan,
            report=_StubReport(),  # type: ignore[arg-type]
            cache_root=cache_root,
            patient_id="chb01",
            strict_raise_on_non_pass=True,
        )

    # Corrupt one .npy shard -> must flip to FAILED!
    l1_npy = CacheLayout(cache_root).layer1_dir("chb01") / "chb01_rec_001__raw_eeg_uv.npy"
    raw_b = bytearray(l1_npy.read_bytes())
    raw_b[-1] ^= 0xFF
    l1_npy.write_bytes(bytes(raw_b))

    verdict_corrupt = evaluate_preprocessing_verdict(
        plan=plan,
        report=_StubReport(),  # type: ignore[arg-type]
        cache_root=cache_root,
        patient_id="chb01",
    )
    assert verdict_corrupt.verdict == ExecutionVerdict.FAILED
    assert len(verdict_corrupt.invalid_or_corrupt_shards) == 1

    # Zero available EDFs in full_42_edf -> FAILED
    plan_empty = select_records_for_mode(
        mode=PreprocessingMode.FULL_42_EDF,
        manifest_records=records,
        available_edf_map={},
    )
    verdict_empty = evaluate_preprocessing_verdict(
        plan=plan_empty,
        report=None,
        cache_root=tmp_path / "empty_cache",
        patient_id="chb01",
    )
    assert verdict_empty.verdict == ExecutionVerdict.FAILED
    assert verdict_empty.State if False else verdict_empty.verified_complete_shards == 0


def test_single_edf_real_execution_and_default_resume_skip(tmp_path: Path) -> None:
    dataset_dir = REPO_ROOT / "EEG dataset" / "chb01"
    edf_27 = dataset_dir / "chb01_27.edf"
    if not edf_27.is_file():
        pytest.skip("Local raw chb01_27.edf not present")

    records = read_records_json(REPO_ROOT / "data_manifests" / "chb01_records.json")
    channel_spec = ChannelMappingSpec.from_dict(
        json.loads((REPO_ROOT / "artifacts" / "phase01" / "chb01_channel_spec.json").read_text(encoding="utf-8"))
    )
    edf_map = {"chb01_27.edf": edf_27}
    plan = select_records_for_mode(
        mode=PreprocessingMode.SINGLE_EDF,
        manifest_records=records,
        available_edf_map=edf_map,
    )
    assert plan.expected_records == 1
    assert plan.effective_resume is True

    cache_root = tmp_path / "real_cache"
    cfg = PreprocessingPipelineConfig(
        patient_id="chb01",
        cache_root=cache_root,
        dsp=BranchAReferenceConfig(),
        entropy=EntropyConfig(),
        n_workers=1,
        materialize_layer4=True,
        resume=plan.effective_resume,
        verify_cached_sha256=True,
    )
    rep1 = run_patient_preprocessing(plan.selected_records, edf_map, channel_spec, cfg, repo_root=REPO_ROOT)
    v1 = evaluate_preprocessing_verdict(
        plan=plan,
        report=rep1,
        cache_root=cache_root,
        patient_id="chb01",
        strict_raise_on_non_pass=True,
    )
    assert v1.verdict == ExecutionVerdict.PASS
    assert v1.verified_complete_shards == 4
    assert rep1.records[0].layer1_status == "built"

    # Re-run with default resume=True (simulating re-running full/single mode without force_rebuild)
    rep2 = run_patient_preprocessing(plan.selected_records, edf_map, channel_spec, cfg, repo_root=REPO_ROOT)
    assert rep2.records[0].layer1_status == "skipped_cached"
    assert rep2.records[0].layer2_status == "skipped_cached"
    assert rep2.records[0].layer3_status == "skipped_cached"
    assert rep2.records[0].layer4_status == "skipped_cached"
