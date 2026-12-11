"""Phase 03.1 unit & regression tests: in-loop durable sync, deadline budget, 9-axis identity, and A0 reference.

Covers all 5 mandatory Phase 03.1 verification suites:
  1. Periodic in-loop training checkpoint sync -> local dir wipe -> remote restore -> bit-exact
     final weights/loss (`max_abs_err == 0.0`) + corrupted-latest remote fallback across >= 2 gens.
  2. Periodic in-loop streaming inference chunk sync -> local dir wipe -> clean remote chunk
     restore -> bit-exact identical 23-column CSV/JSONL outputs.
  3. Deadline-aware runtime budget stop inside TrainingEngine & StreamingInferenceEngine
     (`PARTIAL_BUDGET_STOP`, `completed is False`, reuse rejected) -> resume to `COMPLETE`.
  4. Full 9-axis `ArtifactIdentityContract` rejection on `sph_mode` (`countdown -> plateau`
     same-row-count & `countdown -> exclude`), `representation_mode`, `model_cfg`, `loss_alpha_fn`,
     `train_seed`, `preprocessing_fingerprint`, `protocol_id` (`A1 -> A0`), and `ConfigConflictError`.
  5. `configs/phase03_cnn_bilstm_a0_reference.yaml` validation, all 7 real `A0` folds loaded
     fail-closed via `CanonicalSplitReader`, `aug_v0_v17_reference_128hz` 4-operator audit,
     and 2-step deterministic `A0` train + inference contract pass.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pytest
import torch

from src.preprocessing.storage import shard_meta_path, write_shard_atomic
from src.repro.seed import SeedManager
from src.training.checkpoints import CheckpointContractError, CheckpointMode
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.datasets import (
    AUGMENTATION_VERSION_V0_V17_REF,
    AUGMENTATION_VERSION_V1_XDS,
    WindowSampleRef,
    aug_v0_v17_reference_128hz,
    resolve_augmentation_fn,
)
from src.training.engine import TrainingEngine, TrainingEngineConfig
from src.training.identity import (
    ArtifactIdentityMismatchError,
    ConfigConflictError,
    ExperimentConfigResolver,
    build_inference_identity_contract,
    build_training_identity_contract,
    can_reuse_completed_predictions,
    can_reuse_completed_training_fold,
)
from src.training.inference import (
    PREDICTION_COLUMNS_23,
    StreamingInferenceConfig,
    StreamingInferenceEngine,
)
from src.training.split_reader import CanonicalSplitFold, CanonicalSplitReader

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_fold(
    tmp_path: Path,
    *,
    protocol_id: str = "A1",
    n_bands: int = 5,
    n_channels: int = 4,
    time_steps: int = 64,
    seed: int = 321,
) -> tuple[CanonicalSplitFold, Path, Path]:
    """Create a fast synthetic 4-role sharded fold executing in < 2s on CPU."""
    rng = np.random.default_rng(seed)
    t_dir = tmp_path / "cache" / "temporal"
    e_dir = tmp_path / "cache" / "entropy"

    role_specs: dict[str, list[tuple[str, int, int]]] = {
        "fit_train": [("p31_rec_01", 6, 12), ("p31_rec_02", 4, 10)],
        "inner_validation": [("p31_rec_03", 3, 5)],
        "calibration": [("p31_rec_04", 2, 4)],
        "outer_test": [("p31_rec_05", 3, 5), ("p31_rec_06", 0, 6)],
    }

    role_record_ids: dict[str, tuple[str, ...]] = {}
    role_filenames: dict[str, tuple[str, ...]] = {}
    role_event_ids: dict[str, tuple[str, ...]] = {}
    role_dep_ids: dict[str, tuple[str, ...]] = {}
    role_samples: dict[str, tuple[WindowSampleRef, ...]] = {}

    time_cursor = 0.0
    for role_idx, (role, rec_list) in enumerate(role_specs.items()):
        rec_ids: list[str] = []
        fnames: list[str] = []
        samples_list: list[WindowSampleRef] = []

        for rec_id, n_pos, n_neg in rec_list:
            n_win = n_pos + n_neg
            rec_ids.append(rec_id)
            fnames.append(f"{rec_id}.edf")

            x_mb = rng.standard_normal((n_win, n_bands, n_channels, time_steps)).astype(np.float32)
            se = rng.uniform(0.2, 1.5, size=(n_win, n_channels)).astype(np.float32)
            spe = rng.uniform(0.3, 0.95, size=(n_win, n_channels)).astype(np.float32)
            pe = rng.uniform(0.4, 0.99, size=(n_win, n_channels)).astype(np.float32)
            starts = np.arange(n_win, dtype=np.int64) * 1280
            ends = starts + 2560

            write_shard_atomic(
                t_dir,
                layer="branch_a_layer4",
                patient_id="syn31",
                record_id=rec_id,
                filename=f"{rec_id}.edf",
                causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
                fingerprint=f"fp_t_{rec_id}_v1",
                upstream_fingerprint=f"fp_u_{rec_id}_v1",
                arrays={"X_multiband": x_mb, "start_samples": starts, "end_samples": ends},
            )
            write_shard_atomic(
                e_dir,
                layer="branch_a_layer3",
                patient_id="syn31",
                record_id=rec_id,
                filename=f"{rec_id}.edf",
                causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
                fingerprint=f"fp_e_{rec_id}_v1",
                upstream_fingerprint=f"fp_t_{rec_id}_v1",
                arrays={
                    "SE": se,
                    "SPE": spe,
                    "PE": pe,
                    "start_samples": starts,
                    "end_samples": ends,
                },
            )

            for i in range(n_win):
                if i < n_neg:
                    lbl = 0.0
                    lbl_cls = "interictal"
                    tts_val = float("nan")
                    ev_id: str | None = None
                elif i == n_win - 1 and n_pos >= 2:
                    lbl = 0.97
                    lbl_cls = "sph"
                    tts_val = 25.0
                    ev_id = f"syn31_ev_{role_idx}"
                else:
                    lbl = 0.55 + 0.05 * (i - n_neg)
                    lbl_cls = "preictal"
                    tts_val = 600.0 - 30.0 * (i - n_neg)
                    ev_id = f"syn31_ev_{role_idx}"

                p_start = time_cursor + float(i) * 5.0
                p_end = p_start + 10.0
                samples_list.append(
                    WindowSampleRef(
                        patient_id="syn31",
                        record_id=rec_id,
                        window_id=f"{rec_id}_w{i:04d}",
                        local_window_idx=i,
                        start_sample=int(starts[i]),
                        end_sample=int(ends[i]),
                        label=float(min(lbl, 0.97)),
                        label_class=lbl_cls,
                        tts=tts_val,
                        event_id=ev_id,
                        sampling_rate=256.0,
                        segment_id="seg_00",
                        patient_start_time=p_start,
                        patient_end_time=p_end,
                    )
                )
            time_cursor += float(n_win) * 10.0 + 100.0

        role_record_ids[role] = tuple(rec_ids)
        role_filenames[role] = tuple(fnames)
        role_event_ids[role] = (f"syn31_ev_{role_idx}",)
        role_dep_ids[role] = (f"syn31_grp_{role_idx}",)
        role_samples[role] = tuple(samples_list)

    fold = CanonicalSplitFold(
        patient_id="syn31",
        protocol_id=protocol_id,
        fold_id=0,
        split_seed=42,
        preictal_horizon_s=1800.0,
        sph_s=60.0,
        post_ictal_s=120.0,
        label_smooth=0.03,
        channel_mapping_id="syn31_4ch",
        dataset_fingerprint="syn31_ds_fp_112233445566",
        split_fingerprint=f"syn31_sp_fp_{protocol_id}",
        role_record_ids=role_record_ids,
        role_filenames=role_filenames,
        role_event_ids=role_event_ids,
        role_dependency_group_ids=role_dep_ids,
        role_samples=role_samples,
    )
    return fold, t_dir, e_dir


def _fast_engine_cfg(**overrides: Any) -> TrainingEngineConfig:
    base: dict[str, Any] = {
        "experiment_id": "p31_test_exp",
        "branch": "branch_a",
        "model_cfg": {"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
        "epochs": 2,
        "batch_size": 8,
        "eval_batch_size": 8,
        "sph_mode": "exclude",
        "imbalance_policy": "epoch_resampled_2to1",
        "augmentation_version": AUGMENTATION_VERSION_V1_XDS,
        "precision_mode": "fp32",
        "num_workers": 0,
        "persistent_workers": False,
        "pin_memory": False,
        "keep_generations": 2,
        "keep_remote_generations": 2,
        "sync_every_n_epochs": 1,
        "record_step_telemetry": True,
    }
    base.update(overrides)
    return TrainingEngineConfig(**base)


def test_01_periodic_training_sync_wipe_restore_and_remote_corrupt_fallback(tmp_path: Path) -> None:
    """Periodic in-loop sync -> stop -> wipe local dir -> restore remote -> bit-exact + corrupt fallback."""
    torch.use_deterministic_algorithms(True)
    fold, t_dir, e_dir = _make_synthetic_fold(tmp_path)

    cfg = _fast_engine_cfg(checkpoint_every_n_steps=1, sync_every_n_steps=1)

    # Uninterrupted baseline Run A.
    dir_a = tmp_path / "run_a"
    sum_a = TrainingEngine(
        config=cfg,
        fold=fold,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=dir_a,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
    ).run(resume=False)
    assert sum_a["completed"] is True
    assert sum_a["status"] == "COMPLETE"

    # Interrupted Run B1 with periodic durable sync into remote mirror.
    dir_b = tmp_path / "run_b_local"
    remote_dir = tmp_path / "remote_mirror_train"
    sum_b1 = TrainingEngine(
        config=cfg,
        fold=fold,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=dir_b,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
        durable_sync_dir=remote_dir,
    ).run(resume=False, stop_after_global_step=2)

    assert sum_b1["completed"] is False
    assert sum_b1["status"] == "PARTIAL_INTERRUPTED"
    assert sum_b1["interruption_class"] == "controlled_process_stop"
    assert sum_b1["durable_sync_receipt"]["enabled"] is True
    assert sum_b1["durable_sync_receipt"]["n_sync_events"] >= 2

    # Verify >= 2 verified generations + latest_manifest.json exist on remote mirror!
    rem_ckpts = remote_dir / "checkpoints"
    assert (rem_ckpts / "gen_000001.pt").is_file()
    assert (rem_ckpts / "gen_000002.pt").is_file()
    assert (rem_ckpts / "latest_manifest.json").is_file()
    lm = json.loads((rem_ckpts / "latest_manifest.json").read_text(encoding="utf-8"))
    assert lm["latest_generation_id"] == 2
    assert len(lm["generations"]) == 2

    # Completely WIPE local output_dir (simulating fresh Colab VM SSD)!
    shutil.rmtree(dir_b)
    assert not dir_b.exists()

    # Resume Run B2 in empty local dir -> auto-restores from remote_dir and finishes BIT-EXACT!
    sum_b2 = TrainingEngine(
        config=cfg,
        fold=fold,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=dir_b,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
        durable_sync_dir=remote_dir,
    ).run(resume=True, resume_mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME)

    assert sum_b2["completed"] is True
    assert sum_b2["status"] == "COMPLETE"
    assert sum_b2["resume_report"]["resumed"] is True
    assert sum_b2["resume_report"]["durable_restore_report"]["restored"] is True
    assert sum_b2["final_param_l2_norm"] == sum_a["final_param_l2_norm"]

    sd_a = torch.load(Path(sum_a["latest_checkpoint_path"]), map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    sd_b = torch.load(Path(sum_b2["latest_checkpoint_path"]), map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), f"Parameter '{k}' diverged after remote wipe-restore!"

    # Now simulate corrupting the NEWEST remote generation after upload -> fallback to previous!
    remote_latest_lm = json.loads((rem_ckpts / "latest_manifest.json").read_text(encoding="utf-8"))
    newest_gid = int(remote_latest_lm["latest_generation_id"])
    prev_gid = sorted([int(g["generation_id"]) for g in remote_latest_lm["generations"]])[-2]
    (rem_ckpts / f"gen_{newest_gid:06d}.pt").write_bytes(b"corrupt_remote_bytes")

    fresh_dir_c = tmp_path / "run_c_corrupt_fallback"
    sync_mgr = DurableCloudSyncManager(durable_sync_dir=remote_dir, keep_remote_generations=2)
    restore_rep = sync_mgr.restore_training_checkpoints(fresh_dir_c / "checkpoints")
    assert restore_rep["restored"] is True
    assert restore_rep["fell_back_to_previous_remote"] is True
    assert prev_gid in restore_rep["valid_generations_restored"]
    assert any(c["generation_id"] == newest_gid for c in restore_rep["corrupt_remote_generations"])


def test_02_periodic_inference_chunk_sync_wipe_and_clean_restore(tmp_path: Path) -> None:
    """Periodic inference chunk sync -> stop -> wipe local dir -> remote chunk restore -> bit-exact."""
    torch.use_deterministic_algorithms(True)
    fold, t_dir, e_dir = _make_synthetic_fold(tmp_path)

    train_dir = tmp_path / "train_for_inf"
    tr_sum = TrainingEngine(
        config=_fast_engine_cfg(epochs=1),
        fold=fold,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=train_dir,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
    ).run(resume=False)
    best_ckpt = Path(tr_sum["best_checkpoint_path"])

    inf_cfg = StreamingInferenceConfig(
        experiment_id="p31_test_exp",
        branch="branch_a",
        model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
        roles=("inner_validation", "calibration", "outer_test"),
        batch_size=4,
        sph_mode="countdown",
        use_best_model_state=True,
        seed=42,
        sync_every_n_records=1,
    )

    # Uninterrupted baseline inference.
    inf_a_dir = tmp_path / "inf_a"
    res_a = StreamingInferenceEngine(
        config=inf_cfg,
        fold=fold,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_a_dir,
        device="cpu",
    ).run(resume=False)
    assert res_a["completed"] is True
    assert res_a["status"] == "COMPLETE"
    assert tuple(res_a["merged"]["manifest"]["columns"]) == PREDICTION_COLUMNS_23

    # Interrupted inference synced to remote mirror -> wipe local -> resume from remote!
    inf_b_dir = tmp_path / "inf_b_local"
    remote_inf_dir = tmp_path / "remote_mirror_inf"
    res_b1 = StreamingInferenceEngine(
        config=inf_cfg,
        fold=fold,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_b_dir,
        device="cpu",
        durable_sync_dir=remote_inf_dir,
    ).run(resume=True, stop_after_records=1)
    assert res_b1["completed"] is False
    assert res_b1["status"] == "PARTIAL_INTERRUPTED"
    assert res_b1["computed_records"] == 1
    assert not (inf_b_dir / "predictions_manifest.sha256.json").exists()
    assert not (remote_inf_dir / "predictions_manifest.sha256.json").exists()
    assert len(list((remote_inf_dir / "chunks").glob("*.jsonl.sha256.json"))) == 1

    # Wipe local inference dir completely!
    shutil.rmtree(inf_b_dir)
    assert not inf_b_dir.exists()

    # Resume in empty local dir -> restores 1 chunk from remote, computes remaining, matches bit-exact!
    res_b2 = StreamingInferenceEngine(
        config=inf_cfg,
        fold=fold,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_b_dir,
        device="cpu",
        durable_sync_dir=remote_inf_dir,
    ).run(resume=True)
    assert res_b2["completed"] is True
    assert res_b2["status"] == "COMPLETE"
    assert res_b2["reused_records"] == 1
    assert res_b2["computed_records"] == res_a["total_records"] - 1
    assert (remote_inf_dir / "predictions_manifest.sha256.json").is_file()
    assert (
        res_b2["merged"]["manifest"]["files"]["predictions.csv"]["sha256"]
        == res_a["merged"]["manifest"]["files"]["predictions.csv"]["sha256"]
    )
    assert (
        res_b2["merged"]["manifest"]["files"]["predictions.jsonl"]["sha256"]
        == res_a["merged"]["manifest"]["files"]["predictions.jsonl"]["sha256"]
    )


def test_03_deadline_runtime_budget_stop_and_resume_to_complete(tmp_path: Path) -> None:
    """Deadline-aware budget stop in TrainingEngine & StreamingInferenceEngine -> PARTIAL_BUDGET_STOP -> COMPLETE."""
    torch.use_deterministic_algorithms(True)
    fold, t_dir, e_dir = _make_synthetic_fold(tmp_path)

    # 1. TrainingEngine budget stop (tiny max_runtime_seconds triggers cleanly after step 1).
    tr_dir = tmp_path / "budget_train"
    rem_tr = tmp_path / "budget_train_remote"
    cfg_tight = _fast_engine_cfg(
        epochs=2,
        max_runtime_seconds=1e-5,
        deadline_safety_margin_s=0.0,
    )
    eng_tight = TrainingEngine(
        config=cfg_tight,
        fold=fold,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=tr_dir,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
        durable_sync_dir=rem_tr,
    )
    sum_part = eng_tight.run(resume=False)
    assert sum_part["completed"] is False
    assert sum_part["status"] == "PARTIAL_BUDGET_STOP"
    assert sum_part["interruption_class"] == "runtime_budget_deadline"
    ok_reuse_part, details_part = can_reuse_completed_training_fold(tr_dir, eng_tight.artifact_identity)
    assert ok_reuse_part is False
    assert details_part["reason"] == "fold_not_complete"

    # Resume training without tight budget -> reaches COMPLETE and passes reuse gate!
    cfg_open = _fast_engine_cfg(epochs=2, max_runtime_seconds=None)
    eng_open = TrainingEngine(
        config=cfg_open,
        fold=fold,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=tr_dir,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
        durable_sync_dir=rem_tr,
    )
    sum_done = eng_open.run(resume=True, resume_mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME)
    assert sum_done["completed"] is True
    assert sum_done["status"] == "COMPLETE"
    ok_reuse_done, _ = can_reuse_completed_training_fold(tr_dir, eng_open.artifact_identity)
    assert ok_reuse_done is True

    # 2. StreamingInferenceEngine budget stop -> PARTIAL_BUDGET_STOP -> resume to COMPLETE!
    best_ckpt = Path(sum_done["best_checkpoint_path"])
    inf_dir = tmp_path / "budget_inf"
    rem_inf = tmp_path / "budget_inf_remote"
    inf_tight = StreamingInferenceEngine(
        config=StreamingInferenceConfig(
            experiment_id="p31_test_exp",
            branch="branch_a",
            model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=4,
            sph_mode="countdown",
            seed=42,
            max_runtime_seconds=1e-5,
            deadline_safety_margin_s=0.0,
        ),
        fold=fold,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_dir,
        device="cpu",
        durable_sync_dir=rem_inf,
    )
    res_inf_part = inf_tight.run(resume=True)
    assert res_inf_part["completed"] is False
    assert res_inf_part["status"] == "PARTIAL_BUDGET_STOP"
    assert res_inf_part["remaining_records"] > 0
    assert (inf_dir / "inference_status.json").is_file()
    assert (rem_inf / "inference_status.json").is_file()
    assert not (inf_dir / "predictions_manifest.sha256.json").exists()
    ok_pred_part, _ = can_reuse_completed_predictions(inf_dir, inf_tight.artifact_identity)
    assert ok_pred_part is False

    # Resume inference without budget cap -> COMPLETE!
    inf_open = StreamingInferenceEngine(
        config=StreamingInferenceConfig(
            experiment_id="p31_test_exp",
            branch="branch_a",
            model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=4,
            sph_mode="countdown",
            seed=42,
            max_runtime_seconds=None,
        ),
        fold=fold,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_dir,
        device="cpu",
        durable_sync_dir=rem_inf,
    )
    res_inf_done = inf_open.run(resume=True)
    assert res_inf_done["completed"] is True
    assert res_inf_done["status"] == "COMPLETE"
    assert res_inf_done["reused_records"] >= 1
    ok_pred_done, _ = can_reuse_completed_predictions(
        inf_dir,
        inf_open.artifact_identity,
        expected_checkpoint_fingerprint=inf_open.checkpoint_fingerprint,
    )
    assert ok_pred_done is True


def test_04_nine_axis_artifact_identity_and_config_conflict_rejection(tmp_path: Path) -> None:
    """Verify all 9 identity axes reject stale reuse/resume and ExperimentConfigResolver rejects conflicts."""
    torch.use_deterministic_algorithms(True)
    fold_a1, t_dir, e_dir = _make_synthetic_fold(tmp_path, protocol_id="A1")
    fold_a0 = CanonicalSplitFold(
        patient_id=fold_a1.patient_id,
        protocol_id="A0",
        fold_id=fold_a1.fold_id,
        split_seed=fold_a1.split_seed,
        preictal_horizon_s=fold_a1.preictal_horizon_s,
        sph_s=fold_a1.sph_s,
        post_ictal_s=fold_a1.post_ictal_s,
        label_smooth=fold_a1.label_smooth,
        channel_mapping_id=fold_a1.channel_mapping_id,
        dataset_fingerprint=fold_a1.dataset_fingerprint,
        split_fingerprint="syn31_sp_fp_A0",
        role_record_ids=fold_a1.role_record_ids,
        role_filenames=fold_a1.role_filenames,
        role_event_ids=fold_a1.role_event_ids,
        role_dependency_group_ids=fold_a1.role_dependency_group_ids,
        role_samples=fold_a1.role_samples,
    )

    tr_dir = tmp_path / "id_train"
    cfg_base = _fast_engine_cfg(epochs=1, sph_mode="countdown")
    eng_base = TrainingEngine(
        config=cfg_base,
        fold=fold_a1,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=tr_dir,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
    )
    tr_sum = eng_base.run(resume=False)
    assert can_reuse_completed_training_fold(tr_dir, eng_base.artifact_identity)[0] is True

    # Test training reuse rejection across every axis mutation!
    mutated_training_cases: list[tuple[str, CanonicalSplitFold, TrainingEngineConfig, int]] = [
        ("sph_plateau_same_rows", fold_a1, _fast_engine_cfg(epochs=1, sph_mode="plateau"), 42),
        ("sph_exclude", fold_a1, _fast_engine_cfg(epochs=1, sph_mode="exclude"), 42),
        ("representation_mode", fold_a1, _fast_engine_cfg(epochs=1, sph_mode="countdown", representation_mode="multiband_256hz"), 42),
        ("model_cfg", fold_a1, _fast_engine_cfg(epochs=1, sph_mode="countdown", model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4, "lstm_hidden": 16}), 42),
        ("loss_alpha_fn", fold_a1, _fast_engine_cfg(epochs=1, sph_mode="countdown", loss_alpha_fn=5.0), 42),
        ("train_seed", fold_a1, _fast_engine_cfg(epochs=1, sph_mode="countdown"), 43),
        ("protocol_A1_to_A0", fold_a0, _fast_engine_cfg(epochs=1, sph_mode="countdown"), 42),
    ]
    for label, f_mut, c_mut, seed_mut in mutated_training_cases:
        eng_mut = TrainingEngine(
            config=c_mut,
            fold=f_mut,
            temporal_layer_dir=t_dir,
            entropy_layer_dir=e_dir,
            output_dir=tr_dir,
            seed_manager=SeedManager.from_master_seed(seed_mut),
            device="cpu",
        )
        ok, details = can_reuse_completed_training_fold(tr_dir, eng_mut.artifact_identity)
        assert ok is False, f"Expected training reuse rejection on '{label}', got reuse=True!"
        assert details["reason"] == "identity_mismatch"

        # Checkpoint resume on same dir MUST also reject fail-closed!
        with pytest.raises((CheckpointContractError, ArtifactIdentityMismatchError)):
            eng_mut.run(resume=True, resume_mode=CheckpointMode.ORDINARY_RESUME)

    # Run complete streaming inference under sph_mode="countdown"
    best_ckpt = Path(tr_sum["best_checkpoint_path"])
    inf_dir = tmp_path / "id_inf"
    inf_cfg_cnt = StreamingInferenceConfig(
        experiment_id="p31_test_exp",
        branch="branch_a",
        model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
        roles=("inner_validation", "calibration", "outer_test"),
        batch_size=4,
        sph_mode="countdown",
        seed=42,
    )
    inf_cnt = StreamingInferenceEngine(
        config=inf_cfg_cnt,
        fold=fold_a1,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_dir,
        device="cpu",
    )
    inf_cnt.run(resume=False)
    assert can_reuse_completed_predictions(inf_dir, inf_cnt.artifact_identity)[0] is True

    # Changing inference sph_mode countdown -> plateau (IDENTICAL n_rows!) MUST invalidate BOTH
    # `_is_valid_cached_chunk` AND `can_reuse_completed_predictions`!
    inf_plat = StreamingInferenceEngine(
        config=StreamingInferenceConfig(
            experiment_id="p31_test_exp",
            branch="branch_a",
            model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=4,
            sph_mode="plateau",
            seed=42,
        ),
        fold=fold_a1,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_dir,
        device="cpu",
    )
    val_recs = fold_a1.samples_for_role("inner_validation", sph_mode="plateau")
    assert len(val_recs) == len(fold_a1.samples_for_role("inner_validation", sph_mode="countdown"))
    assert (
        inf_plat._is_valid_cached_chunk(
            split_role="inner_validation",
            record_id=fold_a1.role_record_ids["inner_validation"][0],
            record_samples=val_recs,
        )
        is False
    )
    assert can_reuse_completed_predictions(inf_dir, inf_plat.artifact_identity)[0] is False

    # Changing sph_mode countdown -> exclude, seed 42 -> 43, representation_mode, and preprocessing_fingerprint!
    for alt_cfg in (
        StreamingInferenceConfig(
            experiment_id="p31_test_exp",
            branch="branch_a",
            model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=4,
            sph_mode="exclude",
            seed=42,
        ),
        StreamingInferenceConfig(
            experiment_id="p31_test_exp",
            branch="branch_a",
            model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=4,
            sph_mode="countdown",
            seed=43,
        ),
        StreamingInferenceConfig(
            experiment_id="p31_test_exp",
            branch="branch_a",
            model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=4,
            sph_mode="countdown",
            representation_mode="multiband_256hz",
            seed=42,
        ),
    ):
        alt_eng = StreamingInferenceEngine(
            config=alt_cfg,
            fold=fold_a1,
            checkpoint_path=best_ckpt,
            temporal_layer_dir=t_dir,
            entropy_layer_dir=e_dir,
            output_dir=inf_dir,
            device="cpu",
        )
        assert can_reuse_completed_predictions(inf_dir, alt_eng.artifact_identity)[0] is False
        assert (
            alt_eng._is_valid_cached_chunk(
                split_role="inner_validation",
                record_id=fold_a1.role_record_ids["inner_validation"][0],
                record_samples=fold_a1.samples_for_role("inner_validation", sph_mode=alt_cfg.sph_mode),
            )
            is False
        )

    # Mutate an on-disk shard fingerprint -> preprocessing_fingerprint changes -> invalidates BOTH train & pred reuse!
    meta_file = shard_meta_path(t_dir, "p31_rec_03")
    meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
    meta_obj["fingerprint"] = "fp_t_p31_rec_03_MUTATED_v2"
    meta_file.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")

    new_tr_id = build_training_identity_contract(
        fold=fold_a1,
        config=cfg_base,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        train_seed=42,
        split_seed=42,
        config_fingerprint=eng_base.config_fingerprint,
    )
    assert new_tr_id.preprocessing_fingerprint != eng_base.artifact_identity.preprocessing_fingerprint
    assert can_reuse_completed_training_fold(tr_dir, new_tr_id)[0] is False

    new_inf_id = build_inference_identity_contract(
        fold=fold_a1,
        config=inf_cfg_cnt,
        checkpoint_meta=inf_cnt.checkpoint_meta,
        model_cfg=inf_cnt.model_cfg,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        ordered_role_samples=[(r, recs) for r, _, recs in inf_cnt._ordered_tasks],
    )
    assert new_inf_id.preprocessing_fingerprint != inf_cnt.artifact_identity.preprocessing_fingerprint
    assert can_reuse_completed_predictions(inf_dir, new_inf_id)[0] is False

    # ExperimentConfigResolver fail-closed contradiction checks (PATIENT / BRANCH / MODEL overrides)!
    base_yaml = REPO_ROOT / "configs" / "phase03_cnn_bilstm.yaml"
    with pytest.raises(ConfigConflictError, match="Patient conflict"):
        ExperimentConfigResolver.resolve_experiment_config(
            base_yaml,
            overrides={"patient_id": "chb02"},
            repo_root=REPO_ROOT,
        )
    with pytest.raises(ConfigConflictError, match="Branch conflict"):
        ExperimentConfigResolver.resolve_experiment_config(
            base_yaml,
            overrides={"branch": "branch_b"},
            repo_root=REPO_ROOT,
        )
    with pytest.raises(ConfigConflictError, match="not registered"):
        ExperimentConfigResolver.resolve_experiment_config(
            base_yaml,
            overrides={"model_id": "nonexistent_arch"},
            repo_root=REPO_ROOT,
        )


def test_05_a0_reference_config_7fold_fail_closed_and_contract_smoke(tmp_path: Path) -> None:
    """Validate A0 reference YAML, all 7 real chb01 A0 folds, aug_v0 operators, and 2-step smoke pass."""
    a0_yaml = REPO_ROOT / "configs" / "phase03_cnn_bilstm_a0_reference.yaml"
    assert a0_yaml.is_file()

    resolved = ExperimentConfigResolver.resolve_experiment_config(
        a0_yaml,
        repo_root=REPO_ROOT,
        validate_manifests_on_disk=True,
    )
    assert resolved["experiment_id"] == "phase03_cnn_bilstm_chb01_a0_reference"
    assert resolved["architecture_slot"] == 1
    assert resolved["reference_framing"] == "upstream_aligned_pytorch_reference_not_exact_legacy_reproduction"
    assert resolved["dataset"]["protocol_id"] == "A0"
    assert resolved["training"]["sph_mode"] == "countdown"
    assert resolved["training"]["imbalance_policy"] == "static_v17_2to1"
    assert resolved["training"]["augmentation_version"] == AUGMENTATION_VERSION_V0_V17_REF
    assert resolved["training"]["epochs"] == 30
    handoff_names = [m["name"] for m in resolved["evaluation_handoff"]["phase04_thresholding_methods"]]
    assert handoff_names == ["APT", "LTT"]

    # Load ALL 7 real A0 folds fail-closed via CanonicalSplitReader!
    reader = CanonicalSplitReader(
        split_manifest_path=REPO_ROOT / resolved["paths"]["split_manifest"],
        records_manifest_path=REPO_ROOT / resolved["paths"]["records_json"],
        seizure_events_path=REPO_ROOT / resolved["paths"]["events_csv"],
    )
    assert reader.available_fold_ids() == [0, 1, 2, 3, 4, 5, 6]
    for fid in range(7):
        fold_k = reader.load_fold(fid)
        assert fold_k.protocol_id == "A0"
        assert fold_k.patient_id == "chb01"
        assert fold_k.assert_strict_disjointness()["disjoint_verified"] is True

    # If local chb01 4-layer cache is present, also verify Fold 0 on-disk shard bounds align!
    local_t = REPO_ROOT / "cache" / resolved["paths"]["temporal_layer_rel"]
    local_e = REPO_ROOT / "cache" / resolved["paths"]["entropy_layer_rel"]
    if local_t.is_dir() and local_e.is_dir():
        fold0_disk = reader.load_fold(
            0,
            shard_dirs_to_verify=(local_t, local_e),
            roles_to_verify_on_disk=("fit_train", "inner_validation", "calibration", "outer_test"),
        )
        assert fold0_disk.protocol_id == "A0"

    # Verify aug_v0_v17_reference_128hz resolves and runs deterministically across all 4 operators.
    aug_fn = resolve_augmentation_fn(AUGMENTATION_VERSION_V0_V17_REF)
    assert aug_fn is aug_v0_v17_reference_128hz
    x_sample = np.arange(5 * 4 * 32, dtype=np.float32).reshape(5, 4, 32) / 100.0
    out_1 = aug_fn(x_sample, np.random.default_rng(100))
    out_2 = aug_fn(x_sample, np.random.default_rng(100))
    assert np.array_equal(out_1, out_2)
    assert out_1.shape == x_sample.shape and out_1.dtype == np.float32

    # Run a fast 2-step deterministic A0 train + inference contract pass on synthetic fixture!
    torch.use_deterministic_algorithms(True)
    syn_a0, syn_t, syn_e = _make_synthetic_fold(tmp_path, protocol_id="A0")
    tr_dir = tmp_path / "a0_smoke_train"
    a0_cfg = _fast_engine_cfg(
        experiment_id="phase03_cnn_bilstm_chb01_a0_reference",
        epochs=1,
        sph_mode="countdown",
        imbalance_policy="static_v17_2to1",
        augmentation_version=AUGMENTATION_VERSION_V0_V17_REF,
    )
    a0_sum = TrainingEngine(
        config=a0_cfg,
        fold=syn_a0,
        temporal_layer_dir=syn_t,
        entropy_layer_dir=syn_e,
        output_dir=tr_dir,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
    ).run(resume=False)
    assert a0_sum["completed"] is True
    assert a0_sum["status"] == "COMPLETE"
    assert a0_sum["protocol_id"] == "A0"

    inf_dir = tmp_path / "a0_smoke_inf"
    a0_inf = StreamingInferenceEngine(
        config=StreamingInferenceConfig(
            experiment_id="phase03_cnn_bilstm_chb01_a0_reference",
            branch="branch_a",
            model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            roles=("inner_validation", "calibration", "outer_test"),
            batch_size=4,
            sph_mode="countdown",
            seed=42,
        ),
        fold=syn_a0,
        checkpoint_path=Path(a0_sum["best_checkpoint_path"]),
        temporal_layer_dir=syn_t,
        entropy_layer_dir=syn_e,
        output_dir=inf_dir,
        device="cpu",
    ).run(resume=False)
    assert a0_inf["completed"] is True
    assert a0_inf["status"] == "COMPLETE"
    assert tuple(a0_inf["merged"]["manifest"]["columns"]) == PREDICTION_COLUMNS_23
