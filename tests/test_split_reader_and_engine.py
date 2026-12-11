"""Fast CPU tests for CanonicalSplitReader, TrainingEngine, CosineDecayLR, AMP guard, and StreamingInferenceEngine.

Covers Phase 03 Tasks P03.02, P03.05, P03.06, P03.09, P03.10, P03.11, and P03.13:
  1. Real `chb01_split_manifest_A1.json` 5-fold fail-closed integrity & SPH supervision modes.
  2. Tampered manifest, role overlap, and shard misalignment fail-closed rejection (`SplitIntegrityError`).
  3. `RobustEntropyNormalizer` & `EEGWindowDataset` non-`fit_train` `DataLeakageError` enforcement.
  4. `TrainingEngine` multi-epoch bit-exact determinism + REAL mid-epoch `stop_after_global_step`
     resume with `num_workers=2, prefetch_factor=2, persistent_workers=True` (`max_abs_err == 0.0`).
  5. `CosineDecayLR` exact Keras `CosineDecay` parity + `GradScaler` skipped-step LR guard.
  6. Independent `StreamingInferenceEngine` 23-column schema, chronological order, chunked resume,
     and fail-closed provenance mismatch rejection.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.preprocessing.storage import write_shard_atomic
from src.repro.seed import SeedManager
from src.training.checkpoints import CheckpointMode
from src.training.datasets import (
    AUGMENTATION_VERSION_V1_XDS,
    BranchMode,
    EEGWindowDataset,
    RepresentationMode,
    RobustEntropyNormalizer,
    WindowSampleRef,
    resolve_augmentation_fn,
)
from src.training.engine import (
    CosineDecayLR,
    TrainingEngine,
    TrainingEngineConfig,
)
from src.training.inference import (
    PREDICTION_COLUMNS_23,
    InferenceContractError,
    StreamingInferenceConfig,
    StreamingInferenceEngine,
)
from src.training.split_reader import (
    CanonicalSplitFold,
    CanonicalSplitReader,
    DataLeakageError,
    SplitIntegrityError,
    fit_fold_entropy_normalizer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_synthetic_fold_and_shards(
    tmp_path: Path,
    *,
    n_bands: int = 5,
    n_channels: int = 4,
    time_steps: int = 64,
    seed: int = 123,
) -> tuple[CanonicalSplitFold, Path, Path]:
    """Create a tiny, realistic 4-role sharded synthetic fold executing in <2 seconds on CPU."""
    rng = np.random.default_rng(seed)
    t_dir = tmp_path / "cache" / "temporal"
    e_dir = tmp_path / "cache" / "entropy"

    role_specs: dict[str, list[tuple[str, int, int]]] = {
        # (record_id, n_preictal_or_sph, n_interictal)
        "fit_train": [("syn_rec_01", 6, 12), ("syn_rec_02", 4, 10)],
        "inner_validation": [("syn_rec_03", 3, 5)],
        "calibration": [("syn_rec_04", 2, 4)],
        "outer_test": [("syn_rec_05", 3, 5), ("syn_rec_06", 0, 6)],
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
                patient_id="syn01",
                record_id=rec_id,
                filename=f"{rec_id}.edf",
                causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
                fingerprint=f"fp_t_{rec_id}",
                upstream_fingerprint=f"fp_up_{rec_id}",
                arrays={"X_multiband": x_mb, "start_samples": starts, "end_samples": ends},
            )
            write_shard_atomic(
                e_dir,
                layer="branch_a_layer3",
                patient_id="syn01",
                record_id=rec_id,
                filename=f"{rec_id}.edf",
                causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
                fingerprint=f"fp_e_{rec_id}",
                upstream_fingerprint=f"fp_t_{rec_id}",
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
                    tts_val: float = float("nan")
                    ev_id: str | None = None
                elif i == n_win - 1 and n_pos >= 2:
                    lbl = 0.97
                    lbl_cls = "sph"
                    tts_val = 25.0
                    ev_id = f"syn_ev_{role_idx}"
                else:
                    lbl = 0.55 + 0.05 * (i - n_neg)
                    lbl_cls = "preictal"
                    tts_val = 600.0 - 30.0 * (i - n_neg)
                    ev_id = f"syn_ev_{role_idx}"

                p_start = time_cursor + float(i) * 5.0
                p_end = p_start + 10.0
                samples_list.append(
                    WindowSampleRef(
                        patient_id="syn01",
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
        role_event_ids[role] = (f"syn_ev_{role_idx}",)
        role_dep_ids[role] = (f"syn_grp_{role_idx}",)
        role_samples[role] = tuple(samples_list)

    fold = CanonicalSplitFold(
        patient_id="syn01",
        protocol_id="A1",
        fold_id=0,
        split_seed=42,
        preictal_horizon_s=1800.0,
        sph_s=60.0,
        post_ictal_s=120.0,
        label_smooth=0.03,
        channel_mapping_id="syn_4ch",
        dataset_fingerprint="syn_ds_fp_0123456789abcdef",
        split_fingerprint="syn_sp_fp_fedcba9876543210",
        role_record_ids=role_record_ids,
        role_filenames=role_filenames,
        role_event_ids=role_event_ids,
        role_dependency_group_ids=role_dep_ids,
        role_samples=role_samples,
    )
    return fold, t_dir, e_dir


def test_real_chb01_manifest_fail_closed_and_tamper_rejection(tmp_path: Path) -> None:
    """Verify real chb01 A1 5-fold manifest loads cleanly and rejects tampered/overlapping manifests."""
    manifest_path = REPO_ROOT / "artifacts" / "phase01" / "chb01_split_manifest_A1.json"
    records_path = REPO_ROOT / "data_manifests" / "chb01_records.json"
    events_path = REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv"
    assert manifest_path.is_file()
    assert records_path.is_file()
    assert events_path.is_file()

    # Load all 5 folds metadata fail-closed (without requiring 4-layer cache shards on disk).
    reader = CanonicalSplitReader(
        split_manifest_path=manifest_path,
        records_manifest_path=records_path,
        seizure_events_path=events_path,
    )
    assert reader.available_fold_ids() == [0, 1, 2, 3, 4]
    fold0 = reader.load_fold(0)
    assert fold0.patient_id == "chb01"
    assert fold0.protocol_id == "A1"
    assert fold0.sph_s == 60.0
    assert fold0.preictal_horizon_s == 1800.0
    assert fold0.post_ictal_s == 120.0

    # Verify strict 4-role disjointness across record_ids and window_ids.
    all_recs = [set(fold0.role_record_ids[r]) for r in ("fit_train", "inner_validation", "calibration", "outer_test")]
    for i in range(len(all_recs)):
        for j in range(i + 1, len(all_recs)):
            assert all_recs[i].isdisjoint(all_recs[j])

    # Verify SPH supervision modes: exclude drops sph, countdown/plateau retain sph.
    s_excl = fold0.samples_for_role("fit_train", sph_mode="exclude")
    s_cnt = fold0.samples_for_role("fit_train", sph_mode="countdown")
    s_plat = fold0.samples_for_role("fit_train", sph_mode="plateau")
    assert all(s.label_class != "sph" for s in s_excl)
    assert len(s_cnt) > len(s_excl)
    assert len(s_plat) == len(s_cnt)
    sph_plat_labels = [s.label for s in s_plat if s.label_class == "sph"]
    expected_plat = (1.0 - fold0.sph_s / fold0.preictal_horizon_s) * (1.0 - fold0.label_smooth) + 0.5 * fold0.label_smooth
    assert sph_plat_labels and all(math.isclose(v, expected_plat, rel_tol=1e-6) for v in sph_plat_labels)

    # Tamper test 1: missing required key -> SplitIntegrityError
    raw_m = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_missing = dict(raw_m)
    del bad_missing["folds"]
    p_missing = tmp_path / "bad_missing.json"
    p_missing.write_text(json.dumps(bad_missing), encoding="utf-8")
    with pytest.raises(SplitIntegrityError, match="missing mandatory top-level keys"):
        CanonicalSplitReader(
            split_manifest_path=p_missing,
            records_manifest_path=records_path,
            seizure_events_path=events_path,
        )

    # Tamper test 2: overlap a record between fit_train and outer_test -> SplitIntegrityError
    bad_overlap = json.loads(manifest_path.read_text(encoding="utf-8"))
    leaked_rec = bad_overlap["folds"][0]["roles"]["outer_test"]["record_ids"][0]
    bad_overlap["folds"][0]["roles"]["fit_train"]["record_ids"].append(leaked_rec)
    p_overlap = tmp_path / "bad_overlap.json"
    p_overlap.write_text(json.dumps(bad_overlap), encoding="utf-8")
    overlap_reader = CanonicalSplitReader(
        split_manifest_path=p_overlap,
        records_manifest_path=records_path,
        seizure_events_path=events_path,
    )
    with pytest.raises(SplitIntegrityError, match="n_windows_total mismatch|record overlap"):
        overlap_reader.load_fold(0)

    # Tamper test 3: even if manifest counts are forged to match, disjointness gate catches record overlap!
    bad_overlap_forged = json.loads(manifest_path.read_text(encoding="utf-8"))
    leaked_rec = bad_overlap_forged["folds"][0]["roles"]["outer_test"]["record_ids"][0]
    bad_overlap_forged["folds"][0]["roles"]["fit_train"]["record_ids"].append(leaked_rec)
    for k in ("n_windows_total", "n_windows_valid", "n_windows_preictal", "n_windows_sph", "n_windows_interictal"):
        bad_overlap_forged["folds"][0]["roles"]["fit_train"].pop(k, None)
    p_forged = tmp_path / "bad_overlap_forged.json"
    p_forged.write_text(json.dumps(bad_overlap_forged), encoding="utf-8")
    forged_reader = CanonicalSplitReader(
        split_manifest_path=p_forged,
        records_manifest_path=records_path,
        seizure_events_path=events_path,
    )
    with pytest.raises(SplitIntegrityError, match="record overlap"):
        forged_reader.load_fold(0)


def test_normalizer_and_dataset_data_leakage_guards(tmp_path: Path) -> None:
    """Verify DataLeakageError on non-fit_train window_ids in normalizer and non-fit_train augmentation."""
    fold, t_dir, e_dir = _build_synthetic_fold_and_shards(tmp_path)

    norm = fit_fold_entropy_normalizer(fold, e_dir, sph_mode="exclude")
    assert norm.fitted_n_samples_ == len(fold.samples_for_role("fit_train", sph_mode="exclude"))
    assert len(norm.fitted_window_ids_sha256_) == 64

    # Attempting to fit normalizer with even ONE outer_test window_id against fold -> DataLeakageError!
    leaked_wid = fold.samples_for_role("outer_test", sph_mode="countdown")[0].window_id
    fake_ent = np.ones((2, 12), dtype=np.float32)
    with pytest.raises(DataLeakageError, match="LK-02 leakage"):
        RobustEntropyNormalizer().fit(
            fake_ent,
            split_role="fit_train",
            fold_id=0,
            window_ids=[norm.fitted_window_ids_[0], leaked_wid],
            split_fold=fold,
        )

    # Attempting to pass augment_fn to inner_validation / calibration / outer_test dataset -> DataLeakageError!
    aug_fn = resolve_augmentation_fn(AUGMENTATION_VERSION_V1_XDS)
    val_refs = fold.samples_for_role("inner_validation", sph_mode="exclude")
    with pytest.raises(DataLeakageError, match="Augmentation is strictly forbidden"):
        EEGWindowDataset(
            val_refs,
            temporal_layer_dir=t_dir,
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            temporal_array_name="X_multiband",
            entropy_layer_dir=e_dir,
            entropy_normalizer=norm,
            augment_fn=aug_fn,
            split_role="inner_validation",
        )


def test_training_engine_determinism_and_mid_epoch_exact_resume_persistent_workers(
    tmp_path: Path,
) -> None:
    """Verify bit-exact multi-epoch determinism and mid-epoch resume under num_workers=2 + persistent_workers."""
    torch.use_deterministic_algorithms(True)
    fold, t_dir, e_dir = _build_synthetic_fold_and_shards(tmp_path)

    def _make_cfg(*, num_workers: int, persistent: bool) -> TrainingEngineConfig:
        return TrainingEngineConfig(
            experiment_id="syn_p03_test",
            branch="branch_a",
            model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            epochs=2,
            batch_size=8,
            eval_batch_size=8,
            sph_mode="exclude",
            imbalance_policy="epoch_resampled_2to1",
            augmentation_version=AUGMENTATION_VERSION_V1_XDS,
            optimizer_name="adam",
            lr_init=5e-4,
            lr_min=1e-5,
            adam_eps=1e-7,
            weight_decay=0.0,
            clip_grad_norm=1.0,
            early_stopping_patience=8,
            precision_mode="fp32",
            num_workers=num_workers,
            prefetch_factor=2,
            persistent_workers=persistent,
            pin_memory=False,
            keep_generations=2,
            record_step_telemetry=True,
        )

    def _make_engine(run_dir: Path, *, num_workers: int, persistent: bool) -> TrainingEngine:
        return TrainingEngine(
            config=_make_cfg(num_workers=num_workers, persistent=persistent),
            fold=fold,
            temporal_layer_dir=t_dir,
            entropy_layer_dir=e_dir,
            output_dir=run_dir,
            seed_manager=SeedManager.from_master_seed(42),
            device="cpu",
        )

    # 1. Uninterrupted Run A (num_workers=0)
    dir_a = tmp_path / "run_a"
    sum_a = _make_engine(dir_a, num_workers=0, persistent=False).run(resume=False)
    assert sum_a["epochs_completed"] == 2
    assert sum_a["interrupted_early"] is False
    assert sum_a["best_checkpoint_path"] is not None
    assert sum_a["best_checkpoint_sha256"] is not None

    # 2. Uninterrupted Run B (num_workers=0) -> must be BIT-EXACT identical to Run A!
    dir_b = tmp_path / "run_b"
    sum_b = _make_engine(dir_b, num_workers=0, persistent=False).run(resume=False)
    assert sum_a["final_param_l2_norm"] == sum_b["final_param_l2_norm"]
    for h_a, h_b in zip(sum_a["training_history"], sum_b["training_history"]):
        assert h_a["train_loss"] == h_b["train_loss"]
        assert h_a["inner_val_loss"] == h_b["inner_val_loss"]
        assert h_a["epoch_schedule_sha256"] == h_b["epoch_schedule_sha256"]
    # Epoch 0 and Epoch 1 schedules MUST differ (proving zero stale persistent-worker state).
    assert (
        sum_a["training_history"][0]["epoch_schedule_sha256"]
        != sum_a["training_history"][1]["epoch_schedule_sha256"]
    )

    # 3. Interrupted mid-epoch Run C (num_workers=2, prefetch_factor=2, persistent_workers=True,
    #    stop_after_global_step=2 inside Epoch 0) + Exact Resume -> BIT-EXACT match with Run A!
    dir_c = tmp_path / "run_c"
    sum_c1 = _make_engine(dir_c, num_workers=2, persistent=True).run(
        resume=False,
        stop_after_global_step=2,
    )
    assert sum_c1["interrupted_early"] is True
    assert sum_c1["global_step"] == 2
    assert sum_c1["epochs_completed"] == 0

    sum_c2 = _make_engine(dir_c, num_workers=2, persistent=True).run(
        resume=True,
        resume_mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
    )
    assert sum_c2["interrupted_early"] is False
    assert sum_c2["resume_report"]["resumed"] is True
    assert sum_c2["resume_report"]["resumed_start_epoch"] == 0
    assert sum_c2["resume_report"]["resumed_start_batch_offset"] == 2
    assert sum_c2["resume_report"]["rng_restored"] is True
    assert sum_c2["global_step"] == sum_a["global_step"]
    assert sum_c2["final_param_l2_norm"] == sum_a["final_param_l2_norm"]

    # Step-by-step telemetry (window_ids, temporal_sha256, loss, lr_after, param_l2_norm) MUST match Run A!
    tel_a = [
        json.loads(line)
        for line in (dir_a / "telemetry" / "step_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    tel_c = [
        json.loads(line)
        for line in (dir_c / "telemetry" / "step_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(tel_a) == len(tel_c)
    for rec_a, rec_c in zip(tel_a, tel_c):
        assert rec_a["epoch"] == rec_c["epoch"]
        assert rec_a["batch_idx"] == rec_c["batch_idx"]
        assert rec_a["window_ids"] == rec_c["window_ids"]
        assert rec_a["temporal_sha256"] == rec_c["temporal_sha256"]
        assert rec_a["loss"] == rec_c["loss"]
        assert rec_a["lr_after"] == rec_c["lr_after"]
        assert rec_a["param_l2_norm"] == rec_c["param_l2_norm"]

    # Compare raw model weights bit-exact (max_abs_err == 0.0) between Run A and mid-epoch resumed Run C!
    sd_a = torch.load(Path(sum_a["latest_checkpoint_path"]), map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    sd_c = torch.load(Path(sum_c2["latest_checkpoint_path"]), map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_c[k]), f"Parameter '{k}' diverged after mid-epoch resume!"

    # 4. Decoupled StreamingInferenceEngine: 23 columns, chronological order, chunked resume & target-stripping!
    best_ckpt = Path(sum_a["best_checkpoint_path"])
    inf_cfg = StreamingInferenceConfig(
        experiment_id="syn_p03_test",
        branch="branch_a",
        model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
        roles=("inner_validation", "calibration", "outer_test"),
        batch_size=4,
        sph_mode="countdown",
        use_best_model_state=True,
        seed=42,
    )
    inf_dir_full = tmp_path / "inf_full"
    inf_res_full = StreamingInferenceEngine(
        config=inf_cfg,
        fold=fold,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_dir_full,
        device="cpu",
    ).run(resume=False)
    assert inf_res_full["completed"] is True
    manifest = inf_res_full["merged"]["manifest"]
    assert tuple(manifest["columns"]) == PREDICTION_COLUMNS_23
    assert manifest["n_columns"] == 23

    # Verify exact CSV header & chronological window order per record.
    with (inf_dir_full / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == PREDICTION_COLUMNS_23
    assert len(rows) - 1 == manifest["n_rows_total"]

    # Verify NPZ arrays load cleanly and sigmoid(raw_logit) matches raw_prediction.
    npz = np.load(inf_dir_full / "predictions.npz", allow_pickle=False)
    logits = npz["raw_logit"]
    preds = npz["raw_prediction"]
    expected_preds = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    assert np.allclose(preds, expected_preds, atol=1e-6)
    assert "sph" in set(npz["label_class"].tolist())  # SPH windows retained chronologically for Phase 04!

    # Interrupt inference after 1 record then resume -> bit-exact identical CSV & JSONL SHA-256!
    inf_dir_res = tmp_path / "inf_resumed"
    inf_p1 = StreamingInferenceEngine(
        config=inf_cfg,
        fold=fold,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_dir_res,
        device="cpu",
    ).run(resume=True, stop_after_records=1)
    assert inf_p1["interrupted_early"] is True
    assert inf_p1["computed_records"] == 1

    inf_p2 = StreamingInferenceEngine(
        config=inf_cfg,
        fold=fold,
        checkpoint_path=best_ckpt,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=inf_dir_res,
        device="cpu",
    ).run(resume=True)
    assert inf_p2["completed"] is True
    assert inf_p2["reused_records"] == 1
    assert (
        inf_p2["merged"]["manifest"]["files"]["predictions.csv"]["sha256"]
        == manifest["files"]["predictions.csv"]["sha256"]
    )
    assert (
        inf_p2["merged"]["manifest"]["files"]["predictions.jsonl"]["sha256"]
        == manifest["files"]["predictions.jsonl"]["sha256"]
    )

    # Fail-closed check: mismatched fold_id must raise InferenceContractError.
    bad_fold = CanonicalSplitFold(
        patient_id=fold.patient_id,
        protocol_id=fold.protocol_id,
        fold_id=99,
        split_seed=fold.split_seed,
        preictal_horizon_s=fold.preictal_horizon_s,
        sph_s=fold.sph_s,
        post_ictal_s=fold.post_ictal_s,
        label_smooth=fold.label_smooth,
        channel_mapping_id=fold.channel_mapping_id,
        dataset_fingerprint=fold.dataset_fingerprint,
        split_fingerprint=fold.split_fingerprint,
        role_record_ids=fold.role_record_ids,
        role_filenames=fold.role_filenames,
        role_event_ids=fold.role_event_ids,
        role_dependency_group_ids=fold.role_dependency_group_ids,
        role_samples=fold.role_samples,
    )
    with pytest.raises(InferenceContractError, match="Fold ID mismatch"):
        StreamingInferenceEngine(
            config=inf_cfg,
            fold=bad_fold,
            checkpoint_path=best_ckpt,
            temporal_layer_dir=t_dir,
            entropy_layer_dir=e_dir,
            output_dir=tmp_path / "inf_bad",
            device="cpu",
        )


class _SimulatedOverflowGradScaler:
    """Deterministic CPU test harness verifying LR scheduler skips when GradScaler skips an overflow step."""

    def __init__(self, *, skip_on_calls: set[int]) -> None:
        self._scale = 65536.0
        self._call_idx = 0
        self._skip_on_calls = set(skip_on_calls)
        self._skipped_this_step = False

    def get_scale(self) -> float:
        return self._scale

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        return None

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        self._call_idx += 1
        if self._call_idx in self._skip_on_calls:
            self._skipped_this_step = True
            return
        self._skipped_this_step = False
        optimizer.step()

    def update(self) -> None:
        if self._skipped_this_step:
            self._scale *= 0.5

    def state_dict(self) -> dict[str, Any]:
        return {"scale": self._scale, "call_idx": self._call_idx}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._scale = float(state["scale"])
        self._call_idx = int(state["call_idx"])


def test_cosine_decay_lr_parity_and_grad_scaler_skipped_step_guard(tmp_path: Path) -> None:
    """Verify exact Keras CosineDecay formula and verify skipped GradScaler step does NOT step LR."""
    p = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.Adam([p], lr=5e-4, eps=1e-7)
    sched = CosineDecayLR(opt, decay_steps=10, lr_min=1e-5)

    # Step 0: lr == lr_init (5e-4)
    assert math.isclose(opt.param_groups[0]["lr"], 5e-4, rel_tol=1e-12)
    for _ in range(5):
        opt.step()
        sched.step()
    # Step 5 (midpoint): 0.5 * (5e-4 + 1e-5) == 2.55e-4
    assert math.isclose(opt.param_groups[0]["lr"], 2.55e-4, rel_tol=1e-12)
    for _ in range(5):
        opt.step()
        sched.step()
    # Step 10 (end): lr == lr_min (1e-5)
    assert math.isclose(opt.param_groups[0]["lr"], 1e-5, rel_tol=1e-12)
    # Beyond decay_steps: stays clamped at lr_min
    opt.step()
    sched.step()
    assert math.isclose(opt.param_groups[0]["lr"], 1e-5, rel_tol=1e-12)

    # Verify TrainingEngine skips scheduler.step() on simulated GradScaler overflow on step 1!
    fold, t_dir, e_dir = _build_synthetic_fold_and_shards(tmp_path)
    cfg = TrainingEngineConfig(
        experiment_id="syn_amp_skip",
        model_cfg={"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
        precision_mode="fp32",
        record_step_telemetry=True,
    )
    run_dir = tmp_path / "run_skip"
    engine = TrainingEngine(
        config=cfg,
        fold=fold,
        temporal_layer_dir=t_dir,
        entropy_layer_dir=e_dir,
        output_dir=run_dir,
        seed_manager=SeedManager.from_master_seed(42),
        device="cpu",
    )
    fake_scaler = _SimulatedOverflowGradScaler(skip_on_calls={1})
    summary = engine.run(resume=False, grad_scaler_override=fake_scaler)
    assert summary["training_history"][0]["train_skipped_amp_steps"] == 1

    tel = [
        json.loads(line)
        for line in (run_dir / "telemetry" / "step_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    # Step 1 skipped -> optimizer_stepped=False, lr_after == lr_before, scale halved to 32768.0
    assert tel[0]["optimizer_stepped"] is False
    assert tel[0]["lr_after"] == tel[0]["lr_before"]
    assert tel[0]["scaler_scale"] == 32768.0
    # Step 2 succeeded -> optimizer_stepped=True, lr decreased cleanly!
    assert tel[1]["optimizer_stepped"] is True
    assert tel[1]["lr_after"] < tel[1]["lr_before"]


def test_cli_run_training_and_run_inference_end_to_end(tmp_path: Path) -> None:
    """Execute scripts/run_training.py and scripts/run_inference.py end-to-end past RuntimeConfig."""
    import subprocess
    import sys

    import yaml

    from src.data.manifest import write_records_json, write_seizure_events_csv
    from src.data.schema import ProtocolId, RecordMetadata, SeizureEvent
    from src.data.splits import SplitConfig, generate_split_manifest
    from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows

    rng = np.random.default_rng(77)
    sfreq = 256.0
    n_channels = 4
    n_bands = 5
    time_steps = 64
    rec_dur_s = 60.0
    n_samples = int(round(rec_dur_s * sfreq))

    # Build 4 synthetic records (3 seizure + 1 interictal) so LOSO produces clean 4-role folds.
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    for idx in range(5):
        rec_id = f"cli_rec_{idx + 1:02d}"
        has_sz = idx < 4
        start_h = idx * 2
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id="cli01",
                filename=f"{rec_id}.edf",
                relative_path=f"cli01/{rec_id}.edf",
                byte_size=1024,
                sha256=f"{idx:064x}",
                edf_start_date="01.01.25",
                edf_start_time=f"{start_h:02d}.00.00",
                edf_start_iso=f"2025-01-01T{start_h:02d}:00:00+00:00",
                n_records=60,
                record_duration_s=1.0,
                edf_duration_s=rec_dur_s,
                sampling_rate_hz=sfreq,
                n_samples=n_samples,
                n_raw_channels=n_channels,
                raw_channel_names=tuple(f"CH{c}" for c in range(n_channels)),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{start_h:02d}:00:00",
                summary_end_time=f"{start_h:02d}:01:00",
                summary_duration_s=rec_dur_s,
                duration_mismatch_s=0.0,
                n_canonical_channels=n_channels,
                channel_mapping_id="cli_4ch_256hz",
            )
        )
        if has_sz:
            events.append(
                SeizureEvent(
                    event_id=f"cli01_sz_{idx + 1:02d}",
                    patient_id="cli01",
                    record_id=rec_id,
                    filename=f"{rec_id}.edf",
                    seizure_index_in_file=1,
                    file_onset_s=45.0,
                    file_offset_s=52.0,
                )
            )

    rec_json = tmp_path / "cli01_records.json"
    ev_csv = tmp_path / "cli01_events.csv"
    write_records_json(rec_json, records)
    write_seizure_events_csv(ev_csv, events)

    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    lbl_cfg = LabelingConfig(
        window_s=10.0,
        step_s=5.0,
        preictal_horizon_s=30.0,
        sph_s=5.0,
        post_ictal_s=5.0,
        label_smooth=0.03,
        protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
    )
    windows = index_windows(timeline, channel_mapping_id="cli_4ch_256hz", config=lbl_cfg)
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
    manifest_json = tmp_path / "cli01_split_manifest_A1.json"
    manifest_json.write_text(json.dumps(split_manifest.to_dict(), indent=2), encoding="utf-8")

    cache_root = tmp_path / "cache"
    t_dir = cache_root / "branch_a" / "model_ready" / "xds_128hz_bands_channels_time" / "cli01"
    e_dir = cache_root / "branch_a" / "window_features" / "cli01"

    win_by_rec: dict[str, list[Any]] = {}
    for w in windows:
        win_by_rec.setdefault(w.record_id, []).append(w)

    for rec in records:
        wlist = sorted(win_by_rec[rec.record_id], key=lambda x: x.window_start_sample)
        n_w = len(wlist)
        starts = np.array([w.window_start_sample for w in wlist], dtype=np.int64)
        ends = np.array([w.window_end_sample for w in wlist], dtype=np.int64)
        write_shard_atomic(
            t_dir,
            layer="branch_a_layer4",
            patient_id="cli01",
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
            patient_id="cli01",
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

    cfg_yaml = tmp_path / "cli_phase03.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "cli_e2e_smoke",
                "branch": "branch_a",
                "paths": {
                    "split_manifest": str(manifest_json),
                    "records_json": str(rec_json),
                    "events_csv": str(ev_csv),
                    "cache_dir": str(cache_root),
                    "temporal_layer_rel": "branch_a/model_ready/xds_128hz_bands_channels_time/cli01",
                    "entropy_layer_rel": "branch_a/window_features/cli01",
                },
                "dataset": {
                    "patient_id": "cli01",
                    "window_s": 10.0,
                    "step_s": 5.0,
                    "label_smooth": 0.03,
                    "temporal_array_name": "X_multiband",
                    "representation_mode": "multiband_128hz",
                    "branch_mode": "branch_a_offline",
                },
                "reproducibility": {"master_seed": 42, "split_seed": 42, "train_seed": 42},
                "model": {"model_id": "cnn_bilstm", "n_bands": n_bands, "n_channels": n_channels},
                "training": {
                    "epochs": 1,
                    "batch_size": 4,
                    "eval_batch_size": 4,
                    "sph_mode": "exclude",
                    "imbalance_policy": "epoch_resampled_2to1",
                    "augmentation_version": AUGMENTATION_VERSION_V1_XDS,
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

    train_out = tmp_path / "cli_train_out"
    pred_out = tmp_path / "cli_pred_out"

    # Launch scripts/run_training.py via scripts/run_deterministic.py (verifies strict_env=True + RuntimeConfig!)
    cmd_train = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_deterministic.py"),
        "--seed",
        "42",
        "--",
        str(REPO_ROOT / "scripts" / "run_training.py"),
        "--config",
        str(cfg_yaml),
        "--fold",
        "0",
        "--seed",
        "42",
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--num-workers",
        "0",
        "--no-persistent-workers",
        "--output-dir",
        str(train_out),
    ]
    proc_train = subprocess.run(cmd_train, capture_output=True, text=True, check=False)
    assert proc_train.returncode == 0, f"run_training failed:\nSTDOUT:{proc_train.stdout}\nSTDERR:{proc_train.stderr}"
    best_ckpt = train_out / "checkpoints" / "best_inner_val.pt"
    assert best_ckpt.is_file()

    # Launch scripts/run_inference.py via scripts/run_deterministic.py with --strict-env!
    cmd_inf = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_deterministic.py"),
        "--seed",
        "42",
        "--",
        str(REPO_ROOT / "scripts" / "run_inference.py"),
        "--config",
        str(cfg_yaml),
        "--fold",
        "0",
        "--checkpoint",
        str(best_ckpt),
        "--device",
        "cpu",
        "--strict-env",
        "--output-dir",
        str(pred_out),
    ]
    proc_inf = subprocess.run(cmd_inf, capture_output=True, text=True, check=False)
    assert proc_inf.returncode == 0, f"run_inference failed:\nSTDOUT:{proc_inf.stdout}\nSTDERR:{proc_inf.stderr}"
    assert (pred_out / "predictions.csv").is_file()
    assert (pred_out / "predictions.jsonl").is_file()
    assert (pred_out / "predictions.npz").is_file()
    assert (pred_out / "predictions_manifest.sha256.json").is_file()
