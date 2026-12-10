"""Tests for Phase 03-06 PyTorch datasets, branch provenance guard, generalization, and checkpoints.

Covers Phase 02 Section 21:
  - Test 9: RAM-bounded batch reading from sharded .npy memmaps without preloading full X/Xds.
  - Test 12: Branch Provenance Guard rejecting OFFLINE_NON_CAUSAL_REFERENCE caches for Branch B.
  - Test 13: Generalizable data contract across synthetic patients with distinct channel counts,
    sampling rates, and seizure event counts (zero chb01 hardcoding).
  - Plus: fit_train-only RobustEntropyNormalizer (LK-02 & AUD-15), worker-count-invariant
    stateless augmentation across num_workers=0 vs num_workers=2, and all 4 modes of
    TrainingCheckpointContract (including bit-exact deterministic resume).
"""

from __future__ import annotations

from pathlib import Path
import tracemalloc

import numpy as np
import pytest
import torch
from torch import nn

from src.data.schema import (
    BranchMode,
    ChannelMappingSpec,
    ProtocolId,
    RecordMetadata,
    SeizureEvent,
    SplitRole,
)
from src.data.splits import SplitConfig, generate_split_manifest, validate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from src.preprocessing.storage import write_shard_atomic
from src.repro.seed import SeedConfig, SeedManager
from src.training.checkpoints import (
    CheckpointCompatibilityError,
    CheckpointMode,
    EarlyStoppingState,
    SamplerState,
    TrainingCheckpointContract,
    load_checkpoint_with_mode,
    save_checkpoint_atomic,
)
from src.training.datasets import (
    BranchProvenanceError,
    EEGModelInputAdapter,
    EEGWindowDataset,
    RepresentationMode,
    RobustEntropyNormalizer,
    WindowSampleRef,
    create_eeg_dataloader,
    gaussian_jitter_and_gain_augment,
    iter_streaming_record_windows,
)


def _parity_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float | int | bool]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = np.abs(xa - xb)
    denom = np.maximum(np.abs(xb), 1e-12)
    return {
        "exact_equality": bool(np.array_equal(xa, xb)),
        "max_abs_err": float(np.max(diff)) if diff.size else 0.0,
        "max_rel_err": float(np.max(diff / denom)) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0,
        "mismatched_elements": int(np.count_nonzero(xa != xb)),
    }


def _build_sharded_fixture(
    root: Path,
    *,
    patient_id: str,
    n_records: int,
    n_windows_per_record: int,
    n_bands: int,
    n_channels: int,
    time_steps: int,
    causality_tag: str,
    layer_name: str,
    seed: int = 101,
) -> tuple[Path, Path, list[WindowSampleRef]]:
    rng = np.random.default_rng(seed)
    temporal_dir = root / layer_name / patient_id
    entropy_dir = root / f"{layer_name}_entropy" / patient_id
    samples: list[WindowSampleRef] = []

    for r in range(n_records):
        rec_id = f"{patient_id}_rec_{r + 1:03d}"
        x_mb = rng.standard_normal((n_windows_per_record, n_bands, n_channels, time_steps)).astype(
            np.float32
        )
        se = rng.uniform(0.2, 1.5, size=(n_windows_per_record, n_channels)).astype(np.float32)
        spe = rng.uniform(0.3, 0.95, size=(n_windows_per_record, n_channels)).astype(np.float32)
        pe = rng.uniform(0.4, 0.99, size=(n_windows_per_record, n_channels)).astype(np.float32)

        write_shard_atomic(
            temporal_dir,
            layer=layer_name,
            patient_id=patient_id,
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag=causality_tag,
            fingerprint=f"fp_temp_{r}",
            upstream_fingerprint=f"fp_up_{r}",
            arrays={"multiband": x_mb},
        )
        write_shard_atomic(
            entropy_dir,
            layer=f"{layer_name}_entropy",
            patient_id=patient_id,
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag=causality_tag,
            fingerprint=f"fp_ent_{r}",
            upstream_fingerprint=f"fp_temp_{r}",
            arrays={"SE": se, "SPE": spe, "PE": pe},
        )

        for w in range(n_windows_per_record):
            samples.append(
                WindowSampleRef(
                    patient_id=patient_id,
                    record_id=rec_id,
                    window_id=f"{rec_id}_win_{w:06d}",
                    local_window_idx=w,
                    start_sample=w * time_steps,
                    end_sample=(w + 1) * time_steps,
                    label=0.5 if (w % 7 == 0) else 0.0,
                    label_class="preictal" if (w % 7 == 0) else "interictal",
                    tts=600.0 if (w % 7 == 0) else float("nan"),
                    event_id=f"{patient_id}_evt_01" if (w % 7 == 0) else None,
                    sampling_rate=256.0,
                )
            )
    return temporal_dir, entropy_dir, samples


def test_09_ram_bounded_memmap_batch_reading(tmp_path: Path) -> None:
    """Test 9: Read consecutive batches from >40 MiB sharded memmaps without preloading full X/Xds."""
    # 5 records * 48 windows * 5 bands * 16 ch * 512 steps * 4 bytes = ~39.3 MiB on disk
    t_dir, e_dir, samples = _build_sharded_fixture(
        tmp_path,
        patient_id="syn_ram",
        n_records=5,
        n_windows_per_record=48,
        n_bands=5,
        n_channels=16,
        time_steps=512,
        causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
        layer_name="branch_a_layer4",
    )
    total_disk_bytes = sum(p.stat().st_size for p in t_dir.glob("*.npy"))
    assert total_disk_bytes > 35 * 1024 * 1024

    mgr = SeedManager.from_master_seed(42)
    ds = EEGWindowDataset(
        samples,
        temporal_layer_dir=t_dir,
        branch_mode=BranchMode.BRANCH_A_OFFLINE,
        representation_mode=RepresentationMode.MULTIBAND_128HZ,
        temporal_array_name="multiband",
        entropy_layer_dir=e_dir,
        max_open_memmaps=2,
    )
    loader = create_eeg_dataloader(
        ds,
        batch_size=16,
        shuffle=True,
        seed_manager=mgr,
        patient_id="syn_ram",
        fold_id=0,
        epoch=0,
        num_workers=0,
    )

    tracemalloc.start()
    try:
        batches_read = 0
        for batch in loader:
            assert batch["inputs"]["temporal"].shape == (16, 5, 16, 512)
            assert batch["inputs"]["entropy"].shape == (16, 48)
            assert set(batch["inputs"].keys()) == {"temporal", "entropy"}
            assert ds._memmap_pool is not None and len(ds._memmap_pool) <= 2
            batches_read += 1
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        ds.close()

    assert batches_read == len(samples) // 16
    # Peak Python heap allocation must remain strictly bounded far below full dataset size.
    assert peak_bytes < total_disk_bytes * 0.55

    # Streaming chronological iterator must yield exact bit-for-bit array match against direct disk load.
    stream_batches = list(
        iter_streaming_record_windows(
            samples[:16],
            temporal_layer_dir=t_dir,
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            temporal_array_name="multiband",
            entropy_layer_dir=e_dir,
            batch_size=8,
        )
    )
    assert len(stream_batches) == 2
    direct = np.load(t_dir / "syn_ram_rec_001__multiband.npy", allow_pickle=False)[:8]
    parity = _parity_stats(stream_batches[0]["inputs"]["temporal"].numpy(), direct)
    assert parity["exact_equality"] is True
    assert parity["max_abs_err"] == 0.0
    assert parity["mismatched_elements"] == 0


def test_12_no_accidental_branch_mixing_provenance_guard(tmp_path: Path) -> None:
    """Test 12: Branch B causal loader MUST reject OFFLINE_NON_CAUSAL_REFERENCE caches."""
    t_dir_a, e_dir_a, samples_a = _build_sharded_fixture(
        tmp_path / "branch_a_store",
        patient_id="syn_branch",
        n_records=1,
        n_windows_per_record=8,
        n_bands=5,
        n_channels=4,
        time_steps=128,
        causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
        layer_name="branch_a_layer4",
    )

    # Branch A offline consumer accepts OFFLINE_NON_CAUSAL_REFERENCE cleanly.
    ds_a = EEGWindowDataset(
        samples_a,
        temporal_layer_dir=t_dir_a,
        branch_mode=BranchMode.BRANCH_A_OFFLINE,
        representation_mode=RepresentationMode.MULTIBAND_128HZ,
        temporal_array_name="multiband",
        entropy_layer_dir=e_dir_a,
    )
    assert len(ds_a) == 8
    ds_a.close()

    # Branch B causal consumer MUST reject Branch A non-causal dataset & streaming iterator!
    with pytest.raises(BranchProvenanceError, match="Branch mixing rejected"):
        EEGWindowDataset(
            samples_a,
            temporal_layer_dir=t_dir_a,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            temporal_array_name="multiband",
            entropy_layer_dir=e_dir_a,
        )

    with pytest.raises(BranchProvenanceError, match="Branch mixing rejected"):
        next(
            iter_streaming_record_windows(
                samples_a,
                temporal_layer_dir=t_dir_a,
                branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
                representation_mode=RepresentationMode.MULTIBAND_128HZ,
                temporal_array_name="multiband",
            )
        )

    # Branch B MUST accept branch-neutral Layer-1 SHARED_RAW_UNFILTERED continuous 256 Hz shards.
    raw_dir = tmp_path / "shared_raw" / "syn_branch"
    raw_eeg = np.random.default_rng(7).standard_normal((4, 2560)).astype(np.float32)
    write_shard_atomic(
        raw_dir,
        layer="layer1_shared_raw",
        patient_id="syn_branch",
        record_id="syn_branch_rec_001",
        filename="syn_branch_rec_001.edf",
        causality_tag="SHARED_RAW_UNFILTERED",
        fingerprint="fp_raw_001",
        upstream_fingerprint="fp_edf_001",
        arrays={"eeg": raw_eeg},
    )
    raw_ref = [
        WindowSampleRef(
            patient_id="syn_branch",
            record_id="syn_branch_rec_001",
            window_id="syn_branch_rec_001_win_000000",
            local_window_idx=0,
            start_sample=0,
            end_sample=1280,
            label=0.0,
            sampling_rate=256.0,
        )
    ]
    ds_b = EEGWindowDataset(
        raw_ref,
        temporal_layer_dir=raw_dir,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
        representation_mode=RepresentationMode.RAW_256HZ,
        temporal_array_name="eeg",
    )
    item = ds_b[0]
    assert item["inputs"]["temporal"].shape == (4, 1280)
    assert np.array_equal(item["inputs"]["temporal"].numpy(), raw_eeg[:, :1280])
    ds_b.close()


@pytest.mark.parametrize(
    ("patient_id", "n_channels", "sfreq_hz", "n_seizures"),
    [
        ("synA", 8, 128.0, 3),
        ("synB", 19, 512.0, 4),
    ],
)
def test_13_generalizable_synthetic_data_contract(
    tmp_path: Path,
    patient_id: str,
    n_channels: int,
    sfreq_hz: float,
    n_seizures: int,
) -> None:
    """Test 13: Full data contract & PyTorch loader generalize across arbitrary channels/fs/events."""
    ch_names = tuple(f"CH{c:02d}" for c in range(n_channels))
    ch_spec = ChannelMappingSpec(
        channel_mapping_id=f"{patient_id}_{n_channels}ch_{int(sfreq_hz)}hz",
        montage_scheme="synthetic_bipolar",
        canonical_channels=ch_names,
        expected_sampling_rate_hz=sfreq_hz,
        patient_id=patient_id,
    )
    ch_spec.validate()

    # Build 6 synthetic recordings (n_seizures with 1 seizure each + pure interictal files).
    n_records = n_seizures + 3
    dur_s = 600.0
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    raw_dir = tmp_path / "shared_raw" / patient_id
    rng = np.random.default_rng(int(sfreq_hz) + n_channels)

    for i in range(n_records):
        rec_id = f"{patient_id}_rec_{i + 1:03d}"
        n_samp = int(round(dur_s * sfreq_hz))
        has_sz = i < n_seizures
        start_h = i
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id=patient_id,
                filename=f"{rec_id}.edf",
                relative_path=f"{patient_id}/{rec_id}.edf",
                byte_size=n_samp * n_channels * 2,
                sha256=f"{i:064x}",
                edf_start_date="01.01.26",
                edf_start_time=f"{start_h:02d}.00.00",
                n_records=int(dur_s),
                record_duration_s=1.0,
                edf_duration_s=dur_s,
                sampling_rate_hz=sfreq_hz,
                n_samples=n_samp,
                n_raw_channels=n_channels,
                raw_channel_names=ch_names,
                n_canonical_channels=n_channels,
                channel_mapping_id=ch_spec.channel_mapping_id,
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{start_h:02d}:00:00",
                summary_end_time=f"{start_h:02d}:10:00",
                summary_duration_s=dur_s,
                duration_mismatch_s=0.0,
            )
        )
        if has_sz:
            events.append(
                SeizureEvent(
                    event_id=f"{patient_id}_evt_{i + 1:02d}",
                    patient_id=patient_id,
                    record_id=rec_id,
                    filename=f"{rec_id}.edf",
                    seizure_index_in_file=1,
                    file_onset_s=420.0,
                    file_offset_s=450.0,
                )
            )

        # Write small synthetic raw shard (first 40s enough for window slicing verification)
        eeg_small = rng.standard_normal((n_channels, int(round(40.0 * sfreq_hz)))).astype(np.float32)
        write_shard_atomic(
            raw_dir,
            layer="layer1_shared_raw",
            patient_id=patient_id,
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag="SHARED_RAW_UNFILTERED",
            fingerprint=f"fp_{rec_id}",
            upstream_fingerprint=f"edf_{rec_id}",
            arrays={"eeg": eeg_small},
        )

    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    windows = index_windows(
        timeline,
        channel_mapping_id=ch_spec.channel_mapping_id,
        config=LabelingConfig(
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
            window_s=10.0,
            step_s=5.0,
            preictal_horizon_s=300.0,
            sph_s=60.0,
            post_ictal_s=60.0,
        ),
    )
    split_manifest = generate_split_manifest(
        timeline,
        windows,
        SplitConfig(
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
            preictal_horizon_s=300.0,
            sph_s=60.0,
            post_ictal_s=60.0,
            split_seed=42,
        ),
    )
    validation = validate_split_manifest(split_manifest, windows, timeline, raise_on_error=True)
    assert validation.ok is True
    assert len(split_manifest.folds) == n_seizures

    # Feed synthetic raw shard into PyTorch EEGWindowDataset and verify exact tensor shape [C, 10*sfreq].
    sample_refs = [
        WindowSampleRef(
            patient_id=w.patient_id,
            record_id=w.record_id,
            window_id=w.window_id,
            local_window_idx=idx,
            start_sample=w.window_start_sample,
            end_sample=w.window_end_sample,
            label=w.label,
            label_class=w.label_class,
            tts=w.tts,
            event_id=w.event_id,
            sampling_rate=w.sampling_rate,
        )
        for idx, w in enumerate(windows[:4])
        if w.window_end_sample <= int(round(40.0 * sfreq_hz))
    ]
    ds = EEGWindowDataset(
        sample_refs,
        temporal_layer_dir=raw_dir,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
        representation_mode=RepresentationMode.RAW_256HZ,
        temporal_array_name="eeg",
    )
    item = ds[0]
    assert item["inputs"]["temporal"].shape == (n_channels, int(round(10.0 * sfreq_hz)))
    ds.close()


def test_robust_entropy_normalizer_and_worker_invariant_augmentation(tmp_path: Path) -> None:
    """Verify LK-02 fit_train guard, AUD-15 zero-IQR guard, and worker-count-invariant augmentation."""
    rng = np.random.default_rng(77)
    ent_train = rng.normal(loc=1.0, scale=0.2, size=(64, 12)).astype(np.float32)
    ent_train[:, 3] = 0.5  # Dead/constant channel -> IQR == 0

    norm = RobustEntropyNormalizer()
    for forbidden_role in (SplitRole.INNER_VALIDATION, SplitRole.CALIBRATION, SplitRole.OUTER_TEST):
        with pytest.raises(ValueError, match="LK-02 leakage guard"):
            norm.fit(ent_train, split_role=forbidden_role)

    norm.fit(ent_train, split_role=SplitRole.FIT_TRAIN, fold_id=0)
    transformed = norm.transform(ent_train)
    assert np.all(np.isfinite(transformed))
    assert np.all(transformed[:, 3] == 0.0)  # No 1e6 explosion on dead channel!

    norm_rt = RobustEntropyNormalizer.from_dict(norm.to_dict())
    assert np.array_equal(transformed, norm_rt.transform(ent_train))

    # Worker-count-invariant stateless augmentation (num_workers=0 vs num_workers=2).
    t_dir, e_dir, samples = _build_sharded_fixture(
        tmp_path,
        patient_id="syn_aug",
        n_records=1,
        n_windows_per_record=16,
        n_bands=5,
        n_channels=4,
        time_steps=64,
        causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
        layer_name="branch_a_layer4",
    )
    mgr = SeedManager.from_master_seed(42)

    def _collect_by_window_id(num_workers: int, epoch: int) -> dict[str, np.ndarray]:
        ds = EEGWindowDataset(
            samples,
            temporal_layer_dir=t_dir,
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            temporal_array_name="multiband",
            entropy_layer_dir=e_dir,
            entropy_normalizer=norm,
            adapter=EEGModelInputAdapter(
                RepresentationMode.MULTIBAND_128HZ, flatten_bands_channels=True, time_first=False
            ),
            seed_manager=mgr,
            augment_fn=gaussian_jitter_and_gain_augment,
            fold_id=0,
            epoch=epoch,
        )
        loader = create_eeg_dataloader(
            ds,
            batch_size=4,
            shuffle=True,
            seed_manager=mgr,
            patient_id="syn_aug",
            fold_id=0,
            epoch=epoch,
            num_workers=num_workers,
        )
        out: dict[str, np.ndarray] = {}
        try:
            for batch in loader:
                assert batch["inputs"]["temporal"].shape[1:] == (20, 64)
                for wid, tens in zip(batch["window_ids"] if "window_ids" in batch else batch["window_id"], batch["inputs"]["temporal"]):
                    out[wid] = tens.numpy()
        finally:
            ds.close()
        return out

    w0_e0 = _collect_by_window_id(num_workers=0, epoch=0)
    w2_e0 = _collect_by_window_id(num_workers=2, epoch=0)
    w0_e1 = _collect_by_window_id(num_workers=0, epoch=1)

    assert set(w0_e0.keys()) == set(w2_e0.keys())
    for wid in w0_e0:
        assert np.array_equal(w0_e0[wid], w2_e0[wid])
        assert not np.allclose(w0_e0[wid], w0_e1[wid])


class _TinyEEGNet(nn.Module):
    def __init__(self, in_ch: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def test_four_mode_checkpoint_contract_and_exact_deterministic_resume(tmp_path: Path) -> None:
    """Verify model_load, warm_start, ordinary_resume, and bit-exact exact_deterministic_resume."""
    torch.use_deterministic_algorithms(True)
    cfg_fp = "cfg_fp_phase02_abc123"
    fold_id = 2

    # Deterministic synthetic inputs across 6 training steps
    data_rng = np.random.default_rng(909)
    batches_x = [torch.from_numpy(data_rng.standard_normal((8, 8, 64)).astype(np.float32)) for _ in range(6)]
    batches_y = [torch.from_numpy(data_rng.uniform(0.0, 1.0, size=(8,)).astype(np.float32)) for _ in range(6)]

    # --- Run A: Uninterrupted 6-step trajectory, saving checkpoint after step 3 ---
    mgr_a = SeedManager.from_master_seed(42)
    mgr_a.seed_global_runtime(patient_id="chb01", fold_id=fold_id, seed_cuda=False)
    with mgr_a.model_init_scope(patient_id="chb01", fold_id=fold_id):
        model_a = _TinyEEGNet(8)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-2)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=6)
    loss_fn = nn.MSELoss()

    ckpt_path = tmp_path / "fold2_step3.pt"
    losses_a: list[float] = []
    best_weights_step2 = None

    for step in range(6):
        opt_a.zero_grad()
        pred = model_a(batches_x[step])
        loss = loss_fn(pred, batches_y[step])
        loss.backward()
        opt_a.step()
        sched_a.step()
        losses_a.append(float(loss.item()))
        if step == 1:
            best_weights_step2 = {k: v.detach().cpu().clone() for k, v in model_a.state_dict().items()}
        if step == 2:
            contract = TrainingCheckpointContract.capture(
                model=model_a,
                optimizer=opt_a,
                scheduler=sched_a,
                grad_scaler=None,
                epoch=1,
                global_step=3,
                config_fingerprint=cfg_fp,
                fold_id=fold_id,
                sampler_state=SamplerState(epoch=1, batch_index=3, order_indices=[3, 4, 5]),
                early_stopping_state=EarlyStoppingState(best_metric=losses_a[1], best_epoch=0, bad_epochs=1),
                best_model_state=best_weights_step2,
            )
            sidecar = save_checkpoint_atomic(contract, ckpt_path)
            assert len(sidecar["sha256"]) == 64
            assert sidecar["has_rng_states"] is True

    # --- Mode 1: MODEL_LOAD (best_model_state verification) ---
    model_eval = _TinyEEGNet(8)
    info_load = load_checkpoint_with_mode(
        ckpt_path, mode=CheckpointMode.MODEL_LOAD, model=model_eval, use_best_weights=True
    )
    assert info_load["loaded_best_weights"] is True
    assert best_weights_step2 is not None
    for k, v in model_eval.state_dict().items():
        assert torch.equal(v, best_weights_step2[k])

    # --- Mode 2: WARM_START (weights loaded, fresh optimizer/epoch=0) ---
    model_warm = _TinyEEGNet(8)
    info_warm = load_checkpoint_with_mode(ckpt_path, mode=CheckpointMode.WARM_START, model=model_warm)
    assert info_warm["epoch"] == 0 and info_warm["global_step"] == 0

    # --- Mode 3: ORDINARY_RESUME (fingerprint mismatch guard + state restoration) ---
    model_ord = _TinyEEGNet(8)
    opt_ord = torch.optim.AdamW(model_ord.parameters(), lr=1e-2)
    sched_ord = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ord, T_max=6)
    with pytest.raises(CheckpointCompatibilityError, match="Config fingerprint mismatch"):
        load_checkpoint_with_mode(
            ckpt_path,
            mode=CheckpointMode.ORDINARY_RESUME,
            model=model_ord,
            optimizer=opt_ord,
            scheduler=sched_ord,
            expected_config_fingerprint="wrong_fp",
            expected_fold_id=fold_id,
        )
    info_ord = load_checkpoint_with_mode(
        ckpt_path,
        mode=CheckpointMode.ORDINARY_RESUME,
        model=model_ord,
        optimizer=opt_ord,
        scheduler=sched_ord,
        expected_config_fingerprint=cfg_fp,
        expected_fold_id=fold_id,
    )
    assert info_ord["epoch"] == 1
    assert info_ord["global_step"] == 3
    assert info_ord["sampler_state"]["order_indices"] == [3, 4, 5]
    assert info_ord["early_stopping_state"]["bad_epochs"] == 1
    assert info_ord["rng_restored"] is False

    # --- Mode 4: EXACT_DETERMINISTIC_RESUME (bit-exact match for steps 3..5 even with Dropout!) ---
    # Deliberately scramble RNG states before restoring to prove restore_rng_states truly works.
    torch.manual_seed(999999)
    _ = torch.randn(512)

    model_res = _TinyEEGNet(8)
    opt_res = torch.optim.AdamW(model_res.parameters(), lr=1e-2)
    sched_res = torch.optim.lr_scheduler.CosineAnnealingLR(opt_res, T_max=6)
    info_res = load_checkpoint_with_mode(
        ckpt_path,
        mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
        model=model_res,
        optimizer=opt_res,
        scheduler=sched_res,
        expected_config_fingerprint=cfg_fp,
        expected_fold_id=fold_id,
    )
    assert info_res["rng_restored"] is True

    losses_res: list[float] = []
    for step in range(3, 6):
        opt_res.zero_grad()
        pred = model_res(batches_x[step])
        loss = loss_fn(pred, batches_y[step])
        loss.backward()
        opt_res.step()
        sched_res.step()
        losses_res.append(float(loss.item()))

    loss_parity = _parity_stats(np.array(losses_a[3:]), np.array(losses_res))
    assert loss_parity["exact_equality"] is True
    assert loss_parity["max_abs_err"] == 0.0
    assert loss_parity["rmse"] == 0.0
    assert loss_parity["mismatched_elements"] == 0

    for name, pa in model_a.state_dict().items():
        pb = model_res.state_dict()[name]
        w_parity = _parity_stats(pa.numpy(), pb.numpy())
        assert w_parity["exact_equality"] is True, f"Mismatch in parameter {name}: {w_parity}"
        assert w_parity["max_abs_err"] == 0.0
