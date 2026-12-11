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
import hashlib
import json
import random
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
    CheckpointContractError,
    CheckpointIntegrityError,
    CheckpointMode,
    EarlyStoppingState,
    SamplerState,
    TrainingCheckpointContract,
    checkpoint_sha256_sidecar_path,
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


class _DummyStatefulSampler:
    def __init__(self) -> None:
        self.state: dict = {}

    def load_state_dict(self, state: dict) -> None:
        self.state = dict(state)


class _DummyGradScaler:
    def __init__(self, scale: float = 65536.0) -> None:
        self.scale = float(scale)

    def state_dict(self) -> dict:
        return {"scale": self.scale, "growth_factor": 2.0}

    def load_state_dict(self, state: dict) -> None:
        self.scale = float(state["scale"])


class _UntrustedPicklePayload:
    """Custom class that MUST be rejected by weights_only=True even with a valid SHA-256."""

    def __init__(self, marker: str = "untrusted") -> None:
        self.marker = marker


def test_four_mode_checkpoint_contract_and_exact_deterministic_resume(tmp_path: Path) -> None:
    """Verify model_load, warm_start, ordinary_resume, and bit-exact exact_deterministic_resume."""
    torch.use_deterministic_algorithms(True)
    cfg_fp = "cfg_fp_phase02_abc123"
    ds_fp = "dataset_fp_chb01_97d2c234"
    split_fp = "split_fp_a1_5fold_42"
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
    scaler_a = _DummyGradScaler(scale=32768.0)
    loss_fn = nn.MSELoss()

    ckpt_path = tmp_path / "fold2_step3.pt"
    losses_a: list[float] = []
    rng_draws_a: list[tuple[float, float]] = []
    best_weights_step2 = None

    for step in range(6):
        opt_a.zero_grad()
        pred = model_a(batches_x[step])
        loss = loss_fn(pred, batches_y[step])
        loss.backward()
        opt_a.step()
        sched_a.step()
        losses_a.append(float(loss.item()))
        if step >= 3:
            rng_draws_a.append((random.random(), float(np.random.rand())))
        if step == 1:
            best_weights_step2 = {k: v.detach().cpu().clone() for k, v in model_a.state_dict().items()}
        if step == 2:
            contract = TrainingCheckpointContract.capture(
                model=model_a,
                optimizer=opt_a,
                scheduler=sched_a,
                grad_scaler=scaler_a,
                epoch=1,
                global_step=3,
                config_fingerprint=cfg_fp,
                dataset_fingerprint=ds_fp,
                split_fingerprint=split_fp,
                fold_id=fold_id,
                sampler_state=SamplerState(epoch=1, batch_index=3, order_indices=[3, 4, 5]),
                early_stopping_state=EarlyStoppingState(best_metric=losses_a[1], best_epoch=0, bad_epochs=1),
                best_model_state=best_weights_step2,
            )
            sidecar = save_checkpoint_atomic(contract, ckpt_path)
            assert checkpoint_sha256_sidecar_path(ckpt_path).is_file()
            assert len(sidecar["payload_sha256"]) == 64
            assert sidecar["byte_size"] == ckpt_path.stat().st_size
            assert sidecar["has_rng_states"] is True

    # --- Mode 1: MODEL_LOAD (use_best_model_state=True verification) ---
    model_eval = _TinyEEGNet(8)
    info_load = load_checkpoint_with_mode(
        ckpt_path, mode=CheckpointMode.MODEL_LOAD, model=model_eval, use_best_model_state=True
    )
    assert info_load["loaded_best_weights"] is True
    assert best_weights_step2 is not None
    for k, v in model_eval.state_dict().items():
        assert torch.equal(v, best_weights_step2[k])

    # --- Mode 2: WARM_START (weights loaded, optimizer=None, epoch=0; also supports best weights) ---
    model_warm = _TinyEEGNet(8)
    info_warm = load_checkpoint_with_mode(
        ckpt_path, mode=CheckpointMode.WARM_START, model=model_warm, use_best_model_state=True
    )
    assert info_warm["epoch"] == 0 and info_warm["global_step"] == 0
    assert info_warm["loaded_best_weights"] is True

    # --- Mode 3: ORDINARY_RESUME (verifies all 4 fingerprints + restores states) ---
    model_ord = _TinyEEGNet(8)
    opt_ord = torch.optim.AdamW(model_ord.parameters(), lr=1e-2)
    sched_ord = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ord, T_max=6)
    scaler_ord = _DummyGradScaler(scale=1.0)
    info_ord = load_checkpoint_with_mode(
        ckpt_path,
        mode=CheckpointMode.ORDINARY_RESUME,
        model=model_ord,
        optimizer=opt_ord,
        scheduler=sched_ord,
        grad_scaler=scaler_ord,
        expected_config_fingerprint=cfg_fp,
        expected_dataset_fingerprint=ds_fp,
        expected_split_fingerprint=split_fp,
        expected_fold_id=fold_id,
    )
    assert info_ord["epoch"] == 1
    assert info_ord["global_step"] == 3
    assert info_ord["sampler_state"]["order_indices"] == [3, 4, 5]
    assert info_ord["early_stopping_state"]["bad_epochs"] == 1
    assert info_ord["rng_restored"] is False
    assert scaler_ord.scale == 32768.0

    # --- Mode 4: EXACT_DETERMINISTIC_RESUME (bit-exact match for steps 3..5 incl. Dropout & RNG!) ---
    torch.manual_seed(999999)
    _ = torch.randn(512)
    random.seed(123456)
    np.random.seed(654321)

    model_res = _TinyEEGNet(8)
    opt_res = torch.optim.AdamW(model_res.parameters(), lr=1e-2)
    sched_res = torch.optim.lr_scheduler.CosineAnnealingLR(opt_res, T_max=6)
    scaler_res = _DummyGradScaler(scale=1.0)
    sampler_res = _DummyStatefulSampler()
    info_res = load_checkpoint_with_mode(
        ckpt_path,
        mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
        model=model_res,
        optimizer=opt_res,
        scheduler=sched_res,
        grad_scaler=scaler_res,
        sampler=sampler_res,
        expected_config_fingerprint=cfg_fp,
        expected_dataset_fingerprint=ds_fp,
        expected_split_fingerprint=split_fp,
        expected_fold_id=fold_id,
    )
    assert info_res["rng_restored"] is True
    assert sampler_res.state["order_indices"] == [3, 4, 5]
    assert scaler_res.scale == 32768.0

    losses_res: list[float] = []
    rng_draws_res: list[tuple[float, float]] = []
    for step in range(3, 6):
        opt_res.zero_grad()
        pred = model_res(batches_x[step])
        loss = loss_fn(pred, batches_y[step])
        loss.backward()
        opt_res.step()
        sched_res.step()
        losses_res.append(float(loss.item()))
        rng_draws_res.append((random.random(), float(np.random.rand())))

    assert rng_draws_a == rng_draws_res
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


def test_checkpoint_integrity_sha256_and_weights_only_guard(tmp_path: Path) -> None:
    """Pre-load SHA-256 verification and safe weights_only=True must reject untrusted/tampered files."""
    model = _TinyEEGNet(8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "integrity_test.pt"
    contract = TrainingCheckpointContract.capture(
        model=model,
        optimizer=opt,
        scheduler=None,
        grad_scaler=None,
        epoch=0,
        global_step=1,
        config_fingerprint="cfg_1",
        dataset_fingerprint="ds_1",
        split_fingerprint="sp_1",
        fold_id=0,
    )
    sidecar = save_checkpoint_atomic(contract, ckpt_path)
    sc_path = checkpoint_sha256_sidecar_path(ckpt_path)

    # 1. Missing sidecar + no expected_sha256 -> refused as untrusted.
    sc_backup = sc_path.read_text(encoding="utf-8")
    sc_path.unlink()
    with pytest.raises(CheckpointIntegrityError, match="unverified checkpoint"):
        load_checkpoint_with_mode(ckpt_path, mode=CheckpointMode.MODEL_LOAD, model=_TinyEEGNet(8))

    # 2. Caller-supplied expected_sha256 without sidecar -> trusted & succeeds.
    info = load_checkpoint_with_mode(
        ckpt_path,
        mode=CheckpointMode.MODEL_LOAD,
        model=_TinyEEGNet(8),
        expected_sha256=sidecar["payload_sha256"],
    )
    assert info["payload_sha256"] == sidecar["payload_sha256"]

    # 3. Restore sidecar, then tamper 1 byte in .pt -> rejected before torch.load.
    sc_path.write_text(sc_backup, encoding="utf-8")
    raw_bytes = bytearray(ckpt_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    ckpt_path.write_bytes(bytes(raw_bytes))
    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        load_checkpoint_with_mode(ckpt_path, mode=CheckpointMode.MODEL_LOAD, model=_TinyEEGNet(8))

    # 4. Arbitrary pickled Python object even with valid matching SHA-256 -> weights_only=True rejects!
    evil_path = tmp_path / "evil_pickle.pt"
    torch.save({"model_state_dict": {}, "evil": _UntrustedPicklePayload()}, evil_path)
    evil_sha = hashlib.sha256(evil_path.read_bytes()).hexdigest()
    checkpoint_sha256_sidecar_path(evil_path).write_text(
        json.dumps(
            {
                "payload_sha256": evil_sha,
                "byte_size": evil_path.stat().st_size,
                "schema_version": "2.0.0",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointIntegrityError, match="weights_only=True load failed"):
        load_checkpoint_with_mode(evil_path, mode=CheckpointMode.MODEL_LOAD, model=_TinyEEGNet(8))


def test_checkpoint_anti_mixing_best_model_state_and_fingerprints(tmp_path: Path) -> None:
    """Forbid mixing best_model_state with optimizer_state_dict and reject fingerprint mismatches."""
    model = _TinyEEGNet(8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ckpt_path = tmp_path / "anti_mix.pt"
    contract = TrainingCheckpointContract.capture(
        model=model,
        optimizer=opt,
        scheduler=None,
        grad_scaler=None,
        epoch=1,
        global_step=4,
        config_fingerprint="cfg_good",
        dataset_fingerprint="ds_good",
        split_fingerprint="sp_good",
        fold_id=1,
        sampler_state=SamplerState(epoch=1, batch_index=4, order_indices=[0, 1]),
        best_model_state=best_sd,
    )
    save_checkpoint_atomic(contract, ckpt_path)

    # Anti-mixing guard: passing use_best_model_state=True with optimizer OR resume mode MUST raise.
    for mode in CheckpointMode:
        with pytest.raises(CheckpointContractError, match="Forbidden checkpoint mix"):
            load_checkpoint_with_mode(
                ckpt_path,
                mode=mode,
                model=_TinyEEGNet(8),
                optimizer=torch.optim.AdamW(_TinyEEGNet(8).parameters(), lr=1e-3),
                expected_config_fingerprint="cfg_good",
                expected_dataset_fingerprint="ds_good",
                expected_split_fingerprint="sp_good",
                expected_fold_id=1,
                use_best_model_state=True,
            )

    for resume_mode in (CheckpointMode.ORDINARY_RESUME, CheckpointMode.EXACT_DETERMINISTIC_RESUME):
        with pytest.raises(CheckpointContractError, match="Forbidden checkpoint mix"):
            load_checkpoint_with_mode(
                ckpt_path,
                mode=resume_mode,
                model=_TinyEEGNet(8),
                expected_config_fingerprint="cfg_good",
                expected_dataset_fingerprint="ds_good",
                expected_split_fingerprint="sp_good",
                expected_fold_id=1,
                use_best_model_state=True,
            )

    # Missing or mismatched config/dataset/split/fold fingerprints MUST be rejected in both resume modes.
    for resume_mode in (CheckpointMode.ORDINARY_RESUME, CheckpointMode.EXACT_DETERMINISTIC_RESUME):
        for bad_kwargs in (
            {"expected_config_fingerprint": "cfg_bad", "expected_dataset_fingerprint": "ds_good", "expected_split_fingerprint": "sp_good", "expected_fold_id": 1},
            {"expected_config_fingerprint": "cfg_good", "expected_dataset_fingerprint": "ds_bad", "expected_split_fingerprint": "sp_good", "expected_fold_id": 1},
            {"expected_config_fingerprint": "cfg_good", "expected_dataset_fingerprint": "ds_good", "expected_split_fingerprint": "sp_bad", "expected_fold_id": 1},
            {"expected_config_fingerprint": "cfg_good", "expected_dataset_fingerprint": "ds_good", "expected_split_fingerprint": "sp_good", "expected_fold_id": 99},
            {"expected_config_fingerprint": "cfg_good", "expected_dataset_fingerprint": None, "expected_split_fingerprint": "sp_good", "expected_fold_id": 1},
            {"expected_config_fingerprint": "cfg_good", "expected_dataset_fingerprint": "ds_good", "expected_split_fingerprint": None, "expected_fold_id": 1},
        ):
            m = _TinyEEGNet(8)
            o = torch.optim.AdamW(m.parameters(), lr=1e-3)
            with pytest.raises(CheckpointCompatibilityError):
                load_checkpoint_with_mode(
                    ckpt_path,
                    mode=resume_mode,
                    model=m,
                    optimizer=o,
                    **bad_kwargs,
                )


def test_exact_deterministic_resume_strict_completeness_and_cross_device_gates(
    tmp_path: Path,
) -> None:
    """EXACT_DETERMINISTIC_RESUME must reject any missing state or CPU<->CUDA mismatch."""
    base_model = _TinyEEGNet(8)
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3)
    base_sched = torch.optim.lr_scheduler.CosineAnnealingLR(base_opt, T_max=5)
    base_scaler = _DummyGradScaler(scale=1024.0)

    def _capture_and_save(name: str, **overrides) -> Path:
        ckpt = TrainingCheckpointContract.capture(
            model=base_model,
            optimizer=base_opt,
            scheduler=base_sched,
            grad_scaler=base_scaler,
            epoch=1,
            global_step=2,
            config_fingerprint="cfg_x",
            dataset_fingerprint="ds_x",
            split_fingerprint="sp_x",
            fold_id=0,
            sampler_state=SamplerState(epoch=1, batch_index=2, order_indices=[0, 1]),
        )
        for k, v in overrides.items():
            setattr(ckpt, k, v)
        dest = tmp_path / f"{name}.pt"
        save_checkpoint_atomic(ckpt, dest)
        return dest

    fp_kwargs = {
        "expected_config_fingerprint": "cfg_x",
        "expected_dataset_fingerprint": "ds_x",
        "expected_split_fingerprint": "sp_x",
        "expected_fold_id": 0,
    }

    # 1. Missing optimizer_state_dict -> rejected
    p_no_opt = _capture_and_save("no_opt", optimizer_state_dict=None)
    m = _TinyEEGNet(8)
    o = torch.optim.AdamW(m.parameters(), lr=1e-3)
    with pytest.raises(CheckpointContractError, match="optimizer"):
        load_checkpoint_with_mode(
            p_no_opt,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m,
            optimizer=o,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=5),
            grad_scaler=_DummyGradScaler(),
            **fp_kwargs,
        )

    # 2. Missing cpu_rng_state -> rejected
    p_no_cpu_rng = _capture_and_save("no_cpu_rng", cpu_rng_state=None)
    with pytest.raises(CheckpointContractError, match="cpu_rng_state"):
        load_checkpoint_with_mode(
            p_no_cpu_rng,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m,
            optimizer=o,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=5),
            grad_scaler=_DummyGradScaler(),
            **fp_kwargs,
        )

    # 3. Missing sampler_state when has_sampler=True -> rejected
    p_no_samp = _capture_and_save("no_samp", sampler_state={}, has_sampler=True)
    with pytest.raises(CheckpointContractError, match="sampler_state"):
        load_checkpoint_with_mode(
            p_no_samp,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m,
            optimizer=o,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=5),
            grad_scaler=_DummyGradScaler(),
            **fp_kwargs,
        )

    # 4. Missing sampler_state when require_sampler_state=True (even if has_sampler=False) -> rejected
    p_opt_samp = _capture_and_save("opt_samp", sampler_state={}, has_sampler=False)
    with pytest.raises(CheckpointContractError, match="sampler_state"):
        load_checkpoint_with_mode(
            p_opt_samp,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m,
            optimizer=o,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=5),
            grad_scaler=_DummyGradScaler(),
            require_sampler_state=True,
            **fp_kwargs,
        )

    # 5. Missing scheduler instance when has_scheduler=True at capture -> rejected
    p_full = _capture_and_save("full_ok")
    with pytest.raises(CheckpointContractError, match="scheduler"):
        load_checkpoint_with_mode(
            p_full,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m,
            optimizer=o,
            scheduler=None,
            grad_scaler=_DummyGradScaler(),
            **fp_kwargs,
        )

    # 6. Missing grad_scaler instance when has_grad_scaler=True at capture -> rejected
    with pytest.raises(CheckpointContractError, match="grad_scaler"):
        load_checkpoint_with_mode(
            p_full,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m,
            optimizer=o,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=5),
            grad_scaler=None,
            **fp_kwargs,
        )

    # 7. Cross-device CUDA checkpoint loaded on CPU:
    #    MODEL_LOAD / WARM_START / ORDINARY_RESUME MUST succeed; EXACT_DETERMINISTIC_RESUME MUST reject!
    p_cuda_src = _capture_and_save(
        "cuda_src",
        source_device="cuda:0",
        has_cuda_rng=True,
        cuda_rng_states=[torch.zeros(16, dtype=torch.uint8)],
    )
    assert (
        load_checkpoint_with_mode(
            p_cuda_src, mode=CheckpointMode.MODEL_LOAD, model=_TinyEEGNet(8), map_location="cpu"
        )["source_device"]
        == "cuda:0"
    )
    assert (
        load_checkpoint_with_mode(
            p_cuda_src, mode=CheckpointMode.WARM_START, model=_TinyEEGNet(8), map_location="cpu"
        )["epoch"]
        == 0
    )
    m_ord = _TinyEEGNet(8)
    o_ord = torch.optim.AdamW(m_ord.parameters(), lr=1e-3)
    assert (
        load_checkpoint_with_mode(
            p_cuda_src,
            mode=CheckpointMode.ORDINARY_RESUME,
            model=m_ord,
            optimizer=o_ord,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(o_ord, T_max=5),
            grad_scaler=_DummyGradScaler(),
            map_location="cpu",
            **fp_kwargs,
        )["epoch"]
        == 1
    )
    with pytest.raises(CheckpointContractError, match="cross-device restore"):
        load_checkpoint_with_mode(
            p_cuda_src,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m_ord,
            optimizer=o_ord,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(o_ord, T_max=5),
            grad_scaler=_DummyGradScaler(),
            map_location="cpu",
            **fp_kwargs,
        )

    # 8. CUDA RNG missing when has_cuda_rng=True even on same-device metadata -> rejected
    p_cuda_missing_rng = _capture_and_save(
        "cuda_missing_rng",
        source_device="cpu",
        has_cuda_rng=True,
        cuda_rng_states=None,
    )
    with pytest.raises(CheckpointContractError, match="cuda_rng_states"):
        load_checkpoint_with_mode(
            p_cuda_missing_rng,
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m_ord,
            optimizer=o_ord,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(o_ord, T_max=5),
            grad_scaler=_DummyGradScaler(),
            **fp_kwargs,
        )


def test_v21_generation_manager_corrupt_fallback_and_cross_gpu_rule(tmp_path: Path) -> None:
    """Verify Task P03.11: 2-gen retention, corrupt-latest fallback, best isolation, and T4->L4 rule."""
    from src.training.checkpoints import (
        CHECKPOINT_SCHEMA_VERSION,
        GenerationCheckpointManager,
        HardwareProvenance,
    )

    assert CHECKPOINT_SCHEMA_VERSION == "2.1.0"
    mgr = GenerationCheckpointManager(tmp_path / "ckpts", keep_generations=2)

    fp_kwargs = {
        "config_fingerprint": "cfg_v21",
        "dataset_fingerprint": "ds_v21",
        "split_fingerprint": "sp_v21",
        "fold_id": 0,
    }
    model = _TinyEEGNet(8)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, eps=1e-7)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)

    t4_prov = HardwareProvenance(
        device_kind="cpu",
        gpu_name="Tesla T4",
        gpu_arch_sm="sm_75",
        cuda_version="12.6",
        cudnn_version="90501",
        torch_version=str(torch.__version__),
        precision_mode="fp32",
    )
    l4_prov = HardwareProvenance(
        device_kind="cpu",
        gpu_name="NVIDIA L4",
        gpu_arch_sm="sm_89",
        cuda_version="12.6",
        cudnn_version="90501",
        torch_version=str(torch.__version__),
        precision_mode="fp32",
    )

    # Save 3 generations -> gen_000001 pruned ONLY AFTER gen_000003 & latest_manifest committed.
    saved = []
    for ep in range(3):
        ckpt = TrainingCheckpointContract.capture(
            model=model,
            optimizer=opt,
            scheduler=sched,
            grad_scaler=None,
            epoch=ep,
            global_step=(ep + 1) * 10,
            last_completed_batch_idx=-1,
            sampler_state=SamplerState(epoch=ep + 1, batch_index=0, order_indices=[0, 1, 2]),
            early_stopping_state=EarlyStoppingState(best_metric=0.5 - 0.05 * ep, best_epoch=ep),
            hardware_provenance=t4_prov,
            **fp_kwargs,
        )
        saved.append(mgr.save_generation(ckpt, reason="epoch_end"))

    assert saved[-1]["kept_generation_ids"] == [3, 2]
    assert not (tmp_path / "ckpts" / "gen_000001.pt").exists()
    assert (tmp_path / "ckpts" / "gen_000002.pt").is_file()
    assert (tmp_path / "ckpts" / "gen_000003.pt").is_file()

    # Cross-GPU T4 -> L4 rule: EXACT_DETERMINISTIC_RESUME MUST reject; ORDINARY_RESUME MUST succeed & log!
    m2 = _TinyEEGNet(8)
    o2 = torch.optim.Adam(m2.parameters(), lr=5e-4, eps=1e-7)
    s2 = torch.optim.lr_scheduler.StepLR(o2, step_size=1)
    with pytest.raises(CheckpointContractError, match="cross-GPU"):
        load_checkpoint_with_mode(
            tmp_path / "ckpts" / "gen_000003.pt",
            mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            model=m2,
            optimizer=o2,
            scheduler=s2,
            expected_config_fingerprint="cfg_v21",
            expected_dataset_fingerprint="ds_v21",
            expected_split_fingerprint="sp_v21",
            expected_fold_id=0,
            current_hardware_provenance=l4_prov,
        )

    ord_meta = load_checkpoint_with_mode(
        tmp_path / "ckpts" / "gen_000003.pt",
        mode=CheckpointMode.ORDINARY_RESUME,
        model=m2,
        optimizer=o2,
        scheduler=s2,
        expected_config_fingerprint="cfg_v21",
        expected_dataset_fingerprint="ds_v21",
        expected_split_fingerprint="sp_v21",
        expected_fold_id=0,
        current_hardware_provenance=l4_prov,
    )
    assert ord_meta["hardware_transition"]["changed"] is True
    assert set(ord_meta["hardware_transition"]["changed_fields"]) == {"gpu_name", "gpu_arch_sm"}
    assert ord_meta["epoch"] == 2

    # Corrupt latest generation (gen_000003.pt) -> resolve_latest_valid_checkpoint falls back to gen_000002.pt!
    (tmp_path / "ckpts" / "gen_000003.pt").write_bytes(b"corrupted_truncated_bytes")
    resolved = mgr.resolve_latest_valid_checkpoint()
    assert resolved is not None
    assert resolved["generation_id"] == 2
    assert resolved["fell_back_from_corrupt"] is True
    assert len(resolved["corrupt_candidates"]) == 1

    # Save optimizer-free best_inner_val.pt -> MODEL_LOAD succeeds, RESUME strictly rejected!
    best_info = mgr.save_best_inner_val(
        model=model,
        epoch=1,
        global_step=20,
        inner_val_loss=0.41,
        hardware_provenance=t4_prov,
        normalizer_state={"medians": [0.0], "iqrs": [1.0], "eps": 1e-6, "fold_id": 0, "n_windows_fitted": 4, "fitted_window_ids": ["w0"], "fitted_window_ids_sha256": "abc"},
        **fp_kwargs,
    )
    assert best_info["path"].name == "best_inner_val.pt"
    loaded_best = load_checkpoint_with_mode(
        best_info["path"],
        mode=CheckpointMode.MODEL_LOAD,
        model=_TinyEEGNet(8),
        use_best_model_state=True,
    )
    assert loaded_best["is_best_weights_only"] is True
    assert loaded_best["normalizer_state"] is not None

    with pytest.raises(CheckpointContractError, match="best-weights-only"):
        load_checkpoint_with_mode(
            best_info["path"],
            mode=CheckpointMode.ORDINARY_RESUME,
            model=m2,
            optimizer=o2,
            expected_config_fingerprint="cfg_v21",
            expected_dataset_fingerprint="ds_v21",
            expected_split_fingerprint="sp_v21",
            expected_fold_id=0,
        )


def test_epoch_aware_sampler_persistent_workers_and_aug_v1(tmp_path: Path) -> None:
    """Verify persistent_workers=True varies batches & aug_v1 across epochs, and num_workers=0 == 2."""
    from src.training.datasets import (
        AUGMENTATION_VERSION_V1_XDS,
        EpochAwareDeterministicSampler,
        resolve_augmentation_fn,
    )

    t_dir, e_dir, samples = _build_sharded_fixture(
        tmp_path,
        patient_id="syn_ep",
        n_records=2,
        n_windows_per_record=12,
        n_bands=5,
        n_channels=4,
        time_steps=64,
        causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
        layer_name="branch_a_layer4",
    )
    # Give first 6 windows positive urgency (>0) and remaining 18 interictal (0.0) so 2:1 resamples cleanly.
    labeled_samples: list[WindowSampleRef] = []
    for idx, s in enumerate(samples):
        is_pos = idx < 6
        labeled_samples.append(
            WindowSampleRef(
                patient_id=s.patient_id,
                record_id=s.record_id,
                window_id=s.window_id,
                local_window_idx=s.local_window_idx,
                start_sample=s.start_sample,
                end_sample=s.end_sample,
                label=0.75 if is_pos else 0.0,
                label_class="preictal" if is_pos else "interictal",
                tts=300.0 if is_pos else float("nan"),
                sampling_rate=s.sampling_rate,
            )
        )

    mgr = SeedManager.from_master_seed(42)
    aug_fn = resolve_augmentation_fn(AUGMENTATION_VERSION_V1_XDS)
    assert aug_fn is not None

    def _run_two_epochs(num_workers: int, persistent: bool) -> dict[int, list[tuple[list[str], np.ndarray]]]:
        ds = EEGWindowDataset(
            labeled_samples,
            temporal_layer_dir=t_dir,
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            representation_mode=RepresentationMode.MULTIBAND_128HZ,
            temporal_array_name="multiband",
            entropy_layer_dir=e_dir,
            seed_manager=mgr,
            fold_id=0,
            epoch=0,
            augment_fn=aug_fn,
            augment_positive_only=True,
            split_role="fit_train",
        )
        sampler = EpochAwareDeterministicSampler(
            labeled_samples,
            batch_size=6,
            seed_manager=mgr,
            patient_id="syn_ep",
            fold_id=0,
            imbalance_policy="epoch_resampled_2to1",
            neg_to_pos_ratio=2.0,
        )
        loader = create_eeg_dataloader(
            ds,
            batch_sampler=sampler,
            num_workers=num_workers,
            prefetch_factor=2 if num_workers > 0 else None,
            persistent_workers=persistent and num_workers > 0,
            seed_manager=mgr,
            patient_id="syn_ep",
            fold_id=0,
            epoch=0,
        )
        out: dict[int, list[tuple[list[str], np.ndarray]]] = {}
        try:
            for ep in (0, 1):
                sampler.set_epoch(ep, start_batch_offset=0)
                ep_batches: list[tuple[list[str], np.ndarray]] = []
                for batch in loader:
                    assert int(batch["sampler_epoch"][0].item()) == ep
                    ep_batches.append((list(batch["window_id"]), batch["inputs"]["temporal"].numpy()))
                out[ep] = ep_batches
        finally:
            ds.close()
        return out

    res_w0 = _run_two_epochs(num_workers=0, persistent=False)
    res_w2_persist = _run_two_epochs(num_workers=2, persistent=True)

    # Epoch 0 and Epoch 1 MUST differ even under persistent_workers=True (no stale worker epoch!).
    wids_e0 = [w for b, _ in res_w2_persist[0] for w in b]
    wids_e1 = [w for b, _ in res_w2_persist[1] for w in b]
    assert wids_e0 != wids_e1

    # num_workers=0 and num_workers=2 (persistent_workers=True) MUST be bit-exact on BOTH epochs!
    for ep in (0, 1):
        assert len(res_w0[ep]) == len(res_w2_persist[ep])
        for (ids_a, arr_a), (ids_b, arr_b) in zip(res_w0[ep], res_w2_persist[ep]):
            assert ids_a == ids_b
            assert np.array_equal(arr_a, arr_b)
