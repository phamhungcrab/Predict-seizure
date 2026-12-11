#!/usr/bin/env python3
"""Historical Phase 02 CUDA determinism smoke worker (Test 11 — NOT the Phase 03 scientific pipeline).

IMPORTANT PROVENANCE NOTICE:
  This script's `SmokeCNNBiLSTMEntropyNet` + `BCEWithLogitsLoss` + `AdamW` loop was strictly an
  isolated Phase 02 CUDA kernel determinism & synchronized timing smoke test (Test 11). It is
  NOT the Phase 03 scientific training pipeline (which lives in `src/models/cnn_bilstm.py`,
  `src/training/losses.py`, `src/training/engine.py`, and `scripts/run_training.py`).
  In Phase 03 (Task P03.02), its split loader was upgraded to `CanonicalSplitReader` (fail-closed)
  to eliminate all legacy key fallbacks and hardcoded record assumptions.

Reproduction CLI (must be launched via `scripts/run_deterministic.py` so `PYTHONHASHSEED` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` are set prior to Python interpreter startup):

  python scripts/run_deterministic.py --seed 42 --cublas-config :4096:8 -- \\
      scripts/colab_t4_repro_worker.py --run-id 1 --cache-root /content/drive_pull/cache \\
      --out-dir /content/t4_repro_runs --seed 42
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn

REPO_ROOT = Path(os.environ.get("EEG_COLAB_REPO_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.schema import BranchMode, LabelClass, SplitRole
from src.preprocessing.dsp_parity import compute_numerical_parity_metrics
from src.preprocessing.fingerprints import compute_training_fingerprint
from src.repro import (
    RNGDomain,
    RuntimeConfig,
    SeedManager,
    configure_deterministic_runtime,
    verify_prelaunch_env,
)
from src.training import (
    CheckpointMode,
    EEGWindowDataset,
    RepresentationMode,
    RobustEntropyNormalizer,
    SamplerState,
    TrainingCheckpointContract,
    WindowSampleRef,
    create_eeg_dataloader,
    load_checkpoint_with_mode,
    save_checkpoint_atomic,
)
from src.training.datasets import load_shard_metadata
from src.training.split_reader import (
    CanonicalSplitFold,
    CanonicalSplitReader,
    fit_fold_entropy_normalizer,
)


class SmokeCNNBiLSTMEntropyNet(nn.Module):
    """Lightweight Branch-A-compatible PyTorch smoke model (Conv1d + BiLSTM + Dropout + Entropy head)."""

    def __init__(self, n_bands: int = 5, n_channels: int = 22, entropy_dim: int = 66) -> None:
        super().__init__()
        in_ch = n_bands * n_channels  # 110
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),  # 1280 -> 640 -> 160
        )
        self.bilstm = nn.LSTM(
            input_size=64,
            hidden_size=32,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(p=0.2)
        self.entropy_proj = nn.Sequential(
            nn.Linear(entropy_dim, 32),
            nn.GELU(),
        )
        self.classifier = nn.Linear(64 + 32, 1)

    def forward(self, temporal: torch.Tensor, entropy: torch.Tensor) -> torch.Tensor:
        b, f_dim, c_dim, t_dim = temporal.shape
        x = temporal.reshape(b, f_dim * c_dim, t_dim)
        x = self.conv(x)
        x = x.transpose(1, 2).contiguous()
        lstm_out, _ = self.bilstm(x)
        pooled = self.dropout(lstm_out.mean(dim=1))
        ent_feat = self.entropy_proj(entropy)
        fused = torch.cat([pooled, ent_feat], dim=-1)
        return self.classifier(fused).squeeze(-1)


def _flatten_params(model: nn.Module) -> np.ndarray:
    parts = [p.detach().cpu().to(torch.float32).numpy().ravel() for p in model.parameters()]
    return np.concatenate(parts, axis=0)


def _flatten_grads(model: nn.Module) -> np.ndarray:
    parts = [
        p.grad.detach().cpu().to(torch.float32).numpy().ravel()
        for p in model.parameters()
        if p.grad is not None
    ]
    return np.concatenate(parts, axis=0)


def _load_canonical_fold_and_smoke_batch(
    l3_dir: Path,
    l4_dir: Path,
    split_manifest_path: Path,
    *,
    fold_id: int = 0,
    batch_size: int = 64,
) -> tuple[CanonicalSplitFold, RobustEntropyNormalizer, list[str], list[WindowSampleRef], dict[str, int]]:
    """Fail-closed canonical split loading (P03.02): zero key fallbacks or hardcoded records."""
    reader = CanonicalSplitReader(
        split_manifest_path=split_manifest_path,
        records_manifest_path=REPO_ROOT / "data_manifests" / "chb01_records.json",
        seizure_events_path=REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv",
    )
    fold = reader.load_fold(
        fold_id,
        shard_dirs_to_verify=(l3_dir, l4_dir),
        roles_to_verify_on_disk=(SplitRole.FIT_TRAIN,),
    )
    normalizer = fit_fold_entropy_normalizer(fold, l3_dir, sph_mode="exclude")
    fit_samples = fold.samples_for_role(SplitRole.FIT_TRAIN, sph_mode="exclude")
    preictal = [s for s in fit_samples if s.label_class == LabelClass.PREICTAL.value]
    interictal = [s for s in fit_samples if s.label_class == LabelClass.INTERICTAL.value]
    half = batch_size // 2
    chosen = preictal[:half] + interictal[: (batch_size - len(preictal[:half]))]
    refs: list[WindowSampleRef] = [
        WindowSampleRef(
            patient_id=s.patient_id,
            record_id=s.record_id,
            window_id=s.window_id,
            local_window_idx=s.local_window_idx,
            start_sample=s.start_sample,
            end_sample=s.end_sample,
            label=1.0 if s.label_class == LabelClass.PREICTAL.value else 0.0,
            label_class=s.label_class,
            tts=s.tts,
            event_id=s.event_id,
            sampling_rate=s.sampling_rate,
            segment_id=s.segment_id,
            patient_start_time=s.patient_start_time,
            patient_end_time=s.patient_end_time,
        )
        for s in chosen
    ]
    n_pos = sum(1 for r in refs if r.label > 0.0)
    n_neg = len(refs) - n_pos
    return (
        fold,
        normalizer,
        list(fold.fit_train_record_ids),
        refs,
        {"n_preictal": n_pos, "n_interictal": n_neg, "total_selected": len(refs)},
    )


def _benchmark_cpu_vs_gpu_batched_fft_filter(
    l1_dir: Path,
    record_id: str,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Benchmark batched 5-band FFT filtering on 64 real [22, 2560] fit_train windows (CPU vs CUDA)."""
    l1_meta = load_shard_metadata(l1_dir, record_id)
    mm = np.load(l1_dir / l1_meta.arrays["raw_eeg_uv"].filename, mmap_mode="r", allow_pickle=False)
    win_len = 2560
    step = 512
    raw_batch = np.stack(
        [np.array(mm[:, i * step : i * step + win_len], dtype=np.float32, copy=True) for i in range(batch_size)],
        axis=0,
    )
    del mm

    bands = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 70.0))
    freqs_np = np.fft.rfftfreq(win_len, d=1.0 / 256.0).astype(np.float32)
    masks_np = np.stack(
        [((freqs_np >= lo) & (freqs_np <= hi)).astype(np.float32) for lo, hi in bands],
        axis=0,
    )

    x_cpu = torch.from_numpy(raw_batch)
    m_cpu = torch.from_numpy(masks_np).view(1, 5, 1, -1)

    def _fft_5band(x_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
        spec = torch.fft.rfft(x_t, n=win_len, dim=-1)
        spec_b = spec.unsqueeze(1) * mask_t
        return torch.fft.irfft(spec_b, n=win_len, dim=-1)

    _ = _fft_5band(x_cpu, m_cpu)
    cpu_times_ms: list[float] = []
    cpu_out: torch.Tensor | None = None
    for _ in range(5):
        t0 = time.perf_counter()
        cpu_out = _fft_5band(x_cpu, m_cpu)
        cpu_times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert cpu_out is not None

    m_gpu = m_cpu.to(device)
    x_gpu_warm = x_cpu.to(device)
    _ = _fft_5band(x_gpu_warm, m_gpu)
    torch.cuda.synchronize(device)

    gpu_kernel_ms: list[float] = []
    for _ in range(10):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = _fft_5band(x_gpu_warm, m_gpu)
        torch.cuda.synchronize(device)
        gpu_kernel_ms.append((time.perf_counter() - t0) * 1000.0)

    gpu_e2e_ms: list[float] = []
    gpu_out_host: np.ndarray | None = None
    for _ in range(10):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        xg = x_cpu.to(device, non_blocking=False)
        yg = _fft_5band(xg, m_gpu)
        yh = yg.cpu()
        torch.cuda.synchronize(device)
        gpu_e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        gpu_out_host = yh.numpy()
    assert gpu_out_host is not None

    parity = compute_numerical_parity_metrics(cpu_out.numpy(), gpu_out_host, atol=1e-3, rtol=1e-3)
    cpu_mean = float(np.mean(cpu_times_ms))
    gpu_k_mean = float(np.mean(gpu_kernel_ms))
    gpu_e2e_mean = float(np.mean(gpu_e2e_ms))

    return {
        "input_batch_shape": list(raw_batch.shape),
        "output_multiband_shape": list(gpu_out_host.shape),
        "input_payload_mib": round(raw_batch.nbytes / (1024**2), 3),
        "output_payload_mib": round(gpu_out_host.nbytes / (1024**2), 3),
        "cpu_torch_fft_mean_ms": round(cpu_mean, 4),
        "gpu_cufft_kernel_only_mean_ms": round(gpu_k_mean, 4),
        "gpu_full_h2d_kernel_d2h_mean_ms": round(gpu_e2e_mean, 4),
        "kernel_only_speedup_vs_cpu": round(cpu_mean / max(gpu_k_mean, 1e-6), 2),
        "end_to_end_speedup_vs_cpu": round(cpu_mean / max(gpu_e2e_mean, 1e-6), 2),
        "cpu_vs_gpu_numerical_parity": parity,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic Tesla T4 GPU reproducibility & synchronized timing worker (Test 11)"
    )
    parser.add_argument("--run-id", type=int, required=True, help="Independent subprocess run index (1 or 2)")
    parser.add_argument("--cache-root", type=Path, required=True, help="Path to 4-layer cache directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .npz & metadata JSON")
    parser.add_argument("--seed", type=int, default=42, help="Master deterministic seed (default: 42)")
    args = parser.parse_args(argv)

    started_utc = datetime.now(timezone.utc).isoformat()
    env_check = verify_prelaunch_env(expected_hash_seed=args.seed, require_cublas_workspace=True)
    if not env_check.ok:
        raise RuntimeError(f"Pre-launch determinism env check failed: {env_check.issues}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available inside Test 11 worker!")

    rt_report = configure_deterministic_runtime(RuntimeConfig(master_seed=args.seed), strict_env=True)
    seed_mgr = SeedManager.from_master_seed(args.seed, split_seed=args.seed, train_seed=args.seed)

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    l1_dir = args.cache_root / "shared_raw" / "chb01"
    l3_dir = args.cache_root / "branch_a" / "window_features" / "chb01"
    l4_dir = args.cache_root / "branch_a" / "model_ready" / "xds_128hz_bands_channels_time" / "chb01"

    fold, normalizer, fit_train_records_used, refs, class_counts = _load_canonical_fold_and_smoke_batch(
        l3_dir,
        l4_dir,
        REPO_ROOT / "artifacts" / "phase01" / "chb01_split_manifest_A1.json",
        fold_id=0,
        batch_size=64,
    )

    ds = EEGWindowDataset(
        refs,
        temporal_layer_dir=l4_dir,
        branch_mode=BranchMode.BRANCH_A_OFFLINE,
        representation_mode=RepresentationMode.MULTIBAND_128HZ,
        temporal_array_name="X_multiband",
        entropy_layer_dir=l3_dir,
        entropy_normalizer=normalizer,
        seed_manager=seed_mgr,
        fold_id=0,
        epoch=0,
    )
    loader = create_eeg_dataloader(
        ds,
        batch_size=64,
        shuffle=True,
        seed_manager=seed_mgr,
        patient_id="chb01",
        fold_id=0,
        epoch=0,
    )

    t_batch0 = time.perf_counter()
    batch = next(iter(loader))
    host_batch_ms = (time.perf_counter() - t_batch0) * 1000.0
    ds.close()

    t_init0 = time.perf_counter()
    init_seed_cpu = seed_mgr.seed_int63(RNGDomain.MODEL_INIT, patient_id="chb01", fold_id=0)
    init_seed_cuda = seed_mgr.seed_int63(RNGDomain.TORCH_CUDA, patient_id="chb01", fold_id=0)
    torch.manual_seed(init_seed_cpu)
    torch.cuda.manual_seed_all(init_seed_cuda)
    model = SmokeCNNBiLSTMEntropyNet().to(device)
    torch.cuda.synchronize(device)
    gpu_init_ms = (time.perf_counter() - t_init0) * 1000.0

    init_params_vec = _flatten_params(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    torch.cuda.synchronize(device)
    t_h2d0 = time.perf_counter()
    x_temp_gpu = batch["inputs"]["temporal"].to(device, dtype=torch.float32, non_blocking=False)
    x_ent_gpu = batch["inputs"]["entropy"].to(device, dtype=torch.float32, non_blocking=False)
    y_gpu = batch["target"].to(device, dtype=torch.float32, non_blocking=False)
    torch.cuda.synchronize(device)
    h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    t_step0 = time.perf_counter()
    logits_gpu = model(x_temp_gpu, x_ent_gpu)
    loss_gpu = criterion(logits_gpu, y_gpu)
    loss_gpu.backward()
    grads_vec = _flatten_grads(model)
    optimizer.step()
    torch.cuda.synchronize(device)
    cold_step_ms = (time.perf_counter() - t_step0) * 1000.0

    torch.cuda.synchronize(device)
    t_d2h0 = time.perf_counter()
    logits_cpu = logits_gpu.detach().cpu().numpy()
    loss_cpu = np.array([float(loss_gpu.detach().cpu().item())], dtype=np.float32)
    torch.cuda.synchronize(device)
    d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0

    post_step_params_vec = _flatten_params(model)
    loaded_batch_concat = np.concatenate(
        [
            batch["inputs"]["temporal"].detach().cpu().numpy().ravel(),
            batch["inputs"]["entropy"].detach().cpu().numpy().ravel(),
            batch["target"].detach().cpu().numpy().astype(np.float32).ravel(),
        ],
        axis=0,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_out = args.out_dir / f"t4_repro_run_{args.run_id}.npz"
    np.savez(
        npz_out,
        initial_parameters=init_params_vec,
        loaded_eeg_batch=loaded_batch_concat,
        forward_logits=logits_cpu,
        loss=loss_cpu,
        gradients=grads_vec,
        post_step_parameters=post_step_params_vec,
    )

    extra_benchmarks: dict[str, Any] = {}
    if args.run_id == 1:
        dataset_fp = fold.dataset_fingerprint
        split_fp = fold.split_fingerprint
        cfg_fp = compute_training_fingerprint(
            feature_representation_fingerprint="smoke_t4_xds_128hz_ent66",
            labeling_protocol_fingerprint=f"{fold.protocol_id}_sph{int(fold.sph_s)}_sop{int(fold.preictal_horizon_s)}_post{int(fold.post_ictal_s)}",
            split_fingerprint=split_fp,
            model_name="SmokeCNNBiLSTMEntropyNet",
            train_seed=args.seed,
            optimizer_config={"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64},
            loss_config={"loss": "BCEWithLogitsLoss", "dropout": 0.2},
        )
        ckpt_path = args.out_dir / "t4_step1_exact_resume.pt"
        cap_kwargs: dict[str, Any] = {
            "model": model,
            "optimizer": optimizer,
            "scheduler": None,
            "grad_scaler": None,
            "epoch": 0,
            "global_step": 1,
            "config_fingerprint": cfg_fp,
            "fold_id": 0,
            "sampler_state": SamplerState(epoch=0, batch_index=1, order_indices=list(range(64))),
        }
        cap_params = inspect.signature(TrainingCheckpointContract.capture).parameters
        if "dataset_fingerprint" in cap_params:
            cap_kwargs["dataset_fingerprint"] = dataset_fp
        if "split_fingerprint" in cap_params:
            cap_kwargs["split_fingerprint"] = split_fp

        ckpt_obj = TrainingCheckpointContract.capture(**cap_kwargs)
        ckpt_sidecar = save_checkpoint_atomic(ckpt_obj, ckpt_path)

        optimizer.zero_grad(set_to_none=True)
        logits_cont = model(x_temp_gpu, x_ent_gpu)
        loss_cont = criterion(logits_cont, y_gpu)
        loss_cont.backward()
        optimizer.step()
        cont_step2_params = _flatten_params(model)
        cont_step2_logits = logits_cont.detach().cpu().numpy()

        restored_model = SmokeCNNBiLSTMEntropyNet().to(device)
        restored_opt = torch.optim.AdamW(restored_model.parameters(), lr=1e-3, weight_decay=1e-4)
        load_kwargs: dict[str, Any] = {
            "mode": CheckpointMode.EXACT_DETERMINISTIC_RESUME,
            "model": restored_model,
            "optimizer": restored_opt,
            "expected_config_fingerprint": cfg_fp,
            "expected_fold_id": 0,
            "map_location": device,
        }
        load_params = inspect.signature(load_checkpoint_with_mode).parameters
        if "expected_dataset_fingerprint" in load_params:
            load_kwargs["expected_dataset_fingerprint"] = dataset_fp
        if "expected_split_fingerprint" in load_params:
            load_kwargs["expected_split_fingerprint"] = split_fp

        restore_meta = load_checkpoint_with_mode(ckpt_path, **load_kwargs)
        restored_model.train()
        restored_opt.zero_grad(set_to_none=True)
        logits_rest = restored_model(x_temp_gpu, x_ent_gpu)
        loss_rest = criterion(logits_rest, y_gpu)
        loss_rest.backward()
        restored_opt.step()
        rest_step2_params = _flatten_params(restored_model)
        rest_step2_logits = logits_rest.detach().cpu().numpy()

        warm_step_ms: list[float] = []
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            tw0 = time.perf_counter()
            lg = model(x_temp_gpu, x_ent_gpu)
            ls = criterion(lg, y_gpu)
            ls.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            warm_step_ms.append((time.perf_counter() - tw0) * 1000.0)

        fft_bench = _benchmark_cpu_vs_gpu_batched_fft_filter(
            l1_dir,
            record_id=fold.fit_train_record_ids[0],
            device=device,
            batch_size=64,
        )
        peak_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_vram_res_mib = torch.cuda.max_memory_reserved(device) / (1024**2)
        peak_rss_mib = psutil.Process(os.getpid()).memory_info().rss / (1024**2)

        extra_benchmarks = {
            "cuda_exact_checkpoint_resume_verification": {
                "checkpoint_sha256": ckpt_sidecar.get("sha256") or ckpt_sidecar.get("payload_sha256"),
                "checkpoint_bytes": ckpt_sidecar["byte_size"],
                "rng_restored": restore_meta["rng_restored"],
                "step2_logits_parity": compute_numerical_parity_metrics(
                    cont_step2_logits, rest_step2_logits, atol=0.0, rtol=0.0
                ),
                "step2_parameters_parity": compute_numerical_parity_metrics(
                    cont_step2_params, rest_step2_params, atol=0.0, rtol=0.0
                ),
            },
            "synchronized_gpu_timings_ms": {
                "dataloader_host_batch_materialize_ms": round(host_batch_ms, 4),
                "gpu_context_and_model_init_ms": round(gpu_init_ms, 4),
                "h2d_transfer_b64_ms": round(h2d_ms, 4),
                "cold_first_step_fwd_bwd_opt_ms": round(cold_step_ms, 4),
                "warm_20_steps_fwd_bwd_opt": {
                    "n_steps": 20,
                    "mean_ms": round(float(np.mean(warm_step_ms)), 4),
                    "median_ms": round(float(np.median(warm_step_ms)), 4),
                    "p95_ms": round(float(np.percentile(warm_step_ms, 95)), 4),
                    "min_ms": round(float(np.min(warm_step_ms)), 4),
                    "max_ms": round(float(np.max(warm_step_ms)), 4),
                },
                "d2h_transfer_logits_loss_ms": round(d2h_ms, 4),
            },
            "memory_footprint_mib": {
                "process_rss_system_ram_mib": round(peak_rss_mib, 3),
                "peak_vram_allocated_mib": round(peak_vram_alloc_mib, 3),
                "peak_vram_reserved_mib": round(peak_vram_res_mib, 3),
            },
            "cpu_vs_t4_gpu_batched_fft_5band_benchmark": fft_bench,
        }

    meta_out = args.out_dir / f"t4_repro_run_{args.run_id}_meta.json"
    payload = {
        "run_id": args.run_id,
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "runtime_report": rt_report.to_dict(),
        "fit_train_normalizer_record_count": len(fit_train_records_used),
        "fit_train_normalizer_sample_records": fit_train_records_used[:6],
        "batch_composition": class_counts,
        "batch_temporal_shape": list(batch["inputs"]["temporal"].shape),
        "batch_entropy_shape": list(batch["inputs"]["entropy"].shape),
        "model_parameter_count": int(init_params_vec.size),
        "step1_loss": float(loss_cpu[0]),
        "extra_benchmarks": extra_benchmarks,
    }
    meta_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
