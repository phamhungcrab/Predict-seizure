#!/usr/bin/env python3
"""Reproducible Google Colab GPU Benchmark Suite across all 4 Phase 05 EEG architectures (Milestone 05-G).

Benchmarks all 4 model families (6 architecture x representation configurations) on real `chb01`
Fold-0 `fit_train` and `inner_validation` shards (`A1` protocol) with STRICT ZERO `outer_test`
and ZERO `calibration` loading:
  1. `cnn_bilstm`          (`R1`: 128 Hz Layer-4 `X_multiband`, `n_bands=5`, `72,001` trainable params)
  2. `cnn_tcn`             (`R1`: 128 Hz Layer-4 `X_multiband`, `n_bands=5`, `136,001` trainable params)
  3. `cnn_tcn_r2_256hz`    (`R2`: 256 Hz Layer-2 `filtered_eeg_uv`, `n_bands=1`, `256 Hz` causal/non-causal TCN)
  4. `cnn_transformer`     (`R1`: 128 Hz Layer-4 `X_multiband`, `n_bands=5`, `170,465` trainable params)
  5. `eeg_vit`             (`R3`: 256 Hz Layer-2 `filtered_eeg_uv` -> native 256 Hz STFT `36x80`, `176,481` params)
  6. `eeg_vit_r1_128hz`    (`R1`: 128 Hz Layer-4 `X_multiband` -> 128 Hz STFT `36x80`, `176,481` params)

Measurements per specification:
  - Trainable & non-trainable parameter counts, buffer elements, receptive field / token count (`architecture_summary`)
  - Step microbenchmark grid across batch sizes (`32, 64, 128`) x precision modes (`fp32, amp_fp16`):
      * DataLoader + H2D transfer latency (`ms/batch`)
      * Forward pass latency (`ms/batch`)
      * Forward + loss + backward + unscale + clip_grad_norm + optimizer.step latency (`ms/batch`)
      * Finite loss & finite gradient verification (`all_losses_finite`, `all_grads_finite`, `amp_skipped_steps`)
      * Peak host RSS RAM (`MiB`), peak GPU VRAM allocated & reserved (`MiB`), live `nvidia-smi` SM/mem telemetry
  - Full 1-epoch training wall time (`s/epoch`), training throughput (`windows/s`), and `inner_validation`
    wall time (`s`) + throughput (`windows/s`) at canonical `batch_size=64` (`fp32` and `amp_fp16`)
  - 2-run consecutive seeded `TrainingEngine` bitwise determinism verification (`fp32` and `amp_fp16`):
    verifies finite loss/gradients and exact parameter/buffer bitwise repeatability across 2 seeded runs
  - Real Google Drive v3 (or durable mirror) two-phase checkpoint upload + SHA-256 read-back verify wall time (`s`)
  - Decoupled 23-column `StreamingInferenceEngine` throughput (`windows/s` & `ms/window`) strictly on
    `inner_validation` (`0` `outer_test` rows touched or loaded).

Recommended invocation under pre-launch determinism wrapper:
    python scripts/run_deterministic.py --seed 42 --cublas-config :4096:8 -- \\
        scripts/benchmark_phase05_models.py \\
        --cache-root /content/cache_ssd \\
        --output-json /content/phase05_out/p05_g_gpu_benchmarks.json \\
        --device cuda:0 --enable-drive-probe
"""

from __future__ import annotations

import argparse
import base64
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import psutil
import torch
import yaml

from src.data.schema import BranchMode
from src.evaluation.validator import PredictionBundleValidator, assert_no_outer_test_leakage
from src.models import build_model_from_config
from src.preprocessing.drive_sync import DriveApiV3Backend, assert_zero_secrets_in_payload
from src.repro.runtime import RuntimeConfig, configure_deterministic_runtime, verify_prelaunch_env
from src.repro.seed import RNGDomain, SeedConfig, SeedManager
from src.training.checkpoints import (
    CheckpointMode,
    HardwareProvenance,
    checkpoint_sha256_sidecar_path,
    load_checkpoint_with_mode,
)
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.datasets import (
    AUGMENTATION_VERSION_V1_XDS,
    AUGMENTATION_VERSION_V2_RAW256,
    EEGWindowDataset,
    EpochAwareDeterministicSampler,
    RepresentationMode,
    RobustEntropyNormalizer,
    create_eeg_dataloader,
    resolve_augmentation_fn,
)
from src.training.engine import CosineDecayLR, TrainingEngine, TrainingEngineConfig
from src.training.inference import StreamingInferenceConfig, StreamingInferenceEngine
from src.training.losses import build_loss_from_config
from src.training.split_reader import (
    CanonicalSplitFold,
    CanonicalSplitReader,
    DataLeakageError,
    fit_fold_entropy_normalizer,
)

WINDOWS_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))")


class _EphemeralDriveBackend(DriveApiV3Backend):
    """In-memory Google Drive v3 `drive.file` backend initialized from ephemeral `/dev/shm` payload."""

    def __init__(self, b64_payload: str, project_root_name: str = "EEG_Research") -> None:
        if not b64_payload:
            raise RuntimeError("Missing ephemeral Drive v3 authorization payload.")
        self._ephem_payload = json.loads(base64.b64decode(b64_payload.encode("ascii")).decode("utf-8"))
        super().__init__(project_root_name=project_root_name)

    def _build_verified_drive_service(self) -> Any:
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        creds = Credentials(
            token=str(self._ephem_payload["access_token"]),
            quota_project_id=(
                str(self._ephem_payload["quota_project"])
                if self._ephem_payload.get("quota_project")
                else None
            ),
        )
        self._verified_creds = creds
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    def clear_ephemeral_secret(self) -> None:
        self._ephem_payload.clear()
        self._verified_creds = None


@dataclass(frozen=True)
class BenchmarkSpec:
    """One model x input representation benchmark specification for Milestone 05-G."""

    spec_id: str
    representation_tag: str
    yaml_rel_path: str
    temporal_layer_rel: str
    representation_mode: str
    temporal_array_name: str
    temporal_sfreq_hz: float
    seq_len: int
    n_bands_override: int | None
    augmentation_version: str
    expected_trainable_params: int | None = None


CANONICAL_PHASE05_SPECS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        spec_id="cnn_bilstm_r1_128hz",
        representation_tag="R1_multiband_128hz_layer4",
        yaml_rel_path="configs/phase05_cnn_bilstm_a1.yaml",
        temporal_layer_rel="branch_a/model_ready/xds_128hz_bands_channels_time/chb01",
        representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
        temporal_array_name="X_multiband",
        temporal_sfreq_hz=128.0,
        seq_len=1280,
        n_bands_override=5,
        augmentation_version=AUGMENTATION_VERSION_V1_XDS,
        expected_trainable_params=72001,
    ),
    BenchmarkSpec(
        spec_id="cnn_tcn_r1_128hz",
        representation_tag="R1_multiband_128hz_layer4",
        yaml_rel_path="configs/phase05_cnn_tcn_a1.yaml",
        temporal_layer_rel="branch_a/model_ready/xds_128hz_bands_channels_time/chb01",
        representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
        temporal_array_name="X_multiband",
        temporal_sfreq_hz=128.0,
        seq_len=1280,
        n_bands_override=5,
        augmentation_version=AUGMENTATION_VERSION_V1_XDS,
        expected_trainable_params=136001,
    ),
    BenchmarkSpec(
        spec_id="cnn_tcn_r2_256hz",
        representation_tag="R2_raw_256hz_layer2",
        yaml_rel_path="configs/phase05_cnn_tcn_a1.yaml",
        temporal_layer_rel="branch_a/A_offline_original_filter/chb01",
        representation_mode=RepresentationMode.RAW_256HZ.value,
        temporal_array_name="filtered_eeg_uv",
        temporal_sfreq_hz=256.0,
        seq_len=2560,
        n_bands_override=1,
        augmentation_version=AUGMENTATION_VERSION_V2_RAW256,
        expected_trainable_params=None,
    ),
    BenchmarkSpec(
        spec_id="cnn_transformer_r1_128hz",
        representation_tag="R1_multiband_128hz_layer4",
        yaml_rel_path="configs/phase05_cnn_transformer_a1.yaml",
        temporal_layer_rel="branch_a/model_ready/xds_128hz_bands_channels_time/chb01",
        representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
        temporal_array_name="X_multiband",
        temporal_sfreq_hz=128.0,
        seq_len=1280,
        n_bands_override=5,
        augmentation_version=AUGMENTATION_VERSION_V1_XDS,
        expected_trainable_params=170465,
    ),
    BenchmarkSpec(
        spec_id="eeg_vit_r3_256hz_stft",
        representation_tag="R3_native_stft_from_256hz_layer2",
        yaml_rel_path="configs/phase05_eeg_vit_a1.yaml",
        temporal_layer_rel="branch_a/A_offline_original_filter/chb01",
        representation_mode=RepresentationMode.RAW_256HZ.value,
        temporal_array_name="filtered_eeg_uv",
        temporal_sfreq_hz=256.0,
        seq_len=2560,
        n_bands_override=1,
        augmentation_version=AUGMENTATION_VERSION_V2_RAW256,
        expected_trainable_params=176481,
    ),
    BenchmarkSpec(
        spec_id="eeg_vit_r1_128hz_stft",
        representation_tag="R1_controlled_stft_from_128hz_layer4",
        yaml_rel_path="configs/phase05_eeg_vit_a1.yaml",
        temporal_layer_rel="branch_a/model_ready/xds_128hz_bands_channels_time/chb01",
        representation_mode=RepresentationMode.MULTIBAND_128HZ.value,
        temporal_array_name="X_multiband",
        temporal_sfreq_hz=128.0,
        seq_len=1280,
        n_bands_override=5,
        augmentation_version=AUGMENTATION_VERSION_V1_XDS,
        expected_trainable_params=176481,
    ),
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _host_rss_mib() -> float:
    return float(psutil.Process().memory_info().rss) / float(1024 * 1024)


def _query_nvidia_smi_live() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False}
    cmd = [
        smi,
        "--query-gpu=name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"available": False, "returncode": proc.returncode}
    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 8:
        return {"available": True, "raw": line}

    def _to_float(val: str) -> float | None:
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except ValueError:
            return None

    return {
        "available": True,
        "gpu_name": parts[0],
        "driver_version": parts[1],
        "gpu_sm_utilization_pct": _to_float(parts[2]),
        "gpu_mem_utilization_pct": _to_float(parts[3]),
        "gpu_memory_used_mib": _to_float(parts[4]),
        "gpu_memory_total_mib": _to_float(parts[5]),
        "gpu_temperature_c": _to_float(parts[6]),
        "gpu_power_draw_w": _to_float(parts[7]),
    }


def _collect_environment_header(device: torch.device, cache_root: Path) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    du = shutil.disk_usage(cache_root if cache_root.exists() else REPO_ROOT)
    git_sha = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
    )
    git_status = (
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
    )
    cuda_props: dict[str, Any] = {}
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        prop = torch.cuda.get_device_properties(idx)
        cuda_props = {
            "device_name": str(prop.name),
            "compute_capability": f"{prop.major}.{prop.minor}",
            "total_vram_mib": round(float(prop.total_memory) / float(1024**2), 2),
            "total_vram_gib": round(float(prop.total_memory) / float(1024**3), 3),
            "multi_processor_count": int(prop.multi_processor_count),
            "cudnn_version": int(torch.backends.cudnn.version() or 0),
            "cuda_runtime_version": str(torch.version.cuda or ""),
        }

    pkgs: dict[str, str] = {}
    for pkg in ("torch", "numpy", "scipy", "scikit-learn", "mne", "antropy", "PyYAML", "psutil"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkgs[pkg] = "not_installed"

    return {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": git_sha,
        "worktree_dirty": bool(git_status != ""),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_logical_cores": int(os.cpu_count() or 1),
        "cpu_physical_cores": int(psutil.cpu_count(logical=False) or 1),
        "host_ram_total_gib": round(float(vm.total) / float(1024**3), 3),
        "host_ram_available_gib": round(float(vm.available) / float(1024**3), 3),
        "ssd_total_gib": round(float(du.total) / float(1024**3), 3),
        "ssd_free_gib": round(float(du.free) / float(1024**3), 3),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_properties": cuda_props,
        "nvidia_smi_initial": _query_nvidia_smi_live(),
        "packages": pkgs,
    }


def _assert_no_windows_paths(obj: Any, path: str = "$") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_no_windows_paths(k, f"{path}.{k}")
            _assert_no_windows_paths(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_windows_paths(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        if WINDOWS_DRIVE_RE.search(obj):
            raise RuntimeError(f"Non-portable Windows path detected at {path}: {obj!r}")


def _load_model_cfg_for_spec(spec: BenchmarkSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    yaml_path = REPO_ROOT / spec.yaml_rel_path
    raw_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    model_cfg = dict(raw_cfg["model"])
    if spec.n_bands_override is not None:
        model_cfg["n_bands"] = int(spec.n_bands_override)
    return raw_cfg, model_cfg


def _make_autocast_and_scaler(
    device: torch.device,
    precision_mode: str,
) -> tuple[Any, torch.amp.GradScaler | None]:
    if precision_mode == "fp32":
        return nullcontext, None
    if precision_mode == "amp_fp16":
        if device.type != "cuda":
            raise ValueError("amp_fp16 benchmark requires a CUDA GPU device.")
        return (
            lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True),
            torch.amp.GradScaler("cuda", enabled=True),
        )
    raise ValueError(f"Unsupported precision_mode for Milestone 05-G: {precision_mode!r}")


def _shutdown_loader(loader: Any) -> None:
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()
        loader._iterator = None


def _run_step_microbenchmark(
    *,
    spec: BenchmarkSpec,
    raw_cfg: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
    train_dataset: EEGWindowDataset,
    fold: CanonicalSplitFold,
    seed: int,
    batch_size: int,
    precision_mode: str,
    device: torch.device,
    num_workers: int,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    seed_mgr = SeedManager(SeedConfig(master_seed=seed, split_seed=seed, train_seed=seed))
    tr_cfg = raw_cfg.get("training", {})

    sampler = EpochAwareDeterministicSampler(
        train_dataset.samples,
        batch_size=batch_size,
        seed_manager=seed_mgr,
        patient_id=fold.patient_id,
        fold_id=fold.fold_id,
        imbalance_policy="epoch_resampled_2to1",
        neg_to_pos_ratio=2.0,
        drop_last=False,
    )
    sampler.set_epoch(0, start_batch_offset=0)
    loader = create_eeg_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        seed_manager=seed_mgr,
        patient_id=fold.patient_id,
        fold_id=fold.fold_id,
        epoch=0,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        batch_sampler=sampler,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=False,
    )

    with seed_mgr.model_init_scope(patient_id=fold.patient_id, fold_id=fold.fold_id):
        model = build_model_from_config(model_cfg).to(device)
    torch.manual_seed(
        seed_mgr.seed_int63(
            RNGDomain.DROPOUT,
            patient_id=fold.patient_id,
            fold_id=fold.fold_id,
            component_id="torch_cpu",
        )
    )
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed_mgr.seed_int63(
                RNGDomain.DROPOUT,
                patient_id=fold.patient_id,
                fold_id=fold.fold_id,
                component_id="torch_cuda",
            )
        )
    model.train()
    criterion = build_loss_from_config(
        {
            "loss_name": "AsymmetricFocalHuberLoss",
            "delta": 0.5,
            "gamma": 1.5,
            "alpha_fn": 3.0,
            "alpha_fp": 1.0,
            "from_logits": True,
        }
    ).to(device)
    opt_name = str(tr_cfg.get("optimizer_name", "adam")).lower()
    betas_raw = tr_cfg.get("adam_betas", [0.9, 0.999])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    lr_init = float(tr_cfg.get("lr_init", 5e-4))
    lr_min = float(tr_cfg.get("lr_min", 1e-5))
    adam_eps = float(tr_cfg.get("adam_eps", 1e-7))
    weight_decay = float(tr_cfg.get("weight_decay", 0.0))
    opt_cls = torch.optim.AdamW if opt_name == "adamw" else torch.optim.Adam
    optimizer = opt_cls(
        model.parameters(),
        lr=lr_init,
        betas=betas,
        eps=adam_eps,
        weight_decay=weight_decay,
    )
    scheduler = CosineDecayLR(optimizer, decay_steps=max(1, len(sampler) * 20), lr_min=lr_min)
    autocast_factory, scaler = _make_autocast_and_scaler(device, precision_mode)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    _sync_device(device)

    dl_h2d_ms: list[float] = []
    fwd_ms: list[float] = []
    fwd_bwd_step_ms: list[float] = []
    peak_rss_mib = _host_rss_mib()
    all_losses_finite = True
    all_grads_finite = True
    amp_skipped_steps = 0
    smi_sample: dict[str, Any] = {}

    total_needed = int(warmup_steps) + int(measure_steps)
    step_idx = 0
    try:
        while step_idx < total_needed:
            it = iter(loader)
            t_fetch_start = time.perf_counter()
            while step_idx < total_needed:
                try:
                    batch = next(it)
                except StopIteration:
                    break
                x_temp = batch["inputs"]["temporal"].to(device, non_blocking=False)
                x_ent = batch["inputs"]["entropy"].to(device, non_blocking=False)
                y_true = batch["target"].to(device, non_blocking=False)
                _sync_device(device)
                t_after_h2d = time.perf_counter()

                optimizer.zero_grad(set_to_none=True)
                with autocast_factory():
                    out = model(x_temp, x_ent)
                    logits = out.logits.view(-1)
                _sync_device(device)
                t_after_fwd = time.perf_counter()

                loss = criterion(logits, y_true.view(-1))
                loss_val = float(loss.detach().cpu().item())
                if not math.isfinite(loss_val):
                    all_losses_finite = False

                if scaler is not None:
                    prev_scale = float(scaler.get_scale())
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if not math.isfinite(float(grad_norm.detach().cpu().item())):
                        amp_skipped_steps += 1
                    scaler.step(optimizer)
                    scaler.update()
                    if float(scaler.get_scale()) >= prev_scale:
                        scheduler.step()
                else:
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if not math.isfinite(float(grad_norm.detach().cpu().item())):
                        all_grads_finite = False
                    optimizer.step()
                    scheduler.step()

                if step_idx >= warmup_steps:
                    for p in model.parameters():
                        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                            all_grads_finite = False
                            break

                _sync_device(device)
                t_after_step = time.perf_counter()

                if step_idx >= warmup_steps:
                    dl_h2d_ms.append((t_after_h2d - t_fetch_start) * 1000.0)
                    fwd_ms.append((t_after_fwd - t_after_h2d) * 1000.0)
                    fwd_bwd_step_ms.append((t_after_step - t_after_h2d) * 1000.0)
                    peak_rss_mib = max(peak_rss_mib, _host_rss_mib())
                    if step_idx == warmup_steps + (measure_steps // 2):
                        smi_sample = _query_nvidia_smi_live()

                step_idx += 1
                t_fetch_start = time.perf_counter()
    finally:
        _shutdown_loader(loader)

    peak_vram_alloc_mib = (
        float(torch.cuda.max_memory_allocated(device)) / float(1024**2)
        if device.type == "cuda"
        else 0.0
    )
    peak_vram_res_mib = (
        float(torch.cuda.max_memory_reserved(device)) / float(1024**2)
        if device.type == "cuda"
        else 0.0
    )

    mean_dl = float(np.mean(dl_h2d_ms))
    mean_fwd = float(np.mean(fwd_ms))
    mean_fbs = float(np.mean(fwd_bwd_step_ms))
    mean_total = mean_dl + mean_fbs

    del model, optimizer, scheduler, criterion, loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "batch_size": int(batch_size),
        "precision_mode": precision_mode,
        "warmup_steps": int(warmup_steps),
        "measured_steps": len(fwd_bwd_step_ms),
        "dataloader_plus_h2d_ms_per_batch_mean": round(mean_dl, 4),
        "dataloader_plus_h2d_ms_per_batch_p95": round(float(np.percentile(dl_h2d_ms, 95)), 4),
        "forward_ms_per_batch_mean": round(mean_fwd, 4),
        "forward_ms_per_batch_p95": round(float(np.percentile(fwd_ms, 95)), 4),
        "forward_backward_step_ms_per_batch_mean": round(mean_fbs, 4),
        "forward_backward_step_ms_per_batch_p95": round(float(np.percentile(fwd_bwd_step_ms, 95)), 4),
        "step_total_ms_per_batch_mean": round(mean_total, 4),
        "step_effective_windows_per_s": round((float(batch_size) * 1000.0) / max(mean_total, 1e-6), 2),
        "all_losses_finite": bool(all_losses_finite),
        "all_grads_finite": bool(all_grads_finite),
        "amp_skipped_steps": int(amp_skipped_steps),
        "peak_host_ram_mib": round(peak_rss_mib, 2),
        "peak_gpu_vram_allocated_mib": round(peak_vram_alloc_mib, 2),
        "peak_gpu_vram_reserved_mib": round(peak_vram_res_mib, 2),
        "nvidia_smi_mid_run": smi_sample or _query_nvidia_smi_live(),
    }


def _measure_pure_val_pass(
    *,
    checkpoint_path: Path,
    model_cfg: Mapping[str, Any],
    val_dataset: EEGWindowDataset,
    fold: CanonicalSplitFold,
    seed: int,
    batch_size: int,
    precision_mode: str,
    device: torch.device,
    num_workers: int,
) -> dict[str, Any]:
    model = build_model_from_config(model_cfg).to(device)
    load_checkpoint_with_mode(
        checkpoint_path,
        mode=CheckpointMode.MODEL_LOAD,
        model=model,
        map_location=device,
        use_best_model_state=True,
    )
    model.eval()

    seed_mgr = SeedManager(SeedConfig(master_seed=seed, split_seed=seed, train_seed=seed))
    val_loader = create_eeg_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        seed_manager=seed_mgr,
        patient_id=fold.patient_id,
        fold_id=fold.fold_id,
        epoch=0,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=False,
    )
    autocast_factory, _ = _make_autocast_and_scaler(device, precision_mode)
    total_windows = 0
    _sync_device(device)
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            for batch in val_loader:
                x_temp = batch["inputs"]["temporal"].to(device, non_blocking=False)
                x_ent = batch["inputs"]["entropy"].to(device, non_blocking=False)
                with autocast_factory():
                    out = model(x_temp, x_ent)
                    _ = out.logits
                total_windows += int(x_temp.shape[0])
        _sync_device(device)
    finally:
        _shutdown_loader(val_loader)
    wall_s = max(1e-6, time.perf_counter() - t0)
    del model
    return {
        "inner_val_windows": int(total_windows),
        "inner_val_wall_s": round(wall_s, 4),
        "inner_val_throughput_windows_per_s": round(float(total_windows) / wall_s, 2),
    }


def _compare_two_checkpoints_bitwise(
    ckpt_a: Path,
    ckpt_b: Path,
    model_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    model_a = build_model_from_config(model_cfg)
    model_b = build_model_from_config(model_cfg)
    load_checkpoint_with_mode(
        ckpt_a,
        mode=CheckpointMode.MODEL_LOAD,
        model=model_a,
        map_location="cpu",
        use_best_model_state=True,
    )
    load_checkpoint_with_mode(
        ckpt_b,
        mode=CheckpointMode.MODEL_LOAD,
        model=model_b,
        map_location="cpu",
        use_best_model_state=True,
    )
    sd_a: Mapping[str, torch.Tensor] = model_a.state_dict()
    sd_b: Mapping[str, torch.Tensor] = model_b.state_dict()
    if set(sd_a.keys()) != set(sd_b.keys()):
        raise RuntimeError("State dict key mismatch between Run A and Run B.")

    max_abs_diff = 0.0
    all_bitwise_equal = True
    mismatched_tensors: list[str] = []
    for k in sorted(sd_a.keys()):
        ta = sd_a[k].detach().cpu()
        tb = sd_b[k].detach().cpu()
        if ta.dtype.is_floating_point:
            diff = float((ta.float() - tb.float()).abs().max().item()) if ta.numel() > 0 else 0.0
            max_abs_diff = max(max_abs_diff, diff)
        exact_bytes_match = (
            ta.contiguous().numpy().tobytes() == tb.contiguous().numpy().tobytes()
        )
        if not exact_bytes_match:
            all_bitwise_equal = False
            mismatched_tensors.append(k)

    return {
        "n_state_tensors_compared": len(sd_a),
        "max_abs_tensor_diff": float(max_abs_diff),
        "bitwise_identical_state_dict": bool(all_bitwise_equal),
        "mismatched_tensors": mismatched_tensors,
    }


def _run_1epoch_determinism_and_io_probe(
    *,
    spec: BenchmarkSpec,
    raw_cfg: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
    fold: CanonicalSplitFold,
    normalizer: RobustEntropyNormalizer,
    val_dataset: EEGWindowDataset,
    temporal_dir: Path,
    entropy_dir: Path,
    seed: int,
    precision_mode: str,
    device: torch.device,
    num_workers: int,
    work_root: Path,
    drive_backend: DriveApiV3Backend | None,
    durable_mirror_root: Path | None,
    run_streaming_and_drive_io: bool,
) -> dict[str, Any]:
    tr_cfg = raw_cfg.get("training", {})
    betas_raw = tr_cfg.get("adam_betas", [0.9, 0.999])
    eng_cfg = TrainingEngineConfig(
        experiment_id=f"p05g_bench_{spec.spec_id}_{precision_mode}",
        branch="branch_a",
        model_cfg=dict(model_cfg),
        epochs=1,
        batch_size=64,
        eval_batch_size=64,
        sph_mode="exclude",
        imbalance_policy="epoch_resampled_2to1",
        neg_to_pos_ratio=2.0,
        augmentation_version=spec.augmentation_version,
        augmentation_positive_only=True,
        optimizer_name=str(tr_cfg.get("optimizer_name", "adam")).lower(),
        lr_init=float(tr_cfg.get("lr_init", 5e-4)),
        lr_min=float(tr_cfg.get("lr_min", 1e-5)),
        adam_betas=(float(betas_raw[0]), float(betas_raw[1])),
        adam_eps=float(tr_cfg.get("adam_eps", 1e-7)),
        weight_decay=float(tr_cfg.get("weight_decay", 0.0)),
        clip_grad_norm=float(tr_cfg.get("clip_grad_norm", 1.0)),
        loss_name="AsymmetricFocalHuberLoss",
        early_stopping_monitor="inner_validation_loss",
        early_stopping_patience=8,
        precision_mode=precision_mode,
        num_workers=num_workers,
        prefetch_factor=2,
        persistent_workers=False,
        pin_memory=(device.type == "cuda"),
        non_blocking_h2d=False,
        temporal_array_name=spec.temporal_array_name,
        representation_mode=spec.representation_mode,
        branch_mode=BranchMode.BRANCH_A_OFFLINE.value,
        per_window_zscore_on_raw_256hz=True,
        on_the_fly_256hz_multiband=False,
        use_entropy=True,
    )

    dir_a = work_root / f"{spec.spec_id}_{precision_mode}_run_a"
    dir_b = work_root / f"{spec.spec_id}_{precision_mode}_run_b"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    seed_a = SeedManager(SeedConfig(master_seed=seed, split_seed=seed, train_seed=seed))
    engine_a = TrainingEngine(
        config=eng_cfg,
        fold=fold,
        temporal_layer_dir=temporal_dir,
        entropy_layer_dir=entropy_dir,
        output_dir=dir_a,
        seed_manager=seed_a,
        device=device,
        normalizer=normalizer,
    )
    sum_a = engine_a.run()
    peak_vram_epoch_mib = (
        round(float(torch.cuda.max_memory_allocated(device)) / float(1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )

    seed_b = SeedManager(SeedConfig(master_seed=seed, split_seed=seed, train_seed=seed))
    engine_b = TrainingEngine(
        config=eng_cfg,
        fold=fold,
        temporal_layer_dir=temporal_dir,
        entropy_layer_dir=entropy_dir,
        output_dir=dir_b,
        seed_manager=seed_b,
        device=device,
        normalizer=normalizer,
    )
    sum_b = engine_b.run()

    hist_a = sum_a["training_history"][0]
    hist_b = sum_b["training_history"][0]
    best_a = dir_a / "checkpoints" / "best_inner_val.pt"
    best_b = dir_b / "checkpoints" / "best_inner_val.pt"
    cmp_res = _compare_two_checkpoints_bitwise(best_a, best_b, model_cfg)

    val_perf = _measure_pure_val_pass(
        checkpoint_path=best_a,
        model_cfg=model_cfg,
        val_dataset=val_dataset,
        fold=fold,
        seed=seed,
        batch_size=64,
        precision_mode=precision_mode,
        device=device,
        num_workers=num_workers,
    )
    epoch_total_s = float(hist_a["elapsed_s"])
    train_only_est_s = max(1e-4, epoch_total_s - float(val_perf["inner_val_wall_s"]))
    train_samples = int(hist_a["train_samples"])

    train_loss_diff = abs(float(hist_a["train_loss"]) - float(hist_b["train_loss"]))
    val_loss_diff = abs(float(hist_a["inner_val_loss"]) - float(hist_b["inner_val_loss"]))
    if not math.isfinite(float(hist_a["train_loss"])) or not math.isfinite(float(hist_a["inner_val_loss"])):
        raise RuntimeError(f"Non-finite 1-epoch loss on {spec.spec_id} ({precision_mode}).")
    if not cmp_res["bitwise_identical_state_dict"] or train_loss_diff != 0.0 or val_loss_diff != 0.0:
        raise RuntimeError(
            f"Determinism check failed for {spec.spec_id} ({precision_mode}): "
            f"cmp={cmp_res}, train_loss_diff={train_loss_diff}, val_loss_diff={val_loss_diff}"
        )

    result: dict[str, Any] = {
        "precision_mode": precision_mode,
        "batch_size": 64,
        "train_sampled_windows": train_samples,
        "train_batches": int(hist_a["train_batches"]),
        "train_skipped_amp_steps": int(hist_a["train_skipped_amp_steps"]),
        "epoch_total_train_plus_val_wall_s": round(epoch_total_s, 4),
        "epoch_train_only_wall_s": round(train_only_est_s, 4),
        "train_throughput_windows_per_s": round(float(train_samples) / train_only_est_s, 2),
        "inner_val_windows": int(val_perf["inner_val_windows"]),
        "inner_val_wall_s": val_perf["inner_val_wall_s"],
        "inner_val_throughput_windows_per_s": val_perf["inner_val_throughput_windows_per_s"],
        "epoch_1_train_loss": round(float(hist_a["train_loss"]), 8),
        "epoch_1_inner_val_loss": round(float(hist_a["inner_val_loss"]), 8),
        "epoch_1_inner_val_roc_auc": (
            None if hist_a["inner_val_roc_auc"] is None else round(float(hist_a["inner_val_roc_auc"]), 6)
        ),
        "epoch_1_inner_val_ap": (
            None if hist_a["inner_val_ap"] is None else round(float(hist_a["inner_val_ap"]), 6)
        ),
        "peak_gpu_vram_allocated_mib": peak_vram_epoch_mib,
        "two_run_determinism": {
            **cmp_res,
            "train_loss_abs_diff": float(train_loss_diff),
            "inner_val_loss_abs_diff": float(val_loss_diff),
            "deterministic_verified": True,
        },
    }

    if run_streaming_and_drive_io:
        # 1. Measure real 23-column StreamingInferenceEngine throughput strictly on inner_validation
        pred_dir = work_root / f"{spec.spec_id}_{precision_mode}_stream_pred"
        stream_cfg = StreamingInferenceConfig(
            experiment_id=eng_cfg.experiment_id,
            branch="branch_a",
            model_cfg=dict(model_cfg),
            roles=("inner_validation",),
            batch_size=128,
            sph_mode="countdown",
            use_best_model_state=True,
            temporal_array_name=spec.temporal_array_name,
            representation_mode=spec.representation_mode,
            branch_mode=BranchMode.BRANCH_A_OFFLINE.value,
            seed=seed,
        )
        _sync_device(device)
        t_inf0 = time.perf_counter()
        inf_engine = StreamingInferenceEngine(
            config=stream_cfg,
            fold=fold,
            checkpoint_path=best_a,
            temporal_layer_dir=temporal_dir,
            entropy_layer_dir=entropy_dir,
            output_dir=pred_dir,
            device=device,
            expected_experiment_id=eng_cfg.experiment_id,
        )
        inf_summary = inf_engine.run(resume=False)
        _sync_device(device)
        inf_wall_s = max(1e-6, time.perf_counter() - t_inf0)

        bundle = PredictionBundleValidator.validate_directory(
            pred_dir,
            split_fold=fold,
            expected_roles=("inner_validation",),
            sph_mode="countdown",
            verify_checksums=True,
            strict=True,
        )
        assert_no_outer_test_leakage(bundle.rows, context=f"p05g_stream_bench_{spec.spec_id}")
        if len(bundle.role_rows("outer_test")) != 0 or len(bundle.role_rows("calibration")) != 0:
            raise DataLeakageError("Benchmark streaming inference leaked non-inner_validation rows!")
        n_stream_win = len(bundle.rows)
        result["streaming_inference_23col"] = {
            "roles_evaluated": ["inner_validation"],
            "outer_test_rows": 0,
            "calibration_rows": 0,
            "batch_size": 128,
            "total_windows": int(n_stream_win),
            "status": str(inf_summary.get("status", "COMPLETE")),
            "wall_s": round(inf_wall_s, 4),
            "throughput_windows_per_s": round(float(n_stream_win) / inf_wall_s, 2),
            "latency_ms_per_window": round((inf_wall_s * 1000.0) / max(1, n_stream_win), 4),
        }

        # 2. Measure two-phase verified checkpoint upload + read-back SHA-256 verification wall time
        ckpt_dir = dir_a / "checkpoints"
        best_manifest = ckpt_dir / "best_manifest.json"
        best_manifest_data = json.loads(best_manifest.read_text(encoding="utf-8"))
        active_best = ckpt_dir / str(best_manifest_data["active_best_file"])
        gen_ckpt = Path(str(sum_a["latest_checkpoint_path"]))
        gen_id = int(sum_a["latest_generation_id"])
        latest_manifest = ckpt_dir / "latest_manifest.json"

        if drive_backend is not None or durable_mirror_root is not None:
            mirror_dir = (
                None
                if durable_mirror_root is None
                else (durable_mirror_root / spec.spec_id)
            )
            remote_rel = f"experiments/branch_a/dev_screen_phase05/_gpu_benchmark_probe/{spec.spec_id}"
            sync_mgr = DurableCloudSyncManager(
                durable_sync_dir=mirror_dir,
                drive_backend=drive_backend,
                remote_rel_dir=remote_rel if drive_backend is not None else "",
                keep_remote_generations=2,
            )
            t_up0 = time.perf_counter()
            gen_ev = sync_mgr.sync_training_generation(
                checkpoint_path=gen_ckpt,
                sidecar_path=checkpoint_sha256_sidecar_path(gen_ckpt),
                latest_manifest_path=latest_manifest,
                generation_id=gen_id,
                kept_generation_ids=[gen_id],
            )
            best_ev = sync_mgr.sync_best_inner_val(
                best_checkpoint_path=best_a,
                best_sidecar_path=checkpoint_sha256_sidecar_path(best_a),
                best_manifest_path=best_manifest,
                active_best_path=active_best,
                active_best_sidecar_path=checkpoint_sha256_sidecar_path(active_best),
                kept_best_generation_ids=[1],
            )
            up_wall_s = time.perf_counter() - t_up0
            active_best_bytes = int(
                (best_ev.get("active_best_checkpoint") or {}).get("byte_size", 0)
            )
            best_alias_bytes = int(best_ev["checkpoint"]["byte_size"])
            gen_bytes = int(gen_ev["checkpoint"]["byte_size"])
            bytes_synced = gen_bytes + active_best_bytes + best_alias_bytes
            result["two_phase_durable_checkpoint_sync"] = {
                "backend_mode": sync_mgr.backend_mode,
                "logical_remote_dir": (
                    f"gdrive://EEG_Research/{remote_rel}"
                    if drive_backend is not None
                    else "filesystem_atomic_mirror"
                ),
                "two_phase_upload_and_sha256_verify_wall_s": round(up_wall_s, 4),
                "generation_ckpt_bytes": gen_bytes,
                "active_best_ckpt_bytes": active_best_bytes,
                "best_alias_ckpt_bytes": best_alias_bytes,
                "primary_payload_bytes_total": bytes_synced,
                "verified_sha256": True,
            }

    shutil.rmtree(dir_a, ignore_errors=True)
    shutil.rmtree(dir_b, ignore_errors=True)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 05 Milestone 05-G Reproducible GPU Benchmark Suite (Zero outer_test)"
    )
    p.add_argument("--cache-root", type=Path, required=True, help="Root of staged 4-layer cache.")
    p.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "phase05" / "p05_g_gpu_benchmarks.json",
        help="Destination JSON receipt path.",
    )
    p.add_argument("--fold", type=int, default=0, help="Development fold ID (default: 0).")
    p.add_argument("--seed", type=int, default=42, help="Master/train deterministic seed.")
    p.add_argument("--device", type=str, default="cuda:0", help="Target PyTorch device (default: cuda:0).")
    p.add_argument("--batch-sizes", type=str, default="32,64,128", help="Comma-separated batch sizes.")
    p.add_argument("--precisions", type=str, default="fp32,amp_fp16", help="Comma-separated precisions.")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader num_workers.")
    p.add_argument("--warmup-steps", type=int, default=4, help="Microbenchmark warmup steps per cell.")
    p.add_argument("--measure-steps", type=int, default=16, help="Microbenchmark measured steps per cell.")
    p.add_argument(
        "--ephemeral-drive-shm",
        type=Path,
        default=Path("/dev/shm/eeg_ephem_p05.b64"),
        help="Optional RAM-disk ephemeral Drive v3 OAuth payload path.",
    )
    p.add_argument(
        "--keep-ephemeral-shm",
        action="store_true",
        help="Keep ephemeral /dev/shm file intact for subsequent Milestone 05-F runner in same session.",
    )
    p.add_argument(
        "--enable-drive-probe",
        action="store_true",
        help="Measure real Google Drive v3 two-phase checkpoint upload + SHA-256 read-back wall time.",
    )
    p.add_argument(
        "--durable-mirror-dir",
        type=Path,
        default=None,
        help="Optional local durable mirror dir for two-phase sync benchmark when Drive probe is off.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    seed = int(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda:0) but torch.cuda.is_available() is False.")

    env_check = verify_prelaunch_env(
        expected_hash_seed=seed,
        require_cublas_workspace=(device.type == "cuda"),
    )
    if not env_check.ok:
        raise RuntimeError(f"Pre-launch determinism env verification failed: {env_check.issues}")

    rt_report = configure_deterministic_runtime(
        RuntimeConfig(master_seed=seed, split_seed=seed, train_seed=seed)
    )

    drive_backend: _EphemeralDriveBackend | None = None
    if args.enable_drive_probe:
        if not args.ephemeral_drive_shm.is_file():
            raise FileNotFoundError(
                f"--enable-drive-probe requested, but ephemeral payload missing: {args.ephemeral_drive_shm}"
            )
        b64_text = args.ephemeral_drive_shm.read_text(encoding="ascii").strip()
        if not args.keep_ephemeral_shm:
            args.ephemeral_drive_shm.unlink(missing_ok=True)
        drive_backend = _EphemeralDriveBackend(b64_text, project_root_name="EEG_Research")
        del b64_text

    batch_sizes = [int(x.strip()) for x in str(args.batch_sizes).split(",") if x.strip()]
    precisions = [x.strip() for x in str(args.precisions).split(",") if x.strip()]

    cache_root = args.cache_root.resolve()
    entropy_dir = cache_root / "branch_a" / "window_features" / "chb01"

    reader = CanonicalSplitReader(
        split_manifest_path=REPO_ROOT / "artifacts" / "phase01" / "chb01_split_manifest_A1.json",
        records_manifest_path=REPO_ROOT / "data_manifests" / "chb01_records.json",
        seizure_events_path=REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv",
    )
    fold = reader.load_fold(int(args.fold))

    # Strict zero-outer_test & zero-calibration split isolation proof
    fit_samples = fold.samples_for_role("fit_train", sph_mode="exclude")
    val_samples = fold.samples_for_role("inner_validation", sph_mode="exclude")
    val_stream_samples = fold.samples_for_role("inner_validation", sph_mode="countdown")
    outer_ids = {r.window_id for r in fold.samples_for_role("outer_test", sph_mode="countdown")}
    calib_ids = {r.window_id for r in fold.samples_for_role("calibration", sph_mode="countdown")}
    loaded_ids = {r.window_id for r in [*fit_samples, *val_samples, *val_stream_samples]}
    if (loaded_ids & outer_ids) or (loaded_ids & calib_ids):
        raise DataLeakageError("Benchmark loaded window IDs overlap outer_test or calibration!")

    normalizer = fit_fold_entropy_normalizer(fold, entropy_dir, sph_mode="exclude")
    env_header = _collect_environment_header(device, cache_root)
    hw_prov = HardwareProvenance.capture_current(device, precision_mode=precisions[0]).to_dict()

    spec_reports: list[dict[str, Any]] = []
    t_suite_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="p05g_bench_work_") as tmp_dir_str:
        work_root = Path(tmp_dir_str)
        mirror_root = (
            args.durable_mirror_dir.resolve()
            if args.durable_mirror_dir is not None
            else (work_root / "local_durable_mirror" if drive_backend is None else None)
        )

        for idx_s, spec in enumerate(CANONICAL_PHASE05_SPECS, start=1):
            print(
                f"[05-G {idx_s}/{len(CANONICAL_PHASE05_SPECS)}] Benchmarking {spec.spec_id} "
                f"({spec.representation_tag})...",
                flush=True,
            )
            t_spec0 = time.perf_counter()
            raw_cfg, model_cfg = _load_model_cfg_for_spec(spec)
            temporal_dir = cache_root / spec.temporal_layer_rel

            model_probe = build_model_from_config(model_cfg)
            arch_sum = model_probe.architecture_summary(
                time_steps=spec.seq_len,
                n_bands=int(model_cfg.get("n_bands", 1)),
                n_channels=int(model_cfg.get("n_channels", 22)),
                sfreq_hz=spec.temporal_sfreq_hz,
            )
            trainable_p = int(
                sum(p.numel() for p in model_probe.parameters() if p.requires_grad)
            )
            non_trainable_p = int(
                sum(p.numel() for p in model_probe.parameters() if not p.requires_grad)
            )
            buffer_elems = int(sum(b.numel() for b in model_probe.buffers()))
            if (
                spec.expected_trainable_params is not None
                and trainable_p != int(spec.expected_trainable_params)
            ):
                raise RuntimeError(
                    f"Parameter count mismatch on {spec.spec_id}: "
                    f"got {trainable_p}, expected {spec.expected_trainable_params}."
                )
            del model_probe

            seed_ds = SeedManager(SeedConfig(master_seed=seed, split_seed=seed, train_seed=seed))
            aug_fn = resolve_augmentation_fn(spec.augmentation_version)
            train_ds = EEGWindowDataset(
                samples=fit_samples,
                temporal_layer_dir=temporal_dir,
                branch_mode=BranchMode.BRANCH_A_OFFLINE,
                representation_mode=RepresentationMode(spec.representation_mode),
                temporal_array_name=spec.temporal_array_name,
                entropy_layer_dir=entropy_dir,
                entropy_normalizer=normalizer,
                augment_fn=aug_fn,
                augment_positive_only=True,
                seed_manager=seed_ds,
                fold_id=fold.fold_id,
                split_role="fit_train",
                per_window_zscore_on_raw_256hz=True,
                on_the_fly_256hz_multiband=False,
                use_entropy=True,
            )
            val_ds = EEGWindowDataset(
                samples=val_samples,
                temporal_layer_dir=temporal_dir,
                branch_mode=BranchMode.BRANCH_A_OFFLINE,
                representation_mode=RepresentationMode(spec.representation_mode),
                temporal_array_name=spec.temporal_array_name,
                entropy_layer_dir=entropy_dir,
                entropy_normalizer=normalizer,
                augment_fn=None,
                seed_manager=seed_ds,
                fold_id=fold.fold_id,
                split_role="inner_validation",
                per_window_zscore_on_raw_256hz=True,
                on_the_fly_256hz_multiband=False,
                use_entropy=True,
            )

            grid_results: list[dict[str, Any]] = []
            for prec in precisions:
                for bsz in batch_sizes:
                    cell = _run_step_microbenchmark(
                        spec=spec,
                        raw_cfg=raw_cfg,
                        model_cfg=model_cfg,
                        train_dataset=train_ds,
                        fold=fold,
                        seed=seed,
                        batch_size=bsz,
                        precision_mode=prec,
                        device=device,
                        num_workers=int(args.num_workers),
                        warmup_steps=int(args.warmup_steps),
                        measure_steps=int(args.measure_steps),
                    )
                    grid_results.append(cell)

            epoch_runs: dict[str, Any] = {}
            for idx_p, prec in enumerate(precisions):
                epoch_runs[prec] = _run_1epoch_determinism_and_io_probe(
                    spec=spec,
                    raw_cfg=raw_cfg,
                    model_cfg=model_cfg,
                    fold=fold,
                    normalizer=normalizer,
                    val_dataset=val_ds,
                    temporal_dir=temporal_dir,
                    entropy_dir=entropy_dir,
                    seed=seed,
                    precision_mode=prec,
                    device=device,
                    num_workers=int(args.num_workers),
                    work_root=work_root,
                    drive_backend=drive_backend,
                    durable_mirror_root=mirror_root,
                    # Run streaming inference + two-phase Drive upload once per spec on canonical precision
                    run_streaming_and_drive_io=(
                        prec == ("amp_fp16" if "amp_fp16" in precisions else precisions[0])
                    ),
                )

            train_ds.close()
            val_ds.close()

            primary_prec = "amp_fp16" if "amp_fp16" in epoch_runs else precisions[0]
            spec_reports.append(
                {
                    "spec_id": spec.spec_id,
                    "model_id": str(model_cfg["model_id"]),
                    "representation_tag": spec.representation_tag,
                    "representation_mode": spec.representation_mode,
                    "temporal_layer_rel": spec.temporal_layer_rel,
                    "temporal_array_name": spec.temporal_array_name,
                    "temporal_sfreq_hz": spec.temporal_sfreq_hz,
                    "seq_len": spec.seq_len,
                    "n_bands": int(model_cfg.get("n_bands", 1)),
                    "n_channels": int(model_cfg.get("n_channels", 22)),
                    "augmentation_version": spec.augmentation_version,
                    "trainable_params": trainable_p,
                    "non_trainable_params": non_trainable_p,
                    "total_buffer_elements": buffer_elems,
                    "architecture_summary": arch_sum,
                    "step_microbenchmark_grid": grid_results,
                    "one_epoch_and_determinism_by_precision": epoch_runs,
                    "streaming_inference_23col": epoch_runs[primary_prec].get(
                        "streaming_inference_23col"
                    ),
                    "two_phase_durable_checkpoint_sync": epoch_runs[primary_prec].get(
                        "two_phase_durable_checkpoint_sync"
                    ),
                    "spec_elapsed_wall_s": round(time.perf_counter() - t_spec0, 3),
                }
            )

    if drive_backend is not None:
        drive_backend.clear_ephemeral_secret()

    payload: dict[str, Any] = {
        "schema_version": "phase05_milestone_05g_gpu_benchmarks_v1.0",
        "milestone": "05-G",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_benchmark_wall_s": round(time.perf_counter() - t_suite_start, 3),
        "determinism_contract": {
            "seed": seed,
            "prelaunch_env": env_check.to_dict(),
            "runtime_report": rt_report.to_dict(),
            "hardware_provenance": hw_prov,
        },
        "zero_outer_test_isolation_proof": {
            "protocol_id": fold.protocol_id,
            "patient_id": fold.patient_id,
            "fold_id": fold.fold_id,
            "dataset_fingerprint": fold.dataset_fingerprint,
            "split_fingerprint": fold.split_fingerprint,
            "fit_train_windows_loaded": len(fit_samples),
            "inner_validation_exclude_windows_loaded": len(val_samples),
            "inner_validation_streaming_windows_loaded": len(val_stream_samples),
            "calibration_windows_loaded": 0,
            "outer_test_windows_loaded": 0,
            "outer_test_accessed": False,
        },
        "environment": env_header,
        "batch_sizes_swept": batch_sizes,
        "precisions_swept": precisions,
        "benchmarks": spec_reports,
    }

    assert_zero_secrets_in_payload(payload)
    _assert_no_windows_paths(payload)

    out_path = args.output_json.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tmp_out.open("wb") as fh:
        fh.write(encoded)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_out, out_path)

    print(
        json.dumps(
            {
                "status": "PHASE05_05G_BENCHMARKS_COMPLETE",
                "output_json": out_path.name,
                "sha256": hashlib.sha256(encoded).hexdigest(),
                "n_specs_benchmarked": len(spec_reports),
                "outer_test_accessed": False,
                "total_benchmark_wall_s": payload["total_benchmark_wall_s"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
