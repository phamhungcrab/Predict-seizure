#!/usr/bin/env python3
"""Live Google Colab GPU + Google Drive v3 verification suite for Phase 03.1 (Tests A, B, C, D).

Executes on a clean published GitHub commit checkout (`worktree_dirty == False`) on Colab GPU:
  - Test A: In-loop dual durable checkpoint sync (`filesystem_atomic_mirror+google_drive_api_v3_drive_file_scope`,
    `keep_remote_generations=2`, `--checkpoint-every-n-steps 16`), mid-epoch controlled process stop at
    `global_step=49`, live Drive v3 inventory audit (`>= 2` verified generations, manifests committed LAST),
    full local directory wipe (`shutil.rmtree`), fresh-process Google Drive restore into an empty directory,
    and bit-exact GPU resume (`max_abs_err == 0.0` across all 99 steps, weights, optimizer moments, and val losses).
  - Test B: Deadline-aware intra-loop runtime budget stop (`status="PARTIAL_BUDGET_STOP"`, `completed=False`,
    `can_reuse_completed_training_fold == False`) & resume to `COMPLETE` on GPU for both `TrainingEngine` and
    `StreamingInferenceEngine` (with in-loop Drive chunk sync, mid-run stop at 3 records, full local wipe,
    Drive chunk restore `reused_records=3, computed_records=20 -> 15,570 rows`, and `countdown -> plateau`
    9-axis SPH chunk invalidation `reused_records=0`).
  - Test C: Branch A Architecture 1 upstream-aligned `A0` reference config (`configs/phase03_cnn_bilstm_a0_reference.yaml`)
    fail-closed loading across all 7 `A0` folds (`0..6`) against `/content/cache_ssd`, 4-step GPU forward/backward/
    checkpoint pass, 2-record `A0` streaming inference pass, and 9-axis `A0 != A1` cross-protocol rejection.
  - Test D: Live Colab GPU `nbclient` execution of hardened `colab/03_train.ipynb` and `colab/04_inference.ipynb`,
    verifying `PARTIAL` verdict under tight `EEG_PHASE03_RUNTIME_BUDGET_MIN`, full local wipe, and `PASS` verdict
    upon durable resume.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

# Pure-stdlib pre-import commit pin verification when invoked standalone
_EARLY_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_EARLY_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_EARLY_REPO_ROOT))

# Read & immediately unlink ephemeral RAM-disk (/dev/shm) Drive OAuth payload if staged by orchestrator
_EPHEM_SHM = Path("/dev/shm/eeg_ephem_p03_1.b64")
if _EPHEM_SHM.is_file():
    _EPHEMERAL_B64 = _EPHEM_SHM.read_text(encoding="ascii").strip()
    _EPHEM_SHM.unlink(missing_ok=True)
else:
    _EPHEMERAL_B64 = ""

import numpy as np
import psutil
import torch
import yaml

from src.preprocessing.drive_sync import DriveApiV3Backend, assert_zero_secrets_in_payload
from src.preprocessing.dsp_parity import compute_numerical_parity_metrics
from src.repro.runtime import RuntimeConfig, configure_deterministic_runtime, verify_prelaunch_env
from src.repro.seed import SeedManager
from src.training.checkpoints import CheckpointMode, save_checkpoint_atomic, TrainingCheckpointContract
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.engine import TrainingEngine, TrainingEngineConfig
from src.training.identity import (
    ALL_IDENTITY_AXES,
    TRAINING_IDENTITY_AXES,
    ArtifactIdentityContract,
    ExperimentConfigResolver,
    can_reuse_completed_predictions,
    can_reuse_completed_training_fold,
)
from src.training.inference import StreamingInferenceConfig, StreamingInferenceEngine
from src.training.split_reader import CanonicalSplitReader

REPO_ROOT = _EARLY_REPO_ROOT


class _EphemeralColabDriveApiV3Backend(DriveApiV3Backend):
    """In-memory Google Drive v3 `drive.file` backend initialized from ephemeral RAM-only token."""

    def __init__(self, b64_payload: str, project_root_name: str = "EEG_Research") -> None:
        if not b64_payload:
            raise RuntimeError("Missing in-memory ephemeral Drive v3 authorization payload.")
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _flatten_state_dict_tensors(sd: dict[str, Any]) -> np.ndarray:
    parts: list[np.ndarray] = []
    for k in sorted(sd.keys()):
        v = sd[k]
        if isinstance(v, torch.Tensor) and (v.is_floating_point() or v.dtype in (torch.int64, torch.int32)):
            parts.append(v.detach().cpu().to(torch.float64).numpy().ravel())
        elif isinstance(v, dict):
            sub = _flatten_state_dict_tensors({f"{k}.{sk}": sv for sk, sv in v.items()})
            if sub.size > 0:
                parts.append(sub)
    return np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float64)


def _flatten_optimizer_moments(opt_sd: dict[str, Any]) -> np.ndarray:
    state = opt_sd.get("state", {})
    parts: list[np.ndarray] = []
    for pid in sorted(state.keys(), key=lambda x: int(x)):
        pstate = state[pid]
        for tk in ("exp_avg", "exp_avg_sq"):
            t = pstate.get(tk)
            if isinstance(t, torch.Tensor):
                parts.append(t.detach().cpu().to(torch.float64).numpy().ravel())
    return np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float64)


def _read_telemetry_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _purge_remote_drive_folder_files(drive_backend: DriveApiV3Backend, rel_dir: str) -> int:
    """Clean test-only scratch files inside a dedicated Phase 03.1 remote verification subfolder."""
    inv = drive_backend.list_folder_inventory(rel_dir)
    deleted = 0
    for meta in inv.values():
        fid = str(meta.get("id", ""))
        if fid:
            try:
                drive_backend._drive.files().delete(fileId=fid).execute()
                deleted += 1
            except Exception:
                pass
    return deleted


def _probe_colab_gpu_runtime() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    du = shutil.disk_usage("/content" if Path("/content").exists() else REPO_ROOT)
    dev_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    nvsmi = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    pkgs: dict[str, str | None] = {}
    for p in ("torch", "numpy", "scipy", "mne", "antropy", "numba", "h5py", "PyYAML", "psutil"):
        try:
            pkgs[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pkgs[p] = None
    return {
        "os_platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gib": round(vm.total / (1024**3), 3),
        "ram_available_gib": round(vm.available / (1024**3), 3),
        "content_ssd_free_gib": round(du.free / (1024**3), 3),
        "gpu_name": torch.cuda.get_device_name(dev_idx),
        "gpu_sm_arch": f"sm_{props.major}{props.minor}",
        "gpu_total_vram_mib": round(props.total_memory / (1024**2), 2),
        "torch_cuda_version": str(torch.version.cuda),
        "cudnn_version": torch.backends.cudnn.version(),
        "nvidia_smi": nvsmi,
        "package_versions": pkgs,
    }


def _stage_shards_to_local_ssd(
    *,
    cache_ssd_root: Path,
    drive_backend: DriveApiV3Backend,
    max_workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rel_layers = (
        "branch_a/window_features/chb01",
        "branch_a/model_ready/xds_128hz_bands_channels_time/chb01",
    )
    jobs: list[tuple[str, dict[str, Any], Path]] = []
    reused_files = 0
    total_bytes = 0

    for rel in rel_layers:
        inv = drive_backend.list_folder_inventory(f"cache/{rel}")
        if not inv:
            raise RuntimeError(f"Remote Drive folder empty: gdrive://EEG_Research/cache/{rel}")
        dst_dir = cache_ssd_root / rel
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fname, meta in sorted(inv.items()):
            dst_f = dst_dir / fname
            exp_sz = int(meta.get("size", -1))
            if dst_f.is_file() and exp_sz >= 0 and dst_f.stat().st_size == exp_sz:
                reused_files += 1
                total_bytes += exp_sz
            else:
                jobs.append((f"cache/{rel}/{fname}", meta, dst_f))

    def _dl_one(job: tuple[str, dict[str, Any], Path]) -> int:
        rel_p, meta, dst_f = job
        fid = str(meta["id"])
        exp_sz = int(meta.get("size", -1))
        # Use thread-local Drive client via DriveApiV3Backend._thread_drive()
        from googleapiclient.http import MediaIoBaseDownload

        svc = drive_backend._thread_drive()
        last_exc: Exception | None = None
        for attempt in range(1, 5):
            tmp_p = dst_f.with_name(f"{dst_f.name}.part.{os.getpid()}.{threading.get_ident()}")
            try:
                req = svc.files().get_media(fileId=fid)
                with tmp_p.open("wb") as fh:
                    dl = MediaIoBaseDownload(fh, req, chunksize=16 * 1024 * 1024)
                    done = False
                    while not done:
                        _, done = dl.next_chunk(num_retries=3)
                    fh.flush()
                    os.fsync(fh.fileno())
                sz = int(tmp_p.stat().st_size)
                if exp_sz >= 0 and sz != exp_sz:
                    raise IOError(f"Size mismatch for {dst_f.name}: {sz} != {exp_sz}")
                os.replace(tmp_p, dst_f)
                return sz
            except Exception as exc:
                tmp_p.unlink(missing_ok=True)
                last_exc = exc
                drive_backend._thread_local.drive = None
                if attempt < 4:
                    time.sleep(1.5 * attempt)
        raise RuntimeError(f"Failed downloading {rel_p}: {last_exc}")

    downloaded_files = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_dl_one, j) for j in jobs]
            for fut in as_completed(futs):
                total_bytes += fut.result()
                downloaded_files += 1

    wall_s = max(1e-6, time.perf_counter() - t0)
    return {
        "cache_ssd_root": str(cache_ssd_root),
        "downloaded_file_count": downloaded_files,
        "reused_local_file_count": reused_files,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 4),
        "staging_wall_seconds": round(wall_s, 4),
        "staging_throughput_mb_per_s": (
            round((total_bytes / 1e6) / wall_s, 3) if downloaded_files > 0 else None
        ),
    }


# ==============================================================================
# Child Subprocess Worker Mode (launched under scripts/run_deterministic.py)
# ==============================================================================
def _run_child_worker(args: argparse.Namespace) -> int:
    b64_in = sys.stdin.readline().strip() if args.stdin_drive_b64 else ""
    drive_v3 = _EphemeralColabDriveApiV3Backend(b64_in) if b64_in else None
    try:
        cfg = ExperimentConfigResolver.resolve_experiment_config(
            args.worker_config,
            overrides={
                "cache_root": str(args.cache_ssd_root),
                "epochs": args.worker_epochs,
                "batch_size": 64,
                "seed": 42,
                "keep_remote_generations": 2,
                "sync_every_n_epochs": 1,
                "sync_every_n_steps": args.worker_sync_every_n_steps,
                "max_runtime_seconds": args.worker_max_runtime_s,
                "deadline_safety_margin_s": args.worker_safety_margin_s,
                "inference_sph_mode": args.worker_sph_mode,
            },
            repo_root=REPO_ROOT,
            validate_manifests_on_disk=True,
        )
        env_check = verify_prelaunch_env(expected_hash_seed=42, require_cublas_workspace=True)
        if not env_check.ok:
            raise RuntimeError(f"Worker pre-launch env check failed: {env_check.issues}")
        configure_deterministic_runtime(
            RuntimeConfig(master_seed=42, split_seed=42, train_seed=42, cublas_workspace_config=":4096:8"),
            strict_env=True,
        )

        t_dir = args.cache_ssd_root / str(cfg["paths"]["temporal_layer_rel"])
        e_dir = args.cache_ssd_root / str(cfg["paths"]["entropy_layer_rel"])
        reader = CanonicalSplitReader(
            split_manifest_path=REPO_ROOT / str(cfg["paths"]["split_manifest"]),
            records_manifest_path=REPO_ROOT / str(cfg["paths"]["records_json"]),
            seizure_events_path=REPO_ROOT / str(cfg["paths"]["events_csv"]),
        )

        sync_mgr = DurableCloudSyncManager(
            durable_sync_dir=args.worker_durable_mirror_dir,
            drive_backend=drive_v3,
            remote_rel_dir=args.worker_remote_rel_dir,
            keep_remote_generations=2,
        )

        if args.worker_mode == "train_durable":
            fold = reader.load_fold(
                0,
                shard_dirs_to_verify=(t_dir, e_dir),
                roles_to_verify_on_disk=("fit_train", "inner_validation"),
            )
            tr_c = cfg["training"]
            ls_c = tr_c.get("loss", {})
            es_c = tr_c.get("early_stopping", {})
            dl_c = cfg["dataloader"]
            betas = tr_c.get("adam_betas", [0.9, 0.999])
            ecfg = TrainingEngineConfig(
                experiment_id=str(cfg["experiment_id"]),
                branch=str(cfg["branch"]),
                model_cfg=dict(cfg["model"]),
                epochs=int(tr_c["epochs"]),
                batch_size=int(tr_c["batch_size"]),
                eval_batch_size=int(tr_c.get("eval_batch_size", 64)),
                sph_mode=str(tr_c["sph_mode"]),
                imbalance_policy=str(tr_c["imbalance_policy"]),
                neg_to_pos_ratio=float(tr_c.get("neg_to_pos_ratio", 2.0)),
                augmentation_version=tr_c.get("augmentation_version"),
                augmentation_positive_only=bool(tr_c.get("augmentation_positive_only", True)),
                optimizer_name=str(tr_c.get("optimizer_name", "adam")),
                lr_init=float(tr_c.get("lr_init", 5e-4)),
                lr_min=float(tr_c.get("lr_min", 1e-5)),
                adam_betas=(float(betas[0]), float(betas[1])),
                adam_eps=float(tr_c.get("adam_eps", 1e-7)),
                weight_decay=float(tr_c.get("weight_decay", 0.0)),
                clip_grad_norm=float(tr_c.get("clip_grad_norm", 1.0)),
                loss_delta=float(ls_c.get("delta", 0.5)),
                loss_gamma=float(ls_c.get("gamma", 1.5)),
                loss_alpha_fn=float(ls_c.get("alpha_fn", 3.0)),
                loss_alpha_fp=float(ls_c.get("alpha_fp", 1.0)),
                early_stopping_patience=int(es_c.get("patience", 8)),
                early_stopping_min_delta=float(es_c.get("min_delta", 0.0)),
                precision_mode="fp32",
                num_workers=int(dl_c.get("num_workers", 2)),
                prefetch_factor=int(dl_c.get("prefetch_factor", 2)),
                persistent_workers=bool(dl_c.get("persistent_workers", True)),
                pin_memory=True,
                keep_generations=2,
                keep_remote_generations=2,
                checkpoint_every_n_steps=args.worker_ckpt_every_n_steps,
                sync_every_n_epochs=1,
                sync_every_n_steps=args.worker_sync_every_n_steps,
                max_runtime_seconds=args.worker_max_runtime_s,
                deadline_safety_margin_s=float(args.worker_safety_margin_s or 45.0),
            )
            eng = TrainingEngine(
                config=ecfg,
                fold=fold,
                temporal_layer_dir=t_dir,
                entropy_layer_dir=e_dir,
                output_dir=args.worker_output_dir,
                seed_manager=SeedManager.from_master_seed(42, split_seed=42, train_seed=42),
                device="cuda:0",
                durable_sync_manager=sync_mgr,
            )
            summ = eng.run(
                resume=bool(args.worker_resume),
                resume_mode=CheckpointMode.EXACT_DETERMINISTIC_RESUME.value,
                stop_after_global_step=args.worker_stop_after_step,
            )
            print(json.dumps(summ, sort_keys=True))
            return 0

        if args.worker_mode == "infer_durable":
            roles = ("inner_validation", "calibration", "outer_test")
            fold = reader.load_fold(0, shard_dirs_to_verify=(t_dir, e_dir), roles_to_verify_on_disk=roles)
            scfg = StreamingInferenceConfig(
                experiment_id=str(cfg["experiment_id"]),
                branch=str(cfg["branch"]),
                model_cfg=dict(cfg["model"]),
                roles=roles,
                batch_size=128,
                sph_mode=str(args.worker_sph_mode or "countdown"),
                seed=42,
                sync_every_n_records=1,
                max_runtime_seconds=args.worker_max_runtime_s,
                deadline_safety_margin_s=float(args.worker_safety_margin_s or 45.0),
            )
            seng = StreamingInferenceEngine(
                config=scfg,
                fold=fold,
                checkpoint_path=args.worker_checkpoint,
                temporal_layer_dir=t_dir,
                entropy_layer_dir=e_dir,
                output_dir=args.worker_output_dir,
                device="cuda:0",
                durable_sync_manager=sync_mgr,
            )
            res = seng.run(
                resume=bool(args.worker_resume),
                stop_after_records=args.worker_stop_after_records,
            )
            print(json.dumps(res, sort_keys=True))
            return 0

        raise ValueError(f"Unknown worker_mode: {args.worker_mode}")
    finally:
        if drive_v3 is not None:
            drive_v3.clear_ephemeral_secret()


# ==============================================================================
# Main Verification Suite (Tests A, B, C, D)
# ==============================================================================
def run_verification_suite(args: argparse.Namespace) -> dict[str, Any]:
    t_suite0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 03.1 verification suite requires a live CUDA GPU runtime!")

    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    if args.expected_commit_sha and head_sha != args.expected_commit_sha.strip():
        raise RuntimeError(f"HEAD SHA mismatch: {head_sha} != {args.expected_commit_sha}")
    if porcelain != "":
        raise RuntimeError(f"Dirty worktree prohibited on Colab GPU verification: {porcelain}")

    b64_secret = _EPHEMERAL_B64
    drive_v3 = _EphemeralColabDriveApiV3Backend(b64_secret)
    try:
        env_info = _probe_colab_gpu_runtime()
        print("[Phase 03.1 - Stage 1/5] Staging chb01 Layer-3 & Layer-4 shards to /content/cache_ssd...", flush=True)
        staging_receipt = _stage_shards_to_local_ssd(
            cache_ssd_root=args.cache_ssd_root,
            drive_backend=drive_v3,
            max_workers=8,
        )

        base_a1_yaml = REPO_ROOT / "configs" / "phase03_cnn_bilstm.yaml"
        base_a0_yaml = REPO_ROOT / "configs" / "phase03_cnn_bilstm_a0_reference.yaml"

        # ── TEST A: In-Loop Dual Durable Drive Sync + Mid-Train Exit + Full Wipe + Bit-Exact Resume ──
        print("[Phase 03.1 - Test A] Running 3-epoch (99 steps) uninterrupted GPU reference...", flush=True)
        ref_dir = args.work_dir / "testA_ref_uninterrupted"
        if ref_dir.exists():
            shutil.rmtree(ref_dir)
        cmd_ref = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(REPO_ROOT / "scripts" / "run_training.py"),
            "--config",
            str(base_a1_yaml),
            "--fold",
            "0",
            "--seed",
            "42",
            "--cache-root",
            str(args.cache_ssd_root),
            "--output-dir",
            str(ref_dir),
            "--epochs",
            "3",
            "--batch-size",
            "64",
        ]
        p_ref = subprocess.run(cmd_ref, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        if p_ref.returncode != 0:
            raise RuntimeError(f"Test A reference run failed:\n{p_ref.stdout}\n{p_ref.stderr}")
        sum_ref = json.loads((ref_dir / "training_summary.json").read_text(encoding="utf-8"))
        tel_ref = _read_telemetry_jsonl(ref_dir / "telemetry" / "step_telemetry.jsonl")

        remote_exp_base = "experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42"
        _purge_remote_drive_folder_files(drive_v3, f"{remote_exp_base}/checkpoints")
        _purge_remote_drive_folder_files(drive_v3, remote_exp_base)

        print("[Phase 03.1 - Test A] Running mid-epoch interrupted GPU run with live in-loop Drive v3 sync...", flush=True)
        part1_dir = args.work_dir / "testA_part1_local"
        local_mirror_dir = args.work_dir / "testA_local_durable_mirror"
        for d in (part1_dir, local_mirror_dir):
            if d.exists():
                shutil.rmtree(d)

        cmd_a1 = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(Path(__file__).resolve()),
            "--worker-mode",
            "train_durable",
            "--stdin-drive-b64",
            "--worker-config",
            str(base_a1_yaml),
            "--cache-ssd-root",
            str(args.cache_ssd_root),
            "--worker-output-dir",
            str(part1_dir),
            "--worker-durable-mirror-dir",
            str(local_mirror_dir),
            "--worker-remote-rel-dir",
            remote_exp_base,
            "--worker-epochs",
            "3",
            "--worker-ckpt-every-n-steps",
            "16",
            "--worker-sync-every-n-steps",
            "16",
            "--worker-stop-after-step",
            "49",
        ]
        p_a1 = subprocess.run(cmd_a1, cwd=REPO_ROOT, input=b64_secret + "\n", capture_output=True, text=True, check=False)
        if p_a1.returncode != 0:
            raise RuntimeError(f"Test A part 1 failed:\n{p_a1.stdout}\n{p_a1.stderr}")
        sum_a1 = json.loads((part1_dir / "training_summary.json").read_text(encoding="utf-8"))
        tel_a1_pre_wipe = _read_telemetry_jsonl(part1_dir / "telemetry" / "step_telemetry.jsonl")

        # Audit live Google Drive v3 inventory right after controlled termination!
        drive_ckpt_inv = drive_v3.list_folder_inventory(f"{remote_exp_base}/checkpoints")
        drive_root_inv = drive_v3.list_folder_inventory(remote_exp_base)
        remote_gens = sorted(k for k in drive_ckpt_inv.keys() if k.startswith("gen_") and k.endswith(".pt"))
        remote_sidecars = sorted(k for k in drive_ckpt_inv.keys() if k.endswith(".pt.sha256.json"))
        if len(remote_gens) < 2:
            raise RuntimeError(f"Expected >= 2 remote generations on Google Drive, got {remote_gens}")
        if "latest_manifest.json" not in drive_ckpt_inv or "best_manifest.json" not in drive_ckpt_inv:
            raise RuntimeError(f"Missing manifests on Google Drive: {sorted(drive_ckpt_inv.keys())}")
        if "training_summary.json" not in drive_root_inv:
            raise RuntimeError("Missing training_summary.json on Google Drive after mid-run stop")

        latest_gen_mtime = str(drive_ckpt_inv[remote_gens[-1]].get("modifiedTime", ""))
        latest_man_mtime = str(drive_ckpt_inv["latest_manifest.json"].get("modifiedTime", ""))
        manifest_committed_last = latest_man_mtime >= latest_gen_mtime

        # Verify remote latest_manifest.json by downloading from Drive
        tmp_man = args.work_dir / "_verify_drive_latest_manifest.json"
        dl_man_rec = drive_v3.download_and_verify_file(f"{remote_exp_base}/checkpoints/latest_manifest.json", tmp_man)
        remote_latest_man_data = json.loads(tmp_man.read_text(encoding="utf-8"))
        tmp_man.unlink(missing_ok=True)

        # FULL LOCAL WIPE: delete BOTH part1_dir AND local_mirror_dir so ZERO local files remain on /content!
        shutil.rmtree(part1_dir)
        shutil.rmtree(local_mirror_dir)
        if part1_dir.exists() or local_mirror_dir.exists():
            raise RuntimeError("Local wipe failed before Drive restore test!")

        print("[Phase 03.1 - Test A] Resuming in fresh empty local dir restoring strictly from Google Drive...", flush=True)
        restored_run_dir = args.work_dir / "testA_part2_drive_restored"
        if restored_run_dir.exists():
            shutil.rmtree(restored_run_dir)
        cmd_a2 = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(Path(__file__).resolve()),
            "--worker-mode",
            "train_durable",
            "--stdin-drive-b64",
            "--worker-config",
            str(base_a1_yaml),
            "--cache-ssd-root",
            str(args.cache_ssd_root),
            "--worker-output-dir",
            str(restored_run_dir),
            "--worker-remote-rel-dir",
            remote_exp_base,
            "--worker-epochs",
            "3",
            "--worker-resume",
        ]
        p_a2 = subprocess.run(cmd_a2, cwd=REPO_ROOT, input=b64_secret + "\n", capture_output=True, text=True, check=False)
        if p_a2.returncode != 0:
            raise RuntimeError(f"Test A part 2 Drive-restore resume failed:\n{p_a2.stdout}\n{p_a2.stderr}")
        sum_a2 = json.loads((restored_run_dir / "training_summary.json").read_text(encoding="utf-8"))
        tel_a2_post = _read_telemetry_jsonl(restored_run_dir / "telemetry" / "step_telemetry.jsonl")
        tel_a_combined = tel_a1_pre_wipe + tel_a2_post

        # Verify bit-exact parity vs uninterrupted 99-step reference!
        pt_ref_gen = torch.load(Path(sum_ref["latest_checkpoint_path"]), map_location="cpu", weights_only=True)
        pt_a2_gen = torch.load(Path(sum_a2["latest_checkpoint_path"]), map_location="cpu", weights_only=True)
        pt_ref_best = torch.load(ref_dir / "checkpoints" / "best_inner_val.pt", map_location="cpu", weights_only=True)
        pt_a2_best = torch.load(restored_run_dir / "checkpoints" / "best_inner_val.pt", map_location="cpu", weights_only=True)

        loss_parity_a = compute_numerical_parity_metrics(
            np.array([float(r["loss"]) for r in tel_ref], dtype=np.float64),
            np.array([float(r["loss"]) for r in tel_a_combined], dtype=np.float64),
        )
        weights_parity_a = compute_numerical_parity_metrics(
            _flatten_state_dict_tensors(pt_ref_gen["model_state_dict"]),
            _flatten_state_dict_tensors(pt_a2_gen["model_state_dict"]),
        )
        opt_parity_a = compute_numerical_parity_metrics(
            _flatten_optimizer_moments(pt_ref_gen["optimizer_state_dict"]),
            _flatten_optimizer_moments(pt_a2_gen["optimizer_state_dict"]),
        )
        best_parity_a = compute_numerical_parity_metrics(
            _flatten_state_dict_tensors(pt_ref_best["model_state_dict"]),
            _flatten_state_dict_tensors(pt_a2_best["model_state_dict"]),
        )
        val_parity_a = compute_numerical_parity_metrics(
            np.array([float(e["inner_val_loss"]) for e in sum_ref["training_history"]], dtype=np.float64),
            np.array([float(e["inner_val_loss"]) for e in sum_a2["training_history"]], dtype=np.float64),
        )
        if not (
            loss_parity_a["exact_equality"]
            and weights_parity_a["exact_equality"]
            and opt_parity_a["exact_equality"]
            and best_parity_a["exact_equality"]
            and val_parity_a["exact_equality"]
        ):
            raise RuntimeError("Test A Drive-restored GPU resume failed bit-exact parity!")

        test_a_receipt = {
            "status": "PASS",
            "interruption_class_tested": "controlled_process_stop_with_full_local_cache_wipe",
            "part1_stop_step": 49,
            "total_steps": int(sum_a2["global_step"]),
            "part1_durable_backend_mode": sum_a1["durable_sync_receipt"]["backend_mode"],
            "part1_in_loop_sync_events": sum_a1["durable_sync_receipt"]["n_sync_events"],
            "live_drive_inventory_at_interruption": {
                "logical_remote_dir": f"gdrive://EEG_Research/{remote_exp_base}/checkpoints",
                "remote_files": sorted(drive_ckpt_inv.keys()),
                "verified_remote_generations_count": len(remote_gens),
                "remote_generations": remote_gens,
                "remote_sidecars": remote_sidecars,
                "manifest_committed_last_verified": manifest_committed_last,
                "latest_manifest_sha256": dl_man_rec["sha256"],
                "latest_manifest_generation_ids": [
                    int(g["generation_id"]) for g in remote_latest_man_data.get("generations", [])
                ],
            },
            "local_directories_completely_wiped_before_resume": True,
            "part2_drive_only_restore_report": sum_a2["resume_report"],
            "part2_final_status": sum_a2["status"],
            "bit_exact_parity_vs_uninterrupted_gpu_run": {
                "all_99_step_losses": loss_parity_a,
                "final_model_parameters_and_bn_buffers": weights_parity_a,
                "final_optimizer_adam_moments": opt_parity_a,
                "best_inner_val_weights": best_parity_a,
                "all_epoch_inner_val_losses": val_parity_a,
            },
        }

        # ── TEST B: Deadline-Aware Intra-Loop Budget Stop & Resume + Drive Chunk Restore + SPH Invalidation ──
        print("[Phase 03.1 - Test B1] Running GPU training deadline-aware runtime budget stop & resume...", flush=True)
        b1_out = args.work_dir / "testB1_train_budget"
        b1_dur = args.work_dir / "testB1_durable_mirror"
        for d in (b1_out, b1_dur):
            if d.exists():
                shutil.rmtree(d)

        cmd_b1_stop = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(REPO_ROOT / "scripts" / "run_training.py"),
            "--config",
            str(base_a1_yaml),
            "--fold",
            "0",
            "--seed",
            "42",
            "--cache-root",
            str(args.cache_ssd_root),
            "--output-dir",
            str(b1_out),
            "--durable-sync-dir",
            str(b1_dur),
            "--epochs",
            "3",
            "--batch-size",
            "64",
            "--max-runtime-seconds",
            "10.0",
            "--deadline-safety-margin-s",
            "9.5",
        ]
        p_b1s = subprocess.run(cmd_b1_stop, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        if p_b1s.returncode != 0:
            raise RuntimeError(f"Test B1 budget stop failed:\n{p_b1s.stdout}\n{p_b1s.stderr}")
        sum_b1_partial = json.loads((b1_out / "training_summary.json").read_text(encoding="utf-8"))
        exp_train_identity = ArtifactIdentityContract.from_dict(sum_ref["artifact_identity"])
        reuse_on_partial, reuse_partial_info = can_reuse_completed_training_fold(b1_out, exp_train_identity)
        if not (
            sum_b1_partial["completed"] is False
            and sum_b1_partial["status"] == "PARTIAL_BUDGET_STOP"
            and sum_b1_partial["interruption_class"] == "runtime_budget_deadline"
            and reuse_on_partial is False
        ):
            raise RuntimeError(f"Unexpected Test B1 partial budget stop result: {sum_b1_partial}")

        cmd_b1_res = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(REPO_ROOT / "scripts" / "run_training.py"),
            "--config",
            str(base_a1_yaml),
            "--fold",
            "0",
            "--seed",
            "42",
            "--cache-root",
            str(args.cache_ssd_root),
            "--output-dir",
            str(b1_out),
            "--durable-sync-dir",
            str(b1_dur),
            "--epochs",
            "3",
            "--batch-size",
            "64",
            "--max-runtime-seconds",
            "600.0",
            "--deadline-safety-margin-s",
            "5.0",
            "--resume",
        ]
        p_b1r = subprocess.run(cmd_b1_res, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        if p_b1r.returncode != 0:
            raise RuntimeError(f"Test B1 budget resume failed:\n{p_b1r.stdout}\n{p_b1r.stderr}")
        sum_b1_done = json.loads((b1_out / "training_summary.json").read_text(encoding="utf-8"))
        reuse_after_done, _ = can_reuse_completed_training_fold(b1_out, exp_train_identity)
        if not (sum_b1_done["completed"] is True and sum_b1_done["status"] == "COMPLETE" and reuse_after_done is True):
            raise RuntimeError(f"Test B1 resume did not reach COMPLETE: {sum_b1_done}")

        print("[Phase 03.1 - Test B2] Running GPU streaming inference in-loop Drive chunk sync, wipe, restore & SPH invalidation...", flush=True)
        remote_pred_rel = f"{remote_exp_base}/predictions"
        _purge_remote_drive_folder_files(drive_v3, f"{remote_pred_rel}/chunks")
        _purge_remote_drive_folder_files(drive_v3, remote_pred_rel)

        # First verify deadline-aware runtime budget stop on StreamingInferenceEngine (`PARTIAL_BUDGET_STOP`)
        b2_budget_dir = args.work_dir / "testB2_infer_budget_stop"
        if b2_budget_dir.exists():
            shutil.rmtree(b2_budget_dir)
        best_ckpt_for_inf = ref_dir / "checkpoints" / "best_inner_val.pt"
        cmd_inf_budget = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(REPO_ROOT / "scripts" / "run_inference.py"),
            "--checkpoint",
            str(best_ckpt_for_inf),
            "--config",
            str(base_a1_yaml),
            "--fold",
            "0",
            "--cache-root",
            str(args.cache_ssd_root),
            "--output-dir",
            str(b2_budget_dir),
            "--max-runtime-seconds",
            "5.0",
            "--deadline-safety-margin-s",
            "4.9",
            "--strict-env",
        ]
        p_ib = subprocess.run(cmd_inf_budget, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        if p_ib.returncode != 0:
            raise RuntimeError(f"Test B2 inference budget stop failed:\n{p_ib.stdout}\n{p_ib.stderr}")
        inf_budget_out = json.loads(p_ib.stdout)
        if not (
            inf_budget_out["completed"] is False
            and inf_budget_out["status"] == "PARTIAL_BUDGET_STOP"
            and inf_budget_out["interruption_class"] == "runtime_budget_deadline"
            and not (b2_budget_dir / "predictions_manifest.sha256.json").exists()
        ):
            raise RuntimeError(f"Unexpected inference budget stop output: {inf_budget_out}")

        # Now run in-loop live Google Drive chunk sync, stop at 3 records, WIPE local dir, restore from Drive!
        b2_drive_part1 = args.work_dir / "testB2_infer_drive_part1"
        if b2_drive_part1.exists():
            shutil.rmtree(b2_drive_part1)
        cmd_inf_d1 = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(Path(__file__).resolve()),
            "--worker-mode",
            "infer_durable",
            "--stdin-drive-b64",
            "--worker-config",
            str(base_a1_yaml),
            "--cache-ssd-root",
            str(args.cache_ssd_root),
            "--worker-checkpoint",
            str(best_ckpt_for_inf),
            "--worker-output-dir",
            str(b2_drive_part1),
            "--worker-remote-rel-dir",
            remote_pred_rel,
            "--worker-sph-mode",
            "countdown",
            "--worker-stop-after-records",
            "3",
        ]
        p_id1 = subprocess.run(cmd_inf_d1, cwd=REPO_ROOT, input=b64_secret + "\n", capture_output=True, text=True, check=False)
        if p_id1.returncode != 0:
            raise RuntimeError(f"Test B2 part 1 Drive chunk sync failed:\n{p_id1.stdout}\n{p_id1.stderr}")
        inf_d1 = json.loads(p_id1.stdout)

        drive_chunks_inv = drive_v3.list_folder_inventory(f"{remote_pred_rel}/chunks")
        remote_chunk_jsonls = sorted(k for k in drive_chunks_inv.keys() if k.endswith(".jsonl"))
        remote_chunk_sidecars = sorted(k for k in drive_chunks_inv.keys() if k.endswith(".jsonl.sha256.json"))
        if len(remote_chunk_jsonls) != 3 or len(remote_chunk_sidecars) != 3:
            raise RuntimeError(f"Expected 3 synced chunks + 3 sidecars on Drive, got: {sorted(drive_chunks_inv.keys())}")

        # Wipe local inference output_dir completely!
        shutil.rmtree(b2_drive_part1)
        if b2_drive_part1.exists():
            raise RuntimeError("Failed wiping local inference dir")

        b2_drive_part2 = args.work_dir / "testB2_infer_drive_restored"
        if b2_drive_part2.exists():
            shutil.rmtree(b2_drive_part2)
        cmd_inf_d2 = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(Path(__file__).resolve()),
            "--worker-mode",
            "infer_durable",
            "--stdin-drive-b64",
            "--worker-config",
            str(base_a1_yaml),
            "--cache-ssd-root",
            str(args.cache_ssd_root),
            "--worker-checkpoint",
            str(best_ckpt_for_inf),
            "--worker-output-dir",
            str(b2_drive_part2),
            "--worker-remote-rel-dir",
            remote_pred_rel,
            "--worker-sph-mode",
            "countdown",
            "--worker-resume",
        ]
        p_id2 = subprocess.run(cmd_inf_d2, cwd=REPO_ROOT, input=b64_secret + "\n", capture_output=True, text=True, check=False)
        if p_id2.returncode != 0:
            raise RuntimeError(f"Test B2 part 2 Drive chunk restore failed:\n{p_id2.stdout}\n{p_id2.stderr}")
        inf_d2 = json.loads(p_id2.stdout)
        pred_man_countdown = json.loads((b2_drive_part2 / "predictions_manifest.sha256.json").read_text(encoding="utf-8"))
        if not (
            inf_d2["completed"] is True
            and inf_d2["status"] == "COMPLETE"
            and int(inf_d2["reused_records"]) == 3
            and int(inf_d2["computed_records"]) == 20
            and int(pred_man_countdown["n_rows_total"]) == 15570
        ):
            raise RuntimeError(f"Unexpected Test B2 Drive chunk restore result: {inf_d2}")

        drive_merged_pred_inv = drive_v3.list_folder_inventory(remote_pred_rel)
        for req_f in ("predictions.csv", "predictions.jsonl", "predictions.npz", "predictions_manifest.sha256.json"):
            if req_f not in drive_merged_pred_inv:
                raise RuntimeError(f"Missing merged prediction artifact {req_f} on Google Drive!")

        # SPH `countdown -> plateau` Invalidation Check (identical row count 15,570 -> MUST reject all 23 cached chunks!)
        cmd_inf_plateau = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(REPO_ROOT / "scripts" / "run_inference.py"),
            "--checkpoint",
            str(best_ckpt_for_inf),
            "--config",
            str(base_a1_yaml),
            "--fold",
            "0",
            "--cache-root",
            str(args.cache_ssd_root),
            "--output-dir",
            str(b2_drive_part2),
            "--sph-mode",
            "plateau",
            "--resume",
            "--skip-if-complete",
            "--strict-env",
        ]
        p_plat = subprocess.run(cmd_inf_plateau, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        if p_plat.returncode != 0:
            raise RuntimeError(f"Test B2 plateau SPH invalidation run failed:\n{p_plat.stdout}\n{p_plat.stderr}")
        inf_plateau = json.loads(p_plat.stdout)
        pred_man_plateau = json.loads((b2_drive_part2 / "predictions_manifest.sha256.json").read_text(encoding="utf-8"))
        if not (
            inf_plateau.get("reused_completed_predictions") is not True
            and int(inf_plateau["reused_records"]) == 0
            and int(inf_plateau["computed_records"]) == 23
            and int(pred_man_plateau["n_rows_total"]) == 15570
            and pred_man_plateau["artifact_identity"]["inference_policy_fingerprint"]
            != pred_man_countdown["artifact_identity"]["inference_policy_fingerprint"]
            and pred_man_plateau["artifact_identity"]["exact_window_ids_sha256"]
            != pred_man_countdown["artifact_identity"]["exact_window_ids_sha256"]
        ):
            raise RuntimeError(f"SPH countdown->plateau invalidation failed: {inf_plateau}")

        test_b_receipt = {
            "status": "PASS",
            "training_runtime_budget_stop_and_resume": {
                "partial_stop_status": sum_b1_partial["status"],
                "partial_stop_completed": sum_b1_partial["completed"],
                "partial_interruption_class": sum_b1_partial["interruption_class"],
                "partial_stop_global_step": sum_b1_partial["global_step"],
                "can_reuse_completed_fold_on_partial": reuse_on_partial,
                "partial_reuse_rejection_reason": reuse_partial_info.get("reason"),
                "resumed_final_status": sum_b1_done["status"],
                "resumed_completed": sum_b1_done["completed"],
                "can_reuse_completed_fold_after_resume": reuse_after_done,
            },
            "inference_budget_stop_drive_chunk_restore_and_sph_invalidation": {
                "budget_stop_status": inf_budget_out["status"],
                "budget_stop_interruption_class": inf_budget_out["interruption_class"],
                "budget_stop_computed_records": inf_budget_out["computed_records"],
                "drive_part1_synced_chunks_on_drive": remote_chunk_jsonls,
                "drive_part1_synced_sidecars_on_drive": remote_chunk_sidecars,
                "local_dir_wiped_before_resume": True,
                "drive_part2_reused_records": inf_d2["reused_records"],
                "drive_part2_computed_records": inf_d2["computed_records"],
                "drive_part2_total_records": inf_d2["total_records"],
                "drive_part2_total_23col_rows": pred_man_countdown["n_rows_total"],
                "drive_merged_files_verified": sorted(
                    k for k in drive_merged_pred_inv.keys() if k.startswith("predictions")
                ),
                "sph_countdown_to_plateau_invalidation": {
                    "countdown_rows": pred_man_countdown["n_rows_total"],
                    "plateau_rows": pred_man_plateau["n_rows_total"],
                    "reused_records_under_plateau": inf_plateau["reused_records"],
                    "recomputed_records_under_plateau": inf_plateau["computed_records"],
                    "inference_policy_fingerprint_changed": True,
                    "exact_window_targets_sha256_changed": True,
                },
            },
        }

        # ── TEST C: Branch A `A0` Reference Config Validation Across All 7 Folds on GPU ──
        print("[Phase 03.1 - Test C] Validating Branch A A0 7-fold reference config & cross-protocol guard on GPU...", flush=True)
        a0_cfg_raw = yaml.safe_load(base_a0_yaml.read_text(encoding="utf-8"))
        t_dir_chb01 = args.cache_ssd_root / str(a0_cfg_raw["paths"]["temporal_layer_rel"])
        e_dir_chb01 = args.cache_ssd_root / str(a0_cfg_raw["paths"]["entropy_layer_rel"])
        a0_reader = CanonicalSplitReader(
            split_manifest_path=REPO_ROOT / str(a0_cfg_raw["paths"]["split_manifest"]),
            records_manifest_path=REPO_ROOT / str(a0_cfg_raw["paths"]["records_json"]),
            seizure_events_path=REPO_ROOT / str(a0_cfg_raw["paths"]["events_csv"]),
        )
        a0_folds_summary: list[dict[str, Any]] = []
        for fid_a0 in range(7):
            f_a0 = a0_reader.load_fold(
                fid_a0,
                shard_dirs_to_verify=(t_dir_chb01, e_dir_chb01),
                roles_to_verify_on_disk=("fit_train", "inner_validation", "calibration", "outer_test"),
            )
            a0_folds_summary.append(
                {
                    "fold_id": fid_a0,
                    "protocol_id": f_a0.protocol_id,
                    "fit_train_records": len(f_a0.role_record_ids["fit_train"]),
                    "inner_val_records": len(f_a0.role_record_ids["inner_validation"]),
                    "calibration_records": len(f_a0.role_record_ids["calibration"]),
                    "outer_test_records": len(f_a0.role_record_ids["outer_test"]),
                }
            )

        a0_out_dir = args.work_dir / "testC_a0_fold0_gpu_smoke"
        a0_pred_dir = args.work_dir / "testC_a0_fold0_predictions"
        for d in (a0_out_dir, a0_pred_dir):
            if d.exists():
                shutil.rmtree(d)

        cmd_a0_tr = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(REPO_ROOT / "scripts" / "run_training.py"),
            "--config",
            str(base_a0_yaml),
            "--fold",
            "0",
            "--seed",
            "42",
            "--cache-root",
            str(args.cache_ssd_root),
            "--output-dir",
            str(a0_out_dir),
            "--stop-after-global-step",
            "4",
        ]
        p_a0_tr = subprocess.run(cmd_a0_tr, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        if p_a0_tr.returncode != 0:
            raise RuntimeError(f"Test C A0 4-step GPU training failed:\n{p_a0_tr.stdout}\n{p_a0_tr.stderr}")
        sum_a0 = json.loads((a0_out_dir / "training_summary.json").read_text(encoding="utf-8"))
        a0_identity = ArtifactIdentityContract.from_dict(sum_a0["artifact_identity"])

        # Save a best_inner_val-compatible weights checkpoint from gen_000001 for the 2-record A0 inference check
        gen1_a0_pt = Path(sum_a0["latest_checkpoint_path"])
        raw_gen1_a0 = torch.load(gen1_a0_pt, map_location="cpu", weights_only=True)
        a0_best_contract = TrainingCheckpointContract.from_payload(raw_gen1_a0)
        a0_best_contract.best_model_state = dict(a0_best_contract.model_state_dict)
        a0_best_pt = a0_out_dir / "checkpoints" / "a0_smoke_weights.pt"
        save_checkpoint_atomic(a0_best_contract, a0_best_pt)

        cmd_a0_inf = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_deterministic.py"),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(REPO_ROOT / "scripts" / "run_inference.py"),
            "--checkpoint",
            str(a0_best_pt),
            "--config",
            str(base_a0_yaml),
            "--fold",
            "0",
            "--cache-root",
            str(args.cache_ssd_root),
            "--output-dir",
            str(a0_pred_dir),
            "--stop-after-records",
            "2",
            "--strict-env",
        ]
        p_a0_inf = subprocess.run(cmd_a0_inf, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        if p_a0_inf.returncode != 0:
            raise RuntimeError(f"Test C A0 2-record GPU inference failed:\n{p_a0_inf.stdout}\n{p_a0_inf.stderr}")
        inf_a0 = json.loads(p_a0_inf.stdout)

        # Verify 9-axis cross-protocol rejection: A1 completed fold MUST be rejected under A0 expected identity!
        a1_reused_as_a0, a0_vs_a1_details = can_reuse_completed_training_fold(ref_dir, a0_identity)
        a0_vs_a1_diff_axes = sorted(exp_train_identity.diff(a0_identity, axes=TRAINING_IDENTITY_AXES).keys())
        if a1_reused_as_a0 is True or len(a0_vs_a1_diff_axes) == 0:
            raise RuntimeError(f"Cross-protocol A0 vs A1 rejection failed: {a0_vs_a1_details}")

        test_c_receipt = {
            "status": "PASS",
            "config_file": "configs/phase03_cnn_bilstm_a0_reference.yaml",
            "architecture_slot": a0_cfg_raw["architecture_slot"],
            "reference_framing": a0_cfg_raw["reference_framing"],
            "all_7_a0_folds_loaded_fail_closed": True,
            "a0_folds_summary": a0_folds_summary,
            "gpu_4step_training_smoke": {
                "global_step": sum_a0["global_step"],
                "protocol_id": sum_a0["protocol_id"],
                "augmentation_version": sum_a0["config"]["augmentation_version"],
                "imbalance_policy": sum_a0["config"]["imbalance_policy"],
                "sph_mode": sum_a0["config"]["sph_mode"],
                "final_param_l2_norm": sum_a0["final_param_l2_norm"],
            },
            "gpu_2record_streaming_inference_smoke": {
                "computed_records": inf_a0["computed_records"],
                "status": inf_a0["status"],
            },
            "a0_vs_a1_9axis_rejection_verified": {
                "a1_completed_fold_reused_under_a0": a1_reused_as_a0,
                "mismatched_axes": a0_vs_a1_diff_axes,
            },
        }

        # ── TEST D: Live GPU `nbclient` Execution of Hardened `03_train.ipynb` & `04_inference.ipynb` ──
        print("[Phase 03.1 - Test D] Running live Colab GPU nbclient PARTIAL -> wipe -> PASS drills on 03_train & 04_inference...", flush=True)
        import nbformat
        from nbclient import NotebookClient

        def _exec_nb_live(nb_rel: str, env_overrides: dict[str, str]) -> dict[str, Any]:
            backup = dict(os.environ)
            try:
                os.environ.update(env_overrides)
                nb = nbformat.read(REPO_ROOT / nb_rel, as_version=4)
                client = NotebookClient(
                    nb,
                    timeout=600,
                    kernel_name="python3",
                    resources={"metadata": {"path": str(REPO_ROOT / "colab")}},
                )
                t_n0 = time.perf_counter()
                client.execute()
                wall_n = round(time.perf_counter() - t_n0, 4)
                out_txt = "".join(
                    o.get("text", "") for o in nb.cells[-1].get("outputs", []) if o.get("output_type") == "stream"
                )
                parsed = json.loads(out_txt)
                return {"wall_seconds": wall_n, "n_cells": len(nb.cells), "report": parsed}
            finally:
                os.environ.clear()
                os.environ.update(backup)

        nb_run_dir = args.work_dir / "testD_nb03_runs"
        nb_pred_dir = args.work_dir / "testD_nb04_preds"
        nb_durable_dir = args.work_dir / "testD_nb_durable_mirror"
        for d in (nb_run_dir, nb_pred_dir, nb_durable_dir):
            if d.exists():
                shutil.rmtree(d)

        common_nb_env = {
            "PYTHONHASHSEED": "42",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "EEG_WORKSPACE_ROOT": str(REPO_ROOT),
            "PREDICT_SEIZURE_COMMIT_SHA": head_sha,
            "EEG_AUTO_MOUNT_DRIVE": "0",
            "EEG_CACHE_DIR": str(args.cache_ssd_root),
            "EEG_PHASE03_NB_EPOCHS": "2",
            "EEG_PHASE03_RUN_DIR": str(nb_run_dir),
            "EEG_PHASE03_PRED_DIR": str(nb_pred_dir),
            "EEG_PHASE03_DURABLE_SYNC_DIR": str(nb_durable_dir),
        }

        # 03_train.ipynb: tight budget -> PARTIAL -> wipe local nb_run_dir -> resume -> PASS
        nb03_partial = _exec_nb_live(
            "colab/03_train.ipynb",
            {**common_nb_env, "EEG_PHASE03_RUNTIME_BUDGET_MIN": "0.1", "EEG_PHASE03_DEADLINE_SAFETY_MARGIN_S": "300.0"},
        )
        if nb03_partial["report"]["execution_verdict"] != "PARTIAL":
            raise RuntimeError(f"Expected PARTIAL on tight budget 03_train.ipynb, got: {nb03_partial['report']}")
        shutil.rmtree(nb_run_dir)
        nb03_pass = _exec_nb_live(
            "colab/03_train.ipynb",
            {**common_nb_env, "EEG_PHASE03_RUNTIME_BUDGET_MIN": "60", "EEG_PHASE03_DEADLINE_SAFETY_MARGIN_S": "5.0"},
        )
        if nb03_pass["report"]["execution_verdict"] != "PASS":
            raise RuntimeError(f"Expected PASS on resumed 03_train.ipynb, got: {nb03_pass['report']}")

        # 04_inference.ipynb: tight budget -> PARTIAL -> wipe local nb_pred_dir -> resume -> PASS
        nb04_partial = _exec_nb_live(
            "colab/04_inference.ipynb",
            {**common_nb_env, "EEG_PHASE03_RUNTIME_BUDGET_MIN": "0.1", "EEG_PHASE03_DEADLINE_SAFETY_MARGIN_S": "300.0"},
        )
        if nb04_partial["report"]["execution_verdict"] != "PARTIAL":
            raise RuntimeError(f"Expected PARTIAL on tight budget 04_inference.ipynb, got: {nb04_partial['report']}")
        shutil.rmtree(nb_pred_dir)
        nb04_pass = _exec_nb_live(
            "colab/04_inference.ipynb",
            {**common_nb_env, "EEG_PHASE03_RUNTIME_BUDGET_MIN": "60", "EEG_PHASE03_DEADLINE_SAFETY_MARGIN_S": "5.0"},
        )
        if nb04_pass["report"]["execution_verdict"] != "PASS":
            raise RuntimeError(f"Expected PASS on resumed 04_inference.ipynb, got: {nb04_pass['report']}")

        test_d_receipt = {
            "status": "PASS",
            "nb03_train_tight_budget_partial": {
                "wall_seconds": nb03_partial["wall_seconds"],
                "execution_verdict": nb03_partial["report"]["execution_verdict"],
                "partial_folds": nb03_partial["report"]["partial_folds"],
                "completed_folds": nb03_partial["report"]["completed_folds"],
            },
            "nb03_train_post_wipe_durable_resume_pass": {
                "wall_seconds": nb03_pass["wall_seconds"],
                "execution_verdict": nb03_pass["report"]["execution_verdict"],
                "completed_folds": nb03_pass["report"]["completed_folds"],
                "partial_folds": nb03_pass["report"]["partial_folds"],
            },
            "nb04_inference_tight_budget_partial": {
                "wall_seconds": nb04_partial["wall_seconds"],
                "execution_verdict": nb04_partial["report"]["execution_verdict"],
                "partial_folds": nb04_partial["report"]["partial_folds"],
                "completed_folds": nb04_partial["report"]["completed_folds"],
            },
            "nb04_inference_post_wipe_durable_resume_pass": {
                "wall_seconds": nb04_pass["wall_seconds"],
                "execution_verdict": nb04_pass["report"]["execution_verdict"],
                "completed_folds": nb04_pass["report"]["completed_folds"],
                "n_rows_total": nb04_pass["report"]["fold_predictions"][0]["n_rows_total"],
            },
        }

        final_doc = {
            "schema_version": "1.0.0",
            "phase": "phase03_1_durable_cloud_identity_and_a0_verification",
            "evidence_state": "COLAB_GPU_EXECUTED",
            "status": "PASS",
            "source_commit": head_sha,
            "worktree_dirty": False,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "suite_wall_seconds": round(time.perf_counter() - t_suite0, 4),
            "colab_gpu_runtime": env_info,
            "local_ssd_shard_staging": staging_receipt,
            "test_a_in_loop_drive_checkpoint_sync_wipe_and_bit_exact_resume": test_a_receipt,
            "test_b_runtime_budget_stop_drive_chunk_restore_and_sph_invalidation": test_b_receipt,
            "test_c_branch_a_a0_7fold_reference_config_gpu_validation": test_c_receipt,
            "test_d_live_gpu_notebooks_partial_wipe_and_pass_execution": test_d_receipt,
        }
        assert_zero_secrets_in_payload(final_doc)
        args.artifact_out.parent.mkdir(parents=True, exist_ok=True)
        args.artifact_out.write_text(json.dumps(final_doc, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "phase03_1_colab_verification_status": "PASS",
                    "source_commit": head_sha,
                    "gpu_name": env_info["gpu_name"],
                    "test_a_bit_exact_drive_resume": True,
                    "test_b_budget_and_sph_invalidation": True,
                    "test_c_a0_7folds_verified": True,
                    "test_d_notebooks_partial_and_pass": True,
                },
                indent=2,
            ),
            flush=True,
        )
        return final_doc
    finally:
        drive_v3.clear_ephemeral_secret()
        globals()["_EPHEMERAL_B64"] = ""


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Execute Phase 03.1 live Google Colab GPU + Google Drive v3 verification suite"
    )
    p.add_argument("--expected-commit-sha", type=str, default="", help="Expected clean published git commit SHA")
    p.add_argument("--cache-ssd-root", type=Path, default=Path("/content/cache_ssd"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/phase03_1_work"))
    p.add_argument(
        "--artifact-out",
        type=Path,
        default=Path("/content/phase03_1_artifacts_out/p03_1_durable_cloud_and_a0_verification.json"),
    )

    # Internal child-subprocess worker options
    p.add_argument("--worker-mode", type=str, default="", choices=["", "train_durable", "infer_durable"])
    p.add_argument("--stdin-drive-b64", action="store_true")
    p.add_argument("--worker-config", type=Path, default=None)
    p.add_argument("--worker-output-dir", type=Path, default=None)
    p.add_argument("--worker-durable-mirror-dir", type=Path, default=None)
    p.add_argument("--worker-remote-rel-dir", type=str, default="")
    p.add_argument("--worker-epochs", type=int, default=3)
    p.add_argument("--worker-ckpt-every-n-steps", type=int, default=None)
    p.add_argument("--worker-sync-every-n-steps", type=int, default=None)
    p.add_argument("--worker-stop-after-step", type=int, default=None)
    p.add_argument("--worker-checkpoint", type=Path, default=None)
    p.add_argument("--worker-sph-mode", type=str, default="countdown")
    p.add_argument("--worker-stop-after-records", type=int, default=None)
    p.add_argument("--worker-max-runtime-s", type=float, default=None)
    p.add_argument("--worker-safety-margin-s", type=float, default=45.0)
    p.add_argument("--worker-resume", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.worker_mode:
        return _run_child_worker(args)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.cache_ssd_root.mkdir(parents=True, exist_ok=True)
    run_verification_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
