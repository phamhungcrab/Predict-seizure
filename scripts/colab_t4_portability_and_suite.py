#!/usr/bin/env python3
"""Reproducible Google Colab Tesla T4 GPU portability & CUDA determinism suite (Tests 10 & 11).

Supports both:
  1. Mounted Google Drive (`/content/drive/MyDrive/EEG_Research` via `--mounted-drive-root`), or
  2. Headless Drive v3 `drive.file` REST pull (reading and immediately unlinking an ephemeral
     RAM-disk `/dev/shm/eeg_ephem_pull.b64` header when orchestrated via `colab.exe`).

Reproduction CLI on a Colab Tesla T4 GPU VM:
  git clone --branch research/chb01 https://github.com/phamhungcrab/Predict-seizure.git /content/Predict-seizure
  pip install mne==1.13.2 antropy==0.2.3 PyYAML
  python /content/Predict-seizure/scripts/colab_t4_portability_and_suite.py \\
      --repo-root /content/Predict-seizure \\
      --mounted-drive-root /content/drive/MyDrive/EEG_Research \\
      --results-json /content/colab_phase02_results.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Read and immediately unlink ephemeral RAM-disk (/dev/shm) auth payload if staged by CLI orchestrator
_EPHEM_SHM = Path("/dev/shm/eeg_ephem_pull.b64")
if _EPHEM_SHM.is_file():
    _EPHEMERAL_B64 = _EPHEM_SHM.read_text(encoding="ascii").strip()
    _EPHEM_SHM.unlink(missing_ok=True)
else:
    _EPHEMERAL_B64 = os.environ.pop("EEG_EPHEMERAL_DRIVE_AUTH_B64", "")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class _InMemoryDrivePuller:
    """Minimal Drive v3 `drive.file` downloader using ephemeral in-memory headers only."""

    def __init__(
        self,
        b64_payload: str,
        drive_pull_root: Path,
        project_root_name: str = "EEG_Research",
    ) -> None:
        if not b64_payload:
            raise RuntimeError(
                "No `--mounted-drive-root` provided and no ephemeral Drive auth payload present in `/dev/shm`."
            )
        decoded = json.loads(base64.b64decode(b64_payload.encode("ascii")).decode("utf-8"))
        self._headers: dict[str, str] = {
            "Authorization": f"Bearer {decoded['access_token']}",
        }
        if decoded.get("quota_project"):
            self._headers["X-Goog-User-Project"] = str(decoded["quota_project"])
        self.project_root_name = project_root_name
        self.drive_pull_root = drive_pull_root
        self._folder_cache: dict[str, str] = {}

    def clear_secret(self) -> None:
        self._headers.clear()

    def _api_get_json(self, url: str) -> dict[str, Any]:
        req = urllib.request.Request(url, headers=dict(self._headers), method="GET")
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _find_child(self, parent_id: str, name: str, is_folder: bool) -> dict[str, Any]:
        escaped = name.replace("\\", "\\\\").replace("'", "\\'")
        mime_clause = (
            "mimeType = 'application/vnd.google-apps.folder'"
            if is_folder
            else "mimeType != 'application/vnd.google-apps.folder'"
        )
        q = f"'{parent_id}' in parents and name = '{escaped}' and {mime_clause} and trashed = false"
        params = urllib.parse.urlencode(
            {
                "q": q,
                "spaces": "drive",
                "fields": "files(id,name,size,md5Checksum,modifiedTime)",
                "orderBy": "modifiedTime desc",
                "pageSize": "10",
            }
        )
        data = self._api_get_json(f"https://www.googleapis.com/drive/v3/files?{params}")
        files = data.get("files", [])
        if not files:
            raise FileNotFoundError(f"Remote Drive entry not found: {name} (is_folder={is_folder})")
        return files[0]

    def _resolve_file_entry(self, relative_remote_path: str) -> dict[str, Any]:
        parts = [p for p in relative_remote_path.strip("/").split("/") if p]
        if "" not in self._folder_cache:
            root_entry = self._find_child("root", self.project_root_name, is_folder=True)
            self._folder_cache[""] = str(root_entry["id"])
        parent_id = self._folder_cache[""]
        cur_rel = ""
        for folder_part in parts[:-1]:
            cur_rel = f"{cur_rel}/{folder_part}" if cur_rel else folder_part
            if cur_rel not in self._folder_cache:
                f_entry = self._find_child(parent_id, folder_part, is_folder=True)
                self._folder_cache[cur_rel] = str(f_entry["id"])
            parent_id = self._folder_cache[cur_rel]
        return self._find_child(parent_id, parts[-1], is_folder=False)

    def pull(self, relative_remote_path: str, dest_path: Path) -> dict[str, Any]:
        entry = self._resolve_file_entry(relative_remote_path)
        file_id = str(entry["id"])
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}?alt=media"
        req = urllib.request.Request(url, headers=dict(self._headers), method="GET")
        h = hashlib.sha256()
        total_bytes = 0
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as resp, dest_path.open("wb") as out_fh:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out_fh.write(chunk)
                h.update(chunk)
                total_bytes += len(chunk)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        dt = max(1e-6, time.perf_counter() - t0)
        return {
            "logical_remote_uri": f"gdrive://{self.project_root_name}/{relative_remote_path.strip('/')}",
            "destination_relpath": dest_path.relative_to(self.drive_pull_root).as_posix(),
            "size_bytes": total_bytes,
            "remote_reported_size_bytes": int(entry.get("size", total_bytes)),
            "remote_md5": str(entry.get("md5Checksum", "")),
            "pulled_sha256": h.hexdigest(),
            "download_seconds": round(dt, 4),
            "download_mb_per_s": round((total_bytes / 1_000_000.0) / dt, 3),
        }


def _copy_from_mounted_drive(
    mounted_root: Path,
    relative_remote_path: str,
    dest_path: Path,
    drive_pull_root: Path,
) -> dict[str, Any]:
    src = mounted_root / relative_remote_path.strip("/")
    if not src.is_file():
        raise FileNotFoundError(f"Mounted Drive artifact missing: {src}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    shutil.copy2(src, dest_path)
    dt = max(1e-6, time.perf_counter() - t0)
    sha = _sha256_file(dest_path)
    sz = dest_path.stat().st_size
    return {
        "logical_remote_uri": f"gdrive://EEG_Research/{relative_remote_path.strip('/')}",
        "destination_relpath": dest_path.relative_to(drive_pull_root).as_posix(),
        "size_bytes": sz,
        "remote_reported_size_bytes": sz,
        "pulled_sha256": sha,
        "download_seconds": round(dt, 4),
        "download_mb_per_s": round((sz / 1_000_000.0) / dt, 3),
    }


def _probe_colab_gpu_environment(disk_probe_dir: Path) -> dict[str, Any]:
    import psutil
    import torch

    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    nvidia_smi_out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()

    vm = psutil.virtual_memory()
    du = shutil.disk_usage(disk_probe_dir)

    pkg_names = (
        "numpy",
        "scipy",
        "mne",
        "antropy",
        "numba",
        "llvmlite",
        "h5py",
        "pandas",
        "PyYAML",
        "psutil",
        "tqdm",
        "torch",
        "scikit-learn",
        "matplotlib",
        "nbclient",
        "nbformat",
        "jupyter-client",
        "ipykernel",
        "pytest",
    )
    versions: dict[str, str | None] = {}
    for pkg in pkg_names:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    gpu_props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {
        "os_platform": platform.platform(),
        "uname": subprocess.run(["uname", "-a"], capture_output=True, text=True, check=False).stdout.strip(),
        "python_version": sys.version.split()[0],
        "python_full": sys.version,
        "cpu_model": cpu_model,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_bytes": int(vm.total),
        "ram_total_gib": round(vm.total / (1024**3), 3),
        "ram_available_gib": round(vm.available / (1024**3), 3),
        "disk_total_gib": round(du.total / (1024**3), 3),
        "disk_free_gib": round(du.free / (1024**3), 3),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_vram_mib": round(gpu_props.total_memory / (1024**2), 2) if gpu_props is not None else None,
        "gpu_compute_capability": f"{gpu_props.major}.{gpu_props.minor}" if gpu_props is not None else None,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "nvidia_smi_summary": nvidia_smi_out,
        "tested_package_versions": versions,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible Colab Tesla T4 GPU portability & CUDA determinism suite (Tests 10 & 11)"
    )
    parser.add_argument(
        "--workspace-tar",
        type=Path,
        default=Path("/content/workspace_phase02.tar"),
        help="Optional staged workspace tar archive (extracted when --repo-root does not yet exist)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("/content/Predict-seizure"),
        help="Repository root on Colab VM (default: /content/Predict-seizure)",
    )
    parser.add_argument(
        "--mounted-drive-root",
        type=Path,
        default=None,
        help="Optional mounted Google Drive root (e.g. /content/drive/MyDrive/EEG_Research)",
    )
    parser.add_argument(
        "--drive-pull-root",
        type=Path,
        default=Path("/content/drive_pull"),
        help="Local Colab SSD staging root for pulled Drive artifacts",
    )
    parser.add_argument(
        "--fresh-cache-root",
        type=Path,
        default=Path("/content/colab_fresh_cache"),
        help="Fresh Colab cache directory for 1-EDF + resume preprocessing smoke test",
    )
    parser.add_argument(
        "--repro-out-dir",
        type=Path,
        default=Path("/content/t4_repro_runs"),
        help="Output directory for 2-subprocess CUDA determinism .npz checkpoints",
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        default=Path("/content/colab_phase02_results.json"),
        help="Output JSON path for combined Test 10 + Test 11 execution evidence",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    suite_t0 = time.perf_counter()
    suite_started_utc = datetime.now(timezone.utc).isoformat()

    repo_root = args.repo_root.resolve()
    if args.workspace_tar.is_file() and not (repo_root / "src" / "preprocessing" / "pipeline.py").is_file():
        repo_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.workspace_tar, mode="r") as tf:
            tf.extractall(repo_root)

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import numpy as np
    from src.data import read_records_json
    from src.data.schema import ChannelMappingSpec
    from src.preprocessing import (
        BranchAReferenceConfig,
        EntropyConfig,
        PreprocessingPipelineConfig,
        run_patient_preprocessing,
        verify_shard_integrity,
    )
    from src.preprocessing.drive_sync import assert_zero_secrets_in_payload
    from src.preprocessing.dsp_parity import compute_numerical_parity_metrics
    from src.training.datasets import load_shard_metadata

    env_info = _probe_colab_gpu_environment(repo_root.parent if repo_root.parent.is_dir() else repo_root)
    if not env_info["cuda_available"]:
        raise RuntimeError("Colab session did not bind a CUDA GPU!")

    drive_pull_root = args.drive_pull_root.resolve()
    fresh_cache_root = args.fresh_cache_root.resolve()
    repro_out_dir = args.repro_out_dir.resolve()

    test10_started_utc = datetime.now(timezone.utc).isoformat()
    t10_0 = time.perf_counter()
    if drive_pull_root.exists():
        shutil.rmtree(drive_pull_root)
    drive_pull_root.mkdir(parents=True, exist_ok=True)

    pull_plan = [
        (
            "cache/shared_raw/chb01/chb01_rec_003__raw_eeg_uv.npy",
            drive_pull_root / "cache/shared_raw/chb01/chb01_rec_003__raw_eeg_uv.npy",
        ),
        (
            "cache/shared_raw/chb01/chb01_rec_003.meta.json",
            drive_pull_root / "cache/shared_raw/chb01/chb01_rec_003.meta.json",
        ),
        (
            "cache/shared_raw/chb01/_shard_registry.json",
            drive_pull_root / "cache/shared_raw/chb01/_shard_registry.json",
        ),
        (
            "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/chb01_rec_003__X_multiband.npy",
            drive_pull_root
            / "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/chb01_rec_003__X_multiband.npy",
        ),
        (
            "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/chb01_rec_003__start_samples.npy",
            drive_pull_root
            / "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/chb01_rec_003__start_samples.npy",
        ),
        (
            "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/chb01_rec_003__end_samples.npy",
            drive_pull_root
            / "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/chb01_rec_003__end_samples.npy",
        ),
        (
            "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/chb01_rec_003.meta.json",
            drive_pull_root
            / "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/chb01_rec_003.meta.json",
        ),
        (
            "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/_shard_registry.json",
            drive_pull_root
            / "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01/_shard_registry.json",
        ),
        ("raw/RECORDS", drive_pull_root / "raw/RECORDS"),
        ("raw/RECORDS-WITH-SEIZURES", drive_pull_root / "raw/RECORDS-WITH-SEIZURES"),
        ("raw/chb01/chb01-summary.txt", drive_pull_root / "raw/chb01/chb01-summary.txt"),
        ("raw/chb01/chb01_27.edf", drive_pull_root / "raw/chb01/chb01_27.edf"),
    ]

    pulled_receipts: list[dict[str, Any]] = []
    l3_pulled_dir = drive_pull_root / "cache/branch_a/window_features/chb01"
    l3_pulled_dir.mkdir(parents=True, exist_ok=True)

    if args.mounted_drive_root is not None and args.mounted_drive_root.is_dir():
        for rem_rel, loc_dst in pull_plan:
            pulled_receipts.append(_copy_from_mounted_drive(args.mounted_drive_root, rem_rel, loc_dst, drive_pull_root))
        l3_mount_dir = args.mounted_drive_root / "cache/branch_a/window_features/chb01"
        for p in sorted(l3_mount_dir.iterdir()):
            if p.is_file():
                pulled_receipts.append(
                    _copy_from_mounted_drive(
                        args.mounted_drive_root,
                        f"cache/branch_a/window_features/chb01/{p.name}",
                        l3_pulled_dir / p.name,
                        drive_pull_root,
                    )
                )
    else:
        puller = _InMemoryDrivePuller(_EPHEMERAL_B64, drive_pull_root=drive_pull_root)
        try:
            tar_dst = drive_pull_root / "chb01_layer3_window_features_all.tar"
            pulled_receipts.append(puller.pull("cache/branch_a/chb01/chb01_layer3_window_features_all.tar", tar_dst))
            with tarfile.open(tar_dst, mode="r") as tf:
                tf.extractall(l3_pulled_dir)
            for rem_rel, loc_dst in pull_plan:
                pulled_receipts.append(puller.pull(rem_rel, loc_dst))
        finally:
            puller.clear_secret()
            globals()["_EPHEMERAL_B64"] = ""

    l1_pulled_dir = drive_pull_root / "cache/shared_raw/chb01"
    l4_pulled_dir = drive_pull_root / "cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01"

    local_index = json.loads(
        (repo_root / "artifacts" / "phase02" / "cache_artifact_index.json").read_text(encoding="utf-8")
    )
    l1_meta = load_shard_metadata(l1_pulled_dir, "chb01_rec_003")
    l3_meta = load_shard_metadata(l3_pulled_dir, "chb01_rec_003")
    l4_meta = load_shard_metadata(l4_pulled_dir, "chb01_rec_003")

    v_l1 = verify_shard_integrity(
        l1_pulled_dir, "chb01_rec_003", expected_fingerprint=l1_meta.fingerprint, verify_sha256=True, verify_finite=True
    )
    v_l3 = verify_shard_integrity(
        l3_pulled_dir, "chb01_rec_003", expected_fingerprint=l3_meta.fingerprint, verify_sha256=True, verify_finite=True
    )
    v_l4 = verify_shard_integrity(
        l4_pulled_dir, "chb01_rec_003", expected_fingerprint=l4_meta.fingerprint, verify_sha256=True, verify_finite=True
    )
    if not (v_l1.valid and v_l3.valid and v_l4.valid):
        raise RuntimeError(f"Shard integrity verification failed on Colab: L1={v_l1}, L3={v_l3}, L4={v_l4}")

    def _find_index_rec(layer_key: str, rec_id: str) -> dict[str, Any]:
        for entry in local_index["layers"][layer_key]:
            if entry["record_id"] == rec_id:
                return entry
        raise KeyError(f"{rec_id} not in local_index[{layer_key}]")

    idx_l1_003 = _find_index_rec("layer1_shared_raw", "chb01_rec_003")
    idx_l3_003 = _find_index_rec("layer3_window_features", "chb01_rec_003")
    idx_l4_003 = _find_index_rec("layer4_model_ready", "chb01_rec_003")

    sha_matches = {
        "L1_raw_eeg_uv_sha256_match": (
            _sha256_file(l1_pulled_dir / l1_meta.arrays["raw_eeg_uv"].filename)
            == idx_l1_003["arrays"]["raw_eeg_uv"]["sha256"]
        ),
        "L3_SE_sha256_match": (
            _sha256_file(l3_pulled_dir / l3_meta.arrays["SE"].filename)
            == idx_l3_003["arrays"]["SE"]["sha256"]
        ),
        "L3_SPE_sha256_match": (
            _sha256_file(l3_pulled_dir / l3_meta.arrays["SPE"].filename)
            == idx_l3_003["arrays"]["SPE"]["sha256"]
        ),
        "L3_PE_sha256_match": (
            _sha256_file(l3_pulled_dir / l3_meta.arrays["PE"].filename)
            == idx_l3_003["arrays"]["PE"]["sha256"]
        ),
        "L4_X_multiband_sha256_match": (
            _sha256_file(l4_pulled_dir / l4_meta.arrays["X_multiband"].filename)
            == idx_l4_003["arrays"]["X_multiband"]["sha256"]
        ),
    }
    if not all(sha_matches.values()):
        raise RuntimeError(f"Cross-platform Drive->Colab SHA-256 mismatch: {sha_matches}")

    ref_slices_path = repo_root / "windows_reference_slices.json"
    pulled_array_parity: dict[str, Any] = {}
    if ref_slices_path.is_file():
        ref_slices = json.loads(ref_slices_path.read_text(encoding="utf-8"))
        colab_l1_slice = np.array(
            np.load(l1_pulled_dir / l1_meta.arrays["raw_eeg_uv"].filename, mmap_mode="r")[:, :2560],
            dtype=np.float32,
            copy=True,
        )
        colab_l3_se = np.array(
            np.load(l3_pulled_dir / l3_meta.arrays["SE"].filename, mmap_mode="r"),
            dtype=np.float32,
            copy=True,
        )
        colab_l4_win0 = np.array(
            np.load(l4_pulled_dir / l4_meta.arrays["X_multiband"].filename, mmap_mode="r")[0],
            dtype=np.float32,
            copy=True,
        )
        pulled_array_parity = {
            "L1_chb01_rec_003_first_10s_22x2560": compute_numerical_parity_metrics(
                np.asarray(ref_slices["l1_rec003_first_2560"], dtype=np.float32),
                colab_l1_slice,
                atol=0.0,
                rtol=0.0,
            ),
            "L3_chb01_rec_003_full_SE_719x22": compute_numerical_parity_metrics(
                np.asarray(ref_slices["l3_rec003_se"], dtype=np.float32),
                colab_l3_se,
                atol=0.0,
                rtol=0.0,
            ),
            "L4_chb01_rec_003_win0_5x22x1280": compute_numerical_parity_metrics(
                np.asarray(ref_slices["l4_rec003_win0"], dtype=np.float32),
                colab_l4_win0,
                atol=0.0,
                rtol=0.0,
            ),
        }

    if fresh_cache_root.exists():
        shutil.rmtree(fresh_cache_root)
    all_records = read_records_json(repo_root / "data_manifests" / "chb01_records.json")
    rec27 = [r for r in all_records if r.filename == "chb01_27.edf"]
    channel_spec = ChannelMappingSpec.from_dict(
        json.loads((repo_root / "artifacts" / "phase01" / "chb01_channel_spec.json").read_text(encoding="utf-8"))
    )
    edf_map_27 = {"chb01_27.edf": drive_pull_root / "raw/chb01/chb01_27.edf"}

    p_cfg1 = PreprocessingPipelineConfig(
        patient_id="chb01",
        cache_root=fresh_cache_root,
        dsp=BranchAReferenceConfig(),
        entropy=EntropyConfig(),
        n_workers=2,
        materialize_layer4=True,
        layer4_ds_factor=2,
        layer4_axis_layout="bands_channels_time",
        resume=False,
        verify_cached_sha256=True,
    )
    p_run1 = run_patient_preprocessing(rec27, edf_map_27, channel_spec, p_cfg1, repo_root=repo_root)

    p_cfg2 = PreprocessingPipelineConfig(**{**p_cfg1.__dict__, "resume": True})
    p_run2 = run_patient_preprocessing(rec27, edf_map_27, channel_spec, p_cfg2, repo_root=repo_root)

    colab_27_l3_dir = fresh_cache_root / "branch_a" / "window_features" / "chb01"
    win_27_se = np.array(np.load(l3_pulled_dir / "chb01_rec_027__SE.npy", mmap_mode="r"), copy=True)
    win_27_spe = np.array(np.load(l3_pulled_dir / "chb01_rec_027__SPE.npy", mmap_mode="r"), copy=True)
    win_27_pe = np.array(np.load(l3_pulled_dir / "chb01_rec_027__PE.npy", mmap_mode="r"), copy=True)

    col_27_se = np.array(np.load(colab_27_l3_dir / "chb01_rec_027__SE.npy", mmap_mode="r"), copy=True)
    col_27_spe = np.array(np.load(colab_27_l3_dir / "chb01_rec_027__SPE.npy", mmap_mode="r"), copy=True)
    col_27_pe = np.array(np.load(colab_27_l3_dir / "chb01_rec_027__PE.npy", mmap_mode="r"), copy=True)

    cross_os_recompute_parity = {
        "SE_windows_vs_colab_linux": compute_numerical_parity_metrics(win_27_se, col_27_se, atol=1e-6, rtol=1e-6),
        "SPE_windows_vs_colab_linux": compute_numerical_parity_metrics(win_27_spe, col_27_spe, atol=1e-6, rtol=1e-6),
        "PE_windows_vs_colab_linux": compute_numerical_parity_metrics(win_27_pe, col_27_pe, atol=1e-6, rtol=1e-6),
    }

    test10_result = {
        "test_id": "Test_10_Colab_Data_Portability",
        "evidence_state": "COLAB_GPU_EXECUTED",
        "status": "PASS",
        "started_utc": test10_started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t10_0, 4),
        "drive_to_colab_pulled_files": pulled_receipts,
        "total_pulled_bytes": sum(int(x["size_bytes"]) for x in pulled_receipts),
        "shard_integrity_checks": {
            "L1_chb01_rec_003": {"valid": v_l1.valid, "state": v_l1.state.value, "fingerprint": l1_meta.fingerprint},
            "L3_chb01_rec_003": {"valid": v_l3.valid, "state": v_l3.state.value, "fingerprint": l3_meta.fingerprint},
            "L4_chb01_rec_003": {"valid": v_l4.valid, "state": v_l4.state.value, "fingerprint": l4_meta.fingerprint},
        },
        "exact_sha256_matches_vs_windows_index": sha_matches,
        "pulled_tensor_numerical_parity_vs_windows": pulled_array_parity,
        "colab_1edf_preprocessing_and_resume": {
            "record_id": p_run1.records[0].record_id,
            "filename": p_run1.records[0].filename,
            "n_windows": p_run1.records[0].n_windows,
            "pass1_wall_s": round(p_run1.total_wall_s, 4),
            "pass1_statuses": {
                "L1": p_run1.records[0].layer1_status,
                "L2": p_run1.records[0].layer2_status,
                "L3": p_run1.records[0].layer3_status,
                "L4": p_run1.records[0].layer4_status,
            },
            "pass2_resume_wall_s": round(p_run2.total_wall_s, 4),
            "pass2_resume_statuses": {
                "L1": p_run2.records[0].layer1_status,
                "L2": p_run2.records[0].layer2_status,
                "L3": p_run2.records[0].layer3_status,
                "L4": p_run2.records[0].layer4_status,
            },
            "entropy_failure_stats": p_run1.aggregate_entropy_stats,
            "cross_os_windows_py312_vs_colab_linux_py313_entropy_parity": cross_os_recompute_parity,
        },
    }

    test11_started_utc = datetime.now(timezone.utc).isoformat()
    t11_0 = time.perf_counter()
    if repro_out_dir.exists():
        shutil.rmtree(repro_out_dir)
    repro_out_dir.mkdir(parents=True, exist_ok=True)

    worker_script = (
        repo_root / "scripts" / "colab_t4_repro_worker.py"
        if (repo_root / "scripts" / "colab_t4_repro_worker.py").is_file()
        else repo_root / "colab_t4_repro_worker.py"
    )
    launcher_script = repo_root / "scripts" / "run_deterministic.py"
    pulled_cache_root = drive_pull_root / "cache"

    subproc_cmds: list[str] = []
    for run_id in (1, 2):
        cmd = [
            sys.executable,
            str(launcher_script),
            "--seed",
            "42",
            "--cublas-config",
            ":4096:8",
            "--",
            str(worker_script),
            "--run-id",
            str(run_id),
            "--cache-root",
            str(pulled_cache_root),
            "--out-dir",
            str(repro_out_dir),
            "--seed",
            "42",
        ]
        subproc_cmds.append(" ".join(cmd))
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Test 11 subprocess run_id={run_id} failed (exit={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    r1_npz = np.load(repro_out_dir / "t4_repro_run_1.npz")
    r2_npz = np.load(repro_out_dir / "t4_repro_run_2.npz")
    r1_meta = json.loads((repro_out_dir / "t4_repro_run_1_meta.json").read_text(encoding="utf-8"))
    r2_meta = json.loads((repro_out_dir / "t4_repro_run_2_meta.json").read_text(encoding="utf-8"))

    comparisons: dict[str, Any] = {}
    for key in (
        "initial_parameters",
        "loaded_eeg_batch",
        "forward_logits",
        "loss",
        "gradients",
        "post_step_parameters",
    ):
        comparisons[key] = compute_numerical_parity_metrics(r1_npz[key], r2_npz[key], atol=0.0, rtol=0.0)

    all_exact = all(bool(v["exact_equality"]) for v in comparisons.values())
    if not all_exact:
        raise RuntimeError(f"Test 11 CUDA determinism mismatch between Run 1 and Run 2: {comparisons}")

    test11_result = {
        "test_id": "Test_11_Colab_GPU_CUDA_Determinism_And_Synchronized_Timing",
        "evidence_state": "COLAB_GPU_EXECUTED",
        "status": "PASS",
        "started_utc": test11_started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t11_0, 4),
        "commands_executed": subproc_cmds,
        "working_directory": str(repo_root),
        "run1_pid": r1_meta["pid"],
        "run2_pid": r2_meta["pid"],
        "runtime_determinism_report": r1_meta["runtime_report"],
        "batch_details": {
            "patient_id": "chb01",
            "source_record_id": "chb01_rec_003",
            "source_edf": "chb01_03.edf",
            "fit_train_normalizer_record_count": r1_meta["fit_train_normalizer_record_count"],
            "fit_train_normalizer_sample_records": r1_meta["fit_train_normalizer_sample_records"],
            "batch_composition": r1_meta["batch_composition"],
            "temporal_shape": r1_meta["batch_temporal_shape"],
            "entropy_shape": r1_meta["batch_entropy_shape"],
            "model_parameter_count": r1_meta["model_parameter_count"],
            "run1_step1_loss": r1_meta["step1_loss"],
            "run2_step1_loss": r2_meta["step1_loss"],
        },
        "two_run_cuda_determinism_comparisons": comparisons,
        "all_six_checkpoints_bit_exact": all_exact,
        "cuda_exact_checkpoint_resume_verification": r1_meta["extra_benchmarks"][
            "cuda_exact_checkpoint_resume_verification"
        ],
        "synchronized_gpu_timings_ms": r1_meta["extra_benchmarks"]["synchronized_gpu_timings_ms"],
        "memory_footprint_mib": r1_meta["extra_benchmarks"]["memory_footprint_mib"],
        "cpu_vs_t4_gpu_batched_fft_5band_benchmark": r1_meta["extra_benchmarks"][
            "cpu_vs_t4_gpu_batched_fft_5band_benchmark"
        ],
        "scientific_scope_caveat": (
            "This 2-run independent subprocess CUDA determinism and checkpoint exact-resume smoke test "
            "verifies strict single-step operator, cuDNN/cuBLAS, RNG, DataLoader, and checkpoint "
            "reproducibility on Tesla T4 (`cuda:0`); it does NOT by itself prove full multi-epoch "
            "5-fold training convergence reproducibility across different GPU architectures or CUDA versions."
        ),
    }

    combined = {
        "schema_version": "1.0.0",
        "evidence_state": "COLAB_GPU_EXECUTED",
        "suite_started_utc": suite_started_utc,
        "suite_completed_utc": datetime.now(timezone.utc).isoformat(),
        "suite_total_wall_seconds": round(time.perf_counter() - suite_t0, 4),
        "colab_gpu_environment": env_info,
        "test_10_portability": test10_result,
        "test_11_cuda_reproducibility": test11_result,
    }
    assert_zero_secrets_in_payload(combined)
    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    args.results_json.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "COLAB_T4_SUITE_PASS",
                "gpu_name": env_info["gpu_name"],
                "test_10_status": test10_result["status"],
                "test_11_status": test11_result["status"],
                "all_six_checkpoints_bit_exact": all_exact,
                "suite_wall_s": combined["suite_total_wall_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    main()
