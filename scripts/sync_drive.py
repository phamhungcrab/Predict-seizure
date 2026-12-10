#!/usr/bin/env python3
"""CLI for Durable Google Drive Artifact Synchronization & SHA-256 Read-Back Verification (Task P02.11).

Supports:
  - `--init-hierarchy`: Idempotently create/verify `EEG_Research/` folder structure on Google Drive.
  - `--sync-manifests`: Upload & read-back-verify `data_manifests/*` and `artifacts/phase01/*` splits.
  - `--sync-phase02-cache`: Upload & read-back-verify Phase 02 Layer-3 window feature/entropy shards,
    cache indexes, and Layer-1 `shared_raw` multi-tens-of-MB EEG shards (measuring real upload/download
    MB/s throughput and verifying round-trip SHA-256 back on local disk).
  - `--pull-artifact <remote_rel> <local_dst>`: Pull and SHA-256-verify a Drive artifact onto fresh
    Colab `/content` or local disk (used by Test 10 Colab Data Portability).

Zero OAuth tokens, refresh tokens, client secrets, quota project IDs, or private Drive file IDs
are ever emitted to stdout or JSON evidence artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.drive_sync import (
    DriveApiV3Backend,
    MountedDriveBackend,
    assert_zero_secrets_in_payload,
    audit_remote_full_mirror_completeness,
    compute_file_hashes,
    sync_full_patient_mirror_parallel,
    sync_verified_bundle,
)


def _select_backend(
    project_root_name: str,
    mounted_root: Path | None,
) -> DriveApiV3Backend | MountedDriveBackend:
    if mounted_root is not None:
        return MountedDriveBackend(mount_project_root=mounted_root, project_root_name=project_root_name)
    return DriveApiV3Backend(project_root_name=project_root_name)


def _collect_manifest_mappings(repo_root: Path, patient_id: str) -> list[tuple[Path, str, Path | None]]:
    mappings: list[tuple[Path, str, Path | None]] = []
    manifests_dir = repo_root / "data_manifests"
    if manifests_dir.is_dir():
        for p in sorted(manifests_dir.glob(f"{patient_id}_*")):
            if p.is_file():
                mappings.append((p, f"manifests/{p.name}", None))
    p01_dir = repo_root / "artifacts" / "phase01"
    for name in (
        f"{patient_id}_channel_spec.json",
        f"{patient_id}_patient_timeline.json",
        f"{patient_id}_split_manifest_A0.json",
        f"{patient_id}_split_manifest_A1.json",
        f"{patient_id}_window_summary_A0_A1.json",
    ):
        cand = p01_dir / name
        if cand.is_file():
            mappings.append((cand, f"manifests/{cand.name}", None))
    return mappings


def _collect_raw_smoke_mappings(repo_root: Path, patient_id: str) -> list[tuple[Path, str, Path | None]]:
    """Collect official raw summary/records metadata + compact real EDF (`chb01_27.edf`, 7.07 MB) for Colab Test 10."""
    dataset_root = Path(os.environ.get("EEG_DATASET_PATH", str(repo_root / "EEG dataset")))
    mappings: list[tuple[Path, str, Path | None]] = []
    for meta_name in ("RECORDS", "RECORDS-WITH-SEIZURES", "SHA256SUMS.txt"):
        cand = dataset_root / meta_name
        if cand.is_file():
            mappings.append((cand, f"raw/{meta_name}", None))
    pat_dir = dataset_root / patient_id
    if pat_dir.is_dir():
        summary = pat_dir / f"{patient_id}-summary.txt"
        if summary.is_file():
            mappings.append((summary, f"raw/{patient_id}/{summary.name}", None))
        # Pick smallest real official EDF (e.g. chb01_27.edf, 600s, 7.07 MB) for fast Colab 1-EDF preprocessing smoke
        edfs = sorted(pat_dir.glob(f"{patient_id}_*.edf"), key=lambda p: p.stat().st_size)
        if edfs:
            smallest_edf = edfs[0]
            mappings.append((smallest_edf, f"raw/{patient_id}/{smallest_edf.name}", None))
    return mappings


def _build_deterministic_tar(source_dir: Path, tar_dest: Path) -> Path:
    """Create a deterministic POSIX tar archive (uid=0, gid=0, mtime=0, sorted paths) of a cache layer directory."""
    import tarfile

    tar_dest.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p
        for p in source_dir.rglob("*")
        if p.is_file() and ".tmp." not in p.name and not p.name.endswith(".part")
    )
    with tarfile.open(tar_dest, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for fpath in files:
            rel_arc = fpath.relative_to(source_dir).as_posix()
            ti = tarfile.TarInfo(name=rel_arc)
            ti.size = fpath.stat().st_size
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            ti.mode = 0o644
            with fpath.open("rb") as fh:
                tf.addfile(ti, fh)
    return tar_dest


def _collect_phase02_cache_mappings(
    cache_root: Path,
    repo_root: Path,
    patient_id: str,
    max_shared_raw_shards: int,
    roundtrip_verify_dir: Path,
    staging_dir: Path,
) -> list[tuple[Path, str, Path | None]]:
    """Collect full 42-record Layer-3 entropy bundle + key unpacked Layer-3 shards + Phase 02 JSON indexes
    + `max_shared_raw_shards` multi-80-MB Layer-1 `shared_raw` shards + seizure-bearing Layer-4 `model_ready`
    multiband shard (`chb01_rec_003`) with physical local round-trip download verification."""
    mappings: list[tuple[Path, str, Path | None]] = []

    # 1. Phase 02 cache summary/index JSON manifests
    p02_art = repo_root / "artifacts" / "phase02"
    for name in ("full_chb01_preprocessing_summary.json", "cache_artifact_index.json"):
        cand = p02_art / name
        if cand.is_file():
            mappings.append((cand, f"manifests/{cand.name}", None))

    key_record_ids = (
        f"{patient_id}_rec_001",
        f"{patient_id}_rec_003",
        f"{patient_id}_rec_021",
        f"{patient_id}_rec_027",
    )

    # 2. Full 42-record Layer-3 window feature / entropy archive + unpacked key record shards
    l3_candidates = [
        cache_root / "branch_a" / "window_features" / patient_id,
        cache_root / "branch_a" / patient_id / "window_features",
    ]
    for l3_dir in l3_candidates:
        if l3_dir.is_dir():
            all_l3_files = sorted(
                p
                for p in l3_dir.rglob("*")
                if p.is_file() and ".tmp." not in p.name and not p.name.endswith(".part")
            )
            if all_l3_files:
                l3_tar = _build_deterministic_tar(
                    l3_dir,
                    staging_dir / f"{patient_id}_layer3_window_features_all.tar",
                )
                mappings.append(
                    (
                        l3_tar,
                        f"cache/branch_a/{patient_id}/{l3_tar.name}",
                        roundtrip_verify_dir / "layer3" / l3_tar.name,
                    )
                )
            for p in all_l3_files:
                if p.name == "_shard_registry.json" or any(p.name.startswith(rid) for rid in key_record_ids):
                    rel_sub = p.relative_to(l3_dir).as_posix()
                    rb_dst = (
                        roundtrip_verify_dir / "layer3" / p.name
                        if p.name == f"{patient_id}_rec_003__SE.npy"
                        else None
                    )
                    mappings.append((p, f"cache/branch_a/{patient_id}/window_features/{rel_sub}", rb_dst))
            break

    # 3. Layer-1 `shared_raw/<patient>/*` continuous 256 Hz 22-ch float32 shards (~81.1 MB per 1h EDF)
    l1_dir = cache_root / "shared_raw" / patient_id
    if l1_dir.is_dir():
        data_files = sorted(
            p
            for p in l1_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".npy", ".h5", ".hdf5"}
            and ".tmp." not in p.name
        )
        if max_shared_raw_shards <= 0:
            selected = list(data_files)
        else:
            preferred = [
                p for p in data_files if any(p.name.startswith(rid) for rid in key_record_ids[:3])
            ]
            selected = preferred[:max_shared_raw_shards]
            for p in data_files:
                if len(selected) >= max_shared_raw_shards:
                    break
                if p not in selected:
                    selected.append(p)

        for idx, p in enumerate(selected):
            rec_prefix = p.name.split("__")[0]
            rb_dst = (
                roundtrip_verify_dir / "shared_raw" / p.name
                if (f"{patient_id}_rec_003" in p.name or idx == 0)
                else None
            )
            mappings.append((p, f"cache/shared_raw/{patient_id}/{p.name}", rb_dst))
            for sidecar in sorted(l1_dir.glob(f"{rec_prefix}*.json")):
                if sidecar.is_file() and ".tmp." not in sidecar.name and not any(sidecar == m[0] for m in mappings):
                    mappings.append((sidecar, f"cache/shared_raw/{patient_id}/{sidecar.name}", None))
        reg = l1_dir / "_shard_registry.json"
        if reg.is_file() and not any(reg == m[0] for m in mappings):
            mappings.append((reg, f"cache/shared_raw/{patient_id}/{reg.name}", None))

    # 4. Seizure-bearing Layer-4 `model_ready` multiband shard (`chb01_rec_003`) for Colab T4 GPU Test 10 & Test 11
    l4_dir = cache_root / "branch_a" / "model_ready" / "xds_128hz_bands_channels_time" / patient_id
    if l4_dir.is_dir():
        target_rid = f"{patient_id}_rec_003"
        l4_files = sorted(
            p
            for p in l4_dir.iterdir()
            if p.is_file()
            and ".tmp." not in p.name
            and (p.name.startswith(target_rid) or p.name == "_shard_registry.json")
        )
        if not any(p.name.startswith(target_rid) for p in l4_files):
            # Fallback to first available Layer-4 shard if rec_003 is absent
            first_npy = sorted(p for p in l4_dir.glob("*__X_multiband.npy") if ".tmp." not in p.name)
            if first_npy:
                fb_rid = first_npy[0].name.split("__")[0]
                l4_files = sorted(
                    p
                    for p in l4_dir.iterdir()
                    if p.is_file()
                    and ".tmp." not in p.name
                    and (p.name.startswith(fb_rid) or p.name == "_shard_registry.json")
                )
        for p in l4_files:
            mappings.append(
                (p, f"cache/branch_a/{patient_id}/model_ready/xds_128hz_bands_channels_time/{p.name}", None)
            )

    return mappings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Durable Google Drive Sync & Cryptographic Read-Back CLI")
    parser.add_argument("--patient-id", type=str, default="chb01", help="Patient identifier (default: chb01)")
    parser.add_argument("--project-root-name", type=str, default="EEG_Research", help="Google Drive root folder name")
    parser.add_argument(
        "--mounted-drive-root",
        type=Path,
        default=None,
        help="Optional mounted Drive project path (e.g. /content/drive/MyDrive/EEG_Research)",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path(os.environ.get("EEG_CACHE_DIR", str(REPO_ROOT / "cache"))),
        help="Local cache root directory",
    )
    parser.add_argument("--init-hierarchy", action="store_true", help="Create/verify EEG_Research/ Drive directories")
    parser.add_argument("--sync-manifests", action="store_true", help="Upload & verify dataset/split manifests")
    parser.add_argument(
        "--sync-raw-smoke-edf",
        action="store_true",
        help="Upload & read-back-verify raw summary + compact real EDF (chb01_27.edf, 7.07 MB) to EEG_Research/raw/",
    )
    parser.add_argument("--sync-phase02-cache", action="store_true", help="Upload & verify Phase 02 Layer-1/3 shards")
    parser.add_argument(
        "--max-shared-raw-shards",
        type=int,
        default=3,
        help="Number of ~81 MB Layer-1 shared_raw shards to sync & read-back verify (0 = all 42 shards)",
    )
    parser.add_argument(
        "--force-reupload",
        action="store_true",
        help="Force fresh upload instead of reusing already-verified remote files (measures live upload MB/s)",
    )
    parser.add_argument(
        "--pull-artifact",
        nargs=2,
        metavar=("REMOTE_RELPATH", "LOCAL_DEST"),
        help="Download `EEG_Research/<REMOTE_RELPATH>` to `<LOCAL_DEST>` and verify SHA-256",
    )
    parser.add_argument("--expected-sha256", type=str, default=None, help="Expected SHA-256 for --pull-artifact")
    parser.add_argument(
        "--sync-full-mirror",
        action="store_true",
        help="Upload & verify FULL 42-EDF raw dataset (~1.72 GB) + ALL 4 cache layers (~23.01 GB = 168 shards) to Google Drive",
    )
    parser.add_argument(
        "--audit-remote-mirror",
        action="store_true",
        help="Independently query Google Drive v3 to verify 42/42 raw EDFs + 168/168 4-layer shards completeness",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Parallel resumable upload threads for --sync-full-mirror (default: 6)",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(os.environ.get("EEG_DATASET_PATH", str(REPO_ROOT / "EEG dataset"))),
        help="Local raw dataset root directory",
    )
    parser.add_argument(
        "--mirror-manifest-out",
        type=Path,
        default=None,
        help="Optional JSON output path for --sync-full-mirror receipt (e.g. artifacts/phase02/drive_full_mirror_manifest.json)",
    )
    parser.add_argument(
        "--evidence-out",
        type=Path,
        default=None,
        help="Optional JSON path to save redacted execution evidence receipt",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    backend = _select_backend(args.project_root_name, args.mounted_drive_root)

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "evidence_state": "LOCAL_EXECUTED",
        "started_at_utc": started_utc,
        "backend_mode": backend.backend_mode,
        "project_root_name": args.project_root_name,
        "patient_id": args.patient_id,
    }
    if isinstance(backend, DriveApiV3Backend):
        report["drive_storage_quota_summary"] = backend.storage_quota_summary

    if args.init_hierarchy:
        report["initialized_logical_directories"] = backend.initialize_project_hierarchy(args.patient_id)

    with tempfile.TemporaryDirectory(prefix="drive_sync_verify_") as tmpdir:
        tmp_path = Path(tmpdir)
        roundtrip_dir = tmp_path / "roundtrip_downloads"

        if args.sync_manifests:
            m_map = _collect_manifest_mappings(REPO_ROOT, args.patient_id)
            m_receipt = sync_verified_bundle(
                backend=backend,
                file_mappings=m_map,
                bundle_id=f"{args.patient_id}_phase01_02_manifests",
                patient_id=args.patient_id,
                manifest_remote_relpath=f"manifests/{args.patient_id}_manifests_sync_completion.json",
                local_manifest_staging_dir=tmp_path,
                skip_if_remote_verified=not args.force_reupload,
            )
            report["manifests_bundle_receipt"] = asdict(m_receipt)

        if args.sync_raw_smoke_edf:
            r_map = _collect_raw_smoke_mappings(REPO_ROOT, args.patient_id)
            r_receipt = sync_verified_bundle(
                backend=backend,
                file_mappings=r_map,
                bundle_id=f"{args.patient_id}_raw_smoke_edf",
                patient_id=args.patient_id,
                manifest_remote_relpath=f"raw/{args.patient_id}/{args.patient_id}_raw_smoke_sync_completion.json",
                local_manifest_staging_dir=tmp_path,
                skip_if_remote_verified=not args.force_reupload,
            )
            report["raw_smoke_edf_bundle_receipt"] = asdict(r_receipt)

        if args.sync_phase02_cache:
            c_map = _collect_phase02_cache_mappings(
                cache_root=args.cache_root,
                repo_root=REPO_ROOT,
                patient_id=args.patient_id,
                max_shared_raw_shards=args.max_shared_raw_shards,
                roundtrip_verify_dir=roundtrip_dir,
                staging_dir=tmp_path / "bundle_staging",
            )
            if not c_map:
                raise FileNotFoundError(f"No Phase 02 cache shards discovered under {args.cache_root}")
            c_receipt = sync_verified_bundle(
                backend=backend,
                file_mappings=c_map,
                bundle_id=f"{args.patient_id}_phase02_cache_shards",
                patient_id=args.patient_id,
                manifest_remote_relpath=f"manifests/{args.patient_id}_phase02_cache_sync_completion.json",
                local_manifest_staging_dir=tmp_path,
                skip_if_remote_verified=not args.force_reupload,
            )
            # Double-verify any physical roundtrip downloaded files on local disk before tmpdir cleanup
            disk_roundtrips: list[dict[str, Any]] = []
            if roundtrip_dir.exists():
                for rb_file in sorted(roundtrip_dir.rglob("*")):
                    if rb_file.is_file():
                        h = compute_file_hashes(rb_file)
                        disk_roundtrips.append(
                            {
                                "filename": rb_file.name,
                                "size_bytes": h.size_bytes,
                                "disk_rehashed_sha256": h.sha256_hex,
                            }
                        )
            report["phase02_cache_bundle_receipt"] = asdict(c_receipt)
            report["physical_disk_roundtrip_rehashes"] = disk_roundtrips

        if args.sync_full_mirror:
            if not isinstance(backend, DriveApiV3Backend):
                raise RuntimeError("--sync-full-mirror requires DriveApiV3Backend (omit --mounted-drive-root)")
            mirror_report = sync_full_patient_mirror_parallel(
                backend=backend,
                repo_root=REPO_ROOT,
                cache_root=args.cache_root,
                dataset_root=args.dataset_root,
                local_manifest_staging_dir=tmp_path / "full_mirror_manifest",
                patient_id=args.patient_id,
                expected_records=42,
                max_workers=args.max_workers,
                skip_if_remote_md5_matches=not args.force_reupload,
            )
            if args.mirror_manifest_out is not None:
                args.mirror_manifest_out.parent.mkdir(parents=True, exist_ok=True)
                args.mirror_manifest_out.write_text(json.dumps(mirror_report, indent=2), encoding="utf-8")
            report["full_mirror_summary"] = {
                k: v for k, v in mirror_report.items() if k != "files"
            }

        if args.audit_remote_mirror:
            if not isinstance(backend, DriveApiV3Backend):
                raise RuntimeError("--audit-remote-mirror requires DriveApiV3Backend")
            report["remote_completeness_audit"] = audit_remote_full_mirror_completeness(
                backend,
                patient_id=args.patient_id,
                expected_records=42,
            )

        if args.pull_artifact:
            rem_rel, loc_dst = args.pull_artifact
            if not isinstance(backend, DriveApiV3Backend):
                src_f = backend.mount_project_root / rem_rel.strip("/")
                dst_f = Path(loc_dst)
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                import shutil

                t_dl0 = time.perf_counter()
                shutil.copy2(src_f, dst_f)
                dl_sec = max(1e-6, time.perf_counter() - t_dl0)
                h = compute_file_hashes(dst_f)
                if args.expected_sha256 and h.sha256_hex.lower() != args.expected_sha256.lower():
                    raise RuntimeError(f"SHA-256 mismatch: {h.sha256_hex} != {args.expected_sha256}")
                report["pull_artifact_receipt"] = {
                    "logical_remote_uri": f"gdrive://{args.project_root_name}/{rem_rel.strip('/')}",
                    "destination_name": dst_f.name,
                    "size_bytes": h.size_bytes,
                    "sha256": h.sha256_hex,
                    "expected_sha256_matched": True if args.expected_sha256 else None,
                    "download_seconds": round(dl_sec, 4),
                }
            else:
                report["pull_artifact_receipt"] = backend.download_and_verify_file(
                    relative_remote_path=rem_rel,
                    destination_path=Path(loc_dst),
                    expected_sha256=args.expected_sha256,
                )

    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["total_wall_seconds"] = round(time.perf_counter() - t0, 4)
    assert_zero_secrets_in_payload(report)

    if args.evidence_out is not None:
        args.evidence_out.parent.mkdir(parents=True, exist_ok=True)
        args.evidence_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
