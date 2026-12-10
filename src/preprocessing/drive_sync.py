"""Google Drive Durable Sync & Cryptographic Read-Back Verifier (Task P02.11 / P02.09).

Provides dual-mode durable artifact synchronization between local workspace / Colab `/content`
and the project's isolated `EEG_Research/` hierarchy on Google Drive:
  1. `DriveApiV3Backend`: Headless Google Drive REST API v3 transport authenticated via
     `colab_cli.auth.get_credentials()` (`https://www.googleapis.com/auth/drive.file` scope),
     touching ONLY files/folders created by this project.
  2. `MountedDriveBackend`: Local/FUSE filesystem transport (e.g., `/content/drive/MyDrive/EEG_Research`)
     with `os.fsync` and atomic `.uploading` rename semantics.

Atomic Upload & Verification Discipline (P02.09 / P02.11):
  - Compute local byte size, MD5, and SHA-256 prior to transfer.
  - Upload to a staging name (`<name>.uploading.<nonce>`), never overwriting a valid prior artifact mid-flight.
  - Verify remote `size` and `md5Checksum` from Drive v3 metadata.
  - Perform a full streaming read-back download to verify exact `SHA-256` parity and measure real
    download throughput (`MB/s` decimal & `MiB/s` binary).
  - Atomically promote staging object to canonical `<name>` and remove superseded duplicates.
  - Commit `sync_completion_manifest.json` LAST only after 100% of bundle files pass verification.

Security Invariant:
  - Zero OAuth tokens, refresh tokens, client secrets, cookies, quota project IDs, signed URLs,
    or raw Google Drive file IDs are ever persisted in returned receipts, logs, or JSON artifacts.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
BINARY_STREAM_MIME = "application/octet-stream"
JSON_MIME = "application/json"
DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB resumable upload/download chunks
DECIMAL_MB = 1_000_000.0
BINARY_MIB = float(1024**2)

SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "access_token",
    "refresh_token",
    "client_secret",
    "id_token",
    "rapt_token",
    "authorization",
    "cookie",
    "private_key",
)
TOKEN_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ya29\.[A-Za-z0-9_\-]+"),
    re.compile(r"1//[A-Za-z0-9_\-]+"),
    re.compile(r"GOCSPX-[A-Za-z0-9_\-]+"),
)


def canonical_drive_subdirs(patient_id: str = "chb01") -> tuple[str, ...]:
    """Return canonical sub-folder paths under `EEG_Research/` required by Phase 02."""
    return (
        f"raw/{patient_id}",
        f"cache/shared_raw/{patient_id}",
        f"cache/branch_a/{patient_id}",
        "cache/branch_b",
        f"cache/branch_b/{patient_id}",
        "manifests",
        "experiments",
        "checkpoints",
        "exports",
    )


@dataclass(frozen=True)
class LocalHashes:
    """Cryptographic hashes and size of a local file."""

    size_bytes: int
    md5_hex: str
    sha256_hex: str


@dataclass(frozen=True)
class SyncFileReceipt:
    """Redacted, secret-free cryptographic receipt for a single synchronized artifact."""

    relative_remote_path: str
    logical_remote_uri: str
    size_bytes: int
    size_mb_decimal: float
    size_mib_binary: float
    local_sha256: str
    remote_md5_matched: bool
    remote_size_matched: bool
    readback_sha256: str
    readback_bytes: int
    sha256_exact_match: bool
    upload_seconds: float
    upload_mb_per_s: float
    upload_mib_per_s: float
    readback_download_seconds: float
    readback_download_mb_per_s: float
    readback_download_mib_per_s: float
    verified_local_roundtrip_path: str | None
    status: str
    completed_at_utc: str


@dataclass(frozen=True)
class SyncBundleReceipt:
    """Redacted summary receipt for an atomic multi-file sync transaction."""

    backend_mode: str
    project_root_name: str
    bundle_id: str
    patient_id: str
    started_at_utc: str
    completed_at_utc: str
    n_files_synced: int
    total_bytes_uploaded: int
    total_bytes_readback_verified: int
    total_mb_decimal: float
    total_mib_binary: float
    aggregate_upload_seconds: float
    aggregate_upload_mb_per_s: float
    aggregate_readback_seconds: float
    aggregate_readback_mb_per_s: float
    all_md5_matched: bool
    all_readback_sha256_matched: bool
    completion_manifest_logical_uri: str
    completion_manifest_sha256: str
    status: str
    files: list[SyncFileReceipt] = field(default_factory=list)


def compute_file_hashes(path: Path, block_size: int = 1024 * 1024) -> LocalHashes:
    """Compute byte size, MD5, and SHA-256 in a single streaming pass."""
    if not path.is_file():
        raise FileNotFoundError(f"Artifact does not exist or is not a regular file: {path}")
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(block_size)
            if not chunk:
                break
            total += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)
    return LocalHashes(size_bytes=total, md5_hex=md5.hexdigest(), sha256_hex=sha256.hexdigest())


def assert_zero_secrets_in_payload(payload: Any, path_prefix: str = "root") -> None:
    """Recursively verify that a JSON-serializable payload contains zero tokens or secrets."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            k_low = str(k).lower()
            for bad in SENSITIVE_KEY_SUBSTRINGS:
                if bad in k_low:
                    raise ValueError(f"Security violation: sensitive key '{k}' at {path_prefix}")
            assert_zero_secrets_in_payload(v, f"{path_prefix}.{k}")
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_zero_secrets_in_payload(item, f"{path_prefix}[{idx}]")
    elif isinstance(payload, str):
        for pat in TOKEN_VALUE_PATTERNS:
            if pat.search(payload):
                raise ValueError(f"Security violation: OAuth token pattern detected at {path_prefix}")


def _escape_drive_query_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


class DriveAuthorizationRequiredError(RuntimeError):
    """Raised when Google Drive credentials are missing or require interactive user consent."""


class DriveSyncVerificationError(RuntimeError):
    """Raised when remote size, MD5, or read-back SHA-256 fails parity verification."""


class DriveApiV3Backend:
    """Headless Google Drive REST API v3 transport using `drive.file` OAuth2 credentials."""

    def __init__(
        self,
        project_root_name: str = "EEG_Research",
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> None:
        self.project_root_name = project_root_name.strip("/")
        self.chunk_bytes = max(256 * 1024, int(chunk_bytes))
        self._drive = self._build_verified_drive_service()
        self._folder_cache: dict[str, str] = {}
        self._storage_quota_summary: dict[str, float | None] = self._probe_quota_summary()

    @property
    def backend_mode(self) -> str:
        return "google_drive_api_v3_drive_file_scope"

    @property
    def storage_quota_summary(self) -> dict[str, float | None]:
        return dict(self._storage_quota_summary)

    def _build_verified_drive_service(self) -> Any:
        try:
            import colab_cli.auth as ca
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise DriveAuthorizationRequiredError(
                f"Required Google Drive API packages (`colab_cli`, `googleapiclient`) unavailable: {exc}"
            ) from exc

        try:
            sess = ca.get_credentials()
        except Exception as exc:
            raise DriveAuthorizationRequiredError(
                f"OAuth2 keyring credentials unavailable via `colab_cli.auth.get_credentials()`: {exc}"
            ) from exc

        base_creds = sess.credentials
        scopes = set(base_creds.scopes or [])
        if "https://www.googleapis.com/auth/drive.file" not in scopes and "https://www.googleapis.com/auth/drive" not in scopes:
            raise DriveAuthorizationRequiredError(
                "Active OAuth2 credential lacks `https://www.googleapis.com/auth/drive.file` scope."
            )

        # Public InstalledAppFlow credentials (`764086051850-...`) require an active GCP quota project
        # with `drive.googleapis.com` enabled. Discover in memory without persisting any project IDs.
        candidate_projects: list[str] = []
        env_proj = os.environ.get("EEG_DRIVE_QUOTA_PROJECT", "").strip()
        if env_proj:
            candidate_projects.append(env_proj)
        if getattr(base_creds, "quota_project_id", None):
            candidate_projects.append(str(base_creds.quota_project_id))

        try:
            crm_resp = sess.get(
                "https://cloudresourcemanager.googleapis.com/v1/projects?filter=lifecycleState:ACTIVE",
                timeout=15,
            )
            if crm_resp.status_code == 200:
                for p in crm_resp.json().get("projects", []):
                    pid = p.get("projectId")
                    if pid and pid not in candidate_projects:
                        candidate_projects.append(str(pid))
        except Exception:
            pass

        # Probe candidate quota projects via lightweight REST header before building discovery client once
        trials: list[str | None] = [None, *candidate_projects]
        last_err: str = "no_valid_quota_project"
        for pid in trials:
            headers = {"X-Goog-User-Project": pid} if pid else {}
            try:
                probe = sess.get(
                    "https://www.googleapis.com/drive/v3/about?fields=storageQuota",
                    headers=headers,
                    timeout=15,
                )
                if probe.status_code == 200:
                    creds_ok = base_creds.with_quota_project(pid) if pid else base_creds
                    return build("drive", "v3", credentials=creds_ok, cache_discovery=False)
                last_err = f"HTTP {probe.status_code}"
            except Exception as exc:
                last_err = str(exc)
                continue

        raise DriveAuthorizationRequiredError(
            f"Could not initialize Google Drive v3 API service across available quota projects: {last_err}"
        )

    def _probe_quota_summary(self) -> dict[str, float | None]:
        about = self._drive.about().get(fields="storageQuota").execute()
        q = about.get("storageQuota", {})
        lim = int(q["limit"]) if q.get("limit") is not None else None
        use = int(q["usage"]) if q.get("usage") is not None else None
        return {
            "limit_tb_decimal": round(lim / 1e12, 3) if lim is not None else None,
            "limit_tib_binary": round(lim / float(1024**4), 3) if lim is not None else None,
            "usage_gb_decimal": round(use / 1e9, 3) if use is not None else None,
            "free_tb_decimal": round((lim - use) / 1e12, 3) if (lim is not None and use is not None) else None,
        }

    def _ensure_single_folder(self, name: str, parent_id: str) -> str:
        esc_name = _escape_drive_query_literal(name)
        esc_parent = _escape_drive_query_literal(parent_id)
        query = (
            f"name = '{esc_name}' and mimeType = '{DRIVE_FOLDER_MIME}' "
            f"and '{esc_parent}' in parents and trashed = false"
        )
        res = (
            self._drive.files()
            .list(q=query, spaces="drive", fields="files(id, name, createdTime)", pageSize=10)
            .execute()
        )
        files = res.get("files", [])
        if files:
            files_sorted = sorted(files, key=lambda x: x.get("createdTime", ""))
            return str(files_sorted[0]["id"])

        meta = {
            "name": name,
            "mimeType": DRIVE_FOLDER_MIME,
            "parents": [parent_id],
        }
        created = self._drive.files().create(body=meta, fields="id").execute()
        return str(created["id"])

    def ensure_directory(self, relative_dir: str = "") -> str:
        """Ensure `EEG_Research/<relative_dir>` exists on Drive; returns internal folder ID (never logged)."""
        norm = relative_dir.strip("/").replace("\\", "/")
        parts = [p for p in [self.project_root_name, *(norm.split("/") if norm else [])] if p]
        cur_parent = "root"
        acc_parts: list[str] = []
        for part in parts:
            acc_parts.append(part)
            cache_key = "/".join(acc_parts)
            if cache_key in self._folder_cache:
                cur_parent = self._folder_cache[cache_key]
            else:
                cur_parent = self._ensure_single_folder(part, cur_parent)
                self._folder_cache[cache_key] = cur_parent
        return cur_parent

    def initialize_project_hierarchy(self, patient_id: str = "chb01") -> list[str]:
        """Idempotently create/verify the complete `EEG_Research/` folder hierarchy."""
        self.ensure_directory("")
        logical_dirs = [f"gdrive://{self.project_root_name}"]
        for sub in canonical_drive_subdirs(patient_id):
            self.ensure_directory(sub)
            logical_dirs.append(f"gdrive://{self.project_root_name}/{sub}")
        return logical_dirs

    def _list_files_in_folder(self, folder_id: str, filename: str) -> list[dict[str, Any]]:
        esc_name = _escape_drive_query_literal(filename)
        esc_parent = _escape_drive_query_literal(folder_id)
        query = (
            f"name = '{esc_name}' and mimeType != '{DRIVE_FOLDER_MIME}' "
            f"and '{esc_parent}' in parents and trashed = false"
        )
        res = (
            self._drive.files()
            .list(
                q=query,
                spaces="drive",
                fields="files(id, name, size, md5Checksum, modifiedTime)",
                pageSize=20,
            )
            .execute()
        )
        return list(res.get("files", []))

    def _download_file_id_and_hash(
        self,
        file_id: str,
        destination_path: Path | None = None,
    ) -> tuple[int, str, float]:
        from googleapiclient.http import MediaIoBaseDownload

        sha256 = hashlib.sha256()
        total_bytes = 0
        t0 = time.perf_counter()

        request = self._drive.files().get_media(fileId=file_id)
        if destination_path is not None:
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = destination_path.with_name(f"{destination_path.name}.part.{os.getpid()}")
            with tmp_dst.open("wb") as out_fh:
                downloader = MediaIoBaseDownload(out_fh, request, chunksize=self.chunk_bytes)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=3)
                out_fh.flush()
                os.fsync(out_fh.fileno())
            with tmp_dst.open("rb") as verify_fh:
                while True:
                    blk = verify_fh.read(1024 * 1024)
                    if not blk:
                        break
                    total_bytes += len(blk)
                    sha256.update(blk)
            os.replace(tmp_dst, destination_path)
        else:
            sink = io.BytesIO()
            downloader = MediaIoBaseDownload(sink, request, chunksize=self.chunk_bytes)
            done = False
            while not done:
                sink.seek(0)
                sink.truncate(0)
                _, done = downloader.next_chunk(num_retries=3)
                data = sink.getvalue()
                total_bytes += len(data)
                sha256.update(data)

        elapsed = max(1e-6, time.perf_counter() - t0)
        return total_bytes, sha256.hexdigest(), elapsed

    def upload_and_verify_file(
        self,
        local_path: Path,
        relative_remote_path: str,
        readback_local_path: Path | None = None,
        skip_if_remote_verified: bool = True,
    ) -> SyncFileReceipt:
        """Atomically upload `local_path` to `EEG_Research/<relative_remote_path>` and verify via read-back SHA-256."""
        from googleapiclient.http import MediaFileUpload

        rel_norm = relative_remote_path.strip("/").replace("\\", "/")
        if "/" in rel_norm:
            rel_dir, filename = rel_norm.rsplit("/", 1)
        else:
            rel_dir, filename = "", rel_norm

        local_hashes = compute_file_hashes(local_path)
        folder_id = self.ensure_directory(rel_dir)
        logical_uri = f"gdrive://{self.project_root_name}/{rel_norm}"

        existing = self._list_files_in_folder(folder_id, filename)
        if skip_if_remote_verified and existing:
            cand = existing[0]
            rem_size = int(cand.get("size", -1))
            rem_md5 = str(cand.get("md5Checksum", "")).lower()
            if rem_size == local_hashes.size_bytes and rem_md5 == local_hashes.md5_hex.lower():
                rb_bytes, rb_sha256, rb_sec = self._download_file_id_and_hash(
                    str(cand["id"]), destination_path=readback_local_path
                )
                if rb_bytes == local_hashes.size_bytes and rb_sha256 == local_hashes.sha256_hex:
                    return SyncFileReceipt(
                        relative_remote_path=rel_norm,
                        logical_remote_uri=logical_uri,
                        size_bytes=local_hashes.size_bytes,
                        size_mb_decimal=round(local_hashes.size_bytes / DECIMAL_MB, 4),
                        size_mib_binary=round(local_hashes.size_bytes / BINARY_MIB, 4),
                        local_sha256=local_hashes.sha256_hex,
                        remote_md5_matched=True,
                        remote_size_matched=True,
                        readback_sha256=rb_sha256,
                        readback_bytes=rb_bytes,
                        sha256_exact_match=True,
                        upload_seconds=0.0,
                        upload_mb_per_s=0.0,
                        upload_mib_per_s=0.0,
                        readback_download_seconds=round(rb_sec, 4),
                        readback_download_mb_per_s=round((rb_bytes / DECIMAL_MB) / rb_sec, 3),
                        readback_download_mib_per_s=round((rb_bytes / BINARY_MIB) / rb_sec, 3),
                        verified_local_roundtrip_path=str(readback_local_path.name) if readback_local_path else None,
                        status="REUSED_ALREADY_VERIFIED_ON_DRIVE",
                        completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    )

        # Stage under temporary remote name so interrupted uploads never corrupt canonical filename
        nonce = uuid.uuid4().hex[:10]
        staging_name = f"{filename}.uploading.{nonce}"
        mime = JSON_MIME if filename.lower().endswith(".json") else BINARY_STREAM_MIME

        resumable = local_hashes.size_bytes > 1024 * 1024
        media = MediaFileUpload(
            str(local_path),
            mimetype=mime,
            chunksize=self.chunk_bytes if resumable else -1,
            resumable=resumable,
        )
        t_up0 = time.perf_counter()
        req = self._drive.files().create(
            body={"name": staging_name, "parents": [folder_id]},
            media_body=media,
            fields="id, name, size, md5Checksum",
        )
        if resumable:
            uploaded_meta = None
            while uploaded_meta is None:
                _, uploaded_meta = req.next_chunk(num_retries=3)
        else:
            uploaded_meta = req.execute(num_retries=3)
        up_sec = max(1e-6, time.perf_counter() - t_up0)

        staged_id = str(uploaded_meta["id"])
        try:
            remote_size = int(uploaded_meta.get("size", -1))
            remote_md5 = str(uploaded_meta.get("md5Checksum", "")).lower()
            size_ok = remote_size == local_hashes.size_bytes
            md5_ok = remote_md5 == local_hashes.md5_hex.lower()
            if not (size_ok and md5_ok):
                raise DriveSyncVerificationError(
                    f"Remote metadata mismatch for '{rel_norm}': "
                    f"size={remote_size} (expected {local_hashes.size_bytes}), "
                    f"md5_match={md5_ok}"
                )

            rb_bytes, rb_sha256, rb_sec = self._download_file_id_and_hash(
                staged_id, destination_path=readback_local_path
            )
            sha_ok = (rb_bytes == local_hashes.size_bytes) and (rb_sha256 == local_hashes.sha256_hex)
            if not sha_ok:
                raise DriveSyncVerificationError(
                    f"Read-back SHA-256 mismatch for '{rel_norm}': got {rb_sha256}, expected {local_hashes.sha256_hex}"
                )

            # Promote staged remote object atomically to canonical filename, then delete superseded duplicates
            self._drive.files().update(fileId=staged_id, body={"name": filename}, fields="id, name").execute()
            for old in existing:
                old_id = str(old.get("id", ""))
                if old_id and old_id != staged_id:
                    try:
                        self._drive.files().delete(fileId=old_id).execute()
                    except Exception:
                        pass
        except Exception:
            try:
                self._drive.files().delete(fileId=staged_id).execute()
            except Exception:
                pass
            raise

        return SyncFileReceipt(
            relative_remote_path=rel_norm,
            logical_remote_uri=logical_uri,
            size_bytes=local_hashes.size_bytes,
            size_mb_decimal=round(local_hashes.size_bytes / DECIMAL_MB, 4),
            size_mib_binary=round(local_hashes.size_bytes / BINARY_MIB, 4),
            local_sha256=local_hashes.sha256_hex,
            remote_md5_matched=md5_ok,
            remote_size_matched=size_ok,
            readback_sha256=rb_sha256,
            readback_bytes=rb_bytes,
            sha256_exact_match=True,
            upload_seconds=round(up_sec, 4),
            upload_mb_per_s=round((local_hashes.size_bytes / DECIMAL_MB) / up_sec, 3),
            upload_mib_per_s=round((local_hashes.size_bytes / BINARY_MIB) / up_sec, 3),
            readback_download_seconds=round(rb_sec, 4),
            readback_download_mb_per_s=round((rb_bytes / DECIMAL_MB) / rb_sec, 3),
            readback_download_mib_per_s=round((rb_bytes / BINARY_MIB) / rb_sec, 3),
            verified_local_roundtrip_path=str(readback_local_path.name) if readback_local_path else None,
            status="COMPLETE",
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    def download_and_verify_file(
        self,
        relative_remote_path: str,
        destination_path: Path,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Download `EEG_Research/<relative_remote_path>` to `destination_path` and verify SHA-256."""
        rel_norm = relative_remote_path.strip("/").replace("\\", "/")
        if "/" in rel_norm:
            rel_dir, filename = rel_norm.rsplit("/", 1)
        else:
            rel_dir, filename = "", rel_norm
        folder_id = self.ensure_directory(rel_dir)
        matches = self._list_files_in_folder(folder_id, filename)
        if not matches:
            raise FileNotFoundError(f"Remote artifact not found on Google Drive: gdrive://{self.project_root_name}/{rel_norm}")
        target = matches[0]
        dl_bytes, dl_sha256, dl_sec = self._download_file_id_and_hash(
            str(target["id"]), destination_path=destination_path
        )
        if expected_sha256 is not None and dl_sha256.lower() != expected_sha256.lower():
            raise DriveSyncVerificationError(
                f"Downloaded SHA-256 mismatch for '{rel_norm}': got {dl_sha256}, expected {expected_sha256}"
            )
        return {
            "logical_remote_uri": f"gdrive://{self.project_root_name}/{rel_norm}",
            "destination_name": destination_path.name,
            "size_bytes": dl_bytes,
            "sha256": dl_sha256,
            "expected_sha256_matched": (dl_sha256.lower() == expected_sha256.lower()) if expected_sha256 else None,
            "download_seconds": round(dl_sec, 4),
            "download_mb_per_s": round((dl_bytes / DECIMAL_MB) / dl_sec, 3),
            "download_mib_per_s": round((dl_bytes / BINARY_MIB) / dl_sec, 3),
        }


class MountedDriveBackend:
    """Mounted filesystem transport (e.g. `/content/drive/MyDrive/EEG_Research`) with atomic `.uploading` commits."""

    def __init__(self, mount_project_root: Path, project_root_name: str = "EEG_Research") -> None:
        self.mount_project_root = mount_project_root
        self.project_root_name = project_root_name.strip("/")

    @property
    def backend_mode(self) -> str:
        return "mounted_filesystem_atomic_sync"

    def initialize_project_hierarchy(self, patient_id: str = "chb01") -> list[str]:
        self.mount_project_root.mkdir(parents=True, exist_ok=True)
        logical_dirs = [f"gdrive://{self.project_root_name}"]
        for sub in canonical_drive_subdirs(patient_id):
            (self.mount_project_root / sub).mkdir(parents=True, exist_ok=True)
            logical_dirs.append(f"gdrive://{self.project_root_name}/{sub}")
        return logical_dirs

    def upload_and_verify_file(
        self,
        local_path: Path,
        relative_remote_path: str,
        readback_local_path: Path | None = None,
        skip_if_remote_verified: bool = True,
    ) -> SyncFileReceipt:
        rel_norm = relative_remote_path.strip("/").replace("\\", "/")
        dst = self.mount_project_root / rel_norm
        dst.parent.mkdir(parents=True, exist_ok=True)
        local_hashes = compute_file_hashes(local_path)
        logical_uri = f"gdrive://{self.project_root_name}/{rel_norm}"

        if skip_if_remote_verified and dst.is_file():
            rem_hashes = compute_file_hashes(dst)
            if rem_hashes.size_bytes == local_hashes.size_bytes and rem_hashes.sha256_hex == local_hashes.sha256_hex:
                if readback_local_path is not None:
                    readback_local_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst, readback_local_path)
                return SyncFileReceipt(
                    relative_remote_path=rel_norm,
                    logical_remote_uri=logical_uri,
                    size_bytes=local_hashes.size_bytes,
                    size_mb_decimal=round(local_hashes.size_bytes / DECIMAL_MB, 4),
                    size_mib_binary=round(local_hashes.size_bytes / BINARY_MIB, 4),
                    local_sha256=local_hashes.sha256_hex,
                    remote_md5_matched=True,
                    remote_size_matched=True,
                    readback_sha256=rem_hashes.sha256_hex,
                    readback_bytes=rem_hashes.size_bytes,
                    sha256_exact_match=True,
                    upload_seconds=0.0,
                    upload_mb_per_s=0.0,
                    upload_mib_per_s=0.0,
                    readback_download_seconds=0.0001,
                    readback_download_mb_per_s=0.0,
                    readback_download_mib_per_s=0.0,
                    verified_local_roundtrip_path=str(readback_local_path.name) if readback_local_path else None,
                    status="REUSED_ALREADY_VERIFIED_ON_DRIVE",
                    completed_at_utc=datetime.now(timezone.utc).isoformat(),
                )

        staged = dst.with_name(f"{dst.name}.uploading.{uuid.uuid4().hex[:8]}")
        t_up0 = time.perf_counter()
        with local_path.open("rb") as src_fh, staged.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=DEFAULT_CHUNK_BYTES)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        up_sec = max(1e-6, time.perf_counter() - t_up0)

        t_rb0 = time.perf_counter()
        rb_hashes = compute_file_hashes(staged)
        if readback_local_path is not None:
            readback_local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged, readback_local_path)
            rb_hashes = compute_file_hashes(readback_local_path)
        rb_sec = max(1e-6, time.perf_counter() - t_rb0)

        if rb_hashes.size_bytes != local_hashes.size_bytes or rb_hashes.sha256_hex != local_hashes.sha256_hex:
            staged.unlink(missing_ok=True)
            raise DriveSyncVerificationError(
                f"Mounted Drive read-back SHA-256 mismatch for '{rel_norm}': "
                f"got {rb_hashes.sha256_hex}, expected {local_hashes.sha256_hex}"
            )
        os.replace(staged, dst)

        return SyncFileReceipt(
            relative_remote_path=rel_norm,
            logical_remote_uri=logical_uri,
            size_bytes=local_hashes.size_bytes,
            size_mb_decimal=round(local_hashes.size_bytes / DECIMAL_MB, 4),
            size_mib_binary=round(local_hashes.size_bytes / BINARY_MIB, 4),
            local_sha256=local_hashes.sha256_hex,
            remote_md5_matched=(rb_hashes.md5_hex == local_hashes.md5_hex),
            remote_size_matched=True,
            readback_sha256=rb_hashes.sha256_hex,
            readback_bytes=rb_hashes.size_bytes,
            sha256_exact_match=True,
            upload_seconds=round(up_sec, 4),
            upload_mb_per_s=round((local_hashes.size_bytes / DECIMAL_MB) / up_sec, 3),
            upload_mib_per_s=round((local_hashes.size_bytes / BINARY_MIB) / up_sec, 3),
            readback_download_seconds=round(rb_sec, 4),
            readback_download_mb_per_s=round((rb_hashes.size_bytes / DECIMAL_MB) / rb_sec, 3),
            readback_download_mib_per_s=round((rb_hashes.size_bytes / BINARY_MIB) / rb_sec, 3),
            verified_local_roundtrip_path=str(readback_local_path.name) if readback_local_path else None,
            status="COMPLETE",
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
        )


def sync_verified_bundle(
    backend: DriveApiV3Backend | MountedDriveBackend,
    file_mappings: list[tuple[Path, str, Path | None]],
    bundle_id: str,
    patient_id: str,
    manifest_remote_relpath: str,
    local_manifest_staging_dir: Path,
    skip_if_remote_verified: bool = True,
) -> SyncBundleReceipt:
    """Synchronize a list of `(local_path, relative_remote_path, optional_readback_path)` items and
    commit the remote completion manifest LAST only after 100% pass read-back SHA-256 verification."""
    started_utc = datetime.now(timezone.utc).isoformat()
    backend.initialize_project_hierarchy(patient_id=patient_id)

    receipts: list[SyncFileReceipt] = []
    for local_p, remote_rel, rb_path in file_mappings:
        rec = backend.upload_and_verify_file(
            local_path=local_p,
            relative_remote_path=remote_rel,
            readback_local_path=rb_path,
            skip_if_remote_verified=skip_if_remote_verified,
        )
        receipts.append(rec)

    all_md5_ok = all(r.remote_md5_matched and r.remote_size_matched for r in receipts)
    all_sha_ok = all(r.sha256_exact_match for r in receipts)
    if not (all_md5_ok and all_sha_ok):
        raise DriveSyncVerificationError("Bundle verification failed before completion manifest commit.")

    # Build and commit completion manifest LAST
    local_manifest_staging_dir.mkdir(parents=True, exist_ok=True)
    manifest_local_path = local_manifest_staging_dir / f"{bundle_id}_completion_manifest.json"
    manifest_payload = {
        "schema_version": "1.0.0",
        "bundle_id": bundle_id,
        "patient_id": patient_id,
        "state": "COMPLETE",
        "committed_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_files": len(receipts),
        "total_bytes": sum(r.size_bytes for r in receipts),
        "artifacts": [
            {
                "relative_remote_path": r.relative_remote_path,
                "logical_remote_uri": r.logical_remote_uri,
                "size_bytes": r.size_bytes,
                "sha256": r.local_sha256,
                "readback_sha256_verified": r.sha256_exact_match,
            }
            for r in receipts
        ],
    }
    assert_zero_secrets_in_payload(manifest_payload)
    manifest_local_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    manifest_receipt = backend.upload_and_verify_file(
        local_path=manifest_local_path,
        relative_remote_path=manifest_remote_relpath,
        readback_local_path=None,
        skip_if_remote_verified=False,
    )

    uploaded_fresh_bytes = sum(r.size_bytes for r in receipts if r.upload_seconds > 0.0)
    total_bytes = sum(r.size_bytes for r in receipts)
    total_rb_bytes = sum(r.readback_bytes for r in receipts)
    up_sec_sum = sum(r.upload_seconds for r in receipts)
    rb_sec_sum = max(1e-6, sum(r.readback_download_seconds for r in receipts))

    bundle_receipt = SyncBundleReceipt(
        backend_mode=backend.backend_mode,
        project_root_name=backend.project_root_name,
        bundle_id=bundle_id,
        patient_id=patient_id,
        started_at_utc=started_utc,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        n_files_synced=len(receipts),
        total_bytes_uploaded=total_bytes,
        total_bytes_readback_verified=total_rb_bytes,
        total_mb_decimal=round(total_bytes / DECIMAL_MB, 4),
        total_mib_binary=round(total_bytes / BINARY_MIB, 4),
        aggregate_upload_seconds=round(up_sec_sum, 4),
        aggregate_upload_mb_per_s=(
            round((uploaded_fresh_bytes / DECIMAL_MB) / up_sec_sum, 3) if up_sec_sum > 1e-6 else 0.0
        ),
        aggregate_readback_seconds=round(rb_sec_sum, 4),
        aggregate_readback_mb_per_s=round((total_rb_bytes / DECIMAL_MB) / rb_sec_sum, 3),
        all_md5_matched=all_md5_ok,
        all_readback_sha256_matched=all_sha_ok,
        completion_manifest_logical_uri=manifest_receipt.logical_remote_uri,
        completion_manifest_sha256=manifest_receipt.local_sha256,
        status="COMPLETE",
        files=receipts,
    )
    assert_zero_secrets_in_payload(asdict(bundle_receipt))
    return bundle_receipt
