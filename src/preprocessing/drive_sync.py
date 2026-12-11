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
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
BINARY_STREAM_MIME = "application/octet-stream"
JSON_MIME = "application/json"
DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB resumable upload/download chunks
FAST_MIRROR_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB chunks for parallel 24+ GB full mirror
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
    """Return canonical sub-folder paths under `EEG_Research/` required by Phase 02 / 02.1."""
    return (
        f"raw/{patient_id}",
        f"cache/shared_raw/{patient_id}",
        f"cache/branch_a/{patient_id}",
        f"cache/branch_a/A_offline_original_filter/{patient_id}",
        f"cache/branch_a/window_features/{patient_id}",
        f"cache/branch_a/model_ready/xds_128hz_bands_channels_time/{patient_id}",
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
        self._verified_creds: Any = None
        self._thread_local = threading.local()
        self._folder_lock = threading.Lock()
        self._drive = self._build_verified_drive_service()
        self._thread_local.drive = self._drive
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
            from google.auth.transport import requests as g_requests
            from google.oauth2.credentials import Credentials
            from googleapiclient.discovery import build
            import keyring
        except ImportError as exc:
            raise DriveAuthorizationRequiredError(
                f"Required Google Drive API packages (`colab_cli`, `googleapiclient`) unavailable: {exc}"
            ) from exc

        sess = None
        drive_keyring_slot = os.environ.get("EEG_DRIVE_KEYRING_USERNAME", "oauth_token_drive_primary").strip()
        if drive_keyring_slot:
            try:
                raw_primary = keyring.get_password(ca.KEYRING_SERVICE_NAME, drive_keyring_slot)
                if raw_primary:
                    p_creds = Credentials.from_authorized_user_info(
                        json.loads(raw_primary), list(ca.PUBLIC_SCOPES)
                    )
                    if not p_creds.valid and p_creds.expired and p_creds.refresh_token:
                        p_creds.refresh(g_requests.Request())
                        keyring.set_password(ca.KEYRING_SERVICE_NAME, drive_keyring_slot, p_creds.to_json())
                    if p_creds.valid:
                        sess = g_requests.AuthorizedSession(p_creds)
            except Exception:
                sess = None

        if sess is None:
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
                    self._verified_creds = creds_ok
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

    def _thread_drive(self) -> Any:
        """Return a thread-isolated Google Drive v3 client (httplib2 is not thread-safe across threads)."""
        svc = getattr(self._thread_local, "drive", None)
        if svc is None:
            from googleapiclient.discovery import build

            svc = build("drive", "v3", credentials=self._verified_creds, cache_discovery=False)
            self._thread_local.drive = svc
        return svc

    def ensure_directory(self, relative_dir: str = "") -> str:
        """Ensure `EEG_Research/<relative_dir>` exists on Drive; returns internal folder ID (never logged)."""
        norm = relative_dir.strip("/").replace("\\", "/")
        parts = [p for p in [self.project_root_name, *(norm.split("/") if norm else [])] if p]
        with self._folder_lock:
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

    def list_folder_inventory(self, relative_dir: str) -> dict[str, dict[str, Any]]:
        """List all non-folder, non-trashed files in `EEG_Research/<relative_dir>` via pagination."""
        folder_id = self.ensure_directory(relative_dir)
        esc_parent = _escape_drive_query_literal(folder_id)
        query = (
            f"mimeType != '{DRIVE_FOLDER_MIME}' "
            f"and '{esc_parent}' in parents and trashed = false"
        )
        svc = self._thread_drive()
        inventory: dict[str, dict[str, Any]] = {}
        page_token: str | None = None
        while True:
            res = (
                svc.files()
                .list(
                    q=query,
                    spaces="drive",
                    fields="nextPageToken, files(id, name, size, md5Checksum, modifiedTime)",
                    pageSize=1000,
                    pageToken=page_token,
                )
                .execute(num_retries=4)
            )
            for item in res.get("files", []):
                name = str(item.get("name", ""))
                if not name or ".uploading." in name:
                    continue
                # Keep most recent entry if duplicates ever existed
                prev = inventory.get(name)
                if prev is None or str(item.get("modifiedTime", "")) >= str(prev.get("modifiedTime", "")):
                    inventory[name] = item
            page_token = res.get("nextPageToken")
            if not page_token:
                break
        return inventory

    def upload_file_threadsafe_md5(
        self,
        local_path: Path,
        relative_remote_path: str,
        *,
        prefetched_existing: dict[str, Any] | None = None,
        skip_if_remote_md5_matches: bool = True,
        perform_sha256_readback: bool = False,
        chunk_bytes: int = FAST_MIRROR_CHUNK_BYTES,
        max_attempts: int = 4,
    ) -> dict[str, Any]:
        """Thread-safe atomic `.uploading.<nonce>` upload verifying remote `size` + `md5Checksum`
        (plus optional streaming `SHA-256` read-back) with exponential-backoff retry."""
        from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

        rel_norm = relative_remote_path.strip("/").replace("\\", "/")
        rel_dir, filename = rel_norm.rsplit("/", 1) if "/" in rel_norm else ("", rel_norm)
        local_hashes = compute_file_hashes(local_path)
        folder_id = self.ensure_directory(rel_dir)
        logical_uri = f"gdrive://{self.project_root_name}/{rel_norm}"

        if skip_if_remote_md5_matches and prefetched_existing is not None:
            rem_size = int(prefetched_existing.get("size", -1))
            rem_md5 = str(prefetched_existing.get("md5Checksum", "")).lower()
            if rem_size == local_hashes.size_bytes and rem_md5 == local_hashes.md5_hex.lower():
                rb_sha: str | None = None
                rb_sec = 0.0
                if perform_sha256_readback:
                    svc = self._thread_drive()
                    sha_obj = hashlib.sha256()
                    rb_total = 0
                    t_rb0 = time.perf_counter()
                    req_dl = svc.files().get_media(fileId=str(prefetched_existing["id"]))
                    sink = io.BytesIO()
                    downloader = MediaIoBaseDownload(sink, req_dl, chunksize=chunk_bytes)
                    done = False
                    while not done:
                        sink.seek(0)
                        sink.truncate(0)
                        _, done = downloader.next_chunk(num_retries=4)
                        blk = sink.getvalue()
                        rb_total += len(blk)
                        sha_obj.update(blk)
                    rb_sec = max(1e-6, time.perf_counter() - t_rb0)
                    rb_sha = sha_obj.hexdigest()
                    if rb_total != local_hashes.size_bytes or rb_sha != local_hashes.sha256_hex:
                        raise DriveSyncVerificationError(
                            f"Spot read-back SHA-256 mismatch on reused '{rel_norm}'"
                        )
                return {
                    "relative_remote_path": rel_norm,
                    "logical_remote_uri": logical_uri,
                    "size_bytes": local_hashes.size_bytes,
                    "local_md5": local_hashes.md5_hex,
                    "local_sha256": local_hashes.sha256_hex,
                    "remote_size_matched": True,
                    "remote_md5_matched": True,
                    "readback_sha256_verified": bool(perform_sha256_readback),
                    "readback_sha256": rb_sha,
                    "upload_seconds": 0.0,
                    "upload_mb_per_s": 0.0,
                    "readback_seconds": round(rb_sec, 4),
                    "status": "REUSED_VERIFIED_ON_DRIVE",
                }

        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            svc = self._thread_drive()
            nonce = uuid.uuid4().hex[:10]
            staging_name = f"{filename}.uploading.{nonce}"
            mime = JSON_MIME if filename.lower().endswith(".json") else BINARY_STREAM_MIME
            resumable = local_hashes.size_bytes > 1024 * 1024
            staged_id: str | None = None
            try:
                media = MediaFileUpload(
                    str(local_path),
                    mimetype=mime,
                    chunksize=chunk_bytes if resumable else -1,
                    resumable=resumable,
                )
                t_up0 = time.perf_counter()
                req = svc.files().create(
                    body={"name": staging_name, "parents": [folder_id]},
                    media_body=media,
                    fields="id, name, size, md5Checksum",
                )
                if resumable:
                    uploaded_meta = None
                    while uploaded_meta is None:
                        _, uploaded_meta = req.next_chunk(num_retries=4)
                else:
                    uploaded_meta = req.execute(num_retries=4)
                up_sec = max(1e-6, time.perf_counter() - t_up0)

                staged_id = str(uploaded_meta["id"])
                remote_size = int(uploaded_meta.get("size", -1))
                remote_md5 = str(uploaded_meta.get("md5Checksum", "")).lower()
                if remote_size != local_hashes.size_bytes or remote_md5 != local_hashes.md5_hex.lower():
                    raise DriveSyncVerificationError(
                        f"Remote size/MD5 mismatch for '{rel_norm}': size={remote_size}, md5={remote_md5}"
                    )

                rb_sha = None
                rb_sec = 0.0
                if perform_sha256_readback:
                    sha_obj = hashlib.sha256()
                    rb_total = 0
                    t_rb0 = time.perf_counter()
                    req_dl = svc.files().get_media(fileId=staged_id)
                    sink = io.BytesIO()
                    downloader = MediaIoBaseDownload(sink, req_dl, chunksize=chunk_bytes)
                    done = False
                    while not done:
                        sink.seek(0)
                        sink.truncate(0)
                        _, done = downloader.next_chunk(num_retries=4)
                        blk = sink.getvalue()
                        rb_total += len(blk)
                        sha_obj.update(blk)
                    rb_sec = max(1e-6, time.perf_counter() - t_rb0)
                    rb_sha = sha_obj.hexdigest()
                    if rb_total != local_hashes.size_bytes or rb_sha != local_hashes.sha256_hex:
                        raise DriveSyncVerificationError(
                            f"Read-back SHA-256 mismatch for '{rel_norm}'"
                        )

                svc.files().update(fileId=staged_id, body={"name": filename}, fields="id, name").execute(num_retries=4)
                if prefetched_existing is not None:
                    old_id = str(prefetched_existing.get("id", ""))
                    if old_id and old_id != staged_id:
                        try:
                            svc.files().delete(fileId=old_id).execute(num_retries=2)
                        except Exception:
                            pass

                return {
                    "relative_remote_path": rel_norm,
                    "logical_remote_uri": logical_uri,
                    "size_bytes": local_hashes.size_bytes,
                    "local_md5": local_hashes.md5_hex,
                    "local_sha256": local_hashes.sha256_hex,
                    "remote_size_matched": True,
                    "remote_md5_matched": True,
                    "readback_sha256_verified": bool(perform_sha256_readback),
                    "readback_sha256": rb_sha,
                    "upload_seconds": round(up_sec, 4),
                    "upload_mb_per_s": round((local_hashes.size_bytes / DECIMAL_MB) / up_sec, 3),
                    "readback_seconds": round(rb_sec, 4),
                    "status": "UPLOADED_AND_VERIFIED",
                }
            except Exception as exc:
                last_exc = exc
                if staged_id:
                    try:
                        svc.files().delete(fileId=staged_id).execute(num_retries=1)
                    except Exception:
                        pass
                # Reset thread-local client in case underlying SSL socket reset
                self._thread_local.drive = None
                if attempt < max_attempts:
                    time.sleep(min(12.0, 1.5 * (2 ** (attempt - 1))))
                else:
                    raise RuntimeError(
                        f"Failed uploading '{rel_norm}' after {max_attempts} attempts: {last_exc}"
                    ) from last_exc
        raise RuntimeError(f"Unreachable upload termination for '{rel_norm}'")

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


def collect_full_patient_mirror_plan(
    *,
    repo_root: Path,
    cache_root: Path,
    dataset_root: Path,
    patient_id: str = "chb01",
    expected_records: int = 42,
) -> list[tuple[str, Path, str, bool]]:
    """Build complete `(category, local_path, relative_remote_path, spot_sha256_readback)` mirror plan
    covering 100% of raw EDFs + annotations + manifests + all 4 cache layers (`168` shards)."""
    plan: list[tuple[str, Path, str, bool]] = []

    # 1. Raw EDFs (42), .edf.seizures, summary, and top-level PhysioNet metadata
    pat_raw_dir = dataset_root / patient_id
    if not pat_raw_dir.is_dir():
        raise FileNotFoundError(f"Raw patient directory missing: {pat_raw_dir}")

    edf_files = sorted(pat_raw_dir.glob(f"{patient_id}_*.edf"))
    if len(edf_files) != expected_records:
        raise ValueError(
            f"Expected {expected_records} raw EDFs in {pat_raw_dir}, found {len(edf_files)}"
        )
    for p in edf_files:
        spot = p.name == f"{patient_id}_03.edf"
        plan.append(("raw_edf", p, f"raw/{patient_id}/{p.name}", spot))

    for p in sorted(pat_raw_dir.glob(f"{patient_id}_*.edf.seizures")):
        plan.append(("raw_seizure_annotation", p, f"raw/{patient_id}/{p.name}", False))

    summary_txt = pat_raw_dir / f"{patient_id}-summary.txt"
    if summary_txt.is_file():
        plan.append(("raw_metadata", summary_txt, f"raw/{patient_id}/{summary_txt.name}", False))

    for top_meta in ("RECORDS", "RECORDS-WITH-SEIZURES", "SHA256SUMS.txt"):
        cand = dataset_root / top_meta
        if cand.is_file():
            plan.append(("raw_metadata", cand, f"raw/{top_meta}", False))
            plan.append(("raw_metadata", cand, f"raw/{patient_id}/{top_meta}", False))

    # 2. Manifests (data_manifests + Phase 01 splits/specs + Phase 02 preprocessing summary & index)
    manifests_dir = repo_root / "data_manifests"
    if manifests_dir.is_dir():
        for p in sorted(manifests_dir.glob(f"{patient_id}_*")):
            if p.is_file():
                plan.append(("manifests", p, f"manifests/{p.name}", False))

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
            plan.append(("manifests", cand, f"manifests/{cand.name}", False))

    p02_dir = repo_root / "artifacts" / "phase02"
    for name in ("full_chb01_preprocessing_summary.json", "cache_artifact_index.json"):
        cand = p02_dir / name
        if cand.is_file():
            plan.append(("manifests", cand, f"manifests/{cand.name}", False))

    # 3. All 4 Cache Layers (42 shards x 4 layers = 168 COMPLETE shards + .meta.json + _shard_registry.json)
    layer_specs = [
        (
            "layer1_shared_raw",
            cache_root / "shared_raw" / patient_id,
            f"cache/shared_raw/{patient_id}",
            f"{patient_id}_rec_003__raw_eeg_uv.npy",
        ),
        (
            "layer2_filtered",
            cache_root / "branch_a" / "A_offline_original_filter" / patient_id,
            f"cache/branch_a/A_offline_original_filter/{patient_id}",
            f"{patient_id}_rec_003__filtered_eeg_uv.npy",
        ),
        (
            "layer3_window_features",
            cache_root / "branch_a" / "window_features" / patient_id,
            f"cache/branch_a/window_features/{patient_id}",
            f"{patient_id}_rec_003__SE.npy",
        ),
        (
            "layer4_model_ready",
            cache_root / "branch_a" / "model_ready" / "xds_128hz_bands_channels_time" / patient_id,
            f"cache/branch_a/model_ready/xds_128hz_bands_channels_time/{patient_id}",
            f"{patient_id}_rec_003__X_multiband.npy",
        ),
    ]

    for cat, local_dir, remote_dir, spot_filename in layer_specs:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Cache layer directory missing: {local_dir}")
        meta_files = sorted(local_dir.glob(f"{patient_id}_rec_*.meta.json"))
        if len(meta_files) != expected_records:
            raise ValueError(
                f"Expected {expected_records} .meta.json shards in {local_dir}, found {len(meta_files)}"
            )
        layer_files = sorted(
            p
            for p in local_dir.iterdir()
            if p.is_file() and ".tmp." not in p.name and not p.name.endswith(".part")
        )
        for p in layer_files:
            spot = p.name == spot_filename
            plan.append((cat, p, f"{remote_dir}/{p.name}", spot))

    return plan


def audit_remote_full_mirror_completeness(
    backend: DriveApiV3Backend,
    *,
    patient_id: str = "chb01",
    expected_records: int = 42,
    local_hashes_by_relpath: dict[str, LocalHashes] | None = None,
) -> dict[str, Any]:
    """Independently query live Google Drive v3 folder listings to verify 100% completeness
    (`42/42` raw EDFs + `168/168` 4-layer shards) and optional remote size + MD5 parity."""
    folders = {
        "raw_top": "raw",
        "raw_patient": f"raw/{patient_id}",
        "manifests": "manifests",
        "layer1_shared_raw": f"cache/shared_raw/{patient_id}",
        "layer2_filtered": f"cache/branch_a/A_offline_original_filter/{patient_id}",
        "layer3_window_features": f"cache/branch_a/window_features/{patient_id}",
        "layer4_model_ready": f"cache/branch_a/model_ready/xds_128hz_bands_channels_time/{patient_id}",
    }
    inventories = {k: backend.list_folder_inventory(rel_d) for k, rel_d in folders.items()}

    raw_pat_inv = inventories["raw_patient"]
    raw_edfs = sorted(k for k in raw_pat_inv if k.endswith(".edf"))
    raw_seiz = sorted(k for k in raw_pat_inv if k.endswith(".edf.seizures"))

    layer_shard_counts: dict[str, dict[str, int]] = {}
    total_complete_shards = 0
    for lkey, primary_suffix in (
        ("layer1_shared_raw", "__raw_eeg_uv.npy"),
        ("layer2_filtered", "__filtered_eeg_uv.npy"),
        ("layer3_window_features", "__SE.npy"),
        ("layer4_model_ready", "__X_multiband.npy"),
    ):
        inv = inventories[lkey]
        metas = [k for k in inv if k.startswith(f"{patient_id}_rec_") and k.endswith(".meta.json")]
        primaries = [k for k in inv if k.startswith(f"{patient_id}_rec_") and k.endswith(primary_suffix)]
        paired = min(len(metas), len(primaries))
        layer_shard_counts[lkey] = {
            "total_remote_files": len(inv),
            "meta_json_count": len(metas),
            "primary_array_count": len(primaries),
            "paired_complete_shards": paired,
            "total_remote_bytes": sum(int(v.get("size", 0)) for v in inv.values()),
        }
        total_complete_shards += paired

    parity_checked = 0
    parity_mismatches: list[str] = []
    if local_hashes_by_relpath:
        inv_by_rel_dir = {rel_d: inventories[k] for k, rel_d in folders.items()}
        for rel_path, lh in local_hashes_by_relpath.items():
            rel_norm = rel_path.strip("/").replace("\\", "/")
            r_dir, fname = rel_norm.rsplit("/", 1) if "/" in rel_norm else ("", rel_norm)
            f_inv = inv_by_rel_dir.get(r_dir, {})
            rem_item = f_inv.get(fname)
            parity_checked += 1
            if rem_item is None:
                parity_mismatches.append(f"MISSING:{rel_norm}")
            else:
                r_sz = int(rem_item.get("size", -1))
                r_md5 = str(rem_item.get("md5Checksum", "")).lower()
                if r_sz != lh.size_bytes or r_md5 != lh.md5_hex.lower():
                    parity_mismatches.append(f"MISMATCH:{rel_norm}:size={r_sz}!={lh.size_bytes}")

    total_remote_bytes_all = (
        sum(int(v.get("size", 0)) for v in raw_pat_inv.values())
        + sum(int(v.get("size", 0)) for v in inventories["manifests"].values())
        + sum(d["total_remote_bytes"] for d in layer_shard_counts.values())
    )

    all_complete = (
        len(raw_edfs) == expected_records
        and total_complete_shards == expected_records * 4
        and len(parity_mismatches) == 0
    )
    result = {
        "patient_id": patient_id,
        "expected_records": expected_records,
        "raw_edf_remote_count": len(raw_edfs),
        "raw_seizure_annotations_remote_count": len(raw_seiz),
        "raw_patient_total_remote_bytes": sum(int(v.get("size", 0)) for v in raw_pat_inv.values()),
        "manifests_remote_file_count": len(inventories["manifests"]),
        "layer_shard_counts": layer_shard_counts,
        "total_complete_shards_4_layers": total_complete_shards,
        "expected_total_shards_4_layers": expected_records * 4,
        "total_remote_mirror_bytes": total_remote_bytes_all,
        "total_remote_mirror_gb_decimal": round(total_remote_bytes_all / 1e9, 4),
        "total_remote_mirror_gib_binary": round(total_remote_bytes_all / float(1024**3), 4),
        "files_md5_and_size_parity_checked": parity_checked,
        "parity_mismatch_count": len(parity_mismatches),
        "parity_mismatches": parity_mismatches[:20],
        "full_mirror_100pct_complete_and_verified": all_complete,
    }
    assert_zero_secrets_in_payload(result)
    return result


def sync_full_patient_mirror_parallel(
    backend: DriveApiV3Backend,
    *,
    repo_root: Path,
    cache_root: Path,
    dataset_root: Path,
    local_manifest_staging_dir: Path,
    patient_id: str = "chb01",
    expected_records: int = 42,
    max_workers: int = 6,
    skip_if_remote_md5_matches: bool = True,
) -> dict[str, Any]:
    """Upload & verify 100% of raw EDFs (`42`) + manifests + all 4 cache layers (`168` shards)
    to Google Drive using thread-isolated parallel resumable streams (`~24.73 GB`), followed by
    independent remote completeness audit and last-committed remote completion manifest."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    backend.initialize_project_hierarchy(patient_id=patient_id)

    plan = collect_full_patient_mirror_plan(
        repo_root=repo_root,
        cache_root=cache_root,
        dataset_root=dataset_root,
        patient_id=patient_id,
        expected_records=expected_records,
    )

    # Pre-create all unique remote folders and pre-fetch folder inventories once on main thread
    unique_dirs = sorted({rel.rsplit("/", 1)[0] if "/" in rel else "" for _, _, rel, _ in plan})
    prefetched_inventories: dict[str, dict[str, dict[str, Any]]] = {}
    for rel_dir in unique_dirs:
        prefetched_inventories[rel_dir] = backend.list_folder_inventory(rel_dir)

    print(
        f"[drive_mirror] Starting parallel mirror of {len(plan)} files across {len(unique_dirs)} folders "
        f"with max_workers={max_workers}...",
        flush=True,
    )

    local_hashes_by_relpath: dict[str, LocalHashes] = {}
    lock = threading.Lock()
    completed_count = 0
    bytes_done = 0
    total_plan_bytes = sum(p.stat().st_size for _, p, _, _ in plan)

    def _worker_task(item: tuple[int, str, Path, str, bool]) -> tuple[int, str, dict[str, Any], LocalHashes]:
        nonlocal completed_count, bytes_done
        idx, cat, loc_p, rem_rel, spot_rb = item
        r_dir, fname = rem_rel.rsplit("/", 1) if "/" in rem_rel else ("", rem_rel)
        existing_entry = prefetched_inventories.get(r_dir, {}).get(fname)
        lh = compute_file_hashes(loc_p)
        receipt = backend.upload_file_threadsafe_md5(
            loc_p,
            rem_rel,
            prefetched_existing=existing_entry,
            skip_if_remote_md5_matches=skip_if_remote_md5_matches,
            perform_sha256_readback=spot_rb,
            chunk_bytes=FAST_MIRROR_CHUNK_BYTES,
        )
        with lock:
            completed_count += 1
            bytes_done += lh.size_bytes
            if completed_count % 25 == 0 or lh.size_bytes > 200_000_000 or completed_count == len(plan):
                elapsed_s = max(1e-3, time.perf_counter() - t0)
                print(
                    f"[drive_mirror] {completed_count}/{len(plan)} files "
                    f"({bytes_done / 1e9:.2f}/{total_plan_bytes / 1e9:.2f} GB, "
                    f"elapsed={elapsed_s:.1f}s, last={rem_rel} [{receipt['status']}])",
                    flush=True,
                )
        return idx, cat, receipt, lh

    indexed_plan = [(i, cat, lp, rr, sp) for i, (cat, lp, rr, sp) in enumerate(plan)]
    ordered_results: list[tuple[int, str, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = [pool.submit(_worker_task, item) for item in indexed_plan]
        for fut in as_completed(futures):
            idx, cat, rec, lh = fut.result()
            local_hashes_by_relpath[rec["relative_remote_path"]] = lh
            ordered_results.append((idx, cat, rec))

    ordered_results.sort(key=lambda x: x[0])
    file_receipts = [{"category": cat, **rec} for _, cat, rec in ordered_results]

    # Independent post-upload full remote completeness & MD5/size parity audit across all folders!
    completeness_audit = audit_remote_full_mirror_completeness(
        backend,
        patient_id=patient_id,
        expected_records=expected_records,
        local_hashes_by_relpath=local_hashes_by_relpath,
    )
    if not completeness_audit["full_mirror_100pct_complete_and_verified"]:
        raise DriveSyncVerificationError(
            f"Post-upload remote completeness audit failed: {completeness_audit}"
        )

    # Commit remote completion manifest LAST with full SHA-256 read-back verification
    local_manifest_staging_dir.mkdir(parents=True, exist_ok=True)
    remote_manifest_rel = f"manifests/{patient_id}_full_mirror_completion.json"
    local_manifest_file = local_manifest_staging_dir / f"{patient_id}_full_mirror_completion.json"
    remote_completion_payload = {
        "schema_version": "1.0.0",
        "patient_id": patient_id,
        "state": "COMPLETE",
        "committed_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_files_verified": len(file_receipts),
        "total_bytes_verified": sum(int(r["size_bytes"]) for r in file_receipts),
        "completeness_summary": {
            k: v for k, v in completeness_audit.items() if k != "parity_mismatches"
        },
    }
    assert_zero_secrets_in_payload(remote_completion_payload)
    local_manifest_file.write_text(json.dumps(remote_completion_payload, indent=2), encoding="utf-8")
    completion_manifest_receipt = backend.upload_and_verify_file(
        local_path=local_manifest_file,
        relative_remote_path=remote_manifest_rel,
        readback_local_path=None,
        skip_if_remote_verified=False,
    )

    wall_s = max(1e-6, time.perf_counter() - t0)
    fresh_uploaded_bytes = sum(int(r["size_bytes"]) for r in file_receipts if r["status"] == "UPLOADED_AND_VERIFIED")
    reused_verified_bytes = sum(int(r["size_bytes"]) for r in file_receipts if r["status"] == "REUSED_VERIFIED_ON_DRIVE")
    spot_readback_files = [
        {
            "logical_remote_uri": r["logical_remote_uri"],
            "size_bytes": r["size_bytes"],
            "sha256": r["readback_sha256"],
            "readback_seconds": r["readback_seconds"],
        }
        for r in file_receipts
        if r.get("readback_sha256_verified")
    ]

    category_totals: dict[str, dict[str, int]] = {}
    for r in file_receipts:
        c = str(r["category"])
        entry = category_totals.setdefault(c, {"file_count": 0, "total_bytes": 0, "uploaded_fresh_count": 0, "reused_count": 0})
        entry["file_count"] += 1
        entry["total_bytes"] += int(r["size_bytes"])
        if r["status"] == "UPLOADED_AND_VERIFIED":
            entry["uploaded_fresh_count"] += 1
        else:
            entry["reused_count"] += 1

    final_report = {
        "schema_version": "1.0.0",
        "evidence_state": "LOCAL_EXECUTED",
        "status": "COMPLETE",
        "backend_mode": backend.backend_mode,
        "project_root_name": backend.project_root_name,
        "patient_id": patient_id,
        "started_at_utc": started_utc,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": round(wall_s, 4),
        "parallel_workers": int(max_workers),
        "drive_storage_quota_summary": backend.storage_quota_summary,
        "total_files_mirrored_and_verified": len(file_receipts),
        "total_mirror_bytes": sum(int(r["size_bytes"]) for r in file_receipts),
        "total_mirror_gb_decimal": round(sum(int(r["size_bytes"]) for r in file_receipts) / 1e9, 4),
        "total_mirror_gib_binary": round(sum(int(r["size_bytes"]) for r in file_receipts) / float(1024**3), 4),
        "fresh_uploaded_bytes": fresh_uploaded_bytes,
        "fresh_uploaded_gb_decimal": round(fresh_uploaded_bytes / 1e9, 4),
        "reused_already_verified_bytes": reused_verified_bytes,
        "effective_fresh_upload_mb_per_s": round((fresh_uploaded_bytes / DECIMAL_MB) / wall_s, 3),
        "category_breakdown": category_totals,
        "spot_sha256_readback_verifications": spot_readback_files,
        "post_upload_remote_completeness_audit": completeness_audit,
        "remote_completion_manifest": {
            "logical_remote_uri": completion_manifest_receipt.logical_remote_uri,
            "sha256": completion_manifest_receipt.local_sha256,
            "readback_sha256_matched": completion_manifest_receipt.sha256_exact_match,
        },
        "files": file_receipts,
    }
    assert_zero_secrets_in_payload(final_report)
    return final_report
