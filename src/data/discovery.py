"""Portable dataset discovery, canonical record ID assignment, and selective PhysioNet downloads.

Zero hardcoded OS drive letters or patient-specific constants. Resolves local EDF
directories via environment variables (`EEG_DATASET_PATH`) or caller-supplied candidate
roots, assigns deterministic canonical `record_id`s independent of runtime failure order,
and downloads ONLY missing or corrupt files when requested.
"""

from __future__ import annotations

import os
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from src.data.annotations import (
    parse_records_list,
    parse_sha256sums_file,
    parse_summary_file,
    read_edf_binary_header,
)
from src.data.integrity import compute_sha256

PHYSIONET_CHBMIT_BASE_URL: str = "https://physionet.org/files/chbmit/1.0.0"

_NATURAL_CHUNK_RE = re.compile(r"(\d+)")


def natural_edf_sort_key(filename: str) -> tuple[tuple[int, int | str], ...]:
    """Natural alphanumeric sort key so chb01_02.edf < chb01_10.edf < chb01_46.edf."""
    name = Path(filename).name.lower()
    parts = _NATURAL_CHUNK_RE.split(name)
    key: list[tuple[int, int | str]] = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part))
    return tuple(key)


def resolve_candidate_dataset_dirs(
    patient_id: str,
    *,
    explicit_dirs: Sequence[Path | str] | None = None,
    workspace_root: Path | str | None = None,
) -> list[Path]:
    """Return ordered, deduplicated existing directories that may hold patient EDF files."""
    candidates: list[Path] = []
    if explicit_dirs:
        for d in explicit_dirs:
            candidates.append(Path(d))
            candidates.append(Path(d) / patient_id)

    env_dir = os.environ.get("EEG_DATASET_PATH", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
        candidates.append(Path(env_dir) / patient_id)

    root = Path(workspace_root) if workspace_root is not None else Path.cwd()
    candidates.extend(
        [
            root / "EEG dataset" / patient_id,
            root / "EEG dataset",
            root / "data" / patient_id,
            root / "data",
        ]
    )

    seen: set[Path] = set()
    existing: list[Path] = []
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_dir():
            existing.append(resolved)
    return existing


def assign_canonical_record_ids(
    patient_id: str,
    ordered_filenames: Sequence[str],
) -> dict[str, str]:
    """Assign deterministic 1-based canonical record_ids (<patient>_rec_001..) from canonical order."""
    deduped: list[str] = []
    seen: set[str] = set()
    for fname in ordered_filenames:
        base = Path(fname).name
        if base in seen:
            continue
        seen.add(base)
        deduped.append(base)
    return {fname: f"{patient_id}_rec_{idx:03d}" for idx, fname in enumerate(deduped, start=1)}


@dataclass(frozen=True)
class DiscoveredPatientFiles:
    """Resolved local files and canonical ordering for one patient."""

    patient_id: str
    ordered_filenames: tuple[str, ...]
    record_ids: Mapping[str, str]
    edf_paths: Mapping[str, Path]
    missing_filenames: tuple[str, ...]
    extra_local_filenames: tuple[str, ...]
    summary_path: Path | None
    records_path: Path | None
    records_with_seizures_path: Path | None
    sha256sums_path: Path | None
    seizure_annotation_paths: Mapping[str, Path]
    ordering_source: str


def discover_patient_files(
    patient_id: str,
    *,
    search_dirs: Sequence[Path | str] | None = None,
    workspace_root: Path | str | None = None,
    expected_filenames: Sequence[str] | None = None,
    summary_path: Path | str | None = None,
    records_path: Path | str | None = None,
) -> DiscoveredPatientFiles:
    """Discover local EDFs, summary, RECORDS, and seizure files across candidate directories."""
    dirs = resolve_candidate_dataset_dirs(
        patient_id,
        explicit_dirs=search_dirs,
        workspace_root=workspace_root,
    )

    found_edfs: dict[str, Path] = {}
    found_seizure_files: dict[str, Path] = {}
    found_summary: Path | None = Path(summary_path) if summary_path is not None else None
    found_records: Path | None = Path(records_path) if records_path is not None else None
    found_records_sz: Path | None = None
    found_sha256: Path | None = None

    pat_prefix = f"{patient_id.lower()}_"
    summary_target = f"{patient_id.lower()}-summary.txt"

    for directory in dirs:
        for item in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if not item.is_file():
                continue
            low = item.name.lower()
            if low.endswith(".edf") and low.startswith(pat_prefix):
                found_edfs.setdefault(item.name, item)
            elif low.endswith(".edf.seizures") and low.startswith(pat_prefix):
                edf_name = item.name[: -len(".seizures")]
                found_seizure_files.setdefault(edf_name, item)
            elif low == summary_target and found_summary is None:
                found_summary = item
            elif item.name == "RECORDS" and found_records is None:
                found_records = item
            elif item.name == "RECORDS-WITH-SEIZURES" and found_records_sz is None:
                found_records_sz = item
            elif low == "sha256sums.txt" and found_sha256 is None:
                found_sha256 = item

    # Determine canonical file ordering strictly from official metadata when present.
    ordering_source: str
    ordered: list[str]
    if expected_filenames is not None:
        ordered = [Path(f).name for f in expected_filenames]
        ordering_source = "explicit_expected_list"
    elif found_records is not None and found_records.is_file():
        rec_list = parse_records_list(found_records, patient_id=patient_id)
        if rec_list:
            ordered = rec_list
            ordering_source = f"official_RECORDS:{found_records.name}"
        elif found_summary is not None and found_summary.is_file():
            doc = parse_summary_file(found_summary, patient_id=patient_id, strict=False)
            ordered = [e.filename for e in doc.files]
            ordering_source = f"summary:{found_summary.name}"
        else:
            ordered = sorted(found_edfs.keys(), key=natural_edf_sort_key)
            ordering_source = "natural_local_edf_order"
    elif found_summary is not None and found_summary.is_file():
        doc = parse_summary_file(found_summary, patient_id=patient_id, strict=False)
        ordered = [e.filename for e in doc.files]
        ordering_source = f"summary:{found_summary.name}"
    else:
        ordered = sorted(found_edfs.keys(), key=natural_edf_sort_key)
        ordering_source = "natural_local_edf_order"

    record_ids = assign_canonical_record_ids(patient_id, ordered)
    ordered_set = set(ordered)
    missing = tuple(f for f in ordered if f not in found_edfs)
    extra = tuple(sorted((f for f in found_edfs if f not in ordered_set), key=natural_edf_sort_key))

    return DiscoveredPatientFiles(
        patient_id=patient_id,
        ordered_filenames=tuple(ordered),
        record_ids=record_ids,
        edf_paths={f: found_edfs[f] for f in ordered if f in found_edfs},
        missing_filenames=missing,
        extra_local_filenames=extra,
        summary_path=found_summary,
        records_path=found_records,
        records_with_seizures_path=found_records_sz,
        sha256sums_path=found_sha256,
        seizure_annotation_paths=found_seizure_files,
        ordering_source=ordering_source,
    )


def _is_local_edf_valid(edf_path: Path, expected_sha256: str | None = None) -> bool:
    if not edf_path.is_file() or edf_path.stat().st_size < 256:
        return False
    try:
        hdr = read_edf_binary_header(edf_path)
    except Exception:
        return False
    if not hdr.size_matches_header or hdr.n_data_records <= 0:
        return False
    if expected_sha256 is not None:
        actual = compute_sha256(edf_path)
        if actual.lower() != expected_sha256.lower():
            return False
    return True


def download_file_atomic(
    url: str,
    dest_path: Path | str,
    *,
    timeout_s: float = 60.0,
    max_retries: int = 3,
    expected_sha256: str | None = None,
    user_agent: str = "Predict-seizure-Research-Downloader/1.0",
) -> Path:
    """Download a single URL atomically via temporary .part file with optional SHA-256 verification."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(f"{dest.name}.part")

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, part_path.open("wb") as out_fh:
                shutil.copyfileobj(resp, out_fh, length=1024 * 1024)
            if expected_sha256 is not None:
                actual = compute_sha256(part_path)
                if actual.lower() != expected_sha256.lower():
                    raise ValueError(
                        f"SHA-256 mismatch for '{dest.name}': expected {expected_sha256}, got {actual}."
                    )
            os.replace(part_path, dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 5.0))

    raise RuntimeError(f"Failed downloading '{url}' after {max_retries} attempts: {last_err}") from last_err


@dataclass(frozen=True)
class SyncResult:
    """Summary of selective local staging / HTTPS download operations."""

    patient_id: str
    target_dir: Path
    reused_valid: tuple[str, ...]
    staged_from_local: tuple[str, ...]
    downloaded: tuple[str, ...]
    failed: Mapping[str, str]


def ensure_patient_files_available(
    patient_id: str,
    filenames: Iterable[str],
    target_dir: Path | str,
    *,
    local_source_dirs: Sequence[Path | str] = (),
    base_url: str = PHYSIONET_CHBMIT_BASE_URL,
    expected_sha256_map: Mapping[str, str] | None = None,
    allow_download: bool = True,
    timeout_s: float = 60.0,
) -> SyncResult:
    """Reuse valid local files first; selectively download ONLY missing or corrupt EDFs."""
    dest_root = Path(target_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    sha_map = expected_sha256_map or {}

    reused: list[str] = []
    staged: list[str] = []
    downloaded: list[str] = []
    failed: dict[str, str] = {}

    for raw_name in filenames:
        fname = Path(raw_name).name
        dest_file = dest_root / fname
        expected_sha = sha_map.get(fname)
        is_edf = fname.lower().endswith(".edf")

        # 1. Check existing file in destination directory.
        if dest_file.is_file():
            if is_edf and _is_local_edf_valid(dest_file, expected_sha256=expected_sha):
                reused.append(fname)
                continue
            if not is_edf and dest_file.stat().st_size > 0:
                if expected_sha is None or compute_sha256(dest_file).lower() == expected_sha.lower():
                    reused.append(fname)
                    continue

        # 2. Check alternate local staging directories before hitting the network.
        found_local = False
        for src_dir in local_source_dirs:
            cand = Path(src_dir) / fname
            if not cand.is_file():
                continue
            if is_edf and not _is_local_edf_valid(cand, expected_sha256=expected_sha):
                continue
            if not is_edf and expected_sha is not None:
                if compute_sha256(cand).lower() != expected_sha.lower():
                    continue
            shutil.copy2(cand, dest_file)
            staged.append(fname)
            found_local = True
            break
        if found_local:
            continue

        # 3. Selective HTTPS download ONLY for missing or corrupt files.
        if not allow_download:
            failed[fname] = "missing_or_corrupt_and_download_disabled"
            continue

        url = f"{base_url.rstrip('/')}/{patient_id}/{fname}"
        try:
            download_file_atomic(
                url,
                dest_file,
                timeout_s=timeout_s,
                expected_sha256=expected_sha,
            )
            if is_edf and not _is_local_edf_valid(dest_file, expected_sha256=expected_sha):
                dest_file.unlink(missing_ok=True)
                failed[fname] = "downloaded_edf_failed_header_validation"
                continue
            downloaded.append(fname)
        except Exception as exc:
            failed[fname] = str(exc)

    return SyncResult(
        patient_id=patient_id,
        target_dir=dest_root,
        reused_valid=tuple(reused),
        staged_from_local=tuple(staged),
        downloaded=tuple(downloaded),
        failed=failed,
    )


def load_upstream_sha256_map(
    sha256_path: Path | str | None,
    *,
    patient_id: str,
) -> dict[str, str]:
    """Load upstream SHA-256 map if available locally, otherwise return empty dict."""
    if sha256_path is None:
        return {}
    path = Path(sha256_path)
    if not path.is_file():
        return {}
    return parse_sha256sums_file(path, patient_id=patient_id)
