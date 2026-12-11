"""In-loop periodic durable checkpoint & streaming-inference chunk synchronization (Phase 03.1).

Supports dual durable targets:
  1. Filesystem / mounted Google Drive mirror (`durable_sync_dir: Path`, e.g.,
     `/content/drive/MyDrive/EEG_Research/experiments/<exp_id>/fold_<f>_seed_<s>`) using
     atomic `.part.<pid>.<nonce>` staging -> `flush()` + `os.fsync()` -> `os.replace()` ->
     post-write SHA-256 read-back verification.
  2. Optional pluggable `DriveApiV3Backend` (`src.preprocessing.drive_sync.DriveApiV3Backend`)
     for headless Colab CLI VMs without FUSE `/content/drive`, syncing directly to
     `gdrive://EEG_Research/experiments/<exp_id>/fold_<f>_seed_<s>` with MD5/size + read-back
     SHA-256 verification.

Two-Phase Verified Durability Rules:
  - Training checkpoints: upload `.pt` + `.sha256.json` FIRST -> verify post-upload SHA-256 ->
    commit `latest_manifest.json` (or `best_manifest.json`) LAST -> ONLY THEN prune remote
    generations older than `keep_remote_generations >= 2`.
  - Streaming inference chunks: upload `chunks/<role>__<record_id>.jsonl` + post-upload SHA-256
    FIRST -> commit `chunks/<role>__<record_id>.jsonl.sha256.json` LAST.
  - Merged predictions: upload `predictions.csv`, `predictions.jsonl`, `predictions.npz` +
    post-upload SHA-256 FIRST -> commit `predictions_manifest.sha256.json` LAST.
  - Auto-restore on `resume=True`: pulls verified artifacts into an empty/wiped local directory,
    falling back across `>= 2` remote generations if the newest remote `.pt` is corrupted!
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid
from typing import Any, Mapping

import torch

from src.training.checkpoints import (
    GenerationCheckpointManager,
    TrainingCheckpointContract,
    checkpoint_sha256_sidecar_path,
    verify_checkpoint_integrity,
)

_GEN_RE = re.compile(r"^gen_(\d+)\.pt$")
_BEST_GEN_RE = re.compile(r"^best_gen_(\d+)\.pt$")


class DurableSyncError(RuntimeError):
    """Raised when durable upload, post-upload checksum verification, or remote restore fails."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_file_atomic_verified(src: Path, dst: Path) -> tuple[str, int]:
    """Atomically stage via `.part.<pid>.<nonce>`, fsync, rename, and read-back verify SHA-256."""
    if not src.is_file():
        raise FileNotFoundError(f"Source file for durable sync does not exist: {src}")
    local_sha = _sha256_file(src)
    local_size = int(src.stat().st_size)

    dst.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex[:8]
    tmp = dst.with_name(f"{dst.name}.part.{os.getpid()}.{nonce}")
    try:
        with src.open("rb") as rfh, tmp.open("wb") as wfh:
            while True:
                blk = rfh.read(1024 * 1024)
                if not blk:
                    break
                wfh.write(blk)
            wfh.flush()
            os.fsync(wfh.fileno())

        # Post-stage SHA-256 verification BEFORE atomic promote!
        staged_size = int(tmp.stat().st_size)
        staged_sha = _sha256_file(tmp)
        if staged_size != local_size or staged_sha != local_sha:
            raise DurableSyncError(
                f"Staged durable copy verification failed for '{dst.name}': "
                f"size={staged_size}/{local_size}, sha256={staged_sha}/{local_sha}."
            )
        os.replace(tmp, dst)

        # Post-commit read-back verification on destination.
        final_size = int(dst.stat().st_size)
        final_sha = _sha256_file(dst)
        if final_size != local_size or final_sha != local_sha:
            raise DurableSyncError(
                f"Post-commit read-back verification failed for '{dst.name}'."
            )
        return final_sha, final_size
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class DurableCloudSyncManager:
    """Two-phase verified periodic sync & crash-safe restore manager for filesystem or Drive v3."""

    def __init__(
        self,
        *,
        durable_sync_dir: Path | str | None = None,
        drive_backend: Any | None = None,
        remote_rel_dir: str = "",
        keep_remote_generations: int = 2,
    ) -> None:
        if durable_sync_dir is None and drive_backend is None:
            raise ValueError("Provide at least one of durable_sync_dir or drive_backend.")
        if int(keep_remote_generations) < 2:
            raise ValueError(
                f"keep_remote_generations must be >= 2 (latest + previous), got {keep_remote_generations}."
            )
        self.durable_sync_dir: Path | None = (
            None if durable_sync_dir is None else Path(durable_sync_dir)
        )
        self.drive_backend = drive_backend
        self.remote_rel_dir = str(remote_rel_dir).strip("/").replace("\\", "/")
        self.keep_remote_generations = int(keep_remote_generations)
        if self.durable_sync_dir is not None:
            self.durable_sync_dir.mkdir(parents=True, exist_ok=True)

        self.sync_events: list[dict[str, Any]] = []

    @property
    def backend_mode(self) -> str:
        modes: list[str] = []
        if self.durable_sync_dir is not None:
            modes.append("filesystem_atomic_mirror")
        if self.drive_backend is not None:
            modes.append(str(getattr(self.drive_backend, "backend_mode", "drive_api_v3")))
        return "+".join(modes)

    def _remote_rel(self, rel_path: str) -> str:
        norm = str(rel_path).strip("/").replace("\\", "/")
        return f"{self.remote_rel_dir}/{norm}" if self.remote_rel_dir else norm

    def sync_file_verified(
        self,
        local_path: Path | str,
        rel_path: str,
        *,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Upload one file atomically and verify post-upload SHA-256 on every configured backend."""
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Cannot sync missing file: {src}")
        local_sha = _sha256_file(src)
        local_size = int(src.stat().st_size)
        if expected_sha256 is not None and local_sha.lower() != str(expected_sha256).lower():
            raise DurableSyncError(
                f"Local file '{src.name}' SHA-256 ({local_sha}) != expected ({expected_sha256})."
            )

        t0 = time.perf_counter()
        rel_norm = str(rel_path).strip("/").replace("\\", "/")
        backends_verified: list[str] = []

        if self.durable_sync_dir is not None:
            dst = self.durable_sync_dir / rel_norm
            rem_sha, rem_size = _copy_file_atomic_verified(src, dst)
            if rem_sha != local_sha or rem_size != local_size:
                raise DurableSyncError(f"Mirror checksum mismatch for '{rel_norm}'.")
            backends_verified.append("filesystem_atomic_mirror")

        if self.drive_backend is not None:
            full_rel = self._remote_rel(rel_norm)
            if hasattr(self.drive_backend, "upload_and_verify_file"):
                receipt = self.drive_backend.upload_and_verify_file(
                    src,
                    full_rel,
                    skip_if_remote_verified=True,
                )
                if not getattr(receipt, "sha256_exact_match", False):
                    raise DurableSyncError(
                        f"Drive backend SHA-256 verification failed for '{full_rel}'."
                    )
            elif hasattr(self.drive_backend, "upload_file_threadsafe_md5"):
                receipt_d = self.drive_backend.upload_file_threadsafe_md5(
                    src,
                    full_rel,
                    perform_sha256_readback=True,
                )
                if not receipt_d.get("readback_sha256_verified", False):
                    raise DurableSyncError(
                        f"Drive backend read-back SHA-256 failed for '{full_rel}'."
                    )
            else:
                raise DurableSyncError("Configured drive_backend lacks supported upload method.")
            backends_verified.append(str(getattr(self.drive_backend, "backend_mode", "drive_api_v3")))

        return {
            "rel_path": rel_norm,
            "sha256": local_sha,
            "byte_size": local_size,
            "verified": True,
            "backends": backends_verified,
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "synced_utc": datetime.now(timezone.utc).isoformat(),
        }

    def _prune_old_remote_generations(self, keep_ids: set[int]) -> list[str]:
        """Prune remote generation checkpoints strictly older than `keep_ids` (keeping >= 2)."""
        if len(keep_ids) < self.keep_remote_generations:
            return []
        min_keep = min(keep_ids)
        pruned: list[str] = []

        if self.durable_sync_dir is not None:
            rem_ckpt_dir = self.durable_sync_dir / "checkpoints"
            if rem_ckpt_dir.is_dir():
                for entry in list(rem_ckpt_dir.iterdir()):
                    m = _GEN_RE.match(entry.name)
                    if m:
                        gid = int(m.group(1))
                        if gid not in keep_ids and gid < min_keep:
                            entry.unlink(missing_ok=True)
                            checkpoint_sha256_sidecar_path(entry).unlink(missing_ok=True)
                            pruned.append(entry.name)

        if self.drive_backend is not None and hasattr(self.drive_backend, "list_folder_inventory"):
            rem_dir = self._remote_rel("checkpoints")
            inv = self.drive_backend.list_folder_inventory(rem_dir)
            drive_svc = getattr(self.drive_backend, "_drive", None)
            if drive_svc is not None:
                for fname, meta in inv.items():
                    m = _GEN_RE.match(fname)
                    if m:
                        gid = int(m.group(1))
                        if gid not in keep_ids and gid < min_keep:
                            fid = str(meta.get("id", ""))
                            if fid:
                                drive_svc.files().delete(fileId=fid).execute()
                                pruned.append(fname)
                            sc_meta = inv.get(f"{fname}.sha256.json")
                            if isinstance(sc_meta, Mapping) and sc_meta.get("id"):
                                drive_svc.files().delete(fileId=str(sc_meta["id"])).execute()
        return sorted(set(pruned))

    def sync_training_generation(
        self,
        *,
        checkpoint_path: Path,
        sidecar_path: Path,
        latest_manifest_path: Path,
        generation_id: int,
        kept_generation_ids: list[int],
    ) -> dict[str, Any]:
        """Two-phase verified generation sync: payload+sidecar FIRST, latest_manifest LAST, prune AFTER."""
        ckpt_rec = self.sync_file_verified(checkpoint_path, f"checkpoints/{checkpoint_path.name}")
        sc_rec = self.sync_file_verified(sidecar_path, f"checkpoints/{sidecar_path.name}")
        # Commit latest_manifest.json LAST only after payload + sidecar pass remote verification!
        man_rec = self.sync_file_verified(
            latest_manifest_path,
            f"checkpoints/{latest_manifest_path.name}",
        )

        # Prune remote generations ONLY AFTER new generation & manifest are verified!
        keep_ids = {int(g) for g in kept_generation_ids}
        keep_ids.add(int(generation_id))
        pruned = self._prune_old_remote_generations(keep_ids)

        event = {
            "kind": "training_generation",
            "generation_id": int(generation_id),
            "checkpoint": ckpt_rec,
            "sidecar": sc_rec,
            "manifest": man_rec,
            "pruned_remote": pruned,
        }
        self.sync_events.append(event)
        return event

    def _prune_old_remote_best_generations(self, keep_ids: set[int]) -> list[str]:
        """Prune remote best generation checkpoints strictly older than `keep_ids` (keeping >= 2)."""
        if len(keep_ids) < self.keep_remote_generations:
            return []
        min_keep = min(keep_ids)
        pruned: list[str] = []

        if self.durable_sync_dir is not None:
            rem_ckpt_dir = self.durable_sync_dir / "checkpoints"
            if rem_ckpt_dir.is_dir():
                for entry in list(rem_ckpt_dir.iterdir()):
                    m = _BEST_GEN_RE.match(entry.name)
                    if m:
                        gid = int(m.group(1))
                        if gid not in keep_ids and gid < min_keep:
                            entry.unlink(missing_ok=True)
                            checkpoint_sha256_sidecar_path(entry).unlink(missing_ok=True)
                            pruned.append(entry.name)

        if self.drive_backend is not None and hasattr(self.drive_backend, "list_folder_inventory"):
            rem_dir = self._remote_rel("checkpoints")
            inv = self.drive_backend.list_folder_inventory(rem_dir)
            drive_svc = getattr(self.drive_backend, "_drive", None)
            if drive_svc is not None:
                for fname, meta in inv.items():
                    m = _BEST_GEN_RE.match(fname)
                    if m:
                        gid = int(m.group(1))
                        if gid not in keep_ids and gid < min_keep:
                            fid = str(meta.get("id", ""))
                            if fid:
                                drive_svc.files().delete(fileId=fid).execute()
                                pruned.append(fname)
                            sc_meta = inv.get(f"{fname}.sha256.json")
                            if isinstance(sc_meta, Mapping) and sc_meta.get("id"):
                                drive_svc.files().delete(fileId=str(sc_meta["id"])).execute()
        return sorted(set(pruned))

    def sync_best_inner_val(
        self,
        *,
        best_checkpoint_path: Path,
        best_sidecar_path: Path,
        best_manifest_path: Path,
        active_best_path: Path | None = None,
        active_best_sidecar_path: Path | None = None,
        kept_best_generation_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Generation-backed two-phase verified best sync (Task P04.01).

        Strict upload order preventing mid-upload corruption from overwriting previous best:
          1. `best_gen_XXXXXX.pt` + `.sha256.json` FIRST (post-upload SHA-256 verified)
          2. `best_inner_val.pt` + `.sha256.json` SECOND (backward CLI compatibility)
          3. `best_manifest.json` LAST (atomic commit pointer)
          4. Prune remote `best_gen_*.pt` older than `keep_remote_generations >= 2` ONLY AFTER.
        """
        best_manifest_data: dict[str, Any] = {}
        if best_manifest_path.is_file():
            try:
                parsed = json.loads(best_manifest_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    best_manifest_data = parsed
            except (OSError, json.JSONDecodeError):
                best_manifest_data = {}

        gen_path = active_best_path
        gen_sc_path = active_best_sidecar_path
        if gen_path is None:
            active_fname = best_manifest_data.get("active_best_file")
            if isinstance(active_fname, str) and active_fname:
                cand = best_checkpoint_path.parent / active_fname
                if cand.is_file():
                    gen_path = cand
                    gen_sc_path = checkpoint_sha256_sidecar_path(cand)

        gen_ckpt_rec: dict[str, Any] | None = None
        gen_sc_rec: dict[str, Any] | None = None
        if gen_path is not None and gen_path.is_file():
            gen_ckpt_rec = self.sync_file_verified(gen_path, f"checkpoints/{gen_path.name}")
            resolved_sc = gen_sc_path if gen_sc_path is not None else checkpoint_sha256_sidecar_path(gen_path)
            if resolved_sc.is_file():
                gen_sc_rec = self.sync_file_verified(resolved_sc, f"checkpoints/{resolved_sc.name}")

        ckpt_rec = self.sync_file_verified(
            best_checkpoint_path,
            f"checkpoints/{best_checkpoint_path.name}",
        )
        sc_rec = self.sync_file_verified(
            best_sidecar_path,
            f"checkpoints/{best_sidecar_path.name}",
        )
        # Commit best_manifest.json LAST after generation + alias payloads & sidecars verify!
        man_rec = self.sync_file_verified(
            best_manifest_path,
            f"checkpoints/{best_manifest_path.name}",
        )

        keep_ids: set[int] = set()
        if kept_best_generation_ids is not None:
            keep_ids.update(int(g) for g in kept_best_generation_ids)
        for entry in best_manifest_data.get("kept_best_generations", []):
            if isinstance(entry, Mapping) and isinstance(entry.get("generation_id"), int):
                keep_ids.add(int(entry["generation_id"]))
        raw_active_gid = best_manifest_data.get("active_best_generation_id")
        if isinstance(raw_active_gid, int):
            keep_ids.add(int(raw_active_gid))
        pruned_best = self._prune_old_remote_best_generations(keep_ids) if keep_ids else []

        event = {
            "kind": "best_inner_val",
            "active_best_checkpoint": gen_ckpt_rec,
            "active_best_sidecar": gen_sc_rec,
            "checkpoint": ckpt_rec,
            "sidecar": sc_rec,
            "manifest": man_rec,
            "pruned_remote_best": pruned_best,
        }
        self.sync_events.append(event)
        return event

    def sync_training_summary(
        self,
        summary_path: Path,
        *,
        effective_config_path: Path | None = None,
    ) -> dict[str, Any]:
        """Sync training_summary.json (and optional effective_config.yaml) with verification."""
        synced: dict[str, Any] = {}
        if effective_config_path is not None and effective_config_path.is_file():
            synced["effective_config"] = self.sync_file_verified(
                effective_config_path,
                effective_config_path.name,
            )
        synced["training_summary"] = self.sync_file_verified(summary_path, summary_path.name)
        event = {"kind": "training_summary", **synced}
        self.sync_events.append(event)
        return event

    def _list_remote_files(self, rel_subdir: str) -> list[str]:
        names: set[str] = set()
        if self.durable_sync_dir is not None:
            d = self.durable_sync_dir / rel_subdir if rel_subdir else self.durable_sync_dir
            if d.is_dir():
                for item in d.iterdir():
                    if item.is_file():
                        names.add(item.name)
        if self.drive_backend is not None and hasattr(self.drive_backend, "list_folder_inventory"):
            inv = self.drive_backend.list_folder_inventory(self._remote_rel(rel_subdir))
            names.update(str(k) for k in inv.keys())
        return sorted(names)

    def _pull_remote_file(self, rel_path: str, local_dst: Path) -> bool:
        """Download/copy one file from durable target into `local_dst` atomically."""
        rel_norm = str(rel_path).strip("/").replace("\\", "/")
        if self.durable_sync_dir is not None:
            src = self.durable_sync_dir / rel_norm
            if src.is_file():
                _copy_file_atomic_verified(src, local_dst)
                return True
        if self.drive_backend is not None and hasattr(self.drive_backend, "download_and_verify_file"):
            try:
                self.drive_backend.download_and_verify_file(
                    self._remote_rel(rel_norm),
                    local_dst,
                )
                return True
            except FileNotFoundError:
                return False
        return False

    def restore_training_checkpoints(self, local_checkpoints_dir: Path | str) -> dict[str, Any]:
        """Pull verified remote checkpoints & manifests into local dir, falling back across >=2 gens."""
        dst_dir = Path(local_checkpoints_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        remote_files = self._list_remote_files("checkpoints")
        if not remote_files:
            return {
                "restored": False,
                "reason": "no_remote_checkpoints_found",
                "valid_generations_restored": [],
                "corrupt_remote_generations": [],
                "fell_back_to_previous_remote": False,
            }

        # Pull manifests & best_inner_val first (record any pull error cleanly; generation check below is strict).
        meta_pull_warnings: list[dict[str, str]] = []
        for meta_name in ("latest_manifest.json", "best_manifest.json", "best_inner_val.pt.sha256.json", "best_inner_val.pt"):
            if meta_name in remote_files:
                try:
                    self._pull_remote_file(f"checkpoints/{meta_name}", dst_dir / meta_name)
                except (OSError, DurableSyncError, RuntimeError) as exc:
                    meta_pull_warnings.append({"file": meta_name, "error": f"{type(exc).__name__}: {exc}"})

        # Identify candidate generation IDs newest -> oldest from manifest + remote directory listing.
        gen_ids_ordered: list[int] = []
        seen: set[int] = set()
        lm_path = dst_dir / "latest_manifest.json"
        if lm_path.is_file():
            try:
                lm = json.loads(lm_path.read_text(encoding="utf-8"))
                for entry in sorted(
                    lm.get("generations", []),
                    key=lambda e: int(e.get("generation_id", 0)) if isinstance(e, Mapping) else 0,
                    reverse=True,
                ):
                    if isinstance(entry, Mapping) and isinstance(entry.get("generation_id"), int):
                        gid = int(entry["generation_id"])
                        if gid not in seen:
                            seen.add(gid)
                            gen_ids_ordered.append(gid)
            except (OSError, json.JSONDecodeError) as exc:
                meta_pull_warnings.append({"file": "latest_manifest.json", "error": f"{type(exc).__name__}: {exc}"})

        for fname in remote_files:
            m = _GEN_RE.match(fname)
            if m:
                gid = int(m.group(1))
                if gid not in seen:
                    seen.add(gid)
                    gen_ids_ordered.append(gid)
        gen_ids_ordered = sorted(set(gen_ids_ordered), reverse=True)

        valid_gens: list[int] = []
        corrupt_gens: list[dict[str, Any]] = []
        for idx, gid in enumerate(gen_ids_ordered):
            pt_name = f"gen_{gid:06d}.pt"
            sc_name = f"{pt_name}.sha256.json"
            local_pt = dst_dir / pt_name
            local_sc = dst_dir / sc_name
            try:
                got_sc = self._pull_remote_file(f"checkpoints/{sc_name}", local_sc)
                got_pt = self._pull_remote_file(f"checkpoints/{pt_name}", local_pt)
                if not (got_sc and got_pt):
                    raise FileNotFoundError(f"Incomplete remote generation {gid} (pt={got_pt}, sc={got_sc}).")
                verify_checkpoint_integrity(local_pt)
                raw = torch.load(local_pt, map_location="cpu", weights_only=True)
                if not isinstance(raw, Mapping):
                    raise DurableSyncError("Restored checkpoint payload is not a mapping.")
                TrainingCheckpointContract.from_payload(raw)
                valid_gens.append(gid)
            except Exception as exc:
                local_pt.unlink(missing_ok=True)
                local_sc.unlink(missing_ok=True)
                corrupt_gens.append({"generation_id": gid, "error": f"{type(exc).__name__}: {exc}"})

        # Pull generation-backed best_gen_XXXXXX.pt + sidecars newest -> oldest and verify!
        best_gen_ids_ordered: list[int] = []
        seen_best: set[int] = set()
        bm_path = dst_dir / "best_manifest.json"
        if bm_path.is_file():
            try:
                bm = json.loads(bm_path.read_text(encoding="utf-8"))
                raw_active = bm.get("active_best_generation_id")
                if isinstance(raw_active, int) and raw_active not in seen_best:
                    seen_best.add(raw_active)
                    best_gen_ids_ordered.append(raw_active)
                for entry in sorted(
                    bm.get("kept_best_generations", []),
                    key=lambda e: int(e.get("generation_id", 0)) if isinstance(e, Mapping) else 0,
                    reverse=True,
                ):
                    if isinstance(entry, Mapping) and isinstance(entry.get("generation_id"), int):
                        bgid = int(entry["generation_id"])
                        if bgid not in seen_best:
                            seen_best.add(bgid)
                            best_gen_ids_ordered.append(bgid)
            except (OSError, json.JSONDecodeError) as exc:
                meta_pull_warnings.append({"file": "best_manifest.json", "error": f"{type(exc).__name__}: {exc}"})

        for fname in remote_files:
            m = _BEST_GEN_RE.match(fname)
            if m:
                bgid = int(m.group(1))
                if bgid not in seen_best:
                    seen_best.add(bgid)
                    best_gen_ids_ordered.append(bgid)
        best_gen_ids_ordered = sorted(set(best_gen_ids_ordered), reverse=True)

        valid_best_gens: list[int] = []
        corrupt_best_gens: list[dict[str, Any]] = []
        for bgid in best_gen_ids_ordered:
            bpt_name = f"best_gen_{bgid:06d}.pt"
            bsc_name = f"{bpt_name}.sha256.json"
            local_bpt = dst_dir / bpt_name
            local_bsc = dst_dir / bsc_name
            try:
                got_bsc = self._pull_remote_file(f"checkpoints/{bsc_name}", local_bsc)
                got_bpt = self._pull_remote_file(f"checkpoints/{bpt_name}", local_bpt)
                if not (got_bsc and got_bpt):
                    raise FileNotFoundError(
                        f"Incomplete remote best generation {bgid} (pt={got_bpt}, sc={got_bsc})."
                    )
                verify_checkpoint_integrity(local_bpt)
                raw_best = torch.load(local_bpt, map_location="cpu", weights_only=True)
                if not isinstance(raw_best, Mapping):
                    raise DurableSyncError("Restored best checkpoint payload is not a mapping.")
                TrainingCheckpointContract.from_payload(raw_best)
                valid_best_gens.append(bgid)
            except Exception as exc:
                local_bpt.unlink(missing_ok=True)
                local_bsc.unlink(missing_ok=True)
                corrupt_best_gens.append({"generation_id": bgid, "error": f"{type(exc).__name__}: {exc}"})

        # Resolve latest valid best checkpoint and automatically repair `best_inner_val.pt` alias if corrupted!
        best_ok = False
        active_best_file: str | None = None
        best_fell_back = False
        try:
            resolved_best = GenerationCheckpointManager(dst_dir).resolve_latest_valid_best_checkpoint(
                repair_alias=True
            )
            if resolved_best is not None:
                best_ok = True
                active_best_file = Path(resolved_best["path"]).name
                best_fell_back = bool(resolved_best["fell_back_from_corrupt"]) or (
                    len(valid_best_gens) > 0 and len(corrupt_best_gens) > 0
                )
        except Exception:
            best_pt = dst_dir / "best_inner_val.pt"
            best_pt.unlink(missing_ok=True)
            best_ok = False

        return {
            "restored": len(valid_gens) > 0 or best_ok,
            "backend_mode": self.backend_mode,
            "valid_generations_restored": valid_gens,
            "corrupt_remote_generations": corrupt_gens,
            "fell_back_to_previous_remote": len(valid_gens) > 0 and len(corrupt_gens) > 0,
            "best_inner_val_restored": best_ok,
            "active_best_checkpoint_file": active_best_file,
            "best_valid_generations_restored": valid_best_gens,
            "best_corrupt_remote_generations": corrupt_best_gens,
            "best_fell_back_to_previous_remote": best_fell_back,
            "warnings": meta_pull_warnings,
        }

    def sync_inference_chunk(
        self,
        *,
        chunk_jsonl_path: Path,
        chunk_sidecar_path: Path,
    ) -> dict[str, Any]:
        """Two-phase verified chunk sync: `.jsonl` payload FIRST, `.jsonl.sha256.json` LAST."""
        data_rec = self.sync_file_verified(chunk_jsonl_path, f"chunks/{chunk_jsonl_path.name}")
        sc_rec = self.sync_file_verified(chunk_sidecar_path, f"chunks/{chunk_sidecar_path.name}")
        event = {"kind": "inference_chunk", "chunk": data_rec, "sidecar": sc_rec}
        self.sync_events.append(event)
        return event

    def restore_inference_chunks(self, local_chunks_dir: Path | str) -> dict[str, Any]:
        """Restore verified remote per-record inference chunks into `local_chunks_dir`."""
        dst_dir = Path(local_chunks_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        remote_files = self._list_remote_files("chunks")
        sidecars = [f for f in remote_files if f.endswith(".jsonl.sha256.json")]

        restored_chunks: list[str] = []
        rejected_chunks: list[dict[str, Any]] = []
        for sc_name in sidecars:
            jsonl_name = sc_name[: -len(".sha256.json")]
            if jsonl_name not in remote_files:
                rejected_chunks.append({"chunk": jsonl_name, "error": "missing_remote_jsonl"})
                continue
            local_sc = dst_dir / sc_name
            local_jsonl = dst_dir / jsonl_name
            if local_jsonl.is_file() and local_sc.is_file():
                continue
            try:
                self._pull_remote_file(f"chunks/{sc_name}", local_sc)
                self._pull_remote_file(f"chunks/{jsonl_name}", local_jsonl)
                sc_data = json.loads(local_sc.read_text(encoding="utf-8"))
                exp_sha = str(sc_data.get("sha256", "")).lower()
                exp_bytes = int(sc_data.get("byte_size", -1))
                act_sha = _sha256_file(local_jsonl).lower()
                act_bytes = int(local_jsonl.stat().st_size)
                if act_bytes != exp_bytes or act_sha != exp_sha:
                    raise DurableSyncError(
                        f"Restored chunk checksum mismatch: bytes={act_bytes}/{exp_bytes}, sha={act_sha}/{exp_sha}"
                    )
                restored_chunks.append(jsonl_name)
            except Exception as exc:
                local_jsonl.unlink(missing_ok=True)
                local_sc.unlink(missing_ok=True)
                rejected_chunks.append({"chunk": jsonl_name, "error": f"{type(exc).__name__}: {exc}"})

        return {
            "restored_count": len(restored_chunks),
            "restored_chunks": restored_chunks,
            "rejected_remote_chunks": rejected_chunks,
        }

    def sync_inference_merged(self, output_dir: Path | str) -> dict[str, Any]:
        """Two-phase verified merged prediction sync: csv/jsonl/npz FIRST, manifest LAST."""
        root = Path(output_dir)
        files_synced: dict[str, Any] = {}
        for fname in ("predictions.csv", "predictions.jsonl", "predictions.npz"):
            files_synced[fname] = self.sync_file_verified(root / fname, fname)
        # Commit predictions_manifest.sha256.json LAST!
        files_synced["predictions_manifest.sha256.json"] = self.sync_file_verified(
            root / "predictions_manifest.sha256.json",
            "predictions_manifest.sha256.json",
        )
        event = {"kind": "inference_merged", "files": files_synced}
        self.sync_events.append(event)
        return event

    def sync_inference_status(self, status_path: Path | str) -> dict[str, Any]:
        p = Path(status_path)
        rec = self.sync_file_verified(p, p.name)
        event = {"kind": "inference_status", "status_file": rec}
        self.sync_events.append(event)
        return event
