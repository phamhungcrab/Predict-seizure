"""Independent resumable StreamingInferenceEngine emitting the canonical 23-column schema (Task P03.13).

Design invariants:
  1. Completely decoupled from `TrainingEngine`: loads an audited checkpoint via
     `CheckpointMode.MODEL_LOAD` (`verify_checkpoint_integrity` + `torch.load(..., weights_only=True)`),
     verifies `dataset_fingerprint`, `split_fingerprint`, and `fold_id` fail-closed, and restores
     the persisted `fit_train`-only `RobustEntropyNormalizer`.
  2. Strict chronological streaming (`shuffle=False`, ascending `window_start_sample`), `model.eval()`
     and `torch.inference_mode()`, with zero target/oracle leakage into model inputs (`x_temporal`,
     `x_entropy` ONLY).
  3. Preserves all canonical windows chronologically (`sph_mode="countdown"` by default so all
     `interictal`, `preictal`, and `sph` windows remain intact for Phase 04 clinical evaluation).
  4. Resumable per-`(split_role, record_id)` atomic chunk persistence (`.jsonl` + `.sha256.json`)
     with SHA-256 verification on resume, optional `stop_after_records` for interruption testing,
     and final atomic merge into `.csv`, `.jsonl`, `.npz`, and `predictions_manifest.sha256.json`.
  5. Phase 03 strict boundary: emits raw model outputs (`raw_logit`, `raw_prediction`) and canonical
     window metadata ONLY — zero clinical alarm metrics (Sensitivity, FAR/h, TIW, Snyder p-value).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.models import BaseEEGForecastingModel, ModelForwardOutput, build_model_from_config
from src.training.checkpoints import (
    CheckpointMode,
    load_checkpoint_with_mode,
)
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.datasets import (
    BranchMode,
    RepresentationMode,
    RobustEntropyNormalizer,
    SharedRecordTensorCache,
    WindowSampleRef,
    iter_streaming_record_windows,
)
from src.training.identity import (
    ALL_IDENTITY_AXES,
    ArtifactIdentityContract,
    build_inference_identity_contract,
    build_preprocessing_semantic_spec,
    compute_inference_chunk_fingerprints,
    compute_preprocessing_semantic_fingerprint,
)
from src.training.split_reader import (
    CanonicalSplitFold,
    REQUIRED_SPLIT_ROLES,
    compute_fit_train_window_ids_sha256,
)

PREDICTION_SCHEMA_VERSION: str = "1.0.0"

PREDICTION_COLUMNS_23: tuple[str, ...] = (
    "patient_id",
    "branch",
    "model_id",
    "experiment_id",
    "fold_id",
    "split_role",
    "seed",
    "dataset_fingerprint",
    "split_fingerprint",
    "checkpoint_fingerprint",
    "window_id",
    "record_id",
    "segment_id",
    "event_id",
    "window_start_sample",
    "window_end_sample",
    "patient_start_time",
    "window_end_decision_time",
    "continuous_target",
    "label_class",
    "tts",
    "raw_logit",
    "raw_prediction",
)

FORBIDDEN_MODEL_INPUT_KEYS: frozenset[str] = frozenset(
    {"target", "continuous_target", "label", "label_class", "tts", "event_id"}
)


class InferenceContractError(ValueError):
    """Raised on checkpoint/split fingerprint mismatch, missing normalizer, or leakage violation."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_text_atomic(path: Path, text: str) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        data = text.encode("utf-8")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        return hashlib.sha256(data).hexdigest(), len(data)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> tuple[str, int]:
    return _write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _extract_pure_model_inputs(
    chunk: Mapping[str, Any],
    *,
    require_entropy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract strictly (temporal, optional entropy) tensors from chunk['inputs'] with zero target leakage."""
    inputs = chunk.get("inputs")
    if not isinstance(inputs, Mapping):
        raise InferenceContractError("Streaming inference chunk missing 'inputs' mapping.")
    leaked = sorted(set(inputs.keys()) & FORBIDDEN_MODEL_INPUT_KEYS)
    if leaked:
        raise InferenceContractError(
            f"Target/oracle keys leaked into streaming inference model inputs: {leaked}"
        )
    if "temporal" not in inputs:
        raise InferenceContractError("Streaming inference chunk['inputs'] missing 'temporal' tensor.")
    x_temp = inputs["temporal"]
    if not isinstance(x_temp, torch.Tensor):
        raise InferenceContractError("Streaming inference 'temporal' input must be a torch.Tensor.")
    if require_entropy:
        if "entropy" not in inputs:
            raise InferenceContractError(
                "Streaming inference chunk['inputs'] missing 'entropy' tensor when use_entropy=True."
            )
        x_ent = inputs["entropy"]
        if not isinstance(x_ent, torch.Tensor):
            raise InferenceContractError("Streaming inference 'entropy' input must be a torch.Tensor.")
        return x_temp, x_ent
    return x_temp, None


def _float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _csv_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float):
        if math.isnan(val):
            return ""
        return f"{val:.10g}"
    return str(val)


@dataclass(frozen=True)
class StreamingInferenceConfig:
    """Configuration for independent, resumable Phase 03–06 streaming inference."""

    experiment_id: str = "phase03_cnn_bilstm_chb01"
    branch: str = "branch_a"
    model_cfg: dict[str, Any] | None = None
    roles: tuple[str, ...] = ("inner_validation", "calibration", "outer_test")
    batch_size: int = 128
    sph_mode: str = "countdown"  # Retains interictal + preictal + sph chronologically for Phase 04
    use_best_model_state: bool = True
    temporal_array_name: str = "X_multiband"
    representation_mode: str = RepresentationMode.MULTIBAND_128HZ.value
    branch_mode: str = BranchMode.BRANCH_A_OFFLINE.value
    per_window_zscore_on_raw_256hz: bool | None = None
    on_the_fly_256hz_multiband: bool = False
    broadband_decimate_256_to_128hz: bool = False
    temporal_sfreq_hz: float | None = None
    use_entropy: bool | None = None
    entropy_iqr_clip: float | None = None
    filter_causality: str | None = None
    filter_family: str | None = None
    preload_records_to_ram: bool = True
    seed: int = 42
    sync_every_n_records: int = 1
    max_runtime_seconds: float | None = None
    deadline_safety_margin_s: float = 45.0

    def validate(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if not self.roles:
            raise ValueError("roles must contain at least one split role.")
        unknown = [r for r in self.roles if r not in REQUIRED_SPLIT_ROLES]
        if unknown:
            raise ValueError(f"Unknown split roles {unknown}; allowed: {REQUIRED_SPLIT_ROLES}")
        if self.sync_every_n_records < 1:
            raise ValueError(f"sync_every_n_records must be >= 1, got {self.sync_every_n_records}")
        if self.max_runtime_seconds is not None and self.max_runtime_seconds <= 0.0:
            raise ValueError(f"max_runtime_seconds must be > 0, got {self.max_runtime_seconds}")
        if self.deadline_safety_margin_s < 0.0:
            raise ValueError(
                f"deadline_safety_margin_s must be >= 0, got {self.deadline_safety_margin_s}"
            )


class StreamingInferenceEngine:
    """Decoupled chronological streaming inference engine with per-record resumable chunks."""

    def __init__(
        self,
        *,
        config: StreamingInferenceConfig,
        fold: CanonicalSplitFold,
        checkpoint_path: Path | str,
        temporal_layer_dir: Path | str,
        entropy_layer_dir: Path | str | None = None,
        output_dir: Path | str,
        device: str | torch.device = "cpu",
        expected_experiment_id: str | None = None,
        durable_sync_manager: DurableCloudSyncManager | None = None,
        durable_sync_dir: Path | str | None = None,
        shared_record_cache: SharedRecordTensorCache | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.fold = fold
        self.checkpoint_path = Path(checkpoint_path)
        self.temporal_layer_dir = Path(temporal_layer_dir)
        self.entropy_layer_dir: Path | None = None if entropy_layer_dir is None else Path(entropy_layer_dir)
        self.output_dir = Path(output_dir)
        self.chunks_dir = self.output_dir / "chunks"
        self.device = torch.device(device)
        self.expected_experiment_id = expected_experiment_id
        self.shared_record_cache: SharedRecordTensorCache | None = shared_record_cache
        self._effective_record_cache: SharedRecordTensorCache | None = (
            shared_record_cache
            if shared_record_cache is not None
            else (SharedRecordTensorCache() if config.preload_records_to_ram else None)
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

        if durable_sync_manager is not None:
            self.durable_sync: DurableCloudSyncManager | None = durable_sync_manager
        elif durable_sync_dir is not None:
            self.durable_sync = DurableCloudSyncManager(durable_sync_dir=durable_sync_dir)
        else:
            self.durable_sync = None

        self.model: BaseEEGForecastingModel
        self.model_cfg: dict[str, Any]
        self.use_entropy: bool = True
        self.normalizer: RobustEntropyNormalizer | None = None
        self.normalizer_fitted_window_ids_sha256: str = ""
        self.entropy_normalizer_loaded: bool = False
        self.entropy_h2d_tensors_transferred: int = 0
        self.checkpoint_fingerprint: str
        self.checkpoint_meta: dict[str, Any]
        self._load_and_verify_checkpoint()

        if self.use_entropy and self.entropy_layer_dir is None:
            raise InferenceContractError(
                "entropy_layer_dir must be provided for StreamingInferenceEngine when use_entropy=True."
            )

        extra_meta = dict(self.checkpoint_meta.get("extra_metadata") or {})
        ckpt_prep_raw = extra_meta.get("preprocessing_semantic_spec")
        ckpt_prep_spec = ckpt_prep_raw if isinstance(ckpt_prep_raw, Mapping) else {}
        self.preprocessing_semantic_spec: dict[str, Any] = build_preprocessing_semantic_spec(
            branch_mode=self.config.branch_mode,
            filter_causality=(
                self.config.filter_causality
                if self.config.filter_causality is not None
                else ckpt_prep_spec.get("filter_causality")
            ),
            filter_family=(
                self.config.filter_family
                if self.config.filter_family is not None
                else ckpt_prep_spec.get("filter_family")
            ),
            temporal_sfreq_hz=(
                self.config.temporal_sfreq_hz
                if self.config.temporal_sfreq_hz is not None
                else extra_meta.get("temporal_sfreq_hz")
            ),
            representation_mode=self.config.representation_mode,
            temporal_array_name=self.config.temporal_array_name,
            n_bands=int(self.model_cfg.get("n_bands", 5)),
            per_window_zscore_on_raw_256hz=(
                self.config.per_window_zscore_on_raw_256hz
                if self.config.per_window_zscore_on_raw_256hz is not None
                else extra_meta.get("per_window_zscore_on_raw_256hz")
            ),
            on_the_fly_256hz_multiband=bool(
                self.config.on_the_fly_256hz_multiband or extra_meta.get("on_the_fly_256hz_multiband", False)
            ),
            broadband_decimate_256_to_128hz=bool(
                self.config.broadband_decimate_256_to_128hz
                or extra_meta.get("broadband_decimate_256_to_128hz", False)
            ),
            use_entropy=self.use_entropy,
            entropy_iqr_clip=(
                self.config.entropy_iqr_clip
                if self.config.entropy_iqr_clip is not None
                else extra_meta.get("entropy_iqr_clip")
            ),
        )
        self.preprocessing_semantic_fingerprint: str = compute_preprocessing_semantic_fingerprint(
            self.preprocessing_semantic_spec
        )

        self._ordered_tasks: list[tuple[str, str, list[WindowSampleRef]]] = self._build_ordered_tasks()
        self.artifact_identity: ArtifactIdentityContract = build_inference_identity_contract(
            fold=self.fold,
            config=self.config,
            checkpoint_meta=self.checkpoint_meta,
            model_cfg=self.model_cfg,
            temporal_layer_dir=self.temporal_layer_dir,
            entropy_layer_dir=self.entropy_layer_dir if self.use_entropy else None,
            ordered_role_samples=[(r, recs) for r, _, recs in self._ordered_tasks],
        )

    def _build_ordered_tasks(self) -> list[tuple[str, str, list[WindowSampleRef]]]:
        ordered_tasks: list[tuple[str, str, list[WindowSampleRef]]] = []
        for role in self.config.roles:
            role_samples = self.fold.samples_for_role(role, sph_mode=self.config.sph_mode)
            by_record: dict[str, list[WindowSampleRef]] = {}
            for ref in role_samples:
                by_record.setdefault(ref.record_id, []).append(ref)
            for rec_id in self.fold.role_record_ids[role]:
                recs = by_record.get(rec_id, [])
                if recs:
                    ordered_tasks.append((role, rec_id, recs))
        return ordered_tasks

    def _load_and_verify_checkpoint(self) -> None:
        """Load model weights & persisted normalizer via safe MODEL_LOAD and verify all fingerprints."""
        # Peek model_cfg from config or checkpoint extra_metadata via safe pre-load probe.
        model_cfg = dict(self.config.model_cfg) if self.config.model_cfg is not None else None
        if model_cfg is None:
            # Verify integrity first before reading metadata from checkpoint payload.
            from src.training.checkpoints import verify_checkpoint_integrity

            verify_checkpoint_integrity(self.checkpoint_path)
            raw_probe = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            extra = dict(raw_probe.get("extra_metadata") or {}) if isinstance(raw_probe, Mapping) else {}
            if not isinstance(extra.get("model_cfg"), Mapping):
                raise InferenceContractError(
                    "Neither StreamingInferenceConfig.model_cfg nor checkpoint extra_metadata['model_cfg'] provided."
                )
            model_cfg = dict(extra["model_cfg"])

        model = build_model_from_config(model_cfg).to(self.device)
        load_meta = load_checkpoint_with_mode(
            self.checkpoint_path,
            mode=CheckpointMode.MODEL_LOAD,
            model=model,
            map_location=self.device,
            use_best_model_state=self.config.use_best_model_state,
        )

        # Fail-closed provenance validation against canonical fold.
        if str(load_meta["dataset_fingerprint"]) != str(self.fold.dataset_fingerprint):
            raise InferenceContractError(
                f"Dataset fingerprint mismatch: checkpoint={load_meta['dataset_fingerprint']!r} "
                f"!= fold={self.fold.dataset_fingerprint!r}."
            )
        if str(load_meta["split_fingerprint"]) != str(self.fold.split_fingerprint):
            raise InferenceContractError(
                f"Split fingerprint mismatch: checkpoint={load_meta['split_fingerprint']!r} "
                f"!= fold={self.fold.split_fingerprint!r}."
            )
        if str(load_meta["fold_id"]) != str(self.fold.fold_id):
            raise InferenceContractError(
                f"Fold ID mismatch: checkpoint={load_meta['fold_id']!r} != fold={self.fold.fold_id!r}."
            )

        extra_meta = dict(load_meta.get("extra_metadata") or {})
        ckpt_exp_id = extra_meta.get("experiment_id")
        if self.expected_experiment_id is not None and ckpt_exp_id is not None:
            if str(ckpt_exp_id) != str(self.expected_experiment_id):
                raise InferenceContractError(
                    f"Experiment ID mismatch: checkpoint={ckpt_exp_id!r} != expected={self.expected_experiment_id!r}."
                )

        effective_use_entropy = bool(getattr(model, "use_entropy", model_cfg.get("use_entropy", True)))
        if self.config.use_entropy is not None and bool(self.config.use_entropy) != effective_use_entropy:
            raise InferenceContractError(
                f"use_entropy conflict: config={self.config.use_entropy} != model={effective_use_entropy}."
            )
        norm_state = load_meta.get("normalizer_state")
        if effective_use_entropy:
            if not isinstance(norm_state, Mapping) or not norm_state:
                raise InferenceContractError(
                    f"Checkpoint '{self.checkpoint_path.name}' missing persisted fit_train normalizer_state. "
                    "StreamingInferenceEngine NEVER refits normalization on validation/calibration/test."
                )
            self.normalizer = RobustEntropyNormalizer.from_dict(norm_state)
            self.normalizer_fitted_window_ids_sha256 = self.normalizer.fitted_window_ids_sha256_
            self.entropy_normalizer_loaded = True
        else:
            # True zero-entropy inference bypass: no normalizer required or applied!
            self.normalizer = None
            self.entropy_normalizer_loaded = False
            if isinstance(norm_state, Mapping) and norm_state.get("fitted_window_ids_sha256"):
                self.normalizer_fitted_window_ids_sha256 = str(norm_state["fitted_window_ids_sha256"])
            else:
                train_sph = str(extra_meta.get("sph_mode", "exclude"))
                sha_mem, _ = compute_fit_train_window_ids_sha256(self.fold, sph_mode=train_sph)
                self.normalizer_fitted_window_ids_sha256 = sha_mem

        self.model = model
        self.model.eval()
        self.model_cfg = dict(model_cfg)
        self.use_entropy = effective_use_entropy
        self.checkpoint_fingerprint = str(load_meta["payload_sha256"])
        self.checkpoint_meta = load_meta

    def _chunk_paths(self, split_role: str, record_id: str) -> tuple[Path, Path]:
        stem = f"{split_role}__{record_id}"
        jsonl_path = self.chunks_dir / f"{stem}.jsonl"
        sidecar_path = self.chunks_dir / f"{stem}.jsonl.sha256.json"
        return jsonl_path, sidecar_path

    def _is_valid_cached_chunk(
        self,
        *,
        split_role: str,
        record_id: str,
        record_samples: Sequence[WindowSampleRef],
    ) -> bool:
        jsonl_path, sidecar_path = self._chunk_paths(split_role, record_id)
        if not jsonl_path.is_file() or not sidecar_path.is_file():
            return False
        try:
            sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(sc, Mapping):
            return False

        exp_win_sha, exp_tgt_sha = compute_inference_chunk_fingerprints(split_role, record_samples)
        if (
            str(sc.get("checkpoint_fingerprint", "")) != self.checkpoint_fingerprint
            or str(sc.get("dataset_fingerprint", "")) != self.fold.dataset_fingerprint
            or str(sc.get("split_fingerprint", "")) != self.fold.split_fingerprint
            or str(sc.get("fold_id", "")) != str(self.fold.fold_id)
            or str(sc.get("split_role", "")) != split_role
            or str(sc.get("record_id", "")) != record_id
            or int(sc.get("n_rows", -1)) != len(record_samples)
            or str(sc.get("inference_policy_fingerprint", ""))
            != self.artifact_identity.inference_policy_fingerprint
            or str(sc.get("chunk_window_ids_sha256", "")) != exp_win_sha
            or str(sc.get("chunk_targets_sha256", "")) != exp_tgt_sha
        ):
            return False

        # Full 9-axis identity check on cached chunk sidecar (fail-closed if missing or mismatched!).
        sc_id_raw = sc.get("artifact_identity")
        if not isinstance(sc_id_raw, Mapping):
            return False
        try:
            sc_id = ArtifactIdentityContract.from_dict(sc_id_raw)
        except Exception:
            return False
        if self.artifact_identity.diff(sc_id, axes=ALL_IDENTITY_AXES, check_provenance=True):
            return False

        actual_bytes = int(jsonl_path.stat().st_size)
        if actual_bytes != int(sc.get("byte_size", -1)):
            return False
        actual_sha = _sha256_file(jsonl_path)
        return actual_sha.lower() == str(sc.get("sha256", "")).lower()

    @torch.inference_mode()
    def _infer_single_record(
        self,
        *,
        split_role: str,
        record_id: str,
        record_samples: Sequence[WindowSampleRef],
    ) -> list[dict[str, Any]]:
        """Run strict chronological model.eval() inference on one record with zero target leakage."""
        self.model.eval()
        ordered_refs = sorted(record_samples, key=lambda r: (int(r.start_sample), int(r.local_window_idx)))
        rows: list[dict[str, Any]] = []

        extra_meta = dict(self.checkpoint_meta.get("extra_metadata") or {})
        seed_val = int(extra_meta.get("seed", self.config.seed))
        exp_id = str(extra_meta.get("experiment_id", self.config.experiment_id))
        branch_val = str(extra_meta.get("branch", self.config.branch))

        for chunk in iter_streaming_record_windows(
            ordered_refs,
            temporal_layer_dir=self.temporal_layer_dir,
            branch_mode=BranchMode(self.config.branch_mode),
            representation_mode=RepresentationMode(self.config.representation_mode),
            temporal_array_name=self.config.temporal_array_name,
            entropy_layer_dir=self.entropy_layer_dir if self.use_entropy else None,
            entropy_normalizer=self.normalizer if self.use_entropy else None,
            batch_size=self.config.batch_size,
            per_window_zscore_on_raw_256hz=self.preprocessing_semantic_spec["per_window_zscore_on_raw_256hz"],
            on_the_fly_256hz_multiband=self.preprocessing_semantic_spec["on_the_fly_256hz_multiband"],
            broadband_decimate_256_to_128hz=self.preprocessing_semantic_spec["broadband_decimate_256_to_128hz"],
            use_entropy=self.use_entropy,
            shared_cache=self._effective_record_cache,
            preload_to_ram=self.config.preload_records_to_ram,
        ):
            # Strict target/oracle stripping before invoking model forward!
            x_temp_raw, x_ent_raw = _extract_pure_model_inputs(chunk, require_entropy=self.use_entropy)
            x_temp_t = x_temp_raw.to(self.device, dtype=torch.float32)
            if self.use_entropy and x_ent_raw is not None:
                x_ent_t: torch.Tensor | None = x_ent_raw.to(self.device, dtype=torch.float32)
                self.entropy_h2d_tensors_transferred += 1
            else:
                x_ent_t = None

            out: ModelForwardOutput = self.model(x_temp_t, x_ent_t)
            logits_np = out.logits.detach().cpu().float().numpy()
            preds_np = out.urgency.detach().cpu().float().numpy()

            if not np.all(np.isfinite(logits_np)) or not np.all(np.isfinite(preds_np)):
                raise InferenceContractError(
                    f"Non-finite inference output detected for role='{split_role}', record='{record_id}'."
                )

            sample_refs: list[WindowSampleRef] = list(chunk["sample_refs"])
            if len(sample_refs) != len(logits_np):
                raise InferenceContractError(
                    f"Batch output size ({len(logits_np)}) != sample_refs size ({len(sample_refs)})."
                )

            for ref, raw_logit, raw_pred in zip(sample_refs, logits_np, preds_np):
                row = {
                    "patient_id": str(ref.patient_id),
                    "branch": branch_val,
                    "model_id": str(self.model.model_id),
                    "experiment_id": exp_id,
                    "fold_id": int(self.fold.fold_id),
                    "split_role": str(split_role),
                    "seed": seed_val,
                    "dataset_fingerprint": str(self.fold.dataset_fingerprint),
                    "split_fingerprint": str(self.fold.split_fingerprint),
                    "checkpoint_fingerprint": self.checkpoint_fingerprint,
                    "window_id": str(ref.window_id),
                    "record_id": str(ref.record_id),
                    "segment_id": str(ref.segment_id),
                    "event_id": "" if ref.event_id is None else str(ref.event_id),
                    "window_start_sample": int(ref.start_sample),
                    "window_end_sample": int(ref.end_sample),
                    "patient_start_time": _float_or_none(ref.patient_start_time),
                    "window_end_decision_time": _float_or_none(ref.patient_end_time),
                    "continuous_target": float(ref.label),
                    "label_class": str(ref.label_class),
                    "tts": _float_or_none(ref.tts),
                    "raw_logit": float(raw_logit),
                    "raw_prediction": float(raw_pred),
                }
                rows.append(row)

        return rows

    def _save_chunk_atomic(
        self,
        *,
        split_role: str,
        record_id: str,
        record_samples: Sequence[WindowSampleRef],
        rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        jsonl_path, sidecar_path = self._chunk_paths(split_role, record_id)
        lines = "".join(json.dumps(dict(r), sort_keys=False) + "\n" for r in rows)
        sha, byte_size = _write_text_atomic(jsonl_path, lines)
        win_sha, tgt_sha = compute_inference_chunk_fingerprints(split_role, record_samples)
        sidecar = {
            "schema_version": PREDICTION_SCHEMA_VERSION,
            "chunk_file": jsonl_path.name,
            "sha256": sha,
            "byte_size": byte_size,
            "n_rows": len(rows),
            "split_role": split_role,
            "record_id": record_id,
            "fold_id": self.fold.fold_id,
            "dataset_fingerprint": self.fold.dataset_fingerprint,
            "split_fingerprint": self.fold.split_fingerprint,
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "inference_policy_fingerprint": self.artifact_identity.inference_policy_fingerprint,
            "chunk_window_ids_sha256": win_sha,
            "chunk_targets_sha256": tgt_sha,
            "artifact_identity": self.artifact_identity.to_dict(),
            "saved_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_atomic(sidecar_path, sidecar)
        return sidecar

    def _merge_all_chunks(
        self,
        ordered_tasks: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        """Merge all verified per-record chunks chronologically into CSV, JSONL, NPZ + manifest."""
        all_rows: list[dict[str, Any]] = []
        role_counts: dict[str, int] = {}

        for split_role, record_id in ordered_tasks:
            jsonl_path, _ = self._chunk_paths(split_role, record_id)
            with jsonl_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    row = json.loads(stripped)
                    if tuple(row.keys()) != PREDICTION_COLUMNS_23:
                        # Reorder strictly to canonical 23-column order and verify zero missing keys.
                        missing = [c for c in PREDICTION_COLUMNS_23 if c not in row]
                        if missing:
                            raise InferenceContractError(
                                f"Chunk '{jsonl_path.name}' missing required prediction columns: {missing}"
                            )
                        row = {c: row[c] for c in PREDICTION_COLUMNS_23}
                    all_rows.append(row)
                    role_counts[split_role] = role_counts.get(split_role, 0) + 1

        # 1. Atomic JSONL merge
        jsonl_out = self.output_dir / "predictions.jsonl"
        jsonl_text = "".join(json.dumps(r, sort_keys=False) + "\n" for r in all_rows)
        jsonl_sha, jsonl_bytes = _write_text_atomic(jsonl_out, jsonl_text)

        # 2. Atomic CSV merge (exact 23-column header)
        csv_out = self.output_dir / "predictions.csv"
        csv_tmp = csv_out.with_name(f"{csv_out.name}.tmp.{os.getpid()}")
        try:
            with csv_tmp.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(PREDICTION_COLUMNS_23)
                for row in all_rows:
                    writer.writerow([_csv_cell(row[col]) for col in PREDICTION_COLUMNS_23])
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(csv_tmp, csv_out)
        except Exception:
            csv_tmp.unlink(missing_ok=True)
            raise
        csv_sha = _sha256_file(csv_out)
        csv_bytes = int(csv_out.stat().st_size)

        # 3. Atomic NPZ merge (typed columns for fast Phase 04 loading)
        npz_out = self.output_dir / "predictions.npz"
        npz_tmp = npz_out.with_name(f"{npz_out.name}.tmp.{os.getpid()}.npz")
        npz_arrays: dict[str, np.ndarray] = {
            "patient_id": np.array([str(r["patient_id"]) for r in all_rows], dtype=np.str_),
            "branch": np.array([str(r["branch"]) for r in all_rows], dtype=np.str_),
            "model_id": np.array([str(r["model_id"]) for r in all_rows], dtype=np.str_),
            "experiment_id": np.array([str(r["experiment_id"]) for r in all_rows], dtype=np.str_),
            "fold_id": np.array([int(r["fold_id"]) for r in all_rows], dtype=np.int32),
            "split_role": np.array([str(r["split_role"]) for r in all_rows], dtype=np.str_),
            "seed": np.array([int(r["seed"]) for r in all_rows], dtype=np.int32),
            "dataset_fingerprint": np.array([str(r["dataset_fingerprint"]) for r in all_rows], dtype=np.str_),
            "split_fingerprint": np.array([str(r["split_fingerprint"]) for r in all_rows], dtype=np.str_),
            "checkpoint_fingerprint": np.array(
                [str(r["checkpoint_fingerprint"]) for r in all_rows], dtype=np.str_
            ),
            "window_id": np.array([str(r["window_id"]) for r in all_rows], dtype=np.str_),
            "record_id": np.array([str(r["record_id"]) for r in all_rows], dtype=np.str_),
            "segment_id": np.array([str(r["segment_id"]) for r in all_rows], dtype=np.str_),
            "event_id": np.array([str(r["event_id"]) for r in all_rows], dtype=np.str_),
            "window_start_sample": np.array(
                [int(r["window_start_sample"]) for r in all_rows], dtype=np.int64
            ),
            "window_end_sample": np.array(
                [int(r["window_end_sample"]) for r in all_rows], dtype=np.int64
            ),
            "patient_start_time": np.array(
                [float("nan") if r["patient_start_time"] is None else float(r["patient_start_time"]) for r in all_rows],
                dtype=np.float64,
            ),
            "window_end_decision_time": np.array(
                [
                    float("nan")
                    if r["window_end_decision_time"] is None
                    else float(r["window_end_decision_time"])
                    for r in all_rows
                ],
                dtype=np.float64,
            ),
            "continuous_target": np.array([float(r["continuous_target"]) for r in all_rows], dtype=np.float32),
            "label_class": np.array([str(r["label_class"]) for r in all_rows], dtype=np.str_),
            "tts": np.array(
                [float("nan") if r["tts"] is None else float(r["tts"]) for r in all_rows],
                dtype=np.float64,
            ),
            "raw_logit": np.array([float(r["raw_logit"]) for r in all_rows], dtype=np.float32),
            "raw_prediction": np.array([float(r["raw_prediction"]) for r in all_rows], dtype=np.float32),
        }
        try:
            with npz_tmp.open("wb") as fh:
                np.savez_compressed(fh, **npz_arrays)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(npz_tmp, npz_out)
        except Exception:
            npz_tmp.unlink(missing_ok=True)
            raise
        npz_sha = _sha256_file(npz_out)
        npz_bytes = int(npz_out.stat().st_size)

        manifest_payload = {
            "schema_version": PREDICTION_SCHEMA_VERSION,
            "completed": True,
            "status": "COMPLETE",
            "columns": list(PREDICTION_COLUMNS_23),
            "n_columns": len(PREDICTION_COLUMNS_23),
            "n_rows_total": len(all_rows),
            "rows_by_split_role": role_counts,
            "patient_id": self.fold.patient_id,
            "fold_id": self.fold.fold_id,
            "model_id": self.model.model_id,
            "dataset_fingerprint": self.fold.dataset_fingerprint,
            "split_fingerprint": self.fold.split_fingerprint,
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "checkpoint_file": self.checkpoint_path.name,
            "artifact_identity": self.artifact_identity.to_dict(),
            "preprocessing_semantic_spec": self.preprocessing_semantic_spec,
            "preprocessing_semantic_fingerprint": self.preprocessing_semantic_fingerprint,
            "normalizer_fitted_window_ids_sha256": self.normalizer_fitted_window_ids_sha256,
            "use_entropy": self.use_entropy,
            "entropy_normalizer_loaded": self.entropy_normalizer_loaded,
            "entropy_h2d_tensors_transferred": int(self.entropy_h2d_tensors_transferred),
            "files": {
                "predictions.csv": {"sha256": csv_sha, "byte_size": csv_bytes},
                "predictions.jsonl": {"sha256": jsonl_sha, "byte_size": jsonl_bytes},
                "predictions.npz": {"sha256": npz_sha, "byte_size": npz_bytes},
            },
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = self.output_dir / "predictions_manifest.sha256.json"
        _write_json_atomic(manifest_path, manifest_payload)
        return {
            "csv_path": str(csv_out),
            "jsonl_path": str(jsonl_out),
            "npz_path": str(npz_out),
            "manifest_path": str(manifest_path),
            "manifest": manifest_payload,
        }

    def run(
        self,
        *,
        resume: bool = True,
        stop_after_records: int | None = None,
    ) -> dict[str, Any]:
        """Run chronological streaming inference across configured roles with periodic durable sync."""
        t0 = time.perf_counter()
        t_mono_start = time.monotonic()
        ordered_tasks = list(self._ordered_tasks)

        durable_restore_report: dict[str, Any] | None = None
        if resume and self.durable_sync is not None:
            # Pull any remote verified chunks that are missing locally before resuming.
            missing_local = any(
                not self._is_valid_cached_chunk(
                    split_role=role,
                    record_id=rec_id,
                    record_samples=recs,
                )
                for role, rec_id, recs in ordered_tasks
            )
            if missing_local:
                durable_restore_report = self.durable_sync.restore_inference_chunks(self.chunks_dir)

        computed_records = 0
        reused_records = 0
        interrupted_early = False
        interruption_class: str | None = None
        interrupt_reason: str | None = None
        pending_sync_chunks: list[tuple[Path, Path]] = []
        synced_chunks_count = 0

        def _flush_pending_chunks() -> None:
            nonlocal synced_chunks_count
            if self.durable_sync is None or not pending_sync_chunks:
                pending_sync_chunks.clear()
                return
            for j_path, sc_path in pending_sync_chunks:
                self.durable_sync.sync_inference_chunk(
                    chunk_jsonl_path=j_path,
                    chunk_sidecar_path=sc_path,
                )
                synced_chunks_count += 1
            pending_sync_chunks.clear()

        for role, rec_id, recs in ordered_tasks:
            if resume and self._is_valid_cached_chunk(
                split_role=role,
                record_id=rec_id,
                record_samples=recs,
            ):
                reused_records += 1
                continue

            rows = self._infer_single_record(
                split_role=role,
                record_id=rec_id,
                record_samples=recs,
            )
            self._save_chunk_atomic(
                split_role=role,
                record_id=rec_id,
                record_samples=recs,
                rows=rows,
            )
            computed_records += 1

            j_path, sc_path = self._chunk_paths(role, rec_id)
            if self.durable_sync is not None:
                pending_sync_chunks.append((j_path, sc_path))
                if computed_records % int(self.config.sync_every_n_records) == 0:
                    _flush_pending_chunks()

            records_done = computed_records + reused_records
            more_records_remain = records_done < len(ordered_tasks)

            if self.config.max_runtime_seconds is not None and more_records_remain:
                rem_s = float(self.config.max_runtime_seconds) - (time.monotonic() - t_mono_start)
                if rem_s <= float(self.config.deadline_safety_margin_s):
                    _flush_pending_chunks()
                    interrupted_early = True
                    interruption_class = "runtime_budget_deadline"
                    interrupt_reason = (
                        f"runtime_budget_deadline(remaining_s={rem_s:.3f}, "
                        f"safety_margin_s={self.config.deadline_safety_margin_s:.3f})"
                    )
                    break

            if stop_after_records is not None and computed_records >= int(stop_after_records):
                if more_records_remain:
                    _flush_pending_chunks()
                    interrupted_early = True
                    interruption_class = "controlled_process_stop"
                    interrupt_reason = f"stop_after_records={stop_after_records}"
                    break

        _flush_pending_chunks()

        remaining_records = max(0, len(ordered_tasks) - (computed_records + reused_records))
        completed = (not interrupted_early) and (remaining_records == 0)
        if completed:
            run_status = "COMPLETE"
        elif interruption_class == "runtime_budget_deadline":
            run_status = "PARTIAL_BUDGET_STOP"
        else:
            run_status = "PARTIAL_INTERRUPTED"

        merged_info: dict[str, Any] | None = None
        merged_sync_receipt: dict[str, Any] | None = None
        if completed:
            merged_info = self._merge_all_chunks([(r, rec) for r, rec, _ in ordered_tasks])
            if self.durable_sync is not None:
                merged_sync_receipt = self.durable_sync.sync_inference_merged(self.output_dir)

        status_payload = {
            "completed": completed,
            "status": run_status,
            "interrupted_early": interrupted_early,
            "interruption_class": interruption_class,
            "interrupt_reason": interrupt_reason,
            "total_records": len(ordered_tasks),
            "computed_records": computed_records,
            "reused_records": reused_records,
            "remaining_records": remaining_records,
            "roles": list(self.config.roles),
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "artifact_identity": self.artifact_identity.to_dict(),
            "durable_restore_report": durable_restore_report,
            "durable_sync_receipt": (
                {
                    "enabled": True,
                    "backend_mode": self.durable_sync.backend_mode,
                    "synced_chunks_count": synced_chunks_count,
                    "merged_synced": merged_sync_receipt is not None,
                }
                if self.durable_sync is not None
                else {"enabled": False}
            ),
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        status_path = self.output_dir / "inference_status.json"
        _write_json_atomic(status_path, status_payload)
        if self.durable_sync is not None:
            self.durable_sync.sync_inference_status(status_path)

        return {
            **status_payload,
            "status_path": str(status_path),
            "merged": merged_info,
        }
