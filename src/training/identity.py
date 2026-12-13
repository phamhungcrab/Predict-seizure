"""Single-source-of-truth experiment config resolver and 9-axis ArtifactIdentityContract (Phase 03.1).

Prevents silent config drift, stale-artifact reuse, and split/protocol/SPH mismatches across
CLI runs, Colab notebooks, checkpoints, cached streaming inference chunks, and merged predictions.

Mandatory 9-Axis Identity Contract:
  1. `dataset_fingerprint`
  2. `split_fingerprint` (binds `patient_id`, `protocol_id` A0/A1, `fold_id`, `split_seed`, manifest)
  3. `preprocessing_fingerprint` (canonical SHA-256 over sorted on-disk L3/L4 shard fingerprints & tags)
  4. `model_fingerprint` (`model_id` + full normalized `model_cfg`)
  5. `loss_fingerprint` (loss class + `delta`, `gamma`, `alpha_fn`, `alpha_fp`, `from_logits`)
  6. `seed_fingerprint` (`train_seed`, `split_seed`)
  7. `experiment_config_fingerprint` (`TrainingEngine.config_fingerprint`)
  8. `inference_policy_fingerprint` (`sph_mode`, `representation_mode`, `temporal_array_name`,
     `branch_mode`, `use_best_model_state`, `roles`; empty string for training-only identity)
  9. `exact_window_ids_sha256` (exact ordered window IDs for training; exact ordered
     `(split_role, window_id, continuous_target, label_class)` for inference chunks & merged outputs)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from src.models import list_registered_models
from src.training.checkpoints import verify_checkpoint_integrity
from src.training.datasets import WindowSampleRef, load_shard_metadata
from src.training.split_reader import CanonicalSplitFold, REQUIRED_SPLIT_ROLES

IDENTITY_SCHEMA_VERSION: str = "1.0.0"
PREPROCESSING_CONTRACT_VERSION: str = "5.1.0"
PREPROCESSING_CONTRACT_VERSION_V6: str = "6.0.0"

TRAINING_IDENTITY_AXES: tuple[str, ...] = (
    "dataset_fingerprint",
    "split_fingerprint",
    "preprocessing_fingerprint",
    "model_fingerprint",
    "loss_fingerprint",
    "seed_fingerprint",
    "experiment_config_fingerprint",
    "exact_window_ids_sha256",
)

ALL_IDENTITY_AXES: tuple[str, ...] = (
    "dataset_fingerprint",
    "split_fingerprint",
    "preprocessing_fingerprint",
    "model_fingerprint",
    "loss_fingerprint",
    "seed_fingerprint",
    "experiment_config_fingerprint",
    "inference_policy_fingerprint",
    "exact_window_ids_sha256",
)

CHECKPOINT_COMPAT_AXES: tuple[str, ...] = (
    "dataset_fingerprint",
    "split_fingerprint",
    "preprocessing_fingerprint",
    "model_fingerprint",
    "loss_fingerprint",
    "seed_fingerprint",
    "experiment_config_fingerprint",
)


class ConfigConflictError(ValueError):
    """Raised when resolved config overrides contradict manifests, branch mode, or model registry."""


class ArtifactIdentityMismatchError(ValueError):
    """Raised fail-closed whenever an artifact's 9-axis identity diverges from expected contract."""


def _sha256_canonical(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(raw: str | Path, *, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def build_preprocessing_semantic_spec(
    *,
    branch_mode: str = "branch_a_offline",
    filter_causality: str | None = None,
    filter_family: str | None = None,
    filter_coefficients_sha256: str | None = None,
    filtering_scope: str | None = None,
    filter_state_policy: str | None = None,
    warmup_policy: str | None = None,
    resampling_semantics: str | None = None,
    normalization_semantics: str | None = None,
    entropy_algorithm_and_input_causality: str | None = None,
    channel_mapping_sha256: str | None = None,
    bandpass_hz: Sequence[float] = (0.5, 70.0),
    notch_hz: Sequence[float] = (50.0, 60.0),
    temporal_sfreq_hz: float | None = None,
    representation_mode: str = "multiband_128hz",
    temporal_array_name: str = "X_multiband",
    n_bands: int = 5,
    per_window_zscore_on_raw_256hz: bool | None = None,
    on_the_fly_256hz_multiband: bool = False,
    broadband_decimate_256_to_128hz: bool = False,
    use_entropy: bool = True,
    entropy_iqr_clip: float | None = None,
    preprocessing_contract_version: str | None = None,
) -> dict[str, Any]:
    """Construct canonical fold-invariant DSP & representation semantic spec (`v5.1.0` & `v6.0.0`).

    Backward-compatibility guarantee:
      - Historical Branch A calls omitting Phase 06 v6 fields keep exact `v5.1.0` schema and
        identical SHA-256 digests.
      - Any Branch B (`branch_b_causal_streaming`), explicit `preprocessing_contract_version="6.0.0"`,
        or call supplying v6 causal metadata emits the full `v6.0.0` contract binding:
        `filter_coefficients_sha256`, `filter_family`, `filter_causality`, `filtering_scope`,
        `filter_state_policy`, `warmup_policy`, `resampling_semantics`, `normalization_semantics`,
        `representation_mode`, `entropy_algorithm_and_input_causality`, `temporal_sfreq_hz`,
        `channel_mapping_sha256`, and `preprocessing_contract_version`.
    """
    b_mode = str(branch_mode).strip().lower()
    is_causal = "branch_b" in b_mode or "causal" in b_mode
    has_v6_fields = any(
        x is not None
        for x in (
            filter_coefficients_sha256,
            filtering_scope,
            filter_state_policy,
            warmup_policy,
            resampling_semantics,
            normalization_semantics,
            entropy_algorithm_and_input_causality,
            channel_mapping_sha256,
        )
    )
    if preprocessing_contract_version is not None:
        resolved_contract_ver = str(preprocessing_contract_version).strip()
    elif is_causal or has_v6_fields:
        resolved_contract_ver = PREPROCESSING_CONTRACT_VERSION_V6
    else:
        resolved_contract_ver = PREPROCESSING_CONTRACT_VERSION

    emit_v6 = resolved_contract_ver >= "6.0.0" or has_v6_fields

    resolved_causality = (
        str(filter_causality).strip().lower()
        if filter_causality is not None and str(filter_causality).strip()
        else ("causal_forward_only" if is_causal else "offline_zero_phase_non_causal")
    )
    resolved_family = (
        str(filter_family).strip().lower()
        if filter_family is not None and str(filter_family).strip()
        else (
            "scipy_sosfilt_iir_butter4_notch_v1"
            if (is_causal and emit_v6)
            else ("scipy_sosfilt_stateful_v1" if is_causal else "mne_fir_iir_module3_v17")
        )
    )
    rep_mode = str(representation_mode).strip().lower()
    dec_128 = bool(broadband_decimate_256_to_128hz)
    if temporal_sfreq_hz is not None:
        resolved_sfreq = float(temporal_sfreq_hz)
    elif dec_128 or rep_mode in ("multiband_128hz", "raw_128hz"):
        resolved_sfreq = 128.0
    else:
        resolved_sfreq = 256.0
    resolved_zscore = (
        (not is_causal) if per_window_zscore_on_raw_256hz is None else bool(per_window_zscore_on_raw_256hz)
    )

    spec: dict[str, Any] = {
        "branch_mode": b_mode,
        "filter_causality": resolved_causality,
        "filter_family": resolved_family,
        "bandpass_hz": [float(x) for x in bandpass_hz],
        "notch_hz": [float(x) for x in notch_hz],
        "temporal_sfreq_hz": float(resolved_sfreq),
        "representation_mode": rep_mode,
        "temporal_array_name": str(temporal_array_name),
        "n_bands": int(n_bands),
        "per_window_zscore_on_raw_256hz": bool(resolved_zscore),
        "on_the_fly_256hz_multiband": bool(on_the_fly_256hz_multiband),
        "broadband_decimate_256_to_128hz": dec_128,
        "use_entropy": bool(use_entropy),
        "entropy_iqr_clip": None if entropy_iqr_clip is None else float(entropy_iqr_clip),
        "preprocessing_contract_version": resolved_contract_ver,
    }

    if emit_v6:
        resolved_scope = (
            str(filtering_scope).strip().lower()
            if filtering_scope is not None and str(filtering_scope).strip()
            else (
                "continuous_causal_stream_stateful"
                if is_causal
                else "full_edf_zero_phase_offline"
            )
        )
        resolved_state_policy = (
            str(filter_state_policy).strip().lower()
            if filter_state_policy is not None and str(filter_state_policy).strip()
            else (
                "split_isolated_physical_continuity"
                if is_causal
                else "per_edf_independent_zero_phase"
            )
        )
        resolved_warmup = (
            str(warmup_policy).strip().lower()
            if warmup_policy is not None and str(warmup_policy).strip()
            else ("first_sample_step_free_2s_warmup" if is_causal else "none_offline_reflect_pad")
        )
        if resampling_semantics is not None and str(resampling_semantics).strip():
            resolved_resamp = str(resampling_semantics).strip().lower()
        elif is_causal and resolved_sfreq <= 128.0 + 1e-6:
            resolved_resamp = "causal_fir_hamming41_56hz_stateful_polyphase_2x"
        elif dec_128:
            resolved_resamp = "offline_resample_poly_up1_down2"
        elif rep_mode == "multiband_128hz":
            resolved_resamp = "offline_decimate_fir_zero_phase_2x"
        else:
            resolved_resamp = "none_native_256hz"

        if normalization_semantics is not None and str(normalization_semantics).strip():
            resolved_norm = str(normalization_semantics).strip().lower()
        elif resolved_zscore:
            resolved_norm = "window_end_zscore_observed_10s_buffer" if is_causal else "per_window_zscore_offline"
        else:
            resolved_norm = "raw_passthrough_no_window_zscore"

        if entropy_algorithm_and_input_causality is not None and str(entropy_algorithm_and_input_causality).strip():
            resolved_ent_caus = str(entropy_algorithm_and_input_causality).strip().lower()
        elif not bool(use_entropy):
            resolved_ent_caus = "disabled_true_zero_entropy_bypass"
        elif is_causal:
            resolved_ent_caus = "antropy_numba_se_spe_pe_on_causal_256hz_windows"
        else:
            resolved_ent_caus = "antropy_numba_se_spe_pe_on_offline_256hz_windows"

        spec.update(
            {
                "filter_coefficients_sha256": (
                    "" if filter_coefficients_sha256 is None else str(filter_coefficients_sha256).strip().lower()
                ),
                "filtering_scope": resolved_scope,
                "filter_state_policy": resolved_state_policy,
                "warmup_policy": resolved_warmup,
                "resampling_semantics": resolved_resamp,
                "normalization_semantics": resolved_norm,
                "entropy_algorithm_and_input_causality": resolved_ent_caus,
                "channel_mapping_sha256": (
                    "" if channel_mapping_sha256 is None else str(channel_mapping_sha256).strip().lower()
                ),
            }
        )
    return spec


def compute_preprocessing_semantic_fingerprint(
    spec: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> str:
    """Compute fold-invariant cryptographic SHA-256 over the canonical preprocessing semantic spec."""
    if spec is not None and kwargs:
        merged = dict(spec)
        merged.update(kwargs)
        canonical = build_preprocessing_semantic_spec(**merged)
    elif spec is not None:
        canonical = build_preprocessing_semantic_spec(**dict(spec))
    else:
        canonical = build_preprocessing_semantic_spec(**kwargs)
    return _sha256_canonical(canonical)


def compute_preprocessing_fingerprint(
    record_ids: Sequence[str],
    *,
    temporal_layer_dir: Path | str | None,
    entropy_layer_dir: Path | str | None,
) -> str:
    """Compute canonical SHA-256 over sorted on-disk Layer-3 & Layer-4 shard fingerprints & causality tags.

    Fails closed if a directory is provided and any referenced record's shard metadata is missing.
    """
    unique_records = sorted({str(r) for r in record_ids})
    t_dir = None if temporal_layer_dir is None else Path(temporal_layer_dir)
    e_dir = None if entropy_layer_dir is None else Path(entropy_layer_dir)
    entries: list[dict[str, Any]] = []
    for rec_id in unique_records:
        rec_entry: dict[str, Any] = {"record_id": rec_id}
        if e_dir is not None:
            e_meta = load_shard_metadata(e_dir, rec_id)
            rec_entry["layer3_fingerprint"] = str(e_meta.fingerprint)
            rec_entry["layer3_causality_tag"] = str(e_meta.causality_tag)
            rec_entry["layer3_layer"] = str(e_meta.layer)
        if t_dir is not None:
            t_meta = load_shard_metadata(t_dir, rec_id)
            rec_entry["layer4_fingerprint"] = str(t_meta.fingerprint)
            rec_entry["layer4_causality_tag"] = str(t_meta.causality_tag)
            rec_entry["layer4_layer"] = str(t_meta.layer)
        entries.append(rec_entry)
    return _sha256_canonical({"schema": "preprocessing_v1", "records": entries})


def compute_training_window_ids_sha256(
    fit_train_samples: Sequence[WindowSampleRef],
    inner_val_samples: Sequence[WindowSampleRef],
) -> str:
    """Exact ordered SHA-256 over fit_train + inner_validation (role, window_id, label, label_class)."""
    payload = {
        "fit_train": [
            [str(s.window_id), f"{float(s.label):.12g}", str(s.label_class)]
            for s in fit_train_samples
        ],
        "inner_validation": [
            [str(s.window_id), f"{float(s.label):.12g}", str(s.label_class)]
            for s in inner_val_samples
        ],
    }
    return _sha256_canonical(payload)


def compute_inference_chunk_fingerprints(
    split_role: str,
    samples: Sequence[WindowSampleRef],
) -> tuple[str, str]:
    """Return `(chunk_window_ids_sha256, chunk_targets_sha256)` for one ordered record chunk.

    Because `chunk_targets_sha256` binds exact `(window_id, continuous_target, label_class)`,
    changing `sph_mode` (`countdown` -> `plateau`, identical `n_rows`) immediately changes the hash!
    """
    ordered = sorted(samples, key=lambda r: (int(r.start_sample), int(r.local_window_idx)))
    win_sha = _sha256_canonical(
        {"role": str(split_role), "window_ids": [str(s.window_id) for s in ordered]}
    )
    tgt_sha = _sha256_canonical(
        {
            "role": str(split_role),
            "targets": [
                [
                    str(s.window_id),
                    f"{float(s.label):.12g}",
                    str(s.label_class),
                    "" if (s.tts is None or math.isnan(float(s.tts))) else f"{float(s.tts):.9g}",
                ]
                for s in ordered
            ],
        }
    )
    return win_sha, tgt_sha


def compute_inference_overall_window_targets_sha256(
    ordered_role_samples: Sequence[tuple[str, Sequence[WindowSampleRef]]],
) -> str:
    """Exact ordered SHA-256 across all inference roles binding (split_role, window_id, target, class)."""
    rows: list[list[str]] = []
    for role, samples in ordered_role_samples:
        for s in samples:
            rows.append(
                [
                    str(role),
                    str(s.window_id),
                    f"{float(s.label):.12g}",
                    str(s.label_class),
                ]
            )
    return _sha256_canonical({"inference_ordered_rows": rows})


def compute_split_axis_fingerprint(fold: CanonicalSplitFold) -> str:
    """Bind manifest split_fingerprint together with patient_id, protocol_id, fold_id, split_seed."""
    return _sha256_canonical(
        {
            "patient_id": str(fold.patient_id),
            "protocol_id": str(fold.protocol_id),
            "fold_id": int(fold.fold_id),
            "split_seed": int(fold.split_seed),
            "preictal_horizon_s": float(fold.preictal_horizon_s),
            "sph_s": float(fold.sph_s),
            "post_ictal_s": float(fold.post_ictal_s),
            "manifest_split_fingerprint": str(fold.split_fingerprint),
        }
    )


def compute_model_fingerprint(model_cfg: Mapping[str, Any]) -> str:
    """Canonical SHA-256 over normalized model_id + full model_cfg dictionary."""
    norm = dict(model_cfg)
    if "model_id" in norm:
        norm["model_id"] = str(norm["model_id"]).strip().lower()
    return _sha256_canonical({"schema": "model_v1", "model_cfg": norm})


def compute_loss_fingerprint(
    *,
    loss_name: str = "AsymmetricFocalHuberLoss",
    delta: float = 0.5,
    gamma: float = 1.5,
    alpha_fn: float = 3.0,
    alpha_fp: float = 1.0,
    from_logits: bool = True,
    early_warning_boost: float | None = None,
    sop_early_cap: float | None = None,
    rank_weight: float | None = None,
    rank_margin: float | None = None,
    alpha_pos: float | None = None,
    extra_loss_params: Mapping[str, Any] | None = None,
) -> str:
    """Canonical SHA-256 over loss function class and all active hyperparameters."""
    payload: dict[str, Any] = {
        "loss_name": str(loss_name),
        "delta": float(delta),
        "gamma": float(gamma),
        "alpha_fn": float(alpha_fn),
        "alpha_fp": float(alpha_fp),
        "from_logits": bool(from_logits),
    }
    if early_warning_boost is not None:
        payload["early_warning_boost"] = float(early_warning_boost)
    if sop_early_cap is not None:
        payload["sop_early_cap"] = float(sop_early_cap)
    if rank_weight is not None:
        payload["rank_weight"] = float(rank_weight)
    if rank_margin is not None:
        payload["rank_margin"] = float(rank_margin)
    if alpha_pos is not None:
        payload["alpha_pos"] = float(alpha_pos)
    if extra_loss_params:
        for k, v in sorted(extra_loss_params.items()):
            if v is not None:
                payload[str(k)] = v
    return _sha256_canonical(payload)


def compute_seed_fingerprint(*, train_seed: int, split_seed: int) -> str:
    """Canonical SHA-256 over decoupled train_seed and split_seed."""
    return _sha256_canonical({"train_seed": int(train_seed), "split_seed": int(split_seed)})


def compute_inference_policy_fingerprint(
    *,
    sph_mode: str,
    representation_mode: str,
    temporal_array_name: str,
    branch_mode: str,
    use_best_model_state: bool,
    roles: Sequence[str],
    per_window_zscore_on_raw_256hz: bool | None = None,
    on_the_fly_256hz_multiband: bool | None = None,
    broadband_decimate_256_to_128hz: bool | None = None,
    temporal_sfreq_hz: float | None = None,
    use_entropy: bool | None = None,
    entropy_iqr_clip: float | None = None,
) -> str:
    """Canonical SHA-256 over all inference-time policy settings."""
    payload: dict[str, Any] = {
        "sph_mode": str(sph_mode),
        "representation_mode": str(representation_mode),
        "temporal_array_name": str(temporal_array_name),
        "branch_mode": str(branch_mode),
        "use_best_model_state": bool(use_best_model_state),
        "roles": [str(r) for r in roles],
    }
    if per_window_zscore_on_raw_256hz is not None:
        payload["per_window_zscore_on_raw_256hz"] = bool(per_window_zscore_on_raw_256hz)
    if on_the_fly_256hz_multiband is not None:
        payload["on_the_fly_256hz_multiband"] = bool(on_the_fly_256hz_multiband)
    if broadband_decimate_256_to_128hz:
        payload["broadband_decimate_256_to_128hz"] = True
    if temporal_sfreq_hz is not None:
        payload["temporal_sfreq_hz"] = float(temporal_sfreq_hz)
    if use_entropy is not None:
        payload["use_entropy"] = bool(use_entropy)
    if entropy_iqr_clip is not None:
        payload["entropy_iqr_clip"] = float(entropy_iqr_clip)
    return _sha256_canonical(payload)


@dataclass(frozen=True)
class ArtifactIdentityContract:
    """Complete 9-axis fail-closed artifact identity contract for training & inference reuse."""

    dataset_fingerprint: str
    split_fingerprint: str
    preprocessing_fingerprint: str
    model_fingerprint: str
    loss_fingerprint: str
    seed_fingerprint: str
    experiment_config_fingerprint: str
    inference_policy_fingerprint: str
    exact_window_ids_sha256: str
    patient_id: str = ""
    protocol_id: str = ""
    fold_id: int = 0
    branch: str = ""
    model_id: str = ""
    experiment_id: str = ""
    train_seed: int = 42
    split_seed: int = 42
    sph_mode: str = ""
    representation_mode: str = ""
    schema_version: str = IDENTITY_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "split_fingerprint": self.split_fingerprint,
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "model_fingerprint": self.model_fingerprint,
            "loss_fingerprint": self.loss_fingerprint,
            "seed_fingerprint": self.seed_fingerprint,
            "experiment_config_fingerprint": self.experiment_config_fingerprint,
            "inference_policy_fingerprint": self.inference_policy_fingerprint,
            "exact_window_ids_sha256": self.exact_window_ids_sha256,
            "patient_id": self.patient_id,
            "protocol_id": self.protocol_id,
            "fold_id": int(self.fold_id),
            "branch": self.branch,
            "model_id": self.model_id,
            "experiment_id": self.experiment_id,
            "train_seed": int(self.train_seed),
            "split_seed": int(self.split_seed),
            "sph_mode": self.sph_mode,
            "representation_mode": self.representation_mode,
            "identity_sha256": self.identity_sha256(),
        }

    def identity_sha256(self) -> str:
        return _sha256_canonical({ax: getattr(self, ax) for ax in ALL_IDENTITY_AXES})

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ArtifactIdentityContract:
        missing = [ax for ax in ALL_IDENTITY_AXES if ax not in payload]
        if missing:
            raise ArtifactIdentityMismatchError(
                f"Artifact identity payload missing required axes: {missing}"
            )
        return cls(
            dataset_fingerprint=str(payload["dataset_fingerprint"]),
            split_fingerprint=str(payload["split_fingerprint"]),
            preprocessing_fingerprint=str(payload["preprocessing_fingerprint"]),
            model_fingerprint=str(payload["model_fingerprint"]),
            loss_fingerprint=str(payload["loss_fingerprint"]),
            seed_fingerprint=str(payload["seed_fingerprint"]),
            experiment_config_fingerprint=str(payload["experiment_config_fingerprint"]),
            inference_policy_fingerprint=str(payload["inference_policy_fingerprint"]),
            exact_window_ids_sha256=str(payload["exact_window_ids_sha256"]),
            patient_id=str(payload.get("patient_id", "")),
            protocol_id=str(payload.get("protocol_id", "")),
            fold_id=int(payload.get("fold_id", 0)),
            branch=str(payload.get("branch", "")),
            model_id=str(payload.get("model_id", "")),
            experiment_id=str(payload.get("experiment_id", "")),
            train_seed=int(payload.get("train_seed", 42)),
            split_seed=int(payload.get("split_seed", 42)),
            sph_mode=str(payload.get("sph_mode", "")),
            representation_mode=str(payload.get("representation_mode", "")),
            schema_version=str(payload.get("schema_version", IDENTITY_SCHEMA_VERSION)),
        )

    def diff(
        self,
        other: ArtifactIdentityContract,
        *,
        axes: Sequence[str] = ALL_IDENTITY_AXES,
        check_provenance: bool = True,
    ) -> dict[str, dict[str, Any]]:
        mismatches: dict[str, dict[str, Any]] = {}
        for ax in axes:
            a = str(getattr(self, ax))
            b = str(getattr(other, ax))
            if a != b:
                mismatches[ax] = {"expected": a, "actual": b}
        if check_provenance:
            for field_name in ("patient_id", "protocol_id", "fold_id", "branch", "model_id"):
                a_v = getattr(self, field_name)
                b_v = getattr(other, field_name)
                if a_v != "" and b_v != "" and str(a_v) != str(b_v):
                    mismatches[field_name] = {"expected": a_v, "actual": b_v}
        return mismatches

    def assert_matches(
        self,
        other: ArtifactIdentityContract,
        *,
        context: str = "artifact",
        axes: Sequence[str] = ALL_IDENTITY_AXES,
        check_provenance: bool = True,
    ) -> None:
        mismatches = self.diff(other, axes=axes, check_provenance=check_provenance)
        if mismatches:
            raise ArtifactIdentityMismatchError(
                f"ArtifactIdentityContract mismatch for {context} on axes {sorted(mismatches.keys())}: "
                f"{json.dumps(mismatches, sort_keys=True)}"
            )


def build_training_identity_contract(
    *,
    fold: CanonicalSplitFold,
    config: Any,
    temporal_layer_dir: Path | str | None,
    entropy_layer_dir: Path | str | None,
    train_seed: int,
    split_seed: int,
    config_fingerprint: str,
) -> ArtifactIdentityContract:
    """Build the canonical 9-axis identity contract for a training fold run."""
    fit_samples = fold.samples_for_role("fit_train", sph_mode=config.sph_mode)
    val_samples = fold.samples_for_role("inner_validation", sph_mode=config.sph_mode)
    used_records = list(fold.role_record_ids["fit_train"]) + list(fold.role_record_ids["inner_validation"])
    prep_fp = compute_preprocessing_fingerprint(
        used_records,
        temporal_layer_dir=temporal_layer_dir,
        entropy_layer_dir=entropy_layer_dir,
    )
    loss_name = str(getattr(config, "loss_name", "AsymmetricFocalHuberLoss"))
    loss_kwargs: dict[str, Any] = {
        "loss_name": loss_name,
        "delta": float(getattr(config, "loss_delta", 0.5)),
        "gamma": float(getattr(config, "loss_gamma", 1.5)),
        "alpha_fn": float(getattr(config, "loss_alpha_fn", 3.0)),
        "alpha_fp": float(getattr(config, "loss_alpha_fp", 1.0)),
        "from_logits": True,
    }
    if loss_name == "SOPFocusedPairwiseRankHuberLoss":
        loss_kwargs["early_warning_boost"] = float(getattr(config, "loss_early_warning_boost", 0.75))
        loss_kwargs["sop_early_cap"] = float(getattr(config, "loss_sop_early_cap", 0.70))
        loss_kwargs["rank_weight"] = float(getattr(config, "loss_rank_weight", 0.25))
        loss_kwargs["rank_margin"] = float(getattr(config, "loss_rank_margin", 1.0))
    elif loss_name == "BinaryFocalWithLogitsLoss":
        loss_kwargs["alpha_pos"] = float(getattr(config, "loss_alpha_pos", 0.75))

    return ArtifactIdentityContract(
        dataset_fingerprint=str(fold.dataset_fingerprint),
        split_fingerprint=compute_split_axis_fingerprint(fold),
        preprocessing_fingerprint=prep_fp,
        model_fingerprint=compute_model_fingerprint(config.model_cfg),
        loss_fingerprint=compute_loss_fingerprint(**loss_kwargs),
        seed_fingerprint=compute_seed_fingerprint(
            train_seed=int(train_seed),
            split_seed=int(split_seed),
        ),
        experiment_config_fingerprint=str(config_fingerprint),
        inference_policy_fingerprint="",
        exact_window_ids_sha256=compute_training_window_ids_sha256(fit_samples, val_samples),
        patient_id=str(fold.patient_id),
        protocol_id=str(fold.protocol_id),
        fold_id=int(fold.fold_id),
        branch=str(config.branch),
        model_id=str(config.model_cfg.get("model_id", "")).strip().lower(),
        experiment_id=str(config.experiment_id),
        train_seed=int(train_seed),
        split_seed=int(split_seed),
        sph_mode=str(config.sph_mode),
        representation_mode=str(config.representation_mode),
    )


def build_inference_identity_contract(
    *,
    fold: CanonicalSplitFold,
    config: Any,
    checkpoint_meta: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
    temporal_layer_dir: Path | str | None,
    entropy_layer_dir: Path | str | None,
    ordered_role_samples: Sequence[tuple[str, Sequence[WindowSampleRef]]],
) -> ArtifactIdentityContract:
    """Build the canonical 9-axis identity contract for a streaming inference run."""
    extra = dict(checkpoint_meta.get("extra_metadata") or {})
    ckpt_id_raw = extra.get("artifact_identity")
    ckpt_id = (
        ArtifactIdentityContract.from_dict(ckpt_id_raw)
        if isinstance(ckpt_id_raw, Mapping)
        else None
    )

    used_records: list[str] = []
    for role in config.roles:
        used_records.extend(fold.role_record_ids[role])
    prep_fp = compute_preprocessing_fingerprint(
        used_records,
        temporal_layer_dir=temporal_layer_dir,
        entropy_layer_dir=entropy_layer_dir,
    )

    seed_val = int(getattr(config, "seed", extra.get("seed", 42)))
    split_seed_val = int(fold.split_seed)
    loss_fp = (
        ckpt_id.loss_fingerprint
        if ckpt_id is not None
        else compute_loss_fingerprint()
    )
    exp_cfg_fp = str(checkpoint_meta.get("config_fingerprint", ""))
    model_fp = compute_model_fingerprint(model_cfg)
    rep_mode_str = str(config.representation_mode)
    zscore_256 = getattr(config, "per_window_zscore_on_raw_256hz", None)
    if zscore_256 is None and rep_mode_str in ("raw_256hz", "raw_128hz"):
        zscore_256 = bool(extra.get("per_window_zscore_on_raw_256hz", True))
    otf_mb_256 = getattr(config, "on_the_fly_256hz_multiband", None)
    if otf_mb_256 is None and rep_mode_str == "multiband_256hz":
        otf_mb_256 = bool(extra.get("on_the_fly_256hz_multiband", False))
    dec_128 = bool(
        getattr(
            config,
            "broadband_decimate_256_to_128hz",
            extra.get("broadband_decimate_256_to_128hz", False),
        )
    )
    use_ent = getattr(config, "use_entropy", None)
    if use_ent is None and "use_entropy" in model_cfg:
        use_ent = bool(model_cfg["use_entropy"])
    elif use_ent is True and "use_entropy" not in model_cfg:
        # Preserve Phase 03/03.1 & 04_inference.ipynb parity when model_cfg omits explicit
        # `use_entropy` (canonical default is True); still hash explicit False or explicit model_cfg flag.
        use_ent = None
    iqr_clip = getattr(config, "entropy_iqr_clip", extra.get("entropy_iqr_clip", None))
    t_sfreq = getattr(config, "temporal_sfreq_hz", None)
    if t_sfreq is None:
        if dec_128:
            t_sfreq = 128.0
        elif extra.get("temporal_sfreq_hz") is not None:
            t_sfreq = float(extra["temporal_sfreq_hz"])
    canonical_default_sfreq = (
        128.0 if rep_mode_str.strip().lower() in ("multiband_128hz", "raw_128hz") else 256.0
    )
    effective_t_sfreq = (
        float(t_sfreq)
        if (
            t_sfreq is not None
            and not math.isclose(
                float(t_sfreq),
                canonical_default_sfreq,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
        )
        else None
    )

    inf_policy_fp = compute_inference_policy_fingerprint(
        sph_mode=str(config.sph_mode),
        representation_mode=rep_mode_str,
        temporal_array_name=str(config.temporal_array_name),
        branch_mode=str(config.branch_mode),
        use_best_model_state=bool(config.use_best_model_state),
        roles=config.roles,
        per_window_zscore_on_raw_256hz=zscore_256,
        on_the_fly_256hz_multiband=otf_mb_256,
        broadband_decimate_256_to_128hz=dec_128 if dec_128 else None,
        temporal_sfreq_hz=effective_t_sfreq,
        use_entropy=use_ent,
        entropy_iqr_clip=None if iqr_clip is None else float(iqr_clip),
    )
    overall_win_sha = compute_inference_overall_window_targets_sha256(ordered_role_samples)

    return ArtifactIdentityContract(
        dataset_fingerprint=str(fold.dataset_fingerprint),
        split_fingerprint=compute_split_axis_fingerprint(fold),
        preprocessing_fingerprint=prep_fp,
        model_fingerprint=model_fp,
        loss_fingerprint=loss_fp,
        seed_fingerprint=compute_seed_fingerprint(
            train_seed=seed_val,
            split_seed=split_seed_val,
        ),
        experiment_config_fingerprint=exp_cfg_fp,
        inference_policy_fingerprint=inf_policy_fp,
        exact_window_ids_sha256=overall_win_sha,
        patient_id=str(fold.patient_id),
        protocol_id=str(fold.protocol_id),
        fold_id=int(fold.fold_id),
        branch=str(extra.get("branch", config.branch)),
        model_id=str(model_cfg.get("model_id", "")).strip().lower(),
        experiment_id=str(extra.get("experiment_id", config.experiment_id)),
        train_seed=seed_val,
        split_seed=split_seed_val,
        sph_mode=str(config.sph_mode),
        representation_mode=str(config.representation_mode),
    )


def can_reuse_completed_training_fold(
    fold_dir: Path | str,
    expected_identity: ArtifactIdentityContract,
    *,
    require_best_checkpoint: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed gate checking whether an on-disk training fold is genuinely COMPLETE & identical."""
    root = Path(fold_dir)
    summary_path = root / "training_summary.json"
    if not summary_path.is_file():
        return False, {"reason": "missing_training_summary", "path": str(summary_path)}

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, {"reason": f"corrupt_training_summary: {exc}"}

    if not isinstance(summary, Mapping):
        return False, {"reason": "malformed_training_summary"}
    if summary.get("completed") is not True or str(summary.get("status", "")) != "COMPLETE":
        return False, {
            "reason": "fold_not_complete",
            "completed": summary.get("completed"),
            "status": summary.get("status"),
        }

    raw_id = summary.get("artifact_identity")
    if not isinstance(raw_id, Mapping):
        return False, {"reason": "missing_artifact_identity_in_summary"}
    try:
        actual_id = ArtifactIdentityContract.from_dict(raw_id)
    except ArtifactIdentityMismatchError as exc:
        return False, {"reason": f"invalid_artifact_identity: {exc}"}

    mismatches = expected_identity.diff(actual_id, axes=TRAINING_IDENTITY_AXES, check_provenance=True)
    if mismatches:
        return False, {"reason": "identity_mismatch", "mismatches": mismatches}

    if require_best_checkpoint:
        best_path = root / "checkpoints" / "best_inner_val.pt"
        if not best_path.is_file():
            return False, {"reason": "missing_best_inner_val_checkpoint", "path": str(best_path)}
        try:
            exp_sha = summary.get("best_checkpoint_sha256")
            verify_checkpoint_integrity(
                best_path,
                expected_sha256=str(exp_sha) if isinstance(exp_sha, str) and exp_sha else None,
            )
        except Exception as exc:
            return False, {"reason": f"best_checkpoint_integrity_failed: {exc}"}

    return True, {
        "reason": "verified_complete_match",
        "identity_sha256": actual_id.identity_sha256(),
        "epochs_completed": summary.get("epochs_completed"),
        "best_checkpoint_sha256": summary.get("best_checkpoint_sha256"),
    }


def can_reuse_completed_predictions(
    pred_dir: Path | str,
    expected_identity: ArtifactIdentityContract,
    *,
    expected_checkpoint_fingerprint: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed gate checking whether merged 23-column predictions are COMPLETE & match all 9 axes."""
    root = Path(pred_dir)
    manifest_path = root / "predictions_manifest.sha256.json"
    if not manifest_path.is_file():
        return False, {"reason": "missing_predictions_manifest", "path": str(manifest_path)}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, {"reason": f"corrupt_predictions_manifest: {exc}"}

    if not isinstance(manifest, Mapping):
        return False, {"reason": "malformed_predictions_manifest"}
    if manifest.get("completed") is not True or str(manifest.get("status", "")) != "COMPLETE":
        return False, {
            "reason": "predictions_not_complete",
            "completed": manifest.get("completed"),
            "status": manifest.get("status"),
        }

    if expected_checkpoint_fingerprint is not None:
        if str(manifest.get("checkpoint_fingerprint", "")) != str(expected_checkpoint_fingerprint):
            return False, {
                "reason": "checkpoint_fingerprint_mismatch",
                "expected": expected_checkpoint_fingerprint,
                "actual": manifest.get("checkpoint_fingerprint"),
            }

    raw_id = manifest.get("artifact_identity")
    if not isinstance(raw_id, Mapping):
        return False, {"reason": "missing_artifact_identity_in_predictions_manifest"}
    try:
        actual_id = ArtifactIdentityContract.from_dict(raw_id)
    except ArtifactIdentityMismatchError as exc:
        return False, {"reason": f"invalid_artifact_identity: {exc}"}

    mismatches = expected_identity.diff(actual_id, axes=ALL_IDENTITY_AXES, check_provenance=True)
    if mismatches:
        return False, {"reason": "identity_mismatch", "mismatches": mismatches}

    files_meta = manifest.get("files")
    if not isinstance(files_meta, Mapping):
        return False, {"reason": "missing_files_map_in_manifest"}
    for fname in ("predictions.csv", "predictions.jsonl", "predictions.npz"):
        fmeta = files_meta.get(fname)
        if not isinstance(fmeta, Mapping):
            return False, {"reason": f"missing_manifest_entry_{fname}"}
        fpath = root / fname
        if not fpath.is_file():
            return False, {"reason": f"missing_file_{fname}"}
        if int(fpath.stat().st_size) != int(fmeta.get("byte_size", -1)):
            return False, {"reason": f"byte_size_mismatch_{fname}"}
        if _sha256_file(fpath).lower() != str(fmeta.get("sha256", "")).lower():
            return False, {"reason": f"sha256_mismatch_{fname}"}

    return True, {
        "reason": "verified_complete_predictions_match",
        "identity_sha256": actual_id.identity_sha256(),
        "n_rows_total": manifest.get("n_rows_total"),
    }


class ExperimentConfigResolver:
    """Authoritative config merger & contradiction validator for CLI scripts and Colab notebooks."""

    @staticmethod
    def resolve_experiment_config(
        base_yaml_path: Path | str,
        overrides: Mapping[str, Any] | None = None,
        *,
        repo_root: Path | str | None = None,
        validate_manifests_on_disk: bool = True,
    ) -> dict[str, Any]:
        yaml_path = Path(base_yaml_path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Base config YAML not found: {yaml_path}")
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigConflictError(f"Config YAML '{yaml_path}' must decode to a top-level mapping.")

        cfg: dict[str, Any] = copy.deepcopy(raw)
        ov = dict(overrides or {})
        base_dir = Path(repo_root) if repo_root is not None else yaml_path.resolve().parents[1]

        cfg.setdefault("paths", {})
        cfg.setdefault("dataset", {})
        cfg.setdefault("reproducibility", {})
        cfg.setdefault("model", {})
        cfg.setdefault("training", {})
        cfg.setdefault("dataloader", {})
        cfg.setdefault("inference", {})

        # Apply explicit canonical overrides cleanly.
        if ov.get("experiment_id") is not None:
            cfg["experiment_id"] = str(ov["experiment_id"]).strip()
        if ov.get("branch") is not None:
            cfg["branch"] = str(ov["branch"]).strip().lower()
        if ov.get("patient_id") is not None:
            cfg["dataset"]["patient_id"] = str(ov["patient_id"]).strip()
        if ov.get("model_id") is not None:
            cfg["model"]["model_id"] = str(ov["model_id"]).strip().lower()
        if ov.get("use_entropy") is not None:
            cfg["model"]["use_entropy"] = bool(ov["use_entropy"])
            cfg["training"]["use_entropy"] = bool(ov["use_entropy"])
        if ov.get("entropy_fusion_mode") is not None:
            cfg["model"]["entropy_fusion_mode"] = str(ov["entropy_fusion_mode"]).strip()
        if ov.get("stem_stride") is not None:
            cfg["model"]["stem_stride"] = int(ov["stem_stride"])
        if ov.get("causal_padding") is not None:
            cfg["model"]["causal_padding"] = bool(ov["causal_padding"])

        # Dataset representation & Phase 05.1/06 DSP semantic overrides
        for ov_k, ds_k in (
            ("representation_mode", "representation_mode"),
            ("temporal_array_name", "temporal_array_name"),
            ("per_window_zscore_on_raw_256hz", "per_window_zscore_on_raw_256hz"),
            ("on_the_fly_256hz_multiband", "on_the_fly_256hz_multiband"),
            ("broadband_decimate_256_to_128hz", "broadband_decimate_256_to_128hz"),
            ("temporal_sfreq_hz", "temporal_sfreq_hz"),
            ("filter_causality", "filter_causality"),
            ("filter_family", "filter_family"),
            ("filter_coefficients_sha256", "filter_coefficients_sha256"),
            ("filtering_scope", "filtering_scope"),
            ("filter_state_policy", "filter_state_policy"),
            ("warmup_policy", "warmup_policy"),
            ("resampling_semantics", "resampling_semantics"),
            ("normalization_semantics", "normalization_semantics"),
            ("channel_mapping_sha256", "channel_mapping_sha256"),
            ("branch_mode", "branch_mode"),
        ):
            if ov.get(ov_k) is not None:
                cfg["dataset"][ds_k] = ov[ov_k]

        if cfg["dataset"].get("broadband_decimate_256_to_128hz"):
            if ov.get("temporal_sfreq_hz") is None and cfg["dataset"].get("temporal_sfreq_hz") in (None, 256, 256.0):
                cfg["dataset"]["temporal_sfreq_hz"] = 128.0
            elif float(cfg["dataset"].get("temporal_sfreq_hz", 128.0)) != 128.0:
                raise ConfigConflictError(
                    f"broadband_decimate_256_to_128hz=True contradicts temporal_sfreq_hz="
                    f"{cfg['dataset'].get('temporal_sfreq_hz')} (expected 128.0)."
                )

        if ov.get("loss_name") is not None:
            cfg["training"].setdefault("loss", {})
            cfg["training"]["loss"]["name"] = str(ov["loss_name"]).strip()
        if ov.get("loss_rank_weight") is not None:
            cfg["training"].setdefault("loss", {})
            cfg["training"]["loss"]["rank_weight"] = float(ov["loss_rank_weight"])
        if ov.get("loss_early_warning_boost") is not None:
            cfg["training"].setdefault("loss", {})
            cfg["training"]["loss"]["early_warning_boost"] = float(ov["loss_early_warning_boost"])
        if ov.get("entropy_iqr_clip") is not None:
            cfg["training"]["entropy_iqr_clip"] = float(ov["entropy_iqr_clip"])
        if ov.get("early_stopping_monitor") is not None:
            cfg["training"].setdefault("early_stopping", {})
            cfg["training"]["early_stopping"]["monitor"] = str(ov["early_stopping_monitor"]).strip()
        for ov_k, tr_k in (
            ("optimizer_name", "optimizer_name"),
            ("lr_init", "lr_init"),
            ("weight_decay", "weight_decay"),
        ):
            if ov.get(ov_k) is not None:
                cfg["training"][tr_k] = ov[ov_k]

        # Explicit EEG-ViT temporal_sfreq_hz propagation & fail-closed conflict guard
        resolved_mid = str(cfg["model"].get("model_id", "")).strip().lower()
        if resolved_mid == "eeg_vit":
            ds_sfreq = cfg["dataset"].get("temporal_sfreq_hz")
            mod_sfreq = cfg["model"].get("temporal_sfreq_hz")
            if ov.get("temporal_sfreq_hz") is not None:
                cfg["model"]["temporal_sfreq_hz"] = float(ov["temporal_sfreq_hz"])
            elif ds_sfreq is not None and mod_sfreq is not None:
                if not math.isclose(float(ds_sfreq), float(mod_sfreq), rel_tol=0.0, abs_tol=1e-6):
                    raise ConfigConflictError(
                        f"Sampling-rate conflict for eeg_vit: dataset.temporal_sfreq_hz={ds_sfreq} "
                        f"!= model.temporal_sfreq_hz={mod_sfreq}."
                    )
                cfg["model"]["temporal_sfreq_hz"] = float(ds_sfreq)
            elif ds_sfreq is not None:
                cfg["model"]["temporal_sfreq_hz"] = float(ds_sfreq)

        if ov.get("seed") is not None:
            seed_val = int(ov["seed"])
            cfg["reproducibility"]["train_seed"] = seed_val
            cfg["reproducibility"]["master_seed"] = seed_val
        if ov.get("split_seed") is not None:
            cfg["reproducibility"]["split_seed"] = int(ov["split_seed"])

        # Path overrides
        for ov_k, path_k in (
            ("cache_root", "cache_dir"),
            ("split_manifest", "split_manifest"),
            ("records_json", "records_json"),
            ("events_csv", "events_csv"),
            ("temporal_layer_rel", "temporal_layer_rel"),
            ("entropy_layer_rel", "entropy_layer_rel"),
        ):
            if ov.get(ov_k) is not None:
                cfg["paths"][path_k] = str(ov[ov_k])

        # Training overrides
        for ov_k, tr_k in (
            ("epochs", "epochs"),
            ("batch_size", "batch_size"),
            ("eval_batch_size", "eval_batch_size"),
            ("precision", "precision_mode"),
            ("precision_mode", "precision_mode"),
            ("sph_mode", "sph_mode"),
            ("imbalance_policy", "imbalance_policy"),
            ("augmentation", "augmentation_version"),
            ("augmentation_version", "augmentation_version"),
            ("max_runtime_seconds", "max_runtime_seconds"),
            ("deadline_safety_margin_s", "deadline_safety_margin_s"),
            ("sync_every_n_epochs", "sync_every_n_epochs"),
            ("sync_every_n_steps", "sync_every_n_steps"),
            ("keep_remote_generations", "keep_remote_generations"),
        ):
            if ov.get(ov_k) is not None:
                val = ov[ov_k]
                if tr_k == "augmentation_version" and isinstance(val, str) and val.strip().lower() == "none":
                    val = None
                cfg["training"][tr_k] = val

        # DataLoader overrides
        for ov_k, dl_k in (
            ("num_workers", "num_workers"),
            ("prefetch_factor", "prefetch_factor"),
            ("persistent_workers", "persistent_workers"),
        ):
            if ov.get(ov_k) is not None:
                cfg["dataloader"][dl_k] = ov[ov_k]

        # Inference overrides
        if ov.get("inference_roles") is not None:
            cfg["inference"]["roles"] = list(ov["inference_roles"])
        if ov.get("inference_batch_size") is not None:
            cfg["inference"]["batch_size"] = int(ov["inference_batch_size"])
        if ov.get("inference_sph_mode") is not None:
            cfg["inference"]["sph_mode"] = str(ov["inference_sph_mode"])

        # ── Fail-Closed Cross-Field & Manifest Contradiction Checks ───────────
        model_id = str(cfg["model"].get("model_id", "")).strip().lower()
        registered = list_registered_models()
        if not model_id or model_id not in registered:
            raise ConfigConflictError(
                f"Resolved model_id={model_id!r} is not registered. Registered models: {registered}."
            )

        branch = str(cfg.get("branch", "")).strip().lower()
        branch_mode = str(cfg["dataset"].get("branch_mode", "")).strip().lower()
        if branch not in ("branch_a", "branch_b"):
            raise ConfigConflictError(f"Unsupported branch={branch!r}; expected 'branch_a' or 'branch_b'.")
        if branch == "branch_a" and branch_mode and "branch_b" in branch_mode:
            raise ConfigConflictError(
                f"Branch conflict: branch='{branch}' contradicts dataset.branch_mode='{branch_mode}'."
            )
        if branch == "branch_b" and branch_mode and "branch_a" in branch_mode:
            raise ConfigConflictError(
                f"Branch conflict: branch='{branch}' contradicts dataset.branch_mode='{branch_mode}'."
            )

        temp_rel = str(cfg["paths"].get("temporal_layer_rel", "")).replace("\\", "/")
        ent_rel = str(cfg["paths"].get("entropy_layer_rel", "")).replace("\\", "/")
        patient_id = str(cfg["dataset"].get("patient_id", "")).strip()
        if not patient_id:
            raise ConfigConflictError("Resolved dataset.patient_id must be non-empty.")

        if temp_rel:
            if branch == "branch_b" and "branch_a/" in temp_rel:
                raise ConfigConflictError(
                    f"Branch conflict: branch='branch_b' cannot point to Branch A path '{temp_rel}'."
                )
            if branch == "branch_a" and "branch_b/" in temp_rel:
                raise ConfigConflictError(
                    f"Branch conflict: branch='branch_a' contradicts Branch B path '{temp_rel}'."
                )
            rel_parts = [p for p in temp_rel.split("/") if p]
            if rel_parts and rel_parts[-1].startswith("chb") and rel_parts[-1] != patient_id:
                raise ConfigConflictError(
                    f"Patient conflict: dataset.patient_id='{patient_id}' contradicts temporal_layer_rel='{temp_rel}'."
                )
        if ent_rel and ent_rel.lower() != "none":
            if branch == "branch_b" and "branch_a/" in ent_rel:
                raise ConfigConflictError(
                    f"Branch conflict: branch='branch_b' cannot point entropy_layer_rel to Branch A path '{ent_rel}'."
                )
            if branch == "branch_a" and "branch_b/" in ent_rel:
                raise ConfigConflictError(
                    f"Branch conflict: branch='branch_a' contradicts Branch B entropy_layer_rel '{ent_rel}'."
                )
            ent_parts = [p for p in ent_rel.split("/") if p]
            if ent_parts and ent_parts[-1].startswith("chb") and ent_parts[-1] != patient_id:
                raise ConfigConflictError(
                    f"Patient conflict: dataset.patient_id='{patient_id}' contradicts entropy_layer_rel='{ent_rel}'."
                )

        if validate_manifests_on_disk:
            sm_raw = cfg["paths"].get("split_manifest")
            if sm_raw:
                sm_path = _resolve_path(sm_raw, base=base_dir)
                if sm_path.is_file():
                    sm_data = json.loads(sm_path.read_text(encoding="utf-8"))
                    sm_pid = str(sm_data.get("patient_id", ""))
                    if sm_pid and sm_pid != patient_id:
                        raise ConfigConflictError(
                            f"Patient conflict: dataset.patient_id='{patient_id}' contradicts "
                            f"split_manifest '{sm_path.name}' patient_id='{sm_pid}'."
                        )
                    cfg_proto = str(cfg["dataset"].get("protocol_id", "")).strip()
                    sm_proto = str(sm_data.get("protocol_id", "")).strip()
                    if cfg_proto and sm_proto and cfg_proto != sm_proto:
                        raise ConfigConflictError(
                            f"Protocol conflict: dataset.protocol_id='{cfg_proto}' contradicts "
                            f"split_manifest '{sm_path.name}' protocol_id='{sm_proto}'."
                        )

            rj_raw = cfg["paths"].get("records_json")
            if rj_raw:
                rj_path = _resolve_path(rj_raw, base=base_dir)
                if rj_path.is_file():
                    rj_data = json.loads(rj_path.read_text(encoding="utf-8"))
                    rj_pid = str(rj_data.get("patient_id", "")) if isinstance(rj_data, Mapping) else ""
                    if rj_pid and rj_pid != patient_id:
                        raise ConfigConflictError(
                            f"Patient conflict: dataset.patient_id='{patient_id}' contradicts "
                            f"records_json '{rj_path.name}' patient_id='{rj_pid}'."
                        )

        cfg["_resolved_meta"] = {
            "source_yaml": str(yaml_path),
            "effective_config_sha256": _sha256_canonical(cfg),
        }
        return cfg

    @staticmethod
    def write_effective_config_yaml(resolved_cfg: Mapping[str, Any], dest_path: Path | str) -> Path:
        """Atomically persist the resolved effective configuration YAML."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
        try:
            text = yaml.safe_dump(dict(resolved_cfg), sort_keys=False)
            with tmp.open("wb") as fh:
                fh.write(text.encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return dest
