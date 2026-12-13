"""Single canonical fail-closed split manifest reader and fold integrity enforcer (Task P03.02).

Parses official Phase 01 split manifests (`chb01_split_manifest_A1.json` / `A0`), patient
records (`data_manifests/<patient>_records.json`), and seizure events
(`data_manifests/<patient>_seizure_events.csv`), reconciles exact window indices against
on-disk Layer-3/Layer-4 shard `start_samples`/`end_samples`, and FAILS CLOSED on any
missing key, schema mismatch, role overlap, event-group overlap, or shard misalignment.

Never hardcodes record names (`chb01_rec_003`) and never falls back silently to all records.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.integrity import compute_dataset_fingerprint
from src.data.manifest import read_records_json, read_seizure_events_csv
from src.data.schema import (
    LabelClass,
    ProtocolId,
    RecordMetadata,
    SeizureEvent,
    SplitRole,
    WindowIndexRecord,
)
from src.data.timeline import LabelingConfig, PatientTimeline, build_patient_timeline, index_windows
from src.preprocessing.storage import ShardState, shard_meta_path

REQUIRED_SPLIT_ROLES: tuple[str, ...] = (
    SplitRole.FIT_TRAIN.value,
    SplitRole.INNER_VALIDATION.value,
    SplitRole.CALIBRATION.value,
    SplitRole.OUTER_TEST.value,
)

SPH_MODES: frozenset[str] = frozenset({"exclude", "countdown", "plateau"})


class SplitIntegrityError(ValueError):
    """Raised whenever a split manifest or shard window alignment fails fail-closed checks."""


class DataLeakageError(ValueError):
    """Raised whenever non-fit_train windows or target/oracle fields leak into fitting/augmentation."""


def _sha256_canonical_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_shard_meta_dict(shard_dir: Path, record_id: str) -> dict[str, Any]:
    meta_file = shard_meta_path(shard_dir, record_id)
    if not meta_file.is_file():
        raise SplitIntegrityError(f"Required shard metadata missing for '{record_id}': {meta_file}")
    try:
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SplitIntegrityError(f"Corrupt shard metadata JSON '{meta_file}': {exc}") from exc
    if str(payload.get("state", "")) != ShardState.COMPLETE.value:
        raise SplitIntegrityError(
            f"Shard '{record_id}' in '{shard_dir}' is not COMPLETE (state={payload.get('state')!r})."
        )
    return payload


_CONTINUOUS_ARRAY_CANDIDATES: tuple[str, ...] = (
    "filtered_eeg_uv",
    "raw_eeg_uv",
    "eeg",
)


def _read_shard_sample_bounds(shard_dir: Path, record_id: str) -> tuple[np.ndarray, np.ndarray]:
    meta = _load_shard_meta_dict(shard_dir, record_id)
    arrays = meta.get("arrays", {})
    if "start_samples" not in arrays or "end_samples" not in arrays:
        raise SplitIntegrityError(
            f"Shard '{record_id}' in '{shard_dir}' missing start_samples/end_samples arrays."
        )
    s_path = shard_dir / str(arrays["start_samples"]["filename"])
    e_path = shard_dir / str(arrays["end_samples"]["filename"])
    if not s_path.is_file() or not e_path.is_file():
        raise SplitIntegrityError(
            f"Missing start_samples/end_samples .npy files for '{record_id}' in '{shard_dir}'."
        )
    starts = np.array(np.load(s_path, mmap_mode="r", allow_pickle=False), dtype=np.int64, copy=True)
    ends = np.array(np.load(e_path, mmap_mode="r", allow_pickle=False), dtype=np.int64, copy=True)
    if starts.ndim != 1 or ends.ndim != 1 or len(starts) != len(ends):
        raise SplitIntegrityError(
            f"Malformed start_samples/end_samples shapes for '{record_id}': {starts.shape} vs {ends.shape}"
        )
    return starts, ends


def _inspect_shard_bounds_or_continuous(
    shard_dir: Path,
    record_id: str,
) -> tuple[str, Any]:
    """Inspect a COMPLETE shard as either windowed `(start_samples, end_samples)` or continuous 2D `[C, N]`.

    Supports Layer-2 continuous `256 Hz` shards (`filtered_eeg_uv`, `raw_eeg_uv`) alongside
    Layer-3/Layer-4 windowed shards without weakening fail-closed completeness or bounds checks.
    """
    meta = _load_shard_meta_dict(shard_dir, record_id)
    arrays = meta.get("arrays", {})
    if not isinstance(arrays, Mapping):
        raise SplitIntegrityError(f"Shard '{record_id}' in '{shard_dir}' has malformed 'arrays' metadata.")

    if "start_samples" in arrays and "end_samples" in arrays:
        return "windowed", _read_shard_sample_bounds(shard_dir, record_id)

    # Check for continuous 2D signal array ([C, N_samples]).
    cont_name: str | None = None
    for cand in _CONTINUOUS_ARRAY_CANDIDATES:
        spec = arrays.get(cand)
        if isinstance(spec, Mapping) and len(spec.get("shape", [])) == 2:
            cont_name = cand
            break
    if cont_name is None:
        two_d_keys = [
            k for k, spec in arrays.items() if isinstance(spec, Mapping) and len(spec.get("shape", [])) == 2
        ]
        if len(two_d_keys) == 1:
            cont_name = two_d_keys[0]

    if cont_name is None:
        raise SplitIntegrityError(
            f"Shard '{record_id}' in '{shard_dir}' missing start_samples/end_samples arrays "
            f"and has no recognizable continuous 2D signal array (available={sorted(arrays.keys())})."
        )

    spec = arrays[cont_name]
    sig_path = shard_dir / str(spec["filename"])
    if not sig_path.is_file():
        raise SplitIntegrityError(
            f"Missing continuous signal .npy file '{sig_path}' for '{record_id}' in '{shard_dir}'."
        )
    expected_shape = tuple(int(v) for v in spec["shape"])
    mm = np.load(sig_path, mmap_mode="r", allow_pickle=False)
    try:
        actual_shape = tuple(int(v) for v in mm.shape)
    finally:
        handle = getattr(mm, "_mmap", None)
        if handle is not None:
            handle.close()
    if len(actual_shape) != 2 or actual_shape != expected_shape or actual_shape[0] < 1 or actual_shape[1] < 1:
        raise SplitIntegrityError(
            f"Malformed continuous shard '{record_id}' array '{cont_name}' in '{shard_dir}': "
            f"disk_shape={actual_shape} vs meta_shape={expected_shape}."
        )
    extra = meta.get("extra", {})
    raw_sf = extra.get("sfreq_hz") if isinstance(extra, Mapping) else None
    if raw_sf is None and (
        "128hz" in str(cont_name).lower() or "128hz" in str(shard_dir.name).lower()
    ):
        raw_sf = 128.0
    return "continuous", {
        "array_name": cont_name,
        "n_channels": int(actual_shape[0]),
        "n_samples": int(actual_shape[1]),
        "sfreq_hz": None if raw_sf is None else float(raw_sf),
        "shard_dir": str(shard_dir),
    }


@dataclass(frozen=True)
class CanonicalSplitFold:
    """Validated, pairwise-disjoint 4-role fold loaded fail-closed from a canonical split manifest."""

    patient_id: str
    protocol_id: str
    fold_id: int
    split_seed: int
    preictal_horizon_s: float
    sph_s: float
    post_ictal_s: float
    label_smooth: float
    channel_mapping_id: str
    dataset_fingerprint: str
    split_fingerprint: str
    role_record_ids: Mapping[str, tuple[str, ...]]
    role_filenames: Mapping[str, tuple[str, ...]]
    role_event_ids: Mapping[str, tuple[str, ...]]
    role_dependency_group_ids: Mapping[str, tuple[str, ...]]
    role_samples: Mapping[str, tuple[Any, ...]]  # tuple[WindowSampleRef, ...]

    @property
    def fit_train_record_ids(self) -> tuple[str, ...]:
        return self.role_record_ids[SplitRole.FIT_TRAIN.value]

    @property
    def inner_validation_record_ids(self) -> tuple[str, ...]:
        return self.role_record_ids[SplitRole.INNER_VALIDATION.value]

    @property
    def calibration_record_ids(self) -> tuple[str, ...]:
        return self.role_record_ids[SplitRole.CALIBRATION.value]

    @property
    def outer_test_record_ids(self) -> tuple[str, ...]:
        return self.role_record_ids[SplitRole.OUTER_TEST.value]

    @property
    def fit_train_window_ids(self) -> frozenset[str]:
        return frozenset(s.window_id for s in self.role_samples[SplitRole.FIT_TRAIN.value])

    @property
    def inner_validation_window_ids(self) -> frozenset[str]:
        return frozenset(s.window_id for s in self.role_samples[SplitRole.INNER_VALIDATION.value])

    @property
    def calibration_window_ids(self) -> frozenset[str]:
        return frozenset(s.window_id for s in self.role_samples[SplitRole.CALIBRATION.value])

    @property
    def outer_test_window_ids(self) -> frozenset[str]:
        return frozenset(s.window_id for s in self.role_samples[SplitRole.OUTER_TEST.value])

    def non_fit_train_window_ids(self) -> frozenset[str]:
        return (
            self.inner_validation_window_ids
            | self.calibration_window_ids
            | self.outer_test_window_ids
        )

    def samples_for_role(
        self,
        role: SplitRole | str,
        *,
        sph_mode: str = "countdown",
        include_excluded: bool = False,
    ) -> list[Any]:
        """Return WindowSampleRefs for one role, optionally transforming SPH supervision targets.

        sph_mode:
          - 'exclude': omit label_class == 'sph' windows (recommended for fit_train supervision
            so the model is not forced to chase late <60s onset windows scored FN_late).
          - 'countdown': retain exact reference continuous urgency targets (matching v17).
          - 'plateau': retain SPH windows with target clamped to urgency at tts == sph_s.
        """
        from src.training.datasets import WindowSampleRef

        role_key = role.value if isinstance(role, SplitRole) else str(role).strip()
        if role_key not in self.role_samples:
            raise SplitIntegrityError(f"Unknown split role {role_key!r}; expected one of {REQUIRED_SPLIT_ROLES}.")
        if sph_mode not in SPH_MODES:
            raise ValueError(f"Unsupported sph_mode={sph_mode!r}; expected one of {sorted(SPH_MODES)}.")

        plateau_raw = max(0.0, 1.0 - (self.sph_s / max(self.preictal_horizon_s, 1e-6)))
        plateau_label = float(plateau_raw * (1.0 - self.label_smooth) + 0.5 * self.label_smooth)

        out: list[WindowSampleRef] = []
        for s in self.role_samples[role_key]:
            if not include_excluded and s.label_class in (
                LabelClass.ICTAL.value,
                LabelClass.POSTICTAL.value,
                LabelClass.EXCLUDED.value,
            ):
                continue
            if s.label_class == LabelClass.SPH.value:
                if sph_mode == "exclude":
                    continue
                if sph_mode == "plateau":
                    out.append(
                        WindowSampleRef(
                            patient_id=s.patient_id,
                            record_id=s.record_id,
                            window_id=s.window_id,
                            local_window_idx=s.local_window_idx,
                            start_sample=s.start_sample,
                            end_sample=s.end_sample,
                            label=plateau_label,
                            label_class=s.label_class,
                            tts=s.tts,
                            event_id=s.event_id,
                            sampling_rate=s.sampling_rate,
                            segment_id=s.segment_id,
                            patient_start_time=s.patient_start_time,
                            patient_end_time=s.patient_end_time,
                        )
                    )
                    continue
            out.append(s)
        return out

    def assert_strict_disjointness(self) -> dict[str, Any]:
        """Assert pairwise disjointness across all 4 roles at record, window, event, and group levels."""
        for idx_a in range(len(REQUIRED_SPLIT_ROLES)):
            for idx_b in range(idx_a + 1, len(REQUIRED_SPLIT_ROLES)):
                ra = REQUIRED_SPLIT_ROLES[idx_a]
                rb = REQUIRED_SPLIT_ROLES[idx_b]

                rec_ov = sorted(set(self.role_record_ids[ra]) & set(self.role_record_ids[rb]))
                if rec_ov:
                    raise SplitIntegrityError(f"Fold {self.fold_id} record overlap ({ra} & {rb}): {rec_ov}")

                win_ov = sorted(
                    {s.window_id for s in self.role_samples[ra]}
                    & {s.window_id for s in self.role_samples[rb]}
                )
                if win_ov:
                    raise SplitIntegrityError(
                        f"Fold {self.fold_id} window overlap ({ra} & {rb}): {len(win_ov)} windows (e.g. {win_ov[:3]})"
                    )

                ev_ov = sorted(set(self.role_event_ids[ra]) & set(self.role_event_ids[rb]))
                if ev_ov:
                    raise SplitIntegrityError(f"Fold {self.fold_id} event overlap ({ra} & {rb}): {ev_ov}")

                grp_ov = sorted(
                    set(self.role_dependency_group_ids[ra]) & set(self.role_dependency_group_ids[rb])
                )
                if grp_ov:
                    raise SplitIntegrityError(
                        f"Fold {self.fold_id} dependency group overlap ({ra} & {rb}): {grp_ov}"
                    )

        return {
            "fold_id": self.fold_id,
            "disjoint_verified": True,
            "role_record_counts": {r: len(self.role_record_ids[r]) for r in REQUIRED_SPLIT_ROLES},
            "role_window_counts": {r: len(self.role_samples[r]) for r in REQUIRED_SPLIT_ROLES},
        }


class CanonicalSplitReader:
    """Fail-closed reader for Phase 01 canonical split manifests + Phase 02 shard bounds."""

    def __init__(
        self,
        *,
        split_manifest_path: Path | str,
        records_manifest_path: Path | str,
        seizure_events_path: Path | str,
        window_s: float = 10.0,
        step_s: float = 5.0,
        label_smooth: float = 0.03,
        gap_tolerance_s: float = 30.0,
    ) -> None:
        self.split_manifest_path = Path(split_manifest_path)
        self.records_manifest_path = Path(records_manifest_path)
        self.seizure_events_path = Path(seizure_events_path)
        self.window_s = float(window_s)
        self.step_s = float(step_s)
        self.label_smooth = float(label_smooth)
        self.gap_tolerance_s = float(gap_tolerance_s)

        if not self.split_manifest_path.is_file():
            raise SplitIntegrityError(f"Split manifest not found: {self.split_manifest_path}")
        if not self.records_manifest_path.is_file():
            raise SplitIntegrityError(f"Records manifest not found: {self.records_manifest_path}")
        if not self.seizure_events_path.is_file():
            raise SplitIntegrityError(f"Seizure events CSV not found: {self.seizure_events_path}")

        try:
            self._manifest: dict[str, Any] = json.loads(
                self.split_manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise SplitIntegrityError(
                f"Failed to parse split manifest '{self.split_manifest_path}': {exc}"
            ) from exc

        self._validate_top_level_manifest()
        self._records: list[RecordMetadata] = read_records_json(self.records_manifest_path)
        self._events: list[SeizureEvent] = read_seizure_events_csv(self.seizure_events_path)
        if not self._records:
            raise SplitIntegrityError(f"No records loaded from '{self.records_manifest_path}'.")

        self.patient_id: str = str(self._manifest["patient_id"])
        self.protocol_id: str = str(self._manifest["protocol_id"])
        self.split_seed: int = int(self._manifest["split_seed"])
        self.preictal_horizon_s: float = float(self._manifest["preictal_horizon_s"])
        self.sph_s: float = float(self._manifest["sph_s"])
        self.post_ictal_s: float = float(self._manifest["post_ictal_s"])

        ch_ids = sorted({r.channel_mapping_id for r in self._records if r.channel_mapping_id})
        if len(ch_ids) != 1:
            raise SplitIntegrityError(
                f"Expected exactly 1 canonical channel_mapping_id across records, found {ch_ids}."
            )
        self.channel_mapping_id: str = ch_ids[0]
        self.dataset_fingerprint: str = compute_dataset_fingerprint(
            {r.filename: r.sha256 for r in self._records}
        )
        self.split_fingerprint: str = _sha256_canonical_json(self._manifest)

        self._timeline: PatientTimeline = build_patient_timeline(
            self._records,
            self._events,
            gap_tolerance_s=self.gap_tolerance_s,
        )
        proto_enum = ProtocolId(self.protocol_id)
        all_windows: list[WindowIndexRecord] = index_windows(
            self._timeline,
            channel_mapping_id=self.channel_mapping_id,
            config=LabelingConfig(
                window_s=self.window_s,
                step_s=self.step_s,
                preictal_horizon_s=self.preictal_horizon_s,
                sph_s=self.sph_s,
                post_ictal_s=self.post_ictal_s,
                label_smooth=self.label_smooth,
                protocol=proto_enum,
            ),
        )
        self._windows_by_record: dict[str, list[WindowIndexRecord]] = {}
        for w in all_windows:
            self._windows_by_record.setdefault(w.record_id, []).append(w)

    def _validate_top_level_manifest(self) -> None:
        required_keys = (
            "patient_id",
            "protocol_id",
            "preictal_horizon_s",
            "sph_s",
            "post_ictal_s",
            "split_seed",
            "folds",
        )
        missing = [k for k in required_keys if k not in self._manifest]
        if missing:
            raise SplitIntegrityError(f"Split manifest missing mandatory top-level keys: {missing}")
        folds = self._manifest["folds"]
        if not isinstance(folds, list) or len(folds) == 0:
            raise SplitIntegrityError("Split manifest 'folds' must be a non-empty list.")

    @property
    def n_folds(self) -> int:
        return len(self._manifest["folds"])

    def available_fold_ids(self) -> list[int]:
        return [int(f["fold_id"]) for f in self._manifest["folds"]]

    def load_fold(
        self,
        fold_id: int,
        *,
        shard_dirs_to_verify: Sequence[Path | str | None] = (),
        roles_to_verify_on_disk: Sequence[SplitRole | str] | None = None,
        check_manifest_counts: bool = True,
    ) -> CanonicalSplitFold:
        """Load one fold fail-closed, verifying 4-role disjointness and optional shard bounds."""
        from src.training.datasets import WindowSampleRef

        fold_entry: dict[str, Any] | None = None
        for f in self._manifest["folds"]:
            if int(f.get("fold_id", -1)) == int(fold_id):
                fold_entry = f
                break
        if fold_entry is None:
            raise SplitIntegrityError(
                f"Fold {fold_id} not found in '{self.split_manifest_path}'; "
                f"available={self.available_fold_ids()}"
            )

        roles_raw = fold_entry.get("roles")
        if not isinstance(roles_raw, dict):
            raise SplitIntegrityError(
                f"Fold {fold_id} missing mandatory 'roles' mapping (refusing legacy fallback keys)."
            )

        missing_roles = [r for r in REQUIRED_SPLIT_ROLES if r not in roles_raw]
        if missing_roles:
            raise SplitIntegrityError(f"Fold {fold_id} missing mandatory roles: {missing_roles}")

        verify_dirs = [Path(d) for d in shard_dirs_to_verify if d is not None]
        verify_role_set = (
            set(REQUIRED_SPLIT_ROLES)
            if roles_to_verify_on_disk is None
            else {r.value if isinstance(r, SplitRole) else str(r) for r in roles_to_verify_on_disk}
        )

        role_record_ids: dict[str, tuple[str, ...]] = {}
        role_filenames: dict[str, tuple[str, ...]] = {}
        role_event_ids: dict[str, tuple[str, ...]] = {}
        role_dep_groups: dict[str, tuple[str, ...]] = {}
        role_samples: dict[str, tuple[WindowSampleRef, ...]] = {}

        rec_lookup = {r.record_id: r for r in self._records}

        for role_name in REQUIRED_SPLIT_ROLES:
            entry = roles_raw[role_name]
            if not isinstance(entry, dict):
                raise SplitIntegrityError(f"Fold {fold_id} role '{role_name}' must be a mapping.")
            rids = entry.get("record_ids")
            if not isinstance(rids, list) or len(rids) == 0:
                raise SplitIntegrityError(
                    f"Fold {fold_id} role '{role_name}' has missing or empty 'record_ids'."
                )
            rids_tuple = tuple(str(x) for x in rids)
            if len(set(rids_tuple)) != len(rids_tuple):
                raise SplitIntegrityError(f"Fold {fold_id} role '{role_name}' contains duplicate record_ids.")

            fnames = tuple(str(x) for x in entry.get("filenames", []))
            eids = tuple(str(x) for x in entry.get("event_ids", []))
            gids = tuple(str(x) for x in entry.get("dependency_group_ids", []))

            role_record_ids[role_name] = rids_tuple
            role_filenames[role_name] = fnames
            role_event_ids[role_name] = eids
            role_dep_groups[role_name] = gids

            samples_list: list[WindowSampleRef] = []
            for rid in rids_tuple:
                if rid not in rec_lookup:
                    raise SplitIntegrityError(f"Record '{rid}' in fold {fold_id} missing from records manifest.")
                win_rows = self._windows_by_record.get(rid, [])
                if not win_rows:
                    raise SplitIntegrityError(f"No indexed windows found for record '{rid}'.")

                # Verify exact local shard alignment when shard_dirs_to_verify are provided.
                # Supports both windowed shards (Layer 3 / Layer 4) and continuous 2D shards (Layer 2 `filtered_eeg_uv`).
                shard_bounds: tuple[np.ndarray, np.ndarray] | None = None
                continuous_specs: list[dict[str, Any]] = []
                if verify_dirs and role_name in verify_role_set:
                    for sdir in verify_dirs:
                        kind, payload = _inspect_shard_bounds_or_continuous(sdir, rid)
                        if kind == "windowed":
                            starts, ends = payload
                            if shard_bounds is None:
                                shard_bounds = (starts, ends)
                            else:
                                if not (
                                    np.array_equal(shard_bounds[0], starts)
                                    and np.array_equal(shard_bounds[1], ends)
                                ):
                                    raise SplitIntegrityError(
                                        f"Layer start/end sample mismatch across shard dirs for '{rid}'."
                                    )
                        else:
                            continuous_specs.append(payload)

                    if shard_bounds is not None and len(shard_bounds[0]) != len(win_rows):
                        raise SplitIntegrityError(
                            f"Window count mismatch for '{rid}': shard={len(shard_bounds[0])} "
                            f"vs timeline index={len(win_rows)}."
                        )

                    if continuous_specs:
                        idx_min_start = min(int(w.window_start_sample) for w in win_rows)
                        idx_max_end = max(int(w.window_end_sample) for w in win_rows)
                        ref_sf = (
                            float(win_rows[0].sampling_rate)
                            if float(win_rows[0].sampling_rate) > 0.0
                            else 256.0
                        )
                        if shard_bounds is not None and len(shard_bounds[1]) > 0:
                            idx_min_start = min(idx_min_start, int(np.min(shard_bounds[0])))
                            idx_max_end = max(idx_max_end, int(np.max(shard_bounds[1])))
                        for cspec in continuous_specs:
                            n_cont = int(cspec["n_samples"])
                            shard_sf = cspec.get("sfreq_hz")
                            if shard_sf is not None and abs(float(shard_sf) - ref_sf) > 1e-3:
                                scale = float(shard_sf) / ref_sf
                                eff_min_start = int(round(idx_min_start * scale))
                                eff_max_end = int(round(idx_max_end * scale))
                            else:
                                eff_min_start = idx_min_start
                                eff_max_end = idx_max_end
                            if eff_min_start < 0 or eff_max_end > n_cont:
                                raise SplitIntegrityError(
                                    f"Continuous shard '{rid}' ({cspec['array_name']} in {cspec['shard_dir']}) "
                                    f"sample span [0, {n_cont}] cannot cover indexed window bounds "
                                    f"[{eff_min_start}, {eff_max_end}] (ref=[{idx_min_start}, {idx_max_end}], "
                                    f"shard_sf={shard_sf}, ref_sf={ref_sf})."
                                )

                for local_idx, w in enumerate(win_rows):
                    if shard_bounds is not None:
                        sh_s = int(shard_bounds[0][local_idx])
                        sh_e = int(shard_bounds[1][local_idx])
                        if sh_s != int(w.window_start_sample) or sh_e != int(w.window_end_sample):
                            raise SplitIntegrityError(
                                f"Shard sample bound mismatch for '{w.window_id}' (local_idx={local_idx}): "
                                f"shard=({sh_s},{sh_e}) != index=({w.window_start_sample},{w.window_end_sample})."
                            )
                    samples_list.append(
                        WindowSampleRef(
                            patient_id=w.patient_id,
                            record_id=w.record_id,
                            window_id=w.window_id,
                            local_window_idx=local_idx,
                            start_sample=int(w.window_start_sample),
                            end_sample=int(w.window_end_sample),
                            label=float(w.label),
                            label_class=str(w.label_class),
                            tts=float(w.tts) if not math.isnan(w.tts) else float("nan"),
                            event_id=w.event_id,
                            sampling_rate=float(w.sampling_rate),
                            segment_id=str(w.segment_id),
                            patient_start_time=float(w.patient_start_time),
                            patient_end_time=float(w.patient_end_time),
                        )
                    )

            if check_manifest_counts:
                exp_total = entry.get("n_windows_total")
                if exp_total is not None and len(samples_list) != int(exp_total):
                    raise SplitIntegrityError(
                        f"Fold {fold_id} role '{role_name}' n_windows_total mismatch: "
                        f"indexed={len(samples_list)} != manifest={exp_total}"
                    )
                exp_valid = entry.get("n_windows_valid")
                actual_valid = sum(
                    1
                    for s in samples_list
                    if s.label_class
                    not in (LabelClass.ICTAL.value, LabelClass.POSTICTAL.value, LabelClass.EXCLUDED.value)
                )
                if exp_valid is not None and actual_valid != int(exp_valid):
                    raise SplitIntegrityError(
                        f"Fold {fold_id} role '{role_name}' n_windows_valid mismatch: "
                        f"indexed={actual_valid} != manifest={exp_valid}"
                    )

            role_samples[role_name] = tuple(samples_list)

        fold = CanonicalSplitFold(
            patient_id=self.patient_id,
            protocol_id=self.protocol_id,
            fold_id=int(fold_id),
            split_seed=self.split_seed,
            preictal_horizon_s=self.preictal_horizon_s,
            sph_s=self.sph_s,
            post_ictal_s=self.post_ictal_s,
            label_smooth=self.label_smooth,
            channel_mapping_id=self.channel_mapping_id,
            dataset_fingerprint=self.dataset_fingerprint,
            split_fingerprint=self.split_fingerprint,
            role_record_ids=role_record_ids,
            role_filenames=role_filenames,
            role_event_ids=role_event_ids,
            role_dependency_group_ids=role_dep_groups,
            role_samples=role_samples,
        )
        fold.assert_strict_disjointness()
        return fold


def compute_fit_train_window_ids_sha256(
    fold: CanonicalSplitFold,
    *,
    sph_mode: str = "exclude",
) -> tuple[str, int]:
    """Compute canonical `fit_train` window-ID SHA-256 directly in memory with ZERO disk I/O.

    Produces the exact same digest as `RobustEntropyNormalizer.fitted_window_ids_sha256_`
    so `use_entropy=False` runs preserve 100% fingerprint compatibility with historical
    checkpoints while eliminating all Layer-3 entropy `.npy` reads.
    """
    from src.training.datasets import _sha256_window_ids

    fit_samples = fold.samples_for_role(SplitRole.FIT_TRAIN, sph_mode=sph_mode)
    if not fit_samples:
        raise SplitIntegrityError(f"Fold {fold.fold_id} fit_train has 0 windows for sph_mode={sph_mode!r}.")
    sorted_ids = tuple(sorted(str(s.window_id) for s in fit_samples))
    return _sha256_window_ids(sorted_ids), len(sorted_ids)


def fit_fold_entropy_normalizer(
    fold: CanonicalSplitFold,
    entropy_layer_dir: Path | str,
    *,
    sph_mode: str = "exclude",
    entropy_array_names: Sequence[str] = ("SE", "SPE", "PE"),
    iqr_floor: float = 1e-6,
    iqr_clip: float | None = None,
) -> Any:
    """Fit RobustEntropyNormalizer strictly on fold.fit_train windows with window_id provenance."""
    from src.training.datasets import RobustEntropyNormalizer

    e_dir = Path(entropy_layer_dir)
    fit_samples = fold.samples_for_role(SplitRole.FIT_TRAIN, sph_mode=sph_mode)
    if not fit_samples:
        raise SplitIntegrityError(f"Fold {fold.fold_id} fit_train has 0 windows for normalizer fit.")

    by_record: dict[str, list[Any]] = {}
    for s in fit_samples:
        by_record.setdefault(s.record_id, []).append(s)

    chunks: list[np.ndarray] = []
    window_ids: list[str] = []
    for rec_id in sorted(by_record.keys()):
        meta = _load_shard_meta_dict(e_dir, rec_id)
        arrays = meta["arrays"]
        recs = by_record[rec_id]
        idx = np.asarray([r.local_window_idx for r in recs], dtype=np.int64)
        parts = []
        for name in entropy_array_names:
            if name not in arrays:
                raise SplitIntegrityError(f"Missing entropy array '{name}' in '{rec_id}'.")
            mm = np.load(e_dir / str(arrays[name]["filename"]), mmap_mode="r", allow_pickle=False)
            try:
                parts.append(np.array(mm[idx], dtype=np.float32, copy=True))
            finally:
                handle = getattr(mm, "_mmap", None)
                if handle is not None:
                    handle.close()
        chunks.append(np.concatenate(parts, axis=1))
        window_ids.extend(r.window_id for r in recs)

    fit_matrix = np.concatenate(chunks, axis=0)
    norm = RobustEntropyNormalizer(iqr_floor=iqr_floor, iqr_clip=iqr_clip)
    norm.fit(
        fit_matrix,
        split_role=SplitRole.FIT_TRAIN,
        fold_id=fold.fold_id,
        window_ids=window_ids,
        split_fold=fold,
    )
    return norm
