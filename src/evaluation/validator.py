"""Prediction bundle validation, anti-outer-test leakage guards, and layered evaluation identity (Phase 04).

Enforces fail-closed validation on canonical 23-column streaming prediction bundles:
  1. Verifies `predictions_manifest.sha256.json` completeness, SHA-256 digests, and byte sizes.
  2. Rejects non-finite (`NaN`/`Inf`) or out-of-range (`raw_prediction not in [0, 1]`) values.
  3. Enforces strict chronological ordering and duplicate-timestamp rejection (`TimelineOrderError`).
  4. Reconciles exact `(split_role, record_id, window_id, continuous_target, label_class)` against
     `CanonicalSplitFold`, classifying incomplete bundles as `PARTIAL` or `FAILED` (never silently dropping).
  5. Enforces `assert_no_outer_test_leakage(...)` (`OuterTestLeakageError`) across calibration, APT,
     LTT, and alarm-policy tuning.
  6. Implements layered DAG `EvaluationIdentityContract` fingerprints so threshold edits never
     invalidate raw predictions/checkpoints and calibration edits only invalidate downstream directories.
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
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.data.schema import SplitRole
from src.training.inference import PREDICTION_COLUMNS_23
from src.training.split_reader import CanonicalSplitFold

EVALUATION_SCHEMA_VERSION: str = "1.0.0"

OUTER_TEST_ROLE: str = SplitRole.OUTER_TEST.value


class PredictionValidationError(ValueError):
    """Raised when a prediction bundle fails schema, checksum, range, or completeness validation."""


class OuterTestLeakageError(ValueError):
    """Raised immediately whenever ANY `outer_test` row enters calibration, APT, LTT, or policy tuning."""


class TimelineOrderError(ValueError):
    """Raised fail-closed on duplicate timestamps, duplicate window IDs, or non-monotonic ordering."""


def sha256_canonical_json(payload: Any) -> str:
    """Deterministic SHA-256 over canonical sorted compact JSON."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    """Streamed SHA-256 hex digest of an on-disk file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> tuple[str, int]:
    """Atomically write JSON with fsync and return `(sha256, byte_size)`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        return hashlib.sha256(data).hexdigest(), len(data)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and NumPy scalars into strict RFC 8259 JSON primitives."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, np.ndarray):
        return [sanitize_json_value(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def write_verified_json_artifact(
    artifact_path: Path | str,
    payload: Mapping[str, Any],
    *,
    identity_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write a JSON artifact atomically alongside a `.sha256.json` integrity sidecar."""
    dest = Path(artifact_path)
    clean_payload = sanitize_json_value(dict(payload))
    sha, byte_size = write_json_atomic(dest, clean_payload)
    sidecar_path = dest.with_name(f"{dest.name}.sha256.json")
    sidecar = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "artifact_file": dest.name,
        "sha256": sha,
        "byte_size": byte_size,
        "identity_fingerprints": dict(identity_fingerprints or {}),
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(sidecar_path, sidecar)
    return {
        "artifact_path": str(dest),
        "sidecar_path": str(sidecar_path),
        "sha256": sha,
        "byte_size": byte_size,
    }


def can_resume_verified_json_artifact(
    artifact_path: Path | str,
    *,
    expected_fingerprints: Mapping[str, str],
) -> tuple[bool, dict[str, Any] | None]:
    """Check whether a JSON sub-artifact exists, passes SHA-256 verification, and matches fingerprints."""
    dest = Path(artifact_path)
    sidecar_path = dest.with_name(f"{dest.name}.sha256.json")
    if not dest.is_file() or not sidecar_path.is_file():
        return False, None
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(sidecar, Mapping):
            return False, None
        actual_bytes = int(dest.stat().st_size)
        if actual_bytes != int(sidecar.get("byte_size", -1)):
            return False, None
        if sha256_file(dest).lower() != str(sidecar.get("sha256", "")).lower():
            return False, None
        stored_fps = sidecar.get("identity_fingerprints")
        if not isinstance(stored_fps, Mapping):
            return False, None
        for key, exp_val in expected_fingerprints.items():
            if str(stored_fps.get(key, "")) != str(exp_val):
                return False, None
        data = json.loads(dest.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False, None
        return True, data
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return False, None


@dataclass(frozen=True)
class PredictionRow:
    """One validated row conforming to the canonical 23-column streaming prediction contract."""

    patient_id: str
    branch: str
    model_id: str
    experiment_id: str
    fold_id: int
    split_role: str
    seed: int
    dataset_fingerprint: str
    split_fingerprint: str
    checkpoint_fingerprint: str
    window_id: str
    record_id: str
    segment_id: str
    event_id: str | None
    window_start_sample: int
    window_end_sample: int
    patient_start_time: float
    window_end_decision_time: float
    continuous_target: float
    label_class: str
    tts: float
    raw_logit: float
    raw_prediction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "branch": self.branch,
            "model_id": self.model_id,
            "experiment_id": self.experiment_id,
            "fold_id": int(self.fold_id),
            "split_role": self.split_role,
            "seed": int(self.seed),
            "dataset_fingerprint": self.dataset_fingerprint,
            "split_fingerprint": self.split_fingerprint,
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "window_id": self.window_id,
            "record_id": self.record_id,
            "segment_id": self.segment_id,
            "event_id": "" if self.event_id is None else str(self.event_id),
            "window_start_sample": int(self.window_start_sample),
            "window_end_sample": int(self.window_end_sample),
            "patient_start_time": float(self.patient_start_time),
            "window_end_decision_time": float(self.window_end_decision_time),
            "continuous_target": float(self.continuous_target),
            "label_class": self.label_class,
            "tts": None if math.isnan(self.tts) else float(self.tts),
            "raw_logit": float(self.raw_logit),
            "raw_prediction": float(self.raw_prediction),
        }


def _parse_optional_float(value: Any, *, field_name: str, allow_nan: bool) -> float:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        if allow_nan:
            return float("nan")
        raise PredictionValidationError(f"Required numeric field '{field_name}' is empty/None.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise PredictionValidationError(f"Field '{field_name}' is not numeric: {value!r}") from exc
    if math.isinf(val):
        raise PredictionValidationError(f"Non-finite Inf value detected in field '{field_name}': {val!r}")
    if math.isnan(val) and not allow_nan:
        raise PredictionValidationError(f"Non-finite NaN value detected in field '{field_name}'.")
    return val


def _coerce_prediction_row(item: PredictionRow | Mapping[str, Any]) -> PredictionRow:
    if isinstance(item, PredictionRow):
        # Still verify finite numerical invariants fail-closed.
        for fname, val in (
            ("patient_start_time", item.patient_start_time),
            ("window_end_decision_time", item.window_end_decision_time),
            ("continuous_target", item.continuous_target),
            ("raw_logit", item.raw_logit),
            ("raw_prediction", item.raw_prediction),
        ):
            if not math.isfinite(float(val)):
                raise PredictionValidationError(f"Non-finite value in '{fname}' for window '{item.window_id}': {val!r}")
        if not (0.0 <= float(item.raw_prediction) <= 1.0):
            raise PredictionValidationError(
                f"raw_prediction out of [0, 1] for window '{item.window_id}': {item.raw_prediction!r}"
            )
        if float(item.window_end_decision_time) <= float(item.patient_start_time):
            raise PredictionValidationError(
                f"window_end_decision_time ({item.window_end_decision_time}) <= patient_start_time "
                f"({item.patient_start_time}) for window '{item.window_id}'."
            )
        if not (math.isnan(float(item.tts)) or math.isfinite(float(item.tts))):
            raise PredictionValidationError(f"Infinite tts detected for window '{item.window_id}': {item.tts!r}")
        return item

    if not isinstance(item, Mapping):
        raise PredictionValidationError(f"Expected PredictionRow or Mapping, got {type(item).__name__}.")

    missing = [c for c in PREDICTION_COLUMNS_23 if c not in item]
    if missing:
        raise PredictionValidationError(f"Prediction row missing required canonical columns: {missing}")

    ev_raw = item["event_id"]
    ev_str = None if ev_raw is None or str(ev_raw).strip() == "" else str(ev_raw).strip()

    p_start = _parse_optional_float(item["patient_start_time"], field_name="patient_start_time", allow_nan=False)
    p_end = _parse_optional_float(
        item["window_end_decision_time"], field_name="window_end_decision_time", allow_nan=False
    )
    if p_end <= p_start:
        raise PredictionValidationError(
            f"window_end_decision_time ({p_end}) <= patient_start_time ({p_start}) for window '{item['window_id']}'."
        )
    target = _parse_optional_float(item["continuous_target"], field_name="continuous_target", allow_nan=False)
    tts = _parse_optional_float(item["tts"], field_name="tts", allow_nan=True)
    logit = _parse_optional_float(item["raw_logit"], field_name="raw_logit", allow_nan=False)
    pred = _parse_optional_float(item["raw_prediction"], field_name="raw_prediction", allow_nan=False)
    if not (0.0 <= pred <= 1.0):
        raise PredictionValidationError(
            f"raw_prediction out of [0, 1] for window '{item['window_id']}': {pred!r}"
        )

    w_start_s = int(item["window_start_sample"])
    w_end_s = int(item["window_end_sample"])
    if w_end_s <= w_start_s:
        raise PredictionValidationError(
            f"window_end_sample ({w_end_s}) <= window_start_sample ({w_start_s}) for window '{item['window_id']}'."
        )

    return PredictionRow(
        patient_id=str(item["patient_id"]).strip(),
        branch=str(item["branch"]).strip(),
        model_id=str(item["model_id"]).strip(),
        experiment_id=str(item["experiment_id"]).strip(),
        fold_id=int(item["fold_id"]),
        split_role=str(item["split_role"]).strip(),
        seed=int(item["seed"]),
        dataset_fingerprint=str(item["dataset_fingerprint"]).strip(),
        split_fingerprint=str(item["split_fingerprint"]).strip(),
        checkpoint_fingerprint=str(item["checkpoint_fingerprint"]).strip(),
        window_id=str(item["window_id"]).strip(),
        record_id=str(item["record_id"]).strip(),
        segment_id=str(item["segment_id"]).strip(),
        event_id=ev_str,
        window_start_sample=w_start_s,
        window_end_sample=w_end_s,
        patient_start_time=p_start,
        window_end_decision_time=p_end,
        continuous_target=target,
        label_class=str(item["label_class"]).strip(),
        tts=tts,
        raw_logit=logit,
        raw_prediction=pred,
    )


def assert_no_outer_test_leakage(
    rows: Iterable[PredictionRow | Mapping[str, Any] | str],
    *,
    context: str = "calibration_or_threshold_selection",
) -> None:
    """Fail-closed guard raising `OuterTestLeakageError` if ANY `outer_test` item is present."""
    leaked_ids: list[str] = []
    for idx, item in enumerate(rows):
        if isinstance(item, PredictionRow):
            role = item.split_role
            ident = item.window_id
        elif isinstance(item, Mapping):
            role = str(item.get("split_role", "")).strip()
            ident = str(item.get("window_id", f"idx_{idx}"))
        else:
            role = str(item).strip()
            ident = f"idx_{idx}"
        if role == OUTER_TEST_ROLE:
            leaked_ids.append(ident)
            if len(leaked_ids) >= 5:
                break
    if leaked_ids:
        raise OuterTestLeakageError(
            f"Forbidden outer_test data leakage detected during {context}: "
            f"sample leaked identifiers={leaked_ids}. Calibration, APT, LTT, and alarm-policy tuning "
            "MUST NEVER inspect outer_test windows."
        )


def compute_prediction_bundle_fingerprint(
    rows: Sequence[PredictionRow],
    *,
    manifest: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic cryptographic fingerprint over a validated prediction bundle."""
    h = hashlib.sha256()
    if manifest is not None:
        files_meta = manifest.get("files")
        if isinstance(files_meta, Mapping):
            file_digests = {
                str(k): str(v.get("sha256", ""))
                for k, v in sorted(files_meta.items())
                if isinstance(v, Mapping)
            }
            h.update(json.dumps(file_digests, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for r in rows:
        line = (
            f"{r.patient_id}|{r.fold_id}|{r.split_role}|{r.record_id}|{r.window_id}|"
            f"{r.window_start_sample}|{r.window_end_sample}|"
            f"{r.window_end_decision_time:.9g}|{r.continuous_target:.9g}|{r.label_class}|"
            f"{r.raw_logit:.9g}|{r.raw_prediction:.9g}|{r.checkpoint_fingerprint}\n"
        )
        h.update(line.encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class EvaluationIdentityContract:
    """Layered DAG fingerprint contract isolating prediction, calibration, threshold, policy, and eval layers.

    DAG dependency chain:
      prediction_bundle_fingerprint
        -> calibration_fingerprint
          -> threshold_method_fingerprint
            -> alarm_policy_fingerprint
              -> evaluation_protocol_fingerprint

    Invariants:
      - Changing thresholds NEVER changes `prediction_bundle_fingerprint` or `calibration_fingerprint`.
      - Changing calibration NEVER changes `prediction_bundle_fingerprint`, and ONLY invalidates
        downstream `calibration/`, `apt/`, `ltt/`, `comparison/` sub-artifacts.
    """

    prediction_bundle_fingerprint: str
    calibration_fingerprint: str
    threshold_method_fingerprint: str
    alarm_policy_fingerprint: str
    evaluation_protocol_fingerprint: str
    schema_version: str = EVALUATION_SCHEMA_VERSION

    @classmethod
    def build(
        cls,
        *,
        prediction_bundle_fingerprint: str,
        calibration_spec: Mapping[str, Any],
        threshold_method_spec: Mapping[str, Any],
        alarm_policy_spec: Mapping[str, Any],
        evaluation_protocol_spec: Mapping[str, Any],
    ) -> EvaluationIdentityContract:
        pred_fp = str(prediction_bundle_fingerprint)
        cal_fp = sha256_canonical_json(
            {
                "layer": "calibration_v1",
                "prediction_bundle_fingerprint": pred_fp,
                "calibration_spec": sanitize_json_value(calibration_spec),
            }
        )
        thr_fp = sha256_canonical_json(
            {
                "layer": "threshold_method_v1",
                "calibration_fingerprint": cal_fp,
                "threshold_method_spec": sanitize_json_value(threshold_method_spec),
            }
        )
        pol_fp = sha256_canonical_json(
            {
                "layer": "alarm_policy_v1",
                "threshold_method_fingerprint": thr_fp,
                "alarm_policy_spec": sanitize_json_value(alarm_policy_spec),
            }
        )
        proto_fp = sha256_canonical_json(
            {
                "layer": "evaluation_protocol_v1",
                "alarm_policy_fingerprint": pol_fp,
                "evaluation_protocol_spec": sanitize_json_value(evaluation_protocol_spec),
            }
        )
        return cls(
            prediction_bundle_fingerprint=pred_fp,
            calibration_fingerprint=cal_fp,
            threshold_method_fingerprint=thr_fp,
            alarm_policy_fingerprint=pol_fp,
            evaluation_protocol_fingerprint=proto_fp,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "schema_version": self.schema_version,
            "prediction_bundle_fingerprint": self.prediction_bundle_fingerprint,
            "calibration_fingerprint": self.calibration_fingerprint,
            "threshold_method_fingerprint": self.threshold_method_fingerprint,
            "alarm_policy_fingerprint": self.alarm_policy_fingerprint,
            "evaluation_protocol_fingerprint": self.evaluation_protocol_fingerprint,
        }


@dataclass(frozen=True)
class PredictionBundle:
    """Validated immutable prediction bundle keyed by split_role."""

    rows: tuple[PredictionRow, ...]
    rows_by_role: Mapping[str, tuple[PredictionRow, ...]]
    manifest: dict[str, Any]
    status: str  # "COMPLETE" | "PARTIAL" | "FAILED"
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    prediction_bundle_fingerprint: str
    source_dir: str | None
    patient_id: str
    fold_id: int
    dataset_fingerprint: str
    split_fingerprint: str
    checkpoint_fingerprint: str
    model_id: str
    branch: str
    experiment_id: str
    seed: int

    def role_rows(self, role: SplitRole | str) -> tuple[PredictionRow, ...]:
        key = role.value if isinstance(role, SplitRole) else str(role).strip()
        return self.rows_by_role.get(key, ())

    def available_roles(self) -> tuple[str, ...]:
        return tuple(self.rows_by_role.keys())

    def role_arrays(self, role: SplitRole | str) -> dict[str, np.ndarray]:
        """Extract typed NumPy arrays for one split role in validated chronological order."""
        rows = self.role_rows(role)
        return rows_to_arrays(rows)


def rows_to_arrays(rows: Sequence[PredictionRow]) -> dict[str, np.ndarray]:
    """Convert a sequence of `PredictionRow` objects into typed NumPy arrays."""
    return {
        "window_id": np.array([r.window_id for r in rows], dtype=np.str_),
        "record_id": np.array([r.record_id for r in rows], dtype=np.str_),
        "segment_id": np.array([r.segment_id for r in rows], dtype=np.str_),
        "event_id": np.array(["" if r.event_id is None else r.event_id for r in rows], dtype=np.str_),
        "split_role": np.array([r.split_role for r in rows], dtype=np.str_),
        "window_start_sample": np.array([r.window_start_sample for r in rows], dtype=np.int64),
        "window_end_sample": np.array([r.window_end_sample for r in rows], dtype=np.int64),
        "patient_start_time": np.array([r.patient_start_time for r in rows], dtype=np.float64),
        "window_end_decision_time": np.array([r.window_end_decision_time for r in rows], dtype=np.float64),
        "continuous_target": np.array([r.continuous_target for r in rows], dtype=np.float64),
        "label_class": np.array([r.label_class for r in rows], dtype=np.str_),
        "tts": np.array([r.tts for r in rows], dtype=np.float64),
        "raw_logit": np.array([r.raw_logit for r in rows], dtype=np.float64),
        "raw_prediction": np.array([r.raw_prediction for r in rows], dtype=np.float64),
    }


def _load_rows_from_npz(npz_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [c for c in PREDICTION_COLUMNS_23 if c not in data.files]
        if missing:
            raise PredictionValidationError(
                f"predictions.npz '{npz_path.name}' missing canonical columns: {missing}"
            )
        cols = {c: data[c] for c in PREDICTION_COLUMNS_23}
        n = len(cols["window_id"])
        for c, arr in cols.items():
            if len(arr) != n:
                raise PredictionValidationError(
                    f"predictions.npz column '{c}' length ({len(arr)}) != expected ({n})."
                )
        for i in range(n):
            rows.append({c: cols[c][i].item() for c in PREDICTION_COLUMNS_23})
    return rows


def _load_rows_from_csv(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise PredictionValidationError(f"predictions.csv '{csv_path.name}' is empty.")
        missing = [c for c in PREDICTION_COLUMNS_23 if c not in reader.fieldnames]
        if missing:
            raise PredictionValidationError(
                f"predictions.csv '{csv_path.name}' missing canonical columns: {missing}"
            )
        for row in reader:
            rows.append(dict(row))
    return rows


def _load_rows_from_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise PredictionValidationError(
                    f"Corrupt JSONL row at {jsonl_path.name}:{line_idx}: {exc}"
                ) from exc
            rows.append(obj)
    return rows


def _validate_chronological_and_uniqueness(rows: Sequence[PredictionRow]) -> None:
    """Enforce strictly increasing sample/decision timestamps and zero duplicate windows/timestamps."""
    seen_role_window: set[tuple[str, str]] = set()
    last_by_role_record: dict[tuple[str, str], tuple[int, float, str]] = {}
    last_time_by_role_segment: dict[tuple[str, str], tuple[float, str]] = {}

    for row in rows:
        rw_key = (row.split_role, row.window_id)
        if rw_key in seen_role_window:
            raise TimelineOrderError(
                f"Duplicate window_id '{row.window_id}' in split_role='{row.split_role}'."
            )
        seen_role_window.add(rw_key)

        rr_key = (row.split_role, row.record_id)
        if rr_key in last_by_role_record:
            prev_sample, prev_t, prev_wid = last_by_role_record[rr_key]
            if row.window_start_sample == prev_sample or row.window_end_decision_time == prev_t:
                raise TimelineOrderError(
                    f"Duplicate timestamp/sample in role='{row.split_role}', record='{row.record_id}': "
                    f"window '{row.window_id}' (sample={row.window_start_sample}, t={row.window_end_decision_time}) "
                    f"duplicates '{prev_wid}' (sample={prev_sample}, t={prev_t})."
                )
            if row.window_start_sample < prev_sample or row.window_end_decision_time < prev_t:
                raise TimelineOrderError(
                    f"Out-of-order timestamp/sample in role='{row.split_role}', record='{row.record_id}': "
                    f"window '{row.window_id}' (sample={row.window_start_sample}, t={row.window_end_decision_time}) "
                    f"precedes '{prev_wid}' (sample={prev_sample}, t={prev_t})."
                )
        last_by_role_record[rr_key] = (
            row.window_start_sample,
            row.window_end_decision_time,
            row.window_id,
        )

        rs_key = (row.split_role, row.segment_id)
        if rs_key in last_time_by_role_segment:
            prev_seg_t, prev_seg_wid = last_time_by_role_segment[rs_key]
            if row.window_end_decision_time == prev_seg_t:
                raise TimelineOrderError(
                    f"Duplicate decision timestamp {row.window_end_decision_time} in "
                    f"role='{row.split_role}', segment='{row.segment_id}' "
                    f"('{prev_seg_wid}' and '{row.window_id}')."
                )
            if row.window_end_decision_time < prev_seg_t:
                raise TimelineOrderError(
                    f"Out-of-order decision timestamp in role='{row.split_role}', segment='{row.segment_id}': "
                    f"'{row.window_id}' ({row.window_end_decision_time}) < '{prev_seg_wid}' ({prev_seg_t})."
                )
        last_time_by_role_segment[rs_key] = (row.window_end_decision_time, row.window_id)


class PredictionBundleValidator:
    """Fail-closed validator for Phase 03–06 canonical 23-column prediction bundles."""

    @classmethod
    def validate_directory(
        cls,
        pred_dir: Path | str,
        *,
        split_fold: CanonicalSplitFold | None = None,
        expected_roles: Sequence[str] = ("inner_validation", "calibration", "outer_test"),
        sph_mode: str = "countdown",
        expected_representation_mode: str | None = None,
        verify_checksums: bool = True,
        strict: bool = True,
    ) -> PredictionBundle:
        """Load and validate an on-disk prediction directory against manifest checksums and split fold."""
        root = Path(pred_dir)
        errors: list[str] = []
        warnings: list[str] = []
        status = "COMPLETE"

        manifest_path = root / "predictions_manifest.sha256.json"
        if not manifest_path.is_file():
            # Check whether inference_status.json indicates an incomplete partial run.
            status_path = root / "inference_status.json"
            if status_path.is_file():
                try:
                    inf_status = json.loads(status_path.read_text(encoding="utf-8"))
                    st = str(inf_status.get("status", "PARTIAL"))
                except (OSError, json.JSONDecodeError):
                    st = "PARTIAL"
                msg = (
                    f"Prediction bundle '{root}' is incomplete ({st}): "
                    f"missing '{manifest_path.name}'."
                )
                status = "PARTIAL"
            else:
                msg = f"Missing required predictions manifest: {manifest_path}"
                status = "FAILED"
            if strict:
                raise PredictionValidationError(msg)
            return cls._empty_failed_bundle(
                source_dir=str(root),
                status=status,
                errors=[msg],
                warnings=warnings,
            )

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            msg = f"Corrupt predictions_manifest.sha256.json: {exc}"
            if strict:
                raise PredictionValidationError(msg) from exc
            return cls._empty_failed_bundle(source_dir=str(root), status="FAILED", errors=[msg], warnings=warnings)

        if not isinstance(manifest, dict):
            msg = "predictions_manifest.sha256.json must decode to a JSON object."
            if strict:
                raise PredictionValidationError(msg)
            return cls._empty_failed_bundle(source_dir=str(root), status="FAILED", errors=[msg], warnings=warnings)

        if manifest.get("completed") is not True or str(manifest.get("status", "")) != "COMPLETE":
            status = "PARTIAL"
            errors.append(
                f"Manifest status is not COMPLETE (completed={manifest.get('completed')!r}, "
                f"status={manifest.get('status')!r})."
            )

        cols_meta = manifest.get("columns")
        if cols_meta is not None and tuple(cols_meta) != PREDICTION_COLUMNS_23:
            status = "FAILED"
            errors.append("Manifest columns do not match canonical PREDICTION_COLUMNS_23.")

        files_meta = manifest.get("files")
        if verify_checksums:
            if not isinstance(files_meta, Mapping):
                status = "FAILED"
                errors.append("Manifest missing 'files' checksum table.")
            else:
                for fname in ("predictions.csv", "predictions.jsonl", "predictions.npz"):
                    fmeta = files_meta.get(fname)
                    if not isinstance(fmeta, Mapping):
                        status = "FAILED"
                        errors.append(f"Manifest missing checksum entry for '{fname}'.")
                        continue
                    fpath = root / fname
                    if not fpath.is_file():
                        status = "FAILED"
                        errors.append(f"Missing prediction payload file '{fname}'.")
                        continue
                    act_bytes = int(fpath.stat().st_size)
                    exp_bytes = int(fmeta.get("byte_size", -1))
                    if act_bytes != exp_bytes:
                        status = "FAILED"
                        errors.append(
                            f"Byte-size mismatch for '{fname}': actual={act_bytes} != manifest={exp_bytes}."
                        )
                    act_sha = sha256_file(fpath).lower()
                    exp_sha = str(fmeta.get("sha256", "")).lower()
                    if act_sha != exp_sha:
                        status = "FAILED"
                        errors.append(
                            f"SHA-256 mismatch for '{fname}': actual={act_sha} != manifest={exp_sha}."
                        )

        if errors and strict:
            raise PredictionValidationError("; ".join(errors))

        npz_path = root / "predictions.npz"
        csv_path = root / "predictions.csv"
        jsonl_path = root / "predictions.jsonl"
        raw_rows: list[dict[str, Any]]
        if npz_path.is_file():
            raw_rows = _load_rows_from_npz(npz_path)
        elif jsonl_path.is_file():
            raw_rows = _load_rows_from_jsonl(jsonl_path)
        elif csv_path.is_file():
            raw_rows = _load_rows_from_csv(csv_path)
        else:
            msg = f"No prediction payload (.npz/.jsonl/.csv) found in '{root}'."
            if strict:
                raise PredictionValidationError(msg)
            return cls._empty_failed_bundle(
                source_dir=str(root),
                status="FAILED",
                errors=errors + [msg],
                warnings=warnings,
                manifest=manifest,
            )

        exp_total = manifest.get("n_rows_total")
        if exp_total is not None and len(raw_rows) != int(exp_total):
            status = "FAILED"
            errors.append(f"Row count mismatch: loaded={len(raw_rows)} != manifest n_rows_total={exp_total}.")
            if strict:
                raise PredictionValidationError("; ".join(errors))

        bundle = cls.validate_rows(
            raw_rows,
            split_fold=split_fold,
            expected_roles=expected_roles,
            sph_mode=sph_mode,
            expected_representation_mode=expected_representation_mode,
            manifest=manifest,
            source_dir=str(root),
            prior_status=status,
            prior_errors=errors,
            prior_warnings=warnings,
            strict=strict,
        )
        return bundle

    @classmethod
    def validate_rows(
        cls,
        raw_rows: Sequence[PredictionRow | Mapping[str, Any]],
        *,
        split_fold: CanonicalSplitFold | None = None,
        expected_roles: Sequence[str] | None = None,
        sph_mode: str = "countdown",
        expected_representation_mode: str | None = None,
        manifest: Mapping[str, Any] | None = None,
        source_dir: str | None = None,
        prior_status: str = "COMPLETE",
        prior_errors: Sequence[str] = (),
        prior_warnings: Sequence[str] = (),
        strict: bool = True,
    ) -> PredictionBundle:
        """Validate in-memory prediction rows against schema, chronology, numerical hygiene, and split fold."""
        errors = list(prior_errors)
        warnings = list(prior_warnings)
        status = str(prior_status)

        if not raw_rows:
            msg = "Prediction bundle contains 0 rows."
            if strict:
                raise PredictionValidationError(msg)
            return cls._empty_failed_bundle(
                source_dir=source_dir,
                status="FAILED",
                errors=errors + [msg],
                warnings=warnings,
                manifest=dict(manifest or {}),
            )

        coerced: list[PredictionRow] = []
        for item in raw_rows:
            coerced.append(_coerce_prediction_row(item))

        # Chronological ordering & duplicate timestamp/window checks (always fail-closed via TimelineOrderError).
        _validate_chronological_and_uniqueness(coerced)

        # Single-fold / single-patient provenance consistency check.
        patients = {r.patient_id for r in coerced}
        folds = {r.fold_id for r in coerced}
        ds_fps = {r.dataset_fingerprint for r in coerced}
        sp_fps = {r.split_fingerprint for r in coerced}
        ck_fps = {r.checkpoint_fingerprint for r in coerced}
        if len(patients) != 1 or len(folds) != 1 or len(ds_fps) != 1 or len(sp_fps) != 1 or len(ck_fps) != 1:
            msg = (
                "Prediction bundle mixes heterogeneous provenance across rows: "
                f"patients={sorted(patients)}, folds={sorted(folds)}, "
                f"dataset_fps={len(ds_fps)}, split_fps={len(sp_fps)}, ckpt_fps={len(ck_fps)}."
            )
            status = "FAILED"
            errors.append(msg)
            if strict:
                raise PredictionValidationError(msg)

        rows_by_role_mut: dict[str, list[PredictionRow]] = {}
        for r in coerced:
            rows_by_role_mut.setdefault(r.split_role, []).append(r)

        if expected_roles is not None:
            missing_roles = [r for r in expected_roles if r not in rows_by_role_mut or len(rows_by_role_mut[r]) == 0]
            if missing_roles:
                if status == "COMPLETE":
                    status = "PARTIAL"
                errors.append(f"Missing required split roles in predictions: {missing_roles}")

        # Manifest-level artifact_identity reconciliation (sph_mode & representation_mode when present).
        if isinstance(manifest, Mapping):
            art_id = manifest.get("artifact_identity")
            if isinstance(art_id, Mapping):
                man_sph = str(art_id.get("sph_mode", "")).strip()
                if man_sph and man_sph != str(sph_mode).strip():
                    status = "FAILED"
                    errors.append(
                        f"Manifest artifact_identity sph_mode mismatch: manifest={man_sph!r} != expected={sph_mode!r}."
                    )
                if expected_representation_mode is not None:
                    man_rep = str(art_id.get("representation_mode", "")).strip()
                    if man_rep and man_rep != str(expected_representation_mode).strip():
                        status = "FAILED"
                        errors.append(
                            f"Manifest artifact_identity representation_mode mismatch: "
                            f"manifest={man_rep!r} != expected={expected_representation_mode!r}."
                        )

        # Reconcile ALL 11 canonical window metadata attributes against CanonicalSplitFold!
        if split_fold is not None:
            first = coerced[0]
            if first.patient_id != split_fold.patient_id:
                status = "FAILED"
                errors.append(
                    f"Patient ID mismatch: predictions={first.patient_id!r} != fold={split_fold.patient_id!r}."
                )
            if int(first.fold_id) != int(split_fold.fold_id):
                status = "FAILED"
                errors.append(
                    f"Fold ID mismatch: predictions={first.fold_id!r} != fold={split_fold.fold_id!r}."
                )
            if first.dataset_fingerprint != split_fold.dataset_fingerprint:
                status = "FAILED"
                errors.append(
                    f"dataset_fingerprint mismatch: predictions={first.dataset_fingerprint!r} "
                    f"!= fold={split_fold.dataset_fingerprint!r}."
                )
            if first.split_fingerprint != split_fold.split_fingerprint:
                status = "FAILED"
                errors.append(
                    f"split_fingerprint mismatch: predictions={first.split_fingerprint!r} "
                    f"!= fold={split_fold.split_fingerprint!r}."
                )

            roles_to_check = (
                list(expected_roles) if expected_roles is not None else sorted(rows_by_role_mut.keys())
            )
            for role in roles_to_check:
                expected_samples = split_fold.samples_for_role(role, sph_mode=sph_mode)
                actual_rows = rows_by_role_mut.get(role, [])
                exp_map = {s.window_id: s for s in expected_samples}
                act_map = {r.window_id: r for r in actual_rows}

                missing_wids = [wid for wid in exp_map if wid not in act_map]
                extra_wids = [wid for wid in act_map if wid not in exp_map]
                if missing_wids:
                    if status == "COMPLETE":
                        status = "PARTIAL"
                    errors.append(
                        f"Incomplete predictions for role='{role}': missing {len(missing_wids)}/"
                        f"{len(exp_map)} canonical windows (e.g. {missing_wids[:3]})."
                    )
                if extra_wids:
                    status = "FAILED"
                    errors.append(
                        f"Unexpected extra windows in role='{role}' not in CanonicalSplitFold: "
                        f"{len(extra_wids)} (e.g. {extra_wids[:3]})."
                    )

                for wid, act_row in act_map.items():
                    exp_s = exp_map.get(wid)
                    if exp_s is None:
                        continue
                    # (1)-(2) window_id (matched) & record_id
                    if act_row.record_id != exp_s.record_id:
                        status = "FAILED"
                        errors.append(
                            f"Record mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_row.record_id!r} != fold={exp_s.record_id!r}."
                        )
                        break
                    # (3) segment_id
                    if act_row.segment_id != str(exp_s.segment_id):
                        status = "FAILED"
                        errors.append(
                            f"segment_id mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_row.segment_id!r} != fold={str(exp_s.segment_id)!r}."
                        )
                        break
                    # (4) event_id
                    act_ev = act_row.event_id if (act_row.event_id is not None and str(act_row.event_id) != "") else None
                    exp_ev = exp_s.event_id if (exp_s.event_id is not None and str(exp_s.event_id) != "") else None
                    if act_ev != exp_ev:
                        status = "FAILED"
                        errors.append(
                            f"event_id mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_ev!r} != fold={exp_ev!r}."
                        )
                        break
                    # (5)-(6) window_start_sample & window_end_sample
                    if int(act_row.window_start_sample) != int(exp_s.start_sample):
                        status = "FAILED"
                        errors.append(
                            f"window_start_sample mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_row.window_start_sample} != fold={exp_s.start_sample}."
                        )
                        break
                    if int(act_row.window_end_sample) != int(exp_s.end_sample):
                        status = "FAILED"
                        errors.append(
                            f"window_end_sample mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_row.window_end_sample} != fold={exp_s.end_sample}."
                        )
                        break
                    # (7) sampling_rate & sample-span-to-timestamp consistency
                    sfreq = float(exp_s.sampling_rate)
                    if not (math.isfinite(sfreq) and sfreq > 0.0):
                        status = "FAILED"
                        errors.append(
                            f"Invalid canonical sampling_rate ({sfreq!r}) for window '{wid}' in role='{role}'."
                        )
                        break
                    time_tol_s = min(1e-3, 0.25 / sfreq)
                    expected_span_s = float(act_row.window_end_sample - act_row.window_start_sample) / sfreq
                    actual_span_s = float(act_row.window_end_decision_time - act_row.patient_start_time)
                    if abs(expected_span_s - actual_span_s) > time_tol_s:
                        status = "FAILED"
                        errors.append(
                            f"Sample-span-to-timestamp mismatch for window '{wid}' in role='{role}': "
                            f"sample_span={expected_span_s:.6f}s != time_span={actual_span_s:.6f}s "
                            f"(tol={time_tol_s:.6f}s)."
                        )
                        break
                    # (8) patient_start_time
                    if abs(float(act_row.patient_start_time) - float(exp_s.patient_start_time)) > time_tol_s:
                        status = "FAILED"
                        errors.append(
                            f"patient_start_time mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_row.patient_start_time:.6f} != fold={float(exp_s.patient_start_time):.6f} "
                            f"(tol={time_tol_s:.6f}s)."
                        )
                        break
                    # (9) window_end_decision_time
                    if abs(float(act_row.window_end_decision_time) - float(exp_s.patient_end_time)) > time_tol_s:
                        status = "FAILED"
                        errors.append(
                            f"window_end_decision_time mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_row.window_end_decision_time:.6f} != fold={float(exp_s.patient_end_time):.6f} "
                            f"(tol={time_tol_s:.6f}s)."
                        )
                        break
                    # (10) tts (both NaN or both finite within max(time_tol_s, 1e-3))
                    exp_tts = float(exp_s.tts)
                    act_tts = float(act_row.tts)
                    tts_tol_s = max(time_tol_s, 1e-3)
                    if math.isnan(exp_tts):
                        if not math.isnan(act_tts):
                            status = "FAILED"
                            errors.append(
                                f"tts mismatch for window '{wid}' in role='{role}': "
                                f"pred={act_tts} != fold=NaN."
                            )
                            break
                    else:
                        if math.isnan(act_tts) or abs(act_tts - exp_tts) > tts_tol_s:
                            status = "FAILED"
                            errors.append(
                                f"tts mismatch for window '{wid}' in role='{role}': "
                                f"pred={act_tts} != fold={exp_tts} (tol={tts_tol_s:.6f}s)."
                            )
                            break
                    # (11) label_class & continuous_target
                    if act_row.label_class != exp_s.label_class:
                        status = "FAILED"
                        errors.append(
                            f"label_class mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_row.label_class!r} != fold={exp_s.label_class!r}."
                        )
                        break
                    if not math.isclose(act_row.continuous_target, float(exp_s.label), rel_tol=0.0, abs_tol=1e-5):
                        status = "FAILED"
                        errors.append(
                            f"continuous_target mismatch for window '{wid}' in role='{role}': "
                            f"pred={act_row.continuous_target} != fold={exp_s.label}."
                        )
                        break

        if errors and strict:
            raise PredictionValidationError(f"[{status}] " + "; ".join(errors))

        first = coerced[0]
        rows_tuple = tuple(coerced)
        rows_by_role = {k: tuple(v) for k, v in rows_by_role_mut.items()}
        man_dict = dict(manifest or {})
        bundle_fp = compute_prediction_bundle_fingerprint(rows_tuple, manifest=man_dict)

        return PredictionBundle(
            rows=rows_tuple,
            rows_by_role=rows_by_role,
            manifest=man_dict,
            status=status,
            errors=tuple(errors),
            warnings=tuple(warnings),
            prediction_bundle_fingerprint=bundle_fp,
            source_dir=source_dir,
            patient_id=first.patient_id,
            fold_id=int(first.fold_id),
            dataset_fingerprint=first.dataset_fingerprint,
            split_fingerprint=first.split_fingerprint,
            checkpoint_fingerprint=first.checkpoint_fingerprint,
            model_id=first.model_id,
            branch=first.branch,
            experiment_id=first.experiment_id,
            seed=int(first.seed),
        )

    @staticmethod
    def _empty_failed_bundle(
        *,
        source_dir: str | None,
        status: str,
        errors: Sequence[str],
        warnings: Sequence[str],
        manifest: Mapping[str, Any] | None = None,
    ) -> PredictionBundle:
        return PredictionBundle(
            rows=(),
            rows_by_role={},
            manifest=dict(manifest or {}),
            status=status,
            errors=tuple(errors),
            warnings=tuple(warnings),
            prediction_bundle_fingerprint="",
            source_dir=source_dir,
            patient_id="",
            fold_id=-1,
            dataset_fingerprint="",
            split_fingerprint="",
            checkpoint_fingerprint="",
            model_id="",
            branch="",
            experiment_id="",
            seed=0,
        )
