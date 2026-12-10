"""Automated validator for Phase 01 dataset manifests, SHA-256 checksums, timeline, and A0/A1 split leakage.

Verifies:
  1. Cross-artifact consistency across `data_manifests/*` and `artifacts/phase01/*`.
  2. Optional live on-disk EDF byte-size and SHA-256 re-verification against `chb01_checksums.sha256`.
  3. Zero record overlap, zero window overlap, zero seizure event overlap, and zero cross-file
     preictal history leakage across `fit_train`, `inner_validation`, `calibration`, and `outer_test`
     for both `A0` (`file_local_reference`) and `A1` (`timeline_cross_file`) split manifests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (
    LabelingConfig,
    ProtocolId,
    build_patient_timeline,
    compute_sha256,
    discover_patient_files,
    index_windows,
    read_channel_spec_json,
    read_checksums_sha256,
    read_records_json,
    read_seizure_events_csv,
    read_split_manifest_json,
    validate_manifest_bundle,
    validate_split_manifest,
)


def validate_all_manifests(
    *,
    patient_id: str = "chb01",
    workspace_root: Path = REPO_ROOT,
    verify_edf_hashes: bool = True,
) -> dict[str, Any]:
    """Validate all generated Phase 01 manifests, checksums, and split protocols."""
    manifests_dir = workspace_root / "data_manifests"
    artifacts_dir = workspace_root / "artifacts" / "phase01"

    records_csv = manifests_dir / f"{patient_id}_records.csv"
    records_json = manifests_dir / f"{patient_id}_records.json"
    checksums_sha = manifests_dir / f"{patient_id}_checksums.sha256"
    events_csv = manifests_dir / f"{patient_id}_seizure_events.csv"
    channel_csv = manifests_dir / f"{patient_id}_channel_mapping.csv"
    integrity_json = manifests_dir / f"{patient_id}_integrity_report.json"

    timeline_csv = artifacts_dir / f"{patient_id}_patient_timeline.csv"
    timeline_json = artifacts_dir / f"{patient_id}_patient_timeline.json"
    channel_spec_json = artifacts_dir / f"{patient_id}_channel_spec.json"
    split_a0_json = artifacts_dir / f"{patient_id}_split_manifest_A0.json"
    split_a1_json = artifacts_dir / f"{patient_id}_split_manifest_A1.json"

    required_files = [
        records_csv,
        records_json,
        checksums_sha,
        events_csv,
        channel_csv,
        integrity_json,
        timeline_csv,
        timeline_json,
        channel_spec_json,
        split_a0_json,
        split_a1_json,
    ]
    missing_files = [str(p.relative_to(workspace_root)) for p in required_files if not p.is_file()]
    if missing_files:
        return {
            "ok": False,
            "patient_id": patient_id,
            "missing_manifest_files": missing_files,
        }

    bundle = validate_manifest_bundle(
        records_csv=records_csv,
        records_json=records_json,
        checksums_sha256=checksums_sha,
        seizure_events_csv=events_csv,
        timeline_csv=timeline_csv,
        split_manifests_json=[split_a0_json, split_a1_json],
    )

    records = read_records_json(records_json)
    events = read_seizure_events_csv(events_csv)
    channel_spec = read_channel_spec_json(channel_spec_json)
    timeline = build_patient_timeline(records, events, patient_id=patient_id)

    split_a0 = read_split_manifest_json(split_a0_json)
    split_a1 = read_split_manifest_json(split_a1_json)

    wins_a0 = index_windows(
        timeline,
        channel_mapping_id=channel_spec.channel_mapping_id,
        config=LabelingConfig(
            preictal_horizon_s=split_a0.preictal_horizon_s,
            sph_s=split_a0.sph_s,
            post_ictal_s=split_a0.post_ictal_s,
            protocol=ProtocolId.A0_FILE_LOCAL,
        ),
    )
    wins_a1 = index_windows(
        timeline,
        channel_mapping_id=channel_spec.channel_mapping_id,
        config=LabelingConfig(
            preictal_horizon_s=split_a1.preictal_horizon_s,
            sph_s=split_a1.sph_s,
            post_ictal_s=split_a1.post_ictal_s,
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
        ),
    )

    val_a0 = validate_split_manifest(split_a0, wins_a0, timeline)
    val_a1 = validate_split_manifest(split_a1, wins_a1, timeline)

    disk_hash_errors: list[str] = []
    n_hashed_ok = 0
    if verify_edf_hashes:
        disc = discover_patient_files(patient_id, workspace_root=workspace_root)
        checksum_map = read_checksums_sha256(checksums_sha)
        for rec in records:
            p = disc.edf_paths.get(rec.filename)
            if p is None or not p.is_file():
                disk_hash_errors.append(f"missing_edf_on_disk:{rec.filename}")
                continue
            if p.stat().st_size != rec.byte_size:
                disk_hash_errors.append(
                    f"byte_size_mismatch:{rec.filename}:disk={p.stat().st_size}:manifest={rec.byte_size}"
                )
                continue
            digest = compute_sha256(p)
            if digest != checksum_map.get(rec.filename):
                disk_hash_errors.append(f"sha256_mismatch:{rec.filename}")
                continue
            n_hashed_ok += 1

    overall_ok = bundle.ok and val_a0.ok and val_a1.ok and (len(disk_hash_errors) == 0)
    return {
        "ok": overall_ok,
        "patient_id": patient_id,
        "manifest_bundle": bundle.to_dict(),
        "disk_edf_verification": {
            "checked": verify_edf_hashes,
            "n_verified_ok": n_hashed_ok,
            "errors": disk_hash_errors,
        },
        "split_A0_validation": {
            "ok": val_a0.ok,
            "n_folds_checked": val_a0.n_folds_checked,
            "errors": list(val_a0.errors),
            "warnings": list(val_a0.warnings),
        },
        "split_A1_validation": {
            "ok": val_a1.ok,
            "n_folds_checked": val_a1.n_folds_checked,
            "errors": list(val_a1.errors),
            "warnings": list(val_a1.warnings),
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Phase 01 dataset and split manifests.")
    parser.add_argument("--patient", default="chb01", help="Target patient ID (default: chb01).")
    parser.add_argument("--workspace-root", type=Path, default=REPO_ROOT, help="Repository root directory.")
    parser.add_argument(
        "--skip-edf-hashes",
        action="store_true",
        help="Validate manifest structure and split disjointness without re-hashing raw EDFs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = validate_all_manifests(
        patient_id=args.patient,
        workspace_root=args.workspace_root.resolve(),
        verify_edf_hashes=not args.skip_edf_hashes,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
