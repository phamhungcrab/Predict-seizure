"""Deterministic four-way LOSO / event-dependency-grouped LOSO split generator and leakage validator.

Supports:
  - Protocol A0 (`file_local_reference`): File-level Leave-One-Seizure-File-Out.
  - Protocol A1 (`timeline_cross_file`): Event-dependency-grouped LOSO where any prior
    or subsequent EDF contributing preictal, SPH, ictal, or postictal windows to seizure `e`
    is bound into `e`'s atomic dependency group (merging events via Union-Find whenever
    their dependency record sets intersect so cross-file preictal history NEVER leaks).

Every fold partitions records into four pairwise-disjoint roles:
  `fit_train`, `inner_validation`, `calibration`, `outer_test`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.schema import (
    DATA_CONTRACT_VERSION,
    LabelClass,
    ProtocolId,
    SplitFoldManifest,
    SplitManifest,
    SplitManifestEntry,
    SplitRole,
    WindowIndexRecord,
)
from src.data.timeline import PatientTimeline

_EVENT_LINKED_CLASSES: frozenset[str] = frozenset(
    {
        LabelClass.PREICTAL.value,
        LabelClass.SPH.value,
        LabelClass.ICTAL.value,
        LabelClass.POSTICTAL.value,
    }
)


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for deterministic split manifest generation."""

    protocol: ProtocolId = ProtocolId.A1_TIMELINE_CROSS_FILE
    preictal_horizon_s: float = 1800.0
    sph_s: float = 60.0
    post_ictal_s: float = 120.0
    split_seed: int = 42
    inner_val_frac: float = 0.15
    allow_pure_interictal_calibration_when_two_groups: bool = False

    def validate(self) -> None:
        if not (0.0 <= self.inner_val_frac < 0.5):
            raise ValueError(f"inner_val_frac must lie in [0, 0.5), got {self.inner_val_frac}")
        if self.preictal_horizon_s <= 0:
            raise ValueError(f"preictal_horizon_s must be > 0, got {self.preictal_horizon_s}")


@dataclass(frozen=True)
class _DependencyGroup:
    group_id: str
    event_ids: tuple[str, ...]
    record_ids: tuple[str, ...]
    filenames: tuple[str, ...]
    shared_records_causing_merge: tuple[str, ...]
    earliest_onset_s: float


def _build_event_record_dependencies(
    timeline: PatientTimeline,
    windows: Sequence[WindowIndexRecord],
    protocol: ProtocolId,
) -> dict[str, set[str]]:
    """Map every seizure event_id to all record_ids participating in that event."""
    deps: dict[str, set[str]] = {ev.event_id: {ev.record_id} for ev in timeline.seizure_events}
    if protocol == ProtocolId.A1_TIMELINE_CROSS_FILE:
        for w in windows:
            if w.event_id is not None and w.label_class in _EVENT_LINKED_CLASSES:
                deps.setdefault(w.event_id, set()).add(w.record_id)
    return deps


def _compute_dependency_groups(
    timeline: PatientTimeline,
    windows: Sequence[WindowIndexRecord],
    protocol: ProtocolId,
) -> tuple[list[_DependencyGroup], list[dict[str, Any]]]:
    """Build atomic dependency groups via Union-Find over event->record dependency sets."""
    rec_by_id = timeline.record_map()
    rec_order = {r.record_id: r.chronological_index for r in timeline.records}
    events_sorted = sorted(
        timeline.seizure_events,
        key=lambda e: (e.patient_onset_s if e.patient_onset_s is not None else 0.0, e.event_id),
    )
    if not events_sorted:
        return [], []

    deps = _build_event_record_dependencies(timeline, windows, protocol)

    # Union-Find over event_ids.
    parent: dict[str, str] = {ev.event_id: ev.event_id for ev in events_sorted}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # Two events must share a group whenever they share ANY record in their dependency sets
    # (in A0 this only merges multiple seizures occurring in the exact same EDF file;
    # in A1 this also merges consecutive seizures whose cross-file preictal/postictal spans share an EDF).
    rec_to_events: dict[str, list[str]] = {}
    for ev in events_sorted:
        for rid in sorted(deps[ev.event_id]):
            rec_to_events.setdefault(rid, []).append(ev.event_id)

    for _rid, ev_list in rec_to_events.items():
        if len(ev_list) > 1:
            first = ev_list[0]
            for other in ev_list[1:]:
                _union(first, other)

    grouped_events: dict[str, list[str]] = {}
    for ev in events_sorted:
        root = _find(ev.event_id)
        grouped_events.setdefault(root, []).append(ev.event_id)

    ev_by_id = timeline.event_map()
    raw_groups: list[tuple[float, list[str]]] = []
    for ev_ids in grouped_events.values():
        earliest = min(
            (ev_by_id[eid].patient_onset_s or 0.0) for eid in ev_ids
        )
        raw_groups.append((earliest, ev_ids))
    raw_groups.sort(key=lambda item: item[0])

    groups: list[_DependencyGroup] = []
    merged_reports: list[dict[str, Any]] = []

    for g_idx, (earliest, ev_ids) in enumerate(raw_groups, start=1):
        gid = f"{timeline.patient_id}_{protocol.value}_grp_{g_idx:02d}"
        union_rids = sorted(
            {rid for eid in ev_ids for rid in deps[eid]},
            key=lambda r: rec_order.get(r, 10**9),
        )
        fnames = tuple(rec_by_id[rid].filename for rid in union_rids)
        shared_rids = tuple(
            rid
            for rid in union_rids
            if sum(1 for eid in ev_ids if rid in deps[eid]) > 1
        )
        grp = _DependencyGroup(
            group_id=gid,
            event_ids=tuple(ev_ids),
            record_ids=tuple(union_rids),
            filenames=fnames,
            shared_records_causing_merge=shared_rids,
            earliest_onset_s=earliest,
        )
        groups.append(grp)
        if len(ev_ids) > 1:
            merged_reports.append(
                {
                    "group_id": gid,
                    "event_ids": list(ev_ids),
                    "record_ids": list(union_rids),
                    "filenames": list(fnames),
                    "shared_record_ids": list(shared_rids),
                    "shared_filenames": [rec_by_id[rid].filename for rid in shared_rids],
                    "reason": (
                        "same_edf_multiple_seizures"
                        if protocol == ProtocolId.A0_FILE_LOCAL
                        else "shared_edf_in_cross_file_event_dependency"
                    ),
                }
            )

    return groups, merged_reports


def _summarize_role_windows(
    record_ids: Sequence[str],
    windows_by_record: Mapping[str, list[WindowIndexRecord]],
) -> tuple[int, int, int, int, int, tuple[str, ...]]:
    n_total = 0
    n_valid = 0
    n_pre = 0
    n_sph = 0
    n_inter = 0
    ev_seen: list[str] = []
    ev_set: set[str] = set()
    for rid in record_ids:
        for w in windows_by_record.get(rid, ()):
            n_total += 1
            if w.label >= 0.0:
                n_valid += 1
            if w.label_class == LabelClass.PREICTAL.value:
                n_pre += 1
            elif w.label_class == LabelClass.SPH.value:
                n_sph += 1
            elif w.label_class == LabelClass.INTERICTAL.value:
                n_inter += 1
            if w.event_id is not None and w.event_id not in ev_set:
                ev_set.add(w.event_id)
                ev_seen.append(w.event_id)
    return n_total, n_valid, n_pre, n_sph, n_inter, tuple(ev_seen)


def generate_split_manifest(
    timeline: PatientTimeline,
    windows: Sequence[WindowIndexRecord],
    config: SplitConfig,
) -> SplitManifest:
    """Generate deterministic four-way disjoint LOSO / grouped-LOSO folds with independent split_seed."""
    config.validate()
    protocol = config.protocol if isinstance(config.protocol, ProtocolId) else ProtocolId(config.protocol)
    rec_by_id = timeline.record_map()
    rec_order = {r.record_id: r.chronological_index for r in timeline.records}

    windows_by_record: dict[str, list[WindowIndexRecord]] = {}
    for w in windows:
        windows_by_record.setdefault(w.record_id, []).append(w)

    groups, merged_reports = _compute_dependency_groups(timeline, windows, protocol)
    n_groups = len(groups)
    notes: list[str] = []

    if n_groups < 2:
        raise ValueError(
            f"Cannot build LOSO split manifest for '{timeline.patient_id}' under protocol {protocol.value}: "
            f"need >= 2 independent event groups, found {n_groups}."
        )
    if n_groups == 2 and not config.allow_pure_interictal_calibration_when_two_groups:
        raise ValueError(
            f"Only 2 independent event groups exist for '{timeline.patient_id}' under {protocol.value}; "
            "allocating both outer_test and calibration groups would leave 0 seizure groups in fit_train."
        )

    if merged_reports:
        notes.append(
            f"Protocol {protocol.value} dependency grouping merged {len(timeline.seizure_events)} seizure events "
            f"into {n_groups} independent folds ({len(merged_reports)} merged group(s)) to eliminate cross-file leakage."
        )

    group_rec_ids = {rid for g in groups for rid in g.record_ids}
    pure_rec_ids = [r.record_id for r in timeline.records if r.record_id not in group_rec_ids]

    # Independent RNG strictly isolated from global NumPy/random state.
    rng = np.random.default_rng(config.split_seed)
    pure_shuffled = list(pure_rec_ids)
    if pure_shuffled:
        perm = rng.permutation(len(pure_shuffled))
        pure_shuffled = [pure_shuffled[int(i)] for i in perm]

    # Distribute pure interictal records round-robin into N_groups disjoint test & calib buckets.
    pure_test_buckets: list[list[str]] = [[] for _ in range(n_groups)]
    for k, rid in enumerate(pure_shuffled):
        pure_test_buckets[k % n_groups].append(rid)

    calib_offset = max(1, n_groups // 2)
    pure_calib_buckets: list[list[str]] = [[] for _ in range(n_groups)]
    for k, rid in enumerate(pure_shuffled):
        target = (k + calib_offset) % n_groups
        if rid not in pure_test_buckets[target]:
            pure_calib_buckets[target].append(rid)

    folds: list[SplitFoldManifest] = []
    for fold_idx in range(n_groups):
        fold_rng = np.random.default_rng(config.split_seed * 1009 + fold_idx + 17)
        test_grp = groups[fold_idx]

        if n_groups == 2:
            calib_grps: list[_DependencyGroup] = []
            train_pool_grps = [groups[(fold_idx + 1) % n_groups]]
            notes.append(
                f"Fold {fold_idx}: n_independent_groups=2; calibration uses pure interictal records only."
            )
        else:
            calib_grp = groups[(fold_idx + 1) % n_groups]
            calib_grps = [calib_grp]
            train_pool_grps = [
                g for idx, g in enumerate(groups) if idx not in {fold_idx, (fold_idx + 1) % n_groups}
            ]

        test_pure = list(pure_test_buckets[fold_idx])
        calib_pure = [rid for rid in pure_calib_buckets[fold_idx] if rid not in set(test_pure)]
        used_pure = set(test_pure) | set(calib_pure)
        train_pool_pure = [rid for rid in pure_rec_ids if rid not in used_pure]

        # Split train_pool into fit_train and inner_validation at the dependency-group / record level.
        inner_val_grps: list[_DependencyGroup] = []
        fit_train_grps: list[_DependencyGroup] = list(train_pool_grps)
        if len(train_pool_grps) >= 2 and config.inner_val_frac > 0.0:
            n_val_grps = max(1, int(round(len(train_pool_grps) * config.inner_val_frac)))
            n_val_grps = min(n_val_grps, len(train_pool_grps) - 1)
            grp_perm = fold_rng.permutation(len(train_pool_grps))
            chosen_idx = set(int(i) for i in grp_perm[:n_val_grps])
            inner_val_grps = [g for i, g in enumerate(train_pool_grps) if i in chosen_idx]
            fit_train_grps = [g for i, g in enumerate(train_pool_grps) if i not in chosen_idx]
        elif len(train_pool_grps) == 1:
            notes.append(
                f"Fold {fold_idx}: only 1 train event group remains; kept in fit_train so fit_train has preictal windows."
            )

        inner_val_pure: list[str] = []
        fit_train_pure: list[str] = list(train_pool_pure)
        if len(train_pool_pure) >= 2 and config.inner_val_frac > 0.0:
            n_val_pure = max(1, int(round(len(train_pool_pure) * config.inner_val_frac)))
            n_val_pure = min(n_val_pure, len(train_pool_pure) - 1)
            pure_perm = fold_rng.permutation(len(train_pool_pure))
            chosen_p = set(int(i) for i in pure_perm[:n_val_pure])
            inner_val_pure = [r for i, r in enumerate(train_pool_pure) if i in chosen_p]
            fit_train_pure = [r for i, r in enumerate(train_pool_pure) if i not in chosen_p]
        elif len(train_pool_pure) == 1 and not inner_val_grps:
            inner_val_pure = list(train_pool_pure)
            fit_train_pure = []

        def _make_entry(
            role: SplitRole,
            role_grps: Sequence[_DependencyGroup],
            role_pure: Sequence[str],
        ) -> SplitManifestEntry:
            rids = sorted(
                {*(rid for g in role_grps for rid in g.record_ids), *role_pure},
                key=lambda r: rec_order.get(r, 10**9),
            )
            fnames = tuple(rec_by_id[r].filename for r in rids)
            n_tot, n_val, n_pre, n_sph, n_int, ev_from_wins = _summarize_role_windows(rids, windows_by_record)
            # Combine event_ids from dependency groups + windows so ictal-only records still list their event_id.
            all_eids = tuple(dict.fromkeys([*(eid for g in role_grps for eid in g.event_ids), *ev_from_wins]))
            gids = tuple(g.group_id for g in role_grps)
            return SplitManifestEntry(
                fold_id=fold_idx,
                patient_id=timeline.patient_id,
                protocol_id=protocol.value,
                split_seed=config.split_seed,
                role=role.value,
                record_ids=tuple(rids),
                filenames=fnames,
                event_ids=all_eids,
                dependency_group_ids=gids,
                n_windows_total=n_tot,
                n_windows_valid=n_val,
                n_windows_preictal=n_pre,
                n_windows_sph=n_sph,
                n_windows_interictal=n_int,
            )

        entries = {
            SplitRole.FIT_TRAIN.value: _make_entry(SplitRole.FIT_TRAIN, fit_train_grps, fit_train_pure),
            SplitRole.INNER_VALIDATION.value: _make_entry(
                SplitRole.INNER_VALIDATION, inner_val_grps, inner_val_pure
            ),
            SplitRole.CALIBRATION.value: _make_entry(SplitRole.CALIBRATION, calib_grps, calib_pure),
            SplitRole.OUTER_TEST.value: _make_entry(SplitRole.OUTER_TEST, [test_grp], test_pure),
        }

        fold = SplitFoldManifest(
            fold_id=fold_idx,
            patient_id=timeline.patient_id,
            protocol_id=protocol.value,
            split_seed=config.split_seed,
            test_event_ids=test_grp.event_ids,
            calibration_event_ids=tuple(eid for g in calib_grps for eid in g.event_ids),
            entries=entries,
        )
        fold.validate()
        folds.append(fold)

    dep_group_dicts = tuple(
        {
            "group_id": g.group_id,
            "event_ids": list(g.event_ids),
            "record_ids": list(g.record_ids),
            "filenames": list(g.filenames),
            "shared_records_causing_merge": list(g.shared_records_causing_merge),
            "earliest_onset_s": g.earliest_onset_s,
        }
        for g in groups
    )

    manifest = SplitManifest(
        patient_id=timeline.patient_id,
        protocol_id=protocol.value,
        preictal_horizon_s=config.preictal_horizon_s,
        sph_s=config.sph_s,
        post_ictal_s=config.post_ictal_s,
        split_seed=config.split_seed,
        n_records_total=len(timeline.records),
        n_events_total=len(timeline.seizure_events),
        n_independent_groups=n_groups,
        n_folds=len(folds),
        merged_event_groups=tuple(merged_reports),
        dependency_groups=dep_group_dicts,
        folds=tuple(folds),
        notes=tuple(dict.fromkeys(notes)),
        contract_version=DATA_CONTRACT_VERSION,
    )
    manifest.validate()
    return manifest


@dataclass(frozen=True)
class SplitValidationReport:
    """Result of automated zero-leakage split manifest verification."""

    ok: bool
    patient_id: str
    protocol_id: str
    n_folds_checked: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    fold_summaries: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "patient_id": self.patient_id,
            "protocol_id": self.protocol_id,
            "n_folds_checked": self.n_folds_checked,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "fold_summaries": list(self.fold_summaries),
        }


def validate_split_manifest(
    manifest: SplitManifest,
    windows: Sequence[WindowIndexRecord],
    timeline: PatientTimeline,
    *,
    raise_on_error: bool = False,
) -> SplitValidationReport:
    """Verify zero record overlap, zero window overlap, zero seizure overlap, and zero cross-file history leakage."""
    errors: list[str] = []
    warnings: list[str] = []
    fold_summaries: list[dict[str, Any]] = []

    try:
        manifest.validate()
    except Exception as exc:
        errors.append(f"schema_validation_failed:{exc}")

    expected_rids = {r.record_id for r in timeline.records}
    windows_by_record: dict[str, list[WindowIndexRecord]] = {}
    for w in windows:
        windows_by_record.setdefault(w.record_id, []).append(w)

    # Compute ground-truth dependency record sets per event from timeline + actual windows.
    event_home_record = {ev.event_id: ev.record_id for ev in timeline.seizure_events}
    event_all_records: dict[str, set[str]] = {ev.event_id: {ev.record_id} for ev in timeline.seizure_events}
    for w in windows:
        if w.event_id is not None and w.label_class in _EVENT_LINKED_CLASSES:
            event_all_records.setdefault(w.event_id, set()).add(w.record_id)

    roles_ordered = (
        SplitRole.FIT_TRAIN.value,
        SplitRole.INNER_VALIDATION.value,
        SplitRole.CALIBRATION.value,
        SplitRole.OUTER_TEST.value,
    )

    for fold in manifest.folds:
        fid = fold.fold_id
        role_rids: dict[str, set[str]] = {r: set(fold.entries[r].record_ids) for r in roles_ordered}
        role_wids: dict[str, set[str]] = {}
        role_eids: dict[str, set[str]] = {}

        for r in roles_ordered:
            wids: set[str] = set()
            eids: set[str] = set(fold.entries[r].event_ids)
            for rid in role_rids[r]:
                for w in windows_by_record.get(rid, ()):
                    wids.add(w.window_id)
                    if w.event_id is not None and w.label_class in _EVENT_LINKED_CLASSES:
                        eids.add(w.event_id)
            for eid, home_rid in event_home_record.items():
                if home_rid in role_rids[r]:
                    eids.add(eid)
            role_wids[r] = wids
            role_eids[r] = eids

        # 1. Pairwise record, window, and seizure event disjointness across all 4 roles.
        for i in range(len(roles_ordered)):
            for j in range(i + 1, len(roles_ordered)):
                ra, rb = roles_ordered[i], roles_ordered[j]
                rec_ov = sorted(role_rids[ra] & role_rids[rb])
                if rec_ov:
                    errors.append(f"fold_{fid}:record_overlap:{ra}&{rb}:{rec_ov}")
                win_ov = sorted(role_wids[ra] & role_wids[rb])
                if win_ov:
                    errors.append(
                        f"fold_{fid}:window_overlap:{ra}&{rb}:count={len(win_ov)}:sample={win_ov[:3]}"
                    )
                ev_ov = sorted(role_eids[ra] & role_eids[rb])
                if ev_ov:
                    errors.append(f"fold_{fid}:seizure_event_overlap:{ra}&{rb}:{ev_ov}")

        # 2. Record coverage check.
        union_rids = set().union(*role_rids.values())
        missing_rids = sorted(expected_rids - union_rids)
        unknown_rids = sorted(union_rids - expected_rids)
        if missing_rids:
            errors.append(f"fold_{fid}:missing_records_from_split:{missing_rids}")
        if unknown_rids:
            errors.append(f"fold_{fid}:unknown_records_in_split:{unknown_rids}")

        # 3. Cross-file preictal/SPH/postictal history leakage check per event.
        rid_to_role: dict[str, str] = {}
        for r in roles_ordered:
            for rid in role_rids[r]:
                rid_to_role[rid] = r

        for eid, dep_rids in sorted(event_all_records.items()):
            touched_roles = sorted({rid_to_role[rid] for rid in dep_rids if rid in rid_to_role})
            if len(touched_roles) > 1:
                role_breakdown = {
                    r: sorted(rid for rid in dep_rids if rid_to_role.get(rid) == r)
                    for r in touched_roles
                }
                errors.append(
                    f"fold_{fid}:cross_file_event_history_leakage:event={eid}:roles={role_breakdown}"
                )

        # 4. Non-empty critical roles check.
        if not role_rids[SplitRole.FIT_TRAIN.value]:
            errors.append(f"fold_{fid}:empty_fit_train")
        if not role_rids[SplitRole.OUTER_TEST.value]:
            errors.append(f"fold_{fid}:empty_outer_test")
        if not role_rids[SplitRole.CALIBRATION.value]:
            warnings.append(f"fold_{fid}:empty_calibration")
        if not role_rids[SplitRole.INNER_VALIDATION.value]:
            warnings.append(f"fold_{fid}:empty_inner_validation")

        # Check fit_train has both positive (preictal/sph) and negative (interictal) windows when windows provided.
        if windows:
            ft_wins = [w for rid in role_rids[SplitRole.FIT_TRAIN.value] for w in windows_by_record.get(rid, ())]
            n_ft_pos = sum(1 for w in ft_wins if w.label > 0.0)
            n_ft_neg = sum(1 for w in ft_wins if w.label == 0.0)
            if n_ft_pos == 0:
                errors.append(f"fold_{fid}:fit_train_has_zero_preictal_windows")
            if n_ft_neg == 0:
                warnings.append(f"fold_{fid}:fit_train_has_zero_interictal_windows")

        fold_summaries.append(
            {
                "fold_id": fid,
                "record_counts": {r: len(role_rids[r]) for r in roles_ordered},
                "window_counts": {r: len(role_wids[r]) for r in roles_ordered},
                "event_ids": {r: sorted(role_eids[r]) for r in roles_ordered},
            }
        )

    report = SplitValidationReport(
        ok=len(errors) == 0,
        patient_id=manifest.patient_id,
        protocol_id=manifest.protocol_id,
        n_folds_checked=len(manifest.folds),
        errors=tuple(errors),
        warnings=tuple(warnings),
        fold_summaries=tuple(fold_summaries),
    )
    if raise_on_error and not report.ok:
        raise ValueError(f"Split manifest validation failed ({len(errors)} errors): {errors[:5]}")
    return report
