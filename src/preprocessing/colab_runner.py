"""Testable orchestration helpers for `colab/02_preprocessing.ipynb` (Phase 02.1 Tasks 1 & 2).

Encapsulates:
  1. Repository discovery, cloning (`https://github.com/phamhungcrab/Predict-seizure.git`),
     branch checkout (`research/chb01`), and exact commit-SHA pinning verification.
  2. Lockfile-aligned Colab dependency verification & bootstrap (`mne==1.13.2`, `antropy==0.2.3`,
     matching `requirements-lock-colab-gpu.txt`).
  3. Configurable preprocessing mode selection (`single_edf`, `subset`, `full_42_edf`, `resume`)
     with `resume=True` ON by default across ALL modes unless `force_rebuild=True`.
  4. Strict programmatic verdict computation (`PASS`, `PARTIAL`, `FAILED`) validating actual
     on-disk shard completeness against the official manifest (`42` EDFs -> `168` 4-layer shards
     in `full_42_edf` / `resume`), never treating a partial subset of EDFs as full completion.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data.schema import RecordMetadata
from src.preprocessing.pipeline import PreprocessingRunReport
from src.preprocessing.storage import CacheLayout, verify_shard_integrity

DEFAULT_REPO_URL: str = "https://github.com/phamhungcrab/Predict-seizure.git"
DEFAULT_REPO_BRANCH: str = "research/chb01"

COLAB_PINNED_INSTALL_SPECS: tuple[tuple[str, str], ...] = (
    ("mne", "mne==1.13.2"),
    ("antropy", "antropy==0.2.3"),
    ("yaml", "PyYAML>=6.0"),
)

VERIFIED_STACK_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "mne",
    "antropy",
    "numba",
    "h5py",
    "PyYAML",
    "psutil",
    "torch",
)


class RepositoryPinVerificationError(RuntimeError):
    """Raised when git checkout fails to match the requested commit SHA."""


class IncompletePreprocessingError(RuntimeError):
    """Raised when strict mode requires PASS but execution produced PARTIAL or FAILED."""


class PreprocessingMode(str, Enum):
    """Supported execution modes in `colab/02_preprocessing.ipynb`."""

    SINGLE_EDF = "single_edf"
    SUBSET = "subset"
    FULL_42_EDF = "full_42_edf"
    RESUME = "resume"


class ExecutionVerdict(str, Enum):
    """Programmatic end-of-notebook validation verdict."""

    PASS = "PASS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


@dataclass(frozen=True)
class ModeSelectionPlan:
    """Manifest-reconciled record selection plan for a requested preprocessing mode."""

    mode: PreprocessingMode
    expected_records: int
    selected_records: tuple[RecordMetadata, ...]
    missing_manifest_filenames: tuple[str, ...]
    effective_resume: bool
    force_rebuild: bool

    @property
    def is_input_complete(self) -> bool:
        return len(self.selected_records) == self.expected_records and len(self.missing_manifest_filenames) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "expected_records": self.expected_records,
            "selected_record_count": len(self.selected_records),
            "selected_filenames": [r.filename for r in self.selected_records],
            "missing_manifest_count": len(self.missing_manifest_filenames),
            "missing_manifest_filenames": list(self.missing_manifest_filenames),
            "effective_resume": self.effective_resume,
            "force_rebuild": self.force_rebuild,
            "is_input_complete": self.is_input_complete,
        }


@dataclass(frozen=True)
class PreprocessingVerdictReport:
    """Auditable validation verdict verifying shard counts, SHA-256 integrity, and entropy health."""

    verdict: ExecutionVerdict
    mode: str
    expected_records: int
    processed_records: int
    expected_layers_per_record: int
    expected_total_shards: int
    verified_complete_shards: int
    missing_manifest_filenames: tuple[str, ...]
    invalid_or_corrupt_shards: tuple[str, ...]
    entropy_failed_count: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "mode": self.mode,
            "expected_records": self.expected_records,
            "processed_records": self.processed_records,
            "expected_layers_per_record": self.expected_layers_per_record,
            "expected_total_shards": self.expected_total_shards,
            "verified_complete_shards": self.verified_complete_shards,
            "missing_manifest_count": len(self.missing_manifest_filenames),
            "missing_manifest_filenames": list(self.missing_manifest_filenames),
            "invalid_or_corrupt_shards": list(self.invalid_or_corrupt_shards),
            "entropy_failed_count": self.entropy_failed_count,
            "reasons": list(self.reasons),
        }


def resolve_effective_resume(*, resume: bool = True, force_rebuild: bool = False) -> bool:
    """Compute effective cache-resume flag (`True` by default across ALL modes unless `force_rebuild=True`)."""
    return bool(resume and not force_rebuild)


def resolve_effective_workers(
    configured_workers: int = 6,
    *,
    cpu_logical_cores: int | None = None,
) -> int:
    """Clamp configured worker pool (`6` optimal on 8C/16T desktop) safely on 2-vCPU Colab VMs."""
    avail = cpu_logical_cores if cpu_logical_cores is not None else (os.cpu_count() or 2)
    return max(1, min(int(configured_workers), max(1, int(avail))))


def ensure_colab_dependencies(
    *,
    install_if_missing: bool = True,
    enforce_pinned_versions: bool = False,
) -> dict[str, Any]:
    """Install missing/unpinned Colab dependencies (`mne==1.13.2`, `antropy==0.2.3`) and report stack versions."""
    specs_to_install: list[str] = []
    for mod_name, pip_spec in COLAB_PINNED_INSTALL_SPECS:
        spec_found = importlib.util.find_spec(mod_name) is not None
        if not spec_found:
            specs_to_install.append(pip_spec)
        elif enforce_pinned_versions and "==" in pip_spec:
            pkg_name, req_ver = pip_spec.split("==", 1)
            try:
                cur_ver = importlib.metadata.version(pkg_name)
            except importlib.metadata.PackageNotFoundError:
                cur_ver = ""
            if cur_ver != req_ver:
                specs_to_install.append(pip_spec)

    if specs_to_install and install_if_missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *specs_to_install])

    versions: dict[str, str | None] = {}
    for pkg in VERIFIED_STACK_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    return {
        "installed_specs": specs_to_install if install_if_missing else [],
        "verified_versions": versions,
    }


def resolve_or_clone_repository(
    *,
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = DEFAULT_REPO_BRANCH,
    commit_sha: str | None = None,
    candidate_roots: Sequence[Path] | None = None,
    clone_destination: Path = Path("/content/Predict-seizure"),
    allow_clone: bool = True,
) -> dict[str, Any]:
    """Locate an existing repository checkout or clone `repo_url` (`branch`) and optionally pin `commit_sha`."""
    pinned_sha = (commit_sha or "").strip() or None
    candidates: list[Path] = []
    if candidate_roots is not None:
        candidates.extend(Path(p) for p in candidate_roots)
    else:
        env_root = os.environ.get("EEG_WORKSPACE_ROOT", "").strip()
        if env_root:
            candidates.append(Path(env_root))
        cwd = Path.cwd().resolve()
        candidates.extend(
            [
                cwd,
                cwd.parent,
                clone_destination,
                Path("/content/drive/MyDrive/Predict-seizure"),
            ]
        )

    resolved: Path | None = None
    for cand in candidates:
        if (cand / "src" / "preprocessing" / "pipeline.py").is_file():
            resolved = cand.resolve()
            break

    cloned = False
    if resolved is None:
        if not allow_clone:
            raise FileNotFoundError("Could not resolve Predict-seizure repository root and allow_clone=False.")
        clone_destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            ["git", "clone", "--branch", branch, repo_url, str(clone_destination)]
        )
        resolved = clone_destination.resolve()
        cloned = True

    if pinned_sha is not None:
        head_now = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if not head_now.lower().startswith(pinned_sha.lower()):
            chk = subprocess.run(
                ["git", "checkout", pinned_sha],
                cwd=resolved,
                capture_output=True,
                text=True,
                check=False,
            )
            if chk.returncode != 0:
                subprocess.run(
                    ["git", "fetch", "--all", "--quiet"],
                    cwd=resolved,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                chk2 = subprocess.run(
                    ["git", "checkout", pinned_sha],
                    cwd=resolved,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if chk2.returncode != 0:
                    raise RepositoryPinVerificationError(
                        f"Failed to checkout requested commit '{pinned_sha}': {chk2.stderr.strip()}"
                    )
        verified_head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if not verified_head.lower().startswith(pinned_sha.lower()):
            raise RepositoryPinVerificationError(
                f"HEAD '{verified_head}' does not match pinned commit SHA '{pinned_sha}'."
            )

    git_branch = (
        subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        or "unknown"
    )
    git_full = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        or "unknown"
    )
    return {
        "repo_root": resolved,
        "repo_name": resolved.name,
        "repo_url_configured": repo_url,
        "cloned_fresh": cloned,
        "git_branch": git_branch,
        "git_commit_full": git_full,
        "git_commit_short": git_full[:12] if git_full != "unknown" else "unknown",
        "requested_commit_sha": pinned_sha,
        "pinned_commit_verified": (
            git_full.lower().startswith(pinned_sha.lower()) if pinned_sha is not None else None
        ),
    }


def _is_interactive_colab_frontend_available() -> bool:
    """Return True only when an interactive IPython kernel supporting stdin prompts is active."""
    if os.environ.get("EEG_NONINTERACTIVE", "").strip().lower() in ("1", "true", "yes"):
        return False
    if importlib.util.find_spec("google.colab") is None:
        return False
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]
    except Exception:
        return False
    ip = get_ipython()
    if ip is None:
        return False
    kernel = getattr(ip, "kernel", None)
    if kernel is None:
        return False
    # nbclient and headless batch kernels disable `_allow_stdin` so prompts never hang!
    return bool(getattr(kernel, "_allow_stdin", False))


def ensure_colab_drive_mount(
    drive_root_name: str = "EEG_Research",
    *,
    auto_mount: bool = True,
    mount_point: Path = Path("/content/drive"),
) -> dict[str, Any]:
    """Detect or interactively mount Google Drive in Colab without hanging headless/nbclient kernels."""
    clean_name = str(drive_root_name).strip("/") or "EEG_Research"
    mydrive = Path(mount_point) / "MyDrive"
    project_path = mydrive / clean_name

    if mydrive.is_dir():
        project_path.mkdir(parents=True, exist_ok=True)
        return {
            "drive_mounted": True,
            "drive_mount_status": "mounted_ready",
            "mounted_drive_path": project_path,
            "instructions": None,
        }

    mount_status = "unmounted_auto_mount_disabled"
    if auto_mount:
        if _is_interactive_colab_frontend_available():
            try:
                from google.colab import drive as colab_drive  # type: ignore[import-not-found]

                colab_drive.mount(str(mount_point))
                if mydrive.is_dir():
                    project_path.mkdir(parents=True, exist_ok=True)
                    return {
                        "drive_mounted": True,
                        "drive_mount_status": "mounted_via_interactive_colab_consent",
                        "mounted_drive_path": project_path,
                        "instructions": None,
                    }
                mount_status = "unmounted_after_mount_attempt"
            except Exception as exc:
                mount_status = f"unmounted_mount_declined_or_unavailable:{type(exc).__name__}"
        elif importlib.util.find_spec("google.colab") is not None:
            mount_status = "unmounted_headless_noninteractive_colab_kernel"
        else:
            mount_status = "unmounted_non_colab_environment"

    instructions = (
        f"Google Drive is not mounted at '{mydrive}'. In an interactive Colab browser tab run "
        f"`from google.colab import drive; drive.mount('{mount_point}')`, or in headless CLI/batch "
        "sessions stage & sync artifacts via `python scripts/sync_drive.py` (OAuth2 drive.file scope) "
        "or set `EEG_CACHE_DIR` / `EEG_PHASE03_DURABLE_SYNC_DIR` (zero raw credential copying)."
    )
    return {
        "drive_mounted": False,
        "drive_mount_status": mount_status,
        "mounted_drive_path": project_path,
        "instructions": instructions,
    }


def select_records_for_mode(
    *,
    mode: PreprocessingMode | str,
    manifest_records: Sequence[RecordMetadata],
    available_edf_map: Mapping[str, Path],
    subset_filenames: Sequence[str] = ("chb01_03.edf", "chb01_27.edf"),
    resume: bool = True,
    force_rebuild: bool = False,
) -> ModeSelectionPlan:
    """Select records for a requested mode while tracking official manifest completeness."""
    parsed_mode = mode if isinstance(mode, PreprocessingMode) else PreprocessingMode(str(mode).strip())
    if not manifest_records:
        raise ValueError("manifest_records cannot be empty.")

    eff_resume = resolve_effective_resume(resume=resume, force_rebuild=force_rebuild)
    avail_records = [r for r in manifest_records if r.filename in available_edf_map]

    if parsed_mode == PreprocessingMode.SINGLE_EDF:
        selected = tuple(sorted(avail_records, key=lambda r: (r.byte_size, r.filename))[:1])
        missing = () if len(selected) == 1 else (manifest_records[0].filename,)
        return ModeSelectionPlan(
            mode=parsed_mode,
            expected_records=1,
            selected_records=selected,
            missing_manifest_filenames=missing,
            effective_resume=eff_resume,
            force_rebuild=bool(force_rebuild),
        )

    if parsed_mode == PreprocessingMode.SUBSET:
        wanted = list(dict.fromkeys(subset_filenames))
        wanted_set = set(wanted)
        selected = tuple(r for r in avail_records if r.filename in wanted_set)
        selected_names = {r.filename for r in selected}
        missing = tuple(fn for fn in wanted if fn not in selected_names)
        return ModeSelectionPlan(
            mode=parsed_mode,
            expected_records=len(wanted),
            selected_records=selected,
            missing_manifest_filenames=missing,
            effective_resume=eff_resume,
            force_rebuild=bool(force_rebuild),
        )

    # FULL_42_EDF or RESUME: ALWAYS validate against 100% of official manifest records (e.g. 42 for chb01)!
    avail_names = {r.filename for r in avail_records}
    missing_full = tuple(r.filename for r in manifest_records if r.filename not in avail_names)
    return ModeSelectionPlan(
        mode=parsed_mode,
        expected_records=len(manifest_records),
        selected_records=tuple(avail_records),
        missing_manifest_filenames=missing_full,
        effective_resume=eff_resume,
        force_rebuild=bool(force_rebuild),
    )


def evaluate_preprocessing_verdict(
    *,
    plan: ModeSelectionPlan,
    report: PreprocessingRunReport | None,
    cache_root: Path,
    patient_id: str,
    materialize_layer4: bool = True,
    layer4_repr_tag: str = "xds_128hz_bands_channels_time",
    verify_sha256: bool = True,
    strict_raise_on_non_pass: bool = False,
) -> PreprocessingVerdictReport:
    """Compute programmatic `PASS` / `PARTIAL` / `FAILED` verdict against official manifest expectations."""
    layers_per_rec = 4 if materialize_layer4 else 3
    expected_total_shards = plan.expected_records * layers_per_rec
    processed_records = 0 if report is None else int(report.n_records)
    entropy_failed = 0 if report is None else int(report.aggregate_entropy_stats.get("failed", 0))
    entropy_corrupt = 0 if report is None else int(report.aggregate_entropy_stats.get("corrupt_input", 0))

    layout = CacheLayout(cache_root=Path(cache_root))
    layer_dirs: list[tuple[str, Path]] = [
        ("L1", layout.layer1_dir(patient_id)),
        ("L2", layout.layer2_dir(patient_id)),
        ("L3", layout.layer3_dir(patient_id)),
    ]
    if materialize_layer4:
        layer_dirs.append(("L4", layout.layer4_dir(patient_id, repr_tag=layer4_repr_tag)))

    verified_complete_shards = 0
    invalid_or_corrupt: list[str] = []

    for rec in plan.selected_records:
        for l_tag, l_dir in layer_dirs:
            chk = verify_shard_integrity(l_dir, rec.record_id, verify_sha256=verify_sha256)
            if chk.valid:
                verified_complete_shards += 1
            else:
                invalid_or_corrupt.append(f"{l_tag}:{rec.record_id}:{chk.reason}")

    reasons: list[str] = []
    if len(plan.selected_records) == 0 or report is None or processed_records == 0:
        reasons.append("zero_records_processed")
    if entropy_failed > 0 or entropy_corrupt > 0:
        reasons.append(f"entropy_failures_detected:failed={entropy_failed},corrupt={entropy_corrupt}")
    if invalid_or_corrupt:
        reasons.append(f"invalid_or_corrupt_shards:{len(invalid_or_corrupt)}")
    if plan.missing_manifest_filenames:
        reasons.append(
            f"missing_manifest_edfs:{len(plan.missing_manifest_filenames)}_of_{plan.expected_records}"
        )
    if verified_complete_shards < expected_total_shards:
        reasons.append(
            f"incomplete_shard_coverage:{verified_complete_shards}_of_{expected_total_shards}"
        )

    if (
        len(plan.selected_records) == 0
        or report is None
        or processed_records == 0
        or verified_complete_shards == 0
        or len(invalid_or_corrupt) > 0
        or entropy_failed > 0
        or entropy_corrupt > 0
    ):
        verdict = ExecutionVerdict.FAILED
    elif (
        len(plan.missing_manifest_filenames) > 0
        or processed_records < plan.expected_records
        or verified_complete_shards < expected_total_shards
    ):
        verdict = ExecutionVerdict.PARTIAL
    else:
        verdict = ExecutionVerdict.PASS

    out = PreprocessingVerdictReport(
        verdict=verdict,
        mode=plan.mode.value,
        expected_records=plan.expected_records,
        processed_records=processed_records,
        expected_layers_per_record=layers_per_rec,
        expected_total_shards=expected_total_shards,
        verified_complete_shards=verified_complete_shards,
        missing_manifest_filenames=plan.missing_manifest_filenames,
        invalid_or_corrupt_shards=tuple(invalid_or_corrupt),
        entropy_failed_count=entropy_failed + entropy_corrupt,
        reasons=tuple(reasons),
    )

    if strict_raise_on_non_pass and out.verdict != ExecutionVerdict.PASS:
        raise IncompletePreprocessingError(
            f"Preprocessing verdict is {out.verdict.value} (expected PASS) for mode='{out.mode}': "
            f"{', '.join(out.reasons)}"
        )
    return out
