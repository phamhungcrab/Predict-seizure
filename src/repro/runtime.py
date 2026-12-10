"""Deterministic runtime initialization for the single GPU-reproducible PyTorch pipeline.

Task P02.02:
  - Verifies pre-launch environment variables (PYTHONHASHSEED, CUBLAS_WORKSPACE_CONFIG)
    without ever faking os.environ["PYTHONHASHSEED"] mid-process.
  - Configures PyTorch determinism strictly (use_deterministic_algorithms(True),
    cudnn.benchmark=False, cudnn.deterministic=True, allow_tf32=False) with explicit
    error propagation (never silently disables determinism).
  - Supports configurable CPU thread pools without a hardcoded global 1-thread choke.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Mapping

from src.repro.seed import DEFAULT_MASTER_SEED, SeedConfig, SeedManager

DEFAULT_CUBLAS_WORKSPACE_CONFIG: str = ":4096:8"
VALID_CUBLAS_WORKSPACE_CONFIGS: frozenset[str] = frozenset({":4096:8", ":16:8"})


class RuntimeDeterminismError(RuntimeError):
    """Raised when required pre-launch or PyTorch determinism invariants are violated."""


def compute_python_hash_witness() -> dict[str, int]:
    """Return concrete built-in hash() outputs verifying real PYTHONHASHSEED behavior."""
    tokens = (
        "eeg_seizure_repro_witness_v1",
        "chb01_03.edf",
        "FP1-F7",
        "OFFLINE_NON_CAUSAL_REFERENCE",
    )
    return {tok: int(hash(tok)) for tok in tokens}


def build_deterministic_env(
    *,
    hash_seed: int | str = DEFAULT_MASTER_SEED,
    cublas_workspace_config: str = DEFAULT_CUBLAS_WORKSPACE_CONFIG,
    base_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a child-process environment with pre-launch determinism variables set."""
    if cublas_workspace_config not in VALID_CUBLAS_WORKSPACE_CONFIGS:
        raise ValueError(
            f"Unsupported CUBLAS_WORKSPACE_CONFIG={cublas_workspace_config!r}; "
            f"expected one of {sorted(VALID_CUBLAS_WORKSPACE_CONFIGS)}."
        )
    seed_str = str(int(hash_seed))
    if int(seed_str) < 0 or int(seed_str) > 4294967295:
        raise ValueError(f"PYTHONHASHSEED must be in [0, 4294967295], got {seed_str!r}.")

    env = dict(os.environ if base_env is None else base_env)
    env["PYTHONHASHSEED"] = seed_str
    env["CUBLAS_WORKSPACE_CONFIG"] = cublas_workspace_config
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


@dataclass(frozen=True)
class EnvVerificationResult:
    """Result of checking pre-launch determinism environment variables."""

    pythonhashseed: str | None
    pythonhashseed_ok: bool
    cublas_workspace_config: str | None
    cublas_workspace_ok: bool
    hash_witness: dict[str, int]
    issues: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "pythonhashseed": self.pythonhashseed,
            "pythonhashseed_ok": self.pythonhashseed_ok,
            "cublas_workspace_config": self.cublas_workspace_config,
            "cublas_workspace_ok": self.cublas_workspace_ok,
            "hash_witness": dict(self.hash_witness),
            "issues": list(self.issues),
        }


def verify_prelaunch_env(
    *,
    expected_hash_seed: int | str | None = None,
    require_cublas_workspace: bool = False,
) -> EnvVerificationResult:
    """Inspect pre-launch env vars (never mutates os.environ['PYTHONHASHSEED'] mid-process)."""
    issues: list[str] = []
    ph = os.environ.get("PYTHONHASHSEED")
    ph_ok = ph is not None and ph.isdigit() and 0 <= int(ph) <= 4294967295
    if not ph_ok:
        issues.append(
            "PYTHONHASHSEED is not set to an integer before interpreter startup; "
            "launch via scripts/run_deterministic.py."
        )
    elif expected_hash_seed is not None and ph != str(int(expected_hash_seed)):
        ph_ok = False
        issues.append(
            f"PYTHONHASHSEED={ph!r} does not match expected {str(int(expected_hash_seed))!r}."
        )

    cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    cublas_ok = cublas in VALID_CUBLAS_WORKSPACE_CONFIGS
    if require_cublas_workspace and not cublas_ok:
        issues.append(
            f"CUBLAS_WORKSPACE_CONFIG={cublas!r} is missing or invalid for CUDA determinism; "
            f"expected one of {sorted(VALID_CUBLAS_WORKSPACE_CONFIGS)}."
        )

    return EnvVerificationResult(
        pythonhashseed=ph,
        pythonhashseed_ok=ph_ok,
        cublas_workspace_config=cublas,
        cublas_workspace_ok=cublas_ok,
        hash_witness=compute_python_hash_witness(),
        issues=tuple(issues),
    )


@dataclass(frozen=True)
class RuntimeConfig:
    """Single official GPU-reproducible runtime configuration (no multi-profile splits)."""

    master_seed: int = DEFAULT_MASTER_SEED
    split_seed: int | None = None
    train_seed: int | None = None
    cpu_num_threads: int | None = None
    cpu_interop_threads: int | None = None
    warn_only_deterministic_ops: bool = False
    cublas_workspace_config: str = DEFAULT_CUBLAS_WORKSPACE_CONFIG

    def to_seed_config(self) -> SeedConfig:
        return SeedConfig(
            master_seed=self.master_seed,
            split_seed=self.split_seed,
            train_seed=self.train_seed,
        )


@dataclass(frozen=True)
class RuntimeReport:
    """Machine-auditable runtime determinism verification report."""

    python_version: str
    platform_info: str
    torch_version: str
    cuda_available: bool
    cuda_version: str | None
    cudnn_version: int | None
    cuda_device_name: str | None
    env_verification: EnvVerificationResult
    deterministic_algorithms_enabled: bool
    deterministic_algorithms_warn_only: bool
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    cuda_matmul_allow_tf32: bool
    cudnn_allow_tf32: bool
    torch_num_threads: int
    torch_num_interop_threads: int
    applied_global_seeds: dict[str, int]
    seed_manifest: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "platform": self.platform_info,
            "torch_version": self.torch_version,
            "cuda_available": self.cuda_available,
            "cuda_version": self.cuda_version,
            "cudnn_version": self.cudnn_version,
            "cuda_device_name": self.cuda_device_name,
            "env_verification": self.env_verification.to_dict(),
            "deterministic_algorithms_enabled": self.deterministic_algorithms_enabled,
            "deterministic_algorithms_warn_only": self.deterministic_algorithms_warn_only,
            "cudnn_benchmark": self.cudnn_benchmark,
            "cudnn_deterministic": self.cudnn_deterministic,
            "cuda_matmul_allow_tf32": self.cuda_matmul_allow_tf32,
            "cudnn_allow_tf32": self.cudnn_allow_tf32,
            "torch_num_threads": self.torch_num_threads,
            "torch_num_interop_threads": self.torch_num_interop_threads,
            "applied_global_seeds": dict(self.applied_global_seeds),
            "seed_manifest": dict(self.seed_manifest),
        }

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path


def configure_deterministic_runtime(
    config: RuntimeConfig | None = None,
    *,
    seed_manager: SeedManager | None = None,
    patient_id: str = "",
    fold_id: int | str = "",
    strict_env: bool = True,
) -> RuntimeReport:
    """Initialize PyTorch determinism, CPU threads, and centralized RNG streams.

    Raises RuntimeDeterminismError if strict_env=True and PYTHONHASHSEED (or
    CUBLAS_WORKSPACE_CONFIG on CUDA runtimes) was not set prior to Python startup.
    Never silently disables torch.use_deterministic_algorithms(True).
    """
    import torch

    cfg = config if config is not None else RuntimeConfig()
    mgr = seed_manager if seed_manager is not None else SeedManager(cfg.to_seed_config())

    cuda_available = bool(torch.cuda.is_available())
    env_check = verify_prelaunch_env(require_cublas_workspace=cuda_available)
    if strict_env and not env_check.ok:
        raise RuntimeDeterminismError(
            "Pre-launch determinism environment check failed: " + " | ".join(env_check.issues)
        )

    # Strict PyTorch deterministic algorithms (explicit error reporting on non-deterministic ops).
    torch.use_deterministic_algorithms(True, warn_only=bool(cfg.warn_only_deterministic_ops))

    # Disable cuDNN autotuner and TF32 implicit precision reduction on Ampere+ GPUs.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Configurable CPU thread pool (never a hardcoded global 1-thread choke).
    if cfg.cpu_num_threads is not None:
        if int(cfg.cpu_num_threads) < 1:
            raise ValueError(f"cpu_num_threads must be >= 1, got {cfg.cpu_num_threads}")
        torch.set_num_threads(int(cfg.cpu_num_threads))
    if cfg.cpu_interop_threads is not None:
        if int(cfg.cpu_interop_threads) < 1:
            raise ValueError(f"cpu_interop_threads must be >= 1, got {cfg.cpu_interop_threads}")
        try:
            torch.set_num_interop_threads(int(cfg.cpu_interop_threads))
        except RuntimeError:
            # PyTorch allows setting interop threads only once before parallel work starts.
            pass

    applied_seeds = mgr.seed_global_runtime(
        patient_id=patient_id,
        fold_id=fold_id,
        seed_cuda=cuda_available,
    )

    cuda_device_name: str | None = None
    cudnn_version: int | None = None
    if cuda_available:
        cuda_device_name = str(torch.cuda.get_device_name(0))
        cudnn_ver = torch.backends.cudnn.version()
        cudnn_version = None if cudnn_ver is None else int(cudnn_ver)

    return RuntimeReport(
        python_version=sys.version.split()[0],
        platform_info=platform.platform(),
        torch_version=str(torch.__version__),
        cuda_available=cuda_available,
        cuda_version=None if torch.version.cuda is None else str(torch.version.cuda),
        cudnn_version=cudnn_version,
        cuda_device_name=cuda_device_name,
        env_verification=env_check,
        deterministic_algorithms_enabled=bool(torch.are_deterministic_algorithms_enabled()),
        deterministic_algorithms_warn_only=bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        torch_num_threads=int(torch.get_num_threads()),
        torch_num_interop_threads=int(torch.get_num_interop_threads()),
        applied_global_seeds=applied_seeds,
        seed_manifest=mgr.export_manifest().to_dict(),
    )
