#!/usr/bin/env python
"""Cross-platform pre-launch deterministic Python runner (Windows & Linux/Colab).

Sets PYTHONHASHSEED and CUBLAS_WORKSPACE_CONFIG BEFORE spawning the target Python
interpreter so CPython hash randomization and cuBLAS workspace allocation are genuinely
initialized deterministically at process startup.

Uses strictly Python standard-library imports to guarantee fast startup and zero
premature framework initialization.

Examples:
    python scripts/run_deterministic.py --seed 42 --check-env
    python scripts/run_deterministic.py --seed 42 -- -m pytest tests/test_repro_seed_and_runtime.py
    python scripts/run_deterministic.py --seed 42 -- scripts/run_preprocessing.py --patient chb01
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

DEFAULT_SEED: int = 42
DEFAULT_CUBLAS_CONFIG: str = ":4096:8"
VALID_CUBLAS_CONFIGS: frozenset[str] = frozenset({":4096:8", ":16:8"})
REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_env(seed: int, cublas_config: str) -> dict[str, str]:
    if seed < 0 or seed > 4294967295:
        raise ValueError(f"--seed / PYTHONHASHSEED must be in [0, 4294967295], got {seed}")
    if cublas_config not in VALID_CUBLAS_CONFIGS:
        raise ValueError(
            f"--cublas-config must be one of {sorted(VALID_CUBLAS_CONFIGS)}, got {cublas_config!r}"
        )
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(seed)
    env["CUBLAS_WORKSPACE_CONFIG"] = cublas_config
    # Ensure repository root is importable for `src.*` modules in spawned children.
    existing_py_path = env.get("PYTHONPATH", "")
    root_str = str(REPO_ROOT)
    parts = [p for p in existing_py_path.split(os.pathsep) if p]
    if root_str not in parts:
        env["PYTHONPATH"] = os.pathsep.join([root_str, *parts])
    return env


def _print_env_witness() -> int:
    tokens = (
        "eeg_seizure_repro_witness_v1",
        "chb01_03.edf",
        "FP1-F7",
        "OFFLINE_NON_CAUSAL_REFERENCE",
    )
    payload = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "pythonhashseed_env": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config_env": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "hash_witness": {tok: int(hash(tok)) for tok in tokens},
        "set_order_witness": list({"alpha", "beta", "gamma", "delta", "theta"}),
    }
    print(json.dumps(payload, indent=2))
    return 0


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Launch a Python script or module with pre-initialized deterministic env."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Integer value for PYTHONHASHSEED before interpreter startup (default: 42).",
    )
    parser.add_argument(
        "--cublas-config",
        type=str,
        default=DEFAULT_CUBLAS_CONFIG,
        help="Value for CUBLAS_WORKSPACE_CONFIG before CUDA init (default: :4096:8).",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Spawn a fresh child interpreter and emit JSON hash/env witness.",
    )
    parser.add_argument(
        "--internal-emit-witness",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    args, remainder = parse_args(argv)
    if args.internal_emit_witness:
        return _print_env_witness()

    if remainder and remainder[0] == "--":
        remainder = remainder[1:]

    env = _build_env(args.seed, args.cublas_config)

    if args.check_env:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--internal-emit-witness"]
        proc = subprocess.run(cmd, env=env, check=False)
        return int(proc.returncode)

    if not remainder:
        print(
            "Error: provide a target command after `--` (e.g., `-- script.py ...`) or pass --check-env.",
            file=sys.stderr,
        )
        return 2

    cmd = [sys.executable, *remainder]
    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
