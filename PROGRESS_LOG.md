# PROGRESS_LOG.md — Chronological Audit & Engineering Log

---

## 2026-12-10 — Phase 01/06: Scientific Audit & Dataset Engineering (`READY_FOR_REVIEW`)
- Audited `pipeline_3e_v17` (blob SHA `2f12a62c40518fa9da7c7af423e68a71f1c0493a`, untouched), `README.md`, `requirements.txt`, git history (`v4 -> v17`), and `EEG_seizure_prediction_tai_lieu_trao_đổi.docx` (forensically proved 29-EDF subset).
- Acquired and verified `42 / 42` official `chb01` EDFs + `7 / 7` `.edf.seizures` against upstream PhysioNet `SHA256SUMS.txt` (`100%` parity, fingerprint `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`).
- Delivered `DATA_CONTRACT v1.0.0` (`src/data/*`), `24 / 24` passing `pytest` tests, `A0` (7-fold) & `A1` (5-fold) split manifests, empirical `T8-P8` bit-identity (`C=22`) & `T7-P7`/`P7-T7` rank-21 polarity-inversion proofs, look-ahead audit (`6.60 s` MNE vs `0.0` Branch B), sampling-rate DSP research, literature synthesis, and Phase 01 governance handoff.

---

## 2026-12-10 — Phase 02/06: Reproducible Preprocessing, Storage & Colab (`READY_FOR_REVIEW`)

### 1. Prerequisite Re-Verification, Spec Reconciliation & Milestone 1 Git Push
- Independently re-verified `pipeline_3e_v17` SHA, 42-EDF dataset fingerprint, and `scripts/validate_manifest.py` (`ok: true`).
- Hardened `.gitignore` (`dataset-ops`) to block `cache/`, `*.edf`, `*.npy`, `*.h5`, credentials/tokens, `temp/`, `.agents/`, `AGENTS.md`, and `.docx`.
- Reconciled `PROJECT_SPEC.md` == `docs/phase01/PROJECT_SPEC.md` and `docs/phase01/DATA_CONTRACT.md` (`source-auditor`) with Decisions `D1–D7` & Section 5 (preserving verbatim `OFFLINE_NON_CAUSAL_REFERENCE` Branch A reference, Layer-1 raw `256 Hz` Branch B inheritance, single official GPU-reproducible PyTorch architecture).
- Created branch `research/chb01` (`lead-verifier`, leaving `main` and `upstream` untouched) and pushed **Milestone 1** (`66` clean files) to `origin research/chb01` at commit `1d12d57bb3333cdc7478e8359da5f306b6991c9f`.

### 2. Centralized Reproducibility, 4-Layer Sharded Storage & Fast Entropy (`source-auditor`, `data-architect`, `research-theory`)
- Implemented `src/repro/{seed,runtime}.py`, `scripts/run_deterministic.py`, and `src/training/{datasets,checkpoints}.py` (`10/10` pytest passed covering Tests 1, 2, 9, 12, 13 + 4-mode `TrainingCheckpointContract`).
- Implemented `src/preprocessing/{fingerprints,storage,dsp_parity,entropy,pipeline}.py` (`6/6` pytest passed covering Tests 3–8 + `BranchMixError`): Numba sorted-sweep Chebyshev `SE` + Numba `PE` + batched FFT `SPE` achieved **`4.05x–4.33x` single-core speedup** with **bit-exact `SE`/`PE` (`0.0`)** and `1.19e-07` `SPE` parity, zero silent failures.
- Re-verified sampling-rate aliasing across 6 signal classes including `660` real `chb01` channel-windows (`32.84%` aliased-to-true ratio inside `58–64 Hz` on real EEG; honest SVD rank bounds for linear patch projection), locked `requirements-lock-windows-cpu.txt` & `configs/phase02_default.yaml`, and published top-level `docs/RESEARCH_REFERENCES.md` & `docs/PHASE01_REPORT.md` (`0` `file:///` links, `0` placeholders).

### 3. CPU/Storage Benchmarks, Full 42-EDF Production Build & Crash Recovery (`dataset-ops`)
- Benchmarked `1, 2, 4, 6, 8` persistent workers on real `chb01_01` + `chb01_03` (`1,438` windows): selected **`6` workers** (`3.92x` compute speedup, `4.18 GiB` process-tree peak RSS, bit-exact `0.0`); proved pooled `.npy` `memmap` (`44.07 ms/batch`) is **`34.52x` faster** than chunked HDF5 (`1,521.50 ms`) and **`30.56x` faster** than on-the-fly multiband (`1,347.09 ms`, saving `24.5 h` / 150 epochs).
- Executed **FULL 42 / 42 `chb01` 4-layer production preprocessing** in **`18.45 min`** (`1,106.84 s`, `4.36 GiB` peak tree RSS): **`168 / 168` `COMPLETE` shards** (`504` `.npy` files, `23,008,466,570` B = `23.01 GB` / `21.43 GiB`), **`1,924,230 / 1,924,230` (`100%`) valid entropy** (`0` silent failures), exact `29,155` raw / `28,887` valid / `84` SPH window reconciliation.
- Passed **`4 / 4` real live subprocess crash-recovery & DAG invalidation scenarios** (`crash_recovery_execution_log.json`).

### 4. Google Drive Durable Sync & Live Colab Tesla T4 GPU Verification (`env-perf-ops`)
- Implemented `src/preprocessing/drive_sync.py` & `scripts/sync_drive.py` via `drive.file` API: uploaded and streaming-read-back SHA-256 verified **`~666 MB`** of real `chb01` artifacts to `gdrive://EEG_Research/` (`19.32 MB/s` upload, `9.42 MB/s` download on `404.94 MB` shard).
- Executed `colab/02_preprocessing.ipynb` (`nbformat 4.5`, `6/6` code cells, `0` Windows drives) and live **Colab Tesla T4 GPU** smoke test (`phase02-t4-smoke`):
  - **Test 10:** Pulled `503.87 MB` from Drive with 100% SHA-256 & `0.0` tensor parity; ran 1-EDF + resume on Colab (`SE`/`PE` `0.0` cross-OS parity vs Windows Py3.12!).
  - **Test 11:** 2 independent subprocesses on real `chb01_rec_003` `B=64` batch achieved **6 / 6 bit-exact CUDA tensors (`0.0` error)** + bit-exact `EXACT_DETERMINISTIC_RESUME` with active `Dropout(0.2)`; warm step **`11.59 ms`**, peak VRAM **`486.74 MiB`**, T4 `cuFFT` `25.86x` kernel / `2.33x` end-to-end speedup vs CPU; pinned `requirements-lock-colab-gpu.txt`; verified **`0` active Colab sessions**.

### 5. Independent Stage 2 Audit, Worker-Isolation Catch, Streamlined Docs & Final Push (`lead-verifier`)
- Executed independent `40 / 40` `pytest` (`131.07 s`), independently hashed all `504 / 504` binary `.npy` disk payloads across all `168 / 168` shards (`81.41 s`, `0` mismatches, `0` stale `.tmp`), verified `eeg_ai_audit` (`0` errors/warnings across `src/`, `scripts/`, `colab/`), `paper_citation_audit` (`0` placeholders), `0` secrets, and `0` active Colab sessions.
- Caught and routed a real top-level `import torch` worker-isolation leak in `scripts/benchmark_preprocessing.py:L31` (`worker_isolation_verified: false` in initial benchmark JSON) to `@dataset-ops` for immediate lazy-import fix and live probe confirmation.
- Authored `artifacts/phase02/independent_verification_receipt.json`, `docs/PHASE02_REPORT.md` (12 chapters + 12-topic × 7-step Vietnamese Teaching Section), `docs/REVIEW_FOR_CHATGPT.md`, updated root governance files & `HANDOFF_PHASE02.md`, and pushed Phase 02 to `origin research/chb01`.
