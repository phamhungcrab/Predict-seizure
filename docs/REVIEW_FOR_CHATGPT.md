# REVIEW_FOR_CHATGPT.md — Single Entry-Point Technical Review (`Phase 01 + Phase 02`)

> **Repository:** `https://github.com/phamhungcrab/Predict-seizure` *(fork; `upstream` and `main` untouched)*  
> **Active Branch:** `research/chb01`  
> **Phase 01 Milestone 1 Commit SHA:** `1d12d57bb3333cdc7478e8359da5f306b6991c9f`  
> **Phase 02 Code, Tests & Evidence Commit SHA:** `5dc4dcf6e747421f8d803fb79334cdc1bcfb4ca9` (`5dc4dcf`)  
> **Active Phase:** **Phase 02 / 06 — Reproducible Preprocessing, Storage & Colab Integration**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All 28 Section 27 acceptance criteria independently verified; ZERO tasks marked `ACCEPTED` pending user & ChatGPT sign-off)*  
> **Immutable Legacy Baseline:** `pipeline_3e_v17` blob SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**), root `README.md` & `requirements.txt` (**untouched**)  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — **NOT** a certified clinical diagnostic or seizure-warning device.

---

## 1. Executive Summary & Current Status

Phase 02 is **100% implemented, executed on all 42 real `chb01` EDFs, verified end-to-end on both local Windows CPU and live Google Colab Tesla T4 GPU**, and independently audited by `lead-verifier` in fresh processes.

| Subsystem | Verified State | Evidence Tag | Primary Machine-Readable Proof |
| :--- | :--- | :--- | :--- |
| **Canonical Dataset (`CHB-MIT / chb01`)** | **`42 / 42` EDFs + `7 / 7` `.edf.seizures`**, `100%` PhysioNet `SHA256SUMS.txt` match (`97d2c234...`), `1,719,412,736 B`, `40.5522 h`, **`C = 22` channels** | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | [data_manifests/chb01_records.json](../data_manifests/chb01_records.json), [data_manifests/chb01_integrity_report.json](../data_manifests/chb01_integrity_report.json) |
| **Full 4-Layer Local Cache (`chb01`)** | **`COMPLETE_42_OF_42`** — **`168 / 168` `COMPLETE` shards**, **`504 / 504` binary `.npy` files** independently SHA-256 verified on disk (`23,008,466,570 B` = `23.0085 GB` / `21.4283 GiB`, `0` bad shards, `0` stale `.tmp`) | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | [artifacts/phase02/full_chb01_preprocessing_summary.json](../artifacts/phase02/full_chb01_preprocessing_summary.json), [artifacts/phase02/independent_verification_receipt.json](../artifacts/phase02/independent_verification_receipt.json) |
| **Automated Test Suite (`pytest tests -v`)** | **`40 / 40` PASSED** in `131.07 s` (`24` Phase 01 + `16` Phase 02 covering Tests 1–9, 12, 13 + 4-mode `TrainingCheckpointContract`) | `SYNTHETIC_TESTED`, `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | [artifacts/phase02/independent_verification_receipt.json](../artifacts/phase02/independent_verification_receipt.json) |
| **Crash Recovery (Live Subprocesses)** | **`4 / 4` PASSED** (hard `SIGKILL`/`TerminateProcess` mid-shard, `.npy` byte corruption, missing `.COMPLETE` marker, decoupled `lp_hz` invalidation preserving Layer 1) | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | [artifacts/phase02/crash_recovery_execution_log.json](../artifacts/phase02/crash_recovery_execution_log.json) |
| **Google Drive + Live Colab Tesla T4 GPU** | **`~666 MB` uploaded & read-back SHA-256 verified** (`19.32 MB/s` up / `9.42 MB/s` down); **Test 10 & Test 11 PASSED on live Tesla T4 (`CUDA 13.0`)**; VM cleanly shut down (**`0` active sessions**) | `REAL_DATA_TESTED`, `COLAB_GPU_EXECUTED` | [artifacts/phase02/drive_colab_execution_evidence.json](../artifacts/phase02/drive_colab_execution_evidence.json), [artifacts/phase02/colab_gpu_repro_smoke_evidence.json](../artifacts/phase02/colab_gpu_repro_smoke_evidence.json) |
| **Static AST, Citations & Link Hygiene** | **`0` errors / `0` warnings / `0` OS drive paths** (`src/` `23`, `scripts/` `8`, `colab/` `2`); **`35` unique DOIs, `0` placeholders**; **`0` local URI links** across top-level `docs/*.md` | `STATIC_VERIFIED`, `LOCAL_EXECUTED` | [artifacts/phase02/independent_verification_receipt.json](../artifacts/phase02/independent_verification_receipt.json), [docs/RESEARCH_REFERENCES.md](RESEARCH_REFERENCES.md) |
| **Phase 02 Exit Gate (Section 27)** | **`28 / 28` VERIFIED** (`READY_FOR_REVIEW`, awaiting sign-off to unlock Phase 03 5-fold training) | `STATIC_VERIFIED`, `REAL_DATA_TESTED`, `COLAB_GPU_EXECUTED` | [HANDOFF_PHASE02.md](../HANDOFF_PHASE02.md), [docs/PHASE02_REPORT.md](PHASE02_REPORT.md) |

---

## 2. Architecture & Code Implemented in Phase 02

Every module below is committed at `5dc4dcf6e747421f8d803fb79334cdc1bcfb4ca9`, uses portable relative/`EEG_DATASET_PATH` resolution (`0` hardcoded OS drives), and passes static leakage/AST checks (`0` errors):

1. **Deterministic Runtime & Pre-Startup Launcher (`src/repro/`):**
   - [src/repro/seed.py](../src/repro/seed.py): `SeedContext` with deterministic SHA-256-derived independent RNG substreams (`DATA_SPLIT`, `DATALOADER_ORDER`, `AUGMENTATION`, `MODEL_INIT`, `DROPOUT_TRAIN`, `TRAINING_STEP`, `EVAL_SUBSAMPLE`), stateless per-sample `(base_seed, epoch, sample_id)` augmentation seeding, strict separation of `split_seed` from `train_seed`, and explicit `PYTHONHASHSEED` pre-startup enforcement.
   - [src/repro/runtime.py](../src/repro/runtime.py): `configure_deterministic_runtime()` (cuBLAS `:4096:8`, `torch.use_deterministic_algorithms`, cuDNN determinism, BLAS thread caps, full software/hardware environment fingerprinting) and `ExecutionEvidenceRecord` schema.
   - [scripts/run_deterministic.py](../scripts/run_deterministic.py): Pre-startup wrapper setting `PYTHONHASHSEED` and `CUBLAS_WORKSPACE_CONFIG` *before* spawning Python (solving Python's inability to change SipHash after interpreter startup).
2. **4-Layer Sharded, Atomic, Decoupled-DAG Preprocessing (`src/preprocessing/`):**
   - [src/preprocessing/fingerprints.py](../src/preprocessing/fingerprints.py): Content-addressed `SHA-256` fingerprints decoupled by DAG node (`raw_fp`, `filter_fp`, `entropy_fp`, `model_ready_fp`, `label_fp`, `split_fp`) + `BranchProvenanceGuard` raising `BranchProvenanceError`/`BranchMixError` if Branch B touches Branch A caches.
   - [src/preprocessing/storage.py](../src/preprocessing/storage.py): Atomic staging writes (`*.tmp.<pid>.<nonce>` $\to$ `fsync` $\to$ `os.replace` $\to$ `.meta.json` with SHA-256 + units + dtype + provenance $\to$ `.COMPLETE` marker LAST), `SharedRawShard`, `FilteredShard`, `WindowFeatureShard`, `ModelReadyShard`, plus `verify_shard_integrity()` and `verify_dataset_integrity()`.
   - [src/preprocessing/dsp_parity.py](../src/preprocessing/dsp_parity.py): Bit-exact (`max_abs_err = 0.0`) modularized Branch A offline DSP matching `pipeline_3e_v17` verbatim (MNE `0.5–70 Hz` + `60 Hz` notch, 5-band `sosfiltfilt`, global z-score, `128 Hz` FIR-41 decimation).
   - [src/preprocessing/entropy.py](../src/preprocessing/entropy.py): Zero-silent-failure entropy engine (`CorruptSignalError` on `NaN`/`Inf`; `MATH_EDGE_CASE` status code on flat channels — never silently returning `0.0`), featuring custom Numba sorted-sweep Chebyshev `SE`, Numba `PE`, and batched FFT `SPE` (`4.05x–4.33x` faster than `antropy 0.2.3`).
   - [src/preprocessing/pipeline.py](../src/preprocessing/pipeline.py): Persistent `ProcessPoolExecutor` orchestrator with worker BLAS thread clamping (`OMP=OPENBLAS=MKL=1`), strict zero-`torch`/`tensorflow` worker isolation, stable `window_id` ordering, and full crash-resume.
   - [src/preprocessing/drive_sync.py](../src/preprocessing/drive_sync.py) & [scripts/sync_drive.py](../scripts/sync_drive.py): Google Drive v3 API (`drive.file` scope) non-interactive sync (`push`, `pull`, `verify`, `status`) with chunked resumable upload/download and SHA-256 verification on both sides.
3. **Phase 03 Training & Checkpoint Contracts (`src/training/`):**
   - [src/training/datasets.py](../src/training/datasets.py): RAM-bounded `MemmapWindowDataset` with LRU-capped `np.memmap(..., mode="r")` handle pool (`max_open_memmaps`), optional `HDF5WindowDataset` comparator, `BranchProvenanceGuard` enforcement, and zero full-array preload.
   - [src/training/checkpoints.py](../src/training/checkpoints.py): Formal 4-mode `TrainingCheckpointContract` (`EXACT_DETERMINISTIC_RESUME`, `WEIGHT_ONLY_RESUME`, `OPTIMIZER_STATE_RESUME`, `EVAL_ONLY_INFERENCE`) saving `model`, `optimizer`, `scheduler`, `scaler`, `epoch`, `global_step`, `sampler_state`, `rng_states` (Python/NumPy/CPU/CUDA), `config_fp`, `split_fp`, and `dataset_fp`.
4. **Configs, Lockfiles, Scripts & Executed Portable Notebook:**
   - [configs/phase02_default.yaml](../configs/phase02_default.yaml) (`SHA-256: 25ab34708e5c9f792108519501ccd1ac22ec40b1da8a9d122c4b79a8e382bef8`), [requirements-lock-windows-cpu.txt](../requirements-lock-windows-cpu.txt), [requirements-lock-colab-gpu.txt](../requirements-lock-colab-gpu.txt).
   - [scripts/benchmark_preprocessing.py](../scripts/benchmark_preprocessing.py), [scripts/run_preprocessing.py](../scripts/run_preprocessing.py), [colab/02_preprocessing.ipynb](../colab/02_preprocessing.ipynb) (`nbformat 4.5`, 6/6 executed cells, 0 errors, 0 OS drive strings).

---

## 3. Reconciled Design Decisions (`D1–D7`) & Independent Critical Pushback on ChatGPT's Prior Proposals

All Phase 01 design tensions (`D1–D7` & Section 5) were reconciled into identical [PROJECT_SPEC.md](../PROJECT_SPEC.md) and [docs/phase01/PROJECT_SPEC.md](phase01/PROJECT_SPEC.md) before writing Phase 02 code. Below we report **where empirical data confirmed ChatGPT's proposals — and where measured evidence required explicit pushback or refinement**:

| # | Topic / Prior Assumption | Verdict | Empirical Evidence & Engineering Pushback (`REAL_DATA_TESTED` / `COLAB_GPU_EXECUTED`) |
| :---: | :--- | :--- | :--- |
| **1** | **Precomputed Layer-4 `Xds` `.npy` `memmap` vs On-the-Fly Multiband / Chunked `HDF5`** | **Strong Pushback against On-the-Fly & HDF5** | Measuring end-to-end `B=64` PyTorch batch loading (`[64,5,22,1280]` = `34.38 MiB/batch`, 40 batches): pooled `.npy` `memmap` = **`44.07 ms/batch`** (`19.89 s/epoch`) vs chunked `HDF5` raw = **`1,521.50 ms`** (**`34.52x` slower**), `HDF5 gzip-4` = **`1,614.90 ms`** (**`36.64x` slower**), and on-the-fly `sosfiltfilt+128 Hz FIR` = **`1,347.09 ms`** (**`30.56x` slower**, `608.02 s/epoch`). Precomputing Layer-4 `Xds` saves **`~24.5 hours`** over 150 epochs while total 4-layer storage (`23.01 GB` = `21.43 GiB`) is still **<50%** of legacy `v17` (`48.82 GB`) AND preserves Layer-1 raw `256 Hz` (`3.29 GB`) for Branch B/C! |
| **2** | **Entropy Speed: Pure `antropy` vs Numba Sorted-Sweep** | **Refined (Massive Win)** | Pure `antropy 0.2.3` takes `318.85 ms/win` (~`2.58 h` single-core for `chb01`). Our Numba sorted-sweep Chebyshev `SE` + Numba `PE` + batched FFT `SPE` executes in **`78.80 ms/win`** (**`4.05x–4.33x` single-core speedup**) with **`SE max_abs_err = 0.0`**, **`PE max_abs_err = 0.0`**, and **`SPE max_abs_err = 1.19e-07`** (1-ULP `float32`), plus zero silent failures (`1,924,230 / 1,924,230` = `100%` `valid` on `chb01`). |
| **3** | **CPU Worker Scaling & Windows `spawn` Isolation (`P02-AUD-01`)** | **Refined + Independent Audit Catch** | Using all `8` physical cores (`i7-10870H`) **regresses** throughput (`3.74x`, `5.35 GiB` tree RSS) due to memory-bandwidth contention; **`6` workers is optimal (`3.92x`, `36.99 win/s`, `4.18 GiB` RSS)**, completing all 42 EDFs in **`18.45 min`** (`1,106.84 s`, `4.36 GiB` peak tree RSS). Critically, independent Stage 2 audit caught a top-level `import torch` at `scripts/benchmark_preprocessing.py:L31` (imported by `run_preprocessing.py`) that broke Windows `spawn` worker isolation in the initial benchmark JSON (`worker_isolation_verified: false`). Moving `import torch` lazily inside the storage benchmark fixed isolation (`torch_loaded=False`, `OMP/OPENBLAS/MKL="1"`) AND cut 2-worker Windows startup overhead by **`>52%`** (`29.59 s -> 14.14 s` author / `16.63 s` independent probe). |
| **4** | **Real-EEG `128 Hz` Aliasing & Linear Patch Projection Preservation** | **Critical Scientific Pushback** | Synthetic tests (`Phase 01`) understated real-EEG aliasing (`16.11%`). On **`660` real `chb01` ch-windows** ([sampling_rate_real_eeg_verification.json](../artifacts/phase02/sampling_rate_real_eeg_verification.json)), `128 Hz` FIR-41 loses **`22.55%`** of real `55–64 Hz` power (`34.01%` raw) and causes **`32.84%` (`-4.84 dB`) aliased-to-true contamination** in `58–64 Hz` (**>2x worse than synthetic**). Simultaneously, we **reject any claim that linear patch projection (`d=64`) is 100% lossless**: real `chb01` SVD bounds prove rank-64 projection retains at most **`95.78%` broadband** / **`95.00%` Gamma** variance — its true benefit is an **unaliased, task-adaptive subspace** rather than lossless reconstruction. |
| **5** | **Google Drive Integration (`colab drivemount` FUSE vs Drive v3 API)** | **Refined (Cleaner Architecture)** | Instead of interactive/flaky `colab drivemount` FUSE mounts, our `drive_sync.py` uses Google Drive v3 API directly with the existing `drive.file` OAuth2 scope (`30.0 TiB` quota / `32.153 TB` free) with **zero extra browser consent**, sustaining **`19.316 MB/s` upload** and **`9.419 MB/s` download** on a `404.94 MB` shard with 100% SHA-256 read-back parity. |
| **6** | **Scope of Single-Step CUDA Determinism (`Test 11`)** | **Explicit Honesty Guardrail** | Live Tesla T4 CUDA determinism (`6/6` tensors bit-exact `0.0` err across 2 independent subprocesses `PID 1031` vs `1155` + bit-exact `EXACT_DETERMINISTIC_RESUME` with active `Dropout(0.2)`) proves runtime/cuBLAS/RNG control for a single mini-batch step on identical hardware (`T4`, `CUDA 13.0`, `torch 2.14.1+cu130`). It does **NOT** guarantee identical multi-epoch convergence across different GPU generations (`T4` vs `L4`/`A100`) or full 5-fold runs; Phase 03 must still run multi-seed sweeps (`seeds=[42, 43, 44]`). |
| **7** | **Phase 01 Baseline Corrections Carried Forward (`D1–D7`)** | **Locked & Verified** | **`C = 22` canonical channels** (not `23`; `T8-P8-0 == T8-P8-1` bit-identical `0 LSB` across all 42 EDFs); **`A1` primary `5-fold` cross-file split** (`chb01_03`, `04`, `15+16`, `18+21`, `26`, `2,378` EW = `+496` recovered vs `A0` `7-fold` `1,882` EW); **`SPH = 60 s` retained in manifests but excluded from binary training loss** (`D2`); `post_ictal = 120 s` primary / `300 s` sensitivity (`D3`); PyTorch primary (`D1`); `PMC12344693` rejected as unverified/non-existent; `pipeline_3e_v17` `decimate` proven single-pass 41-tap `resample_poly` (not `filtfilt`), while `sosfiltfilt` + global z-score + `BiLSTM` create severe Branch A lookahead (`1,324.4 uV`). |

---

## 4. Verification Matrix: Reproducibility Tests 1–13 & Measured Benchmarks

### 4.1 Reproducibility Tests 1–13 (100% Pass — Local + Live Colab Tesla T4)

| Test | Verification Target | Evidence Tag | Status | Verified Receipt |
| :---: | :--- | :--- | :---: | :--- |
| **Test 1** | `PYTHONHASHSEED` pre-startup via 2 subprocesses (`scripts/run_deterministic.py`) | `LOCAL_EXECUTED`, `COLAB_GPU_EXECUTED` | **PASS** | Identical SipHash witness (`-6825300945575116459`) across 2 local runs **and** Colab Linux Py3.13; `--seed 99` differs; `strict_env=True` rejects unset env. |
| **Test 2** | Centralized RNG streams, `split_seed` isolation, fold independence, stateless augmentation | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` | **PASS** | `max_abs_err=0.0` across `num_workers=0` vs `2`; Fold 3 invariant to Folds 0–2 draws; `DATA_SPLIT` invariant to `train_seed`. |
| **Test 3** | Multiprocessing ordering (1w vs multi-w) by stable `window_id` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `max_abs_err=0.0` and identical `.npy` SHA-256 across `1, 2, 4, 6, 8` workers. |
| **Test 4** | DSP parity vs verbatim `pipeline_3e_v17` (full EDF, boundaries, real EEG) | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `max_abs_err=0.0` across MNE BP+Notch, 5-band `sosfiltfilt`, z-score, and `128 Hz` FIR-41. |
| **Test 5** | Entropy parity vs verbatim `antropy 0.2.3` + zero silent failure | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `SE=0.0`, `PE=0.0`, `SPE=1.19e-07`; `NaN`/`Inf` raises `CorruptSignalError`; flat channel tagged `MATH_EDGE_CASE`. |
| **Test 6** | Storage round-trip (`.npy` `memmap` & `HDF5`: shape, dtype, units, SHA-256) | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `0` mismatched elements + `504/504` binary `.npy` disk files independently SHA-256 verified (`81.41 s`). |
| **Test 7** | Decoupled DAG cache invalidation (`seed` vs `filter` vs `label` vs `code`) | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `split_seed=99` skips 100% of Layers 1–4; `lp_hz=65.0` keeps Layer 1 intact and rebuilds Layers 2–4 only. |
| **Test 8** | Interrupted preprocessing & real crash recovery | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `4 / 4` live subprocess kill/corrupt/marker-delete/invalidation scenarios passed (`crash_recovery_execution_log.json`). |
| **Test 9** | RAM-bounded memmap batch reading without full `X`/`Xds` preload | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` | **PASS** | Peak heap `< 55%` of total shard bytes with `max_open_memmaps=2` and `max_abs_err=0.0`. |
| **Test 10** | Colab data portability (real `chb01` artifacts pulled from Drive to fresh Colab) | `REAL_DATA_TESTED`, `COLAB_GPU_EXECUTED` | **PASS** | `503.87 MB` pulled from `gdrive://EEG_Research/`: 100% SHA-256 match, `max_abs_err=0.0`; 1-EDF build (`16.01 s`) & resume (`5.91 s`); Windows vs Colab entropy `SE=0.0`, `PE=0.0`, `SPE=1.19e-07`. |
| **Test 11** | Live Tesla T4 CUDA determinism (2 subprocesses + exact checkpoint resume) | `REAL_DATA_TESTED`, `COLAB_GPU_EXECUTED` | **PASS** | **6 / 6** tensors bit-exact (`0.0` err across `9,015,488` batch elems & `76,737` params, loss `0.6978804469`); `EXACT_DETERMINISTIC_RESUME` bit-exact (`0.0`) with active `Dropout(0.2)`. |
| **Test 12** | No accidental branch mixing (`BranchProvenanceGuard`) | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` | **PASS** | Branch B requesting causal features raises `BranchProvenanceError`/`BranchMixError` on Branch A cache; accepts Layer-1 raw. |
| **Test 13** | Generalizable data contract (synthetic `8ch/128Hz/3ev` & `19ch/512Hz/4ev`) | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` | **PASS** | Full synthetic pipeline (channel mapping $\to$ timeline $\to$ windows $\to$ splits $\to$ shards $\to$ PyTorch dataset) passes cleanly. |

### 4.2 Measured Local CPU, Storage, 42-EDF Build, Drive & Live Tesla T4 GPU Benchmarks

| Benchmark Dimension | Measured Result | Context / Details | Evidence JSON |
| :--- | :--- | :--- | :--- |
| **Entropy Kernel (`i7-10870H`, 1 core)** | **`78.80 ms/win`** (`4.05x–4.33x` vs `antropy` `318.85 ms/win`) | Numba sorted-sweep `SE` (`0.0` err) + Numba `PE` (`0.0` err) + batched FFT `SPE` (`1.19e-7` err) | [cpu_storage_benchmark.json](../artifacts/phase02/cpu_storage_benchmark.json) |
| **Persistent Worker Scaling (`1..8`w)** | **Optimal `6`w = `3.92x`** (`36.99 win/s`, `4.18 GiB` RSS) | `8`w regresses to `3.74x` (`5.35 GiB` RSS); bit-exact `0.0` across all counts | [cpu_storage_benchmark.json](../artifacts/phase02/cpu_storage_benchmark.json) |
| **Storage Batch Read (`B=64`, `34.38 MiB`)** | **`.npy` `memmap` `44.07 ms`** vs `HDF5` `1,521.50 ms` (`34.52x`) vs on-the-fly `1,347.09 ms` (`30.56x`) | Saves **`~24.5 h` / `150` epochs** (`19.89 s/epoch` vs `608.02 s/epoch`) | [cpu_storage_benchmark.json](../artifacts/phase02/cpu_storage_benchmark.json) |
| **Full 42-EDF `chb01` 4-Layer Build** | **`1,106.84 s` (`18.45 min`)**, `26.34 win/s`, **`4.36 GiB` peak tree RSS** | `168/168` shards (`23.0085 GB` / `21.4283 GiB`): L1 `3.29 GB`, L2 `3.29 GB`, L3 `10.24 MB`, L4 `16.42 GB`; `29,155` raw / `28,887` valid / `268` excluded / `84` SPH; `A1` `2,378` EW / `A0` `1,882` EW | [full_chb01_preprocessing_summary.json](../artifacts/phase02/full_chb01_preprocessing_summary.json) |
| **Google Drive Sync (`drive.file` v3)** | **`19.316 MB/s` upload**, **`9.419 MB/s` download** | Measured on `404.94 MB` shard (`~666 MB` total verified; `32.153 TB` free quota) | [drive_colab_execution_evidence.json](../artifacts/phase02/drive_colab_execution_evidence.json) |
| **Colab Tesla T4 Training Step (`B=64`)** | **Warm mean `11.59 ms/step`** (`H2D 8.29 ms`, `D2H 0.18 ms`) | `Tesla T4` (`CUDA 13.0`, `torch 2.14.1+cu130`), **`486.74 MiB` peak VRAM**, `1,963.50 MiB` host RSS | [colab_gpu_repro_smoke_evidence.json](../artifacts/phase02/colab_gpu_repro_smoke_evidence.json) |
| **Colab T4 `cuFFT` vs CPU 5-Band FFT** | **`4.27 ms` GPU kernel (`25.86x`)** vs `110.50 ms` CPU; **`47.52 ms` synced H2D+cuFFT+D2H (`2.33x`)** | `[64, 5, 22, 2560]` (`max_abs_err = 6.87e-05` expected float32 rounding); confirms host-transfer overhead dominates unless batch stays on GPU | [colab_gpu_repro_smoke_evidence.json](../artifacts/phase02/colab_gpu_repro_smoke_evidence.json) |

---

## 5. Open Items, Blockers & Decisions Required to Unlock Phase 03

### 5.1 Remaining Operational Item Before Full 5-Fold Colab GPU Training (`B01`)
- **Local vs Drive Cache Coverage:** All `42 / 42` `chb01` EDFs (`168 / 168` shards, `23.01 GB`) are completely built and SHA-256 verified **locally** on disk (`cache/`, git-ignored). On Google Drive (`gdrive://EEG_Research/`), Phase 02 intentionally uploaded and read-back verified the `~666 MB` portable smoke subset (`chb01_27` 4 layers + `chb01_03` L4 + manifests) to keep Phase 02 fast and within scope.
- **Estimated Mirror Time (`ESTIMATED` from measured `19.32 MB/s` upload):**
  - Training-minimum mirror (**Layers 3 + 4 = `16.43 GB`** + manifests): **`~14.2 min`** via `python scripts/sync_drive.py push --layers 3 4`.
  - Full research mirror (**Layers 1 + 3 + 4 = `19.72 GB`** + manifests, enabling Phase 03/04 Branch B/C `256 Hz` ablations on Colab without re-uploading raw EDFs): **`~17.0 min`** via `python scripts/sync_drive.py push --layers 1 3 4`.

### 5.2 Two Concrete Sign-Off Decisions for User & ChatGPT (`P03-Q1`, `P03-Q2`)
1. **`P03-Q1` (Drive Mirror Scope before Phase 03):** Approve running `scripts/sync_drive.py push --layers 1 3 4` (`~19.72 GB`, `~17 min`) so Colab Tesla T4 has both Branch A Layer-4 `Xds` **and** Layer-1 raw unfiltered `256 Hz` ready for `256 Hz` patch-embedding & Branch B causal ablations, OR upload training-only `--layers 3 4` (`~16.43 GB`, `~14 min`) first?
2. **`P03-Q2` (Phase 03 Training & Ablation Lock):** Confirm the exact Phase 03 execution ladder on `chb01`:
   - **Step 3.1 (Faithful PyTorch `3E v17` Baseline, Branch A):** Train on `A1` `5-fold` cross-file split (primary) + `A0` `7-fold` (comparability reference) with `SPH = 60 s` excluded from binary training loss (`D2`), `post_ictal = 120 s` (`D3`), `FP32` deterministic (`seeds=[42, 43, 44]`) first, then optional `AMP` numerical parity check, logging full event-level clinical metrics (`Event Sensitivity`, `FAR/h`, `TIW`, `Warning Time`, `AUC-ROC`, `AUC-PR`, `Snyder 2008` $p$-value, `Clopper-Pearson 95% CI`).
   - **Step 3.2 (Controlled Sampling-Rate / Front-End Ablation):** Compare `128 Hz` FIR-41 5-band `Xds` vs `256 Hz` unaliased front-end / learned patch projection from Layer-1 raw (`SHARED_RAW_UNFILTERED`), testing whether preserving `55–70 Hz` Gamma without the measured `32.84%` aliasing improves event-level `AUC-PR` and `FAR/h`.
   - **Step 3.3 (Branch B Strictly Causal Streaming Track):** Build strictly causal `sosfilt(..., zi=...)` + causal `z-score` + causal `TCN/GRU` + causal alarm state machine (resetting states across file boundaries & timestamp gaps, verified with `max_abs_diff == 0.0` future-perturbation invariance), then benchmark against Branch A.

---

## 6. Complete Relative Navigation Index (100% GitHub-Native Links)

### 6.1 Primary Reports & Specifications
- **Phase 02 Comprehensive Report (incl. 12-Topic Vietnamese Teaching Guide):** [docs/PHASE02_REPORT.md](PHASE02_REPORT.md)
- **Phase 01 Concise Executive Summary:** [docs/PHASE01_REPORT.md](PHASE01_REPORT.md)
- **Consolidated Verified Literature & Technical References (`35` DOIs, `0` placeholders):** [docs/RESEARCH_REFERENCES.md](RESEARCH_REFERENCES.md)
- **Reconciled Master Project Specification:** [PROJECT_SPEC.md](../PROJECT_SPEC.md) *(byte-identical to [docs/phase01/PROJECT_SPEC.md](phase01/PROJECT_SPEC.md))*
- **Data Contract (`v1.0.0`):** [docs/phase01/DATA_CONTRACT.md](phase01/DATA_CONTRACT.md)
- **Phase 02 Handoff & 28/28 Acceptance Checklist:** [HANDOFF_PHASE02.md](../HANDOFF_PHASE02.md)
- **Governance State & Boards:** [PROJECT_STATE.md](../PROJECT_STATE.md) | [TASK_BOARD.md](../TASK_BOARD.md) | [NEXT_STEPS.md](../NEXT_STEPS.md) | [PROGRESS_LOG.md](../PROGRESS_LOG.md)

### 6.2 Phase 02 Machine-Readable Evidence (`artifacts/phase02/`)
- [independent_verification_receipt.json](../artifacts/phase02/independent_verification_receipt.json) — Fresh independent verification by `lead-verifier` (`40/40` pytest, `504/504` `.npy` SHA-256, post-fix worker probe, AST, citations, Colab sessions)
- [full_chb01_preprocessing_summary.json](../artifacts/phase02/full_chb01_preprocessing_summary.json) — Complete `42 / 42` EDF 4-layer production build telemetry (`1,106.84 s`, `4.36 GiB` peak RSS, `23.01 GB`)
- [cache_artifact_index.json](../artifacts/phase02/cache_artifact_index.json) — Complete `168`-shard, `504`-file SHA-256 registry
- [cpu_storage_benchmark.json](../artifacts/phase02/cpu_storage_benchmark.json) — Entropy kernel speedup (`4.05x–4.33x`), worker scaling (`1..8`w), and storage read benchmarks (`34.52x` vs HDF5, `30.56x` vs on-the-fly)
- [crash_recovery_execution_log.json](../artifacts/phase02/crash_recovery_execution_log.json) — `4 / 4` live subprocess crash-recovery receipts
- [sampling_rate_real_eeg_verification.json](../artifacts/phase02/sampling_rate_real_eeg_verification.json) — Real `chb01` (`660` ch-windows) aliasing (`32.84%`), band-power retention, and rank-64 SVD bounds
- [drive_colab_execution_evidence.json](../artifacts/phase02/drive_colab_execution_evidence.json) — Drive v3 sync speeds (`19.32 MB/s` up / `9.42 MB/s` down) + Colab Test 10 portability & cross-OS parity
- [colab_gpu_repro_smoke_evidence.json](../artifacts/phase02/colab_gpu_repro_smoke_evidence.json) — Live Tesla T4 Test 11 (`6/6` bit-exact tensors, `EXACT_DETERMINISTIC_RESUME`, `11.59 ms/step`, `cuFFT` benchmark)

### 6.3 Source Code, Configs, Tests & Executed Notebooks
- **Configs & Lockfiles:** [configs/phase02_default.yaml](../configs/phase02_default.yaml) | [requirements-lock-windows-cpu.txt](../requirements-lock-windows-cpu.txt) | [requirements-lock-colab-gpu.txt](../requirements-lock-colab-gpu.txt)
- **Reproducibility (`src/repro/`):** [seed.py](../src/repro/seed.py) | [runtime.py](../src/repro/runtime.py) | [scripts/run_deterministic.py](../scripts/run_deterministic.py)
- **Preprocessing (`src/preprocessing/`):** [fingerprints.py](../src/preprocessing/fingerprints.py) | [storage.py](../src/preprocessing/storage.py) | [dsp_parity.py](../src/preprocessing/dsp_parity.py) | [entropy.py](../src/preprocessing/entropy.py) | [pipeline.py](../src/preprocessing/pipeline.py) | [drive_sync.py](../src/preprocessing/drive_sync.py)
- **Training Contracts (`src/training/`):** [datasets.py](../src/training/datasets.py) | [checkpoints.py](../src/training/checkpoints.py)
- **CLI Scripts (`scripts/`):** [run_preprocessing.py](../scripts/run_preprocessing.py) | [benchmark_preprocessing.py](../scripts/benchmark_preprocessing.py) | [sync_drive.py](../scripts/sync_drive.py) | [audit_dataset.py](../scripts/audit_dataset.py) | [validate_manifest.py](../scripts/validate_manifest.py) | [inspect_events.py](../scripts/inspect_events.py)
- **Executed Portable Notebooks (`colab/`):** [colab/01_dataset_audit.ipynb](../colab/01_dataset_audit.ipynb) | [colab/02_preprocessing.ipynb](../colab/02_preprocessing.ipynb)
- **Tests (`tests/`, `40/40` PASS):** [test_repro_seed_and_runtime.py](../tests/test_repro_seed_and_runtime.py) | [test_preprocessing_parity_and_recovery.py](../tests/test_preprocessing_parity_and_recovery.py) | [test_training_interfaces.py](../tests/test_training_interfaces.py) | [test_future_dependency.py](../tests/test_future_dependency.py) | [test_annotations.py](../tests/test_annotations.py) | [test_timeline.py](../tests/test_timeline.py) | [test_channel_mapping.py](../tests/test_channel_mapping.py) | [test_label_boundaries.py](../tests/test_label_boundaries.py) | [test_split_integrity.py](../tests/test_split_integrity.py)
- **Phase 01 Detailed Audits (`docs/phase01/`):** [SOURCE_AUDIT.md](phase01/SOURCE_AUDIT.md) | [LABELING_AND_SPLIT_AUDIT.md](phase01/LABELING_AND_SPLIT_AUDIT.md) | [BRANCH_B_CAUSAL_REQUIREMENTS.md](phase01/BRANCH_B_CAUSAL_REQUIREMENTS.md) | [SAMPLING_RATE_RESEARCH.md](phase01/SAMPLING_RATE_RESEARCH.md) | [THEORY_AND_EXPLANATION.md](phase01/THEORY_AND_EXPLANATION.md) | [DATASET_INTEGRITY_REPORT.md](phase01/DATASET_INTEGRITY_REPORT.md) | [CHB01_SEIZURE_COVERAGE.md](phase01/CHB01_SEIZURE_COVERAGE.md) | [CPU_GPU_RESOURCE_AUDIT.md](phase01/CPU_GPU_RESOURCE_AUDIT.md) | [TEST_RESULTS.md](phase01/TEST_RESULTS.md) | [REVIEW_FOR_CHATGPT.md](phase01/REVIEW_FOR_CHATGPT.md)
