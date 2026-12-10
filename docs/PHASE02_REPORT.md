# PHASE02_REPORT.md — Reproducible Preprocessing, 4-Layer Sharded Storage & Colab GPU Verification

> **Phase:** Phase 02 / 06 (including Phase 02.1 Hardening & Full Drive Mirror) — Reproducible Preprocessing, Storage & Colab Infrastructure  
> **Branch:** `research/chb01` (merged into `main` on fork `phamhungcrab/Predict-seizure`) | **Scope:** Full `CHB-MIT / chb01` (`42 / 42` EDFs, `7` seizures, `29,155` raw / `28,887` valid windows)  
> **Primary Framework:** PyTorch (single official GPU-reproducible architecture; `pipeline_3e_v17` untouched at SHA `2f12a62c40518fa9da7c7af423e68a71f1c0493a`)  
> **Evidence States (Section 20):** `STATIC_VERIFIED` · `SYNTHETIC_TESTED` · `REAL_DATA_TESTED` · `LOCAL_EXECUTED` · `COLAB_CPU_EXECUTED` · `COLAB_GPU_EXECUTED` · `ESTIMATED` · `HYPOTHESIS` · `NOT_RUN` · `FAILED` · `BLOCKED`  
> **Clinical Research Boundary:** Strictly retrospective biomedical EEG research infrastructure — NOT a certified medical diagnostic or clinical warning device.

---

## Table of Contents

1. [Problem Analysis](#1-problem-analysis)
2. [Research and References](#2-research-and-references)
3. [Architecture](#3-architecture)
4. [Implementation](#4-implementation)
5. [Performance Measurements](#5-performance-measurements)
6. [Numerical Validation](#6-numerical-validation)
7. [Reproducibility (Tests 1–13)](#7-reproducibility-tests-113)
8. [Full 42-EDF Preprocessing Results](#8-full-42-edf-preprocessing-results)
9. [Google Drive & Live Colab GPU Execution](#9-google-drive--live-colab-gpu-execution)
10. [Failure Recovery & Selective Cache Invalidation](#10-failure-recovery--selective-cache-invalidation)
11. [Limitations & Open Scientific Caveats](#11-limitations--open-scientific-caveats)
12. [Phase 03 Handoff Summary](#12-phase-03-handoff-summary)
13. [Phần Giáo Trình Tiếng Việt — 12 Chủ Đề Kỹ Thuật Cốt Lõi (Cấu Trúc 7 Bước)](#13-phần-giáo-trình-tiếng-việt--12-chủ-đề-kỹ-thuật-cốt-lõi-cấu-trúc-7-bước)

---

## 1. Problem Analysis

Phase 01's forensic audit ([docs/phase01/SOURCE_AUDIT.md](phase01/SOURCE_AUDIT.md), [docs/PHASE01_REPORT.md](PHASE01_REPORT.md)) identified five structural engineering bottlenecks blocking Phase 03–06 modeling on full 42-EDF `chb01` (`145,988.0 s` = `40.55 h`, `29,155` raw / `28,887` valid windows):

1. **Broken Determinism & Mid-Process Hash Seeding (`STATIC_VERIFIED`):** `pipeline_3e_v17:L9` set `os.environ["PYTHONHASHSEED"] = "0"` *inside* the running process (a no-op for active Python hash randomization), omitted `random.seed`, scattered hardcoded seeds across folds, and forced global single-thread execution (`OMP/OPENBLAS/MKL=1`, TF `intra_op=1, inter_op=1`).
2. **Entropy Bottleneck & Silent Failure Masking (`REAL_DATA_TESTED`):** `antropy.sample_entropy` ($O(N^2)$, `N = 2560`) consumed `318.85 ms/window` (`~2.58 hours` single-threaded for 42 EDFs), `ProcessPoolExecutor` respawned 42 times with top-level `import tensorflow`, and bare `except Exception: pass` (`L378–383`) silently replaced calculation failures with `0.0`.
3. **48.8 GB Monolithic HDF5 & `34.5x` Random-Read Stall (`REAL_DATA_TESTED`):** Storing uncompressed `X` (`32.54 GB`) + `Xds` (`16.27 GB`) inside one HDF5 file with `chunks=True` (`(64, 1, 2, 320)`) caused `8.90x–34.5x` random batch read amplification, zero crash-resume granularity (`os.remove` wipes 48.8 GB on crash), and `15.25 GiB` System RAM OOM crashes on Colab (`11.71 GiB` available RAM).
4. **Spec Contradiction & Branch Mixing Risk (`STATIC_VERIFIED`):** Phase 01's initial `PROJECT_SPEC.md` prohibited full-EDF filtering everywhere, conflicting with the scientific requirement to preserve `pipeline_3e_v17` Module 3 verbatim as Branch A's **`OFFLINE_NON_CAUSAL_REFERENCE`** baseline while keeping Branch B strictly isolated on an unfiltered Layer-1 `256 Hz` raw store.
5. **Untested Cloud Durability & CUDA Reproducibility (`COLAB_GPU_EXECUTED`):** Before Phase 02, neither durable Google Drive checksum sync nor live Colab Tesla T4 PyTorch CUDA determinism had been executed on real `chb01` EEG tensors.

---

## 2. Research and References

All Phase 02 engineering decisions are grounded in official documentation and peer-reviewed foundations compiled in [docs/RESEARCH_REFERENCES.md](RESEARCH_REFERENCES.md) (`35` verified DOIs, `0` placeholders, `0` local file-URI links):

- **Reproducibility & RNG Streams:** PyTorch Randomness Notes (`torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `allow_tf32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), NumPy `SeedSequence` independent parallel streams, and Python CLI `PYTHONHASHSEED` pre-startup initialization.
- **Exact Entropy Mathematics (`antropy==0.2.3` source inspection):** Verified Richman & Moorman (2000) (`DOI: 10.1152/ajpheart.2000.278.6.H2039`, `r = 0.2 * std(ddof=0)` strict `< r` Chebyshev metric), Bandt & Pompe (2002) (`DOI: 10.1103/PhysRevLett.88.174102`, stable `<=` tie-breaking, `/ log2(6)`), and Inouye et al. (1991) (`DOI: 10.1016/0013-4694(91)90138-T`, FFT periodogram including DC `f=0`, `/ log2(1281)`).
- **Real-EEG Sampling-Rate & Linear Rank Audit ([artifacts/phase02/sampling_rate_real_eeg_verification.json](../artifacts/phase02/sampling_rate_real_eeg_verification.json), `REAL_DATA_TESTED`):** Across 6 signal classes including `660` real `chb01` channel-windows (`chb01_01/03/21.edf`), `128 Hz` FIR-41 decimation loses **`22.55%`** of real `v17`-filtered sub-Nyquist `55–64 Hz` power (`34.01%` on raw EEG) and produces a **`32.84%` (`-4.84 dB`) aliased-to-true contamination ratio** inside `58–64 Hz` (over `2x` worse than the synthetic white-noise estimate `16.11%`). SVD rank analysis on `2,400` real `chb01` patches also proved linear patch projection (`P=32, C=22 -> d=64`) is strictly lossy (`95.78%` broadband / `95.00%` Gamma variance upper bound) — its real advantage over `128 Hz` decimation is learning a task-relevant subspace across unaliased `0–128 Hz`, not lossless preservation.
- **Decision D5 Calibration Scope (`STATIC_VERIFIED`):** Verified via Angelopoulos et al. (2025) (`DOI: 10.1214/24-aoas1998`) that Hoeffding–Bentkus assumes `i.i.d.`/exchangeable losses and substituting an estimated $\hat{n}_{\text{eff}}$ alone does **not** guarantee formal finite-sample validity under temporal dependence (keeping APT and LTT distinct in Phase 04).

---

## 3. Architecture

Phase 02 implements a **single official GPU-reproducible PyTorch architecture** ([PROJECT_SPEC.md](../PROJECT_SPEC.md), [configs/phase02_default.yaml](../configs/phase02_default.yaml)) backed by a **4-layer per-record `.npy` memory-mapped shard hierarchy** (`cache/`, git-ignored) and **6 orthogonal DAG SHA-256 fingerprints**:

```mermaid
flowchart LR
    L0["Layer 0: 42 Raw EDFs\n1.72 GB (1.60 GiB)\nSHA-256 Verified"] --> L1["Layer 1: shared_raw/chb01\nSHARED_RAW_UNFILTERED\n256 Hz 22-ch uV f32 | 3.29 GB"]
    L1 -->|"Branch B (Phase 06)\nCausal Streaming"| BB["Branch B Consumer\nBranchProvenanceGuard\nRejects Branch A Caches"]
    L1 -->|"Branch A Reference\nMNE 0.5-70Hz + [50,60]Hz"| L2["Layer 2: A_offline_original_filter\nOFFLINE_NON_CAUSAL_REFERENCE\n256 Hz 22-ch f32 | 3.29 GB"]
    L2 --> L3["Layer 3: window_features\nRaw SE/SPE/PE + Energy + Masks\n29,155 win | 10.24 MB"]
    L2 --> L4["Layer 4: model_ready (xds_128hz)\n(N_win, 5, 22, 1280) f32\n16.42 GB | 44.1 ms/batch"]
    L3 --> PT["PyTorch EEGWindowDataset\n+ fit_train RobustEntropyNormalizer\n+ 4-Mode Checkpoint Contract"]
    L4 --> PT
    L1 -.->|"256 Hz Interface\n(Phase 05)"| PT
```

### Reconciled Design Decisions (D1–D7 & Phase 02.1 Config Alignment)
- **Branch A Reference Preservation:** Verbatim `pipeline_3e_v17` Module 3 (`MNE` `0.5–70 Hz` + dual **`[50.0, 60.0] Hz`** zero-phase notch, window-local 5-band `sosfiltfilt`, per-window z-score, `128 Hz` FIR decimation) is preserved in Layers 2–4 and stamped **`OFFLINE_NON_CAUSAL_REFERENCE`** (never claimed leakage-free real-time). *(Note: `60 Hz`-only notch was solely a Phase 01 timing/spectrum diagnostic and is scheduled for Branch B Phase 06 US/CHB-MIT causal filtering — never applied to the Branch A reference cache.)*
- **Branch B Isolation:** Inherits Layer 1 (`SHARED_RAW_UNFILTERED`, unfiltered 22-ch `uV` `256 Hz` `float32`); `BranchProvenanceGuard` raises `BranchProvenanceError` / `BranchMixError` if Branch B ever attempts to open a Branch A cache (`Test 12`).
- **D1–D7 & `configs/phase02_default.yaml` (`v2.1.0`) Compliance:**
  - **D1 (`A1` 5-Fold Leave-One-Cluster-Out Primary):** Verified directly from [artifacts/phase01/chb01_split_manifest_A1.json](../artifacts/phase01/chb01_split_manifest_A1.json) (`split_seed = 42`, `7` seizures merged into `5` independent cross-file event clusters so every seizure is evaluated once in `outer_test`; `A0` metadata retained; file disjointness alone does NOT claim statistical independence):
    * **Fold 0 (`chb01_A1_grp_01`):** `outer_test` = `{evt_01, evt_02}` (`9` recs incl. `chb01_03, 04`; `5,806` valid win, `694` EW, `24` SPH) | `calibration` = `grp_02` `{evt_03, evt_04}` (`9` recs incl. `chb01_14, 15, 16`) | `inner_validation` = `grp_04` `{evt_06}` (`5` recs incl. `chb01_20, 21`) | `fit_train` = `grp_03 + grp_05` `{evt_05, evt_07}` (`19` recs).
    * **Fold 1 (`chb01_A1_grp_02`):** `outer_test` = `{evt_03, evt_04}` (`10` recs incl. `chb01_14, 15, 16`; `7,120` valid win, `692` EW, `24` SPH) | `calibration` = `grp_03` `{evt_05}` (`8` recs incl. `chb01_17, 18`) | `inner_validation` = `grp_01` `{evt_01, evt_02}` (`5` recs incl. `chb01_03, 04`) | `fit_train` = `grp_04 + grp_05` `{evt_06, evt_07}` (`19` recs).
    * **Fold 2 (`chb01_A1_grp_03`):** `outer_test` = `{evt_05}` (`8` recs incl. `chb01_17, 18`; `5,709` valid win, `346` EW, `12` SPH) | `calibration` = `grp_04` `{evt_06}` (`9` recs incl. `chb01_20, 21`) | `inner_validation` = `grp_05` `{evt_07}` (`4` recs incl. `chb01_26`) | `fit_train` = `grp_01 + grp_02` `{evt_01..04}` (`21` recs).
    * **Fold 3 (`chb01_A1_grp_04`):** `outer_test` = `{evt_06}` (`8` recs incl. `chb01_20, 21`; `5,520` valid win, `298` EW, `12` SPH) | `calibration` = `grp_05` `{evt_07}` (`8` recs incl. `chb01_26`) | `inner_validation` = `grp_03` `{evt_05}` (`5` recs incl. `chb01_17, 18`) | `fit_train` = `grp_01 + grp_02` `{evt_01..04}` (`21` recs).
    * **Fold 4 (`chb01_A1_grp_05`):** `outer_test` = `{evt_07}` (`7` recs incl. `chb01_26`; `4,732` valid win, `348` EW, `12` SPH) | `calibration` = `grp_01` `{evt_01, evt_02}` (`8` recs incl. `chb01_03, 04`) | `inner_validation` = `grp_04` `{evt_06}` (`5` recs incl. `chb01_20, 21`) | `fit_train` = `grp_02 + grp_03` `{evt_03..05}` (`22` recs).
  - **D2–D7:** **PyTorch** single primary DL framework (`D2`); canonical Layer-3 & manifests preserve all **`84` `sph` windows** (`label_class="sph"` + continuous urgency countdown `label`) while `EEGWindowDataset` supports configurable `exclude | plateau | countdown` training supervision for Phase 05 ablations (`D3`); `post_ictal_s = 120 s` reference (`300 s` Phase 05 ablation, `D4`); APT & LTT kept distinct (`D5`); clinical targets unchanged (`D6`); Phase 02 limited to infrastructure + GPU smoke test (`D7`); default `preprocessing_workers = 6` with automatic `min(6, os.cpu_count())` clamping on 2-vCPU Colab (`compute.auto_clamp_workers_to_cpu_count: true`).

---

## 4. Implementation

| Subsystem | Files Implemented | Key Verified Capabilities | Static Audit (`eeg_ai_audit`) |
| :--- | :--- | :--- | :---: |
| **Centralized Seed & Deterministic Runtime** (`P02.01–02`) | [src/repro/seed.py](../src/repro/seed.py), [src/repro/runtime.py](../src/repro/runtime.py), [scripts/run_deterministic.py](../scripts/run_deterministic.py) | `BLAKE2b-128` $\to$ `4 x uint32` words $\to$ `np.random.SeedSequence` independent streams (`split_seed` decoupled from `train_seed`, fold-independent, worker-count-invariant stateless augmentation); stdlib pre-launch wrapper setting `PYTHONHASHSEED` & `CUBLAS_WORKSPACE_CONFIG=:4096:8` before Python startup; strict PyTorch determinism without choking CPU threads. | `0` err / `0` warn |
| **DAG Fingerprints & 4-Layer Sharded Store** (`P02.05, 09, 10`) | [src/preprocessing/fingerprints.py](../src/preprocessing/fingerprints.py), [src/preprocessing/storage.py](../src/preprocessing/storage.py) | 6 decoupled SHA-256 keys (Git SHA provenance-only); `.npy` `memmap` + chunked HDF5 benchmark helpers; atomic `.tmp.<pid>` $\to$ `fsync` $\to$ read-back verify $\to$ SHA-256 $\to$ `os.replace` $\to$ manifest commit; `PENDING`/`RUNNING`/`COMPLETE`/`FAILED`/`INVALID` state machine. | `0` err / `0` warn |
| **Reference DSP, Fast Entropy & Persistent Pool** (`P02.03, 04, 07, 08`, `P02.1-T4`) | [src/preprocessing/dsp_parity.py](../src/preprocessing/dsp_parity.py), [src/preprocessing/entropy.py](../src/preprocessing/entropy.py), [src/preprocessing/pipeline.py](../src/preprocessing/pipeline.py) | Verbatim `v17` parity harness with codified 4-tier `EquivalenceClass` taxonomy & real-EDF-to-production-cache verification; Numba sorted-sweep Chebyshev `sample_entropy` + Numba `perm_entropy` + batched FFT `spectral_entropy` (`4.05x–4.33x` faster, `SE=0.0` / `PE=0.0` on identical inputs); zero silent `except: pass` (`VALID`, `VALID_ZERO`, `MATH_EDGE_CASE`, `CORRUPT_INPUT`, `UNEXPECTED_ERROR`); reusable Windows-`spawn`-safe `PersistentPreprocessingPool`. | `0` err / `0` warn |
| **PyTorch Datasets, Provenance Guard & Hardened `v2.0.0` Checkpoints** (`P02.17`, `P02.1-T5`) | [src/training/datasets.py](../src/training/datasets.py), [src/training/checkpoints.py](../src/training/checkpoints.py) | RAM-bounded LRU `EEGWindowDataset` (`max_open_memmaps`), streaming iterator, `fit_train`-only `RobustEntropyNormalizer` (`LK-02`, zero-IQR clamp), `BranchProvenanceGuard`, and hardened `v2.0.0` `TrainingCheckpointContract` (atomic `.sha256.json` pre-load verification + `weights_only=True`, mandatory `dataset_fingerprint`/`split_fingerprint`/`config_fingerprint`/`fold_id` verification, strict `EXACT_DETERMINISTIC_RESUME` completeness & cross-device CPU$\leftrightarrow$CUDA rejection, structural anti-mixing guard forbidding `best_model_state` + `optimizer`). | `0` err / `0` warn |
| **Production CLIs, Drive Sync, Colab Runner & Committed T4 Drivers** (`P02.11–14`, `P02.1-T1,2,3,7`) | [scripts/benchmark_preprocessing.py](../scripts/benchmark_preprocessing.py), [scripts/run_preprocessing.py](../scripts/run_preprocessing.py), [src/preprocessing/drive_sync.py](../src/preprocessing/drive_sync.py), [scripts/sync_drive.py](../scripts/sync_drive.py), [src/preprocessing/colab_runner.py](../src/preprocessing/colab_runner.py), [scripts/colab_t4_portability_and_suite.py](../scripts/colab_t4_portability_and_suite.py), [scripts/colab_t4_repro_worker.py](../scripts/colab_t4_repro_worker.py), [colab/02_preprocessing.ipynb](../colab/02_preprocessing.ipynb) | Multi-worker & storage benchmark CLI; full 42-EDF production builder + 4-scenario crash-recovery suite; 6-thread parallel Google Drive v3 (`drive.file`) full mirror + `--audit-remote-mirror`; testable `colab_runner.py` (`phamhungcrab/Predict-seizure.git`, commit-SHA pinning, default `RESUME=True` + `FORCE_REBUILD=False`, strict `PASS`/`PARTIAL`/`FAILED` verdict); committed reproducible Colab T4 driver scripts; executed `nbformat 4.5` notebook (`0` OS drive paths). | `0` err / `0` warn (`src/` `24`, `scripts/` `10`, `colab/` `2`) |

---

## 5. Performance Measurements

All benchmarks executed live on real `chb01` EDF recordings (`chb01_01.edf` + `chb01_03.edf` = `1,438` windows, `2.0 h`, `REAL_DATA_TESTED`, `LOCAL_EXECUTED`; [artifacts/phase02/cpu_storage_benchmark.json](../artifacts/phase02/cpu_storage_benchmark.json)).

### 5.1 Single-Core Entropy Engine Optimization (`16` real `chb01` windows, `22 ch x 2560 samples`)
- Verbatim `antropy 0.2.3`: **`318.85 ms/window`**
- Phase 02 Numba sorted-sweep `SE` + Numba `PE` + batched FFT `SPE`: **`78.80 ms/window`** (**`4.05x` speedup**, `5.04 s` one-time JIT warm-up).

### 5.2 Persistent Multi-Worker Scaling (`i7-10870H`, 8 physical / 16 logical cores, `31.84 GiB` RAM)

| Workers | Pool Startup + JIT (s) | Entropy `1,438` win (s) | Multiband `1,438` win (s) | Combined Compute (s) | Speedup vs 1w | Throughput (`win/s`) | Process-Tree Peak RSS (`MiB` / `GiB`) | Bit-Exact vs 1w? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `0.00` | `103.11` | `49.28` | `152.38` | `1.00x` | `9.44` | `701.7` (`0.69 GiB`) | Reference |
| `2` | `29.59` | `61.84` | `26.92` | `88.76` | `1.72x` | `16.20` | `1,812.2` (`1.77 GiB`) | **`True` (`0.0`)** |
| `4` | `36.61` | `33.41` | `17.20` | `50.60` | `3.01x` | `28.42` | `3,029.6` (`2.96 GiB`) | **`True` (`0.0`)** |
| **`6` (Optimal)** | **`35.14`** | **`24.14`** | **`14.73`** | **`38.88`** | **`3.92x`** | **`36.99`** | **`4,283.6` (`4.18 GiB`)** | **`True` (`0.0`)** |
| `8` | `58.70` | `25.49` | `15.22` | `40.71` | `3.74x` | `35.33` | `5,482.9` (`5.35 GiB`) | **`True` (`0.0`)** |

*Empirical Finding & Audit Catch (`LOCAL_EXECUTED`):* `6` workers achieves the optimal point on 8 physical cores (`3.92x`, saturating memory bandwidth at `8` workers where speedup regresses to `3.74x`). During independent Stage 2 verification, `lead-verifier` caught that `scripts/benchmark_preprocessing.py:L31` originally had a top-level `import torch`, which caused Windows `spawn` workers to import `torch` during that benchmark run (`worker_isolation_verified: false` in the initial benchmark JSON). Moving `import torch` lazily inside the storage-benchmark function immediately fixed worker isolation (`torch_loaded=False`, `tensorflow_loaded=False`, `OMP/OPENBLAS/MKL="1"` verified live in `scripts/run_preprocessing.py --workers 2 --probe-workers`) and also cut 2-worker Windows spawn+JIT startup overhead by **`>52%`** (`29.59 s -> 14.14 s` in author re-probe; `16.63 s` in independent `lead-verifier` fresh probe).

### 5.3 End-to-End PyTorch `B=64` Batch Materialization (`[64, 5, 22, 1280]` = `34.38 MiB/batch`, `40` batches)

| Storage / Compute Strategy | Random `ms / batch` | Sequential `ms / batch` | Speedup vs Pooled `.npy` | Projected 42-EDF Epoch Load Time | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pooled `.npy` `memmap` (Layer-4 `Xds`)** | **`44.07 ms`** | **`41.71 ms`** | **`1.00x` (WINNER)** | **`19.89 s / epoch`** | **Adopted primary training store** |
| Reopen-per-batch `.npy` `memmap` | `57.64 ms` | — | `1.31x` slower | `26.02 s / epoch` | Avoid per-batch handle reopen |
| Chunked `HDF5` (`chunk_rows=1`, raw) | **`1,521.50 ms`** | `76.44 ms` | **`34.52x` slower** | `686.74 s / epoch` | **Rejected for random training** |
| Chunked `HDF5` (`chunk_rows=1`, `gzip-4`) | **`1,614.90 ms`** | — | **`36.64x` slower** | `728.90 s / epoch` | **Rejected** |
| On-the-fly `sosfiltfilt + 128 Hz FIR` (from Layer-2) | **`1,347.09 ms`** | — | **`30.56x` slower** | `608.02 s / epoch` | **Precomputing Layer-4 `Xds` saves `24.5 h` / `150` epochs!** |

---

## 6. Numerical Validation & 4-Tier Equivalence Taxonomy

All numerical comparisons use pre-declared tolerances (never relaxed after a failure) and are classified strictly under the 4-tier `EquivalenceClass` taxonomy codified in [src/preprocessing/dsp_parity.py](../src/preprocessing/dsp_parity.py):
1. **`EXACT_EQUALITY`:** Bit-for-bit identical (`max_abs_err == 0.0`, `np.array_equal == True`).
2. **`NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE`:** Identical mathematical DSP pipeline with bounded IEEE-754 floating-point quantization difference (e.g., Layer-1 `float32` $\mu\text{V}$ storage prior to `float64` MNE filtering vs verbatim `pipeline_3e_v17` `float64` Volts-before-filter). **Never described as bit-exact.**
3. **`METHODOLOGICAL_EQUIVALENCE`:** Equivalent mathematical definition via distinct algorithm/backend (e.g., Numba sorted-sweep Chebyshev SampEn vs nested-loop `antropy`; batched `rfft` vs per-channel `periodogram`).
4. **`SCIENTIFIC_CHANGE`:** Intentional DSP or labeling modification (e.g., Branch B Phase 06 causal filtering, single `60 Hz` notch, `post_ictal = 300 s`).

**Physical Sensor Justification (`REAL_DATA_TESTED` — [artifacts/phase02/dsp_production_cache_parity.json](../artifacts/phase02/dsp_production_cache_parity.json)):** Binary EDF headers confirm CHB-MIT `chb01` uses a 12-bit signed ADC (`-2048..2047` over `[-800, +800] uV`), giving **`1 ADC LSB = 0.390720 uV`**. IEEE-754 `float32` half-ULP at `800 uV` full scale is `4.768e-5 uV` (**`8,194×` finer than 1 ADC LSB**).

### 6.1 End-to-End Real-EDF (`v17` `float64`-First) vs Actual Production `cache/` Audit (`4` EDFs = `2,876` Windows / `404,940,800` Layer-4 Elements)

| Validation Pair | Equivalence Class | Evidence State | `exact_equality` | Worst `max_abs_err` | Worst `p99_abs_err` | Worst `rmse` | Worst `min_r` | Physical / Technical Explanation |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Layer-1 `f32` Cast vs Cached `shared_raw`** (`4` EDFs) | `EXACT_EQUALITY` | `REAL_DATA_TESTED` | **`True`** | **`0.0`** | `0.0` | `0.0` | `1.0` | Bit-exact storage of `float32` uV |
| **Cached Layer-2 $\to$ Cached Layer-4 `Xds`** (`4` EDFs) | `EXACT_EQUALITY` | `REAL_DATA_TESTED` | **`True`** | **`0.0`** | `0.0` | `0.0` | `1.0` | Bit-exact deterministic transform on identical Layer-2 input |
| **Numba `SE` & `PE` vs `antropy 0.2.3` on Cached L2** (`4` EDFs) | `EXACT_EQUALITY` | `REAL_DATA_TESTED` | **`True`** | **`0.0`** | `0.0` | `0.0` | `1.0` | Bit-exact sorted-sweep `SE` & stable-tie `PE` on identical L2 |
| **Batched FFT `SPE` vs `antropy 0.2.3` on Cached L2** (`4` EDFs) | `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE` | `REAL_DATA_TESTED` | `False` | `1.79e-07` | `1.19e-07` | `4.85e-08` | `1.0` | 1-ULP `float32` rounding from batched `rfft` |
| **Layer-1 `raw f64` vs Cache `f32`** (`4` EDFs) | `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE` | `REAL_DATA_TESTED` | `False` | `6.08e-05 uV` | `3.59e-06 uV` | `1.26e-06 uV` | `1.0` | `0.00016 ×` 1 ADC LSB (`float32` quantization) |
| **Layer-2 Filtered Cache vs `v17` `f64`-First** (`4` EDFs) | `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE` | `REAL_DATA_TESTED` | `False` | `1.22e-04 uV` | `7.63e-06 uV` | `1.91e-06 uV` | `0.9999999999999984` | `0.00031 ×` 1 ADC LSB (worst on `chb01_21`; `6.10e-5 uV` on `01/03/15`) |
| **Layer-3 `SE / SPE / PE` vs `v17` `f64`-First** (`2,876` win) | `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE` | `REAL_DATA_TESTED` | `False` | `SE 5.29e-5` / `SPE 2.38e-7` / `PE 1.01e-3` | `SE 6.08e-6` / **`PE 0.0`** | `SE 1.46e-6` / `PE 1.49e-5` | `0.999999999856` | `PE` single quantized `a<=b` tie flip in `chb01_15` (`>99%` exact zero) |
| **Layer-4 `Xds` (`128 Hz` z-scored) vs `v17` `f64`-First** (`404.94M` elems) | `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE` | `REAL_DATA_TESTED` | `False` | **`2.15e-05`** | **`1.19e-06`** | **`2.81e-07`** | **`0.999999999997`** | `0` mismatches across `all`, `boundary`, `high-amp` (`top 5%`), & `preictal` strata (`chb01_01/03/15/21`) |
| **1-Worker vs 2/4/6/8-Worker & `.npy` vs `HDF5`** | `EXACT_EQUALITY` | `REAL_DATA_TESTED` | **`True`** | **`0.0`** | `0.0` | `0.0` | `1.0` | Identical `.npy` SHA-256 regardless of worker count or container |
| **Windows Py3.12 vs Colab Linux Py3.13 `SE/PE/SPE`** | `EXACT_EQUALITY` (`SE/PE`) / `TOLERANCE` (`SPE`) | `COLAB_GPU_EXECUTED` | `True` / `False` | `SE/PE 0.0`, `SPE 1.19e-7` | — | `8.72e-09` | `1.0` | Cross-OS parity (`scipy 1.18.1` vs `1.16.3`) |
| **Colab Tesla T4 2-Run CUDA Smoke (`Test 11`, 6 tensors)** | `EXACT_EQUALITY` | `COLAB_GPU_EXECUTED` | **`True`** | **`0.0`** | `0.0` | `0.0` | `1.0` | Bit-exact weights, batch, logits, loss (`0.6978804469`), grads & post-step |
| **Colab T4 `cuFFT` vs CPU 5-Band FFT (`[64,5,22,2560]`)** | `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE` | `COLAB_GPU_EXECUTED` | `False` | `6.87e-05` | — | `3.83e-06` | — | Expected `cuFFT` vs CPU `PocketFFT` float32 accumulation rounding (`0` mismatches at `1e-3`) |

---

## 7. Reproducibility (Tests 1–13 & Phase 02.1 Regression Suite)

Independent fresh-process execution of `pytest tests -v` (**`49 / 49` passed in `161.74 s`**, covering `24` Phase 01 tests + `16` Phase 02 tests + **`9` Phase 02.1 regression tests** for hardened checkpoints, live production-cache Layer-4 DSP parity, and Colab notebook modes) plus live Colab CPU & Tesla T4 execution verified **all 13 Section 21 Reproducibility Tests**:

| Test | Verification Target | Evidence Tag | Result | Key Receipt |
| :---: | :--- | :--- | :---: | :--- |
| **Test 1** | `PYTHONHASHSEED` pre-startup via 2 subprocesses (`run_deterministic.py`) | `LOCAL_EXECUTED`, `COLAB_GPU_EXECUTED` | **PASS** | Identical SipHash witness (`-6825300945575116459` on both Windows Py3.12 & Colab Py3.13); `--seed 99` differs; `strict_env=True` rejects unset env. |
| **Test 2** | Centralized RNG streams, `split_seed` isolation, fold independence, stateless augmentation | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` | **PASS** | `max_abs_err=0.0` across `num_workers=0` vs `2`; Fold 3 invariant to Folds 0–2 draws; `DATA_SPLIT` invariant to `train_seed`. |
| **Test 3** | Multiprocessing ordering (1w vs multi-w) by stable `window_id` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `EXACT_EQUALITY` (`max_abs_err=0.0`, identical `.npy` SHA-256 across `1, 2, 4, 6, 8` workers). |
| **Test 4** | DSP parity vs verbatim `pipeline_3e_v17` (4 full EDFs, boundaries, high-amp, preictal) | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE` vs `v17` `f64`-first (L2 `<= 1.22e-4 uV` = `0.00031 LSB`, L4 `Xds` worst `2.15e-5`, `min_r=0.999999999997`); `EXACT_EQUALITY` (`0.0`) for L2$\to$L4. |
| **Test 5** | Entropy parity vs verbatim `antropy 0.2.3` + zero silent failure | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `SE=0.0`, `PE=0.0` (`EXACT_EQUALITY` on L2), `SPE<=1.79e-7`; `NaN`/`Inf` raises `CorruptSignalError`; flat channel tagged `MATH_EDGE_CASE`. |
| **Test 6** | Storage round-trip (`.npy` `memmap` & `HDF5`: shape, dtype, units, SHA-256) | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `EXACT_EQUALITY` (`0` mismatched elements) + `504/504` binary `.npy` disk files SHA-256 verified independently. |
| **Test 7** | Decoupled DAG cache invalidation (`seed` vs `filter` vs `label` vs `code`) | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `split_seed=99` skips 100% of Layers 1–4; `lp_hz=65.0` keeps Layer 1 intact and rebuilds Layers 2–4 only. |
| **Test 8** | Interrupted preprocessing & real crash recovery | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` | **PASS** | `4 / 4` live subprocess kill/corrupt/marker-delete/invalidation scenarios passed (`crash_recovery_execution_log.json`). |
| **Test 9** | RAM-bounded memmap batch reading without preloading full `X`/`Xds` | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` | **PASS** | Peak heap `< 55%` of total shard bytes with `max_open_memmaps=2` and `max_abs_err=0.0`. |
| **Test 10** | Colab data portability & fresh notebook verification (`Drive -> Colab CPU & T4`) | `REAL_DATA_TESTED`, `COLAB_CPU_EXECUTED`, `COLAB_GPU_EXECUTED` | **PASS** | `503.87 MB` pulled to T4 (100% SHA-256, `0.0` tensor err); fresh Colab CPU (`phase021-cpu-verify`) verified commit-SHA pin `d75954c`, `full_42_edf` `PARTIAL`/`FAILED` guard, default `resume=True`, `12/12` notebook cells, & `42/42` EDF + `168/168` Drive shards live. |
| **Test 11** | Live Tesla T4 CUDA determinism (2 independent subprocesses + hardened checkpoint resume) | `REAL_DATA_TESTED`, `COLAB_GPU_EXECUTED` | **PASS** | **6 / 6** tensors bit-exact (`0.0` err across `9.02M` batch elems & `76,737` params); `EXACT_DETERMINISTIC_RESUME` bit-exact (`0.0`) with active `Dropout(0.2)`; hardened `v2.0.0` contract verified by 3 new regression suites (`weights_only=True`, `.sha256.json`, anti-mixing, cross-device gate). |
| **Test 12** | No accidental branch mixing (`BranchProvenanceGuard`) | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` | **PASS** | Branch B requesting causal features raises `BranchProvenanceError`/`BranchMixError` on Branch A cache; accepts Layer-1 raw. |
| **Test 13** | Generalizable data contract (synthetic `8ch/128Hz/3ev` & `19ch/512Hz/4ev`) | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` | **PASS** | End-to-end channel mapping $\to$ timeline $\to$ windows $\to$ splits $\to$ atomic shards $\to$ PyTorch dataset passes cleanly. |

Full machine-generated execution records are saved in [artifacts/phase02/independent_verification_receipt.json](../artifacts/phase02/independent_verification_receipt.json).

---

## 8. Full 42-EDF Preprocessing Results

**Status:** **`COMPLETE_42_OF_42`** (`REAL_DATA_TESTED`, `LOCAL_EXECUTED`; [artifacts/phase02/full_chb01_preprocessing_summary.json](../artifacts/phase02/full_chb01_preprocessing_summary.json), [artifacts/phase02/cache_artifact_index.json](../artifacts/phase02/cache_artifact_index.json)).

- **Pre-Flight Raw Verification:** `42 / 42` EDFs (`1,719,412,736 B`) matched canonical fingerprint `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`.
- **Total Production Build Time (`6` workers on `i7-10870H`):** Pipeline wall **`1,106.84 s` (`18.45 min`, `26.34 win/s`)**; total with pre-flight & post-verify **`1,188.60 s` (`19.81 min`)** (Stage breakdown: L1 `57.44 s`, L2 `123.40 s`, L3 entropy `519.84 s`, L4 `Xds` `367.56 s`, pool startup `35.68 s`).
- **Measured Process-Tree Telemetry:** Parent peak RSS `1,242.85 MiB`, children peak RSS `3,654.06 MiB`, **process-tree peak RSS `4,459.87 MiB` (`4.36 GiB`)**, mean system CPU `61.33%` (peak `100.0%`).
- **Independent Post-Build Disk SHA-256 Audit (`lead-verifier`):** **`168 / 168` `COMPLETE` shards** (`504 / 504` binary `.npy` payload files independently re-hashed on disk in `81.41 s`, `0` mismatches, `0` stale `.tmp` files):

| Cache Layer | Directory (`cache/...`) | Provenance Tag | Shards | Exact Bytes | GB (`10^9`) / GiB (`2^30`) |
| :--- | :--- | :--- | :---: | ---: | :---: |
| **Layer 1** | `shared_raw/chb01` | `SHARED_RAW_UNFILTERED` | `42 / 42` | `3,288,823,040` | `3.2888 GB` / `3.0630 GiB` |
| **Layer 2** | `branch_a/A_offline_original_filter/chb01` | `OFFLINE_NON_CAUSAL_REFERENCE` | `42 / 42` | `3,288,823,040` | `3.2888 GB` / `3.0630 GiB` |
| **Layer 3** | `branch_a/window_features/chb01` | `OFFLINE_NON_CAUSAL_REFERENCE` | `42 / 42` | `10,241,882` | `0.0102 GB` / `0.0095 GiB` |
| **Layer 4** | `branch_a/model_ready/xds_128hz_bands_channels_time/chb01` | `OFFLINE_NON_CAUSAL_REFERENCE` | `42 / 42` | `16,420,578,608` | `16.4206 GB` / `15.2929 GiB` |
| **Grand Total** | **All 4 Layers (`168` shards / `504` `.npy`)** | — | **`168 / 168`** | **`23,008,466,570`** | **`23.0085 GB` / `21.4283 GiB`** |

- **Entropy & Window Reconciliation:** **`1,924,230 / 1,924,230` (`100.0%`) `valid`**, `0` silent failures (`corrupt_input=0, failed=0, replaced=0, math_edge_case=0`). Exact window reconciliation matches Phase 01 byte-for-byte: **`29,155` raw windows** (`28,887` valid, `268` excluded = `100` ictal + `168` postictal, **`84` SPH retained**; `A1`: `2,378` EW + `26,425` interictal; `A0`: `1,882` EW + `26,921` interictal).

---

## 9. Google Drive Full Mirror (`24.73 GB`) & Live Colab Execution

### 9.1 Full Durable Google Drive Mirror (`COMPLETE`, `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [artifacts/phase02/drive_full_mirror_manifest.json](../artifacts/phase02/drive_full_mirror_manifest.json))
- **API & Scope:** Official Google Drive v3 API via existing `colab.exe` OAuth2 `drive.file` scope (zero extra consent prompts, zero tokens/private file-IDs exposed in tracked files, zero GPU runtime burned); canonical `gdrive://EEG_Research/` hierarchy (`30.0 TiB` quota, `32.128 TB` free after full mirror).
- **Complete 24.73 GB Mirror Verified (`745 / 745` files = `24,729,106,958 B` = `24.7291 GB` / `23.0308 GiB`):** Uploaded locally via 6-thread parallel resumable streams (`1,661.1 s`, `14.736 MB/s` sustained fresh upload; single-stream peak `19.316 MB/s` up / `9.419 MB/s` down on `404.94 MB` shard) and independently verified via live `python scripts/sync_drive.py --audit-remote-mirror` (`34.75 s`):
  - **`EEG_Research/raw/chb01/` (+ `raw/`):** **`42 / 42`** raw `chb01_*.edf` (`1,719,412,736 B`) + **`7 / 7`** `.edf.seizures` + `chb01-summary.txt`, `RECORDS`, `RECORDS-WITH-SEIZURES`, `SHA256SUMS.txt`.
  - **`EEG_Research/manifests/`:** `16` manifests (`data_manifests/chb01_*`, Phase 01/02 summaries, plus remote completion manifest `chb01_full_mirror_completion.json` `sha256: 5aad010255b507dc4ed4440f2df780eddcd37bc560f51fe0a3449e635ae4a01d` committed LAST).
  - **`EEG_Research/cache/` (ALL 4 Layers = `168 / 168` paired complete shards):** Layer 1 (`42/42`, `3.2889 GB`), Layer 2 (`42/42`, `3.2889 GB`), Layer 3 (`42/42`, `10.43 MB`), Layer 4 (`42/42`, `16.4207 GB`).
  - **100% Integrity:** `745 / 745` files matched remote `md5Checksum` + `size` (`0` mismatches) + `5 / 5` cross-layer streaming SHA-256 read-backs matched (`full_mirror_100pct_complete_and_verified: true`).

### 9.2 Live Colab Tesla T4 GPU Smoke Test & Fresh Colab CPU Notebook Verification (`COLAB_GPU_EXECUTED` + `COLAB_CPU_EXECUTED`)
- **Tesla T4 GPU Smoke (`phase02-t4-smoke`, [artifacts/phase02/colab_gpu_repro_smoke_evidence.json](../artifacts/phase02/colab_gpu_repro_smoke_evidence.json)):** `Tesla T4` (`14,912.69 MiB` VRAM, compute cap `7.5`, driver `580.82.07`, `CUDA 13.0`, `cuDNN 92900`, `Python 3.13.18`, `torch 2.14.1+cu130`, `2` vCPUs, `12.671 GiB` RAM / `11.059 GiB` avail, `112.491 GiB` free `/content`), pinned in [requirements-lock-colab-gpu.txt](../requirements-lock-colab-gpu.txt).
  - **Test 10 (Drive $\to$ Colab T4 Pull & Cross-OS Preprocessing):** Pulled `503.87 MB` from `gdrive://EEG_Research/` with 100% SHA-256 match and `0.0` tensor error; ran `chb01_27.edf` (`119` windows) Pass 1 (`built` in `16.01 s`, `7,854/7,854` valid) & Pass 2 (`skipped_cached` in `5.91 s`).
  - **Test 11 (`torch.cuda.synchronize()`-Bounded Timings, `B=64` real `chb01_rec_003` batch, `SmokeCNNBiLSTMEntropyNet` `76,737` params):** DataLoader host batch `106.91 ms`, GPU+model init `278.02 ms`, H2D `8.29 ms`, cold 1st step `2,090.59 ms`, **warm 20-step fwd+bwd+AdamW `mean 11.59 ms` (`median 12.52 ms`, `p95 12.83 ms`)**, D2H `0.18 ms`; host RSS `1,963.50 MiB`, **peak VRAM `486.74 MiB`**. Batched 5-band FFT (`[64, 22, 2560]` $\to$ `[64, 5, 22, 2560]`): CPU `110.50 ms` vs T4 `cuFFT` kernel **`4.27 ms` (`25.86x`)** vs synced `H2D+cuFFT+D2H` **`47.52 ms` (`2.33x`, `max_abs_err = 6.87e-05`)**.
  - **Transparent Dirty-Worktree Provenance (Task 3):** The live Phase 02 T4 GPU & initial Drive sync JSONs recorded `base_git_head_at_execution: "1d12d57bb3333cdc7478e8359da5f306b6991c9f"` (`worktree_dirty_uncommitted_phase02_code: true`) because they executed on the uncommitted Phase 02 working tree prior to Phase 02 commit `5dc4dcf` (`d75954c`). In Phase 02.1, the exact reproducible driver scripts are committed under [scripts/colab_t4_portability_and_suite.py](../scripts/colab_t4_portability_and_suite.py) (`sha256: bab10f16...`) and [scripts/colab_t4_repro_worker.py](../scripts/colab_t4_repro_worker.py) (`sha256: 2f90547d...`) with full CLI flags and cross-referenced SHA-256 provenance.
- **Fresh Colab CPU Runtime Verification (`phase021-cpu-verify`, NO `--gpu`, [artifacts/phase02/colab_fresh_notebook_verification.json](../artifacts/phase02/colab_fresh_notebook_verification.json)):** Cloned `https://github.com/phamhungcrab/Predict-seizure.git`, checked out exact commit `d75954c407c6859ea81adb7f3c957018dd080771`, installed `mne==1.13.2` & `antropy==0.2.3`, verified `full_42_edf` returns `PARTIAL` (`1/42` EDFs) and `FAILED` (`0/42` EDFs) — raising `IncompletePreprocessingError` in strict mode, verified default `RESUME=True` skips cached shards, executed all 12 cells of [colab/02_preprocessing.ipynb](../colab/02_preprocessing.ipynb) (`nbclient`, `verdict == "PASS"`), verified `42/42` raw EDFs & `168/168` shards live on Drive from Colab VM, and tore down VM cleanly (**`[colab] No active sessions found on server.`**).

---

## 10. Failure Recovery & Selective Cache Invalidation

Verified via **4 real live subprocess scenarios** on `chb01_26.edf` & `chb01_27.edf` (`262.42 s`, `all_scenarios_passed: true`; [artifacts/phase02/crash_recovery_execution_log.json](../artifacts/phase02/crash_recovery_execution_log.json)):

1. **`S1_LIVE_SUBPROCESS_KILL_AND_RESUME`:** Killed PID `46404` mid-flight after `chb01_rec_026` Layer-1 commit leaving orphaned `chb01_rec_027__SE.npy.tmp.46404`. Resume run cleaned the orphaned `.tmp`, skipped `rec_026` Layer 1 (`SHA-256` `e9f5105f...` unchanged), and finished `rec_027` cleanly (`exit 0`).
2. **`S2_SILENT_PAYLOAD_CORRUPTION_SHA256_REBUILD`:** Flipped 16 bytes inside `chb01_rec_027__SE.npy` while `.meta.json` still said `COMPLETE`. Resume caught `rebuilt:sha256_mismatch:chb01_rec_027__SE.npy` and restored exact baseline SHA-256 `af52a00c...` while skipping `rec_026`.
3. **`S3_DELETED_COMPLETION_MARKER_RECOVERY`:** Deleted Layer-2 `chb01_rec_027.meta.json`. Resume rebuilt only Layer 2 (`ff0f276f...`) while skipping Layer 1 and `rec_026`.
4. **`S4_DAG_SELECTIVE_CACHE_INVALIDATION`:** Changing `split_seed=99` skipped 100% of Layers 1–4 (`all_layers_skipped_cached=true`); changing `lp_hz=65.0` preserved Layer 1 untouched (`rec_026_layer1_sha256_unchanged=true`) and selectively rebuilt Layers 2, 3, and 4!

---

## 11. Limitations & Open Scientific Caveats

1. **Test 11 Single-Step Scope Caveat (Mandatory Section 21 Disclosure):** Bit-exact 2-subprocess CUDA reproducibility on `Tesla T4` proves deterministic operator, RNG, DataLoader, and exact-resume mechanics for single-step/2-step execution on `T4 / CUDA 13.0`; it does **not** by itself guarantee full multi-epoch 5-fold training convergence reproducibility across different GPU architectures (e.g., `T4` vs `L4`/`A100`) or CUDA versions.
2. **Branch A Look-Ahead Status:** Layers 2–4 deliberately preserve `pipeline_3e_v17` Module 3 (`OFFLINE_NON_CAUSAL_REFERENCE`, `6.60 s` MNE full-EDF look-ahead with `[50.0, 60.0] Hz` dual notch) for fair historical baseline comparison; causal real-time `256 Hz` filtering on Layer-1 `SHARED_RAW_UNFILTERED` executes in Phase 06.
3. **No Full Model Training in Phase 02:** Per Decision D7, no full 5-fold model training, calibration study, or 4-model comparison occurred in Phase 02.

---

## 12. Phase 03–06 Scope Roadmap & Handoff Summary

Phase 02 + 02.1 delivers a **100% cloud-ready, mirrored foundation** (`168 / 168` local & Drive shards + `42 / 42` raw EDFs on `gdrive://EEG_Research/`, `49 / 49` passing `pytest` tests, hardened `v2.0.0` checkpoints, verified `Tesla T4` CUDA stack) unlocking the strictly bounded Phase 03–06 roadmap ([PROJECT_SPEC.md](../PROJECT_SPEC.md) Section 7 & [configs/phase02_default.yaml](../configs/phase02_default.yaml)):
- **Phase 03 (Next — Strictly Bounded):** PyTorch training engine, faithful `CNN-BiLSTM` port + numerical parity audit against `pipeline_3e_v17` (fixing `AUD-20` 1D elementwise loss & `LK-02` `fit_train`-only entropy scaling), CUDA optimization, multi-epoch hardened checkpoint/resume verification, and controlled mini-training **ONLY**.
- **Phase 04:** Full clinical event-level evaluator (`AUD-22/23` decoupled `DualThresholdVoter`, episode-onset scoring, `TIW`, `Snyder (2008)` $p$-value, `Clopper-Pearson 95% CI`), monotonic probability calibration (`Platt` positive-slope guard vs Temperature Scaling), and strictly distinct `APT` vs `LTT` thresholding (`D5`).
- **Phase 05:** Full 42-EDF 4-model Branch A suite (`CNN-BiLSTM`, `Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`), bug-fix ablation ladder, multi-seed runs, circadian log-band-power (`LK-05`), `D3` SPH supervision (`exclude`/`plateau`/`countdown`), `D4` `post_ictal_s=300s`, and `256 Hz` vs `128 Hz` sampling-rate ablations on Colab GPU.
- **Phase 06:** Branch B strictly causal zero-lookahead `256 Hz` resolution on shared Layer-1 raw shards (`sosfilt(..., zi=state)` + `max_abs_diff == 0.0` CI gate), multi-patient generalization (`chb02`–`chb24`), and final publication-grade synthesis.
- Full review index in [docs/REVIEW_FOR_CHATGPT.md](REVIEW_FOR_CHATGPT.md) and [HANDOFF_PHASE02.md](../HANDOFF_PHASE02.md).

---

## 13. Phần Giáo Trình Tiếng Việt — 12 Chủ Đề Kỹ Thuật Cốt Lõi (Cấu Trúc 7 Bước)

> Mục tiêu của phần này là giúp người thực hiện hiểu rõ **tại sao** từng mảnh hạ tầng trong Phase 02 được thiết kế như vậy (tránh "vibe coding" mù quáng), đối chiếu trực tiếp giữa code cũ `pipeline_3e_v17` và code mới `src/repro/`, `src/preprocessing/`, `src/training/`.

### Chủ đề 1: Random seed và RNG stream
1. **Vấn đề là gì?** Khi chạy cùng một thí nghiệm AI 2 lần mà dùng chung một bộ sinh số ngẫu nhiên (`global RNG`) hoặc gán seed rải rác, chỉ cần thêm 1 thao tác nhỏ ở Fold 1 sẽ làm lệch toàn bộ số ngẫu nhiên của Fold 2, 3, 4 và thay đổi cả thứ tự chia tập dữ liệu (`split`).
2. **Code cũ làm thế nào?** `pipeline_3e_v17` đặt `np.random.seed(42)` và `tf.random.set_seed(42)` toàn cục (`L70–71`), không seed thư viện `random`, và trộn cứng các hằng số rời rạc `5000+fi`, `42+fi`, `3000+fi`, `1000+fi`, `2000+fi` trong `run_single_fold`.
3. **Vì sao chưa tốt?** Các thành phần không tách bạch nguồn gốc toán học; thay đổi `train_seed` dễ ảnh hưởng dây chuyền; augmentation phụ thuộc vào thứ tự và số worker của `DataLoader`.
4. **Code mới làm thế nào?** [src/repro/seed.py](../src/repro/seed.py) dùng `BLAKE2b-128` băm bộ định danh ổn định `(base_seed, domain, patient_id, fold_id, component_id, epoch, sample_id, draw_idx)` đưa vào `np.random.SeedSequence` (không bao giờ dùng `hash()` của Python!), tách biệt tuyệt đối `split_seed` khỏi `train_seed` và cấp stream riêng cho từng fold/epoch/mẫu.
5. **Ví dụ dễ hiểu:** Giống như thay vì cả 5 phòng thi cùng rút chung 1 thùng phiếu (phòng 1 rút thêm 1 phiếu làm lệch đề phòng 3), mỗi phòng thi (`fold_id`) và mỗi thí sinh (`sample_id, epoch`) có một máy sinh đề riêng gắn mã định danh cố định.
6. **Kết quả kiểm chứng:** `Test 2` (`test_repro_seed_and_runtime.py`) chứng minh `DATA_SPLIT` bất biến khi đổi `train_seed`, Fold 3 bất biến dù Fold 0–2 tiêu thụ bao nhiêu số ngẫu nhiên, và augmentation trùng từng bit (`max_abs_err = 0.0`) giữa `num_workers=0` và `num_workers=2`.
7. **Tác động thực tế:** Cho phép lặp lại thí nghiệm nhiều seed sạch sẽ trong Phase 03–05 và so sánh công bằng 4 kiến trúc Branch A trên cùng 1 tập split đóng băng.

### Chủ đề 2: Determinism (Tính tất định trên CPU & CUDA GPU)
1. **Vấn đề là gì?** Cùng một mã nguồn, cùng một dữ liệu và cùng một seed nhưng chạy hai lần lại ra loss/trọng số khác nhau do hàm băm Python (`PYTHONHASHSEED`), phép cộng bất đồng bộ trên CUDA (`atomicAdd`), cuDNN auto-tuner (`benchmark=True`), hoặc chuẩn cắt bit `TF32`.
2. **Code cũ làm thế nào?** `pipeline_3e_v17:L9` viết `os.environ["PYTHONHASHSEED"] = "0"` **sau khi** Python đã khởi chạy, và khóa chết `intra_op=1, inter_op=1` trên CPU mà chưa từng kiểm thử CUDA determinism trên GPU.
3. **Vì sao chưa tốt?** `PYTHONHASHSEED` chỉ được CPython đọc đúng một lần lúc khởi tạo tiến trình; đặt giữa script là **vô tác dụng** với tiến trình hiện tại. Còn trên GPU, thiếu `CUBLAS_WORKSPACE_CONFIG=:4096:8` sẽ gây lỗi hoặc không tất định với `torch.use_deterministic_algorithms(True)`.
4. **Code mới làm thế nào?** [scripts/run_deterministic.py](../scripts/run_deterministic.py) thiết lập `PYTHONHASHSEED` và `CUBLAS_WORKSPACE_CONFIG=:4096:8` **trước khi spawn tiến trình Python đích**; [src/repro/runtime.py](../src/repro/runtime.py) kiểm tra nghiêm (`strict_env=True` báo lỗi thay vì giả vờ sửa `os.environ`), bật `torch.use_deterministic_algorithms(True)`, tắt `cudnn.benchmark` và tắt `TF32`.
5. **Ví dụ dễ hiểu:** Đặt `PYTHONHASHSEED` giữa script giống như khóa cửa nhà sau khi trộm đã vào; phải gài khóa ngay từ ngoài cổng (`run_deterministic.py`) trước khi tiến trình Python thức dậy.
6. **Kết quả kiểm chứng:** `Test 1` xác nhận `hash_witness` giống hệt từng chữ số (`-6825300945575116459`) giữa 2 subprocess Windows lẫn Colab Linux; `Test 11` trên `Tesla T4` cho **6/6 tensor trùng từng bit (`max_abs_err = 0.0`)** giữa 2 subprocess độc lập (`PID 1031` vs `PID 1155`).
7. **Tác động thực tế:** Khi một thử nghiệm ở Phase 03 tăng/giảm `AUC` hay `FAR`, ta biết chắc đó là tác động khoa học thật chứ không phải nhiễu ngẫu nhiên của GPU.

### Chủ đề 3: CPU multithreading và multiprocessing
1. **Vấn đề là gì?** Python có khóa `GIL` nên đa luồng (`multithreading`) trong Python thuần không chạy song song được code tính toán CPU-bound; ngược lại các thư viện C/C++ như NumPy/BLAS/MNE dùng luồng gốc (`OpenMP/MKL`), còn tính Entropy từng cửa sổ cần nhiều tiến trình riêng (`multiprocessing`).
2. **Code cũ làm thế nào?** `pipeline_3e_v17` vừa ép toàn bộ hệ thống chạy 1 luồng (`OMP=1`, `intra_op=1`), vừa gọi `n_jobs=-1` trong MNE, vừa mở rồi hủy `ProcessPoolExecutor(max_workers=4)` **lặp đi lặp lại 42 lần** (mỗi file EDF 1 lần) trong khi đầu file có `import tensorflow`.
3. **Vì sao chưa tốt?** Trên Windows (`spawn`), mỗi lần mở pool mới phải khởi động lại tiến trình Python và import lại cả TensorFlow/Numba (`~14–35 giây/lần`), tốn ~15–25 phút vô ích cho 42 EDF!
4. **Code mới làm thế nào?** [src/preprocessing/pipeline.py](../src/preprocessing/pipeline.py) dùng **`PersistentPreprocessingPool` duy nhất** sống xuyên suốt cả 42 file EDF, làm ấm Numba JIT một lần, đọc trực tiếp đường dẫn `.npy` memmap thay vì pickle mảng lớn qua IPC, và không import DL framework trong worker.
5. **Ví dụ dễ hiểu:** Thay vì thuê 6 đầu bếp, làm xong 1 món rồi đuổi việc, rồi lại tuyển mới 6 đầu bếp cho món thứ 2 (lặp 42 lần), ta giữ nguyên 6 đầu bếp đứng bếp liên tục cho đến khi xong hết 42 món.
6. **Kết quả kiểm chứng:** Cả 42 EDF (tất cả 4 tầng dữ liệu, `29,155` cửa sổ) hoàn tất chỉ trong **`18.45 phút`** (`26.34 win/s`, tăng tốc **`3.92x`** tại `6` workers) với kết quả trùng từng bit (`max_abs_err = 0.0`) so với chạy 1 worker.
7. **Tác động thực tế:** Biến công đoạn tiền xử lý từ >3 giờ đơn luồng xuống dưới 19 phút cục bộ trên laptop `i7-10870H`.

### Chủ đề 4: Oversubscription (Quá tải luồng chồng chéo)
1. **Vấn đề là gì?** Nếu ta mở 8 tiến trình worker, mà mỗi worker lại cho phép `OpenMP/MKL/OpenBLAS` mở thêm 8–16 luồng tính toán bên trong, hệ điều hành phải xoay vòng `8 × 16 = 128` luồng trên chỉ `8` nhân vật lý!
2. **Code cũ làm thế nào?** `pipeline_3e_v17` xử lý cực đoan bằng cách đặt `OMP/OPENBLAS/MKL=1` cứng ở đầu toàn bộ script, bóp nghẹt cả các tác vụ đơn tiến trình.
3. **Vì sao chưa tốt?** Oversubscription gây tranh chấp bộ nhớ đệm L2/L3 cache và context-switch liên tục làm chậm đi thay vì nhanh lên; ngược lại khóa cứng 1 luồng ở tiến trình chính lại làm lãng phí CPU khi không dùng pool.
4. **Code mới làm thế nào?** `PersistentPreprocessingPool` chỉ gán `OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS=1` **riêng bên trong các worker con** trước khi spawn, rồi khôi phục môi trường của tiến trình cha; đồng thời benchmark thực nghiệm chọn **`6` workers** thay vì `8` trên CPU `8` nhân vật lý.
5. **Ví dụ dễ hiểu:** 6 người đứng cùng 1 bàn bếp rộng thì cắt rau rất nhanh (`3.92x`), nhưng nhét 8–16 người chen chúc vào đúng 1 cái thớt (`8` workers -> `3.74x`) lại phải chờ nhau lấy dao và nghẽn băng thông RAM!
6. **Kết quả kiểm chứng:** Benchmark thực trên `i7-10870H` (`cpu_storage_benchmark.json`): `6` workers đạt **`38.88 s`** (`3.92x`, `4.18 GiB` RSS), nhanh hơn cả `8` workers (`40.71 s`, `3.74x`, `5.35 GiB` RSS).
7. **Tác động thực tế:** Khai thác tối đa phần cứng cục bộ với mức tiêu thụ RAM thấp hơn `1.17 GiB` so với `8` workers.

### Chủ đề 5: Entropy computation (Sample, Spectral & Permutation Entropy)
1. **Vấn đề là gì?** `Sample Entropy (m=2)` phải so sánh mọi cặp mẫu con trong `N = 2,560` điểm ($O(N^2) \approx 3.27$ triệu cặp/kênh $\times 22$ kênh = 72 triệu phép so sánh mỗi cửa sổ), là nút cổ chai số 1 của toàn pipeline.
2. **Code cũ làm thế nào?** Gọi vòng lặp Python theo từng kênh qua `antropy` (`L376–386`) và bọc `try: ... except Exception: pass`, lặng lẽ ghi `0.0` nếu phát sinh lỗi hay `NaN`.
3. **Vì sao chưa tốt?** Chạy đơn luồng mất `318.85 ms/win` (~`2.58 giờ` cho 42 EDF), và việc nuốt lỗi im lặng khiến dữ liệu hỏng (`NaN`/`Inf`) biến thành đặc trưng `0.0` giả tạo mà người nghiên cứu không hề hay biết.
4. **Code mới làm thế nào?** [src/preprocessing/entropy.py](../src/preprocessing/entropy.py) triển khai thuật toán **sorted-sweep Chebyshev `@numba.njit`** (sắp xếp trước theo giá trị mẫu đầu để chỉ kiểm tra các cặp nằm trong khoảng `< r`, giảm mạnh số phép so sánh mà vẫn giữ nguyên 100% định nghĩa toán học!), vector hóa `spectral_entropy` bằng `np.fft.rfft`, và phân loại tường minh 5 trạng thái (`VALID`, `VALID_ZERO`, `MATH_EDGE_CASE`, `CORRUPT_INPUT` -> raise lỗi, `UNEXPECTED_ERROR`).
5. **Ví dụ dễ hiểu:** Tìm người cao gần bằng nhau (`|h_i - h_j| < r`) trong 2,560 người: thay vì bắt từng cặp đứng cạnh nhau đo thử cả 3.27 triệu lần, ta xếp hàng theo chiều cao trước — chỉ cần so với vài người đứng sát mình rồi dừng ngay!
6. **Kết quả kiểm chứng:** Tăng tốc **`4.05x–4.33x`** ngay trên 1 nhân (`318.85 -> 78.80 ms/win`) với sai số **`SE = 0.0` (bit-exact)**, **`PE = 0.0` (bit-exact)**, **`SPE = 1.19e-07`**, và **`1,924,230 / 1,924,230` (`100%`) `valid` (`0` silent failures)** trên toàn bộ 42 EDF `chb01`.
7. **Tác động thực tế:** Cho phép tính lại đặc trưng toàn bệnh nhân trong < 9 phút (riêng Layer 3 mất `519.8 s`) mà hoàn toàn yên tâm về độ sạch dữ liệu.

### Chủ đề 6: Memory mapping (`np.memmap` vs HDF5)
1. **Vấn đề là gì?** Tập `Xds` của 42 EDF nặng `16.42 GB` — lớn hơn toàn bộ `11.71 GiB` RAM khả dụng của Google Colab! Nếu nạp toàn bộ vào RAM sẽ bị OOM Crash ngay lập tức; còn đọc ngẫu nhiên từng mẫu từ HDF5 bị chậm do giải mã B-tree và chunk cache.
2. **Code cũ làm thế nào?** `pipeline_3e_v17` tạo một file HDF5 khổng lồ với `chunks=True` (xé 1 cửa sổ thành 440 chunk con) rồi nạp cùng lúc `inner_val + calib + test` vào RAM bằng `load_split_to_memory`.
3. **Vì sao chưa tốt?** Đọc ngẫu nhiên từ HDF5 chunked tốn tới **`1,521.5 ms/batch`**, khiến GPU T4 (chạy 1 bước chỉ mất `11.6 ms`) bị bỏ đói **>99% thời gian**!
4. **Code mới làm thế nào?** Lưu từng mảnh bằng định dạng nhị phân phẳng `.npy` và mở qua `np.load(..., mmap_mode="r")` trong [src/training/datasets.py](../src/training/datasets.py) (có bộ đệm LRU giới hạn `max_open_memmaps`). Hệ điều hành ánh xạ thẳng tệp trên SSD vào không gian địa chỉ ảo và chỉ kéo đúng trang 4 KB cần đọc của batch hiện tại.
5. **Ví dụ dễ hiểu:** Thay vì phải đọc cả cuốn từ điển 10,000 trang vào đầu (`load_split_to_memory`) hay lật mục lục 440 mảnh rời rạc (`HDF5`), `memmap` mở đúng trang số 4,512 ngay lập tức theo công thức địa chỉ byte.
6. **Kết quả kiểm chứng:** Pooled `.npy` `memmap` tạo batch PyTorch `B=64` mất **`44.07 ms/batch`** — **nhanh gấp `34.52x`** chunked HDF5 (`1,521.50 ms`), **nhanh gấp `30.56x`** tính lại on-the-fly (`1,347.09 ms`), và `Test 9` giữ peak heap luôn nhỏ hơn tổng dung lượng đĩa.
7. **Tác động thực tế:** Giảm thời gian tải dữ liệu 1 epoch từ `~11.5 phút` xuống còn **`~19.9 giây`** và chạy an toàn tuyệt đối dưới giới hạn `11.7 GiB` RAM của Colab.

### Chủ đề 7: Shards (Chia mảnh dữ liệu theo từng bản ghi & theo tầng)
1. **Vấn đề là gì?** Lưu tất cả 42 file EDF và mọi loại đặc trưng vào chung 1 tệp đơn lẻ (`monolith`) khiến 1 byte lỗi phá hỏng toàn bộ 49 GB, không thể ghi song song, và không thể tải từng phần lên Colab.
2. **Code cũ làm thế nào?** Đóng tất cả `X`, `Xds`, `SE`, `SPE`, `PE`, `y`, `tts`, `file_id` vào đúng một tệp `chbmit_chb01_rebuild.h5` nặng `48.8 GB`.
3. **Vì sao chưa tốt?** Mất điện ở file thứ 41 phải xóa sạch làm lại từ file 1; Branch B muốn dùng dữ liệu raw 256 Hz không thể tách riêng khỏi dữ liệu đã lọc non-causal của Branch A.
4. **Code mới làm thế nào?** Tách thành **4 tầng × 42 shard độc lập** (`168` shard) trong `cache/`: Layer 1 (`shared_raw` `3.29 GB` trung lập nhánh), Layer 2 (`A_offline_original_filter` `3.29 GB`), Layer 3 (`window_features` `10.24 MB`), Layer 4 (`model_ready Xds` `16.42 GB`), mỗi shard có file `.meta.json` và mã SHA-256 riêng.
5. **Ví dụ dễ hiểu:** Thay vì đóng 42 bình gốm vào cùng 1 thùng gỗ 50 kg (rơi vỡ cả thùng), ta đóng từng bình vào hộp riêng có tem niêm phong SHA-256 — hỏng hộp nào chỉ thay đúng hộp đó.
6. **Kết quả kiểm chứng:** Toàn bộ `168 / 168` shard (`504` tệp `.npy`) đã xác minh SHA-256 độc lập trên đĩa (`23.01 GB` tổng — chưa bằng một nửa `v17` dù lưu đủ cả Layer 1 raw 256 Hz cho Branch B!).
7. **Tác động thực tế:** Cho phép resume ở độ mịn `1 / 42` bản ghi, kiểm soát rò rỉ giữa Branch A và Branch B, và đồng bộ từng tầng lên Google Drive linh hoạt.

### Chủ đề 8: Cache fingerprint (Dấu vân tay đồ thị phụ thuộc DAG)
1. **Vấn đề là gì?** Khi nhà nghiên cứu đổi tần số cắt bộ lọc (`70 Hz -> 65 Hz`) hoặc sửa thuật toán tiền xử lý nhưng quên xóa file cache cũ, mô hình sẽ âm thầm huấn luyện trên dữ liệu lỗi thời!
2. **Code cũ làm thế nào?** `pipeline_3e_v17:L1371` chỉ kiểm tra duy nhất một cờ `hf.attrs.get("preprocessing_complete", False)` — hoàn toàn mù trước mọi thay đổi cấu hình!
3. **Vì sao chưa tốt?** Rất dễ tạo ra kết quả thí nghiệm sai lệch mà không hề có cảnh báo nào.
4. **Code mới làm thế nào?** [src/preprocessing/fingerprints.py](../src/preprocessing/fingerprints.py) băm SHA-256 thành **6 khóa độc lập** theo đồ thị phụ thuộc: `signal_preprocessing`, `window_geometry`, `labeling_protocol`, `split`, `feature_representation`, và `training` (Git commit SHA chỉ lưu làm siêu dữ liệu provenance, không gộp vào khóa băm).
5. **Ví dụ dễ hiểu:** Mỗi món ăn gắn mã công thức riêng: đổi công thức nấu nước dùng (`signal_fp`) thì phải nấu lại súp, còn đổi tên thực đơn trên giấy (`README.md` / Git commit) thì nồi nước dùng vẫn hoàn toàn hợp lệ.
6. **Kết quả kiểm chứng:** `Test 7` và kịch bản `S4` chứng minh mọi thay đổi DSP đều tạo SHA-256 mới và bị phát hiện tức thì.
7. **Tác động thực tế:** Loại bỏ 100% rủi ro "stale cache" (dùng nhầm dữ liệu cũ) xuyên suốt 6 phase nghiên cứu.

### Chủ đề 9: Cache invalidation (Hủy hiệu lực cache có chọn lọc)
1. **Vấn đề là gì?** Nếu gộp chung tất cả tham số (`train_seed`, `split_seed`, `threshold`, `lp_hz`, `git_sha`) vào 1 mã băm duy nhất, thì mỗi lần đổi seed huấn luyện hay sửa 1 dòng tài liệu, hệ thống lại bắt chạy lại 18 phút tiền xử lý EEG!
2. **Code cũ làm thế nào?** Không có invalidation tự động: muốn làm mới phải xóa tay toàn bộ 48.8 GB HDF5.
3. **Vì sao chưa tốt?** Hoặc là dùng nhầm cache cũ (quá lỏng), hoặc là chạy lại vô ích tốn hàng giờ (quá chặt).
4. **Code mới làm thế nào?** Vì 6 khóa DAG tách rời nhau: đổi `train_seed`/`split_seed` chỉ đổi `split_fp`/`training_fp` (**bỏ qua 100% Layers 1–4**); đổi `lp_hz=65.0` giữ nguyên `layer1_raw_fp` (**bỏ qua Layer 1**) và chỉ tính lại đúng **Layers 2, 3, 4**.
5. **Ví dụ dễ hiểu:** Sửa công thức trộn salad (`Layer 2`) thì không cần đi chợ mua lại rau sống (`Layer 1`); còn đổi thứ tự chia đĩa cho khách (`split_seed`) thì chẳng cần nấu lại món nào cả!
6. **Kết quả kiểm chứng:** Kịch bản thực tế `S4_DAG_SELECTIVE_CACHE_INVALIDATION`: đổi `split_seed=99` bỏ qua 100% Layers 1–4 (`all_layers_skipped_cached=true`); đổi `lp_hz=65.0` giữ nguyên SHA-256 Layer 1 và tự động xây lại Layers 2–4.
7. **Tác động thực tế:** Tiết kiệm hàng chục giờ máy khi chạy quét nhiều seed, nhiều kiến trúc và nhiều ngưỡng cảnh báo trong Phase 03–05.

### Chủ đề 10: Google Drive và Colab local disk (`/content`)
1. **Vấn đề là gì?** Ổ cứng `/content` của Colab là đĩa SSD cục bộ rất nhanh (`~112 GiB` trống) nhưng bị **xóa sạch hoàn toàn** khi hết phiên (~4 giờ); còn Google Drive (`30 TiB`) bền vững nhưng đọc ngẫu nhiên trực tiếp qua FUSE rất chậm và hay bị nghẽn giới hạn API.
2. **Code cũ làm thế nào?** `pipeline_3e_v17` hardcode cứng đường dẫn Windows `C:\Users\Admin\...`, không có lớp đồng bộ Drive hay tách biệt vùng staging.
3. **Vì sao chưa tốt?** Đọc từng batch trực tiếp từ Drive FUSE sẽ làm sập tốc độ huấn luyện GPU, còn lưu checkpoint vào `/content` mà không đẩy về Drive sẽ mất sạch khi Colab ngắt phiên.
4. **Code mới làm thế nào?** [src/preprocessing/drive_sync.py](../src/preprocessing/drive_sync.py) và [scripts/sync_drive.py](../scripts/sync_drive.py) dùng Google Drive API v3 (`drive.file`) để lưu trữ bền vững trên `gdrive://EEG_Research/` với quy trình nguyên tử (tải lên `.uploading.<nonce>` $\to$ đối chiếu `MD5` + đọc ngược kiểm tra `SHA-256` $\to$ commit manifest cuối cùng), còn trên Colab thì kéo shard một lần về SSD `/content/drive_pull/` rồi đọc bằng `memmap`.
5. **Ví dụ dễ hiểu:** Google Drive là **kho lưu trữ tổng** (rộng 30 TB, an toàn), còn `/content` SSD của Colab là **bàn làm việc** (nhanh nhưng cuối ngày dọn sạch). Luôn mang tài liệu từ kho ra bàn để làm việc, và làm xong bước nào cất ngay bản sao vào kho!
6. **Kết quả kiểm chứng:** Đã tải lên và xác minh toàn bộ **`24.73 GB` (`745 / 745` tệp = `42/42` EDF gốc + `168/168` shard 4 tầng + `16` manifest)** trên `gdrive://EEG_Research/` (`14.74 MB/s` song song 6 luồng, `745/745` khớp MD5+kích thước, `5/5` đọc ngược SHA-256), kéo `503.87 MB` vào Colab T4 khớp SHA-256 100% (`Test 10`), và xác minh trực tiếp từ Colab CPU sạch (`phase021-cpu-verify`).
7. **Tác động thực tế:** Đảm bảo không bao giờ mất dữ liệu hay checkpoint trên Colab Free (~4 giờ/phiên) và sẵn sàng 100% cho Phase 03–06 ngay khi bật runtime GPU mới.

### Chủ đề 11: Checkpoint và resume (Khôi phục trạng thái huấn luyện & tiền xử lý)
1. **Vấn đề là gì?** Khi tiền xử lý hoặc huấn luyện 5 fold bị ngắt giữa chừng (mất mạng, hết phiên Colab 4 giờ), nếu ghi đè trực tiếp lên tệp đang dùng thì tệp bị hỏng nửa chừng, còn nếu chỉ lưu `model.state_dict()` thì khi chạy lại ở epoch 15, optimizer `AdamW`, scheduler và trạng thái RNG bị reset khiến quỹ đạo học thay đổi!
2. **Code cũ làm thế nào?** `pipeline_3e_v17` xóa sạch cả file HDF5 nếu chưa xong, và `run_loso_cv` không kiểm tra fold đã hoàn thành nên luôn chạy lại từ Fold 0; `ModelCheckpoint` chỉ lưu trọng số mô hình.
3. **Vì sao chưa tốt?** Mất toàn bộ tiến độ khi đứt gãy, không kiểm tra tính toàn vẹn SHA-256 trước khi load pickle, và dễ trộn nhầm `best_model_state` với `optimizer_state_dict` của epoch cuối.
4. **Code mới làm thế nào?**
   - Tiền xử lý: Ghi `.tmp.<pid>` $\to$ `fsync` $\to$ kiểm chứng đọc lại + SHA-256 $\to$ `os.replace` nguyên tử; tự dọn file `.tmp` mồ côi khi resume.
   - Huấn luyện: [src/training/checkpoints.py](../src/training/checkpoints.py) (`v2.0.0`) định nghĩa `TrainingCheckpointContract` ghi kèm tệp `.sha256.json` nguyên tử, xác minh SHA-256 trước khi gọi `torch.load(..., weights_only=True)`, đối chiếu `dataset_fingerprint` + `split_fingerprint` + `config_fingerprint` + `fold_id`, khóa cứng không cho trộn `best_model_state` với `optimizer`, từ chối lệch thiết bị CPU$\leftrightarrow$CUDA trong **`exact_deterministic_resume`**, và hỗ trợ đầy đủ 4 chế độ (`model_load`, `warm_start`, `ordinary_resume`, `exact_deterministic_resume`).
5. **Ví dụ dễ hiểu:** `ordinary_resume` giống như đánh dấu trang sách đang đọc, còn `exact_deterministic_resume` giống như chụp ảnh nguyên trạng cả trang sách, ngón tay đang chỉ, lẫn con xúc xắc sắp tung để khi mở lại kết quả trùng khớp 100%.
6. **Kết quả kiểm chứng:** `S1–S3` chứng minh resume sống sót qua lệnh kill tiến trình thật và sửa lỗi bit-flip 16 byte; `Test 11` chứng minh `EXACT_DETERMINISTIC_RESUME` trên **Tesla T4 thật** (có bật `Dropout(0.2)`) cho logit và trọng số bước 2 trùng từng bit (**`max_abs_err = 0.0`**).
7. **Tác động thực tế:** Cho phép chia nhỏ quá trình huấn luyện 5 fold × 4 mô hình qua nhiều phiên Colab 4 giờ mà vẫn giữ nguyên tính tái lập khoa học tuyệt đối.

### Chủ đề 12: Khi nào nên dùng GPU (và khi nào CPU thắng)?
1. **Vấn đề là gì?** Nhiều người mặc định "cứ đẩy hết lên GPU là nhanh", nhưng đẩy các phép tính tuần tự hoặc copy dữ liệu lớn qua bus PCIe lại tốn thời gian truyền (`H2D + D2H`) hơn cả thời gian tính!
2. **Code cũ làm thế nào?** Chạy 100% CPU đơn luồng cho cả mạng sâu `CNN-BiLSTM` lẫn xử lý tín hiệu, trong khi không phân biệt công đoạn nào hợp với CPU 8 nhân cục bộ và công đoạn nào cần GPU Colab.
3. **Vì sao chưa tốt?** Đốt quota Colab GPU (~4 giờ quý giá) vào việc chạy `Sample Entropy` ($O(N^2)$ tuần tự theo mẫu trên 2 vCPU) sẽ để GPU nằm rảnh 0% suốt 2 tiếng; ngược lại train mạng sâu trên CPU 1 luồng chậm gấp hàng chục lần GPU.
4. **Code mới làm thế nào?** Phân vai rõ theo đo đạc thực tế: **CPU 8 nhân cục bộ** làm toàn bộ tiền xử lý 1 lần (EDF $\to$ 4 tầng shard + Entropy) và hậu xử lý (`< 20 ms/fold`); **Colab GPU (`Tesla T4`)** chỉ chạy huấn luyện mạng sâu và các phép biến đổi song song hóa cao trên batch lớn đã nạp sẵn vào VRAM.
5. **Ví dụ dễ hiểu:** CPU giống như 6–8 chuyên gia giải bài toán phức tạp tuần tự (như Sample Entropy có nhánh rẽ điều kiện); GPU giống như 2,560 công nhân làm cùng 1 phép nhân ma trận đồng loạt — chỉ có lãi khi công việc đủ lớn để bù chi phí chở nguyên liệu lên xe tải (`H2D`) và chở thành phẩm về (`D2H`)!
6. **Kết quả kiểm chứng:** Đo thực tế có `torch.cuda.synchronize()` trên `Tesla T4`:
   - Huấn luyện `SmokeCNNBiLSTMEntropyNet` (`B=64`): **`11.59 ms/bước`** (`H2D = 8.29 ms`, `D2H = 0.18 ms`, VRAM chỉ `486.74 MiB`) — **GPU thắng tuyệt đối!**
   - Lọc FFT 5 băng tần (`[64, 22, 2560]` $\to$ `[64, 5, 22, 2560]`): nhân `cuFFT` nhanh gấp **`25.86x`** (`4.27 ms` vs `110.50 ms` CPU), nhưng nếu phải copy cả `68.75 MiB` kết quả ngược về CPU (`H2D + cuFFT + D2H = 47.52 ms`), tốc độ thực giảm chỉ còn **`2.33x`** — chứng minh GPU DSP chỉ phát huy sức mạnh khi tensor ở luôn trên GPU để đi thẳng vào tầng `Conv1D`!
7. **Tác động thực tế:** Định hình nguyên tắc tối ưu cho Phase 03–06: tiền xử lý nặng chạy 1 lần ở máy cục bộ, toàn bộ giờ GPU Colab chỉ dành cho huấn luyện và suy luận tensor trên GPU.
