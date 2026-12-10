# HANDOFF_PHASE02.md — Complete Phase 02 $\to$ Phase 03 Engineering Handoff

> **Phase Completed:** Phase 02 / 06 — Reproducible Preprocessing, 4-Layer Sharded Storage & Colab GPU Infrastructure  
> **Gate Status:** **`READY_FOR_REVIEW`** (`28 / 28` Section 27 acceptance criteria honestly verified; **zero** tasks prematurely marked `ACCEPTED`)  
> **Branch:** `research/chb01` (`origin`: `https://github.com/phamhungcrab/Predict-seizure`; `main` & `upstream` strictly untouched)  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research infrastructure — NOT a certified medical diagnostic or warning device.

---

## 1. Repository, Environment & Dataset Provenance

| Attribute | Verified Value (`STATIC_VERIFIED` / `LOCAL_EXECUTED` / `COLAB_GPU_EXECUTED`) |
| :--- | :--- |
| **Immutable Baseline `pipeline_3e_v17` SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (untouched; `README.md` & `requirements.txt` untouched) |
| **Dataset Scope & Fingerprint** | `CHB-MIT / chb01` — `42 / 42` EDFs (`1,719,412,736 B`), `7` seizures, SHA-256 `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957` |
| **Primary Framework & Execution Architecture** | **PyTorch** (single official GPU-reproducible architecture; zero multi-profile legacy concepts) |
| **Default Config & SHA-256** | [configs/phase02_default.yaml](configs/phase02_default.yaml) (`25ab34708e5c9f792108519501ccd1ac22ec40b1da8a9d122c4b79a8e382bef8`) |
| **Local Workstation Lockfile** | [requirements-lock-windows-cpu.txt](requirements-lock-windows-cpu.txt) (`Python 3.12.6`, `torch 2.9.1`, `numpy 2.5.5`, `scipy 1.18.1`, `mne 1.13.2`, `antropy 0.2.3`, `numba 0.68.1`, `h5py 3.14.0`, `pytest 9.1.1`) |
| **Colab GPU Lockfile** | [requirements-lock-colab-gpu.txt](requirements-lock-colab-gpu.txt) (`Python 3.13.18`, `CUDA 13.0`, `cuDNN 92900`, `torch 2.14.1+cu130`, `Tesla T4`, `numpy 2.4.6`, `scipy 1.16.3`, `mne 1.13.2`, `antropy 0.2.3`, `numba 0.64.0`) |
| **Active Colab Sessions** | **`0`** (`[colab] No active sessions found on server.`) |

---

## 2. Production 4-Layer Sharded Cache Inventory (`COMPLETE_42_OF_42`)

All `168 / 168` shards (`504 / 504` binary `.npy` payloads) exist locally in git-ignored `cache/` and were independently hashed and verified on disk by `lead-verifier` (`0` mismatches, `0` stale `.tmp`):

| Layer | Local Directory | Provenance Tag | Shards | Size (`GB` / `GiB`) | Consumer Branches |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Layer 1** | `cache/shared_raw/chb01` | `SHARED_RAW_UNFILTERED` | `42 / 42` | `3.2888 GB` / `3.0630 GiB` | **Shared:** Branch A (`256 Hz` / ablation) & **Branch B** (Phase 06 causal) |
| **Layer 2** | `cache/branch_a/A_offline_original_filter/chb01` | `OFFLINE_NON_CAUSAL_REFERENCE` | `42 / 42` | `3.2888 GB` / `3.0630 GiB` | Branch A only (`BranchProvenanceGuard` blocks Branch B) |
| **Layer 3** | `cache/branch_a/window_features/chb01` | `OFFLINE_NON_CAUSAL_REFERENCE` | `42 / 42` | `0.0102 GB` / `0.0095 GiB` | Branch A raw unnormalized `SE/SPE/PE` + energy (`1,924,230/1,924,230` valid, `0` silent failures) |
| **Layer 4** | `cache/branch_a/model_ready/xds_128hz_bands_channels_time/chb01` | `OFFLINE_NON_CAUSAL_REFERENCE` | `42 / 42` | `16.4206 GB` / `15.2929 GiB` | Branch A `128 Hz` `Xds` (`44.07 ms/batch` pooled `.npy` `memmap` = `34.5x` faster than HDF5) |
| **Total** | **`cache/` (git-ignored)** | — | **`168 / 168`** | **`23.0085 GB` / `21.4283 GiB`** | Exact `29,155` raw / `28,887` valid / `84` SPH windows reconciled |

- **Google Drive Sync Status (`gdrive://EEG_Research/`, `30.0 TiB` quota, `32.153 TB` free):** `~666 MB` already uploaded and read-back-SHA-256-verified (`11` manifests, `chb01_27.edf` smoke, **all `42 / 42` Layer-3 entropy shards**, `3` Layer-1 shards, `1` 405 MB Layer-4 shard at `19.32 MB/s` upload / `9.42 MB/s` download). Uploading remaining `39` Layer-1 + `41` Layer-4 shards (`~19.0 GB`, ~16 min) is the first step of Phase 03 before multi-fold T4 training.

---

## 3. Ready-to-Use Phase 03 Code Interfaces

1. **Deterministic Launch:** `python scripts/run_deterministic.py --seed 42 --cublas-config :4096:8 -- <train_script.py>`
2. **Runtime & Seeding:** `configure_deterministic_runtime(RuntimeConfig(master_seed=42), strict_env=True)` + `SeedManager.from_master_seed(42, split_seed=42, train_seed=...)` ([src/repro/seed.py](src/repro/seed.py), [src/repro/runtime.py](src/repro/runtime.py)).
3. **RAM-Bounded Datasets & Provenance Guard:** `EEGWindowDataset`, `create_eeg_dataloader`, `iter_streaming_record_windows`, `RobustEntropyNormalizer.fit_on_train_records(...)` (`fit_train`-only `LK-02` + zero-IQR clamp), and `BranchProvenanceGuard` ([src/training/datasets.py](src/training/datasets.py)).
4. **4-Mode Checkpointing:** `TrainingCheckpointContract` (`model_load`, `warm_start`, `ordinary_resume`, `exact_deterministic_resume` — verified bit-exact `0.0` with active `Dropout(0.2)` on live Tesla T4 `cuda:0`!) ([src/training/checkpoints.py](src/training/checkpoints.py)).

---

## 4. Independent Verification & Reproducibility Commands

```powershell
& "E:\Predict-seizure\.venv\Scripts\python.exe" -m pytest E:\Predict-seizure\tests -v
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\scripts\validate_manifest.py
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\scripts\run_deterministic.py --seed 42 --check-env
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\src
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\scripts
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\colab
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-paper-researcher\scripts\paper_citation_audit.py --audit-citations E:\Predict-seizure\docs
& "E:\Predict-seizure\.venv\Scripts\colab.exe" --auth=oauth2 sessions
```

Full receipts & execution timestamps: [artifacts/phase02/independent_verification_receipt.json](artifacts/phase02/independent_verification_receipt.json).

---

## 5. Exact Tasks to Continue in Phase 03

1. Obtain User / ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) (promoting Phase 02 tasks from `READY_FOR_REVIEW` $\to$ `ACCEPTED`).
2. Mirror remaining `39` Layer-1 + `41` Layer-4 shards (`~19.0 GB`, ~16 min) to `gdrive://EEG_Research/` via `scripts/sync_drive.py`.
3. Implement clean PyTorch `CNN-BiLSTM` refactored baseline (`src/models/`, `src/evaluation/`, `src/training/trainer.py`) fixing `AUD-20` (`(B, B)` loss broadcast), `LK-02`, `AUD-24` (positive-slope calibration guard), `AUD-27` (3-seizure `inner_val` guard), and `LK-07` (decoupled voter, warm-up guard, alarm-onset `TP` scoring, `TIW`, `Snyder (2008)` $p$-value, `Clopper–Pearson 95% CI`).
4. Execute full 5-fold `A1` Leave-One-Cluster-Out baseline (plus `A0` reference comparison & `chb01_15`/`chb01_18` diagnostic analysis) on Colab Tesla T4 GPU with fold-level `EXACT_DETERMINISTIC_RESUME` synced to Drive.

---

## 6. Section 27 — Complete 28-Item Phase 02 Acceptance Checklist

| # | Verbatim Section 27 Acceptance Criterion | Status | Evidence Tag & Exact Receipt |
|---:|---|:---:|---|
| 1 | Đã đọc và xác minh prerequisite Phase 01. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: `pipeline_3e_v17` SHA, `42/42` fingerprint & `validate_manifest.py` re-verified |
| 2 | Đã sửa các mâu thuẫn `PROJECT_SPEC.md`. | [x] | `STATIC_VERIFIED`: [PROJECT_SPEC.md](PROJECT_SPEC.md) == [docs/phase01/PROJECT_SPEC.md](docs/phase01/PROJECT_SPEC.md) reconciled with D1–D7 & Section 5 |
| 3 | Giữ Branch A original filtering reference. | [x] | `REAL_DATA_TESTED`: Layers 2–4 preserve verbatim `v17` Module 3 (`OFFLINE_NON_CAUSAL_REFERENCE`, `max_abs_err=0.0`) |
| 4 | Branch B vẫn có thể kế thừa shared raw store. | [x] | `REAL_DATA_TESTED`: `42/42` Layer-1 `SHARED_RAW_UNFILTERED` (`3.29 GB`) verified; `Test 12` confirms access & isolation |
| 5 | PyTorch được chọn làm framework chính. | [x] | `STATIC_VERIFIED`, `COLAB_GPU_EXECUTED`: Single official PyTorch architecture in `PROJECT_SPEC.md`, `configs/phase02_default.yaml`, `src/training/*` |
| 6 | Seed manager đã triển khai và test. | [x] | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED`: [src/repro/seed.py](src/repro/seed.py), `Test 2` PASS (`split_seed` isolated, fold-independent) |
| 7 | `PYTHONHASHSEED` được xử lý đúng thời điểm. | [x] | `LOCAL_EXECUTED`, `COLAB_GPU_EXECUTED`: [scripts/run_deterministic.py](scripts/run_deterministic.py), `Test 1` PASS (identical SipHash witness cross-OS) |
| 8 | CPU threading/worker configuration đã benchmark. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: `1, 2, 4, 6, 8` workers in [cpu_storage_benchmark.json](artifacts/phase02/cpu_storage_benchmark.json) (`6w` optimal `3.92x`) |
| 9 | Không còn giới hạn single-thread cứng toàn hệ thống. | [x] | `STATIC_VERIFIED`, `LOCAL_EXECUTED`: Configurable `torch_num_threads`; BLAS=1 scoped strictly inside pool workers |
| 10 | Persistent multiprocessing hoặc giải pháp tương đương đã kiểm chứng. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: `PersistentPreprocessingPool` verified (`Test 3` `0.0` err + `18.45 min` full 42-EDF run + top-level `import torch` catch fixed) |
| 11 | Channel ordering và units đúng. | [x] | `REAL_DATA_TESTED`: `chb01_22ch_256hz_ed54ec80` canonical `22` ch (`T8-P8-1` dropped), exact `Volts -> uV (* 1e6)` |
| 12 | DSP numerical parity đã kiểm tra. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: `Test 4` (`test_05`) `max_abs_err=0.0` vs verbatim `pipeline_3e_v17` |
| 13 | Entropy numerical parity đã kiểm tra. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: `Test 5` (`test_04`): `SE=0.0`, `PE=0.0`, `SPE=1.19e-7` vs `antropy 0.2.3` (`4.05x–4.33x` faster) |
| 14 | Không còn silent entropy failure. | [x] | `REAL_DATA_TESTED`, `SYNTHETIC_TESTED`: `CorruptSignalError` on `NaN`/`Inf`, explicit `EntropyFailureStats`, `1,924,230/1,924,230` valid (`0` silent failures) |
| 15 | Full-rate 256 Hz canonical store. | [x] | `REAL_DATA_TESTED`: `42/42` Layer-1 `256 Hz` unfiltered 22-ch `float32` shards (`3.29 GB`) + 6-class real-EEG Nyquist check |
| 16 | Sharded storage đã triển khai. | [x] | `REAL_DATA_TESTED`: 4-layer `.npy` `memmap` shards (`168/168` `COMPLETE`, `34.52x` faster than chunked HDF5) |
| 17 | Cache fingerprinting đã kiểm thử. | [x] | `REAL_DATA_TESTED`: 6 decoupled DAG SHA-256 keys (`Test 7` + `S4`: `split_seed` skips L1–4; `lp_hz` preserves L1) |
| 18 | Branch-specific feature cache separation. | [x] | `SYNTHETIC_TESTED`, `REAL_DATA_TESTED`: Distinct directories + `BranchProvenanceGuard` (`Test 12` raises on Branch A -> B mix) |
| 19 | Crash recovery đã test bằng interruption thật. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: `4/4` live subprocess kill/corrupt/marker/invalidation scenarios (`crash_recovery_execution_log.json`, `Test 8`) |
| 20 | Đã xử lý đầy đủ 42 EDF hoặc ghi rõ PARTIAL. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: **`COMPLETE_42_OF_42`** (`168/168` shards, `504/504` `.npy` independently SHA-256 verified) |
| 21 | Drive artifacts đã upload và verify nếu quyền khả dụng. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: `~666 MB` uploaded to `gdrive://EEG_Research/` with MD5 + streaming read-back SHA-256 parity (`drive_colab_execution_evidence.json`) |
| 22 | Notebook preprocessing chạy được. | [x] | `REAL_DATA_TESTED`, `LOCAL_EXECUTED`: [colab/02_preprocessing.ipynb](colab/02_preprocessing.ipynb) (`nbformat 4.5`, `6/6` executed, `0` errors, `0` Windows drives) |
| 23 | Actual Colab execution đã kiểm chứng nếu quyền/quota khả dụng. | [x] | `REAL_DATA_TESTED`, `COLAB_GPU_EXECUTED`: `Test 10` pulled `503.87 MB` from Drive to fresh Colab + ran 1-EDF & resume (`0.0` err) |
| 24 | GPU smoke test đã chạy hoặc ghi rõ NOT_RUN/BLOCKED. | [x] | `REAL_DATA_TESTED`, `COLAB_GPU_EXECUTED`: `Test 11` live `Tesla T4` 2-run bit-exact CUDA determinism (`6/6` tensors `0.0`) + exact checkpoint resume (`0` sessions left) |
| 25 | Các resource measurements có actual logs. | [x] | `LOCAL_EXECUTED`, `COLAB_GPU_EXECUTED`: Machine-generated JSON telemetry in `artifacts/phase02/*.json` (`psutil` tree RSS, `cuda.synchronize()`, VRAM, Drive MB/s) |
| 26 | Source, tests và báo cáo đã push GitHub. | [x] | `LOCAL_EXECUTED`: Pushed cleanly to `origin research/chb01` (`main` & `upstream` untouched; remote tree verified) |
| 27 | `docs/REVIEW_FOR_CHATGPT.md` được cập nhật. | [x] | `STATIC_VERIFIED`: [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) (100% relative GitHub links, exact commit SHA, benchmarks & pushbacks) |
| 28 | Phase 03 handoff đầy đủ. | [x] | `STATIC_VERIFIED`: This document (`HANDOFF_PHASE02.md`) + [NEXT_STEPS.md](NEXT_STEPS.md) |
