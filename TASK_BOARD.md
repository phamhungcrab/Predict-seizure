# TASK_BOARD.md — Phase 01–06 Research & Engineering Task Board

> **Allowed Task States:** `BACKLOG`, `INVESTIGATING`, `VERIFIED`, `IMPLEMENTING`, `IMPLEMENTED`, `TESTED`, `BLOCKED`, `WAITING_FOR_AUTHORIZATION`, `READY_FOR_REVIEW`, `ACCEPTED`.  
> **Governance Rule:** Only the User or authorized external review process may promote tasks to `ACCEPTED`. All completed & verified Phase 01–02 tasks below are strictly capped at **`READY_FOR_REVIEW`**.

---

## Phase 01 — Scientific Audit & Dataset Engineering (Prerequisites Re-Verified in Phase 02)

| Task ID | Summary | Owner | State | Key Receipt |
| :--- | :--- | :--- | :---: | :--- |
| **P01.00–P01.17** | Full `pipeline_3e_v17` audit, 42-EDF PhysioNet SHA-256 verification, `DATA_CONTRACT v1.0.0`, timeline/gaps/`chb01_21`/7-event SOP coverage, `A0`/`A1` splits, look-ahead tests, literature & textbook | Swarm (Phase 01) | `READY_FOR_REVIEW` | [docs/PHASE01_REPORT.md](docs/PHASE01_REPORT.md) (pushed in Milestone 1 `1d12d57`) |

---

## Phase 02 — Reproducible Preprocessing, 4-Layer Sharded Storage & Colab GPU Verification (`READY_FOR_REVIEW`)

| Task ID | Task Description | Owner Role | State | Evidence Tag & Key Receipt |
| :--- | :--- | :--- | :---: | :--- |
| **P02.00** | Phase 01 Prerequisite Re-Verification, Spec Reconciliation (`D1–D7` & Section 5), `.gitignore` Hardening & Milestone 1 Push (`research/chb01`) | `source-auditor` + `dataset-ops` + `lead-verifier` | `READY_FOR_REVIEW` | `STATIC_VERIFIED`, `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [PROJECT_SPEC.md](PROJECT_SPEC.md), Milestone 1 `1d12d57` |
| **P02.01** | Centralized Seed Manager (`BLAKE2b-128` + `SeedSequence`, decoupled `split_seed`/`train_seed`, fold-independent, stateless augmentation) | `source-auditor` (Neon) | `READY_FOR_REVIEW` | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED` — [src/repro/seed.py](src/repro/seed.py) (`Test 2` PASS) |
| **P02.02** | Cross-Platform Pre-Launch Determinism Wrapper (`PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) & PyTorch Runtime Config | `source-auditor` (Neon) | `READY_FOR_REVIEW` | `LOCAL_EXECUTED`, `COLAB_GPU_EXECUTED` — [scripts/run_deterministic.py](scripts/run_deterministic.py), [src/repro/runtime.py](src/repro/runtime.py) (`Test 1` PASS) |
| **P02.03** | Persistent Multi-Worker Pool & `1, 2, 4, 6, 8`-Worker Scaling Benchmark (`i7-10870H`, process-tree RSS, bit-exact parity) | `data-architect` + `dataset-ops` | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [src/preprocessing/pipeline.py](src/preprocessing/pipeline.py), [cpu_storage_benchmark.json](artifacts/phase02/cpu_storage_benchmark.json) (`6w` optimal `3.92x`) |
| **P02.04** | Verbatim Branch A `OFFLINE_NON_CAUSAL_REFERENCE` DSP Parity Harness (`pipeline_3e_v17` Module 3) | `data-architect` (Neon) | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [src/preprocessing/dsp_parity.py](src/preprocessing/dsp_parity.py) (`Test 4` `max_abs_err=0.0`) |
| **P02.05** | 4-Layer Sharded Storage (`.npy` `memmap` vs Chunked `HDF5` End-to-End `B=64` Materialization Benchmark) | `data-architect` + `dataset-ops` | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [src/preprocessing/storage.py](src/preprocessing/storage.py) (`44.07 ms` vs `1,521.50 ms` = `34.52x`) |
| **P02.06** | Layer-1 Shared Raw `256 Hz` (`3.29 GB`) + Branch A Layers 2–4 (`Xds` `16.42 GB` vs On-the-Fly `30.56x` Speedup) | `data-architect` + `dataset-ops` | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [cache_artifact_index.json](artifacts/phase02/cache_artifact_index.json) (`168/168` shards `23.01 GB`) |
| **P02.07** | Fast Numba Sorted-Sweep `SE`/`PE` + Batched FFT `SPE` Engine (`4.05x–4.33x` Speedup, Zero Silent Failures) | `data-architect` (Neon) | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [src/preprocessing/entropy.py](src/preprocessing/entropy.py) (`Test 5`: `SE=0.0`, `PE=0.0`, `SPE=1.19e-7`) |
| **P02.08** | 6-Class Real-EEG `chb01` Sampling-Rate, Aliasing (`32.84%`) & Linear Patch Rank Re-Verification | `research-theory` (Neon) | `READY_FOR_REVIEW` | `SYNTHETIC_TESTED`, `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [sampling_rate_real_eeg_verification.json](artifacts/phase02/sampling_rate_real_eeg_verification.json) |
| **P02.09** | Atomic Crash Recovery & 4-Scenario Live Subprocess Kill/Corrupt/Marker/Invalidation Suite | `data-architect` + `dataset-ops` | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [crash_recovery_execution_log.json](artifacts/phase02/crash_recovery_execution_log.json) (`4/4` PASS, `Test 8`) |
| **P02.10** | 6 Decoupled DAG SHA-256 Cache Fingerprints (Git SHA Provenance-Only) | `data-architect` (Neon) | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [src/preprocessing/fingerprints.py](src/preprocessing/fingerprints.py) (`Test 7` PASS) |
| **P02.11** | Live Google Drive v3 (`drive.file`) Multi-Shard Sync (`~666 MB`, MD5 + Streaming Read-Back SHA-256 Verified) | `env-perf-ops` (Carbon) | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [src/preprocessing/drive_sync.py](src/preprocessing/drive_sync.py), [drive_colab_execution_evidence.json](artifacts/phase02/drive_colab_execution_evidence.json) |
| **P02.12** | Portable `colab/02_preprocessing.ipynb` + Live Colab Tesla T4 GPU Tests 10 & 11 (`0` Active Sessions Remaining) | `env-perf-ops` (Carbon) | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `COLAB_GPU_EXECUTED` — [colab/02_preprocessing.ipynb](colab/02_preprocessing.ipynb), [colab_gpu_repro_smoke_evidence.json](artifacts/phase02/colab_gpu_repro_smoke_evidence.json) |
| **P02.13** | Exact Local & Colab GPU Dependency Locks + Default YAML Config | `research-theory` + `env-perf-ops` | `READY_FOR_REVIEW` | `LOCAL_EXECUTED`, `COLAB_GPU_EXECUTED` — [configs/phase02_default.yaml](configs/phase02_default.yaml), [requirements-lock-windows-cpu.txt](requirements-lock-windows-cpu.txt), [requirements-lock-colab-gpu.txt](requirements-lock-colab-gpu.txt) |
| **P02.14** | Full 42-EDF `chb01` 4-Layer Production Preprocessing (`168 / 168` Shards, `1,924,230 / 1,924,230` Valid Entropy) | `dataset-ops` (Carbon) | `READY_FOR_REVIEW` | `REAL_DATA_TESTED`, `LOCAL_EXECUTED` — [full_chb01_preprocessing_summary.json](artifacts/phase02/full_chb01_preprocessing_summary.json) (`18.45 min`, `4.36 GiB` peak RSS) |
| **P02.15–P02.16** | Independent Fresh-Process Verification (`40/40` `pytest`, `504/504` Disk `.npy` SHA-256, `eeg_ai_audit`, `paper_citation_audit`) | `lead-verifier` (Neon) | `READY_FOR_REVIEW` | `STATIC_VERIFIED`, `SYNTHETIC_TESTED`, `REAL_DATA_TESTED`, `LOCAL_EXECUTED`, `COLAB_GPU_EXECUTED` — [independent_verification_receipt.json](artifacts/phase02/independent_verification_receipt.json) |
| **P02.17** | Phase 03–06 PyTorch `EEGWindowDataset`, `fit_train` `RobustEntropyNormalizer`, `BranchProvenanceGuard` & 4-Mode `TrainingCheckpointContract` | `source-auditor` (Neon) | `READY_FOR_REVIEW` | `SYNTHETIC_TESTED`, `LOCAL_EXECUTED`, `COLAB_GPU_EXECUTED` — [src/training/datasets.py](src/training/datasets.py), [src/training/checkpoints.py](src/training/checkpoints.py) (`Tests 9, 12, 13` + T4 exact resume PASS) |
| **P02.18** | Streamlined Top-Level Docs (`PHASE01_REPORT`, `PHASE02_REPORT`, `RESEARCH_REFERENCES`, `REVIEW_FOR_CHATGPT`), Handoff & Final GitHub Push (`research/chb01`) | `research-theory` + `lead-verifier` | `READY_FOR_REVIEW` | `STATIC_VERIFIED`, `LOCAL_EXECUTED` — [docs/PHASE02_REPORT.md](docs/PHASE02_REPORT.md), [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md), [HANDOFF_PHASE02.md](HANDOFF_PHASE02.md) |

---

## Phases 03–06 Roadmap Backlog

| Task ID | Phase | Task Description | State | Blocking Dependency |
| :--- | :---: | :--- | :---: | :--- |
| **P03.00** | Phase 03 | Review & accept Phase 02 deliverables (`docs/REVIEW_FOR_CHATGPT.md`), then sync remaining 39 Layer-1 + 41 Layer-4 shards (`~19.0 GB`, ~16 min) to `gdrive://EEG_Research/` | `WAITING_FOR_AUTHORIZATION` | User & ChatGPT Sign-Off |
| **P03.01** | Phase 03 | Implement PyTorch refactored `CNN-BiLSTM` baseline fixing `AUD-20` `(B, B)` loss broadcast, `LK-02` `fit_train` normalizer, `AUD-27` 3-seizure guard, `LK-07` decoupled voter & alarm-onset scoring, `TIW` + `Snyder (2008)` $p$-value + `Clopper–Pearson 95% CI` | `BACKLOG` | `P03.00` |
| **P03.02** | Phase 03 | Execute controlled 5-fold `A1` (`chb01` 42 EDFs) baseline & bug-fix ablation ladder on Colab Tesla T4 GPU with `TrainingCheckpointContract` fold resume | `BACKLOG` | `P03.01` |
| **P04.01** | Phase 04 | Validation-only probability calibration (`Platt` positive-slope guard vs `Temperature Scaling`), distinct `APT` vs `LTT` thresholding (respecting Decision D5), and decoupled Firing Power / EWMA hysteresis optimization | `BACKLOG` | Phase 03 Exit Gate |
| **P05.01** | Phase 05 | Full Branch A 4-model comparative suite (`CNN-BiLSTM`, `Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`), native `256 Hz` vs `128 Hz` ablation, `LK-05` circadian log-band-power, `SPH` supervision (`D3`), `post_ictal_s = 300 s` (`D4`), and `chb01_15/18` root-cause analysis | `BACKLOG` | Phase 04 Exit Gate |
| **P06.01** | Phase 06 | Branch B causal `256 Hz` real-time pipeline on shared Layer-1 raw store (`max_abs_diff == 0.0`), multi-patient generalization (`chb02+`), final reproducibility package & publication manuscript | `BACKLOG` | Phase 05 Exit Gate |
