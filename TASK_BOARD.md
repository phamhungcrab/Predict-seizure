# TASK_BOARD.md — Phase 01–06 Research & Engineering Task Board

> **Allowed Task States (Section 22):** `BACKLOG`, `INVESTIGATING`, `VERIFIED`, `IMPLEMENTING`, `IMPLEMENTED`, `TESTED`, `BLOCKED`, `WAITING_FOR_AUTHORIZATION`, `READY_FOR_REVIEW`, `ACCEPTED`.  
> **Governance Rule:** Only the User or authorized external review process may mark a task `ACCEPTED`. All completed & verified Phase 01 tasks are capped at **`READY_FOR_REVIEW`** (with sub-verification status noted).

---

## Phase 01 — Scientific Audit & Dataset Engineering (`READY_FOR_REVIEW`)

| Task ID | Task Description | Owner Role | State | Key Artifacts & Verification Receipt |
| :--- | :--- | :--- | :---: | :--- |
| **P01.00** | Master Spec (`PROJECT_SPEC.md`), Git History & DOCX Forensic Audit | `source-auditor` (Neon) | `READY_FOR_REVIEW` | [PROJECT_SPEC.md](file:///e:/Predict-seizure/PROJECT_SPEC.md), [SOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/SOURCE_AUDIT.md) (DOCX 29-EDF proof) |
| **P01.01** | Full Module 1–11 Source Audit of `pipeline_3e_v17` (`AUD-01..AUD-31`) | `source-auditor` (Neon) | `READY_FOR_REVIEW` | [SOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/SOURCE_AUDIT.md) (TF `2.21.0` `AUD-20` verified) |
| **P01.02** | Official `chb01` 42-EDF Acquisition, SHA-256 Parity & Binary/MNE Integrity Audit | `data-architect` + `dataset-ops` | `READY_FOR_REVIEW` | `data_manifests/chb01_*`, [DATASET_INTEGRITY_REPORT.md](file:///e:/Predict-seizure/docs/phase01/DATASET_INTEGRITY_REPORT.md) (`42/42` upstream match) |
| **P01.03** | 42-EDF Channel Mapping & Empirical `T8-P8` / `T7-P7`–`P7-T7` Signal Audit | `data-architect` + `dataset-ops` | `READY_FOR_REVIEW` | [chb01_channel_mapping.csv](file:///e:/Predict-seizure/data_manifests/chb01_channel_mapping.csv), [chb01_duplicate_channels_t8_p8.json](file:///e:/Predict-seizure/artifacts/phase01/chb01_duplicate_channels_t8_p8.json) (`test_channel_mapping.py` 5/5) |
| **P01.04** | Patient-Level Wall-Clock Timeline & Midnight Rollover Reconstruction | `data-architect` + `dataset-ops` | `READY_FOR_REVIEW` | [src/data/timeline.py](file:///e:/Predict-seizure/src/data/timeline.py), [chb01_patient_timeline.csv](file:///e:/Predict-seizure/artifacts/phase01/chb01_patient_timeline.csv) (`test_timeline.py` 3/3) |
| **P01.05** | Recording Gaps Audit & Forensic `chb01_20` $\to$ `243 s` $\to$ `chb01_21` Investigation | `dataset-ops` (Carbon) | `READY_FOR_REVIEW` | [CHB01_SEIZURE_COVERAGE.md](file:///e:/Predict-seizure/docs/phase01/CHB01_SEIZURE_COVERAGE.md), `artifacts/phase01/figures/chb01_20_21_*` |
| **P01.06** | All 7 Seizure Events × 6 SOPs (`600..3000 s`) Coverage & Cluster Collision Audit | `dataset-ops` (Carbon) | `READY_FOR_REVIEW` | [chb01_seizure_coverage_by_sop.csv](file:///e:/Predict-seizure/artifacts/phase01/chb01_seizure_coverage_by_sop.csv), [inspect_events.py](file:///e:/Predict-seizure/scripts/inspect_events.py) |
| **P01.07** | Labeling Boundaries (11 Cases) & `Adaptive SOP` Dead-Code / `LK-01` Audit | `source-auditor` + `data-architect` | `READY_FOR_REVIEW` | [LABELING_AND_SPLIT_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/LABELING_AND_SPLIT_AUDIT.md), [test_label_boundaries.py](file:///e:/Predict-seizure/tests/test_label_boundaries.py) (2/2) |
| **P01.08** | LOSO 15-Axis Leakage Audit, `A0`/`A1` Split Manifests & Overlap Validator | `source-auditor` + `data-architect` + `dataset-ops` | `READY_FOR_REVIEW` | [src/data/splits.py](file:///e:/Predict-seizure/src/data/splits.py), `chb01_split_manifest_{A0,A1}.json`, [test_split_integrity.py](file:///e:/Predict-seizure/tests/test_split_integrity.py) (4/4) |
| **P01.09** | Look-Ahead Leakage Synthetic Experiment (`Case 1/2/3`) & Branch B Causal Spec | `source-auditor` (Neon) | `READY_FOR_REVIEW` | [BRANCH_B_CAUSAL_REQUIREMENTS.md](file:///e:/Predict-seizure/docs/phase01/BRANCH_B_CAUSAL_REQUIREMENTS.md), [test_future_dependency.py](file:///e:/Predict-seizure/tests/test_future_dependency.py) (5/5) |
| **P01.10** | Stage-by-Stage CPU/GPU Audit & Deterministic CPU Microbenchmarks | `env-perf-ops` (Carbon) | `READY_FOR_REVIEW` | [audit_resources.py](file:///e:/Predict-seizure/scripts/audit_resources.py), [environment_and_benchmark.json](file:///e:/Predict-seizure/artifacts/phase01/environment_and_benchmark.json) |
| **P01.11** | Exact 42-EDF Disk / System RAM / GPU VRAM Sizing & 9×10 Storage Architecture | `env-perf-ops` (Carbon) | `READY_FOR_REVIEW` | [CPU_GPU_RESOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/CPU_GPU_RESOURCE_AUDIT.md) (`C=22` & `C=23`, `GB` & `GiB`) |
| **P01.12** | Full-Rate `256 Hz` vs `200 Hz` vs `128 Hz` Gamma Aliasing & 7-Concept Taxonomy | `research-theory` (Neon) | `READY_FOR_REVIEW` | [SAMPLING_RATE_RESEARCH.md](file:///e:/Predict-seizure/docs/phase01/SAMPLING_RATE_RESEARCH.md), `sampling_rate_freq_response.{json,png}` |
| **P01.13** | Versioned Shared Data Contract (`v1.0.0`) Supporting Branch A/B & TF/PyTorch | `data-architect` (Neon) | `READY_FOR_REVIEW` | [src/data/schema.py](file:///e:/Predict-seizure/src/data/schema.py), [DATA_CONTRACT.md](file:///e:/Predict-seizure/docs/phase01/DATA_CONTRACT.md) |
| **P01.14** | Local Workstation, Google Colab CPU-Only Live Probe & Drive Audit | `env-perf-ops` (Carbon) | `READY_FOR_REVIEW` | [CPU_GPU_RESOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/CPU_GPU_RESOURCE_AUDIT.md) (`0` active sessions, `0` GPU opened) |
| **P01.15** | Grounded Literature Verification (5 Starters + 11 Pillars + 2023–2026) & Vietnamese Textbook | `research-theory` (Neon) | `READY_FOR_REVIEW` | [RESEARCH_REFERENCES.md](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md), [THEORY_AND_EXPLANATION.md](file:///e:/Predict-seizure/docs/phase01/THEORY_AND_EXPLANATION.md) |
| **P01.16** | Portable Executed Dataset Audit Notebook (`nbformat 4.5`) | `dataset-ops` (Carbon) | `READY_FOR_REVIEW` | [01_dataset_audit.ipynb](file:///e:/Predict-seizure/colab/01_dataset_audit.ipynb) (`6/6` executed, `0` Windows drives) |
| **P01.17** | End-to-End Integration Audit, `TEST_RESULTS.md`, 15-Q `REVIEW_FOR_CHATGPT.md` & Handoff | `lead-verifier` (Neon) | `READY_FOR_REVIEW` | [TEST_RESULTS.md](file:///e:/Predict-seizure/docs/phase01/TEST_RESULTS.md), [REVIEW_FOR_CHATGPT.md](file:///e:/Predict-seizure/docs/phase01/REVIEW_FOR_CHATGPT.md), [HANDOFF_PHASE01.md](file:///e:/Predict-seizure/HANDOFF_PHASE01.md) |

---

## Phases 02–06 Roadmap Backlog

| Task ID | Phase | Task Description | State | Blocking Dependency |
| :--- | :---: | :--- | :---: | :--- |
| **P02.01** | Phase 02 | Approve Phase 01 review & lock 7 open decisions (`REVIEW_FOR_CHATGPT.md` Q15) | `WAITING_FOR_AUTHORIZATION` | User & ChatGPT Sign-Off |
| **P02.02** | Phase 02 | Build 42-shard raw canonical `22`-ch $\mu\text{V}$ `float32` store (`3.29 GB`) + persistent 8-worker `SE/SPE/PE` (`7.63 MB`) + log-band-power (`12.71 MB`) | `BACKLOG` | `P02.01` |
| **P02.03** | Phase 02 | Implement fixed modular Branch A training engine (`AUD-20` loss fix, `LK-02` `fit_train`-only scaler, `Case 2` / `60 Hz` notch, `LK-07` decoupled voter, `Snyder p` + `TIW` + `Clopper-Pearson CI`, atomic fold resume) | `BACKLOG` | `P02.01`, `P02.02` |
| **P02.04** | Phase 02 | Execute controlled `CNN-BiLSTM` 42-EDF baseline & bug-fix ablation ladder on Colab GPU (`T4`/`L4`) | `BACKLOG` | `P02.03` |
| **P03.01** | Phase 03 | Implement & benchmark Branch A Models 2–4 (`Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`) on native `256 Hz` vs `128 Hz` + `LK-05` circadian features & `chb01_15/18` failure-mode audit | `BACKLOG` | Phase 02 Exit Gate |
| **P04.01** | Phase 04 | Validation-only calibration (`Temperature` / positive-slope `Platt`), AR(1) $n_{\text{eff}}$ LTT / episode-FAR thresholding, decoupled Firing Power / EWMA hysteresis, and `Snyder` chance testing across all 4 Branch A models | `BACKLOG` | Phase 03 Exit Gate |
| **P05.01** | Phase 05 | Implement Branch B causal real-time `256 Hz` streaming (`sosfilt(zi)` + gap resets + causal `TCN`/`GRU`), verify `max_abs_diff == 0.0` end-to-end, benchmark latency (`< 50 ms` GPU / `< 250 ms` CPU), and build Branch A vs B Pareto table | `BACKLOG` | Phase 04 Exit Gate |
| **P06.01** | Phase 06 | Multi-patient generalization validation (`chb02` 3-seizure stress test + multi-patient CHB-MIT cohort), final reproducibility package & publication manuscript | `BACKLOG` | Phase 05 Exit Gate |
