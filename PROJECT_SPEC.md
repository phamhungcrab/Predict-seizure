# PROJECT_SPEC.md — Master Research Specification (Phases 01–06)

> **Status:** Active Master Specification (Updated for Phase 04 — Locked Clinical Evaluation Protocol, Disjoint Calibration, Strictly Separated `APT` vs `LTT` with $B_{\min}$ Fail-Closed Abstention, Decoupled 3-Threshold Alarm Policy & Fixed-SOP Episode-Onset Scoring)  
> **Legacy Reference:** `pipeline_3e_v17` blob SHA `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (strictly read-only)  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — **not** a certified medical device, clinical alarm system, or diagnostic tool.

---

## 1. Research Mission & Two-Branch Program

This project builds a reproducible, modular, patient-specific epileptic seizure prediction research platform on scalp EEG (`CHB-MIT`), refactored from the legacy monolith `pipeline_3e_v17` into two rigorously segregated scientific branches sharing one versioned data contract (`DATA_CONTRACT_VERSION = 1.0.0`), one **Layer-1 canonical raw 256 Hz EEG store**, and **ONE official GPU-reproducible PyTorch execution architecture**:

### Branch A — Offline High-Accuracy Research (4 Primary Architectures + Reference Config)
Evaluates **four primary neural architectures** under identical splits, preprocessing provenance, shared 23-column chronological prediction outputs, and clinical event-level evaluation (`APT` and `LTT` strictly separated as two distinct Phase 04 thresholding methods):
1. **Architecture 1 — `CNN-BiLSTM` (Refactored Baseline + Upstream-Aligned `A0` Reference Config):** Corrected PyTorch descendant of `pipeline_3e_v17` (fixing the `AUD-20` `(B,1)*(B,)->(B,B)` loss broadcasting defect, `LK-02` `inner_val` entropy stat leakage, coupled `thr_on` Firing Power defect, and missing positive-slope Platt guard) retaining dual-branch temporal + entropy fusion.
   - **Primary `A1` Config (`configs/phase03_cnn_bilstm.yaml`):** 5-fold timeline-aware cross-file protocol (`chb01_split_manifest_A1.json`), `epoch_resampled_2to1`, `aug_v1_xds_post_decimate`, `sph_mode="exclude"`.
   - **Upstream-Aligned `A0` Reference Config (`configs/phase03_cnn_bilstm_a0_reference.yaml`, `architecture_slot: 1`):** Explicitly framed as an **`upstream_aligned_pytorch_reference_not_exact_legacy_reproduction`** configuration of Architecture 1 (**NOT** a 5th Branch A architecture and **NOT** an exact TF legacy reproduction) — aligning file-local `A0` 7-fold LOSO, `128 Hz` Module 3 offline filtering, `sph_mode="countdown"`, `static_v17_2to1`, `aug_v0_v17_reference_128hz`, and `30` epochs while strictly preserving all verified PyTorch bug fixes (`AUD-20`, `LK-02`, 4-role disjointness, `SeedManager`).
2. **Architecture 2 — `Multi-scale CNN-TCN`:** Multi-receptive-field depthwise/dilated temporal convolutional network capturing transient pre-ictal waveforms and multi-second rhythmic modulation without recurrent sequential bottlenecks.
3. **Architecture 3 — `CNN-Temporal Transformer`:** Convolutional local stem feeding multi-head self-attention with positional encoding over temporal tokens to model long-range intra-window dependencies and cross-band interactions.
4. **Architecture 4 — `Lightweight EEG ViT` (Spectro-Temporal Patch Transformer):** Compact Vision-Transformer-style encoder over multi-band / time-frequency EEG patches constrained to low parameter budgets (`~50K–300K` params) suited to patient-specific few-seizure regimes (`<= 7` seizures/patient).
- **Candidate Replacement Rule:** Branch A remains capped at **4 primary architecture slots**. If a candidate architecture (Slots 2–4) fails feasibility, numerical stability, overfitting/parameter-budget, or Colab runtime-budget gates during Phase 05, it may be replaced cleanly by a documented superior candidate within the same 4-slot budget without expanding uncontrolled model sprawl.

> **Mandatory Branch A Reference Preprocessing Provenance (`OFFLINE_NON_CAUSAL_REFERENCE`):**  
> To guarantee apples-to-apples scientific comparison against `pipeline_3e_v17` without silently confounding preprocessing changes with modeling/calibration changes, Branch A MUST preserve a reference preprocessing condition matching Module 3 of `pipeline_3e_v17` **verbatim**:
> - MNE full-EDF `0.5–70 Hz` bandpass (`firwin`, `phase="zero"`, `1,691` taps) + original `[50, 60] Hz` zero-phase notch (`1,691` taps), resampled to `256 Hz` only if `sfreq != 256`;
> - Original `10 s` / `5 s` sliding window extraction;
> - Raw entropy features (`SE`, `SPE`, `PE`) computed on the filtered broadband signal (NEVER globally normalized; Robust Median/IQR fitted strictly on `fit_train` per fold);
> - Window-local 5-band 4th-order Butterworth `sosfiltfilt` + per-window Z-score + `128 Hz` 41-tap Hamming FIR `resample_poly` decimation reference (`Xds`), alongside a `256 Hz` full-rate interface.
> - Every Layer-2 / Layer-3 / Layer-4 artifact derived from this reference preprocessing MUST carry explicit metadata `causality_tag = "OFFLINE_NON_CAUSAL_REFERENCE"` with documented `6.6016 s` (`1,690`-sample) future look-ahead (`AUD-10`). **This reference condition must NEVER be claimed to be leakage-free clinical real-time.**

### Branch B — Causal Real-Time 256 Hz Research (Phase 06 Look-Ahead Resolution)
Targets zero-lookahead online seizure prediction built on the shared **Layer-1 canonical raw 256 Hz EEG store** (`unfiltered 22-ch uV float32`, branch-neutral) and **inheriting Branch A's complete PyTorch reproducibility, split-reader, 9-axis identity, durable cloud-sync, training/inference, and Phase 04 clinical evaluator infrastructure**:
- **Shared Layer-1 Foundation, Strict Branch Isolation:** Branch B consumes ONLY branch-neutral Layer-1 raw canonical EEG or explicitly causal Layer-2+ caches (`causality_tag = "CAUSAL_ZERO_LOOKAHEAD"`). A hard **Branch Provenance Guard** rejects any attempt to feed `OFFLINE_NON_CAUSAL_REFERENCE` Branch A caches into Branch B consumers.
- **`256 Hz` Full-Rate Priority & Matched A/B Comparison:** Branch B prioritizes native **`256 Hz` full-rate signals without mandatory `128 Hz` downsampling** (avoiding the measured `32.84%` real-EEG Gamma aliasing in `58–64 Hz`), while running matched A/B comparisons against Branch A under identical `A1` splits, seeds, and Phase 04 clinical event-level metrics.
- **Causal Look-Ahead Resolution & Streaming Latency Verification (Phase 06):** Replaces full-EDF zero-phase MNE filtering with zero-lookahead DSP (`scipy.signal.sosfilt(..., zi=state)` stateful IIR bandpass + dataset-specific mains notch `60 Hz` for US/CHB-MIT, or strictly buffer-local causal/window-bounded preprocessing with explicit gap reset across recording gaps `> 1.5 * step_s`), enforced by a mandatory `max_abs_diff == 0.0` future-perturbation CI gate and explicit per-window end-to-end streaming latency profiling.
- **Model Architecture Scope:** A strictly causal neural architecture (e.g., causal dilated `TCN`, unidirectional `GRU`/`LSTM`) is **NOT mandatory** if a model predicts strictly after full window observation `[t - W, t]` with **exact `0.0` dependency on any sample strictly after decision time $t$** (`max_abs_diff == 0.0` for perturbations at $t' > t$). Stateful sample-by-sample causal streaming architectures remain an explicit high-value research track inside Phase 06 alongside buffer-causal zero-external-lookahead models.

---

## 2. Settled Engineering & Scientific Decisions (D1–D7)

| Decision | Settled Specification | Operational Rule |
|---|---|---|
| **D1 (Split Protocol)** | **Protocol `A1` (Timeline Cross-File, 5-Fold Leave-One-Cluster-Out)** is the primary protocol covering all 7 `chb01` seizures once in outer test (`{evt_01, evt_02}` grouped via `chb01_03.edf`; `{evt_03, evt_04}` grouped via `chb01_15.edf`; `chb01_17+18` and `chb01_20+21` bound as dependency groups). **Protocol `A0`** file-local metadata is retained for historical comparison. | File-level disjointness alone does **NOT** guarantee statistical independence across temporally adjacent recordings or shared sleep/vigilance states — never make false independence claims. |
| **D2 (DL Framework)** | **PyTorch** is the single primary deep-learning framework for all Phase 02–06 datasets, models, training, checkpoints, and GPU execution. | TensorFlow/Keras is retained **only** for legacy `pipeline_3e_v17` parity/comparison tests if needed; zero dual-framework production maintenance. |
| **D3 (SPH Policy)** | Preserve distinct window semantic classes (`sph`, `preictal`, `interictal`, `ictal`, `postictal` — retaining all `84` SPH windows on `chb01`) alongside reference continuous urgency countdown labels. | Configurable SPH training policy (`exclude` / `plateau` / `countdown`) is deferred to Phase 05 controlled ablations. |
| **D4 (Post-Ictal Buffer)** | Retain `post_ictal_s = 120 s` as the primary reference baseline (exact parity with `pipeline_3e_v17`). | Evaluate `post_ictal_s = 300 s` as a controlled ablation in Phase 05. |
| **D5 (Calibration & Thresholding)** | Keep **Adaptive Percentile Thresholding (`APT`)** and **Learn-Then-Test (`LTT`)** strictly distinct in Phase 04. | Explicitly enforce mathematical rigor: substituting effective sample size `n_eff` alone into Hoeffding–Bentkus does **NOT** guarantee finite-sample LTT validity under temporal dependence / mixing EEG series. |
| **D6 (Quantitative Targets)** | Preserve original quantitative research targets unchanged (Section 4 table below). | Always report clinical `TIW (%)`, `Snyder (2008)` chance-predictor $p$-value, and `Clopper-Pearson 95% CI` alongside all 5 targets. |
| **D7 (Phase 02 Execution Boundary)** | Phase 02 delivers **reproducibility infrastructure, 4-layer sharded preprocessing, full 42-EDF `chb01` cache, Drive sync, and a lightweight PyTorch Colab Tesla T4 GPU reproducibility smoke test ONLY**. | Full Branch A 4-model training & `pipeline_3e_v17` bug-fix ablation ladder executes in Phase 05; Branch B causal look-ahead fix executes in Phase 06. |

---

## 3. Dataset Scope & Generalizable Core Architecture

### Primary Benchmark Scope: `CHB-MIT / chb01` (Full 42 EDFs, 7 Seizures)
- **Verified Official Scope:** Complete **42 EDF recordings** (`chb01_01.edf`..`chb01_46.edf`, excluding upstream-absent `28, 35, 44, 45`), `1,719,412,736` bytes (`1.7194 GB` / `1.6013 GiB`), `100%` upstream PhysioNet `SHA256SUMS.txt` verified (`canonical fingerprint: 97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`), uniform `256.0 Hz`, `145,988.0 s` (`40.5522 h`) recorded across `163,977.0 s` (`45.5492 h`) wall-clock span (`17,989.0 s` inter-file gaps across 5 contiguous segments), `7` seizures (`29,155` raw sliding windows; `28,887` valid `label >= 0.0`; `268` excluded ictal/postictal; `84` SPH windows).
- **Canonical Channels (`C = 22`):** Empirical 42-EDF verification proved `T8-P8-0` (Ch 15) and `T8-P8-1` (Ch 23) are bit-for-bit identical (`0` LSB across `37,372,928` samples), reducing `23 -> 22` canonical channels (`chb01_22ch_256hz_ed54ec80`), with `T7-P7` (Ch 3) vs `P7-T7` (Ch 19) documented as `-1.0000000000`-correlated (`1 LSB` polarity inversion, rank `21`).
- **Forensic Correction of DOCX Historical Scope (`VERIFIED`):** DOCX historical metrics (`FAR = 0.410/h`, `24.4083 h`, `10 FA`) were proven to 3 decimal places to originate from a **29-EDF subset** (`chb01_01..chb01_30`), NOT full 42 EDFs (`37.3903 h`). DOCX metrics serve strictly as archival 29-EDF context.

### Generalizable Patient-Agnostic Core
All modules in `src/data/`, `src/repro/`, `src/preprocessing/`, `src/training/`, and `src/evaluation/` are strictly patient-, channel-, sampling-rate-, and event-agnostic (zero hardcoded `chb01`, `22`/`23`, `42`, `7`, or OS drive paths) so `chb02`–`chb24` (including 3-seizure patients) and external scalp/iEEG corpora (`Siena`, `TUH`, `EPILEPSIAE`) run purely via configuration.

---

## 4. Historical Reference vs. Quantitative Targets (D6 Unchanged)

| Metric | DOCX Historical Reference (`29-EDF` subset, `v16/v17` arch) | Project Target (Full `42-EDF` `chb01`, Fixed `SPH/SOP`) | Clinical & Statistical Interpretation |
|---|---:|---:|---|
| **Event Sensitivity** | `0.714` (`5/7` seizures; missed `chb01_15`, `chb01_18`) | **`>= 0.80`** (`>= 6/7` events) | Valid alarm onset inside `[onset - SOP, onset - SPH]` (`SPH = 60 s`) |
| **False Alarm Rate (`FAR`)** | `0.410 / h` (`10 FA / 24.41 h`) | **`<= 0.50 / h`** (on full 42 EDFs) | Distinct false-alarm episodes per continuous interictal hour |
| **Window `AUC-ROC`** | `0.792 ± 0.114` | **`>= 0.75`** (lower fold variance target) | Preictal vs. interictal discrimination across held-out outer-test folds |
| **Window `AUC-PR`** | `0.272 ± 0.146` | **`>= 0.50`** | Precision-Recall area; strictly compared only under identical fixed `SOP` |
| **Median Warning Time** | `570 s` (`~9.5 min`) | **`>= 120 s`** (strictly `>= SPH = 60 s`) | Remaining seconds before clinical seizure onset at valid alarm onset |
| **Time-in-Warning (`TIW`)** | *Not reported in DOCX / `v17`* | **Mandatory (`%` reported, minimize)** | Fraction of total interictal monitoring spent in active alarm state |
| **Chance Significance** | *Not reported in DOCX / `v17`* | **Snyder (2008) one-sided `p < 0.05`** | Proves sensitivity exceeds Poisson chance predictor at observed `FAR`/`TIW` |
| **Uncertainty Quantification** | *Not reported in DOCX / `v17`* | **Clopper-Pearson `95% CI` mandatory** | Exact binomial confidence interval on `k/7` event sensitivity |

---

## 5. Single Official Execution Architecture, Compute & 4-Layer Sharded Storage

### Single Official GPU-Reproducible Execution Architecture
This project maintains **EXACTLY ONE official execution architecture**: a single **GPU-reproducible PyTorch research pipeline** launched deterministically (`scripts/run_deterministic.py` setting `PYTHONHASHSEED` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` **before** Python interpreter startup, plus `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark=False`, `cudnn.deterministic=True`, `allow_tf32=False`, centralized `SeedSequence` + SHA-256/BLAKE2b 128-bit domain RNG streams, and configurable CPU worker pools without global 1-thread choking). All multi-profile execution modes are **eliminated**.

### Compute Policy (Colab-First Protecting User Laptop) & Durable Cloud Execution
- **Protect User Laptop (Hard Operational Rule):** All heavy GPU/DataLoader benchmarks, multi-epoch training, full-fold sweeps, and inference streaming execute on **Google Colab GPU (`Tesla T4` / `L4`)** reading staged shards from local `/content/cache_ssd/`. The local Windows workstation runs **only** lightweight unit/contract tests, static AST/citation audits, and Git/Drive orchestration.
- **In-Loop Periodic Durable Sync & Intra-Loop Deadlines (`src/training/cloud_sync.py`, `src/training/identity.py`):** Every training and inference loop syncs verified checkpoints (`>= 2` retained remote generations, post-upload SHA-256 verified, manifests committed LAST) and per-record inference chunks periodically to Google Drive **inside** the loop, enforces monotonic wall-clock `--max-runtime-seconds` + `--deadline-safety-margin-s` budgets emitting `status="PARTIAL_BUDGET_STOP", completed=False` before runtime termination (never falsely marking partial runs complete), resolves all CLI/notebook overrides through a single `ExperimentConfigResolver`, and verifies full **9-axis `ArtifactIdentityContract`** before skipping or reusing any artifact.

| Environment | Measured Hardware / Budget | Operational Role |
|---|---|---|
| **Local Workstation (Windows)** | Intel i7-10870H (8C/16T), `31.8 GiB` RAM, `~219 GiB` free on `E:`, CPU-only `.venv` (`Python 3.12.6`, `torch 2.9.1+cpu`, `numba 0.68.1`) | Static audit, lightweight unit/contract tests, manifest/git governance, Drive sync (NO heavy local multi-epoch training) |
| **Google Drive (`drive.file`)** | `~30 TB` durable storage (`EEG_Research/` hierarchy; `24.73 GB` `chb01` raw + 4-layer mirror live) | Versioned raw EDF backup, Layer-1/2/3/4 sharded caches, periodic generation checkpoints (`>= 2` gens), inference chunks, and 23-column prediction exports with post-upload SHA-256 verification |
| **Google Colab GPU Runtime** | `~12.67 GiB` RAM (`~11.09 GiB` available), `~112.5 GiB` local `/content` SSD, `5.75 GiB` `/dev/shm`, `Tesla T4` (`15 GiB` VRAM), `~4 h` session budget | Primary compute for all heavy GPU benchmarks, reproducible PyTorch training, intra-loop durable checkpointing & deadline-safe resume, and decoupled 23-column streaming inference |

### 4-Layer Sharded Storage & DAG Cache Fingerprinting
Replaces `pipeline_3e_v17`'s `48.82 GB` (`45.46 GiB`) uncompressed HDF5 monolith with per-record `.npy` memory-mapped (`float32`) shards governed by 6 decoupled SHA-256 DAG fingerprints (`signal_preprocessing`, `window_geometry`, `labeling_protocol`, `split`, `feature_representation`, `training`) and atomic crash recovery (`PENDING -> RUNNING -> COMPLETE | FAILED | INVALID`):
- **Layer 0:** Immutable raw EDFs (`EEG dataset/<patient>/*.edf`, `1.60 GiB` on `chb01`).
- **Layer 1 (`shared_raw/<patient>/`):** Validated, canonical channel-ordered (`22` ch), Volts$\to\mu\text{V}$ (`* 1e6`), unfiltered `256 Hz` `float32` continuous shards (`3.06 GiB` on `chb01`) — **branch-neutral, shared by Branch A & Branch B**.
- **Layer 2 (`branch_a/A_offline_original_filter/<patient>/`):** Full-EDF MNE `0.5–70 Hz` + `[50, 60] Hz` zero-phase continuous `256 Hz` `float32` shards (`causality_tag = "OFFLINE_NON_CAUSAL_REFERENCE"`).
- **Layer 3 (`branch_a/window_features/<patient>/`):** Per-record raw (never globally normalized) `SE`/`SPE`/`PE`, broadband energy, window mapping, validity mask, and explicit error taxonomy (`VALID`, `VALID_ZERO`, `MATH_EDGE_CASE`, `CORRUPT_INPUT`, `UNEXPECTED_ERROR` — zero silent `except: pass`).
- **Layer 4 (`branch_a/model_ready/<patient>/`):** Per-record derived multiband representations (`128 Hz` reference `Xds` + `256 Hz` full-rate interface), materialized or computed lazily based on measured benchmark throughput and RAM bounds.

---

## 6. Shared Data Contract, Governance & Adversarial Review Rules

- **Shared Data Contract (`DATA_CONTRACT_VERSION = 1.0.0`):** Specified in [`docs/phase01/DATA_CONTRACT.md`](docs/phase01/DATA_CONTRACT.md) and enforced by `src/data/schema.py`, `src/preprocessing/storage.py`, and `src/training/datasets.py` (strict target/oracle separation, explicit `None`/`NaN` sentinels, `fit_train`-only Robust Entropy Median/IQR scaling, and hard `BranchProvenanceError` guard).
- **Dual-Tier Agent Roles:** **Neon** (scientific audit, math, data contracts, reproducibility/training architecture, literature verification, independent verification) vs **Carbon** (dataset engineering, multi-worker CPU preprocessing, storage/Drive/Colab GPU ops & benchmarking).
- **Independent ChatGPT Adversarial Review:** Every phase produces `docs/REVIEW_FOR_CHATGPT.md` as the single clean GitHub-linkable entry point (100% relative links, zero local absolute URI links) with evidence-grounded pushbacks; task states cap at `READY_FOR_REVIEW` until user/reviewer sign-off (`ACCEPTED`).
- **Strict No-Test-Tuning & Evidence Discipline:** Held-out `outer_test` predictions are NEVER inspected to select features, hyperparameters, calibration parameters, or thresholds. All claims carry explicit execution evidence tags (`STATIC_VERIFIED`, `SYNTHETIC_TESTED`, `REAL_DATA_TESTED`, `LOCAL_EXECUTED`, `COLAB_CPU_EXECUTED`, `COLAB_GPU_EXECUTED`, `NOT_RUN`, `BLOCKED`).
- **Locked Phase 04 Clinical Evaluation Protocol ([`configs/phase04_evaluation.yaml`](configs/phase04_evaluation.yaml), [`src/evaluation/`](src/evaluation/__init__.py)):**
  - *Disjoint Role Separation (`AUD-25`):* Calibrators (`temperature_scaling` locked primary; `monotonic_platt` with mandatory `a > 0` guard; `raw_urgency` diagnostic) fit strictly on `inner_validation` (excluding `SPH`); `APT` & `LTT` select thresholds strictly on `calibration` (`n_overlap_windows == 0`); any `outer_test` leakage raises `OuterTestLeakageError`.
  - *Strictly Separated `APT` vs `LTT` (`D5`, `AUD-26`):* `APT` (`apt/`) selects empirical interictal 97th percentile (`interictal_fa_pct=3.0`) with zero formal FWER claim; `LTT` (`ltt/`) runs Fixed-Sequence Testing over an a-priori fixed descending grid (`201` points) on non-overlapping `900 s` interictal `contiguous_block` units with explicit $B_{\min}(\alpha,\delta) = \lceil \ln \delta / \ln(1-\alpha) \rceil$ (`76` at $\alpha=0.03, \delta=0.10$), lag-1 autocorrelation & Ljung–Box diagnostics (`n_eff` diagnostic-only, never substituted into HB), and default fail-closed abstention (`thr = inf`, `0` alarms) when uncertified.
  - *Decoupled 3-Threshold Alarm Policy & Fixed-SOP Onset Scoring (`AUD-22/23/27`):* Orthogonally decouples `score_threshold`, `fp_thr_on = 0.50`, and `fp_thr_off = 0.25` with fixed-denominator warm-up (`fp_steps = 12`), gap reset (`dt > 1.5 * step_s`), `900 s` refractory suppression, timeline-continuous fixed-SOP **episode-onset** matching ($t_{\text{onset}} \in [t_{\text{sz}} - 1800\text{ s},\, t_{\text{sz}} - 60\text{ s}]$ defeating always-on detectors), dual `FAR/h` & `FAR_eligible/h` (`NaN` on zero exposure, zero `1e-8` hack), `TIW`, `Snyder (2008)` Poisson & TIW chance tests, `Clopper-Pearson 95% CI`, and separate `ROC-AUC`, `AP`, and trapezoidal `PR-AUC` (`sph_mode="exclude"`).

---

## 7. Six-Phase Roadmap & Deliverables

| Phase | Title | Core Deliverables & Exit Gate |
|---|---|---|
| **Phase 01** | **Scientific Audit & Dataset Engineering** *(Complete — Verified)* | Full audit of `pipeline_3e_v17`, git history, `README.md`, and DOCX (29-EDF proof); 42/42 PhysioNet SHA-256 manifest, `C=22` canonical channel mapping, wall-clock timeline, `A0`/`A1` splits, look-ahead audit, sampling-rate DSP analysis, resource audit, literature synthesis, and `HANDOFF_PHASE01.md`. |
| **Phase 02** | **Reproducibility Core, Sharded Preprocessing & Cloud Infrastructure** *(Complete — Verified)* | Reconciled `PROJECT_SPEC.md` & `DATA_CONTRACT.md` (D1–D7); centralized `SeedSequence` RNG & deterministic launcher (`src/repro/`, `scripts/run_deterministic.py`); 4-layer sharded storage, DAG fingerprints, atomic crash recovery, verbatim `v17` DSP parity (`EquivalenceClass` 4-tier audit) & Numba-verified exact entropy engine (`src/preprocessing/`); full 42-EDF `chb01` cache & `24.73 GB` Google Drive mirror; hardened `v2.0.0` `TrainingCheckpointContract`; live Colab Tesla T4 smoke & fresh Colab CPU verification (`main` @ `7ec65f7`). |
| **Phase 03** | **PyTorch Training Engine, Faithful `CNN-BiLSTM` Port, Durable Sync & `A0` Reference** *(Complete — Verified)* | Faithful `CNN-BiLSTM` port + `AsymmetricFocalHuberLoss` (`AUD-20` fixed), fail-closed `CanonicalSplitReader`, prefetch-safe `EpochAwareDeterministicSampler`, shared `TrainingEngine`, decoupled 23-column `StreamingInferenceEngine`, `DurableCloudSyncManager` (`>=2` verified remote generations + chunk sync), intra-loop runtime deadlines (`PARTIAL_BUDGET_STOP`), single-source `ExperimentConfigResolver` + 9-axis `ArtifactIdentityContract`, pre-import notebook git checkout, Architecture 1 `A0` reference config, and live Colab T4 + Drive verification (`0d59459` / `fe68448` $\to$ `main` `cf08c09`). |
| **Phase 04** | **Clinical Evaluator, Probability Calibration & Thresholding (`APT` vs. `LTT`)** *(Complete — `READY_FOR_REVIEW`)* | Full Module 8/9 audit (`AUD-22`–`AUD-27`), locked [`configs/phase04_evaluation.yaml`](configs/phase04_evaluation.yaml), disjoint-role calibration (`inner_validation` $\to$ `calibration`, `TemperatureScalingCalibrator` primary + positive-slope `MonotonicPlattCalibrator`, `OuterTestLeakageError` & `CalibrationScopeOverlapError`), decoupled 3-threshold `DualThresholdVoter` (`score_threshold`, `fp_thr_on=0.50`, `fp_thr_off=0.25`, fixed-denominator warm-up, gap reset, `900 s` suppression), fixed-SOP episode-onset matching defeating always-on detectors, `FAR/h` & `FAR_eligible/h`, `TIW`, `Snyder (2008)` Poisson & TIW chance tests, `Clopper-Pearson 95% CI`, strictly separated `APT` (`apt/`) vs `LTT` (`ltt/`, a-priori grid, `900 s` `contiguous_block`, $B_{\min}(\alpha,\delta)$ fail-closed abstention, dependence diagnostics), `2,000`-trial Monte Carlo LTT stress suite, live Colab CPU verification (`e9aa554`, zero GPU burned), `colab/05_evaluate.ipynb` DAG resume, and Stage 6 independent numerical recalculation (`max_abs_diff = 1.062e-13`, `100 / 100` pytest). |
| **Phase 05** | **Branch A Full 42-EDF 4-Model Suite, Multi-Seed & Ablations** | Execute full 4-model Branch A comparison (`CNN-BiLSTM`, `Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`) + bug-fix ablation ladder on locked 42-EDF `A1` 5-fold splits (with `A0` reference comparison), multi-seed runs, `temperature_scaling` vs `monotonic_platt` calibration ablation, circadian log-band-power (`LK-05`), `D3` SPH policy (`exclude`/`plateau`/`countdown`), `D4` `post_ictal_s=300s`, and `256 Hz` vs `128 Hz` ablations on Colab GPU, evaluated via locked Phase 04 `scripts/run_evaluation.py` / `colab/05_evaluate.ipynb`. |
| **Phase 06** | **Branch B Causal Real-Time 256 Hz Resolution, Multi-Patient Generalization & Final Synthesis** | Resolve `AUD-10` look-ahead on shared Layer-1 raw `256 Hz` shards (causal `sosfilt(..., zi=state)` + zero-external-lookahead streaming simulator with `max_abs_diff == 0.0` CI gate & latency profiling), validate generalization on unseen CHB-MIT patients (including 3-seizure `chb02`), and deliver final publication-grade synthesis package. |
