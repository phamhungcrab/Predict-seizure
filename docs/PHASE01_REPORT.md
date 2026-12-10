# Phase 01 Consolidated Report — Scientific Audit & Dataset Engineering

> **Status:** `READY_FOR_REVIEW` (28 / 28 Phase 01 Acceptance Criteria verified; reconciled with Phase 02 Decisions D1–D7)
> **Scope:** `CHB-MIT / chb01` (42 EDFs, 7 seizures, pediatric bipolar scalp EEG, `256 Hz`) — generalizable core architecture (`src/data/*`, zero patient hardcoding)
> **Immutable Baseline Proof (`VERIFIED`):** `pipeline_3e_v17` blob SHA-1 = `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (untouched; root `README.md` & `requirements.txt` untouched)
> **Clinical Boundary:** Strictly retrospective biomedical research; not a certified clinical diagnostic or medical alerting device.

---

## 1. Quick Navigation Index (Phase 01 Sub-Reports, Manifests & Artifacts)

### 1.1 Detailed Phase 01 Technical Reports
| Report | Focus & Key Contents | Relative Link |
| :--- | :--- | :--- |
| **Master Project Specification** | 6-phase roadmap, Branch A (4 offline models) & Branch B (causal 256 Hz), D1–D7 governance | [PROJECT_SPEC.md](../PROJECT_SPEC.md) · [docs/phase01/PROJECT_SPEC.md](phase01/PROJECT_SPEC.md) |
| **Source Code & Git/DOCX Forensic Audit** | Module 1–11 line-by-line audit of `pipeline_3e_v17`, 31 issues (`AUD-01..AUD-31`), DOCX 29-EDF proof | [docs/phase01/SOURCE_AUDIT.md](phase01/SOURCE_AUDIT.md) |
| **Dataset Integrity & 42-EDF Audit** | Live PhysioNet `SHA256SUMS.txt` match (`42/42`), EDF binary header checks, `T8-P8` & `T7-P7/P7-T7` proofs | [docs/phase01/DATASET_INTEGRITY_REPORT.md](phase01/DATASET_INTEGRITY_REPORT.md) |
| **Seizure Coverage & Gap Anatomy** | `chb01_20 -> 21` `243 s` gap (`1230+243+327=1800 s`), 7-event coverage across `SOP ∈ [600..3000]`, ISI collisions | [docs/phase01/CHB01_SEIZURE_COVERAGE.md](phase01/CHB01_SEIZURE_COVERAGE.md) |
| **Labeling, Adaptive SOP & Split Audit** | 11 boundary cases, `LK-01..LK-07` leakage matrix, `A0` (7-fold) vs `A1` (5-fold) validation | [docs/phase01/LABELING_AND_SPLIT_AUDIT.md](phase01/LABELING_AND_SPLIT_AUDIT.md) |
| **Shared Data Contract (`v1.0.0`)** | 16-field window index schema, canonical channel spec, representation catalog, split manifest schema | [docs/phase01/DATA_CONTRACT.md](phase01/DATA_CONTRACT.md) |
| **Branch B Causal Requirements** | Case 1 (`6.60 s` full-EDF), Case 2 (window-local), Case 3 (`0.0` causal `sosfilt`) lookahead proofs | [docs/phase01/BRANCH_B_CAUSAL_REQUIREMENTS.md](phase01/BRANCH_B_CAUSAL_REQUIREMENTS.md) |
| **Sampling-Rate & Gamma DSP Research** | `256 Hz` vs `200 Hz` vs `128 Hz` FIR-41/Cheby1-8 frequency response, aliasing, 7-concept taxonomy | [docs/phase01/SAMPLING_RATE_RESEARCH.md](phase01/SAMPLING_RATE_RESEARCH.md) |
| **CPU, GPU, RAM & Storage Audit** | Local `i7-10870H` + live Colab CPU-only probe, stage microbenchmarks, 9-option storage matrix | [docs/phase01/CPU_GPU_RESOURCE_AUDIT.md](phase01/CPU_GPU_RESOURCE_AUDIT.md) |
| **Grounded Literature Synthesis** | 5 starter papers (all `FULL_TEXT_VERIFIED`), 11 foundational pillars, 2023–2026 review, 8-axis matrix | [docs/phase01/RESEARCH_REFERENCES.md](phase01/RESEARCH_REFERENCES.md) · [docs/RESEARCH_REFERENCES.md](RESEARCH_REFERENCES.md) |
| **Vietnamese Scientific Textbook** | 10 mandatory topics × strict 8-step structure explaining every Phase 01 decision | [docs/phase01/THEORY_AND_EXPLANATION.md](phase01/THEORY_AND_EXPLANATION.md) |
| **Automated Test & Verification Ledger** | All 6 verification tiers (`Static`, `Synthetic`, `Real 42-EDF`, `Local`, `Colab CPU`, `Colab GPU: NOT RUN`) | [docs/phase01/TEST_RESULTS.md](phase01/TEST_RESULTS.md) |
| **Independent Critical Review (15 Qs)** | Pushbacks on initial assumptions & 7 open decisions (`D1–D7`) prepared for ChatGPT review | [docs/phase01/REVIEW_FOR_CHATGPT.md](phase01/REVIEW_FOR_CHATGPT.md) |
| **Phase 01 -> Phase 02 Handoff** | Complete 21-field governance & resume handoff snapshot | [HANDOFF_PHASE01.md](../HANDOFF_PHASE01.md) |

### 1.2 Verified Machine-Readable Manifests, Artifacts & Executed Notebook
- **Canonical Dataset Manifests (`data_manifests/`):**
  - [chb01_records.csv](../data_manifests/chb01_records.csv) · [chb01_records.json](../data_manifests/chb01_records.json) · [chb01_checksums.sha256](../data_manifests/chb01_checksums.sha256) · [chb01_integrity_report.json](../data_manifests/chb01_integrity_report.json) · [chb01_channel_mapping.csv](../data_manifests/chb01_channel_mapping.csv) · [chb01_seizure_events.csv](../data_manifests/chb01_seizure_events.csv)
- **Phase 01 JSON/CSV Verification Receipts (`artifacts/phase01/`):**
  - [chb01_channel_spec.json](../artifacts/phase01/chb01_channel_spec.json) · [chb01_duplicate_channels_t8_p8.json](../artifacts/phase01/chb01_duplicate_channels_t8_p8.json) · [chb01_patient_timeline.json](../artifacts/phase01/chb01_patient_timeline.json) · [chb01_seizure_coverage_by_sop.json](../artifacts/phase01/chb01_seizure_coverage_by_sop.json) · [chb01_split_manifest_A0.json](../artifacts/phase01/chb01_split_manifest_A0.json) · [chb01_split_manifest_A1.json](../artifacts/phase01/chb01_split_manifest_A1.json) · [chb01_window_summary_A0_A1.json](../artifacts/phase01/chb01_window_summary_A0_A1.json) · [lookahead_synthetic_audit.json](../artifacts/phase01/lookahead_synthetic_audit.json) · [sampling_rate_freq_response.json](../artifacts/phase01/sampling_rate_freq_response.json) · [environment_and_benchmark.json](../artifacts/phase01/environment_and_benchmark.json)
- **Visual Diagnostic Figures:**
  - [sampling_rate_freq_response.png](../artifacts/phase01/sampling_rate_freq_response.png) · [chb01_timeline_and_recording_gaps.png](../artifacts/phase01/figures/chb01_timeline_and_recording_gaps.png) · [chb01_20_21_gap_and_preictal_anatomy.png](../artifacts/phase01/figures/chb01_20_21_gap_and_preictal_anatomy.png) · [chb01_seizure_coverage_7events_x_6sops.png](../artifacts/phase01/figures/chb01_seizure_coverage_7events_x_6sops.png)
- **Executed Portable Audit Notebook:** [colab/01_dataset_audit.ipynb](../colab/01_dataset_audit.ipynb) (`nbformat 4.5`, 6/6 cells executed with outputs, `0` hardcoded OS paths).

---

## 2. Verified Empirical Dataset Baseline (`CHB-MIT / chb01`)

| Metric | Verified Value | Provenance & Evidence Artifact |
| :--- | :--- | :--- |
| **Official `chb01` EDF Files** | **42 / 42** (`01..27, 29..34, 36..43, 46`; `28, 35, 44, 45` confirmed absent upstream in `RECORDS`) + **7 / 7** `.edf.seizures` sidecars | `VERIFIED` (`REAL_DATA_TESTED`, 100% SHA-256 parity with PhysioNet `SHA256SUMS.txt`) — [chb01_integrity_report.json](../data_manifests/chb01_integrity_report.json) |
| **Canonical Dataset Fingerprint** | `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957` | `VERIFIED` — `src/data/integrity.py` |
| **Total Raw 42-EDF Byte Size** | `1,719,412,736 B` (`1.719413 GB` decimal / `1.601328 GiB` binary; `0` header mismatches) | `VERIFIED` — [chb01_records.json](../data_manifests/chb01_records.json) |
| **Sampling Rate & Timeline** | Uniform `256.0 Hz`; `145,988.0 s` (`40.5522 h`) recorded across `163,977.0 s` (`45.5492 h`) wall-clock span; `17,989.0 s` total gaps across 5 contiguous segments (`30 s` tolerance); `37,372,928` samples/ch | `VERIFIED` — [chb01_patient_timeline.json](../artifacts/phase01/chb01_patient_timeline.json) |
| **Canonical Channels (`C = 22`)** | `T8-P8-0` (Ch 15) and `T8-P8-1` (Ch 23) are **100% bit-identical in raw `int16`** across all 42 EDFs (`0 LSB`, `r = 1.0`) $\implies$ deduplicated `C = 22` (`chb01_22ch_256hz_ed54ec80`). Novel finding: `T7-P7` (Ch 3) vs `P7-T7` (Ch 19) have `r = -1.0000000000` (`1 LSB = 0.390720 uV`, effective spatial rank 21). | `VERIFIED` — [chb01_duplicate_channels_t8_p8.json](../artifacts/phase01/chb01_duplicate_channels_t8_p8.json) |
| **Window Counts (`10 s / 5 s`)** | **`29,155`** raw windows; **`268`** excluded (`100` ictal + `168` post-ictal @ `120 s`); **`28,887`** valid (`label >= 0.0`). **`A0` (`file_local` @ `1800 s`):** `26,921` interictal, `1,882` preictal EW, `84` SPH (`7` folds). **`A1` (`timeline_cross_file` @ `1800 s`):** `26,425` interictal, `2,378` preictal EW (`+496` recovered = `+26.35%`), `84` SPH (**`5` dependency-grouped folds**). | `VERIFIED` — [chb01_window_summary_A0_A1.json](../artifacts/phase01/chb01_window_summary_A0_A1.json) |
| **Seizure Preictal Coverage** | **5 / 7 seizures** (`04, 15, 16, 18, 21`) have `< 1800 s` in-file history (`7 / 7` at `3000 s`). `chb01_20 -> 21` exact decomposition: `1230 s` (`chb01_20` tail) + `243 s` (gap) + `327 s` (`chb01_21`) = `1800 s`. `SOP >= 2400 s` collides with prior post-ictal on `chb01_04` (`ISI=2039 s`) and `chb01_16` (`ISI=2850 s`). | `VERIFIED` — [chb01_seizure_coverage_by_sop.json](../artifacts/phase01/chb01_seizure_coverage_by_sop.json) |

---

## 3. Headline Scientific Audit Discoveries & Verified Bugs (`pipeline_3e_v17`)

1. **DOCX Historical 29-EDF Proof (`SOURCE_AUDIT.md`):** Forensic replay proves DOCX Tables 4.1–4.2 (`Sens = 71.4% [5/7]`, Clopper–Pearson 95% CI `[29.0%, 96.3%]`, `FAR = 0.410/h`, Snyder Poisson $p = 0.00285$) came from a **29-EDF subset** (`chb01_01..30`, `24.4083 h`, `10 FA -> 0.4097/h`), NOT all 42 EDFs (`37.3903 h`), and `README.md` is stale on `3E v4` (`~200K` params vs exact `71,937` params at `C=22`).
2. **Critical Verified Code & Leakage Issues (`AUD-01..AUD-31`):**
   - **`AUD-20` (Loss Outer-Product Broadcasting Bug, `L714–L723`):** `tf.keras.losses.huber` reduces `axis=-1` to `(B,)` while `focal_w`/`asym_w` are `(B, 1)`, broadcasting `asym_w * focal_w * h` into a `(B, B)` outer product (verified `42.3%` loss distortion in `tensorflow-cpu 2.21.0`).
   - **`AUD-13` (Adaptive SOP 100% Dead-Code Fallback, `L310`):** Exclusion window `[s0-3000, s1+3120]` (`>= 6,120 s`) exceeds `3,600 s` EDFs, leaving baseline counts `[0,0,0,0,0,12,0] < 30` $\implies$ `7/7` fallback to `1800 s` (and latent `LK-01` pre-split test leakage if fixed outside `train_fit`).
   - **`AUD-10` (`LK-03` Full-EDF Lookahead, `L228–L229`):** MNE zero-phase `raw.filter(0.5, 70)` + `raw.notch_filter([50, 60])` leaks **`1,690` samples (`6.6016 s`)** past `window_end` (`235.59 uV`); causal `scipy.signal.sosfilt(..., zi=state)` achieves exact **`0.0`** future perturbation leakage ([lookahead_synthetic_audit.json](../artifacts/phase01/lookahead_synthetic_audit.json)).
   - **`AUD-12` (`LK-04` Cross-EDF Spillover) & `AUD-26` (`LK-02` `inner_val` Entropy Stat Leak):** `5/7` seizures spill `61–1,230 s` into predecessor EDFs placed in `TRAIN` labeled `y=0`; `compute_entropy_norm_stats` fits on `tr_idx` (`tr_fit ∪ inner_val`) instead of `tr_fit`.
   - **`AUD-22/23/24/25` (`LK-06/07`) & `AUD-27`:** Coupled score/Firing-Power threshold `thr_on`, warm-up spike `fp[0]=1.0`, FA+TP bleed double-counting, missing Platt slope guard, i.i.d. Hoeffding–Bentkus LTT applied to autocorrelated overlapping windows (`3x–19x` variance inflation), and `chb02` 3-seizure `inner_val` collapse (`0` preictal windows).
3. **DSP Sampling-Rate & Aliasing Proof (`SAMPLING_RATE_RESEARCH.md` & Phase 02 P02.08):**
   - `v17` `decimate(q=2, ftype="fir", zero_phase=True)` runs a **41-tap single-pass Hamming FIR via `resample_poly`** (`Wn=64 Hz`, `-6.01 dB` at Nyquist, `78.125 ms` lookahead): loses `33.42%` white / `22.55%` real `v17`-filtered `chb01` energy in `55–64 Hz` while folding `64–70 Hz` into `58–64 Hz` (`16.20%` white / **`32.84%` real post-notch `chb01` aliased-to-true contamination**).
   - SciPy default `cheby1(8)` (`Wn=51.2 Hz`) eliminates aliasing only by destroying `95.4%–99.7%` of `55–64 Hz` Gamma.
4. **Literature Fact-Checks (`RESEARCH_REFERENCES.md`):**
   - All 5 starter papers are `FULL_TEXT_VERIFIED` (`0` retractions), including **`PMC13318060`** (confirmed real May 2026 *Cureus* systematic review *Alasade et al. 2026*, `DOI: 10.7759/cureus.109989`, `PMID: 42382867`, though unregistered / lower evidence tier than `Carmo 2024` and `Andrade 2024`).
   - Flagged `Xiang et al. (2025)` (`10.1038/s41598-025-88492-5`) for overlapping balanced segment inflation and separated 4 recent seizure **detection** papers from true preictal **prediction**.
5. **Compute & Storage Audit (`CPU_GPU_RESOURCE_AUDIT.md`):**
   - `v17` monolithic HDF5 consumes **`48.82 GB` (`45.46 GiB`, `28.39x` raw EDFs)** at `C=22, N=28,887` (`15.25 GiB` RAM OOM on Colab `11.71 GiB` usable RAM if full-rate `256 Hz` is loaded!).
   - Local workstation (`Intel i7-10870H` 8C/16T, `31.84 GiB` RAM, `219.33 GiB` free on `E:\`) handles heavy `O(N^2)` CPU entropy (`antropy.sample_entropy`), while Colab CPU probe (`2` vCPUs, `11.71 GiB` usable RAM, `0` GPU sessions used in Phase 01) confirms the need for lightweight sharded storage (`~3.30 GB` Layer-1 raw shards) + Colab GPU for model training.

---

## 4. Verification Summary & Phase 02 Reconciled Decisions (D1–D7)

- **Automated Verification Receipts (`TEST_RESULTS.md`):** `pytest tests -v`: **`24/24` passed** (`0` failed); `validate_manifest.py` live 42-EDF check: **`ok: true`** (`A0` 7 folds & `A1` 5 folds `0` errors); `eeg_ai_audit.py` on `src/`, `scripts/`, `colab/`: **`0` errors, `0` warnings**; `paper_citation_audit.py` on `docs/phase01`: **`0` placeholder issues** (`34` verified DOIs); `colab.exe --auth=oauth2 sessions`: **`0` active sessions**.
- **Phase 02 Approved Decisions Adopted (`D1–D7`):**
  - **D1:** Primary `A1` timeline cross-file **5-fold Leave-One-Cluster-Out** covering all 7 `chb01` seizures once in outer test (`{evt_01, evt_02}` & `{evt_03, evt_04}` grouped); `A0` metadata retained.
  - **D2:** **PyTorch** selected as the single primary deep-learning framework (`configs/phase02_default.yaml`); TensorFlow used strictly for legacy `v17` parity audits.
  - **D3:** Preserve all 5 state labels (`interictal`, `preictal`, `sph`, `ictal`, `postictal`) + reference continuous urgency; configurable `exclude`/`plateau`/`countdown` in Phase 05.
  - **D4:** Keep `post_ictal_s = 120.0 s` reference (`300.0 s` Phase 05 ablation).
  - **D5:** Keep APT and LTT strictly distinct in Phase 04; never claim `n_eff` substitution alone restores finite-sample Hoeffding–Bentkus validity under temporal dependence.
  - **D6:** Quantitative targets unchanged (`Sens >= 80%`, `FAR <= 0.50/h`, `AUC-ROC >= 0.75`, `AUC-PR >= 0.50`, `Median Warning Time >= 120 s`).
  - **D7:** Phase 02 delivers reproducibility, 4-layer sharded storage, full 42-EDF preprocessing, Drive sync, and a Colab GPU smoke test; the full 4-architecture model suite executes in Phase 05.
- **Branch A / Branch B Reconciliation:** Branch A retains a verbatim `pipeline_3e_v17` Module 3 reference path explicitly tagged `OFFLINE_NON_CAUSAL_REFERENCE`, while Branch B consumes shared unfiltered Layer-1 raw `256 Hz` canonical shards with strict `BranchProvenanceError` isolation.
