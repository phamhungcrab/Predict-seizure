# HANDOFF_PHASE01.md — Complete Phase 01 $\to$ Phase 02 Engineering Handoff

> **Purpose:** Self-contained executive & technical handoff covering **every required field in Section 24** and **all 28 acceptance criteria in Section 23**, enabling Phase 02 to launch immediately upon User/ChatGPT sign-off without re-reading Phase 01 from scratch.  
> **Phase 01 Status:** **`READY_FOR_REVIEW`** (`28 / 28` criteria verified; **zero** tasks prematurely marked `ACCEPTED`).  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic or warning device.

---

## 1. Repository Snapshot

| Field | Verified Value |
| :--- | :--- |
| **Workspace Path** | `E:\Predict-seizure` |
| **Git Branch & HEAD Commit** | `main` @ `1e3c27402289c643f4187f157d0fb9008b82e9b1` (`2026-12-08`) |
| **Immutable Baseline `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Vietnamese DOCX Document** | `EEG_seizure_prediction_tai_lieu_trao_đổi.docx` (**untouched**; fully read via XML extraction & forensically proven to come from a **29-EDF subset** `chb01_01..30`) |
| **Local Pre-Existing Working Tree Diff** | `M .gitignore` (excludes `temp/`, `.agents/`, `AGENTS.md`; preserved untouched) |
| **Local Python Runtime** | `E:\Predict-seizure\.venv\Scripts\python.exe` (`Python 3.12.6`, `pytest 9.1.1`) |

---

## 2. Danh sách file đã thay đổi / tạo mới trong Phase 01

- **Modified tracked files:** **0** (all tracked baseline files — `pipeline_3e_v17`, `README.md`, `requirements.txt`, `EEG dataset/ANNOTATORS`, `EEG dataset/chb01/chb01-summary.txt`, `.gitignore`, DOCX — were left strictly untouched by Phase 01 workers).
- **New Phase 01 files created (`61` project files + `42` git-ignored official `chb01_*.edf` + `7` `.edf.seizures` + `3` PhysioNet metadata manifests in `EEG dataset/`):**
  - **Root Governance (`6` files):** [PROJECT_SPEC.md](file:///e:/Predict-seizure/PROJECT_SPEC.md), [PROJECT_STATE.md](file:///e:/Predict-seizure/PROJECT_STATE.md), [TASK_BOARD.md](file:///e:/Predict-seizure/TASK_BOARD.md), [NEXT_STEPS.md](file:///e:/Predict-seizure/NEXT_STEPS.md), [PROGRESS_LOG.md](file:///e:/Predict-seizure/PROGRESS_LOG.md), [HANDOFF_PHASE01.md](file:///e:/Predict-seizure/HANDOFF_PHASE01.md)
  - **Core Data Package (`10` files):** `src/__init__.py`, `src/data/{__init__,schema,annotations,discovery,integrity,channels,timeline,manifest,splits}.py`
  - **CLI Scripts (`4` files):** `scripts/{audit_dataset,validate_manifest,inspect_events,audit_resources}.py`
  - **Automated Tests (`6` modules, `24` tests):** `tests/test_{annotations,channel_mapping,future_dependency,label_boundaries,split_integrity,timeline}.py`
  - **Data Manifests (`6` files):** `data_manifests/chb01_{records.csv,records.json,checksums.sha256,integrity_report.json,channel_mapping.csv,seizure_events.csv}`
  - **Phase 01 Artifacts & Figures (`15` files):** `artifacts/phase01/{chb01_channel_spec.json,chb01_duplicate_channels_t8_p8.json,chb01_patient_timeline.csv,chb01_patient_timeline.json,chb01_seizure_coverage_by_sop.csv,chb01_seizure_coverage_by_sop.json,chb01_split_manifest_A0.json,chb01_split_manifest_A1.json,chb01_window_summary_A0_A1.json,environment_and_benchmark.json,lookahead_synthetic_audit.json,sampling_rate_freq_response.json,sampling_rate_freq_response.png}` + `artifacts/phase01/figures/{chb01_20_21_gap_and_preictal_anatomy.png,chb01_seizure_coverage_7events_x_6sops.png,chb01_timeline_and_recording_gaps.png}`
  - **Portable Executed Notebook (`1` file):** [colab/01_dataset_audit.ipynb](file:///e:/Predict-seizure/colab/01_dataset_audit.ipynb)
  - **Phase 01 Scientific & Audit Reports (`13` files):** `docs/phase01/{PROJECT_SPEC,SOURCE_AUDIT,LABELING_AND_SPLIT_AUDIT,BRANCH_B_CAUSAL_REQUIREMENTS,RESEARCH_REFERENCES,SAMPLING_RATE_RESEARCH,THEORY_AND_EXPLANATION,DATA_CONTRACT,DATASET_INTEGRITY_REPORT,CHB01_SEIZURE_COVERAGE,CPU_GPU_RESOURCE_AUDIT,TEST_RESULTS,REVIEW_FOR_CHATGPT}.md`

---

## 3. Dataset Manifest Location & 4. Dataset Fingerprint

- **Dataset Root:** `E:\Predict-seizure\EEG dataset\chb01\` (`42 / 42` official EDFs + `7 / 7` WFDB `.edf.seizures` sidecars; `RECORDS`, `RECORDS-WITH-SEIZURES`, `SHA256SUMS.txt` in `EEG dataset/`).
- **Manifest Bundle Locations:**
  - [data_manifests/chb01_records.csv](file:///e:/Predict-seizure/data_manifests/chb01_records.csv) & [chb01_records.json](file:///e:/Predict-seizure/data_manifests/chb01_records.json)
  - [data_manifests/chb01_checksums.sha256](file:///e:/Predict-seizure/data_manifests/chb01_checksums.sha256)
  - [data_manifests/chb01_integrity_report.json](file:///e:/Predict-seizure/data_manifests/chb01_integrity_report.json)
  - [data_manifests/chb01_channel_mapping.csv](file:///e:/Predict-seizure/data_manifests/chb01_channel_mapping.csv)
  - [data_manifests/chb01_seizure_events.csv](file:///e:/Predict-seizure/data_manifests/chb01_seizure_events.csv)
- **Canonical Dataset Fingerprint (SHA-256):**
  ```text
  97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957
  ```
- **Upstream PhysioNet Parity:** `upstream_sha256_all_matched = true` (`42 / 42` EDFs and `7 / 7` `.edf.seizures` match official `https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt` byte-for-byte). Total raw EDF bytes: **`1,719,412,736` B** (`1.719413 GB` / `1.601328 GiB`). Non-existent sequence indices `28, 35, 44, 45` confirmed absent upstream in `RECORDS`.

---

## 5. Channel Mapping

- **Canonical Spec ID:** `chb01_22ch_256hz_ed54ec80` ([artifacts/phase01/chb01_channel_spec.json](file:///e:/Predict-seizure/artifacts/phase01/chb01_channel_spec.json), [data_manifests/chb01_channel_mapping.csv](file:///e:/Predict-seizure/data_manifests/chb01_channel_mapping.csv)).
- **Raw $\to$ Canonical:** `23` raw bipolar channels $\to$ **`22` canonical unique channels** (`FP1-F7`, `F7-T7`, `T7-P7`, `P7-O1`, `FP1-F3`, `F3-C3`, `C3-P3`, `P3-O1`, `FP2-F4`, `F4-C4`, `C4-P4`, `P4-O2`, `FP2-F8`, `F8-T8`, `T8-P8`, `P8-O2`, `FZ-CZ`, `CZ-PZ`, `P7-T7`, `T7-FT9`, `FT9-FT10`, `FT10-T8`), uniform `256.0 Hz`, `Volts -> uV (* 1e6)`, `0` auxiliary channels in `chb01`.
- **Empirical 42-EDF Proofs (`37,372,928` samples/ch):**
  1. `T8-P8-0` (Ch 15) and `T8-P8-1` (Ch 23) are **100% bit-identical in raw `int16`** (`max_abs_diff = 0 LSB = 0.0 uV`, `r = 1.0`) $\implies$ `T8-P8-1` dropped with zero information loss (`-4.35%` tensor size).
  2. `T7-P7` (Ch 3) vs `P7-T7` (Ch 19) exhibits **`Pearson r = -1.0000000000`** (`max |T7-P7 + P7-T7| = 1 LSB = 0.390720 uV`) $\implies$ effective spatial linear rank is **`21`** inside `C = 22` (retain both in Phase 02 for `v17` parity; apply $\Sigma + \lambda I$ shrinkage for covariance ops; ablate `C = 21` in Phase 03).

---

## 6. Timeline Format

- **Artifacts:** [artifacts/phase01/chb01_patient_timeline.csv](file:///e:/Predict-seizure/artifacts/phase01/chb01_patient_timeline.csv) & [chb01_patient_timeline.json](file:///e:/Predict-seizure/artifacts/phase01/chb01_patient_timeline.json).
- **Schema (`TimelineRecord`):** `record_id`, `patient_id`, `filename`, `chronological_index`, `segment_id`, `patient_start_s`, `patient_end_s`, `duration_s`, `gap_from_previous_s`, `overlaps_previous`, `overlap_s`, `timestamp_source`, `sampling_rate_hz`, `n_samples`, `n_seizures`, `seizure_event_ids`, `edf_header_clock_diff_s`, `contract_version`.
- **Verified Span:** `patient_start_s = 0.0` (`2076-11-06T11:42:54`) $\to$ `163,977.0 s` (`45.5492 h`); recorded **`145,988.0 s`** (`40.5522 h`); total inter-file gap **`17,989.0 s`** (`4.9969 h`, `0` overlaps, `0.0 s` EDF-header vs summary discrepancy); **5 contiguous segments** (`gap_tolerance_s = 30.0 s`) separated by gaps `243 s` (`20->21`), `47 s` (`27->29`), `10,197 s` (`34->36`), `7,222 s` (`43->46`), plus 37 routine rotation gaps (`3–16 s`).

---

## 7. Seizure Event Catalog (`7` Verified Events)

| Event ID | Record ID | EDF File | File Onset–Offset (Dur) | Patient Onset (s) | Prev Gap | ISI (s) | `A0` EW (`1800s`) | `A1` EW (`1800s`) | `A1` Spillover EDF (`1800s`) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `chb01_evt_01` | `chb01_rec_003` | `chb01_03.edf` | `2996–3036` (`40s`) | `10,206.0` | `7s` | — | `348` | `348` | None |
| `chb01_evt_02` | `chb01_rec_004` | `chb01_04.edf` | `1467–1494` (`27s`) | `12,285.0` | `8s` | `2,039` | `280` | `346` | `chb01_03.edf` (`325s`, `+66` win) |
| `chb01_evt_03` | `chb01_rec_015` | `chb01_15.edf` | `1732–1772` (`40s`) | `52,242.0` | `7s` | `39,930` | `333` | `346` | `chb01_14.edf` (`61s`, `+13` win) |
| `chb01_evt_04` | `chb01_rec_016` | `chb01_16.edf` | `1015–1066` (`51s`) | `55,132.0` | `7s` | `2,850` | `190` | `346` | `chb01_15.edf` (`778s`, `+156` win) |
| `chb01_evt_05` | `chb01_rec_018` | `chb01_18.edf` | `1720–1810` (`90s`) | `63,052.0` | `7s` | `7,869` | `331` | `346` | `chb01_17.edf` (`73s`, `+15` win) |
| `chb01_evt_06` | `chb01_rec_021` | `chb01_21.edf` | `327–420` (`93s`) | `71,779.0` | **`243s`** | `8,637` | `52` | `298` | `chb01_20.edf` (`1,230s`, `+246` win) |
| `chb01_evt_07` | `chb01_rec_026` | `chb01_26.edf` | `1862–1963` (`101s`) | `91,350.0` | `8s` | `19,478` | `348` | `348` | None (`chb01_25` at $\ge 2400\text{s}$) |

---

## 8. Labeling Findings

- **Exact 42-EDF Window Counts (`10 s / 5 s`, `SOP = 1800 s`, `SPH = 60 s`, `post_ictal_s = 120 s`):** `29,155` raw sliding windows, `268` excluded (`100` ictal + `168` postictal), **`28,887` valid modeling windows** (`84` SPH windows across all 7 events).
- **`A0` vs `A1`:** File-local `A0` mislabels **`496` genuine early-warning preictal windows (`+26.35%`)** across **5 / 7 seizures** as `y = 0` (`1,882` vs `2,378` EW; positive rate `6.81%` vs `8.52%`); at `SOP = 3000 s`, `7 / 7` seizures truncate (`1,648` lost windows).
- **`chb01_20` $\to$ `chb01_21` Exact Decomposition:** `1230 s (chb01_20 [1433..2663]) + 243 s (gap) + 327 s (chb01_21 [0..327]) = 1800 s`. Never `np.concatenate` across gaps; never create windows crossing EDF boundaries.
- **Primary Horizon Policy:** Lock **fixed `SPH = 60 s`, `SOP = 1800 s`** across all Branch A & B comparisons (`Adaptive SOP` in `v17:L310` is 100% dead-code fallback `[0,0,0,0,0,12,0] < 30` on `chb01` AND creates `LK-01` leakage + non-comparable `AUC-PR` if fixed without moving strictly inside `fit_train`).
- **SPH Supervision Defect (`AUD-07`):** `Config.sop_s` (`1740 s`) is dead code; `v17` assigns max urgency (`0.953–0.985`) to `0 <= tts < 60 s` while scoring alarms there as `FN_late`.

---

## 9. Split Protocol

- **Four-Way Strict Disjointness:** `fit_train`, `inner_validation`, `calibration`, `outer_test` enforced with automated `validate_split_manifest()` (`0` file/window/event/spillover overlaps).
- **Two Validated Manifests Generated (`split_seed = 42`, `SOP = 1800 s`):**
  1. **Protocol `A0` Reference ([chb01_split_manifest_A0.json](file:///e:/Predict-seizure/artifacts/phase01/chb01_split_manifest_A0.json)):** `7` file-level LOSO folds (retained strictly for controlled comparison against legacy `v17` behavior).
  2. **Protocol `A1` Leakage-Free Event-Dependency-Grouped LOSO ([chb01_split_manifest_A1.json](file:///e:/Predict-seizure/artifacts/phase01/chb01_split_manifest_A1.json)):** `5` atomic file-level folds via Union-Find merging `{evt_01, evt_02}` (`{chb01_03, 04}`), `{evt_03, evt_04}` (`{chb01_14, 15, 16}`), `{evt_05}` (`{17, 18}`), `{evt_06}` (`{20, 21}`), and `{evt_07}` (`{26}`), testing all `7/7` seizures once with `0` spillover leakage. *(Alternative `7-fold` `A1` with explicit tail masking on `03[3275:]` and `15[2822:]` queued for User/ChatGPT decision D1.)*

---

## 10. Known Leakage (`LK-01`..`LK-07` Verified Register)

- **`LK-01` (`L300–335`, `L501–504`):** Pre-split `Adaptive SOP` runs on test file (currently masked by `L310` 7/7 fallback bug; eliminate by fixing `SOP = 1800 s`).
- **`LK-02` (`L1135, L1147`):** `compute_entropy_norm_stats(h5path, tr_idx)` leaks `inner_val` into Median/IQR stats (`calib`/`test` clean).
- **`LK-03` (`L228–229`):** Full-EDF MNE `raw.filter` + `raw.notch_filter` leaks **`1,690` samples (`6.6016 s`, `235.59 µV`, `6.31` z-score)** past `window_end`.
- **`LK-04` (`L498–506, L1027–1069`):** `5/7` folds put predecessor EDFs (`03, 14, 15, 17, 20`) containing `496` true preictal windows into `TRAIN` labeled `y = 0`.
- **`LK-05` (`L361–365`):** Per-window Z-score erases slow circadian/sleep-stage power shifts.
- **`LK-06` (`L939–973, L1205, L1217`):** i.i.d. Hoeffding–Bentkus LTT ignores 50%-overlap EEG autocorrelation (`3x–19x` $n_{\text{eff}}$ inflation) AND shares `calib_idx` with Platt scaling.
- **`LK-07` (`L777, L812, L815, L846, L863`):** Coupled score/FP `thr_on/thr_off`, `fp[0]=1.0` warm-up spike, FA+TP double-counting on interictal bleed, and discontiguous FA merging.

---

## 11. Storage Architecture Recommendation & 12. CPU/GPU Recommendations

- **Recommended Shared Storage (`Option 9 + Option 2/4`, zero multi-GB cache created in Phase 01):**
  - **42 per-record continuous unfiltered canonical 22-ch $\mu\text{V}$ `float32` shards** (`.npy` / `.h5`, atomic writes + per-file SHA-256) = **`3.2888 GB` (`3.0630 GiB`)** (`0` overlap bloat, `0` Case 1 lookahead, serves **both** Branch A via GPU window-local `Case 2` transforms and Branch B via stateful causal `sosfilt(zi)` `Case 3`).
  - Plus locally precomputed `SE/SPE/PE` (**`7.63 MB`**) + pre-Z-score `5-band log-power` (**`12.71 MB`**) + manifests (**`1.85 MB`**) = **`3.3110 GB` (`3.0836 GiB`) total** — **`14.74x` smaller** than `v17`'s `48.82 GB` (`45.46 GiB`).
- **CPU vs GPU Partitioning:**
  - **Local 8C/16T CPU (`i7-10870H`):** EDF audit/export, canonical shard creation, **one-time** $O(N^2)$ entropy extraction via **single persistent 8-worker zero-TF pool + vectorized FFT `SPE`** (`~15–20 min` once), calibration/voter/Snyder post-processing (`< 20 ms/fold`), and `pytest` CI.
  - **Colab GPU (`T4 15 GiB` / `L4 22.5 GiB` VRAM):** Vectorized GPU augmentation/DSP adapters, batched neural training & inference across all 4 Branch A architectures and Branch B causal `TCN/GRU`, with **mandatory atomic per-fold checkpointing/resume** synced to Drive/output dir.

---

## 13. Estimated Resource Requirements (`C = 22` Canonical / `C = 23` Raw)

| Resource Budget | Canonical `C = 22` | Raw `C = 23` | Target Ceiling & Margin |
| :--- | :---: | :---: | :--- |
| **Raw 42 EDFs on Disk** | `1.7194 GB` (`1.6013 GiB`) | `1.7194 GB` (`1.6013 GiB`) | Local `E:` `219.33 GiB` free |
| **Recommended Shared Shards + Features** | **`3.3110 GB` (`3.0836 GiB`)** | `3.4614 GB` (`3.2237 GiB`) | `~1.5–2.7 min` Drive copy; `~33 GB` for 10 patients |
| **Legacy `v17` Monolithic HDF5 (`X+Xds`)** *(Rejected)* | `48.8156 GB` (`45.4630 GiB`) | `51.0344 GB` (`47.5295 GiB`) | `28.39x` raw EDFs (prohibitive) |
| **Colab Peak System RAM (100% Preload Recommended Shards)** | **`4.76 GB` (`4.44 GiB`)** *(or `1.6 GiB` memmap)* | `4.91 GB` (`4.58 GiB`) | Colab **`11.71 GiB` avail. (`12.67 GiB` total)** $\implies$ `>7.2 GiB` margin |
| **Colab Peak GPU VRAM (Branch A M1–M4, `B=64`, FP32)** | **`0.63–2.59 GiB`** (`0.44–1.56 GiB` FP16) | `+4.5%` | Colab T4 **`15.0 GiB`** (`4–17%` VRAM) |
| **Colab Peak GPU VRAM (Branch B `B=1` Streaming)** | **`0.31 GiB` FP32** (`0.24 GiB` FP16) | `+4.5%` | Runs `< 3 ms/window` even on CPU |

---

## 14. Data Contract Version

- **`DATA_CONTRACT_VERSION = "1.0.0"`** ([src/data/schema.py](file:///e:/Predict-seizure/src/data/schema.py), [docs/phase01/DATA_CONTRACT.md](file:///e:/Predict-seizure/docs/phase01/DATA_CONTRACT.md)): enforces all 16 mandatory `WindowIndexRecord` fields, explicit sentinels (`event_id = None/""`, `tts = NaN/null/""`), target-leakage guard (`validate_no_target_leakage_in_inputs`), dual Branch A/B tensor catalog, and both NumPy/PyTorch `[B, C, T]` and TF/Keras `[B, T, C]` axis adapters.

---

## 15. Test Commands & 16. Test Results

```powershell
& "E:\Predict-seizure\.venv\Scripts\python.exe" -m pytest E:\Predict-seizure\tests -v
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\scripts\validate_manifest.py
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\scripts\inspect_events.py
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\src
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\scripts
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\colab
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-paper-researcher\scripts\paper_citation_audit.py --audit-citations E:\Predict-seizure\docs\phase01
git hash-object E:\Predict-seizure\pipeline_3e_v17
& "E:\Predict-seizure\.venv\Scripts\colab.exe" --auth=oauth2 sessions
```
- **Verified Summary (Full receipts in [TEST_RESULTS.md](file:///e:/Predict-seizure/docs/phase01/TEST_RESULTS.md)):** `pytest`: **`24/24` passed** (`12.58 s`); `validate_manifest.py`: **`ok: true`** (`42/42` EDFs, `A0` 7 folds & `A1` 5 folds `0` errors); `eeg_ai_audit.py`: **`0` errors, `0` warnings** (`src`, `scripts`, `colab`); `paper_citation_audit.py`: **`0` placeholders**; `01_dataset_audit.ipynb`: `nbformat 4.5`, `6/6` executed, `0` Windows drives; `pipeline_3e_v17` SHA unchanged; Colab active sessions: **`0`** (Colab GPU intentionally **NOT RUN** in Phase 01).

---

## 17. Open Issues (Classified Across Phases 02–06)

- **Phase 02 (Critical Fixes & Clean Baseline):** Fix `AUD-20` `(B,B)` loss broadcast; fix `AUD-26` (`LK-02`) `inner_val` entropy stat leakage; fix `AUD-10` (`LK-03`) full-EDF MNE lookahead via `Case 2` window-local filtering + US `60 Hz`-only notch (`AUD-06`); fix `AUD-12` (`LK-04`) cross-file spillover; fix `AUD-13` (`LK-01`) fixed `SOP=1800s`; fix `AUD-22/23` (`LK-07`) decoupled voter + warm-up guard + alarm-onset scoring + `TIW`/`Snyder p`/`CI`; fix `AUD-24` Platt positive-slope guard; fix `AUD-27` 3-seizure `inner_val` guard; fix `AUD-01/02/04/05/15/17/29/30` determinism, portable paths, config-hashed cache, fold-level atomic resume, and full JSON schema; eliminate `48.8 GB` HDF5 monolith (`AUD-16/19`) via `3.31 GB` canonical shards.
- **Phase 03 (Branch A Multi-Architecture & Feature Engineering):** Build & benchmark `Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`; native `256 Hz` strided/patch stems vs `128 Hz` ablation; `LK-05` circadian log-band-power context (`AUD-14`); diagnose `chb01_15` / `chb01_18` failure modes; class-weighted/Focal full-data training vs static 2:1 undersampling (`AUD-28`); synced augmentation (`AUD-18`); `C=22` vs `C=21` (`P7-T7`) ablation; `post_ictal_s` (`120s` vs `300s`) and `SPH` supervision (`AUD-07`) ablations.
- **Phase 04 (Calibration & Clinical Alarm Optimization):** Split/cross-fitted monotonic calibration (`Temperature` vs guarded `Platt`), AR(1) $n_{\text{eff}}$ LTT / episode-FAR control (`AUD-25`, `LK-06`), EWMA vs Firing Power hysteresis optimization strictly on `val`/`calib`.
- **Phase 05 (Branch B Causal Real-Time 256 Hz Streaming):** Stateful `sosfilt(..., zi=state)` + gap-reset streaming simulator on all 42 EDFs, causal `TCN`/unidirectional `GRU` models, `max_abs_diff == 0.0` end-to-end CI test, `< 50 ms` GPU / `< 250 ms` CPU latency audit, Branch A vs B Pareto analysis.
- **Phase 06 (Multi-Patient Generalization & Publication):** Zero-touch validation on `chb02` (3-seizure stress test) and multi-patient CHB-MIT cohort (`chb02–chb24`), pseudo-prospective chronological check (`Carmo 2024`), final reproducibility archive & manuscript.

---

## 18. Dependencies & 19. Authorization Status

- **Pinned Verified Environments:**
  - *Local `.venv` (`Python 3.12.6`):* `numpy 2.5.5`, `scipy 1.18.1`, `mne 1.13.2`, `antropy 0.2.3`, `h5py 3.14.0`, `scikit-learn 1.9.1`, `tensorflow_cpu 2.21.0`, `torch 2.9.1+cpu`, `pytest 9.1.1`, `colab.exe 0.8.0`.
  - *Colab VM (`Python 3.13.18`):* `numpy 2.4.6`, `scipy 1.16.3`, `h5py 3.14.0`, `scikit-learn 1.6.1`, `tensorflow 2.21.0`, `torch 2.14.1` (`mne`, `antropy`, `zarr` NOT preinstalled — bypassed by pre-extracting canonical shards + entropy locally!).
- **Authorization Status:**
  - **Phase 01 Deliverables:** **`READY_FOR_REVIEW`** (awaiting User / ChatGPT sign-off to promote to `ACCEPTED`).
  - **Google Colab OAuth2:** Authenticated (`myshine2k5@gmail.com`, free dynamic tier, `0.00` compute units, `0` active sessions).
  - **Google Drive Mount:** **`READY_WITH_INTERACTIVE_USER_CONSENT`** (requires user browser confirmation on interactive Colab sessions; CLI `upload`/`download` works non-interactively).
  - **Phase 02 Colab GPU Execution:** **`WAITING_FOR_AUTHORIZATION`** (strictly held until Phase 01 review completes).

---

## 20. Những quyết định cần Người dùng hoặc ChatGPT review

Full context & options documented in [REVIEW_FOR_CHATGPT.md](file:///e:/Predict-seizure/docs/phase01/REVIEW_FOR_CHATGPT.md#L168-L194):
1. **D1:** Primary `A1` split protocol — `5-fold` file-atomic Union-Find vs `7-fold` tail-masked (+ 5-fold sensitivity check).
2. **D2:** Standardize Phase 02–05 deep learning framework on **PyTorch** (with exact `71,937`-param parity check) vs maintaining TF/Keras + PyTorch.
3. **D3:** Training supervision policy for the `84` `SPH` (`0 <= tts < 60 s`) windows (`exclude` vs `plateau` vs `v17` countdown).
4. **D4:** Confirm `post_ictal_s = 120 s` for Phase 02 baseline parity (ablate `300 s` in Phase 03).
5. **D5:** Calibration & threshold upgrade (1-DOF Temperature / positive-slope Platt + $n_{\text{eff}}$ LTT / episode-FAR + decoupled Firing Power).
6. **D6:** Confirm `AUC-PR >= 0.50` as stretch target on full 42 EDFs (`6.8–8.5%` base rate) while gating success on `Sensitivity >= 6/7`, `FAR <= 0.50/h`, `TIW`, `Warning Time >= 120 s`, and `Snyder (2008)` $p < 0.05$.
7. **D7:** Confirm controlled Phase 02 bug-fix ablation ladder on `CNN-BiLSTM` before launching Phase 03 architectures (`CNN-TCN`, `Transformer`, `ViT`).

---

## 21. Công việc chính xác cần tiếp tục trong Phase 02

1. Lock decisions `D1–D7` and mark `P01.00–P01.17` `ACCEPTED`.
2. Run local 8C/16T builder script to generate the **`3.31 GB`** canonical 22-ch raw $\mu\text{V}$ `float32` shard store + one-time `SE/SPE/PE` (`7.63 MB`) + pre-Z-score `log-band-power` (`12.71 MB`) with per-file SHA-256 checksums; sync bundle to Drive/Colab.
3. Implement modular `src/{features,models,evaluation,training}/` fixing `AUD-20`, `LK-02`, `LK-03` (`Case 2` / `60 Hz` notch), `LK-04` (`A1`), `LK-07` (decoupled voter + episode-onset scoring), `AUD-24`, `AUD-27`, and atomic per-fold checkpoint/resume — verified by real-tensor `pytest` tests before touching Colab GPU.
4. Open first authorized Colab GPU (`T4`/`L4`) session to run the 42-EDF `CNN-BiLSTM` clean baseline + controlled ablation ladder, log `nvidia-smi` VRAM/runtime, and deliver `docs/phase02/BASELINE_RESULTS.md` + `REVIEW_FOR_CHATGPT.md` (Phase 02).

---

## 22. Section 23 — Complete 28-Item Phase 01 Acceptance Checklist (`VERIFIED`)

| # | Acceptance Criterion (Verbatim Section 23) | Status | Verification Tier & Exact Evidence |
|---:|---|:---:|---|
| 1 | Đã audit repository thực tế. | [x] | Static / Local: [SOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/SOURCE_AUDIT.md) |
| 2 | Đã xác định source commit và local changes. | [x] | Static / Local: `main` @ `1e3c2740`, `pipeline_3e_v17` `2f12a62c`, `M .gitignore` |
| 3 | Đã đọc hoặc ghi rõ tình trạng DOCX. | [x] | Static / Local: Full XML read + 29-EDF forensic proof ([SOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/SOURCE_AUDIT.md#L42-L58)) |
| 4 | Đã xác minh official file list của `chb01`. | [x] | Real 42-EDF: Official PhysioNet `RECORDS` (`42` files; `28,35,44,45` absent upstream) |
| 5 | Đã kiểm tra đủ 42 EDF thực tế hoặc ghi rõ file còn thiếu. | [x] | Real 42-EDF: `42/42` EDFs + `7/7` `.seizures` matched `SHA256SUMS.txt` (`0` missing) |
| 6 | Đã xác minh 7 seizure events. | [x] | Real 42-EDF: `chb01_seizure_events.csv` (`0.0 s` diff `.seizures` vs `summary.txt`) |
| 7 | Đã tạo dataset manifest. | [x] | Real 42-EDF / Local: `data_manifests/chb01_*` (`validate_manifest.py` `ok: true`) |
| 8 | Đã kiểm tra EDF integrity. | [x] | Real 42-EDF: Binary header + MNE `preload=False` (`0` byte truncations, `42/42` OK) |
| 9 | Đã kiểm tra channel mapping. | [x] | Real 42-EDF + Synthetic: `T8-P8` bit-identical (`C=22`), `T7-P7`/`P7-T7` `r=-1.0`, `test_channel_mapping.py` (5/5) |
| 10 | Đã xây dựng patient-level timeline. | [x] | Real 42-EDF + Synthetic: `chb01_patient_timeline.{csv,json}`, `test_timeline.py` (3/3) |
| 11 | Đã phân tích recording gaps. | [x] | Real 42-EDF: `17,989.0 s` gaps, 5 segments (`243s, 47s, 10197s, 7222s` + `3–16s`) |
| 12 | Đã điều tra file 21. | [x] | Real 42-EDF: Exact `1230s + 243s + 327s = 1800s` + diagram ([CHB01_SEIZURE_COVERAGE.md](file:///e:/Predict-seizure/docs/phase01/CHB01_SEIZURE_COVERAGE.md#L31-L61)) |
| 13 | Đã phân tích preictal coverage của cả 7 events. | [x] | Real 42-EDF: 7 events × 6 SOPs `[600..3000]` under `A0` & `A1` (`chb01_seizure_coverage_by_sop.csv`) |
| 14 | Đã audit labeling boundaries. | [x] | Static + Synthetic: 11 boundary cases ([LABELING_AND_SPLIT_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/LABELING_AND_SPLIT_AUDIT.md), `test_label_boundaries.py` 2/2) |
| 15 | Đã audit Adaptive SOP. | [x] | Static + Real Summary: `L310` 7/7 dead-code fallback + `LK-01` & `AUC-PR` proof |
| 16 | Đã audit LOSO và data leakage. | [x] | Static + Real Summary: 15-axis leakage matrix (`LK-01..LK-07`, `AUD-26/27`) |
| 17 | Đã thiết kế split manifest. | [x] | Real 42-EDF: `chb01_split_manifest_A0.json` (7 folds) & `chb01_split_manifest_A1.json` (5 folds) |
| 18 | Đã có overlap validation. | [x] | Synthetic + Real 42-EDF: `validate_split_manifest()`, `test_split_integrity.py` (4/4), `validate_manifest.py` (`0` errors) |
| 19 | Đã audit look-ahead dependency. | [x] | Static + Synthetic: `Case 1/2/3` (`6.6016 s` MNE leak vs `0.0` Branch B), `test_future_dependency.py` (5/5) |
| 20 | Đã nghiên cứu full-rate EEG và downsampling. | [x] | Static + Synthetic: `256/200/128 Hz` Bode + aliasing (`sampling_rate_freq_response.{json,png}`) |
| 21 | Đã phân tích CPU/GPU. | [x] | Static + Local Bench + Colab CPU Probe: 18 microbenchmarks + 7-col table ([CPU_GPU_RESOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/CPU_GPU_RESOURCE_AUDIT.md)); *Colab GPU NOT RUN by rule* |
| 22 | Đã ước tính RAM và storage. | [x] | Derived + Real 42-EDF: Exact `GB`/`GiB`, `C=22`/`23`, System RAM vs GPU VRAM, 9×10 storage matrix |
| 23 | Đã thiết kế shared data contract. | [x] | Static + Synthetic: `DATA_CONTRACT_VERSION = "1.0.0"` (`src/data/schema.py`, [DATA_CONTRACT.md](file:///e:/Predict-seizure/docs/phase01/DATA_CONTRACT.md)) |
| 24 | Đã có dataset audit notebook. | [x] | Real 42-EDF + Local Exec: [colab/01_dataset_audit.ipynb](file:///e:/Predict-seizure/colab/01_dataset_audit.ipynb) (`nbformat 4.5`, `6/6` executed, `0` Windows drives) |
| 25 | Đã chạy các tests phù hợp. | [x] | Local + Synthetic + Real 42-EDF: `24/24` `pytest`, `validate_manifest`, `eeg_ai_audit`, `paper_citation_audit` ([TEST_RESULTS.md](file:///e:/Predict-seizure/docs/phase01/TEST_RESULTS.md)) |
| 26 | Đã tạo báo cáo khoa học và nguồn tham khảo. | [x] | Static / Full-Text API: [RESEARCH_REFERENCES.md](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md) (`0` placeholders) & [THEORY_AND_EXPLANATION.md](file:///e:/Predict-seizure/docs/phase01/THEORY_AND_EXPLANATION.md) (10×8-step) |
| 27 | Đã tạo `REVIEW_FOR_CHATGPT.md`. | [x] | Independent Critical Review: All 15 mandatory questions ([REVIEW_FOR_CHATGPT.md](file:///e:/Predict-seizure/docs/phase01/REVIEW_FOR_CHATGPT.md)) |
| 28 | Đã tạo `HANDOFF_PHASE01.md`. | [x] | Governance Handoff: This document (all 21 Section 24 fields + 28 Section 23 criteria) |
