# Phase 01 Automated Verification & Test Results (`TEST_RESULTS.md`)

> **Verification Lead:** `lead-verifier` (Independent Integration & Critical Reviewer)  
> **Workspace:** `E:\Predict-seizure` | **Python Environment:** `E:\Predict-seizure\.venv\Scripts\python.exe` (`Python 3.12.6`, `pytest 9.1.1`)  
> **Git Baseline Snapshot:** `main` @ `1e3c27402289c643f4187f157d0fb9008b82e9b1`  
> **Read-Only Legacy Baseline Integrity:** `git hash-object pipeline_3e_v17` = `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (`VERIFIED`, unchanged)  
> **Epistemic Boundary:** Every pass/fail record below comes directly from executed commands in this workspace. **Colab GPU execution was intentionally NOT performed in Phase 01** in strict compliance with Phase 01 governance rules.

---

## 1. Executive Verification Summary

| Verification Gate | Command / Tool | Result | Exact Count / Metric | Verification Tier |
| :--- | :--- | :---: | :--- | :--- |
| **Read-Only Baseline Guard** | `git hash-object pipeline_3e_v17` & `git diff -- pipeline_3e_v17 README.md requirements.txt` | **PASS** | SHA `2f12a62c40518fa9da7c7af423e68a71f1c0493a`; empty diff | Static Inspection / Local Execution |
| **Full Unit & Scientific Test Suite** | `pytest E:\Predict-seizure\tests -v` | **PASS** | **`24 / 24` passed** (`0` failed, `0` skipped) in `12.58 s` across **6 test modules** | Synthetic Test + Real 42-EDF Test + Local Execution |
| **Manifest & Live 42-EDF Disk Validation** | `python scripts/validate_manifest.py` | **PASS** | `ok: true`; **`42 / 42` EDFs** SHA-256 matched; `A0` (`7` folds) & `A1` (`5` folds) `0` errors / `0` warnings | Real 42-EDF Test + Local Execution |
| **Seizure Timeline & Coverage CLI** | `python scripts/inspect_events.py` | **PASS** | `42` records, `7` seizures, `5` segments, `145,988.0 s` recorded, `17,989.0 s` gaps | Real 42-EDF Test + Local Execution |
| **Static EEG Code & Leakage AST Audit** | `eeg_ai_audit.py --audit-code {src,scripts,colab}` | **PASS** | `src/` (`10` `.py`), `scripts/` (`4` `.py`), `colab/` (`1` `.ipynb`): **`0` errors, `0` warnings**, `0` hardcoded OS drive paths | Static Inspection / Local Execution |
| **Portable Audit Notebook Verification** | JSON `nbformat` + execution + drive-path scan on `colab/01_dataset_audit.ipynb` | **PASS** | `nbformat 4.5`; **`6 / 6`** code cells executed with outputs; `0` errors; **`0` Windows drive path strings** | Real 42-EDF Test + Local Execution |
| **Citation & Placeholder DOI Audit** | `paper_citation_audit.py --audit-citations docs/phase01` | **PASS** | **`0` placeholder issues**, `34` unique verified DOIs, `3` arXiv IDs, `43` PMID/PMCIDs | Static Inspection / Web-API Verified |
| **Deterministic DSP & Lookahead Audits** | `tests/test_future_dependency.py` & `sampling_rate_freq_response.json` | **PASS** | `5 / 5` future-dependency tests passed; `4,097`-pt Bode + `10 s` sine-tone aliasing verified | Synthetic Test + Local Execution |
| **TF `2.21.0` Loss-Broadcast Proof** | Inline execution of `pipeline_3e_v17:L714-723` | **VERIFIED BUG** | Confirmed `(B,) x (B,1) -> (B,B)` & `(B,1) x (B,) -> (B,B)` outer product (`4x4` matrix) | Synthetic Test + Local Execution |
| **CPU Resource Microbenchmarks** | `python scripts/audit_resources.py` -> `environment_and_benchmark.json` | **PASS** | Pure kernel bench `10.697 s` (`< 20 s`); `18` timed kernels (`SE=279.45 ms/win`, HDF5 `8.90x` amp) | Synthetic Test + Local Execution |
| **Google Colab CPU-Only Live Probe** | `colab.exe --auth=oauth2` (`whoami`, `usage`, `run` CPU, `upload/download`, `stop`, `sessions`) | **PASS** | `AMD EPYC 7B12` (2 vCPU, `12.67 GiB` RAM); 4,096 B SHA-256 round-trip match; **`0` active sessions** | Colab CPU Execution |
| **Google Colab GPU Training / Probe** | *Intentionally withheld per Phase 01 rule* | **NOT RUN (BY DESIGN)** | `0` GPU runtimes opened; `0` neural training runs executed in Phase 01 | Colab GPU Execution *(Deferred to Phase 02)* |

---

## 2. Explicit Breakdown by Verification Tier (No Conflation Rule)

Per Section 23 governance rules, every verified fact in Phase 01 is explicitly classified by *how* it was verified:

### 2.1 Static Inspection (`VERIFIED` via Code / Header / API Reading)
- Line-by-line audit of all `1,390` lines of [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17) (`Modules 1–11`, `AUD-01..AUD-31`), [README.md](file:///e:/Predict-seizure/README.md) (`3E v4`), [requirements.txt](file:///e:/Predict-seizure/requirements.txt), and `git log` history (`v4 -> v5 -> v16 -> v17`, including `54342dd` vs `61eb583`).
- Full XML text and table extraction from [EEG_seizure_prediction_tai_lieu_trao_đổi.docx](file:///e:/Predict-seizure/EEG_seizure_prediction_tai_lieu_trao_%C4%91%E1%BB%95i.docx) (`zipfile` + `word/document.xml`), plus deterministic replay confirming the DOCX metrics came from a **29-EDF subset** (`chb01_01..30`, `24.4083 h`, `10 FA -> 0.4097/h`).
- Direct source inspection of `scipy.signal.decimate` (`scipy 1.18.1`) proving `ftype='fir', zero_phase=True` calls single-pass 41-tap Hamming `resample_poly` (NOT `filtfilt`).
- Static AST compliance scans via `eeg_ai_audit.py` across `src/` (`10` files), `scripts/` (`4` files), and `colab/` (`1` notebook): **`0` errors, `0` warnings**.
- Multi-source scholarly verification (Crossref, OpenAlex, NCBI E-utilities, Europe PMC JATS XML full text) of all 5 starter papers (including verifying **`PMC13318060` exists** as *Alasade et al. 2026*, *Cureus* 18(5):e109989, `DOI: 10.7759/cureus.109989`), 11 foundational pillars, and 2023–2026 seizure prediction papers, plus `paper_citation_audit.py` zero-placeholder check.

### 2.2 Synthetic Test (`VERIFIED` via Deterministic In-Memory / Numerical Experiments)
- **Future-Dependency Look-Ahead Audit (`tests/test_future_dependency.py`, `5/5` passed):** Identical `60 s`, `4`-channel, `256 Hz` signals for $t < 30.0\text{ s}$ with `400 µV` step + `200 µV` `25 Hz` burst at $t \ge 30.0\text{ s}$:
  - Case 1c (`v17` MNE bandpass + `[50, 60]` notch cascade): **`max_abs_diff = 235.5897 µV`**, leakage radius **`1,690` samples (`6.6016 s`)** past `window_end`; end-to-end decimated model input `max_abs_diff = 6.3068` z-score units.
  - Case 2a (window-local `[20s, 30s)`): **`0.0`** external leakage past `30.0 s`, but Case 2b leaks `9.0 s` internally within the 10-s buffer (`229.11 µV` delta) and Case 2c leaks `9` decimated samples (`0.0703 s`, `33.59 µV`).
  - Case 3 (Branch B causal `sosfilt(..., zi=...)` + `zero_phase=False`): exact **`max_abs_diff = 0.0`**, and `0.0 µV` discrepancy between 1-s chunked streaming and continuous full-stream filtering.
- **Sampling-Rate & Gamma Aliasing Proof (`artifacts/phase01/sampling_rate_freq_response.json`):** `scipy 1.18.1` `freqz`/`sosfreqz` + 10-s unit sine-tone injection at `40, 55, 62, 66, 68, 70 Hz` proving `v17`'s `128 Hz` FIR-41 folds `66 -> 62 Hz` (`11.28%`), `68 -> 60 Hz` (`3.80%`), `70 -> 58 Hz` (`0.87%`) while losing `33.42%` of `55–64 Hz` white Gamma energy (`22.39%` total unaliased Gamma loss).
- **TensorFlow `2.21.0` `asymmetric_focal_huber_loss` Broadcasting Reproduction:** Direct execution of `pipeline_3e_v17:L714-723` proved `h.shape == (4,)`, `focal_w.shape == (4, 4)` (1D `y_true`) or `(4, 1)` (2D `y_true`), and `prod.shape == (4, 4)` in **both** cases!
- **Boundary, Channel & Split Rejection Unit Tests (`tests/test_{annotations,timeline,channel_mapping,label_boundaries,split_integrity}.py`):** Verified all 11 labeling boundary cases, `25:xx:xx` midnight rollover, overlapping timestamps, duplicate/reordered/missing/auxiliary channels, sampling-rate mismatch rejection, target-leakage payload guard, and split overlap rejection.
- **CPU Kernel Microbenchmarks (`scripts/audit_resources.py`):** Timed `18` deterministic DSP/entropy/HDF5 operations on synthetic `256 Hz` windows (`10.697 s` kernel runtime).

### 2.3 Real 42-EDF Test (`VERIFIED` on All 42 Official Physical `chb01` EDF Recordings)
- All **42 / 42** official `chb01` EDF recordings (`1,719,412,736` bytes = `1.7194 GB` / `1.6013 GiB`) and **7 / 7** WFDB `.edf.seizures` sidecars staged in `EEG dataset/chb01/` and verified byte-for-byte against official PhysioNet `https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt` (`upstream_sha256_all_matched = true`).
- Binary 256-byte + `256 * 23`-byte EDF headers AND `mne.io.read_raw_edf(..., preload=False)` verified across `42 / 42` files: `0` truncated bytes, `0.0 s` clock discrepancy against `chb01-summary.txt`, uniform `256.0 Hz`, `145,988.0 s` (`40.5522 h`) recorded across `163,977.0 s` (`45.5492 h`) wall-clock span (`17,989.0 s` gaps, `5` segments).
- **42-File Empirical `T8-P8` & `T7-P7`/`P7-T7` Signal Proof (`37,372,928` samples/channel):**
  - `T8-P8-0` (Ch 15) vs `T8-P8-1` (Ch 23): **`100%` bit-identical in raw `int16`** (`max_abs_diff = 0 LSB = 0.0 uV`, `Pearson r = 1.0`) across all 42 files.
  - `T7-P7` (Ch 3) vs `P7-T7` (Ch 19): **`Pearson r = -1.0000000000`**, `max |T7-P7 + P7-T7| = 1 LSB` (`0.39072039 uV`) across all 42 files (rank-21 collinearity inside `C = 22`).
- Exact real-dataset window indexing & split validation across all 6 SOP candidates `[600, 900, 1200, 1800, 2400, 3000] s` (`29,155` raw windows, `268` excluded, **`28,887` valid windows**; `A0` 7 folds & `A1` 5 dependency-grouped folds verified with `0` errors / `0` warnings).
- Portable audit notebook [01_dataset_audit.ipynb](file:///e:/Predict-seizure/colab/01_dataset_audit.ipynb) executed end-to-end (`nbclient`) against real manifests and real `chb01_20`/`chb01_21` artifacts.

### 2.4 Local Execution (`VERIFIED` on Local Windows Workstation)
- Host: `Windows-10-10.0.19045-SP0`, `Intel Core i7-10870H` (8C/16T), `34.18 GB` (`31.84 GiB`) System RAM, `E:\` `235.50 GB` (`219.33 GiB`) free, `GTX 1650 Ti` (`4096 MiB` VRAM, unbound in CPU-only `.venv`).
- Executed all scripts (`audit_dataset.py`, `validate_manifest.py`, `inspect_events.py`, `audit_resources.py`), all 6 `pytest` modules, `eeg_ai_audit.py`, `paper_citation_audit.py`, and `01_dataset_audit.ipynb`.

### 2.5 Colab CPU Execution (`VERIFIED` Live, Zero GPU, Zero Leaked Sessions)
- Live ephemeral probe `phase01-cpu-probe` via `"E:\Predict-seizure\.venv\Scripts\colab.exe" --auth=oauth2` (**strictly without `--gpu` / `--tpu`**):
  - Confirmed `Linux-6.6.159+`, `Python 3.13.18`, `AMD EPYC 7B12` (1 physical / 2 logical vCPUs), `13.61 GB` (`12.67 GiB`) total / `12.58 GB` (`11.71 GiB`) available System RAM, `/content` `115.55 GB` (`107.62 GiB`) free disk.
  - Confirmed preinstalled `tensorflow 2.21.0`, `torch 2.14.1+cpu`, `h5py 3.14.0`, and absence of `mne`, `antropy`, `zarr`.
  - Verified 4,096-byte `/content` `upload` $\to$ `download` exact SHA-256 parity (`f965b526538d757ca2d6114af6517c57cbcb3650b71d8cfb92046a04ef2f566b`).
  - Confirmed clean VM shutdown (`[colab] No active sessions found on server.`).

### 2.6 Colab GPU Execution (`INTENTIONALLY NOT RUN` in Phase 01)
- Zero Colab GPU sessions were requested or opened during Phase 01, and zero deep-learning training epochs were run (per Phase 01 hard scope constraint). GPU training benchmarks (`T4` / `L4`) are explicitly scheduled for Phase 02.

---

## 3. Exact Commands & Real Output Receipts

### 3.1 Full `pytest` Run (`24 / 24` Passed)
```powershell
& "E:\Predict-seizure\.venv\Scripts\python.exe" -m pytest E:\Predict-seizure\tests -v
```
Real stdout receipt (`exit code 0`):
```text
============================= test session starts =============================
platform win32 -- Python 3.12.6, pytest-9.1.1, pluggy-1.6.0 -- E:\Predict-seizure\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: E:\Predict-seizure
plugins: platformdirs-4.14.7, anyio-4.14.2, cov-7.1.0
collecting ... collected 24 items

tests/test_annotations.py::test_parse_real_chb01_summary_file PASSED     [  4%]
tests/test_annotations.py::test_parse_multi_channel_block_and_multi_seizure_summary PASSED [  8%]
tests/test_annotations.py::test_clock_rollover_helpers_and_records_sha256_parsers PASSED [ 12%]
tests/test_annotations.py::test_binary_edf_header_mne_and_truncation_integrity PASSED [ 16%]
tests/test_annotations.py::test_canonical_record_id_is_deterministic_and_independent_of_missing_files PASSED [ 20%]
tests/test_channel_mapping.py::test_duplicate_channel_comparison_cases PASSED [ 25%]
tests/test_channel_mapping.py::test_duplicate_channel_edf_real_read PASSED [ 29%]
tests/test_channel_mapping.py::test_auxiliary_detection_and_strip_suffix PASSED [ 33%]
tests/test_channel_mapping.py::test_channel_mapping_reorder_extra_duplicate_missing_and_sfreq PASSED [ 37%]
tests/test_channel_mapping.py::test_data_contract_sentinels_branch_b_and_target_leakage_guard PASSED [ 41%]
tests/test_future_dependency.py::test_case1_mne_load_edf_leaks_future_samples PASSED [ 45%]
tests/test_future_dependency.py::test_case1e_full_recording_sosfiltfilt_leaks_across_prefix PASSED [ 50%]
tests/test_future_dependency.py::test_case2_window_local_is_buffer_causal_but_internally_non_causal PASSED [ 54%]
tests/test_future_dependency.py::test_case3_branch_b_causal_streaming_has_exact_zero_future_leakage PASSED [ 58%]
tests/test_future_dependency.py::test_persisted_artifact_matches_live_audit PASSED [ 62%]
tests/test_label_boundaries.py::test_all_9_core_interval_boundary_cases PASSED [ 66%]
tests/test_label_boundaries.py::test_cases_10_and_11_recording_gap_and_chb01_20_21_exact_anatomy PASSED [ 70%]
tests/test_split_integrity.py::test_a0_and_a1_splits_on_real_chb01_summary_zero_leakage PASSED [ 75%]
tests/test_split_integrity.py::test_split_reproducibility_and_global_rng_isolation PASSED [ 79%]
tests/test_split_integrity.py::test_split_validator_rejects_record_overlap_and_missing_record PASSED [ 83%]
tests/test_split_integrity.py::test_manifest_roundtrip_and_bundle_validator PASSED [ 87%]
tests/test_timeline.py::test_real_chb01_timeline_midnight_rollovers_and_gaps PASSED [ 91%]
tests/test_timeline.py::test_chb01_20_21_exact_1800s_preictal_anatomy_and_6_sops PASSED [ 95%]
tests/test_timeline.py::test_synthetic_25h_rollover_overlap_and_zero_cross_boundary_windows PASSED [100%]

============================= 24 passed in 12.58s =============================
```

### 3.2 Manifest & 42-EDF Disk Validation (`scripts/validate_manifest.py`)
```powershell
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\scripts\validate_manifest.py
```
Real stdout receipt (`exit code 0`):
```json
{
  "ok": true,
  "patient_id": "chb01",
  "manifest_bundle": {
    "ok": true,
    "n_records": 42,
    "n_seizure_events": 7,
    "dataset_sha256_fingerprint": "97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957",
    "error_count": 0,
    "errors": []
  },
  "disk_edf_verification": {
    "checked": true,
    "n_verified_ok": 42,
    "errors": []
  },
  "split_A0_validation": {
    "ok": true,
    "n_folds_checked": 7,
    "errors": [],
    "warnings": []
  },
  "split_A1_validation": {
    "ok": true,
    "n_folds_checked": 5,
    "errors": [],
    "warnings": []
  }
}
```

### 3.3 Seizure Event & Timeline Inspection (`scripts/inspect_events.py`)
```powershell
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\scripts\inspect_events.py
```
Real stdout receipt (`exit code 0`):
```text
=== chb01 Seizure Event & Timeline Inspection ===
Records: 42 | Seizures: 7 | Segments: 5 | Recorded: 145988.0s (40.55h) | Total Gap: 17989.0s

Event ID      | Record ID     | EDF File     | Onset..Offset (Dur) | Prev Gap | ISI (s) | A0 EW@1800 | A1 EW@1800 | A1 Files @1800s
------------------------------------------------------------------------------------------------------------------------------
chb01_evt_01  | chb01_rec_003 | chb01_03.edf | 2996..3036 ( 40s)  |       7s |       - |        348 |        348 | chb01_03.edf
chb01_evt_02  | chb01_rec_004 | chb01_04.edf | 1467..1494 ( 27s)  |       8s |    2039 |        280 |        346 | chb01_03.edf, chb01_04.edf
chb01_evt_03  | chb01_rec_015 | chb01_15.edf | 1732..1772 ( 40s)  |       7s |   39930 |        333 |        346 | chb01_14.edf, chb01_15.edf
chb01_evt_04  | chb01_rec_016 | chb01_16.edf | 1015..1066 ( 51s)  |       7s |    2850 |        190 |        346 | chb01_15.edf, chb01_16.edf
chb01_evt_05  | chb01_rec_018 | chb01_18.edf | 1720..1810 ( 90s)  |       7s |    7869 |        331 |        346 | chb01_17.edf, chb01_18.edf
chb01_evt_06  | chb01_rec_021 | chb01_21.edf |  327..420  ( 93s)  |     243s |    8637 |         52 |        298 | chb01_20.edf, chb01_21.edf
chb01_evt_07  | chb01_rec_026 | chb01_26.edf | 1862..1963 (101s)  |       8s |   19478 |        348 |        348 | chb01_26.edf
```

### 3.4 Static EEG Code Audit (`eeg_ai_audit.py`), Notebook Check, Baseline Guard & Colab Sessions
```powershell
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\src
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\scripts
& "E:\Predict-seizure\.venv\Scripts\python.exe" E:\Predict-seizure\.agents\skills\eeg-ai-auditor\scripts\eeg_ai_audit.py --audit-code E:\Predict-seizure\colab
git hash-object E:\Predict-seizure\pipeline_3e_v17
git diff -- pipeline_3e_v17 README.md requirements.txt
& "E:\Predict-seizure\.venv\Scripts\colab.exe" --auth=oauth2 sessions
```
Real stdout summary (`exit code 0` on all commands):
- `src/`: `scanned_python_files: 10`, `error_count: 0`, `warning_count: 0`, `findings: []`
- `scripts/`: `scanned_python_files: 4`, `error_count: 0`, `warning_count: 0`, `findings: []`
- `colab/`: `scanned_notebooks: 1`, `error_count: 0`, `warning_count: 0`, `findings: []`
- `colab/01_dataset_audit.ipynb` JSON inspection: `nbformat: 4`, `nbformat_minor: 5`, `total_cells: 12`, `code_cells: 6`, `executed_code_cells: 6`, `cells_with_outputs: 6`, `error_outputs: 0`, `windows_drive_count: 0`
- `git hash-object pipeline_3e_v17`: `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (exact match); `git diff -- pipeline_3e_v17 README.md requirements.txt`: empty
- `colab.exe --auth=oauth2 sessions`: `[colab] No active sessions found on server.`

### 3.5 Independent TensorFlow `2.21.0` Loss-Broadcasting Proof (`pipeline_3e_v17:L714-723`)
Direct execution of `asymmetric_focal_huber_loss` from `pipeline_3e_v17` in `.venv` (`TF 2.21.0`):
```text
TF version: 2.21.0
  y_true: (4,) y_pred: (4, 1) h: (4,) focal_w: (4, 4) prod: (4, 4)
Case A: y_true (B,), y_pred (B,1): 0.004355086
  y_true: (4, 1) y_pred: (4, 1) h: (4,) focal_w: (4, 1) prod: (4, 4)
Case B: y_true (B,1), y_pred (B,1): 0.0006798799
```
Independently confirms `AUD-20`: even when `y_true` is reshaped to `(B, 1)`, `tf.keras.losses.huber(y_true, y_pred)` reduces `axis=-1` to `(B,)`, broadcasting `asym_w * focal_w * h` into a `(B, B)` outer product matrix!

---

## 4. Independent Cross-Artifact Discrepancies Caught & Resolved During Integration

During independent review of all 5 domain workers' deliverables before final sign-off, `lead-verifier` identified and resolved **three genuine cross-artifact defects** (each routed back to its owning worker — zero cross-ownership file edits):

1. **`scipy.signal.decimate(..., ftype="fir", zero_phase=True)` Mechanism (`#13` $\to$ `#15` RESOLVED):**
   - *Catch:* `SOURCE_AUDIT.md:L112`, `BRANCH_B_CAUSAL_REQUIREMENTS.md:L18`, and `tests/test_future_dependency.py:L321` originally described `decimate(..., ftype='fir', zero_phase=True)` as running a 41-tap FIR twice via `filtfilt` (`81-tap`, `padlen=123`), conflicting with `SAMPLING_RATE_RESEARCH.md:L27`.
   - *Independent Proof:* `inspect.getsource(scipy.signal.decimate)` in `scipy 1.18.1` verified single-pass 41-tap Hamming `resample_poly(x, 1, q, window=b)` (`half_len = 20` samples = `78.125 ms`, `padtype="constant"`, matching both the `-6.01 dB @ 64 Hz` Bode point and the `9`-decimated-sample leakage radius).
   - *Fix Verified:* `source-auditor` updated all 3 files, regenerated `lookahead_synthetic_audit.json`, and passed `5/5` `pytest`.
2. **Speculative Filenames in Vietnamese Textbook (`#13` $\to$ `#14` RESOLVED):**
   - *Catch:* `THEORY_AND_EXPLANATION.md` (`L49`, `L187`, `L229`) referenced non-existent paths (`test_timeline_and_labels.py`, `test_no_overlap_leakage.py`, `split_manifest.json`).
   - *Fix Verified:* `research-theory` aligned all 3 links to the actual landed files (`tests/test_timeline.py`, `tests/test_label_boundaries.py`, `tests/test_split_integrity.py`, `artifacts/phase01/chb01_split_manifest_{A0,A1}.json`).
3. **Crossref Citation Error, Ratio Typo, Gap Lower Bound & Case-1 Shard Wording (`#18` $\to$ Verified on Re-audit):**
   - *Catch:* Independent Crossref API lookup caught that `CPU_GPU_RESOURCE_AUDIT.md:L297` originally cited a Journal of Neural Engineering DOI ending in `5/4/002` (which actually resolves to *Cullen et al. 2008*, neural-electrical relay!) instead of **Snyder et al. (2008)** *The statistics of a practical seizure warning system*, `5(4):392–401`, `DOI: 10.1088/1741-2560/5/4/004`. Also caught `L295` (`37.8x` vs `28.9x`), `L159` (`2–16 s` vs verified min `3.0 s`), and `L252/L285` clarifying raw canonical 22-ch $\mu\text{V}$ shards so zero-phase full-record pre-filtering (`Case 1`, `LK-03`) is never reintroduced.
   - *Fix Verified:* `env-perf-ops` updated all 4 lines (`#19`); final `paper_citation_audit.py` across all 13 `docs/phase01/*.md` files verified **`34` unique DOIs, `0` placeholders** (and zero residual `5/4/002` citations).
