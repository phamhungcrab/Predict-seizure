# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-10  
> **Active Phase:** **Phase 02 / 06 — Reproducible Preprocessing, Storage & Colab Integration**  
> **Phase 02 Gate Status:** **`READY_FOR_REVIEW`** *(All 28 Section 27 acceptance criteria independently verified; awaiting User & ChatGPT sign-off before transitioning tasks to `ACCEPTED` and launching Phase 03 5-fold training)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic or warning device.

---

## 1. Repository, Branch & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Active Git Branch** | `research/chb01` *(origin fork `https://github.com/phamhungcrab/Predict-seizure`; `main` & `upstream` untouched)* |
| **Phase 01 Milestone 1 Commit SHA** | `1d12d57bb3333cdc7478e8359da5f306b6991c9f` |
| **Phase 02 Code, Tests & Evidence Commit SHA** | `5dc4dcf6e747421f8d803fb79334cdc1bcfb4ca9` (`5dc4dcf`) |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Active Config Fingerprint (`configs/phase02_default.yaml`)** | `25ab34708e5c9f792108519501ccd1ac22ec40b1da8a9d122c4b79a8e382bef8` |
| **Active Data Contract & Reconciled Spec** | `DATA_CONTRACT_VERSION = "1.0.0"` ([docs/phase01/DATA_CONTRACT.md](docs/phase01/DATA_CONTRACT.md)); [PROJECT_SPEC.md](PROJECT_SPEC.md) == [docs/phase01/PROJECT_SPEC.md](docs/phase01/PROJECT_SPEC.md) (byte-identical) |
| **Single ChatGPT Review Entry Point** | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |

---

## 2. Dataset, 4-Layer Cache & Compute Readiness

### 2.1 Verified `CHB-MIT / chb01` Raw Dataset (`REAL_DATA_TESTED`, `LOCAL_EXECUTED`)
- **Official EDFs Staged & Verified:** **`42 / 42`** in `EEG dataset/chb01/` (`01..27`, `29..34`, `36..43`, `46`) + **`7 / 7`** binary `.edf.seizures` sidecars (`100%` PhysioNet `SHA256SUMS.txt` parity).
- **Canonical Dataset Fingerprint (SHA-256):** `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`
- **Size, Duration & Channels:** `1,719,412,736 B` (`1.7194 GB` / `1.6013 GiB`), `145,988.0 s` (`40.5522 h`) recorded across `163,977.0 s` wall-clock span (`5` contiguous segments), uniform `256.0 Hz`, **`C = 22`** canonical channels (`T8-P8-0 == T8-P8-1` bit-identical `0 LSB`).
- **Window & Split Totals (`10 s / 5 s`, `SOP = 1800 s`, `SPH = 60 s`, `post_ictal = 120 s`):** `29,155` raw / `28,887` valid / `268` excluded (`100` ictal + `168` postictal) / **`84` SPH retained** (excluded from binary training loss per `D2`); `A1` `5-fold` primary (`2,378` EW + `26,425` interictal); `A0` `7-fold` reference (`1,882` EW + `26,921` interictal).

### 2.2 Production 4-Layer Local Cache (`COMPLETE_42_OF_42`, `REAL_DATA_TESTED`)
- **Build Runtime (`6` workers on `i7-10870H`):** Pipeline wall **`1,106.84 s` (`18.45 min`, `26.34 win/s`)**, peak process-tree RSS **`4,459.87 MiB` (`4.36 GiB`)**.
- **Independent Post-Build Disk SHA-256 Audit (`lead-verifier`):** **`168 / 168` `COMPLETE` shards**, **`504 / 504` binary `.npy` payload files** independently re-hashed on disk in `81.41 s` (`0` mismatches, `0` stale `.tmp` files):
  - **Layer 1 (`shared_raw/chb01`, `SHARED_RAW_UNFILTERED`, 256 Hz `float32` uV):** `3,288,823,040 B` (`3.2888 GB` / `3.0630 GiB`)
  - **Layer 2 (`branch_a/A_offline_original_filter/chb01`, `OFFLINE_NON_CAUSAL_REFERENCE`, 256 Hz):** `3,288,823,040 B` (`3.2888 GB` / `3.0630 GiB`)
  - **Layer 3 (`branch_a/window_features/chb01`, raw `SE/SPE/PE` + energy + masks):** `10,241,882 B` (`10.24 MB` / `9.77 MiB`) — **`1,924,230 / 1,924,230` (`100%`) `valid`**, `0` silent failures
  - **Layer 4 (`branch_a/model_ready/xds_128hz_bands_channels_time/chb01`, `(N,5,22,1280)` `float32`):** `16,420,578,608 B` (`16.4206 GB` / `15.2929 GiB`)
  - **Grand Total:** **`23,008,466,570 B` (`23.0085 GB` / `21.4283 GiB`)** — `<50%` of legacy `v17` (`48.82 GB`), and pooled `.npy` `memmap` reads `B=64` batches in **`44.07 ms`** (`34.52x` faster than chunked `HDF5`, `30.56x` faster than on-the-fly multiband, saving `~24.5 h` / `150` epochs).

### 2.3 Google Drive & Live Colab Tesla T4 GPU Readiness (`COLAB_GPU_EXECUTED`)
- **Google Drive v3 Sync (`drive.file` scope, `32.153 TB` free):** Non-interactive upload (`19.316 MB/s`) and download (`9.419 MB/s`) verified with 100% SHA-256 read-back on `~666 MB` real `chb01` shards (`gdrive://EEG_Research/`). Full `~16.4–19.7 GB` mirror pending `P03-Q1` sign-off.
- **Colab Tesla T4 (`CUDA 13.0`, `torch 2.14.1+cu130`, `Python 3.13`):** **Test 10** (`503.87 MB` Drive pull + 1-EDF build/resume + cross-OS entropy parity) and **Test 11** (`6/6` tensors bit-exact `0.0` err across 2 subprocesses + bit-exact `EXACT_DETERMINISTIC_RESUME` with active `Dropout(0.2)`, warm mean `11.59 ms/step`, `486.74 MiB` peak VRAM) PASSED. Runtime torn down cleanly (**`0` active sessions**).

---

## 3. Phase 02 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Automated Unit & Scientific Tests (`pytest tests -v`)** | **PASS (`40 / 40`, `131.07 s`)** | [artifacts/phase02/independent_verification_receipt.json](artifacts/phase02/independent_verification_receipt.json) |
| **Reproducibility Tests 1–13 (Local + Live Colab T4)** | **PASS (`13 / 13`)** | [docs/PHASE02_REPORT.md](docs/PHASE02_REPORT.md), [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |
| **Independent 168-Shard / 504-File Disk SHA-256 Audit** | **PASS (`504 / 504`, `0` bad)** | `23,008,466,570 B` hashed in `81.41 s`, `0` stale `.tmp` |
| **Post-Fix Worker Isolation Live Probe (`P02-AUD-01`)** | **PASS (`worker_isolation_verified=true`)** | `torch_loaded=false`, `OMP/OPENBLAS/MKL="1"`, `>52%` startup speedup (`29.59 s -> 14.14 s`) |
| **Live Subprocess Crash Recovery (`4 / 4` Scenarios)** | **PASS (`4 / 4`)** | [artifacts/phase02/crash_recovery_execution_log.json](artifacts/phase02/crash_recovery_execution_log.json) |
| **Static EEG Code & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` errors, `0` warnings)** | `src/` (`23`), `scripts/` (`8`), `colab/` (`2`) — `0` hardcoded OS drives |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`0` placeholders)** | `35` unique DOIs, `3` arXiv, `46` PMID/PMCID across `docs/` |
| **Executed Portable Notebook (`colab/02_preprocessing.ipynb`)** | **PASS (`6 / 6` cells)** | `nbformat 4.5`, executed outputs saved, `0` errors, `0` Windows drives |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |
| **Phase 02 Exit Checklist (Section 27)** | **28 / 28 VERIFIED** | Full checklist in [HANDOFF_PHASE02.md](HANDOFF_PHASE02.md) |

---

## 4. Blocking Decisions Before Starting Phase 03

Phase 03 full 5-fold GPU model training is **paused (`WAITING_FOR_AUTHORIZATION`)** pending User & ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) (`P03-Q1` Drive mirror scope `~16.4 GB` L3+L4 vs `~19.7 GB` L1+L3+L4; `P03-Q2` Phase 03 ablation ladder: Branch A `A1` 5-fold faithful PyTorch `3E v17` baseline $\to$ `256 Hz` unaliased front-end ablation $\to$ Branch B strictly causal streaming).
