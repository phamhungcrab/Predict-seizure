# PROJECT_STATE.md — Current Research & Engineering State (`E:\Predict-seizure`)

> **Updated:** 2026-12-10  
> **Active Phase:** **Phase 01 / 06 — Scientific Audit & Dataset Engineering**  
> **Phase 01 Gate Status:** **`READY_FOR_REVIEW`** *(Awaiting User & Independent ChatGPT Review Sign-Off before transitioning tasks to `ACCEPTED` and unlocking Phase 02 GPU training)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic or warning device.

---

## 1. Repository & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Workspace Root** | `E:\Predict-seizure` |
| **Git Branch & HEAD** | `main` @ `1e3c27402289c643f4187f157d0fb9008b82e9b1` |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` confirmed frozen at legacy `3E v4`) |
| **Pre-existing Local Change** | `.gitignore` (`M`, local exclusion of `temp/`, `.agents/`, `AGENTS.md` prior to Phase 01) |
| **DOCX Research Document** | [EEG_seizure_prediction_tai_lieu_trao_đổi.docx](file:///e:/Predict-seizure/EEG_seizure_prediction_tai_lieu_trao_%C4%91%E1%BB%95i.docx) (**untouched**; fully extracted & forensically proven to reflect a **29-EDF subset** `chb01_01..30`) |
| **Active Data Contract** | `DATA_CONTRACT_VERSION = "1.0.0"` ([src/data/schema.py](file:///e:/Predict-seizure/src/data/schema.py), [DATA_CONTRACT.md](file:///e:/Predict-seizure/docs/phase01/DATA_CONTRACT.md)) |

---

## 2. Dataset & Environment Readiness

### 2.1 Verified `CHB-MIT / chb01` Cohort (`VERIFIED`)
- **Official EDFs Staged & Verified:** **`42 / 42`** in `EEG dataset/chb01/` (`01..27`, `29..34`, `36..43`, `46`; `28, 35, 44, 45` confirmed absent upstream in `RECORDS`) + **`7 / 7`** binary `.edf.seizures` sidecars.
- **Upstream PhysioNet SHA-256 Parity:** **`100%`** (`42/42` EDFs and `7/7` `.edf.seizures` matched `https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt`).
- **Canonical Dataset Fingerprint (SHA-256):** `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`
- **Size & Duration:** `1,719,412,736` bytes (`1.7194 GB` / `1.6013 GiB`), `145,988.0 s` (`40.5522 h`) recorded across `163,977.0 s` (`45.5492 h`) wall-clock span (`17,989.0 s` total inter-file gap across `5` contiguous segments), uniform `256.0 Hz`, `37,372,928` samples/channel.
- **Canonical Channels:** **`C = 22`** (`chb01_22ch_256hz_ed54ec80`) after empirical 42-EDF proof that `T8-P8-0` (Ch 15) and `T8-P8-1` (Ch 23) are 100% bit-identical in raw `int16` (`max_abs_diff = 0 LSB = 0.0 uV`, `r = 1.0`). Documented spatial rank `21` due to `T7-P7` (Ch 3) vs `P7-T7` (Ch 19) `1 LSB` polarity inversion (`r = -1.0000000000`).
- **Window Totals (`10 s / 5 s`, `SOP = 1800 s`, `SPH = 60 s`, `post_ictal_s = 120 s`):** `29,155` raw sliding windows, `268` excluded (`100` ictal + `168` postictal), **`28,887` valid windows** (`A0`: `1,882` EW + `84` SPH + `26,921` interictal; `A1`: `2,378` EW [`+496` recovered] + `84` SPH + `26,425` interictal).

### 2.2 Compute & Runtime Readiness (`VERIFIED`)
- **Local Workstation (`.venv` Python `3.12.6`):** Windows 10, `Intel Core i7-10870H` (8C/16T), `34.18 GB` (`31.84 GiB`) System RAM, `E:\` `235.50 GB` (`219.33 GiB`) free, physical `GTX 1650 Ti` (`4096 MiB` VRAM — currently unbound because `tensorflow_cpu 2.21.0` lacks Windows CUDA and `torch 2.9.1+cpu` is CPU wheel).
- **Google Colab CPU (Live Probe Verified, 0 Active Sessions Remaining):** `AMD EPYC 7B12` (1 physical / 2 logical vCPUs), `12.67 GiB` total / `11.71 GiB` available RAM, `/content` `107.62 GiB` free, Python `3.13.18`, `tf 2.21.0`, `torch 2.14.1`, `h5py 3.14.0`; `mne`, `antropy`, `zarr` NOT preinstalled. `0` GPU runtimes opened in Phase 01.
- **Google Drive Integration:** `STATUS: READY_WITH_INTERACTIVE_USER_CONSENT` (`colab drivemount` uses interactive browser confirmation; CLI `upload`/`download` verified with exact SHA-256 parity).

---

## 3. Phase 01 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Automated Unit & Scientific Tests (`pytest tests -v`)** | **PASS (`24 / 24`)** | [TEST_RESULTS.md](file:///e:/Predict-seizure/docs/phase01/TEST_RESULTS.md) |
| **Live 42-EDF Manifest & Split Validation (`validate_manifest.py`)** | **PASS (`ok: true`)** | `42/42` EDFs verified; `A0` (7 folds) & `A1` (5 folds) `0` errors |
| **Static EEG Code & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` errors)** | `src/` (`10`), `scripts/` (`4`), `colab/` (`1`) — `0` warnings, `0` hardcoded drives |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`0` placeholders)** | All `docs/phase01/*.md` verified (`34` unique DOIs, `0` placeholders) |
| **Portable Audit Notebook (`colab/01_dataset_audit.ipynb`)** | **PASS (`6 / 6` cells)** | `nbformat 4.5`, executed with saved outputs, `0` errors, `0` Windows drives |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |
| **Phase 01 Exit Checklist (Section 23)** | **28 / 28 VERIFIED** | Full checklist in [HANDOFF_PHASE01.md](file:///e:/Predict-seizure/HANDOFF_PHASE01.md) |

---

## 4. Blocking Decisions Before Starting Phase 02

Phase 02 implementation and Colab GPU training are **paused (`WAITING_FOR_AUTHORIZATION`)** pending User & ChatGPT sign-off on [REVIEW_FOR_CHATGPT.md](file:///e:/Predict-seizure/docs/phase01/REVIEW_FOR_CHATGPT.md) (specifically Question 15's 7 design decisions: primary `A1` split protocol `5-fold` vs `7-fold` tail-masked, PyTorch vs TF standardization, SPH supervision policy, post-ictal buffer `120s` vs `300s`, calibration + `n_eff` LTT strategy, `AUC-PR` stretch framing, and controlled ablation sequence).
