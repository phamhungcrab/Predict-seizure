# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-11  
> **Active Phase:** **Phase 04 / 06 — Scientific Evaluation, Calibration, APT, LTT & Alarm Policy Engineering**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 04 acceptance criteria independently verified; **`0` tasks marked `ACCEPTED`** pending user & ChatGPT sign-off to unlock Phase 05)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` synced on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 `0d59459` $\to$ Phase 03.1 `fe68448` (`main` `cf08c09`) $\to$ **Phase 04 Clean Colab CPU-Executed Code `e9aa55447ab4d26ea285cdbfe3577a98ba86ff81`** $\to$ **Phase 04 Colab CPU Evidence `b691287221e83702975a598f48257e390f341089`** $\to$ **Phase 04 Stage 6 Receipt/Report/Spec `4266602698e0ad0788820ef8263aa4b745a8f087`** |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Locked Phase 04 Evaluation Config** | [configs/phase04_evaluation.yaml](configs/phase04_evaluation.yaml) (`temperature_scaling` on `inner_validation`, `APT` 97th pct & `LTT` `900 s` `contiguous_block` $\alpha=0.03, \delta=0.10$ on `calibration`, decoupled 3-threshold voter `fp_on=0.50 / fp_off=0.25 / fixed_denominator / supp=900 s`, fixed-SOP onset matching) |
| **Master Specification & Entry Points** | [PROJECT_SPEC.md](PROJECT_SPEC.md) | [docs/PHASE04_REPORT.md](docs/PHASE04_REPORT.md) | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |

---

## 2. Verified Phase 04 Evaluation Suite, Colab CPU & Live Drive Artifacts

- **Canonical `CHB-MIT / chb01` Data & Drive Mirror (`COMPLETE`):** `42 / 42` PhysioNet SHA-256 verified EDFs (`97d2c234...`, `C = 22`) + `168 / 168` 4-layer `.npy` memmap shards (`24.73 GB` live on `gdrive://EEG_Research/`).
- **Phase 04 Core Evaluation Package (`src/evaluation/`, `configs/phase04_evaluation.yaml`, `scripts/run_evaluation.py`, `colab/05_evaluate.ipynb`):**
  - Resolves all six audited legacy Module 8/9 defects (`AUD-22`, `AUD-22b`, `AUD-23`, `AUD-24`, `AUD-25`, `AUD-26`, plus newly discovered cross-file fragmentation `AUD-27`).
  - Strictly isolates `inner_validation` (calibrator fit) $\to$ `calibration` (`APT` / `LTT` threshold selection, `n_overlap == 0`) $\to$ locked `outer_test` (`6 / 6` negative leakage tests aborted with `OuterTestLeakageError`).
- **Live Colab CPU Verification (`COLAB_CPU_EXECUTED`, `--accelerator=none`, ZERO GPU burned, `worktree_dirty: false` at `e9aa554`):**
  - End-to-end suite (`418.35 s`, `PASS`): `20 / 20` Colab CPU pytest (`120.00 s`), `2,000`-trial Monte Carlo LTT stress suite (`exact_binomial_tail`: `iid = 0.0045` vs `ar1 = 0.2195`, `block = 0.2690`, `sliding_win = 0.1600`; `hoeffding_bentkus`: `iid = 0.0005` vs `0.1800 / 0.2240 / 0.1115`), live `colab/05_evaluate.ipynb` cold (`39.27 s`, `PASS`) & wiped-local warm durable resume (`37.06 s`, `PASS`, `resumed={cal:T, apt:T, ltt:T}`), and live Google Drive upload.
  - **Fold-0 Real Pilots (Single-Fold Engineering Pilots ONLY, `n_events = 2`):**
    - Primary 3-epoch (`283798d3...`): `APT` `TP = 2/2 (100%, 95% CI [0.158, 1.0])`, `FA = 2`, `FAR = 0.2830/h`, `TIW_inter = 1.749%`, median warn `1124.0 s`, `Snyder Pois p = 0.01635`, `ROC-AUC = 0.9058`, `AP = 0.4080`; `LTT` **`ABSTAINED`** (`33 < B_min = 76`, `thr = inf`, `0` alarms); Legacy `v17` `TP = 1/3 (33.3%)` (`AUD-27` split `evt_02`).
    - Secondary 4-epoch cross-check (`9e587f42...`): `APT` `TP = 1/2 (50.0%, 95% CI [0.013, 0.987])`, `FA = 2`, `FAR = 0.2830/h`, `Snyder Pois p = 0.2394`, `ROC-AUC = 0.9084`, `AP = 0.4086`.
- **Stage 6 Independent Numerical Recalculation (`lead-verifier`, ZERO `src.evaluation.*` imports):** Recomputed `66` scalar invariants + `5,806`-step sequences from raw `predictions.npz` (`max_abs_diff = 1.062e-13`, bit-exact `alarm_sequence.npz` parity `0.000e+00`).
- **Independent Live Google Drive v3 Inventory (`lead-verifier`):** **`32 / 32` evaluation files** verified live with MD5s under `gdrive://EEG_Research/experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/evaluation` (`6` root + `2` `calibration/` + `10` `apt/` + `10` `ltt/` + `2` `comparison/` + `2` `figures/`).

---

## 3. Phase 04 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Full Regression Test Suite (`pytest tests -v`)** | **PASS (`100 / 100`, `575.15 s`)** | `24` P01 + `25` P02/02.1 + `22` P03 + `9` P03.1 + `20` P04 ([independent_verification_receipt.json](artifacts/phase04/independent_verification_receipt.json)) |
| **Stage 6 Independent Numerical Recalculation** | **PASS (`66 / 66`, `max_abs_diff = 1.062e-13`)** | Pure NumPy/SciPy/sklearn from raw `predictions.npz` (`0` imports from `src.evaluation.*`; bit-exact `alarm_sequence.npz`) |
| **Clean Published-Commit Colab CPU Suite (`e9aa554`)** | **PASS (`418.35 s`, `worktree_dirty: false`)** | [artifacts/phase04/p04_colab_cpu_evaluation_and_stress_evidence.json](artifacts/phase04/p04_colab_cpu_evaluation_and_stress_evidence.json) (`0` GPU used) |
| **Independent Live Google Drive v3 Audit** | **PASS (`32 / 32` eval files)** | All `evaluation/{.,calibration,apt,ltt,comparison,figures}` files live with MD5s |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`42`), `scripts/` (`16`), `colab/` (`5`), `tests/` (`16`) — `0` OS drive paths |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`59` DOIs, `0` placeholders)** | [docs/RESEARCH_REFERENCES.md](docs/RESEARCH_REFERENCES.md) & `docs/` (`9` arXiv, `57` PMID/PMC) |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |

---

## 4. Next Phase Gate (Phase 05 — Branch A Full 42-EDF 4-Model Suite, Multi-Seed & Ablations)

Awaiting user & ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) to accept Phase 04 (`READY_FOR_REVIEW` $\to$ `ACCEPTED`) and unlock **Phase 05** (full 4-model Branch A training & ablation campaign across all 5 `A1` folds + `A0` reference on Colab GPU, evaluated via locked Phase 04 `scripts/run_evaluation.py` & `colab/05_evaluate.ipynb` on Colab CPU).
