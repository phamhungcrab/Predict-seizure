# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-12  
> **Active Phase:** **Phase 05 / 06 — Branch A Four Paper-Driven Architectures, Controlled Ablations, Multi-Seed Stability & Full 42-EDF `chb01` (`67`-Fold) Experiments**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 05 Milestones `05-A`–`05-L` independently verified; **`0` tasks marked `ACCEPTED`** pending user & ChatGPT sign-off to unlock Phase 06 Branch B)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic, alarm, or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` fast-forward synced on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 strictly untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 / 03.1 `cf08c09` $\to$ Phase 04 `54e20eb` $\to$ Phase 04.1 `c09c400` $\to$ **Phase 05 `05-F` Protocol Lock `f4c87af22ccd3214f9717c43e3f3820c113bbb95`** $\to$ **Wave 3 Clean Colab `Tesla T4` Executed SHA `bb0cadf18b5e17d0823c75cc850003153cf5bd37`** $\to$ **Wave 3/4 Evidence, Figures, Receipt, `PHASE05_REPORT` & Phase 06 `PROJECT_SPEC` `a8ba24d26f353260d2bd1c65c5b31da756c53cc5`** |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Locked Evaluation Contract** | [configs/phase04_evaluation.yaml](configs/phase04_evaluation.yaml) (`EVALUATION_IMPLEMENTATION_VERSION = "4.1.0"`, `APT` primary `interictal_fa_pct=3.0`, standalone `Strict LTT` & `Heuristic LTT` locked at `alpha=0.03, delta=0.10`, fail-closed `validate_and_aggregate_fold_directories(..., require_full_patient=True)`) |
| **Master Specification & Entry Points** | [PROJECT_SPEC.md](PROJECT_SPEC.md) | [docs/PHASE05_REPORT.md](docs/PHASE05_REPORT.md) | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |

---

## 2. Verified Phase 05 Experiments, Ablations, Reproducibility & Drive Artifacts

- **Canonical `CHB-MIT / chb01` Data (`COMPLETE`):** `42 / 42` PhysioNet SHA-256 verified EDFs (`97d2c234...`, `C = 22`) + `168 / 168` 4-layer `.npy` memmap shards (`24.73 GB` live on `gdrive://EEG_Research/`).
- **Development-Only Protocol Lock (`05-F`, `f4c87af`) & GPU Benchmarks (`05-G`):** `11` candidates × `2` dev folds (`22 / 22` verified `outer_test_accessed == False`, `outer_test_rows_present == 0`); locked `SOPFocusedPairwiseRankHuberLoss`, `2:1` sampling, `sph_mode=exclude`, `fp32`, and `R3` `256 Hz` native STFT for `EEG-ViT`.
- **Full 42-EDF Locked Main Suite (`27` Folds, `seed=42`, `7/7` Seizures, `40.1208 h` Monitored):**
  - **`M4_A1` (`Lightweight EEG-ViT R3 256 Hz STFT`, `176,481` params) — LOCKED WINNER:** **`5/7` (`71.43%`, CI `[29.0, 96.3]`), `15 FA`, `FAR = 0.4087/h` (`eligible 0.4779`), `TIW = 6.19%`, `Median WT = 1,685.0 s`, `Snyder p_Pois = 0.00281`, `ROC = 0.8910 ± 0.0239`, `AP = 0.3374 ± 0.0949`**, AND fastest T4 epoch (`6.89 s/ep`, `391.2 MiB` VRAM, `0.912 ms/window`).
  - **`M2_A1` (`Multi-Scale CNN–TCN R1`, `136,001` params):** `3/7` (`42.86%`), `11 FA`, `FAR = 0.2997/h`, `TIW = 5.65%`, `p_Pois = 0.0563`, `ROC = 0.8530`, `AP = 0.3000`.
  - **`M1_A1` (`CNN–BiLSTM R1`, `72,001` params):** `3/7` (`42.86%`), `13 FA`, `FAR = 0.3542/h`, `TIW = 5.06%`, `p_Pois = 0.0831`, `ROC = 0.8564`, `AP = 0.2882` (outperforming `M1_A0` `7`-fold: `3/7`, `20 FA`, `FAR = 0.5349/h`, `TIW = 9.51%`, `AP = 0.2544`).
  - **`M3_A1` (`CNN–Transformer R1`, `170,465` params):** `2/7` (`28.57%`), `7 FA`, `FAR = 0.1907/h`, `TIW = 4.46%`, `p_Pois = 0.1209`, `ROC = 0.7947`, `AP = 0.2716`.
- **`6` Controlled Single-Factor Ablations (`ABL1`–`ABL6` = `30` Folds):** Confirmed `R3` `256 Hz` STFT (`+14.3%` Sens vs `ABL1` `R1`), `SOPRankHuber` (`+0.0427` ROC, `-26.7%` `FAR/h` vs `ABL4`), `2:1` sampling (dominates `ABL6` `full_unbalanced`), and uncovered `ABL3` (`CNN–TCN` Entropy OFF: `6/7 = 85.71%`, `FAR = 0.3815/h`, `p = 0.00014`, `AP` drops `-0.0437` to `0.2563` — **NOT promoted post-hoc**, logged as Phase 06 circadian-normalization hypothesis).
- **`LTT` Empirical Behavior (`67 / 67` Folds):** Both `Strict LTT` and `Heuristic LTT` (`alpha = 0.03, delta = 0.10`) abstained on **`67 / 67` folds** (`~24–33` `900 s` blocks `< B_min = 76`).
- **Reproducibility (`10` Multi-Seed Folds + `2`-Run Bitwise GPU):** `M4_A1` 3-seed (`42, 123, 2026`): `ROC 0.8808 ± 0.0077`, `AP 0.3040 ± 0.0236`, `Sens 61.90% ± 13.47%`, `FAR 0.3724 ± 0.0514/h` (`< 0.50/h` all `3` seeds). `2`-run GPU determinism on Fold 0 (`seed=42`, `Tesla T4`): **`PASS_BITWISE_IDENTICAL`** (`max_abs_weight_diff == 0.0` across `65` tensors, `max_abs_logit_diff == 0.0` across `15,570` rows).

---

## 3. Phase 05 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Full Regression Test Suite (`pytest tests -v`)** | **PASS (`112 / 112`, `1,676.88 s`)** | `24` P01 + `25` P02/02.1 + `22` P03 + `9` P03.1 + `20` P04 + `4` P04.1 + `8` P05 ([independent_verification_receipt.json](artifacts/phase05/independent_verification_receipt.json)) |
| **Milestone `05-K` Zero-Import 67-Fold Recalculation** | **PASS (`1,099` invariants)** | `13` locked suites × `3` methods (`67` folds), `0` imports from `src.evaluation.*`, **`max_abs_diff = 5.551e-17`** (`< 1e-12`) |
| **Zero `outer_test` Development Leakage Audit** | **PASS (`22 / 22` + `05-G`)** | All `22` Milestone `05-F` dev folds & `05-G` GPU benchmarks: `outer_test_accessed == False`, `0` rows loaded |
| **Live Colab Notebooks (`Milestone 05-L`)** | **PASS (`6 / 6` `nbclient`)** | `03_train`, `04_inference`, `05_evaluate` active & `verify_only` ([p05_l_live_notebooks_and_drive_inventory.json](artifacts/phase05/p05_l_live_notebooks_and_drive_inventory.json)) |
| **Independent Live Google Drive v3 Audit** | **PASS (`3,722` files / `1.588 GB`)** | `13` experiments (`67` folds) mirrored on `32.985 TB` Drive; `3/3` master summaries + `13/13` Fold-0 manifests MD5-verified live |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`45`), `scripts/` (`20`), `colab/` (`5`), `tests/` (`19`) — `0` OS drive paths |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`73` DOIs, `0` placeholders)** | [docs/RESEARCH_REFERENCES.md](docs/RESEARCH_REFERENCES.md) & `docs/` (`14` arXiv, `66` PMID/PMC) |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |

---

## 4. Next Phase Gate (Phase 06 — Branch B Causal `256 Hz` Streaming & Multi-Patient Generalization)

Awaiting user & ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) to accept Phase 05 (`READY_FOR_REVIEW` $\to$ `ACCEPTED`) and unlock **Phase 06**:
1. **Strict Branch-A vs Branch-B Causal A/B Study** on Layer-1 `shared_raw/chb01` (`256 Hz` unfiltered raw `float32`) using stateful `scipy.signal.sosfilt(..., zi=state)` (`max_abs_diff == 0.0` CI perturbation gate for $t' > t$) with the top two matched candidates: **`Lightweight EEG-ViT` (`R3` `256 Hz` Causal-Window Native STFT)** and **`Multi-Scale CNN–TCN` (`causal_padding=True`)**.
2. **Circadian / Online Causal Interictal Baseline Normalization** (`ABL3` follow-up) & **Multi-Patient Generalization** (`chb02`+ on `CHB-MIT` with strict per-patient `A1` splits and `v4.1.0` fail-closed aggregation).
