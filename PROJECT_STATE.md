# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-13  
> **Active Phase:** **Phase 05.1 / 06 — Targeted Scientific Corrections, Selection-Bias Audit, True Zero-Entropy `CNN–TCN`, Confound-Free `SR1–SR3` Sampling-Rate Controls, Fold-Local Nested CV & Frozen Two-Stage Phase 06 Branch B Baselines**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 05 & 05.1 acceptance criteria independently verified; **`0` tasks marked `ACCEPTED`** pending user & ChatGPT sign-off to unlock Phase 06 Branch B)*  
> **Clinical Boundary:** Strictly retrospective single-patient biomedical EEG research software — NOT a certified clinical diagnostic, alarm, or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` fast-forward synced on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 strictly untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 / 03.1 `cf08c09` $\to$ Phase 04 `54e20eb` $\to$ Phase 04.1 `c09c400` $\to$ Phase 05 `cee78b5` $\to$ **Phase 05.1 Wave 1 Code & Audit `57d5a28`** $\to$ **Wave 2 Clean Colab T4 Executed SHA `b32594d9deec27b0e2c1c86e7813f7ac741c0f45`** $\to$ **Wave 3 Pre-Merge Fixes `9c12269` / `4bd891088f9faf2e7da69bbc963a8fe545ba8fdd`** $\to$ **Wave 2/3 Evidence, Figures, Receipt, `PHASE05_REPORT` & Phase 06 `PROJECT_SPEC` `64c4bb89c37d9fc161f83179c2d3effbaf1a6e05`** |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Historical Phase 05 Preservation** | `artifacts/phase05/*` **untouched** (`git diff cee78b5` empty); `13` historical suites (`67` folds, `3,722` files) preserved on `32.985 TB` Drive (`3/3` master summaries LF-MD5 verified) |
| **Locked Phase 05.1 / 06 Configs** | [configs/phase05_1_cnn_tcn_temporal_only_a1.yaml](configs/phase05_1_cnn_tcn_temporal_only_a1.yaml) | [configs/phase06_branch_b_matched_baselines.yaml](configs/phase06_branch_b_matched_baselines.yaml) | [configs/phase04_evaluation.yaml](configs/phase04_evaluation.yaml) (`v4.1.0`) |
| **Master Specification & Entry Points** | [PROJECT_SPEC.md](PROJECT_SPEC.md) | [docs/PHASE05_REPORT.md](docs/PHASE05_REPORT.md) | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |

---

## 2. Verified Phase 05 & 05.1 Experiments, Audits & Scientific Corrections

- **Cross-Fold Selection-Bias & Epistemic Scope (`Varma & Simon 2006`; `Cawley & Talbot 2010`):** Proven `F0_dev ∪ F1_dev` overlapped `100%` of all `5` `A1` outer folds (`5/5` clusters, `7/7` seizures, `42/42` EDFs, `28,887/28,887` windows). Phase 05's `67` folds are strictly framed as a **historical locked retrospective exploratory benchmark**; multi-suite event totals (`91`/`140`) are **repeated evaluations of the same `7` physical `chb01` seizures**; `DOCX` `29/42`-EDF scope is an **inferred historical reconstruction hypothesis**; `A0 vs A1` and historical `ABL1`/`ABL2` are multi-factor comparisons.
- **Interface & Zero-Entropy Hardening (`57d5a28` $\to$ `4bd8910`):** Eliminated `EEG-ViT` `t_len >= 1800` heuristic (`20 s @ 128 Hz` `T=2560 -> n_fft=64` probed); implemented true zero-entropy bypass (`0` disk bytes / `0` H2D copies / `+7.84%` GPU epoch speedup / **`361.052 ms/window` CPU `antropy` DSP eliminated**); added fold-invariant `preprocessing_semantic_fingerprint` Branch A/B guard.
- **Zero-Retraining `2A` Mechanism & Drift Audits:** Verified `PE` chronological drift (`r = +0.4751, p = 0.00148`; anonymized CHB-MIT clock caveat explicit), `9.21 IQR` excursions shifting `M2_A1` logits (`r = 0.4027`), counterfactual `f_M2(x_temp, x_ent)` at `M2_zero` threshold jumping `3/7 -> 5/7`, **`0` monotone quantile window diffs** across `5/5` suites, and disjoint dev-pooled `ABL3` (`6/7`, `FAR 0.2997/h`, `TIW 1.15%`).
- **Confound-Free `SR1–SR3` (`2D`, `15` New Folds):** **`SR1` (`128 Hz` pure broadband `EEG-ViT`)** reached **`5/7 (71.43%)`, `FAR 0.3815/h`, `TIW 4.65%`, nominal `Snyder p = 0.00210`, `Mean Fold AP = 0.3918` (`Trap 0.3907`), `OOF AP = 0.3759` (`Trap 0.3757`)** — beating both `M4_A1` (`256 Hz`, `Fold AP 0.3374`) and `ABL1` (`4/7`). `RF`-matched `1`-band `TCN` (`SR2` `13.93 s` vs `SR3` `13.87 s`, both `2/7`) proved 1D `CNN–TCN` depends primarily on explicit 5-band decomposition.
- **Paired 3-Seed `CNN–TCN` Robustness (`2C`, `20` New Folds) & Fold-Local Nested CV (`2E`, `5` Outer Folds):**
  - `2C` (follow-up exploratory robustness study): `Temporal-Only` (`61.90% ± 24.28%` [`6/7, 5/7, 2/7`], `FAR 0.2816 ± 0.0715/h`, `Fold AP 0.2534 ± 0.0075` [`Trap 0.2520`], `OOF AP 0.2462 ± 0.0026` [`Trap 0.2458`]) vs `With-Entropy` (`38.10% ± 6.73%`, `FAR 0.2906/h`, `Fold AP 0.2935 ± 0.0187` [`Trap 0.2925`], `OOF AP 0.2405 ± 0.0281` [`Trap 0.2402`]).
  - `2E` (`25/25` dev scorecards `outer_test_accessed == False`, `dev_k ∩ outer_test_k == ∅`): **`4/7 (57.14%, CI [18.4, 90.1]), FAR 0.3542/h, TIW 3.94%, Fold AP 0.3120 ± 0.1252 (Trap 0.3109), OOF AP 0.3177 (Trap 0.3174)`**; `LTT` (`alpha=0.03, delta=0.10`) abstained `100%` (`67/67` Phase 05 + `40/40` Phase 05.1 folds).

---

## 3. Phase 05.1 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Full Regression Test Suite (`pytest tests -v` on `4bd8910`)** | **PASS (`119 / 119`, `1,380.67 s`)** | `24` P01 + `25` P02/02.1 + `22` P03 + `9` P03.1 + `20` P04 + `4` P04.1 + `8` P05 + `7` P05.1 ([independent_verification_receipt.json](artifacts/phase05_1/independent_verification_receipt.json)) |
| **Zero-Import Recalculation (Phase 05 + Phase 05.1)** | **PASS (`1,099` + `691` invariants)** | `0` imports from `src.evaluation.*`; Phase 05 `5.551e-17`; Phase 05.1 `654` exact **`5.551e-17`** + `37` rounded-6 **`0.0`** |
| **Pre-Merge Adversarial Bugs Caught & Fixed** | **PASS (`3 / 3` remediated)** | `9c12269` (`analyze` import), `fig06` Panel B visual fix (`48352bee...`), `4bd8910` (`identity` legacy parity) |
| **Zero `outer_test` Leakage (`05-F` + `2E` Nested CV)** | **PASS (`22/22` + `25/25`)** | All `25/25` `2E` dev scorecards: `outer_test_accessed == False`, `dev_k ∩ outer_test_k == ∅`, `5/5` winners verified |
| **Live `32.985 TB` Google Drive v3 Preservation** | **PASS (`1,590` P05.1 + `3,722` P05)** | `14/14` Phase 05.1 JSONs/sidecars/figures MD5 match + `3/3` historical Phase 05 master LF-MD5 match |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`45`), `scripts/` (`21`), `tests/` (`21`) — `0` OS drive paths |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`76` DOIs, `0` placeholders)** | [docs/RESEARCH_REFERENCES.md](docs/RESEARCH_REFERENCES.md) & `docs/` (`15` arXiv, `70` PMID/PMC) |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |

---

## 4. Next Phase Gate (Phase 06 — Two-Stage Branch B Causal Streaming & Multi-Patient Generalization)

Awaiting user & ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) to accept Phase 05.1 (`READY_FOR_REVIEW` $\to$ `ACCEPTED`) and unlock **Phase 06** under [`configs/phase06_branch_b_matched_baselines.yaml`](configs/phase06_branch_b_matched_baselines.yaml):
1. **Stage 1 (Pure Filtering Causality — Window-End Causality):** Matched Branch-A vs Branch-B stateful `scipy.signal.sosfilt(..., zi=state)` + gap reset (`max_abs_diff == 0.0` for $t' > t$) on Layer-1 `shared_raw/chb01` across **`Lightweight EEG-ViT` (`256 Hz` `M4_A1` & `128 Hz` `SR1` broadband)** and **`CNN–TCN Temporal-Only` (`use_entropy=False`, saving `361.052 ms/win` CPU `antropy` DSP)**.
2. **Stage 2 (Sample-by-Sample Stateful Streaming & Multi-Patient Expansion):** Independently isolate `MultiScaleCNNTCNModel(causal_padding=True)` (intra-window tensor causality) + causal EWMA online normalization reset at gaps, and validate multi-patient generalization on unseen CHB-MIT patients (`chb02`, `chb03`, `chb05`+).
