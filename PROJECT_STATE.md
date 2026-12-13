# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-14  
> **Active Phase:** **Phase 06.1 / 06 — Final End-to-End Verification (Trained-Model Raw-EDF Streaming Parity, Independent Weight-to-Metric Verification, Live `8/8` Notebook Verification, Destructive Cold Drive-Only `shutil.rmtree` Restore & Final Vietnamese Handoff Package)**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 01–06.1 milestones independently verified; **`0` tasks marked `ACCEPTED`** pending user & ChatGPT sign-off)*  
> **Simultaneous 5-Target `DOCX` Verdict:** **`NOT_FULLY_ACHIEVED`** *(No single model simultaneously satisfies all 5 targets on full `42`-EDF `chb01`: `B2_S2` reaches `7/7 (100%)` & `TIW 2.95%` at `FAR 0.5722/h > 0.50/h` and `AP 0.3153 < 0.50`; `B1`/`B2`/`B3` satisfy `FAR <= 0.50/h` & `ROC >= 0.75` at `Sens 57.1%` & `AP 0.245–0.308`.)*  
> **Clinical Boundary:** Strictly retrospective single-patient biomedical EEG research software — NOT a certified clinical diagnostic, alarm, or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 strictly untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 / 03.1 `cf08c09` $\to$ Phase 04 `54e20eb` $\to$ Phase 04.1 `c09c400` $\to$ Phase 05 `cee78b5` $\to$ Phase 05.1 `89132a9` $\to$ Phase 06 `5d5db4a` (`e60a963` $\to$ `86c6e5e` $\to$ `5d5db4a`) $\to$ **Phase 06.1 Wave 1 Hardening & Colab CPU Executed SHA `152ebf46cc38d7fb99240022332a30a68825af3d`** + Wave 2/3 Verification Receipts & Final Handoff Package |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Immutable Baselines (`README.md`, `requirements.txt`, `AGENTS.md`, `.agents/`)** | **Untouched** (`git diff` empty) |
| **Primary `32.985 TB` Google Drive Preservation** | **`5,968` Phase 06 files (`39.9982 GiB`)** + **`11` Phase 06.1 verification artifacts** mirrored to `gdrive://EEG_Research/experiments/branch_b/phase06_1_verification/`; all historical Phase 01–05.1 artifacts untouched |
| **Master Specification, Handoff & Entry Points** | [PROJECT_SPEC.md](PROJECT_SPEC.md) | [docs/PHASE06_REPORT.md](docs/PHASE06_REPORT.md) | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) | [10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/README.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/README.md) |

---

## 2. Verified Phase 06 & 06.1 Deliverables

- **Phase 06 Core (`5d5db4a`, `P06-A`–`P06-L`):** Resolved exact `3,381`-tap (`6.6015625 s`) MNE cascade look-ahead & `41`-tap decimator odd-index `74.219 ms` pre-ringing; verified `41/41` physical gaps (`0` carries), exact `0.0` real 5-EDF perturbation/chunk/resume diffs, `6/6` `NoOracleViolationError`, `7` Drive caches (`1,015` files, `38.2536 GiB`); executed `110` Stage-1 fold evaluations over the same `7` physical seizures (`ddof = 0`, `M4->B1` 1-factor vs `ABL3->B3` 3-factor DSP attribution; `100%` `LTT` abstention), Stage-2 streaming (`B2_S2` `7/7`, `FAR 0.5722/h > 0.50/h` disclosed, `TIW 2.95%`; `B3_S2` `4/7`, `FAR 0.3815/h`), `20/20` `batch_size=1` runs (`0` misses vs `5,000 ms`, `VRAM <= 11.28 MiB`, `20x accelerated paced replay`), accelerated `40.55 h` (`29,155` decisions, `0` oracle fields) engineering replay (`437.65 s = 333.58x`, reconciling stale `29,129` prose string in `p06_i:L3099`), and supplemental `3`-future-seizure walk-forward (`0.0 h` future dev leakage).
- **Phase 06.1 End-to-End Verification (`152ebf4`, Colab Intel Xeon CPU, `0` GPU Units):**
  - **Committed Stage-2 YAMLs & `from_trained_fold`:** [`phase06_b2_s2_eeg_vit_zero_entropy_ewma_128hz_a1.yaml`](configs/phase06_b2_s2_eeg_vit_zero_entropy_ewma_128hz_a1.yaml), [`phase06_b3_s2_cnn_tcn_causal_pad_ewma_128hz_a1.yaml`](configs/phase06_b3_s2_cnn_tcn_causal_pad_ewma_128hz_a1.yaml), and canonical cache-parity DSP delegation in [`src/streaming/engine.py`](src/streaming/engine.py).
  - **Independent Weight-to-Metric Verification ([`p06_1_b2_s2_and_b3_weight_verification.json`](artifacts/phase06_1/p06_1_b2_s2_and_b3_weight_verification.json)):** Fresh CPU forward passes reproduced `B2_S2` (`7/7`, `21 FA`, `FAR 0.572185/h`, `ROC 0.853320`, `AP 0.315316`, `Trap 0.313948`, `WT 952.0/66.0 s`, cross-device `max_prob_diff = 7.117e-5`) and `B3` (`4/7`, `16 FA`, `FAR 0.435951/h`, `ROC 0.844788`, `AP 0.251189`, `Trap 0.250042`, `WT 704.0/292.0 s`, `max_prob_diff = 1.639e-6`).
  - **Full `42`-Raw-EDF `13/13`-Checkpoint Path A vs Path B Equivalence ([`p06_1_cache_vs_raw_streaming_equivalence.json`](artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json)):** Bit-exact `0.0` temporal parity across all `28,887` matched windows (`+268 = 29,155`), same-device `max_abs_score_diff <= 1.895e-7` (`B2_S2`) / `<= 4.707e-7` (`B3`), identical `TP/FA/FAR/WT`, slight `TIW` shift (`2.95% -> 2.78%` `B2_S2`; `4.58% -> 4.05%` `B3`) explained by Fold 3 post-`chb01_evt_06` (`chb01_21.edf`, `71,779 s`) uninterrupted `900 s` refractory carry in zero-oracle Path B.
  - **Live `8/8` Notebook Verification & Destructive Cold Drive-Only `shutil.rmtree` Restore:** [`p06_1_notebook_workflow_verification.json`](artifacts/phase06_1/p06_1_notebook_workflow_verification.json) (`8/8` `PASS`, `316.90 s`; `build_cache` & `train_or_resume` recorded `"NOT_RUN"`) and [`p06_1_drive_only_checkpoint_restore_receipt.json`](artifacts/phase06_1/p06_1_drive_only_checkpoint_restore_receipt.json) (`max_abs_diff == 0.0` on training AND `v6.1.0` `StreamGenerationCheckpointManager` + `64 B` corrupt-latest fallback).
  - **Final Vietnamese Study & Handoff Package:** [`10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/`](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/README.md) (strictly `6` Markdown files, `0` broken links, `0` secrets).

---

## 3. Phase 06 & 06.1 Independent Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Zero-`src.*`-Import Independent Recalculation** | **PASS (`1,490` + `388` invariants)** | Phase 06 `1.776e-15` ([P06 Receipt](artifacts/phase06/independent_verification_receipt.json)) + Phase 06.1 `378` exact **`5.551e-17`** + `10` rounded `0.0` ([P06.1 Receipt](artifacts/phase06_1/independent_verification_receipt.json)) |
| **Full Regression Test Suite (`pytest tests -v`)** | **PASS (`161 / 161`, `1,613.89 s`)** | `21` Phase 06.1 (`12` parity/ckpt + `9` notebook/CLI) + `21` Phase 06 + `119` Phase 01–05.1 across `26` modules (`0` failed, `0` skipped) |
| **SHA-256 Sidecars & Visual Figure Audit** | **PASS (`7/7` + `5/5`, `5/5` PNGs)** | All `.sha256.json` sidecars match byte-for-byte; all `5/5` PNGs (`< 200 KB`) visually inspected |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`51`), `scripts/` (`23`), `tests/` (`26`) — `0` leakage hits |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`85` DOIs, `0` issues)** | `docs/` (`21` files) & `10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/` (`6` files, `0` placeholders) |
| **Immutable Baselines & Colab Cleanup** | **PASS** | `pipeline_3e_v17` SHA-1 `2f12a62...` untouched; `0` active Colab sessions |

---

## 4. Next Research Horizon (Post-Phase 06.1 Review Gate)

All phases (`Phase 01`–`Phase 06.1`) of the `CHB-MIT / chb01` Master Research Queue are complete and capped at **`READY_FOR_REVIEW`** awaiting user & ChatGPT sign-off (`ACCEPTED`). Recommended next research directions:
1. **Unseen Multi-Patient Generalization (`chb02`, `chb03`, `chb05`+):** Expand the verified Branch B causal streaming pipeline & `A1`/walk-forward protocols to unseen CHB-MIT patients (keeping `chb21` grouped with `chb01` as the same subject per `Howsawi et al. 2026`, `PMC13807713`) and external multi-day corpora (`Siena`, `EPILEPSIAE`) where `B >= 76` enables formal `LTT` certification.
2. **Bounded Drift-Resilient Calibration:** Develop bounded calibration strategies to reduce `B2_S2`'s `FAR/h` (`0.5722/h`) below `<= 0.50/h` while preserving `7/7` sensitivity and low `TIW`.
