# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-11  
> **Active Phase:** **Phase 04.1 / 06 — `v4.1.0` LTT Strict Abstention Contract, 11-Field Metadata Validation, Fail-Closed Multi-Fold Aggregation, Metric Boundary Hardening & Frozen Phase 05 Protocol**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 04 + 04.1 acceptance criteria independently verified; **`0` tasks marked `ACCEPTED`** pending user & ChatGPT sign-off to unlock Phase 05)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` synced on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 / 03.1 `0d59459` / `fe68448` (`main` `cf08c09`) $\to$ Phase 04 `e9aa554` / `b691287` (`main` `54e20eb`) $\to$ **Phase 04.1 Clean Colab CPU Code `f56bd33784e66fe9171ea936907530e9aff6988a`** $\to$ **Phase 04.1 Evidence `ad819789f049395c09e25ffc99c9b3f64cebf983`** $\to$ **Phase 04.1 Stage 6 Receipt/Report/Spec `3a55b61ab01f46b8e656d0a34e374e55fcf6f295`** |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Historical Phase 04 `v4.0` Preservation** | **100% intact** both locally ([`artifacts/phase04/fold0_pilot_eval/`](artifacts/phase04/fold0_pilot_eval/evaluation_manifest.json)) and on Google Drive (`.../evaluation/` = `32` files) |
| **Locked Phase 04.1 / Phase 05 Config** | [configs/phase04_evaluation.yaml](configs/phase04_evaluation.yaml) (`EVALUATION_IMPLEMENTATION_VERSION = "4.1.0"`, frozen `alpha=0.03, delta=0.10`, `assume_verified_exchangeable_sampling: false`, `allow_heuristic_fallback: false`, `partial_block_policy: "drop_under_min_fraction"`, `tie_policy: "abstain_on_upper_ceiling_collapse"`, `multi_seizure_horizon_policy: "consume_earliest_unpredicted"`, `phase05_frozen_protocol`) |
| **Master Specification & Entry Points** | [PROJECT_SPEC.md](PROJECT_SPEC.md) | [docs/PHASE04_REPORT.md](docs/PHASE04_REPORT.md) | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |

---

## 2. Verified Phase 04 + 04.1 Evaluation Suite, Colab CPU & Dual-Tree Live Drive Artifacts

- **Canonical `CHB-MIT / chb01` Data & Drive Mirror (`COMPLETE`):** `42 / 42` PhysioNet SHA-256 verified EDFs (`97d2c234...`, `C = 22`) + `168 / 168` 4-layer `.npy` memmap shards (`24.73 GB` live on `gdrive://EEG_Research/`).
- **Phase 04.1 Hardening Upgrades (`EVALUATION_IMPLEMENTATION_VERSION = "4.1.0"`, Zero Retraining):**
  - **LTT Strict Abstention Contract (`ltt.py`):** Added `assume_verified_exchangeable_sampling=False`, `partial_block_policy="drop_under_min_fraction"`, `fst_candidate_threshold`, `statistical_assumptions_met`, `deployment_validity`, and strict vs heuristic DAG fingerprints. Verified on real Fold-0 `window_naive_iid` (`5,685` units): `allow_heuristic_fallback=False` strictly abstains (`inf`, `ABSTAINED`, `LTT_STRICT_ABSTAINED_ASSUMPTIONS_VIOLATED`, `0` alarms); `allow_heuristic_fallback=True` emits `0.755` with `HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED` (never `CERTIFIED_CANDIDATE_FOUND`).
  - **11-Field Canonical Validator (`validator.py`):** Reconciled all `15,570` rows across BOTH real Drive bundles (`0` repairs, `max_abs_time_diff = 0.0`, `max_abs_target_diff = 2.98e-08`) and rejected `6 / 6` metadata-tampering probes (`PredictionValidationError`).
  - **Fail-Closed Multi-Fold Aggregation (`metrics.py`, `run_evaluation.py`):** Verified `PARTIAL` status on Fold-0 (`missing_folds=[1..4]`, `missing_events=['evt_03'..'07']`) + fail-closed `AggregationValidationError` on `--require-full-patient` and duplicate Fold 0.
  - **Boundary Hardening (`alarm_policy.py`, `apt.py`, `metrics.py`):** All `16` core clinical/ranking metrics unchanged (`abs_diff = 0.0`); `deactivation_decision_time = last_active + 5.0 s`; warm-up-aligned `alarm_eligible_interictal_hours = 6.576389 h` (`far_eligible_per_h = 0.304118 /h`, `fa_onset_scope_invariant_verified = True`); `physical_recording_union_hours = 8.079167 h`; `LTT` dropped `1` trailing `20.0 s` sliver (`33 -> 32` blocks, `STRICT_ABSTAINED`).
- **Live Colab CPU Verification (`COLAB_CPU_EXECUTED`, `AMD EPYC 7B12`, `--accelerator=none`, ZERO GPU burned, `worktree_dirty: false` at `f56bd33`):** `411.33 s`, `overall_status = "PASS"`, `24 / 24` Colab CPU pytest (`135.11 s`), live `colab/05_evaluate.ipynb` cold (`36.89 s`, `PASS`) & wiped-local warm durable resume (`36.52 s`, `PASS`, `resumed={cal:T, apt:T, ltt:T}`).
- **Independent Zero-Import Verification (`lead-verifier`):** Phase 04 `66 / 66` scalar invariants `max_abs_diff = 1.062e-13` + Phase 04.1 `17 / 17` boundary invariants **`max_abs_diff = 0.000e+00`**; live Google Drive v3 confirmed **`32` files** in historical `.../evaluation/`, **`30` files** in primary `.../evaluation_v04_1/`, and **`29` files** in secondary `.../evaluation_v04_1/`.

---

## 3. Phase 04.1 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Full Regression Test Suite (`pytest tests -v`)** | **PASS (`104 / 104`, `564.06 s`)** | `24` P01 + `25` P02/02.1 + `22` P03 + `9` P03.1 + `20` P04 + `4` P04.1 ([independent_verification_receipt.json](artifacts/phase04/independent_verification_receipt.json)) |
| **Stage 6 Zero-Import Independent Recalculation** | **PASS (`66` v4.0 + `17` v4.1.0)** | v4.0 `max_abs_diff = 1.062e-13`; v4.1.0 **`max_abs_diff = 0.000e+00`** (`0` imports from `src.evaluation.*`) |
| **Clean Published-Commit Colab CPU Suites (`e9aa554` / `f56bd33`)** | **PASS (`418.35 s` / `411.33 s`)** | [p04_1_hardening_and_aggregation_evidence.json](artifacts/phase04/p04_1_hardening_and_aggregation_evidence.json) & [p04_colab_cpu_evaluation_and_stress_evidence.json](artifacts/phase04/p04_colab_cpu_evaluation_and_stress_evidence.json) (`0` GPU burned) |
| **Independent Live Google Drive v3 Dual-Tree Audit** | **PASS (`32` v4.0 + `30` + `29` v4.1.0)** | Both historical `evaluation/` and versioned `evaluation_v04_1/` live with MD5s |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`42`), `scripts/` (`17`), `colab/` (`5`), `tests/` (`17`) — `0` OS drive paths |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`61` DOIs, `0` placeholders)** | [docs/RESEARCH_REFERENCES.md](docs/RESEARCH_REFERENCES.md) & `docs/` (`9` arXiv, `57` PMID/PMC) |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |

---

## 4. Next Phase Gate (Phase 05 — Branch A Full 42-EDF 4-Model Suite, Multi-Seed & Ablations)

Awaiting user & ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) to accept Phase 04.1 (`READY_FOR_REVIEW` $\to$ `ACCEPTED`) and unlock **Phase 05** under the frozen protocol (`configs/phase04_evaluation.yaml` `v4.1.0`, `APT` primary + standalone `Strict`/`Heuristic LTT`, development-only model selection, strictly 4 Branch A architectures: `CNN–BiLSTM` [`A0`+`A1`], `Multi-scale CNN–TCN`, `CNN–Temporal Transformer`, and regularized `~80K–250K` `Lightweight EEG-ViT`, evaluated via `validate_and_aggregate_fold_directories(..., require_full_patient=True)`).
