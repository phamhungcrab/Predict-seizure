# NEXT_STEPS.md — Immediate Review Actions & Phase 03 Launch Plan

> **Current Gate:** Phase 02 (`Reproducible Preprocessing, Storage & Colab`) is **`READY_FOR_REVIEW`** (`28 / 28` Section 27 criteria verified, `40 / 40` `pytest` passed, `168 / 168` `chb01` shards built & SHA-256 verified, live Drive sync + live Tesla T4 GPU Tests 10 & 11 passed, pushed to `origin research/chb01`).

---

## Step 1 — Independent Review & Authorization Gate (User + ChatGPT)

1. Open [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) (the single GitHub entry point for ChatGPT) alongside [docs/PHASE02_REPORT.md](docs/PHASE02_REPORT.md) and [HANDOFF_PHASE02.md](HANDOFF_PHASE02.md).
2. Confirm sign-off on Phase 02 deliverables (promoting `P02.00–P02.18` from `READY_FOR_REVIEW` $\to$ `ACCEPTED` in [TASK_BOARD.md](TASK_BOARD.md)).
3. Confirm two lightweight Phase 03 launch parameters before starting full 5-fold Tesla T4 training:
   - **P03-Q1 (Full Drive Cache Sync):** Authorize running `python scripts/sync_drive.py --sync-phase02-cache --max-shared-raw-shards 42 --sync-layer4-all` (`~19.0 GB` remaining shards, ~16 min upload at measured `19.3 MB/s`) to mirror all 42 Layer-1 & Layer-4 shards onto `gdrive://EEG_Research/` before opening Phase 03 Colab T4 sessions.
   - **P03-Q2 (First Controlled Baseline Pair):** Confirm running Phase 03 Step 1 as a clean 2-run baseline pair on 42-EDF `chb01` (`A1` 5-fold Leave-One-Cluster-Out primary + `A0` 7-fold reference comparison):
     1. *PyTorch Refactored `CNN-BiLSTM` Baseline* (`71,937` params, fixed `AUD-20` elementwise loss, `fit_train`-only `RobustEntropyNormalizer`, `OFFLINE_NON_CAUSAL_REFERENCE` Layer-3/4 inputs, decoupled `LK-07` voter + alarm-onset scoring + `TIW` + `Snyder p` + `Clopper–Pearson 95% CI`).
     2. *Ablation Step +1:* Window-local `Case 2` / `60 Hz`-only notch + `LK-05` log-band-power baseline context (comparing cleanly against the verbatim `v17` reference).

---

## Step 2 — Phase 03 Execution Sequence (Immediately After Sign-Off)

1. **Sync Full 42-Record Shards to Google Drive (Local Workstation, ~16 min one-time):**
   - Upload the remaining `39` Layer-1 `shared_raw` shards (`~3.05 GB`) and `41` Layer-4 `xds_128hz` shards (`~16.02 GB`) to `gdrive://EEG_Research/` with full MD5 + SHA-256 verification (Layer-3 `42/42` entropy shards and all manifests are already synced and verified!).
2. **Implement Phase 03 Core PyTorch Models, Fixed Loss & Clinical Evaluator (`src/models/`, `src/evaluation/`):**
   - Implement `CNNBiLSTMEntropyNet` (matching `v17`'s `71,937`-param architecture cleanly in PyTorch), fixed 1D `(B,)` `AsymmetricFocalHuberLoss` (with real-tensor unit tests proving zero `(B, B)` outer-product broadcasting!), `DecoupledDualThresholdVoter` (separate `thr_score` vs `(tau_on, tau_off)`, warm-up guard, gap resets), and `ClinicalEventEvaluator` (alarm-onset `TP`, contiguous-segment `FA/h`, `TIW`, median/mean warning time, `AUC-ROC`, `AUC-PR`, `Brier/BSS`, `Clopper–Pearson 95% CI`, and `Snyder (2008)` exact Poisson $p$-value).
   - Wire `src/training/trainer.py` using `scripts/run_deterministic.py`, `SeedManager`, `EEGWindowDataset`, `RobustEntropyNormalizer` (`fit_train`-only), and `TrainingCheckpointContract` (`EXACT_DETERMINISTIC_RESUME` synced to Drive after every fold!).
3. **Execute Full 5-Fold `A1` Baseline Training on Colab Tesla T4 GPU & Deliver Phase 03 Review:**
   - Run full 5-fold `A1` baseline (plus multi-seed check & `chb01_15`/`chb01_18` failure-mode diagnostic analysis) on Colab T4, verify clean session teardown, and author `docs/PHASE03_REPORT.md` + updated `docs/REVIEW_FOR_CHATGPT.md`.
