# NEXT_STEPS.md — Immediate Actions for Review & Phase 02 Launch

> **Current Gate:** Phase 01 is **`READY_FOR_REVIEW`** (`28 / 28` acceptance criteria verified). No Phase 02 training or multi-GB cache generation has been executed.

---

## Step 1 — Independent Review & Authorization Gate (Immediate — User + ChatGPT)

1. Share [REVIEW_FOR_CHATGPT.md](file:///e:/Predict-seizure/docs/phase01/REVIEW_FOR_CHATGPT.md) together with [HANDOFF_PHASE01.md](file:///e:/Predict-seizure/HANDOFF_PHASE01.md) and [TEST_RESULTS.md](file:///e:/Predict-seizure/docs/phase01/TEST_RESULTS.md) for independent review.
2. Confirm acceptance of Phase 01 deliverables (advancing `P01.00–P01.17` from `READY_FOR_REVIEW` $\to$ `ACCEPTED` in [TASK_BOARD.md](file:///e:/Predict-seizure/TASK_BOARD.md)).
3. Lock the **7 Phase 02 architectural decisions** listed in `REVIEW_FOR_CHATGPT.md` Question 15:
   - **D1 (Primary Split Protocol):** `5-fold` file-atomic `A1` Union-Find (`chb01_split_manifest_A1.json`) vs `7-fold` `A1` with explicit cross-seizure tail masking (`chb01_03[3275:]`, `chb01_15[2822:]`) + secondary 5-fold sensitivity check.
   - **D2 (Primary DL Framework):** Standardize on **PyTorch** for Phase 02–05 (with verified `71,937`-param parity against TF `v17`) vs dual TF/PyTorch maintenance.
   - **D3 (`SPH` `0 <= tts < 60 s` Supervision):** Exclude (`-1.0`), plateau-cap at `tts = 60 s`, or keep continuous countdown (`v17`).
   - **D4 (`post_ictal_s` Exclusion):** Keep `120 s` in Phase 02 (`v17` parity, zero collision on `chb01_04`) and ablate `300 s` in Phase 03.
   - **D5 (Calibration & Thresholding):** Positive-slope-guarded Platt / 1-DOF Temperature Scaling + autocorrelation-adjusted $n_{\text{eff}}$ LTT / episode-FAR thresholding + decoupled Firing Power $(\tau_{\text{on}}, \tau_{\text{off}})$.
   - **D6 (`AUC-PR` Target Framing):** Confirm `AUC-PR >= 0.50` as stretch target on full 42 EDFs (`6.8–8.5%` positive base rate) while gating clinical pass on `Event Sensitivity >= 6/7`, `FAR <= 0.50/h`, `TIW`, `Warning Time >= 120 s`, and `Snyder (2008)` $p < 0.05$.
   - **D7 (Channel Rank):** Keep `C = 22` primary (`v17` parity) and ablate `C = 21` (dropping `-1.0`-correlated `P7-T7`) in Phase 03.

---

## Step 2 — Phase 02 Execution Sequence (Immediately After Sign-Off)

1. **Build Compact Shared Feature Store Locally (`Local 8C/16T CPU`, ~20 min one-time):**
   - Export **42 per-record raw canonical 22-channel $\mu\text{V}$ `float32` shards** (`3.2888 GB` / `3.0630 GiB`) with atomic `.tmp -> final` writes and per-shard SHA-256 verification.
   - Compute **`SE / SPE / PE` (`7.63 MB`)** via a **single persistent 8-worker pool** (zero `import tensorflow`, vectorized `np.fft.rfft` spectral entropy) + pre-Z-score **`5-band log-power` (`12.71 MB`)** to fix `LK-05`.
   - Stage the **`~3.31 GB`** verified shard bundle to Google Drive (or Colab upload) for Colab GPU training.
2. **Implement Clean Modular Phase 02 Training & Clinical Evaluation Package (`src/features/`, `src/models/`, `src/evaluation/`, `src/training/`):**
   - Fix `AUD-20` (`asymmetric_focal_huber_loss` strictly 1D `(B,)` elementwise, with real-tensor gradient/shape unit tests).
   - Fix `LK-02` (`fit_train`-only Median/IQR & log-power stats), `LK-03` (`Case 2` window-local `0.5–70 Hz` + US `60 Hz`-only notch), `AUD-27` (3-seizure `inner_val` guard), `LK-07` (decoupled `DualThresholdVoter`, warm-up guard, alarm-onset `TP` scoring, contiguous-segment `FA` counting), and `AUD-24` (positive-slope calibration guard).
   - Integrate `TIW`, `Snyder (2008)` exact Poisson chance $p$-value, `Clopper–Pearson 95% CI`, `Brier Score / BSS`, and atomic per-fold checkpointing & resume for ~4-hour Colab GPU sessions.
3. **Execute Controlled 42-EDF Baseline & Bug-Fix Ablation Ladder on Colab GPU (`T4` / `L4`):**
   - Measure live GPU VRAM/throughput (`nvidia-smi`) and run the controlled `CNN-BiLSTM` ladder:
     `(a) Legacy v17 42-EDF reference (A0)` $\to$ `(b) + AUD-20 & LK-02 fixes` $\to$ `(c) + Case 2 / 60 Hz notch` $\to$ `(d) + A1 timeline & decoupled LK-07 voter` $\to$ `(e) + native 256 Hz strided stem & LK-05 band-power`.
   - Record all fold metrics, seeds, and failure analyses on `chb01_15.edf` and `chb01_18.edf` before unlocking Phase 03 multi-architecture comparisons (`CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`).
