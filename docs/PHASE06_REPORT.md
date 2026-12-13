# PHASE06_REPORT.md — Branch B: Zero-Lookahead Causal EEG, Matched A/B Experiments, Real-Time Streaming & Phase 06.1 End-to-End Verification

> **Phase:** **Phase 06 & 06.1 / 06 — Branch B Zero-Lookahead Causal DSP, Matched Branch-A vs Branch-B Multi-Seed Experiments (`110` Stage-1 Fold Evaluations Over the Same `7` Physical Seizures + Stage-2 Streaming), `batch_size=1` Real-Time Latency, Accelerated `40.55 h` Zero-Oracle Engineering Replay, Expanding Chronological Walk-Forward & Phase 06.1 Trained-Model End-to-End Parity + Cold Drive-Only Restore (`CHB-MIT / chb01`)**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 06 milestones `P06-A`–`P06-L` & Phase 06.1 Sections 1–7 independently verified; **`0` tasks marked `ACCEPTED`** pending user & ChatGPT sign-off)*  
> **Executed Git Lineage:** Phase 06 Wave 1 `e60a963` $\to$ Wave 2.1B & T4 `86c6e5e` $\to$ Phase 06 Merged `main` `5d5db4a` $\to$ **Phase 06.1 Wave 1 Code Hardening & Colab CPU Executed SHA `152ebf46cc38d7fb99240022332a30a68825af3d`** (`152ebf4`)  
> **Immutable Legacy & Historical Preservation:** `pipeline_3e_v17` blob SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**), root `README.md` & `requirements.txt` (**untouched**), `AGENTS.md` & `.agents/` (**untouched**), and all historical Phase 01–05.1 artifacts (**untouched**)  
> **Primary `32.985 TB` Google Drive Mirror:** `5,968` Phase 06 files (`39.9982 GiB`, `7` Branch B causal caches = `1,015` files / `38.2536 GiB`) + `9` Phase 06.1 verification artifacts mirrored to `gdrive://EEG_Research/experiments/branch_b/phase06_1_verification/`; `0` active Colab sessions remaining  
> **Simultaneous 5-Target `DOCX` Verdict:** **`NOT_FULLY_ACHIEVED`** *(No single Branch B model simultaneously satisfies all 5 original quantitative targets: `B2_S2` achieves `Sens 100% >= 80%`, `ROC 0.853 >= 0.75`, `WT 952 s >= 120 s`, `Snyder p < 0.05` but exceeds `FAR <= 0.50/h` at `0.5722/h` and sits below `AP >= 0.50` at `0.3153`; `B1`/`B2`/`B3` satisfy `FAR <= 0.50/h`, `ROC >= 0.75`, and `WT >= 120 s` but sit below `Sens >= 80%` and `AP >= 0.50`.)*  
> **Clinical & Epistemic Boundary:** Strictly retrospective single-patient biomedical EEG research software — **NOT** a certified medical device, clinical alarm, or diagnostic system. All multi-suite fold evaluations (`110` Stage-1 fold evaluations across splits/seeds/models + Stage-2 + walk-forward) are **repeated evaluations of the SAME `7` physical `chb01` seizures**, NOT `110` independent models or patient cohorts. Because `chb01` was observed across Phases 01–05.1, every Phase 06/06.1 benchmark is strictly a **retrospective causal-isolation & streaming-engineering benchmark on `chb01`** — never untouched prospective clinical validation.

---

## Executive Answers to the Three Phase 06 Scientific Questions

1. **Question 1 — Where does true decision-time future look-ahead actually live across all 16 stages, and how large is it? (`VERIFIED` + `DERIVED`)**  
   On `mne==1.13.2` / `scipy==1.18.1` at `sfreq = 256.0 Hz`, `mne.filter.filter_data(0.5–70 Hz, phase="zero")` alone uses `1,691` taps (`845` future samples = **`3.30078125 s`** one-sided; `6.6015625 s` full span), and `mne.filter.notch_filter([50, 60] Hz, phase="zero")` alone also uses `1,691` taps (`845` future samples = **`3.30078125 s`**). Because both `pipeline_3e_v17` and Branch A (`src/preprocessing/dsp_parity.py`) **cascade** bandpass followed by notch, the exact convolved runtime kernel has **`3,381` taps** (`max_abs_err = 6.66e-16`), leaking **`1,690` future samples = `6.6015625 s`** beyond `t_decision` (full span `13.203125 s`). True decision-time future leakage in Branch A lives **strictly in Stages 2–3** (full-EDF zero-phase BP+Notch) and **Stage 16** (pre-inference oracle ictal/postictal masking), whereas Stages 4, 5, 9, and 10 are **window-internal** (`0.0 s` look-ahead past `t_decision` for a scalar decision emitted at window end), and `scipy.signal.decimate(..., ftype="fir", zero_phase=True)` (`41` taps) exhibits a half-band even-index trap (`1.91e-17` on even impulses) hiding **`74.219 ms`** (`9` samples at `128 Hz`, `6.55%` pre-energy) of odd-index pre-ringing. Across `5` real `chb01` EDFs × `4` perturbations, Branch B achieves exact **`max_abs_diff == 0.0`** pre-cutoff across every DSP, feature, EWMA, logit, Firing Power, and alarm output, with `0.0` chunk-boundary, prefix, and mid-stream resume error and `6/6` forbidden oracle keys rejected (`NoOracleViolationError`).

2. **Question 2 — How much predictive performance is genuinely lost (or preserved) when moving from offline zero-phase Branch A to strictly causal Branch B? (`VERIFIED`)**  
   Under matched `45` Branch A vs `45` Branch B Stage-1 `A1` folds (`3` seeds `42, 123, 2026`, `ddof = 0` population SD), removing `6.6016 s` of zero-phase look-ahead does **NOT** collapse short-horizon `chb01` prediction the way multi-day causal filtering degrades multi-day RNS cycles in `Yang et al. (2026)` (`DOI: 10.1002/epi.70110`), because causal `0.5–70 Hz` SOS IIR group delay is only `5.65–58.25 ms` (`6.85 ms` @ `10 Hz`) relative to a `30 min` SOP:
   - **Zero-Shot `A -> B` (`15` folds, `seed=42`):** Frozen Branch A weights evaluated directly on causal Branch B inputs immediately achieve `5/7` (`71.43%`, `FAR 0.3270/h`, `TIW 2.40%`) on `M4 -> B1`, `5/7` (`71.43%`, `FAR 0.3815/h`, `TIW 5.40%`) on `SR1 -> B2`, and `6/7` (`85.71%`, `FAR 0.4087/h`, `TIW 2.93%`) on `ABL3 -> B3`.
   - **Matched 3-Seed Retrained Stage-1 (`APT`):** Mean Fold `ROC-AUC` shifts by only **`-0.0044`** (`B1` `0.8764` vs `M4` `0.8808`), **`-0.0037`** (`B2` `0.8822` vs `SR1` `0.8859`), and **`-0.0080`** (`B3` `0.8357` vs `ABL3` `0.8437`), while 3-seed mean event sensitivity shifts by `-4.76%` (`B1` & `B3`, `57.14%` vs `61.90%`) and `-9.52%` (`B2`, `57.14%` vs `66.67%`), with `B1` cutting `TIW` nearly in half (`2.94%` vs `5.54%`) and `B2` lowering `FAR/h` (`0.3542` vs `0.4087/h`).
   - **Stage-2 True Causal Streaming (`P06-G`):** `B2_S2_eeg_vit_zero_entropy_ewma` (zero entropy, constant-padded STFT, causal EWMA) reaches **`7/7` (`100.0%`, Clopper–Pearson 95% CI `[59.04%, 100.0%]`)**, **`TIW = 2.95%`**, `WT = 952.0 s`, `Snyder p_Pois = 4.81e-5`, `p_TIW = 1.93e-11`, **`Fold AP = 0.3153`**, **`OOF AP = 0.3127`** — **with the explicit caveat that `FAR/h = 0.5722` (`21 FA / 36.7014 h`) exceeds the `<= 0.50 / h` target by `+0.0722 / h`** (and `dev_pooled` lowers it to `5/7`, `FAR = 0.2180/h`, `TIW = 0.64%`).

3. **Question 3 — Is Branch B genuinely deployable in real time (`batch_size = 1`, `5,000 ms` step budget, `0` oracle fields) and how does it behave under strictly chronological walk-forward? (`VERIFIED`)**  
   **Yes for real-time compute throughput (strictly as a research prototype, NOT a clinical device):** All `20/20` `batch_size = 1` runs across Colab CPU, Colab `Tesla T4` GPU (`VRAM <= 11.28 MiB`), and local Windows CPU achieved **`0` misses vs `5,000 ms`** (`B2_no_ent`: **`8.31 ms`** median / `14.32 ms` p99 on Colab CPU, **`12.11 / 22.60 ms`** on T4 GPU, **`9.79 / 15.45 ms`** on Windows CPU). Full `40.55 h` (`42` EDFs, `29,155` decisions, `0` oracle fields) chronological streaming replay completed in **`437.65 s` (`333.58x` real-time)** with `median = 13.27 ms`, `p99 = 23.68 ms`, `max = 314.87 ms`, **`0 / 29,155` deadline misses**, and `41` physical gap resets. Under strictly chronological expanding walk-forward (`P06-J`, `4/7` warm-up seizures `evt_01..04`, **`3/7` strictly future seizures `evt_05..07`**, `0.0 h` future dev leakage, kept strictly separate from `A1` LOSO), `WF_B2` detected **`3/3` (`100.0%`, wide 95% CI `[29.24%, 100.0%]`)** at elevated `FAR/h = 0.8296` (`TIW = 11.73%`, `p_Pois = 0.0360`), highlighting inter-day distribution drift on trailing `15.17 h` interictal EEG.

---

## Table of Contents

- [Part I — Technical Results & Machine-Readable Verification (`P06-A` through `P06-L`)](#part-i--technical-results--machine-readable-verification-p06-a-through-p06-l)
  - [1. `P06-A` 16-Stage End-to-End Look-Ahead Audit & `P06-B` Three-Filter Kernel Math](#1-p06-a-16-stage-end-to-end-look-ahead-audit--p06-b-three-filter-kernel-math)
  - [2. `P06-C/D/E` Gap Continuity, Real 5-EDF Perturbation Proofs, No-Oracle Guard & 7 Drive Caches](#2-p06-cde-gap-continuity-real-5-edf-perturbation-proofs-no-oracle-guard--7-drive-caches)
  - [3. `P06-F` Stage-1 Matched A/B Experiments (`110` Folds), Min-Phase FIR Control & `APT` vs `LTT`](#3-p06-f-stage-1-matched-ab-experiments-110-folds-min-phase-fir-control--apt-vs-ltt)
  - [4. `P06-G/H` Stage-2 True Causal Streaming, Incremental TCN & Past-Only Adaptive Thresholding](#4-p06-gh-stage-2-true-causal-streaming-incremental-tcn--past-only-adaptive-thresholding)
  - [5. `P06-I` 14-Stage `batch_size=1` Latency, `40.55 h` Zero-Oracle Replay & Wave 2.1B Speedups](#5-p06-i-14-stage-batch_size1-latency-4055-h-zero-oracle-replay--wave-21b-speedups)
  - [6. `P06-J/K/L` Chronological Walk-Forward, GPU Determinism/Resume & Live Colab Notebook](#6-p06-jkl-chronological-walk-forward-gpu-determinismresume--live-colab-notebook)
  - [7. Independent Adversarial Verification Receipt (`1,490` Phase 06 + `388` Phase 06.1 Zero-Import Invariants)](#7-independent-adversarial-verification-receipt-1490-phase-06--388-phase-061-zero-import-invariants)
  - [8. Phase 06.1 Final End-to-End Verification, Reporting Corrections & Research Handoff](#8-phase-061-final-end-to-end-verification-reporting-corrections--research-handoff)
- [Part II — Independent Critical Review of ChatGPT's Phase 06 Proposals & Discrepancies Caught](#part-ii--independent-critical-review-of-chatgpts-phase-06-proposals--discrepancies-caught)
- [Part III — Hướng Dẫn 13 Chủ Đề Dành Cho Người Mới Bắt Đầu (Tiếng Việt)](#part-iii--hướng-dẫn-13-chủ-đề-dành-cho-người-mới-bắt-đầu-tiếng-việt)
- [Part IV — Explicit Retrospective Non-Clinical Limitation Disclosure](#part-iv--explicit-retrospective-non-clinical-limitation-disclosure)

---

# Part I — Technical Results & Machine-Readable Verification (`P06-A` through `P06-L`)

## 1. `P06-A` 16-Stage End-to-End Look-Ahead Audit & `P06-B` Three-Filter Kernel Math

Machine-readable proofs reside in [`p06_a_lookahead_audit_and_filter_math.json`](../artifacts/phase06/p06_a_lookahead_audit_and_filter_math.json) and [`p06_b_c_d_e_causal_dsp_perturbation_and_cache_receipt.json`](../artifacts/phase06/p06_b_c_d_e_causal_dsp_perturbation_and_cache_receipt.json) (`VERIFIED` on `mne==1.13.2`, `scipy==1.18.1`, `numpy==2.5.5`).

### 1.1 Exact 16-Stage End-to-End Look-Ahead Audit (`v17` vs Branch A vs Branch B Stage-1 vs Stage-2)

| Stage | Operation | Past History (`s`) | Future Look-Ahead (`v17` / Branch A) | Branch B Stage-1 (Window-End) | Branch B Stage-2 (True Streaming) | Formal Leakage Classification |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| **01** | EDF reading & resampling | `0.0` | `0.0 s` on native `256 Hz` `chb01` *(global FFT if `sfreq != 256`)* | Causal chunk ingest (`0.0 s`) | Causal chunk ingest (`0.0 s`) | `NO_DECISION_TIME_LEAKAGE_ON_CHB01` |
| **02** | **Full-EDF bandpass (`0.5–70 Hz`)** | `3.3008` | **`+3.30078125 s` (`+845` samples, `1,691`-tap zero-phase FIR)** | **Stateful causal SOS IIR (`0.0 s`)** | **Stateful causal SOS IIR (`0.0 s`)** | **`TRUE_DECISION_TIME_FUTURE_LEAKAGE` (Fixed in B)** |
| **03** | **Full-EDF notch (`[50, 60] Hz`)** | `6.6016` | **`+6.6015625 s` (`+1,690` samples, `3,381`-tap BP+Notch cascade!)** | **Stateful causal SOS notch (`0.0 s`)** | **Stateful causal SOS notch (`0.0 s`)** | **`TRUE_DECISION_TIME_FUTURE_LEAKAGE` (Fixed in B)** |
| **04** | 5-band multiband filtering | `10.0` | `0.0 s` past `t_decision` (window-local `sosfiltfilt`) | Causal per-band `sosfilt` (`0.0 s`) | Stateful causal `sosfilt` (`0.0 s`) | `WINDOW_INTERNAL_NON_CAUSAL_ONLY` |
| **05** | Decimation (`256 -> 128 Hz`) | `10.0` | `0.0 s` past `t_decision` *(41-tap FIR odd-idx `74.219 ms` inside win)* | Causal polyphase FIR (`0.0 s`) | Causal polyphase FIR (`0.0 s`) | `WINDOW_INTERNAL_NON_CAUSAL_ONLY` |
| **06** | Sliding window (`10 s / 5 s`) | `10.0` | `0.0 s` (stamped at `window_end_decision_time`; `v17` unguarded) | Causal ring buffer (`0.0 s`) | Causal ring buffer (`0.0 s`) | `CAUSAL_IF_STAMPED_AT_WINDOW_END` |
| **07** | Signal & entropy normalization | `10.0` | `0.0 s` at decision time (window Z-score + `fit_train` RobustScaler) | Window Z-score (`0.0 s`) | **Causal EWMA running norm (`0.0 s`)** | `CAUSAL_AT_DECISION_TIME_SUBJECT_TO_SPLIT` |
| **08** | Entropy (`SE`, `SPE`, `PE`) | `10.0` | `0.0 s` (operates inside `[t-10s, t]`) | Identical / Optional (`B3`: `0` entropy) | **Disabled (`B2_S2`, `B3_S2`: `0 ms`)** | `CAUSAL_OPERATOR` |
| **09** | STFT frontend (`EEG-ViT`) | `10.0` | `0.0 s` past `t_decision` (`center=True` reflect inside window) | Window-local STFT (`0.0 s`) | **`pad_mode="constant"` STFT (`0.0 s`)** | `WINDOW_INTERNAL_NON_CAUSAL_ONLY` |
| **10** | Neural model layers | `10.0` | `0.0 s` past `t_decision` (intra-window conv/attention/BiLSTM) | Identical to Branch A (`0.0 s`) | **`causal_padding=True` TCN (`0.0 s`)** | `WINDOW_INTERNAL_NON_CAUSAL_ONLY` |
| **11** | Probability calibration | `0.0` | `0.0 s` (frozen `inner_validation` calibrator; `v17` leaky fit) | Frozen `TemperatureScaling` (`0.0 s`) | Frozen `TemperatureScaling` (`0.0 s`) | `CAUSAL_AT_DECISION_TIME_SUBJECT_TO_SPLIT` |
| **12** | Threshold (`APT`/`LTT`/`Adaptive`) | `0.0` / `W` | `0.0 s` in Branch A (`v17` `select_adaptive_sop` leaks up to `3,600 s`) | Frozen `calibration` `APT` (`0.0 s`) | Frozen / `PastOnlyAdaptive` (`0.0 s`) | `CAUSAL_IN_BRANCH_A_B__LEAKY_IN_V17` |
| **13** | Firing Power (`60 s / 12 steps`) | `65.0` | `0.0 s` (strictly past-only `deque`) | Strictly causal (`0.0 s`) | Strictly causal (`0.0 s`) | `STRICTLY_CAUSAL` |
| **14** | Hysteresis (`0.50` / `0.25`) | `5.0` | `0.0 s` | Strictly causal (`0.0 s`) | Strictly causal (`0.0 s`) | `STRICTLY_CAUSAL` |
| **15** | Refractory (`900 s`) | `900.0` | `0.0 s` | Strictly causal (`0.0 s`) | Strictly causal (`0.0 s`) | `STRICTLY_CAUSAL` |
| **16** | **Oracle ictal/postictal masking** | `0.0` | **`ORACLE_GROUND_TRUTH_MASKING` (excises seizures pre-inference)** | **Eliminated (`NoOracleGuard`: `0` fields)** | **Eliminated (`NoOracleGuard`: `0` fields)** | **`ORACLE_MASKING_LEAKAGE` (Fixed in B)** |

### 1.2 Three-Filter Family Characterization (`P06-A` & `P06-B`) & Decimator Half-Band Trap

| Filter Family | Causality Tag | Taps / Sections | One-Sided Look-Ahead | Passband Ripple (`dB`) | Notch Atten `50 / 60 Hz` (`dB`) | Group Delay (`2 / 6 / 10 / 20 / 40 / 65 Hz`, `ms`) | 99% Step Settling (`s`) | BIBO Max Pole |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Branch A MNE Runtime Cascade (`P06-A` & `P06-D`)** | `OFFLINE_NON_CAUSAL_REFERENCE` | **`3,381` taps** (`1,691 * 1,691`) | **`6.6015625 s` (`1,690` samp)** | `0.0481` | `55.95 / 56.81` | `0.0` (all freqs — acausal!) | `3.285 s` (`>0.1 uV` pre-leak) | `0.0` |
| *Branch A 3-Stage Factored Control Ref (`P06-B`)* *(1)* | `OFFLINE_NON_CAUSAL_REFERENCE` | `5,071` taps (`3 × 1,691`) | `9.9023 s` (`2,535` samp) | `0.0481` | `55.95 / 56.81` | `0.0` (all freqs — acausal!) | — | `0.0` |
| **Branch B Min-Phase Matched-Mag FIR (`P06-B`)** | `CAUSAL_ZERO_LOOKAHEAD` | **`5,073` taps** (`3 × 1,691`) | **`0.0 s`** | **`0.0480`** | **`55.95 / 56.81`** | `23.57 / 6.79 / 6.72 / 6.62 / 10.03 / 27.01` | `3.4766` | `0.0` |
| **Branch B Primary Causal SOS IIR (`P06-B`, `v1`)** | `CAUSAL_ZERO_LOOKAHEAD` | **`6` SOS sections** | **`0.0 s`** | `2.3042` | **`240.0 / 240.0`** | `58.25 / 10.50 / 6.85 / 5.65 / 8.25 / 20.43` | `3.6875` | `0.99535` |

> **Adversarial Audit Reconciliation Note *(1)* (`VERIFIED`):** Both `P06-A` (convolution match `6.66e-16`) and `P06-D` (real 5-EDF perturbation radius `1,690` samples = `6.601562 s`) prove that the actual `Branch A` / `pipeline_3e_v17` MNE runtime executes a **2-stage** cascade (`filter_data` `1,691` taps $\to$ single 2-band `notch_filter([50, 60])` `1,691` taps = **`3,381` taps**, **`6.6015625 s`** one-sided look-ahead). In `P06-B`'s matched-magnitude control, the minimum-phase FIR factored the `50 Hz` and `60 Hz` notches into two separate `1,691`-tap stages (`1,691 + 1,691 + 1,691 = 5,073` taps), and its paired zero-phase analytical reference in `p06_b` therefore listed `3 × 1,691 - 2 = 5,071` taps (`9.9023 s`). Both facts are true for their respective designs and reconciled transparently here.  
> **Half-Band Decimator Trap (`DERIVED`):** `scipy.signal.decimate(..., q=2, ftype="fir", zero_phase=True)` (`41` taps) has identically zero non-center even taps (`sinc(2k/2) = 0`), producing `1.91e-17` pre-ringing on an even-index impulse (`idx=1280`) while leaking **`9` samples @ `128 Hz` = `74.219 ms`** (`6.55%` pre-impulse energy) on an odd-index impulse (`idx=1281`; `resample_poly` leaks `74.219 ms`, `6.58%` energy), versus exact **`0.0`** for causal FIR decimation.

![Figure 1: Three-filter magnitude response, passband group delay, and real-EDF future pulse perturbation proof](../artifacts/phase06/figures/fig01_filter_response_group_delay_and_perturbation.png)

---

## 2. `P06-C/D/E` Gap Continuity, Real 5-EDF Perturbation Proofs, No-Oracle Guard & 7 Drive Caches

1. **`P06-C` Physical Continuity Schedule (`42` EDFs, `VERIFIED`):** Auditing exact inter-file gaps across all `42` `chb01` EDFs proved **ALL `41 / 41`** file transitions have physical recording gaps **`> 0.050 s`** (minimum gap `>= 5 s`), yielding **`41` mandatory filter/EWMA/voter resets**, **`0` physical carry transitions**, and **`42` independent continuity chains**. This also explains why `P06-G`'s `cross_role_contiguous_boundary_reset_vs_physical_carry_audit` reports `0` cross-role physically contiguous transitions on `chb01` (`max_steady_state_ge_15s_logit_diff = 0.0`).
2. **`P06-D` Real 5-EDF × 4-Perturbation Zero-Lookahead Proof (`VERIFIED`):** Across `5` real `chb01` EDF segments (`chb01_03, 04, 15, 21, 26`, `70 s` each, cutoff `35.0 s`) × `4` adversarial future perturbations (`broadband_noise_burst`, `high_amplitude_pulse`, `oscillation_22hz`, `step_offset`):
   - **Branch A** leaked up to **`969.68 uV`** across **`1,690` samples (`6.601562 s`)** prior to cutoff (`t_cut = 35.0 s`).
   - **Branch B** achieved exact **`0.0`** (`max_abs_diff == 0.0`) pre-cutoff across every output: SOS IIR, Min-Phase FIR, causal polyphase `128 Hz`, causal 5-band multiband, causal EWMA norm, entropy, `EEG-ViT` logits, `CNN–TCN` logits, Firing Power, and `0` alarm diffs.
   - **Chunk-Size Invariance (`1, 32, 128, 256, 333` samples):** **`max_abs_logit_diff == 0.0`** across all `5` real EDFs.
   - **Mid-Stream Checkpoint Resume:** **`max_abs_logit_diff == 0.0`** across all `5` real EDFs.
   - **Zero-Oracle Enforcement (`src/streaming/engine.py`):** **`6 / 6`** forbidden oracle fields (`event_id`, `is_ictal`, `is_postictal`, `label_class`, `seizure_onset`, `tts`) raise `NoOracleViolationError`.
3. **`P06-E` Seven Branch B Causal Cache Layers Built on Colab CPU & Mirrored to `32.985 TB` Drive (`VERIFIED`):**

| Cache Relative Directory (`gdrive://EEG_Research/cache/...`) | Files | `.meta.json` | Size (`GiB`) | Inventory SHA-256 Prefix |
| :--- | :---: | :---: | :---: | :--- |
| `branch_b/B_causal_sosfilt_256hz/chb01` | `85` | `42/42` | `3.0631` | `c75f2ab10321` |
| `branch_b/B_causal_broadband_128hz/chb01` | `85` | `42/42` | `1.5316` | `1d07a6470f1b` |
| `branch_b/window_features/chb01` | `337` | `42/42` | `0.0097` | `e75e71c3b5f6` |
| `branch_b/B_causal_minphase_fir_128hz/chb01` | `85` | `42/42` | `1.5316` | `7d6d25e3dfd8` |
| `branch_b/B_causal_broadband_128hz_ewma/chb01` | `85` | `42/42` | `1.5316` | `6a7037f7691c` |
| `branch_b/model_ready/xds_128hz_causal_bands_channels_time/chb01` | `169` | `42/42` | `15.2930` | `4263e0b2a093` |
| `branch_b/model_ready/xds_128hz_causal_ewma_bands_channels_time/chb01` | `169` | `42/42` | `15.2930` | `1b531a97fc0a` |
| **Total (`7` Branch B Cache Layers)** | **`1,015`** | **`294/294`** | **`38.2536`** | **`100%` Drive-Verified** |

---

## 3. `P06-F` Stage-1 Matched A/B Experiments (`110` Folds), Min-Phase FIR Control & `APT` vs `LTT`

All `110` Stage-1 `A1` fold evaluations (`15` Zero-Shot `A -> B` + `45` Branch A + `45` Branch B + `5` Min-Phase FIR Control — testing splits, seeds, and models over the **SAME `7` physical `chb01` seizures**, NOT `110` independent models or patient cohorts) were evaluated over full `42`-EDF `chb01` (`36.7014 h` interictal / `40.1208 h` monitored; receipt: [`p06_f_stage1_matched_ab_45folds_summary.json`](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json)). **Statistical Convention (`VERIFIED`):** All `3`-seed `Mean ± SD` values use **population SD (`ddof = 0`)** over $N = 3$ seeds (`42, 123, 2026`), matching Phases 05 & 05.1. **DSP Attribution Scope (`VERIFIED`):** Pair 1 (`M4_A1 -> B1`) isolates a **1-factor** causal shift (Stage 2–3 full-EDF filter replacement), Pair 2 (`SR1_A -> B2`) isolates **2 factors** (Stage 2–3 filter + causal `2x` polyphase decimation), and Pair 3 (`ABL3_A -> B3`) represents a **3-factor** causal DSP shift (Layer-2 causal SOS + 5-band causal SOS filterbank + causal Hamming-41 polyphase `2x` decimation).

### 3.1 `P06-F1` Zero-Shot Transfer (`Frozen Branch A Weights -> Causal Branch B Inputs`, `seed=42`, `15` Folds)

| Zero-Shot Pair (`APT`, `5/5` Folds) | `TP/7` (`Sens`) | `FA` (`FAR/h`) | `TIW %` | Med `WT (s)` | Nominal `Snyder p_Pois` (`p_TIW`) | Mean Fold `ROC` | Mean Fold `AP` (`Trap PR`) | Detected Warning Times (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M4_A1 -> B1` (`256 Hz` ViT+Ent)** | `5/7` (`71.43%`) | `12` (`0.3270`) | `2.40%` | `837.0` | `0.00108` (`1.59e-7`) | `0.8755` | `0.3256` (`0.3244`) | `[1557, 580, 1645, 267, 837]` |
| **`SR1_A -> B2` (`128 Hz` ViT+Ent)** | `5/7` (`71.43%`) | `14` (`0.3815`) | `5.40%` | `772.0` | `0.00210` (`8.77e-6`) | `0.8885` | `0.3560` (`0.3547`) | `[1622, 575, 1660, 643, 772]` |
| **`ABL3_A -> B3` (`128 Hz` 5B TCN)** | **`6/7` (`85.71%`)** | `15` (`0.4087`) | `2.93%` | `1161.5` | `0.000197` (`4.31e-9`) | `0.8498` | `0.3137` (`0.3123`) | `[1036, 1740, 1287, 1665, 943, 857]` |

### 3.2 Matched `45 vs 45` Three-Seed Stage-1 Comparison (`seeds = 42, 123, 2026`, `ddof = 0`, `APT`)

| Matched Pair (`5/5` `A1` Folds × `3` Seeds) | Arm | Per-Seed `TP/7` | `Sens %` (`Mean ± SD`) | `FAR/h` (`Mean ± SD`) | `TIW %` (`Mean ± SD`) | Mean Fold `ROC` | Mean Fold `AP` (`Trap PR`) | Pooled OOF `ROC` | Pooled OOF `AP` (`Trap PR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pair 1: `EEG-ViT 256 Hz + Ent`** | **`M4_A1` (A)** | `5, 3, 5` | `61.90 ± 13.47%` | `0.3724 ± 0.0514` | `5.54 ± 1.20%` | `0.8808 ± 0.0077` | `0.3040 ± 0.0236` (`0.3029`) | `0.8457` | `0.2781` (`0.2777`) |
| **Pair 1: `EEG-ViT 256 Hz + Ent`** | **`B1` (B)** | `5, 3, 4` | `57.14 ± 11.66%` | `0.3724 ± 0.0463` | **`2.94 ± 1.18%`** | `0.8764 ± 0.0081` | `0.2913 ± 0.0223` (`0.2902`) | `0.8271` | `0.2783` (`0.2780`) |
| *Paired Delta `Δ (B1 - M4_A1)`* | *`Δ`* | *`0, 0, -1`* | *`-4.76%`* | *`0.0000`* | *`-2.60%`* | *`-0.0044`* | *`-0.0127` (`-0.0127`)* | *`-0.0186`* | *`+0.0002` (`+0.0003`)* |
| **Pair 2: `EEG-ViT 128 Hz + Ent`** | **`SR1_A` (A)** | `5, 4, 5` | `66.67 ± 6.73%` | `0.4087 ± 0.0222` | `3.83 ± 0.60%` | `0.8859 ± 0.0158` | `0.3381 ± 0.0460` (`0.3368`) | `0.8451` | `0.3083` (`0.3081`) |
| **Pair 2: `EEG-ViT 128 Hz + Ent`** | **`B2` (B)** | `5, 3, 4` | `57.14 ± 11.66%` | **`0.3542 ± 0.0222`** | `3.65 ± 1.39%` | `0.8822 ± 0.0079` | `0.3083 ± 0.0380` (`0.3071`) | **`0.8598`** | `0.2817` (`0.2815`) |
| *Paired Delta `Δ (B2 - SR1_A)`* | *`Δ`* | *`0, -1, -1`* | *`-9.52%`* | *`-0.0545`* | *`-0.18%`* | *`-0.0037`* | *`-0.0298` (`-0.0297`)* | *`+0.0147`* | *`-0.0266` (`-0.0266`)* |
| **Pair 3: `CNN–TCN 128 Hz 5-Band`** | **`ABL3_A` (A)** | `6, 5, 2` | `61.90 ± 24.28%` | `0.2816 ± 0.0715` | `5.19 ± 0.78%` | `0.8437 ± 0.0067` | `0.2534 ± 0.0075` (`0.2520`) | `0.8320` | `0.2462` (`0.2458`) |
| **Pair 3: `CNN–TCN 128 Hz 5-Band`** | **`B3` (B)** | **`4, 4, 4`** | `57.14 ± 0.00%` | `0.4087 ± 0.0222` | `5.37 ± 0.84%` | `0.8357 ± 0.0109` | `0.2447 ± 0.0147` (`0.2435`) | `0.8262` | `0.2357` (`0.2354`) |
| *Paired Delta `Δ (B3 - ABL3_A)`* | *`Δ`* | *`-2, -1, +2`* | *`-4.76%`* | *`+0.1271`* | *`+0.18%`* | *`-0.0080`* | *`-0.0087` (`-0.0085`)* | *`-0.0058`* | *`-0.0105` (`-0.0104`)* |

- **Common `A ∩ B` Eligible Coverage Audit (`VERIFIED`):** Every single seed (`42, 123, 2026`) across all 3 pairs yielded **identical** pooled `TP/7`, `FAR/h`, and `TIW %` on the common `A ∩ B` window intersection (`28,887` non-ictal windows; `0` dropped coverage discrepancy between native and common `A ∩ B` evaluation).
- **Same-Magnitude Control (`B2_minphase_fir_seed42` vs `B2_sos_iir_seed42`, `5` Folds, `VERIFIED`):** Isolating phase-only distortion (`0.0480 dB` ripple matched to Branch A) vs IIR roll-off/phase (`6`-section SOS IIR): both detect **`5/7` (`71.43%`)** seizures (`WT`: `767.0 s` vs `777.0 s`), with Min-Phase FIR achieving slightly fewer FAs (`12` vs `13`; **pooled `FAR/h = 0.3270`** [unweighted per-fold mean `0.3265`], `TIW = 5.90%`, `p_Pois = 0.00108`) while **Causal SOS IIR outperforms Min-Phase FIR on every ranking metric** (`Mean Fold ROC 0.8921` vs `0.8826`, **`Mean Fold AP 0.3620 [Trap 0.3609]`** vs `0.2942 [0.2930]`, **`OOF AP 0.3333 [Trap 0.3331]`** vs `0.2964 [0.2960]`, `TIW 5.41%` vs `5.90%`) at `1000x` lower filter-order cost!
- **Strict & Heuristic `LTT` (`alpha = 0.03, delta = 0.10`, `VERIFIED`):** Across **ALL `110 / 110`** Stage-1 folds (`45` Branch A + `45` Branch B + `5` Min-Phase FIR + `15` Zero-Shot) plus all Stage-2 & walk-forward folds, **both Strict LTT and Heuristic LTT abstained `100%` (`0/7` TP, `0` FA, `0.00%` TIW)** — mathematically confirming `Phase 04`’s finite-sample proof (`~24–33` non-overlapping 15-min blocks `< B_min(0.03, 0.10) = 76`).

![Figure 2: Matched 3-seed Branch A vs Branch B comparison across all three pairs](../artifacts/phase06/figures/fig02_matched_ab_multiseed_comparison.png)

---

## 4. `P06-G/H` Stage-2 True Causal Streaming, Incremental TCN & Past-Only Adaptive Thresholding

Machine-readable proofs reside in [`p06_g_h_stage2_streaming_and_online_threshold_summary.json`](../artifacts/phase06/p06_g_h_stage2_streaming_and_online_threshold_summary.json) (`seed = 42`, `5/5` `A1` folds, `36.7014 h` interictal).

### 4.1 `P06-G` Stage-1 (Window-End) vs Stage-2 (True Causal Streaming) Disentanglement (`APT`)

| Suite (`A1` `5/5`, `seed = 42`) | Stage / Key Causal Changes | `TP/7` (`Sens %`, `95% CI`) | `FA` (`FAR/h`) | `TIW %` | Med `WT (s)` | Nominal `p_Pois` (`p_TIW`) | Mean Fold `ROC` | Mean Fold `AP` (`Trap PR`) | OOF `ROC` | OOF `AP` (`Trap PR`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2` Stage-1** (`128 Hz` ViT+Ent) | Causal SOS + Polyphase, Window Z, `reflect` STFT | `5/7` (`71.43%`, `[29.0, 96.3]`) | `13` (`0.3542`) | `5.41%` | `777.0` | `0.00153` (`8.86e-6`) | `0.8921 ± 0.0249` | `0.3620 ± 0.1040` (`0.3609`) | `0.8698` | `0.3333` (`0.3331`) |
| **`B2_S2` Stage-2** (`128 Hz` ViT, 0-Ent, EWMA) | **Zero entropy, `constant` STFT, Causal EWMA** | **`7/7` (`100.0%`, `[59.0, 100.0]`)** | **`21` (`0.5722`*)** | **`2.95%`** | `952.0` | **`4.81e-5` (`1.93e-11`)** | `0.8533 ± 0.0588` | `0.3153 ± 0.0807` (`0.3139`) | `0.8371` | `0.3127` (`0.3123`) |
| **`B3` Stage-1** (`128 Hz` 5B TCN) | Causal SOS + 5B `sosfilt`, Window Z, symmetric conv | `4/7` (`57.14%`, `[18.4, 90.1]`) | `16` (`0.4360`) | `4.58%` | `704.0` | `0.0279` (`1.38e-4`) | `0.8448 ± 0.0500` | `0.2512 ± 0.0627` (`0.2500`) | `0.8302` | `0.2399` (`0.2396`) |
| **`B3_S2` Stage-2** (`128 Hz` 5B Causal TCN) | **`causal_padding=True` TCN + Causal EWMA** | `4/7` (`57.14%`, `[18.4, 90.1]`) | **`14` (`0.3815`)** | **`2.94%`** | `361.0` | `0.0183` (`2.45e-5`) | `0.8090 ± 0.0747` | `0.2340 ± 0.0742` (`0.2327`) | `0.8077` | `0.2289` (`0.2286`) |

> **`*` Mandatory Target-Boundary Disclosure (`VERIFIED`):** `B2_S2` detects all `7/7` `chb01` seizures (`WT = [66, 952, 1542, 585, 1580, 1018, 777] s`) at `TIW = 2.95%`, **but its `FAR/h = 0.5722` (`FAR_eligible = 0.6609/h`) exceeds the `<= 0.50/h` quantitative target by `+0.0722/h`**. Under `dev_pooled` calibration (Table 4.2 below), `B2_S2` drops to `FAR/h = 0.2180` (`TIW = 0.64%`) at `5/7` (`71.43%`), illustrating the exact sensitivity–FAR operating trade-off on single-patient `chb01`.  
> **`CausalIncrementalTCNStreamer` Verification (`VERIFIED`):** Replacing full `10 s` window recomputation with incremental `5 s` chunk convolution achieved **`1.658x` CPU speedup** (`12.004 -> 7.242 ms` median, `max_abs_diff = 2.38e-7` fp32 conv parity, **`0.0`** feature-ring parity, **`0.0`** mid-stream `get_state`/`set_state` resume diff). On `Tesla T4` GPU, incremental `5 s` chunks are `0.954x` (`4.168` vs `3.978 ms`) due to tiny kernel launch overhead at `batch_size = 1`.

### 4.2 `P06-H` Frozen `APT` vs Disjoint `dev_pooled` `APT` vs `PastOnlyAdaptiveThresholdController` (`5` Suites)

| Suite (`A1` `5/5`, `seed = 42`) | Frozen Calibration `APT` (`TP`, `FAR/h`, `TIW`, `p_Pois`) | Disjoint `dev_pooled` `APT` (`TP`, `FAR/h`, `TIW`, `p_Pois`) | `PastOnlyAdaptiveThreshold` (`TP`, `FAR/h`, `TIW`, `p_Pois`) |
| :--- | :--- | :--- | :--- |
| **`B1_seed42`** (`256 Hz` ViT+Ent) | `5/7`, `0.4360/h`, `3.86%`, `0.00369` | `3/7`, **`0.1635/h`**, `0.60%`, `0.0122` | **`7/7`**, `1.0081/h`, `16.12%`, `0.00127` |
| **`B2_seed42`** (`128 Hz` ViT+Ent) | `5/7`, `0.3542/h`, `5.41%`, `0.00153` | `3/7`, **`0.2452/h`**, `1.18%`, `0.0345` | **`7/7`**, `1.1171/h`, `16.07%`, `0.00220` |
| **`B2_S2`** (`128 Hz` ViT, 0-Ent, EWMA) | **`7/7`**, `0.5722/h`, `2.95%`, `4.81e-5` | `5/7`, **`0.2180/h`**, `0.64%`, `1.76e-4` | **`7/7`**, `1.1989/h`, `19.19%`, `0.00318` |
| **`B3_seed42`** (`128 Hz` 5B TCN) | `4/7`, `0.4360/h`, `4.58%`, `0.0279` | `4/7`, **`0.2452/h`**, `0.84%`, `0.00413` | **`7/7`**, `1.5258/h`, `25.61%`, `0.0105` |
| **`B3_S2`** (`128 Hz` 5B Causal TCN) | `4/7`, `0.3815/h`, `2.94%`, `0.0183` | `3/7`, **`0.2997/h`**, `0.88%`, `0.0563` | **`7/7`**, `1.4986/h`, `20.71%`, `0.00965` |

> **Operating-Point Insight (`INTERPRETATION`):** Unsupervised past-only quantile adaptation reliably boosts sensitivity to `7/7` (`100%`) across all `5/5` suites by tracking non-stationary baseline drift, **but at an operationally unacceptable `FAR/h = 1.01–1.53/h` and `TIW = 16.1%–25.6%`** (`2x–3x` above the `0.50/h` target). Conversely, strictly disjoint `dev_pooled` (`inner_val ∪ calib`) slashes `FAR/h` (`0.16–0.30/h`) and `TIW` (`0.60%–1.18%`) while reducing `TP` (`3/7–5/7`).

---

## 5. `P06-I` 14-Stage `batch_size=1` Latency, Accelerated `40.55 h` Zero-Oracle Engineering Replay & Wave 2.1B Speedups

Receipts: [`p06_i_end_to_end_realtime_latency_benchmark.json`](../artifacts/phase06/p06_i_end_to_end_realtime_latency_benchmark.json) & [`p06_bottleneck_optimization_benchmark.json`](../artifacts/phase06/p06_bottleneck_optimization_benchmark.json). Every single one of the `20/20` runs verified exact additivity across all 14 stages (`max_abs_diff = 1.776e-15 ms`) and **`0` misses vs `5,000 ms` step deadline**.

> **Mandatory 5-Way Real-Time Latency & Pacing Separation (`VERIFIED`):** Never conflate compute speed with clinical warning time or `1x` wall-clock testing:  
> 1. **Per-window compute latency:** `8.31–95.14 ms` median (`< 2%` of the `5,000 ms` step budget).  
> 2. **Initial window acquisition buffer:** `10.0 s` cold-start buffering (`+ 6.85 ms` @ `10 Hz` SOS IIR group delay) before decision #1.  
> 3. **Firing Power accumulation lag:** minimum **`30.0 s`** (`6` positive consecutive `5 s` steps over the `12`-step `60 s` sliding buffer to cross `fp_thr_on = 0.50`).  
> 4. **Clinical seizure warning lead time (`WT`):** `361.0–1,161.5 s` median prior to seizure onset (`>= 60 s` SPH).  
> 5. **Benchmark pacing mode:** All `wall_clock_paced` rows in `p06_i` ran with `pacing_speedup_factor = 20` (**`20x accelerated paced replay`**, NOT `1x` real wall-clock pacing).

### 5.1 Real-Time `batch_size = 1` Latency Across 3 Environments (`Accelerated` / `20x Accelerated Paced Replay`)

| Environment | Streaming Configuration | Mode | Median (`ms`) | `p95` (`ms`) | `p99` (`ms`) | Max (`ms`) | Misses (`>5s`) | Dominant Stage (`mean ms`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Colab CPU** (`2` vCPU) | `B1` (`256 Hz` ViT + Ent) | Accel | `83.25` | `88.84` | `90.53` | `91.20` | `0` | `entropy_ms` (`75.74`) |
| **Colab CPU** (`2` vCPU) | `B2` (`128 Hz` ViT + Ent) | Accel | `84.50` | `91.65` | `93.27` | `93.31` | `0` | `entropy_ms` (`75.82`) |
| **Colab CPU** (`2` vCPU) | **`B2_no_ent` (`128 Hz` ViT, 0-Ent)** | Accel | **`8.31`** | `13.28` | **`14.32`** | `14.71` | `0` | `inference_ms` (`4.86`) |
| **Colab CPU** (`2` vCPU) | `B3` (`128 Hz` 5B TCN, 0-Ent) | Accel | `36.13` | `43.61` | `56.06` | `60.25` | `0` | `resample_multiband` (`20.88`) |
| **Colab `Tesla T4`** (`<=11.28 MiB`) | `B1` (`256 Hz` ViT + Ent) *(exact JSON!)* | Accel | **`56.16`** | `65.60` | **`75.03`** | `78.55` | `0` | `entropy_ms` (`52.54`) |
| **Colab `Tesla T4`** (`<=11.28 MiB`) | `B2` (`128 Hz` ViT + Ent) | Accel | `95.14` | `106.46` | `113.08` | `114.48` | `0` | `entropy_ms` (`79.40`) |
| **Colab `Tesla T4`** (`<=11.28 MiB`) | **`B2_no_ent` (`128 Hz` ViT, 0-Ent)** | Accel | **`12.11`** | `21.80` | **`22.60`** | `22.65` | `0` | `resample_multiband` (`8.98`) |
| **Colab `Tesla T4`** (`<=11.28 MiB`) | `B3` (`128 Hz` 5B TCN, 0-Ent) | Accel | `18.22` | `20.62` | `29.17` | `32.44` | `0` | `resample_multiband` (`11.38`) |
| **Colab `Tesla T4`** (`<=11.28 MiB`) | `B3_S2` (`128 Hz` 5B Causal TCN+EWMA) | Accel | `26.33` | `34.65` | `44.24` | `46.58` | `0` | `resample_multiband` (`20.76`) |
| **Windows CPU** (`30`-win smoke) | **`B2_no_ent` (`128 Hz` ViT, 0-Ent)** | Smoke | **`9.79`** | `12.28` | **`15.45`** | `16.54` | `0` | `inference_ms` (`5.16`) |
| **Windows CPU** (`30`-win smoke) | `B3` (`128 Hz` 5B TCN, 0-Ent) | Smoke | `30.39` | `37.50` | `44.72` | `46.69` | `0` | `resample_multiband` (`14.59`) |

*(All `9` `wall_clock_paced` runs on Colab CPU & T4 — explicitly `20x accelerated paced replay` (`speedup_factor = 20`), NOT `1x` wall-clock — likewise recorded `0` misses; GPU peak VRAM across all T4 runs stayed strictly between `10.25–11.28 MiB`, `< 0.08%` of T4's `15 GiB` VRAM.)*

![Figure 3: End-to-end 14-stage batch_size=1 streaming latency breakdown across Colab CPU, Tesla T4 GPU, and Windows CPU](../artifacts/phase06/figures/fig03_realtime_batch1_stage_latency_breakdown.png)

### 5.2 Accelerated `40.55 h` Zero-Oracle Engineering Replay, Window Count Reconciliation & Wave 2.1B Speedups

- **Accelerated `42`-EDF (`40.5522 h`) Zero-Oracle Engineering Replay (`VERIFIED` — `0` Clinical Trial Claims):** Replayed all **`29,155`** `5 s` steps end-to-end with **`0` oracle fields supplied** in **`437.65 s` (`333.58x` accelerated engineering replay)** at `median = 13.27 ms`, `mean = 14.49 ms`, `p95 = 20.76 ms`, `p99 = 23.68 ms`, `max = 314.87 ms`, **`0 / 29,155` deadline misses**, **`41` physical gap resets**, and `57` emitted alarm episode onsets (`[RETROSPECTIVE EVALUATION OVERLAY]` rendered solely after streaming finishes in Figure 4).
- **Exact 4-Number Window Count Reconciliation (`VERIFIED`):**
  1. **`29,155`:** Exact total physical sliding-window decisions emitted across all `42` `chb01` EDFs (`p06_i` `n_decisions_emitted = 29155`, confirmed independently by Path B sum `28,887 + 268 = 29,155` in Phase 06.1).
  2. **`29,129` (Stale Prose String Reconciled):** Stale prose typo inside `p06_i_end_to_end_realtime_latency_benchmark.json` (`line 3099`, `"scientific_scope_note": "...0/29,129 deadline misses..."`), superseded by the machine-verified counter `n_decisions_emitted = 29,155`.
  3. **`28,887`:** Non-ictal / non-postictal evaluation windows (`29,155 - 268` excised ictal & postictal windows).
  4. **`28,803`:** SPH-excluded binary ranking windows (`28,887 - 84` SPH windows: `2,378` preictal + `26,425` interictal).
- **Wave 2.1B Zero-Drift Bottleneck Optimizations (`86c6e5e`, `VERIFIED` — Micro-Benchmark vs Full-Epoch Scope):**
  - **Opt 1 (`SharedRecordTensorCache` + auto `workers=0`):** `33.7079 s -> 0.0327 s` (**`1,032.36x` — explicitly scoped to synthetic/micro DataLoader process-spawn setup overhead on `59` windows × `2` epochs on Windows!**). On real `42`-EDF `Tesla T4` full-fold training (`p06_f`), actual wall-clock epoch speed is **`5.13–7.05 s/epoch`** (`B2_minphase` `5.13 s/ep`, `B2` `5.26 s/ep` [`503.94 s` / `84` epochs, `768` RAM cache hits, `0` fallbacks], `B1` `7.05 s/ep`), **`16.04 s/epoch`** on 5-band `B3` (`142` RAM budget fallbacks), and `19.95 s/epoch` on `SR1_A`.
  - **Opt 2 (Vectorized streaming & Z-score):** 4D multiband `63.247 -> 33.668 ms` (**`1.88x`**), 2D raw `24.280 -> 21.464 ms` (**`1.13x`**), `max_abs_diff = 0.0`.
  - **Opt 3 (`_foreach_norm` single sync + telemetry-off):** 200 calls `288.995 -> 134.416 ms` (**`2.15x`**, fp32 reduction order `abs_norm_diff = 1.45e-6 < 1e-5`); 2-epoch `TrainingEngine` `3.1886 -> 0.4677 s` (**`6.82x`**), **`max_abs_weight_diff = 0.0`**.
  - **Opt 4 (Numba `prange` entropy + `--in-process` suite):** 22-ch `10 s` entropy `35.778 -> 10.520 ms` (**`3.40x`**, `SE/SPE/PE` diff `0.0`); 2-fold suite `114.5426 -> 21.3779 s` (**`5.36x`**), `0.0` logit/prediction diff.

![Figure 4: Full 40.55 h zero-oracle chronological streaming replay on chb01 with post-hoc retrospective seizure overlay](../artifacts/phase06/figures/fig04_streaming_replay_demo_chb01.png)

---

## 6. `P06-J/K/L` Chronological Walk-Forward, GPU Determinism/Resume & Live Colab Notebook

Receipts: [`p06_j_chronological_and_pseudoprospective_audit.json`](../artifacts/phase06/p06_j_chronological_and_pseudoprospective_audit.json) & [`p06_j_k_l_walkforward_repro_and_notebook_receipt.json`](../artifacts/phase06/p06_j_k_l_walkforward_repro_and_notebook_receipt.json).

### 6.1 `P06-J` Expanding Chronological Walk-Forward (Strictly Separate from `A1` LOSO!)

Because `P06-J` proved **`5/5` `A1` folds (`38.8%–93.8%` future dev hours)** and **`7/7` `A0` folds (`40.3%–94.2%`)** train/calibrate on recordings chronologically AFTER the held-out seizure, Phase 06 executed a supplemental **3-step expanding chronological walk-forward** consuming `chb01_rec_001..016` (`16.00 h`, `4/7` seizures `evt_01..04`) strictly as warm-up and evaluating **`3/7` strictly future seizures (`evt_05`, `evt_06`, `evt_07` + `15.17 h` trailing interictal = `22.9028 h` interictal exposure, `0.0 h` future dev leakage)**:

| Walk-Forward Suite (`3` Future Seizures, `APT`, `seed=42`) | `TP/3` (`Sens %`, `95% CI`) | `FA` (`FAR/h`) | `TIW %` | Med `WT (s)` | Nominal `p_Pois` (`p_TIW`) | Step Mean `ROC` | Step Mean `AP` (`Trap`) | OOF `ROC` | OOF `AP` (`Trap`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`WF_B2` (`EEG-ViT 128 Hz`)** | **`3/3` (`100.0%`, `[29.2, 100.0]`)** | `19` (`0.8296`) | `11.73%` | `787.0` | `0.0360` (`0.00162`) | `0.7076` | `0.2960` (`0.2949`) | `0.8426` | `0.2768` (`0.2761`) |
| **`WF_B3` (`CNN–TCN 128 Hz 5B`)** | **`3/3` (`100.0%`, `[29.2, 100.0]`)** | `26` (`1.1352`) | `38.50%` | `947.0` | `0.0753` (`0.0571`) | `0.6315` | `0.1726` (`0.1715`) | `0.6586` | `0.0834` (`0.0831`) |

- **Per-Step Drift Breakdown (`WF_B2` / `WF_B3`, `future_dev_hours = 0.0` on every step):**
  - Step 1 (`evt_05`, `2.44 h` interictal): `WF_B2` `1/1, 3 FA (1.23/h), AP 0.1201`; `WF_B3` `1/1, 4 FA (1.64/h), AP 0.1578`.
  - Step 2 (`evt_06`, `5.24 h` interictal, preserving `rec_020`'s `246` preictal windows): `WF_B2` `1/1, 2 FA (0.38/h), AP 0.4735`; `WF_B3` `1/1, 2 FA (0.38/h), AP 0.3291`.
  - Step 3 (`evt_07` + `15.17 h` trailing interictal = `15.23 h`): `WF_B2` `1/1, 14 FA (0.92/h), AP 0.2944`; `WF_B3` `1/1, 20 FA (1.31/h), AP 0.0308`.
- **Strict Separation Rule:** Because `N = 3` yields wide `Clopper–Pearson 95% CI [29.2%, 100.0%]`, `P06-J` is **strictly a supplemental pseudo-prospective drift audit**, NEVER merged with or substituted for `N = 7` `A1` LOSO.

### 6.2 `P06-K` GPU Determinism & Step-15 Resume + `P06-L` Live Colab Notebook (`4/4` Modes)

- **`P06-K` (`Tesla T4`, `seed = 42`, `2` Epochs, `VERIFIED` with Scope Disclosure):**
  - `B2_eeg_vit_128hz_fold0` & `B3_cnn_tcn_128hz_fold0`: 2-run GPU determinism **`max_abs_weight_diff = 0.0`**, **`max_abs_logit_diff = 0.0`**; step-15 mid-epoch interrupt/resume **`max_abs_weight_diff = 0.0`**, **`max_abs_logit_diff = 0.0`**.
  - **Honest Scope Disclosure:** `p06_j_k_l` records **`local_checkpoints_deleted_and_drive_only_restored: false`** (`drive_checkpoint_rel_dir: null`) — the exact `0.0` step-15 resume executed on local Colab `/content` SSD (with Drive sync mirrored separately under `p06_k_drive_resume_verify`), NOT via a destructive local-SSD wipe + Drive-only cold restore. We report that exact boundary honestly.
  - **GPU Mid-Stream Causal Engine Resume:** `10` streaming decisions on `Tesla T4`, **`max_abs_logit_diff = 0.0`**.
- **`P06-L` Live Colab Notebook Execution ([`colab/06_branch_b_causal_streaming.ipynb`](../colab/06_branch_b_causal_streaming.ipynb), `VERIFIED`):** Executed cleanly on Colab `Tesla T4` at pinned SHA `86c6e5e` across **all `4 / 4` workflow modes** (`122.483 s` total, `0` cell errors, `verdict = "PASS"`):
  - `train_or_resume` (`46.719 s`, SHA `7ce41c816d72`), `evaluate_only` (`26.762 s`, SHA `5401e44a320c`), `compare_matched_a_vs_b` (`13.011 s`, SHA `eb117e1a1314`), and `streaming_replay_demo` (`35.991 s`, SHA `6961d63d6a3d`).

---

## 7. Independent Adversarial Verification Receipt (`1,490` Phase 06 + `388` Phase 06.1 Zero-Import Invariants)

Machine-readable receipts: [`artifacts/phase06/independent_verification_receipt.json`](../artifacts/phase06/independent_verification_receipt.json) (+ [`.sha256.json`](../artifacts/phase06/independent_verification_receipt.json.sha256.json)) and [`artifacts/phase06_1/independent_verification_receipt.json`](../artifacts/phase06_1/independent_verification_receipt.json) (+ [`.sha256.json`](../artifacts/phase06_1/independent_verification_receipt.json.sha256.json)).

| Verification Gate | Result | Verified Metric / Evidence |
| :--- | :---: | :--- |
| **Zero-`src.*`-Import Independent Math Audit (Phase 06 + 06.1)** | **PASS (`1,490` + `388` invariants)** | `0` imports from `src.*`; Phase 06 `1,452` exact `1.776e-15` + `38` rounded `0.0`; Phase 06.1 `378` exact **`5.551e-17`** + `10` rounded **`0.0`** |
| **SHA-256 Sidecars & Visual Figure Audit** | **PASS (`7/7` + `5/5`, `5/5` PNGs)** | All Phase 06 (`7/7`) & Phase 06.1 (`5/5`) `.sha256.json` sidecars match byte-for-byte; all `5/5` PNGs (`< 200 KB`) visually verified |
| **Full Regression Test Suite (`pytest tests -v`)** | **PASS (`161 / 161`, `1,613.89 s`)** | `21` Phase 06.1 (`12` parity/ckpt + `9` notebook/CLI) + `21` Phase 06 + `119` Phase 01–05.1 across `26` modules (`0` failed, `0` skipped) |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`51` files), `scripts/` (`23` files), `tests/` (`26` files) — `0` leakage hits |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`85` DOIs, `0` issues)** | `docs/` (`21` files, `85` DOIs, `16` arXiv, `85` PMID/PMC, `0` issues) & `10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/` (`6` files, `0` issues) |
| **Baseline Immutability & Colab Session Cleanup** | **PASS** | `pipeline_3e_v17` SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a` untouched; `README.md`, `requirements.txt`, `AGENTS.md`, `.agents/` untouched; **`0` active Colab sessions** |

---

## 8. Phase 06.1 Final End-to-End Verification, Reporting Corrections & Research Handoff

Following the Phase 06 merge (`5d5db4a`), **Phase 06.1** (code SHA `152ebf46cc38d7fb99240022332a30a68825af3d`, executed purely on Colab Intel Xeon CPU with `0` GPU compute units) closed every remaining engineering verification gap between cached evaluation, trained-model raw-EDF streaming, destructive cold Drive-only recovery, and final research handoff:

### 8.1 Committed Stage-2 Configs & Trained-Model Streaming Factory (`Section 1`)
- Committed standalone Stage-2 configs: [`configs/phase06_b2_s2_eeg_vit_zero_entropy_ewma_128hz_a1.yaml`](../configs/phase06_b2_s2_eeg_vit_zero_entropy_ewma_128hz_a1.yaml) (`B2_S2`) and [`configs/phase06_b3_s2_cnn_tcn_causal_pad_ewma_128hz_a1.yaml`](../configs/phase06_b3_s2_cnn_tcn_causal_pad_ewma_128hz_a1.yaml) (`B3_S2`).
- Hardened `CausalStreamingEngine.from_trained_fold(...)` (`src/streaming/engine.py`) to delegate directly to canonical `src/preprocessing/causal_dsp.py` operators (`use_canonical_cache_dsp=True`, `firwin(41, cutoff=56.0)`, `CausalOnlineNormalizer(tau=30 s, min_warmup=16, clip_z=10.0)`, `fp32_layer_quantization=True`), eliminating all DSP drift between cache construction and real-time raw-EDF streaming.

### 8.2 Independent Weight-to-Metric Verification (`Section 3`, [`p06_1_b2_s2_and_b3_weight_verification.json`](../artifacts/phase06_1/p06_1_b2_s2_and_b3_weight_verification.json))
Fresh PyTorch CPU forward passes from trained `checkpoints/best_inner_val.pt` over causal cache shards vs T4 GPU-persisted `predictions.npz`, with scratch recomputation of `TemperatureScaling`, `APT`, `Strict LTT`, and `Heuristic LTT`:

| Suite (`A1` `5/5`, `seed = 42`, Xeon CPU vs T4 GPU) | Cross-Device Max Logit / Prob Diff | `TP/7` (`Sens %`) | `FA` (`FAR/h`, `36.7014 h`) | Mean Fold `ROC` (`|Δ|` vs T4) | Mean Fold `AP` (`Trap PR`) | Med / Min `WT (s)` | `LTT` / `Heuristic LTT` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2_S2` (`EEG-ViT 128 Hz`, 0-Ent, EWMA)** | `7.269e-4` / **`7.117e-5`** | **`7/7` (`100.0%`)** | `21` (`0.572185*`) | `0.853320` (`1.44e-6`) | `0.315316` (`0.313948`) | `952.0 / 66.0` | `0/7` (`100%` ABSTAINED) |
| **`B3` (`CNN–TCN 128 Hz`, 5-Band, 0-Ent)** | `1.526e-5` / **`1.639e-6`** | **`4/7` (`57.14%`)** | `16` (`0.435951`) | `0.844788` (`0.0`) | `0.251189` (`0.250042`) | `704.0 / 292.0` | `0/7` (`100%` ABSTAINED) |

### 8.3 Full 5-Fold (`42` Real Raw `.edf` Files, `13/13` Checkpoints) Path A vs Path B No-Oracle Streaming Equivalence (`Section 2`, [`p06_1_cache_vs_raw_streaming_equivalence.json`](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json))

| Baseline (`5/5` Folds, `42` Raw `.edf` Files, `0` Layer-1 Fallbacks) | Matched / Total Path B Windows | Max Temporal Diff (`Pre / Post`) | Same-Device Max Score Diff (`Pre / Post`) | Path A vs Path B `TP/7` & `FA` (`FAR/h`) | Path A vs Path B `TIW %` | Med / Min `WT (s)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2_S2` (`seed=42`)** | `28,887` (`+268 = 29,155`) | **`0.0 / 0.0` (bit-exact)** | **`1.895e-7 / 1.712e-7`** | `7/7`, `21` (`0.572185`) vs **`7/7`, `21` (`0.572185`)** | `2.95%` vs **`2.78%`** | `952.0 / 66.0` (exact) |
| **`B3` (`seed=42`)** | `28,887` (`+268 = 29,155`) | **`0.0 / 0.0` (bit-exact)** | **`3.118e-7 / 4.707e-7`** | `4/7`, `16` (`0.435951`) vs **`4/7`, `16` (`0.435951`)** | `4.58%` vs **`4.05%`** | `704.0 / 292.0` (exact) |

- **Exact Root Cause of Slight `TIW` Shift (`VERIFIED`):** On Folds `0, 1, 2, 4`, all alarm onsets match identically (`0.0 s` diff). Exclusively in **Fold 3 — immediately following `chb01_evt_06` in `chb01_21.edf` (`onset = 71,779.0 s`, `offset = 71,872.0 s`, NOT `evt_05` in Fold 2!)** — Path A's oracle ictal/postictal excision creates a `> 7.5 s` gap that resets `DecoupledAlarmPolicy`'s `900 s` refractory timer early (emitting FAs at `72,077 s` & `73,237 s` on `B2_S2`; `72,027 s` on `B3`), whereas zero-oracle Path B traverses the seizure uninterrupted and carries its `900 s` refractory timer naturally (emitting at `72,812 s` & `73,787 s` on `B2_S2`; `72,737 s` on `B3`), lowering `TIW` while preserving exact `TP`, `FA`, `FAR/h`, and warning times.
- **Visual Audit of Phase 06.1 Figure 1 (`73,033 B < 250 KB`, SHA-256 `748facaf...`):** Banner `[RETROSPECTIVE TRAINED-MODEL REPLAY — NO ORACLE]` verified cleanly on `chb01_03.edf -> chb01_04.edf` (`evt_01` & `evt_02`). **Transparent Visual Audit Notes:** (i) Panel 3 plots exact `12`-step `60 s / 5 s` `Firing Power` (`1/12 = 0.0833` increments where `6` positive steps reach `tau_on = 0.50`), whereas the legend label reads `"Path B Firing Power (6-step window)"`; (ii) Panel 4 displays `|Delta Score|` up to `~1–2e-5` because it plots CPU Path B against persisted T4 GPU `predictions.npz` (`cross-device FP32` parity `<= 7.12e-5`), whereas same-device Xeon CPU Path A vs Path B stays `<= 1.895e-7`.

![Phase 06.1 Figure 1: Trained B2_S2 Fold-0 no-oracle raw-EDF streaming vs cached evaluation on chb01_03 -> chb01_04](../artifacts/phase06_1/figures/fig01_b2_s2_trained_streaming_vs_cache_replay.png)

### 8.4 Live Notebook Verification (`8/8` `PASS`), Cold Drive-Only `shutil.rmtree` Restore & Final Handoff Package (`Sections 4, 5, 7`)
- **Live [`colab/06_branch_b_causal_streaming.ipynb`](../colab/06_branch_b_causal_streaming.ipynb) Verification ([`p06_1_notebook_workflow_verification.json`](../artifacts/phase06_1/p06_1_notebook_workflow_verification.json), `316.90 s`, `152ebf46`):** All **`8 / 8`** live Colab CPU runs `PASS` (`4/4` `compare_matched_a_vs_b`, `TRAINED_MODEL_REPLAY` `B2_S2`, `ENGINEERING_BENCHMARK_RANDOM_INIT` `B3`, `inference_only` `B2_S2` Fold 0, `evaluate_only` `B2_S2` Fold 0), with **`build_cache`** and **`train_or_resume`** transparently recorded as **`"NOT_RUN"`** in Phase 06.1 (`train_or_resume` CLI/config/4-role shard layout dry-run verified).
- **Destructive Local-Wipe (`shutil.rmtree`) Cold Google-Drive-Only Restore ([`p06_1_drive_only_checkpoint_restore_receipt.json`](../artifacts/phase06_1/p06_1_drive_only_checkpoint_restore_receipt.json), `166.92 s`):** Resolves Phase 06's `P06-K` local-SSD limitation completely — after `shutil.rmtree` (`local_dir_exists_after_wipe = false`), cold restore strictly from `gdrive://EEG_Research/experiments/branch_b/phase06_1_verification/cold_drive_restore_probe/` achieved **`max_abs_param_diff = 0.0`**, **`train/val_loss_diff = 0.0`** on `B2_S2` training, and **`max_abs_logit/score/fp_diff = 0.0`** on `v6.1.0` `StreamGenerationCheckpointManager` both on `gen_2` (`90 s`) cold restore AND after intentionally corrupting `gen_2` (`64 B` truncation) to verify automatic fallback to `gen_1` (`60 s`).
- **Final Vietnamese Study & Handoff Package ([`10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/`](../10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/README.md)):** Complete 6-file self-contained research & learning guide (`README.md`, `01_UPSTREAM_A0_BRANCH_A_VA_BRANCH_B.md`, `02_BANG_KET_QUA_CHU_CHOT_VA_DOI_CHIEU_DOCX.md`, `03_TOM_TAT_HANH_TRINH_PHASE_01_DEN_06_1.md`, `04_HUONG_DAN_COLAB_GOOGLE_DRIVE_VA_TAI_LAP.md`, `05_GIAO_TRINH_HOC_TAP_EEG_TU_CO_BAN_VA_GIOI_HAN.md`), verified `0` broken relative links, `0` local file-URI links, `0` secrets, `0` citation placeholder issues.

---

# Part II — Independent Critical Review of ChatGPT's Phase 06 Proposals & Discrepancies Caught

1. **Exact Look-Ahead Math Corrected (`3.3008 s` vs `6.6016 s` vs `9.9023 s`):** Earlier shorthand attributed `6.6016 s` to bandpass alone. `P06-A` proved `mne.filter.filter_data(0.5–70 Hz, phase="zero")` alone has `3.30078125 s` one-sided look-ahead (`6.6016 s` full span), while cascading bandpass (`1,691` taps) + single 2-band notch (`1,691` taps) yields **`3,381` taps = exact `6.6015625 s` one-sided future look-ahead**. Simultaneously, our adversarial audit caught that `P06-B`'s 3-stage factored control (`5,073` min-phase taps) paired against a `5,071`-tap (`9.9023 s`) analytical reference, and reconciled both transparently.
2. **Scope Warning Against Blindly Extrapolating `Yang et al. (2026)`:** `Yang et al. (2026)` (`DOI: 10.1002/epi.70110`) found severe causal drops (`AUC 0.76 -> 0.63`, `PTIW 35% -> 60%`) on **multi-day (`5–50 d`) intracranial RNS cycles** where causal filter lag spans *days*. On `chb01`'s short-horizon (`30 min` SOP) `256 Hz` scalp EEG, causal SOS IIR lag is only `5.65–58.25 ms`, which explains why matched Stage-1 causal retraining lost only `0.0037–0.0080` Mean Fold `ROC-AUC` and why zero-shot `A -> B` immediately preserved `5/7–6/7` sensitivity.
3. **Why `B2_S2` (`7/7`) Must NOT Be Marketed as Meeting All Targets Simultaneously:** Although `B2_S2_eeg_vit_zero_entropy_ewma` achieves `7/7 (100%)` sensitivity, `TIW = 2.95%`, and `8.31–12.11 ms` inference latency, its **`FAR/h = 0.5722` exceeds `<= 0.50/h` by `+0.0722/h`**, and `N = 7` still has a wide `Clopper–Pearson 95% CI [59.04%, 100.0%]`. Claiming "all targets achieved" would violate epistemic integrity.
4. **Why `PastOnlyAdaptiveThresholdController` Fails the `FAR/h` Constraint:** Unsupervised rolling quantile tracking removes threshold freeze-out (`7/7` across all `5/5` suites), but blindly follows interictal score drifts downward and inflates `FAR/h` to `1.01–1.53/h` (`TIW 16.1%–25.6%`). True online calibration on multi-day EEG requires multi-day baseline estimation or clinically validated recalibration triggers rather than unguarded short-window quantile tracking.
5. **Why `LTT` Remains Structurally Uncertifiable on `chb01`:** `100%` abstention (`0/7`) across all `110` Stage-1 + Stage-2 + walk-forward folds proves that no causal filter or model tweak can bypass `Angelopoulos et al. (2025)`’s finite-sample lower bound $B_{\min}(0.03, 0.10) = 76$ independent blocks when `chb01` calibration contains only `~24–33` autocorrelated 15-min blocks.
6. **Three Minor Board-Summary-vs-JSON Discrepancies Caught & Corrected by `lead-verifier`:**
   - `B1` Colab `Tesla T4` GPU `batch_size=1` accelerated latency: exact JSON is **`56.16 ms` median / `75.03 ms` p99** (matching `fig03`'s `56.2`), NOT the interim summary's `55.66 / 74.34`.
   - `B2_minphase_fir_seed42` `FAR/h`: exact JSON pooled value is **`0.3270 / h`** (`12 FA / 36.7014 h`), while `0.3265 / h` is the unweighted per-fold mean `per_fold_distributions.far_per_h.mean`.
   - `P06-K` mid-epoch step-15 resume: Phase 06's `p06_j_k_l` JSON recorded **`local_checkpoints_deleted_and_drive_only_restored: false`** (`drive_checkpoint_rel_dir: null`), proving exact `0.0` local-SSD interrupt/resume rather than a destructive local-wipe Drive-only restore; **subsequently resolved in Phase 06.1** via `shutil.rmtree` cold Google-Drive-only restore (`max_abs_diff == 0.0` on training & `v6.1.0` streaming + `64 B` corrupt-latest fallback, [`p06_1_drive_only_checkpoint_restore_receipt.json`](../artifacts/phase06_1/p06_1_drive_only_checkpoint_restore_receipt.json)).

---

# Part III — Hướng Dẫn 13 Chủ Đề Dành Cho Người Mới Bắt Đầu (Tiếng Việt)

1. **Lọc nhân quả (*causal*) vs không nhân quả (*non-causal*):** Bộ lọc *zero-phase* (`filtfilt` / `mne phase="zero"`) đọc cả tín hiệu **tương lai** (`+6.60 s` trong Branch A) để triệt tiêu độ trễ pha — rất đẹp khi vẽ báo cáo hồi cứu, nhưng bất khả thi ngoài đời thực vì tại thời điểm `t` thiết bị chưa thể biết sóng EEG ở `t + 6 s`. Bộ lọc nhân quả (`sosfilt`) chỉ dùng các mẫu `<= t`.
2. **Độ trễ nhóm (*group delay*):** Mọi bộ lọc nhân quả đều làm trễ từng dải tần một lượng nhỏ gọi là *group delay*. Với bộ lọc `0.5–70 Hz` bậc 4 của Branch B, độ trễ chỉ khoảng `5.65–58.25 ms` (`6.85 ms` ở `10 Hz`) — cực nhỏ so với cửa sổ dự báo cơn động kinh `30 phút` (`1,800 s`), nên gần như không làm mất thời gian cảnh báo.
3. **Min-Phase FIR vs IIR `sosfilt`:** *Minimum-phase FIR* giữ nguyên biên độ đáp ứng giống hệt bộ lọc MNE (`0.048 dB` ripple) nhưng cần tới `5,073` hệ số nhân tích chập. *SOS IIR* chỉ cần `6` khâu bậc hai (`6` *biquads*), nhanh gấp nhiều lần, triệt nhiễu `50/60 Hz` sâu `240 dB` và thực tế cho `AP` cao hơn (`0.3620` vs `0.2942`) trên `chb01`.
4. **Bẫy tiền dao động (*pre-ringing*) khi giảm tần số lấy mẫu (*decimation*):** Bộ giảm mẫu FIR `41`-tap mặc định của `scipy` có các hệ số chẵn bằng `0`, khiến kiểm thử xung ở chỉ số chẵn tưởng như không có rò rỉ (`1.9e-17`), nhưng ở chỉ số lẻ lại rò rỉ ngược `74.22 ms` (`6.55%` năng lượng). Branch B dùng bộ lọc giảm mẫu *polyphase* nhân quả để đưa rò rỉ về đúng `0.0`.
5. **Nhân quả tại thời điểm ra quyết định (*window-end*) vs từng mẫu (*sample-by-sample*):** Nếu mô hình đợi nhận đủ `10 s` dữ liệu `[t - 10s, t]` rồi mới xuất 1 điểm dự báo tại `t` (Stage-1), mọi phép tính *bên trong* `10 s` đó đều không nhìn quá `t`. Stage-2 đi thêm một bước nữa: dùng chuẩn hóa EWMA và tích chập nhân quả (`causal_padding=True`) để từng bước bên trong cũng chỉ nhìn quá khứ.
6. **Chuẩn hóa trượt nhân quả (*Causal EWMA*):** Thay vì chuẩn hóa bằng trung bình/độ lệch chuẩn của cả cửa sổ hay cả file, EWMA cập nhật kỳ vọng và phương sai trượt theo hàm mũ chỉ từ các mẫu quá khứ (`<= t`) và **reset sạch** mỗi khi gặp khoảng ngắt ghi EEG (`41` khoảng ngắt trên `chb01`).
7. **Firing Power & Trễ hai ngưỡng (*Hysteresis*):** Thay vì hú còi ngay khi 1 cửa sổ `5 s` vượt ngưỡng (rất dễ báo giả do nhiễu nháy mắt/cử động cơ), *Firing Power* đếm tỷ lệ cửa sổ vượt ngưỡng trong `60 s` gần nhất (`12` bước): chỉ bật cảnh báo khi đạt `>= 0.50` (`fp_thr_on`) và chỉ tắt khi tụt xuống `< 0.25` (`fp_thr_off`).
8. **Thời gian trơ sau cảnh báo (*Refractory suppression*):** Sau khi phát cảnh báo, hệ thống giữ trạng thái trơ `900 s` (`15 phút`) để không đếm trùng một đợt báo động kéo dài thành nhiều báo động giả liên tiếp, đồng thời loại trừ khoảng trơ khi tính `FAR_eligible/h`.
9. **`APT` vs `Strict LTT` vs `Heuristic LTT`:** `APT` chọn phân vị thực nghiệm (`97%`) trên tập hiệu chuẩn — đơn giản, hoạt động được nhưng không có bảo chứng xác suất mẫu hữu hạn. `LTT` (`Angelopoulos 2025`) đòi hỏi tối thiểu **`76` khối độc lập** cho `alpha=0.03, delta=0.10`, nhưng `chb01` chỉ có `~24–33` khối tương quan, nên `LTT` tự động từ chối ra ngưỡng (`ABSTAINED`, `0/7`) một cách trung thực thay vì cấp chứng nhận giả.
10. **Streaming không dùng "nhãn tiên tri" (*Zero-Oracle*):** Khi chạy thật ngoài bệnh viện, máy không biết trước khi nào cơn co giật đang xảy ra để tự cắt bỏ đoạn *ictal/postictal* (Stage 16). Branch B chặn cứng `6/6` trường nhãn bằng `NoOracleViolationError` và chạy suốt `40.55 giờ` (`29,155` bước) chỉ bằng tín hiệu EEG thô.
11. **Walk-Forward theo thời gian vs LOSO:** Chia LOSO (`A1`) tách rời từng cụm cơn co giật nhưng vẫn dùng các file ghi *sau* cơn để huấn luyện cho cơn *trước*. `P06-J` Walk-Forward chỉ học từ quá khứ (`evt_01..04`) để dự đoán tương lai (`evt_05..07`, `0.0 giờ` dữ liệu tương lai), phơi bày rõ hơn hiện tượng trôi phân phối (*distribution drift*) theo thời gian (`FAR 0.83/h`).
12. **Ngân sách độ trễ thời gian thực (`batch_size = 1`):** Với nhịp ra quyết định mỗi `5,000 ms`, tổng thời gian xử lý 1 cửa sổ của `B2_no_ent` chỉ là `8.3–12.1 ms` (`< 0.25%` ngân sách) và chỉ tốn `<= 11.28 MiB` VRAM — chạy mượt cả trên CPU thường lẫn GPU nhúng (phải tách bạch với `10 s` chờ gom cửa sổ đầu và `30 s` tích lũy Firing Power).
13. **Giới hạn đơn bệnh nhân (`chb01`) & Bước tiếp theo đa bệnh nhân:** Mọi kết quả Phase 01–06 mới thực hiện trên **1 bệnh nhi duy nhất (`chb01`, `7` cơn co giật)**. Mô hình tốt trên `chb01` hoàn toàn có thể giảm mạnh độ chính xác trên bệnh nhân khác (`chb02`, `chb03`, `chb05`...) do khác vị trí ổ động kinh, kiểu sóng và chu kỳ ngủ — kiểm chứng đa bệnh nhân trên dữ liệu chưa từng nhìn thấy là bước bắt buộc trước bất kỳ kết luận khái quát hóa nào.

---

# Part IV — Explicit Retrospective Non-Clinical Limitation Disclosure

1. **Non-Clinical Research Boundary:** All code, models, streaming engines, and metrics in this repository are **strictly retrospective biomedical EEG research artifacts** — NOT a certified medical device, clinical seizure-warning product, or diagnostic tool.
2. **Single-Patient Cohort (`N = 1` Subject, `7` Physical Seizures):** Despite executing `110` Stage-1 folds, Stage-2 suites, and walk-forward steps, every evaluation reuses the **same `7` physical seizures** of pediatric subject `chb01` (`Clopper–Pearson 95% CI` for `5/7` spans `[29.0%, 96.3%]`; for `7/7` spans `[59.0%, 100.0%]`; for `3/3` walk-forward spans `[29.2%, 100.0%]`).
3. **Prior-Observation & Retrospective Caveat:** `chb01` was analyzed across Phases 01–05.1 prior to Phase 06. Accordingly, Phase 06 is a **controlled causal-isolation and real-time engineering benchmark on `chb01`**, NOT untouched prospective clinical validation (`Cook et al. 2013`, `PMID: 23642342`; `Kerr et al. 2024`, `PMC11269262`).
4. **Anonymized CHB-MIT Timestamps:** CHB-MIT EDF start timestamps are anonymized/shifted, so chronological drift observed in `P06-J` and Phase 05.1 **cannot** be attributed to specific circadian hours, sleep stages, or unrecorded medication changes without external polysomnography annotations.
5. **Unmet Multi-Patient & Prospective Clinical Scope:** Generalization across unseen CHB-MIT patients (`chb02`–`chb24`, noting `chb01` and `chb21` are the same subject recorded 1.5 years apart per `Howsawi et al. 2026`, `PMC13807713`), external EEG cohorts (`Siena`, `TUH`, `EPILEPSIAE`), true `1x` hardware-in-the-loop multi-day wall-clock telemetry, and prospective clinical trials remain explicitly outside Phase 06/06.1's claimed verification scope (whereas destructive `shutil.rmtree` cold Google-Drive-only checkpoint restore was closed in Phase 06.1 Section 8.4).
