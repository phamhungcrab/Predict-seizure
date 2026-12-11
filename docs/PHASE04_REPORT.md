# PHASE04_REPORT.md — Scientific Evaluation, Calibration, APT, LTT & Alarm Policy Engineering

> **Phase:** **Phase 04 + 04.1 / 06 — Scientific Evaluation, Calibration, APT, LTT, Alarm Policy & `v4.1.0` Hardening**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(0 tasks marked `ACCEPTED`; awaiting user & ChatGPT sign-off to unlock Phase 05)*  
> **Clean Colab CPU-Executed Code SHAs (`worktree_dirty: false`, ZERO GPU):** Phase 04 `e9aa55447ab4d26ea285cdbfe3577a98ba86ff81` · **Phase 04.1 `f56bd33784e66fe9171ea936907530e9aff6988a`**  
> **Evidence Commits (`origin/research/chb01`):** Phase 04 `b691287221e83702975a598f48257e390f341089` $\to$ `54e20eb52c262660d08e1d3fe3a80826036b88d4` · **Phase 04.1 `ad819789f049395c09e25ffc99c9b3f64cebf983`**  
> **Immutable Legacy Reference:** `pipeline_3e_v17` blob SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a` *(strictly read-only, `git diff` empty)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — **NOT** a certified clinical diagnostic or seizure-warning device. Real-data metrics below come from **Fold-0 engineering pilots (`n_events = 2`) ONLY**, never full 5-fold `chb01` clinical performance claims.

---

## Table of Contents

- [1. Legacy Module 8 & 9 Forensic Audit (`AUD-22`–`AUD-27`)](#1-legacy-module-8--9-forensic-audit-aud-22aud-27)
- [2. Verified Scientific Literature & Bibliographic Corrections](#2-verified-scientific-literature--bibliographic-corrections)
- [3. Probability Calibration Architecture & Disjoint Fit-Role Design](#3-probability-calibration-architecture--disjoint-fit-role-design)
- [4. Standalone Adaptive Percentile Thresholding (`APT`)](#4-standalone-adaptive-percentile-thresholding-apt)
- [5. Standalone Learn-Then-Test (`LTT`) with Fixed-Sequence Testing](#5-standalone-learn-then-test-ltt-with-fixed-sequence-testing)
- [6. Statistical Assumptions, Temporal Dependence & Closed-Form $B_{\min}(\alpha,\delta)$ Proof](#6-statistical-assumptions-temporal-dependence--closed-form-b_minalphadelta-proof)
- [7. Decoupled 3-Threshold Alarm Policy & Fixed-Denominator Warm-Up](#7-decoupled-3-threshold-alarm-policy--fixed-denominator-warm-up)
- [8. Fixed-SOP Episode-Onset Event Matching & Always-On Defeat](#8-fixed-sop-episode-onset-event-matching--always-on-defeat)
- [9. False Alarm Rate (`FAR/h`) Exposure & Alarm-Eligible Denominators](#9-false-alarm-rate-farh-exposure--alarm-eligible-denominators)
- [10. Event-Level Sensitivity, Multi-Fold Pooling & Uncovered-Event Policy](#10-event-level-sensitivity-multi-fold-pooling--uncovered-event-policy)
- [11. Warning Time at Decision Time & Late-SPH Accounting](#11-warning-time-at-decision-time--late-sph-accounting)
- [12. Time-in-Warning (`TIW`) Interictal & Overall Accounting](#12-time-in-warning-tiw-interictal--overall-accounting)
- [13. Chance-Level Significance (`Snyder 2008` Poisson & TIW) & Exact `95% CI`](#13-chance-level-significance-snyder-2008-poisson--tiw--exact-95-ci)
- [14. Stage 1 Synthetic Verification Suite & Regression Tests (`100 / 100` PASS)](#14-stage-1-synthetic-verification-suite--regression-tests-100--100-pass)
- [15. Stages 2–6 Actual Fold-0 Drive Prediction Evaluation & Independent Recalculation](#15-stages-26-actual-fold-0-drive-prediction-evaluation--independent-recalculation)
- [16. Live Colab CPU Execution, `colab/05_evaluate.ipynb` DAG Resume & Drive Sync](#16-live-colab-cpu-execution-colab05_evaluateipynb-dag-resume--drive-sync)
- [17. Side-by-Side Comparison: `APT` vs `LTT` vs Legacy `pipeline_3e_v17`](#17-side-by-side-comparison-apt-vs-ltt-vs-legacy-pipeline_3e_v17)
- [18. Explicit Limitations & Epistemic Boundaries](#18-explicit-limitations--epistemic-boundaries)
- [19. Handoff Contract to Phase 05](#19-handoff-contract-to-phase-05)
- [20. Hướng Dẫn Chuyên Sâu Bằng Tiếng Việt Cho Người Dùng (19 Khái Niệm Cốt Lõi — Cấu Trúc 9 Mục)](#20-hướng-dẫn-chuyên-sâu-bằng-tiếng-việt-cho-người-dùng-19-khái-niệm-cốt-lõi--cấu-trúc-9-mục)
- [21. Phase 04.1 Hardening Addendum (`EVALUATION_IMPLEMENTATION_VERSION = "4.1.0"`)](#21-phase-041-hardening-addendum-evaluation_implementation_version--410)
- [22. Frozen Phase 05 Protocol & 2025–2026 4-Architecture Critique](#22-frozen-phase-05-protocol--20252026-4-architecture-critique)

---

## 1. Legacy Module 8 & 9 Forensic Audit (`AUD-22`–`AUD-27`)

Static line-by-line inspection of immutable [`pipeline_3e_v17`](../pipeline_3e_v17) Modules 8–9 (`L727`–`L1016`, plus fold orchestration `L1197`–`L1240`) together with empirical reproduction on real Fold-0 predictions (`artifacts/phase04/fold0_pilot_eval/comparison/comparison_report.json`) established **six structural defects** (`VERIFIED`):

| Audit ID | Exact Legacy Location | Defect Mechanism | Quantitative / Clinical Failure | Phase 04 Fix & File Locator |
| :--- | :--- | :--- | :--- | :--- |
| **`AUD-22`** | `pipeline_3e_v17:L777, L812, L815, L990-994, L1005-1011` | **Coupled score & Firing Power thresholds:** Reuses the exact same scalar `thr_on` both to binarize window scores (`scores >= thr_on`) AND to trigger Firing Power (`fp[i] >= thr_on`), and computes `thr_off` as a score percentile (`percentile(inter_scores, pct_off)`). | Changing score scale (e.g., Platt/Temperature Scaling) silently shifts the required fraction of positive windows in the 60 s vote window (e.g., `thr_on=0.745` demands `9/12` votes instead of `6/12`). | Decoupled 3-threshold voter (`score_threshold`, `fp_thr_on=0.50`, `fp_thr_off=0.25`) in [`src/evaluation/alarm_policy.py`](../src/evaluation/alarm_policy.py). |
| **`AUD-22b`** | `pipeline_3e_v17:L785-786, L796` | **Variable-denominator warm-up spike:** Divides cumulative vote count by `(i - s + 1)` instead of fixed `fp_steps = 12`. | A single 1-window noisy spike right after any recording gap produces `FP = 1/1 = 1.0 >= thr_on`, firing an instant false alarm on 1 window. | `fp_warmup_policy="fixed_denominator"` (`count / fp_steps`, requiring `>= 6/12` windows even at segment start) in [`src/evaluation/alarm_policy.py`](../src/evaluation/alarm_policy.py). |
| **`AUD-23`** | `pipeline_3e_v17:L846-856, L861-864` | **Active-state matching, compressed-mask FA merging, `1e-8` hack & missing clinical metrics:** Awards `TP` whenever `(r_alarm == 1) & (r_tts >= sph_s)` (allowing an alarm started hours earlier in interictal to bleed across the preictal boundary and score `TP`), counts FAs on compressed `alarm[inter_mask]` (merging separate interictal FAs separated by a preictal slice), divides by `inter_h + 1e-8`, and omits `TIW`, `Snyder (2008)` $p$-value, and `Clopper-Pearson 95% CI`. | Always-on detector scores `100%` Sensitivity; zero-interictal folds explode `FAR` to `1e8/h`; discontiguous FAs are undercounted. | Fixed-SOP **episode-onset** matching `onset_t in [t_sz - SOP - SPH, t_sz - SPH]`, timeline episode classification (`FA` / `TP` / `LATE_SPH`), `NaN` when exposure `== 0`, plus `TIW`, `Snyder (2008)` & `Clopper-Pearson 95% CI` in [`src/evaluation/metrics.py`](../src/evaluation/metrics.py). |
| **`AUD-24`** | `pipeline_3e_v17:L910-936, L1213-1214` | **Unconstrained Platt slope & AP/PR-AUC conflation:** Fits `LogisticRegression(solver="lbfgs")` with no `a > 0` monotonicity guard (risking score-order inversion on noisy folds), includes SPH windows in `y_bin_te = (yt > 0)`, and reports `average_precision_score` under the key `auc_pr`. | Negative slope flips ranking silently; `AP` (step-wise) and trapezoidal `PR-AUC` are conflated; SPH contaminates ranking. | Positive-slope `MonotonicPlattCalibrator` (`a <= 0 -> ABSTAINED`) & `TemperatureScalingCalibrator` (`T > 0` strictly order-preserving) in [`src/evaluation/calibration.py`](../src/evaluation/calibration.py); separate `roc_auc`, `average_precision`, and `pr_auc_trapezoidal` with `sph_mode="exclude"` in [`src/evaluation/metrics.py`](../src/evaluation/metrics.py). |
| **`AUD-25`** | `pipeline_3e_v17:L1197, L1204-1217` | **Calibration-threshold scope reuse:** Fits `fit_platt_scaling(pred_val, yv)` and selects thresholds `select_threshold(yv, pred_val, ...)` on the exact same `calib_idx` windows (`n_overlap > 0`). | Violates out-of-sample independence required by LTT finite-sample bounds and biases development risk estimates downward. | Strict disjoint fit role (`fit_role="inner_validation"` vs `selection_role="calibration"`, `n_overlap_windows == 0`) enforced by fail-closed `CalibrationScopeOverlapError` & `OuterTestLeakageError` in [`src/evaluation/validator.py`](../src/evaluation/validator.py). |
| **`AUD-26`** | `pipeline_3e_v17:L940-973, L997-1012` | **Invalid LTT data-dependent grid & i.i.d. sliding-window assumption:** Constructs `candidates` from `np.unique(inter_scores)` (order statistics of the calibration sample itself), treats `n = len(inter_scores)` 50%-overlapping EEG windows as i.i.d. in Hoeffding–Bentkus, and omits `B_min` / dependence checks. | Empirical FWER inflates to **`16.0%–26.9%`** at nominal `delta = 10%` under serial dependence (proven in Stage 4 Monte Carlo stress suite). | A-priori fixed descending grid (`grid_mode="fixed_uniform"`), `contiguous_block` (`900 s`) unit aggregation, lag-1 autocorrelation & Ljung–Box audit, explicit $B_{\min}(\alpha,\delta)$ gate, and fail-closed `ABSTAINED -> inf` in [`src/evaluation/ltt.py`](../src/evaluation/ltt.py). |
| **`AUD-27`** *(New in Phase 04)* | `pipeline_3e_v17:L741-753, L880-895` | **Per-file evaluation loop & TTS-step event splitter fragments cross-file `A1` seizures:** `metrics_grouped` evaluates each EDF independently and `_find_event_runs` splits whenever `tts[i] != tts[i-1] - step_s`. | On real `chb01` Fold-0 `outer_test`, cross-file seizure `chb01_evt_02` (spanning `chb01_03.edf` and `chb01_04.edf`) is split into **2 pseudo-events**, turning `2` true seizures into **`3` pseudo-events** (`TP = 1/3 = 33.3%`)! | Timeline-continuous evaluation over chronological patient wall-clock time anchored to canonical `data_manifests/chb01_seizure_events.csv` in [`src/evaluation/metrics.py`](../src/evaluation/metrics.py). |

---

## 2. Verified Scientific Literature & Bibliographic Corrections

All Phase 04 evaluation, calibration, alarm post-processing, and statistical risk-control designs are grounded in [`docs/RESEARCH_REFERENCES.md`](RESEARCH_REFERENCES.md) (`59` unique verified DOIs, `9` arXiv IDs, `57` PMID/PMCs, `0` placeholders via `paper_citation_audit.py`) and [`artifacts/phase04/p04_02_literature_and_statistical_protocol.json`](../artifacts/phase04/p04_02_literature_and_statistical_protocol.json) (`21` Phase 04 sources audited with strict epistemic provenance tags):

- **Core Clinical Evaluation & Chance Predictors (`VERIFIED`):** Winterhalder et al. (2003, *Epilepsy & Behavior*, `10.1016/S1525-5050(03)00105-7`); Maiwald et al. (2004, *Physica D*, `10.1016/j.physd.2004.02.013`); Winterhalder et al. (2006, *Clin. Neurophysiol.*, `10.1016/j.clinph.2006.07.312`); Snyder et al. (2008, *J. Neural Eng.*, `10.1088/1741-2560/5/4/004`); Andrzejak et al. (2009, *Clin. Neurophysiol.*, `10.1016/j.clinph.2009.05.019`); Kuhlmann et al. (2018, *Nat. Rev. Neurol.*, `10.1038/s41582-018-0055-2`); Clopper & Pearson (1934, *Biometrika*, `10.1093/biomet/26.4.404`).
- **Firing Power, Calibration & Risk Control (`VERIFIED`):** Teixeira et al. (2012, *IEEE EMBC*, `10.1109/EMBC.2012.6347490`; 2014, *CMPB*, `10.1016/j.cmpb.2014.02.007`); Batista et al. (2024, *Sci. Rep.*, `10.1038/s41598-023-50609-z`, `PMC10764904`); Platt (1999); Niculescu-Mizil & Caruana (2005, `10.1145/1102351.1102430`); Guo et al. (2017, *ICML*, `arXiv:1706.04599`); Davis & Goadrich (2006, `10.1145/1143844.1143874`); Saito & Rehmsmeier (2015, *PLOS ONE*, `10.1371/journal.pone.0118432`); Angelopoulos et al. (2025, *Ann. Appl. Stat.*, `10.1214/24-aoas1998`, `arXiv:2110.01052`); Bates et al. (2021, *JACM*, `10.1145/3478535`); Hoeffding (1963, `10.1080/01621459.1963.10500830`); Bentkus (2004, `10.1214/009117904000000360`); Ljung & Box (1978, `10.1093/biomet/65.2.297`).
- **Five Bibliographic Fact-Checks & Corrections (`VERIFIED`):**
  1. **Maiwald et al. (2004)** was published in *Physica D* `194(3–4):357–368` (`10.1016/j.physd.2004.02.013`), **not** *Clinical Neurophysiology* (Winterhalder 2006 & Andrzejak 2009 are in *Clin. Neurophysiol.*).
  2. **Angelopoulos et al. (2025)** was published in *The Annals of Applied Statistics* `19(2):1641–1662` (`10.1214/24-aoas1998`), **not** *The Annals of Statistics*.
  3. **No peer-reviewed "Russo et al." Firing Power paper exists** in OpenAlex/Europe PMC/web indexes; the authentic Firing Power lineage is **Teixeira et al. (2012, 2014)** and **Batista et al. (2024)** (`PMC10764904`).
  4. **Chen et al. (2026) `10.64898/2026.11.10.26367449`** is confirmed a real non-peer-reviewed medRxiv **`PREPRINT`** (`ABSTRACT_ONLY`; internal equations unverified), distinct from peer-reviewed Chen et al. (2026, *Frontiers in Neuroinformatics*, `10.3389/fninf.2026.1888743`, `PMC13661927`).
  5. **Alasade et al. (2026) `PMC13318060`** is confirmed real (*Cureus* `18(5):e109989`, `10.7759/cureus.109989`, `PMID: 42382867`).

---

## 3. Probability Calibration Architecture & Disjoint Fit-Role Design

Implemented in [`src/evaluation/calibration.py`](../src/evaluation/calibration.py) (`629` lines) and locked in [`configs/phase04_evaluation.yaml`](../configs/phase04_evaluation.yaml):

- **Why Raw Outputs Are NOT Probabilities:** `CNN-BiLSTM` is trained with `AsymmetricFocalHuberLoss` against a continuous preictal countdown target $y \in [0, 1]$ (`0.1 -> 1.0`). Its output $\hat{u} = \sigma(z)$ is an **uncalibrated continuous urgency score**, NOT a well-calibrated posterior probability $P(\text{preictal} \mid x)$.
- **Three Supported Calibrators (All Strictly Disjoint from `calibration` Threshold Selection & `outer_test`):**
  1. `raw_urgency` (`IdentityCalibrator`): Passthrough; sets `calibrated_probability_claim_valid = False` so uncalibrated scores are never misrepresented as probabilities.
  2. `temperature_scaling` (**Locked Primary Method**, `TemperatureScalingCalibrator`): Fits a single scalar temperature $T \in [0.05, 20.0]$ minimizing binary NLL on logits $z / T$ strictly on `inner_validation` (excluding SPH, `3,351` windows: `298` positive / `3,053` negative). Because $T > 0$, $\sigma(z / T)$ is **strictly order-preserving** (identical `ROC-AUC`, `AP`, `PR-AUC`, and quantile rank order) with minimal overfitting risk on few-seizure patients.
  3. `monotonic_platt` (`MonotonicPlattCalibrator`): Fits L2-regularized logistic regression $\sigma(a z + b)$ (`L-BFGS-B`, `l2_reg = 1e-6`) with mandatory guards: `min(n_pos, n_neg) >= 30`, strict monotonicity **`a > 0`** (otherwise fails closed to `ABSTAINED`), and `cal_range >= 0.05`.
- **Fit-Role Isolation (`AUD-25` Fixed):** Calibrators fit on `fit_role = "inner_validation"` (`3,351` windows), while `APT` / `LTT` select thresholds on `selection_role = "calibration"` (`6,401` total / `5,685` interictal windows). Overlap is verified to be **exact `0` windows** (`n_overlap_windows == 0`); any overlap raises `CalibrationScopeOverlapError`, and any `outer_test` row raises `OuterTestLeakageError`.

---

## 4. Standalone Adaptive Percentile Thresholding (`APT`)

Implemented in [`src/evaluation/apt.py`](../src/evaluation/apt.py) (`255` lines):

- **Definition:** Given calibrated development scores on `selection_role = "calibration"` interictal windows ($N_{\text{inter}} \ge 30$), `APT` selects the empirical $(100 - q_{\text{FA}})$-th percentile (`interictal_fa_pct = 3.0` $\implies$ 97th percentile):
  $$\tau_{\text{score}}^{\text{APT}} = \mathrm{Quantile}_{0.97}\bigl(\{\hat{p}_i : i \in \mathcal{D}_{\text{cal, interictal}}\}\bigr)$$
- **Strict Separation from `LTT` (`D5`):** `APT` is an **empirical operating-point heuristic** with NO finite-sample FWER guarantee under distribution shift or autocorrelation. It writes exclusively to `evaluation/apt/` and never shares a directory or code path with `LTT`.
- **Fail-Closed Edge Handling:** Constant scores, NaN/Inf, `< 30` interictal windows, or any `outer_test` row trigger explicit abstention (`status="ABSTAINED"`, `score_threshold = inf`) or hard `OuterTestLeakageError`.

---

## 5. Standalone Learn-Then-Test (`LTT`) with Fixed-Sequence Testing

Implemented in [`src/evaluation/ltt.py`](../src/evaluation/ltt.py) (`872` lines):

- **Strict Protocol Design (`AUD-26` Fixed):**
  1. **A-Priori Fixed Descending Grid:** Evaluates `grid_size = 201` uniform thresholds $\lambda_1 = 1.0 > \lambda_2 = 0.995 > \dots > \lambda_{201} = 0.0$ specified **before** looking at calibration scores (eliminating legacy `v17`'s invalid data-dependent order-statistic grid `pipeline_3e_v17:L960-961`).
  2. **Observation Unit (`contiguous_block`, `900 s`):** Aggregates contiguous interictal windows inside `calibration` into non-overlapping `15 min` (`900 s`) blocks broken at continuity gaps (`dt > 1.5 * step_s`) or segment boundaries. For `exact_binomial_tail`, each block loss is binary `L_b(lambda) = 1{max_{t in b} s_t >= lambda} in {0, 1}` (`block_loss_aggregation="any"`).
  3. **Valid Finite-Sample p-Values:** Supports `exact_binomial_tail` ($p_j = \mathbb{P}(\mathrm{Bin}(B, \alpha) \le k_j)$ — exact and uniformly tightest for binary block losses) and `hoeffding_bentkus` ($p_j^{\text{HB}} = \min\{\exp(-B h_1(\hat{R}_j \wedge \alpha, \alpha)),\, e\,\mathbb{P}(\mathrm{Bin}(B, \alpha) \le \lceil B \hat{R}_j \rceil)\}$ for bounded $[0, 1]$ losses).
  4. **Fixed-Sequence Testing (FST):** Tests $\lambda_1, \lambda_2, \dots$ strictly in descending order without multiplicity penalty; stops at the first candidate with $p_j > \delta$ and selects the lowest rejected (most sensitive) certified threshold.
  5. **Fail-Closed Abstention:** If **zero** candidates achieve $p_j \le \delta$ (including whenever $B < B_{\min}(\alpha,\delta)$), `LTT` fails closed with `status = "ABSTAINED"`, `guarantee_status = "LTT_ABSTAINED_NO_CERTIFIED_THRESHOLD"`, `selected_score_threshold = inf`, and **0 alarms** (default `allow_heuristic_fallback: false`).

---

## 6. Statistical Assumptions, Temporal Dependence & Closed-Form $B_{\min}(\alpha,\delta)$ Proof

Because overlapping scalp EEG windows (`10 s` / `5 s` step) exhibit severe positive serial dependence ($\hat{\rho}_1 \approx 0.903$), applying i.i.d. LTT bounds to raw windows invalidates finite-sample FWER control (`DERIVED` & `SYNTHETIC_TESTED`):

### Closed-Form Minimum Independent Units $B_{\min}(\alpha,\delta)$ (`DERIVED`, Verified by Python)

Even under **zero observed failures** ($k = 0, \hat{R} = 0$), rejecting $H_0: R(\lambda) > \alpha$ at level $\delta$ requires:
$$B_{\min}^{\text{Bin}}(\alpha,\delta) = B_{\min}^{\text{KL-HB}}(\alpha,\delta) = \left\lceil \frac{\ln \delta}{\ln(1 - \alpha)} \right\rceil, \qquad B_{\min}^{\text{Bentkus}}(\alpha,\delta) = \left\lceil \frac{\ln \delta - 1}{\ln(1 - \alpha)} \right\rceil$$

| $(\alpha, \delta)$ | $k=0$ Exact Binomial / KL-HB $B_{\min}$ | $k=0$ Bentkus-Only $B_{\min}$ | $k=0$ Additive Hoeffding $B_{\min}$ | $k=1$ Exact Binomial $B_{\min}$ | $k=1$ KL-HB $B_{\min}$ | $k=1$ Bentkus-Only $B_{\min}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`(0.03, 0.10)` (Locked)** | **`76`** | `109` | `1,280` | `129` | `162` | `169` |
| `(0.03, 0.05)` | `99` | `132` | `1,665` | `157` | `190` | `196` |
| `(0.05, 0.10)` | `45` | `65` | `461` | `77` | `96` | `101` |
| `(0.10, 0.10)` | `22` | `32` | `116` | `38` | `47` | `50` |

### Why Substituting AR(1) $n_{\text{eff}}$ Into Hoeffding–Bentkus Is Forbidden (`D5`)
In `src/evaluation/ltt.py`, AR(1) effective sample size $n_{\text{eff}} = N (1-\hat{\rho}_1)/(1+\hat{\rho}_1)$, lag-1 autocorrelation $\hat{\rho}_1$, and the Ljung–Box test ($Q$, $p$-value) are emitted **strictly as dependence diagnostics (`diagnostic_only_never_substituted_into_hb: true`)**. Plugging $\hat{n}_{\text{eff}}$ into HB does **not** restore finite-sample non-asymptotic coverage under non-stationary mixing EEG.

### Stage 4 Live Colab CPU Monte Carlo LTT Stress Suite (`2,000` Trials × `1,000` Samples, $\alpha=0.05, \delta=0.10$, `seed=42`)

| Data-Generating Regime | Mean $\hat{\rho}_1$ | `exact_binomial_tail` Empirical FWER | `hoeffding_bentkus` Empirical FWER | Abstention Rate | Statistical Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`iid_bernoulli`** | `+0.0003` | **`0.0045`** (`<= 0.10`) | **`0.0005`** (`<= 0.10`) | `0.0%` | **FWER controlled** under i.i.d. |
| **`ar1_positively_autocorrelated_markov`** | `+0.9088` | **`0.2195`** (`2.20x` violation!) | **`0.1800`** (`1.80x` violation!) | `0.0%` | **Violates $\delta=0.10$** under dependence |
| **`block_correlated`** | `+0.7956` | **`0.2690`** (`2.69x` violation!) | **`0.2240`** (`2.24x` violation!) | `0.0%` | **Violates $\delta=0.10$** under block dependence |
| **`overlapping_sliding_windows`** | `+0.9063` | **`0.1600`** (`1.60x` violation!) | **`0.1115`** (`1.12x` violation!) | `0.0%` | **Proves raw-window LTT is invalid** |
| **`small_calibration_sample_size`** | `-0.0626` | `0.0000` | `0.0000` | **`100.0%`** | Safe fail-closed abstention |
| **`no_valid_threshold_high_base_rate`** | `-0.0011` | `0.0000` | `0.0000` | **`100.0%`** | Safe fail-closed abstention |

---

## 7. Decoupled 3-Threshold Alarm Policy & Fixed-Denominator Warm-Up

Implemented in [`src/evaluation/alarm_policy.py`](../src/evaluation/alarm_policy.py) (`393` lines):

1. **Three Orthogonally Decoupled Thresholds (Fixes `AUD-22`):**
   - `score_threshold` ($\tau_{\text{score}}$): Selected exclusively by `APT` or `LTT` on `calibration` scores; binarizes each window $b_t = \mathbb{I}[\hat{s}_t \ge \tau_{\text{score}}]$.
   - `fp_thr_on = 0.50` ($\tau_{\text{FP,on}}$): Firing Power activation threshold (`>= 6/12` positive windows in the `60 s` sliding vote buffer).
   - `fp_thr_off = 0.25` ($\tau_{\text{FP,off}}$, strictly $0 < \tau_{\text{FP,off}} < \tau_{\text{FP,on}}$): Hysteresis deactivation threshold (`< 3/12` positive windows) preventing rapid chatter around the threshold.
2. **Fixed-Denominator Warm-Up (Fixes `AUD-22b`):** Computes $\mathrm{FP}_t = \frac{1}{W_{\text{FP}}} \sum_{j=\max(s_{\text{seg}},\, t - W_{\text{FP}} + 1)}^{t} b_j$ with constant denominator $W_{\text{FP}} = 12$ (`60 s / 5 s`), making 1-window post-gap false-alarm spikes (`1/1 = 1.0`) mathematically impossible.
3. **Explicit Gap Reset & Refractory Suppression:** Continuity breaks (`segment_id` change OR `dt > 1.5 * step_s = 7.5 s`) close any active episode (`deactivated_by_gap = True`) and reset Firing Power, state, and suppression. Upon normal hysteresis deactivation (`FP_t < 0.25`), the voter enters a `900.0 s` (`180`-step) refractory suppression period (`suppression_anchor = "post_deactivation"`, configurable to `"post_onset"`).

---

## 8. Fixed-SOP Episode-Onset Event Matching & Always-On Defeat

Implemented in [`src/evaluation/metrics.py`](../src/evaluation/metrics.py) (`934` lines):

- **Fixed-SOP Onset Matching Rule (Winterhalder 2003 / Maiwald 2004):** Every alarm episode $e$ is anchored strictly to its **alarm onset decision timestamp** $t_{\text{onset}}(e)$ (`window_end_decision_time` of the first active window):
  - **Valid True Positive (`TP`):** $t_{\text{onset}}(e) \in [t_{\text{sz}} - T_{\text{preictal}},\; t_{\text{sz}} - \mathrm{SPH}] = [t_{\text{sz}} - 1800\text{ s},\; t_{\text{sz}} - 60\text{ s}]$ (`SOP = 1740 s`).
  - **Late Alarm (`LATE_SPH`):** $t_{\text{onset}}(e) \in (t_{\text{sz}} - \mathrm{SPH},\; t_{\text{sz}})$; never counts as `TP` (causes `FN_LATE` if no valid earlier `TP` exists for that seizure) and is tracked separately from interictal `FA`s.
  - **False Alarm (`FA`):** Any episode whose onset falls outside every seizure's `[t_sz - 1800 s, t_sz)` window.
- **Defeating the Always-On Detector (`test_06`):** An alarm starting too early in interictal (`t_onset < t_sz - 1800 s`) that stays continuously active across the preictal boundary is flagged `dragged_across_preictal_boundary = True`, scored as **`1 FA` + `FN_MISS`** (`0 TP`), completely closing `pipeline_3e_v17`'s always-on loophole.

---

## 9. False Alarm Rate (`FAR/h`) Exposure & Alarm-Eligible Denominators

To prevent denominator manipulation and `1e-8` artifacts (`AUD-23`), [`src/evaluation/metrics.py`](../src/evaluation/metrics.py) reports **three** explicit exposure hours and **two** `FAR/h` metrics:
- `actual_monitored_hours` $= N_{\text{total}} \cdot \Delta t / 3600$ (excludes inter-file recording gaps!).
- `interictal_exposure_hours` $= N_{\text{interictal}} \cdot \Delta t / 3600$ $\implies$ primary **`far_per_h = fa_episodes / interictal_exposure_hours`** (exact `NaN` when exposure `== 0`, ZERO `+ 1e-8` hack!).
- `alarm_eligible_interictal_hours` $= N_{\text{interictal} \land \text{alarm}=0 \land \neg\text{suppressed}} \cdot \Delta t / 3600$ $\implies$ **`far_eligible_per_h = fa_episodes / alarm_eligible_interictal_hours`**, measuring false-alarm incidence strictly over interictal person-time actually eligible to trigger a new alarm (so long refractory periods cannot artificially hide a high hazard rate).

---

## 10. Event-Level Sensitivity, Multi-Fold Pooling & Uncovered-Event Policy

- **Event-Level Outcomes:** Each canonical seizure event in the held-out fold is scored once as `TP`, `FN_LATE`, or `FN_MISS` (`sensitivity = TP / n_events`).
- **Uncovered-Event Retention (`test_23`):** Events lacking preictal coverage (e.g., recording starts inside `SPH`) remain in `n_events` as `FN_MISS` with `has_eligible_preictal_coverage = False` and increment `events_without_eligible_coverage` — NEVER silently dropped to inflate sensitivity.
- **Pooled + Per-Fold Aggregation (`aggregate_fold_evaluations`, `test_13`):** Pools exact counts (`sum(TP) / sum(n_events)`, `sum(FA) / sum(interictal_exposure_hours)`, exposure-weighted pooled `TIW`, pooled `Snyder` $p$-values & `Clopper-Pearson 95% CI`) alongside per-fold mean/median/IQR/min/max summaries.

---

## 11. Warning Time at Decision Time & Late-SPH Accounting

- **Warning Time:** Defined strictly at the first valid `TP` episode onset: $\mathrm{WT}(s) = t_{\text{sz}} - t_{\text{onset}}(e_{\text{first valid}}) \in [\mathrm{SPH},\; \mathrm{SPH}+\mathrm{SOP}] = [60\text{ s},\; 1800\text{ s}]$. Because $t_{\text{onset}}$ is `window_end_decision_time` (never window start or center), warning time reflects the true remaining intervention lead time after the window finishes arriving.
- **Fold-0 Real Examples (`apt/event_ledger.csv`):** `chb01_evt_01` (`onset = 10206.0 s`, first valid alarm onset `8500.0 s`) $\to$ **`WT = 1706.0 s`** (`28.4 min`; plus a separate late SPH episode #3 at `10180.0 s` logged in `late_alarm_episode_ids = [3]`); `chb01_evt_02` (`onset = 12285.0 s`, first valid alarm onset `11743.0 s`) $\to$ **`WT = 542.0 s`** (`9.0 min`); median warning time **`1124.0 s`** (`18.7 min`).

---

## 12. Time-in-Warning (`TIW`) Interictal & Overall Accounting

- `tiw_interictal` $= \frac{1}{N_{\text{inter}}} \sum_{i \in \text{interictal}} \mathbb{I}[\text{alarm}_i = 1]$: Fraction of interictal monitoring spent in active alarm (essential because a model could reduce episode count `FA` by keeping each alarm active for hours!).
- `tiw_overall` $= \frac{1}{N_{\text{total}}} \sum_{i=1}^{N_{\text{total}}} \mathbb{I}[\text{alarm}_i = 1]$: Fraction of total evaluated monitoring spent in active alarm.
- On Fold-0 `outer_test` (`APT`): `tiw_interictal = 1.7492%` (`89 / 5,088` interictal windows) and `tiw_overall = 2.4285%` (`141 / 5,806` windows).

---

## 13. Chance-Level Significance (`Snyder 2008` Poisson & TIW) & Exact `95% CI`

Implemented in [`src/evaluation/metrics.py`](../src/evaluation/metrics.py):
- **Snyder (2008) Poisson Chance Predictor:** Under a stationary Poisson random alarm process with rate $\lambda = \mathrm{FAR/h}$ and prediction window $\mathrm{SOP}_h = 1740 / 3600 = 0.48333\text{ h}$, the per-seizure chance hit probability is $p_{\text{sz}}^{\text{Pois}} = 1 - \exp(-\mathrm{FAR/h} \cdot \mathrm{SOP}_h)$, and the exact one-sided significance is $p = \sum_{k=\mathrm{TP}}^{N} \binom{N}{k} (p_{\text{sz}})^k (1 - p_{\text{sz}})^{N-k}$.
- **TIW-Based Binomial Chance Comparator:** Sets $p_{\text{sz}}^{\text{TIW}} = \mathrm{TIW}_{\text{interictal}}$ and computes the corresponding exact upper-tail binomial $p$-value (detects models that achieve low `FA` count only via high `TIW`).
- **Exact Clopper–Pearson `95% CI` (1934):** Exact Beta-quantile confidence bounds on `TP / n_events`. On Fold-0 (`TP = 2 / 2`), the `95% CI` is **`[0.1581, 1.0000]`** — quantitatively exposing how wide single-fold uncertainty is when $n_{\text{events}} = 2$!

---

## 14. Stage 1 Synthetic Verification Suite & Regression Tests (`100 / 100` PASS)

- **Phase 04 Synthetic & Notebook Suite (`20` pytest functions covering `28` edge cases + `4` notebook tests):**
  - [`tests/test_phase04_evaluation_synthetic.py`](../tests/test_phase04_evaluation_synthetic.py) (`16` functions, `28` edge-case scenarios): zero seizures (`test_01`), zero FAs (`test_02`), hand-calculated single-TP (`test_03`), `FN_LATE` & `FN_MISS` (`test_04_05`), too-early onset / always-on drag defeat (`test_06`), non-merged discontiguous FAs (`test_07`), recording gap reset (`test_08`), incomplete/duplicate/out-of-order fail-closed validation (`test_09_10_11`), cross-EDF `A1` vs `A0` (`test_12`), multi-event cluster & pooled aggregation (`test_13`), refractory/hysteresis/fixed-denom warm-up (`test_14_15_16`), abstentions/constant scores/NaN-Inf rejection (`test_17..21`), zero interictal exposure (`NaN`, zero `1e-8`) & uncovered event retention (`test_22_23`), `OuterTestLeakageError` & `CalibrationScopeOverlapError` (`test_24_25`), LTT Monte Carlo stress sanity (`test_26`), `best_inner_val.pt` mid-upload crash fallback (`test_27`), layered DAG resume & non-overwriting `apt/` vs `ltt/` isolation (`test_28`).
  - [`tests/test_phase04_notebook.py`](../tests/test_phase04_notebook.py) (`4` functions): pre-import `git checkout` AST ordering & zero-secrets hygiene (`test_01`), single top config cell & env overrides (`test_02`), complete artifact tree + non-overwriting `apt/`/`ltt/` + durable sync (`test_03`), live `nbclient` cold/warm resume + fail-closed config conflict (`test_04`).
- **Full Repository Regression Verification (`lead-verifier`, Local Windows `.venv`):** **`100 / 100` pytest PASSED (`575.15 s`)** (`24` P01 + `25` P02/02.1 + `22` P03 + `9` P03.1 + `20` P04; `0` failed, `0` skipped; `1` benign Windows ProactorEventLoop zmq RuntimeWarning).
- **Static AST & Citation Hygiene (`lead-verifier`):** `eeg_ai_audit.py`: **`0` errors, `0` warnings** across `src/` (`42` files), `scripts/` (`16` files), `colab/` (`5` notebooks), and `tests/` (`16` files); `paper_citation_audit.py`: **`59` DOIs, `0` placeholders**; `0` secrets, emails, OS drive paths, or raw `file` URI strings.

---

## 15. Stages 2–6 Actual Fold-0 Drive Prediction Evaluation & Independent Recalculation

Executed on **Google Colab CPU (`--accelerator=none`, ZERO GPU burned)** at clean commit `e9aa55447ab4d26ea285cdbfe3577a98ba86ff81` (`worktree_dirty: false`) consuming live Google Drive 23-column Fold-0 predictions (`15,570` rows: `3,363` `inner_validation`, `6,401` `calibration`, `5,806` `outer_test`), and independently verified by `lead-verifier` in Stage 6:

### Stage 2: Forensics & Negative Leakage Suite (`PASS`)
- Verified SHA-256 hashes & 9-axis `ArtifactIdentityContract` of both live Drive bundles:
  - **Primary Pilot (`phase03_1_durable_verify_fold0_seed42`, `3` epochs):** `best_inner_val.pt` SHA-256 `283798d3...` (Epoch 2, `val_loss = 0.012163`), `predictions.npz` (`303,342 B`, SHA-256 `12ed79d0...`), `detected_sph_mode = "countdown"`.
  - **Secondary Reference Cross-Check (`phase03_cnn_bilstm_fold0_seed42`, `4` epochs):** `best_inner_val.pt` SHA-256 `9e587f42...`, `15,570` rows.
- **`6 / 6` Negative `outer_test` Leakage Tests:** Feeding `outer_test` (or even `calibration + 1 outer_test row`) to `IdentityCalibrator`, `MonotonicPlattCalibrator`, `TemperatureScalingCalibrator`, `APT`, or `LTT` aborted 100% fail-closed with `OuterTestLeakageError`.

### Stage 3: Development-Only Calibration Comparison (`inner_validation -> calibration`, `outer_test_accessed = False`)

| Calibration Method (Fit on `inner_val` `3,351` non-SPH rows) | Fitted Params | `inner_val` Fit (Brier / LL / ECE) | Held-Out `calibration` (`6,377` rows: Brier / LL / ECE) | Order Preserved? |
| :--- | :--- | :---: | :---: | :---: |
| `raw_urgency` (uncalibrated baseline) | `identity=True` | `0.10474` / `0.35044` / `0.15763` | `0.11110` / `0.34664` / `0.13176` | `True` |
| **`temperature_scaling` (Locked Primary)** | **`T = 0.53422`** | `0.09594` / `0.30569` / `0.08111` | **`0.11092` / `0.32178` / `0.08050`** | **`True`** |
| `monotonic_platt` (Secondary Diagnostic) | `a = 1.14696 > 0, b = -1.29730` | `0.07370` / `0.25438` / `0.01650` | `0.08889` / `0.27936` / `0.05773` | `True` |

> **Pre-Specification Discipline:** Even though `monotonic_platt` achieved lower held-out `calibration` Brier/ECE on Fold 0, `temperature_scaling` remained locked per `configs/phase04_evaluation.yaml` for Fold-0 `outer_test` evaluation (zero post-hoc switching); `monotonic_platt` is promoted as a structured Phase 05 ablation candidate.

### Stage 5: Locked Fold-0 `outer_test` Results (Reporting BOTH Pilots Transparently)

| Metric (`outer_test`: `5,806` windows, `n_events = 2`, `7.0667 h` interictal) | Primary 3-Epoch Pilot (`APT`) | Primary 3-Epoch Pilot (`LTT`) | Secondary 4-Epoch Cross-Check (`APT`) |
| :--- | :---: | :---: | :---: |
| **Checkpoint & Score Threshold** | `283798d3...`, `thr = 0.744709` | `283798d3...`, **`thr = inf` (`ABSTAINED`)** | `9e587f42...`, `thr = 0.699173` |
| **Event Sensitivity (`TP / n_events`)** | **`1.000` (`2 / 2`)** | `0.000` (`0 / 2`, `0` alarms) | **`0.500` (`1 / 2`)** |
| **Clopper–Pearson `95% CI`** | **`[0.1581, 1.0000]`** | `[0.0000, 0.8419]` | `[0.0126, 0.9874]` |
| **`FN_late` / `FN_miss`** | `0` / `0` | `0` / `2` | `0` / `1` |
| **False Alarm Episodes (`FA`)** | `2` | `0` | `2` |
| **`FAR/h` (Interictal Exposure `7.0667 h`)** | **`0.2830 / h`** | `0.0000 / h` | **`0.2830 / h`** |
| **`FAR_eligible/h`** (`6.6458 h` / `7.0667 h` / `6.6431 h`) | `0.3009 / h` | `0.0000 / h` | `0.3011 / h` |
| **Warning Time (`median` / individual)** | **`1124.0 s`** (`1706.0 s`, `542.0 s`) | `None` | `1671.0 s` (`1671.0 s`) |
| **`TIW_interictal` / `TIW_overall`** | `1.7492%` / `2.4285%` | `0.0000%` / `0.0000%` | `1.7885%` / `1.6879%` |
| **`Snyder (2008)` Poisson `p` (`p_sz = 0.1278`)** | **`0.01635` (`< 0.05`)** | `1.0000` | `0.23935` (`>= 0.05`) |
| **`Snyder` TIW Binomial `p`** | **`0.00031` (`< 0.05`)** | `1.0000` | `0.03545` (`< 0.05`) |
| **Window `ROC-AUC` / `AP` / `PR-AUC (trap)`** | `0.9058` / `0.4080` / `0.4072` | `0.9058` / `0.4080` / `0.4072` | `0.9084` / `0.4086` / `0.4079` |

- **Why `LTT` Abstained on Fold-0 (`VERIFIED`):** On `calibration`, `900 s` non-overlapping interictal aggregation yields **`n_risk_units = 33 < B_min(0.03, 0.10) = 76`** ($p_{\text{Bin}}(0; 33, 0.03) = 0.3660 > 0.10$, plus residual block autocorrelation $\hat{\rho}_1 = 0.8256$, Ljung–Box $Q = 69.82, p = 5.34 \times 10^{-12}$). By contrast, diagnostic `window_naive_iid` on `calibration` (`outer_test_accessed = False`) finds `thr = 0.755` (`50` accepted candidates) but is explicitly tagged **`LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE`** because overlapping windows show $\hat{\rho}_1 = 0.9030$ and Ljung–Box $Q = 39,883.5$ ($p = 0.0$).
- **Calibration-Split Overfitting Guard Insight:** On Fold-0's `calibration` diagnostic split (`evt_03`, `evt_04`), `APT` scored `0/2` (`ROC-AUC = 0.8204`, `FA = 3`, `FAR = 0.3799/h`), whereas on `outer_test` (`evt_01`, `evt_02`) it scored `2/2` (3-ep) and `1/2` (4-ep) — underscoring that single-fold 3–4 epoch pilots cannot support clinical generalization claims before Phase 05 full 5-fold multi-seed runs.

### Stage 6: Independent Numerical Recalculation (`lead-verifier`, ZERO `src.evaluation.*` Imports)

Recomputed all **66 scalar invariants** + complete `5,806`-window `alarm` & `firing_power` sequences directly from raw [`artifacts/phase04/fold0_pilot_eval/predictions_source/predictions.npz`](../artifacts/phase04/fold0_pilot_eval/predictions_source/predictions.npz) (`303,342 B`), `chb01_seizure_events.csv`, and `configs/phase04_evaluation.yaml` using pure NumPy/SciPy/scikit-learn (recorded in [`artifacts/phase04/independent_verification_receipt.json`](../artifacts/phase04/independent_verification_receipt.json)):

- **Scalar Parity (`66 / 66` Invariants):** **`max_abs_diff = 1.062e-13`** (worst key: `calibration.temperature`, nearly 4 orders of magnitude below `1e-9`!).
- **High-Precision Direct-$T$ (`xatol=1e-12`) Cross-Check:** `T = 0.534223494109` vs `0.534222879507` (`diff = 6.146e-7`), yielding **100% bit-exact downstream `alarm` & `firing_power` arrays (`apt_hi_alarm_exact = True`)**.
- **Sequence & CSV Ledger Parity:** `apt_alarm_exact = True`, `apt_fp_maxdiff = 0.000e+00`, `ltt_alarm_exact = True`, `ltt_fp_maxdiff = 0.000e+00`, `5 / 5` APT episodes & `2 / 2` event rows matched identically.

---

## 16. Live Colab CPU Execution, `colab/05_evaluate.ipynb` DAG Resume & Drive Sync

- **Clean Colab CPU Suite (`COLAB_CPU_EXECUTED`, `--accelerator=none`, ZERO GPU burned):** Ran [`scripts/run_phase04_colab_cpu_suite.py`](../scripts/run_phase04_colab_cpu_suite.py) end-to-end on Colab `Intel Xeon 2.20 GHz` (`2 vCPU`, `12.67 GiB` RAM, `Python 3.13.18`, `torch 2.14.1+cpu`, `worktree_dirty: false` at `e9aa55447ab4d26ea285cdbfe3577a98ba86ff81`) in **`418.35 s`** (`overall_status: "PASS"`, `20 / 20` Colab CPU pytest passed in `120.00 s`; full JSON receipt in [`artifacts/phase04/p04_colab_cpu_evaluation_and_stress_evidence.json`](../artifacts/phase04/p04_colab_cpu_evaluation_and_stress_evidence.json)).
- **Live `colab/05_evaluate.ipynb` Execution (`nbclient`):**
  - Pre-import pure-stdlib `git checkout` strictly precedes `sys.path.insert` and `import src`.
  - **Cold Run:** `execution_verdict = "PASS"`, `39.27 s` (`eval = 20.51 s`, `resumed_subartifacts = {calibration: False, apt: False, ltt: False}`, `28` manifest files, figures non-empty).
  - **Wiped-Local Warm Durable Resume:** `execution_verdict = "PASS"`, `37.06 s` (`eval = 18.25 s`, **`resumed_subartifacts = {calibration: True, apt: True, ltt: True}`**, `durable_mirror_parity_ok = True`).
- **Independent Live Google Drive v3 Audit (`lead-verifier`):** Confirmed **`32 / 32` evaluation files** live with MD5s under `gdrive://EEG_Research/experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/evaluation` (`6` root incl. `ltt_stress_suite.json` + sidecar, `2` `calibration/`, `10` `apt/`, `10` `ltt/`, `2` `comparison/`, `2` `figures/`).
- **Session Teardown:** `colab.exe --auth=oauth2 sessions` verified **`No active sessions found on server.`** (`0` active VMs).

---

## 17. Side-by-Side Comparison: `APT` vs `LTT` vs Legacy `pipeline_3e_v17`

| Evaluation Variant (Fold-0 `outer_test`, Primary 3-Epoch Model) | `n_events` | `TP` | Sensitivity (`95% CI`) | `FA` | `FAR/h` | Median Warn | `TIW_inter` | `Snyder Pois p` | Key Scientific Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 04 `APT` (Decoupled 3-Thr + Timeline A1)** | `2` | **`2`** | **`1.000`** (`[0.158, 1.000]`) | `2` | `0.2830/h` | `1124.0 s` | `1.749%` | **`0.0163`** | Operational empirical quantile; preserves cross-file `evt_02`; decoupled `FP_on=0.50/off=0.25`. |
| **Phase 04 `LTT` (`contiguous_block 900 s`, $\alpha=0.03, \delta=0.10$)** | `2` | `0` | `0.000` (`[0.000, 0.842]`) | `0` | `0.0000/h` | `None` | `0.000%` | `1.0000` | **Scientifically honest abstention** (`n_units=33 < B_min=76`, $\hat{\rho}_1=0.826$); refuses false guarantee! |
| **Legacy `pipeline_3e_v17` (Coupled `0.745/0.685` + Per-File Loop)** | **`3`** *(bug!)* | `1` | `0.333` | `2` | `0.2830/h` | `1691.0 s` | *not computed* | *not computed* | `AUD-27` splits cross-file `evt_02` into 2 pseudo-events (`2->3`); `AUD-22` coupling suppresses valid `evt_02` alarm (`-66.7%` sensitivity loss at identical `FA = 2`). |

---

## 18. Explicit Limitations & Epistemic Boundaries

1. **Single-Fold Engineering Pilots Only (`n_events = 2`):** Fold-0 primary (`2/2`, 3 epochs) and secondary (`1/2`, 4 epochs) outputs validate the Phase 04 evaluation pipeline and reproduce real `v17` failure modes, **NOT** full 5-fold `chb01` clinical efficacy (deferred to Phase 05).
2. **Short-Horizon `LTT` Feasibility on `CHB-MIT`:** A single `chb01` calibration fold contains `~7.90 h` of interictal EEG (`33` `15-min` blocks), strictly below $B_{\min}(0.03, 0.10) = 76$ (`>= 19 h` of truly independent `15-min` blocks) and still serially correlated ($\hat{\rho}_1 = 0.826$). Formal finite-sample LTT certification requires multi-day continuous recordings (e.g., long-term iEEG / ambulatory monitoring) or looser $(\alpha, \delta)$ with verified block independence — never fake window-level i.i.d. claims.
3. **Offline Non-Causal Preprocessing Provenance:** Fold-0 predictions originate from Branch A (`OFFLINE_NON_CAUSAL_REFERENCE`, `6.60 s` MNE zero-phase look-ahead). Zero-lookahead causal `256 Hz` evaluation executes in Branch B (Phase 06).
4. **Retrospective Research Only:** Not a certified medical device, clinical alarm, or diagnostic system.

---

## 19. Handoff Contract to Phase 05

Phase 04 provides a locked, tested, Colab-CPU-verified evaluation layer ready to plug directly into Phase 05's 4-model Branch A multi-fold benchmark (`CNN-BiLSTM`, `Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`) + `A0` reference & bug-fix ablations:
- **CLI Entrypoint:** `python scripts/run_evaluation.py --config configs/phase04_evaluation.yaml --predictions-dir <fold_pred_dir> --output-dir <fold_eval_dir> --durable-sync-dir <drive_eval_dir>`
- **Notebook Entrypoint:** [`colab/05_evaluate.ipynb`](../colab/05_evaluate.ipynb) (CPU-only, durable DAG resume, zero GPU cost).
- **Phase 05 Controlled Ablations Unlocked by Phase 04 Findings:** (a) `temperature_scaling` vs `monotonic_platt` across all 5 folds; (b) `APT` operating sweep across `interictal_fa_pct` + pooled 5-fold `LTT` feasibility diagnostics; (c) `D3` SPH policy (`exclude` / `plateau` / `countdown`) and `D4` `post_ictal_s = 300 s`.

---

## 20. Hướng Dẫn Chuyên Sâu Bằng Tiếng Việt Cho Người Dùng (19 Khái Niệm Cốt Lõi — Cấu Trúc 9 Mục)

Phần này giúp bạn làm chủ toàn bộ toán học, thống kê và thiết kế phần mềm của Phase 04 theo đúng cấu trúc **9 mục chuẩn** (`WHAT / WHY / OLD CODE / PROBLEM / NEW CODE / EXAMPLE / VALIDATION / IMPACT / LIMITATION`) cho **đầy đủ 19 khái niệm**.

### 20.1. Urgency Score vs Calibrated Probability (`Điểm khẩn cấp` vs `Xác suất hiệu chuẩn`)
- **WHAT:** `Urgency score` là đầu ra thô $\hat{u} \in [0, 1]$ của mạng hồi quy đếm ngược tiền cơn (`AsymmetricFocalHuberLoss`), còn `Calibrated probability` $\hat{p} \approx P(Y=1 \mid x)$ là xác suất có ý nghĩa tần suất thực.
- **WHY:** Ngưỡng lâm sàng và kiểm định rủi ro cần con số phản ánh đúng xác suất xảy ra trạng thái tiền cơn, không phải điểm hồi quy bị méo thang đo.
- **OLD CODE:** `pipeline_3e_v17:L1200-1208` coi `pred_val` như xác suất hoặc áp Platt trực tiếp trên cùng tập `calib`.
- **PROBLEM:** Mô hình huấn luyện với hàm mất mát bất đối xứng (`Focal-Huber`) tạo điểm bị lệch (`ECE = 0.158` trên `inner_val`), nên ngưỡng cố định `0.5` không mang nghĩa xác suất `50%`.
- **NEW CODE:** [`src/evaluation/calibration.py`](../src/evaluation/calibration.py) tách rõ `IdentityCalibrator` (`calibrated_probability_claim_valid = False`) với các bộ hiệu chuẩn tham số đã khớp trên `inner_validation`.
- **EXAMPLE:** Trên Fold 0, `raw_urgency` có `ECE = 0.1318` trên `calibration`; sau `Temperature Scaling` (`T = 0.5342`), `ECE` giảm xuống `0.0805` mà thứ tự xếp hạng giữ nguyên 100%.
- **VALIDATION:** Stage 3 Colab CPU (`p04_colab_cpu_evaluation_and_stress_evidence.json`) + `test_phase04_evaluation_synthetic.py`.
- **IMPACT:** Loại bỏ ngộ nhận rằng đầu ra sigmoid từ hàm loss tùy biến là xác suất thật.
- **LIMITATION:** Hiệu chuẩn tốt trên `inner_validation` vẫn chịu dịch chuyển phân phối (`distribution shift`) giữa các cơn co giật khác nhau của cùng bệnh nhân.

### 20.2. Monotonic Platt Scaling (`Hiệu chuẩn Platt đơn điệu`)
- **WHAT:** Mô hình hồi quy logistic 2 tham số trong không gian logit: $\hat{p} = \sigma(a z + b)$ với điều kiện ràng buộc nghiêm ngặt độ dốc $a > 0$.
- **WHY:** Cho phép đồng thời chỉnh độ sắc nét ($a$) và độ dịch nền ($b$) để bù tỷ lệ mất cân bằng lớp (`base-rate shift`).
- **OLD CODE:** `pipeline_3e_v17:L910-936` gọi `LogisticRegression(solver="lbfgs")` không kiểm tra dấu hệ số $a$.
- **PROBLEM:** Trên fold ít cơn hoặc nhiễu, hồi quy không ràng buộc có thể cho $a \le 0$, đảo ngược hoàn toàn thứ tự cảnh báo (`AUD-24`).
- **NEW CODE:** `MonotonicPlattCalibrator` trong [`src/evaluation/calibration.py`](../src/evaluation/calibration.py) kiểm tra `min_class_n >= 30`, `a > 0`, `cal_range >= 0.05`, nếu vi phạm thì `ABSTAINED`.
- **EXAMPLE:** Trên Fold 0 (`inner_val` `3,351` cửa sổ), Platt khớp được `a = 1.1470 > 0, b = -1.2973`, giảm `Brier` trên `calibration` từ `0.1111` xuống `0.0889` và `ECE` xuống `0.0577`.
- **VALIDATION:** `test_17..21` (ép `a <= 0` phải từ chối) + Stage 3 Colab CPU.
- **IMPACT:** Đảm bảo không bao giờ làm đảo ngược xếp hạng nguy hiểm của mô hình EEG.
- **LIMITATION:** Có 2 bậc tự do nên dễ quá khớp hơn `Temperature Scaling` khi số cơn tiền cơn trên tập `inner_validation` rất nhỏ.

### 20.3. Temperature Scaling (`Co giãn nhiệt độ`)
- **WHAT:** Phép hiệu chuẩn 1 tham số duy nhất $\hat{p} = \sigma(z / T)$ với $T \in [0.05, 20.0]$ tối thiểu hóa hàm mất mát log-loss nhị phân trên `inner_validation`.
- **WHY:** Với chỉ 1 tham số dương $T > 0$, phương pháp ít quá khớp nhất và **bảo toàn tuyệt đối** mọi đường cong xếp hạng (`ROC-AUC`, `AP`, `PR-AUC`).
- **OLD CODE:** `pipeline_3e_v17` không có `Temperature Scaling`, chỉ có Platt không ràng buộc.
- **PROBLEM:** Thiếu lựa chọn hiệu chuẩn 1 tham số ổn định cho bài toán ít cơn (`<= 7` cơn/bệnh nhân).
- **NEW CODE:** `TemperatureScalingCalibrator` (mặc định khóa trong `configs/phase04_evaluation.yaml`) tối ưu NLL theo $\ln T$ trên `inner_validation` không gồm `SPH`.
- **EXAMPLE:** Trên Fold 0, $T = 0.53422 < 1$ kéo giãn dải điểm từ `[0.001, 0.796]` lên `[0.000004, 0.927]`, giảm `ECE` từ `0.1318` xuống `0.0805`.
- **VALIDATION:** Stage 6 độc lập tính lại $T$ sai khác chỉ `1.062e-13` (log-$T$) và `6.146e-7` (direct-$T$), chuỗi cảnh báo khớp từng bit `100%`.
- **IMPACT:** Cung cấp chuẩn hiệu chuẩn bảo thủ, không làm sai lệch thứ hạng dự đoán.
- **LIMITATION:** Không có tham số dịch nền $b$ nên không tự điều chỉnh được độ lệch tỷ lệ lớp lớn bằng Platt (sẽ khảo sát đối chứng trong Phase 05).

### 20.4. Adaptive Percentile Thresholding (`APT` — Chọn ngưỡng phân vị thích nghi)
- **WHAT:** Chọn ngưỡng điểm $\tau_{\text{score}}$ bằng phân vị thứ $(100 - q_{\text{FA}})$ (mặc định phân vị `97%`) trên các cửa sổ **ngoài cơn (`interictal`)** của tập `calibration`.
- **WHY:** Cung cấp một điểm vận hành thực dụng, ổn định và không phụ thuộc thang điểm tuyệt đối của từng bệnh nhân hay kiến trúc mạng.
- **OLD CODE:** `pipeline_3e_v17:L982-995` gộp chung chế độ `relative` với `thr_off` và đưa chung vào một nhánh hàm với `LTT`.
- **PROBLEM:** Trộn lẫn khái niệm heuristic phân vị với kiểm soát rủi ro có bảo chứng, đồng thời dùng sai `thr_on` làm cả ngưỡng `Firing Power`.
- **NEW CODE:** [`src/evaluation/apt.py`](../src/evaluation/apt.py) tách thành bộ chọn độc lập, ghi riêng vào thư mục `apt/`, chỉ đọc vai trò `calibration`.
- **EXAMPLE:** Trên Fold 0 (`5,685` cửa sổ `interictal` tập `calibration`), phân vị `97%` cho $\tau_{\text{score}} = 0.744709$, đạt `TP = 2/2`, `FA = 2` (`FAR = 0.283/h`) trên `outer_test`.
- **VALIDATION:** Stage 5 Colab CPU + Stage 6 tính lại `np.percentile(..., 97.0)` khớp `0.000e+00`.
- **IMPACT:** Là phương pháp vận hành chính có thể chạy tin cậy trên mọi fold ngắn của `CHB-MIT`.
- **LIMITATION:** Là heuristic thực nghiệm — **không** có bảo chứng toán học về tỷ lệ lỗi hữu hạn mẫu (`FWER`) khi phân phối ngoài cơn trôi theo giấc ngủ/ngày đêm.

### 20.5. Learn-Then-Test (`LTT` — Học rồi Kiểm định)
- **WHAT:** Khung kiểm định giả thuyết thống kê (Angelopoulos et al., 2025) tìm tập ngưỡng $\hat{\Lambda} \subseteq \Lambda$ sao cho rủi ro kỳ vọng $R(\lambda) \le \alpha$ với xác suất ít nhất $1 - \delta$.
- **WHY:** Đưa ra **chứng chỉ thống kê mẫu hữu hạn** (hoặc **từ chối rõ ràng / abstain**) thay vì hứa hẹn mù quáng về tỷ lệ báo động giả.
- **OLD CODE:** `pipeline_3e_v17:L954-973` lấy lưới ứng viên từ chính `np.unique(inter_scores)` và áp công thức i.i.d. lên hàng nghìn cửa sổ trượt chồng lấp.
- **PROBLEM:** Vi phạm đồng thời 2 tiên đề nền tảng của LTT (lưới phải cố định trước khi xem dữ liệu, và đơn vị mẫu phải độc lập i.i.d.), làm sai lệch mức bảo vệ $\delta$.
- **NEW CODE:** [`src/evaluation/ltt.py`](../src/evaluation/ltt.py) dùng lưới đều cố định trước (`201` điểm), gom khối liên tục `900 s`, kiểm tra phụ thuộc chuỗi và mặc định **fail-closed `ABSTAINED -> inf`** khi không đủ mẫu.
- **EXAMPLE:** Trên Fold 0, `calibration` chỉ có `33` khối `900 s` `< B_min(0.03, 0.10) = 76`, nên `LTT` từ chối phát cảnh báo (`thr = inf`, `0` cảnh báo) kèm mã `LTT_ABSTAINED_NO_CERTIFIED_THRESHOLD`.
- **VALIDATION:** Stage 4 (`2,000` phép thử Monte Carlo) + Stage 5 Colab CPU + Stage 6 độc lập.
- **IMPACT:** Bảo vệ tính trung thực khoa học: không bao giờ gắn mác "có bảo chứng LTT" khi dữ liệu EEG chưa đủ điều kiện toán học.
- **LIMITATION:** Đòi hỏi chuỗi dữ liệu ngoài cơn đủ dài (ít nhất `76` khối độc lập tại $\alpha=0.03, \delta=0.10$, tức `>= 19 giờ` độc lập hoàn toàn), vượt quá dung lượng 1 fold đơn lẻ của `chb01`.

### 20.6. Hoeffding–Bentkus (`Bất đẳng thức p-value HB`)
- **WHAT:** Công thức tính $p$-value siêu chuẩn (`super-uniform`) hữu hạn mẫu cho tổn thất bị chặn trong $[0, 1]$: $p^{\text{HB}} = \min\{\exp(-B h_1(\hat{R} \wedge \alpha, \alpha)),\, e\,\mathbb{P}(\mathrm{Bin}(B,\alpha) \le \lceil B \hat{R} \rceil)\}$.
- **WHY:** Đảm bảo $\mathbb{P}_{H_0}(p^{\text{HB}} \le \delta) \le \delta$ với mọi kích thước mẫu $B$ mà không cần xấp xỉ tiệm cận Gauss (Central Limit Theorem).
- **OLD CODE:** `pipeline_3e_v17:L939-951` có viết hàm `hb_pvalue` nhưng cấp sai $n$ (số cửa sổ trượt phụ thuộc) và không phân biệt tổn thất nhị phân vs liên tục.
- **PROBLEM:** Khi dữ liệu có tương quan dương mạnh, phân phối thực tế có phương sai lớn hơn nhị thức i.i.d. rất nhiều nên `hb_pvalue` cho $p$-value quá lạc quan.
- **NEW CODE:** [`src/evaluation/ltt.py`](../src/evaluation/ltt.py) tách rõ `exact_binomial_tail` (chặt tối ưu cho tổn thất khối nhị phân $\{0,1\}$) và `hoeffding_bentkus` (cho tổn thất khối liên tục $[0,1]$).
- **EXAMPLE:** Ở $k = 1$ lỗi ($\alpha=0.03, \delta=0.10$), `exact_binomial_tail` chỉ cần `129` khối độc lập trong khi `KL-HB` cần `162` và `Bentkus` thuần cần `169`; ở $k=0$, `exact` và `KL-HB` đều cần đúng `76` khối.
- **VALIDATION:** Bảng chứng minh số học trong `p04_02_literature_and_statistical_protocol.json` + Stage 4 stress suite.
- **IMPACT:** Làm rõ giới hạn thông tin thực tế của chứng chỉ LTT cho người thiết kế thử nghiệm.
- **LIMITATION:** Cả `exact_binomial_tail` lẫn `hoeffding_bentkus` đều **vỡ bảo chứng** nếu các đơn vị mẫu tương quan dương mạnh (Stage 4 chứng minh FWER tăng lên `18%–27%`).

### 20.7. Fixed-Sequence Testing (`FST` — Kiểm định theo chuỗi cố định)
- **WHAT:** Thuật toán kiểm định đa giả thuyết đi tuần tự từ ngưỡng bảo thủ nhất ($\lambda_1 = 1.0$) xuống nhạy hơn ($\lambda_2, \lambda_3, \dots$) và **dừng ngay lập tức** ở ứng viên đầu tiên có $p_j > \delta$.
- **WHY:** Kiểm soát tỷ lệ sai lầm toàn họ (`FWER <= delta`) **mà không bị phạt chia $\delta / M$ kiểu Bonferroni**, giúp giữ sức mạnh thống kê dù lưới có `201` ngưỡng.
- **OLD CODE:** `pipeline_3e_v17:L960-972` chạy vòng lặp FST nhưng thứ tự ứng viên lại sinh từ chính mẫu `inter_scores` (`sorted_desc`).
- **PROBLEM:** Khi danh sách giả thuyết phụ thuộc vào chính dữ liệu hiệu chuẩn, thứ tự không còn cố định trước (`a priori`) và phá vỡ định lý FST.
- **NEW CODE:** [`src/evaluation/ltt.py`](../src/evaluation/ltt.py) cố định lưới giảm dần `[1.0, 0.995, ..., 0.0]` trước khi chạm dữ liệu và dừng chặt tại bước thất bại đầu tiên.
- **EXAMPLE:** Trên Fold 0 (`contiguous_block`, `33` khối), ngay ở $\lambda_1 = 1.0$ có $k=0$ nhưng $p_1 = 0.97^{33} = 0.3660 > 0.10$, nên FST dừng ở `n_tested = 1, n_accepted = 0` và `ABSTAINED`.
- **VALIDATION:** `test_17..21` + Stage 4 Monte Carlo (`iid_bernoulli`: `FWER = 0.0045 <= 0.10`).
- **IMPACT:** Loại bỏ sai sót kiểm định hậu nghiệm (`post-selection inference`).
- **LIMITATION:** Nếu một ứng viên đầu chuỗi bị nhiễu nhẹ làm $p_j > \delta$, toàn bộ các ngưỡng nhỏ hơn phía sau sẽ bị chặn không được kiểm định.

### 20.8. Statistical Risk (`Rủi ro thống kê R(lambda)`)
- **WHAT:** Kỳ vọng hàm tổn thất $R(\lambda) = \mathbb{E}[L(X; \lambda)] \in [0, 1]$ tại ngưỡng $\lambda$ (trong Phase 04 là xác suất một khối `interictal` 15 phút bị vượt ngưỡng điểm $\lambda$).
- **WHY:** Mọi chứng chỉ thống kê phải định nghĩa rõ đại lượng ngẫu nhiên đang kiểm soát (rủi ro vượt ngưỡng khối $\neq$ trực tiếp `FAR/h` sau voter).
- **OLD CODE:** `pipeline_3e_v17` đồng nhất mơ hồ rủi ro vượt ngưỡng từng cửa sổ (`alpha = 0.03`) với tỷ lệ báo động giả lâm sàng `FAR/h`.
- **PROBLEM:** Tỷ lệ cửa sổ vượt ngưỡng `3%` không tự động tương đương `0.03 FA/h` vì còn đi qua bộ lọc `Firing Power`, `Hysteresis` và `Suppression`.
- **NEW CODE:** [`src/evaluation/ltt.py`](../src/evaluation/ltt.py) định nghĩa tường minh đơn vị rủi ro (`block_loss_aggregation = "any"` hoặc `"mean"` trên khối `900 s`) và phân tách hoàn toàn với `FAR/h` lâm sàng ở đầu ra voter.
- **EXAMPLE:** Với `contiguous_block = 900 s`, $R(\lambda) \le 0.03$ có nghĩa là xác suất một khối ngoài cơn 15 phút có bất kỳ cửa sổ nào vượt $\lambda$ không quá `3%`.
- **VALIDATION:** `ltt_result.json` ghi rõ `observation_unit`, `block_loss_aggregation`, `selected_empirical_risk`.
- **IMPACT:** Ngăn ngừa việc diễn giải sai chứng chỉ ở tầng điểm số thành chứng chỉ ở tầng báo động lâm sàng.
- **LIMITATION:** Kiểm soát rủi ro ở mức khối điểm số là điều kiện đủ bảo thủ hơn (tighter) so với kiểm soát trực tiếp rủi ro sau voter, nên dễ `ABSTAINED` trên tập ngắn.

### 20.9. Multiple Testing (`Kiểm định đa giả thuyết`)
- **WHAT:** Hiện tượng xác suất xuất hiện ít nhất một kết quả dương tính giả tăng vọt khi ta thử hàng chục/hàng trăm ngưỡng $\lambda_1, \dots, \lambda_M$ trên cùng tập dữ liệu.
- **WHY:** Nếu chỉ yêu cầu $p(\lambda_j) \le 0.10$ độc lập cho từng ngưỡng trong `201` ngưỡng mà không chỉnh đa kiểm định, xác suất chọn nhầm ngưỡng lỗi (`FWER`) có thể tiến gần `100%`.
- **OLD CODE:** `pipeline_3e_v17` dùng FST nhưng trên lưới sinh từ dữ liệu, làm rò rỉ thông tin chọn mẫu vào bước kiểm định.
- **PROBLEM:** Làm tăng tỷ lệ chứng nhận giả trên dữ liệu hữu hạn.
- **NEW CODE:** Kết hợp lưới cố định trước + `Fixed-Sequence Testing` trong `src/evaluation/ltt.py` để giữ $\mathrm{FWER} \le \delta$ không cần chia nhỏ $\delta$.
- **EXAMPLE:** Trên `2,000` kịch bản `iid_bernoulli` với `101` ứng viên, FST giữ thực nghiệm `FWER = 0.0045` (`exact_binomial`) và `0.0005` (`hoeffding_bentkus`), thấp hơn rất xa mức trần $\delta = 0.10$.
- **VALIDATION:** Stage 4 Colab CPU Monte Carlo stress suite (`p04_colab_cpu_evaluation_and_stress_evidence.json`).
- **IMPACT:** Kiểm soát chặt sai lầm loại I toàn cục khi quét lưới ngưỡng rộng.
- **LIMITATION:** Bảo vệ FWER chỉ có hiệu lực khi bản thân $p$-value từng bước là siêu chuẩn dưới đúng cấu trúc phụ thuộc của dữ liệu.

### 20.10. Temporal Dependence (`Phụ thuộc chuỗi thời gian`)
- **WHAT:** Các cửa sổ EEG liên tiếp (`10 s`, bước trượt `5 s`, chồng lấp `50%`) và các trạng thái sinh lý não (ngủ sâu/thức/nhiễu điện cơ kéo dài) tạo ra tương quan dương mạnh giữa các mẫu kề nhau ($\hat{\rho}_1 \gg 0$).
- **WHY:** Làm giảm mạnh lượng thông tin độc lập thực tế và làm phình phương sai của rủi ro thực nghiệm $\hat{R}(\lambda)$.
- **OLD CODE:** `pipeline_3e_v17:L956` đặt `n = len(inter_scores)` coi mọi cửa sổ trượt là độc lập i.i.d.; một số cách sửa ngây thơ đề xuất thay $n$ bằng công thức $n_{\text{eff}}$ AR(1) vào Hoeffding–Bentkus.
- **PROBLEM:** Stage 4 chứng minh `overlapping_sliding_windows` ($\bar{\rho}_1 = 0.906$) làm FWER vọt lên **`16.0%`**, `ar1_markov` lên **`22.0%`**, và `block_correlated` lên **`26.9%`** (vượt xa $\delta = 10\%$); còn thay $n_{\text{eff}}$ vào HB không có định lý mẫu hữu hạn.
- **NEW CODE:** Gom khối `900 s` không chồng lấp + tự động chạy chẩn đoán $\hat{\rho}_1$, kiểm định Ljung–Box ($Q, p$), và gắn cờ `LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE` nếu tương quan còn cao (`rho1 > 0.10` hoặc `Ljung-Box p < 0.05`).
- **EXAMPLE:** Trên Fold 0, `window_naive_iid` có $\hat{\rho}_1 = 0.9030$, Ljung–Box $Q = 39,883.5$ ($p = 0.0$); ngay cả sau khi gom khối `900 s`, `33` khối vẫn còn $\hat{\rho}_1 = 0.8256$ ($p = 5.34 \times 10^{-12}$)!
- **VALIDATION:** Stage 4 stress suite + Stage 5 chẩn đoán `contiguous_block` vs `window_naive_iid`.
- **IMPACT:** Loại bỏ hoàn toàn ảo giác "có `5,685` mẫu độc lập" trên chuỗi EEG chỉ dài `7.9` giờ.
- **LIMITATION:** Khối `900 s` vẫn chưa đủ dài để xóa sạch tương quan chu kỳ ngủ (`~90 phút`); đây là thách thức bản chất của EEG ngắn ngày.

### 20.11. Score Threshold vs Firing Power Threshold (`Ngưỡng điểm` vs `Ngưỡng công suất kích hoạt`)
- **WHAT:** Hai ngưỡng thuộc hai không gian vật lý khác nhau: $\tau_{\text{score}} \in [0,1]$ nhị phân hóa **từng cửa sổ đơn lẻ** ($b_t = \mathbb{I}[\hat{s}_t \ge \tau_{\text{score}}]$), còn $\tau_{\text{FP,on}} \in (0,1]$ yêu cầu **tỷ lệ cửa sổ dương trong cửa sổ trượt 60 giây** (Teixeira 2012/2014).
- **WHY:** Tách rõ "mức độ nghi ngờ từng cửa sổ" khỏi "độ bền vững theo thời gian để phát chuông báo động".
- **OLD CODE:** `pipeline_3e_v17:L777, L812` dùng chung **một biến `thr_on`** cho cả `scores >= thr_on` và `fp[i] >= thr_on` (`AUD-22`).
- **PROBLEM:** Khi `thr_on = 0.745`, bộ lọc đòi tới `74.5%` (`9/12`) cửa sổ dương thay vì `50%` (`6/12`), làm bóp nghẹt độ nhạy mỗi khi bộ hiệu chuẩn đẩy dải điểm lên cao.
- **NEW CODE:** [`src/evaluation/alarm_policy.py`](../src/evaluation/alarm_policy.py) khóa độc lập `score_threshold` (do `APT`/`LTT` chọn) và `fp_thr_on = 0.50` (`6/12` bước) với mẫu số cố định `fp_steps = 12` (sửa luôn `AUD-22b`).
- **EXAMPLE:** Trên Fold 0, cùng mức `score_threshold = 0.7447` và cùng `2 FA`, tách ngưỡng giúp bắt trúng cả `chb01_evt_02` (`TP = 2/2 = 100%`), trong khi `v17` ghép ngưỡng bỏ lỡ (`TP = 1/3 = 33.3%`).
- **VALIDATION:** `test_14_15_16` + bảng đối chứng `comparison_report.json` + Stage 6 khớp bit-exact.
- **IMPACT:** Làm cho hành vi bộ lọc báo động bất biến và dễ diễn giải về mặt kỹ thuật tín hiệu.
- **LIMITATION:** Cặp `(fp_window_s=60s, fp_thr_on=0.50)` đang cố định theo chuẩn y văn; tối ưu hóa sâu hơn cần thực hiện trên tập phát triển nhiều fold ở Phase 05.

### 20.12. Hysteresis (`Độ trễ tắt chuông — Dual Threshold`)
- **WHAT:** Dùng ngưỡng tắt $\tau_{\text{FP,off}} = 0.25$ nhỏ hơn hẳn ngưỡng bật $\tau_{\text{FP,on}} = 0.50$: khi chuông đã bật (`state = 1`), nó giữ nguyên trạng thái bật cho đến khi `FP` tụt xuống dưới `0.25` (`< 3/12` cửa sổ).
- **WHY:** Chống hiện tượng nhấp nháy (`chattering`) khi tín hiệu dao động quanh `0.50`, tránh xé lẻ 1 đợt nhiễu ngắn thành 5–6 lần báo động giả liên tiếp.
- **OLD CODE:** `pipeline_3e_v17:L991` tính `thr_off` bằng phân vị điểm số (`pct_on - 2%`), làm khe trễ `thr_on - thr_off` có thể chỉ còn `0.06` (`0.745` vs `0.685`).
- **PROBLEM:** Khe trễ trong không gian `FP` bị co méo ngẫu nhiên theo hình dạng phân phối điểm số.
- **NEW CODE:** Khóa rõ `0 < fp_thr_off (0.25) < fp_thr_on (0.50)` hoàn toàn trong không gian `Firing Power` `[0, 1]`.
- **EXAMPLE:** Đợt báo động `TP` #2 của `chb01_evt_01` bật tại `8500.0 s` (`FP >= 0.50`) và duy trì ổn định `120 s` (`24` cửa sổ) cho tới khi `FP < 0.25` tại `8615.0 s`, không bị cắt vụn.
- **VALIDATION:** `test_14_15_16_refractory_hysteresis_and_warmup` + Stage 6 sequence parity (`0.000e+00`).
- **IMPACT:** Ổn định số đợt cảnh báo và thời lượng mỗi đợt cảnh báo.
- **LIMITATION:** Đặt `fp_thr_off` quá thấp sẽ kéo dài `TIW` không cần thiết sau khi nhiễu đã đi qua.

### 20.13. Suppression (`Khóa trơ sau báo động / Refractory Period`)
- **WHAT:** Sau khi một đợt cảnh báo kết thúc (`deactivation`), bộ lọc khóa không cho bật đợt mới trong `suppression_s = 900.0 s` (`15 phút` = `180` bước), trừ khi gặp đứt quãng file/khoảng trống thời gian (`dt > 7.5 s`) làm reset toàn trạng thái.
- **WHY:** Giảm mệt mỏi báo động (`alarm fatigue`) cho bệnh nhân và tránh đếm trùng cùng một cụm hoạt động bất thường kéo dài.
- **OLD CODE:** `pipeline_3e_v17:L817` có `suppression_steps` nhưng không trừ thời gian bị khóa khi tính `FAR_eligible/h`, khiến thời gian khóa dài có thể che giấu tỷ lệ lỗi thực.
- **PROBLEM:** Nếu chỉ báo cáo `FAR/h` tổng mà không báo cáo `alarm_eligible_interictal_hours`, người đánh giá không biết bao nhiêu phần trăm thời gian hệ thống đang "bị tắt tiếng".
- **NEW CODE:** [`src/evaluation/alarm_policy.py`](../src/evaluation/alarm_policy.py) xuất mảng nhị phân `suppressed` ở từng bước thời gian (hỗ trợ cả `post_deactivation` và `post_onset`), để `metrics.py` tính song song `FAR/h` và `FAR_eligible/h`.
- **EXAMPLE:** Trên Fold 0 (`APT`), 2 đợt `FA` gây tổng thời gian khóa làm `interictal_exposure_hours = 7.0667 h` giảm còn `alarm_eligible_interictal_hours = 6.6458 h` (`FAR = 0.2830/h` vs `FAR_eligible = 0.3009/h`).
- **VALIDATION:** `test_08`, `test_14_15_16`, và Stage 6 xác minh chính xác từng cửa sổ `suppressed` (`diff = 0.000e+00`).
- **IMPACT:** Minh bạch hóa tác động của thời gian trơ lên mẫu số `FAR`.
- **LIMITATION:** Nếu hai cơn co giật xuất hiện quá gần nhau (cách nhau `< 15 phút`), khóa trơ có thể chặn cảnh báo cho cơn thứ hai.

### 20.14. Alarm Onset Matching (`Khớp sự kiện theo thời điểm khởi phát cảnh báo`)
- **WHAT:** Mỗi đợt cảnh báo chỉ được đánh giá tại **đúng thời điểm bắt đầu kêu chuông** $t_{\text{onset}}$ (`window_end_decision_time` của cửa sổ kích hoạt đầu tiên): chỉ tính `TP` nếu $t_{\text{onset}} \in [t_{\text{sz}} - 1800\text{ s},\; t_{\text{sz}} - 60\text{ s}]$.
- **WHY:** Phản ánh đúng quy trình lâm sàng Winterhalder (2003) / Maiwald (2004): bệnh nhân phải nhận được cảnh báo mới, đúng khung dự báo cố định `SOP`, đủ sớm trước `SPH = 60 s`.
- **OLD CODE:** `pipeline_3e_v17:L846` kiểm tra `(r_alarm == 1) & (r_tts >= sph_s)` tại **bất kỳ cửa sổ nào** bên trong vùng tiền cơn.
- **PROBLEM:** Một bộ dự đoán ngu ngốc bật chuông liên tục từ 3 giờ trước (trong vùng ngoài cơn) vẫn kéo trạng thái `alarm == 1` qua vạch tiền cơn và ăn gian `TP = 100%` (`AUD-23`).
- **NEW CODE:** [`src/evaluation/metrics.py`](../src/evaluation/metrics.py) phân loại từng đợt cảnh báo duy nhất theo `onset_decision_time` thành `TP`, `LATE_SPH`, hoặc `FA`, gắn cờ `dragged_across_preictal_boundary` nếu đợt `FA` kéo tràn vào tiền cơn.
- **EXAMPLE:** Nếu chuông bật ở `t = t_sz - 2000 s` và kêu suốt tới `t_sz`, Phase 04 ghi **`1 FA` + `1 FN_MISS`** (`0 TP`), triệt tiêu hoàn toàn kẽ hở "bật chuông mãi mãi".
- **VALIDATION:** `test_06_too_early_onset_and_drag_across_sop_boundary_is_fa_and_fn_miss` + Stage 6 khớp toàn bộ `5` đợt Fold 0.
- **IMPACT:** Đảm bảo chỉ số `Sensitivity` không thể bị thổi phồng giả tạo.
- **LIMITATION:** Giả định khung dự báo cố định `SOP = 1740 s` cho mọi bệnh nhân; bệnh nhân có tiền triệu dài hơn 30 phút sẽ không được ghi nhận nếu chuông bật ở phút 35.

### 20.15. False Alarm Rate (`FAR/h` — Tần suất báo động giả theo giờ)
- **WHAT:** Số đợt báo động giả độc lập chia cho tổng số giờ giám sát ngoài cơn thực tế: $\mathrm{FAR/h} = N_{\text{FA}} / H_{\text{interictal}}$ (kèm $\mathrm{FAR}_{\text{eligible}}/\text{h} = N_{\text{FA}} / H_{\text{eligible}}$).
- **WHY:** Cho biết trung bình bệnh nhân bị làm phiền bởi bao nhiêu hồi chuông sai trong một giờ ngoài cơn thực sự có tín hiệu EEG.
- **OLD CODE:** `pipeline_3e_v17:L863-864` đếm đợt trên mảng nén `alarm[inter_mask]` (làm gộp 2 FA tách rời bởi vùng tiền cơn thành 1) và chia cho `inter_h + 1e-8`.
- **PROBLEM:** Đếm thiếu `FA` và sinh giá trị khổng lồ vô nghĩa `1e8/h` trên tập không có giờ ngoài cơn.
- **NEW CODE:** Đếm trực tiếp số đợt mang nhãn `classification == "FA"` trên dòng thời gian liên tục; trả về `NaN` chuẩn khi $H_{\text{interictal}} = 0$.
- **EXAMPLE:** Trên Fold 0 (`APT`), có `2` đợt `FA` (tại `chb01_rec_003` và `chb01_rec_027`) trên `7.0667 h` ngoài cơn (`5,088` cửa sổ $\times 5\text{ s} / 3600$) $\implies$ **`FAR = 0.2830 / h`**.
- **VALIDATION:** `test_07`, `test_22`, và Stage 6 độc lập (`diff = 0.000e+00`).
- **IMPACT:** Đo lường chính xác gánh nặng báo động giả mà không làm méo mẫu số bởi khoảng trống ghi hình (`gap`).
- **LIMITATION:** `FAR/h` đơn lẻ không nói lên mỗi đợt báo động giả kéo dài bao lâu — vì thế luôn phải đọc cùng `TIW`.

### 20.16. Time-in-Warning (`TIW` — Tỷ lệ thời gian trong trạng thái báo động)
- **WHAT:** Tỷ lệ phần trăm các cửa sổ mà trạng thái chuông đang bật (`alarm == 1`), tách rõ `TIW_interictal` (trên cửa sổ ngoài cơn) và `TIW_overall` (trên toàn bộ cửa sổ đánh giá).
- **WHY:** Khóa chặt kẽ hở "1 hồi chuông giả kéo dài 5 tiếng chỉ tính là `1 FA`" (low `FAR`, huge `TIW`) và là đầu vào cho kiểm định ngẫu nhiên Snyder theo `TIW`.
- **OLD CODE:** `pipeline_3e_v17` và tài liệu DOCX cũ **hoàn toàn không tính `TIW`**.
- **PROBLEM:** Không kiểm chứng được bệnh nhân phải sống trong trạng thái lo âu bao nhiêu phần trăm thời gian trong ngày.
- **NEW CODE:** [`src/evaluation/metrics.py`](../src/evaluation/metrics.py) bắt buộc xuất cả `tiw_interictal`, `tiw_overall` và `snyder_tiw_p_value` ở mọi báo cáo.
- **EXAMPLE:** Trên Fold 0 (`APT`), 2 đợt `FA` kéo dài `50 s` (`10` cửa sổ) và `395 s` (`79` cửa sổ) $= 89 / 5,088$ cửa sổ ngoài cơn $\implies$ **`TIW_interictal = 1.7492%`**, rất thấp và rõ ràng.
- **VALIDATION:** Stage 6 tính lại `np.mean(alarm[inter_mask] == 1)` khớp `0.000e+00`.
- **IMPACT:** Đưa bài đánh giá đạt chuẩn công bố quốc tế (Kuhlmann 2018 / Snyder 2008).
- **LIMITATION:** Trong cấu hình `LTT ABSTAINED`, `TIW = 0%` không có nghĩa là tốt vì `Sensitivity` cũng bằng `0%`.

### 20.17. `ROC-AUC` (`Diện tích dưới đường cong ROC ở mức cửa sổ`)
- **WHAT:** Xác suất một cửa sổ tiền cơn (`preictal`) ngẫu nhiên nhận điểm số cao hơn một cửa sổ ngoài cơn (`interictal`) ngẫu nhiên (loại trừ `SPH`).
- **WHY:** Đo lường năng lực phân tách thứ hạng thuần túy của mô hình học sâu, độc lập với lựa chọn ngưỡng và phép biến đổi đơn điệu dương (`Temperature Scaling`).
- **OLD CODE:** `pipeline_3e_v17:L1210-1213` dùng `y_bin_te = (yt > 0)`, gộp cả cửa sổ `SPH` (`< 60 s` sát cơn) vào lớp dương.
- **PROBLEM:** Cửa sổ `SPH` thường dễ phân biệt hơn nhưng không còn giá trị cảnh báo sớm, và `ROC-AUC` dễ lạc quan quá mức dưới mất cân bằng lớp nặng (`~10:1` interictal:preictal).
- **NEW CODE:** `compute_window_ranking_metrics` trong [`src/evaluation/metrics.py`](../src/evaluation/metrics.py) khóa `window_ranking_sph_mode = "exclude"` (`5,782` cửa sổ trên Fold 0) và luôn đặt `ROC-AUC` cạnh `AP`, `PR-AUC` và chỉ số mức sự kiện.
- **EXAMPLE:** Trên Fold 0 `outer_test`, `ROC-AUC = 0.9058` giống hệt nhau giữa `raw_urgency`, `APT` và `LTT` vì `Temperature Scaling` bảo toàn thứ tự.
- **VALIDATION:** `test_03` + Stage 6 dùng `sklearn.metrics.roc_auc_score` khớp `0.000e+00`.
- **IMPACT:** Giúp tách bạch chất lượng bộ trích xuất đặc trưng khỏi chất lượng chọn ngưỡng.
- **LIMITATION:** `ROC-AUC = 0.908` (như ở bản pilot 4-epoch phụ) vẫn có thể chỉ đạt `Sensitivity = 50%` ở mức sự kiện — tuyệt đối không được dùng riêng `ROC-AUC` để kết luận lâm sàng.

### 20.18. Average Precision (`AP` — Độ chính xác trung bình bậc thang)
- **WHAT:** Tổng có trọng số bậc thang chính xác theo từng bước tăng Recall: $\mathrm{AP} = \sum_k (R_k - R_{k-1}) P_k$ (`sklearn.metrics.average_precision_score`).
- **WHY:** Nhạy cảm trực tiếp với số lượng dương tính giả dưới dữ liệu mất cân bằng lớp cao (Saito & Rehmsmeier 2015) và không nội suy tuyến tính lạc quan giữa các điểm Recall xa nhau (Davis & Goadrich 2006).
- **OLD CODE:** `pipeline_3e_v17:L1214` gọi `average_precision_score` nhưng đặt tên khóa là `auc_pr`, gây nhầm lẫn với tích phân hình thang.
- **PROBLEM:** Gây bất nhất khi so sánh con số với các bài báo khác dùng tích phân hình thang trên đường cong PR.
- **NEW CODE:** Ghi riêng rẽ hai trường `average_precision` (`AP`) và `pr_auc_trapezoidal` trong `metrics.json`, `comparison_report.json` và hình `roc_pr_calibration.png`.
- **EXAMPLE:** Trên Fold 0 `outer_test` (tỷ lệ lớp dương `694 / 5,782 = 12.0%`), **`AP = 0.4080`** (gấp `3.4x` baseline ngẫu nhiên `0.120`).
- **VALIDATION:** Stage 6 tính độc lập `average_precision_score` khớp `0.000e+00`.
- **IMPACT:** Là chỉ số xếp hạng cửa sổ đáng tin cậy hơn `ROC-AUC` dưới mất cân bằng lớp EEG.
- **LIMITATION:** Phụ thuộc mạnh vào tỷ lệ lớp dương (tức độ dài `SOP` và số giờ ngoài cơn), nên chỉ công bằng khi so sánh trong cùng `SOP` và cùng tập dữ liệu.

### 20.19. Trapezoidal `PR-AUC` (`Diện tích hình thang đường cong Precision–Recall`)
- **WHAT:** Tích phân số theo quy tắc hình thang $\int_0^1 P(R)\,dR$ tính trên các cặp `(recall, precision)` của `precision_recall_curve` (`sklearn.metrics.auc(rec, prec)`).
- **WHY:** Được báo cáo rộng rãi trong một số tài liệu y sinh cũ, cần giữ song song cạnh `AP` để đối chiếu minh bạch nhưng không trộn lẫn với `AP`.
- **OLD CODE:** `pipeline_3e_v17` không phân biệt `AP` với `PR-AUC (trapezoidal)`.
- **PROBLEM:** Khi số điểm ngưỡng thưa (ví dụ tập nhỏ hoặc điểm rời rạc), nội suy tuyến tính hình thang trong không gian PR có thể sai lệch so với đường cong đạt được thực tế (vì nội suy tuyến tính trong không gian ROC tương ứng đường cong phi tuyến trong không gian PR — Davis & Goadrich 2006).
- **NEW CODE:** [`src/evaluation/metrics.py`](../src/evaluation/metrics.py) xuất đồng thời `average_precision` (ưu tiên chính) và `pr_auc_trapezoidal` (đối chứng minh bạch).
- **EXAMPLE:** Trên Fold 0 `outer_test` (`5,782` điểm mịn), `AP = 0.408005` và `PR-AUC (trap) = 0.407219` (chênh nhẹ `0.000785`), trong khi trên lưới thưa sự chênh lệch có thể lớn hơn nhiều.
- **VALIDATION:** Stage 6 tính độc lập `sklearn.metrics.auc(rec, prec)` khớp `0.000e+00`.
- **IMPACT:** Loại bỏ hoàn toàn mơ hồ thuật ngữ khi trình bày bảng kết quả nghiên cứu và viết bài báo khoa học.
- **LIMITATION:** Vẫn chỉ là chỉ số mức cửa sổ không phản ánh cấu trúc đợt báo động, độ trễ `SPH` hay `FAR/h` lâm sàng.

---

## 21. Phase 04.1 Hardening Addendum (`EVALUATION_IMPLEMENTATION_VERSION = "4.1.0"`)

Following ChatGPT's review of Phase 04 (`54e20eb52c262660d08e1d3fe3a80826036b88d4`), **Phase 04.1** implemented four surgical hardening upgrades (`EVALUATION_IMPLEMENTATION_VERSION = "4.1.0"`) **without retraining any model, without redoing preprocessing, and while preserving all historical `v4.0` artifacts intact** (both local [`artifacts/phase04/fold0_pilot_eval/`](../artifacts/phase04/fold0_pilot_eval/evaluation_manifest.json) and remote `gdrive://EEG_Research/.../evaluation/` = `32` files). Clean published commit **`f56bd33784e66fe9171ea936907530e9aff6988a`** (`worktree_dirty: false`) executed live on a fresh Google Colab CPU VM (**`AMD EPYC 7B12`**, `2 vCPU`, `12.671 GiB` RAM, **`cuda_available: false` — ZERO GPU burned**) in **`411.33 s`** ([`p04_1_hardening_and_aggregation_evidence.json`](../artifacts/phase04/p04_1_hardening_and_aggregation_evidence.json)), writing versioned outputs strictly to [`artifacts/phase04/fold0_pilot_eval_v04_1/`](../artifacts/phase04/fold0_pilot_eval_v04_1/evaluation_manifest.json) (`28` compact files, `0` `.npz`) and `gdrive://EEG_Research/.../evaluation_v04_1/`.

### 21.1 Four Hardened Engineering Invariants (`VERIFIED` + `COLAB_CPU_EXECUTED`)
1. **Strict vs Heuristic LTT Abstention Contract & Trailing-Sliver Block Hygiene ([`src/evaluation/ltt.py`](../src/evaluation/ltt.py), [`configs/phase04_evaluation.yaml`](../configs/phase04_evaluation.yaml)):**
   - Fixed the `v4.0` bug where `n_units >= N_min` with a finite FST candidate could ignore `allow_heuristic_fallback=False` and emit `status="CERTIFIED_CANDIDATE_FOUND"` even when temporal-dependence `failure_reasons` were non-empty.
   - Added `assume_verified_exchangeable_sampling: bool = False` (default `False` for all longitudinal single-patient EEG datasets; Ljung–Box non-rejection is explicitly flagged `ljung_box_non_rejection_is_not_proof_of_independence_or_exchangeability = True` — never treated as proof of independence!).
   - Separated three explicit `LTTResult` dimensions (`fst_candidate_threshold`, `statistical_assumptions_met`, `deployment_validity in {"STRICT_ABSTAINED", "HEURISTIC_UNCERTIFIED", "FORMALLY_CERTIFIED_UNDER_VERIFIED_SAMPLING"}`) and added strict/heuristic/partial-block/tie flags to `_build_layered_identities` so strict and heuristic LTT never share a DAG cache fingerprint.
   - Added `partial_block_policy = "drop_under_min_fraction"` (`min_block_duration_fraction = 0.5`, dropping short trailing slivers `< 450 s` that bias binary block risk downward).
   - **Real Fold-0 `window_naive_iid` Proof (`n_units = 5,685 >= N_min = 76`, $\hat{\rho}_1 = 0.9030$, Ljung–Box $Q = 39,883.5, p = 0.0$, `outer_test_accessed = False`):**
     - `allow_heuristic_fallback=False` *(Strict LTT default)*: FST finds nominal `fst_candidate_threshold = 0.755`, **STRICTLY ABSTAINS** (`selected_score_threshold = "inf"`, `status = "ABSTAINED"`, `guarantee_status = "LTT_STRICT_ABSTAINED_ASSUMPTIONS_VIOLATED"`, `deployment_validity = "STRICT_ABSTAINED"`, `0` alarms).
     - `allow_heuristic_fallback=True` *(Optional Heuristic LTT)*: selects `0.755` with `status = "HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED"` (**NEVER** `CERTIFIED_CANDIDATE_FOUND`!), `guarantee_status = "LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE"`, `deployment_validity = "HEURISTIC_UNCERTIFIED"`.
2. **11-Field Canonical Prediction Metadata Validation ([`src/evaluation/validator.py`](../src/evaluation/validator.py)):**
   - Reconciles EVERY row against `CanonicalSplitReader` across all 11 canonical attributes (`window_id`, `record_id`, `segment_id`, `event_id`, `window_start_sample`, `window_end_sample`, sample-vs-time span, `patient_start_time`, `window_end_decision_time`, `tts`, `label_class`, `continuous_target`) + manifest `artifact_identity` (`sph_mode`, `representation_mode`) at sub-quarter-sample precision (`tol = min(1e-3, 0.25 / fs) = 9.766e-4 s` at `256 Hz`).
   - **Live Drive Validation (`Check 2`):** Reconciled all **`15,570` rows** on BOTH live Drive bundles (`phase03_1_durable_verify_fold0_seed42` & `phase03_cnn_bilstm_fold0_seed42`) with **`0` metadata repairs** (`max_abs_patient_start_time_diff_s = 0.0`, `max_abs_decision_time_diff_s = 0.0`, `max_abs_sample_vs_time_span_diff_s = 0.0`, `max_abs_tts_diff_s = 0.0`, `max_abs_continuous_target_diff = 2.98e-08`).
   - **`6 / 6` Tampering Probes Rejected Fail-Closed (`PredictionValidationError`):** `+300 s` global monotonic timestamp shift, `+45 s` `tts` shift, tampered `event_id`, tampered `segment_id`, `window_end_sample` mismatch (`3072 != 2560`), and appended unknown window.
3. **Fail-Closed Multi-Fold Aggregation ([`src/evaluation/metrics.py`](../src/evaluation/metrics.py), [`scripts/run_evaluation.py`](../scripts/run_evaluation.py)):**
   - Added `AggregationValidationError` and `validate_and_aggregate_fold_directories` (`--aggregate-eval-dirs`) verifying `.sha256.json` sidecars, cross-fold identity compatibility (allowing distinct per-fold `checkpoint_fingerprint` & `score_threshold` while blocking mixed `A0`/`A1`, mixed models/seeds/policies, duplicate `fold_id`s, or overlapping `outer_test` `event_id`/`record_id`/`window_id`s), and `CanonicalSplitReader` completeness (`COMPLETE` vs `PARTIAL` with `PARTIAL_PROGRESS_ONLY_NOT_FULL_PATIENT_PERFORMANCE`).
   - **Live Check 4 Proof on Fold-0 `v4.1.0`:** Emits `aggregation_status = "PARTIAL"`, `is_full_patient_evaluation = False`, `missing_fold_ids = [1, 2, 3, 4]`, `missing_event_ids = ['chb01_evt_03'..'chb01_evt_07']`; passing `--require-full-patient` OR duplicating Fold 0 aborts cleanly with `AggregationValidationError` (CLI exit code `1`).
4. **Metric & Policy Boundary Hardening ([`src/evaluation/alarm_policy.py`](../src/evaluation/alarm_policy.py), [`src/evaluation/apt.py`](../src/evaluation/apt.py), [`src/evaluation/metrics.py`](../src/evaluation/metrics.py)):**
   - Added `last_active_decision_time`, strict `deactivation_decision_time > onset_decision_time`, and `termination_reason` (`hysteresis_drop | recording_gap | stream_end`); added `onset_eligible` mask excluding fixed-denominator warm-up steps with `fa_onset_scope_invariant_verified = True`; added `physical_recording_union_hours` alongside `exposure_duration_basis = "decision_step_intervals"`; added `APT` `tie_policy = "abstain_on_upper_ceiling_collapse"` + tie audit; added `multi_seizure_horizon_policy = "consume_earliest_unpredicted"`; embedded `statistical_assumptions_disclaimer` in `clopper_pearson` & `snyder_chance_tests` and `comparison_scope` on legacy `v17` reference.

### 21.2 Exact Before/After Diff (`v4.0` vs `v4.1.0`) & Independent Zero-Import Recalculation

| Field (`phase03_1_durable_verify_fold0_seed42`, Fold-0 `outer_test`) | Historical `v4.0` (`evaluation/`) | Hardened `v4.1.0` (`evaluation_v04_1/`) | Exact Delta & Mathematical Cause | Zero-Import Independent Check (`lead-verifier`) |
| :--- | :---: | :---: | :--- | :---: |
| **All 16 Core Clinical & Ranking Metrics** (`TP=2/2`, `FA=2`, `FAR=0.2830/h`, `TIW_inter=1.749%`, `WT=[1706,542]s`, `ROC=0.9058`, `AP=0.4080`, `PR=0.4072`) | Identical | Identical | **`0.0` (`UNCHANGED`)** | `max_abs_diff = 0.000e+00` |
| **Episode `deactivation_decision_time` (Ep `1..5`)** | `7430 / 8615 / 10205 / 11848 / 92252 s` *(now `last_active_decision_time`)* | **`7435 / 8620 / 10210 / 11853 / 92257 s`** | **`+5.0 s` (`1` step)** — exact hysteresis drop / gap end timestamp (`deactivation > onset` always!) | **`0.000e+00`** (`5 / 5` episodes & `termination_reason` matched) |
| **`alarm_eligible_interictal_hours`** | `6.645833 h` | **`6.576389 h`** | **`-0.069444 h` (`-250.0 s` = `-50` steps)** — excludes structurally impossible fixed-denominator warm-up steps (`< 6` steps into contiguous segment); `fa_onset_scope_invariant_verified = True` | **`0.000e+00`** (`2 / 2` FAs inside eligible mask) |
| **`far_eligible_per_h`** | `0.300940 / h` | **`0.304118 / h`** | **`+0.003178 / h`** (`2 / 6.576389 h`) | **`0.000e+00`** |
| **`physical_recording_union_hours`** *(new)* | *not reported* | **`8.079167 h`** | Exact union of `[patient_start, decision_time]` across `11` contiguous segments (`+55.0 s = 11 × 5 s` tail vs `8.063889 h` `decision_step_intervals`) | **`0.000e+00`** |
| **`LTT` `n_risk_units` (`contiguous_block`, `900 s`)** | `33` (`p0 = 0.365988`) | **`32`** (`p0 = 0.377308`, `1` sliver dropped) | Dropped `1` trailing `20.0 s` sliver (`< 450.0 s = 0.5 × 900 s`); `min_retained = 605.0 s`, `median = 900.0 s`; still `STRICT_ABSTAINED` (`32 < B_min = 76`) | **`0.000e+00`** |

- **Live Colab CPU `colab/05_evaluate.ipynb` (`Check 5`, `f56bd33`):** Cold run `PASS` (`36.89 s`, `aggregation_status = "PARTIAL"`); full local wipe + warm durable resume `PASS` (`36.52 s`, `resumed_subartifacts = {calibration: True, apt: True, ltt: True}`).
- **Independent Live Google Drive v3 Dual-Tree Verification (`lead-verifier`):** Confirmed **`32` files** intact in historical `.../evaluation/`, **`30` files** live in `.../evaluation_v04_1/` (primary), and **`29` files** live in `.../phase03_cnn_bilstm_fold0_seed42/fold_0_seed_42/evaluation_v04_1/` (secondary cross-check: `TP = 1/2`, `FA = 2`, `FAR = 0.2830/h`, `alarm_eligible = 6.5736 h`, `far_eligible = 0.3042/h`).
- **Full Fresh Regression & Hygiene (`lead-verifier`):** **`104 / 104` pytest PASSED (`564.06 s`)** (`24` P01 + `25` P02/02.1 + `22` P03 + `9` P03.1 + `20` P04 + `4` P04.1; `0` failed, `0` skipped); `eeg_ai_audit.py` **`0` errors / `0` warnings** across `src/` (`42`), `scripts/` (`17`), `colab/` (`5`), `tests/` (`17`); `colab.exe --auth=oauth2 sessions`: **`0` active sessions**; full machine-readable receipt in [`artifacts/phase04/independent_verification_receipt.json`](../artifacts/phase04/independent_verification_receipt.json).

---

## 22. Frozen Phase 05 Protocol & 2025–2026 4-Architecture Critique

### 22.1 Frozen Phase 05 Alarm, Calibration & Model-Selection Protocol (Pre-Registered in [`configs/phase04_evaluation.yaml`](../configs/phase04_evaluation.yaml))
1. **Primary vs Standalone Evaluators:**
   - **`APT` (`interictal_fa_pct = 3.0`, `tie_policy = "abstain_on_upper_ceiling_collapse"`)** is frozen as the **primary operational alarm thresholding method** for `CHB-MIT / chb01`.
   - **`Strict LTT` (`allow_heuristic_fallback = False`, frozen `alpha = 0.03, delta = 0.10`, `assume_verified_exchangeable_sampling = False`)** and optional explicitly labeled **`Heuristic LTT` (`allow_heuristic_fallback = True`, `HEURISTIC_CANDIDATE_SELECTED_UNCERTIFIED`)** execute strictly as standalone, non-overwriting evaluators (`ltt/` vs `apt/`).
   - **Calibration:** `temperature_scaling` fitted on `inner_validation` (`sph_mode = "exclude"`) is frozen as primary; `monotonic_platt` (`a > 0`) runs strictly as a pre-specified controlled ablation.
   - **Headline Aggregation Rule:** Full-patient `CHB-MIT / chb01` headline metrics require `validate_and_aggregate_fold_directories(..., require_full_patient=True)` (`5/5` `A1` folds or `7/7` `A0` folds, `7/7` seizures), reporting pooled event metrics (`Sensitivity`, `FAR/h`, `FAR_eligible/h`, `TIW`, `Snyder p`, `Clopper-Pearson 95% CI`) + per-fold `mean ± std` ranking metrics (`ROC-AUC`, `AP`, trapezoidal `PR-AUC`).
2. **Strict Anti-Leakage & Historical Fold-0 Pilot Disclosure:**
   - Historical Fold-0 3-epoch (`2/2`) vs 4-epoch (`1/2`) observations from Phases 03–04.1 are **archival engineering pilot diagnostics ONLY** — strictly forbidden from selecting epochs, architectures, seeds, losses, or hyperparameters.
   - All Phase 05 hyperparameter, early-stopping, calibration, and threshold decisions use **development-only roles (`fit_train` + `inner_validation` + `calibration`) ONLY** before single-shot locked `outer_test` evaluation.
   - Because Fold-0 `outer_test` was observed during Phase 04 engineering validation, every Phase 05 `chb01` report MUST carry explicit scientific disclosure framing `chb01` as a **locked retrospective single-patient benchmark (NOT untouched prospective clinical validation)**, echoing the locked-evaluation confound discipline of `Cheng & Goldenholz (2025)` (`PMC11882366`) and `Chen et al. (2026)` (`10.64898/2026.11.10.26367449`, `PREPRINT`).

### 22.2 Evidence-Grounded 2025–2026 4-Architecture Branch A Lineup & Slot-4 Critique (Strictly 4 Architectures)

Grounded exclusively in verified 2024–2026 scalp-EEG seizure prediction literature in [`docs/RESEARCH_REFERENCES.md`](RESEARCH_REFERENCES.md) and our Phase 02 real-EEG SVD rank audit ([`sampling_rate_real_eeg_verification.json`](../artifacts/phase02/sampling_rate_real_eeg_verification.json)):

| Slot | Architecture | Structural Design & Parameter Budget | 2024–2026 Evidence & Role on `chb01` (`<= 7` Seizures) |
| :---: | :--- | :--- | :--- |
| **1** | **`CNN–BiLSTM`** *(Covers BOTH `A1` Primary 5-Fold & `A0` Upstream-Aligned 7-Fold Reference as ONE Architecture)* | Dual-branch `SamePadConv1d` + 1-layer cuDNN `BiLSTM(32)` + Entropy MLP (`72,001` trainable params, already ported & verified bit-exact on Colab T4). | Anchors exact bug-fix ablation ladder (`AUD-20`, `LK-02`, `AUD-22..27`) against legacy `v17` and modern recurrent baselines (`Zhang, Liu & Cai 2026` `PMC13801227`; `Wang et al. 2026` `PMC13285407`). |
| **2** | **`Multi-scale CNN–TCN`** | Parallel multi-kernel depthwise-separable temporal stems + dilated residual `TCN` blocks + Entropy MLP (`~60K–180K` params). | Captures transient preictal spikes and multi-second rhythmic shifts without recurrent sequential bottlenecks (`Zhang, Liu & Cai 2026` `PMC13801227`; `Kuang et al. 2026` `PMC13801241`), while naturally carrying over to Branch B causal dilated `TCN` in Phase 06. |
| **3** | **`CNN–Temporal Transformer`** | Compact convolutional local stem (`128 Hz` multiband & `256 Hz` interface) downsampling to `~40–80` temporal tokens + `2`-layer lightweight Pre-LN multi-head self-attention (`d_model=64`, `4` heads) + Entropy fusion (`~80K–220K` params). | Hybrid CNN–Transformer designs consistently outperform pure Transformers on small-sample EEG by injecting local shift-equivariant inductive bias before global self-attention (`Vafaei & Hosseini 2025` `PMC11902326`; `Wang et al. 2026` `PMC13285407`). |
| **4** | **`Lightweight EEG-ViT`** *(Critical Evaluation & Regularized Recommendation)* | **Strictly regularized Convolutional-Stem Spectro-Temporal Patch Transformer** (`~80K–250K` params, `d_model=64` retaining `95.78%` broadband / `95.00%` Gamma SVD variance on real `chb01` patches, depth `2–3`, weight decay + DropPath/dropout + Entropy fusion). | **Critical 2025–2026 Risk Audit:** Standard multi-million-parameter vanilla ViTs lack translation/locality inductive bias and severely overfit when patient-specific `fit_train` contains only **`3–5` preictal episodes** (`chb01` has `7` total seizures; `Vafaei & Hosseini 2025` `PMC11902326`; `Yuan et al. 2024` `PMC11352294` had to pair DenseNet feature extraction with ViT; `Meng et al. 2025` `PMC12723167` succeeded with compact STFT spectro-temporal inputs). **Phase 05 Kickoff Recommendation:** Retain **Slot 4 as a strictly regularized `~80K–250K` Convolutional-Stem Spectro-Temporal Patch ViT** (zero vanilla heavy ViT!) under the 4-slot Candidate Replacement Rule — if development-only `inner_validation` shows severe overfitting or instability on Fold 0–4, replace Slot 4 cleanly (within the same 4-architecture cap) with a compact **Mamba/Gated-ConvNet** block motivated by `Chen et al. (2026)` (`PMC13661927`). |

