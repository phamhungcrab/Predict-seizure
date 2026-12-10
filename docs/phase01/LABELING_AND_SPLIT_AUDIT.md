# LABELING_AND_SPLIT_AUDIT.md — Labeling Semantics, Adaptive SOP, LOSO & 15-Axis Leakage Audit

> **Tasks:** P01.07 (Labeling & Adaptive SOP Audit) & P01.08 (LOSO & Data Leakage Audit)  
> **Audited Source:** [`pipeline_3e_v17`](file:///e:/Predict-seizure/pipeline_3e_v17) (`L98–109`, `L162–173`, `L241–336`, `L497–512`, `L833–908`, `L1018–1246`) & [`chb01-summary.txt`](file:///e:/Predict-seizure/EEG%20dataset/chb01/chb01-summary.txt)

---

## 1. Mathematical Verification of Window Labeling (`label_windows`, `L249–L276`)

### 1.1 Exact Equations in `pipeline_3e_v17`
For a window indexed by $i$ starting at sample $s_i = i \cdot (\text{step\_s} \cdot f_s)$ (`step_s = 5 s`, `window_s = 10 s`, $f_s = 256\text{ Hz}$), covering half-open time interval $[t_i, w_i)$ where:
$$t_i = \frac{s_i}{f_s}, \qquad w_i = t_i + \text{window\_s} = t_i + 10\text{ s}$$

1. **Ictal & Onset-Straddling Exclusion (`L257–258`):**
   $$\text{current}_i \iff \exists (s_0, s_1) \in \mathcal{S}_{\text{file}}:\; (s_0 \le t_i < s_1) \;\lor\; (t_i \le s_0 < w_i)$$
2. **Post-Ictal Exclusion (`L259–260`):**
   $$\text{post}_i \iff \exists (s_0, s_1) \in \mathcal{S}_{\text{file}}:\; s_1 \le t_i < s_1 + \text{post\_ictal\_s} \quad (\text{post\_ictal\_s} = 120\text{ s})$$
   If $\text{current}_i \lor \text{post}_i$, then $y_i = -1.0$ (dropped at `L507–508`) and $\text{tts}_i = \text{NaN}$.
3. **Time-to-Seizure (`TTS`, `L265–269`):**
   Let $\mathcal{U}_i = \{(s_0, s_1) \in \mathcal{S}_{\text{file}} : s_0 \ge w_i\}$. If $\mathcal{U}_i \neq \emptyset$, take the first listed entry $s_0^* = \mathcal{U}_i[0][0]$ (implicitly assuming $\mathcal{S}_{\text{file}}$ is sorted ascending by $s_0$) and define:
   $$\text{tts}_i = s_0^* - w_i = s_0^* - (t_i + 10\text{ s})$$
   *Decision-Time Verification (`DERIVED`):* Defining $\text{tts}_i$ relative to **`window_end` ($w_i$)** rather than `window_start` ($t_i$) is **causally correct for decision time**: a streaming model cannot emit a score for $[t_i, w_i)$ until sample $w_i$ arrives, at which moment exactly $s_0^* - w_i$ seconds remain before clinical onset!
4. **Continuous Urgency Countdown Target (`L270–274`):**
   Let $H = \text{sop\_map.get}(s_0^*, \text{pre\_ictal\_s})$ (default $H = 1800\text{ s}$) and $\epsilon = \text{label\_smooth} = 0.03$:
   $$y_i = \begin{cases} \left(1 - \dfrac{\text{tts}_i}{H}\right)(1 - \epsilon) + 0.5\,\epsilon, & 0 \le \text{tts}_i \le H \\[6pt] 0.0, & \text{tts}_i > H \;\lor\; \mathcal{U}_i = \emptyset \end{cases}$$
   For $\epsilon = 0.03$, preictal targets lie strictly in $[0.015, 0.985]$ while interictal targets are exact $0.0$ (asymmetric smoothing).

### 1.2 Naming Mismatch (`pre_ictal_s` vs. `sop_s`) & SPH Supervision Contradiction
- **Dead Property (`VERIFIED_BUG`):** `Config.sop_s` (`L162–164`) defines `pre_ictal_s - sph_s = 1800 - 60 = 1740 s` (matching Maiwald et al., 2004, where total pre-onset lookback $= \text{SOP} + \text{SPH}$). Yet **`cfg.sop_s` is never referenced anywhere in `pipeline_3e_v17`**.
- **Conflated Symbol:** `label_windows` (`L270`) names the total pre-onset lookback `sop = cfg.pre_ictal_s = 1800 s`, conflating $\text{SOP} + \text{SPH}$ with $\text{SOP}$.
- **Training vs. Evaluation Contradiction (`SPH = 60 s`):** Windows with $0 \le \text{tts}_i < 60\text{ s}$ (inside `SPH`) receive the **highest positive regression targets** ($y_i \in (0.9527, 0.9850]$) and the strongest `alpha_fn = 3.0` penalty if under-predicted. Yet clinical evaluation (`metrics_one_file`, `L846–854`) requires $\text{tts} \ge 60\text{ s}$ for `TP` and classifies alarms occurring only in $[0, 60\text{ s})$ as **`FN_late` (clinical failure)**!
- **Alarm Onset vs. Decision Time:** Because `DualThresholdVoter` applies Firing Power over `fp_window_s = 60 s` (`12` windows of step `5 s`), an alarm turning ON at window $i$ fires at decision time $w_i$ with remaining clinical warning time $\text{tts}_i = s_0^* - w_i$. However, if `alarm == 1` began during interictal ($\text{tts} > H$) and persisted into preictal, `L846` erroneously credits the first preictal window inside the already-active false alarm as a `TP` with $\text{warning\_time} \approx H$ (`LK-07`).

### 1.3 Complete 11-Boundary-Case Audit Table (`label_windows` + `metrics_one_file`)

| # | Boundary Case | Condition (`t`, `we = t+10`, seizure `[s0, s1]`) | Behavior in `pipeline_3e_v17` | Scientific Assessment |
|---:|---|---|---|---|
| 1 | Window strictly before preictal horizon | $\text{tts} = s_0 - w_e > H$ | $y = 0.0$, $\text{tts} > H$ (finite) | Valid interictal (within file), **except** when preictal of a *later file's* seizure spills back here (`LK-04`). |
| 2 | Exact preictal outer boundary | $\text{tts} = s_0 - w_e = H$ | `raw_score = 0.0`, $y = 0.015 > 0$ | **Asymmetric discontinuity bug:** jump $0.0 \to 0.015$; binarization `y > 0` flips class if `label_smooth = 0.0` (`y = 0.0`). |
| 3 | Inside valid prediction window (`SOP`) | $\text{SPH} \le \text{tts} < H$ | $y \in (0.015, 0.9527]$ | Valid clinical preictal target; alarm onset here = `TP`. |
| 4 | Exact `SPH` boundary | $\text{tts} = \text{SPH} = 60\text{ s}$ | $y = 0.9527$, `r_tts >= cfg.sph_s` is `True` | Valid minimum clinical warning boundary (`TP` with warning time = `60 s`). |
| 5 | Inside `SPH` (late preictal) | $0 < \text{tts} < 60\text{ s}$ | $y \in (0.9527, 0.985)$, scored `FN_late` if first alarm | **Supervision/evaluation mismatch:** highest training urgency despite clinical `FN_late` penalty. Consider excluding or capping plateau in Phase 02 ablation. |
| 6 | Window ends exactly at onset | $w_e = s_0$ ($\text{tts} = 0.0$) | `t <= s0 < we` is `False`; `upcoming` matches; $y = 0.985$ | Half-open `[t, s0)` contains only samples `< s0` (causally valid before onset), **BUT** under `v17` Case 1 MNE filtering (`±6.6 s`), samples near `s0` are heavily contaminated by the ictal onset (`AUD-10`)! |
| 7 | Window straddles seizure onset | $t < s_0 < w_e$ | Caught by `t <= sz[0] < we` $\Rightarrow$ $y = -1.0$ (dropped) | Correct exclusion of onset-straddling window. |
| 8 | Very short seizure strictly inside window | $t \le s_0 < s_1 \le w_e$ | Caught by `t <= sz[0] < we` $\Rightarrow$ $y = -1.0$ (dropped) | Correct exclusion. |
| 9 | Window starts inside ictal or straddles seizure end | $s_0 \le t < s_1$ (incl. $t < s_1 < w_e$) | Caught by `sz[0] <= t < sz[1]` $\Rightarrow$ $y = -1.0$ (dropped) | Correct exclusion. |
| 10 | Post-ictal boundary | $s_1 \le t < s_1 + 120\text{ s}$ vs. $t = s_1 + 120\text{ s}$ | Excluded for $t < s_1 + 120$; kept ($y = 0$ or next seizure preictal) at $t = s_1 + 120$ | Clean half-open exclusion; creates a timestamp gap $> 7.5\text{ s}$ caught by `_segment_ids(t)`. Note: $120\text{ s}$ post-ictal buffer is shorter than common clinical $300\text{--}1800\text{ s}$ post-ictal suppression standards (investigate in Phase 02–03). |
| 11 | Cross-file seizure (onset in next EDF) | Seizure in file $k+1$ with $s_0 < H$ | `file_seizures = seizure_map.get(fname, [])` is empty or lacks next seizure $\Rightarrow$ tail of file $k$ labeled **$y = 0.0$** | **Critical `LK-04` defect:** mislabels up to `1,230 s` (`chb01_20`) of true preictal EEG as interictal `y = 0`. |

---

## 2. Deep Audit of `Adaptive SOP` (`L279–L335`)

### 2.1 Algorithm Mechanics in `pipeline_3e_v17`
1. **Broadband Log-Energy (`L279–282`):** For each 10 s window $X_i \in \mathbb{R}^{C \times T}$ (in $\mu\text{V}$), computes scalar $E_i = \log\left(1 + \frac{1}{CT}\sum_{c,t} X_{i,c,t}^2\right)$.
2. **Baseline Selection (`L306–316`):** Sets `max_cand = max([600, 900, 1200, 1800, 2400, 3000]) = 3000 s` and excludes all windows satisfying:
   ```python
   near = (we <= s1 + cfg.post_ictal_s + max_cand) & (we >= s0 - max_cand)  # L310
   ```
   Remaining windows form `baseline`. If `len(baseline) < 30`, returns fallback `{s0: 1800}` for all seizures in the file.
3. **Candidate Search (`L319–335`):** For each candidate $c \in \{600, 900, 1200, 1800, 2400, 3000\}$, selects `pre_mask = (0 <= s0 - we <= c)`, requires `>= 30` windows, computes 30-bin normalized histogram intersection $\sum_b \min(h_a[b], h_b[b])$ between `energy[pre_mask]` and `baseline`, and picks the candidate minimizing overlap (falling back to `1800 s` if `best_sop is None` or `best_overlap >= 0.999`).

### 2.2 Verified 100% Dead-Code Fallback Bug on `chb01` (`VERIFIED_BUG`)
Because `L310` applies `max_cand = 3000 s` symmetrically **both before `s0` AND after `s1 + 120 s`**, the excluded zone around every seizure spans `>= 6,120 seconds` (`> 1.7 hours`) inside single `3,600 s` (`1-hour`) EDF files! Exact verification across all 7 `chb01` seizure files:

| `fid` | EDF File | File Duration | Seizure `[s0, s1]` | Total Windows | Excluded Range `[s0-3000, s1+3120]` | Surviving `baseline` Windows | `< 30` Fallback Triggered? |
|---:|---|---:|---|---:|---|---:|---|
| 2 | `chb01_03.edf` | `3,600 s` | `[2996, 3036]` | 719 | `[-4, 6156]` | **`0`** | **YES (`1800 s`)** |
| 3 | `chb01_04.edf` | `3,600 s` | `[1467, 1494]` | 719 | `[-1533, 4614]` | **`0`** | **YES (`1800 s`)** |
| 14 | `chb01_15.edf` | `3,600 s` | `[1732, 1772]` | 719 | `[-1268, 4892]` | **`0`** | **YES (`1800 s`)** |
| 15 | `chb01_16.edf` | `3,600 s` | `[1015, 1066]` | 719 | `[-1985, 4186]` | **`0`** | **YES (`1800 s`)** |
| 17 | `chb01_18.edf` | `3,600 s` | `[1720, 1810]` | 719 | `[-1280, 4930]` | **`0`** | **YES (`1800 s`)** |
| 20 | `chb01_21.edf` | `3,600 s` | `[327, 420]` | 719 | `[-2673, 3540]` | **`12`** | **YES (`1800 s`)** |
| 25 | `chb01_26.edf` | `2,325 s` | `[1862, 1963]` | 464 | `[-1138, 5083]` | **`0`** | **YES (`1800 s`)** |

**Result (`VERIFIED`):** `select_adaptive_sop` triggers fallback on **7/7 (100%)** of `chb01` seizures. Adaptive SOP was **never active** during the historical `chb01` runs!

### 2.3 Why Adaptive SOP Causes Target Leakage (`LK-01`) & Invalidates `AUC-PR` Comparison
Even if `L310` were corrected (e.g., pulling baseline from pure interictal files):
1. **Held-Out Test Target Leakage (`LK-01`):** `run_preprocessing` (`L501–503`) runs `select_adaptive_sop` on every EDF **before** LOSO splitting. Thus the held-out test seizure's own EEG energy and future clinical onset time determine its own ground-truth label boundary!
2. **Non-Comparable `AUC-PR` Across Variable Horizons (`DERIVED`):** The expected `AUC-PR` of a random classifier equals positive class prevalence $\pi(H) = \frac{N_+(H)}{N_+(H) + N_-(H)}$. Choosing $H = 3000\text{ s}$ vs. $H = 600\text{ s}$ on a test fold changes $\pi(H)$ by up to **5x** (and alters the `FAR` interictal denominator `inter_h` simultaneously). Consequently, `AUC-PR` cannot be compared across models or folds with different event-specific `SOP` values.
3. **Feature Contradiction:** `Adaptive SOP` selects preictal horizons via broadband log-energy amplitude, yet `normalize_multiband` (`L361–365`) immediately Z-scores every window and **erases broadband amplitude** (`LK-05`) before the model sees it!

### 2.4 Recommended Primary Protocol vs. Reference Ablation
- **Primary Protocol (All Branch A & Branch B Benchmarks):** Lock **fixed clinical horizon** `pre_ictal_s = 1800 s` (`SPH = 60 s`, valid warning window `SOP_effective = 1740 s`, `[onset - 1800 s, onset - 60 s]`) across all 7 seizures and all models. This eliminates `LK-01`, locks positive prevalence for fair `AUC-PR` comparisons, and matches standard CHB-MIT literature (30 min preictal / 1 min SPH).
- **Secondary Reference Ablation (Optional Phase 03/04):** If Adaptive SOP is studied experimentally, fit a *single patient-level* `SOP*` strictly inside `train_fit` (using `train_fit` seizures + `train_fit` pure-interictal baselines only) and apply that fixed `SOP*` to `val`/`calib`/`test`, explicitly reporting base rate $\pi(\text{SOP}^*)$ alongside `AUC-PR`.

---

## 3. Cross-File Preictal Coverage, Inter-Seizure Intervals & Event-Dependency Groups (`chb01`)

Exact wall-clock reconstruction from [`chb01-summary.txt`](file:///e:/Predict-seizure/EEG%20dataset/chb01/chb01-summary.txt) (`42` EDFs, `145,988 s = 40.5522 h`):

| Event | Seizure File (`fid`) | Onset–End (`s`) | Predecessor File (`fid`, dur) | Gap (`s`) | `ISI` from Prev Seizure | `SOP=1800s`: In-File / Gap / Prev-File (`prev [t0, t1]`) | `SOP=2400s / 3000s` Post-Ictal Conflict? |
|---:|---|---|---|---:|---:|---|---|
| **S1** | `chb01_03.edf` (`2`) | `2996–3036` | `chb01_02` (`1`, 3600s) | `7` | N/A | `1800s / 0s / 0s` (full in-file) | None (4s gap lost at `3000s`) |
| **S2** | `chb01_04.edf` (`3`) | `1467–1494` | `chb01_03` (`2`, 3600s) | `8` | **`2,039 s` (34.0m)** | **`1467s / 8s / 325s`** (`chb01_03 [3275, 3600]`) | **YES at `2400s` & `3000s`** (hits S1 post-ictal end `3156s`) |
| **S3** | `chb01_15.edf` (`14`) | `1732–1772` | `chb01_14` (`13`, 3600s) | `7` | `> 10 h` | **`1732s / 7s / 61s`** (`chb01_14 [3539, 3600]`) | None |
| **S4** | `chb01_16.edf` (`15`) | `1015–1066` | `chb01_15` (`14`, 3600s) | `7` | **`2,850 s` (47.5m)** | **`1015s / 7s / 778s`** (`chb01_15 [2822, 3600]`) | **YES at `3000s`** (hits S3 post-ictal end `1892s`) |
| **S5** | `chb01_18.edf` (`17`) | `1720–1810` | `chb01_17` (`16`, 3600s) | `7` | `7,869 s` (2.19h) | **`1720s / 7s / 73s`** (`chb01_17 [3527, 3600]`) | None |
| **S6** | `chb01_21.edf` (`20`) | `327–420` | `chb01_20` (`19`, 2663s) | **`243`** | `8,637 s` (2.40h) | **`327s / 243s / 1230s`** (`chb01_20 [1433, 2663]`) | None (note: even `SOP=600s` spills `30s` into `chb01_20`!) |
| **S7** | `chb01_26.edf` (`25`) | `1862–1963` | `chb01_25` (`24`, 3600s) | `8` | `> 4.5 h` | `1800s / 0s / 0s` (full in-file) | None (spills `530s`/`1130s` into `chb01_25` at `2400s`/`3000s`) |

### Key Structural Implications (`VERIFIED`)
1. **`chb01_21` is NOT alone:** **5 of 7 seizures** (`S2`, `S3`, `S4`, `S5`, `S6`) have `onset < 1800 s` and spill preictal EEG across file boundaries into their predecessor EDF! (`6/7` spill at `2400 s`; `7/7` exceed in-file prefix at `3000 s`).
2. **Exact `chb01_20 -> chb01_21` Arithmetic:** `1230 s (in chb01_20 [1433, 2663]) + 243 s (recording gap 07:29:43–07:33:46) + 327 s (in chb01_21 [0, 327]) = 1800 s` exact wall-clock horizon!
3. **Coupled Event-Dependency Groups under Cross-File `A1` Labeling (`SOP = 1800 s`):**
   - **Group G1 (Coupled 2-Seizure Cluster):** `{chb01_03, chb01_04}` — `chb01_03` contains S1 AND `325 s` of S2's preictal tail (`[3275, 3600]`).
   - **Group G2 (Coupled 2-Seizure Cluster):** `{chb01_14, chb01_15, chb01_16}` — `chb01_14` holds `61 s` of S3's preictal tail; `chb01_15` holds S3 AND `778 s` of S4's preictal tail (`[2822, 3600]`).
   - **Group G3:** `{chb01_17, chb01_18}` (`73 s` spillover in `chb01_17`).
   - **Group G4:** `{chb01_20, chb01_21}` (`1,230 s` spillover in `chb01_20`).
   - **Group G5:** `{chb01_26}` (standalone for `1800 s`).
4. **How `v17` LOSO Fails on Spillover (`VERIFIED`):** Replaying `generate_loso_folds` (`L1027–1069`) on both `n_total = 42` and `n_total = 29` confirms that in **all 5 spillover folds (`Folds 2, 3, 4, 5, 6`)**, the immediate predecessor EDF (`chb01_03, 14, 15, 17, 20`) lands inside **`TRAIN` labeled `y = 0`**! Thus the model is actively trained to predict `0.0` (interictal) on the true preictal EEG recorded minutes before the held-out test seizure!

---

## 4. Complete 15-Axis Data Leakage & LOSO Independence Audit (`pipeline_3e_v17`)

### 4.1 Direct Code Proof of `LK-02` (`inner_val` Entropy Contamination)
In [`pipeline_3e_v17`](file:///e:/Predict-seizure/pipeline_3e_v17#L1134-L1148):
```python
# L1134-1135: splits tr_idx into tr_fit_unbal and inner_val
_split_rng = np.random.RandomState(5000 + fi)
tr_fit_unbal, inner_val = group_split_train_val(tr_idx, file_ids, y_all, cfg.inner_val_frac, _split_rng)
...
# L1147: BUG — passes tr_idx (= tr_fit_unbal U inner_val), NOT tr_fit_unbal!
ent_stats = compute_entropy_norm_stats(h5path, tr_idx)
```
- **Exact Scope Verified:** `ent_stats` includes **`inner_val`** (violating `train_fit`-only fitting for `EarlyStopping`, `LK-02`), whereas **`calib_idx` and `te_idx` are strictly excluded** from `tr_idx` (`L1053–1056`).

### 4.2 Pure Interictal File Rotation & Within-Fold Disjointness
In `generate_loso_folds` (`L1037–1069`), pure interictal files are partitioned round-robin across the $N = 7$ folds (`pure_test_groups[k % 7]`) and shifted by `offset = max(1, 7 // 2) = 3` for calibration (`pure_calib_groups[(k + 3) % 7]`, guarded by `if pf not in pure_test_groups[target]`).
- **Within any single fold `i`:** `train_fids`, `calib_fids_all`, and `test_fids_all` are **pairwise disjoint at the file-ID level** (verified for both 29 and 42 EDFs).
- **Across folds `0..6`:** Each pure interictal file appears in `test` **exactly once** across the 7 folds (avoiding duplicate FA counting in aggregate `overall_far`), and in `calib` **once** (in a different fold), and in `train` in the remaining 5 folds.
- **Hidden Flaws:** (1) Pure files that are actually **preictal spillover predecessors** (`chb01_14`, `chb01_17`, `chb01_20`) are misclassified as `"pure interictal"` and rotated into `train`/`calib`/`test` with wrong `y = 0` labels! (2) Seizure files `chb01_03` and `chb01_15` also contain `y = 0`-mislabeled spillover for `S2` and `S4` when in `train`!

### 4.3 Master 15-Axis Leakage & Independence Audit Matrix

| Axis | Leakage / Independence Dimension | Code Location in `v17` | Status in `v17` | Exact Evidence & Concrete Phase 02 Fix |
|---:|---|---|---|---|
| **1** | **Target / Adaptive SOP Leakage (`LK-01`)** | `L300–335`, `L501–504` | **Latent `VERIFIED_BUG` (masked by `L310` 7/7 fallback)** | Runs pre-split on test file; `L310` bug forced 7/7 fallback to `1800s` on `chb01`. **Fix:** Lock fixed `SPH=60s / SOP=1800s` as primary protocol; any Adaptive SOP ablation must fit strictly on `train_fit`. |
| **2** | **Scaler / Entropy Stat Contamination (`LK-02`)** | `L1135`, `L1147` | **Active `VERIFIED_BUG` (`inner_val` leaked; `calib`/`test` clean)** | `compute_entropy_norm_stats(h5path, tr_idx)` includes `inner_val`. **Fix:** Fit strictly on `tr_fit_unbal` (never `tr_idx`, `val`, `calib`, or `test`). |
| **3** | **Full-Recording Zero-Phase Filtering (`LK-03`)** | `L228–229` (`load_edf`) | **Active `VERIFIED_BUG` (`6.6016 s` look-ahead)** | MNE `raw.filter` + `raw.notch_filter` leak `1,690` future samples (`235.59 µV`, `6.31` z-score) past `window_end`. **Fix:** Branch A window-local buffer (`Case 2`) or Branch B causal `sosfilt(..., zi=...)` (`Case 3`). |
| **4** | **Window-Local Non-Causal DSP & BiLSTM (`LK-03` intra-window)** | `L356`, `L548`, `L695` | **Allowed Offline Only (Invalid for Branch B)** | `sosfiltfilt`, `sp_decimate(..., zero_phase=True)`, and `BiLSTM` have `0.0` leakage past `window_end` (`Case 2`), but are non-causal inside `[t, t+10s)`. **Fix:** Explicitly segregate Branch A vs. Branch B. |
| **5** | **Window-Level Random Split Leakage (`LK-04`)** | `L1072–1120` | **Fixed in `v16`/`v17` (File-grouped `inner_val`)** | `group_split_train_val` keeps files intact (`train_test_split` at `L30` is dead import). **Fix:** Keep file/group splitting, remove dead import, fix 3-seizure collapse (`AUD-27`). |
| **6** | **Cross-File Preictal Spillover (`LK-04`)** | `L498–506`, `L1027–1069` | **Active `VERIFIED_BUG` (5/7 seizures; Folds 2–6)** | Predecessors (`chb01_03, 14, 15, 17, 20`) containing `61 s`–`1,230 s` of test-seizure preictal EEG land in `TRAIN` labeled `y = 0`. **Fix:** Build patient-level wall-clock timeline (`A1`), bind pure predecessors (`14, 17, 20`) to event groups, and purge/mask cross-seizure spillover tails (`03[3275:]`, `15[2822:]`) from `train`/`calib`. |
| **7** | **Seizure-Cluster Temporal Proximity** | `chb01_03->04` (`ISI=34m`), `15->16` (`47.5m`) | **Active `SCIENTIFIC_RISK`** | `chb01_03` and `chb01_04` (and `15` & `16`) occur `< 1 h` apart in similar vigilance states; LOSO keeps one in train while testing the other. **Fix:** Mask spillover tail strictly in 7-fold primary LOSO AND report 5-cluster Leave-One-Cluster-Out sensitivity check! |
| **8** | **File-ID Disjointness Within Fold** | `L1053–1068` | **Clean (`NOT_AN_ISSUE` at file-ID level)** | `train_fids`, `calib_fids_all`, and `test_fids_all` have empty pairwise intersection per fold. **Fix:** Preserve and add automated overlap assertion tests in Phase 01–02. |
| **9** | **Circadian / Baseline Erasure (`LK-05`)** | `L361–365` | **Active `SCIENTIFIC_RISK`** | Per-window Z-scoring strips absolute power and nocturnal sleep-stage transitions. **Fix:** Append train-fit normalized log band-power / envelope context channels in Phase 03. |
| **10** | **Platt + LTT Same-Set Reuse (`LK-06`)** | `L1205`, `L1217` | **Active `SCIENTIFIC_RISK`** | Both `fit_platt_scaling` and `select_threshold_ltt` fit on identical `calib_idx`, breaking out-of-sample validity of LTT. **Fix:** Use split-calib, cross-fitted calibration, or single-parameter temperature scaling + independent block-FAR validation in Phase 04. |
| **11** | **Autocorrelated LTT i.i.d. Violation (`LK-06`)** | `L939–973` | **Active `SCIENTIFIC_RISK`** | Plugs raw `n` (~3,000 overlapping windows) into Hoeffding-Bentkus instead of effective sample size $n_{\text{eff}}$ or non-overlapping blocks. **Fix:** Block decimation / $n_{\text{eff}}$ adjustment + direct episode-level `FAR` calibration. |
| **12** | **Platt Negative-Slope Inversion** | `L910–936` | **Active `VERIFIED_BUG`** | Unchecked `lr.coef_[0,0] <= 0` flips probabilities upside-down if single calibration seizure has AUC `< 0.5`. **Fix:** Enforce `lr.coef_[0,0] > 0` fallback or monotonic temperature scaling. |
| **13** | **Interictal-to-Preictal Alarm Bleed (`LK-07`)** | `L843–864` | **Active `VERIFIED_BUG`** | Interictal-started alarm persisting past `onset - SOP` is double-counted as FA + free TP; `alarm[inter_mask]` merges separated FAs. **Fix:** Score `TP` strictly on alarm **onset** inside `[onset - SOP, onset - SPH]` and count FA episodes per contiguous segment. |
| **14** | **Repeated Manual Tuning on `chb01` (Adaptive Overfitting)** | DOCX §5.3 + Git `v4..v17` | **Active `SCIENTIFIC_RISK` (Human-in-the-loop leakage)** | 17 versions of hyperparameters/architectures were iterated on `chb01` (29 EDFs); DOCX notes performance dropped on `chb02`. **Fix:** Strict no-test-tuning protocol, locked Phase 02–05 evaluation on full 42 EDFs, and Phase 06 unseen-patient validation (`chb02+`). |
| **15** | **Cross-Modality Augmentation Drift** | `L552–565`, `L638–653` | **Active `DESIGN_IMPROVEMENT`** | `Xt` augmented without updating `Et`, decoupling temporal & entropy views during training. **Fix:** Use physically valid time-domain/spectral augmentations applied *before* synchronized feature extraction (or drop mismatched `np.roll`/polarity flip). |

---

## 5. Recommended Phase 02 Strict 4-Way Disjoint Split Protocol

To eliminate every verified leakage mechanism (`LK-01`..`LK-07`) while preserving all 7 clinical seizure events on full 42-EDF `chb01`:

1. **Patient-Level Wall-Clock Labeling (`A1`, Fixed `SPH = 60 s`, `SOP = 1800 s`):**
   - Compute exact continuous elapsed time `t_global_s` across all 42 EDFs using `chb01-summary.txt` timestamps (`7 s`, `8 s`, `243 s`, and multi-hour gaps).
   - Label every window strictly by global `tts = abs_onset - abs_window_end`, assigning cross-file spillover intervals (`chb01_03[3275:]`, `chb01_14[3539:]`, `chb01_15[2822:]`, `chb01_17[3527:]`, `chb01_20[1433:]`) to their true upcoming seizure event ID (`S2`, `S3`, `S4`, `S5`, `S6`) rather than `y = 0`.
2. **Event-Dependency-Aware 7-Fold LOSO + 5-Group Cluster Check:**
   - **Pure predecessor files (`chb01_14`, `chb01_17`, `chb01_20`)** are bound as preictal context units to their respective seizures (`S3`, `S5`, `S6`) rather than treated as pure interictal files. (Note: `chb01_14[0:3539]`, `chb01_17[0:3527]`, `chb01_20[0:1433]` still remain valid interictal evaluation hours inside that seizure's fold, with strict file-boundary voter reset at the EDF transition and gap reset at `243 s`!).
   - **Shared seizure-to-seizure recordings (`chb01_03 -> 04`, `chb01_15 -> 16`):**
     - When testing `S2` (`chb01_04`), the spillover tail `chb01_03[3275:3600]` is **masked out** of `train_fit`/`val`/`calib` (never trained as `y = 0`) and evaluated only in the `S2` test block (with boundary reset at the 8 s gap). Same for `chb01_15[2822:3600]` when testing `S4` (`chb01_16`).
     - Additionally, report a **5-group Leave-One-Cluster-Out** sensitivity check holding out `{S1, S2}` and `{S3, S4}` together to bound any residual vigilance-state correlation between seizures occurring 34–47.5 min apart.
3. **Strict 4-Way Disjointness (`train_fit`, `val`, `calib`, `test`):**
   - `train_fit`: Fit weights AND ALL normalizers (`Median/IQR`, `StandardScaler`, baseline power stats) strictly on `train_fit`.
   - `val`: Disjoint seizure + pure-interictal files for `EarlyStopping` ONLY (with guaranteed `>= 1` preictal block fallback via chronological block split inside a non-test seizure file when `n_seizures <= 3`, preventing the `chb02` collapse!).
   - `calib`: Strictly disjoint seizure + pure-interictal files for monotonic calibration + autocorrelation-adjusted threshold selection.
   - `test`: Locked single-shot evaluation fold with automated zero-overlap assertions on window IDs, timestamps, and event IDs.
