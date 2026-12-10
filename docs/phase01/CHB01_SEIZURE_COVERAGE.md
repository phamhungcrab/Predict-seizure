# Phase 01 Patient Timeline, Recording Gaps & 7-Seizure Multi-SOP Coverage Report (`CHB-MIT / chb01`)

> **Epistemic Status:** `VERIFIED` (Computed directly from all 42 verified `chb01` binary EDF headers, `chb01-summary.txt`, WFDB `.edf.seizures` annotations, and `src.data.timeline` / `src.data.splits` via `scripts/audit_dataset.py` and `scripts/inspect_events.py`).
> **Artifacts Linked:** [chb01_patient_timeline.csv](file:///E:/Predict-seizure/artifacts/phase01/chb01_patient_timeline.csv) | [chb01_patient_timeline.json](file:///E:/Predict-seizure/artifacts/phase01/chb01_patient_timeline.json) | [chb01_seizure_coverage_by_sop.csv](file:///E:/Predict-seizure/artifacts/phase01/chb01_seizure_coverage_by_sop.csv) | [chb01_split_manifest_A0.json](file:///E:/Predict-seizure/artifacts/phase01/chb01_split_manifest_A0.json) | [chb01_split_manifest_A1.json](file:///E:/Predict-seizure/artifacts/phase01/chb01_split_manifest_A1.json)

---

## 1. Patient-Level Chronological Timeline & Contiguous Segments (`Tasks P01.04 & P01.05`)

Cross-referencing the 42 raw binary EDF headers (`06.11.76 11.42.54` through `08.11.76 08.15.51`, `edf_header_clock_diff_s = 0.0 s` across all 42 files) against `chb01-summary.txt` (including `24:44:29` in `chb01_13.edf` and `24:14:46` in `chb01_37.edf`) establishes an exact, overlap-free patient wall-clock coordinate system (`patient_start_s = 0.0` at `chb01_01.edf` start `2076-11-06T11:42:54`):

- **Total Wall-Clock Span:** **`163,977.0 s`** (`45.549167 h` = `45h 32m 57s`)
- **Total Recorded EEG Duration:** **`145,988.0 s`** (`40.552222 h` = `40h 33m 08s`, `89.03%` duty cycle)
- **Total Cumulative Unrecorded Gap:** **`17,989.0 s`** (`4.996944 h` = `4h 59m 49s`, `0` overlapping timestamps)
- **Contiguous Recording Segments (`gap_tolerance_s = 30.0 s`):** **5 segments** separated by **4 physical discontinuities $> 30\text{ s}$** (`243 s`, `47 s`, `10,197 s`, `7,222 s`), while the remaining 37 routine file-rotation transitions exhibit short hardware buffer gaps of **`3.0 – 16.0 s`** (median `7.0 s`; total routine rotation gap = `280.0 s`).

| Segment ID | EDF Filename Span (`Record ID` Span) | Files | Patient Wall-Clock Span (s) | Recorded Duration | Internal File-Rotation Gaps | Annotated Seizures | Discontinuity After Segment |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `chb01_seg_001` | `chb01_01.edf` .. `chb01_20.edf` (`rec_001..020`) | `20` | `0.0 – 71,209.0` | `71,063.0 s` (`19.74 h`) | `3–16 s` (`146.0 s` sum) | **5** (`evt_01..05`) | **`243.0 s` (`4m 03s`)** before `chb01_21.edf` |
| `chb01_seg_002` | `chb01_21.edf` .. `chb01_27.edf` (`rec_021..027`) | `7` | `71,452.0 – 92,427.0` | `20,925.0 s` (`5.81 h`) | `3–14 s` (`50.0 s` sum) | **2** (`evt_06..07`) | **`47.0 s` (`0m 47s`)** (`chb01_28` omitted upstream) |
| `chb01_seg_003` | `chb01_29.edf` .. `chb01_34.edf` (`rec_028..033`) | `6` | `92,474.0 – 114,112.0` | `21,600.0 s` (`6.00 h`) | `7–9 s` (`38.0 s` sum) | `0` | **`10,197.0 s` (`2h 49m 57s`)** (`chb01_35` omitted upstream) |
| `chb01_seg_004` | `chb01_36.edf` .. `chb01_43.edf` (`rec_034..041`) | `8` | `124,309.0 – 153,155.0` | `28,800.0 s` (`8.00 h`) | `3–8 s` (`46.0 s` sum) | `0` | **`7,222.0 s` (`2h 00m 22s`)** (`chb01_44..45` omitted upstream) |
| `chb01_seg_005` | `chb01_46.edf` (`rec_042`) | `1` | `160,377.0 – 163,977.0` | `3,600.0 s` (`1.00 h`) | — | `0` | End of cohort (`08:15:51–09:15:51`) |

*\*Exact arithmetic verification: Recorded sum $= 71,063 + 20,925 + 21,600 + 28,800 + 3,600 = \mathbf{145,988.0\text{ s}}$; routine rotation gap sum $= 146 + 50 + 38 + 46 = 280.0\text{ s}$; major discontinuity sum $= 243 + 47 + 10,197 + 7,222 = 17,709.0\text{ s}$; total inter-file gap $= 280.0 + 17,709.0 = \mathbf{17,989.0\text{ s}}$; wall-clock span $= 145,988.0 + 17,989.0 = \mathbf{163,977.0\text{ s}}$ (`VERIFIED`).*

Visual overview: [chb01_timeline_and_recording_gaps.png](file:///E:/Predict-seizure/artifacts/phase01/figures/chb01_timeline_and_recording_gaps.png).

---

## 2. Deep Forensic Investigation of `chb01_20.edf` $\to$ `243 s` Gap $\to$ `chb01_21.edf` (`chb01_evt_06`)

### 2.1 Binary EDF Header & Summary Verification
Both raw 256-byte binary EDF headers and `chb01-summary.txt` lines 135–146 confirm (`VERIFIED`):
1. **`chb01_20.edf` (`chb01_rec_020`):**
   - Binary EDF start: `07.11.76 06.45.20` (`patient_start_s = 68,546.0 s`)
   - Duration: `n_records = 2663`, `record_duration_s = 1.0` $\implies$ **`2,663.0 s`** (`44m 23s`, `681,728` samples/ch), ending at **`07:29:43`** (`patient_end_s = 71,209.0 s`).
2. **Physical Recording Discontinuity:**
   - Unrecorded interval `07:29:43` (`71,209.0 s`) $\to$ `07:33:46` (`71,452.0 s`):
     $$\Delta t_{\text{gap}}(\texttt{chb01\_20} \to \texttt{chb01\_21}) = 71452.0 - 71209.0 = \mathbf{243.0\text{ s}} \quad (\mathbf{4\text{ min } 03\text{ s}})$$
3. **`chb01_21.edf` (`chb01_rec_021`) & Seizure `chb01_evt_06`:**
   - Binary EDF start: `07.11.76 07.33.46` (`patient_start_s = 71,452.0 s`), duration `3,600.0 s`, ending `08:33:46` (`75,052.0 s`).
   - Seizure `chb01_evt_06`: file-local **`327.0 s – 420.0 s`** (`duration = 93.0 s`), occurring at wall-clock **`07:39:13 – 07:40:46`** (`patient_onset_s = 71,779.0 s`, `patient_offset_s = 71,872.0 s`).

### 2.2 Exact `1,800 s` (`30 min`) Preictal Wall-Clock Anatomy
Tracing backwards `1,800.0 s` on the true patient clock from `patient_onset_s = 71,779.0 s` (`07:39:13`) reaches `69,979.0 s` (`07:09:13`), which lies at file-local offset $69,979.0 - 68,546.0 = \mathbf{1,433.0\text{ s}}$ inside `chb01_20.edf`:

$$\underbrace{1,800.0\text{ s}}_{\text{Target Preictal Horizon}} = \underbrace{1,230.0\text{ s}}_{\substack{\texttt{chb01\_20.edf}\text{ Tail}\\[1433.0\text{s} \,..\, 2663.0\text{s}]\\(07:09:13 \text{ – } 07:29:43)}} + \underbrace{243.0\text{ s}}_{\substack{\text{Unrecorded Physical Gap}\\(07:29:43 \text{ – } 07:33:46)}} + \underbrace{327.0\text{ s}}_{\substack{\texttt{chb01\_21.edf}\text{ Head}\\[0.0\text{s} \,..\, 327.0\text{s}]\\(07:33:46 \text{ – } 07:39:13)}}$$

- **Under Protocol `A0` (`file_local_reference` / `pipeline_3e_v17` Module 3):**
  - `chb01_20.edf` has `file_seizures = []`, so **every single window in `chb01_20.edf` (`531` windows, including the `246` true preictal windows in `[1433s..2663s]`) is labeled pure interictal (`y = 0.0`)**!
  - Furthermore, under file-level LOSO (`A0`), when `chb01_21.edf` is held out as `outer_test`, `chb01_20.edf` is placed into `fit_train` / `inner_validation` / `calibration` with false `y = 0.0` labels—teaching the network to suppress preictal patterns occurring `5–30 min` before `chb01_evt_06` while leaving `chb01_21.edf` with only **`52` early-warning windows (`267.0 s` after subtracting `60.0 s` SPH)** (`14.90%` of the ideal `349` early-warning windows)!
- **Under Protocol `A1` (`timeline_cross_file`, Gap-Preserving):**
  - Windows are sliced strictly inside `chb01_20.edf` and strictly inside `chb01_21.edf` (**zero cross-gap `np.concatenate`, zero windows spanning `[07:29:43, 07:33:46]`**), while `TTS = 71,779.0 - window_patient_end_s` is evaluated on the true patient clock.
  - `chb01_20.edf` contributes **`246` early-warning windows** (`TTS` in `[248.0 s, 1,799.0 s]`), raising `chb01_evt_06` from **`52` to `298` early-warning windows (`85.39%` coverage, `+473%` increase)** and binding `{chb01_20.edf, chb01_21.edf}` into an atomic LOSO dependency unit so `chb01_20.edf` never leaks into training when testing `chb01_evt_06`.
- **Why Raw Signal Concatenation (`np.concatenate`) Across `243 s` Is Forbidden:**
  1. Injects a step voltage discontinuity at sample `681,728`, causing IIR/FIR ringing across broadband and 5-band filters.
  2. Compresses wall-clock time by `243.0 s`, falsifying `TTS` (`13.5%` urgency target error at `SOP = 1800 s`) and corrupting 60-second `DualThresholdVoter` hysteresis integration and refractory timers across a `4m 03s` blackout.

Diagram: [chb01_20_21_gap_and_preictal_anatomy.png](file:///E:/Predict-seizure/artifacts/phase01/figures/chb01_20_21_gap_and_preictal_anatomy.png).

---

## 3. All 7 Seizure Events: Chronology, Proximity & Systemic In-File Truncation (`Task P01.06`)

### 3.1 Master 7-Seizure Event Catalog ([chb01_seizure_events.csv](file:///E:/Predict-seizure/data_manifests/chb01_seizure_events.csv))

| Event ID | Record ID | EDF Filename | Segment | File Onset–Offset (s) | Seizure Dur (s) | Patient Onset–Offset (s) | Prev File Gap (s) | Offset-to-Onset ISI From Prev Seizure | In-File Pre-Onset History | Full `1800s` In-File (`A0`)? |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chb01_evt_01` | `chb01_rec_003` | `chb01_03.edf` | `seg_001` | `2996 – 3036` | `40.0` | `10,206 – 10,246` | `7.0` | — (First seizure; `2.84 h` from `chb01_01` start) | `2,996.0 s` | **Yes** (`< 3000s` by `4s`) |
| `chb01_evt_02` | `chb01_rec_004` | `chb01_04.edf` | `seg_001` | `1467 – 1494` | `27.0` | `12,285 – 12,312` | `8.0` | **`2,039.0 s` (`33m 59s`)** | **`1,467.0 s`** | **NO (`-333 s` deficit)** |
| `chb01_evt_03` | `chb01_rec_015` | `chb01_15.edf` | `seg_001` | `1732 – 1772` | `40.0` | `52,242 – 52,282` | `7.0` | `39,930.0 s` (`11h 05m 30s`) | **`1,732.0 s`** | **NO (`-68 s` deficit)** |
| `chb01_evt_04` | `chb01_rec_016` | `chb01_16.edf` | `seg_001` | `1015 – 1066` | `51.0` | `55,132 – 55,183` | `7.0` | **`2,850.0 s` (`47m 30s`)** | **`1,015.0 s`** | **NO (`-785 s` deficit)** |
| `chb01_evt_05` | `chb01_rec_018` | `chb01_18.edf` | `seg_001` | `1720 – 1810` | `90.0` | `63,052 – 63,142` | `7.0` | `7,869.0 s` (`2h 11m 09s`) | **`1,720.0 s`** | **NO (`-80 s` deficit)** |
| `chb01_evt_06` | `chb01_rec_021` | `chb01_21.edf` | `seg_002` | `327 – 420` | `93.0` | `71,779 – 71,872` | **`243.0`** | `8,637.0 s` (`2h 23m 57s`) | **`327.0 s`** | **NO (`-1,473 s` deficit)** |
| `chb01_evt_07` | `chb01_rec_026` | `chb01_26.edf` | `seg_002` | `1862 – 1963` | `101.0` | `91,350 – 91,451` | `8.0` | `19,478.0 s` (`5h 24m 38s`) | `1,862.0 s` | **Yes** (`< 2400s` by `538s`) |

### 3.2 Critical Scientific Findings Across All 7 Events
1. **In-File Preictal Truncation (`A0`) Affects 5 of 7 Events at `SOP = 1800 s` (and 7 of 7 at `SOP = 3000 s`):**
   - Focusing solely on `chb01_21.edf` (`327 s`) understates the defect in file-local labeling (`A0`). At `SOP = 1800 s`, **five** events (`chb01_04.edf` [`1467 s`], `chb01_15.edf` [`1732 s`], `chb01_16.edf` [`1015 s`], `chb01_18.edf` [`1720 s`], and `chb01_21.edf` [`327 s`]) lose preictal history (`496` early-warning windows lost across `chb01_03.edf`, `chb01_14.edf`, `chb01_15.edf`, `chb01_17.edf`, and `chb01_20.edf`, mislabeled as `y = 0.0` interictal under `A0`).
   - At `SOP = 2400 s`, **6 of 7** seizures spill into the preceding EDF (`1,104` early-warning windows lost under `A0`).
   - At `SOP = 3000 s` (`50 min`, the maximum `Adaptive SOP` candidate in `pipeline_3e_v17` line 106), **all 7 of 7 seizures (`100%`)** lack a complete in-file horizon (`1,648` early-warning windows lost under `A0`).
2. **Inter-Seizure Clustering & Postictal/Ictal Collisions (`chb01_03 -> 04` and `chb01_15 -> 16`):**
   - **`chb01_evt_01` (`chb01_03.edf`) $\to$ `chb01_evt_02` (`chb01_04.edf`):** Separated by `2,039.0 s` (`33m 59s`) offset-to-onset (`1,919.0 s` after `evt_01`'s `120 s` postictal exclusion ends at `3,156 s` in `chb01_03.edf`).
     * For `SOP = 1800 s`, `evt_02`'s cross-file preictal span starts at `t = 3,275.0 s` inside `chb01_03.edf` (`119.0 s` *after* `evt_01`'s postictal zone ends), yielding **`0.0 s` collision** (`346/349` early-warning windows, losing only `3` boundary windows across the `8.0 s` file rotation gap) while sharing `chb01_03.edf` with `evt_01`.
     * For `SOP = 2400 s` and `SOP = 3000 s`, `evt_02`'s lookback exceeds `1,919.0 s` and **collides directly with `evt_01`'s `120.0 s` postictal zone and `40.0 s` ictal zone** (where ictal/postictal exclusion `label = -1.0` and `evt_01`'s own pre-onset windows take strict precedence), capping `evt_02` at **`367` early-warning windows** (`1,919 s` physical ceiling).
   - **`chb01_evt_03` (`chb01_15.edf`) $\to$ `chb01_evt_04` (`chb01_16.edf`):** Separated by `2,850.0 s` (`47m 30s`) offset-to-onset (`2,730.0 s` post-exclusion buffer).
     * For `SOP in {1200, 1800, 2400} s`, `evt_04` cleanly recovers `178 s`, `778 s`, and `1,378 s` from the tail of `chb01_15.edf` with **`0.0 s` postictal collision**, sharing `chb01_15.edf` with `evt_03`.
     * For `SOP = 3000 s`, `evt_04` collides with `evt_03`'s `120.0 s` postictal and `40.0 s` ictal zones, capping `evt_04` at **`530` early-warning windows** (`89.98%` of `589`).
3. **Lead-Seizure Status Documentation:**
   - Under `T_lead = 30 min` (`1,800 s`), **all `7 / 7` events** exceed `30 min` from the prior seizure offset (`min ISI = 2,039 s`).
   - Under strict `T_lead = 4 h` (`14,400 s`, used in some EPILEPSIAE/Kuhlmann protocols), only **3 events** (`chb01_evt_01`, `chb01_evt_03`, `chb01_evt_07`) are lead seizures while `evt_02` (`34.0 m`), `evt_04` (`47.5 m`), `evt_05` (`2.19 h`), and `evt_06` (`2.40 h`) are cluster follow-ons. Per project scope constraints, **all 7 annotated seizures are retained and evaluated**.

---

## 4. Multi-SOP Preictal Coverage Matrix (`[600, 900, 1200, 1800, 2400, 3000] s`, `SPH = 60 s`)

Visual heatmap: [chb01_seizure_coverage_7events_x_6sops.png](file:///E:/Predict-seizure/artifacts/phase01/figures/chb01_seizure_coverage_7events_x_6sops.png).

### 4.1 Early-Warning Eligible Window Counts (`60 s <= TTS <= SOP`, `window_s = 10 s`, `step_s = 5 s`)
*(Note: Every event additionally has exactly **`12` SPH windows** in `0 <= TTS < 60 s`, totaling `84` SPH windows across all 7 events for every SOP and both protocols.)*

| Event (`EDF File`, Onset) | Protocol | `SOP=600` (Ideal `109`) | `SOP=900` (Ideal `169`) | `SOP=1200` (Ideal `229`) | `SOP=1800` (Ideal `349`) | `SOP=2400` (Ideal `469`) | `SOP=3000` (Ideal `589`) | `A1` Contributing EDF Files @ `SOP=1800s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`chb01_evt_01`** (`chb01_03.edf`, `2996s`) | `A0` | `108` (`99.1%`) | `168` (`99.4%`) | `228` (`99.6%`) | `348` (`99.7%`) | `468` (`99.8%`) | `586` (`99.5%`) | `chb01_03.edf` |
| **`chb01_evt_01`** (`chb01_03.edf`, `2996s`) | `A1` | `108` (`99.1%`) | `168` (`99.4%`) | `228` (`99.6%`) | `348` (`99.7%`) | `468` (`99.8%`) | `586` (`99.5%`) | `chb01_03.edf` |
| **`chb01_evt_02`** (`chb01_04.edf`, `1467s`) | `A0` | `108` (`99.1%`) | `168` (`99.4%`) | `228` (`99.6%`) | **`280` (`80.2%`)** | **`280` (`59.7%`)** | **`280` (`47.5%`)** | — (file-local only) |
| **`chb01_evt_02`** (`chb01_04.edf`, `1467s`) | `A1` | `108` (`99.1%`) | `168` (`99.4%`) | `228` (`99.6%`) | **`346` (`99.1%`)** | **`367`* (`78.3%`)** | **`367`* (`62.3%`)** | `chb01_03.edf`, `chb01_04.edf` |
| **`chb01_evt_03`** (`chb01_15.edf`, `1732s`) | `A0` | `108` (`99.1%`) | `168` (`99.4%`) | `228` (`99.6%`) | **`333` (`95.4%`)** | **`333` (`71.0%`)** | **`333` (`56.5%`)** | — (file-local only) |
| **`chb01_evt_03`** (`chb01_15.edf`, `1732s`) | `A1` | `108` (`99.1%`) | `168` (`99.4%`) | `228` (`99.6%`) | **`346` (`99.1%`)** | **`466` (`99.4%`)** | **`586` (`99.5%`)** | `chb01_14.edf`, `chb01_15.edf` |
| **`chb01_evt_04`** (`chb01_16.edf`, `1015s`) | `A0` | `109` (`100%`) | `169` (`100%`) | **`190` (`83.0%`)** | **`190` (`54.4%`)** | **`190` (`40.5%`)** | **`190` (`32.3%`)** | — (file-local only) |
| **`chb01_evt_04`** (`chb01_16.edf`, `1015s`) | `A1` | `109` (`100%`) | `169` (`100%`) | **`226` (`98.7%`)** | **`346` (`99.1%`)** | **`466` (`99.4%`)** | **`530`* (`90.0%`)** | `chb01_15.edf`, `chb01_16.edf` |
| **`chb01_evt_05`** (`chb01_18.edf`, `1720s`) | `A0` | `109` (`100%`) | `169` (`100%`) | `229` (`100%`) | **`331` (`94.8%`)** | **`331` (`70.6%`)** | **`331` (`56.2%`)** | — (file-local only) |
| **`chb01_evt_05`** (`chb01_18.edf`, `1720s`) | `A1` | `109` (`100%`) | `169` (`100%`) | `229` (`100%`) | **`346` (`99.1%`)** | **`466` (`99.4%`)** | **`586` (`99.5%`)** | `chb01_17.edf`, `chb01_18.edf` |
| **`chb01_evt_06`** (`chb01_21.edf`, `327s`) | `A0` | **`52` (`47.7%`)** | **`52` (`30.8%`)** | **`52` (`22.7%`)** | **`52` (`14.9%`)** | **`52` (`11.1%`)** | **`52` (`8.8%`)** | — (file-local only) |
| **`chb01_evt_06`** (`chb01_21.edf`, `327s`) | `A1` | **`58`g (`53.2%`)** | **`118`g (`69.8%`)** | **`178`g (`77.7%`)** | **`298`g (`85.4%`)** | **`418`g (`89.1%`)** | **`538`g (`91.3%`)** | `chb01_20.edf`, `chb01_21.edf` |
| **`chb01_evt_07`** (`chb01_26.edf`, `1862s`) | `A0` | `108` (`99.1%`) | `168` (`99.4%`) | `228` (`99.6%`) | `348` (`99.7%`) | **`359` (`76.5%`)** | **`359` (`61.0%`)** | `chb01_26.edf` |
| **`chb01_evt_07`** (`chb01_26.edf`, `1862s`) | `A1` | `108` (`99.1%`) | `168` (`99.4%`) | `228` (`99.6%`) | `348` (`99.7%`) | **`466` (`99.4%`)** | **`586` (`99.5%`)** | `chb01_26.edf` (`+chb01_25` @ $\ge 2400\text{s}$) |

*\*`evt_02` @ `2400s/3000s` and `evt_04` @ `3000s` collide with the preceding seizure's `120 s` postictal and `40 s` ictal zones. `g` = bounded by the `243 s` physical gap between `chb01_20.edf` and `chb01_21.edf` (`missing_gap_in_sop_s = 243.0 s`).*

### 4.2 Full 42-EDF Cohort Window Totals Across Candidate SOPs (`29,155` Total / `28,887` Valid Windows)

Across all 42 EDFs (`window_s = 10.0 s`, `step_s = 5.0 s`), every SOP shares identical total window count (**`29,155`**), excluded ictal count (**`100`**), excluded postictal count (**`168`**, total excluded = **`268`**), valid window count (**`28,887`**), and SPH window count (**`84`**):

| Candidate `SOP` (s) | `A0` Early-Warning (`preictal`) | `A0` Positive (`preictal+sph`) | `A0` Interictal (`y=0`) | `A1` Early-Warning (`preictal`) | `A1` Positive (`preictal+sph`) | `A1` Interictal (`y=0`) | Preictal Windows Recovered by `A1` (`A1 - A0`) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`600`** (`10 min`) | `702` | `786` (`2.72%`) | `28,101` | `708` | `792` (`2.74%`) | `28,095` | **`+6`** (`chb01_20`) |
| **`900`** (`15 min`) | `1,062` | `1,146` (`3.97%`) | `27,741` | `1,128` | `1,212` (`4.20%`) | `27,675` | **`+66`** (`chb01_20`) |
| **`1200`** (`20 min`) | `1,383` | `1,467` (`5.08%`) | `27,420` | `1,545` | `1,629` (`5.64%`) | `27,258` | **`+162`** (`chb01_15, 20`) |
| **`1800`** (`30 min`, Primary) | **`1,882`** | **`1,966` (`6.81%`)** | **`26,921`** | **`2,378`** | **`2,462` (`8.52%`)** | **`26,425`** | **`+496` (`+26.35%` EW)** |
| **`2400`** (`40 min`) | `2,013` | `2,097` (`7.26%`) | `26,790` | `3,117` | `3,201` (`11.08%`) | `25,686` | **`+1,104` (`+54.84%` EW)** |
| **`3000`** (`50 min`) | `2,131` | `2,215` (`7.67%`) | `26,672` | `3,779` | `3,863` (`13.37%`) | `25,024` | **`+1,648` (`+77.33%` EW)** |

---

## 5. Validated Split Manifests (`A0` vs `A1` at `SOP = 1800 s`, `split_seed = 42`, `Task P01.08`)

Both split protocols enforce strict 4-way record-level and window-level disjointness (`fit_train`, `inner_validation`, `calibration`, `outer_test`), verified with **0 errors and 0 warnings** by `scripts/validate_manifest.py`:

1. **Protocol `A0` ([chb01_split_manifest_A0.json](file:///E:/Predict-seizure/artifacts/phase01/chb01_split_manifest_A0.json)) — 7-Fold File-Level LOSO Reference:**
   - Reproduces file-local event independence (`7` folds, `1` seizure file per `outer_test` + `5` pure interictal files = `6` test EDFs/fold; `1` seizure file + `5` pure interictal files in `calibration` = `6` calib EDFs/fold; `4` seizure files + `21` pure interictal files in `fit_train` = `25` fit EDFs/fold; `1` seizure file + `4` pure interictal files in `inner_validation` = `5` val EDFs/fold).
   - Retained strictly as a controlled historical baseline comparison (`A0`), because file-local labeling silently mislabels `496` genuine preictal windows in prior contiguous files as `y = 0.0`.
2. **Protocol `A1` ([chb01_split_manifest_A1.json](file:///E:/Predict-seizure/artifacts/phase01/chb01_split_manifest_A1.json)) — 5-Fold Event-Dependency-Grouped LOSO (Leakage-Free Cross-File Protocol):**
   - Union-Find over event-to-record dependencies at `SOP = 1800 s` binds every prior EDF carrying cross-file preictal windows to its target seizure, yielding **5 pairwise-disjoint atomic event-dependency groups** (`10` event-bound EDFs + `32` pure interictal EDFs = `42` EDFs):
     * **`chb01_A1_grp_01` (Merged `{chb01_evt_01, chb01_evt_02}`):** `{chb01_03.edf, chb01_04.edf}` (`chb01_03.edf` hosts `evt_01` AND `325 s` of `evt_02` preictal windows).
     * **`chb01_A1_grp_02` (Merged `{chb01_evt_03, chb01_evt_04}`):** `{chb01_14.edf, chb01_15.edf, chb01_16.edf}` (`chb01_14.edf` hosts `61 s` of `evt_03` preictal; `chb01_15.edf` hosts `evt_03` AND `778 s` of `evt_04` preictal).
     * **`chb01_A1_grp_03` (`{chb01_evt_05}`):** `{chb01_17.edf, chb01_18.edf}` (`chb01_17.edf` hosts `73 s` of `evt_05` preictal).
     * **`chb01_A1_grp_04` (`{chb01_evt_06}`):** `{chb01_20.edf, chb01_21.edf}` (`chb01_20.edf` hosts `1,230 s` / `246` windows of `evt_06` preictal across the `243 s` gap).
     * **`chb01_A1_grp_05` (`{chb01_evt_07}`):** `{chb01_26.edf}` (`1,862 s` in-file pre-onset $\ge 1,800 s$, self-contained at `SOP = 1800 s`).
   - Across all 5 folds, every single seizure (`7 / 7`) is evaluated exactly once in `outer_test` (`2 + 2 + 1 + 1 + 1 = 7` events) with **zero cross-file preictal leakage** into `fit_train`, `inner_validation`, or `calibration` (`VERIFIED`).

---

## 6. References

1. Maiwald T, Winterhalder M, Aschenbrenner-Scheibe R, Voss HU, Schulze-Bonhage A, Timmer J. Comparison of three nonlinear seizure prediction methods by means of the seizure prediction characteristic. *Physica D*. 2004;194(3–4):357–368. DOI: `10.1016/j.physd.2004.02.013`. (`VERIFIED`)
2. Snyder DE, Echauz J, Grimes DB, Litt B. The statistics of a practical seizure warning system. *Journal of Neural Engineering*. 2008;5(4):392–401. DOI: `10.1088/1741-2560/5/4/004`. (`VERIFIED`)
3. Kuhlmann L, Lehnertz K, Richardson MP, Schelter B, Zaveri HP. Seizure prediction — ready for a new era. *Nature Reviews Neurology*. 2018;14(10):618–630. DOI: `10.1038/s41582-018-0055-2`. (`VERIFIED`)
