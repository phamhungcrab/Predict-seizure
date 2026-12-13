# REVIEW_FOR_CHATGPT.md — Single Entry-Point Technical Review (`Phase 01–06`)

> **Repository:** `https://github.com/phamhungcrab/Predict-seizure` *(fork; `upstream` PND1605 strictly untouched)*  
> **Published Branches:** `main` & `research/chb01` *(100% relative GitHub links work identically on both branches)*  
> **Commit Lineage:**  
> - Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 / 03.1 `cf08c09` $\to$ Phase 04 `54e20eb` $\to$ Phase 04.1 `c09c400` $\to$ Phase 05 `cee78b5` $\to$ Phase 05.1 `89132a9b11a5655765b93afc8d29e52acb1b3feb`  
> - **Phase 06 Wave 1 Core Branch B Causal DSP & Streaming SHA:** `e60a9636b01dc75d727fba983f9b77dca277ab49` (`e60a963`)  
> - **Phase 06 Wave 2.1B Optimization & Clean Colab `Tesla T4` Executed SHA:** **`86c6e5e23fb6759e17bf822855cb6e7cccded00e`** (`86c6e5e`)  
> **Active Phase:** **Phase 06 / 06 — Branch B Zero-Lookahead Causal EEG, Matched A/B Experiments (`110` Stage-1 Folds + Stage-2 Streaming), `batch_size=1` Real-Time Latency, Full `40.55 h` Zero-Oracle Replay & Chronological Walk-Forward**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 06 milestones `P06-A`–`P06-L` independently verified; **`0` tasks marked `ACCEPTED`** pending user & ChatGPT sign-off)*  
> **Immutable Legacy & Historical Preservation:** `pipeline_3e_v17` blob SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**), root `README.md`, `requirements.txt`, `AGENTS.md`, `.agents/` (**untouched**), and all historical Phase 01–05.1 artifacts (**untouched**).  
> **Primary `32.985 TB` Google Drive Mirror:** `5,968` Phase 06 files (`39.9982 GiB`, incl. `7` Branch B causal caches = `1,015` files / `38.2536 GiB`); `0` active Colab sessions remaining.  
> **Clinical & Epistemic Boundary:** Strictly retrospective single-patient biomedical EEG research software — **NOT** a certified medical device, clinical alarm, or diagnostic tool. All multi-suite event totals across Phases 05–06 are **repeated evaluations of the SAME `7` physical `chb01` seizures**, NOT independent seizures, and do NOT constitute untouched prospective clinical validation.

---

## 1. Phase 06 Core Scientific Resolution (`P06-A`–`P06-E`, `VERIFIED` + `DERIVED`)

1. **Exact Look-Ahead Math & 16-Stage Audit (`P06-A`, [`p06_a_lookahead_audit_and_filter_math.json`](../artifacts/phase06/p06_a_lookahead_audit_and_filter_math.json)):**
   - On `mne==1.13.2` / `scipy==1.18.1` (`256 Hz`), `mne.filter.filter_data(0.5–70 Hz, phase="zero")` alone uses `1,691` taps (`845` future samples = **`3.30078125 s`** one-sided; `6.6015625 s` full span) and `mne.filter.notch_filter([50, 60] Hz, phase="zero")` also uses `1,691` taps (`845` future samples = **`3.30078125 s`**). Cascading bandpass $\to$ notch (`pipeline_3e_v17:L228–229`, `dsp_parity.py:L149–166`) yields exact **`3,381` taps** (`err = 6.66e-16`), leaking **`1,690` future samples = `6.6015625 s`** past `t_decision`.
   - True decision-time future leakage in Branch A lives strictly in **Stages 2–3** (full-EDF zero-phase BP+Notch) and **Stage 16** (pre-inference oracle ictal/postictal removal), whereas Stages 4, 5, 9, and 10 are window-internal (`0.0 s` past `t_decision` for a scalar decision at window end). `scipy.signal.decimate(..., q=2, ftype="fir", zero_phase=True)` (`41` taps) exhibits a half-band even-index trap (`1.91e-17`) hiding **`74.219 ms`** (`9` samples @ `128 Hz`, `6.55%` pre-energy) of odd-index pre-ringing vs exact **`0.0`** for causal polyphase FIR decimation.
   - *Adversarial Reconciliation:* `P06-B`'s matched-magnitude control factored 50 Hz & 60 Hz notches into separate `1,691`-tap stages (`5,073` min-phase FIR taps paired with a `5,071`-tap / `9.9023 s` analytical reference), while actual Branch A runtime (`P06-A` & `P06-D`) uses the 2-stage `3,381`-tap (`6.6015625 s`) MNE cascade.
2. **Three-Filter Families, 41 Physical Gaps & Real 5-EDF Perturbation Proofs (`P06-B/C/D/E`, [`p06_b_c_d_e_causal_dsp_perturbation_and_cache_receipt.json`](../artifacts/phase06/p06_b_c_d_e_causal_dsp_perturbation_and_cache_receipt.json)):**
   - **Primary Causal SOS IIR (`6` sections, BIBO max pole `0.99535`):** `240 / 240 dB` notch attenuation, `5.65–58.25 ms` passband group delay (`6.85 ms` @ `10 Hz`), `3.6875 s` 99% step settling; **Min-Phase Matched-Mag FIR (`5,073` taps):** `0.0480 dB` ripple matching Branch A (`0.0481 dB`), `55.95 / 56.81 dB` notches, `6.62–27.01 ms` GD, `3.4766 s` step settling.
   - **`P06-C`:** All **`41 / 41`** file transitions across `42` `chb01` EDFs have physical gaps **`> 0.050 s`** (`41` mandatory resets, `0` carry transitions).
   - **`P06-D`:** Across `5` real EDFs (`chb01_03, 04, 15, 21, 26`) × `4` perturbations, Branch A leaks up to `969.68 uV` across `6.601562 s` pre-cutoff while **ALL Branch B pre-cutoff DSP/feature/EWMA/logit/Firing-Power/alarm diffs, chunk-size invariances (`1, 32, 128, 256, 333`), and mid-stream resumes are exact `0.0`**; `6 / 6` forbidden oracle keys raise `NoOracleViolationError`.
   - **`P06-E`:** `7` Branch B cache layers (`1,015` files, `294/294` `.meta.json`, `38.2536 GiB`) built on Colab CPU and verified on `32.985 TB` Drive.

---

## 2. Matched Stage-1 A/B (`110` Folds), Stage-2 Streaming & Chronological Walk-Forward (`P06-F/G/H/J`)

All `3`-seed `Mean ± SD` entries use **population SD (`ddof = 0`)** over seeds `42, 123, 2026` (`36.7014 h` interictal / `40.1208 h` monitored on `A1` `5/5` folds). Every table separates step-wise `AP` from trapezoidal `PR-AUC` and mean-fold from pooled OOF ranking:

| Suite / Experiment (`A1` `5/5`, `APT`) | `TP` (`Sens %`) | `FAR/h` (`TIW %`) | Med `WT (s)` | Mean Fold `ROC` | Mean Fold `AP` (`Trap PR`) | Pooled OOF `ROC` | Pooled OOF `AP` (`Trap PR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot `M4_A1 -> B1` (`seed=42`)** | `5/7` (`71.43%`) | `0.3270` (`2.40%`) | `837.0` | `0.8755` | `0.3256` (`0.3244`) | — | — |
| **Zero-Shot `SR1_A -> B2` (`seed=42`)** | `5/7` (`71.43%`) | `0.3815` (`5.40%`) | `772.0` | `0.8885` | `0.3560` (`0.3547`) | — | — |
| **Zero-Shot `ABL3_A -> B3` (`seed=42`)** | **`6/7` (`85.71%`)** | `0.4087` (`2.93%`) | `1161.5` | `0.8498` | `0.3137` (`0.3123`) | — | — |
| **Pair 1 (`3`-seed): `M4_A1` (A) vs `B1` (B)** | `61.90±13.5%` vs `57.14±11.7%` | `0.3724` vs `0.3724` (`5.54%` vs **`2.94%`**) | — | `0.8808` vs `0.8764` | `0.3040` (`0.3029`) vs `0.2913` (`0.2902`) | `0.8457` vs `0.8271` | `0.2781` vs `0.2783` |
| **Pair 2 (`3`-seed): `SR1_A` (A) vs `B2` (B)** | `66.67±6.7%` vs `57.14±11.7%` | `0.4087` vs **`0.3542`** (`3.83%` vs `3.65%`) | — | `0.8859` vs `0.8822` | `0.3381` (`0.3368`) vs `0.3083` (`0.3071`) | `0.8451` vs **`0.8598`** | `0.3083` vs `0.2817` |
| **Pair 3 (`3`-seed): `ABL3_A` (A) vs `B3` (B)** | `61.90±24.3%` vs `57.14±0.0%` | `0.2816` vs `0.4087` (`5.19%` vs `5.37%`) | — | `0.8437` vs `0.8357` | `0.2534` (`0.2520`) vs `0.2447` (`0.2435`) | `0.8320` vs `0.8262` | `0.2462` vs `0.2357` |
| **Control (`seed=42`): `B2_minphase_fir` vs `B2_sos`** | `5/7` vs `5/7` | **`0.3270`** *(fold mean `0.3265`)* vs `0.3542` | `767` vs `777` | `0.8826` vs **`0.8921`** | `0.2942` vs **`0.3620`** (`0.3609`) | `0.8712` vs `0.8698` | `0.2964` vs **`0.3333`** |
| **Stage-2 `B2_S2` (`128 Hz` ViT, 0-Ent, EWMA)** | **`7/7` (`100.0%`, `[59.0, 100]`)** | **`0.5722*` (`2.95%`)** | `952.0` | `0.8533` | `0.3153` (`0.3139`) | `0.8371` | `0.3127` (`0.3123`) |
| **Stage-2 `B3_S2` (`128 Hz` 5B Causal TCN+EWMA)** | `4/7` (`57.14%`) | `0.3815` (`2.94%`) | `361.0` | `0.8090` | `0.2340` (`0.2327`) | `0.8077` | `0.2289` (`0.2286`) |
| **Walk-Forward `WF_B2` (`3` future sz, `0.0 h` leak)** | **`3/3` (`100.0%`, `[29.2, 100]`)** | `0.8296` (`11.73%`, `p_Pois=0.0360`) | `787.0` | `0.7076` | `0.2960` (`0.2949`) | `0.8426` | `0.2768` (`0.2761`) |
| **Walk-Forward `WF_B3` (`3` future sz, `0.0 h` leak)** | `3/3` (`100.0%`, `[29.2, 100]`) | `1.1352` (`38.50%`, `p_Pois=0.0753`) | `947.0` | `0.6315` | `0.1726` (`0.1715`) | `0.6586` | `0.0834` (`0.0831`) |

- **Key Scientific Findings & Honest Boundary Disclosures:**
  - **`*` `B2_S2` Target Disclosure:** `B2_S2` reaches `7/7 (100.0%)` at `TIW = 2.95%` (`Snyder p_Pois = 4.81e-5`, `p_TIW = 1.93e-11`), **but `FAR/h = 0.5722` (`21 FA`) exceeds the `<= 0.50/h` target by `+0.0722/h`** (`dev_pooled` lowers it to `5/7`, `FAR 0.2180/h`, `TIW 0.64%`).
  - **`P06-H` Online Thresholding:** `PastOnlyAdaptiveThresholdController` achieves `7/7` across all `5/5` suites at unacceptable `FAR/h = 1.01–1.53/h` (`TIW 16.1%–25.6%`); `dev_pooled` cuts `FAR/h` to `0.16–0.30/h` (`TIW 0.60%–1.18%`) at `3/7–5/7`.
  - **`LTT` Abstention (`alpha=0.03, delta=0.10`):** **`100%` abstained (`0/7`)** across all `110` Stage-1 + Stage-2 + walk-forward folds (`~24–33` blocks `< B_min = 76`).
  - **Walk-Forward Separation (`P06-J`):** Evaluates only `3/7` future seizures (`evt_05..07`, `4/7` warm-up `evt_01..04`, `0.0 h` future dev data) — kept strictly separate from headline `N = 7` `A1` LOSO.

---

## 3. Real-Time `batch_size=1` Latency, `40.55 h` Replay, GPU Repro & Independent Verification (`P06-I/K/L`)

- **`P06-I` Real-Time `batch_size = 1` Latency (`20/20` Runs, `0` Misses vs `5,000 ms`, `VRAM <= 11.28 MiB`):**
  - Colab CPU (`med / p99 ms`): `B1` `83.25 / 90.53`, `B2` `84.50 / 93.27`, **`B2_no_ent` `8.31 / 14.32`** (`10.17x` speedup), `B3` `36.13 / 56.06`.
  - Colab `Tesla T4` GPU (`med / p99 ms`): `B1` **`56.16 / 75.03`** *(exact JSON!)*, `B2` `95.14 / 113.08`, **`B2_no_ent` `12.11 / 22.60`**, `B3` `18.22 / 29.17`, `B3_S2` `26.33 / 44.24`.
  - Windows CPU (30-win smoke): `B2_no_ent` **`9.79 / 15.45`**, `B3` `30.39 / 44.72`. `CausalIncrementalTCNStreamer` achieves `1.658x` CPU speedup (`12.00 -> 7.24 ms`, `max_abs_diff = 2.38e-7`).
  - **Full `40.55 h` (`42` EDFs, `29,155` decisions, `0` oracle fields) Chronological Replay:** **`437.65 s` (`333.58x` real-time)**, `med 13.27 ms`, `p99 23.68 ms`, `max 314.87 ms`, **`0 / 29,155` misses**, `41` gap resets.
- **Wave 2.1B Zero-Drift Speedups (`86c6e5e`):** Opt 1 `SharedRecordTensorCache` `1,032.36x` (`0.0`), Opt 2 vectorized streaming `1.88x`/`1.13x` (`0.0`), Opt 3 `_foreach_norm` `2.15x` / `TrainingEngine` `6.82x` (`0.0` weights), Opt 4 Numba `prange` entropy `3.40x` (`0.0`) & `--in-process` suite `5.36x` (`0.0`).
- **`P06-K` & `P06-L`:** `B2` & `B3` 2-run GPU determinism (`0.0`), step-15 interrupt/resume (`0.0`, **explicitly noting `local_checkpoints_deleted_and_drive_only_restored: false`** — verified on local Colab SSD rather than destructive local-wipe Drive-only restore), GPU mid-stream resume (`10` decisions, `0.0`), and live `colab/06_branch_b_causal_streaming.ipynb` **`4 / 4` workflow modes `PASS` (`122.48 s`, SHA `eb117e1a1314`)**.
- **Independent Adversarial Verification (`lead-verifier`, [`independent_verification_receipt.json`](../artifacts/phase06/independent_verification_receipt.json)):**
  - **Zero-`src.*`-Import Recalculation:** **`1,490` invariants PASS** (`1,452` exact `max_abs_diff = 1.776e-15` [`1,432` clinical/stat `5.551e-17`] + `38` rounded `0.0`), `6/6` SHA-256 sidecars match, `4/4` PNG figures visually verified (`fig04` includes `[RETROSPECTIVE EVALUATION OVERLAY]`).
  - **3 Minor Interim-Prose Discrepancies Corrected Against Disk JSONs:** (1) `B1` T4 GPU accelerated latency `56.16 / 75.03 ms` (not `55.66 / 74.34`), (2) `B2_minphase_fir` pooled `FAR/h = 0.3270` vs unweighted fold mean `0.3265`, (3) `P06-K` `local_checkpoints_deleted_and_drive_only_restored = false` honestly disclosed.
  - **Quality Gates:** Full regression `pytest tests -v`: **`140 / 140` PASSED (`2,327.80 s`, `21` Phase 06 + `119` Phase 01–05.1, `0` failed, `0` skipped)**; `eeg_ai_audit.py`: **`0` err / `0` warn** (`src/ 51`, `scripts/ 23`, `tests/ 24`); `paper_citation_audit.py`: **`85` DOIs, `16` arXiv, `85` PMID/PMC, `0` placeholders**; `colab.exe sessions`: **`0` active**.

---

## 4. Complete Relative Navigation Index (`100%` GitHub-Native Links)

- **Master Capstone Reports, Specs & Governance:** [docs/PHASE06_REPORT.md](PHASE06_REPORT.md) | [PROJECT_SPEC.md](../PROJECT_SPEC.md) | [PROJECT_STATE.md](../PROJECT_STATE.md) | [docs/RESEARCH_REFERENCES.md](RESEARCH_REFERENCES.md) | [docs/PHASE05_REPORT.md](PHASE05_REPORT.md) | [docs/PHASE04_REPORT.md](PHASE04_REPORT.md) | [docs/PHASE03_REPORT.md](PHASE03_REPORT.md) | [docs/PHASE02_REPORT.md](PHASE02_REPORT.md) | [docs/PHASE01_REPORT.md](PHASE01_REPORT.md)
- **Phase 06 Figures (`artifacts/phase06/figures/`):** [Fig 1: Filter Response, Group Delay & Real-EDF Perturbation](../artifacts/phase06/figures/fig01_filter_response_group_delay_and_perturbation.png) | [Fig 2: Matched 3-Seed Branch A vs B Comparison](../artifacts/phase06/figures/fig02_matched_ab_multiseed_comparison.png) | [Fig 3: 14-Stage batch_size=1 Latency Breakdown](../artifacts/phase06/figures/fig03_realtime_batch1_stage_latency_breakdown.png) | [Fig 4: Full 40.55 h Zero-Oracle Streaming Replay](../artifacts/phase06/figures/fig04_streaming_replay_demo_chb01.png)
- **Phase 06 Machine-Readable Evidence (`artifacts/phase06/`):** [independent_verification_receipt.json](../artifacts/phase06/independent_verification_receipt.json) | [p06_a_lookahead_audit_and_filter_math.json](../artifacts/phase06/p06_a_lookahead_audit_and_filter_math.json) | [p06_b_c_d_e_causal_dsp_perturbation_and_cache_receipt.json](../artifacts/phase06/p06_b_c_d_e_causal_dsp_perturbation_and_cache_receipt.json) | [p06_f_stage1_matched_ab_45folds_summary.json](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json) | [p06_g_h_stage2_streaming_and_online_threshold_summary.json](../artifacts/phase06/p06_g_h_stage2_streaming_and_online_threshold_summary.json) | [p06_i_end_to_end_realtime_latency_benchmark.json](../artifacts/phase06/p06_i_end_to_end_realtime_latency_benchmark.json) | [p06_j_chronological_and_pseudoprospective_audit.json](../artifacts/phase06/p06_j_chronological_and_pseudoprospective_audit.json) | [p06_j_k_l_walkforward_repro_and_notebook_receipt.json](../artifacts/phase06/p06_j_k_l_walkforward_repro_and_notebook_receipt.json) | [p06_bottleneck_optimization_benchmark.json](../artifacts/phase06/p06_bottleneck_optimization_benchmark.json)
- **Phase 06 Branch B Configs, Streaming Engine, Notebook & Tests:** [phase06_branch_b_matched_baselines.yaml](../configs/phase06_branch_b_matched_baselines.yaml) | [colab/06_branch_b_causal_streaming.ipynb](../colab/06_branch_b_causal_streaming.ipynb) | [src/streaming/](../src/streaming/__init__.py) | [tests/test_phase06_causal_dsp_and_invariance.py](../tests/test_phase06_causal_dsp_and_invariance.py) | [tests/test_phase06_streaming_no_oracle_and_resume.py](../tests/test_phase06_streaming_no_oracle_and_resume.py) | [tests/test_phase06_bottleneck_optimizations.py](../tests/test_phase06_bottleneck_optimizations.py)
- **Prior Phase Verification Receipts (Untouched):** [Phase 05.1 Receipt](../artifacts/phase05_1/independent_verification_receipt.json) | [Phase 05 Receipt](../artifacts/phase05/independent_verification_receipt.json)
