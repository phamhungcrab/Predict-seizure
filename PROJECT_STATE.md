# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-14  
> **Active Phase:** **Phase 06 / 06 — Branch B Zero-Lookahead Causal EEG, Matched A/B Experiments (`110` Stage-1 Folds + Stage-2 Streaming), `batch_size=1` Real-Time Latency, Full `40.55 h` Zero-Oracle Replay & Expanding Chronological Walk-Forward (`CHB-MIT / chb01`)**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 01–06 milestones independently verified; **`0` tasks marked `ACCEPTED`** pending user & ChatGPT sign-off)*  
> **Clinical Boundary:** Strictly retrospective single-patient biomedical EEG research software — NOT a certified clinical diagnostic, alarm, or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 strictly untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 / 03.1 `cf08c09` $\to$ Phase 04 `54e20eb` $\to$ Phase 04.1 `c09c400` $\to$ Phase 05 `cee78b5` $\to$ Phase 05.1 `89132a9` $\to$ **Phase 06 Wave 1 Core `e60a9636b01dc75d727fba983f9b77dca277ab49`** $\to$ **Wave 2.1B Optimization & Colab `Tesla T4` Executed SHA `86c6e5e23fb6759e17bf822855cb6e7cccded00e`** *(Wave 2/3 artifacts & capstone docs staged on clean working tree pending final coordinator commit)* |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Immutable Baselines (`README.md`, `requirements.txt`, `AGENTS.md`, `.agents/`)** | **Untouched** (`git diff` empty) |
| **Primary `32.985 TB` Google Drive Preservation** | **`5,968` Phase 06 files (`39.9982 GiB`)** mirrored (`7` Branch B causal caches = `1,015` files / `38.2536 GiB`), plus all historical Phase 01–05.1 artifacts untouched |
| **Master Specification & Entry Points** | [PROJECT_SPEC.md](PROJECT_SPEC.md) | [docs/PHASE06_REPORT.md](docs/PHASE06_REPORT.md) | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) | [docs/RESEARCH_REFERENCES.md](docs/RESEARCH_REFERENCES.md) |

---

## 2. Verified Phase 06 Deliverables (`P06-A` through `P06-L`)

- **`P06-A` / `P06-B` Look-Ahead & Three-Filter Math:** Resolved exact MNE BP+Notch cascade (`3,381` taps, **`6.6015625 s`** one-sided look-ahead; `P06-B` 3-stage factored control `5,071`/`5,073` taps reconciled transparently) and `41`-tap FIR decimator odd-index **`74.219 ms`** pre-ringing (`0.0` for causal polyphase FIR). Verified `6`-section causal SOS IIR (`5.65–58.25 ms` GD, `240 dB` notches, max pole `0.99535`) & `5,073`-tap Min-Phase Matched-Mag FIR (`0.0480 dB` ripple).
- **`P06-C` / `P06-D` / `P06-E` Zero-Lookahead & Drive Caches:** Proved `41 / 41` physical recording gaps `> 0.050 s` (`41` resets, `0` carry transitions); exact **`0.0`** pre-cutoff DSP/feature/EWMA/logit/Firing-Power/alarm diffs across `5` real EDFs × `4` perturbations, chunk-size invariance (`1, 32, 128, 256, 333`), and mid-stream resume; `6 / 6` forbidden oracle keys rejected (`NoOracleViolationError`); `7` Branch B cache layers (`1,015` files, `38.2536 GiB`) verified on Drive.
- **`P06-F` Matched Stage-1 A/B (`110` Folds, `ddof = 0`):** Zero-Shot `A -> B` (`15` folds): `M4->B1` `5/7 (FAR 0.3270/h)`, `SR1->B2` `5/7 (0.3815/h)`, `ABL3->B3` `6/7 (0.4087/h)`. Matched `45 vs 45` 3-seed: Mean Fold `ROC` deltas only `-0.0044`, `-0.0037`, `-0.0080`; `B1` halves `TIW` (`2.94%` vs `5.54%`); `B2` cuts `FAR/h` (`0.3542` vs `0.4087/h`). Same-magnitude control (`seed=42`): `B2_sos_iir` beats `B2_minphase_fir` on `Fold AP` (`0.3620` vs `0.2942`) & `OOF AP` (`0.3333` vs `0.2964`), both `5/7` (`FAR 0.3542` vs `0.3270/h`). `LTT` (`alpha=0.03, delta=0.10`): **`100%` abstained (`0/7`)** across all folds.
- **`P06-G` / `P06-H` Stage-2 Streaming & Adaptive Thresholding:** `B2_S2_eeg_vit_zero_entropy_ewma` achieves **`7/7 (100.0%, CI [59.0%, 100.0%])`**, `TIW = 2.95%`, `WT = 952.0 s`, `p_Pois = 4.81e-5` (**explicitly noting `FAR/h = 0.5722 > 0.50/h` target**; `dev_pooled` yields `5/7, FAR 0.2180/h, TIW 0.64%`). `B3_S2` (`4/7, FAR 0.3815/h, TIW 2.94%`) + `CausalIncrementalTCNStreamer` (`1.658x` CPU speedup, `2.38e-7` diff). `PastOnlyAdaptiveThresholdController` hits `7/7` across `5/5` suites at high `FAR/h = 1.01–1.53/h`.
- **`P06-I` Real-Time Latency, `40.55 h` Replay & Wave 2.1B Speedups:** `20 / 20` `batch_size=1` runs achieved **`0` misses vs `5,000 ms`** (`VRAM <= 11.28 MiB`; `B2_no_ent` `8.31 ms` Colab CPU / `12.11 ms` T4 GPU / `9.79 ms` Windows CPU; `B1` T4 GPU **`56.16 / 75.03 ms`**). Full `40.55 h` (`29,155`-decision, `0`-oracle) replay finished in **`437.65 s` (`333.58x` real-time, `med 13.27 ms`, `p99 23.68 ms`, `0` misses, `41` gap resets)**. Wave 2.1B speedups (`0.0` drift): `SharedRecordTensorCache` `1,032.36x`, vectorized streaming `1.88x`, `TrainingEngine` `6.82x`, Numba `prange` entropy `3.40x`, `--in-process` suite `5.36x`.
- **`P06-J` / `P06-K` / `P06-L`:** Supplemental `3`-future-seizure expanding walk-forward (`0.0 h` future dev leakage, strictly separate from `A1` LOSO): `WF_B2` `3/3 (CI [29.2%, 100%]), FAR 0.8296/h, TIW 11.73%, p_Pois 0.0360`; `WF_B3` `3/3, FAR 1.1352/h, TIW 38.50%`. `P06-K`: `0.0` 2-run GPU determinism & step-15 interrupt/resume (`local_checkpoints_deleted_and_drive_only_restored = false` honestly disclosed) + `0.0` GPU mid-stream resume. `P06-L`: live `colab/06_branch_b_causal_streaming.ipynb` **`4/4` modes `PASS` (`122.48 s`)**.

---

## 3. Phase 06 Independent Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Zero-`src.*`-Import Independent Recalculation** | **PASS (`1,490` invariants)** | `0` imports from `src.*`; `1,452` exact **`max_abs_diff = 1.776e-15`** (`1,432` clinical/stat `5.551e-17`) + `38` rounded `0.0` ([independent_verification_receipt.json](artifacts/phase06/independent_verification_receipt.json)) |
| **Full Regression Test Suite (`pytest tests -v`)** | **PASS (`140 / 140`, `2,327.80 s`)** | `21` Phase 06 (`5` bottleneck + `8` causal DSP + `8` streaming/no-oracle) + `119` Phase 01–05.1 across `24` test modules (`0` failed, `0` skipped) |
| **SHA-256 Sidecars & Visual Figure Audit** | **PASS (`6/6` + `4/4`)** | `6/6` `.sha256.json` sidecars match byte-for-byte; `4/4` PNGs (`< 200 KB`) visually verified |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`51`), `scripts/` (`23`), `tests/` (`24`) — `0` OS drive paths |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`85` DOIs, `0` issues)** | `85` unique DOIs, `16` arXiv, `85` PMID/PMC across `docs/` |
| **Immutable Baselines & Colab Cleanup** | **PASS** | `pipeline_3e_v17` SHA-1 `2f12a62...` untouched; `0` active Colab sessions |

---

## 4. Next Research Horizon (Post-Phase 06 Review Gate)

All six phases of the `CHB-MIT / chb01` Master Research Queue (`Phase 01`–`Phase 06`) are now complete and capped at **`READY_FOR_REVIEW`** awaiting user & ChatGPT sign-off (`ACCEPTED`). Recommended post-Phase 06 follow-ups:
1. **Unseen Multi-Patient Generalization (`chb02`, `chb03`, `chb05`+):** Apply the locked Branch B causal streaming pipeline & `A1`/walk-forward protocols to unseen CHB-MIT patients (explicitly keeping `chb21` grouped with `chb01` as the same subject per `Howsawi et al. 2026`, `PMC13807713`) and external multi-day corpora (`Siena`, `EPILEPSIAE`) where `B >= 76` enables formal `LTT` certification.
2. **Destructive Local-Wipe Drive-Only Resume & Drift-Aware Calibration:** Execute a true local-SSD wipe + Drive-only cold restore test for `P06-K` parity, and develop bounded drift-resilient calibration to bring `B2_S2` (`7/7`, `FAR 0.5722/h`) below `<= 0.50/h` without sacrificing sensitivity.
