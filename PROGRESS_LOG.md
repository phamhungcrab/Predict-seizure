# PROGRESS_LOG.md — Chronological Audit & Engineering Log

---

## 2026-12-10 — Phase 01/06: Scientific Audit & Dataset Engineering (`READY_FOR_REVIEW`)

### 1. Initialization & Baseline Preservation
- Locked immutable read-only reference snapshot on `main` @ `1e3c27402289c643f4187f157d0fb9008b82e9b1`, `pipeline_3e_v17` blob SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a`, untouched `README.md`, `requirements.txt`, and `EEG_seizure_prediction_tai_lieu_trao_đổi.docx`.
- Launched 5 specialized domain workers (`source-auditor`, `research-theory`, `data-architect`, `dataset-ops`, `env-perf-ops`) plus independent `lead-verifier` across strictly disjoint file ownership.

### 2. Core Data Contract & Patient-Agnostic Library (`data-architect`)
- Implemented `DATA_CONTRACT_VERSION = "1.0.0"` in `src/data/{schema,annotations,discovery,integrity,channels,timeline,manifest,splits}.py` and documented [DATA_CONTRACT.md](file:///e:/Predict-seizure/docs/phase01/DATA_CONTRACT.md) with zero hardcoded patient/channel/file counts.
- Added 5 unit-test suites (`tests/test_{annotations,timeline,channel_mapping,label_boundaries,split_integrity}.py`, `19/19` passed) and verified `eeg_ai_audit.py --audit-code src` (`0` errors, `0` warnings).

### 3. Forensic Source, DOCX, Labeling, Leakage & Look-Ahead Audit (`source-auditor`)
- Authored [PROJECT_SPEC.md](file:///e:/Predict-seizure/PROJECT_SPEC.md) (mirrored byte-identically at [docs/phase01/PROJECT_SPEC.md](file:///e:/Predict-seizure/docs/phase01/PROJECT_SPEC.md)), [SOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/SOURCE_AUDIT.md) (`AUD-01..AUD-31`), [LABELING_AND_SPLIT_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/LABELING_AND_SPLIT_AUDIT.md), and [BRANCH_B_CAUSAL_REQUIREMENTS.md](file:///e:/Predict-seizure/docs/phase01/BRANCH_B_CAUSAL_REQUIREMENTS.md).
- Forensically proved DOCX Tables 4.1–4.2 (`FAR = 0.410/h`, `24.4083 h`) ran on a **29-EDF subset** (`chb01_01..30`), NOT 42 EDFs (`37.3903 h`), and verified `71,937` model params (`C=22`) vs stale `README.md` (`3E v4`, `~200K`).
- Discovered and reproduced critical bugs in `pipeline_3e_v17`: `AUD-20` `(B, B)` loss broadcasting (verified in `TF 2.21.0`), `AUD-13` `select_adaptive_sop` 7/7 dead-code fallback, `AUD-10` `6.6016 s` MNE full-EDF lookahead (`tests/test_future_dependency.py`, `5/5` passed), `AUD-26` `inner_val` entropy stat leakage (`L1147`), `AUD-22/23/24/25` voter/scoring/Platt/LTT flaws, and `AUD-27` 3-seizure `chb02` collapse (`L1092`).

### 4. Grounded Literature Synthesis, Sampling-Rate DSP Research & Vietnamese Textbook (`research-theory`)
- Verified all 5 starter papers (including proving `PMC13318060` exists via NCBI E-utilities & Europe PMC JATS XML as *Alasade et al. 2026*, `DOI: 10.7759/cureus.109989`), 11 foundational pillars, and 2023–2026 papers (`0` retractions, `0` placeholders) in [RESEARCH_REFERENCES.md](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md).
- Quantified `256 Hz` vs `200 Hz` vs `128 Hz` FIR-41/Cheby1-8 Gamma attenuation & aliasing (`22.39%` unaliased white Gamma loss + `8.92%` `64–70 Hz` fold-back aliasing) in [SAMPLING_RATE_RESEARCH.md](file:///e:/Predict-seizure/docs/phase01/SAMPLING_RATE_RESEARCH.md) & `artifacts/phase01/sampling_rate_freq_response.{json,png}`.
- Authored all 10 mandatory 8-step scientific topics in Vietnamese in [THEORY_AND_EXPLANATION.md](file:///e:/Predict-seizure/docs/phase01/THEORY_AND_EXPLANATION.md).

### 5. Real 42-EDF Verification, Manifests, Figures & Portable Audit Notebook (`dataset-ops`)
- Staged and cryptographically verified **42 / 42** official `chb01` EDFs (`1,719,412,736 B`, dataset fingerprint `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`) and **7 / 7** `.edf.seizures` sidecars against official PhysioNet `SHA256SUMS.txt` (`100%` match).
- Empirically proved across all 42 EDFs (`37,372,928` samples/ch): `T8-P8-0` vs `T8-P8-1` is 100% bit-identical in raw `int16` (`0 LSB`), AND discovered `T7-P7` (Ch 3) vs `P7-T7` (Ch 19) is a `1 LSB` bipolar polarity inversion (`r = -1.0000000000`, effective spatial rank `21`).
- Generated all 6 `data_manifests/*`, timeline/coverage/split JSONs & CSVs (`29,155` raw / `28,887` valid windows; `A0` 7 folds & `A1` 5 folds `0` errors), 3 figures in `artifacts/phase01/figures/`, executed portable [01_dataset_audit.ipynb](file:///e:/Predict-seizure/colab/01_dataset_audit.ipynb) (`6/6` cells, `0` Windows drives), and authored [DATASET_INTEGRITY_REPORT.md](file:///e:/Predict-seizure/docs/phase01/DATASET_INTEGRITY_REPORT.md) & [CHB01_SEIZURE_COVERAGE.md](file:///e:/Predict-seizure/docs/phase01/CHB01_SEIZURE_COVERAGE.md).

### 6. Hardware, Colab CPU-Only Live Probe, Benchmarks & Storage Sizing (`env-perf-ops`)
- Probed local Windows `i7-10870H` (8C/16T, `31.84 GiB` RAM, `219.33 GiB` free `E:`, CPU-only `.venv`) and live **Colab CPU-only** (`phase01-cpu-probe`: `AMD EPYC 7B12` 2 vCPU, `12.67 GiB` RAM [`11.71 GiB` avail.], `/content` SHA-256 upload/download match, clean teardown `0` active sessions; **zero GPU opened**).
- Executed 18 deterministic CPU microbenchmarks ([audit_resources.py](file:///e:/Predict-seizure/scripts/audit_resources.py), `10.697 s` kernel wall time) and authored [CPU_GPU_RESOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/CPU_GPU_RESOURCE_AUDIT.md) comparing 9 storage options × 10 criteria across both `C=22`/`C=23` and `GB`/`GiB` (`48.82 GB` legacy `v17` $\to$ `3.31 GB` recommended shared raw canonical broadband shards).

### 7. Independent Cross-Artifact Integration Audit & Governance Handoff (`lead-verifier`)
- Executed full automated verification (`24/24` `pytest`, `validate_manifest.py`, `inspect_events.py`, `eeg_ai_audit.py`, `paper_citation_audit.py`, `git hash-object`, `colab sessions`).
- Caught and routed **3 real cross-artifact discrepancies** to their respective owners and verified every fix:
  1. `scipy 1.18.1` `decimate(ftype='fir', zero_phase=True)` single-pass 41-tap `resample_poly` vs `filtfilt` (`source-auditor`, resolved `#13 -> #15`).
  2. 3 speculative test/manifest filenames in `THEORY_AND_EXPLANATION.md` (`research-theory`, resolved `#13 -> #14`).
  3. Wrong Snyder (2008) DOI `002 -> 004` caught via Crossref API, `37.8x -> 28.9x` typo, `2–16 s -> 3–16 s` min gap, and raw unfiltered canonical shard wording in `CPU_GPU_RESOURCE_AUDIT.md` (`env-perf-ops`, resolved `#18 -> #19`).
- Authored [TEST_RESULTS.md](file:///e:/Predict-seizure/docs/phase01/TEST_RESULTS.md), [REVIEW_FOR_CHATGPT.md](file:///e:/Predict-seizure/docs/phase01/REVIEW_FOR_CHATGPT.md), [PROJECT_STATE.md](file:///e:/Predict-seizure/PROJECT_STATE.md), [TASK_BOARD.md](file:///e:/Predict-seizure/TASK_BOARD.md), [NEXT_STEPS.md](file:///e:/Predict-seizure/NEXT_STEPS.md), [PROGRESS_LOG.md](file:///e:/Predict-seizure/PROGRESS_LOG.md), and [HANDOFF_PHASE01.md](file:///e:/Predict-seizure/HANDOFF_PHASE01.md).
