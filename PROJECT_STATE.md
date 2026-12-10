# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-11  
> **Active Phase:** **Phase 02.1 / 06 — Reproducible Preprocessing, Hardened Checkpoints, Full 24.73 GB Drive Mirror & `main` Integration**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 02 + Phase 02.1 criteria independently verified; `0` tasks marked `ACCEPTED` pending user & ChatGPT sign-off to unlock Phase 03)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` synced on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02 `5dc4dcf` (stamped `d75954c`) $\to$ **Phase 02.1 Code `191937e81974a68e096340f913874c351c150f15`** (`191937e`) |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Active Config (`configs/phase02_default.yaml`)** | `schema_version: "2.1.0"`, SHA-256 `0af253a160692ebda669ddf2b439c8177c50635680fe38d4d684e65b295460c2` (`preprocessing_workers: 6` with `min(6, cpu_count)` auto-clamp; Branch A dual `[50.0, 60.0] Hz` notch; `BLAKE2b-128 -> SeedSequence`) |
| **Active Data Contract & Reconciled Spec** | `DATA_CONTRACT_VERSION = "1.0.0"` ([docs/phase01/DATA_CONTRACT.md](docs/phase01/DATA_CONTRACT.md)); [PROJECT_SPEC.md](PROJECT_SPEC.md) == [docs/phase01/PROJECT_SPEC.md](docs/phase01/PROJECT_SPEC.md) (byte-identical) |
| **Single ChatGPT Review Entry Point** | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |

---

## 2. Dataset, Local 4-Layer Cache & Full `24.73 GB` Google Drive Mirror

### 2.1 Verified `CHB-MIT / chb01` Raw Dataset (`REAL_DATA_TESTED`, `LOCAL_EXECUTED`)
- **Official EDFs:** **`42 / 42`** (`01..27`, `29..34`, `36..43`, `46`) + **`7 / 7`** `.edf.seizures` (`100%` PhysioNet `SHA256SUMS.txt` match; fingerprint `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`, `1,719,412,736 B`, `40.5522 h`, `256.0 Hz`, **`C = 22`** canonical channels).
- **Window & Split Totals (`10 s / 5 s`, `SOP = 1800 s`, `SPH = 60 s`, `post_ictal = 120 s` per D4):** `29,155` raw / `28,887` valid / `268` excluded (`100` ictal + `168` postictal) / **`84` `sph` retained** with explicit `label_class="sph"` + continuous urgency countdown `label` (configurable `exclude|plateau|countdown` in `EEGWindowDataset` for Phase 05 per **D3**); `A1` `5-fold` primary (`grp_01={evt_01,evt_02}`, `grp_02={evt_03,evt_04}`, `grp_03={evt_05}`, `grp_04={evt_06}`, `grp_05={evt_07}`; `2,378` EW + `26,425` interictal); `A0` reference (`1,882` EW + `26,921` interictal).

### 2.2 Production Local Cache (`COMPLETE_42_OF_42`) & Full Google Drive Mirror (`COMPLETE`)
- **Local Cache (`cache/`, git-ignored):** **`168 / 168` `COMPLETE` shards**, **`504 / 504` binary `.npy` files** independently SHA-256 verified (`23,008,466,570 B` = `23.0085 GB` / `21.4283 GiB`, `0` bad shards, `0` stale `.tmp`; `1,924,230 / 1,924,230` = `100%` `valid` entropy cells). Real 4-EDF (`chb01_01/03/15/21`, `404.94M` L4 elements) audit confirms `NUMERICAL_EQUIVALENCE_WITHIN_TOLERANCE` vs `v17` `float64`-first (L2 `<= 1.221e-4 uV = 0.00031 ADC LSB`; L4 `Xds` worst `2.152e-5`, `min_r = 0.999999999997`) and `EXACT_EQUALITY` (`0.0`) for L2$\to$L4.
- **Full Google Drive Mirror (`gdrive://EEG_Research/`, `COMPLETE` — ZERO remaining Drive blockers):** **`745 / 745` files = `24,729,106,958 B` (`24.7291 GB` / `23.0308 GiB`)** uploaded locally (`6` threads, `14.736 MB/s`, `0` GPU runtime burned) and independently live-audited via `python scripts/sync_drive.py --audit-remote-mirror`: **`42/42` raw EDFs + `7/7` `.edf.seizures` + `16` manifests (incl. remote completion manifest) + `168/168` 4-layer shards**, `745/745` MD5+size matched, `5/5` streaming SHA-256 read-backs (`full_mirror_100pct_complete_and_verified: true`).
- **Colab CPU & Tesla T4 Verification (`COLAB_CPU_EXECUTED`, `COLAB_GPU_EXECUTED`):** Live Tesla T4 (`Test 10` & `Test 11` `6/6` bit-exact `0.0` + `11.59 ms/step`, committed `scripts/colab_t4_*.py`) + fresh Colab CPU (`phase021-cpu-verify`: commit-SHA pin `d75954c`, `full_42_edf` `PARTIAL`/`FAILED` guard, default `resume=True`, `12/12` notebook cells, live `42/42` EDF + `168/168` Drive check); **`0` active Colab sessions** remaining.

---

## 3. Phase 02.1 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Automated Test Suite (`pytest tests -v`)** | **PASS (`49 / 49`, `161.74 s`)** | `24` P01 + `16` P02 + `9` P02.1 regression tests ([independent_verification_receipt.json](artifacts/phase02/independent_verification_receipt.json)) |
| **Reproducibility Tests 1–13 (Local + Colab CPU & T4)** | **PASS (`13 / 13`)** | [docs/PHASE02_REPORT.md](docs/PHASE02_REPORT.md), [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |
| **Real 4-EDF-to-Production-Cache DSP Parity (`Task 4`)** | **PASS (`404.94M` elems)** | [artifacts/phase02/dsp_production_cache_parity.json](artifacts/phase02/dsp_production_cache_parity.json) |
| **Hardened `v2.0.0` Checkpoints (`Task 5`)** | **PASS (`weights_only=True`)** | `.sha256.json` pre-load guard, `dataset`/`split` fingerprints, anti-mixing & cross-device gates |
| **Live Google Drive Full Mirror Audit (`Task 7`)** | **PASS (`24.73 GB`, `745/745`)** | [artifacts/phase02/drive_full_mirror_manifest.json](artifacts/phase02/drive_full_mirror_manifest.json) |
| **Fresh Colab CPU Notebook Verification (`Task 1 & 2`)** | **PASS (`12 / 12` cells)** | [artifacts/phase02/colab_fresh_notebook_verification.json](artifacts/phase02/colab_fresh_notebook_verification.json) |
| **Static AST, Legacy Handle & Citation Hygiene** | **PASS (`0` issues)** | `src/` (`24`), `scripts/` (`10`), `colab/` (`2`) `0` err/`0` warn; `0` legacy repo handles; `35` DOIs (`0` placeholders) |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |

---

## 4. Next Phase Boundary (Strictly Bounded Roadmap — Task 8)

Awaiting user & ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) to transition Phase 02.1 tasks to `ACCEPTED` and launch **Phase 03** (**strictly bounded** to PyTorch training engine, faithful `CNN-BiLSTM` port + parity audit, CUDA optimization, multi-epoch hardened checkpoint/resume verification, and controlled mini-training ONLY — followed by Phase 04 full clinical evaluator/calibration/APT-vs-LTT, Phase 05 full 4-model Branch A suite & ablations, and Phase 06 Branch B causal zero-lookahead `256 Hz` + multi-patient generalization).
