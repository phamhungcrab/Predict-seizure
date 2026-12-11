# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-11  
> **Active Phase:** **Phase 03 / 06 — Faithful PyTorch `CNN–BiLSTM`, Deterministic GPU Engine, Hardened `v2.1.0` Checkpoints & Decoupled Streaming Inference**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All 27 Phase 03 acceptance criteria independently verified; `0` tasks marked `ACCEPTED` pending user & ChatGPT sign-off to unlock Phase 04)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` synced on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 Wave-1 `09d825f` $\to$ **Clean Colab-Executed Code `0d5945965824ec67832265bb64fe5b23e48dac8d`** $\to$ **Phase 03 Evidence/Report `0f067f8c81216cb8b2cd9d77ebb3ae3a9e5fde41`** |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Phase 03 Active Config** | [configs/phase03_cnn_bilstm.yaml](configs/phase03_cnn_bilstm.yaml) (`schema_version: "3.0.0"`, `B=64`, `fp32`, `Adam(lr=5e-4, eps=1e-7)`, `CosineDecayLR`, `AsymmetricFocalHuberLoss`, `epoch_resampled_2to1`, `nw=2, pin=True, persist=True`) |
| **Single ChatGPT Review Entry Point** | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |

---

## 2. Verified Infrastructure & Phase 03 Live Cloud Artifacts

- **Local & Google Drive `CHB-MIT / chb01` Data (`COMPLETE`):** `42 / 42` PhysioNet SHA-256 verified EDFs (`97d2c234...`, `C = 22` canonical channels) + `168 / 168` 4-layer `.npy` memmap shards (`23.01 GB` local; `24.73 GB` = `745 / 745` files mirrored & verified on `gdrive://EEG_Research/`).
- **Phase 03 Live Colab `Tesla T4` Execution (`COLAB_GPU_EXECUTED`, `worktree_dirty: false` at `0d59459`):**
  - `16.43 GB` (`506` Layer-3/4 files) staged onto `/content/cache_ssd` at `97.58 MB/s` (`168.38 s`).
  - `CNNBiLSTMEntropyModel` (`72,001` trainable params = `71,745` Keras + `256` cuDNN `bias_hh`, `+192` BN float buffers): live `torch.profiler` verified **`aten::_cudnn_rnn`**; `B=64` train epoch `4.39 s`, E2E `8.70 s`, peak VRAM `170.5 MiB`; `fp32` (`13.33 s/ep`) beats `amp_fp16` (`13.71 s/ep`, `0.973x`) because this compact model is `~68%` CPU/DataLoader-bound (`mean_data_load_ms = 85.20 ms` vs GPU `34.58 ms`).
  - **Multi-Epoch Determinism & Real OS Exit/Resume (Fold 0 `fit_train` + `inner_val` ONLY):** **`14 / 14`** checkpoints bit-exact (`0.0`) across 2 independent 4-epoch OS processes (`132` steps); **`11 / 11`** resume invariants bit-exact (`0.0`) after real mid-epoch OS exit (`step 49`) with `nw=2, persistent_workers=True, prefetch_factor=2` + bit-exact `amp_fp16` `GradScaler` resume (`66` steps) + `T4 -> L4` cross-GPU fail-closed guard.
  - **Live Google Drive Phase 03 Artifacts (Independently Queried via Drive v3):**
    * `gdrive://EEG_Research/checkpoints/phase03_cnn_bilstm_fold0_seed42/`: **`8 / 8`** files verified (`best_inner_val.pt`, `gen_000003/04.pt`, `.sha256.json`, `best/latest_manifest.json`).
    * `gdrive://EEG_Research/experiments/phase03_cnn_bilstm_fold0_seed42/predictions/`: **`4 / 4`** files verified (`predictions.csv`, `predictions.jsonl`, `predictions.npz`, `predictions_manifest.sha256.json` — `15,570` chronological 23-column rows: `inner_val 3,363`, `calib 6,401`, `outer_test 5,806`; zero clinical alarm metrics computed).
  - **Live GPU Notebooks & Teardown:** [colab/03_train.ipynb](colab/03_train.ipynb) (`PASS`, `62.76 s`) & [colab/04_inference.ipynb](colab/04_inference.ipynb) (`PASS`, `78.07 s`) executed on `Tesla T4`; `colab.exe --auth=oauth2 sessions` verified **`No active sessions found on server.`** (`0` active VMs).

---

## 3. Phase 03 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Full Regression Test Suite (`pytest tests -v`)** | **PASS (`71 / 71`, `266.48 s`)** | `24` P01 + `25` P02/02.1 + `22` P03 ([independent_verification_receipt.json](artifacts/phase03/independent_verification_receipt.json)) |
| **Clean Published-Commit Colab T4 Suite (`0d59459`)** | **PASS (`worktree_dirty: false`)** | All 4 `COLAB_GPU_EXECUTED` JSON receipts in `artifacts/phase03/` |
| **Live Google Drive Phase 03 Persistence Audit** | **PASS (`8/8` ckpt, `4/4` pred)** | Exact byte-size & MD5 verification on Drive v3 |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`31`), `scripts/` (`13`), `colab/` (`4`) — `0` OS drive paths |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`42` DOIs, `0` placeholders)** | [docs/RESEARCH_REFERENCES.md](docs/RESEARCH_REFERENCES.md) & `docs/` |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |

---

## 4. Next Phase Gate (Phase 04 — Clinical Evaluator, Calibration & APT vs LTT)

Awaiting user & ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) to accept Phase 03 and unlock **Phase 04** (full clinical event-level evaluator, `DualThresholdVoter`, `TIW`, `Snyder (2008)` $p$-value, `Clopper-Pearson 95% CI`, monotonic calibration on `calibration` splits, and distinct `APT` vs `LTT` thresholding per `D5` — directly consuming the live Drive Fold-0 23-column prediction artifacts without retraining).
