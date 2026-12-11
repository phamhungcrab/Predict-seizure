# PROJECT_STATE.md — Current Research & Engineering State (`Predict-seizure`)

> **Updated:** 2026-12-11  
> **Active Phase:** **Phase 03.1 / 06 — In-Loop Durable Cloud Sync, Intra-Loop Runtime Deadlines, 9-Axis Identity, Pre-Import Notebook Pinning & Branch A `A0` Reference**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(All Phase 03 + Phase 03.1 acceptance criteria independently verified; `0` tasks marked `ACCEPTED` pending user & ChatGPT sign-off to unlock Phase 04)*  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — NOT a certified clinical diagnostic or warning device.

---

## 1. Repository, Branches & Immutable Baseline Snapshot

| Attribute | Verified Value |
| :--- | :--- |
| **Published Git Branches (`origin`)** | `main` & `research/chb01` synced on `https://github.com/phamhungcrab/Predict-seizure` *(`upstream` PND1605 untouched)* |
| **Commit Lineage** | Phase 01 `1d12d57` $\to$ Phase 02.1 `7ec65f7` $\to$ Phase 03 `0d59459` (`main` `86c192a`) $\to$ **Phase 03.1 Clean Colab-Executed Code `fe68448a822519c089c84540350570045f104b4a`** $\to$ **Phase 03.1 Evidence/Spec/Report `1c048028e4d3994592c0ff1790bcceedaf2fb27f`** |
| **Legacy `pipeline_3e_v17` Blob SHA-1** | `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**, `git diff` empty) |
| **Root `README.md` & `requirements.txt`** | **Untouched** (`git diff` empty; `README.md` frozen at legacy `3E v4`) |
| **Active Phase 03 / 03.1 Configs** | Primary `A1`: [configs/phase03_cnn_bilstm.yaml](configs/phase03_cnn_bilstm.yaml) (`5-fold`, `B=64`, `fp32`, `Adam`, `CosineDecayLR`, `AsymmetricFocalHuberLoss`); Reference `A0` (Arch 1): [configs/phase03_cnn_bilstm_a0_reference.yaml](configs/phase03_cnn_bilstm_a0_reference.yaml) (`7-fold`, `countdown`, `static_v17_2to1`, `aug_v0_v17_reference_128hz`, `30` epochs, all verified bug fixes preserved) |
| **Master Specification & ChatGPT Entry Point** | [PROJECT_SPEC.md](PROJECT_SPEC.md) (updated for Colab-first policy, Branch A `A0` ref & Branch B `256 Hz` contract) | [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) |

---

## 2. Verified Infrastructure & Live Phase 03 / 03.1 Cloud Artifacts

- **Canonical `CHB-MIT / chb01` Data & Drive Mirror (`COMPLETE`):** `42 / 42` PhysioNet SHA-256 verified EDFs (`97d2c234...`, `C = 22`) + `168 / 168` 4-layer `.npy` memmap shards (`23.01 GB` local; `24.73 GB` = `745 / 745` files verified live on `gdrive://EEG_Research/`).
- **Phase 03.1 Live Colab `Tesla T4` + Drive v3 Verification (`COLAB_GPU_EXECUTED`, `worktree_dirty: false` at `fe68448`):**
  - **Test A (`PASS`):** In-loop durable Drive checkpoint sync (`6` events, `keep_remote_generations=2`, manifests committed LAST) $\to$ mid-Epoch 1 stop (`step 49`) $\to$ complete local `shutil.rmtree` wipe $\to$ Drive-only restore $\to$ **`max_abs_err == 0.0`** across all `99` step losses, `72,195` params/BN buffers, `144,002` Adam moments, `best_inner_val.pt`, and `3` epoch `inner_val` losses (`controlled_process_stop_with_full_local_cache_wipe`).
  - **Test B (`PASS`):** Intra-loop `--max-runtime-seconds` stop (`status="PARTIAL_BUDGET_STOP"`, `completed=False`, `can_reuse == False`) & resume to `COMPLETE`; live Drive chunk sync/wipe/restore (`3` reused + `20` computed = `15,570` 23-col rows) + same-rowcount SPH `countdown -> plateau` 9-axis invalidation (`reused_records=0`).
  - **Test C (`PASS`):** All `7` `A0` folds (`0..6`) loaded fail-closed on GPU + 4-step train & 2-record inference smoke + 5-axis `A1 -> A0` rejection.
  - **Test D (`PASS`):** Live GPU `nbclient` execution of hardened `colab/03_train.ipynb` & `colab/04_inference.ipynb` (tight-budget `PARTIAL` $\to$ local wipe $\to$ durable resume `PASS`); all 3 notebooks (`02`/`03`/`04`) verified running stdlib `git checkout` strictly BEFORE `sys.path.insert` and `import src`.
- **Independent Live Google Drive v3 Inventory (`lead-verifier`):**
  - `gdrive://EEG_Research/experiments/phase03_1_durable_verify_fold0_seed42/fold_0_seed_42/`: **`8`** durable checkpoint files (`gen_000006/07`, `best_inner_val.pt`, sidecars, manifests), **`5`** merged prediction files (`predictions.{csv,jsonl,npz}`, `predictions_manifest.sha256.json`, `inference_status.json`), and **`46`** (`23 × 2`) synced chunk/sidecar files — 100% live with MD5s.
  - Phase 03 baseline `gdrive://EEG_Research/checkpoints/phase03_cnn_bilstm_fold0_seed42/` (`8` files) & `.../predictions/` (`4` files, `15,570` rows) remain intact.

---

## 3. Phase 03.1 Verification Gates & Current Health

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Full Regression Test Suite (`pytest tests -v`)** | **PASS (`80 / 80`, `375.87 s`)** | `24` P01 + `25` P02/02.1 + `22` P03 + `9` P03.1 ([independent_verification_receipt.json](artifacts/phase03/independent_verification_receipt.json)) |
| **Clean Published-Commit Colab T4 + Drive Suite (`fe68448`)** | **PASS (`Tests A–D`, `worktree_dirty: false`)** | [artifacts/phase03/p03_1_durable_cloud_and_a0_verification.json](artifacts/phase03/p03_1_durable_cloud_and_a0_verification.json) |
| **Independent Live Google Drive v3 Audit** | **PASS (`8` ckpt, `5` pred, `46` chunks)** | All files live with exact sizes & MD5 checksums |
| **Adversarial Pre-Import Checkout & Notebook Audit (`02`/`03`/`04`)** | **PASS (`3 / 3` notebooks)** | `checkout_before_syspath=True`, `checkout_before_src_import=True`, safe Drive mount |
| **Static AST & Leakage Audit (`eeg_ai_audit.py`)** | **PASS (`0` err, `0` warn)** | `src/` (`33`), `scripts/` (`14`), `colab/` (`4`), `tests/` (`14`) — `0` OS drive paths |
| **Citation & Placeholder Audit (`paper_citation_audit.py`)** | **PASS (`42` DOIs, `0` placeholders)** | [docs/RESEARCH_REFERENCES.md](docs/RESEARCH_REFERENCES.md) & `docs/` |
| **Colab Active Session Cleanup** | **PASS (`0` active)** | `[colab] No active sessions found on server.` |

---

## 4. Next Phase Gate (Phase 04 — Clinical Evaluator, Calibration & Distinct `APT` vs `LTT`)

Awaiting user & ChatGPT sign-off on [docs/REVIEW_FOR_CHATGPT.md](docs/REVIEW_FOR_CHATGPT.md) to accept Phase 03.1 and unlock **Phase 04** (full clinical event-level evaluator, `DualThresholdVoter`, `TIW`, `Snyder (2008)` $p$-value, `Clopper-Pearson 95% CI`, monotonic calibration on `calibration` splits only, and strictly distinct `APT` vs `LTT` thresholding per `D5`, consuming the live Google Drive 23-column Fold-0 predictions directly without retraining).
