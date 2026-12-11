# PHASE03_REPORT.md — Faithful PyTorch `CNN–BiLSTM`, Deterministic GPU Engine, Fault-Tolerant Checkpoints & Streaming Inference

> **Phase:** Phase 03 / 06 — PyTorch Training Engine, Faithful `CNN–BiLSTM` Port & Parity Audit, CUDA Optimization, Multi-Epoch Resume & Decoupled Streaming Inference  
> **Published Branches:** `main` & `research/chb01` (fork `phamhungcrab/Predict-seizure`; `upstream` untouched)  
> **Clean Colab-Executed Code Commit SHA:** `0d5945965824ec67832265bb64fe5b23e48dac8d` (`worktree_dirty: false`, `git status --porcelain == ""`)  
> **Immutable Legacy Baseline:** `pipeline_3e_v17` blob SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a` (**untouched**)  
> **Evidence States:** `STATIC_VERIFIED` · `SYNTHETIC_TESTED` · `REAL_DATA_TESTED` · `LOCAL_EXECUTED` · `COLAB_GPU_EXECUTED` · `ESTIMATED` · `NOT_RUN`  
> **Clinical Boundary:** Strictly retrospective biomedical EEG research software — **NOT** a certified clinical diagnostic or seizure-warning device. No clinical alarm metrics (`Sensitivity`, `FAR/h`, `TIW`, `Snyder p`, `Clopper-Pearson CI`) are computed in Phase 03 (scheduled for Phase 04).

---

## Table of Contents

1. [Executive Scope & Clean Two-Wave Execution Protocol](#1-executive-scope--clean-two-wave-execution-protocol)
2. [TF/Keras `pipeline_3e_v17` vs PyTorch `CNN–BiLSTM + Entropy MLP` Parity Audit (`P03.03`)](#2-tfkeras-pipeline_3e_v17-vs-pytorch-cnnbilstm--entropy-mlp-parity-audit-p0303)
3. [Elementwise `AsymmetricFocalHuberLoss` Proof & `AUD-20` Fix (`P03.04`)](#3-elementwise-asymmetricfocalhuberloss-proof--aud-20-fix-p0304)
4. [Fail-Closed `CanonicalSplitReader`, `fit_train` Normalizer & Prefetch-Safe DataLoader (`P03.02, P03.05, P03.06`)](#4-fail-closed-canonicalsplitreader-fit_train-normalizer--prefetch-safe-dataloader-p0302-p0305-p0306)
5. [Colab Local SSD Staging, DataLoader & Tesla T4 GPU Benchmarks (`P03.06–P03.08`)](#5-colab-local-ssd-staging-dataloader--tesla-t4-gpu-benchmarks-p0306p0308)
6. [Multi-Epoch Bit-Exact Reproducibility & Real Mid-Epoch OS Interruption / Resume (`P03.09–P03.12`)](#6-multi-epoch-bit-exact-reproducibility--real-mid-epoch-os-interruption--resume-p0309p0312)
7. [Durable Google Drive Checkpoints, 23-Column Streaming Inference & Live GPU Notebooks (`P03.11, P03.13, P03.14`)](#7-durable-google-drive-checkpoints-23-column-streaming-inference--live-gpu-notebooks-p0311-p0313-p0314)
8. [Independent Verification, Limitations & Phase 04 Handoff](#8-independent-verification-limitations--phase-04-handoff)
9. [Phần Giáo Trình Tiếng Việt — 10 Chủ Đề Kỹ Thuật Cốt Lõi Phase 03](#9-phần-giáo-trình-tiếng-việt--10-chủ-đề-kỹ-thuật-cốt-lõi-phase-03)

---

## 1. Executive Scope & Clean Two-Wave Execution Protocol

Phase 03 stays strictly inside its Phase 02.1 Task 8 boundary: building the reusable PyTorch model registry & faithful `CNN–BiLSTM` port, elementwise `AsymmetricFocalHuberLoss`, fail-closed `CanonicalSplitReader`, prefetch-safe `EpochAwareDeterministicSampler`, durable generation checkpoint manager (`v2.1.0`), shared `TrainingEngine`, decoupled 23-column `StreamingInferenceEngine`, and live Google Colab Tesla T4 verification (benchmarks, multi-epoch determinism, real OS interruption/resume, Drive persistence, and live GPU notebook execution). Full clinical event evaluation & calibration (`APT` vs `LTT`) are deferred to Phase 04; full 4-model sweeps & ablations execute in Phase 05; Branch B strictly causal `256 Hz` filtering executes in Phase 06.

To eliminate Phase 02.1's pre-commit dirty-worktree overlay ambiguity ([artifacts/phase03/p03_01_prerequisite_and_fresh_commit_audit.json](../artifacts/phase03/p03_01_prerequisite_and_fresh_commit_audit.json)), Phase 03 used a strict **Two-Wave Protocol**:
1. **Wave 1 (Local Windows — Lightweight Tests Only, Protecting User Laptop):** Implemented all modules/notebooks/tests, verified locally (`30/30` Phase 03 tests + `8/8` notebook `nbclient` tests, `0` AST errors, `42` verified DOIs), and committed/pushed cleanly to `origin/research/chb01` at **`0d5945965824ec67832265bb64fe5b23e48dac8d`** (`09d825f` $\to$ `0d59459`).
2. **Wave 2 (Live Colab `Tesla T4` — Zero Overlays):** Cloned `https://github.com/phamhungcrab/Predict-seizure.git` at exact commit `0d5945965824ec67832265bb64fe5b23e48dac8d` (`git status --porcelain == ""`, **`worktree_dirty: false`**), staged `16.43 GB` of real `chb01` Layer-3/4 shards onto `/content/cache_ssd`, executed Stages 3–9 end-to-end, persisted checkpoints & Fold-0 predictions to Google Drive, and verified clean VM teardown (`[colab] No active sessions found on server.`).

---

## 2. TF/Keras `pipeline_3e_v17` vs PyTorch `CNN–BiLSTM + Entropy MLP` Parity Audit (`P03.03`)

Implemented in [src/models/registry.py](../src/models/registry.py) (`ModelForwardOutput`, `BaseEEGForecastingModel`, `register_model`, `build_model_from_config`) and [src/models/cnn_bilstm.py](../src/models/cnn_bilstm.py) (`CNNBiLSTMEntropyModel`, verified by [tests/test_cnn_bilstm_and_loss.py](../tests/test_cnn_bilstm_and_loss.py)).

### 2.1 Layer-by-Layer Semantics & Parameter Audit (`n_bands=5, n_channels=22, T=1280, entropy_dim=66`)

| Layer / Component | `pipeline_3e_v17` (TF/Keras Module 7, `L685–711`) | PyTorch Port (`src/models/cnn_bilstm.py`) | Output Shape | PyTorch Trainable Params | Parity Notes |
| :--- | :--- | :--- | :---: | ---: | :--- |
| **Temporal Input** | `(B, 1280, 110)` from `(5, 22, 1280).transpose(2,0,1).reshape(1280,-1)` | Accepts **either** Layer-4 `[B, 5, 22, 1280]` or `[B, 1280, 110]` (`torch.equal` bit-exact) | `[B, 110, 1280]` | `0` | Exact `(band_major, channel_minor)` column layout |
| **`c1` + `bn1` + `ReLU`** | `Conv1D(32, k=7, s=2, same, he_normal)` + `BN(eps=1e-3, m=0.99)` | `SamePadConv1d(110, 32, k=7, s=2)` (`pad=(2,3)`) + `BN1d(eps=1e-3, momentum=0.01)` | `[B, 32, 640]` | `24,672` + `64` | Exact TF asymmetric `SAME` padding (tested even & odd `T`) & Keras `1 - momentum` |
| **`c2` + `bn2` + `ReLU`** | `Conv1D(64, k=5, s=2, same, he_normal)` + `BN(eps=1e-3, m=0.99)` | `SamePadConv1d(32, 64, k=5, s=2)` (`pad=(1,2)`) + `BN1d(eps=1e-3, momentum=0.01)` | `[B, 64, 320]` | `10,304` + `128` | `192` float BN running buffers (`64 + 128`) |
| **`pool` + `Dropout`** | `MaxPooling1D(4)` + `Dropout(0.2)` | `MaxPool1d(4)` + `Dropout(0.2)` + transpose $\to$ `[B, 80, 64]` | `[B, 80, 64]` | `0` | Exact temporal length `1280 -> 640 -> 320 -> 80` |
| **`bilstm`** | `Bidirectional(LSTM(32, dropout=0.1, recurrent_dropout=0.0, return_sequences=False))` | `TemporalInputDropout(p=0.1, timestep_locked=True)` + cuDNN-eligible `nn.LSTM(64, 32, num_layers=1, batch_first=True, dropout=0.0, bidirectional=True)` + `cat([h_n[0], h_n[1]], -1)` | `[B, 64]` | `25,088` | Solves PyTorch `num_layers=1` ignored-dropout trap while preserving cuDNN fused `aten::_cudnn_rnn`; `weight_ih=xavier_uniform`, `weight_hh=orthogonal`, `unit_forget_bias=True` (`bias_ih[H:2H]=1.0`) |
| **`ln_lstm` + `t_proj`** | `LayerNormalization(eps=1e-3)` + `Dense(32, relu, he_normal)` | `LayerNorm(64, eps=1e-3)` + `Linear(64, 32)` (`kaiming_normal_`) + `ReLU` | `[B, 32]` | `128` + `2,080` | Exact Keras `LayerNormalization` `eps=1e-3` verified in `.venv` `tf 2.21.0` |
| **Entropy MLP (`e1, e2`)** | `Dense(64, relu)` + `Dropout(0.3)` + `Dense(32, relu)` | `Linear(66, 64)` + `ReLU` + `Dropout(0.3)` + `Linear(64, 32)` + `ReLU` | `[B, 32]` | `4,288` + `2,080` | Dynamic `entropy_dim = 3 * n_channels` |
| **Fusion (`h1` + `urgency`)** | `Concat([t, e])` + `Dense(48, relu)` + `Dropout(0.25)` + `Dense(1, sigmoid)` | `cat([t, e], -1)` + `Linear(64, 48)` + `ReLU` + `Dropout(0.25)` + `Linear(48, 1)` (`xavier_uniform_`) | `[B]` | `3,120` + `49` | Returns `ModelForwardOutput(urgency=sigmoid(logits), logits=logits)` (`[B]`) |
| **Total** | **`71,745` trainable + `192` BN buffers = `71,937` Keras total** | **`72,001` trainable (`+256` cuDNN `bias_hh`) + `192` BN float buffers = `72,193` float (+2 int `num_batches_tracked` = `72,195` state-dict scalars)** | `[B]` | **`72,001`** | Assigned-weight forward parity verified **`max_abs_err < 1e-5`** (`SYNTHETIC_TESTED`) |

- **Live Tesla T4 cuDNN Kernel Proof (`COLAB_GPU_EXECUTED` — [p03_dataloader_and_gpu_benchmark.json](../artifacts/phase03/p03_dataloader_and_gpu_benchmark.json)):** `torch.profiler` confirmed `cudnn_rnn_kernel_dispatched: true`, dispatching `aten::_cudnn_rnn`, `aten::_cudnn_rnn_backward`, `RNN_blockPersist_fp_LSTM<float, float, float, 32>`, `LSTM_elementWise_bp1`, and `CudnnBatchNormBackward0`.

---

## 3. Elementwise `AsymmetricFocalHuberLoss` Proof & `AUD-20` Fix (`P03.04`)

In `pipeline_3e_v17:L714–723`, `y_true` had shape `(B,)` while `y_pred` had shape `(B, 1)`. Consequently, `tf.abs(y_true - y_pred)` silently broadcast into a corrupted **`(B, B)` pairwise cross-sample matrix** (`AUD-20`). [src/training/losses.py](../src/training/losses.py) eliminates this bug permanently:
- **Strict Shape & Validity Validation:** Accepts `(B,)` matching `(B,)` or `(B, 1)` matching `(B, 1)` only; raises `ValueError` on `(B, 1)` vs `(B,)`, `ndim > 2`, empty batches, or `NaN`/`Inf` inputs.
- **AMP-Safe FP32 Computation:** Disables `torch.amp.autocast` internally and computes in `float32`, applying `torch.sigmoid` once when `from_logits=True`.
- **Exact Elementwise Formula (`delta=0.5, gamma=1.5, alpha_fn=3.0, alpha_fp=1.0`):**
  $$e_i = y_i - p_i, \quad H_\delta(e_i) = \begin{cases} \tfrac{1}{2} e_i^2 & |e_i| \le \delta \\ \delta(|e_i| - \tfrac{1}{2}\delta) & |e_i| > \delta \end{cases}, \quad \ell_i = \big(\alpha_{\text{fn}}\mathbf{1}[y_i > p_i] + \alpha_{\text{fp}}\mathbf{1}[y_i \le p_i]\big) \cdot |e_i|^\gamma \cdot H_\delta(e_i)$$
- **Zero-Error Autodiff Safety:** Uses double-`torch.where` safe power so exact $e_i = 0$ yields exact finite gradient `0.0` (never `NaN` from `0.0 ** (gamma - 1)` in backward) for all $\gamma \ge 0$ (`1.5, 0.5, 0.0`).
- **Hand-Calculated Verification (`SYNTHETIC_TESTED`):** On `targets=[0.8, 0.0], predictions=[0.3, 0.2]` ($e=[0.5, -0.2]$, $H=[0.125, 0.02]$, $f=[0.5^{1.5}, 0.2^{1.5}]$, $a=[3.0, 1.0]$): $\ell_0 = 3.0 \times 0.35355339 \times 0.125 = 0.132582521$, $\ell_1 = 1.0 \times 0.089442719 \times 0.02 = 0.001788854$, mean = **`0.0671856879`** (verified exact in `test_cnn_bilstm_and_loss.py`).

---

## 4. Fail-Closed `CanonicalSplitReader`, `fit_train` Normalizer & Prefetch-Safe DataLoader (`P03.02, P03.05, P03.06`)

1. **Single Fail-Closed Split Reader ([src/training/split_reader.py](../src/training/split_reader.py)):** Parses `artifacts/phase01/chb01_split_manifest_A1.json` (`folds[].roles.{fit_train, inner_validation, calibration, outer_test}`), enforces 4-role pairwise disjointness across records, windows, events, and dependency groups, verifies shard `start_samples`/`end_samples`, and raises `SplitIntegrityError` on any missing key or mismatch. `scripts/colab_t4_repro_worker.py` was also upgraded to use `CanonicalSplitReader` (zero hardcoded record names).
2. **`fit_train`-Only Normalizer Leakage Guard ([src/training/datasets.py](../src/training/datasets.py)):** `RobustEntropyNormalizer` fits exclusively via `fit_fold_entropy_normalizer(fold, ...)`, persists sorted `fitted_window_ids_` & `fitted_window_ids_sha256_` (`3528927079ba...` on Fold 0), and immediately raises `DataLeakageError` if any `inner_validation`, `calibration`, or `outer_test` window is passed.
3. **Training Imbalance, Augmentation & Prefetch-Safe Resume (`EpochAwareDeterministicSampler`):**
   - Primary Phase 03 imbalance policy: `epoch_resampled_2to1` (fresh deterministic `2:1` interictal:preictal subsample per epoch on `fit_train` -> `2,082` windows / `33` batches at `B=64` on Fold 0; `inner_validation` stays completely unbalanced at `3,351` valid non-SPH windows).
   - Augmentation (`aug_v1_xds_post_decimate`): explicitly versioned post-decimation `128 Hz` augmentation applied ONLY to `fit_train` positives (raises `DataLeakageError` on validation/calibration/test; never claimed equivalent to `v17`'s pre-decimation `256 Hz` augmentation).
   - **Two Real PyTorch DataLoader Determinism Bugs Solved:** (a) `EpochAwareDeterministicSampler` yields explicit `SampleRequest(epoch, batch_idx, sample_idx, draw_idx)` tuples into `__getitem__`, preventing stale `epoch=0` under `persistent_workers=True` AND supporting `start_batch_offset = last_completed_batch_idx + 1` so mid-epoch resume never skips prefetched worker batches; (b) `create_eeg_dataloader` always supplies an isolated `torch.Generator` so PyTorch's `_BaseDataLoaderIter` never mutates global CPU RNG upon `iter(loader)`.
4. **Optimizer, LR Schedule & `EarlyStopping` Parity ([src/training/engine.py](../src/training/engine.py), [configs/phase03_cnn_bilstm.yaml](../configs/phase03_cnn_bilstm.yaml)):** Exact `v17` parity: `torch.optim.Adam(lr=5e-4, betas=(0.9, 0.999), eps=1e-7, weight_decay=0.0)` (never silently swapped to `AdamW`), step-wise `CosineDecayLR(lr_init=5e-4 -> lr_min=1e-5)`, `scaler.unscale_` + `clip_grad_norm_(1.0)`, skipped-AMP-step LR guard, sample-count-weighted epoch loss aggregation, and `inner_validation`-only `EarlyStopping(patience=8)`.

---

## 5. Colab Local SSD Staging, DataLoader & Tesla T4 GPU Benchmarks (`P03.06–P03.08`)

All numbers below come verbatim from live Colab Tesla T4 execution at clean commit `0d5945965824ec67832265bb64fe5b23e48dac8d` (`COLAB_GPU_EXECUTED`, [artifacts/phase03/p03_dataloader_and_gpu_benchmark.json](../artifacts/phase03/p03_dataloader_and_gpu_benchmark.json)):
- **Runtime:** `Tesla T4` (`sm_75`, `15,360 MiB` VRAM, Driver `580.82.07`, `CUDA 13.0`, `cuDNN 92900`, `torch 2.14.1+cu130`, `Python 3.13.18`, `2` vCPUs Xeon `2.00 GHz`, `12.671 GiB` RAM / `11.092 GiB` avail, `112.485 GiB` `/content` SSD free, `5,752 MiB` `/dev/shm`).
- **Drive $\to$ Local SSD Staging (`/content/cache_ssd`):** **`506` Layer-3 & Layer-4 files (`16,431,132,758 B` = `15.3027 GiB`) staged in `168.38 s` (`97.58 MB/s`)**, eliminating all random reads over Google Drive.

### 5.1 Local SSD DataLoader Benchmark (`Fold 0`, `2,082` balanced windows, `B=64`, `33` batches/epoch)

| Config | `nw` | `pin` | `persist` | `non_block` | Cold Ep0 (s) | Warm Ep1 (s) | Warm `ms/batch` | Warm `win/s` | Process-Tree Peak RSS | `/dev/shm` $\Delta$ | Ep0 $\neq$ Ep1 Aug? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nw0_nopin` | `0` | `False` | `False` | `False` | `17.89` | `14.81` | `448.66` | `140.62` | `1,252.4 MiB` (`1.22 GiB`) | `0.000 MiB` | **`True`** |
| `nw0_pin` | `0` | `True` | `False` | `True` | `9.98` | `9.74` | `295.22` | `213.71` | `1,379.3 MiB` (`1.35 GiB`) | `0.000 MiB` | **`True`** |
| `nw2_pin_persist_sync` | `2` | `True` | `True` | `False` | `7.12` | `8.48` | `257.07` | `245.43` | `3,304.8 MiB` (`3.23 GiB`) | `0.055 MiB` | **`True`** |
| **`nw2_pin_persist_async`** | **`2`** | **`True`** | **`True`** | **`True`** | **`7.05`** | **`8.29`** | **`251.16`** | **`251.20`** | **`3,305.4 MiB` (`3.23 GiB`)** | **`0.054 MiB`** | **`True`** |

*Verified invariants:* `persistent_workers_epoch0_vs_epoch1_distinct_verified = True` AND `worker_count_0_vs_2_bit_exact_augmentation_invariance = True`.

### 5.2 CUDA-Synchronized Batch-Size Sweep (`Tesla T4`, `fp32`, `nw=2, pin=True, persist=True`)

| Batch Size | Batches/Ep | Cold Step 1 (`ms`) | Data Load (`ms`) | H2D (`ms`) | Forward (`ms`) | Backward+Clip (`ms`) | Opt (`ms`) | Train Ep (`s`) | Val Ep (`s`) | E2E Ep (`s`) | `win/s` | Peak VRAM Alloc / Res | Host Tree Peak RSS | `nvidia-smi` Util |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16` | `131` | `352.5` | `11.04` | `0.96` | `15.90` | `19.49` | `3.82` | `7.15` | `7.68` | `14.83` | `291.3` | `65.8 / 90.0 MiB` | `5,771 MiB` (`5.64 GiB`) | `12%` |
| `32` | `66` | `325.9` | `47.56` | `1.57` | `16.28` | `21.12` | `4.06` | `6.32` | `3.29` | `9.62` | `329.2` | `99.7 / 116.0 MiB` | `6,092 MiB` (`5.95 GiB`) | `13%` |
| **`64` (Chosen)** | **`33`** | **`366.5`** | **`85.20`** | **`3.02`** | **`12.33`** | **`20.36`** | **`1.89`** | **`4.39`** | **`4.31`** | **`8.70`** | **`474.4`** | **`170.5 / 192.0 MiB`** | **`6,127 MiB` (`5.98 GiB`)** | **`11%`** |
| `128` | `17` | `1,120.8` | `179.32` | `5.80` | `10.23` | `21.07` | `0.58` | `4.70` | `3.14` | `7.84` | `443.1` | `293.5 / 318.0 MiB` | `6,580 MiB` (`6.43 GiB`) | `24%` |

### 5.3 `fp32` vs `amp_fp16` (3 Full Subprocess Epochs, `B=64`) & `torch.compile` Probe

| Execution Mode | Subprocess Wall (`s`) | Engine Mean Epoch (`s`) | Skipped AMP Steps | Best `inner_val` Loss | Final Param L2 Norm | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`fp32` (Canonical Default)** | **`58.96 s`** | **`13.33 s`** | `0` | **`0.01216291`** | `31.575688` | **Adopted default** — bit-exact CUDA determinism & faster wall time |
| `amp_fp16` (`GradScaler` + FP32 loss) | `60.15 s` | `13.71 s` (`0.973x`) | `0` | `0.01312461` | `31.572792` | Supported & verified (`max_abs_err=1.16e-3`, `0` NaN), zero speedup on this `72K` CPU-bound model |
| `torch.compile` (Inductor/Triton) | Cold compile **`20.91 s`** | Warm fwd `2.75 ms` | — | — | — | **Disabled by default** — cold compile overhead exceeds multiple eager epochs |

*Key Bottleneck Finding (`P03-AUD-01`):* At `B=64`, host `mean_data_load_ms = 85.20 ms` accounts for **`~68%`** of each `125.5 ms` step while GPU compute (`forward 12.33 + backward 20.36 + opt 1.89 = 34.58 ms`, VRAM only `170.5 MiB` / `1.14%` of T4, `nvidia-smi` util `11%–24%`) finishes effortlessly. Because Colab's 2-vCPU Xeon DataLoader + `.npy` collation dominates wall time (not TensorCore FLOPs), `amp_fp16` yields `0.973x` speedup on this compact `72,001`-parameter model — whereas `amp_fp16` remains verified and ready for heavier Phase 05 Transformer/ViT models. *(Independent verifier note `P03-AUD-01`: static prose strings at lines 387 & 399 of `p03_dataloader_and_gpu_benchmark.json` still refer to `~1.5s/sub-2s` and `~2 GiB RSS`; this report quotes strictly the exact measured JSON tables above: `4.39 s` train / `8.70 s` E2E / `13.33–15.73 s` full-engine epochs and `5.98 GiB` sweep peak tree RSS.)*

---

## 6. Multi-Epoch Bit-Exact Reproducibility & Real Mid-Epoch OS Interruption / Resume (`P03.09–P03.12`)

Executed live on `Tesla T4` at clean commit `0d5945965824ec67832265bb64fe5b23e48dac8d` (`COLAB_GPU_EXECUTED`, [artifacts/phase03/p03_multiepoch_repro_and_exact_resume.json](../artifacts/phase03/p03_multiepoch_repro_and_exact_resume.json)) on `A1` Fold 0 (`fit_train` `2,082` win/ep + `inner_validation` `3,351` win ONLY; **`outer_test_accessed_during_training_or_selection: false`**; `4` full epochs = `132` optimizer steps; `inner_val_loss` improved monotonically `0.02482241 -> 0.01443286 -> 0.01092500 -> 0.01034068`):

1. **Stage 6 — 2 Independent OS Subprocesses (`Run 1` vs `Run 2`, `seed=42`, `132` steps):** **`all_14_checkpoints_bit_exact: true`** (`exact_equality: true`, `max_abs_err: 0.0`, `rmse: 0.0`, `first_divergence_index: null`) across: (1) fingerprints, (2) `fit_train` normalizer window-ID SHA-256, (3) epoch sampler schedule SHA-256s, (4) all `132` step window-ID sequences, (5) all `132` augmented temporal SHA-256s, (6) Step-1 post-update param L2 norm, (7) all `132` step train losses, (8) all `132` step grad norms, (9) all `132` step LRs, (10) all `4` epoch train losses, (11) all `12` epoch `inner_val` loss/MAE/MSE values, (12) all `72,195` final model params/buffers, (13) all `144,002` final Adam moment tensors, and (14) `EarlyStopping` state + `72,195` `best_inner_val.pt` tensors. `seed=42` vs `seed=43` confirmed true RNG divergence (`seed42_vs_seed43_rng_divergence_verified: true`).
2. **Stage 7 — Real OS Process Exit Mid-Epoch (`--stop-after-global-step 49`, Epoch 1 Batch 16) + Fresh OS `EXACT_DETERMINISTIC_RESUME` (`num_workers=2, persistent_workers=True, prefetch_factor=2`):** **`all_11_resume_invariants_bit_exact: true`** (`max_abs_err: 0.0`, `first_divergence_index: null`) vs uninterrupted `Run 1` across all `132` steps — explicitly verifying Step 50 post-prefetch alignment (`chb01_rec_022_win_000612` exact match!), all `132` batch losses & LRs, `GradScaler` trajectories (**including bit-exact `amp_fp16` mid-epoch resume across `66` steps with `max_abs_err = 0.0`!**), all `144,002` Adam tensors, all `72,195` final & best weights, all `12` `inner_val` metrics, and `EarlyStopping` state.
3. **Cross-GPU Provenance Guard (`T4 sm_75 -> L4 sm_89`):** Verified live on CUDA: `EXACT_DETERMINISTIC_RESUME` fails closed (`CheckpointContractError` listing `changed_fields=['gpu_name', 'gpu_arch_sm']`), whereas `ORDINARY_RESUME` succeeds and records a structured `hardware_transition` audit entry.

---

## 7. Durable Google Drive Checkpoints, 23-Column Streaming Inference & Live GPU Notebooks (`P03.11, P03.13, P03.14`)

Verified in [artifacts/phase03/p03_drive_checkpoint_and_inference_evidence.json](../artifacts/phase03/p03_drive_checkpoint_and_inference_evidence.json) and independently queried live on Google Drive v3 by `lead-verifier` ([artifacts/phase03/independent_verification_receipt.json](../artifacts/phase03/independent_verification_receipt.json)):
- **Generation Checkpoints (`v2.1.0`, `gdrive://EEG_Research/checkpoints/phase03_cnn_bilstm_fold0_seed42/`):** All **`8 / 8` files verified live on Google Drive** with exact byte sizes & MD5s (`best_inner_val.pt` `1,066,257 B` + `.sha256.json` + `best_manifest.json`; `gen_000003.pt` `1,367,503 B` + `.sha256.json`; `gen_000004.pt` `1,367,759 B` + `.sha256.json` + `latest_manifest.json` committed LAST). Wiping local `/content` and pulling from Drive restored `best_inner_val.pt` (`sha256: 9e587f42729e...`) bit-exact (`restored_best_weights_bit_exact: true`). On-CUDA tamper & corrupt-latest fallback to `gen_000001.pt` + anti-mixing rejection (`best_inner_val.pt` carries zero optimizer state) also passed in Stage 3.
- **Decoupled 23-Column `StreamingInferenceEngine` (`gdrive://EEG_Research/experiments/phase03_cnn_bilstm_fold0_seed42/predictions/`):** Pass 1 stopped cleanly after `2` records (`--stop-after-records 2`); Pass 2 (`--resume`) reused those `2` verified chunks and streamed the remaining `21` of `23` Fold-0 records (`53.86 s`), emitting **`15,570` chronological rows** (`inner_validation: 3,363`, `calibration: 6,401`, `outer_test: 5,806` — retaining SPH windows with `sph_mode="countdown"` for Phase 04!) across all **23 required schema columns** (`predictions.csv` `6,118,405 B`, `predictions.jsonl` `13,084,208 B`, `predictions.npz` `303,249 B`, `predictions_manifest.sha256.json` `1,675 B`, all `4 / 4` verified live on Drive). Zero clinical alarm metrics computed; zero `outer_test` tuning.
- **Live GPU Notebook Execution (`nbclient` on `Tesla T4`):** [colab/03_train.ipynb](../colab/03_train.ipynb) (`8` cells, `62.76 s`, `execution_verdict: "PASS"`) and [colab/04_inference.ipynb](../colab/04_inference.ipynb) (`8` cells, `78.07 s`, `15,570` rows, `execution_verdict: "PASS"`).

---

## 8. Independent Verification, Limitations & Phase 04 Handoff

- **Independent `lead-verifier` Audit (`PASS`):** Full regression `pytest tests -v`: **`71 / 71` PASSED** (`266.48 s`: `24` P01 + `25` P02/02.1 + `22` P03); `eeg_ai_audit.py`: **`0` errors, `0` warnings, `0` OS drives** (`src/` `31`, `scripts/` `13`, `colab/` `4`); `paper_citation_audit.py`: **`42` DOIs, `0` placeholders**; live Drive v3 query verified **`8/8`** checkpoints + **`4/4`** predictions; `colab.exe --auth=oauth2 sessions`: **`No active sessions found on server.`**; `pipeline_3e_v17` SHA-1 untouched.
- **Honest Scientific Limitations:** (1) Only a 4-epoch Fold-0 controlled pilot ran in Phase 03 — NO claims can yet be made about full 5-fold event sensitivity, `FAR/h`, `TIW`, `Snyder p`, `AUC-ROC/PR`, or whether PyTorch matches/beats `pipeline_3e_v17`'s clinical performance; (2) Bit-exact determinism is proven on identical `Tesla T4 / CUDA 13.0 / cuDNN 92900 / PyTorch 2.14.1` hardware — NOT across different GPU architectures (`T4` vs `L4`/`A100`, where `ORDINARY_RESUME` applies); (3) Branch A still uses `OFFLINE_NON_CAUSAL_REFERENCE` (`6.60 s` look-ahead; Branch B causal streaming is Phase 06).
- **Phase 04 Handoff Ready:** Phase 04 immediately consumes the live Drive Fold-0 23-column chronological prediction artifacts (`predictions.csv`/`predictions.npz`, `15,570` rows) to build and verify the clinical event evaluator (`DualThresholdVoter`, episode-onset scoring, `TIW`, `Snyder 2008` $p$-value, `Clopper-Pearson 95% CI`), monotonic calibration (`Platt` positive-slope guard vs Temperature Scaling), and distinct `APT` vs `LTT` thresholding (`D5`) — without retraining!

---

## 9. Phần Giáo Trình Tiếng Việt — 10 Chủ Đề Kỹ Thuật Cốt Lõi Phase 03

### 1. `CNN–BiLSTM` hoạt động thế nào?
Mô hình `CNNBiLSTMEntropyModel` là kiến trúc lai 2 nhánh xử lý song song một cửa sổ EEG dài `10 giây` (đã tách 5 băng tần $\delta, \theta, \alpha, \beta, \gamma$ trên 22 kênh $\to$ `110` đặc trưng theo `1,280` bước thời gian ở `128 Hz`):
- **Nhánh Temporal (`CNN` $\to$ `BiLSTM`):** Hai tầng `Conv1D` có bước nhảy (`stride=2`, kernel `7` và `5`) kết hợp `MaxPool1D(4)` nén chuỗi `1,280` điểm xuống còn `80` đặc trưng cục bộ giàu hình thái sóng (gai động kinh, nhịp theta/gamma). Sau đó, `Bidirectional LSTM (32 ẩn mỗi chiều)` quét chuỗi `80` bước từ trái sang phải và từ phải sang trái để tóm tắt diễn biến toàn cửa sổ thành 1 vector `64` chiều (`LayerNorm` $\to$ chiếu xuống `32` chiều).
- **Nhánh Entropy (`MLP`):** Nhận vector `66` chiều (`SE, SPE, PE` của `22` kênh, đã chuẩn hóa Robust Median/IQR **chỉ từ `fit_train`**) đi qua 2 tầng `Linear(66->64->32)` để mô hình hóa mức độ phức tạp phi tuyến của tín hiệu não.
- **Hợp nhất (Fusion):** Ghép `32 + 32 = 64` chiều qua `Linear(64->48->1)` rồi `sigmoid` ra điểm khẩn cấp (`urgency`) trong `(0, 1)`.

### 2. Chuyển TensorFlow/Keras sang PyTorch khác gì?
Chuyển mã không chỉ là "đổi tên hàm" — có **5 cạm bẫy âm thầm** mà Phase 03 đã kiểm toán và vá triệt để:
1. **Strided `padding="same"`:** Keras tự đệm bất đối xứng bên phải nhiều hơn bên trái (`pad=(2,3)` cho `k=7, s=2`), còn PyTorch `nn.Conv1d(..., stride=2, padding="same")` báo lỗi `ValueError` $\to$ phải viết `SamePadConv1d`.
2. **Định nghĩa `momentum` của `BatchNormalization` ngược nhau:** Keras `momentum=0.99` tương đương PyTorch `momentum = 1 - 0.99 = 0.01` (`eps=1e-3`).
3. **Bẫy `dropout` của `nn.LSTM` 1 tầng:** PyTorch **bỏ qua hoàn toàn** `dropout=0.1` khi `num_layers=1`! Ta phải thêm `TemporalInputDropout(p=0.1, timestep_locked=True)` ngay trước `nn.LSTM(dropout=0.0)` để giữ đúng dropout đầu vào của Keras **mà vẫn chạy được nhân hợp nhất `aten::_cudnn_rnn` cực nhanh trên GPU**.
4. **Khởi tạo trọng số & `unit_forget_bias`:** Keras khởi tạo forget-gate bias bằng `1.0`, `weight_ih` kiểu Glorot, `weight_hh` trực giao (`orthogonal_`), còn PyTorch mặc định uniform `±1/sqrt(H)` và có thêm `bias_hh` (`+256` tham số $\to$ `72,001` vs `71,745` của Keras).
5. **Thứ tự chiều tensor:** Keras là `[B, T, C]` còn PyTorch `Conv1d` là `[B, C, T]` — `CNNBiLSTMEntropyModel` hỗ trợ cả 2 layout với kết quả trùng từng bit (`torch.equal`).

### 3. Custom loss cũ trong `pipeline_3e_v17` có vấn đề gì?
Ở `pipeline_3e_v17:L717–721`, nhãn `y_true` có kích thước `(B,)` còn đầu ra `y_pred` từ `Dense(1, sigmoid)` có kích thước `(B, 1)`. Trong TensorFlow/NumPy, phép trừ `y_true - y_pred` không báo lỗi mà tự động nhân rộng (`broadcast`) thành ma trận **`(B, B)`**, lấy nhãn của cửa sổ $i$ trừ cho dự đoán của mọi cửa sổ $j \neq i$ khác trong cùng batch (`AUD-20`)! Kết quả là gradient của từng mẫu bị nhiễu chéo bởi toàn bộ 63 mẫu còn lại trong batch.

### 4. Loss mới (`AsymmetricFocalHuberLoss`) hoạt động ra sao?
[src/training/losses.py](../src/training/losses.py) khóa chặt kích thước (từ chối ngay `(B, 1)` lệch `(B,)` bằng `ValueError`), tắt `autocast` để luôn tính bằng `float32`, và tính đúng từng phần tử $\ell_i = a_i \cdot |e_i|^{1.5} \cdot H_{0.5}(e_i)$:
- **Huber $H_{0.5}(e)$:** Mượt như MSE khi sai số nhỏ ($|e| \le 0.5$) và tuyến tính như MAE khi sai số lớn để chống nhiễu ngoại lai.
- **Trọng số Focal $|e|^{1.5}$:** Tập trung lực cập nhật vào các cửa sổ dự đoán khó, giảm đóng góp của các cửa sổ nền interictal đã dễ phân biệt.
- **Bất đối xứng (`alpha_fn=3.0` vs `alpha_fp=1.0`):** Phạt nặng gấp 3 lần khi mô hình đánh giá thấp cơn sắp tới ($y > p$, bỏ sót cơn) so với cảnh báo nhầm ($y \le p$). Dùng kỹ thuật `double torch.where` nên tại đúng $e = 0$, đạo hàm luôn là `0.0` hữu hạn (không bao giờ nổ `NaN`).

### 5. Vì sao resume huấn luyện bắt buộc phải lưu `optimizer state`?
Bộ tối ưu `Adam` không chỉ dùng gradient hiện tại mà duy trì 2 bộ nhớ trung bình trượt cho từng trong `72,001` tham số (`144,002` phần tử `exp_avg` $m_t$ và `exp_avg_sq` $v_t$ + bộ đếm `step`). Nếu resume chỉ nạp lại trọng số mô hình (`model_state_dict`) mà bỏ quên `optimizer_state_dict` (hoặc trộn nhầm `best_inner_val.pt` với `optimizer` của epoch cuối!), Adam sẽ bị "mất trí nhớ", khởi động lại bước nhảy lớn từ đầu và phá vỡ quỹ đạo hội tụ! Do đó `GenerationCheckpointManager` tách rời hoàn toàn `gen_XXXXXX.pt` (đủ model + optimizer + scheduler + scaler + RNG + sampler) khỏi `best_inner_val.pt` (chỉ có trọng số tốt nhất, cấm nạp optimizer).

### 6. Vì sao resume cần `sampler cursor` (và bẫy `DataLoader prefetch`)?
Khi bật `num_workers=2, prefetch_factor=2, persistent_workers=True`, ngay lúc GPU mới học xong bước `49` (`batch_idx = 15`), các tiến trình worker đã lén đọc trước (prefetch) sẵn các bước `50, 51, 52, 53` vào hàng đợi RAM!
- Nếu dùng biến `dataset.set_epoch(e)` thông thường, worker bền vững (`persistent_workers`) vẫn kẹt ở bản sao `epoch=0` cũ!
- Nếu lưu sai vị trí con trỏ của worker thay vì `last_completed_batch_idx + 1`, khi resume hệ thống sẽ nhảy cóc bỏ qua đúng 4 batch đã prefetch!
`EpochAwareDeterministicSampler` giải quyết triệt để bằng cách nhúng trực tiếp `(epoch, batch_idx, sample_idx, draw_idx)` vào từng yêu cầu mẫu và khởi động lại đúng từ `start_batch_offset = 16` (bước `50`, cửa sổ `chb01_rec_022_win_000612`) — đã kiểm chứng **trùng từng bit (`0.0` sai số) trên Tesla T4 thật across toàn bộ `132` bước**!

### 7. GPU utilization và bottleneck thực tế là gì?
Nhiều người nghĩ chuyển lên GPU T4 là GPU sẽ chạy `90–100%` công suất. Thực tế đo bằng `torch.cuda.Event` và `nvidia-smi` tại `B=64` cho thấy: mỗi bước tốn `125.5 ms`, trong đó **GPU chỉ mất `34.6 ms`** (forward `12.3 ms` + backward `20.4 ms` + optimizer `1.9 ms`, chỉ dùng `170.5 MiB` VRAM / `1.14%` của T4, `nvidia-smi` `11–24%`), còn **`85.2 ms` (`~68%`) là thời gian CPU 2-vCPU của Colab đọc lát cắt memmap từ SSD và gom batch**! Tối ưu số 1 trên Colab cho mô hình gọn (`72K` tham số) vì vậy là staging shard lên local `/content/cache_ssd` (`97.6 MB/s`) + `num_workers=2, pin_memory=True, persistent_workers=True`, giúp tăng tốc tải dữ liệu từ `14.81 s` xuống `8.29 s/epoch`.

### 8. AMP (Automatic Mixed Precision) là gì và khi nào nó thật sự nhanh?
`AMP` (`torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`) chạy phép nhân ma trận/tích chập trên nhân TensorCore ở `float16` (giảm một nửa băng thông bộ nhớ) trong khi giữ bản sao trọng số master và hàm mất mát `AsymmetricFocalHuberLoss` ở `float32` để tránh tràn/triệt tiêu số nhỏ (`GradScaler` tự bỏ qua bước cập nhật và không tăng LR nếu phát hiện `Inf/NaN`). Trên `Tesla T4` với mạng gọn `72K` tham số đang bị nghẽn ở CPU DataLoader (`68%` thời gian bước), `amp_fp16` chạy ổn định (`0` skipped steps) nhưng tốc độ tổng là `13.71 s` vs `13.33 s` của `fp32` (`0.973x` — không nhanh hơn). Vì vậy Phase 03 chọn **`fp32` làm mặc định** (đạt tất định từng bit) và giữ sẵn `amp_fp16` đã kiểm chứng cho các kiến trúc Transformer/ViT nặng hơn ở Phase 05.

### 9. Những gì ĐÃ được benchmark và chứng minh thật trong Phase 03?
- Chuyển đổi `CNN–BiLSTM` khớp sát cấu trúc `pipeline_3e_v17` (`72,001` tham số trainable PyTorch, `max_abs_err < 1e-5` khi gán cùng trọng số) và xác minh nhân hợp nhất **`aten::_cudnn_rnn`** thực sự chạy trên `Tesla T4`.
- Hàm loss `AsymmetricFocalHuberLoss` sửa triệt để lỗi broadcast `(B, B)`, khớp công thức tính tay `0.0671856879`, đạo hàm hữu hạn tại `e=0`.
- Trên **Colab Tesla T4 thật** từ commit sạch `0d59459` (`worktree_dirty=false`): staging `16.43 GB` SSD (`97.58 MB/s`), benchmark DataLoader & batch size `16..128` & `fp32/amp_fp16/torch.compile`, **14/14 mốc kiểm định đa-epoch trùng từng bit (`0.0`) giữa 2 tiến trình OS độc lập (`132` bước)**, **11/11 bất biến resume trùng từng bit (`0.0`) sau khi tắt hẳn tiến trình OS giữa epoch 1 (`step 49`) với `persistent_workers=True`**, lưu/khôi phục checkpoint 2 thế hệ trên Google Drive (`8/8` tệp sống), và xuất `15,570` dòng dự đoán 23 cột theo thứ tự thời gian (`4/4` tệp sống trên Drive) + chạy thật 2 notebook `03_train.ipynb` & `04_inference.ipynb`.

### 10. Những gì CHƯA thể kết luận từ Phase 03?
- **Chưa kết luận chất lượng dự báo lâm sàng:** Phase 03 mới chạy pilot `4` epoch trên `Fold 0` để kiểm chứng kỹ thuật; chưa tính `Event Sensitivity`, `FAR/h`, `TIW`, `Snyder (2008) p-value`, `Clopper-Pearson 95% CI` hay so sánh 4 kiến trúc (việc của Phase 04 & Phase 05).
- **Chưa chứng minh tất định xuyên thế hệ GPU:** Kết quả trùng từng bit (`0.0`) chỉ được chứng minh trên cùng phần cứng/ngăn xếp `Tesla T4 (sm_75) / CUDA 13.0 / cuDNN 92900 / PyTorch 2.14.1`; chuyển sang `L4 (sm_89)` hoặc `A100` phải dùng `ORDINARY_RESUME` (cổng kiểm soát đã khóa cứng điều này).
- **Chưa là hệ thống real-time không rò rỉ tương lai:** Nhánh A vẫn dùng bộ lọc `OFFLINE_NON_CAUSAL_REFERENCE` (`6.60 s` look-ahead của `v17`); nhánh B lọc nhân quả `256 Hz` zero-lookahead được triển khai ở Phase 06.

---

## 10. Phase 03.1 Addendum — In-Loop Durable Cloud Sync, Intra-Loop Deadlines, 9-Axis Identity & Branch A `A0` Reference

Executed live on Google Colab `Tesla T4` + live Google Drive v3 directly from clean published commit **`fe68448a822519c089c84540350570045f104b4a`** (`worktree_dirty: false`, `COLAB_GPU_EXECUTED`, [artifacts/phase03/p03_1_durable_cloud_and_a0_verification.json](../artifacts/phase03/p03_1_durable_cloud_and_a0_verification.json)) and independently verified (`80 / 80` pytest PASS, `0` AST errors across `src/` 33 / `scripts/` 14 / `colab/` 4 / `tests/` 14, live Drive inventory verified, `0` active Colab sessions):

1. **In-Loop Periodic Durable Checkpoint & Inference-Chunk Sync (`src/training/cloud_sync.py`):** `DurableCloudSyncManager` syncs verified training generations (`>= 2` retained remote generations, post-upload SHA-256 verified, `best_manifest.json` / `latest_manifest.json` committed LAST) and per-record inference chunks **inside** `TrainingEngine.run()` and `StreamingInferenceEngine.run()` (supporting both atomic filesystem/mounted-Drive mirrors and `DriveApiV3Backend`).
   - **Test A (`PASS`, live T4 + Drive v3):** Interrupted Fold-0 training mid-Epoch 1 (`step 49`, `6` in-loop sync events), verified live Drive held `gen_000004/05.pt` + sidecars + `best_inner_val.pt` + manifests (`manifest_committed_last_verified: true`), **wiped all local directories (`shutil.rmtree`)**, restored strictly from Google Drive into a fresh empty directory, completed to step `99`, and verified **`max_abs_err == 0.0` (`exact_equality: true`)** across all `99` step losses, `72,195` params/BN buffers, `144,002` Adam moments, `best_inner_val.pt`, and `3` epoch `inner_val` losses (`interruption_class_tested: "controlled_process_stop_with_full_local_cache_wipe"` — explicitly distinguished from an unexpected Google hypervisor crash). Independent post-run Drive v3 query confirmed **`8`** checkpoint files (`gen_000006/07`, `best_inner_val.pt`, sidecars, manifests), **`5`** merged prediction files, and **`46`** (`23 × 2`) synced chunk/sidecar files live on Drive.
2. **Intra-Loop Runtime Budget Deadlines (`engine.py`, `inference.py`, `03_train.ipynb`, `04_inference.ipynb`):** `--max-runtime-seconds` + `--deadline-safety-margin-s` trigger clean in-loop checkpoint/chunk sync and emit `completed=False, status="PARTIAL_BUDGET_STOP"` (never falsely `COMPLETE`; rejected by `can_reuse_completed_training_fold` and tracked under `PARTIAL_FOLDS` with `execution_verdict="PARTIAL"`), then resume cleanly to `status="COMPLETE"` / `execution_verdict="PASS"` (verified in live GPU Tests B & D!).
3. **Single-Source Config Resolver, 9-Axis `ArtifactIdentityContract` & Pre-Import Notebook Git Checkout (`src/training/identity.py`, `colab/{02,03,04}_*.ipynb`):**
   - `ExperimentConfigResolver.resolve_experiment_config` unifies all CLI and notebook overrides and fails closed (`ConfigConflictError`) on patient/branch/model/manifest conflicts.
   - All **9 identity axes** (`dataset_fingerprint`, `split_fingerprint`, `preprocessing_fingerprint` from on-disk L3/L4 shards, `model_fingerprint`, `loss_fingerprint`, `seed_fingerprint`, `experiment_config_fingerprint`, `inference_policy_fingerprint`, `exact_window_ids_sha256` + per-chunk window/target hashes) block stale reuse — verified live on GPU in Test B where switching `sph_mode` from `countdown` $\to$ `plateau` (**identical `15,570` row count!**) rejected all cached chunks (`reused_records=0, recomputed_records=23`).
   - All 3 notebooks (`02`, `03`, `04`) now run pure-stdlib `git checkout <REPO_COMMIT_SHA>` **strictly BEFORE** `sys.path.insert` and any `import src...` (eliminating stale `sys.modules` caching), plus safe `ensure_colab_drive_mount()` handling interactive vs headless kernels without hanging.
4. **Branch A Architecture 1 Upstream-Aligned `A0` Reference Config (`configs/phase03_cnn_bilstm_a0_reference.yaml`):** Framed explicitly as `upstream_aligned_pytorch_reference_not_exact_legacy_reproduction` (`architecture_slot: 1`, NOT a 5th architecture), binding 7-fold `chb01_split_manifest_A0.json`, `128 Hz`, `sph_mode="countdown"`, `static_v17_2to1`, `aug_v0_v17_reference_128hz`, and `30` epochs while preserving all verified bug fixes (`AUD-20`, `LK-02`, 4-role disjointness, `SeedManager`) and keeping `APT` vs `LTT` strictly separate in Phase 04. Test C verified all `7` `A0` folds fail-closed on GPU + 4-step training / 2-record inference smoke + 5-axis `A1 -> A0` rejection.

### Tóm Tắt Tiếng Việt — 4 Nâng Cấp Cốt Lõi của Phase 03.1
1. **Đồng bộ Google Drive định kỳ ngay trong vòng lặp (`DurableCloudSyncManager`):** Thay vì đợi xong cả fold mới chép checkpoint/dự đoán lên Drive (dễ mất trắng nếu Colab hết giờ giữa chừng), hệ thống tự tải lên từng thế hệ checkpoint (`>= 2` thế hệ song song, kiểm tra `SHA-256` sau khi tải xong rồi mới ghi đè `latest_manifest.json` sau cùng) và từng mảnh dự đoán `.jsonl` ngay trong lúc chạy. Thử nghiệm thực tế trên `Tesla T4` đã xóa sạch hoàn toàn thư mục cục bộ giữa Epoch 1, tự khôi phục từ Drive và huấn luyện tiếp cho kết quả **trùng từng bit (`max_abs_err = 0.0`)** suốt 99 bước.
2. **Ngân sách thời gian nội vòng (`--max-runtime-seconds`):** Trước khi chạm giới hạn phiên Colab, vòng lặp huấn luyện/suy luận chủ động dừng an toàn, đồng bộ tiến độ lên Drive, đánh dấu rõ `PARTIAL_BUDGET_STOP` (`completed=False`, `verdict="PARTIAL"`) để tuyệt đối không bao giờ nhầm fold dở dang là đã xong, rồi chạy tiếp mạch lạc đến `COMPLETE` (`PASS`).
3. **Nguồn cấu hình duy nhất + Hợp đồng danh tính 9 trục + `git checkout` trước khi `import src`:** Mọi tham số CLI và notebook đi qua `ExperimentConfigResolver` (báo lỗi ngay nếu lệch `patient`/`branch`/`manifest`), 9 dấu vân tay `ArtifactIdentityContract` chặn triệt để việc tái sử dụng nhầm cache cũ (kể cả khi đổi `sph_mode` từ `countdown` sang `plateau` có cùng đúng `15,570` dòng!), và cả 3 notebook chạy `git checkout` bằng thư viện chuẩn trước khi nạp bất kỳ module `src.*` nào.
4. **Cấu hình tham chiếu `A0` cho Kiến trúc 1 (`CNN–BiLSTM`):** `configs/phase03_cnn_bilstm_a0_reference.yaml` cung cấp điểm quy chiếu PyTorch đồng bộ tham số với nhánh `v17` gốc trên `A0` 7-fold (nhưng vẫn giữ nguyên toàn bộ bản vá chống rò rỉ dữ liệu & lỗi loss, không phải kiến trúc thứ 5), chạy song song với giao thức chính `A1` 5-fold để phục vụ đối chiếu công bằng ở Phase 04–05.
