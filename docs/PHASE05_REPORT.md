# PHASE05_REPORT.md — Branch A Four Paper-Driven Models, Controlled Improvements & Full `chb01` Experiments

> **Phase:** **Phase 05 / 06 — Branch A Full `CHB-MIT / chb01` (`42/42` EDFs, `7/7` Seizures) Four-Model Benchmark, Controlled Ablations, Multi-Seed Stability & Bitwise GPU Determinism**  
> **Gate Status:** **`READY_FOR_REVIEW`** *(`0` tasks marked `ACCEPTED`; awaiting user & ChatGPT sign-off to unlock Phase 06 Branch B)*  
> **Frozen Protocol Lock Commit (Strict Pre-Test Lock):** `f4c87af22ccd3214f9717c43e3f3820c113bbb95` (`2026-12-12T00:33:12+07:00`)  
> **Clean Colab `Tesla T4` Executed Code SHA (`worktree_dirty: false`):** `bb0cadf18b5e17d0823c75cc850003153cf5bd37` *(strict descendant of lock commit `f4c87af`)*  
> **Immutable Legacy Reference:** `pipeline_3e_v17` blob SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a` *(strictly read-only, `git diff` empty)*  
> **Clinical & Epistemic Boundary:** Strictly retrospective single-patient biomedical EEG research software — **NOT** a certified medical device, clinical alarm, or diagnostic system. Because `chb01` Fold-0 `outer_test` was observed during Phase 04–04.1 engineering verification, all Phase 05 `chb01` results are explicitly disclosed as a **locked retrospective single-patient benchmark (`N = 1` patient, `7` seizures)** — never untouched prospective clinical validation.

---

## Table of Contents

- [Part I — 16 Technical Sections (Milestones 05-A through 05-L)](#part-i--16-technical-sections-milestones-05-a-through-05-l)
  - [1. Paper-Driven Literature Review (`19` Verified Papers & Leakage Red Flags)](#1-paper-driven-literature-review-19-verified-papers--leakage-red-flags)
  - [2. Pre-Specified Research Hypotheses (`H1`–`H5`)](#2-pre-specified-research-hypotheses-h1h5)
  - [3. Four Branch A Architecture Designs (Math, Shapes, Receptive Fields & Params)](#3-four-branch-a-architecture-designs-math-shapes-receptive-fields--params)
  - [4. Model Implementation, Registry & Determinism Contracts](#4-model-implementation-registry--determinism-contracts)
  - [5. Feature Representations (`R1` `128 Hz` 5-Band, `R2` `256 Hz` Broadband, `R3` `256 Hz` Native STFT)](#5-feature-representations-r1-128-hz-5-band-r2-256-hz-broadband-r3-256-hz-native-stft)
  - [6. Loss & Class-Imbalance Research (`SOPFocusedPairwiseRankHuberLoss`)](#6-loss--class-imbalance-research-sopfocusedpairwiserankhuberloss)
  - [7. Development Experiment Design (`Milestone 05-F`, Zero `outer_test` Leakage & Lock `f4c87af`)](#7-development-experiment-design-milestone-05-f-zero-outer_test-leakage--lock-f4c87af)
  - [8. Colab `Tesla T4` GPU Benchmarks (`Milestone 05-G`, `fp32` vs `amp_fp16` & 2-vCPU I/O)](#8-colab-tesla-t4-gpu-benchmarks-milestone-05-g-fp32-vs-amp_fp16--2-vcpu-io)
  - [9. Full 27-Fold Locked Main Results (`M1_A0` + `M1_A1`–`M4_A1`, `7/7` Seizures)](#9-full-27-fold-locked-main-results-m1_a0--m1_a1m4_a1-77-seizures)
  - [10. `APT` vs `Strict LTT` vs `Heuristic LTT` (`alpha=0.03, delta=0.10` Verified)](#10-apt-vs-strict-ltt-vs-heuristic-ltt-alpha003-delta010-verified)
  - [11. Honest Comparison Against Archival `DOCX` (`29/42` EDF Subset) & Legacy `v17`](#11-honest-comparison-against-archival-docx-2942-edf-subset--legacy-v17)
  - [12. Six Single-Factor 5-Fold Controlled Scientific Ablations (`ABL1`–`ABL6`, `30` Folds)](#12-six-single-factor-5-fold-controlled-scientific-ablations-abl1abl6-30-folds)
  - [13. Per-Event (`evt_01`–`evt_07`) & Per-Record FA Failure Analysis](#13-per-event-evt_01evt_07--per-record-fa-failure-analysis)
  - [14. Reproducibility: `3`-Seed Stability, `2`-Run Bitwise GPU Proof & Independent Audit](#14-reproducibility-3-seed-stability-2-run-bitwise-gpu-proof--independent-audit)
  - [15. Explicit Scientific Limitations & Prior-Observation Disclosure](#15-explicit-scientific-limitations--prior-observation-disclosure)
  - [16. Matched Phase 06 Branch B Causal Handoff Design](#16-matched-phase-06-branch-b-causal-handoff-design)
- [Part II — Giải Thích Dễ Hiểu Cho Người Học & Vibe Coding Có Kiểm Soát (Tiếng Việt)](#part-ii--giải-thích-dễ-hiểu-cho-người-học--vibe-coding-có-kiểm-soát-tiếng-việt)
- [Part III — 10-Point Evidence-Grounded Independent Critique for ChatGPT](#part-iii--10-point-evidence-grounded-independent-critique-for-chatgpt)

---

# Part I — 16 Technical Sections (Milestones 05-A through 05-L)

## 1. Paper-Driven Literature Review (`19` Verified Papers & Leakage Red Flags)

Milestone `05-B` audited `9` prompt candidate references plus foundational sequence-modeling and 2024–2026 peer-reviewed scalp-EEG seizure-prediction papers ([`artifacts/phase05/p05_b_literature_and_architecture_matrix.json`](../artifacts/phase05/p05_b_literature_and_architecture_matrix.json) & [`docs/RESEARCH_REFERENCES.md`](RESEARCH_REFERENCES.md), totaling **`73` verified DOIs, `14` arXiv IDs, `66` PMID/PMCs, `0` placeholders**):

- **Candidate Source Audit (`8/9` Resolved, `1/9` Explicitly Unresolvable):**
  - Resolved (`VERIFIED`): `10.3390/math14111926`, `10.3389/fnins.2026.1856135` (`PMC13285407`, `FULL_TEXT_VERIFIED`), `PMID: 42208570` (`10.1088/2057-1976/ae744a`), `10.3390/brainsci14080839` (`PMC11352294`, `FULL_TEXT_VERIFIED`), `PMID: 42394103` (`10.3233/SHTI260941`), `10.1016/j.jneumeth.2025.110665`, `10.1016/j.bspc.2025.108470`, and `10.3389/fninf.2026.1888743` (`PMC13661927`, `FULL_TEXT_VERIFIED`).
  - **Explicit Unresolvable Disclosure (`UNVERIFIED_UNRESOLVABLE`):** ScienceDirect PII `S174680942600409X` did **not** resolve across Crossref, OpenAlex, PubMed, Europe PMC, or publisher lookups — zero authors, titles, or equations were fabricated.
- **19-Paper 18-Field Matrix (`14` `FULL_TEXT_VERIFIED`, `5` `ABSTRACT_ONLY`, `0` Retractions):**
  - *Foundational Sequence & Vision Pillars:* Bai, Kolter & Koltun (2018, `arXiv:1803.01271`, dilated causal/non-causal `TCN`); Vaswani et al. (2017, `arXiv:1706.03762`, Pre-LN MHA); Dosovitskiy et al. (2021, `arXiv:2010.11929`, ViT small-data inductive-bias deficit); Xiao et al. (2021, `arXiv:2106.14881`, early convolutional stem stabilizes small-sample ViT); Gu & Dao (2024, `arXiv:2312.00752`, Mamba SSM critique).
  - *2024–2026 EEG Seizure Prediction Peers:* `Zhang, Liu & Cai (2026)` (`10.3390/brainsci16111237`, `PMC13801227`), `Kuang et al. (2026)` (`10.3390/brainsci16111155`, `PMC13801241`), `Meng et al. (2025)` (`10.1016/j.isci.2025.114171`, `PMC12723167`), `Vafaei & Hosseini (2025)` (`10.3390/s25051293`, `PMC11902326`), `Qu et al. (2026)` (`10.34133/cbsystems.0689`), `Chen et al. (2026)` (`10.3389/fninf.2026.1888743`, `PMC13661927`), `Wang et al. (2026)` (`10.3389/fnins.2026.1856135`, `PMC13285407`), `Yuan et al. (2024)` (`10.3390/brainsci14080839`, `PMC11352294`).
- **Critical Leakage Red Flags in Published CHB-MIT Literature:** Published headline numbers `> 95%` on CHB-MIT routinely stem from (i) **shuffled segment-level k-fold CV** across overlapping windows (temporal leakage), (ii) **ictal seizure detection** misframed as prediction, (iii) **dropping uncovered seizures** (`chb01` `6/7`), or (iv) **balanced 1:1 test sets** rather than full continuous `~37 h` interictal evaluation (`Carmo 2024` `PMC11447137`; `Cheng & Goldenholz 2025` `PMC11882366`). Our Phase 05 protocol rejects every one of these traps.

---

## 2. Pre-Specified Research Hypotheses (`H1`–`H5`)

All five hypotheses were pre-specified prior to locked `outer_test` execution (`f4c87af`):
- **`H1` (Architecture Diversity):** Under identical locked 42-EDF `A1` splits, compact inductive-bias architectures (`Multi-Scale CNN–TCN`, `CNN–Temporal Transformer`, and regularized Conv-Stem `Lightweight EEG-ViT`, all `< 200K` params) can match or surpass the refactored `CNN–BiLSTM` (`72K`) baseline while maintaining `< 0.50 FA/h`.
- **`H2` (`256 Hz` High-Gamma Preservation):** Preserving native `256 Hz` (`52–70 Hz` high-gamma, avoiding `v17`'s measured `32.84%` `128 Hz` aliasing) improves preictal sensitivity when paired with a frequency-resolving frontend (`R3` native STFT on `EEG-ViT`), whereas raw `256 Hz` 1D waveform (`R2` on `TCN`) tests whether learned temporal filters can replace explicit 5-band filtering.
- **`H3` (Objective Engineering):** Boosting early-SOP gradients (`0 < y <= 0.70`) and adding an explicit all-pairs positive-vs-negative logit margin ranking term (`SOPFocusedPairwiseRankHuberLoss`) improves preictal-vs-interictal separation (`ROC-AUC`, `AP`, `FAR/h`) over `AsymmetricFocalHuberLoss`.
- **`H4` (Entropy Branch Trade-Off):** The `66`-dim broadband Entropy MLP (`SE`/`SPE`/`PE`) provides useful non-linear complexity cues, but may interact non-trivially with inter-file sleep/circadian drift during `APT` quantile thresholding.
- **`H5` (Protocol & Imbalance Rigor):** `A1` timeline cross-file splitting eliminates `A0` file-local truncation artifacts, and `epoch_resampled_2to1` achieves superior discrimination-to-compute efficiency over `full_unbalanced` training.

---

## 3. Four Branch A Architecture Designs (Math, Shapes, Receptive Fields & Params)

Strictly **4 architectures** registered in [`src/models/registry.py`](../src/models/registry.py) (`M1_A0` and `M1_A1` share Slot 1 `CNN–BiLSTM`), all outputting `(logits [B], probs [B])` with zero ImageNet pretraining and zero hardcoded `chb01` dimensions (`VERIFIED` via direct PyTorch instantiation & [`p05_g_gpu_benchmarks.json`](../artifacts/phase05/p05_g_gpu_benchmarks.json)):

| Slot | Model (`model_id`) | Input Representation & Tensor Flow | Receptive Field / Tokenization | Trainable Params (Buffers) | Branch B Causal Readiness |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **1** | **`CNN–BiLSTM`** ([`cnn_bilstm.py`](../src/models/cnn_bilstm.py)) | `R1` `[B, 110, 1280]` $\to$ `SamePadConv1d(32, k=7, s=2)` $\to$ `Conv1d(64, k=5, s=2)` $\to$ `AvgPool(4)` `[B, 80, 64]` $\to$ `TemporalInputDropout(0.1)` $\to$ cuDNN `BiLSTM(32)` `[B, 64]` + Entropy MLP `[B, 66] -> [B, 32]` $\to$ Fusion `[B, 64] -> 48 -> 1`. | CNN stem `27` samples (`0.2109 s`, stride `16`); BiLSTM covers full `10.0 s` window bidirectionally. | **`72,001`** (`194`) | Offline baseline (`BiLSTM` non-causal; unidirectional GRU/LSTM counterpart for Branch B). |
| **2** | **`Multi-Scale CNN–TCN`** ([`cnn_tcn.py`](../src/models/cnn_tcn.py)) | `R1` `[B, 110, 1280]` (or `R2` `[B, 22, 2560]`) $\to$ parallel stem `k in {3, 7, 15}` (`s=2`, `48->64` ch) $\to$ Stage-2 `Conv(64, k=5, s=2)` (`[B, 64, 320]` on `R1` / `640` on `R2`) $\to$ `6` dilated residual TCN blocks (`k=5`, `d in {1, 2, 4, 8, 16, 24}`) $\to$ dual mean+max pool `[B, 128] -> 32` + optional Entropy MLP `[B, 32]`. | Exact analytical RF = **`1,783` samples**: **`13.93 s`** at `128 Hz` (`> 10.0 s` full window) and **`6.96 s`** at `256 Hz`. Cost $O(L K C)$. | **`136,001`** (`1,806`) on `R1`; **`100,801`** on `R2` | **Direct 1-to-1 causal inheritance** via `causal_padding=True` (verified in code). |
| **3** | **`CNN–Temporal Transformer`** ([`cnn_transformer.py`](../src/models/cnn_transformer.py)) | `R1` `[B, 110, 1280]` $\to$ 3-stage Conv tokenizer (`48 -> 64 -> 64`, total stride `16`) $\to$ `[B, 80, 64]` + `[CLS]` (`81` tokens) $\to$ `2`-layer Pre-LN MHA (`d_model=64`, `4` heads, `6,561` attn entries/head) $\to$ `[CLS]`+mean pool `[B, 32]` + Entropy MLP `[B, 32]`. | Local tokenizer RF `31` samples (`0.2422 s`, `0.125 s/token`); global self-attention over full `10.0 s` window. | **`170,465`** (`355`) | **Direct causal inheritance** via `causal_attention=True` (`140,897` params on `R2`). |
| **4** | **`Lightweight EEG-ViT`** ([`eeg_vit.py`](../src/models/eeg_vit.py)) | `R3` `[B, 22, 2560]` $\to$ in-graph native EEG STFT (`n_fft=128`, `hop=32`, `2–72 Hz`, `[B, 22, 36, 80]`) $\to$ 2D Conv stem (`24 -> 32`, `[B, 32, 18, 40]`) $\to$ 2D PatchEmbed `k=(3,4)` $\to$ `6×10 = 60` patches + `[CLS]` (`61` tokens, `d=64`) $\to$ `3`-layer Pre-LN Transformer (`4` heads, `FFN=192`, `3,721` attn entries/head) + Entropy MLP. | STFT frame `0.5 s` (`0.125 s` hop); each patch spans **`12.0 Hz × 1.0 s`**; global 2D spectro-temporal self-attention across full `10.0 s × 2–72 Hz`. | **`176,481`** (`306`) on `R3` & `R1` | Zero ImageNet weights; buffer-causal inside `10 s` window once Layer-2 look-ahead is replaced by causal `sosfilt` on Layer 1! |

---

## 4. Model Implementation, Registry & Determinism Contracts

- All four architectures inherit `BaseEEGForecastingModel` in [`src/models/registry.py`](../src/models/registry.py), run cleanly under `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `allow_tf32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and domain-isolated `SeedManager` streams (`PYTHONHASHSEED=42`).
- Every configuration ([`configs/phase05_cnn_bilstm_a0_reference.yaml`](../configs/phase05_cnn_bilstm_a0_reference.yaml), [`phase05_cnn_bilstm_a1.yaml`](../configs/phase05_cnn_bilstm_a1.yaml), [`phase05_cnn_tcn_a1.yaml`](../configs/phase05_cnn_tcn_a1.yaml), [`phase05_cnn_transformer_a1.yaml`](../configs/phase05_cnn_transformer_a1.yaml), [`phase05_eeg_vit_a1.yaml`](../configs/phase05_eeg_vit_a1.yaml)) enforces 9-axis `ArtifactIdentityContract` fingerprinting and durable in-loop Google Drive sync (`keep_remote_generations=2`, SHA-256 read-back, manifests committed last).

---

## 5. Feature Representations (`R1` `128 Hz` 5-Band, `R2` `256 Hz` Broadband, `R3` `256 Hz` Native STFT)

1. **`R1` (`128 Hz` 5-Band Layer 4 `X_multiband`, `[5, 22, 1280]` = `563 KB/window`):** Verbatim `pipeline_3e_v17` Module 6 reference (`delta/theta/alpha/beta/gamma` 4th-order Butterworth `sosfiltfilt` + per-window Z-score + 41-tap FIR `128 Hz` decimation). Carries `OFFLINE_NON_CAUSAL_REFERENCE` (`6.60 s` look-ahead) and `32.84%` `58–64 Hz` high-gamma aliasing.
2. **`R2` (`256 Hz` Broadband Layer 2 `filtered_eeg_uv`, `[22, 2560]` = `225 KB/window`):** Full `256 Hz` `0.5–70 Hz` continuous waveform with per-window per-channel Z-score inside [`src/training/datasets.py`](../src/training/datasets.py) (`2.5×` smaller memmap disk read than `R1`, zero `128 Hz` aliasing, `OFFLINE_NON_CAUSAL_REFERENCE` in Branch A).
3. **`R3` (`256 Hz` Native STFT Frontend on Layer 2 `filtered_eeg_uv`):** Computes deterministic in-graph `torch.stft` (`n_fft=128`, `hop=32`, Hann window, reflect pad) keeping **`36` frequency bins (`2.0–72.0 Hz`, explicitly preserving unaliased `52–70 Hz` high-gamma!) × `80` time frames (`0.125 s` hop)** $\to$ log-magnitude `[B, 22, 36, 80]`. Fast on GPU (`6.89 s/ep` train!) because it streams compact `225 KB/window` Layer-2 shards rather than `563 KB/window` Layer-4 shards.

---

## 6. Loss & Class-Imbalance Research (`SOPFocusedPairwiseRankHuberLoss`)

Implemented in [`src/training/losses.py`](../src/training/losses.py) (`L185–L286`, evaluated strictly in `float32` even under AMP):

$$\mathcal{L}_{\text{SOP-RankHuber}}(\mathbf{z}, \mathbf{y}) = \frac{\sum_{i=1}^{B} w_i^{\text{SOP}}\,\mathcal{L}_{\text{AFH}}(z_i, y_i)}{\sum_{i=1}^{B} w_i^{\text{SOP}}} + \lambda_{\text{rank}} \cdot \frac{1}{|P|\,|N|} \sum_{i \in P} \sum_{j \in N} \max\!\bigl(0,\; m - (z_i - z_j)\bigr)$$

where $w_i^{\text{SOP}} = 1 + \beta_{\text{early}}\,\mathbb{I}[0 < y_i \le y_{\text{cap}}]$ with locked parameters $\delta = 0.5$, $\gamma = 1.5$, $\alpha_{\text{fn}} = 3.0$, $\alpha_{\text{fp}} = 1.0$, $\beta_{\text{early}} = 0.75$ (`+75%` weight on early preictal windows `[~600 s..1800 s]` before onset so near-SPH windows do not dominate gradients), $y_{\text{cap}} = 0.70$, $\lambda_{\text{rank}} = 0.25$, and logit margin $m = 1.0$. Paired with `epoch_resampled_2to1` (`2:1` interictal:preictal epoch resampling with deterministic `SeedManager` draws) vs controlled ablations `AsymmetricFocalHuberLoss` (`ABL4`), `BinaryFocalWithLogitsLoss` (dev screen), and `full_unbalanced` (`ABL6`).

---

## 7. Development Experiment Design (`Milestone 05-F`, Zero `outer_test` Leakage & Lock `f4c87af`)

Milestone `05-F` ([`artifacts/phase05/p05_f_development_selection_and_protocol_lock.json`](../artifacts/phase05/p05_f_development_selection_and_protocol_lock.json)) screened **`11` candidates across `A1` Folds `0, 1` (`22` fold runs)** using **`fit_train -> inner_validation, calibration` ONLY** on clean commit `6d36c6b8d25ab4f4b4931348080dba109b2b53e2`:

- **Cryptographic Anti-Leakage Proof (`lead-verifier`):** Independently verified that **`22 / 22`** fold scorecards recorded **`outer_test_accessed == False`** and **`outer_test_rows_present == 0`**, and verified via `git merge-base --is-ancestor` that protocol lock commit **`f4c87af22ccd3214f9717c43e3f3820c113bbb95`** (`2026-12-12T00:33:12+07:00`) strictly preceded Wave 3 locked `outer_test` commit `bb0cadf18b5e17d0823c75cc850003153cf5bd37` (`2026-12-12T03:17:18+07:00`).

| Candidate ID (`A1` Folds `0, 1`, `outer_test = 0` rows) | Model | Rep | Loss / Policy | Mean `cal AP` | Mean `inner_val AP` | Mean `cal ROC` | Mean `cal APT Sens` | Mean `cal APT FAR/h` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `dev_p0_cnn_bilstm_r1` | `cnn_bilstm` | `R1` `128 Hz` | `AsymFocalHuber` | `0.1567` | `0.4960` | `0.7719` | `0.00` | `0.1939` |
| `dev_p0_cnn_tcn_r1` | `cnn_tcn` | `R1` `128 Hz` | `AsymFocalHuber` | `0.1905` | `0.3839` | `0.8113` | `0.25` | `0.2573` |
| `dev_p0_cnn_tcn_r2_256hz` | `cnn_tcn` | `R2` `256 Hz` | `AsymFocalHuber` | `0.2195` | `0.3920` | `0.8232` | `0.25` | `0.2573` |
| `dev_p0_cnn_transformer_r1` | `cnn_transformer` | `R1` `128 Hz` | `AsymFocalHuber` | `0.2101` | `0.4420` | `0.8314` | `0.25` | `0.3206` |
| **`dev_p0_eeg_vit_r3_256hz`** | **`eeg_vit`** | **`R3` `256 Hz` STFT** | `AsymFocalHuber` | **`0.2362`** | `0.3858` | **`0.8436`** | `0.25` | `0.3245` |
| `dev_p0_eeg_vit_r1_128hz` | `eeg_vit` | `R1` `128 Hz` STFT | `AsymFocalHuber` | `0.1725` | `0.3977` | `0.7834` | `0.25` | `0.3206` |
| **`dev_p1_loss_rank_huber`** | **`cnn_tcn`** | `R1` `128 Hz` | **`SOPPairwiseRankHuber`** | **`0.2371`** | `0.4112` | `0.8319` | **`0.75`** | **`0.2573`** |
| `dev_p2_loss_binary_focal` | `cnn_tcn` | `R1` `128 Hz` | `BinaryFocal` | `0.2177` | `0.3509` | `0.7988` | `0.75` | `0.3879` |
| `dev_p3_imbalance_full` | `cnn_tcn` | `R1` `128 Hz` | `full_unbalanced` | `0.1880` | `0.2859` | `0.7565` | `0.00` | `0.2573` |
| `dev_p4_sph_countdown` | `cnn_tcn` | `R1` `128 Hz` | `sph=countdown` | `0.1875` | `0.3875` | `0.8160` | `0.25` | `0.3206` |
| `dev_p5_sph_plateau` | `cnn_tcn` | `R1` `128 Hz` | `sph=plateau` | `0.1920` | `0.3769` | `0.8184` | `0.50` | `0.3206` |

- **Locked Protocol Decisions (`f4c87af`):** `SOPFocusedPairwiseRankHuberLoss` won Group B decisively (`cal AP 0.2371`, `cal Sens 0.75`, `FAR 0.2573/h`) and was locked across all four `A1` models (`M1_A1`–`M4_A1`, keeping `AsymmetricFocalHuberLoss` on `M1_A0` reference); `R3` (`256 Hz` native STFT) beat `R1` on `EEG-ViT` (`0.2362` vs `0.1725`, `+0.0637` cal AP) and was locked for `M4_A1`; `epoch_resampled_2to1` beat `full_unbalanced`; `M1_A1`/`M2_A1`/`M3_A1` shared canonical `R1` (`128 Hz` 5-band) as a controlled cross-architecture anchor while `R2` (`256 Hz` on `TCN`) was tested cleanly as single-factor ablation `ABL2`!

---

## 8. Colab `Tesla T4` GPU Benchmarks (`Milestone 05-G`, `fp32` vs `amp_fp16` & 2-vCPU I/O)

Measured on live Google Colab **`Tesla T4`** (`14.56 GiB` VRAM, `CUDA 13.0`, `cuDNN 92900`, `torch 2.14.1+cu130`, `2 vCPU`, `12.67 GiB` RAM, `/content/cache_ssd`, `outer_test_windows_loaded == 0`, [`artifacts/phase05/p05_g_gpu_benchmarks.json`](../artifacts/phase05/p05_g_gpu_benchmarks.json)):

| Spec (`B = 64`, `nw = 2`) | Params | `fp32` Train / Total (`s/ep`) | `fp32` Thru (`win/s`) | `fp32` Peak VRAM (`MiB`) | `amp_fp16` Train / Total (`s/ep`) | `amp_fp16` Peak VRAM (`MiB`) | 23-Col Inference (`ms/win`, `win/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn_bilstm_r1_128hz` | `72,001` | `15.28 / 18.40` | `136.3` | `203.7` | **`9.89 / 13.07`** | `197.5` | `1.461 ms` (`684.5`) |
| `cnn_tcn_r1_128hz` | `136,001` | `10.40 / 13.86` | `200.3` | `543.4` | `10.87 / 14.21` | `332.2` | `1.624 ms` (`615.7`) |
| `cnn_tcn_r2_256hz` | `100,801` | `7.17 / 9.92` | `290.2` | `790.0` | `7.44 / 10.26` | `450.1` | `1.016 ms` (`983.8`) |
| `cnn_transformer_r1_128hz` | `170,465` | `9.85 / 13.04` | `211.3` | `223.7` | `10.09 / 13.39` | `196.3` | `1.405 ms` (`711.9`) |
| **`eeg_vit_r3_256hz_stft`** | **`176,481`** | **`6.89 / 9.59`** | **`302.1`** | `391.2` | `7.43 / 10.26` | `232.7` | **`0.912 ms` (`1,096.4`)** |
| `eeg_vit_r1_128hz_stft` | `176,481` | `9.83 / 13.02` | `211.9` | `412.2` | `9.76 / 13.01` | `213.5` | `1.468 ms` (`681.2`) |

- **Systems Finding (`VERIFIED`):** All four models consume `< 5.5%` of T4 VRAM (`196–790 MiB`), and **`eeg_vit_r3_256hz_stft` is the fastest architecture end-to-end (`6.89 s/ep` train, `0.912 ms/win` inference)** because Layer-2 `256 Hz` memmap shards (`225 KB/win`) cut 2-vCPU host DataLoader I/O by **`2.5×`** compared to Layer-4 `128 Hz` 5-band shards (`563 KB/win`). Consequently, `fp32` ties or beats `amp_fp16` on Conv/TCN/Transformer/ViT models (avoiding `GradScaler` overhead) and was kept locked for maximum numerical determinism.

---

## 9. Full 27-Fold Locked Main Results (`M1_A0` + `M1_A1`–`M4_A1`, `7/7` Seizures)

All `5` main models (`27/27` locked folds, `42/42` EDFs, `7/7` unique seizures `chb01_evt_01..chb01_evt_07`, `40.1208 h` evaluated monitoring, `36.7014 h` `A1` / `37.3903 h` `A0` interictal exposure) were independently recalculated from per-fold & 7-seizure ledgers with **`max_abs_diff = 5.551e-17`** ([`artifacts/phase05/p05_h_i_main_experiments_27folds_summary.json`](../artifacts/phase05/p05_h_i_main_experiments_27folds_summary.json), [`independent_verification_receipt.json`](../artifacts/phase05/independent_verification_receipt.json)):

### 9.1 Pooled & Per-Fold Main Comparison Table (`APT` Primary Operating Regime, `seed = 42`)

| Key | Model & Protocol (`Rep`) | Folds | `TP/7` (`Sens`, `95% CP CI`) | `FA` (`FAR/h` / `FAR_el/h`) | `TIW_inter` | Med / Mean `WT (s)` | Snyder `p_Pois` / `p_TIW` | Mean Fold `ROC-AUC` | Mean Fold `AP` (`Trap PR`) | Pooled OOF `AP` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_A0`** | `CNN–BiLSTM` Ref (`A0`, `R1`) | `7/7` | `3/7` (`42.86%`, `[9.9, 81.6]`) | `20` (`0.5349` / `0.6548`) | `9.51%` | `292.0 / 401.0` | `0.1990` / `0.0224` | `0.8711 ± 0.0454` | `0.2544 ± 0.1331` (`0.2524`) | `0.1920` |
| **`M1_A1`** | `CNN–BiLSTM` (`A1`, `R1`) | `5/5` | `3/7` (`42.86%`, `[9.9, 81.6]`) | `13` (`0.3542` / `0.4029`) | `5.06%` | `292.0 / 623.0` | `0.0831` / `0.0039` | `0.8564 ± 0.0866` | `0.2882 ± 0.1414` (`0.2871`) | `0.2609` |
| **`M2_A1`** | `Multi-Scale CNN–TCN` (`A1`, `R1`) | `5/5` | `3/7` (`42.86%`, `[9.9, 81.6]`) | `11` (`0.2997` / `0.3407`) | `5.65%` | `440.0 / 718.0` | `0.0563` / `0.0053` | `0.8530 ± 0.0996` | `0.3000 ± 0.1157` (`0.2987`) | `0.2786` |
| **`M3_A1`** | `CNN–Transformer` (`A1`, `R1`) | `5/5` | `2/7` (`28.57%`, `[3.7, 71.0]`) | `7` (`0.1907` / `0.2095`) | `4.46%` | `1044.5 / 1044.5` | `0.1209` / `0.0359` | `0.7947 ± 0.1252` | `0.2716 ± 0.1105` (`0.2705`) | `0.2023` |
| **`M4_A1`** | **`Lightweight EEG-ViT` (`A1`, `R3`)** | **`5/5`** | **`5/7` (`71.43%`, `[29.0, 96.3]`)** | **`15` (`0.4087` / `0.4779`)** | **`6.19%`** | **`1685.0 / 1307.8`** | **`0.00281` / `1.72e-5`** | **`0.8910 ± 0.0239`** | **`0.3374 ± 0.0949` (`0.3364`)** | **`0.3055`** |

### 9.2 Per-Fold Breakdown of All Four `A1` Primary Models (`APT`)

| Model | Fold 0 (`evt_01, 02`) `TP / FA / ROC / AP` | Fold 1 (`evt_03, 04`) `TP / FA / ROC / AP` | Fold 2 (`evt_05`) `TP / FA / ROC / AP` | Fold 3 (`evt_06`) `TP / FA / ROC / AP` | Fold 4 (`evt_07`) `TP / FA / ROC / AP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`M1_A1`** | `0/2 · 2 FA · 0.8975 · 0.4001` | `1/2 · 2 FA · 0.9273 · 0.4988` | `1/1 · 1 FA · 0.9058 · 0.2333` | `1/1 · 6 FA · 0.8632 · 0.2001` | `0/1 · 2 FA · 0.6881 · 0.1085` |
| **`M2_A1`** | `0/2 · 1 FA · 0.9033 · 0.4036` | `1/2 · 2 FA · 0.9079 · 0.3805` | `1/1 · 3 FA · 0.9049 · 0.2375` | `1/1 · 4 FA · 0.8951 · 0.3778` | `0/1 · 1 FA · 0.6540 · 0.1007` |
| **`M3_A1`** | `0/2 · 0 FA · 0.6290 · 0.1594` | `1/2 · 1 FA · 0.9076 · 0.3969` | `0/1 · 1 FA · 0.9036 · 0.2542` | `1/1 · 4 FA · 0.8776 · 0.4013` | `0/1 · 1 FA · 0.6555 · 0.1464` |
| **`M4_A1`** | `0/2 · 1 FA · 0.8910 · 0.3596` | **`2/2` · 3 FA · 0.9073 · 0.4798** | **`1/1` · 3 FA · 0.8797 · 0.1905** | **`1/1` · 7 FA · 0.8536 · 0.2930** | **`1/1` · 1 FA · `0.9235` · `0.3638`** |

![Main Models ROC-AUC and PR-AUC Comparison](../artifacts/phase05/figures/fig01_main_models_roc_pr_comparison.png)

![Learning Curves Across All Four Architectures](../artifacts/phase05/figures/fig02_learning_curves_four_architectures.png)

- **Key Result:** **`M4_A1` (`Lightweight EEG-ViT`, `R3` `256 Hz` Native STFT)** is the **sole locked main model** achieving statistically significant above-chance sensitivity under **both** Snyder Poisson (`p = 0.00281 < 0.05`) and Snyder TIW (`p = 1.72e-5`), winning **every single ranking metric** (`ROC-AUC = 0.8910 ± 0.0239`, `AP = 0.3374 ± 0.0949`, `Trap PR-AUC = 0.3364`, `Pooled OOF AP = 0.3055`) while keeping `FAR = 0.4087/h < 0.50/h` and achieving **`1,685.0 s` (`28.1 min`) median warning time**!

---

## 10. `APT` vs `Strict LTT` vs `Heuristic LTT` (`alpha=0.03, delta=0.10` Verified)

- **Independent JSON Audit (`lead-verifier`):** Every one of the `13` locked suites (`67 / 67` folds) ran `ltt_pooled` and `ltt_heuristic_pooled` under the exact frozen config **`alpha = 0.03, delta = 0.10`** (`contiguous_block = 900 s`, `partial_block_policy = "drop_under_min_fraction"`, `B_min(0.03, 0.10) = 76` independent blocks) — explicitly confirming the locked JSON values over `#138`'s board-prose typo of `alpha=0.05`.
- **Empirical Outcome Across All `67 / 67` Folds:**
  - **`Strict LTT` (`allow_heuristic_fallback = False`):** **`67 / 67` folds `ABSTAINED`** (`thr = inf`, `TP = 0/7`, `FA = 0`, `TIW = 0.00%`, `LTT_ABSTAINED_NO_CERTIFIED_THRESHOLD`).
  - **`Heuristic LTT` (`allow_heuristic_fallback = True`, `contiguous_block = 900 s`):** **`67 / 67` folds ALSO `ABSTAINED`** (`TP = 0/7`, `FA = 0`) because each single `chb01` calibration split contains only `~24–33` valid `15-min` blocks `< B_min(0.03, 0.10) = 76`, so Fixed-Sequence Testing rejects even the most conservative candidate $\lambda_1 = 1.0$ ($p_0 = 0.97^{32} = 0.3773 > 0.10$) before assumption-gating is even reached!
- **Scientific Lesson:** `APT` is verified as the sole operational thresholding method on short single-patient scalp-EEG splits (`~7–8 h` calibration/fold), while `LTT`'s `67/67` fail-closed abstention proves our evaluation layer refuses to issue counterfeit risk certificates.

---

## 11. Honest Comparison Against Archival `DOCX` (`29/42` EDF Subset) & Legacy `v17`

| Dimension | Archival `DOCX` Historical Report (`v16/v17` arch) | Phase 05 `M1_A0` (`A0` Ref) | Phase 05 `M1_A1` (`A1` Ref) | Phase 05 `M4_A1` (`EEG-ViT R3`) |
| :--- | :---: | :---: | :---: | :---: |
| **EDF / Interictal Scope** | **`29 / 42` EDF subset** (`24.41 h` interictal — proven in Phase 01) | **`42 / 42` EDFs** (`37.39 h` interictal) | **`42 / 42` EDFs** (`36.70 h` interictal) | **`42 / 42` EDFs** (`36.70 h` interictal) |
| **Evaluator Integrity** | Legacy Module 8/9 (`AUD-22/23/27` coupled `thr`, always-on loophole, no `TIW`/`Snyder`) | Locked `v4.1.0` (decoupled 3-thr, onset matching, `TIW`, `Snyder`, `95% CI`) | Locked `v4.1.0` | Locked `v4.1.0` |
| **Event Sensitivity (`TP/7`)** | `5/7` (`71.4%`, missed `evt_03`, `evt_05`) | `3/7` (`42.86%`) | `3/7` (`42.86%`) | **`5/7` (`71.43%`)** |
| **`FAR/h` & `TIW_inter`** | `0.410/h` (`10 FA / 24.41 h`); `TIW` *unreported* | `0.5349/h` (`20 FA`); `9.51%` | `0.3542/h` (`13 FA`); `5.06%` | **`0.4087/h` (`15 FA`); `6.19%`** |
| **Window `ROC-AUC` / `AP`** | `0.792 ± 0.114` / `0.272 ± 0.146` *(on 29 EDFs!)* | `0.8711 ± 0.0454` / `0.2544` | `0.8564 ± 0.0866` / `0.2882` | **`0.8910 ± 0.0239` / `0.3374`** |
| **Median Warning Time** | `570 s` | `292.0 s` | `292.0 s` | **`1,685.0 s`** |

- **Why Direct Numerical Comparison Requires Scope Normalization:** Adding the `13` extra pure-interictal EDFs (`chb01_31..chb01_46`, `+12.98 h` of continuous interictal EEG) lowers preictal prevalence from `~10.9%` (`29`-EDF subset) to **`8.26%` (`A1`) / `6.53%` (`A0`)** and exposes the detector to `53%` more false-alarm opportunities. Even under this strictly harder 42-EDF regime + fixed-SOP onset matching (closing `v17`'s always-on loophole), **`M4_A1` beats the archival `DOCX` on `ROC-AUC` (`+0.099`, `4.8×` tighter std), `AP` (`+0.065`), `FAR/h` (`0.4087` vs `0.410`), and median warning time (`1,685 s` vs `570 s`)** while matching `5/7` (`71.43%`) event sensitivity!

---

## 12. Six Single-Factor 5-Fold Controlled Scientific Ablations (`ABL1`–`ABL6`, `30` Folds)

All **`6 / 6`** single-factor 5-fold ablations (`30` locked folds, including bonus `ABL6`, [`artifacts/phase05/p05_j_controlled_ablations_and_multiseed_summary.json`](../artifacts/phase05/p05_j_controlled_ablations_and_multiseed_summary.json)) vary **strictly one factor** from their parent anchor (`M4_A1` for `ABL1`; `M2_A1` for `ABL2`–`ABL6`):

| Ablation (`A1` `5/5` Folds) | Single Factor Varied (vs Anchor) | `TP/7` (`Sens`) | `FA` (`FAR/h`) | `TIW` | Med `WT (s)` | Snyder `p_Pois` | Mean Fold `ROC` ($\Delta$) | Mean Fold `AP` ($\Delta$) | Pooled OOF `AP` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Anchor `M4_A1`* | *`EEG-ViT` `R3` `256 Hz` STFT* | *`5/7` (`71.43%`)* | *`15` (`0.4087`)* | *`6.19%`* | *`1685.0`* | *`0.00281`* | *`0.8910`* | *`0.3374`* | *`0.3055`* |
| **`ABL1_eeg_vit_r1_128hz`** | `R1` `128 Hz` vs `R3` `256 Hz` (`M4_A1`) | `4/7` (`57.14%`, `-14.3%`) | `9` (`0.2452`) | `6.55%` | `1086.5` | `0.00413` | `0.8859` (`-0.0051`) | `0.3289` (`-0.0085`) | `0.3518` |
| *Anchor `M2_A1`* | *`CNN–TCN` `R1`, Ent=On, RankHuber, `exclude`, `2:1`* | *`3/7` (`42.86%`)* | *`11` (`0.2997`)* | *`5.65%`* | *`440.0`* | *`0.05632`* | *`0.8530`* | *`0.3000`* | *`0.2786`* |
| **`ABL2_cnn_tcn_r2_256hz`** | `R2` `256 Hz` raw vs `R1` `128 Hz` (`M2_A1`) | `2/7` (`28.57%`, `-14.3%`) | `8` (`0.2180`) | `5.99%` | `478.5` | `0.14968` | `0.8594` (`+0.0064`) | `0.3028` (`+0.0028`) | `0.2433` |
| **`ABL3_cnn_tcn_temporal_only`** | Entropy OFF vs ON (`M2_A1`) | **`6/7` (`85.71%`, `+42.9%`)** | `14` (`0.3815`) | `4.22%` | `277.0` | **`0.00014`** | `0.8422` (`-0.0108`) | `0.2563` (`-0.0437`) | `0.2483` |
| **`ABL4_cnn_tcn_asymmetric_huber`** | `AsymFocalHuber` vs `SOPRankHuber` (`M2_A1`) | `4/7` (`57.14%`, `+14.3%`) | `15` (`0.4087`) | `3.42%` | `1144.5` | `0.02279` | `0.8103` (`-0.0427`) | `0.3246` (`+0.0246`) | `0.3183` |
| **`ABL5_cnn_tcn_sph_countdown`** | `sph=countdown` vs `exclude` (`M2_A1`) | `4/7` (`57.14%`, `+14.3%`) | `12` (`0.3270`) | `4.02%` | `707.0` | `0.01103` | `0.8513` (`-0.0017`) | `0.3373` (`+0.0373`) | `0.3193` |
| **`ABL6_cnn_tcn_full_unbalanced`** | `full_unbalanced` vs `2:1` (`M2_A1`) | `3/7` (`42.86%`, `0.0%`) | `14` (`0.3815`) | `5.21%` | `1427.0` | `0.09819` | `0.8323` (`-0.0207`) | `0.2687` (`-0.0313`) | `0.2489` |

![APT vs LTT and Six Single-Factor Ablations](../artifacts/phase05/figures/fig03_apt_vs_ltt_and_ablations.png)

---

## 13. Per-Event (`evt_01`–`evt_07`) & Per-Record FA Failure Analysis

### 13.1 Exact 7-Seizure Event Detection Matrix (`APT`, Verified from Ledgers)

| Suite | `evt_01` (F0, `rec_003`) | `evt_02` (F0, `rec_004`) | `evt_03` (F1, `rec_015`) | `evt_04` (F1, `rec_016`) | `evt_05` (F2, `rec_018`) | `evt_06` (F3, `rec_021`) | `evt_07` (F4, `rec_026`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_A0`** | `TP (171s)` | `FN_MISS` | `FN_MISS` | `TP (740s)` | `FN_MISS` | `TP (292s)` | `FN_MISS` |
| **`M1_A1`** | `FN_MISS` | `FN_MISS` | `TP (1402s)` | `FN_MISS` | `TP (175s)` | `TP (292s)` | `FN_MISS` |
| **`M2_A1`** | `FN_MISS` | `FN_MISS` | `FN_MISS` | `TP (1422s)` | `TP (440s)` | `TP (292s)` | `FN_MISS` |
| **`M3_A1`** | `FN_MISS` | `FN_MISS` | `FN_MISS` | `TP (1797s)` | `FN_LATE` | `TP (292s)` | `FN_MISS` |
| **`M4_A1` (`seed=42`)** | `FN_MISS` | `FN_MISS` | **`TP (1749s)`** | **`TP (575s)`** | **`TP (1685s)`** | **`TP (1758s)`** | **`TP (772s)`** |
| `MS_eeg_vit_seed123` | `FN_MISS` | `FN_MISS` | `FN_MISS` | `FN_MISS` | `TP (1620s)` | `TP (968s)` | `TP (747s)` |
| `MS_eeg_vit_seed2026` | **`TP (151s)`** | **`TP (627s)`** | `FN_MISS` | `TP (580s)` | `TP (1660s)` | `TP (292s)` | `FN_MISS` |
| **`ABL3` (No Entropy)** | **`TP (76s)`** | **`TP (262s)`** | `FN_MISS` | **`TP (1797s)`** | **`TP (1610s)`** | **`TP (292s)`** | **`TP (137s)`** |

![CHB01 Seizure Alarm Timeline](../artifacts/phase05/figures/fig04_chb01_seizure_alarm_timeline.png)

### 13.2 Deep Failure Diagnosis (`VERIFIED` from Per-Fold & Alarm Episode Ledgers)
1. **Why `M4_A1` Achieved `5/7 (71.43%)` & `AP = 0.3374` (`< 0.50` Target):**
   - *High-Gamma Breakthrough on `evt_07` (Fold 4):* All three `128 Hz` models collapsed on Fold 4 (`ROC = 0.654–0.688`, `AP = 0.101–0.146`, `0/1` TP), whereas `M4_A1` (`256 Hz` native STFT preserving `52–70 Hz`) jumped to **`ROC = 0.9235, AP = 0.3638, TP = 1/1 (772 s)`**!
   - *Why `AP < 0.50` on Full 42 EDFs:* With non-SPH preictal prevalence of only **`8.26%`** (`2,378 / 28,803` windows across `40.12 h`, vs `6.53%` on `A0`), `M4_A1`'s `AP = 0.3374` already represents **`4.08×`** random chance (`0.0826`); achieving `AP >= 0.50` across `36.7 h` of heterogeneous pediatric sleep/wake EEG requires patient-invariant vigilance normalization (`LK-05`) rather than deeper networks alone.
   - *Why `evt_01` & `evt_02` Were Missed at `seed=42`:* On Fold 0, `M4_A1` ranked preictal windows strongly (`ROC = 0.8910, AP = 0.3596`), yet Fold 0's `calibration` split (`chb01_14..19`) had high interictal score tails, pushing the 97th-percentile `APT` threshold to `0.5352` (`FA = 1`, `TIW = 0.31%` — over-conservative on Fold 0!).
2. **Why `ABL3` (Temporal-Only) Reached `6/7 (85.71%)` Without Being Retroactively Promoted:**
   - Removing the 66-dim Entropy MLP degraded ranking (`AP: 0.3000 -> 0.2563`, `-0.0437`; `ROC: 0.8530 -> 0.8422`) and raised `FAR/h` (`0.2997 -> 0.3815/h`), **but** eliminated broadband entropy baseline drift between `calibration` and `outer_test`, tightening Fold 0's `APT` threshold (`0.5440 -> 0.4984`, capturing `evt_01` & `evt_02`) and rescuing Fold 4 (`ROC: 0.6540 -> 0.8178`, capturing `evt_07`). Per strict locked-protocol integrity, **`ABL3` is NOT promoted post-hoc** — its finding is logged cleanly as a Phase 06 circadian-normalization research hypothesis!
3. **Per-Record FA Hotspots (`Combined A1 Main-4`):** False alarms cluster heavily in the nocturnal seizure-corridor recordings **`chb01_rec_020` (`7` FAs), `chb01_rec_017` (`6` FAs), `chb01_rec_019` (`6` FAs), `chb01_rec_016` (`5` FAs), `chb01_rec_021` (`5` FAs), and `chb01_rec_002` (`5` FAs)** — exacerbated on Fold 3 (`chb01_20+21`) where quieter `calibration` interictal baselines drove `APT` thresholds down to `0.0458–0.1583` (`4–7` FAs, `16%–21%` Fold-3 `TIW`).

---

## 14. Reproducibility: `3`-Seed Stability, `2`-Run Bitwise GPU Proof & Independent Audit

1. **`3`-Seed Stability (`Lightweight EEG-ViT` `A1` `R3`, Seeds `42, 123, 2026` = `15` Locked Folds):**
   - `Mean Fold ROC-AUC`: **`0.8808 ± 0.0077`** (`0.8910, 0.8723, 0.8792` — `< 0.008` seed variance!)
   - `Mean Fold AP`: **`0.3040 ± 0.0236`** (`0.3374, 0.2872, 0.2875`; `Trap PR-AUC = 0.3029 ± 0.0237`)
   - `Pooled Event Sensitivity`: **`61.90% ± 13.47%`** (`5/7, 3/7, 5/7`)
   - `Pooled FAR/h`: **`0.3724 ± 0.0514 / h`** (`0.4087, 0.2997, 0.4087` — **`< 0.50/h` on 3/3 seeds!**)
   - `Pooled TIW_interictal`: **`5.54% ± 1.20%`**; `Median Warning Time`: **`1077.7 ± 457.7 s`** (`1685, 968, 580 s`).
2. **`2`-Run End-to-End Bitwise GPU Determinism (`M4_A1` Fold 0 `seed=42`, Colab `Tesla T4`):**
   - **`verdict = PASS_BITWISE_IDENTICAL`**: `max_abs_weight_diff == 0.0` across all `65` state tensors, `max_abs_logit_diff == 0.0`, `max_abs_prediction_diff == 0.0` across all `15,570` rows, identical thresholds (`0.5351645519314562`, `inf`, `inf`) and identical `outer_test` metrics across `apt`, `ltt`, and `ltt_heuristic`.
3. **Cross-Account / Multi-Session Hardware Resilience & Live Notebooks (`Milestone 05-L`):**
   - Executed `6 / 6` live Colab `nbclient` notebook verifications (`03_train.ipynb`, `04_inference.ipynb`, `05_evaluate.ipynb` in active 5-fold reuse/pooling & `verify_only`, **`100% PASS`**) and verified **`3,722` files (`1.588 GB`)** SHA-256 mirrored across `13` experiments (`67` folds) on `32.985 TB` Drive (with `13/13` Fold-0 `evaluation_manifest.json` + `3/3` master summaries independently MD5-verified live by `lead-verifier`).
   - Across authorized Colab free-tier GPU quota handoffs, durable in-loop Drive sync preserved **100% of completed folds with zero lost work** (cross-hardware resumption falls back cleanly to `ORDINARY_RESUME` per Phase 03.1 contract).
4. **Milestone `05-K` Independent Adversarial Verification (`lead-verifier`, [`artifacts/phase05/independent_verification_receipt.json`](../artifacts/phase05/independent_verification_receipt.json)):**
   - **Zero-Import Recalculation Across All `13` Suites (`67` Folds):** Recomputed **`1,099` scalar invariants** cross-verified against raw `CanonicalSplitReader` exposures (`0` imports from `src.evaluation.*`) $\implies$ **`max_abs_diff = 5.551e-17`** (`< 1e-12`).
   - **Full Regression & Hygiene Gate:** Full local regression **`112 / 112` pytest PASSED (`1,676.88 s`, `0` failed, `0` skipped** — `24` P01 + `25` P02/02.1 + `22` P03 + `9` P03.1 + `20` P04 + `4` P04.1 + `8` P05; recorded in [`independent_verification_receipt.json`](../artifacts/phase05/independent_verification_receipt.json)), `eeg_ai_audit.py` **`0` err / `0` warn** (`src/ 45`, `scripts/ 20`, `colab/ 5`, `tests/ 19`), `paper_citation_audit.py` **`73` unique DOIs (`0` placeholders)**, `pipeline_3e_v17` SHA-1 untouched, **`0` active Colab sessions**.

---

## 15. Explicit Scientific Limitations & Prior-Observation Disclosure

1. **Prior Fold-0 Observation & Single-Patient Scope:** `chb01` Fold-0 `outer_test` was observed during Phase 04–04.1 engineering verification, and Phase 05 covers `N = 1` patient (`7` seizures, yielding wide Clopper–Pearson `95% CI` `[29.0%, 96.3%]` at `5/7`). Multi-patient generalization (e.g., `chb02`–`chb24`) is deferred to Phase 06.
2. **Offline Non-Causal Branch A Provenance (`AUD-10`):** All Phase 05 models consume Branch A `OFFLINE_NON_CAUSAL_REFERENCE` Layer 2 / Layer 4 caches carrying `6.6016 s` MNE zero-phase future look-ahead — **never claim real-time clinical causality** until Phase 06 Branch B eliminates look-ahead on Layer 1 `shared_raw/chb01`.
3. **`LTT` Short-Horizon Infeasibility & Threshold Non-Stationarity:** `67/67` folds abstained under both Strict and Heuristic `LTT` (`~24–33` `15-min` blocks `< B_min(0.03, 0.10) = 76`), while `APT` suffered cross-fold threshold drift (over-conservative on Fold 0, over-sensitive on Fold 3).
4. **Targets Not Yet Universally Met:** While `M4_A1` achieved `ROC-AUC = 0.8910` (`>= 0.75`), `FAR = 0.4087/h` (`<= 0.50/h`), median warning `1,685 s` (`>= 120 s`), and `Snyder p = 0.00281` (`< 0.05`), its locked sensitivity (`71.43%`, `5/7`) sits 1 seizure below `>= 80%` (`6/7`) and `AP = 0.3374` sits below `>= 0.50` under `8.26%` full-42-EDF prevalence.

---

## 16. Matched Phase 06 Branch B Causal Handoff Design

Branch B executes a **strictly matched Branch-A vs Branch-B A/B study** on Layer 1 **`shared_raw/chb01` (`256 Hz` unfiltered canonical raw `float32`)**, isolating the exact impact of removing `AUD-10` (`6.6016 s` MNE zero-phase look-ahead) under identical `A1` 5-fold splits, seeds (`42, 123, 2026`), `SOPFocusedPairwiseRankHuberLoss`, and locked `v4.1.0` evaluation:
- **Zero-Lookahead Causal DSP Frontend:** Stateful `scipy.signal.sosfilt(..., zi=state)` bandpass (`0.5–70 Hz`) + US `60 Hz` causal notch with explicit filter-state reset across recording gaps `> 1.5 * step_s`, gated by CI `max_abs_diff == 0.0` under future perturbation $t' > t$.
- **Top Two Matched Branch B Candidate Architectures (Already Prepared in Code):**
  1. **`Lightweight EEG-ViT` (`R3` `256 Hz` Causal-Window Native STFT, `176,481` params):** Best Phase 05 accuracy (`5/7`, `ROC 0.891`, `AP 0.337`) AND fastest inference (`0.912 ms/window`); strictly buffer-causal at decision time $t$ (zero samples $> t$ used!) once fed by causal Layer-1 `sosfilt`!
  2. **`Multi-Scale CNN–TCN` (`causal_padding=True`, `100,801`–`136,001` params):** Strictly sample-by-sample causal streaming backbone (`causal_padding=True` already implemented in [`src/models/cnn_tcn.py`](../src/models/cnn_tcn.py); plus `causal_attention=True` ready on `CNNTemporalTransformerModel` in [`src/models/cnn_transformer.py`](../src/models/cnn_transformer.py)), paired with an ablation testing **circadian-normalized / entropy-free temporal fusion** motivated by `ABL3`!

---

# Part II — Giải Thích Dễ Hiểu Cho Người Học & Vibe Coding Có Kiểm Soát (Tiếng Việt)

Phần này giải thích trọn vẹn **4 kiến trúc học sâu** và **4 cải tiến khoa học cốt lõi** của Phase 05 theo đúng **10 câu hỏi thực chiến** giúp bạn hiểu sâu bản chất mà không rơi vào "vibe coding mù":

### A. Kiến Trúc 1 — `CNN–BiLSTM` (`M1_A0` & `M1_A1`, Neo Tham Chiếu)
1. **Nó là gì:** Mạng lai 2 nhánh (2 tầng Conv1D rút đặc trưng cục bộ + 1 tầng `BiLSTM` đọc xuôi–ngược chuỗi `80` bước + MLP đọc `66` đặc trưng entropy).
2. **Vì sao nghiên cứu:** Là bản chuyển dịch trung thực sang PyTorch của mã nguồn gốc `pipeline_3e_v17` (đã vá lỗi broadcast loss `AUD-20` và rò rỉ chuẩn hóa `LK-02`), làm thước đo chuẩn để kiểm chứng mọi mô hình mới.
3. **Paper hỗ trợ:** Hochreiter & Schmidhuber (1997); Schuster & Paliwal (1997); Wang et al. (2026, `PMC13285407`).
4. **Input / Output shapes:** `X_temporal: [B, 110, 1280]` (`5` dải × `22` kênh × `10 s @ 128 Hz`) + `X_entropy: [B, 66]` $\to$ `logits [B]`, `probs [B]`.
5. **Code hoạt động ra sao:** [`src/models/cnn_bilstm.py`](../src/models/cnn_bilstm.py) dùng `SamePadConv1d` khớp chính xác padding của Keras, `TemporalInputDropout(0.1)` khóa theo chiều thời gian, và `nn.LSTM` hợp lệ chạy kernel hợp nhất `cuDNN`.
6. **Công thức cốt lõi:** Cổng quên/nhớ LSTM $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ chạy 2 chiều ghép `[h_fwd, h_bwd]` $\in \mathbb{R}^{64}$ với `unit_forget_bias = 1.0`.
7. **Ưu / Nhược điểm:** Gọn nhất (`72,001` tham số), ổn định; nhưng đọc tuần tự nên chậm nhất khi train (`15.28 s/ep`) và `BiLSTM` không nhân quả theo thời gian thực.
8. **Tốc độ & RAM/VRAM:** `fp32` `15.28 s/ep` (`amp_fp16` nhanh hơn `9.89 s/ep`), VRAM chỉ `203.7 MiB`, suy luận `1.461 ms/cửa sổ`.
9. **Kết quả thực nghiệm:** `A1` đạt `3/7` (`42.86%`), `FAR = 0.3542/h`, `ROC = 0.8564`, `AP = 0.2882` (tốt hơn rõ rệt bản `A0`: `FAR = 0.5349/h`, `AP = 0.2544`).
10. **Điều chưa thể kết luận:** Chưa đánh giá đa bệnh nhân (`chb02`–`chb24`) và vẫn nằm trên dữ liệu lọc không nhân quả Branch A.

### B. Kiến Trúc 2 — `Multi-Scale CNN–TCN` (`M2_A1`, Xương Sống Đa Tỷ Lệ & Sẵn Sàng Cho Branch B)
1. **Nó là gì:** Mạng tích chập đa nhánh song song (`kernel 3, 7, 15`) nối tiếp `6` khối tích chập giãn cách phần dư (`Dilated Residual TCN`, giãn cách `1, 2, 4, 8, 16, 24`).
2. **Vì sao nghiên cứu:** Phủ trọn vùng tiếp nhận `10 giây` hoàn toàn song song (không nghẽn cổ chai hồi quy như LSTM) và có thể bật cờ `causal_padding=True` để chuyển thẳng sang Branch B thời gian thực.
3. **Paper hỗ trợ:** Bai, Kolter & Koltun (2018, `arXiv:1803.01271`); Zhang, Liu & Cai (2026, `PMC13801227`); Kuang et al. (2026, `PMC13801241`).
4. **Input / Output shapes:** `R1 [B, 110, 1280]` (hoặc `R2 [B, 22, 2560]`) $\to$ `[B, 64, 320/640]` $\to$ Dual Mean+Max Pool `[B, 128] -> [B, 32]` + Entropy `[B, 32]` $\to$ `logits [B]`.
5. **Code hoạt động ra sao:** [`src/models/cnn_tcn.py`](../src/models/cnn_tcn.py) dùng kết nối tắt (`residual`) + chuẩn hóa BatchNorm + Dropout `0.15` ở từng khối TCN, với tham số cấu hình `use_entropy` và `causal_padding`.
6. **Công thức cốt lõi:** Vùng tiếp nhận (Receptive Field) tính chính xác $RF = 1,783$ mẫu = **`13.93 s`** tại `128 Hz` (`6.96 s` tại `256 Hz`), chi phí tuyến tính $O(L \cdot K \cdot C)$.
7. **Ưu / Nhược điểm:** Hội tụ nhanh (`10.40 s/ep` trên `R1`, `7.17 s/ep` trên `R2`), `FAR` thấp (`0.2997/h`), `AP` vượt `CNN–BiLSTM` (`0.3000` vs `0.2882`); nhưng bản `R2` `256 Hz` 1D không có bộ lọc tách dải tần bị hụt độ nhạy (`2/7`).
8. **Tốc độ & RAM/VRAM:** `136,001` tham số (`R1`) / `100,801` (`R2`), VRAM `543–790 MiB`, suy luận `1.016–1.624 ms/cửa sổ`.
9. **Kết quả thực nghiệm:** `M2_A1` đạt `3/7` (`42.86%`), `FAR = 0.2997/h`, `ROC = 0.8530`, `AP = 0.3000`; đặc biệt khi tắt nhánh Entropy (`ABL3`), độ nhạy nhảy vọt lên `6/7 (85.71%, FAR = 0.3815/h, Snyder p = 0.00014)` nhưng `AP` giảm xuống `0.2563`.
10. **Điều chưa thể kết luận:** Chưa thể chọn `ABL3` hậu nghiệm làm mô hình thắng (vi phạm nguyên tắc khóa trước `outer_test`); cần kiểm định lại giả thuyết bỏ/chuẩn hóa Entropy trên nhiều bệnh nhân ở Phase 06.

### C. Kiến Trúc 3 — `CNN–Temporal Transformer` (`M3_A1`, Kết Hợp Cục Bộ + Tự Chú Ý Toàn Cục)
1. **Nó là gì:** Bộ mã hóa 3 tầng Conv1D nén cửa sổ `10 s` thành `80` token thời gian (`0.125 s/token`) + `[CLS]` (`81` token) rồi đưa qua `2` tầng Transformer Pre-LN (`d_model=64`, `4` đầu chú ý).
2. **Vì sao nghiên cứu:** Kiểm tra xem cơ chế tự chú ý toàn cục (`Self-Attention`) giữa các đoạn cách xa nhau trong cửa sổ `10 s` có bắt được tiền triệu tốt hơn hồi quy/tích chập không.
3. **Paper hỗ trợ:** Vaswani et al. (2017, `arXiv:1706.03762`); Vafaei & Hosseini (2025, `PMC11902326`); Wang et al. (2026, `PMC13285407`).
4. **Input / Output shapes:** `[B, 110, 1280]` $\to$ `Conv Tokenizer [B, 80, 64]` $\to$ `+ [CLS] [B, 81, 64]` $\to$ `2× MHA` $\to$ fusion `[B, 64] -> [B]`.
5. **Code hoạt động ra sao:** [`src/models/cnn_transformer.py`](../src/models/cnn_transformer.py) có cờ `causal_attention=True` cho Branch B, ma trận chú ý nhỏ (`81×81 = 6,561` ô/đầu) tránh nổ VRAM.
6. **Công thức cốt lõi:** $\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M_{\text{causal}}\right)V$ với `d_k = 16`.
7. **Ưu / Nhược điểm:** Tỷ lệ báo động giả thấp nhất toàn bảng (`FAR = 0.1907/h`, chỉ `7 FA` trên `36.7 h`), nhưng độ nhạy thấp nhất (`2/7`, `ROC = 0.7947`, sụp trên Fold 0 `ROC = 0.6290`) do tự chú ý dễ quá khớp khi `fit_train` chỉ có `3–5` cơn.
8. **Tốc độ & RAM/VRAM:** `170,465` tham số, `9.85 s/ep`, VRAM chỉ `223.7 MiB`, suy luận `1.405 ms/cửa sổ`.
9. **Kết quả thực nghiệm:** `2/7` (`28.57%`, thêm `1 FN_LATE` ở `evt_05`), `FAR = 0.1907/h`, `TIW = 4.46%`, `ROC = 0.7947`, `AP = 0.2716`.
10. **Điều chưa thể kết luận:** Trên tập dữ liệu nhiều cơn hơn (hàng chục cơn/bệnh nhân hoặc pretraining đa bệnh nhân), Transformer có thể cải thiện mạnh hơn so với chế độ `3–5` cơn của `chb01`.

### D. Kiến Trúc 4 — `Lightweight EEG-ViT` (`M4_A1`, Quán Quân Phase 05 Trên `R3` `256 Hz` STFT)
1. **Nó là gì:** Vision Transformer siêu nhẹ thiết kế riêng cho EEG (`176,481` tham số, **không dùng trọng số ImageNet**, không ép ảnh RGB): tính phổ thời gian–tần số **STFT gốc ngay trong đồ thị PyTorch** từ tín hiệu `256 Hz` (`2–72 Hz`, giữ trọn sóng Gamma cao `52–70 Hz`), qua Conv2D Stem rồi cắt thành `6×10 = 60` mảnh (`patch`) kích thước `12 Hz × 1 s` + `[CLS]`, đưa vào `3` tầng Transformer.
2. **Vì sao nghiên cứu:** Kết hợp lợi thế phân giải tần số thực (`2–72 Hz` không bị méo aliasing như `128 Hz`), định kiến cục bộ của Conv2D Stem (Xiao 2021) và chú ý chéo thời gian–tần số của ViT trong ngân sách nhỏ `< 180K` tham số.
3. **Paper hỗ trợ:** Dosovitskiy et al. (2021, `arXiv:2010.11929`); Xiao et al. (2021, `arXiv:2106.14881`); Yuan et al. (2024, `PMC11352294`); Meng et al. (2025, `PMC12723167`).
4. **Input / Output shapes:** `R3 [B, 22, 2560]` $\to$ `STFT [B, 22, 36, 80]` $\to$ `2D Stem [B, 32, 18, 40]` $\to$ `Patch Grid [B, 64, 6, 10]` $\to$ `61 tokens [B, 61, 64]` $\to$ `logits [B]`.
5. **Code hoạt động ra sao:** [`src/models/eeg_vit.py`](../src/models/eeg_vit.py) dùng `torch.stft(..., n_fft=128, hop_length=32)` xác định bit-exact trên GPU, giảm thiểu đọc ổ đĩa nhờ chỉ tải `Layer 2` (`225 KB/cửa sổ` thay vì `563 KB/cửa sổ`).
6. **Công thức cốt lõi:** Phổ log-biên độ $S_{c,f,\tau} = \ln\bigl(1 + |\mathrm{STFT}(x_c)[f,\tau]|\bigr)$ trong vùng $f \in [2, 72]\text{ Hz}$, chia lưới `6` dải × `10` giây để Transformer học tương tác chéo tần số–thời gian.
7. **Ưu / Nhược điểm:** **Vừa chính xác nhất vừa nhanh nhất Phase 05**, đặc biệt cứu trọn cơn khó `evt_07` (Fold 4 `ROC = 0.9235` trong khi cả 3 mô hình `128 Hz` tụt còn `0.65–0.69`); nhược điểm là độ nhạy 3-seed còn dao động (`5/7, 3/7, 5/7`, `61.9% ± 13.5%`) do chỉ có `7` cơn.
8. **Tốc độ & RAM/VRAM:** `176,481` tham số, **nhanh nhất `6.89 s/ep` train (`9.59 s` tổng)**, VRAM `391.2 MiB`, suy luận **`0.912 ms/cửa sổ` (`1,096 cửa sổ/giây`)**.
9. **Kết quả thực nghiệm:** `seed=42` đạt **`5/7 (71.43%)`**, `FAR = 0.4087/h`, `TIW = 6.19%`, cảnh báo sớm trung vị **`1,685 s` (`28.1 phút`)**, `Snyder p_Poisson = 0.00281`, `ROC = 0.8910 ± 0.0239`, `AP = 0.3374 ± 0.0949`; 3-seed ổn định `ROC = 0.8808 ± 0.0077`, `FAR < 0.50/h` cả 3/3 seed!
10. **Điều chưa thể kết luận:** Chưa chứng minh khả năng tổng quát hóa đa bệnh nhân (`chb02`–`chb24`) và chưa tách độ lợi từ lọc nhân quả Branch B (sẽ kiểm chứng trực tiếp ở Phase 06).

### E. Bốn Cải Tiến Khoa Học Cốt Lõi (Tóm Tắt 10 Câu Hỏi)
- **`R3` `256 Hz` Native STFT (`2–72 Hz`):** *Là gì/vì sao:* Biến đổi phổ trực tiếp từ `256 Hz` giữ nguyên sóng Gamma cao `52–70 Hz` bị mất/aliasing ở `128 Hz`. *Thực nghiệm:* `M4_A1` (`R3`) vượt `ABL1` (`128 Hz`) **`+14.3%` độ nhạy (`5/7` vs `4/7`)** và nhanh hơn `1.43×` khi train (`6.89 s` vs `9.83 s`); ngược lại `ABL2` (`R2` thô 1D không STFT) thua `M2_A1` (`2/7` vs `3/7`) $\implies$ `256 Hz` phát huy mạnh khi có bộ phân giải tần số rõ ràng!
- **`SOPFocusedPairwiseRankHuberLoss`:** *Là gì/vì sao:* Tăng `+75%` trọng số cho cửa sổ tiền cơn sớm (`y <= 0.70`) và cộng tổn thất xếp hạng từng cặp `0.25 * mean(relu(1.0 - (z_pos - z_neg)))`. *Thực nghiệm:* Thắng tuyệt đối trên `Milestone 05-F` (`cal AP 0.2371`, `cal Sens 0.75`); trên `ABL4` giữ `ROC-AUC` cao hơn `+0.0427` (`0.8530` vs `0.8103`) và giảm `FAR/h` `-26.7%` (`0.2997` vs `0.4087/h`) dù điểm cắt `APT` trên `ABL4` bắt được thêm `1` cơn (`4/7`).
- **`APT` vs `Strict/Heuristic LTT`:** *Là gì/vì sao:* `APT` dùng phân vị 97% thực nghiệm để vận hành; `LTT` kiểm định giả thuyết mẫu hữu hạn (`alpha=0.03, delta=0.10`, `B_min = 76` khối độc lập). *Thực nghiệm:* Cả `67/67` fold đều `ABSTAINED` dưới cả Strict và Heuristic `LTT` vì mỗi fold chỉ có `~24–33` khối `15 phút` (`< 76`), xác nhận tính trung thực thống kê và khẳng định `APT` là cơ chế vận hành chính trên tập ngắn ngày.
- **Đánh Đổi Nhánh Entropy (`M2_A1` vs `ABL3`):** *Là gì/vì sao:* `66` đặc trưng entropy (`SE`/`SPE`/`PE`) bổ sung thông tin phi tuyến nhưng nhạy với biến đổi giấc ngủ/nhịp sinh học (`LK-05`). *Thực nghiệm:* Giữ Entropy giúp `M2_A1` tăng `+0.0437` `AP` và giảm `-21.4%` `FAR/h`, nhưng làm ngưỡng `APT` Fold 0 bị đẩy cao và mất `3` cơn so với `ABL3` (`6/7`) $\implies$ mở ra hướng chuẩn hóa entropy theo chu kỳ ngày đêm trong Phase 06.

---

# Part III — 10-Point Evidence-Grounded Independent Critique for ChatGPT

1. **4-Architecture Suitability & Why Conv-Stem `EEG-ViT` Won Without Needing Mamba:** All four architectures stayed strictly compact (`72K–176K` params) and avoided catastrophic overfitting, with `Lightweight EEG-ViT` (`176,481` params, 2D Conv stem + `60` `12 Hz × 1 s` STFT patches) winning decisively on `Sensitivity (5/7)`, `ROC-AUC (0.8910 ± 0.0239)`, `AP (0.3374)`, `Snyder p (0.00281)`, and GPU speed (`6.89 s/ep`, `0.912 ms/win`) — validating Milestone `05-B`'s decision to retain the frozen 4-slot lineup without expanding into unverified Mamba/SSM complexity on `<= 7` seizures.
2. **Nuanced `256 Hz` vs `128 Hz` Empirical Finding (`H2`):** High sampling rate is **not** a magic bullet on raw 1D waveforms: on `EEG-ViT`, native `256 Hz` STFT (`R3`) decisively outperformed `128 Hz` (`ABL1`: `5/7` vs `4/7`, `+0.0085` fold `AP`, `ROC 0.9235` on `evt_07`, `1.43×` faster training), whereas on 1D `CNN–TCN`, feeding raw `256 Hz` broadband (`ABL2`, `R2`) **hurt** event sensitivity (`2/7` vs `3/7`) because `100K`-param 1D filters lacked explicit sub-band decomposition and halved temporal RF (`6.96 s` vs `13.93 s`).
3. **Entropy Branch Double-Edged Sword (`M2_A1` vs `ABL3`):** Including `66`-dim broadband Entropy improved fold `AP` (`+0.0437`: `0.3000` vs `0.2563`), `ROC-AUC` (`+0.0108`), and cut `FAR/h` by **`-21.4%`** (`0.2997` vs `0.3815/h`), **yet** cost `3` `APT` TPs (`3/7` vs `ABL3` `6/7 = 85.71%, p = 0.00014`) due to inter-file baseline entropy shift raising Fold-0 calibration thresholds (`0.5440` vs `0.4984`) and hurting Fold 4 (`ROC 0.6540` vs `0.8178`). We strictly refuse post-hoc promotion of `ABL3` and carry circadian-normalized entropy gating into Phase 06.
4. **Objective Function Impact (`SOPFocusedPairwiseRankHuberLoss` vs `AsymmetricFocalHuberLoss`):** On `Milestone 05-F` dev selection, `SOPRankHuber` won decisively (`cal AP 0.2371` vs `0.1905`, `cal Sens 0.75` vs `0.25`). On locked 5-fold `ABL4`, `SOPRankHuber` (`M2_A1`) raised mean fold `ROC-AUC` by **`+0.0427`** (`0.8530` vs `0.8103`, cutting fold std from `0.1794` to `0.0996`) and lowered `FAR/h` by **`-26.7%`** (`0.2997` vs `0.4087/h`), while `ABL4` caught `4/7` vs `3/7` (`+1` TP on Fold 0) at higher FA cost (`15` vs `11`).
5. **SPH Training Policy & Imbalance Findings (`ABL5`, `ABL6`):** Keeping `sph_mode = "countdown"` (`ABL5`) gained `+1` TP (`4/7` vs `3/7`) and `+0.0373` fold `AP` (`0.3373` vs `0.3000`) at slightly higher `FAR/h` (`0.3270` vs `0.2997/h`), suggesting SPH boundary samples carry informative late-preictal gradients when excluded from evaluation ranking. Conversely, `ABL6` (`full_unbalanced`) was strictly dominated by `epoch_resampled_2to1` (`-0.0207` `ROC`, `-0.0313` `AP`, `+27.3%` worse `FAR/h`, `~3×` slower training).
6. **Colab `Tesla T4` 2-vCPU DataLoader Memmap I/O Bottleneck:** GPU compute utilization is tiny (`196–790 MiB` VRAM, `< 5.5%` of T4); epoch wall-time is governed primarily by host 2-vCPU memmap I/O (`Layer 2` `225 KB/win` runs `1.43×–1.55×` faster than `Layer 4` `563 KB/win`), explaining why `fp32` ties/beats `amp_fp16` on Conv/TCN/Transformer/ViT and why `EEG-ViT R3` (`256 Hz`) is simultaneously the fastest and highest-scoring architecture.
7. **Real-World Multi-Fold `preprocessing_fingerprint` Fix (`src/evaluation/metrics.py:L1090-1094`):** Live 5-fold & 7-fold aggregation caught that streaming inference's `preprocessing_fingerprint` hashed each fold's `inner_validation + calibration + outer_test` record subset (legitimately differing across folds!). Hardening `validate_and_aggregate_fold_directories` to bind fold-invariant `inference_policy_fingerprint` + `representation_mode` preserved strict anti-mixing protection while unblocking exact multi-fold pooling across all `13` suites.
8. **`LTT` `67/67` Abstention & Prose-Audit Discipline:** Independent verification confirmed locked `alpha = 0.03, delta = 0.10` across all `67` folds (correcting `#138`'s board prose mention of `alpha = 0.05`) and `67/67` fail-closed abstention under both Strict and Heuristic `LTT` (`~24–33` `900 s` blocks `< B_min = 76`). This proves statistical honesty on short scalp-EEG recordings.
9. **Honest Benchmark Deficit & Calibration-Shift Bottleneck:** Even our best locked model (`M4_A1`, `5/7 = 71.43%`, `AP = 0.3374`) did not hit `>= 80%` (`6/7`) sensitivity or `>= 0.50` `AP` on full 42-EDF `chb01` (`8.26%` prevalence), largely due to cross-fold interictal score-distribution shift between `calibration` and `outer_test` (Fold 0 over-conservative `thr=0.535`, Fold 3 over-sensitive `thr=0.046` with `7 FAs`). Future adaptive/causal online interictal baseline normalization (strictly causal past-only EWMA!) is a high-leverage research direction.
10. **Best Candidate Models for Matched Phase 06 Branch B (`256 Hz` Causal Zero-Lookahead):** **`Lightweight EEG-ViT` (`R3` `256 Hz` causal-window native STFT)** and **`Multi-Scale CNN–TCN` (`causal_padding=True`)** are the exact top two matched candidates for Phase 06 Branch B on `Layer 1` `shared_raw/chb01`, directly isolating `AUD-10` look-ahead removal and validating multi-patient generalization (`chb02`+).
