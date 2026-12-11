# Master Research References & Official Technical Documentation Ledger (Phases 01–03)

> **Purpose:** Single top-level, citation-audited reference hub consolidating all verified scholarly papers, official software/framework documentation, and source-level library inspections supporting `E:\Predict-seizure` across Phase 01 (Scientific Audit & Dataset Engineering), Phase 02 (Reproducibility, Sharded Storage, DSP Parity & Entropy Engineering), and Phase 03 (PyTorch `CNN–BiLSTM` Port, Elementwise `AsymmetricFocalHuberLoss`, Training Engine & GPU Optimization).
>
> **Detailed Sub-Reports (Relative Links):**
> - Phase 01 Detailed Paper Cards & 8-Axis Benchmark Matrix: [docs/phase01/RESEARCH_REFERENCES.md](phase01/RESEARCH_REFERENCES.md)
> - Phase 01 Analytical Sampling-Rate DSP Study: [docs/phase01/SAMPLING_RATE_RESEARCH.md](phase01/SAMPLING_RATE_RESEARCH.md)
> - Phase 02 Real `chb01` EEG & 6-Class DSP Verification Receipt: [artifacts/phase02/sampling_rate_real_eeg_verification.json](../artifacts/phase02/sampling_rate_real_eeg_verification.json)
> - Consolidated Phase 01 Summary Entry Page: [docs/PHASE01_REPORT.md](PHASE01_REPORT.md)
>
> **Strict Epistemic & Access-Level Integrity Rules:**
> - `VERIFIED` — Confirmed directly via Crossref, OpenAlex, NCBI E-utilities, Europe PMC JATS XML, official web documentation, or direct local source/code execution.
> - `DERIVED` — Computed deterministically from verified metadata, source code, or real `chb01` signals.
> - `INTERPRETATION` — Cross-study synthesis or architectural decision grounded in verified sources.
> - `UNVERIFIED` — Internal equations/tables inside paywalled or rate-limited articles not read in full text.
> - **Access Tags:** `FULL_TEXT_VERIFIED` is used **exclusively** where full-text JATS XML or PMC HTML was directly read and cited by locator; paywalled or metadata-only works are strictly tagged `ABSTRACT_ONLY` or `UNACCESSIBLE_PAYWALLED`.
>
> **Clinical Boundary:** All referenced methods and resulting workspace artifacts are strictly retrospective biomedical research, not certified clinical diagnostic or medical alerting devices.

---

## 1. Phase 02 Official Technical Documentation & Local Source Verification

Every Phase 02 infrastructure decision (`src/repro/`, `src/preprocessing/`, `src/training/`, `configs/phase02_default.yaml`) is anchored directly to official documentation and/or local `.venv` source inspection (`VERIFIED`):

### 1.1 Reproducibility, Seeding & Runtime Determinism

| Resource | Canonical URL & Verification Method | Verified Technical Specification | Engineering Decision Supported |
| :--- | :--- | :--- | :--- |
| **PyTorch Reproducibility Notes** | `https://docs.pytorch.org/docs/stable/notes/randomness.html` (`VERIFIED` via official PyTorch docs search; local `.venv` `torch==2.9.1+cpu`) | Mandates configuring `torch.manual_seed`, `torch.cuda.manual_seed_all`, `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False`, `cudnn.deterministic = True`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` (prior to CUDA init), and `DataLoader(..., worker_init_fn=..., generator=...)`. | Single official GPU-reproducible runtime in `src/repro/runtime.py`, `scripts/run_deterministic.py`, and [configs/phase02_default.yaml](../configs/phase02_default.yaml) (no multi-profile fragmentation). |
| **`torch.use_deterministic_algorithms`** | `https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html` (`VERIFIED` via official PyTorch docs) | Raises a runtime error when an operation lacks a deterministic kernel unless `warn_only=True`; requires `CUBLAS_WORKSPACE_CONFIG=:4096:8` or `:16:8` for deterministic cuBLAS GEMM on CUDA >= 10.2. | `src/repro/runtime.py` enforces strict `torch.use_deterministic_algorithms(True)` with explicit error reporting (never silently disabling determinism) and disables TF32 (`allow_tf32=False`). |
| **`torch.utils.data` (`DataLoader`)** | `https://docs.pytorch.org/docs/stable/data.html` (`VERIFIED` via official PyTorch docs) | Multi-worker DataLoaders require explicit `worker_init_fn` + `generator` to prevent identical worker RNG sequences; stateful per-worker RNG still varies with `num_workers`. | `src/repro/seed.py` & `src/training/datasets.py` combine `worker_init_fn` with **stateless per-`(epoch, sample_id, draw_idx)` augmentation seeding**, guaranteeing worker-count invariance (`num_workers=0` vs `2` vs `4`). |
| **NumPy Parallel RNG (`SeedSequence`)** | `https://numpy.org/doc/stable/reference/random/parallel.html` (`VERIFIED`, `HTTP 200`, NumPy `v2.5` Manual; local `numpy==2.5.5`) | `SeedSequence.spawn()` generates cryptographically well-mixed, statistically independent child `BitGenerator`/`Generator` streams from a single root entropy pool without sequential state coupling. | `src/repro/seed.py` derives independent 128-bit SHA-256/BLAKE2b entropy words + `SeedSequence` streams per `(base_seed, domain, patient_id, fold_id, component_id, epoch, sample_id, draw_idx)` — guaranteeing Fold 3 RNG is independent of Fold 1–2 draws and `split_seed` is isolated from `train_seed`. |
| **Python `PYTHONHASHSEED` Documentation** | `https://docs.python.org/3/using/cmdline.html#envvar-PYTHONHASHSEED` (`VERIFIED`, `HTTP 200`, Python 3 docs; local `Python 3.12.6`) | Hash randomization is initialized **at interpreter startup**; mutating `os.environ["PYTHONHASHSEED"]` inside an already-running Python script (as `pipeline_3e_v17` line 9 does) has **zero effect** on the current process's hash salt. | `scripts/run_deterministic.py` sets `PYTHONHASHSEED` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` **before** spawning/re-executing the target Python process (verified by Reproducibility Test 1 across two subprocesses). |

### 1.2 Signal Processing, Storage & Cloud Runtime Docs

| Resource | Canonical URL & Verification Method | Verified Technical Specification | Engineering Decision Supported |
| :--- | :--- | :--- | :--- |
| **MNE-Python Background Filtering Tutorial** | `https://mne.tools/stable/auto_tutorials/preprocessing/25_background_filtering.html` (`VERIFIED`, `HTTP 200`, MNE `1.13.2` docs) | Documents why MNE's default `firwin` zero-phase FIR (`phase='zero'`) eliminates phase distortion at the cost of symmetric pre/post impulse ringing (causal minimum-phase or IIR `sosfilt` is required for real-time streaming). | Justifies tagging `v17`-parity Layer-2 shards strictly `OFFLINE_NON_CAUSAL_REFERENCE` (`6.6016 s` verified lookahead) while enforcing `BranchProvenanceError` guards so Branch B exclusively consumes unfiltered Layer-1 canonical raw 256 Hz shards. |
| **SciPy Signal (`sosfiltfilt`, `sosfilt`, `decimate`, `resample_poly`)** | `https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html` · `sosfilt.html` · `decimate.html` · `resample_poly.html` (`VERIFIED`, `HTTP 200` + direct `inspect.getsource` in `scipy==1.18.1`) | Direct `.venv` source inspection verifies `decimate(x, q=2, ftype="fir", zero_phase=True)` builds a **41-tap Hamming FIR (`Wn=64 Hz`, `-6.01 dB` at Nyquist)** executed as a single pass via `resample_poly(x, 1, 2)` (`half_len=20` = `78.125 ms` lookahead); `ftype="iir"` builds order-8 Chebyshev Type I (`Wn=51.2 Hz`) via `sosfiltfilt`. | Supports exact `v17` Branch A DSP parity (`src/preprocessing/dsp_parity.py`), Task P02.08 real-EEG aliasing verification ([sampling_rate_real_eeg_verification.json](../artifacts/phase02/sampling_rate_real_eeg_verification.json)), and stateful `sosfilt(..., zi=state)` for Branch B. |
| **NumPy `memmap` Documentation** | `https://numpy.org/doc/stable/reference/generated/numpy.memmap.html` (`VERIFIED` via official NumPy API & local `numpy==2.5.5`) | Maps binary `.npy`/raw arrays directly to OS virtual memory (`mmap_mode="r"`), enabling RAM-bounded random window indexing without loading entire 30–49 GB datasets into process RAM. | Core backend for 4-layer per-record sharded storage (`src/preprocessing/storage.py`) and RAM-bounded PyTorch `EEGWindowDataset` (`src/training/datasets.py`). |
| **`h5py` Datasets & Chunking** | `https://docs.h5py.org/en/stable/high/dataset.html` (`VERIFIED` via official h5py docs & local `h5py==3.14.0`) | Chunk geometry and RDCC cache slots govern random read amplification; Phase 01 verified `v17` `chunks=True` auto-chunking (`(64, 1, 2, 320)`) caused `8.90x` slower random reads (`49.08 ms/win` vs `5.51 ms/win` contiguous). | Motivates benchmarking per-record `.npy` `memmap` vs chunked per-record `HDF5` on real `chb01` batch materialization (Task P02.05) and abandoning monolithic `48.82 GB` HDF5 files. |
| **Google Colaboratory FAQ** | `https://research.google.com/colaboratory/faq.html` (`VERIFIED`, `HTTP 200`) | Documents dynamic usage limits, idle disconnection timeouts, and ephemeral VM local storage (`/content` wiped upon session termination). | Mandates atomic per-record shard persistence + Drive sync with SHA-256 read-back verification, full PyTorch checkpoint resume (`TrainingCheckpointContract`), and clean session teardown (`0` idle sessions). |

---

## 2. Entropy Foundations & Direct `.venv` `antropy 0.2.3` Source Audit

To guarantee exact mathematical parity during CPU optimization (Task P02.07) without substituting Approximate Entropy (`ApEn`) or silently altering edge-case semantics, both the foundational papers and the exact installed `.venv\Lib\site-packages\antropy\entropy.py` (`antropy==0.2.3`) were verified:

### 2.1 Foundational Entropy Papers

| ID | Canonical Citation & Identifiers | Access Level | Retracted | Core Mathematical Definition & Relevance |
| :--- | :--- | :--- | :--- | :--- |
| **E1** | **Richman JS, Moorman JR (2000).** *Physiological time-series analysis using approximate entropy and sample entropy*. *American Journal of Physiology-Heart and Circulatory Physiology* 278(6):H2039–H2049. DOI: `10.1152/ajpheart.2000.278.6.H2039` · `PMID: 10843903` | `UNACCESSIBLE_PAYWALLED` (OpenAlex metadata & citation verified; closed access; full-text proofs `UNVERIFIED` here) | No (`VERIFIED`) | **Origin of Sample Entropy (`SampEn`):** Eliminates `ApEn` self-matching bias by computing $-\ln(A/B)$ over non-self template pairs of length $m$ (`order=2`) and $m+1$ within Chebyshev ($L_\infty$) tolerance $r = 0.2\sigma$. Must NEVER be replaced by `ApEn` during optimization. |
| **E2** | **Bandt C, Pompe B (2002).** *Permutation Entropy: A Natural Complexity Measure for Time Series*. *Physical Review Letters* 88(17):174102. DOI: `10.1103/PhysRevLett.88.174102` · `PMID: 12005759` | `UNACCESSIBLE_PAYWALLED` (Crossref & OpenAlex metadata verified; closed access) | No (`VERIFIED`) | **Origin of Permutation Entropy (`PE`):** Shannon entropy $-\sum p(\pi)\log_2 p(\pi)$ over relative ordinal patterns $\pi$ of length `order` (`m=3`, `delay=1`, normalized by $\log_2(3!)$); invariant to strictly monotonic nonlinear amplitude scaling. |
| **E3** | **Inouye T, Shinosaki K, Sakamoto H, Toi S, Ukai S, Iyama A, Katsuda Y, Hirano M (1991).** *Quantification of EEG irregularity by use of the entropy of the power spectrum*. *Electroencephalography and Clinical Neurophysiology* 79(3):204–210. DOI: `10.1016/0013-4694(91)90138-T` · `PMID: 1714811` | `UNACCESSIBLE_PAYWALLED` (OpenAlex metadata verified; cited in `antropy/entropy.py:L360`) | No (`VERIFIED`) | **Origin of EEG Spectral Entropy (`SPE`):** Shannon entropy of normalized EEG power spectral density (PSD), capturing spectral flatness vs rhythmic hypersynchrony. |
| **E4** | **AntroPy `0.2.3` Official Docs & Local Source** — `https://raphaelvallat.com/antropy/` (`HTTP 200`) + direct audit of `.venv/Lib/site-packages/antropy/entropy.py` | `VERIFIED` (direct source-code inspection of installed `antropy==0.2.3`) | N/A | Authoritative reference semantics used by `pipeline_3e_v17` Module 4 (lines 368–387); exact numerical nuances documented in Section 2.2 below. |

### 2.2 Direct Source Verification of `antropy==0.2.3` (`entropy.py` Exact Semantics)

Direct inspection of `.venv/Lib/site-packages/antropy/entropy.py` (`VERIFIED`) establishes the exact parity contract for `src/preprocessing/entropy.py`:

1. **`sample_entropy(x, order=2, tolerance=None, metric="chebyshev")` (`entropy.py:L589-L636, L740-L866`):**
   - **Tolerance $r$ (`L855`):** `r = 0.2 * np.std(x, ddof=0)` (population standard deviation `ddof=0`, computed on input `x` *before* `x = np.asarray(x, dtype=np.float64)` at `L860`).
   - **Execution Path (`L861-L862`):** Because `metric == "chebyshev"` and `len(x) = 2560 < 5000`, AntroPy dispatches to `@jit(nopython=True)` `_numba_sampen(x, order=2, r=r)`.
   - **Exact Inequality (`L605, L609-L610, L617-L620`):** Rejects matches via `abs(a - b) >= r` (i.e., **strict `< r`** Chebyshev $L_\infty$ neighborhood — subtly stricter at exact boundary equality than `sklearn.KDTree.query_radius` which uses `<= r`).
   - **Logarithm & Edge Cases (`L630-L635`):** Returns natural log `-math.log(numerator / denominator)`; returns `np.nan` when `denominator == 0` (including constant/flat zero-variance channels where `r == 0.0`!), and returns `np.inf` when `denominator > 0` and `numerator == 0`.
2. **`spectral_entropy(x, sf=256, method="fft", normalize=True, axis=-1)` (`entropy.py:L315-L435`):**
   - Calls `scipy.signal.periodogram(x, sf, axis=axis)` (supports native N-D vectorization across all channels/windows simultaneously!).
   - **DC Bin Included (`L356, L430`):** Normalizes `psd_norm = psd / psd.sum(axis=axis, keepdims=True)` including $f = 0\text{ Hz}$, computes base-2 Shannon entropy `-_xlogx(psd_norm).sum(axis=axis)`, and divides by `np.log2(psd_norm.shape[axis])` (`log2(1281)` for `N=2560`). Flat all-zero input yields `np.nan`.
3. **`perm_entropy(x, order=3, delay=1, normalize=True)` (`entropy.py:L34-L140, L261-L312`):**
   - Dispatches to vectorized `_perm_entropy_fast` supporting 2D `(n_epochs, n_times)` natively via 3-bit pairwise comparison lookup (`_PE3_LOOKUP`, `_PE3_REMAP`).
   - **Tie-Breaking (`L34-L35, L105-L109`):** Uses `<=` (`col0 <= col1`, `col0 <= col2`, `col1 <= col2`), breaking ties deterministically **by earlier time position** (identical to `argsort(kind="stable")`). Does not upcast input dtype (`L98-L100`). Divides by `np.log2(6)` and clips to `[0.0, 1.0]`. Any `NaN` in an epoch returns `np.nan`.
4. **Silent-Failure Elimination Contract (`pipeline_3e_v17:L378-L386` fix):** `v17` swallowed exceptions with bare `except Exception: pass` and overwrote `NaN/Inf -> 0.0`, conflating flat-channel math edge cases with corrupt data or crashes. Phase 02 explicitly classifies every channel-window outcome into `VALID`, `VALID_ZERO`, `MATH_EDGE_CASE`, `CORRUPT_INPUT`, or `UNEXPECTED_ERROR` (raising on unexpected errors!).

---

## 3. Statistical Calibration Theory Note (Decision D5 — Learn-Then-Test Under Temporal Dependence)

A critical theoretical correction adopted in **Decision D5** (for Phase 04 calibration/thresholding) concerns the exact mathematical domain of **Learn-Then-Test (LTT)** (`Angelopoulos et al. 2025`, *The Annals of Applied Statistics*, `DOI: 10.1214/24-aoas1998`, `arXiv:2110.01052`, `ABSTRACT_ONLY`; applied to seizure prediction by `Segal et al. 2023`, `10.3389/fnins.2023.1184990`, `PMC10543660`, `ABSTRACT_ONLY`):

1. **Exact Mathematical Assumption (`VERIFIED`):** Hoeffding–Bentkus (`HB`) finite-sample p-values used inside LTT (`pipeline_3e_v17:L939-L973`) require the calibration losses $L_1(\lambda), \dots, L_n(\lambda)$ to be **independent and identically distributed (`i.i.d.`)** (or exchangeable bounded random variables). Under `i.i.d.`, $\mathbb{P}(R(\hat{\lambda}) \le \alpha) \ge 1 - \delta$ holds strictly in finite samples via Fixed Sequence Testing / FWER control.
2. **Why Overlapping EEG Windows Break LTT (`DERIVED`):** Continuous EEG scored on 10-second windows with 5-second step (50% overlap) exhibits strong serial dependence (variance inflation `3.0x–19.0x` under AR(1) $\phi \in [0.5, 0.9]$), making raw-window `n = len(inter_scores)` severely anti-conservative (`LK-06`).
3. **Why Naive $n_{\text{eff}}$ Substitution Alone Is Insufficient (`INTERPRETATION` / Decision D5):** Simply plugging an estimated effective sample size $\hat{n}_{\text{eff}}$ into the `i.i.d.` Hoeffding–Bentkus binomial/KL formula **does NOT restore formal finite-sample distribution-free validity** under dependent or non-stationary mixing time series because:
   - $\hat{n}_{\text{eff}}$ is itself a noisy point estimate derived from autocorrelation assumptions (e.g., stationary AR(1)/mixing decay) that can be violated during abrupt sleep-stage transitions or artifact bursts;
   - Bentkus's sharp finite-sample binomial tail bound relies on exact independence of Bernoulli indicators, not merely matched asymptotic variance!
4. **Phase 04 Design Policy (D5):** Keep **Adaptive Percentile Thresholding (APT)** and **Learn-Then-Test (LTT)** explicitly separated in Phase 04; treat window-level LTT on autocorrelated EEG strictly as an **empirical heuristic / approximate bound** unless formulated over approximately independent macro-blocks/episodes or validated empirically via out-of-sample `FAR/h` & `TIW` calibration checks alongside `Snyder (2008)` (`10.1088/1741-2560/5/4/004`).

---

## 4. Phase 02 Real-EEG Sampling-Rate & Linear-Rank Re-Verification Summary (Task P02.08)

Independently re-verifying [SAMPLING_RATE_RESEARCH.md](phase01/SAMPLING_RATE_RESEARCH.md) across all **6 required test signal classes** (pure cosines, mixed-frequency composite, near-Nyquist `60.5–68 Hz` sweep, broadband `30–70 Hz` white/pink Gamma, step/impulse transients, and **30 real 22-channel 10-second `chb01` scalp EEG windows = `660` channel-windows** from `chb01_01.edf`, `chb01_03.edf`, `chb01_21.edf`) in [sampling_rate_real_eeg_verification.json](../artifacts/phase02/sampling_rate_real_eeg_verification.json) (`VERIFIED`, `REAL_DATA_TESTED`) establishes two crucial Phase 02 refinements:

1. **Real `chb01` Scalp EEG Empirical Aliasing Is EVEN STRONGER After `60 Hz` Notch (`REAL_DATA_TESTED`):**
   - On **unfiltered raw `chb01` EEG**, `128 Hz` FIR-41 (`v17`) loses **`34.01%`** of `55–64 Hz` power; raw `60 Hz` mains hum dominates `58–64 Hz` (`3.44 uV^2`), masking the `0.0316 uV^2` folded from `64–70 Hz` (`1.42%` ratio).
   - Once **`v17`'s `0.5–70 Hz` + `[50, 60] Hz` notch** removes the `60 Hz` mains spike (the exact signal entering `v17` Module 6!), true physiological `58–64 Hz` power drops to `0.157 uV^2` (`0.093 uV^2` post-FIR), while `0.0305 uV^2` of real `64–70 Hz` energy still folds straight back into `58–64 Hz` — producing **`22.55%` sub-Nyquist `55–64 Hz` loss** AND a **`32.84%` (`-4.84 dB`) aliased-to-true contamination ratio** inside `58–64 Hz`!
   - Meanwhile, `200 Hz` `resample_poly(25, 32)` retains `~100%` of `30–70 Hz` Gamma (`0%` aliasing, `45.0 ms` zero-phase pre-step lookahead), `128 Hz` FIR-41 exhibits `70.31 ms` pre-step lookahead (`6.72%` overshoot), and `128 Hz` Cheby1-8 zero-phase exhibits `601.56 ms` pre-step lookahead and annihilates `95.35%–99.55%` of real `55–64 Hz` EEG power.
2. **Honest Linear Rank & Information-Loss Audit of Patch Embedding & Strided `Conv1D` (`DERIVED` + `REAL_DATA_TESTED`):**
   - A linear patch projection $W \in \mathbb{R}^{d_{\text{model}} \times (C \cdot P)}$ with $d_{\text{model}} < C \cdot P$ (e.g., $C = 22, P = 32 \implies C\cdot P = 704$) is **STRICTLY LOSSY** — it discards $704 - d_{\text{model}}$ linear nullspace dimensions (`640` dimensions discarded at `d_model = 64`, `11.0x` compression). On real `chb01` `256 Hz` patches (`2,400` patches), the theoretical SVD/PCA upper bound retains `89.25%` broadband / `85.07%` Gamma variance at `d=32`, **`95.78%` broadband / `95.00%` Gamma at `d=64`**, `99.14%` at `d=128`, and `99.95%` at `d=256` (`100%` lossless ONLY when $d_{\text{model}} \ge 704$).
   - Likewise, `Conv1D(32, k=7, stride=4)` on `110` multiband features maps `440` input DoF/step $\to$ `32` output DoF (`13.75x` lossy compression).
   - **Exact Scientific Formulation:** Learned patch projections / strided convolutions do **NOT** provide 100% lossless signal preservation; their genuine superiority over fixed `128 Hz` decimation is that their retained low-rank subspace is **learned end-to-end across the full unaliased `0–128 Hz` spectrum** (preserving task-relevant `55–70 Hz` Gamma components) rather than rigidly attenuating/aliasing `>64 Hz` beforehand.

---

## 5. Consolidated Scholarly Literature Index (Phase 01 Verified Corpus)

Full paper cards, JATS/HTML section locators, and the 8-axis benchmark matrix reside in [docs/phase01/RESEARCH_REFERENCES.md](phase01/RESEARCH_REFERENCES.md). Summary index of all verified scholarly works (`0` retractions):

### 5.1 Five Starter Papers (All `FULL_TEXT_VERIFIED`)
1. **Carmo et al. (2024)**, *Journal of Neurology* — `10.1007/s00415-024-12655-z` · `PMC11447137` · `PMID: 39240346` (`FULL_TEXT_VERIFIED`, `JATS:Sec3–Sec6, Sec12, Sec15, Tab1–Tab2`): Meta-analysis mean `AUC = 0.71` (`0.68–0.75`), `BSS = 0.13`; retrospective vs pseudo-prospective vs prospective taxonomy.
2. **Andrade, Teixeira & Pinto (2024)**, *Frontiers in Neuroscience* — `10.3389/fnins.2024.1417748` · `PMC11284155` · `PMID: 39077429` (`FULL_TEXT_VERIFIED`, `JATS:sec5, sec8, sec10, sec12, sec14, sec15, T1–T3`): Native `256 Hz` on CHB-MIT; `100%` (6/6) sample-validated vs `16.7%` (1/6) alarm-validated (`SS=0.28`, `FPR=0.53/h`).
3. **Lopes et al. (2024)**, *Scientific Reports* — `10.1038/s41598-024-64802-1` · `PMC11187122` · `PMID: 38898066` (`FULL_TEXT_VERIFIED`, `JATS:Sec4–Sec5, Sec8, Sec10, Sec12–Sec13, Sec17, Sec19, Tab1`): `256 Hz` DCAE transfer learning cuts `FPR/h` `~4.3x` (`1.51 -> 0.35/h`) and defines refractory-excluded `FPR/h`.
4. **Cheng & Goldenholz (2025)**, *Current Opinion in Neurology* 38(2):135–139 — `10.1097/WCO.0000000000001344` · `PMC11882366` · `PMID: 39831588` (`FULL_TEXT_VERIFIED`, `PMC:HTML`): Hold-out lock, "napkin test" (moving-average baseline), scalp EEG temporal-proximity confounder, causality disqualifier.
5. **Alasade et al. (2026)**, *Cureus* 18(5):e109989 — `10.7759/cureus.109989` · `PMC13318060` · `PMID: 42382867` (`FULL_TEXT_VERIFIED`, `JATS:sec1–sec3, TAB1–TAB5`): Verified real May 2026 review (`N=17` scalp studies, PROBAST Risk-of-Bias audit; noted lower venue tier / unregistered protocol).

### 5.2 Foundational Methodological Pillars
- **Maiwald et al. (2004)**, *Physica D* — `10.1016/j.physd.2004.02.013` (`UNACCESSIBLE_PAYWALLED`): `SPH` & `SOP` standard.
- **Snyder et al. (2008)**, *J. Neural Eng.* — `10.1088/1741-2560/5/4/004` · `PMC2888045` · `PMID: 18827312` (`ABSTRACT_ONLY`): Poisson / `TIW` chance-predictor hypothesis test.
- **Goldberger et al. (2000)** (`10.1161/01.CIR.101.23.e215`, `PMID: 10851218`), **Shoeb (2009)** (`hdl.handle.net/1721.1/54669`), **CHB-MIT v1.0.0** (`10.13026/C2K01R`) (`ABSTRACT_ONLY`): Pediatric `256 Hz` scalp EEG benchmark originally annotated for seizure detection.
- **Teixeira et al. (2011)**, *J. Neurosci. Methods* — `10.1016/j.jneumeth.2011.07.002` (`UNACCESSIBLE_PAYWALLED`): `EPILAB` & Firing Power regularization.
- **Bandarabadi et al. (2015)**, *Epilepsy & Behavior* — `10.1016/j.yebeh.2015.03.010` (`UNACCESSIBLE_PAYWALLED`) & **Koutsouvelis et al. (2024)**, *J. Neural Eng.* — `10.1088/1741-2552/ad9ad0` · `arXiv:2407.14876` (`ABSTRACT_ONLY`): Preictal horizon optimization (must be strictly `train_fit`-only).
- **Lin, Lin & Weng (2007)**, *Machine Learning* — `10.1007/s10994-007-5018-6` (`ABSTRACT_ONLY`): Improved Platt scaling.
- **Truong et al. (2018)**, *Neural Networks* — `10.1016/j.neunet.2018.04.018` · `arXiv:1707.01976` · `PMID: 29793128` (`ABSTRACT_ONLY`): Canonical `256 Hz` STFT + CNN CHB-MIT benchmark (`81.2%`, `0.16/h`).
- **Kuhlmann et al. (2018)**, *Nat. Rev. Neurol.* (`10.1038/s41582-018-0055-2`) & *Brain* (`10.1093/brain/awy210`, `PMC6136083`) (`ABSTRACT_ONLY`): Modern prospective/held-out evaluation standards.
- **Segal et al. (2023)**, *Front. Neurosci.* — `10.3389/fnins.2023.1184990` · `PMC10543660` · `PMID: 37790590` (`ABSTRACT_ONLY`) & **Angelopoulos et al. (2025)**, *Ann. Appl. Stat.* — `10.1214/24-aoas1998` · `arXiv:2110.01052` (`ABSTRACT_ONLY`): LTT risk control & sensitivity–FAR trade-off (`100% -> 55%` when `FAR 5.60 -> 0.45/h`).

### 5.3 Recent 2023–2026 Seizure Prediction & Architecture Papers (Plus Flagged Traps)
- **Kuang et al. (2026)**, *Brain Sciences* — `10.3390/brainsci16111155` · `PMC13801241` (`FULL_TEXT_VERIFIED`, `JATS:sec2dot2, sec2dot9, Table 2`): Native `256 Hz`, `60 Hz` notch, zero cross-EDF concatenation, seizure-group chronological splits, 3 seeds.
- **Zhang, Liu & Cai (2026)**, *Brain Sciences* — `10.3390/brainsci16111237` · `PMC13801227` (`FULL_TEXT_VERIFIED`, `JATS:sec3dot2, sec4dot1, Table 5`): Native `256 Hz`, multi-scale temporal conv + WaveConv + BiLSTM, `LOSOCV`.
- **Meng et al. (2025)**, *iScience* — `10.1016/j.isci.2025.114171` · `PMC12723167` (`FULL_TEXT_VERIFIED`, `JATS:sec2.1–2.4, sec8.3.1, tbl6`): Native `256 Hz` STFT, imbalanced Focal Loss (`87.82%` Sens, `0.148/h` FPR, `0.882` AUC).
- **Mohammad & Saeed (2025)**, *MethodsX* — `10.1016/j.mex.2025.103574` · `PMC12423417` (`FULL_TEXT_VERIFIED`, `JATS:sec0003–sec0007`): `256 Hz` raw standardization, `SPH/SOP` schema clarity, multi-EDF contiguity audit.
- **Vafaei & Hosseini (2025)**, *Sensors* — `10.3390/s25051293` · `PMC11902326` (`FULL_TEXT_VERIFIED`, `JATS:sec3dot1–sec3dot4`): EEG Time-Series Transformer, ViT, GAT, and Hybrid CNN-Transformer taxonomy.
- **Additional `ABSTRACT_ONLY` verified references:** `Cao et al. (2026)` (`10.3390/brainsci16010083`, `PMC12838578`, causal Ring-GRU); `Costa et al. (2024)` (`10.1038/s41598-024-56019-z`, `PMC10920642`); `Yuan et al. (2024)` (`10.3390/brainsci14080839`, `PMC11352294`, DenseNet-ViT); `Wu et al. (2023)` (`10.3389/fnhum.2023.1187794`, `PMC10232837`, Gamma-only LSTM).
- **Flagged Protocol/Task Traps (Excluded from Event-Level Baselines):** `Xiang et al. (2025)` (`10.1038/s41598-025-88492-5`, `PMC11790950`, `FULL_TEXT_VERIFIED` — overlapping balanced segment evaluation inflating `Chb1` to `99.95%`); `Rehman & Mun (2026)` (`10.3390/s26030863`, `PMC12899994`), `Li et al. (2025)` (`10.1186/s12967-025-06862-z`, `PMC12329966`), `Gamal & Abdel-Wanes (2026)` (`10.1038/s41598-026-68506-6`, `PMC13554211`), and `Kashefi Amiri et al. (2025)` (`10.1038/s41598-025-18479-9`, `PMC12464174`) — all **ictal seizure detection**, NOT preictal prediction.

---

## 6. Phase 03 Official Framework Docs & Deep-Learning Foundations (Task P03.15)

### 6.1 Official PyTorch & Keras Architecture / Mixed-Precision / CUDA Documentation

All Phase 03 architecture parity, cuDNN eligibility, and AMP design choices were verified against official framework documentation and direct `.venv` signature audits (`torch==2.9.1+cpu`, `tensorflow==2.21.0`):

| Resource | Canonical URL & Verification Method | Verified Technical Specification | Phase 03 Engineering Decision Supported |
| :--- | :--- | :--- | :--- |
| **PyTorch `torch.nn.LSTM`** | `https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html` (`VERIFIED` via official docs + `.venv` `torch==2.9.1`) | `dropout` applies **only between stacked layers** (ignored when `num_layers=1`); dual biases `bias_ih` + `bias_hh` per direction (`+256` params vs Keras single bias for `H=32` BiLSTM); gate order `[i, f, g, o]`; contiguous 1-layer `dropout=0.0` dispatches to fused cuDNN kernels (`aten::_cudnn_rnn`). | `src/models/cnn_bilstm.py` places explicit `TemporalInputDropout(p=0.1, timestep_locked=True)` before a cuDNN-eligible `nn.LSTM(64, 32, num_layers=1, batch_first=True, bidirectional=True)` and documents `+256` dual-bias params (`72,001` vs Keras `71,745` trainable). |
| **PyTorch `torch.nn.Conv1d`** | `https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html` (`VERIFIED` via official docs) | `padding='same'` supports **`stride=1` only** and raises `ValueError` for `stride > 1`. | `SamePadConv1d` in `src/models/cnn_bilstm.py` implements exact TF/Keras asymmetric 1D `SAME` padding (`pad_left = pad_total // 2`, `pad_right = pad_total - pad_left`) for strided `c1(k=7, s=2)` and `c2(k=5, s=2)`. |
| **PyTorch AMP (`torch.amp` & Examples)** | `https://docs.pytorch.org/docs/stable/amp.html` · `https://docs.pytorch.org/docs/stable/notes/amp_examples.html` (`VERIFIED` via official docs) | `torch.amp.autocast(device_type="cuda", dtype=torch.float16)` + `torch.amp.GradScaler`: unscale gradients (`scaler.unscale_(optimizer)`) **before** `clip_grad_norm_`, compute numerically sensitive custom losses in `float32`, and step LR scheduler only when `GradScaler` did not skip the optimizer step. | `AsymmetricFocalHuberLoss` (`src/training/losses.py`) disables autocast internally (`enabled=False`) to evaluate Huber/focal powers in `float32`; `TrainingEngine` handles unscaled clipping and skipped-step scheduler safety. |
| **PyTorch CUDA Semantics** | `https://docs.pytorch.org/docs/stable/notes/cuda.html` (`VERIFIED` via official docs) | CUDA kernel execution is asynchronous; wall-clock profiling requires `torch.cuda.Event(enable_timing=True)` + `torch.cuda.synchronize()`; pinned host memory (`pin_memory=True`) enables async `non_blocking=True` H2D copies. | Phase 03 Colab T4 GPU benchmarks use CUDA events + explicit synchronization (`P03.07`–`P03.08`). |
| **Keras `LSTM`, `Conv1D`, `BatchNormalization`, `LayerNormalization`** | `https://keras.io/api/layers/recurrent_layers/lstm/` · `convolution_layers/convolution1d/` · `normalization_layers/batch_normalization/` · `layer_normalization/` (`VERIFIED` via official docs + direct `inspect.signature` in `.venv` `tensorflow==2.21.0`) | Verified exact defaults in `v17`: `BatchNormalization(momentum=0.99, epsilon=0.001)` (`running = 0.99*running + 0.01*batch`), `LayerNormalization(epsilon=0.001)`, `LSTM(kernel_initializer='glorot_uniform', recurrent_initializer='orthogonal', unit_forget_bias=True, dropout=0.1, recurrent_dropout=0.0)`, `Conv1D(padding='same')` asymmetric right-heavy pad on even lengths. | Anchors `BatchNorm1d(eps=1e-3, momentum=0.01)`, `LayerNorm(64, eps=1e-3)`, `he_normal` / `xavier_uniform_` / `orthogonal_` + `bias_ih[H:2H]=1.0`, and `SamePadConv1d` parity tests in `tests/test_cnn_bilstm_and_loss.py`. |

### 6.2 Foundational Architecture, Loss & Optimization Papers (Phase 03)

All 6 foundational papers below were verified via OpenAlex/Crossref API metadata (`0` retractions):

| ID | Canonical Citation & Identifiers | Access Level | Retracted | Original Method vs `pipeline_3e_v17` Adaptation vs Phase 03 Implementation |
| :--- | :--- | :--- | :---: | :--- |
| **DL1** | **Hochreiter S, Schmidhuber J (1997).** *Long Short-Term Memory*. *Neural Computation* 9(8):1735–1780. DOI: `10.1162/neco.1997.9.8.1735` | `UNACCESSIBLE_PAYWALLED` (OpenAlex verified) | No (`VERIFIED`) | **Original:** Constant error carousel + multiplicative gating mitigating vanishing gradients. **v17 / Phase 03:** 32-unit LSTM cell with `unit_forget_bias=True` and orthogonal recurrent init. |
| **DL2** | **Schuster M, Paliwal KK (1997).** *Bidirectional Recurrent Neural Networks*. *IEEE Transactions on Signal Processing* 45(11):2673–2681. DOI: `10.1109/78.650093` | `UNACCESSIBLE_PAYWALLED` (OpenAlex verified) | No (`VERIFIED`) | **Original:** Forward + backward recurrent sweeps concatenated into unified state (inherently non-causal across window). **v17 / Phase 03:** Branch A `OFFLINE_NON_CAUSAL_REFERENCE` BiLSTM (`[B, 64]` final concat); Branch B causal streaming deferred to Phase 06. |
| **DL3** | **Huber PJ (1964).** *Robust Estimation of a Location Parameter*. *The Annals of Mathematical Statistics* 35(1):73–101. DOI: `10.1214/aoms/1177703732` | `ABSTRACT_ONLY` (OpenAlex verified) | No (`VERIFIED`) | **Original:** Smooth quadratic-to-linear robust M-estimator transition at threshold $\delta$. **v17 / Phase 03:** Base regression error $H_\delta(y - p)$ with $\delta = 0.5$ to damp large EEG artifact outliers. |
| **DL4** | **Lin T-Y, Goyal P, Girshick R, He K, Dollár P (2017 / 2018).** *Focal Loss for Dense Object Detection*. *ICCV 2017* (DOI: `10.1109/ICCV.2017.324`) & *IEEE TPAMI* (DOI: `10.1109/TPAMI.2018.2858826`, `arXiv:1708.02002`) | `ABSTRACT_ONLY` (OpenAlex & arXiv verified) | No (`VERIFIED`) | **Original:** Classification cross-entropy modulated by $(1 - p_t)^\gamma$ for hard-example mining. **`v17` Custom Adaptation:** Author's bespoke regression heuristic multiplying Huber loss by $|y - p|^\gamma$ ($\gamma=1.5$) and asymmetric FN/FP weight ($\alpha_{\text{fn}}=3.0, \alpha_{\text{fp}}=1.0$), **corrupted in `v17` by `(B, B)` broadcasting (`AUD-20`)**. **Phase 03:** Strictly elementwise FP32 `AsymmetricFocalHuberLoss` (`src/training/losses.py`) with double-`where` zero-error autodiff guard and explicit shape-equality rejection. |
| **DL5** | **Kingma DP, Ba J (2015).** *Adam: A Method for Stochastic Optimization*. *ICLR 2015*, `arXiv:1412.6980`, DOI: `10.48550/arXiv.1412.6980` | `ABSTRACT_ONLY` (OpenAlex & arXiv verified) | No (`VERIFIED`) | **Original:** Adaptive first/second moment stochastic optimizer. **v17 / Phase 03:** Faithful `torch.optim.Adam` (`lr=5e-4`, global `clipnorm=1.0`, zero silent swap to `AdamW`). |
| **DL6** | **Loshchilov I, Hutter F (2017).** *SGDR: Stochastic Gradient Descent with Warm Restarts*. *ICLR 2017*, `arXiv:1608.03983`, DOI: `10.48550/arXiv.1608.03983` | `ABSTRACT_ONLY` (OpenAlex & arXiv verified) | No (`VERIFIED`) | **Original:** Cosine annealing learning-rate decay schedule. **v17 / Phase 03:** Single-cycle step-wise cosine decay from `lr_init=5e-4` to `lr_min=1e-5` (`alpha=0.02`) without warm restarts, matching `v17` `CosineDecay`. |

---

## 7. Unified Reference $\to$ Engineering Decision Mapping (Phases 01–06)

| Engineering Decision / Module | Grounding References | Phase |
| :--- | :--- | :---: |
| **Centralized `SeedSequence` + pre-startup `PYTHONHASHSEED` & `CUBLAS_WORKSPACE_CONFIG=:4096:8`** (`src/repro/`, `scripts/run_deterministic.py`) | PyTorch Randomness Docs, `torch.use_deterministic_algorithms`, `torch.utils.data`, NumPy Parallel RNG, Python `PYTHONHASHSEED` Docs | 02–03 |
| **Single Official PyTorch GPU-Reproducible Pipeline (Decision D2)** | PyTorch Randomness Docs, `Lopes 2024 (JATS:Sec14)`, `Kuang 2026 (JATS:sec2dot9dot4)` | 02–06 |
| **4-Layer Per-Record `.npy` `memmap` Shards + Atomic Crash Recovery & Colab Drive Sync** (`src/preprocessing/storage.py`) | NumPy `memmap` Docs, `h5py` Chunking Docs, Google Colab FAQ, `Mohammad & Saeed 2025 (JATS:sec0010)` | 02–03 |
| **Branch A `OFFLINE_NON_CAUSAL_REFERENCE` Parity + Branch B Layer-1 Raw `256 Hz` Isolation (`BranchProvenanceError`)** | MNE Filtering Tutorial, SciPy `decimate`/`sosfiltfilt`/`sosfilt` Docs, `Kuang 2026 (JATS:sec2dot2)`, `Cheng & Goldenholz 2025` | 02–06 |
| **Exact `SE/SPE/PE` Numerical Parity (`ddof=0`, `< r` Chebyshev, `<=` tie-break, DC-included FFT) + Zero Silent Failures** (`src/preprocessing/entropy.py`) | `Richman & Moorman 2000`, `Bandt & Pompe 2002`, `Inouye 1991`, `AntroPy 0.2.3` direct `.venv` source audit | 02 |
| **Faithful PyTorch `CNNBiLSTMEntropyModel` (Strided `SAME` Conv1d, Keras BN/LN eps/momentum, Variational LSTM Input Dropout, cuDNN BiLSTM)** (`src/models/cnn_bilstm.py`) | PyTorch `LSTM`/`Conv1d` Docs, Keras `LSTM`/`Conv1D`/`BatchNormalization`/`LayerNormalization` `.venv` audit, `Hochreiter & Schmidhuber 1997`, `Schuster & Paliwal 1997` | 03 |
| **Strictly Elementwise FP32 `AsymmetricFocalHuberLoss` + `Adam`/`CosineDecay` + Safe AMP** (`src/training/losses.py`, `src/training/engine.py`) | `Huber 1964`, `Lin et al. 2017/2018`, `Kingma & Ba 2015`, `Loshchilov & Hutter 2017`, PyTorch `amp` & `cuda` Docs (`v17` `AUD-20` fix) | 03 |
| **Native `256 Hz` Storage + Controlled `128 Hz` vs `256 Hz` Ablation & Honest Rank Analysis of Strided Conv / Patch Stems** | `Andrade 2024`, `Lopes 2024`, `Meng 2025`, `Kuang 2026`, `Zhang 2026`, `Wu 2023`, [sampling_rate_real_eeg_verification.json](../artifacts/phase02/sampling_rate_real_eeg_verification.json) | 02–06 |
| **5-Fold `A1` Leave-One-Cluster-Out Split (`D1`), Preserved `SPH` Metadata (`D3`), `post_ictal=120s` Ref (`D4`)** | `Kuang 2026 (JATS:sec2dot9)`, `Carmo 2024 (JATS:Sec5)`, `Mohammad & Saeed 2025 (JATS:sec0005–0007)` | 01–05 |
| **Event-Level Clinical Metrics + Distinct APT vs LTT Without False `n_eff` HB Guarantee (`D5`, `D6`)** | `Maiwald 2004`, `Snyder 2008`, `Andrade 2024 (JATS:T1/T2)`, `Carmo 2024 (JATS:Sec6)`, `Cheng & Goldenholz 2025`, `Angelopoulos 2025`, `Segal 2023` | 04–06 |
