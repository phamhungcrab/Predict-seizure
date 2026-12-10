# Full-Rate EEG (256 Hz) & Downsampling Research — Phase 01 (Task P01.12)

> **Evidence Artifacts (`VERIFIED`):**
> - Quantitative DSP Metrics: [sampling_rate_freq_response.json](file:///e:/Predict-seizure/artifacts/phase01/sampling_rate_freq_response.json) (computed deterministically with `scipy 1.18.1` and `mne 1.13.2`).
> - Bode, Zoom Gamma, Group Delay & Aliasing Plot: [sampling_rate_freq_response.png](file:///e:/Predict-seizure/artifacts/phase01/sampling_rate_freq_response.png).
> - Inspected Source Code: [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L86-L96), [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L228-L238), [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L341-L365), [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L546-L550), [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L685-L711).
> - Grounded Literature: [RESEARCH_REFERENCES.md](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md).
>
> **Phase 01 Governance Boundary:** Per Phase 01 rules, `pipeline_3e_v17` (including Branch A's Module 3 reference preprocessing) remains strictly untouched. This research report establishes the mathematical, DSP, and architectural basis for the **Shared Data Contract (full-rate 256 Hz canonical storage)**, **Branch A controlled ablations (Phase 03–04)**, and **Branch B causal real-time 256 Hz streaming (Phase 05–06)**.

---

## 1. Executive Summary & Core Diagnosis

Inspecting [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L87-L96) reveals an internal **Nyquist–Gamma frequency contradiction** (`VERIFIED`):

1. **Module 2 (`Config`)** sets `sfreq = 256 Hz`, `lp_hz = 70.0 Hz`, `notch = [50, 60]`, and explicitly defines the 5th EEG sub-band as **Gamma `(30, 70) Hz`** (`nyq = 128.0 Hz`).
2. **Module 4 (`design_band_filters` / `multiband_window`, lines 341–358)** extracts all 5 sub-bands at `256 Hz` using order-4 Butterworth SOS filters via zero-phase `sosfiltfilt` (effective 8th-order bandpass), producing `X` with shape `(N, 5, 22, 2560)` (`float32`, ~`30.59 GiB` for 42 EDFs) and Z-scores each band per window (`normalize_multiband`).
3. **Module 6 (`_transform`, line 548)** THEN decimates every already-separated band by `ds_factor = 2` (`256 Hz -> 128 Hz`, **new Nyquist frequency = `64.0 Hz`**!) via:
   ```python
   x_ds = sp_decimate(x, ds_factor, axis=2, ftype="fir", zero_phase=True)
   ```
   creating a redundant `Xds` cache (`15.29 GiB` extra in HDF5) where **`64–70 Hz` exceeds the new `64.0 Hz` Nyquist limit**!

Direct source inspection of `scipy.signal.decimate` (`scipy 1.18.1`, `VERIFIED`) and deterministic frequency-response computation prove **four simultaneous DSP pathologies**:

1. **Wide FIR Transition Attenuation (`55–64 Hz` loss):** Because `v17` passes `ftype="fir"` without specifying `n`, SciPy constructs a **41-tap Hamming FIR** (`n = 20 * q = 40`, cutoff `Wn = 1/q = 0.5 -> 64.0 Hz`) applied once via `resample_poly(x, 1, 2, window=b)`. Its `-3 dB` point falls at **`61.47 Hz`** and its `-6.01 dB` point sits right at **`64.00 Hz`**, destroying **`33.42%`** of white-spectrum energy in the sub-Nyquist `55–64 Hz` Gamma region (`DERIVED`).
2. **Supra-Nyquist Aliasing (`64–70 Hz` folds into `58–64 Hz`):** Because a 41-tap Hamming FIR rolls off gently (`-9.48 dB` at `66 Hz`, `-14.20 dB` at `68 Hz`, `-20.62 dB` at `70 Hz`), **`8.92%`** of `64–70 Hz` energy survives anti-aliasing and **folds back into `58–64 Hz`** upon 2× subsampling (`66 Hz -> 62 Hz`, `68 Hz -> 60 Hz`, `70 Hz -> 58 Hz`). This creates an aliased-to-true power contamination ratio of **`16.20%` (`-7.91 dB`)** standalone and **`12.15%` (`-9.16 dB`)** even after `v17`'s order-4 Butterworth Gamma bandpass (`VERIFIED` both analytically and via 10-second time-domain sine-tone injection!).
3. **Hidden Non-Causal Lookahead (`78.125 ms`):** Setting `zero_phase=True` shifts outputs backward by `half_len = 20` samples (`20 / 256 = 78.125 ms`) using future samples (`LK-03`), disqualifying `v17`'s decimation for Branch B real-time streaming.
4. **Alternative IIR Decimation (`ftype="iir"`) Is Even Worse for Gamma:** SciPy's default order-8 Chebyshev Type I anti-aliasing filter sets `Wn = 0.8 / q = 0.4` (**`51.2 Hz`**!), which eliminates aliasing (`< -66 dB` at `64 Hz`) only by **wiping out `99.67%` of `55–64 Hz` Gamma** (`42.79%` total `30–70 Hz` white Gamma loss) and introducing severe causal group-delay dispersion (`17.19 ms` at `10 Hz` rising to **`63.48 ms`** inside `0.5–51.2 Hz`) if run causally!
5. **Redundant Dual Notch (`50 Hz + 60 Hz`) on US CHB-MIT:** `pipeline_3e_v17` line 93 notches BOTH `50 Hz` (European mains) and `60 Hz` (US Boston mains where CHB-MIT was recorded), carving an unnecessary `-56.0 dB` trench at `50 Hz` inside Gamma (`4.65%` white Gamma energy lost to MNE bandpass + dual notch vs `0.20%` for bandpass alone!).

**Bottom-Line Recommendation (`INTERPRETATION`):**
- **Canonical Storage (`Shared Data Contract`):** Retain **full-rate `256 Hz`** waveforms (zero loss, zero aliasing, `200 Hz` unnecessary for CHB-MIT since raw data is already natively `256 Hz`, and storage savings come from dropping pre-materialized 5-band `float32` `X + Xds` rather than throwing away Nyquist bandwidth!).
- **Branch A (`Phase 01–04`):** Keep `v17` reference intact in Phase 01; in Phase 03–04 run a controlled ablation comparing `128 Hz` vs `256 Hz` ingested via **learned strided `Conv1D` (`stride=4`) or patch embedding (`P=32`)**, which matches the exact `80`-step temporal bottleneck (`71,937` params) with zero Gamma destruction.
- **Branch B (`Phase 05–06`):** Mandate **strictly causal full-rate `256 Hz`** ingestion (`scipy.signal.sosfilt(..., zi=state)` + `60 Hz` notch for CHB-MIT + causal `TCN`/unidirectional `GRU`/`LSTM`), achieving `0 ms` lookahead and full `30–70 Hz` Gamma fidelity.

---

## 2. Deterministic SciPy DSP Frequency-Response & Aliasing Audit

All measurements below were computed in `.venv` (`scipy 1.18.1`, `mne 1.13.2`) over a 4,097-point linear frequency grid (`0.000–128.000 Hz`, $\Delta f = 0.03125\text{ Hz}$) and cross-checked with time-domain 10-second (`N = 2,560` samples, matching `Config.window_s = 10`) sine-wave injections ([sampling_rate_freq_response.json](file:///e:/Predict-seizure/artifacts/phase01/sampling_rate_freq_response.json)).

### 2.1 Visual Overview (Bode Magnitude, Gamma Zoom, Group Delay, Energy & Aliasing)

![EEG Sampling Rate and Anti-Aliasing Frequency Response Analysis](file:///e:/Predict-seizure/artifacts/phase01/sampling_rate_freq_response.png)

### 2.2 Exact Magnitude Attenuation Across Sampling-Rate & Anti-Aliasing Designs (`dB`, `VERIFIED`)

| Probe Freq (Hz) | `256 Hz` Full-Rate (`Nyq = 128 Hz`) | `200 Hz` `resample_poly(25,32)` (`Nyq = 100 Hz`) | `128 Hz` FIR-41 Hamming (`v17` exact, `Nyq = 64 Hz`) | `128 Hz` Cheby1-8 `zero_phase=True` (SciPy default) | `128 Hz` Cheby1-8 `zero_phase=False` (Causal IIR) | `v17` MNE `BP(0.5–70)` + `Notch(50,60)` | `v17` Butter-4 `sosfiltfilt` Gamma `(30–70)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **30.0** | `0.00 dB` | `+0.01 dB` | `+0.02 dB` | `-0.01 dB` | `-0.00 dB` | `-0.00 dB` | `-6.02 dB` |
| **40.0** | `0.00 dB` | `-0.00 dB` | `+0.00 dB` | `-0.09 dB` | `-0.04 dB` | `-0.01 dB` | `-0.00 dB` |
| **45.0** | `0.00 dB` | `+0.01 dB` | `+0.02 dB` | `-0.01 dB` | `-0.00 dB` | `-0.01 dB` | `-0.00 dB` |
| **50.0** | `0.00 dB` | `+0.01 dB` | `+0.02 dB` | `-0.02 dB` | `-0.01 dB` | **`-56.01 dB`** | `-0.00 dB` |
| **51.2** | `0.00 dB` | `+0.01 dB` | `+0.03 dB` | **`-0.10 dB`** ($W_n$) | `-0.05 dB` ($W_n$) | `+0.00 dB` | `-0.00 dB` |
| **55.0** | `0.00 dB` | `+0.00 dB` | `-0.13 dB` | **`-13.45 dB`** | `-6.72 dB` | `-0.01 dB` | `-0.00 dB` |
| **58.0** | `0.00 dB` | `-0.00 dB` | `-0.84 dB` | **`-33.20 dB`** | `-16.60 dB` | `-0.02 dB` | `-0.01 dB` |
| **60.0** | `0.00 dB` | `+0.00 dB` | `-1.87 dB` | **`-45.14 dB`** | `-22.57 dB` | **`-56.40 dB`** | `-0.06 dB` |
| **62.0** | `0.00 dB` | `+0.01 dB` | **`-3.54 dB`** | **`-56.10 dB`** | `-28.05 dB` | `+0.01 dB` | `-0.20 dB` |
| **64.0 (Nyq₁₂₈)** | `0.00 dB` | `+0.01 dB` | **`-6.01 dB`** | `-66.32 dB` | `-33.16 dB` | `-0.00 dB` | `-0.57 dB` |
| **66.0 (Alias→62)** | `0.00 dB` | `+0.02 dB` | **`-9.48 dB`** *(leaks!)* | `-76.00 dB` | `-38.00 dB` | `+0.00 dB` | `-1.44 dB` |
| **68.0 (Alias→60)** | `0.00 dB` | `+0.01 dB` | **`-14.20 dB`** *(leaks!)* | `-85.27 dB` | `-42.64 dB` | `+0.00 dB` | `-3.17 dB` |
| **70.0 (Alias→58)** | `0.00 dB` | `+0.01 dB` | **`-20.62 dB`** *(leaks!)* | `-94.24 dB` | `-47.12 dB` | `-0.04 dB` | `-6.02 dB` |
| **75.0** | `0.00 dB` | `-0.01 dB` | `-64.42 dB` | `-115.85 dB` | `-57.93 dB` | `-1.57 dB` | `-17.29 dB` |
| **90.0** | `0.00 dB` | `-0.66 dB` | `-57.16 dB` | `-180.46 dB` | `-90.23 dB` | `-52.76 dB` | `-57.20 dB` |
| **100.0 (Nyq₂₀₀)** | `0.00 dB` | **`-6.02 dB`** | `-65.99 dB` | `-230.38 dB` | `-115.19 dB` | `-62.05 dB` | `-85.16 dB` |

### 2.3 Gamma Sub-Band Energy Retention, Ripple, Phase/Delay & Aliasing Summary (`VERIFIED`)

| Metric (over `30–70 Hz` Gamma) | `256 Hz` Full-Rate | `200 Hz` `resample_poly(25,32)` | `128 Hz` FIR-41 (`v17` exact) | `128 Hz` Cheby1-8 Zero-Phase | `128 Hz` Cheby1-8 Causal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Samples / 10-s window** | `2,560` | `2,000` | `1,280` | `1,280` | `1,280` |
| **Nyquist Frequency ($f_s / 2$)** | `128.0 Hz` | `100.0 Hz` | `64.0 Hz` | `64.0 Hz` | `64.0 Hz` |
| **Gamma Upper / Nyquist Ratio** | `0.547` (safe) | `0.700` (safe) | **`1.094` (EXCEEDS NYQUIST)** | **`1.094` (EXCEEDS NYQUIST)** | **`1.094` (EXCEEDS NYQUIST)** |
| **-3 dB / -6 dB Cutoff** | None / None | `96.06 Hz` / `100.00 Hz` | **`61.47 Hz` / `64.00 Hz`** | **`53.06 Hz` / `53.75 Hz`** | **`53.75 Hz` / `54.78 Hz`** |
| **Passband Ripple (`0.5–45 Hz`)** | `0.000 dB` | `0.013 dB` | `0.024 dB` | `0.100 dB` | `0.050 dB` |
| **Phase / Causal Delay Behavior** | `0 ms` delay, `0 ms` lookahead | Non-causal zero-phase polyphase | **`78.125 ms` lookahead** (`20` samp) | Non-causal `sosfiltfilt` | **Nonlinear GD**: `17.2 ms` @10 Hz $\to$ **`63.5 ms`** max (`0.5–51.2 Hz`) |
| **White Energy Retained `30–55 Hz`** | `100.00%` | `100.15%` | `100.21%` | `91.41%` (`-8.59%`) | — |
| **White Energy Retained `55–64 Hz`** | `100.00%` | `100.04%` | **`66.58%` (`-33.42%` lost)** | **`0.33%` (`-99.67%` lost)** | — |
| **Aliased Leakage from `64–70 Hz`** | `0.00%` | `0.00%` | **`8.92%`** (folds into `58–64 Hz`) | `0.000003%` | — |
| **Aliased-to-True Ratio in `58–64 Hz`** | `0.00%` ($-\infty$ dB) | `0.00%` ($-\infty$ dB) | **`16.20%` (`-7.91 dB`)** standalone; **`12.15%` (`-9.16 dB`)** post-`v17` BP | `0.06%` (`-32.3 dB`) | — |
| **Total Unaliased `30–70 Hz` White Loss** | **`0.00%`** | **`~0.00%`** | **`22.39%`** standalone (`17.98%` post-BP) | **`42.79%`** standalone (`40.74%` post-BP) | — |
| **Sub-Nyquist `30–64 Hz` Pink ($1/f^{1.5}$) Loss** | `0.00%` | `~0.00%` | **`5.26%`** (plus `100%` of `64–70 Hz`) | **`22.01%`** (plus `100%` of `64–70 Hz`) | — |

### 2.4 Time-Domain 10-Second Sine-Tone Injection Verification (`VERIFIED`)

Injecting unit-amplitude sinusoids ($x[n] = \sin(2\pi f_0 n / 256)$, $N = 2,560$ samples = `10 s`) directly into `scipy.signal.decimate(..., 2, ftype="fir", zero_phase=True)` (`pipeline_3e_v17` line 548) and measuring steady-state power + FFT peak frequency in the interior `[2 s, 8 s]` confirms the exact fold-back physics:

| Input Tone $f_0$ | Theoretical Alias @ 128 Hz | Measured Peak @ 128 Hz (FIR-41) | `256 Hz` Retained Power | `200 Hz` Polyphase Retained Power | `128 Hz` FIR-41 (`v17`) Retained Power | `128 Hz` Cheby1-8 (`zp`) Retained Power | Physical Interpretation |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **40 Hz** | `40.0 Hz` | `40.000 Hz` | `100.00%` | `99.99%` | `100.03%` (`+0.001 dB`) | `97.96%` (`-0.090 dB`) | Safely inside low-Gamma passband |
| **55 Hz** | `55.0 Hz` | `55.000 Hz` | `100.00%` | `100.01%` | `97.04%` (`-0.131 dB`) | **`4.52%` (`-13.445 dB`)** | Cheby1-8 already kills 95.5% of 55 Hz |
| **62 Hz** | `62.0 Hz` | `62.000 Hz` | `100.00%` | `100.14%` | **`44.26%` (`-3.540 dB`)** | **`0.0002%` (`-56.098 dB`)** | `v17` FIR loses >55% of sub-Nyquist 62 Hz |
| **66 Hz** | **`62.0 Hz`** | **`62.000 Hz`** | `100.00%` | `100.35%` | **`11.28%` (`-9.475 dB`)** | `0.000003%` (`-75.999 dB`) | **Aliased phantom peak at 62 Hz!** |
| **68 Hz** | **`60.0 Hz`** | **`60.000 Hz`** | `100.00%` | `100.33%` | **`3.80%` (`-14.199 dB`)** | `0.000000%` (`-85.272 dB`) | **Aliased back onto 60 Hz mains bin!** |
| **70 Hz** | **`58.0 Hz`** | **`58.000 Hz`** | `100.00%` | `100.19%` | **`0.87%` (`-20.617 dB`)** | `0.000000%` (`-94.245 dB`) | **Aliased phantom peak at 58 Hz!** |

> **Subtle Cascaded Insight (`DERIVED`):** In `pipeline_3e_v17`, even BEFORE decimation, applying `MNE BP(0.5–70)` + `Notch(50, 60)` + `Butterworth-4 sosfiltfilt(30–70)` leaves **`83.93%`** of white `30–70 Hz` Gamma energy (due to the 50/60 Hz trenches and `-6.02 dB` Butterworth edges at 30 & 70 Hz). Adding `128 Hz` FIR-41 decimation drops unaliased retained Gamma down to **`68.80%`** while injecting aliased `64–70 Hz` components back into `58–64 Hz`!

---

## 3. Strict Conceptual Taxonomy: Seven Distinct Reduction Mechanisms

A recurring source of confusion in EEG ML engineering is conflating **signal downsampling** with other forms of data, temporal, or dimensional reduction. The table below formally separates all **7 distinct concepts** (`DERIVED` + `VERIFIED` code pointers in `pipeline_3e_v17`):

| # | Mechanism | Domain Operated On | Mathematical Definition | Changes Nyquist Limit $f_{\text{Nyq}}$? | Information Lost / Trade-Off | Concrete Example in `pipeline_3e_v17` or Phase 02–06 |
| :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| **1** | **Signal Downsampling (Decimation)** | Raw/filtered waveform time axis ($f_s \to f_s / q$) | Low-pass anti-aliasing $H(\omega)$ + subsampling $y[n] = (h * x)[qn]$ | **YES (irreversibly lowers $f_{\text{Nyq}} = f_s/(2q)$)** | Permanently destroys all frequencies $> f_s/(2q)$ and attenuates transition band; risks aliasing & phase delay | `pipeline_3e_v17` line 548: `sp_decimate(x, 2, ftype='fir', zero_phase=True)` (`256 -> 128 Hz`, cuts $f_{\text{Nyq}}$ from `128 -> 64 Hz`) |
| **2** | **Channel Reduction** | Spatial electrode axis ($C \to C'$) | Selecting/deduplicating subset of bipolar derivations $X \in \mathbb{R}^{C \times T} \to \mathbb{R}^{C' \times T}$ | No | Drops redundant/noisy channels (safe if exact duplicate like `T8-P8-1`); dropping unique electrodes reduces spatial coverage of seizure focus | `pipeline_3e_v17` lines 217–226 (`T8-P8` deduplication `23 -> 22` ch); `Kuang 2026` 21 canonical bipolar derivations |
| **3** | **Training-Window Undersampling** | Dataset sample axis ($N_{\text{inter}} \to N'_{\text{inter}}$) | Subsampling majority-class (`y=0`) training windows per fold to combat class imbalance | No | Discards interictal background diversity (e.g., sleep stages, artifacts) if too aggressive; must NEVER touch `val`, `calib`, or `test` | `pipeline_3e_v17` line 1143: `n0 = min(len(idx_i), len(idx_p) * 2)` (keeps only `2:1` interictal:preictal in `tr_fit`) |
| **4** | **Neural Pooling** | Internal latent feature map axis ($L \to L/p$) | Fixed non-parametric local aggregation (`MaxPool1D`, `AvgPool1D`) after learned nonlinear conv filters | **No** (acts on learned filter-bank envelopes, NOT raw Nyquist sampling!) | Smooths fine temporal phase while retaining high-frequency *presence/energy* already detected by preceding Conv filters | `pipeline_3e_v17` line 693: `MaxPooling1D(4)` compressing `320 -> 80` steps after `c1` and `c2` |
| **5** | **Strided Convolution** | Raw or latent sequence axis ($T \to T/s$) | Learned linear filter bank + step-$s$ subsampling: $z_k[m] = \sum_{j=0}^{K-1} w_{k,j} x[ms + j]$ | **No** (multiple learned filters span sub-bands before striding!) | Learns task-optimal temporal/spectral basis (including `55–70 Hz` Gamma waveforms at `256 Hz`!) while matching desired sequence length | `pipeline_3e_v17` lines 689, 691 (`Conv1D(32, 7, strides=2)`, `Conv1D(64, 5, strides=2)`); proposed `stride=4` stem on `256 Hz` |
| **6** | **Patch Embedding** | Sequence or 2D time-frequency axis into tokens ($T \to T/P$) | Partition input into patches of $P$ samples (or $P_f \times P_t$ STFT tiles) + linear projection $E \in \mathbb{R}^{d_{\text{model}} \times (C\cdot P)}$ | **No** (each token sees all $P$ full-rate `256 Hz` samples!) | Trades intra-patch sample resolution for global self-attention over $N_{\text{tok}} = T/P$ tokens with $O((T/P)^2)$ complexity | **Branch A Model 4 (`Lightweight EEG ViT`)**: `P=32` samples (`125 ms` at `256 Hz`) $\to$ `80` tokens per 10-s window (exact same token count as `v17` BiLSTM!) |
| **7** | **Feature Dimensionality Reduction** | Feature-vector axis ($D \to D'$) | Explicit summary statistics (`SE`, `SPE`, `PE`, band power), linear projections (`PCA`/`CSP`), or MLP bottlenecks | **No** (if computed at native `256 Hz` prior to projection!) | Compresses redundant feature variance into compact representations to limit overfitting on small `N=7` patient datasets | `pipeline_3e_v17` Module 4 (`SE/SPE/PE`: `2560 -> 3` scalars/ch) & Module 7 (`Dense(32)`, `Dense(48)` fusion) |

---

## 4. Literature Evidence: Full-Rate 256 Hz vs Downsampled CHB-MIT Pipelines

Cross-checking our verified full-text literature corpus ([RESEARCH_REFERENCES.md](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md)) shows a **strong consensus among modern 2024–2026 seizure prediction studies to RETAIN native `256 Hz` on CHB-MIT** rather than decimating to `128 Hz`:

| Verified Study | Dataset & Sampling Rate Used | Filter / Band Policy | Why Native `256 Hz` Was Kept (Verified Locator) |
| :--- | :--- | :--- | :--- |
| **Andrade, Teixeira & Pinto (2024)** (`PMC11284155`, *Front. Neurosci.*) | CHB-MIT: **`256 Hz` native** (NO downsampling) | `0.5–60 Hz` bandpass (`JATS:sec8`) | Explicitly states downsampling was ONLY applied to `AES` and `Epilepsy Ecosystem` because their raw rates *exceeded* `256 Hz` (`JATS:sec8`). |
| **Lopes et al. (2024)** (`PMC11187122`, *Sci. Rep.*) | EPILEPSIAE (`256 Hz`) & Freiburg Personal (resampled to **`256 Hz`**) | Preserves full `256 Hz` into `DCAE + BiLSTM` (`JATS:Sec4`, `Sec5`) | Standardizes higher-rate `2500 Hz` data to `256 Hz` (not `128 Hz`) as the canonical scalp EEG deep-learning rate. |
| **Mohammad & Saeed (2025)** (`PMC12423417`, *MethodsX* `MLSPred-Bench`) | TUSZ (`7,377` EDFs): standardized to **`256 Hz`** | Raw `20 × 1280` (5-s @ `256 Hz`) into DL (`JATS:sec0003`, `sec0011`) | Explicitly adopts `256 Hz` as the universal benchmark sampling frequency for deep seizure prediction. |
| **Meng et al. (2025)** (`PMC12723167`, *iScience* `3D-SERESNet`) | CHB-MIT: **`256 Hz` native** | `60 Hz` notch + 256-pt STFT on 10-s windows (`JATS:sec8.3.1`) | Computes full-resolution spectrograms directly from `256 Hz` (`0–128 Hz` Nyquist) without anti-aliasing loss. |
| **Kuang et al. (2026)** (`PMC13801241`, *Brain Sci.* `CGD-Net`) | CHB-MIT: **`256 Hz` native** | `1–70 Hz` bandpass + **`60 Hz` notch only** (`JATS:sec2dot2`) | Uses full `256 Hz` directly into 1D-CNN temporal encoder — preserves the entire `30–70 Hz` Gamma band cleanly! |
| **Zhang, Liu & Cai (2026)** (`PMC13801227`, *Brain Sci.*) | CHB-MIT & Siena: **`256 Hz`** | `0.5–64 Hz` + `60 Hz` (CHB-MIT) / `50 Hz` (Siena) (`JATS:sec4dot1`) | Ingests `256 Hz` directly into WaveConv + 5 parallel multi-scale temporal convolutions + BiLSTM. |
| **Wu et al. (2023)** (`PMC10232837`, *Front. Hum. Neurosci.*, `ABSTRACT_ONLY`) | CHB-MIT: Gamma-band raw EEG | End-to-end LSTM on **Gamma band only** | Demonstrates that Gamma-band dynamics alone carry predictive signal — reinforcing why `128 Hz` decimation damaging `55–70 Hz` is scientifically counter-productive. |
| **Downsampled `128 Hz` Pipelines** (e.g., `pipeline_3e_v17` Module 6) | CHB-MIT `256 Hz -> 128 Hz` (`q = 2`) | `0.5–70 Hz` + Gamma `(30, 70)` + FIR-41 decimation | Primarily motivated by legacy **CPU-only training** sequence length reduction (`2560 -> 1280` samples) — a bottleneck that disappears with GPU training and learned strided Conv/Patch stems! |

---

## 5. Exact Neural Architecture & Compute Math: Why Full 256 Hz Needs Zero Pre-Decimation

A common myth is that feeding `256 Hz` (`2,560` samples / 10-s window) instead of `128 Hz` (`1,280` samples) doubles parameter count or breaks small-sample generalization on `chb01`. **Exact tensor-shape and parameter verification (`DERIVED`, computed via Python)** disproves this:

| Model Configuration (`22` deduplicated channels, `5` bands $\implies$ `feat = 110`, `ent = 66`) | Input Shape `(T, F)` | After `c1` | After `c2` | After `MaxPool(4)` (Into BiLSTM/Attn) | Effective CNN Receptive Field | Total Trainable Parameters | Gamma `30–70 Hz` Preserved? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v17` Baseline (`128 Hz`, `ds_factor=2`)** (`c1: k=7, s=2`, `c2: k=5, s=2`, `pool=4`) | `(1280, 110)` | `640` | `320` | **`80` steps** (`125 ms/step`) | `27` samp (`210.9 ms`) | **`71,937`** | **NO** (`22.4%` loss + `16.2%` alias!) |
| **`200 Hz` Polyphase** (same strides) | `(2000, 110)` | `1000` | `500` | `125` steps (`80 ms/step`) | `27` samp (`135.0 ms`) | **`71,937`** | Yes (`~100%`, non-integer resampling overhead) |
| **`256 Hz` Full-Rate (same `s1=2`)** | `(2560, 110)` | `1280` | `640` | `160` steps (`62.5 ms/step`) | `27` samp (`105.5 ms`) | **`71,937`** | **YES (`100%`, 0% alias)** |
| **`256 Hz` Full-Rate + Learned Stride (`c1: k=7, s=4` or `k=15, s=4`)** | `(2560, 110)` | **`640`** | **`320`** | **`80` steps** (`125 ms/step`) | `47` samp (`183.6 ms`) [or `55` samp = `214.8 ms` at `k=15`] | **`71,937`** (`100,097` at `k=15`) | **YES (`100%`, 0% alias, 0 ms decimate lookahead!)** |
| **`256 Hz` Lightweight EEG ViT Patch Stem (`P = 32` samp = `125 ms`)** | `(2560, 22)` raw | — | — | **`80` tokens** (`125 ms/token`) | `32` samp (`125 ms`) local + `10 s` global attn | Compact (`~80K–150K`) | **YES (`100%`, learns cross-band & Gamma jointly!)** |

### Why Learned Strided Convolutions / Patch Embeddings Beat Pre-Decimation
1. **Zero Parameter Penalty:** Because 1D convolution weights depend only on `(kernel_size, in_channels, out_channels)`, switching input length from `1280` (`128 Hz`) to `2560` (`256 Hz`) adds **zero extra parameters** (`71,937` $\to$ `71,937`), and using `stride = 4` in `c1` (or `patch_size = 32` in ViT) feeds the **exact same `80` temporal steps** to the BiLSTM / TCN / Transformer core!
2. **Task-Adaptive Spectral Preservation:** In `v17`, decimation applies a single rigid low-pass filter (`Wn = 64 Hz`) that obliterates `55–70 Hz` Gamma *before* the neural network ever sees it. With a `256 Hz` strided `Conv1D` stem (`32` learned kernels), different kernels automatically specialize in slow $\delta/\theta$ envelopes *and* fast `30–70 Hz` Gamma bursts before subsampling their **envelope activations** — avoiding raw Nyquist aliasing altogether!
3. **Massive Storage Win Without Downsampling:** The reason `pipeline_3e_v17`'s HDF5 exploded to **`45.9 GiB`** (`30.0x` raw EDF size) is NOT because `sfreq = 256 Hz` — raw `256 Hz` `int16` EDFs for all 42 `chb01` files total only **`1.60 GiB`** (`23` ch) / **`1.53 GiB`** (`22` ch)! The `30x` bloat came from storing 50%-overlapping 5-band `float32` `X` (`30.59 GiB`) PLUS redundant `Xds` (`15.29 GiB`). Storing a single continuous per-file `256 Hz` `float16` (or scaled `int16`) clean cache requires only **`~1.53 GiB`** (`0.033x` of `v17`'s HDF5!) while preserving 100% of `0.5–128 Hz` signal fidelity!

---

## 6. Binding Sampling-Rate Policy Across Branches & Phases

| Scope | Sampling Rate Policy | Anti-Aliasing / Notch Policy | Rationale & Phase Boundary |
| :--- | :--- | :--- | :--- |
| **Phase 01 (`pipeline_3e_v17` Reference)** | **Read-only (`256 Hz -> 128 Hz` FIR-41 inside Module 6)** | Unchanged (`[50, 60]` notch, `0.5–70 Hz` MNE) | Phase 01 rule forbids modifying `pipeline_3e_v17` or Branch A's Module 3 reference. |
| **Shared Data Contract (`Phase 01–02`)** | **Native `256 Hz` canonical storage** (continuous per-file arrays + manifest index, zero pre-decimation, zero pre-windowing bloat) | Per-file metadata records native `sfreq=256 Hz`, line frequency (`60 Hz` US for CHB-MIT) | Serves BOTH Branch A (exact reproducible offline preprocessing) and Branch B (strictly causal streaming) from one lightweight (`~1.5–3 GiB`) source of truth. |
| **Branch A (`Phase 03–04` Offline Benchmark)** | Primary: **Full-rate `256 Hz`** (with strided `Conv1D` / patch stem); Controlled Ablation: `128 Hz` (`q=2`) vs `256 Hz` on matched split | Region-appropriate **`60 Hz` notch** for CHB-MIT (plus `120 Hz` harmonic if `lp_hz > 100 Hz`), `0.5–70 Hz` bandpass | Empirically quantifies whether preserving `55–70 Hz` Gamma improves `chb01` `AUC-PR` and recovers missed folds (`chb01_15`, `chb01_18`) under identical event-group LOSO folds (`HYPOTHESIS`). |
| **Branch B (`Phase 05–06` Causal Real-Time)** | **Strictly native `256 Hz`** — NO `scipy.signal.decimate(..., zero_phase=True)` | Stateful causal `scipy.signal.sosfilt(..., zi=state)` (`0.5–70 Hz` + `60 Hz` IIR notch), reset at every file boundary / gap `> 1.5 * step_s` | Eliminates `78.125 ms` FIR lookahead and `63.5 ms` nonlinear Cheby1 phase dispersion while delivering `0.0` future-perturbation invariance (`LK-03`). |
