# BRANCH_B_CAUSAL_REQUIREMENTS.md — Look-Ahead Leakage Audit & Causal Real-Time 256 Hz Specification

> **Task:** P01.09 (Look-Ahead Leakage Audit & Synthetic Experiment)  
> **Executable Test Suite:** [`tests/test_future_dependency.py`](file:///e:/Predict-seizure/tests/test_future_dependency.py) (`5 passed` in `pytest`)  
> **Quantitative Evidence Artifact:** [`artifacts/phase01/lookahead_synthetic_audit.json`](file:///e:/Predict-seizure/artifacts/phase01/lookahead_synthetic_audit.json)  
> **Audited Baseline:** [`pipeline_3e_v17`](file:///e:/Predict-seizure/pipeline_3e_v17) (`L228–232`, `L341–358`, `L546–549`, `L695`, `L756–820`)

---

## 1. Exact DSP Filter & Causality Inventory of `pipeline_3e_v17`

| Stage & Code Location | Operator & Library Call | Phase & Effective Order / Tap Length | Padding & Edge Handling | Causality Regime |
|---|---|---|---|---|
| **Stage 1: Bandpass** (`load_edf`, `L228`) | `mne.io.Raw.filter(0.5, 70.0)` | Default `firwin`, `phase="zero"` (symmetric linear-phase FIR); **`1,691` taps** (`6.6055 s`, half-length **`845` samples = `3.3008 s`** at `256 Hz`) | Overlap-add FFT convolution with reflection padding (`pad="reflect_limited"`) across the **entire EDF before windowing** | **Case 1 (Non-causal across full recording — LEAKS PAST `window_end`)** |
| **Stage 2: Notch** (`load_edf`, `L229`) | `mne.io.Raw.notch_filter([50, 60])` | Default `firwin`, `phase="zero"`, `trans_bandwidth=1.0 Hz`; **`1,691` taps** (half-length **`845` samples = `3.3008 s`**) | Same full-recording overlap-add reflection padding; cascades with Stage 1 to **`1,690` samples (`6.6016 s`)** exact future support | **Case 1 (Non-causal across full recording — LEAKS PAST `window_end`)** |
| **Stage 3: Resampling** (`load_edf`, `L232`) | `raw.resample(256)` *(inactive on `chb01`)* | Global FFT frequency-domain resampling (infinite bidirectional support) | Global FFT periodic/padded block across full EDF | **Case 1** (when $f_s \neq 256\text{ Hz}$) |
| **Stage 4: 5-Band Split** (`multiband_window`, `L341–358`) | `butter(4, [lo, hi], output="sos")` + `scipy.signal.sosfiltfilt` | Forward + backward 4th-order Butterworth IIR $\Rightarrow$ **effective 8th-order zero-phase IIR** (infinite impulse response within buffer) | Default `padtype="odd"`, `padlen = 3 * (2*n_sections + 1) = 27` samples inside each `2,560`-sample (`10 s`) window | **Case 2 (Buffer-causal wrt `t >= window_end`; non-causal inside `[t, t+10s)`)** |
| **Stage 5: Anti-Alias Decimation** (`_transform`, `L548`) | `scipy.signal.decimate(x, 2, ftype="fir", zero_phase=True)` | `firwin(41, 0.5, window="hamming")` (`41` taps, `half_len = 10*q = 20`, `-6.01 dB @ 64 Hz`) executed as a **single pass** via `resample_poly(x, 1, 2, axis=axis, window=b)` shifted back by `20` samples (`78.125 ms` nominal half-width) | Default `resample_poly` zero-padding (`padtype="constant"`, `cval=0.0`) inside each `10 s` window | **Case 2 (Buffer-causal wrt `t >= window_end`; non-causal inside `[t, t+10s)`)** |
| **Stage 6: Sequence Encoder** (`build_model`, `L695`) | `Bidirectional(LSTM(32))` | Forward + backward recurrent sweep across all `80` temporal tokens (`10 s`) | Zero initial hidden state per window | **Case 2 (Buffer-causal wrt `t >= window_end`; non-causal inside window)** |

---

## 2. Three Causality Regimes: Case 1 vs. Case 2 vs. Case 3

A rigorous biomedical audit must never conflate **Case 1** and **Case 2**:

1. **Case 1 — Full-Recording Non-Causal Preprocessing (`PROHIBITED` in BOTH Branch A and Branch B):**
   - Filtering/notching/resampling the full 1-hour EDF *before* slicing windows (`pipeline_3e_v17:L228–229`).
   - **Why it is invalid even for offline prediction benchmarks:** Every window `[t, t+10s)` absorbs future EEG samples strictly *after* `window_end` ($t + 10\text{ s}$). For windows immediately preceding seizure onset ($\text{tts} \in [0, 6.60\text{ s}]$), high-amplitude ictal spikes at $t \ge t_{\text{onset}}$ bleed backward into pre-onset training and test features!
2. **Case 2 — Buffer-Causal / Window-Local Non-Causal Processing (`PERMITTED ONLY IN BRANCH A OFFLINE`):**
   - Slicing the raw buffer `[window_start, window_end)` **first** (only already-collected past samples $t < t_{\text{decision}}$), and then applying `sosfiltfilt`, `decimate(..., zero_phase=True)`, or `BiLSTM` strictly inside that finite `10 s` buffer.
   - **Strict external causality:** Has **`0.0` exact dependency** on any future sample at $t \ge t_{\text{window\_end}}$ (`VERIFIED` below).
   - **Why Case 2 is still rejected for Branch B real-time streaming:** (a) Non-causal *within* the `10 s` buffer (a burst at $t = 29\text{ s}$ alters filtered delta estimates back to $t = 20\text{ s}$), (b) severe edge-padding ringing on every `10 s` window boundary (especially for `0.5–4 Hz` delta where one cycle spans `2 s` and `10 s` holds only 5 cycles), and (c) redundant O(window_len) re-filtering on every overlapping hop instead of O(step_len) continuous filtering.
3. **Case 3 — Branch B True Causal Streaming (`MANDATORY FOR BRANCH B`):**
   - Continuous sample-by-sample / chunk-by-chunk stateful filtering via `scipy.signal.sosfilt(sos, chunk, zi=state)` (or strictly causal FIR / minimum-phase IIR) coupled with causal neural architectures (`Causal TCN`, unidirectional `GRU`/`LSTM`, causal-masked Transformer).
   - Guarantees **exact `max_abs_diff == 0.0`** at every sample $t < t_{\text{cutoff}}$, zero window-boundary filter transients (except explicit cold-start / post-gap warm-up), and exact bit-level equivalence between continuous stream execution and 1-second chunked streaming.

---

## 3. Quantitative Synthetic Experiment Results (`VERIFIED`)

**Experimental Protocol** ([`tests/test_future_dependency.py`](file:///e:/Predict-seizure/tests/test_future_dependency.py), [`artifacts/phase01/lookahead_synthetic_audit.json`](file:///e:/Predict-seizure/artifacts/phase01/lookahead_synthetic_audit.json)):
- Two `60 s` (`15,360` samples), `4`-channel, `256 Hz` synthetic EEG recordings (`sig_a`, `sig_b`, `seed = 42`, realistic `2.5 / 10 / 22 Hz` oscillations + `12 µV` Gaussian background).
- `sig_a[:, :7680] == sig_b[:, :7680]` (bit-for-bit identical for $t < 30.0\text{ s}$).
- `sig_b[:, 7680:]` adds a `400 µV` DC step + `200 µV` `25 Hz` burst strictly at $t \ge 30.0\text{ s}$ (simulating abrupt ictal onset right after `window_end = 30.0 s` of window `[20.0 s, 30.0 s)`).

| Case & Tested Operator | Perturbation Region | Measurement Region | `max_abs_diff` | Leakage Radius (`samples` / `s`) | Future Leakage? |
|---|---|---|---:|---:|---|
| **Case 1a:** `MNE raw.filter(0.5, 70.0)` (full recording, `1,691` taps) | $t \ge 30.0\text{ s}$ | $t < 30.0\text{ s}$ | **`237.9684 µV`** | **`845` (`3.3008 s`)** | **YES (`LK-03`)** |
| **Case 1b:** `MNE raw.notch_filter([50, 60])` (full recording) | $t \ge 30.0\text{ s}$ | $t < 30.0\text{ s}$ | **`3.2170 µV`** | **`845` (`3.3008 s`)** | **YES (`LK-03`)** |
| **Case 1c:** `v17 load_edf` cascade (`bp + notch [50, 60]`) | $t \ge 30.0\text{ s}$ | $t < 30.0\text{ s}$ | **`235.5897 µV`** | **`1,690` (`6.6016 s`)** | **YES (`LK-03`)** |
| **Case 1d:** Full `v17` chain (`load_edf` $\to$ `[20,30s)` $\to$ 5-band $\to$ Z-score $\to$ decimate) | $t \ge 30.0\text{ s}$ | Window `[20s, 30s)` | **`46.6703 µV`** (`7.4696` Z-score; **`6.3068`** model input) | Contam. all 5 bands (`delta` 19.23, `theta` 3.69, `alpha` 4.04, `beta` 34.62, `gamma` 46.67 µV) | **YES (`LK-03`)** |
| **Case 1e:** Full-recording `sosfiltfilt` (order=4 $\to$ 8) `delta / theta / alpha / beta / gamma` | $t \ge 30.0\text{ s}$ | $t < 30.0\text{ s}$ | `184.57 / 86.67 / 65.17 / 163.18 / 99.35 µV` | **`30.00 / 9.40 / 6.56 / 2.40 / 0.92 s`** (`7680..236` samp) | **YES (`LK-03`)** |
| **Case 2a:** Window-local `sosfiltfilt` + Z-score + `decimate(zero_phase=True)` strictly on `[20s, 30s)` | $t \ge 30.0\text{ s}$ | Window `[20s, 30s)` | **`0.000000000000`** | **`0` (`0.0000 s`)** | **NO (external)** |
| **Case 2b:** Within-window `sosfiltfilt` (`delta / theta / alpha / beta / gamma`) | $t \in [29s, 30s)$ | $t \in [20s, 29s)$ | `229.11 / 106.47 / 76.56 / 123.31 / 129.05 µV` | `9.00 / 9.00 / 6.61 / 2.40 / 0.92 s` | **YES (internal)** |
| **Case 2c:** Within-window `decimate(q=2, ftype='fir', zero_phase=True)` (`41` taps) | $t \in [29s, 30s)$ | $t \in [20s, 29s)$ | **`33.5882 µV`** | `9` dec. samp (`0.0703 s`) | **YES (internal)** |
| **Case 3a:** Branch B causal `sosfilt(..., zi=...)` (`BP 0.5–70 + Notch 60 Hz`) | $t \ge 30.0\text{ s}$ | $t < 30.0\text{ s}$ | **`0.000000000000 µV`** | **`0` (`0.0000 s`)** | **NO (exact `0.0`)** |
| **Case 3b:** Branch B causal 5-band `sosfilt(..., zi=...)` (`delta..gamma`) | $t \ge 30.0\text{ s}$ | $t < 30.0\text{ s}$ | **`0.000000000000 µV`** | **`0` (`0.0000 s`)** | **NO (exact `0.0`)** |
| **Case 3c:** Branch B causal `decimate(q=2, ftype='fir', zero_phase=False)` | $t \ge 30.0\text{ s}$ | $t < 30.0\text{ s}$ | **`0.000000000000 µV`** | **`0` (`0.0000 s`)** | **NO (exact `0.0`)** |
| **Case 3d:** Chunked 1 s (`256`-sample) streaming vs. continuous full-stream `sosfilt` | — | Full `60 s` stream | **`0.000000000000 µV`** | Bit-identical streaming | **PASS** |

---

## 4. Branch B Causal Real-Time 256 Hz Engineering Specification

Every Branch B implementation (Phase 05) MUST satisfy the following mandatory requirements:

### 4.1 Causal Front-End DSP & Gap-Aware State Management
1. **No Offline Global Filters:** `mne.io.Raw.filter`, `raw.notch_filter`, `scipy.signal.filtfilt`, `sosfiltfilt`, `raw.resample`, and `decimate(..., zero_phase=True)` are **strictly prohibited** in Branch B code paths (enforced by AST CI check `eeg_ai_audit.py --audit-code src`).
2. **Stateful IIR SOS Chain (`256 Hz` Native):**
   - **Broadband Bandpass:** 4th-order Butterworth (or Bessel for minimal phase distortion) SOS `butter(4, [0.5/128, 70.0/128], btype="bandpass", output="sos")` executed via `sosfilt(sos, chunk, zi=state_bp)`.
   - **Dataset-Specific Mains Notch:** 2nd-order IIR notch `iirnotch(60.0, Q=30.0, fs=256.0)` converted via `tf2sos` (`60 Hz` for US/CHB-MIT; `50 Hz` configurable for European/Asian cohorts), executed via `sosfilt(sos_n, chunk, zi=state_n)`.
   - **Multi-Band Filterbank (if multi-band features used):** 4th-order Butterworth SOS per canonical band ($\delta, \theta, \alpha, \beta, \gamma$) via stateful `sosfilt(..., zi=state_band[b])`.
   - **Native `256 Hz` Priority:** Prefer native `256 Hz` input directly into causal dilated `TCN` / `Conv1D` stems (avoiding `decimate` group delay and `> 64 Hz` high-gamma aliasing); if `128 Hz` downsampling is ablated, it MUST use `zero_phase=False` causal anti-alias filtering and report its exact group-delay penalty (`~20` samples $= 78.1\text{ ms}$ for 41-tap FIR).
3. **Explicit State Reset & Warm-Up Masking at Recording Gaps:**
   - Maintain per-channel `zi` filter states across continuous samples/chunks (`chunk_size` e.g. `256` samples = `1 s`).
   - Whenever wall-clock timestamp gap $\Delta t > 1.5 \times \text{step\_s}$ (e.g. `> 7.5 s`, such as the `243 s` gap before `chb01_21.edf`, or any dropped-packet / EDF boundary with gap), **reset** all `zi` states via `sosfilt_zi(sos) * x_first`, clear the `10 s` ring buffer, reset the alarm voter (`state = 0`, `suppress_until = -inf`), and enforce a **cold-start filter settling period** (`>= 10 s` = 1 full window before emitting the first scored prediction).

### 4.2 Causal Normalization & Circadian Baseline Preservation (`LK-05`)
- **Per-Window Normalization Caveat:** Per-window Z-scoring (`(w - mean) / std`) on the already-collected `[t - 10s, t)` ring buffer is causally legal (`0.0` future dependency), **but** erases slow vigilance/circadian power drift (`LK-05`).
- **Branch B Requirement:** Alongside waveform scaling (or causal exponentially weighted running mean/variance initialized from `train_fit` median/IQR), supply **causally computed log band-power summary features** ($\log(1 + P_{c,b}(t))$) normalized strictly against `train_fit` patient baseline statistics (frozen at training time, zero future stats) so nocturnal sleep/arousal shifts remain visible to the model.
- **Causal Entropy / Spectral Features:** `SE`, `SPE`, `PE`, and Welch PSD computed strictly on the past `10 s` ring buffer `[t - 10s, t)` are causally valid, provided their Median/IQR normalizers were fitted exclusively on `train_fit` and their wall-clock computation fits inside the `< 50 ms` per-hop latency budget (note: `antropy.sample_entropy` on 22 channels $\times$ 2,560 samples must be benchmarked in Phase 05 and replaced with fast vectorized C/Numba/FFT spectral features if it exceeds the latency budget).

### 4.3 Causal Neural Architectures
- **Permitted Temporal Encoders:**
  - **Causal Dilated TCN:** Strictly left-padded `Conv1D` (`padding="causal"` in Keras / explicit left-only `(kernel_size - 1) * dilation` zero-padding in PyTorch) — zero right padding!
  - **Unidirectional `GRU` / `LSTM`:** Forward-only recurrent state (`bidirectional=False`); optionally stateful across consecutive hops with explicit reset on timestamp gaps.
  - **Causal-Masked Temporal Transformer:** Strict upper-triangular causal attention mask (`attn_mask[i, j] = -inf` for $j > i$).
- **Prohibited Layers:** `Bidirectional(...)`, centered `padding="same"` convolutions applied across sequential step boundaries, or non-causal global pooling over future steps.

### 4.4 Causal Post-Processing & Clinical Alarm State Machine (`LK-07`)
1. **Decoupled Thresholds:** Separate window-level calibrated score threshold $\theta_{\text{score}}$ (fitted on `calib` with positive-slope monotonicity and autocorrelation-adjusted $n_{\text{eff}}$ / episode-FAR control) from Firing Power hysteresis fractions $\tau_{\text{on}} \in (0, 1]$ and $\tau_{\text{off}} \in (0, \tau_{\text{on}})$ (e.g., $\tau_{\text{on}} = 0.60, \tau_{\text{off}} = 0.30$ over `fp_window_s = 60 s`).
2. **Warm-Up Guard:** Do not activate alarms until at least `fp_steps` (`12`) contiguous windows have accumulated since stream start or gap reset (fixes `v17` single-window spike `fp[0] = 1.0`).
3. **Wall-Clock Refractory Suppression & Duration Cap:** Track `suppress_until_s` in continuous wall-clock seconds (not raw array indices) and evaluate clinical `TP` strictly by **alarm episode onset** falling in `[onset - SOP, onset - SPH]` (`SPH = 60 s`, `SOP = 1800 s`).

### 4.5 Real-Time Compute & Mandatory Verification Gates
- **Throughput Target:** Process `22 ch * 256 Hz = 5,632 samples/s` continuously with total per-hop (`step_s = 5 s`) end-to-end latency (causal DSP + feature extraction + model forward pass + calibration + voter update) **`< 50 ms`** on GPU and **`< 250 ms`** on standard laptop CPU (`<= 5%` duty cycle).
- **Mandatory Automated Phase 05 CI Gates:**
  1. **End-to-End Future-Perturbation Test:** Identical raw `256 Hz` signals for $t < t_0$, perturbed to `±1000 µV` for $t \ge t_0$ $\implies$ end-to-end Branch B probability output and binary alarm satisfy **`max_abs_diff == 0.0`** for all decisions at $t \le t_0$.
  2. **Chunked vs. Full-Stream Equivalence Test:** Streaming `256`-sample (`1 s`) chunks yields **`max_abs_diff < 1e-6`** (float32) / **`0.0`** (float64) against full-stream causal inference.
  3. **Gap-Reset Isolation Test:** Injecting an artificial `> 7.5 s` timestamp gap guarantees zero Firing Power or filter-state leakage from pre-gap spikes into post-gap predictions.
  4. **Static AST Gate:** `eeg_ai_audit.py --audit-code src/branch_b` reports **`0` `ERROR` findings**.
