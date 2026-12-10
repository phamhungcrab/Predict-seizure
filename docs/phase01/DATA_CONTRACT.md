# Shared Data Contract (`DATA_CONTRACT_VERSION = 1.0.0`)

**Status:** Implemented, Unit-Tested (`src/data/schema.py`), and Reconciled for Phase 02 (`D1–D7` & Section 5)  
**Scope:** Reusable across **Branch A (Offline Research, incl. `OFFLINE_NON_CAUSAL_REFERENCE` parity)** and **Branch B (Zero-Lookahead Real-Time 256 Hz Research)**, all CHB-MIT patients (with `chb01` as primary benchmark), under **PyTorch** as the single primary deep-learning framework (`D2`; TensorFlow/Keras axis definitions are retained solely for legacy `pipeline_3e_v17` parity/comparison tests).

---

## 1. Design Principles & Non-Negotiable Invariants

1. **Patient- and Montage-Agnostic Core:** No library module in `src/data/` hardcodes `chb01`, `22`/`23` channels, `42` files, or `7` seizures. Every routine accepts explicit `patient_id`, `ChannelMappingSpec`, and protocol configuration parameters so `chb02`, `chb03`, or external scalp/iEEG cohorts run via config alone.
2. **Deterministic Identity Assignment:**
   - `record_id`: `<patient_id>_rec_<NNN>` assigned deterministically from official `RECORDS` order (fallback: summary file order, then natural numeric EDF stem order). Never derived from runtime success/failure order.
   - `segment_id`: `<patient_id>_seg_<NNN>` groups chronologically adjacent recordings whose inter-file gap satisfies `0 <= gap_from_previous_s <= gap_tolerance_s` (no overlap). Windows NEVER span across EDF boundaries or recording gaps.
   - `event_id`: `<patient_id>_evt_<NN>` assigned in strict chronological order of `patient_onset_s`.
   - `window_id`: `<record_id>_win_<NNNNNN>` keyed to the deterministic within-record window index.
3. **Strict Separation of Model Inputs vs Target/Oracle Metadata:**
   - Model input payloads MUST only contain signal/feature tensors and inference-time acquisition metadata (`MODEL_INPUT_FIELDS`: `broadband`, `multiband`, `temporal`, `entropy`, `spectrogram`, `vit_patches`, `channel_mask`, `sampling_rate`, `window_duration_s`, `baseline_band_power`).
   - Target and oracle fields (`TARGET_AND_ORACLE_FIELDS`: `label`, `label_class`, `tts`, `event_id`, `seizure_onset_s`, `seizure_offset_s`, `sop_s`, `sph_s`, `split_role`, `fold_id`, `adaptive_sop_s`, etc.) MUST NEVER appear inside model input dictionaries. Enforcement is provided by `validate_no_target_leakage_in_inputs()` and `validate_window_input_payload()`.
4. **Explicit Sentinel Conventions:**
   - `event_id`: `None` in Python, `null` in JSON, `""` (empty string) in CSV whenever no seizure event applies (e.g., interictal windows outside any preictal/SPH/ictal/postictal span).
   - `tts` (Time-To-Seizure in seconds, `onset - window_end`): `math.nan` in Python, `null` in JSON, `""` (empty string) in CSV whenever no future seizure exists under the active protocol (`A0` file-local or `A1` patient-timeline). Non-finite infinities (`+inf`, `-inf`) are forbidden.
   - `label`: `-1.0` (`LABEL_EXCLUDED_VALUE`) for `ictal`, `postictal`, and `excluded` windows; `0.0` for `interictal`; continuous urgency in `(0.0, 1.0]` for `preictal` and `sph`.

---

## 2. Dual-Branch & Multi-Framework Tensor Representations

All representations live in `default_representation_catalog()` (`src/data/schema.py`) and carry explicit `branch_mode`, `causal_guaranteed`, `sampling_rate_hz`, `downsample_factor`, and axis mappings for NumPy/canonical storage, TensorFlow/Keras, and PyTorch.

| `representation_id` | Kind | Branch | `fs` (Hz) | `ds` | Effective `fs` (Hz) | Canonical Axes | TensorFlow/Keras Axes | PyTorch Axes | Causal? |
|---|---|---|---:|---:|---:|---|---|---|---|
| `broadband_256hz_offline_v1` | `broadband_eeg` | Branch A | 256 | 1 | 256 | `[B, C, T]` | `[B, T, C]` | `[B, C, T]` | No |
| `broadband_256hz_causal_v1` | `broadband_eeg` | Branch B | 256 | 1 | 256 | `[B, C, T]` | `[B, T, C]` | `[B, C, T]` | **Yes** |
| `multiband_128hz_offline_v1` | `multiband_eeg` | Branch A | 256 | 2 | 128 | `[B, F, C, T]` | `[B, T, F*C]` | `[B, F, C, T]` | No |
| `multiband_256hz_causal_v1` | `multiband_eeg` | Branch B | 256 | 1 | 256 | `[B, F, C, T]` | `[B, T, F*C]` | `[B, F, C, T]` | **Yes** |
| `entropy_3xC_v1` | `entropy_features` | Branch A / B | 256 | 1 | 256 | `[B, 3*C]` | `[B, 3*C]` | `[B, 3*C]` | **Yes** (within-window) |
| `spectrogram_2d_vit_adapter_v1` | `spectrogram_2d` | Branch A (ViT) | 256 | 1 | 256 | `[B, C, Freq, Time]` | `[B, Freq, Time, C]` | `[B, C, Freq, Time]` | No (causal STFT option in Phase 05) |

**Adapter & Branch Provenance Rules (Reconciled for Phase 02 Section 5 & D2):**
- **Single Primary Framework (`D2`):** Canonical on-disk `.npy` memory-mapped storage keeps channel-first `[C, T]` / `[B, C, T]` (or `[F, C, T]` / `[B, F, C, T]`) in `float32`, matching **PyTorch** natively with zero-copy `torch.from_numpy(...)`. TensorFlow/Keras time-major axis specifications (`[B, T, C]`, `[B, T, F*C]`) are retained only for legacy `pipeline_3e_v17` numerical parity tests.
- **4-Layer Storage & Branch Provenance Tagging:**
  - **Layer 1 (`SHARED_RAW_UNFILTERED`):** Canonical channel-ordered (`C=22` on `chb01`), Volts$\to\mu\text{V}$ (`* 1e6`), unfiltered `256 Hz` `float32` per-record continuous shards — **branch-neutral, shared by Branch A and Branch B**.
  - **Layer 2–4 Branch A Reference (`OFFLINE_NON_CAUSAL_REFERENCE`):** Preserves verbatim `pipeline_3e_v17` Module 3 preprocessing (full-EDF MNE `0.5–70 Hz` bandpass + `[50, 60] Hz` zero-phase notch, window-level raw `SE`/`SPE`/`PE` on filtered broadband, window-local 5-band `sosfiltfilt`, per-window Z-score, `128 Hz` FIR `resample_poly` `Xds` + `256 Hz` full-rate interface). Explicitly tagged non-causal (`6.6016 s` look-ahead) and NEVER represented as leakage-free clinical real-time.
  - **Branch B Provenance Guard (`CAUSAL_ZERO_LOOKAHEAD` / `SHARED_RAW_UNFILTERED`):** Branch B consumers (Phase 06 look-ahead resolution) MUST accept ONLY `SHARED_RAW_UNFILTERED` or `CAUSAL_ZERO_LOOKAHEAD` artifacts and MUST raise `BranchProvenanceError` if given an `OFFLINE_NON_CAUSAL_REFERENCE` Branch A cache. A causal neural architecture is NOT mandatory in Branch B if prediction runs strictly after full window observation with exact `0.0` dependency beyond decision time, while stateful causal models remain a supported streaming research track.

---

## 3. Core Validated Schemas (`src/data/schema.py`)

### 3.1 `RecordMetadata`
Unifies raw binary EDF header fields (256-byte fixed header + `256 * ns` channel headers), MNE `read_raw_edf(..., preload=False)` verification, `*-summary.txt` metadata, and SHA-256 checksums.
- Key fields: `record_id`, `patient_id`, `filename`, `relative_path`, `byte_size`, `sha256`, `upstream_sha256`, `upstream_sha256_verified`, `edf_start_date`, `edf_start_time`, `edf_start_iso`, `summary_start_time`, `summary_end_time`, `n_records`, `record_duration_s`, `edf_duration_s`, `summary_duration_s`, `duration_mismatch_s`, `sampling_rate_hz`, `n_samples`, `n_raw_channels`, `raw_channel_names`, `n_canonical_channels`, `channel_mapping_id`, `n_seizures`, `has_seizure_file`, `integrity_ok`, `integrity_issues`, `contract_version`.

### 3.2 `SeizureEvent`
Links each annotated seizure to both file-local and patient-timeline coordinates.
- Key fields: `event_id`, `patient_id`, `record_id`, `filename`, `seizure_index_in_file` (1-based), `file_onset_s`, `file_offset_s`, `duration_s`, `patient_onset_s`, `patient_offset_s`, `source`, `contract_version`.

### 3.3 `TimelineRecord`
Places each EDF on the continuous patient clock (`patient_start_s = 0.0` at first chronological recording), tracking midnight rollover (`24:xx:xx` / multi-day spans), true recording gaps, overlaps, and contiguous `segment_id` groupings.
- Key fields: `record_id`, `patient_id`, `filename`, `chronological_index`, `segment_id`, `patient_start_s`, `patient_end_s`, `duration_s`, `gap_from_previous_s`, `overlaps_previous`, `overlap_s`, `timestamp_source`, `sampling_rate_hz`, `n_samples`, `n_seizures`, `seizure_event_ids`, `edf_header_clock_diff_s`, `contract_version`.

### 3.4 `ChannelMappingSpec`
Explicit montage specification enforced by `apply_channel_mapping()` (`src/data/channels.py`).
- Key fields: `channel_mapping_id`, `patient_id`, `montage_scheme`, `canonical_channels`, `expected_sampling_rate_hz`, `unit` (`"uV"`), `volts_to_unit_scale` (`1e6`), `dedup_policy`, `excluded_auxiliary_channels`, `raw_to_canonical_aliases`, `contract_version`.
- Guarantees: deterministic channel ordering, explicit Volts $\to \mu\text{V}$ conversion (`* 1e6`), automatic auxiliary channel exclusion (`ECG`, `VNS`, `EMG`, `EOG`, `-`, `.`), and hard `ChannelMappingError` on missing canonical channels or sampling-rate mismatch.

### 3.5 `WindowIndexRecord`
Every window index row MUST carry all **16 mandatory fields**:

| # | Field | Type | Sentinel / Rule |
|---:|---|---|---|
| 1 | `patient_id` | `str` | Non-empty patient identifier (e.g., `chb01`) |
| 2 | `record_id` | `str` | Canonical record ID (`<patient>_rec_001`) |
| 3 | `segment_id` | `str` | Contiguous timeline segment ID (`<patient>_seg_001`) |
| 4 | `event_id` | `str \| None` | Linked seizure ID for `preictal`/`sph`/`ictal`/`postictal`; `None` (JSON `null`, CSV `""`) for `interictal` |
| 5 | `window_id` | `str` | Deterministic ID `<record_id>_win_<NNNNNN>` |
| 6 | `window_start_sample` | `int` | Inclusive 0-based start sample within EDF |
| 7 | `window_end_sample` | `int` | Exclusive end sample within EDF (`<= n_samples`) |
| 8 | `patient_start_time` | `float` | `record.patient_start_s + window_start_sample / sampling_rate` |
| 9 | `patient_end_time` | `float` | `record.patient_start_s + window_end_sample / sampling_rate` |
| 10 | `sampling_rate` | `float` | Verified EDF sampling rate in Hz (`> 0`) |
| 11 | `channel_mapping_id` | `str` | Exact `ChannelMappingSpec.channel_mapping_id` |
| 12 | `label` | `float` | `-1.0` (`ictal`/`postictal`/`excluded`), `0.0` (`interictal`), `(0, 1]` continuous urgency (`preictal`/`sph`) |
| 13 | `label_class` | `str` | Enum: `interictal`, `preictal`, `sph`, `ictal`, `postictal`, `excluded` |
| 14 | `tts` | `float` | `onset - window_end` in seconds; `math.nan` (JSON `null`, CSV `""`) if no future seizure |
| 15 | `preprocessing_id` | `str` | Versioned preprocessing configuration ID |
| 16 | `feature_schema_version` | `str` | Semantic version of downstream feature tensors (default `"1.0.0"`) |

Supplementary audit columns stored alongside the 16 mandatory fields: `file_start_time`, `file_end_time`, `protocol_id` (`"A0"` or `"A1"`), `is_early_warning_eligible` (`bool`), `contract_version`.

### 3.6 `SplitManifestEntry`, `SplitFoldManifest` & `SplitManifest`
Encodes four-way disjoint folds (`fit_train`, `inner_validation`, `calibration`, `outer_test`) with independent `split_seed` and full dependency-group audit metadata.

---

## 4. Labeling Boundary Semantics (`A0` vs `A1`)

Let a window inside a single EDF span $[t_{\text{start}}, t_{\text{end}}]$ with $t_{\text{end}} = t_{\text{start}} + W$ (in file-local seconds for **`A0`**, or patient-timeline seconds for **`A1`**). Let each seizure event span $[s_{\text{on}}, s_{\text{off}}]$, with outer preictal horizon $H$ (`preictal_horizon_s`, e.g., $1800\text{ s}$), seizure prediction horizon $\text{SPH}$ (`sph_s`, e.g., $60\text{ s}$), effective early-warning window $H - \text{SPH}$, postictal exclusion $P$ (`post_ictal_s`, e.g., $120\text{ s}$), and label smoothing $\epsilon$ (`label_smooth`, e.g., $0.03$).

Precedence order (exact match to `pipeline_3e_v17` Module 3 under `A0`, extended across patient timeline under `A1`):
1. **Ictal Exclusion (`label = -1.0`, `label_class = "ictal"`):** Any seizure with $s_{\text{on}} \le t_{\text{start}} < s_{\text{off}}$ OR $t_{\text{start}} \le s_{\text{on}} < t_{\text{end}}$ (equivalently $t_{\text{start}} < s_{\text{off}}$ and $t_{\text{end}} > s_{\text{on}}$). Covers windows containing onset, wholly inside seizure, or containing offset. **Edge case:** A window ending *exactly* at onset ($t_{\text{end}} = s_{\text{on}}$) does NOT satisfy $s_{\text{on}} < t_{\text{end}}$ and proceeds to Step 3 with $\text{TTS} = 0.0\text{ s}$ (`sph`).
2. **Postictal Exclusion (`label = -1.0`, `label_class = "postictal"`):** Any seizure with $s_{\text{off}} \le t_{\text{start}} < s_{\text{off}} + P$. Takes strict precedence over a subsequent clustered seizure's preictal window.
3. **Nearest Future Seizure:** Among seizures with $s_{\text{on}} \ge t_{\text{end}}$ (within the same EDF for `A0`; anywhere later on the patient timeline for `A1`), choose the earliest $s_{\text{on}}$ and compute $\text{TTS} = s_{\text{on}} - t_{\text{end}} \ge 0$.
   - If $\text{TTS} \le H$:
     $$\text{raw\_score} = 1 - \frac{\text{TTS}}{H}, \qquad \text{label} = \text{raw\_score} \cdot (1 - \epsilon) + 0.5\,\epsilon$$
     - If $0 \le \text{TTS} < \text{SPH}$: `label_class = "sph"`, `is_early_warning_eligible = False`.
     - If $\text{SPH} \le \text{TTS} \le H$: `label_class = "preictal"`, `is_early_warning_eligible = True`.
   - If $\text{TTS} > H$: `label = 0.0`, `label_class = "interictal"`, `event_id = None` (numeric `tts` retained for diagnostics).
4. **No Future Seizure:** `label = 0.0`, `label_class = "interictal"`, `event_id = None`, `tts = math.nan`.

> **Recording-Gap Invariant (Protocol `A1`):** Recording gaps (e.g., `chb01_20` $\to$ `chb01_21` $243\text{ s}$ gap) are preserved truthfully on the patient clock (`patient_start_time`, `patient_end_time`). No signals are concatenated across gaps, and no window ever crosses a file boundary or gap.

---

## 5. Split Disjointness, Dependency Grouping & Settled Decisions (`D1`, `D3`, `D4`, `D5`)

- **Protocol `A1` — Primary Protocol (`D1`, Event-Dependency-Grouped 5-Fold LOSO on `chb01`):** For each seizure event $e$, let $D(e)$ be the set of all records containing seizure $e$ or contributing any `preictal`, `sph`, or `postictal` window linked to $e$. Events whose dependency record sets intersect ($D(e_i) \cap D(e_j) \neq \emptyset$) are merged via Union-Find into one atomic dependency group (merging `{evt_01, evt_02}` via `chb01_03.edf` and `{evt_03, evt_04}` via `chb01_15.edf`, and binding `chb01_17+18` and `chb01_20+21`), covering all 7 `chb01` seizures once across 5 outer-test folds. **Caveat:** File-level and dependency-group disjointness eliminate deterministic cross-file preictal history overlap, but do **NOT** alone guarantee full statistical independence across temporally adjacent recordings or shared sleep/vigilance states.
- **Protocol `A0` — Retained Reference Metadata (`D1`):** File-level 7-fold LOSO metadata is preserved strictly for controlled historical comparison against `pipeline_3e_v17`.
- **SPH & Post-Ictal Contract (`D3`, `D4`):** All `sph` windows (`84` on `chb01`) remain explicitly labeled (`label_class = "sph"`, `is_early_warning_eligible = False`) alongside reference continuous urgency labels so Phase 05 can ablate `exclude` / `plateau` / `countdown` policies without regenerating caches. `post_ictal_s = 120 s` is the primary reference (`300 s` reserved for Phase 05 ablation).
- **Calibration / Thresholding Contract (`D5`):** Adaptive Percentile Thresholding (`APT`) and Learn-Then-Test (`LTT`) remain strictly distinct in Phase 04; naive `n_eff` substitution into Hoeffding–Bentkus does NOT establish finite-sample validity under temporal dependence.
- **Automated Gate (`validate_split_manifest()`):** Verifies zero record overlap, zero window overlap, zero seizure `event_id` overlap, and zero cross-file preictal/SPH/postictal history leakage across all 4 roles (`fit_train`, `inner_validation`, `calibration`, `outer_test`) of every fold.
