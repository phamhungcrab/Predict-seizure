# SOURCE_AUDIT.md — Forensic Source, Git History & DOCX Audit (`pipeline_3e_v17`)

> **Task:** P01.01 (Sections 2 & 20)  
> **Audited Target:** [`pipeline_3e_v17`](file:///e:/Predict-seizure/pipeline_3e_v17) (1,390 lines, read-only baseline)  
> **Git Snapshot:** `main` @ `1e3c27402289c643f4187f157d0fb9008b82e9b1` | `pipeline_3e_v17` blob SHA `2f12a62c40518fa9da7c7af423e68a71f1c0493a`  
> **Verification Environment:** Python `3.12.6`, NumPy `2.5.5`, SciPy `1.18.1`, MNE `1.13.2`, h5py `3.14.0`, scikit-learn `1.9.1`, TensorFlow `2.21.0`

---

## 1. Repository Snapshot, Git History & 4-Way Reconciliation

### 1.1 Git Commit Lineage (`v4` $\to$ `v5` $\to$ `v16` $\to$ `v17`)

| Commit | Date | Author | Summary & Verified Behavioral Change |
|---|---|---|---|
| `5917bdb` | 2026-08-13 | PND1605 | Renamed to `pipeline_3e_v4 (Platt scaling + adaptive percentile)`. |
| `509824a` | 2026-08-13 | PND1605 | Last update to root [`README.md`](file:///e:/Predict-seizure/README.md) — frozen at **`3E v4`**. |
| `6d87fff` | 2026-08-14 | PND1605 | Fixed entropy alias bug (`SE = SPE = PE = np.zeros(...)` shared reference). |
| `b43f053` | 2026-08-15 | PND1605 | Added HDF5 column `"t"`, `DualThresholdVoter._segment_ids(t)` for temporal gaps (`> step_s * 1.5`), and `_find_event_runs()` to split adjacent preictal runs via `tts` cadence. |
| `0db4f76` | 2026-08-15 | PND1605 | Added round-robin pure interictal files (`pure_test_groups`) to LOSO test folds for more stable FAR measurement. |
| `b8bcf85` | 2026-08-15 | PND1605 | Renamed `v4` $\to$ `pipeline_3e_v5` (1,754 lines, 37 defs/classes). |
| `0df044d` | 2026-09-07 | PND1605 | Major upgrade `v5` $\to$ `pipeline_3e_v16` (2,542 lines, 41 defs/classes): added `ensure_xds_cache`, `group_split_train_val` (replacing window-level random `train_test_split`), `hb_pvalue`, `select_threshold_ltt`, `pure_calib_groups`, Platt guardrails (`platt_min_class_n`, `platt_min_calibrated_range`), single-thread TF determinism (`_SINGLE_THREAD_DETERMINISM = True`), and `EEG_HDF5_DIR`/`EEG_OUTPUT_DIR` env vars. |
| `31561f0` | 2026-09-27 | PND1605 | Saved per-fold raw and calibrated scores to `fold{fi}_score_diag.npz`. |
| `54342dd` | 2026-09-28 | PND1605 | Renamed `pipeline_3e_v16` $\to$ `pipeline_3e_v17` (0 diff). |
| `61eb583` | 2026-10-21 | PND1605 | Rewrote/condensed `pipeline_3e_v17` from **2,542 $\to$ 1,390 lines** (`+262 / -1,414`). **Not purely cosmetic:** AST diff (`54342dd` vs `61eb583`) verifies that `61eb583` also **deleted** `auc_pr_std`, `warn_time_mean_s`, `fold_details`, `sph_s`, `research_mode`, `evaluation`, and `default=str` from `summary_{patient}.json` (`L1319-1335`), removed unused import `ReduceLROnPlateau`, removed diagnostic `m_val = metrics_grouped(...)` calls inside `select_threshold` (leaving unused parameters), and removed plot target lines/legends. |
| `1e3c274` | 2026-12-08 | phamhungcrab | Added `.gitignore` for local workspace files (`pipeline_3e_v17` identical to `61eb583`). |

### 1.2 Four-Way Comparison: Current `v17` vs. Upstream `v16` vs. `README.md` vs. DOCX

| Dimension | Current `pipeline_3e_v17` (`61eb583`) | Upstream `v16` (`54342dd`) | Root [`README.md`](file:///e:/Predict-seizure/README.md) (`509824a`) | [`EEG_seizure_prediction_tai_lieu_trao_đổi.docx`](file:///e:/Predict-seizure/EEG_seizure_prediction_tai_lieu_trao_%C4%91%E1%BB%95i.docx) |
|---|---|---|---|---|
| **Version described** | `pipeline_3e_v17` (1,390 lines) | `pipeline_3e_v16` renamed `v17` (2,542 lines) | **`3E v4`** (stale by 13 versions) | Post-`v16/v17` research summary (`LTT`, logit-space Platt, file-grouped `inner_val`) |
| **EDF Scope (`chb01`)** | Code globs all `*.edf` under `dataset_path` | Same | Says download full `chb01` | **Forensically proven `29-EDF` subset (`chb01_01..chb01_30`, `24.4083 h` interictal)** — see Section 1.3 |
| **Model Parameter Count** | **`71,937`** (`n_ch=22`, `71,745` trainable + `192` BN) / `73,249` (`n_ch=23`) [`DERIVED`] | Identical model; stale docstring claims `~200K` | Claims **`~200K`** (contradicts code) | Claims **`~72K`** (`~72,000 tham số`) — **matches exact `71,937` for 22 channels!** |
| **Inner Validation Split** | `group_split_train_val` (file-level, `L1072-1120`) | Same | Not documented (describes `v4` where `val` = seizure file `i+1`) | Describes fixing window-level split to file-level `inner_val` |
| **Calibration (Platt)** | Logit-space `LogisticRegression` on `calib_idx` with `min_class_n=30`, `min_range=0.05` (`L910-936`) | Same | Raw-score Platt formula `sigmoid(A*score + B)` (`L130`) | Logit-space Platt scaling |
| **Default Thresholding** | `threshold_mode = "learn_then_test"` (`alpha=0.03`, `delta=0.10`, `L143-145`) | Same | `threshold_mode = "relative"` (`pct_on = 100*(1 - preictal_frac)`, `L140-150`) | Learn-Then-Test (`hb_pvalue` + FST) |
| **HDF5 `Xds` Cache** | `ensure_xds_cache` (`L568-604`) | Same | Not mentioned | Not mentioned |
| **Diagnostic Artifacts** | `fold{fi}_score_diag.npz` (`L1219-1227`), truncated `summary_{patient}.json` (missing `fold_details`, `auc_pr_std`, `warn_time_mean_s`) | Full `summary_{patient}.json` incl. `fold_details`, `auc_pr_std`, `warn_time_mean_s` | Lists `v4` JSON fields (incl. `fold_details`, `research_mode`) and omits `.npz` | Reports `AUC-PR 0.272 ± 0.146` (proves DOCX numbers came from pre-`61eb583` `v16` output that still recorded `auc_pr_std` & `fold_details`!) |
| **Adaptive SOP** | `adaptive_sop = True`, **100% fallback to `1800 s` on all 7 `chb01` seizures** due to `L310` bug (`VERIFIED`) | Same bug | Describes Adaptive SOP as active | Describes Adaptive SOP in Appendix A; FAR math confirms `1800 s` fallback |

### 1.3 Forensic Proof of the DOCX 29-EDF Subset (`VERIFIED` + `DERIVED`)

DOCX Table 4.1 & 4.2 report 7-fold LOSO-CV results on `chb01` with test `file_id`s `[2, 3, 14, 15, 17, 20, 25]` (`chb01_03, 04, 15, 16, 18, 21, 26`) and per-fold FARs `[0.239, 0.000, 0.288, 0.273, 0.867, 1.328, 0.000] /h`, overall `0.410 /h`. Replaying `pipeline_3e_v17`'s exact window formula (`starts = arange(0, dur - 10 + 1, 5)`, `inter_h = n_inter * 5 / 3600`) and exact round-robin `generate_loso_folds` (`L1037-1040`) against official `chb01-summary.txt` durations proves:

| Fold | Test Seizure File (`fid`) | DOCX FAR (`/h`) | `n_total = 29` (`chb01_01..30`) `inter_h` | Exact Integer FA (`29` EDFs) | Recomputed FAR (`29` EDFs) | `n_total = 42` (`chb01_01..46`) `inter_h` | Match `42` EDFs? |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `chb01_03.edf` (`2`) | `0.239` | `4.1847 h` (`pure=[0,9,19,28]`) | `1` | **`0.2390`** | `5.1833 h` | No (`1/5.183=0.193`) |
| 2 | `chb01_04.edf` (`3`) | `0.000` | `3.5458 h` (`pure=[1,10,21]`) | `0` | **`0.0000`** | `5.5431 h` | Trivial (`0`) |
| 3 | `chb01_15.edf` (`14`) | `0.288` | `3.4681 h` (`pure=[4,11,22]`) | `1` | **`0.2883`** | `5.4653 h` | No (`1/5.465=0.183`) |
| 4 | `chb01_16.edf` (`15`) | `0.273` | `3.6639 h` (`pure=[5,12,23]`) | `1` | **`0.2729`** | `5.6611 h` | No (`1/5.661=0.177`) |
| 5 | `chb01_18.edf` (`17`) | `0.867` | `3.4583 h` (`pure=[6,13,24]`) | `3` | **`0.8675`** | `5.4556 h` | No (`5/5.456=0.916`) |
| 6 | `chb01_21.edf` (`20`) | `1.328` | `3.0111 h` (`pure=[7,16,26]`) | `4` | **`1.3284`** | `5.0083 h` | No (`7/5.008=1.398`) |
| 7 | `chb01_26.edf` (`25`) | `0.000` | `3.0764 h` (`pure=[8,18,27]`) | `0` | **`0.0000`** | `5.0736 h` | Trivial (`0`) |
| **Total** | **7 seizures** | **`0.410`** | **`24.4083 h`** | **`10 FA`** | **`0.4097` $\to$ `0.410`** | **`37.3903 h`** | **No (`10/37.39=0.267`)** |

**Conclusion (`VERIFIED`):** Every single one of the 7 per-fold FARs AND the aggregate `0.410 /h` matches `n_total = 29` (`chb01_01.edf` through `chb01_30.edf`, skipping absent `chb01_28.edf`) with `SOP = 1800 s` to **three decimal places**, and fails on all 5 non-zero folds under 42 EDFs. Furthermore, Fold 1 (`chb01_03`, `onset = 2996 s`) ONLY matches `0.239` when `SOP = 1800 s`, independently confirming the `L310` Adaptive SOP fallback bug.

---

## 2. Module-by-Module Forensic Audit (`pipeline_3e_v17`)

### Module 1 — Environment & Determinism (`L1–L72`)
- **`PYTHONHASHSEED` set after interpreter startup (`L9`):** `os.environ["PYTHONHASHSEED"] = "0"` executes inside the running script *after* CPython has already initialized hash randomization. It has **no effect** on the parent process (only affects spawned child processes). Must be passed in the launching shell/process environment.
- **Incomplete RNG seeding (`L4, L70–L71`):** Seeds `tf.random.set_seed(42)` and `np.random.seed(42)` (legacy global MT19937), but never imports or seeds Python's `random` module (`random.seed(42)`).
- **Thread-limit contradiction (`L10–L14, L65–L68` vs. `L228–L232, L390–L402`):** Module 1 sets BLAS/OMP/MKL threads to `1` and locks TensorFlow to single-threaded execution (`intra_op=1, inter_op=1`), severely bottlenecking CPU training. Yet `load_edf` calls `n_jobs=-1` (all cores) and `compute_entropy_batch` spawns `ProcessPoolExecutor(max_workers=4)`.
- **No GPU initialization or device awareness (`L57–L72`):** Never calls `tf.config.list_physical_devices("GPU")` or `tf.config.experimental.set_memory_growth(..., True)`. No device logging or GPU-vs-CPU determinism profile.
- **Silent `antropy` failure (`L43–L47`):** If `antropy` is missing, `_ANTROPY = False` is set silently with no warning/exception, causing `_entropy_one` (`L372–L387`) to emit all-zero `SE/SPE/PE` matrices across the entire dataset.
- **Dead import (`L30`):** `from sklearn.model_selection import train_test_split` is never referenced anywhere in `v17`.

### Module 2 — Global Configuration (`L74–L173`)
- **Hardcoded Windows paths (`L81–L82, L152–L159`):** Defaults point to `C:\Users\Admin\Downloads\EEG_Project\{EEG dataset, hdf5_path, output_dir}`.
- **Unconditional `output_dir` overwrite bug (`L84` vs. `L158–L159`):** Field `output_dir: str = "results_rebuild"` (`L84`) is **unconditionally overwritten** in `__post_init__` (`L158–L159`: `self.output_dir = os.environ.get("EEG_OUTPUT_DIR", r"C:\Users\Admin\Downloads\EEG_Project\output_dir")`). Any caller passing `Config(output_dir="my_run")` has their argument silently destroyed!
- **Filesystem side effects on instantiation (`L154, L160`):** `mkdir(parents=True, exist_ok=True)` runs inside `__post_init__()`, creating directories on `C:\Users\Admin\...` merely by constructing `Config()`.
- **Dual mains notch `[50, 60]` (`L93`):** CHB-MIT was recorded in Boston (US, `60 Hz` mains). Notching `50 Hz` unnecessarily attenuates physiological gamma (`30–70 Hz`) and adds filter transient energy. Should be dataset-configurable (`[60]` for CHB-MIT, `[50]` for European/Asian cohorts).
- **Dead `sop_s` property & semantic mismatch (`L99, L102, L162–L164`):** `Config.sop_s` returns `pre_ictal_s - sph_s = 1740 s`, yet `cfg.sop_s` is **never called** anywhere in `v17`. Meanwhile `label_windows` (`L270–L274`) labels windows using `sop = cfg.pre_ictal_s = 1800 s` (i.e. `SOP + SPH`), assigning the highest positive urgency targets (`0.953–0.985`) to the SPH zone (`tts < 60 s`) where alarms are scored as `FN_late`.
- **Dead config fields (`L133–L134`):** `sens_target = 0.80` and `far_target = 0.50` are unused in `v17`.

### Module 3 — Preprocessing, Labeling & Adaptive SOP (`L175–L336`)
- **`parse_summary` (`L178–L194`):** Ignores `File Start Time`, `File End Time`, `Number of Seizures in File`, and `Channels in EDF Files`. Consequently, `v17` has zero awareness of inter-file wall-clock continuity or gaps (`7 s`, `8 s`, `243 s`).
- **`load_all_seizure_maps` (`L197–L206`) & `run_preprocessing` (`L448–L453`):** Uses substring check `cfg.patient not in os.path.basename(root)` — fragile for multi-patient directories (e.g., `chb01` matches `chb01_old` or `chb010`).
- **`load_edf` (`L209–L238`):**
  - **Duplicate channel handling (`L217–L226`):** Drops `T8-P8-1` via `re.sub(r"-\d+$", "", ch)` reducing `23 -> 22` channels, **without** checking whether the dropped duplicate is identical, without enforcing canonical channel order across EDFs, without verifying `n_ch` consistency across files, and without stripping non-EEG channels (e.g., `ECG`, `VNS`, `-`) present in other CHB-MIT patients.
  - **Non-causal full-recording filtering (`L228–L229` — `LK-03`):** `raw.filter(0.5, 70.0)` and `raw.notch_filter([50, 60])` apply MNE's default symmetric zero-phase FIR (`1691` taps each) across the entire 1-hour EDF *before* window slicing. Synthetic verification (`tests/test_future_dependency.py`) proves an exact cascade future look-ahead radius of **`1,690` samples (`6.6016 s`)** past `window_end` (`max_abs_diff = 235.59 µV` on raw signal; `6.31` z-score units on decimated model input).
  - **Global FFT resampling (`L231–L232`):** Non-causal if triggered (inactive on `chb01` since all 42 EDFs are 256 Hz).
  - **Unit scaling (`L234`):** `raw.get_data() * 1e6` accurately converts MNE Volts to `µV` (`NOT_AN_ISSUE`).
- **`make_windows` (`L241–L246`):** Drops trailing `< 5 s` tail; timestamps stored as `float32` relative to file start (`0.0`).
- **`label_windows` (`L249–L276`):**
  - Strictly file-local: ignores seizures in immediately following files, mislabeling `325 s` (`chb01_03`), `61 s` (`chb01_14`), `778 s` (`chb01_15`), `73 s` (`chb01_17`), and **`1,230 s`** (`chb01_20` before `chb01_21`!) of true preictal EEG as `y = 0` (`LK-04`).
  - Assumes `seizure_times` is pre-sorted (`upcoming[0][0]`, `L267`).
  - Asymmetric label smoothing (`L273–L274`): maps `tts == sop` (`raw_score = 0.0`) to `label = 0.015 > 0`, creating a step discontinuity vs `0.0` for `tts > sop` and coupling class membership (`y > 0`) to `label_smooth > 0`.
- **`select_adaptive_sop` (`L279–L335`):**
  - **100% Fallback Bug on `chb01` (`L310` — `VERIFIED_BUG`):** Excludes `(we <= s1 + 120 + 3000) & (we >= s0 - 3000)`, a `>= 6,120 s` window inside single `3,600 s` files! Verified baseline counts across all 7 `chb01` seizure files: **`[0, 0, 0, 0, 0, 12, 0]`**, all `< 30` (`adaptive_sop_min_baseline`) $\Rightarrow$ **7/7 = 100% fallback to `1800 s`**.
  - **Design-level `LK-01` Target Leakage:** Even if `L310` were fixed, `run_preprocessing` (`L501–L503`) invokes `select_adaptive_sop` *before* LOSO splitting on the held-out test file using the test file's own broadband energy and ground-truth onset, leaking test signal statistics into target definition and rendering `AUC-PR` non-comparable across variable `SOP` horizons.

### Module 4 — Feature Extraction & Entropy Normalization (`L338–L436`)
- **`design_band_filters` & `multiband_window` (`L341–L358`):** 4th-order Butterworth SOS bandpass applied via `sosfiltfilt` (effective order 8, zero-phase) strictly within each 10 s window (`Case 2`: `0.0` leakage beyond `window_end`, non-causal inside the 10 s window with edge-padding transients especially in `0.5–4 Hz` delta).
- **`normalize_multiband` (`L361–L365` — `LK-05`):** Per-window, per-band, per-channel Z-scoring `(x - mean) / (std + 1e-6)` completely erases absolute amplitude and slow inter-window circadian/sleep-stage/pre-ictal power shifts.
- **`_entropy_one` & `compute_entropy_batch` (`L368–L410`):**
  - Silent `except Exception: pass` (`L378–L383`) and non-finite zeroing (`L384–L386`) convert errors/NaNs/Infs into `0.0` without logging error rates or separating missing values from valid low entropy.
  - `ProcessPoolExecutor(max_workers=4)` (`L402`) silently swallows multiprocessing failures (`L407`).
- **`_robust_stats` & `apply_entropy_norm_stats` (`L413–L435`):** If a channel is flat/zeroed (`iqr == 0`), dividing by `iqr + 1e-6` amplifies minor perturbations by `10^6`. (Note: `L1147` leaks `inner_val` into `compute_entropy_norm_stats`; detailed in Module 10).

### Module 5 — HDF5 Packaging (`L438–L541`)
- **Massive Uncompressed Storage Footprint (`L473–L480, L592`):** Uncompressed `float32` `X` has shape `(N, 5, 22, 2560)`. For full 42-EDF `chb01` (`~29,120` windows), `X` occupies **`~32.8 GB`** (`30.6 GiB`) + `Xds` `(N, 1280, 110)` occupies **`~16.4 GB`** (`15.3 GiB`) = **`~49.2 GB`** (`45.8 GiB`) for a single patient (~27x larger than the ~1.8 GB raw EDFs!). Prohibitive for Colab local disk and wasteful on local `E:`.
- **Redundant first-EDF load (`L458–L468`):** Fully loads, filters, and discards the first EDF solely to inspect `n_ch`, then reloads and re-filters it in the main loop (`L487`).
- **Missing config/schema provenance & stale cache reuse (`L481, L536–L537, L1365–L1373`):** Only stores `n_channels`, `sfreq`, `patient`, `file_names`, `preprocessing_complete`. Never records `ch_names`, `window_s`, `step_s`, `hp_hz`, `lp_hz`, `notch`, `bands`, `pre_ictal_s`, `adaptive_sop`, or dataset SHA-256. Modifying `Config` and rerunning silently reuses stale HDF5 data (`VERIFIED_BUG`).
- **No per-EDF resume (`L472, L1380–L1385`):** Any crash deletes the entire HDF5 and restarts from file 1.
- **Silent channel-count mismatch risk (`L490–L525`):** Never validates `data.shape[0] == n_ch` or channel name order for subsequent EDFs.

### Module 6 — Decimation, Augmentation, Cache & Data Generator (`L543–L680`)
- **`_transform` (`L546–L549`):** `sp_decimate(x, 2, axis=2, ftype="fir", zero_phase=True)` constructs a 41-tap Hamming FIR (`half_len = 10*q = 20`, `n = 40`, `firwin(41, 0.5, window="hamming")`) and executes a **single-pass** zero-phase polyphase downsampling via `scipy.signal.resample_poly(x, 1, 2, axis=2, window=b)` (shifting output back by `half_len = 20` samples = `78.125 ms`, zero-padded at window edges) inside each window (`Case 2`).
- **`_augment_window` (`L552–L565`):**
  - `op == 2`: `np.roll(x, rng.randint(-10, 10), axis=2)` introduces an artificial circular wrap-around step discontinuity joining `t = 10 s` to `t = 0 s`.
  - `op == 3`: Polarity inversion (`*= -1` on 25% of channels) violates physiological spike dipole polarity.
  - **Modal Desynchronization (`L638–L653`):** Augmentation modifies ONLY temporal `Xt` and **never recomputes `Et` (SE/SPE/PE)**, creating inconsistent temporal vs. entropy inputs (especially under noise, circular roll, and sign-flip which reverses Permutation Entropy ordinal patterns!).
  - **Cache bypass bottleneck (`L638–L644`):** Because augmentation applies to `yb > 0` (~1/3 of every balanced training batch), every preictal window bypasses `Xds`, reads `1.13 MB` from raw `hf["X"]`, and executes Python-loop `sp_decimate` on CPU every epoch.
- **`make_generator` (`L607–L654`):** Drops remainder `< batch_size` (`L621`); re-opens HDF5 every epoch inside `gen()`; issues random single-row chunk reads (`xds_chunk_rows=1`). RNG `np.random.RandomState(seed)` is created outside `gen()` (`L613`) so consecutive `.repeat()` epochs get distinct shuffles deterministically (acceptable if single-threaded, fragile if multi-worker prefetching is added).
- **`load_split_to_memory` (`L657–L679`) + RAM retention (`L1184, L1197–L1198`):** In `run_single_fold`, `Xv_in` (`inner_val`), `Xv` (`calib`), and `Xt` (`test`) are all loaded into RAM simultaneously without `del Xv_in` after `model.fit`. On 42-EDF `chb01`, these three float32 arrays consume **`~7.2 GB`** host RAM simultaneously before TensorFlow graph/activations — extreme OOM risk on 12 GB Colab.

### Module 7 — Neural Architecture & Loss Function (`L682–L724`)
- **`build_model` (`L685–L711`):**
  - Exact tensor trace (`n_ch=22`, `time_ds=1280`, `feat_size=110`, `entropy_size=66`):
    - `t_in (B, 1280, 110)` $\to$ `c1 Conv1D(32, k=7, s=2)` `(B, 640, 32)` $\to$ `c2 Conv1D(64, k=5, s=2)` `(B, 320, 64)` $\to$ `MaxPool1D(4)` `(B, 80, 64)` $\to$ `BiLSTM(32)` `(B, 64)` $\to$ `LN` $\to$ `Dense(32)` `(B, 32)`.
    - `e_in (B, 66)` $\to$ `Dense(64)` $\to$ `Dropout(0.3)` $\to$ `Dense(32)` `(B, 32)`.
    - `Concat(64)` $\to$ `Dense(48)` $\to$ `Dropout(0.25)` $\to$ `Dense(1, sigmoid)` `(B, 1)`.
  - **Exact parameter count (`DERIVED`):** **`71,937`** (`71,745` trainable, `192` BN non-trainable) for `22` channels (`73,249` for `23` channels). Matches DOCX (`~72K`); contradicts README (`~200K`).
  - **cuDNN BiLSTM eligibility (`L695`):** `recurrent_dropout=0.0`, default `tanh`/`sigmoid`, `unroll=False` $\Rightarrow$ cuDNN-eligible on GPU (`dropout=0.1` is input-only). However, `enable_op_determinism()` + `TF_CUDNN_DETERMINISTIC=1` was never tested on GPU in `v17` (DOCX Appendix B confirms CPU-only execution).
  - **Non-causal inside window (`LK-03`):** `Bidirectional(LSTM)` prevents Branch B causal sample-by-sample streaming.
- **`asymmetric_focal_huber_loss` (`L714–L723`) — CRITICAL BROADCASTING BUG (`VERIFIED_BUG`):**
  - `tf.keras.losses.huber(y_true, y_pred, delta=delta)` (`L717`) reduces the last axis (`axis=-1`), returning shape **`(B,)`**, while `focal_w` (`L718`) and `asym_w` (`L720`) preserve shape **`(B, 1)`** (when `y_true` is `(B, 1)`) or **`(B, B)`** (when `y_true` is `(B,)` from `tf.TensorSpec((None,))` at `L1154` vs `y_pred` `(B, 1)` at `L709`!).
  - Therefore `asym_w * focal_w * h` (`L721`) broadcasts `(B, 1) * (B, 1) * (B,)` into a **`(B, B)` outer-product matrix**:
    $$\mathcal{L}_{\text{buggy}} = \frac{1}{B^2}\sum_{i=1}^B\sum_{j=1}^B w_i \cdot h_j = \left(\frac{1}{B}\sum_{i=1}^B w_i\right)\left(\frac{1}{B}\sum_{j=1}^B h_j\right)$$
  - **Executed TensorFlow `2.21.0` Receipt:** On synthetic batch `y_true = [[0],[0],[0.8],[0.9]]`, `y_pred = [[0.1],[0.2],[0.3],[0.4]]`: `h.shape == (4,)`, `focal_w.shape == (4, 1)`, `prod.shape == (4, 4)`! `buggy_loss = 0.038541` vs. true elementwise loss `0.066778` (42.3% magnitude error and complete cross-sample gradient decoupling of FN weights from each sample's Huber loss!). With 1D `y_true (4,)` vs 2D `y_pred (4, 1)`, `y_true - y_pred` itself becomes `(4, 4)` (`loss = 0.089352`).
  - **Fix (Phase 02):** Squeeze/reshape `y_true` and `y_pred` both to `(-1,)` and compute elementwise Huber, focal weight, and asymmetric weight strictly on 1D `(B,)` vectors before `reduce_mean`.

### Module 8 — `DualThresholdVoter` & Firing Power (`L726–L828`)
- **Coupled Dual-Purpose `thr_on` / `thr_off` Scale Defect (`L777, L812, L815` — `VERIFIED_BUG`, `LK-07`):**
  - `_firing_power` (`L777`) thresholds raw/calibrated **scores** via `scores >= thr_on`, producing a Firing Power fraction `fp[i] ∈ [0, 1]` over `fp_steps = 12` windows (`60 s`).
  - `predict` (`L812, L815`) then compares **`fp[i] >= thr_on`** and **`fp[i] < thr_off`** using the **exact same score-space thresholds**!
  - Whenever calibrated `thr_on` is low (e.g., `0.08` under low preictal prevalence), `1/12 = 0.0833 >= 0.08` triggers an alarm on a **single noisy window**, destroying 60 s smoothing. Conversely, if `thr_on = 0.92`, Firing Power demands `12/12` consecutive windows (`1.0 >= 0.92`), crushing sensitivity.
- **Warm-up Spike Bug (`L785–L786, L795–L796` — `VERIFIED_BUG`):** At segment start (`i == seg_start`), denominator `i - s + 1 = 1`, so a single positive window yields `fp[0] = 1.0`, instantly firing an alarm with zero 60 s integration.
- **One-Sided Gap Detector (`L769` — `VERIFIED_BUG`):** `(t[i] - t[i-1]) > self.step_s * 1.5` ignores non-positive jumps (`dt <= 0`) if timestamps ever reset or duplicate.
- **Refractory Timer Logic (`L815–L817` — `DESIGN_IMPROVEMENT`):** `suppression_s = 900 s` is counted in array indices (not wall-clock seconds) and begins only *after* alarm deactivation (`fp < thr_off`), allowing unbounded continuous alarm duration (`state == 1`) with no max-duration cap.

### Module 9 — Clinical Metrics, Platt Calibration & LTT (`L830–L1016`)
- **Episode-Onset Scoring & Discontiguous FA Merging (`L843–L864` — `VERIFIED_BUG`, `LK-07`):**
  1. An alarm starting during interictal (`tts > sop`) and remaining ON across the boundary into preictal (`tts <= sop, >= sph`) is counted as **both** a False Alarm (`L863`) **and** a free True Positive (`L846–L850`) with inflated warning time! Under Maiwald/Kuhlmann clinical rules, `TP` requires alarm **onset** inside `[onset - SOP, onset - SPH]`.
  2. `voter.count_episodes(alarm[inter_mask])` (`L863`) concatenates pre-preictal and post-ictal interictal slices into one contiguous array; if `alarm == 1` at the end of pre-preictal and at the start of post-ictal, two distinct FAs are merged into one!
- **Missing Standard Clinical Metrics (`L866–L907` — `VERIFIED_LIMITATION`):** Does not compute `TIW` (`Time-in-Warning %`), `Snyder (2008)` Poisson chance-predictor $p$-value, or `Clopper-Pearson 95% CI`.
- **Platt Scaling Missing Positive-Slope Guard & Same-Set Reuse (`L910–L936, L1205–L1217` — `VERIFIED_BUG`, `SCIENTIFIC_RISK`):**
  - Never checks `lr.coef_[0, 0] > 0`; if calibration AUC `< 0.5`, Platt fits a negative slope and **inverts** all test predictions!
  - Uses L2-regularized `LogisticRegression(C=1.0)` on binary `y_val > 0`.
  - Both `fit_platt_scaling` (`L1205`) and `select_threshold` (`L1217`) fit on the **same `calib_idx`**, violating out-of-sample independence for LTT.
- **Learn-Then-Test i.i.d. Violation on Autocorrelated Windows (`L939–L973` — `SCIENTIFIC_RISK`, `LK-06`):**
  - `hb_pvalue(r_hat, n, alpha)` treats `n` overlapping 10 s / 5 s windows (~2,800–3,600) as `n` i.i.d. Bernoulli draws. Because 50% window overlap plus physiological state persistence creates high lag-1 autocorrelation ($\rho_1 \approx 0.75\text{--}0.95$), effective sample size $n_{\text{eff}} \ll n$, making Hoeffding-Bentkus p-values exponentially anticonservative.
  - Controls window exceedance rate rather than post-voter episode `FAR/h`.
- **`np.clip` Bound Inversion Edge Case (`L988, L1006` — `VERIFIED_BUG`):** If `rank_on < 0.51` (or `pct_on < 0.51`), `np.clip(..., 0.5, rank_on - 0.01)` passes `a_min > a_max`.
- **Unused Parameters (`L976`):** `val_tts`, `val_fids`, `voter`, `val_t` are unused in `select_threshold`.

### Modules 10–11 — LOSO-CV, Fold Execution, Aggregation & Entry Point (`L1018–L1390`)
- **`LK-02` Entropy Normalization Leakage into `inner_val` (`L1135, L1147` — `VERIFIED_BUG`):**
  - `L1135` splits `tr_idx` into `tr_fit_unbal` and `inner_val`.
  - `L1147` calls `ent_stats = compute_entropy_norm_stats(h5path, tr_idx)` — passing **`tr_idx`** instead of **`tr_fit_unbal`**! Thus `inner_val` leaks into Median/IQR statistics used for `EarlyStopping` (though `calib_idx` and `te_idx` remain excluded).
- **Cross-File Preictal Spillover Contamination in LOSO Folds (`L1027–L1069` — `VERIFIED_BUG`, `LK-04`):**
  - In **all 5 spillover folds** of `chb01` (`Folds 2, 3, 4, 5, 6`), the immediate predecessor EDF containing the held-out test seizure's true preictal tail (`chb01_03` 325 s, `chb01_14` 61 s, `chb01_15` 778 s, `chb01_17` 73 s, `chb01_20` 1,230 s) lands inside **`TRAIN` labeled `y = 0`**!
- **3-Seizure Patient Collapse in `group_split_train_val` (`L1091–L1119` — `VERIFIED_BUG`):**
  - On any patient with 3 seizures (e.g., `chb02` reported in DOCX Section 5.3!), `test_fid` and `val_fid` consume 2 seizure files, leaving only `1` seizure file in `tr_idx`. `L1092` (`if len(files) <= 1: return []`) then assigns **ZERO preictal files to `inner_val`**! `EarlyStopping(monitor="val_loss")` then monitors pure `y = 0` interictal data, driving predictions toward `0` and causing premature early stopping — directly explaining the `chb02` failure observed in DOCX Section 5.3!
- **Static One-Shot Undersampling (`L1143–L1145` — `DESIGN_IMPROVEMENT`):** Permanently discards ~80–90% of interictal `tr_fit` windows before epoch 1 instead of epoch-level resampling or class-weighted full-data training.
- **No Fold-Level Resume (`L1354–L1358` — `VERIFIED_LIMITATION`):** Saves `fold{fi}_best.keras` and `fold{fi}_score_diag.npz`, yet never skips completed folds on restart (critical failure mode on 4 h Colab sessions).
- **Aggregation Regression & Memory Leak (`L1278–L1335` — `VERIFIED_BUG`):** Missing `plt.close(fig)`; strict-JSON-invalid `NaN` serialization when `all_warns` or `auc_roc_list` is empty; `61eb583` deleted `auc_pr_std`, `warn_time_mean_s`, `fold_details`, and `sph_s` from `summary_{patient}.json`.

---

## 3. Master Issue Register (`pipeline_3e_v17`)

Allowed statuses strictly restricted to: `VERIFIED_BUG`, `VERIFIED_LIMITATION`, `SUSPECTED_BUG`, `SCIENTIFIC_RISK`, `PERFORMANCE_BOTTLENECK`, `DESIGN_IMPROVEMENT`, `NOT_AN_ISSUE`, `NEEDS_EXPERIMENT`.

| Issue ID | Module | File/function | Evidence | Impact | Severity | Status | Proposed phase |
|---|---|---|---|---|---|---|---|
| `AUD-01` | M1 | `pipeline_3e_v17:L9` (top-level) | `os.environ["PYTHONHASHSEED"] = "0"` executed after Python startup | No effect on parent process hash determinism; only affects spawned children | Medium | `VERIFIED_BUG` | Phase 02 |
| `AUD-02` | M1 | `pipeline_3e_v17:L4, L70-71` | `random` stdlib never imported/seeded | Potential non-determinism in any library/code using stdlib `random` | Low | `VERIFIED_BUG` | Phase 02 |
| `AUD-03` | M1 | `pipeline_3e_v17:L65-68, L228-232, L390-402` | TF forced to `intra_op=1, inter_op=1`, no GPU memory growth; MNE uses `n_jobs=-1`, entropy uses 4 workers | Severe CPU training slowdown; unconfigured GPU allocation on Colab; inconsistent thread policy | High | `PERFORMANCE_BOTTLENECK` | Phase 02 |
| `AUD-04` | M1/M4 | `pipeline_3e_v17:L43-47, L372-387` | Silent `_ANTROPY = False` fallback and bare `except Exception: pass` zeroing entropy | Silently corrupts entire Entropy branch to all-zeros with no error raised | High | `VERIFIED_BUG` | Phase 02 |
| `AUD-05` | M2 | `pipeline_3e_v17:L81-84, L151-160` | Hardcoded `C:\Users\Admin\...`; `__post_init__` unconditionally overwrites `self.output_dir`; `mkdir` side effect on init | Breaks portability on Linux/Colab; silently ignores caller `Config(output_dir=...)` | High | `VERIFIED_BUG` | Phase 02 |
| `AUD-06` | M2 | `pipeline_3e_v17:L93` (`Config.notch`) | Hardcoded `[50, 60]` on US `60 Hz` CHB-MIT recordings | Unnecessary `50 Hz` spectral notch in physiological gamma band (`30–70 Hz`) | Medium | `SCIENTIFIC_RISK` | Phase 02 |
| `AUD-07` | M2/M3 | `pipeline_3e_v17:L99, L102, L162-164, L270-274` | `Config.sop_s` (`1740 s`) never called; `label_windows` labels SPH `[0, 60s)` with max urgency `0.953–0.985` while `L846` penalizes it as `FN_late` | Conflicting training supervision vs. clinical evaluation; misleading variable name `sop` | Medium | `DESIGN_IMPROVEMENT` | Phase 02 |
| `AUD-08` | M3 | `pipeline_3e_v17:L178-206, L448-453` | `parse_summary` drops wall-clock timestamps; `cfg.patient not in basename(root)` substring match | Blind to recording gaps/cross-file continuity; multi-patient directory collision risk | High | `VERIFIED_BUG` | Phase 02 |
| `AUD-09` | M3 | `pipeline_3e_v17:L217-226, L458-490` | `re.sub(r"-\d+$", "", ch)` drops `T8-P8-1` without equivalence check, order canonicalization, `n_ch` assertion, or non-EEG filtering | Silent channel permutation or crash on multi-patient EDFs (`chb02+`) | High | `VERIFIED_LIMITATION` | Phase 02 |
| `AUD-10` | M3 | `pipeline_3e_v17:L228-229` (`load_edf`) | Full-EDF zero-phase MNE `raw.filter` + `raw.notch_filter` (`1691` taps each); synthetic test proves `1,690`-sample (`6.6016 s`) future look-ahead (`235.59 µV`, `6.31` z-score) | **Critical `LK-03` future leakage**: ictal waveforms bleed backward into pre-onset windows; invalidates real-time deployment | Critical | `VERIFIED_BUG` | Phase 02 (Branch A) / Phase 05 (Branch B) |
| `AUD-11` | M3 | `pipeline_3e_v17:L234` (`load_edf`) | `raw.get_data() * 1e6` converts MNE Volts to `µV` | Correct biomedical unit scaling | Info | `NOT_AN_ISSUE` | N/A |
| `AUD-12` | M3 | `pipeline_3e_v17:L249-276` (`label_windows`) | File-local labeling only; ignores predecessor files; `label_smooth` creates `0.0 -> 0.015` step at `tts == sop`; assumes sorted `seizure_times` | **Critical `LK-04`**: `5/7` `chb01` seizures spill preictal (`61 s`–`1,230 s`) into predecessor EDFs mislabeled `y = 0` | Critical | `VERIFIED_BUG` | Phase 02 |
| `AUD-13` | M3 | `pipeline_3e_v17:L300-335` (`select_adaptive_sop`) | `L310` excludes `[s0-3000, s1+3120]` (`>= 6120 s`) inside `3600 s` files -> baseline `[0,0,0,0,0,12,0]` < 30 -> **7/7 fallback to `1800 s`**; also runs pre-split on test file (`LK-01`) | Adaptive SOP is 100% dead code on `chb01`; if fixed without moving train-only, leaks test-file signal/onset (`LK-01`) and breaks `AUC-PR` comparability | Critical | `VERIFIED_BUG` | Phase 02 |
| `AUD-14` | M4 | `pipeline_3e_v17:L361-365` (`normalize_multiband`) | Per-window Z-scoring (`axis=3`) discards mean/std per 10 s window | **`LK-05`**: erases slow circadian, sleep-stage, and pre-ictal broadband power drift | High | `SCIENTIFIC_RISK` | Phase 03 |
| `AUD-15` | M4 | `pipeline_3e_v17:L413-435` (`apply_entropy_norm_stats`) | `(E - med) / (iqr + 1e-6)` without zero-IQR clamping/masking | Dead/constant channel causes `10^6` feature explosion | Medium | `VERIFIED_BUG` | Phase 02 |
| `AUD-16` | M5 | `pipeline_3e_v17:L472-537, L592` | Uncompressed `float32` `X` (`32.8 GB`) + `Xds` (`16.4 GB`) = **`49.2 GB`** for 42-EDF `chb01`; redundant first-EDF load; no per-EDF resume | Exhausts Colab disk/RAM and consumes ~25% of 200 GB `E:` for one patient | Critical | `PERFORMANCE_BOTTLENECK` | Phase 02 |
| `AUD-17` | M5/M11 | `pipeline_3e_v17:L481, L536-537, L1365-1373` | `_hdf5_is_complete` checks only boolean flag; no config/dataset hash stored in HDF5 attrs | Silently reuses stale HDF5 after changing DSP/labeling parameters | High | `VERIFIED_BUG` | Phase 02 |
| `AUD-18` | M6 | `pipeline_3e_v17:L552-565, L630-653` | `np.roll` circular wrap-around; sign flip violates dipole/PE; `Et` never recomputed on augmented `Xt`; preictal bypasses `Xds` cache | Modality mismatch (`Xt` vs `Et`), artificial step artifacts, CPU I/O stall on 1/3 of every batch | High | `DESIGN_IMPROVEMENT` | Phase 02–03 |
| `AUD-19` | M6/M10 | `pipeline_3e_v17:L657-679, L1184, L1197-1198` | Loads `inner_val`, `calib`, and `test` `Xds` arrays simultaneously (`~7.2 GB` on 42 EDFs) without freeing `Xv_in` | High OOM crash risk on 12 GB Colab runtime | High | `PERFORMANCE_BOTTLENECK` | Phase 02 |
| `AUD-20` | M7 | `pipeline_3e_v17:L714-723` (`asymmetric_focal_huber_loss`) | `tf.keras.losses.huber` returns `(B,)` while `focal_w`/`asym_w` are `(B, 1)` (or `(B, B)` with 1D `y_true`), broadcasting `asym_w * focal_w * h` to **`(B, B)`** (verified in TF `2.21.0`: `0.0385` vs `0.0668`) | **Critical math bug:** decouples per-sample focal/FN penalty from each sample's own Huber loss, corrupting gradients | Critical | `VERIFIED_BUG` | Phase 02 |
| `AUD-21` | M7 | `pipeline_3e_v17:L685-711` (`build_model`) | Exact `71,937` params (`22` ch) vs README `~200K`; `Bidirectional(LSTM)` is non-causal inside window; GPU determinism untested | Unsuitable for Branch B streaming; single architecture limits capacity/inductive bias comparison | Medium | `VERIFIED_LIMITATION` | Phase 03 / Phase 05 |
| `AUD-22` | M8 | `pipeline_3e_v17:L756-820` (`DualThresholdVoter`) | Reuses score-space `thr_on`/`thr_off` as Firing Power fraction thresholds; warm-up division by `1` at `i=0`; one-sided `dt > 7.5` gap check; index-based refractory only post-deactivation | **Critical `LK-07`**: low `thr_on` collapses 60 s smoothing to 1-window OR-gate; high `thr_on` requires 12/12 windows; instant boundary false alarms | Critical | `VERIFIED_BUG` | Phase 02 / Phase 04 |
| `AUD-23` | M9 | `pipeline_3e_v17:L833-877` (`metrics_one_file`) | Interictal-started alarms persisting into preictal get double-counted as FA + free TP; `alarm[inter_mask]` merges separated FAs across ictal gap; lacks `TIW`, `Snyder p`, `Clopper-Pearson CI` | Biased clinical event scoring; incomplete statistical rigor | High | `VERIFIED_BUG` | Phase 02 |
| `AUD-24` | M9 | `pipeline_3e_v17:L910-936, L1204-1217` (`fit_platt_scaling`) | No positive-slope guard (`lr.coef_[0,0] > 0`); Platt and LTT both fit on same `calib_idx` | Can invert test predictions on low-AUC val folds; invalidates out-of-sample LTT assumption | High | `VERIFIED_BUG` | Phase 02 / Phase 04 |
| `AUD-25` | M9 | `pipeline_3e_v17:L939-1012` (`hb_pvalue`, `select_threshold_ltt`) | Applies i.i.d. Hoeffding-Bentkus with raw overlapping window count `n` (~3,000); controls window exceedance not episode FAR; `np.clip` min>max edge bug (`L988, L1006`) | **`LK-06`**: exponentially anticonservative p-values under EEG autocorrelation; threshold does not guarantee target FAR/h | High | `SCIENTIFIC_RISK` | Phase 04 |
| `AUD-26` | M10 | `pipeline_3e_v17:L1135, L1147` (`run_single_fold`) | `compute_entropy_norm_stats(h5path, tr_idx)` called on `tr_idx` (`tr_fit_unbal ∪ inner_val`) instead of `tr_fit_unbal` | **Verified `LK-02` leakage** of `inner_val` into entropy Median/IQR normalization stats | High | `VERIFIED_BUG` | Phase 02 |
| `AUD-27` | M10 | `pipeline_3e_v17:L1072-1120` (`group_split_train_val`) | `if len(files) <= 1: return []` leaves `inner_val` with **0 preictal windows** when `n_seizures == 3` (`chb02`) | `EarlyStopping` optimizes pure `y = 0` interictal loss -> premature collapse on 3-seizure patients (explains DOCX §5.3) | High | `VERIFIED_BUG` | Phase 02 / Phase 06 |
| `AUD-28` | M10 | `pipeline_3e_v17:L1143-1145` | Static one-shot 2:1 interictal undersampling per fold | Discards ~80–90% of interictal background diversity for entire fold training | Medium | `NEEDS_EXPERIMENT` | Phase 02–03 |
| `AUD-29` | M10 | `pipeline_3e_v17:L1354-1358` (`run_loso_cv`) | No fold completion manifest / resume logic | Restarts from Fold 0 on Colab 4 h timeout | High | `VERIFIED_LIMITATION` | Phase 02 |
| `AUD-30` | M10 | `pipeline_3e_v17:L1278-1335` (`aggregate_and_report`) | Commit `61eb583` dropped `auc_pr_std`, `warn_time_mean_s`, `fold_details`, `sph_s` from JSON; missing `plt.close(fig)`; raw `NaN` in JSON | Incomplete auditability; invalid strict JSON on empty warning list | Medium | `VERIFIED_BUG` | Phase 02 |
| `AUD-31` | Docs | `README.md` + DOCX | `README.md` stuck on `3E v4`; DOCX metrics came from unstated **29-EDF subset** (`24.41 h`), not full 42 EDFs (`37.39 h`) | Direct comparison against DOCX historical FAR/AUC-PR would be scientifically invalid | High | `VERIFIED_LIMITATION` | Phase 01 (Resolved via `PROJECT_SPEC.md`) |

*Epistemic Note:* Every `VERIFIED_BUG` above was proven directly via line-level inspection, algebraic derivation, or deterministic code execution (`TensorFlow 2.21.0`, `MNE 1.13.2`, `SciPy 1.18.1`, `chb01-summary.txt`). No quantitative claims regarding future `AUC`, `FAR`, or `Sensitivity` improvements are asserted prior to Phase 02–05 controlled experiments.
