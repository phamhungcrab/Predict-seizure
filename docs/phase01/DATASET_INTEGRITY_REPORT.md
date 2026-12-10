# Phase 01 Dataset Integrity & Channel Mapping Report (`CHB-MIT / chb01`)

> **Epistemic Status:** `VERIFIED` (100% executed against all 42 physical EDF recordings, 7 WFDB `.edf.seizures` binary sidecars, and official PhysioNet `SHA256SUMS.txt` on local workstation disk via `scripts/audit_dataset.py` and `scripts/validate_manifest.py`).
> **Clinical & Research Boundary:** Retrospective biomedical signal-processing and machine-learning audit on public de-identified scalp EEG data; not a clinical diagnostic device.

---

## 1. Executive Summary & Dataset Fingerprint

| Audit Dimension | Verified Value | Epistemic Tag & Source |
| :--- | :--- | :--- |
| **Upstream Database** | PhysioNet CHB-MIT Scalp EEG Database v1.0.0 (`https://doi.org/10.13026/C2K01R`) | `VERIFIED` (`RECORDS`, `SHA256SUMS.txt`) |
| **Target Patient Scope** | `chb01` (pediatric scalp EEG, female, age 11 yr, international 10–20 bipolar montage) | `VERIFIED` (`chb01-summary.txt`, Shoeb 2009) |
| **Official EDF File Count** | **42 / 42** (`0` missing, `0` corrupt, `0` unauthorized patient folders) | `VERIFIED` (`data_manifests/chb01_records.csv`) |
| **Non-Existent Sequence Numbers** | `chb01_28`, `chb01_35`, `chb01_44`, `chb01_45` (**absent upstream** in official PhysioNet `RECORDS`) | `VERIFIED` (`EEG dataset/RECORDS`) |
| **Annotated Seizure Events** | **7** events across **7** distinct EDF files (`chb01_03`, `04`, `15`, `16`, `18`, `21`, `26`); **35** seizure-free EDFs | `VERIFIED` (`RECORDS-WITH-SEIZURES`, `.seizures`) |
| **Total Raw EDF Size** | **`1,719,412,736` bytes** (`1.719413 GB` decimal / `1.601328 GiB` binary) | `VERIFIED` (`chb01_integrity_report.json`) |
| **Total Recorded Duration** | **`145,988.0 s`** (`40.552222 h` = `40h 33m 08s`) across **`45.549167 h`** (`163,977.0 s`) wall-clock span | `VERIFIED` (Binary EDF headers + MNE) |
| **Total Samples per Channel** | **`37,372,928` samples** at uniform **`256.0 Hz`** (`1.0 s` EDF data records × `145,988` records) | `VERIFIED` (`chb01_records.json`) |
| **Upstream SHA-256 Parity** | **`42 / 42` EDFs** and **`7 / 7` `.edf.seizures`** match official PhysioNet `SHA256SUMS.txt` byte-for-byte | `VERIFIED` (`EEG dataset/SHA256SUMS.txt`) |
| **Canonical Dataset Fingerprint** | `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957` | `DERIVED` (`compute_dataset_fingerprint`) |
| **Raw vs Canonical Channels** | **`23` raw EDF channels $\to$ `22` canonical unique bipolar EEG channels** (`chb01_22ch_256hz_ed54ec80`) | `VERIFIED` (`chb01_channel_mapping.csv`) |
| **Duplicate `T8-P8` Verdict** | `T8-P8-0` (Ch 15) and `T8-P8-1` (Ch 23) are **100% bit-identical in raw `int16`** across all 42 files (`max_abs_diff = 0.0 uV`, `r = 1.0`) | `VERIFIED` (`chb01_duplicate_channels_t8_p8.json`) |

---

## 2. Official File Inventory & Upstream Cryptographic Provenance

### 2.1 Upstream PhysioNet `SHA256SUMS.txt` Resolution
- **Root Checksum Manifest (`https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt`):** **Available (`HTTP 200`, `73,298` bytes, `856` total database entries, `50` entries under `chb01/*`)**. Note that per-folder `chb01/SHA256SUMS.txt` returns `HTTP 404` on PhysioNet; all official upstream SHA-256 digests are consolidated in the root `SHA256SUMS.txt` (`VERIFIED`).
- **EDF & Binary Seizure Sidecar Verification:**
  - Every staged EDF recording (`42/42`) in `EEG dataset/chb01/chb01_*.edf` matches its upstream PhysioNet SHA-256 digest with zero mismatches (`upstream_sha256_all_matched = true`).
  - Every official WFDB binary annotation sidecar (`7/7`, `54` bytes each: `chb01_{03,04,15,16,18,21,26}.edf.seizures`) matches its upstream PhysioNet SHA-256 digest and decodes to exact sample-level seizure onset/offset timestamps matching `chb01-summary.txt` to `0.000000 s` (`VERIFIED`).
- **Text Metadata Line-Ending Forensics (`ANNOTATORS`, `RECORDS`, `RECORDS-WITH-SEIZURES`, `chb01-summary.txt`):**
  - `EEG dataset/RECORDS` (`13,056` bytes, SHA-256 `72b640d6a3fef4b40de255933d1403823d1655c56f93d69761105a653798fc08`) and `EEG dataset/RECORDS-WITH-SEIZURES` (`2,684` bytes, SHA-256 `eadf7ef26246132b8708c2b4571e05cc0112d791e6b4eba2718bba0875ca5fad`) match upstream `SHA256SUMS.txt` identically on disk.
  - `EEG dataset/ANNOTATORS` (`44` bytes on disk) and `EEG dataset/chb01/chb01-summary.txt` (`5,607` bytes on disk) were committed to the repository under Windows Git `CRLF` (`\r\n`) checkout conversion. Per workspace hygiene rules, neither tracked file was altered on disk; normalizing `\r\n -> \n` in memory yields `32c1a2707964fdc006585a61987bbd497b765ca3159b4c942c705f2ad9213a5b` (`ANNOTATORS`) and `77e86183845192d147c88a9bb4263c2b4a32e936c6236029770f86ca2ea023db` (`chb01-summary.txt`), matching PhysioNet's official `SHA256SUMS.txt` **100%** (`VERIFIED`).

### 2.2 Why Indices `28, 35, 44, 45` Are Not Missing Files
Inspection of PhysioNet's authoritative `RECORDS` list confirms `chb01` contains exactly **42** recordings:
- `chb01_01.edf` through `chb01_27.edf` (`27` files)
- `chb01_29.edf` through `chb01_34.edf` (`6` files; `chb01_28` omitted upstream during a `47.0 s` acquisition restart between `13:23:21` and `13:24:08`)
- `chb01_36.edf` through `chb01_43.edf` (`8` files; `chb01_35` omitted upstream during a `10,197.0 s` [`2h 49m 57s`] clinical disconnection between `19:24:46` and `22:14:43`)
- `chb01_46.edf` (`1` file; `chb01_44` and `chb01_45` omitted upstream during a `7,222.0 s` [`2h 00m 22s`] unarchived interval between `06:15:29` and `08:15:51`)

> [!IMPORTANT]
> **Full 42-EDF Cohort Invariant:** All Phase 01–06 manifests, storage budgets, and split protocols lock onto the complete **42-EDF / 7-seizure** official `chb01` cohort (`145,988.0 s` = `40.55 h`). Historical 29-file subsets referenced in archival notes reduce interictal false-alarm exposure hours and must never be directly equated with 42-file `FAR/h` or `AUC-PR` benchmarks without explicit protocol tagging.

---

## 3. Binary EDF Header, MNE & Summary Integrity Verification

Every file was audited independently via (1) raw 256-byte + $256 \times N_s$ ASCII/binary EDF header parsing (`src.data.annotations.read_edf_binary_header`), (2) `mne.io.read_raw_edf(..., preload=False)` (`inspect_edf_with_mne`), and (3) `chb01-summary.txt` + `.edf.seizures` cross-checking:

1. **Exact Binary Size Formula (`0` Truncated Bytes Across 42 Files):**
   $$\text{ByteSize}_{\text{expected}} = B_{\text{hdr}} + N_{\text{rec}} \times \left(\sum_{c=1}^{23} S_c\right) \times 2 = 6144 + N_{\text{rec}} \times (23 \times 256) \times 2 = 6144 + 11776 \, N_{\text{rec}}$$
   - Standard `1 h` recordings (`39` files, $N_{\text{rec}} = 3600$): $6144 + 11776 \times 3600 = \mathbf{42,399,744\text{ bytes}}$ (`VERIFIED`).
   - `chb01_20.edf` ($N_{\text{rec}} = 2663\text{ s}$): $6144 + 11776 \times 2663 = \mathbf{31,365,632\text{ bytes}}$ (`VERIFIED`).
   - `chb01_26.edf` ($N_{\text{rec}} = 2325\text{ s}$): $6144 + 11776 \times 2325 = \mathbf{27,385,344\text{ bytes}}$ (`VERIFIED`).
   - `chb01_27.edf` ($N_{\text{rec}} = 600\text{ s}$): $6144 + 11776 \times 600 = \mathbf{7,071,744\text{ bytes}}$ (`VERIFIED`).
2. **Timestamp & Midnight Rollover Consistency:**
   - Binary EDF headers use PhysioNet de-identified surrogate dates `06.11.76`, `07.11.76`, and `08.11.76` (`2076-11-06T11:42:54` to `2076-11-08T09:15:51`).
   - `chb01-summary.txt` writes midnight-spanning end times using `24:xx:xx` notation (`chb01_13.edf`: `23:44:29 -> 24:44:29`; `chb01_37.edf`: `23:14:46 -> 24:14:46`). Both binary EDF date increments and `chb01-summary.txt` clock strings agree to **`0.0 s` discrepancy** across all 42 files (`edf_header_clock_diff_s = 0.0` for `42/42` files).
3. **WFDB `.edf.seizures` vs `chb01-summary.txt` Onset/Offset Consistency:**

| Event ID | Record ID | EDF Filename | `.edf.seizures` SHA-256 (Upstream Match) | Summary Onset–Offset (s) | WFDB Decoded Sample Marks ($\div 256\text{ Hz}$) | Duration (s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `chb01_evt_01` | `chb01_rec_003` | `chb01_03.edf` | `eb521b5e1a52...` (`True`) | `2996 – 3036` | `766,976 – 777,216` (`2996.0 – 3036.0`) | `40.0` |
| `chb01_evt_02` | `chb01_rec_004` | `chb01_04.edf` | `4881a6c210e5...` (`True`) | `1467 – 1494` | `375,552 – 382,464` (`1467.0 – 1494.0`) | `27.0` |
| `chb01_evt_03` | `chb01_rec_015` | `chb01_15.edf` | `91608b1905e5...` (`True`) | `1732 – 1772` | `443,392 – 453,632` (`1732.0 – 1772.0`) | `40.0` |
| `chb01_evt_04` | `chb01_rec_016` | `chb01_16.edf` | `28e68edfd7cd...` (`True`) | `1015 – 1066` | `259,840 – 272,896` (`1015.0 – 1066.0`) | `51.0` |
| `chb01_evt_05` | `chb01_rec_018` | `chb01_18.edf` | `008166da5a7c...` (`True`) | `1720 – 1810` | `440,320 – 463,360` (`1720.0 – 1810.0`) | `90.0` |
| `chb01_evt_06` | `chb01_rec_021` | `chb01_21.edf` | `95f4e4bd5af6...` (`True`) | `327 – 420` | `83,712 – 107,520` (`327.0 – 420.0`) | `93.0` |
| `chb01_evt_07` | `chb01_rec_026` | `chb01_26.edf` | `77450c22c744...` (`True`) | `1862 – 1963` | `476,672 – 502,528` (`1862.0 – 1963.0`) | `101.0` |

### 3.1 Complete 42-Recording Verified Inventory

Full machine-readable metadata is persisted in [chb01_records.csv](file:///E:/Predict-seizure/data_manifests/chb01_records.csv), [chb01_records.json](file:///E:/Predict-seizure/data_manifests/chb01_records.json), [chb01_checksums.sha256](file:///E:/Predict-seizure/data_manifests/chb01_checksums.sha256), and [chb01_integrity_report.json](file:///E:/Predict-seizure/data_manifests/chb01_integrity_report.json).

| Record ID | EDF Filename | Bytes | EDF Start (`dd.mm.yy hh.mm.ss`) | Summary Clock | Duration (s) | Samples / Ch | Gap Prev (s) | Seizures | SHA-256 (First 16 Hex) |
| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | :---: | :--- |
| `chb01_rec_001` | `chb01_01.edf` | `42,399,744` | `06.11.76 11.42.54` | `11:42:54–12:42:54` | `3600.0` | `921,600` | — | `0` | `92ec026f633dca94` |
| `chb01_rec_002` | `chb01_02.edf` | `42,399,744` | `06.11.76 12.42.57` | `12:42:57–13:42:57` | `3600.0` | `921,600` | `3.0` | `0` | `185bebea970f5dfa` |
| `chb01_rec_003` | `chb01_03.edf` | `42,399,744` | `06.11.76 13.43.04` | `13:43:04–14:43:04` | `3600.0` | `921,600` | `7.0` | **`1`** (`2996–3036`) | `4c4a95a9b4331aea` |
| `chb01_rec_004` | `chb01_04.edf` | `42,399,744` | `06.11.76 14.43.12` | `14:43:12–15:43:12` | `3600.0` | `921,600` | `8.0` | **`1`** (`1467–1494`) | `d91d190b2362697f` |
| `chb01_rec_005` | `chb01_05.edf` | `42,399,744` | `06.11.76 15.43.19` | `15:43:19–16:43:19` | `3600.0` | `921,600` | `7.0` | `0` | `935accfd943e9ab3` |
| `chb01_rec_006` | `chb01_06.edf` | `42,399,744` | `06.11.76 16.43.26` | `16:43:26–17:43:26` | `3600.0` | `921,600` | `7.0` | `0` | `bfe5d1a037e7ecb1` |
| `chb01_rec_007` | `chb01_07.edf` | `42,399,744` | `06.11.76 17.43.33` | `17:43:33–18:43:33` | `3600.0` | `921,600` | `7.0` | `0` | `246799e93621ef43` |
| `chb01_rec_008` | `chb01_08.edf` | `42,399,744` | `06.11.76 18.43.40` | `18:43:40–19:43:40` | `3600.0` | `921,600` | `7.0` | `0` | `94ce5ed280fc003d` |
| `chb01_rec_009` | `chb01_09.edf` | `42,399,744` | `06.11.76 19.43.56` | `19:43:56–20:43:56` | `3600.0` | `921,600` | `16.0` | `0` | `be0897e0528e6ace` |
| `chb01_rec_010` | `chb01_10.edf` | `42,399,744` | `06.11.76 20.44.07` | `20:44:07–21:44:07` | `3600.0` | `921,600` | `11.0` | `0` | `a29f6f9d8ec7ce71` |
| `chb01_rec_011` | `chb01_11.edf` | `42,399,744` | `06.11.76 21.44.14` | `21:44:14–22:44:14` | `3600.0` | `921,600` | `7.0` | `0` | `669ed1dfd9c6ab02` |
| `chb01_rec_012` | `chb01_12.edf` | `42,399,744` | `06.11.76 22.44.22` | `22:44:22–23:44:22` | `3600.0` | `921,600` | `8.0` | `0` | `1399725c4444bcff` |
| `chb01_rec_013` | `chb01_13.edf` | `42,399,744` | `06.11.76 23.44.29` | `23:44:29–24:44:29` | `3600.0` | `921,600` | `7.0` | `0` | `c3f328b21444e33d` |
| `chb01_rec_014` | `chb01_14.edf` | `42,399,744` | `07.11.76 00.44.37` | `00:44:37–1:44:37` | `3600.0` | `921,600` | `8.0` | `0` | `485d34693916be90` |
| `chb01_rec_015` | `chb01_15.edf` | `42,399,744` | `07.11.76 01.44.44` | `01:44:44–2:44:44` | `3600.0` | `921,600` | `7.0` | **`1`** (`1732–1772`) | `00157966600e41be` |
| `chb01_rec_016` | `chb01_16.edf` | `42,399,744` | `07.11.76 02.44.51` | `02:44:51–3:44:51` | `3600.0` | `921,600` | `7.0` | **`1`** (`1015–1066`) | `6c90e98a1938c9c2` |
| `chb01_rec_017` | `chb01_17.edf` | `42,399,744` | `07.11.76 03.44.59` | `03:44:59–4:44:59` | `3600.0` | `921,600` | `8.0` | `0` | `b514c05704d3d499` |
| `chb01_rec_018` | `chb01_18.edf` | `42,399,744` | `07.11.76 04.45.06` | `04:45:06–5:45:06` | `3600.0` | `921,600` | `7.0` | **`1`** (`1720–1810`) | `da6c386c78d6f834` |
| `chb01_rec_019` | `chb01_19.edf` | `42,399,744` | `07.11.76 05.45.13` | `05:45:13–6:45:13` | `3600.0` | `921,600` | `7.0` | `0` | `20b873c573514bcf` |
| `chb01_rec_020` | `chb01_20.edf` | `31,365,632` | `07.11.76 06.45.20` | `06:45:20–7:29:43` | **`2663.0`** | `681,728` | `7.0` | `0` | `ed094c7bda4e1fc9` |
| `chb01_rec_021` | `chb01_21.edf` | `42,399,744` | `07.11.76 07.33.46` | `07:33:46–8:33:46` | `3600.0` | `921,600` | **`243.0`** | **`1`** (`327–420`) | `ceb3e5c3e6d513ed` |
| `chb01_rec_022` | `chb01_22.edf` | `42,399,744` | `07.11.76 08.33.49` | `08:33:49–9:33:49` | `3600.0` | `921,600` | `3.0` | `0` | `e39a9cc49a584288` |
| `chb01_rec_023` | `chb01_23.edf` | `42,399,744` | `07.11.76 09.33.58` | `09:33:58–10:33:58` | `3600.0` | `921,600` | `9.0` | `0` | `838f8c05da73400b` |
| `chb01_rec_024` | `chb01_24.edf` | `42,399,744` | `07.11.76 10.34.06` | `10:34:06–11:34:06` | `3600.0` | `921,600` | `8.0` | `0` | `7f9ae91ad58a81bf` |
| `chb01_rec_025` | `chb01_25.edf` | `42,399,744` | `07.11.76 11.34.14` | `11:34:14–12:34:14` | `3600.0` | `921,600` | `8.0` | `0` | `13e6711919f1391b` |
| `chb01_rec_026` | `chb01_26.edf` | `27,385,344` | `07.11.76 12.34.22` | `12:34:22–13:13:07` | **`2325.0`** | `595,200` | `8.0` | **`1`** (`1862–1963`) | `c70832d28f4e2905` |
| `chb01_rec_027` | `chb01_27.edf` | `7,071,744` | `07.11.76 13.13.21` | `13:13:21–13:23:21` | **`600.0`** | `153,600` | `14.0` | `0` | `9e1ac210f3036faa` |
| `chb01_rec_028` | `chb01_29.edf` | `42,399,744` | `07.11.76 13.24.08` | `13:24:08–14:24:08` | `3600.0` | `921,600` | **`47.0`** | `0` | `4b88109919550670` |
| `chb01_rec_029` | `chb01_30.edf` | `42,399,744` | `07.11.76 14.24.15` | `14:24:15–15:24:15` | `3600.0` | `921,600` | `7.0` | `0` | `dba786ca51be357d` |
| `chb01_rec_030` | `chb01_31.edf` | `42,399,744` | `07.11.76 15.24.24` | `15:24:24–16:24:24` | `3600.0` | `921,600` | `9.0` | `0` | `6e1698fe573cf8cf` |
| `chb01_rec_031` | `chb01_32.edf` | `42,399,744` | `07.11.76 16.24.32` | `16:24:32–17:24:32` | `3600.0` | `921,600` | `8.0` | `0` | `3f7cbf183a358a77` |
| `chb01_rec_032` | `chb01_33.edf` | `42,399,744` | `07.11.76 17.24.39` | `17:24:39–18:24:39` | `3600.0` | `921,600` | `7.0` | `0` | `5f2e9fdb7b99c27a` |
| `chb01_rec_033` | `chb01_34.edf` | `42,399,744` | `07.11.76 18.24.46` | `18:24:46–19:24:46` | `3600.0` | `921,600` | `7.0` | `0` | `b32d7a172f0bd9a5` |
| `chb01_rec_034` | `chb01_36.edf` | `42,399,744` | `07.11.76 22.14.43` | `22:14:43–23:14:43` | `3600.0` | `921,600` | **`10197.0`** | `0` | `1f7d7a6f59af0c33` |
| `chb01_rec_035` | `chb01_37.edf` | `42,399,744` | `07.11.76 23.14.46` | `23:14:46–24:14:46` | `3600.0` | `921,600` | `3.0` | `0` | `a8b362263b1b2381` |
| `chb01_rec_036` | `chb01_38.edf` | `42,399,744` | `08.11.76 00.14.53` | `00:14:53–1:14:53` | `3600.0` | `921,600` | `7.0` | `0` | `367be1139c046416` |
| `chb01_rec_037` | `chb01_39.edf` | `42,399,744` | `08.11.76 01.15.01` | `01:15:01–2:15:01` | `3600.0` | `921,600` | `8.0` | `0` | `1eaf00e22a3a1680` |
| `chb01_rec_038` | `chb01_40.edf` | `42,399,744` | `08.11.76 02.15.08` | `02:15:08–3:15:08` | `3600.0` | `921,600` | `7.0` | `0` | `586240067f1d1f90` |
| `chb01_rec_039` | `chb01_41.edf` | `42,399,744` | `08.11.76 03.15.15` | `03:15:15–4:15:15` | `3600.0` | `921,600` | `7.0` | `0` | `f9884f8eed9a4c32` |
| `chb01_rec_040` | `chb01_42.edf` | `42,399,744` | `08.11.76 04.15.22` | `04:15:22–5:15:22` | `3600.0` | `921,600` | `7.0` | `0` | `fdbaa08077f168c1` |
| `chb01_rec_041` | `chb01_43.edf` | `42,399,744` | `08.11.76 05.15.29` | `05:15:29–6:15:29` | `3600.0` | `921,600` | `7.0` | `0` | `ac4a09a1f56d4e93` |
| `chb01_rec_042` | `chb01_46.edf` | `42,399,744` | `08.11.76 08.15.51` | `08:15:51–9:15:51` | `3600.0` | `921,600` | **`7222.0`** | `0` | `8499eed33c221610` |

---

## 4. Channel Mapping Audit, Empirical `T8-P8` Proof & Bipolar Polarity Analysis (Task P01.03)

### 4.1 Montage Uniformity & Physical Scaling Across All 42 Files
1. **100% Montage Homogeneity Within `chb01`:** Across all 42 EDFs (`unique_raw_channel_counts = [23]`, `unique_raw_channel_layouts = 1`), every file contains the exact same **23** signal channels in the exact same order, sampled at **`256.0 Hz`** (`samples_per_record = 256`, `record_duration_s = 1.0`), with raw EDF physical dimension **`uV`**, physical range **`[-800.0, +800.0] uV`**, and 12-bit signed digital ADC bounds **`[-2048, +2047]`** stored in little-endian `int16` (`1 LSB = 1600.0 / 4095 = 0.39072039 uV`).
2. **Zero Auxiliary / Non-EEG Channels in `chb01`:** Unlike later CHB-MIT patients that inject `ECG`, `VNS`, dummy `-` / `.`, or photic channels, `chb01` has **`0` auxiliary channels** (`excluded_auxiliary_channels = []`).
3. **MNE Volts $\to$ Microvolts ($\mu\text{V}$) Scaling:** `mne.io.read_raw_edf` converts `uV` headers into SI Volts (`V`, factor $10^{-6}$). Multiplying `raw.get_data() * 1e6` restores exact physical microvolts (`uV`) without underflow in variance or Sample/Spectral/Permutation Entropy calculations (`VERIFIED`).

### 4.2 42-File Empirical Proof on Duplicate `T8-P8` (`T8-P8-0` vs `T8-P8-1`)
In every `chb01` EDF header, bipolar derivation **`T8-P8`** appears twice:
- **Raw Channel 15 (0-based index `14`):** Right temporal-parasagittal chain (`FP2-F8 -> F8-T8 -> T8-P8 -> P8-O2`), renamed **`T8-P8-0`** by MNE.
- **Raw Channel 23 (0-based index `22`):** Temporal-basal transverse chain (`P7-T7 -> T7-FT9 -> FT9-FT10 -> FT10-T8 -> T8-P8`), renamed **`T8-P8-1`** by MNE.

Both channels were loaded and compared across **all 42 physical EDF files (`37,372,928` samples per channel)** in both raw `int16` digital EDF data records and MNE `float64` microvolts ([chb01_duplicate_channels_t8_p8.json](file:///E:/Predict-seizure/artifacts/phase01/chb01_duplicate_channels_t8_p8.json)):

| Empirical Metric Across All 42 EDFs (`37,372,928` Samples) | Measured Value | Interpretation |
| :--- | :---: | :--- |
| **`all_files_bit_identical_int16`** | **`True` (`42 / 42` files)** | Every single 16-bit ADC integer sample is bit-for-bit identical |
| **`max_abs_diff_int16_across_all_files`** | **`0` LSB** (`0` differing samples) | Zero digital discrepancy anywhere in `40.55 h` |
| **`max_abs_diff_uv_across_all_files`** | **`0.000000 uV`** | Zero physical microvolt difference |
| **`mean_abs_diff_uv_across_all_files`** | **`0.000000 uV`** | Exact waveform identity |
| **`min_pearson_r_across_all_files`** | **`1.000000`** | Perfect unit correlation across all 42 recordings |
| **`any_channel_all_zero` / `NaN` / `Inf`** | **`False` (`0` flat, `0` non-finite)** | Both channels carry active physiological EEG (RMS `24.1–73.8 uV`) |

**Canonical Deduplication Decision (`chb01_22ch_256hz_ed54ec80`):**
- Dropping `T8-P8-1` (raw index `22`) and retaining `T8-P8-0` as canonical `T8-P8` (canonical index `14`) reduces tensor width from **`C = 23` raw channels to `C = 22` unique canonical channels** (`-4.35%` RAM/disk/FLOPs) with **zero loss of physical information**, while eliminating exact duplicate-column rank deficiency in spatial convolutions and channel covariance matrices.
- Note that any literature or prompt discussion assuming `C = 23` post-deduplication overlooks that `pipeline_3e_v17` lines 217–226 (`re.sub(r"-\d+$", "", ch)`) already produces **`n_ch = 22`** on `chb01` (`VERIFIED`).

### 4.3 Novel Phase 01 Finding: `T7-P7` (Ch 3) vs `P7-T7` (Ch 19) 1-LSB Bipolar Polarity Inversion
Beyond the identically named `T8-P8` pair, our 42-file empirical audit tested **Channel 3 (`T7-P7`, 0-based index `2`)** against **Channel 19 (`P7-T7`, 0-based index `18`)**:
- Across **all 42 EDFs (`37,372,928` samples)**, `Pearson r(T7-P7, P7-T7) = -1.0000000000`!
- In raw `int16` digital units, $\max |d_{\text{T7-P7}}[n] + d_{\text{P7-T7}}[n]| = 1\text{ LSB}$ (`0.39072039 uV`), caused solely by asymmetric two's-complement rounding (`[-2048, +2047]`) when negating the digital differential amplifier output (`VERIFIED`).
- **Architectural Impact:** Both `T7-P7` and `P7-T7` are intentionally **retained** in the **22-channel** canonical mapping `chb01_22ch_256hz_ed54ec80` so Branch A preserves strict 22-channel parity with `pipeline_3e_v17` and symmetric longitudinal + temporal-basal chain topology. However, spatial covariance/precision-matrix methods (e.g., CSP, Riemannian tangent space, log-determinant features) must apply shrinkage regularization ($\Sigma + \lambda I$) because the 22-channel tensor has effective linear rank **21** (`DERIVED`).

### 4.4 Canonical 23 $\to$ 22 Channel Mapping Table ([chb01_channel_mapping.csv](file:///E:/Predict-seizure/data_manifests/chb01_channel_mapping.csv))

| Raw 0-Idx | EDF Ch # | Raw EDF Label | MNE Label | Montage Chain | Action | Canonical 0-Idx | Canonical Label |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| `0` | `1` | `FP1-F7` | `FP1-F7` | Left Temporal | `keep_canonical` | `0` | `FP1-F7` |
| `1` | `2` | `F7-T7` | `F7-T7` | Left Temporal | `keep_canonical` | `1` | `F7-T7` |
| `2` | `3` | `T7-P7` | `T7-P7` | Left Temporal | `keep_canonical` | `2` | `T7-P7` |
| `3` | `4` | `P7-O1` | `P7-O1` | Left Temporal | `keep_canonical` | `3` | `P7-O1` |
| `4` | `5` | `FP1-F3` | `FP1-F3` | Left Parasagittal | `keep_canonical` | `4` | `FP1-F3` |
| `5` | `6` | `F3-C3` | `F3-C3` | Left Parasagittal | `keep_canonical` | `5` | `F3-C3` |
| `6` | `7` | `C3-P3` | `C3-P3` | Left Parasagittal | `keep_canonical` | `6` | `C3-P3` |
| `7` | `8` | `P3-O1` | `P3-O1` | Left Parasagittal | `keep_canonical` | `7` | `P3-O1` |
| `8` | `9` | `FP2-F4` | `FP2-F4` | Right Parasagittal | `keep_canonical` | `8` | `FP2-F4` |
| `9` | `10` | `F4-C4` | `F4-C4` | Right Parasagittal | `keep_canonical` | `9` | `F4-C4` |
| `10` | `11` | `C4-P4` | `C4-P4` | Right Parasagittal | `keep_canonical` | `10` | `C4-P4` |
| `11` | `12` | `P4-O2` | `P4-O2` | Right Parasagittal | `keep_canonical` | `11` | `P4-O2` |
| `12` | `13` | `FP2-F8` | `FP2-F8` | Right Temporal | `keep_canonical` | `12` | `FP2-F8` |
| `13` | `14` | `F8-T8` | `F8-T8` | Right Temporal | `keep_canonical` | `13` | `F8-T8` |
| `14` | `15` | `T8-P8` | `T8-P8-0` | Right Temporal | `keep_canonical` | `14` | `T8-P8` |
| `15` | `16` | `P8-O2` | `P8-O2` | Right Temporal | `keep_canonical` | `15` | `P8-O2` |
| `16` | `17` | `FZ-CZ` | `FZ-CZ` | Midline | `keep_canonical` | `16` | `FZ-CZ` |
| `17` | `18` | `CZ-PZ` | `CZ-PZ` | Midline | `keep_canonical` | `17` | `CZ-PZ` |
| `18` | `19` | `P7-T7` | `P7-T7` | Temporal-Basal (`-T7-P7`) | `keep_canonical` | `18` | `P7-T7` |
| `19` | `20` | `T7-FT9` | `T7-FT9` | Temporal-Basal | `keep_canonical` | `19` | `T7-FT9` |
| `20` | `21` | `FT9-FT10` | `FT9-FT10` | Temporal-Basal | `keep_canonical` | `20` | `FT9-FT10` |
| `21` | `22` | `FT10-T8` | `FT10-T8` | Temporal-Basal | `keep_canonical` | `21` | `FT10-T8` |
| `22` | `23` | `T8-P8` | `T8-P8-1` | Duplicate of Ch 15 | **`drop_duplicate`** | — | — |

### 4.5 Why Explicit `ChannelMappingSpec` Is Mandatory Beyond `pipeline_3e_v17`
In `pipeline_3e_v17` (`load_edf`, lines 217–226), duplicate stripping simply drops later occurrences in file order without reordering against a canonical channel tuple or filtering non-EEG labels. While benign inside `chb01` because all 42 files share one identical header layout, naive order-preserving deduplication silently misaligns tensor channel axes whenever an EDF reorders channels or inserts dummy/`ECG`/`VNS` channels (as occurs in multi-patient CHB-MIT cohorts). `src.data.channels.apply_channel_mapping` enforces deterministic projection onto `spec.canonical_channels` and raises `ChannelMappingError` immediately if any required channel is missing (`VERIFIED` in `tests/test_channel_mapping.py`).

---

## 5. References

1. Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PC, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*. 2000;101(23):e215–e220. DOI: `10.1161/01.CIR.101.23.e215`. (`VERIFIED`)
2. Shoeb AH. *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment* [PhD Thesis]. Cambridge, MA: Massachusetts Institute of Technology; 2009. Dataset DOI: `10.13026/C2K01R`. (`VERIFIED`)
