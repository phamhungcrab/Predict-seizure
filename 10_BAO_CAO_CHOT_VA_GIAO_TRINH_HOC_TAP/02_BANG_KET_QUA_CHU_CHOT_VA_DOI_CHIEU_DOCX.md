# 02. Bảng Kết Quả Chủ Chốt & Đối Chiếu Trung Thực Mục Tiêu `DOCX`

> **Quy ước thống kê & Minh bạch số liệu (`VERIFIED`):**
> - Mọi giá trị `Mean ± SD` trên 3 hạt giống (`seeds = 42, 123, 2026`) dùng độ lệch chuẩn tổng thể **`ddof = 0`**, thống nhất với [`PHASE05_REPORT.md`](../docs/PHASE05_REPORT.md) và [`PHASE06_REPORT.md`](../docs/PHASE06_REPORT.md).
> - Mọi bảng luôn tách rạch ròi 3 đại lượng PR khác nhau: **`Mean Fold AP`** (diện tích bậc thang *step-wise* trung bình các fold), **`Mean Fold Trap PR-AUC`** (xấp xỉ hình thang theo từng fold), và **`OOF Pooled AP`** (*out-of-fold* gộp toàn bộ 42 EDF).
> - Toàn bộ các bài thí nghiệm nhiều seed/nhiều cấu hình đều đánh giá lặp lại trên **cùng `7` cơn co giật vật lý của `chb01`** (`36.7014 h` interictal trên `A1` / `37.3903 h` trên `A0`), không phải tập cơn độc lập.

---

## 1. Phán Quyết Trung Thực Đối Chiếu 5 Mục Tiêu `DOCX`: **`NOT_FULLY_ACHIEVED`**

Tài liệu trao đổi lịch sử `DOCX` đặt ra **5 mục tiêu đồng thời** cho hệ thống dự báo cơn động kinh trên `chb01`:
1. `Event Sensitivity >= 80%` (`>= 6/7` cơn)
2. `FAR/h <= 0.50 / h`
3. `ROC-AUC >= 0.75`
4. `PR-AUC >= 0.50`
5. `Median Warning Time >= 120 s`

> **PHÁN QUYẾT CHÍNH THỨC (`VERIFIED`):** Trạng thái đạt đồng thời cả `5/5` mục tiêu là **`NOT_FULLY_ACHIEVED`** trên cả Branch A (ngoại tuyến) lẫn Branch B (nhân quả thời gian thực) trên toàn bộ `42/42` EDF (`8.26%` tỷ lệ cửa sổ tiền cơn):
> - **Branch A — `ABL3` (`CNN–TCN` Temporal-Only, `seed=42`):** Đạt **`4/5`** mục tiêu (`TP = 6/7 = 85.71%`, `FAR/h = 0.3815`, `Mean Fold ROC-AUC = 0.8422`, `Median WT = 277.0 s`), **chưa đạt `PR-AUC >= 0.50`** (`Mean Fold Trap PR-AUC = 0.2548`, `Mean Fold AP = 0.2563`, `OOF AP = 0.2483`). **Cảnh báo chống chọn hạt giống (*anti-cherry-picking*):** Trung bình `3` seed (`42, 123, 2026`) của `ABL3` chỉ là `Sens = 61.90 ± 24.28%` (`6/7, 5/7, 2/7`), chứng tỏ con số `6/7` ở `seed=42` có phương sai hạt giống lớn.
> - **Branch B Stage-2 — `B2_S2` (`EEG-ViT 128 Hz`, Zero-Entropy, Causal EWMA, `seed=42`):** Đạt **`3/5`** mục tiêu (`TP = 7/7 = 100.0%` [95% CP CI `59.04%–100.0%`], `Mean Fold ROC-AUC = 0.8533`, `Median WT = 952.0 s`), **chưa đạt `2/5` mục tiêu**: `FAR/h = 0.5722` (`21 FA / 36.7014 h`, vượt ngưỡng `0.50/h` thêm **`+0.0722/h`**) và `Mean Fold Trap PR-AUC = 0.3139` (`Mean Fold AP = 0.3153`, `OOF AP = 0.3127 < 0.50`). Khi dùng hiệu chuẩn gộp `dev_pooled`, `FAR/h` của `B2_S2` giảm xuống `0.2180/h` nhưng độ nhạy giảm còn `5/7 = 71.43%`.
> - **Branch A `SR1` (`128 Hz` `EEG-ViT`, `seed=42`) & `M4_A1` (`256 Hz` `EEG-ViT`, `seed=42`) & Branch B `B2` (`seed=42`):** Đều đạt **`3/5`** mục tiêu (`FAR <= 0.50/h`, `ROC >= 0.75`, `Median WT >= 120 s`), chưa đạt đồng thời `Sens >= 80%` (`5/7 = 71.43%`) và `PR-AUC >= 0.50` (cao nhất toàn dự án là `SR1 seed=42`: `Mean Fold AP = 0.3918`, `Trap PR = 0.3907`, `OOF AP = 0.3759` — gấp `4.74×` mức ngẫu nhiên `0.0826` nhưng vẫn `< 0.50`).

### Bảng kiểm tra từng tiêu chí so với mục tiêu lịch sử `DOCX`

| Cấu hình (`42/42` EDF, `APT`) | `Sens >= 80%` | `FAR/h <= 0.50` | `ROC >= 0.75` | `PR-AUC >= 0.50` | `Med WT >= 120s` | Đạt mục tiêu | Ghi chú trung thực |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Mốc lịch sử `DOCX` (giả thuyết `29/42` EDF)* | *Không (`71.4%`)* | *Đạt (`0.410`)* | *Đạt (`0.792`)* | *Không (`0.272`)* | *Đạt (`570 s`)* | *`3/5`* | *Phạm vi `24.41 h` interictal, đánh giá `v17` cũ* |
| **`ABL3` (`seed=42`, Branch A)** | **Đạt (`85.71%`)** | **Đạt (`0.3815`)** | **Đạt (`0.8422`)** | **Không (`0.2548`)** | **Đạt (`277.0 s`)** | **`4/5`** | **3-seed mean: `61.90±24.28%` (`6, 5, 2`)** |
| **`SR1` (`seed=42`, Branch A)** | Không (`71.43%`) | **Đạt (`0.3815`)** | **Đạt (`0.8953`)** | Không (`0.3907`) | **Đạt (`782.0 s`)** | `3/5` | 3-seed mean: `66.67±6.73%`, `AP 0.3381` |
| **`M4_A1` (`seed=42`, Branch A)** | Không (`71.43%`) | **Đạt (`0.4087`)** | **Đạt (`0.8910`)** | Không (`0.3364`) | **Đạt (`1685.0 s`)** | `3/5` | 3-seed mean: `61.90±13.47%`, `FAR 0.3724` |
| **`B2` Stage-1 (`seed=42`, Branch B)** | Không (`71.43%`) | **Đạt (`0.3542`)** | **Đạt (`0.8921`)** | Không (`0.3609`) | **Đạt (`777.0 s`)** | `3/5` | 3-seed mean: `57.14±11.66%`, `FAR 0.3542` |
| **`B2_S2` Stage-2 (`seed=42`, Branch B)** | **Đạt (`100.0%`)** | **Không (`0.5722`)** | **Đạt (`0.8533`)** | **Không (`0.3139`)** | **Đạt (`952.0 s`)** | **`3/5`** | **Vượt `FAR` `+0.0722/h`; `TIW = 2.95%`** |
| **`B3` Stage-1 (`3`-seed mean, Branch B)** | Không (`57.14%`) | **Đạt (`0.4087`)** | **Đạt (`0.8357`)** | Không (`0.2435`) | **Đạt (`704 s` s42)** | `3/5` | Ổn định tuyệt đối `4/7, 4/7, 4/7` (`SD 0.0%`) |
| **`B3_S2` Stage-2 (`seed=42`, Branch B)** | Không (`57.14%`) | **Đạt (`0.3815`)** | **Đạt (`0.8090`)** | Không (`0.2327`) | **Đạt (`361.0 s`)** | `3/5` | `causal_padding=True` + Causal EWMA |

---

## 2. Kết Quả Branch A — Mô Hình Chính & Ablation Khóa (`Phase 05` & `05.1`)

Nguồn: [`p05_h_i_main_experiments_27folds_summary.json`](../artifacts/phase05/p05_h_i_main_experiments_27folds_summary.json), [`p05_j_controlled_ablations_and_multiseed_summary.json`](../artifacts/phase05/p05_j_controlled_ablations_and_multiseed_summary.json), [`p05_1_matched_sampling_rate_controls.json`](../artifacts/phase05_1/p05_1_matched_sampling_rate_controls.json) (`seed = 42`, `APT`).

| Mã | Mô hình & Biểu diễn | Folds | `TP/7` (`Sens %`, `95% CI`) | `FA` (`FAR/h`) | `TIW %` | Med `WT (s)` | Snyder `p_Pois` | Mean Fold `ROC` | Mean Fold `AP` (`Trap PR`) | OOF `AP` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_A0`** | `CNN–BiLSTM` (`A0`, `R1`) | `7/7` | `3/7` (`42.86%`, `[9.9, 81.6]`) | `20` (`0.5349`) | `9.51%` | `292.0` | `0.1990` | `0.8711 ± 0.0454` | `0.2544` (`0.2524`) | `0.1920` |
| **`M1_A1`** | `CNN–BiLSTM` (`A1`, `R1`) | `5/5` | `3/7` (`42.86%`, `[9.9, 81.6]`) | `13` (`0.3542`) | `5.06%` | `292.0` | `0.0831` | `0.8564 ± 0.0866` | `0.2882` (`0.2871`) | `0.2609` |
| **`M2_A1`** | `CNN–TCN` (`A1`, `R1`) | `5/5` | `3/7` (`42.86%`, `[9.9, 81.6]`) | `11` (`0.2997`) | `5.65%` | `440.0` | `0.0563` | `0.8530 ± 0.0996` | `0.3000` (`0.2987`) | `0.2786` |
| **`M3_A1`** | `CNN–Transformer` (`A1`, `R1`) | `5/5` | `2/7` (`28.57%`, `[3.7, 71.0]`) | **`7` (`0.1907`)** | `4.46%` | `1044.5` | `0.1209` | `0.7947 ± 0.1252` | `0.2716` (`0.2705`) | `0.2023` |
| **`M4_A1`** | `EEG-ViT` (`A1`, `R3` `256 Hz`) | `5/5` | `5/7` (`71.43%`, `[29.0, 96.3]`) | `15` (`0.4087`) | `6.19%` | **`1685.0`** | `0.00281` | `0.8910 ± 0.0239` | `0.3374` (`0.3364`) | `0.3055` |
| **`SR1`** | **`EEG-ViT` (`A1`, `128 Hz` BB)** | `5/5` | `5/7` (`71.43%`, `[29.0, 96.3]`) | `14` (`0.3815`) | `4.65%` | `782.0` | `0.00210` | **`0.8953`** | **`0.3918`** (**`0.3907`**) | **`0.3759`** |
| **`ABL3`** | `CNN–TCN` (`0`-Ent, `R1`) | `5/5` | **`6/7` (`85.71%`, `[42.1, 99.6]`)** | `14` (`0.3815`) | `4.22%` | `277.0` | **`0.00014`** | `0.8422` | `0.2563` (`0.2548`) | `0.2483` |

---

## 3. Kết Quả Branch B — Zero-Shot, Stage-1 (`45 vs 45` 3-Seed), Stage-2 & Walk-Forward (`Phase 06`)

Nguồn: [`p06_f_stage1_matched_ab_45folds_summary.json`](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json), [`p06_g_h_stage2_streaming_and_online_threshold_summary.json`](../artifacts/phase06/p06_g_h_stage2_streaming_and_online_threshold_summary.json), [`p06_j_k_l_walkforward_repro_and_notebook_receipt.json`](../artifacts/phase06/p06_j_k_l_walkforward_repro_and_notebook_receipt.json).

### 3.1 Chuyển giao Zero-Shot (`A -> B`, trọng số Branch A đóng băng chạy trên dữ liệu nhân quả Branch B, `seed=42`)

| Cặp Zero-Shot (`5/5` Folds, `APT`) | `TP/7` (`Sens %`) | `FA` (`FAR/h`) | `TIW %` | Med `WT (s)` | Snyder `p_Pois` | Mean Fold `ROC` | Mean Fold `AP` (`Trap PR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M4_A1 -> B1`** (`256 Hz` ViT+Ent) | `5/7` (`71.43%`) | `12` (`0.3270`) | `2.40%` | `837.0` | `0.00108` | `0.8755` | `0.3256` (`0.3244`) |
| **`SR1_A -> B2`** (`128 Hz` ViT+Ent) | `5/7` (`71.43%`) | `14` (`0.3815`) | `5.40%` | `772.0` | `0.00210` | `0.8885` | `0.3560` (`0.3547`) |
| **`ABL3_A -> B3`** (`128 Hz` 5B TCN) | **`6/7` (`85.71%`)** | `15` (`0.4087`) | `2.93%` | `1161.5` | `0.000197` | `0.8498` | `0.3137` (`0.3123`) |

### 3.2 Đối chứng ghép cặp `45 vs 45` Folds trên 3 hạt giống (`seeds = 42, 123, 2026`, `ddof = 0`, `APT`)

| Cặp đối chứng (`5/5` Folds × `3` Seeds) | Nhánh | `TP/7` từng seed | `Sens %` (`Mean ± SD`) | `FAR/h` (`Mean ± SD`) | `TIW %` (`Mean ± SD`) | Mean Fold `ROC` | Mean Fold `AP` (`Trap PR`) | OOF `ROC` | OOF `AP` (`Trap PR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pair 1: `EEG-ViT 256 Hz + Ent`** | `M4_A1` (A) | `5, 3, 5` | `61.90 ± 13.47%` | `0.3724 ± 0.0514` | `5.54 ± 1.20%` | `0.8808 ± 0.0077` | `0.3040` (`0.3029`) | `0.8457` | `0.2781` (`0.2777`) |
| **Pair 1: `EEG-ViT 256 Hz + Ent`** | **`B1` (B)** | `5, 3, 4` | `57.14 ± 11.66%` | `0.3724 ± 0.0463` | **`2.94 ± 1.18%`** | `0.8764 ± 0.0081` | `0.2913` (`0.2902`) | `0.8271` | `0.2783` (`0.2780`) |
| **Pair 2: `EEG-ViT 128 Hz + Ent`** | `SR1_A` (A) | `5, 4, 5` | `66.67 ± 6.73%` | `0.4087 ± 0.0222` | `3.83 ± 0.60%` | `0.8859 ± 0.0158` | `0.3381` (`0.3368`) | `0.8451` | `0.3083` (`0.3081`) |
| **Pair 2: `EEG-ViT 128 Hz + Ent`** | **`B2` (B)** | `5, 3, 4` | `57.14 ± 11.66%` | **`0.3542 ± 0.0222`** | `3.65 ± 1.39%` | `0.8822 ± 0.0079` | `0.3083` (`0.3071`) | **`0.8598`** | `0.2817` (`0.2815`) |
| **Pair 3: `CNN–TCN 128 Hz 5B`** *(3-factor)* | `ABL3_A` (A) | `6, 5, 2` | `61.90 ± 24.28%` | `0.2816 ± 0.0715` | `5.19 ± 0.78%` | `0.8437 ± 0.0067` | `0.2534` (`0.2520`) | `0.8320` | `0.2462` (`0.2458`) |
| **Pair 3: `CNN–TCN 128 Hz 5B`** *(3-factor)* | **`B3` (B)** | **`4, 4, 4`** | `57.14 ± 0.00%` | `0.4087 ± 0.0222` | `5.37 ± 0.84%` | `0.8357 ± 0.0109` | `0.2447` (`0.2435`) | `0.8262` | `0.2357` (`0.2354`) |

- **Đối chứng đồng biên độ (`seed=42`, `5/5` folds):** `B2_minphase_fir` (`5,073` taps) vs `B2` (`6` SOS IIR) cùng bắt `5/7` (`71.43%`), `FAR/h = 0.3270` vs `0.3542`, nhưng **SOS IIR vượt trội trên toàn bộ chỉ số xếp hạng** (`Mean Fold AP 0.3620` vs `0.2942`, `OOF AP 0.3333` vs `0.2964`, `TIW 5.41%` vs `5.90%`).

### 3.3 Stage-2 Streaming (`P06-G`), Ngưỡng Trực Tuyến (`P06-H`) & Walk-Forward (`P06-J`)

| Cấu hình (`seed=42`, `APT`) | Phạm vi & Số cơn đánh giá | `TP` (`Sens %`, `95% CI`) | `FA` (`FAR/h`) | `TIW %` | Med `WT (s)` | Snyder `p_Pois` | Mean Fold `ROC` | Mean Fold `AP` (`Trap PR`) | OOF `AP` (`Trap PR`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B2_S2`** (`128 Hz` ViT, 0-Ent, EWMA) | `A1` `5/5` (`7` cơn, `36.70 h`) | **`7/7` (`100%`, `[59.0, 100]`)** | **`21` (`0.5722`)** | `2.95%` | `952.0` | `4.81e-5` | `0.8533` | `0.3153` (`0.3139`) | `0.3127` (`0.3123`) |
| **`B2_S2` (`dev_pooled` APT)** | `A1` `5/5` (`7` cơn, `36.70 h`) | `5/7` (`71.43%`, `[29.0, 96.3]`) | **`8` (`0.2180`)** | **`0.64%`** | — | `1.76e-4` | `0.8533` | `0.3153` (`0.3139`) | `0.3127` (`0.3123`) |
| **`B3_S2`** (`128 Hz` 5B Causal TCN+EWMA) | `A1` `5/5` (`7` cơn, `36.70 h`) | `4/7` (`57.14%`, `[18.4, 90.1]`) | `14` (`0.3815`) | `2.94%` | `361.0` | `0.0183` | `0.8090` | `0.2340` (`0.2327`) | `0.2289` (`0.2286`) |
| **`WF_B2`** (Walk-Forward, `0.0 h` leak) | `3` bước tương lai (**`3/7` cơn**, `22.90 h`) | `3/3` (`100%`, `[29.2, 100]`) | `19` (`0.8296`) | `11.73%` | `787.0` | `0.0360` | `0.7076` | `0.2960` (`0.2949`) | `0.2768` (`0.2761`) |
| **`WF_B3`** (Walk-Forward, `0.0 h` leak) | `3` bước tương lai (**`3/7` cơn**, `22.90 h`) | `3/3` (`100%`, `[29.2, 100]`) | `26` (`1.1352`) | `38.50%` | `947.0` | `0.0753` | `0.6315` | `0.1726` (`0.1715`) | `0.0834` (`0.0831`) |

- **Ngưỡng thích ứng quá khứ `PastOnlyAdaptiveThresholdController` (`P06-H`):** Đạt `7/7` trên cả `5/5` bộ thử (`B1, B2, B2_S2, B3, B3_S2`), nhưng đẩy báo động giả lên **`1.008–1.526 FA/h`** (`TIW = 16.07%–25.61%`), vượt gấp `2–3×` mức cho phép nên **không dùng làm ngưỡng chính**.

---

## 4. Phân Biệt Rạch Ròi `APT` vs `Strict LTT` vs `Heuristic LTT`

| Phương pháp chọn ngưỡng | Cơ chế toán học | Kết quả thực nghiệm trên toàn bộ `chb01` (Phase 05–06) | Trạng thái bảo chứng thống kê |
| :--- | :--- | :--- | :--- |
| **`APT` (`Adaptive Percentile Thresholding`)** | Lấy phân vị thực nghiệm `97%` (`interictal_fa_pct = 3.0%`) trên tập `calibration` interictal, giữ tách biệt với `fp_thr_on = 0.50` / `fp_thr_off = 0.25`. | Hoạt động ổn định trên 100% các fold (`M4_A1`, `SR1`, `ABL3`, `B1`–`B3`, `B2_S2`, `B3_S2`). | **Không có bảo chứng FWER mẫu hữu hạn** (ngưỡng thực nghiệm). |
| **`Strict LTT` (`alpha=0.03, delta=0.10`)** | Kiểm định tuần tự cố định (*Fixed Sequence Testing*, `Angelopoulos et al. 2025`) trên các khối độc lập `900 s`; đòi hỏi tối thiểu **`B_min = 76` khối độc lập** (`(1 - 0.03)^76 = 0.0988 <= 0.10`). | **Từ chối an toàn `100%` số fold** (`0/7` TP, `0` FA, `thr = inf`, trạng thái `LTT_ABSTAINED_NO_CERTIFIED_THRESHOLD`) trên cả `67` fold Phase 05, `40` fold Phase 05.1 và `110+` fold Phase 06. | **Fail-closed trung thực:** Từ chối cấp chứng nhận giả vì `chb01` chỉ có `~24–33` khối `15 phút` có tương quan thời gian (`p_0 = 0.97^32 = 0.377 > 0.10`). |
| **`Heuristic LTT` (`allow_heuristic_fallback=True`)** | Cho phép bỏ cổng kiểm tra tương quan tự hồi quy nhưng vẫn giữ kiểm định mức ý nghĩa trên khối `900 s`. | **Vẫn từ chối `100%` (`0/7`)** trên `chb01` do thiếu số khối mẫu tối thiểu `B_min = 76`; ngay cả khi cưỡng ép cửa sổ trượt nhỏ hơn sẽ mang nhãn `LTT_HEURISTIC_NO_FORMAL_RISK_GUARANTEE`. | **Không có bảo chứng chính thức** (chỉ dùng chẩn đoán). |

---

## 5. Đối Chứng Độc Lập Phase 06.1: Trọng Số, Path A (Cache) vs Path B (Raw `.edf` No-Oracle Streaming) & Phục Hồi Drive

Toàn bộ `4` kịch bản kiểm chứng thực tế đã chạy hoàn chỉnh trên **Google Colab CPU (`Intel Xeon @ 2.20 GHz`, `12.671 GiB` RAM, `PyTorch 2.14.1+cpu`, `0` GPU CU)** tại commit ghim **`152ebf46cc38d7fb99240022332a30a68825af3d`** sử dụng **`42/42` tệp `.edf` gốc** (`0` fallback Layer-1, `threshold_adjusted_for_test = False`):

### 5.1 Tái lập độc lập từ trọng số `best_inner_val.pt` (`--action verify-trained-headline`)
Nguồn: [`p06_1_b2_s2_and_b3_weight_verification.json`](../artifacts/phase06_1/p06_1_b2_s2_and_b3_weight_verification.json):
- **`B2_S2` (`seed=42`, `5/5` folds, Xeon CPU vs `Tesla T4` `predictions.npz`):** `all_window_ids_exact = True`, `max_abs_logit_diff = 7.269e-4`, `max_abs_prob_diff = 7.117e-5`; tái khớp trọn `9/9` chỉ số (`TP = 7/7 = 100.0%`, `FA = 21`, `interictal = 36.7014 h`, `FAR/h = 0.572185`, `Mean Fold ROC-AUC = 0.853320`, `Mean Fold AP = 0.315316`, `Mean Fold Trap PR-AUC = 0.313948`, `Median WT = 952.0 s`, `Min WT = 66.0 s`; `Strict/Heuristic LTT = 0/7 ABSTAINED`).
- **`B3` (`seed=42`, `5/5` folds):** `all_window_ids_exact = True`, `max_abs_logit_diff = 1.526e-5`, `max_abs_prob_diff = 1.639e-6`; tái khớp trọn `9/9` chỉ số (`TP = 4/7 = 57.14%`, `FA = 16`, `FAR/h = 0.435951`, `Mean Fold ROC-AUC = 0.844788`, `Mean Fold AP = 0.251189`, `Mean Fold Trap PR-AUC = 0.250042`, `Median WT = 704.0 s`, `Min WT = 292.0 s`).

### 5.2 Tương đương Path A (Causal Cache) vs Path B (Raw `.edf` No-Oracle Streaming, `13/13` Điểm Kiểm Tra)
Nguồn: [`p06_1_cache_vs_raw_streaming_equivalence.json`](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json) & hình trực quan [`fig01_b2_s2_trained_streaming_vs_cache_replay.png`](../artifacts/phase06_1/figures/fig01_b2_s2_trained_streaming_vs_cache_replay.png) (`28,887` cửa sổ đối khớp vs `29,155` bước *streaming* không cắt *ictal/postictal*; *lưu ý minh bạch về chú thích hình*: đường `Firing Power` trên Panel 3 được tính đúng bằng cửa sổ `60 s / 5 s = 12` bước với `6` bước dương đạt ngưỡng bật `tau_on = 0.50`, dù nhãn chú thích vẽ trên hình ghi rút gọn `"6-step window"`):

| Chỉ số / Bất biến (`A1` `seed=42`, `5/5` Folds, `42` Raw EDFs) | `B2_S2` Path A (Cache) | `B2_S2` Path B (Raw `.edf` Stream) | `B3` Path A (Cache) | `B3` Path B (Raw `.edf` Stream) |
| :--- | :---: | :---: | :---: | :---: |
| **Độ nhạy sự kiện (`TP / 7`)** | **`7 / 7` (`100.00%`)** | **`7 / 7` (`100.00%`)** | **`4 / 7` (`57.14%`)** | **`4 / 7` (`57.14%`)** |
| **Số đợt báo động giả (`FA`) & `FAR/h`** | **`21` (`0.572185`)** | **`21` (`0.572185`)** | **`16` (`0.435951`)** | **`16` (`0.435951`)** |
| **Tỷ lệ thời gian cảnh báo (`TIW` interictal)** | `2.95%` (`0.029480`) | **`2.78%` (`0.027815`)** | `4.58%` (`0.045828`) | **`4.05%` (`0.040454`)** |
| **Median / Min Warning Time (`s`)** | **`952.0 / 66.0`** | **`952.0 / 66.0`** | **`704.0 / 292.0`** | **`704.0 / 292.0`** |
| **Mean Fold `ROC-AUC` / `AP` / `Trap PR-AUC`** | `0.853319 / 0.315316 / 0.313949` | `0.853320 / 0.315316 / 0.313948` | `0.844788 / 0.251189 / 0.250042` | `0.844788 / 0.251189 / 0.250042` |
| **Pooled OOF `AP` / `ROC-AUC`** | `0.312659 / 0.837056` | `0.312661 / 0.837056` | `0.239914 / 0.830217` | `0.239914 / 0.830217` |
| **Sai lệch tensor (`Pre / Post-seizure`)** | — | **`0.0 / 0.0` (bit-exact)** | — | **`0.0 / 0.0` (bit-exact)** |
| **Sai lệch logit / score (`Pre / Post`)** | — | `2.86e-6 / 3.82e-6` (`<= 1.90e-7`) | — | `7.63e-6 / 4.77e-6` (`<= 4.71e-7`) |

- **Nguyên nhân chính xác của chênh lệch `TIW` nhỏ (`2.95% -> 2.78%` trên `B2_S2`, `4.58% -> 4.05%` trên `B3`, giữ nguyên 100% `TP`, `FA` và `WT`):** Trên cả `28,887` cửa sổ đối khớp (trước và sau cơn), tensor đầu vào và `Firing Power` khớp bit-exact (`0.0`). Toàn bộ thời điểm bật cảnh báo trên Folds `0, 1, 2, 4` khớp tuyệt đối `0.0 s`. Duy nhất tại **Fold 3 (ngay sau cơn `chb01_evt_06` trong `chb01_21.edf`, `onset = 71,779 s`, `offset = 71,872 s`)**, việc Path A cắt bỏ đoạn *ictal/postictal* (`71,779..71,992 s`) trước khi chạy `DecoupledAlarmPolicy` tạo khoảng ngắt `> 7.5 s` làm xóa sớm đồng hồ trơ `900 s` của đợt cảnh báo trước cơn (`71,487 s`), khiến Path A báo sớm hơn ở `72,077 s` & `73,237 s` (`B2_S2`), trong khi Path B không dùng nhãn tiên tri mang trọn vùng trơ `900 s` đi qua cơn tự nhiên và chỉ bật lại ở `72,812 s` & `73,787 s` — làm giảm nhẹ `TIW` liên cơn mà không đổi `TP` hay `FA`.

### 5.3 Kiểm chứng Notebook sống & Khôi phục nguội hoàn toàn từ Google Drive
- **Thực thi [`colab/06_branch_b_causal_streaming.ipynb`](../colab/06_branch_b_causal_streaming.ipynb) (`8/8` lượt `PASS`, `319.99 s`):** [`p06_1_notebook_workflow_verification.json`](../artifacts/phase06_1/p06_1_notebook_workflow_verification.json) xác nhận `compare_matched_a_vs_b` (`4/4` lượt `PASS`), `TRAINED_MODEL_REPLAY` (`predictive_claims_valid = True`), `ENGINEERING_BENCHMARK_RANDOM_INIT` (`predictive_claims_valid = False`), `inference_only` và `evaluate_only` đều `PASS`, đồng thời ghi trung thực `"NOT_RUN"` cho `build_cache` và `train_or_resume`.
- **Khôi phục nguội xóa sạch ổ đĩa cục bộ (`shutil.rmtree`) chỉ từ Google Drive (`PASS`):** [`p06_1_drive_only_checkpoint_restore_receipt.json`](../artifacts/phase06_1/p06_1_drive_only_checkpoint_restore_receipt.json) xác nhận cả **Training** (`B2_S2`, `max_abs_param_diff = 0.0`, `train/val_loss_diff = 0.0`) lẫn **Streaming `v6.1.0` `StreamGenerationCheckpointManager`** (`120 s` `chb01_03.edf`, `max_abs_logit/score/fp_diff = 0.0` sau khi xóa ổ đĩa và `0.0` sau khi cố ý cắt hỏng thế hệ `gen_2` còn `64 B` để tự động lùi về `gen_1`).
