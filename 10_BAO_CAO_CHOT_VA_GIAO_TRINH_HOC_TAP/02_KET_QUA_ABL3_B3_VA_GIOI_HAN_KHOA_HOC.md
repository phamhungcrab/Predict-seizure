# 02. Kết quả Thực nghiệm `ABL3` vs `B3` & Giới hạn Khoa học

Tài liệu này tổng hợp toàn bộ kết quả định lượng đã kiểm chứng độc lập cho cặp mô hình **`CNN–TCN` Temporal-Only (`128.097` tham số, `128 Hz`, `5` băng tần)** trên `CHB-MIT / chb01` (giao thức `A1`, `5/5` fold, `7` cơn động kinh vật lý, `36,7014 giờ` phơi nhiễm interictal), đồng thời trình bày trung thực các giới hạn thống kê và lâm sàng.

Mọi con số đều trích trực tiếp từ các biên bản JSON đóng băng trong repository:
- [artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json](../artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json)
- [artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json)
- [artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json)

---

## 1. Bảng so sánh chính `ABL3` (Branch A) vs `B3` (Branch B) — `seed = 42` và Đa seed (`42, 123, 2026`)

### 1.1. Kết quả từng seed đơn lẻ và Chuyển giao Zero-Shot (`APT`)

| Cấu hình thí nghiệm | Seed | `TP / 7` (`Sens %`) | `Clopper–Pearson 95% CI` | `FA` (`FAR/h`) | `TIW` interictal | `WT` Trung vị / Tối thiểu (`s`) | Mean Fold `ROC-AUC` | Mean Fold `Trap PR-AUC` | Mean Fold `AP` | Pooled OOF `AP` | Snyder Poisson `p` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ABL3` (Branch A offline)** | **`42`** | **`6/7` (`85,71%`)** | `[42,13%; 99,64%]` | `14` (`0,381457`) | `4,22%` | `277,0 / 76,0` | `0,842198` | `0,254846` | `0,256338` | `0,248322` | `0,000136` |
| `ABL3` (Branch A offline) | `123` | `5/7` (`71,43%`) | `[29,04%; 96,33%]` | `8` (`0,217975`) | `6,15%` | `815,0 / 202,0` | `0,836335` | `0,241923` | `0,243148` | `0,247638` | `0,000176` |
| `ABL3` (Branch A offline) | `2026` | `2/7` (`28,57%`) | `[3,67%; 70,96%]` | `9` (`0,245222`) | `5,21%` | `816,0 / 292,0` | `0,852512` | `0,259318` | `0,260705` | `0,242581` | `0,179590` *(không vượt ngẫu nhiên)* |
| **Zero-Shot `ABL3_A → B3`** *(không retrain)* | `42` | `6/7` (`85,71%`) | `[42,13%; 99,64%]` | `15` (`0,408704`) | `2,93%` | `1161,5 / 857,0` | `0,849837` | `0,312272` | `0,313660` | `0,323034` | `0,000197` |
| **`B3` (Branch B causal, Path A Cache)** | **`42`** | **`4/7` (`57,14%`)** | `[18,41%; 90,10%]` | `16` (`0,435951`) | `4,58%` | `704,0 / 292,0` | `0,844788` | `0,250042` | `0,251189` | `0,239914` | `0,027923` |
| **`B3` (Branch B causal, Path B Raw-EDF)** | **`42`** | **`4/7` (`57,14%`)** | `[18,41%; 90,10%]` | `16` (`0,435951`) | **`4,05%`** | `704,0 / 292,0` | `0,844788` | `0,250042` | `0,251189` | `0,239914` | `0,027923` |
| `B3` (Branch B causal, Path A Cache) | `123` | `4/7` (`57,14%`) | `[18,41%; 90,10%]` | `14` (`0,381457`) | `5,01%` | `913,5 / 292,0` | `0,820376` | `0,223209` | `0,224408` | `0,218298` | `0,018280` |
| `B3` (Branch B causal, Path A Cache) | `2026` | `4/7` (`57,14%`) | `[18,41%; 90,10%]` | `15` (`0,408704`) | `6,54%` | `934,5 / 292,0` | `0,841806` | `0,257188` | `0,258560` | `0,248770` | `0,022793` |

### 1.2. Tổng hợp Độ bền 3-Seed (`42, 123, 2026`, độ lệch chuẩn tổng thể `ddof = 0`)

| Chỉ số (`APT`, 3-seed) | `ABL3` (Branch A — Offline) | `B3` (Branch B — Causal) | Diễn giải kỹ thuật |
|---|---:|---:|---|
| `TP / 7` từng seed | `[6, 5, 2]` | `[4, 4, 4]` | `ABL3` nhạy cảm mạnh với seed khi ngưỡng `APT` cắt gần vùng phân bố chuyển tiếp (`seed 2026` tụt xuống `2/7`); `B3` giữ ổn định `4/7` trên cả 3 seed. |
| Event Sensitivity (`mean ± std`) | `61,90 ± 24,28%` | `57,14 ± 0,00%` | Chênh lệch trung bình 3-seed chỉ `-4,76%`, nhỏ hơn rất nhiều so với nhìn riêng `seed = 42` (`-28,57%`). |
| `FAR/h` (`mean ± std`) | `0,2816 ± 0,0715` | `0,4087 ± 0,0222` | Cả hai đều giữ dưới mức trần `0,50/h`, song `B3` có `FAR/h` cao hơn `+0,127/h`. |
| `TIW` interictal (`mean ± std`) | `5,19 ± 0,78%` | `5,37 ± 0,84%` | Tỷ lệ thời gian báo động giả gần như tương đương (`~5,2–5,4%`). |
| Mean Fold `ROC-AUC` (`mean ± std`) | `0,8437 ± 0,0067` | `0,8357 ± 0,0109` | Năng lực phân tách tổng thể gần như bảo toàn khi bỏ hoàn toàn look-ahead `+6,6016 s` (`Δ = -0,0080`). |
| Mean Fold `AP` (`mean ± std`) | `0,2534 ± 0,0075` | `0,2447 ± 0,0147` | Chênh lệch nhỏ (`Δ = -0,0087`), khẳng định mô hình học đặc trưng sinh lý thật chứ không sống dựa vào rò rỉ tương lai. |
| Pooled OOF `AP` (`mean ± std`) | `0,2462 ± 0,0026` | `0,2357 ± 0,0128` | Chỉ số tham khảo phụ khi gộp score 5 fold (`score_scale_heterogeneity_warning`). |

### 1.3. Chi tiết từng cơn động kinh (`seed = 42`, `7` sự kiện)

| Event ID | Fold | Tệp chứa cơn | `ABL3` (`seed = 42`) | `B3` (`seed = 42`, Path A & Path B) |
|---|---:|---|---|---|
| `chb01_evt_01` | 0 | `chb01_03.edf` | **`TP`** (`WT = 76 s`) | **`TP`** (`WT = 1041 s`) |
| `chb01_evt_02` | 0 | `chb01_04.edf` | **`TP`** (`WT = 262 s`) | **`TP`** (`WT = 367 s`) |
| `chb01_evt_03` | 1 | `chb01_15.edf` | `FN_MISS` | `FN_MISS` |
| `chb01_evt_04` | 1 | `chb01_16.edf` | **`TP`** (`WT = 1797 s`) | `FN_MISS` |
| `chb01_evt_05` | 2 | `chb01_18.edf` | **`TP`** (`WT = 1610 s`) | **`TP`** (`WT = 1742 s`) |
| `chb01_evt_06` | 3 | `chb01_21.edf` | **`TP`** (`WT = 292 s`) | **`TP`** (`WT = 292 s`) |
| `chb01_evt_07` | 4 | `chb01_26.edf` | **`TP`** (`WT = 137 s`) | `FN_MISS` |

> **Nhận xét quan trọng từ thí nghiệm Zero-Shot `ABL3_A → B3`:** Khi lấy trực tiếp trọng số `ABL3` (`seed = 42`) áp lên dữ liệu đầu vào nhân quả `B3` mà **không huấn luyện lại**, hiệu năng không hề sụp đổ mà còn đạt **`6/7` (`85,71%`)**, `Mean Fold AP = 0,3137`, `ROC-AUC = 0,8498`, `TIW = 2,93%`. Điều này chứng minh `CNN–TCN` đã học biểu diễn đa băng tần ổn định với dịch pha nhân quả; phần suy giảm `6/7 → 4/7` của `B3` (`seed = 42`) chủ yếu đến từ phương sai tối ưu hóa và ngưỡng cắt `APT` trên tập ít cơn (`Fold 1` có `0` báo động ở `B3 seed = 42`).

---

## 2. Chứng minh Tương đương Bit-Exact `Path A` (Cache) vs `Path B` (Streaming 42 Raw EDF Không Oracle) cho `B3`

Để chứng minh rằng kết quả báo cáo trên cache tiền xử lý (`Path A`) phản ánh **chính xác tuyệt đối** hành vi của hệ thống chạy streaming trực tiếp từ `42` tệp `.edf` thô không hề dùng nhãn tương lai hay nhãn `ictal/postictal` (`Path B`), Phase 06.1 đã kiểm định toàn bộ **13 chốt kiểm tra (`checkpoints_1_to_13`)** trên cả 5 fold của `B3` (`seed = 42`) trong [artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json):

| Fold | Cửa sổ khớp (`Path A` / `Path B` tổng) | Sai số tensor `X_multiband` (Checkpoint 05) | Sai số tối đa raw logit (Checkpoint 09) | Sai số tối đa score sau `T` (Checkpoint 10) | `T` (`inner_val`) / Ngưỡng `APT` | Số alarm onset khớp nhau | Ghi chú khác biệt ngữ nghĩa không-oracle |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `5.806 / 5.871` | **`0,0`** | `4,768e-6` | `2,866e-7` | `1,0906 / 0,5239` | `8 / 8` (trùng 100%) | Không khác biệt alarm |
| 1 | `7.120 / 7.190` | **`0,0`** | `3,815e-6` | `2,934e-7` | `0,9576 / 0,4495` | `0 / 0` (trùng 100%) | Không khác biệt alarm |
| 2 | `5.709 / 5.752` | **`0,0`** | `3,815e-6` | `2,309e-7` | `2,5966 / 0,4509` | `6 / 6` (trùng 100%) | Không khác biệt alarm |
| 3 | `5.520 / 5.564` | **`0,0`** | `3,815e-6` | `4,707e-7` | `0,7644 / 0,0858` | `7 / 8` (`72027 s` → `72737 s`) | **Giải thích cơ chế tự nhiên bên dưới** |
| 4 | `4.732 / 4.778` | **`0,0`** | `7,629e-6` | `2,615e-7` | `1,9984 / 0,5857` | `1 / 1` (trùng 100%) | Không khác biệt alarm |
| **Tổng** | **`28.887 / 29.155`** | **`0,0` (bit-exact)** | **`<= 7,629e-6`** | **`<= 4,707e-7`** | — | **Trùng 100% `TP (4/7)`, `FA (16)`, `FAR/h`, `WT`** | **`TIW` giảm từ `4,58%` xuống `4,05%`** |

### Giải thích chính xác sai khác duy nhất về `TIW` ở Fold 3 (`4,58% → 4,05%`)

Trên Fold 3, sự kiện **`chb01_evt_06`** nằm trong **`chb01_21.edf`** (`onset = 71.779 s`, `offset = 71.872 s`):
- Ở **`Path A` (Cache đánh giá):** Việc cắt bỏ nhãn `ictal`/`postictal` tạo ra một khoảng trống nhân tạo `> 7,5 s` ngay sau cơn, làm `DecoupledAlarmPolicy` **reset sớm** bộ đếm trơ `900 s` và cho phép một đợt báo động giả bùng phát ngay tại `72.027 s`.
- Ở **`Path B` (Streaming không oracle):** Hệ thống chạy liên tục không biết cơn xảy ra lúc nào nên trạng thái trơ `900 s` sau đợt cảnh báo đúng (`71.487 s`) vẫn **kế thừa tự nhiên** xuyên qua `evt_06`, đẩy thời điểm báo động giả sau đó lùi xuống `72.737 s`. Kết quả là số cơn bắt được (`TP = 4/7`), tổng số báo động giả (`FA = 16`), `FAR/h = 0,435951` và toàn bộ `Warning Time` đều giữ nguyên 100%, trong khi tổng thời gian báo động giả `TIW` thực tế còn **giảm từ `4,58%` xuống `4,05%`**.

### Độ trễ suy luận thời gian thực (`batch_size = 1`, `B3`)

Theo đo kiểm `P06-I` (lưu tại nhánh lưu trữ `v1.0-full-research-phase01-06.1`): ở chế độ streaming thực từng cửa sổ `batch_size = 1`, `B3` đạt độ trễ trung vị / p99 là **`18,22 ms / 29,17 ms`** trên Colab `Tesla T4` (`VRAM <= 11,28 MiB`), **`36,13 ms / 56,06 ms`** trên Colab CPU và **`30,39 ms / 44,72 ms`** trên Windows CPU — với **`0` lần lỡ hạn (deadline miss)** so với chu kỳ cập nhật `5.000 ms` (`< 1,2%` ngân sách thời gian).

---

## 3. Phân tích `TemperatureScaling + APT` so với `Strict LTT` (`0/7` Abstention)

Một kết quả khoa học quan trọng của công trình là việc **không ép buộc** phương pháp thống kê phát tín hiệu khi giả thuyết lý thuyết bị vi phạm:

- **`TemperatureScaling + APT`:** Dùng trên mọi bảng kết quả chính. Dù mang lại điểm vận hành thực tế (`ABL3`: `6/7`, `FAR/h = 0,381`; `B3`: `4/7`, `FAR/h = 0,436`), `APT` chỉ là quy tắc bách phân vị thực nghiệm (`97th percentile`) — **không có bảo chứng kiểm soát sai số xác suất hữu hạn mẫu (finite-sample FWER guarantee)** khi phân phối EEG trôi theo chu kỳ thức–ngủ.
- **`Strict LTT` (và cả `ltt_heuristic` ở cấu hình hiện tại):** Đạt **`0/7` (`ABSTAINED`, `FA = 0`)** trên toàn bộ 5 fold và cả 3 seed của cả `ABL3` và `B3`. Lý do hoàn toàn mang tính toán học: với mức rủi ro mục tiêu $\alpha = 0,03$ và sai số FWER $\delta = 0,10$, để kiểm định nhị thức chính xác (`exact_binomial_tail`) có thể bác bỏ giả thuyết không ngay cả khi quan sát **0 lần vi phạm**, số block interictal độc lập tối thiểu phải thỏa mãn $(1 - \alpha)^B \le \delta \implies B_{\min} = \lceil \ln(0,10) / \ln(0,97) \rceil = \mathbf{76}$ block. Trong khi đó, mỗi fold `calibration` của `chb01` chỉ có khoảng **`24–33` block `15 phút`** (thiếu hơn một nửa cỡ mẫu tối thiểu), đồng thời chuỗi EEG dọc trên một bệnh nhân vi phạm giả định hoán đổi (exchangeability). Việc `Strict LTT` chủ động từ chối ra ngưỡng (`ABSTAINED`) là hành vi khoa học đúng đắn, ngăn chặn "chứng nhận giả".

---

## 4. Đối chiếu trung thực với 5 Chỉ tiêu Mục tiêu trong `DOCX`

Bảng dưới đây đối chiếu trực diện kết quả `seed = 42` (`APT`) với 5 ngưỡng tham khảo nêu trong tài liệu đặt bài `EEG_seizure_prediction_tai_lieu_trao_đổi.docx`:

| Chỉ tiêu mục tiêu (`DOCX`) | Ngưỡng kỳ vọng | `ABL3` (`seed = 42`) | Đạt? | `B3` (`seed = 42`, Path B) | Đạt? |
|---|---:|---:|:---:|---:|:---:|
| Mean Fold `ROC-AUC` | `>= 0,75` | `0,842198` | Đạt | `0,844788` | Đạt |
| Mean Fold `PR-AUC` / `AP` | `>= 0,50` | `0,254846` (`AP 0,256338`) | **Chưa đạt** | `0,250042` (`AP 0,251189`) | **Chưa đạt** |
| Event Sensitivity (`TP/7`) | `>= 80%` | `85,71%` (`6/7`) | Đạt *(nhưng 3-seed: `61,90%`)* | `57,14%` (`4/7`) | **Chưa đạt** |
| `FAR/h` | `<= 0,50 / h` | `0,381457 / h` | Đạt | `0,435951 / h` | Đạt |
| Median `Warning Time` | `>= 120 s` | `277,0 s` *(min `76 s`)* | Đạt | `704,0 s` *(min `292 s`)* | Đạt |
| **Phán quyết đồng thời cả 5 tiêu chí** | **5/5** | **`4/5` → `NOT_FULLY_ACHIEVED`** | — | **`3/5` → `NOT_FULLY_ACHIEVED`** | — |

---

## 5. Các giới hạn khoa học còn tồn tại (Trình bày rõ khi bảo vệ đồ án)

1. **Cỡ mẫu cực nhỏ của một bệnh nhân (`N = 1` bệnh nhân, `7` cơn động kinh vật lý):** Khoảng tin cậy `Clopper–Pearson 95%` rất rộng (`[42,1%; 99,6%]` với `6/7` và `[18,4%; 90,1%]` với `4/7`); chỉ thay đổi kết quả của `1` cơn động kinh đã làm Sensitivity nhảy `±14,29%`. Không thể suy rộng hiệu năng này sang bệnh nhân khác (`chb02..chb24`) nếu chưa mở rộng đánh giá đa bệnh nhân.
2. **Khoảng cách `PR-AUC ~ 0,25` so với `0,50`:** Với tỷ lệ cửa sổ dương tự nhiên chỉ `8,26%` (`2.378 / 28.803`) và nhiều đoạn nhiễu cơ/giấc ngủ interictal giống sóng tiền cơn, hàm mất mát hiện tại tối ưu cận trên `ROC-AUC` chưa đủ để kéo đỉnh Precision lên mức `>= 0,50`.
3. **Biến động giữa các seed trên `ABL3` (`[6, 5, 2]` trên `7` cơn):** Cho thấy việc chỉ báo cáo một seed duy nhất (`seed = 42`) có thể tạo cảm giác lạc quan quá mức; công bố đầy đủ cả 3 seed (`42, 123, 2026`) là bắt buộc để đảm bảo liêm chính khoa học.
4. **Hồi cứu theo cụm (`A1` cross-validation) chưa phải triển khai tiền cứu theo thời gian thực (`prospective`):** Trong `A1`, các fold `0, 1, 2, 3` dùng các cơn ở tương lai trong `fit_train` để dự đoán cơn ở quá khứ trong `outer_test`. Đánh giá tiền cứu nghiêm ngặt (chỉ train trên quá khứ, test trên tương lai) đòi hỏi số lượng cơn nhiều hơn và chuỗi ghi dài nhiều ngày liên tục (ví dụ dữ liệu iEEG dài hạn).
5. **Giới hạn phần mềm kiểm chứng notebook mới:** 3 notebook Colab tinh gọn (`01`, `02`, `03`) mang nhãn `STATIC_CHECKED_NOT_EXECUTED`; khi bảo vệ đồ án hoặc nghiệm thu cá nhân, người dùng nên chạy ít nhất `MODE = "VERIFY_WEIGHTS"` (hoặc `RETRAIN_FROM_SCRATCH`) trên Colab để sinh biên bản thực thi cá nhân trong `EEG_Research/personal_verification/`.

---

*Tiếp theo:* Học toàn bộ lý thuyết nền tảng, đọc hiểu từng cell của 3 notebook Colab và luyện bộ câu hỏi phản biện tại [03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md](03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md).
