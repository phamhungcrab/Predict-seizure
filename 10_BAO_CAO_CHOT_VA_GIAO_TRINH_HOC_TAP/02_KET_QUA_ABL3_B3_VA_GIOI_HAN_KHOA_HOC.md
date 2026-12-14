# 02. Kết quả Thực nghiệm `ABL3` vs `B3` & Giới hạn Khoa học

Tài liệu này trình bày kết quả định lượng của hai cấu hình **`Multi-Scale CNN–TCN` Temporal-Only (`128.097` tham số, `128 Hz`, `5` băng tần, `use_entropy = False`)** trên bệnh nhân **`CHB-MIT / chb01`** (giao thức `A1` 5-fold, `7` cơn động kinh vật lý, `36,7014 giờ` phơi nhiễm interictal), kèm phân tích độ bền đa seed, kiểm chứng tương đương streaming và các giới hạn thống kê.

---

## 1. Kết quả Thực nghiệm Chính thức (`14/12/2026`, `SEED = 42`, Giao thức `A1`)

### 1.1. Bảng đối chiếu trực tiếp `ABL3` (Nhánh A — Offline) và `B3` (Nhánh B — Causal)

Kết quả thực nghiệm chính thức dưới đây được huấn luyện mới hoàn toàn (`5/5` folds, `SEED = 42`) và đánh giá trên Google Colab GPU `Tesla T4` ngày `14/12/2026`, lưu nguyên vẹn kèm mã băm `SHA-256` trên Google Drive tại:
- **Nhánh A (`ABL3`):** `EEG_Research/personal_verification/ABL3_seed42/run_20261214_074252`
- **Nhánh B (`B3`):** `EEG_Research/personal_verification/B3_seed42/run_20261214_094802`

| Chỉ số đánh giá (`APT`) | Nhánh A — `ABL3` (Offline) | Nhánh B — `B3` (Causal) | Chênh lệch (`B3 - ABL3`) |
|---|---:|---:|---:|
| **Event Sensitivity** | **`85,71%`** | **`57,14%`** | `-28,57%` |
| **True Positives (`TP / N`)** | **`6/7`** | **`4/7`** | `-2` cơn |
| **Khoảng tin cậy `Clopper–Pearson 95%`** | `[42,13%; 99,64%]` | `[18,41%; 90,10%]` | Giao nhau rộng do $N = 7$ |
| **False Alarms (`FA`)** | `14` | `16` | `+2` đợt |
| **`FAR/h` (`36,7014 giờ` interictal)** | `0,381457` | `0,435951` | `+0,054494 / h` |
| **Time in Warning (`TIW`)** | `0,041060` (`4,11%`) | `0,045828` (`4,58%`) | `+0,004768` |
| **Mean Fold `ROC-AUC`** | `0,842745` | `0,844788` | `+0,002043` |
| **Mean Fold `PR-AUC` (trapezoidal)** | `0,253208` | `0,250042` | `-0,003166` |
| **Mean Fold `AP` (Average Precision)** | `0,254444` | `0,251189` | `-0,003255` |
| **Median Warning Time** | `463,5 s` | `704,0 s` | `+240,5 s` |
| **Kiểm định `Snyder (2008)` Poisson `p`** | `0,000136` (`< 0,05`) | `0,027923` (`< 0,05`) | Cả hai có ý nghĩa thống kê |

### 1.2. Phân tích Bổ trợ Đa Seed (`42, 123, 2026`) và Chuyển giao Zero-Shot

Để đánh giá độ ổn định theo khởi tạo ngẫu nhiên và tách biệt tác động của dịch pha bộ lọc nhân quả khỏi phương sai tối ưu hóa, bảng dưới đây trích số liệu khảo sát 3-seed lưu trữ trong [artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json](../artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json) và [artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json) *(lưu ý: lần huấn luyện lại `ABL3` ngày `14/12/2026` tái lập đúng `6/7 = 85,71%` và `14 FA` với dao động dấu phẩy động rất nhỏ trên GPU `ROC-AUC: 0,8422 → 0,8427`, `Median WT: 277,0 s → 463,5 s`; riêng `B3` ngày `14/12/2026` khớp tuyệt đối cả 6 chữ số thập phân)*:

| Chỉ số (`APT`, khảo sát 3-seed `42, 123, 2026`, `ddof = 0`) | `ABL3` (Nhánh A — Offline) | `B3` (Nhánh B — Causal) | Diễn giải khoa học |
|---|---:|---:|---|
| `TP / 7` qua 3 seeds | `[6, 5, 2]` | `[4, 4, 4]` | `ABL3` dao động mạnh khi ngưỡng `APT` cắt gần vùng chuyển tiếp (`seed 2026` giảm còn `2/7`); `B3` giữ ổn định `4/7` trên cả 3 seeds. |
| Event Sensitivity (`mean ± std`) | `61,90 ± 24,28%` | `57,14 ± 0,00%` | Chênh lệch trung bình 3-seed chỉ `-4,76%`, nhỏ hơn nhiều so với quan sát đơn lẻ tại `seed = 42` (`-28,57%`). |
| `FAR/h` (`mean ± std`) | `0,2816 ± 0,0715` | `0,4087 ± 0,0222` | Cả hai đều duy trì dưới ngưỡng `0,50 / h`. |
| `TIW` interictal (`mean ± std`) | `5,19 ± 0,78%` | `5,37 ± 0,84%` | Tỷ lệ thời gian cảnh báo tương đương (`~5,2–5,4%`). |
| Mean Fold `ROC-AUC` (`mean ± std`) | `0,8437 ± 0,0067` | `0,8357 ± 0,0109` | Khả năng phân tách cửa sổ gần như được giữ nguyên khi bỏ hoàn toàn look-ahead `+6,6016 s` (`Δ = -0,0080`). |
| Mean Fold `AP` (`mean ± std`) | `0,2534 ± 0,0075` | `0,2447 ± 0,0147` | Chênh lệch rất nhỏ (`Δ = -0,0087`), cho thấy mô hình học đặc trưng tiền cơn thật chứ không phụ thuộc vào rò rỉ tương lai. |

> **Bằng chứng từ phép thử chuyển giao Zero-Shot (`ABL3 → B3`, không huấn luyện lại):** Khi áp trực tiếp trọng số `ABL3` (`seed = 42`) lên dữ liệu nhân quả `B3` ([artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json)), mô hình vẫn đạt **`6/7` (`85,71%`)**, `FA = 15` (`FAR/h = 0,4087`), `ROC-AUC = 0,8498`, `Mean Fold AP = 0,3137`. Điều này xác nhận biểu diễn 5 băng tần nhân quả bảo toàn tốt thông tin tiền cơn; khoảng cách `6/7 → 4/7` khi huấn luyện `B3` độc lập chủ yếu xuất phát từ phương sai tối ưu hóa và ngưỡng cắt rời rạc `APT` trên tập ít sự kiện (`Fold 1` ở `B3 seed = 42` không phát đợt báo động nào).

### 1.3. Chi tiết từng sự kiện động kinh của `B3` (`seed = 42`, `run_20261214_094802`)

| Event ID | Fold | Tệp EDF chứa cơn | Kết quả `B3` (`Path A` Cache & `Path B` Streaming) | Thời gian báo trước (`Warning Time`) |
|---|---:|---|---|---:|
| `chb01_evt_01` | 0 | `chb01_03.edf` | **`TP`** | `1.041,0 s` |
| `chb01_evt_02` | 0 | `chb01_04.edf` | **`TP`** | `367,0 s` |
| `chb01_evt_03` | 1 | `chb01_15.edf` | `FN_MISS` | — |
| `chb01_evt_04` | 1 | `chb01_16.edf` | `FN_MISS` | — |
| `chb01_evt_05` | 2 | `chb01_18.edf` | **`TP`** | `1.742,0 s` |
| `chb01_evt_06` | 3 | `chb01_21.edf` | **`TP`** | `292,0 s` |
| `chb01_evt_07` | 4 | `chb01_26.edf` | `FN_MISS` | — |

*(Trung vị `Warning Time` của 4 cơn dự đoán đúng trên `B3`: $\text{median}(292,\; 367,\; 1041,\; 1742) = (367 + 1041)/2 = \mathbf{704,0\text{ s}}$).*

---

## 2. Tương đương giữa Suy luận từ Cache (`Path A`) và Streaming 42 Tệp Raw EDF Không Oracle (`Path B`)

Để kiểm chứng kết quả đánh giá trên cache nhân quả (`Path A`) khớp với hệ thống chạy streaming tuần tự trực tiếp từ `42` tệp `.edf` thô không sử dụng nhãn tương lai (`Path B`), `13` điểm kiểm tra (`checkpoints_1_to_13`) đã được đối chiếu trên toàn bộ 5 folds của `B3` ([artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json)):

| Fold | Cửa sổ khớp (`Path A` / `Path B` tổng) | Sai số tensor `X_multiband` (Chốt 05) | Sai số tối đa raw logit (Chốt 09) | Sai số tối đa score sau `T` (Chốt 10) | `T` (`inner_val`) / Ngưỡng `APT` | Số alarm onset trùng khớp | Ghi chú vận hành không-oracle |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `5.806 / 5.871` | **`0,0`** | `4,768e-6` | `2,866e-7` | `1,0906 / 0,5239` | `8 / 8` (trùng 100%) | Không khác biệt cảnh báo |
| 1 | `7.120 / 7.190` | **`0,0`** | `3,815e-6` | `2,934e-7` | `0,9576 / 0,4495` | `0 / 0` (trùng 100%) | Không khác biệt cảnh báo |
| 2 | `5.709 / 5.752` | **`0,0`** | `3,815e-6` | `2,309e-7` | `2,5966 / 0,4509` | `6 / 6` (trùng 100%) | Không khác biệt cảnh báo |
| 3 | `5.520 / 5.564` | **`0,0`** | `3,815e-6` | `4,707e-7` | `0,7644 / 0,0858` | `7 / 8` (`72027 s` → `72737 s`) | Giải thích cơ chế trơ bên dưới |
| 4 | `4.732 / 4.778` | **`0,0`** | `7,629e-6` | `2,615e-7` | `1,9984 / 0,5857` | `1 / 1` (trùng 100%) | Không khác biệt cảnh báo |
| **Tổng** | **`28.887 / 29.155`** | **`0,0` (bit-exact)** | **`<= 7,629e-6`** | **`<= 4,707e-7`** | — | **Giữ nguyên `TP (4/7)`, `FA (16)`, `FAR/h`, `WT`** | **`TIW` giảm từ `4,58%` xuống `4,05%`** |

### Giải thích sự dịch chuyển `TIW` ở Fold 3 (`4,58% → 4,05%`)
Tại Fold 3 (`chb01_evt_06` trong `chb01_21.edf`, `onset = 71.779 s`, `offset = 71.872 s`):
- Ở **`Path A` (Cache đánh giá):** Các cửa sổ `ictal`/`postictal` bị loại bỏ trước khi chạy `DecoupledAlarmPolicy`, tạo ra bước nhảy thời gian `> 7,5 s` ngay sau cơn làm reset sớm thời gian trơ `900 s`, dẫn đến một báo động giả khởi phát sớm tại `72.027 s`.
- Ở **`Path B` (Streaming không oracle):** Hệ thống xử lý liên tục toàn bộ dòng tín hiệu mà không biết thời điểm cơn xảy ra, nên thời gian trơ `900 s` sau báo động đúng (`71.487 s`) được duy trì tự nhiên qua cơn, lùi báo động giả kế tiếp xuống `72.737 s`. Nhờ đó `TP = 4/7`, `FA = 16`, `FAR/h = 0,435951` và `Median WT = 704,0 s` giữ nguyên 100%, đồng thời `TIW` giảm xuống `4,05%`.

### Độ trễ xử lý thời gian thực (`batch_size = 1`, `B3`)
Khi xử lý từng cửa sổ đơn lẻ (`batch_size = 1`), `CausalStreamingEngine` với mô hình `B3` đạt độ trễ trung vị / p99 là **`18,22 ms / 29,17 ms`** trên Colab `Tesla T4` (`VRAM <= 11,28 MiB`) và **`30–36 ms / 45–56 ms`** trên CPU, chiếm dưới `1,2%` chu kỳ ra quyết định `5.000 ms` (`0` lần trễ hạn).

---

## 3. So sánh `TemperatureScaling + APT` với `Strict LTT` (`0/7` Abstention)

- **`TemperatureScaling + APT`:** Chọn ngưỡng tại bách phân vị thứ `97` của điểm số interictal trên tập `calibration`. Phương pháp này cho điểm vận hành thực tế (`ABL3`: `6/7`, `FAR/h = 0,381457`; `B3`: `4/7`, `FAR/h = 0,435951`), nhưng là ngưỡng thực nghiệm, không cung cấp bảo chứng xác suất hữu hạn mẫu khi phân phối tín hiệu EEG biến thiên theo chu kỳ thức–ngủ.
- **`Strict LTT` (`alpha = 0,03, delta = 0,10`):** Trả về trạng thái **`ABSTAINED` (`TP = 0/7`, `FA = 0`)** trên toàn bộ 5 folds của cả `ABL3` và `B3`. Với $\alpha = 0,03$ và $\delta = 0,10$, kiểm định nhị thức hữu hạn mẫu đòi hỏi tối thiểu $(1 - \alpha)^B \le \delta \implies B_{\min} = \lceil \ln(0,10)/\ln(0,97) \rceil = \mathbf{76}$ khối interictal độc lập ngay cả khi quan sát `0` lỗi, trong khi mỗi fold `calibration` của `chb01` chỉ có khoảng `24–33` khối `15 phút` và còn tồn tại tự tương quan theo thời gian. Việc `Strict LTT` từ chối cấp ngưỡng chứng nhận phản ánh đúng giới hạn cỡ mẫu toán học theo lý thuyết của Angelopoulos et al. (2025).

---

## 4. Đối chiếu với 5 Chỉ tiêu Mục tiêu Đề tài

| Chỉ tiêu đánh giá | Ngưỡng mục tiêu tham khảo | `ABL3` (`14/12/2026`, `seed = 42`) | Đạt? | `B3` (`14/12/2026`, `seed = 42`) | Đạt? |
|---|---:|---:|:---:|---:|:---:|
| Mean Fold `ROC-AUC` | `>= 0,75` | `0,842745` | Đạt | `0,844788` | Đạt |
| Mean Fold `PR-AUC` / `AP` | `>= 0,50` | `0,253208` (`AP 0,254444`) | **Chưa đạt** | `0,250042` (`AP 0,251189`) | **Chưa đạt** |
| Event Sensitivity (`TP / 7`) | `>= 80%` | `85,71%` (`6/7`) | Đạt | `57,14%` (`4/7`) | **Chưa đạt** |
| `FAR/h` | `<= 0,50 / h` | `0,381457 / h` | Đạt | `0,435951 / h` | Đạt |
| Median `Warning Time` | `>= 120 s` | `463,5 s` | Đạt | `704,0 s` | Đạt |
| **Tổng kết đồng thời 5 tiêu chí** | **5/5** | **`4/5` tiêu chí** | — | **`3/5` tiêu chí** | — |

---

## 5. Các Giới hạn Khoa học của Nghiên cứu

1. **Quy mô mẫu đơn bệnh nhân (`N = 1` bệnh nhân `chb01`, `7` sự kiện cơn):** Khoảng tin cậy `Clopper–Pearson 95%` rất rộng (`[42,13%; 99,64%]` với `6/7` và `[18,41%; 90,10%]` với `4/7`); mỗi cơn thay đổi làm độ nhạy dịch chuyển `±14,29%`. Kết quả chưa thể khái quát cho các bệnh nhân khác (`chb02..chb24`) nếu chưa đánh giá đa bệnh nhân.
2. **Giới hạn `PR-AUC ~ 0,25` so với mục tiêu `0,50`:** Tỷ lệ lớp dương tự nhiên chỉ chiếm `8,26%` (`2.378 / 28.803` cửa sổ xếp hạng), trong khi nhiễu cơ và sóng chậm giấc ngủ giai đoạn interictal dễ chồng lấn với đặc trưng tiền cơn. Hàm mất mát xếp hạng từng cặp tối ưu cận trên lồi của `1 - ROC-AUC`, chưa tối ưu trực tiếp Precision ở vùng ngưỡng cao.
3. **Phương sai theo khởi tạo ngẫu nhiên trên tập nhỏ:** Khảo sát đa seed cho thấy điểm cắt ngưỡng cứng `APT` trên `7` sự kiện nhạy cảm với biến động phân phối điểm số giữa các seed, vì vậy cần báo cáo kèm cả phân tích đa seed thay vì chỉ diễn giải một seed đơn lẻ.
4. **Đánh giá chéo theo cụm (`A1`) vẫn là hồi cứu (retrospective), chưa phải tiền cứu theo dòng thời gian thực (prospective):** Ở một số fold của `A1`, các cụm cơn xảy ra muộn hơn được đưa vào `fit_train` để đánh giá cụm cơn sớm hơn ở `outer_test`. Triển khai tiền cứu hoàn toàn (chỉ học từ quá khứ, dự báo tương lai) cần chuỗi ghi EEG dài ngày hơn với số lượng cơn lớn hơn.

---

*Tài liệu tiếp theo:* [03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md](03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md) — Giáo trình tự học nền tảng, hướng dẫn đọc hiểu từng bước trên 3 notebook Colab và bộ câu hỏi–trả lời bảo vệ đồ án.
