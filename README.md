# Dự đoán Cơn Động kinh từ Tín hiệu EEG (`CHB-MIT / chb01`) — `Multi-Scale CNN–TCN` (`ABL3` & `B3`)

[![Open 01 Preprocessing in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/01_Data_Preprocessing.ipynb)
[![Open 02 ABL3 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/02_Train_Test_ABL3.ipynb)
[![Open 03 B3 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/03_Train_Test_B3.ipynb)

Kho lưu trữ này trình bày thực nghiệm nghiên cứu dự đoán cơn động kinh theo hướng **cá nhân hóa theo bệnh nhân (patient-specific)** trên tập dữ liệu **`CHB-MIT / chb01`** (`42` tệp `.edf`, `40,5522 giờ` tín hiệu EEG bề mặt `256 Hz`, `22` kênh lưỡng cực chuẩn hóa, `7` cơn động kinh được đánh giá theo giao thức **`A1` 5-fold Leave-One-Event-Cluster-Out**).

Trọng tâm thực nghiệm là kiến trúc **`Multi-Scale CNN–TCN` Temporal-Only (`128 Hz`, `5` băng tần sinh lý, `128.097` tham số, `use_entropy = False`)** được đặt trên hai nhánh tiền xử lý tín hiệu đối chứng 1-đối-1:

- **Nhánh A (`ABL3` — Tiền xử lý Offline tham chiếu):** Lọc không nhân quả `zero-phase` trên toàn bản ghi (`0.5–70 Hz` + notch `50/60 Hz`, bán kính nhìn trước tương lai `+6,6016 s` / `~6,60 s`) theo cấu hình [configs/phase05_1_cnn_tcn_temporal_only_a1.yaml](configs/phase05_1_cnn_tcn_temporal_only_a1.yaml).
- **Nhánh B (`B3` — Tiền xử lý Nhân quả `Zero-Lookahead` & Streaming):** Lọc nhân quả một chiều (`CausalSOSFilterChain` + `CausalMultibandFilterbank` + `CausalPolyphaseDecimator2x`, `0,0 s` nhìn trước tương lai) và suy luận streaming không dùng nhãn tương lai (`No-Oracle`) theo cấu hình [configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml](configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml).

> **Giới hạn phạm vi y sinh:** Toàn bộ mã nguồn, trọng số mô hình, notebook và báo cáo trong repository này chỉ phục vụ **nghiên cứu học thuật hồi cứu (retrospective biomedical research)** trên tập dữ liệu mở `CHB-MIT` (`chb01`). Hệ thống **không phải thiết bị y tế lâm sàng được chứng nhận** và không dùng cho chẩn đoán hoặc điều trị trên bệnh nhân thực.

---

## 1. Hệ thống 3 Notebook Thực nghiệm trên Google Colab

| # | Notebook | Runtime khuyến nghị | Nội dung thực nghiệm | Mở trên Colab |
|---|---|---|---|---|
| 01 | [colab/01_Data_Preprocessing.ipynb](colab/01_Data_Preprocessing.ipynb) | CPU | Kiểm tra hoặc tự động tải `42` tệp `.edf` của `chb01` từ PhysioNet, xác thực `SHA-256` & trục thời gian, tiền xử lý `5` băng tần `128 Hz` (`use_entropy = False`) cho Nhánh A (`ABL3`) và/hoặc Nhánh B (`B3`), lưu cache lên Google Drive | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/01_Data_Preprocessing.ipynb) |
| 02 | [colab/02_Train_Test_ABL3.ipynb](colab/02_Train_Test_ABL3.ipynb) | GPU `Tesla T4` | Thiết lập môi trường, đọc cache Nhánh A, kiểm tra kiến trúc `CNN–TCN`, huấn luyện `5` folds (`RETRAIN_FROM_SCRATCH` hoặc `RESUME`), hiệu chuẩn `TemperatureScaling`, chọn ngưỡng `APT`/`LTT`, vẽ learning curves và tổng hợp kết quả | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/02_Train_Test_ABL3.ipynb) |
| 03 | [colab/03_Train_Test_B3.ipynb](colab/03_Train_Test_B3.ipynb) | GPU `Tesla T4` | Huấn luyện và đánh giá **Nhánh B (`B3`)**, kèm 3 kiểm chứng chuyên biệt: chứng minh nhân quả `max_abs_diff == 0,0`, đối chiếu streaming từ `42` tệp `.edf` gốc với suy luận từ cache (`13` điểm kiểm tra) và bảng so sánh khoa học `ABL3` vs `B3` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/03_Train_Test_B3.ipynb) |

---

## 2. Hướng dẫn Quy trình Chạy Thực nghiệm

| Kịch bản sử dụng | Notebook cần chạy | Thiết lập tại ô cấu hình đầu tiên | Ghi chú vận hành |
|---|---|---|---|
| **1. Chạy mới từ đầu khi Google Drive trống** | `01` → `02` → `03` | `01`: `PREPROCESS_BRANCH = "both"`, `FORCE_REBUILD = False`<br>`02` & `03`: `MODE = "RETRAIN_FROM_SCRATCH"`, `SEED = 42`, `FOLDS = [0, 1, 2, 3, 4]` | Notebook `01` tự động tải đủ `42` tệp `.edf` từ PhysioNet vào `EEG_Research/raw/chb01/` và lưu cache vào Google Drive. |
| **2. Đã có sẵn cache tiền xử lý trên Google Drive** | Chạy trực tiếp `02` và/hoặc `03` | `MODE = "RETRAIN_FROM_SCRATCH"`, `SEED = 42`, `FOLDS = [0, 1, 2, 3, 4]` | Notebook `02` và `03` tự động phát hiện cache hợp lệ trên Drive và sao chép sang SSD cục bộ `/content/cache_ssd`. |
| **3. Tiền xử lý lại từ tệp `.edf` gốc** | Chỉ chạy `01` | `PREPROCESS_BRANCH = "both"` (hoặc `"A"` / `"B"`), `FORCE_REBUILD = True` | Lưu cache mới vào thư mục tách biệt `personal_verification/cache_rebuild_<YYYYMMDD_HHMMSS>/` và cập nhật `active_cache_info.json`. |
| **4. Tiếp tục thực nghiệm bị gián đoạn hoặc đọc lại kết quả đã lưu** | Chạy `02` hoặc `03` | `MODE = "RESUME"`, `RUN_ID = None` (hoặc gán mã `RUN_ID` cụ thể) | Tự động khôi phục checkpoint đã đồng bộ sau mỗi epoch; ở Notebook `03`, `REUSE_SAVED_STREAMING = True` cho phép đọc lại kết quả streaming đã xác thực `SHA-256` mà không phải chạy lại 42 tệp `.edf`. |
| **5. Chạy độc lập Nhánh B (`B3`)** | Chỉ chạy `03` (sau khi đã có cache B) | `MODE = "RETRAIN_FROM_SCRATCH"` (hoặc `"RESUME"`) | Nếu đã có kết quả `ABL3` trên Drive thì tự động xuất bảng so sánh `ABL3` vs `B3`; nếu chưa chạy Nhánh A thì thông báo rõ và vẫn hoàn tất độc lập. |

---

## 3. Kết quả Thực nghiệm Chính thức (`CHB-MIT / chb01`, Giao thức `A1`, `SEED = 42`, `APT`)

Bảng dưới đây tổng hợp kết quả thực nghiệm chính thức được huấn luyện và đánh giá đầy đủ `5/5` folds (`7` cơn động kinh, `36,7014 giờ` phơi nhiễm interictal, `SPH = 60 s`, `SOP = 1740 s`, `TemperatureScaling` trên `inner_validation`, ngưỡng `APT` bách phân vị `97` trên `calibration`, `Firing Power` cửa sổ `60 s`, `refractory = 900 s`) trên Google Colab GPU `Tesla T4` ngày `14/12/2026`:

- **Nguồn kết quả `ABL3` trên Google Drive:** `EEG_Research/personal_verification/ABL3_seed42/run_20261214_074252`
- **Nguồn kết quả `B3` trên Google Drive:** `EEG_Research/personal_verification/B3_seed42/run_20261214_094802`

| Chỉ số đánh giá (`APT`) | Nhánh A — `ABL3` (Offline, `~6,60 s` look-ahead) | Nhánh B — `B3` (Causal, `0,0 s` look-ahead) | Chênh lệch (`B3 - ABL3`) |
|---|---:|---:|---:|
| **Event Sensitivity** | **`85,71%`** | **`57,14%`** | `-28,57%` |
| **True Positives (`TP / N`)** | **`6/7`** (`95% CI: [42,13%; 99,64%]`) | **`4/7`** (`95% CI: [18,41%; 90,10%]`) | `-2` cơn |
| **False Alarms (`FA`)** | `14` | `16` | `+2` |
| **`FAR/h` (interictal)** | `0,381457` | `0,435951` | `+0,054494` |
| **Time in Warning (`TIW`)** | `0,041060` (`4,11%`) | `0,045828` (`4,58%`) | `+0,004768` |
| **Mean Fold `ROC-AUC`** | `0,842745` | `0,844788` | `+0,002043` |
| **Mean Fold `PR-AUC` (trapezoidal)** | `0,253208` | `0,250042` | `-0,003166` |
| **Mean Fold `AP`** | `0,254444` | `0,251189` | `-0,003255` |
| **Median Warning Time** | `463,5 s` | `704,0 s` | `+240,5 s` |
| **Snyder Poisson `p`-value** | `0,000136` (`< 0,05`) | `0,027923` (`< 0,05`) | Cả hai vượt mức ngẫu nhiên |

**Nhận xét khoa học cốt lõi:**

- **Năng lực xếp hạng cửa sổ được bảo toàn khi loại bỏ hoàn toàn look-ahead:** Khi chuyển từ bộ lọc offline `zero-phase` (`~6,60 s` nhìn trước tương lai) sang bộ lọc nhân quả một chiều (`0,0 s` look-ahead), `Mean Fold ROC-AUC` (`0,842745` → `0,844788`) và `Mean Fold AP` (`0,254444` → `0,251189`) gần như không suy giảm. Sự chênh lệch số cơn bắt được tại `seed = 42` (`6/7` so với `4/7`) chủ yếu đến từ độ nhạy của điểm cắt ngưỡng rời rạc `APT` trên cỡ mẫu nhỏ (`7` cơn).
- **Tương đương giữa suy luận Cache (`Path A`) và Streaming từ `42` tệp `.edf` gốc không dùng nhãn tương lai (`Path B`):** Trên `B3`, tensor đặc trưng `X_multiband` giữa cache và streaming khớp `bit-exact 0,0` trên toàn bộ `28.887` cửa sổ đánh giá; kết quả sự kiện của `Path B` giữ nguyên `TP = 4/7 (57,14%)`, `FA = 16`, `FAR/h = 0,435951`, `Median Warning Time = 704,0 s` và giảm `TIW` xuống `4,05%` ([artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json](artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json)).
- **Đối chiếu trung thực với các ngưỡng mục tiêu đề tài (`ROC-AUC >= 0,75`, `PR-AUC >= 0,50`, `Sensitivity >= 80%`, `FAR/h <= 0,50`, `Median WT >= 120 s`):** `ABL3` đạt `4/5` tiêu chí, `B3` đạt `3/5` tiêu chí; cả hai chưa đạt ngưỡng `PR-AUC >= 0,50` do tỷ lệ cửa sổ tiền cơn tự nhiên thấp (`8,26%`, nên `PR-AUC ~ 0,25` đã cao gấp hơn `3×` mức ngẫu nhiên `0,0826`).
- **Kiểm định `Strict LTT` (`alpha = 0,03, delta = 0,10`):** Trả về `ABSTAINED` (`0/7`, `FA = 0`) trên cả `ABL3` và `B3` vì số khối interictal `15 phút` trên từng tập `calibration` của `chb01` (`~24–33` khối) thấp hơn cỡ mẫu tối thiểu lý thuyết $B_{\min} = 76$ khối.

---

## 4. Tổ chức Thư mục trên Google Drive

```text
/content/drive/MyDrive/EEG_Research/
├── raw/chb01/                                        # 42 tệp .edf gốc + chb01-summary.txt (tự tải từ PhysioNet nếu thiếu)
├── cache/                                            # Bộ nhớ đệm dùng chung (chỉ đọc khi đã hợp lệ)
└── personal_verification/                            # Khu vực lưu cache mới và kết quả từng lần chạy thực nghiệm
    ├── active_cache_info.json                        # Chỉ mục thư mục cache đang kích hoạt (+ .sha256.json)
    ├── cache_default/                                # Cache mặc định khi khởi tạo từ Google Drive trống
    ├── cache_rebuild_<YYYYMMDD_HHMMSS>/              # Cache tạo mới khi đặt FORCE_REBUILD = True
    ├── ABL3_seed42/
    │   ├── run_20261214_074252/                      # Kết quả thực nghiệm chính thức Nhánh A (ABL3, 14/12/2026)
    │   └── run_<YYYYMMDD_HHMMSS>/                    # Các lần chạy mới tiếp theo (không ghi đè lần chạy cũ)
    └── B3_seed42/
        ├── run_20261214_094802/                      # Kết quả thực nghiệm chính thức Nhánh B (B3, 14/12/2026)
        └── run_<YYYYMMDD_HHMMSS>/                    # Các lần chạy mới tiếp theo
```

---

## 5. Cấu trúc Kho lưu trữ

```text
Predict-seizure/
├── README.md                                         # Tổng quan đề tài, kết quả chính thức & hướng dẫn chạy Colab
├── 10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/            # Tài liệu báo cáo học thuật & giáo trình tự học/bảo vệ đồ án
│   ├── README.md                                     # Mục lục bộ tài liệu & bản đồ thành phần mã nguồn
│   ├── 01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md            # Dữ liệu chb01, giao thức A1, kiến trúc CNN–TCN & 3 khác biệt DSP
│   ├── 02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md    # Kết quả chính thức 14/12/2026, độ bền đa seed, streaming & giới hạn
│   └── 03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md       # Giáo trình nền tảng, hướng dẫn đọc 3 notebook & hỏi–đáp bảo vệ
├── colab/                                            # 3 notebook thực nghiệm Google Colab
│   ├── 01_Data_Preprocessing.ipynb
│   ├── 02_Train_Test_ABL3.ipynb
│   └── 03_Train_Test_B3.ipynb
├── configs/                                          # Cấu hình YAML cho ABL3, B3 và bộ đánh giá lâm sàng
│   ├── phase04_evaluation.yaml
│   ├── phase05_1_cnn_tcn_temporal_only_a1.yaml
│   └── phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml
├── src/                                              # Thư viện Python cốt lõi (data, preprocessing, models, training, evaluation, streaming, repro)
├── scripts/                                          # Các tập lệnh CLI phục vụ huấn luyện tất định, suy luận, đánh giá & streaming
├── data_manifests/                                   # Danh mục 42 EDF, mã băm SHA-256, ánh xạ 22 kênh & 7 sự kiện cơn
├── artifacts/                                        # Manifest chia tập A1, kiểm định look-ahead & biên bản đối chứng đa seed/streaming
├── tests/                                            # Bộ kiểm thử tự động pytest (tính nhân quả, phân chia dữ liệu, DSP, streaming)
├── pipeline_3e_v17                                   # Mã nguồn tham chiếu ban đầu (giữ nguyên để đối chiếu lịch sử)
├── requirements.txt                                  # Danh sách thư viện Python tiêu chuẩn
├── requirements-lock-colab-gpu.txt                   # Phiên bản thư viện khóa cho Google Colab GPU
└── requirements-lock-windows-cpu.txt                 # Phiên bản thư viện khóa cho môi trường máy trạm CPU
```

---

## 6. Tài liệu Báo cáo & Giáo trình Học tập Chi tiết

- **[10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/README.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/README.md)** — Mục lục và hướng dẫn đọc bộ tài liệu báo cáo.
- **[01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md)** — Đặc tả dữ liệu `chb01`, giao thức `A1`, kiến trúc `CNN–TCN` (`128.097` tham số), hàm mất mát và 3 khác biệt DSP `ABL3` → `B3`.
- **[02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md)** — Phân tích kết quả thực nghiệm chính thức ngày `14/12/2026`, độ bền đa seed, đối chiếu Cache vs Streaming, `APT` vs `LTT` và các giới hạn khoa học.
- **[03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md)** — Giáo trình tự học từ nền tảng xử lý tín hiệu EEG, hướng dẫn từng bước trên 3 notebook Colab và bộ 10 câu hỏi–trả lời bảo vệ đồ án.

---

## 7. Lưu trữ Lịch sử Nghiên cứu Mở rộng

Toàn bộ giai đoạn khảo sát mở rộng trước khi chọn lọc cặp cấu hình trọng tâm `ABL3` và `B3` (gồm so sánh 4 họ kiến trúc `CNN–BiLSTM`, `CNN–TCN`, `CNN–Transformer`, `EEG-ViT`, khảo sát tần số lấy mẫu `256 Hz` vs `128 Hz`, các biến thể ablation và bộ `161/161` bài kiểm thử) được lưu trữ nguyên vẹn trên GitHub tại:

- **Tag:** `v1.0-full-research-phase01-06.1`
- **Nhánh lưu trữ (archive branch):** `archive/full-research-phase01-06.1` (commit `396abd82fd7831ff91e7585664f1a370d679592f`)
