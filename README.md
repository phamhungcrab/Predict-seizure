# Dự đoán Cơn Động kinh từ EEG (`CHB-MIT / chb01`) — `CNN–TCN` Temporal-Only (`ABL3` vs `B3`)

[![Open 01 Preprocessing in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/01_Data_Preprocessing.ipynb)
[![Open 02 ABL3 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/02_Train_Test_ABL3.ipynb)
[![Open 03 B3 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/03_Train_Test_B3.ipynb)

Repository này triển khai, kiểm chứng và bàn giao pipeline nghiên cứu dự đoán cơn động kinh hướng **cá nhân hóa theo bệnh nhân (patient-specific)** trên bệnh nhân **`CHB-MIT / chb01`** (`42` tệp `.edf`, `40,5522 giờ` tín hiệu EEG bề mặt `256 Hz`, `22` kênh chuẩn hóa, `7` cơn động kinh vật lý chia theo giao thức **`A1` 5-fold Leave-One-Event-Cluster-Out**).

Trọng tâm duy nhất của nhánh bàn giao tinh gọn này là kiến trúc **`Multi-Scale CNN–TCN` Temporal-Only (`128 Hz`, `5` băng tần, `128.097` tham số, `use_entropy = False`)** đặt trên hai nhánh xử lý tín hiệu đối chứng 1-đối-1:

- **Branch A (`ABL3` — Offline Reference):** Tiền xử lý lọc không nhân quả `zero-phase` toàn bản ghi (`+6,6016 s` look-ahead tương lai) bằng cấu hình [configs/phase05_1_cnn_tcn_temporal_only_a1.yaml](configs/phase05_1_cnn_tcn_temporal_only_a1.yaml).
- **Branch B (`B3` — Causal Streaming):** Tiền xử lý lọc nhân quả `zero-lookahead` tuần tự một chiều (`CausalSOSFilterChain` + `CausalMultibandFilterbank` + `CausalPolyphaseDecimator2x`) và chạy streaming không dùng nhãn tương lai (`No-Oracle`) bằng cấu hình [configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml](configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml).

> **Tuyên bố phạm vi y sinh (Bắt buộc):** Toàn bộ mã nguồn, trọng số mô hình, notebook và báo cáo trong repository này chỉ phục vụ **nghiên cứu hồi cứu (retrospective biomedical research)** và giảng dạy/bảo vệ đồ án trên dữ liệu công khai `CHB-MIT` (`chb01`). Hệ thống **không phải thiết bị y tế lâm sàng được chứng nhận** và **không được dùng để chẩn đoán hay cảnh báo điều trị trên bệnh nhân thực**.

---

## 1. Mở nhanh 3 Google Colab Notebooks (`main`)

> **Trạng thái kiểm chứng notebook:** Cả 3 notebook bên dưới đã được kiểm tra tĩnh JSON, `ast.parse` cú pháp từng cell và đối chiếu hợp đồng mã nguồn (`execution_count: null`, `outputs: []`), mang nhãn **`STATIC_CHECKED_NOT_EXECUTED`** — chưa chạy trực tiếp phiên thực thi live trên Google Colab sau đợt tinh gọn.

| # | Notebook | Runtime khuyến nghị | Chức năng chính | Mở nhanh trên Colab |
|---|---|---|---|---|
| 01 | [colab/01_Data_Preprocessing.ipynb](colab/01_Data_Preprocessing.ipynb) | CPU | Kiểm tra/tải tự động `42` EDF `chb01` từ PhysioNet, xác thực SHA-256 & timeline, tạo cache 5 băng tần `128 Hz` **không tính Entropy** cho Branch A (`ABL3`) và/hoặc Branch B (`B3`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/01_Data_Preprocessing.ipynb) |
| 02 | [colab/02_Train_Test_ABL3.ipynb](colab/02_Train_Test_ABL3.ipynb) | GPU `Tesla T4` | Huấn luyện lại từ đầu, tiếp tục (`RESUME`), hoặc kiểm chứng trọng số gốc (`VERIFY_WEIGHTS`) cho **Branch A (`ABL3`)** trên 5 fold `A1`, vẽ learning curve & so sánh đối chiếu | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/02_Train_Test_ABL3.ipynb) |
| 03 | [colab/03_Train_Test_B3.ipynb](colab/03_Train_Test_B3.ipynb) | GPU `Tesla T4` | Huấn luyện/kiểm chứng **Branch B (`B3`)**, kèm 3 cell chuyên biệt: chứng minh `0,0` look-ahead nhân quả, đối chiếu streaming raw-EDF vs cache (`13` chốt kiểm tra) và so sánh độc lập `ABL3` vs `B3` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phamhungcrab/Predict-seizure/blob/main/colab/03_Train_Test_B3.ipynb) |

---

## 2. Hướng dẫn chọn luồng chạy nhanh (6 kịch bản thực tế)

| Kịch bản của bạn | Notebook cần chạy | Thiết lập ở cell cấu hình đầu tiên | Ghi chú bảo vệ dữ liệu |
|---|---|---|---|
| **1. Google Drive hoàn toàn trống** | `01` → `02` → `03` | `01`: `PREPROCESS_BRANCH = "both"`, `FORCE_REBUILD = False`<br>`02` & `03`: `MODE = "RETRAIN_FROM_SCRATCH"`, `SEED = 42`, `FOLDS = [0, 1, 2, 3, 4]` | `01` tự tải đủ `42` tệp EDF từ PhysioNet vào `EEG_Research/raw/chb01/` và lưu cache vào khu vực riêng `personal_verification/cache_default/`. |
| **2. Đã có sẵn cache chuẩn trên Drive (`EEG_Research/cache/`)** | Bỏ qua `01`, chạy thẳng `02` và/hoặc `03` | `MODE = "RETRAIN_FROM_SCRATCH"` (hoặc `"VERIFY_WEIGHTS"`) | Notebook `02` và `03` tự phát hiện `EEG_Research/cache/` (read-only) và copy nhanh sang SSD cục bộ `/content/cache_ssd`. |
| **3. Muốn tự kiểm chứng lại toàn bộ tiền xử lý từ raw EDF** | Chỉ chạy `01` | `PREPROCESS_BRANCH = "both"` (hoặc `"A"` / `"B"`), `FORCE_REBUILD = True` | Tự động ghi ra thư mục mới `personal_verification/cache_rebuild_<YYYYMMDD_HHMMSS>/` và cập nhật `active_cache_info.json` — **không bao giờ ghi đè `EEG_Research/cache/`**. |
| **4. Muốn huấn luyện lại Branch A (`ABL3`) từ đầu** | Chạy `02` | `MODE = "RETRAIN_FROM_SCRATCH"`, `SEED = 42`, `FOLDS = [0, 1, 2, 3, 4]` | Nếu Colab ngắt giữa chừng, đổi sang `MODE = "RESUME"` và chạy lại; checkpoint mỗi epoch đã tự đồng bộ lên Drive. |
| **5. Muốn huấn luyện lại Branch B (`B3`) từ đầu** | Chạy `03` | `MODE = "RETRAIN_FROM_SCRATCH"`, `SEED = 42`, `FOLDS = [0, 1, 2, 3, 4]` | Chạy độc lập hoàn toàn ngay cả khi chưa chạy `02`; cell so sánh cuối tự đọc mốc tham chiếu `ABL3` trong repo nếu chưa có kết quả `ABL3` cá nhân. |
| **6. Muốn kiểm tra nhanh trọng số nghiên cứu gốc (`Carbon`)** | Chạy `02` hoặc `03` | `MODE = "VERIFY_WEIGHTS"`, `SEED = 42`, `FOLDS = [0, 1, 2, 3, 4]` | Chỉ đọc `best_inner_val.pt` (kèm kiểm tra SHA-256), chạy inference & đánh giá lâm sàng hoàn toàn mới, **không copy** `predictions/` hay `evaluation/` cũ. |

---

## 3. Bảng kết quả tham chiếu đã khóa (`CHB-MIT / chb01`, Giao thức `A1`, `APT`)

Tất cả số liệu dưới đây được trích nguyên trạng từ các biên bản JSON đã kiểm chứng độc lập trên đĩa: [artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json](artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json), [artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json](artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json) và [artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json](artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json) (`36,7014 giờ` interictal gộp trên `5/5` fold, `7` cơn động kinh vật lý, `SPH = 60 s`, `SOP = 1740 s`, `TemperatureScaling` fit trên `inner_validation`, `APT` ngưỡng bách phân vị 97 chọn trên `calibration`, `Firing Power` cửa sổ `60 s`, `refractory = 900 s`).

| Biến thể (`CNN–TCN`, `128.097` params) | Nhánh DSP | Event Sensitivity (`TP/7`, `95% CI`) | `FA` (`FAR/h`) | `TIW` interictal | Median Warning Time | Mean Fold `ROC-AUC` | Mean Fold `Trap PR-AUC` | Mean Fold `AP` | Snyder Poisson `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ABL3` (`seed = 42`)** | Branch A offline (`+6,6016 s` look-ahead) | **`6/7` (`85,71%`)** `[42,13%, 99,64%]` | `14` (`0,381457`) | `4,22%` | `277,0 s` | `0,842198` | `0,254846` | `0,256338` | `0,000136` |
| **`B3` (`seed = 42`, Cache Path A)** | Branch B causal (`0,0 s` look-ahead) | **`4/7` (`57,14%`)** `[18,41%, 90,10%]` | `16` (`0,435951`) | `4,58%` | `704,0 s` | `0,844788` | `0,250042` | `0,251189` | `0,027923` |
| **`B3` (`seed = 42`, Raw-EDF Path B)** | Branch B no-oracle streaming (`42` EDF) | **`4/7` (`57,14%`)** `[18,41%, 90,10%]` | `16` (`0,435951`) | `4,05%` | `704,0 s` | `0,844788` | `0,250042` | `0,251189` | `0,027923` |

**Công bố trung thực về độ bền đa seed và tiêu chí mục tiêu (`DOCX`):**

- **Đa seed (`42, 123, 2026`, `ddof = 0`):** `ABL3` đạt `TP/7 = [6, 5, 2]` → Sensitivity `61,90 ± 24,28%`, `FAR/h = 0,2816 ± 0,0715`, `ROC-AUC = 0,8437 ± 0,0067`, `AP = 0,2534 ± 0,0075`. Ngược lại, `B3` ổn định tuyệt đối về số cơn bắt được across 3 seed `TP/7 = [4, 4, 4]` → Sensitivity `57,14 ± 0,00%`, `FAR/h = 0,4087 ± 0,0222`, `ROC-AUC = 0,8357 ± 0,0109`, `AP = 0,2447 ± 0,0147`.
- **Đối chiếu 5 chỉ tiêu mục tiêu trong `EEG_seizure_prediction_tai_lieu_trao_đổi.docx` (`ROC >= 0,75`, `PR-AUC >= 0,50`, `Sens >= 80%`, `FAR <= 0,50/h`, `WT >= 120 s`):** Phán quyết đồng thời cả 5 tiêu chí là **`NOT_FULLY_ACHIEVED`** (`ABL3` `seed = 42` đạt `4/5` — thiếu `PR-AUC >= 0,50`; `B3` `seed = 42` đạt `3/5` — thiếu `Sens >= 80%` và `PR-AUC >= 0,50`). Tỷ lệ dương tính tự nhiên chỉ `8,26%` (`2.378 / 28.803` cửa sổ), khiến `PR-AUC ~ 0,25` đã gấp hơn `3×` mức ngẫu nhiên nhưng vẫn dưới ngưỡng lý tưởng `0,50`.
- **Strict LTT (`alpha = 0,03, delta = 0,10`):** Đạt `0/7` (`ABSTAINED`) trên mọi fold vì cỡ mẫu block 15 phút trên từng fold `calibration` của `chb01` (~`24–33` block) nhỏ hơn ngưỡng tối thiểu toán học `B_min = 76` block để bác bỏ giả thuyết không một cách có chứng nhận.

---

## 4. Quy tắc cô lập thư mục trên Google Drive

Để bảo vệ tuyệt đối dữ liệu và trọng số nghiên cứu gốc (`Carbon`), toàn bộ lần chạy cá nhân từ 3 notebook mới được cô lập trong thư mục `EEG_Research/personal_verification/`:

```text
/content/drive/MyDrive/EEG_Research/
├── raw/chb01/                                 # 42 tệp EDF gốc (tự tải từ PhysioNet nếu thiếu)
├── cache/                                     # [READ-ONLY] Cache gốc của Carbon (KHÔNG BAO GIỜ ghi đè)
├── experiments/                               # [READ-ONLY] Trọng số gốc của Carbon (dùng cho MODE="VERIFY_WEIGHTS")
│   ├── branch_a/cnn_tcn/A1/abl3_temporal_only/seed_42/fold_{0..4}/checkpoints/
│   └── branch_b/b3_cnn_tcn_temporal_only_128hz/A1/seed_42/fold_{0..4}/checkpoints/
└── personal_verification/                     # [KHU VỰC GHI ĐỘC LẬP CỦA NGƯỜI DÙNG]
    ├── active_cache_info.json                 # Con trỏ cache đang kích hoạt do Notebook 01 xuất
    ├── cache_default/                         # Cache mặc định nếu Drive ban đầu trống
    ├── cache_rebuild_<YYYYMMDD_HHMMSS>/       # Cache tạo mới khi FORCE_REBUILD = True
    ├── ABL3_seed42/<RUN_ID>/                  # Checkpoint, learning curve, predictions, eval từ Notebook 02
    └── B3_seed42/<RUN_ID>/                    # Checkpoint, streaming parity, bảng so sánh từ Notebook 03
```

---

## 5. Cấu trúc repository hiện tại (Bản tinh gọn bàn giao)

```text
Predict-seizure/
├── README.md                                  # Tài liệu tổng quan & hướng dẫn chạy nhanh này
├── 10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/     # Bộ 4 tài liệu báo cáo chốt & giáo trình tự học/bảo vệ đồ án
│   ├── README.md                              # Mục lục bộ tài liệu bàn giao & ánh xạ repo
│   ├── 01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md     # Dữ liệu chb01, split A1, CNN–TCN 128.097 params, 3 khác biệt DSP
│   ├── 02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md  # Bảng số liệu ABL3 vs B3, Path A vs Path B, APT/LTT, giới hạn
│   └── 03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md     # Giáo trình tự học từng cell của 3 notebook + hỏi đáp bảo vệ
├── colab/                                     # 3 Google Colab notebooks (STATIC_CHECKED_NOT_EXECUTED)
│   ├── 01_Data_Preprocessing.ipynb
│   ├── 02_Train_Test_ABL3.ipynb
│   └── 03_Train_Test_B3.ipynb
├── configs/                                   # 3 cấu hình YAML đã khóa (Eval + ABL3 + B3)
│   ├── phase04_evaluation.yaml
│   ├── phase05_1_cnn_tcn_temporal_only_a1.yaml
│   └── phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml
├── src/                                       # Thư viện lõi (data, preprocessing, models, training, evaluation, streaming, repro)
├── scripts/                                   # 11 CLI chạy deterministic training, inference, evaluation, streaming & Drive sync
├── data_manifests/                            # Manifest 42 EDF, SHA-256 checksums, mapping 22 kênh & 7 cơn động kinh
├── artifacts/                                 # Biên bản khóa A1 split/channel/timeline & kết quả tham chiếu ABL3/B3
├── tests/                                     # 14 bộ kiểm thử tự động cốt lõi (chống rò rỉ tương lai, split, DSP parity, streaming)
├── pipeline_3e_v17                            # Baseline lịch sử ban đầu (giữ nguyên read-only để đối chiếu)
├── requirements.txt                           # Phụ thuộc Python tiêu chuẩn
├── requirements-lock-colab-gpu.txt            # Phiên bản khóa cho Google Colab GPU
└── requirements-lock-windows-cpu.txt          # Phiên bản khóa cho máy cục bộ CPU
```

---

## 6. Bộ báo cáo chốt & giáo trình học tập chi tiết

Để nắm vững cơ sở toán học, kiến trúc `CNN–TCN`, cơ chế loại bỏ rò rỉ tương lai `zero-lookahead`, cách đọc từng cell của 3 notebook và chuẩn bị câu trả lời bảo vệ đồ án trước giảng viên, hãy đọc bộ 4 tài liệu tiếng Việt tại:

- **[10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/README.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/README.md)** — Điểm bắt đầu và mục lục toàn bộ tài liệu bàn giao.
- **[01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md)** — Dữ liệu `chb01`, giao thức `A1`, kiến trúc `CNN–TCN` (`128.097` params), hàm mất mát và 3 khác biệt DSP `ABL3` → `B3`.
- **[02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md)** — Kết quả thực nghiệm `ABL3` vs `B3`, đa seed, đối chiếu Cache vs Streaming, `APT` vs `LTT` và giới hạn khoa học.
- **[03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md](10_BAO_CAO_CHOT_VA_GIAO_TRINH_HOC_TAP/03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md)** — Giáo trình tự học từ nền tảng EEG/DSP/TCN, hướng dẫn đọc từng cell của Notebook `01`, `02`, `03` và bộ câu hỏi phản biện bảo vệ đồ án.

---

## 7. Lưu trữ lịch sử nghiên cứu đầy đủ (4 kiến trúc, Phase 01–06.1)

Toàn bộ lịch sử nghiên cứu mở rộng gồm `4` kiến trúc (`CNN–BiLSTM`, `CNN–TCN`, `CNN–Transformer`, `EEG-ViT`), nghiên cứu lấy mẫu `256 Hz` vs `128 Hz`, nhánh `B1`/`B2`/`B2_S2`/`B3_S2`, `85` DOI đã kiểm chứng toàn văn và bộ kiểm thử `161/161` tests đã được lưu trữ vĩnh viễn trên GitHub trước khi tinh gọn repository bàn giao:

- **Commit SHA:** `396abd82fd7831ff91e7585664f1a370d679592f`
- **Tag đã phát hành:** `v1.0-full-research-phase01-06.1`
- **Nhánh lưu trữ (archive branch):** `archive/full-research-phase01-06.1`
