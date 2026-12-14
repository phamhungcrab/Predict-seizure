# Bộ Báo cáo Chốt & Giáo trình Học tập — `CNN–TCN` Temporal-Only (`ABL3` vs `B3`)

Thư mục này là **điểm đọc chính thức** dành cho sinh viên, người kế thừa mã nguồn và giảng viên phản biện để nắm trọn vẹn thiết kế khoa học, kết quả thực nghiệm và quy trình chạy lại trên Google Colab của mô hình **`Multi-Scale CNN–TCN` Temporal-Only (`128 Hz`, `5` băng tần, `128.097` tham số)** trên bệnh nhân **`CHB-MIT / chb01`**.

> **Lưu ý về phạm vi nghiên cứu:** Toàn bộ nội dung dưới đây phản ánh nghiên cứu hồi cứu (retrospective biomedical research) trên dữ liệu công khai `CHB-MIT` (`chb01`, `7` cơn động kinh vật lý). Đây **không phải sản phẩm lâm sàng được chứng nhận** và **không thay thế quyết định y khoa**.

---

## 1. Mục lục 4 tài liệu bàn giao

| # | Tài liệu | Nội dung cốt lõi | Đối tượng đọc khuyến nghị |
|---|---|---|---|
| 00 | [README.md](README.md) *(tài liệu này)* | Bản đồ kho lưu trữ sau tinh gọn, trạng thái 3 Colab notebooks, mốc tham chiếu lưu trữ full research `Phase 01–06.1` | Mọi người đọc (đọc đầu tiên) |
| 01 | [01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md](01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md) | Cấu trúc dữ liệu `chb01` (`42` EDF, `22` kênh, `41` khoảng gián đoạn), giao thức `A1` 5-fold chống rò rỉ, kiến trúc `CNN–TCN` (`128.097` params, zero-entropy), hàm mất mát `SOPFocusedPairwiseRankHuberLoss`, 3 khác biệt DSP từ `ABL3` sang `B3` và `CausalStreamingEngine` | Sinh viên tìm hiểu kiến trúc & giảng viên chấm kỹ thuật |
| 02 | [02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md](02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md) | Kết quả chi tiết `ABL3` vs `B3` (`seed = 42`, đa seed `42/123/2026`, Zero-Shot `ABL3 → B3`), chứng nhận tương đương bit-exact `0,0` giữa Path A (Cache) và Path B (Streaming 42 raw EDF không oracle), phân tích `TemperatureScaling` + `APT` vs `Strict LTT` (`0/7`), đối chiếu trung thực 5 chỉ tiêu `DOCX` (`NOT_FULLY_ACHIEVED`) và các giới hạn khoa học | Giảng viên phản biện & báo cáo tổng kết đồ án |
| 03 | [03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md](03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md) | Giáo trình tiếng Việt đi từ gốc (EEG → DSP → TCN → Đánh giá lâm sàng), hướng dẫn đọc hiểu **từng cell** của `01_Data_Preprocessing.ipynb`, `02_Train_Test_ABL3.ipynb`, `03_Train_Test_B3.ipynb` và bộ câu hỏi/trả lời mẫu bảo vệ đồ án | Sinh viên tự học, chạy lại thực nghiệm & chuẩn bị bảo vệ |

---

## 2. Bản đồ 3 Google Colab Notebooks & Trạng thái kiểm chứng

| Notebook trong repository | Trạng thái kiểm chứng hiện tại | Cấu hình YAML gắn kèm | Thư mục lưu đầu ra cô lập trên Google Drive |
|---|---|---|---|
| [colab/01_Data_Preprocessing.ipynb](../colab/01_Data_Preprocessing.ipynb) | **`STATIC_CHECKED_NOT_EXECUTED`** | `data_manifests/chb01_records.json` & `artifacts/phase01/chb01_channel_spec.json` | `EEG_Research/personal_verification/cache_default/` hoặc `cache_rebuild_<YYYYMMDD_HHMMSS>/` |
| [colab/02_Train_Test_ABL3.ipynb](../colab/02_Train_Test_ABL3.ipynb) | **`STATIC_CHECKED_NOT_EXECUTED`** | [configs/phase05_1_cnn_tcn_temporal_only_a1.yaml](../configs/phase05_1_cnn_tcn_temporal_only_a1.yaml) | `EEG_Research/personal_verification/ABL3_seed42/<RUN_ID>/` |
| [colab/03_Train_Test_B3.ipynb](../colab/03_Train_Test_B3.ipynb) | **`STATIC_CHECKED_NOT_EXECUTED`** | [configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml](../configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml) | `EEG_Research/personal_verification/B3_seed42/<RUN_ID>/` |

> **Giải thích nhãn `STATIC_CHECKED_NOT_EXECUTED`:** Cả 3 notebook được tạo ở bản tinh gọn đều ở trạng thái sạch (`execution_count: null`, `outputs: []`), đã vượt qua kiểm tra cấu trúc JSON, phân tích cú pháp Python (`ast.parse`) và rà soát đường dẫn/tham số CLI so với mã nguồn hiện hành, **không tự nhận đã chạy live trên Google Colab**. Kết quả tham chiếu trong bảng so sánh được trích trực tiếp từ các biên bản thực nghiệm đã chạy và kiểm chứng độc lập trên GPU `Tesla T4` & CPU Xeon ở Phase 05.1–06.1 (lưu trong thư mục [artifacts/](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json)).

---

## 3. Bản đồ các thành phần cốt lõi trong repository sau tinh gọn

| Nhóm tệp | Đường dẫn thực tế | Vai trò trực tiếp đối với `ABL3` & `B3` |
|---|---|---|
| Trang tổng quan gốc | [README.md](../README.md) | Hướng dẫn chạy 6 kịch bản, badge Colab, bảng kết quả chốt |
| Cấu hình đánh giá & mô hình | [configs/phase04_evaluation.yaml](../configs/phase04_evaluation.yaml)<br>[configs/phase05_1_cnn_tcn_temporal_only_a1.yaml](../configs/phase05_1_cnn_tcn_temporal_only_a1.yaml)<br>[configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml](../configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml) | Khóa 100% siêu tham số huấn luyện, suy luận, hiệu chuẩn xác suất và chính sách báo động `v4.1.0` |
| Manifest dữ liệu `chb01` | [data_manifests/chb01_records.json](../data_manifests/chb01_records.json)<br>[data_manifests/chb01_checksums.sha256](../data_manifests/chb01_checksums.sha256)<br>[data_manifests/chb01_seizure_events.csv](../data_manifests/chb01_seizure_events.csv) | Danh mục `42` EDF chuẩn, mã băm SHA-256 chống hỏng dữ liệu, tọa độ `7` cơn động kinh đã đối chiếu kép |
| Biên bản chia fold & kênh | [artifacts/phase01/chb01_channel_spec.json](../artifacts/phase01/chb01_channel_spec.json)<br>[artifacts/phase01/chb01_patient_timeline.json](../artifacts/phase01/chb01_patient_timeline.json)<br>[artifacts/phase01/chb01_split_manifest_A1.json](../artifacts/phase01/chb01_split_manifest_A1.json) | Khử trùng lặp kênh `T8-P8`, trục thời gian `145.988 s` với `41` khoảng trống, 5 fold `A1` rời nhau tuyệt đối |
| Biên bản kết quả đã khóa | [artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json](../artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json)<br>[artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json)<br>[artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json) | Bằng chứng định lượng gốc cho `ABL3`, `B3`, đa seed, Zero-Shot và tương đương Path A vs Path B |
| Mã nguồn lõi | [src/models/cnn_tcn.py](../src/models/cnn_tcn.py)<br>[src/preprocessing/causal_dsp.py](../src/preprocessing/causal_dsp.py)<br>[src/preprocessing/branch_b_pipeline.py](../src/preprocessing/branch_b_pipeline.py)<br>[src/streaming/engine.py](../src/streaming/engine.py)<br>[src/training/losses.py](../src/training/losses.py)<br>[src/evaluation/evaluator.py](../src/evaluation/evaluator.py) | Hiện thực `MultiScaleCNNTCNModel`, chuỗi lọc nhân quả SOS/FIR, máy streaming không oracle, hàm mất mát và bộ chấm điểm lâm sàng |
| CLI thực thi chính | [scripts/run_deterministic.py](../scripts/run_deterministic.py)<br>[scripts/run_phase05_suite.py](../scripts/run_phase05_suite.py)<br>[scripts/run_phase06_branch_b.py](../scripts/run_phase06_branch_b.py)<br>[scripts/run_inference.py](../scripts/run_inference.py)<br>[scripts/run_evaluation.py](../scripts/run_evaluation.py) | Các điểm gọi lệnh thống nhất được dùng trực tiếp bên trong 3 notebook Colab |

---

## 4. Điểm lưu trữ vĩnh viễn toàn bộ nghiên cứu `Phase 01–06.1`

Trước khi tinh gọn repository về cặp mô hình trọng tâm `ABL3` và `B3`, toàn bộ công trình nghiên cứu đầy đủ (bao gồm `4` họ mô hình `CNN–BiLSTM`, `CNN–TCN`, `CNN–Transformer`, `EEG-ViT`, so sánh `256 Hz` vs `128 Hz`, biến thể `B1`/`B2`/`B2_S2`/`B3_S2`, `85` tài liệu khoa học đối chiếu DOI toàn văn và bộ `161/161` pytest kiểm chứng độc lập) đã được đóng băng và đẩy lên remote GitHub:

- **Commit SHA cố định:** `396abd82fd7831ff91e7585664f1a370d679592f`
- **Annotated Tag:** `v1.0-full-research-phase01-06.1`
- **Archive Branch:** `archive/full-research-phase01-06.1`

Bất cứ khi nào cần tra cứu lại lịch sử ablation đầy đủ hoặc kết quả của 3 kiến trúc còn lại, người đọc có thể checkout trực tiếp tag `v1.0-full-research-phase01-06.1` mà không ảnh hưởng nhánh bàn giao tinh gọn `main`.
