# Bộ Báo cáo Thực nghiệm & Giáo trình Học tập — `CNN–TCN` Temporal-Only (`ABL3` & `B3`)

Thư mục này tổng hợp đầy đủ cơ sở phương pháp luận, kết quả thực nghiệm chính thức và tài liệu hướng dẫn tự học/bảo vệ đồ án cho đề tài dự đoán cơn động kinh từ tín hiệu EEG bề mặt trên bệnh nhân **`CHB-MIT / chb01`** sử dụng kiến trúc **`Multi-Scale CNN–TCN` Temporal-Only (`128 Hz`, `5` băng tần, `128.097` tham số, `use_entropy = False`)**.

> **Phạm vi nghiên cứu:** Toàn bộ nội dung dưới đây thuộc nghiên cứu học thuật hồi cứu (retrospective biomedical research) trên tập dữ liệu mở `CHB-MIT` (`chb01`, `42` tệp `.edf`, `7` cơn động kinh). Hệ thống không phải thiết bị y tế lâm sàng và không thay thế chẩn đoán y khoa.

---

## 1. Cấu trúc Bộ Tài liệu

| # | Tài liệu | Nội dung chính | Mục đích sử dụng |
|---|---|---|---|
| 00 | [README.md](README.md) *(tài liệu này)* | Tổng quan bộ tài liệu, liên kết 3 notebook thực nghiệm, nguồn kết quả chính thức và bản đồ mã nguồn | Đọc đầu tiên để nắm bố cục đồ án |
| 01 | [01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md](01_KIEN_TRUC_CNN_TCN_ABL3_VA_B3.md) | Đặc tả vật lý `chb01` (`42` EDF, `22` kênh lưỡng cực, `41` khoảng gián đoạn), giao thức `A1` 5-fold chống rò rỉ, kiến trúc `CNN–TCN` (`128.097` tham số), hàm mất mát `SOPFocusedPairwiseRankHuberLoss` và 3 khác biệt DSP giữa `ABL3` và `B3` | Trình bày chương Phương pháp & Kiến trúc |
| 02 | [02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md](02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md) | Kết quả thực nghiệm chính thức chạy trên Google Colab ngày `14/12/2026` (`ABL3` vs `B3`), phân tích độ bền đa seed (`42, 123, 2026`), tương đương `Path A` (Cache) vs `Path B` (Streaming 42 raw EDF không oracle), đối chiếu `APT` vs `Strict LTT` và các giới hạn khoa học | Trình bày chương Thực nghiệm & Thảo luận |
| 03 | [03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md](03_GIAO_TRINH_TU_HOC_VA_BAO_VE_DO_AN.md) | Giáo trình tự học từng bước (tín hiệu EEG → lọc nhân quả → trường tiếp nhận TCN → đánh giá lâm sàng), hướng dẫn đọc từng bước trong 3 notebook Colab và bộ 10 câu hỏi–trả lời bảo vệ đồ án | Ôn tập kiến thức, tự chạy lại thực nghiệm & bảo vệ trước giảng viên |

---

## 2. Hệ thống 3 Notebook Thực nghiệm & Nguồn Kết quả Chính thức

| Notebook | Cấu hình thực nghiệm | Nguồn kết quả thực nghiệm chính thức trên Google Drive (`14/12/2026`) |
|---|---|---|
| [colab/01_Data_Preprocessing.ipynb](../colab/01_Data_Preprocessing.ipynb) | [data_manifests/chb01_records.json](../data_manifests/chb01_records.json) & [artifacts/phase01/chb01_channel_spec.json](../artifacts/phase01/chb01_channel_spec.json) | `EEG_Research/raw/chb01/` & cache `128 Hz` 5 băng tần (`A`, `B`) |
| [colab/02_Train_Test_ABL3.ipynb](../colab/02_Train_Test_ABL3.ipynb) | [configs/phase05_1_cnn_tcn_temporal_only_a1.yaml](../configs/phase05_1_cnn_tcn_temporal_only_a1.yaml) | `EEG_Research/personal_verification/ABL3_seed42/run_20261214_074252` |
| [colab/03_Train_Test_B3.ipynb](../colab/03_Train_Test_B3.ipynb) | [configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml](../configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml) | `EEG_Research/personal_verification/B3_seed42/run_20261214_094802` |

---

## 3. Bản đồ Thành phần Mã nguồn Cốt lõi

| Thành phần | Đường dẫn trong repository | Vai trò trong thực nghiệm `ABL3` & `B3` |
|---|---|---|
| Trang tổng quan | [README.md](../README.md) | Tóm tắt phương pháp, kết quả chính thức ngày `14/12/2026` và quy trình chạy Colab |
| Cấu hình YAML | [configs/phase04_evaluation.yaml](../configs/phase04_evaluation.yaml)<br>[configs/phase05_1_cnn_tcn_temporal_only_a1.yaml](../configs/phase05_1_cnn_tcn_temporal_only_a1.yaml)<br>[configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml](../configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml) | Cố định toàn bộ siêu tham số huấn luyện, hiệu chuẩn `TemperatureScaling` và chính sách báo động `APT`/`LTT` |
| Manifest dữ liệu `chb01` | [data_manifests/chb01_records.json](../data_manifests/chb01_records.json)<br>[data_manifests/chb01_checksums.sha256](../data_manifests/chb01_checksums.sha256)<br>[data_manifests/chb01_seizure_events.csv](../data_manifests/chb01_seizure_events.csv) | Danh mục `42` tệp `.edf` chính thức, mã băm `SHA-256` gốc từ PhysioNet và thời điểm `7` cơn động kinh |
| Trục thời gian & Chia tập `A1` | [artifacts/phase01/chb01_channel_spec.json](../artifacts/phase01/chb01_channel_spec.json)<br>[artifacts/phase01/chb01_patient_timeline.json](../artifacts/phase01/chb01_patient_timeline.json)<br>[artifacts/phase01/chb01_split_manifest_A1.json](../artifacts/phase01/chb01_split_manifest_A1.json) | Chuẩn hóa `22` kênh lưỡng cực (loại bản sao `T8-P8`), trục thời gian `145.988 s` với `41` khoảng gián đoạn và 5 folds `A1` rời nhau |
| Biên bản đối chứng bổ trợ | [artifacts/phase01/lookahead_synthetic_audit.json](../artifacts/phase01/lookahead_synthetic_audit.json)<br>[artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json](../artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json)<br>[artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json)<br>[artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json) | Bằng chứng định lượng cho rò rỉ tương lai `+6,6016 s`, khảo sát độ bền 3-seed (`42, 123, 2026`), chuyển giao Zero-Shot và tương đương Cache vs Streaming |
| Thư viện lõi `src/` | [src/models/cnn_tcn.py](../src/models/cnn_tcn.py)<br>[src/preprocessing/causal_dsp.py](../src/preprocessing/causal_dsp.py)<br>[src/preprocessing/branch_b_pipeline.py](../src/preprocessing/branch_b_pipeline.py)<br>[src/streaming/engine.py](../src/streaming/engine.py)<br>[src/training/losses.py](../src/training/losses.py)<br>[src/evaluation/evaluator.py](../src/evaluation/evaluator.py) | Hiện thực `MultiScaleCNNTCNModel`, bộ lọc nhân quả SOS/FIR, `CausalStreamingEngine` không oracle, hàm mất mát và bộ đánh giá sự kiện |
| Tập lệnh thực thi `scripts/` | [scripts/run_deterministic.py](../scripts/run_deterministic.py)<br>[scripts/run_phase05_suite.py](../scripts/run_phase05_suite.py)<br>[scripts/run_phase06_branch_b.py](../scripts/run_phase06_branch_b.py)<br>[scripts/run_inference.py](../scripts/run_inference.py)<br>[scripts/run_evaluation.py](../scripts/run_evaluation.py) | Điểm vào CLI thống nhất được gọi từ 3 notebook thực nghiệm trên Google Colab |

---

## 4. Lưu trữ Lịch sử Khảo sát Mở rộng

Toàn bộ lịch sử nghiên cứu mở rộng trước khi thu gọn kho lưu trữ về hai cấu hình `ABL3` và `B3` (bao gồm 4 kiến trúc `CNN–BiLSTM`, `CNN–TCN`, `CNN–Transformer`, `EEG-ViT` và các phép thử ablation đầy đủ) được bảo toàn vĩnh viễn tại nhánh lưu trữ `archive/full-research-phase01-06.1` và tag `v1.0-full-research-phase01-06.1` (commit `396abd82fd7831ff91e7585664f1a370d679592f`).
