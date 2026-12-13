# Bộ Báo Cáo Chốt Dự Án & Giáo Trình Học Tập (`Predict-seizure`, Phase 01–06.1)

> **Phạm vi nghiên cứu & Tuyên bố ranh giới lâm sàng (`Clinical Boundary`):** Toàn bộ mã nguồn, trọng số mô hình, hệ thống *streaming* nhân quả và số liệu trong kho mã này là **sản phẩm nghiên cứu y sinh hồi cứu trên một bệnh nhi đơn lẻ (`CHB-MIT / chb01`)** — **KHÔNG** phải thiết bị y tế được chứng nhận, không phải hệ thống cảnh báo lâm sàng và không dùng để chẩn đoán hay điều trị bệnh nhân.
>
> **Kho lưu trữ & Trạng thái phát hành:** `https://github.com/phamhungcrab/Predict-seizure` (nhánh `research/chb01` và `main`; nhánh `upstream` gốc giữ nguyên). Tập tin gốc bất biến [`pipeline_3e_v17`](../pipeline_3e_v17) giữ nguyên SHA-1 `2f12a62c40518fa9da7c7af423e68a71f1c0493a`.

---

## 1. Mục Lục 6 Tài Liệu Bàn Giao Chính Thức

Thư mục này tổng hợp toàn bộ kết quả đã kiểm chứng độc lập, phả hệ kiến trúc, bảng đối chiếu mục tiêu lịch sử, hướng dẫn tái lập thực chiến trên Google Colab / Google Drive và giáo trình tự học từ nền tảng EEG đến học sâu nhân quả thời gian thực:

| STT | Tài liệu | Nội dung cốt lõi | Đối tượng đọc |
| :---: | :--- | :--- | :--- |
| **0** | [`README.md`](README.md) | Bản đồ kho mã, thông số dữ liệu `chb01`, danh mục Colab notebook và lệnh kiểm chứng nhanh. | Mọi thành viên / Reviewer |
| **1** | [`01_UPSTREAM_A0_BRANCH_A_VA_BRANCH_B.md`](01_UPSTREAM_A0_BRANCH_A_VA_BRANCH_B.md) | Phả hệ đầy đủ: `pipeline_3e_v17` gốc $\to$ `A0` (`7`-fold) $\to$ **Branch A** (`A1` ngoại tuyến `4` mô hình) $\to$ **Branch B** (nhân quả `Stage-1` / `Stage-2` & Walk-Forward) + bảng 3 nhân tố DSP `ABL3 -> B3`. | Kỹ sư ML / Nhà nghiên cứu |
| **2** | [`02_BANG_KET_QUA_CHU_CHOT_VA_DOI_CHIEU_DOCX.md`](02_BANG_KET_QUA_CHU_CHOT_VA_DOI_CHIEU_DOCX.md) | Bảng số liệu chuẩn hóa (3-seed `ddof=0`, Zero-Shot `A -> B`, Stage-2 `B2_S2`/`B3_S2`, Walk-Forward), đối chiếu trung thực 5 mục tiêu `DOCX` (**`NOT_FULLY_ACHIEVED`**), phân tách `AP` / `Trap PR-AUC` / `OOF AP`, và `APT` vs `Strict/Heuristic LTT`. | Reviewer / Hội đồng đánh giá |
| **3** | [`03_TOM_TAT_HANH_TRINH_PHASE_01_DEN_06_1.md`](03_TOM_TAT_HANH_TRINH_PHASE_01_DEN_06_1.md) | Hành trình kiểm toán và nâng cấp qua 6 pha (`01`–`06.1`): những lỗi nghiêm trọng đã phát hiện, cơ chế sửa chữa, kết quả chứng minh và 6 hiệu đính trung thực về benchmark/báo cáo khoa học. | Quản lý dự án / Reviewer |
| **4** | [`04_HUONG_DAN_COLAB_GOOGLE_DRIVE_VA_TAI_LAP.md`](04_HUONG_DAN_COLAB_GOOGLE_DRIVE_VA_TAI_LAP.md) | Quy trình từng bước nạp trọng số `best_inner_val.pt`, `calibration_result.json`, `apt_result.json`, `predictions.npz` từ Google Drive (`EEG_Research/`), chạy `CausalStreamingEngine.from_trained_fold(...)`, 6 notebook Colab và 2 lệnh CLI kiểm chứng độc lập. | Người tái lập thực nghiệm |
| **5** | [`05_GIAO_TRINH_HOC_TAP_EEG_TU_CO_BAN_VA_GIOI_HAN.md`](05_GIAO_TRINH_HOC_TAP_EEG_TU_CO_BAN_VA_GIOI_HAN.md) | Giáo trình tự học tiếng Việt từ cơ bản đến chuyên sâu (điện não 10–20, Nyquist `256 Hz`, lọc nhân quả `sosfilt`, EWMA, Entropy, 4 kiến trúc DL, `SOPRankHuber`, `APT`/`LTT`, `Firing Power`, `Snyder p`) và danh mục đầy đủ các giới hạn khoa học – lâm sàng còn lại. | Người mới bắt đầu / Sinh viên |

---

## 2. Cấu Trúc Kho Mã & Dữ Liệu Đầu Vào (`CHB-MIT / chb01`)

### 2.1 Cấu trúc thư mục chuẩn của kho mã

| Thư mục / Tệp | Vai trò | Trạng thái |
| :--- | :--- | :--- |
| [`pipeline_3e_v17`](../pipeline_3e_v17), [`README.md`](../README.md), [`requirements.txt`](../requirements.txt) | Mã nguồn tham chiếu TensorFlow/Keras ban đầu và cấu hình gốc của kho nguồn. | **Bất biến** (`SHA-1: 2f12a62...`) |
| [`src/`](../src/) | Thư viện PyTorch lõi: `data/`, `repro/`, `preprocessing/`, `models/`, `training/`, `evaluation/`, `streaming/`. | Đã kiểm toán AST (`0` err, `0` warn) |
| [`configs/`](../configs/) | 16 tệp YAML khóa cấu hình từ Phase 02 đến Phase 06 (`A0`, `A1`, `B1`–`B3`, `B2_S2`, `B3_S2`). | Khóa bằng `config_fingerprint` |
| [`scripts/`](../scripts/) | Bộ CLI thực thi xác định (`run_deterministic.py`, `run_phase06_branch_b.py`, kiểm toán & benchmark). | Xác thực đầu vào fail-closed |
| [`colab/`](../colab/) | 6 sổ tay Google Colab tương tác từ kiểm toán dữ liệu đến *streaming* nhân quả thời gian thực. | Đã ghim commit trước import |
| [`artifacts/`](../artifacts/) | Toàn bộ biên bản JSON có chữ ký `.sha256.json` và hình vẽ chuẩn báo cáo (`phase01`..`phase06`). | Tương thích đọc máy 100% |
| [`docs/`](../docs/) | Báo cáo chi tiết từng pha ([`PHASE01_REPORT.md`](../docs/PHASE01_REPORT.md)..[`PHASE06_REPORT.md`](../docs/PHASE06_REPORT.md)), [`RESEARCH_REFERENCES.md`](../docs/RESEARCH_REFERENCES.md) (`85` DOIs) và [`REVIEW_FOR_CHATGPT.md`](../docs/REVIEW_FOR_CHATGPT.md). | `0` trích dẫn giữ chỗ |
| [`data_manifests/`](../data_manifests/) | Danh mục băm SHA-256 toàn bộ `42` tệp EDF, ánh xạ `22` kênh chuẩn và bảng `7` cơn co giật. | Khớp `dataset_fingerprint` |

### 2.2 Hồ sơ tài nguyên & đặc tả bộ dữ liệu `CHB-MIT / chb01` (`VERIFIED`)

| Thông số | Giá trị đã xác minh từ [`data_manifests/chb01_records.json`](../data_manifests/chb01_records.json) |
| :--- | :--- |
| **Đối tượng & Số tệp EDF** | 1 bệnh nhi (`chb01`, nữ 11 tuổi); **`42` tệp EDF** (`chb01_01.edf`..`chb01_46.edf`, PhysioNet bỏ số `28, 35, 44, 45`; `record_id`: `chb01_rec_001`..`chb01_rec_042`). |
| **Tổng thời lượng ghi EEG thực tế** | **`145,988 s` (`40.5522 h`)** trải trên đồng hồ bệnh nhân `[0.000 h, 45.549 h]` gồm **`41 / 41` chuyển tiếp có khoảng ngắt vật lý `> 0.050 s`** (nhỏ nhất `>= 5 s`). |
| **Tần số lấy mẫu & Số kênh chuẩn** | **`256.0 Hz`** nguyên bản (Nyquist `128 Hz`); **`22` kênh lưỡng cực 10–20** sau khử trùng lặp kênh `T8-P8` (EDF gốc có `23` kênh với `T8-P8-0` và `T8-P8-1` trùng hệt nhau). |
| **Số cơn động kinh vật lý** | **`7` cơn** (`chb01_evt_01`..`chb01_evt_07`) nhóm thành **`5` cụm phụ thuộc** (`A1`: `grp_01 [evt_01,02]`, `grp_02 [evt_03,04]`, `grp_03 [evt_05]`, `grp_04 [evt_06]`, `grp_05 [evt_07]`). |
| **Cấu hình cửa sổ & nhãn chuẩn** | Cửa sổ **`10.0 s`** (`2,560` mẫu @ `256 Hz`), bước nhảy **`5.0 s`** (`1,280` mẫu), tiền cơn **`SOP = 1,800 s` (`30 phút`)**, vùng đệm **`SPH = 60 s`**, hậu cơn **`post_ictal = 120 s`**, độ trơ **`900 s`**. |
| **Phân tách 3 số đếm cửa sổ** | **`29,155`** bước quyết định vật lý toàn dòng (không loại *ictal/postictal*) vs **`28,887`** cửa sổ đánh giá (đã loại *ictal/postictal*, còn `SPH`) vs **`28,803`** cửa sổ xếp hạng nhị phân (đã loại `84` cửa sổ `SPH`; tỷ lệ tiền cơn `2,378 / 28,803 = 8.26%`). |
| **Tài nguyên tính toán thực tế** | Huấn luyện PyTorch `fp32` trên Google Colab `Tesla T4` (`15 GiB` VRAM): đỉnh VRAM chỉ `196–790 MiB` (`< 5.5%`), tốc độ `5.13–7.05 s/epoch` cho `B1/B2` (`EEG-ViT` 42-EDF). Suy luận *streaming* `batch_size=1` tốn `<= 11.28 MiB` VRAM GPU và chạy mượt trên CPU (`8.31 ms/bước` cho `B2_no_ent`, `0` trễ hạn `< 5,000 ms`). |

---

## 3. Danh Mục 6 Notebook Google Colab & Lệnh Tái Lập Nhanh

### 3.1 Bộ 6 Notebook chính thức trong [`colab/`](../colab/)

1. [`colab/01_dataset_audit.ipynb`](../colab/01_dataset_audit.ipynb) — Kiểm tra toàn vẹn SHA-256 của 42 EDF, trích xuất danh mục kênh chuẩn và báo cáo khoảng ngắt.
2. [`colab/02_preprocessing.ipynb`](../colab/02_preprocessing.ipynb) — Xây dựng kho *shard* `.npy` `memmap` 4 tầng có phục hồi khi ngắt kết nối và đồng bộ Google Drive.
3. [`colab/03_train.ipynb`](../colab/03_train.ipynb) — Huấn luyện xác định PyTorch (`SeedSequence` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`) theo cấu hình YAML khóa.
4. [`colab/04_inference.ipynb`](../colab/04_inference.ipynb) — Suy luận tuần tự tách biệt, xuất bảng 23 cột (`predictions.{csv,jsonl,npz}` + `predictions_manifest.sha256.json`).
5. [`colab/05_evaluate.ipynb`](../colab/05_evaluate.ipynb) — Hiệu chuẩn (`TemperatureScaling`/`MonotonicPlatt` trên `inner_validation`), chọn ngưỡng (`APT` / `Strict LTT` / `Heuristic LTT` trên `calibration`) và đánh giá 1 lần duy nhất trên `outer_test`.
6. [`colab/06_branch_b_causal_streaming.ipynb`](../colab/06_branch_b_causal_streaming.ipynb) — Quy trình hợp nhất Branch B (`build_cache`, `train_or_resume`, `inference_only`, `evaluate_only`, `streaming_replay_demo` với tách biệt rõ `ENGINEERING_BENCHMARK_RANDOM_INIT` vs `TRAINED_MODEL_REPLAY`, và `compare_matched_a_vs_b`).

### 3.2 Lệnh kiểm chứng nhanh trên máy cục bộ / Colab

```bash
# 1. Chạy bộ kiểm thử đơn vị & hợp đồng toàn diện
pytest tests/test_phase06_causal_dsp_and_invariance.py \
       tests/test_phase06_streaming_no_oracle_and_resume.py \
       tests/test_phase06_1_checkpoint_and_cache_streaming_parity.py \
       tests/test_phase06_1_notebook_and_trained_cli.py -v

# 2. Kiểm tra tái lập độc lập từ trọng số best_inner_val.pt (Phase 06.1)
python scripts/run_phase06_branch_b.py \
  --action verify-trained-headline \
  --baseline-id B2_S2 \
  --trained-suite-dir <path/to/b2_s2/A1/seed_42> \
  --cache-root <path/to/cache> \
  --output-dir artifacts/phase06_1

# 3. Đối chiếu 13 điểm kiểm tra giữa Path A (cache) và Path B (raw .edf streaming không oracle)
python scripts/run_phase06_branch_b.py \
  --action compare-cache-vs-streaming \
  --baseline-id B2_S2 \
  --trained-suite-dir <path/to/b2_s2/A1/seed_42> \
  --edf-dir <path/to/raw/chb01> \
  --cache-root <path/to/cache> \
  --output-dir artifacts/phase06_1 \
  --render-demo-png
```

---

## 4. Liên Kết Nhanh Tới Các Báo Cáo Gốc & Biên Bản Độc Lập

- **Tổng hợp kiểm toán từng pha:** [`PHASE01_REPORT.md`](../docs/PHASE01_REPORT.md) | [`PHASE02_REPORT.md`](../docs/PHASE02_REPORT.md) | [`PHASE03_REPORT.md`](../docs/PHASE03_REPORT.md) | [`PHASE04_REPORT.md`](../docs/PHASE04_REPORT.md) | [`PHASE05_REPORT.md`](../docs/PHASE05_REPORT.md) | [`PHASE06_REPORT.md`](../docs/PHASE06_REPORT.md)
- **Tài liệu đối chiếu tổng thể & Thư mục tham khảo:** [`REVIEW_FOR_CHATGPT.md`](../docs/REVIEW_FOR_CHATGPT.md) | [`RESEARCH_REFERENCES.md`](../docs/RESEARCH_REFERENCES.md) | [`PROJECT_SPEC.md`](../PROJECT_SPEC.md) | [`PROJECT_STATE.md`](../PROJECT_STATE.md)
- **Biên bản xác minh độc lập (zero-import):** [`artifacts/phase05/independent_verification_receipt.json`](../artifacts/phase05/independent_verification_receipt.json) | [`artifacts/phase05_1/independent_verification_receipt.json`](../artifacts/phase05_1/independent_verification_receipt.json) | [`artifacts/phase06/independent_verification_receipt.json`](../artifacts/phase06/independent_verification_receipt.json)
- **Biên bản thực nghiệm Colab CPU Phase 06.1 (`152ebf4`):** [`p06_1_b2_s2_and_b3_weight_verification.json`](../artifacts/phase06_1/p06_1_b2_s2_and_b3_weight_verification.json) | [`p06_1_cache_vs_raw_streaming_equivalence.json`](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json) | [`p06_1_notebook_workflow_verification.json`](../artifacts/phase06_1/p06_1_notebook_workflow_verification.json) | [`p06_1_drive_only_checkpoint_restore_receipt.json`](../artifacts/phase06_1/p06_1_drive_only_checkpoint_restore_receipt.json) | [`fig01_b2_s2_trained_streaming_vs_cache_replay.png`](../artifacts/phase06_1/figures/fig01_b2_s2_trained_streaming_vs_cache_replay.png)
