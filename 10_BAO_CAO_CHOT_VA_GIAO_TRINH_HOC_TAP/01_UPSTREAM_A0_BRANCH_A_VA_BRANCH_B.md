# 01. Phả Hệ Kỹ Thuật: Upstream `v17` $\to$ `A0` $\to$ Branch A $\to$ Branch B

> **Mục tiêu tài liệu:** Làm rõ mối quan hệ kế thừa, khác biệt thiết kế, ranh giới so sánh hợp lệ và danh mục tệp cấu hình khóa giữa 4 thế hệ đường ống trong dự án (`Upstream Legacy v17`, `PyTorch A0 Reference`, `Branch A Offline Research`, và `Branch B Zero-Lookahead Causal Streaming`).
> **Lưu ý kiểm toán tham số (`VERIFIED`):** Mọi số đếm tham số huấn luyện (*trainable parameters*) trong tài liệu này được đo trực tiếp bằng `build_model_from_config(...)` trên các tệp YAML khóa tại [`configs/`](../configs/) với `C = 22` kênh chuẩn.

---

## 1. Sơ Đồ Tiến Hóa 4 Thế Hệ Hệ Thống

```mermaid
flowchart LR
    U["Upstream Legacy: pipeline_3e_v17 (TF/Keras, DOCX lịch sử)"] --> A0["PyTorch A0 Reference (7-fold file-local, sửa lỗi kỹ thuật)"]
    A0 --> BA["Branch A: Offline Research (A1 5-fold cụm cơn, 4 kiến trúc + SR1)"]
    BA --> BB1["Branch B Stage-1: Lọc nhân quả SOS IIR (B1, B2, B3 + Min-Phase FIR)"]
    BB1 --> BB2["Branch B Stage-2: Streaming thực sự (B2_S2, B3_S2 EWMA, 0-Oracle)"]
    BB1 --> WF["Walk-Forward Chronological (WF_B2, WF_B3: 3/7 cơn tương lai)"]
```

---

## 2. Chi Tiết Từng Nhánh & Ranh Giới So Sánh Trung Thực

### 2.1 Upstream Legacy Reference — [`pipeline_3e_v17`](../pipeline_3e_v17)

- **Bản chất:** Kịch bản đơn khối viết bằng TensorFlow/Keras (`1,390` dòng), được bảo toàn **bất biến** (`git hash-object` = `2f12a62c40518fa9da7c7af423e68a71f1c0493a`).
- **Tuyên bố trung thực bắt buộc:**
  1. Dự án **KHÔNG** chạy lại toàn bộ quá trình huấn luyện TensorFlow/Keras của `pipeline_3e_v17` trên toàn bộ 42 EDF (vì chứa hàng loạt lỗi phương pháp đã kiểm toán ở Phase 01–04 như `AUD-01..27`: lọc không nhân quả `+6.6016 s`, `select_adaptive_sop` rò rỉ tương lai toàn tệp, gộp `thr_on` với ngưỡng Firing Power, `LTT` tự xây lưới từ `np.unique(calib)`, loại bỏ *ictal/postictal* bằng nhãn tiên tri trước suy luận).
  2. Các số liệu trong tài liệu trao đổi lịch sử `DOCX` (`5/7 = 71.4%`, `FAR = 0.410/h` trên giả thuyết tái dựng `29/42` EDF / `24.41 h` interictal, `ROC-AUC = 0.792 ± 0.114`, `PR-AUC = 0.272 ± 0.146`, `Median WT = 570 s`) chỉ đóng vai trò **mốc tham chiếu lịch sử** — KHÔNG phải mốc thực nghiệm cùng quy trình chia dữ liệu với `42/42` EDF.

### 2.2 PyTorch `A0` Reference — `7`-Fold File-Local LOSO

- **Tệp cấu hình khóa:** [`configs/phase03_cnn_bilstm_a0_reference.yaml`](../configs/phase03_cnn_bilstm_a0_reference.yaml) (Phase 03) và [`configs/phase05_cnn_bilstm_a0_reference.yaml`](../configs/phase05_cnn_bilstm_a0_reference.yaml) (`M1_A0`, `72,001` tham số, `AsymmetricFocalHuberLoss`, `7` fold theo từng tệp chứa cơn).
- **Tuyên bố trung thực bắt buộc:**
  - `A0` là **mốc tham chiếu phương pháp luận bằng PyTorch đã sửa các lỗi rò rỉ nghiêm trọng** (tách rạch ròi 4 vai trò `fit_train` / `inner_validation` / `calibration` / `outer_test`, tách `TemperatureScaling` trên `inner_validation` khỏi `APT`/`LTT` trên `calibration`, bộ đánh giá khóa `v4.1.0` tách 3 ngưỡng Firing Power, bao phủ trọn `42/42` EDF / `37.39 h` interictal).
  - `A0` **KHÔNG** phải bản tái tạo y hệt trạng thái bộ sinh số ngẫu nhiên (RNG), trọng số hay kết quả số của bản TensorFlow cũ (ví dụ PyTorch cuDNN `nn.LSTM(bias=True)` lưu tách `bias_ih` + `bias_hh` nên có `72,001` tham số thay vì `71,745` của Keras).

### 2.3 Branch A — Nghiên Cứu Ngoại Tuyến Cải Tiến (`OFFLINE_NON_CAUSAL_REFERENCE`)

- **Giao thức chia dữ liệu `A1` (`5`-fold Leave-One-Event-Cluster-Out):** [`artifacts/phase01/chb01_split_manifest_A1.json`](../artifacts/phase01/chb01_split_manifest_A1.json) gom các cơn cách nhau `< 60 phút` hoặc có cửa sổ tiền cơn vắt ngang hai tệp liên tiếp (`rec_003–004`, `rec_014–016`, `rec_017–018`, `rec_020–021`) vào cùng một cụm phụ thuộc, loại bỏ rò rỉ xuyên ranh giới tệp của `A0` và bao phủ toàn bộ **`7/7` cơn** cùng **`42/42` EDF** (`36.7014 h` interictal).
- **Độ trễ tương lai DSP của Branch A:** Giữ nguyên tầng lọc MNE zero-phase của `v17` (`filter_data(0.5–70 Hz)` `1,691` taps nối tiếp `notch_filter([50, 60] Hz)` `1,691` taps $\implies$ nhân tích chập **`3,381` taps**, nhìn trước tương lai đúng **`6.6015625 s`** = `1,690` mẫu) để làm đối chứng sạch cho nghiên cứu kiến trúc và tách biệt với Branch B.
- **Bốn kiến trúc khóa + các biến thể đối chứng đơn biến Phase 05.1:**

| Mã chạy | Kiến trúc & Vai trò | Tệp cấu hình YAML | Đầu vào (`Rep`) & `sfreq` | Entropy (`66-D`) | Tham số huấn luyện (`VERIFIED`) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **`M1_A0`** | `CNN–BiLSTM` (`A0` `7`-fold Ref) | [`phase05_cnn_bilstm_a0_reference.yaml`](../configs/phase05_cnn_bilstm_a0_reference.yaml) | `R1` 5-band `128 Hz` | Bật | **`72,001`** |
| **`M1_A1`** | `CNN–BiLSTM` (`A1` `5`-fold Anchor) | [`phase05_cnn_bilstm_a1.yaml`](../configs/phase05_cnn_bilstm_a1.yaml) | `R1` 5-band `128 Hz` | Bật | **`72,001`** |
| **`M2_A1`** | `Multi-Scale CNN–TCN` (Dilations `1..24`) | [`phase05_cnn_tcn_a1.yaml`](../configs/phase05_cnn_tcn_a1.yaml) | `R1` 5-band `128 Hz` | Bật | **`136,001`** |
| **`ABL3`** | **`CNN–TCN` Temporal-Only (Zero-Entropy)** | [`phase05_1_cnn_tcn_temporal_only_a1.yaml`](../configs/phase05_1_cnn_tcn_temporal_only_a1.yaml) | `R1` 5-band `128 Hz` | **Tắt** | **`128,097`** |
| **`M3_A1`** | `CNN–Temporal Transformer` (`81` tokens) | [`phase05_cnn_transformer_a1.yaml`](../configs/phase05_cnn_transformer_a1.yaml) | `R1` 5-band `128 Hz` | Bật | **`170,465`** |
| **`M4_A1`** | `Lightweight EEG-ViT` (`2–72 Hz` STFT) | [`phase05_eeg_vit_a1.yaml`](../configs/phase05_eeg_vit_a1.yaml) | `R3` băng rộng `256 Hz` | Bật | **`176,481`** |
| **`SR1`** | **`Lightweight EEG-ViT` (`128 Hz` Broadband)** | `phase05_eeg_vit_a1` + `broadband_decimate_256_to_128hz` | Băng rộng `128 Hz` STFT | Bật | **`176,481`** |

*(Ghi chú hiệu đính kiểm toán: Số đếm thực tế của `M2_A1` là **`136,001`** [không phải `135,553`], `M3_A1` là **`170,465`** [không phải `156,129`], và `B2_S2` ở mục 2.4 dưới đây là **`168,577`** [không phải `167,841`] — vì bỏ nhánh Entropy MLP `66->64->32` + phần đầu ghép `32->48` giảm đúng `7,904` tham số: `176,481 - 7,904 = 168,577` và `136,001 - 7,904 = 128,097`.)*

### 2.4 Branch B — Nhân Quả Zero-Lookahead & Streaming Thời Gian Thực (`CAUSAL_ZERO_LOOKAHEAD`)

Branch B được thiết kế theo **chiến lược hai giai đoạn (Two-Stage Disentanglement)** tại [`configs/phase06_branch_b_matched_baselines.yaml`](../configs/phase06_branch_b_matched_baselines.yaml) để không bao giờ trộn lẫn chi phí của *lọc nhân quả* với chi phí của *kiến trúc/chuẩn hóa streaming*:

- **Stage 1 — Cô lập nhân quả lọc tại thời điểm ra quyết định (`Window-End Causality`):** Thay bộ lọc zero-phase MNE bằng bộ lọc nhân quả thuận chiều **`scipy_sosfilt_iir_butter4_notch_v1`** (`6` khâu SOS: Butterworth bandpass `0.5–70 Hz` bậc 4 + Notch IIR `50/60 Hz` `Q=30`, khởi tạo `first_sample_step_free`, reset sạch tại tất cả `41/41` khoảng ngắt vật lý), giữ nguyên kiến trúc, hàm mục tiêu (`SOPFocusedPairwiseRankHuberLoss`), lịch huấn luyện và 3 seed (`42, 123, 2026`) để ghép cặp 1-1 với Branch A:
  - **`B1`** ([`phase06_b1_eeg_vit_broadband_256hz_a1.yaml`](../configs/phase06_b1_eeg_vit_broadband_256hz_a1.yaml), `176,481` params) $\leftrightarrow$ ghép cặp **`M4_A1`** (`256 Hz` `EEG-ViT + Entropy`).
  - **`B2`** ([`phase06_b2_eeg_vit_broadband_128hz_a1.yaml`](../configs/phase06_b2_eeg_vit_broadband_128hz_a1.yaml), `176,481` params) $\leftrightarrow$ ghép cặp **`SR1`** (`128 Hz` băng rộng `EEG-ViT + Entropy`).
  - **`B2_minphase_fir`** (đối chứng đồng biên độ `seed=42`, `5,073` taps minimum-phase FIR, gợn dải thông `0.0480 dB` khớp MNE `0.0481 dB`) $\leftrightarrow$ cô lập thuần túy méo pha so với độ dốc biên độ IIR của `B2`.
  - **`B3`** ([`phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml`](../configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml), `128,097` params) $\leftrightarrow$ ghép cặp **`ABL3`** (`128 Hz` 5-band `CNN–TCN`, `use_entropy=False`).
- **Stage 2 — Streaming nhân quả từng mẫu thực thụ (`Sample-by-Sample Stateful Streaming`, Zero-Oracle):**
  - **`B2_S2`** ([`phase06_b2_s2_eeg_vit_zero_entropy_ewma_128hz_a1.yaml`](../configs/phase06_b2_s2_eeg_vit_zero_entropy_ewma_128hz_a1.yaml), **`168,577`** params): `128 Hz` băng rộng `EEG-ViT`, **tắt hoàn toàn nhánh Entropy** (`0 ms` CPU `antropy`), chuẩn hóa trượt nhân quả **EWMA** (`tau = 30 s`, reset tại khoảng ngắt), và **`stft_pad_mode: "constant"`** (zero-padding thay cho `reflect`).
  - **`B3_S2`** ([`phase06_b3_s2_cnn_tcn_causal_pad_ewma_128hz_a1.yaml`](../configs/phase06_b3_s2_cnn_tcn_causal_pad_ewma_128hz_a1.yaml), **`128,097`** params): `128 Hz` 5-band `CNN–TCN` với **`causal_padding: true`** (tích chập giãn cách chỉ đệm bên trái, tương thích `CausalIncrementalTCNStreamer`) + chuẩn hóa trượt nhân quả **EWMA** trên từng dải tần.
- **Walk-Forward theo trục thời gian (`WF_B2`, `WF_B3`):** Giao thức giả-tiền cứu bổ sung ([`p06_j_chronological_and_pseudoprospective_audit.json`](../artifacts/phase06/p06_j_chronological_and_pseudoprospective_audit.json)) dùng `rec_001..016` (`16.00 h`, `4/7` cơn `evt_01..04`) làm khởi động bắt buộc và chỉ đánh giá **`3/7` cơn tương lai** (`evt_05`, `evt_06`, `evt_07` + `15.17 h` interictal cuối chuỗi, `0.0 h` dữ liệu huấn luyện tương lai).

---

## 3. Bảng Giải Tách 3 Nhân Tố DSP Khi Chuyển Từ `ABL3` (Branch A) Sang `B3` (Branch B)

Cặp `Pair 1` (`M4_A1 -> B1`) và `Pair 2` (`SR1 -> B2`) gần như cô lập thuần túy tầng lọc băng rộng (với `Pair 2` thêm bước đổi bộ giảm mẫu `resample_poly` $\to$ Hamming-41 polyphase). Riêng cặp **`Pair 3` (`ABL3 -> B3`)** là phép biến đổi đồng thời **3 nhân tố DSP** bắt buộc phải công bố minh bạch (đã khóa cảnh báo tự động trong [`scripts/run_phase06_branch_b.py`](../scripts/run_phase06_branch_b.py)):

| Nhân tố DSP | Branch A (`ABL3`) — Ngoại tuyến | Branch B (`B3`) — Nhân quả Stage-1 | Tác động kỹ thuật & Tín hiệu |
| :--- | :--- | :--- | :--- |
| **1. Tầng lọc băng rộng Layer-2 (`0.5–70 Hz` + Notch `50/60 Hz`)** | MNE `filter_data` + `notch_filter` (`phase="zero"`, `3,381` taps, nhìn trước **`+6.6016 s`**) | `CausalSOSFilterChain` (`6` khâu SOS IIR, `sosfilt` thuận chiều, nhìn trước **`0.0 s`**) | Loại bỏ 100% tiền dao động nhìn trước; xuất hiện độ trễ nhóm `5.65–58.25 ms` và gợn biên độ IIR `2.30 dB`. |
| **2. Tầng tách 5 băng tần (`delta`..`gamma`)** | `scipy.signal.sosfiltfilt` hai chiều trong từng cửa sổ `10 s` (bậc hiệu dụng `16`, phản xạ biên cửa sổ) | `CausalMultibandFilterbank` (`sosfilt` thuận chiều bậc `8` liên tục theo chuỗi, giữ trạng thái `zi`) | Không còn pha đối xứng trong cửa sổ; dải Delta (`0.5–4 Hz`) có độ trễ nhóm trung vị `200.3 ms` thay vì méo phản xạ hai đầu. |
| **3. Tầng giảm tần số lấy mẫu `256 -> 128 Hz`** | `scipy.signal.decimate(..., ftype="fir", zero_phase=True)` (`41` taps đối xứng, rò rỉ chỉ số lẻ `74.22 ms`) | `CausalPolyphaseDecimator2x` (`41`-tap Hamming FIR nhân quả cắt `56 Hz`, giữ trạng thái `zi` + pha) | Triệt tiêu hoàn toàn rò rỉ chỉ số lẻ về `0.0`; thay đổi đáp ứng suy giảm vùng chuyển tiếp `50–64 Hz`. |

> **Kết luận diễn giải:** Mọi chênh lệch số liệu giữa `B3` và `ABL3` (`Δ ROC = -0.0080`, `Δ Sens = -4.76%`, `Δ FAR = +0.1271/h`, đồng thời giảm mạnh độ lệch chuẩn độ nhạy giữa 3 seed từ `±24.28%` xuống `±0.00%` [`4/7, 4/7, 4/7`]) phải được diễn giải là hiệu ứng cộng gộp của **cả 3 tầng lọc nhân quả** nói trên, không quy kết đơn lẻ cho một tầng.
