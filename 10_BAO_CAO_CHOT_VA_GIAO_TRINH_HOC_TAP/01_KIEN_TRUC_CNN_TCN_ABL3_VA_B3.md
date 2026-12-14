# 01. Kiến trúc `CNN–TCN` Temporal-Only: Branch A (`ABL3`) vs Branch B (`B3`)

Tài liệu này trình bày toàn bộ nền tảng kỹ thuật của cặp mô hình trọng tâm trong bản bàn giao: **`ABL3`** (Branch A — tiền xử lý offline chuẩn tham chiếu) và **`B3`** (Branch B — tiền xử lý nhân quả `zero-lookahead` & streaming không oracle), cùng chạy chung một kiến trúc **`Multi-Scale CNN–TCN` Temporal-Only (`128.097` tham số, `128 Hz`, `5` băng tần, `use_entropy = False`)** trên bệnh nhân **`CHB-MIT / chb01`**.

---

## 1. Dữ liệu `CHB-MIT / chb01` và Giao thức chia tập `A1` chống rò rỉ

### 1.1. Đặc tả vật lý của bộ dữ liệu `chb01`

Toàn bộ thông số dữ liệu được khóa bằng mã băm mật mã từ [data_manifests/chb01_records.json](../data_manifests/chb01_records.json), [data_manifests/chb01_seizure_events.csv](../data_manifests/chb01_seizure_events.csv), [artifacts/phase01/chb01_channel_spec.json](../artifacts/phase01/chb01_channel_spec.json) và [artifacts/phase01/chb01_patient_timeline.json](../artifacts/phase01/chb01_patient_timeline.json):

- **Số tệp ghi EEG:** `42` tệp `.edf` (`chb01_01.edf` đến `chb01_46.edf`; PhysioNet bỏ qua 4 số thứ tự `28, 35, 44, 45`), mã định danh `chb01_rec_001 .. chb01_rec_042`, dataset fingerprint `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`.
- **Thời lượng và tính gián đoạn:** Tổng thời lượng EEG ghi thực tế `145.988 s` (`40,5522 giờ`) trải trên khoảng thời gian đồng hồ bệnh nhân `[0,000 h; 45,549 h]`. Toàn bộ **`41 / 41`** lần chuyển tiếp giữa hai tệp `.edf` liền kề đều có khoảng trống vật lý `> 0,050 s` (thực tế `>= 5 s`). Vì vậy, pipeline **không bao giờ nối mảng (`np.concatenate`) xuyên khoảng trống**, mà bắt buộc reset trạng thái bộ lọc và bộ đếm cảnh báo tại mọi ranh giới gián đoạn.
- **Tần số lấy mẫu & đơn vị:** Tần số gốc `256,0 Hz` (`Nyquist = 128 Hz`); tín hiệu đọc qua MNE ở đơn vị Volt (`V`) được đổi sang microvolt (`uV`, nhân `10^6`).
- **Chuẩn hóa 22 kênh lưỡng cực (bipolar 10–20):** Các tệp EDF gốc của `chb01` chứa `23` kênh, trong đó kênh `T8-P8` bị lặp hai lần (xem [artifacts/phase01/chb01_duplicate_channels_t8_p8.json](../artifacts/phase01/chb01_duplicate_channels_t8_p8.json)). Pipeline khử trùng lặp chuẩn tắc về đúng **`22` kênh** (`FP1-F7`, `F7-T7`, ..., `FT10-T8`) trước khi lọc.
- **Bảy cơn động kinh vật lý và dán nhãn xuyên tệp (`A1`):**

| Event ID | Record ID (`EDF`) | Khởi phát trong tệp (`s`) | Độ dài cơn (`s`) | Tọa độ trục bệnh nhân (`s`) | Cụm sự kiện (`A1`) | Lưu ý đặc biệt về preictal `1800 s` |
|---|---|---:|---:|---:|---|---|
| `chb01_evt_01` | `chb01_rec_003` (`chb01_03.edf`) | `2996` | `40` | `10.206 – 10.246` | Cluster 0 | Đủ `1800 s` trong cùng tệp |
| `chb01_evt_02` | `chb01_rec_004` (`chb01_04.edf`) | `1467` | `27` | `12.285 – 12.312` | Cluster 0 | Trải qua ranh giới `rec_003 → rec_004` |
| `chb01_evt_03` | `chb01_rec_015` (`chb01_15.edf`) | `1732` | `40` | `52.242 – 52.282` | Cluster 1 | Trải qua ranh giới `rec_014 → rec_015` |
| `chb01_evt_04` | `chb01_rec_016` (`chb01_16.edf`) | `1015` | `51` | `55.132 – 55.183` | Cluster 1 | Trải qua ranh giới `rec_015 → rec_016` |
| `chb01_evt_05` | `chb01_rec_018` (`chb01_18.edf`) | `1720` | `90` | `63.052 – 63.142` | Cluster 2 | Trải qua ranh giới `rec_017 → rec_018` |
| `chb01_evt_06` | `chb01_rec_021` (`chb01_21.edf`) | `327` | `93` | `71.779 – 71.872` | Cluster 3 | Chỉ có `327 s` trong `chb01_21.edf`; phần preictal còn lại (`246` cửa sổ) nằm ở cuối `chb01_20.edf` qua khoảng trống `246 s` |
| `chb01_evt_07` | `chb01_rec_026` (`chb01_26.edf`) | `1862` | `101` | `91.350 – 91.451` | Cluster 4 | Đủ `1800 s` trong cùng tệp |

### 1.2. Ba con số cửa sổ trượt `10 s` / bước `5 s` (không được nhầm lẫn)

Với cửa sổ trượt dài `10,0 s` (`overlap = 50%`, bước `5,0 s`), mỗi cửa sổ mang **thời điểm ra quyết định (`decision_time`)** chính là **mép cuối cửa sổ** (`[t - 10 s, t]`). Toàn bộ `42` tệp tạo ra đúng 3 tập đếm nhất quán:

1. **`29.155` cửa sổ vật lý liên tục:** Toàn bộ các bước `5 s` không gián đoạn khi chạy streaming không oracle (`Path B`), bao gồm cả giai đoạn đang lên cơn (`ictal`) và sau cơn `120 s` (`postictal`).
2. **`28.887` cửa sổ đánh giá (`outer_test` gộp 5 fold):** Loại bỏ `268` cửa sổ `ictal`/`postictal`, **giữ lại** `84` cửa sổ thuộc vùng `SPH = 60 s` ngay trước cơn để chạy bộ máy báo động theo thời gian (`DecoupledAlarmPolicy`).
3. **`28.803` cửa sổ xếp hạng nhị phân (`ROC-AUC / PR-AUC / AP`):** Loại bỏ tiếp `84` cửa sổ vùng `SPH` (theo chuẩn Maiwald 2004, `SPH` không được tính điểm dương hay âm), gồm **`2.378` cửa sổ preictal (`8,26%`)** và **`26.425` cửa sổ interictal (`91,74%`)** tương ứng **`36,7014 giờ`** thời gian phơi nhiễm interictal.

### 1.3. Giao thức chia 4 vai trò rời nhau tuyệt đối (`A1` — 5-Fold Leave-One-Event-Cluster-Out)

Để chặn tuyệt đối rò rỉ giữa các cửa sổ chồng lấn `50%` và rò rỉ giữa hai cơn sát nhau (`evt_01`–`evt_02` và `evt_03`–`evt_04`), giao thức `A1` ([artifacts/phase01/chb01_split_manifest_A1.json](../artifacts/phase01/chb01_split_manifest_A1.json)) gom `7` cơn thành **`5` cụm sự kiện** và phân hoạch `42` tệp thành **4 vai trò rời nhau từng đôi một** trên mỗi fold:

- **`fit_train`:** Chỉ dùng cập nhật trọng số `CNN–TCN` (học `AdamW`).
- **`inner_validation`:** Chỉ dùng cho `EarlyStopping` (`patience = 8`) và fit tham số nhiệt độ `T` của `TemperatureScaling`.
- **`calibration`:** Chỉ dùng chọn ngưỡng báo động `APT` (bách phân vị 97 trên interictal) hoặc kiểm định `LTT` — **rời hoàn toàn** khỏi `inner_validation` và `outer_test`.
- **`outer_test`:** Khóa tuyệt đối, chỉ mở một lần duy nhất để báo cáo hiệu năng sự kiện và xếp hạng.

| Fold | `fit_train` (số EDF / các cơn) | `inner_validation` (số EDF / các cơn) | `calibration` (số EDF / các cơn) | `outer_test` (số EDF / các cơn) |
|---|---|---|---|---|
| **Fold 0** | `19` EDF (`evt_05, evt_07`) | `5` EDF (`evt_06`) | `9` EDF (`evt_03, evt_04`) | `9` EDF (`evt_01, evt_02`) |
| **Fold 1** | `19` EDF (`evt_06, evt_07`) | `5` EDF (`evt_01, evt_02`) | `8` EDF (`evt_05`) | `10` EDF (`evt_03, evt_04`) |
| **Fold 2** | `21` EDF (`evt_01..04`) | `4` EDF (`evt_07`) | `9` EDF (`evt_06`) | `8` EDF (`evt_05`) |
| **Fold 3** | `21` EDF (`evt_01..04`) | `5` EDF (`evt_05`) | `8` EDF (`evt_07`) | `8` EDF (`evt_06`) |
| **Fold 4** | `22` EDF (`evt_03..05`) | `5` EDF (`evt_06`) | `8` EDF (`evt_01, evt_02`) | `7` EDF (`evt_07`) |

---

## 2. Kiến trúc `Multi-Scale CNN–TCN` Temporal-Only (`128.097` tham số, Zero-Entropy)

Kiến trúc được hiện thực trong [src/models/cnn_tcn.py](../src/models/cnn_tcn.py) (`MultiScaleCNNTCNModel`), lấy cảm hứng từ mạng tích chập giãn nở có kết nối tắt của Bai et al. (2018) (`arXiv:1803.01271`) và EEG-TCNet của Ingolfsson et al. (2020) (`doi:10.1109/SMC42975.2020.9283028`), được tinh chỉnh nhỏ gọn (`128.097` tham số) nhằm chống quá khớp trên tập ít cơn (`7` cơn).

### 2.1. Luồng tensor và bảng phân bổ chính xác `128.097` tham số

Đầu vào mỗi cửa sổ `10 s` là tensor đa băng tần `128 Hz` dạng `[B, 5, 22, 1280]` (`5` băng tần sinh lý: $\delta$ `0,5–4`, $\theta$ `4–8`, $\alpha$ `8–13`, $\beta$ `13–30`, $\gamma$ `30–70 Hz`; `22` kênh; `1280` mẫu thời gian), được gộp chiều băng tần × kênh thành `[B, 110, 1280]`:

| Khối mạng trong `MultiScaleCNNTCNModel` | Cấu hình lớp | Hình dạng đầu ra | Số tham số huấn luyện | Trường tiếp nhận (`RF` @ `128 Hz`) |
|---|---|---|---:|---:|
| **Multi-Scale Stem (`stem_branches`)** | 3 nhánh song song `Conv1d` kernel `(3, 7, 15)`, `16` kênh/nhánh, `stride = 2` (bắt đồng thời gai nhanh `~23 ms`, sóng beta/gamma `~55 ms`, nhịp theta/alpha `~117 ms`) | `[B, 48, 640]` | `44.000` | `15` mẫu (`0,12 s`) |
| **Stem Projection (`stem_proj_bn`)** | `Conv1d(1×1, 48 → 64)` + `BatchNorm1d` + `GELU` | `[B, 64, 640]` | `3.200` | `15` mẫu (`0,12 s`) |
| **Stage-2 Downsampling (`stage2_conv_bn`)** | `Conv1d(k = 5, stride = 2, 64 → 64)` + `BatchNorm1d` + `GELU` | `[B, 64, 320]` | `20.608` | `23` mẫu (`0,18 s`) |
| **6 khối TCN giãn nở tách chiều (`tcn_blocks`)** | 6 khối `DilatedSeparableResidualBlock` (`depthwise k = 5` + `pointwise 1×1` × 2 lớp/khối, `C = 64`, `dropout = 0,15`), `dilations = [1, 2, 4, 8, 16, 24]` | `[B, 64, 320]` | `54.528` | **`1.783` mẫu (`13,93 s >= 10,0 s`)** |
| **Dual Global Pooling + Projection (`t_proj`)** | Nối `GlobalAvgPool1d` + `GlobalMaxPool1d` (`[B, 128]`) → `Linear(128 → 32)` + `GELU` | `[B, 32]` | `4.128` | Toàn cửa sổ `10,0 s` |
| **Nhánh Entropy (`entropy_mlp`)** | **`use_entropy = False` — Tắt hoàn toàn (True Zero-Entropy Bypass)** | `None` | **`0`** | Không dùng |
| **Đầu phân loại (`fusion_head`)** | `Linear(32 → 48)` + `GELU` + `Dropout(0,25)` + `Linear(48 → 1)` xuất `(logits, urgency)` | `[B]` | `1.633` | Toàn cửa sổ `10,0 s` |
| **Tổng cộng** | **Giống hệt 100% giữa `ABL3` và `B3`** | `[B]` | **`128.097`** | **`13,93 s` (phủ `100%` cửa sổ `10 s`)** |

**Tiến triển trường tiếp nhận (`Receptive Field`) qua 6 khối TCN (`output_stride = 4`):**
- Block 0 (`d = 1`): `55` mẫu (`0,43 s`) → Block 1 (`d = 2`): `119` mẫu (`0,93 s`) → Block 2 (`d = 4`): `247` mẫu (`1,93 s`) → Block 3 (`d = 8`): `503` mẫu (`3,93 s`) → Block 4 (`d = 16`): `1.015` mẫu (`7,93 s`) → Block 5 (`d = 24`): **`1.783` mẫu (`13,93 s`)**. Nhờ đó mạng không cần LSTM tuần tự mà vẫn nhìn trọn toàn bộ bối cảnh `10 s` với chi phí song song `O(L · K · C)` trên GPU.

### 2.2. Vì sao bỏ hoàn toàn nhánh Entropy (`use_entropy = False`)?

Baseline lịch sử `pipeline_3e_v17` tính thêm `66` đặc trưng entropy (`Sample Entropy`, `Spectral Entropy`, `Permutation Entropy` trên `22` kênh). Khi kiểm định thực nghiệm ở Phase 05.1:
- **Gánh nặng tính toán cực lớn:** Riêng tính `SE/SPE/PE` tốn hàng trăm mili-giây/cửa sổ trên CPU (`~361 ms/cửa sổ` với `antropy` thuần), gây nghẽn cổ chai tiền xử lý và streaming thời gian thực.
- **Không cải thiện độ nhạy sự kiện:** Khi loại bỏ hoàn toàn nhánh Entropy (`ABL3`, `128.097` tham số thay vì `136.001` tham số), pipeline loại bỏ `100%` thao tác đọc đĩa Layer-3 `.npy`, fit bộ chuẩn hóa Median/IQR và copy tensor `[B, 66]` sang GPU (`entropy_layer_rel: null`), giúp cả huấn luyện và streaming `B3` nhẹ, sạch và nhanh hơn vượt trội.

### 2.3. Tại sao `B3` giữ `causal_padding = False` ở lớp tích chập nội bộ?

Đây là câu hỏi kỹ thuật rất dễ gây nhầm lẫn cần làm rõ ngay:
- Trong streaming thời gian thực, tại thời điểm ra quyết định $t$, mô hình nhận bộ đệm cửa sổ quá khứ $[t - 10\text{ s},\, t]$ gồm `1.280` mẫu **đã xảy ra hoàn toàn trước hoặc tại $t$**. Việc `Conv1d` trong `MultiScaleCNNTCNModel` dùng padding đối xứng *bên trong* cửa sổ đã quan sát $[t - 10\text{ s},\, t]$ **không bao giờ chạm tới bất kỳ mẫu tương lai nào $t' > t$** — do đó vẫn đảm bảo tính nhân quả `zero-lookahead` tuyệt đối (`max_abs_diff == 0,0` đối với mọi nhiễu tại $t' > t$).
- Ngoài ra, giữ nguyên `causal_padding = False` giúp `ABL3` và `B3` trùng khớp **100% kiến trúc thần kinh (`128.097` tham số)**, cô lập chính xác tác động của **3 yếu tố tiền xử lý DSP nhân quả** mà không trộn lẫn thêm biến số padding nội bộ.

---

## 3. Hàm mất mát `SOPFocusedPairwiseRankHuberLoss` và Cấu hình Huấn luyện

Cả `ABL3` và `B3` dùng chung hoàn toàn cấu hình huấn luyện trong [src/training/losses.py](../src/training/losses.py):

- **Tối ưu hóa:** `AdamW` (`lr_init = 5e-4`, giảm cosine xuống `lr_min = 1e-5`, `weight_decay = 1e-4`, `clip_grad_norm = 1,0`), `epochs = 20`, `early_stopping patience = 8` theo `inner_validation_loss`, `batch_size = 64`, `FP32` tất định (`torch_deterministic_algorithms = True`, `allow_tf32 = False`).
- **Cân bằng mất cân đối lớp an toàn theo tập:** Lấy mẫu lại theo từng epoch tỷ lệ `neg : pos = 2 : 1` chỉ trong `fit_train` (tuyệt đối không dùng SMOTE xuyên cửa sổ chồng lấn), kèm tăng cường tín hiệu chỉ cho mẫu dương (`aug_v1_xds_post_decimate`).
- **Hàm mất mát `SOPFocusedPairwiseRankHuberLoss` gồm 2 thành phần:**
  1. **Asymmetric Focal Huber có trọng số cảnh báo sớm (`early_warning_boost = 0,75`, `sop_early_cap = 0,70`):** Phạt bỏ sót cơn nặng gấp `3×` báo động giả (`alpha_fn = 3,0`, `alpha_fp = 1,0`, `delta = 0,5`, `gamma = 1,5`), đồng thời ưu tiên nâng điểm dự báo ở giai đoạn đầu cửa sổ `SOP` để tăng `Warning Time`.
  2. **Thành phần xếp hạng từng cặp (`rank_weight = 0,25`, `rank_margin = 1,0`):** So sánh cặp `(logit_pos, logit_neg)` trong từng mini-batch bằng hàm hinge có lề. Về mặt giải tích, thành phần này tối ưu **cận trên lồi của `1 - ROC-AUC`** (xếp hạng toàn cục), chứ **không tối ưu trực tiếp đỉnh Precision ở vùng Recall thấp (`PR-AUC / AP`)** — đây là lý do sâu xa giải thích vì sao mô hình đạt `ROC-AUC ~ 0,84` khá vững nhưng `PR-AUC ~ 0,25` còn cách mốc `0,50`.

---

## 4. Ba khác biệt DSP cốt lõi từ `ABL3` (Offline) sang `B3` (Causal Streaming)

Sự khác biệt duy nhất về dữ liệu đầu vào giữa `ABL3` và `B3` nằm ở **3 khâu tiền xử lý tín hiệu (DSP)** nhằm xóa bỏ hoàn toàn rò rỉ tương lai `+6,6016 s` của Branch A (đã đo kiểm định trong [artifacts/phase01/lookahead_synthetic_audit.json](../artifacts/phase01/lookahead_synthetic_audit.json)), cộng thêm việc loại bỏ oracle ở bước chạy streaming:

| Khâu xử lý | Branch A — `ABL3` (Offline Zero-Phase) | Branch B — `B3` (Causal Zero-Lookahead) | Ý nghĩa khoa học & kỹ thuật |
|---|---|---|---|
| **1. Lọc băng rộng Layer 2 (`0,5–70 Hz` + Notch `50/60 Hz`)** | Chuỗi lọc MNE zero-phase toàn tệp (`1.691` taps bandpass + `1.691` taps notch → `3.381` taps hiệu dụng). Gây **rò rỉ tương lai `+6,6015625 s` (`+1.690` mẫu)**, biên độ rò rỉ đo được tới `235,59 uV`. | `CausalSOSFilterChain` ([src/preprocessing/causal_dsp.py](../src/preprocessing/causal_dsp.py)): Butterworth bậc 4 (`0,5–70 Hz`) nối tiếp 2 notch IIR `50/60 Hz` (`Q = 30`), tổng `6` tầng SOS, lọc thuận `scipy.signal.sosfilt(..., zi=...)`, khởi tạo `first_sample_step_free`, warmup `2,0 s`. | Rò rỉ tương lai giảm về đúng **`0,0 s`**, ổn định BIBO, đổi lại xuất hiện trễ pha hữu hạn (`group delay` vài mili-giây đến vài chục mili-giây ở tần số thấp). |
| **2. Tách 5 băng tần (`δ, θ, α, β, γ`)** | Lọc `sosfiltfilt` hai chiều cục bộ trong từng cửa sổ `10 s` (bậc hiệu dụng `16`, không méo pha nhưng cần toàn bộ cửa sổ trước rồi lọc ngược). | `CausalMultibandFilterbank`: 5 chuỗi SOS lọc thuận `sosfilt` liên tục theo dòng thời gian (bậc `8`), giữ trạng thái `zi` xuyên suốt tệp và reset sạch tại mọi khoảng trống `> 0,050 s`. | Tín hiệu 5 băng tần tại thời điểm $t$ có thể tính cuốn chiếu ngay khi từng mẫu mới đến, không phải lọc lại cửa sổ từ đầu. |
| **3. Hạ tần số `256 → 128 Hz` & Chuẩn hóa biên độ** | `scipy.signal.decimate(..., q=2, ftype='fir', zero_phase=True)` (`41` taps, tạo pre-ringing `74,219 ms` ở chỉ số lẻ) + z-score trên cửa sổ `256 Hz` trước khi tách băng. | `CausalPolyphaseDecimator2x`: FIR Hamming `41` taps cắt `56 Hz` có trạng thái `zi` + bộ đếm pha chẵn/lẻ (zero-lookahead) + `window_end_zscore_observed_10s_buffer` (chuẩn hóa hoàn toàn từ bộ đệm `10 s` đã quan sát). | Khử hoàn toàn pre-ringing của khâu decimation và bảo toàn tính bất biến khi cắt gói dữ liệu (chunk invariance). |
| **4. Chế độ chạy báo động (Stage 16)** | Đánh giá cache cắt bỏ sẵn các hàng `ictal`/`postictal` trước khi đưa vào `DecoupledAlarmPolicy` (tạo khoảng trống giả `> 7,5 s` làm reset refractory). | `CausalStreamingEngine` ([src/streaming/engine.py](../src/streaming/engine.py)): Chạy **No-Oracle** qua toàn bộ `29.155` bước kể cả `ictal`/`postictal`, chặn fail-closed `NoOracleViolationError` với `6+` trường nhãn cấm, hỗ trợ checkpoint trạng thái `v6.1.0` (`max_abs_diff == 0,0` khi resume). | Phản ánh trung thực cách thiết bị thực tế hoạt động: ở thời điểm chạy live, hệ thống **không thể biết trước** giây nào là đang lên cơn hay sau cơn để cắt bỏ. |

---

## 5. Quy trình Hiệu chuẩn & Chính sách Báo động Tách biệt (`v4.1.0`)

Cả `ABL3` và `B3` đều được chấm điểm qua cùng một bộ đánh giá đóng băng trong [configs/phase04_evaluation.yaml](../configs/phase04_evaluation.yaml) và [src/evaluation/evaluator.py](../src/evaluation/evaluator.py):

1. **Hiệu chuẩn đơn điệu (`TemperatureScaling`):** Học duy nhất một tham số nhiệt độ $T \in [0,05;\, 20,0]$ trên tập **`inner_validation`** (chưa từng chạm vào `calibration` hay `outer_test`): $p_{\text{cal}} = \sigma(\text{logit} / T)$. Vì hàm biến đổi đơn điệu tăng nghiêm ngặt, thứ hạng `ROC-AUC` và `PR-AUC` không hề bị bóp méo.
2. **Chọn ngưỡng trên `calibration` (`APT` vs `Strict LTT`):**
   - **`APT` (Adaptive Percentile Thresholding — phương pháp chính):** Lấy bách phân vị thứ `97` (`interictal_fa_pct = 3,0%`) của phân phối điểm interictal trên tập `calibration` để làm ngưỡng cửa sổ $\tau_{\text{win}}$.
   - **`Strict LTT` (Learn-Then-Test — Angelopoulos et al., 2025, `arXiv:2110.01052`):** Kiểm định dãy cố định trên các block interictal `15 phút` không chồng lấn ở mức $\alpha = 0,03, \delta = 0,10$, mặc định từ chối ra ngưỡng (`ABSTAINED`) khi không đủ cỡ mẫu thống kê thay vì đưa ra đảm bảo giả tạo.
3. **Chính sách báo động tách biệt (`DecoupledAlarmPolicy`):**
   - Tính **Firing Power (`FP`)** trên cửa sổ trượt `60 s` (`12` bước `5 s`) với mẫu số cố định `12` (`fixed_denominator`) để tránh gai giả `1/1 = 1,0` ở đầu đoạn ghi.
   - Bật báo động khi `FP >= 0,50` (`>= 6/12` cửa sổ vượt $\tau_{\text{win}}$), tắt báo động khi `FP < 0,25` (trễ `hysteresis`), sau đó khóa **thời gian trơ (`refractory suppression`) `900 s` (`15 phút`)** kể từ lúc tắt báo động.
   - **Quy tắc chấm điểm sự kiện (`Maiwald 2004` / `Snyder 2008`):** Một cơn động kinh tại $t_{\text{onset}}$ chỉ được tính là **`TP`** nếu tồn tại một đợt báo động mới khởi phát trong khoảng $[t_{\text{onset}} - 1800\text{ s},\, t_{\text{onset}} - 60\text{ s}]$ (tức trước `SPH = 60 s`). Thời gian cảnh báo `Warning Time` $= t_{\text{onset}} - t_{\text{alarm}}$.

---

*Tiếp theo:* Xem toàn bộ kết quả định lượng `ABL3` vs `B3`, đa seed, đối chứng Path A vs Path B và giới hạn khoa học tại [02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md](02_KET_QUA_ABL3_B3_VA_GIOI_HAN_KHOA_HOC.md).
