# 05. Giáo Trình Học Tập EEG Từ Cơ Bản Đến Nâng Cao & Các Giới Hạn Còn Lại

> **Mục tiêu tài liệu:** Giúp người mới bắt đầu (sinh viên, kỹ sư AI chuyển sang tín hiệu y sinh) nắm vững **từ gốc tới ngọn** toàn bộ nền tảng sinh lý điện não, xử lý tín hiệu số nhân quả, học sâu, thống kê sự kiện động kinh và những giới hạn khoa học – lâm sàng bắt buộc phải tôn trọng.

---

## Phần I — Giáo Trình Học Tập Từ Cơ Bản Đến Chuyên Sâu

### 1. Sinh Lý Điện Não Bề Mặt (10–20 Scalp EEG) & Trạng Thái Cơn Động Kinh
- **Bản chất tín hiệu:** Điện não đồ bề mặt (*scalp EEG*) đo chênh lệch điện thế (cỡ vài chục microvolt, $\mu\text{V}$) phát sinh từ hoạt động đồng bộ sau synap của hàng triệu tế bào thần kinh vỏ não qua hệ thống điện cực chuẩn quốc tế **10–20**. Trong `CHB-MIT`, các kênh được đo theo sơ đồ lưỡng cực dọc (*longitudinal bipolar montage*, ví dụ `FP1-F7`, `F7-T7`, `T7-P7`...) nhằm khử bớt nhiễu nền chung.
- **Năm băng tần sinh lý kinh điển:**
  - **Delta ($\delta$, `0.5–4 Hz`):** Sóng chậm, chiếm ưu thế trong giấc ngủ sâu hoặc vùng tổn thương vỏ não.
  - **Theta ($\theta$, `4–8 Hz`):** Liên quan buồn ngủ, trí nhớ và nhiều biến đổi tiền cơn.
  - **Alpha ($\alpha$, `8–13 Hz`):** Sóng nghỉ ngơi vùng chẩm khi nhắm mắt.
  - **Beta ($\beta$, `13–30 Hz`):** Hoạt động tỉnh táo, nhận thức; dễ bị lẫn nhiễu cơ mặt/hàm (*EMG*).
  - **Gamma ($\gamma$, `30–70 Hz`):** Dao động tần số cao liên quan đồng bộ hóa cục bộ, nhưng trên da đầu dễ trùng vùng nhiễu nguồn điện (`50/60 Hz`) và nhiễu cơ.
- **Năm giai đoạn quanh cơn động kinh:**
  1. **Interictal (liên cơn):** Trạng thái nền bình thường giữa các cơn (`y = 0`).
  2. **Preictal (tiền cơn / `SOP = 30 phút`):** Khoảng chuyển tiếp trước cơn mà mô hình cần phát hiện để cảnh báo (`y > 0`, tăng dần đến `1`).
  3. **`SPH` (*Seizure Prediction Horizon*, `60 s`):** Khoảng đệm can thiệp ngay sát khởi phát cơn; cảnh báo phát quá muộn trong vùng `SPH` bị chấm là **`FN_LATE`** (không kịp can thiệp).
  4. **Ictal (trong cơn):** Đang co giật lâm sàng/điện não.
  5. **Postictal (hậu cơn, `120 s`):** Giai đoạn hồi phục ngay sau cơn.

### 2. Định Lý Nyquist (`256 Hz`), Khử Trùng Kênh `T8-P8` & Lượng Tử `float32`
- **Định lý Nyquist–Shannon:** Với tần số lấy mẫu $f_s = 256\text{ Hz}$, tần số tối đa biểu diễn không bị chồng phổ (*aliasing*) là $f_{\text{Nyq}} = f_s / 2 = 128\text{ Hz}$. Nếu giảm mẫu xuống $128\text{ Hz}$ ($f_{\text{Nyq}} = 64\text{ Hz}$), mọi năng lượng trong dải `64–70 Hz` của sóng Gamma sẽ bị triệt bỏ hoặc gập phổ nếu thiếu bộ lọc chống răng cưa.
- **Khử trùng lặp kênh `T8-P8`:** Tệp EDF gốc của `chb01` chứa `23` kênh, trong đó `T8-P8-0` và `T8-P8-1` là hai bản sao giống hệt nhau. Nếu giữ nguyên, mô hình sẽ nhân đôi trọng số một cặp điện cực và làm lệch thứ tự kênh giữa các bệnh nhân. Dự án ánh xạ về đúng **`22` kênh chuẩn** ([`data_manifests/chb01_channel_mapping.csv`](../data_manifests/chb01_channel_mapping.csv)).
- **Đơn vị & Độ chính xác:** MNE đọc EDF ở đơn vị Volt (`float64`), đổi sang $\mu\text{V}$ bằng $\times 10^6$ và lưu đĩa bằng `float32`. Phase 02 chứng minh sai số nửa-ULP của `float32` nhỏ hơn bậc lượng tử cảm biến `ADC LSB` hàng nghìn lần, đảm bảo không mất thông tin sinh lý trong khi giảm một nửa dung lượng lưu trữ.

### 3. Lọc Không Nhân Quả (`filtfilt`) vs Lọc Nhân Quả (`sosfilt`), Độ Trễ Nhóm & Khởi Tạo `zi`
- **Vì sao `filtfilt` / `mne phase="zero"` vi phạm thời gian thực?** Bộ lọc pha không (*zero-phase*) chạy xuôi rồi chạy ngược (hoặc dùng nhân FIR đối xứng dịch tâm). Khi lọc băng rộng `0.5–70 Hz` (`1,691` taps) nối tiếp notch `50/60 Hz` (`1,691` taps), nhân tổng dài **`3,381` taps**, buộc đầu ra tại thời điểm $t$ phải đọc trước **`+1,690` mẫu = `+6.6015625 s`** ở tương lai! Nếu có xung nhiễu hay khởi phát cơn ở $t + 1\text{ s}$, sóng sẽ bị "rò ngược về quá khứ" (*pre-ringing*) lên đến `59.19 uV` (với bước nhảy `100 uV`).
- **Bộ lọc nhân quả `sosfilt` (Branch B):** Chỉ phụ thuộc các mẫu $\le t$ (`max_abs_diff = 0.0` trước mọi nhiễu tương lai). Để ổn định số học bậc cao, bộ lọc Butterworth bậc 4 (`0.5–70 Hz`) + Notch IIR `50/60 Hz` (`Q = 30`) được phân rã thành **`6` khâu bậc hai liên tiếp (*Second-Order Sections*, SOS)** với bán kính cực lớn nhất `0.99535 < 1` (ổn định BIBO).
- **Độ trễ nhóm (*group delay*) & `first_sample_step_free` `zi`:** Cái giá không thể tránh của mọi bộ lọc nhân quả là độ trễ pha/nhóm (`5.65–58.25 ms`, trung vị `6.85 ms` tại `10 Hz` — cực nhỏ so với `SOP = 1,800 s`, khác hẳn bài toán chu kỳ nhiều ngày của `Yang et al. 2026`). Để tránh cú vọt quá độ khổng lồ khi bắt đầu tệp hoặc sau khoảng ngắt (`41` khoảng ngắt trên `chb01`), trạng thái `zi` được khởi tạo theo chế độ **`first_sample_step_free`** (`zi = sosfilt_zi(sos) * x[:, 0]`), giúp đáp ứng bước ổn định về `< 1%` trong `3.69 s`.

### 4. Giảm Tần Số Lấy Mẫu Nhân Quả (`41`-Tap Hamming Polyphase) & Bẫy Nửa Băng
- Muốn giảm từ `256 Hz` xuống `128 Hz` an toàn, cần lọc thông thấp chống răng cưa trước khi lấy mẫu cách quãng 2.
- **Bẫy kiểm thử nửa băng (*Half-Band Trap*):** `scipy.signal.decimate(..., q=2, ftype="fir", zero_phase=True)` dùng bộ lọc `41` taps có các hệ số chẵn bằng `0` ($\mathrm{sinc}(2k/2) = 0$). Nếu kiểm thử bằng xung đặt tại mẫu chẵn (`idx = 1280`), tiền dao động bằng `1.9e-17` khiến người kiểm tra dễ tưởng nhầm là nhân quả; nhưng đặt xung tại mẫu lẻ (`idx = 1281`) sẽ lộ ngay rò rỉ ngược **`74.219 ms`** (`6.55%` năng lượng)!
- **Giải pháp Branch B (`CausalPolyphaseDecimator2x`):** Dùng bộ lọc FIR cửa sổ Hamming `41` taps cắt ở `56 Hz`, giữ trọn trạng thái `zi` và bộ đếm pha chẵn/lẻ liên tục qua các gói mẫu, đảm bảo rò rỉ tương lai bằng **`0.0` tuyệt đối** ở mọi kích thước gói (`chunk = 1, 32, 128, 256, 333`).

### 5. Biến Đổi Thời Gian – Tần Số `STFT` & Chuẩn Hóa Trượt `EWMA`
- **`STFT` (`src/models/eeg_vit.py`):** Tách cửa sổ `10 s` thành ma trận phổ `36` tần số (`2–72 Hz`, độ phân giải `df = 2.0 Hz`) × `80` khung thời gian (`dt = 0.125 s`). Phase 05.1 loại bỏ hoàn toàn mẹo đoán tần số qua độ dài mẫu (`t_len >= 1800`) và buộc truyền tường minh `temporal_sfreq_hz`. Ở Stage-2 (`B2_S2`), `stft_pad_mode` chuyển từ `"reflect"` sang **`"constant"` (zero-padding)** để loại bỏ phản xạ biên.
- **`Window-End Z-score` vs `Causal EWMA`:** Chuẩn hóa theo cửa sổ `[t - 10 s, t]` không rò rỉ tương lai quá `t` (Stage-1), nhưng tính lại trung bình/phương sai riêng biệt cho từng đoạn `10 s`. Chuẩn hóa **EWMA nhân quả** (*Exponentially Weighted Moving Average*, hằng số thời gian $\tau = 30\text{ s}$) cập nhật liên tục theo từng mẫu quá khứ:
  $$\mu_t = (1 - \alpha)\mu_{t-1} + \alpha x_t, \qquad v_t = (1 - \alpha)v_{t-1} + \alpha (x_t - \mu_{t-1})(x_t - \mu_t), \qquad \alpha = 1 - e^{-1/(f_s \tau)},$$
  tạo chuẩn hóa mượt liên tục theo dòng thời gian và tự reset sạch khi có khoảng ngắt vật lý.

### 6. Ba Đặc Trưng Entropy (`SE`, `SPE`, `PE`) & Bài Học Thực Nghiệm
- **Sample Entropy (`SE`):** Đo mức độ khó đoán lặp lại của các mẫu độ dài $m=2$ trong bán kính Chebyshev $r = 0.2\sigma$ (`ddof=0`, điều kiện `< r`).
- **Spectral Entropy (`SPE`):** Entropy Shannon chuẩn hóa trên phân bố công suất phổ FFT (mô tả phổ trải phẳng giống nhiễu trắng hay tập trung vào một nhịp rõ).
- **Permutation Entropy (`PE`, `Bandt & Pompe 2002`):** Đo độ phức tạp thứ tự tương đối của các bộ mẫu liên tiếp (`order=3, delay=1`, phá hòa `<=`).
- **Bài học quý từ Phase 05.1 (`2A` & `2C`):** Trên `chb01`, `PE` bị trôi tuyến tính theo trục thời gian (`r = +0.4751, p = 0.00148`) với ngoại lai tới `9.21 IQR`, đẩy lệch phân phối logit giữa tập `calibration` và `outer_test`. Đồng thời tính `SE/SPE/PE` trên CPU chiếm tới **`75–361 ms/cửa sổ`**. Khi tắt hoàn toàn nhánh Entropy (`B2_S2`, `ABL3`, `B3`), tốc độ *streaming* CPU tăng **`10.2×`** (`84.5 -> 8.31 ms/bước`) mà vẫn giữ/nâng độ nhạy sự kiện!

### 7. Bốn Kiến Trúc Học Sâu Trong Dự Án (`<= 180K` Tham Số)
1. **`CNN–BiLSTM` (`72,001` params, [`cnn_bilstm.py`](../src/models/cnn_bilstm.py)):** 2 tầng `SamePadConv1d` + `MaxPool` + `Bidirectional LSTM(32)` — mốc tham chiếu kinh điển; tốc độ chậm hơn TCN/ViT do tính tuần tự của LSTM.
2. **`Multi-Scale Dilated CNN–TCN` (`136,001` / `128,097` params, [`cnn_tcn.py`](../src/models/cnn_tcn.py)):** Thân 3 nhánh song song (`kernel 3, 7, 15`) + `6` khối tích chập tách chiều sâu giãn cách (`dilations = 1, 2, 4, 8, 16, 24`) phủ trọn vùng tiếp nhận `13.93 s >= 10 s` tại `128 Hz`. Hỗ trợ cờ `causal_padding=True` (đệm trái hoàn toàn) và chạy tăng tiến từng bước `5 s` (`CausalIncrementalTCNStreamer`, nhanh hơn `1.66×` trên CPU).
3. **`CNN–Temporal Transformer` (`170,465` params, [`cnn_transformer.py`](../src/models/cnn_transformer.py)):** Nén cửa sổ thành `80` token thời gian + `[CLS]` qua `2` tầng Pre-LN Multi-Head Attention (`4` đầu). Đạt `FAR/h` thấp nhất (`0.1907/h`) nhưng độ nhạy thấp (`2/7`) khi tập huấn luyện chỉ có vài cơn.
4. **`Lightweight Conv-Stem EEG-ViT` (`176,481` / `168,577` params, [`eeg_vit.py`](../src/models/eeg_vit.py)):** Không dùng trọng số ImageNet hay ảnh RGB; tính STFT trực tiếp trong PyTorch (`36 × 80`), qua 2 tầng Conv2D Stem (`Xiao et al. 2021`) để có định kiến cục bộ cho dữ liệu nhỏ, cắt thành `6 × 10 = 60` patch (`12 Hz × 1 s`) + `[CLS]` qua `3` tầng ViT. Là kiến trúc mạnh nhất trên `chb01` ở cả Branch A (`M4_A1`, `SR1`) lẫn Branch B (`B2`, `B2_S2`).

### 8. Hàm Mục Tiêu `SOPFocusedPairwiseRankHuberLoss`
$$\mathcal{L}(z, y) = \frac{\sum_i w_i^{\text{eff}} \ell_{\text{AFH}}(z_i, y_i)}{\sum_i w_i^{\text{eff}}} + \lambda_{\text{rank}} \cdot \frac{1}{P N} \sum_{i \in \mathcal{P}} \sum_{j \in \mathcal{N}} \max\!\bigl(0,\, m - (z_i - z_j)\bigr)$$
- Thành phần đầu tăng `+75%` trọng số cho các cửa sổ tiền cơn sớm (`0 < y <= 0.70`) để khuyến khích cảnh báo sớm trước khi sát `SPH`.
- Thành phần thứ hai phạt mọi cặp dương–âm có biên độ logit nhỏ hơn $m = 1.0$ với trọng số đồng đều $\frac{1}{PN}$. **Chứng minh đại số (Phase 05.1):** Vì $\mathbb{I}(z_i^+ \le z_j^-) \le \frac{1}{m}\max(0, m - (z_i^+ - z_j^-))$, hàm này là **chặn trên lồi của `1 - ROC-AUC`**, KHÔNG phải hàm tối ưu trực tiếp cho `AP` đầu bảng (`Saito & Rehmsmeier 2015`; `Gao & Zhou 2015`). Điều này lý giải vì sao nó nâng và ổn định `ROC-AUC` rất tốt (`+0.0427` trên `ABL4`) nhưng không tự động đẩy `AP` vượt `0.50`.

### 9. Hiệu Chuẩn (`Temperature Scaling`), `APT` vs `LTT`, `Firing Power` & Vùng Trơ
- **Hiệu chuẩn tách vai trò:** Tham số nhiệt độ $T > 0$ ($p = \sigma(z / T)$) được khớp **chỉ trên `inner_validation`**, sau đó đóng băng hoàn toàn trước khi chuyển sang `calibration` (tránh lỗi `AUD-25` làm hỏng giả thiết độc lập).
- **Chọn ngưỡng `APT` vs `LTT`:** `APT` lấy phân vị thực nghiệm `97%` trên `calibration` interictal. `LTT` (*Learn-Then-Test*, `Angelopoulos et al. 2025`) đòi hỏi $\lceil \ln(\delta)/\ln(1-\alpha)\rceil = 76$ khối độc lập cho $(\alpha=0.03, \delta=0.10)$, nên trên `chb01` (`~24–33` khối `15 phút` có tương quan) hệ thống **từ chối an toàn (`ABSTAINED`)** thay vì giả mạo chứng nhận.
- **`Firing Power` hai ngưỡng trễ (`Hysteresis`) & Vùng trơ (`900 s`):** Tại mỗi bước `5 s`, tính tỷ lệ cửa sổ vượt `score_threshold` trong `12` bước gần nhất (`60 s`, mẫu số cố định `12`). Cảnh báo bật khi `FP >= 0.50` (`6/12` bước) và tắt khi `FP < 0.25` (`< 3/12` bước), sau đó vào trạng thái trơ `900 s` (`15 phút`) để chống báo động lặp liên hoàn. Toàn bộ trạng thái reset sạch khi có khoảng ngắt ghi `> 7.5 s`.

### 10. Đánh Giá Sự Kiện Lâm Sàng: `Snyder (2008)` & `Clopper–Pearson 95% CI`
- Không bao giờ đánh giá dự báo cơn chỉ bằng độ chính xác cấp cửa sổ (*window accuracy*). Tiêu chuẩn vàng (`Maiwald 2004`; `Snyder 2008`; `Kuhlmann 2018`) yêu cầu báo cáo đồng thời `Event Sensitivity` (`TP / N_seizures`), `FAR/h`, `TIW` (*Time in Warning*), `Warning Time` và hai kiểm định đối chứng ngẫu nhiên:
  - **Snyder Poisson $p$-value:** Xác suất bộ dự báo ngẫu nhiên có cùng mật độ báo động $\lambda = \text{FAR/h}$ bắt được ít nhất $k$ trong $N$ cơn trong cửa sổ dự báo $T_{\text{SOP}} = 0.5\text{ h}$: $p_{\text{Pois}} = \sum_{j=k}^{N} \binom{N}{j} q^j (1-q)^{N-j}$ với $q = 1 - e^{-\lambda T_{\text{SOP}}}$.
  - **Clopper–Pearson 95% CI:** Khoảng tin cậy nhị thức chính xác cho độ nhạy sự kiện. Với $N = 7$ cơn, ngay cả `5/7 (71.4%)` có khoảng tin cậy rộng `[29.0%, 96.3%]` và `7/7 (100%)` vẫn là `[59.0%, 100.0%]` — nhắc nhở sự khiêm tốn thống kê trên mẫu nhỏ.
  - **Tách `AP` bậc thang vs `PR-AUC` hình thang (`Davis & Goadrich 2006`):** Đường PR không được phép nội suy tuyến tính khi có nhiều điểm hòa; luôn lấy **`AP` bậc thang** làm chỉ số PR chính.

---

## Phần II — Toàn Bộ Các Giới Hạn Khoa Học & Lâm Sàng Còn Lại (Bắt Buộc Công Bố)

1. **Đoàn hệ đơn bệnh nhân (`N = 1` chủ thể, `7` cơn vật lý trên `CHB-MIT / chb01`):**
   - Toàn bộ kết quả từ Phase 01 đến Phase 06.1 mới kiểm chứng trên **1 bệnh nhi duy nhất**. Không thể suy diễn hiệu năng sang các bệnh nhân khác (`chb02`–`chb24`), nơi vị trí ổ động kinh, hình thái sóng tiền cơn, tuổi bệnh nhân và thuốc chống động kinh khác biệt hoàn toàn. *(Lưu ý kiểm toán rò rỉ đa phiên theo `Howsawi et al. 2026`, `PMC13807713`: trong CHB-MIT, `chb01` và `chb21` là cùng một bệnh nhi ghi cách nhau 1.5 năm nên khi mở rộng đa bệnh nhân bắt buộc phải gom chung vào một nhóm chủ thể!)*
2. **Phơi nhiễm nghiên cứu lịch sử & Giới hạn thiên lệch chọn mô hình (`Varma & Simon 2006`; `Cawley & Talbot 2010`):**
   - Vì các nhà nghiên cứu và vòng lặp thiết kế đã quan sát `chb01` qua 6 pha liên tiếp, ngay cả xác thực chéo lồng cục bộ theo fold (*fold-local nested CV*) cũng chỉ loại bỏ rò rỉ *tự động* giữa các fold chứ **không** biến `chb01` thành "tập kiểm định độc lập chưa từng nhìn thấy". Mọi đánh giá ngoại suy thực thụ bắt buộc phải khóa toàn bộ siêu tham số trước khi chạm vào bệnh nhân mới chưa từng mở (`chb02`, `chb03`, `chb05`+, `Siena`, `EPILEPSIAE`).
3. **Chưa đạt đồng thời `5/5` mục tiêu `DOCX` (`NOT_FULLY_ACHIEVED`):**
   - Chưa có mô hình nào đồng thời vượt `PR-AUC >= 0.50` trên `42/42` EDF (tỷ lệ tiền cơn chỉ `8.26%`), và `B2_S2` (`7/7` nhạy) vẫn vượt trần `FAR/h <= 0.50` (`0.5722/h`). Bài toán giữ đồng thời độ nhạy cao và báo động giả thấp dưới trôi phân phối liên ngày (`WF_B2` `FAR = 0.83/h`) vẫn là thách thức mở.
4. **Hạn chế về nguồn gốc đồng hồ & dữ liệu ẩn danh của `CHB-MIT`:**
   - Dấu thời gian ghi trong tệp EDF của `CHB-MIT` đã bị dịch chuyển để ẩn danh bệnh nhân và không có nhãn giai đoạn giấc ngủ (*polysomnography*) hay lịch uống thuốc. Do đó, mọi hiện tượng trôi phân phối theo thời gian (`PE r = +0.4751`, điểm nóng báo giả ở Fold 3) chỉ được ghi nhận là **trôi thống kê theo trục thời gian**, tuyệt đối không suy đoán sinh lý chưa kiểm chứng.
5. **Chưa đạt điều kiện chứng nhận rủi ro mẫu hữu hạn (`LTT` `0/7` abstained):**
   - Để `LTT` có thể phát ngưỡng kèm bảo chứng FWER $(\alpha = 0.03, \delta = 0.10)$ mà không từ chối, cần tối thiểu $B_{\min} = 76$ khối liên cơn gần như độc lập — đòi hỏi dữ liệu ghi liên tục nhiều ngày/nhiều tuần (vượt xa `~7–8 h` mỗi fold hiệu chuẩn trên `chb01`).
6. **Khoảng cách giữa phát lại hồi cứu (*retrospective replay*) và thử nghiệm lâm sàng tiền cứu (*prospective clinical trial*):**
   - Dù Branch B đã chứng minh `0.0` nhìn trước tương lai, `0` nhãn tiên tri và độ trễ xử lý `8.3–12.1 ms` trên `40.55 h` dữ liệu `chb01`, triển khai lâm sàng thực thụ (`Cook et al. 2013`; `Kerr et al. 2024`) còn đối mặt với tuột/khô điện cực, biến thiên trở kháng nhiều ngày, nhiễu vận động ngoài đời thực, tiêu thụ pin phần cứng nhúng và yêu cầu phê duyệt thiết bị y tế (FDA/CE/ISO 13485). **Kho mã này tuyệt đối không phải thiết bị y tế và không được dùng cho quyết định lâm sàng.**
