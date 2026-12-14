# 03. Giáo trình Tự học (`CNN–TCN`, `ABL3` vs `B3`), Hướng dẫn Thực hành 3 Notebook & Hỏi–Đáp Bảo vệ Đồ án

Tài liệu này được biên soạn theo trình tự sư phạm rõ ràng giúp sinh viên nắm vững bản chất xử lý tín hiệu số, kiến trúc mạng tích chập giãn nở `CNN–TCN`, quy trình thực nghiệm không rò rỉ dữ liệu trên 3 notebook Google Colab và chuẩn bị cho buổi báo cáo bảo vệ đồ án.

---

## PHẦN A. KIẾN THỨC NỀN TẢNG CỐT LÕI

### Bài 1. Phân biệt *Dự đoán cơn (Seizure Prediction)* với *Phát hiện cơn (Seizure Detection)* & Khái niệm `SPH` / `SOP`

- **Seizure Detection (Phát hiện cơn):** Nhận diện cơn động kinh *khi cơn đã khởi phát* (`ictal`), chủ yếu phục vụ ghi nhận y khoa hoặc kích thích thần kinh vòng kín, không đủ thời gian cảnh báo sớm cho người bệnh chủ động phòng tránh chấn thương.
- **Seizure Prediction (Dự đoán cơn — bài toán của đồ án):** Nhận diện giai đoạn tiền cơn (**`preictal`**) *trước khi* cơn khởi phát nhằm phát cảnh báo sớm trong khoảng thời gian hữu ích.

Theo chuẩn đánh giá lâm sàng của **Maiwald et al. (2004)** và **Snyder et al. (2008)**, trục thời gian quanh thời điểm khởi phát cơn $t_{\text{onset}}$ (ví dụ `chb01_evt_01` tại $t_{\text{onset}} = 10.206\text{ s}$) được chia thành 4 vùng:

```text
   Interictal (y=0)       |   SOP = 1740 s (y=1)    | SPH=60s | Ictal | Postictal 120s
--------------------------|-------------------------|---------|-------|------------------> thời gian
                   t_onset - 1800s            t_onset - 60s  t_onset  t_offset
                   (8.406 s)                  (10.146 s)    (10.206s) (10.246 s)
```

1. **`SOP` (Seizure Occurrence Period = `1.740 s` = `29 phút`):** Khoảng thời gian mà một đợt báo động bật lên trong đó được ghi nhận là **dự đoán đúng (`TP`)**.
2. **`SPH` (Seizure Prediction Horizon = `60 s`):** Khoảng đệm can thiệp tối thiểu ngay trước cơn. Báo động xuất hiện sát cơn hơn `60 s` bị tính là **báo muộn (`FN_LATE`)**, không được tính `TP`. Khi tính `ROC-AUC` và `PR-AUC`, `84` cửa sổ thuộc vùng `SPH` được loại khỏi phép xếp hạng nhị phân (`28.887 - 84 = 28.803` cửa sổ).
3. **`Warning Time` (Thời gian báo trước):** $WT = t_{\text{onset}} - t_{\text{alarm}}$. Ví dụ trên `B3 (seed = 42)` đối với `chb01_evt_01`, báo động bật lúc `9.165 s` nên $WT = 10.206 - 9.165 = \mathbf{1.041\text{ s}}$ (`17 phút 21 giây`).
4. **`Ictal` & `Postictal (120 s)`:** Vùng đang diễn ra cơn và phục hồi ngay sau cơn, không gán nhãn interictal.

---

### Bài 2. Xử lý Tín hiệu EEG & Nguyên nhân Bộ lọc Offline (`ABL3`) Gây Rò rỉ Tương lai

#### 2.1. Bốn bước tiền xử lý tín hiệu chuẩn trên `chb01`
- **Quy đổi đơn vị `V → uV`:** Thư viện MNE đọc tệp `.edf` ở đơn vị Volt ($\sim 10^{-5}\text{ V}$); nhân $10^6$ để chuyển sang microvolt (`uV`, cỡ $10\text{–}100\,\mu\text{V}$) giúp ổn định số học dấu phẩy động.
- **Loại bỏ kênh trùng lặp `T8-P8`:** Tệp `.edf` gốc của `chb01` chứa `23` kênh do kênh `T8-P8` xuất hiện hai lần. Pipeline giữ lần xuất hiện đầu tiên, chuẩn hóa về đúng **`22` kênh lưỡng cực** theo [artifacts/phase01/chb01_channel_spec.json](../artifacts/phase01/chb01_channel_spec.json).
- **Lọc băng rộng `0,5–70 Hz` + Notch `50/60 Hz`:** Khử trôi đường nền tần số thấp (`< 0,5 Hz`), nhiễu cao tần (`> 70 Hz`) và nhiễu nguồn điện `50/60 Hz`.
- **Tách 5 băng tần sinh lý:** $\delta$ (`0,5–4 Hz`), $\theta$ (`4–8 Hz`), $\alpha$ (`8–13 Hz`), $\beta$ (`13–30 Hz`), $\gamma$ (`30–70 Hz`).

#### 2.2. Bản chất toán học của rò rỉ tương lai (`ABL3` vs `B3`)
- **Bộ lọc `zero-phase` (Nhánh A — `ABL3`):** Chuỗi lọc FIR đối xứng của MNE (`1.691` taps bandpass nối tiếp `1.691` taps notch → `3.381` taps hiệu dụng) tính giá trị tại thời điểm $t = 30,0\text{ s}$ bằng tổ hợp tuyến tính của cả quá khứ (`23,4 s .. 30,0 s`) **lẫn tương lai (`30,0 s .. 36,6 s`)** (`+1.690` mẫu = **`+6,6016 s`**, xấp xỉ **`~6,60 s`**). Trong kiểm định [artifacts/phase01/lookahead_synthetic_audit.json](../artifacts/phase01/lookahead_synthetic_audit.json), thay đổi tín hiệu sau mốc `30 s` làm tín hiệu trước mốc `30 s` của Nhánh A lệch tới **`235,59 uV`**. Trong vận hành thời gian thực, dữ liệu của `6,60 s` tương lai chưa tồn tại nên Nhánh A chỉ đóng vai trò tham chiếu offline.
- **Bộ lọc nhân quả `zero-lookahead` (Nhánh B — `B3`):** `CausalSOSFilterChain`, `CausalMultibandFilterbank` và `CausalPolyphaseDecimator2x` sử dụng phương trình sai phân một chiều `scipy.signal.sosfilt(..., zi=...)` chỉ phụ thuộc vào các mẫu $x[\tau]$ với $\tau \le t$. Khi gây nhiễu tùy ý tại $t' > t$, sai khác đầu ra tại mọi $\tau \le t$ luôn đạt chính xác **`max_abs_diff == 0,0`**.
- **Xử lý `41/41` khoảng gián đoạn giữa các tệp `.edf`:** Mọi chỗ chuyển tiếp giữa 2 tệp `.edf` liên tiếp của `chb01` đều có khoảng nghỉ vật lý (`>= 5 s`). Tuyệt đối không nối mảng `np.concatenate` xuyên khoảng trống; toàn bộ trạng thái bộ lọc (`zi`), pha giảm mẫu, bộ đệm cửa sổ, `Firing Power` và `refractory` đều được reset khi $\Delta t > 0,050\text{ s}$.

---

### Bài 3. Công thức Tính Trường tiếp nhận (`Receptive Field`) của `CNN–TCN` (`128.097` tham số)

Đầu vào của `MultiScaleCNNTCNModel` là cửa sổ `10 s` ở `128 Hz` (`T = 1.280` mẫu, `5` băng tần × `22` kênh = `110` kênh đặc trưng, tensor `[B, 110, 1280]`):

1. **Multi-Scale Stem (`k = 3, 7, 15`, `stride = 2`):** Giảm chiều dài chuỗi `1.280 → 640`, trường tiếp nhận nhánh rộng nhất `RF = 15` mẫu (`0,12 s`), bước nhảy tích lũy `J = 2`.
2. **Stage-2 Conv (`k = 5`, `stride = 2`):** Giảm chiều dài `640 → 320`, `RF = 15 + (5 - 1) × 2 = 23` mẫu, bước nhảy tích lũy `J = 4`.
3. **6 khối TCN giãn nở tách chiều (`k = 5`, mỗi khối gồm 2 lớp `depthwise` liên tiếp với hệ số giãn $d \in \{1, 2, 4, 8, 16, 24\}$):**
   - Độ mở rộng mỗi khối: $\Delta RF = 2 \times (k - 1) \times d \times J = 2 \times 4 \times d \times 4 = 32 \cdot d$ mẫu.
   - Tổng hệ số giãn: $\sum d = 1 + 2 + 4 + 8 + 16 + 24 = 55$.
   - **Tổng trường tiếp nhận:** $RF_{\text{total}} = 23 + 32 \times 55 = 23 + 1.760 = \mathbf{1.783\text{ mẫu}}$.
   - Quy đổi theo tần số `128 Hz`: $1.783 / 128 = \mathbf{13,9297\text{ s} \ge 10,0\text{ s}}$.

Như vậy, với `128.097` tham số gọn nhẹ, mạng bao phủ trọn `100%` cửa sổ `10 s` mà không cần hồi quy tuần tự như LSTM.

---

### Bài 4. Giao thức `A1`, `Firing Power`, `FAR/h`, `TIW` và Kiểm định `Snyder (2008)`

- **Vì sao không được chia K-Fold ngẫu nhiên trên cửa sổ trượt?** Hai cửa sổ liên tiếp `[0 s, 10 s]` và `[5 s, 15 s]` chồng lấn `50%` số mẫu EEG. Chia ngẫu nhiên làm dữ liệu tập kiểm thử trùng một nửa với tập huấn luyện (rò rỉ thời gian), tạo `ROC-AUC` ảo nhưng thất bại trên cơn mới. Giao thức **`A1` Leave-One-Event-Cluster-Out** tách rời hoàn toàn **4 vai trò** theo tệp và cụm cơn: `fit_train`, `inner_validation`, `calibration`, `outer_test`.
- **Cơ chế `Firing Power` + `Hysteresis` + `Refractory`:** Với ngưỡng cửa sổ `APT` chọn trên `calibration` và cửa sổ trượt `Firing Power` dài `60 s` (`12` bước `5 s`, mẫu số cố định `12`):
  * Báo động **bật** khi tỷ lệ cửa sổ vượt ngưỡng đạt `FP >= 0,50` (`>= 6/12` bước).
  * Báo động **duy trì** cho tới khi `FP < 0,25` (`<= 2/12` bước) mới tắt (cơ chế trễ `hysteresis` chống bật/tắt liên tục).
  * Sau khi tắt, hệ thống vào thời gian **trơ (`refractory`) `900 s` (`15 phút`)**.
- **Ý nghĩa các chỉ số lâm sàng:**
  * **`FAR/h`:** Số đợt báo động giả chia cho tổng số giờ interictal (`36,7014 giờ`). Ở kết quả chính thức ngày `14/12/2026`, `ABL3` đạt `14 / 36,7014 = 0,381457 / h`; `B3` đạt `16 / 36,7014 = 0,435951 / h`.
  * **`TIW` (Time in Warning):** Tỷ lệ tổng thời gian interictal mà trạng thái cảnh báo đang bật (`4,11%` trên `ABL3`; `4,58%` trên `B3` Cache và `4,05%` trên `B3` Streaming).
  * **Kiểm định `Snyder (2008)` (`doi:10.1088/1741-2560/5/4/004`):** Tính xác suất để một bộ phát cảnh báo ngẫu nhiên Poisson có cùng `FAR/h` dự đoán trúng từ `TP` cơn trở lên trong `7` cơn. Cả `ABL3` (`p = 0,000136 < 0,05`) và `B3` (`p = 0,027923 < 0,05`) đều vượt mức ngẫu nhiên có ý nghĩa thống kê.

---

## PHẦN B. HƯỚNG DẪN THỰC HÀNH TỪNG BƯỚC TRÊN 3 NOTEBOOK GOOGLE COLAB

### 1. Notebook `01`: [colab/01_Data_Preprocessing.ipynb](../colab/01_Data_Preprocessing.ipynb) *(Runtime: CPU)*
- **Ô cấu hình đầu tiên:** Chọn `PREPROCESS_BRANCH = "both"` (`"A"`, `"B"` hoặc `"both"`) và `FORCE_REBUILD = False` (tái sử dụng cache hợp lệ nếu đã có; đặt `True` nếu muốn tính mới hoàn toàn vào thư mục riêng).
- **`Bước 1–3`:** Kết nối Google Drive (`/content/drive/MyDrive/EEG_Research`), tải mã nguồn đúng commit trước khi `import src.*`, cài đặt và xác thực phiên bản thư viện (`mne==1.13.2`, `antropy==0.2.3`, `numba`, `scipy`, `h5py`, `pandas`, `tqdm`, ...).
- **`Bước 4–6`:** Kiểm kê dữ liệu `.edf` trên Drive, tự động tải các tệp còn thiếu từ PhysioNet (`https://physionet.org/files/chbmit/1.0.0/chb01/`), kiểm tra `42/42` mã băm `SHA-256`, ánh xạ `22` kênh lưỡng cực, dựng trục thời gian `145.988 s` và kiểm định tính tách biệt của giao thức `A1`.
- **`Bước 7–9`:** Thực hiện tiền xử lý 5 băng tần `128 Hz` không tính Entropy cho Nhánh A và/hoặc Nhánh B, lưu `active_cache_info.json` (kèm `.sha256.json`), kiểm tra toàn vẹn `SHA-256` trực tiếp trên Drive và xác nhận đủ `29.155` cửa sổ vật lý `[N_win, 5, 22, 1280]`.

### 2. Notebook `02`: [colab/02_Train_Test_ABL3.ipynb](../colab/02_Train_Test_ABL3.ipynb) *(Runtime: GPU `Tesla T4`)*
- **`Bước 0`:** Chọn `MODE = "RETRAIN_FROM_SCRATCH"` (huấn luyện mới từ đầu) hoặc `MODE = "RESUME"` (tiếp tục lần chạy gián đoạn hoặc đọc lại lần chạy đã hoàn thành, ví dụ `RUN_ID = "run_20261214_074252"`), `SEED = 42`, `FOLDS = [0, 1, 2, 3, 4]`.
- **`Bước 1–3`:** Thiết lập môi trường và hàm đọc JSON có xác thực `.sha256.json`, sao chép song song `42` shard Nhánh A sang SSD `/content/cache_ssd`, kiểm tra bảng phân chia `A1` 5-fold và khởi tạo kiến trúc `CNN–TCN` (`128.097` tham số).
- **`Bước 4`:** Huấn luyện 5 folds với `SOPFocusedPairwiseRankHuberLoss`, tự động đồng bộ checkpoint sau mỗi epoch lên `EEG_Research/personal_verification/ABL3_seed42/<RUN_ID>/`, chạy suy luận và đánh giá lâm sàng.
- **`Bước 5–6`:** Vẽ biểu đồ `train_loss` / `inner_val_loss` của 5 folds (`abl3_learning_curves.png`), xác thực `suite_summary.json` và in bảng chỉ số lâm sàng (`APT`, `Strict LTT`, `Heuristic LTT`) cùng bảng kết quả chi tiết từng cơn động kinh từ `event_ledger.csv`.

### 3. Notebook `03`: [colab/03_Train_Test_B3.ipynb](../colab/03_Train_Test_B3.ipynb) *(Runtime: GPU `Tesla T4`)*
- **`Bước 0–6`:** Quy trình huấn luyện và đánh giá tương ứng cho cấu hình nhân quả **Nhánh B (`B3`)** trên cache `CAUSAL_ZERO_LOOKAHEAD` (kết quả chính thức lưu tại `EEG_Research/personal_verification/B3_seed42/run_20261214_094802`), kèm cờ `REUSE_SAVED_STREAMING = True` mặc định.
- **`Cell B-1` (Kiểm chứng nhân quả `Zero-Lookahead`):** Gây nhiễu tương lai tại $t' > 30,0\text{ s}$ và xác nhận Nhánh B đạt `max_abs_diff == 0,0` (so với rò rỉ `~6,60 s` của chuỗi lọc `bandpass + notch` Nhánh A).
- **`Cell B-2` (Streaming bằng trọng số thật & đối chiếu 13 điểm kiểm tra):** Đo độ trễ suy luận `batch_size = 1` bằng trọng số `B3` đã huấn luyện và đối chiếu `Path A` (suy luận từ cache) với `Path B` (streaming trực tiếp từ `42` tệp `.edf` gốc không dùng nhãn tương lai). Cơ chế đọc JSON tự động loại trừ toàn bộ tệp sidecar `*.sha256.json`, kiểm tra mã băm `SHA-256` + schema và cho phép đọc lại ngay kết quả streaming đã lưu khi `REUSE_SAVED_STREAMING = True`.
- **`Cell B-3` (So sánh khoa học `ABL3` và `B3`):** Nếu trên Google Drive đã có kết quả Nhánh A (`ABL3`), ô tự động đọc dữ liệu thực tế và lập bảng so sánh trực tiếp `ABL3` vs `B3`; nếu chưa chạy Nhánh A, ô thông báo rõ ràng và vẫn hoàn tất độc lập.

---

## PHẦN C. 10 CÂU HỎI & TRẢ LỜI MẪU BẢO VỆ ĐỒ ÁN

**Câu 1: Vì sao đề tài chọn kiến trúc `Multi-Scale CNN–TCN` Temporal-Only (`128.097` tham số) để đối chứng Nhánh A (`ABL3`) và Nhánh B (`B3`)?**
> *Trả lời:* Kiến trúc `CNN–TCN` tách chiều có 4 ưu điểm phù hợp với bài toán dự đoán cơn trên dữ liệu ít sự kiện: (1) số tham số nhỏ gọn (`128.097`) hạn chế quá khớp khi chỉ có `7` cơn động kinh; (2) trường tiếp nhận giải tích `13,93 s >= 10,0 s` bao phủ toàn bộ cửa sổ bằng tích chập song song mà không cần chuỗi hồi quy chậm như LSTM; (3) loại bỏ hoàn toàn bước tính Entropy tốn thời gian trên CPU; và (4) giữ nguyên 100% kiến trúc giữa `ABL3` và `B3` giúp cô lập chính xác tác động của tiền xử lý nhân quả.

**Câu 2: Vì sao loại bỏ 66 đặc trưng Entropy (`SE/SPE/PE`) có trong mã tham chiếu `pipeline_3e_v17`?**
> *Trả lời:* Thử nghiệm đối chứng ghép cặp ở [artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json](../artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json) chứng minh bỏ nhánh Entropy giảm số tham số từ `136.001` xuống `128.097`, triệt tiêu hoàn toàn nút cổ chai tính `Sample/Spectral/Permutation Entropy` trên CPU (`~361 ms/cửa sổ`), giúp hệ thống đáp ứng streaming thời gian thực mà không làm giảm năng lực phân loại (thậm chí cải thiện độ nhạy sự kiện trên `seed = 42` và `seed = 123`).

**Câu 3: Tại sao cấu hình `B3` đặt `causal_padding = False` ở các lớp `Conv1d` nội bộ mà vẫn đảm bảo `Zero-Lookahead`?**
> *Trả lời:* Tại mỗi thời điểm quyết định $t$, mô hình chỉ nhận bộ đệm cửa sổ quá khứ $[t - 10\text{ s},\, t]$ gồm `1.280` mẫu **đã được thu nhận hoàn toàn trước hoặc tại $t$**. Việc tích chập đối xứng bên trong đoạn $[t - 10\text{ s},\, t]$ không bao giờ truy cập bất kỳ mẫu tương lai nào $t' > t$, được chứng minh thực nghiệm bằng kiểm định nhiễu tương lai đạt `max_abs_diff == 0,0`. Đồng thời, giữ `causal_padding = False` đảm bảo mạng thần kinh của `B3` đồng nhất 100% với `ABL3`.

**Câu 4: Tại sao trên lần chạy chính thức ngày `14/12/2026` (`seed = 42`), `ABL3` đạt `6/7` (`85,71%`) còn `B3` đạt `4/7` (`57,14%`), dù `ROC-AUC` của `B3` (`0,844788`) nhỉnh hơn `ABL3` (`0,842745`)?**
> *Trả lời:* Ba bằng chứng định lượng cho thấy bộ lọc nhân quả không làm mất thông tin tiền cơn: (1) `Mean Fold ROC-AUC` (`0,844788` vs `0,842745`) và `Mean Fold AP` (`0,251189` vs `0,254444`) gần như ngang bằng nhau; (2) khi áp trực tiếp trọng số `ABL3` sang dữ liệu nhân quả `B3` (Zero-Shot), độ nhạy vẫn đạt `6/7` (`85,71%`); (3) khi xét trung bình trên 3 seeds (`42, 123, 2026`), `ABL3` đạt `61,90 ± 24,28%` (`[6, 5, 2]`) còn `B3` đạt `57,14 ± 0,00%` (`[4, 4, 4]`), chỉ chênh lệch `4,76%`. Sự khác biệt `6/7` so với `4/7` tại một seed đơn lẻ đến từ độ nhạy của ngưỡng cắt cứng `APT` trên cỡ mẫu nhỏ `7` sự kiện.

**Câu 5: Nguyên nhân nào khiến `PR-AUC` (`~0,253` trên `ABL3`, `~0,250` trên `B3`) chưa đạt mức mục tiêu `0,50`?**
> *Trả lời:* Có hai nguyên nhân chính: (1) dữ liệu EEG liên tục có sự mất cân bằng lớp lớn với tỷ lệ cửa sổ tiền cơn chỉ chiếm `8,26%` (`2.378 / 28.803`), nên mức ngẫu nhiên của `PR-AUC` là `0,0826` (`~0,25` đã gấp hơn `3×` ngẫu nhiên); (2) hàm mất mát xếp hạng từng cặp tối ưu cận trên lồi của `1 - ROC-AUC` (xếp hạng toàn cục) chứ chưa tối ưu trực tiếp Precision ở vùng ngưỡng rất cao, nơi các đoạn nhiễu cơ hoặc sóng ngủ interictal dễ tạo điểm số cao giả.

**Câu 6: Tại sao phương pháp kiểm soát rủi ro thống kê `Strict LTT` trả về `0/7` (`ABSTAINED`)?**
> *Trả lời:* Với mức rủi ro mục tiêu $\alpha = 0,03$ và mức ý nghĩa FWER $\delta = 0,10$, bất đẳng thức nhị thức $(1 - \alpha)^B \le \delta$ đòi hỏi tối thiểu $B_{\min} = 76$ khối interictal độc lập trên tập `calibration` để có thể bác bỏ giả thuyết không ngay cả khi có `0` lỗi. Trên từng fold của `chb01`, tập `calibration` chỉ có `~24–33` khối `15 phút` và có tự tương quan theo thời gian, nên `Strict LTT` chủ động từ chối cấp ngưỡng là đúng bản chất toán học, tránh đưa ra chứng nhận thống kê thiếu cơ sở.

**Câu 7: Đồ án đã kiểm soát nguy cơ rò rỉ dữ liệu (`data leakage`) qua những tầng nào?**
> *Trả lời:* Bốn tầng kiểm soát độc lập: (1) phân chia theo cụm sự kiện `A1` với 4 tập rời nhau hoàn toàn theo tệp (`fit_train`, `inner_validation`, `calibration`, `outer_test`), tuyệt đối không chia ngẫu nhiên các cửa sổ chồng lấn; (2) `TemperatureScaling` chỉ học trên `inner_validation`, ngưỡng `APT` chỉ chọn trên `calibration`, `outer_test` chỉ đánh giá một lần; (3) Nhánh B khử hoàn toàn look-ahead `~6,60 s` của bộ lọc offline (`max_abs_diff == 0,0`) và xóa trạng thái tại mọi khoảng trống `> 0,050 s`; (4) `CausalStreamingEngine` chặn fail-closed mọi trường nhãn tương lai (`NoOracleViolationError`).

**Câu 8: Vì sao ở Fold 3 của `B3`, `Path B` (Streaming không oracle) có `TIW = 4,05%` thấp hơn `Path A` (Cache `4,58%`) dù tensor đặc trưng khớp `bit-exact 0,0`?**
> *Trả lời:* Ngay sau sự kiện `chb01_evt_06` trong `chb01_21.edf` (`71.779–71.872 s`), `Path A` loại bỏ các cửa sổ `ictal`/`postictal` trước khi chạy máy trạng thái báo động, tạo ra khoảng trống nhân tạo `> 7,5 s` làm reset sớm thời gian trơ `900 s` và sinh báo động giả lúc `72.027 s`. Trong khi đó `Path B` chạy liên tục không dùng nhãn oracle nên thời gian trơ `900 s` từ báo động đúng trước cơn (`71.487 s`) tự nhiên kéo dài qua cơn, lùi báo động giả xuống `72.737 s`, giữ nguyên `TP = 4/7`, `FA = 16`, `FAR/h = 0,435951`, `Median WT = 704,0 s` và giảm `TIW` xuống `4,05%`.

**Câu 9: Quy trình tái lập thực nghiệm trên Google Colab và kiểm chứng tính toàn vẹn dữ liệu trên Google Drive được thiết kế như thế nào?**
> *Trả lời:* Toàn bộ thực nghiệm được cố định hạt giống ngẫu nhiên qua `scripts/run_deterministic.py` (`PYTHONHASHSEED`, `random`, `numpy`, `torch`, thuật toán CUDA tất định `FP32`), đồng bộ checkpoint sau mỗi epoch lên thư mục riêng theo `RUN_ID` trên Google Drive để hỗ trợ `RESUME` khi phiên Colab ngắt kết nối. Mọi tệp JSON kết quả (`suite_summary.json`, biên bản streaming) đều đi kèm tệp kiểm chứng `.sha256.json`; trước khi đọc chỉ số, notebook tự động loại trừ tệp sidecar `.sha256.json`, đối chiếu mã băm `SHA-256` + kích thước byte và kiểm tra cấu trúc khóa JSON.

**Câu 10: Hướng phát triển tiếp theo của đề tài là gì?**
> *Trả lời:* Bốn hướng trọng tâm: (1) mở rộng đánh giá trên toàn bộ các bệnh nhân `chb02..chb24` của `CHB-MIT` và các bộ dữ liệu EEG dài ngày hơn để đủ cỡ mẫu $B \ge 76$ khối cho `LTT`; (2) đánh giá theo giao thức tiền cứu thuần thời gian (chỉ huấn luyện trên các bản ghi quá khứ, kiểm thử trên các bản ghi tương lai); (3) thiết kế hàm mất mát tối ưu trực tiếp `Top-K Precision / PR-AUC` để nâng `PR-AUC` tiến tới ngưỡng `0,50`; và (4) chuẩn hóa thích nghi nhân quả theo chu kỳ thức–ngủ chỉ dựa trên lịch sử tín hiệu quá khứ.

---

## PHẦN D. TÀI LIỆU THAM KHẢO KHOA HỌC

| Tài liệu | Vai trò trong đồ án | Định danh học thuật |
|---|---|---|
| **Goldberger et al. (2000)** — *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 101(23) | Nguồn dữ liệu sinh lý mở chuẩn hóa PhysioNet (`CHB-MIT`) | `doi:10.1161/01.CIR.101.23.e215` |
| **Shoeb (2009)** — *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*, MIT PhD Thesis | Công trình gốc xây dựng bộ dữ liệu `CHB-MIT` (`256 Hz`) | MIT DSpace (`1721.1/54669`) |
| **Maiwald et al. (2004)** — *Comparison of three nonlinear seizure prediction methods by means of the seizure prediction characteristic*, Physica D 194(3–4) | Khung đánh giá chuẩn `SPH`, `SOP`, `Event Sensitivity` và `FAR/h` | `doi:10.1016/j.physd.2004.02.013` |
| **Snyder et al. (2008)** — *The statistics of a practical seizure warning system*, J. Neural Eng. 5(4) | Kiểm định thống kê so với bộ dự báo ngẫu nhiên Poisson và `TIW` | `doi:10.1088/1741-2560/5/4/004` |
| **Teixeira et al. (2011)** — *EPILAB: A software package for studies on the prediction of epileptic seizures*, J. Neurosci. Methods 200(2) | Phương pháp hậu xử lý cảnh báo **Firing Power** | `doi:10.1016/j.jneumeth.2011.07.003` |
| **Widmann, Schröger & Maess (2015)** — *Digital filter design for electrophysiological data – a practical approach*, J. Neurosci. Methods 250 | Cơ sở thiết kế bộ lọc số nhân quả và phân tích méo pha/rò rỉ `zero-phase` trên EEG | `doi:10.1016/j.jneumeth.2014.08.002` |
| **Guo et al. (2017)** — *On Calibration of Modern Neural Networks*, ICML 2017 | Hiệu chuẩn xác suất đơn tham số **Temperature Scaling** | `arXiv:1706.04599` |
| **Bai, Kolter & Koltun (2018)** — *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* | Kiến trúc mạng tích chập giãn nở **TCN** | `arXiv:1803.01271` |
| **Kuhlmann et al. (2018)** — *Seizure prediction — ready for a new era*, Nature Reviews Neurology 14(10) | Chuẩn mực đánh giá dự đoán động kinh chống rò rỉ dữ liệu | `doi:10.1038/s41582-018-0055-2` |
| **Ingolfsson et al. (2020)** — *EEG-TCNet: An Accurate Temporal Convolutional Network for Embedded Motor-Imagery Brain–Machine Interfaces*, IEEE SMC | Thiết kế tích chập tách chiều gọn nhẹ cho tín hiệu EEG | `doi:10.1109/SMC42975.2020.9283028` |
| **Angelopoulos et al. (2025)** — *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control*, JMLR 26(72) | Lý thuyết kiểm soát rủi ro hữu hạn mẫu **LTT** | `arXiv:2110.01052` |
