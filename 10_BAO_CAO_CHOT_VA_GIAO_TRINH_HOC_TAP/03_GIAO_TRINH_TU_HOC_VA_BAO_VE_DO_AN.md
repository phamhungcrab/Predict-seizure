# 03. Giáo trình Tự học (`CNN–TCN`, `ABL3` vs `B3`), Hướng dẫn Đọc từng Cell 3 Notebook & Hỏi–Đáp Bảo vệ Đồ án

Tài liệu này được viết theo phong cách **sư phạm, trực quan, không nhảy cóc** để bất kỳ sinh viên nào cũng có thể tự hiểu bản chất toán–tín hiệu–học sâu đằng sau từng dòng cấu hình, chạy lại thành công 3 Google Colab Notebooks và tự tin trả lời các câu hỏi phản biện chuyên sâu trước giảng viên.

---

## PHẦN A. GIÁO TRÌNH NỀN TẢNG (TỪ ZERO ĐẾN LÀM CHỦ HỆ THỐNG)

### Bài 1. Phân biệt *Dự đoán cơn (Prediction)* với *Phát hiện cơn (Detection)* & Khái niệm `SPH` / `SOP`

Nhiều bài báo sinh viên hay nhầm lẫn hai bài toán hoàn toàn khác nhau:
- **Seizure Detection (Phát hiện cơn):** Nhận diện cơn động kinh *khi nó đang xảy ra* (`ictal`). Việc này không đủ thời gian để bệnh nhân ngồi xuống nơi an toàn hay dùng thuốc cắt cơn.
- **Seizure Prediction (Dự đoán cơn — bài toán của đồ án này):** Nhận diện trạng thái tiền cơn (**`preictal`**) *trước khi* cơn bùng phát để kịp phát cảnh báo sớm.

Trên trục thời gian trước một cơn động kinh khởi phát tại $t_{\text{onset}}$ (ví dụ `chb01_evt_01` tại $t_{\text{onset}} = 10.206\text{ s}$), quy chuẩn lâm sàng **Maiwald et al. (2004)** và **Snyder et al. (2008)** chia làm 4 vùng:

```text
  Interictal (y=0)       |   SOP = 1740 s (y=1)    | SPH=60s | Ictal | Postictal 120s
-------------------------|-------------------------|---------|-------|------------------> thời gian
                  t_onset - 1800s            t_onset - 60s  t_onset  t_offset
                  (8.406 s)                  (10.146 s)    (10.206s) (10.246 s)
```

1. **`SOP` (Seizure Occurrence Period = `1.740 s` = `29 phút`):** Khoảng cửa sổ mà một báo động phát ra trong vùng này được tính là **dự đoán đúng (`TP`)**.
2. **`SPH` (Seizure Prediction Horizon = `60 s`):** Khoảng thời gian can thiệp tối thiểu trước cơn. Nếu báo động chỉ kêu ở giây thứ `10.180` (còn `26 s < 60 s`), nó là **quá muộn (`FN_LATE`)**, không được tính `TP`. Khi tính `ROC-AUC` và `PR-AUC`, `84` cửa sổ thuộc vùng `SPH` trên toàn bộ `chb01` bị loại khỏi phép xếp hạng (`28.887 - 84 = 28.803` cửa sổ).
3. **`Warning Time` (Thời gian cảnh báo):** $WT = t_{\text{onset}} - t_{\text{alarm}}$. Ví dụ ở `B3 (seed = 42)` đối với `chb01_evt_01`, báo động bật tại `9.165 s` nên $WT = 10.206 - 9.165 = \mathbf{1.041\text{ s}}$ (`17 phút 21 giây`).
4. **`Ictal` & `Postictal (120 s)`:** Vùng đang lên cơn và hồi phục sau cơn, không gán nhãn interictal.

---

### Bài 2. Xử lý tín hiệu EEG & Vì sao bộ lọc Offline (`ABL3`) gây rò rỉ tương lai?

#### 2.1. Bốn phép xử lý tín hiệu bắt buộc trên `chb01`
- **Đổi đơn vị `V → uV`:** Thư viện MNE đọc tệp EDF về đơn vị Volt (giá trị cỡ $10^{-5}\text{ V}$). Ta nhân $10^6$ để đưa về microvolt (`uV`, cỡ $10\text{–}100\,\mu\text{V}$), giúp số học dấu phẩy động ổn định.
- **Khử trùng lặp kênh `T8-P8`:** Tệp EDF gốc của `chb01` ghi kênh `T8-P8` tới hai lần (`23` kênh). Nếu giữ cả hai, trọng số mạng bị thiên lệch kênh thái dương phải; pipeline chuẩn hóa còn đúng **`22` kênh** theo [artifacts/phase01/chb01_channel_spec.json](../artifacts/phase01/chb01_channel_spec.json).
- **Lọc băng rộng `0,5–70 Hz` + Notch `50/60 Hz`:** Loại trôi đường nền DC (`< 0,5 Hz`), nhiễu cơ/cao tần (`> 70 Hz`) và nhiễu lưới điện `50/60 Hz`.
- **Tách 5 băng tần sinh lý:** $\delta$ (`0,5–4 Hz`, sóng chậm giấc ngủ), $\theta$ (`4–8 Hz`), $\alpha$ (`8–13 Hz`, nhịp nghỉ chẩm), $\beta$ (`13–30 Hz`), $\gamma$ (`30–70 Hz`, hoạt động vỏ não nhanh).

#### 2.2. Trực giác toán học về rò rỉ tương lai (`ABL3` vs `B3`)
- **Bộ lọc `zero-phase` (Branch A — `ABL3`):** Để tính mẫu đã lọc tại giây thứ `t = 30,0 s`, bộ lọc FIR đối xứng của MNE cần cộng có trọng số cả các mẫu quá khứ (`23,4 s .. 30,0 s`) **LẪN các mẫu tương lai (`30,0 s .. 36,6 s`)** (`+1.690` mẫu = **`+6,6016 s`**). Trong thí nghiệm kiểm định [artifacts/phase01/lookahead_synthetic_audit.json](../artifacts/phase01/lookahead_synthetic_audit.json), chỉ cần thay đổi tín hiệu sau mốc `t = 30 s`, mẫu trước mốc `t = 30 s` ở Branch A lập tức biến dạng tới **`235,59 uV`**! Trên thiết bị thực tế, ta chưa hề có tín hiệu của `6,6 s` tương lai nên Branch A **không thể triển khai live**.
- **Bộ lọc nhân quả `zero-lookahead` (Branch B — `B3`):** `CausalSOSFilterChain`, `CausalMultibandFilterbank` và `CausalPolyphaseDecimator2x` chỉ dùng phương trình sai phân hồi quy một chiều `sosfilt(..., zi=...)` phụ thuộc duy nhất vào các mẫu $x[\tau]$ với $\tau \le t$. Khi gây nhiễu tùy ý tại bất kỳ thời điểm tương lai $t' > t$, sai khác đầu ra tại mọi $\tau \le t$ luôn đạt chính xác **`max_abs_diff == 0,0`**.
- **Cấm `np.concatenate` xuyên khoảng trống:** `41/41` chỗ nối giữa 2 tệp EDF trên `chb01` đều có khoảng gián đoạn thực (từ vài giây tới vài giờ). Nếu nối liền mảng, bước nhảy biên độ đột ngột sẽ gây xung giả (step ringing) kéo dài hàng chục giây trong bộ lọc IIR và làm bộ đếm `Firing Power` cộng dồn sai hai thời điểm cách nhau nhiều giờ. Do đó mọi trạng thái (`zi`, bộ đếm pha decimation, ring buffer, `Firing Power`, `refractory`) **bắt buộc reset** khi $\Delta t > 0,050\text{ s}$.

---

### Bài 3. Tự tính tay Trường tiếp nhận (`Receptive Field`) của `CNN–TCN` (`128.097` tham số)

Đầu vào của `MultiScaleCNNTCNModel` là cửa sổ `10 s` ở `128 Hz` → `T = 1.280` mẫu thời gian, `5` băng tần × `22` kênh = `110` kênh đặc trưng (`[B, 110, 1280]`):

1. **Multi-Scale Stem (`k = 3, 7, 15`, `stride = 2`):** Giảm độ dài chuỗi `1.280 → 640`, độ rộng nhìn tối đa `RF = 15` mẫu (`0,12 s`), bước nhảy tích lũy `J = 2`.
2. **Stage-2 Conv (`k = 5`, `stride = 2`):** Giảm độ dài `640 → 320`, `RF = 15 + (5 - 1) × 2 = 23` mẫu, bước nhảy tích lũy `J = 4`.
3. **6 khối TCN giãn nở (`k = 5`, mỗi khối có 2 lớp `depthwise` liên tiếp với hệ số giãn $d \in \{1, 2, 4, 8, 16, 24\}$):**
   Mỗi khối mở rộng trường tiếp nhận thêm $\Delta RF = 2 \times (k - 1) \times d \times J = 2 \times 4 \times d \times 4 = 32 \cdot d$ mẫu đầu vào:
   - Tổng độ giãn 6 khối: $\sum d = 1 + 2 + 4 + 8 + 16 + 24 = 55$.
   - **Tổng trường tiếp nhận:** $RF_{\text{total}} = 23 + 32 \times 55 = 23 + 1.760 = \mathbf{1.783\text{ mẫu}}$.
   - Đổi ra giây tại `128 Hz`: $1.783 / 128 = \mathbf{13,9297\text{ s} \ge 10,0\text{ s}}$.

**Kết luận sư phạm:** Chỉ với `128.097` tham số (nhỏ hơn rất nhiều so với Transformer hay mạng ảnh), 6 khối tích chập giãn nở tách chiều đã phủ trọn `100%` chiều dài cửa sổ `10 s` mà không cần vòng lặp tuần tự như LSTM.

---

### Bài 4. Hiểu đúng `A1` Split, `Firing Power`, `FAR/h`, `TIW` và `Snyder p-value`

#### 4.1. Tại sao chia ngẫu nhiên (Random K-Fold) trên cửa sổ trượt là lỗi nghiêm trọng?
Hai cửa sổ liên tiếp `[0 s, 10 s]` và `[5 s, 15 s]` **trùng nhau tới `50%` mẫu điện não gốc**. Nếu xáo trộn ngẫu nhiên các cửa sổ rồi chia 80/20, nửa sau của cửa sổ train sẽ nằm nguyên trong cửa sổ test → mô hình học thuộc nhiễu nền từng giờ ghi, đẩy `Accuracy` / `ROC-AUC` giả lên `> 98%` nhưng vô dụng trên cơn mới. Vì vậy dự án khóa cứng giao thức **`A1` Leave-One-Event-Cluster-Out** với **4 tập rời nhau hoàn toàn theo tệp và cụm cơn** (`fit_train`, `inner_validation`, `calibration`, `outer_test`).

#### 4.2. Ví dụ tính tay `Firing Power` + `Hysteresis` + `Refractory`
Giả sử ngưỡng cửa sổ `APT` chọn trên `calibration` là $\tau_{\text{win}} = 0,45$, cửa sổ `Firing Power` dài `60 s` gồm `12` bước `5 s` (mẫu số cố định `12`):
- Nếu trong `60 s` gần nhất có `5` cửa sổ vượt `0,45` → `FP = 5/12 = 0,417 < 0,50` → **chưa báo động** (lọc nhiễu chớp nhoáng 1–2 cửa sổ).
- Bước tiếp theo có thêm 1 cửa sổ vượt ngưỡng → `FP = 6/12 = 0,50 >= 0,50` → **BẬT BÁO ĐỘNG** (ghi nhận 1 đợt alarm episode tại timestamp hiện tại).
- Báo động tiếp tục giữ trạng thái bật cho đến khi `FP` tụt xuống dưới ngưỡng trễ `fp_thr_off = 0,25` (`<= 2/12` cửa sổ vượt ngưỡng) → **TẮT BÁO ĐỘNG**.
- Kể từ lúc tắt báo động, hệ thống vào trạng thái **trơ (`refractory`) `900 s` (`15 phút`)**, không phát thêm đợt báo động trùng lặp cho cùng một dao động kéo dài.

#### 4.3. Cách đọc `FAR/h`, `TIW` và kiểm định ngẫu nhiên `Snyder (2008)`
- **`FAR/h` (False Alarm Rate per hour):** Số đợt báo động giả chia cho tổng giờ interictal. Ví dụ `B3 (seed = 42)` có `16` báo động giả trên `36,7014 giờ` interictal → `FAR/h = 16 / 36,7014 = 0,435951 / h` (trung bình ~`1` báo động giả mỗi `2,3 giờ`).
- **`TIW` (Time in Warning):** Tổng tỷ lệ thời gian interictal mà trạng thái cảnh báo đang bật (`4,05%` ở `B3 Path B`).
- **Kiểm định `Snyder (2008)` (`doi:10.1088/1741-2560/5/4/004`):** Đặt câu hỏi: *"Một máy tung đồng xu ngẫu nhiên có cùng `FAR/h` (hoặc cùng `TIW`) có xác suất bao nhiêu để ăn may đoán trúng từ `TP` cơn trở lên trong `7` cơn?"*
  - Với `ABL3 (seed = 42)`: `p_Poisson = 0,000136 << 0,05` → vượt xa ngẫu nhiên.
  - Với `B3 (seed = 42)`: `p_Poisson = 0,027923 < 0,05` và `p_TIW = 0,000138 < 0,05` → vượt ngưỡng ngẫu nhiên có ý nghĩa thống kê, dù vẫn cần cải thiện độ nhạy trên cỡ mẫu lớn hơn.

---

## PHẦN B. HƯỚNG DẪN ĐỌC HIỂU TỪNG CELL CỦA 3 COLAB NOTEBOOKS

> **Nhắc lại trạng thái:** Cả 3 notebook bên dưới được đánh dấu **`STATIC_CHECKED_NOT_EXECUTED`** (`execution_count: null`, `outputs: []`). Trước khi chạy, hãy chọn đúng loại Runtime trên Google Colab (`CPU` cho Notebook `01`; `GPU Tesla T4` cho Notebook `02` và `03`).

### 1. Notebook `01`: [colab/01_Data_Preprocessing.ipynb](../colab/01_Data_Preprocessing.ipynb) *(`22` cells, Runtime: CPU)*

Mục đích: Chuẩn bị toàn bộ dữ liệu gốc `chb01` và cache đa băng tần `128 Hz` **không tính Entropy** cho Branch A (`ABL3`) và/hoặc Branch B (`B3`), chạy được ngay cả khi Google Drive hoàn toàn trống.

- **Cell Cấu hình đầu trang (`Cell 00–01`):**
  - `PREPROCESS_BRANCH = "both"` (`"A"`, `"B"`, hoặc `"both"`): chọn nhánh cần tiền xử lý.
  - `FORCE_REBUILD = False`: nếu `False`, tự động tái sử dụng read-only cache chuẩn có sẵn trên Drive; nếu `True`, xây mới hoàn toàn vào thư mục tách biệt `personal_verification/cache_rebuild_<YYYYMMDD_HHMMSS>/`.
  - Các tham số cố định sẵn: `DRIVE_ROOT = "EEG_Research"`, `REPO_URL`, `REPO_BRANCH = "main"`, `REPO_COMMIT_SHA = None`, `N_WORKERS = 2`.
- **`Bước 1/9` — Kết nối Google Drive & Khởi tạo Thư mục Làm việc:** Gắn `/content/drive/MyDrive`, tự tạo `EEG_Research/` nếu Drive trống.
- **`Bước 2/9` — Tải Mã Nguồn GitHub & Ghim Đúng Nhánh/Commit (Trước Khi `import src.*`):** Dùng thuần thư viện chuẩn `git` **trước khi** chèn `sys.path` và **trước mọi câu lệnh `import src.*`** nhằm tránh lỗi cache import cũ trên Colab.
- **`Bước 3/9` — Cài đặt & Kiểm chứng Thư viện Khoa học Tín hiệu EEG:** Đảm bảo đúng phiên bản `mne==1.13.2`, `PyYAML>=6.0`, `numba`, `scipy`, `h5py`, `psutil`, `antropy==0.2.3`.
- **`Bước 4/9` — Kiểm kê Dữ liệu Gốc `chb01` `.edf` Hiện Có:** Kiểm tra cả `/content/drive/MyDrive/EEG_Research/raw/chb01` lẫn thư mục `EEG dataset/chb01` trong repo.
- **`Bước 5/9` — Tự động Tải Các Tệp `.edf` Còn Thiếu từ PhysioNet (`chbmit/1.0.0/chb01`):** Nếu chưa đủ `42` tệp `.edf` hợp lệ theo [data_manifests/chb01_records.json](../data_manifests/chb01_records.json), tải từng tệp còn thiếu từ `https://physionet.org/files/chbmit/1.0.0/chb01/` qua `urllib.request` có retry/backoff, ghi tạm `.part` rồi đổi tên nguyên tử, kiểm tra kích thước & SHA-256 và lưu bền vào `EEG_Research/raw/chb01/`.
- **`Bước 6/9` — Kiểm chứng Mã Băm Dữ Liệu, Ánh xạ 22 Kênh Bipolar, Trục Thời Gian & Split `A1`:** Khớp `42/42` SHA-256 với [data_manifests/chb01_checksums.sha256](../data_manifests/chb01_checksums.sha256) (`dataset_fingerprint == 97d2c2...61b957`), xác nhận mapping `22` kênh (khử lặp `T8-P8`), dựng timeline `145.988 s` / `41` khoảng trống / `7` cơn và xác thực [artifacts/phase01/chb01_split_manifest_A1.json](../artifacts/phase01/chb01_split_manifest_A1.json).
- **`Bước 7A/9` — Bảo vệ Cache Gốc của Carbon & Xác định Thư mục Cache Đích:** Không bao giờ ghi đè `EEG_Research/cache/`. Nếu `FORCE_REBUILD = False` và cache Carbon hợp lệ (`verify_shard_integrity(..., verify_sha256=True)`), dùng lại read-only; nếu Drive trống thì tạo tại `personal_verification/cache_default/`; nếu `FORCE_REBUILD = True` thì tạo tại `personal_verification/cache_rebuild_<YYYYMMDD_HHMMSS>/`.
- **`Bước 7B/9` — Thực thi Tiền xử lý Zero-Entropy cho `ABL3` (Nhánh A) & `B3` (Nhánh B):**
  - *Nhánh A (`ABL3`):* Xây Layer 1 (`shared_raw/chb01`), Layer 2 (`branch_a/A_offline_original_filter/chb01`), Layer 4 (`branch_a/model_ready/xds_128hz_bands_channels_time/chb01`) trên SSD `/content/cache_work` rồi đồng bộ từng shard lên Drive — **bỏ qua hoàn toàn Layer 3 Entropy**.
  - *Nhánh B (`B3`):* Gọi `build_branch_b_causal_caches` với `build_broadband_256hz=True, build_broadband_128hz=False, build_multiband_128hz=True, build_entropy=False`, tạo `branch_b/B_causal_sosfilt_256hz/chb01` và `branch_b/model_ready/xds_128hz_causal_bands_channels_time/chb01`, đồng thời cập nhật con trỏ `personal_verification/active_cache_info.json`.
- **`Bước 8/9` — Kiểm chứng Tính Bền Vững Trên Google Drive (Byte Size & SHA-256):** Kiểm tra mọi tệp `.npy` và `.meta.json` đã đồng bộ đầy đủ kích thước và mã băm SHA-256 trên Google Drive.
- **`Bước 9/9` — Kiểm Tra Sẵn Sàng Cuối Cùng cho Notebook `02_Train_Test_ABL3.ipynb` & `03_Train_Test_B3.ipynb`:** Xác nhận đủ `42/42` shard `COMPLETE` với tensor `X_multiband` dạng `[N_win, 5, 22, 1280]` (tổng `29.155` cửa sổ vật lý) và in bảng tóm tắt tiếng Việt.

---

### 2. Notebook `02`: [colab/02_Train_Test_ABL3.ipynb](../colab/02_Train_Test_ABL3.ipynb) *(`15` cells, Runtime: GPU `Tesla T4`)*

Mục đích: Chạy huấn luyện, tiếp tục sau ngắt kết nối hoặc kiểm chứng trọng số cho **Branch A (`ABL3`)** với cấu hình [configs/phase05_1_cnn_tcn_temporal_only_a1.yaml](../configs/phase05_1_cnn_tcn_temporal_only_a1.yaml). Toàn bộ kết quả ghi cô lập trong `EEG_Research/personal_verification/ABL3_seed42/<RUN_ID>/`.

- **`Bước 0` — Cấu hình chạy (Chỉ cần chỉnh tại ô bên dưới):**
  - `MODE`: chọn một trong 3 chế độ nghiêm ngặt:
    * `"RETRAIN_FROM_SCRATCH"`: tạo `<RUN_ID>` mới tinh (`run_<YYYYMMDD_HHMMSS>`), truyền `--no-resume`, huấn luyện lại `CNN–TCN` từ trọng số khởi tạo ngẫu nhiên theo `SEED`.
    * `"RESUME"`: tự tìm thư mục `run_*` gần nhất của chính bạn trong `personal_verification/ABL3_seed42/` (hoặc dùng `RUN_ID` chỉ định), truyền `--resume` để khôi phục epoch/fold đã đồng bộ lên Drive khi Colab bị ngắt.
    * `"VERIFY_WEIGHTS"`: đọc read-only **duy nhất** tệp trọng số `checkpoints/best_inner_val.pt` (+ `.sha256.json`) của Carbon tại `EEG_Research/experiments/branch_a/cnn_tcn/A1/abl3_temporal_only/seed_42/fold_<F>/checkpoints/`, xác thực `verify_checkpoint_integrity`, **không copy** `predictions/` hay `evaluation/` cũ, chạy suy luận (`scripts/run_inference.py`) và chấm điểm lâm sàng (`scripts/run_evaluation.py`) hoàn toàn mới.
  - `SEED = 42`, `FOLDS = [0, 1, 2, 3, 4]`, `RUN_ID = None`.
- **`Bước 1` — Kết nối Google Drive, Clone/Pin Repository & Kiểm tra GPU T4:** Khởi tạo môi trường sạch trước khi import `src.*`, kiểm tra CUDA & phiên bản thư viện.
- **`Bước 2` — Xác thực Cache Branch A (Zero-Entropy) & Stage song song lên SSD Colab:** Xử lý tường minh `entropy_layer_rel: null` (chỉ kiểm tra & copy `branch_a/model_ready/xds_128hz_bands_channels_time/chb01` lên `/content/cache_ssd`, tự ưu tiên `active_cache_info.json` nếu bạn vừa chạy `FORCE_REBUILD = True` ở Notebook `01`).
- **`Bước 3` — Kiểm chứng phân chia `A1` 5-Fold (Zero-Leakage) & Kiến trúc `CNN–TCN` (`128,097` tham số):** In bảng phân hoạch 4 vai trò rời nhau của 5 fold và gọi `build_model_from_config` để xác nhận chính xác **`128.097` tham số huấn luyện**.
- **`Bước 4` — Thực thi `MODE` với Log trực tiếp & Đồng bộ Google Drive mỗi Epoch:** Gọi `scripts/run_deterministic.py --seed <SEED> -- scripts/run_phase05_suite.py --mode locked-experiment ... --durable-sync-dir <DRIVE_RUN_DIR> --sync-every-n-epochs 1 --in-process` qua `subprocess.Popen` (`PYTHONUNBUFFERED=1`) để hiện trực tiếp tiến độ từng fold/epoch/loss/giây và sao lưu checkpoint lên Drive sau mỗi epoch.
- **`Bước 5` — Vẽ & Lưu biểu đồ Đường cong Học tập 5-Fold (`train_loss` vs `inner_val_loss`):** Đọc `training_summary.json` các fold đã huấn luyện, vẽ đồ thị hội tụ 5 fold và lưu hình ảnh vào thư mục `<DRIVE_RUN_DIR>`.
- **`Bước 6` — Tổng hợp Đánh giá Lâm sàng 5-Fold (7 cơn) & So sánh với Mốc Carbon (`ABL3`):** Gọi `validate_and_aggregate_fold_directories` trên cả 7 cơn động kinh (`APT`, `Strict LTT`, `Heuristic LTT`) và in bảng đối chiếu cạnh nhau với mốc khóa Carbon trong [artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json](../artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json) (`6/7 = 85,71%`, `14 FA`, `FAR/h = 0,381457`, `ROC-AUC = 0,842198`, `Trap PR-AUC = 0,254846`, `AP = 0,256338`, `Med WT = 277,0 s`).

---

### 3. Notebook `03`: [colab/03_Train_Test_B3.ipynb](../colab/03_Train_Test_B3.ipynb) *(`21` cells, Runtime: GPU `Tesla T4`)*

Mục đích: Huấn luyện/kiểm chứng **Branch B (`B3`)** bằng cấu hình [configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml](../configs/phase06_b3_cnn_tcn_temporal_only_5band_128hz_a1.yaml) (lưu cô lập trong `EEG_Research/personal_verification/B3_seed42/<RUN_ID>/`) và thực hiện **3 cell kiểm chứng khoa học độc quyền của nhánh nhân quả** — chạy độc lập 100% ngay cả khi chưa từng mở Notebook `02`.

- **`Bước 0` đến `Bước 6` (Tương xứng 1-đối-1 với Notebook `02`):** Dùng cùng 3 chế độ `MODE = "RETRAIN_FROM_SCRATCH" | "RESUME" | "VERIFY_WEIGHTS"` (kèm tùy chọn `REUSE_SAVED_STREAMING = True` mặc định để đọc lại kết quả streaming đã lưu mà không phải chạy lại 42 EDF), đọc cache nhân quả `branch_b/model_ready/xds_128hz_causal_bands_channels_time/chb01` (`CAUSAL_ZERO_LOOKAHEAD`, `entropy_layer_rel: null`), vẽ đường cong học tập 5-fold (`Bước 5`) và đối chiếu mốc khóa Carbon `B3` (`Bước 6`: `4/7 = 57,14%`, `16 FA`, `FAR/h = 0,435951`, `ROC-AUC = 0,844788`, `Trap PR-AUC = 0,250042`, `AP = 0,251189`, `Med WT = 704,0 s`).
- **`Cell B-1` — Chứng minh Nhân quả Zero-Lookahead (`max_abs_diff == 0.0`):**
  - Gọi `scripts/run_phase06_branch_b.py --action verify-perturbation` (hoặc tái sử dụng biên bản đã xác thực `.sha256.json` khi `REUSE_SAVED_STREAMING = True`; tự lấy 1 tệp `.edf` thật trong `EEG_Research/raw/chb01` nếu có, hoặc tín hiệu EEG tổng hợp `256 Hz` tất định).
  - Gây xung nhiễu lớn vào phần tương lai ($t' > t$) và in trực tiếp bảng sai khác phần quá khứ ($t' \le t$): Branch B đạt đúng **`max_abs_diff == 0,0`**, trong khi chuỗi lọc `bandpass + notch` của Branch A bị rò rỉ tương lai `~6,60 s` (`6,6016 s`, hàng trăm microvolt) vào vùng trước mốc cắt.
- **`Cell B-2` — Streaming Thời gian thực với Trọng số Đã Huấn Luyện & Đối chiếu 13 Checkpoint (`Path A` Cache vs `Path B` No-Oracle Streaming):**
  - Tự động ưu tiên đường dẫn JSON chính xác theo `RUN_ID`, loại trừ toàn bộ tệp sidecar `*.sha256.json`, xác thực mã băm SHA-256 + cấu trúc khóa JSON trước khi trích chỉ số và tái sử dụng ngay kết quả đã lưu trên máy ảo hoặc Google Drive khi `REUSE_SAVED_STREAMING = True`.
  - Khi cần chạy mới: gọi `--action benchmark-streaming --streaming-weight-mode trained_checkpoint --benchmark-baselines B3 --trained-suite-dir <ACTIVE_SUITE_DIR> --render-demo-png` để đo độ trễ `batch_size = 1`, sau đó gọi `--action compare-cache-vs-streaming --baseline-id B3 --trained-suite-dir <ACTIVE_SUITE_DIR>` để kiểm tra toàn bộ **13 chốt tương đương** rồi đối chiếu với [artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json).
- **`Cell B-3` — So sánh Khoa học Độc lập: Branch A (`ABL3`) vs Branch B (`B3`) & Bảng Dịch chuyển 3 Yếu tố DSP:**
  - Tự quét xem người dùng đã có `suite_summary.json` hoàn chỉnh trong `personal_verification/ABL3_seed{SEED}/*/` chưa; nếu có sẽ so sánh trực tiếp `[User ABL3]` vs `[User B3]`.
  - Nếu người dùng chưa chạy Notebook `02`, cell tự động nạp mốc tham chiếu `[Carbon Reference ABL3]` từ [artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json](../artifacts/phase06/p06_f_stage1_matched_ab_45folds_summary.json) để in trọn vẹn bảng tác động của 3 yếu tố DSP mà không bao giờ báo lỗi thiếu tệp.

---

## PHẦN C. 10 CÂU HỎI & TRẢ LỜI MẪU BẢO VỆ ĐỒ ÁN TRƯỚC GIẢNG VIÊN

**Câu 1: Tại sao đồ án tinh gọn chỉ giữ lại cặp `CNN–TCN` (`ABL3` vs `B3`) mà không trình bày cả 4 kiến trúc?**
> *Trả lời:* Trong nghiên cứu đầy đủ Phase 01–06.1 (đã lưu trữ vĩnh viễn tại tag `v1.0-full-research-phase01-06.1` / commit `396abd8`), nhóm đã thử nghiệm 4 kiến trúc (`CNN–BiLSTM`, `CNN–TCN`, `CNN–Transformer`, `EEG-ViT`). `CNN–TCN` Temporal-Only (`128.097` tham số) được chọn làm cặp đối chứng trọng tâm để bàn giao vì: (1) loại bỏ hoàn toàn nút cổ chai Entropy `SE/SPE/PE`, (2) có trường tiếp nhận giải tích `13,93 s >= 10 s` gọn nhẹ, (3) đạt độ trễ streaming thực rất thấp (`18,22 ms` trên T4, `30–36 ms` trên CPU) và (4) tạo phép so sánh 1-đối-1 sạch nhất giữa tiền xử lý offline (`ABL3`) và tiền xử lý nhân quả không look-ahead (`B3`) trên cùng 100% số tham số.

**Câu 2: Tại sao bỏ đặc trưng Entropy (`SE/SPE/PE`) vốn có trong `pipeline_3e_v17`?**
> *Trả lời:* Thực nghiệm đối chứng có ghép cặp 3-seed ở Phase 05.1 ([artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json](../artifacts/phase05_1/p05_1_paired_tcn_multiseed_summary.json)) cho thấy bỏ `66` đặc trưng Entropy giúp giảm tham số từ `136.001` xuống `128.097`, loại bỏ hoàn toàn chi phí tính `SE/SPE/PE` rất chậm trên CPU (`~361 ms/cửa sổ` với `antropy`), cắt `0` lượt đọc Layer-3 và trên `seed = 42` lẫn `seed = 123` còn tăng `+3` cơn bắt được (`TP`) so với bản ghép Entropy.

**Câu 3: Tại sao `B3` lại để `causal_padding = False` ở các lớp `Conv1d` bên trong `CNN–TCN`? Như vậy có bị rò rỉ tương lai không?**
> *Trả lời:* Không hề rò rỉ tương lai. Trong hệ thống streaming, mô hình chỉ được gọi tại thời điểm quyết định $t$ trên bộ đệm cửa sổ quá khứ $[t - 10\text{ s},\, t]$ đã thu nhận hoàn toàn trước hoặc tại $t$. Padding đối xứng nội bộ chỉ nhìn qua lại giữa các mẫu nằm trong $[t - 10\text{ s},\, t]$, không bao giờ đọc mẫu $t' > t$. Kiểm chứng nhiễu tương lai chứng nhận `max_abs_diff == 0,0`. Đồng thời, giữ `causal_padding = False` giúp `B3` trùng khớp 100% kiến trúc với `ABL3` để cô lập đúng tác động của 3 khâu lọc DSP nhân quả.

**Câu 4: Tại sao `ABL3` (`seed = 42`) bắt được `6/7` cơn (`85,71%`) còn `B3` (`seed = 42`) chỉ bắt được `4/7` (`57,14%`)? Phải chăng bộ lọc nhân quả làm hỏng hoàn toàn tín hiệu?**
> *Trả lời:* Không phải bộ lọc nhân quả làm hỏng biểu diễn tín hiệu, dựa trên 3 bằng chứng định lượng: (1) `Mean Fold ROC-AUC` của `B3` (`0,8448`) thậm chí còn cao hơn nhẹ `ABL3` (`0,8422`), `AP` gần như tương đương (`0,2512` vs `0,2563`); (2) khi kiểm tra **Zero-Shot** đem thẳng trọng số `ABL3` chấm lên dữ liệu nhân quả `B3` không retrain, kết quả đạt ngay `6/7` (`85,71%`, `AP = 0,3137`); (3) trên trung bình 3 seed (`42, 123, 2026`), `ABL3` dao động mạnh `[6, 5, 2]` (`61,90 ± 24,28%`) còn `B3` ổn định `[4, 4, 4]` (`57,14 ± 0,00%`), chênh lệch thực chất chỉ `4,76%`. Khoảng cách `6/7 → 4/7` ở `seed = 42` chủ yếu đến từ độ nhạy ngưỡng cắt `APT` trên cỡ mẫu nhỏ `7` cơn.

**Câu 5: Vì sao `PR-AUC` (~`0,25`) chưa đạt ngưỡng mục tiêu `0,50` trong tài liệu đặt bài?**
> *Trả lời:* Có hai nguyên nhân cơ bản: (1) bài toán dự đoán cơn trên dữ liệu liên tục có tỷ lệ lớp dương tự nhiên rất thấp (`8,26%` = `2.378 / 28.803` cửa sổ), nên mức ngẫu nhiên của `PR-AUC` chỉ là `0,0826` (`0,25` đã gấp hơn `3×` ngẫu nhiên); (2) hàm mất mát `SOPFocusedPairwiseRankHuberLoss` tối ưu cận trên lồi của `1 - ROC-AUC` (xếp hạng toàn cục) chứ không tối ưu trực tiếp đỉnh Precision ở vùng đầu bảng. Đồ án báo cáo trung thực trạng thái **`NOT_FULLY_ACHIEVED`** cho tiêu chí đồng thời `5/5`, không điều chỉnh hậu kiểm để "làm đẹp" số liệu.

**Câu 6: Tại sao phương pháp thống kê hiện đại `Strict LTT` lại cho kết quả `0/7` (`ABSTAINED`)?**
> *Trả lời:* Đây là giới hạn toán học chứ không phải lỗi lập trình. Với $\alpha = 0,03, \delta = 0,10$, bất đẳng thức $(1 - \alpha)^B \le \delta$ đòi hỏi tối thiểu $B_{\min} = 76$ block interictal độc lập trên tập `calibration` để có thể từ chối giả thuyết không ngay cả khi quan sát `0` lỗi. Trên từng fold của `chb01`, tập `calibration` chỉ chứa `~24–33` block `15 phút` và còn có tự tương quan chuỗi thời gian. Do đó `Strict LTT` từ chối phát chứng nhận là hành vi trung thực đúng lý thuyết Angelopoulos et al. (2025).

**Câu 7: Làm sao nhóm chắc chắn hoàn toàn không có rò rỉ dữ liệu (`data leakage`)?**
> *Trả lời:* Pipeline khóa chặt 4 lớp bảo vệ và có bộ kiểm thử tự động trong `tests/`: (1) chia theo **cụm sự kiện `A1`** với 4 vai trò rời nhau tuyệt đối theo tệp (`fit_train`, `inner_validation`, `calibration`, `outer_test`), tuyệt đối không chia ngẫu nhiên cửa sổ chồng lấn; (2) `TemperatureScaling` chỉ fit trên `inner_validation`, ngưỡng `APT` chỉ chọn trên `calibration`, `outer_test` khóa đơn lần; (3) Branch B đạt `max_abs_diff == 0,0` trước nhiễu tương lai; (4) `CausalStreamingEngine` chặn fail-closed mọi trường nhãn oracle (`NoOracleViolationError`) và đối chứng `Path A` vs `Path B` khớp bit-exact `0,0` tensor trên toàn bộ `28.887` cửa sổ.

**Câu 8: Tại sao ở Fold 3 của `B3`, `Path B` (Streaming không oracle) có `TIW = 4,05%` hơi khác `Path A` (Cache `4,58%`) dù tensor khớp `0,0`?**
> *Trả lời:* Sự khác biệt này nằm đúng ngay sau cơn **`chb01_evt_06`** trong tệp **`chb01_21.edf`** (`onset = 71.779 s`, `offset = 71.872 s`). Ở `Path A`, việc cắt bỏ hàng `ictal`/`postictal` tạo ra một khoảng trống nhân tạo `> 7,5 s` làm reset sớm thời gian trơ `900 s`, khiến báo động giả xuất hiện ngay lúc `72.027 s`. Ở `Path B` không dùng oracle, dòng dữ liệu đi liên tục nên trạng thái trơ `900 s` sau đợt cảnh báo đúng (`71.487 s`) tự nhiên kéo dài tới `72.737 s`. Cả hai đường đều giữ nguyên 100% `TP = 4/7`, `FA = 16`, `FAR/h = 0,435951` và toàn bộ `Warning Time`.

**Câu 9: Tại sao 3 Google Colab notebooks mới mang nhãn `STATIC_CHECKED_NOT_EXECUTED`?**
> *Trả lời:* Để bảo toàn nguyên tắc liêm chính thực nghiệm (zero-hallucination): toàn bộ kết quả định lượng khóa trong `artifacts/` đã được chạy thực trên Colab `Tesla T4` và kiểm chứng lại trên CPU ở Phase 05.1–06.1, sau đó 3 notebook tinh gọn `01`, `02`, `03` được tái cấu trúc gọn gàng cho việc bàn giao và kiểm tra tĩnh cấu trúc JSON + cú pháp Python `ast.parse` + đường dẫn CLI mà không mở thêm phiên Colab thừa. Do đó tài liệu ghi rõ trạng thái `STATIC_CHECKED_NOT_EXECUTED` thay vì nhận vơ đã chạy lại.

**Câu 10: Hướng phát triển tiếp theo để đưa nghiên cứu này tiến gần hơn tới ứng dụng thực tế là gì?**
> *Trả lời:* Bốn bước ưu tiên: (1) mở rộng đánh giá đa bệnh nhân (`chb02..chb24` trên `CHB-MIT` và các bộ EEG dài hạn nhiều ngày hơn để đủ $B \ge 76$ block cho `LTT`); (2) thay đánh giá chéo theo cụm `A1` bằng giao thức tiền cứu theo trình tự thời gian (train quá khứ → test tương lai) khi dữ liệu đủ số cơn; (3) nghiên cứu hàm mất mát tối ưu trực tiếp `AP / Top-K Precision` để thu hẹp khoảng cách `PR-AUC` hướng tới `0,50`; và (4) thử nghiệm hiệu chuẩn thích nghi theo chu kỳ thức–ngủ (circadian-aware calibration) chỉ dùng dữ liệu quá khứ.

---

## PHẦN D. TÀI LIỆU KHOA HỌC CỐT LÕI (ĐÃ KIỂM CHỨNG)

| Tài liệu | Vai trò trực tiếp trong dự án `ABL3` & `B3` | Mã định danh đã xác thực |
|---|---|---|
| **Goldberger et al. (2000)** — *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 101(23) | Nền tảng phân phối chuẩn hóa dữ liệu sinh lý mở PhysioNet (`CHB-MIT`) | `doi:10.1161/01.CIR.101.23.e215` |
| **Shoeb (2009)** — *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*, MIT PhD Thesis | Tài liệu gốc xây dựng bộ dữ liệu EEG bề mặt `CHB-MIT` (`256 Hz`, `chb01..chb24`) | MIT DSpace (`1721.1/54669`) |
| **Maiwald et al. (2004)** — *Comparison of three nonlinear seizure prediction methods by means of the seizure prediction characteristic*, Physica D 194(3–4) | Định nghĩa chuẩn mực `SPH`, `SOP`, `Sensitivity` sự kiện và `FAR/h` | `doi:10.1016/j.physd.2004.02.013` |
| **Snyder et al. (2008)** — *The statistics of a practical seizure warning system*, J. Neural Eng. 5(4) | Kiểm định thống kê vượt dự đoán ngẫu nhiên Poisson và `TIW` | `doi:10.1088/1741-2560/5/4/004` |
| **Teixeira et al. (2011)** — *EPILAB: A software package for studies on the prediction of epileptic seizures*, J. Neurosci. Methods 200(2) | Khái niệm **Firing Power** lọc nhiễu báo động bằng cửa sổ trượt tỷ lệ | `doi:10.1016/j.jneumeth.2011.07.003` |
| **Guo et al. (2017)** — *On Calibration of Modern Neural Networks*, ICML 2017 | Phương pháp hiệu chuẩn đơn điệu một tham số **Temperature Scaling** | `arXiv:1706.04599` |
| **Bai, Kolter & Koltun (2018)** — *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* | Kiến trúc nền tảng **Temporal Convolutional Network (TCN)** tích chập giãn nở có residual | `arXiv:1803.01271` |
| **Kuhlmann et al. (2018)** — *Seizure prediction — ready for a new era*, Nature Reviews Neurology 14(10) | Khuyến nghị chuẩn mực quốc tế chống rò rỉ dữ liệu, đánh giá dài hạn & tiền cứu | `doi:10.1038/s41582-018-0055-2` |
| **Ingolfsson et al. (2020)** — *EEG-TCNet: An Accurate Temporal Convolutional Network for Embedded Motor-Imagery Brain–Machine Interfaces*, IEEE SMC | Cảm hứng thiết kế **CNN–TCN** tách chiều siêu gọn nhẹ cho EEG nhúng | `doi:10.1109/SMC42975.2020.9283028` |
| **Angelopoulos et al. (2025)** — *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control*, JMLR 26(72) | Lý thuyết kiểm soát rủi ro hữu hạn mẫu **LTT** và điều kiện cỡ mẫu $B_{\min}$ | `arXiv:2110.01052` |
