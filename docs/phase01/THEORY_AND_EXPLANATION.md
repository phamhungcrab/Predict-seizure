# Giáo Trình Khoa Học & Giải Thích Kỹ Thuật — Dự Đoán Sớm Cơn Động Kinh Từ EEG (Phase 01 / Section 21)

> **Mục đích tài liệu:** Giải thích tận gốc bản chất toán học, xử lý tín hiệu số (`DSP`), sinh lý học thần kinh (`neurophysiology`) và kỹ thuật hệ thống đằng sau **10 quyết định kiến trúc cốt lõi** của dự án `E:\Predict-seizure` trên bộ `CHB-MIT / chb01` (42 file EDF, `40.5522 giờ`, 7 cơn động kinh). Tài liệu giúp người thực hiện hiểu sâu từng dòng code và từng con số để làm chủ nghiên cứu, tuyệt đối tránh "vibe coding" mù quáng.
>
> **Cấu trúc chuẩn 8 bước cho mọi chủ đề:** `1. WHAT` $\to$ `2. WHY` $\to$ `3. HOW` (trỏ đúng dòng code thật trong [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17) & [chb01-summary.txt](file:///e:/Predict-seizure/EEG%20dataset/chb01/chb01-summary.txt)) $\to$ `4. EXAMPLE` (ví dụ số học tự tính tay được) $\to$ `5. FIX` $\to$ `6. IMPACT` $\to$ `7. VALIDATION` $\to$ `8. REFERENCES` (trích dẫn đã kiểm chứng tại [RESEARCH_REFERENCES.md](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md) & [SAMPLING_RATE_RESEARCH.md](file:///e:/Predict-seizure/docs/phase01/SAMPLING_RATE_RESEARCH.md)).
>
> **Ranh giới nghiên cứu:** Toàn bộ nội dung phục vụ nghiên cứu y sinh hồi cứu (`retrospective biomedical research`), không phải thiết bị chẩn đoán hay cảnh báo lâm sàng được chứng nhận.

---

## Chủ đề 1: Vì sao `chb01_21.edf` thiếu lịch sử preictal (và thực trạng trên cả 7 cơn của `chb01`)

### 1. WHAT
Khi định nghĩa vùng tiền cơn (`preictal horizon`) dài `1800 s` (`30 phút`) trước thời điểm khởi phát cơn (`seizure onset`), file `chb01_21.edf` chỉ chứa **`327 s` (`5 phút 27 giây`)** tín hiệu trước khi cơn bùng phát. Do đó, nếu chỉ đọc và gán nhãn độc lập bên trong từng file EDF riêng lẻ, `chb01_21.edf` bị mất tới **`1473 s` (`81.8%`)** vùng preictal. Quan trọng hơn: kiểm tra toàn bộ [chb01-summary.txt](file:///e:/Predict-seizure/EEG%20dataset/chb01/chb01-summary.txt) cho thấy **5 trên 7 cơn** của `chb01` (`chb01_04`, `chb01_15`, `chb01_16`, `chb01_18`, `chb01_21`) đều có thời gian từ đầu file đến `onset` nhỏ hơn `1800 s` (`VERIFIED`).

### 2. WHY
Bộ dữ liệu `CHB-MIT` được thu thập liên tục tại Bệnh viện Nhi Boston rồi **cắt thành từng file EDF dài xấp xỉ 1 giờ (`3600 s`)** để dễ lưu trữ (`Shoeb 2009`; `Goldberger et al. 2000`). Cơn động kinh của bệnh nhân xảy ra theo đồng hồ sinh học tự nhiên, **không hề biết ranh giới cắt file 1 giờ** của máy ghi! Khi một cơn khởi phát ở đầu một file EDF mới (ví dụ giây thứ `327` của `chb01_21.edf`), phần lớn quá trình chuyển pha sinh lý tiền cơn (`preictal state`) thực sự đã diễn ra ở **phần đuôi của file EDF liền trước** (`chb01_20.edf`).

### 3. HOW
- Trong [chb01-summary.txt](file:///e:/Predict-seizure/EEG%20dataset/chb01/chb01-summary.txt#L135-L145):
  - `chb01_20.edf`: `06:45:20` $\to$ `07:29:43` (độ dài chỉ `2663 s`, ngắn hơn chuẩn 3600 s, `0` cơn).
  - Khoảng trống không có bản ghi (`recording gap`): `07:29:43` $\to$ `07:33:46` = **`243 s`** (`4 phút 03 giây`).
  - `chb01_21.edf`: `07:33:46` $\to$ `08:33:46` (`3600 s`), cơn khởi phát tại `327 s` $\to$ giờ đồng hồ thực (`wall-clock`) là `07:39:13`, kết thúc tại `420 s`.
- Trong [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L486-L508), vòng lặp `for edf_path in edf_files:` chỉ truyền `file_seizures = seizure_map.get(fname, [])` vào `label_windows(st, file_seizures, cfg)` ([pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L249-L276)) bằng mốc thời gian cục bộ tính từ `0 s` của riêng từng file!
- Hậu quả kép (`LK-04`):
  1. `chb01_21.edf` chỉ sinh ra cửa sổ preictal trong đoạn `[0, 327 s]`.
  2. File `chb01_20.edf` có `file_seizures = []`, nên **toàn bộ `1230 s` đuôi preictal thực sự nằm trong `chb01_20.edf` bị gán nhầm thành `y = 0.0` (interictal thuần)**! Tình trạng tương tự xảy ra với phần đuôi của `chb01_03` (`325 s`), `chb01_14` (`61 s`), `chb01_15` (`778 s`), và `chb01_17` (`73 s`) (`DERIVED`).

### 4. EXAMPLE
Tính tay chính xác vùng preictal `1800 s` của cơn trong `chb01_21.edf` (`onset` lúc `07:39:13`):
- Mốc bắt đầu vùng preictal theo giờ đồng hồ thực: `07:39:13 - 30 phút = 07:09:13`.
- Phân rã `1800 s` trên trục thời gian bệnh nhân (`VERIFIED`):
  - Đoạn trong `chb01_21.edf` (`07:33:46` $\to$ `07:39:13`): **`327 s`** $\implies$ chỉ có $\lfloor (327 - 10)/5 \rfloor + 1 = \mathbf{64}$ cửa sổ (10 s / bước 5 s), trong đó số cửa sổ có `TTS >= SPH (60 s)` chỉ còn từ `t = 0` đến `t = 255 s` (`52` cửa sổ!).
  - Đoạn khoảng trống ghi (`07:29:43` $\to$ `07:33:46`): **`243 s`** (mất tín hiệu hoàn toàn, không tồn tại mẫu EEG).
  - Đoạn tràn sang đuôi `chb01_20.edf` (`07:09:13` $\to$ `07:29:43`): $1800 - 327 - 243 = \mathbf{1230\text{ s}}$ (ứng với `[1433 s, 2663 s]` trong `chb01_20.edf`, tức **~245 cửa sổ preictal** bị `pipeline_3e_v17` gán nhầm nhãn `y = 0`!).
- Tổng cộng: `1230 s + 243 s + 327 s = 1800 s`.
- Tương tự cho `chb01_16.edf` (`onset = 1015 s`, gap trước đó `7 s`): `1015 s` trong file 16 + `7 s` gap + **`778 s`** tràn sang đuôi `chb01_15.edf`!

### 5. FIX
1. Xây dựng **Patient-Level Wall-Clock Timeline** từ `File Start Time` / `File End Time` (xử lý rollover qua nửa đêm `24:xx:xx` $\to$ `00:xx:xx` như `chb01_13 -> chb01_14` và `chb01_37 -> chb01_38`).
2. Tính `TTS` (Time-To-Seizure) theo **thời gian tuyệt đối trên timeline toàn bệnh nhân** thay vì chỉ trong phạm vi 1 file, giúp gắn đúng nhãn preictal (hoặc vùng đệm loại trừ rõ ràng theo hợp đồng dữ liệu) cho phần đuôi `chb01_20` (`1230 s`), `chb01_15` (`778 s`), `chb01_03` (`325 s`), `chb01_17` (`73 s`), `chb01_14` (`61 s`).
3. Không bao giờ lấy `1800 s` trừ đi `327 s` rồi bịa ra tín hiệu bù vào khoảng trống `243 s`; ghi rõ `observed_preictal_s = 1557 s` (`1230 + 327`) và `unobserved_gap_s = 243 s` trong Event Catalog.

### 6. IMPACT
- Khắc phục hoàn toàn lỗi **nhiễu nhãn (label corruption)** khiến hàng trăm cửa sổ preictal thật (đặc biệt `245` cửa sổ ở đuôi `chb01_20` và `~154` cửa sổ ở đuôi `chb01_15`) bị dạy cho mạng nơ-ron là `y = 0` (interictal), làm mô hình mâu thuẫn gradient và kéo tụt `AUC-PR` (`0.272`) lẫn Sensitivity trên các cơn liền kề (`chb01_15`, `chb01_18`).
- Ngăn việc `chb01_20` (chứa `1230 s` preictal của cơn 6) bị xếp vào tập `train` khi `chb01_21` đang ở tập `test` (`LK-04`).

### 7. VALIDATION
- Kiểm định tự động (`scripts/inspect_events.py`, `tests/test_timeline.py` & `tests/test_label_boundaries.py`): xác minh `in_curr + gap + in_prev == pre_ictal_s` cho cả 7 sự kiện trên các mốc `SOP ∈ {600, 900, 1200, 1800, 2400, 3000}`; khẳng định không có cửa sổ nào nằm trong `[onset_abs - 1800, onset_abs]` bị gán nhãn `y = 0`.

### 8. REFERENCES
- `Goldberger et al. (2000)`, *Circulation* (`10.1161/01.CIR.101.23.e215`); `Shoeb (2009)`, MIT PhD Thesis (`hdl.handle.net/1721.1/54669`); `CHB-MIT v1.0.0` (`10.13026/C2K01R`).
- `Mohammad & Saeed (2025)`, *MethodsX* (`10.1016/j.mex.2025.103574`, `PMC12423417`, `JATS:sec0007` — cảnh báo về tính liên tục thời gian giữa các file EDF trong cùng phiên ghi).
- `Kuang et al. (2026)`, *Brain Sciences* (`10.3390/brainsci16111155`, `PMC13801241`, `JATS:sec2dot2`).

---

## Chủ đề 2: Vì sao KHÔNG được `np.concatenate` tín hiệu qua khoảng trống `243 s`

### 1. WHAT
Để giải quyết vấn đề file `chb01_21` thiếu lịch sử, một phản xạ lập trình rất nguy hiểm là ghép thẳng mảng tín hiệu `np.concatenate([data_20, data_21], axis=1)` thành một mảng liên tục rồi mới lọc băng tần (`bandpass`/`notch`) và cắt cửa sổ trượt `10 s`. Cách làm này **sai hoàn toàn về mặt vật lý tín hiệu số (`DSP`) lẫn toán học gán nhãn thời gian**.

### 2. WHY
Có **4 lý do vật lý–toán học không thể thương lượng**:
1. **Nhảy bậc biên độ & dao động giả (Step Discontinuity & Filter Ringing / Gibbs Artifact):** Tại ranh giới nối `chb01_20` (`07:29:43`) và `chb01_21` (`07:33:46`), điện thế EEG nhảy vọt đột ngột (bệnh nhân vừa cử động, thay trạng thái ngủ/thức, hoặc ngắt bộ khuếch đại suốt 4 phút). Một bộ lọc thông dải `0.5–70 Hz` hoặc `Butterworth SOS` khi gặp xung bậc thang (`step function`) sẽ phát sinh **dao động giả kéo dài nhiều giây** ở cả hai phía (nếu dùng `filtfilt`) hoặc phía sau (nếu dùng `sosfilt`), biến đoạn tín hiệu ngay đầu `chb01_21` thành rác năng lượng tần số cao (giả dạng Gamma/spike!).
2. **Cửa sổ lai tạp phi vật lý (Frankenstein Windows):** Một cửa sổ `10 s` cắt ngang mối nối sẽ chứa `5 s` của `07:29:38–07:29:43` dán liền với `5 s` của `07:33:46–07:33:51` — tạo ra bước nhảy `243 s` nằm ngay giữa cửa sổ 10 giây, phá hỏng hoàn toàn Sample Entropy (`SE`), Spectral Entropy (`SPE`), Permutation Entropy (`PE`) và đặc trưng `Conv1D`/`BiLSTM`.
3. **Sai lệch trục thời gian (`TTS` bị nén giả `243 s`):** Nếu ghép mảng rồi lấy `idx / 256` làm thời gian, toàn bộ file `chb01_20` bị kéo gần cơn động kinh thêm `243 s`, làm sai lệch nhãn đếm ngược `urgency` và đánh giá `Warning Time` sai hẳn 4 phút!
4. **Hỏng trạng thái bộ lọc hậu xử lý (`Firing Power` & `Refractory`):** Bộ đếm `DualThresholdVoter` sẽ cộng gộp số phiếu của `07:29:43` vào cửa sổ trượt 60 giây của `07:33:46` như thể 4 phút trống không hề tồn tại.

### 3. HOW
- Trong [chb01-summary.txt](file:///e:/Predict-seizure/EEG%20dataset/chb01/chb01-summary.txt), ngoài khoảng trống `243 s` giữa `chb01_20` và `chb01_21`, còn có các khoảng trống lớn khác: `47 s` (`chb01_27 -> chb01_29`), **`10,197 s` (`~2.83 giờ`)** (`chb01_34 -> chb01_36`), **`7,222 s` (`~2.01 giờ`)** (`chb01_43 -> chb01_46`), và các khoảng trống `3–16 s` giữa hầu hết các cặp file liền kề (`DERIVED`).
- Ngay cả trong [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L764-L819), `DualThresholdVoter._segment_ids()` đã thiết kế cơ chế phát hiện khoảng trống `(t[i] - t[i - 1]) > self.step_s * 1.5` (`7.5 s`) để reset `state = 0` và `suppress_until = -1`. Nếu dùng `np.concatenate` trên mảng thô mà không giữ khoảng trống wall-clock thực, ngay cả cơ chế reset này cũng bị đánh lừa!

### 4. EXAMPLE
Giả sử tại giây cuối của `chb01_20.edf` (`07:29:43`), kênh `FP1-F7` đang ở biên độ `-35 µV` và giây đầu của `chb01_21.edf` (`07:33:46`) đang ở `+45 µV` (bước nhảy $\Delta V = 80\,\mu\text{V}$ trong `1/256 s = 3.9 ms`):
- Phổ Fourier của xung bậc thang có biên độ suy giảm chậm theo $1/f$, bơm năng lượng giả trực tiếp vào cả dải $\beta$ (`13–30 Hz`) lẫn $\gamma$ (`30–70 Hz`).
- Với cửa sổ `10 s` cắt ngang ranh giới: `5 s` đầu thuộc `TTS = 575 s` (`07:29:38`), `5 s` sau thuộc `TTS = 327 s` (`07:33:46`) — cửa sổ này vừa **không có một giá trị `TTS` hợp lệ nào**, vừa mang bước nhảy `80 µV` ở đúng giữa cửa sổ khiến `Conv1D` kích hoạt báo động giả ngay lập tức!

### 5. FIX
**Nguyên tắc vàng (Per-Segment Filtering + Global Wall-Clock Indexing):**
1. **Lọc độc lập từng phân đoạn liên tục (per-EDF / per-contiguous-segment):** Không bao giờ `np.concatenate` tín hiệu qua bất kỳ ranh giới file hay gap nào (`> 1/fs`).
2. **Không cho phép bất kỳ cửa sổ nào vắt ngang ranh giới EDF hay gap:** Cắt cửa sổ riêng trong từng file (`chb01_20` riêng, `chb01_21` riêng).
3. **Gắn nhãn theo `wall-clock timestamp` toàn cục:** Mỗi cửa sổ trong `chb01_20` và `chb01_21` đều mang cặp tọa độ `(file_id, local_start_s, abs_start_s, abs_end_s)`, từ đó tính `TTS = seizure_onset_abs - abs_end_s` chính xác tuyệt đối mà không cần ghép mảng!
4. **Reset mọi trạng thái streaming** (`sosfilt` filter `zi`, `Firing Power` / `EWMA`, `Refractory`) tại mọi ranh giới file hoặc khoảng trống thời gian `> 1.5 × step_s`.

### 6. IMPACT
- Loại bỏ 100% nhiễu ringing giả và cửa sổ lai tạp ở đầu `chb01_21` (và mọi biên file khác).
- Đảm bảo tính nhất quán tuyệt đối giữa dữ liệu huấn luyện (Branch A) và luồng thực tế khi máy ghi bị mất kết nối rồi nối lại (Branch B).

### 7. VALIDATION
- Unit test trên dữ liệu tổng hợp & manifest thực: khẳng định `window.abs_end_s <= file.abs_end_s` và `window.abs_start_s >= file.abs_start_s` cho 100% cửa sổ (0 cửa sổ vắt qua ranh giới file); kiểm tra `DualThresholdVoter` reset `fp` và `suppress_until` đúng tại khoảng trống `243 s`.

### 8. REFERENCES
- `Kuang et al. (2026)`, *Brain Sciences* (`10.3390/brainsci16111155`, `PMC13801241`, `JATS:sec2dot2` — trích dẫn nguyên văn: *"Different EDF recordings were not concatenated during filtering, and no window was allowed to span an EDF boundary or recording discontinuity"*).
- `Mohammad & Saeed (2025)`, *MethodsX* (`10.1016/j.mex.2025.103574`, `PMC12423417`, `JATS:sec0007`).

---

## Chủ đề 3: Vì sao Canonical Channel Mapping & khử trùng lặp kênh là sống còn

### 1. WHAT
Trong file EDF chuẩn của `chb01`, header khai báo **`23` kênh** (`Channel 1` đến `Channel 23`), nhưng nhãn **`T8-P8` xuất hiện HAI LẦN** (ở `Channel 15` và `Channel 23`, [chb01-summary.txt](file:///e:/Predict-seizure/EEG%20dataset/chb01/chb01-summary.txt#L20-L28)). Bên cạnh đó, `Channel 3` là `T7-P7` còn `Channel 19` là `P7-T7` (cặp đạo trình đảo cực cùng hai điện cực!). Hơn nữa, trên các bệnh nhân khác của `CHB-MIT` (ví dụ `chb12`, `chb13`, `chb18`), thứ tự kênh thay đổi giữa các file hoặc xen thêm các kênh rỗng (`-`, `.`), kênh `ECG`, `VNS`. **Canonical Channel Mapping** là cơ chế ánh xạ mọi file EDF về một **danh sách kênh chuẩn, có thứ tự cố định, đã kiểm chứng trùng lặp và loại bỏ kênh phi EEG**.

### 2. WHY
1. **Bảo toàn ngữ nghĩa không gian cho mạng nơ-ron:** Các lớp `Conv1D` (ghép `5 bands × C channels = 110` chiều trong `pipeline_3e_v17` dòng 549), `GCN`, `ViT` và `Entropy MLP` (`3 × C = 66` chiều) gán trọng số riêng cho từng chỉ số cột `c`. Nếu file A đặt `FP1-F7` ở cột 0 còn file B dịch chuyển cột 0 sang kênh khác (hoặc rơi mất 1 kênh), toàn bộ ma trận trọng số sẽ nhân nhầm vùng vỏ não thái dương sang vùng trán!
2. **Đa cộng tuyến & trọng số thiên lệch vì kênh trùng (`T8-P8`):** Khi `MNE` đọc 2 kênh cùng tên `T8-P8`, `MNE` tự đổi tên thành `T8-P8-0` và `T8-P8-1`. Nếu giữ cả hai, vùng thái dương–đỉnh phải (`T8-P8`) bị tính gấp đôi vào tổng năng lượng (`compute_broadband_energy`), vào vector Entropy (`SE/SPE/PE`) và vào chuẩn hóa, làm méo phân bố không gian. Ngược lại, nếu xóa mù bằng regex mà không kiểm tra xem hai kênh có thực sự giống hệt nhau về số liệu hay không, ta có nguy cơ xóa nhầm một đạo trình khác biệt nếu một bệnh nhân khác đặt tên hậu tố `-0/-1` cho hai điện cực khác nhau!
3. **Cặp đảo cực `T7-P7` (Ch 3) và `P7-T7` (Ch 19):** Về mặt vật lý điện thế, $V_{\text{P7-T7}}(t) = -(V_{\text{T7-P7}}(t))$ (tương quan xấp xỉ `-1.0` nếu không có sai số lượng tử hóa riêng). Tuy nhiên, `P7-T7` là một phần của chuỗi ngang thái dương chuẩn trong CHB-MIT (22 kênh sau khi bỏ `T8-P8-1`); cần ghi chép tường minh trong hợp đồng kênh để hiểu rõ hạng hiệu dụng (`effective rank`) của ma trận tín hiệu!

### 3. HOW
- Trong [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L217-L226):
  ```python
  for ch in raw.ch_names:
      base = re.sub(r"-\d+$", "", ch)
      if base in seen:
          to_drop.append(ch)
      else:
          seen[base] = ch
  ```
- Đoạn code trên:
  1. Chỉ xóa `T8-P8-1` dựa trên regex tên kênh (`23 -> 22` kênh) **nhưng không hề sắp xếp lại kênh về một `CANONICAL_CHANNELS` cố định** (phụ thuộc thứ tự ngẫu nhiên trong từng EDF!).
  2. Không kiểm tra `raw.ch_names` của file sau có khớp file tham chiếu `ref_res` (dòng 459–464) hay không — nếu một file khác bệnh nhân có 24 kênh hoặc khác thứ tự, `hf["X"][written:nt] = Xm` ở dòng 525 sẽ crash hoặc ghi sai thứ tự kênh một cách im lặng!
  3. Không lọc bỏ kênh dummy (`-`) hoặc kênh phi-EEG (`ECG`, `VNS`) khi mở rộng sang bệnh nhân khác trong CHB-MIT.

### 4. EXAMPLE
Xét 22 kênh chuẩn sau khi khử trùng lặp `T8-P8-1` trên `chb01`:
- Nếu file `chb01_01.edf` có 23 kênh gồm `T8-P8-0` (Ch 15) và `T8-P8-1` (Ch 23):
  - Trước khi khử trùng lặp: tensor đầu vào `X` có `23` kênh $\implies$ `feat_size = 5 × 23 = 115`, `entropy_size = 3 × 23 = 69`.
  - Sau khi khử trùng lặp chuẩn hóa: `22` kênh $\implies$ `feat_size = 5 × 22 = 110`, `entropy_size = 3 × 22 = 66` $\implies$ tổng tham số `CNN-BiLSTM` là đúng **`71,937`** (`DERIVED`).
- Nếu mở rộng sang `chb12` nơi 1 file đổi montage làm mất kênh `FT9-FT10` và chèn thêm kênh `-` (dummy): `v17` không có canonical mapping sẽ ghép kênh rác `-` vào vị trí của `FT9-FT10` làm sụp đổ phân loại!

### 5. FIX
1. Định nghĩa tường minh `CANONICAL_CHBMIT_BIPOLAR_22` (22 đạo trình chuẩn theo thứ tự cố định) trong **Shared Data Contract** và lưu `channel_names` + `dropped_channels` + kiểm chứng định lượng (so sánh `max_abs_diff` / hệ số tương quan giữa `T8-P8-0` và `T8-P8-1` trên dữ liệu EDF thật) vào `dataset_manifest`.
2. Loại bỏ rõ ràng kênh phi-EEG (`-`, `.`, `ECG`, `VNS`, `PHOTIC`), kiểm tra tập kênh bắt buộc có mặt ở mọi file trước khi đưa vào pipeline, và dùng `raw.pick(canonical_channels)` để khóa cứng thứ tự cột `0..21`.
3. Xác minh tường minh đơn vị vật lý (`MNE` trả về Volts $\to$ nhân `1e6` sang $\mu\text{V}$).

### 6. IMPACT
- Đảm bảo **100% nhất quán không gian** trên tất cả 42 file của `chb01` và giúp lõi kiến trúc tổng quát hóa sang toàn bộ 24 bệnh nhân CHB-MIT (và các bộ dữ liệu khác như Siena/EPILEPSIAE) mà không lỗi dịch kênh âm thầm.
- Giảm `4.3%` kích thước bộ nhớ và loại bỏ thiên lệch trọng số gấp đôi ở cặp điện cực `T8-P8`.

### 7. VALIDATION
- Chạy kiểm thử tự động trên 42 file EDF thực: khẳng định mọi file sau ánh xạ đều trả về đúng cùng một danh sách `22` kênh theo cùng thứ tự, zero kênh trùng, zero kênh rỗng, và ghi lại độ lệch định lượng giữa `T8-P8-0` và `T8-P8-1`.

### 8. REFERENCES
- `Andrade, Teixeira & Pinto (2024)`, *Frontiers in Neuroscience* (`10.3389/fnins.2024.1417748`, `PMC11284155`, `JATS:sec5` — loại các ca có biến đổi điện cực nhiều lần `chb12, chb13, chb18`).
- `Kuang et al. (2026)`, *Brain Sciences* (`10.3390/brainsci16111155`, `PMC13801241`, `JATS:sec2dot2` & `sec2dot5` — chuẩn hóa 21 đạo trình lưỡng cực 10–20 cố định).
- `MNE-Python Official Docs`: `mne.io.read_raw_edf` (`https://mne.tools/stable/generated/mne.io.read_raw_edf.html`).

---

## Chủ đề 4: Vì sao cửa sổ chồng lấn `10 s / 5 s` gây rò rỉ dữ liệu (`temporal leakage`) dưới random split

### 1. WHAT
`pipeline_3e_v17` cắt tín hiệu thành cửa sổ `window_s = 10 s` với bước trượt `step_s = 5 s` (**chồng lấn 50%**, [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L88-L89)). Nếu chia tập huấn luyện/kiểm định ngẫu nhiên ở cấp cửa sổ (`train_test_split` / `KFold` ngẫu nhiên), hai cửa sổ liền kề $W_i = [t, t+10]$ và $W_{i+1} = [t+5, t+15]$ chia sẻ tới **`50%` mẫu điện áp giống hệt nhau** và thậm chí hai cửa sổ cách nhau `30–60 s` vẫn có cùng nền điện não (nhịp ngủ, trạng thái cơ, nhiễu điện cực). Mô hình sẽ đạt **`AUC-ROC > 0.90` ảo** chỉ bằng cách "ghi nhớ dấu vân tay đoạn ghi" thay vì học được tín hiệu tiền cơn thực sự!

### 2. WHY
Có **hai cơ chế toán học** gây ảo giác hiệu năng:
1. **Chia sẻ trực tiếp 50% dữ liệu vật lý (Direct Signal Overlap):** Với `sfreq = 256 Hz`, cửa sổ $W_i$ (`2560` mẫu) và $W_{i+1}$ (`2560` mẫu) có chung chính xác **`1280` mẫu thời gian** giống nhau từng chữ số thập phân. Khi $W_i \in \text{Train}$ và $W_{i+1} \in \text{Test}$, bài toán không còn là dự đoán cơn tương lai mà biến thành bài toán **tìm hàng xóm gần nhất (nearest-neighbor memorization)**!
2. **Tự tương quan chuỗi thời gian (`Temporal Autocorrelation`) & suy giảm kích thước mẫu hiệu dụng ($n_{\text{eff}} \ll n$):** Ngay cả khi cửa sổ không chồng lấn trực tiếp, điện não đồ là chuỗi không dừng có độ tương quan rất cao theo thời gian (vì trạng thái thức/ngủ NREM/REM, độ trở kháng điện cực, và nhiễu cơ thay đổi theo thang nhiều phút). Với mô hình tự hồi quy bậc 1 AR(1) hệ số $\phi$, phương sai ước lượng phình to theo hệ số $(1+\phi)/(1-\phi)$, làm kích thước mẫu độc lập hiệu dụng giảm mạnh:
   $$n_{\text{eff}} = \frac{n}{1 + 2\sum_{k=1}^{K} \rho_k} \approx n \cdot \frac{1 - \phi}{1 + \phi}$$
   Ngoài ra, nghiên cứu được tổng hợp bởi `Cheng & Goldenholz (2025)` chứng minh rằng khi chia ngẫu nhiên trên scalp EEG, các mô hình thậm chí có thể "dự đoán" chính xác **các mốc thời gian ngẫu nhiên KHÔNG có cơn động kinh** chỉ vì chúng nhận diện được sự gần kề thời gian của nền nhiễu EEG!

### 3. HOW
- Trong tài liệu lịch sử DOCX (`EEG_seizure_prediction_tai_lieu_trao_đổi.docx`, Mục 3 dòng 51 & Mục 6 dòng 140), chính nhóm phát triển đã ghi nhận thực tế này:
  - Khi chia ngẫu nhiên `train/test` cấp cửa sổ: mô hình đạt **`AUC-ROC > 0.90`, Sensitivity `100%`** — nhưng đó là **data leakage**!
  - Trước bản `v17`, ngay cả tập `inner_val` cũng từng bị tách ngẫu nhiên ở cấp cửa sổ khiến `EarlyStopping` lạc quan giả tạo; sang `v17` (dòng 1072–1120) đã sửa bằng `group_split_train_val` theo `file_id`.
- **Tuy nhiên**, trong [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L954-L973), lỗi tự tương quan `LK-06` **vẫn còn tồn tại ngay trong `select_threshold_ltt()`**: hàm này truyền trực tiếp `n = len(inter_scores)` (số cửa sổ chồng lấn 50% thô!) vào bất đẳng thức Hoeffding–Bentkus (`hb_pvalue`, dòng 939), vốn đòi hỏi các mẫu hiệu chuẩn phải độc lập đồng phân phối (`i.i.d.`).

### 4. EXAMPLE
Xét `1 giờ` EEG liên tục (`3600 s`) được cắt cửa sổ `10 s`, bước `5 s`:
- Số cửa sổ thô: $n = (3600 - 10)/5 + 1 = \mathbf{719}$ (xấp xỉ `720` cửa sổ/giờ).
- **Nếu chia ngẫu nhiên 80/20:** Xác suất để một cửa sổ Test $W_i$ có ít nhất 1 trong 2 hàng xóm chồng lấn 50% ($W_{i-1}$ hoặc $W_{i+1}$) rơi vào tập Train là $1 - (0.2)^2 = \mathbf{96.0\%}$! Nghĩa là **96% tập Test bị rò rỉ trực tiếp 50% mẫu tín hiệu sang tập Train!**
- **Ảnh hưởng tự tương quan lên `Learn-Then-Test` (`DERIVED` bằng Python):** Với $n_{\text{raw}} = 720$ cửa sổ trong 1 giờ:
  - Chỉ riêng chồng lấn 50% ($\phi = 0.5$): hệ số phình phương sai $= 3.0\times \implies n_{\text{eff}} = \mathbf{240}$.
  - Tự tương quan thực tế của điểm số EEG ($\phi = 0.8$): hệ số $= 9.0\times \implies n_{\text{eff}} = \mathbf{80}$.
  - Khi nền ngủ ổn định ($\phi = 0.9$): hệ số $= 19.0\times \implies n_{\text{eff}} = \mathbf{37.9}$ (nhỏ hơn `19` lần so với `n` mà `pipeline_3e_v17` đưa vào `hb_pvalue`!).

### 5. FIX
1. **Cấm tuyệt đối** mọi kiểu chia ngẫu nhiên (`train_test_split`, `KFold`, `StratifiedKFold`) ở cấp cửa sổ trên dữ liệu EEG liên tục.
2. Áp dụng **Event-Group Splitting** (Chủ đề 5) kèm kiểm tra khoảng trống bảo vệ (`embargo / purge buffer`) giữa các phân vùng.
3. Đối với `Learn-Then-Test` / hiệu chuẩn xác suất (`calib`): áp dụng **block decimation** (lấy mẫu cách block không chồng lấn) hoặc ước lượng kích thước mẫu hiệu dụng $n_{\text{eff}}$ trước khi tính p-value Hoeffding–Bentkus (`LK-06`).

### 6. IMPACT
- Loại bỏ hoàn toàn ảo giác `AUC > 0.90` giả tạo; cho kết quả thực chất (`AUC-ROC ~0.71–0.85` phù hợp với meta-analysis toàn cầu `AUC = 0.71` của `Carmo et al. 2024` và các báo cáo alarm-based nghiêm ngặt của `Andrade et al. 2024`).
- Giúp `EarlyStopping` và bộ chọn ngưỡng `calib` chọn được mô hình thực sự tổng quát hóa sang cơn chưa thấy.

### 7. VALIDATION
- Chạy `tests/test_split_integrity.py`: kiểm tra 0 cặp cửa sổ `(w_train, w_eval)` nào giao nhau theo khoảng thời gian `[abs_start_s, abs_end_s]` hoặc thuộc cùng một cụm sự kiện cơn (`event_group_id`), trên tất cả 4 phân vùng `train_fit / val / calib / test`.

### 8. REFERENCES
- `Cheng & Goldenholz (2025)`, *Current Opinion in Neurology* (`10.1097/WCO.0000000000001344`, `PMC11882366`, `PMC:HTML "Seizure forecasting in scalp EEG"` — cảnh báo rò rỉ temporal proximity trên scalp EEG).
- `Andrade, Teixeira & Pinto (2024)`, *Frontiers in Neuroscience* (`10.3389/fnins.2024.1417748`, `PMC11284155`, `JATS:T1/T2` — bằng chứng sụp đổ từ `100%` sample-based xuống `16.7%` alarm-based trên CHB-MIT).
- `Angelopoulos et al. (2025)`, *The Annals of Applied Statistics* (`10.1214/24-aoas1998`, `arXiv:2110.01052` — giả định i.i.d. của Learn-Then-Test).

---

## Chủ đề 5: Vì sao bắt buộc phải dùng Event-Group Splitting & 4 phân vùng rời nhau

### 1. WHAT
Chia theo file đơn thuần (`file-level LOSO` như `pipeline_3e_v17`) **vẫn chưa đủ sạch** khi một sự kiện tiền cơn kéo dài xuyên qua ranh giới hai file (ví dụ `chb01_20` chứa `1230 s` tiền cơn của `chb01_21`, hay `chb01_15` chứa `778 s` tiền cơn của `chb01_16`). **Event-Group Splitting** gom toàn bộ tín hiệu liên quan tới cùng một cơn động kinh — bao gồm phần đuôi preictal tràn sang file trước, đoạn preictal trong file cơn, đoạn ictal và vùng đệm post-ictal — thành **một khối nguyên tử (`Event Group`) không bao giờ bị cắt đôi** giữa các tập `train_fit`, `val`, `calib`, và `test`.

### 2. WHY
1. **Chống rò rỉ chéo file (`LK-04`):** Nếu `chb01_21` ở tập `test` còn `chb01_20` ở tập `train` (hoặc `calib`), mô hình đã được "nhìn thấy" `1230 s` trạng thái tiền cơn của chính cơn số 6 trong lúc huấn luyện!
2. **Ngăn rò rỉ chọn siêu tham số & hiệu chuẩn (`Strict 4-Way Disjointness`):** Trong học máy y sinh, mỗi tập chỉ được phục vụ **đúng 1 vai trò duy nhất**:
   - `train_fit`: cập nhật trọng số mô hình, fit `StandardScaler`/`RobustScaler` (`LK-02`), fit lựa chọn đặc trưng / `Adaptive SOP` (`LK-01`).
   - `val` (`inner_val`): chỉ dùng cho `EarlyStopping` & lưu checkpoint tốt nhất.
   - `calib`: chỉ dùng cho **hiệu chuẩn xác suất (`Platt` / `Temperature Scaling`)** và **chọn ngưỡng (`thr_on`, `thr_off`)**.
   - `test`: **khóa kín đánh giá 1 lần duy nhất (`single-shot`)** — tuyệt đối không dùng để chọn ngưỡng, chọn epoch hay chọn mô hình!

### 3. HOW
Kiểm toán [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L1027-L1148) phát hiện **3 điểm hở phân tách**:
1. **`generate_loso_folds` (dòng 1027–1069):** Chỉ coi 7 file chứa onset (`sz_files`) là file cơn; 35 file còn lại — bao gồm cả `chb01_14`, `chb01_17`, `chb01_20` (vốn chứa đuôi preictal của `chb01_15`, `chb01_18`, `chb01_21`!) — bị xếp vào `pure_files` và xoay vòng tự do vào `train` / `calib` / `test` của các fold khác!
2. **`compute_entropy_norm_stats(h5path, tr_idx)` (dòng 1147):** Tính `Median/IQR` của Entropy trên toàn bộ **`tr_idx`** (= `tr_fit_unbal ∪ inner_val`) thay vì chỉ trên **`tr_fit_unbal`** — làm rò rỉ phân phối của `inner_val` vào scaler (`LK-02`)!
3. **Cặp cơn sát nhau (`chb01_03` $\to$ `chb01_04` cách nhau `34 phút`; `chb01_15` $\to$ `chb01_16` cách nhau `47.5 phút`):** Đuôi của `chb01_03` (`325 s`) là preictal của `chb01_04`; đuôi của `chb01_15` (`778 s`) là preictal của `chb01_16`. Khi tách theo file mà không tính khoảng cách sự kiện, `chb01_03` (ở `train` hoặc `val`) chứa luôn `325 s` preictal của `chb01_04` (ở `test`)!

### 4. EXAMPLE
Xét **Fold 6** trong `pipeline_3e_v17` khi `test_fid = 20` (`chb01_21.edf`, chứa cơn 6):
- Trong `pipeline_3e_v17` (dòng 1038–1054): `chb01_20.edf` (`fid = 19`) nằm trong danh sách `pure_files` (`k = 14`, vì 5 file cơn trước đó bị loại ra: `2, 3, 14, 15, 17`), nên `k % 7 = 0` $\implies$ `chb01_20.edf` rơi vào `pure_test_groups[0]` (Fold 1) và `pure_calib_groups[3]` (Fold 4), tức là **trong Fold 6 (`test = chb01_21`), `chb01_20.edf` rơi thẳng vào tập `TRAIN` của Fold 6!!**
- Kết quả: Mô hình Fold 6 học `1230 s` tiền cơn của cơn số 6 (từ `chb01_20`, lại còn bị gán sai nhãn `y = 0`!), rồi đem đi chấm điểm `327 s` còn lại của chính cơn số 6 trong `chb01_21`! Không ngạc nhiên khi Fold 6 trên DOCX có `FAR = 1.328/h` cao nhất trong cả 7 fold!

### 5. FIX
1. Gắn `event_group_id` cho từng sự kiện và mọi đoạn tiền cơn tràn ngược sang file trước (`spillover segments`): khi sự kiện $E_k$ nằm trong `test` (hoặc `calib` / `val`), **mọi cửa sổ trong `[onset_k - max_horizon, offset_k + post_ictal]`** (bất kể nằm ở file nào!) phải đi cùng nhóm $E_k$ hoặc bị purge khỏi `train_fit`.
2. Tính mọi tham số chuẩn hóa (`Median/IQR`, `StandardScaler`, `Adaptive SOP`) **duy nhất trên `tr_fit`** (`LK-01`, `LK-02`).
3. Báo cáo song song hai chế độ tách: **Event-Group `LOSO-CV`** (7 fold, tận dụng tối đa 7 sự kiện để so sánh công bằng giữa các kiến trúc) và **Pseudo-Prospective Chronological Split** (chỉ train cơn cũ $\to$ test cơn mới, theo chuẩn `Carmo et al. 2024 JATS:Sec5` & `Kuang et al. 2026 JATS:sec2dot9`).

### 6. IMPACT
- Đảm bảo **tính độc lập thống kê thực sự** giữa 4 phân vùng `train_fit ∩ val = ∅`, `train_fit ∩ calib = ∅`, `(train_fit ∪ val ∪ calib) ∩ test = ∅`, loại bỏ cả rò rỉ ẩn (`LK-01`, `LK-02`, `LK-04`) lẫn nhiễu nhãn mâu thuẫn trong Fold 6 (`chb01_20/21`) và Fold 4 (`chb01_15/16`).

### 7. VALIDATION
- Đóng băng **Split Manifest** (`artifacts/phase01/chb01_split_manifest_A0.json` & `artifacts/phase01/chb01_split_manifest_A1.json`) dùng chung cho mọi mô hình và chạy bộ test (`tests/test_split_integrity.py`) khẳng định: (a) 4 tập rời nhau tuyệt đối theo `window_id` lẫn `event_group_id`, (b) khoảng thời gian `[abs_start_s, abs_end_s]` không chồng lấn, (c) zero phần đuôi spillover của sự kiện `test` lọt vào `train_fit` hoặc `calib`.

### 8. REFERENCES
- `Kuang et al. (2026)`, *Brain Sciences* (`10.3390/brainsci16111155`, `PMC13801241`, `JATS:sec2dot9` — Seizure-Group-Aware Chronological Partitioning).
- `Carmo et al. (2024)`, *Journal of Neurology* (`10.1007/s00415-024-12655-z`, `PMC11447137`, `JATS:Sec5`).
- `Lopes et al. (2024)`, *Scientific Reports* (`10.1038/s41598-024-64802-1`, `PMC11187122`, `JATS:Sec10`).

---

## Chủ đề 6: Cách `SPH` và `SOP` định hình đánh giá mức sự kiện lâm sàng

### 1. WHAT
Trong dự đoán cơn động kinh lâm sàng (`Maiwald et al. 2004`), một thuật toán **không được chấm điểm bằng độ chính xác từng cửa sổ (`window accuracy`)** mà phải chấm bằng **cảnh báo mức sự kiện (`event-level alarm`)** dựa trên hai khoảng thời gian vàng:
- **`SPH` (Seizure Prediction Horizon — Đường chân trời can thiệp tối thiểu):** Khoảng thời gian tối thiểu từ lúc chuông báo kêu ($t_{\text{alarm}}$) đến lúc cơn xảy ra ($t_{\text{onset}}$) để bệnh nhân kịp ngồi xuống nơi an toàn, báo người nhà hoặc uống thuốc cắt cơn (trong `pipeline_3e_v17`: `sph_s = 60 s`).
- **`SOP` (Seizure Occurrence Period — Cửa sổ kỳ vọng xảy ra cơn):** Khoảng thời gian tiếp sau `SPH` mà cơn động kinh *phải* xảy ra để cảnh báo được công nhận là dự báo đúng (`TP`). Nếu cơn không xảy ra trong `[t_alarm + SPH, t_alarm + SPH + SOP]`, đó là **báo động giả (`False Alarm — FA`)**! (Trong `pipeline_3e_v17`: `pre_ictal_s = 1800 s`, `sop_s = 1800 - 60 = 1740 s = 29 phút`).

### 2. WHY
1. **Bệnh nhân không thể hành động theo xác suất mỗi 5 giây:** Một mô hình có `window AUC = 0.85` nhưng cứ 10 phút lại nháy báo động 1 lần sẽ khiến bệnh nhân kiệt quệ vì **alarm fatigue** (`FAR = 6/h` vô dụng về mặt lâm sàng). Ngược lại, một báo động kêu trước cơn chỉ `15 s` (`< SPH = 60 s`) dù đúng về mặt phân loại cửa sổ nhưng quá trễ để bệnh nhân phản ứng — phải tính là **`FN_LATE` (bỏ sót do trễ)**!
2. **Liên kết toán học giữa `SOP`, `FAR/h`, `TIW` và kiểm định ngẫu nhiên `Snyder (2008)`:** Càng kéo dài `SOP`, việc "bắn trúng" cơn càng dễ bằng cách hú chuông bừa bãi! Để chống gian lận độ dài `SOP`, `Snyder et al. (2008)` tính xác suất một bộ dự đoán ngẫu nhiên theo quá trình Poisson có cùng `FAR` và `SOP` tự nhiên đoán trúng 1 cơn:
   $$P_{\text{chance}} = 1 - \exp(-\text{FAR} \cdot \text{SOP}_{\text{hours}})$$
   (hoặc dùng trực tiếp tỷ lệ tổng thời gian ở trạng thái cảnh báo **`TIW` — Time-in-Warning**), rồi thực hiện kiểm định nhị thức một phía (`exact binomial test`) trên $k/N$ cơn đoán đúng!

### 3. HOW
- Trong [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L833-L907):
  - `metrics_one_file` (dòng 846–856): phân loại rạch ròi từng cơn thành `TP` (có `alarm == 1` và `tts >= cfg.sph_s`), `FN_LATE` (chỉ có `alarm == 1` khi `tts < 60 s`), hoặc `FN_MISS` (không có báo động nào).
  - **2 thiếu sót khoa học cần bổ sung trong Phase 02+:**
    1. `pipeline_3e_v17` **không tính `TIW %`**, **không tính `Snyder (2008)` $p$-value**, và **không báo cáo khoảng tin cậy `Clopper–Pearson 95% CI`**!
    2. **Rủi ro chấm `TP` từ cảnh báo kéo dài (`LK-07`):** Dòng 846 chỉ kiểm tra `alarm[s:e] == 1` bên trong vùng `SOP`, chưa kiểm tra xem **thời điểm khởi phát đợt cảnh báo ($t_{\text{alarm\_onset}}$)** có thực sự rơi vào `[onset - pre_ictal_s, onset - SPH]` hay là một cảnh báo giả đã bật từ 2 tiếng trước rồi kéo dài vắt sang vùng `SOP`!
    3. **Khác biệt mẫu số `FAR/h`:** `v17` (dòng 862) tính `inter_h = inter_mask.sum() * step_s / 3600.0` (chưa trừ refractory `900 s` như `Lopes et al. 2024 JATS:Sec13`). Ta phải báo cáo **cả hai mẫu số** (`raw interictal hours` và `refractory-excluded hours`) + `TIW %` để hoàn toàn minh bạch!

### 4. EXAMPLE
Tính tay kiểm chứng bộ số liệu lịch sử DOCX của `chb01` (`N = 7` cơn, `TP = 5`, `FAR = 0.410/h`, `SPH = 60 s`, `SOP = 1740 s = 0.4833 h`) (`VERIFIED` bằng Python `scipy.stats`):
- **Event Sensitivity:** $5 / 7 = \mathbf{71.4\%}$, nhưng vì $N = 7$ rất nhỏ, khoảng tin cậy **Clopper–Pearson 95% CI** rộng tới **`[29.0%, 96.3%]`**! (Nếu đạt mục tiêu `6/7 = 85.7%`, CI vẫn là **`[42.1%, 99.6%]`**; `7/7 = 100%` có CI **`[59.0%, 100.0%]`** — chỉ 1 cơn đổi trạng thái làm Sensitivity nhảy `±14.3%`!).
- **Snyder (2008) Poisson chance probability:**
  $$P_{\text{chance}} = 1 - \exp(-0.410 \times 1740/3600) = 1 - e^{-0.1982} = \mathbf{0.1798}\ (17.98\%)$$
- **One-sided binomial $p$-value** cho `5/7` cơn: $p = \sum_{k=5}^{7} \binom{7}{k} (0.1798)^k (0.8202)^{7-k} = \mathbf{0.00285}$ (`< 0.05`, vượt mức ngẫu nhiên Poisson!). Nếu đạt mục tiêu `6/7` ở ngưỡng trần `FAR = 0.50/h` (`P_chance = 0.2147`), $p = \mathbf{0.00056}$.
- **Ví dụ `TP` vs `FN_LATE`:** Với cơn `chb01_03` (`onset = 2996 s`), vùng hợp lệ là `[1196 s, 2936 s]`. Chuông bật lần đầu tại `t = 2426 s` (`TTS = 570 s >= 60 s`) $\implies$ **`TP`**, `Warning Time = 570 s`. Nếu chuông bật tại `t = 2960 s` (`TTS = 36 s < 60 s`) $\implies$ **`FN_LATE`**!

### 5. FIX
1. Chuẩn hóa bộ chỉ số lâm sàng bắt buộc cho cả Branch A và Branch B: `Event Sensitivity`, `Clopper–Pearson 95% CI`, `TP / FN_LATE / FN_MISS`, `FAR/h` (cả raw & refractory-adjusted), `TIW %`, `Warning Time` (median/mean/min/max), `AUC-ROC`, `AUC-PR`, `Brier Score / BSS`, và `Snyder (2008)` $p$-value (theo cả Poisson lẫn empirical `TIW`).
2. Áp dụng quy tắc **episode-onset scoring (`LK-07`)**: một đợt cảnh báo chỉ tính `TP` nếu thời điểm khởi phát đợt $t_{\text{alarm\_onset}} \in [t_{\text{onset}} - \text{pre\_ictal}, \, t_{\text{onset}} - \text{SPH}]$.

### 6. IMPACT
- Chấm dứt hoàn toàn việc đánh giá lệch lạc theo cửa sổ (`Andrade et al. 2024`: `100%` sample-validated nhưng chỉ `16.7%` alarm-validated!), cho phép so sánh công bằng với y văn quốc tế và xác định rõ mức độ bất định thống kê trên `N = 7` sự kiện.

### 7. VALIDATION
- Unit test tổng hợp trên các kịch bản biên: cảnh báo đúng (`TTS = 60 s` biên dưới $\to$ `TP`), cảnh báo trễ (`TTS = 59 s` $\to$ `FN_LATE`), cảnh báo bật quá sớm trước `onset - 1800 s` rồi kéo dài vào `SOP` ($\to$ `FA`, không thưởng `TP`), và kiểm chéo công thức `Snyder p-value` & `Clopper–Pearson CI`.

### 8. REFERENCES
- `Maiwald et al. (2004)`, *Physica D* (`10.1016/j.physd.2004.02.013`).
- `Snyder et al. (2008)`, *Journal of Neural Engineering* (`10.1088/1741-2560/5/4/004`, `PMC2888045`).
- `Andrade, Teixeira & Pinto (2024)`, *Frontiers in Neuroscience* (`10.3389/fnins.2024.1417748`, `PMC11284155`, `JATS:sec14`, `T1`, `T2`).
- `Carmo et al. (2024)`, *Journal of Neurology* (`10.1007/s00415-024-12655-z`, `PMC11447137`, `JATS:Sec6`).
- `Cheng & Goldenholz (2025)`, *Current Opinion in Neurology* (`10.1097/WCO.0000000000001344`, `PMC11882366`).

---

## Chủ đề 7: Vì sao cache `float32` đa băng tần trong HDF5 lớn gấp `30x` file EDF `int16` gốc

### 1. WHAT
Toàn bộ 42 file EDF gốc của `chb01` (`40.5522 giờ`, `256 Hz`, `23` kênh) chỉ nặng xấp xỉ **`1.60 GiB` (`1.72 GB`)** ở định dạng `int16`. Tuy nhiên, khi chạy qua Module 5 và Module 6 của [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L473-L603), file HDF5 sinh ra (`chbmit_chb01_rebuild.h5`) phình to lên tới **`~45.88 GiB` (`49.26 GB`)** (với 22 kênh; hoặc `47.96 GiB` nếu 23 kênh) — **gấp `30.0 lần`** dữ liệu gốc (`DERIVED`)!

### 2. WHY
Sự phình to `30.0x` không phải do định dạng HDF5 lỗi, mà là **tích của 4 phép nhân dung lượng chồng chất lên nhau** trong thiết kế cache của `pipeline_3e_v17`:
1. **Ép kiểu `int16` (`2 bytes`) $\to$ `float32` (`4 bytes`):** nhân **`× 2.0`**.
2. **Lưu cứng cửa sổ trượt chồng lấn 50% (`window_s = 10 s`, `step_s = 5 s`):** mỗi mẫu EEG bị sao chép và ghi ra đĩa **2 lần** $\implies$ nhân **`× 2.0`**.
3. **Vật chất hóa sẵn 5 băng tần (`δ, θ, α, β, γ`) ra mảng 4 chiều `X` (`shape = (N, 5, C, 2560)`):** mỗi mẫu đơn băng biến thành 5 bản sao lọc băng $\implies$ nhân **`× 5.0`** (riêng `X` đã gấp **`20.0×`** EDF gốc!).
4. **Lưu trùng lặp thêm tập hạ mẫu `Xds` (`shape = (N, 1280, 5*C)`) ngay trong CÙNG file HDF5** (`ensure_xds_cache`, dòng 592) mà không xóa `X` và **không bật bất kỳ bộ nén (`compression=None`) nào**: cộng thêm `0.5 × X` $\implies$ nhân **`× 1.5`**!
- **Tổng hệ số khuếch đại dung lượng:**
  $$2.0 \times 2.0 \times 5.0 \times 1.5 = \mathbf{30.0\times}$$

### 3. HOW
Kiểm chứng chính xác từng dòng trong [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17):
- Dòng 473: `hf.create_dataset("X", shape=(0, n_bands, n_ch, win_s), dtype="float32", chunks=True)` — không có tham số `compression`, lưu `(N, 5, 22, 2560)` ở `float32`.
- Dòng 592: `hf.create_dataset("Xds", shape=(n, time_ds, feat_sz), dtype="float32", chunks=(1, 1280, 110))` — ghi thêm toàn bộ `(N, 1280, 110)` ở `float32` vào cùng file `.h5`, trong khi `X` vẫn phải giữ nguyên trên đĩa chỉ để phục vụ augmentation cho nhóm nhỏ cửa sổ preictal (`dòng 641`)!
- Với môi trường **Google Colab (`~12 GB RAM`, ổ tạm nhỏ)** và việc mở rộng sang nhiều bệnh nhân CHB-MIT (24 bệnh nhân $\times 46\text{ GiB} \approx \mathbf{1.1\text{ TB}}$!), thiết kế cache `30x` này hoàn toàn **không khả thi để nhân rộng** và gây nghẽn băng thông đĩa nghiêm trọng!

### 4. EXAMPLE
Tính tay chính xác dung lượng cho **42 file của `chb01`** (`145,988 s`, `29,155` cửa sổ 10 s/5 s thô trước khi bỏ ~180 cửa sổ ictal/post-ictal, `22` kênh sau khử trùng lặp `T8-P8`, `VERIFIED` qua script `chb01_math.py`):
- **Dữ liệu gốc `int16` (22 kênh):** $145{,}988 \times 256 \times 22 \times 2\text{ bytes} = 1.644\text{ GB} = \mathbf{1.531\text{ GiB}}$ (23 kênh gốc EDF là `1.601 GiB` + header nhỏ).
- **Cửa sổ thô 1 băng `float32` (`29,155 × 22 × 2560 × 4 B`):** $\mathbf{6.117\text{ GiB}}$ (`4.0×` gốc).
- **Dataset `X` 5 băng tần `float32` (`29,155 × 5 × 22 × 2560 × 4 B`):** $\mathbf{30.585\text{ GiB}}$ (`32.840 GB`, `20.0×` gốc!).
- **Dataset `Xds` hạ mẫu `float32` (`29,155 × 1280 × 110 × 4 B`):** $\mathbf{15.292\text{ GiB}}$ (`16.420 GB`, `10.0×` gốc!).
- **Tổng `X + Xds` trong `chbmit_chb01_rebuild.h5`:** $30.585 + 15.292 = \mathbf{45.877\text{ GiB}}$ (`49.260 GB`, **`30.0×`** gốc!).
- *(Ghi chú: trừ đi ~180 cửa sổ ictal + 120 s post-ictal của 7 cơn sẽ giảm chỉ ~`0.6%`, tức thực tế vẫn ~`45.6 GiB`!)*

### 5. FIX
**Kiến trúc lưu trữ 2 tầng (Continuous Compact Canonical Cache + On-the-Fly Windowing):**
1. Lưu tín hiệu liên tục sạch theo từng file EDF (`256 Hz`, `22` kênh chuẩn) ở dạng **`float16` hoặc `int16` có hệ số scale** (hoặc `float32` nén `zstd`/`lz4` theo chunk liên tục), không cắt sẵn cửa sổ chồng lấn 50%, không vật chất hóa sẵn 5 băng tần ra đĩa $\implies$ tổng dung lượng cả `chb01` chỉ còn **`~1.53 GiB` (`float16`) đến `~3.06 GiB` (`float32`)** — **nhỏ hơn `15×–30×`** so với `v17`!
2. Lưu `window_index` dạng bảng metadata nhẹ (`Parquet`/`CSV`/`NPZ`, chỉ `< 3 MB` cho 29,155 cửa sổ!) gồm `(file_id, sample_start, abs_start_s, label, tts, event_group_id)`.
3. Slicing cửa sổ và tách băng tần / STFT / augmentation thực hiện **on-the-fly ngay trên GPU hoặc CPU pipeline song song** (`torch.utils.data.DataLoader` / `tf.data` + GPU FFT/Conv filterbank).
4. Chỉ cache riêng vector đặc trưng cực nhẹ như Entropy (`29,155 × 66 × 4 B = 7.3 MB`!).

### 6. IMPACT
- Giảm dung lượng lưu trữ mỗi bệnh nhân từ **`~45.9 GiB` xuống `~1.5–3.1 GiB`** (tiết kiệm **`>93%`** ổ đĩa và băng thông Google Drive $\leftrightarrow$ Colab!).
- Toàn bộ tín hiệu `chb01` (`~1.53 GiB` ở `float16` hoặc `~3.06 GiB` ở `float32`) **nằm gọn trong RAM 12 GB của Colab**, chấm dứt hoàn toàn tắc nghẽn đọc đĩa ngẫu nhiên!

### 7. VALIDATION
- Kiểm chứng số học byte size (`1.531 GiB` vs `45.877 GiB`) trong kiểm toán storage; xác minh sai số lượng tử hóa `float16` / `int16`-scaled so với `float32` (`max_abs_err < 0.05 µV`, SNR `> 60 dB`) trước khi chốt chuẩn lưu trữ ở Phase 02.

### 8. REFERENCES
- `h5py Official Documentation — Datasets & Chunking` (`https://docs.h5py.org/en/stable/high/dataset.html`).
- `Mohammad & Saeed (2025)`, *MethodsX* (`10.1016/j.mex.2025.103574`, `PMC12423417`, `JATS:sec0010` — tách kho lưu trữ raw/montage chuẩn hóa khỏi cấu trúc benchmark từng fold).

---

## Chủ đề 8: Vì sao GPU bị "đói dữ liệu" (`GPU Starvation`) khi chờ CPU, HDF5 và Entropy

### 1. WHAT
Một mô hình nhỏ chỉ có **`71,937` tham số** như `pipeline_3e_v17` nếu chạy trên GPU hiện đại (`RTX` / Colab `T4`) chỉ cần **`~2–5 ms`** cho mỗi bước forward + backward (`batch_size = 64`). Thế nhưng khi chạy nguyên bản [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17), GPU thường xuyên rơi vào trạng thái nhàn rỗi (`GPU Utilization < 10%`), còn tổng thời gian chạy kéo dài hàng giờ vì GPU bị **bỏ đói dữ liệu (`GPU starvation`)** bởi 4 nút thắt cổ chai trên CPU và đĩa cứng.

### 2. WHY
Tốc độ huấn luyện thực tế luôn bị khống chế bởi khâu chậm nhất trong dây chuyền (`pipeline throughput = min(Disk I/O, CPU Transform, Host-to-Device Copy, GPU Compute)`):
1. **Ép đơn luồng toàn cục (`Single-Thread Chokepoint`):** `pipeline_3e_v17` dòng 10–14 và 65–68 khóa cứng `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, và `tf.config.threading.set_intra/inter_op_parallelism_threads(1)` nhằm đảm bảo tính tất định trên CPU, vô tình làm tê liệt luôn luồng tiền xử lý dữ liệu!
2. **Đọc ngẫu nhiên từng dòng trên file HDF5 `45.9 GiB` (`Random Disk Seek`):** `make_generator` (dòng 615–653) sinh batch bằng `rng.permutation`, tạo ra 64 chỉ số `pos` phân tán ngẫu nhiên khắp 45.9 GiB trên đĩa, trong khi `Xds` bị chunk theo `xds_chunk_rows = 1` (dòng 124) và gọi qua Python generator đơn luồng (`tf.data.Dataset.from_generator`, giữ Python GIL!). Mỗi batch phải thực hiện hàng chục phép tìm kiếm đĩa (`fancy indexing hf["Xds"][k_uid]`) + giải phóng GIL liên tục.
3. **Tính `sp_decimate` & Augmentation tuần tự bằng Python `for`-loop trong lúc GPU chờ:** Dòng 638–644 gọi `_augment_window` + `sp_decimate(..., ftype="fir")` bằng vòng lặp Python tuần tự cho từng mẫu preictal (`~21` mẫu/batch), lại còn đọc ngược từ dataset `X` (`30.6 GiB`!) thay vì `Xds`.
4. **Tính toán Entropy (`Sample Entropy`) $O(T^2)$ nặng trên CPU:** `antropy.sample_entropy(sig, order=2)` trên `2560` mẫu $\times 22$ kênh $\times 29,155$ cửa sổ = **`641,410` chuỗi** độ dài 2560! Ngay cả với `ProcessPoolExecutor(workers=4)` (dòng 390–410), tính `SE/SPE/PE` trên CPU ngốn hàng chục phút tiền xử lý, trong khi `BiLSTM` trên GPU chỉ xử lý xong 1 epoch trong chưa đầy 1 giây!

### 3. HOW
Trỏ trực tiếp các dòng code gây tắc nghẽn trong [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17):
- Dòng 10–14 & 65–68: khóa 1 thread CPU toàn cục.
- Dòng 124 & 591: `xds_chunk_rows = 1` (mỗi chunk chỉ là 1 cửa sổ `1280 × 110 × 4 B = 563 KB`, gây 29,155 B-tree chunks rời rạc).
- Dòng 368–410: `compute_entropy_batch` chạy `ant.sample_entropy` trên CPU với `try/except: pass` im lặng.
- Dòng 615–654: `make_generator` dùng `tf.data.Dataset.from_generator` (chạy hoàn toàn trong 1 luồng Python bị khóa GIL), thực hiện `hf["X"][r_uid]` + `_augment_window` + `sp_decimate` đồng bộ trước khi `yield` cho GPU!
- Dòng 695: `Bidirectional(LSTM(32, dropout=0.1, recurrent_dropout=0.0))` — dùng `dropout=0.1` (input dropout hợp lệ cho cuDNN) nhưng kết hợp `tf.config.experimental.enable_op_determinism()` (dòng 59) có thể ép fallback khỏi một số kernel cuDNN nhanh tùy phiên bản TF/CUDA!

### 4. EXAMPLE
So sánh ngân sách thời gian cho **1 batch `64` cửa sổ** trên Colab T4 GPU (`DERIVED`):
- **Thời gian GPU compute (`71,937` params, `batch=64`, `(64, 80, 64)` vào BiLSTM):** chỉ khoảng **`2–4 ms`**.
- **Thời gian Python generator của `v17` chuẩn bị 1 batch:**
  - 43 mẫu interictal đọc ngẫu nhiên `43 × 563 KB = 24.2 MB` từ `Xds` (HDD/Drive FUSE ~`50–150 ms`).
  - 21 mẫu preictal đọc ngẫu nhiên `21 × 1.13 MB = 23.7 MB` từ `X` + chạy `21 × 5 × 22 = 2,310` lời gọi `sp_decimate` tuần tự trong Python (~`120–300 ms`).
- **Tổng thời gian CPU/I/O per batch:** `~170–450 ms` vs GPU compute `~3 ms` $\implies$ **GPU hiệu suất sử dụng thực tế chỉ khoảng `3 / 300 ≈ 1%`!** (99% thời gian GPU ngồi chờ CPU và đĩa!).

### 5. FIX
1. **Tách biệt hoàn toàn công việc CPU và GPU:**
   - **CPU (offline 1 lần, lưu cache gọn):** Đọc EDF, lọc chuẩn hóa liên tục, tính Entropy (`SE/SPE/PE` lưu bảng `7.3 MB` độc lập), xây dựng manifest.
   - **GPU (training & inference):** Nạp toàn bộ mảng liên tục gọn (`~1.53–3.06 GiB`) thẳng vào **RAM** (không đọc đĩa HDF5 từng batch!), dùng `DataLoader` / `tf.data` slice cửa sổ bằng chỉ số (`O(1)` in-memory view, zero disk seek!), và chạy augmentation + filterbank/STFT **vector hóa trực tiếp trên GPU** (`batch tensor ops` thay vì vòng lặp Python!).
2. **Bỏ `sp_decimate` trong training loop:** Nhập thẳng `256 Hz` vào mô hình (Chủ đề 9) để loại bỏ 100% chi phí decimate on-the-fly!

### 6. IMPACT
- Tăng tốc độ huấn luyện mỗi epoch từ hàng phút (khi đọc HDF5 từ Drive/HDD) xuống còn **vài giây/epoch trên GPU**, giúp hoàn thành dễ dàng benchmark 4 kiến trúc Branch A $\times$ 7 fold $\times$ 3 seed trong ngân sách `4 giờ GPU Colab`!

### 7. VALIDATION
- Đo thực tế bằng benchmark tài nguyên (`scripts/audit_resources.py` & `artifacts/phase01/environment_and_benchmark.json`): so sánh `ms/batch` của data loader vs `ms/batch` của GPU forward+backward, xác nhận tỷ lệ `data_wait_ratio < 20%` và `GPU Utilization > 60%` khi bước sang Phase 03.

### 8. REFERENCES
- `Lopes et al. (2024)`, *Scientific Reports* (`10.1038/s41598-024-64802-1`, `PMC11187122`, `JATS:Sec14` — dùng GPU để train DNN EEG thay vì CPU đơn luồng).
- `pipeline_3e_v17` ([pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L10-L14), [L591-L654](file:///e:/Predict-seizure/pipeline_3e_v17#L591-L654)).

---

## Chủ đề 9: Vì sao Downsampling (`256 Hz -> 128 Hz`) KHÔNG bắt buộc (và gây hại cho Gamma `30–70 Hz`)

### 1. WHAT
`pipeline_3e_v17` thiết lập dải Gamma ở **`30–70 Hz`** (`lp_hz = 70 Hz`) tại tần số gốc `256 Hz` (`Nyquist = 128 Hz`), nhưng sau đó ở Module 6 lại gọi `scipy.signal.decimate(x, 2, ftype="fir", zero_phase=True)` hạ xuống **`128 Hz`** (`Nyquist mới = 64.0 Hz`). Thực nghiệm DSP định lượng bằng `scipy 1.18.1` chứng minh phép hạ mẫu này **không những không bắt buộc mà còn phá hủy & bóp méo trực tiếp dải Gamma `55–70 Hz`**!

### 2. WHY
1. **Định lý lấy mẫu Nyquist–Shannon:** Một tín hiệu lấy mẫu ở `128 Hz` về nguyên tắc toán học **không thể biểu diễn bất kỳ tần số nào lớn hơn $f_{\text{Nyq}} = 128/2 = 64.0\text{ Hz}$**. Do đó, phần dải Gamma **`64–70 Hz`** (`14.92%` độ rộng dải `30–70 Hz`) chắc chắn bị mất hoặc bị gập ngược (`aliasing`) về dải `58–64 Hz` theo công thức $f_{\text{alias}} = 128 - f$.
2. **Đánh đổi nghiệt ngã giữa bộ lọc FIR và IIR chống răng cưa:**
   - **FIR-41 Hamming (`v17` dùng):** Có dải chuyển tiếp rộng nên ngay ở `64 Hz` chỉ suy giảm `-6.01 dB` (làm mất **`33.42%`** năng lượng vùng `55–64 Hz`), đồng thời để lọt **`8.92%`** năng lượng vùng `64–70 Hz` gập ngược thành nhiễu giả vào `58–64 Hz` (tỷ lệ nhiễu alias/tín hiệu thật lên tới **`16.20%` = `-7.91 dB`**!), kèm **`78.125 ms` lookahead phi nhân quả**!
   - **Chebyshev Type I bậc 8 (`SciPy default`):** Đặt cắt `Wn = 0.8/2 = 51.2 Hz`, diệt sạch aliasing nhưng lại **xóa sổ `99.67%` năng lượng Gamma vùng `55–64 Hz`** (`42.79%` tổng Gamma `30–70 Hz`!) và gây méo pha phi tuyến mạnh (`group delay` nhảy từ `17.2 ms` lên `63.5 ms` nếu chạy nhân quả)!
3. **Nhầm lẫn giữa 7 khái niệm giảm chiều:** Nhiều người hạ mẫu tín hiệu (`signal downsampling`) vì nghĩ đó là cách duy nhất giảm chiều dài chuỗi cho BiLSTM/Transformer — thực chất mạng nơ-ron đã có **strided `Conv1D`** và **Patch Embedding** để học đặc trưng tần số cao ngay ở `256 Hz` trước khi giảm bước thời gian nội bộ mà không hạ tần số Nyquist đầu vào!

### 3. HOW
- Xem chi tiết phân tích và đồ thị Bode 4 ô tại [SAMPLING_RATE_RESEARCH.md](file:///e:/Predict-seizure/docs/phase01/SAMPLING_RATE_RESEARCH.md), [sampling_rate_freq_response.json](file:///e:/Predict-seizure/artifacts/phase01/sampling_rate_freq_response.json), và [sampling_rate_freq_response.png](file:///e:/Predict-seizure/artifacts/phase01/sampling_rate_freq_response.png).
- [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L93-L96) còn đặt `notch = [50, 60]` (lọc cả điện lưới châu Âu `50 Hz` trên bộ `CHB-MIT` thu ở Boston Mỹ `60 Hz`), khoét thêm một hố `-56.01 dB` tại `50 Hz` làm mất thêm `4.65%` năng lượng Gamma ngay trước khi decimate!

### 4. EXAMPLE
Kiểm chứng tiêm sóng sin `10 s` (`N = 2560` mẫu) trực tiếp vào hàm `scipy.signal.decimate(..., 2, ftype="fir", zero_phase=True)` của `pipeline_3e_v17` (`VERIFIED`):
- Sóng sin **`62 Hz`** (dưới Nyquist `64 Hz`): ở `256 Hz` giữ **`100.00%`** công suất; sau `v17` decimate `128 Hz` chỉ còn **`44.26%`** (`-3.54 dB`, mất quá nửa!).
- Sóng sin **`66 Hz`** (trên Nyquist `64 Hz`): ở `256 Hz` nằm chuẩn tại `66.0 Hz` (`100%`); sau `v17` decimate `128 Hz`, nó biến thành **đỉnh phổ giả tại `62.0 Hz`** với **`11.28%`** công suất (`-9.48 dB`)! Tương tự, `68 Hz` gập về `60.0 Hz` (`3.80%`), `70 Hz` gập về `58.0 Hz` (`0.87%`)!
- **Kiến trúc ở `256 Hz` không hề tăng tham số:** Thay `c1 = Conv1D(32, 7, strides=2)` trên `1280` mẫu (`128 Hz`) bằng `c1 = Conv1D(32, 7, strides=4)` trên `2560` mẫu (`256 Hz`):
  - Chuỗi ra sau `c1 -> c2 -> MaxPool(4)`: `2560 -> 640 -> 320 -> 80` bước (**khớp hệt `80` bước** vào BiLSTM của `v17`!).
  - Tổng tham số: vẫn chính xác **`71,937` tham số**!

### 5. FIX
1. Lưu trữ chuẩn ở **nguyên tần số gốc `256 Hz`** trong Shared Data Contract (và chỉ dùng notch `60 Hz` cho `CHB-MIT`, không notch `50 Hz`).
2. **Branch B (Causal Real-Time):** Bắt buộc nạp thẳng **`256 Hz`** qua `scipy.signal.sosfilt(..., zi=state)` (0 ms lookahead, 0% aliasing).
3. **Branch A (Phase 03–04):** Giữ nguyên reference Module 3 trong Phase 01, sau đó chạy thí nghiệm đối chứng (`ablation`) giữa `128 Hz` và `256 Hz` (dùng strided `Conv1D` / Patch Embedding `P = 32` mẫu $\to$ `80` tokens) trên cùng một Split Manifest.

### 6. IMPACT
- Bảo toàn 100% dải Gamma `30–70 Hz` (`+15.1%` đến `+31.2%` năng lượng Gamma không bị alias so với chuỗi `v17`), loại bỏ hoàn toàn `78.125 ms` lookahead của `decimate(zero_phase=True)`, đồng thời giữ nguyên chi phí tính toán và dung lượng tham số (`71,937`).

### 7. VALIDATION
- Đã kiểm chứng định lượng 100% tại [sampling_rate_freq_response.json](file:///e:/Predict-seizure/artifacts/phase01/sampling_rate_freq_response.json) (`scipy 1.18.1` + `mne 1.13.2`) và kiểm thử đối chứng `128 Hz` vs `256 Hz` trong Phase 03.

### 8. REFERENCES
- `Andrade, Teixeira & Pinto (2024)` (`PMC11284155`, `JATS:sec8`), `Lopes et al. (2024)` (`PMC11187122`, `JATS:Sec4/5`), `Meng et al. (2025)` (`PMC12723167`, `JATS:sec8.3.1`), `Kuang et al. (2026)` (`PMC13801241`, `JATS:sec2dot2`), `Zhang et al. (2026)` (`PMC13801227`, `JATS:sec4dot1`), `Wu et al. (2023)` (`PMC10232837`).
- `SciPy Official Docs`: `scipy.signal.decimate` (`https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.decimate.html`).

---

## Chủ đề 10: Vì sao Branch A và Branch B BẮT BUỘC dùng chung Matched Evaluation Protocol

### 1. WHAT
Dự án phát triển song song hai nhánh nghiên cứu có mục tiêu khác nhau:
- **Branch A (Offline Benchmark — 4 kiến trúc):** `CNN-BiLSTM`, `Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT` (có thể dùng xử lý offline có nhìn trước như `sosfiltfilt`, `BiLSTM` để đo trần năng lực biểu diễn).
- **Branch B (Causal Real-Time Research — 256 Hz):** Toàn bộ chuỗi lọc, chuẩn hóa, mạng nơ-ron (`Causal TCN` / `Unidirectional GRU/LSTM` / `Causal Transformer`) và hậu xử lý phải **nhân quả tuyệt đối** (`max_abs_diff == 0.0` trước mọi nhiễu tương lai $t' > t$).

**Matched Evaluation Protocol** yêu cầu cả Branch A và Branch B phải được chấm điểm trên **cùng một Dataset Manifest, cùng một Split Manifest (7 Event-Group LOSO folds + Pseudo-Prospective), cùng một định nghĩa nhãn (`pre_ictal_s`, `SPH`, `SOP`), cùng một bộ chỉ số sự kiện và cùng một khung kiểm định `Snyder (2008)`**.

### 2. WHY
Trong nghiên cứu khoa học thực nghiệm, câu hỏi trung tâm giữa Branch A và Branch B là:
> **"Cái giá phải trả về hiệu năng (`Causality Tax`: $\Delta\text{Sensitivity}$, $\Delta\text{FAR/h}$, $\Delta\text{AUC-PR}$, $\Delta\text{Warning Time}$) khi chuyển từ một mô hình offline phi nhân quả (Branch A) sang một hệ thống thời gian thực nhân quả tuyệt đối (Branch B) là bao nhiêu?"**

Nếu Branch A và Branch B khác nhau ở **bất kỳ biến gây nhiễu (`confounder`) nào** — ví dụ Branch A dùng `29` file EDF còn Branch B dùng `42` file, Branch A dùng `Adaptive SOP` (`600–3000 s`) còn Branch B dùng cố định `1800 s`, hoặc Branch A dùng `file-level split` còn Branch B dùng `event-group split` — thì mọi chênh lệch kết quả đo được đều là **rác thống kê bị nhiễu bởi biến thứ ba**, hoàn toàn không thể kết luận được do kiến trúc hay do tính nhân quả!

### 3. HOW
- Hiện trạng lịch sử trong repo chính là bài học sống động nhất về việc thiếu Matched Protocol (`VERIFIED`):
  - Root [README.md](file:///e:/Predict-seizure/README.md) mô tả `Pipeline 3E v4` (`~200K params`, `threshold_mode = "relative"`).
  - File [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17) thực tế là `v17` (`71,937 params`, `threshold_mode = "learn_then_test"`).
  - Tài liệu DOCX báo cáo kết quả lịch sử (`Sens 71.4%`, `FAR 0.410/h`, `AUC-ROC 0.792`, `AUC-PR 0.272`) trên thiết lập riêng có `Adaptive SOP` toàn cục (`LK-01`) và tách theo file (`LK-04`).
  - Trong y văn, `Carmo et al. (2024)` (`JATS:Sec15`) và `Alasade et al. (2026)` (`JATS:sec3`) đều chỉ rõ rằng **thiếu chuẩn hóa giao thức đánh giá là rào cản số 1 khiến giới nghiên cứu không thể khẳng định mô hình sâu nào thực sự vượt trội hơn mô hình nào**!

### 4. EXAMPLE
Giả sử ở Phase 05 ta so sánh:
- **Branch A (Offline CNN-BiLSTM)** đạt `Sens = 6/7 (85.7%)`, `FAR = 0.35/h` — nhưng chạy trên `29` file EDF với `Adaptive SOP = 3000 s` (nhiều cơn có `SOP` rộng hơn, dễ đoán trúng hơn!) và tách theo file cũ (có `chb01_20` rò vào train).
- **Branch B (Causal 256 Hz TCN)** đạt `Sens = 5/7 (71.4%)`, `FAR = 0.28/h` — nhưng chạy trên đủ `42` file EDF (`+13` giờ interictal khó hơn!), cố định `SOP = 1740 s`, và Event-Group split không rò rỉ.
- Nếu đặt hai con số này cạnh nhau để kết luận "Branch A tốt hơn Branch B `14.3%` Sensitivity" là **ngụy biện khoa học (apples-to-oranges)**! Ngược lại, khi **khóa cứng cùng Shared Data Contract & Split Manifest** (cùng 42 EDF, cùng 7 event groups, cùng `pre_ictal = 1800 s`, cùng `SPH = 60 s`, cùng bộ chấm `event_evaluator`), chênh lệch $\Delta$ phản ánh **chính xác 100%** tác động của mô hình và tính nhân quả!

### 5. FIX
1. Khóa phiên bản **Shared Data Contract (`v1.0`)** (Dataset Manifest 42 EDF có mã băm `SHA-256`, Canonical 22 Channels, Wall-Clock Timeline, Event Catalog, Split Manifest).
2. Mọi mô hình Branch A (4 kiến trúc) và Branch B đều đọc từ **cùng 1 nguồn manifest & split**, xuất ra cùng định dạng dự đoán chuẩn (`fold_predictions` với `(abs_start_s, raw_score, cal_score, alarm)`), và được chấm bởi **cùng 1 hàm đánh giá duy nhất (`shared evaluation harness`)**.
3. Mọi thử nghiệm thay đổi giao thức (ví dụ `128 Hz` vs `256 Hz`, `Focal Loss` vs `Huber`, `Adaptive SOP` train-only vs fixed `1800 s`) phải thực hiện dưới dạng **ablation có kiểm soát (chỉ đổi đúng 1 biến mỗi lần)**.

### 6. IMPACT
- Tạo ra một **bảng đối chuẩn khoa học sạch, tái lập được (`reproducible`) và đủ tiêu chuẩn phản biện độc lập** (ChatGPT review & hội đồng khoa học), chứng minh rạch ròi đâu là cải tiến thực từ kiến trúc (Branch A) và đâu là chi phí thực để đạt hệ thống thời gian thực nhân quả (Branch B).

### 7. VALIDATION
- Kiểm tra tự động trong Phase 02–06: mọi báo cáo đánh giá của Branch A và Branch B đều phải in kèm `dataset_fingerprint_sha256`, `split_manifest_sha256`, `contract_version`, `sph_s`, `sop_s`, và `git_commit`; từ chối mọi bảng so sánh có `fingerprint` không trùng khớp!

### 8. REFERENCES
- `Carmo et al. (2024)`, *Journal of Neurology* (`10.1007/s00415-024-12655-z`, `PMC11447137`, `JATS:Sec15` — Guidelines for seizure forecast standardization).
- `Andrade, Teixeira & Pinto (2024)`, *Frontiers in Neuroscience* (`10.3389/fnins.2024.1417748`, `PMC11284155`, `JATS:sec14`).
- `Cheng & Goldenholz (2025)`, *Current Opinion in Neurology* (`10.1097/WCO.0000000000001344`, `PMC11882366`, `PMC:HTML "Concerns and Limitations"`).
- `Alasade et al. (2026)`, *Cureus* (`10.7759/cureus.109989`, `PMC13318060`, `JATS:sec3`).
