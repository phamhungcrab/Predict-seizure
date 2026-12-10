# REVIEW_FOR_CHATGPT.md — Phản Biện Độc Lập & Tổng Hợp Kiểm Chứng Phase 01

> **Vai trò tác giả:** `lead-verifier` (Independent Integration Lead & Critical Reviewer)  
> **Nguyên tắc phản biện:** Mọi kết luận bên dưới đều dựa trên **chứng cứ trực tiếp** từ dòng code [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17), header nhị phân của đủ **42 file EDF thực tế** (`CHB-MIT / chb01`), kết quả thực thi `pytest` (`24/24` passed), microbenchmark CPU cục bộ, probe thực tế trên Google Colab CPU, và trích dẫn toàn văn đã xác minh qua Crossref/OpenAlex/NCBI/Europe PMC. **Tuyệt đối không báo cáo xuôi chiều**; mọi giả định chưa đủ sâu hoặc sai lệch (kể cả trong prompt/đề xuất trước đó của ChatGPT) đều được chỉ rõ bằng chứng cứ định lượng.  
> **Ranh giới thực nghiệm Phase 01:** `pipeline_3e_v17` (blob SHA `2f12a62c40518fa9da7c7af423e68a71f1c0493a`), `README.md`, `requirements.txt` được giữ nguyên chỉ-đọc (`VERIFIED`). Không mở GPU Colab và không chạy huấn luyện mô hình trong Phase 01; mọi nhận định về mức cải thiện `AUC`/`FAR`/`Sensitivity` trong tương lai đều được gắn thẻ `HYPOTHESIS` / `NEEDS_EXPERIMENT`.

---

## 1. ChatGPT đã nhận định đúng những vấn đề nào?

Các chẩn đoán cốt lõi sau đây của ChatGPT đã được **xác minh độc lập là ĐÚNG (`VERIFIED`)** bằng code, dữ liệu 42 EDF thực tế, kiểm thử tự động và tài liệu toàn văn:

1. **Rò rỉ tương lai do lọc zero-phase toàn bộ file EDF trước khi cắt cửa sổ (`LK-03`):**
   - *Chứng cứ:* [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L228-L229) gọi `raw.filter(0.5, 70.0)` + `raw.notch_filter([50, 60])` trên toàn bộ EDF 1 giờ trước khi `make_windows`. Thực nghiệm tổng hợp trong [test_future_dependency.py](file:///e:/Predict-seizure/tests/test_future_dependency.py) và [lookahead_synthetic_audit.json](file:///e:/Predict-seizure/artifacts/phase01/lookahead_synthetic_audit.json) chứng minh chuỗi MNE này rò rỉ chính xác **`1,690` mẫu (`6.6016 s`)** từ tương lai ($t \ge t_{\text{window\_end}}$) ngược vào cửa sổ hiện tại (`max_abs_diff = 235.5897 µV` ở tín hiệu thô; `6.3068` đơn vị z-score ở đầu vào mô hình sau hạ mẫu).
2. **Cấu trúc cắt cụt preictal của `chb01_21.edf` qua khoảng trống `243 s` và lệnh cấm `np.concatenate`:**
   - *Chứng cứ:* Cả binary EDF header (`07.11.76 06.45.20`, `2663 s` và `07.33.46`, `3600 s`) lẫn [chb01-summary.txt](file:///e:/Predict-seizure/EEG%20dataset/chb01/chb01-summary.txt#L135-L145) xác nhận khớp `0.0 s`: `chb01_20.edf` $\to$ **gap `243.0 s` (`4m 03s`)** $\to$ `chb01_21.edf` (cơn `chb01_evt_06` tại `327–420 s`). Tổng vùng `1800 s` phân rã chính xác thành **`1230 s (chb01_20) + 243 s (gap) + 327 s (chb01_21) = 1800 s`** ([CHB01_SEIZURE_COVERAGE.md](file:///e:/Predict-seizure/docs/phase01/CHB01_SEIZURE_COVERAGE.md)). Không được `np.concatenate` qua gap `243 s` (đồng thuận tuyệt đối với [Kuang et al. 2026](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md), `PMC13801241`, `JATS:sec2dot2`).
3. **Rò rỉ chuẩn hóa Entropy vào `inner_val` (`LK-02`):**
   - *Chứng cứ:* [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L1135-L1147) tách `tr_fit_unbal, inner_val = group_split_train_val(tr_idx, ...)` ở dòng `1135`, nhưng dòng `1147` lại truyền toàn bộ **`tr_idx`** (`tr_fit_unbal ∪ inner_val`) vào `compute_entropy_norm_stats(h5path, tr_idx)` (`calib_idx` và `te_idx` không bị dính).
4. **Rủi ro thiết kế của `Adaptive SOP` (`LK-01`) & tính không thể so sánh `AUC-PR` khi thay đổi `SOP`:**
   - *Chứng cứ:* [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L501-L504) gọi `select_adaptive_sop` trước khi chia LOSO trên cả file test; việc đổi `SOP` từ `600 s` sang `3000 s` thay đổi tỷ lệ lớp dương (base rate $\pi(H)$) gấp ~5 lần (`2.74% -> 13.37%`), khiến `AUC-PR` không thể so sánh trực tiếp giữa các fold/mô hình ([LABELING_AND_SPLIT_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/LABELING_AND_SPLIT_AUDIT.md)).
5. **Nút thắt lưu trữ 49 GB HDF5, nghẽn CPU `Sample Entropy` ($O(N^2)$), và giới hạn RAM Colab (`~12 GiB`):**
   - *Chứng cứ:* [CPU_GPU_RESOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/CPU_GPU_RESOURCE_AUDIT.md) xác minh trên 42 EDF thực tế (`N_valid = 28,887`): HDF5 `X + Xds` của `v17` phình tới **`48.82 GB` (`45.46 GiB`)** tại `C=22` (`28.39x` EDF gốc), `antropy.sample_entropy` tốn **`279.45 ms/window`** (`68.66%` thời gian entropy), và Google Colab live probe đo được chính xác **`12.67 GiB` tổng RAM (`11.71 GiB` khả dụng)**.
6. **Không bắt buộc hạ mẫu xuống `128 Hz` và xung đột Gamma `(30–70 Hz)` với Nyquist `64 Hz`:**
   - *Chứng cứ:* [SAMPLING_RATE_RESEARCH.md](file:///e:/Predict-seizure/docs/phase01/SAMPLING_RATE_RESEARCH.md) và [sampling_rate_freq_response.json](file:///e:/Predict-seizure/artifacts/phase01/sampling_rate_freq_response.json) chứng minh `decimate(..., q=2, ftype='fir')` làm mất **`33.42%`** năng lượng trắng `55–64 Hz` (`22.39%` tổng tổn thất Gamma không alias) đồng thời để **`8.92%`** năng lượng `64–70 Hz` gập phổ (`aliasing`) ngược vào `58–64 Hz`. Các nghiên cứu CHB-MIT 2024–2026 (`Andrade 2024`, `Lopes 2024`, `Meng 2025`, `Kuang 2026`, `Zhang 2026`) đều giữ nguyên **`256 Hz`**.
7. **Tách bạch 2 nhánh (Branch A offline vs Branch B causal `256 Hz`), Shared Data Contract v1.0, và chuẩn đánh giá sự kiện lâm sàng:**
   - *Chứng cứ:* [Andrade et al. 2024](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md) (`PMC11284155`, `JATS:T1/T2`) chứng minh trên CHB-MIT tỷ lệ bệnh nhân vượt mức ngẫu nhiên sụt từ **`100%` (`6/6`)** ở mức cửa sổ xuống còn **`16.7%` (`1/6`)** khi đánh giá theo chuỗi cảnh báo liên tục — xác nhận tuyệt đối sự cần thiết của `Event Sensitivity`, `FAR/h`, `TIW`, `Warning Time`, `Snyder (2008)` $p$-value và `Clopper–Pearson 95% CI`.
8. **Tính xác thực của cả 5 bài báo mở đầu (bao gồm `PMC13318060`):**
   - *Chứng cứ:* Tất cả 5 liên kết đều tồn tại thật, `0` retraction, đã đọc `FULL_TEXT_VERIFIED` qua JATS XML / PMC HTML (chi tiết `PMC13318060` tại Câu 3 bên dưới).

---

## 2. Nhận định nào chưa đầy đủ?

Nhiều nhận định trong đề bài/trao đổi ban đầu đúng hướng nhưng **chưa phản ánh hết quy mô thực tế** của vấn đề khi kiểm toán sâu trên 42 EDF và 1,390 dòng code:

1. **Vấn đề thiếu lịch sử preictal KHÔNG chỉ xảy ra ở `chb01_21.edf`:**
   - Ở `SOP = 1800 s`, có tới **`5 / 7` cơn** (`chb01_04` `1467 s`, `chb01_15` `1732 s`, `chb01_16` `1015 s`, `chb01_18` `1720 s`, `chb01_21` `327 s`) thiếu lịch sử nội-file (`A0`), làm mất **`496` cửa sổ early-warning (`+26.35%`)** bị gán nhầm thành `y = 0` ở các file liền trước! Ở `SOP = 2400 s` là **`6 / 7`** cơn, và ở `SOP = 3000 s` là **`7 / 7` (100%)** cơn!
2. **Sự ghép cụm liên-cơn (`Inter-Seizure Clustering`) và xung đột post-ictal ở `SOP >= 2400 s`:**
   - `chb01_03 -> chb01_04` chỉ cách nhau **`2,039 s` (`33m 59s`)** từ offset cơn 1 tới onset cơn 2; `chb01_15 -> chb01_16` cách nhau **`2,850 s` (`47m 30s`)**. Do đó:
     - Ở `SOP = 1800 s`, `chb01_03.edf` đồng thời chứa cơn 1 VÀ `325 s` preictal của cơn 2; `chb01_15.edf` chứa cơn 3 VÀ `778 s` preictal của cơn 4!
     - Khi gom nhóm phụ thuộc nguyên-file (`A1` Union-Find) để chống rò rỉ tuyệt đối, 7 cơn bị gộp xuống còn **5 fold độc lập** (`{evt_01, evt_02}` và `{evt_03, evt_04}` hợp nhất).
     - Ở `SOP = 2400 s / 3000 s`, vùng preictal của `evt_02` (và `evt_04` ở `3000 s`) **đâm thẳng vào vùng `postictal`/`ictal` của cơn trước**, không thể đạt phủ 100% về mặt vật lý!
3. **`Adaptive SOP` không chỉ có rủi ro `LK-01` — nó đang là DEAD CODE 100% trên `chb01`:**
   - Dòng `310` của [pipeline_3e_v17](file:///e:/Predict-seizure/pipeline_3e_v17#L310) loại trừ vùng `[s0 - 3000, s1 + 3120]` ($\ge 6,120\text{ s}$) bên trong từng file dài tối đa `3,600 s`! Kết quả: số cửa sổ baseline trên 7 file cơn là **`[0, 0, 0, 0, 0, 12, 0]`**, tất cả đều `< 30` (`adaptive_sop_min_baseline`), khiến `select_adaptive_sop` **fallback 7/7 = 100% về `1800 s`** ([LABELING_AND_SPLIT_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/LABELING_AND_SPLIT_AUDIT.md#L63-L76)).
4. **Lệch pha 4 chiều giữa `pipeline_3e_v17`, lịch sử Git (`v16`), `README.md`, và `DOCX`:**
   - `README.md` dừng ở **`3E v4`** (ghi nhầm `~200K` tham số, `threshold_mode="relative"`, Platt trên raw score).
   - `pipeline_3e_v17` thực tế có **`71,937` tham số** (`C=22`), `learn_then_test`, Platt trên logit, và commit `61eb583` (`v16 -> v17`) đã vô tình **xóa mất** `auc_pr_std`, `warn_time_mean_s`, `fold_details`, `sph_s` khỏi `summary_{patient}.json` ([SOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/SOURCE_AUDIT.md#L25-L40)).
   - **Quan trọng nhất:** Khớp toán học đến 3 chữ số thập phân chứng minh toàn bộ Bảng 4.1 & 4.2 của tài liệu `DOCX` (`FAR = 0.410/h`, từng fold `[0.239, 0.000, 0.288, 0.273, 0.867, 1.328, 0.000]`) được chạy trên **tập con `29` file EDF (`chb01_01..30`, `24.4083 h` interictal, `10 FA`)**, KHÔNG phải đủ 42 EDF (`37.3903 h`)!
5. **Cần phân biệt rạch ròi 3 chế độ nhân quả (`Case 1` vs `Case 2` vs `Case 3`) và cơ chế thực tế của `scipy.signal.decimate`:**
   - `Case 1` (lọc MNE toàn EDF: rò `6.6016 s` ra ngoài `window_end`) **bị cấm ở cả Branch A lẫn Branch B**; `Case 2` (lọc trong buffer `[t, t+10s)` đã thu thập: `0.0` rò ra ngoài `window_end`, nhưng phi nhân quả `9.0 s` bên trong cửa sổ) chỉ được phép ở Branch A offline; `Case 3` (`sosfilt(..., zi=...)`: `0.0` tuyệt đối cả trong lẫn ngoài) bắt buộc cho Branch B.
   - Đọc trực tiếp mã nguồn `scipy 1.18.1` xác minh `decimate(..., ftype='fir', zero_phase=True)` gọi **`resample_poly` 1 lượt với bộ lọc Hamming 41-tap** (`half_len=20` mẫu = `78.125 ms`, `-6.01 dB` tại `64 Hz`), chứ không chạy `filtfilt` 2 lượt.
6. **Bất đối xứng phần cứng cục bộ vs Colab và cơ chế Google Drive Mount:**
   - Máy cục bộ thực chất có GPU vật lý `GTX 1650 Ti` (`4096 MiB`), nhưng TensorFlow $\ge 2.11$ đã **bỏ hỗ trợ CUDA trên Windows gốc** và `.venv` cài `torch 2.9.1+cpu` -> cục bộ đang chạy 100% CPU (nhưng có tới **8 nhân / 16 luồng** `i7-10870H` + `31.84 GiB` RAM). Ngược lại, Google Colab chỉ có **2 vCPU**, `11.71 GiB` RAM khả dụng, và **không cài sẵn `mne`, `antropy`, `zarr`**.
   - `colab drivemount` yêu cầu xác nhận trình duyệt tương tác (`STATUS: READY_WITH_INTERACTIVE_USER_CONSENT`), không mount ngầm tự động hoàn toàn.

---

## 3. Nhận định nào sai?

Các giả định/nhận định sau đây đã bị **chứng cứ thực nghiệm bác bỏ (`VERIFIED`)**:

| # | Giả định / Nhận định sai hoặc dễ gây hiểu nhầm | Thực tế đã kiểm chứng (`VERIFIED`) | Chứng cứ trực tiếp |
|---:|---|---|---|
| 1 | **Xem `C = 23` là số kênh đầu vào chuẩn sau deduplication (hoặc chưa rõ `T8-P8` có trùng dữ liệu hay không)** | **`T8-P8-0` (Ch 15) và `T8-P8-1` (Ch 23) giống nhau từng bit `int16`** trên cả 42 file (`37,372,928` mẫu, `max_abs_diff = 0 LSB = 0.0 uV`, `r = 1.0`). Hơn nữa `pipeline_3e_v17:L217-226` vốn đã xóa `T8-P8-1` nên số kênh chuẩn thực tế là **`C = 22`** (model có **`71,937`** tham số, KHÔNG phải `~200K` như `README.md` viết). | [chb01_duplicate_channels_t8_p8.json](file:///e:/Predict-seizure/artifacts/phase01/chb01_duplicate_channels_t8_p8.json); [DATASET_INTEGRITY_REPORT.md](file:///e:/Predict-seizure/docs/phase01/DATASET_INTEGRITY_REPORT.md#L133-L152) |
| 2 | **Nghi ngờ các số thứ tự `chb01_28, 35, 44, 45` có thể là file bị tải thiếu** | **Sai.** Danh sách chính thức `RECORDS` từ PhysioNet xác nhận 4 chỉ số này **không tồn tại trên nguồn gốc** (ứng với các khoảng ngắt máy ghi `47 s`, `10,197 s`, `7,222 s`). Tập `chb01` hoàn chỉnh 100% gồm đúng **42 file EDF** (`upstream_sha256_all_matched = true`). | `EEG dataset/RECORDS`; [DATASET_INTEGRITY_REPORT.md](file:///e:/Predict-seizure/docs/phase01/DATASET_INTEGRITY_REPORT.md#L38-L44) |
| 3 | **Dùng bảng số liệu DOCX (`FAR = 0.410/h`, `AUC-PR = 0.272`, `Sens = 71.4%`) làm baseline trực tiếp cho tập 42 EDF** | **Sai phương pháp luận.** Tái hiện công thức `generate_loso_folds` chứng minh DOCX chạy trên **29 EDF (`24.4083 h`)**, trong khi đủ 42 EDF có **`37.3903 h`** interictal (`+53.2%` giờ nền, thay đổi cả mẫu số `FAR/h` lẫn tỷ lệ lớp dương `AUC-PR`). Không thể so ngang mà phải chạy lại baseline trên cùng 42 EDF ở Phase 02. | [SOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/SOURCE_AUDIT.md#L42-L58) |
| 4 | **Cho rằng `pipeline_3e_v17` (`v16/v17`) đã sạch lỗi ở hàm loss, voter, calibration và chỉ cần nâng cấp kiến trúc / dữ liệu** | **Sai nghiêm trọng.** Kiểm toán mã nguồn chứng minh `v17` vẫn còn đồng thời các bug toán học nghiêm trọng: `asymmetric_focal_huber_loss` broadcast thành ma trận **`(B, B)`** (`L717-721`), `DualThresholdVoter` dùng chung `thr_on` ở thang score và thang Firing Power (`L777, L812`), `metrics_one_file` tính đúp FA+TP (`L846`), `fit_platt_scaling` thiếu kiểm tra hệ số dương (`L924`), `group_split_train_val` sụp đổ trên bệnh nhân 3 cơn (`L1092`). | [SOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/SOURCE_AUDIT.md#L130-L171); [TEST_RESULTS.md](file:///e:/Predict-seizure/docs/phase01/TEST_RESULTS.md#L150-L162) |
| 5 | **Nghi ngờ `PMC13318060` có thể là PMCID bịa/không tồn tại** | **Không đúng — `PMC13318060` TỒN TẠI THẬT (`FULL_TEXT_VERIFIED`).** Tìm kiếm web thông thường bỏ sót do bài mới đăng tháng 5/2026 (`PMC live 2026-07-01`), nhưng NCBI E-utilities và Europe PMC trả `HTTP 200` (`109 KB` JATS XML): *Alasade et al. (2026)*, *Cureus* 18(5):e109989 (`DOI: 10.7759/cureus.109989`, `PMID: 42382867`). Tuy nhiên, cần hạ trọng số tham khảo vì bài chưa đăng ký PROSPERO và đăng trên *Cureus* không có meta-analysis. | [RESEARCH_REFERENCES.md](file:///e:/Predict-seizure/docs/phase01/RESEARCH_REFERENCES.md#L24-L33) |
| 6 | **Kỳ vọng đặt `AUC-PR >= 0.50` như điều kiện đạt đơn giản trên 42 EDF** | **Cần hiệu chỉnh kỳ vọng khoa học.** Trên đủ 42 EDF (`40.55 h`), tỷ lệ cửa sổ dương chỉ là **`6.81%` (`A0`) / `8.52%` (`A1`)** (ngẫu nhiên `AUC-PR = 0.068–0.085`). Mức `0.50` tương đương gấp **6–7 lần mức ngẫu nhiên** trên EEG da đầu nhi khoa — nên xem là *stretch target*, còn tiêu chí quyết định lâm sàng phải là `Event Sensitivity >= 6/7`, `FAR <= 0.50/h`, `TIW`, `Warning Time >= 120 s` và **`Snyder (2008)` $p < 0.05$**. | [PROJECT_SPEC.md](file:///e:/Predict-seizure/PROJECT_SPEC.md#L46-L58); [CHB01_SEIZURE_COVERAGE.md](file:///e:/Predict-seizure/docs/phase01/CHB01_SEIZURE_COVERAGE.md#L126-L133) |
| 7 | **Giả định có thể nạp `load_split_to_memory` ở `256 Hz` multiband hoặc chạy tiền xử lý entropy trên Colab** | **Sai — gây sập OOM / lãng phí quota.** Nạp `~45%` tập `X` `256 Hz` 5 băng tần tốn **`15.25 GiB` RAM** (`C=22`), vượt trần `11.71 GiB` khả dụng của Colab (**HARD OOM CRASH**). Chạy entropy trên Colab 2 vCPU tốn ~2 giờ với GPU 0% tải. | [CPU_GPU_RESOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/CPU_GPU_RESOURCE_AUDIT.md#L199-L210) |

---

## 4. Có phát hiện vấn đề mới ngoài danh sách không?

**CÓ — 11 phát hiện mới có chứng cứ định lượng (`VERIFIED`) chưa nằm trong danh sách ban đầu:**

1. **`AUD-20` (Nghiêm trọng nhất) — Lỗi Broadcast Ma Trận `(B, B)` trong `asymmetric_focal_huber_loss` (`L714-723`):**
   - `tf.keras.losses.huber(y_true, y_pred)` tự rút gọn trục cuối về shape `(B,)`, trong khi `focal_w` và `asym_w` giữ shape `(B, 1)` (hoặc `(B, B)` nếu `y_true` là 1D `(B,)` từ `TensorSpec((None,))` tại `L1154`!). Phép nhân `asym_w * focal_w * h` biến thành **tích ngoài `(64, 64)` (`4,096` phần tử)**: $\mathcal{L}_{\text{buggy}} = (\frac{1}{B}\sum_i w_i)(\frac{1}{B}\sum_j h_j)$, tách rời hoàn toàn trọng số phạt FN của mẫu $i$ khỏi tổn thất Huber của chính mẫu $i$! Đã tái hiện thực tế trên `TensorFlow 2.21.0` (`0.038541` vs giá trị đúng `0.066778`, sai lệch `42.3%`).
2. **Phát hiện sinh lý–montage mới trên 42 EDF: Cặp đảo cực tuyệt đối `T7-P7` (Ch 3) vs `P7-T7` (Ch 19):**
   - Kiểm tra cả `37,372,928` mẫu trên 42 file xác nhận **`Pearson r(T7-P7, P7-T7) = -1.0000000000`**, $\max |d_{\text{T7-P7}} + d_{\text{P7-T7}}| = 1\text{ LSB}$ (`0.390720 µV`, do làm tròn bù-2 12-bit)! Nghĩa là ngay cả sau khi xóa `T8-P8-1` (`23 -> 22` kênh), **hạng tuyến tính thực tế (effective rank) của tensor 22 kênh chỉ là `21`**! Mọi thuật toán hiệp phương sai/CSP/Riemannian đều cần regularization ($\Sigma + \lambda I$).
3. **`AUD-13` — `select_adaptive_sop` (`L310`) là dead code 100% trên `chb01`:**
   - Do trừ và cộng đồng thời `max_cand = 3000 s` quanh cơn trong file `3600 s`, số cửa sổ nền còn lại trên 7 file là `[0, 0, 0, 0, 0, 12, 0] < 30` $\implies$ **100% rơi về `1800 s`**.
4. **`AUD-22` — Lỗi ghép thang đo kép & xung giả warm-up trong `DualThresholdVoter` (`L756-820`):**
   - Dùng đúng một biến `thr_on` (thang xác suất score) cho cả `scores >= thr_on` (`L777`) lẫn `fp[i] >= thr_on` (tỷ lệ cửa sổ trong `60 s`, `L812`) và so sánh `fp[i] < thr_off` (`L815`). Khi `thr_on` thấp (ví dụ `0.08`), chỉ `1/12 = 0.0833` cửa sổ nhiễu đã kích hoạt báo động, phá hủy hoàn toàn tác dụng làm mượt `60 s`! Ngoài ra ở `i = seg_start`, mẫu số `i - s + 1 = 1` gây xung `fp[0] = 1.0` ngay lập tức; phép kiểm gap `(t[i] - t[i-1]) > 7.5` chỉ kiểm tra 1 chiều.
5. **`AUD-23` — Lỗi tính điểm lâm sàng kép (FA + TP miễn phí) và gộp nhầm FA trong `metrics_one_file` (`L843-864`):**
   - Báo động giả khởi phát ở vùng interictal rồi kéo dài qua ranh giới `onset - SOP` được `L846` tính là **`TP` hợp lệ** (với Warning Time phóng đại) đồng thời vẫn bị đếm là FA; và `voter.count_episodes(alarm[inter_mask])` (`L863`) nối liền đoạn interictal trước và sau cơn thành 1 mảng, có thể gộp nhầm 2 FA tách biệt thành 1! Đồng thời thiếu hoàn toàn `TIW`, `Snyder (2008)` $p$-value và `Clopper–Pearson 95% CI`.
6. **`AUD-24` — `fit_platt_scaling` (`L910-936`) không có khóa hệ số dương (`lr.coef_[0,0] > 0`) và dùng chung `calib_idx` với LTT (`L1205, L1217`):**
   - Nếu 1 fold có `val` AUC `< 0.5`, LogisticRegression học hệ số âm và **đảo ngược 100% dự đoán trên tập test**! Ngoài ra, chạy Platt rồi chạy LTT trên đúng cùng mảng `pred_val` vi phạm tính độc lập ngoài mẫu của LTT.
7. **`AUD-27` — Lời giải cho sự cố sụp đổ `chb02` trong DOCX §5.3 (`group_split_train_val`, `L1092`):**
   - Với bệnh nhân có 3 cơn (`chb02`), `test` và `val` lấy 2 file cơn, `tr_idx` chỉ còn đúng 1 file cơn. Dòng `1092` (`if len(files) <= 1: return []`) đẩy **`0` cửa sổ preictal** vào `inner_val`! `EarlyStopping(monitor="val_loss")` chỉ tối ưu nhãn thuần `y = 0`, ép mô hình dự đoán về `0` và dừng sớm ngay lập tức!
8. **`AUD-06` — Notch thừa `50 Hz` trên dữ liệu Mỹ `60 Hz` (`CHB-MIT`):**
   - Khoét rãnh `-56.01 dB` vô ích tại `50 Hz` giữa dải Gamma (`4.65%` tổn thất năng lượng Gamma trắng) và làm bước lọc notch MNE chậm hơn **`3.83x`** (`29.22` vs `7.64 ms/win`).
9. **Thảm họa HDF5 Auto-Chunking (`chunks=True -> (64, 1, 2, 320)`) & Bão Spawn `ProcessPoolExecutor` trên Windows:**
   - `chunks=True` tại `L473` xé mỗi cửa sổ thành `440` chunk con trải trên `64` hàng, làm đọc ngẫu nhiên chậm **`8.90x`** (`49.08` vs `5.51 ms/win`).
   - `compute_entropy_batch` (`L402`) mở/đóng `ProcessPoolExecutor` **42 lần (mỗi EDF 1 lần)**; trên Windows (`spawn`), mỗi worker phải import lại `tensorflow` đầu file (`14.3 s` cold spawn đo được $\implies$ ~15–25 phút chết cứng vô ích!).
10. **Bằng chứng pháp y tập con 29 EDF của DOCX & sự thoái hóa JSON ở commit `61eb583`:**
    - Đã chứng minh DOCX chạy trên `chb01_01..30` (`29` EDFs) và `61eb583` làm mất `auc_pr_std`, `warn_time_mean_s`, `fold_details`, `sph_s`.
11. **`AUD-05, AUD-07, AUD-17, AUD-18`:** `Config.__post_init__` (`L158`) ghi đè vô điều kiện `output_dir`; `_hdf5_is_complete` (`L1371`) không kiểm tra hash cấu hình; nhãn SPH `0 <= tts < 60s` được gán urgency cao nhất (`0.953–0.985`) nhưng bị phạt `FN_late`; augmentation chỉ biến đổi `Xt` (`np.roll`, đảo dấu) mà **không cập nhật `Et`** gây lệch pha giữa hai nhánh đầu vào!

---

## 5. Có giải pháp tốt hơn đề xuất của ChatGPT không?

**CÓ — 5 cải tiến kiến trúc vượt trội hơn so với cách làm tuyến tính ban đầu:**

1. **Một Kho Lưu Trữ Chung Duy Nhất `3.31 GB` (thay vì tách cache nặng cho từng nhánh/từng mô hình):**
   - Lưu **42 shard liên tục broadband `float32` thô đã chuẩn hóa 22 kênh $\mu\text{V}$** (`3.2888 GB` / `3.0630 GiB`) + bảng entropy tính sẵn một lần (`7.63 MB`) + bảng log-band-power trước Z-score (`12.71 MB` để khắc phục `LK-05`) + manifest chỉ mục cửa sổ (`1.85 MB`) = **`3.31 GB` (`3.08 GiB`)** — nhỏ hơn **`14.8x`** so với `v17` (`48.82 GB`)!
   - Vì lưu tín hiệu thô liên tục theo từng file (chưa lọc zero-phase toàn file), **một kho shard duy nhất** phục vụ đồng thời cả **Branch A** (lọc cục bộ trong cửa sổ `Case 2` / STFT / 5-band vector hóa trên GPU) lẫn **Branch B** (lọc nhân quả có trạng thái `sosfilt(..., zi=...)` `Case 3`), loại bỏ hoàn toàn `Case 1` lookahead (`LK-03`) lẫn rủi ro nhân đôi dung lượng đĩa!
2. **Thay thế hoàn toàn bước hạ mẫu `128 Hz` (và `200 Hz`) bằng Strided `Conv1D` / Patch Embedding trên native `256 Hz`:**
   - Dùng `Conv1D(stride=4)` ở tầng đầu hoặc `Patch Embedding (P=32)` cho ViT trên đầu vào `256 Hz` (`2,560` mẫu) giữ nguyên nút cổ chai **`80` bước thời gian** và đúng **`71,937` tham số** như baseline `128 Hz`, nhưng đạt **`0%` aliasing Gamma** và **`0 ms` độ trễ lọc hạ mẫu** ([SAMPLING_RATE_RESEARCH.md](file:///e:/Predict-seizure/docs/phase01/SAMPLING_RATE_RESEARCH.md#L136-L152)).
3. **Phân vai Tính toán Bất đối xứng (Local 8C/16T CPU $\to$ Drive/Upload $\to$ Colab GPU):**
   - Tính entropy `SE/SPE/PE` một lần duy nhất trên máy cục bộ (`i7-10870H`, 1 pool bền vững 8 worker **không import TensorFlow**, thay `ant.spectral_entropy` bằng `np.fft.rfft` vector hóa rút từ `117.9 ms` xuống `< 1.5 ms/win`) mất chỉ `~15–20 phút` một lần rồi tái sử dụng cho toàn bộ `28+` lượt huấn luyện trên Colab GPU (`0` phút GPU bị đốt vào tiền xử lý!).
4. **Sửa triệt để Loss + Class Imbalance + Calibration + Voter đồng bộ:**
   - Sửa lỗi broadcast `(B, B)` về phép toán phần tử 1D `(B,)` và so sánh với **Focal / Class-Balanced Loss** trên toàn bộ đa dạng interictal (theo `Meng et al. 2025`, `PMC12723167`, thay vì vứt bỏ tĩnh 80–90% interictal ngay từ đầu fold).
   - Bảo toàn bối cảnh sinh lý chậm (`LK-05`) bằng vector 5-band log-power chuẩn hóa theo `fit_train` (`440 B/window`).
   - Tách riêng ngưỡng score $\theta_{\text{score}}$ khỏi cặp ngưỡng hysteresis Firing Power $(\tau_{\text{on}}, \tau_{\text{off}})$ + bỏ xung warm-up `fp[0]=1.0` + chấm `TP` chặt theo **thời điểm khởi phát đợt cảnh báo (alarm onset)** (`LK-07`), kết hợp **Temperature Scaling / Platt có khóa hệ số dương** + **LTT hiệu chỉnh $n_{\text{eff}}$ theo khối** (`LK-06`).
5. **Chế độ kiểm chứng kép cho `A1` (`5-fold` nguyên-file + `7-fold` che đuôi spillover):**
   - Giải quyết triệt để mâu thuẫn giữa số lượng fold (`7` vs `5`) và độ sạch liên-cơn (xem Câu 10 & Câu 15).

---

## 6. Dataset thực tế có đủ và hợp lệ không?

**ĐỦ 100% VÀ HỢP LỆ TUYỆT ĐỐI (`VERIFIED` trên đĩa cục bộ):**

- **Đủ 42 / 42 file EDF chính thức** của `chb01` (`chb01_01..27`, `29..34`, `36..43`, `46`; xác nhận `28, 35, 44, 45` không tồn tại trong `RECORDS` của PhysioNet) + **7 / 7 file chú thích nhị phân `.edf.seizures`** + `RECORDS`, `RECORDS-WITH-SEIZURES`, `SHA256SUMS.txt`.
- **Khớp mật mã 100% với PhysioNet gốc (`upstream_sha256_all_matched = true`):** Toàn bộ `42/42` file EDF và `7/7` file `.edf.seizures` khớp SHA-256 từng byte với `https://physionet.org/files/chbmit/1.0.0/SHA256SUMS.txt` (`ANNOTATORS` và `chb01-summary.txt` khớp 100% sau chuẩn hóa LF vì Git Windows lưu CRLF và được giữ nguyên bất biến trên đĩa).
- **Dataset Fingerprint chuẩn (SHA-256):** `97d2c234f677a2bde9b758b39e151956ff92eb6fd1582dc24b445f133d61b957`.
- **Toàn vẹn nhị phân & đồng hồ:** Tổng dung lượng chính xác **`1,719,412,736` bytes** (`1.719413 GB` / `1.601328 GiB`), `0` file cắt cụt byte, đồng bộ tần số lấy mẫu **`256.0 Hz`** trên 42/42 file, `37,372,928` mẫu/kênh, **`145,988.0 s` (`40.5522 h`)** ghi thực tế trên trục thời gian **`163,977.0 s` (`45.5492 h`)** (`17,989.0 s` tổng khoảng trống, `0` chồng lấn thời gian), độ lệch giữa binary EDF header và `chb01-summary.txt` = **`0.0 s`** trên cả 42 file, `7` sự kiện cơn khớp chính xác tới từng mẫu (`0.000000 s`) giữa `.edf.seizures` và `chb01-summary.txt`.
- *Chứng cứ thực thi:* [DATASET_INTEGRITY_REPORT.md](file:///e:/Predict-seizure/docs/phase01/DATASET_INTEGRITY_REPORT.md), `python scripts/validate_manifest.py` trả `ok: true` (`42 / 42` EDF verified).

---

## 7. File 21 (`chb01_21.edf`) nên được xử lý thế nào?

**Giải phẫu đã kiểm chứng (`VERIFIED` từ cả binary EDF header và `chb01-summary.txt:L135-145`):**
- `chb01_20.edf` (`chb01_rec_020`): `06:45:20 – 07:29:43`, dài **`2,663.0 s`** (`681,728` mẫu/kênh, `0` cơn).
- **Khoảng trống vật lý (recording gap):** `07:29:43 – 07:33:46` = **`243.0 s` (`4m 03s`)**.
- `chb01_21.edf` (`chb01_rec_021`): `07:33:46 – 08:33:46`, dài `3,600.0 s`, cơn `chb01_evt_06` tại **`327–420 s`** (`07:39:13 – 07:40:46`, dài `93 s`).
- **Đẳng thức chính xác ở `SOP = 1800 s`:**
  $$\underbrace{1,230.0\text{ s}}_{\texttt{chb01\_20.edf}\;[1433..2663]} + \underbrace{243.0\text{ s}}_{\text{Gap vật lý}} + \underbrace{327.0\text{ s}}_{\texttt{chb01\_21.edf}\;[0..327]} = \mathbf{1,800.0\text{ s}}$$

**Quy trình xử lý chuẩn bắt buộc (Protocol `A1`):**
1. **KHÔNG `np.concatenate` và KHÔNG nội suy tín hiệu qua khoảng trống `243 s`:** Xử lý tín hiệu và cắt cửa sổ `10 s / 5 s` hoàn toàn độc lập trong `chb01_20.edf` và trong `chb01_21.edf` (0 cửa sổ vắt ngang mối nối).
2. **Gán nhãn theo đồng hồ liên tục toàn bệnh nhân (`patient_onset_s = 71,779.0 s`):** Tính `TTS = 71,779.0 - window_patient_end_s`. Phần đuôi `[1433 s, 2663 s]` của `chb01_20.edf` được khôi phục đúng nhãn **`246` cửa sổ early-warning** (`TTS ∈ [248 s, 1799 s]`), nâng độ phủ early-warning của `chb01_evt_06` từ **`52` cửa sổ (`14.9%`, `A0`) lên `298` cửa sổ (`85.4%`, `A1`, tăng `+473%`)**, đồng thời ghi tường minh `unobserved_gap_s = 243.0 s`.
3. **Gắn kết nguyên khối trong chia tập LOSO (`chb01_A1_grp_04`):** Luôn giữ `{chb01_20.edf, chb01_21.edf}` cùng một vai trò (`outer_test` hoặc `fit_train` hoặc `calibration`), triệt tiêu hoàn toàn lỗi `A0` đẩy `chb01_20.edf` (chứa `246` cửa sổ preictal thật!) vào `TRAIN` với nhãn `y = 0`.
4. **Reset mọi trạng thái streaming tại khoảng trống `243 s`:** Reset bộ lọc `sosfilt(zi)`, bộ đếm `Firing Power`, và bộ đếm `Refractory` khi chuyển từ `chb01_20.edf` sang `chb01_21.edf` (vì `243 s > 1.5 * step_s`).

---

## 8. Có vấn đề tương tự ở các event khác không?

**CÓ — mang tính hệ thống trên `5 / 7` cơn ở `SOP = 1800 s`, `6 / 7` cơn ở `2400 s`, và `7 / 7` cơn ở `3000 s` (`VERIFIED` trong [CHB01_SEIZURE_COVERAGE.md](file:///e:/Predict-seizure/docs/phase01/CHB01_SEIZURE_COVERAGE.md) & `scripts/inspect_events.py`):**

| Event ID | EDF File | Onset–Offset (Dur) | Gap trước file | ISI từ cơn trước | `A0` EW (`1800s`) | `A1` EW (`1800s`) | Tràn sang file trước (`1800s`) | Cảnh báo xung đột `SOP = 2400 / 3000s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `chb01_evt_01` | `chb01_03.edf` | `2996–3036` (`40s`) | `7s` | — | `348` | `348` | Không (`0s`) | Thiếu `4s` ở `3000s` (tràn vào `chb01_02` qua gap `7s`) |
| `chb01_evt_02` | `chb01_04.edf` | `1467–1494` (`27s`) | `8s` | **`2,039s` (`34.0m`)** | **`280` (`80.2%`)** | **`346` (`99.1%`)** | **`325s`** trong `chb01_03` (`+66` win) | **XUNG ĐỘT postictal/ictal `evt_01` ở `2400s` & `3000s`** (trần vật lý `367` win) |
| `chb01_evt_03` | `chb01_15.edf` | `1732–1772` (`40s`) | `7s` | `39,930s` (`11.1h`) | **`333` (`95.4%`)** | **`346` (`99.1%`)** | **`61s`** trong `chb01_14` (`+13` win) | Không xung đột (`chb01_14` thuần interictal) |
| `chb01_evt_04` | `chb01_16.edf` | `1015–1066` (`51s`) | `7s` | **`2,850s` (`47.5m`)** | **`190` (`54.4%`)** | **`346` (`99.1%`)** | **`778s`** trong `chb01_15` (`+156` win) | **XUNG ĐỘT postictal/ictal `evt_03` ở `3000s`** (trần `530` win) |
| `chb01_evt_05` | `chb01_18.edf` | `1720–1810` (`90s`) | `7s` | `7,869s` (`2.19h`) | **`331` (`94.8%`)** | **`346` (`99.1%`)** | **`73s`** trong `chb01_17` (`+15` win) | Không xung đột (`chb01_17` thuần interictal) |
| `chb01_evt_06` | `chb01_21.edf` | `327–420` (`93s`) | **`243s`** | `8,637s` (`2.40h`) | **`52` (`14.9%`)** | **`298` (`85.4%`)** | **`1,230s`** trong `chb01_20` (`+246` win) | Ngay cả `SOP = 600s` đã tràn `30s` sang `chb01_20`! |
| `chb01_evt_07` | `chb01_26.edf` | `1862–1963` (`101s`) | `8s` | `19,478s` (`5.41h`) | `348` | `348` | Không (`0s`) | Tràn `530s` / `1,130s` vào `chb01_25` ở `2400s` / `3000s` |

- **Tổng kết số lượng cửa sổ bị gán sai `y = 0` trong `A0` (được `A1` khôi phục):** `+6` (`600s`), `+66` (`900s`), `+162` (`1200s`), **`+496` (`1800s`)**, `+1,104` (`2400s`), **`+1,648` (`3000s`)**!
- **Lưu ý bổ sung về `chb01_15` và `chb01_18`:** Cả 2 cơn bị bỏ sót trong lịch sử DOCX (`Fold 3` và `Fold 5`) đều rơi vào khung giờ ngủ đêm (`01:44 AM`, `04:45 AM`) VÀ đều bị tràn nhẹ preictal sang file trước (`61 s` vào `chb01_14`, `73 s` vào `chb01_17`), còn `chb01_15` đồng thời bị `778 s` preictal của `chb01_16` ở phần đuôi bị gán sai `y = 0` ngay trong chính file `chb01_15.edf`!

---

## 9. Channel mapping có cần thay đổi không?

**CÓ — cần nâng cấp từ regex bỏ trùng ngầm của `v17` sang `ChannelMappingSpec` tường minh (`chb01_22ch_256hz_ed54ec80`):**

1. **Giữ `C = 22` kênh chuẩn cho `chb01` (xác minh thực nghiệm trên đủ 42 EDF):**
   - `T8-P8-0` (Ch 15) và `T8-P8-1` (Ch 23) **trùng nhau 100% từng bit `int16`** trên toàn bộ `37,372,928` mẫu (`max_abs_diff = 0.0 uV`, `r = 1.0`). Xóa `T8-P8-1` giảm `4.35%` dung lượng/RAM/FLOPs với tổn thất thông tin vật lý bằng `0`.
2. **Bắt buộc thay `re.sub(r"-\d+$", "", ch)` (`L220`) bằng ánh xạ chuẩn có sắp xếp thứ tự (`src/data/channels.py`):**
   - Trong `chb01`, may mắn là 42/42 file có cùng đúng 1 thứ tự kênh và `0` kênh phụ (`ECG/VNS/-`). Nhưng trên các bệnh nhân `CHB-MIT` khác (`chb02..chb24`), thứ tự kênh đảo lộn giữa các EDF và xuất hiện kênh `ECG`, `VNS`, `-`, `.`. `apply_channel_mapping()` ép thứ tự kênh cố định, kiểm tra chuyển đổi `Volts -> uV (* 1e6)`, loại kênh phụ, và báo lỗi `ChannelMappingError` ngay nếu thiếu kênh bắt buộc (`5/5` tests passed trong [test_channel_mapping.py](file:///e:/Predict-seizure/tests/test_channel_mapping.py)).
3. **Ghi nhận và xử lý hạng hiệu dụng `21` do cặp đảo cực `T7-P7` (Ch 3) vs `P7-T7` (Ch 19):**
   - Khuyến nghị giữ cả hai trong `C = 22` để khớp parity 1:1 với `pipeline_3e_v17` và tính đối xứng mạch điện cực trong Phase 02, áp dụng shrinkage $\Sigma + \lambda I$ cho mọi đặc trưng hiệp phương sai, và thử nghiệm ablation `C = 21` (bỏ `P7-T7`) ở Phase 03.

---

## 10. LOSO hiện tại có đảm bảo independence không?

**KHÔNG (`VERIFIED`).** Dù `generate_loso_folds` (`L1027-1069`) giữ được tính rời nhau theo `file_id` thuần túy giữa `train_fids`, `calib_fids_all`, `test_fids_all` bên trong mỗi fold, **tính độc lập khoa học (event & statistical independence) vẫn bị phá vỡ ở 4 điểm đã chứng minh**:

1. **Rò rỉ tràn preictal liên-file (`LK-04`, nghiêm trọng nhất):** Khi chạy lại `generate_loso_folds` trên 42 EDF (và cả 29 EDF), ở **`5 / 7` fold (`Folds 2, 3, 4, 5, 6`)**, file EDF liền trước chứa `61–1,230 s` preictal thật của chính cơn đang nằm trong `outer_test` (`chb01_03, 14, 15, 17, 20`) lại bị đưa vào **`TRAIN` với nhãn `y = 0`**! Mô hình bị huấn luyện ngược để dự đoán `0.0` trên tín hiệu tiền cơn diễn ra chỉ vài phút trước cơn kiểm tra.
2. **Tương quan cụm cơn cách nhau `< 1 giờ`:** `evt_01` (`chb01_03`) $\to$ `evt_02` (`chb01_04`) chỉ cách `34.0 phút` và chia sẻ chung file `chb01_03.edf`; `evt_03` (`chb01_15`) $\to$ `evt_04` (`chb01_16`) cách `47.5 phút` và chia sẻ chung file `chb01_15.edf`.
   - Khi áp dụng **Protocol `A1` Union-Find nguyên-file** ([chb01_split_manifest_A1.json](file:///e:/Predict-seizure/artifacts/phase01/chb01_split_manifest_A1.json)), 7 cơn tự động gộp thành **5 fold hoàn toàn độc lập về cụm sự kiện** (`0` lỗi qua `validate_split_manifest`), mọi cơn đều được kiểm tra đúng 1 lần (`2 + 2 + 1 + 1 + 1 = 7` cơn).
   - Nếu muốn giữ **7 fold** để đánh giá từng cơn riêng lẻ, bắt buộc phải áp dụng **che/loại trừ (purge/mask) phần đuôi spillover** (`chb01_03[3275:]`, `chb01_15[2822:]`) khỏi `train`/`val`/`calib` VÀ báo cáo song song **5-fold Leave-One-Cluster-Out** như kiểm định độ nhạy (xem Câu 15).
3. **Rò rỉ thống kê `inner_val` vào bộ chuẩn hóa Entropy (`LK-02`, `L1147`):** Phá vỡ tính độc lập của `EarlyStopping`.
4. **Dùng chung `calib_idx` cho cả Platt lẫn LTT (`LK-06`, `L1205, L1217`) & quá khớp thích nghi do con người (Human-in-the-loop overfitting):** Tinh chỉnh lặp lại qua 17 phiên bản trên cùng `chb01` làm giảm khả năng tổng quát hóa sang `chb02` (DOCX §5.3), đồng thời `LOSO-CV` vốn là kiểm định **hồi cứu (retrospective)** (dùng cơn tương lai để huấn luyện cho cơn quá khứ), chưa phải **giả-tiến cứu (pseudo-prospective)** theo chuẩn `Carmo et al. (2024)`.

---

## 11. Đã xác minh leakage nào?

Bảng tổng hợp tình trạng kiểm chứng toàn bộ **7 trục rò rỉ (`LK-01`..`LK-07`)** trong `pipeline_3e_v17` ([LABELING_AND_SPLIT_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/LABELING_AND_SPLIT_AUDIT.md#L137-L155)):

| Mã | Loại rò rỉ | Vị trí code `v17` | Trạng thái xác minh (`VERIFIED`) | Bằng chứng định lượng |
| :---: | :--- | :--- | :--- | :--- |
| **`LK-01`** | Target / Adaptive SOP leakage | `L300–335`, `L501–504` | **Tiềm ẩn (`VERIFIED_BUG`, đang bị che bởi lỗi `L310`)** | Gọi `select_adaptive_sop` trước LOSO trên cả file test; thực tế `L310` làm fallback 7/7 về `1800 s`, nhưng sẽ gây rò rỉ test ngay nếu sửa `L310` mà không chuyển vào `train_fit`. |
| **`LK-02`** | Scaler / Entropy stat leakage | `L1135`, `L1147` | **Đang hoạt động (`VERIFIED_BUG`)** | `compute_entropy_norm_stats(h5path, tr_idx)` gộp cả `inner_val` vào Median/IQR (`calib` & `test` sạch). |
| **`LK-03`** | Full-EDF zero-phase lookahead | `L228–229` (`load_edf`) | **Đang hoạt động (`VERIFIED_BUG`)** | Rò **`1,690` mẫu (`6.6016 s`)** tương lai qua `window_end` (`235.59 µV` raw; `6.31` z-score model input; `5/5` tests in `test_future_dependency.py`). *(Window-local `sosfiltfilt`/`decimate`/`BiLSTM` là `Case 2`: `0.0` ra ngoài, phi nhân quả bên trong — chỉ hợp lệ cho Branch A offline.)* |
| **`LK-04`** | Cross-EDF preictal spillover | `L498–506`, `L1027–1069` | **Đang hoạt động (`VERIFIED_BUG`)** | **`496` cửa sổ preictal** (`5/7` cơn: `03, 14, 15, 17, 20`) bị gán sai `y = 0` và rơi vào `TRAIN` ở Folds 2–6. *(Ghi nhận: lỗi random split cửa sổ cho `inner_val` đã được sửa ở `v16` bằng `group_split_train_val`, `L1072`.)* |
| **`LK-05`** | Circadian / baseline erasure | `L361–365` | **Đang hoạt động (`SCIENTIFIC_RISK`)** | Z-score cục bộ theo từng cửa sổ 10 s xóa sạch biên độ tuyệt đối và chuyển dịch năng lượng ngủ/thức ban đêm. |
| **`LK-06`** | Autocorrelated LTT & same-set Platt | `L939–973`, `L1205, L1217` | **Đang hoạt động (`SCIENTIFIC_RISK`)** | Dùng raw `n` (~`3,000` cửa sổ chồng lấn 50%) trong Hoeffding–Bentkus thay vì $n_{\text{eff}}$ (phóng đại `3x–19x`), đồng thời fit cả Platt lẫn LTT trên cùng `calib_idx`. |
| **`LK-07`** | Coupled hysteresis & bleed scoring | `L777, L812, L815, L846, L863` | **Đang hoạt động (`VERIFIED_BUG`)** | Gộp thang score & Firing Power vào chung `thr_on/thr_off`; `fp[0]=1.0`; báo động giả từ interictal tràn sang preictal được chấm đúp FA + TP miễn phí; `alarm[inter_mask]` nối mảng đứt đoạn. |

---

## 12. Những vấn đề nào mới chỉ là nghi ngờ (`HYPOTHESIS` / `NEEDS_EXPERIMENT`)?

Tuân thủ tuyệt đối kỷ luật chống bịa số liệu, các nhận định sau đây **chưa có thực nghiệm huấn luyện** trong Phase 01 và bắt buộc phải kiểm chứng bằng thí nghiệm có đối chứng ở Phase 02–05:

1. **Mức tăng thực tế của `Event Sensitivity`, `FAR/h`, `AUC-ROC`, `AUC-PR`** khi sửa đồng thời `AUD-20` (loss broadcast `(B,B)`), nhãn `A1` (`+496` cửa sổ), bỏ notch `50 Hz`, giữ nguyên `256 Hz`, và thêm bối cảnh log-band-power (`LK-05`) — **tuyệt đối không dự đoán trước con số % cải thiện** (`NEEDS_EXPERIMENT`, Phase 02–03).
2. **Nguyên nhân gốc rễ khiến `chb01_15.edf` (`01:44 AM`) và `chb01_18.edf` (`04:45 AM`) có `AUC` lịch sử thấp (`0.630` và `0.612`) và bị miss 100%:** Có thể do (a) xóa bối cảnh giấc ngủ đêm (`LK-05`), (b) lỗi gradient của `asymmetric_focal_huber_loss` (`AUD-20`), (c) undersampling tĩnh 2:1 loại mất đa dạng interictal ban đêm (`AUD-28`), hoặc (d) khác biệt hình thái điện sinh lý nội tại của 2 cơn này (`HYPOTHESIS`, cần ablation định lượng ở Phase 02–03).
3. **Thứ hạng hiệu năng giữa 4 kiến trúc Branch A** (`CNN-BiLSTM`, `Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`) trong chế độ ít cơn (`N=7`) — đặc biệt nguy cơ quá khớp của Transformer/ViT nếu không giới hạn tham số (`NEEDS_EXPERIMENT`, Phase 03).
4. **Chính sách tối ưu cho cửa sổ trong `SPH` (`0 <= tts < 60 s`, `84` cửa sổ) và độ dài `post_ictal_s` (`120 s` vs `300 s`):** Nên loại bỏ hay giữ plateau cho cửa sổ SPH khi train? (`NEEDS_EXPERIMENT`, Phase 02–03).
5. **Tác động của việc bỏ `P7-T7` (`C = 22 -> 21`)** đối với CNN/TCN/Transformer (`NEEDS_EXPERIMENT`, Phase 03).
6. **Thời gian huấn luyện GPU thực tế, mức ổn định đa-seed và chi phí `deterministic` cuDNN trên Colab T4/L4:** Chưa mở GPU trong Phase 01 nên mọi ước tính GPU VRAM (`0.63–2.59 GiB` FP32) là suy diễn hình học tensor (`DERIVED`), cần đo thực tế bằng `nvidia-smi` ngay đầu Phase 02 (`NEEDS_EXPERIMENT`).

---

## 13. Thiết kế storage nào phù hợp nhất?

Từ ma trận định lượng **9 phương án × 10 tiêu chí** ([CPU_GPU_RESOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/CPU_GPU_RESOURCE_AUDIT.md#L223-L288)), phương án tối ưu tuyệt đối cho cả Phase 02–06 là **Kiến trúc Lai `Option 9 + Option 2/4` (Per-Record Continuous Raw Canonical 22-Ch Broadband `float32` Shards + Precomputed Entropy/BandPower Tables + Manifest Index)**:

| Thành phần lưu trữ (Canonical `C = 22`, `42` EDFs `chb01`) | Định dạng đề xuất | Dung lượng (`GB` / `GiB`) | Tỷ lệ so với `v17` (`48.82 GB`) |
| :--- | :--- | :---: | :---: |
| **42 Shard tín hiệu liên tục thô chuẩn hóa 22 kênh $\mu\text{V}$ (`256 Hz`, `0` chồng lấn)** | `.npy` (`memmap`) hoặc per-record `.h5` (`42` file, atomic rename + SHA-256) | **`3.2888 GB` / `3.0630 GiB`** | Nhỏ hơn `14.84x` |
| **Bảng Entropy tính sẵn một lần (`SE, SPE, PE`, shape `28887 × 3 × 22`)** | `.npy` / `.h5` (`float32`) | **`0.0076 GB` / `7.27 MiB`** | Không đáng kể |
| **Bảng Log-Band-Power nền trước Z-score (`28887 × 5 × 22`, trị `LK-05`)** | `.npy` / `.h5` (`float32`) | **`0.0127 GB` / `12.12 MiB`** | Không đáng kể |
| **Manifest chỉ mục cửa sổ & split (`A0`/`A1`, Data Contract v1.0)** | `.csv` / `.json` / `.parquet` | **`0.0019 GB` / `1.76 MiB`** | Không đáng kể |
| **TỔNG CỘNG (Dùng chung cho cả Branch A 4 mô hình & Branch B causal `256 Hz`)** | **1 kho shard duy nhất** | **`3.3110 GB` / `3.0836 GiB`** | **Giảm `14.74x` (`-93.2%`)** |

- **Lý do thắng tuyệt đối:** (1) Nạp 100% toàn bộ 42 EDF vào System RAM Colab chỉ tốn **`4.44 GiB` RSS** (dư `>7.2 GiB` so với trần `11.71 GiB`, hoặc `< 1.6 GiB` qua `np.memmap`) $\implies$ tốc độ lấy batch `< 0.5 ms` thay vì `49.08 ms/win` nghẽn HDF5; (2) Sao chép từ Google Drive sang `/content/cache/` SSD chỉ mất **`~1.5–2.7 phút`** thay vì `~41 phút`; (3) Mở rộng 10 bệnh nhân CHB-MIT chỉ tốn `~33 GB` (so với `~488 GB` của `v17`); (4) **Loại bỏ `Zarr`** (không cài sẵn trên cả máy cục bộ lẫn Colab, và hàng nghìn file chunk nhỏ gây nghẽn metadata Google Drive FUSE) và **loại bỏ cache `X`/`Xds` phình 32–49 GB**.

---

## 14. Công đoạn nào nên chạy CPU/GPU?

Dựa trên kiểm định phần cứng trực tiếp và 18 microbenchmark đo được trong [CPU_GPU_RESOURCE_AUDIT.md](file:///e:/Predict-seizure/docs/phase01/CPU_GPU_RESOURCE_AUDIT.md#L103-L145):

| Công đoạn | Thiết bị khuyến nghị | Lý do kỹ thuật đã kiểm chứng (`VERIFIED`) |
| :--- | :--- | :--- |
| **1. Đọc EDF, SHA-256, Canonical 22-Ch Shard Export, Timeline & Split Manifest** | **Local 8C/16T CPU (`i7-10870H`, `E:\` SSD)** | Chạy một lần (`< 1 phút`), dùng sẵn `mne 1.13.2` cục bộ (Colab không cài sẵn `mne`). |
| **2. Trích xuất Entropy (`SE, SPE, PE`) & Log-Band-Power nền** | **Local 8C/16T CPU (1 persistent pool 8 worker, zero `import tensorflow`, vectorized FFT `SPE`)** | `sample_entropy` là $O(N^2)$ tuần tự theo mẫu (`279.45 ms/win`, `68.66%` chi phí CPU); Colab chỉ có 2 vCPU và không có `antropy`. Chạy 1 lần cục bộ (`~15–20 phút`) ra file `7.63 MB`, tái sử dụng vĩnh viễn cho mọi fold & mô hình! |
| **3. Slicing batch, Augmentation, On-the-Fly GPU Window-Local DSP / STFT / Multiband** | **System RAM / `memmap` $\to$ Colab GPU** | Xóa bỏ `tf.data.from_generator` đơn luồng + `sp_decimate` CPU; đẩy GPU utilization từ `< 5%` lên `> 85%`. |
| **4. Huấn luyện & Suy luận theo batch (Branch A 4 mô hình + Branch B Causal `TCN/GRU`)** | **Colab GPU (`T4 15 GiB` / `L4 22.5 GiB` VRAM)** | Mọi mô hình chỉ chiếm **`0.63–2.59 GiB` VRAM (FP32)** (`4–17%` T4 VRAM); TF cục bộ không hỗ trợ Windows CUDA và `GTX 1650 Ti` (`4 GiB`) quá chật cho Transformer/ViT (chỉ dùng cho PyTorch smoke test cục bộ nếu cài wheel CUDA). Bắt buộc checkpoint/resume từng fold cho giới hạn `~4 h`. |
| **5. Hiệu chuẩn (Platt/Temperature), LTT $n_{\text{eff}}$, `DualThresholdVoter`, Metrics (`Snyder p`, `TIW`, `CI`)** | **CPU (Local hoặc Colab CPU)** | Tốn **`< 20 ms/fold`** trên NumPy/SciPy vector hóa; đẩy lên GPU chỉ thêm độ trễ PCIe. |
| **6. Kiểm thử tự động (`pytest`), Audit tĩnh (`eeg_ai_audit`), Báo cáo & Biểu đồ** | **Local CPU (`.venv`)** | Toàn bộ `24` test chạy xong trong `12.58 s`, không tốn quota Colab. |

---

## 15. Cần ChatGPT phản biện thêm những quyết định nào trước khi chốt Phase 02?

Đề nghị ChatGPT phản biện và chốt rõ **7 quyết định thiết kế mở** sau trước khi khởi công code huấn luyện Phase 02:

1. **Giao thức Split chính cho `A1` (`5-fold` nguyên-file Union-Find vs `7-fold` có che đuôi spillover):**
   - *Phương án 1 (`5-fold` nguyên-file, [chb01_split_manifest_A1.json](file:///e:/Predict-seizure/artifacts/phase01/chb01_split_manifest_A1.json)):* 100% nguyên file, triệt tiêu cả rò rỉ liên-file lẫn tương quan cụm 34–47 phút (`{evt_01, evt_02}` và `{evt_03, evt_04}`), nhưng mỗi fold test cụm phải giữ 2 cơn và giảm còn 3–4 nhóm cơn cho train/val/calib.
   - *Phương án 2 (`7-fold` `A1` che đuôi + báo cáo song song `5-fold` cluster check):* Giữ đủ 7 fold độc lập như truyền thống, gắn `{14->15}`, `{17->18}`, `{20->21}`, và **mask/purge** tuyệt đối `[3275..3600]` của `chb01_03` & `[2822..3600]` của `chb01_15` khỏi train/val/calib.
   - *Câu hỏi cho ChatGPT:* Chọn **Phương án 1** hay **Phương án 2** làm **Primary Benchmark Protocol** cho Phase 02–05 (phương án còn lại làm Secondary Sensitivity Audit)?
2. **Chuẩn hóa Framework huấn luyện chính (`PyTorch` vs `TensorFlow/Keras`):**
   - `pipeline_3e_v17` viết bằng TensorFlow/Keras `2.21.0` (không có GPU Windows gốc), trong khi 4 kiến trúc Branch A (`CNN-BiLSTM`, `Multi-scale CNN-TCN`, `CNN-Temporal Transformer`, `Lightweight EEG ViT`) và Branch B (`Causal TCN/GRU`) dễ kiểm soát `padding="causal"`, `torch.compile`, và unit test GPU cục bộ hơn trên **PyTorch**.
   - *Câu hỏi cho ChatGPT:* Chốt **PyTorch** làm framework chuẩn duy nhất từ Phase 02 (có đối chiếu parity 1:1 với bản sửa lỗi của `v17` CNN-BiLSTM) hay duy trì song song cả TF/Keras và PyTorch?
3. **Chính sách gán nhãn cho vùng `SPH` (`0 <= tts < 60 s`, `84` cửa sổ) khi huấn luyện (`AUD-07`):**
   - Trong `v17`, vùng SPH mang nhãn urgency cao nhất (`0.953–0.985`) nhưng lúc chấm điểm lại bị tính là `FN_late`. Đề xuất so sánh: **(a) loại bỏ `label = -1.0` khỏi train**, **(b) giữ mốc plateau `1.0` tại `tts = 60 s`**, hay **(c) giữ countdown tới `tts = 0` như `v17`**?
4. **Độ dài vùng loại trừ `post_ictal_s` (`120 s` vs `300 s`):**
   - `120 s` giữ parity với `v17` và tránh chạm preictal `1800 s` của `chb01_04` (dư biên `119 s`); nếu tăng lên `300 s` (sinh lý hơn), phần preictal `1800 s` của `chb01_04` chỉ bị cắt `61 s` (từ `346` xuống `~334` cửa sổ). Có nên giữ `120 s` ở Phase 02 và chỉ mở rộng ở Phase 03 ablation không?
5. **Chiến lược Hiệu chuẩn & Chọn ngưỡng thay thế cho Platt + i.i.d. LTT (`LK-06` & `LK-07`):**
   - Với tập `calib` chỉ có `1` cơn (hoặc `1–2` cơn ở `5-fold A1`), đề xuất thay bằng **Temperature Scaling 1 tham số** (hoặc Platt có khóa `coef > 0` trên split tách rời) + **chọn ngưỡng kiểm soát trực tiếp `FAR/h` ở mức đợt cảnh báo** (hoặc LTT với kích thước mẫu hiệu dụng $n_{\text{eff}}$ theo khối không chồng lấn) + **tách riêng `thr_score` khỏi `(tau_on=0.60, tau_off=0.30)` của Firing Power**. ChatGPT có đề xuất phương pháp hiệu chuẩn nhỏ-mẫu nào ổn định hơn không?
6. **Hiệu chỉnh mục tiêu `AUC-PR >= 0.50` trên đủ 42 EDF:**
   - Xác nhận xem `AUC-PR >= 0.50` là mục tiêu vươn tới (*stretch target*, phụ thuộc base rate `6.8–8.5%`), trong khi cổng đánh giá thành công cốt lõi là **`Event Sensitivity >= 6/7 (85.7%)`, `FAR <= 0.50/h`, `TIW` thấp, `Warning Time >= 120 s`, và `Snyder (2008)` $p < 0.05$**.
7. **Thứ tự ưu tiên thí nghiệm trong Phase 02 (Baseline Clean + Controlled Ablation):**
   - Đề xuất chạy **chuỗi kiểm chứng bóc tách từng lỗi** trên `CNN-BiLSTM` 42 EDF trước khi nhảy sang 3 kiến trúc mới ở Phase 03:
     `v17-ref (42 EDF, A0)` $\to$ `+ fix AUD-20 loss broadcast & LK-02` $\to$ `+ fix LK-03 window-local / 60Hz-only` $\to$ `+ fix A1 cross-file & LK-07 decoupled voter` $\to$ `+ native 256 Hz strided stem & LK-05 band-power`.
   - Cách bóc tách này giúp đo chính xác đóng góp thật của từng sửa đổi khoa học mà không bị nhầm lẫn nguyên nhân!
