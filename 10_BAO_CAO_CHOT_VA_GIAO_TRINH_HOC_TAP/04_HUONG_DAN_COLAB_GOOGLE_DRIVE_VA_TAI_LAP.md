# 04. Hướng Dẫn Thực Chiến Google Colab, Google Drive & Tái Lập Độc Lập

> **Nguyên tắc tái lập bắt buộc:** Luôn chạy trên bản kiểm soát phiên bản đã ghim (`git checkout <pinned_sha>` trước khi `import src`), luôn kiểm tra tệp băm `.sha256.json` khi tải trọng số / cấu hình từ Google Drive, và **không bao giờ** chạy suy luận kiểm chứng bằng trọng số khởi tạo ngẫu nhiên khi đưa ra nhận định về độ nhạy hay `FAR/h`.

---

## 1. Cấu Trúc Thư Mục Lưu Trữ Trên Google Drive (`EEG_Research/`)

Toàn bộ dữ liệu thô, bộ nhớ đệm nhân quả và trọng số huấn luyện đã được đồng bộ có kiểm tra SHA-256 lên thư mục gốc `EEG_Research/` trên Google Drive:

```text
EEG_Research/
├── raw/chb01/                                               # 42 tệp .edf gốc (khớp SHA-256 trong data_manifests/chb01_records.json)
├── cache/
│   ├── shared_raw/chb01/                                    # Layer 1: 256 Hz chưa lọc (dùng chung Branch A & Branch B)
│   ├── branch_a/
│   │   ├── A_offline_original_filter/chb01/                 # Layer 2 Branch A: MNE 0.5-70 Hz + Notch 50/60 Hz
│   │   ├── window_features/chb01/                           # Layer 3 Branch A: Entropy SE/SPE/PE
│   │   └── model_ready/xds_128hz_bands_channels_time/chb01/ # Layer 4 Branch A: 5 băng tần 128 Hz
│   └── branch_b/                                            # 7 lớp đệm nhân quả Branch B (1,015 tệp, 38.2536 GiB)
│       ├── B_causal_sosfilt_256hz/chb01/                    # Dùng cho B1
│       ├── B_causal_broadband_128hz/chb01/                  # Dùng cho B2
│       ├── B_causal_broadband_128hz_ewma/chb01/             # Dùng cho B2_S2 (EWMA nhân quả)
│       ├── B_causal_minphase_fir_128hz/chb01/               # Dùng cho B2_minphase_fir
│       ├── window_features/chb01/                           # Entropy từ tín hiệu nhân quả
│       ├── model_ready/xds_128hz_causal_bands_channels_time/chb01/      # Dùng cho B3
│       └── model_ready/xds_128hz_causal_ewma_bands_channels_time/chb01/ # Dùng cho B3_S2
└── experiments/
    ├── branch_a/                                            # 67 fold khóa Phase 05 + 40 fold Phase 05.1
    └── branch_b/
        ├── b1_eeg_vit_broadband_256hz/A1/seed_{42,123,2026}/fold_{0..4}/
        ├── b2_eeg_vit_broadband_128hz/A1/seed_{42,123,2026}/fold_{0..4}/
        ├── b3_cnn_tcn_temporal_only_128hz/A1/seed_{42,123,2026}/fold_{0..4}/
        ├── stage2/b2_s2_eeg_vit_zero_entropy_ewma_128hz/A1/seed_42/fold_{0..4}/
        ├── stage2/b3_s2_cnn_tcn_causal_pad_ewma_128hz/A1/seed_42/fold_{0..4}/
        └── phase06_1_verification/                          # Biên bản đối chứng độc lập Phase 06.1
```

Mỗi thư mục `fold_k/` đã huấn luyện hoàn chỉnh chứa đầy đủ bộ hiện vật có chữ ký toàn vẹn:
- `effective_experiment_config.yaml` — cấu hình hiệu lực gắn `config_fingerprint` và `preprocessing_semantic_fingerprint`.
- `checkpoints/best_inner_val.pt` + `checkpoints/best_inner_val.pt.sha256.json` — trọng số tốt nhất theo `inner_validation_loss` kèm trạng thái `RobustEntropyNormalizer` (nếu `use_entropy=True`).
- `predictions/predictions.npz` (`predictions.csv`, `predictions.jsonl`) + `predictions/predictions_manifest.sha256.json` — bảng dự báo 23 cột.
- `evaluation/calibration/calibration_result.json` + `.sha256.json` — tham số `TemperatureScaling` khớp trên `inner_validation`.
- `evaluation/apt/apt_result.json` + `.sha256.json` — ngưỡng `score_threshold` (phân vị `97%` trên `calibration`) và cấu hình `AlarmPolicyConfig`.
- `evaluation/ltt/ltt_result.json` + `.sha256.json` — kết quả `Strict LTT` / `Heuristic LTT`.

---

## 2. Xác Minh Chữ Ký `.sha256.json` & Nạp Động Cơ Streaming Đã Huấn Luyện

### 2.1 Kiểm tra toàn vẹn tệp tải từ Google Drive trước khi chạy

```python
import hashlib, json
from pathlib import Path

def verify_sidecar(artifact_path: Path) -> None:
    sidecar = Path(f"{artifact_path}.sha256.json")
    assert sidecar.is_file(), f"Thiếu sidecar: {sidecar}"
    expected = json.loads(sidecar.read_text(encoding="utf-8"))["sha256"].lower()
    h = hashlib.sha256()
    with artifact_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    assert actual == expected, f"Sai lệch SHA-256 cho {artifact_path.name}: {actual} != {expected}"
    print(f"OK SHA-256: {artifact_path.name} ({actual[:12]}...)")

fold_dir = Path("/content/p06_1_ssd/b2_s2/A1/seed_42/fold_0")
verify_sidecar(fold_dir / "checkpoints" / "best_inner_val.pt")
verify_sidecar(fold_dir / "evaluation" / "calibration" / "calibration_result.json")
verify_sidecar(fold_dir / "evaluation" / "apt" / "apt_result.json")
```

### 2.2 Khởi tạo `CausalStreamingEngine.from_trained_fold(...)` theo cơ chế fail-closed

Hàm tạo [`CausalStreamingEngine.from_trained_fold(...)`](../src/streaming/engine.py) tự động xác minh chữ ký SHA-256 của `best_inner_val.pt`, đối khớp `model_fingerprint`, `dataset_fingerprint`, `split_fingerprint`, `seed_fingerprint`, nạp đúng tham số `TemperatureScaling` và ngưỡng `APT`/`LTT` (ánh xạ `ABSTAINED -> float("inf")`, không bao giờ rơi ngầm về `0.5` hay trọng số ngẫu nhiên):

```python
from pathlib import Path
from src.streaming import CausalStreamingEngine, StreamPacket

engine, provenance = CausalStreamingEngine.from_trained_fold(
    fold_dir=Path("/content/p06_1_ssd/b2_s2/A1/seed_42/fold_0"),
    split_manifest_path=Path("artifacts/phase01/chb01_split_manifest_A1.json"),
    threshold_method="apt",   # "apt" | "ltt" | "ltt_heuristic"
    device="cpu",             # hoặc "cuda" trên Colab T4
)
print("Đã nạp trọng số hợp lệ:", provenance["checkpoint_sha256"][:12], "ngưỡng APT:", engine.config.alarm_policy.score_threshold)

# Đẩy từng gói mẫu EEG thô [22, N_chunk] uV (tuyệt đối KHÔNG truyền nhãn/tts/event_id!)
# decisions = engine.ingest_packet(StreamPacket(record_id="chb01_rec_003", segment_id="chb01_seg_001", ...))
# Lưu & phục hồi trạng thái streaming v6.1.0 có chữ ký .sha256.json:
# engine.save_stream_checkpoint(Path("/content/stream_ckpts/gen_001.json"))
```

---

## 3. Hướng Dẫn Chạy 6 Notebook Google Colab Chính Thức

Mọi notebook trong [`colab/`](../colab/) đều thực hiện `git clone` và `git checkout <PINNED_COMMIT>` **trước** khi nạp `src.*`, gắn Google Drive tại `/content/drive/MyDrive/EEG_Research` và chép dữ liệu làm việc sang SSD cục bộ `/content/` để tránh nghẽn I/O mạng của Drive:

| Notebook | Mục đích & Trình tự sử dụng | Khuyến nghị phần cứng Colab |
| :--- | :--- | :--- |
| [`colab/01_dataset_audit.ipynb`](../colab/01_dataset_audit.ipynb) | Kiểm toán SHA-256 của 42 EDF, kiểm tra kênh `T8-P8`, tạo `data_manifests/` và kiểm tra chia tập `A0`/`A1`. | CPU (0 GPU CU) |
| [`colab/02_preprocessing.ipynb`](../colab/02_preprocessing.ipynb) | Xây dựng kho `memmap` 4 tầng (Layer 1 raw 256 Hz + Branch A Layer 2/3/4) có lưu trạng thái ngắt quãng và đồng bộ Drive. | CPU (2 vCPU, 0 GPU CU) |
| [`colab/03_train.ipynb`](../colab/03_train.ipynb) | Huấn luyện xác định PyTorch theo YAML cấu hình (`phase05_*.yaml` hoặc `phase05_1_*.yaml`), tự động phục hồi từ checkpoint mới nhất. | `Tesla T4` GPU (`fp32`) |
| [`colab/04_inference.ipynb`](../colab/04_inference.ipynb) | Nạp `best_inner_val.pt` độc lập, chạy `StreamingInferenceEngine`, xuất `predictions.{csv,jsonl,npz}` 23 cột có SHA-256. | `Tesla T4` hoặc CPU |
| [`colab/05_evaluate.ipynb`](../colab/05_evaluate.ipynb) | Chạy động cơ đánh giá `v4.1.0`: hiệu chuẩn trên `inner_validation`, chọn ngưỡng `APT`/`LTT` trên `calibration`, khóa đánh giá 1 lần trên `outer_test`. | CPU (0 GPU CU) |
| [`colab/06_branch_b_causal_streaming.ipynb`](../colab/06_branch_b_causal_streaming.ipynb) | **Sổ tay hợp nhất Branch B (6 chế độ):** `build_cache`, `train_or_resume`, `inference_only`, `evaluate_only`, `streaming_replay_demo`, và `compare_matched_a_vs_b`. | CPU cho kiểm chứng/demo; `Tesla T4` cho huấn luyện |

### Lưu ý vận hành quan trọng cho [`colab/06_branch_b_causal_streaming.ipynb`](../colab/06_branch_b_causal_streaming.ipynb)

1. **Tách bạch chế độ chạy thử kỹ thuật với chạy mô hình đã huấn luyện (`STREAMING_DEMO_MODE`):**
   - `STREAMING_DEMO_MODE = "ENGINEERING_BENCHMARK_RANDOM_INIT"`: Chỉ đo độ trễ `batch_size=1` và tính bất biến hệ thống với trọng số ngẫu nhiên; biên bản JSON tự động đóng dấu `predictive_claims_valid = False` để cấm tuyệt đối việc diễn giải chỉ số dự báo.
   - `STREAMING_DEMO_MODE = "TRAINED_MODEL_REPLAY"`: Buộc nạp trọng số thật, bộ hiệu chuẩn và ngưỡng `APT`/`LTT` qua `CausalStreamingEngine.from_trained_fold(...)` (báo lỗi dừng ngay nếu thiếu checkpoint hoặc sai chữ ký).
2. **So sánh ghép cặp Branch A vs Branch B (`WORKFLOW_MODE = "compare_matched_a_vs_b"`):** Nạp trực tiếp biên bản tổng hợp Phase 06 (`p06_f_stage1_matched_ab_45folds_summary.json`, `p06_g_h_stage2_streaming_and_online_threshold_summary.json`) hoặc cặp `suite_summary.json` hợp lệ, tự động chặn các tệp giả/sai nhánh và gắn cảnh báo 3 nhân tố DSP cho `B3 vs ABL3`.
3. **Ma trận kiểm chứng trung thực (`workflow_mode_verification_matrix`):** Mỗi chế độ không được chạy trong phiên hiện tại luôn mang trạng thái **`"NOT_RUN"`**, không bao giờ suy diễn là đã `PASS`.

---

## 4. Bộ Lệnh CLI Kiểm Chứng Độc Lập Phase 06.1 (`scripts/run_phase06_branch_b.py`)

```bash
# 1. Xác minh tái lập toàn bộ 9 chỉ số chính trực tiếp từ checkpoints/best_inner_val.pt (5/5 folds)
python scripts/run_phase06_branch_b.py \
  --action verify-trained-headline \
  --baseline-id B2_S2 \
  --trained-suite-dir /content/p06_1_ssd/b2_s2/A1/seed_42 \
  --cache-root /content/p06_1_ssd/cache \
  --folds all \
  --methods apt,ltt,ltt_heuristic \
  --device cpu \
  --output-dir artifacts/phase06_1

# 2. Đối chiếu 13 điểm kiểm tra Path A (cache) vs Path B (raw .edf streaming không oracle)
python scripts/run_phase06_branch_b.py \
  --action compare-cache-vs-streaming \
  --baseline-id B2_S2 \
  --trained-suite-dir /content/p06_1_ssd/b2_s2/A1/seed_42 \
  --edf-dir /content/p06_1_ssd/raw/chb01 \
  --cache-root /content/p06_1_ssd/cache \
  --folds all \
  --threshold-method apt \
  --device cpu \
  --output-dir artifacts/phase06_1 \
  --render-demo-png

# 3. Benchmark độ trễ batch_size=1 với trọng số thật & nhịp đồng hồ thực 1x
python scripts/run_phase06_branch_b.py \
  --action benchmark-streaming \
  --benchmark-baselines B2_S2 \
  --streaming-weight-mode trained_checkpoint \
  --trained-fold-dir /content/p06_1_ssd/b2_s2/A1/seed_42/fold_0 \
  --edf-path /content/p06_1_ssd/raw/chb01/chb01_03.edf \
  --run-wall-clock-paced \
  --pacing-speedup-factor 1.0 \
  --paced-max-packets 6 \
  --device cpu \
  --output-dir artifacts/phase06_1
```

> **Nhắc nhở tiết kiệm tài nguyên & Biên bản đối chiếu đã xác minh:** Khi hoàn tất kiểm chứng trên Google Colab, luôn ngắt phiên chạy (*terminate runtime*) để tránh tiêu tốn GPU compute units ngoài ý muốn; toàn bộ `4` kịch bản kiểm chứng Phase 06.1 đã chạy xong trên **Colab CPU (`0` GPU CU)** tại commit `152ebf46cc38d7fb99240022332a30a68825af3d` và lưu chữ ký SHA-256 tại [`p06_1_b2_s2_and_b3_weight_verification.json`](../artifacts/phase06_1/p06_1_b2_s2_and_b3_weight_verification.json), [`p06_1_cache_vs_raw_streaming_equivalence.json`](../artifacts/phase06_1/p06_1_cache_vs_raw_streaming_equivalence.json), [`p06_1_notebook_workflow_verification.json`](../artifacts/phase06_1/p06_1_notebook_workflow_verification.json) và [`p06_1_drive_only_checkpoint_restore_receipt.json`](../artifacts/phase06_1/p06_1_drive_only_checkpoint_restore_receipt.json).
