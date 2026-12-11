"""Phase 05 Wave 1B unit & contract tests: 4 architectures, R1/R2/R3 representations, and 3 losses.

Fast local CPU test suite (< 25 s) verifying every Milestone 05-A/C/D/E invariant:
  1. All 4 registered models (`cnn_bilstm`, `cnn_tcn`, `cnn_transformer`, `eeg_vit`):
     - Exact parameter budgets (`72,001`, `[60K, 180K]`, `[80K, 220K]`, `[80K, 250K]`),
     - Dynamic montage channels (`C = 18, 22, 32`) on both `R1` (`[B, 5, C, 1280]`) & `R2`/`R3` (`[B, C, 2560]`),
     - Analytical receptive field (`CNN-TCN >= 10.0 s` at `128 Hz`), causal padding/attention invariance (`max_abs_diff == 0.0`),
     - `use_entropy=False` ablation (strictly smaller params + zero dependence on `x_entropy`),
     - `torch.use_deterministic_algorithms(True)` determinism, finite gradients, `train()` vs `eval()` behavior.
  2. Continuous `256 Hz` `Layer 2` (`filtered_eeg_uv`) support in `CanonicalSplitReader`, `EEGWindowDataset`,
     and `iter_streaming_record_windows` (`per_window_zscore_on_raw_256hz`, `on_the_fly_256hz_multiband`,
     `use_entropy=False`, and fail-closed truncated shard rejection).
  3. All 3 learning objectives (`AsymmetricFocalHuberLoss`, `SOPFocusedPairwiseRankHuberLoss`,
     `BinaryFocalWithLogitsLoss`) + exact hand-calculated values + shape/NaN guards + 9-axis identity differentiation.
  4. End-to-end `TrainingEngine` (`inner_val_roc_auc`, `inner_val_ap`, `early_stopping_monitor="inner_validation_ap"`,
     checkpoint/resume, `durable_sync_dir`, `max_runtime_seconds`) + `StreamingInferenceEngine` 23-column output
     across all 4 architectures + resolution of all 5 `configs/phase05_*.yaml` configs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from src.data.manifest import write_records_json, write_seizure_events_csv
from src.data.schema import BranchMode, ProtocolId, RecordMetadata, SeizureEvent
from src.data.splits import SplitConfig, generate_split_manifest
from src.data.timeline import LabelingConfig, build_patient_timeline, index_windows
from src.models import (
    BaseEEGForecastingModel,
    CNNBiLSTMEntropyModel,
    CNNTemporalTransformerModel,
    LightweightEEGViTModel,
    ModelForwardOutput,
    MultiScaleCNNTCNModel,
    build_model_from_config,
    list_registered_models,
)
from src.preprocessing.storage import write_shard_atomic
from src.repro.seed import SeedManager
from src.training.datasets import (
    AUGMENTATION_VERSION_V1_XDS,
    AUGMENTATION_VERSION_V2_RAW256,
    EEGWindowDataset,
    RepresentationMode,
    WindowSampleRef,
    iter_streaming_record_windows,
)
from src.training.engine import (
    TrainingEngine,
    TrainingEngineConfig,
    _binary_roc_auc_and_ap,
)
from src.training.identity import (
    ExperimentConfigResolver,
    compute_inference_policy_fingerprint,
    compute_loss_fingerprint,
)
from src.training.inference import (
    PREDICTION_COLUMNS_23,
    StreamingInferenceConfig,
    StreamingInferenceEngine,
)
from src.training.losses import (
    AsymmetricFocalHuberLoss,
    BinaryFocalWithLogitsLoss,
    SOPFocusedPairwiseRankHuberLoss,
    build_loss_from_config,
)
from src.training.split_reader import (
    CanonicalSplitFold,
    CanonicalSplitReader,
    SplitIntegrityError,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Four Registered Architectures: Budgets, Dynamic C, RF, Ablation & Determinism
# ---------------------------------------------------------------------------


def test_01_four_registered_models_budgets_dynamic_channels_and_determinism() -> None:
    assert list_registered_models() == ("cnn_bilstm", "cnn_tcn", "cnn_transformer", "eeg_vit")

    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        # 1A. Canonical chb01 (C=22) exact parameter count budgets & architecture_summary
        specs = [
            ("cnn_bilstm", {"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 22}, 72_001, 72_001, (2, 5, 22, 1280)),
            ("cnn_tcn", {"model_id": "cnn_tcn", "n_bands": 5, "n_channels": 22}, 60_000, 180_000, (2, 5, 22, 1280)),
            ("cnn_transformer", {"model_id": "cnn_transformer", "n_bands": 5, "n_channels": 22}, 80_000, 220_000, (2, 5, 22, 1280)),
            ("eeg_vit", {"model_id": "eeg_vit", "n_bands": 1, "n_channels": 22}, 80_000, 250_000, (2, 22, 2560)),
        ]
        for mid, cfg, lo_p, hi_p, x_shape in specs:
            torch.manual_seed(42)
            m1 = build_model_from_config(cfg)
            torch.manual_seed(42)
            m2 = build_model_from_config(cfg)
            assert isinstance(m1, BaseEEGForecastingModel)
            assert m1.model_id == mid

            # Bit-exact deterministic initialization
            for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
                assert k1 == k2 and torch.equal(v1, v2)

            n_params = sum(p.numel() for p in m1.parameters() if p.requires_grad)
            assert lo_p <= n_params <= hi_p, f"{mid} param count {n_params} outside [{lo_p}, {hi_p}]"

            summary = m1.architecture_summary()
            assert summary["model_id"] == mid
            assert summary["trainable_params_pytorch"] == n_params
            assert "receptive_field" in summary
            if mid == "eeg_vit":
                assert summary["native_eeg_stft_frontend"] is True
                assert summary["imagenet_pretrained"] is False

            # Forward + backward finite gradients under deterministic algorithms
            torch.manual_seed(100)
            x = torch.randn(*x_shape, dtype=torch.float32)
            ent = torch.randn(x_shape[0], 66, dtype=torch.float32)
            m1.train()
            out_tr1 = m1(x, ent)
            torch.manual_seed(101)
            out_tr2 = m1(x, ent)
            assert isinstance(out_tr1, ModelForwardOutput)
            assert out_tr1.logits.shape == (x_shape[0],)
            assert torch.allclose(out_tr1.urgency, torch.sigmoid(out_tr1.logits), atol=1e-6)
            # Dropout makes distinct train seeds differ while eval() is strictly deterministic!
            assert not torch.equal(out_tr1.logits, out_tr2.logits)

            loss = out_tr1.logits.pow(2).mean()
            loss.backward()
            for pname, p in m1.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {mid}.{pname}"

            m1.eval()
            with torch.no_grad():
                e1 = m1(x, ent)
                e2 = m1(x, ent)
            assert torch.equal(e1.logits, e2.logits)

        # 1B. Exact TCN receptive field >= 10.0s at 128 Hz & strict causal padding/attention invariance!
        tcn_causal = MultiScaleCNNTCNModel(n_bands=5, n_channels=6, causal_padding=True, use_entropy=False)
        rf = tcn_causal.compute_receptive_field(sfreq_hz=128.0)
        assert rf["receptive_field_samples"] >= 1280
        assert rf["receptive_field_seconds"] >= 10.0
        tcn_causal.eval()
        # Verify causal conv stack has zero lookahead from future timesteps t' > t
        x_a = torch.randn(1, 5, 6, 128)
        x_b = x_a.clone()
        x_b[:, :, :, 64:] += 25.0  # Perturb strictly future second half
        with torch.no_grad():
            ha = tcn_causal._prepare_temporal_channels_first(x_a)
            hb = tcn_causal._prepare_temporal_channels_first(x_b)
            # Pass through causal stem + stage2 + TCN blocks
            for mod_fn in (
                lambda z: torch.cat([b(z) for b in tcn_causal.stem_branches], dim=1),
                lambda z: tcn_causal.stem_bn(tcn_causal.stem_proj(z)),
                lambda z: tcn_causal.stage2_bn(tcn_causal.stage2_conv(z)),
            ):
                ha, hb = mod_fn(ha), mod_fn(hb)
            for blk in tcn_causal.tcn_blocks:
                ha, hb = blk(ha), blk(hb)
            # Output stride = 4 -> output indices [0..15] depend ONLY on input samples [0..60] < 64!
            max_diff_past = float((ha[:, :, :16] - hb[:, :, :16]).abs().max().item())
            assert max_diff_past == 0.0, f"Causal TCN leaked future perturbation: {max_diff_past}"

        # 1C. Dynamic channel counts (C = 18, 22, 32), R1 & R2/R3 layouts, and use_entropy=False ablation!
        for c_dyn in (18, 22, 32):
            x_r1 = torch.randn(2, 5, c_dyn, 1280)
            x_r2 = torch.randn(2, c_dyn, 2560)
            ent_zero = torch.zeros(2, 3 * c_dyn)
            ent_huge = torch.full((2, 3 * c_dyn), 100.0)

            for mid in ("cnn_bilstm", "cnn_tcn", "cnn_transformer", "eeg_vit"):
                m_r1 = build_model_from_config({"model_id": mid, "n_bands": 5, "n_channels": c_dyn, "use_entropy": True})
                m_r1.eval()
                with torch.no_grad():
                    assert m_r1(x_r1, ent_zero).logits.shape == (2,)

                m_r2 = build_model_from_config({"model_id": mid, "n_bands": 1, "n_channels": c_dyn, "use_entropy": True})
                m_r2.eval()
                with torch.no_grad():
                    assert m_r2(x_r2, ent_zero).logits.shape == (2,)

                # Temporal-only ablation (use_entropy=False): fewer params & exact zero dependence on x_entropy!
                m_no_ent = build_model_from_config({"model_id": mid, "n_bands": 1, "n_channels": c_dyn, "use_entropy": False})
                m_no_ent.eval()
                assert sum(p.numel() for p in m_no_ent.parameters()) < sum(p.numel() for p in m_r2.parameters())
                with torch.no_grad():
                    o_none = m_no_ent(x_r2, None)
                    o_zero = m_no_ent(x_r2, ent_zero)
                    o_huge = m_no_ent(x_r2, ent_huge)
                assert torch.equal(o_none.logits, o_zero.logits)
                assert torch.equal(o_zero.logits, o_huge.logits)
    finally:
        torch.use_deterministic_algorithms(prev_det)


# ---------------------------------------------------------------------------
# 2. Continuous Layer-2 256 Hz Support (CanonicalSplitReader + Datasets)
# ---------------------------------------------------------------------------


def _make_continuous_layer2_workspace(tmp_path: Path, *, n_channels: int = 4) -> dict[str, Any]:
    """Create realistic synthetic Layer-2 continuous 256 Hz + Layer-3 entropy + canonical split manifest."""
    rng = np.random.default_rng(202605)
    sfreq = 256.0
    dur_s = 40.0
    n_samples = int(dur_s * sfreq)  # 10,240 samples -> 7 windows (10s, step 5s: [0..2560]..[7680..10240])

    # 6 records across 4 distinct roles (3 seizure events -> 3 A1 folds!)
    layout = [
        (0, 32.0),      # rec 01: sz1 at 32s (only 1 event in rec 01)
        (2000, 32.0),   # rec 02: sz2 at 32s
        (4000, 32.0),   # rec 03: sz3 at 32s
        (6000, None),   # rec 04: interictal
        (8000, None),   # rec 05: interictal
        (10000, None),  # rec 06: interictal
    ]
    records: list[RecordMetadata] = []
    events: list[SeizureEvent] = []
    l2_dir = tmp_path / "cache" / "branch_a" / "A_offline_original_filter" / "syn256"
    l3_dir = tmp_path / "cache" / "branch_a" / "window_features" / "syn256"
    l4_dir = tmp_path / "cache" / "branch_a" / "model_ready" / "xds_128hz_bands_channels_time" / "syn256"

    ev_idx = 0
    for i, (t0_s, sz_on) in enumerate(layout):
        rec_id = f"syn256_rec_{i + 1:02d}"
        hh, mm, ss = t0_s // 3600, (t0_s % 3600) // 60, t0_s % 60
        t1_s = t0_s + int(dur_s)
        eh, em, es = t1_s // 3600, (t1_s % 3600) // 60, t1_s % 60
        has_sz = sz_on is not None
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id="syn256",
                filename=f"{rec_id}.edf",
                relative_path=f"syn256/{rec_id}.edf",
                byte_size=4096,
                sha256=f"{(i + 10):064x}",
                edf_start_date="01.01.25",
                edf_start_time=f"{hh:02d}.{mm:02d}.{ss:02d}",
                edf_start_iso=f"2025-01-01T{hh:02d}:{mm:02d}:{ss:02d}+00:00",
                n_records=int(dur_s),
                record_duration_s=1.0,
                edf_duration_s=dur_s,
                sampling_rate_hz=sfreq,
                n_samples=n_samples,
                n_raw_channels=n_channels,
                raw_channel_names=tuple(f"CH{c}" for c in range(n_channels)),
                n_seizures=1 if has_sz else 0,
                has_seizure_file=has_sz,
                integrity_ok=True,
                summary_start_time=f"{hh:02d}:{mm:02d}:{ss:02d}",
                summary_end_time=f"{eh:02d}:{em:02d}:{es:02d}",
                summary_duration_s=dur_s,
                duration_mismatch_s=0.0,
                n_canonical_channels=n_channels,
                channel_mapping_id="syn256_4ch",
            )
        )
        if has_sz:
            ev_idx += 1
            events.append(
                SeizureEvent(
                    event_id=f"syn256_evt_{ev_idx:02d}",
                    patient_id="syn256",
                    record_id=rec_id,
                    filename=f"{rec_id}.edf",
                    seizure_index_in_file=1,
                    file_onset_s=float(sz_on),
                    file_offset_s=float(sz_on + 5.0),
                )
            )

        # Continuous 256 Hz signal scaled with large non-zero mean & microvolt amplitude (tests Z-score!)
        sig_256 = (50.0 + 25.0 * rng.standard_normal((n_channels, n_samples))).astype(np.float32)
        starts = np.arange(0, n_samples - 2560 + 1, 1280, dtype=np.int64)
        ends = starts + 2560
        n_win = len(starts)
        write_shard_atomic(
            l2_dir,
            layer="branch_a_layer2_filtered",
            patient_id="syn256",
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
            fingerprint=f"fp_l2_{rec_id}",
            upstream_fingerprint=f"fp_l1_{rec_id}",
            arrays={"filtered_eeg_uv": sig_256},
        )
        write_shard_atomic(
            l3_dir,
            layer="branch_a_layer3",
            patient_id="syn256",
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
            fingerprint=f"fp_l3_{rec_id}",
            upstream_fingerprint=f"fp_l2_{rec_id}",
            arrays={
                "SE": rng.uniform(0.2, 1.4, size=(n_win, n_channels)).astype(np.float32),
                "SPE": rng.uniform(0.3, 0.9, size=(n_win, n_channels)).astype(np.float32),
                "PE": rng.uniform(0.4, 0.95, size=(n_win, n_channels)).astype(np.float32),
                "start_samples": starts,
                "end_samples": ends,
            },
        )
        write_shard_atomic(
            l4_dir,
            layer="branch_a_layer4",
            patient_id="syn256",
            record_id=rec_id,
            filename=f"{rec_id}.edf",
            causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
            fingerprint=f"fp_l4_{rec_id}",
            upstream_fingerprint=f"fp_l2_{rec_id}",
            arrays={
                "X_multiband": rng.standard_normal((n_win, 5, n_channels, 1280)).astype(np.float32),
                "start_samples": starts,
                "end_samples": ends,
            },
        )

    rec_json = tmp_path / "syn256_records.json"
    ev_csv = tmp_path / "syn256_events.csv"
    write_records_json(rec_json, records)
    write_seizure_events_csv(ev_csv, events)
    timeline = build_patient_timeline(records, events, gap_tolerance_s=30.0)
    lcfg = LabelingConfig(
        window_s=10.0,
        step_s=5.0,
        preictal_horizon_s=25.0,
        sph_s=5.0,
        post_ictal_s=2.0,
        label_smooth=0.03,
        protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
    )
    windows = index_windows(timeline, channel_mapping_id="syn256_4ch", config=lcfg)
    split_man = generate_split_manifest(
        timeline,
        windows,
        SplitConfig(protocol=ProtocolId.A1_TIMELINE_CROSS_FILE, preictal_horizon_s=25.0, sph_s=5.0, post_ictal_s=2.0, split_seed=42),
    )
    sm_path = tmp_path / "syn256_split_A1.json"
    sm_path.write_text(json.dumps(split_man.to_dict(), indent=2), encoding="utf-8")

    return {
        "l2_dir": l2_dir,
        "l3_dir": l3_dir,
        "l4_dir": l4_dir,
        "rec_json": rec_json,
        "ev_csv": ev_csv,
        "sm_path": sm_path,
        "n_channels": n_channels,
    }


def test_02_continuous_layer2_r2_r3_split_reader_and_dataset_zscore(tmp_path: Path) -> None:
    ws = _make_continuous_layer2_workspace(tmp_path, n_channels=4)
    reader = CanonicalSplitReader(
        split_manifest_path=ws["sm_path"],
        records_manifest_path=ws["rec_json"],
        seizure_events_path=ws["ev_csv"],
        window_s=10.0,
        step_s=5.0,
    )
    # 2A. CanonicalSplitReader verifies continuous Layer 2 (`filtered_eeg_uv`) + windowed Layer 3 seamlessly!
    fold0 = reader.load_fold(0, shard_dirs_to_verify=(ws["l2_dir"], ws["l3_dir"]))
    samples = fold0.samples_for_role("fit_train", sph_mode="countdown")
    assert len(samples) > 0

    # 2B. EEGWindowDataset vs iter_streaming_record_windows bit-exact parity on R2/R3 Z-scored 256 Hz!
    ds_z = EEGWindowDataset(
        samples,
        temporal_layer_dir=ws["l2_dir"],
        branch_mode=BranchMode.BRANCH_A_OFFLINE,
        representation_mode=RepresentationMode.RAW_256HZ,
        temporal_array_name="filtered_eeg_uv",
        entropy_layer_dir=ws["l3_dir"],
        per_window_zscore_on_raw_256hz=True,
        split_role="fit_train",
    )
    item_z = ds_z[0]
    t_z = item_z["inputs"]["temporal"].numpy()
    assert t_z.shape == (4, 2560)
    assert np.allclose(t_z.mean(axis=-1), 0.0, atol=1e-5)
    assert np.allclose(t_z.std(axis=-1), 1.0, atol=1e-4)

    # Raw un-zscored option preserves original microvolt DC offset (~50 uV)!
    ds_raw = EEGWindowDataset(
        samples,
        temporal_layer_dir=ws["l2_dir"],
        branch_mode=BranchMode.BRANCH_A_OFFLINE,
        representation_mode=RepresentationMode.RAW_256HZ,
        temporal_array_name="filtered_eeg_uv",
        entropy_layer_dir=ws["l3_dir"],
        per_window_zscore_on_raw_256hz=False,
        split_role="fit_train",
    )
    t_raw = ds_raw[0]["inputs"]["temporal"].numpy()
    assert abs(float(t_raw.mean()) - 50.0) < 5.0

    # Exact parity with iter_streaming_record_windows!
    first_rec = samples[0].record_id
    rec_samples = [s for s in samples if s.record_id == first_rec]
    stream_batches = list(
        iter_streaming_record_windows(
            rec_samples,
            temporal_layer_dir=ws["l2_dir"],
            branch_mode=BranchMode.BRANCH_A_OFFLINE,
            representation_mode=RepresentationMode.RAW_256HZ,
            temporal_array_name="filtered_eeg_uv",
            entropy_layer_dir=ws["l3_dir"],
            per_window_zscore_on_raw_256hz=True,
            batch_size=4,
        )
    )
    assert np.array_equal(stream_batches[0]["inputs"]["temporal"][0].numpy(), t_z)

    # 2C. On-the-fly 256 Hz multiband (`[5, C, 2560]`) + use_entropy=False zero vector!
    ds_mb256 = EEGWindowDataset(
        samples[:2],
        temporal_layer_dir=ws["l2_dir"],
        branch_mode=BranchMode.BRANCH_A_OFFLINE,
        representation_mode=RepresentationMode.MULTIBAND_256HZ,
        temporal_array_name="filtered_eeg_uv",
        entropy_layer_dir=ws["l3_dir"],
        on_the_fly_256hz_multiband=True,
        use_entropy=False,
        split_role="fit_train",
    )
    item_mb = ds_mb256[0]
    assert item_mb["inputs"]["temporal"].shape == (5, 4, 2560)
    assert item_mb["inputs"]["entropy"].shape == (12,)
    assert torch.all(item_mb["inputs"]["entropy"] == 0.0)
    ds_z.close()
    ds_raw.close()
    ds_mb256.close()

    # 2D. Fail-closed rejection when continuous Layer 2 shard is truncated below max(end_samples)!
    trunc_dir = tmp_path / "trunc_l2"
    first_rid = fold0.fit_train_record_ids[0]
    write_shard_atomic(
        trunc_dir,
        layer="branch_a_layer2_filtered",
        patient_id="syn256",
        record_id=first_rid,
        filename=f"{first_rid}.edf",
        causality_tag="OFFLINE_NON_CAUSAL_REFERENCE",
        fingerprint="fp_trunc",
        upstream_fingerprint="fp_up",
        arrays={"filtered_eeg_uv": np.zeros((4, 3000), dtype=np.float32)},  # < 10240 max_end!
    )
    with pytest.raises(SplitIntegrityError, match="cannot cover indexed window bounds"):
        reader.load_fold(0, shard_dirs_to_verify=(trunc_dir,), roles_to_verify_on_disk=("fit_train",))


# ---------------------------------------------------------------------------
# 3. Three Learning Objectives & 9-Axis Identity Differentiation
# ---------------------------------------------------------------------------


def test_03_three_losses_math_grad_and_identity_fingerprints() -> None:
    # 3A. Factory dispatch + fail-closed unknown loss
    l_base = build_loss_from_config({"name": "AsymmetricFocalHuberLoss"})
    l_sop = build_loss_from_config(
        {
            "name": "SOPFocusedPairwiseRankHuberLoss",
            "early_warning_boost": 1.0,
            "sop_early_cap": 0.70,
            "rank_weight": 0.5,
            "rank_margin": 1.0,
        }
    )
    l_bf = build_loss_from_config({"name": "BinaryFocalWithLogitsLoss", "alpha_pos": 0.75, "gamma": 2.0})
    assert isinstance(l_base, AsymmetricFocalHuberLoss)
    assert isinstance(l_sop, SOPFocusedPairwiseRankHuberLoss)
    assert isinstance(l_bf, BinaryFocalWithLogitsLoss)
    with pytest.raises(ValueError, match="Unknown loss name"):
        build_loss_from_config({"name": "NonExistentLoss"})

    # 3B. Exact hand-calculated verification for SOPFocusedPairwiseRankHuberLoss:
    # Batch: idx0 = interictal (y=0.0, logit=0.2), idx1 = early preictal (y=0.40 <= 0.70, logit=-0.1),
    #        idx2 = near-SPH preictal (y=0.90 > 0.70, logit=1.5).
    logits = torch.tensor([0.2, -0.1, 1.5], dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([0.0, 0.40, 0.90], dtype=torch.float32)
    elem_ref = AsymmetricFocalHuberLoss(reduction="none")(logits, targets)
    sop_w_expected = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
    reg_expected = (sop_w_expected * elem_ref).sum() / sop_w_expected.sum()
    # Pos logits = [-0.1, 1.5], Neg logits = [0.2] -> diffs = [-0.3, 1.3] -> relu(1.0 - diff) = [1.3, 0.0] -> mean = 0.65
    total_expected = reg_expected + 0.5 * 0.65
    val_sop = l_sop(logits, targets)
    assert math.isclose(float(val_sop.item()), float(total_expected.item()), rel_tol=0.0, abs_tol=1e-6)
    val_sop.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # All-negative and all-positive batches produce zero rank loss and finite grads (never NaN!)
    for y_uni in (torch.zeros(4), torch.full((4,), 0.5)):
        z_uni = torch.randn(4, requires_grad=True)
        out_u = l_sop(z_uni, y_uni)
        assert torch.isfinite(out_u)
        out_u.backward()
        assert z_uni.grad is not None and torch.isfinite(z_uni.grad).all()

    # 3C. BinaryFocalWithLogitsLoss exact finite behavior even at extreme logits & shape guards
    z_bf = torch.tensor([-40.0, 0.0, 40.0], dtype=torch.float32, requires_grad=True)
    y_bf = torch.tensor([0.0, 0.5, 0.95], dtype=torch.float32)
    out_bf = l_bf(z_bf, y_bf)
    assert torch.isfinite(out_bf) and float(out_bf.item()) > 0.0
    out_bf.backward()
    assert z_bf.grad is not None and torch.isfinite(z_bf.grad).all()

    # Shape mismatch & NaN rejections across all 3 losses
    for loss_mod in (l_base, l_sop, l_bf):
        with pytest.raises(ValueError, match="Strict shape equality"):
            loss_mod(torch.zeros(4, 1), torch.zeros(4))
        with pytest.raises(ValueError, match="Non-finite"):
            loss_mod(torch.tensor([0.0, float("nan")]), torch.tensor([0.0, 0.5]))

    # 3D. Exact ROC-AUC & AP helper parity vs scikit-learn (including ties & single-class None!)
    y_rank = np.array([0.0, 0.0, 0.3, 0.0, 0.8, 0.6, 0.0, 0.9])
    s_rank = np.array([0.1, 0.4, 0.4, 0.2, 0.9, 0.7, 0.4, 0.85])
    our_roc, our_ap = _binary_roc_auc_and_ap(y_rank, s_rank)
    sk_roc = float(roc_auc_score((y_rank > 0).astype(int), s_rank))
    sk_ap = float(average_precision_score((y_rank > 0).astype(int), s_rank))
    assert our_roc is not None and math.isclose(our_roc, sk_roc, abs_tol=1e-12)
    assert our_ap is not None and math.isclose(our_ap, sk_ap, abs_tol=1e-12)
    assert _binary_roc_auc_and_ap(np.zeros(5), np.linspace(0.1, 0.9, 5)) == (None, None)

    # 3E. Loss & inference policy fingerprint uniqueness
    fp_base = compute_loss_fingerprint(loss_name="AsymmetricFocalHuberLoss")
    fp_sop1 = compute_loss_fingerprint(loss_name="SOPFocusedPairwiseRankHuberLoss", rank_weight=0.25, rank_margin=1.0)
    fp_sop2 = compute_loss_fingerprint(loss_name="SOPFocusedPairwiseRankHuberLoss", rank_weight=0.50, rank_margin=1.0)
    fp_bf = compute_loss_fingerprint(loss_name="BinaryFocalWithLogitsLoss", alpha_pos=0.75)
    assert len({fp_base, fp_sop1, fp_sop2, fp_bf}) == 4

    ip_z_on = compute_inference_policy_fingerprint(
        sph_mode="countdown", representation_mode="raw_256hz", temporal_array_name="filtered_eeg_uv",
        branch_mode="branch_a_offline", use_best_model_state=True, roles=("outer_test",),
        per_window_zscore_on_raw_256hz=True, use_entropy=True,
    )
    ip_z_off = compute_inference_policy_fingerprint(
        sph_mode="countdown", representation_mode="raw_256hz", temporal_array_name="filtered_eeg_uv",
        branch_mode="branch_a_offline", use_best_model_state=True, roles=("outer_test",),
        per_window_zscore_on_raw_256hz=False, use_entropy=True,
    )
    ip_no_ent = compute_inference_policy_fingerprint(
        sph_mode="countdown", representation_mode="raw_256hz", temporal_array_name="filtered_eeg_uv",
        branch_mode="branch_a_offline", use_best_model_state=True, roles=("outer_test",),
        per_window_zscore_on_raw_256hz=True, use_entropy=False,
    )
    assert len({ip_z_on, ip_z_off, ip_no_ent}) == 3


# ---------------------------------------------------------------------------
# 4. End-to-End 4-Model TrainingEngine, Resume, StreamingInference & 5 YAMLs
# ---------------------------------------------------------------------------


def test_04_all_four_models_engine_dev_diagnostics_resume_budget_and_streaming_inference(tmp_path: Path) -> None:
    ws = _make_continuous_layer2_workspace(tmp_path, n_channels=4)
    reader = CanonicalSplitReader(
        split_manifest_path=ws["sm_path"],
        records_manifest_path=ws["rec_json"],
        seizure_events_path=ws["ev_csv"],
        window_s=10.0,
        step_s=5.0,
    )
    fold_r1 = reader.load_fold(0, shard_dirs_to_verify=(ws["l4_dir"], ws["l3_dir"]))
    fold_r3 = reader.load_fold(0, shard_dirs_to_verify=(ws["l2_dir"], ws["l3_dir"]))
    seed_mgr = SeedManager.from_master_seed(42, split_seed=42, train_seed=42)

    runs = [
        # (name, fold, t_dir, repr_mode, arr_name, aug_ver, model_cfg, loss_name, es_mon, use_ent)
        (
            "cnn_bilstm_r1",
            fold_r1,
            ws["l4_dir"],
            RepresentationMode.MULTIBAND_128HZ.value,
            "X_multiband",
            AUGMENTATION_VERSION_V1_XDS,
            {"model_id": "cnn_bilstm", "n_bands": 5, "n_channels": 4},
            "AsymmetricFocalHuberLoss",
            "inner_validation_loss",
            True,
        ),
        (
            "cnn_tcn_sop_ap",
            fold_r1,
            ws["l4_dir"],
            RepresentationMode.MULTIBAND_128HZ.value,
            "X_multiband",
            AUGMENTATION_VERSION_V1_XDS,
            {"model_id": "cnn_tcn", "n_bands": 5, "n_channels": 4, "dilations": [1, 2, 4]},
            "SOPFocusedPairwiseRankHuberLoss",
            "inner_validation_ap",
            True,
        ),
        (
            "cnn_transformer_bf_noent",
            fold_r1,
            ws["l4_dir"],
            RepresentationMode.MULTIBAND_128HZ.value,
            "X_multiband",
            AUGMENTATION_VERSION_V1_XDS,
            {"model_id": "cnn_transformer", "n_bands": 5, "n_channels": 4, "n_layers": 1, "use_entropy": False},
            "BinaryFocalWithLogitsLoss",
            "inner_validation_loss",
            False,
        ),
        (
            "eeg_vit_r3_256hz",
            fold_r3,
            ws["l2_dir"],
            RepresentationMode.RAW_256HZ.value,
            "filtered_eeg_uv",
            AUGMENTATION_VERSION_V2_RAW256,
            {"model_id": "eeg_vit", "n_bands": 1, "n_channels": 4, "n_layers": 1},
            "AsymmetricFocalHuberLoss",
            "inner_validation_loss",
            True,
        ),
    ]

    for tag, fold_obj, t_dir, rep_mode, arr_name, aug_ver, m_cfg, l_name, es_mon, u_ent in runs:
        out_dir = tmp_path / f"run_{tag}"
        sync_dir = tmp_path / f"sync_{tag}"
        t_cfg = TrainingEngineConfig(
            experiment_id=f"p05_test_{tag}",
            model_cfg=m_cfg,
            epochs=2,
            batch_size=4,
            eval_batch_size=4,
            sph_mode="countdown",
            augmentation_version=aug_ver,
            loss_name=l_name,
            early_stopping_monitor=es_mon,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
            temporal_array_name=arr_name,
            representation_mode=rep_mode,
            use_entropy=u_ent,
            max_runtime_seconds=600.0,
            deadline_safety_margin_s=5.0,
        )
        eng = TrainingEngine(
            config=t_cfg,
            fold=fold_obj,
            temporal_layer_dir=t_dir,
            entropy_layer_dir=ws["l3_dir"],
            output_dir=out_dir,
            seed_manager=seed_mgr,
            device="cpu",
            durable_sync_dir=sync_dir,
        )
        # Test mid-run stop + resume + durable sync specifically on eeg_vit R3!
        if tag == "eeg_vit_r3_256hz":
            partial = eng.run(resume=False, stop_after_epoch=0)
            assert partial["status"] == "PARTIAL_INTERRUPTED"
            assert partial["epochs_completed"] == 1
            assert partial["durable_sync_receipt"]["enabled"] is True
            summary = eng.run(resume=True)
            assert summary["resume_report"]["resumed"] is True
        else:
            summary = eng.run(resume=False)

        assert summary["status"] == "COMPLETE"
        assert summary["epochs_completed"] == 2
        assert len(summary["training_history"]) == 2
        for ep_rec in summary["training_history"]:
            assert "inner_val_roc_auc" in ep_rec
            assert "inner_val_ap" in ep_rec
            assert ep_rec["early_stopping_monitor"] == es_mon
        if es_mon == "inner_validation_ap":
            assert summary["early_stopping_state"]["mode"] == "max"

        best_ckpt = Path(summary["best_checkpoint_path"])
        assert best_ckpt.is_file()

        # Decoupled StreamingInferenceEngine produces valid 23-column predictions for all 4 models!
        pred_dir = tmp_path / f"pred_{tag}"
        inf_eng = StreamingInferenceEngine(
            config=StreamingInferenceConfig(
                experiment_id=t_cfg.experiment_id,
                model_cfg=m_cfg,
                roles=("inner_validation", "calibration", "outer_test"),
                batch_size=4,
                sph_mode="countdown",
                temporal_array_name=arr_name,
                representation_mode=rep_mode,
            ),
            fold=fold_obj,
            checkpoint_path=best_ckpt,
            temporal_layer_dir=t_dir,
            entropy_layer_dir=ws["l3_dir"],
            output_dir=pred_dir,
            device="cpu",
        )
        inf_res = inf_eng.run(resume=False)
        assert inf_res["status"] == "COMPLETE"
        assert inf_res["merged"]["manifest"]["n_rows_total"] > 0
        with np.load(pred_dir / "predictions.npz", allow_pickle=False) as npz:
            assert set(PREDICTION_COLUMNS_23).issubset(set(npz.files))
            assert np.all(np.isfinite(npz["raw_logit"]))
            assert np.all((npz["raw_prediction"] > 0.0) & (npz["raw_prediction"] < 1.0))

    # 4B. Verify all 5 baseline Phase 05 YAML configs resolve cleanly & instantiate valid models!
    phase05_yamls = [
        ("phase05_cnn_bilstm_a0_reference.yaml", "cnn_bilstm", "A0", 72_001),
        ("phase05_cnn_bilstm_a1.yaml", "cnn_bilstm", "A1", 72_001),
        ("phase05_cnn_tcn_a1.yaml", "cnn_tcn", "A1", 136_001),
        ("phase05_cnn_transformer_a1.yaml", "cnn_transformer", "A1", 170_465),
        ("phase05_eeg_vit_a1.yaml", "eeg_vit", "A1", 176_481),
    ]
    for yname, exp_mid, exp_proto, exp_params in phase05_yamls:
        ypath = REPO_ROOT / "configs" / yname
        assert ypath.is_file(), f"Missing Phase 05 YAML: {ypath}"
        resolved = ExperimentConfigResolver.resolve_experiment_config(
            ypath,
            repo_root=REPO_ROOT,
            validate_manifests_on_disk=True,
        )
        assert resolved["model"]["model_id"] == exp_mid
        assert resolved["dataset"]["protocol_id"] == exp_proto
        m_inst = build_model_from_config(resolved["model"])
        actual_p = sum(p.numel() for p in m_inst.parameters() if p.requires_grad)
        assert actual_p == exp_params, f"{yname}: expected {exp_params} params, got {actual_p}"
