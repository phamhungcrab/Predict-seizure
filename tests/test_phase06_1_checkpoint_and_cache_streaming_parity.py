"""Phase 06.1 Wave 1 tests: Canonical cache-vs-streaming DSP parity, fail-closed trained-fold loading,
hardened v6.1.0 streaming checkpoints (all 10 gates), and StreamGenerationCheckpointManager fallback.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from src.data.schema import (
    ChannelMappingSpec,
    LabelClass,
    RecordMetadata,
    SeizureEvent,
    SplitRole,
)
from src.evaluation.alarm_policy import AlarmPolicyConfig
from src.evaluation.apt import APTConfig
from src.evaluation.calibration import TemperatureScalingCalibrator
from src.evaluation.evaluator import Phase04EvaluationConfig, Phase04Evaluator
from src.evaluation.ltt import LTTConfig
from src.evaluation.validator import PredictionBundleValidator, PredictionRow
from src.models import build_model_from_config
from src.preprocessing.branch_b_pipeline import (
    BranchBPipelineConfig,
    build_branch_b_causal_caches,
)
from src.preprocessing.dsp_parity import BRANCH_NEUTRAL_RAW_TAG
from src.preprocessing.fingerprints import sha256_canonical
from src.preprocessing.storage import CacheLayout, write_shard_atomic
from src.preprocessing.causal_dsp import (
    CAUSAL_ZERO_LOOKAHEAD_TAG,
    CausalDecimatorConfig,
    CausalFilterConfig,
    CausalMultibandConfig,
    CausalOnlineNormalizer,
    CausalOnlineNormalizerConfig,
    FILTER_FAMILY_MINPHASE_FIR_V1,
    FILTER_FAMILY_SOS_IIR_V1,
    build_causal_filter_chain,
)
from src.preprocessing.entropy import EntropyConfig
from src.streaming.engine import (
    STREAM_CHECKPOINT_SCHEMA_VERSION,
    CausalStreamingEngine,
    CausalStreamingEngineConfig,
    RawEEGStreamPacket,
    StreamCheckpointIntegrityError,
    StreamGenerationCheckpointManager,
    TrainedFoldContractError,
)
from src.training.checkpoints import (
    GenerationCheckpointManager,
    checkpoint_sha256_sidecar_path,
)
from src.training.cloud_sync import DurableCloudSyncManager
from src.training.datasets import (
    BranchMode,
    EEGModelInputAdapter,
    RepresentationMode,
    RobustEntropyNormalizer,
    WindowSampleRef,
    iter_streaming_record_windows,
)
from src.training.identity import (
    ArtifactIdentityContract,
    compute_model_fingerprint,
    compute_preprocessing_fingerprint,
    compute_seed_fingerprint,
)


def _make_synthetic_signal(
    *,
    n_channels: int = 4,
    sfreq_hz: float = 256.0,
    duration_s: float = 30.0,
    seed: int = 101,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * sfreq_hz))
    t = np.arange(n_samples, dtype=np.float64) / float(sfreq_hz)
    data = np.zeros((n_channels, n_samples), dtype=np.float64)
    for c in range(n_channels):
        data[c] = (
            18.0 * np.sin(2.0 * math.pi * (8.0 + 0.7 * c) * t)
            + 9.5 * np.sin(2.0 * math.pi * (19.0 + 0.4 * c) * t + 0.2 * c)
            + 5.0 * np.sin(2.0 * math.pi * 60.0 * t)
            + 3.5 * np.sin(2.0 * math.pi * 2.2 * t + 0.5 * c)
            + rng.normal(0.0, 4.0, size=n_samples)
        )
    return data.astype(np.float32)


def _make_tiny_vit(
    *,
    n_channels: int = 4,
    sfreq_hz: float = 128.0,
    use_entropy: bool = False,
    stft_pad_mode: str = "constant",
    seed: int = 23,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    cfg = {
        "model_id": "eeg_vit",
        "n_bands": 1,
        "n_channels": n_channels,
        "entropy_dim": 3 * n_channels,
        "use_entropy": use_entropy,
        "temporal_sfreq_hz": float(sfreq_hz),
        "stft_pad_mode": stft_pad_mode,
        "d_model": 16,
        "n_layers": 1,
        "n_heads": 2,
        "ffn_dim": 32,
        "temporal_proj_dim": 16,
        "fusion_hidden": 16,
    }
    model = build_model_from_config(cfg)
    model.eval()
    return model, cfg


def _make_tiny_tcn(
    *,
    n_channels: int = 4,
    n_bands: int = 5,
    use_entropy: bool = False,
    causal_padding: bool = True,
    seed: int = 17,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    cfg = {
        "model_id": "cnn_tcn",
        "n_bands": n_bands,
        "n_channels": n_channels,
        "entropy_dim": 3 * n_channels,
        "use_entropy": use_entropy,
        "stem_branch_channels": 4,
        "stem_channels": 8,
        "tcn_channels": 8,
        "dilations": [1, 2, 4],
        "temporal_proj_dim": 8,
        "fusion_hidden": 8,
        "causal_padding": causal_padding,
    }
    model = build_model_from_config(cfg)
    model.eval()
    return model, cfg


def _build_three_record_layer1_fixture(
    tmp_path: Path,
    *,
    n_channels: int = 4,
    duration_s: float = 30.0,
    sfreq_hz: float = 256.0,
) -> tuple[Path, list[RecordMetadata], dict[str, np.ndarray], ChannelMappingSpec]:
    """Create 3 Layer-1 records: rec01 [0,30], rec02 [30,60] (0.0s CARRY), rec03 [90,120] (30s GAP)."""
    cache_root = tmp_path / "cache"
    patient_id = "syn01"
    ch_names = tuple(f"CH{c:02d}" for c in range(n_channels))
    ch_spec = ChannelMappingSpec(
        channel_mapping_id="syn_4ch_v1",
        montage_scheme="synthetic_bipolar",
        canonical_channels=ch_names,
        expected_sampling_rate_hz=float(sfreq_hz),
    )

    layout = CacheLayout(cache_root)
    l1_dir = layout.layer1_dir(patient_id)
    l1_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("syn01_rec_001", "syn01_01.edf", 0, "00:00:00", "00:00:30", 0.0, 101),
        ("syn01_rec_002", "syn01_02.edf", 1, "00:00:30", "00:01:00", 30.0, 102),
        ("syn01_rec_003", "syn01_03.edf", 2, "00:01:30", "00:02:00", 90.0, 103),
    ]
    records: list[RecordMetadata] = []
    raw_map: dict[str, np.ndarray] = {}
    n_samples = int(round(duration_s * sfreq_hz))

    for rec_id, fname, order_idx, start_hms, end_hms, _start_s, seed in specs:
        raw_uv = _make_synthetic_signal(
            n_channels=n_channels, sfreq_hz=sfreq_hz, duration_s=duration_s, seed=seed
        )
        raw_map[rec_id] = raw_uv
        raw_sha = hashlib.sha256(raw_uv.tobytes()).hexdigest()
        fp1 = sha256_canonical({"rec_id": rec_id, "raw_sha": raw_sha, "ch": list(ch_names)})
        write_shard_atomic(
            l1_dir,
            layer="layer1_shared_raw",
            patient_id=patient_id,
            record_id=rec_id,
            filename=fname,
            causality_tag=BRANCH_NEUTRAL_RAW_TAG,
            fingerprint=fp1,
            upstream_fingerprint=raw_sha,
            arrays={"eeg": raw_uv},
            extra={
                "sfreq_hz": float(sfreq_hz),
                "channel_mapping_id": ch_spec.channel_mapping_id,
                "canonical_channels": list(ch_names),
                "unit": "uV",
            },
        )
        records.append(
            RecordMetadata(
                record_id=rec_id,
                patient_id=patient_id,
                filename=fname,
                relative_path=fname,
                byte_size=int(raw_uv.nbytes),
                sha256=raw_sha,
                edf_start_date="01.01.25",
                edf_start_time=start_hms.replace(":", "."),
                edf_start_iso=f"2025-01-01T{start_hms}",
                summary_start_time=start_hms,
                summary_end_time=end_hms,
                n_records=int(duration_s),
                record_duration_s=1.0,
                edf_duration_s=float(duration_s),
                summary_duration_s=float(duration_s),
                duration_mismatch_s=0.0,
                sampling_rate_hz=float(sfreq_hz),
                n_samples=n_samples,
                n_raw_channels=n_channels,
                raw_channel_names=ch_names,
                n_canonical_channels=n_channels,
                channel_mapping_id=ch_spec.channel_mapping_id,
                n_seizures=0,
                has_seizure_file=False,
                integrity_ok=True,
            )
        )
    return cache_root, records, raw_map, ch_spec


def _build_window_refs_for_records(
    records: list[RecordMetadata],
    *,
    start_times_s: list[float],
    window_s: float = 10.0,
    step_s: float = 5.0,
) -> list[WindowSampleRef]:
    refs: list[WindowSampleRef] = []
    for rec, rec_t0 in zip(records, start_times_s):
        sf = float(rec.sampling_rate_hz)
        win_n = int(round(window_s * sf))
        step_n = int(round(step_s * sf))
        seg_id = "seg_01" if rec_t0 < 70.0 else "seg_02"
        idx = 0
        for s0 in range(0, rec.n_samples - win_n + 1, step_n):
            s1 = s0 + win_n
            t0 = rec_t0 + float(s0) / sf
            t1 = rec_t0 + float(s1) / sf
            refs.append(
                WindowSampleRef(
                    patient_id=rec.patient_id,
                    record_id=rec.record_id,
                    window_id=f"{rec.record_id}_w{idx:04d}",
                    local_window_idx=idx,
                    start_sample=s0,
                    end_sample=s1,
                    label=0.0,
                    label_class=LabelClass.INTERICTAL.value,
                    tts=float("nan"),
                    event_id=None,
                    sampling_rate=sf,
                    segment_id=seg_id,
                    patient_start_time=t0,
                    patient_end_time=t1,
                )
            )
            idx += 1
    return refs


def _build_b2_s2_ewma_128hz_cache(
    cache_root: Path,
    records: list[RecordMetadata],
    *,
    start_times_s: list[float],
    sfreq_128: float = 128.0,
) -> Path:
    """Build Stage-2 B2_S2 `B_causal_broadband_128hz_ewma` shards from canonical `B_causal_broadband_128hz`."""
    patient_id = records[0].patient_id
    layout = CacheLayout(cache_root)
    src_dir = layout.layer2_dir(patient_id, branch="branch_b", filter_tag="B_causal_broadband_128hz")
    dst_dir = layout.layer2_dir(patient_id, branch="branch_b", filter_tag="B_causal_broadband_128hz_ewma")
    dst_dir.mkdir(parents=True, exist_ok=True)

    norm = CausalOnlineNormalizer(
        CausalOnlineNormalizerConfig(
            mode="ewma",
            sfreq=sfreq_128,
            ewma_tau_s=30.0,
            eps=1e-6,
            clip_z=10.0,
            min_warmup_samples=16,
        )
    )
    prev_end: float | None = None
    for rec, t0 in zip(records, start_times_s):
        if prev_end is None or (t0 - prev_end) > 0.05:
            norm.reset()
        y128 = np.load(src_dir / f"{rec.record_id}__filtered_eeg_128hz_uv.npy")
        y128_ewma = norm.process_chunk(y128, return_float64=False)
        write_shard_atomic(
            dst_dir,
            layer="branch_b_layer2_causal_broadband_128hz_ewma",
            patient_id=patient_id,
            record_id=rec.record_id,
            filename=rec.filename,
            causality_tag=CAUSAL_ZERO_LOOKAHEAD_TAG,
            fingerprint=sha256_canonical({"rec": rec.record_id, "mode": "b2_s2_ewma"}),
            upstream_fingerprint=rec.sha256,
            arrays={"filtered_eeg_128hz_uv": y128_ewma},
            extra={"sfreq_hz": float(sfreq_128), "normalization_semantics": "causal_online_ewma_reset_at_gaps"},
        )
        prev_end = t0 + rec.edf_duration_s
    return dst_dir


# ==============================================================================
# TEST 1: EXACT CACHE-VS-STREAMING DSP & MODEL LOGIT PARITY (B1, B2, B2_S2, B3, B3_S2, FIR)
# ==============================================================================
@pytest.mark.parametrize(
    "baseline_id",
    ["B1", "B2", "B2_S2", "B3", "B3_S2", "B2_minphase_fir"],
)
def test_01_canonical_cache_vs_streaming_dsp_parity_all_baselines(
    tmp_path: Path,
    baseline_id: str,
) -> None:
    """Raw EEG streamed through CausalStreamingEngine must match Branch B caches to < 1e-5."""
    n_ch = 4
    sfreq = 256.0
    start_times_s = [0.0, 30.0, 90.0]
    cache_root, records, raw_map, ch_spec = _build_three_record_layer1_fixture(
        tmp_path, n_channels=n_ch, duration_s=30.0, sfreq_hz=sfreq
    )
    patient_id = records[0].patient_id
    layout = CacheLayout(cache_root)

    is_fir = baseline_id == "B2_minphase_fir"
    filter_fam = FILTER_FAMILY_MINPHASE_FIR_V1 if is_fir else FILTER_FAMILY_SOS_IIR_V1
    mb_norm = "causal_online_ewma" if baseline_id == "B3_S2" else "window_end_zscore"
    mb_tag = (
        "xds_128hz_causal_ewma_bands_channels_time"
        if baseline_id == "B3_S2"
        else "xds_128hz_causal_bands_channels_time"
    )
    l2_128_tag = "B_causal_broadband_128hz_fir" if is_fir else "B_causal_broadband_128hz"

    pipe_cfg = BranchBPipelineConfig(
        patient_id=patient_id,
        cache_root=cache_root,
        continuity_policy="physical_stream_continuity",
        gap_tolerance_s=0.05,
        filter_cfg=CausalFilterConfig(
            sfreq=sfreq,
            hp_hz=0.5,
            lp_hz=70.0,
            bandpass_order=4,
            notch_freqs=(50.0, 60.0),
            notch_q=30.0,
            init_mode="first_sample_step_free",
            filter_family=filter_fam,
        ),
        decimator_cfg=CausalDecimatorConfig(
            input_sfreq=sfreq,
            decimation_factor=2,
            numtaps=41,
            cutoff_hz=56.0,
            window="hamming",
            init_mode="first_sample_step_free",
        ),
        multiband_cfg=CausalMultibandConfig(
            sfreq=sfreq,
            band_filter_order=4,
            ds_factor=2,
            decimator_numtaps=41,
            decimator_cutoff_hz=56.0,
            init_mode="first_sample_step_free",
        ),
        multiband_normalization=mb_norm,
        online_norm_cfg=CausalOnlineNormalizerConfig(
            mode="ewma", sfreq=128.0, ewma_tau_s=30.0, eps=1e-6, clip_z=10.0, min_warmup_samples=16
        ),
        entropy_cfg=EntropyConfig(sfreq=sfreq),
        layer2_128hz_tag=l2_128_tag,
        layer4_multiband_repr_tag=mb_tag,
        build_broadband_256hz=True,
        build_broadband_128hz=True,
        build_multiband_128hz=(baseline_id in ("B3", "B3_S2")),
        build_entropy=(baseline_id in ("B1", "B2", "B3")),
        n_workers=1,
    )
    build_branch_b_causal_caches(records, pipe_cfg, channel_spec=ch_spec)

    if baseline_id == "B2_S2":
        temporal_dir = _build_b2_s2_ewma_128hz_cache(cache_root, records, start_times_s=start_times_s)
    elif baseline_id == "B1":
        temporal_dir = layout.layer2_dir(patient_id, branch="branch_b", filter_tag=pipe_cfg.effective_layer2_256hz_tag())
    elif baseline_id in ("B2", "B2_minphase_fir"):
        temporal_dir = layout.layer2_dir(patient_id, branch="branch_b", filter_tag=l2_128_tag)
    else:
        temporal_dir = layout.layer4_dir(patient_id, branch="branch_b", repr_tag=mb_tag)

    entropy_dir = layout.layer3_dir(patient_id, branch="branch_b")
    use_entropy = baseline_id in ("B1", "B2", "B3")
    ent_norm: RobustEntropyNormalizer | None = None
    if use_entropy:
        rng = np.random.default_rng(77)
        ent_norm = RobustEntropyNormalizer(iqr_clip=10.0).fit(
            rng.normal(loc=1.2, scale=0.4, size=(64, 3 * n_ch)).astype(np.float32),
            window_ids=[f"fit_w_{i}" for i in range(64)],
        )

    if baseline_id == "B1":
        model, _ = _make_tiny_vit(n_channels=n_ch, sfreq_hz=256.0, use_entropy=True, stft_pad_mode="constant")
        rep_enum = RepresentationMode.RAW_256HZ
        t_arr_name = "filtered_eeg_uv"
        per_win_z = True
        eng_rep = "raw_256hz"
        eng_norm = "window_end_zscore"
    elif baseline_id in ("B2", "B2_minphase_fir"):
        model, _ = _make_tiny_vit(
            n_channels=n_ch, sfreq_hz=128.0, use_entropy=(baseline_id == "B2"), stft_pad_mode="constant"
        )
        rep_enum = RepresentationMode.RAW_128HZ
        t_arr_name = "filtered_eeg_128hz_uv"
        per_win_z = True
        eng_rep = "broadband_128hz"
        eng_norm = "window_end_zscore"
    elif baseline_id == "B2_S2":
        model, _ = _make_tiny_vit(n_channels=n_ch, sfreq_hz=128.0, use_entropy=False, stft_pad_mode="constant")
        rep_enum = RepresentationMode.RAW_128HZ
        t_arr_name = "filtered_eeg_128hz_uv"
        per_win_z = False
        eng_rep = "broadband_128hz"
        eng_norm = "causal_ewma_zscore"
    elif baseline_id == "B3":
        model, _ = _make_tiny_tcn(n_channels=n_ch, n_bands=5, use_entropy=True, causal_padding=False)
        rep_enum = RepresentationMode.MULTIBAND_128HZ
        t_arr_name = "X_multiband"
        per_win_z = False
        eng_rep = "multiband_128hz"
        eng_norm = "window_end_zscore"
    else:  # B3_S2
        model, _ = _make_tiny_tcn(n_channels=n_ch, n_bands=5, use_entropy=False, causal_padding=True)
        rep_enum = RepresentationMode.MULTIBAND_128HZ
        t_arr_name = "X_multiband"
        per_win_z = False
        eng_rep = "multiband_128hz"
        eng_norm = "causal_ewma_zscore"

    refs = _build_window_refs_for_records(records, start_times_s=start_times_s)
    cached_by_key: dict[tuple[str, float], dict[str, Any]] = {}
    for batch in iter_streaming_record_windows(
        refs,
        temporal_layer_dir=temporal_dir,
        branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
        representation_mode=rep_enum,
        temporal_array_name=t_arr_name,
        entropy_layer_dir=entropy_dir if use_entropy else None,
        entropy_normalizer=ent_norm,
        adapter=EEGModelInputAdapter(rep_enum),
        batch_size=8,
        per_window_zscore_on_raw_256hz=per_win_z,
        use_entropy=use_entropy,
    ):
        xt = batch["inputs"]["temporal"]
        xe = batch["inputs"].get("entropy")
        with torch.inference_mode():
            out_batch = model(xt, xe)
            logits_batch = out_batch.logits.reshape(-1).cpu().numpy()
            logits_bs1 = [
                float(
                    model(
                        xt[i : i + 1],
                        None if xe is None else xe[i : i + 1],
                    ).logits.reshape(-1)[0].item()
                )
                for i in range(int(xt.shape[0]))
            ]
        for idx_i, ref in enumerate(batch["sample_refs"]):
            cached_by_key[(ref.record_id, round(float(ref.patient_end_time), 3))] = {
                "temporal": xt[idx_i : idx_i + 1].numpy(),
                "entropy": None if xe is None else xe[idx_i : idx_i + 1].numpy(),
                "logit": float(logits_bs1[idx_i]),
                "logit_bs8": float(logits_batch[idx_i]),
            }
    assert len(cached_by_key) == 15  # 3 records x 5 windows (t=10,15,20,25,30s each)

    eng_cfg = CausalStreamingEngineConfig(
        n_channels=n_ch,
        sfreq_hz=sfreq,
        window_s=10.0,
        step_s=5.0,
        representation_mode=eng_rep,
        use_entropy=use_entropy,
        filter_family=filter_fam,
        filter_init_mode="first_sample_step_free",
        use_canonical_cache_dsp=True,
        normalization_mode=eng_norm,
        ewma_tau_s=30.0,
        ewma_eps=1e-6,
        ewma_clip_z=10.0,
        ewma_min_warmup_samples=16,
        per_window_zscore_after_temporal=(eng_norm == "window_end_zscore"),
        fp32_layer_quantization=True,
        carry_state_across_records=True,
        gap_tolerance_s=0.05,
        alarm_policy=AlarmPolicyConfig(score_threshold=0.50, reset_on_record_boundary=False),
        capture_debug_tensors=True,
        device="cpu",
    )

    # Verify BOTH full-record packets AND unaligned 333-sample chunks!
    for chunk_size in (None, 333):
        eng = CausalStreamingEngine(
            config=eng_cfg,
            model=model,
            entropy_normalizer=ent_norm,
            channel_mapping_spec=ch_spec,
        )
        matched = 0
        max_temp_diff = 0.0
        max_ent_diff = 0.0
        max_logit_diff = 0.0

        for rec, t0 in zip(records, start_times_s):
            raw_uv = raw_map[rec.record_id]
            seg_id = "seg_01" if t0 < 70.0 else "seg_02"
            step_n = raw_uv.shape[1] if chunk_size is None else chunk_size
            for s0 in range(0, raw_uv.shape[1], step_n):
                sub = raw_uv[:, s0 : s0 + step_n]
                decs = eng.process_packet(
                    RawEEGStreamPacket(
                        record_id=rec.record_id,
                        ch_names=ch_spec.canonical_channels,
                        sfreq_hz=sfreq,
                        start_sample=s0,
                        samples_uv_or_volts=sub,
                        physical_start_time_s=t0 + float(s0) / sfreq,
                        segment_id=seg_id,
                    )
                )
                for d in decs:
                    key = (d.record_id, round(float(d.decision_time_s), 3))
                    if key in cached_by_key:
                        matched += 1
                        ref_item = cached_by_key[key]
                        # Note: if multiple decisions occur in one packet, capture_debug_tensors holds the last;
                        # full-record packets have multiple decisions per packet so compare logits for every decision
                        # and exact tensors whenever debug_tensors corresponds to this decision_index.
                        max_logit_diff = max(max_logit_diff, abs(d.raw_logit - ref_item["logit"]))
                        dbg = eng.last_decision_debug
                        if dbg is not None and dbg["decision_index"] == d.decision_index:
                            td = float(np.max(np.abs(dbg["temporal_tensor"] - ref_item["temporal"])))
                            max_temp_diff = max(max_temp_diff, td)
                            if use_entropy and ref_item["entropy"] is not None and dbg["entropy_tensor"] is not None:
                                ed = float(np.max(np.abs(dbg["entropy_tensor"] - ref_item["entropy"])))
                                max_ent_diff = max(max_ent_diff, ed)

        assert matched == len(cached_by_key), f"{baseline_id} chunk={chunk_size}: matched {matched} != {len(cached_by_key)}"
        assert max_temp_diff < 1e-5, f"{baseline_id} chunk={chunk_size}: max_temp_diff={max_temp_diff}"
        assert max_ent_diff < 1e-5, f"{baseline_id} chunk={chunk_size}: max_ent_diff={max_ent_diff}"
        assert max_logit_diff < 1e-5, f"{baseline_id} chunk={chunk_size}: max_logit_diff={max_logit_diff}"


# ==============================================================================
# TEST 2: FAIL-CLOSED `from_trained_fold` POSITIVE + ALL NEGATIVE GATES
# ==============================================================================
def _create_verified_trained_fold(
    fold_dir: Path,
    *,
    use_entropy: bool = False,
    stft_pad_mode: str = "constant",
    force_ltt_abstain: bool = False,
) -> dict[str, Any]:
    """Create a complete, cryptographically verified trained fold directory using real modules."""
    n_ch = 4
    model, model_cfg = _make_tiny_vit(
        n_channels=n_ch,
        sfreq_hz=128.0 if not use_entropy else 256.0,
        use_entropy=use_entropy,
        stft_pad_mode=stft_pad_mode,
        seed=91 if not use_entropy else 92,
    )
    # Give model distinct non-default weights so we prove trained weights are truly loaded
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1.13).add_(0.02)

    ent_norm: RobustEntropyNormalizer | None = None
    if use_entropy:
        rng = np.random.default_rng(505)
        ent_norm = RobustEntropyNormalizer(iqr_clip=10.0).fit(
            rng.normal(loc=0.8, scale=0.3, size=(48, 3 * n_ch)).astype(np.float32),
            window_ids=[f"tr_w_{i}" for i in range(48)],
        )

    split_path = fold_dir.parent / "split_manifest_A1.json"
    split_payload = {"schema_version": "1.0.0", "patient_id": "syn01", "protocol_id": "A1", "split_seed": 42}
    split_path.write_text(json.dumps(split_payload, indent=2, sort_keys=True), encoding="utf-8")
    split_fp = sha256_canonical(split_payload)

    ds_cfg = {
        "patient_id": "syn01",
        "protocol_id": "A1",
        "expected_sfreq_hz": 256.0,
        "temporal_sfreq_hz": 128.0 if not use_entropy else 256.0,
        "window_s": 10.0,
        "step_s": 5.0,
        "branch_mode": "branch_b_causal_streaming",
        "filter_causality": "causal_forward_only",
        "filter_family": FILTER_FAMILY_SOS_IIR_V1,
        "warmup_policy": "first_sample_step_free_2s_warmup",
        "normalization_semantics": (
            "causal_online_ewma_reset_at_gaps" if not use_entropy else "window_end_zscore"
        ),
        "representation_mode": "raw_128hz" if not use_entropy else "raw_256hz",
        "per_window_zscore_on_raw_256hz": bool(use_entropy),
    }
    train_cfg = {
        "schema_version": "6.0.0",
        "branch": "branch_b",
        "dataset": ds_cfg,
        "model": model_cfg,
        "reproducibility": {"master_seed": 42, "split_seed": 42, "train_seed": 42},
        "training": {"epochs": 1, "batch_size": 16},
    }
    cfg_path = fold_dir / "effective_train_config.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(train_cfg, sort_keys=True), encoding="utf-8")

    model_fp = compute_model_fingerprint(model_cfg)
    preproc_fp = sha256_canonical(
        {
            "branch_mode": ds_cfg["branch_mode"],
            "filter_family": ds_cfg["filter_family"],
            "representation_mode": ds_cfg["representation_mode"],
        }
    )
    seed_fp = compute_seed_fingerprint(train_seed=42, split_seed=42)
    config_fp = sha256_canonical(train_cfg)
    dataset_fp = sha256_canonical({"patient_id": "syn01", "n_records": 3})

    art_id = ArtifactIdentityContract(
        dataset_fingerprint=dataset_fp,
        split_fingerprint=split_fp,
        preprocessing_fingerprint=preproc_fp,
        model_fingerprint=model_fp,
        loss_fingerprint=sha256_canonical({"loss": "focal_huber"}),
        seed_fingerprint=seed_fp,
        experiment_config_fingerprint=config_fp,
        inference_policy_fingerprint="",
        exact_window_ids_sha256=sha256_canonical(["w0", "w1"]),
        patient_id="syn01",
        protocol_id="A1",
        fold_id=1,
        branch="branch_b",
        model_id=str(model_cfg["model_id"]),
        train_seed=42,
        split_seed=42,
    )
    ckpt_mgr = GenerationCheckpointManager(fold_dir / "checkpoints", keep_generations=2)
    best_res = ckpt_mgr.save_best_inner_val(
        model=model,
        epoch=1,
        global_step=10,
        inner_val_loss=0.25,
        config_fingerprint=config_fp,
        dataset_fingerprint=dataset_fp,
        split_fingerprint=split_fp,
        fold_id=1,
        normalizer_state=None if ent_norm is None else ent_norm.to_dict(),
        extra_metadata={"artifact_identity": art_id.to_dict(), "model_cfg": model_cfg},
    )
    ckpt_sha = str(best_res["sidecar"]["payload_sha256"])

    # Write predictions_manifest.sha256.json matching best_inner_val.pt SHA-256
    pred_dir = fold_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / "predictions_manifest.sha256.json").write_text(
        json.dumps({"checkpoint_fingerprint": ckpt_sha, "fold_id": 1}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    # Build a synthetic PredictionBundle & run real Phase04Evaluator to produce verified calibration/APT/LTT!
    rng_p = np.random.default_rng(303)
    rows: list[PredictionRow] = []

    def _add_role_rows(role: str, rec_id: str, seg_id: str, t_start: float, n_win: int, has_seizure: bool) -> None:
        seizure_t = t_start + (n_win - 4) * 5.0 + 10.0 if has_seizure else None
        for i in range(n_win):
            t0 = t_start + i * 5.0
            t1 = t0 + 10.0
            if seizure_t is not None and 60.0 < (seizure_t - t1) <= 1800.0:
                lcls = LabelClass.PREICTAL.value
                lbl = 0.85
                tts = seizure_t - t1
                ev_id: str | None = f"ev_{role}"
                logit = float(rng_p.normal(1.8, 0.35))
            else:
                lcls = LabelClass.INTERICTAL.value
                lbl = 0.0
                tts = float("nan")
                ev_id = None
                logit = float(rng_p.normal(-1.8, 0.35))
            urg = float(1.0 / (1.0 + math.exp(-logit)))
            rows.append(
                PredictionRow(
                    patient_id="syn01",
                    branch="branch_b",
                    model_id=str(model_cfg["model_id"]),
                    experiment_id="syn_exp_01",
                    fold_id=1,
                    split_role=role,
                    seed=42,
                    dataset_fingerprint=dataset_fp,
                    split_fingerprint=split_fp,
                    checkpoint_fingerprint=ckpt_sha,
                    window_id=f"{rec_id}_w{i:04d}",
                    record_id=rec_id,
                    segment_id=seg_id,
                    event_id=ev_id,
                    window_start_sample=int(i * 1280),
                    window_end_sample=int(i * 1280 + 2560),
                    patient_start_time=t0,
                    window_end_decision_time=t1,
                    continuous_target=lbl,
                    label_class=lcls,
                    tts=tts,
                    raw_logit=logit,
                    raw_prediction=urg,
                )
            )

    _add_role_rows(SplitRole.INNER_VALIDATION.value, "syn_iv_01", "seg_iv", 0.0, 90, has_seizure=True)
    _add_role_rows(SplitRole.CALIBRATION.value, "syn_cal_01", "seg_cal", 10000.0, 90, has_seizure=False)
    _add_role_rows(SplitRole.OUTER_TEST.value, "syn_test_01", "seg_test", 20000.0, 60, has_seizure=True)

    events = [
        SeizureEvent(
            event_id="ev_inner_validation",
            patient_id="syn01",
            record_id="syn_iv_01",
            filename="syn_iv_01.edf",
            seizure_index_in_file=1,
            file_onset_s=440.0,
            file_offset_s=470.0,
            patient_onset_s=440.0,
            patient_offset_s=470.0,
        ),
        SeizureEvent(
            event_id="ev_outer_test",
            patient_id="syn01",
            record_id="syn_test_01",
            filename="syn_test_01.edf",
            seizure_index_in_file=1,
            file_onset_s=290.0,
            file_offset_s=320.0,
            patient_onset_s=20290.0,
            patient_offset_s=20320.0,
        ),
    ]
    bundle = PredictionBundleValidator.validate_rows(rows, strict=True)
    eval_cfg = Phase04EvaluationConfig(
        protocol_id="A1",
        calibration_method="temperature_scaling",
        calibration_fit_role=SplitRole.INNER_VALIDATION.value,
        calibration_min_class_n=5,
        apt=APTConfig(interictal_fa_pct=5.0, min_interictal_samples=10),
        ltt=LTTConfig(
            alpha=0.0001 if force_ltt_abstain else 0.25,
            delta=0.001 if force_ltt_abstain else 0.20,
            block_duration_s=60.0,
            allow_heuristic_fallback=False,
        ),
        run_legacy_v17_comparator=False,
    )
    evaluator = Phase04Evaluator(config=eval_cfg, output_dir=fold_dir)
    eval_out = evaluator.evaluate_bundle(
        bundle,
        seizure_events=events,
        methods=("apt", "ltt"),
        resume=False,
    )
    return {
        "fold_dir": fold_dir,
        "train_config_path": cfg_path,
        "split_manifest_path": split_path,
        "model": model,
        "model_cfg": model_cfg,
        "ent_norm": ent_norm,
        "ckpt_sha": ckpt_sha,
        "eval_out": eval_out,
    }


def test_02_from_trained_fold_positive_and_fail_closed_negative_gates(tmp_path: Path) -> None:
    """Verify trained-fold factory loads exact weights/calibrator/APT/LTT and fails closed on every tamper."""
    # Positive Case A: B2_S2 zero-entropy with APT & abstained LTT (`inf`, NEVER 0.5!)
    fx_a = _create_verified_trained_fold(
        tmp_path / "fold_b2_s2",
        use_entropy=False,
        stft_pad_mode="constant",
        force_ltt_abstain=True,
    )
    eng_apt, prov_apt = CausalStreamingEngine.from_trained_fold(
        fx_a["fold_dir"],
        train_config_path=fx_a["train_config_path"],
        split_manifest_path=fx_a["split_manifest_path"],
        threshold_method="apt",
        device="cpu",
    )
    assert prov_apt["weight_mode"] == "trained_checkpoint"
    assert prov_apt["predictive_claims_valid"] is True
    assert prov_apt["checkpoint_sha256"] == fx_a["ckpt_sha"]
    assert eng_apt.config.use_entropy is False
    assert eng_apt.config.normalization_mode == "causal_ewma_zscore"
    assert eng_apt.config.effective_per_window_zscore_after_temporal is False
    assert eng_apt.dsp_diagnostics()["stft_pad_mode"] == "constant"

    # Verify exact trained model weights parity (max_abs_diff == 0.0)
    for (k_ref, v_ref), (k_got, v_got) in zip(
        sorted(fx_a["model"].state_dict().items()),
        sorted(eng_apt.model.state_dict().items()),
    ):
        assert k_ref == k_got
        assert float(torch.max(torch.abs(v_ref.cpu() - v_got.cpu())).item()) == 0.0

    # Verify exact TemperatureScalingCalibrator and APT threshold parity
    cal_dict = json.loads((fx_a["fold_dir"] / "evaluation" / "calibration" / "calibration_result.json").read_text())
    apt_dict = json.loads((fx_a["fold_dir"] / "evaluation" / "apt" / "apt_result.json").read_text())
    expected_tau = float(apt_dict["threshold_selection"]["selected_score_threshold"])
    assert math.isclose(eng_apt.config.alarm_policy.score_threshold, expected_tau, rel_tol=0.0, abs_tol=1e-12)
    assert eng_apt.calibrator.method == cal_dict["calibrator"]["method"]
    test_logits = np.array([-2.0, -0.3, 0.5, 2.4], dtype=np.float64)
    if isinstance(eng_apt.calibrator, TemperatureScalingCalibrator) and eng_apt.calibrator.status == "FITTED":
        ref_cal = TemperatureScalingCalibrator()
        ref_cal.status = "FITTED"
        ref_cal.temperature = float(cal_dict["calibrator"]["params"]["temperature"])
        ref_cal.params = dict(cal_dict["calibrator"]["params"])
        assert float(np.max(np.abs(eng_apt.calibrator.transform_arrays(raw_logits=test_logits) - ref_cal.transform_arrays(raw_logits=test_logits)))) == 0.0

    # Verify abstained LTT loads threshold == +inf (NEVER 0.5 fallback!)
    eng_ltt, prov_ltt = CausalStreamingEngine.from_trained_fold(
        fx_a["fold_dir"],
        threshold_method="ltt",
        device="cpu",
    )
    assert prov_ltt["threshold_status"] == "ABSTAINED"
    assert math.isinf(eng_ltt.config.alarm_policy.score_threshold)
    assert prov_ltt["selected_score_threshold"] == "inf"

    # Positive Case B: Entropy-enabled fold restores RobustEntropyNormalizer identically
    fx_b = _create_verified_trained_fold(tmp_path / "fold_b1_ent", use_entropy=True)
    eng_b1, prov_b1 = CausalStreamingEngine.from_trained_fold(fx_b["fold_dir"], threshold_method="apt")
    assert eng_b1.config.use_entropy is True
    assert eng_b1.entropy_normalizer is not None
    assert eng_b1.entropy_normalizer.is_fitted
    assert prov_b1["entropy_normalizer_sha256"] == fx_b["ent_norm"].fitted_window_ids_sha256_

    # Negative Gate 1: Missing best_inner_val.pt
    neg_dir = tmp_path / "neg_missing_ckpt"
    _create_verified_trained_fold(neg_dir)
    (neg_dir / "checkpoints" / "best_inner_val.pt").unlink()
    with pytest.raises(TrainedFoldContractError, match="best_inner_val.pt"):
        CausalStreamingEngine.from_trained_fold(neg_dir)

    # Negative Gate 2: Missing best_inner_val.pt.sha256.json sidecar
    neg_sc = tmp_path / "neg_missing_ckpt_sc"
    _create_verified_trained_fold(neg_sc)
    checkpoint_sha256_sidecar_path(neg_sc / "checkpoints" / "best_inner_val.pt").unlink()
    with pytest.raises(TrainedFoldContractError, match="sidecar missing"):
        CausalStreamingEngine.from_trained_fold(neg_sc)

    # Negative Gate 3: Tampered best_inner_val.pt bytes
    neg_tamper = tmp_path / "neg_tamper_ckpt"
    _create_verified_trained_fold(neg_tamper)
    p_ckpt = neg_tamper / "checkpoints" / "best_inner_val.pt"
    raw = bytearray(p_ckpt.read_bytes())
    raw[-1] ^= 0xFF
    p_ckpt.write_bytes(bytes(raw))
    with pytest.raises(TrainedFoldContractError, match="verification failed"):
        CausalStreamingEngine.from_trained_fold(neg_tamper)

    # Negative Gate 4: Mismatched model_cfg (stft_pad_mode reflect vs constant)
    neg_cfg = tmp_path / "neg_bad_model_cfg"
    _create_verified_trained_fold(neg_cfg, stft_pad_mode="constant")
    bad_cfg = yaml.safe_load((neg_cfg / "effective_train_config.yaml").read_text())
    bad_cfg["model"]["stft_pad_mode"] = "reflect"
    bad_cfg_path = neg_cfg / "bad_cfg.yaml"
    bad_cfg_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
    with pytest.raises(TrainedFoldContractError, match="model.stft_pad_mode|model_fingerprint mismatch"):
        CausalStreamingEngine.from_trained_fold(neg_cfg, train_config_path=bad_cfg_path)

    # Negative Gate 5: Missing calibration_result.json.sha256.json sidecar
    neg_cal_sc = tmp_path / "neg_cal_sc"
    _create_verified_trained_fold(neg_cal_sc)
    (neg_cal_sc / "evaluation" / "calibration" / "calibration_result.json.sha256.json").unlink()
    with pytest.raises(TrainedFoldContractError, match="sidecar"):
        CausalStreamingEngine.from_trained_fold(neg_cal_sc)

    # Negative Gate 6: Tampered apt_result.json
    neg_apt_t = tmp_path / "neg_apt_tamper"
    _create_verified_trained_fold(neg_apt_t)
    apt_p = neg_apt_t / "evaluation" / "apt" / "apt_result.json"
    apt_obj = json.loads(apt_p.read_text())
    apt_obj["threshold_selection"]["selected_score_threshold"] = 0.01
    apt_p.write_text(json.dumps(apt_obj), encoding="utf-8")
    with pytest.raises(TrainedFoldContractError, match="SHA-256 mismatch"):
        CausalStreamingEngine.from_trained_fold(neg_apt_t)

    # Negative Gate 7: Mismatched split_manifest_path fingerprint
    bad_split = tmp_path / "wrong_split.json"
    bad_split.write_text(json.dumps({"schema_version": "1.0.0", "patient_id": "other"}), encoding="utf-8")
    with pytest.raises(TrainedFoldContractError, match="Split manifest fingerprint mismatch"):
        CausalStreamingEngine.from_trained_fold(fx_a["fold_dir"], split_manifest_path=bad_split)

    # Negative Gate 8: predictions_manifest.sha256.json checkpoint_fingerprint mismatch
    neg_pm = tmp_path / "neg_pred_man"
    _create_verified_trained_fold(neg_pm)
    (neg_pm / "predictions" / "predictions_manifest.sha256.json").write_text(
        json.dumps({"checkpoint_fingerprint": "0" * 64}), encoding="utf-8"
    )
    with pytest.raises(TrainedFoldContractError, match="predictions_manifest checkpoint_fingerprint"):
        CausalStreamingEngine.from_trained_fold(neg_pm)


# ==============================================================================
# TEST 3: HARDENED v6.1.0 STREAM CHECKPOINT — ALL 10 FAIL-CLOSED GATES & FIR RESUME
# ==============================================================================
@pytest.mark.parametrize(
    "case_name",
    ["b2_s2_sos_ewma", "b3_s2_mb_ewma", "b2_minphase_fir"],
)
def test_03a_v610_bit_exact_mid_stream_resume_canonical_dsp_and_fir(
    tmp_path: Path,
    case_name: str,
) -> None:
    """Bit-exact (`max_abs_diff == 0.0`) v6.1.0 mid-stream resume for SOS EWMA, multiband EWMA & MinPhase FIR."""
    sfreq = 256.0
    n_ch = 4
    sig = _make_synthetic_signal(n_channels=n_ch, sfreq_hz=sfreq, duration_s=45.0, seed=61)
    ch_names = tuple(f"CH{c:02d}" for c in range(n_ch))

    if case_name == "b2_s2_sos_ewma":
        model, _ = _make_tiny_vit(n_channels=n_ch, sfreq_hz=128.0, use_entropy=False)
        cfg = CausalStreamingEngineConfig(
            n_channels=n_ch,
            representation_mode="broadband_128hz",
            use_entropy=False,
            filter_family=FILTER_FAMILY_SOS_IIR_V1,
            normalization_mode="causal_ewma_zscore",
            per_window_zscore_after_temporal=False,
            record_window_checksums=True,
        )
    elif case_name == "b3_s2_mb_ewma":
        model, _ = _make_tiny_tcn(n_channels=n_ch, n_bands=5, use_entropy=False, causal_padding=True)
        cfg = CausalStreamingEngineConfig(
            n_channels=n_ch,
            representation_mode="multiband_128hz",
            use_entropy=False,
            filter_family=FILTER_FAMILY_SOS_IIR_V1,
            normalization_mode="causal_ewma_zscore",
            per_window_zscore_after_temporal=False,
            record_window_checksums=True,
        )
    else:
        model, _ = _make_tiny_vit(n_channels=n_ch, sfreq_hz=128.0, use_entropy=False)
        cfg = CausalStreamingEngineConfig(
            n_channels=n_ch,
            representation_mode="broadband_128hz",
            use_entropy=False,
            filter_family=FILTER_FAMILY_MINPHASE_FIR_V1,
            normalization_mode="window_end_zscore",
            record_window_checksums=True,
        )

    eng_ref = CausalStreamingEngine(config=cfg, model=model)
    ref_decs = eng_ref.process_packet(
        RawEEGStreamPacket(
            record_id="rec_01",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=0,
            samples_uv_or_volts=sig,
            physical_start_time_s=0.0,
            segment_id="seg_01",
        )
    )

    split_s = 5431  # Unaligned mid-record sample index (odd -> tests decimator phase_offset == 1 too!)
    ckpt_path = tmp_path / f"{case_name}.ckpt.json"
    eng_a = CausalStreamingEngine(config=cfg, model=model)
    decs_a = eng_a.process_packet(
        RawEEGStreamPacket(
            record_id="rec_01",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=0,
            samples_uv_or_volts=sig[:, :split_s],
            physical_start_time_s=0.0,
            segment_id="seg_01",
        )
    )
    save_rec = eng_a.save_stream_checkpoint(ckpt_path)
    assert save_rec["schema_version"] == STREAM_CHECKPOINT_SCHEMA_VERSION
    assert Path(save_rec["checkpoint_sidecar_path"]).is_file()
    assert Path(save_rec["state_npz_sidecar_path"]).is_file()
    del eng_a

    eng_b = CausalStreamingEngine(config=cfg, model=model)
    rest_rec = eng_b.load_stream_checkpoint(ckpt_path)
    assert rest_rec["last_packet_end_sample"] == split_s
    decs_b = eng_b.process_packet(
        RawEEGStreamPacket(
            record_id="rec_01",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=split_s,
            samples_uv_or_volts=sig[:, split_s:],
            physical_start_time_s=float(split_s) / sfreq,
            segment_id="seg_01",
        )
    )
    all_res = decs_a + decs_b
    assert len(all_res) == len(ref_decs)
    for dr, ds in zip(ref_decs, all_res):
        assert dr.decision_time_s == ds.decision_time_s
        assert dr.window_feature_checksum_sha256 == ds.window_feature_checksum_sha256
        assert abs(dr.raw_logit - ds.raw_logit) == 0.0
        assert abs(dr.calibrated_score - ds.calibrated_score) == 0.0
        assert abs(dr.firing_power - ds.firing_power) == 0.0


def test_03b_v610_stream_checkpoint_all_10_fail_closed_negative_gates(tmp_path: Path) -> None:
    """Verify every single one of the 10 v6.1.0 integrity, identity, and continuity gates fails closed."""
    sfreq = 256.0
    n_ch = 4
    sig = _make_synthetic_signal(n_channels=n_ch, sfreq_hz=sfreq, duration_s=20.0, seed=88)
    ch_names = tuple(f"CH{c:02d}" for c in range(n_ch))

    rng = np.random.default_rng(19)
    ent_norm_a = RobustEntropyNormalizer(iqr_clip=10.0).fit(
        rng.normal(0.5, 0.2, size=(32, 3 * n_ch)).astype(np.float32),
        window_ids=[f"a_{i}" for i in range(32)],
    )
    ent_norm_b = RobustEntropyNormalizer(iqr_clip=10.0).fit(
        rng.normal(2.5, 0.9, size=(32, 3 * n_ch)).astype(np.float32),
        window_ids=[f"b_{i}" for i in range(32)],
    )
    cal_a = TemperatureScalingCalibrator()
    cal_a.status = "FITTED"
    cal_a.temperature = 1.25
    cal_a.params = {"temperature": 1.25}
    cal_a.fitted_window_ids_sha256 = "a" * 64
    cal_b = TemperatureScalingCalibrator()
    cal_b.status = "FITTED"
    cal_b.temperature = 2.50
    cal_b.params = {"temperature": 2.50}
    cal_b.fitted_window_ids_sha256 = "a" * 64

    model_a, _ = _make_tiny_vit(n_channels=n_ch, sfreq_hz=128.0, use_entropy=True, seed=11)
    model_b, _ = _make_tiny_vit(n_channels=n_ch, sfreq_hz=128.0, use_entropy=True, seed=22)

    cfg_a = CausalStreamingEngineConfig(
        n_channels=n_ch,
        representation_mode="broadband_128hz",
        use_entropy=True,
        normalization_mode="causal_ewma_zscore",
        per_window_zscore_after_temporal=False,
        alarm_policy=AlarmPolicyConfig(score_threshold=0.45),
    )

    eng = CausalStreamingEngine(
        config=cfg_a,
        model=model_a,
        calibrator=cal_a,
        entropy_normalizer=ent_norm_a,
    )
    split_s = 3000
    eng.process_packet(
        RawEEGStreamPacket(
            record_id="rec_01",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=0,
            samples_uv_or_volts=sig[:, :split_s],
            physical_start_time_s=0.0,
            segment_id="seg_01",
        )
    )
    base_ckpt = tmp_path / "base.ckpt.json"
    rec = eng.save_stream_checkpoint(base_ckpt)

    def _clone_bundle(name: str) -> Path:
        sub = tmp_path / name
        sub.mkdir(parents=True, exist_ok=True)
        for src_k in ("checkpoint_path", "checkpoint_sidecar_path", "state_npz_path", "state_npz_sidecar_path"):
            p = Path(rec[src_k])
            (sub / p.name).write_bytes(p.read_bytes())
        return sub / base_ckpt.name

    # Gate 1a: Missing manifest `.sha256.json` sidecar
    p1 = _clone_bundle("g1_missing_manifest_sc")
    p1.with_name(f"{p1.name}.sha256.json").unlink()
    with pytest.raises(StreamCheckpointIntegrityError, match="Missing mandatory stream checkpoint manifest sidecar"):
        CausalStreamingEngine(config=cfg_a, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(p1)

    # Gate 1b: Tampered manifest JSON
    p1b = _clone_bundle("g1_tampered_manifest")
    p1b.write_text(p1b.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(StreamCheckpointIntegrityError, match="byte_size mismatch|SHA-256 mismatch"):
        CausalStreamingEngine(config=cfg_a, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(p1b)

    # Gate 2a: Missing `.state.npz.sha256.json` sidecar
    p2a = _clone_bundle("g2_missing_npz_sc")
    p2a.with_suffix(".state.npz").with_name(f"{p2a.with_suffix('.state.npz').name}.sha256.json").unlink()
    with pytest.raises(StreamCheckpointIntegrityError, match="NPZ sidecar"):
        CausalStreamingEngine(config=cfg_a, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(p2a)

    # Gate 2b: Tampered `.state.npz` bytes
    p2b = _clone_bundle("g2_tampered_npz")
    npz_f = p2b.with_suffix(".state.npz")
    raw_npz = bytearray(npz_f.read_bytes())
    raw_npz[-1] ^= 0xAA
    npz_f.write_bytes(bytes(raw_npz))
    with pytest.raises(StreamCheckpointIntegrityError, match="SHA-256 mismatch"):
        CausalStreamingEngine(config=cfg_a, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(p2b)

    # Gate 3: Mismatched model weights (`model_checkpoint_identity`)
    with pytest.raises(StreamCheckpointIntegrityError, match="model_checkpoint_identity"):
        CausalStreamingEngine(config=cfg_a, model=model_b, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(base_ckpt)

    # Gate 4: Mismatched `engine_config_fingerprint` (ewma_tau_s changed)
    cfg_tau = CausalStreamingEngineConfig(
        n_channels=n_ch,
        representation_mode="broadband_128hz",
        use_entropy=True,
        normalization_mode="causal_ewma_zscore",
        ewma_tau_s=60.0,
        per_window_zscore_after_temporal=False,
        alarm_policy=AlarmPolicyConfig(score_threshold=0.45),
    )
    with pytest.raises(StreamCheckpointIntegrityError, match="engine_config_fingerprint"):
        CausalStreamingEngine(config=cfg_tau, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(base_ckpt)

    # Gate 5: Mismatched `filter_coefficients_sha256` (notch_q changed)
    cfg_flt = CausalStreamingEngineConfig(
        n_channels=n_ch,
        representation_mode="broadband_128hz",
        use_entropy=True,
        normalization_mode="causal_ewma_zscore",
        notch_q=25.0,
        per_window_zscore_after_temporal=False,
        alarm_policy=AlarmPolicyConfig(score_threshold=0.45),
    )
    with pytest.raises(StreamCheckpointIntegrityError, match="engine_config_fingerprint|filter_coefficients_sha256"):
        CausalStreamingEngine(config=cfg_flt, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(base_ckpt)

    # Gate 6: Mismatched `representation_fingerprint` (model stft_pad_mode changed while weights/config kept)
    model_refl, _ = _make_tiny_vit(n_channels=n_ch, sfreq_hz=128.0, use_entropy=True, stft_pad_mode="reflect", seed=11)
    model_refl.load_state_dict(model_a.state_dict())
    with pytest.raises(StreamCheckpointIntegrityError, match="representation_fingerprint"):
        CausalStreamingEngine(config=cfg_a, model=model_refl, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(base_ckpt)

    # Gate 7: Mismatched `entropy_normalizer_identity`
    with pytest.raises(StreamCheckpointIntegrityError, match="entropy_normalizer_identity"):
        CausalStreamingEngine(config=cfg_a, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_b).load_stream_checkpoint(base_ckpt)

    # Gate 8: Mismatched `calibrator_identity`
    with pytest.raises(StreamCheckpointIntegrityError, match="calibrator_identity"):
        CausalStreamingEngine(config=cfg_a, model=model_a, calibrator=cal_b, entropy_normalizer=ent_norm_a).load_stream_checkpoint(base_ckpt)

    # Gate 9: Mismatched `threshold_policy_identity`
    cfg_thr = CausalStreamingEngineConfig(
        n_channels=n_ch,
        representation_mode="broadband_128hz",
        use_entropy=True,
        normalization_mode="causal_ewma_zscore",
        per_window_zscore_after_temporal=False,
        alarm_policy=AlarmPolicyConfig(score_threshold=0.80),
    )
    with pytest.raises(StreamCheckpointIntegrityError, match="engine_config_fingerprint|threshold_policy_identity"):
        CausalStreamingEngine(config=cfg_thr, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_a).load_stream_checkpoint(base_ckpt)

    # Gate 10: Discontinuous `start_sample` after restore without physical recording gap -> fail closed!
    eng_cont = CausalStreamingEngine(
        config=cfg_a, model=model_a, calibrator=cal_a, entropy_normalizer=ent_norm_a
    )
    eng_cont.load_stream_checkpoint(base_ckpt)
    with pytest.raises(StreamCheckpointIntegrityError, match="Discontinuous start_sample"):
        eng_cont.process_packet(
            RawEEGStreamPacket(
                record_id="rec_01",
                ch_names=ch_names,
                sfreq_hz=sfreq,
                start_sample=split_s + 50,  # Wrong start_sample with continuous physical_start_time_s!
                samples_uv_or_volts=sig[:, split_s : split_s + 256],
                physical_start_time_s=float(split_s) / sfreq,
                segment_id="seg_01",
            )
        )
    # Also reject contiguous next record starting mid-file (start_sample != 0)
    with pytest.raises(StreamCheckpointIntegrityError, match="must begin at start_sample=0"):
        eng_cont.process_packet(
            RawEEGStreamPacket(
                record_id="rec_02",
                ch_names=ch_names,
                sfreq_hz=sfreq,
                start_sample=128,
                samples_uv_or_volts=sig[:, :256],
                physical_start_time_s=float(split_s) / sfreq,
                segment_id="seg_01",
            )
        )


# ==============================================================================
# TEST 4: StreamGenerationCheckpointManager (>= 2 GENERATIONS, FALLBACK & DURABLE SYNC)
# ==============================================================================
def test_04_stream_generation_checkpoint_manager_fallback_and_durable_sync(tmp_path: Path) -> None:
    """Verify >= 2 generations, pruning, DurableCloudSyncManager mirroring, and automatic verified fallback."""
    sfreq = 256.0
    n_ch = 4
    sig = _make_synthetic_signal(n_channels=n_ch, sfreq_hz=sfreq, duration_s=50.0, seed=404)
    ch_names = tuple(f"CH{c:02d}" for c in range(n_ch))
    model, _ = _make_tiny_vit(n_channels=n_ch, sfreq_hz=128.0, use_entropy=False)

    cfg = CausalStreamingEngineConfig(
        n_channels=n_ch,
        representation_mode="broadband_128hz",
        use_entropy=False,
        normalization_mode="causal_ewma_zscore",
        per_window_zscore_after_temporal=False,
        record_window_checksums=True,
    )

    with pytest.raises(ValueError, match="keep_generations must be >= 2"):
        StreamGenerationCheckpointManager(tmp_path / "bad_mgr", keep_generations=1)

    # Full uninterrupted reference run
    eng_ref = CausalStreamingEngine(config=cfg, model=model)
    ref_decs = eng_ref.process_packet(
        RawEEGStreamPacket(
            record_id="rec_01",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=0,
            samples_uv_or_volts=sig,
            physical_start_time_s=0.0,
            segment_id="seg_01",
        )
    )

    # Save 3 generations at unaligned cuts: 3100, 6200, 9300 samples with durable filesystem mirror
    ckpt_dir = tmp_path / "stream_ckpts"
    mirror_dir = tmp_path / "durable_mirror"
    sync_mgr = DurableCloudSyncManager(durable_sync_dir=mirror_dir)
    mgr = StreamGenerationCheckpointManager(ckpt_dir, keep_generations=2, durable_sync=sync_mgr)

    cuts = [3100, 6200, 9300]
    eng_run = CausalStreamingEngine(config=cfg, model=model)
    prev = 0
    gen_receipts: list[dict[str, Any]] = []
    decs_before_cut2: list[Any] = []
    for idx, cut in enumerate(cuts):
        emitted = eng_run.process_packet(
            RawEEGStreamPacket(
                record_id="rec_01",
                ch_names=ch_names,
                sfreq_hz=sfreq,
                start_sample=prev,
                samples_uv_or_volts=sig[:, prev:cut],
                physical_start_time_s=float(prev) / sfreq,
                segment_id="seg_01",
            )
        )
        if idx <= 1:
            decs_before_cut2.extend(emitted)
        gen_receipts.append(mgr.save_generation(eng_run, reason=f"cut_{idx + 1}"))
        prev = cut

    # Gen 1 pruned; Gens 2 & 3 retained; latest_stream_manifest + mirror verified!
    assert gen_receipts[-1]["generation_id"] == "stream_gen_000003"
    assert gen_receipts[-1]["retained_generations"] == ["stream_gen_000002", "stream_gen_000003"]
    assert gen_receipts[-1]["pruned_generations"] == ["stream_gen_000001"]
    assert not (ckpt_dir / "stream_gen_000001.ckpt.json").exists()
    assert (ckpt_dir / "stream_gen_000002.ckpt.json").is_file()
    assert (ckpt_dir / "stream_gen_000003.ckpt.json").is_file()
    assert (mirror_dir / "stream_checkpoints" / "latest_stream_manifest.json").is_file()
    assert (mirror_dir / "stream_checkpoints" / "stream_gen_000003.ckpt.state.npz").is_file()

    # Corrupt latest generation (gen 3) NPZ -> load_latest_valid MUST automatically fall back to gen 2!
    gen3_npz = ckpt_dir / "stream_gen_000003.ckpt.state.npz"
    raw_g3 = bytearray(gen3_npz.read_bytes())
    raw_g3[0] ^= 0xFF
    gen3_npz.write_bytes(bytes(raw_g3))

    eng_fb = CausalStreamingEngine(config=cfg, model=model)
    fb_rec = mgr.load_latest_valid(eng_fb)
    assert fb_rec["restored_generation_id"] == "stream_gen_000002"
    assert fb_rec["used_fallback"] is True
    assert len(fb_rec["fallback_errors"]) == 1
    assert fb_rec["last_packet_end_sample"] == cuts[1]

    # Replay suffix from cut[1] -> end and assert bit-exact parity (`max_abs_diff == 0.0`) with ref!
    decs_after_cut2 = eng_fb.process_packet(
        RawEEGStreamPacket(
            record_id="rec_01",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=cuts[1],
            samples_uv_or_volts=sig[:, cuts[1] :],
            physical_start_time_s=float(cuts[1]) / sfreq,
            segment_id="seg_01",
        )
    )
    replayed = decs_before_cut2 + decs_after_cut2
    assert len(replayed) == len(ref_decs)
    for dr, ds in zip(ref_decs, replayed):
        assert dr.decision_time_s == ds.decision_time_s
        assert dr.window_feature_checksum_sha256 == ds.window_feature_checksum_sha256
        assert abs(dr.raw_logit - ds.raw_logit) == 0.0

    # Corrupt latest_stream_manifest.json itself -> STILL recovers cleanly from intact gen 2!
    mgr.latest_manifest_path.write_text("{corrupt", encoding="utf-8")
    eng_fb2 = CausalStreamingEngine(config=cfg, model=model)
    fb_rec2 = mgr.load_latest_valid(eng_fb2)
    assert fb_rec2["restored_generation_id"] == "stream_gen_000002"
    assert fb_rec2["used_fallback"] is True
    assert fb_rec2["latest_manifest_error"] is not None

    # Corrupt remaining gen 2 as well -> fails closed with StreamCheckpointIntegrityError!
    gen2_npz = ckpt_dir / "stream_gen_000002.ckpt.state.npz"
    raw_g2 = bytearray(gen2_npz.read_bytes())
    raw_g2[0] ^= 0xFF
    gen2_npz.write_bytes(bytes(raw_g2))
    eng_dead = CausalStreamingEngine(config=cfg, model=model)
    with pytest.raises(StreamCheckpointIntegrityError, match="All .* stream checkpoint generations failed"):
        mgr.load_latest_valid(eng_dead)
