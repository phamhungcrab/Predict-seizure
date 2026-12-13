"""Phase 06 Wave 1C tests: No-Oracle streaming engine, past-only threshold, mid-stream bit-exact resume & notebook (`P06-D, P06-H, P06-I, P06-L`)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.schema import RecordMetadata, SeizureEvent
from src.evaluation.alarm_policy import AlarmPolicyConfig
from src.models import build_model_from_config
from src.streaming.demo_viz import render_streaming_replay_demo
from src.streaming.engine import (
    CausalStreamingEngine,
    CausalStreamingEngineConfig,
    NoOracleViolationError,
    RawEEGStreamPacket,
    run_streaming_benchmark,
)
from src.streaming.online_threshold import (
    OnlineThresholdConfig,
    PastOnlyAdaptiveThresholdController,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_eeg(
    *,
    n_channels: int = 4,
    sfreq_hz: float = 256.0,
    duration_s: float = 45.0,
    seed: int = 42,
) -> tuple[np.ndarray, tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * sfreq_hz))
    t = np.arange(n_samples, dtype=np.float64) / float(sfreq_hz)
    data = np.zeros((n_channels, n_samples), dtype=np.float64)
    for c in range(n_channels):
        data[c] = (
            15.0 * np.sin(2.0 * math.pi * (9.0 + 0.5 * c) * t)
            + 8.0 * np.sin(2.0 * math.pi * 20.0 * t + 0.3 * c)
            + 4.0 * np.sin(2.0 * math.pi * 60.0 * t)
            + rng.normal(0.0, 3.0, size=n_samples)
        )
    ch_names = tuple(f"CH{c:02d}" for c in range(n_channels))
    return data, ch_names


def _make_tiny_tcn(n_channels: int = 4, n_bands: int = 5, *, causal_padding: bool = False) -> torch.nn.Module:
    torch.manual_seed(17)
    model = build_model_from_config(
        {
            "model_id": "cnn_tcn",
            "n_bands": n_bands,
            "n_channels": n_channels,
            "use_entropy": False,
            "stem_branch_channels": 4,
            "stem_channels": 8,
            "tcn_channels": 8,
            "dilations": [1, 2, 4],
            "temporal_proj_dim": 8,
            "fusion_hidden": 8,
            "causal_padding": causal_padding,
        }
    )
    model.eval()
    return model


def _make_tiny_vit(n_channels: int = 4, sfreq_hz: float = 256.0, *, use_entropy: bool = False) -> torch.nn.Module:
    torch.manual_seed(23)
    model = build_model_from_config(
        {
            "model_id": "eeg_vit",
            "n_bands": 1,
            "n_channels": n_channels,
            "use_entropy": use_entropy,
            "temporal_sfreq_hz": sfreq_hz,
            "d_model": 16,
            "n_layers": 1,
            "n_heads": 2,
            "ffn_dim": 32,
            "temporal_proj_dim": 16,
            "fusion_hidden": 16,
        }
    )
    model.eval()
    return model


# ==============================================================================
# TEST 1: STRICT NO-ORACLE STREAMING GUARD (P06-D TEST 6)
# ==============================================================================
def test_01_no_oracle_violation_guard_rejects_all_oracle_fields() -> None:
    """Reject tts, label_class, event_id, seizure_onset, is_ictal, and is_postictal fail-closed."""
    data, ch_names = _make_synthetic_eeg(n_channels=4, duration_s=15.0)
    model = _make_tiny_tcn(n_channels=4, n_bands=5)
    eng = CausalStreamingEngine(
        config=CausalStreamingEngineConfig(
            n_channels=4,
            representation_mode="multiband_128hz",
            use_entropy=False,
        ),
        model=model,
    )

    base_dict = {
        "record_id": "syn_rec_01",
        "ch_names": ch_names,
        "sfreq_hz": 256.0,
        "start_sample": 0,
        "samples_uv_or_volts": data[:, :256],
        "physical_start_time_s": 0.0,
    }

    for forbidden_key, forbidden_val in (
        ("tts", 120.0),
        ("label_class", "preictal"),
        ("event_id", "chb01_evt_01"),
        ("seizure_onset", 2996.0),
        ("is_ictal", True),
        ("is_postictal", False),
    ):
        bad_payload = dict(base_dict)
        bad_payload[forbidden_key] = forbidden_val
        with pytest.raises(NoOracleViolationError):
            RawEEGStreamPacket.from_mapping(bad_payload)
        with pytest.raises(NoOracleViolationError):
            eng.process_packet(bad_payload)

        with pytest.raises(NoOracleViolationError):
            RawEEGStreamPacket(
                record_id="syn_rec_01",
                ch_names=ch_names,
                sfreq_hz=256.0,
                start_sample=0,
                samples_uv_or_volts=data[:, :256],
                physical_start_time_s=0.0,
                extra_metadata={forbidden_key: forbidden_val},
            )

    # Clean oracle-free packet succeeds and produces decisions across full stream
    clean_pkt = RawEEGStreamPacket.from_mapping(
        {
            **base_dict,
            "samples_uv_or_volts": data,
            "extra_metadata": {"sensor_gain_verified": True},
        }
    )
    decs = eng.process_packet(clean_pkt)
    assert len(decs) == 2  # 15s @ 10s window, 5s step -> t=10s, t=15s


# ==============================================================================
# TEST 2: PAST-ONLY ADAPTIVE THRESHOLD CAUSALITY & ANTI-PREICTAL FREEZE (P06-H)
# ==============================================================================
def test_02_past_only_adaptive_threshold_strict_causality_and_preictal_freeze_guard() -> None:
    """Verify strict past-only causality, guard-delay maturation, preictal plateau freeze & state resume."""
    cfg = OnlineThresholdConfig(
        tau_init=0.50,
        target_percentile=95.0,
        rolling_window_s=600.0,
        step_s=5.0,
        guard_delay_s=20.0,
        min_quiescent_samples=10,
        ewma_alpha=0.25,
        fp_freeze_ceiling=0.20,
        tau_min=0.05,
        tau_max=0.95,
    )

    # 1. Strict past-only causality: perturb future scores after t=100s -> identical tau_used for t <= 100s
    times = [float(10 + 5 * k) for k in range(40)]  # 10s .. 205s
    rng = np.random.default_rng(7)
    scores_a = list(rng.uniform(0.10, 0.35, size=len(times)))
    scores_b = list(scores_a)
    for idx, t in enumerate(times):
        if t > 100.0:
            scores_b[idx] = 0.99  # Massive future surge

    c_a = PastOnlyAdaptiveThresholdController(cfg)
    c_b = PastOnlyAdaptiveThresholdController(cfg)
    taus_a: list[float] = []
    taus_b: list[float] = []
    for t, sa, sb in zip(times, scores_a, scores_b):
        ra = c_a.step(decision_time_s=t, score=sa, firing_power=0.0, alarm_active=False, refractory_active=False)
        rb = c_b.step(decision_time_s=t, score=sb, firing_power=0.0, alarm_active=False, refractory_active=False)
        if t <= 100.0:
            taus_a.append(ra.tau_used)
            taus_b.append(rb.tau_used)

    assert np.max(np.abs(np.asarray(taus_a) - np.asarray(taus_b))) == 0.0
    # Quiescent low-score regime pulls tau smoothly downward from 0.50 toward ~0.34
    assert taus_a[-1] < 0.45

    # 2. Anti-preictal-absorption freeze guard: rising preictal plateau freezes baseline updates
    tau_before_plateau = c_a.tau_current
    buf_len_before = c_a.n_quiescent_baseline
    pending_before = c_a.n_pending_guard

    t_base = times[-1]
    for step_k in range(1, 12):
        rcpt = c_a.step(
            decision_time_s=t_base + 5.0 * step_k,
            score=0.72,  # >= tau_current AND rising FP
            firing_power=0.25,  # >= fp_freeze_ceiling (0.20)
            alarm_active=(step_k >= 6),
            refractory_active=False,
        )
        assert rcpt.frozen is True
        assert rcpt.admitted_to_pending is False
        assert rcpt.baseline_updated is False
        assert rcpt.tau_after == tau_before_plateau
    assert c_a.tau_current == tau_before_plateau
    assert c_a.n_pending_guard <= pending_before

    # 3. Exact serialization / resume parity
    state = c_a.get_state()
    c_restored = PastOnlyAdaptiveThresholdController.from_state(state)
    for step_k in range(12, 18):
        t_now = t_base + 5.0 * step_k
        r1 = c_a.step(decision_time_s=t_now, score=0.20, firing_power=0.0, alarm_active=False, refractory_active=False)
        r2 = c_restored.step(decision_time_s=t_now, score=0.20, firing_power=0.0, alarm_active=False, refractory_active=False)
        assert r1 == r2
    assert buf_len_before > 0


# ==============================================================================
# TEST 3: END-TO-END FUTURE PERTURBATION & CHUNK-BOUNDARY INVARIANCE (P06-D)
# ==============================================================================
@pytest.mark.parametrize(
    "model_kind,rep_mode,norm_mode",
    [
        ("cnn_tcn", "multiband_128hz", "window_end_zscore"),
        ("cnn_tcn_causal", "multiband_128hz", "causal_ewma_zscore"),
        ("eeg_vit_256", "raw_256hz", "window_end_zscore"),
        ("eeg_vit_128", "broadband_128hz", "window_end_zscore"),
    ],
)
def test_03_end_to_end_future_perturbation_and_chunk_invariance_cnn_tcn_and_eeg_vit(
    model_kind: str,
    rep_mode: str,
    norm_mode: str,
) -> None:
    """Perturbing raw samples at t' > t_cutoff yields max_abs_diff == 0.0 on all decisions <= t_cutoff."""
    sfreq = 256.0
    n_ch = 4
    sig_clean, ch_names = _make_synthetic_eeg(n_channels=n_ch, sfreq_hz=sfreq, duration_s=45.0, seed=101)
    cutoff_s = 25.0
    cutoff_idx = int(round(cutoff_s * sfreq))

    sig_pert = sig_clean.copy()
    sig_pert[:, cutoff_idx:] += 4000.0 * np.sin(
        2.0 * math.pi * 17.0 * (np.arange(sig_clean.shape[1] - cutoff_idx) / sfreq)
    )
    sig_pert[:, cutoff_idx : cutoff_idx + 8] += 9000.0

    if model_kind == "cnn_tcn":
        model = _make_tiny_tcn(n_channels=n_ch, n_bands=5, causal_padding=False)
    elif model_kind == "cnn_tcn_causal":
        model = _make_tiny_tcn(n_channels=n_ch, n_bands=5, causal_padding=True)
    elif model_kind == "eeg_vit_256":
        model = _make_tiny_vit(n_channels=n_ch, sfreq_hz=256.0, use_entropy=False)
    else:
        model = _make_tiny_vit(n_channels=n_ch, sfreq_hz=128.0, use_entropy=False)

    cfg = CausalStreamingEngineConfig(
        n_channels=n_ch,
        sfreq_hz=sfreq,
        window_s=10.0,
        step_s=5.0,
        representation_mode=rep_mode,
        use_entropy=False,
        normalization_mode=norm_mode,
        record_window_checksums=True,
        device="cpu",
    )

    def _stream(arr: np.ndarray, chunk_size: int) -> list[Any]:
        eng = CausalStreamingEngine(config=cfg, model=model)
        out = []
        for s0 in range(0, arr.shape[1], chunk_size):
            sub = arr[:, s0 : s0 + chunk_size]
            out.extend(
                eng.process_packet(
                    RawEEGStreamPacket(
                        record_id="rec_01",
                        ch_names=ch_names,
                        sfreq_hz=sfreq,
                        start_sample=s0,
                        samples_uv_or_volts=sub,
                        physical_start_time_s=float(s0) / sfreq,
                    )
                )
            )
        eng.finalize_stream()
        return out

    decs_clean = _stream(sig_clean, chunk_size=256)
    decs_pert = _stream(sig_pert, chunk_size=256)
    pre_clean = [d for d in decs_clean if d.decision_time_s <= cutoff_s + 1e-9]
    pre_pert = [d for d in decs_pert if d.decision_time_s <= cutoff_s + 1e-9]
    assert len(pre_clean) == 4  # t=10, 15, 20, 25 s
    assert len(pre_pert) == len(pre_clean)

    for dc, dp in zip(pre_clean, pre_pert):
        assert dc.decision_time_s == dp.decision_time_s
        assert dc.window_feature_checksum_sha256 == dp.window_feature_checksum_sha256
        assert abs(dc.raw_logit - dp.raw_logit) == 0.0
        assert abs(dc.calibrated_score - dp.calibrated_score) == 0.0
        assert abs(dc.firing_power - dp.firing_power) == 0.0
        assert dc.alarm_active == dp.alarm_active

    # Chunk-boundary invariance across arbitrary unaligned chunk lengths (7, 333 vs 256)
    for csz in (7, 333):
        decs_chunk = _stream(sig_clean, chunk_size=csz)
        assert [d.decision_time_s for d in decs_chunk] == [d.decision_time_s for d in decs_clean]
        max_diff = max(abs(a.raw_logit - b.raw_logit) for a, b in zip(decs_clean, decs_chunk))
        assert max_diff < 1e-5


# ==============================================================================
# TEST 4: MID-STREAM CHECKPOINT / DESTROY / RESTORE BIT-EXACTNESS (P06-D TEST 5)
# ==============================================================================
def test_04_mid_stream_checkpoint_destroy_restore_exact_zero_diff(tmp_path: Path) -> None:
    """Stopping mid-EDF, destroying engine, restoring from disk & replaying suffix yields max_abs_diff == 0.0."""
    sfreq = 256.0
    n_ch = 4
    sig, ch_names = _make_synthetic_eeg(n_channels=n_ch, sfreq_hz=sfreq, duration_s=95.0, seed=55)
    model = _make_tiny_tcn(n_channels=n_ch, n_bands=5, causal_padding=True)
    # Shift urgency head bias positive (preserving non-zero input-dependent weights)
    # so active alarm onsets & Firing Power transitions fire across the mid-stream split.
    with torch.no_grad():
        model.urgency_head.bias.fill_(10.0)

    cfg = CausalStreamingEngineConfig(
        n_channels=n_ch,
        sfreq_hz=sfreq,
        window_s=10.0,
        step_s=5.0,
        representation_mode="multiband_128hz",
        use_entropy=False,
        normalization_mode="causal_ewma_zscore",
        alarm_policy=AlarmPolicyConfig(
            score_threshold=0.50,
            fp_thr_on=0.50,
            fp_thr_off=0.25,
            fp_window_s=30.0,
            step_s=5.0,
            suppression_s=60.0,
            fp_warmup_policy="fixed_denominator",
        ),
        threshold_mode="past_only_adaptive",
        online_threshold_config=OnlineThresholdConfig(
            tau_init=0.50,
            step_s=5.0,
            guard_delay_s=10.0,
            min_quiescent_samples=3,
        ),
        record_window_checksums=True,
        device="cpu",
    )

    # Reference uninterrupted run (including a 15s physical gap at t=60s!)
    gap_sample = int(60.0 * sfreq)
    seg1 = sig[:, :gap_sample]
    seg2 = sig[:, gap_sample:]

    eng_ref = CausalStreamingEngine(config=cfg, model=model)
    ref_decs = []
    ref_decs.extend(
        eng_ref.process_packet(
            RawEEGStreamPacket(
                record_id="rec_01",
                ch_names=ch_names,
                sfreq_hz=sfreq,
                start_sample=0,
                samples_uv_or_volts=seg1,
                physical_start_time_s=0.0,
            )
        )
    )
    ref_decs.extend(
        eng_ref.process_packet(
            RawEEGStreamPacket(
                record_id="rec_02",
                ch_names=ch_names,
                sfreq_hz=sfreq,
                start_sample=0,
                samples_uv_or_volts=seg2,
                physical_start_time_s=75.0,  # 15.0s physical recording gap!
            )
        )
    )
    ref_eps = eng_ref.finalize_stream()
    assert any(d.gap_reset_triggered for d in ref_decs)
    assert len(ref_eps) >= 1

    # Interrupted run: stop mid-segment-1 at unaligned sample index 9417 (36.785s), save checkpoint, destroy engine!
    split_s = 9417
    ckpt_path = tmp_path / "midstream_state.json"

    eng_a = CausalStreamingEngine(config=cfg, model=model)
    decs_a = eng_a.process_packet(
        RawEEGStreamPacket(
            record_id="rec_01",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=0,
            samples_uv_or_volts=seg1[:, :split_s],
            physical_start_time_s=0.0,
        )
    )
    ckpt_meta = eng_a.save_stream_checkpoint(ckpt_path)
    assert Path(ckpt_meta["checkpoint_path"]).is_file()
    assert Path(ckpt_meta["state_npz_path"]).is_file()
    del eng_a

    # Brand-new engine instance restores state from disk and replays exact suffix + post-gap segment
    eng_b = CausalStreamingEngine(config=cfg, model=model)
    eng_b.load_stream_checkpoint(ckpt_path)
    decs_b1 = eng_b.process_packet(
        RawEEGStreamPacket(
            record_id="rec_01",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=split_s,
            samples_uv_or_volts=seg1[:, split_s:],
            physical_start_time_s=float(split_s) / sfreq,
        )
    )
    decs_b2 = eng_b.process_packet(
        RawEEGStreamPacket(
            record_id="rec_02",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=0,
            samples_uv_or_volts=seg2,
            physical_start_time_s=75.0,
        )
    )
    resumed_eps = eng_b.finalize_stream()
    resumed_decs = decs_a + decs_b1 + decs_b2

    assert len(resumed_decs) == len(ref_decs)
    for dr, ds in zip(ref_decs, resumed_decs):
        assert dr.decision_time_s == ds.decision_time_s
        assert dr.window_feature_checksum_sha256 == ds.window_feature_checksum_sha256
        assert abs(dr.raw_logit - ds.raw_logit) == 0.0
        assert abs(dr.raw_prediction - ds.raw_prediction) == 0.0
        assert abs(dr.calibrated_score - ds.calibrated_score) == 0.0
        assert abs(dr.threshold_used - ds.threshold_used) == 0.0
        assert abs(dr.firing_power - ds.firing_power) == 0.0
        assert dr.alarm_active == ds.alarm_active
        assert dr.alarm_onset_emitted == ds.alarm_onset_emitted
        assert dr.refractory_active == ds.refractory_active
        assert dr.gap_reset_triggered == ds.gap_reset_triggered
    assert [e["onset_decision_time"] for e in resumed_eps] == [e["onset_decision_time"] for e in ref_eps]

    # Tampered NPZ checksum must fail closed
    npz_file = Path(ckpt_meta["state_npz_path"])
    raw_bytes = bytearray(npz_file.read_bytes())
    raw_bytes[-1] ^= 0xFF
    npz_file.write_bytes(bytes(raw_bytes))
    eng_bad = CausalStreamingEngine(config=cfg, model=model)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        eng_bad.load_stream_checkpoint(ckpt_path)


# ==============================================================================
# TEST 5: batch_size=1 LATENCY BENCHMARKER, DEMO VIZ, CLI & NOTEBOOK CONTRACT
# ==============================================================================
def test_05_batch_size_1_benchmark_demo_viz_cli_and_notebook_contract(tmp_path: Path) -> None:
    """Verify accelerated & wall-clock paced batch_size=1 profiling, <250KB demo PNG, CLI & notebook AST."""
    sfreq = 256.0
    n_ch = 4
    sig, ch_names = _make_synthetic_eeg(n_channels=n_ch, sfreq_hz=sfreq, duration_s=25.0, seed=99)
    model = _make_tiny_vit(n_channels=n_ch, sfreq_hz=256.0, use_entropy=False)

    pkts = [
        RawEEGStreamPacket(
            record_id="bench_rec",
            ch_names=ch_names,
            sfreq_hz=sfreq,
            start_sample=s0,
            samples_uv_or_volts=sig[:, s0 : s0 + 256],
            physical_start_time_s=float(s0) / sfreq,
        )
        for s0 in range(0, sig.shape[1], 256)
    ]

    cfg = CausalStreamingEngineConfig(
        n_channels=n_ch,
        sfreq_hz=sfreq,
        window_s=10.0,
        step_s=5.0,
        representation_mode="raw_256hz",
        use_entropy=False,
        device="cpu",
    )

    # 1. Accelerated replay benchmark
    eng_acc = CausalStreamingEngine(config=cfg, model=model)
    decs_acc, rep_acc = run_streaming_benchmark(engine=eng_acc, packets=pkts, pacing_mode="accelerated")
    assert rep_acc["batch_size"] == 1
    assert rep_acc["n_decisions"] == 4
    assert rep_acc["deadline_misses_gt_5000ms"] == 0
    assert rep_acc["dropped_windows"] == 0
    budget = rep_acc["latency_budget_separation"]
    assert budget["initial_10s_window_acquisition_s"] == 10.0
    assert budget["decision_interval_s"] == 5.0
    assert budget["filter_warmup_s"] > 0.0
    assert budget["filter_group_delay_ms"] > 0.0
    assert budget["firing_power_accumulation_s"] == 30.0
    assert budget["processing_compute_latency_ms"]["p99_ms"] < 5000.0
    assert len(rep_acc["stage_breakdown_ms"]) == 14

    # 2. Wall-clock paced benchmark (100x accelerated real-time: 25s -> ~0.25s real wall sleep)
    eng_paced = CausalStreamingEngine(config=cfg, model=model)
    _, rep_paced = run_streaming_benchmark(
        engine=eng_paced,
        packets=pkts,
        pacing_mode="wall_clock_paced",
        pacing_speedup_factor=100.0,
    )
    assert rep_paced["pacing_mode"] == "wall_clock_paced"
    assert rep_paced["wall_elapsed_s"] >= 0.18
    assert rep_paced["deadline_misses_gt_5000ms"] == 0

    # 3. Retrospective demo PNG (< 250 KB, strictly post-hoc ground-truth overlay)
    ev_posthoc = SeizureEvent(
        event_id="syn_evt_01",
        patient_id="syn01",
        record_id="bench_rec",
        filename="bench_rec.edf",
        seizure_index_in_file=1,
        file_onset_s=22.0,
        file_offset_s=24.0,
        patient_onset_s=22.0,
        patient_offset_s=24.0,
    )
    png_path = tmp_path / "demo_streaming_replay.png"
    viz_meta = render_streaming_replay_demo(
        output_path=png_path,
        decisions=[d.to_dict() for d in decs_acc],
        eeg_excerpt_uv=sig,
        eeg_excerpt_times_s=np.arange(sig.shape[1], dtype=np.float64) / sfreq,
        eeg_channel_names=ch_names,
        retrospective_seizure_events=[ev_posthoc],
        preictal_horizon_s=10.0,
        sph_s=2.0,
    )
    assert png_path.is_file()
    assert viz_meta["within_size_limit"] is True
    assert viz_meta["byte_size"] <= 250_000
    assert viz_meta["oracle_used_during_replay"] is False
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # 4. Walk-forward chronological protocol manifest check (0 future training hours!)
    from scripts.run_phase06_branch_b import (
        build_chronological_walk_forward_manifest,
        main as phase06_cli_main,
    )

    real_records = REPO_ROOT / "data_manifests" / "chb01_records.json"
    real_events = REPO_ROOT / "data_manifests" / "chb01_seizure_events.csv"
    if real_records.is_file() and real_events.is_file():
        from src.data.manifest import read_records_json, read_seizure_events_csv

        wf = build_chronological_walk_forward_manifest(
            records=read_records_json(real_records),
            seizure_events=read_seizure_events_csv(real_events),
        )
        assert wf["total_patient_seizures"] == 7
        assert len(wf["evaluated_future_seizure_event_ids"]) == 3
        assert len(wf["warmup_untested_seizure_event_ids"]) == 4
        for fold in wf["folds"]:
            assert fold["future_training_hours_after_test_onset"] == 0.0
            assert fold["max_dev_end_time_s"] <= fold["min_outer_test_start_time_s"] + 1e-3

    # CLI verify-perturbation smoke on synthetic EEG
    cli_out = tmp_path / "cli_verify"
    rc = phase06_cli_main(
        [
            "--action",
            "verify-perturbation",
            "--n-channels",
            "4",
            "--duration-s",
            "35.0",
            "--cutoff-s",
            "20.0",
            "--output-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    pert_json = json.loads(
        (cli_out / "p06_d_real_edf_perturbation_and_streaming_audit.json").read_text(encoding="utf-8")
    )
    assert pert_json["branch_a_offline_mne_perturbation"]["future_leakage_detected"] is True
    assert pert_json["branch_b_causal_streaming_perturbation"]["zero_future_leakage_verified"] is True
    assert pert_json["mid_stream_checkpoint_resume"]["bit_exact_resume_verified"] is True
    assert pert_json["no_oracle_rejection_verified"] is True

    # 5. Colab notebook structure, AST validity, pre-import git pin, 6 workflows & zero Windows paths
    import re

    nb_path = REPO_ROOT / "colab" / "06_branch_b_causal_streaming.ipynb"
    assert nb_path.is_file()
    nb_raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(nb_raw)
    assert nb["nbformat"] == 4
    all_cell_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "file:///" not in all_cell_text
    assert re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]", all_cell_text) is None
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3
    for src_code in code_cells:
        ast.parse(src_code)

    full_code = "\n".join(code_cells)
    git_pos = full_code.find("git', 'checkout'")
    src_imp_pos = full_code.find("from src.")
    assert 0 <= git_pos < src_imp_pos, "Pre-import git checkout must precede all `from src.*` imports!"
    for wf_mode in (
        "build_cache",
        "train_or_resume",
        "inference_only",
        "evaluate_only",
        "streaming_replay_demo",
        "compare_matched_a_vs_b",
    ):
        assert wf_mode in full_code
    assert "execution_verdict" in full_code
