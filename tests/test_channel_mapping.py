"""Unit tests for duplicate channel audits, auxiliary exclusion, channel mapping errors, units, and data contract."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.data.channels import (
    ChannelMappingError,
    apply_channel_mapping,
    audit_duplicate_channels_in_edf,
    build_canonical_channel_spec,
    build_channel_mapping_audit_rows,
    compare_duplicate_channel_arrays,
    detect_duplicate_channel_groups,
    is_auxiliary_channel,
    strip_mne_duplicate_suffix,
    verify_volts_to_microvolts,
)
from src.data.schema import (
    DATA_CONTRACT_VERSION,
    BranchMode,
    RepresentationKind,
    TensorRepresentationSpec,
    default_representation_catalog,
    parse_optional_float,
    parse_optional_str,
    serialize_optional_float,
    serialize_optional_str,
    validate_no_target_leakage_in_inputs,
    validate_window_input_payload,
)
from tests.test_annotations import write_synthetic_edf


def test_duplicate_channel_comparison_cases() -> None:
    rng = np.random.default_rng(123)
    sig = rng.normal(0.0, 25.0, size=2560)

    # 1. Bit-identical duplicates
    ident = compare_duplicate_channel_arrays(
        sig, sig.copy(), filename="f.edf", base_name="T8-P8", channel_a="T8-P8-0", channel_b="T8-P8-1", sfreq=256.0
    )
    assert ident.is_bit_identical is True
    assert ident.max_abs_diff_uv == 0.0
    assert abs(ident.pearson_r - 1.0) < 1e-12
    assert ident.signal_verdict == "bit_identical"

    # 2. One channel all-zero
    zero_res = compare_duplicate_channel_arrays(
        sig, np.zeros_like(sig), filename="f.edf", base_name="T8-P8", channel_a="T8-P8-0", channel_b="T8-P8-1", sfreq=256.0
    )
    assert zero_res.is_bit_identical is False
    assert zero_res.b_all_zero is True
    assert zero_res.signal_verdict == "one_channel_all_zero"
    assert math.isnan(zero_res.pearson_r)

    # 3. Distinct signals
    sig_other = rng.normal(0.0, 25.0, size=2560)
    dist = compare_duplicate_channel_arrays(
        sig, sig_other, filename="f.edf", base_name="T8-P8", channel_a="T8-P8-0", channel_b="T8-P8-1", sfreq=256.0
    )
    assert dist.is_bit_identical is False
    assert dist.signal_verdict == "distinct_signals"
    assert dist.max_abs_diff_uv > 1.0


def test_duplicate_channel_edf_real_read(tmp_path: Path) -> None:
    t = np.arange(256 * 2, dtype=np.float64) / 256.0
    s0 = 40.0 * np.sin(2.0 * np.pi * 10.0 * t)
    s1 = 25.0 * np.cos(2.0 * np.pi * 6.0 * t)
    signals = np.stack([s0, s1, s0.copy()], axis=0)
    edf = write_synthetic_edf(
        tmp_path / "dup.edf",
        channel_labels=["T8-P8", "FP1-F7", "T8-P8"],
        sfreq=256,
        n_records=2,
        record_duration_s=1,
        signals_uv=signals,
    )
    audits = audit_duplicate_channels_in_edf(edf)
    assert len(audits) == 1
    assert audits[0].base_name == "T8-P8"
    assert audits[0].channel_a == "T8-P8-0"
    assert audits[0].channel_b == "T8-P8-1"
    assert audits[0].is_bit_identical is True
    assert audits[0].max_abs_diff_uv == 0.0


def test_auxiliary_detection_and_strip_suffix() -> None:
    assert strip_mne_duplicate_suffix("T8-P8-0") == "T8-P8"
    assert strip_mne_duplicate_suffix("T8-P8-1") == "T8-P8"
    assert strip_mne_duplicate_suffix("FP1-F7") == "FP1-F7"

    for aux in ("ECG", "VNS", "EMG-0", "EOG", "-", ".", "--", "EDF Annotations", "PHOTIC"):
        assert is_auxiliary_channel(aux) is True
    for eeg in ("FP1-F7", "T8-P8-0", "FZ-CZ", "FT9-FT10", "P3-O1"):
        assert is_auxiliary_channel(eeg) is False


def test_channel_mapping_reorder_extra_duplicate_missing_and_sfreq() -> None:
    ref_raw = ["FP1-F7", "F7-T7", "T8-P8-0", "T8-P8-1", "ECG", "-"]
    spec = build_canonical_channel_spec(
        ref_raw,
        expected_sampling_rate_hz=256.0,
        patient_id="chb02",
        dedup_policy="keep_first_occurrence",
    )
    assert spec.canonical_channels == ("FP1-F7", "F7-T7", "T8-P8")
    assert set(spec.excluded_auxiliary_channels) == {"ECG", "-"}

    # Audit table rows
    rows = build_channel_mapping_audit_rows(
        ref_raw,
        spec,
        raw_edf_labels=["FP1-F7", "F7-T7", "T8-P8", "T8-P8", "ECG", "-"],
    )
    assert [r.action for r in rows] == [
        "keep_canonical",
        "keep_canonical",
        "keep_canonical",
        "drop_duplicate",
        "drop_auxiliary",
        "drop_auxiliary",
    ]

    # Reordered + extra auxiliary + duplicate channel + Volts->uV conversion
    T = 64
    raw_names = ["VNS", "T8-P8-0", "EXTRA-CH", "F7-T7", "FP1-F7", "T8-P8-1"]
    data_v = np.stack(
        [
            np.full(T, 999e-6),
            np.full(T, 30e-6),   # T8-P8-0 (kept)
            np.full(T, 888e-6),
            np.full(T, 20e-6),   # F7-T7
            np.full(T, 10e-6),   # FP1-F7
            np.full(T, 31e-6),   # T8-P8-1 (dropped duplicate)
        ],
        axis=0,
    )
    mapped_uv, out_names = apply_channel_mapping(
        data_v,
        raw_names,
        spec,
        sfreq=256.0,
        scale_from_volts=True,
    )
    assert out_names == ["FP1-F7", "F7-T7", "T8-P8"]
    assert mapped_uv.shape == (3, T)
    np.testing.assert_allclose(mapped_uv[0], 10.0)
    np.testing.assert_allclose(mapped_uv[1], 20.0)
    np.testing.assert_allclose(mapped_uv[2], 30.0)

    # Verify Volts -> uV check helper
    v_check = verify_volts_to_microvolts(data_v[[4, 3, 1]], mapped_uv)
    assert v_check["exact_match"] is True
    assert v_check["all_finite"] is True

    # Missing required canonical channel MUST raise ChannelMappingError!
    with pytest.raises(ChannelMappingError, match="Missing 1 required canonical channel"):
        apply_channel_mapping(data_v[:2], ["FP1-F7", "F7-T7"], spec, sfreq=256.0)

    # Different sampling rate MUST raise ChannelMappingError under strict_sfreq=True!
    with pytest.raises(ChannelMappingError, match="Sampling rate mismatch"):
        apply_channel_mapping(data_v, raw_names, spec, sfreq=512.0, strict_sfreq=True)

    # Reject duplicates policy raises explicitly on duplicate channel.
    strict_spec = build_canonical_channel_spec(
        ["FP1-F7", "F7-T7", "T8-P8"],
        expected_sampling_rate_hz=256.0,
        dedup_policy="reject_duplicates",
    )
    with pytest.raises(ChannelMappingError, match="Duplicate occurrences"):
        apply_channel_mapping(data_v, raw_names, strict_spec, sfreq=256.0)

    assert detect_duplicate_channel_groups(["A", "T8-P8-0", "T8-P8-1"], ["A", "T8-P8", "T8-P8"]) == {
        "T8-P8": ["T8-P8-0", "T8-P8-1"]
    }


def test_data_contract_sentinels_branch_b_and_target_leakage_guard() -> None:
    assert DATA_CONTRACT_VERSION == "1.0.0"
    catalog = default_representation_catalog(256.0, 10.0, 5)
    assert "broadband_256hz_causal_v1" in catalog
    assert "multiband_128hz_offline_v1" in catalog
    assert "spectrogram_2d_vit_adapter_v1" in catalog
    assert catalog["multiband_128hz_offline_v1"].n_time_steps == 1280
    assert catalog["broadband_256hz_causal_v1"].n_time_steps == 2560

    # Branch B MUST enforce causal_guaranteed=True.
    with pytest.raises(ValueError, match="causal_guaranteed=True"):
        TensorRepresentationSpec(
            representation_id="bad_causal",
            kind=RepresentationKind.BROADBAND_EEG,
            branch_mode=BranchMode.BRANCH_B_CAUSAL_STREAMING,
            sampling_rate_hz=256.0,
            window_duration_s=10.0,
            downsample_factor=1,
            canonical_axis_order=("batch", "channels", "time"),
            tf_keras_axis_order=("batch", "time", "channels"),
            pytorch_axis_order=("batch", "channels", "time"),
            causal_guaranteed=False,
        ).validate()

    # Sentinel round-trips
    assert serialize_optional_float(math.nan, for_csv=False) is None
    assert serialize_optional_float(math.nan, for_csv=True) == ""
    assert math.isnan(parse_optional_float(None))
    assert math.isnan(parse_optional_float(""))
    assert serialize_optional_str(None, for_csv=False) is None
    assert serialize_optional_str(None, for_csv=True) == ""
    assert parse_optional_str("") is None

    # Model input vs oracle leakage guard
    validate_window_input_payload({"temporal": np.zeros((1, 10)), "entropy": np.zeros((1, 3))}, require_known_input_keys=True)
    with pytest.raises(ValueError, match="Target/oracle metadata leakage"):
        validate_no_target_leakage_in_inputs(["temporal", "entropy", "tts", "event_id"])
