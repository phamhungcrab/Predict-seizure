"""Unit tests for summary parsing, RECORDS/SHA256SUMS, binary EDF headers, MNE, and canonical record IDs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.annotations import (
    compute_summary_duration_s,
    inspect_edf_with_mne,
    parse_clock_hms_to_seconds,
    parse_records_text,
    parse_sha256sums_text,
    parse_summary_file,
    parse_summary_text,
    read_edf_binary_header,
)
from src.data.discovery import (
    assign_canonical_record_ids,
    discover_patient_files,
    natural_edf_sort_key,
)
from src.data.integrity import compute_dataset_fingerprint, compute_sha256, verify_single_edf

REPO_ROOT = Path(__file__).resolve().parents[1]
CHB01_SUMMARY = REPO_ROOT / "EEG dataset" / "chb01" / "chb01-summary.txt"


def write_synthetic_edf(
    dest: Path,
    *,
    channel_labels: list[str],
    sfreq: int = 256,
    n_records: int = 4,
    record_duration_s: int = 1,
    start_date: str = "06.11.76",
    start_time: str = "11.42.54",
    signals_uv: np.ndarray | None = None,
) -> Path:
    """Write a standards-compliant binary EDF file for real-byte header + MNE verification."""
    ns = len(channel_labels)
    spr = int(sfreq * record_duration_s)
    header_bytes = 256 * (1 + ns)

    def _pad(val: str, width: int) -> bytes:
        raw = val.encode("ascii")[:width]
        return raw.ljust(width, b" ")

    fixed = b"".join(
        [
            _pad("0", 8),
            _pad("X X X chb99", 80),
            _pad("Startdate 06-NOV-1976 X X X", 80),
            _pad(start_date, 8),
            _pad(start_time, 8),
            _pad(str(header_bytes), 8),
            _pad("", 44),
            _pad(str(n_records), 8),
            _pad(str(record_duration_s), 8),
            _pad(str(ns), 4),
        ]
    )
    assert len(fixed) == 256

    phys_min, phys_max = -1000.0, 1000.0
    dig_min, dig_max = -2048, 2047
    ch_block = b"".join(
        [
            b"".join(_pad(lbl, 16) for lbl in channel_labels),
            b"".join(_pad("AgAgCl", 80) for _ in range(ns)),
            b"".join(_pad("uV", 8) for _ in range(ns)),
            b"".join(_pad(f"{phys_min:.1f}", 8) for _ in range(ns)),
            b"".join(_pad(f"{phys_max:.1f}", 8) for _ in range(ns)),
            b"".join(_pad(str(dig_min), 8) for _ in range(ns)),
            b"".join(_pad(str(dig_max), 8) for _ in range(ns)),
            b"".join(_pad("", 80) for _ in range(ns)),
            b"".join(_pad(str(spr), 8) for _ in range(ns)),
            b"".join(_pad("", 32) for _ in range(ns)),
        ]
    )
    assert len(ch_block) == 256 * ns

    total_samples = n_records * spr
    if signals_uv is None:
        t = np.arange(total_samples, dtype=np.float64) / float(sfreq)
        signals_uv = np.stack([50.0 * np.sin(2.0 * np.pi * (5.0 + i) * t) for i in range(ns)], axis=0)

    # Convert physical uV to 16-bit signed digital samples.
    scale = (dig_max - dig_min) / (phys_max - phys_min)
    digital = np.clip(np.round((signals_uv - phys_min) * scale + dig_min), dig_min, dig_max).astype("<i2")

    payload_chunks: list[bytes] = []
    for r in range(n_records):
        s0, s1 = r * spr, (r + 1) * spr
        for ch_i in range(ns):
            payload_chunks.append(digital[ch_i, s0:s1].tobytes())

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(fixed + ch_block + b"".join(payload_chunks))
    return dest


def test_parse_real_chb01_summary_file() -> None:
    assert CHB01_SUMMARY.is_file()
    doc = parse_summary_file(CHB01_SUMMARY)
    assert doc.patient_id == "chb01"
    assert doc.sampling_rate_hz == 256.0
    assert len(doc.channel_blocks) == 1
    assert len(doc.channel_blocks[0]) == 23
    assert doc.channel_blocks[0].count("T8-P8") == 2
    assert len(doc.files) == 42

    fmap = doc.file_map()
    assert fmap["chb01_13.edf"].start_time_hms == "23:44:29"
    assert fmap["chb01_13.edf"].end_time_hms == "24:44:29"
    assert fmap["chb01_13.edf"].duration_s == 3600.0
    assert fmap["chb01_20.edf"].duration_s == 2663.0
    assert fmap["chb01_21.edf"].duration_s == 3600.0
    assert fmap["chb01_26.edf"].duration_s == 2325.0
    assert fmap["chb01_27.edf"].duration_s == 600.0

    seizures = {
        entry.filename: [(s.start_s, s.end_s) for s in entry.seizures]
        for entry in doc.files
        if entry.seizures
    }
    assert seizures == {
        "chb01_03.edf": [(2996.0, 3036.0)],
        "chb01_04.edf": [(1467.0, 1494.0)],
        "chb01_15.edf": [(1732.0, 1772.0)],
        "chb01_16.edf": [(1015.0, 1066.0)],
        "chb01_18.edf": [(1720.0, 1810.0)],
        "chb01_21.edf": [(327.0, 420.0)],
        "chb01_26.edf": [(1862.0, 1963.0)],
    }


def test_parse_multi_channel_block_and_multi_seizure_summary() -> None:
    text = """
Data Sampling Rate: 256 Hz
*************************

Channels in EDF Files:
**********************
Channel 1: FP1-F7
Channel 2: F7-T7

File Name: chb04_01.edf
File Start Time: 23:10:00
File End Time: 25:10:00
Number of Seizures in File: 0

Channels Changed:
*****************
Channel 1: FP1-F7
Channel 2: F7-T7
Channel 3: ECG

File Name: chb04_02.edf
File Start Time: 01:10:05
File End Time: 02:10:05
Number of Seizures in File: 2
Seizure 1 Start Time: 100 seconds
Seizure 1 End Time: 145 seconds
Seizure 2 Start Time: 900 seconds
Seizure 2 End Time: 960 seconds
"""
    doc = parse_summary_text(text, patient_id="chb04")
    assert len(doc.channel_blocks) == 2
    assert doc.files[0].channels == ("FP1-F7", "F7-T7")
    assert doc.files[0].duration_s == 7200.0
    assert doc.files[1].channels == ("FP1-F7", "F7-T7", "ECG")
    assert len(doc.files[1].seizures) == 2
    assert (doc.files[1].seizures[0].start_s, doc.files[1].seizures[0].end_s) == (100.0, 145.0)
    assert (doc.files[1].seizures[1].start_s, doc.files[1].seizures[1].end_s) == (900.0, 960.0)


def test_clock_rollover_helpers_and_records_sha256_parsers() -> None:
    assert parse_clock_hms_to_seconds("24:44:29") == 24 * 3600 + 44 * 60 + 29
    assert parse_clock_hms_to_seconds("25:05:10") == 25 * 3600 + 5 * 60 + 10
    assert compute_summary_duration_s("23:30:00", "00:30:00") == 3600
    assert compute_summary_duration_s("23:44:29", "24:44:29") == 3600

    rec_text = "chb01/chb01_01.edf\nchb01/chb01_02.edf\nchb02/chb02_01.edf\n"
    assert parse_records_text(rec_text, patient_id="chb01") == ["chb01_01.edf", "chb01_02.edf"]
    assert parse_records_text(rec_text, patient_id="chb02") == ["chb02_01.edf"]

    h1 = "a" * 64
    h2 = "b" * 64
    sha_text = f"{h1}  chb01/chb01_01.edf\n{h2}  chb02/chb02_01.edf\n"
    assert parse_sha256sums_text(sha_text, patient_id="chb01") == {"chb01_01.edf": h1}


def test_binary_edf_header_mne_and_truncation_integrity(tmp_path: Path) -> None:
    edf_path = write_synthetic_edf(
        tmp_path / "chb99_01.edf",
        channel_labels=["FP1-F7", "F7-T7", "T8-P8", "T8-P8"],
        sfreq=256,
        n_records=5,
        record_duration_s=1,
        start_date="06.11.76",
        start_time="11.42.54",
    )

    hdr = read_edf_binary_header(edf_path)
    assert hdr.header_bytes == 256 * (1 + 4)
    assert hdr.n_signals == 4
    assert hdr.n_data_records == 5
    assert hdr.record_duration_s == 1.0
    assert hdr.duration_s == 5.0
    assert hdr.n_samples == 1280
    assert hdr.primary_sampling_rate_hz == 256.0
    assert hdr.channel_labels == ("FP1-F7", "F7-T7", "T8-P8", "T8-P8")
    assert hdr.size_matches_header

    mne_insp = inspect_edf_with_mne(edf_path)
    assert mne_insp.n_channels == 4
    assert mne_insp.ch_names == ("FP1-F7", "F7-T7", "T8-P8-0", "T8-P8-1")
    assert mne_insp.sfreq == 256.0
    assert mne_insp.n_times == 1280
    assert mne_insp.units_all_volts

    digest = compute_sha256(edf_path)
    meta, _, _ = verify_single_edf(
        edf_path,
        patient_id="chb99",
        record_id="chb99_rec_001",
        upstream_sha256=digest,
        expected_sfreq_hz=256.0,
    )
    assert meta.integrity_ok
    assert meta.upstream_sha256_verified is True

    # Truncate file by 10 bytes and ensure integrity verifier flags exact mismatch.
    corrupt_path = tmp_path / "chb99_02.edf"
    corrupt_path.write_bytes(edf_path.read_bytes()[:-10])
    meta_bad, _, _ = verify_single_edf(
        corrupt_path,
        patient_id="chb99",
        record_id="chb99_rec_002",
        verify_with_mne=False,
    )
    assert not meta_bad.integrity_ok
    assert any("byte_size_mismatch" in issue for issue in meta_bad.integrity_issues)


def test_canonical_record_id_is_deterministic_and_independent_of_missing_files(tmp_path: Path) -> None:
    (tmp_path / "RECORDS").write_text(
        "chb07/chb07_01.edf\nchb07/chb07_02.edf\nchb07/chb07_10.edf\n",
        encoding="utf-8",
    )
    # Only chb07_01 and chb07_10 exist locally; chb07_02 is missing!
    write_synthetic_edf(tmp_path / "chb07_01.edf", channel_labels=["FP1-F7"])
    write_synthetic_edf(tmp_path / "chb07_10.edf", channel_labels=["FP1-F7"])

    disc = discover_patient_files("chb07", search_dirs=[tmp_path])
    assert disc.ordered_filenames == ("chb07_01.edf", "chb07_02.edf", "chb07_10.edf")
    assert disc.record_ids == {
        "chb07_01.edf": "chb07_rec_001",
        "chb07_02.edf": "chb07_rec_002",
        "chb07_10.edf": "chb07_rec_003",
    }
    # chb07_10 MUST keep chb07_rec_003 even though chb07_02 is missing!
    assert disc.missing_filenames == ("chb07_02.edf",)
    assert sorted(["chb07_10.edf", "chb07_02.edf", "chb07_01.edf"], key=natural_edf_sort_key) == [
        "chb07_01.edf",
        "chb07_02.edf",
        "chb07_10.edf",
    ]
    assert assign_canonical_record_ids("chb07", ["chb07_01.edf", "chb07_02.edf"]) == {
        "chb07_01.edf": "chb07_rec_001",
        "chb07_02.edf": "chb07_rec_002",
    }
    fp1 = compute_dataset_fingerprint({"b.edf": "1" * 64, "a.edf": "2" * 64})
    fp2 = compute_dataset_fingerprint({"a.edf": "2" * 64, "b.edf": "1" * 64})
    assert fp1 == fp2
