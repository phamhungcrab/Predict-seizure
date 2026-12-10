"""Parsers for PhysioNet CHB-MIT summary/record annotations, binary EDF headers, and MNE metadata.

All parsers are patient-agnostic and handle multi-block channel definitions, 24:xx:xx+
midnight rollover timestamps, 0/1/multi-seizure blocks per file, raw 256+256*ns byte EDF
headers, and lazy MNE verification without loading EEG sample payloads into RAM.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mne

_SUMMARY_CHANNEL_RE = re.compile(r"^Channel\s+(\d+)\s*:\s*(.*)$", re.IGNORECASE)
_SUMMARY_SFREQ_RE = re.compile(r"^Data\s+Sampling\s+Rate\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*Hz", re.IGNORECASE)
_SUMMARY_FILENAME_RE = re.compile(r"^File\s+Name\s*:\s*(\S+)$", re.IGNORECASE)
_SUMMARY_START_RE = re.compile(r"^File\s+Start\s+Time\s*:\s*(\S+)$", re.IGNORECASE)
_SUMMARY_END_RE = re.compile(r"^File\s+End\s+Time\s*:\s*(\S+)$", re.IGNORECASE)
_SUMMARY_NSEIZ_RE = re.compile(r"^Number\s+of\s+Seizures\s+in\s+File\s*:\s*(\d+)$", re.IGNORECASE)
_SUMMARY_SZ_START_RE = re.compile(
    r"^Seizure(?:\s+(\d+))?\s+Start\s+Time\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds?$",
    re.IGNORECASE,
)
_SUMMARY_SZ_END_RE = re.compile(
    r"^Seizure(?:\s+(\d+))?\s+End\s+Time\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds?$",
    re.IGNORECASE,
)
_CLOCK_HMS_RE = re.compile(r"^(\d{1,3})[:.](\d{2})[:.](\d{2})$")
_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")


def parse_clock_hms_parts(hms: str) -> tuple[int, int, int]:
    """Parse HH:MM:SS or HH.MM.SS (including hours >= 24 such as 24:44:29 or 25:10:00)."""
    text = hms.strip()
    match = _CLOCK_HMS_RE.match(text)
    if not match:
        raise ValueError(f"Invalid clock timestamp '{hms}'; expected HH:MM:SS or HH.MM.SS.")
    hours, minutes, seconds = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (0 <= minutes < 60 and 0 <= seconds < 60):
        raise ValueError(f"Out-of-range minutes/seconds in timestamp '{hms}'.")
    return hours, minutes, seconds


def parse_clock_hms_to_seconds(hms: str) -> int:
    """Convert HH:MM:SS (supporting 24:xx:xx / 25:xx:xx) to total elapsed seconds."""
    hours, minutes, seconds = parse_clock_hms_parts(hms)
    return hours * 3600 + minutes * 60 + seconds


def compute_summary_duration_s(start_hms: str, end_hms: str) -> int:
    """Compute recording duration in seconds from summary start/end clock strings."""
    start_s = parse_clock_hms_to_seconds(start_hms)
    end_s = parse_clock_hms_to_seconds(end_hms)
    if end_s < start_s:
        # Handle midnight wrap such as 23:44:29 -> 00:44:29 (without 24:xx notation).
        end_s += 86400
    return int(end_s - start_s)


@dataclass(frozen=True)
class SummarySeizureSpan:
    """Single seizure onset/offset span within a recording from summary text."""

    seizure_index_in_file: int
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return float(self.end_s - self.start_s)


@dataclass(frozen=True)
class SummaryFileEntry:
    """Parsed metadata block for one EDF recording in *-summary.txt."""

    filename: str
    start_time_hms: str | None
    end_time_hms: str | None
    duration_s: float | None
    n_seizures_declared: int
    seizures: tuple[SummarySeizureSpan, ...]
    sampling_rate_hz: float | None
    channels: tuple[str, ...]
    channel_block_index: int


@dataclass(frozen=True)
class SummaryDocument:
    """Complete parsed representation of a PhysioNet *-summary.txt file."""

    patient_id: str
    sampling_rate_hz: float | None
    channel_blocks: tuple[tuple[str, ...], ...]
    files: tuple[SummaryFileEntry, ...]

    def file_map(self) -> dict[str, SummaryFileEntry]:
        return {entry.filename: entry for entry in self.files}


def _finalize_summary_entry(
    current: dict[str, Any],
    *,
    strict: bool,
) -> SummaryFileEntry:
    filename = str(current["filename"])
    start_hms: str | None = current.get("start_time_hms")
    end_hms: str | None = current.get("end_time_hms")
    duration_s: float | None = None
    if start_hms is not None and end_hms is not None:
        duration_s = float(compute_summary_duration_s(start_hms, end_hms))

    starts: list[tuple[int | None, float]] = current.get("starts", [])
    ends: list[tuple[int | None, float]] = current.get("ends", [])
    if strict and len(starts) != len(ends):
        raise ValueError(
            f"Summary seizure start/end count mismatch for '{filename}': "
            f"{len(starts)} starts vs {len(ends)} ends."
        )

    spans: list[SummarySeizureSpan] = []
    for idx, ((s_num, s_val), (e_num, e_val)) in enumerate(zip(starts, ends), start=1):
        if s_num is not None and e_num is not None and s_num != e_num and strict:
            raise ValueError(
                f"Mismatched numbered seizure index for '{filename}': start {s_num} vs end {e_num}."
            )
        if e_val <= s_val:
            raise ValueError(
                f"Invalid seizure interval for '{filename}': start={s_val}, end={e_val}."
            )
        spans.append(SummarySeizureSpan(seizure_index_in_file=idx, start_s=s_val, end_s=e_val))

    declared = int(current.get("n_seizures_declared", len(spans)))
    if strict and declared != len(spans):
        raise ValueError(
            f"Declared Number of Seizures ({declared}) != parsed spans ({len(spans)}) for '{filename}'."
        )

    return SummaryFileEntry(
        filename=filename,
        start_time_hms=start_hms,
        end_time_hms=end_hms,
        duration_s=duration_s,
        n_seizures_declared=declared,
        seizures=tuple(spans),
        sampling_rate_hz=current.get("sampling_rate_hz"),
        channels=tuple(current.get("channels", ())),
        channel_block_index=int(current.get("channel_block_index", 0)),
    )


def parse_summary_text(
    text: str,
    *,
    patient_id: str = "unknown",
    strict: bool = True,
) -> SummaryDocument:
    """Parse PhysioNet CHB-MIT *-summary.txt text supporting multi-block channels & multi-seizure files."""
    current_sfreq: float | None = None
    channel_blocks: list[tuple[str, ...]] = []
    active_channels: list[str] = []
    in_channel_block = False
    current_channel_block_index = -1

    entries: list[SummaryFileEntry] = []
    current_file: dict[str, Any] | None = None

    def _flush_channels() -> None:
        nonlocal active_channels, in_channel_block, current_channel_block_index
        if active_channels:
            channel_blocks.append(tuple(active_channels))
            current_channel_block_index = len(channel_blocks) - 1
            active_channels = []
        in_channel_block = False

    def _flush_file() -> None:
        nonlocal current_file
        if current_file is not None:
            entries.append(_finalize_summary_entry(current_file, strict=strict))
            current_file = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if in_channel_block and active_channels:
                _flush_channels()
            continue

        m_sf = _SUMMARY_SFREQ_RE.match(line)
        if m_sf:
            _flush_channels()
            _flush_file()
            current_sfreq = float(m_sf.group(1))
            continue

        if line.lower().startswith("channels in edf files") or line.lower().startswith("channels changed"):
            _flush_channels()
            _flush_file()
            in_channel_block = True
            continue

        m_ch = _SUMMARY_CHANNEL_RE.match(line)
        if m_ch:
            in_channel_block = True
            ch_label = m_ch.group(2).strip()
            active_channels.append(ch_label)
            continue

        m_fn = _SUMMARY_FILENAME_RE.match(line)
        if m_fn:
            _flush_channels()
            _flush_file()
            latest_channels = channel_blocks[current_channel_block_index] if current_channel_block_index >= 0 else ()
            current_file = {
                "filename": Path(m_fn.group(1).strip()).name,
                "start_time_hms": None,
                "end_time_hms": None,
                "n_seizures_declared": 0,
                "starts": [],
                "ends": [],
                "sampling_rate_hz": current_sfreq,
                "channels": latest_channels,
                "channel_block_index": max(0, current_channel_block_index),
            }
            continue

        if current_file is None:
            continue

        m_st = _SUMMARY_START_RE.match(line)
        if m_st:
            current_file["start_time_hms"] = m_st.group(1).strip()
            continue

        m_en = _SUMMARY_END_RE.match(line)
        if m_en:
            current_file["end_time_hms"] = m_en.group(1).strip()
            continue

        m_ns = _SUMMARY_NSEIZ_RE.match(line)
        if m_ns:
            current_file["n_seizures_declared"] = int(m_ns.group(1))
            continue

        m_szs = _SUMMARY_SZ_START_RE.match(line)
        if m_szs:
            idx_num = int(m_szs.group(1)) if m_szs.group(1) else None
            current_file["starts"].append((idx_num, float(m_szs.group(2))))
            continue

        m_sze = _SUMMARY_SZ_END_RE.match(line)
        if m_sze:
            idx_num = int(m_sze.group(1)) if m_sze.group(1) else None
            current_file["ends"].append((idx_num, float(m_sze.group(2))))
            continue

    _flush_channels()
    _flush_file()

    return SummaryDocument(
        patient_id=patient_id,
        sampling_rate_hz=current_sfreq,
        channel_blocks=tuple(channel_blocks),
        files=tuple(entries),
    )


def parse_summary_file(
    summary_path: Path | str,
    *,
    patient_id: str | None = None,
    strict: bool = True,
) -> SummaryDocument:
    """Load and parse a PhysioNet *-summary.txt file from disk."""
    path = Path(summary_path)
    inferred_patient = patient_id
    if inferred_patient is None:
        m = re.match(r"^([A-Za-z0-9]+)-summary\.txt$", path.name, re.IGNORECASE)
        inferred_patient = m.group(1) if m else path.parent.name
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_summary_text(text, patient_id=inferred_patient, strict=strict)


def parse_records_text(text: str, *, patient_id: str | None = None) -> list[str]:
    """Parse PhysioNet RECORDS or RECORDS-WITH-SEIZURES text into canonical basenames."""
    results: list[str] = []
    patient_prefix = f"{patient_id.lower()}/" if patient_id else None
    stem_prefix = f"{patient_id.lower()}_" if patient_id else None
    for raw_line in text.splitlines():
        line = raw_line.strip().replace("\\", "/")
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        if patient_id is not None:
            basename_low = Path(line).name.lower()
            if not (
                low.startswith(patient_prefix)  # type: ignore[arg-type]
                or basename_low.startswith(stem_prefix)  # type: ignore[arg-type]
            ):
                continue
        results.append(Path(line).name)
    return results


def parse_records_list(records_path: Path | str, *, patient_id: str | None = None) -> list[str]:
    """Read PhysioNet RECORDS or RECORDS-WITH-SEIZURES file from disk."""
    path = Path(records_path)
    return parse_records_text(path.read_text(encoding="utf-8", errors="replace"), patient_id=patient_id)


def parse_sha256sums_text(text: str, *, patient_id: str | None = None) -> dict[str, str]:
    """Parse PhysioNet SHA256SUMS.txt into {basename: lowercase_sha256}."""
    mapping: dict[str, str] = {}
    patient_prefix = f"{patient_id.lower()}/" if patient_id else None
    stem_prefix = f"{patient_id.lower()}_" if patient_id else None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SHA256_LINE_RE.match(line)
        if not m:
            continue
        digest = m.group(1).lower()
        rel_path = m.group(2).strip().replace("\\", "/")
        basename = Path(rel_path).name
        if patient_id is not None:
            if not (
                rel_path.lower().startswith(patient_prefix)  # type: ignore[arg-type]
                or basename.lower().startswith(stem_prefix)  # type: ignore[arg-type]
                or basename.lower().startswith(f"{patient_id.lower()}-")
            ):
                continue
        mapping[basename] = digest
    return mapping


def parse_sha256sums_file(sha256_path: Path | str, *, patient_id: str | None = None) -> dict[str, str]:
    """Read SHA256SUMS.txt from disk."""
    path = Path(sha256_path)
    return parse_sha256sums_text(path.read_text(encoding="utf-8", errors="replace"), patient_id=patient_id)


@dataclass(frozen=True)
class EdfChannelHeader:
    """Single channel entry decoded from the raw binary EDF 256*ns channel header table."""

    index: int
    label: str
    transducer_type: str
    physical_dimension: str
    physical_min: float
    physical_max: float
    digital_min: int
    digital_max: int
    prefiltering: str
    samples_per_record: int
    sampling_rate_hz: float


@dataclass(frozen=True)
class EdfBinaryHeader:
    """Exact binary EDF/EDF+ header decoded from the first 256 + 256*ns bytes."""

    version: str
    patient_id_field: str
    recording_id_field: str
    start_date: str
    start_time: str
    start_datetime_iso: str | None
    header_bytes: int
    reserved: str
    n_data_records: int
    record_duration_s: float
    n_signals: int
    channels: tuple[EdfChannelHeader, ...]
    expected_file_bytes: int
    actual_file_bytes: int
    duration_s: float
    n_samples: int
    primary_sampling_rate_hz: float
    is_edf_plus: bool

    @property
    def size_matches_header(self) -> bool:
        return self.expected_file_bytes == self.actual_file_bytes

    @property
    def channel_labels(self) -> tuple[str, ...]:
        return tuple(ch.label for ch in self.channels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "patient_id_field": self.patient_id_field,
            "recording_id_field": self.recording_id_field,
            "start_date": self.start_date,
            "start_time": self.start_time,
            "start_datetime_iso": self.start_datetime_iso,
            "header_bytes": self.header_bytes,
            "reserved": self.reserved,
            "n_data_records": self.n_data_records,
            "record_duration_s": self.record_duration_s,
            "n_signals": self.n_signals,
            "channel_labels": list(self.channel_labels),
            "expected_file_bytes": self.expected_file_bytes,
            "actual_file_bytes": self.actual_file_bytes,
            "size_matches_header": self.size_matches_header,
            "duration_s": self.duration_s,
            "n_samples": self.n_samples,
            "primary_sampling_rate_hz": self.primary_sampling_rate_hz,
            "is_edf_plus": self.is_edf_plus,
        }


def parse_edf_start_datetime(start_date: str, start_time: str) -> datetime | None:
    """Decode EDF dd.mm.yy + hh.mm.ss into timezone-naive UTC-like datetime if valid."""
    d_match = re.match(r"^(\d{2})[./-](\d{2})[./-](\d{2})$", start_date.strip())
    if not d_match:
        return None
    day, month, yy = int(d_match.group(1)), int(d_match.group(2)), int(d_match.group(3))
    # Map 2-digit year safely (CHB-MIT anonymized headers often use 1976; EDF+ spec pivots at 85).
    year = 1900 + yy if yy >= 70 else 2000 + yy
    try:
        hours, minutes, seconds = parse_clock_hms_parts(start_time)
    except ValueError:
        return None
    extra_days, rem_hours = divmod(hours, 24)
    try:
        base = datetime(year, month, day, rem_hours, minutes, seconds, tzinfo=timezone.utc)
        if extra_days:
            from datetime import timedelta

            base = base + timedelta(days=extra_days)
        return base
    except ValueError:
        return None


def _decode_ascii_field(raw: bytes) -> str:
    return raw.decode("ascii", errors="replace").strip()


def read_edf_binary_header(edf_path: Path | str) -> EdfBinaryHeader:
    """Parse exact 256-byte EDF fixed header and 256*ns channel headers directly from disk."""
    path = Path(edf_path)
    actual_size = path.stat().st_size
    if actual_size < 256:
        raise ValueError(f"EDF file '{path.name}' is truncated ({actual_size} bytes < 256-byte header).")

    with path.open("rb") as fh:
        fixed = fh.read(256)
        version = _decode_ascii_field(fixed[0:8])
        patient_id_field = _decode_ascii_field(fixed[8:88])
        recording_id_field = _decode_ascii_field(fixed[88:168])
        start_date = _decode_ascii_field(fixed[168:176])
        start_time = _decode_ascii_field(fixed[176:184])
        header_bytes_str = _decode_ascii_field(fixed[184:192])
        reserved = _decode_ascii_field(fixed[192:236])
        n_records_str = _decode_ascii_field(fixed[236:244])
        record_dur_str = _decode_ascii_field(fixed[244:252])
        n_signals_str = _decode_ascii_field(fixed[252:256])

        try:
            header_bytes = int(header_bytes_str)
            n_data_records = int(n_records_str)
            record_duration_s = float(record_dur_str)
            n_signals = int(n_signals_str)
        except ValueError as exc:
            raise ValueError(f"Corrupt numeric field in EDF fixed header for '{path.name}': {exc}") from exc

        expected_header_bytes = 256 * (1 + n_signals)
        if n_signals <= 0 or header_bytes != expected_header_bytes:
            raise ValueError(
                f"Invalid EDF header layout for '{path.name}': n_signals={n_signals}, "
                f"header_bytes={header_bytes} (expected {expected_header_bytes})."
            )
        if actual_size < header_bytes:
            raise ValueError(
                f"EDF file '{path.name}' truncated inside channel header ({actual_size} < {header_bytes})."
            )

        sig_buf = fh.read(256 * n_signals)

    def _slice_table(offset: int, width: int) -> tuple[list[str], int]:
        vals = [_decode_ascii_field(sig_buf[offset + i * width : offset + (i + 1) * width]) for i in range(n_signals)]
        return vals, offset + width * n_signals

    off = 0
    labels, off = _slice_table(off, 16)
    transducers, off = _slice_table(off, 80)
    phys_dims, off = _slice_table(off, 8)
    phys_mins, off = _slice_table(off, 8)
    phys_maxs, off = _slice_table(off, 8)
    dig_mins, off = _slice_table(off, 8)
    dig_maxs, off = _slice_table(off, 8)
    prefilters, off = _slice_table(off, 80)
    samples_per_rec_raw, off = _slice_table(off, 8)
    _reserved_ch, off = _slice_table(off, 32)
    assert off == 256 * n_signals

    channels: list[EdfChannelHeader] = []
    total_samples_per_record = 0
    for i in range(n_signals):
        spr = int(samples_per_rec_raw[i])
        total_samples_per_record += spr
        sf = float(spr) / record_duration_s if record_duration_s > 0 else 0.0
        channels.append(
            EdfChannelHeader(
                index=i,
                label=labels[i],
                transducer_type=transducers[i],
                physical_dimension=phys_dims[i],
                physical_min=float(phys_mins[i]),
                physical_max=float(phys_maxs[i]),
                digital_min=int(float(dig_mins[i])),
                digital_max=int(float(dig_maxs[i])),
                prefiltering=prefilters[i],
                samples_per_record=spr,
                sampling_rate_hz=sf,
            )
        )

    expected_file_bytes = header_bytes + max(0, n_data_records) * total_samples_per_record * 2
    duration_s = float(n_data_records) * record_duration_s if n_data_records >= 0 else 0.0
    non_annot_channels = [c for c in channels if c.label.upper() != "EDF ANNOTATIONS"]
    primary_sf = non_annot_channels[0].sampling_rate_hz if non_annot_channels else channels[0].sampling_rate_hz
    primary_spr = non_annot_channels[0].samples_per_record if non_annot_channels else channels[0].samples_per_record
    n_samples = max(0, n_data_records) * primary_spr

    dt = parse_edf_start_datetime(start_date, start_time)
    start_iso = dt.isoformat() if dt is not None else None

    return EdfBinaryHeader(
        version=version,
        patient_id_field=patient_id_field,
        recording_id_field=recording_id_field,
        start_date=start_date,
        start_time=start_time,
        start_datetime_iso=start_iso,
        header_bytes=header_bytes,
        reserved=reserved,
        n_data_records=n_data_records,
        record_duration_s=record_duration_s,
        n_signals=n_signals,
        channels=tuple(channels),
        expected_file_bytes=expected_file_bytes,
        actual_file_bytes=actual_size,
        duration_s=duration_s,
        n_samples=n_samples,
        primary_sampling_rate_hz=primary_sf,
        is_edf_plus=reserved.upper().startswith("EDF+"),
    )


@dataclass(frozen=True)
class MneEdfInspection:
    """Lazy metadata extracted via mne.io.read_raw_edf(..., preload=False)."""

    ch_names: tuple[str, ...]
    n_channels: int
    sfreq: float
    n_times: int
    duration_s: float
    meas_date_iso: str | None
    channel_types: tuple[str, ...]
    units_all_volts: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "ch_names": list(self.ch_names),
            "n_channels": self.n_channels,
            "sfreq": self.sfreq,
            "n_times": self.n_times,
            "duration_s": self.duration_s,
            "meas_date_iso": self.meas_date_iso,
            "channel_types": list(self.channel_types),
            "units_all_volts": self.units_all_volts,
        }


def inspect_edf_with_mne(edf_path: Path | str) -> MneEdfInspection:
    """Verify EDF header and channel naming via MNE without loading raw sample buffers."""
    raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR")
    try:
        ch_names = tuple(raw.ch_names)
        sfreq = float(raw.info["sfreq"])
        n_times = int(raw.n_times)
        duration_s = float(n_times) / sfreq if sfreq > 0 else 0.0
        meas_date = raw.info.get("meas_date")
        meas_iso = meas_date.isoformat() if meas_date is not None else None
        ch_types = tuple(raw.get_channel_types())
        # FIFF_UNIT_V == 107 in MNE/FIFF standard for electrical potentials stored in Volts.
        units_all_volts = all(int(ch.get("unit", -1)) == 107 for ch in raw.info["chs"])
        return MneEdfInspection(
            ch_names=ch_names,
            n_channels=len(ch_names),
            sfreq=sfreq,
            n_times=n_times,
            duration_s=duration_s,
            meas_date_iso=meas_iso,
            channel_types=ch_types,
            units_all_volts=units_all_volts,
        )
    finally:
        raw.close()


def inspect_seizure_annotation_file(seizure_path: Path | str) -> dict[str, Any]:
    """Inspect presence and basic integrity of a PhysioNet *.edf.seizures annotation file."""
    path = Path(seizure_path)
    if not path.exists():
        return {"exists": False, "path": str(path), "byte_size": 0, "sha256": None}
    raw = path.read_bytes()
    return {
        "exists": True,
        "path": str(path),
        "byte_size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
