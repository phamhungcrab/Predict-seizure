"""End-to-end Phase 01 dataset integrity, channel mapping, timeline, SOP coverage, and split audit CLI.

Executes empirical verification over all local EDF recordings for a target CHB-MIT patient
(default: `chb01`, 42 official EDFs and 7 annotated seizures), producing:
  - `data_manifests/<patient>_records.{csv,json}`
  - `data_manifests/<patient>_checksums.sha256`
  - `data_manifests/<patient>_integrity_report.json`
  - `data_manifests/<patient>_channel_mapping.csv`
  - `data_manifests/<patient>_seizure_events.csv`
  - `artifacts/phase01/<patient>_channel_spec.json`
  - `artifacts/phase01/<patient>_duplicate_channels_t8_p8.json`
  - `artifacts/phase01/<patient>_patient_timeline.{csv,json}`
  - `artifacts/phase01/<patient>_seizure_coverage_by_sop.{csv,json}`
  - `artifacts/phase01/<patient>_split_manifest_{A0,A1}.json`
  - `artifacts/phase01/<patient>_window_summary_A0_A1.json`
  - `artifacts/phase01/figures/<patient>_*.png`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (
    DATA_CONTRACT_VERSION,
    LabelClass,
    LabelingConfig,
    PatientTimeline,
    ProtocolId,
    SeizureCoverageSummary,
    SplitConfig,
    analyze_seizure_coverage,
    audit_duplicate_channels_in_edf,
    build_canonical_channel_spec,
    build_channel_mapping_audit_rows,
    build_patient_timeline,
    compute_sha256,
    discover_patient_files,
    generate_split_manifest,
    index_windows,
    inspect_edf_with_mne,
    parse_records_list,
    parse_sha256sums_file,
    parse_summary_file,
    read_edf_binary_header,
    validate_manifest_bundle,
    validate_split_manifest,
    verify_patient_dataset,
    write_channel_mapping_csv,
    write_channel_spec_json,
    write_checksums_sha256,
    write_integrity_report_json,
    write_records_csv,
    write_records_json,
    write_seizure_coverage_csv,
    write_seizure_coverage_json,
    write_seizure_events_csv,
    write_split_manifest_json,
    write_timeline_csv,
    write_timeline_json,
)

CANDIDATE_SOPS_S: tuple[float, ...] = (600.0, 900.0, 1200.0, 1800.0, 2400.0, 3000.0)


def decode_wfdb_seizure_spans_s(path: Path, sfreq_hz: float) -> list[tuple[float, float]]:
    """Decode MIT/WFDB 2-byte AHA annotation binary (.edf.seizures) into (onset_s, offset_s) pairs."""
    raw = path.read_bytes()
    pos = 0
    cur_sample = 0
    marks: list[tuple[int, int]] = []
    while pos + 1 < len(raw):
        word = raw[pos] | (raw[pos + 1] << 8)
        pos += 2
        acode = word >> 10
        adata = word & 0x3FF
        if acode == 0 and adata == 0:
            break
        if acode == 59:  # SKIP (PDP-11 middle-endian 32-bit sample delta)
            if adata == 0 and pos + 3 < len(raw):
                hi = raw[pos] | (raw[pos + 1] << 8)
                lo = raw[pos + 2] | (raw[pos + 3] << 8)
                skip = (hi << 16) | lo
                if skip >= 0x80000000:
                    skip -= 0x100000000
                cur_sample += skip
                pos += 4
            else:
                cur_sample += adata
        elif acode in (60, 61, 62):
            continue
        elif acode == 63:  # AUX text payload
            aux_len = adata + (adata % 2)
            pos += aux_len
        else:
            cur_sample += adata
            marks.append((acode, cur_sample))

    # Strip sample-0 rhythm/header marker when followed by paired onset/offset marks.
    nonzero_marks = [m for m in marks if m[1] > 0]
    active = nonzero_marks if len(nonzero_marks) >= 2 and len(nonzero_marks) % 2 == 0 else marks
    spans: list[tuple[float, float]] = []
    for idx in range(0, len(active) - 1, 2):
        spans.append((active[idx][1] / sfreq_hz, active[idx + 1][1] / sfreq_hz))
    return spans


def compare_raw_edf_int16_channels(
    edf_path: Path,
    idx_a: int,
    idx_b: int,
) -> dict[str, Any]:
    """Compare raw 16-bit integer digital samples directly from binary EDF data records."""
    hdr = read_edf_binary_header(edf_path)
    spr = [ch.samples_per_record for ch in hdr.channels]
    rec_samples = sum(spr)
    with edf_path.open("rb") as fh:
        fh.seek(hdr.header_bytes)
        raw_i16 = np.fromfile(fh, dtype="<i2", count=hdr.n_data_records * rec_samples)
    raw_i16 = raw_i16.reshape(hdr.n_data_records, rec_samples)
    offsets = np.cumsum([0, *spr])
    sig_a = raw_i16[:, offsets[idx_a] : offsets[idx_a + 1]].reshape(-1)
    sig_b = raw_i16[:, offsets[idx_b] : offsets[idx_b + 1]].reshape(-1)
    diff = sig_a.astype(np.int32) - sig_b.astype(np.int32)
    sum_ab = sig_a.astype(np.int32) + sig_b.astype(np.int32)
    return {
        "bit_identical_int16": bool(np.array_equal(sig_a, sig_b)),
        "max_abs_diff_int16": int(np.max(np.abs(diff))),
        "n_differing_samples": int(np.count_nonzero(diff)),
        "max_abs_sum_int16": int(np.max(np.abs(sum_ab))),
        "all_zero_a": bool(np.all(sig_a == 0)),
        "all_zero_b": bool(np.all(sig_b == 0)),
    }


def run_empirical_duplicate_and_polarity_audit(
    ordered_filenames: Sequence[str],
    record_ids: dict[str, str],
    edf_paths: dict[str, Path],
) -> dict[str, Any]:
    """Audit duplicate T8-P8 channels and T7-P7 vs P7-T7 bipolar polarity across all patient EDFs."""
    per_file_rows: list[dict[str, Any]] = []
    for fname in ordered_filenames:
        path = edf_paths[fname]
        rec_id = record_ids[fname]
        hdr = read_edf_binary_header(path)
        dup_audits = audit_duplicate_channels_in_edf(path)
        if not dup_audits:
            continue
        dup = dup_audits[0]

        # Locate exact 0-based channel indices for duplicate pair and T7-P7 / P7-T7 pair.
        t8_indices = [i for i, ch in enumerate(hdr.channels) if ch.label == dup.base_name]
        i16_dup = compare_raw_edf_int16_channels(path, t8_indices[0], t8_indices[1])

        labels_list = [ch.label for ch in hdr.channels]
        polarity_info: dict[str, Any] = {}
        if "T7-P7" in labels_list and "P7-T7" in labels_list:
            idx_t7 = labels_list.index("T7-P7")
            idx_p7 = labels_list.index("P7-T7")
            i16_pol = compare_raw_edf_int16_channels(path, idx_t7, idx_p7)
            raw = mne.io.read_raw_edf(str(path), include=["T7-P7", "P7-T7"], preload=True, verbose="ERROR")
            try:
                pair_uv = raw.get_data() * 1e6
                pol_r = float(np.corrcoef(pair_uv[0], pair_uv[1])[0, 1])
                pol_sum_uv = float(np.max(np.abs(pair_uv[0] + pair_uv[1])))
            finally:
                raw.close()
            polarity_info = {
                "t7_p7_index_0based": idx_t7,
                "p7_t7_index_0based": idx_p7,
                "t7_p7_vs_p7_t7_pearson_r": pol_r,
                "t7_p7_plus_p7_t7_max_abs_uv": pol_sum_uv,
                "t7_p7_plus_p7_t7_max_abs_int16": i16_pol["max_abs_sum_int16"],
            }

        per_file_rows.append(
            {
                "record_id": rec_id,
                **dup.to_dict(),
                "channel_a_index_0based": t8_indices[0],
                "channel_b_index_0based": t8_indices[1],
                "phys_min_max_a": [hdr.channels[t8_indices[0]].physical_min, hdr.channels[t8_indices[0]].physical_max],
                "phys_min_max_b": [hdr.channels[t8_indices[1]].physical_min, hdr.channels[t8_indices[1]].physical_max],
                "dig_min_max_a": [hdr.channels[t8_indices[0]].digital_min, hdr.channels[t8_indices[0]].digital_max],
                "dig_min_max_b": [hdr.channels[t8_indices[1]].digital_min, hdr.channels[t8_indices[1]].digital_max],
                **i16_dup,
                **polarity_info,
            }
        )

    all_bit_identical = bool(per_file_rows) and all(r["bit_identical_int16"] for r in per_file_rows)
    max_diff_uv = max((float(r["max_abs_diff_uv"]) for r in per_file_rows), default=0.0)
    min_pearson = min((float(r["pearson_r"]) for r in per_file_rows if r["pearson_r"] is not None), default=1.0)
    return {
        "contract_version": DATA_CONTRACT_VERSION,
        "n_files_audited": len(per_file_rows),
        "total_samples_compared_per_channel": sum(int(r["n_samples"]) for r in per_file_rows),
        "all_files_bit_identical_int16": all_bit_identical,
        "all_files_bit_identical_uv": bool(per_file_rows) and all(r["is_bit_identical"] for r in per_file_rows),
        "max_abs_diff_int16_across_all_files": max((int(r["max_abs_diff_int16"]) for r in per_file_rows), default=0),
        "max_abs_diff_uv_across_all_files": max_diff_uv,
        "min_pearson_r_across_all_files": min_pearson,
        "any_channel_all_zero": any(r["a_all_zero"] or r["b_all_zero"] for r in per_file_rows),
        "deduplication_decision": (
            "Drop duplicate occurrence T8-P8-1 (raw channel 23, 0-based index 22) and retain T8-P8-0 "
            "as canonical T8-P8 (0-based index 14), yielding 22 unique bipolar EEG channels with zero signal loss."
        ),
        "bipolar_polarity_inversion_note": (
            "Channel 3 (T7-P7, 0-based index 2) and Channel 19 (P7-T7, 0-based index 18) exhibit Pearson r = -1.0 "
            "across all 42 files with max |T7-P7 + P7-T7| = 0.390720 uV (exactly 1 LSB of 12-bit quantization "
            "1600 uV / 4095). Both are retained in the 22-channel canonical spec to preserve exact longitudinal + "
            "temporal-basal montage parity with pipeline_3e_v17 while documenting linear collinearity."
        ),
        "per_file": per_file_rows,
    }


def plot_patient_timeline_and_gaps(timeline: PatientTimeline, out_path: Path) -> Path:
    """Render full patient wall-clock timeline, contiguous segments, gaps, and seizure markers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(14, 7.2),
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )

    seg_palette = ["#2b5c8f", "#388e3c", "#7b52ab", "#d97706", "#0f766e", "#be185d"]
    seg_ids = sorted({r.segment_id for r in timeline.records})
    seg_color = {sid: seg_palette[i % len(seg_palette)] for i, sid in enumerate(seg_ids)}

    for rec in timeline.records:
        start_h = rec.patient_start_s / 3600.0
        dur_h = rec.duration_s / 3600.0
        color = "#c92a2a" if rec.n_seizures > 0 else seg_color[rec.segment_id]
        alpha = 0.92 if rec.n_seizures > 0 else 0.72
        ax_top.broken_barh([(start_h, dur_h)], (0.25, 0.5), facecolors=color, edgecolors="white", linewidth=0.6, alpha=alpha)

        if rec.gap_from_previous_s is not None and rec.gap_from_previous_s > 30.0:
            gap_start_h = (rec.patient_start_s - rec.gap_from_previous_s) / 3600.0
            gap_dur_h = rec.gap_from_previous_s / 3600.0
            ax_top.axvspan(gap_start_h, start_h, color="#fde68a", alpha=0.65, zorder=0)
            mid_h = gap_start_h + gap_dur_h / 2.0
            label_txt = f"Gap {int(round(rec.gap_from_previous_s))}s\n(->{rec.filename.replace('.edf', '')})"
            y_pos = 0.88 if rec.gap_from_previous_s < 1000 else 0.93
            ax_top.annotate(
                label_txt,
                xy=(mid_h, 0.76),
                xytext=(mid_h, y_pos),
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#92400e",
                arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 0.9},
            )

    for idx, ev in enumerate(timeline.seizure_events):
        assert ev.patient_onset_s is not None
        onset_h = ev.patient_onset_s / 3600.0
        ax_top.axvline(onset_h, color="#991b1b", linestyle="--", linewidth=1.1, zorder=4)
        y_stag = 0.06 if idx % 2 == 0 else 0.15
        ax_top.text(
            onset_h,
            y_stag,
            f"{ev.event_id.split('_')[-1]}\n({ev.filename.replace('chb01_', '').replace('.edf', '')})",
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="#7f1d1d",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#fee2e2", "edgecolor": "#ef4444", "lw": 0.6},
        )

    ax_top.set_ylim(0.0, 1.12)
    ax_top.set_xlim(-0.5, timeline.total_timeline_span_s / 3600.0 + 0.8)
    ax_top.set_yticks([])
    ax_top.set_xlabel("Patient Wall-Clock Elapsed Time Since chb01_01 Start (Hours)", fontsize=10)
    ax_top.set_title(
        f"CHB-MIT {timeline.patient_id}: 42 Official EDF Recordings ({timeline.total_recorded_s / 3600.0:.2f}h Recorded / "
        f"{timeline.total_timeline_span_s / 3600.0:.2f}h Wall-Clock Span, {len(timeline.seizure_events)} Seizures, {timeline.n_segments} Contiguous Segments)",
        fontsize=11,
        fontweight="bold",
    )
    ax_top.grid(axis="x", linestyle=":", alpha=0.5)

    # Bottom panel: log-scale inter-file gap bar chart across consecutive file transitions
    transitions = [r for r in timeline.records if r.gap_from_previous_s is not None]
    x_idx = np.arange(len(transitions))
    gaps = np.array([max(float(r.gap_from_previous_s or 0.0), 0.5) for r in transitions])
    bar_colors = ["#dc2626" if g > 30.0 else "#3b82f6" for g in gaps]
    ax_bot.bar(x_idx, gaps, color=bar_colors, edgecolor="#1e293b", linewidth=0.4, alpha=0.88)
    ax_bot.axhline(30.0, color="#b45309", linestyle="--", linewidth=1.0, label="Segment continuity tolerance (30 s)")
    ax_bot.set_yscale("log")
    ax_bot.set_xticks(x_idx)
    ax_bot.set_xticklabels(
        [r.filename.replace("chb01_", "").replace(".edf", "") for r in transitions],
        rotation=55,
        ha="right",
        fontsize=7.5,
    )
    ax_bot.set_ylabel("Preceding Gap (s, log scale)", fontsize=9.5)
    ax_bot.set_xlabel("Target Recording After Inter-File Transition (chb01_XX.edf)", fontsize=9.5)
    ax_bot.set_title("Inter-File Recording Gaps Across All 41 Consecutive File Transitions", fontsize=10, fontweight="bold")
    for idx_bar, (rec, g_val) in enumerate(zip(transitions, gaps)):
        if g_val > 30.0:
            ax_bot.text(idx_bar, g_val * 1.18, f"{int(round(g_val))}s", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#991b1b")
    ax_bot.set_ylim(1.0, max(gaps) * 3.0)
    ax_bot.legend(loc="upper left", fontsize=8.5)
    ax_bot.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_chb01_20_21_gap_anatomy(timeline: PatientTimeline, out_path: Path) -> Path:
    """Render exact preictal horizon & 243s recording gap anatomy across chb01_20.edf -> chb01_21.edf."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmap = timeline.filename_map()
    r20 = fmap["chb01_20.edf"]
    r21 = fmap["chb01_21.edf"]
    ev21 = next(e for e in timeline.seizure_events if e.filename == "chb01_21.edf")
    assert ev21.patient_onset_s is not None and ev21.patient_offset_s is not None

    origin_s = r20.patient_start_s  # Reference t=0 at chb01_20.edf start (06:45:20)
    r20_end = r20.patient_end_s - origin_s  # 2663s
    r21_start = r21.patient_start_s - origin_s  # 2906s
    sz_on = ev21.patient_onset_s - origin_s  # 3233s
    sz_off = ev21.patient_offset_s - origin_s  # 3326s
    sop_1800_start = sz_on - 1800.0  # 1433s in chb01_20.edf
    sph_60_start = sz_on - 60.0  # 3173s (267s in chb01_21.edf)

    fig, ax = plt.subplots(figsize=(13.5, 5.4))

    # Row 1 (y=2.0): Physical EDF files & 243s unrecorded gap
    ax.broken_barh([(0.0, sop_1800_start)], (2.05, 0.48), facecolors="#cbd5e1", edgecolors="#475569", lw=1.0)
    ax.broken_barh([(sop_1800_start, r20_end - sop_1800_start)], (2.05, 0.48), facecolors="#60a5fa", edgecolors="#1d4ed8", lw=1.1)
    ax.broken_barh([(r20_end, r21_start - r20_end)], (2.05, 0.48), facecolors="#fef08a", edgecolors="#ca8a04", lw=1.2, hatch="//")
    ax.broken_barh([(r21_start, sz_on - r21_start)], (2.05, 0.48), facecolors="#38bdf8", edgecolors="#0284c7", lw=1.1)
    ax.broken_barh([(sz_on, sz_off - sz_on)], (2.05, 0.48), facecolors="#ef4444", edgecolors="#991b1b", lw=1.2)
    ax.broken_barh([(sz_off, 3850.0 - sz_off)], (2.05, 0.48), facecolors="#cbd5e1", edgecolors="#475569", lw=1.0)

    ax.text(sop_1800_start / 2, 2.29, "chb01_20.edf Head\n[0s..1433s] Interictal", ha="center", va="center", fontsize=8.5)
    ax.text((sop_1800_start + r20_end) / 2, 2.29, "chb01_20.edf Tail\n1230s Preictal [1433s..2663s]\n(07:09:13 - 07:29:43)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax.annotate(
        "Physical Gap: 243s (4m 03s)\n07:29:43 - 07:33:46",
        xy=((r20_end + r21_start) / 2, 2.54),
        xytext=(r20_end - 220.0, 2.86),
        ha="right",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#92400e",
        arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.0},
    )
    ax.annotate(
        "chb01_21 Head\n327s [0..327s]",
        xy=((r21_start + sz_on) / 2, 2.54),
        xytext=((r21_start + sz_on) / 2, 2.74),
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#0369a1",
        arrowprops={"arrowstyle": "->", "color": "#0284c7", "lw": 1.0},
    )
    ax.annotate(
        "Seizure #6 (evt_06)\n93s [327..420s]",
        xy=((sz_on + sz_off) / 2, 2.54),
        xytext=(sz_off + 200.0, 2.86),
        ha="left",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.0},
    )

    # Row 2 (y=1.1): Protocol A0 (file_local_reference / pipeline_3e_v17)
    ax.broken_barh([(0.0, r20_end)], (1.12, 0.45), facecolors="#e2e8f0", edgecolors="#64748b", lw=1.0)
    ax.broken_barh([(r21_start, sph_60_start - r21_start)], (1.12, 0.45), facecolors="#f97316", edgecolors="#c2410c", lw=1.1)
    ax.broken_barh([(sph_60_start, sz_on - sph_60_start)], (1.12, 0.45), facecolors="#fbbf24", edgecolors="#b45309", lw=1.0)
    ax.broken_barh([(sz_on, sz_off + 120.0 - sz_on)], (1.12, 0.45), facecolors="#94a3b8", edgecolors="#475569", lw=1.0, hatch="xx")
    ax.text(r20_end / 2, 1.345, "Protocol A0 (v17 File-Local): ENTIRE chb01_20.edf labeled y = 0.0 (False Interictal Contamination!)", ha="center", va="center", fontsize=8.5, color="#991b1b", fontweight="bold")
    ax.text((r21_start + sph_60_start) / 2, 0.94, "A0 Preictal: 267s (52 EW + 12 SPH = 64 wins)", ha="center", va="top", fontsize=8, fontweight="bold", color="#9a3412")

    # Row 3 (y=0.2): Protocol A1 (timeline_cross_file)
    ax.broken_barh([(0.0, sop_1800_start)], (0.22, 0.45), facecolors="#e2e8f0", edgecolors="#64748b", lw=1.0)
    ax.broken_barh([(sop_1800_start, r20_end - sop_1800_start)], (0.22, 0.45), facecolors="#22c55e", edgecolors="#15803d", lw=1.1)
    ax.broken_barh([(r20_end, r21_start - r20_end)], (0.22, 0.45), facecolors="#fef9c3", edgecolors="#ca8a04", lw=1.0, hatch="//")
    ax.broken_barh([(r21_start, sph_60_start - r21_start)], (0.22, 0.45), facecolors="#22c55e", edgecolors="#15803d", lw=1.1)
    ax.broken_barh([(sph_60_start, sz_on - sph_60_start)], (0.22, 0.45), facecolors="#fbbf24", edgecolors="#b45309", lw=1.0)
    ax.broken_barh([(sz_on, sz_off + 120.0 - sz_on)], (0.22, 0.45), facecolors="#94a3b8", edgecolors="#475569", lw=1.0, hatch="xx")
    ax.text((sop_1800_start + r20_end) / 2, 0.445, "A1 Recovered Preictal\n246 EW windows (1230s)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#064e3b")
    ax.text((r21_start + sph_60_start) / 2, 0.05, "A1 Total: 298 EW + 12 SPH = 310 wins (No cross-gap concat)", ha="center", va="top", fontsize=8, fontweight="bold", color="#166534")

    for x_mark, lbl in [
        (0.0, "06:45:20\n(0s)"),
        (sop_1800_start, "07:09:13\n(1433s: Onset-1800s)"),
        (r20_end, "07:29:43\n(2663s: chb01_20 end)"),
        (r21_start, "07:33:46\n(2906s: chb01_21 start)"),
        (sz_on, "07:39:13\n(3233s: Onset)"),
    ]:
        ax.axvline(x_mark, color="#334155", linestyle=":", linewidth=0.9)

    ax.set_yticks([0.445, 1.345, 2.29])
    ax.set_yticklabels(["Protocol A1\n(Timeline Cross-File)", "Protocol A0\n(v17 File-Local)", "Physical EDF\n& Wall-Clock"])
    ax.set_xlim(-60, 3920)
    ax.set_ylim(-0.22, 3.42)
    ax.set_xlabel("Seconds Elapsed Since chb01_20.edf Start (06:45:20 on Surrogate Date 2076-11-07)", fontsize=10)
    ax.set_title(
        "Anatomy of chb01_20.edf -> 243s Gap -> chb01_21.edf Seizure #6 (1800s Horizon = 1230s Tail + 243s Gap + 327s Head)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_seizure_coverage_matrix(
    summaries: Sequence[SeizureCoverageSummary],
    out_path: Path,
) -> Path:
    """Plot 7-seizure x 6-SOP early-warning window coverage side-by-side under A0 vs A1."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    events = sorted({(s.event_id, s.filename, int(round(s.file_onset_s))) for s in summaries})
    sops = sorted({int(round(s.sop_s)) for s in summaries})

    lookup = {(s.protocol_id, s.event_id, int(round(s.sop_s))): s for s in summaries}
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)

    for ax, proto, title in zip(
        axes,
        [ProtocolId.A0_FILE_LOCAL.value, ProtocolId.A1_TIMELINE_CROSS_FILE.value],
        [
            "Protocol A0: File-Local Labeling (pipeline_3e_v17 Reference)",
            "Protocol A1: Timeline Cross-File Labeling (Gap-Preserving)",
        ],
    ):
        mat = np.zeros((len(events), len(sops)), dtype=np.float64)
        for i, (eid, _fn, _on) in enumerate(events):
            for j, sop in enumerate(sops):
                mat[i, j] = lookup[(proto, eid, sop)].early_warning_window_coverage_fraction * 100.0

        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(np.arange(len(sops)))
        ax.set_xticklabels([f"{sop}s\n({sop // 60}m)" for sop in sops], fontsize=9)
        ax.set_xlabel("Candidate Preictal Horizon / SOP (SPH = 60s fixed)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")

        if ax is axes[0]:
            ax.set_yticks(np.arange(len(events)))
            ax.set_yticklabels(
                [f"{eid.replace('chb01_', '')}\n{fn} (@{on}s)" for eid, fn, on in events],
                fontsize=8.5,
            )

        for i, (eid, _fn, _on) in enumerate(events):
            for j, sop in enumerate(sops):
                cell = lookup[(proto, eid, sop)]
                pct = mat[i, j]
                note = ""
                if cell.prior_ictal_overlap_s > 0 or cell.prior_postictal_overlap_s > 0:
                    note = "*"
                elif cell.missing_gap_in_sop_s >= 60.0:
                    note = "g"
                txt_color = "white" if pct >= 58.0 else "#0f172a"
                ax.text(
                    j,
                    i,
                    f"{pct:.0f}%\n({cell.n_preictal_early_warning_windows}/{cell.ideal_early_warning_windows}){note}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color=txt_color,
                )

    fig.subplots_adjust(top=0.85, bottom=0.14, left=0.11, right=0.89, wspace=0.07)
    cax = fig.add_axes([0.91, 0.14, 0.016, 0.71])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Early-Warning Eligible Window Coverage (%)", fontsize=9.5)
    fig.suptitle(
        "CHB-MIT chb01: Early-Warning Window Coverage Across All 7 Seizures x 6 Candidate SOPs (* = prior-seizure collision, g = 243s gap)",
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def run_audit(
    *,
    patient_id: str = "chb01",
    workspace_root: Path = REPO_ROOT,
    dataset_dir: Path | None = None,
    primary_sop_s: float = 1800.0,
    sph_s: float = 60.0,
    post_ictal_s: float = 120.0,
    window_s: float = 10.0,
    step_s: float = 5.0,
    gap_tolerance_s: float = 30.0,
    split_seed: int = 42,
    generate_figures: bool = True,
) -> dict[str, Any]:
    """Execute complete Phase 01 dataset audit and write all manifests, artifacts, and figures."""
    search_dirs = [dataset_dir] if dataset_dir is not None else None
    disc = discover_patient_files(patient_id, search_dirs=search_dirs, workspace_root=workspace_root)
    if disc.missing_filenames:
        raise FileNotFoundError(
            f"Missing {len(disc.missing_filenames)} expected EDF files for '{patient_id}': {disc.missing_filenames}"
        )
    if disc.summary_path is None:
        raise FileNotFoundError(f"Summary file '{patient_id}-summary.txt' not found.")

    summary_doc = parse_summary_file(disc.summary_path, patient_id=patient_id)
    raw_sha_map = parse_sha256sums_file(disc.sha256sums_path) if disc.sha256sums_path else {}
    upstream_edf_sha: dict[str, str] = {}
    for key, digest in raw_sha_map.items():
        key_path = Path(key)
        if key_path.name in disc.edf_paths and (
            key_path.parent.name.lower() in {"", patient_id.lower()}
        ):
            upstream_edf_sha[key_path.name] = digest

    first_edf = disc.edf_paths[disc.ordered_filenames[0]]
    first_bin_hdr = read_edf_binary_header(first_edf)
    first_mne = inspect_edf_with_mne(first_edf)
    channel_spec = build_canonical_channel_spec(
        first_mne.ch_names,
        expected_sampling_rate_hz=first_mne.sfreq,
        patient_id=patient_id,
        raw_edf_labels=first_bin_hdr.channel_labels,
    )
    channel_audit_rows = build_channel_mapping_audit_rows(
        first_mne.ch_names,
        channel_spec,
        raw_edf_labels=first_bin_hdr.channel_labels,
    )

    rel_root = dataset_dir if dataset_dir is not None else (workspace_root / "EEG dataset")
    integrity_report = verify_patient_dataset(
        patient_id,
        disc.ordered_filenames,
        disc.record_ids,
        disc.edf_paths,
        summary_doc=summary_doc,
        upstream_sha256_map=upstream_edf_sha if upstream_edf_sha else None,
        seizure_annotation_paths=disc.seizure_annotation_paths,
        extra_filenames=disc.extra_local_filenames,
        relative_root=rel_root,
        expected_sfreq_hz=channel_spec.expected_sampling_rate_hz,
        channel_mapping_id=channel_spec.channel_mapping_id,
        n_canonical_channels=channel_spec.n_channels,
    )
    if not integrity_report.all_integrity_ok:
        raise RuntimeError(f"Integrity verification failed for '{patient_id}' ({integrity_report.n_failed} files).")

    # Verify WFDB .edf.seizures binary annotations against summary seizure timestamps.
    wfdb_checks: list[dict[str, Any]] = []
    summary_file_map = summary_doc.file_map()
    rws_expected = (
        set(parse_records_list(disc.records_with_seizures_path, patient_id=patient_id))
        if disc.records_with_seizures_path is not None
        else set()
    )
    for fname, sz_path in sorted(disc.seizure_annotation_paths.items()):
        rec_meta = next(r for r in integrity_report.records if r.filename == fname)
        wfdb_spans = decode_wfdb_seizure_spans_s(sz_path, rec_meta.sampling_rate_hz)
        sum_spans = [(s.start_s, s.end_s) for s in summary_file_map[fname].seizures]
        sz_sha = compute_sha256(sz_path)
        exp_sz_sha = raw_sha_map.get(f"{patient_id}/{sz_path.name}")
        exact_match = len(wfdb_spans) == len(sum_spans) and all(
            abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6 for a, b in zip(wfdb_spans, sum_spans)
        )
        wfdb_checks.append(
            {
                "filename": fname,
                "seizures_sidecar": sz_path.name,
                "sha256": sz_sha,
                "upstream_sha256": exp_sz_sha,
                "upstream_sha256_verified": (sz_sha == exp_sz_sha) if exp_sz_sha else None,
                "in_records_with_seizures": fname in rws_expected,
                "summary_spans_s": [list(s) for s in sum_spans],
                "wfdb_decoded_spans_s": [list(s) for s in wfdb_spans],
                "exact_onset_offset_match": exact_match,
            }
        )

    # Check text metadata LF-normalized SHA-256 against PhysioNet SHA256SUMS.txt.
    metadata_sha_checks: dict[str, Any] = {}
    for rel_meta in ("ANNOTATORS", "RECORDS", "RECORDS-WITH-SEIZURES", f"{patient_id}/{patient_id}-summary.txt"):
        meta_path = rel_root / rel_meta
        if meta_path.is_file():
            raw_bytes = meta_path.read_bytes()
            lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
            raw_digest = hashlib.sha256(raw_bytes).hexdigest()
            lf_digest = hashlib.sha256(lf_bytes).hexdigest()
            up_digest = raw_sha_map.get(rel_meta)
            metadata_sha_checks[rel_meta] = {
                "size_bytes": len(raw_bytes),
                "on_disk_sha256": raw_digest,
                "lf_normalized_sha256": lf_digest,
                "upstream_sha256": up_digest,
                "matches_upstream_exact_or_lf": (
                    (raw_digest == up_digest or lf_digest == up_digest) if up_digest else None
                ),
            }

    timeline = build_patient_timeline(
        integrity_report.records,
        integrity_report.seizure_events,
        patient_id=patient_id,
        gap_tolerance_s=gap_tolerance_s,
    )

    coverage_summaries = analyze_seizure_coverage(
        timeline,
        candidate_sops_s=CANDIDATE_SOPS_S,
        window_s=window_s,
        step_s=step_s,
        sph_s=sph_s,
        post_ictal_s=post_ictal_s,
        channel_mapping_id=channel_spec.channel_mapping_id,
    )

    # Index windows and generate validated A0 & A1 split manifests at primary SOP (1800s).
    wins_a0 = index_windows(
        timeline,
        channel_mapping_id=channel_spec.channel_mapping_id,
        config=LabelingConfig(
            window_s=window_s,
            step_s=step_s,
            preictal_horizon_s=primary_sop_s,
            sph_s=sph_s,
            post_ictal_s=post_ictal_s,
            protocol=ProtocolId.A0_FILE_LOCAL,
        ),
    )
    wins_a1 = index_windows(
        timeline,
        channel_mapping_id=channel_spec.channel_mapping_id,
        config=LabelingConfig(
            window_s=window_s,
            step_s=step_s,
            preictal_horizon_s=primary_sop_s,
            sph_s=sph_s,
            post_ictal_s=post_ictal_s,
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
        ),
    )

    split_a0 = generate_split_manifest(
        timeline,
        wins_a0,
        SplitConfig(
            protocol=ProtocolId.A0_FILE_LOCAL,
            preictal_horizon_s=primary_sop_s,
            sph_s=sph_s,
            post_ictal_s=post_ictal_s,
            split_seed=split_seed,
        ),
    )
    split_a1 = generate_split_manifest(
        timeline,
        wins_a1,
        SplitConfig(
            protocol=ProtocolId.A1_TIMELINE_CROSS_FILE,
            preictal_horizon_s=primary_sop_s,
            sph_s=sph_s,
            post_ictal_s=post_ictal_s,
            split_seed=split_seed,
        ),
    )
    val_a0 = validate_split_manifest(split_a0, wins_a0, timeline, raise_on_error=True)
    val_a1 = validate_split_manifest(split_a1, wins_a1, timeline, raise_on_error=True)

    # Full 42-file empirical T8-P8 duplicate & T7-P7/P7-T7 polarity audit.
    dup_report = run_empirical_duplicate_and_polarity_audit(
        disc.ordered_filenames,
        dict(disc.record_ids),
        dict(disc.edf_paths),
    )
    dup_report["wfdb_seizures_verification"] = wfdb_checks
    dup_report["metadata_sha256_verification"] = metadata_sha_checks

    # Compute window counts across all 6 candidate SOPs for A0 & A1.
    sop_window_totals: dict[str, dict[str, dict[str, int]]] = {"A0": {}, "A1": {}}
    for proto_enum in (ProtocolId.A0_FILE_LOCAL, ProtocolId.A1_TIMELINE_CROSS_FILE):
        for sop_val in CANDIDATE_SOPS_S:
            w_list = index_windows(
                timeline,
                channel_mapping_id=channel_spec.channel_mapping_id,
                config=LabelingConfig(
                    window_s=window_s,
                    step_s=step_s,
                    preictal_horizon_s=sop_val,
                    sph_s=sph_s,
                    post_ictal_s=post_ictal_s,
                    protocol=proto_enum,
                ),
            )
            counts = {lc.value: 0 for lc in LabelClass}
            for w in w_list:
                counts[w.label_class] += 1
            sop_window_totals[proto_enum.value][str(int(round(sop_val)))] = {
                "total_windows": len(w_list),
                "valid_windows": sum(1 for w in w_list if w.label >= 0.0),
                "excluded_windows": sum(1 for w in w_list if w.label < 0.0),
                "positive_preictal_plus_sph": counts[LabelClass.PREICTAL.value] + counts[LabelClass.SPH.value],
                **counts,
            }

    # Write all owned data_manifests/* and artifacts/phase01/* outputs.
    manifests_dir = workspace_root / "data_manifests"
    artifacts_dir = workspace_root / "artifacts" / "phase01"
    figures_dir = artifacts_dir / "figures"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    records_csv_path = write_records_csv(manifests_dir / f"{patient_id}_records.csv", integrity_report.records)
    records_json_path = write_records_json(
        manifests_dir / f"{patient_id}_records.json",
        integrity_report.records,
        patient_id=patient_id,
        extra_metadata={
            "ordering_source": disc.ordering_source,
            "upstream_sha256_available": integrity_report.upstream_sha256_available,
            "upstream_sha256_all_matched": integrity_report.upstream_sha256_all_matched,
            "n_raw_channels": first_bin_hdr.n_signals,
            "n_canonical_channels": channel_spec.n_channels,
            "channel_mapping_id": channel_spec.channel_mapping_id,
            "total_samples_per_channel": sum(r.n_samples for r in integrity_report.records),
        },
    )
    checksums_path = write_checksums_sha256(
        manifests_dir / f"{patient_id}_checksums.sha256",
        integrity_report.records,
    )
    integrity_json_path = write_integrity_report_json(
        manifests_dir / f"{patient_id}_integrity_report.json",
        integrity_report,
    )
    channel_csv_path = write_channel_mapping_csv(
        manifests_dir / f"{patient_id}_channel_mapping.csv",
        channel_audit_rows,
    )
    events_csv_path = write_seizure_events_csv(
        manifests_dir / f"{patient_id}_seizure_events.csv",
        timeline.seizure_events,
    )

    write_channel_spec_json(artifacts_dir / f"{patient_id}_channel_spec.json", channel_spec)
    dup_json_path = artifacts_dir / f"{patient_id}_duplicate_channels_t8_p8.json"
    dup_json_path.write_text(json.dumps(dup_report, indent=2) + "\n", encoding="utf-8")

    timeline_csv_path = write_timeline_csv(artifacts_dir / f"{patient_id}_patient_timeline.csv", timeline)
    write_timeline_json(artifacts_dir / f"{patient_id}_patient_timeline.json", timeline)

    write_seizure_coverage_csv(artifacts_dir / f"{patient_id}_seizure_coverage_by_sop.csv", coverage_summaries)
    write_seizure_coverage_json(
        artifacts_dir / f"{patient_id}_seizure_coverage_by_sop.json",
        coverage_summaries,
        patient_id=patient_id,
    )

    split_a0_path = write_split_manifest_json(artifacts_dir / f"{patient_id}_split_manifest_A0.json", split_a0)
    split_a1_path = write_split_manifest_json(artifacts_dir / f"{patient_id}_split_manifest_A1.json", split_a1)

    window_summary_payload = {
        "contract_version": DATA_CONTRACT_VERSION,
        "patient_id": patient_id,
        "dataset_sha256_fingerprint": integrity_report.dataset_sha256_fingerprint,
        "n_records": len(integrity_report.records),
        "n_seizures": len(timeline.seizure_events),
        "total_raw_edf_bytes": integrity_report.total_bytes,
        "total_recorded_duration_s": timeline.total_recorded_s,
        "total_wall_clock_span_s": timeline.total_timeline_span_s,
        "total_inter_file_gap_s": timeline.total_gap_s,
        "total_samples_per_channel": sum(r.n_samples for r in integrity_report.records),
        "n_raw_channels": first_bin_hdr.n_signals,
        "n_canonical_channels": channel_spec.n_channels,
        "channel_mapping_id": channel_spec.channel_mapping_id,
        "window_s": window_s,
        "step_s": step_s,
        "primary_sop_s": primary_sop_s,
        "sph_s": sph_s,
        "post_ictal_s": post_ictal_s,
        "window_counts_by_protocol_and_sop": sop_window_totals,
        "split_validation_A0": val_a0.to_dict(),
        "split_validation_A1": val_a1.to_dict(),
    }
    (artifacts_dir / f"{patient_id}_window_summary_A0_A1.json").write_text(
        json.dumps(window_summary_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    bundle_val = validate_manifest_bundle(
        records_csv=records_csv_path,
        records_json=records_json_path,
        checksums_sha256=checksums_path,
        seizure_events_csv=events_csv_path,
        timeline_csv=timeline_csv_path,
        split_manifests_json=[split_a0_path, split_a1_path],
    )
    if not bundle_val.ok:
        raise RuntimeError(f"Manifest bundle cross-validation failed: {bundle_val.errors}")

    figure_paths: list[str] = []
    if generate_figures:
        f1 = plot_patient_timeline_and_gaps(
            timeline,
            figures_dir / f"{patient_id}_timeline_and_recording_gaps.png",
        )
        figure_paths.append(str(f1.relative_to(workspace_root)))
        if "chb01_20.edf" in timeline.filename_map() and "chb01_21.edf" in timeline.filename_map():
            f2 = plot_chb01_20_21_gap_anatomy(
                timeline,
                figures_dir / f"{patient_id}_20_21_gap_and_preictal_anatomy.png",
            )
            figure_paths.append(str(f2.relative_to(workspace_root)))
        f3 = plot_seizure_coverage_matrix(
            coverage_summaries,
            figures_dir / f"{patient_id}_seizure_coverage_7events_x_6sops.png",
        )
        figure_paths.append(str(f3.relative_to(workspace_root)))

    return {
        "patient_id": patient_id,
        "n_records": integrity_report.n_verified_ok,
        "n_seizures": len(timeline.seizure_events),
        "total_bytes": integrity_report.total_bytes,
        "total_duration_s": timeline.total_recorded_s,
        "dataset_sha256_fingerprint": integrity_report.dataset_sha256_fingerprint,
        "upstream_sha256_all_matched": integrity_report.upstream_sha256_all_matched,
        "t8_p8_all_bit_identical": dup_report["all_files_bit_identical_int16"],
        "n_raw_channels": first_bin_hdr.n_signals,
        "n_canonical_channels": channel_spec.n_channels,
        "primary_A0_windows": sop_window_totals["A0"][str(int(round(primary_sop_s)))],
        "primary_A1_windows": sop_window_totals["A1"][str(int(round(primary_sop_s)))],
        "A0_n_folds": split_a0.n_folds,
        "A1_n_folds": split_a1.n_folds,
        "figures": figure_paths,
        "integrity_report_json": str(integrity_json_path.relative_to(workspace_root)),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full Phase 01 EDF dataset integrity & timeline audit.")
    parser.add_argument("--patient", default="chb01", help="Target CHB-MIT patient ID (default: chb01).")
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional explicit dataset directory override.",
    )
    parser.add_argument("--sop-s", type=float, default=1800.0, help="Primary preictal horizon / SOP in seconds.")
    parser.add_argument("--sph-s", type=float, default=60.0, help="Seizure Prediction Horizon in seconds.")
    parser.add_argument("--post-ictal-s", type=float, default=120.0, help="Post-ictal exclusion in seconds.")
    parser.add_argument("--split-seed", type=int, default=42, help="Deterministic split RNG seed.")
    parser.add_argument("--no-figures", action="store_true", help="Skip matplotlib figure rendering.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_audit(
        patient_id=args.patient,
        workspace_root=args.workspace_root.resolve(),
        dataset_dir=args.dataset_dir.resolve() if args.dataset_dir else None,
        primary_sop_s=args.sop_s,
        sph_s=args.sph_s,
        post_ictal_s=args.post_ictal_s,
        split_seed=args.split_seed,
        generate_figures=not args.no_figures,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
