"""Retrospective causal streaming replay visualization (`< 250 KB` PNG, strictly post-hoc overlays).

Renders a 4-panel diagnostic figure from already-completed `CausalStreamingEngine` replay
outputs:
  - Panel A: Multi-channel causally filtered EEG excerpt + current decision cursor `t_decision`
    + post-hoc retrospective ground-truth `SOP` / `SPH` / `Ictal` bands overlaid strictly
    AFTER replay completes (explicitly never supplied to `CausalStreamingEngine`).
  - Panel B: Calibrated urgency trajectory `s(t)` vs frozen `APT` threshold (and optional
    `PastOnlyAdaptiveThresholdController` trajectory `tau_adapt(t)`).
  - Panel C: Causal `Firing Power` (`fp_thr_on=0.50`, `fp_thr_off=0.25` hysteresis bands),
    active alarm episode shading, and `900 s` post-deactivation refractory suppression shading.
  - Panel D: Per-step `batch_size=1` compute latency (`ms/window`) vs `5,000 ms` real-time
    step deadline with `median / p95 / p99 / max` summary box.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.schema import SeizureEvent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def render_streaming_replay_demo(
    *,
    output_path: Path | str,
    decisions: Sequence[Mapping[str, Any]],
    eeg_excerpt_uv: np.ndarray | None = None,
    eeg_excerpt_times_s: np.ndarray | None = None,
    eeg_channel_names: Sequence[str] | None = None,
    retrospective_seizure_events: Sequence[SeizureEvent] = (),
    preictal_horizon_s: float = 1800.0,
    sph_s: float = 60.0,
    fp_thr_on: float = 0.50,
    fp_thr_off: float = 0.25,
    deadline_ms: float = 5000.0,
    title: str = "Branch B Causal Real-Time Streaming Replay Demo (Post-Hoc Ground-Truth Overlay)",
    max_file_bytes: int = 250_000,
    max_eeg_channels: int = 4,
) -> dict[str, Any]:
    """Render a compact `< 250 KB` 4-panel streaming diagnostic figure strictly after replay ends."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not decisions:
        raise ValueError("decisions must be non-empty to render streaming replay demo.")

    t_dec = np.asarray([float(d["decision_time_s"]) for d in decisions], dtype=np.float64)
    t_origin = float(t_dec[0])
    t_min_rel = (t_dec - t_origin) / 60.0

    scores = np.asarray([float(d["calibrated_score"]) for d in decisions], dtype=np.float64)
    taus = np.asarray([float(d["threshold_used"]) for d in decisions], dtype=np.float64)
    fps = np.asarray([float(d["firing_power"]) for d in decisions], dtype=np.float64)
    alarms = np.asarray([int(d["alarm_active"]) for d in decisions], dtype=np.int32)
    suppressed = np.asarray([bool(d["refractory_active"]) for d in decisions], dtype=bool)
    lat_ms = np.asarray(
        [float(d.get("total_compute_ms", 0.0)) for d in decisions],
        dtype=np.float64,
    )
    gaps = np.asarray([bool(d.get("gap_reset_triggered", False)) for d in decisions], dtype=bool)
    alt_tau_vals = [
        float(d["frozen_apt_threshold"])
        for d in decisions
        if d.get("frozen_apt_threshold") is not None and math.isfinite(float(d["frozen_apt_threshold"]))
    ]
    has_separate_frozen_apt = (
        len(alt_tau_vals) == len(decisions)
        and float(np.max(np.abs(np.asarray(alt_tau_vals) - taus))) > 1e-9
    )

    t_span_start = float(t_dec[0])
    t_span_end = float(t_dec[-1])

    def _overlay_retrospective_truth(ax: Any, *, show_legend: bool = False) -> None:
        labeled = {"sop": False, "sph": False, "ictal": False}
        for ev in retrospective_seizure_events:
            on_s = float(ev.patient_onset_s if ev.patient_onset_s is not None else ev.file_onset_s)
            off_s = float(ev.patient_offset_s if ev.patient_offset_s is not None else ev.file_offset_s)
            pre_start = on_s - float(preictal_horizon_s)
            sph_start = on_s - float(sph_s)
            if off_s < t_span_start or pre_start > t_span_end:
                continue
            x_pre0 = max(t_span_start, pre_start)
            x_pre1 = min(t_span_end, sph_start)
            if x_pre1 > x_pre0:
                ax.axvspan(
                    (x_pre0 - t_origin) / 60.0,
                    (x_pre1 - t_origin) / 60.0,
                    color="#f59e0b",
                    alpha=0.14,
                    label=("Post-hoc SOP (not in stream)" if (show_legend and not labeled["sop"]) else None),
                )
                labeled["sop"] = True
            x_sph0 = max(t_span_start, sph_start)
            x_sph1 = min(t_span_end, on_s)
            if x_sph1 > x_sph0:
                ax.axvspan(
                    (x_sph0 - t_origin) / 60.0,
                    (x_sph1 - t_origin) / 60.0,
                    color="#ef4444",
                    alpha=0.18,
                    label=("Post-hoc SPH (60s)" if (show_legend and not labeled["sph"]) else None),
                )
                labeled["sph"] = True
            x_ic0 = max(t_span_start, on_s)
            x_ic1 = min(t_span_end, off_s)
            if x_ic1 > x_ic0:
                ax.axvspan(
                    (x_ic0 - t_origin) / 60.0,
                    (x_ic1 - t_origin) / 60.0,
                    color="#991b1b",
                    alpha=0.30,
                    label=("Post-hoc Ictal" if (show_legend and not labeled["ictal"]) else None),
                )
                labeled["ictal"] = True
            if t_span_start <= on_s <= t_span_end:
                ax.axvline((on_s - t_origin) / 60.0, color="#991b1b", linestyle="--", linewidth=1.0)

    def _build_and_save(dpi: int) -> None:
        fig, axes = plt.subplots(4, 1, figsize=(11.5, 8.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.1, 1.1, 0.85]})
        fig.suptitle(title, fontsize=11.5, fontweight="bold", y=0.985)

        # Panel A: Multi-channel causal EEG trace + decision cursor
        ax0 = axes[0]
        _overlay_retrospective_truth(ax0, show_legend=True)
        if eeg_excerpt_uv is not None and eeg_excerpt_times_s is not None and eeg_excerpt_uv.size > 0:
            arr = np.asarray(eeg_excerpt_uv, dtype=np.float64)
            t_eeg_min = (np.asarray(eeg_excerpt_times_s, dtype=np.float64) - t_origin) / 60.0
            n_ch = min(int(max_eeg_channels), int(arr.shape[0]))
            # Downsample display strictly for compact vector rasterization (never alters engine DSP)
            stride = max(1, int(math.ceil(arr.shape[1] / 2500.0)))
            t_plot = t_eeg_min[::stride]
            scale_uv = max(25.0, float(np.percentile(np.abs(arr[:n_ch]), 95.0)) * 2.2)
            yticks: list[float] = []
            ylabels: list[str] = []
            for c_idx in range(n_ch):
                offset = float(n_ch - 1 - c_idx) * scale_uv
                ax0.plot(t_plot, arr[c_idx, ::stride] + offset, linewidth=0.55, color="#1f2937", alpha=0.88)
                yticks.append(offset)
                lbl = (
                    str(eeg_channel_names[c_idx])
                    if (eeg_channel_names is not None and c_idx < len(eeg_channel_names))
                    else f"Ch{c_idx}"
                )
                ylabels.append(lbl)
            ax0.set_yticks(yticks)
            ax0.set_yticklabels(ylabels, fontsize=8)
        else:
            ax0.plot(t_min_rel, scores, linewidth=0.8, color="#374151", alpha=0.5)
            ax0.set_ylabel("Causal Signal", fontsize=8.5)
        ax0.axvline(t_min_rel[-1], color="#2563eb", linestyle=":", linewidth=1.2, label="Decision cursor t_dec")
        for g_idx in np.where(gaps)[0]:
            if g_idx > 0:
                ax0.axvline(t_min_rel[g_idx], color="#6b7280", linestyle="-.", linewidth=0.8, alpha=0.7)
        ax0.set_title("A. Causally Filtered EEG Trace (Post-Hoc Ground-Truth Overlaid Strictly After Replay)", fontsize=9.5, loc="left")
        ax0.legend(loc="upper right", fontsize=7.5, ncol=3, framealpha=0.85)
        ax0.grid(True, alpha=0.22)

        # Panel B: Calibrated urgency vs APT / past-only adaptive threshold
        ax1 = axes[1]
        _overlay_retrospective_truth(ax1, show_legend=False)
        ax1.plot(t_min_rel, scores, color="#1d4ed8", linewidth=1.0, label="Calibrated urgency s(t)")
        if has_separate_frozen_apt:
            ax1.plot(
                t_min_rel,
                np.asarray(alt_tau_vals, dtype=np.float64),
                color="#4b5563",
                linestyle="--",
                linewidth=1.0,
                label="Frozen APT tau",
            )
            ax1.plot(t_min_rel, taus, color="#dc2626", linewidth=1.1, label="Past-only adaptive tau(t)")
        else:
            ax1.plot(t_min_rel, taus, color="#dc2626", linestyle="--", linewidth=1.1, label="Threshold tau(t)")
        exc = scores >= taus
        if np.any(exc):
            ax1.scatter(t_min_rel[exc], scores[exc], s=8, color="#dc2626", alpha=0.65, zorder=4, label="Exceedance s(t)>=tau")
        ax1.set_ylim(-0.02, 1.05)
        ax1.set_ylabel("Urgency", fontsize=8.5)
        ax1.set_title("B. Urgency Score Trajectory & Causal Threshold Policy", fontsize=9.5, loc="left")
        ax1.legend(loc="upper right", fontsize=7.5, ncol=3, framealpha=0.85)
        ax1.grid(True, alpha=0.22)

        # Panel C: Firing Power, Hysteresis, Alarm & Refractory
        ax2 = axes[2]
        _overlay_retrospective_truth(ax2, show_legend=False)
        ax2.plot(t_min_rel, fps, color="#0f766e", linewidth=1.1, label="Causal Firing Power (60s)")
        ax2.axhline(float(fp_thr_on), color="#dc2626", linestyle="--", linewidth=0.9, label=f"FP_on={fp_thr_on:.2f}")
        ax2.axhline(float(fp_thr_off), color="#64748b", linestyle=":", linewidth=0.9, label=f"FP_off={fp_thr_off:.2f}")
        ax2.fill_between(
            t_min_rel,
            0.0,
            1.02,
            where=(alarms > 0),
            color="#ef4444",
            alpha=0.24,
            label="Active Alarm",
        )
        ax2.fill_between(
            t_min_rel,
            0.0,
            1.02,
            where=suppressed,
            color="#94a3b8",
            alpha=0.22,
            label="Refractory (900s)",
        )
        ax2.set_ylim(-0.02, 1.05)
        ax2.set_ylabel("Firing Power", fontsize=8.5)
        ax2.set_title("C. Causal Firing Power, Hysteresis, Alarm Emissions & Refractory Suppression", fontsize=9.5, loc="left")
        ax2.legend(loc="upper right", fontsize=7.5, ncol=4, framealpha=0.85)
        ax2.grid(True, alpha=0.22)

        # Panel D: Per-step batch_size=1 compute latency
        ax3 = axes[3]
        ax3.plot(t_min_rel, lat_ms, color="#7c3aed", linewidth=0.9, label="batch_size=1 compute latency (ms)")
        ymax = max(50.0, float(np.max(lat_ms)) * 1.35)
        if ymax >= deadline_ms * 0.6:
            ax3.axhline(float(deadline_ms), color="#dc2626", linestyle="--", linewidth=0.9, label=f"Deadline={deadline_ms:.0f} ms")
        med_ms = float(np.median(lat_ms))
        p95_ms = float(np.percentile(lat_ms, 95.0))
        p99_ms = float(np.percentile(lat_ms, 99.0))
        max_ms = float(np.max(lat_ms))
        ax3.text(
            0.012,
            0.84,
            f"median={med_ms:.2f} ms | p95={p95_ms:.2f} ms | p99={p99_ms:.2f} ms | max={max_ms:.2f} ms (deadline={deadline_ms:.0f} ms)",
            transform=ax3.transAxes,
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f5f3ff", "edgecolor": "#c4b5fd"},
        )
        ax3.set_ylim(0.0, ymax)
        ax3.set_ylabel("Latency (ms)", fontsize=8.5)
        ax3.set_xlabel("Elapsed Replay Time from Stream Start (minutes)", fontsize=9.0)
        ax3.set_title("D. Real-Time Single-Window (batch_size=1) Compute Latency", fontsize=9.5, loc="left")
        ax3.legend(loc="upper right", fontsize=7.5, framealpha=0.85)
        ax3.grid(True, alpha=0.22)

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
        fig.savefig(out_path, dpi=dpi, format="png")
        plt.close(fig)

    used_dpi = 140
    for cand_dpi in (140, 115, 95, 80):
        used_dpi = cand_dpi
        _build_and_save(cand_dpi)
        if out_path.stat().st_size <= int(max_file_bytes):
            break

    n_alarm_onsets = int(np.sum((alarms == 1) & np.concatenate(([True], alarms[:-1] == 0))))
    return {
        "png_path": str(out_path),
        "byte_size": int(out_path.stat().st_size),
        "within_size_limit": bool(out_path.stat().st_size <= int(max_file_bytes)),
        "dpi_used": int(used_dpi),
        "sha256": _sha256_file(out_path),
        "n_decisions": len(decisions),
        "n_alarm_onsets": n_alarm_onsets,
        "oracle_used_during_replay": False,
        "post_hoc_events_overlaid": int(len(retrospective_seizure_events)),
    }
