"""NI-DAQ timing check for sessions whose aud stim times come from the NI-DAQ.

Before `npc_sync.FIRST_SOUND_ON_SYNC_DATE` (2023-08-31) there's no sound line on sync, so
aud stim onsets (task and RF mapping) are found in the NI-DAQ recording of the speaker
signal, mapped to sync by the NI-DAQ's barcodes. Nothing else on sync is recorded by the
NI-DAQ in those sessions (no reward line, no mic click), so an offset between the NI-DAQ's
analog samples and its own TTL (barcode) stamps can't be measured directly. One was found
later in 741148_2024-10-15: analog ~24.5 ms early, with a perfect barcode fit
(hub/outputs/aud-waveform-qc-failures.md).

Indirect check used here: the latency of the sound onset after the vsync of the frame that
triggered it. It is very stable within a hardware/software era (session medians within
~1 ms) and steps between eras, so a session whose median latency is off its era's value
by a constant amount most likely has an NI-DAQ offset (a real latency change would usually
affect consecutive sessions on the rig).

Era values: medians of session medians, v0.0.303 cache, 52 sessions before 2023-08-31
(script hub/runs/scratch/aud_latency_population.py, output hub/runs/scratch/out/aud_latency_population.out).
"""

from __future__ import annotations

import datetime

import matplotlib.pyplot as plt
import numpy as np
import npc_sessions
import npc_sync

MAX_DEVIATION_MS = 2.0
"""Allowed difference between the session median and its era's value"""

ERA_LATENCY_MS: tuple[tuple[datetime.date, datetime.date, float, str], ...] = (
    # (first date, last date, median latency, label) - inclusive date ranges
    (datetime.date(2022, 7, 1), datetime.date(2022, 8, 10), 17.8, "internal, 2022-07/08 (3 sessions)"),
    (datetime.date(2022, 8, 11), datetime.date(2022, 8, 31), 100.7, "internal, 626791 (3 sessions)"),
    (datetime.date(2022, 9, 1), datetime.date(2023, 6, 30), 61.2, "internal / sound card (31 sessions)"),
    (datetime.date(2023, 7, 1), datetime.date(2023, 8, 6), 36.8, "daq, 2023-07 (8 sessions)"),
    (datetime.date(2023, 8, 7), datetime.date(2023, 8, 23), 13.75, "daq, 2023-08 (8 sessions)"),
    (datetime.date(2023, 8, 24), datetime.date(2023, 8, 30), 7.74, "daq, from 2023-08-24 (4 sessions)"),
)


def expected_latency_ms(date: datetime.date) -> tuple[float, str] | None:
    for first, last, value, label in ERA_LATENCY_MS:
        if first <= date <= last:
            return value, label
    return None


def plot_nidaq_aud_latency(
    session: npc_sessions.DynamicRoutingSession,
) -> plt.Figure | None:
    """Aud stim onset (from the NI-DAQ) minus the vsync of the triggering frame, per task
    trial, vs the value expected for the session's era."""
    if not (session.is_task and session.is_sync and session.is_ephys):
        return None
    date = session.id.date.dt
    if date >= npc_sync.FIRST_SOUND_ON_SYNC_DATE:
        return None  # aud onsets come from the sync line: NI-DAQ offset doesn't matter
    trials = session.trials[:]
    aud = trials[trials["is_aud_stim"]]
    if aud.empty:
        return None
    flip_times = np.asarray(session._trials._flip_times)
    frames = np.asarray(session._trials._sam.stimStartFrame)[aud["trial_index"].to_numpy()]
    latency_ms = (aud["stim_start_time"].to_numpy() - flip_times[frames]) * 1000
    # trials without a NI-DAQ onset fall back to the frame time (latency 0)
    fallback = np.abs(latency_ms) < 1e-6
    measured = latency_ms[~fallback & np.isfinite(latency_ms)]
    expected = expected_latency_ms(date)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True, width_ratios=(3, 1))
    ax = axes[0]
    t = aud["stim_start_time"].to_numpy()
    ax.scatter(t[~fallback], latency_ms[~fallback], s=2, c="k", label="NI-DAQ onset")
    if fallback.any():
        ax.scatter(t[fallback], latency_ms[fallback], s=2, c="grey", label="no NI-DAQ onset (frame time used)")
    ax.set(xlabel="experiment time (s)", ylabel="aud onset - vsync of trigger frame (ms)")
    ax.legend(fontsize=6, loc="upper right")
    axes[1].hist(measured, bins=40, orientation="horizontal", color="k")
    axes[1].set(xlabel="trials")

    median = float(np.median(measured)) if len(measured) else np.nan
    status = ""
    color = "k"
    for a in axes:
        a.axhline(median, c="b", lw=0.8, ls="--")
    if expected is not None:
        value, label = expected
        for a in axes:
            a.axhspan(value - MAX_DEVIATION_MS, value + MAX_DEVIATION_MS, color="g", alpha=0.2, lw=0)
        diff = median - value
        ok = abs(diff) <= MAX_DEVIATION_MS
        status = f"\nera {label}: {value:.1f} ms | session - era: {diff:+.1f} ms -> {'ok' if ok else 'POSSIBLE NI-DAQ OFFSET'}"
        color = "k" if ok else "r"
    else:
        status = "\nno era value for this date"
    fig.suptitle(
        f"NI-DAQ aud onset latency (task) {session.id}\nmedian {median:.1f} ms (blue), n={len(measured)}, "
        f"{int(fallback.sum())} without NI-DAQ onset{status}",
        fontsize=8,
        color=color,
    )
    fig.tight_layout()
    return fig
