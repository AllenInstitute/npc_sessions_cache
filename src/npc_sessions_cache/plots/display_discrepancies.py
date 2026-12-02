"""Where do the photodiode display times disagree with the stim file and the vsyncs, which
known cause explains each disagreement, and does it put a trial time at risk?

Three records of each frame:

- stim file `frameIntervals`: PsychoPy's `flip()` timestamps on the stim computer. Trusted as a
  ledger (how many frames, how many refreshes lost), never for timing
- frame signal on sync: rising edge before the frame is drawn, falling edge ("vsync") when
  `flip()` returns. A normal-length pulse means the falling edge is on time
- photodiode: the display time. In box-1 blocks every frame toggles the square (measured); in
  box-N blocks only every Nth frame does, and the frames in between are placed by rule from the
  vsyncs (not measured)

Every frame is classified by its display time relative to its own sync edges,
`r = (display - vsync falling edge - local latency) / refresh` (local latency: running median of
display - vsync over `LATENCY_WINDOW` frames, so a slow drift isn't mistaken for single-frame
errors; the drift itself is checked separately), and its frame-signal pulse (falling - rising
edge). A frame can be on screen before its falling edge (flip() returned late) but not before its
frame signal went high:

| class | rule | what it is | alignment risk |
|---|---|---|---|
| agrees | abs(r) < 1/2 | display follows the vsync (incl. ordinary dropped frames, where all three records agree, and flip() returning < 1/2 refresh late) | none |
| late flip() return | r <= -1/2 and -r * refresh <= pulse + 1 ms | the frame reached the screen on time but flip() returned late, so the vsync (and the stim file) are late. Includes holds that the stim file/vsync put on the frame before (the +1 pairs of the old long-frame plot) and late returns that catch up on the next frame (its stim-only ticks) | none: the display time is right (validated against the analog photodiode; the 'diode sag' alternative is ruled out: hub experiments/timing-quartile/sag_test.py) |
| unmeasured, late vsync | not measured (box-N frame between toggles), pulse > `LATE_VSYNC_PULSE` (1.5) refreshes and r > -1/2 | placed from a vsync that is itself late: the frame may have been on screen a refresh or more earlier | possible 1+ refresh error: review |
| vsync + latency | npc_stim `frame_source` 2 | npc_stim couldn't assign the frame's diode flip and used vsync + median latency | review |
| interpolated | npc_stim `frame_source` 1 | vsync or diode edge reconstructed by a sync patch | none (not checked) |
| unsupported | anything else with abs(r) >= 1/2 | nothing on sync explains the display time: a misassigned diode flip or a placement bug | a refresh or more off: fail at a stim onset/offset |

And per interval (frame j-1 -> j), stim file vs vsync:

| stim file only | abs(stim interval - vsync interval) >= 1/2 refresh | PsychoPy's timestamp is off (taken before the real swap: the -1 pairs of the old plot) | none: stim-file times aren't used |

Block-level: frame count (stim file vs display times: fail if different), median latency (more
than 1/2 refresh from `EXPECTED_LATENCY`: fail - every frame shifted, which the local latency would
otherwise absorb), and latency drift (range of the local latency >= 1/2 refresh: review - the
estimator's rules assume a constant latency).

Verdict: 'failed' if the frame counts differ, the median latency is off, or any visual stim onset/offset frame is
'unsupported'; 'review' if any onset/offset frame is 'unmeasured, late vsync' or 'vsync +
latency', any other frame is 'unsupported', or the latency drifts by >= 1/2 refresh; else
'passed'. Constant-lag blocks: the display checks are not applicable (display = vsync + constant
by construction); only the frame count and the stim-file intervals are shown.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

LATENCY_WINDOW = 301
"""frames in the running median of display - vsync used as the local latency"""
MAX_LISTED = 200
EXPECTED_LATENCY = 0.02755
"""s: display - vsync falling edge (`npc_stim.display_times.CONSTANT_MONITOR_LAG`, incl. 8 ms to
the monitor's center). v0.0.303 photodiode task blocks: block medians 27.3-29.4 ms"""
MONITOR_CENTER_REFRESH_TIME = 0.008
"""s: display times are this long after the photodiode edge (as `npc_stim.display_times`)"""
ANALOG_CHANNEL_WINDOW_SEC = 2.0
"""s of NI-DAQ data used to find the analog photodiode channel (correlation with the TTL line)"""
LATE_VSYNC_PULSE = 1.5
"""refreshes: frame-signal pulse above which an unmeasured frame's falling edge may be a refresh
or more late. Measured box-1 frames one refresh late on the vsync (172 sessions, hub
experiments/timing-quartile/sag_test.py): pulse 1.1-1.5 refreshes: 2 of 17,477 on screen a refresh
before the falling edge implies; > 1.5 refreshes: 26 of 49"""
RISE_TOLERANCE = 0.001
"""s: a frame can't be on screen before its frame signal went high (+ latency); tolerance for
latency jitter. Small enough that a frame a whole refresh early with a normal pulse (rising edge
~1 ms after the previous vertical blank) is not explained"""

AGREES = "agrees"
LATE_RETURN = "late flip() return"
UNMEASURED_LATE_VSYNC = "unmeasured, late vsync"
CONSTANT_LAG = "vsync + latency"
INTERPOLATED = "interpolated"
UNSUPPORTED = "unsupported"
STIM_FILE_ONLY = "stim file only"

FRAME_CLASSES = (LATE_RETURN, STIM_FILE_ONLY, INTERPOLATED, CONSTANT_LAG, UNMEASURED_LATE_VSYNC, UNSUPPORTED)
"""shown in the figure (bottom row = worst)"""
RISK = {
    LATE_RETURN: "none",
    STIM_FILE_ONLY: "none",
    INTERPOLATED: "none",
    CONSTANT_LAG: "review",
    UNMEASURED_LATE_VSYNC: "review",
    UNSUPPORTED: "FAIL at onset/offset",
}
MEANING = {
    LATE_RETURN: "on screen on time; flip() returned late (vsync/stim file late)",
    STIM_FILE_ONLY: "PsychoPy timestamp off; vsync and display agree",
    INTERPOLATED: "sync edge reconstructed by a sync patch",
    CONSTANT_LAG: "diode flip not assignable: vsync + median latency",
    UNMEASURED_LATE_VSYNC: "box-N frame between toggles placed from a late vsync (npc_stim frame_source 3)",
    UNSUPPORTED: "display time not explained by the frame's sync edges",
}
COLORS = {
    LATE_RETURN: "tab:orange",
    STIM_FILE_ONLY: "tab:olive",
    INTERPOLATED: "tab:cyan",
    CONSTANT_LAG: "tab:purple",
    UNMEASURED_LATE_VSYNC: "tab:pink",
    UNSUPPORTED: "tab:red",
}
RISK_COLORS = {"none": "#d9f2d9", "review": "#fff2b3", "FAIL at onset/offset": "#f8c8c8"}

__all__ = ["classify_display_frames", "plot_task_display_discrepancies"]


def _running_median(x: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    import pandas as pd

    if len(x) <= window:
        return np.full(len(x), np.nanmedian(x))
    return pd.Series(x).rolling(window, center=True, min_periods=1).median().to_numpy()


def classify_display_frames(
    display_times: npt.ArrayLike,
    vsync_falling: npt.ArrayLike,
    vsync_rising: npt.ArrayLike,
    frame_intervals: npt.ArrayLike | None = None,
    onset_frames: npt.ArrayLike = (),
    offset_frames: npt.ArrayLike = (),
    frame_source: npt.ArrayLike | None = None,
    diode_box_frame_interval: int | None = 1,
    is_photodiode: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(stats, arrays) for the classes in the module docstring. Pure function.

    A measured onset a refresh late is unsupported (fail); a measured onset on time with a late
    falling edge is a late flip() return (fine):

    >>> R = 1 / 60
    >>> v = 100 + np.arange(2000) * R
    >>> rise = v - 0.016
    >>> d = v + 0.028
    >>> d[500] += R
    >>> v2 = v.copy(); v2[900] += R  # flip() for frame 900 returned a refresh late (its frame signal rose on time)
    >>> stats, a = classify_display_frames(d, v2, rise, onset_frames=[100, 500, 900], offset_frames=[130, 530, 930])
    >>> stats["verdict"], a["cls"][500], a["cls"][900]
    ('failed', 'unsupported', 'late flip() return')

    A box-3 frame between toggles (901) with a long pulse, placed from its late vsync: review if
    it's an onset/offset:

    >>> v3 = v.copy(); v3[901] += 2 * R
    >>> stats, a = classify_display_frames(v3 + 0.028, v3, rise, onset_frames=[100], offset_frames=[130], diode_box_frame_interval=3)
    >>> a["cls"][901], stats["verdict"]
    ('unmeasured, late vsync', 'passed')
    >>> stats, a = classify_display_frames(v3 + 0.028, v3, rise, onset_frames=[901], offset_frames=[931], diode_box_frame_interval=3)
    >>> stats["verdict"]
    'review'
    """
    d = np.asarray(display_times, dtype=float)
    v = np.asarray(vsync_falling, dtype=float)
    vr = np.asarray(vsync_rising, dtype=float)
    n = len(d)
    if len(v) != n or len(vr) != n:
        raise ValueError(f"lengths differ: display {n}, vsync {len(v)}, rising {len(vr)}")
    src = np.zeros(n, np.int8) if frame_source is None else np.asarray(frame_source, np.int8)
    box = int(diode_box_frame_interval or 1)
    R = float(np.median(np.diff(v)))
    pulse = v - vr
    pulse_r = pulse / R
    lat = d - v
    lat_local = _running_median(lat, LATENCY_WINDOW)
    r = (lat - lat_local) / R
    measured = src == 0
    unmeasured_ok = (src == 0) | (src == 3)  # 3: npc_stim's own "ambiguous" flag (unmeasured, late vsync)
    if box > 1:
        measured &= np.arange(n) % box == 0

    cls = np.full(n, AGREES, dtype=object)
    if is_photodiode:
        # on screen before its vsync, but not before its frame signal went high
        late_return = (r <= -0.5) & (-r * R <= pulse + RISE_TOLERANCE)
        # flip() may have returned a refresh or more late: an unmeasured frame placed from its
        # falling edge may have been on screen a refresh (or more) earlier
        long_pulse = pulse > LATE_VSYNC_PULSE * R
        unmeasured_late = ~measured & long_pulse & (r > -0.5) & unmeasured_ok
        cls[late_return] = LATE_RETURN
        cls[unmeasured_late] = UNMEASURED_LATE_VSYNC
        cls[(np.abs(r) >= 0.5) & ~late_return] = UNSUPPORTED
        cls[src == 2] = CONSTANT_LAG
        cls[src == 1] = INTERPOLATED
    else:
        cls[:] = AGREES  # display = vsync + constant: nothing to check

    # stim file vs vsync, per interval j-1 -> j (attributed to frame j), where display agrees
    n_stim = None
    stim_only = np.zeros(n, bool)
    if frame_intervals is not None:
        fi = np.asarray(frame_intervals, dtype=float)
        n_stim = len(fi) + 1
        m = min(len(fi), n - 1)
        R_stim = float(np.median(fi))
        dv = np.diff(v)[:m] / R
        ds = fi[:m] / R_stim
        stim_only[1 : m + 1] = np.abs(ds - dv) >= 0.5
        cls[stim_only & (cls == AGREES)] = STIM_FILE_ONLY

    on_f = np.asarray(onset_frames, dtype=int)
    off_f = np.asarray(offset_frames, dtype=int)
    ev = np.concatenate([on_f, off_f])
    ev_kind = np.array(["onset"] * len(on_f) + ["offset"] * len(off_f))
    keep = (ev >= 0) & (ev < n)
    ev, ev_kind = ev[keep], ev_kind[keep]
    is_event = np.zeros(n, bool)
    is_event[ev] = True

    counts = {c: int((cls == c).sum()) for c in (AGREES, *FRAME_CLASSES)}
    ev_counts = {c: int((cls[ev] == c).sum()) for c in (AGREES, *FRAME_CLASSES)}
    drift_ms = float(1e3 * (np.nanmax(lat_local) - np.nanmin(lat_local))) if is_photodiode else 0.0
    n_dropped = int((np.round(np.diff(v) / R) >= 2).sum())

    reasons_fail, reasons_review = [], []
    if n_stim is not None and n_stim != n:
        reasons_fail.append(f"frame count: stim file {n_stim}, display times {n}")
    expected_ms = 1e3 * EXPECTED_LATENCY
    stats_lat_ms = float(1e3 * np.median(lat))
    if is_photodiode and abs(stats_lat_ms - expected_ms) >= 1e3 * R / 2:
        # the local latency absorbs a shift of every frame: check the block median against the
        # expected latency
        reasons_fail.append(
            f"median display - vsync {stats_lat_ms:.1f} ms, expected ~{expected_ms:.1f} ms: every frame shifted?"
        )
    if ev_counts[UNSUPPORTED]:
        reasons_fail.append(f"{ev_counts[UNSUPPORTED]} stim onset/offset frame(s) unsupported")
    for c in (UNMEASURED_LATE_VSYNC, CONSTANT_LAG):
        if ev_counts[c]:
            reasons_review.append(f"{ev_counts[c]} stim onset/offset frame(s): {c}")
    if counts[UNSUPPORTED] - ev_counts[UNSUPPORTED]:
        reasons_review.append(f"{counts[UNSUPPORTED] - ev_counts[UNSUPPORTED]} other frame(s) unsupported")
    if drift_ms >= 1e3 * R / 2:
        reasons_review.append(f"display latency drifts by {drift_ms:.1f} ms within the block")
    verdict = (
        "failed" if reasons_fail else "review" if reasons_review else "passed"
    )

    listed = np.flatnonzero((cls != AGREES) & (cls != STIM_FILE_ONLY) & (cls != LATE_RETURN) | (is_event & (cls != AGREES)))
    order = np.lexsort((listed, ~is_event[listed], [-list(RISK).index(c) if c in RISK else 0 for c in cls[listed]]))
    kind_of = dict(zip(ev.tolist(), ev_kind.tolist()))
    frames = [
        {
            "frame": int(j),
            "class": str(cls[j]),
            "event": kind_of.get(int(j)),
            "display_vs_vsync_refreshes": round(float(r[j]), 2),
            "frame_signal_pulse_ms": round(float(1e3 * pulse[j]), 2),
            "measured": bool(measured[j]),
        }
        for j in listed[order][:MAX_LISTED]
    ]
    stats = {
        "verdict": verdict,
        "reasons": reasons_fail + reasons_review,
        "is_photodiode": is_photodiode,
        "diode_box_frame_interval": box,
        "n_frames_display": n,
        "n_frames_stim_file": n_stim,
        "n_onset_offset_frames": len(ev),
        "n_dropped_refresh_intervals": n_dropped,
        "refresh_ms": 1e3 * R,
        "median_latency_ms": float(1e3 * np.median(lat)),
        "latency_drift_ms": drift_ms,
        "counts": counts,
        "onset_offset_counts": ev_counts,
        "frames": frames,
    }
    arrays = {"cls": cls, "r": r, "pulse_r": pulse_r,
              "frame_intervals": None if frame_intervals is None else np.asarray(frame_intervals, float), "lat_local": lat_local, "is_event": is_event, "measured": measured,
              "display": d, "vsync": v, "pulse": pulse, "R": R}
    return stats, arrays


def zoom_frame(stats: dict[str, Any], a: dict[str, Any]) -> dict[str, Any] | None:
    """The frame shown in the zoom panel: the worst at-risk frame (onset/offset first), else an
    onset/offset frame that isn't 'agrees', else any listed frame, else a late flip() return."""
    worst = next((f for f in stats["frames"] if RISK.get(f["class"]) != "none"), None) or next(
        (f for f in stats["frames"] if f["event"]), None) or next(
        (f for f in stats["frames"]), None)
    if worst is None:
        idx = np.flatnonzero(a["cls"] == LATE_RETURN)
        worst = {"frame": int(idx[0]), "class": LATE_RETURN, "event": None} if len(idx) else None
    return worst


def discrepancy_figure(
    stats: dict[str, Any], a: dict[str, Any], title: str, diode: dict[str, Any] | None = None
) -> plt.Figure:
    """`diode` (optional, for the zoom panel): 'rising'/'falling' TTL photodiode edges (s on
    sync) and/or 'analog_t'/'analog_y' (NI-DAQ analog photodiode around the zoomed frame)."""
    cls, r, is_event = a["cls"], a["r"], a["is_event"]
    R_ms = 1e3 * a["R"]
    t_min = (a["vsync"] - a["vsync"][0]) / 60
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.8, 1.2, 1.6], width_ratios=[1, 1, 1.2, 1])
    ax_tab = fig.add_subplot(gs[0, :])
    ax_t = fig.add_subplot(gs[1, :])
    ax_s = fig.add_subplot(gs[2, 0])
    ax_d = fig.add_subplot(gs[2, 1])
    ax_z = fig.add_subplot(gs[2, 2])
    ax_l = fig.add_subplot(gs[2, 3])

    # 1. summary table: one row per class
    ax_tab.axis("off")
    rows = [[c, MEANING[c], RISK[c], f"{stats['counts'][c]}", f"{stats['onset_offset_counts'][c]}"] for c in FRAME_CLASSES]
    rows.insert(0, [AGREES, "display follows the vsync (incl. ordinary dropped frames)", "none",
                    f"{stats['counts'][AGREES]}", f"{stats['onset_offset_counts'][AGREES]}"])
    tab = ax_tab.table(
        cellText=rows,
        colLabels=["class", "what it is", "alignment risk", "frames", "onset/offset frames"],
        colWidths=[0.15, 0.5, 0.13, 0.1, 0.12], loc="center", cellLoc="left",
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(7)
    tab.scale(1, 1.15)
    for i, row in enumerate(rows, start=1):
        c, risk = row[0], row[2]
        flagged = int(row[3]) > 0 if risk != "none" else False
        for jcol in range(5):
            cell = tab[i, jcol]
            if risk != "none" and flagged:
                cell.set_facecolor(RISK_COLORS[risk])
        tab[i, 0].get_text().set_color(COLORS.get(c, "k"))
        if risk.startswith("FAIL") and int(row[4]):
            for jcol in range(5):
                tab[i, jcol].set_facecolor("#ff9e9e")

    # 2. timeline: one row per class, onset/offset frames as large circles
    for k, c in enumerate(FRAME_CLASSES):
        sel = cls == c
        if sel.any():
            ax_t.plot(t_min[sel], np.full(sel.sum(), k), "|", ms=9, color=COLORS[c], alpha=0.7)
            ev = sel & is_event
            if ev.any():
                ax_t.plot(t_min[ev], np.full(ev.sum(), k), "o", ms=8, mfc=COLORS[c], mec="k", mew=1.2)
    ax_t.set_yticks(range(len(FRAME_CLASSES)), [f"{c} [{RISK[c]}]" for c in FRAME_CLASSES], fontsize=7)
    for tl, c in zip(ax_t.get_yticklabels(), FRAME_CLASSES):
        tl.set_color(COLORS[c])
    ax_t.set_ylim(-0.6, len(FRAME_CLASSES) - 0.4)
    ax_t.set_xlim(0, max(t_min[-1], 1e-3))
    ax_t.set_xlabel("minutes into block")
    ax_t.set_title("where each discrepancy is (ticks: frames; black-edged circles: visual stim onset/offset frames)", fontsize=8)
    ax_t.grid(axis="y", color="0.9")

    # 3. explanation space: display vs vsync (refreshes) vs frame-signal pulse
    pr = a["pulse_r"]
    show = (cls != AGREES) & (cls != STIM_FILE_ONLY)
    rng = np.random.default_rng(0)
    agree_idx = np.flatnonzero(cls == AGREES)
    sample = rng.choice(agree_idx, size=min(2000, len(agree_idx)), replace=False) if len(agree_idx) else agree_idx
    ax_s.plot(pr[sample], r[sample], ".", ms=2, color="0.75", label="agrees (sample)")
    for c in FRAME_CLASSES:
        sel = show & (cls == c)
        if sel.any():
            ax_s.plot(pr[sel], r[sel], ".", ms=5, color=COLORS[c], label=c)
            ev = sel & is_event
            ax_s.plot(pr[ev], r[ev], "o", ms=7, mfc="none", mec="k")
    lim_p = max(3.0, float(np.nanmax(pr[show], initial=0)) + 0.5)
    lim_r = max(2.5, float(np.nanmax(np.abs(r[show]), initial=0)) + 0.5)
    ax_s.axhspan(-0.5, 0.5, color="#d9f2d9", zorder=-2)
    xx = np.linspace(0.5 - RISE_TOLERANCE / a["R"], lim_p, 50)
    ax_s.fill_between(xx, -0.5, -(xx + RISE_TOLERANCE / a["R"]), color="#ffe0b3", zorder=-2)
    ax_s.axvline(LATE_VSYNC_PULSE, color="k", lw=0.5, ls="--")
    ax_s.set_xlim(0, lim_p)
    ax_s.set_ylim(-lim_r, lim_r)
    ax_s.set_xlabel("frame-signal pulse (refreshes)\n(dashed: unmeasured frames beyond it are at risk)")
    ax_s.set_ylabel("display - vsync - local latency (refreshes)")
    ax_s.set_title("green: agrees; orange: late flip() return (before a late vsync,\nnot before the frame signal rose); outside both: unsupported", fontsize=7)
    ax_s.legend(fontsize=6, loc="upper right")

    # 4. latency drift
    lat = 1e3 * (a["display"] - a["vsync"])
    med = float(np.median(lat))
    ax_d.plot(t_min, 1e3 * a["lat_local"] - med, color="k", lw=1)
    ax_d.axhspan(-R_ms / 4, R_ms / 4, color="#d9f2d9", zorder=-2)
    ax_d.set_ylim(min(-R_ms / 2, ax_d.get_ylim()[0]), max(R_ms / 2, ax_d.get_ylim()[1]))
    ax_d.set_xlabel("minutes into block")
    ax_d.set_ylabel(f"local latency - median ({med:.1f} ms)")
    ax_d.set_title(f"display latency drift: {stats['latency_drift_ms']:.1f} ms (review if >= {R_ms / 2:.1f})", fontsize=7)

    # 5. zoom on the worst frame (onset/offset first): the three records around it
    worst = zoom_frame(stats, a)
    if worst is not None:
        _zoom(ax_z, a, worst, diode=diode)
    else:
        ax_z.axis("off")
        ax_z.text(0.5, 0.5, "no discrepancies", ha="center", va="center", transform=ax_z.transAxes)

    # 6. listing
    ax_l.axis("off")
    lines = [
        f"verdict: {stats['verdict'].upper()}",
        *[f"  - {x}" for x in stats["reasons"]],
        f"frames: display {stats['n_frames_display']}, stim file {stats['n_frames_stim_file']}",
        f"diode box: every {stats['diode_box_frame_interval']} frame(s) measured",
        f"dropped-refresh intervals (vsync): {stats['n_dropped_refresh_intervals']}",
        f"onset/offset frames: {stats['n_onset_offset_frames']}",
        "",
        "frames at risk (onset/offset first):",
        "frame      class                  r  pulse ms",
    ]
    risky = [f for f in stats["frames"] if RISK.get(f["class"]) != "none" or f["event"]]
    for f in risky[:16]:
        tag = f"*{f['event'][:3]}" if f["event"] else ""
        lines.append(f"{f['frame']:<7}{tag:<4}{f['class'][:20]:<21}{f['display_vs_vsync_refreshes']:+5.1f} {f['frame_signal_pulse_ms']:5.1f}")
    if len(risky) > 16:
        lines.append(f"... {len(risky) - 16} more (json)")
    if not risky:
        lines.append("  none")
    ax_l.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=6, family="monospace", transform=ax_l.transAxes)

    color = {"failed": "tab:red", "review": "darkorange"}.get(stats["verdict"], "k")
    fig.suptitle(f"{title} | photodiode vs vsync vs stim file: {stats['verdict'].upper()}", fontsize=10, color=color)
    fig.set_layout_engine("tight")
    return fig


def _zoom(
    ax: plt.Axes,
    a: dict[str, Any],
    f: dict[str, Any],
    n: int = 4,
    diode: dict[str, Any] | None = None,
    title: str | None = None,
    small: bool = False,
) -> None:
    """Around frame f["frame"], in ms relative to its vsync falling edge (refresh grid):

    - frame signal: rising -> falling edge of each frame
    - photodiode (if given): TTL line state and the NI-DAQ analog trace (min-max scaled in the
      window)
    - display times
    - stim file: cumsum of frameIntervals, anchored at the vsync of the first frame shown

    Display times and the photodiode are shifted back by the local latency (display - vsync), so
    a frame that agrees with its vsync lines up with the vsync falling edge. (Display times are
    `MONITOR_CENTER_REFRESH_TIME` = 8 ms after the photodiode edge, which sits at the top of the
    screen: the photodiode is shifted by the latency - 8 ms.)"""
    j = f["frame"]
    v, pulse, d = a["vsync"], a["pulse"], a["display"]
    lo, hi = max(j - n, 0), min(j + n + 1, len(v))
    t0 = v[j]
    lat = float(np.median(a["lat_local"][lo:hi]))
    fi = a.get("frame_intervals")
    x0, x1 = 1e3 * (v[lo] - pulse[lo] - t0) - 10, 1e3 * (max(v[hi - 1], d[hi - 1] - lat) - t0) + 10
    for i in range(lo, hi):
        c = COLORS.get(a["cls"][i], "0.5")
        ax.plot([1e3 * (v[i] - pulse[i] - t0)] * 2 + [1e3 * (v[i] - t0)] * 2, [3.0, 3.35, 3.35, 3.0], color="k", lw=0.8)
        ax.plot(1e3 * (d[i] - lat - t0), 1, "|", ms=14, mew=2, color=c if a["cls"][i] != AGREES else "k")
        ax.text(1e3 * (d[i] - lat - t0), 0.72, str(i - j) if i != j else str(j), ha="center", fontsize=6,
                color="tab:red" if i == j else "k")
        if a["measured"][i]:
            ax.plot(1e3 * (d[i] - lat - t0), 1.45, ".", ms=4, color="tab:green")
        if a["is_event"][i]:
            ax.plot(1e3 * (d[i] - lat - t0), 1.25, "v", ms=6, color="k")
        for label in (a.get("event_labels") or {}).get(i, ()):
            # a stim onset/offset in the window: line at its frame's display time
            is_onset = label.endswith("onset")
            ax.axvline(1e3 * (d[i] - lat - t0), color="tab:red" if is_onset else "tab:purple",
                       lw=1, ls="-" if is_onset else "--", zorder=-1)
            ax.text(1e3 * (d[i] - lat - t0), 3.55, label, rotation=0, ha="center", va="top",
                    fontsize=6, color="tab:red" if is_onset else "tab:purple",
                    bbox=dict(fc="w", ec="none", pad=0.5))
    if fi is not None and lo < len(fi):
        st = v[lo] + np.concatenate([[0], np.cumsum(fi[lo : hi - 1])])
        for k, i in enumerate(range(lo, hi)):
            ax.plot(1e3 * (st[k] - t0), 0, "|", ms=14, mew=2, color="tab:olive" if a["cls"][i] == STIM_FILE_ONLY else "0.4")
    diode_shift = lat - MONITOR_CENTER_REFRESH_TIME
    yticks, ylabels = [0, 1, 3.17], ["stim file\n(flip() times)", "display\n- latency", "frame signal\n(vsync)"]
    if diode:
        to_ms = lambda t: 1e3 * (np.asarray(t, float) - diode_shift - t0)  # noqa: E731
        lo_t, hi_t = t0 + x0 / 1e3 + diode_shift, t0 + x1 / 1e3 + diode_shift
        if "rising" in diode and "falling" in diode:
            r_e = np.asarray(diode["rising"], float)
            f_e = np.asarray(diode["falling"], float)
            e = np.concatenate([r_e[(r_e > lo_t) & (r_e < hi_t)], f_e[(f_e > lo_t) & (f_e < hi_t)]])
            up = np.concatenate([np.ones(((r_e > lo_t) & (r_e < hi_t)).sum(), bool), np.zeros(((f_e > lo_t) & (f_e < hi_t)).sum(), bool)])
            o = np.argsort(e)
            e, up = e[o], up[o]
            if len(e):
                state0 = not up[0]
                xs = np.concatenate([[x0], np.repeat(to_ms(e), 2), [x1]])
                ys = np.concatenate([[state0], np.repeat(np.concatenate([[state0], up]), 2)[1:-1], [up[-1]]]).astype(float)
                ax.plot(xs, 1.85 + 0.35 * ys, color="tab:blue", lw=0.8, label="TTL")
        if diode.get("analog_t") is not None:
            ta, ya = np.asarray(diode["analog_t"], float), np.asarray(diode["analog_y"], float)
            sel = (ta > lo_t) & (ta < hi_t)
            if sel.sum() > 1:
                y = ya[sel]
                y = (y - y.min()) / max(np.ptp(y), 1e-9)
                ax.plot(to_ms(ta[sel]), 1.8 + 0.45 * y, color="tab:green", lw=0.7, label="analog")
        yticks.insert(2, 2.05)
        ylabels.insert(2, f"photodiode\n(- {1e3 * diode_shift:.1f} ms)")
        if not small:
            ax.legend(fontsize=6, loc="lower right", ncol=2)
    for k in range(-n - 3, n + 6):
        ax.axvline(k * 1e3 * a["R"], color="0.9", lw=0.5, zorder=-2)
    ax.set_yticks(yticks, ylabels if not small else [y.split("\n")[0] for y in ylabels], fontsize=6 if small else 7)
    ax.set_ylim(-0.6, 3.65)
    ax.set_xlim(x0, x1)
    ax.set_xlabel(f"ms from frame {j}'s vsync falling edge" + ("" if small else " (grid: refreshes)"), fontsize=6 if small else None)
    if small:
        ax.tick_params(labelsize=6)
    ev = f" ({f['event']})" if f.get("event") else ""
    ax.set_title(title or f"frame {j}{ev}: {f['class']}\n(numbers: frames relative to it; triangle: onset/offset; green dot: measured by photodiode)",
                 fontsize=7, color=COLORS.get(f["class"], "k"))


class AnalogDiode:
    """NI-DAQ analog photodiode of a session, read in short windows on the sync clock.

    `channel` is chosen once, as in `npc_sessions.timing` (the NI-DAQ channel that correlates
    with the TTL photodiode line), in `ANALOG_CHANNEL_WINDOW_SEC` around `t_probe`; None if no
    channel stands out (before 2025-01 the photodiode wasn't recorded on the NI-DAQ)."""

    def __init__(self, session: Any, t_probe: float, rising: npt.ArrayLike, falling: npt.ArrayLike) -> None:  # noqa: ANN401
        import npc_ephys
        import npc_session
        from npc_sessions import timing

        self.channel: int | None = None
        if not getattr(session, "is_ephys", False):
            return
        nidaq = next(
            (t for t in session.ephys_timing_data if npc_session.extract_probe_letter(t.device.name) is None),
            None,
        )
        if nidaq is None or not np.isfinite(nidaq.sampling_rate):
            return
        self.nidaq = nidaq
        self.data = npc_ephys.get_pxi_nidaq_data(*session.ephys_recording_dirs, device_name=nidaq.device.name)
        t, x = self._read(t_probe - ANALOG_CHANNEL_WINDOW_SEC / 2, t_probe + ANALOG_CHANNEL_WINDOW_SEC / 2)
        if len(t) < 2:
            return
        self.channel = timing.select_analog_diode_channel(
            timing.analog_diode_channel_correlations(t, x, rising, falling)
        )

    def _index(self, t: float) -> int:
        k = (t - self.nidaq.start_time) * self.nidaq.sampling_rate
        for _ in range(3):  # sample drops: correct with the forward map
            k -= (float(self.nidaq.to_sync_time(k)) - t) * self.nidaq.sampling_rate
        return int(np.clip(round(k), 0, self.data.shape[0]))

    def _read(self, t_start: float, t_stop: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[Any]]:
        k0, k1 = self._index(t_start), self._index(t_stop)
        return np.asarray(self.nidaq.to_sync_time(np.arange(k0, k1)), dtype=float), np.asarray(self.data[k0:k1])

    def read(self, t_start: float, t_stop: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        """(sync times, samples) of the photodiode channel between t_start and t_stop, or None."""
        if self.channel is None:
            return None
        t, x = self._read(t_start, t_stop)
        return (t, x[:, self.channel].astype(float)) if len(t) > 1 else None


def get_task_stim_event_labels(stim_path: Any) -> dict[int, list[str]]:  # noqa: ANN401
    """{frame: ['vis1 onset', ...]}: every trial's stim onset frame (visual and auditory, not
    catch trials) and the first frame after each visual stim (offset), from the stim file."""
    import npc_stim

    h = npc_stim.stim.get_h5_stim_data(stim_path)
    try:
        start = h["trialStimStartFrame"][()].astype(int)
        stim = h["trialStim"].asstr()[()][: len(start)]
        n_vis = h["trialVisStimFrames"][()][: len(start)].astype(int)
    finally:
        h.close()
    labels: dict[int, list[str]] = {}
    for f0, name, nv in zip(start, stim, n_vis):
        if name == "catch":
            continue
        labels.setdefault(int(f0), []).append(f"{name} onset")
        if "vis" in name and nv > 0:
            labels.setdefault(int(f0 + nv), []).append(f"{name} offset")
    return labels


ZOOM_HALF_WIDTH = 4
"""frames either side of the zoomed frame"""
ZOOMS_PER_FIGURE = 20
MAX_ZOOMS = 100


def get_zoom_groups(a: dict[str, Any], half_width: int = ZOOM_HALF_WIDTH) -> list[list[int]]:
    """Discrepancy frames (class != 'agrees') grouped so that each group fits one zoom window
    (all within `half_width` frames after the group's first frame). Ordered: groups with an
    at-risk frame first (worst class first), then groups with an onset/offset frame, then the
    rest, each in frame order."""
    cls = a["cls"]
    idx = np.flatnonzero(cls != AGREES)
    groups: list[list[int]] = []
    k = 0
    while k < len(idx):
        # a run of consecutive frames of one class longer than a window (e.g. interpolated frames
        # in a replayed span): one window, at its start
        m = k
        while m + 1 < len(idx) and idx[m + 1] == idx[m] + 1 and cls[idx[m + 1]] == cls[idx[k]]:
            m += 1
        if idx[m] - idx[k] >= half_width:
            run = idx[k : m + 1].tolist()
            groups.append(run)
            # ... plus a window for each onset/offset frame in the run beyond the first window
            last = run[0]
            for j in run:
                if a["is_event"][j] and j - last > half_width:
                    groups.append([j])
                    last = j
        elif groups and idx[k] - groups[-1][0] <= half_width and len(groups[-1]) <= half_width:
            groups[-1].extend(idx[k : m + 1].tolist())
        else:
            groups.append(idx[k : m + 1].tolist())
        k = m + 1
    order = list(RISK)

    def key(g: list[int]) -> tuple[int, int, int]:
        worst = max(order.index(a["cls"][j]) for j in g)
        risky = RISK[order[worst]] != "none"
        return (0 if risky else 1 if any(a["is_event"][j] for j in g) else 2, -worst if risky else 0, g[0])

    return sorted(groups, key=key)


def discrepancy_zoom_figures(
    a: dict[str, Any],
    title: str,
    diode: dict[str, Any] | None = None,
    analog: AnalogDiode | None = None,
    max_zooms: int = MAX_ZOOMS,
) -> list[plt.Figure]:
    """One zoom panel (as in the summary figure) per group of discrepancy frames
    (`get_zoom_groups`), `ZOOMS_PER_FIGURE` per figure, at most `max_zooms` in all."""
    groups = get_zoom_groups(a)
    n_total = len(groups)
    groups = groups[:max_zooms]
    figs = []
    v, d = a["vsync"], a["display"]
    for p0 in range(0, len(groups), ZOOMS_PER_FIGURE):
        page = groups[p0 : p0 + ZOOMS_PER_FIGURE]
        ncol = 4
        nrow = int(np.ceil(len(page) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(16, 3.1 * nrow + 0.6), squeeze=False)
        for ax in axes.flat[len(page):]:
            ax.axis("off")
        for ax, g in zip(axes.flat, page):
            j = g[0]
            panel_diode = dict(diode or {})
            if analog is not None:
                lo, hi = max(j - ZOOM_HALF_WIDTH - 1, 0), min(j + ZOOM_HALF_WIDTH + 1, len(v) - 1)
                tr = analog.read(v[lo] - 0.03, max(v[hi], d[hi]) + 0.03)
                if tr is not None:
                    panel_diode["analog_t"], panel_diode["analog_y"] = tr
            classes = sorted({str(a["cls"][i]) for i in g}, key=list(RISK).index)
            worst = classes[-1]
            ev = [i for i in g if a["is_event"][i]]
            t_min = (v[j] - v[0]) / 60
            if len(g) > 3:
                frames = f"{g[0]}-{g[-1]} ({len(g)} frames{', first ' + str(ZOOM_HALF_WIDTH * 2 + 1) + ' shown' if g[-1] - g[0] > ZOOM_HALF_WIDTH else ''})"
            else:
                frames = ", ".join(f"{i}" + ("*" if a["is_event"][i] else "") for i in g)
            _zoom(
                ax, a, {"frame": j, "class": worst, "event": None}, n=ZOOM_HALF_WIDTH,
                diode=panel_diode or None, small=True,
                title=f"frame {frames} ({t_min:.1f} min){' [onset/offset*]' if ev else ''}\n{' + '.join(classes)} [{RISK[worst]}]",
            )
        more = f" | showing {min(n_total, max_zooms)} of {n_total} windows" if n_total > max_zooms else ""
        fig.suptitle(
            f"{title} | discrepancy frames {p0 + 1}-{p0 + len(page)} of {min(n_total, max_zooms)} windows{more}\n"
            "rows: frame signal (rising -> falling edge) | photodiode (blue TTL, green analog; shifted by latency - 8 ms) | "
            "display - latency (tick colour = class; green dot: measured; triangle: onset/offset frame) | stim file flip() times. "
            "Red line: stim onset; purple dashed: visual stim offset",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
        figs.append(fig)
    return figs


def plot_task_display_discrepancies(
    session: Any,  # npc_sessions.DynamicRoutingSession  # noqa: ANN401
) -> tuple[plt.Figure | dict, ...] | None:
    """Task block(s): every frame whose photodiode display time disagrees with its vsync or the
    stim file, the known cause, and whether it puts a visual stim onset/offset at risk. See the
    module docstring for the classes and the verdict."""
    import npc_stim

    from npc_sessions_cache.plots.display_qc import get_display_block
    from npc_sessions_cache.plots.stim_frame_timing import get_task_vis_stim_frames

    if not (session.is_sync and session.is_task):
        return None
    stems = [p.stem for p in session.stim_paths if p.stem.startswith(session.task_stim_name)]
    if not stems:
        return None
    out: list[plt.Figure | dict] = []
    stats_all: dict[str, Any] = {}
    for stem in stems:
        block = get_display_block(session, stem)
        if isinstance(block, Exception) or block.display_times is None:
            raise ValueError(f"{session.id} {stem}: no display times: {block!r}")
        stim_path = next(p for p in session.stim_paths if p.stem == stem)
        h = npc_stim.get_h5_stim_data(stim_path)
        try:
            fi = np.asarray(h["frameIntervals"][:], dtype=float)
        finally:
            with contextlib.suppress(Exception):
                h.close()
        onsets, offsets = get_task_vis_stim_frames(stim_path)
        rising = npc_stim.display_times.get_vsync_rising_edges(session.sync_data, block.vsync_times)
        stats, a = classify_display_frames(
            block.display_times, block.vsync_times, rising, fi, onsets, offsets,
            frame_source=block.frame_source,
            diode_box_frame_interval=block.diode_box_frame_interval,
            is_photodiode=block.source == "photodiode",
        )
        if block.source != "photodiode" and stats["verdict"] != "failed":
            stats["verdict"] = "not_applicable"
        a["event_labels"] = get_task_stim_event_labels(stim_path)
        diode: dict[str, Any] = {
            "rising": session.sync_data.get_rising_edges("stim_photodiode", units="seconds"),
            "falling": session.sync_data.get_falling_edges("stim_photodiode", units="seconds"),
        }
        zf = zoom_frame(stats, a)
        analog = None
        if zf is not None:
            try:
                analog = AnalogDiode(session, float(block.vsync_times[zf["frame"]]), diode["rising"], diode["falling"])
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"{session.id}: analog photodiode not read: {exc!r}")
            stats["zoom_frame"] = zf["frame"]
            stats["analog_photodiode"] = analog is not None and analog.channel is not None
        summary_diode = dict(diode)
        if zf is not None and analog is not None:
            j = zf["frame"]
            tr = analog.read(block.vsync_times[max(j - 6, 0)], block.vsync_times[min(j + 6, len(block.vsync_times) - 1)] + 0.05)
            if tr is not None:
                summary_diode["analog_t"], summary_diode["analog_y"] = tr
        title = f"{session.id} {stem} (display times: {block.source})"
        out.append(discrepancy_figure(stats, a, title, diode=summary_diode))
        if block.source == "photodiode":
            out.extend(discrepancy_zoom_figures(a, title, diode=diode, analog=analog))
        stats["n_zoom_windows"] = len(get_zoom_groups(a)) if block.source == "photodiode" else 0
        stats_all[stem] = {"display_time_source": block.source} | stats
    out.append({"session_id": str(session.id), "blocks": stats_all})
    return tuple(out)


def _test_shifted_block() -> None:
    """
    >>> v = 100 + np.arange(2000) / 60
    >>> stats, _ = classify_display_frames(v + 0.02755 + 1 / 60, v, v - 0.016)
    >>> stats["verdict"], stats["reasons"][0][:30]
    ('failed', 'median display - vsync 44.2 ms')
    """
