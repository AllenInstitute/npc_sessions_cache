from npc_sessions_cache.plots.sync import (
    plot_vsync_interval_dist,
    plot_vsync_intervals,
    plot_frametime_intervals,
    plot_diode_flip_intervals,
    plot_sync_timing_report,
)
from npc_sessions_cache.plots.timing import (
    plot_long_vsync_occurrences,
)
from npc_sessions_cache.plots.sync_patch import plot_trial_onset_frame_consistency
from npc_sessions_cache.plots.display_qc import (
    plot_constant_lag_display_times,
    plot_quartile_visual_latency,
)
from npc_sessions_cache.plots.probe_latency import plot_task_probe_latency_over_time
from npc_sessions_cache.plots.display_discrepancies import plot_task_display_discrepancies
from npc_sessions_cache.plots.stim_frame_timing import plot_task_stim_frame_timing

instructions = {
    plot_vsync_interval_dist: """
    - for the Gaussian distribution with mean on 16.7ms, all points should be within Xms of the mean
    """,
    plot_vsync_intervals: "",
    plot_frametime_intervals: "",
    plot_diode_flip_intervals: "",
    plot_sync_timing_report: """
    - sessions with replayed sync intervals: every stim block should be clean or patched, not rejected
    - interpolated frames (red crosses in the frametime plot) should be a small fraction of frames
    """,
    plot_long_vsync_occurrences: "",
    plot_trial_onset_frame_consistency: """
    - red points (trials with an onset in an invalid interval) should be inside the grey band (median +- half a frame)
    - a red point near a dotted line (+-1 frame) is a 1-frame offset: fail
    """,
    plot_quartile_visual_latency: """
    - sorted sessions with a task or RFMapping block: one figure per block, stats in the json
    - the visual half-max latency should be the same in every quarter of the block (range <= 8 ms); the 4 PSTHs should overlap
    - a step of ~17 or ~33 ms in latency or in the per-stim shifts, with a stable auditory latency, is a late display: fail
    - json `review` is True if the visual range is > 8 ms, or > 10% of task stims are shifted by > 8 ms while the auditory latency is stable
    - blocks with few responsive units (< 10) have noisy per-stim shifts: go by the quarterly latencies
    - green/grey dashed lines (right axis): evoked and baseline rate of the visual units per quarter, relative to Q1. A timing error shifts the latency without changing the rates; a change of state (arousal, running, engagement) changes the rates, and the half-max latency with them (weaker responses peak later). In a photodiode block that passes the long-frame alignment, a latency change of < 1 frame that goes with a rate change and a stable auditory latency is not a timing error
    """,
    plot_task_probe_latency_over_time: """
    - sorted sessions with a task block: response onset shift per bin of ~30 stims, per probe (rows) and modality (blue vis, orange aud), plus the common shift over probes ('all probes', median) and each probe's evoked rate (bottom)
    - every probe should be flat within the dotted lines (+-8.3 ms, half a refresh); dashed lines (vs the common shift) are what's flagged
    - step on ONE probe in BOTH modalities (from one bin on, persisting): that probe's ephys timing, e.g. an undetected sample drop - check purple dotted lines (detected drops on that probe) and the barcode residual plot: fail the probe if confirmed
    - step on ALL probes, visual only (row 'all probes'), ~17 or ~33 ms: late display times - compare with quartile_visual_latency
    - step on all probes in both modalities: sync/session timing - check replayed sync spans (red bands)
    - gradual drift on all probes that goes with a change in evoked rate (bottom), often at context-block boundaries (dash-dot): the animal's state, not timing
    - json `review` is True for any step >= 8 ms persisting over >= 2 bins (on a probe vs the common shift, or in the common shift); `events` gives an interpretation of each; review, not fail
    - probes with < 5 responsive units are 'untestable' (short rows); with only 2 probes tested, a step on one shows on both
    """,
    plot_task_display_discrepancies: """
    - one figure per task block: every frame where the photodiode display time disagrees with its vsync or the stim file, the known cause, and the alignment risk (table at the top; json `verdict`, `reasons`)
    - FAIL: a red-highlighted 'unsupported' row with onset/offset frames > 0 (a stim_start_time/stim_stop_time a refresh or more off with nothing on sync to explain it), frame counts differ, or median display - vsync more than half a refresh from ~27.6 ms (every frame shifted)
    - REVIEW (yellow rows): 'unmeasured, late vsync' or 'vsync + latency' onset/offset frames; 'unsupported' frames that aren't onsets/offsets; display latency drift >= half a refresh (middle bottom panel)
    - not a problem: 'late flip() return' (orange: frame on screen on time, flip() returned late - the +1 pairs and most unpaired ticks of the old long-frame plot), 'stim file only' (PsychoPy timestamp off), ordinary dropped frames ('agrees')
    - after each summary figure: zoom panels for every discrepancy (consecutive frames of one class, e.g. interpolated frames in a replayed span, share one window, plus one per onset/offset inside it), at-risk windows first; red line = a stim onset in the window, purple dashed = a visual stim offset
    - bottom right zoom: the worst frame (or an onset/offset late return) with its frame signal, display time and stim-file time; a display tick before its vsync falling edge but after the rising edge is a late flip() return
    """,
    plot_task_stim_frame_timing: """
    - every visual stim onset and offset frame of the task: is its display time supported by that frame's own sync edges?
    - FAIL (json verdict 'failed'): any red 'unsupported' onset/offset frame = a stim_start_time/stim_stop_time a refresh or more off with nothing on sync to explain it
    - orange 'late falling edge' frames are fine: the script stalled after the flip, so the vsync falling edge is late (long frame-signal pulse) but the frame was displayed on time; they sit left of the grey band, above the dashed line, near the dotted diagonal
    - purple 'vsync + latency' frames were given vsync + median latency by npc_stim (frame_source 2): review, not a fail
    - review: an onset/offset frame inside a run of >= 2 off frames (grey dots in the top panel next to a coloured one)
    - top panel: grey dots (off frames that aren't stim events) are mostly late falling edges; a horizontal band of dots near +-17 ms would be a stretch of frames a refresh off (npc_stim rejects blocks with such a stretch longer than ~150 frames)
    """,
    plot_constant_lag_display_times: """
    - only sessions with a task or RFMapping block on vsync + constant lag (photodiode not usable)
    - photodiode latency on 60-s chunks (blue) should be within ~2 ms of the constant lag (red) wherever the diode can be read
    - red bands (fewer diode flips than vsyncs) in 3 or more consecutive minutes: the display skipped frames, expect the block to be invalid
    - rising and falling edges drifting apart is a weak diode signal, not a display delay
    - long-frame figure: no unmatched frames (red circles)
    - last figure per block: the validity record (every check, verdict, reason)
    """,
}
