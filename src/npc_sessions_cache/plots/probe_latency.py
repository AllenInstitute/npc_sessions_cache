"""Response latency of each probe's units, per modality, over the task block.

An end-to-end timing check, stim time -> spike time, per probe. Each probe is its own Open
Ephys device: an undetected drop of ephys samples shifts the spikes of that probe only, from
the drop on, and shifts its visual and auditory responses together.
`plot_quartile_visual_latency` (display_qc) pools units over probes, so a shift on one probe
is diluted there, and it reads a stable auditory latency as "no display problem".

Per probe (and for the common shift over probes), per modality: the task's visual and auditory stims
(no opto) are split, in time order, into bins of ~`STIMS_PER_BIN`, and the onset shift of each
bin's response is estimated by maximum likelihood against a template made from the other
bins' stims, as `npc_sessions.qc.estimate_stim_shifts` does per stim. The templates are
remade with each bin aligned by its estimate (`N_ALIGN_ITERATIONS`), so a step doesn't blur
them; shifts are then relative to the first quarter of bins (`REFERENCE_FRACTION`). Units: `npc_sessions.qc.UNIT_QUERY`,
responsive to the modality's stims as for `npc_sessions.qc.quartile_latency_check`.

Steps are flagged on each probe relative to the common shift over probes (median; so a
shift common to all probes doesn't flag every probe), and in the common shift itself.

Reading it:

- a step on one probe, in both modalities: that probe's ephys timing (e.g. an undetected
  sample drop)
- a step on all probes, visual only: display times
- a step on all probes, both modalities: sync / session timing
- a gradual drift on all probes, with a change in evoked rate: the animal's state, not timing
"""

from __future__ import annotations

import dataclasses
import logging
import textwrap
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import npc_session
import npc_sessions
import numpy as np
import numpy.typing as npt

from npc_sessions_cache.plots import display_qc

logger = logging.getLogger(__name__)

FRAME_MS = 1e3 / 60
STIMS_PER_BIN = 30
"""Stims of one modality per bin (bins are made with equal numbers of stims)"""
MIN_BINS = 4
N_ALIGN_ITERATIONS = 2
"""Times the templates are remade with every bin aligned by its shift estimate"""
REFERENCE_FRACTION = 0.25
"""Shifts are relative to the mean shift of the first quarter of bins (as the quartile
check's Q1)"""
MIN_UNITS = 5
"""Responsive units needed on a probe for a modality to be tested"""
STEP_THRESHOLD_MS = 8.0
"""A step >= this (half a 60 Hz refresh) persisting over `STEP_MIN_BINS` bins is flagged"""
STEP_MIN_BINS = 2
STEP_BASELINE_BINS = 3
"""The level before a step: median of up to this many bins"""
RATE_CHANGE_RATIO = 1.5
"""A step with the evoked rate changing by this factor (either way) is noted as possibly
the animal's state"""
EVENT_TOLERANCE_S = 300.0
"""Steps on different probes / modalities within this time of each other are one event"""
N_BOOTSTRAP = 200
BOOTSTRAP_SEED = 0
MAX_DROP_LINES = 20
"""More detected drops than this in the block are drawn as a rug"""
MAX_DROPS_IN_STATS = 50
MODALITY_COLORS = {"vis": "tab:blue", "aud": "tab:orange"}
MODALITIES = ("vis", "aud")
INTERPRETATION_KEY = (
    "step on one probe, both modalities: ephys timing on that probe (e.g. undetected sample drop) | "
    "step on all probes, visual only: display times | "
    "all probes, both modalities: sync/session timing | "
    "gradual drift on all probes with a rate change (bottom): state, not timing"
)


# step flagging ---------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class Step:
    bin: int
    """First bin after the step"""
    size_ms: float
    """Signed: the smaller deviation of the `STEP_MIN_BINS` bins after the step from the
    level before it"""


def persistent_steps(
    shift_ms: Sequence[float],
    ci_low_ms: Sequence[float] | None = None,
    ci_high_ms: Sequence[float] | None = None,
    threshold_ms: float = STEP_THRESHOLD_MS,
    min_bins: int = STEP_MIN_BINS,
    baseline_bins: int = STEP_BASELINE_BINS,
) -> tuple[list[Step], Step | None]:
    """Steps in a series of per-bin shifts, and the largest persistent step (flagged or
    not; None if the series is too short).

    At each bin k, the level before is the median of up to `baseline_bins` bins before k;
    the step is the smaller deviation of bins k, ..., k + min_bins - 1 from it, if all
    deviate the same way (else 0). Flagged if >= `threshold_ms` and (with CIs) the level
    before is outside the CI of each of those bins; of consecutive flagged bins (one step
    seen from both sides) the largest is kept. nan bins are skipped.

    A 1-frame step persisting to the end is flagged once; a single outlier bin and a slow
    drift are not:

    >>> steps, largest = persistent_steps([0, 1, -1, 0, 17, 16, 18])
    >>> [(s.bin, s.size_ms) for s in steps]
    [(4, 16.0)]
    >>> persistent_steps([0, 0, 20, 0, 0, 0])[0]
    []
    >>> steps, largest = persistent_steps([0, 2, 4, 6, 8, 10, 12])
    >>> steps, largest.size_ms
    ([], 4.0)

    A shift over 2 bins that goes away again is a step each way:

    >>> [(s.bin, s.size_ms) for s in persistent_steps([0, 0, -9, -10, 0, 0])[0]]
    [(2, -9.0), (4, 9.0)]

    Not flagged if the bins after the step are too noisy to exclude the level before:

    >>> shifts = [0, 0, 0, 12, 12, 0]
    >>> persistent_steps(shifts, [-2, -2, -2, 2, 5, -2], [2, 2, 2, 20, 20, 2])[0]
    [Step(bin=3, size_ms=12.0)]
    >>> persistent_steps(shifts, [-2, -2, -2, -3, 5, -2], [2, 2, 2, 20, 20, 2])[0]
    []
    >>> persistent_steps([0, 1])
    ([], None)
    """
    s = np.asarray(shift_ms, dtype=float)
    idx = np.flatnonzero(np.isfinite(s))
    s = s[idx]
    lo = None if ci_low_ms is None else np.asarray(ci_low_ms, dtype=float)[idx]
    hi = None if ci_high_ms is None else np.asarray(ci_high_ms, dtype=float)[idx]
    candidates: list[Step] = []
    largest: Step | None = None
    for k in range(1, len(s) - min_bins + 1):
        before = float(np.median(s[max(0, k - baseline_bins) : k]))
        after = slice(k, k + min_bins)
        dev = s[after] - before
        if np.all(dev > 0) or np.all(dev < 0):
            size = float(np.sign(dev[0]) * np.min(np.abs(dev)))
        else:
            size = 0.0
        step = Step(bin=int(idx[k]), size_ms=size)
        if largest is None or abs(size) > abs(largest.size_ms):
            largest = step
        significant = True
        if lo is not None and hi is not None:
            # nan CI (not computed): not evidence against the step
            significant = bool(np.all(~((lo[after] <= before) & (hi[after] >= before))))
        if abs(size) >= threshold_ms and significant:
            candidates.append(step)
    steps: list[Step] = []
    for step in candidates:
        prev = steps[-1] if steps else None
        if (
            prev is not None
            and np.sign(prev.size_ms) == np.sign(step.size_ms)
            and np.searchsorted(idx, step.bin) - np.searchsorted(idx, prev.bin) == 1
        ):
            if abs(step.size_ms) > abs(prev.size_ms):
                steps[-1] = step
            continue
        steps.append(step)
    return steps, largest


# shift estimate --------------------------------------------------------------------- #


def _shift_geometry() -> (
    tuple[npt.NDArray[np.float64], npt.NDArray[np.intp], npt.NDArray[np.intp]]
):
    """Bin edges around each onset, the bins in `npc_sessions.qc.SHIFT_WINDOW`, and for
    each candidate shift in `npc_sessions.qc.SHIFTS` the template bins that λ(t - s)
    takes on the window (as `npc_sessions.qc.estimate_stim_shifts`)"""
    qc = display_qc._qc()
    dt = 0.001
    pad = qc.SHIFTS.max() + 0.01
    edges = np.arange(qc.SHIFT_WINDOW[0] - pad, qc.SHIFT_WINDOW[1] + pad + dt, dt)
    centers = edges[:-1] + dt / 2
    window_bins = np.flatnonzero(
        (centers >= qc.SHIFT_WINDOW[0]) & (centers < qc.SHIFT_WINDOW[1])
    )
    shifted_bins = window_bins[None, :] - np.round(qc.SHIFTS / dt).astype(int)[:, None]
    return edges, window_bins, shifted_bins


def bin_log_likelihoods(
    spike_times_per_unit: Sequence[npt.NDArray[np.floating]],
    onsets: npt.NDArray[np.float64],
    bins: Sequence[npt.NDArray[np.intp]],
    bin_shifts_s: npt.ArrayLike | None = None,
) -> list[npt.NDArray[np.float64]]:
    """Per bin of stims: stims x `npc_sessions.qc.SHIFTS` Poisson log-likelihood of each
    stim's spikes (all units) under each unit's template rate shifted by each candidate
    shift (1-ms bins, 5-ms boxcar, 0.5 Hz floor, as `npc_sessions.qc.estimate_stim_shifts`).

    A bin's template is the mean over the stims of all the other bins, each aligned by its
    bin's current shift estimate (`bin_shifts_s`; 0 if None), so a step in latency
    doesn't blur the template and the bin isn't compared with itself."""
    dt = 0.001
    edges, window_bins, shifted_bins = _shift_geometry()
    offsets = np.zeros(len(onsets))
    if bin_shifts_s is not None:
        for b, shift in zip(bins, np.asarray(bin_shifts_s, dtype=float), strict=True):
            offsets[b] = shift if np.isfinite(shift) else 0.0
    qc = display_qc._qc()
    lls = [np.zeros((len(b), len(shifted_bins))) for b in bins]
    for st in spike_times_per_unit:
        st = np.asarray(st, dtype=float)
        counts = qc._binned_counts(st, onsets, edges)
        aligned = (
            qc._binned_counts(st, onsets + offsets, edges) if offsets.any() else counts
        ).astype(float)
        total = aligned.sum(axis=0)
        for b, ll in zip(bins, lls, strict=True):
            rate = (total - aligned[b].sum(axis=0)) / (len(onsets) - len(b)) / dt
            rate = np.convolve(rate, np.ones(5) / 5, mode="same") + 0.5  # floor: 0.5 Hz
            ll += (
                counts[b][:, window_bins].astype(float) @ np.log(rate)[shifted_bins].T
                - rate[shifted_bins].sum(axis=1) * dt
            )
    return lls


def _argmax_shift_ms(ll: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Shift (ms) at the maximum of each row of summed log-likelihoods, refined by a
    parabola through the maximum and its neighbours"""
    qc = display_qc._qc()
    ll = np.atleast_2d(ll)
    i = np.argmax(ll, axis=1)
    j = np.clip(i, 1, ll.shape[1] - 2)
    rows = np.arange(ll.shape[0])
    y0, y1, y2 = ll[rows, j - 1], ll[rows, j], ll[rows, j + 1]
    denom = y0 - 2 * y1 + y2
    with np.errstate(invalid="ignore", divide="ignore"):
        offset = np.where((i == j) & (denom < 0), 0.5 * (y0 - y2) / denom, 0.0)
    step_ms = 1e3 * float(qc.SHIFTS[1] - qc.SHIFTS[0])
    return 1e3 * qc.SHIFTS[i] + np.clip(offset, -0.5, 0.5) * step_ms


@dataclasses.dataclass
class BinShifts:
    """Per-bin onset shifts of one probe's (or all probes') response to one modality."""

    probe: str
    modality: str
    n_units: int
    n_units_tested: int
    n_stims: int
    verdict: str
    """'stable', 'step' (a flagged step) or 'untestable'"""
    reason: str = ""
    bin_start: npt.NDArray[np.float64] = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    """Sync time of each bin's first and last stim (s)"""
    bin_stop: npt.NDArray[np.float64] = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    bin_center: npt.NDArray[np.float64] = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    shift_ms: npt.NDArray[np.float64] = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    """Relative to the mean of the first `REFERENCE_FRACTION` of bins; positive: later"""
    ci_low_ms: npt.NDArray[np.float64] = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    ci_high_ms: npt.NDArray[np.float64] = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    evoked_rel: npt.NDArray[np.float64] = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    """Mean evoked rate (response - baseline window) of the units in each bin / in the
    first `REFERENCE_FRACTION` of bins"""
    relative_ms: npt.NDArray[np.float64] | None = None
    """`shift_ms` minus the common shift of the tested probes (`set_relative_shifts`; None
    if no other probe is tested, and for the common shift itself): a shift common to all
    probes (display, sync, state) cancels"""
    steps: list[Step] = dataclasses.field(default_factory=list)
    """Flagged steps (`persistent_steps`) in `relative_ms` if there is one, else in
    `shift_ms`"""
    largest_step: Step | None = None
    """Largest persistent step in the same series as `steps`"""
    largest_raw_step: Step | None = None
    """Largest persistent step in `shift_ms`"""

    @property
    def is_tested(self) -> bool:
        return self.verdict != "untestable"

    @property
    def step_reference(self) -> str:
        return "start of block" if self.relative_ms is None else "probes"

    def step_time(self, step: Step) -> float:
        """Midway between the last stim before the step and the first after it (s)"""
        return float((self.bin_stop[step.bin - 1] + self.bin_start[step.bin]) / 2)

    def rate_ratio(self, step: Step) -> float:
        """Evoked rate in the `STEP_MIN_BINS` bins after the step / in up to
        `STEP_BASELINE_BINS` bins before it (medians)"""
        before = self.evoked_rel[max(0, step.bin - STEP_BASELINE_BINS) : step.bin]
        after = self.evoked_rel[step.bin : step.bin + STEP_MIN_BINS]
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(np.nanmedian(after) / np.nanmedian(before))

    def to_dict(self, t0: float) -> dict[str, Any]:
        def ms(x: npt.ArrayLike) -> list[float | None]:
            return [
                None if not np.isfinite(v) else round(float(v), 2)
                for v in np.asarray(x)
            ]

        def minutes(x: npt.ArrayLike) -> list[float | None]:
            return ms((np.asarray(x, dtype=float) - t0) / 60)

        d: dict[str, Any] = {
            "verdict": self.verdict,
            "reason": self.reason,
            "n_units": self.n_units,
            "n_units_tested": self.n_units_tested,
            "n_stims": self.n_stims,
        }
        if not self.is_tested:
            return d
        d.update(
            bin_center_min=minutes(self.bin_center),
            shift_ms=ms(self.shift_ms),
            ci_low_ms=ms(self.ci_low_ms),
            ci_high_ms=ms(self.ci_high_ms),
            evoked_rel=ms(self.evoked_rel),
            relative_ms=None if self.relative_ms is None else ms(self.relative_ms),
            step_reference=self.step_reference,
            max_step_ms=(
                None
                if self.largest_step is None
                else round(self.largest_step.size_ms, 2)
            ),
            max_raw_step_ms=(
                None
                if self.largest_raw_step is None
                else round(self.largest_raw_step.size_ms, 2)
            ),
            max_step_time_min=(
                None
                if self.largest_step is None
                else round((self.step_time(self.largest_step) - t0) / 60, 2)
            ),
            steps=[
                {
                    "time_min": round((self.step_time(s) - t0) / 60, 2),
                    "size_ms": round(s.size_ms, 2),
                    "evoked_rate_ratio": round(self.rate_ratio(s), 2),
                }
                for s in self.steps
            ],
        )
        return d


def _bins(n_stims: int) -> list[npt.NDArray[np.intp]]:
    n_bins = max(1, int(round(n_stims / STIMS_PER_BIN)))
    return np.array_split(np.arange(n_stims), n_bins)


def _finish(result: BinShifts) -> BinShifts:
    """Flag steps in `relative_ms` if set, else in `shift_ms`"""
    result.largest_raw_step = persistent_steps(result.shift_ms)[1]
    offset = 0.0 if result.relative_ms is None else result.relative_ms - result.shift_ms
    result.steps, result.largest_step = persistent_steps(
        result.shift_ms + offset, result.ci_low_ms + offset, result.ci_high_ms + offset
    )
    result.verdict = "step" if result.steps else "stable"
    return result


def set_relative_shifts(per_probe: Sequence[BinShifts]) -> None:
    """Each tested probe's shifts relative to the common shift of the tested probes (same
    modality, so the same bins), and its steps flagged in those: the median over the
    tested probes (3 or more: one probe's step doesn't move it), or the other probe (2).
    With one tested probe, its steps stay relative to the start of the block."""
    tested = [r for r in per_probe if r.is_tested]
    if len(tested) < 2:
        return
    shifts = np.array([r.shift_ms for r in tested])
    for i, r in enumerate(tested):
        common = shifts[1 - i] if len(tested) == 2 else np.median(shifts, axis=0)
        r.relative_ms = r.shift_ms - common
        _finish(r)


def get_bin_shifts(
    spike_times: dict[str, npt.NDArray[np.float64]],
    onsets: npt.NDArray[np.float64],
    modality: str,
    probe: str,
    seed: Sequence[int] = (BOOTSTRAP_SEED,),
) -> BinShifts:
    """Per-bin maximum-likelihood onset shift of the response to `onsets` (sorted) of the
    units in `spike_times` responsive to them, with 95% bootstrap CIs (the bin's stims
    resampled)."""
    qc = display_qc._qc()
    bins = _bins(len(onsets))
    units = (
        qc._responsive_units(
            spike_times, onsets, modality, None, qc.MIN_RATE_INCREASE_HZ, qc.MIN_SCORE
        )
        if len(bins) >= MIN_BINS
        else []
    )
    result = BinShifts(
        probe=probe,
        modality=modality,
        n_units=len(units),
        n_units_tested=len(spike_times),
        n_stims=len(onsets),
        verdict="untestable",
    )
    if len(bins) < MIN_BINS:
        result.reason = f"{len(onsets)} stims (< {MIN_BINS} bins of {STIMS_PER_BIN})"
        return result
    if len(units) < MIN_UNITS:
        result.reason = (
            f"{len(units)} responsive units (< {MIN_UNITS}) of {len(spike_times)}"
        )
        return result
    unit_spikes = [u.spike_times for u in units]
    bin_shifts_s = None
    for _ in range(1 + N_ALIGN_ITERATIONS):
        lls = bin_log_likelihoods(unit_spikes, onsets, bins, bin_shifts_s)
        shift = np.array([_argmax_shift_ms(ll.sum(axis=0))[0] for ll in lls])
        bin_shifts_s = (shift - shift.mean()) / 1e3
    n_ref = max(1, int(round(REFERENCE_FRACTION * len(bins))))
    ref_ms = float(shift[:n_ref].mean())
    rng = np.random.default_rng([*seed])
    lo, hi = [], []
    for b, ll in zip(bins, lls, strict=True):
        weights = np.zeros((N_BOOTSTRAP, len(b)))
        draws = rng.integers(0, len(b), size=(N_BOOTSTRAP, len(b)))
        np.add.at(weights, (np.arange(N_BOOTSTRAP)[:, None], draws), 1)
        boot = _argmax_shift_ms(weights @ ll) - ref_ms
        lo.append(float(np.percentile(boot, 2.5)))
        hi.append(float(np.percentile(boot, 97.5)))
    # evoked rate per bin, relative to the first bins, in the response window moved by the
    # bin's shift (else a timing step changes the rate)
    window = qc.RESPONSE_WINDOW[modality]
    evoked = np.zeros(len(onsets))
    for b, shift_ms in zip(bins, shift - ref_ms, strict=True):
        lo_s, hi_s = window[0] + shift_ms / 1e3, window[1] + shift_ms / 1e3
        is_resp = (qc._CENTERS >= lo_s) & (qc._CENTERS < hi_s)
        evoked[b] = np.mean(
            [
                u.counts[b][:, is_resp].sum(axis=1) / (hi_s - lo_s)
                - u.counts[b][:, qc._IS_BASELINE].sum(axis=1)
                / (qc.BASELINE_WINDOW[1] - qc.BASELINE_WINDOW[0])
                for u in units
            ],
            axis=0,
        )
    ref = evoked[np.concatenate(bins[:n_ref])].mean()
    result.bin_start = onsets[[b[0] for b in bins]]
    result.bin_stop = onsets[[b[-1] for b in bins]]
    result.bin_center = np.array([np.median(onsets[b]) for b in bins])
    result.shift_ms = shift - ref_ms
    result.ci_low_ms = np.array(lo)
    result.ci_high_ms = np.array(hi)
    result.evoked_rel = np.array([evoked[b].mean() / ref for b in bins])
    return _finish(result)


def common_shift_over_probes(
    per_probe: Sequence[BinShifts], modality: str
) -> BinShifts:
    """The tested probes' common per-bin shift (bins are the same for every probe: they are
    made from the modality's stims): the median over probes, so one probe's step doesn't
    move it (2 probes: the mean); CI: +-1.96 x SEM over probes"""
    tested = [r for r in per_probe if r.is_tested]
    result = BinShifts(
        probe="all probes",
        modality=modality,
        n_units=sum(r.n_units for r in tested),
        n_units_tested=sum(r.n_units_tested for r in per_probe),
        n_stims=per_probe[0].n_stims if per_probe else 0,
        verdict="untestable",
    )
    if len(tested) < 2:
        result.reason = f"{len(tested)} tested probe(s)"
        return result
    shifts = np.array([r.shift_ms for r in tested])
    common = np.median(shifts, axis=0)
    sem = shifts.std(axis=0, ddof=1) / np.sqrt(len(tested))
    first = tested[0]
    result.bin_start, result.bin_stop, result.bin_center = (
        first.bin_start,
        first.bin_stop,
        first.bin_center,
    )
    result.shift_ms = common
    result.ci_low_ms = common - 1.96 * sem
    result.ci_high_ms = common + 1.96 * sem
    result.evoked_rel = np.median([r.evoked_rel for r in tested], axis=0)
    return _finish(result)


# session ---------------------------------------------------------------------------- #


def _probe_of_unit(unit_id: str) -> str:
    """'probeA' from a global unit id ('<session>_A-12' or '<session>_A-0-12')"""
    return f"probe{unit_id.rsplit('_', 1)[-1].split('-')[0]}"


def get_spike_times_by_probe(
    session: npc_sessions.DynamicRoutingSession,
) -> dict[str, dict[str, npt.NDArray[np.float64]]]:
    """{probe: {unit_id: spike times}} for units passing `npc_sessions.qc.UNIT_QUERY`"""
    display_qc._load_units_once(session)
    by_probe: dict[str, dict[str, npt.NDArray[np.float64]]] = {}
    for unit_id, st in display_qc._qc().get_unit_spike_times(session).items():
        by_probe.setdefault(_probe_of_unit(unit_id), {})[unit_id] = st
    return dict(sorted(by_probe.items()))


def get_task_onsets(
    session: npc_sessions.DynamicRoutingSession, stem: str
) -> tuple[dict[str, npt.NDArray[np.float64]], float, float]:
    """Sorted onsets of the task's visual and auditory stims without opto (as
    `display_qc.get_quartile_latency`: from the stim file and the block's display times,
    and the trials table or sound alignment), and the block's first and last display
    time."""
    qc = display_qc._qc()
    block = display_qc.get_display_block(session, stem)
    if isinstance(block, Exception) or block.display_times is None:
        raise ValueError(f"{session.id}: no display times for {stem}: {block!r}")
    display_times = np.asarray(block.display_times, dtype=float)
    vis = qc.get_stim_onsets(session, stem, display_times)
    aud, source = display_qc._task_aud_onsets(session, stem, display_times)
    if aud is None:
        logger.warning(f"{session.id}: no auditory onsets: {source}")
    onsets = {
        "vis": qc._clean_onsets(vis.vis, None, vis.start_time, vis.stop_time)[0],
        # sounds can end up to a stim duration after the last frame
        "aud": qc._clean_onsets(aud, None, vis.start_time, vis.stop_time + 1.0)[0],
    }
    return onsets, vis.start_time, vis.stop_time


@dataclasses.dataclass
class ProbeTiming:
    """What's known about a probe's timing: detected sample drops and intervals of
    uncertain timing (npc_ephys), and its timing QC status"""

    drop_times: list[float]
    drop_ms: list[float]
    invalid_intervals: list[tuple[float, float]]
    status: str
    reason: str

    def drops_in(self, start: float, stop: float) -> tuple[list[float], list[float]]:
        """Sync times and sizes (ms) of the drops between `start` and `stop`"""
        keep = [start <= t <= stop for t in self.drop_times]
        return (
            [t for t, k in zip(self.drop_times, keep) if k],
            [d for d, k in zip(self.drop_ms, keep) if k],
        )


def get_probe_timing(
    session: npc_sessions.DynamicRoutingSession,
) -> dict[str, ProbeTiming]:
    timing: dict[str, ProbeTiming] = {}
    try:
        devices = session.ephys_timing_qc
    except Exception as exc:
        logger.warning(f"{session.id}: no ephys timing info: {exc!r}")
        return timing
    for info in devices:
        name = info.device.name
        if "NI-DAQmx" in name or "LFP" in name:
            continue
        letter = npc_session.extract_probe_letter(name)
        if letter is None:
            continue
        drops = tuple(getattr(info, "drops", ()))
        is_valid = getattr(info, "is_valid", True)
        timing[f"probe{letter}"] = ProbeTiming(
            drop_times=(
                [float(info.to_sync_time([pos])[0]) for pos, _ in drops]
                if is_valid
                else []
            ),
            drop_ms=(
                [1e3 * n / info.sampling_rate for _, n in drops] if is_valid else []
            ),
            invalid_intervals=[
                tuple(map(float, i)) for i in getattr(info, "invalid_intervals", ())
            ],
            status=str(getattr(info, "status", "pass")),
            reason=str(getattr(info, "reason", "")),
        )
    return timing


def _drop_stats(timing: ProbeTiming, t0: float, t1: float) -> dict[str, Any]:
    times, ms = timing.drops_in(t0, t1)
    return {
        "n_drops_in_block": len(times),
        "ms_lost_in_block": round(sum(ms), 3),
        # the largest, if there are many
        "drops_in_block": [
            {"time_min": round((t - t0) / 60, 2), "ms": round(d, 3)}
            for d, t in sorted(zip(ms, times), reverse=True)[:MAX_DROPS_IN_STATS]
        ],
    }


def get_context_block_starts(
    session: npc_sessions.DynamicRoutingSession,
) -> list[tuple[float, str]]:
    """(start time, rewarded modality) of each block of the task's trials; empty if there's
    no trials table"""
    try:
        trials = session.trials[:]
    except Exception as exc:
        logger.info(f"{session.id}: no trials table for context blocks: {exc!r}")
        return []
    if "block_index" not in trials:
        return []
    starts = []
    for _, block in trials.groupby("block_index", sort=True):
        if "is_vis_rewarded" in block:
            label = "vis" if bool(block["is_vis_rewarded"].iloc[0]) else "aud"
        elif "rewarded_modality" in block:
            label = str(block["rewarded_modality"].iloc[0])
        else:
            label = ""
        starts.append((float(block["start_time"].min()), label))
    return starts


def _interpret(
    steps: Sequence[tuple[float, str, str, float, float]],
    tested: dict[str, set[str]],
    common_tested: dict[str, bool],
) -> str:
    """What a group of simultaneous steps (time, probe, modality, size, rate ratio)
    suggests (see the module docstring). Probe 'all probes' is the common shift over
    probes; other probes' steps are relative to the common shift."""
    own = [s for s in steps if s[1] != "all probes"]
    if not own:
        modalities = sorted({s[2] for s in steps})
        if modalities == ["vis"]:
            if common_tested["aud"]:
                return "visual only, all probes: display times"
            return "visual, all probes (auditory untestable): display times, or state"
        if modalities == ["aud", "vis"]:
            return "both modalities, all probes: sync/session timing"
        return "auditory only, all probes: sound times?"
    # a probe's own steps: with 2 probes tested, the common shift moves with them
    probes = sorted({s[1] for s in own})
    modalities = sorted({s[2] for s in own})
    if len(probes) == 1:
        p = probes[0]
        if modalities == ["aud", "vis"]:
            kind = f"ephys timing on {p} (e.g. undetected sample drop)"
        else:
            other = "aud" if modalities == ["vis"] else "vis"
            if p in tested[other]:
                kind = (
                    f"{modalities[0]} only on {p} ({other} stable): units, not timing?"
                )
            else:
                kind = f"{modalities[0]} on {p} ({other} untestable): possible ephys timing on {p}"
        pairs = {m: sorted(tested[m] - {p}) for m in modalities if len(tested[m]) == 2}
        if pairs:
            # relative to a single other probe: the step can be on either
            others = sorted({q for qs in pairs.values() for q in qs})
            kind += f" (vs {', '.join(others)} only: could be either probe)"
        return kind
    if any(len(tested[m]) == 2 and set(probes) == tested[m] for m in modalities):
        # a step of one probe vs the other shows on both
        return f"between {' and '.join(probes)} (only 2 probes tested): one probe's ephys timing?"
    return f"{'+'.join(modalities)} on {', '.join(probes)}: mixed"


def get_events(
    results: dict[str, dict[str, BinShifts]], probe_timing: dict[str, ProbeTiming]
) -> list[dict[str, Any]]:
    """Flagged steps (on each probe, relative to the common shift; and in the common shift),
    grouped in time (`EVENT_TOLERANCE_S`), each with an interpretation, the evoked rate
    change at each step, and whether it's at a detected sample drop of its probe"""
    steps = sorted(
        (r.step_time(s), probe, modality, s.size_ms, r.rate_ratio(s))
        for probe, by_modality in results.items()
        for modality, r in by_modality.items()
        for s in r.steps
    )
    tested = {
        m: {p for p, by_m in results.items() if p != "all probes" and by_m[m].is_tested}
        for m in MODALITIES
    }
    common_tested = {
        m: "all probes" in results and results["all probes"][m].is_tested
        for m in MODALITIES
    }
    groups: list[list[tuple[float, str, str, float, float]]] = []
    for step in steps:
        if groups and step[0] - groups[-1][-1][0] <= EVENT_TOLERANCE_S:
            groups[-1].append(step)
        else:
            groups.append([step])
    events = []
    for group in groups:
        probes = sorted({s[1] for s in group})
        modalities = sorted({s[2] for s in group})
        time = float(np.median([s[0] for s in group]))
        notes = [_interpret(group, tested, common_tested)]
        at_drop = [
            p
            for p in probes
            if p in probe_timing
            and any(
                abs(t - time) <= EVENT_TOLERANCE_S for t in probe_timing[p].drop_times
            )
        ]
        if at_drop:
            notes.append(f"at a detected sample drop on {', '.join(at_drop)}")
        ratios = [s[4] for s in group if np.isfinite(s[4]) and s[4] > 0]
        if ratios and max(abs(np.log(r)) for r in ratios) >= np.log(RATE_CHANGE_RATIO):
            r = max(ratios, key=lambda r: abs(np.log(r)))
            notes.append(f"evoked rate x{r:.1f} across the step: state?")
        events.append(
            {
                "time": time,
                "probes": probes,
                "modalities": modalities,
                "interpretation": "; ".join(notes),
                "steps": [
                    {
                        "probe": s[1],
                        "modality": s[2],
                        "size_ms": round(s[3], 2),
                        "evoked_rate_ratio": (
                            round(s[4], 2) if np.isfinite(s[4]) else None
                        ),
                    }
                    for s in group
                ],
            }
        )
    return events


# figure ----------------------------------------------------------------------------- #


def _plot_row(
    ax: plt.Axes,
    by_modality: dict[str, BinShifts],
    t0: float,
) -> None:
    labels = []
    for k, modality in enumerate(MODALITIES):
        r = by_modality[modality]
        color = MODALITY_COLORS[modality]
        if not r.is_tested:
            labels.append(f"{modality}: untestable ({r.reason})")
            continue
        x = (r.bin_center - t0) / 60
        yerr = np.clip(
            np.nan_to_num(
                np.array([r.shift_ms - r.ci_low_ms, r.ci_high_ms - r.shift_ms])
            ),
            0,
            None,
        )
        ax.errorbar(
            x + (k - 0.5) * 0.15,
            r.shift_ms,
            yerr=yerr,
            fmt="o-",
            ms=3,
            lw=0.9,
            color=color,
            capsize=1.5,
            elinewidth=0.6,
        )
        if r.relative_ms is not None:
            ax.plot(
                x + (k - 0.5) * 0.15,
                r.relative_ms,
                "--",
                lw=0.7,
                color=color,
                alpha=0.6,
            )
        for s in r.steps:
            ax.axvline((r.step_time(s) - t0) / 60, color=color, lw=2, alpha=0.35)
        largest = ""
        if r.largest_step is not None:
            largest = f", max step {r.largest_step.size_ms:+.1f} ms"
            if r.relative_ms is not None and r.largest_raw_step is not None:
                largest += f" vs probes ({r.largest_raw_step.size_ms:+.1f} raw)"
        labels.append(
            f"{modality}: {r.n_units} units{largest}" + (" STEP" if r.steps else "")
        )
    ax.text(
        0.005,
        0.97,
        " | ".join(labels),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.5,
        bbox=dict(fc="w", ec="none", alpha=0.7, pad=1),
    )


def _decorate(
    ax: plt.Axes,
    t0: float,
    t1: float,
    replayed: Sequence[tuple[float, float]],
    timing: ProbeTiming | None,
    context_starts: Sequence[tuple[float, str]],
    shift_lines: bool = True,
) -> None:
    if shift_lines:
        for y, ls in (
            (0, "-"),
            (FRAME_MS / 2, ":"),
            (-FRAME_MS / 2, ":"),
            (FRAME_MS, "--"),
            (-FRAME_MS, "--"),
        ):
            ax.axhline(y, color="0.55", lw=0.6, ls=ls, zorder=-1)
    for a, b in replayed:
        ax.axvspan(
            (a - t0) / 60, (b - t0) / 60, color="tab:red", alpha=0.25, lw=0, zorder=-2
        )
    for start, _ in context_starts[1:]:
        ax.axvline((start - t0) / 60, color="0.3", lw=0.6, ls="-.", zorder=-1)
    if timing is not None:
        for a, b in timing.invalid_intervals:
            ax.axvspan(
                (a - t0) / 60,
                (b - t0) / 60,
                color="tab:purple",
                alpha=0.25,
                lw=0,
                zorder=-2,
            )
        times, ms = timing.drops_in(t0, t1)
        if len(times) <= MAX_DROP_LINES:
            for t in times:
                ax.axvline((t - t0) / 60, color="tab:purple", lw=0.9, ls=":")
        else:
            # many (usually small) drops: a rug
            ax.plot(
                (np.asarray(times) - t0) / 60,
                np.full(len(times), 0.02),
                "|",
                ms=5,
                color="tab:purple",
                transform=ax.get_xaxis_transform(),
            )
        if times:
            ax.text(
                0.995,
                0.04,
                f"{len(times)} detected sample drop(s), {sum(ms):.1f} ms lost",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6,
                color="tab:purple",
            )


def _figure(
    session: npc_sessions.DynamicRoutingSession,
    stem: str,
    results: dict[str, dict[str, BinShifts]],
    probe_timing: dict[str, ProbeTiming],
    replayed: Sequence[tuple[float, float]],
    context_starts: Sequence[tuple[float, str]],
    t0: float,
    t1: float,
    stats: dict[str, Any],
) -> plt.Figure:
    rows = list(results)
    # probes with nothing tested: a short row with the reason
    ratios = [
        1.0 if any(r.is_tested for r in results[row].values()) else 0.3 for row in rows
    ] + [0.8]
    fig, axes = plt.subplots(
        len(ratios),
        1,
        figsize=(10, 1.35 * sum(ratios) + 1.8),
        sharex=True,
        gridspec_kw=dict(height_ratios=ratios),
    )
    ylim = 25.0
    for row in rows:
        for r in results[row].values():
            if r.is_tested:
                ylim = max(ylim, float(np.nanmax(np.abs(r.shift_ms), initial=0)) + 5)
    ylim = min(ylim, 52.0)
    for ax, row, ratio in zip(axes, rows, ratios):
        if ratio < 1:
            _plot_row(ax, results[row], t0)
            ax.set_yticks([])
            ax.set_ylabel(row, fontsize=7, rotation=0, ha="right", va="center")
            continue
        _decorate(ax, t0, t1, replayed, probe_timing.get(row), context_starts)
        _plot_row(ax, results[row], t0)
        timing = probe_timing.get(row)
        status = (
            ""
            if timing is None or timing.status == "pass"
            else f"\n(timing QC {timing.status})"
        )
        name = "all probes\n(median)" if row == "all probes" else row
        ax.set_ylabel(f"{name}{status}\nshift (ms)", fontsize=7)
        ax.set_ylim(-ylim, ylim)
        ax.tick_params(labelsize=6.5)
    # evoked rate per bin: a change of state changes it, a timing error doesn't
    ax = axes[-1]
    _decorate(ax, t0, t1, replayed, None, context_starts, shift_lines=False)
    ax.axhline(1, color="0.55", lw=0.6)
    for row in rows:
        if row == "all probes":
            continue
        for modality in MODALITIES:
            r = results[row][modality]
            if r.is_tested:
                ax.plot(
                    (r.bin_center - t0) / 60,
                    r.evoked_rel,
                    ".-",
                    ms=3,
                    lw=0.8,
                    color=MODALITY_COLORS[modality],
                    alpha=0.6,
                )
    ax.set_ylabel("evoked rate\n/ first bins", fontsize=7)
    ax.tick_params(labelsize=6.5)
    for start, label in context_starts:
        ax.text(
            (start - t0) / 60,
            1.0,
            f" {label}",
            transform=ax.get_xaxis_transform(),
            fontsize=6,
            va="top",
            color="0.3",
        )
    ax.set_xlim(-0.5, (t1 - t0) / 60 + 0.5)
    ax.set_xlabel(
        "minutes into task block | lines: 0, +-8.3 ms (dotted, half refresh), +-16.7 ms (dashed, 1 refresh) | "
        "red band: replayed sync | purple dotted: detected sample drop on the probe | dash-dot: context block",
        fontsize=6.5,
    )
    review = (
        "REVIEW: " + "; ".join(stats["review_reasons"])
        if stats["review"]
        else "no step flagged"
    )
    title = (
        f"{session.id} {stem}: response onset shift per bin of ~{STIMS_PER_BIN} stims (ML), vs the "
        f"first {REFERENCE_FRACTION:.0%} of bins; bars: 95% bootstrap CI; blue vis, orange aud; "
        "dashed: vs median of the probes (used for flagging)"
    )
    fig.suptitle(
        "\n".join(textwrap.wrap(title, 150) + textwrap.wrap(review, 150)),
        fontsize=8,
        color="tab:red" if stats["review"] else "k",
    )
    fig.text(
        0.5,
        0.003,
        "\n".join(textwrap.wrap("key: " + INTERPRETATION_KEY, 190)),
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="0.25",
    )
    fig.set_layout_engine("tight", rect=(0, 0.03, 1, 1))
    return fig


def plot_task_probe_latency_over_time(
    session: npc_sessions.DynamicRoutingSession,
) -> tuple[plt.Figure | dict, ...] | None:
    """Onset shift of each probe's visual and auditory responses over the task block, in
    bins of ~30 stims (maximum likelihood vs a template from the other bins, aligned;
    relative to the first quarter of bins; 95% bootstrap CIs). An end-to-end check of
    stim time -> spike time per probe: an undetected drop of ephys samples shifts one
    probe's responses, in both modalities, from the drop on.

    One figure per task block: rows = probes, then the common shift over probes ('all
    probes': median), then each probe's evoked rate per bin relative to the first bins.
    Marked: replayed sync intervals (red), the probe's detected sample drops (purple
    dotted) and intervals of uncertain timing (purple), context blocks (dash-dot).

    Interpretation:
    - step on one probe in both modalities: that probe's ephys timing (e.g. a sample drop)
    - step on all probes, visual only: display times
    - step on all probes, both modalities: sync / session timing
    - gradual drift on all probes with a change in evoked rate: state, not timing

    Steps are flagged (`persistent_steps`: >= 8 ms over >= 2 consecutive bins, with the
    level before outside their CIs) on each probe relative to the common shift (median of
    the tested probes, or the other probe if 2 are tested; dashed lines), so a shift
    common to all probes (display, sync, state) doesn't flag every probe, and in the
    common shift. A steep gradual drift (> ~4 ms per bin) can also be flagged: the evoked
    rate change across a step is noted (>= x1.5: state?).

    Stats (dict, last): per probe and modality `verdict` ('stable', 'step', 'untestable':
    < 5 responsive units or too few stims), n units, per-bin shifts, CIs, shifts relative
    to the common shift, `max_step_ms` (largest step persisting over 2 bins, signed, in
    the flagged series), `max_raw_step_ms` and flagged `steps`; per probe, detected drops;
    `events`: flagged steps grouped in time, with an interpretation; `review`: any flagged
    step (review, not fail).
    """
    if not (session.is_sync and session.is_sorted):
        return None
    stems = [
        s
        for s in display_qc.get_visual_stim_stems(session)
        if display_qc._is_task_stem(session, s)
    ]
    if not stems:
        return None
    spike_times = get_spike_times_by_probe(session)
    if not spike_times:
        return None
    probe_timing = get_probe_timing(session)
    replayed: tuple[tuple[float, float], ...] = ()
    try:
        replayed = tuple(session.sync_data.invalid_intervals)
    except Exception as exc:
        logger.warning(f"{session.id}: no replayed sync intervals: {exc!r}")
    context_starts = get_context_block_starts(session)
    figs: list[plt.Figure | dict] = []
    blocks: dict[str, Any] = {}
    for stem in stems:
        try:
            onsets, t0, t1 = get_task_onsets(session, stem)
        except Exception as exc:
            logger.warning(f"{session.id} {stem}: no onsets: {exc!r}")
            blocks[stem] = {"error": repr(exc)}
            continue
        results: dict[str, dict[str, BinShifts]] = {}
        for i, (probe, units) in enumerate(spike_times.items()):
            results[probe] = {
                m: get_bin_shifts(
                    units, onsets[m], m, probe, seed=(BOOTSTRAP_SEED, i, k)
                )
                for k, m in enumerate(MODALITIES)
            }
        per_probe = list(results.values())
        results["all probes"] = {
            m: common_shift_over_probes([r[m] for r in per_probe], m)
            for m in MODALITIES
        }
        for m in MODALITIES:
            set_relative_shifts([r[m] for r in per_probe])
        events = get_events(results, probe_timing)
        reasons = [
            f"{(e['time'] - t0) / 60:.0f} min: "
            + ", ".join(
                f"{s['probe']} {s['modality']} {s['size_ms']:+.0f} ms"
                for s in e["steps"]
            )
            + f" -> {e['interpretation']}"
            for e in events
        ]
        stats = {
            "review": bool(reasons),
            "review_reasons": reasons,
            "block_start_time": t0,
            "block_stop_time": t1,
            "probes": {
                probe: {
                    **{m: r.to_dict(t0) for m, r in by_m.items()},
                    **(
                        {
                            "timing_status": probe_timing[probe].status,
                            "n_drops": len(probe_timing[probe].drop_times),
                            **_drop_stats(probe_timing[probe], t0, t1),
                            "n_invalid_intervals": len(
                                probe_timing[probe].invalid_intervals
                            ),
                        }
                        if probe in probe_timing
                        else {}
                    ),
                }
                for probe, by_m in results.items()
            },
            "events": [
                {
                    **{k: v for k, v in e.items() if k != "time"},
                    "time_min": round((e["time"] - t0) / 60, 2),
                }
                for e in events
            ],
            "replayed_sync_intervals_in_block": [
                [round((a - t0) / 60, 3), round((b - t0) / 60, 3)]
                for a, b in replayed
                if b >= t0 and a <= t1
            ],
        }
        blocks[stem] = stats
        figs.append(
            _figure(
                session,
                stem,
                results,
                probe_timing,
                replayed,
                context_starts,
                t0,
                t1,
                stats,
            )
        )
    if not figs:
        return None
    figs.append(
        {
            "session_id": str(session.id),
            "review": any(b.get("review", False) for b in blocks.values()),
            "params": {
                "stims_per_bin": STIMS_PER_BIN,
                "reference_fraction": REFERENCE_FRACTION,
                "n_align_iterations": N_ALIGN_ITERATIONS,
                "n_bootstrap": N_BOOTSTRAP,
                "min_units": MIN_UNITS,
                "step_threshold_ms": STEP_THRESHOLD_MS,
                "step_min_bins": STEP_MIN_BINS,
                "step_baseline_bins": STEP_BASELINE_BINS,
                "event_tolerance_s": EVENT_TOLERANCE_S,
                "rate_change_ratio": RATE_CHANGE_RATIO,
            },
            "blocks": blocks,
        }
    )
    return tuple(figs)
