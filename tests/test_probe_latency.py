"""`npc_sessions_cache.plots.probe_latency` on synthetic spikes: a 1-frame step in one probe's
spike times from partway through the block is found, at the right place and size; no step
is found without one."""

from __future__ import annotations

import numpy as np

from npc_sessions_cache.plots import probe_latency

FRAME_MS = 1e3 / 60


def _spike_times(
    onsets: np.ndarray,
    rng: np.random.Generator,
    n_units: int = 8,
    latency_s: float = 0.04,
    step_after_s: float | None = None,
    step_s: float = 0.0,
) -> dict[str, np.ndarray]:
    """Poisson units, 5 Hz baseline, with a response peaking at `latency_s` after each
    onset; spikes after `step_after_s` are `step_s` late"""
    dt = 0.001
    t = np.arange(0, onsets[-1] + 1.0, dt)
    rate = np.full(t.shape, 5.0)
    for onset in onsets:
        i = np.searchsorted(t, onset)
        k = np.arange(0, 150)
        rate[i + k] += 80 * np.exp(-0.5 * ((k * dt - latency_s) / 0.008) ** 2)
    units = {}
    for u in range(n_units):
        st = t[rng.random(t.shape) < rate * dt] + rng.random() * dt
        if step_after_s is not None:
            st = np.where(st > step_after_s, st + step_s, st)
        units[f"synthetic_A-{u}"] = np.sort(st)
    return units


def test_step_on_one_probe_is_found() -> None:
    rng = np.random.default_rng(0)
    onsets = np.arange(240) * 4.0 + 10.0
    step_after = onsets[150] - 1.0
    result = probe_latency.get_bin_shifts(
        _spike_times(onsets, rng, step_after_s=step_after, step_s=FRAME_MS / 1e3),
        onsets,
        "vis",
        "probeA",
    )
    assert result.verdict == "step", result
    assert len(result.steps) == 1, result.steps
    (step,) = result.steps
    assert abs(step.size_ms - FRAME_MS) < 3, step
    assert (
        abs(result.step_time(step) - step_after) < 4 * probe_latency.STIMS_PER_BIN
    ), step
    assert abs(result.shift_ms[-1] - FRAME_MS) < 3, result.shift_ms


def test_no_step_is_stable() -> None:
    rng = np.random.default_rng(1)
    onsets = np.arange(240) * 4.0 + 10.0
    result = probe_latency.get_bin_shifts(
        _spike_times(onsets, rng), onsets, "vis", "probeA"
    )
    assert result.verdict == "stable", result
    assert np.all(np.abs(result.shift_ms) < 5), result.shift_ms


def test_few_units_untestable() -> None:
    rng = np.random.default_rng(2)
    onsets = np.arange(240) * 4.0 + 10.0
    result = probe_latency.get_bin_shifts(
        _spike_times(onsets, rng, n_units=2), onsets, "vis", "probeA"
    )
    assert result.verdict == "untestable"
    assert result.n_units == 2


def _bin_shifts(
    probe: str, modality: str, shift_ms: list[float]
) -> probe_latency.BinShifts:
    n = len(shift_ms)
    start = np.arange(n) * 300.0
    r = probe_latency.BinShifts(
        probe=probe,
        modality=modality,
        n_units=10,
        n_units_tested=50,
        n_stims=30 * n,
        verdict="stable",
        bin_start=start,
        bin_stop=start + 290.0,
        bin_center=start + 145.0,
        shift_ms=np.asarray(shift_ms, dtype=float),
        ci_low_ms=np.asarray(shift_ms, dtype=float) - 2,
        ci_high_ms=np.asarray(shift_ms, dtype=float) + 2,
        evoked_rel=np.ones(n),
    )
    return probe_latency._finish(r)


def _events(shifts: dict[str, dict[str, list[float]]]) -> list[dict]:
    results = {
        p: {m: _bin_shifts(p, m, s) for m, s in by_m.items()}
        for p, by_m in shifts.items()
    }
    per_probe = list(results.values())
    results["all probes"] = {
        m: probe_latency.common_shift_over_probes([r[m] for r in per_probe], m)
        for m in probe_latency.MODALITIES
    }
    for m in probe_latency.MODALITIES:
        probe_latency.set_relative_shifts([r[m] for r in per_probe])
    return probe_latency.get_events(results, {})


FLAT = [0.0, 1, -1, 0, 1, 0, -1, 0]
STEP = [0.0, 1, -1, 0, 17, 18, 16, 17]


def test_step_on_one_probe_both_modalities_is_ephys_timing() -> None:
    events = _events(
        {
            "probeA": {"vis": STEP, "aud": STEP},
            "probeB": {"vis": FLAT, "aud": FLAT},
            "probeC": {"vis": FLAT, "aud": FLAT},
        }
    )
    assert len(events) == 1, events
    assert events[0]["interpretation"].startswith("ephys timing on probeA"), events


def test_visual_step_on_all_probes_is_display_times() -> None:
    events = _events(
        {p: {"vis": STEP, "aud": FLAT} for p in ("probeA", "probeB", "probeC")}
    )
    assert [e["interpretation"] for e in events] == [
        "visual only, all probes: display times"
    ]
    assert events[0]["probes"] == ["all probes"]


def test_step_on_all_probes_both_modalities_is_sync_timing() -> None:
    events = _events(
        {p: {"vis": STEP, "aud": STEP} for p in ("probeA", "probeB", "probeC")}
    )
    assert [e["interpretation"] for e in events] == [
        "both modalities, all probes: sync/session timing"
    ]


def test_no_step_no_event() -> None:
    assert _events({p: {"vis": FLAT, "aud": FLAT} for p in ("probeA", "probeB")}) == []


def test_step_with_two_probes_is_ambiguous() -> None:
    events = _events(
        {"probeA": {"vis": STEP, "aud": STEP}, "probeB": {"vis": FLAT, "aud": FLAT}}
    )
    assert [e["interpretation"] for e in events] == [
        "between probeA and probeB (only 2 probes tested): one probe's ephys timing?"
    ]
