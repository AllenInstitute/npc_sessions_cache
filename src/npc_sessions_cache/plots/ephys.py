from __future__ import annotations

import io
import logging
import time
from typing import TYPE_CHECKING, Literal

import aind_session
import codeocean
import codeocean.computation
import matplotlib.axes
import matplotlib.colors
import matplotlib.gridspec as gs
import matplotlib.pyplot
import matplotlib.pyplot as plt
import npc_session
import numba
import numpy as np
import numpy.typing as npt
import pandas as pd
import upath
from PIL import Image, ImageEnhance

if TYPE_CHECKING:
    import pynwb

import functools
import sqlite3
import tempfile

import npc_lims
import npc_sessions
import nrrd

import npc_sessions_cache.plots.plot_utils as plot_utils
import npc_sessions_cache.utils as utils

logger = logging.getLogger(__name__)

matplotlib.rcParams.update({"font.size": 8})

STRUCTURE_TREE = pd.read_csv(
    "https://raw.githubusercontent.com/cortex-lab/allenCCF/master/structure_tree_safe_2017.csv"
)
# Plotting stuff
SLICE_IMAGE_OFFSET = 300
UNIT_DENSITY_OFFSET = 200
CCF_AREAS_OFFSET = 85
NUM_CHANNELS = 384
CCF_NUM_COLUMNS = 4  # ap, dv, ml, and region - for insertion db
RESOLUTION_UM = 25
MICRONS_PER_PIXEL = 10
BRIGHTNESS_FACTOR = 1.5
LFP_CORRELATION_NUM_SECS_TO_USE = 300
TASK_NAME_FOR_LFP_CORRELATION = "DynamicRouting1"

@numba.njit
def makePSTH_numba(
    spikes: npt.NDArray[np.floating],
    startTimes: npt.NDArray[np.floating],
    windowDur: float,
    binSize: float = 0.001,
    convolution_kernel: float = 0.05,
):
    spikes = spikes.flatten()
    startTimes = startTimes - convolution_kernel / 2
    windowDur = windowDur + convolution_kernel
    bins = np.arange(0, windowDur + binSize, binSize)
    convkernel = np.ones(int(convolution_kernel / binSize))
    counts = np.zeros(bins.size - 1)
    for _i, start in enumerate(startTimes):
        startInd = np.searchsorted(spikes, start)
        endInd = np.searchsorted(spikes, start + windowDur)
        counts = counts + np.histogram(spikes[startInd:endInd] - start, bins)[0]

    counts = counts / startTimes.size
    counts = np.convolve(counts, convkernel) / (binSize * convkernel.size)
    return (
        counts[convkernel.size - 1 : -convkernel.size],
        bins[: -convkernel.size - 1],
    )


def plot_unit_metrics(
    session: npc_sessions.DynamicRoutingSession,
    probe_letter: str | npc_session.ProbeRecord | None = None,
) -> tuple[plt.Figure, ...] | None:
    if not session.is_sorted:
        return None
    units: pd.DataFrame = session.units[:].query("is_qc_pass")
    if units.empty:
        return f"{session.id}: no units pass is_qc_pass"

    metrics = [
        "drift_ptp",
        "isi_violations_ratio",
        "amplitude",
        "amplitude_cutoff",
        "presence_ratio",
    ]
    probes = units["electrode_group_name"].unique()

    x_labels = {
        "presence_ratio": "fraction of session",
        "isi_violations_ratio": "violation rate",
        "drift_ptp": "microns",
        "amplitude": "uV",
        "amplitude_cutoff": "frequency",
    }
    figures = []
    for metric in metrics:
        fig, _ = plt.subplots(1, len(probes))
        probe_index = 0
        fig.suptitle(f"{metric}")
        for probe in probes:
            is_probe = (probe_letter is not None) and (
                npc_session.ProbeRecord(probe) == npc_session.ProbeRecord(probe_letter)
            )
            units_probe_metric = units[units["electrode_group_name"] == probe][metric].dropna()
            if units_probe_metric.empty:
                # e.g. drift_ptp is NaN for all units on low-yield probes
                fig.axes[probe_index].text(
                    0.5, 0.5, "no values", ha="center", va="center",
                    transform=fig.axes[probe_index].transAxes,
                )
            else:
                fig.axes[probe_index].hist(
                    units_probe_metric,
                    bins=20,
                    density=True,
                    color="orange" if is_probe else None,
                )
            fig.axes[probe_index].set_title(f"{probe}")
            fig.axes[probe_index].set_xlabel(x_labels[metric])
            probe_index += 1

        fig.set_size_inches([10, 6])
        plt.tight_layout()
        figures.append(fig)
    return tuple(figures)


def get_sorting_view_links(
    session: npc_sessions.DynamicRoutingSession,
    key: Literal["sorting_summary", "timeseries"],
    probe_letter: str | npc_session.ProbeRecord | None = None,
) -> tuple[str, ...] | None:
    if not session.is_sorted:
        return None
    vis = session.sorted_data.visualization_output_json()
    links = []
    for v in vis.values():
        if link := v.get(key):
            if probe_letter is not None:
                if npc_session.ProbeRecord(probe_letter) != npc_session.ProbeRecord(
                    link
                ):
                    continue
            links.append(link)
    return tuple(links)


def plot_sorting_view_summary_links(
    session: npc_sessions.DynamicRoutingSession,
    probe_letter: str | npc_session.ProbeRecord | None = None,
) -> tuple[str, ...]:
    return get_sorting_view_links(session, "sorting_summary", probe_letter=probe_letter)


def plot_sorting_view_timeseries_links(
    session: npc_sessions.DynamicRoutingSession,
    probe_letter: str | npc_session.ProbeRecord | None = None,
) -> tuple[str, ...]:
    return get_sorting_view_links(session, "timeseries", probe_letter=probe_letter)


def plot_all_spike_histograms(
    session: npc_sessions.DynamicRoutingSession,
    probe_letter: str | npc_session.ProbeRecord | None = None,
) -> tuple[plt.Figure, ...] | None:
    if not session.is_sorted:
        return None
    session.units[:].query("is_qc_pass")
    figs: list[plt.Figure] = []
    for obj in session.all_spike_histograms.children:
        if probe_letter is not None and npc_session.ProbeRecord(
            obj.name
        ) != npc_session.ProbeRecord(probe_letter):
            continue
        fig, ax = plt.subplots()
        ax.plot(obj.timestamps, obj.data, linewidth=0.1, alpha=0.8, color="k")
        plot_utils.add_epoch_color_bars(
            ax, session.epochs[:], y=50, va="bottom", rotation=90
        )
        ax.set_title(obj.description, fontsize=8)
        fig.suptitle(session.session_id, fontsize=10)
        ax.set_xlabel(obj.timestamps_unit)
        ax.set_ylabel(obj.unit)
        ax.set_ylim([0, ax.get_ylim()[1]])
        ax.margins(0)
        ax.set_frame_on(False)
        fig.set_layout_engine("tight")
        fig.set_size_inches(5, 5)
        figs.append(fig)
    return tuple(figs)


def _plot_unit_waveform(
    session: npc_sessions.DynamicRoutingSession | pynwb.NWBFile, index_or_id: int | str
) -> plt.Figure:
    """Waveform on peak channel"""
    fig = plt.figure()
    unit = (
        session.units[:].iloc[index_or_id]
        if isinstance(index_or_id, int)
        else session.units[:].query("unit_id == @index_or_id").iloc[0]
    )

    electrodes: list[int] = unit["electrodes"]
    peak_channel_idx = electrodes.index(unit["peak_electrode"])
    mean = unit["waveform_mean"][:, peak_channel_idx]
    sd = unit["waveform_sd"][:, peak_channel_idx]
    t = np.arange(mean.size) / session.units.waveform_rate * 1000  # convert to ms
    t -= max(t) / 2  # center around 0

    ax = fig.add_subplot(111)
    # ax.hlines(0, t[0], t[-1], color='grey', linestyle='--')
    m = ax.plot(t, mean, label=f"Unit {unit['unit_id']}")
    ax.fill_between(t, mean + sd, mean - sd, color=m[0].get_color(), alpha=0.25)
    ax.set_xlabel("milliseconds")
    ax.set_ylabel(session.units.waveform_unit)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(min(-100, ax.get_ylim()[0]), max(50, ax.get_ylim()[1]))
    ax.set_xmargin(0)
    if session.units.waveform_unit == "microvolts":
        ax.set_aspect(1 / 25)
    ax.grid(True)

    return fig


def _plot_unit_spatiotemporal_waveform(
    session: npc_sessions.DynamicRoutingSession | pynwb.NWBFile,
    index_or_id: int | str,
    **pcolormesh_kwargs,
) -> plt.Figure:
    """Waveforms across channels around peak channel - currently no interpolation"""

    unit = (
        session.units[:].iloc[index_or_id]
        if isinstance(index_or_id, int)
        else session.units[:].query("unit_id == @index_or_id").iloc[0]
    )

    # assemble df of channels whose data we'll plot

    # electrodes with waveforms for this unit:
    electrode_group = session.electrodes[:].loc[unit["electrodes"]]

    # get largest signal from each row of electrodes on probe
    electrode_group["amplitudes"] = np.max(unit["waveform_mean"], axis=0) - np.min(
        unit["waveform_mean"], axis=0
    )

    peak_electrode = session.electrodes[:].loc[unit["peak_electrode"]]
    # ^ this is incorrect until annotations have been updated
    peak_electrode = electrode_group.sort_values(by="amplitudes").iloc[-1]

    rows = []
    for _rel_y in electrode_group.rel_y.unique():
        rows.append(
            electrode_group.query(f"rel_y == {_rel_y}")
            .sort_values(by="amplitudes")
            .iloc[-1]
        )
    selected_electrodes = pd.DataFrame(rows)
    assert len(selected_electrodes) == len(electrode_group.rel_y.unique())

    electrode_indices: list[int] = unit["electrodes"]
    waveforms = unit["waveform_mean"][
        :, np.searchsorted(electrode_indices, selected_electrodes.index)
    ]

    t = (
        np.arange(waveforms.shape[0]) / session.units.waveform_rate * 1000
    )  # convert to ms
    t -= max(t) / 2  # center around 0
    absolute_y = sorted(selected_electrodes.rel_y)
    relative_y = absolute_y - peak_electrode.rel_y  # center around peak electrode

    fig = plt.figure()
    norm = matplotlib.colors.TwoSlopeNorm(
        vmin=-150,
        vcenter=0,
        vmax=150,
    )  # otherwise, if all waveforms are zeros the vmin/vmax args become invalid

    pcolormesh_kwargs.setdefault("cmap", "bwr")
    _ = plt.pcolormesh(t, relative_y, waveforms.T, norm=norm, **pcolormesh_kwargs)
    ax = fig.gca()
    ax.set_xmargin(0)
    ax.set_xlim(-1.25, 1.25)
    ax.set_xlabel("milliseconds")
    ax.set_ylabel("microns from peak channel")
    ax.set_yticks(relative_y)
    secax = ax.secondary_yaxis(
        "right",
        functions=(
            lambda y: y + peak_electrode.rel_y,
            lambda y: y - peak_electrode.rel_y,
        ),
    )
    secax.set_ylabel("microns from tip")
    secax.set_yticks(absolute_y)
    ax.set_aspect(1 / 50)
    ax.grid(True, axis="x", lw=0.5, color="grey", alpha=0.5)
    plt.colorbar(
        ax=ax,
        fraction=0.01,
        pad=0.2,
        label=session.units.waveform_unit,
        ticks=[norm.vmin, norm.vcenter, norm.vmax],
    )
    fig.suptitle(
        f"{unit['unit_id']}\n{unit.peak_channel=}\nunit.amplitude={electrode_group['amplitudes'].max():.0f} {session.units.waveform_unit}",
        fontsize=8,
    )
    return fig


def _get_timestamps(timeseries: pynwb.TimeSeries) -> npt.NDArray[np.float64]:
    """`TimeSeries.get_timestamps()` fails on array timestamps in some pynwb versions
    (`if array:`), and timestamps are arrays for devices with dropped samples."""
    if timeseries.timestamps is not None:
        return np.asarray(timeseries.timestamps)
    return timeseries.get_timestamps()


def _get_rate(timeseries: pynwb.TimeSeries) -> float:
    """Sampling rate, also for series with timestamps instead of a rate (devices with
    dropped samples): from the first 1000 timestamps."""
    if timeseries.rate is not None:
        return timeseries.rate
    return float(1 / np.median(np.diff(np.asarray(timeseries.timestamps[:1000]))))


def _plot_ephys_noise(
    timeseries: pynwb.TimeSeries,
    interval: utils.Interval | None = None,
    median_subtraction: bool = True,
    y_range: npt.NDArray | None = None,
    ax: matplotlib.axes.Axes | None = None,
    surface_timeseries: pynwb.TimeSeries | None = None,
    num_channels: int | None = None,
    **plot_kwargs,
) -> plt.Figure:
    """`num_channels`: pad (NaN) or truncate the channel axis to this length, e.g. when
    the alignment GUI has surface channels but the probe has no surface recording (pad), or
    vice versa (truncate to main channels)."""

    def get_ts_data(ts: pynwb.TimeSeries, interval: utils.Interval | None) -> npt.NDArray:
        timestamps = _get_timestamps(ts)
        if interval is None:
            # first second of this series (surface recording has its own time range)
            interval = ((t := np.ceil(timestamps)[0]), t + 1)
        t0, t1 = npc_sessions.parse_intervals(interval)[0]
        s0, s1 = np.searchsorted(timestamps, (t0, t1))
        if s0 == s1:
            raise ValueError(
                f"{interval=} is out of bounds ({timestamps[0]=}, {timestamps[-1]=})"
            )
        samples = np.arange(s0, s1)
        data = ts.data[samples, :] * ts.conversion * 1000  # microvolts
        return data

    data = get_ts_data(timeseries, interval)
    if surface_timeseries is not None:
        surface_data = get_ts_data(surface_timeseries, interval)
        n = min(len(data), len(surface_data))
        data = np.concatenate([data[:n], surface_data[:n]], axis=1)
    if num_channels is not None:
        if data.shape[1] > num_channels:
            data = data[:, :num_channels]
        elif data.shape[1] < num_channels:
            data = np.concatenate(
                [data, np.full((data.shape[0], num_channels - data.shape[1]), np.nan)], axis=1
            )

    def std(data):
        std = np.nanstd(data, axis=0)
        return std

    if ax is None:
        ax = plt.subplot()

    plot_kwargs.setdefault("lw", 0.5)
    plot_kwargs.setdefault("color", "k")
    if y_range is None:
        ax.plot(std(data), np.arange(data.shape[1]), **plot_kwargs, alpha=0.3)
    else:
        ax.plot(std(data), y_range, **plot_kwargs, alpha=0.3)
    if median_subtraction:
        offset_corrected_data = data - np.nanmedian(data, axis=0)
        median_subtracted_data = (
            offset_corrected_data.T - np.nanmedian(offset_corrected_data, axis=1)
        ).T
        if y_range is None:
            ax.plot(
                std(median_subtracted_data),
                np.arange(median_subtracted_data.shape[1]),
                **plot_kwargs | {"color": "r", "alpha": 0.3},
            )
        else:
            ax.plot(
                std(median_subtracted_data),
                y_range,
                **plot_kwargs | {"color": "r", "alpha": 0.3},
            )
    ax.set_ymargin(0)
    ax.set_xlabel("SD (microvolts)")
    # ax.set_ylabel("channel number")
    ax.set_title(f"noise on {timeseries.electrodes.description}")
    fig = ax.get_figure()
    assert fig is not None
    return fig


def _plot_ephys_image(
    timeseries: pynwb.TimeSeries,
    interval: utils.Interval | None = None,
    median_subtraction: bool = True,
    offset_correction: bool = True,
    ax: matplotlib.axes.Axes | None = None,
    **imshow_kwargs,
) -> plt.Figure:
    timestamps = _get_timestamps(timeseries)
    if interval is None:
        interval = ((t := np.ceil(timestamps)[0]), t + 1)
    t0, t1 = npc_sessions.parse_intervals(interval)[0]
    s0, s1 = np.searchsorted(timestamps, (t0, t1))
    if s0 == s1:
        raise ValueError(
            f"{interval=} is out of bounds ({timestamps[0]=}, {timestamps[-1]=})"
        )
    samples = np.arange(s0, s1)
    data = timeseries.data[samples, :] * timeseries.conversion
    if offset_correction:
        data = data - np.nanmedian(data, axis=0)
    if median_subtraction:
        data = (data.T - np.nanmedian(data, axis=1)).T

    if ax is None:
        ax = plt.subplot()

    imshow_kwargs.setdefault("vmin", -(vrange := np.nanstd(data) * 3))
    imshow_kwargs.setdefault("vmax", vrange)
    imshow_kwargs.setdefault("cmap", "bwr")
    imshow_kwargs.setdefault("interpolation", "none")

    ax.imshow(
        data.T,
        aspect=1 / data.shape[1],  # assumes`extent` provided with seconds
        extent=(t0, t1, data.shape[1], 0),
        **imshow_kwargs,
    )
    ax.invert_yaxis()
    ax.set_ylabel("channel number")
    ax.set_xlabel("seconds")
    fig = ax.get_figure()
    assert fig is not None
    return fig


def _plot_session_ephys_noise(
    session: npc_sessions.DynamicRoutingSession,
    lfp: bool = False,
    interval: utils.Interval = None,
    median_subtraction: bool = True,
    offset_correction: bool = True,
    **plot_kwargs,
) -> plt.Figure:
    if lfp:
        container = session._raw_lfp
    else:
        container = session._raw_ap
    fig, _ = plt.subplots(1, len(container.electrical_series), sharex=True, sharey=True)
    for idx, (label, timeseries) in enumerate(container.electrical_series.items()):
        ax = fig.axes[idx]
        _plot_ephys_noise(
            timeseries,
            ax=ax,
            interval=interval,
            median_subtraction=median_subtraction,
            offset_correction=offset_correction,
            **plot_kwargs,
        )
        ax.set_title(label, fontsize=8)
        if idx > 0:
            ax.yaxis.set_visible(False)

        if idx != round(len(fig.axes) / 2):
            ax.xaxis.set_visible(False)

    fig.suptitle(
        f'noise on channels with {"LFP" if lfp else "AP"} data (red: med subtracted)\n{session.session_id}',
        fontsize=10,
    )
    return fig


def plot_raw_ephys_segments(
    session: npc_sessions.DynamicRoutingSession,
    lfp: bool = False,
    interval: utils.Interval = None,
    median_subtraction: bool = True,
    probe_letter: str | npc_session.ProbeRecord | None = None,
    **imshow_kwargs,
) -> tuple[plt.Figure, ...] | None:
    if not session.is_ephys:
        return None
    if lfp:
        container = session._raw_lfp
    else:
        container = session._raw_ap
    start_times = (1, 100, -10)
    figures = []
    for device, timeseries in container.electrical_series.items():
        if probe_letter is not None:
            if npc_session.ProbeRecord(probe_letter) != npc_session.ProbeRecord(device):
                continue
        fig, _ = plt.subplots(1, len(start_times), sharey=True)
        for idx, start_time in enumerate(start_times):
            ax = fig.axes[idx]
            duration = 0.3
            if interval is None:
                if timeseries.timestamps is not None:
                    if start_time > 0:
                        t0 = timeseries.timestamps[0] + start_time
                    else:
                        t0 = timeseries.timestamps[-1] + start_time
                else:
                    if start_time > 0:
                        t0 = timeseries.starting_time + start_time
                    else:
                        t0 = (
                            timeseries.starting_time
                            + (timeseries.data.shape[0] / timeseries.rate)
                            + start_time
                        )
                temp_interval = (t0, t0 + duration)
            print(temp_interval)
            _plot_ephys_image(
                timeseries,
                ax=ax,
                interval=temp_interval,
                median_subtraction=median_subtraction,
                **imshow_kwargs,
            )
            if idx > 0:
                ax.yaxis.set_visible(False)
        fig.suptitle(
            f'raw {"LFP" if lfp else "AP"} data {device}\n{median_subtraction=}\n{session.session_id}',
            fontsize=10,
        )
        figures.append(fig)
    return tuple(figures)


def plot_raw_ap_vs_surface(
    session: npc_sessions.DynamicRoutingSession | pynwb.NWBFile,
    probe_letter: str | npc_session.ProbeRecord | None = None,
) -> tuple[plt.Figure, ...] | None:
    if not session.is_surface_channels:
        return None
    time_window = 0.5

    figs = []
    for probe in session._raw_ap.electrical_series.keys():
        if probe_letter is not None and npc_session.ProbeRecord(
            probe
        ) != npc_session.ProbeRecord(probe_letter):
            continue
        n_samples = int(time_window * _get_rate(session._raw_ap[probe]))
        offset_corrected = session._raw_ap[probe].data[-n_samples:, :] - np.median(
            session._raw_ap[probe].data[-n_samples:, :], axis=0
        )
        car = (offset_corrected.T - np.median(offset_corrected, axis=1)).T

        if (
            session.is_surface_channels
            and probe in session.surface_recording._raw_ap.fields["electrical_series"]
        ):
            n_samples = int(
                time_window * _get_rate(session.surface_recording._raw_ap[probe])
            )
            offset_corrected_surface = session.surface_recording._raw_ap[probe].data[
                -n_samples:, :
            ] - np.median(
                session.surface_recording._raw_ap[probe].data[-n_samples:, :], axis=0
            )
            car_surface = (
                offset_corrected_surface.T - np.median(offset_corrected_surface, axis=1)
            ).T
            surface_channel_recording = True
        else:
            surface_channel_recording = False

        range = np.nanstd(car.flatten()) * 3

        fig, ax = plt.subplots(1, 2, figsize=(15, 8))

        ax[0].imshow(
            car.T,
            aspect="auto",
            interpolation="none",
            cmap="bwr",
            vmin=-range,
            vmax=range,
        )
        ax[0].invert_yaxis()
        ax[0].set_title(
            "deep channels (last " + str(time_window) + " sec of recording)"
        )
        ax[0].set_ylabel("channel number")
        ax[0].set_xlabel("samples")

        if surface_channel_recording:
            ax[1].imshow(
                car_surface.T,
                aspect="auto",
                interpolation="none",
                cmap="bwr",
                vmin=-range,
                vmax=range,
            )

        ax[1].invert_yaxis()
        ax[1].set_title(
            "surface channels (first " + str(time_window) + " sec of recording)"
        )
        ax[1].set_xlabel("samples")

        fig.suptitle(session.session_id + " " + probe)

        figs.append(fig)

    return tuple(figs)


def get_optotagging_params(optotagging_trials: pd.DataFrame) -> dict[str, list]:
    optotagging_params = {
        c: sorted(set(optotagging_trials[c]))
        for c in optotagging_trials.columns
        if not any(c.endswith(n) for n in ("_time", "_index"))
    }
    if any(v for v in optotagging_params.get("location", [])):
        del optotagging_params["bregma_x"]
        del optotagging_params["bregma_y"]
    return optotagging_params


# adapted from nwb_validation_optotagging.py
# https://github.com/AllenInstitute/np_pipeline_qc/blob/main/src/np_pipeline_qc/legacy/nwb_validation_optotagging.py


def plot_optotagging(
    session: npc_sessions.DynamicRoutingSession | pynwb.NWBFile,
    combine_locations: bool = True,
    combine_probes: bool = False,
) -> tuple[plt.Figure, ...] | None:
    if isinstance(session, npc_sessions.DynamicRoutingSession) and not session.is_sorted:
        return None
    try:
        opto_trials = session.intervals["optotagging_trials"][:]
    except KeyError:
        return None
    if "duration" not in opto_trials and "nominal_duration" in opto_trials:
        # npc_sessions renamed `duration` -> `nominal_duration`
        opto_trials = opto_trials.assign(duration=opto_trials["nominal_duration"])
    # laser onset: `stim_start_time` (newer npc_sessions; `start_time` is the trial start)
    onset_col = "stim_start_time" if "stim_start_time" in opto_trials else "start_time"
    opto_trials = opto_trials[opto_trials[onset_col].notna()]
    electrodes = session.electrodes[:]
    units = session.units[:]
    good_unit_filter = (
        (units["snr"] > 1)
        & (units["isi_violations_ratio"] < 1)
        & (units["firing_rate"] > 0.1)
    )
    units = units.loc[good_unit_filter]
    units.drop(columns="group_name", errors="ignore", inplace=True)
    units_electrodes = units.merge(
        electrodes[["rel_x", "rel_y", "channel", "group_name"]],
        left_on=["electrode_group_name", "peak_channel"],
        right_on=["group_name", "channel"],
    ).drop(columns=["channel", "group_name"])

    durations = sorted(opto_trials.duration.unique())
    powers = sorted(opto_trials.power.unique())
    probes = sorted(units.electrode_group_name.unique())
    locations = sorted(opto_trials.location.unique())

    locations_are_probes = all(loc in probes for loc in locations)

    figs = []
    for location in (
        (None,) if (combine_locations or locations_are_probes) else locations
    ):
        for probe in probes:

            if not combine_probes:
                filtered_units = units_electrodes.query(
                    f"electrode_group_name == {probe!r}"
                )
            else:
                filtered_units = units_electrodes

            fig, axes = plt.subplots(len(powers), len(durations))
            fig.set_size_inches([1 + 6 * len(durations), 1 + 2 * len(powers)])
            title_text = f"{session.session_id} | {session.subject.genotype}"
            save_suffix = f"{session.session_id}"
            if location and not combine_locations:
                title_text = f"{title_text}\n{location}"
                save_suffix = f"{location}_{save_suffix}"
            else:
                title_text = f"{title_text}\npooled: {locations!r}"
            if not combine_probes:
                title_text = f"{title_text}\n{probe}"
                save_suffix = f"{probe}_{save_suffix}"
            else:
                title_text = f"{title_text}\npooled: {probes!r}"
            fig.suptitle(title_text)

            for idur, duration in enumerate(durations):
                for il, power in enumerate(powers):
                    filtered_trials = opto_trials.query(
                        f"duration == {duration!r} & power == {power!r}"
                    )
                    if not combine_locations:
                        filtered_trials = filtered_trials.query(
                            f"location == {location if location else probe!r}"
                        )
                    start_times = filtered_trials[onset_col].values

                    bin_size = 0.001
                    window_dur = 5 * duration * round(np.log10(1 / duration))
                    baseline_dur = (window_dur - duration) / 2
                    convolution_kernel = max(duration / 10, 2 * bin_size)
                    all_resp = []
                    for _iu, unit in filtered_units.sort_values("rel_y").iterrows():
                        sts = np.array(unit["spike_times"])
                        resp = makePSTH_numba(
                            sts,
                            start_times - baseline_dur,
                            window_dur,
                            binSize=bin_size,
                            convolution_kernel=convolution_kernel,
                        )[0]
                        resp = resp - np.mean(resp[: int(baseline_dur / bin_size) - 1])
                        all_resp.append(resp)

                    t = (np.arange(0, window_dur, bin_size) - baseline_dur) / bin_size
                    all_resp = np.array(all_resp)
                    min_clim_val = -5
                    max_clim_val = 50
                    norm = matplotlib.colors.TwoSlopeNorm(
                        vmin=min_clim_val,
                        vcenter=(min_clim_val + max_clim_val) / 2,
                        vmax=max_clim_val,
                    )
                    if len(powers) == 1 and len(durations) == 1:
                        ax = axes
                    elif len(powers) == 1:
                        ax = axes[idur]
                    elif len(durations) == 1:
                        ax = axes[il]
                    else:
                        ax = axes[il][idur]
                    fig.sca(ax)
                    _ = plt.pcolormesh(
                        t,
                        np.arange(all_resp.shape[0]),
                        all_resp,
                        cmap="viridis",
                        norm=norm,
                    )
                    ax.set_xmargin(0)

                    ax.set_aspect(
                        0.25 * window_dur * 1000 / 300
                    )  # 300 units in Y == 1/3 time in X (remember X is in milliseconds)
                    ax.set_ylabel(
                        f"units [ch{filtered_units.peak_channel.min()}-{filtered_units.peak_channel.max()}]"
                    )
                    if il != len(powers) - 1:
                        ax.set_xticklabels([])
                    else:
                        ax.set_xlabel("milliseconds")
                    for marker_position in (0, duration / bin_size):
                        ax.annotate(
                            "",
                            xy=(marker_position, all_resp.shape[0]),
                            xycoords="data",
                            xytext=(marker_position, all_resp.shape[0] + 0.5),
                            textcoords="data",
                            arrowprops={
                                "arrowstyle": "simple",
                                "color": "black",
                                "lw": 0,
                            },
                        )
                    ax.set_title(f"{power = :.1f}", y=1.05)
            figs.append(fig)
            if combine_probes:
                break
        if combine_locations:
            break
    return tuple(figs)


def plot_probe_yield(
    session: npc_sessions.DynamicRoutingSession,
    probe_letter: str | npc_session.ProbeRecord | None = None,
) -> plt.Figure:
    del probe_letter  # unused  - just allows functools.partial application
    if not session.is_sorted:
        return None
    units = session.units[:]
    good_unit_filter = (
        (units["amplitude_cutoff"] < 0.1)
        & (units["isi_violations_ratio"] < 0.5)
        & (units["presence_ratio"] > 0.95)
    )
    counts = []
    for probe in sorted(units["electrode_group_name"].unique()):
        probe_filter = units["electrode_group_name"] == probe
        probe_units = units.loc[probe_filter]
        good_units = units.loc[good_unit_filter & probe_filter]
        counts.append(
            {
                "probe": probe.removeprefix("probe"),
                "good": len(good_units),
                "bad": len(probe_units) - len(good_units),
            }
        )

    ax = pd.DataFrame.from_records(counts).plot.bar(
        x="probe",
        ylabel="units",
        stacked=True,
        color={"bad": "grey", "good": "green"},
        width=0.5,
    )
    ax.set_title(
        f"unit yield (total={len(units)})\namplitude_cutoff < 0.1 | isi_violations_ratio < 0.5 | presence_ratio > 0.95\n{session.id}",
        fontsize=8,
    )
    ax.set_aspect(1 / 100)
    fig = plt.gcf()
    fig.set_size_inches(5, 4)
    return fig


def _get_unit_denisty_per_channel(
    unit_channel_counts: npt.NDArray[np.int64], num_channels: int = 384
) -> npt.NDArray[np.int64]:
    unit_channels = unit_channel_counts[:, 0].tolist()
    unit_denisty_values = []

    for i in range(num_channels):
        if i in unit_channels:
            index = unit_channels.index(i)
            unit_denisty_values.append([i, unit_channel_counts[index, 1]])
        else:
            unit_denisty_values.append([i, 0])

    unit_denisty_values_array = np.array(unit_denisty_values)
    return unit_denisty_values_array

def _plot_structure_areas_ccb(
    electrodes_probe: pd.DataFrame,
    y_positions: list,
    ax: matplotlib.axes.Axes,
    ccfAreas,
    num_channels: int = 384,
    unit_density_offset: int = UNIT_DENSITY_OFFSET,
    use_median_for_text: bool = True,
):

    xlim = ax.get_xlim()
    ccfAreas_y_mapping = [[area[-1], (y-UNIT_DENSITY_OFFSET-CCF_AREAS_OFFSET)*MICRONS_PER_PIXEL] for y, area in ccfAreas.items()]
    all_areas = np.unique([a[0] for a in ccfAreas_y_mapping])

    area_to_y = {area: [] for area in all_areas}
    for area, y in ccfAreas_y_mapping:
        unique_ys = [a[1] for a in ccfAreas_y_mapping if a[0] == area]
        area_to_y[area] = [np.min(unique_ys), np.max(unique_ys)]

    for ia, (area, (y_min, y_max)) in enumerate(area_to_y.items()):
        if area in STRUCTURE_TREE["acronym"].values:
            color = STRUCTURE_TREE[STRUCTURE_TREE["acronym"] == area][
                            "color_hex_triplet"
                        ].values[0]
        else:
            continue

        if y_min > 6000:
            continue
        ax.axhspan(y_min, y_max, xmin = 0.75 , xmax=1, color=f"#{color}", alpha=1)
        ax.text(
            xlim[1],
            (y_min + y_max) / 2,
            s=area,
            color=f"#{color}",
            fontweight="bold",
        )

def _plot_structure_areas(
    electrodes_probe: pd.DataFrame,
    y_positions: list,
    ax: matplotlib.axes.Axes,
    ccfAreas,
    num_channels: int = 384,
    unit_density_offset: int = UNIT_DENSITY_OFFSET,
    use_median_for_text: bool = True,
) -> tuple[str, ...]:
    color = "000000"
    structures_seen = {}
    structure_positions = {}

    for i in range(num_channels - 1, -1, -1):
        structure = electrodes_probe[electrodes_probe["channel"] == i][
            "structure"
        ].values[0]
        if structure not in structures_seen:
            if structure != "out of brain":
                if structure == "undefined":
                    color = "000000"
                else:
                    color = STRUCTURE_TREE[STRUCTURE_TREE["acronym"] == structure][
                        "color_hex_triplet"
                    ].values[0]

            matplotlib.patches.Patch(color=f"#{color}", label=structure)
            # legend.append(patch)
            structures_seen[structure] = color
            structure_positions[structure] = [
                (
                    ax.get_xlim()[1] - 0.0007,
                    (y_positions[i] - unit_density_offset) * MICRONS_PER_PIXEL,
                )
            ]
        else:
            color = structures_seen[structure]
            structure_positions[structure].append(
                (
                    ax.get_xlim()[1] - 0.0007,
                    (y_positions[i] - unit_density_offset) * MICRONS_PER_PIXEL,
                )
            )

        rect = matplotlib.patches.Rectangle(
            (
                ax.get_xlim()[1] - 0.0007,
                (y_positions[i] - unit_density_offset) * MICRONS_PER_PIXEL,
            ),
            width=0.0005,
            height=0.0005,
            color=f"#{color}",
        )
        ax.add_patch(rect)

    # ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1, 0.5))
    for structure in structure_positions:
        y_structure_position = np.array(
            [pos[1] for pos in structure_positions[structure]]
        )
        if use_median_for_text:
            text_position = np.median(y_structure_position)
        else:
            text_position = y_structure_position[0]

        ax.text(
            ax.get_xlim()[1],
            text_position,
            s=structure,
            color=f"#{structures_seen[structure]}",
            fontweight="bold",
        )

    return tuple(structure_positions.keys())


def _plot_ephys_noise_with_unit_density_areas(
    session: npc_sessions.DynamicRoutingSession,
    probe: str,
    num_channels: int = 384,
    lfp_correlation: npt.NDArray | None = None
) -> plt.Figure:

    # pull relevant paths that have been uploaded from the gui
    image_path = (
        upath.UPath(
            "s3://aind-scratch-data/arjun.sridhar/tissuecyte_cloud_processed/slice_images"
        )
        / f"{session.info.subject}"
        / f"Probe_{probe[-1]}{session.info.experiment_day}_slice.png"
    )
    anchors_path = (
        upath.UPath(
            "s3://aind-scratch-data/arjun.sridhar/tissuecyte_cloud_processed/alignment_anchors"
        )
        / f"{session.info.subject}"
        / f"Probe_{probe[-1]}{session.info.experiment_day}_anchors.pickle"
    )

    # the GUI's spike-correlation image: `_corr_full` (whole session) is missing for some
    # probes (e.g. 644866_2023-02-08 B-D,F; 674562_2023-10-02 B-F), which have only `_corr`
    # and `_corr_task` - use the first available. Only needed if no LFP correlation is given
    correlation_plot_dir = (
        upath.UPath(
            "s3://aind-scratch-data/arjun.sridhar/tissuecyte_cloud_processed/correlation_plots"
        )
        / f"{session.info.subject}"
    )
    correlation_plot_path = next(
        (
            path
            for suffix in ("corr_full", "corr", "corr_task")
            if (path := correlation_plot_dir / f"{probe[-1]}{session.info.experiment_day}_{suffix}.pickle").exists()
        ),
        None,
    )

    ccfAreas_path = (
        upath.UPath(
            "s3://aind-scratch-data/arjun.sridhar/tissuecyte_cloud_processed/slice_images"
        )
        / f"{session.info.subject}"
        / f"Probe_{probe[-1]}{session.info.experiment_day}_areas.pickle"
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"No slice images for session {session.id} and probe {probe}"
        )

    if not anchors_path.exists():
        raise FileNotFoundError(
            f"No alignments for session {session.id} and probe {probe}"
        )

    if lfp_correlation is None and correlation_plot_path is None:
        raise FileNotFoundError(
            f"No correlation plot for session {session.id} and probe {probe}"
        )

    if not ccfAreas_path.exists():
        raise FileNotFoundError(
            f"No CCF areas for session {session.id} and probe {probe}"
        )

    with io.BytesIO(image_path.read_bytes()) as f:
        image = Image.open(f)
        enhancer = ImageEnhance.Brightness(image)
        brightened_image = enhancer.enhance(BRIGHTNESS_FACTOR)
        slice_image = np.array(brightened_image)

    # read data - pickle file is poor but such is life
    correlation_plot_data = (
        pd.read_pickle(io.BytesIO(correlation_plot_path.read_bytes()))["img"]
        if lfp_correlation is None
        else None
    )
    anchors = pd.read_pickle(io.BytesIO(anchors_path.read_bytes()))
    unit_density_points_gui = np.array(anchors[0])
    ccfAreas = pd.read_pickle(io.BytesIO(ccfAreas_path.read_bytes()))
    y_positions_gui = [point[1] for point in unit_density_points_gui]
    main_positions_gui = list(y_positions_gui)  # channels the GUI positioned (anchors are among these)

    # Deep insertions aligned in the GUI with the main bank only (its inputs had 384 channels,
    # e.g. 713655_2024-08-07 probeA): place the upper bank (surface recording, channels
    # 384-767) on the track above channel 383, continuing the spacing of the alignment's top
    # segment - as the GUI does for main-bank channels above the top anchor. The CCF areas
    # cover the whole track, so upper-bank units and noise can be compared with them to check
    # the main-bank alignment. These positions are not part of the alignment (the NWB has no
    # CCF labels for upper-bank channels).
    upper_bank_continued = _has_surface_channels(session, probe) and len(main_positions_gui) == 384
    if upper_bank_continued:
        anchor_channels = [main_positions_gui.index(a) for a in anchors[3] if a in main_positions_gui]
        top_anchor = max(anchor_channels, default=0)
        ref = top_anchor if top_anchor <= 363 else 300  # a reference channel in the top segment
        spacing = (main_positions_gui[ref] - main_positions_gui[383]) / (383 - ref)  # px per channel
        upper_positions = main_positions_gui[383] - spacing * np.arange(1, 385)
        unit_density_points_gui = np.vstack(
            (unit_density_points_gui[:, :2], np.column_stack((np.zeros(384), upper_positions)))
        )
        y_positions_gui = main_positions_gui + upper_positions.tolist()

    # The alignment GUI may or may not include surface channels (384-767) independently of
    # whether this probe was recorded at surface channels: use them only if both have them.
    # Probes skipped in the surface recording (e.g. the bank didn't switch, so it recorded
    # the tip bank again: 699847_2024-04-16 probeB) are plotted without surface channels
    use_surface = _has_surface_channels(session, probe) and len(y_positions_gui) > 384
    num_channels = 384 * 2 if use_surface else 384
    if lfp_correlation is not None and lfp_correlation.shape[0] > num_channels:
        # main block is bottom-left in `_get_lfp_corr_surface_with_main`
        lfp_correlation = lfp_correlation[-num_channels:, :num_channels]

    # Here, we are recreating the unit denisty directly from the sorted data
    electrodes = session.electrodes[:]
    units = session.units[:]
    if use_surface:
        surface_units = session.surface_recording.units[:]
        units = pd.concat((surface_units, units,), axis=0)

    units = units[units['decoder_label']!='noise'] #only include non-noise units in unit density plot
    units_probe = units[units["electrode_group_name"] == probe]
    electrodes_probe = electrodes[electrodes["group_name"] == probe]
    peak_channel = units_probe["peak_channel"]

    unit_channel_counts = (
        peak_channel.value_counts().sort_index().reset_index().to_numpy()
    )
    unit_denisty_values_from_spike_sorting = _get_unit_denisty_per_channel(unit_channel_counts, num_channels=num_channels)

    timeseries_probe = session._raw_ap.electrical_series[probe]
    surface_timeseries_probe = None
    if use_surface and probe in session.surface_recording._raw_ap.fields["electrical_series"]:
        surface_timeseries_probe = session.surface_recording._raw_ap.electrical_series[probe]

    kernel_size = 10
    conv = np.ones(kernel_size) / kernel_size

    smoothed = np.convolve(unit_denisty_values_from_spike_sorting[:, 1], conv, mode="same") / 1000

    # y-limits must contain the whole probe as placed by the alignment GUI: the top channel
    # can be anywhere (e.g. ~35 um in 759434 probeB day 1, negative for some probes), so
    # fixed limits truncated the top of the probe
    channel_depths_um = (
        np.asarray(y_positions_gui[:num_channels]) - UNIT_DENSITY_OFFSET
    ) * MICRONS_PER_PIXEL
    y_margin_um = 100
    y_lims = [
        min(0, float(np.floor((channel_depths_um.min() - y_margin_um) / 100) * 100)),
        max(6000, float(np.ceil((channel_depths_um.max() + y_margin_um) / 100) * 100)),
    ]
    y_ticks = sorted({y_lims[0], 0, y_lims[1]})

    fig = plt.figure(figsize=(12, 6), constrained_layout=True)
    grid_spec = gs.GridSpec(1, 4, figure=fig, width_ratios=[1.5, 0.5, 1, 1])

    # Create subplots using the grid
    ax1 = fig.add_subplot(grid_spec[0])  # First plot (larger)
    ax2 = fig.add_subplot(grid_spec[1])  # Second plot
    ax3 = fig.add_subplot(grid_spec[2])  # Third plot
    ax4 = fig.add_subplot(grid_spec[3])  # Fourth plot


    # anchors that don't coincide with a GUI channel position can't be mapped to a channel
    # (seen in 681532 probeC day 1): drop them so anchors and channels stay paired
    anchor_positions = [a for a in anchors[3] if a in main_positions_gui]
    if len(anchor_positions) < len(anchors[3]):
        logger.warning(
            f"{session.id} {probe}: ignoring alignment anchors not at a channel position: {sorted(set(anchors[3]) - set(anchor_positions))}"
        )
    probe_channel_space = [main_positions_gui.index(anchor) for anchor in anchor_positions] # channel index in probe space


    slice_image_to_plot = slice_image[SLICE_IMAGE_OFFSET:, :]

    # ax4.imshow(slice_image_to_plot, origin='lower', aspect='auto', extent=(0, slice_image_to_plot.shape[1], 0, slice_image_to_plot.shape[0]*10))

    ax4.imshow(slice_image, origin='lower', aspect='auto', extent=(0, slice_image.shape[1], -SLICE_IMAGE_OFFSET*MICRONS_PER_PIXEL, (slice_image.shape[0] - SLICE_IMAGE_OFFSET)*MICRONS_PER_PIXEL))


    _plot_ephys_noise(
        timeseries_probe,
        ax=ax3,
        y_range=(unit_density_points_gui[:, 1][:num_channels] - UNIT_DENSITY_OFFSET)
        * MICRONS_PER_PIXEL,
        surface_timeseries=surface_timeseries_probe,
        num_channels=len(unit_density_points_gui[:, 1][:num_channels]),
    )
    ax3.plot(
        smoothed,
        (unit_density_points_gui[:, 1][:num_channels] - UNIT_DENSITY_OFFSET)
        * MICRONS_PER_PIXEL,
    )

    for position in anchor_positions:
        ax3.axhline(y=(position - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL, c="r")
        ax4.axhline(y=(position - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL, c="r")

    scales_for_plotting = []
    scale_y_bounds = []
    probe_channel_space = sorted(probe_channel_space)[::-1]
    anchor_positions = sorted(anchor_positions)
    for anchor_index, position in enumerate(anchor_positions):
        if anchor_index - 1 >= 0:
            # since we assume 10 micron spacing on the probe, and the image space is 10 microns
            # this can be computed directly, where a pixel is 10 microns. The probe channel space is on the denominator here
            # current formula is scale = (hist_position - hist_position(i - 1)) / (channel - channel(i - 1))
            # so scale is taking number of channels between 2 anchors that have either been stretched or compressed
            # the 1.06 comes from this (sharing a teams thread from Corbett):
            # since the CCF is actually LARGER than in vivo brains, by a factor of... drumroll... 1.06!
            # Thus, I think a value > 1 (or 1.06?) means the channels have been stretched between the 2 anchors and opposite for < 1
            # The IBL gui seemed to be doing a similar thing
            # The above interpreation could be completely wrong so take it with a grain of salt
            scale = np.abs((position - anchor_positions[anchor_index - 1]) \
            / (probe_channel_space[anchor_index] - probe_channel_space[anchor_index - 1]))
            # x pos and y_mid are for displaying
            x_pos = ax3.get_xlim()[0] - 0.08 * (ax3.get_xlim()[1] - ax3.get_xlim()[0])
            y_mid = ((position + anchor_positions[anchor_index - 1]) / 2 - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL
            scale_y_bounds.append((position, anchor_positions[anchor_index - 1]))
            scales_for_plotting.append((scale, x_pos, y_mid))

        # ax3.axhline(y=(position - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL, c="r")
        # ax4.axhline(y=position - UNIT_DENSITY_OFFSET, c="r")

    # get final scale factor and plotting stuff
    # This should be around the same for all of them
    last_scale_factor = np.abs((max(y_positions_gui) - anchor_positions[-1]) \
            / (0 - probe_channel_space[-1]))
    x_pos_last = ax3.get_xlim()[0] - 0.08 * (ax3.get_xlim()[1] - ax3.get_xlim()[0])
    y_mid_last = ((max(unit_density_points_gui[:, 1][:num_channels]) + anchor_positions[-1]) / 2 - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL
    scales_for_plotting.append((last_scale_factor, x_pos_last, y_mid_last))

    import matplotlib.colors as mcolors
    cmap = plt.get_cmap("bwr").copy()
    cmap.set_under("blue")
    cmap.set_over("red")

    norm = mcolors.TwoSlopeNorm(vmin=0.5, vcenter=1.0, vmax=2.0)

    ax3_lims = ax3.get_xlim()
    ax3.set_xlim(ax3_lims[0] - 0.1 * (ax3_lims[1] - ax3_lims[0]), ax3_lims[1])
    for scale, ybounds in zip(scales_for_plotting, scale_y_bounds):
        ax3.axhspan(
            (ybounds[0] - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL,
            (ybounds[1] - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL,
            xmin = 0,
            xmax = 0.1,
            color=cmap(norm(scale[0])),
            alpha=0.3
        )

    for scale_to_plot in scales_for_plotting:
        scale, x_pos, y_mid = scale_to_plot
        # Place the text
        ax3.text(
            ax3.get_xlim()[0],
            y_mid,
            f"{scale:.2f}",
            color='k',
            ha="right",
            va="center",
            fontsize=8,
            fontweight="bold"
        )

    ax4.set_ylim(max(y_positions_gui), 0)
    ax4.yaxis.tick_right()
    ax4.sharey(ax3)
    ax4.set_ylabel('Microns')
    _plot_structure_areas_ccb(electrodes_probe, y_positions_gui, ax3, ccfAreas, num_channels=384) #Seems that surface channel info is not saved by tissuecyte gui

    # ax3.set_ylim(max(y_positions_gui) * MICRONS_PER_PIXEL, 0)
    ax3.set_ylim(y_lims[0], y_lims[1])
    ax3.invert_yaxis()
    ax3.set_yticks(y_ticks)
    ax3.set_title("")
    # ax3.set_ylabel("Microns")
    ax3.set_xlabel("")

    # ax3.set_ylim(max(y_positions_gui) * MICRONS_PER_PIXEL, 0)
    ax2.plot(
        smoothed, (np.arange(len(smoothed))[::-1]) * MICRONS_PER_PIXEL)
    #     unit_density_points_gui[:, 0], (unit_density_points_gui[:, 1] - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL
    # )

    if lfp_correlation is None:
        # the GUI's image covers the channels it was given: main bank only if the upper bank
        # was continued here
        n_img = 384 if upper_bank_continued else len(smoothed)
        ax1.imshow(
            np.flipud(correlation_plot_data),
            # correlation_plot_data,
            extent = [
                0,
                n_img * MICRONS_PER_PIXEL,
                (len(smoothed) - n_img) * MICRONS_PER_PIXEL,
                len(smoothed) * MICRONS_PER_PIXEL
            ],
            # extent=[
            #     0,
            #     num_channels * MICRONS_PER_PIXEL,
            #     (min(unit_density_points_gui[:, 1] - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL),
            #     (max(unit_density_points_gui[:, 1] - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL),
            # ],
            cmap="viridis",
            aspect="auto",
        )
    else:
        ax1.imshow(
            np.flipud(lfp_correlation),
            # lfp_correlation,
            extent = [
                0,
                len(smoothed) * MICRONS_PER_PIXEL,
                0,
                len(smoothed) * MICRONS_PER_PIXEL
            ],
            # extent=[
            #     0,
            #     num_channels * MICRONS_PER_PIXEL,
            #     (unit_density_points_gui[:, 1][0] - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL,
            #     (unit_density_points_gui[:, 1][-1] - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL,
            # ],
            cmap="viridis",
            aspect="auto",
        )

    # plot anchors on correlation image
    for position in probe_channel_space:
        ax1.axhline(y=(len(smoothed) - position) * MICRONS_PER_PIXEL, c="r")
        ax2.axhline(y=(len(smoothed) - position) * MICRONS_PER_PIXEL, c="r")

    ax1.set_axis_off()
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.sharey(ax2)

    ax2.set_xticks([])
    ax2.set_aspect("auto")
    # ax2.set_ylim(max(y_positions_gui) * MICRONS_PER_PIXEL, 0)
    ax2.invert_yaxis()
    ax2.set_yticks([])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["left"].set_visible(False)


    title = f"CCF aligned with unit density (blue) and raw ephys noise (black/red)\n{probe} | {_insertion_type(session, probe)}"
    if upper_bank_continued:
        # boundary between main and upper bank
        boundary_um = (main_positions_gui[383] - spacing / 2 - UNIT_DENSITY_OFFSET) * MICRONS_PER_PIXEL
        for ax in (ax3, ax4):
            ax.axhline(boundary_um, c="m", ls="--", lw=1)
        ax3.text(0.02, boundary_um, "upper bank (not in alignment)", color="m", fontsize=7,
                 va="bottom", transform=ax3.get_yaxis_transform())
        for ax in (ax1, ax2):
            ax.axhline((len(smoothed) - 384) * MICRONS_PER_PIXEL, c="m", ls="--", lw=1)
        title += "\nupper bank: aligned with main bank only - spacing continued from the top alignment segment"
    ax3.set_title(title)

    return fig


def _has_surface_channels(session: npc_sessions.DynamicRoutingSession, probe: str) -> bool:
    """The probe has a usable surface channel recording (not skipped by npc_sessions, e.g.
    because its channel bank didn't switch)"""
    if not session.is_surface_channels:
        return False
    return npc_session.ProbeRecord(probe) in session.probe_letters_with_surface_channel_recording


def _surface_recording_skipped(session: npc_sessions.DynamicRoutingSession, probe: str) -> bool:
    """The probe was recorded at surface channels, but the surface recording is skipped via
    tracked_sessions.yaml `surface_recording_probe_letters_to_skip` (probe not inserted deep, or
    the bank didn't switch so it repeats the tip bank: 668755_2023-08-28 probeD)"""
    if not session.is_surface_channels:
        return False
    letters = (
        getattr(session, "surface_recording_probe_letters_to_skip", None)
        or getattr(session, "_surface_recording_probe_letters_to_skip", None)
        or ""
    )
    return npc_session.ProbeRecord(probe) in {npc_session.ProbeRecord(letter) for letter in letters}


def _insertion_type(session: npc_sessions.DynamicRoutingSession, probe: str) -> str:
    if _has_surface_channels(session, probe):
        return "deep insertion"
    if _surface_recording_skipped(session, probe):
        # the skip list covers probes not inserted deep (nothing to record at the surface) and
        # deep insertions whose bank didn't switch - the reason isn't available here
        return "main bank only: surface recording skipped for this probe (not deep, or bank didn't switch)"
    return "regular insertion"


IBL_HISTOLOGY_IMAGE = "Ex_488_Em_525.nrrd"
IBL_LFP_CORRELATION_BAND = "theta"
IBL_SLICE_HALF_WIDTH_UM = 1000


class IBLAlignment:
    """IBL alignment GUI output for one probe insertion, plus the preprocessed data the GUI
    displays (from the subject's `SmartSPIM_<subject>_..._preprocessed_...` asset, tagged `ibl`).

    Coordinates: 'channel_results' xyz and the asset's xyz picks are in the mouse's histology
    image space (RAS, um); the histology volumes' nrrd headers map LPS mm to voxels.
    """

    def __init__(self, session_id: str, aind_session_id: str, probe: str, annotation: dict, asset_id: str | None) -> None:
        self.session_id = session_id
        self.aind_session_id = aind_session_id
        self.probe = probe  # e.g. probeA
        self.annotation = annotation
        self.asset_id = asset_id

        channel_results = annotation["channel_results"]
        channels = sorted(channel_results, key=lambda k: int(k.rsplit("_", 1)[-1]))
        self.channel_numbers = np.array([int(k.rsplit("_", 1)[-1]) for k in channels])
        self.axial = np.array([channel_results[k]["axial"] for k in channels], dtype=float)
        self.regions = [channel_results[k].get("brain_region") or "void" for k in channels]
        self.xyz = np.array(
            [[channel_results[k][c] for c in "xyz"] for k in channels], dtype=float
        )
        self.rows = np.unique(self.axial)
        self.row_xyz = np.array([self.xyz[self.axial == r].mean(axis=0) for r in self.rows])
        self.alignment_time = max(annotation["previous_alignments"])
        self.feature, self.track = (
            np.asarray(a, dtype=float) * 1e6
            for a in annotation["previous_alignments"][self.alignment_time]
        )

    @property
    def scales(self) -> npt.NDArray:
        """channel spacing on the histology track / spacing on the probe, between anchors"""
        return np.diff(self.track) / np.diff(self.feature)

    @property
    def _probe_dir(self) -> str:
        subject = self.session_id.split("_")[0]
        return f"{subject}/{self.aind_session_id}/Probe{self.probe[-1]}"

    def read_asset_file(self, path: str) -> bytes:
        import requests

        if self.asset_id is None:
            raise FileNotFoundError(f"No IBL preprocessed asset for {self.session_id}")
        client = npc_lims.get_codeocean_client()
        url = client.data_assets.get_data_asset_file_download_url(self.asset_id, path).url
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        return response.content

    def get_lfp_correlation(self, band: str = IBL_LFP_CORRELATION_BAND) -> npt.NDArray:
        """channel x channel, in channel order (rows of band_corr/row_channels.json)"""
        data = self.read_asset_file(f"{self._probe_dir}/band_corr/{band}_mean_corr.npy")
        return np.load(io.BytesIO(data))

    def get_ap_rms_uv(self) -> npt.NDArray:
        """median over time of the AP band RMS per channel, in uV"""
        data = self.read_asset_file(f"{self._probe_dir}/_iblqc_ephysTimeRmsAP.rms.npy")
        return np.median(np.load(io.BytesIO(data)), axis=0) * 1e6

    def get_xyz_picks(self) -> npt.NDArray:
        import json

        data = self.read_asset_file(f"{self._probe_dir}/xyz_picks_image_space.json")
        return np.array(json.loads(data)["xyz_picks"], dtype=float)

    def position(self, y: npt.NDArray) -> npt.NDArray:
        """image-space xyz (um) for distances from the probe tip (um), following the aligned
        channel positions, and extending in a straight line beyond the probe"""
        y = np.asarray(y, dtype=float)
        idx = np.interp(y, self.rows, np.arange(len(self.rows)))
        xyz = np.array(
            [np.interp(idx, np.arange(len(self.rows)), self.row_xyz[:, i]) for i in range(3)]
        ).T
        tip, top = self.row_xyz[0], self.row_xyz[-1]
        direction = (top - tip) / np.linalg.norm(top - tip)
        below, above = y < self.rows[0], y > self.rows[-1]
        xyz[below] = tip + np.outer(y[below] - self.rows[0], direction)
        xyz[above] = top + np.outer(y[above] - self.rows[-1], direction)
        return xyz

    def brain_surface_y(self) -> float | None:
        """distance from the tip (um) of the most superficial track pick, which marks the
        brain surface"""
        try:
            picks = self.get_xyz_picks()
        except Exception as exc:
            logger.warning(f"{self.session_id} {self.probe}: no xyz picks: {exc!r}")
            return None
        tip, top = self.row_xyz[0], self.row_xyz[-1]
        direction = (top - tip) / np.linalg.norm(top - tip)
        return float(self.rows[-1] + np.max((picks - top) @ direction))

    def get_histology_slice(
        self, ys: npt.NDArray, half_width_um: float = IBL_SLICE_HALF_WIDTH_UM, step_um: float = 10
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """histology sampled on a plane containing the probe, along `ys` (um from tip):
        returns (image [len(ys), len(ws)], ws: offsets from the track in um)"""
        import scipy.ndimage

        if self.asset_id is None:
            raise FileNotFoundError(f"No IBL preprocessed asset for {self.session_id}")
        volume, header = _get_ibl_histology_volume(self.asset_id, self.session_id.split("_")[0])
        tip, top = self.row_xyz[0], self.row_xyz[-1]
        direction = (top - tip) / np.linalg.norm(top - tip)
        # in-plane axis: ML (or AP for probes running along ML), orthogonal to the track
        for axis in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
            u = axis - (axis @ direction) * direction
            if np.linalg.norm(u) > 0.2:
                break
        u /= np.linalg.norm(u)
        ws = np.arange(-half_width_um, half_width_um + step_um, step_um)
        points = self.position(ys)[:, None, :] + ws[None, :, None] * u  # RAS um
        lps_mm = points.reshape(-1, 3) / 1000 * np.array([-1, -1, 1])
        directions = np.asarray(header["space directions"], dtype=float)
        origin = np.asarray(header.get("space origin", np.zeros(3)), dtype=float)
        ijk = np.linalg.solve(directions.T, (lps_mm - origin).T)
        image = scipy.ndimage.map_coordinates(volume.astype(np.float32), ijk, order=1, cval=0)
        return image.reshape(len(ys), len(ws)), ws


@functools.lru_cache(maxsize=1)
def _get_ibl_histology_volume(asset_id: str, subject: str) -> tuple[npt.NDArray, dict]:
    """cached: shared by all probes of a subject"""
    import requests

    client = npc_lims.get_codeocean_client()
    path = f"{subject}/image_space_histology/{IBL_HISTOLOGY_IMAGE}"
    url = client.data_assets.get_data_asset_file_download_url(asset_id, path).url
    response = requests.get(url, timeout=300)
    response.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".nrrd") as f:
        f.write(response.content)
        f.flush()
        return nrrd.read(f.name)


@functools.cache
def _get_ibl_preprocessed_asset_id(subject: str) -> str | None:
    """latest `SmartSPIM_<subject>_..._preprocessed_...` asset (IBL app input)"""
    from codeocean.data_asset import DataAssetSearchParams

    client = npc_lims.get_codeocean_client()
    assets = [
        a
        for a in client.data_assets.search_data_assets_iterator(
            DataAssetSearchParams(query=f"tag:{subject} tag:preprocessed", limit=100)
        )
        if "ibl" in a.tags and "_preprocessed_" in a.name and subject in a.name
    ]
    if not assets:
        return None
    return max(assets, key=lambda a: a.created).id


def get_ibl_alignments(session_id: str) -> dict[str, IBLAlignment]:
    """Latest IBL alignment GUI output for each probe in a session (from DocDB), keyed by
    probe name (e.g. 'probeA'). Empty if the session has no IBL alignments."""
    subject, date = str(npc_session.SessionRecord(session_id)).split("_")[:2]
    aind_sessions = aind_session.get_sessions(subject, date)
    if not aind_sessions:
        return {}
    aind_session_id = aind_sessions[0].id
    try:
        annotations = aind_session.ecephys.get_latest_ibl_annotations(aind_session_id)
    except KeyError:
        return {}
    asset_id = _get_ibl_preprocessed_asset_id(subject)
    if asset_id is None:
        logger.warning(f"{session_id}: no IBL preprocessed asset found for {subject}")
    alignments = {}
    for name, annotation in annotations.items():
        probe = name.replace("Probe", "probe").split("_")[0]  # ProbeA_0 -> probeA
        alignments[probe] = IBLAlignment(
            str(npc_session.SessionRecord(session_id)), aind_session_id, probe, annotation, asset_id
        )
    return alignments


def _plot_ibl_aligned_ephys(
    session: npc_sessions.DynamicRoutingSession,
    probe: str,
    alignment: IBLAlignment,
) -> plt.Figure:
    """IBL-alignment equivalent of `_plot_ephys_noise_with_unit_density_areas`.

    All panels share one y-axis: distance from the probe tip (um), tip at the bottom.
    - LFP correlation and AP-band RMS: from the IBL preprocessed asset (what the IBL GUI shows)
    - unit density: non-noise units in the NWB units table
    - CCF areas: regions the IBL alignment assigned to each channel
    - histology: the mouse's registered SmartSPIM image, sampled on a plane through the aligned
      channel positions (so it is warped into probe coordinates by the alignment)

    The alignment maps probe positions (`feature`, from the tip) onto the histology track
    (`track`): between neighbouring anchors (red), channel spacing along the track is scaled by
    diff(track) / diff(feature). That scale is shown on the left of the areas panel (>1:
    stretched, <1: compressed). The outermost anchors are sentinels beyond the probe.
    """
    axial, rows = alignment.axial, alignment.rows
    probe_top = axial.max() + 20
    surface_y = alignment.brain_surface_y()
    y_max = max(probe_top, surface_y or 0) + 200
    y_lims = (-200, y_max)

    # unit density per row of channels (2 channels per row)
    units = session.units[:]
    if len(alignment.channel_numbers) > NUM_CHANNELS and _has_surface_channels(session, probe):
        # deep insertion: the alignment includes the upper bank (channels 384-767), recorded
        # in the surface recording, whose units' peak channels are already offset by 384
        try:
            units = pd.concat((units, session.surface_recording.units[:]), axis=0)
        except Exception as exc:
            logger.warning(f"{session.id} {probe}: no surface recording units: {exc!r}")
    units = units[(units["electrode_group_name"] == probe) & (units["decoder_label"] != "noise")]
    counts = units["peak_channel"].value_counts()
    unit_counts = np.array([counts.get(c, 0) for c in alignment.channel_numbers])
    row_counts = np.array([unit_counts[axial == r].sum() for r in rows])
    kernel_size = 5
    smoothed = np.convolve(row_counts, np.ones(kernel_size) / kernel_size, mode="same")

    fig = plt.figure(figsize=(14, 7), constrained_layout=True)
    grid_spec = gs.GridSpec(1, 4, figure=fig, width_ratios=[1.5, 0.5, 1, 1])
    ax1 = fig.add_subplot(grid_spec[0])
    ax2 = fig.add_subplot(grid_spec[1], sharey=ax1)
    ax3 = fig.add_subplot(grid_spec[2], sharey=ax1)
    ax4 = fig.add_subplot(grid_spec[3], sharey=ax1)

    # LFP correlation (rows and columns in channel order)
    try:
        corr = alignment.get_lfp_correlation()[: len(axial), : len(axial)]
        ax1.imshow(corr, origin="lower", extent=(0, probe_top, 0, probe_top), cmap="viridis", aspect="auto")
    except Exception as exc:
        logger.warning(f"{session.id} {probe}: no LFP correlation: {exc!r}")
        ax1.text(0.5, 0.5, "no LFP correlation", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title(f"LFP correlation ({IBL_LFP_CORRELATION_BAND})")
    ax1.set_xticks([])
    ax1.set_ylabel("distance from probe tip (um)")

    ax2.plot(row_counts, rows, color="tab:blue", alpha=0.3, lw=0.5)
    ax2.plot(smoothed, rows, color="tab:blue")
    ax2.set_title("units")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelleft=False)

    # AP-band noise, with unit density on its own x-axis (top)
    try:
        rms = alignment.get_ap_rms_uv()
        ax3.plot(rms[alignment.channel_numbers], axial, color="k", lw=0.5, alpha=0.5)
        ax3.set_xlim(0, 2 * np.nanmax(rms))  # keep clear of the area bars
    except Exception as exc:
        logger.warning(f"{session.id} {probe}: no AP RMS: {exc!r}")
    ax3.set_xlabel("AP RMS (uV)")
    ax3.tick_params(labelleft=False)
    ax3_units = ax3.twiny()
    ax3_units.plot(smoothed, rows, color="tab:blue")
    ax3_units.set_xlim(0, 2 * max(smoothed.max(), 1))
    ax3_units.set_xlabel("units (smoothed)", color="tab:blue")
    ax3_units.tick_params(axis="x", colors="tab:blue")

    # CCF areas: contiguous runs of channel rows in the same region
    row_regions = [alignment.regions[int(np.flatnonzero(axial == r)[0])] for r in rows]
    labels: list[tuple[float, str, str]] = []
    start = 0
    for i in range(1, len(rows) + 1):
        if i < len(rows) and row_regions[i] == row_regions[start]:
            continue
        area = row_regions[start]
        y0, y1 = rows[start] - 10, rows[i - 1] + 10
        match = STRUCTURE_TREE[STRUCTURE_TREE["acronym"] == area]
        color = f"#{match['color_hex_triplet'].values[0]}" if len(match) else "#d3d3d3"
        ax3.axhspan(y0, y1, xmin=0.8, xmax=1, color=color, alpha=1)
        labels.append(((y0 + y1) / 2, area, color))
        start = i
    # spread labels of thin areas so they don't overlap
    min_gap = 0.022 * (y_lims[1] - y_lims[0])
    label_ys = [y for y, _, _ in labels]
    for j in range(1, len(label_ys)):
        label_ys[j] = max(label_ys[j], label_ys[j - 1] + min_gap)
    for y_label, (y_area, area, color) in zip(label_ys, labels):
        ax3.annotate(area, xy=(1.0, y_area), xytext=(1.02, y_label),
                     xycoords=ax3.get_yaxis_transform(), textcoords=ax3.get_yaxis_transform(),
                     color=color, fontweight="bold", va="center", fontsize=7,
                     arrowprops=dict(arrowstyle="-", color=color, lw=0.5) if abs(y_label - y_area) > 1 else None)

    # histology along the probe
    try:
        ys = np.arange(y_lims[0], y_lims[1] + 10, 10.0)
        image, ws = alignment.get_histology_slice(ys)
        ax4.imshow(image, origin="lower", extent=(ws[0], ws[-1], ys[0], ys[-1]), aspect="auto",
                   cmap="gray", vmin=0, vmax=np.percentile(image, 99.5))
        ax4.plot([0, 0], [rows[0], rows[-1]], color="y", lw=1, alpha=0.6)
        ax4.set_xlabel("um from track")
    except Exception as exc:
        logger.warning(f"{session.id} {probe}: no histology slice: {exc!r}")
        ax4.text(0.5, 0.5, "no histology", ha="center", va="center", transform=ax4.transAxes)
    ax4.set_title(f"histology ({IBL_HISTOLOGY_IMAGE.removesuffix('.nrrd')})")
    ax4.yaxis.tick_right()
    ax4.tick_params(labelleft=False, labelright=True)

    # anchors and scale between them
    cmap = plt.get_cmap("bwr").copy()
    norm = matplotlib.colors.TwoSlopeNorm(vmin=0.5, vcenter=1.0, vmax=2.0)
    ax3_lims = ax3.get_xlim()
    ax3.set_xlim(ax3_lims[0] - 0.1 * (ax3_lims[1] - ax3_lims[0]), ax3_lims[1])
    for position in alignment.feature[1:-1]:
        if y_lims[0] <= position <= y_lims[1]:
            for ax in (ax1, ax2, ax3, ax4):
                ax.axhline(position, c="r", lw=1)
    for scale, y0, y1 in zip(alignment.scales, alignment.feature[:-1], alignment.feature[1:]):
        y0, y1 = max(y0, -20), min(y1, probe_top)
        if y1 <= y0:
            continue
        ax3.axhspan(y0, y1, xmin=0, xmax=0.1, color=cmap(norm(scale)), alpha=0.3)
        ax3.text(-0.01, (y0 + y1) / 2, f"{scale:.2f}", color="k", ha="right", va="center",
                 fontsize=8, fontweight="bold", transform=ax3.get_yaxis_transform())
    if surface_y is not None:
        for ax in (ax1, ax2, ax3, ax4):
            ax.axhline(surface_y, c="c", lw=0.8, ls="--")

    ax1.set_ylim(*y_lims)
    fig.suptitle(
        f"IBL-aligned CCF areas with unit density (blue) and AP noise (black) | anchors (red), brain surface from track picks (cyan)\n"
        f"{session.id} {probe} | {_insertion_type(session, probe)} | alignment saved {alignment.alignment_time}"
    )
    return fig


def extract_lfp_epoch_segment(
    lfp: np.ndarray,
    fs: float,
    lfp_start_time: float,
    epochs_df: pd.DataFrame,
    task_epoch_name: str,
    duration_s: Optional[float] = None,
    channels_first: bool = False,
    timestamps: Optional[npt.ArrayLike] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract a continuous LFP segment from a named epoch.

    Parameters
    ----------
    lfp : np.ndarray
        LFP array, shape (n_samples, n_channels) or (n_channels, n_samples)
    fs : float
        Sampling rate (Hz)
    lfp_start_time : float
        Absolute start time of the LFP recording (seconds)
    epochs_df : pd.DataFrame
        Epoch table with columns ['start_time', 'stop_time', 'script_name']
    task_epoch_name : str
        Epoch name to extract (e.g. 'DynamicRouting1')
    duration_s : float, optional
        Duration to extract from epoch start (seconds).
        If None, extract full epoch.
    channels_first : bool
        Set True if lfp is shaped (n_channels, n_samples)

    Returns
    -------
    lfp_segment : np.ndarray
        Extracted LFP segment (same channel/sample ordering as input)
    t : np.ndarray
        Time vector in seconds (absolute)
    """

    # --- get epoch ---
    epochs_df = utils.get_valid_epochs(epochs_df)  # not blocks excluded by npc_sessions
    epoch = epochs_df.loc[epochs_df["script_name"] == task_epoch_name].iloc[0]
    epoch_start = epoch["start_time"]
    epoch_stop = epoch["stop_time"]

    # --- define window ---
    if duration_s is None:
        window_stop = epoch_stop
    else:
        window_stop = min(epoch_start + duration_s, epoch_stop)

    window_start = epoch_start

    # --- time → sample ---
    if timestamps is not None:
        # explicit timestamps (devices with dropped samples have no scalar starting_time)
        timestamps = np.asarray(timestamps)
        start_idx, stop_idx = (int(i) for i in np.searchsorted(timestamps, [window_start, window_stop]))
    else:
        start_idx = int(np.round((window_start - lfp_start_time) * fs))
        stop_idx  = int(np.round((window_stop  - lfp_start_time) * fs))

    if start_idx < 0 or stop_idx > lfp.shape[-1 if channels_first else 0]:
        raise ValueError("Requested window is outside LFP data bounds")

    # --- slice ---
    if channels_first:
        lfp_segment = lfp[:, start_idx:stop_idx]
    else:
        lfp_segment = lfp[start_idx:stop_idx, :]

    # --- time vector ---
    if timestamps is not None:
        t = timestamps[start_idx:stop_idx]
    else:
        n_samples = stop_idx - start_idx
        t = np.arange(n_samples) / fs + window_start

    return lfp_segment, t

def get_lfp_cmr_corr(
    lfp: npt.NDArray,
    axis_time: int = 0,
) -> npt.NDArray:
    """
    Compute channel-channel correlation on single-shank LFP
    using common median reference

    Parameters
    ----------
    lfp : npt.NDArray
        LFP data, shape (time, channels) by default
    axis_time : int
        Axis corresponding to time (0 or 1)

    Returns
    -------
    corr : npt.NDArray
        Correlation matrix (channels x channels)
    """

    # normalize to (time, channels)
    if axis_time != 0:
        lfp = np.swapaxes(lfp, axis_time, 0)

    # common median reference
    cmr = np.nanmedian(lfp, axis=1, keepdims=True)
    lfp_cmr = lfp - cmr

    # correlation
    corr = np.corrcoef(lfp_cmr.T)

    return corr

def get_lfp_correlation(
    raw_lfp_probe: npt.NDArray,
    epochs: pd.DataFrame | None,
    task_name: str | None,
    use_epochs: bool = True,
) -> npt.NDArray:
    """
    Extract LFP segment for a probe and compute the reordered CMR correlation matrix.

    Parameters
    ----------
    raw_lfp_probe : object
        Raw LFP object for a specific probe, with attributes `data`, `rate`, and `starting_time`.
    epochs : pd.DataFrame
        DataFrame of epochs (pre-fetched from session).
    task_epoch_name : str
        Task name used to select the epoch.
    use_epochs : bool
        Whether to use epochs for segment extraction. If False, uses the entire LFP recording.

    Returns
    -------
    npt.NDArray
        Reordered (flipped) channel x channel correlation matrix.
    """
    if use_epochs:
        lfp_segment, _ = extract_lfp_epoch_segment(
            raw_lfp_probe.data,
            fs=_get_rate(raw_lfp_probe),
            lfp_start_time=raw_lfp_probe.starting_time,
            timestamps=_get_timestamps(raw_lfp_probe) if raw_lfp_probe.starting_time is None else None,
            epochs_df=epochs,
            task_epoch_name=task_name,
            duration_s=LFP_CORRELATION_NUM_SECS_TO_USE,
        )
    else:
        lfp_segment = raw_lfp_probe.data[:]

    corr = get_lfp_cmr_corr(lfp_segment)
    order = np.arange(corr.shape[0])[::-1]
    return np.fliplr(corr[np.ix_(order, order)])

def _get_lfp_corr_surface_with_main(session: npc_sessions.DynamicRoutingSession, probe: str, lfp_corr_main: npt.NDArray) -> npt.NDArray:
    """
    Gets the lfp correlation with surface recording. Uses the entire recording and concats with the main recording

    Parameters
    ----------
    session : npc_sessions.DynamicRoutingSession
        The session object containing the main and surface recordings.
    probe : str
        The probe name for which to compute the surface LFP correlation.
    lfp_corr_main : npt.NDArray
        The LFP correlation matrix computed from the main recording, to be concatenated with the surface correlation.
    
    Returns
    -------
    npt.NDArray
        The combined LFP correlation matrix including both main and surface recordings.
    """
    session_surface = session.surface_recording
    if probe in session_surface._raw_lfp.electrical_series:
        lfp_correlation_surface = get_lfp_correlation(
            raw_lfp_probe=session_surface._raw_lfp[probe],
            epochs=None, task_name=None, use_epochs=False
        )
    else:
        # probe not recorded at surface channels (e.g. tip channel bank in the surface
        # recording, so skipped by npc_sessions): leave the surface block blank
        lfp_correlation_surface = np.full(lfp_corr_main.shape, np.nan)

    concat_matrix = np.zeros((lfp_correlation_surface.shape[0] + lfp_corr_main.shape[0],lfp_correlation_surface.shape[1] + lfp_corr_main.shape[1]))
    # concat_matrix[-lfp_correlation_surface.shape[0]:, :lfp_correlation_surface.shape[1]] = lfp_correlation_surface
    concat_matrix[:lfp_correlation_surface.shape[0], lfp_correlation_surface.shape[1]:] = lfp_correlation_surface
    # concat_matrix[:lfp_corr_main.shape[0], lfp_correlation_surface.shape[1]:] = lfp_corr_main
    concat_matrix[-lfp_corr_main.shape[0]:, :lfp_corr_main.shape[1]] = lfp_corr_main


    # lfp_correlation = np.concatenate((lfp_correlation_surface, lfp_corr_main), axis=0)
    return concat_matrix


def plot_ccf_aligned_ephys(
    session: npc_sessions.DynamicRoutingSession,  probe: str | None = None, use_lfp_correlation: bool = True
) -> tuple[plt.Figure, ...] | None:
    """
    Plots the raw ephys noise with the unit density from sorting, along with the channel alignments and slice the probe went through

    Uses either spike correlation (from gui), or computes lfp correlation and uses that. Default is to use lfp correlation

    TissueCyte-annotated sessions use the TissueCyte alignment GUI output; IBL-annotated
    sessions use the IBL alignment (DocDB) and the IBL preprocessed asset (`_plot_ibl_aligned_ephys`).
    """
    if not session.is_annotated:
        return None
    ibl_alignments: dict[str, IBLAlignment] | None = None
    try:
        npc_sessions.get_tissuecyte_electrodes_table(session.id)
    except npc_sessions.NoElectrodeDataError:
        # IBL-annotated: the slice images, anchors and correlation plots used for TissueCyte
        # come from the TissueCyte alignment GUI - use the IBL alignment GUI output instead
        ibl_alignments = get_ibl_alignments(session.id)
        if not ibl_alignments:
            return None

    figures = []
    # Fetch once, reuse across probes
    # without blocks excluded by npc_sessions (`is_qc_pass` False: times may not be known)
    # IBL plots use the LFP correlation precomputed for the IBL GUI
    use_lfp_correlation = use_lfp_correlation and ibl_alignments is None
    epochs = utils.get_valid_epochs(session.epochs[:]) if use_lfp_correlation else None
    raw_lfp = session._raw_lfp if use_lfp_correlation else None

    has_task_epoch = (
        epochs is not None and (epochs["script_name"] == TASK_NAME_FOR_LFP_CORRELATION).any()
    )

    def get_probe_lfp_correlation(probe: str) -> npt.NDArray | None:
        """None -> the plot falls back to the alignment GUI's correlation image"""
        if not use_lfp_correlation:
            return None
        if probe not in raw_lfp.electrical_series:
            # e.g. 699847_2024-04-15 probeB: no LFP dir in the raw data
            logger.warning(f"{session.id}: no LFP for {probe} - using alignment GUI correlation")
            return None
        if not has_task_epoch:
            # e.g. sessions without usable task frame times
            logger.warning(f"{session.id}: no {TASK_NAME_FOR_LFP_CORRELATION} epoch - using alignment GUI correlation")
            return None
        lfp_correlation = get_lfp_correlation(raw_lfp_probe=raw_lfp[probe], epochs=epochs, task_name=TASK_NAME_FOR_LFP_CORRELATION)
        if _has_surface_channels(session, probe):
            lfp_correlation = _get_lfp_corr_surface_with_main(session, probe, lfp_correlation)
        return lfp_correlation

    probes = [probe] if probe is not None else sorted(session.electrodes[:]["group_name"].unique())
    missing: list[str] = []
    for probe in probes:
        if ibl_alignments is not None:
            if probe not in ibl_alignments:
                missing.append(f"No IBL alignment for session {session.id} and probe {probe}")
                continue
            figures.append(_plot_ibl_aligned_ephys(session, probe, ibl_alignments[probe]))
            continue
        try:
            figures.append(_plot_ephys_noise_with_unit_density_areas(session, probe, lfp_correlation=get_probe_lfp_correlation(probe)))
        except FileNotFoundError as exc:
            # alignment GUI output missing for this probe only (e.g. 662892 probeA slice image)
            logger.warning(str(exc))
            missing.append(str(exc))
    if not figures and missing:
        raise FileNotFoundError("; ".join(missing))
    if missing:
        fig = plt.figure(figsize=(8, 0.4 + 0.3 * len(missing)))
        fig.text(0.01, 0.5, "\n".join(missing), va="center", fontsize=9, color="tab:red")
        figures.append(fig)
    return tuple(figures)


def _plot_electrodes_implant_hole(
    session: npc_sessions.DynamicRoutingSession,
    probe: str,
    electrodes: pd.DataFrame,
    ccf_volume: npt.NDArray,
    probe_insertion_db_connection: sqlite3.Connection,
) -> plt.Figure | None:
    electrodes_probe = electrodes[electrodes["group_name"] == probe]
    electrode_groups = session.electrode_groups

    location = electrode_groups[probe].location.split(" ")
    if len(location) < 2:
        # implant/hole unknown (e.g. insertion metadata unavailable)
        return None
    implant, hole = location[0], location[1]
    # the targeting db may use different implant/hole names to the NWB (npc_shields), e.g. TS5 E vs 3001 4
    try:
        db_names = npc_lims.get_probe_insertion_metadata(session.id)["targeting_db"]
    except (ValueError, KeyError):
        pass
    else:
        implant, hole = db_names["implant"], db_names["probes"][probe[-1]] or hole
    cursor = probe_insertion_db_connection.execute(
        f"SELECT * FROM channel_ccf_coords cf WHERE (cf.Probe = '{probe[-1]}') AND (cf.Implant = '{implant}') AND (cf.Hole = '{hole}')"
    )

    sessions_probe_hole_implant = pd.DataFrame(cursor.fetchall()).to_numpy()
    electrode_session_coordinates = (
        electrodes_probe[["x", "y", "z"]].to_numpy() / RESOLUTION_UM
    )
    electrodes_coordinates = None

    for row in sessions_probe_hole_implant:
        if electrodes_coordinates is None:
            electrodes_coordinates = row[9:].reshape((NUM_CHANNELS, CCF_NUM_COLUMNS))
        else:
            electrodes_coordinates = np.concatenate(
                (
                    electrodes_coordinates,
                    row[9:].reshape((NUM_CHANNELS, CCF_NUM_COLUMNS)),
                )
            )

    if electrodes_coordinates is not None:
        electrodes_coordinates = electrodes_coordinates[
            electrodes_coordinates[:, 3] != "out of brain"
        ]

    fig, ax = plt.subplots()
    ax.imshow(ccf_volume.sum(axis=1))
    if (
        electrodes_coordinates is not None
    ):  # no other insertions for probe implant hole configuration
        ax.scatter(
            electrodes_coordinates[:, 2], electrodes_coordinates[:, 0], c="r", s=2
        )

    ax.scatter(
        electrode_session_coordinates[:, 2],
        electrode_session_coordinates[:, 0],
        c="y",
        s=2,
    )
    ax.set_title(
        f"Session {session.id} electrodes for {probe} with implant hole {electrode_groups[probe].location} spread"
    )

    return fig


@functools.cache
def _get_ccf_volume(ccf_template_path: upath.UPath) -> npt.NDArray:
    tempdir = tempfile.mkdtemp()
    temp_path = upath.UPath(tempdir) / ccf_template_path.name
    temp_path.write_bytes(ccf_template_path.read_bytes())
    path = temp_path

    return nrrd.read(path)[0]


def plot_insertion_history(
    session: npc_sessions.DynamicRoutingSession, probe: str | None = None
) -> tuple[plt.Figure, ...] | None:
    """
    Plots horizontal view of ccf volume with probe for session in yellow, and all other probes that went through same insertion configuration (same probe, hole, and implant) in red
    """
    if not session.is_annotated:
        return None
    figures = []

    ccf_template_path = upath.UPath(
        "s3://aind-scratch-data/arjun.sridhar/average_template_25.nrrd"
    )  # different volume than ccf.py
    ccf_volume = _get_ccf_volume(ccf_template_path)
    electrodes = session.electrodes[:]
    probe_insertion_db_connection = npc_lims.get_probe_target_db()

    probes = [probe] if probe is not None else sorted(electrodes["group_name"].unique())
    for probe in probes:
        fig = _plot_electrodes_implant_hole(
            session,
            probe,
            electrodes,
            ccf_volume,
            probe_insertion_db_connection,
        )
        if fig is not None:
            figures.append(fig)

    return tuple(figures) or None


def plot_sensory_responses(
    session: npc_sessions.DynamicRoutingSession,
) -> tuple[plt.Figure, ...] | None:
    from npc_sessions_cache.figures.paper2 import fig3c

    if not session.is_task or not session.is_sorted:
        return None

    trials = session.trials[:]
    units = session.units[:].query(
        "amplitude_cutoff < 0.1 & isi_violations_ratio < 0.5 & presence_ratio == 1"
    )

    block_catch_vis_aud_startstop = [
        [
            trials.query(f"block_index == {block_index} & {stim}")[
                ["start_time", "stop_time"]
            ].values
            for stim in ["is_catch", "is_vis_stim", "is_aud_stim"]
        ]
        for block_index in trials["block_index"].unique()
    ]
    records = []
    for _, unit in units.iterrows():
        unit_id = unit["unit_id"]
        unit_spike_times = unit["spike_times"]
        block_resp = {"catch": [], "vis": [], "aud": []}
        for catch_vis_aud_startstop in block_catch_vis_aud_startstop:
            catch_vis_aud_counts: list[int] = []
            for start_stop in catch_vis_aud_startstop:
                times = [
                    (
                        unit_spike_times[slice(start, stop)]
                        if 0 <= start < stop <= len(unit_spike_times)
                        else []
                    )
                    for start, stop in np.searchsorted(unit_spike_times, start_stop)
                ]
                if not times or not any(times):
                    catch_vis_aud_counts.append(0)
                else:
                    catch_vis_aud_counts.append(
                        len(np.concatenate(times)) / start_stop.shape[0]
                    )  # divide by number of trials
            for count, block_name in zip(catch_vis_aud_counts, block_resp):
                block_resp[block_name].append(count)
            for count, block_name in zip(catch_vis_aud_counts, block_resp):
                block_resp[block_name].append(count)
        records.append(
            {
                "unit_id": unit_id,
                "vis_resp": np.median(
                    v := np.subtract(block_resp["vis"], block_resp["aud"])
                ),
                "aud_resp": np.median(
                    v := np.subtract(block_resp["aud"], block_resp["vis"])
                ),
                "stim_resp": np.median(
                    v := np.subtract(
                        np.add(block_resp["aud"], block_resp["vis"]) * 0.5,
                        block_resp["catch"],
                    )
                ),
            }
        )
    stim_resp_df = pd.DataFrame(records)
    max_probe_unit_ids = []
    for _, probe_df in units.merge(stim_resp_df, on="unit_id").groupby(
        "electrode_group_name"
    ):
        for col in ["vis_resp", "aud_resp", "stim_resp"]:
            if probe_df[col].std() == 0:
                continue  # all values are the same (not applicable, lack of trials)
            unit_id = probe_df.sort_values(col, ascending=False).iloc[0]["unit_id"]
            if unit_id not in max_probe_unit_ids:
                max_probe_unit_ids.append(unit_id)

    figs = []
    for unit_id in max_probe_unit_ids:
        figs.append(
            fig3c.plot(
                unit_id=unit_id,
                max_psth_spike_rate=200,
                session=session,
                xlim_0=-0.25,
                xlim_1=0.75,
            )
        )
    return tuple(figs)


def plot_drift_maps(
    session: npc_sessions.DynamicRoutingSession,
    probe_letter: str | npc_session.ProbeRecord | None = None,
) -> tuple[plt.Figure, ...] | None:
    if not session.is_sorted:
        return None
    if probe_letter:
        probes = (probe_letter,)
    else:
        probes = session.probe_letters_to_use
    paths = [
        upath.UPath(
            f"s3://aind-scratch-data/dynamic-routing/drift_maps/{session.session_id}_{probe}.png"
        )
        for probe in probes
    ]
    if not any(path.exists() for path in paths):
        print(
            f"Drift maps not found for {session.id}: running drift map generation in codeocean (takes ~1 minute)"
        )
        try:
            computation = run_drift_map_capsule(session.id)
        except ValueError:
            return None
        t0 = time.time()

        while aind_session.get_codeocean_model(
            computation.id, is_computation=True
        ).state not in [
            codeocean.computation.ComputationState.Completed,
            codeocean.computation.ComputationState.Failed,
        ]:
            if time.time() - t0 > 20 * 60:
                raise TimeoutError(
                    f"Drift map computation took >20 mins to complete: {computation.id}"
                )
            time.sleep(10)

    figs = []
    for path in sorted(paths):
        if not path.exists():
            continue
        fig = plt.figure()
        plt.imshow(plt.imread(io.BytesIO(path.read_bytes())))
        plt.gca().axis("off")
        plt.suptitle(path.stem, fontsize=8)
        fig.set_layout_engine("tight")
        figs.append(fig)
    return tuple(figs)


def run_drift_map_capsule(session_id: str) -> codeocean.computation.Computation:
    record = npc_session.SessionRecord(session_id)
    session: aind_session.Session = aind_session.get_sessions(
        subject_id=record.subject, date=record.date
    )[0]
    raw_asset = session.raw_data_asset
    sorted_assets = session.ecephys.sorter.kilosort2_5.sorted_data_assets
    if not sorted_assets:
        raise ValueError(f"{session} has not sorted assets")
    sorted_asset = sorted_assets[-1]
    return aind_session.get_codeocean_client().computations.run_capsule(
        codeocean.computation.RunParams(
            capsule_id="556afd63-a439-4fd5-8e37-705ff059ea93",
            data_assets=[
                codeocean.computation.DataAssetsRunParam(id=asset.id, mount=asset.name)
                for asset in [raw_asset, sorted_asset]
            ],
        )
    )
