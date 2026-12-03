"""

- write units to cache file

"""

from __future__ import annotations

import logging
import random
import tempfile
import time
import typing
from collections.abc import Mapping

import boto3
import botocore.exceptions
import npc_io
import npc_lims
import npc_session
import pandas as pd
import pyarrow
import pyarrow.dataset
import pyarrow.fs
import pyarrow.parquet
import pynwb
import upath
import zarr

if typing.TYPE_CHECKING:
    pass

import npc_sessions

logger = logging.getLogger(__name__)

_PARQUET_COMPRESSION = "zstd"
_COMPRESSION_LEVEL = 15
_ADDITIONAL_COMPONENTS = ("lp_face_cam", "lp_side_cam", "eye_tracking")
_CACHE_COMPONENTS = typing.get_args(npc_lims.NWBComponentStr) + _ADDITIONAL_COMPONENTS


class MissingComponentError(AttributeError):
    pass


def _get_cache_path(
    nwb_component: str,
    session_id: str | npc_session.SessionRecord | None = None,
    version: str | None = None,
    consolidated: bool = True,
) -> npc_io.PathLike:
    """Get a cache path, including paths for components newer than npc-lims."""
    if nwb_component not in _ADDITIONAL_COMPONENTS:
        return npc_lims.get_cache_path(
            nwb_component=nwb_component,
            session_id=session_id,
            version=version,
            consolidated=consolidated,
        )

    if consolidated and session_id is not None:
        consolidated = False
    cache_root = npc_lims.get_cache_path(
        nwb_component="session",
        version=version or npc_sessions.get_package_version(),
        consolidated=False,
    ).parent
    if consolidated:
        return cache_root / "consolidated" / f"{nwb_component}.parquet"
    if session_id is None:
        return cache_root / nwb_component
    return cache_root / nwb_component / f"{npc_session.SessionRecord(session_id)}.parquet"


def _pa_filesystem(path: upath.UPath) -> pyarrow.fs.FileSystem:
    """pyarrow can't take UPath objects (not os.PathLike since universal-pathlib
    0.3): pass `path.path` with the fsspec filesystem wrapped for pyarrow."""
    path = upath.UPath(path)
    return pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(path.fs))


def _zarr_store(path: upath.UPath) -> str:
    """zarr 2 accepts fsspec URLs as str, not UPath objects."""
    return upath.UPath(path).as_posix()


def _get_cache_file_suffix(nwb_component: str) -> str:
    if nwb_component in _ADDITIONAL_COMPONENTS:
        return ".parquet"
    return npc_lims.get_cache_file_suffix(nwb_component)


def _get_component(
    session: pynwb.NWBFile | npc_sessions.DynamicRoutingSession,
    component_name: str,
) -> pynwb.core.NWBContainer | pd.DataFrame | None:
    """Get one of the video-analysis tables exposed by DynamicRoutingSession."""
    try:
        component = getattr(session, component_name, None)
    except (AttributeError, FileNotFoundError, StopIteration, ValueError):
        component = None
    if component is not None:
        return component

    if component_name == "eye_tracking":
        try:
            return session._eye_tracking
        except (AttributeError, FileNotFoundError, StopIteration, ValueError):
            return None

    lp_table_names = {
        "lp_face_cam": {"lp_face_cam", "lp_face_camera", "lp_front_camera"},
        "lp_side_cam": {"lp_side_cam", "lp_side_camera"},
    }
    if component_name in lp_table_names:
        try:
            tables = session._lp
        except (AttributeError, FileNotFoundError, StopIteration, ValueError):
            return None
        return next(
            (
                table
                for table in tables
                if getattr(table, "name", None) in lp_table_names[component_name]
            ),
            None,
        )
    return None


def _get_nwb_container_names(component_name: str) -> tuple[str, ...]:
    """Names of the NWB container(s) a cache component is made from."""
    return {
        "spike_times": ("units",),
        "spike_amplitudes": ("units",),
        "vis_rf_mapping": (npc_sessions.get_taskcontrol_intervals_table_name("VisRFMapping"),),
        "aud_rf_mapping": (npc_sessions.get_taskcontrol_intervals_table_name("AudRFMapping"),),
        "optotagging": (npc_sessions.get_taskcontrol_intervals_table_name("OptoTagging"),),
        "lp_face_cam": ("lp_face_cam", "lp_face_camera", "lp_front_camera"),
        "lp_side_cam": ("lp_side_cam", "lp_side_camera"),
    }.get(component_name, (component_name,))


def _get_nwb_container_exclusion_reason(
    session: pynwb.NWBFile | npc_sessions.DynamicRoutingSession,
    component_name: str,
    component: object = None,
) -> str | None:
    """Reason a component is excluded from the session's NWB file by its
    `excluded_nwb_containers` config, or None. (An NWBFile has them left out already.)"""
    get_reason = getattr(session, "get_nwb_container_exclusion_reason", None)
    if get_reason is None:
        return None
    names = list(_get_nwb_container_names(component_name))
    if component is not None and isinstance(name := getattr(component, "name", None), str):
        names.append(name)
    return next((reason for name in names if (reason := get_reason(name))), None)


def _get_nwb_component(
    session: pynwb.NWBFile | npc_sessions.DynamicRoutingSession,
    component_name: str,
) -> pynwb.core.NWBContainer | pd.DataFrame | None:
    """None if the component is excluded by the session's `excluded_nwb_containers`."""
    if (reason := _get_nwb_container_exclusion_reason(session, component_name)) is not None:
        logger.info(f"{session.session_id} {component_name} excluded: {reason}")
        return None
    component = _get_nwb_component_unfiltered(session, component_name)
    if (
        component is not None
        and (reason := _get_nwb_container_exclusion_reason(session, component_name, component))
        is not None
    ):
        logger.info(f"{session.session_id} {component_name} excluded: {reason}")
        return None
    return component


def _get_nwb_component_unfiltered(
    session: pynwb.NWBFile | npc_sessions.DynamicRoutingSession,
    component_name: str,
) -> pynwb.core.NWBContainer | pd.DataFrame | None:
    def _component_metadata_to_single_row_df(component):
        # if value is a list, wrap it in another list so pandas doesn't interpret
        # it as multiple rows
        return pd.DataFrame(
            {
                k: (v if not isinstance(v, list) else [v])
                for k, v in component.fields.items()
                if not isinstance(v, (Mapping, pynwb.core.Container))
            },
            index=[0],
        )

    def _labelled_dict_to_df(component):
        df = pd.DataFrame()
        for k, v in component.items():
            v_df = _component_metadata_to_single_row_df(v)
            v_df["name"] = k
            df = pd.concat([df, v_df])
        return df

    if component_name == "session":
        if not isinstance(session, pynwb.NWBFile):
            session = session.metadata
        return _component_metadata_to_single_row_df(session).drop(
            columns="file_create_date"
        )
    elif component_name == "spike_times":
        component_name = "units"
    elif component_name == "subject":
        return _component_metadata_to_single_row_df(session.subject)
    elif component_name in ("vis_rf_mapping", "VisRFMapping"):
        return session.intervals.get(
            npc_sessions.get_taskcontrol_intervals_table_name("VisRFMapping"), None
        )
    elif component_name in ("aud_rf_mapping", "AudRFMapping"):
        return session.intervals.get(
            npc_sessions.get_taskcontrol_intervals_table_name("AudRFMapping"), None
        )
    elif component_name in ("optotagging", "OptoTagging"):
        return session.intervals.get(
            npc_sessions.get_taskcontrol_intervals_table_name("OptoTagging"), None
        )
    elif (
        component_name
        in session.processing["behavior"].fields["data_interfaces"].keys()
    ):
        return session.processing["behavior"].get(component_name)
    elif component_name in session.intervals:
        return session.intervals.get(component_name)

    if component_name in _ADDITIONAL_COMPONENTS:
        return _get_component(session, component_name)

    c = getattr(session, component_name, None)
    if c is None:
        raise MissingComponentError(
            f"Unknown NWB component {component_name!r} - available tables include {_CACHE_COMPONENTS}"
        )
    if isinstance(c, pynwb.core.LabelledDict):
        return _labelled_dict_to_df(c)
    return c


def component_exists(
    session_id: str | npc_session.SessionRecord,
    component_name: str,
    version: str | None = None,
) -> bool:
    extension = _get_cache_file_suffix(component_name)
    # arrays other than spike times are only stored in consolidated zarr files:
    # rather than checking whether individual files exist, we check if the session
    # is in the consolidated zarr file
    if extension == ".zarr":
        if component_name == "spike_times":
            consolidated_zarr = False
        else:
            consolidated_zarr = True
    else:
        consolidated_zarr = False
    path = _get_cache_path(
        nwb_component=component_name,
        session_id=session_id if not consolidated_zarr else None,
        version=version or npc_sessions.get_package_version(),
        consolidated=consolidated_zarr,
    )
    if consolidated_zarr:
        z = zarr.open(_zarr_store(path))
        if npc_session.SessionRecord(session_id).id in z:
            return True
        else:
            return False
    else:
        return path.exists()


def write_nwb_component_to_cache(
    component: pynwb.core.NWBContainer | pd.DataFrame,
    component_name: str,
    session_id: str | npc_session.SessionRecord,
    version: str | None = None,
    skip_existing: bool = True,
) -> None:
    """Write units to cache file (e.g. .parquet) after processing columns.

    - ND arrays are not supported in parquet, so waveform mean/sd are condensed to 1D arrays
      with data for peak channel only, or dropped entirely
    - links to NWBContainers cannot be stored, so extract necessary 'foreign key'
      to enable joining tables later
    - does not write empty components
    """
    if component_name == "units":
        component = _flatten_units(component)
    if hasattr(component, "timestamps"):
        _write_timeseries_to_cache(
            session_id=session_id,
            component_name=component_name,
            timeseries=component,
            version=version,
            skip_existing=skip_existing,
        )
    else:
        df = _remove_pynwb_containers_from_table(component)
        if df.empty:
            logger.debug(
                f"{session_id} {component_name} is empty - but we're writing it to cache so we don't have to check again"
            )
        df = add_session_metadata(df, session_id)
        try:
            _write_df_to_cache(
                session_id=session_id,
                component_name=component_name,
                df=df,
                version=version,
                skip_existing=skip_existing,
            )
        except ValueError as e:
            if df.empty:
                logger.warning(f"{session_id} {component_name} is empty - skipping write to cache")
                if not skip_existing:
                    _remove_stale_component(session_id, component_name, version)
            else:
                raise e


def _remove_stale_component(
    session_id: str | npc_session.SessionRecord,
    component_name: str,
    version: str | None = None,
) -> None:
    """Remove a session's cache file for a component that the session doesn't have (any
    more): left from an earlier run of the same version, it would otherwise stay in the
    cache and end up in the consolidated table (e.g. `trials` for a session whose task
    block is now excluded). Only per-session parquet files: session groups in a zarr store
    (licks, running_speed, spike_times) are left."""
    try:
        if _get_cache_file_suffix(component_name) != ".parquet":
            return
        path = _get_cache_path(
            nwb_component=component_name,
            session_id=session_id,
            version=version or npc_sessions.get_package_version(),
            consolidated=False,
        )
        if path.suffix == ".parquet" and path.exists():
            path.unlink()
            logger.warning(
                f"{session_id} has no {component_name}: removed {path} (from an earlier run)"
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"{session_id}: couldn't check for / remove a stale {component_name} cache file: {exc!r}"
        )


def write_and_upload_session_nwb(
    session: npc_sessions.DynamicRoutingSession,
    skip_existing: bool = True,
    version: str | None = None,
    zarr: bool = False,
    metadata_only: bool = False,  # for testing
    local_path: str | npc_io.PathLike | None = None,
) -> None:
    """
    >>> import npc_sessions
    >>> session = npc_sessions.DynamicRoutingSession("DRpilot_667252_20230926", probe_letters_to_skip="BCDEF")
    >>> write_and_upload_session_nwb(session, version="test", skip_existing=False, zarr=True, metadata_only=True)
    >>> session = npc_sessions.DynamicRoutingSession("DRpilot_667252_20230926", probe_letters_to_skip="BCDEF") # can't write nwb twice, must re-create
    >>> write_and_upload_session_nwb(session, version="test", skip_existing=False, zarr=False, metadata_only=True)
    """
    logger.info(f"Writing {session.session_id} NWB")
    path = npc_lims.get_nwb_path(
        session.session_id, version=version or npc_sessions.get_package_version(), zarr=zarr
    )
    if skip_existing and path.exists() and (npc_io.get_size(path) // 1024) > 1:
        logger.info(
            f"Skipping {session.session_id} NWB write - already exists and skip_existing=True"
        )
        return
    if zarr:
        if local_path is not None:
            logger.warning("local_path is ignored when zarr=True: writing directly to S3")
        if path.exists():
            # clear up existing zarr file before we accidentally add to it
            for p in path.rglob('*'):
                p.unlink(missing_ok=True)
        path = session.write_nwb(path=path, metadata_only=metadata_only, zarr=zarr)
    else:
        if local_path is None:
            local_path = npc_io.from_pathlike(tempfile.mkdtemp()) / "_temp.nwb"
        local_path = session.write_nwb(path=local_path, metadata_only=metadata_only, zarr=zarr)
        bucket = path.fs._parent(path).split("/")[0]
        path = path.with_name(
            f"{path.name.replace('.zarr', '').replace('.nwb', '')}.nwb"
        )
        key = path.as_posix().split(f"{bucket}/", 1)[1]
        boto3.client("s3").upload_file(local_path, bucket, key)
        local_path: npc_io.PathLike
        if local_path.stem == "_temp":
            local_path.unlink()
    logger.info(f"Uploaded {session.session_id} NWB to {path}")


def write_all_components_to_cache(
    session: pynwb.NWBFile | npc_sessions.DynamicRoutingSession,
    skip_existing: bool = True,
    version: str | None = None,
) -> None:
    """Write all components to cache files (e.g. .parquet) after processing columns.

    - ND arrays are not supported, so waveform mean/sd are condensed to 1D arrays
      with data for peak channel only, or dropped entirely
    - links to NWBContainers cannot be stored, so extract necessary 'foreign key'
      to enable joining tables later

    >>> import npc_sessions
    >>> session = npc_sessions.DynamicRoutingSession("DRpilot_667252_20230926", probe_letters_to_skip="BCDEF")
    >>> write_all_components_to_cache(session, version="test", skip_existing=False)
    """
    logger.info(f"Writing all components to cache for {session.session_id}")
    version = version or npc_sessions.get_package_version()
    if (validate := getattr(session, "validate_nwb_container_exclusions", None)) is not None:
        # fail before writing anything if the session config has a typo
        validate()
    for component_name in _CACHE_COMPONENTS:
        if _get_cache_file_suffix(component_name) == ".zarr":
            # zarr writes take too long: skipped for now
            logger.info(f"Skipping {component_name} - zarr cache writes disabled")
            continue
        # skip before we potentially do a lot of processing to get component
        if skip_existing and component_exists(
            session.session_id, component_name, version=version
        ):
            logger.info(
                f"Skipping {session.session_id} {component_name} - already exists"
            )
            continue
        try:
            component = _get_nwb_component(session, component_name)
            # component may be None
        except MissingComponentError:
            component = None
        if component is None:
            logger.debug(f"{component_name} not available for {session.session_id}")
            # e.g. trials of a session whose task block is excluded by this run
            _remove_stale_component(session.session_id, component_name, version)
            continue
        write_nwb_component_to_cache(
            component=component,
            component_name=component_name,
            session_id=session.session_id,
            version=version,
            skip_existing=skip_existing,
        )


def consolidate_all_caches(version: str | None = None) -> None:
    """Consolidate all caches into a single file per component - with the
    exception of `units`, which are already reasonable size."""
    for component_name in _CACHE_COMPONENTS:
        consolidate_cache(component_name, version=version)


def consolidate_cache(
    component_name: str, version: str | None = None
) -> None:
    logger.info(f"Consolidating {component_name} caches")
    version = version or npc_sessions.get_package_version()
    cache_dir = _get_cache_path(
        component_name, consolidated=False, version=version
    )
    if not cache_dir.exists() or not tuple(cache_dir.iterdir()):
        logger.info(f"No cache files found for {component_name}")
        return
    consolidated_cache_path = _get_cache_path(
        component_name, consolidated=True, version=version
    )
    if consolidated_cache_path.suffix == ".parquet":
        if component_name == "units":
            dataset = pyarrow.dataset.dataset(cache_dir.path, filesystem=_pa_filesystem(cache_dir))
            table = dataset.to_table(
                columns=[
                    c
                    for c in dataset.schema.names
                    if c not in ("spike_times", "waveform_mean", "waveform_sd", "spike_amplitudes")
                ]
            )
        else:
            table = pyarrow.concat_tables(
                [
                    pyarrow.dataset.dataset(path.path, filesystem=_pa_filesystem(path)).to_table()
                    for path in cache_dir.iterdir()
                ],
                promote_options="permissive",
            )
        pyarrow.parquet.write_table(
            table=table,
            where=consolidated_cache_path.path,
            filesystem=_pa_filesystem(consolidated_cache_path),
            compression=_PARQUET_COMPRESSION,
            compression_level=_COMPRESSION_LEVEL,
        )
        logger.info(f"len {component_name} = {len(table)}")
    elif consolidated_cache_path.suffix == ".zarr":
        logger.info(f"Consolidating {component_name} zarr cache not supported yet")
    logger.info(f"Wrote {consolidated_cache_path}")


def add_session_metadata(
    df: pd.DataFrame, session_id: str | npc_session.SessionRecord
) -> pd.DataFrame:
    session_id = npc_session.SessionRecord(session_id)
    df = df.copy()
    df["session_idx"] = session_id.idx
    df["date"] = session_id.date.dt
    df["subject_id"] = session_id.subject
    df["session_id"] = "_".join(str(session_id.id).split("_")[:2]) # remove idx if present
    return df


def _write_timeseries_to_cache(
    session_id: str | npc_session.SessionRecord,
    component_name: str,
    timeseries: pynwb.TimeSeries,
    version: str | None = None,
    skip_existing: bool = True,
) -> None:
    session_id = npc_session.SessionRecord(session_id).id
    cache_path = _get_cache_path(
        nwb_component=component_name,
        version=version or npc_sessions.get_package_version(),
        consolidated=True,
    )
    z = zarr.open(_zarr_store(cache_path), mode="a")
    if skip_existing and session_id in z:
        logger.debug(
            f"Skipping write to {cache_path} - {session_id} already exists and skip_existing=True"
        )
        return
    z.create_group(session_id, overwrite=True)
    z[session_id]["timestamps"] = timeseries.timestamps
    if (data := getattr(timeseries, "data", None)) is not None and any(data):
        z[session_id]["data"] = data


def _write_df_to_cache(
    session_id: str | npc_session.SessionRecord,
    component_name: str,
    df: pd.DataFrame,
    version: str | None = None,
    skip_existing: bool = True,
) -> None:
    """Write dataframe to cache file (e.g. .parquet)."""
    if df.empty:
        raise ValueError(f"{session_id} {component_name} df is empty")
    cache_path = _get_cache_path(
        nwb_component=component_name,
        session_id=session_id,
        version=version or npc_sessions.get_package_version(),
        consolidated=False,
    )

    if skip_existing and cache_path.exists():
        logger.debug(
            f"Skipping write to {cache_path} - already exists and skip_existing=True"
        )
        return
    if component_name == "units" and "location" in df.columns:
        # most common access will be units from the same areas, so make sure
        # these rows are stored together
        df = df.sort_values("location")
    if component_name in ("spike_times", "spike_amplitudes"):
        _write_spike_array_to_zarr_cache(
            session_id,
            df,
            version=version,
            array_column_name=component_name,
        )
    elif cache_path.suffix == ".parquet":
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pyarrow.parquet.write_table(
            table=pyarrow.Table.from_pandas(df, preserve_index=False),
            where=cache_path.path,
            filesystem=_pa_filesystem(cache_path),
            # - ---------------------------------------------------------------- #
            row_group_size=100 if component_name == "units" else None,
            # each list in the units.spike_times column is large & should not really be
            # stored in this format. But we can at least optimize access.
            # Row groups are indivisible, so querying a single row will download a
            # chunk of row_group_size rows: default is 10,000 rows, so accessing spike_times
            # for a single unit would take the same as accessing 10,000.
            # Per session, each area has 10-200 units per 'location', so we probably
            # want a row_group_size in that range.
            # Tradeoff is row_group_size gives worse compression and worse access speeds
            # across chunks (so querying entire columns will be much slower than default)
            compression=_PARQUET_COMPRESSION,
            compression_level=_COMPRESSION_LEVEL,
        )
    else:
        raise NotImplementedError(f"{cache_path.suffix=}")
    logger.info(f"Wrote {cache_path}")


def _write_spike_array_to_zarr_cache(
    session_id: str | npc_session.SessionRecord,
    units: pd.DataFrame,
    version: str | None = None,
    array_column_name: typing.Literal['spike_times', 'spike_amplitudes'] = 'spike_times',
) -> None:
    zarr_path = npc_lims.get_cache_path(
        array_column_name, consolidated=True, version=version or npc_sessions.get_package_version()
    )
    z = zarr.open(_zarr_store(zarr_path), mode="a")
    for delay_sec in (0, 10 * random.sample(range(10), 1), 60 * random.sample(range(10), 1)):
        time.sleep(delay_sec)
        try:
            z.create_group(session_id, overwrite=True)
        except OSError as exc:
            c = exc.__context__ or exc.__cause__
            if c and c is botocore.exceptions.ClientError and "SlowDown" in c.__str__():
                logger.warning(f"Rate limited by AWS S3 while writing spike times to zarr cache - retrying in {delay_sec} seconds")
                # AWS S3 is rate limiting us, so try again later
                continue
            else:
                raise exc
        else:
            break
    for _, row in units.iterrows():
        z[session_id][row["unit_id"]] = row[array_column_name]


def get_dataset(
    nwb_component: str,
    session_id: str | npc_session.SessionRecord | None = None,
    version: str | None = None,
    consolidated: bool = True,
) -> pyarrow.dataset.Dataset:
    """Get dataset for all sessions, for all components, for the latest version."""
    path = _get_cache_path(
        nwb_component=nwb_component,
        session_id=session_id,
        version=version or npc_sessions.get_package_version(),
        consolidated=consolidated,
    )
    return pyarrow.dataset.dataset(
        path.path,
        filesystem=_pa_filesystem(path),
        format=_get_cache_file_suffix(nwb_component).lstrip("."),
    )


def _flatten_units(units: pynwb.misc.Units | pd.DataFrame, keep_waveform_columns: bool = False) -> pd.DataFrame:
    units = units[:].copy()
    # deal with links to other NWBContainers
    units["device_name"] = units["electrode_group"].apply(lambda eg: eg.device.name)
    units["electrode_group_name"] = units["electrode_group"].apply(lambda eg: eg.name)

    # deal with waveform_mean and waveform_sd
    waveform_columns = ("waveform_mean", "waveform_sd")
    if keep_waveform_columns:
        for k in waveform_columns:
            if k in units and keep_waveform_columns:
                units[k] = units[k].apply(lambda v: list(v))
    else:
        units = units.drop(columns=list(waveform_columns), errors="ignore")
    return _remove_pynwb_containers_from_table(units)


def _remove_pynwb_containers_from_table(
    table_or_df: pynwb.core.DynamicTable | pd.DataFrame,
) -> pd.DataFrame:
    df = table_or_df[:].copy()
    return df.drop(
        columns=[
            col for col in df.columns if isinstance(df[col][0], pynwb.core.Container)
        ],
    )


if __name__ == "__main__":
    import doctest

    doctest.testmod(
        optionflags=(doctest.IGNORE_EXCEPTION_DETAIL | doctest.NORMALIZE_WHITESPACE)
    )
