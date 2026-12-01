"""The Well into the dense-volume format ``load_dense_volumes`` already produces.

Why this module exists next to :mod:`pinneapple_data.datasets.the_well`: that reader answers "take this scenario
into the universal schema" (axes, boundary conditions, parameters, gates). A neural operator answers a different
question -- "give me one dense array and the times it was taken at" -- and every operator in this repository expects
the same answer ``pinneapple_data.adapters.load_dense_volumes`` gives for a ``.splash`` case: ``frames`` shaped
``(T, C, nz, ny, nx)`` with ``x`` fastest, float32, and ``times`` ascending. Without this adapter The Well can only
be read as a bundle, and every FNO3d / dense-volume experiment would reshape it again by hand.

The Well stores ``(n_trajectories, n_time, [components,] x, y, z)`` per field, one HDF5 dataset per field grouped by
tensor rank (``t0_fields`` scalars, ``t1_fields`` vectors). The two conventions differ in exactly two places, and
both are handled here rather than left to the caller:

* the component axis sits **before** the spatial axes in The Well and **after** time in the dense-volume format;
* the spatial axes are stored ``x, y, z`` and come back ``z, y, x``, so the last axis is ``x`` as in
  ``load_dense_volumes``.

Streaming is the same range-request reader the PDEBench adapter uses
(:mod:`pinneapple_data.datasets.remote_hdf5`): a scenario file is 2-21 GB, so :func:`well_file_url` plus
:func:`load_well_volumes` read the metadata and the trajectory asked for and nothing else.
:func:`discover_well_files` lists the files of a split through ``huggingface_hub`` when it is installed (it is an
extra of this package, not a new dependency).

Verified here, and what still needs the network
-----------------------------------------------
``tests/pinneapple_data/test_well_adapter.py`` writes a small file to The Well's layout and checks, on it, the
metadata round trip (shapes, channels and time axis against the HDF5 attributes), the two axis conventions above,
channel selection, and the persistence baseline against a closed-form VRMSE. Downloaded scenarios are **not** part
of the test suite: the Hub path (:func:`well_file_url`, :func:`discover_well_files`, range reads over HTTP) is
implemented but needs the network and a token for some datasets. In particular, the comparison of
:func:`persistence_baseline` with the per-dataset number The Well's paper publishes is left to a run that has the
real file -- nothing in this module or its tests invents that number.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as _dc_field
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_core.errors import BadValue, MissingExtra, install_hint

from ..datasets.the_well import SCENARIOS, TheWellFile, open_the_well

__all__ = [
    "Channel",
    "WellVolumes",
    "channel_names",
    "load_well_volumes",
    "well_file_url",
    "discover_well_files",
    "persistence_baseline",
]


@dataclass(frozen=True)
class Channel:
    """One output channel of the dense volume: an HDF5 field, and for a vector field its component."""

    field: str
    component: int | None = None

    @property
    def name(self) -> str:
        return self.field if self.component is None else f"{self.field}[{self.component}]"


@dataclass
class WellVolumes:
    """A scenario trajectory in the shape ``load_dense_volumes`` returns, plus what The Well says about it.

    ``frames`` is ``(T, C, *spatial)`` with the spatial axes reversed against the file (``z, y, x``); ``times`` are
    the file's own time values, not an index, so a non-uniformly saved trajectory stays readable.
    """

    frames: np.ndarray
    times: np.ndarray
    channels: list[str]
    spatial_dims: list[str]
    dataset_name: str
    source: str
    trajectory: int = 0
    boundary_conditions: list[dict[str, Any]] = _dc_field(default_factory=list)
    scalars: dict[str, float] = _dc_field(default_factory=dict)
    notes: list[str] = _dc_field(default_factory=list)

    @property
    def ndim(self) -> int:
        """Number of spatial axes -- what ``field_error_metrics(..., ndim=...)`` wants."""
        return len(self.spatial_dims)


def _field_shapes(handle: TheWellFile) -> dict[str, tuple[int, ...]]:
    """``name -> shape of one trajectory`` for every field, from the HDF5 metadata only (no data is read).

    The trajectory axis is dropped, so the rank says what the field is: ``n_spatial + 2`` for a vector
    ``(time, components, *spatial)``, ``n_spatial + 1`` for a scalar over time, ``n_spatial`` for one that does not
    vary in time."""
    return {name: handle.field_shape(name)[1:] for name, _ in handle.fields}


def _default_channels(shapes: dict[str, tuple[int, ...]], n_spatial: int) -> list[Channel]:
    """Every field, with a vector field expanded into one channel per component."""
    out: list[Channel] = []
    for name, shape in shapes.items():
        if len(shape) == n_spatial + 2:                       # (time, components, *spatial)
            out.extend(Channel(name, i) for i in range(shape[1]))
        else:
            out.append(Channel(name))
    return out


def _selected_channels(shapes: dict[str, tuple[int, ...]], n_spatial: int,
                       wanted: Sequence[tuple[str, int | None]] | None) -> list[Channel]:
    if wanted is None:
        return _default_channels(shapes, n_spatial)
    out: list[Channel] = []
    for item in wanted:
        field, component = (item.field, item.component) if isinstance(item, Channel) else item
        if field not in shapes:
            raise BadValue(f"The Well file has no field '{field}'", fix=f"fields available: {sorted(shapes)}")
        vector = len(shapes[field]) == n_spatial + 2
        n_comp = shapes[field][1] if vector else 0
        if component is None and vector:
            raise BadValue(f"'{field}' is a vector field with {n_comp} components",
                           fix=f"say which one: [('{field}', 0)] .. [('{field}', {n_comp - 1})], or leave channels "
                               "unset to get them all")
        if component is not None:
            if not vector:
                raise BadValue(f"'{field}' is a scalar field, so it has no component {component}",
                               fix=f"request ('{field}', None)")
            if not 0 <= int(component) < n_comp:
                raise BadValue(f"'{field}' has components 0..{n_comp - 1}, not {component}",
                               fix="pick one of those")
        out.append(Channel(field, None if component is None else int(component)))
    return out


def channel_names(source: str | Path) -> list[str]:
    """The channels :func:`load_well_volumes` produces by default, e.g. ``["pressure", "velocity[0]", ...]``.

    Metadata only, which over the Hub is a few kilobytes: this is how a caller picks channels before moving a
    trajectory.
    """
    with open_the_well(source) as handle:
        return [c.name for c in _default_channels(_field_shapes(handle), len(handle.spatial_dims))]


def load_well_volumes(source: str | Path, *, trajectory: int = 0,
                      channels: Sequence[tuple[str, int | None]] | None = None,
                      dtype: Any = np.float32) -> WellVolumes:
    """Read one trajectory of a The Well HDF5 file as ``(T, C, *spatial)`` frames.

    ``source`` is a local path or a Hugging Face ``resolve`` URL (see :func:`well_file_url`). ``channels`` selects
    what goes into the ``C`` axis, as in ``load_dense_volumes`` -- ``[("velocity", 0), ("velocity", 1), ("p", None)]``
    -- and defaults to every field with vectors expanded in component order.
    """
    with open_the_well(source) as handle:
        shapes = _field_shapes(handle)
        n_spatial = len(handle.spatial_dims)
        wanted = _selected_channels(shapes, n_spatial, channels)
        sample = handle.sample(trajectory)
        dataset_name, spatial_dims = handle.dataset_name, handle.spatial_dims
        boundary_conditions, scalars, notes = sample.boundary_conditions, sample.scalars, list(sample.notes)

    if "t" not in sample.coordinates:
        raise BadValue(f"{Path(str(source)).name} has no time axis",
                       fix="this reader returns a time series; read a time-independent scenario with "
                           "pinneapple_data.datasets.the_well.open_the_well(...).to_bundle()")
    times = np.asarray(sample.coordinates["t"])
    per_channel: list[np.ndarray] = []
    # The Well stores x, y, z; load_dense_volumes puts x last, so the spatial axes come back in reverse order.
    order = (0,) + tuple(range(n_spatial, 0, -1))
    for ch in wanted:
        if ch.field not in sample.fields:
            raise BadValue(f"field '{ch.field}' is in the metadata but not in trajectory {trajectory}",
                           fix="check the file's field groups; the reader clips fields that disagree on the time axis")
        values = np.asarray(sample.fields[ch.field], dtype=dtype)
        if values.ndim == n_spatial:
            raise BadValue(f"field '{ch.field}' does not vary in time",
                           fix="ask for a time-varying field (time_varying=true in the file)")
        if values.ndim == n_spatial + 1:                                # (time, *spatial): scalar
            if ch.component is not None:
                raise BadValue(f"field '{ch.field}' is scalar", fix="drop the component index")
        else:                                                           # (time, *spatial, component)
            values = np.moveaxis(values, -1, 0)[ch.component]
        per_channel.append(values.transpose(order))
    n_time = min(arr.shape[0] for arr in per_channel)
    if n_time != len(times):
        keep = min(n_time, len(times))
        notes.append(f"the time axis has {len(times)} entries and the fields {n_time}: kept the first {keep}")
        n_time = keep
    frames = np.stack([arr[:n_time] for arr in per_channel], axis=1)    # (T, C, *spatial)
    return WellVolumes(frames=frames, times=times[:n_time], channels=[c.name for c in wanted],
                       spatial_dims=spatial_dims, dataset_name=dataset_name, source=str(source),
                       trajectory=trajectory, boundary_conditions=boundary_conditions, scalars=scalars,
                       notes=notes)


def well_file_url(dataset: str, *, split: str = "train", filename: str | None = None,
                  revision: str = "main") -> str:
    """The Hugging Face ``resolve`` URL of one scenario file, the form the range reader can stream.

    ``filename`` is required when the scenario card only knows a glob (``MHD_64`` is published as several files, one
    per parameter set): :func:`discover_well_files` lists them.
    """
    if dataset not in SCENARIOS:
        raise BadValue(f"unknown The Well dataset '{dataset}'",
                       fix=f"known: {sorted(SCENARIOS)}; a dataset without a card is still readable by passing its "
                           "resolve URL straight to load_well_volumes")
    stem = filename if filename is not None else Path(SCENARIOS[dataset].example_file).name
    if "*" in stem:
        raise BadValue(f"'{dataset}' is published as several files",
                       fix=f"pass filename=... from discover_well_files('{dataset}')")
    return f"https://huggingface.co/datasets/polymathic-ai/{dataset}/resolve/{revision}/data/{split}/{stem}"


def discover_well_files(dataset: str, *, split: str = "train", revision: str = "main") -> list[str]:
    """The HDF5 file names of one split, listed through ``huggingface_hub`` (an extra of this package).

    The Well names its files after the parameters they were run with, so the listing is also how a caller finds the
    Reynolds / Prandtl / F value it wants before :func:`well_file_url` builds the URL for it.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise MissingExtra("listing a The Well split needs huggingface_hub",
                           fix=install_hint("hub", "huggingface_hub")) from exc
    files = HfApi().list_repo_files(f"polymathic-ai/{dataset}", repo_type="dataset", revision=revision)
    prefix = f"data/{split}/"
    return sorted(f[len(prefix):] for f in files if f.startswith(prefix) and f.endswith(".hdf5"))


def persistence_baseline(volumes: WellVolumes, *, eps: float = 1e-12) -> dict[str, Any]:
    """Score ``u(t+1) = u(t)`` on a trajectory: the baseline every model on The Well has to beat.

    Returned numbers use the definitions this repository already publishes for The Well --
    :func:`pinneapple_analysis.validation.field_metrics.field_error_metrics` for VRMSE (RMSE / std(target) per time
    level, then averaged over the levels) and ``binned_spectral_mse`` for the scale-by-scale error -- plus the
    per-time-level curves. The published per-dataset value can only be compared by a caller that has the real file;
    this function does not assert it.
    """
    from pinneapple_analysis.validation.field_metrics import (
        binned_spectral_mse,
        field_error_metrics,
    )

    frames = np.asarray(volumes.frames, dtype=float)                   # (T, C, *spatial)
    if frames.shape[0] < 3:
        raise BadValue(f"a persistence baseline needs at least 3 time levels, this trajectory has {frames.shape[0]}",
                       fix="read a trajectory that saved more times")
    ndim = volumes.ndim
    pred, target = frames[:-1], frames[1:]                             # u(t) predicts u(t+1)
    per_step = [field_error_metrics(pred[t], target[t], ndim=ndim, eps=eps) for t in range(pred.shape[0])]
    vrmse = np.array([r.vrmse for r in per_step])
    nrmse = np.array([r.nrmse for r in per_step])
    spectrum = binned_spectral_mse(pred.reshape(-1, *frames.shape[2:]), target.reshape(-1, *frames.shape[2:]),
                                   ndim=ndim)
    return {"vrmse": float(vrmse.mean()), "nrmse": float(nrmse.mean()), "spectral_mse": spectrum.headline,
            "vrmse_curve": vrmse, "nrmse_curve": nrmse, "spectrum": spectrum}
