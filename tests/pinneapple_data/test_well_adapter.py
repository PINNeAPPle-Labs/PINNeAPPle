"""The Well adapter against a file written to The Well's own layout.

The fixture is a reproduction of that layout, not a download: every scenario file is 2-21 GB, which is exactly what
the range-request reader exists to avoid, and CI has no network. What the fixture therefore *cannot* prove is the
Hub path -- :func:`well_file_url` / :func:`discover_well_files` and the range reads over HTTP -- and the comparison
of the persistence baseline with the number The Well's paper publishes for MHD_64. Those are stated as needing the
real download in the module docstring, and nothing here pretends otherwise.
"""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from pinneapple_analysis.validation.field_metrics import binned_spectral_mse
from pinneapple_core.errors import BadValue
from pinneapple_data.adapters import well_adapter as wa


def write_well_file(path, *, n_traj=2, n_time=5, shape=(4, 3, 2), amplitudes=(1.0, 2.0, 3.0, 4.0, 5.0)):
    """A 3-D MHD-shaped file: one scalar field (``density``) and one three-component vector (``magnetic_field``).

    ``density`` is ``a(t) * cos(2 pi y / ny)``, a pattern whose discrete mean is zero and whose mean square is 1/2, so
    the persistence baseline has the closed form ``|a(t+1) - a(t)| / a(t+1)``.
    """
    nx, ny, nz = shape
    y = np.arange(ny) / ny * 2 * np.pi
    pattern = np.broadcast_to(np.cos(y)[None, :, None], (nx, ny, nz))
    density = np.stack([a * pattern for a in amplitudes[:n_time]])

    nx_, ny_, nz_ = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    field = np.empty((n_traj, n_time, 3, nx, ny, nz), dtype=np.float32)
    for t in range(n_time):
        for c in range(3):
            field[:, t, c] = 1000 * t + 100 * c + 10 * nx_ + ny_ + 0.01 * nz_ + np.arange(n_traj)[:, None, None, None]

    with h5py.File(path, "w") as f:
        f.attrs.update({"dataset_name": "MHD_64", "grid_type": "cartesian", "n_spatial_dims": 3,
                        "n_trajectories": n_traj})
        dims = f.create_group("dimensions")
        dims.attrs["spatial_dims"] = np.array([b"x", b"y", b"z"])
        for name, values in (("time", np.linspace(0.0, 1.0, n_time)), ("x", np.linspace(0, 1, nx)),
                             ("y", np.linspace(0, 1, ny)), ("z", np.linspace(0, 1, nz))):
            dims.create_dataset(name, data=np.asarray(values, dtype=np.float32))
        t0 = f.create_group("t0_fields")
        t0.attrs["field_names"] = np.array([b"density"])
        t0.create_dataset("density", data=np.broadcast_to(density, (n_traj, n_time, nx, ny, nz)).astype(np.float32))
        t1 = f.create_group("t1_fields")
        t1.attrs["field_names"] = np.array([b"magnetic_field"])
        t1.create_dataset("magnetic_field", data=field)
        scalars = f.create_group("scalars")
        scalars.attrs["field_names"] = np.array([b"plasma_beta"])
        scalars.create_dataset("plasma_beta", data=np.full((n_traj,), 0.1, dtype=np.float32))
    return path


@pytest.fixture()
def mhd_file(tmp_path):
    return write_well_file(tmp_path / "MHD_64_test.hdf5")


def test_round_trip_matches_the_hdf5_metadata(mhd_file):
    """Shapes, channels and times come from the file, and the values come back in the dense-volume axis order."""
    volumes = wa.load_well_volumes(mhd_file, trajectory=1)
    with h5py.File(mhd_file, "r") as f:
        n_time = len(f["dimensions/time"])
        density = f["t0_fields/density"][1]
        field = f["t1_fields/magnetic_field"][1]
        times = f["dimensions/time"][()]

    nx, ny, nz = density.shape[1:]
    assert volumes.dataset_name == "MHD_64"
    assert volumes.spatial_dims == ["x", "y", "z"]
    assert volumes.ndim == 3
    assert volumes.channels == ["density", "magnetic_field[0]", "magnetic_field[1]", "magnetic_field[2]"]
    assert volumes.frames.shape == (n_time, 4, nz, ny, nx)          # (T, C, z, y, x): x is the fastest axis
    assert volumes.frames.dtype == np.float32
    np.testing.assert_allclose(volumes.times, times, rtol=0, atol=0)

    # x, y, z in the file; z, y, x out of it.
    np.testing.assert_allclose(volumes.frames[:, 0], density.transpose(0, 3, 2, 1), rtol=0, atol=0)
    for c in range(3):
        np.testing.assert_allclose(volumes.frames[:, 1 + c], field[:, c].transpose(0, 3, 2, 1), rtol=0, atol=0)


def test_a_hand_picked_channel_keeps_its_name_and_its_values(mhd_file):
    volumes = wa.load_well_volumes(mhd_file, channels=[("magnetic_field", 2), ("density", None)])
    assert volumes.channels == ["magnetic_field[2]", "density"]
    assert volumes.frames.shape == (5, 2, 2, 3, 4)
    with h5py.File(mhd_file, "r") as f:
        raw = f["t1_fields/magnetic_field"][0][:, 2].transpose(0, 3, 2, 1)
    np.testing.assert_allclose(volumes.frames[:, 0], raw, rtol=0, atol=0)


def test_channel_names_reads_metadata_only(mhd_file):
    assert wa.channel_names(mhd_file) == ["density", "magnetic_field[0]", "magnetic_field[1]", "magnetic_field[2]"]


@pytest.mark.parametrize("wanted, message", [
    ([("pressure", None)], "has no field 'pressure'"),
    ([("density", 0)], "is a scalar field"),
    ([("magnetic_field", None)], "is a vector field with 3 components"),
    ([("magnetic_field", 7)], "has components 0..2"),
])
def test_a_channel_that_does_not_exist_says_what_does(mhd_file, wanted, message):
    with pytest.raises(BadValue, match=message):
        wa.load_well_volumes(mhd_file, channels=wanted)


def test_a_field_without_a_time_axis_is_refused_rather_than_reshaped(tmp_path):
    """A time-invariant field has no time axis; silently reading axis 0 as time would shift every channel."""
    path = write_well_file(tmp_path / "MHD_64_static.hdf5")
    with h5py.File(path, "a") as f:
        t0 = f["t0_fields"]
        t0.attrs["field_names"] = np.array([b"density", b"static"])
        t0.create_dataset("static", data=np.ones((2, 4, 3, 2), dtype=np.float32)).attrs["time_varying"] = False
    with pytest.raises(BadValue, match="does not vary in time"):
        wa.load_well_volumes(path, channels=[("static", None)])


def test_trajectory_out_of_range_is_an_index_error(mhd_file):
    with pytest.raises(IndexError):
        wa.load_well_volumes(mhd_file, trajectory=9)


def test_persistence_baseline_has_a_closed_form(mhd_file):
    """``u(t+1) = u(t)`` on ``density = a(t) cos(2 pi y / ny)``: VRMSE at step t is ``|a(t+1) - a(t)| / a(t+1)``."""
    volumes = wa.load_well_volumes(mhd_file, channels=[("density", None)])
    score = wa.persistence_baseline(volumes)
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    expected = np.abs(np.diff(a)) / a[1:]
    np.testing.assert_allclose(score["vrmse_curve"], expected, rtol=1e-9)
    assert score["vrmse"] == pytest.approx(expected.mean(), rel=1e-9)
    # nRMSE divides by the field's own RMS, sqrt(mean(a(t+1)^2 cos^2)) = a(t+1)/sqrt(2), and the ratio is the same.
    np.testing.assert_allclose(score["nrmse_curve"], expected, rtol=1e-9)
    assert score["spectral_mse"] > 0                     # the error is a pure amplitude change on one shell


def test_the_summary_needs_three_time_levels(tmp_path):
    path = write_well_file(tmp_path / "MHD_64_two.hdf5", n_time=2, amplitudes=(1.0, 2.0))
    with pytest.raises(BadValue, match="at least 3 time levels"):
        wa.persistence_baseline(wa.load_well_volumes(path))


def test_file_urls_are_the_resolve_form_the_range_reader_streams():
    url = wa.well_file_url("shear_flow")
    assert url == ("https://huggingface.co/datasets/polymathic-ai/shear_flow/resolve/main/data/train/"
                   "shear_flow_Reynolds_1e4_Schmidt_1e-1.hdf5")
    assert wa.well_file_url("MHD_64", filename="MHD_64_1.hdf5", split="test").endswith(
        "/MHD_64/resolve/main/data/test/MHD_64_1.hdf5")
    with pytest.raises(BadValue, match="published as several files"):
        wa.well_file_url("MHD_64")                       # the card only knows a glob: the caller must choose
    with pytest.raises(BadValue, match="unknown The Well dataset"):
        wa.well_file_url("not_a_scenario")


def test_every_well_dataset_is_registered_in_the_catalog_with_its_licence():
    from pinneapple_catalog import get_resource, list_resources
    from pinneapple_data.datasets.the_well import SCENARIOS

    registered = {r.id for r in list_resources(kind="dataset") if r.id.startswith("the_well/")}
    assert len(registered) == 24
    assert {f"the_well/{name}" for name in SCENARIOS} <= registered     # every scenario this reader has a card for
    # The four datasets whose cards carry no licence tag do not inherit the collection's CC BY 4.0.
    for dataset in ("MHD_64", "euler_multi_quadrants_openBC", "turbulent_radiative_layer_3D",
                    "supernova_explosion_128"):
        res = get_resource(f"the_well/{dataset}")
        assert res.research_only and res.commercial == "unverified"
    licensed = get_resource("the_well/shear_flow")
    assert not licensed.research_only
    assert licensed.hf_repo == ("polymathic-ai/shear_flow", "dataset")


def test_binned_spectral_mse_keeps_the_power_and_localises_the_error():
    """The Well's binned spectral MSE: 16 log-spaced wavenumber bins over the radially averaged power spectrum."""
    n = 64
    x = 2 * np.pi * np.arange(n) / n
    target = np.cos(3 * x)
    pred = target + 0.2 * np.cos(20 * x)
    r = binned_spectral_mse(pred, target, ndim=1)
    assert len(r.edges) == 17 and np.all(np.diff(r.edges) > 0)      # 16 log-spaced bins, increasing
    assert r.counts.sum() == 33                                     # shells 0 .. n/2 of a 64-point grid
    np.testing.assert_allclose((r.counts * r.pred).sum(), np.mean(pred ** 2), rtol=1e-12)
    np.testing.assert_allclose((r.counts * r.target).sum(), np.mean(target ** 2), rtol=1e-12)
    top = int(np.nanargmax(r.mse))
    assert r.edges[top] <= 20 < r.edges[top + 1]                    # the error is at m = 20, and nowhere else
    assert np.nansum(np.delete(r.mse, top)) == pytest.approx(0.0, abs=1e-18)
    assert binned_spectral_mse(target, target, ndim=1).headline == pytest.approx(0.0, abs=1e-18)


def test_binned_spectral_mse_in_two_dimensions_averages_the_spectrum_by_shell():
    n = 24
    xs = 2 * np.pi * np.arange(n) / n
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    target = np.cos(2 * X) + np.cos(3 * Y)
    r = binned_spectral_mse(target, target, ndim=2)
    assert r.counts.sum() == int(np.floor(np.sqrt(2) * n / 2)) + 1
    assert r.headline == pytest.approx(0.0, abs=1e-18)
