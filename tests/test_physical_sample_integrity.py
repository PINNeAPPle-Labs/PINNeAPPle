"""Neutral small fixtures for shared data integrity; not simulation datasets."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr

from pinneapple_data import PhysicalSample
from pinneapple_data.upd_dataset import UPDDataset
from pinneapple_data.validators import assert_valid_physical_sample, validate_physical_sample


def test_equal_shape_transposed_fields_pair_by_name():
    a = np.arange(4).reshape(2, 2)
    sample = PhysicalSample(
        xr.Dataset(
            {"u": (("x", "y"), a), "v": (("y", "x"), a.T), "target": (("y", "x"), (10 * a).T)},
            coords={"x": [2, 3], "y": [5, 7]},
        )
    )
    result = sample.to_train_dict(x_vars=["u", "v"], y_vars=["target"], coords=["y"])
    np.testing.assert_array_equal(result["x"][..., 0], a)
    np.testing.assert_array_equal(result["x"][..., 1], a)
    np.testing.assert_array_equal(result["y"][..., 0], 10 * a)
    np.testing.assert_array_equal(result["coords"]["y"], [5, 7])
    assert sample.state["v"].dims == ("y", "x")


def test_same_shape_different_physical_axes_are_rejected():
    ds = xr.Dataset({"u": (("x", "y"), np.ones((2, 2))), "target": (("a", "b"), np.ones((2, 2)))})
    with pytest.raises(ValueError, match="dimensions"):
        PhysicalSample(ds).to_train_dict(x_vars=["u"], y_vars=["target"])


def test_time_first_and_named_multidim_coordinate():
    u = np.arange(6).reshape(2, 3)
    ds = xr.Dataset(
        {"u": (("x", "time"), u), "target": (("time", "x"), u.T)},
        coords={"x": [1, 2], "time": [0.0, 1.0, 2.0], "xy": (("x", "time"), u)},
    )
    out = PhysicalSample(ds).to_train_dict(
        x_vars=["u"], y_vars=["target"], coords=["xy"], time_dim="time"
    )
    np.testing.assert_array_equal(out["x"][..., 0], u.T)
    np.testing.assert_array_equal(out["y"][..., 0], u.T)
    np.testing.assert_array_equal(out["coords"]["xy"], u.T)


@pytest.mark.parametrize("values", [[0.0, 0.0], [1.0, 0.0], [0.0, np.nan]])
def test_invalid_time_axes_rejected_by_both_public_paths(values):
    s = PhysicalSample(xr.Dataset({"u": ("time", [1.0, 2.0])}, coords={"time": values}))
    assert UPDDataset([s]).validate()["total_errors"] > 0
    with pytest.raises(ValueError, match="Time coord|Coord"):
        s.to_train_dict(x_vars=["u"], time_dim="time")


def test_missing_explicit_time_and_requested_coordinates():
    s = PhysicalSample(xr.Dataset({"u": ("time", [1.0, 2.0])}))
    with pytest.raises(ValueError, match="no actual coordinate"):
        s.to_train_dict(x_vars=["u"], time_dim="time")
    with pytest.raises(KeyError, match="Requested coordinate"):
        s.to_train_dict(x_vars=["u"], coords=["missing"])
    with pytest.raises(KeyError, match="Requested coordinate"):
        PhysicalSample({"p": np.ones(2)}).to_train_dict(x_vars=["p"], coords=["missing"])


def test_datetime_nat_and_domain_coordinate_conflict():
    d = xr.Dataset(
        {"u": ("time", [1.0, 2.0])},
        coords={"time": np.array(["2026-01-01", "NaT"], dtype="datetime64[D]")},
    )
    with pytest.raises(ValueError, match="invalid datetime"):
        PhysicalSample(d).to_train_dict(x_vars=["u"])
    d = xr.Dataset({"u": ("time", [1.0, 2.0])}, coords={"time": [0.0, 1.0]})
    s = PhysicalSample(d, domain={"type": "grid", "coords": {"time": [0.0, 2.0]}})
    with pytest.raises(ValueError, match="Conflicting coord"):
        s.to_train_dict(x_vars=["u"])


@pytest.mark.parametrize(
    "data",
    [
        np.array([1.0, np.nan]),
        torch.tensor([1.0, float("inf")]),
        np.ma.array([1.0, 2.0], mask=[False, True]),
    ],
)
def test_invalid_numeric_samples_and_training_rejected(data):
    s = PhysicalSample({"p": data}, provenance={"sample_id": "bad"})
    report = UPDDataset([s]).validate(ranges={"p": (0, 3)})
    assert report["total_errors"] == 1 and report["samples"][0]["sample_id"] == "bad"
    with pytest.raises(ValueError, match="NaN/Inf"):
        s.to_train_dict(x_vars=["p"])


@pytest.mark.parametrize(
    "provenance",
    [
        {"solver_status": "failed"},
        {"run_status": "not converged"},
        {"solver": {"converged": False}},
        {"returncode": 1},
        {"convergence": {"status": "incomplete"}},
    ],
)
def test_explicit_failed_solver_rejected_even_when_fields_finite(provenance):
    s = PhysicalSample({"p": np.ones(2)}, provenance=provenance)
    assert UPDDataset([s]).validate()["total_errors"] == 1
    with pytest.raises(ValueError, match="Explicit failed"):
        s.to_train_dict(x_vars=["p"])


def test_dict_tensor_compatibility_and_coords():
    v = torch.tensor([1.0, 2.0], requires_grad=True)
    s = PhysicalSample(
        {"p": v, "target": 2 * v, "x": np.array([4.0, 5.0])},
        domain={"type": "grid", "coords": {"time": [0.0, 1.0]}},
    )
    out = s.to_train_dict(x_vars=["p"], y_vars=["target"], coords=["x", "time"])
    assert torch.is_tensor(out["x"]) and out["x"].requires_grad
    torch.testing.assert_close(out["x"][:, 0], v)
    np.testing.assert_array_equal(out["coords"]["x"], [4.0, 5.0])
    assert out["coords"]["time"] == [0.0, 1.0]
    assert UPDDataset([s]).validate()["total_warnings"] == 0


def test_dict_row_counts_and_selected_fields():
    with pytest.raises(ValueError, match="row counts"):
        PhysicalSample({"u": np.ones(2), "v": np.ones(3)}).to_train_dict(x_vars=["u"], y_vars=["v"])
    s = PhysicalSample({"u": np.ones(2), "unselected": np.array([np.nan])})
    assert s.to_train_dict(x_vars=["u"])["x"].shape == (2, 1)
    assert UPDDataset([s]).validate()["total_errors"] == 1


def test_modern_ranges_units_and_legacy_numpy_tensor_wrapper():
    s = PhysicalSample({"p": np.array([-1.0, 2.0])}, schema={"units": {"p": "Pa"}})
    r = UPDDataset([s]).validate(
        ranges={"p": (0, 1)}, non_negative=["p"], required_units=["p"], units_policy="strict"
    )
    assert r["total_errors"] == 2 and r["total_warnings"] == 0
    legacy = SimpleNamespace(
        fields={"p": np.array([-2.0, 4.0]), "q": torch.tensor([2.0, 3.0])},
        coords={"z": np.array([2.0, 1.0])},
        meta={"upd": {"version": "0.1"}, "units": {"p": "Pa"}},
    )
    issues = validate_physical_sample(
        legacy, ranges={"p": (0, 3)}, non_negative=["p"], monotonic_dims=["p:z"]
    )
    assert len([i for i in issues if i.level == "error"]) == 3
    with pytest.raises(ValueError):
        assert_valid_physical_sample(legacy, expected_units={"p": "kPa"}, units_policy="strict")


@pytest.mark.parametrize(
    "actual,expected", [("kPa", "Pa"), ("barg", "bar"), ("°C", "K"), ("m", "s")]
)
def test_expected_units_reject_incompatible_scale_offset_and_gauge(actual, expected):
    s = PhysicalSample({"p": np.ones(2)}, schema={"units": {"p": actual}})
    with pytest.raises(ValueError, match="no implicit conversion"):
        s.to_train_dict(x_vars=["p"], expected_units={"p": expected})


def test_required_units_and_conflicting_schema_attrs():
    ds = xr.Dataset({"p": ("x", [1.0, 2.0], {"units": "Pa"})}, coords={"x": [0.0, 1.0]})
    s = PhysicalSample(ds)
    assert (
        UPDDataset([s]).validate(expected_units={"p": "Pa"}, units_policy="strict")["total_errors"]
        == 0
    )
    assert s.to_train_dict(x_vars=["p"], expected_units={"p": "Pa"})["x"].shape == (2, 1)
    bad = PhysicalSample(ds, schema={"units": {"p": "kPa"}})
    with pytest.raises(ValueError, match="Conflicting units"):
        bad.to_train_dict(x_vars=["p"])
    missing = PhysicalSample({"p": np.ones(2)})
    with pytest.raises(ValueError, match="Missing units"):
        missing.to_train_dict(x_vars=["p"], expected_units={"p": "Pa"})


@pytest.mark.parametrize(
    "faces", [np.array([[0, 1, 3]]), np.array([[-1, 1, 2]]), np.array([[0.0, 1.0, 2.0]])]
)
def test_explicit_mesh_positional_faces_indices(faces):
    s = PhysicalSample({"vertices": np.zeros((3, 3)), "faces": faces}, domain={"type": "mesh"})
    assert UPDDataset([s]).validate()["total_errors"] == 1
