"""Thermal factory contracts and opt-in real native-solver lineage checks."""
from __future__ import annotations

import hashlib
import json
import shutil
from importlib.util import find_spec
from zipfile import ZipFile

import numpy as np
import pytest
from pinneapple_neural.lpm_pipeline import DesignSpec

from examples.industrial_lpm.thermal import (
    CASE_NAMES,
    _box_surface,
    _exchanger_surface,
    make,
)


def _midpoint(problem):
    def middle(bounds):
        return {name: (lo+hi)/2 for name, (lo, hi) in bounds.items()}
    return DesignSpec(middle(problem.geometry_params), middle(problem.operating_params), 0, "custom-0000000")


def test_design_surface_normals():
    points, normals, groups = _exchanger_surface((.01, .012, .025), .08)
    assert points.shape == normals.shape and points.shape[1] == 3
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
    radial = (points[:, :2]*normals[:, :2]).sum(axis=1)
    assert np.all(radial[groups == "wall_inner"] < 0)
    assert np.all(radial[groups == "wall_outer"] > 0)
    assert np.all(radial[groups == "domain_outer"] > 0)
    assert np.all(normals[groups == "end_z0", 2] == -1)
    assert np.all(normals[groups == "end_zL", 2] == 1)
    assert len(np.unique(points, axis=0)) == len(points)

    size = (.2, .5, .7)
    points, normals, groups = _box_surface(size)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
    for i, ax in enumerate(("x", "y", "z")):
        assert np.all(points[groups == ax+"-", i] == 0)
        assert np.all(points[groups == ax+"+", i] == size[i])
        assert np.all(normals[groups == ax+"-", i] == -1)
        assert np.all(normals[groups == ax+"+", i] == 1)
    assert len(np.unique(points, axis=0)) == len(points)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_thermal_contract_is_parameterized_and_portable(name, tmp_path):
    problem, simulate = make(name, tmp_path)
    spec = _midpoint(problem)
    assert problem.name == name and problem.dim == 3 and callable(simulate)
    assert len(problem.geometry_params) >= 3 and len(problem.operating_params) >= 5
    assert problem.field_names == ("temperature_k",) and problem.field_units == ("K",)
    problem.validate_parameters(spec)
    assert problem.reference.implements == "solver"
    assert not list(tmp_path.iterdir())  # defining a problem does not run a solver


@pytest.mark.skipif(not all(shutil.which(x) for x in ("blockMesh", "splitMeshRegions", "checkMesh", "chtMultiRegionFoam")),
                    reason="native CHT runtime not installed")
def test_cht_native_query_labels_and_input_archive(tmp_path):
    problem, simulate = make("exchanger_cht", tmp_path)
    spec = _midpoint(problem)
    case = simulate(spec)
    assert case.spec is spec
    case.design(problem)
    data_dir = tmp_path/spec.label
    meta = json.loads((data_dir/"provenance.json").read_text())
    assert meta["training_report_time_s"] == 8.
    with ZipFile(data_dir/"native_input.zip") as z:
        hashes = {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
    assert hashes == meta["source"]["input_sha256"]
    with np.load(data_dir/"native_fields.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(case.query, saved["lpm_query_m"])
        np.testing.assert_array_equal(case.target, saved["lpm_temperature_k"])
        for region in ("hot", "cold", "wall"):
            mask = saved["lpm_query_region"] == region
            np.testing.assert_array_equal(case.query[mask], saved[f"{region}_cell_centres_m"])
            np.testing.assert_array_equal(case.target[mask], saved[f"{region}_temperature_k"][-1])
        assert "wall_velocity_m_s" not in saved and "wall_pressure_pa" not in saved


@pytest.mark.skipif(find_spec("dolfinx") is None, reason="native DOLFINx runtime not installed")
def test_wall_history_and_training_report_time(tmp_path):
    problem, simulate = make("furnace_wall", tmp_path)
    spec = _midpoint(problem)
    case = simulate(spec)
    assert case.spec is spec
    case.design(problem)
    data_dir = tmp_path/spec.label
    meta = json.loads((data_dir/"provenance.json").read_text())
    assert meta["training_report_time_s"] == pytest.approx(spec.operating["report_time_s"])
    assert all(check["ksp_reason"] > 0 for check in meta["diagnostics"])
    with np.load(data_dir/"native_fields.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(case.query, saved["dof_coordinates_m"])
        np.testing.assert_array_equal(case.target, saved["temperature_k"][-1])
        assert len(saved["time_s"]) == 17 and saved["time_s"][0] == 0
        assert saved["cell_heat_flux_w_m2"].shape[-1] == 3
        assert saved["cell_coordinates_m"].shape[0] == saved["cell_heat_flux_w_m2"].shape[1]
