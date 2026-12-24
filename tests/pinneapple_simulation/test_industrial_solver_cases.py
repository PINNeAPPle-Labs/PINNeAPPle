"""Native industrial starter workflows (explicitly optional executables)."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "examples/industrial_solver_cases/run.py"
_spec = importlib.util.spec_from_file_location("industrial_solver_cases", SCRIPT)
cases = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cases
_spec.loader.exec_module(cases)


@pytest.mark.parametrize(("name", "params"), [
    ("heat_exchanger", {"pressure_drop_pa": -1.}),
    ("heat_exchanger", {"hot_bulk_k": 250.}),
    ("drill_pipe", {"inner_radius_m": .07}),
    ("drill_pipe", {"sectors": 17}),
    ("furnace_wall", {"steps": True}),
    ("furnace_wall", {"duration_s": float("nan")}),
    ("furnace_wall", {"initial_k": 5000}),
    ("oil_reservoir", {"porosity": 1.2}),
    ("oil_reservoir", {"production_bhp_bar": 250.}),
    ("oil_reservoir", {"unknown": 2}),
])
def test_reject_bad_parameters(name, params):
    with pytest.raises(ValueError):
        cases.config_for(name, params)


def test_annular_deck_geometry_and_nodal_loading():
    c = cases.DrillPipe()
    deck, area = cases.pipe_deck(c)
    expected = c.sectors*.5*np.sin(2*np.pi/c.sectors)*(c.outer_radius_m**2-c.inner_radius_m**2)
    assert area == pytest.approx(expected)
    lines = deck.split("*CLOAD\n")[1].split("*NODE FILE")[0].strip().splitlines()
    assert len(lines) == c.sectors*(c.radial_cells+1)
    assert sum(float(x.split(",")[2]) for x in lines) == pytest.approx(c.axial_force_n)
    assert all(x.split(",")[1] == "3" for x in lines)


def test_fresh_output_required(tmp_path):
    with pytest.raises(FileExistsError):
        cases.run_case("drill_pipe", {}, tmp_path)


def _native_fenics():
    pytest.importorskip("dolfinx")
    pytest.importorskip("petsc4py")


def _assert_output(out, result):
    with np.load(out/"fields.npz") as data:
        assert len(data.files) > 3
        assert all(np.isfinite(data[x]).all() for x in data.files)
    payload = json.loads((out/"summary.json").read_text())
    assert payload["configuration"] == result["configuration"]
    assert payload["provenance"]


@pytest.mark.parametrize("params", [{}, {"pressure_drop_pa": 25., "wall_thickness_m": .04,
                                       "hot_film_w_m2_k": 1000.}])
def test_heat_exchanger_native(tmp_path, params):
    _native_fenics()
    if not all(shutil.which(x) for x in ("simpleFoam", "blockMesh")):
        pytest.skip("native OpenFOAM not installed")
    out = tmp_path/"hx"
    r = cases.run_case("heat_exchanger", params, out)
    _assert_output(out, r)
    assert r["mean_velocity_m_s"] > 0
    assert r["plate_temperature_max_error_k"] < 1.e-6
    with np.load(out/"fields.npz") as data:
        assert data["coolant_volume_m3"].sum() == pytest.approx(.075, rel=1.e-7)


@pytest.mark.parametrize("params", [{}, {"axial_force_n": 50000., "outer_radius_m": .065,
                                       "sectors": 16, "young_modulus_pa": 190.e9}])
def test_drill_pipe_native(tmp_path, params):
    if not shutil.which("ccx"):
        pytest.skip("native CalculiX not installed")
    out = tmp_path/"pipe"
    r = cases.run_case("drill_pipe", params, out)
    _assert_output(out, r)
    assert r["relative_tip_error"] < 5.e-5


@pytest.mark.parametrize("params", [{}, {"conductivity_w_m_k": 4., "hot_bulk_k": 1200.,
                                        "duration_s": 7200., "thickness_m": .3}])
def test_furnace_wall_native(tmp_path, params):
    _native_fenics()
    out = tmp_path/"wall"
    r = cases.run_case("furnace_wall", params, out)
    _assert_output(out, r)
    assert r["steady_max_error_k"] < 1.e-6
    assert r["configuration"]["cold_bulk_k"] <= r["final_min_temperature_k"]
    assert r["final_max_temperature_k"] <= r["configuration"]["hot_bulk_k"]


@pytest.mark.parametrize("params", [{}, {"cells_x": 6, "lower_perm_md": 20., "upper_perm_md": 90.,
                                        "injection_rate_m3_day": 5., "duration_days": 6.}])
def test_oil_reservoir_native(tmp_path, params):
    if not shutil.which("flow"):
        pytest.skip("native OPM Flow not installed")
    out = tmp_path/"reservoir"
    r = cases.run_case("oil_reservoir", params, out)
    _assert_output(out, r)
    with np.load(out/"fields.npz") as data:
        assert data["pressure_pa"].shape[1:] == (r["configuration"]["cells_x"], 2, 2)
        assert data["time_s"][-1] == pytest.approx(r["configuration"]["duration_days"] * 86400)
        assert np.allclose(data["water_saturation"] + data["oil_saturation"], 1.)
        assert np.all((data["water_saturation"] >= 0) & (data["water_saturation"] <= 1))
