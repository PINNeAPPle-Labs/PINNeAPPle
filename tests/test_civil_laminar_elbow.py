"""Checks for the isolated laminar civil elbow campaign."""
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/industrial/civil_laminar_elbow/run.py"
SPEC = importlib.util.spec_from_file_location("civil_laminar_elbow", SOURCE)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_native_phi_parser_is_fail_closed():
    text = "internalField nonuniform List<scalar> 3 ( 0.1 -0.2 0.3 );"
    assert np.allclose(study.phi_internal(text, 3), [.1, -.2, .3])
    with pytest.raises(ValueError, match="count mismatch"):
        study.phi_internal(text, 4)
    assert np.all(study.phi_internal("internalField uniform 0;", 3) == 0)


def test_frozen_geometry_groups():
    ds = study.designs()
    assert ds == study.designs()
    assert len({(p["D"], p["R"]) for p in ds}) == 20
    assert sorted(i for group in study.SPLIT.values() for i in group) == list(range(20))


def test_real_native_elbow(tmp_path):
    if not shutil.which("simpleFoam") or not shutil.which("blockMesh"):
        pytest.skip("native OpenFOAM required")
    x, y, m = study.native({"D": .04, "Re": 100., "R": 2.}, tmp_path / "case", density=0)
    assert x.shape == (48, 4) and y.shape == (48, 2)
    assert m["mesh_ok"] and m["solver_converged"]
    assert m["global_flux_error"] < 1e-5
    assert m["cell_flux_max_over_inlet"] < 1e-5
    assert m["wall_speed_m_s"] == 0.
    assert m["section_pressure_drop_normalized"] > 0.
