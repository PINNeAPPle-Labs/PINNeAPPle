"""Gridap contract tests and opt-in actual native FEM verification."""
import os

import numpy as np
import pytest

from pinneapple_simulation.julia.gridap import PROJECT, rectangle_heat
from pinneapple_simulation.julia.packages import PackageRuntime
from pinneapple_simulation.julia.runtime import JuliaNotAvailable


def test_packaged_files():
    assert PROJECT.is_file()
    assert PROJECT.with_name("gridap_heat.jl").is_file()


def test_missing_runtime(tmp_path):
    with pytest.raises(JuliaNotAvailable):
        rectangle_heat(PackageRuntime(tmp_path,executable="not-existing-julia"))


@pytest.mark.parametrize("kwargs",[{"nx":3},{"ny":True},{"nx":129},
    {"conductivity":0.},{"length":np.nan},{"height":-1},{"amplitude":0}])
def test_validation(kwargs,tmp_path):
    with pytest.raises(ValueError):
        rectangle_heat(PackageRuntime(tmp_path),**kwargs)


@pytest.fixture(scope="module")
def runtime():
    project=os.environ.get("PINNEAPPLE_JULIA_GRIDAP_PROJECT")
    if not project:
        pytest.skip("Set PINNEAPPLE_JULIA_GRIDAP_PROJECT to an instantiated Gridap project")
    return PackageRuntime(project,os.getenv("PINNEAPPLE_JULIA_EXE","julia"),timeout=900)


def test_gridap_native_rectangular_mesh_refinement(runtime):
    results=[rectangle_heat(runtime,nx=n,ny=n,length=1.5,height=.75) for n in (8,16,32)]
    errors=[r["relative_l2_elevation"] for r in results]
    flux_error=[abs(r["boundary_integral"]-r["exact_source_integral"])/r["exact_source_integral"] for r in results]
    assert errors[2] < errors[1] < errors[0] < .05
    assert errors[0]/errors[1] > 3
    assert errors[1]/errors[2] > 3
    assert flux_error[2] < flux_error[1] < flux_error[0]
    for r in results:
        assert abs(r["source_integral"]-r["exact_source_integral"])/r["exact_source_integral"] < 1e-6
