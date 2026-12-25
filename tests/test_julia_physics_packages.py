"""Contract checks always run; native cases run when explicitly configured."""
import os
from pathlib import Path

import numpy as np
import pytest

from pinneapple_simulation.julia.packages import (
    PROJECT,
    PackageRuntime,
    passive_thermal_network,
    periodic_shear_flow,
)
from pinneapple_simulation.julia.runtime import JuliaNotAvailable


def thermal_args():
    return dict(capacity=[100,150,90], temperature=[350,300,280],
                edges=[[0,1],[1,2]], conductance=[9,5], end_time=20, n_points=41)


def test_optional_project_and_script_are_packaged():
    assert PROJECT.is_file()
    assert PROJECT.with_name("physics_packages.jl").is_file()


def test_missing_runtime(tmp_path):
    runtime = PackageRuntime(tmp_path, executable="nonexistent-julia-for-test")
    with pytest.raises(JuliaNotAvailable):
        periodic_shear_flow(runtime)


@pytest.mark.parametrize("kwargs", [{"n": 30},{"n": True},{"n": 1024},
                                  {"reynolds": np.nan},{"end_time": 0}])
def test_invalid_flow(kwargs,tmp_path):
    with pytest.raises(ValueError):
        periodic_shear_flow(PackageRuntime(tmp_path), **kwargs)


@pytest.mark.parametrize("kwargs", [{"capacity":[0,1,2]}, {"temperature":[350,np.nan,280]},
                                  {"edges":[[0,0],[1,2]]},{"edges":[[0,1],[1,0]]},
                                  {"edges":[[0,1],[1,3]]},{"conductance":[9,-1]},
                                  {"edges":[[0.,1.],[1.,2.]]},{"end_time":np.inf}])
def test_invalid_network(kwargs,tmp_path):
    with pytest.raises(ValueError):
        passive_thermal_network(PackageRuntime(tmp_path), **(thermal_args() | kwargs))


@pytest.fixture(scope="module")
def runtime():
    project = os.getenv("PINNEAPPLE_JULIA_PHYSICS_PROJECT")
    if not project:
        pytest.skip("Set PINNEAPPLE_JULIA_PHYSICS_PROJECT to an instantiated package project")
    return PackageRuntime(Path(project), os.getenv("PINNEAPPLE_JULIA_EXE","julia"), timeout=900)


def test_native_waterlily_shear_refinement(runtime):
    coarse = periodic_shear_flow(runtime,n=16)
    fine = periodic_shear_flow(runtime,n=32)
    assert fine["metadata"]["package"]
    assert fine["relative_l2"] < coarse["relative_l2"] < .03
    assert fine["relative_l2"] < .01
    assert fine["max_abs_divergence"] < 1e-7
    assert abs(fine["kinetic_energy"]-fine["exact_kinetic_energy"]) < .002


def test_native_networkdynamics_thermal(runtime):
    result=passive_thermal_network(runtime,**thermal_args())
    assert result["metadata"]["package"]
    assert result["max_abs_temperature_error"] < 1e-5
    assert result["relative_energy_error"] < 1e-10
    assert result["max_component_energy_error"] < 1e-10
    assert result["maximum_principle_violation"] < 1e-8
    np.testing.assert_allclose(result["temperature"][0],thermal_args()["temperature"],atol=1e-9)
    np.testing.assert_allclose(result["edge_heat"][0],[450,100],atol=1e-9)
