import numpy as np
import pytest

from pinneapple_simulation.numerical_solvers.transient_thermal import solve_heat


def run(initial=300, ambient=1000, cells=(11, 11), **kwargs):
    return solve_heat([0.15]*len(cells), cells, initial, ambient, 60,
                      conductivity=35, density=7800, heat_capacity=600,
                      h=30, emissivity=0.8, **kwargs)


@pytest.mark.parametrize("cells", [(11,), (11, 11)])
def test_equilibrium(cells):
    result = run(500, 500, cells)
    np.testing.assert_allclose(result["temperature_k"], 500)


def test_heating_conservation():
    result = run()
    field = result["temperature_k"]
    assert 300 < field[5, 5] < field[0, 0] < 1000
    assert result["energy_relative_error"] < 1e-8
    np.testing.assert_allclose(field, field[::-1, :])


def test_cooling():
    result = run(1000, 300)
    assert 300 < result["temperature_k"][0, 0] < 1000
    assert result["energy_in_j"] < 0
    assert result["energy_relative_error"] < 1e-8


def test_3d_nonlinear_asymmetric():
    result = solve_heat([0.15, 0.15, 0.3], [7, 7, 9], 300, 1000, 60,
                        conductivity=35, density=7800, heat_capacity=600,
                        h=30, emissivity=0.8,
                        face_conditions={(2, 0): (300, 0, 0)},
                        material_table=[[300, 45, 500], [700, 35, 650], [1100, 25, 800]])
    field = result["temperature_k"]
    assert field.shape == (7, 7, 9)
    assert field[:, :, -1].mean() > field[:, :, 0].mean()
    assert result["energy_relative_error"] < 1e-8
