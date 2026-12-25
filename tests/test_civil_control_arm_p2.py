"""Optional higher-order comparison for civilian arm coupon."""

import pytest

from pinneapple_simulation.numerical_solvers.civil_control_arm_lab import CivilArmConfig
from pinneapple_simulation.numerical_solvers.civil_control_arm_p2 import solve_p2


def test_p2_uniform_traction_beam_and_ledger():
    pytest.importorskip("gmsh")
    c = CivilArmConfig(mesh_size_m=0.012)
    r, d = solve_p2(c, beam=True)
    assert r["tet10"].shape[1] == 10
    assert d["min_sampled_jacobian"] > 0
    assert d["force_relative"] < 1e-7
    assert d["energy_relative"] < 1e-7
    assert d["beam_tip_relative_error"] < 0.08


def test_p2_curved_arm_geometry_and_balance():
    pytest.importorskip("gmsh")
    c = CivilArmConfig(mesh_size_m=0.013)
    r, d = solve_p2(c)
    assert set(r["boundary_group"]) == {0, 1, 2, 3}
    assert d["force_relative"] < 1e-7 and d["moment_relative"] < 1e-7
    assert d["weak_relative"] < 1e-7 and d["energy_relative"] < 1e-7
    assert d["bore_or_beam_area_relative"] < 0.05
    assert d["max_gauss_amplitude_pa"] > 0
