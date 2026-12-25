from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_building_box import (
    audit_native,
    predicted_gates,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_building_box import (
    BuildingBoxConfig,
    audit,
    beam_limit,
    solve,
)


def test_hollow_geometry_force_energy():
    c = BuildingBoxConfig()
    r = solve(c)
    d = audit(c, r)
    assert d["volume_relative"] < 1e-10
    assert d["moment_relative"] < 1e-7
    assert d["energy_relative"] < 1e-7
    assert d["beam_tip_relative_error"] < 0.03
    assert d["tip_deflection_m"] > 0
    assert np.isclose(r["load_n"][:, 2].sum(), -beam_limit(c)["reaction_n"])
    center = r["nodes_m"][r["elements"]].mean(1)
    assert np.all(
        (abs(center[:, 1]) > c.width_m / 2 - c.wall_m)
        | (abs(center[:, 2]) > c.height_m / 2 - c.wall_m)
    )


def test_archive_tamper_and_predicted_gate(tmp_path):
    c = BuildingBoxConfig(longitudinal=6, web_cells=2)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    a = audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, y, config=c)
    assert a["force_relative"] < 1e-7
    assert predicted_gates(c, q, y)["weak_force_relative"] < 1e-7
    bad = y.copy()
    bad[:, 2] *= 1.2
    assert predicted_gates(c, q, bad)["weak_force_relative"] > 0.05
    with pytest.raises(ValueError):
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, bad, config=c)


def test_linear_response_and_slender_limit():
    c = BuildingBoxConfig(length_m=3.2, distributed_load_n_m=15.0, longitudinal=24)
    r = solve(c)
    a = audit(c, r)
    assert a["beam_tip_relative_error"] < 0.015
    r2 = solve(replace(c, distributed_load_n_m=30.0))
    np.testing.assert_allclose(r2["displacement_m"], 2 * r["displacement_m"], rtol=1e-8, atol=1e-12)
    with pytest.raises(ValueError):
        solve(replace(c, wall_m=0.05))


def test_native_material_replay_rejects_false_stress():
    c = BuildingBoxConfig(longitudinal=6, web_cells=2)
    r = solve(c)
    r["stress_pa"] *= 1.01
    with pytest.raises(ValueError):
        audit(c, r)
