from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_control_arm_lab import (
    audit_native,
    prediction_gates,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_control_arm_lab import (
    CivilArmConfig,
    audit,
    damage,
    solve,
)


def test_native_arm_force_geometry_cycles():
    pytest.importorskip("gmsh")
    c = CivilArmConfig(mesh_size_m=0.013)
    r = solve(c)
    d = audit(c, r)
    assert d["force_relative"] < 1e-7 and d["moment_relative"] < 1e-7
    assert d["energy_relative"] < 1e-7 and d["weak_relative"] < 1e-7
    assert set(r["boundary_group"]) == {0, 1, 2, 3}
    assert d["max_illustrative_index"] > 0


def test_independent_uniaxial_cycle_index():
    c = CivilArmConfig()
    s = np.zeros((2, 1, 6))
    s[:, 0, 0] = [50e6, 70e6]
    amp, blocks, idx = damage(c, s)
    np.testing.assert_allclose(amp[:, 0], [50e6, 70e6])
    expected = sum(
        2 * n * (a / c.fatigue_coeff_pa) ** (-1 / c.fatigue_exponent)
        for n, a in [(c.cycles1, 50e6), (c.cycles2, 70e6)]
    )
    np.testing.assert_allclose(idx[0], expected, rtol=1e-12)


def test_archive_tamper_and_raw_cycle_gate(tmp_path):
    pytest.importorskip("gmsh")
    c = CivilArmConfig(mesh_size_m=0.013)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    assert (
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, y, config=c)[
            "energy_relative"
        ]
        < 1e-7
    )
    assert prediction_gates(c, y)["illustrative_index_identity"] < 1e-9
    bad = y.copy()
    bad[:, 4] += 0.5
    assert prediction_gates(c, bad)["illustrative_index_identity"] > 0.4
    with pytest.raises(ValueError):
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, bad, config=c)


def test_native_beam_limit_improves_and_scope():
    pytest.importorskip("gmsh")
    c = CivilArmConfig(mesh_size_m=0.013)
    co = audit(c, solve(c, beam=True), beam=True)
    f = replace(c, mesh_size_m=0.007)
    fi = audit(f, solve(f, beam=True), beam=True)
    assert fi["beam_tip_relative_error"] < co["beam_tip_relative_error"]
    assert fi["beam_tip_relative_error"] < 0.5
    with pytest.raises(ValueError):
        solve(replace(c, vertical_n=5000.0))
