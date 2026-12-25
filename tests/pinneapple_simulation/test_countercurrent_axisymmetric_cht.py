from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.countercurrent_axisymmetric_cht import (
    audit_native,
    native_check,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.countercurrent_axisymmetric_cht import (
    CHTConfig,
    audit,
    axes,
    manufactured_conduction,
    mesh,
    radial_profiles,
    solve,
)


def small():
    return CHTConfig(nr_hot=4, nr_wall=2, nr_cold=4, nz=16, steps=20)


def test_profiles_independent_quadrature():
    c = small()
    r, _ = axes(c)
    a = c.inner_radius_m
    b = a + c.wall_thickness_m
    R = b + c.cold_gap_m
    from scipy.integrate import quad

    expected = []
    for lo, hi in zip(r[:-1], r[1:], strict=False):
        if hi <= a:
            expected.append(
                c.hot_mass_kg_s * quad(lambda x: x * (a * a - x * x), lo, hi)[0] / (a**4 / 4)
            )
        elif lo >= b:

            def fun(x):
                return x * (R * R - x * x - (R * R - b * b) * np.log(R / x) / np.log(R / b))

            expected.append(-c.cold_mass_kg_s * quad(fun, lo, hi)[0] / quad(fun, b, R)[0])
        else:
            expected.append(0.0)
    np.testing.assert_allclose(radial_profiles(c, r), expected, atol=1e-13, rtol=1e-12)


def test_native_conservation_and_independent_manufactured():
    c = small()
    result = solve(c)
    d = audit(c, result)
    native_check(d)
    assert d["hot_wall_heat_j"] > 0 and d["wall_cold_heat_j"] > 0
    assert d["hot_advective_loss_w"] > 0 and d["cold_advective_gain_w"] > 0
    fine = replace(c, nr_hot=8, nr_wall=4, nr_cold=8, nz=32)
    assert manufactured_conduction(fine) < manufactured_conduction(c)


def test_uniform_exact():
    c = replace(small(), hot_inlet_k=300.0, cold_inlet_k=300.0)
    r = solve(c)
    np.testing.assert_allclose(r["temperature_k"], 300.0, atol=2e-9, rtol=0)
    native_check(audit(c, r))


def test_archive_and_prediction(tmp_path):
    c = small()
    p = tmp_path / "case"
    _, _, q, y = simulate_native({}, {}, p, config=c)
    d = audit_native(p / "native_fields.npz", {}, {}, q, y, config=c)
    native_check(d)
    assert predicted_ledger(c, q, y)["local_energy_relative"] < 1e-7
    bad = y.copy()
    bad[0, 0] += 100
    assert predicted_ledger(c, q, bad)["temperature_bound_k"] > 0
    with pytest.raises(ValueError, match="archive mismatch"):
        audit_native(p / "native_fields.npz", {}, {}, q, bad, config=c)
    r = solve(c)
    r["radial_heat_w"][0, 1, 1] += 1
    with pytest.raises(ValueError, match="face flux mismatch"):
        audit(c, r)


def test_mesh_geometry():
    c = small()
    m = mesh(c)
    assert m["capacity_j_k"].shape == (10, 16)
    assert m["volume_m3"].sum() > 0
    np.testing.assert_allclose(m["volume_m3"].sum(), np.pi * m["r_faces_m"][-1] ** 2 * c.length_m)
