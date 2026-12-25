from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.classroom_dielectric_differential import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.classroom_dielectric_differential import (
    DielectricConfig,
    audit,
    exact,
    mesh,
    resistance,
    solve,
)


@pytest.mark.parametrize("fraction", [0.43, 0.51, 0.637])
def test_unfitted_piecewise_linear_exact_limit(fraction):
    c = DielectricConfig(interface_fraction=fraction, perturbation=0.0)
    r = solve(c)
    d = audit(c, r)
    assert d["analytic_potential_relative_l2"] < 1e-11
    assert d["analytic_interface_link_flux_relative_l2"] < 1e-11
    assert d["integrated_right_flux"] == pytest.approx(
        -c.width * c.voltage_v / resistance(c, c.length), rel=1e-11
    )


def test_manufactured_nontrivial_conservative():
    c = DielectricConfig()
    d = audit(c, solve(c))
    assert (
        max(
            d[k]
            for k in (
                "local_flux_relative",
                "global_flux_relative",
                "side_flux_relative",
                "quadratic_identity_relative",
                "voltage_range_excess_scaled",
            )
        )
        < 1e-9
    )
    assert d["transverse_flux_density_mean"] > 0.0
    assert d["analytic_potential_relative_l2"] < 0.01


def test_refinement():
    err = []
    for n in (1, 2, 3, 4):
        c = DielectricConfig(nx=12 * n, ny=10 * n)
        err.append(audit(c, solve(c))["analytic_potential_relative_l2"])
    assert err[-1] < err[1] < err[0]


def test_independent_analytic_interface_flux_continuity():
    c = DielectricConfig()
    x = c.length * c.interface_fraction
    point = np.array([[x, 0.3 * c.width]])
    h = 1e-6
    u, f = exact(c, point)
    left_value = exact(c, point - np.array([h, 0.0]))[0]
    r = exact(c, point + np.array([h, 0.0]))[0]
    np.testing.assert_allclose(-c.eps_left * (u - left_value) / h, f, rtol=1e-5)
    np.testing.assert_allclose(-c.eps_right * (r - u) / h, f, rtol=1e-5)


@pytest.mark.parametrize(
    "key,val",
    [
        ("voltage_v", 1.01),
        ("perturbation", 0.2),
        ("interface_fraction", 0.99),
        ("eps_left", 0.0),
        ("nx", 3),
    ],
)
def test_scope(key, val):
    with pytest.raises(ValueError):
        mesh(replace(DielectricConfig(), **{key: val}))


def test_archive_and_learned_raw_field(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "case")
    f = tmp_path / "case" / "native_fields.npz"
    assert audit_native(f, {}, {}, q, y)["flux_archive_relative"] == 0.0
    assert predicted_ledger(DielectricConfig(), y)["local_flux_relative"] < 1e-9
    wrong = y.copy()
    wrong[0, 0] = 2.0
    assert predicted_ledger(DielectricConfig(), wrong)["voltage_range_excess_scaled"] > 0
    with np.load(f) as a:
        r = {k: a[k] for k in a.files}
    r["flux_x"][1, 1] += 0.1
    np.savez_compressed(f, **r)
    assert audit_native(f, {}, {}, q, y)["flux_archive_relative"] > 0
    r["conductance_x"][0, 0] *= 2
    np.savez_compressed(f, **r)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(f, {}, {}, q, y)


def test_legacy_differential_untouched():
    from pinneapple_physics.pde_environment.presets.electromagnetics import (
        em_two_dielectric_capacitor_differential,
    )

    assert em_two_dielectric_capacitor_differential().pde.kind == "electrostatics"
