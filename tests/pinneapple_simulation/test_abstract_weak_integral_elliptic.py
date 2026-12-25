from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.abstract_weak_integral_elliptic import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.abstract_weak_integral_elliptic import (
    WeakIntegralConfig,
    audit,
    exact,
    mesh,
    solve,
)


def test_actual_weak_identity_and_natural_boundary():
    c = WeakIntegralConfig()
    r = solve(c)
    d = audit(c, r)
    assert np.linalg.norm(r["natural_load"]) > 0
    assert (
        max(
            d[k]
            for k in (
                "weak_residual_relative",
                "dirichlet_relative",
                "weak_energy_relative",
                "global_balance_relative",
                "mesh_measure_relative",
            )
        )
        < 1e-9
    )
    assert d["analytic_l2_relative"] < 0.01
    assert d["analytic_h1_seminorm_relative"] < 0.1
    assert d["analytic_net_dirichlet_flux_relative"] < 0.01


def test_independent_manufactured_analytic_differential():
    c = WeakIntegralConfig()
    q = np.array([[0.35, 0.42], [0.81, 0.64]])
    e = 1e-4
    u, _, rhs = exact(c, q)
    lap = sum((exact(c, q + e * v)[0] - 2 * u + exact(c, q - e * v)[0]) / e**2 for v in np.eye(2))
    np.testing.assert_allclose(-lap + c.reaction * u, rhs, rtol=1e-6)
    lower = q.copy()
    lower[:, 1] = 0
    upper = q.copy()
    upper[:, 1] = c.width
    np.testing.assert_allclose(exact(c, lower)[1][:, 1], exact(c, upper)[1][:, 1], rtol=1e-12)


def test_spatial_refinement():
    l2 = []
    h1 = []
    for n in (1, 2, 4):
        c = WeakIntegralConfig(nx=8 * n, ny=6 * n)
        d = audit(c, solve(c))
        l2.append(d["analytic_l2_relative"])
        h1.append(d["analytic_h1_seminorm_relative"])
    assert np.all(np.array(l2[1:]) < 0.3 * np.array(l2[:-1]))
    assert np.all(np.array(h1[1:]) < 0.6 * np.array(h1[:-1]))


@pytest.mark.parametrize(
    "k,v", [("length", 0.0), ("slope", 2.0), ("reaction", -1.0), ("amplitude", np.nan), ("nx", 2)]
)
def test_invalid(k, v):
    with pytest.raises(ValueError):
        mesh(replace(WeakIntegralConfig(), **{k: v}))


def test_native_tamper_and_unmodified_prediction(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "case")
    f = tmp_path / "case" / "native_fields.npz"
    assert audit_native(f, {}, {}, q, y)["weak_residual_relative"] < 1e-9
    assert predicted_ledger(WeakIntegralConfig(), y)["weak_residual_relative"] < 1e-9
    wrong = y.copy()
    wrong[0, 0] = 1
    assert predicted_ledger(WeakIntegralConfig(), wrong)["dirichlet_relative"] > 1.0
    with np.load(f) as a:
        r = {k: a[k] for k in a.files}
    r["natural_load"][3] += 0.1
    np.savez_compressed(f, **r)
    assert audit_native(f, {}, {}, q, y)["natural_load_archive_relative"] > 0.0
    r["triangles"][0, 0] += 1
    np.savez_compressed(f, **r)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(f, {}, {}, q, y)
