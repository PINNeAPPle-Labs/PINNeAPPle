"""Independent numerical tests for the constant-kernel Fredholm reference."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from examples.industrial_lpm.fredholm_unit_exp import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_physics.closed_form.integral_equations import fredholm_unit_exp_source
from pinneapple_simulation.numerical_solvers.fredholm_unit_exp import (
    FredholmConfig,
    audit,
    exact,
    solve,
    source,
)


def test_legacy_and_independent_integral():
    c = FredholmConfig()
    x = np.linspace(0, 1, 129)
    assert np.allclose(source(c, x), fredholm_unit_exp_source(x, c.lam), atol=1e-15, rtol=0)
    assert np.array_equal(exact(c, x), np.exp(x))
    d = audit(c, solve(c))
    assert (
        max(
            d[k]
            for k in (
                "discrete_residual_relative",
                "continuous_residual_relative",
                "exact_relative_l2",
                "condition_formula_relative",
                "constant_shift_error",
            )
        )
        < 1e-12
    )
    c = FredholmConfig(length=1.13, amplitude=1.22, exponent=0.7, lam=-0.9, perturbation=0.08)
    r = solve(c)
    # Integral of the source and exact inverse of rank-one projection.
    m = quad(lambda s: float(source(c, s)), 0, c.length)[0] / c.gap
    assert np.allclose(r["field"], source(c, r["query"]) + c.lam * m, rtol=1e-12)
    assert np.linalg.matrix_rank(np.eye(len(r["nodes"])) - r["weighted_matrix"], tol=1e-10) == 1


@pytest.mark.parametrize("rule", ["gauss", "midpoint", "trapezoid"])
def test_continuous_singularity_and_amplification(rule):
    c = FredholmConfig(lam=0.99, perturbation=0.003, rule=rule, order=64)
    assert np.isclose(exact(c, np.array([0.0]))[0] - 1, 0.3)
    assert np.isclose(audit(c, solve(c))["continuous_condition"], 100)
    for perturbation in (0.0, 0.003):
        with pytest.raises(ValueError, match="Continuous singular"):
            solve(replace(c, lam=1.0, perturbation=perturbation))
    with pytest.raises(ValueError, match="Continuous singular"):
        solve(replace(c, length=1.1, lam=1 / 1.1))
    with pytest.raises(ValueError, match="Continuous condition"):
        solve(replace(c, lam=0.99999))


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    rr = d["resolutions"]
    assert rr["gauss_2"]["native_screen"] == "REJECT"
    assert rr["gauss_8"]["native_screen"] == "PASS"
    assert rr["condition_4"]["native_screen"] == "REJECT"
    assert rr["singular_trapezoid"]["native_screen"] == "REJECT"
    assert 1.95 < d["midpoint_observed_order"] < 2.05
    assert 1.95 < d["trapezoid_observed_order"] < 2.05


def test_archive_and_independent_learned_checks(tmp_path):
    c = FredholmConfig(perturbation=0.07)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)["exact_relative_l2"]
        < 1e-12
    )
    assert max(predicted_ledger(c, q, y).values()) < 1e-8
    assert predicted_ledger(c, q, np.zeros_like(y))["independent_integral_residual"] > 0.99
    assert predicted_ledger(c, q, y + 0.1)["constant_shift_relative"] < 1e-12
    assert predicted_ledger(c, q, y + 0.1)["independent_integral_residual"] > 0.01
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["weighted_matrix"][0, 0] += 1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="weighted_matrix"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
