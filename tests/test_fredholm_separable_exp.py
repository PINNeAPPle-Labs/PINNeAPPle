"""Independent mathematical Nyström reference checks."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from examples.industrial_lpm.fredholm_separable_exp import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_physics.closed_form.integral_equations import fredholm_separable_exp_source
from pinneapple_simulation.numerical_solvers.fredholm_separable_exp import (
    FredholmConfig,
    audit,
    exact,
    exp_moment,
    solve,
    source,
)


def test_legacy_exponential_and_independent_moment():
    c = FredholmConfig()
    x = np.linspace(0, 1, 129)
    assert np.array_equal(source(c, x), fredholm_separable_exp_source(x, c.lam))
    assert np.array_equal(exact(c, x), np.exp(x))
    for beta in (0.0, 1e-7, 0.7, 1.0, 1.4):
        assert (
            abs(exp_moment(beta) - quad(lambda s, beta=beta: s * np.exp(beta * s), 0, 1)[0]) < 1e-12
        )
    d = audit(c, solve(c))
    assert (
        max(
            d[k]
            for k in (
                "discrete_residual_relative",
                "continuous_residual_relative",
                "exact_relative_l2",
                "condition_formula_relative",
            )
        )
        < 1e-10
    )


def test_analytic_amplification_and_condition():
    c = FredholmConfig(lam=2.99, perturbation=0.003)
    r = solve(c)
    d = audit(c, r)
    assert np.isclose(d["continuous_condition"], 300.0)
    assert np.isclose(d["perturbation_gain"], 300.0)
    assert d["exact_relative_l2"] < 1e-9
    assert np.isclose(exact(c, np.array([1.0]))[0] - np.e, 0.9)
    ext = replace(c, length=1.1, lam=1.2)
    assert audit(ext, solve(ext))["exact_relative_l2"] < 1e-9
    with pytest.raises(ValueError, match="Continuous singular"):
        solve(replace(ext, lam=3 / ext.length**3))
    for rule in ("gauss", "trapezoid"):
        for perturbation in (0.0, 0.003):
            with pytest.raises(ValueError, match="Continuous singular"):
                solve(replace(c, lam=3.0, rule=rule, perturbation=perturbation))
    with pytest.raises(ValueError, match="Continuous condition"):
        solve(replace(c, lam=2.9999))


def test_convergence_and_rejected_rules(tmp_path):
    d = run_convergence(tmp_path / "study")
    rr = d["resolutions"]
    assert rr["gauss_2"]["native_screen"] == "REJECT"
    assert rr["gauss_8"]["native_screen"] == "PASS"
    assert rr["condition_4"]["native_screen"] == "REJECT"
    assert rr["singular_trapezoid"]["native_screen"] == "REJECT"
    assert 1.95 < d["trapezoid_observed_order"] < 2.05


def test_archive_and_learned_residual(tmp_path):
    c = FredholmConfig()
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["exact_relative_l2"] < 1e-10
    assert max(predicted_ledger(c, q, y).values()) < 1e-8
    assert predicted_ledger(c, q, np.zeros_like(y))["independent_integral_residual"] > 0.99
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["weighted_matrix"][0, 0] += 1.0
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="weighted_matrix"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
