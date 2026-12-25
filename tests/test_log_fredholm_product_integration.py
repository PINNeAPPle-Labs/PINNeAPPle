"""Independent weak logarithmic singular integral numerical checks."""


import numpy as np
import pytest

from examples.industrial_lpm.log_fredholm_product_integration import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_physics.closed_form.integral_equations import log_kernel_linear_source
from pinneapple_simulation.numerical_solvers.log_fredholm_product_integration import (
    LogFredholmConfig,
    audit,
    exact,
    matrix,
    singular_quad,
    solve,
    source,
)


def test_legacy_source_and_exact_linear():
    c = LogFredholmConfig()
    x = np.linspace(0, 1, 129)
    assert np.allclose(source(c, x), log_kernel_linear_source(x, c.lam, c.a, c.b), atol=1e-14)
    d = audit(c, solve(c))
    assert (
        max(
            d[k]
            for k in (
                "exact_relative_l2",
                "independent_residual_relative",
                "linear_system_relative",
                "independent_source_max",
            )
        )
        < 1e-10
    )


def test_singular_self_cell_exact_integral():
    c = LogFredholmConfig(cells=8)
    x, K, _ = matrix(c)
    h = x[1] - x[0]
    # At an interior node each adjacent linear hat piece contributes
    # integral_0^h (1-t/h) log(t) dt.
    expect = h * np.log(h) - 1.5 * h
    assert abs(K[4, 4] - expect) < 1e-14
    assert abs(K[0, 0] - expect / 2) < 1e-14
    assert np.isfinite(K).all()
    assert abs(singular_quad(0.5, np.array([0.0, 1.0]), lambda s: 1.0) - (-1 - np.log(2))) < 1e-12


def test_quadratic_convergence_and_condition(tmp_path):
    d = run_convergence(tmp_path / "study")
    r = d["resolutions"]
    assert r["quadratic_4"]["native_screen"] == "REJECT"
    assert r["quadratic_32"]["native_screen"] == "PASS"
    assert 1.7 < d["observed_order"] < 2.3
    assert r["linear_4"]["exact_relative_l2"] < 1e-10
    assert r["extended"]["independent_source_max"] < 1e-10


def test_archive_and_learned_residual(tmp_path):
    c = LogFredholmConfig(length=1.12, curvature=0.1)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["exact_relative_l2"] < 1e-3
    assert predicted_ledger(c, q, y)["independent_log_residual"] < 1e-3
    assert predicted_ledger(c, q, np.zeros_like(y))["independent_log_residual"] > 0.9
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["kernel_weights"][0, 0] += 1.0
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="kernel_weights"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_independent_extended_manufactured_moment():
    c = LogFredholmConfig(length=1.2, curvature=0.25)
    for x in (0.0, 0.3, 0.6, 1.2):
        integ = singular_quad(x, np.array([0.0, c.length]), lambda s: exact(c, s))
        assert abs(exact(c, x) - c.lam * integ - source(c, x)) < 1e-12
