from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.european_log_pde import audit_native, prediction_gates, simulate_native
from pinneapple_simulation.numerical_solvers.european_log_pde import (
    EuropeanPDEConfig,
    analytical,
    audit,
    solve,
)


def test_native_call_put_recurrence_price_greeks():
    c = EuropeanPDEConfig()
    d = audit(c, solve(c))
    assert d["startup_and_cn_residual"] < 1e-10
    assert d["parity_max_normalized"] < 0.003
    assert d["central_price_relative_l2"] < 0.01
    assert d["central_delta_relative_l2"] < 0.02
    assert d["central_gamma_relative_l2"] < 0.03


def test_independent_closed_form_and_space_refinement():
    c = EuropeanPDEConfig(dividend_yield=0.025, rate=-0.01)
    x = np.array([-0.2, 0.0, 0.2])
    t = np.full(3, 0.75)
    v = analytical(c, x, t)
    np.testing.assert_allclose(
        v[:, 0] - v[:, 1],
        c.strike * (np.exp(x - c.dividend_yield * t) - np.exp(-c.rate * t)),
        rtol=1e-12,
    )
    ds = [audit(replace(c, nx=n, nt=320), solve(replace(c, nx=n, nt=320))) for n in (81, 161, 321)]
    assert ds[-1]["central_price_relative_l2"] < ds[0]["central_price_relative_l2"] / 8
    assert ds[-1]["central_gamma_relative_l2"] < ds[0]["central_gamma_relative_l2"] / 6


def test_native_archive_tamper_and_scope(tmp_path):
    c = EuropeanPDEConfig(nx=81, nt=40)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    assert (
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, y, config=c)[
            "startup_and_cn_residual"
        ]
        < 1e-10
    )
    b = y.copy()
    b[:, 0] += 0.1
    assert prediction_gates(c, q, b)["parity_max_normalized"] > 0.05
    with pytest.raises(ValueError):
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, b, config=c)
    r = solve(c)
    r["rannacher_half_normalized"][20, 0] += 0.01
    with pytest.raises(ValueError):
        audit(c, r)
    with pytest.raises(ValueError):
        solve(replace(c, volatility=0.0))


def test_legacy_call_reference_unchanged():
    from pinneapple_physics.pde_environment.presets import get_preset
    from pinneapple_simulation.numerical_solvers.fdm import FDMSolver

    c = EuropeanPDEConfig(dividend_yield=0.0)
    out = FDMSolver(nx=241, nt=240).solve_from_spec(
        get_preset("black_scholes_1d", sigma=c.volatility, r=c.rate, K=c.strike, T=c.maturity_years)
    )
    assert out.extras["method"] == "crank_nicolson_bs"
    s = out.extras["coords"]["S"]
    mask = (s >= 0.5 * c.strike) & (s <= 2 * c.strike)
    exact = analytical(c, np.log(s[mask] / c.strike), c.maturity_years)[:, 0]
    assert np.linalg.norm(np.asarray(out.result)[mask, -1] - exact) / np.linalg.norm(exact) < 0.005
