"""Independent academic correlated PDE controls; all coefficients synthetic."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.academic_heston_pde import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.academic_heston_pde import (
    HestonConfig,
    audit,
    characteristic,
    deterministic,
    solve,
)


def test_characteristic_solver_refinement():
    c = HestonConfig(nx=40, nv=20, steps=120)
    a = audit(c, solve(c))
    bconf = replace(c, nx=80, nv=40)
    b = audit(bconf, solve(bconf))
    assert b["interior_l2"] < a["interior_l2"] / 3
    assert b["quadrature_difference"] < 1e-7
    assert max(b[k] for k in ("weak_step_max", "boundary_max")) < 1e-9


def test_deterministic_constant_variance_black_scholes_limit():
    # Independently known normalized call at x=0, constant variance=.04,
    # r=.05, tau=1 (standard Gaussian closed form).
    c = HestonConfig(theta=0.04, sigma_v=0.0, rho=0.0, r=0.05, maturity=1.0)
    assert (
        abs(deterministic(c, np.array([0.0]), np.array([0.04]), 1.0)[0] - 0.10450583572185568)
        < 1e-12
    )
    d = audit(c, solve(c))
    assert d["interior_l2"] < 0.02
    assert d["lower_bound_violation"] < 0.002


def test_correlation_and_characteristic_limit():
    c = HestonConfig()
    x = np.array([-0.2, 0.0, 0.2])
    v = np.array([0.04, 0.06, 0.08])
    a = characteristic(c, x, v, 0.75)
    b = characteristic(replace(c, rho=0.2), x, v, 0.75)
    assert np.max(abs(a - b)) > 1e-4
    d = deterministic(c, x, v, 0.75)
    e = characteristic(replace(c, sigma_v=0.001, rho=0.0), x, v, 0.75)
    assert np.max(abs(d - e)) < 1e-5


def test_archive_and_prediction(tmp_path):
    c = HestonConfig(nx=40, nv=20, steps=60)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["weak_step_max"] < 1e-9
    assert predicted_ledger(c, q, y, y)["interior_l2"] == 0
    assert predicted_ledger(c, q, np.zeros_like(y), y)["lower_bound_violation"] > 0
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["startup_half"][0] += 0.1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="recurrence"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_scope():
    with pytest.raises(ValueError):
        HestonConfig(kappa=1.2, theta=0.03, sigma_v=0.34)
