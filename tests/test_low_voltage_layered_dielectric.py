"""Independent checks for classroom static dielectric scalar reference."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.low_voltage_layered_dielectric import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.low_voltage_layered_dielectric import (
    DielectricConfig,
    audit,
    exact,
    solve,
)


def test_source_free_layer_flux_and_energy():
    c = DielectricConfig()
    r = solve(c)
    d = audit(c, r)
    slope = c.voltage / (c.interface / c.eps1 + (1 - c.interface) / c.eps2)
    assert np.max(abs(r["eps"] * r["gradient"][:, 1] - slope)) < 1e-10
    assert abs(d["energy_normalized"] - c.width * slope * c.voltage / 2) < 1e-10
    assert (
        max(
            d[k]
            for k in (
                "weak_relative",
                "energy_relative",
                "global_balance",
                "normal_flux_relative",
                "continuous_l2",
                "continuous_h1",
            )
        )
        < 1e-9
    )


def test_uniform_limit_and_interface_continuity():
    c = DielectricConfig(eps1=2.0, eps2=2.0)
    r = solve(c)
    assert np.max(abs(r["phi"] - c.voltage * r["points"][:, 1])) < 1e-10
    c = DielectricConfig(manufactured=0.05)
    p = np.array([[0.4, c.interface - 1e-9], [0.4, c.interface + 1e-9]])
    u, g, _ = exact(c, p)
    assert abs(u[0] - u[1]) < 1e-8
    assert abs(c.eps1 * g[0, 1] - c.eps2 * g[1, 1]) < 1e-7


def test_manufactured_refinement_and_independent_source():
    c = DielectricConfig(manufactured=0.05, nx=12, ny=6)
    p = np.array([[0.4, 0.2], [0.6, 0.8]])
    h = 1e-4
    u, _, f = exact(c, p)
    lap = np.zeros(2)
    for axis in range(2):
        delta = np.zeros(2)
        delta[axis] = h
        lap += (exact(c, p + delta)[0] + exact(c, p - delta)[0] - 2 * u) / h**2
    assert np.max(abs(f + np.array([c.eps1, c.eps2]) * lap)) < 1e-5
    ds = [audit(q, solve(q)) for q in (c, replace(c, nx=24, ny=12), replace(c, nx=48, ny=24))]
    assert ds[0]["continuous_l2"] / ds[1]["continuous_l2"] > 3.3
    assert ds[1]["continuous_l2"] / ds[2]["continuous_l2"] > 3.3
    assert ds[1]["continuous_h1"] / ds[2]["continuous_h1"] > 1.8


def test_archive_and_prediction(tmp_path):
    c = DielectricConfig()
    path = tmp_path / "case"
    _, _, q, y = simulate_native({}, {}, path, config=c)
    d = audit_native(path / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["weak_relative"] < 1e-9
    assert max(predicted_ledger(c, y).values()) < 1e-9
    assert predicted_ledger(c, np.zeros_like(y))["boundary_relative"] == 1
    with np.load(path / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["gradient"][0, 0] += 1
    np.savez_compressed(path / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="gradient"):
        audit_native(path / "native_fields.npz", {}, {}, q, y, config=c)


def test_domain_and_study(tmp_path):
    with pytest.raises(ValueError):
        DielectricConfig(voltage=1.1)
    with pytest.raises(ValueError):
        DielectricConfig(interface=0.01)
    d = run_convergence(tmp_path / "mesh")
    assert d["manufactured_orders"]["l2"] > 1.7
    assert d["manufactured_orders"]["h1"] > 0.9
