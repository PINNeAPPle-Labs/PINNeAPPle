from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.academic_riemann_conservation import (
    audit_native,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.academic_riemann_conservation import (
    RiemannConfig,
    audit,
    solve,
)


def test_uniform():
    c = RiemannConfig(right_density=1.0, right_pressure=1.0)
    r = solve(c)
    d = audit(c, r)
    assert np.array_equal(r["history"][0], r["history"][-1])
    assert d["exact_relative_l1"] < 1e-12


def test_conservation_and_positive():
    c = RiemannConfig()
    r = solve(c)
    d = audit(c, r)
    for k in ("mass_balance", "momentum_balance", "energy_balance", "step_balance"):
        assert d[k] < 1e-10
    assert d["nonpositive_fraction"] == 0
    assert d["exact_relative_l1"] < 0.08
    assert (
        audit(replace(c, n=512), solve(replace(c, n=512)))["exact_relative_l1"]
        < d["exact_relative_l1"]
    )


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["boundary_increment"][0, 0] += 0.1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="exceeds"):
        audit_native(p, {}, {}, q, y)


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["cases"]["space_512"]["native_screen"] == "PASS"
    assert d["observed_spatial_orders"][-1] > 0
    assert d["time_successive_relative_changes"][1] < d["time_successive_relative_changes"][0]
