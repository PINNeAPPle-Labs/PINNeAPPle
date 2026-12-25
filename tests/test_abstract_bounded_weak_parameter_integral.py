from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.abstract_bounded_weak_parameter_integral import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.abstract_bounded_weak_parameter_integral import (
    IntegralConfig,
    audit,
    solve,
)


def test_exact_zero_and_bound():
    c = IntegralConfig(alpha=0)
    r = solve(c)
    native_check(audit(c, r))
    assert np.max(abs(r["remainder"])) < 1e-12
    c = replace(c, alpha=0.25)
    d = audit(c, solve(c))
    native_check(d)
    assert 0 < d["final_remainder"] < d["final_bound"]


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["resolutions"]["panels_4"]["native_screen"] == "REJECT"
    assert d["resolutions"]["panels_128"]["native_screen"] == "PASS"
    assert d["quadrature_order"][-1] > 3.8
    assert (
        d["resolutions"]["higher_parameter"]["final_remainder"]
        > d["resolutions"]["lower_parameter"]["final_remainder"]
    )


def test_tamper(tmp_path):
    c = IntegralConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["increments"][6] += 0.01
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="recurrence"):
        audit_native(f, {}, {}, q, y, config=c)


def test_invalid():
    with pytest.raises(ValueError):
        IntegralConfig(alpha=-0.1)
    with pytest.raises(ValueError):
        IntegralConfig(alpha=2.0)
