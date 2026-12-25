from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.abstract_three_state_bilinear_exchange import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.abstract_three_state_bilinear_exchange import (
    ExchangeConfig,
    audit,
    solve,
)


def test_analytic_limits():
    c = ExchangeConfig(interaction=0)
    d = audit(c, solve(c))
    native_check(d)
    assert d["analytic_limit_abs_error"] < 1e-7
    c = replace(c, interaction=0.7, conversion=0)
    d = audit(c, solve(c))
    native_check(d)
    assert d["analytic_limit_abs_error"] < 1e-7
    z = replace(c, initial_b=0)
    assert np.max(abs(solve(z)["states"] - solve(z)["states"][0])) < 1e-13


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["resolutions"]["steps_8"]["native_screen"] == "REJECT"
    assert d["resolutions"]["steps_256"]["native_screen"] == "PASS"
    assert d["time_order"][-1] > 2.8


def test_tamper(tmp_path):
    c = ExchangeConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["states"][6, 0] += 0.005
    d["states"][6, 1] -= 0.005
    d["target"] = d["states"]
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError):
        audit_native(f, {}, {}, q, d["target"], config=c)


def test_invalid():
    with pytest.raises(ValueError):
        ExchangeConfig(initial_a=0.9, initial_b=0.3)
    with pytest.raises(ValueError):
        ExchangeConfig(duration=5, interaction=1.5, steps=4)
