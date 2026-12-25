from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.academic_annular_harmonic import (
    audit_native,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.academic_annular_harmonic import (
    AnnulusConfig,
    audit,
    solve,
)


def test_exact_mean():
    c = AnnulusConfig(amplitude=0, outer_wave=0, third=0)
    d = audit(c, solve(c))
    assert d["analytic_relative_l2"] < 1e-10
    assert d["mean_flux_relative"] < 1e-10


def test_harmonic():
    c = AnnulusConfig()
    d = audit(c, solve(c))
    assert d["analytic_relative_l2"] < 0.01
    for k in (
        "local_flux_relative",
        "global_flux_relative",
        "energy_identity_relative",
        "bounds_error",
        "mean_flux_relative",
    ):
        assert d[k] < 1e-10
    assert (
        audit(replace(c, n=32), solve(replace(c, n=32)))["analytic_relative_l2"]
        < d["analytic_relative_l2"] / 3
    )


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["angular_flux"][0, 0] += 1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="face flux"):
        audit_native(p, {}, {}, q, y)


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["observed_orders"][-1] > 1.95
    assert d["cases"]["harmonic_64"]["native_screen"] == "PASS"
