from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.academic_disk_radial import (
    audit_native,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.academic_disk_radial import DiskConfig, audit, solve


def test_canonical():
    c = DiskConfig()
    d = audit(c, solve(c))
    assert d["inner_boundary_relative"] == 0
    assert d["flux_relative_l2"] < 0.002
    assert abs(d["peak_radius"] - 49 / 36) < 0.03
    for k in (
        "local_balance_relative",
        "total_balance_relative",
        "thermal_identity_relative",
        "negativity_relative",
    ):
        assert d[k] < 1e-10
    assert d["luminosity_relative"] < 0.002


def test_boundary_lift():
    c = DiskConfig(inner_flux=0.02, source_scale=0.8)
    r = solve(c)
    assert r["flux"][0] == 0.02
    d = audit(c, r)
    assert d["flux_relative_l2"] < 0.002
    assert d["luminosity_relative"] < 0.002
    assert (
        audit(replace(c, n=256), solve(replace(c, n=256)))["flux_relative_l2"]
        < d["flux_relative_l2"] / 3
    )


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["source_increment"][0] += 0.1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="domain/source"):
        audit_native(p, {}, {}, q, y)


def test_convergence(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["observed_orders"]["flux_relative_l2"][-1] > 1.95
    assert r["cases"]["canonical_256"]["native_screen"] == "PASS"
    assert r["cases"]["long_domain"]["native_screen"] == "PASS"
