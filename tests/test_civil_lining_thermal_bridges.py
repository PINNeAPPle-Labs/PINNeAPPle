from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_lining_thermal_bridges import (
    audit_native,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_lining_thermal_bridges import (
    LiningConfig,
    audit,
    solve,
)


def test_layered_analytic():
    c = LiningConfig(seam_ratio=1.0)
    d = audit(c, solve(c))
    assert abs(d["heat_ratio"] - 1) < 1e-10
    assert d["layered_temperature_error"] < 1e-10
    assert d["transverse_heat_w"] < 1e-9


def test_seams():
    c = LiningConfig()
    d = audit(c, solve(c))
    low = replace(c, seam_ratio=0.5)
    assert d["heat_ratio"] > 1
    assert audit(low, solve(low))["heat_ratio"] < 1
    for k in (
        "local_flux_relative",
        "global_flux_relative",
        "energy_identity_relative",
        "bounds_error",
    ):
        assert d[k] < 1e-9
    assert d["transverse_heat_w"] > 0


def test_tamper(tmp_path):
    _, _, q, t = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, t)
    with np.load(p) as a:
        r = dict(a)
    r["qz_w"][0, 1] += 1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="face flux"):
        audit_native(p, {}, {}, q, t)


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["cases"]["layered_16"]["layered_temperature_error"] < 1e-9
    assert d["finest_mesh_change"]["heat_out_w"]["pass"]
    assert d["cases"]["larger_seams"]["heat_ratio"] > d["cases"]["seams_8"]["heat_ratio"]
