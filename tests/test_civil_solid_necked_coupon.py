from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_solid_necked_coupon import (
    audit_native,
    geometry,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_solid_necked_coupon import (
    NeckedCouponConfig,
    audit,
    solve,
)


def test_smooth():
    c = NeckedCouponConfig(neck_m=0)
    d = audit(c, solve(c))
    assert d["uniform_displacement_relative"] < 1e-8
    assert d["uniform_stress_relative"] < 1e-8


def test_neck():
    c = NeckedCouponConfig()
    d = audit(c, solve(c))
    for k in (
        "volume_relative",
        "applied_force_relative",
        "axial_force_relative",
        "free_weak_relative",
        "energy_relative",
        "constitutive_relative",
    ):
        assert d[k] < 1e-8
    assert d["max_strain"] < 0.005
    assert (
        d["top_mean_displacement_m"]
        > audit(replace(c, neck_m=0), solve(replace(c, neck_m=0)))["top_mean_displacement_m"]
    )


def test_geometry():
    p, n, t = geometry(NeckedCouponConfig())
    v = p[t]
    assert np.min(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)) > 0
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["gauss_stress_pa"][0, 0, 0] += 10
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(p, {}, {}, q, y)


def test_convergence(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["resolutions"]["grid_24_96"]["native_screen"] == "PASS"
    assert r["sensitivity"]["elastic_energy_j"]["passed"]
    assert r["resolutions"]["zero"]["max_strain"] == 0
