
import numpy as np
import pytest

from examples.industrial_lpm.civil_drill_joint_static import (
    audit_native,
    geometry,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_drill_joint_static import (
    CivilDrillJointConfig,
    audit,
    solve,
)


def test_smooth():
    c = CivilDrillJointConfig(upset_ratio=1)
    d = audit(c, solve(c))
    assert d["uniform_displacement_relative"] < 1e-8
    assert d["uniform_stress_relative"] < 1e-8


def test_static():
    c = CivilDrillJointConfig()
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


def test_geometry():
    p, n, t = geometry(CivilDrillJointConfig())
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
    r["gauss_stress_pa"][0, 0, 1] += 100
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(p, {}, {}, q, y)


def test_convergence(tmp_path):
    r = run_convergence(tmp_path / "study")
    assert r["cases"]["grid_20_16"]["native_screen"] == "PASS"
    assert r["finest_changes"]["elastic_energy_j"]["pass"]
    assert r["cases"]["zero"]["max_strain"] == 0
