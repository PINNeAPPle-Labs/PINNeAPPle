"""Dimensionless rectangular eigenproblem exact controls and archives."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.abstract_rectangular_eigenvalues import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.abstract_rectangular_eigenvalues import (
    RectEigenConfig,
    analytical,
    audit,
    independent_separable_fd,
    solve,
)


def test_native_eigenpairs_and_mass_orthogonality():
    c = RectEigenConfig()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "equation_relative",
                "mass_orthogonality_max",
                "rayleigh_relative",
                "mesh_area_relative",
                "fundamental_sign_violation",
            )
        )
        < 1e-8
    )
    assert d["eigenvalue_max_relative"] < 0.05
    assert d["fundamental_continuous_l2"] < 0.05
    assert d["pair_principal_sin_angle"] < 0.05
    assert d["pair_gap_relative"] < 1e-7


def test_independent_refinement_and_fd():
    c = RectEigenConfig(width=1.08, height=0.94)
    errors = []
    fd = []
    for n in (12, 24, 48):
        conf = replace(c, nx=n, ny=n)
        errors.append(audit(conf, solve(conf))["eigenvalue_max_relative"])
        exact, _ = analytical(conf)
        fd.append(np.max(abs(independent_separable_fd(conf) - exact) / exact))
    assert errors[2] < errors[1] < errors[0]
    assert fd[2] < fd[1] < fd[0]
    assert errors[2] < 0.02


def test_degenerate_pair_density_invariant():
    c = RectEigenConfig()
    r = solve(c)
    pair = r["query_eigenvectors"][:, 1:3]
    angle = 0.43
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    np.testing.assert_allclose(
        np.sum(pair**2, axis=1), np.sum((pair @ rot) ** 2, axis=1), rtol=1e-12, atol=1e-12
    )


def test_legacy_and_invalid_aspect():
    from pinneapple_physics.pde_environment.presets.electromagnetics import em_tm_cavity

    p = em_tm_cavity()
    assert p.pde.kind == "maxwell_tm"
    with pytest.raises(ValueError):
        solve(RectEigenConfig(height=5.0))


def test_archive_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "native")
    p = tmp_path / "native/native_fields.npz"
    assert audit_native(p, {}, {}, q, y)["equation_relative"] < 1e-8
    with np.load(p, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["eigenvectors"][4, 0] += 0.1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError):
        audit_native(p, {}, {}, q, y)
