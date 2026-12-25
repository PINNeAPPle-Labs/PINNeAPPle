"""Independent dimensionless two-point-mass Hamiltonian tests."""

import numpy as np
import pytest

from examples.industrial_lpm.abstract_two_body_hamiltonian import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.abstract_two_body_hamiltonian import (
    AbstractTwoBodyConfig,
    analytic,
    audit,
    invariants,
    solve,
)


def test_analytic_circle_and_invariants():
    c = AbstractTwoBodyConfig(scale=1.0, eccentricity=0.0, mass_fraction=0.4, angle=0.0)
    t = np.linspace(0, 2 * np.pi, 129)
    p, v = analytic(c, t)
    assert np.allclose(p[:, 1] - p[:, 0], np.column_stack((np.cos(t), np.sin(t))), atol=1e-12)
    E, H, P, B, r = invariants(c, p, v)
    assert np.max(abs(E + c.masses.prod() / 2)) < 1e-12
    assert np.max(abs(H - c.masses.prod())) < 1e-12
    assert np.max(abs(P)) < 1e-12 and np.max(abs(B)) < 1e-12
    assert np.max(abs(r - 1)) < 1e-12


def test_symplectic_refinement_and_independent_invariants(tmp_path):
    d = run_convergence(tmp_path / "study")["resolutions"]
    assert d["ellipse_64"]["native_screen"] == "REJECT"
    assert d["ellipse_128"]["native_screen"] == "REJECT"
    assert d["ellipse_512"]["native_screen"] == "PASS"
    assert (
        d["ellipse_1024"]["position_relative_l2"] < d["ellipse_512"]["position_relative_l2"] / 3.8
    )
    assert d["ellipse_1024"]["energy_relative"] < d["ellipse_512"]["energy_relative"] / 3.8


def test_archive_and_learned_invariant(tmp_path):
    c = AbstractTwoBodyConfig()
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["energy_relative"] < 0.002
    assert predicted_ledger(c, y)["energy_relative"] < 0.002
    assert predicted_ledger(c, np.zeros_like(y))["noncoincident_violation"] > 0
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["velocity"][23, 0, 0] += 0.1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="recurrence|archive"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_scope():
    with pytest.raises(ValueError):
        AbstractTwoBodyConfig(eccentricity=0.98)
    c = AbstractTwoBodyConfig(mass_fraction=0.28, angle=-0.3)
    d = audit(c, solve(c))
    assert d["position_relative_l2"] < 0.01
