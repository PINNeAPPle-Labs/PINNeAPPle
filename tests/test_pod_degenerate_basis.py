"""Degenerate POD bases must not add arbitrary nonorthogonal nullspace vectors."""
import numpy as np
import pytest

from pinneapple_analysis.reduced_order import reduced_order_workflow
from pinneapple_analysis.reduced_order.workflow import _basis, write_snapshots


@pytest.mark.parametrize("n,value", [(4, 1.0), (5, 0.1), (3, 0.0)])
def test_constant_snapshots_need_only_the_mass_mode(n, value):
    snapshots = np.full((2, 3, n), value)
    basis = _basis(snapshots, 0.99999, 40, True)
    V = basis["V"]
    assert basis["rank"] == 1 and basis["pod_rank"] == 0
    assert basis["energy_captured"] == 1.0
    np.testing.assert_allclose(V[:, 0], np.ones(n) / np.sqrt(n), atol=1e-14)
    np.testing.assert_allclose(V.T @ V, np.eye(1), atol=1e-14)
    np.testing.assert_allclose((snapshots @ V) @ V.T, snapshots, atol=1e-14)


def test_zero_snapshots_without_invariant_are_explicitly_refused():
    with pytest.raises(ValueError, match="zero-energy"):
        _basis(np.zeros((2, 3, 4)), 0.99999, 40, False)


def test_full_centered_basis_has_no_extra_nullspace_mode():
    n = 5
    snapshots = (np.eye(n) - np.ones((n, n)) / n)[None]
    basis = _basis(snapshots, 1.0, 40, True)
    V = basis["V"]
    assert basis["rank"] == n and basis["pod_rank"] == n - 1
    np.testing.assert_allclose(V.T @ V, np.eye(n), atol=1e-14)
    np.testing.assert_allclose((snapshots @ V) @ V.T, snapshots, atol=1e-14)


def test_non_degenerate_rank_selection_matches_known_singular_energy():
    snapshots = np.array([[[3., 0.], [0., 1.]]])
    basis = _basis(snapshots, 0.85, 2, False)
    assert basis["rank"] == 1
    assert basis["energy_captured"] == pytest.approx(0.9)
    V = basis["V"]
    np.testing.assert_allclose((snapshots @ V) @ V.T, [[[3., 0.], [0., 0.]]], atol=1e-14)


@pytest.mark.parametrize("value", [1.0, 0.1, 0.0])
def test_constant_public_workflow_has_exact_projection_and_no_fluctuation_spectrum(tmp_path, value):
    snapshots = np.full((3, 9, 5), value)
    data = write_snapshots(str(tmp_path / "constant.npz"), snapshots, np.arange(9), np.arange(3))
    result = reduced_order_workflow(snapshots_file=data, methods=["dmd", "opinf"], repeats=1)
    basis = result["basis"]
    assert basis["rank"] == 1 and basis["energy_captured"] == 1.0
    assert basis["projection_error_interpolation"] < 1e-12
    assert basis["projection_error_extrapolation"] < 1e-12
    for method in ("dmd", "opinf"):
        row = result["methods"][method]
        assert row["finite"] and row["passed"]
        assert row["interpolation_error"] < 1e-12
        assert row["extrapolation_error"] < 1e-12
        assert row["max_eigenvalue"] is None and row["growth_factor"] is None
        check = next(c for c in result["checks"] if c["code"] == f"{method}.stability")
        assert check["status"] == "skip" and "fluctuation" in check["detail"]
