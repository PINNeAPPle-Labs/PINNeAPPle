"""The six linear solvers in ``pp.linalg``, each against a reference it did not produce.

A solver that returns *a* vector is not evidence of anything; the only question worth asking is
whether the vector it returns solves the system. So every method here is checked against
``numpy.linalg.solve`` on the same matrix — an independent implementation of a different algorithm —
and the loose cases (a tall least-squares problem, a matrix that is not SPD) are checked too, because
that is where a method's precondition either holds or is silently violated.
"""
from __future__ import annotations

import numpy as np
import pytest

import pinneapple as pp


def _spd(n: int = 24, seed: int = 0) -> np.ndarray:
    """A symmetric positive definite matrix with an interesting condition number."""
    rng = np.random.default_rng(seed)
    b = rng.standard_normal((n, n))
    return b @ b.T + n * np.eye(n)


def _nonsymmetric(n: int = 24, seed: int = 1) -> np.ndarray:
    """Diagonally dominant, so it is well conditioned but nothing near symmetric."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    return a + (n + 1) * np.eye(n)


def _rhs(n: int, seed: int = 2) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


def _relative_error(x: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(x - reference) / np.linalg.norm(reference))


# --------------------------------------------------------------------------- the table itself


def test_the_namespace_exposes_the_six_families():
    assert set(pp.linalg.SOLVERS) == {"lu", "qr", "cholesky", "cg", "gmres", "bicgstab"}


def test_every_entry_in_the_table_names_a_callable_that_exists():
    for name, entry in pp.linalg.SOLVERS.items():
        for function in entry["entry"].split(" / "):
            assert callable(getattr(pp.linalg, function)), f"{name}: {function}"


def test_every_entry_states_what_it_requires():
    """The precondition is the whole reason to pick one over another; an empty one is a gap."""
    for name, entry in pp.linalg.SOLVERS.items():
        assert entry["requires"].strip(), name
        assert entry["reference_test"].startswith("tests/"), name


# --------------------------------------------------------------------------- direct methods


def test_lu_matches_a_reference_solve():
    a, b = _nonsymmetric(), _rhs(24)
    x = pp.linalg.lu_solve(pp.linalg.lu_factor(a), b)
    assert _relative_error(x, np.linalg.solve(a, b)) < 1e-10


def test_lu_reports_a_singular_matrix_rather_than_returning_noise():
    a = np.ones((4, 4))  # rank 1
    factorisation = pp.linalg.lu_factor(a)
    assert factorisation.singular


def test_cholesky_matches_a_reference_solve():
    a, b = _spd(), _rhs(24)
    x = pp.linalg.cholesky_solve(pp.linalg.cholesky(a), b)
    assert _relative_error(x, np.linalg.solve(a, b)) < 1e-10


def test_cholesky_refuses_a_matrix_that_is_not_positive_definite():
    """The precondition is not a suggestion: a non-SPD matrix must not produce a quiet wrong answer."""
    a = -_spd(8)  # symmetric, but every eigenvalue is negative
    with pytest.raises(ValueError, match="not positive definite"):
        pp.linalg.cholesky(a)


def test_cholesky_refuses_a_matrix_that_is_not_symmetric():
    """It reads the lower triangle only, so before this check a non-symmetric A factored a different matrix."""
    a = _nonsymmetric(8)
    with pytest.raises(ValueError, match="not symmetric"):
        pp.linalg.cholesky(a)


def test_cholesky_accepts_a_symmetric_matrix_that_rounds_itself(self=None):
    """A matrix built as ``B @ B.T`` is symmetric to the last bit; the check must not be too eager."""
    rng = np.random.default_rng(7)
    b = rng.standard_normal((12, 12))
    symmetric = b @ b.T
    lower = pp.linalg.cholesky(symmetric)
    assert np.allclose(lower @ lower.T, symmetric, atol=1e-10)


def test_qr_least_squares_matches_numpy():
    """``householder_qr`` returns the complete factorisation: Q is m x m, R is m x n."""
    a, y = _nonsymmetric(40)[:, :10], _rhs(40)
    q, r = pp.linalg.householder_qr(a)
    assert q.shape == (40, 40) and r.shape == (40, 10)
    x = np.linalg.solve(r[:10, :10], (q.T @ y)[:10])
    assert _relative_error(x, np.linalg.lstsq(a, y, rcond=None)[0]) < 1e-10


def test_qr_produces_an_orthonormal_basis():
    a = _nonsymmetric(30)[:, :8]
    q, _ = pp.linalg.householder_qr(a)
    assert np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-12)


# --------------------------------------------------------------------------- iterative methods


def test_conjugate_gradient_matches_a_reference_solve():
    a, b = _spd(), _rhs(24)
    result = pp.linalg.conjugate_gradient(a, b, tol=1e-12)
    assert result.converged
    assert _relative_error(result.x, np.linalg.solve(a, b)) < 1e-8


def test_conjugate_gradient_converges_in_at_most_n_steps_on_an_spd_system():
    """The theory is exact arithmetic; the measured count must not exceed it by much."""
    a, b = _spd(n=16), _rhs(16)
    result = pp.linalg.conjugate_gradient(a, b, tol=1e-12)
    assert result.iterations <= 16


def test_gmres_matches_a_reference_solve():
    """The second return value is a status code (0 = converged, 1 = budget spent), not an iteration count."""
    a, b = _nonsymmetric(), _rhs(24)
    x, info = pp.linalg.gmres(a, b, tol=1e-12)
    assert info == 0
    assert _relative_error(x, np.linalg.solve(a, b)) < 1e-8


def test_gmres_reports_a_spent_budget_instead_of_raising():
    """A caller such as a Jacobian-free Newton-Krylov iteration has a meaningful fallback."""
    a, b = _nonsymmetric(), _rhs(24)
    x, info = pp.linalg.gmres(a, b, tol=0.0, max_iter=2)
    assert info == 1
    assert x.shape == (24,)


def test_bicgstab_matches_a_reference_solve():
    a, b = _nonsymmetric(), _rhs(24)
    result = pp.linalg.bicgstab(a, b, tol=1e-12)
    assert result.converged
    assert _relative_error(result.x, np.linalg.solve(a, b)) < 1e-8


def test_bicgstab_reports_a_residual_history_that_goes_down():
    a, b = _nonsymmetric(), _rhs(24)
    history = list(pp.linalg.bicgstab(a, b, tol=1e-12).residual_history)
    assert len(history) > 1
    assert history[-1] < history[0]


# --------------------------------------------------------------------------- one namespace


def test_the_solvers_are_the_same_objects_as_the_numerics_ones():
    """``pp.linalg`` re-exports; a second implementation with the same name would be the bug."""
    from pinneapple_analysis.numerics import linalg as numerics

    for name in ("lu_factor", "cholesky", "conjugate_gradient", "gmres", "bicgstab", "householder_qr"):
        assert getattr(pp.linalg, name) is getattr(numerics, name), name


def test_pp_linalg_still_exposes_the_operator_layer():
    """The re-export must not have replaced what the namespace already was."""
    for name in ("LinearOperator", "pod", "modal_analysis", "arnoldi", "condition_estimate",
                 "adjoint_sensitivity"):
        assert callable(getattr(pp.linalg, name)), name
