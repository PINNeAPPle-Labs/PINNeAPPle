"""Abstract mathematical matrix-optimization and original-unit admission regressions."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from pinneapple_core.optim import (
    LinearModel,
    LinearRow,
    LinearVariable,
    PhysicsOptimizer,
    ineq,
    list_methods,
)


def linear_fixture():
    return LinearModel(
        [
            LinearVariable("x", unit="u", id="v1"),
            LinearVariable("y", unit="u", id="v2"),
        ],
        [
            LinearRow("r1", upper=6, unit="u1", id="row1"),
            LinearRow("r2", upper=4, unit="u2", id="row2"),
        ],
        sparse.csr_matrix([[1, 2], [1, 1]]),
        [3, 5],
        sense="maximize",
        objective_unit="u_obj",
    )


def mixed_integer_fixture():
    return LinearModel(
        [
            LinearVariable("a", upper=3, kind="integer", id="int-id"),
            LinearVariable("b", kind="binary", id="bin-id"),
            LinearVariable("c", lower=0.5, upper=0.5),
        ],
        [LinearRow("r", upper=7)],
        sparse.coo_matrix([[2, 3, 0]]),
        [4, 5, 2],
        sense="maximize",
    )


def test_analytical_two_variable_lp():
    model = linear_fixture()
    result = model.solve()
    assert result.status == "optimal" and result.success and result.feasible
    assert result.backend == "scipy-linprog-highs"
    assert result.incumbent == pytest.approx([2, 2])
    assert result.params == pytest.approx({"x": 2, "y": 2})
    assert result.values_by_id == pytest.approx({"v1": 2, "v2": 2})
    assert result.objective_value == pytest.approx(16)
    assert result.dual_bound == pytest.approx(16)
    assert result.relative_gap == 0.0
    assert result.max_violation <= 1e-8
    assert result.max_integrality_violation == 0.0
    assert result.feasibility.row_violations == {"row1": 0.0, "row2": 0.0}
    assert model.rows[0].unit == "u1" and model.objective_unit == "u_obj"


def test_lp_range_equality_free_and_fixed_bounds():
    model = LinearModel(
        [LinearVariable("x", lower=-np.inf), LinearVariable("fixed", lower=1, upper=1)],
        [
            LinearRow("range", lower=3, upper=4),
            LinearRow("equality", lower=1, upper=1),
            LinearRow("unused"),
        ],
        sparse.csc_matrix([[1, 1], [0, 1], [1, 0]]),
        [1, 0],
    )
    result = model.solve()
    assert result.success
    assert result.incumbent == pytest.approx([2, 1])
    assert result.objective_value == pytest.approx(2)


def test_mixed_integer_matches_enumeration_and_maximize_bound():
    model = mixed_integer_fixture()
    reference, choice = max(
        (4 * a + 5 * b + 1, (a, b, 0.5))
        for a, b in product(range(4), range(2))
        if 2 * a + 3 * b <= 7
    )
    result = model.solve(mip_rel_gap=0.0)
    assert result.backend == "scipy-milp-highs"
    assert result.success and result.incumbent == pytest.approx(choice)
    assert result.objective_value == pytest.approx(reference)
    assert result.dual_bound == pytest.approx(reference)
    assert result.relative_gap == pytest.approx(0)
    assert result.max_integrality_violation <= 1e-8
    assert model.variables[1].upper == 1.0


@pytest.mark.parametrize("kind", ["continuous", "integer"])
def test_infeasible_model_has_no_incumbent(kind):
    model = LinearModel(
        [LinearVariable("x", upper=1, kind=kind)],
        [LinearRow("impossible", lower=2)],
        sparse.csr_matrix([[1]]),
        [1],
    )
    result = model.solve()
    assert result.status == "infeasible"
    assert result.incumbent is None and result.objective_value is None and not result.success


@pytest.mark.parametrize("kind", ["continuous", "integer"])
def test_unbounded_model_has_no_incumbent(kind):
    model = LinearModel([LinearVariable("x", kind=kind)], [], sparse.csc_matrix((0, 1)), [-1])
    result = model.solve(presolve=False)
    assert result.status == "unbounded"
    assert result.incumbent is None and result.objective_value is None and not result.success


def test_mip_presolver_ambiguous_status_is_not_claimed_as_definite():
    model = LinearModel([LinearVariable("x", kind="integer")], [], sparse.csc_matrix((0, 1)), [-1])
    result = model.solve()
    assert result.status in {"unbounded", "infeasible_or_unbounded"}
    assert result.incumbent is None


def test_empty_integer_domain_reported_as_infeasible():
    model = LinearModel(
        [LinearVariable("x", lower=0.2, upper=0.8, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
    )
    assert model.solve().status == "infeasible"


@pytest.mark.parametrize(
    "change",
    [
        {"name": ""},
        {"id": " "},
        {"unit": 1},
        {"lower": float("nan")},
        {"lower": float("inf")},
        {"upper": -float("inf")},
        {"lower": 2, "upper": 1},
        {"kind": "nonlinear"},
        {"kind": "binary", "upper": 2},
        {"kind": "binary", "lower": -1},
        {"lower": True},
    ],
)
def test_malformed_variable_descriptors_refused(change):
    with pytest.raises(ValueError):
        LinearVariable(**({"name": "test"} | change))


@pytest.mark.parametrize("bounds", [(np.nan, 1), (np.inf, np.inf), (0, -np.inf), (2, 1)])
def test_malformed_row_bounds_refused(bounds):
    with pytest.raises(ValueError, match="bound|lower"):
        LinearRow("row", lower=bounds[0], upper=bounds[1])


@pytest.mark.parametrize("which", ["variable_name", "variable_id", "row_name", "row_id"])
def test_duplicate_names_and_ids_refused(which):
    variables = [LinearVariable("a", id="a1"), LinearVariable("b", id="b1")]
    rows = [LinearRow("r", id="r1"), LinearRow("s", id="s1")]
    if which == "variable_name":
        variables[1] = LinearVariable("a", id="b1")
    elif which == "variable_id":
        variables[1] = LinearVariable("b", id="a1")
    elif which == "row_name":
        rows[1] = LinearRow("r", id="s1")
    else:
        rows[1] = LinearRow("s", id="r1")
    with pytest.raises(ValueError, match="unique"):
        LinearModel(variables, rows, sparse.csc_matrix((2, 2)), [1, 2])


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0]]),
        sparse.csr_matrix([[np.nan]]),
        sparse.csr_matrix([[np.inf]]),
        sparse.csr_matrix([[1j]]),
        sparse.csr_matrix([[True]]),
        sparse.csr_matrix([[1.0, 2.0]]),
        sparse.coo_matrix(([1e308, 1e308], ([0, 0], [0, 0])), shape=(1, 1)),
    ],
)
def test_matrix_requires_finite_real_sparse_coefficients_and_shape(matrix):
    with pytest.raises((ValueError, TypeError)):
        LinearModel([LinearVariable("x")], [LinearRow("r")], matrix, [1])


@pytest.mark.parametrize(
    "objective", [[np.inf], [np.nan], [1j], [True], ["1"], [1, 2], lambda x: x[0] ** 2]
)
def test_objective_requires_explicit_finite_real_vector(objective):
    with pytest.raises(ValueError, match="objective"):
        LinearModel([LinearVariable("x")], [], sparse.csc_matrix((0, 1)), objective)


def test_canonical_matrix_and_objective_are_independent_sparse_copies():
    raw = sparse.coo_matrix(([1.0, 2.0, 0.0], ([0, 0, 0], [0, 0, 1])), shape=(1, 2))
    objective = [1.0, 2.0]
    model = LinearModel(
        [LinearVariable("x"), LinearVariable("y")], [LinearRow("r", upper=3)], raw, objective
    )
    assert sparse.isspmatrix_csc(model.matrix) and model.matrix.nnz == 1
    raw.data[:] = 100
    objective[0] = 500
    assert model.matrix[0, 0] == 3
    assert model.objective[0] == 1
    assert model.solve().success


def test_original_unit_checks_do_not_clip_or_round_a_candidate():
    model = LinearModel(
        [LinearVariable("count", upper=1, kind="integer", id="v-count", unit="u")],
        [LinearRow("minimum", lower=4, id="r-min", unit="u1")],
        sparse.csc_matrix([[2]]),
        [1],
    )
    evidence = model.check_feasibility([1.5])
    assert not evidence.feasible
    assert evidence.bound_violations == {"v-count": 0.5}
    assert evidence.row_violations == {"r-min": 1}
    assert evidence.integrality_violations == {"v-count": 0.5}
    assert evidence.max_violation == 1
    assert evidence.max_integrality_violation == 0.5


def test_sparse_lp_backend_and_limit_without_fabricated_dual_gap(monkeypatch):
    from scipy import optimize

    def fake(c, **kw):
        assert sparse.issparse(kw["A_ub"])
        assert kw["options"]["time_limit"] == 0.0
        return SimpleNamespace(
            status=1, success=False, message="Time limit reached", x=np.array([2.0, 2.0])
        )

    monkeypatch.setattr(optimize, "linprog", fake)
    result = linear_fixture().solve(time_limit=0)
    assert result.status == "time_limit" and not result.success and result.feasible
    assert result.incumbent == pytest.approx([2, 2])
    assert result.dual_bound is None and result.relative_gap is None

    def generic_limit(c, **kw):
        return SimpleNamespace(status=1, success=False, message="Iteration limit reached", x=None)

    monkeypatch.setattr(optimize, "linprog", generic_limit)
    result = linear_fixture().solve()
    assert result.status == "limit" and result.incumbent is None and result.feasible is None


def test_sparse_mip_backend_and_sign_of_time_limited_bound(monkeypatch):
    from scipy import optimize

    def fake(c, **kw):
        assert sparse.issparse(kw["constraints"].A)
        assert list(kw["integrality"]) == [1, 1, 0]
        assert list(c) == [-4, -5, -2]
        return SimpleNamespace(
            status=1,
            success=False,
            message="Time limit reached",
            x=np.array([2.0, 1.0, 0.5]),
            mip_dual_bound=-15.5,
            mip_gap=1.5 / 14,
        )

    monkeypatch.setattr(optimize, "milp", fake)
    result = mixed_integer_fixture().solve(time_limit=0.1)
    assert result.status == "time_limit" and not result.success
    assert result.objective_value == pytest.approx(14)
    assert result.dual_bound == pytest.approx(15.5)
    assert result.relative_gap == pytest.approx(1.5 / 14)


@pytest.mark.parametrize("candidate", [[np.nan, 1], [np.inf, 1], [1], [9, 9]])
def test_optimal_status_cannot_promote_invalid_incumbent(monkeypatch, candidate):
    from scipy import optimize

    def fake(c, **kw):
        return SimpleNamespace(status=0, success=True, message="Optimal", x=np.array(candidate))

    monkeypatch.setattr(optimize, "linprog", fake)
    result = linear_fixture().solve()
    assert result.status == "error" and not result.success
    assert result.incumbent is None and result.dual_bound is None and result.relative_gap is None


def test_reject_unsupported_or_malformed_solve_options():
    for kwargs in (
        {"time_limit": -1},
        {"time_limit": np.nan},
        {"mip_rel_gap": 0.1},
        {"feasibility_tol": -1},
        {"integrality_tol": np.inf},
        {"presolve": 2},
    ):
        with pytest.raises(ValueError):
            linear_fixture().solve(**kwargs)


def test_callable_optimizer_still_uses_existing_api():
    opt = PhysicsOptimizer(
        {"x": (-3, 3), "y": (-3, 3)},
        lambda v: (v[0] - 2) ** 2 + (v[1] - 1) ** 2,
        [ineq(lambda v: v[0] + v[1] - 2)],
        backend="numpy",
    )
    assert set(list_methods()) == {
        "slsqp",
        "adjoint",
        "penalty",
        "augmented_lagrangian",
        "differential_evolution",
        "bayesian",
    }
    result = opt.minimize("slsqp")
    assert result.feasible and result.x == pytest.approx([1.5, 0.5], abs=1e-6)
    assert result.fun == pytest.approx(0.5)
