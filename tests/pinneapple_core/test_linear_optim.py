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


@pytest.mark.parametrize(
    "constructor", [sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array]
)
@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_compressed_duplicate_integer_coefficients_are_converted_before_sum(constructor, dtype):
    largest = np.iinfo(dtype).max
    raw = constructor((np.array([largest, largest], dtype=dtype), [0, 0], [0, 2]), shape=(1, 1))
    model = LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])
    assert model.matrix[0, 0] == pytest.approx(float(largest) * 2)
    assert raw.nnz == 2 and raw.data.tolist() == [largest, largest]


@pytest.mark.parametrize("constructor", [sparse.csr_matrix, sparse.csc_matrix])
def test_compressed_duplicate_float_sum_must_remain_finite(constructor):
    raw = constructor(([1e308, 1e308], [0, 0], [0, 2]), shape=(1, 1))
    with pytest.raises(ValueError, match="finite"):
        LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])


@pytest.mark.parametrize("constructor", [sparse.csr_matrix, sparse.csc_matrix, sparse.coo_matrix])
def test_invalid_sparse_index_is_rejected_before_conversion(constructor):
    raw = constructor([[1]])
    if raw.format == "coo":
        raw.row[0] = 1
    else:
        raw.indices[0] = -1
    with pytest.raises(ValueError, match="storage|index|indices"):
        LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])


@pytest.mark.parametrize("constructor", [sparse.csr_matrix, sparse.csc_matrix])
def test_invalid_compressed_pointer_is_rejected_before_conversion(constructor):
    raw = constructor([[1]])
    raw.indptr[0] = 1
    with pytest.raises(ValueError, match="storage|pointer"):
        LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])


@pytest.mark.parametrize("mixed", [[True, 1.0], (np.bool_(False), 2)])
def test_mixed_boolean_real_objective_and_candidate_are_rejected(mixed):
    variables = [LinearVariable("x"), LinearVariable("y")]
    matrix = sparse.csc_matrix((0, 2))
    with pytest.raises(ValueError, match="objective"):
        LinearModel(variables, [], matrix, mixed)
    model = LinearModel(variables, [], matrix, [1, 2])
    with pytest.raises(ValueError, match="candidate"):
        model.check_feasibility(mixed)


@pytest.mark.parametrize("coefficient", [1e16, 1e308])
def test_real_highs_model_error_is_not_infeasibility(coefficient):
    model = LinearModel(
        [LinearVariable("x", upper=1)],
        [LinearRow("r", upper=coefficient)],
        sparse.csr_matrix([[coefficient]]),
        [1],
        sense="maximize",
    )
    assert model.check_feasibility([0]).feasible
    result = model.solve()
    assert result.status != "infeasible"
    assert not result.success or result.params == pytest.approx({"x": 1})
    if not result.success:
        assert result.status in {"error", "unknown"}
        assert "model error" in result.message.lower() or "error" in result.message.lower()


@pytest.mark.parametrize(
    "sense,bound,gap",
    [
        ("maximize", -1, 0),
        ("minimize", 3, 0),
        ("maximize", -3, -0.1),
        ("maximize", -3, 0),
        ("maximize", -3, 0.5),
        ("maximize", -2, np.nan),
        ("maximize", np.inf, 0),
    ],
)
def test_contradictory_mip_optimality_evidence_is_rejected(monkeypatch, sense, bound, gap):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=0,
            success=True,
            message="Optimal",
            x=np.array([2.0]),
            mip_dual_bound=bound,
            mip_gap=gap,
        ),
    )
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
        sense=sense,
    )
    result = model.solve()
    assert result.status == "error" and not result.success
    assert result.incumbent == pytest.approx([2])
    assert result.dual_bound is None and result.relative_gap is None
    assert "evidence" in result.message.lower()


@pytest.mark.parametrize(
    "code,message", [(4, "Unbounded or infeasible"), (2, "Model error"), (4, "Unknown")]
)
def test_ambiguous_error_or_unknown_preserves_only_verified_candidate(monkeypatch, code, message):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=code,
            success=False,
            message=message,
            x=np.array([2.0]),
            mip_dual_bound=-3,
            mip_gap=0.5,
        ),
    )
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
        sense="maximize",
    )
    result = model.solve()
    assert result.status in {"infeasible_or_unbounded", "error", "unknown"}
    assert not result.success and result.feasible
    assert result.incumbent == pytest.approx([2])
    assert result.dual_bound is None and result.relative_gap is None


def test_missing_optimal_mip_evidence_is_unknown_not_invalid(monkeypatch):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=0,
            success=True,
            message="Optimal",
            x=np.array([2.0]),
            mip_dual_bound=None,
            mip_gap=None,
        ),
    )
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
        sense="maximize",
    )
    result = model.solve()
    assert result.status == "unknown" and not result.success
    assert result.incumbent == pytest.approx([2])
    assert result.dual_bound is None and result.relative_gap is None
    assert "missing" in result.message.lower()


@pytest.mark.parametrize("format_name", ["coo", "csr", "csc", "bsr", "dia", "dok", "lil"])
def test_standard_sparse_formats_preserve_tiny_matrix_and_input(format_name):
    raw = sparse.coo_matrix([[1, 2], [3, 4]], dtype=np.int64).asformat(format_name)
    model = LinearModel(
        [LinearVariable("x"), LinearVariable("y")], [LinearRow("r"), LinearRow("s")], raw, [1, 1]
    )
    np.testing.assert_array_equal(model.matrix.toarray(), [[1, 2], [3, 4]])
    assert raw.dtype == np.int64


@pytest.mark.parametrize(
    "sense,bound,gap,requested",
    [
        ("maximize", -2.0000001, 5e-8, 0.0),
        ("minimize", 1.9999999, 5e-8, 0.0),
        ("maximize", -3.0, 0.5, 0.5),
        ("minimize", 1.0, 0.5, 0.5),
    ],
)
def test_consistent_mip_gap_and_declared_tolerance_can_be_accepted(
    monkeypatch, sense, bound, gap, requested
):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=0,
            success=True,
            message="Optimal",
            x=np.array([2.0]),
            mip_dual_bound=bound,
            mip_gap=gap,
        ),
    )
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
        sense=sense,
    )
    result = model.solve(mip_rel_gap=requested)
    # Numeric roundoff at a zero requested gap must not masquerade as a large gap.
    assert result.success
    assert result.relative_gap == pytest.approx(gap)


@pytest.mark.parametrize("bound,gap", [(None, 0.0), (-2.0, None)])
def test_missing_partial_mip_optimality_evidence_is_unknown(monkeypatch, bound, gap):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=0,
            success=True,
            message="Optimal",
            x=np.array([2.0]),
            mip_dual_bound=bound,
            mip_gap=gap,
        ),
    )
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
        sense="maximize",
    )
    result = model.solve()
    assert result.status == "unknown" and result.incumbent == pytest.approx([2])
    assert result.dual_bound is None and result.relative_gap is None


def test_limited_mip_without_incumbent_can_retain_available_bound(monkeypatch):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=1,
            success=False,
            message="Time limit reached",
            x=None,
            mip_dual_bound=-3.0,
            mip_gap=None,
        ),
    )
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
        sense="maximize",
    )
    result = model.solve()
    assert result.status == "time_limit" and result.incumbent is None
    assert result.dual_bound == 3 and result.relative_gap is None


def test_definite_infeasibility_with_verified_incumbent_is_contradictory(monkeypatch):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=2,
            success=False,
            message="Infeasible",
            x=np.array([2.0]),
            mip_dual_bound=-3.0,
            mip_gap=0.5,
        ),
    )
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
        sense="maximize",
    )
    result = model.solve()
    assert result.status == "error" and result.incumbent == pytest.approx([2])
    assert result.dual_bound is None and result.relative_gap is None


def test_zero_incumbent_limited_mip_keeps_bound_but_not_infinite_gap(monkeypatch):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=1,
            success=False,
            message="Time limit reached",
            x=np.array([0.0]),
            mip_dual_bound=-3.0,
            mip_gap=np.inf,
        ),
    )
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [1],
        sense="maximize",
    )
    result = model.solve()
    assert result.status == "time_limit" and result.incumbent == pytest.approx([0])
    assert result.dual_bound == 3 and result.relative_gap is None
    assert "unavailable" in result.message


@pytest.mark.parametrize(
    "sense,coefficient,expected",
    [("maximize", -1.0, 0.0), ("minimize", -1.0, -3.0), ("maximize", 0.0, 0.0)],
)
def test_actual_mip_zero_and_negative_optima_have_consistent_evidence(sense, coefficient, expected):
    model = LinearModel(
        [LinearVariable("x", upper=3, kind="integer")],
        [],
        sparse.csc_matrix((0, 1)),
        [coefficient],
        sense=sense,
    )
    result = model.solve(mip_rel_gap=0)
    assert result.success and result.objective_value == pytest.approx(expected)
    assert result.dual_bound == pytest.approx(expected) and result.relative_gap == pytest.approx(0)


@pytest.mark.parametrize("constructor", [sparse.csr_matrix, sparse.csc_matrix])
def test_compressed_duplicate_finite_cancellation_and_coalescing(constructor):
    raw = constructor(([1e308, -1e308, 3.0], [0, 0, 0], [0, 3]), shape=(1, 1))
    model = LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])
    assert model.matrix[0, 0] == 3.0
    assert raw.nnz == 3


def test_coo_duplicate_int64_coefficients_are_converted_before_sum():
    largest = np.iinfo(np.int64).max
    raw = sparse.coo_matrix(
        (np.array([largest, largest], dtype=np.int64), ([0, 0], [0, 0])), shape=(1, 1)
    )
    model = LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])
    assert model.matrix[0, 0] == pytest.approx(2 * float(largest))
    assert raw.nnz == 2


@pytest.mark.parametrize(
    "code,message", [(2, "HiGHS Status 4: Numerical difficulty"), (3, "Model error")]
)
def test_status_error_precedes_misleading_numeric_code(monkeypatch, code, message):
    from scipy import optimize

    monkeypatch.setattr(
        optimize,
        "linprog",
        lambda *args, **kwargs: SimpleNamespace(
            status=code, success=False, message=message, x=None
        ),
    )
    result = linear_fixture().solve()
    assert result.status == "error" and result.solver_status == code
    assert message in result.message


def _duplicate_integer_matrix(format_name, coefficients, dtype=np.int64):
    data = np.array(coefficients, dtype=dtype)
    if format_name == "coo":
        return sparse.coo_matrix((data, ([0] * len(data), [0] * len(data))), shape=(1, 1))
    if format_name == "bsr":
        return sparse.bsr_matrix(
            (data.reshape(-1, 1, 1), [0] * len(data), [0, len(data)]), shape=(1, 1)
        )
    constructor = sparse.csr_matrix if format_name == "csr" else sparse.csc_matrix
    return constructor((data, [0] * len(data), [0, len(data)]), shape=(1, 1))


@pytest.mark.parametrize("format_name", ["csr", "csc", "coo", "bsr"])
@pytest.mark.parametrize(
    "coefficients,expected",
    [
        ([2**53 + 1, -(2**53)], 1),
        ([np.iinfo(np.int64).max, np.iinfo(np.int64).min], -1),
        ([-(2**53), 2**53 + 1], 1),
        ([2**53 + 1, 2**53 + 1], 2**54 + 2),
        ([2**53 + 1, 1], 2**53 + 2),
        ([np.iinfo(np.int64).max, np.iinfo(np.int64).max], 2 * int(np.iinfo(np.int64).max)),
    ],
)
def test_integer_duplicate_exact_sum_before_float_rounding(format_name, coefficients, expected):
    raw = _duplicate_integer_matrix(format_name, coefficients)
    model = LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])
    assert model.matrix[0, 0] == float(expected)
    assert raw.nnz == 2


@pytest.mark.parametrize("format_name", ["csr", "csc", "coo", "bsr"])
def test_integer_cancellation_preserves_declared_feasible_region_and_optimum(format_name):
    raw = _duplicate_integer_matrix(format_name, [2**53 + 1, -(2**53)])
    model = LinearModel(
        [LinearVariable("x", upper=3)], [LinearRow("r", upper=1)], raw, [1], sense="maximize"
    )
    assert model.matrix[0, 0] == 1
    # Independently hand-computed exact row: (2**53 + 1 - 2**53) * 3 = 3.
    audit = model.check_feasibility([3])
    assert not audit.feasible and audit.row_violations == {"r": 2}
    assert model.check_feasibility([1]).feasible
    result = model.solve()
    assert result.success and result.params == pytest.approx({"x": 1})
    assert result.objective_value == pytest.approx(1)
    assert result.feasibility.row_violations == {"r": 0}


def test_block_sparse_duplicate_integers_preserve_individual_cell_coordinates():
    large = 2**53
    blocks = np.array(
        [[[large + 1, 2], [3, large + 3]], [[-large, 4], [5, -large]], [[7, 8], [9, 10]]],
        dtype=np.int64,
    )
    # Two duplicate 2x2 blocks at (block row 1, block col 0), a distinct block at (0, 1).
    raw = sparse.bsr_matrix((blocks[[2, 0, 1]], [1, 0, 0], [0, 1, 3]), shape=(4, 4))
    model = LinearModel(
        [LinearVariable(f"x{i}") for i in range(4)],
        [LinearRow(f"r{i}") for i in range(4)],
        raw,
        [1] * 4,
    )
    assert model.matrix.toarray().tolist() == [
        [0, 0, 7, 8],
        [0, 0, 9, 10],
        [1, 6, 0, 0],
        [8, 3, 0, 0],
    ]
    assert raw.nnz == 12


@pytest.mark.parametrize("format_name", ["csr", "csc", "coo", "bsr"])
def test_unsigned_integer_duplicate_sum_without_fixed_width_wrap(format_name):
    largest = int(np.iinfo(np.uint64).max)
    raw = _duplicate_integer_matrix(format_name, [largest, largest], dtype=np.uint64)
    model = LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])
    assert model.matrix[0, 0] == float(2 * largest)
    assert raw.nnz == 2


def test_lil_duplicate_integer_storage_preserves_exact_cancellation():
    raw = sparse.lil_matrix((1, 1), dtype=np.int64)
    raw.rows[0] = [0, 0]
    raw.data[0] = [np.int64(2**53 + 1), np.int64(-(2**53))]
    model = LinearModel([LinearVariable("x")], [LinearRow("r")], raw, [1])
    assert model.matrix[0, 0] == 1
    assert raw.nnz == 2
