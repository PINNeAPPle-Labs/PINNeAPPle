"""Code verification by manufactured solutions (#436): the harness and every registered solver case.

Two kinds of test live here.

The per-case tests are the acceptance of the issue: each solver the registry covers must show the order of accuracy
its scheme claims, on a solution that was chosen first and a source derived from it. They are the tests that would
have caught a wrong stencil or a source term assembled with the wrong sign.

The harness tests make sure the check can fail: a deliberately first-order scheme declared as second order must come
out as a failure, an error that does not decrease must come out as a failure, and a study with two grids must be
refused instead of producing a number that looks like an order.
"""
from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from pinneapple_analysis.verification.mms import (
    CASES,
    NOT_YET_COVERED,
    GridSolution,
    MMSResult,
    manufactured_source,
    mms_verify,
    observed_order,
    results_table,
    run_case,
)

# ---------------------------------------------------------------------------
# The registered cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(CASES))
def test_registered_case_shows_the_order_of_its_scheme(name):
    result = run_case(name)
    passed, reason = result.verdict()
    assert passed, f"{name}: {reason}"
    # The finest interval is what the verdict uses; an order recovered from three grids must not be accidental.
    assert np.isfinite(result.order)
    assert len(result.orders_l2) == len(result.resolutions) - 1


def test_every_case_declares_where_its_source_comes_from():
    for name, case in CASES.items():
        assert case["source"].strip(), f"{name} has no recorded manufactured source"
        assert case["family"].strip(), f"{name} has no solver family"


def test_results_table_lists_a_row_per_case():
    table = results_table([run_case("fdm_poisson_2d")])
    assert "| case |" in table
    assert "fdm_poisson_2d" in table
    assert "PASS" in table


def test_uncovered_solvers_are_listed_with_a_reason():
    # The point of the table is that "every solver has an MMS test" is countable rather than claimed.
    assert NOT_YET_COVERED, "the uncovered list is empty but not every solver family has a case"
    for name, reason in NOT_YET_COVERED.items():
        assert len(reason) > 40, f"{name} needs a real reason, not a placeholder"


# ---------------------------------------------------------------------------
# The harness must be able to fail
# ---------------------------------------------------------------------------

def _first_order_scheme(n: int) -> GridSolution:
    """One-sided differences on ``u = sin(pi x)``: formally first order, and the harness must say so."""
    x = np.linspace(0.0, 1.0, n)
    # a first-order-accurate approximation of sin(pi x): the value plus an O(h) consistent perturbation
    h = 1.0 / (n - 1)
    return GridSolution(np.sin(np.pi * x) + 0.5 * h, (x,))


def test_first_order_scheme_declared_as_second_order_fails():
    result = mms_verify("broken", _first_order_scheme, lambda X: np.sin(np.pi * X), formal_order=2.0,
                        resolutions=(17, 33, 65))
    passed, reason = result.verdict()
    assert not passed
    assert result.order == pytest.approx(1.0, abs=0.05)
    assert "below the formal" in reason


def test_error_that_does_not_decrease_fails():
    def stuck(n: int) -> GridSolution:
        x = np.linspace(0.0, 1.0, n)
        return GridSolution(np.sin(np.pi * x) + 0.01, (x,))

    result = mms_verify("stuck", stuck, lambda X: np.sin(np.pi * X), formal_order=2.0, resolutions=(17, 33, 65))
    passed, reason = result.verdict()
    assert not passed
    assert result.order == pytest.approx(0.0, abs=0.05)


def test_a_solver_exact_to_round_off_is_reported_rather_than_passed():
    def exact_solver(n: int) -> GridSolution:
        x = np.linspace(0.0, 1.0, n)
        return GridSolution(np.sin(np.pi * x), (x,))

    result = mms_verify("exact", exact_solver, lambda X: np.sin(np.pi * X), resolutions=(17, 33, 65))
    passed, reason = result.verdict()
    assert not passed
    assert "no observed order" in reason


def test_superconvergence_is_only_accepted_when_the_case_declares_it():
    def fast(n: int) -> GridSolution:
        x = np.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        return GridSolution(np.sin(np.pi * x) + h ** 4, (x,))

    strict = mms_verify("fast", fast, lambda X: np.sin(np.pi * X), formal_order=2.0, resolutions=(17, 33, 65))
    assert not strict.verdict()[0], "an order above the formal one must not pass silently"

    declared = mms_verify("fast", fast, lambda X: np.sin(np.pi * X), formal_order=2.0, resolutions=(17, 33, 65),
                          order_check="at_least")
    assert declared.verdict()[0]


# ---------------------------------------------------------------------------
# Input validation: a study that cannot produce a meaningful order must not produce one
# ---------------------------------------------------------------------------

def test_two_resolutions_are_refused():
    with pytest.raises(ValueError, match="at least three"):
        mms_verify("two", _first_order_scheme, lambda X: np.sin(np.pi * X), resolutions=(17, 33))


def test_non_uniform_refinement_is_refused():
    def irregular(n: int) -> GridSolution:
        x = np.linspace(0.0, 1.0, n)
        return GridSolution(np.sin(np.pi * x), (x,))

    with pytest.raises(ValueError, match="constant-ratio"):
        mms_verify("irregular", irregular, lambda X: np.sin(np.pi * X), resolutions=(17, 33, 100))


def test_a_solver_that_does_not_return_a_grid_solution_is_refused():
    with pytest.raises(TypeError, match="GridSolution"):
        mms_verify("bare", lambda n: np.zeros((n,)), lambda X: X)


def test_a_non_finite_result_is_refused():
    def nan_solver(n: int) -> GridSolution:
        x = np.linspace(0.0, 1.0, n)
        values = np.sin(np.pi * x)
        values[n // 2] = np.nan
        return GridSolution(values, (x,))

    with pytest.raises(ValueError, match="non-finite"):
        mms_verify("nan", nan_solver, lambda X: np.sin(np.pi * X))


def test_grid_solution_rejects_mismatched_coordinates():
    with pytest.raises(ValueError, match="coordinate array"):
        GridSolution(np.zeros((5, 5)), (np.linspace(0, 1, 5),))
    with pytest.raises(ValueError, match="coordinate array"):
        GridSolution(np.zeros((5, 5)), (np.linspace(0, 1, 5), np.linspace(0, 1, 4)))


# ---------------------------------------------------------------------------
# The symbolic source
# ---------------------------------------------------------------------------

def test_manufactured_source_of_the_two_dimensional_laplacian():
    x, y = sp.symbols("x y", real=True)
    u = sp.Function("u")
    src = manufactured_source(-sp.diff(u(x, y), x, 2) - sp.diff(u(x, y), y, 2),
                              sp.sin(sp.pi * x) * sp.sin(sp.pi * y))
    expected = 2 * sp.pi ** 2 * sp.sin(sp.pi * x) * sp.sin(sp.pi * y)
    assert sp.simplify(src.expression - expected) == 0
    # the callable agrees with the expression
    got = src(np.array([0.3]), np.array([0.7]))
    assert float(np.asarray(got).ravel()[0]) == pytest.approx(float(expected.subs({x: 0.3, y: 0.7})))


def test_manufactured_source_carries_a_parameter():
    x = sp.Symbol("x", real=True)
    u = sp.Function("u")
    src = manufactured_source(sp.diff(u(x), x, 2), sp.exp(-x), variables=("x",))
    assert sp.simplify(src.expression - sp.exp(-x)) == 0

    alpha = sp.Symbol("alpha")
    src2 = manufactured_source(alpha * sp.diff(u(x), x, 2), sp.exp(-x), variables=("x",),
                               parameters={"alpha": 3.0})
    assert sp.simplify(src2.expression - 3 * sp.exp(-x)) == 0


def test_manufactured_source_reports_a_free_symbol_it_was_not_given():
    x = sp.Symbol("x", real=True)
    u = sp.Function("u")
    with pytest.raises(ValueError, match="free symbols"):
        manufactured_source(sp.Symbol("k") * sp.diff(u(x), x, 2), sp.exp(-x), variables=("x",))


def test_manufactured_source_needs_a_field_application():
    x = sp.Symbol("x", real=True)
    with pytest.raises(ValueError, match="field application"):
        manufactured_source(sp.diff(sp.sin(x), x), sp.sin(x), variables=("x",))


def test_observed_order_recovers_a_known_exponent():
    assert observed_order(0.04, 0.01, 2.0) == pytest.approx(2.0)
    assert observed_order(0.02, 0.01, 2.0) == pytest.approx(1.0)
    assert np.isnan(observed_order(0.0, 0.0, 2.0))


def test_mms_result_reports_the_finest_interval_in_the_declared_norm():
    result = MMSResult(name="x", family="f", formal_order=2.0, resolutions=(17, 33, 65),
                       errors_l2=(1e-2, 2.5e-3, 6.25e-4), errors_linf=(2e-2, 5e-3, 1.25e-3),
                       orders_l2=(2.0, 2.0), orders_linf=(2.0, 2.0))
    assert result.errors == result.errors_l2
    assert result.order == pytest.approx(2.0)
    assert result.verdict()[0]


# ---------------------------------------------------------------------------
# The solver hooks the cases needed (and their regressions)
# ---------------------------------------------------------------------------

def test_heat_solver_starts_from_the_declared_initial_condition():
    """The 2-D heat solve used to start from u=0 whatever the problem said (#436)."""
    from pinneapple_physics.pde_environment.spec import ConditionSpec, PDETermSpec, ProblemSpec
    from pinneapple_simulation.numerical_solvers.fdm import FDMSolver

    def spec(with_initial: bool) -> ProblemSpec:
        conditions = []
        if with_initial:
            conditions.append(ConditionSpec(
                name="initial", kind="initial", fields=("u",), selector_type="all",
                value_fn=lambda X, ctx: 1.0 + 0.0 * X[:, 0]))
        problem = ProblemSpec(
            name="ic_probe", dim=2, coords=("x", "y"), fields=("u",),
            pde=PDETermSpec(kind="heat", fields=("u",), coords=("x", "y"), params={"alpha": 1e-9}),
            conditions=tuple(conditions), domain_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0), "t": (0.0, 1e-3)},
        )
        return problem

    with_ic = FDMSolver(nx=8, ny=8, nt=4).solve_from_spec(spec(True)).result.numpy()
    without_ic = FDMSolver(nx=8, ny=8, nt=4).solve_from_spec(spec(False)).result.numpy()
    # a nearly-insulating medium for a short time: the declared field is still there, the undeclared one is not
    assert np.allclose(with_ic, 1.0, atol=1e-3)
    assert np.allclose(without_ic, 0.0, atol=1e-6)


def test_elliptic_source_array_of_the_wrong_shape_is_refused():
    from pinneapple_simulation.numerical_solvers.fdm import _source_field

    XX, YY = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 3), indexing="ij")
    assert _source_field(2.0, XX, YY).shape == (5, 3)
    assert np.allclose(_source_field(lambda x, y: x + y, XX, YY), XX + YY)
    with pytest.raises(ValueError, match="does not broadcast"):
        _source_field(np.zeros((4, 4)), XX, YY)
    with pytest.raises(ValueError, match="non-finite"):
        _source_field(lambda x, y: np.full_like(x, np.nan), XX, YY)


def test_a_callable_body_force_matches_the_constant_one_when_it_is_constant():
    from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh

    def solve(body) -> np.ndarray:
        mesh = box_mesh(1.0, 1.0, 1.0, 2, 2, 2)
        fem = SolidFEM(mesh, E=70e9, nu=0.3)
        fem.fix(mesh.face_nodes("x-"), dofs=(0, 1, 2))
        fem.load_body(body)
        return fem.solve().u

    constant = solve((0.0, 0.0, -1e6))
    callable_ = solve(lambda points: np.tile(np.array([0.0, 0.0, -1e6]), (len(points), 1)))
    assert np.allclose(constant, callable_, rtol=1e-10, atol=1e-18)
