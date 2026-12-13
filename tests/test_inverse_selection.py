"""Getting a problem into the inverse solver, and choosing the method with a reason instead of a guess."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_analysis.inverse_problems.forward import (
    CallableModel,
    ForwardModel,
    Observations,
    Parameter,
    ParameterSet,
)
from pinneapple_analysis.inverse_problems.selection import (
    KINDS,
    Selection,
    Unidentifiable,
    build,
    check,
    forward,
    select,
    solve_auto,
)
from pinneapple_analysis.inverse_problems.studio import InverseProblem


def _observations(values=(2.0, 4.0, 6.0), sigma=0.01):
    return Observations(
        {"x": np.array([1.0, 2.0, 3.0])},
        sigma,
        observable=np.array(["y"] * 3),
        values=np.array(values),
    )


def _linear(**kwargs):
    return build(
        lambda theta, inputs: theta["k"] * inputs["x"],
        _observations(),
        [Parameter("k", 1.0, 0.1, 10.0)],
        name="linear",
        **kwargs,
    )


# -- the adapters ------------------------------------------------------------
def test_a_plain_function_becomes_a_forward_model():
    model = forward(lambda theta, inputs: theta["k"] * inputs["x"], name="linear")
    assert isinstance(model, CallableModel)
    assert model.name == "linear"


def test_a_function_that_takes_only_the_parameters_is_accepted():
    model = forward(lambda theta: np.array([theta["k"], theta["k"]]), name="theta_only")
    assert isinstance(model, CallableModel)


def test_a_forward_model_is_passed_through_unchanged():
    model = forward(lambda theta, inputs: theta["k"] * inputs["x"], name="linear")
    assert forward(model) is model


def test_something_with_predict_is_treated_as_a_trained_model():
    class Surrogate:
        def predict(self, matrix, **theta):
            return matrix[:, 0] * theta.get("k", 1.0)

    model = forward(Surrogate())
    assert isinstance(model, CallableModel)


def test_something_with_predict_fn_is_treated_as_a_solver_result():
    class Solution:
        def predict_fn(self, matrix, **theta):
            return matrix[:, 0] * theta.get("k", 1.0)

    model = forward(Solution())
    assert isinstance(model, CallableModel)


def test_something_with_none_of_the_three_is_refused():
    class Nothing:
        pass

    with pytest.raises(TypeError, match="no predict_fn, no predict"):
        forward(Nothing())


def test_a_missing_model_file_says_so():
    with pytest.raises(FileNotFoundError, match="does not exist"):
        forward("/tmp/definitely-not-a-model.ptc")


def test_an_unknown_model_format_names_the_ones_it_loads():
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "model.weights"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="not a model format"):
        forward(path)


def test_the_kinds_are_the_ones_the_module_documents():
    assert set(KINDS) == {"forward_model", "function", "solution", "surrogate", "file"}


def test_building_a_problem_fills_the_columns_from_the_observations():
    problem = _linear()
    assert problem.model.inputs == ["x"]
    assert problem.model.outputs == ["y"]


# -- the five explicit inputs ------------------------------------------------
def test_a_well_stated_problem_passes_the_check():
    assert check(_linear()) == []


def test_observations_without_values_are_reported():
    problem = InverseProblem(
        model=forward(lambda theta, inputs: theta["k"] * inputs["x"]),
        observations=Observations({"x": np.array([1.0, 2.0])}, 0.01, observable=np.array(["y"] * 2)),
        parameters=[Parameter("k", 1.0, 0.1, 10.0)],
    )
    assert any("no measured values" in p for p in check(problem))


def test_a_non_positive_measurement_uncertainty_is_reported():
    problem = _linear()
    problem.observations.sigma = np.array([0.01, 0.0, 0.01])
    assert any("positive, finite sigma" in p for p in check(problem))


def test_a_problem_with_no_free_parameter_is_reported():
    problem = InverseProblem(
        model=forward(lambda theta, inputs: inputs["x"]),
        observations=_observations(),
        parameters=[Parameter("k", 1.0, 0.1, 10.0, fixed=True)],
    )
    assert any("no free parameter" in p for p in check(problem))


def test_an_empty_parameter_range_is_reported():
    # Parameter accepts lower == upper, so the check is the only thing that catches it
    problem = InverseProblem(
        model=forward(lambda theta, inputs: theta["k"] * inputs["x"]),
        observations=_observations(),
        parameters=[Parameter("k", 1.0, 1.0, 1.0)],
    )
    assert any("empty range" in p for p in check(problem))


# -- the selection -----------------------------------------------------------
def test_a_cheap_differentiable_problem_gets_least_squares_with_a_reason():
    selection = select(_linear())
    assert selection.refused is False
    assert selection.method == "least_squares"
    assert "finite-difference" in selection.rationale


def test_the_selection_carries_the_identifiability_report():
    selection = select(_linear())
    assert selection.identifiability is not None
    assert selection.identifiability.n_parameters == 1


def test_a_problem_that_does_not_state_its_inputs_is_refused_before_anything_runs():
    problem = InverseProblem(
        model=forward(lambda theta, inputs: theta["k"] * inputs["x"]),
        observations=Observations({"x": np.array([1.0, 2.0])}, 0.01, observable=np.array(["y"] * 2)),
        parameters=[Parameter("k", 1.0, 0.1, 10.0)],
    )
    selection = select(problem)
    assert selection.refused is True
    assert "no measured values" in selection.reason


def test_an_unidentifiable_problem_is_refused_and_the_reason_names_the_parameters():
    problem = build(
        lambda theta, inputs: theta["a"] * theta["b"] * inputs["x"],
        _observations(),
        [Parameter("a", 1.0, 0.1, 10.0), Parameter("b", 1.0, 0.1, 10.0)],
    )
    selection = select(problem)
    assert selection.refused is True
    assert "a, b" in selection.reason
    assert "rank 1 of 2" in selection.reason


def test_more_unknowns_than_measurements_is_refused_by_default():
    problem = build(
        lambda theta, inputs: theta["a"] * inputs["x"] + theta["b"] * inputs["x"] ** 2 + theta["c"],
        Observations({"x": np.array([1.0, 2.0])}, 0.01, observable=np.array(["y"] * 2),
                     values=np.array([2.0, 4.0])),
        [Parameter("a", 1.0, 0.1, 10.0), Parameter("b", 1.0, 0.1, 10.0), Parameter("c", 0.5, 0.1, 10.0)],
    )
    selection = select(problem)
    assert selection.refused is True
    assert "3 unknowns against 2 measurements" in selection.reason


def test_the_regularised_route_is_available_when_the_caller_asks_for_it():
    problem = build(
        lambda theta, inputs: theta["a"] * inputs["x"] + theta["b"] * inputs["x"] ** 2 + theta["c"],
        Observations({"x": np.array([1.0, 2.0])}, 0.01, observable=np.array(["y"] * 2),
                     values=np.array([2.0, 4.0])),
        [Parameter("a", 1.0, 0.1, 10.0), Parameter("b", 1.0, 0.1, 10.0), Parameter("c", 0.5, 0.1, 10.0)],
    )
    selection = select(problem, allow_regularised=True)
    assert selection.refused is False
    assert selection.method == "bayesian"
    assert "prior decides" in selection.rationale


def test_a_selection_describes_itself_both_ways():
    assert select(_linear()).describe().startswith("least_squares: ")
    refused = Selection("", "", refused=True, reason="nothing to see")
    assert refused.describe() == "refused: nothing to see"


# -- the front door ----------------------------------------------------------
def test_solve_auto_recovers_the_parameter():
    result = solve_auto(_linear())
    assert result["status"] == "done"
    assert result["theta"]["k"] == pytest.approx(2.0, rel=1e-6)


def test_solve_auto_raises_rather_than_returning_a_number_for_an_unidentifiable_problem():
    problem = build(
        lambda theta, inputs: theta["a"] * theta["b"] * inputs["x"],
        _observations(),
        [Parameter("a", 1.0, 0.1, 10.0), Parameter("b", 1.0, 0.1, 10.0)],
    )
    with pytest.raises(Unidentifiable) as caught:
        solve_auto(problem)
    assert caught.value.selection.refused is True
    assert "cannot be determined" in str(caught.value)


# -- the namespace -----------------------------------------------------------
def test_the_inverse_namespace_reaches_the_selection():
    import pinneapple as pp

    assert pp.inverse.select is select
    assert pp.inverse.solve_auto is solve_auto
    assert pp.inverse.Unidentifiable is Unidentifiable
    assert pp.inverse.build is build


def test_the_package_already_had_a_front_door_and_this_module_does_not_replace_it():
    # studio.InverseProblem and studio.solve_inverse are the implementation; this module adapts into them
    from pinneapple_analysis.inverse_problems import studio

    assert studio.InverseProblem is InverseProblem
    assert callable(studio.solve_inverse)
    assert isinstance(_linear().params, ParameterSet)
    assert isinstance(_linear().model, ForwardModel)
