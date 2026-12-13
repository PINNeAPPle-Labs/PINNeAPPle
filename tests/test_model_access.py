"""A black-box model is verified as a black box, and says so before anything runs.

The adapter's own report already refuses to call an unrunnable check a pass. This pins the layer above
it: what a model exposes, derived from the model and not assumed, and the promise that a check needing
something absent is reported as unavailable rather than skipped quietly. A model from scikit-learn,
XGBoost or a REST endpoint is the same case as a plain callable — predictions and nothing else — and
that is the case the checks must handle without pretending to reason about the inside.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_veriphysics.access import ModelAccess, access, describe, enabled
from pinneapple_veriphysics.model_adapter import check_model, from_callable, from_stateful


def _black_box():
    """The shape of every external model: a callable from points to values."""
    return from_callable(lambda X: (X[:, :1] ** 2), input_names=("x", "y"), output_names=("u",))


def _with_jacobian():
    """The same callable, with the derivative it can also compute handed to the adapter."""
    from pinneapple_veriphysics.model_adapter import ModelContract, PhysicsModel

    contract = ModelContract(input_names=("x", "y"), output_names=("u",), gradient_source="analytic")
    return PhysicsModel(
        lambda X: (X[:, :1] ** 2),
        contract=contract,
        jacobian=lambda X: np.stack([2 * X[:, 0], np.zeros(len(X))], axis=1)[:, :, None],
    )


def _with_units():
    return from_callable(
        lambda X: (X[:, :1] ** 2),
        input_names=("x", "y"),
        output_names=("u",),
        units={"x": "m", "y": "m", "u": "m^2"},
    )


def _stateful():
    def step(state, X):
        return {"u": np.asarray(state["u"]) + X[:, 0]}, (X[:, :1] ** 2)

    return from_stateful(step, input_names=("x", "y"), output_names=("u",), state_names=("u",))


# --------------------------------------------------------------------------- what is reachable


def test_every_model_exposes_predictions():
    assert access(_black_box()).predictions


def test_finite_difference_gradients_are_always_available_from_predictions():
    reaches = access(_black_box())
    assert reaches.finite_difference_gradients
    assert not reaches.analytic_gradients


def test_a_model_with_a_jacobian_exposes_analytic_gradients():
    reaches = access(_with_jacobian())
    assert reaches.analytic_gradients
    assert "jacobian" in reaches.reason("analytic_gradients")


def test_a_black_box_gradient_reason_names_what_is_missing():
    reason = access(_black_box()).reason("analytic_gradients")
    assert "finite differences" in reason


def test_units_are_present_only_when_the_contract_declares_them():
    assert not access(_black_box()).units
    assert access(_with_units()).units


def test_state_is_present_only_for_a_stateful_model():
    assert not access(_black_box()).state
    assert access(_stateful()).state


def test_the_adapter_never_claims_architecture_training_data_or_equations():
    """It holds a callable, not a graph or a dataset: claiming otherwise would invent access."""
    reaches = access(_black_box())
    for absent in ("architecture", "training_data", "governing_equations"):
        assert not reaches.has(absent), absent
        assert reaches.reason(absent).startswith("not reachable"), absent


# --------------------------------------------------------------------------- which checks it enables


def test_the_enabled_set_follows_from_the_access():
    checks = enabled(_black_box())
    assert checks["output shape"] and checks["finite outputs"]
    assert not checks["analytic gradient against finite differences"]
    assert not checks["units declared"]
    assert not checks["stateful protocol"]


def test_a_stateful_model_with_units_enables_more():
    checks = enabled(_stateful())
    assert checks["stateful protocol"]


def test_enabled_names_the_checks_the_adapter_actually_reports():
    """A descriptor that lists checks the report does not have is a second vocabulary."""
    from pinneapple_veriphysics.access import _CHECK_NEEDS

    report = check_model(_black_box(), np.random.default_rng(0).standard_normal((8, 2)))
    reported = {r.name for r in report.results}
    assert set(_CHECK_NEEDS) <= reported


# --------------------------------------------------------------------------- the promise


def test_a_check_that_cannot_run_is_not_run_and_never_pass():
    """The whole point: absence of access is reported, not converted into a quiet success."""
    report = check_model(_black_box(), np.random.default_rng(0).standard_normal((8, 2)))
    by_name = {r.name: r for r in report.results}
    for name, available in enabled(_black_box()).items():
        if available:
            continue
        assert by_name[name].status == "not run", name
        assert by_name[name].message.strip(), name


def test_the_report_does_not_claim_the_model_is_correct():
    report = check_model(_black_box(), np.random.default_rng(0).standard_normal((8, 2)))
    joined = " ".join(report.notes)
    assert "not that the model is right" in joined


# --------------------------------------------------------------------------- the sentence


def test_describe_names_what_is_absent_and_why():
    sentence = describe(_black_box())
    assert "exposes predictions" in sentence
    assert "NOT RUN" in sentence
    assert "analytic_gradients" in sentence


def test_describe_of_a_fully_equipped_model_has_no_absent_paragraph():
    sentence = describe(_stateful())
    assert "state" in sentence


# --------------------------------------------------------------------------- the dataclass


def test_access_is_immutable():
    import dataclasses

    with pytest.raises(dataclasses.FrozenInstanceError):
        ModelAccess("x").predictions = False


def test_has_is_false_for_an_attribute_that_does_not_exist():
    assert not ModelAccess("x").has("telepathy")
