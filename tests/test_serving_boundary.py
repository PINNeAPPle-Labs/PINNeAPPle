"""Phase 40: the request boundary -- schema, then envelope, then a number or a refusal.

The phase asks for two things, and the tests are shaped to make each of them falsifiable:

* **the schema and the operating domain are validated at the boundary** -- a request is checked for its fields,
  its units and its declared range *before* the model sees it, and every problem comes back at once;
* **abstention and fallback to a physical solver are implemented and exercised** -- a request inside the schema
  and outside the envelope is never answered with an extrapolated number: it is handed to the solver
  (``fallback``, with the audit trail saying which case and why) or abstained from with the distance.

The distinction the module is built around: a bad *request* is rejected, a hard *question* is abstained from. A
serving layer that collapses the two either answers nonsense or refuses work it could have done.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from pinneapple_analysis.uncertainty.applicability import ApplicabilityDomain
from pinneapple_analysis.uncertainty.prediction import GuardedPredictor
from pinneapple_tools.serving import Answer, Field, InputSchema, ServingBoundary


class LinearHead:
    """``y = 2 x`` with a proportional standard deviation: hand-checkable, so the test can assert the number."""

    level = 0.9
    name = "linear"

    def mean_std(self, X):
        x = np.asarray(X, dtype=float)[:, 0]
        return 2.0 * x, 0.05 * np.abs(x) + 0.01


def _solver(X):
    """The high-fidelity answer: the same 2x, at ten times the cost and no uncertainty."""
    return 2.0 * np.asarray(X, dtype=float)[:, 0]


def _envelope() -> ApplicabilityDomain:
    reference = np.linspace(1.0, 10.0, 40).reshape(-1, 1)
    return ApplicabilityDomain.fit(reference, names=["length"])


def _boundary(*, solver=None, audit_path=None) -> ServingBoundary:
    predictor = GuardedPredictor(LinearHead(), _envelope(), solver=solver, audit_path=audit_path)
    schema = InputSchema((Field("length", "m", low=0.1, high=10.0),), name="bar")
    return ServingBoundary(predictor, schema, output_unit="N", name="bar-pull")


# ── the schema ───────────────────────────────────────────────────────────────────────────────────────────
def test_a_request_that_matches_the_schema_is_accepted():
    schema = InputSchema((Field("length", "m", low=0.1, high=10.0), Field("angle", "deg", low=0.0, high=90.0)))

    assert schema.validate({"length": 2.0, "angle": 30.0}) == []


def test_a_missing_field_is_rejected_and_named():
    problems = InputSchema((Field("length", "m"), Field("angle", "deg"))).validate({"length": 2.0})

    assert problems == ["'angle' (deg) is missing"]


def test_an_unknown_field_is_rejected_because_nobody_reads_it():
    problems = InputSchema((Field("length", "m"),)).validate({"length": 2.0, "lenght": 3.0})

    assert len(problems) == 1
    assert "lenght" in problems[0] and "not an input" in problems[0]


def test_every_problem_comes_back_at_once():
    schema = InputSchema((Field("length", "m", low=0.1, high=10.0), Field("angle", "deg", low=0.0, high=90.0)))

    problems = schema.validate({"length": 20.0, "angle": 180.0, "extra": 1})

    assert len(problems) == 3


def test_a_wrong_unit_is_refused_rather_than_converted():
    schema = InputSchema((Field("length", "m", low=0.1, high=10.0),))

    problems = schema.validate({"length": {"value": 2000.0, "unit": "mm"}})

    assert problems and "convert it before sending" in problems[0]
    assert schema.validate({"length": {"value": 2.0, "unit": "m"}}) == []


def test_a_value_outside_the_declared_range_is_rejected_with_the_range_in_the_message():
    schema = InputSchema((Field("length", "m", low=0.1, high=10.0),))

    problems = schema.validate({"length": 20.0})

    assert problems == ["'length' is 20 (m) and the model accepts [0.1, 10] m"]


def test_a_boolean_is_not_a_number():
    schema = InputSchema((Field("length", "m"),))

    assert schema.validate({"length": True}) == ["'length' is True and the model takes a number"]


def test_an_integer_field_refuses_a_fraction():
    schema = InputSchema((Field("n_layers", kind=int, low=1, high=12),))

    assert schema.validate({"n_layers": 3}) == []
    assert "takes an integer" in schema.validate({"n_layers": 3.5})[0]


def test_the_vector_is_the_fields_in_declaration_order():
    schema = InputSchema((Field("angle", "deg"), Field("length", "m")))

    assert schema.vector({"length": 2.0, "angle": 30.0}).tolist() == [30.0, 2.0]


def test_a_schema_cannot_declare_the_same_field_twice():
    with pytest.raises(ValueError, match="declares"):
        InputSchema((Field("length", "m"), Field("length", "mm")))


def test_the_boundary_refuses_a_schema_that_does_not_match_the_envelope():
    """The columns have to line up with the envelope, or the model reads the wrong one in the right place."""
    predictor = GuardedPredictor(LinearHead(), _envelope())

    with pytest.raises(ValueError, match="names"):
        ServingBoundary(predictor, InputSchema((Field("diameter", "m"),)))
    with pytest.raises(ValueError, match="field"):
        ServingBoundary(predictor, InputSchema((Field("length", "m"), Field("angle", "deg"))))


# ── the four outcomes ───────────────────────────────────────────────────────────────────────────────────
def test_an_in_domain_request_is_answered_with_its_interval():
    answer = _boundary().predict({"length": 2.0})

    assert isinstance(answer, Answer)
    assert answer.outcome == "answered" and answer.ok
    assert answer.source == "model"
    assert answer.value == pytest.approx(4.0)
    assert answer.std == pytest.approx(0.11)                 # 0.05 * 2 + 0.01
    assert answer.lower < answer.value < answer.upper
    assert answer.unit == "N"


def test_a_request_the_schema_refuses_never_reaches_the_model():
    answer = _boundary().predict({"length": 20.0})

    assert answer.outcome == "rejected"
    assert not answer.ok
    assert answer.value is None
    assert answer.problems and "the model accepts" in answer.problems[0]


def test_out_of_the_envelope_without_a_solver_is_an_abstention_not_an_extrapolation():
    answer = _boundary().predict({"length": 0.5})            # inside the schema, outside the fitted envelope

    assert answer.outcome == "abstained"
    assert answer.value is None
    assert "outside the applicability envelope" in answer.reason
    assert answer.status == "outside"
    assert answer.distance is not None


def test_out_of_the_envelope_with_a_solver_falls_back_and_says_so(tmp_path):
    trail = tmp_path / "fallbacks.jsonl"
    answer = _boundary(solver=_solver, audit_path=str(trail)).predict({"length": 0.5})

    assert answer.outcome == "fallback"
    assert answer.ok
    assert answer.source == "solver"
    assert answer.value == pytest.approx(1.0)                # the solver's 2 x, not the model's


def test_a_fallback_leaves_an_audit_line_naming_the_case_and_the_action(tmp_path):
    trail = tmp_path / "fallbacks.jsonl"
    _boundary(solver=_solver, audit_path=str(trail)).predict({"length": 0.5})

    record = json.loads(trail.read_text().strip().splitlines()[-1])

    assert record["event"] == "fallback"
    assert record["action"] == "solver"
    assert record["solver"] == "_solver"
    assert record["rows"] == [0]


def test_a_refusal_also_leaves_a_trail(tmp_path):
    trail = tmp_path / "fallbacks.jsonl"
    _boundary(audit_path=str(trail)).predict({"length": 0.5})

    record = json.loads(trail.read_text().strip().splitlines()[-1])

    assert record["event"] == "refused"
    assert record["action"] == "refuse"


def test_a_batch_answers_each_request_on_its_own_terms():
    answers = _boundary(solver=_solver).predict_many([
        {"length": 2.0},            # answered by the model
        {"length": 0.5},            # the solver answers
        {"length": 20.0},           # the schema refuses
        {"diameter": 1.0},          # the schema refuses, for a different reason
    ])

    assert [a.outcome for a in answers] == ["answered", "fallback", "rejected", "rejected"]
    assert answers[0].value == pytest.approx(4.0)
    assert answers[1].value == pytest.approx(1.0)
    assert all(a.value is None for a in answers[2:])


def test_an_abstention_cannot_carry_a_number():
    with pytest.raises(ValueError, match="carries no number"):
        Answer(outcome="abstained", value=1.0)


def test_the_contract_of_the_boundary_is_describable_without_the_model():
    described = _boundary().describe()

    assert described["name"] == "bar-pull"
    assert [f["name"] for f in described["input"]["fields"]] == ["length"]
    assert described["input"]["fields"][0]["unit"] == "m"
    assert described["has_solver"] is False
    assert described["outcomes"] == ["answered", "fallback", "abstained", "rejected"]


def test_the_answer_describes_itself_in_one_line():
    assert _boundary().predict({"length": 2.0}).describe().startswith("answered by model: 4")
    assert _boundary().predict({"length": 0.5}).describe().startswith("abstained:")


# ── the namespace ───────────────────────────────────────────────────────────────────────────────────────
def test_the_boundary_is_reachable_from_the_deploy_namespace():
    import pinneapple as pp

    assert pp.deploy.ServingBoundary is ServingBoundary
    assert pp.deploy.Field is Field
    assert set(pp.deploy.OUTCOMES) == {"answered", "fallback", "abstained", "rejected"}
    assert pp.deploy.export_onnx is not None and pp.deploy.export_torchscript is not None
