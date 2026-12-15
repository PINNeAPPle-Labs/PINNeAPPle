"""VeriPhysics on a model that came from somewhere else: what it can decide, and what it says it cannot.

The subject is a ``torch.nn.Module`` written here -- never built by PINNeAPPle, with no dataset, no experiment
record and no wrapper behind it -- plus the schema that says what it reads and writes. The two rules under test are
the ones the module exists for: a check that did not run is ``NOT RUN`` with its reason and never a pass, and a
model that cannot be given a batch is refused by a sentence that names what is missing rather than by a traceback.
"""
from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest
import torch

from pinneapple_veriphysics import external_model
from pinneapple_veriphysics.check_record import CheckReport
from pinneapple_veriphysics.external_model import (
    Field,
    ModelSchema,
    RefusedModel,
    adapt,
    verify_external_model,
)
from pinneapple_veriphysics.findings import FAIL, NOT_RUN, PASS
from pinneapple_veriphysics.model_adapter import PhysicsModel, check_model


class Turbine(torch.nn.Module):
    """A small regressor as it arrives from elsewhere: two inlets, one outlet, nothing declared about it."""

    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


#: What the caller can say about that model: names, units, and the range the inputs are meant to cover.
SCHEMA = ModelSchema(
    inputs=(Field("u", unit="m/s", bounds=(0.5, 2.0)), Field("v", unit="m/s", bounds=(-1.0, 1.0))),
    outputs=(Field("q", unit="m^2/s"),),
)


def _rows(report: CheckReport) -> dict[str, Any]:
    return {r.name: r for r in report.results}


def _turbine(seed: int = 0) -> Turbine:
    torch.manual_seed(seed)
    return Turbine()


# ── the good model: what is decidable passes, what is not is NOT RUN ───────────────────────────────────────
def test_a_foreign_model_gets_its_decidable_checks_and_not_run_for_the_rest():
    report = verify_external_model(_turbine(), SCHEMA)
    rows = _rows(report)

    for name in ("output shape", "finite outputs", "deterministic in evaluation mode",
                 "output dtype and device", "sensitivity to every declared input", "units declared"):
        assert rows[name].status == PASS, rows[name].render()

    # the four that need something this model did not bring, and said so instead of passing
    for name in ("analytic gradient against finite differences", "stateful protocol", "physics residuum", "bounds"):
        assert rows[name].status == NOT_RUN, rows[name].render()

    assert isinstance(report, CheckReport)
    assert report.status == PASS
    assert report.coverage < 1.0 and report.coverage == pytest.approx(6 / 10)


def test_every_not_run_row_names_what_would_decide_it():
    rows = _rows(verify_external_model(_turbine(), SCHEMA))
    assert "residuum=" in rows["physics residuum"].message
    assert "bounds=" in rows["bounds"].message
    assert rows["analytic gradient against finite differences"].message
    assert rows["stateful protocol"].message
    # and the report says the rule out loud, once
    assert any("missing evidence" in note for note in verify_external_model(_turbine(), SCHEMA).notes)


def test_the_report_states_where_the_probes_came_from():
    synthesised = verify_external_model(_turbine(), SCHEMA)
    assert any("synthesised" in note for note in synthesised.notes)
    assert any("`stages.model_validation`" in note for note in synthesised.notes)

    supplied = verify_external_model(_turbine(), SCHEMA, batch=np.array([[1.0, 0.0], [2.0, 1.0], [0.5, -1.0]]))
    assert any("caller's batch of 3 row(s)" in note for note in supplied.notes)
    assert _rows(supplied)["output shape"].status == PASS


def test_a_module_left_in_training_mode_is_switched_to_eval_and_says_so():
    module = _turbine().train()
    report = verify_external_model(module, SCHEMA)
    assert module.training is False
    assert any("eval()" in note for note in report.notes)


def test_a_plain_callable_is_adapted_into_the_model_the_rest_of_the_package_takes():
    schema = ModelSchema(inputs=(Field("a"), Field("b")), outputs=(Field("y"),))
    model = adapt(lambda x: np.column_stack([x[:, 0] * x[:, 1]]), schema)
    assert isinstance(model, PhysicsModel)
    assert model.contract.input_names == ("a", "b") and model.contract.output_names == ("y",)
    # it exposes predictions and claims no derivative: the audit says NOT RUN rather than inventing one
    assert model.contract.gradient_source == "none"
    assert check_model(model, [[1.0, 2.0], [0.5, -1.0]]).status == PASS


def test_a_declared_per_sample_shape_is_sent_in_that_shape():
    class Gram(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:            # (n, 2, 3) -> (n, 3, 3)
            return torch.matmul(x.transpose(1, 2), x)

    schema = ModelSchema(inputs=(Field("F", shape=(2, 3), unit="Pa"),),
                         outputs=(Field("C", shape=(3, 3), unit="Pa^2"),))
    report = verify_external_model(Gram(), schema)
    assert _rows(report)["output shape"].status == PASS
    assert _rows(report)["units declared"].status == PASS


# ── three ways a model is wrong, each failed with a reason ────────────────────────────────────────────────
def test_a_dead_input_is_a_failure_that_names_the_input():
    class Dead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([[1.0, 0.0]]))   # v reaches nothing

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.weight.T

    report = verify_external_model(Dead(), SCHEMA)
    row = _rows(report)["sensitivity to every declared input"]
    assert row.status == FAIL and "does not depend on v" in row.message
    assert row.value == 0.0 and report.status == FAIL


def test_an_output_that_breaks_the_declared_contract_fails():
    report = verify_external_model(torch.nn.Linear(2, 3), SCHEMA)       # the schema declares one output
    row = _rows(report)["output shape"]
    assert row.status == FAIL and "3 output" in row.message
    assert report.status == FAIL


def test_a_non_finite_output_fails_and_says_nothing_about_sensitivity():
    class Diverges(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.log(x[:, :1] - 1e9)

    report = verify_external_model(Diverges(), SCHEMA)
    rows = _rows(report)
    assert rows["finite outputs"].status == FAIL
    assert "not finite" in rows["finite outputs"].message
    assert rows["sensitivity to every declared input"].status == NOT_RUN
    assert report.status == FAIL


# ── refused, not failed, when the input side is what is missing ───────────────────────────────────────────
def test_a_model_that_cannot_be_called_is_refused_with_a_sentence():
    with pytest.raises(RefusedModel, match="is not callable"):
        verify_external_model(object(), SCHEMA)


def test_a_model_that_rejects_the_synthesised_probe_is_refused_and_told_what_to_supply():
    class NeedsFive(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.shape[1] != 5:
                raise ValueError(f"expected 5 features, got {x.shape[1]}")
            return x.sum(dim=1, keepdim=True)

    with pytest.raises(RefusedModel, match="batch="):
        verify_external_model(NeedsFive(), SCHEMA)
    # the same model on the caller's own batch is the caller's evidence, so the raise is the model's failure
    report = verify_external_model(NeedsFive(), SCHEMA, batch=np.zeros((3, 2)))
    assert report.status == FAIL
    assert any("expected 5 features" in r.message for r in report.failed)


def test_a_batch_that_contradicts_the_schema_is_refused():
    with pytest.raises(RefusedModel, match="column"):
        verify_external_model(_turbine(), SCHEMA, batch=np.zeros((4, 5)))


def test_a_schema_with_nothing_to_send_is_refused():
    with pytest.raises(RefusedModel, match="no inputs"):
        verify_external_model(_turbine(), ModelSchema(inputs=(), outputs=(Field("q"),)))
    with pytest.raises(RefusedModel, match="no outputs"):
        verify_external_model(_turbine(), ModelSchema(inputs=(Field("u"),), outputs=()))


def test_the_declaration_refuses_what_it_cannot_use():
    with pytest.raises(ValueError, match="share a name"):
        ModelSchema(inputs=(Field("a"), Field("a")), outputs=(Field("y"),))
    with pytest.raises(ValueError, match="positive integers"):
        Field("a", shape=(0,))
    with pytest.raises(ValueError, match="low < high"):
        Field("y", bounds=(1.0, 0.0))


# ── the two checks that exist only because the caller states the physics ──────────────────────────────────
def test_bounds_are_checked_only_when_the_caller_declares_them():
    schema = ModelSchema(inputs=(Field("a", bounds=(0.0, 1.0)),), outputs=(Field("y", bounds=(0.0, 0.5)),))
    report = verify_external_model(lambda x: x[:, :1] + 1.0, schema)     # y lands in [1, 2]
    row = _rows(report)["bounds: y"]
    assert row.status == FAIL and row.value > 0.0
    assert report.status == FAIL


def test_the_residuum_is_the_callers_and_is_never_invented():
    schema = ModelSchema(inputs=(Field("a"),), outputs=(Field("y"),))
    assert _rows(verify_external_model(lambda x: 2.0 * x, schema))["physics residuum"].status == NOT_RUN

    good = verify_external_model(lambda x: 2.0 * x, schema,
                                 residuum=lambda i, o: o["y"] - 2.0 * i["a"], residuum_tolerance=1e-8)
    assert _rows(good)["physics residuum"].status == PASS

    bad = verify_external_model(lambda x: 2.0 * x, schema,
                                residuum=lambda i, o: o["y"] - 3.0 * i["a"], residuum_tolerance=1e-8)
    assert _rows(bad)["physics residuum"].status == FAIL and bad.status == FAIL

    with pytest.raises(ValueError, match="residuum_tolerance"):
        verify_external_model(lambda x: 2.0 * x, schema, residuum=lambda i, o: o["y"])


# ── the constraint the module is built on ────────────────────────────────────────────────────────────────
def test_the_module_reaches_no_data_layer_and_no_training_pipeline():
    source = inspect.getsource(external_model)
    for banned in ("pinneapple_neural", "pinneapple_data", "pinneapple_pipeline", "pinneapple_train"):
        assert banned not in source, banned
