"""Physical gates for a model with no field and no gradient (#1953).

The point of these gates is the four-state answer. A check that could not be run must not read as a pass, and a check
that does not apply to a tabular model -- the PDE residual -- reads as ``unsupported`` with the reason, not as
``passed``. The tests below pin the four states, the two that are easy to get wrong (a model scored on its own
training rows, and a model predicting outside the envelope it was fitted inside), and the machine-readable evidence a
reviewer cites.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_estimators import TabularEstimator
from pinneapple_veriphysics.tabular_gates import (
    STATUSES,
    TabularGateReport,
    model_training_envelope,
    run_tabular_gates,
)


def _fitted(n=160, seed=1):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(0.5, 3.0, n), rng.uniform(10.0, 40.0, n)])
    y = np.column_stack([2.0 * X[:, 0] + 0.01 * X[:, 1], 300.0 + 5.0 * X[:, 1]])
    model = TabularEstimator("hist", seed=1, feature_names=("v", "T"), target_names=("force", "temp"),
                             target_units={"force": "N", "temp": "temperature"}).fit(X[:120], y[:120])
    return model, X, y


def test_the_four_states_are_the_only_answers_and_only_one_of_them_is_a_pass():
    model, X, y = _fitted()
    report = run_tabular_gates(model, X_test=X[120:], y_test=y[120:],
                               envelope=model_training_envelope(X[:120], ("v", "T")))
    assert {r.status for r in report.results} <= set(STATUSES)
    assert report.ok is False                          # conservation and the residual are still undecided
    assert "pde_residual" in report.undecided


def test_a_held_out_score_without_held_out_rows_is_inconclusive_not_a_pass():
    model, X, y = _fitted()
    report = run_tabular_gates(model, gates=("held_out_error",))
    gate = report.get("held_out_error")
    assert gate.status == "inconclusive"
    assert "training rows" in gate.detail


def test_a_model_within_its_envelope_passes_the_domain_gate():
    model, X, y = _fitted()
    inside = np.column_stack([np.linspace(0.6, 2.9, 20), np.linspace(11.0, 39.0, 20)])
    report = run_tabular_gates(model, X_test=inside, envelope=model_training_envelope(X[:120], ("v", "T")))
    assert report.get("domain_of_validity").status == "passed"


def test_rows_outside_the_training_envelope_fail_the_domain_gate_with_a_fraction():
    model, X, y = _fitted()
    far = np.column_stack([np.full(10, 50.0), np.full(10, 500.0)])
    report = run_tabular_gates(model, X_test=far, envelope=model_training_envelope(X[:120], ("v", "T")))
    domain = report.get("domain_of_validity")
    assert domain.status == "failed" and domain.value == pytest.approx(1.0)


def test_a_model_that_predicts_an_impossible_temperature_fails_the_bounds_gate():
    """A hard physical limit is not a tolerance: one value below 0 K is not a model that is nearly right."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0.0, 1.0, size=(60, 1))
    y = 40.0 * X - 60.0                               # a table that is deliberately below absolute zero
    model = TabularEstimator("hist", seed=1, target_names=("temperature",),
                             target_units={"temperature": "temperature"}).fit(X, y)
    report = run_tabular_gates(model, X_test=X[:5], envelope=model_training_envelope(X),
                               gates=("physical_bounds",))
    gate = report.get("physical_bounds")
    assert gate.status == "failed" and "below the physical minimum" in gate.detail


def test_bounds_are_inconclusive_when_no_target_names_a_known_quantity():
    model = TabularEstimator("hist", seed=1, target_names=("blorp",), target_units={}).fit(
        np.linspace(0, 1, 40).reshape(-1, 1), np.linspace(1, 2, 40))
    report = run_tabular_gates(model, X_test=np.zeros((5, 1)), target_units={}, gates=("physical_bounds",))
    gate = report.get("physical_bounds")
    assert gate.status == "inconclusive" and "no target names a quantity" in gate.detail


def test_conservation_needs_an_observable_and_is_unsupported_without_one():
    model, X, y = _fitted()
    assert run_tabular_gates(model, gates=("conservation",)).get("conservation").status == "unsupported"


def test_a_supplied_conserved_observable_measures_the_imbalance():
    model, X, y = _fitted()
    balanced = run_tabular_gates(model, X_test=X[:5], conservation=lambda p: np.zeros(len(p)),
                                 gates=("conservation",))
    assert balanced.get("conservation").status == "passed"
    leaking = run_tabular_gates(model, X_test=X[:5], conservation=lambda p: np.full(len(p), 0.05),
                                gates=("conservation",))
    assert leaking.get("conservation").status == "failed"


def test_the_pde_residual_is_unsupported_and_says_where_the_field_gates_are():
    model, X, y = _fitted()
    gate = run_tabular_gates(model, gates=("pde_residual",)).get("pde_residual")
    assert gate.status == "unsupported"
    assert "surrogate_gates" in gate.detail


def test_the_evidence_is_machine_readable():
    model, X, y = _fitted()
    payload = run_tabular_gates(model, X_test=X[120:], y_test=y[120:]).to_dict()
    assert {"model", "ok", "failed", "undecided", "gates"} <= set(payload)
    assert all({"check_id", "status", "value", "tolerance", "tool"} <= set(gate) for gate in payload["gates"])


def test_a_gate_that_ran_and_passed_is_the_only_ok():
    passing = TabularGateReport(model="m")
    from pinneapple_veriphysics.tabular_gates import TabularGateResult

    passing.results = [TabularGateResult("held_out_error", "passed", 0.01, 0.05, "")]
    assert passing.ok is True
    passing.results.append(TabularGateResult("pde_residual", "unsupported", None, None, "no field"))
    assert passing.ok is False                          # an undecided gate is not a pass


def test_the_summary_states_the_failed_and_the_undecided_separately():
    model, X, y = _fitted()
    text = run_tabular_gates(model, X_test=X[120:], y_test=y[120:]).summary()
    assert "not decided:" in text and "unsupported" in text


def test_an_unknown_gate_is_refused_by_name():
    model, X, y = _fitted()
    with pytest.raises(ValueError, match="unknown gate"):
        run_tabular_gates(model, gates=("vibes",))
