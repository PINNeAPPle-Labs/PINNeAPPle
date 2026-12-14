"""Choosing where to spend an evaluation, and never spending one on the set you will measure against.

The four acquisitions the program names are selectable by name and each refuses when what it needs is absent rather
than scoring zeros. The loop has a budget and a stopping rule, and the held-out set is not a convention the caller
keeps: it is passed in and the loop cannot evaluate inside it.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_data.adaptive_sampling import (
    ACQUISITIONS,
    REQUIRES,
    Stopping,
    adapt,
)

SPACE = {"a": (0.0, 1.0), "b": (0.0, 1.0)}


def bump(X) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, float))
    return np.sin(3.0 * X[:, 0]) * np.exp(-X[:, 1])


# ---------------------------------------------------------------------------------------------- the inventory
def test_the_four_acquisitions_the_program_names_are_all_there():
    assert set(ACQUISITIONS) == {"uncertainty", "error", "residual", "diversity"}
    assert set(REQUIRES) == set(ACQUISITIONS)


@pytest.mark.parametrize("name", ["uncertainty", "error", "diversity"])
def test_each_acquisition_that_needs_nothing_from_the_caller_spends_the_budget(name):
    design = adapt(bump, SPACE, budget=24, n_initial=8, batch=4, signals=(name,), seed=1)
    assert design.n_evals == 24
    assert design.signals == [name]
    assert len(design.rounds) > 1


def test_the_residual_acquisition_runs_when_the_caller_brings_the_equation():
    design = adapt(bump, SPACE, budget=16, n_initial=6, batch=5, signals=("residual",),
                   residual=lambda X: np.abs(3.0 * np.cos(3.0 * np.atleast_2d(X)[:, 0])), seed=0)
    assert design.n_evals == 16
    assert design.signals == ["residual"]


def test_the_residual_acquisition_refuses_when_it_has_no_residual():
    """Scoring it as zeros would say "nowhere is worth looking" and spend the budget on noise."""
    with pytest.raises(ValueError, match="needs a residual callable"):
        adapt(bump, SPACE, budget=16, n_initial=6, batch=5, signals=("residual",), seed=0)


def test_the_error_acquisition_refuses_before_there_is_anything_to_measure_an_error_on():
    """It measures the surrogate's own error, so a single evaluated point has no error to measure."""
    with pytest.raises(ValueError, match="at least two evaluated points"):
        adapt(bump, SPACE, budget=8, n_initial=1, batch=1, signals=("error",), seed=0)


def test_an_unknown_signal_lists_the_ones_that_exist():
    with pytest.raises(ValueError, match="built-in ones are"):
        adapt(bump, SPACE, budget=8, n_initial=4, batch=2, signals=("vibes",), seed=0)


def test_the_acquisitions_do_not_all_ask_for_the_same_points():
    """If they did, "selectable" would be a word without a difference behind it."""
    picks = {}
    for name in ("uncertainty", "diversity"):
        design = adapt(bump, SPACE, budget=16, n_initial=8, batch=4, signals=(name,), seed=3)
        picks[name] = np.round(design.X[8:], 6)
    assert not np.array_equal(picks["uncertainty"], picks["diversity"])


# ---------------------------------------------------------------------------------------------- the budget and the stop
def test_the_budget_is_spent_exactly_as_declared():
    calls = []

    def counted(X):
        calls.append(np.atleast_2d(X).shape[0])
        return bump(X)

    design = adapt(counted, SPACE, budget=20, n_initial=8, batch=4, signals=("uncertainty",), seed=2)
    assert design.n_evals == 20 == sum(calls) == len(design.y)


def test_the_stopping_rule_ends_the_loop_before_the_budget_does():
    design = adapt(bump, SPACE, budget=64, n_initial=8, batch=4, signals=("uncertainty",), seed=1,
                   stopping=Stopping(patience=1, min_gain=0.5))
    assert design.stop["stop"] is True
    assert design.stop["reason"] == "no_gain"
    assert design.n_evals < 64
    assert design.stop["value"] < design.stop["limit"]


def test_a_stopping_rule_that_never_fires_leaves_the_reason_as_the_budget():
    design = adapt(bump, SPACE, budget=24, n_initial=8, batch=4, signals=("uncertainty",), seed=1,
                   stopping=Stopping(patience=5, min_gain=0.0))
    assert design.n_evals == 24
    assert design.stop["reason"] == "budget" and design.stop["stop"] is False


def test_the_stopping_rule_records_what_it_was_measured_against():
    rule = Stopping(patience=1, min_gain=0.5)
    design = adapt(bump, SPACE, budget=32, n_initial=8, batch=4, signals=("uncertainty",), seed=1, stopping=rule)
    assert design.stopping == rule.to_dict()
    assert "standard deviation" in design.stopping["measure"]


def test_the_rounds_carry_the_uncertainty_they_were_decided_on():
    design = adapt(bump, SPACE, budget=24, n_initial=8, batch=4, signals=("uncertainty",), seed=1)
    assert all("mean_std" in r for r in design.rounds[1:])


# ---------------------------------------------------------------------------------------------- the set stays out
def test_the_held_out_set_is_never_evaluated():
    """The measurement at the end has to be of a model that never saw the set it is measured on."""
    held_out = np.array([[0.5, 0.5], [0.25, 0.75], [0.75, 0.25]])
    seen: list[np.ndarray] = []

    def counted(X):
        X = np.atleast_2d(np.asarray(X, float))
        seen.append(X)
        return bump(X)

    design = adapt(counted, SPACE, budget=32, n_initial=8, batch=4, signals=("uncertainty", "diversity"), seed=4,
                   protect=held_out)
    evaluated = np.vstack(seen)
    for point in held_out:
        assert np.linalg.norm(evaluated - point, axis=1).min() > 1e-6, f"{point} was evaluated"
        assert np.linalg.norm(design.X - point, axis=1).min() > 1e-6, f"{point} reached the training set"


def test_a_pool_too_small_for_the_batch_is_refused_rather_than_silently_shrunk():
    """Protecting points removes candidates; a loop that cannot fill its batch should say so, not run a shorter one."""
    with pytest.raises(ValueError, match="candidate\(s\) left for a batch"):
        adapt(bump, SPACE, budget=16, n_initial=8, batch=6, signals=("uncertainty",), seed=0, n_pool=8)


def test_the_design_records_that_the_budget_bought_what_it_bought():
    design = adapt(bump, SPACE, budget=16, n_initial=8, batch=4, signals=("uncertainty",), seed=0)
    report = design.report()
    assert report["n_evals"] == 16
    assert report["n_initial"] == 8
    assert design.to_dict()["stop"] == design.stop
