"""Has the model lost something, and has the replacement earned its place.

Every number here is computed by hand in the docstring of the matrix it comes from, so the metric is checked against
arithmetic and not against itself. The promotion policy is checked against the failures it exists to stop: an
approval moved quietly onto a different artifact, and a replacement nobody measured.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_core.model_card import ModelCard
from pinneapple_core.model_lifecycle import (
    MEASURES,
    LifecycleError,
    ReplacementRefused,
    Version,
    continual,
    forgot,
    replacement,
    require_replacement,
)

#: R[i][j] is the score on task j after training through task i. task 0: 0.9 -> 0.8 -> 0.6; task 1: 0.7 -> 0.75;
#: task 2: 0.5. Everything below is arithmetic on these nine numbers.
MATRIX = np.array([[0.9, np.nan, np.nan],
                   [0.8, 0.7, np.nan],
                   [0.6, 0.75, 0.5]])


def version(name, *, decision="APPROVED", at="2026-01-01T00:00:00+00:00", tasks=("cl", "cd"), **metrics) -> Version:
    """A version whose metrics are all errors (lower is better), which is what the tests below compare."""
    card = ModelCard(validation={"decision": decision, "at": at, "tasks": list(tasks)} if decision else {})
    return Version(name=name, card=card, created=at, metrics=dict(metrics),
                   senses={name: "min" for name in metrics})


# ---------------------------------------------------------------------------------------------- what it forgot
def test_the_three_measures_are_the_arithmetic_of_the_matrix():
    report = continual(MATRIX)
    assert report["accuracy"] == pytest.approx((0.6 + 0.75 + 0.5) / 3)
    # task 0: best was 0.9, final 0.6 -> 0.3 ; task 1: 0.7 -> 0.75 -> -0.05 ; mean 0.125
    assert report["forgetting"] == pytest.approx(0.125)
    # backward transfer: 0.6 - 0.9 = -0.3 ; 0.75 - 0.7 = +0.05 ; mean -0.125
    assert report["backward_transfer"] == pytest.approx(-0.125)


def test_the_report_names_the_measures_and_the_rule_it_used():
    report = continual(MATRIX)
    assert tuple(report["measures"]) == MEASURES
    assert "nan means not evaluated" in report["rule"]
    assert report["n_tasks"] == 3 and report["n_evaluated"] == 6


def test_a_task_nobody_evaluated_is_not_counted_as_forgotten():
    """A blank cell is not a zero: treating it as one would report a catastrophic loss that never happened."""
    blank = np.array([[0.9, np.nan], [np.nan, 0.8]])
    report = continual(blank)
    assert report["forgetting"] == 0.0
    assert report["backward_transfer"] == 0.0
    assert report["per_task"] == [None, 0.8]


def test_a_model_that_lost_nothing_reports_zero_forgetting():
    stable = np.array([[0.9, np.nan], [0.9, 0.8]])
    assert continual(stable)["forgetting"] == pytest.approx(0.0)


def test_a_model_that_gained_on_the_old_task_reports_negative_forgetting():
    """Forgetting is a signed loss; a negative one means the later training helped, and hiding that would lose it."""
    helped = np.array([[0.7, np.nan], [0.9, 0.8]])
    assert continual(helped)["forgetting"] == pytest.approx(-0.2)
    assert continual(helped)["backward_transfer"] == pytest.approx(0.2)


def test_the_tasks_that_lost_are_named_worst_first():
    assert forgot(MATRIX) == [0]
    two_lost = np.array([[0.9, 0.9, np.nan], [0.85, 0.88, np.nan], [0.5, 0.6, 0.6]])
    assert forgot(two_lost) == [0, 1]


def test_a_tolerance_decides_what_counts_as_a_loss():
    """A one-point wobble on a 0.9 task is not forgetting, and the caller says where the line is."""
    assert forgot(MATRIX, tolerance=0.31) == []
    assert forgot(MATRIX, tolerance=0.2) == [0]


def test_a_matrix_that_is_not_square_is_refused_with_the_reason():
    """The diagonal is what the model scored when it had just learned a task; without it the measures mean nothing."""
    with pytest.raises(LifecycleError, match="must be square"):
        continual(np.zeros((3, 2)))


def test_a_matrix_too_small_to_say_anything_is_refused():
    with pytest.raises(LifecycleError, match="at least two"):
        continual(np.zeros((1, 1)))


# ---------------------------------------------------------------------------------------------- replacing it
def test_a_candidate_with_evidence_newer_than_the_approval_may_replace_it():
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.1)
    candidate = version("v2", at="2026-02-01T00:00:00+00:00", rmse=0.08)
    assert replacement(approved, candidate) == []
    assert require_replacement(approved, candidate) is candidate


def test_a_candidate_with_no_evidence_at_all_is_refused():
    """An approval is an approval of an artifact, not of a name."""
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.1)
    bare = Version(name="v2", card=ModelCard(), created="2026-02-01T00:00:00+00:00", metrics={"rmse": 0.05},
                   senses={"rmse": "min"})
    reasons = replacement(approved, bare)
    assert any("no validation evidence" in r for r in reasons)
    with pytest.raises(ReplacementRefused, match="no validation evidence"):
        require_replacement(approved, bare)


def test_the_same_approval_cannot_be_moved_onto_a_different_artifact():
    """The failure this policy exists to stop: swap the weights, keep the approval's date, and it reads as validated."""
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.1)
    reused = version("v2", at="2026-01-01T00:00:00+00:00", rmse=0.1)
    reasons = replacement(approved, reused)
    assert any("not newer" in r for r in reasons)


def test_a_candidate_whose_evidence_has_no_date_is_refused():
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.1)
    undated = Version(name="v2", card=ModelCard(validation={"decision": "APPROVED"}),
                      created="2026-02-01T00:00:00+00:00", metrics={"rmse": 0.1}, senses={"rmse": "min"})
    assert any("no date" in r for r in replacement(approved, undated))


def test_a_candidate_that_was_evaluated_and_failed_is_refused():
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.1)
    failed = version("v2", decision="REJECT", at="2026-02-01T00:00:00+00:00", rmse=0.05)
    assert any("did not pass" in r for r in replacement(approved, failed))


def test_a_candidate_not_measured_on_every_trusted_task_is_refused():
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.1)
    partial = version("v2", at="2026-02-01T00:00:00+00:00", tasks=("cl",), rmse=0.05)
    reasons = replacement(approved, partial, tasks=("cl", "cd"))
    assert any("not measured on cd" in r for r in reasons)


def test_a_metric_that_got_worse_is_refused_unless_the_caller_allows_that_much():
    """``rmse`` is an error, so getting worse is getting bigger -- the direction is declared, not assumed."""
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.10)
    worse = version("v2", at="2026-02-01T00:00:00+00:00", rmse=0.12)
    assert any("rose from 0.1 to 0.12" in r for r in replacement(approved, worse))
    assert replacement(approved, worse, allow_metric_regression={"rmse": 0.05}) == []


def test_a_candidate_that_does_not_report_a_trusted_metric_is_refused():
    """Not reporting RMSE is not the same as having a good one."""
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.10)
    silent = version("v2", at="2026-02-01T00:00:00+00:00")
    assert any("reports no rmse" in r for r in replacement(approved, silent))


def test_there_has_to_be_an_approval_to_replace():
    draft = Version(name="v0", card=ModelCard(validation={"decision": "REVIEW"}), metrics={"rmse": 0.1},
                    senses={"rmse": "min"})
    assert any("no approval to replace" in r for r in replacement(draft, version("v1")))


def test_the_refusal_carries_every_reason_and_not_the_first_one():
    """A caller fixing one reason at a time should not have to run the check five times to find them all."""
    approved = version("v1", at="2026-01-01T00:00:00+00:00", rmse=0.10, r2=0.9)
    bad = Version(name="v2", card=ModelCard(), created="2026-02-01T00:00:00+00:00", metrics={"rmse": 0.5},
                  senses={"rmse": "min"})
    reasons = replacement(approved, bad, tasks=("cl", "cd"))
    assert len(reasons) >= 3
    with pytest.raises(ReplacementRefused) as excinfo:
        require_replacement(approved, bad, tasks=("cl", "cd"))
    assert len(excinfo.value.reasons) == len(reasons)


def test_a_metric_with_no_declared_direction_is_refused_rather_than_assumed():
    """"0.08 is better than 0.10" is true for an RMSE and false for an R²: the direction has to be declared."""
    approved = Version(name="v1", card=ModelCard(validation={"decision": "APPROVED", "at": "2026-01-01T00:00:00"}),
                       metrics={"rmse": 0.10})
    candidate = Version(name="v2", card=ModelCard(validation={"decision": "APPROVED",
                                                              "at": "2026-02-01T00:00:00"}),
                        metrics={"rmse": 0.08})
    reasons = replacement(approved, candidate)
    assert any("no declared direction" in r for r in reasons)
    assert any("'min'" in r for r in reasons)


def test_an_accuracy_that_rose_is_an_improvement_and_an_error_that_rose_is_not():
    approved = Version(name="v1", card=ModelCard(validation={"decision": "APPROVED", "at": "2026-01-01T00:00:00"}),
                       metrics={"r2": 0.90, "rmse": 0.10}, senses={"r2": "max", "rmse": "min"})
    better = Version(name="v2", card=ModelCard(validation={"decision": "APPROVED", "at": "2026-02-01T00:00:00"}),
                     metrics={"r2": 0.93, "rmse": 0.08})
    assert replacement(approved, better) == []
    worse = Version(name="v3", card=ModelCard(validation={"decision": "APPROVED", "at": "2026-02-01T00:00:00"}),
                    metrics={"r2": 0.93, "rmse": 0.12})
    assert any("rose from 0.1 to 0.12" in r for r in replacement(approved, worse))
