"""A design space in one object: what was sampled, what the answer is sensitive to, the front, and what is feasible.

The Pareto front is the part a person acts on, so the tests here do not stop at "the study returned a front": they
re-run a member of it on the reference evaluator and check the study's own recorded numbers against what the
evaluator says now, and they check that the sensitivity is read off the surrogate rather than assumed.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from pinneapple_analysis.design_study import run_study
from pinneapple_analysis.design_study.examples import wing_study, wing_vlm
from pinneapple_analysis.design_study.spec import Limit
from pinneapple_analysis.design_study.study import _classify


@pytest.fixture(scope="module")
def run():
    return run_study(wing_study(), wing_vlm)


# ---------------------------------------------------------------------------------------------- one object
def test_one_study_carries_the_doe_the_sensitivity_the_front_and_the_feasibility(run):
    assert {r["tag"] for r in run.rows} >= {"baseline", "doe"}, "the DOE did not run"
    assert run.sensitivity and run.sensitivity["outputs"], "no sensitivity was computed"
    assert run.pareto, "no Pareto front"
    assert all("feasible" in member for member in run.pareto), "a front member has no feasibility label"


def test_the_sensitivity_is_attributed_to_the_surrogate_and_not_to_the_physics(run):
    """An index computed on a fitted model is a statement about that model; the record has to say so."""
    assert run.sensitivity["source"] == "surrogate"
    assert run.sensitivity["n_base"] > 0 and run.sensitivity["n_evals"] > 0
    assert set(run.sensitivity["outputs"]) == set(run.spec.evaluator.output_names)


def test_every_output_of_the_study_has_sensitivity_indices_over_every_variable(run):
    names = [v.name for v in run.spec.base.variables]
    for output, data in run.sensitivity["outputs"].items():
        assert len(data["S1"]) == len(names), output
        assert len(data["ST"]) == len(names), output
        assert all(np.isfinite(data["S1"])), output
        assert set(data["ranking"]) == set(names), output


def test_the_indices_sum_to_about_one_for_an_additive_answer(run):
    """First-order indices add up to at most one; a sum far above it means the estimate is not trustworthy, and a
    sum far below it means the interactions are doing the work. Both are readings, so the bound is what is asserted."""
    for output, data in run.sensitivity["outputs"].items():
        total = float(np.sum(data["S1"]))
        assert -0.05 <= total <= 1.05, f"{output}: first-order indices sum to {total:.3f}"


def test_the_sensitivity_travels_into_the_record(run):
    assert run.to_dict()["sensitivity"]["source"] == "surrogate"
    assert run.summary()["sensitivity_source"] == "surrogate"


def test_a_constant_answer_has_no_index_rather_than_a_zero_one():
    """Variance is what the index divides by. With none, the honest answer is undefined -- reporting 0.0 would say
    "this variable does not matter" when what happened is that nothing could be attributed at all."""
    from pinneapple_analysis.design_study.study import _sensitivity

    class Flat:
        def predict(self, X):
            X = np.atleast_2d(np.asarray(X, float))
            return {"y": (np.full(X.shape[0], 2.0), np.zeros(X.shape[0]))}

    result = _sensitivity(Flat(), None, ["a", "b"], ["y"], seed=0, n=64)
    assert all(np.isnan(v) for v in result["outputs"]["y"]["ST"]), result["outputs"]["y"]


def test_a_variable_the_answer_ignores_gets_a_index_near_zero():
    """The other side of the same coin, on a model that has variance but only in one variable."""
    from pinneapple_analysis.design_study.study import _sensitivity

    class OnlyA:
        def predict(self, X):
            X = np.atleast_2d(np.asarray(X, float))
            return {"y": (X[:, 0] + 0.5, np.zeros(X.shape[0]))}

    result = _sensitivity(OnlyA(), None, ["a", "b"], ["y"], seed=0, n=64)
    assert result["outputs"]["y"]["S1"][0] > 0.5
    assert abs(result["outputs"]["y"]["S1"][1]) < 0.05


# ---------------------------------------------------------------------------------------------- feasibility
def test_every_front_member_says_whether_it_is_feasible_and_what_it_violated(run):
    for member in run.pareto:
        assert isinstance(member["feasible"], bool)
        assert member["checked"] is True, "the wing study declares two limits, so every member was checked"
        assert member["violated"] == [] if member["feasible"] else member["violated"]


def test_a_member_that_breaks_a_limit_is_labelled_and_rejected():
    """The branch the wing study's own front does not reach, exercised directly on the classifier."""
    class Limitish:
        name, lower, upper, unit, label = "cl", 0.55, None, "-", "lift coefficient"

        def describe(self) -> str:
            return ">= 0.55"

    front = [{"params": {"taper_ratio": 0.3}, "outputs": {"cl": 0.9}},
             {"params": {"taper_ratio": 0.6}, "outputs": {"cl": 0.4}}]
    rejected: list[dict] = []
    _classify(wing_study(), front, rejected, [Limitish()])
    assert front[0]["feasible"] is True and front[0]["violated"] == []
    assert front[1]["feasible"] is False
    assert "below" in front[1]["violated"][0]
    assert rejected and rejected[0]["source"] == "constraint"


def test_a_study_with_no_limits_says_the_members_were_not_checked():
    """"Nothing was asked" and "everything passed" must not read alike."""
    front = [{"params": {"a": 1.0}, "outputs": {"cl": 0.9}}]
    _classify(wing_study(), front, [], [])
    assert front[0]["feasible"] is True and front[0]["checked"] is False


def test_a_relative_limit_is_compared_against_the_baseline_it_was_resolved_with():
    """A 5 % mass limit read as an absolute 1.05 kg would pass every design on a wing that weighs 300 kg."""
    limit = Limit(output="mass_kg", upper_frac_of_baseline=1.05, label="mass")
    resolved = limit.resolved({"mass_kg": 300.0})
    front = [{"params": {}, "outputs": {"mass_kg": 300.0}}, {"params": {}, "outputs": {"mass_kg": 330.0}}]
    _classify(wing_study(), front, [], [resolved])
    assert front[0]["feasible"] is True
    assert front[1]["feasible"] is False


def test_the_count_of_feasible_members_is_in_the_summary(run):
    summary = run.summary()
    assert summary["n_pareto_feasible"] + summary["n_pareto_infeasible"] == len(run.pareto)


# ---------------------------------------------------------------------------------------------- the front is real
def test_the_front_is_verified_against_the_simulator_on_a_sample_of_its_members(run):
    """A front the surrogate proposed and nobody re-ran is a suggestion; the sample is what makes it an answer."""
    verified = [m for m in run.pareto if m["re_verified"]]
    assert verified, "no member of the front was re-run by the reference evaluator"
    assert len([r for r in run.rows if r["tag"] == "verification"]) == len(verified)
    for member in run.pareto:
        assert member["source"] == "solver", "a front member was never evaluated by the solver"


def test_a_re_verified_member_reproduces_its_recorded_outputs_on_the_evaluator(run):
    """Not the study's word for it: call the evaluator now and compare with what the study recorded."""
    member = next(m for m in run.pareto if m["re_verified"])
    again = wing_vlm(run.spec.evaluator.tool_params(member["params"]))
    for output, recorded in member["outputs"].items():
        assert float(again[output]) == pytest.approx(float(recorded), rel=1e-9), output


def test_the_verification_rows_carry_the_prediction_that_was_made_before_the_run(run):
    """The prediction is recorded before the evaluation, or "the surrogate was right" is a claim made after the fact."""
    rows = [r for r in run.rows if r["tag"] == "verification"]
    assert rows
    for row in rows:
        assert row["predicted"], f"{row['params']} was verified with no recorded prediction"


def test_reducing_the_verification_budget_reduces_the_sample():
    """The sample is what the budget bought, and a study that spent less on it says so."""
    spec = wing_study()
    tight = dataclasses.replace(spec, budget=dataclasses.replace(spec.budget, n_verify=1))
    smaller = run_study(tight, wing_vlm)
    assert sum(1 for m in smaller.pareto if m["re_verified"]) <= 1
