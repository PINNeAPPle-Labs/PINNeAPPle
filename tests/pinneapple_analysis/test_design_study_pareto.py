"""The Pareto set the design loop returns: every member of it was run by the solver (#162).

The acceptance of #162 is one sentence -- "the loop returns a Pareto set where each candidate is validated by the
solver" -- and the way to fail it quietly is to merge the surrogate's own front into the answer and call the result a
Pareto front. A predicted design is a hypothesis; a measured one is a candidate. These tests pin the separation, the
labels that keep it readable, and the fact that nothing is thrown away: the surrogate's members are still reported,
just not as candidates.
"""
from __future__ import annotations

import pytest

from pinneapple_analysis.design_study import templates

RUNNABLE = ("wing_vlm", "heatsink", "polar_surrogate", "beam_fdm", "slab_pinn")


@pytest.fixture(scope="module")
def runs():
    """Every runnable template, run once: the separation has to hold on all of them, not on the easiest one."""
    return {name: templates.run_template(name) for name in RUNNABLE}


@pytest.mark.parametrize("name", RUNNABLE)
def test_every_returned_pareto_member_was_evaluated_by_the_solver(name, runs):
    run = runs[name]
    assert run.pareto, f"{name} returned no candidate at all"
    for member in run.pareto:
        assert member["source"] == "solver", f"{name}: {member['params']} was never run by the solver"
        assert member.get("predicted") is None, f"{name}: a predicted design is sitting in the Pareto set"


@pytest.mark.parametrize("name", RUNNABLE)
def test_the_surrogate_front_is_reported_apart_and_labelled(name, runs):
    run = runs[name]
    for member in run.pareto_predicted:
        assert member["source"] == "surrogate"
        assert member["predicted"] is True and member["verified"] is False
    assert not set(map(id, run.pareto)) & set(map(id, run.pareto_predicted))


@pytest.mark.parametrize("name", RUNNABLE)
def test_the_summary_counts_the_validated_and_the_predicted_separately(name, runs):
    summary = runs[name].summary()
    assert summary["n_pareto_validated"] == len(runs[name].pareto)
    assert summary["n_pareto_predicted"] == len(runs[name].pareto_predicted)
    assert summary["n_pareto_validated"] + summary["n_pareto_predicted"] >= 1


@pytest.mark.parametrize("name", RUNNABLE)
def test_the_markdown_says_which_members_were_run_and_which_were_not(name, runs):
    text = runs[name].to_markdown()
    assert "Pareto front" in text
    if runs[name].pareto_predicted:
        assert "**not** validated" in text
        assert "no solver run has evaluated them" in text


def test_re_verification_is_a_statement_about_the_surrogate_not_about_the_candidate(runs):
    """``verified`` keeps meaning "a verification round re-ran it"; ``source`` is what says it is a candidate.

    Conflating the two is what produced the original defect: a DOE row that happened to land on the front was printed
    as "predicted" although the solver had evaluated it.
    """
    for name, run in runs.items():
        for member in run.pareto:
            assert member["re_verified"] == member["verified"], name
        assert sum(1 for m in run.pareto if m["verified"]) <= run.spec.budget.n_verify, name


def test_a_study_with_no_surrogate_front_returns_only_measured_candidates():
    """A ``feasibility`` or ``sensitivity`` study has no surrogate to predict with, so nothing can be predicted."""
    run = templates.run_template("heatsink")
    assert run.spec.kind in ("optimize", "feasibility", "sensitivity")
    assert all(m["source"] == "solver" for m in run.pareto)


def test_the_run_dictionary_carries_both_lists():
    run = templates.run_template("beam_fdm")
    payload = run.to_dict()
    assert "pareto" in payload and "pareto_predicted" in payload
    assert all(m["source"] == "solver" for m in payload["pareto"])


def test_the_separation_does_not_empty_the_front():
    """The defect must not be fixed by throwing the candidates away: these studies exist because they have some."""
    for name in RUNNABLE:
        run = templates.run_template(name)
        assert run.pareto, f"{name} came back with no candidate and is not allowed to"
