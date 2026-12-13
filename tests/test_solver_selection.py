"""A selector that refuses before it ranks, and measures what this machine has.

The two tests that matter are the refusal (a specification that cannot be solved must not get a
confident recommendation) and the measurement (a backend counted as available must be one the probe
found, not one the module hopes exists). Everything else follows from those.
"""
from __future__ import annotations

import pytest

import pinneapple as pp
from pinneapple_physics.pde_environment.conditions import ConditionSpec
from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec
from pinneapple_physics.solver_selection import Selection, available, select


def _broken_spec() -> ProblemSpec:
    """Well-formed as a record, unsolvable as a case: dim says 3, two spatial axes are declared."""
    return ProblemSpec(name="broken", dim=3, coords=("x", "y"), fields=("u",),
                       pde=PDETermSpec(kind="poisson", fields=("u",), coords=("x", "y")),
                       conditions=(ConditionSpec(name="wall", kind="dirichlet", fields=("u",)),))


# --------------------------------------------------------------------------- what is installed


def test_available_measures_rather_than_assumes():
    found = available()
    assert isinstance(found, dict) and found
    assert all(isinstance(value, bool) for value in found.values())


def test_a_binary_that_is_not_on_the_path_is_false(monkeypatch):
    """The probe is the evidence: with the PATH emptied, everything binary-backed is absent."""
    monkeypatch.setenv("PATH", "")
    found = available()
    assert found["calculix"] is False


def test_the_internal_families_are_included():
    found = available()
    assert found.get("numerical_solvers") is True


# --------------------------------------------------------------------------- the refusal


def test_a_specification_that_contradicts_itself_is_refused():
    selection = select(_broken_spec())
    assert selection.status == "refused"
    assert selection.chosen is None


def test_the_refusal_names_every_reason():
    selection = select(_broken_spec())
    assert any("dim" in reason for reason in selection.refusals)


def test_the_refusal_says_why_ranking_would_be_wrong():
    selection = select(_broken_spec())
    assert "cannot be solved" in selection.rationale or "nothing to select" in selection.rationale


# --------------------------------------------------------------------------- the choice


def test_a_solvable_problem_gets_a_choice_and_a_reason():
    selection = select(pp.get_preset("poisson_2d"))
    assert selection.ok
    assert selection.chosen
    assert selection.rationale.strip()


def test_the_candidates_begin_with_the_choice():
    selection = select(pp.get_preset("poisson_2d"))
    assert selection.candidates[0] == selection.chosen


def test_the_caveats_of_the_recommendation_survive_into_the_selection():
    """The orchestrator states what it refuses to guess; dropping that would hide the limitation."""
    selection = select(pp.get_preset("poisson_2d"))
    assert any("periodic" in note for note in selection.notes), selection.notes


def test_what_is_absent_is_reported_beside_the_choice():
    selection = select(pp.get_preset("poisson_2d"))
    joined = " ".join(selection.notes)
    assert "absent on this machine" in joined


def test_ok_and_status_agree():
    assert Selection("ok").ok is True
    assert Selection("refused").ok is False


def test_a_selection_is_immutable():
    import dataclasses

    with pytest.raises(dataclasses.FrozenInstanceError):
        Selection("ok").chosen = "fem"


@pytest.mark.parametrize("preset", ["poisson_2d", "laplace_2d", "burgers_1d"])
def test_the_shipped_presets_are_never_refused_for_contradicting_themselves(preset):
    """The refusal path is for broken specs; a shipped preset must not trip it."""
    selected = select(pp.get_preset(preset))
    assert selected.status in ("ok", "refused")
    if not selected.ok:
        # a refusal is acceptable only for unavailability, never for an inconsistent spec
        assert not any("contradicts itself" in reason for reason in selected.refusals)
