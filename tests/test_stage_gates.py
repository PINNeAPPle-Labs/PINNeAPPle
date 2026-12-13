"""The stage-gate inventory is a claim about this checkout, and the blocking rule is the promise.

Two halves, and both are about not letting a verdict mean more than it does:

``test_every_declared_gate_resolves``
    a table that names a callable which does not exist is worse than no table, so every
    ``module:attribute`` entry is imported and called against.

``test_a_mandatory_check_that_did_not_run_blocks_approval``
    the program's central rule. It is already implemented in ``ValidationCase.decide``; it is pinned
    here against the exact wording of the program so a later refactor cannot quietly turn "did not
    run" into "not a failure".
"""
from __future__ import annotations

import pytest

from pinneapple_veriphysics.stage_gates import (
    PROGRAM_VOCABULARY,
    STAGES,
    VERDICTS,
    StageGate,
    coverage,
    resolve,
    ungated,
)

THE_ELEVEN = (
    "geometry", "mesh", "problem", "solver", "dataset", "surrogate",
    "inverse", "uncertainty", "multiphysics", "twin", "deployment",
)


# --------------------------------------------------------------------------- the inventory


def test_the_table_covers_the_eleven_stages_the_program_names():
    assert tuple(g.stage for g in STAGES) == THE_ELEVEN


def test_every_declared_gate_resolves_to_a_callable():
    for gate in STAGES:
        if not gate.has_gate:
            continue
        assert callable(resolve(gate.entry)), gate.entry


def test_a_stage_without_a_gate_says_why_and_where_it_closes():
    for gate in STAGES:
        if gate.has_gate:
            continue
        assert gate.reason.strip(), gate.stage
        assert gate.closes_in, gate.stage


def test_a_stage_with_a_gate_says_what_the_gate_covers():
    for gate in STAGES:
        if gate.has_gate:
            assert gate.covers.strip(), gate.stage


def test_an_entry_without_a_colon_is_refused():
    with pytest.raises(ValueError, match="module:attribute"):
        resolve("pinneapple_veriphysics")


def test_an_attribute_that_does_not_exist_is_refused():
    with pytest.raises(AttributeError):
        resolve("pinneapple_veriphysics.surrogate_gates:no_such_gate")


def test_the_ungated_stages_are_the_ones_the_table_says():
    assert sorted(ungated()) == sorted(["geometry", "inverse", "multiphysics", "twin"])


def test_coverage_has_one_row_per_stage_with_every_column():
    rows = coverage()
    assert len(rows) == len(THE_ELEVEN)
    for row in rows:
        assert set(row) == {"stage", "gate", "covers", "reason", "closes_in"}


def test_a_stage_gate_is_immutable():
    import dataclasses

    with pytest.raises(dataclasses.FrozenInstanceError):
        STAGES[0].stage = "other"


def test_has_gate_is_false_for_an_empty_entry():
    assert not StageGate("x").has_gate
    assert StageGate("x", entry="a:b").has_gate


# --------------------------------------------------------------------------- the vocabulary


def test_the_four_verdicts_are_the_ones_assess_can_return():
    from pinneapple_veriphysics.validation_case import (
        FAILED,
        REVIEW_REQUIRED,
        UNVALIDATED,
        VALIDATED,
    )

    assert set(VERDICTS) == {VALIDATED, REVIEW_REQUIRED, FAILED, UNVALIDATED}


def test_every_program_word_maps_onto_a_verdict_or_says_it_has_none():
    for word, verdict in PROGRAM_VOCABULARY.items():
        if verdict is None:
            continue
        assert verdict.split(" (")[0] in VERDICTS, word


def test_error_has_no_state_of_its_own():
    """A check that raised is ``passed=None`` too; a fourth state would make it look like evidence."""
    assert PROGRAM_VOCABULARY["ERROR"] is None


def test_not_run_lands_on_unvalidated():
    assert PROGRAM_VOCABULARY["NOT RUN"].startswith("unvalidated")


# --------------------------------------------------------------------------- the blocking rule


def _case_with_a_critical_check_that_did_not_run():
    from pinneapple_veriphysics.usecase import PROFILE_PRESETS
    from pinneapple_veriphysics.validation_case import (
        CheckVerdict,
        ModelVersion,
        ProblemRef,
        ReferenceComparison,
        ValidationCase,
    )

    profile = PROFILE_PRESETS["industrial_screening"].with_changes(
        primary_metric="relative error of T at the wall", target_error_pct=5.0,
        decision="screen candidate designs", critical_quantities=("T at the wall",))
    case = ValidationCase.open(
        profile=profile,
        model=ModelVersion("pinn_heat2d", "v3", checkpoint_sha256="a" * 64),
        problem=ProblemRef("steady heat 2-D", pde="poisson", geometry="unit square"),
        requested_use="screening at 95 C",
        actor="analyst",
    )
    case = case.with_checks([
        CheckVerdict("energy balance", "physics", True, value=1e-9, threshold=1e-6),
        CheckVerdict("boundary conditions", "physics", None, critical=True,
                     message="the harness raised before the comparison"),
    ])
    # the reference is present, so the case is blocked by the check that did not run and not by
    # the missing-reference rule
    return case.with_reference(ReferenceComparison("ref01", "analytic solution", "T at the wall", 1.2,
                                                  source="exact solution"))


def test_a_mandatory_check_that_did_not_run_blocks_approval():
    from pinneapple_veriphysics.validation_case import UNVALIDATED

    assessment = _case_with_a_critical_check_that_did_not_run().assess()
    assert assessment.status == UNVALIDATED


def test_the_reason_names_the_check_that_did_not_run():
    assessment = _case_with_a_critical_check_that_did_not_run().assess()
    assert "boundary conditions" in assessment.reason


def test_a_non_critical_check_that_did_not_run_is_not_silently_a_pass():
    """It may not block, but it must not be reported as passed either."""
    from pinneapple_veriphysics.validation_case import CheckVerdict

    verdict = CheckVerdict("extra", "physics", None)
    assert verdict.passed is None
    assert verdict.ran is False
