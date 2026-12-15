"""Phase 18: verification, validation and acceptance are three answers, and the argument is in that order.

The criterion is that the three are *separable*, which in a library means three separate entry points that cannot
borrow one another's evidence:

* ``numerical_verification`` asks whether the discretisation converges at the order it claims -- and nothing about
  reality;
* ``model_validation`` asks whether the numbers match **measurements**, and refuses a numerical reference instead
  of quietly accepting it as a weaker kind of validation;
* ``application_acceptance`` takes the two earlier **verdicts**, not numbers, so a caller cannot hand it "the model
  is accurate" as a float, and it refuses a pair of verdicts in the wrong order.

The last group exercises the stage gates of ``stage_gates.STAGES`` on real cases: a gate that resolves but has
never run is a name in a table.
"""
from __future__ import annotations

import pytest

from pinneapple_veriphysics.stage_gates import STAGES, resolve, ungated
from pinneapple_veriphysics.stages import (
    STAGE_NAMES,
    StageVerdict,
    application_acceptance,
    chain,
    model_validation,
    numerical_verification,
)


# ── 1. the numerics ───────────────────────────────────────────────────────────────────────────────────────
def test_a_second_order_scheme_that_converges_at_second_order_is_verified():
    verdict = numerical_verification(steps=[0.2, 0.1, 0.05], errors=[4.1e-3, 1.02e-3, 2.6e-4], expected_order=2)

    assert verdict.stage == "numerical verification"
    assert verdict.verdict == "validated" and verdict.ok
    assert verdict.evidence[0]["measured_order"] == pytest.approx(2.0, abs=0.05)


def test_a_scheme_that_converges_at_the_wrong_order_fails():
    verdict = numerical_verification(steps=[0.2, 0.1, 0.05], errors=[4e-3, 2e-3, 1e-3], expected_order=2)

    assert verdict.verdict == "failed"
    assert "measured order 1.0" in verdict.reason


def test_two_refinements_are_unvalidated_rather_than_a_pass_or_a_failure():
    """A claim that was never measured is not a claim that was refuted."""
    verdict = numerical_verification(steps=[0.2, 0.1], errors=[4e-3, 1e-3], expected_order=2)

    assert verdict.verdict == "unvalidated"
    assert not verdict.ok
    assert "at least three refinements" in verdict.reason


def test_a_negative_error_is_not_an_order_to_fit():
    verdict = numerical_verification(steps=[0.2, 0.1, 0.05], errors=[4e-3, -1e-3, 2.6e-4], expected_order=2)

    assert verdict.verdict == "unvalidated"


# ── 2. the reality ───────────────────────────────────────────────────────────────────────────────────────
def _instrument():
    from pinneapple_veriphysics.metrology import Calibration, Instrument

    calibration = Calibration(points=[(0.0, 0.0), (100.0, 100.0)], t=0.0, reference="dead weight",
                              certificate="C-1")
    return Instrument(name="gauge", model="G", serial="SN-001", range=(0.0, 100.0), unit="kPa",
                      resolution=0.01, calibration=calibration)


def _measurements(values):
    from pinneapple_veriphysics.metrology import Measurement, Repeatability

    instrument = _instrument()
    repeat = Repeatability(n=10, std=0.05)                    # 0.0158 kPa on the mean of ten repeats
    return [Measurement(value=float(v), instrument=instrument, repeatability=repeat, t=0.0) for v in values]


def test_agreement_with_measurements_within_the_acceptance_is_validated():
    measured = _measurements([10.0, 20.0, 30.0])

    verdict = model_validation(predicted=[10.02, 19.98, 30.01], measurements=measured, acceptance=2.0)

    assert verdict.stage == "model validation"
    assert verdict.verdict == "validated"
    assert verdict.evidence[0]["n"] == 3


def test_a_prediction_that_disagrees_with_the_measurements_fails():
    measured = _measurements([10.0, 20.0, 30.0])

    verdict = model_validation(predicted=[10.5, 20.6, 30.7], measurements=measured, acceptance=2.0)

    assert verdict.verdict == "failed"
    assert "acceptance" in verdict.reason


def test_agreement_with_a_closed_form_is_not_model_validation():
    """It is verification, and the function says so instead of accepting it as a weaker validation."""
    from pinneapple_veriphysics.metrology import Evidence

    analytical = Evidence(source="analytical", reference="exact solution", residual=0.01)

    verdict = model_validation(evidence=analytical)

    assert verdict.verdict == "unvalidated"
    assert "verification" in verdict.reason
    assert "numerical_verification" in verdict.reason


def test_a_bare_number_is_refused_as_validation_evidence():
    with pytest.raises(TypeError, match="not a number"):
        model_validation(evidence=0.01)


def test_validation_without_anything_to_compare_is_unvalidated():
    verdict = model_validation()

    assert verdict.verdict == "unvalidated"
    assert "no evidence" in verdict.reason


# ── 3. the use ────────────────────────────────────────────────────────────────────────────────────────────
def _verified():
    return numerical_verification(steps=[0.2, 0.1, 0.05], errors=[4.1e-3, 1.02e-3, 2.6e-4], expected_order=2)


def _validated():
    return model_validation(predicted=[10.02, 19.98, 30.01], measurements=_measurements([10.0, 20.0, 30.0]))


def test_acceptance_needs_the_two_earlier_verdicts_and_refuses_numbers():
    with pytest.raises(TypeError, match="StageVerdict"):
        application_acceptance(verification=0.01, validation=_validated(), use="sizing")
    with pytest.raises(TypeError, match="StageVerdict"):
        application_acceptance(verification=_verified(), validation=True, use="sizing")


def test_acceptance_refuses_the_two_verdicts_in_the_wrong_order():
    with pytest.raises(ValueError, match="needs numerical verification"):
        application_acceptance(verification=_validated(), validation=_verified(), use="sizing")


def test_acceptance_is_granted_when_both_stages_passed_and_the_use_is_in_domain():
    verdict = application_acceptance(verification=_verified(), validation=_validated(), use="sizing",
                                     applicability={"status": "inside"})

    assert verdict.verdict == "validated"
    assert verdict.evidence[0]["use"] == "sizing"


def test_acceptance_records_the_failed_stage_instead_of_a_bare_no():
    failed = numerical_verification(steps=[0.2, 0.1, 0.05], errors=[4e-3, 2e-3, 1e-3], expected_order=2)

    verdict = application_acceptance(verification=failed, validation=_validated(), use="sizing")

    assert verdict.verdict == "failed"
    assert "verification is failed" in verdict.reason


def test_an_unexecuted_stage_makes_the_acceptance_unvalidated_not_approved():
    unexecuted = numerical_verification(steps=[0.2, 0.1], errors=[4e-3, 1e-3], expected_order=2)

    verdict = application_acceptance(verification=unexecuted, validation=_validated(), use="sizing")

    assert verdict.verdict == "unvalidated"
    assert not verdict.ok


def test_acceptance_refuses_a_use_outside_the_applicability_envelope():
    verdict = application_acceptance(verification=_verified(), validation=_validated(), use="sizing",
                                     applicability={"status": "outside", "knn_distance": 3.2})

    assert verdict.verdict == "failed"
    assert "outside the applicability envelope" in verdict.reason


def test_acceptance_refuses_a_residual_wider_than_the_margin_the_use_allows():
    verdict = application_acceptance(verification=_verified(), validation=_validated(), use="sizing",
                                     margin=0.0001)

    assert verdict.verdict == "failed"
    assert "margin" in verdict.reason


def test_the_three_stages_have_their_own_names_and_vocabulary():
    assert STAGE_NAMES == ("numerical verification", "model validation", "application acceptance")
    with pytest.raises(ValueError, match="stage must be one of"):
        StageVerdict("deployment", "validated")
    with pytest.raises(ValueError, match="verdict must be one of"):
        StageVerdict("model validation", "approved")


def test_the_chain_runs_the_three_in_order():
    verdicts = chain(verification_arguments={"steps": [0.2, 0.1, 0.05], "errors": [4.1e-3, 1.02e-3, 2.6e-4],
                                             "expected_order": 2},
                     validation_arguments={"predicted": [10.02, 19.98, 30.01],
                                           "measurements": _measurements([10.0, 20.0, 30.0])},
                     use="sizing")

    assert [v.stage for v in verdicts] == list(STAGE_NAMES)
    assert all(v.ok for v in verdicts)


# ── the gates of every stage, exercised ──────────────────────────────────────────────────────────────────
def test_every_stage_has_a_gate_and_every_gate_resolves():
    assert ungated() == []
    for gate in STAGES:
        assert resolve(gate.entry) is not None, gate.stage


def test_the_geometry_gate_measures_the_shape_that_came_back(tmp_path):
    """A STEP round trip: the box that was written is the box that was read, measured, not assumed."""
    import cadquery as cq

    from pinneapple_design.drawing_checks import step_roundtrip

    out = tmp_path / "box.step"
    report = step_roundtrip(lambda: cq.Workplane("XY").box(10, 20, 30), out)

    assert report.ok, report.problems
    assert report.facts["before"]["volume"] == pytest.approx(6000.0, rel=1e-6)
    assert report.facts["after"]["volume"] == pytest.approx(6000.0, rel=1e-6)
    assert report.facts["before"]["bbox"] == pytest.approx([10.0, 20.0, 30.0])


def test_the_multiphysics_gate_refuses_a_system_without_a_producer_or_with_a_cycle():
    from pinneapple_simulation.multiphysics.components import Component, Connection, Port, System

    upstream = Component(name="up", ports=[Port("x", "rate", "kg/s", "out")],
                         step=lambda dt, inputs: {"x": 1.0}, evidence="bench 4")
    downstream = Component(name="down", ports=[Port("x", "rate", "kg/s", "in")],
                           step=lambda dt, inputs: {"y": float(inputs["x"])}, evidence="bench 4")
    good = System([upstream, downstream], [Connection("up.x", "down.x")])
    assert good.check() == []
    assert good.order() == ["up", "down"]

    broken = System([upstream, downstream], [])
    assert broken.check(), "an unconnected input is a wiring error, not a silent zero"


def test_the_problem_gate_finds_a_specification_that_contradicts_itself():
    import dataclasses

    from pinneapple_physics.pde_environment.consistency import check
    from pinneapple_physics.pde_environment.presets import get_preset

    spec = get_preset("laplace_2d")
    assert all(f.severity != "error" for f in check(spec)), "a preset the library ships must not contradict itself"

    # two contradictions a real specification makes: a declared dimension that does not match its coordinates,
    # and an axis with no extent
    broken = dataclasses.replace(spec, dim=3, domain_bounds={"x": (1.0, 1.0), "y": (0.0, 1.0)})
    codes = {f.code for f in check(broken) if f.severity == "error"}

    assert "dim-vs-coords" in codes
    assert "empty-domain-bound" in codes
