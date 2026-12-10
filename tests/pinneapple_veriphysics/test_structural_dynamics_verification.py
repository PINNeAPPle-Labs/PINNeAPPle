"""The structural-dynamics verification: what it passes, what it fails, and what it refuses to call a pass.

The interesting assertions are the refusals: a check whose input is missing is ``not run`` and lowers the coverage, the
energy balance says in its own message that it is not independent evidence, and a phase that one grid step cannot
resolve is not reported as a number.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pinneapple_physics.mechanical import ChainSystem, MassSpringDamper, Response
from pinneapple_veriphysics.check_record import CheckReport, CheckResult
from pinneapple_veriphysics.findings import FAIL, NOT_RUN, PASS
from pinneapple_veriphysics.structural_dynamics import (
    StructuralCriteria,
    amplitude_and_phase,
    energy_balance,
    equation_of_motion,
    frequency_agreement,
    identification_agreement,
    passivity,
    reference_agreement,
    verify,
)

T = np.linspace(0.0, 10.0, 4001)
SYSTEM = MassSpringDamper(1.0, 0.5, 10.0, 1.0, 0.0)
EXACT = SYSTEM.free_response(T)


def _check(report: CheckReport, name: str) -> CheckResult:
    return next(r for r in report.results if r.name == name)


def test_an_exact_response_passes_every_check_that_can_run():
    report = verify(EXACT, system=SYSTEM, reference=SYSTEM.response(T, method="rk4"))
    assert report.status == PASS
    assert {r.name for r in report.ran} == {"equation of motion", "energy balance", "passivity", "reference agreement",
                                            "frequency agreement", "amplitude", "phase"}
    assert [r.name for r in report.not_run] == ["identification"]
    assert report.coverage == pytest.approx(7 / 8)


def test_a_response_with_the_wrong_amplitude_fails_the_comparison_and_not_the_equation():
    wrong = Response(T, 1.2 * EXACT.displacement, 1.2 * EXACT.velocity, 1.2 * EXACT.acceleration, label="scaled")
    report = verify(wrong, system=SYSTEM, reference=EXACT)
    assert _check(report, "equation of motion").status == PASS       # it is still a solution of the same equation
    assert _check(report, "amplitude").status == FAIL
    assert _check(report, "reference agreement").status == FAIL
    assert report.status == FAIL


def test_a_response_with_a_different_frequency_fails_the_frequency_check():
    other = MassSpringDamper(1.0, 0.5, 14.0, 1.0, 0.0).free_response(T)
    result = frequency_agreement(other, EXACT)
    assert result.status == FAIL and result.value > 0.1


def test_the_energy_balance_says_it_is_not_independent_evidence():
    result = energy_balance(EXACT, SYSTEM)
    assert result.status == PASS
    assert "not independent evidence" in result.message
    report = verify(EXACT, system=SYSTEM, reference=EXACT)
    assert any("weighted by the velocity" in note for note in report.notes)


def test_the_residual_needs_velocity_and_acceleration_and_refuses_to_improvise():
    only_u = Response(T, EXACT.displacement, label="displacement only")
    result = equation_of_motion(only_u, SYSTEM)
    assert result.status == NOT_RUN
    assert "finite difference" in result.message
    assert energy_balance(only_u, SYSTEM).status == NOT_RUN


def test_a_phase_one_grid_step_cannot_resolve_is_not_reported():
    coarse = np.linspace(0.0, 10.0, 201)                 # 50 ms steps at 0.5 Hz is 9 degrees per step
    reference = SYSTEM.free_response(coarse)
    _, phase = amplitude_and_phase(reference, reference, phase_criterion_degrees=2.0)
    assert phase.status == NOT_RUN
    assert "one grid step" in phase.message


def test_a_non_oscillatory_reference_has_no_frequency_or_phase():
    overdamped = MassSpringDamper(1.0, 2.0 * 2.0 * math.sqrt(10.0), 10.0, 1.0, 0.0)
    t = np.linspace(0.0, 10.0, 2001)
    assert frequency_agreement(overdamped.free_response(t), overdamped.free_response(t)).status == NOT_RUN
    _, phase = amplitude_and_phase(overdamped.free_response(t), overdamped.free_response(t))
    assert phase.status == NOT_RUN


def test_a_response_whose_energy_grows_fails_passivity():
    t = np.linspace(0.0, 10.0, 201)
    h = t[1] - t[0]
    u = np.exp(0.2 * t) * np.cos(3.165 * t)
    v = np.gradient(u, h)
    a = np.gradient(v, h)
    growing = Response(t, u, v, a, label="growing")
    result = passivity(growing, SYSTEM)
    assert result.status == FAIL and result.value > 1.0


def test_a_loaded_system_is_not_asked_to_conserve_its_energy():
    loaded = MassSpringDamper(1.0, 0.5, 10.0, 1.0, 0.0, force=lambda tt: 3.0 * np.sin(2.0 * np.asarray(tt)))
    t = np.linspace(0.0, 5.0, 2001)
    response = loaded.response(t, method="newmark")
    result = passivity(response, loaded, forced=True)
    assert result.status == NOT_RUN and "loaded" in result.message
    assert _check(verify(response, system=loaded), "passivity").status == NOT_RUN


def test_a_response_is_never_its_own_reference():
    report = verify(EXACT, system=SYSTEM)
    assert {r.name for r in report.not_run} == {"reference agreement", "frequency agreement", "amplitude", "phase",
                                                "identification"}
    assert report.coverage == pytest.approx(3 / 8)


def test_nothing_given_means_nothing_checked():
    report = verify(EXACT)
    assert report.status == NOT_RUN and report.coverage == 0.0
    assert len(report.results) == 8


def test_the_identification_check_reads_the_cramer_rao_bound():
    from pinneapple_analysis.inverse_problems.recovery import ParameterInterval

    class _Result:
        intervals = [ParameterInterval("stiffness", 10.0, 9.9, 10.1, 0.005, 0.95)]
        unidentifiable: list = []

    assert identification_agreement(_Result()).status == PASS
    _Result.intervals = [ParameterInterval("stiffness", 10.0, float("-inf"), float("inf"), float("inf"), 0.95)]
    assert identification_agreement(_Result()).status == FAIL
    _Result.intervals = [_Result.intervals[0]]
    _Result.unidentifiable = ["mass", "stiffness"]
    result = identification_agreement(_Result())
    assert result.status == FAIL and "not identifiable" in result.message


def test_the_report_can_be_read_as_json_and_as_text():
    report = verify(EXACT, system=SYSTEM, reference=SYSTEM.response(T, method="newmark"))
    payload = report.to_dict()
    assert payload["coverage"] == pytest.approx(7 / 8)
    assert {r["status"] for r in payload["results"]} == {PASS, NOT_RUN}
    assert "coverage" in report.render()


def test_the_criteria_are_configurable_and_the_failure_follows():
    loose = StructuralCriteria(reference=0.5)
    strict = StructuralCriteria(reference=1e-12)
    numeric = SYSTEM.response(T, method="newmark")
    assert _check(verify(numeric, system=SYSTEM, reference=EXACT, criteria=loose), "reference agreement").status == PASS
    assert _check(verify(numeric, system=SYSTEM, reference=EXACT, criteria=strict), "reference agreement").status == FAIL
    assert _check(verify(numeric, system=SYSTEM, reference=EXACT, criteria={"reference": 1e-2}),
                  "reference agreement").status == PASS


def test_a_chain_is_verified_the_same_way():
    chain = ChainSystem.uniform(5, mass=1.0, stiffness=100.0, damping_ratios=(0.02, 0.03))
    u0 = np.zeros(5)
    u0[0] = 1.0
    exact = chain.modal_response(T, u0=u0)
    numeric = chain.integrate(T, method="newmark", u0=u0)
    report = verify(numeric, system=chain, reference=exact)
    assert report.status == PASS
    assert _check(report, "reference agreement").value < 1e-2


def test_a_reference_on_a_different_grid_is_not_silently_interpolated():
    other = SYSTEM.free_response(np.linspace(0.0, 10.0, 1001))
    result = reference_agreement(EXACT, other)
    assert result.status == NOT_RUN and "same time grid" in result.message
