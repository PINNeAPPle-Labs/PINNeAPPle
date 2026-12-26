"""Regressions for physically inadequate silent beam/wall assumptions."""

import numpy as np
import pytest

import pinneapple_intent as intent
from pinneapple_design.intent.spec import DEFAULTED
from pinneapple_intent.families.beam_cantilever import BEAM, closed_form
from pinneapple_intent.families.heat_wall import WALL
from pinneapple_intent.families.heat_wall import closed_form as wall_form
from pinneapple_intent.family import ANALYTIC, CONVERGENCE, NUMERICAL, Measurement

BASE_BEAM = "a cantilever beam 0.5 m long with E = 210 GPa, 20 mm deep, carrying 500 N at the tip"
NARROW = BASE_BEAM + ", 40 mm wide"
STEEL_WALL = "a 12 mm steel wall with k = 200 W/mK, 300 degC inside and air at 25 degC outside with h = 12 W/m2K"


def test_explicit_width_required_even_legacy_default():
    c = intent.compile_study(BASE_BEAM)
    assert c.status == "needs_clarification"
    assert any(q.slot == "depth" for q in c.questions)
    ready = intent.compile_study(NARROW)
    ready.values["depth"] = BEAM.slot_map()["depth"].quantity(
        1.0, "m", DEFAULTED, source="legacy unit width"
    )
    with pytest.raises(ValueError, match="explicit out-of-plane"):
        BEAM.evaluate(ANALYTIC, ready)


def test_civil_narrow_beam_deflection_stress_and_missing_yield_review():
    run = intent.study(NARROW)
    ref = 500 * 0.5**3 / (3 * 210e9 * (0.04 * 0.02**3 / 12))
    stress = 500 * 0.5 * (0.02 / 2) / (0.04 * 0.02**3 / 12)
    assert run.decision == "REVIEW"
    for rung in (ANALYTIC, NUMERICAL, CONVERGENCE):
        assert run.measurements[rung].outputs["tip_deflection"] == pytest.approx(ref, rel=1e-8)
        assert run.measurements[rung].outputs["max_bending_stress"] == pytest.approx(
            stress, rel=1e-8
        )
    assert any(c["name"] == "material yield limit supplied" and not c["passed"] for c in run.checks)
    assert np.isclose(run.measurements[NUMERICAL].outputs["root_reaction"], -500)


def test_explicit_yield_limit_exceeded_rejects_linear_prediction():
    run = intent.study(NARROW + ", yield strength = 50 MPa")
    assert run.decision == "REJECT"
    assert not run.measurements[NUMERICAL].ran
    assert any("yield limit" in c["name"] and not c["passed"] for c in run.checks)


def test_wide_beam_not_assumed_plane_strain_and_not_admitted():
    run = intent.study(BASE_BEAM + ", 1 m wide, yield strength = 250 MPa")
    assert run.decision == "REJECT"
    assert not run.measurements[NUMERICAL].ran
    assert not run.measurements[CONVERGENCE].ran


def test_wall_keeps_stated_k_and_reports_missing_radiation_with_real_drop_flux():
    c = intent.compile_study(STEEL_WALL)
    assert c["conductivity"] == 200.0
    run = intent.run_study(c)
    assert run.decision == "REVIEW"
    d = run.measurements[NUMERICAL].outputs
    ref = wall_form(0.012, 200.0, 573.15, 298.15, 12.0)
    assert d["wall_temperature_drop"] == pytest.approx(ref["wall_temperature_drop"], rel=0.05)
    assert d["conductive_heat_flux"] == pytest.approx(ref["heat_flux"], rel=0.05)
    assert d["convective_heat_flux"] == pytest.approx(ref["heat_flux"], rel=0.05)
    assert any("material conductivity" in c["name"] and not c["passed"] for c in run.checks)
    assert any("radiation" in c["name"] and not c["passed"] for c in run.checks)


def test_zero_wall_drop_cannot_pass_by_absolute_kelvin_closeness():
    a = wall_form(0.012, 200.0, 573.15, 298.15, 12.0)
    wrong = {**a, "cold_face_temperature": 573.15, "wall_temperature_drop": 0.0, "heat_flux": 0.0}
    assert (
        abs(wrong["cold_face_temperature"] - a["cold_face_temperature"])
        / a["cold_face_temperature"]
        < 0.001
    )
    checks = WALL.compare(
        {
            ANALYTIC: Measurement(ANALYTIC, outputs=a),
            NUMERICAL: Measurement(NUMERICAL, outputs=wrong),
        }
    )
    assert len(checks) == 2 and all(not check["passed"] for check in checks)


def test_beam_section_inertia_varies_with_explicit_width_not_poisson():
    small = closed_form(0.5, 0.02, 0.02, 210e9, 0.3, 500.0)
    wide = closed_form(0.5, 0.02, 0.04, 210e9, 0.1, 500.0)
    assert small["tip_deflection"] == pytest.approx(2 * wide["tip_deflection"])
    assert small["max_bending_stress"] == pytest.approx(2 * wide["max_bending_stress"])
