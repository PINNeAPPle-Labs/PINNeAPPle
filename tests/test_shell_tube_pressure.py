import math

import pytest

from pinneapple_systems.process_components.shell_tube_pressure import (
    ExpansionInput,
    PressureDesign,
    differential_expansion,
    shell_and_tube_qualification,
)

ALLOWABLE = 1.38e8  # SA-516-70 at design temperature, Pa
DESIGN = PressureDesign(shell_pressure_pa=1.0e6, tube_pressure_pa=6.0e5,
                        allowable_stress_pa=ALLOWABLE, design_temperature_c=120.0,
                        tubesheet_thickness_m=0.040, tubesheet_diameter_m=0.720)
GEOMETRY = dict(shell_id=0.584, shell_wall=0.008, tube_od=0.01905, tube_wall=0.00165,
                n_tubes=148, tube_length=2.6)


def test_shell_thickness_is_ug27_c1():
    result = shell_and_tube_qualification(**GEOMETRY, design=DESIGN)
    expected = DESIGN.shell_pressure_pa * 0.292 / (ALLOWABLE - 0.6 * DESIGN.shell_pressure_pa)
    assert result["components"]["shell"]["required_m"] == pytest.approx(expected, rel=1e-12)
    assert result["components"]["shell"]["utilisation"] == pytest.approx(expected / 0.008, rel=1e-9)
    assert result["components"]["shell"]["clause"].startswith("ASME VIII-1 UG-27")


def test_head_thickness_is_ug32_d_for_a_2_to_1_ellipsoid():
    result = shell_and_tube_qualification(**GEOMETRY, design=DESIGN)
    expected = 1.0e6 * 0.584 / (2 * ALLOWABLE - 0.2 * 1.0e6)
    assert result["components"]["head"]["required_m"] == pytest.approx(expected, rel=1e-12)
    assert result["components"]["head"]["actual_m"] is None
    assert result["components"]["head"]["utilisation"] is None


def test_tubesheet_thickness_is_the_flat_plate_form():
    result = shell_and_tube_qualification(**GEOMETRY, design=DESIGN)
    expected = math.sqrt(0.33) * 0.720 * math.sqrt(1.0e6 / ALLOWABLE)
    assert result["components"]["tubesheet"]["required_m"] == pytest.approx(expected, rel=1e-12)
    assert result["components"]["tubesheet"]["utilisation"] == pytest.approx(expected / 0.040, rel=1e-9)


def test_corrosion_allowance_goes_to_the_pressure_parts_and_not_to_the_tube():
    # a tube is replaced, not thickened: 3 mm on a 1.65 mm wall would fail one carrying 2.9 MPa of hoop stress
    with_allowance = PressureDesign(**{**DESIGN.__dict__, "corrosion_allowance_m": 0.003})
    plain = shell_and_tube_qualification(**GEOMETRY, design=DESIGN)
    added = shell_and_tube_qualification(**GEOMETRY, design=with_allowance)
    for name in ("shell", "head", "tubesheet"):
        assert added["components"][name]["required_m"] - plain["components"][name]["required_m"] == \
            pytest.approx(0.003, abs=1e-12)
    assert added["components"]["tube"]["required_m"] == pytest.approx(
        plain["components"]["tube"]["required_m"], rel=1e-12)


def test_the_tube_wall_is_not_governed_by_pressure():
    result = shell_and_tube_qualification(**GEOMETRY, design=DESIGN)
    tube = result["components"]["tube"]
    assert tube["required_m"] < 0.001 and tube["utilisation"] < 0.1


def test_joint_efficiency_costs_thickness():
    welded = PressureDesign(**{**DESIGN.__dict__, "joint_efficiency": 0.85})
    result = shell_and_tube_qualification(**GEOMETRY, design=welded)
    plain = shell_and_tube_qualification(**GEOMETRY, design=DESIGN)
    assert result["components"]["shell"]["required_m"] > plain["components"]["shell"]["required_m"]


def test_the_result_says_it_is_not_a_code_calculation():
    result = shell_and_tube_qualification(**GEOMETRY, design=DESIGN)
    assert result["qualification"].startswith("not_qualified")
    assert "external pressure and buckling (UG-28)" in result["not_modelled"]
    assert result["checks"]["all_thicknesses_above_required"] is True


def test_a_pressure_that_needs_a_thick_wall_is_refused():
    # the thin-shell form stops being valid at t = R/2, and the check has to say so instead of
    # returning a number it cannot stand behind
    beyond = PressureDesign(**{**DESIGN.__dict__, "shell_pressure_pa": 1.3e8})
    with pytest.raises(ValueError, match="thin"):
        shell_and_tube_qualification(**GEOMETRY, design=beyond)


def test_differential_expansion_matches_the_two_spring_hand_calculation():
    shell_area = math.pi * 0.592 * 0.008
    tube_area = 148 * math.pi / 4 * (0.01905 ** 2 - 0.01575 ** 2)
    expansion = ExpansionInput(shell_temperature_c=55.0, tube_temperature_c=78.0, reference_c=20.0,
                               shell_expansion_per_k=1.2e-5, tube_expansion_per_k=1.7e-5,
                               shell_modulus_pa=2.0e11, tube_modulus_pa=2.0e11)
    result = differential_expansion(**GEOMETRY, design=DESIGN, expansion=expansion)
    mismatch = 1.2e-5 * 2.6 * 35.0 - 1.7e-5 * 2.6 * 58.0
    force = mismatch / (2.6 / (shell_area * 2.0e11) + 2.6 / (tube_area * 2.0e11))
    assert result["free_expansion_m"]["mismatch"] == pytest.approx(mismatch, rel=1e-12)
    assert result["force_n"] == pytest.approx(force, rel=1e-12)
    assert result["stress_pa"]["tube_thermal"] == pytest.approx(force / tube_area, rel=1e-12)
    assert result["stress_pa"]["shell_thermal"] == pytest.approx(-force / shell_area, rel=1e-12)


def test_the_hotter_metal_ends_up_in_compression():
    expansion = ExpansionInput(shell_temperature_c=80.0, tube_temperature_c=40.0, reference_c=20.0,
                               shell_expansion_per_k=1.7e-5, tube_expansion_per_k=1.2e-5,
                               shell_modulus_pa=2.0e11, tube_modulus_pa=2.0e11)
    result = differential_expansion(**GEOMETRY, design=DESIGN, expansion=expansion)
    assert result["checks"]["shell_into_compression"] is True
    assert result["stress_pa"]["shell_thermal"] < 0 < result["stress_pa"]["tube_thermal"]


def test_a_free_tubesheet_has_no_expansion_stress_to_report():
    expansion = ExpansionInput(shell_temperature_c=55.0, tube_temperature_c=78.0, reference_c=20.0,
                               shell_expansion_per_k=1.2e-5, tube_expansion_per_k=1.7e-5,
                               shell_modulus_pa=2.0e11, tube_modulus_pa=2.0e11, tubesheet_fixed=False)
    with pytest.raises(ValueError, match="Free tubesheets"):
        differential_expansion(**GEOMETRY, design=DESIGN, expansion=expansion)


def test_invalid_pressures_are_refused():
    with pytest.raises(ValueError, match="positive"):
        shell_and_tube_qualification(**GEOMETRY, design=PressureDesign(
            shell_pressure_pa=0.0, tube_pressure_pa=6.0e5, allowable_stress_pa=ALLOWABLE,
            design_temperature_c=120.0))
    with pytest.raises(ValueError, match="Joint efficiency"):
        shell_and_tube_qualification(**GEOMETRY, design=PressureDesign(
            shell_pressure_pa=1e6, tube_pressure_pa=6e5, allowable_stress_pa=ALLOWABLE,
            design_temperature_c=120.0, joint_efficiency=1.2))
