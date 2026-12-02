"""Code screening of the tube wall: the numbers are checked by hand, not against the implementation.

The required thickness is UG-27(c)(1), t = P R / (S E - 0.6 P), so every expectation here can be
recomputed on paper: 1 MPa inside a 10 mm radius tube of an alloy allowed 137.9 MPa needs 0.0728 mm,
and with 1.5 mm of corrosion allowance a 2 mm wall is at 79 % of what the code asks for.
"""
import pytest

from pinneapple_systems.process_components.structural_screening import (
    required_thickness,
    structural_screen,
)

ALLOWABLE = 137.9e6


def test_required_thickness_matches_ug27_by_hand():
    t = required_thickness(1e6, .01, ALLOWABLE)
    assert t == pytest.approx(1e6 * .01 / (ALLOWABLE - .6e6), rel=1e-12)
    assert t == pytest.approx(7.2833e-5, rel=1e-4)


def test_corrosion_allowance_is_added_not_scaled():
    bare = required_thickness(1e6, .01, ALLOWABLE)
    allowance = 1.5e-3
    assert required_thickness(1e6, .01, ALLOWABLE, corrosion_allowance_m=allowance) == pytest.approx(bare + allowance)


def test_joint_efficiency_reduces_the_allowance():
    full = required_thickness(1e6, .01, ALLOWABLE)
    welded = required_thickness(1e6, .01, ALLOWABLE, joint_efficiency=.7)
    assert welded == pytest.approx(1e6 * .01 / (.7 * ALLOWABLE - .6e6), rel=1e-12)
    assert welded > full


def test_thin_wall_domain_is_enforced():
    # t = R/2 sits at P = 0.5 S / 1.3: beyond it the code points to the thick-wall rules
    with pytest.raises(ValueError):
        required_thickness(.39 * ALLOWABLE, .01, ALLOWABLE)


def test_screen_passes_a_generous_wall():
    screen = structural_screen(.010, .012, 1e6, ALLOWABLE)
    assert screen["screening_verdict"] == "pass"
    assert screen["provided_thickness_m"] == pytest.approx(2e-3)
    assert screen["thickness_utilization"] == pytest.approx(7.2833e-5 / 2e-3, rel=1e-3)
    assert screen["primary_membrane_stress_pa"] == pytest.approx(1e6 * .011 / 2e-3)
    assert screen["qualification"] == "screening_only_not_a_code_calculation"
    assert len(screen["limitations"]) >= 4


def test_corrosion_allowance_can_be_what_fails_the_wall():
    screen = structural_screen(.010, .012, 1e6, ALLOWABLE, corrosion_allowance_m=1.5e-3)
    assert screen["thickness_utilization"] == pytest.approx((7.2833e-5 + 1.5e-3) / 2e-3, rel=1e-3)
    assert screen["screening_verdict"] == "pass"
    with_less_wall = structural_screen(.010, .011, 1e6, ALLOWABLE, corrosion_allowance_m=1.5e-3)
    assert with_less_wall["screening_verdict"] == "fail"
    assert not with_less_wall["checks"]["thickness"]


def test_thermal_stress_enters_only_the_secondary_check():
    cold = structural_screen(.010, .012, 1e6, ALLOWABLE)
    hot = structural_screen(.010, .012, 1e6, ALLOWABLE, thermal_stress_pa=80e6)
    assert hot["primary_membrane_stress_pa"] == cold["primary_membrane_stress_pa"]
    assert hot["primary_plus_secondary_stress_pa"] == pytest.approx(cold["primary_membrane_stress_pa"] + 80e6)
    assert hot["checks"]["primary_membrane"] == cold["checks"]["primary_membrane"]
    # 3S is 413.7 MPa here, so 80 MPa of restrained thermal stress still passes and 410 MPa does not
    assert hot["checks"]["primary_plus_secondary"]
    too_hot = structural_screen(.010, .012, 1e6, ALLOWABLE, thermal_stress_pa=410e6)
    assert not too_hot["checks"]["primary_plus_secondary"]
    assert too_hot["screening_verdict"] == "fail"


def test_external_pressure_reduces_the_net_load():
    balanced = structural_screen(.010, .012, 1e6, ALLOWABLE, external_pressure_pa=1e6)
    assert balanced["net_internal_pressure_pa"] == 0
    assert balanced["primary_membrane_stress_pa"] == 0
    assert balanced["screening_verdict"] == "pass"


def test_lame_peak_is_reported_next_to_the_code_stress():
    screen = structural_screen(.010, .012, 10e6, ALLOWABLE)
    assert screen["lame_peak_von_mises_pa"] > screen["primary_membrane_stress_pa"]


@pytest.mark.parametrize("kwargs", [
    {"inner_radius_m": .012, "outer_radius_m": .010},
    {"allowable_stress_pa": 0},
    {"thermal_stress_pa": -1},
    {"joint_efficiency": 0},
])
def test_invalid_inputs_are_refused(kwargs):
    args = {"inner_radius_m": .010, "outer_radius_m": .012, "internal_pressure_pa": 1e6,
            "allowable_stress_pa": ALLOWABLE}
    args.update(kwargs)
    with pytest.raises(ValueError):
        structural_screen(**args)
