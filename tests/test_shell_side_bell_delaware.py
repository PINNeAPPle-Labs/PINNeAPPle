import math

import pytest

from pinneapple_systems.process_components.fluid_properties import fluid_properties
from pinneapple_systems.process_components.shell_side_bell_delaware import (
    ShellBundle,
    bell_delaware,
    bypass_factor,
    configuration_factor,
    kern,
    leakage_factor,
)

WATER = fluid_properties("water", 41.0)
DRAWING = ShellBundle(shell_id=0.584, n_tubes=148, tube_od=0.01905, pitch=0.0254,
                      baffle_spacing=0.360, baffle_cut=0.25, bundle_diameter=0.403)


def run(bundle=DRAWING, flow=10.0, props=WATER, baffles=6):
    return bell_delaware(bundle, flow, props, 2.6, baffles)


# --- the factors, checked against the curve fits they come from -------------------------------

def test_baffle_leakage_matches_the_hedh_fit():
    # areas (1, 3, 8) give rs = 0.25 and rl = 0.5; the HEDH curve fit of Bell's chart gives
    # 0.5530236260777 for them -- the value the `ht` library documents as its 'HEDH' method
    j_l, r_l = leakage_factor(1.0, 3.0, 8.0)
    expected = 0.44 * (1 - 0.25) + (1 - 0.44 * (1 - 0.25)) * math.exp(-2.2 * 0.5)
    assert j_l == pytest.approx(expected, rel=1e-12)
    assert j_l == pytest.approx(0.5530236260777, abs=1e-6)
    assert r_l == pytest.approx(math.exp(-1.33 * (1 + 0.25) * 0.5 ** 0.6125), rel=1e-12)


def test_leakage_falls_as_the_clearances_open():
    tight, _ = leakage_factor(0.001, 0.002, 0.05)
    loose, _ = leakage_factor(0.004, 0.008, 0.05)
    assert tight > loose


def test_baffle_configuration_factor_stays_within_three_per_cent_of_bells_curve():
    # Bell's digitized curve (tabulated by the `ht` library, MIT) at three cross-flow fractions
    for fraction, bell in ((0.2, 0.7029), (0.5, 0.9345), (0.82, 1.1259)):
        linear = configuration_factor(fraction)
        assert linear == pytest.approx(0.55 + 0.72 * fraction, rel=1e-12)
        assert abs(linear / bell - 1.0) < 0.03
    with pytest.raises(ValueError):
        configuration_factor(1.2)


def test_sealing_strips_restore_the_bypass_factor():
    without, _ = bypass_factor(0.065, 0.100, n_cross_rows=10.0, sealing_strips=0, reynolds=5000)
    with_strips, _ = bypass_factor(0.065, 0.100, n_cross_rows=10.0, sealing_strips=4, reynolds=5000)
    assert without < with_strips < 1.0
    blocked, _ = bypass_factor(0.065, 0.100, n_cross_rows=10.0, sealing_strips=6, reynolds=5000)
    assert blocked == 1.0


def test_ideal_coefficient_is_the_colburn_relation():
    state = run()
    expected = (state["j_factor"] * state["mass_flux_kg_m2s"] * WATER.cp_j_kgk
                / WATER.prandtl ** (2 / 3))
    assert state["h_ideal_w_m2k"] == pytest.approx(expected, rel=1e-12)


# --- the geometry -----------------------------------------------------------------------------

def test_crossflow_area_matches_the_hand_calculation():
    state = run()
    sm = 0.360 * (0.584 - 0.403 + (0.403 - 0.01905) / 0.0254 * (0.0254 - 0.01905))
    assert state["areas"]["crossflow_m2"] == pytest.approx(sm, rel=1e-12)
    assert state["mass_flux_kg_m2s"] == pytest.approx(10.0 / sm, rel=1e-12)


def test_the_default_bundle_clearance_is_serths_and_leaves_a_physical_bundle():
    bundle = ShellBundle(shell_id=0.584, n_tubes=148, tube_od=0.01905, pitch=0.0254,
                         baffle_spacing=0.360, baffle_cut=0.25)
    # 12 mm + 0.005 Ds, with Ds in millimetres: 14.92 mm on a 584 mm shell
    assert bundle.otl == pytest.approx(0.584 - 0.01492, rel=1e-12)
    state = bell_delaware(bundle, 10.0, WATER, 2.6, 6)
    assert state["factors"]["jb"] > 0.8


def test_bypass_window_and_leakage_areas_are_physical():
    state = run()
    areas = state["areas"]
    assert 0 < areas["window_m2"] < math.pi / 4 * 0.584 ** 2
    assert areas["bypass_m2"] == pytest.approx(0.360 * (0.584 - 0.403), rel=1e-12)
    assert areas["shell_baffle_leak_m2"] > 0 and areas["tube_baffle_leak_m2"] > 0


def test_a_bundle_that_fills_the_shell_keeps_most_of_the_ideal_coefficient():
    tight = ShellBundle(shell_id=0.584, n_tubes=148, tube_od=0.01905, pitch=0.0254,
                        baffle_spacing=0.360, baffle_cut=0.25, bundle_diameter=0.560)
    state = bell_delaware(tight, 10.0, WATER, 2.6, 6)
    assert state["factors"]["jb"] > 0.8
    # closing the gap doubles the shell-side coefficient: that is the whole argument of the
    # method, and the reason the drawing's own geometry is worth a divergence note
    assert state["h_w_m2k"] > 1.8 * run()["h_w_m2k"]


def test_the_drawings_wide_bundle_gap_costs_more_than_half_the_coefficient():
    # 403 mm of bundle inside a 584 mm shell: 65 % of the cross-flow area is bypass lane
    state = run()
    legacy = kern(DRAWING, 10.0, WATER, 2.6, 6)
    assert state["areas"]["bypass_m2"] / state["areas"]["crossflow_m2"] > 0.6
    assert state["factors"]["jb"] < 0.5
    assert state["h_w_m2k"] < 0.5 * legacy["h_w_m2k"]


def test_pressure_drop_scales_with_the_square_of_the_mass_flow():
    one = run(flow=5.0)["pressure_drop_pa"]
    two = run(flow=10.0)["pressure_drop_pa"]
    assert 3.4 < two / one < 4.4


def test_the_three_pressure_drop_parts_add_to_the_total():
    state = run()
    parts = state["pressure_drop_parts_pa"]
    assert sum(parts.values()) == pytest.approx(state["pressure_drop_pa"], rel=1e-12)
    assert all(value > 0 for value in parts.values())


# --- the envelope -----------------------------------------------------------------------------

def test_laminar_flow_is_flagged():
    state = run(flow=0.05)
    assert state["reynolds"] < 100
    assert any("laminar" in warning for warning in state["warnings"])


def test_a_baffle_cut_outside_the_fitted_range_is_flagged():
    wide = ShellBundle(shell_id=0.584, n_tubes=148, tube_od=0.01905, pitch=0.0254,
                       baffle_spacing=0.360, baffle_cut=0.47, bundle_diameter=0.403)
    assert any("baffle cut" in warning for warning in bell_delaware(wide, 10.0, WATER, 2.6, 6)["warnings"])


def test_a_cut_beyond_the_bundle_puts_no_tube_in_the_window():
    # a 15 % cut on this shell puts the cut line outside the bundle: Fc = 1, no window tubes
    shallow = ShellBundle(shell_id=0.584, n_tubes=148, tube_od=0.01905, pitch=0.032,
                          baffle_spacing=0.360, baffle_cut=0.15, bundle_diameter=0.419)
    state = bell_delaware(shallow, 10.0, WATER, 2.6, 6)
    assert state["factors"]["fc"] == pytest.approx(1.0, abs=1e-12)
    assert state["factors"]["jc"] == pytest.approx(1.27, rel=1e-12)


def test_impossible_geometry_raises():
    with pytest.raises(ValueError, match="Baffle cut"):
        bell_delaware(ShellBundle(0.584, 148, 0.01905, 0.0254, 0.36, 0.6), 10.0, WATER, 2.6, 6)
    with pytest.raises(ValueError, match="Pitch"):
        bell_delaware(ShellBundle(0.584, 148, 0.0254, 0.019, 0.36, 0.25), 10.0, WATER, 2.6, 6)
    with pytest.raises(ValueError, match="Bundle diameter"):
        bell_delaware(ShellBundle(0.584, 148, 0.01905, 0.0254, 0.36, 0.25, bundle_diameter=0.7),
                      10.0, WATER, 2.6, 6)
    with pytest.raises(ValueError):
        bell_delaware(DRAWING, -1.0, WATER, 2.6, 6)


def test_kern_is_the_published_correlation():
    state = kern(DRAWING, 10.0, WATER, 2.6, 6)
    de = 4 * (0.866 * 0.0254 ** 2 / 2 - math.pi * 0.01905 ** 2 / 8) / (math.pi * 0.01905 / 2)
    assert state["hydraulic_diameter_m"] == pytest.approx(de, rel=1e-12)
    nusselt = 0.36 * state["reynolds"] ** 0.55 * WATER.prandtl ** (1 / 3)
    assert state["nusselt"] == pytest.approx(nusselt, rel=1e-12)
