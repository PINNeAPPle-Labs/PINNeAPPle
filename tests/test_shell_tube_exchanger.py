import math

import pytest

from pinneapple_systems.process_components.shell_tube_exchanger import ShellTubeSpec, Stream, rate

DRAWING = ShellTubeSpec(
    n_tubes=148, tube_od=0.01905, tube_wall=0.00165, tube_length=2.6, shell_od=0.600,
    shell_wall=0.008, pitch=0.0254, baffle_spacing=0.360, baffle_cut=0.25, n_baffles=6,
    layout="triangular", passes_tube=2, passes_shell=1, wall_k=16.0, bundle_diameter=0.403)

HOT = Stream("water", 90.0, 8.0)
COLD = Stream("water", 30.0, 10.0)

ONE_PASS_COUNTERFLOW = ShellTubeSpec(
    n_tubes=20, tube_od=0.01905, tube_wall=0.00165, tube_length=2.0, shell_od=0.300,
    shell_wall=0.006, pitch=0.0254, baffle_spacing=0.300, baffle_cut=0.25, n_baffles=5,
    layout="triangular", passes_tube=1, passes_shell=1, wall_k=16.0, bundle_diameter=0.270)


def test_counterflow_matches_the_closed_form_effectiveness():
    result = rate(ONE_PASS_COUNTERFLOW, HOT, COLD, cells=401, property_model="fixed")
    c_hot = HOT.mass_flow * 4185.0
    c_cold = COLD.mass_flow * 4185.0
    c_min, c_max = min(c_hot, c_cold), max(c_hot, c_cold)
    cr = c_min / c_max
    ntu = result["ua_w_k"] / c_min
    expected = (1 - math.exp(-ntu * (1 - cr))) / (1 - cr * math.exp(-ntu * (1 - cr)))
    expected_duty = expected * c_min * (HOT.inlet_c - COLD.inlet_c)
    assert result["effectiveness"] == pytest.approx(expected, rel=2e-3)
    assert result["duty_w"] == pytest.approx(expected_duty, rel=2e-3)


def test_the_two_sides_close_the_energy_balance():
    result = rate(DRAWING, HOT, COLD, cells=81)
    assert result["checks"]["energy_balance_rel"] < 1e-10
    assert result["checks"]["transported_vs_enthalpy_rel"] < 1e-10
    # and, less exactly, the duty a hand calculation gives with a side-averaged cp
    assert abs(result["duty_w"] - _enthalpy(HOT, result["hot_out_c"])) / result["duty_w"] < 5e-3
    assert abs(result["duty_w"] - _enthalpy(COLD, result["cold_out_c"])) / result["duty_w"] < 5e-3


def test_the_answer_stops_moving_when_the_cells_refine():
    coarse = rate(DRAWING, HOT, COLD, cells=41)["duty_w"]
    fine = rate(DRAWING, HOT, COLD, cells=161)["duty_w"]
    finer = rate(DRAWING, HOT, COLD, cells=321)["duty_w"]
    assert abs(fine - coarse) / fine < 0.01
    assert abs(finer - fine) / finer < 0.003


def test_lumped_ua_lmtd_closes_to_a_few_parts_in_a_thousand():
    result = rate(DRAWING, HOT, COLD, cells=161)
    assert result["checks"]["ua_lmtd_closure_rel"] < 0.01


def test_local_properties_move_the_answer_from_the_constant_property_rating():
    local = rate(DRAWING, HOT, COLD, cells=81)
    fixed = rate(DRAWING, HOT, COLD, cells=81, property_model="fixed")
    assert abs(local["duty_w"] / fixed["duty_w"] - 1.0) > 0.005
    assert local["properties"]["hot_mean"]["temperature_c"] != 60.0


def test_kern_shell_side_is_reproducible_through_the_same_solver():
    legacy = rate(DRAWING, HOT, COLD, cells=81, shell_method="kern", property_model="fixed")
    assert legacy["shell_side"]["method"].startswith("Kern")
    assert legacy["shell_side"]["h_w_m2k"] > 0
    modern = rate(DRAWING, HOT, COLD, cells=81)
    assert modern["shell_side"]["h_mean_w_m2k"] < legacy["shell_side"]["h_w_m2k"]


def test_tube_side_numbers_follow_the_pass_arrangement():
    one_pass = ShellTubeSpec(**{**DRAWING.__dict__, "passes_tube": 1})
    single = rate(one_pass, HOT, COLD, cells=61)
    double = rate(DRAWING, HOT, COLD, cells=61)
    assert double["tube_side"]["per_pass_tubes"] == 74
    assert single["tube_side"]["per_pass_tubes"] == 148
    assert double["tube_side"]["velocity_m_s"] == pytest.approx(2 * single["tube_side"]["velocity_m_s"], rel=5e-3)
    assert double["tube_side"]["pressure_drop_pa"] > 1.5 * single["tube_side"]["pressure_drop_pa"]


def test_two_tube_passes_apply_the_f_correction():
    result = rate(DRAWING, HOT, COLD, cells=61)
    assert 0.8 < result["f_correction"] < 1.0
    single = rate(ShellTubeSpec(**{**DRAWING.__dict__, "passes_tube": 1}), HOT, COLD, cells=61)
    assert single["f_correction"] == 1.0


def test_the_profile_is_monotonic_and_the_local_conductance_adds_up():
    result = rate(DRAWING, HOT, COLD, cells=61)
    profile = result["profile"]
    assert all(a >= b for a, b in zip(profile["hot_c"], profile["hot_c"][1:], strict=False))
    # the cold stream is stored against the index: it enters where the hot stream leaves
    assert all(a >= b for a, b in zip(profile["cold_c"], profile["cold_c"][1:], strict=False))
    assert sum(profile["ua_local_w_k"]) * result["f_correction"] == pytest.approx(result["ua_w_k"], rel=0.05)


def test_invalid_scenarios_are_refused():
    with pytest.raises(ValueError, match="hotter"):
        rate(DRAWING, Stream("water", 20.0, 8.0), COLD, cells=21)
    laminar = rate(DRAWING, Stream("water", 90.0, 0.2), COLD, cells=21)
    assert laminar["tube_side"]["reynolds"] < 2300
    assert laminar["tube_side"]["regime"] == "laminar"
    with pytest.raises(ValueError, match="Unknown shell method"):
        rate(DRAWING, HOT, COLD, cells=21, shell_method="delaware-ish")
    with pytest.raises(ValueError, match="Fouling"):
        rate(DRAWING, Stream("water", 90.0, 8.0, fouling=-1.0), COLD, cells=21)


def test_fouling_takes_duty_away():
    clean = rate(DRAWING, HOT, COLD, cells=61)
    dirty = rate(DRAWING, Stream("water", 90.0, 8.0, fouling=2e-4), Stream("water", 30.0, 10.0, fouling=2e-4), cells=61)
    assert dirty["duty_w"] < clean["duty_w"]


def _enthalpy(stream, outlet_c):
    from pinneapple_systems.process_components.fluid_properties import mean_properties
    mean = mean_properties(stream.fluid, stream.inlet_c, outlet_c, samples=51)
    return abs(stream.mass_flow * mean.cp_j_kgk * (stream.inlet_c - outlet_c))
