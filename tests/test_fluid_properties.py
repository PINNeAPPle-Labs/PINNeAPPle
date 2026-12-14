import pytest

from pinneapple_systems.process_components.fluid_properties import (
    fluid_names,
    fluid_properties,
    mean_properties,
    tabular_fluid,
)

# Published values, Cengel A-9 / Incropera A.6 (saturated liquid water)
TABLE = {
    20.0: (998.2, 4.18e3, 1.002e-3, 0.598),
    60.0: (983.2, 4.185e3, 4.66e-4, 0.651),
    90.0: (965.3, 4.205e3, 3.15e-4, 0.673),
}


@pytest.mark.parametrize("temperature", [20.0, 60.0, 90.0])
def test_water_matches_the_published_table(temperature):
    expected = TABLE[temperature]
    got = fluid_properties("water", temperature)
    assert got.density_kg_m3 == pytest.approx(expected[0], rel=2e-3)
    assert got.cp_j_kgk == pytest.approx(expected[1], rel=2e-3)
    assert got.viscosity_pa_s == pytest.approx(expected[2], rel=3e-2)
    assert got.conductivity_w_mk == pytest.approx(expected[3], rel=5e-3)


def test_prandtl_is_consistent_with_the_other_four():
    got = fluid_properties("water", 47.5)
    assert got.prandtl == pytest.approx(got.viscosity_pa_s * got.cp_j_kgk / got.conductivity_w_mk)


def test_interpolation_lands_between_the_rows_every_5_degc():
    mid = fluid_properties("water", 62.5)
    lo, hi = fluid_properties("water", 60.0), fluid_properties("water", 65.0)
    assert lo.viscosity_pa_s > mid.viscosity_pa_s > hi.viscosity_pa_s
    assert mid.viscosity_pa_s == pytest.approx(0.5 * (lo.viscosity_pa_s + hi.viscosity_pa_s), rel=1e-12)


def test_viscosity_of_water_rises_by_44_per_cent_when_the_stream_cools_to_62():
    # the reason the constant-property rating was wrong: this is not a small correction
    cold, hot = fluid_properties("water", 62.0), fluid_properties("water", 90.0)
    assert cold.viscosity_pa_s / hot.viscosity_pa_s == pytest.approx(1.44, abs=0.03)


def test_outside_the_range_raises_instead_of_extrapolating():
    with pytest.raises(ValueError, match="tabulated"):
        fluid_properties("water", 200.0)
    with pytest.raises(ValueError, match="tabulated"):
        fluid_properties("oil", -40.0)


def test_unknown_fluid_raises():
    with pytest.raises(ValueError, match="Unknown fluid"):
        fluid_properties("mercury", 20.0)


def test_the_three_service_fluids_are_tabulated():
    assert fluid_names() == ["meg30", "oil", "water"]
    for name in fluid_names():
        assert fluid_properties(name, 40.0).source


def test_brine_is_viscous_and_the_oil_viscosity_collapses_with_temperature():
    brine = fluid_properties("meg30", 40.0)
    assert brine.viscosity_pa_s > 1.5 * fluid_properties("water", 40.0).viscosity_pa_s
    oil_20, oil_80 = fluid_properties("oil", 20.0), fluid_properties("oil", 80.0)
    assert oil_20.viscosity_pa_s / oil_80.viscosity_pa_s > 20


def test_mean_properties_sit_between_the_ends():
    mean = mean_properties("water", 30.0, 90.0)
    assert 30.0 < mean.temperature_c < 90.0
    assert fluid_properties("water", 90.0).density_kg_m3 < mean.density_kg_m3 < \
        fluid_properties("water", 30.0).density_kg_m3


def test_a_caller_supplied_fluid_uses_the_same_interpolation():
    rows = [(0.0, 1000.0, 4000.0, 1.0e-3, 0.5), (100.0, 900.0, 4200.0, 5.0e-4, 0.6)]
    got = tabular_fluid("syrup", 50.0, rows, "in-house table, 2026")
    assert got.density_kg_m3 == pytest.approx(950.0)
    assert got.viscosity_pa_s == pytest.approx(7.5e-4)
    with pytest.raises(ValueError, match="At least two"):
        tabular_fluid("syrup", 10.0, rows[:1], "in-house")
