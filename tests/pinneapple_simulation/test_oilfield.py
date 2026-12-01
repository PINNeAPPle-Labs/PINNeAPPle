"""Independent regression tests for the illustrative oil-field model."""
import math
import pytest

from pinneapple_simulation.oilfield import (
    OilField, Well, assess_esp, compare_intervention, demo_field, run_timeline,
)


def test_initial_rates_and_conservation():
    field = demo_field()
    state = field.simulate(0)
    assert len(state.wells) == 5
    assert state.liquid_stb_day == pytest.approx(sum(w.initial_liquid_stb_day for w in field.wells))
    assert state.oil_stb_day + state.water_stb_day == pytest.approx(state.liquid_stb_day)
    assert state.oil_stb_day == pytest.approx(0.96 * state.liquid_stb_day)


def test_decline_and_watercut_limits():
    field = demo_field()
    states = run_timeline(field)
    assert len(states) == 181
    assert states[0].year == 0
    assert states[-1].year == 15
    assert states[-1].liquid_stb_day < states[0].liquid_stb_day
    assert all(0 <= w.water_cut <= 0.92 for s in states for w in s.wells)
    for s in states:
        assert s.oil_stb_day + s.water_stb_day == pytest.approx(s.liquid_stb_day)


def test_exponential_decline_in_absence_of_waterfront():
    field = OilField([Well("P", 0, 0, 100, decline_per_year=0.12, flood_arrival_year=20)])
    assert field.simulate(3).liquid_stb_day == pytest.approx(100 * math.exp(-0.36))


def test_esp_alert_and_intervention_are_not_ai_forecasts():
    assert assess_esp("P-04", 7.2).status == "alert"
    assert assess_esp("P-04", 6.0).status == "normal"
    result = compare_intervention(demo_field(), 7, "P-04")
    assert result["derated_oil_stb_day"] <= result["baseline_oil_stb_day"]
    assert "no failure-time forecast" in result["note"]


@pytest.mark.parametrize("year", [-1, float("nan"), float("inf")])
def test_invalid_time(year):
    with pytest.raises(ValueError):
        demo_field().simulate(year)


def test_reject_invalid_multipliers_and_wells():
    f = demo_field()
    with pytest.raises(ValueError):
        f.simulate(1, multipliers={"missing": 0.2})
    with pytest.raises(ValueError):
        f.simulate(1, multipliers={"P-01": 1.5})
    with pytest.raises(ValueError):
        compare_intervention(f, 3, "I-01")
    with pytest.raises(ValueError):
        OilField([Well("A", 0, 0, 10), Well("A", 1, 1, 20)])
