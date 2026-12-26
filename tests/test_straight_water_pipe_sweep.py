from pinneapple_physics.closed_form.pipe_flow_sweep import sweep_straight_water_pipe
import pytest


def run(**kwargs):
    return sweep_straight_water_pipe(diameter_mm=(20, 80), flow_m3h=(.1, .5),
                                     length_m=40, roughness_um=0, **kwargs)


def test_full_grid_and_regime_boundaries():
    result = run(objective="minimum_pressure_drop")
    assert len(result["rows"]) == result["requested_count"] == 25
    assert result["computed_count"] == 20 and result["not_run_count"] == 5
    assert result["failed_count"] == 0 and result["decision"] == "REVIEW"
    assert result["grid_candidate"]["pressure_drop_pa"] == pytest.approx(1.10745, rel=1e-5)
    rows = {(x["diameter_mm"], x["flow_m3h"]): x for x in result["rows"]}
    assert rows[20, .5]["regime"] == "turbulent"
    assert rows[20, .5]["pressure_drop_pa"] == pytest.approx(6232.656, rel=1e-5)
    assert rows[80, .5]["regime"] == "laminar"
    assert rows[80, .5]["pressure_drop_pa"] == pytest.approx(5.53727, rel=1e-5)
    for row in result["rows"]:
        if row["status"] == "not_run":
            assert row["regime"] == "transitional" and row["pressure_drop_pa"] is None
        else:
            assert row["reference_relative_residual"] <= 1e-10
    assert result["evidence"]["experimental_validation"] == "NOT_RUN"


def test_no_invented_objective_and_bad_input_rejected():
    assert run()["grid_candidate"] is None
    with pytest.raises(ValueError):
        run(objective="optimize")
    with pytest.raises(ValueError):
        run(diameter_samples=22)
    with pytest.raises(ValueError):
        sweep_straight_water_pipe(diameter_mm=(80, 20), flow_m3h=(.1, .5),
                                   length_m=40, roughness_um=0)
