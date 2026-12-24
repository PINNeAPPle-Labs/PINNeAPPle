"""Independent pressure/phase balance, inversion and no leakage tests."""

from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.oilfield.history_match import (
    HistoryMatchConfig,
    evaluate_history,
    fit_history,
    observation_values,
    simulate_history,
    split_observations,
    synthetic_observations,
)


@pytest.mark.parametrize(
    "kwargs", [{"nx": 2}, {"ny": 1}, {"porosity": 0}, {"cfl": 1.2}, {"calibration_reports": 12}]
)
def test_config(kwargs):
    with pytest.raises(ValueError):
        replace(HistoryMatchConfig(), **kwargs)


def test_pressure_scale_invariance_and_phase_conservation():
    c = HistoryMatchConfig()
    a = simulate_history(c, np.log([0.8, 3.0]))
    b = simulate_history(c, np.log([1.6, 3.0]))
    np.testing.assert_allclose(a.saturation, b.saturation, rtol=0, atol=1e-11)
    np.testing.assert_allclose(
        a.pressure_pa - c.reference_pressure_pa,
        2 * (b.pressure_pa - c.reference_pressure_pa),
        rtol=1e-9,
        atol=1e-7,
    )
    delta = (a.saturation.sum(axis=(1, 2)) - a.saturation[0].sum()) * c.pore_volume_cell
    np.testing.assert_allclose(delta, a.water_in_m3 - a.water_out_m3, rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(-delta + a.oil_out_m3, 0.0, rtol=0, atol=1e-7)
    np.testing.assert_allclose(a.water_in_m3, a.water_out_m3 + a.oil_out_m3, rtol=1e-10, atol=1e-7)
    assert a.saturation.min() >= 0 and a.saturation.max() <= 1
    assert a.max_relative_pressure_residual < 1e-9


def test_independent_step_rate_and_production():
    c = HistoryMatchConfig()
    r = simulate_history(c)
    dt = np.diff(r.step_time_s)
    assert (dt @ r.step_rate_m3_s) == pytest.approx(r.water_in_m3[-1], rel=1e-10)
    sw = r.step_producer_sw
    fw = (sw * sw / c.water_viscosity_pa_s) / (
        sw * sw / c.water_viscosity_pa_s + (1 - sw) ** 2 / c.oil_viscosity_pa_s
    )
    assert dt @ (fw * r.step_rate_m3_s) == pytest.approx(r.water_out_m3[-1], rel=1e-10)
    assert observation_values(r).shape == (c.reports + 1, 5)


def test_calibration_horizon_prefix_exact():
    c = HistoryMatchConfig()
    full = simulate_history(c)
    early = simulate_history(c, n_reports=c.calibration_reports)
    np.testing.assert_array_equal(full.saturation[: c.calibration_reports + 1], early.saturation)
    np.testing.assert_array_equal(full.pressure_pa[: c.calibration_reports + 1], early.pressure_pa)
    assert early.time_s[-1] < full.time_s[-1]


def test_time_refinement():
    c = HistoryMatchConfig()
    runs = [simulate_history(replace(c, cfl=v)) for v in (0.7, 0.35, 0.15)]
    errors = [np.linalg.norm(r.saturation[-1] - runs[-1].saturation[-1]) for r in runs[:2]]
    assert 0 < errors[1] < errors[0]


def test_history_match_no_leak_and_heldout():
    c = HistoryMatchConfig()
    truth_x = np.log([1.4, 5.0])
    r = simulate_history(c, truth_x)
    obs = synthetic_observations(r, seed=17)
    cal, hold = split_observations(obs, c.calibration_reports)
    with pytest.raises(ValueError, match="calibration"):
        fit_history(c, obs)
    f = fit_history(c, cal, starts=2, max_nfev=24)
    assert f["jacobian_rank"] == 2
    assert f["holdout_used_for_selection"] is False
    np.testing.assert_allclose(f["physical_estimate"], [1.4, 5.0], rtol=0.12)
    frozen = f["log_estimate"].copy()
    _, _, metrics = evaluate_history(c, frozen, cal, hold)
    assert metrics["heldout_rmse"] < metrics["baseline_heldout_rmse"]
    assert metrics["heldout_rmse"] < 2.0
    assert f["log_estimate"] == frozen
    hold.values[:] += 100.0
    _, _, changed = evaluate_history(c, frozen, cal, hold)
    assert changed["heldout_rmse"] > metrics["heldout_rmse"] and f["log_estimate"] == frozen


def test_archive_audit_tamper(tmp_path):
    from examples.industrial_lpm.history_match import audit_native, native_fields

    g = {"length_m": 300.0, "width_m": 180.0, "thickness_m": 8.0}
    o = {"base_permeability_scale": 1.4, "channel_contrast": 5.0, "rate_m3_s": 0.022}
    _, q, t = native_fields(g, o, tmp_path / "case")
    path = tmp_path / "case/native_fields.npz"
    assert audit_native(path, g, o, q, t) < 1e-8
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    a["step_water_out_m3_s"][0] += 0.001
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError, match="production"):
        audit_native(path, g, o, q, t)
    a["step_water_out_m3_s"][0] -= 0.001
    a["report_face_flux_m3_s"][-1, 0] += 0.001
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError, match="Darcy"):
        audit_native(path, g, o, q, t)
