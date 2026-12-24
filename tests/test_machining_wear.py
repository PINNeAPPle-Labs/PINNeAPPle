"""Independent analytical, conservation, refinement and causality tests."""

from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.metallurgy import (
    MachiningWearConfig,
    causal_prefix,
    solve_machining_wear,
    synthetic_observations,
)


def small(**kwargs):
    return replace(
        MachiningWearConfig(cells=6, cycles=2, cut_s=5.0, idle_s=3.0, step_s=0.25), **kwargs
    )


@pytest.mark.parametrize(
    "params",
    [
        {"cells": 1},
        {"cycles": 0},
        {"step_s": 0},
        {"tool_heat_fraction": 1.2},
        {"wear_coefficient_ref": -1},
        {"contact_fraction": 0},
    ],
)
def test_validation(params):
    with pytest.raises(ValueError):
        small(**params)


def test_public_api():
    import pinneapple as pp

    assert pp.metallurgy.solve_machining_wear is solve_machining_wear


def test_no_load_thermal_and_wear_zero():
    c = small(cutting_force_n=0)
    r = solve_machining_wear(c)
    np.testing.assert_allclose(r.insert_temperature_k, c.ambient_k, rtol=0, atol=1e-9)
    np.testing.assert_allclose(r.holder_temperature_k, c.ambient_k, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(r.wear_depth_m, 0.0)
    assert r.threshold_time_s is None


def test_exact_isothermal_archard_and_threshold():
    c = small(
        tool_heat_fraction=0.0, wear_force_gain=0.0, activation_j_mol=0.0, wear_threshold_m=1e-7
    )
    r = solve_machining_wear(c)
    dt = np.diff(r.time_s)
    rate = (
        c.wear_coefficient_ref
        * c.normal_force_ratio
        * c.cutting_force_n
        * c.sliding_speed_m_s
        / (c.hardness_pa * c.contact_area_m2)
    )
    np.testing.assert_allclose(
        r.wear_depth_m, np.r_[0.0, np.cumsum(dt * r.cutting * rate)], rtol=1e-12, atol=1e-14
    )
    assert r.threshold_time_s == pytest.approx(c.wear_threshold_m / rate)
    assert not r.diagnostics()["right_censored"]
    np.testing.assert_allclose(r.insert_temperature_k, c.ambient_k, atol=1e-8)


def test_adiabatic_storage_and_cycle_power():
    c = small(
        holder_cooling_w_k=0.0,
        insert_side_film_w_m2_k=0.0,
        cut_face_film_w_m2_k=0.0,
        idle_face_film_w_m2_k=0.0,
        wear_force_gain=0.0,
    )
    r = solve_machining_wear(c)
    E = (
        c.capacity_j_m3_k * c.area_m2 * c.thickness_m / c.cells * r.insert_temperature_k.sum(axis=1)
        + c.holder_capacity_j_k * r.holder_temperature_k
    )
    expected = c.tool_heat_fraction * c.cutting_force_n * c.sliding_speed_m_s * c.cycles * c.cut_s
    assert E[-1] - E[0] == pytest.approx(expected, rel=1e-10)
    assert not np.any(r.step_heat_out_w)
    assert np.diff(r.time_s)[r.cutting].sum() == pytest.approx(c.cycles * c.cut_s)
    assert np.all(r.step_wear_velocity_m_s[~r.cutting] == 0.0)


def test_independent_energy_and_monotone_wear():
    c = small()
    r = solve_machining_wear(c)
    E = (
        c.capacity_j_m3_k * c.area_m2 * c.thickness_m / c.cells * r.insert_temperature_k.sum(axis=1)
        + c.holder_capacity_j_k * r.holder_temperature_k
    )
    dt = np.diff(r.time_s)
    np.testing.assert_allclose(
        E - E[0],
        np.r_[0.0, np.cumsum(dt * (r.step_tool_heat_w - r.step_heat_out_w.sum(axis=1)))],
        rtol=1e-9,
        atol=1e-7,
    )
    assert np.all(np.diff(r.wear_depth_m) >= 0.0)
    assert np.all(r.step_tool_heat_w <= r.step_cut_power_w + 1e-12)


def test_time_refinement():
    c = small(cycles=3)
    runs = [solve_machining_wear(replace(c, step_s=s)) for s in (0.5, 0.25, 0.0625)]
    errors = [
        np.linalg.norm(x.insert_temperature_k[-1] - runs[-1].insert_temperature_k[-1])
        for x in runs[:2]
    ]
    assert 0 < errors[1] < errors[0]


def test_spatial_refinement():
    c = small(cycles=3, step_s=0.1)
    runs = [solve_machining_wear(replace(c, cells=n)) for n in (4, 8, 16)]
    fine = runs[-1].insert_temperature_k[-1]
    err = [
        np.sqrt(
            np.mean(
                (x.insert_temperature_k[-1] - fine.reshape(x.config.cells, -1).mean(axis=1)) ** 2
            )
        )
        for x in runs[:2]
    ]
    assert 0 < err[1] < err[0]


def test_causal_observations():
    r = solve_machining_wear(small())
    a = synthetic_observations(r, seed=39, missing_probability=0.4)
    b = synthetic_observations(r, seed=39, missing_probability=0.4)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert not np.all(a["observed"])
    assert np.all(a["values"][~a["observed"]] == 0.0)
    cutoff = a["time_s"][3]
    prefix = causal_prefix(a, cutoff)
    assert prefix["time_s"].max() == cutoff
    assert set(prefix) == {"time_s", "channels", "values", "observed", "cutting", "cycle_index"}
    a["values"][4:] = 123456.0
    np.testing.assert_array_equal(prefix["values"], causal_prefix(a, cutoff)["values"])


def test_native_audit_and_tamper(tmp_path):
    from examples.industrial_lpm.machining_wear import audit_native, native_fields

    g = {"thickness_m": 0.006, "width_m": 0.012, "height_m": 0.009}
    o = {"cut_s": 2.0, "idle_s": 2.0}
    _, q, t = native_fields(g, o, tmp_path / "native")
    p = tmp_path / "native/native_fields.npz"
    assert audit_native(p, g, o, q, t) < 1e-9
    with np.load(p, allow_pickle=False) as d:
        a = dict(d)
    a["step_wear_velocity_m_s"][-1] += 1e-4
    np.savez_compressed(p, **a)
    with pytest.raises(ValueError, match="wear recurrence"):
        audit_native(p, g, o, q, t)
    a["step_wear_velocity_m_s"][-1] -= 1e-4
    np.savez_compressed(p, **a)
    sensor = tmp_path / "native/synthetic_observations.npz"
    with np.load(sensor, allow_pickle=False) as d:
        s = dict(d)
    s["values"][0, 0] += 100.0
    np.savez_compressed(sensor, **s)
    with pytest.raises(ValueError, match="observation"):
        audit_native(p, g, o, q, t)
