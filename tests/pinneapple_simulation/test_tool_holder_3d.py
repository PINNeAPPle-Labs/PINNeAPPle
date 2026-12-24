from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.tool_holder_3d import (
    archive_fields,
    assembly,
    audit_config,
    audit_observations,
)
from pinneapple_simulation.metallurgy.machining_wear import causal_prefix
from pinneapple_simulation.metallurgy.tool_holder_3d import (
    ToolHolderConfig,
    patch_area,
    solve_tool_holder,
    tool_axes,
    tool_observations,
)


def small(**kwargs):
    return ToolHolderConfig(
        cells=4,
        width_cells=4,
        height_cells=4,
        patch_width_cells=1,
        patch_height_cells=1,
        holder_cells=4,
        holder_side_cells=1,
        **kwargs,
    )


def test_real_contact_mesh_and_patch_area():
    c = small()
    ia, ha, iy, iz = tool_axes(c)
    np.testing.assert_allclose(ia[1], ha[1][iy : iy + len(ia[1])])
    np.testing.assert_allclose(ia[2], ha[2][iz : iz + len(ia[2])])
    assert patch_area(c, ia).sum() == pytest.approx(c.contact_area_m2)
    m = assembly(ia, ha)
    assert m.volumes.sum() == pytest.approx(c.thickness_m * c.area_m2 + c.holder_volume_m3)
    assert len(m.cells) == 4 * 4 * 4 + 4 * 6 * 6


def test_ambient_zero_work_and_wear():
    c = small(cycles=2, cut_s=2, idle_s=2, cutting_force_n=0)
    r = solve_tool_holder(c)
    np.testing.assert_allclose(r.insert_temperature_k, c.ambient_k, atol=1e-8)
    np.testing.assert_allclose(r.holder_temperature_k, c.ambient_k, atol=1e-8)
    np.testing.assert_allclose(r.local_wear_depth_m, 0)
    assert not r.threshold_observed.any()


def test_analytic_steady_series_resistance_limit():
    # Uniform surface heating, insulated sides, straight matching cross-section,
    # back-only holder cooling. Long enough to reach the steady exact series solution.
    c = small(
        cycles=1,
        cut_s=250,
        idle_s=0.1,
        step_s=0.5,
        contact_fraction=1,
        holder_width_ratio=1,
        holder_height_ratio=1,
        holder_cooling_back_only=True,
        holder_cooling_w_k=5,
        holder_capacity_j_k=0.1,
        insert_side_film_w_m2_k=0,
        duty_modulation=0,
        load_modulation=0,
        wear_coefficient_ref=0,
        wear_force_gain=0,
    )
    r = solve_tool_holder(c)
    heat = c.cutting_force_n * c.sliding_speed_m_s * c.tool_heat_fraction
    R = (
        c.thickness_m / (c.conductivity_w_m_k * c.area_m2)
        + c.contact_resistance_k_w
        + c.holder_length_m / (c.holder_k_w_m_k * c.area_m2)
        + 1 / c.holder_cooling_w_k
    )
    exact = c.ambient_k + heat / (c.cut_face_film_w_m2_k * c.area_m2 + 1 / R)
    np.testing.assert_allclose(
        r.step_surface_k[np.flatnonzero(r.cutting)[-1]], exact, rtol=1e-5, atol=1e-4
    )


def test_actual_local_wear_censor_and_causal_sensor(tmp_path):
    c = small(cycles=4, cut_s=12, idle_s=9, wear_threshold_m=2e-5)
    r = solve_tool_holder(c)
    assert np.max(r.local_wear_depth_m[-1]) > 0
    assert np.all(np.diff(r.local_wear_depth_m, axis=0) >= 0)
    assert np.max(abs(r.relative_energy_residual)) < 1e-9
    q, target = archive_fields(r, tmp_path / "raw.npz")
    s = tool_observations(r)
    np.savez_compressed(tmp_path / "sensors.npz", **s)
    assert audit_config(tmp_path / "raw.npz", c, q, target) < 1e-8
    cut = s["time_s"][len(s["time_s"]) // 2]
    prefix = causal_prefix(s, cut)
    assert prefix["time_s"].max() <= cut
    assert "wear_depth_m" not in prefix
    assert np.all(prefix["values"][~prefix["observed"]] == 0)
    # Explicit custom config is required for this low-resolution verification.
    with np.load(tmp_path / "raw.npz", allow_pickle=False) as f:
        arrays = dict(f)
    arrays["step_contact_power_w"][2] += 10.0
    np.savez_compressed(tmp_path / "raw.npz", **arrays)
    with pytest.raises(ValueError):
        audit_config(tmp_path / "raw.npz", c, q, target)


def test_default_shape_sensor_replay_rejects_tamper(tmp_path):
    c = ToolHolderConfig(cycles=1, cut_s=2, idle_s=2)
    r = solve_tool_holder(c)
    q, y = archive_fields(r, tmp_path / "native.npz")
    s = tool_observations(r)
    p = tmp_path / "sensors.npz"
    np.savez_compressed(p, **s)
    assert audit_observations(tmp_path / "native.npz", p, {}, dict(cycles=1, cut_s=2, idle_s=2))
    s["values"][0, 0] += 100
    np.savez_compressed(p, **s)
    with pytest.raises(ValueError):
        audit_observations(tmp_path / "native.npz", p, {}, dict(cycles=1, cut_s=2, idle_s=2))


def test_bad_holder_duty():
    for kv in (dict(holder_width_ratio=0.7), dict(duty_modulation=0.9), dict(patch_width_cells=10)):
        with pytest.raises(ValueError):
            replace(ToolHolderConfig(), **kv)
