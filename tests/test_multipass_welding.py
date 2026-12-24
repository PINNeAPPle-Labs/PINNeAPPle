"""Independent heat-source, section return-map and archival tests."""

from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.metallurgy import WeldingConfig, solve_multipass_welding
from pinneapple_simulation.metallurgy.multipass_welding import (
    axes_for,
    section_basis,
    section_step,
    source_weights,
)


def small(**kwargs):
    return replace(
        WeldingConfig(
            nx=8,
            ny=6,
            nz=3,
            cooling_s=30.0,
            mechanical_cool_step_s=2.0,
            electrical_power_w=1800.0,
            speed_m_s=0.01,
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    "params",
    [
        {"passes": 1},
        {"passes": 6},
        {"absorption": 1.2},
        {"nx": 1},
        {"speed_m_s": 0},
        {"interpass_s": -1},
    ],
)
def test_validation(params):
    with pytest.raises(ValueError):
        small(**params)


def test_pub_api():
    import pinneapple as pp

    assert pp.metallurgy.solve_multipass_welding is solve_multipass_welding


def test_source_normalization_and_symmetry():
    c = small()
    axes = axes_for(c)
    w = source_weights(
        axes,
        [c.length_m / 2, c.width_m / 2, c.thickness_m],
        (c.source_sigma_x_m, c.source_sigma_y_m, c.source_sigma_z_m),
    )
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w >= 0)
    np.testing.assert_allclose(w, w[::-1, :, :], atol=1e-14)
    np.testing.assert_allclose(w, w[:, ::-1, :], atol=1e-14)


def test_no_heat_no_stress():
    c = small(electrical_power_w=0)
    r = solve_multipass_welding(c)
    np.testing.assert_array_equal(r.temperature_k, c.ambient_k)
    np.testing.assert_array_equal(r.axial_stress_pa, 0.0)
    np.testing.assert_array_equal(r.accumulated_plastic_strain, 0.0)


def test_independent_energy_pass_timing():
    c = small()
    r = solve_multipass_welding(c)
    dt = np.diff(r.thermal_step_time_s)
    for pass_id in range(c.passes):
        mask = r.thermal_pass_id == pass_id
        assert dt[mask].sum() == pytest.approx(c.pass_duration_s)
        assert dt[mask] @ r.thermal_source_power_w[mask] == pytest.approx(
            c.absorbed_power_w * c.pass_duration_s
        )
    inactive = r.thermal_pass_id < 0
    assert dt[inactive].sum() == pytest.approx(c.interpass_s + c.cooling_s)
    assert np.all(r.thermal_source_power_w[inactive] == 0)
    cap = (
        c.density_kg_m3
        * c.cp_j_kg_k
        * c.length_m
        * c.width_m
        * c.thickness_m
        / (c.nx * c.ny * c.nz)
    )
    E = cap * r.temperature_k.sum(axis=(1, 2, 3))
    assert E[-1] == pytest.approx(
        E[0] + dt @ (r.thermal_source_power_w - r.thermal_boundary_power_w.sum(axis=1)), rel=1e-11
    )
    assert r.peak_native_temperature_k > c.ambient_k


def test_free_uniform_thermal_expansion_and_plastic_loading():
    c = small()
    B = section_basis(c)
    T = np.full((1, len(B)), 1200.0)
    old = np.zeros_like(T)
    s, ep, acc, b = section_step(c, B, T, old, old, np.zeros((1, 3)))
    np.testing.assert_allclose(s, 0.0, atol=1e-3)
    T[0, len(B) // 2] = 1600.0
    s, ep, acc, b = section_step(c, B, T, ep, acc, b)
    assert acc.max() > 0
    np.testing.assert_allclose(s @ B, 0.0, atol=1.0)
    s2, ep2, acc2, _ = section_step(c, B, np.full_like(T, c.ambient_k), ep, acc, b)
    assert np.max(np.abs(s2)) > 0
    assert np.all(acc2 >= acc)
    np.testing.assert_allclose(s2 @ B, 0.0, atol=1.0)


def test_temporal_refinement():
    c = small(cooling_s=5.0, thermal_max_step_s=0.2)
    runs = [solve_multipass_welding(replace(c, thermal_max_step_s=dt)) for dt in (0.2, 0.1, 0.025)]
    e = [np.linalg.norm(r.temperature_k[-1] - runs[-1].temperature_k[-1]) for r in runs[:2]]
    assert 0 < e[1] < e[0]


def test_native_archive_and_tampering(tmp_path):
    from examples.industrial_lpm.multipass_welding import audit_native, native_fields

    g = {"length_m": 0.18, "width_m": 0.08, "thickness_m": 0.008}
    o = {"cooling_s": 15.0, "electrical_power_w": 2000.0, "speed_m_s": 0.01}
    _, q, t = native_fields(g, o, tmp_path / "case")
    path = tmp_path / "case/native_fields.npz"
    heat, section = audit_native(path, g, o, q, t)
    assert heat < 1e-9 and section < 1e-9
    with np.load(path, allow_pickle=False) as d:
        data = dict(d)
    data["thermal_source_power_w"][0] += 10.0
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="source"):
        audit_native(path, g, o, q, t)
    data["thermal_source_power_w"][0] -= 10.0
    data["plastic_strain"][-1, 0, 0, 0] += 0.1
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="plastic"):
        audit_native(path, g, o, q, t)
