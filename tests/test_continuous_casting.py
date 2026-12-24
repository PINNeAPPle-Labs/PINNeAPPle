"""Independent analytical, conservation, refinement and archive checks."""

from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.metallurgy import CastingConfig, solve_continuous_casting
from pinneapple_simulation.metallurgy.continuous_casting import (
    phase_from_temperature,
    specific_enthalpy,
    temperature_from_enthalpy,
    zone_overlap,
)


def small(**kwargs):
    return replace(CastingConfig(nx=4, ny=4, nz=8, duration_s=10.0, snapshots=3), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nx": 1},
        {"solidus_k": 1900},
        {"speed_m_s": -1},
        {"mould_film_w_m2_k": -1},
        {"mould_end_fraction": 0.8},
        {"latent_heat_j_kg": 0},
        {"width_m": float("nan")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        small(**kwargs)


def test_api_and_enthalpy_inverse():
    import pinneapple as pp

    assert pp.metallurgy.solve_continuous_casting is solve_continuous_casting
    c = small()
    t = np.array([500.0, c.solidus_k, (c.solidus_k + c.liquidus_k) / 2, c.liquidus_k, 2000.0])
    np.testing.assert_allclose(phase_from_temperature(c, t), [0.0, 0.0, 0.5, 1.0, 1.0])
    expected = c.heat_capacity_j_kg_k * t + c.latent_heat_j_kg * np.array([0.0, 0.0, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(specific_enthalpy(c, t), expected)
    np.testing.assert_allclose(temperature_from_enthalpy(c, expected), t)
    assert expected[3] - expected[1] == pytest.approx(
        c.heat_capacity_j_kg_k * (t[3] - t[1]) + c.latent_heat_j_kg
    )


def test_uniform_no_cooling():
    c = small(mould_film_w_m2_k=0.0, spray_film_w_m2_k=0.0, downstream_film_w_m2_k=0.0)
    r = solve_continuous_casting(c)
    np.testing.assert_allclose(r.temperature_k, c.inlet_temperature_k, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        r.cumulative_advective_in_j, r.cumulative_advective_out_j, rtol=0, atol=1e-6
    )
    assert np.all(r.cumulative_wall_heat_out_j == 0)


def test_one_step_advective_inlet_exact():
    c = small(
        duration_s=0.01,
        snapshots=2,
        max_step_s=0.01,
        initial_temperature_k=1600.0,
        mould_film_w_m2_k=0.0,
        spray_film_w_m2_k=0.0,
        downstream_film_w_m2_k=0.0,
    )
    r = solve_continuous_casting(c)
    assert r.steps == 1
    initial = c.heat_capacity_j_kg_k * c.initial_temperature_k
    inlet = c.heat_capacity_j_kg_k * c.inlet_temperature_k + c.latent_heat_j_kg
    expected = np.full((c.nx, c.ny, c.nz), initial)
    expected[:, :, 0] += 0.01 * c.speed_m_s / (c.length_m / c.nz) * (inlet - initial)
    np.testing.assert_allclose(r.enthalpy_j_kg[-1], expected, rtol=0, atol=1e-8)
    assert r.cumulative_advective_out_j[-1] == pytest.approx(
        0.01 * c.density_kg_m3 * c.speed_m_s * c.width_m * c.thickness_m * initial
    )


def test_one_step_corner_robin_exact_with_zone_boundary_crossing():
    c = small(
        nx=3,
        ny=3,
        nz=3,
        duration_s=0.01,
        max_step_s=0.01,
        snapshots=2,
        speed_m_s=0.0,
        mould_end_fraction=0.2,
        secondary_end_fraction=0.7,
    )
    r = solve_continuous_casting(c)
    assert r.steps == 1
    dx, dy, dz = c.width_m / c.nx, c.thickness_m / c.ny, c.length_m / c.nz
    # First cell spans 0..L/3, including 60% mould and 40% spray.
    p = 0.0
    for fraction, h, tc in zip([0.6, 0.4], c.film_coefficients[:2], c.coolants[:2], strict=True):
        p += (
            fraction
            * dz
            * (
                (dy / (1 / h + dx / (2 * c.conductivity_w_m_k)))
                + (dx / (1 / h + dy / (2 * c.conductivity_w_m_k)))
            )
            * (c.initial_temperature_k - tc)
        )
    mass = c.density_kg_m3 * dx * dy * dz
    expected = (
        c.heat_capacity_j_kg_k * c.initial_temperature_k + c.latent_heat_j_kg - 0.01 * p / mass
    )
    assert r.enthalpy_j_kg[-1, 0, 0, 0] == pytest.approx(expected, rel=1e-14)
    np.testing.assert_allclose(zone_overlap(c, r.axes_m[2]).sum(axis=-1), 1.0)
    np.testing.assert_allclose(r.temperature_k[-1], r.temperature_k[-1, ::-1, :, :], atol=1e-10)
    np.testing.assert_allclose(r.temperature_k[-1], r.temperature_k[-1, :, ::-1, :], atol=1e-10)


def test_latent_heat_delays_cooling_and_independent_energy_balance():
    c = small(nx=8, ny=8, nz=20, duration_s=100.0, snapshots=5)
    r = solve_continuous_casting(c)
    less = solve_continuous_casting(replace(c, latent_heat_j_kg=1000.0))
    assert r.temperature_k[-1].mean() > less.temperature_k[-1].mean()
    assert np.min(r.liquid_fraction[-1]) < 0.1 and np.max(r.liquid_fraction[-1]) > 0.9
    assert r.temperature_k.min() >= min(c.coolants)
    E = (
        c.density_kg_m3
        * c.cell_volume_m3
        * (c.heat_capacity_j_kg_k * r.temperature_k + c.latent_heat_j_kg * r.liquid_fraction).sum(
            axis=(1, 2, 3)
        )
    )
    dt = np.diff(r.step_time_s)
    total = E[0] + np.sum(
        dt
        * (
            r.advective_heat_rate_w[:, 0]
            - r.advective_heat_rate_w[:, 1]
            - r.face_heat_rate_w.sum(axis=1)
        )
    )
    assert E[-1] == pytest.approx(total, rel=1e-12)
    assert np.max(np.abs(r.relative_residual)) < 1e-10
    assert np.all(r.cumulative_wall_heat_out_j[-1] > 0)


def test_time_refinement():
    c = small(duration_s=25.0, snapshots=2)
    runs = [solve_continuous_casting(replace(c, max_step_s=dt)) for dt in (0.8, 0.4, 0.1)]
    e = [np.linalg.norm(r.temperature_k[-1] - runs[-1].temperature_k[-1]) for r in runs[:2]]
    assert 0 < e[1] < e[0]


def test_spatial_refinement():
    c = small(duration_s=35.0, snapshots=2, max_step_s=0.1)
    runs = [solve_continuous_casting(replace(c, nx=n, ny=n, nz=2 * n)) for n in (4, 8, 16)]
    fine = runs[-1].enthalpy_j_kg[-1]
    errors = []
    for r in runs[:2]:
        n = r.config.nx
        block = 16 // n
        reference = fine.reshape(n, block, n, block, 2 * n, block).mean(axis=(1, 3, 5))
        errors.append(np.sqrt(np.mean((r.enthalpy_j_kg[-1] - reference) ** 2)))
    assert 0 < errors[1] < errors[0]


def test_native_archive_and_tampering(tmp_path):
    from examples.industrial_lpm.continuous_casting import audit_native_energy, native_fields

    g = {"width_m": 0.16, "thickness_m": 0.12, "length_m": 2.5}
    o = {"duration_s": 5.0, "inlet_temperature_k": 1810.0}
    folder = tmp_path / "case"
    mesh, q, t = native_fields(g, o, folder)
    assert q.shape == (1280, 3) and t.shape == (1280, 2)
    np.testing.assert_allclose(mesh.nodes[mesh.cells].mean(axis=1), q)
    path = folder / "native_fields.npz"
    assert audit_native_energy(path, g, o, q, t) < 1e-9
    with np.load(path, allow_pickle=False) as d:
        arrays = dict(d)
    arrays["cumulative_wall_heat_out_j"][-1, 0] += 100.0
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="boundary energy"):
        audit_native_energy(path, g, o, q, t)
    arrays["cumulative_wall_heat_out_j"][-1, 0] -= 100.0
    arrays["side_temperature_sum_x_k"][0, 0] += 1.0
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="boundary powers"):
        audit_native_energy(path, g, o, q, t)
