from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.graded_casting import archive_fields, audit_config
from pinneapple_simulation.metallurgy.continuous_casting import (
    CastingConfig,
    solve_continuous_casting,
)
from pinneapple_simulation.metallurgy.graded_casting import (
    GradedCastingConfig,
    solve_graded_casting,
)


def test_uniform_legacy_limit():
    c = CastingConfig(nx=4, ny=4, nz=8, duration_s=5, snapshots=4, max_step_s=0.1)
    d = GradedCastingConfig(
        **vars(c), transverse_grading=0, transverse_film_variation=0, axial_film_variation=0
    )
    a, b = solve_continuous_casting(c), solve_graded_casting(d)
    np.testing.assert_allclose(a.enthalpy_j_kg, b.enthalpy_j_kg, rtol=2e-14)
    np.testing.assert_allclose(
        a.cumulative_wall_heat_out_j, b.cumulative_wall_heat_out_j, rtol=1e-13
    )


def test_graded_volumes_and_equilibrium_closed_case():
    c = GradedCastingConfig(
        nx=6,
        ny=8,
        nz=10,
        duration_s=4,
        snapshots=3,
        speed_m_s=0,
        mould_film_w_m2_k=0,
        spray_film_w_m2_k=0,
        downstream_film_w_m2_k=0,
        initial_temperature_k=1735,
        inlet_temperature_k=1735,
    )
    a = solve_graded_casting(c)
    assert a.cell_volumes_m3.sum() == pytest.approx(c.width_m * c.thickness_m * c.length_m)
    assert np.diff(a.axes_m[0])[0] < np.diff(a.axes_m[0])[c.nx // 2]
    np.testing.assert_allclose(a.temperature_k, 1735.0)
    np.testing.assert_allclose(a.liquid_fraction, 0.5)
    np.testing.assert_allclose(a.total_energy_j, a.total_energy_j[0])


def test_nonuniform_one_step_wall_flux_independent():
    c = GradedCastingConfig(
        nx=4, ny=4, nz=4, duration_s=0.01, snapshots=2, max_step_s=0.01, speed_m_s=0
    )
    a = solve_graded_casting(c)
    assert a.steps == 1
    total = np.zeros(3)
    x, y, z = a.axes_m
    bounds = c.length_m * np.array([0, c.mould_end_fraction, c.secondary_end_fraction, 1])
    for normal, transverse in ((x, y), (y, x)):
        dn = np.diff(normal)[0]
        for lo, hi in zip(transverse[:-1], transverse[1:], strict=True):
            uu = (
                np.array(
                    [
                        0.5 * (lo + hi) - (hi - lo) / (2 * np.sqrt(3)),
                        0.5 * (lo + hi) + (hi - lo) / (2 * np.sqrt(3)),
                    ]
                )
                / transverse[-1]
            )
            transverse_mean = np.mean(1 + c.transverse_film_variation * (6 * uu * (1 - uu) - 1))
            for j in range(c.nz):
                for i in range(3):
                    seg_lo = max(z[j], bounds[i])
                    seg_hi = min(z[j + 1], bounds[i + 1])
                    if seg_hi <= seg_lo:
                        continue
                    fraction = ((seg_lo + seg_hi) / 2 - bounds[i]) / (bounds[i + 1] - bounds[i])
                    film = (
                        c.film_coefficients[i]
                        * transverse_mean
                        * (1 + c.axial_film_variation * (1 - 2 * fraction))
                    )
                    total[i] += (
                        2
                        * (seg_hi - seg_lo)
                        * (hi - lo)
                        / (1 / film + dn / (2 * c.conductivity_w_m_k))
                        * (c.initial_temperature_k - c.coolants[i])
                    )
    np.testing.assert_allclose(a.face_heat_rate_w[0], total, rtol=2e-14)


def test_phase_energy_archive_and_tamper(tmp_path):
    c = GradedCastingConfig(nx=6, ny=6, nz=12, duration_s=20, snapshots=4)
    r = solve_graded_casting(c)
    assert 0 < r.solid_mass_fraction[-1] < 1
    assert np.max(np.abs(r.relative_residual)) < 1e-12
    query = r.coordinates_m.reshape(-1, 3)
    targets = np.column_stack((r.temperature_k[-1].ravel(), r.liquid_fraction[-1].ravel()))
    p = tmp_path / "raw.npz"
    archive_fields(r, p, query, targets)
    assert audit_config(p, c, query, targets) < 1e-12
    with np.load(p, allow_pickle=False) as d:
        arrays = dict(d)
    arrays["x_lo_k"][2, 0, 0] += 40
    np.savez_compressed(p, **arrays)
    with pytest.raises(ValueError):
        audit_config(p, c, query, targets)
    archive_fields(r, p, query, targets)
    with np.load(p, allow_pickle=False) as d:
        arrays = dict(d)
    arrays["liquid_fraction"][1, 0, 0, 0] = 0.9999
    np.savez_compressed(p, **arrays)
    with pytest.raises(ValueError):
        audit_config(p, c, query, targets)


def test_configuration_rejects_unsafe_variation():
    c = GradedCastingConfig()
    for values in (
        dict(transverse_grading=1),
        dict(axial_film_variation=-0.2),
        dict(transverse_film_variation=1),
    ):
        with pytest.raises(ValueError):
            replace(c, **values)
