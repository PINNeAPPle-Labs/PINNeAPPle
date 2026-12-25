"""Gray ordinate transport: collision, exact limit and immutable native data."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.gray_angular_phonon import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.gray_angular_phonon import (
    GrayPhononSlab,
    audit,
    ballistic_exact,
    collision,
    quadrature,
    solve,
    steady_characteristics,
)


def test_conservation_and_local_equilibrium():
    c = GrayPhononSlab()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "recurrence_relative",
                "collision_relative",
                "energy_step_relative",
                "energy_global_relative",
                "antisymmetry_relative",
                "bound_violation_scaled",
            )
        )
        < 1e-8
    )
    assert d["heat_flux_final_mean_w_m2"] > 0
    mu, w = quadrature(c)
    q = np.arange(2 * c.angles).reshape(2, c.angles).astype(float)
    z = collision(q, w, 10.0, c.knudsen)
    np.testing.assert_allclose(q @ w, z @ w, rtol=1e-12)
    assert abs(np.sum(w * mu**2) - 1 / 3) < 1e-14


def test_independent_ballistic_flight_refines():
    c = GrayPhononSlab(scattering=False, flight_time=0.6, max_step_flights=0.0015)
    e = []
    for n in (32, 64, 128):
        a = replace(c, nx=n)
        e.append(ballistic_exact(a, solve(a))["angular_relative_l2"])
    assert e[2] < e[1] < e[0]
    assert e[2] < 0.15


def test_fourier_limit_distinct_steady_solver():
    c = GrayPhononSlab(nx=192)
    vals = []
    for kn in (0.1, 0.05, 0.025):
        d = steady_characteristics(replace(c, knudsen=kn))
        assert d["residual_relative"] < 1e-10
        assert d["flux_nonuniformity_relative"] < 1e-8
        vals.append(d["flux_fourier_ratio"])
    assert 0 < vals[0] < vals[1] < vals[2]
    assert abs(vals[2] - 1) < 0.1


def test_uniform_zero_gradient_and_legacy():
    c = GrayPhononSlab(delta_temperature_k=0.0)
    r = solve(c)
    assert np.array_equal(
        r["angular_temperature_deviation_k"], np.zeros_like(r["angular_temperature_deviation_k"])
    )
    from pinneapple_physics.pde_environment.presets.multidisciplinary import crystal_phonon

    p = crystal_phonon()
    assert p.pde.kind == "phonon_bte_1d_gray"
    with pytest.raises(ValueError):
        solve(replace(c, angles=3))


def test_archive_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "native")
    p = tmp_path / "native/native_fields.npz"
    assert audit_native(p, {}, {}, q, y)["energy_global_relative"] < 1e-10
    with np.load(p, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["wall_flux_w_m2"][1, 0] += 1e7
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError):
        audit_native(p, {}, {}, q, y)
