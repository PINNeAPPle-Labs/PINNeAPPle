"""Local rotating shallow-water independent controls and archive integrity."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.atmospheric_channel import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.atmospheric_channel import (
    AtmosphericChannel,
    analytical_control,
    audit,
    initial,
    rotate,
    solve,
)


def test_rest_exact_and_legacy_untouched():
    c = AtmosphericChannel(initial="rest", height_amplitude_m=0.0)
    r = solve(c)
    assert np.array_equal(r["state"][0], r["state"][-1])
    assert analytical_control(c, r) == {"height_error_scaled": 0.0, "velocity_error_scaled": 0.0}
    from pinneapple_physics.pde_environment.presets.multidisciplinary import climate_atmosphere_2d

    spec = climate_atmosphere_2d()
    assert spec.pde.kind == "shallow_water_2d"
    assert spec.domain_bounds["x"] == (0.0, 360.0)


def test_native_ledger_and_rotation():
    c = AtmosphericChannel()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "mass_relative",
                "momentum_step_relative",
                "recurrence_relative",
                "wall_mass_flux_max",
            )
        )
        < 1e-9
    )
    assert d["cfl_max"] < 0.45
    assert d["energy_growth_relative"] < 0.01
    assert d["energy_retained_fraction"] > 0.9
    a = initial(replace(c, initial="geostrophic"))
    b = rotate(a, np.pi / 2)
    np.testing.assert_allclose(b[..., 2], -a[..., 1])
    np.testing.assert_allclose(np.sum(b[..., 1:] ** 2, axis=-1), np.sum(a[..., 1:] ** 2, axis=-1))


def test_independent_linear_wave_refines():
    c = AtmosphericChannel(initial="travel", height_amplitude_m=0.01, coriolis_s=0.0, max_dt_s=15.0)
    e = []
    for n in (16, 32, 64):
        a = replace(c, nx=n, ny=n // 2)
        d = analytical_control(a, solve(a))
        e.append(d["height_error_scaled"])
    assert e[2] < e[1] < e[0]
    assert e[2] < 0.02


def test_geostrophic_limit_and_invalid_scope():
    c = AtmosphericChannel(initial="geostrophic", height_amplitude_m=1.0)
    assert analytical_control(c, solve(c))["velocity_error_scaled"] < 0.02
    with pytest.raises(ValueError):
        solve(replace(c, coriolis_s=0.0))
    with pytest.raises(ValueError):
        solve(replace(c, height_amplitude_m=1e4))


def test_native_archive_tamper_and_predictions(tmp_path):
    g = {}
    o = {}
    _, _, q, y = simulate_native(g, o, tmp_path / "native")
    p = tmp_path / "native/native_fields.npz"
    assert audit_native(p, g, o, q, y)["mass_relative"] < 1e-9
    assert predicted_ledger(AtmosphericChannel(), y)["mass_anomaly_scaled"] < 1e-10
    with np.load(p, allow_pickle=False) as a:
        arrays = {k: a[k] for k in a.files}
    arrays["state"][3, 0, 0, 0] += 1
    np.savez_compressed(p, **arrays)
    with pytest.raises(ValueError):
        audit_native(p, g, o, q, y)


def test_uniform_time_audit_for_nonbinary_report_length():
    c = AtmosphericChannel(end_s=4373.123)
    r = solve(c)
    assert audit(c, r)["recurrence_relative"] == 0.0
    r["t"][2] += 0.01
    with pytest.raises(ValueError, match="uniform time"):
        audit(c, r)
