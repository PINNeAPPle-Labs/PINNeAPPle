"""Finite CPU thermal assembly: energy, independent planar limit and tamper."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.cpu_package_cooldown import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.cpu_package_cooldown import (
    CPUCooldown,
    audit,
    slab_limit,
    solve,
)


def test_native_cpu_geometry_energy_contact():
    c = CPUCooldown()
    r = solve(c)
    d = audit(c, r)
    assert len(set(r["material_id"])) == 6
    assert (
        max(
            d[k]
            for k in (
                "local_residual_relative",
                "energy_residual_relative",
                "energy_step_relative",
                "volume_relative",
            )
        )
        < 1e-8
    )
    assert d["peak_contact_jump_k"] > 0
    assert d["peak_die_rise_k"] > d["final_die_rise_k"] > 0
    assert d["ambient_j"] > 0
    assert np.all(r["temperature_rise_k"] >= -1e-8)


def test_planar_series_limit_refines():
    c = CPUCooldown(slab_control=True)
    e = [slab_limit(replace(c, refinement=n))["relative_l2"] for n in (1, 2, 3)]
    assert e[2] < e[1] < e[0]
    assert e[2] < 1e-3


def test_insulated_independent_energy_and_zero_source():
    c = CPUCooldown(film_fin_w_m2k=0.0, film_package_w_m2k=0.0)
    r = solve(c)
    exact = np.r_[0, np.cumsum(r["power_w"] * np.diff(r["time_s"]))]
    np.testing.assert_allclose(
        r["temperature_rise_k"] @ r["capacity_j_k"], exact, rtol=1e-9, atol=1e-8
    )
    r0 = solve(replace(c, power_w=0.0))
    assert np.array_equal(r0["temperature_rise_k"], np.zeros_like(r0["temperature_rise_k"]))


def test_legacy_api_and_invalid_geometry():
    from pinneapple_physics.pde_environment.presets.engineering import cpu_heatsink_thermal

    p = cpu_heatsink_thermal()
    assert p.name == "cpu_heatsink_thermal"
    assert p.pde.kind == "heat_equation_steady"
    with pytest.raises(ValueError):
        solve(CPUCooldown(die_m=0.05))


def test_archive_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "native")
    path = tmp_path / "native/native_fields.npz"
    assert audit_native(path, {}, {}, q, y)["volume_relative"] < 1e-8
    assert predicted_ledger(CPUCooldown(), y)["end_exceeds_peak_scaled"] == 0
    with np.load(path, allow_pickle=False) as a:
        saved = {k: a[k] for k in a.files}
    saved["edge_flux_w"][1, 0] += 1.0
    np.savez_compressed(path, **saved)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, y)
