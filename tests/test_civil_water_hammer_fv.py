from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_water_hammer import (
    analytic_first_wave,
    audit_native,
    make,
    simulate_native,
    surface_samples,
)
from pinneapple_simulation.numerical_solvers.civil_water_hammer_fv import (
    CivilWaterHammerConfig,
    audit,
    centreline,
    solve,
)


def test_civil_native_ledger_geometry_and_valve():
    c = replace(CivilWaterHammerConfig(), cells=64, max_dt_s=0.025, duration_s=12.0)
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "mass_relative",
                "momentum_relative",
                "global_acoustic_energy_relative",
                "characteristic_relative",
                "valve_relative",
            )
        )
        < 1e-8
    )
    assert d["min_pressure_abs_pa"] > c.vapor_pa + c.pressure_margin_pa
    assert d["final_valve_flow_m3_s"] == 0.0
    assert d["friction_perturbation_loss_j"] >= 0 and d["numerical_riemann_loss_j"] >= 0
    s = np.linspace(0, c.length_m, 2001)
    p = centreline(c, s)
    assert np.isclose(np.linalg.norm(np.diff(p, axis=0), axis=1).sum(), c.length_m, rtol=1e-6)
    surface, normal, tri = surface_samples(c)
    assert surface.shape == (384, 3) and np.allclose(np.linalg.norm(normal, axis=1), 1)
    assert tri.max() < len(surface)


def test_small_amplitude_analytic_characteristic_refinement():
    c = CivilWaterHammerConfig()
    base = replace(
        c,
        initial_velocity_m_s=0.035,
        friction_factor=0.0,
        closure_time_s=0.28,
        duration_s=1.3 * c.length_m / c.wave_speed_m_s,
        max_dt_s=0.002,
    )
    scores = []
    for n in (64, 128, 256):
        g = replace(base, cells=n)
        r = solve(g)
        audit(g, r)
        scores.append(analytic_first_wave(g, r))
    assert scores[-1]["relative_trace_l2"] < scores[0]["relative_trace_l2"]
    assert scores[-1]["arrival_error_s"] < scores[0]["arrival_error_s"]
    assert scores[-1]["boundary_delta_relative_error"] < 1e-9
    assert scores[-1]["analytic_joukowsky_delta_pa"] < 1e5


def test_archive_tamper_and_unsupported_pressure(tmp_path):
    c = replace(CivilWaterHammerConfig(), cells=64, max_dt_s=0.025, duration_s=12.0)
    _, _, q, y = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, {}, {}, q, y, config=c)["mass_relative"] < 1e-8
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    a["face_flow_m3_s"][4, 12] += 0.001
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, y, config=c)
    with pytest.raises(ValueError, match="Single-liquid pressure envelope"):
        solve(replace(c, pressure_margin_pa=2e6))


def test_factory():
    p, _ = make("civil_water_main_transient", "unused")
    assert p.name == "civil_water_main_transient"
    with pytest.raises(ValueError):
        CivilWaterHammerConfig(cells=2)
