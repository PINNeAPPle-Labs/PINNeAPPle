from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.pump_meridional import (
    audit_native,
    make,
    revolved_geometry,
    simulate_native,
    straight_reference,
)
from pinneapple_simulation.numerical_solvers.pump_meridional import (
    PumpMeridionalConfig,
    audit,
    solve,
)


def test_native_mixed_pump_flow_and_head():
    c = PumpMeridionalConfig(axial_cells=24, cross_cells=6)
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "local_mass_relative",
                "section_flux_relative",
                "mixed_stationarity_relative",
                "mechanical_head_identity_relative",
                "section_head_identity_relative",
            )
        )
        < 1e-8
    )
    assert d["single_phase_screen_valid"] and np.isclose(d["outlet_flow_m3_s"], c.flow_m3_s)
    assert d["flow_weighted_prescribed_head_rise_m"] > 0
    p, n, tri, group = revolved_geometry(r["nodes_zr_m"], r["grid"])
    assert (
        np.allclose(np.linalg.norm(n, axis=1), 1.0) and len(p) == len(group) and tri.max() < len(p)
    )
    assert set(group) == {0, 1, 2, 3}


def test_straight_annular_potential_limit_refines():
    base = replace(PumpMeridionalConfig(), straight_only=True, omega_rad_s=0.0, internal_loss_k=0.0)
    e = []
    for a, b in ((24, 6), (48, 12), (96, 24)):
        c = replace(base, axial_cells=a, cross_cells=b)
        r = solve(c)
        audit(c, r)
        e.append(straight_reference(c, r))
    assert e[-1]["relative_velocity_l2"] < e[0]["relative_velocity_l2"]
    assert e[-1]["analytic_pressure_rmse_pa"] < e[0]["analytic_pressure_rmse_pa"]


def test_native_tamper_and_failed_screen(tmp_path):
    c = PumpMeridionalConfig(axial_cells=24, cross_cells=6)
    _, _, q, t = simulate_native({}, {}, tmp_path / "native", config=c)
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, {}, {}, q, t, config=c)["local_mass_relative"] < 1e-8
    with np.load(path, allow_pickle=False) as z:
        r = {k: z[k] for k in z.files}
    r["edge_volume_flux_m3_s"][5] += 0.002
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError):
        audit_native(path, {}, {}, q, t, config=c)
    # Deliberately invalid single-phase test fixture, must not yield LPM labels.
    invalid = replace(c, water_temp_c=85.0, altitude_m=2500.0, suction_lift_m=6.5)
    with pytest.raises(ValueError, match="Vapor-pressure onset"):
        simulate_native({}, {}, tmp_path / "invalid", config=invalid)
    assert (tmp_path / "invalid" / "rejected_pressure_screen.npz").exists()
    assert not (tmp_path / "invalid" / "native_fields.npz").exists()


def test_factory():
    p, _ = make("civil_pump_meridional_npsh", "unused")
    assert p.name == "civil_pump_meridional_npsh"
