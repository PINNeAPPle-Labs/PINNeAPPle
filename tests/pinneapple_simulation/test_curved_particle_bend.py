"""Actual physical reference and native target integrity checks."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.curved_particle_bend import audit_native, simulate_native
from examples.industrial_lpm.curved_particle_bend_convergence import straight_limit
from pinneapple_simulation.numerical_solvers.curved_particle_bend import (
    CurvedBendConfig,
    audit,
    carrier,
    solve,
    surface,
)


@pytest.fixture(scope="module")
def reference():
    c = CurvedBendConfig(particle_count=256)
    return c, solve(c)


def test_native_ledger(reference):
    c, r = reference
    d = audit(c, r)
    assert 0 < d["deposition_fraction"] < 1
    assert d["exit_fraction"] > 0
    assert d["unresolved_fraction"] == 0
    assert d["pressure_drop_pa"] > 0
    assert (
        max(
            d[k]
            for k in (
                "flow_relative",
                "pressure_work_relative",
                "weak_relative",
                "wall_event_relative",
                "parcel_mass_relative",
            )
        )
        < 1e-8
    )


def test_true_wall_area(reference):
    c, _ = reference
    _, _, area, vertices, tri, _ = surface(c)
    a = c.diameter_m / 2
    R = c.radius_ratio * c.diameter_m
    assert area.sum() == pytest.approx(2 * np.pi * a * R * np.deg2rad(c.bend_angle_deg))
    assert len(tri) == 2 * len(area)
    assert len(vertices) == (c.arc_cells + 1) * c.theta_cells


def test_straight_poiseuille_refinement():
    coarse = straight_limit(CurvedBendConfig(radial_cells=5, theta_cells=20))
    fine = straight_limit(CurvedBendConfig(radial_cells=20, theta_cells=80))
    assert fine["gradient_relative"] < coarse["gradient_relative"]
    assert fine["gradient_relative"] < 0.01
    assert fine["velocity_relative_l2"] < 0.01


def test_pressure_scales_viscosity():
    c = CurvedBendConfig()
    _, _, _, u, G, _ = carrier(c)
    _, _, _, u2, G2, _ = carrier(replace(c, liquid_viscosity_pa_s=2 * c.liquid_viscosity_pa_s))
    assert np.allclose(u, u2)
    assert G2 == pytest.approx(2 * G)


@pytest.mark.parametrize(
    "key",
    ["pressure_loss_pa", "contact_mass_flux_kg_m2_s", "impact_power_w_m2", "parcel_mass_rate_kg_s"],
)
def test_tamper(reference, key):
    c, r = reference
    bad = {k: v.copy() for k, v in r.items()}
    bad[key].flat[0] += 1.0
    with pytest.raises(ValueError):
        audit(c, bad)


def test_scope_reject():
    with pytest.raises(ValueError, match="low Reynolds"):
        carrier(replace(CurvedBendConfig(), mean_velocity_m_s=10.0))


def test_archive(tmp_path):
    c = CurvedBendConfig(particle_count=128)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    p = tmp_path / "case" / "native_fields.npz"
    assert audit_native(p, {}, {}, q, y, config=c)["flow_relative"] < 1e-8
    y[0, 0] += 1
    with pytest.raises(ValueError, match="target/query"):
        audit_native(p, {}, {}, q, y, config=c)
