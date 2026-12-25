"""Civil agricultural contact law, independent quadrature and signed work tests."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_agricultural_soil_bin import (
    audit_native,
    geometry,
    predicted_ledger,
    simulate_native,
    target_fields,
)
from pinneapple_simulation.numerical_solvers.civil_agricultural_soil_bin import (
    SoilBinConfig,
    audit,
    contact,
    solve,
)


@pytest.fixture(scope="module")
def native():
    c = SoilBinConfig()
    return c, solve(c)


def test_actual_contact_extent(native):
    c, r = native
    tf, tm, tr, t, y, area, front = contact(c)
    assert r["pressure_pa"].shape == (2 * c.n_angle, c.n_width)
    assert np.all(t > tr) and np.all(t < tf)
    assert np.isclose(area.sum(), c.radius_m * c.width_m * (tf - tr))
    assert np.allclose(r["pressure_pa"], r["pressure_pa"][:, 0:1])
    assert np.max(r["pressure_pa"]) > 0
    assert np.all(r["shear_displacement_m"] >= 0)
    assert np.all(r["shear_pa"] >= 0)
    assert np.all(r["shear_pa"] <= r["shear_cap_pa"])


def test_native_constitutive_and_work(native):
    c, r = native
    d = audit(c, r)
    for key in (
        "power_relative",
        "constitutive_relative",
        "shear_displacement_replay_m",
        "tangential_velocity_replay_m_s",
        "local_replay_relative",
        "global_replay_relative",
        "pressure_negativity_pa",
        "shear_cap_violation_pa",
        "negative_shear_power_w",
    ):
        assert d[key] < 1e-8, key
    assert d["vertical_reaction_n"] > 0
    assert d["shear_power_w"] >= 0
    assert d["adaptive_force_scaled_l2"] < 1e-3
    assert d["front_normal_analytic_relative"] < 1e-3


def test_angular_and_width_integration():
    c = SoilBinConfig()
    errors = []
    analytic = []
    for n in (10, 20, 40):
        cc = replace(c, n_angle=n)
        d = audit(cc, solve(cc))
        errors.append(d["adaptive_force_scaled_l2"])
        analytic.append(d["front_normal_analytic_relative"])
    assert errors[2] < errors[1] < errors[0]
    assert analytic[2] < analytic[1] < analytic[0]
    r = solve(c)
    finer = solve(replace(c, n_width=10))
    assert np.allclose(r["global"], finer["global"], rtol=1e-12)


def test_zero_slip_not_fabricated_zero_force():
    c = replace(SoilBinConfig(), slip=0.0)
    r = solve(c)
    d = audit(c, r)
    assert np.max(r["shear_pa"]) > 0
    assert abs(d["horizontal_reaction_n"]) > 1e-6
    assert d["power_relative"] < 1e-8


@pytest.mark.parametrize(
    "changes",
    [
        {"slip": 0.8},
        {"rotation_rad_s": 5.0},
        {"sinkage_fraction": 0.5},
        {"n_angle": 1},
        {"radius_m": 1.0},
    ],
)
def test_scope_rejected(changes):
    with pytest.raises(ValueError):
        solve(replace(SoilBinConfig(), **changes))


def test_tamper_stress_detected(native):
    c, r = native
    altered = {k: v.copy() for k, v in r.items()}
    altered["pressure_pa"][0, 0] = -1000.0
    d = audit(c, altered)
    assert d["pressure_negativity_pa"] == 1000.0
    assert d["constitutive_relative"] > 0.01
    assert d["local_replay_relative"] > 0.01


def test_predicted_ledger(native):
    c, r = native
    _, y = target_fields(c, r)
    assert max(predicted_ledger(c, y).values()) < 1e-8
    y[0, 0] = -1000.0
    y[0, 3] += 100.0
    d = predicted_ledger(c, y)
    assert d["pressure_negativity_relative"] > 0.01
    assert d["resultant_constancy_relative"] > 0.01


def test_initial_geometry_and_archive(tmp_path, native):
    c, r = native
    x, n, g, t = geometry(c)
    assert x[:, 2].min() >= -1e-12
    assert np.isclose(x[:, 2].max(), 2 * c.radius_m)
    normal = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    assert np.all(np.einsum("ij,ij->i", normal, n[t].mean(axis=1)) > 0)
    folder = tmp_path / "case"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    d = audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["power_relative"] < 1e-8
    with np.load(folder / "geometry.npz", allow_pickle=False) as a:
        assert np.allclose(
            a["vertices_m"][:, 2] - a["actual_prescribed_sinkage_vertices_m"][:, 2],
            c.radius_m * c.sinkage_fraction,
        )
    y[0, 0] += 100.0
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
