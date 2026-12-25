"""Independent finite-volume contract, manufactured limit, native data integrity."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.stationary_duct_coupon import (
    audit_native,
    geometry,
    predicted_symmetry,
    simulate_native,
    targets,
)
from pinneapple_simulation.numerical_solvers.stationary_duct_coupon import (
    DuctCouponConfig,
    audit,
    solve,
)


@pytest.fixture(scope="module")
def default():
    c = DuctCouponConfig()
    return c, solve(c)


def test_three_dimensional_coupon(default):
    c, r = default
    assert r["fluid"].shape == (c.nx, c.ny, c.nz)
    assert not r["fluid"][c.nx // 3, c.ny // 2, c.nz // 2]
    assert r["fluid"][c.nx // 3, c.ny // 2, 0]
    assert np.max(np.abs(r["velocity_dimensionless"][..., 2])) > 0
    assert np.max(np.abs(r["velocity_dimensionless"][..., 1])) > 0
    assert np.max(np.abs(r["pressure_dimensionless"][r["fluid"]])) > 0


def test_independent_flux_and_energy(default):
    c, r = default
    d = audit(c, r)
    for key in (
        "continuity_max",
        "momentum_relative",
        "discrete_energy_relative",
        "boundary_face_error",
        "cell_replay_error",
        "pressure_gauge",
        "flux_relative",
    ):
        assert d[key] < 1e-7, key
    assert d["inlet_volume_m3_s"] > 0
    assert d["dissipation_w"] > 0


def test_mirror_symmetry(default):
    c, r = default
    _, y = targets(c, r)
    assert predicted_symmetry(c, y) < 1e-8
    y[0, 1] += 0.001
    assert predicted_symmetry(c, y) > 1e-4


def test_manufactured_duct_refines():
    c = DuctCouponConfig(specimen=False)
    errors = []
    work_errors = []
    # Analytic integral mu * integral(|grad u|^2) for the sinusoidal field.
    exact_work = (
        c.viscosity_pa_s * c.inlet_speed_m_s**2 * c.length_m * np.pi**2 / 4
        * (c.height_m / c.width_m + c.width_m / c.height_m)
    )
    for k in (1, 2, 3):
        cc = replace(c, nx=6 * k, ny=4 * k, nz=4 * k)
        d = audit(cc, solve(cc, manufactured=True), manufactured=True)
        errors.append(d["manufactured_velocity_l2"])
        work_errors.append(abs(d["dissipation_w"] - exact_work) / exact_work)
    assert work_errors[2] < work_errors[1] < work_errors[0]
    assert work_errors[2] < .10
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.02


@pytest.mark.parametrize(
    "changes", [{"inlet_speed_m_s": 0.1}, {"ny": 7}, {"length_m": -1}, {"viscosity_pa_s": 0.0}]
)
def test_out_of_scope_rejected(changes):
    with pytest.raises(ValueError):
        solve(replace(DuctCouponConfig(), **changes))


def test_tamper_flux_detected(default):
    c, r = default
    altered = {k: v.copy() for k, v in r.items()}
    altered["face_x"][1, 0, 0] += 0.1
    d = audit(c, altered)
    assert d["continuity_max"] > 0.1
    assert d["cell_replay_error"] > 0.01


def test_geometry_exact_outward(default):
    c, _ = default
    p, n, g, v, t = geometry(c)
    assert set(g) == {0, 1}
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    assert np.all(v >= 0)
    normal = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert np.all(np.einsum("ij,ij->i", normal, np.repeat(n, 2, axis=0)) > 0)
    assert np.allclose(
        p[g == 1].min(axis=0), np.array([c.length_m / 3, c.height_m / 4, c.width_m / 4])
    )


def test_native_archive_replay(tmp_path, default):
    c, _ = default
    path = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, path, config=c)
    d = audit_native(path / "native_fields.npz", {}, {}, q, y, config=c)
    assert d["momentum_relative"] < 1e-7
    y[0, 0] += 0.0005
    with pytest.raises(ValueError, match="dataset mismatch"):
        audit_native(path / "native_fields.npz", {}, {}, q, y, config=c)
