"""Idealized transient beta-plane vorticity, signed transport and energy checks."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.transient_beta_plane_gyre import (
    audit_native,
    predicted_ledger,
    simulate_native,
    targets,
)
from pinneapple_physics.pde_environment.presets.multidisciplinary import climate_ocean_gyre
from pinneapple_simulation.numerical_solvers.transient_beta_plane_gyre import (
    TransientGyreConfig,
    audit,
    exact_manufactured,
    grid,
    mode,
    operators,
    solve,
)


@pytest.fixture(scope="module")
def native():
    c = TransientGyreConfig(nx=33, ny=17, n_steps=20)
    return c, solve(c)


def test_skew_beta_and_positive_energy():
    c = TransientGyreConfig(nx=17, ny=13)
    K, D = operators(c)
    q = np.random.default_rng(9).normal(size=K.shape[0])
    assert np.max(abs((K - K.T).toarray())) == 0
    assert np.max(abs((D + D.T).toarray())) == 0
    assert q @ K @ q > 0
    assert abs(q @ D @ q) < 1e-10


def test_actual_native_transport_and_energy(native):
    c, r = native
    assert r["psi_dimensionless"].shape == (c.n_steps + 1, c.nx, c.ny)
    assert r["vorticity_interior_s_inv"].shape == (c.n_steps + 1, c.nx - 2, c.ny - 2)
    assert r["u_face_m_s"].shape == (c.n_steps + 1, c.nx, c.ny - 1)
    assert r["v_face_m_s"].shape == (c.n_steps + 1, c.nx - 1, c.ny)
    assert np.array_equal(r["psi_dimensionless"][0], c.initial_amplitude * mode(c))
    assert np.all(r["forcing_mid_dimensionless"][c.n_steps // 2 :] == 0)
    d = audit(c, r)
    for key in (
        "boundary_psi_relative",
        "native_field_replay_relative",
        "transport_divergence_scaled",
        "wall_normal_velocity_scaled",
        "vorticity_equation_relative",
        "circulation_step_relative",
        "circulation_global_relative",
        "energy_step_relative",
        "energy_global_relative",
        "beta_work_relative",
    ):
        assert d[key] < 1e-8, key
    assert d["friction_dissipation_j"] > 0


def test_manufactured_mode_space_refines():
    errors = []
    for nx, ny in ((17, 13), (33, 17), (65, 33)):
        c = TransientGyreConfig(nx=nx, ny=ny, n_steps=80)
        d = audit(c, solve(c, manufactured=True), manufactured=True)
        errors.append(d["manufactured_relative_l2"])
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.02


def test_manufactured_beta_zero():
    c = TransientGyreConfig(beta_m_inv_s_inv=0.0, nx=65, ny=33, n_steps=80)
    r = solve(c, manufactured=True)
    exact = exact_manufactured(c)
    assert np.linalg.norm(r["psi_dimensionless"] - exact) / np.linalg.norm(exact) < 0.005


def test_native_time_refinement():
    c = TransientGyreConfig(nx=33, ny=17, n_steps=160)
    ref = solve(c)["psi_dimensionless"]
    errors = []
    for n in (20, 40, 80):
        u = solve(replace(c, n_steps=n))["psi_dimensionless"]
        rr = ref[:: 160 // n]
        errors.append(np.linalg.norm(u - rr) / np.linalg.norm(rr))
    assert errors[2] < errors[1] < errors[0]


def test_unforced_shutdown_energy_decay(native):
    c, r = native
    _, _, _, dx, dy = grid(c)
    p = r["psi_dimensionless"]
    E = (
        0.5
        * dx
        * dy
        * (
            np.sum(np.diff(p, axis=1) ** 2, axis=(1, 2)) / dx**2
            + np.sum(np.diff(p, axis=2) ** 2, axis=(1, 2)) / dy**2
        )
    )
    assert np.all(np.diff(E[c.n_steps // 2 :]) < 0)
    exact = np.exp(-c.friction_s_inv * c.duration_days * 86400)
    assert abs(E[-1] / E[c.n_steps // 2] - exact) < 0.01


@pytest.mark.parametrize(
    "changes",
    [{"friction_s_inv": 0.0}, {"n_steps": 7}, {"width_m": -1.0}, {"beta_m_inv_s_inv": 1e-7}],
)
def test_invalid_scope(changes):
    with pytest.raises(ValueError):
        solve(replace(TransientGyreConfig(), **changes))


def test_native_transport_tamper(native):
    c, r = native
    altered = {k: v.copy() for k, v in r.items()}
    altered["u_face_m_s"][1, 2, 2] += 0.01
    d = audit(c, altered)
    assert d["native_field_replay_relative"] > 0.001
    assert d["transport_divergence_scaled"] > 0.001


def test_learned_wall_and_archive(tmp_path, native):
    c, r = native
    _, y = targets(c, r)
    d = predicted_ledger(c, y)
    assert d["wall_psi_scaled"] == 0
    assert d["shutdown_energy_decay_relative"] < 0.01
    folder = tmp_path / "case"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)["energy_global_relative"]
        < 1e-8
    )
    y[0, 0] += 1e5
    assert predicted_ledger(c, y)["wall_psi_scaled"] > 0.01
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_steady_stommel_contract_preserved():
    spec = climate_ocean_gyre()
    assert spec.pde.kind == "stommel_gyre_2d"
    assert spec.solver_spec["method"] == "stommel_fitted_fd"
    assert spec.coords == ("x", "y")
