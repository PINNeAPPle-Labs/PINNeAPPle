"""Independent transient 3D rectangular duct and legacy-contract tests."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.transient_rectangular_duct import (
    audit_native,
    predicted_ledger,
    simulate_native,
    surfaces,
    targets,
)
from pinneapple_physics.pde_environment.presets.cfd import channel_flow_3d
from pinneapple_simulation.numerical_solvers.civil_stationary_flow_distributor import (
    rectangular_duct_limit,
)
from pinneapple_simulation.numerical_solvers.transient_rectangular_duct import (
    TransientDuctConfig,
    audit,
    exact_transient,
    solve,
)


@pytest.fixture(scope="module")
def native():
    c = TransientDuctConfig(n_steps=16)
    return c, solve(c)


def test_native_true_3d_and_event_states(native):
    c, r = native
    v = r["velocity_dimensionless"]
    assert v.shape == (c.n_steps + 1, c.nx, c.ny, c.nz, 3)
    assert r["pressure_mid_dimensionless"].shape == (c.n_steps, c.nx, c.ny, c.nz)
    assert np.all(v[0] == 0.0)
    assert np.max(v[c.n_steps // 4, ..., 0]) > 0.0
    assert np.max(v[-1, ..., 0]) < np.max(v[c.n_steps // 2, ..., 0])
    assert np.array_equal(r["pressure_level_mid"][: c.n_steps // 4], np.ones(c.n_steps // 4))
    assert np.all(r["pressure_level_mid"][c.n_steps // 2 :] == 0)
    assert r["time_s"][-1] == c.duration_s


def test_native_energy_and_flux(native):
    c, r = native
    d = audit(c, r)
    for key in (
        "momentum_relative",
        "continuity_max",
        "wall_face_error",
        "cell_replay_error",
        "global_flux_relative",
        "energy_step_relative",
        "energy_global_relative",
    ):
        assert d[key] < 1e-7, key
    assert d["pressure_work_j"] > 0
    assert d["viscous_dissipation_j"] > 0
    assert d["final_kinetic_j"] > 0
    assert d["transverse_velocity_max"] < 1e-8
    assert d["axial_developed_difference"] < 1e-8
    assert d["exact_series_check"] < 0.001


def test_spatial_fourier_refinement():
    errors = []
    for n in (1, 2, 3):
        c = TransientDuctConfig(nx=6 * n, ny=6 * n, nz=4 * n, n_steps=32)
        d = audit(c, solve(c))
        errors.append(d["exact_velocity_l2"])
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.05


def test_time_refinement_at_fixed_mesh():
    c = TransientDuctConfig(nx=6, ny=6, nz=4, n_steps=64)
    ref = solve(c)["velocity_dimensionless"]
    errors = []
    for k in (8, 16, 32):
        r = solve(replace(c, n_steps=k))["velocity_dimensionless"]
        sub = ref[:: 64 // k]
        errors.append(np.linalg.norm(r - sub) / np.linalg.norm(sub))
    assert errors[2] < errors[1] < errors[0]


def test_independent_fourier_steady_limit():
    c = TransientDuctConfig(duration_s=5.0, n_steps=32)
    _, flow = exact_transient(c, modes=101)
    ref = rectangular_duct_limit(c.base())
    assert abs(flow[c.n_steps // 4] - ref) / ref < 0.01


def test_pressure_traction_active_field(native):
    c, r = native
    x = r["coordinates_dimensionless"][..., 0]
    p = r["pressure_mid_dimensionless"][0]
    assert np.max(abs(p - (1 - x))) < 1e-8


@pytest.mark.parametrize(
    "changes",
    [{"n_steps": 7}, {"duration_s": 0}, {"inlet_pressure_pa": 10.0}, {"step_fraction": 2.0}],
)
def test_invalid_scope(changes):
    with pytest.raises(ValueError):
        solve(replace(TransientDuctConfig(), **changes))


def test_native_faces_tamper(native):
    c, r = native
    bad = {k: v.copy() for k, v in r.items()}
    bad["face_x"][3, 2, 2, 2] += 0.1
    d = audit(c, bad)
    assert d["continuity_max"] > 0.1
    assert d["cell_replay_error"] > 0.01
    assert d["momentum_relative"] > 1e-5


def test_learned_snapshot_ledger(native):
    c, r = native
    _, y = targets(c, r)
    d = predicted_ledger(c, y)
    assert max(d.values()) < 1e-8
    y[0, 0] += 0.001
    assert predicted_ledger(c, y)["section_flux_relative"] > 0.1


def test_native_surface_and_archive(tmp_path, native):
    c, _ = native
    x, n, g, v, t = surfaces(c)
    assert set(g) == {0, 1, 2}
    normal = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert np.all(np.einsum("ij,ij->i", normal, np.repeat(n, 2, axis=0)) > 0)
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)["energy_global_relative"]
        < 1e-7
    )
    y[0, 0] += 0.001
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)


def test_legacy_outlet_contracts_preserved():
    legacy = channel_flow_3d()
    natural = channel_flow_3d(outlet="natural_traction")
    fixed = channel_flow_3d(outlet="fixed_pressure")
    assert legacy.meta["outlet_contract"] == "legacy_pressure_gradient"
    assert natural.solver_spec["name"] == "rectangular_duct_fem"
    assert fixed.solver_spec["name"] == "rectangular_duct_openfoam"
