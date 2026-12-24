"""Conservative fixed-wall Burgers ledger and public compatibility paths."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.burgers_fixed_wall import (
    audit_native,
    predicted_ledger,
    simulate_native,
    targets,
)
from pinneapple_physics.closed_form.burgers import burgers_sine_exact
from pinneapple_physics.pde_environment.presets.academics import burgers_1d_default
from pinneapple_simulation.numerical_solvers.burgers_conservative import (
    BurgersLedgerConfig,
    audit,
    cole_hopf,
    conservative_trajectory,
    fixed_endpoint_initial,
    initial,
    solve,
)
from pinneapple_simulation.numerical_solvers.fdm import FDMSolver
from pinneapple_simulation.numerical_solvers.operator_benchmarks import (
    burgers_1d as periodic_burgers,
)
from pinneapple_simulation.numerical_solvers.problem_runner import _solve_burgers_1d


@pytest.fixture(scope="module")
def native():
    c = BurgersLedgerConfig(nx=65, n_save=10)
    return c, solve(c)


def test_native_ledger(native):
    c, r = native
    d = audit(c, r)
    for key in (
        "time_axis_error",
        "recurrence_max",
        "mass_step_relative",
        "mass_global_relative",
        "energy_step_relative",
        "energy_global_relative",
        "energy_growth_relative",
        "boundary_max",
        "maximum_bound_violation",
        "odd_symmetry_max",
    ):
        assert d[key] < 1e-8, key
    assert d["final_energy"] < d["initial_energy"]
    assert d["physical_viscous_energy"] > 0
    assert d["cole_hopf_quadrature_relative"] < 1e-5


def test_sine_cole_hopf_independent():
    c = BurgersLedgerConfig(harmonic=0)
    x = np.linspace(-1, 1, 129)
    t = np.full_like(x, 0.6)
    a = cole_hopf(c, x, t)
    b = burgers_sine_exact(x, t, c.nu, n_nodes=160)
    assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-5


def test_space_convergence():
    errs = []
    for nx in (33, 65, 129):
        c = BurgersLedgerConfig(nx=nx, max_step=0.0005, n_save=10)
        d = audit(c, solve(c))
        errs.append(d["exact_relative_l2"])
    assert errs[2] < errs[1] < errs[0]
    assert errs[2] < 0.05


def test_time_convergence():
    c = BurgersLedgerConfig(nx=33, n_save=10, max_step=0.00025)
    a = solve(c)["u"]
    errs = []
    for dt in (0.004, 0.002, 0.001):
        b = solve(replace(c, max_step=dt))["u"]
        errs.append(np.linalg.norm(a - b) / np.linalg.norm(a))
    assert errs[2] < errs[1] < errs[0]


def test_nonodd_signed_boundary_flux():
    x = np.linspace(-1, 1, 65)
    dx = x[1] - x[0]
    u0 = np.sin(np.pi * (x + 1) / 2)
    u0[[0, -1]] = 0.0
    nu = 0.04
    _, r = conservative_trajectory(u0, nu, dx, np.linspace(0, 0.3, 5), record=True)
    q = r["substep_states"]
    dt = r["substep_dt"]
    art = float(r["artificial_flux_dissipation"])

    def flux(u):
        a, b = u[:-1], u[1:]
        return (a * a + a * b + b * b) / 6 - (nu / dx + art) * (b - a)

    integrated = 0.0
    for step, h in zip(q[:-1], dt, strict=True):
        f0 = flux(step)
        stage = step.copy()
        stage[1:-1] -= h * np.diff(f0) / dx
        f1 = flux(stage)
        integrated += h / 2 * (f0[0] - f0[-1] + f1[0] - f1[-1])
    change = dx * np.sum(q[-1, 1:-1] - q[0, 1:-1])
    assert change < 0
    assert abs(change - integrated) < 1e-10


def test_public_fdm_and_legacy_method():
    spec = burgers_1d_default(0.06)
    solver = FDMSolver.from_problem_spec(spec, nx=65, nt=5)
    output = solver.solve_from_spec(spec)
    assert output.extras["method"] == "conservative_ssprk2"
    assert output.extras["coords"]["t"][-1] == 1.0
    assert np.isfinite(output.result.numpy()).all()
    legacy = _solve_burgers_1d(spec, {"nx": 65, "nt": 5, "nu": 0.06}, np.random.default_rng(0))
    assert legacy is not None
    assert legacy["u"].shape == (65, 6)
    assert np.max(abs(legacy["u"][[0, -1]])) == 0.0
    c = BurgersLedgerConfig(nu=0.06, amplitude=1.0, harmonic=0, nx=65)
    exact = cole_hopf(c, legacy["coords"]["x"], np.ones(65))
    assert np.linalg.norm(legacy["u"][:, -1] - exact) / np.linalg.norm(exact) < 0.05
    assert (
        np.linalg.norm(output.result.numpy()[:, -1] - legacy["u"][:, -1]) / np.linalg.norm(exact)
        < 0.01
    )


def test_time_dependent_boundary_fails_closed():
    spec = burgers_1d_default()
    conditions = list(spec.conditions)
    conditions[1] = replace(conditions[1], value_fn=lambda X, ctx: X[:, 1:2])
    modified = replace(spec, conditions=tuple(conditions))
    assert _solve_burgers_1d(modified, {"nx": 33, "nt": 4}, np.random.default_rng(0)) is None
    with pytest.raises(NotImplementedError):
        fixed_endpoint_initial(
            initial(BurgersLedgerConfig(), np.linspace(-1, 1, 33)),
            modified.conditions,
            ("x", "t"),
            np.linspace(-1, 1, 33),
            np.linspace(0, 1, 5),
        )


def test_periodic_operator_separate_contract():
    x = np.arange(64) / 64
    u0 = 0.3 + np.sin(2 * np.pi * x)
    t, u = periodic_burgers(u0, 0.05, 0.1, dt=0.001, n_save=2)
    assert u.shape == (1, 3, 64)
    assert np.allclose(u.mean(axis=-1), u0.mean(), atol=1e-10)
    assert t[-1] == 0.1


def test_substep_tamper_detected(native):
    c, r = native
    altered = {k: v.copy() for k, v in r.items()}
    altered["substep_states"][1, 5] += 0.1
    d = audit(c, altered)
    assert d["recurrence_max"] > 0.01
    assert d["mass_step_relative"] > 1e-4


def test_learned_gate_and_archive(tmp_path, native):
    c, r = native
    _, y = targets(r)
    assert max(predicted_ledger(c, y).values()) < 1e-8
    folder = tmp_path / "case"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)["energy_global_relative"]
        < 1e-8
    )
    y[0, 0] += 0.2
    assert predicted_ledger(c, y)["boundary_relative"] > 0.1
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
