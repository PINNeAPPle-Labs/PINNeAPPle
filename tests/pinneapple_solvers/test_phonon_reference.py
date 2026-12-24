"""Reference solves for the registered scalar gray phonon equation (#3762)."""
from dataclasses import replace

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_physics.pde_environment import get_preset
from pinneapple_simulation.numerical_solvers.fdm import FDMSolver
from pinneapple_simulation.numerical_solvers.problem_runner import generate_pinn_dataset


def test_nanoscale_boundaries_and_public_data():
    spec = get_preset("crystal_phonon")
    x0, x1 = spec.domain_bounds["x"]
    t0, t1 = spec.domain_bounds["t"]
    points = np.array([[x0, t0], [x1, t1], [1e-9, 1e-12], [x1-1e-9, t0]])
    ic, hot, cold = spec.conditions
    assert ic.mask(points, {}).tolist() == [True, False, False, True]
    assert hot.mask(points, {}).tolist() == [True, False, False, False]
    assert cold.mask(points, {}).tolist() == [False, True, False, False]
    out = FDMSolver(nx=64, nt=50).solve_from_spec(spec)
    T = out.result.numpy()
    assert T.shape == (64, 51)
    assert out.extras["coords"]["t"][-1] == pytest.approx(t1, rel=1e-6, abs=0)
    np.testing.assert_allclose(T[0], 320.)
    np.testing.assert_allclose(T[-1], 280.)
    np.testing.assert_allclose(T[1:-1, 0], 300.)
    assert np.isfinite(T).all() and np.min(T) >= 280 and np.max(T) <= 320
    # For this compiler's Cv=1 default, diffusion dominates; at t_end
    # the profile is very nearly the linear diffusion limit, not zero.
    np.testing.assert_allclose(T[:, -1], np.linspace(320., 280., 64), atol=0.1)
    cfg = {"params": {"nx": 64, "nt": 50}}
    sol = pp.solve("crystal_phonon", method="reference", solver_config=cfg)
    values = sol.predict(np.array([[x0, t1], [x1, t1], [(x0+x1)/2, t1]]))
    np.testing.assert_allclose(np.ravel(values), [320., 280., 300.], atol=0.1)
    batch = generate_pinn_dataset(spec, n_col=8, n_bc=8, n_ic=8, n_data=16, solver_cfg_override=cfg)
    assert batch["x_data"].shape == (16, 2)
    assert batch["y_data"].shape == (16, 1)
    assert np.isfinite(batch["y_data"]).all()
    assert np.min(batch["y_data"]) >= 280 and np.max(batch["y_data"]) <= 320


def test_manufactured_wave_and_resolution_convergence():
    # A travelling, attenuating sine is an exact solution of the same
    # PDE, independently differentiated:
    # T=Teq+A*exp(-(1/tau+alpha*q^2)t)*sin(q*(x-v*t)).
    spec = get_preset("crystal_phonon", k=0.2, Cv=2., vg=0.3, tau=0.1, L_domain=1.)
    p = spec.pde.params
    q, A, Teq = 2*np.pi, 20., p["T_eq"]

    def exact(X, _ctx):
        return Teq + A*np.exp(-(1/p["tau"]+(p["k"]/p["Cv"])*q*q)*X[:, 1])*np.sin(q*(X[:, 0]-p["vg"]*X[:, 1]))

    spec = replace(spec, conditions=tuple(replace(c, value_fn=exact) for c in spec.conditions))
    errors = []
    for n in (21, 41, 81):
        out = FDMSolver(nx=n, nt=2*(n-1)).solve_from_spec(spec)
        X, T = np.meshgrid(out.extras["coords"]["x"], out.extras["coords"]["t"], indexing="ij")
        expected = exact(np.column_stack((X.ravel(), T.ravel())), {}).reshape(X.shape)
        errors.append(np.linalg.norm(out.result.numpy()-expected)/np.sqrt(X.size))
    assert errors[1] < 0.65*errors[0]
    assert errors[2] < 0.65*errors[1]
    assert errors[-1] < 0.15


def test_missing_or_ambiguous_boundary_is_refused():
    spec = get_preset("crystal_phonon")
    with pytest.raises(NotImplementedError, match="two Dirichlet"):
        FDMSolver(nx=8, nt=10).solve_from_spec(replace(spec, conditions=spec.conditions[:-1]))


def test_default_nanoscale_transient_refines_on_common_points():
    from scipy.interpolate import RegularGridInterpolator

    spec = get_preset("crystal_phonon")
    X, T = np.meshgrid(np.linspace(0., 1e-6, 129), np.geomspace(1e-17, 1e-12, 80), indexing="ij")
    points = np.column_stack((X.ravel(), T.ravel()))
    fields = []
    for nx, nt in ((128, 250), (256, 500), (512, 1000)):
        out = FDMSolver(nx=nx, nt=nt).solve_from_spec(spec)
        fields.append(RegularGridInterpolator(tuple(out.extras["coords"].values()),
                                               out.result.numpy(), bounds_error=False,
                                               fill_value=None)(points))
    coarse = np.sqrt(np.mean((fields[0] - fields[1])**2))
    refined = np.sqrt(np.mean((fields[1] - fields[2])**2))
    assert refined < 0.7 * coarse
    assert refined < 0.8  # K; resolution estimate, not ground truth
