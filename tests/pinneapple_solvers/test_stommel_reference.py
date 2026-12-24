"""Stommel: compare against the separated exact solution, not another grid."""
from dataclasses import replace

import numpy as np
import pytest
import torch

import pinneapple as pp
from pinneapple_physics.pde_environment import get_preset
from pinneapple_physics.pinn_solver.compiler.compile import compile_problem
from pinneapple_simulation.numerical_solvers.fdm import FDMSolver
from pinneapple_simulation.numerical_solvers.problem_runner import generate_pinn_dataset


def _exact_coefficients(spec):
    p = spec.pde.params
    L = spec.domain_bounds["x"][1]
    k = np.pi / p["W"]
    root = np.sqrt(p["beta"]**2 + 4*p["r"]**2*k*k)
    m_plus = 2*p["r"]*k*k/(root+p["beta"])
    m_minus = (-p["beta"]-root)/(2*p["r"])
    const = -(p["tau0"] * k / (p["rho0"] * p["H"])) / (p["r"]*k*k)
    a, b = np.linalg.solve([[1., np.exp(-m_plus*L)],
                            [np.exp(m_minus*L), 1.]], [-const, -const])
    return L, k, m_plus, m_minus, const, a, b


def _exact(spec, x, y):
    L, k, mp, mm, c, a, b = _exact_coefficients(spec)
    return (c + a*np.exp(mm*x) + b*np.exp(mp*(x-L))) * np.sin(k*y)


def test_stommel_refinement_and_boundary():
    spec = get_preset("climate_ocean_gyre")
    errors = []
    for nx, ny in [(51, 26), (101, 51), (201, 101)]:
        out = FDMSolver(nx=nx, ny=ny).solve_from_spec(spec)
        x, y = out.extras["coords"]["x"], out.extras["coords"]["y"]
        exact = _exact(spec, x[:, None].astype(float), y[None, :].astype(float))
        psi = out.result.numpy()
        assert psi.shape == (nx, ny)
        assert out.extras["method"] == "stommel_fitted_fd"
        assert np.all(psi[[0, -1], :] == 0) and np.all(psi[:, [0, -1]] == 0)
        assert np.min(psi) < 0 and np.max(psi) <= 0
        assert float(out.losses["discrete_relative_residual"]) < 1e-8
        errors.append(np.linalg.norm(psi-exact)/np.linalg.norm(exact))
    print("relative errors:", errors)
    assert errors[2] < 0.01 and errors[0]/errors[1] > 2 and errors[1]/errors[2] > 2


def test_stommel_public_reference_and_training_data():
    spec = get_preset("climate_ocean_gyre")
    sol = pp.solve("climate_ocean_gyre", method="reference")
    point = np.array([[2.e5, 2.5e5]])
    np.testing.assert_allclose(np.asarray(sol.predict(point)).ravel(),
                               _exact(spec, point[:, 0], point[:, 1]), rtol=0.01)
    batch = generate_pinn_dataset(spec, n_col=8, n_bc=4, n_ic=0, n_data=32)
    assert batch["x_data"].shape == (32, 2)
    assert batch["y_data"].shape == (32, 1)
    exact = _exact(spec, batch["x_data"][:, 0], batch["x_data"][:, 1])
    assert np.linalg.norm(batch["y_data"].ravel()-exact)/np.linalg.norm(exact) < 0.01


def test_stommel_compiler_default_forcing_agrees_with_exact_solution():
    spec = get_preset("climate_ocean_gyre")
    L, k, mp, mm, c, a, b = _exact_coefficients(spec)

    class Exact(torch.nn.Module):
        def forward(self, X):
            x, y = X[:, :1], X[:, 1:]
            return (c + a*torch.exp(mm*x) + b*torch.exp(mp*(x-L)))*torch.sin(k*y)

    class Zero(torch.nn.Module):
        def forward(self, X):
            return 0.0*X.prod(dim=1, keepdim=True)**3

    xy = torch.tensor([[2.e3, 2.5e5], [1.e5, 1.e5], [8.e5, 4.e5]], dtype=torch.float64)
    batch = {"x_col": xy, "ctx": {}, "x_bc": torch.zeros((0, 2)), "y_bc": torch.zeros((0, 1))}
    loss = compile_problem(spec)
    exact_loss = float(loss(Exact(), None, batch)["pde"].detach())
    zero_loss = float(loss(Zero(), None, batch)["pde"].detach())
    print("PDE losses", exact_loss, zero_loss)
    assert zero_loss > 0 and exact_loss < zero_loss*1e-12
    # Explicit override remains consistent with the reference solver.
    batch["ctx"]["source_fn"] = lambda X, ctx: np.zeros(len(X))
    assert float(loss(Zero(), None, batch)["pde"].detach()) == 0
    out = FDMSolver(nx=11, ny=9).solve_from_spec(spec, ctx_extra=batch["ctx"])
    assert torch.count_nonzero(out.result) == 0


def test_stommel_rejects_unimplemented_wall_constraints():
    spec = get_preset("climate_ocean_gyre")
    with pytest.raises(NotImplementedError, match="zero streamfunction"):
        bc = replace(spec.conditions[0], value_fn=lambda X, ctx: np.ones((len(X), 1)))
        FDMSolver(nx=8, ny=8).solve_from_spec(replace(spec, conditions=(bc,)))
