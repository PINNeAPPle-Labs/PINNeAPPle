"""Regression checks for separate Allen-Cahn contracts."""

import numpy as np
import torch
from pinneapple_simulation.numerical_solvers.discrete_time_pinn import _PDE_PRESETS

from benchmarks.industrial.allen_cahn_contract.run import energy, rel, solve
from pinneapple_arena.dataset_problems import _allen_cahn_residual
from pinneapple_tools.benchmark_suite.tasks.allen_cahn_1d import AllenCahn1DTask


def test_dataset_residual_matches_reaction_coefficient():
    class Exact(torch.nn.Module):
        def forward(self, X):
            # homogeneous analytic solution with initial value 0.25
            return (1 + 15 * torch.exp(-10 * X[:, 1:2])) ** (-0.5) + 0 * X[:, 0:1] ** 2

    net = Exact()
    xt = torch.tensor([[0.1, 0.13], [0.2, 0.41]], dtype=torch.float64)
    pde, bc = _allen_cahn_residual()(net, xt, xt, net(xt))
    assert pde.item() < 1e-24 and bc.item() == 0
    preset = _PDE_PRESETS["allen_cahn_1d"]
    assert preset["bc_value"] == -1
    u = torch.tensor([[0.25]], dtype=torch.float64)
    assert torch.allclose(
        preset["nonlinear_op"](u, u * 0, u * 0, 0.01), 5 * u - 5 * u**3
    )


def test_independent_spatial_and_energy():
    for periodic in (False, True):
        _, _, a = solve(0.012, 64, periodic)
        _, _, b = solve(0.012, 128, periodic)
        _, _, c = solve(0.012, 256, periodic, True)
        assert rel(b, c[:, ::2]) < rel(a, c[:, ::4])
        assert np.max(np.diff(energy(b, 0.012, periodic))) < 1e-10
        assert np.max(np.abs(b)) <= 1 + 1e-10


def test_rk4_nonintegral_output_time():
    task = AllenCahn1DTask(build_reference=False)
    task._build_reference(N=65, nt_store=37, T=0.913)
    assert task._ref_u.shape == (37, 65)
    assert np.all(task._ref_u[:, [0, -1]] == -1)
    assert task._ref_t[-1] == 0.913
    from scipy.integrate import solve_ivp

    x = task._ref_x
    dx = x[1] - x[0]

    def rhs(_, u):
        return 0.01**2 * np.diff(np.r_[-1.0, u, -1.0], n=2) / dx**2 + 5 * (u - u**3)

    reference = solve_ivp(
        rhs,
        (0, 0.913),
        task._ref_u[0, 1:-1],
        t_eval=task._ref_t,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    assert rel(task._ref_u[:, 1:-1], reference.y.T) < 1e-8
