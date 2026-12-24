"""Regression for #3762: FDM must never invent a reference for another PDE."""
from types import SimpleNamespace

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_physics.pde_environment import get_preset
from pinneapple_simulation.numerical_solvers.fdm import FDMSolver
from pinneapple_simulation.numerical_solvers.problem_runner import generate_pinn_dataset


@pytest.mark.parametrize("preset", ["black_scholes_1d", "climate_ocean_gyre"])
def test_unsupported_reference_and_training_data(preset):
    spec = get_preset(preset)
    with pytest.raises(NotImplementedError, match="FDMSolver does not support PDE kind"):
        FDMSolver(nx=8, ny=8).solve_from_spec(spec)
    with pytest.raises(pp.MethodNotAvailable, match="returned nothing"):
        pp.solve(preset, method="reference")
    batch = generate_pinn_dataset(spec, n_col=8, n_bc=4, n_ic=4, n_data=8)
    assert "x_data" not in batch and "y_data" not in batch


def _spec(kind, coords, params=None):
    return SimpleNamespace(pde=SimpleNamespace(kind=kind, params=params or {}, fields=("u",)),
                           fields=("u",), coords=coords, conditions=(),
                           domain_bounds={c: (0.0, 0.01) if c == "t" else (0.0, 1.0) for c in coords})


@pytest.mark.parametrize(("kind", "coords"), [
    ("reaction_diffusion_2d", ("x", "y", "t")),
    ("heat_equation_steady", ("x", "y")),
    ("poisson", ("x",)),
    ("helmholtz", ("x", "y", "z")),
    ("burgers", ("x", "y", "t")),
])
def test_unsupported_scope(kind, coords):
    with pytest.raises(NotImplementedError, match="FDMSolver does not support PDE kind"):
        FDMSolver(nx=8, ny=8).solve_from_spec(_spec(kind, coords))


@pytest.mark.parametrize(("kind", "coords", "scheme"), [
    ("poisson", ("x", "y"), "sor"),
    ("laplace", ("x", "y"), "sor"),
    ("helmholtz", ("x", "y"), "sor"),
    ("heat", ("x", "y", "t"), "adi_theta"),
    ("burgers", ("x", "t"), "ftcs_upwind"),
    ("wave", ("x", "t"), "leapfrog"),
    ("advection_diffusion", ("x", "t"), "upwind"),
])
def test_supported_dispatch(kind, coords, scheme):
    out = FDMSolver(nx=8, ny=8, nt=4).solve_from_spec(_spec(kind, coords))
    assert out.extras["method"] == scheme
    assert np.isfinite(out.result.numpy()).all()


def test_helmholtz_has_nonzero_reaction_term():
    # Native convention: (laplacian + k^2) u = -source.  For
    # u=sin(pi*x)*sin(pi*y), source=(2*pi^2-k^2)*u.
    k = 1.0
    def source(x, y):
        return (2 * np.pi**2 - k**2) * np.sin(np.pi * x) * np.sin(np.pi * y)
    out = FDMSolver(nx=33, ny=33).solve_from_spec(
        _spec("helmholtz", ("x", "y"), {"source": source, "k": k})
    )
    x, y = out.extras["coords"]["x"], out.extras["coords"]["y"]
    exact = np.sin(np.pi*x[:, None]) * np.sin(np.pi*y[None, :])
    assert np.max(np.abs(out.result.numpy()-exact)) < 0.002


def test_supported_reference_and_training_data():
    cfg = {"params": {"nx": 32, "nt": 32}}
    sol = pp.solve("burgers_1d", method="reference", solver_config=cfg)
    assert sol.info["solver"] == "fdm"
    assert np.isfinite(sol.predict(np.array([[0.1, 0.1]]))).all()
    batch = generate_pinn_dataset(get_preset("burgers_1d"), n_col=8, n_bc=4,
                                  n_ic=4, n_data=8, solver_cfg_override=cfg)
    assert batch["x_data"].shape == (8, 2)
    assert batch["y_data"].shape == (8, 1)
    assert np.isfinite(batch["y_data"]).all()
