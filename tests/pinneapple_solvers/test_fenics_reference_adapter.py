"""FEniCS native reference translation, fail-closed paths, and optional backend regression."""
from dataclasses import replace

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_physics.pde_environment import get_preset
from pinneapple_simulation.numerical_solvers import fenics_bridge
from pinneapple_simulation.numerical_solvers.fenics_reference import (
    _boundary_values, _configuration, _structured_field, solve_fenics_reference,
)
from pinneapple_simulation.numerical_solvers.problem_runner import generate_pinn_dataset


def _affine_spec(kind="laplace"):
    spec = get_preset("laplace_2d")
    field = ("T",) if kind == "heat_equation_steady" else ("u",)
    pde = replace(spec.pde, kind=kind, fields=field,
                  params={"k": 17.0} if kind == "heat_equation_steady" else {})
    bc = replace(spec.conditions[0], fields=field,
                 value_fn=lambda X, ctx: 3.0 + 2*X[:, 0] - X[:, 1])
    return replace(spec, fields=field, pde=pde, conditions=(bc,),
                   domain_bounds={"x": (-2., 1.), "y": (4., 5.)})


@pytest.mark.parametrize("kind,k", [("laplace", 1.0), ("poisson", 1.0), ("heat_equation_steady", 17.0)])
def test_translation_preserves_equation_boundary_and_units(kind, k):
    spec = _affine_spec(kind)
    cfg, bc, nx, ny = _configuration(spec, {"nx": 8, "ny": 4})
    assert cfg.domain_bounds == (-2., 4., 1., 5.)
    assert cfg.parameters == {"k": k, "f": 0.0}
    assert (nx, ny) == (8, 4)
    np.testing.assert_allclose(_boundary_values(bc, [[-2., 4.], [1., 5.]], spec.domain_bounds), [-5., 0.])


def test_reference_grid_uses_real_coordinates_and_rejects_duplicates():
    x, y = np.linspace(-2, 1, 7), np.linspace(4, 5, 5)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    points = np.column_stack([xx.ravel(), yy.ravel()])
    points = points[np.random.default_rng(0).permutation(len(points))]
    values = 3 + 2*points[:, 0] - points[:, 1]
    np.testing.assert_allclose(_structured_field(points, values, x, y), 3 + 2*xx - yy)
    points[0] = points[1]
    with pytest.raises(ValueError, match="unique"):
        _structured_field(points, values, x, y)


@pytest.mark.parametrize("name", ["cpu_heatsink_thermal", "datacenter_server_thermal",
                                  "burgers_1d", "linear_elasticity_3d"])
def test_unsupported_physics_does_not_enter_backend(name):
    with pytest.raises(NotImplementedError):
        _configuration(get_preset(name), {})


def test_nonzero_source_and_unresolved_bc_rejected():
    spec = _affine_spec("poisson")
    with pytest.raises(NotImplementedError):
        _configuration(replace(spec, pde=replace(spec.pde, params={"source": 1.})), {})
    with pytest.raises(NotImplementedError):
        _configuration(replace(spec, conditions=(replace(spec.conditions[0], selector={"tag": "unknown"}),)), {})


def test_missing_dolfinx_no_fallback_or_training_data(monkeypatch):
    monkeypatch.setattr(fenics_bridge, "_DOLFINX_AVAILABLE", False)
    spec = get_preset("poisson_2d")
    with pytest.raises(ImportError, match="fenics-dolfinx"):
        solve_fenics_reference(spec, {})
    cfg = {"name": "fenics", "params": {"nx": 8, "ny": 4}, "method": "poisson_jacobi"}
    with pytest.raises(pp.MethodNotAvailable, match="fenics.*DOLFINx"):
        pp.solve("poisson_2d", method="reference", solver_config=cfg)
    batch = generate_pinn_dataset(spec, n_col=8, n_bc=4, n_ic=0, n_data=8, solver_cfg_override=cfg)
    assert "x_data" not in batch and "y_data" not in batch


def test_public_routing_and_training_with_mocked_backend(monkeypatch):
    """Exercise the public conversion contract; not a DOLFINx execution."""
    import torch
    from pinneapple_simulation.numerical_solvers import fenics_reference
    from pinneapple_simulation.numerical_solvers.base import SolverOutput

    spec = _affine_spec()
    calls = []

    def simulated_backend(native, params):
        cfg, _, nx, ny = _configuration(native, params)
        calls.append(params)
        x0, y0, x1, y1 = cfg.domain_bounds
        x, y = np.linspace(x0, x1, nx+1), np.linspace(y0, y1, ny+1)
        xx, yy = np.meshgrid(x, y, indexing="ij")
        return SolverOutput(result=torch.tensor(3 + 2*xx - yy), losses={},
                            extras={"coords": {"x": x, "y": y}, "backend": "test-double"})

    monkeypatch.setattr(fenics_reference, "solve_fenics_reference", simulated_backend)
    # No FDM-specific inherited parameters are passed to DOLFINx.
    cfg = {"name": "fenics"}
    sol = pp.solve(spec, method="reference", solver_config=cfg)
    pts = np.array([[-1., 4.3], [0.4, 4.8]])
    np.testing.assert_allclose(np.asarray(sol.predict(pts)).ravel(), 3 + 2*pts[:, 0] - pts[:, 1], atol=1e-5)
    assert sol.info["solver"] == "fenics" and sol.info["diagnostics"]["backend"] == "test-double"
    batch = generate_pinn_dataset(spec, n_col=8, n_bc=4, n_ic=0, n_data=32, solver_cfg_override=cfg)
    np.testing.assert_allclose(batch["y_data"].ravel(), 3 + 2*batch["x_data"][:, 0] - batch["x_data"][:, 1],
                               atol=1e-5)
    assert calls == [{}, {}]


@pytest.mark.skipif(not fenics_bridge._DOLFINX_AVAILABLE, reason="DOLFINx runtime not installed")
@pytest.mark.parametrize("kind", ["laplace", "poisson", "heat_equation_steady"])
def test_real_dolfinx_manufactured_affine_solution_and_training_data(kind):
    spec = _affine_spec(kind)
    cfg = {"name": "fenics", "params": {"nx": 8, "ny": 4}}
    sol = pp.solve(spec, method="reference", solver_config=cfg)
    pts = np.array([[-1., 4.3], [0.4, 4.8]])
    np.testing.assert_allclose(np.asarray(sol.predict(pts)).ravel(), 3 + 2*pts[:, 0] - pts[:, 1], atol=1e-5)
    assert sol.info["solver"] == "fenics" and sol.info["diagnostics"]["backend"] == "dolfinx"
    batch = generate_pinn_dataset(spec, n_col=8, n_bc=4, n_ic=0, n_data=32, solver_cfg_override=cfg)
    np.testing.assert_allclose(batch["y_data"].ravel(), 3 + 2*batch["x_data"][:, 0] - batch["x_data"][:, 1],
                               atol=1e-5)
