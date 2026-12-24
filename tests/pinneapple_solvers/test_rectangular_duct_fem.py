"""Validated opt-in natural-outlet channel; legacy dp/dn stays refused."""

import numpy as np
import pytest
import torch
from scipy.interpolate import RegularGridInterpolator

import pinneapple as pp
from pinneapple_physics.pinn_solver.compiler.compile import compile_problem
from pinneapple_simulation.numerical_solvers.problem_runner import generate_pinn_dataset
from pinneapple_simulation.numerical_solvers.rectangular_duct_fem import (
    solve_rectangular_duct,
    solve_rectangular_duct_from_spec,
)

pytest.importorskip("skfem")


def _exact_duct(y, z):
    """Independent separated Fourier solution of −Δu=G/nu in a square."""
    y, z = np.asarray(y), np.asarray(z)
    out = np.zeros_like(y)
    for k in range(1, 100, 2):
        a = k * np.pi
        ratio = (np.exp(-a * z) + np.exp(-a * (1 - z))) / (1 + np.exp(-a))
        out += np.sin(a * y) * (1 - ratio) / k**3
    return 4 * out / (0.01 * np.pi**3)


def _predict(out, points):
    return RegularGridInterpolator(tuple(out.extras["coords"].values()), out.result.numpy())(points)


def _points():
    return np.column_stack(
        [
            v.ravel()
            for v in np.meshgrid(
                np.linspace(0.1, 1.9, 7),
                np.linspace(0.08, 0.92, 9),
                np.linspace(0.08, 0.92, 9),
                indexing="ij",
            )
        ]
    )


def test_independent_developed_rectangular_duct_convergence():
    G = 1 / float(_exact_duct(0.5, 0.5))
    X = _points()
    u = G * _exact_duct(X[:, 1], X[:, 2])
    p = G * (2 - X[:, 0])
    exact = np.column_stack([u, np.zeros((len(u), 2)), p])
    errors = []
    for mesh in ((4, 2, 2), (8, 4, 4)):
        out = solve_rectangular_duct(
            elements=mesh, inlet_profile=lambda y, z: G * _exact_duct(y, z)
        )
        values = _predict(out, X)
        errs = [
            np.linalg.norm(values[:, :3] - exact[:, :3]) / np.linalg.norm(exact[:, :3]),
            np.linalg.norm(values[:, 3] - p) / np.linalg.norm(p),
        ]
        errors.append(errs)
        assert out.extras["mass_balance_relative"] < 1e-10
        assert out.extras["weak_momentum_residual"] < 1e-5
    assert np.all(np.array(errors[1]) < 0.4 * np.array(errors[0]))
    assert errors[1][0] < 0.03 and errors[1][1] < 0.02


def test_developing_product_inlet_refinement_and_conservation():
    points = _points()
    outputs = [solve_rectangular_duct(elements=m) for m in ((8, 4, 4), (12, 6, 6))]
    for out in outputs:
        e = out.extras
        assert e["mass_balance_relative"] < 1e-10 and e["weak_continuity_norm"] < 1e-10
        assert abs(e["face_flux"]["inlet"] + 4 / 9) < 0.002
        assert abs(e["face_flux"]["walls"]) < 1e-10
        assert e["weak_momentum_residual"] < 1e-5
        assert e["picard_relative_change"] < 1e-7
        assert e["outlet_traction_rms"] < 0.01
        x, y, z = e["coords"].values()
        Y, Z = np.meshgrid(y, z, indexing="ij")
        data = out.result.numpy()
        profile = 16 * Y * (1 - Y) * Z * (1 - Z)
        # Exact at P2 boundary nodes; intermediate samples approximate the
        # quartic product inlet rather than claiming exact continuous data.
        assert np.allclose(data[0, ::2, ::2, 0], profile[::2, ::2], atol=1e-6)
        assert np.linalg.norm(data[0, :, :, 0] - profile) / np.linalg.norm(profile) < 0.03
        assert np.max(np.abs(data[:, [0, -1], :, :3])) < 1e-6
        assert np.max(np.abs(data[:, :, [0, -1], :3])) < 1e-6
    assert outputs[1].extras["divergence_rms"] < 0.65 * outputs[0].extras["divergence_rms"]
    coarse, fine = [_predict(o, points) for o in outputs]
    assert np.linalg.norm(coarse[:, :3] - fine[:, :3]) / np.linalg.norm(fine[:, :3]) < 0.025
    assert np.linalg.norm(coarse[:, 3] - fine[:, 3]) / np.linalg.norm(fine[:, 3]) < 0.025


def test_public_opt_in_reference_and_pinn_labels():
    spec = pp.get_preset("channel_flow_3d", outlet="natural_traction")
    assert pp.PhysicalProblem.from_pde_spec(spec).validate() == []
    sol = pp.solve(
        "channel_flow_3d",
        method="reference",
        preset_kwargs={"outlet": "natural_traction"},
        solver_config={"params": {"nx": 4, "ny": 2, "nz": 2}},
    )
    assert sol.info["solver"] == "rectangular_duct_fem"
    assert sol.info["diagnostics"]["mass_balance_relative"] < 1e-10
    assert sol.info["diagnostics"]["outlet_contract"] == "nu*d_n u-p*n=0"
    assert sol.predict(np.array([[0.0, 0.5, 0.5]])).shape == (1, 4)
    assert sol.predict(np.array([[0.0, 0.5, 0.5]]))[0, 0] == pytest.approx(1.0)
    batch = generate_pinn_dataset(
        spec,
        n_col=8,
        n_bc=4,
        n_ic=0,
        n_data=25,
        solver_cfg_override={"params": {"nx": 4, "ny": 2, "nz": 2}},
    )
    assert batch["x_data"].shape == (25, 3) and batch["y_data"].shape == (25, 4)
    assert np.allclose(sol.predict(batch["x_data"]), batch["y_data"], atol=1e-7)
    with pytest.raises(pp.MethodNotAvailable):
        pp.solve("channel_flow_3d", method="reference")
    with pytest.raises(NotImplementedError):
        solve_rectangular_duct_from_spec(pp.get_preset("channel_flow_3d"))
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_rectangular_duct(maxiter=1)


def test_pinn_natural_traction_compiler_matches_viscous_laplacian():
    spec = pp.get_preset("channel_flow_3d", outlet="natural_traction")
    x = torch.tensor([[2.0, 0.3, 0.4], [2.0, 0.6, 0.7]], dtype=torch.float64)
    batch = {
        "x_col": torch.rand(4, 3, dtype=torch.float64),
        "x_bc": x,
        "n_bc": torch.tensor([[1.0, 0.0, 0.0]] * 2, dtype=x.dtype),
        "ctx": {},
    }
    for c in spec.conditions:
        batch[f"mask_{c.name}"] = torch.full(
            (2,), c.name == "outlet_natural_traction", dtype=torch.bool
        )

    class Model(torch.nn.Module):
        def __init__(self, wrong):
            super().__init__()
            self.wrong = wrong

        def forward(self, X):
            x, y, z = X.split(1, dim=1)
            zero = 0.0 * x * y * z
            u = 2 * x + y * (1 - y) * z * (1 - z)
            p = zero + 0.02 + self.wrong
            return torch.cat([u, zero, zero, p], dim=1)

    loss = compile_problem(spec)
    assert float(loss(Model(0.0), None, batch)["bc_outlet_natural_traction"]) < 1e-14
    assert float(loss(Model(1.0), None, batch)["bc_outlet_natural_traction"]) > 0.1
