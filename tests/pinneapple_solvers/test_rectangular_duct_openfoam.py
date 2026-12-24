"""OpenFOAM duct contract tests, with real serial solver tests when installed."""

import shutil

import numpy as np
import pytest
import torch
from scipy.interpolate import RegularGridInterpolator

import pinneapple as pp
from pinneapple_physics.pinn_solver.compiler.compile import compile_problem
from pinneapple_simulation.numerical_solvers import rectangular_duct_openfoam as foam
from pinneapple_simulation.numerical_solvers.problem_runner import generate_pinn_dataset

HAS_FOAM = bool(shutil.which("simpleFoam") and shutil.which("blockMesh"))


def test_case_dictionary_and_nonuniform_inlet(tmp_path):
    foam._generate_case(tmp_path, lengths=(2, 1, 1), cells=(12, 6, 6), nu=0.01, iterations=1000)
    mesh = (tmp_path / "system/blockMeshDict").read_text()
    assert "(12 6 6)" in mesh and "convertToMeters 1;" in mesh
    assert "inlet { type patch;" in mesh and "walls { type wall;" in mesh
    p = (tmp_path / "0/p").read_text()
    assert "outlet { type fixedValue; value uniform 0; }" in p
    assert "simulationType laminar;" in (tmp_path / "constant/turbulenceProperties").read_text()
    points = np.array([[0, 0.5, 0.5], [0, 0.25, 0.5], [0, 0, 0.5]])
    values = foam._profile(points, 1, 1, 1)
    foam._write_velocity(tmp_path, values)
    u = (tmp_path / "0/U").read_text()
    assert "value nonuniform List<vector> 3" in u
    assert "(1 0 0)" in u and "(0.75 0 0)" in u and "(0 0 0)" in u
    assert "outlet { type zeroGradient; }" in u and "walls { type noSlip; }" in u


def test_named_cell_field_parser_and_ordered_reconstruction(tmp_path):
    path = tmp_path / "U"
    path.write_text("""FoamFile {version 2.0; format ascii; class volVectorField; object U;}
dimensions [0 1 -1 0 0 0 0];
internalField nonuniform List<vector> 2 ((2 3 4) (8 9 10));
boundaryField {}
""")
    assert np.array_equal(
        foam._read_volume_field(path, 2, 3, "0 1 -1 0 0 0 0"), [[2, 3, 4], [8, 9, 10]]
    )
    with pytest.raises(ValueError, match="invalid finite volume field"):
        foam._read_volume_field(path, 3, 3, "0 1 -1 0 0 0 0")
    vals = np.arange(32).reshape(8, 4).astype(float)
    order = np.array([7, 4, 3, 1, 5, 6, 0, 2])
    axes, arr = foam._grid(vals, order, (2, 1, 1), (2, 2, 2), 1)
    assert all(len(a) == 4 for a in axes)
    assert np.array_equal(arr[1:-1, 1:-1, 1:-1].reshape(-1, 4)[order], vals)
    assert np.all(arr[-1, :, :, 3] == 0)
    assert np.all(arr[:, 0, :, :3] == 0)


def test_reject_wrong_outlet_and_missing_runtime(monkeypatch):
    spec = pp.get_preset("channel_flow_3d", outlet="fixed_pressure")
    assert pp.PhysicalProblem.from_pde_spec(spec).validate() == []
    for other in ("legacy_pressure_gradient", "natural_traction"):
        with pytest.raises(NotImplementedError):
            foam.solve_rectangular_duct_openfoam_from_spec(
                pp.get_preset("channel_flow_3d", outlet=other)
            )
    monkeypatch.setattr(foam.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="not on PATH"):
        foam.solve_rectangular_duct_openfoam_from_spec(spec)
    with pytest.raises(pp.MethodNotAvailable):
        pp.solve("channel_flow_3d", method="reference", preset_kwargs={"outlet": "fixed_pressure"})


def test_pinn_fixed_pressure_and_velocity_gradient_compiler():
    spec = pp.get_preset("channel_flow_3d", outlet="fixed_pressure")
    x = torch.tensor([[2.0, 0.3, 0.4], [2.0, 0.6, 0.7]], dtype=torch.float64)
    batch = {
        "x_col": torch.rand(4, 3, dtype=x.dtype),
        "x_bc": x,
        "n_bc": torch.tensor([[1.0, 0.0, 0.0]] * 2, dtype=x.dtype),
        "ctx": {},
    }
    for c in spec.conditions:
        batch[f"mask_{c.name}"] = torch.full((2,), c.name.startswith("outlet_"), dtype=torch.bool)

    class Model(torch.nn.Module):
        def __init__(self, wrong):
            super().__init__()
            self.wrong = wrong

        def forward(self, X):
            x, y, z = X.split(1, dim=1)
            zero = 0 * x * y * z
            return torch.cat(
                [y * (1 - y) * z * (1 - z) + self.wrong * x, zero, zero, zero + self.wrong], dim=1
            )

    loss = compile_problem(spec)
    good = loss(Model(0), None, batch)
    bad = loss(Model(1), None, batch)
    for bc in ("outlet_pressure", "outlet_velocity_gradient"):
        assert float(good[f"bc_{bc}"]) < 1e-14
        assert float(bad[f"bc_{bc}"]) > 0.1


@pytest.mark.skipif(not HAS_FOAM, reason="requires sourced OpenFOAM simpleFoam and blockMesh")
def test_actual_openfoam_public_data_and_refinement():
    spec = pp.get_preset("channel_flow_3d", outlet="fixed_pressure")
    X = np.stack(
        np.meshgrid(
            np.linspace(0.1, 1.9, 9),
            np.linspace(0.06, 0.94, 7),
            np.linspace(0.06, 0.94, 7),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    values = []
    errors = []
    for mesh in ((12, 6, 6), (24, 12, 12), (36, 18, 18)):
        params = dict(zip(("nx", "ny", "nz"), mesh, strict=True))
        out = foam.solve_rectangular_duct_openfoam_from_spec(spec, params)
        e = out.extras
        assert e["relative_net_flux"] < 1e-5 and e["relative_local_flux_l1"] < 1e-5
        assert e["relative_wall_flux_l1"] < 1e-10 and e["inlet_discrete_flux_relative_error"] < 1e-8
        errors.append(e["inlet_quadrature_relative_error"])
        assert np.isfinite(out.result.numpy()).all()
        assert np.max(np.abs(out.result.numpy()[-1, :, :, 3])) == 0
        values.append(RegularGridInterpolator(tuple(e["coords"].values()), out.result.numpy())(X))
    assert errors[2] < errors[1] < errors[0]

    def uerr(a, b):
        return np.linalg.norm(a[:, :3] - b[:, :3]) / np.linalg.norm(b[:, :3])

    def perr(a, b):
        return np.linalg.norm(a[:, 3] - b[:, 3]) / np.linalg.norm(b[:, 3])

    assert uerr(*values[1:]) < uerr(*values[:2]) and uerr(*values[1:]) < 0.025
    assert perr(*values[1:]) < perr(*values[:2]) and perr(*values[1:]) < 0.04
    cfg = {"params": {"nx": 12, "ny": 6, "nz": 6}}
    sol = pp.solve(
        "channel_flow_3d",
        method="reference",
        preset_kwargs={"outlet": "fixed_pressure"},
        solver_config=cfg,
    )
    assert sol.info["solver"] == "rectangular_duct_openfoam"
    assert sol.info["diagnostics"]["relative_net_flux"] < 1e-5
    batch = generate_pinn_dataset(spec, n_col=8, n_bc=4, n_ic=0, n_data=25, solver_cfg_override=cfg)
    assert batch["x_data"].shape == (25, 3) and batch["y_data"].shape == (25, 4)
    assert np.allclose(sol.predict(batch["x_data"]), batch["y_data"], atol=1e-7)
    with pytest.raises(RuntimeError, match="did not report SIMPLE convergence"):
        foam.solve_rectangular_duct_openfoam_from_spec(
            spec, {"nx": 12, "ny": 6, "nz": 6, "iterations": 1}
        )


@pytest.mark.skipif(not HAS_FOAM, reason="requires sourced OpenFOAM")
def test_independent_fully_developed_fourier_duct(tmp_path):
    # A distinct manufactured inlet, deliberately not a preset reference.
    def exact(y, z):
        y, z = np.asarray(y), np.asarray(z)
        result = np.zeros_like(y)
        for k in range(1, 100, 2):
            a = k * np.pi
            ratio = (np.exp(-a * z) + np.exp(-a * (1 - z))) / (1 + np.exp(-a))
            result += np.sin(a * y) * (1 - ratio) / k**3
        return 4 * result / (0.01 * np.pi**3)

    G = 1 / float(exact(0.5, 0.5))
    errors = []
    for cells in ((12, 6, 6), (24, 12, 12)):
        case = tmp_path / str(cells[0])
        foam._generate_case(case, lengths=(2, 1, 1), cells=cells, nu=0.01, iterations=2000)
        foam._command(case, "blockMesh", 180)
        centers, _, _, _, bounds, faces = foam._mesh(case, (2, 1, 1), cells)
        inlet = faces[bounds["inlet"]]
        u = G * exact(inlet[:, 1], inlet[:, 2])
        foam._write_velocity(case, np.column_stack((u, np.zeros((len(u), 2)))))
        log = foam._command(case, "simpleFoam", 180)
        assert "solution converged" in log.lower()
        folder = max(
            (p for p in case.iterdir() if p.is_dir() and p.name.isdigit() and int(p.name) > 0),
            key=lambda p: int(p.name),
        )
        U = foam._read_volume_field(folder / "U", len(centers), 3, "0 1 -1 0 0 0 0")
        p = foam._read_volume_field(folder / "p", len(centers), 1, "0 2 -2 0 0 0 0")[:, 0]
        target = G * exact(centers[:, 1], centers[:, 2])
        targetU = np.column_stack((target, np.zeros((len(target), 2))))
        targetp = G * (2 - centers[:, 0])
        errors.append(
            (
                np.linalg.norm(U - targetU) / np.linalg.norm(targetU),
                np.linalg.norm(p - targetp) / np.linalg.norm(targetp),
            )
        )
    print("Fourier-developed duct errors", errors)
    assert np.all(np.asarray(errors[1]) < np.asarray(errors[0]))
    assert errors[1][0] < 0.05 and errors[1][1] < 0.05
