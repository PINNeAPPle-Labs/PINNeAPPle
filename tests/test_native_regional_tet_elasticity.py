"""Independent ordinary continuum patch/refinement tests for native regional tetrahedra."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from pinneapple_simulation.immersed.bcs import Displacement, Traction
from pinneapple_simulation.numerical_solvers.tet_elasticity import (
    ElasticMaterial,
    solve_elasticity_regions,
)
from pinneapple_simulation.numerical_solvers.tet_fem import TetMesh

_spec = importlib.util.spec_from_file_location(
    "native_tet_reference",
    Path(__file__).resolve().parents[1] / "examples/native_tet_elasticity/run.py",
)
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)


@pytest.mark.parametrize("order", [1, 2])
def test_material_interface_patch(order):
    res, row, _ = example.laminate(order)
    assert row["displacement_max_abs_error_m"] < 1e-11
    assert row["stress_max_relative_error"] < 1e-8
    assert set(res.regions) == {11, 47}
    np.testing.assert_allclose(res.reactions.sum(axis=0), [-2e5, 0, 0], atol=1e-5)
    assert row["work_balance_relative"] < 1e-8
    assert row["moment_balance_relative"] < 1e-8
    # Material-interface strain actually changes, no nodal stress averaging.
    a = res.strain[res.regions == 11, :, 0].mean()
    b = res.strain[res.regions == 47, :, 0].mean()
    assert np.isclose(a / b, 2.0, rtol=1e-9)
    assert np.isclose(res.quadrature_weights.sum(), 1.0, rtol=1e-12)


def test_actual_p2_irregular_mesh_convergence():
    rows = [example.manufactured(n)[1] for n in (2, 4, 6)]
    for key in ("L2_rel", "H1_rel", "stress_L2_rel"):
        assert rows[2][key] < rows[1][key] < rows[0][key]
        assert rows[2][key] < 0.4 * rows[0][key]
    for row in rows:
        assert row["free_residual_relative"] < 1e-8
        assert row["force_balance_relative"] < 1e-8
        assert row["moment_balance_relative"] < 1e-8
        assert row["quadrature_energy_relative"] < 1e-8
        assert row["work_balance_relative"] < 1e-8
        assert row["min_sampled_scaled_jacobian"] > 0


def test_curved_p2_physical_affine_patch_and_nonzero_work():
    m = example.cube_tets(1, 2)
    idx = np.flatnonzero(
        np.isclose(m.nodes[:, 0], 0) & np.isclose(m.nodes[:, 1], 0.5) & np.isclose(m.nodes[:, 2], 0)
    )
    assert len(idx) == 1
    m.nodes[idx, 0] -= 0.02
    mat = ElasticMaterial(70e9, 0.25)
    G = np.array([[2e-6, 0.3e-6, 0], [0, -1e-6, 0.2e-6], [0, 0, 0.5e-6]])
    res = solve_elasticity_regions(
        m, np.zeros(len(m.tets), int), {0: mat}, bcs=[Displacement(lambda X: X @ G.T)]
    )
    np.testing.assert_allclose(res.displacement, m.nodes @ G.T, atol=1e-16)
    eps = (G + G.T) / 2
    mu = mat.E / (2 * (1 + mat.nu))
    lam = mat.E * mat.nu / ((1 + mat.nu) * (1 - 2 * mat.nu))
    ref = lam * np.trace(eps) * np.eye(3) + 2 * mu * eps
    voigt = np.array([ref[0, 0], ref[1, 1], ref[2, 2], ref[0, 1], ref[1, 2], ref[2, 0]])
    np.testing.assert_allclose(
        res.stress, np.broadcast_to(voigt, res.stress.shape), rtol=1e-9, atol=1e-7
    )
    assert res.diagnostics["strain_energy_J"] > 0
    assert res.diagnostics["work_balance_relative"] < 1e-8


def test_explicit_cg_matches_direct_and_nodal_export():
    m = example.cube_tets(2, 1)
    region = np.zeros(len(m.tets), int)
    mat = {0: ElasticMaterial(70e9, 0.2)}
    bcs = [
        Displacement(0.0, where=lambda X: np.isclose(X[:, 0], 0)),
        Traction((1e4, 0.0, 0.0), where=lambda X: np.isclose(X[:, 0], 1)),
    ]
    a = solve_elasticity_regions(m, region, mat, bcs=bcs)
    b = solve_elasticity_regions(m, region, mat, bcs=bcs, solver="cg", tolerance=1e-10)
    np.testing.assert_allclose(a.displacement, b.displacement, rtol=1e-7, atol=1e-14)
    assert b.diagnostics["solver"] == "cg" and b.diagnostics["iterations"] > 0
    pytest.importorskip("xarray")
    nodal = b.nodal_sample()
    quadrature = b.quadrature_sample()
    assert nodal.state["displacement"].shape == (m.n_nodes, 3)
    assert quadrature.state["stress"].shape == b.stress.shape
    assert quadrature.schema["units"]["stress"] == "Pa"
    assert quadrature.extras["element_regions"].shape == (len(m.tets),)


@pytest.mark.parametrize("E,nu", [(0, 0.2), (np.nan, 0.2), (1e9, 0.5), (1e9, -1)])
def test_material_validation(E, nu):
    with pytest.raises(ValueError, match="material"):
        ElasticMaterial(E, nu)


def basic(mesh=None):
    m = example.cube_tets(1, 1) if mesh is None else mesh
    return m, np.zeros(len(m.tets), int), {0: ElasticMaterial(70e9, 0.25)}


def fixed_solve(m):
    return solve_elasticity_regions(*basic(m), bcs=[Displacement(0.0)])


def test_reversed_or_degenerate_map_fails_closed():
    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="Jacobian|boundary"):
        fixed_solve(TetMesh(p, np.array([[0, 2, 1, 3]]), 1))
    p[3] = [0.1, 0.1, 0]
    with pytest.raises(ValueError, match="Jacobian|boundary"):
        fixed_solve(TetMesh(p, np.array([[0, 1, 2, 3]]), 1))


def test_unsupported_or_missing_region_and_empty_selector():
    mesh, regions, materials = basic()
    with pytest.raises(ValueError, match="missing ElasticMaterial"):
        solve_elasticity_regions(mesh, regions + 9, materials, bcs=[Displacement(0.0)])
    with pytest.raises(ValueError, match="matched no"):
        solve_elasticity_regions(
            mesh, regions, materials, bcs=[Displacement(0.0, where=lambda X: X[:, 0] > 5)]
        )
    with pytest.raises(ValueError, match="Boolean"):
        solve_elasticity_regions(
            mesh, regions, materials, bcs=[Displacement(0.0, where=lambda X: np.ones(len(X)))]
        )


def test_explicit_conflicting_bc_and_nonfinite_load():
    m, r, mt = basic()
    with pytest.raises(ValueError, match="conflicting"):
        solve_elasticity_regions(
            m, r, mt, bcs=[Displacement(0.0), Displacement(1.0, components=(0,))]
        )
    with pytest.raises(ValueError, match="nonfinite body"):
        solve_elasticity_regions(m, r, mt, bcs=[Displacement(0.0)], body_force=(np.nan, 0.0, 0.0))
    with pytest.raises(ValueError, match="nonfinite surface"):
        solve_elasticity_regions(m, r, mt, bcs=[Displacement(0.0), Traction((np.inf, 0.0, 0.0))])


def test_disconnected_component_must_each_be_supported():
    m = example.cube_tets(1, 1)
    points = np.vstack([m.nodes, m.nodes + np.array([2.0, 0, 0])])
    cells = np.vstack([m.tets, m.tets + len(m.nodes)])
    mesh = TetMesh(points, cells, 1)
    r = np.zeros(len(cells), int)
    with pytest.raises(ValueError, match="rigid body modes"):
        solve_elasticity_regions(
            mesh,
            r,
            {0: ElasticMaterial(70e9, 0.25)},
            bcs=[Displacement(0.0, where=lambda X: X[:, 0] < 1.1)],
        )


def test_nonconforming_p2_edges_rejected():
    m = example.cube_tets(1, 2)
    ids, counts = np.unique(m.tets[:, 4:], return_counts=True)
    shared = ids[counts > 1][0]
    row, col = np.argwhere(m.tets == shared)[0]
    m.nodes = np.vstack([m.nodes, m.nodes[shared]])
    m.tets[row, col] = len(m.nodes) - 1
    with pytest.raises(ValueError, match="nonconforming P2"):
        fixed_solve(m)


def test_out_of_range_and_noninteger_connectivity():
    m = example.cube_tets(1, 1)
    bad = m.tets.copy()
    bad[0, 0] = len(m.nodes)
    with pytest.raises(ValueError, match="out-of-range"):
        fixed_solve(TetMesh(m.nodes, bad, 1))
    with pytest.raises(ValueError, match="integer"):
        fixed_solve(TetMesh(m.nodes, m.tets.astype(float), 1))


def test_point_touching_components_not_silently_connected():
    p = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    with pytest.raises(ValueError, match="touch only"):
        fixed_solve(TetMesh(p, np.array([[0, 1, 2, 3], [0, 5, 4, 6]]), 1))
