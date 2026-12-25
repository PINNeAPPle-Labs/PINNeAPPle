"""Reproducible ordinary material-block FEM reference, no experiment or certification."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from pinneapple_simulation.immersed.bcs import Displacement, Traction
from pinneapple_simulation.numerical_solvers.tet_elasticity import (
    ElasticMaterial,
    solve_elasticity_regions,
)
from pinneapple_simulation.numerical_solvers.tet_fem import _EDGES, TetMesh, field_errors


def cube_tets(n, order=2, jitter=False):
    """Teaching mesh: conforming six-tet subdivision, optional mild interior perturbation."""
    axis = np.linspace(0, 1, n + 1)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    ids = np.arange(len(points)).reshape((n + 1,) * 3)
    tets = []
    for i, j, k in itertools.product(range(n), repeat=3):
        for perm in itertools.permutations(range(3)):
            q = np.array([i, j, k])
            corners = [ids[tuple(q)]]
            for ax in perm:
                q = q.copy()
                q[ax] += 1
                corners.append(ids[tuple(q)])
            tets.append(corners)
    cells = np.asarray(tets, dtype=int)
    if jitter:
        interior = np.all((points > 0) & (points < 1), axis=1)
        rng = np.random.default_rng(686)
        points[interior] += rng.uniform(-0.075 / n, 0.075 / n, size=(interior.sum(), 3))
    det = np.linalg.det((points[cells[:, 1:]] - points[cells[:, :1]]).transpose(0, 2, 1))
    negative = det < 0
    cells[negative] = cells[negative][:, [0, 2, 1, 3]]
    if order == 2:
        edges = np.sort(cells[:, np.array(_EDGES)], axis=-1)
        unique, inverse = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True)
        mids = points[unique].mean(axis=1)
        cells = np.column_stack([cells, inverse.reshape(len(cells), 6) + len(points)])
        points = np.vstack([points, mids])
    return TetMesh(points, cells, order)


def laminate(order=2, n=2):
    mesh = cube_tets(n, order)
    regions = np.where(mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0] < 0.5, 11, 47)
    materials = {11: ElasticMaterial(70e9, 0.0), 47: ElasticMaterial(140e9, 0.0)}
    traction = 2e5
    bcs = [
        Displacement(0.0, where=lambda X: np.isclose(X[:, 0], 0)),
        Traction((traction, 0.0, 0.0), where=lambda X: np.isclose(X[:, 0], 1)),
    ]
    res = solve_elasticity_regions(mesh, regions, materials, bcs=bcs)
    x = mesh.nodes[:, 0]
    exact = traction * (
        np.minimum(x, 0.5) / materials[11].E + np.maximum(x - 0.5, 0) / materials[47].E
    )
    disp = np.zeros_like(res.displacement)
    disp[:, 0] = exact
    refstress = np.zeros_like(res.stress)
    refstress[..., 0] = traction
    metrics = {
        "nodes": mesh.n_nodes,
        "elements": len(mesh.tets),
        "order": order,
        "displacement_max_abs_error_m": float(abs(res.displacement - disp).max()),
        "stress_max_relative_error": float(abs(res.stress - refstress).max() / traction),
        "exact_tip_m": float(exact.max()),
        "actual_tip_m": float(res.displacement[:, 0].max()),
        "expected_reaction_N": [-traction, 0, 0],
        **res.diagnostics,
    }
    return res, metrics, disp


def manufactured(n, order=2):
    mesh = cube_tets(n, order, jitter=True)
    mat = ElasticMaterial(70e9, 0.25)
    la = mat.E * mat.nu / ((1 + mat.nu) * (1 - 2 * mat.nu))
    mu = mat.E / (2 * (1 + mat.nu))
    scale = 1e-6
    pi = np.pi

    def exact(X):
        x, y, z = X.T
        u = np.zeros_like(X)
        u[:, 0] = scale * np.sin(pi * x) * np.sin(pi * y) * np.sin(pi * z)
        return u

    def exact_grad(X):
        x, y, z = X.T
        g = np.zeros((len(X), 3, 3))
        g[:, 0, 0] = scale * pi * np.cos(pi * x) * np.sin(pi * y) * np.sin(pi * z)
        g[:, 0, 1] = scale * pi * np.sin(pi * x) * np.cos(pi * y) * np.sin(pi * z)
        g[:, 0, 2] = scale * pi * np.sin(pi * x) * np.sin(pi * y) * np.cos(pi * z)
        return g

    def body(X):
        x, y, z = X.T
        u = exact(X)
        f = np.zeros_like(X)
        f[:, 0] = (la + 4 * mu) * pi * pi * u[:, 0]
        f[:, 1] = -(la + mu) * scale * pi * pi * np.cos(pi * x) * np.cos(pi * y) * np.sin(pi * z)
        f[:, 2] = -(la + mu) * scale * pi * pi * np.cos(pi * x) * np.sin(pi * y) * np.cos(pi * z)
        return f

    res = solve_elasticity_regions(
        mesh, np.full(len(mesh.tets), 73), {73: mat}, bcs=[Displacement(0.0)], body_force=body
    )
    error = field_errors(mesh, res.displacement, exact, exact_grad, ncomp=3)
    g = exact_grad(res.quadrature_coordinates.reshape(-1, 3))
    ep = (g + g.transpose(0, 2, 1)) / 2
    stress = la * np.trace(ep, axis1=1, axis2=2)[:, None, None] * np.eye(3) + 2 * mu * ep
    vi = np.column_stack(
        [
            stress[:, 0, 0],
            stress[:, 1, 1],
            stress[:, 2, 2],
            stress[:, 0, 1],
            stress[:, 1, 2],
            stress[:, 2, 0],
        ]
    )
    vi = vi.reshape(res.stress.shape)
    # Frobenius stress norm counts symmetric off-diagonal entries twice.
    mult = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    ref = np.sum(res.quadrature_weights[..., None] * vi**2 * mult)
    diff = np.sum(res.quadrature_weights[..., None] * (res.stress - vi) ** 2 * mult)
    row = {
        "n": n,
        "order": order,
        "nodes": mesh.n_nodes,
        "elements": len(mesh.tets),
        "stress_L2_rel": float(np.sqrt(diff / ref)),
        **error,
        **res.diagnostics,
    }
    return res, row, exact(mesh.nodes)


def save(out, name, res, row, exact):
    np.savez_compressed(
        out / f"{name}.npz",
        nodes=res.mesh.nodes,
        tets=res.mesh.tets,
        regions=res.regions,
        displacement=res.displacement,
        exact_displacement=exact,
        reactions=res.reactions,
        applied_loads=res.applied_loads,
        quadrature_coordinates=res.quadrature_coordinates,
        quadrature_weights=res.quadrature_weights,
        strain=res.strain,
        stress=res.stress,
        von_mises=res.von_mises,
    )
    (out / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False))


def campaign(out):
    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    out.mkdir(parents=True, exist_ok=False)
    rows = []
    gates = []

    def check(name, value, tol):
        gates.append(SurrogateGateResult(name, bool(value <= tol), float(value), float(tol)))

    for order in (1, 2):
        res, row, exact = laminate(order)
        save(out, f"laminate_P{order}", res, row, exact)
        check(f"laminate.P{order}.displacement", row["displacement_max_abs_error_m"], 1e-11)
        check(f"laminate.P{order}.stress", row["stress_max_relative_error"], 1e-8)
        for key in (
            "force_balance_relative",
            "moment_balance_relative",
            "free_residual_relative",
            "quadrature_energy_relative",
            "work_balance_relative",
        ):
            check(f"laminate.P{order}.{key}", row[key], 1e-8)
    for n in (2, 4, 6):
        res, row, exact = manufactured(n)
        rows.append(row)
        save(out, f"manufactured_{n}", res, row, exact)
        for key in (
            "force_balance_relative",
            "moment_balance_relative",
            "free_residual_relative",
            "quadrature_energy_relative",
            "work_balance_relative",
        ):
            check(f"manufactured.{n}.{key}", row[key], 1e-8)
    for key in ("L2_rel", "H1_rel", "stress_L2_rel"):
        check(f"refinement.{key}", rows[-1][key] / rows[0][key], 0.4)
    for key in ("L2_rel", "H1_rel", "stress_L2_rel"):
        check(f"monotonic.{key}", max(rows[i + 1][key] / rows[i][key] for i in (0, 1)), 1.0)
    gates.append(
        SurrogateGateResult(
            "experimental_validation", None, detail="Analytical teaching references only"
        )
    )
    gates.append(SurrogateGateResult("learned_surrogate", None, detail="No training"))
    status = "REJECT" if any(g.passed is False for g in gates) else "REVIEW"
    (out / "report.json").write_text(
        json.dumps(
            {"status": status, "rows": rows, "gates": [g.to_dict() for g in gates]},
            indent=2,
            allow_nan=False,
        )
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for key in ("L2_rel", "H1_rel", "stress_L2_rel"):
        ax.loglog([1 / r["n"] for r in rows], [r[key] for r in rows], "o-", label=key)
    ax.set(
        xlabel="Nominal mesh interval",
        ylabel="Relative error",
        title="Native regional P2 elasticity manufactured check",
    )
    ax.legend()
    fig.savefig(out / "convergence.png", dpi=160)
    plt.close(fig)
    fig = plt.figure(figsize=(7, 5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    from matplotlib import cm, colors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from pinneapple_simulation.numerical_solvers.tet_fem import _FACES

    owner, local = res.mesh.boundary_faces()
    triangles = res.mesh.nodes[res.mesh.tets[owner[:, None], _FACES[local]]]
    # Use actual element-quadrature weighted mean, no cross-element nodal averaging.
    value = (res.von_mises * res.quadrature_weights).sum(axis=1) / res.quadrature_weights.sum(
        axis=1
    )
    norm = colors.Normalize(float(value.min()), float(value.max()))
    poly = Poly3DCollection(
        triangles, facecolors=cm.viridis(norm(value[owner])), edgecolors="#30404d", linewidths=0.15
    )
    ax.add_collection3d(poly)
    ax.auto_scale_xyz(res.mesh.nodes[:, 0], res.mesh.nodes[:, 1], res.mesh.nodes[:, 2])
    ax.set_box_aspect((1, 1, 1))
    ax.set(
        title="Native P2 surface mesh / element mean equivalent stress",
        xlabel="x (m)",
        ylabel="y (m)",
        zlabel="z (m)",
    )
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="Pa", shrink=0.65)
    fig.savefig(out / "native_stress.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    campaign(p.parse_args().out)
