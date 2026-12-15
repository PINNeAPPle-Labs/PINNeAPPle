"""Analytical thermal surrogate demo; not an industrial validation."""

import csv
import tempfile
from pathlib import Path

import numpy as np


def demo(
    problem="heat_transfer",
    *,
    models="all",
    budget=20,
    seed=42,
    destination=None,
    device="cpu",
    resolution=16,
    count=24,
):
    import meshio

    from . import data
    from .case_workflow import CaseWorkflow
    from .surrogate_experiment import run

    if problem != "heat_transfer":
        raise ValueError("Available demo: heat_transfer")
    if resolution < 8 or count < 10:
        raise ValueError("Require resolution >= 8 and count >= 10")
    names = (
        ("mlp", "fno", "unet", "gnn", "deeponet")
        if models == "all"
        else ((models,) if isinstance(models, str) else tuple(models))
    )
    if not names or set(names) - {"mlp", "fno", "unet", "gnn", "deeponet"}:
        raise ValueError("Unsupported demo architecture")
    root = Path(tempfile.mkdtemp(prefix="pinneapple_demo_", dir=destination))
    n = resolution
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    coords = np.c_[x.ravel(), y.ravel()]
    ids = np.arange(n * n).reshape(n, n)
    pairs = [
        (ids[i, j], ids[k, m])
        for i in range(n)
        for j in range(n)
        for k, m in ((i + 1, j), (i, j + 1))
        if k < n and m < n
    ]
    pairs = np.asarray(pairs)
    edges = np.concatenate((pairs, pairs[:, ::-1])).T
    triangles = [
        (a, b, c)
        for i in range(n - 1)
        for j in range(n - 1)
        for a, b, c in (
            (ids[i, j], ids[i + 1, j], ids[i + 1, j + 1]),
            (ids[i, j], ids[i + 1, j + 1], ids[i, j + 1]),
        )
    ]
    mesh = root / "plate.vtu"
    meshio.write(
        mesh,
        meshio.Mesh(np.c_[coords, np.zeros(len(coords))], [("triangle", np.asarray(triangles))]),
    )
    scalar, grid, graph, truth = {}, {}, {}, {}
    datasets = {}
    for rep in ("grid", "points"):
        rows = []
        for i, a in enumerate(np.linspace(0.2, 1, count)):
            key = f"case{i:03d}"
            u = 300 + 50 * a * np.sin(np.pi * x) * np.sinh(np.pi * y) / np.sinh(np.pi)
            truth[key] = u
            scalar[key] = np.array([a], dtype=np.float32)
            grid[key] = np.stack([x, y, np.full_like(x, a)]).astype("float32")
            graph[key] = np.c_[coords, np.full(len(coords), a)].astype("float32")
            path = root / f"{key}_{rep}.npz"
            np.savez(
                path,
                value=u[..., None] if rep == "grid" else u.reshape(-1, 1),
                coords=coords,
                edges=edges,
            )
            rows.append(
                dict(case_id=key, geometry_id=key, geometry=mesh.name, simulation=path.name)
            )
        manifest = root / f"{rep}.csv"
        with manifest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        datasets[rep] = data.load(
            manifest, fields={"value": "value", "coords": "coords", "edges": "edges"}
        )
    workflows, cases = {}, {}
    for name in names:
        points = name in ("gnn", "deeponet")
        cases[name] = datasets["points" if points else "grid"]
        workflows[name] = CaseWorkflow(
            targets=("value",),
            inputs=graph if name == "gnn" else grid if name == "unet" else scalar,
            coordinates="coords" if points else None,
            edges="edges" if points else None,
            shared_coords=coords if points else None,
            grid_shape=(n, n),
            split_seed=seed,
            device=device,
        )
    # Adapter predictions have architecture-specific shapes; use the independent
    # analytical field in that exact shape via the experiment reference contract.
    from .prediction_checks import verify_prediction

    def checks(row, pred, ref):
        u = pred.reshape(n, n)
        v = ref.reshape(n, n)
        h = 1 / (n - 1)

        def lap(a):
            return (
                a[2:, 1:-1] + a[:-2, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2] - 4 * a[1:-1, 1:-1]
            ) / h**2

        def boundary(a):
            return np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))

        return verify_prediction(
            {"fields": u.reshape(-1, 1), "coordinates": coords},
            checks={
                "boundary_K": (lambda _: boundary(u - v), 2.0),
                "laplace_K_per_m2": (lambda _: lap(u), 100.0),
            },
        )

    return run(
        cases,
        workflows=workflows,
        models=names,
        budget=budget,
        seed=seed,
        reference=lambda row: truth[row["case_id"]],
        reference_grid=True,
        physical_checks=checks,
    )
