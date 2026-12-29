"""One-step graph convolution baseline for fixed topology displacement histories."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from .bundle import load

_EDGES = {
    "line": [(0, 1)], "triangle": [(0, 1), (1, 2), (2, 0)],
    "tetra": [(i, j) for i in range(4) for j in range(i)],
    "hexahedron": [(i + k, (i + 1) % 4 + k) for k in (0, 4) for i in range(4)]
    + [(i, i + 4) for i in range(4)],
}


def trajectory(index, *, for_training=True):
    """Read a single equally spaced window exported by run_ppf_series."""
    index = Path(index)
    header = json.loads(index.read_text(encoding="utf-8"))
    rows = header["frames"]
    dt = np.diff([row["frame"] for row in rows])
    if not rows or np.any(dt <= 0) or (for_training and (len(dt) < 2 or np.any(dt != dt[0]))):
        raise ValueError("Select at least three equally spaced frames")
    fields = []
    for row in rows:
        folder = (index.parent / row["path"]).resolve()
        if folder.parent != index.parent.resolve():
            raise ValueError("Expected a direct child directory")
        b = load(folder)
        if b.digest() != row["digest"]:
            raise ValueError("Series digest mismatch")
        if b.manifest.geometry.units != header["length_unit"]:
            raise ValueError("Geometry unit changed")
        x = b.array("mesh:nodes")
        cells = [(block.type, b.array(block.data.key)) for block in b.manifest.mesh.blocks]
        if not fields:
            points, blocks = x, cells
        elif (not np.array_equal(points, x) or len(blocks) != len(cells)
              or any(a != c or not np.array_equal(y, z) for (a, y), (c, z) in zip(blocks, cells))):
            raise ValueError("Reference mesh changed")
        fields.append(b.field_array("DISP"))
    return points, blocks, np.stack(fields)


def neighbors(n, blocks):
    """Row-normalized adjacency without face or body diagonals."""
    pairs = np.concatenate([np.asarray(c)[:, _EDGES[k]].reshape(-1, 2) for k, c in blocks])
    i, j = pairs.T
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    graph = graph + graph.T
    graph.data.fill(1)
    return graph.multiply(1 / np.maximum(graph.sum(axis=1), 1)).tocsr()


def features(points, graph, u, scale):
    """Messages are neighbor means of displacement and last increment."""
    state = np.concatenate((u[1:-1], np.diff(u, axis=0)[:-1]), axis=-1) / scale
    mean = np.stack([graph @ frame for frame in state])
    xyz = (points - points.mean(0)) / max(np.ptp(points, axis=0).max(), 1e-12)
    return np.concatenate((state, mean - state, np.broadcast_to(xyz, state.shape[:2] + (3,)),
                           np.ones(state.shape[:2] + (1,))), axis=-1)


def train(points, blocks, runs, *, seed=42, iterations=1000):
    """Fit a tanh graph convolution with linear readout on training trajectories only."""
    graph = neighbors(len(points), blocks)
    runs = [np.asarray(u, dtype=float) for u in runs]
    if not runs or any(u.ndim != 3 or u.shape[1:] != points.shape or len(u) < 3
                       or not np.isfinite(u).all() for u in runs):
        raise ValueError("Expected finite (frames, nodes, 3) training arrays")
    scale = max(float(np.abs(np.diff(u, axis=0)).max()) for u in runs)
    if not scale:
        raise ValueError("No motion to learn")
    x = np.vstack([features(points, graph, u, scale).reshape(-1, 16) for u in runs])
    y = np.vstack([np.diff(u, n=2, axis=0).reshape(-1, 3) / scale for u in runs])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), min(len(x), 24000), replace=False)
    x, y = x[idx], y[idx]

    def loss(w):
        a, b = w[:256].reshape(16, 16), w[256:].reshape(16, 3)
        h = np.tanh(x @ a)
        err = h @ b - y
        grad = np.r_[(x.T @ ((err @ b.T) * (1 - h*h))).ravel(), (h.T @ err).ravel()]
        return (err**2).sum() / len(x), 2 * grad / len(x)

    fit = minimize(loss, rng.normal(0, 0.1, 304), jac=True, method="L-BFGS-B",
                   options={"maxiter": iterations, "ftol": 1e-13})
    if not np.isfinite(fit.fun) or (not fit.success and fit.status != 1):
        raise RuntimeError(fit.message)
    return dict(w=fit.x, scale=scale, iterations=fit.nit, converged=fit.success)


def predict(points, blocks, history, model):
    """Predict one next frame per consecutive pair, with no target frame as input."""
    u = np.asarray(history, dtype=float)
    if u.ndim != 3 or u.shape[1:] != points.shape or len(u) < 2:
        raise ValueError("Expected at least two displacement frames")
    w = model["w"]
    x = features(points, neighbors(len(points), blocks), np.concatenate([u, u[-1:]]), model["scale"])
    correction = np.tanh(x @ w[:256].reshape(16, 16)) @ w[256:].reshape(16, 3)
    return 2*u[1:] - u[:-1] + model["scale"] * correction
