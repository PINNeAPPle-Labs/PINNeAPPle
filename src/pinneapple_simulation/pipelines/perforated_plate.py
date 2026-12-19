"""Perforated plates: a static structural dataset in which the geometry is what changes.

A steel plate with one, two or three holes is clamped at one end and pulled and bent in its plane at the other. Every
hole has its own size, position, orientation and outline (a circle perturbed by its second and fourth harmonics), so
the topology and the shape differ from design to design and no short parameter vector describes them: a surrogate has
to read the geometry from the points. Displacement and von Mises stress come from :class:`SolidFEM` (3-D linear
elasticity, C3D8I) on a mapped hexahedral mesh, so no external mesher or solver is needed.

    from pinneapple_simulation.pipelines.perforated_plate import build_perforated_plate_dataset
    summary = build_perforated_plate_dataset(500, "runs/plates", parallel=4)

That call makes the benchmark of ``data/benchmark/perforated_plates_500``: the same designs, nodes and split.

The field has four channels, ``ux, uy, uz`` in metres and von Mises in pascals. They do not share a unit, so score the
displacement and the stress separately. A model reads the coordinates, two flags (clamped face, loaded face), the load
mix and the thickness; the hole parameters stay in ``meta``.

Limits: one material, small strain, in-plane loads, through holes, and a clamp whose corners are weakly singular, so
the stress beside it depends on the mesh.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

__all__ = ["PLATE_BOUNDS", "HOLE_BOUNDS", "EXTRA_CHANNELS", "FIELDS", "UNITS", "sample_plates", "split_plates", "plate_mesh",
           "solve_plate", "build_perforated_plate_dataset"]

LENGTH = 0.24                                   # m, the same for every plate
E, NU = 210e9, 0.3                              # steel
NOMINAL_STRESS = 100e6                          # Pa, of the gross section at the clamp

#: Plate variables: width and thickness in metres, and the angle of the load mix. ``cos`` scales a tension of
#: ``NOMINAL_STRESS``; ``sin`` scales a transverse force whose bending stress at the clamp is ``NOMINAL_STRESS``.
PLATE_BOUNDS = {"width": (0.08, 0.12), "thickness": (0.006, 0.014), "load_angle": (0.0, 2 * np.pi)}

#: Hole variables. Lengths are fractions of the shorter side of the hole's cell; with these bounds the outline stays
#: at least 12 % of that side away from the edge of the cell.
HOLE_BOUNDS = {"radius": (0.10, 0.22), "x": (-0.06, 0.06), "y": (-0.06, 0.06), "second": (0.0, 0.35),
               "fourth": (-0.08, 0.08), "rotation": (0.0, np.pi)}

EXTRA_CHANNELS = ("clamped", "loaded", "tension", "bending")
FIELDS = ("ux", "uy", "uz", "von_mises")

#: Units of the stored arrays, written into the metadata of every sample. The stored coordinates are normalised, so
#: they have no unit; ``points * coord_scale + coord_shift`` is in ``coordinate_unit``, which is metres.
UNITS = {"coordinates": "-", "ux": "m", "uy": "m", "uz": "m", "von_mises": "Pa"}


def sample_plates(n: int, seed: int = 0) -> list[dict]:
    """``n`` designs, a third with each hole count, from a Latin hypercube with independently permuted variables."""
    from scipy.stats import qmc

    bounds = [*PLATE_BOUNDS.values()] + [*HOLE_BOUNDS.values()] * 3
    unit = qmc.LatinHypercube(d=len(bounds), seed=np.random.default_rng(seed)).random(int(n))
    lo, hi = np.array(bounds).T
    rows = lo + (hi - lo) * unit
    k, m = len(PLATE_BOUNDS), len(HOLE_BOUNDS)
    out = []
    for i, row in enumerate(rows):
        holes = [dict(zip(HOLE_BOUNDS, map(float, row[k + h * m:k + (h + 1) * m]), strict=True))
                 for h in range(i % 3 + 1)]
        out.append({**dict(zip(PLATE_BOUNDS, map(float, row[:k]), strict=True)), "holes": holes})
    return out


def split_plates(n: int, seed: int = 0) -> dict[str, list[str]]:
    """Sample ids of the 80 / 10 / 10 split. The designs cycle through 1, 2 and 3 holes, so whole blocks of three keep
    the hole counts balanced in every split. An incomplete last block goes to the training set."""
    block = sorted(np.random.default_rng(seed).permutation((n + 2) // 3), key=lambda b: b == n // 3)
    tenth = max(1, round(len(block) / 10))
    part = {int(b): "test" if k < tenth else "val" if k < 2 * tenth else "train" for k, b in enumerate(block)}
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for i in range(n):
        splits[part[i // 3]].append(f"plate{i:04d}")
    return splits


def _outline(hole: dict, radius: float, angle: np.ndarray) -> np.ndarray:
    a = angle - hole["rotation"]
    return radius * (1 + hole["second"] * np.cos(2 * a) + hole["fourth"] * np.cos(4 * a))


def _cell(hole: dict, x0: float, length: float, width: float, nx: int, ny: int, nr: int):
    """One hole in a rectangle [x0, x0 + length] x [-width/2, width/2]: a ring of quadrilaterals along the rays."""
    side = min(length, width)
    centre = np.array([x0 + length / 2 + hole["x"] * side, hole["y"] * side])
    sx, sy = np.linspace(0, 1, nx, endpoint=False), np.linspace(0, 1, ny, endpoint=False)
    x1, w = x0 + length, width / 2
    outer = np.concatenate([np.c_[x0 + length * sx, np.full(nx, -w)], np.c_[np.full(ny, x1), -w + width * sy],
                            np.c_[x1 - length * sx, np.full(nx, w)], np.c_[np.full(ny, x0), w - width * sy]])
    ray = outer - centre
    angle = np.arctan2(ray[:, 1], ray[:, 0])
    inner = centre + _outline(hole, hole["radius"] * side, angle)[:, None] * np.c_[np.cos(angle), np.sin(angle)]
    growth = 1.15 ** (14 / nr)                                            # the same grading at every refinement
    t = (growth ** np.arange(nr + 1) - 1) / (growth ** nr - 1)
    points = inner[:, None] * (1 - t)[None, :, None] + outer[:, None] * t[None, :, None]
    ring = len(outer)
    i, j = (g.ravel() for g in np.meshgrid(np.arange(ring), np.arange(nr), indexing="ij"))
    k = (i + 1) % ring
    quads = np.c_[i * (nr + 1) + j, i * (nr + 1) + j + 1, k * (nr + 1) + j + 1, k * (nr + 1) + j]
    return points.reshape(-1, 2), quads


def plate_mesh(design: dict, refine: float = 1.0, layers: int = 2):
    """Mapped hexahedral mesh of a design: one ring of elements per hole, joined along the cell edges. ``refine``
    scales the divisions in the plane, ``layers`` is the number of elements through the thickness."""
    from pinneapple_simulation.numerical_solvers.solid_fem import HexMesh

    holes = design["holes"]
    length = design.get("length", LENGTH)
    nx, ny = round(48 * refine / len(holes)), round(16 * refine)
    nr, nz = round(14 * refine), int(layers)
    plane, quads, start = [], [], 0
    for h, hole in enumerate(holes):
        p, q = _cell(hole, h * length / len(holes), length / len(holes), design["width"], nx, ny, nr)
        plane.append(p)
        quads.append(q + start)
        start += len(p)
    plane, quads = np.concatenate(plane), np.concatenate(quads)
    _, first, inverse = np.unique(np.round(plane / 1e-9).astype(np.int64), axis=0, return_index=True,
                                  return_inverse=True)                       # the edge two cells share
    plane, quads = plane[first], inverse.ravel()[quads]
    n = len(plane)
    z = np.linspace(-0.5, 0.5, nz + 1) * design["thickness"]
    nodes = np.c_[np.tile(plane, (nz + 1, 1)), np.repeat(z, n)]
    elements = np.concatenate([np.c_[quads + layer * n, quads + (layer + 1) * n] for layer in range(nz)])
    return HexMesh(nodes, elements, size=(length, design["width"], design["thickness"]))


def solve_plate(design: dict, refine: float = 1.0, layers: int = 2) -> dict:
    """Solve one design: nodes, the four field channels, the input channels and the force balance."""
    from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM

    mesh = plate_mesh(design, refine, layers)
    length, width, thickness = mesh.size
    tension, bending = np.cos(design["load_angle"]), np.sin(design["load_angle"])
    force = np.array([tension * NOMINAL_STRESS * width * thickness,
                      bending * NOMINAL_STRESS * thickness * width ** 2 / (6 * length), 0.0])
    clamped, loaded = mesh.nodes_on(x=0.0), mesh.nodes_on(x=length)
    result = SolidFEM(mesh, E=E, nu=NU).fix(clamped).load_face(loaded, force).solve()
    extra = np.zeros((len(mesh.nodes), len(EXTRA_CHANNELS)))
    extra[clamped, 0] = extra[loaded, 1] = 1.0
    extra[:, 2], extra[:, 3] = tension, bending
    values = np.c_[result.u, result.von_mises]
    if not np.isfinite(values).all():
        raise FloatingPointError("the solution is not finite")
    balance = np.linalg.norm(result.reactions[clamped].sum(0) + force) / np.linalg.norm(force)
    return {"design": design, "points": mesh.nodes, "values": values, "extra": extra, "elements": mesh.elements,
            "force_balance": float(balance), "stress": result.stress}


def _worker(design: dict, refine: float) -> dict:
    try:
        out = solve_plate(design, refine)
        return {k: out[k] for k in ("design", "points", "values", "extra", "force_balance")}
    except Exception as exc:
        return {"design": design, "error": f"{type(exc).__name__}: {exc}"}


def build_perforated_plate_dataset(n_designs: int, out_dir: str, *, seed: int = 0, parallel: int = 1,
                                   refine: float = 1.0, max_nodes: int | None = 2048, verbose: bool = True) -> dict:
    """Solve ``n_designs`` plates and write ``perforated_plates.npz`` (a ``FieldDataset``, split by
    :func:`split_plates`) and ``campaign.json``. Returns the summary. Raises ``RuntimeError``, and writes nothing, if
    the designs that failed to solve leave a split empty.

    ``max_nodes`` nodes of every mesh are kept, drawn at random but reproducibly; ``None`` keeps the full meshes."""
    from pinneapple_arena.fieldbench.protocol import (
        FieldDataset,
        FieldSample,
        normalize_geometry,
        subsample_nodes,
    )

    if n_designs < 30:
        raise ValueError("at least 30 designs, so that every split holds every hole count")
    os.makedirs(out_dir, exist_ok=True)
    designs = sample_plates(n_designs, seed)
    started = time.time()
    if parallel > 1:
        with ProcessPoolExecutor(parallel) as pool:
            results = list(pool.map(_worker, designs, [refine] * n_designs, chunksize=4))
    else:
        results = [_worker(d, refine) for d in designs]
    samples, failures = [], []
    for i, r in enumerate(results):
        if "error" in r:
            failures.append({"index": i, "error": r["error"]})
            continue
        samples.append(FieldSample(
            id=f"plate{i:04d}", points=r["points"].astype(np.float32), values=r["values"].astype(np.float32),
            category=f"{len(r['design']['holes'])} hole(s)", extra=r["extra"].astype(np.float32),
            thickness=np.full(len(r["points"]), r["design"]["thickness"] / 0.01, np.float32),
            meta={"design": r["design"], "geometry_id": f"plate{i:04d}", "fields": list(FIELDS),
                  "units": dict(UNITS), "coordinate_unit": "m", "extra_channels": list(EXTRA_CHANNELS),
                  "force_balance": r["force_balance"]}))
    if not samples:
        raise RuntimeError(f"no design was solved: {failures[:3]}")
    solved = {s.id for s in samples}
    splits = {k: [i for i in ids if i in solved] for k, ids in split_plates(n_designs, seed).items()}
    dataset = normalize_geometry(FieldDataset(name=f"perforated_plates[{len(samples)}]", samples=samples,
                                              splits=splits))
    if max_nodes is not None:
        dataset = subsample_nodes(dataset, max_nodes)
    empty = [k for k, ids in splits.items() if not ids]
    if empty:
        raise RuntimeError(f"no solved design is left in {', '.join(empty)}: {failures[:3]}")
    dataset.validate_grouped_splits()
    path = os.path.join(out_dir, "perforated_plates.npz")
    dataset.save(path)
    nodes = [s.n_points for s in samples]
    summary = {"file": os.path.basename(path), "n_samples": len(samples), "failures": failures, "seed": seed,
               "refine": refine, "splits": {k: len(v) for k, v in splits.items()}, "nodes": [min(nodes), max(nodes)],
               "max_nodes": max_nodes,
               "worst_force_balance": max(s.meta["force_balance"] for s in samples),
               "solver": "SolidFEM, C3D8I, linear elasticity", "E_Pa": E, "nu": NU, "length_m": LENGTH,
               "nominal_stress_Pa": NOMINAL_STRESS, "seconds": round(time.time() - started, 1)}
    with open(os.path.join(out_dir, "campaign.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "splits": splits, "designs": designs}, fh, indent=1)
    if verbose:
        print(json.dumps(summary))
    return summary
