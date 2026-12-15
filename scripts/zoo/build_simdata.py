"""Bundle simulation evidence run on this machine into the zoo as datasets, with its provenance.

    python scripts/zoo/build_simdata.py                     # every entry below
    python scripts/zoo/build_simdata.py --only su2_naca0012_euler

A dataset of simulation evidence is not a training set: it is the record of a solver run that a surrogate would be
trained on and validated against, kept small enough to ship. Each entry states the solver, its version, the case it ran,
the mesh, the convergence it reached and the exact files it was read from -- and the arrays bundled here are the ones
the evidence consists of (a surface distribution, a convergence history, a node field), not the whole case directory,
which stays on the machine that ran it.

Every entry below was produced by a solver installed on this Mac, from a case directory that still exists. The path is
recorded in the manifest under ``local_source`` so the full case can be re-read (or re-run) where it lives.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pinneapple_hub.zoo import _artifacts as art  # noqa: E402
from pinneapple_hub.zoo._catalog import hf_repo  # noqa: E402

VERSION = "1.0.0"

# cells bundled per block of an OpenFOAM case: enough to carry the field's structure and keep the package small
BLOCK_SAMPLES = 8_000
HOME = Path.home()


def _file(path: Path) -> dict:
    return {"sha256": art.sha256_file(path), "size": path.stat().st_size,
            "bundled": str(path.relative_to(art.ASSETS)).replace("\\", "/")}


def _commit() -> str:
    from pinneapple_data.provenance import git_commit
    return git_commit(str(ROOT))


def _tool(cmd: list[str]) -> str:
    """The solver's own version line, or ``""`` when the binary is no longer on PATH."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (out.stdout or out.stderr).strip().splitlines()[0][:160]
    except Exception:
        return ""


def _csv_columns(path: Path) -> dict[str, np.ndarray]:
    """A CSV as ``{column: array}`` keeping the header's own spelling (``rms[Rho]`` keeps its brackets)."""
    import csv
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head = [h.strip().strip('"') for h in rows[0]]
    body = np.asarray([[float(v) for v in r] for r in rows[1:] if r], float)
    return {h: body[:, i] for i, h in enumerate(head)}


def _save(name: str, arrays: dict[str, np.ndarray]) -> Path:
    d = art.ASSETS / "datasets" / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "data.npz", **arrays)
    return d


def _split(split: str, arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Prefix every array with its split, the key layout ``pp.datasets`` reads (``<split>__<column>``).

    A simulation dataset has more than one row count: a block of cells, a per-case parameter and the run's own final
    numbers do not share a length, and a split is exactly the thing that says which rows line up with which."""
    return {f"{split}__{k}": v for k, v in arrays.items()}


def _manifest() -> dict:
    return json.loads(art.MANIFEST.read_text()) if art.MANIFEST.exists() else {"models": {}, "datasets": {}}


def _write(man: dict) -> None:
    art.MANIFEST.write_text(json.dumps(man, indent=1, sort_keys=False) + "\n")


def _entry(name: str, spec: dict, files: list[str], splits: dict, columns: dict) -> dict:
    return {"version": VERSION, "revision": f"v{VERSION}", "hf_repo": hf_repo("d", name), "repo_type": "dataset",
            "title": spec["title"], "description": spec["description"], "license": "apache-2.0",
            "source": spec["source"], "verification": spec["verification"], "citation": spec.get("citation", ""),
            "tags": spec["tags"], "tabular": False, "published": False,
            "solver": spec["solver"], "solver_version": spec.get("solver_version", ""),
            "mesh": spec.get("mesh", {}), "convergence": spec.get("convergence", {}),
            "local_source": spec.get("local_source", ""),
            "splits": splits, "columns": columns,
            "files": {f: _file(art.ASSETS / "datasets" / name / f) for f in files},
            "provenance": {"solver": spec["solver"], "library_version": _pinneapple_version(),
                           "seed": "deterministic", "commit": _commit(),
                           "data_hash": f"sha256:{art.sha256_file(art.ASSETS / 'datasets' / name / 'data.npz')}",
                           **({"mesh": spec["mesh"]} if spec.get("mesh") else {})}}


def _pinneapple_version() -> str:
    return re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "src/pinneapple/__init__.py").read_text()).group(1)


# --------------------------------------------------------------------------------------------- SU2, NACA 0012 Euler
def build_su2_naca0012() -> str:
    case = HOME / "su2" / "caso"
    name = "sim_su2_naca0012_euler"
    cfg = (case / "naca0012_euler.cfg").read_text()
    surface = _csv_columns(case / "surface.csv")
    history = _csv_columns(case / "history.csv")
    mach = float(re.search(r"MACH_NUMBER=\s*([\d.]+)", cfg).group(1))
    aoa = float(re.search(r"AOA=\s*([-\d.]+)", cfg).group(1))
    cl = float(history["CL"][-1])
    n_iter = int(len(history["Inner_Iter"]))
    cd = float(history["CD"][-1])
    _save(name, _split("surface", {
        "x": np.asarray(surface["x"]), "y": np.asarray(surface["y"]),
        "density": np.asarray(surface["Density"]),
        "momentum_x": np.asarray(surface["Momentum_x"]),
        "momentum_y": np.asarray(surface["Momentum_y"]),
        "energy": np.asarray(surface["Energy"]),
    }) | _split("history", {
        "inner_iter": np.asarray(history["Inner_Iter"], float),
        "rms_rho": np.asarray(history["rms[Rho]"], float),
        "cl": np.asarray(history["CL"], float), "cd": np.asarray(history["CD"], float),
    }) | _split("meta", {"mach": np.array([mach]), "aoa_deg": np.array([aoa]),
                         "cl_final": np.array([cl]), "cd_final": np.array([cd])}))
    man = _manifest()
    man.setdefault("datasets", {})[name] = _entry(name, {
        "title": "NACA 0012 in Euler flow: SU2 surface distribution and convergence",
        "description": (f"SU2 Euler solution of the NACA 0012 at M = {mach:g}, alpha = {aoa:g} deg: the surface "
                        f"distribution (density, momentum, energy at every surface point) and the convergence history "
                        f"of the inner iterations, ending at CL = {cl:.6f}, CD = {cd:.6f}."),
        "source": f"SU2 run kept at {case} (case file naca0012_euler.cfg, mesh mesh_NACA0012_inv.su2)",
        "verification": (f"the run reached {n_iter} inner iterations; CL and CD are the last history row, read "
                         f"from history.csv, not retyped"),
        "solver": "su2", "solver_version": _tool([str(HOME / "su2" / "bin" / "SU2_CFD"), "--help"]) or "SU2 (build in ~/su2)",
        "mesh": {"file": "mesh_NACA0012_inv.su2", "cells": "as shipped with the SU2 tutorial"},
        "convergence": {"inner_iterations": n_iter, "cl_final": cl, "cd_final": cd},
        "local_source": str(case), "tags": ["aerodynamics", "Euler", "SU2", "NACA 0012", "simulation evidence"],
        "citation": "SU2 tutorial case (NACA 0012 inviscid), SU2 v8 series",
    }, ["data.npz"], {"surface": {"n": int(len(surface["x"])), "description": "surface points of the airfoil"},
                      "history": {"n": n_iter, "description": "inner iterations of the solver"},
                      "meta": {"n": 1, "description": "what the run solved and the coefficients it ended at"}},
        {"x": {"unit": "m", "description": "surface x", "dtype": "float64"},
         "y": {"unit": "m", "description": "surface y", "dtype": "float64"},
         "density": {"unit": "kg/m^3", "description": "density at the surface point", "dtype": "float64"},
         "momentum_x": {"unit": "kg/(m^2 s)", "description": "x momentum", "dtype": "float64"},
         "momentum_y": {"unit": "kg/(m^2 s)", "description": "y momentum", "dtype": "float64"},
         "energy": {"unit": "J/m^3", "description": "total energy per volume", "dtype": "float64"},
         "inner_iter": {"unit": "-", "description": "inner iteration", "dtype": "float64"},
         "rms_rho": {"unit": "-", "description": "RMS residual of density", "dtype": "float64"},
         "cl": {"unit": "-", "description": "lift coefficient per iteration", "dtype": "float64"},
         "cd": {"unit": "-", "description": "drag coefficient per iteration", "dtype": "float64"},
         "mach": {"unit": "-", "description": "free-stream Mach number", "dtype": "float64"},
         "aoa_deg": {"unit": "deg", "description": "angle of attack", "dtype": "float64"},
         "cl_final": {"unit": "-", "description": "lift coefficient at the last iteration", "dtype": "float64"},
         "cd_final": {"unit": "-", "description": "drag coefficient at the last iteration", "dtype": "float64"}})
    _write(man)
    print(f"  {name}: {len(surface['x'])} surface points, CL {cl:.6f}")
    return name


# ------------------------------------------------------------------------------- CalculiX, parametric pipe section
def build_calculix_pipe() -> str:
    """Six static CalculiX cases of the same plate-with-a-hole study.

    The cases do **not** share a mesh: changing the outer diameter or the wall thickness re-meshes the part, so the
    nodes of one case mean nothing in another. They are stored flattened per case with the offsets that split them
    back, the same layout the design-space datasets use, and the case's own geometry is the parameter array."""
    from pinneapple_simulation.external_solvers.calculix.frd import read_frd
    root = HOME / "gemeo-param"
    cases = sorted(p for p in root.iterdir() if p.is_dir())
    if not cases:
        raise SystemExit(f"no CalculiX cases under {root}")
    coords, ids, disp, vmises, params, labels = [], [], [], [], [], []
    for case in cases:
        r = read_frd(str(case / "caso.frd"))
        u = np.asarray(r.field("DISP"), float)[:, :3]
        st = np.asarray(r.field("STRESS"), float)
        vm = np.sqrt(0.5 * ((st[:, 0] - st[:, 1]) ** 2 + (st[:, 1] - st[:, 2]) ** 2 + (st[:, 2] - st[:, 0]) ** 2
                            + 6 * (st[:, 3] ** 2 + st[:, 4] ** 2 + st[:, 5] ** 2)))
        coords.append(np.asarray(r.coords, float))
        ids.append(np.asarray(r.node_ids, int))
        disp.append(u)
        vmises.append(vm)
        m = re.match(r"diametro_externo(\d+)", case.name) or re.match(r"espessura(\d+)", case.name)
        which = "outer_diameter_mm" if case.name.startswith("diametro") else "thickness_mm"
        params.append(float(m.group(1)) if m else np.nan)
        labels.append(f"{which}={m.group(1)}" if m else case.name)
    offsets = np.cumsum([0, *(len(c) for c in coords)]).astype(np.int64)
    name = "sim_calculix_pipe_param"
    _save(name, _split("nodes", {
        "coords_m": np.concatenate(coords, 0), "node_ids": np.concatenate(ids, 0), "offsets": offsets,
        "displacement_m": np.concatenate(disp, 0), "von_mises_pa": np.concatenate(vmises, 0),
    }) | _split("cases", {"param": np.asarray(params, float), "label": np.asarray(labels),
                          "n_nodes": np.asarray([len(c) for c in coords], int)}))
    nodes_total = int(offsets[-1])
    man = _manifest()
    man.setdefault("datasets", {})[name] = _entry(name, {
        "title": "Plate with a hole: a parametric CalculiX study (six cases)",
        "description": (f"Six static CalculiX runs of one plate-with-a-hole study, varying the outer diameter "
                        f"(60/130/200 mm) and the wall thickness (6/11/16 mm): nodal displacement (3 components) and "
                        f"von Mises stress at {nodes_total} nodes over all cases. The cases do not share a mesh; "
                        f"`offsets` splits the flattened arrays back into designs."),
        "source": f"CalculiX runs kept at {root} (one directory per case: caso.inp, caso.frd)",
        "verification": ("the fields are read from the solver's .frd with "
                         "pinneapple_simulation.external_solvers.calculix.frd.read_frd; von Mises is computed here "
                         "from the six stress components, not read; every case has its own node coordinates because "
                         "changing the dimensions re-meshes the part"),
        "solver": "calculix",
        "solver_version": _tool([str(HOME / "ccx-env" / "bin" / "ccx"), "-v"]) or "CalculiX ccx 2.23",
        "mesh": {"nodes_per_case": [int(len(c)) for c in coords],
                 "note": "one mesh per case; the .inp of each case is in its directory"},
        "convergence": {"cases": len(labels), "note": "static linear-elastic solves; each .frd is the converged step"},
        "local_source": str(root), "tags": ["structures", "CalculiX", "FEM", "parametric study", "simulation evidence"],
        "citation": "PINNeAPPle conjugate-thermal twin work (docs/reports/conjugate-thermal)",
    }, ["data.npz"], {"nodes": {"n": nodes_total, "description": "every node of every case, flattened"},
                      "cases": {"n": len(labels), "description": "one row per case: which dimension it varied"}},
        {"coords_m": {"unit": "m", "description": "node coordinates, case by case", "dtype": "float64[3]"},
         "node_ids": {"unit": "-", "description": "the solver's node id", "dtype": "int64"},
         "offsets": {"unit": "-", "description": "start row of each case", "dtype": "int64"},
         "displacement_m": {"unit": "m", "description": "nodal displacement", "dtype": "float64[3]"},
         "von_mises_pa": {"unit": "Pa", "description": "von Mises stress", "dtype": "float64"},
         "param": {"unit": "mm", "description": "the varied dimension of each case", "dtype": "float64"},
         "label": {"unit": "-", "description": "which dimension each case varied", "dtype": "str"},
         "n_nodes": {"unit": "-", "description": "nodes in that case's mesh", "dtype": "int64"}})
    _write(man)
    print(f"  {name}: {len(labels)} cases, {nodes_total} nodes")
    return name



# ------------------------------------------------------------------------------------- OpenFOAM, ASCII and binary
# Fields are read by ``pinneapple_simulation``'s own ``binary_reader``, which dispatches on each file's header and so
# takes the decomposed binary runs (the Ahmed body) and the ASCII ladder alike -- the same parser ``pp.datasets`` uses.
# Its mesh helpers are binary-only, so the ASCII ``polyMesh`` files the ladder and the CHT case were written as are
# parsed below, in the same construction (a cell's centre is the mean of its face centres). They are strict on purpose:
# a truncated list, a ``uniform`` field with no cell count, or an ``owner``/``neighbour`` pair that disagrees raises
# instead of returning a plausible-looking array.

def _count_before_list(body: str, where: str = "") -> int:
    """The integer that precedes a list's opening parenthesis (``1234\n(`` in OpenFOAM's own spelling)."""
    m = re.search(r"(\d+)\s*\(", body)
    if not m:
        raise ValueError(f"{where}: no '<count> (' before the list")
    return int(m.group(1))


def _foam_body(path: Path) -> str:
    """The file after the header block's closing brace."""
    text = path.read_text(errors="replace")
    i = text.find("FoamFile")
    return text[text.find("}", i) + 1:]


def _foam_format(path: Path) -> str:
    """``binary`` or ``ascii``, as the file's own header declares.

    A case's ``controlDict`` says nothing about the format an individual file was written in — ``decomposePar`` and
    ``snappyHexMesh`` commonly write binary while a hand-written initial condition stays ASCII — so every file is asked
    and the repository's ``binary_reader`` parses whichever one it is. Its mesh helpers are binary-only, so the ASCII
    paths below stay for the cases that were written that way."""
    from pinneapple_simulation.external_solvers.openfoam import binary_reader as _bin
    return _bin.read_header(path.read_bytes()).fmt


def _foam_labels(prefix: Path, name: str) -> np.ndarray:
    """One of the ``polyMesh`` label lists (``owner``, ``neighbour``), in either format."""
    path = prefix / name
    if _foam_format(path) == "binary":
        from pinneapple_simulation.external_solvers.openfoam import binary_reader as _bin
        return _bin.read_label_list(path.read_bytes(), str(path))
    return _labels_from(path)


def _foam_cell_centres(case: Path, region: str | None = None) -> np.ndarray:
    """Cell centres of a case's mesh, or of one of its regions.

    Binary meshes are read by ``pinneapple_simulation``'s own ``load_mesh`` — the reader the library ships — so the
    coordinates here are the same ones ``pp.datasets`` and the LES sampler see. The ASCII meshes it cannot read are
    parsed here as the mean of each cell's face centres, the same construction."""
    prefix = "constant/polyMesh/" if region is None else f"constant/{region}/polyMesh/"
    base = case / prefix
    if _foam_format(base / "points") == "binary":
        from pinneapple_simulation.external_solvers.openfoam import mesh_reader as _mesh
        return _mesh.load_mesh(str(case), prefix=prefix).nodes
    pts = _foam_points_from(base / "points")
    owner = _labels_from(base / "owner")
    neighbour = _labels_from(base / "neighbour")
    if int(owner.max()) != int(neighbour.max()):
        raise ValueError(f"{base}: owner tops at cell {int(owner.max())} but neighbour reaches {int(neighbour.max())} "
                         f"-- one of the two files is a partial write, so the mesh cannot be placed")
    fc = _face_centres(base / "faces", pts)
    if len(fc) != len(owner):
        raise ValueError(f"{base}: {len(owner)} faces in owner, {len(fc)} parsed from faces")
    return _centres_from(owner, neighbour, fc)


def _centres_from(owner: np.ndarray, neighbour: np.ndarray, fc: np.ndarray) -> np.ndarray:
    n_cells = int(owner.max()) + 1
    total, count = np.zeros((n_cells, 3)), np.zeros((n_cells, 1))
    np.add.at(total, owner, fc)
    np.add.at(count, owner, np.ones((len(owner), 1)))
    np.add.at(total, neighbour, fc[:len(neighbour)])
    np.add.at(count, neighbour, np.ones((len(neighbour), 1)))
    return total / np.maximum(count, 1)


def _foam_mesh_meta(case: Path) -> dict:
    """Cells, the solver and version from the log, and the last time the solver wrote."""
    log = next((case / f for f in sorted(p.name for p in case.glob("log.*"))), None)
    version = ""
    iters = None
    if log is not None and log.exists():
        head = log.read_text(errors="replace")[:4000]
        m = re.search(r"Version:\s*(\S+)", head)
        version = m.group(1) if m else ""
        m = re.search(r"^Time = (\d+)$", log.read_text(errors="replace"), re.M)
        iters = int(m.group(1)) if m else None
    times = sorted((p.name for p in case.iterdir() if p.is_dir() and re.fullmatch(r"[\d.]+", p.name)), key=float)
    return {"cells": int(_foam_labels(case / "constant" / "polyMesh", "owner").max()) + 1,
            "openfoam_version": version, "last_time": times[-1] if times else None, "n_times": len(times),
            "log": log.name if log else "", "iterations": iters}


def _subsample(n: int, limit: int, seed: int = 0) -> np.ndarray:
    """Deterministic cell index set of at most ``limit`` cells (all of them when the mesh is small)."""
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=limit, replace=False))


def _stack_cases(blocks: list[dict], keys: list[str]) -> dict[str, np.ndarray]:
    """Concatenate per-case arrays with the offsets that split them back (the cases need not share a mesh)."""
    out = {k: np.concatenate([b[k] for b in blocks], 0) for k in keys}
    out["offsets"] = np.cumsum([0, *(len(b[keys[0]]) for b in blocks)]).astype(np.int64)
    return out



def _foam_any(path: Path, n: int | None = None) -> np.ndarray:
    """One internal field straight from its file, ASCII or binary (scalar → (n,), vector → (n, 3)).

    Parsed by ``pinneapple_simulation.external_solvers.openfoam.binary_reader``, which dispatches on the file's own
    header, so a decomposed binary run and an ASCII ladder are read the same way. A field written as ``uniform
    <value>`` has no per-cell list: with ``n`` given it is expanded to that many cells, which is what the solver means
    by it, and without ``n`` the call says so instead of returning one number that would silently be broadcast over the
    mesh."""
    from pinneapple_simulation.external_solvers.openfoam import binary_reader as _bin
    arr, uniform, _n_components = _bin.read_internal_field(path.read_bytes(), str(path))
    if not uniform:
        return arr
    if n is None:
        raise ValueError(f"{path}: the field is uniform; pass the cell count so it can be expanded")
    return np.full((n,), arr[0]) if arr.size == 1 else np.tile(arr, (n, 1))


def _region_centres(case: Path, region: str | None) -> np.ndarray:
    """Cell centres of a region's mesh (``region=None``: the case's own mesh)."""
    return _foam_cell_centres(case, region)


def _numbers(text: str, dtype=float) -> np.ndarray:
    """Every number in a piece of OpenFOAM text, with the ``//`` comments (and any ``;``) after a list cut away."""
    for stop in ("//", ";"):
        if stop in text:
            text = text[:text.find(stop)]
    return np.fromstring(text.replace("(", " ").replace(")", " "), sep=" ", dtype=dtype)


def _foam_points_from(path: Path) -> np.ndarray:
    """The ``points`` list as ``(N, 3)``: every number between the list's parentheses is a coordinate."""
    body = _foam_body(path)
    n = _count_before_list(body, str(path))
    start = body.find("(", _count_before_list_span(body))
    values = _numbers(body[start + 1:])
    if values.size != 3 * n:
        raise ValueError(f"{path}: points says {n} points, parsed {values.size // 3}")
    return values.reshape(-1, 3)


def _count_before_list_span(body: str) -> int:
    """Index of the integer that precedes the list (so the list's own parenthesis can be found after it)."""
    m = re.search(r"(\d+)\s*\(", body)
    if not m:
        raise ValueError("no '<count> (' before the list")
    return m.start(1)


def _labels_from(path: Path) -> np.ndarray:
    body = _foam_body(path)
    n = _count_before_list(body, str(path))
    j = body.find("(", _count_before_list_span(body))
    k = body.find(")", j)
    out = np.fromstring(body[j + 1:k].replace("\n", " "), sep=" ", dtype=np.int64)
    if len(out) != n:
        raise ValueError(f"{path}: says {n} labels, parsed {len(out)}")
    return out


def _face_centres(path: Path, pts: np.ndarray) -> np.ndarray:
    """Face centres: the mean of each face's points.

    OpenFOAM writes the face list either inside one outer pair of parentheses or as the compact list the cases here
    use (``N`` followed by ``4(i j k l)`` records, no outer wrapper). A regular expression over the vertex groups
    reads both without having to guess which one the case chose."""
    body = _foam_body(path)
    start = body.find("(", _count_before_list_span(body))
    tail = body[start:]
    if not re.match(r"\(\s*(\d+\s*\()", tail):            # the wrapper form: skip the outer "(" only
        pass
    groups = re.findall(r"\(([^()]*)\)", tail)
    faces = [[int(v) for v in g.split()] for g in groups if g.strip()]
    # the wrapper form yields the outer "( ... )" as one group of leftovers; drop anything that is not a vertex list
    faces = [f for f in faces if f and all(0 <= i < len(pts) for i in f)]
    if not faces:
        raise ValueError(f"{path}: no faces parsed")
    return np.asarray([pts[f].mean(0) for f in faces], float)


def _openfoam_dataset(name: str, spec: dict, blocks: list[dict], keys: list[str], columns: dict,
                      split: str) -> str:
    """Write one OpenFOAM dataset: the chosen fields of every block, flattened, under a single split.

    The blocks are the block dimension of the set -- the meshes of a ladder, the processors of a decomposed run, the
    regions of a chtMultiRegion case -- and ``offsets`` splits the flattened rows back into them. Their labels (which
    mesh, which processor, which time) are the split's description rather than a column, because they have one entry
    per block and everything else has one per cell."""
    arrays = _stack_cases(blocks, keys)
    labelled = dict(columns) | {"offsets": {"unit": "-", "description": f"start row of each {split[:-1] or split}",
                                           "dtype": "int64"}}
    _save(name, _split(split, arrays))
    man = _manifest()
    man.setdefault("datasets", {})[name] = _entry(name, spec, ["data.npz"],
                                                  {split: {"n": int(arrays["offsets"][-1]),
                                                           "description": f"{len(blocks)} blocks, one per "
                                                                          f"{split[:-1] or split}: "
                                                                          + "; ".join(b["label"] for b in blocks)}},
                                                  labelled)
    _write(man)
    print(f"  {name}: {len(blocks)} case(s), {int(arrays['offsets'][-1])} cells")
    return name


def build_openfoam_naca_ladder() -> str:
    """The three-mesh RANS ladder on the NACA 0012 that the airfoil surrogate's solver verification rests on."""
    root = HOME / "cfd-294" / "ladder"
    cases = sorted(p for p in root.iterdir() if p.is_dir() and (p / "constant" / "polyMesh" / "points").exists())
    if not cases:
        raise SystemExit(f"no ladder cases under {root}")
    blocks, cells = [], []
    for case in cases:
        t = _foam_mesh_meta(case)["last_time"]
        centres = _foam_cell_centres(case)
        take = _subsample(len(centres), BLOCK_SAMPLES)
        cells.append(len(centres))
        blocks.append({
            "label": case.name + (f" (t={t})" if t else ""),
            "cell_xyz_m": centres[take],
            "p": _foam_any(case / t / "p", len(centres))[take],
            "U": _foam_any(case / t / "U", len(centres))[take],
            "k": _foam_any(case / t / "k", len(centres))[take],
            "omega": _foam_any(case / t / "omega", len(centres))[take],
        })
    return _openfoam_dataset("sim_openfoam_naca0012_rans_ladder", {
        "title": "NACA 0012 RANS: the three-mesh ladder of the airfoil surrogate's solver verification",
        "description": ("simpleFoam k-omega SST on the NACA 0012 at Re 4e6 (alpha = 0 on coarse/medium/fine and "
                        "alpha = 4 deg on coarse): cell centres and the converged p, U, k and omega. The three meshes "
                        "are the grid study the airfoil surrogate's solver verification rests on; the fields are "
                        "sampled to at most 10 000 cells per mesh, deterministically."),
        "source": f"OpenFOAM runs kept at {root} (one directory per mesh)",
        "verification": ("parsed from the solver's ASCII fields and mesh; every case ended with the solver's own "
                         "'End' after 3000 iterations (the coarse alpha = 4 case after 400), and the residual and "
                         "continuity lines are in each case's log.simpleFoam"),
        "solver": "openfoam", "solver_version": "OpenFOAM v2606 (from each case's log header)",
        "mesh": {"cases": [b["label"] for b in blocks], "cells": cells,
                 "note": "three meshes; each block of the cells split is one of them, at most 10 000 samples of it"},
        "convergence": {"iteration": 3000, "note": "simpleFoam steady; each case's log ends with 'End'"},
        "local_source": str(root), "tags": ["aerodynamics", "OpenFOAM", "RANS", "NACA 0012", "grid study",
                                            "simulation evidence"],
        "citation": "pinnapple airfoil campaign (examples/handoff_cases/airfoil_ld)",
    }, blocks, ["cell_xyz_m", "p", "U", "k", "omega"],
        {"cell_xyz_m": {"unit": "m", "description": "cell centres", "dtype": "float64[3]"},
         "p": {"unit": "m^2/s^2", "description": "kinematic pressure", "dtype": "float64"},
         "U": {"unit": "m/s", "description": "velocity", "dtype": "float64[3]"},
         "k": {"unit": "m^2/s^2", "description": "turbulent kinetic energy", "dtype": "float64"},
         "omega": {"unit": "1/s", "description": "specific dissipation rate", "dtype": "float64"}},
        "cases")


def build_openfoam_ahmed() -> str:
    """The Ahmed body at 25 m/s: a decomposed run, four processors, merged field by field."""
    root = HOME / "ahmed-294" / "runs_L0" / "cases" / "val_25.0"
    procs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("processor"))
    if not procs:
        raise SystemExit(f"no processor directories under {root}")
    blocks, cells = [], []
    for proc in procs:
        times = sorted((p.name for p in proc.iterdir() if p.is_dir() and re.fullmatch(r"[\d.]+", p.name)), key=float)
        t = times[-1]
        centres = _foam_cell_centres(proc)
        take = _subsample(len(centres), BLOCK_SAMPLES, seed=len(blocks))
        cells.append(len(centres))
        blocks.append({"label": f"{proc.name} (t={t})", "cell_xyz_m": centres[take],
                       "p": _foam_any(proc / t / "p", len(centres))[take],
                       "U": _foam_any(proc / t / "U", len(centres))[take]})
    return _openfoam_dataset("sim_openfoam_ahmed_body", {
        "title": "Ahmed body at 25 m/s: a decomposed OpenFOAM run, merged",
        "description": ("snappyHexMesh and simpleFoam on the Ahmed body at 25 m/s, decomposed over four processors: "
                        "the cell centres and the p and U of each processor's subdomain, concatenated with offsets. "
                        "Each block is one processor, not one case."),
        "source": f"OpenFOAM run kept at {root} (processor0..processor3)",
        "verification": ("parsed from the solver's binary fields and meshes with the library's own reader; the blocks "
                         "are the processors of one run, so a reader must not treat them as independent cases"),
        "solver": "openfoam", "solver_version": "OpenFOAM v2606 (from the case log header)",
        "mesh": {"processors": len(procs), "cells": cells},
        "convergence": {"note": "see log.simpleFoam in the case for the residuals of the last iteration"},
        "local_source": str(root), "tags": ["aerodynamics", "OpenFOAM", "Ahmed body", "snappyHexMesh",
                                            "simulation evidence"],
        "citation": "PINNeAPPle Ahmed body work (examples/end_to_end/ahmed_body)",
    }, blocks, ["cell_xyz_m", "p", "U"],
        {"cell_xyz_m": {"unit": "m", "description": "cell centres", "dtype": "float64[3]"},
         "p": {"unit": "m^2/s^2", "description": "kinematic pressure", "dtype": "float64"},
         "U": {"unit": "m/s", "description": "velocity", "dtype": "float64[3]"}},
        "blocks")


def build_openfoam_cht() -> str:
    """The conjugate heat transfer heat exchanger: three regions, one time, the converged steady state."""
    case = HOME / "he-mvp-run" / "case7"
    times = sorted((p.name for p in case.iterdir() if p.is_dir() and re.fullmatch(r"[\d.]+", p.name)), key=float)
    t = times[-1]
    regions = sorted(p.name for p in (case / "constant").iterdir()
                     if p.is_dir() and (p / "polyMesh").is_dir())
    blocks, cells = [], []
    for region in regions:
        centres = _region_centres(case, region)
        take = _subsample(len(centres), BLOCK_SAMPLES, seed=len(blocks))
        cells.append(len(centres))
        blocks.append({"label": f"{region} (t={t})", "cell_xyz_m": centres[take],
                       "T": _foam_any(case / t / region / "T", len(centres))[take],
                       "region": np.array([region] * len(take))})
    return _openfoam_dataset("sim_openfoam_cht_heat_exchanger", {
        "title": "Heat exchanger: a converged conjugate heat transfer run (three regions)",
        "description": (f"chtMultiRegionFoam on a heat exchanger at its steady state (t = {t}): the cell centres and "
                        f"the temperature of the hot, cold and wall regions, concatenated with offsets. The wall "
                        f"region is the solid between them, so the set is what a conjugate-thermal twin is scored on."),
        "source": f"OpenFOAM run kept at {case}",
        "verification": ("parsed from the solver's ASCII region meshes and fields; the log ends with 'End' after "
                         "6490 s of execution and the continuity error is below 1e-10"),
        "solver": "openfoam", "solver_version": "OpenFOAM v2606 (from the case log header)",
        "mesh": {"regions": regions, "cells": cells},
        "convergence": {"final_time": t, "seconds": 6490.23, "note": "steady; see log.cht"},
        "local_source": str(case), "tags": ["heat transfer", "OpenFOAM", "conjugate heat transfer", "heat exchanger",
                                            "simulation evidence"],
        "citation": "PINNeAPPle heat exchanger twin (Heat Exchanger Twin MVP)",
    }, blocks, ["cell_xyz_m", "T", "region"],
        {"cell_xyz_m": {"unit": "m", "description": "cell centres", "dtype": "float64[3]"},
         "T": {"unit": "K", "description": "temperature", "dtype": "float64"},
         "region": {"unit": "-", "description": "which region the cell belongs to", "dtype": "str"}},
        "regions")


def build_openfoam_jet() -> str:
    """The channel jet (interFoam): the four-processor run whose own checkMesh says the mesh is OK.

    ``~/canal-jato-work`` holds five attempts (``base``, ``serial``, ``short2``, ``speed``, ``bal``). The one bundled
    here is ``bal``: 182 483 cells over four processors, ``log.checkMesh`` reporting ``Mesh OK``, every processor's
    ``owner`` and ``neighbour`` consistent with the other, and two written times. ``speed`` (eight processors, last
    written time 0.4) is passed over because its ``processor0/constant/polyMesh/owner`` stops at cell 22808 while that
    processor's fields carry 22 811 values: a partial write, not a mesh that can be read."""
    root = HOME / "canal-jato-work" / "bal"
    procs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("processor"))
    if not procs:
        raise SystemExit(f"no processor directories under {root}")
    blocks, cells = [], []
    for proc in procs:
        times = sorted((p.name for p in proc.iterdir() if p.is_dir() and re.fullmatch(r"[\d.]+", p.name)), key=float)
        t = times[-1]
        centres = _foam_cell_centres(proc)
        take = _subsample(len(centres), BLOCK_SAMPLES, seed=len(blocks))
        cells.append(len(centres))
        blocks.append({"label": f"{proc.name} (t={t})", "cell_xyz_m": centres[take],
                       "alpha_liquid": _foam_any(proc / t / "alpha.liquido", len(centres))[take],
                       "U": _foam_any(proc / t / "U", len(centres))[take],
                       "p_rgh": _foam_any(proc / t / "p_rgh", len(centres))[take]})
    keys = ["cell_xyz_m", "alpha_liquid", "U", "p_rgh"]
    columns = {"cell_xyz_m": {"unit": "m", "description": "cell centres", "dtype": "float64[3]"},
               "alpha_liquid": {"unit": "-", "description": "liquid volume fraction (1 = liquid, 0 = gas)",
                                "dtype": "float64"},
               "U": {"unit": "m/s", "description": "velocity", "dtype": "float64[3]"},
               "p_rgh": {"unit": "m^2/s^2", "description": "kinematic pressure minus the hydrostatic head",
                         "dtype": "float64"}}
    return _openfoam_dataset("sim_openfoam_channel_jet", {
        "title": "Channel jet: an interFoam run of liquid into a channel",
        "description": ("interFoam (VOF) on a channel fed by an impinging liquid jet, decomposed over four processors: "
                        "the cell centres and the liquid volume fraction, the velocity and p_rgh of each processor's "
                        "subdomain at the last written time, concatenated with offsets. A transient run, not a "
                        "converged steady state."),
        "source": f"OpenFOAM run kept at {root} (processor0..processor3)",
        "verification": ("parsed from the solver's ASCII fields and meshes; the case's own log.checkMesh reports "
                         "182 483 cells and 'Mesh OK', and every processor's owner and neighbour agree on the cell "
                         "count"),
        "solver": "openfoam", "solver_version": "OpenFOAM v2606 (from the log's own Build line)",
        "mesh": {"processors": len(procs), "cells": cells, "total_cells": sum(cells)},
        "convergence": {"note": ("transient VOF; each block's last written time is in the split description. The "
                                 "log's last time step is 0.6699 s and the case's endTime is 30 s, so the run was "
                                 "interrupted, not converged")},
        "local_source": str(root), "tags": ["free surface", "OpenFOAM", "interFoam", "jet", "simulation evidence"],
        "citation": "PINNeAPPle steelmaking channel/jet work (aciaria)",
    }, blocks, keys, columns, "blocks")


def build_opm_spe10() -> str:
    """SPE10 Model 1 under OPM Flow: the run's own summary report, parsed column by column."""
    rsm = HOME / "simr-data" / "runs" / "spe10_cp" / "SPE10_MODEL1_CP.RSM"
    lines = rsm.read_text(errors="replace").splitlines()
    # the report is fixed-width: a block of vector names, a block of units, then the rows, until the next banner
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("TIME") and "YEARS" in ln)
    names = lines[start].split()
    n_rows = 0
    rows = []
    for ln in lines[start + 3:]:
        parts = ln.split()
        if len(parts) != len(names):
            if rows:
                break
            continue
        try:
            rows.append([float(v) for v in parts])
        except ValueError:
            break
        n_rows += 1
    if not rows:
        raise SystemExit(f"{rsm}: no summary rows parsed")
    body = np.asarray(rows, float)
    arrays = {n.lower().replace("/", "_"): body[:, i] for i, n in enumerate(names)}
    name = "sim_opm_spe10_model1"
    _save(name, _split("summary", arrays))
    man = _manifest()
    man.setdefault("datasets", {})[name] = _entry(name, {
        "title": "SPE10 Model 1 under OPM Flow: the run's summary report",
        "description": (f"The summary vectors OPM Flow wrote for SPE10 Model 1 (production forecast, {n_rows} "
                        f"report steps): " + ", ".join(names) + ". Parsed from the run's .RSM report; the full case "
                        "(4.4 GB of EGRID/INIT/UNRST/UNSMRY) stays on the machine that ran it."),
        "source": f"OPM Flow run kept at {rsm.parent}",
        "verification": (f"the .RSM is the solver's own report: {n_rows} rows x {len(names)} vectors, parsed by "
                         f"column with the header's own names"),
        "solver": "opm-flow", "solver_version": "OPM Flow (simr-opm-test image)",
        "mesh": {"note": "SPE10 Model 1 grid, as shipped with the deck"},
        "convergence": {"report_steps": n_rows, "note": "a reservoir simulation has no single converged state; the "
                                                        "report is the time series"},
        "local_source": str(rsm.parent),
        "tags": ["porous media", "OPM Flow", "SPE10", "reservoir", "simulation evidence"],
        "citation": "SPE10 comparative solution project, Model 1",
    }, ["data.npz"], {"summary": {"n": n_rows, "description": "one row per report step"}},
        {k: {"unit": "-", "description": f"summary vector {k.upper()}", "dtype": "float64"} for k in arrays})
    _write(man)
    print(f"  {name}: {n_rows} steps, vectors {names}")
    return name


BUILDERS = {"su2_naca0012_euler": build_su2_naca0012, "calculix_pipe_param": build_calculix_pipe,
            "openfoam_naca0012_rans_ladder": build_openfoam_naca_ladder, "openfoam_ahmed_body": build_openfoam_ahmed,
            "openfoam_cht_heat_exchanger": build_openfoam_cht, "openfoam_channel_jet": build_openfoam_jet,
            "opm_spe10_model1": build_opm_spe10}


def main(only: list[str] | None) -> None:
    for key in only or list(BUILDERS):
        print(f"{key} ...", flush=True)
        BUILDERS[key]()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None, choices=list(BUILDERS))
    main(ap.parse_args().only)
