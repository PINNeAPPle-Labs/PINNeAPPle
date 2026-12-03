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
    return re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "pinneapple/__init__.py").read_text()).group(1)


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
    cd = float(history["CD"][-1])
    _save(name, {
        "surface_x": np.asarray(surface["x"]), "surface_y": np.asarray(surface["y"]),
        "surface_density": np.asarray(surface["Density"]),
        "surface_momentum_x": np.asarray(surface["Momentum_x"]),
        "surface_momentum_y": np.asarray(surface["Momentum_y"]),
        "surface_energy": np.asarray(surface["Energy"]),
        "history_inner_iter": np.asarray(history["Inner_Iter"], float),
        "history_rms_rho": np.asarray(history["rms[Rho]"], float),
        "history_cl": np.asarray(history["CL"], float), "history_cd": np.asarray(history["CD"], float),
        "meta_mach": np.array([mach]), "meta_aoa_deg": np.array([aoa]),
        "meta_cl_final": np.array([cl]), "meta_cd_final": np.array([cd]),
    })
    man = _manifest()
    man.setdefault("datasets", {})[name] = _entry(name, {
        "title": "NACA 0012 in Euler flow: SU2 surface distribution and convergence",
        "description": (f"SU2 Euler solution of the NACA 0012 at M = {mach:g}, alpha = {aoa:g} deg: the surface "
                        f"distribution (density, momentum, energy at every surface point) and the convergence history "
                        f"of the inner iterations, ending at CL = {cl:.6f}, CD = {cd:.6f}."),
        "source": f"SU2 run kept at {case} (case file naca0012_euler.cfg, mesh mesh_NACA0012_inv.su2)",
        "verification": (f"the run reached {len(history)} inner iterations; CL and CD are the last history row, read "
                         f"from history.csv, not retyped"),
        "solver": "su2", "solver_version": _tool([str(HOME / "su2" / "bin" / "SU2_CFD"), "--help"]) or "SU2 (build in ~/su2)",
        "mesh": {"file": "mesh_NACA0012_inv.su2", "cells": "as shipped with the SU2 tutorial"},
        "convergence": {"inner_iterations": int(len(history)), "cl_final": cl, "cd_final": cd},
        "local_source": str(case), "tags": ["aerodynamics", "Euler", "SU2", "NACA 0012", "simulation evidence"],
        "citation": "SU2 tutorial case (NACA 0012 inviscid), SU2 v8 series",
    }, ["data.npz"], {"surface": {"n": int(len(surface)), "description": "surface points of the airfoil"},
                      "history": {"n": int(len(history)), "description": "inner iterations of the solver"}},
        {"surface_x": {"unit": "m", "description": "surface x", "dtype": "float64"},
         "surface_y": {"unit": "m", "description": "surface y", "dtype": "float64"},
         "surface_density": {"unit": "kg/m^3", "description": "density at the surface point", "dtype": "float64"},
         "surface_momentum_x": {"unit": "kg/(m^2 s)", "description": "x momentum", "dtype": "float64"},
         "surface_momentum_y": {"unit": "kg/(m^2 s)", "description": "y momentum", "dtype": "float64"},
         "surface_energy": {"unit": "J/m^3", "description": "total energy per volume", "dtype": "float64"},
         "history_inner_iter": {"unit": "-", "description": "inner iteration", "dtype": "float64"},
         "history_rms_rho": {"unit": "-", "description": "RMS residual of density", "dtype": "float64"},
         "history_cl": {"unit": "-", "description": "lift coefficient per iteration", "dtype": "float64"},
         "history_cd": {"unit": "-", "description": "drag coefficient per iteration", "dtype": "float64"}})
    _write(man)
    print(f"  {name}: {len(surface)} surface points, CL {cl:.6f}")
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
    _save(name, {"node_coords_m": np.concatenate(coords, 0), "node_ids": np.concatenate(ids, 0),
                 "offsets": offsets, "case_param": np.asarray(params, float),
                 "displacement_m": np.concatenate(disp, 0), "von_mises_pa": np.concatenate(vmises, 0),
                 "case_label": np.asarray(labels)})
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
    }, ["data.npz"], {"cases": {"n": len(labels), "description": "one static case per block of the flattened arrays"}},
        {"node_coords_m": {"unit": "m", "description": "node coordinates, case by case", "dtype": "float64[3]"},
         "node_ids": {"unit": "-", "description": "the solver's node id", "dtype": "int64"},
         "offsets": {"unit": "-", "description": "start row of each case", "dtype": "int64"},
         "case_param": {"unit": "mm", "description": "the varied dimension of each case", "dtype": "float64"},
         "displacement_m": {"unit": "m", "description": "nodal displacement", "dtype": "float64[3]"},
         "von_mises_pa": {"unit": "Pa", "description": "von Mises stress", "dtype": "float64"},
         "case_label": {"unit": "-", "description": "which dimension each case varied", "dtype": "str"}})
    _write(man)
    print(f"  {name}: {len(labels)} cases, {nodes_total} nodes")
    return name


BUILDERS = {"su2_naca0012_euler": build_su2_naca0012, "calculix_pipe_param": build_calculix_pipe}


def main(only: list[str] | None) -> None:
    for key in only or list(BUILDERS):
        print(f"{key} ...", flush=True)
        BUILDERS[key]()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None, choices=list(BUILDERS))
    main(ap.parse_args().only)
