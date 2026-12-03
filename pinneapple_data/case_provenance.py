"""The manifest's provenance, filled from the files a solver actually left behind.

Why this exists
---------------
:class:`pinneapple_data.schema.models.Provenance` has carried ``solver``, ``solver_version`` and ``config`` since the
schema was written, and for a long time nothing filled them: across the whole repository ``solver_version`` was set in
one place (a Radioss reader) and ``config`` was never set at all. The parsers that *can* fill them already existed --
:func:`pinneapple_data.simulation_metadata.extract` reads an OpenFOAM case or a CalculiX deck into a structured record
-- but no code joined the two, so the data carried an empty box where its provenance should have been.

This module is that join. Point it at a case directory and it returns a :class:`Provenance` whose ``config`` is the
parsed case (controlDict, schemes, materials, mesh counts, convergence), whose ``inputs`` are the SHA-256 of every
file the parser used, and whose ``solver``/``solver_version`` name what ran.

What it does and does not claim
-------------------------------
It records what the files say. A solver version is read from the environment the case was run in
(``WM_PROJECT_VERSION`` for OpenFOAM, ``CCX_VERSION`` for CalculiX) or from the caller; when neither knows it, the
field stays empty and :func:`pinneapple_data.dataindex.coverage` reports it as unknown -- an invented version is
worse than an absent one, because it cannot be caught.

Example
-------
    >>> from pinneapple_data.case_provenance import provenance_from_case
    >>> p = provenance_from_case("case_cavity", source="lid-driven cavity, Re 100", license="cc-by-4.0")  # doctest: +SKIP
    >>> p.solver, p.config["detected"]["format"]                                                         # doctest: +SKIP
    ('openfoam-icoFoam', 'OpenFOAM case')
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Literal

from .schema.models import FileRef, Provenance, sha256_file
from .simulation_metadata import extract

__all__ = ["provenance_from_case", "read_case_files", "solver_name", "probe_solver_version", "SOLVER_ENV"]

#: Environment variables a solver installation sets, in the order they are believed.
SOLVER_ENV: dict[str, tuple[str, ...]] = {
    "openfoam": ("WM_PROJECT_VERSION", "FOAM_VERSION", "OPENFOAM_VERSION"),
    "calculix": ("CCX_VERSION", "CALCULIX_VERSION"),
}

#: Files a case never needs to carry into its provenance: they are outputs, not inputs.
_SKIP_SUFFIXES = (".vtk", ".vtu", ".npz", ".png", ".jpg", ".pdf", ".log")


def read_case_files(case_dir: str | os.PathLike[str]) -> dict[str, bytes]:
    """Every file under ``case_dir`` as ``{relative posix path: bytes}``, skipping result dumps.

    The skip list is about size, not about meaning: a case that carries its own ParaView output would otherwise put
    tens of megabytes into a manifest that is meant to be read by a person."""
    root = Path(case_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a case directory")
    files: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in {"processor0", "VTK", ".git"})
        for name in sorted(filenames):
            if name.lower().endswith(_SKIP_SUFFIXES):
                continue
            full = Path(dirpath) / name
            files[full.relative_to(root).as_posix()] = full.read_bytes()
    return files


def solver_name(record: dict[str, Any]) -> str:
    """``"openfoam-icoFoam"``, ``"calculix-ccx"`` or ``""`` -- the solver as the record's own sections name it."""
    detected = str(record.get("detected", {}).get("format", "")).lower()
    if "openfoam" in detected:
        app = record.get("application")
        if not app and isinstance(record.get("solver"), dict):
            app = record["solver"].get("application")
        return f"openfoam-{app}" if app else "openfoam"
    if "calculix" in detected:
        return "calculix-ccx"
    return ""


def probe_solver_version(solver: str, *, environ: dict[str, str] | None = None) -> str:
    """The solver version the environment declares, or ``""`` when it does not.

    Deliberately does not run the solver: a provenance call happens while reading a dataset, and spawning an
    executable there would make reading data depend on what is installed on the reader's machine."""
    env = os.environ if environ is None else environ
    family = str(solver or "").split("-")[0].lower()
    for name in SOLVER_ENV.get(family, ()):
        value = str(env.get(name, "")).strip()
        if value:
            return value
    return ""


def provenance_from_case(case_dir: str | os.PathLike[str], *, source: str = "", license: str = "unknown",
                         kind: Literal["dataset", "simulation", "experiment", "analytical", "synthetic"] = "simulation",
                         version: str = "", environ: dict[str, str] | None = None) -> Provenance:
    """Read ``case_dir`` and return the :class:`Provenance` a bundle of its results should carry.

    ``config`` is the parser's record without its ``files`` table (that becomes ``inputs``, one :class:`FileRef` per
    file the parser used, each with its SHA-256). ``version=""`` means "ask the environment"; a caller that knows the
    version of the solver that ran passes it and wins over the environment, which is the only way to be right about a
    case carried between machines."""
    files = read_case_files(case_dir)
    if not files:
        raise ValueError(f"{case_dir} has no files to read provenance from")
    record = extract(files)
    used = [str(f["path"]) for f in record.pop("files", []) if f.get("used")]
    solver = solver_name(record)
    # The parser reports a short digest for its own bookkeeping; the manifest records the full SHA-256 of the bytes
    # that went in, computed here from the same bytes rather than copied from a summary.
    inputs = [FileRef(path=p, sha256=hashlib.sha256(files[p]).hexdigest(), bytes=len(files[p]))
              for p in used if p in files]
    return Provenance(
        source=source or f"{solver or 'unknown solver'} case at {Path(case_dir).name}",
        kind=kind,
        solver=solver,
        solver_version=version or probe_solver_version(solver, environ=environ),
        attributes=mesh_attributes(record, inputs),
        config=record,
        inputs=inputs,
        license=license,
    )


def file_refs_of(case_dir: str | os.PathLike[str]) -> list[FileRef]:
    """Every file of a case with its hash -- for a caller that wants the inputs without parsing the case."""
    root = Path(case_dir)
    return [FileRef(path=p, sha256=sha256_file(str(root / p)), bytes=(root / p).stat().st_size)
            for p in sorted(read_case_files(case_dir))]


def mesh_attributes(record: dict[str, Any], inputs: list[FileRef]) -> dict[str, Any]:
    """The ``mesh`` block the minimal provenance record asks for, read off the parsed case when it is there.

    A meshed solver's answer depends on the mesh it ran on, so "cells: 400, hash of the polyMesh file" is not
    decoration -- it is the difference between two runs that can be compared and two that cannot. An empty dict when
    the parser saw no mesh: absent is honest, and :func:`pinneapple_data.provenance.problems` will say so."""
    counts = {k: int(v) for k, v in (record.get("mesh") or {}).items()
              if k in {"cells", "points", "faces", "internal_faces"} and isinstance(v, (int, float))}
    if not counts:
        return {}
    mesh_file = next((i for i in inputs if "polyMesh" in i.path or i.path.lower().endswith((".msh", ".inp"))), None)
    mesh: dict[str, Any] = dict(counts)
    if mesh_file is not None and mesh_file.sha256:
        mesh["hash"] = mesh_file.sha256
        mesh["file"] = mesh_file.path
    return {"mesh": mesh}
