"""An OpenFOAM case in, a checked dataset out: the reproducible reference pipeline (issue #2003).

The pipeline is the whole loop the issue asks for, in the order a run has to do it:

1. **pin the solver environment** (:func:`pin_solver_environment`) -- which OpenFOAM, from which ``bashrc``, with the
   SHA-256 of every executable, so "the answer came from OpenFOAM v2606" is a record and not a memory;
2. **check the case before spending a solver on it** (:func:`check_case`) -- the repository's pre-flight rules on the
   dictionaries (mesh, materials, boundary and initial conditions, schemes) plus a real ``checkMesh``;
3. **run it, bounded** (:func:`run_case`) -- every command in its own session with a timeout that kills the solver and
   not only the shell that started it, and a failure that comes back as a record instead of an exception;
4. **extract the fields and the residuals** (:func:`extract_fields`, :func:`solver_residuals`) -- cell values on the
   lattice the mesh actually has, and the numbers the solver printed;
5. **write the standardised arrays** as a :class:`~pinneapple_data.schema.PhysicsDataBundle` with SHA-256 provenance
   (:func:`build_bundle`) -- the container Arena and the rest of the library already read;
6. **decide** (:func:`case_checks`) -- the bundle's own gates plus the case's convergence and conservation checks, in
   one :class:`~pinneapple_data.schema.gates.GateReport`, with the sentence that says what each one establishes.

    from pinneapple_simulation.pipelines.openfoam_dataset import CaseSpec, run_dataset

    out = run_dataset({"name": "cavity-re100", "kind": "cavity", "out": "runs/cavity",
                       "cases": [{"id": "re100", "parameters": {"reynolds": 100, "n": 32}}]})
    out["status"]                     # PASSED | FAILED | NOT RUN
    out["cases"][0]["checks"]         # every check, its number and its tolerance

Convergence is not validation
-----------------------------
The two words the issue insists on keeping apart, kept apart here in the code and in the report:

* what a converged run establishes is that **the discretised equations were solved to the stated residual level on
  this mesh** -- a statement about the linear algebra and the iteration, nothing more;
* what the slab's comparison with ``T = T_left (1 - x)`` establishes is **numerical verification against an exact
  solution** -- that the discretisation reproduces a solution known in closed form, which is still not a statement
  about the physical world;
* what the cavity's comparison with Ghia, Ghia and Shin (1982) establishes is **agreement with a published benchmark**
  -- somebody else's computation and measurement of the same idealised problem;
* **experimental validation is not performed by this pipeline at all**, and no report it writes says otherwise. Every
  check carries an ``establishes`` sentence, and the run's report carries :data:`CLAIM`.

The cases
---------
Two, as the issue asks: the lid-driven cavity (:func:`write_cavity_case`, ``simpleFoam``, the case every CFD code is
checked on first, reusing :func:`pinneapple_simulation.cfd_validation.cavity.write_case`) and a conduction slab
(:func:`write_slab_case`, ``laplacianFoam``, whose steady solution is a straight line and therefore checkable against
an exact answer).

What this reuses
----------------
The case writers and the solver lookup are the ones the validation package already had
(:mod:`pinneapple_simulation.cfd_validation`); the ``bashrc`` comes from
:func:`pinneapple_simulation.meshing.registry.bashrc_padrao` and the probe from
:mod:`pinneapple_simulation.external_solvers.openfoam.environment`; the pre-flight rules are
:func:`pinneapple_data.preflight.openfoam.check`; the fields are read with
:func:`pinneapple_simulation.cfd_validation.foam.cells` (which is :mod:`pinneapple_data.cae.foam` underneath); the
checks are :class:`~pinneapple_data.schema.gates.GateResult` and the decision is
:class:`~pinneapple_data.schema.gates.GateReport`; the provenance is
:func:`pinneapple_data.provenance.build_provenance`. What is new is the pipeline that puts them in this order, the
environment pin, the bounded runner, the two case-specific conservation checks and the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pinneapple_data.provenance import build_provenance
from pinneapple_data.provenance import require as require_provenance
from pinneapple_data.schema.bundle import PhysicsDataBundle
from pinneapple_data.schema.gates import GateReport, GateResult, run_gates
from pinneapple_data.schema.models import AxisSpec, Field, FileRef, Geometry, Physics
from pinneapple_simulation.cfd_validation import OpenFOAMMissing, cavity, cell_lattice, foam
from pinneapple_simulation.external_solvers.openfoam.environment import probe
from pinneapple_simulation.meshing.registry import bashrc_padrao

__all__ = [
    "CLAIM", "CONFIG_SCHEMA", "EXECUTABLES", "KINDS", "CaseCheck", "CaseKind", "CaseSpec", "MeshCheck",
    "RunRecord", "SolverEnvironment", "build_bundle", "case_checks", "case_digest", "case_inputs", "check_case",
    "check_mesh", "decision", "discover_cases", "energy_balance", "extract_fields", "load_config", "main",
    "mass_imbalance", "pin_solver_environment", "preflight_case", "run_case", "run_dataset", "solver_residuals",
    "write_cavity_case", "write_open_dataset", "write_slab_case",
]

#: The executables the pin records and the pipeline needs. ``postProcess`` is what writes the cell centres the
#: extraction reads; without it the fields come back with no coordinates.
EXECUTABLES = ("blockMesh", "checkMesh", "simpleFoam", "laplacianFoam", "postProcess")

#: What a report of this pipeline claims, and the whole of what it claims. Written into every report so that a
#: number taken out of one cannot be read as a validation of anything.
CLAIM = ("numerical convergence of the discretised equations on the mesh that was run; benchmark and exact-solution "
         "comparisons where the case has one. Not experimental validation: no measurement of a physical system is "
         "compared with here.")

CONFIG_SCHEMA = "pinneapple-openfoam-dataset-v1"


# ==============================================================================================================
# 1. The solver environment, pinned
# ==============================================================================================================
@dataclass(frozen=True)
class SolverEnvironment:
    """Which OpenFOAM produced a run: the ``bashrc``, the version, and the hash of every executable used.

    A version string alone is not a pin -- two builds of the same release differ, and a ``bashrc`` that points at a
    different install changes every number downstream. The digest is over the whole record, so a run can say "this
    environment" and a later run can check whether it is the same one.
    """

    bashrc: str
    version: str
    project_dir: str
    executables: dict[str, str] = field(default_factory=dict)
    binary_sha256: dict[str, str] = field(default_factory=dict)
    platform: str = ""
    python: str = ""
    digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"bashrc": self.bashrc, "version": self.version, "project_dir": self.project_dir,
                "executables": dict(self.executables), "binary_sha256": dict(self.binary_sha256),
                "platform": self.platform, "python": self.python, "digest": self.digest}

    def summary(self) -> str:
        return (f"OpenFOAM {self.version} from {self.bashrc} ({len(self.executables)} executables, "
                f"pin {self.digest[:12]}...)")


def _sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest_of(record: Mapping[str, Any]) -> str:
    """SHA-256 of a record's canonical JSON -- the identity of a set of facts, in the form the reports carry."""
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"), default=str)
                          .encode("utf-8")).hexdigest()


def pin_solver_environment(bashrc: str | None = None, *, needs: Sequence[str] = EXECUTABLES,
                           timeout: float = 120.0) -> SolverEnvironment:
    """Find the OpenFOAM on this machine, probe it, hash its executables and return the pinned record.

    The ``bashrc`` is looked for the way the rest of the repository looks for it
    (:func:`~pinneapple_simulation.meshing.registry.bashrc_padrao`: ``PP_FOAM_BASHRC``, ``FOAM_BASHRC``, then the
    known install prefixes) rather than hard-coded, so the same pipeline runs on a Linux package, on the macOS cask
    and in a container. Raises :class:`~pinneapple_simulation.cfd_validation.OpenFOAMMissing` when there is nothing
    to pin -- the one failure a caller can act on, and the one the tests turn into a skip.
    """
    found = bashrc or bashrc_padrao()
    if not found:
        raise OpenFOAMMissing("no OpenFOAM installation found: set FOAM_BASHRC (or PP_FOAM_BASHRC) to its "
                              "etc/bashrc, or install OpenFOAM")
    probed = probe(found, tuple(needs), timeout=timeout)
    if not probed["sourced"]:
        raise OpenFOAMMissing(f"the bashrc {found} did not load an OpenFOAM environment: {probed['error']}")
    missing = [n for n in needs if n not in probed["executables"]]
    if missing:
        raise OpenFOAMMissing(f"OpenFOAM {probed['version']} at {found} has no {', '.join(missing)}")
    hashes = {}
    for name, path in probed["executables"].items():
        try:
            hashes[name] = _sha256_file(path)
        except OSError:                       # a binary we cannot read is recorded as unhashed, never as hashed
            hashes[name] = ""
    record = {"bashrc": os.path.abspath(found), "version": str(probed["version"] or ""),
              "project_dir": str(probed["project_dir"] or ""), "executables": dict(probed["executables"]),
              "binary_sha256": hashes, "platform": platform.platform(),
              "python": platform.python_version()}
    return SolverEnvironment(**record, digest=_digest_of(record))


# ==============================================================================================================
# 2. The cases: what can be written, and what each one can establish
# ==============================================================================================================
def write_cavity_case(directory: str | os.PathLike[str], parameters: Mapping[str, Any]) -> dict[str, Any]:
    """The lid-driven cavity, written by :func:`pinneapple_simulation.cfd_validation.cavity.write_case`.

    ``parameters``: ``reynolds`` (default 100) and ``n`` cells per side (default 32). The case is the unit square with
    the lid at ``u = 1`` and ``nu = 1/Re``, so the Reynolds number is the only physical parameter.
    """
    reynolds = float(parameters.get("reynolds", 100.0))
    n = int(parameters.get("n", 32))
    return cavity.write_case(str(directory), reynolds, n)


#: The header every dictionary this module writes carries.
_FOAM_HEADER = "FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    object {name};\n}}\n"


def _write_dict(case: Path, relative: str, cls: str, body: str) -> None:
    path = case / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_FOAM_HEADER.format(cls=cls, name=Path(relative).name.split(".")[0]) + body)


def write_slab_case(directory: str | os.PathLike[str], parameters: Mapping[str, Any]) -> dict[str, Any]:
    """A conduction slab: ``T = T_left`` on the hot wall, ``T = 0`` on the cold one, insulated top and bottom.

    ``laplacianFoam`` with a ``steadyState`` time scheme solves ``div(DT grad T) = 0`` in one linear solve, whose
    answer on a uniform mesh is the straight line ``T(x) = T_left (1 - x)`` -- a heat-transfer case with an exact
    solution, which is what makes it a verification rather than a demonstration.

    ``parameters``: ``T_left`` (default 1.0), ``n`` cells per side (default 20), ``DT`` the diffusivity in m2/s
    (default 1e-5). The diffusivity does not change the steady answer; it is recorded because it is what the solver
    solves with, and a case whose transport property is unrecorded is not reproducible.

    ``relaxationFactors`` is written although a steady solve does not need it: the repository's pre-flight rule that
    a SIMPLE-family solver must declare under-relaxation (it is what keeps ``simpleFoam`` from diverging on its first
    iteration, ``pinneapple_data.preflight.openfoam.EVIDENCE``) classifies ``laplacianFoam`` as SIMPLE-family, and a
    case that fails the repository's own pre-flight is not a good reference case. The entry is inert here -- the
    answer is the same to the last digit with and without it -- and writing it keeps one set of rules for every case.
    """
    case = Path(directory)
    n = int(parameters.get("n", 20))
    t_left = float(parameters.get("T_left", 1.0))
    t_right = float(parameters.get("T_right", 0.0))
    diffusivity = float(parameters.get("DT", 1e-5))
    tolerance = float(parameters.get("tolerance", 1e-12))
    case.mkdir(parents=True, exist_ok=True)
    depth = 0.1
    _write_dict(case, "system/blockMeshDict", "dictionary", f"""convertToMeters 1;
vertices
(
    (0 0 0) (1 0 0) (1 1 0) (0 1 0)
    (0 0 {depth}) (1 0 {depth}) (1 1 {depth}) (0 1 {depth})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading (1 1 1) );
boundary
(
    hotWall {{ type wall; faces ((0 4 7 3)); }}
    coldWall {{ type wall; faces ((1 2 6 5)); }}
    bottomWall {{ type wall; faces ((0 1 5 4)); }}
    topWall {{ type wall; faces ((3 7 6 2)); }}
    frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
""")
    _write_dict(case, "system/controlDict", "dictionary", """application laplacianFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 1;
deltaT 1;
writeControl timeStep;
writeInterval 1;
purgeWrite 0;
writeFormat ascii;
writePrecision 10;
writeCompression off;
runTimeModifiable true;
""")
    _write_dict(case, "system/fvSchemes", "dictionary", """ddtSchemes { default steadyState; }
gradSchemes { default none; grad(T) Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default none; laplacian(DT,T) Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    _write_dict(case, "system/fvSolution", "dictionary", f"""solvers
{{
    T {{ solver PCG; preconditioner DIC; tolerance {tolerance:g}; relTol 0; }}
}}
relaxationFactors
{{
    fields {{ T 0.9; }}
}}
""")
    _write_dict(case, "constant/transportProperties", "dictionary",
                f"DT [0 2 -1 0 0 0 0] {diffusivity:g};\n")
    _write_dict(case, "0/T", "volScalarField", f"""dimensions [0 0 0 1 0 0 0];
internalField uniform {t_right:g};
boundaryField
{{
    hotWall {{ type fixedValue; value uniform {t_left:g}; }}
    coldWall {{ type fixedValue; value uniform {t_right:g}; }}
    bottomWall {{ type zeroGradient; }}
    topWall {{ type zeroGradient; }}
    frontAndBack {{ type empty; }}
}}
""")
    return {"T_left": t_left, "T_right": t_right, "n": n, "cells": n * n, "DT": diffusivity,
            "tolerance": tolerance, "solver": "laplacianFoam", "depth": depth}


def _cavity_exact(centres: np.ndarray, parameters: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """No exact solution: the cavity's answer is not known in closed form (that is why Ghia measured it)."""
    return {}


def _slab_exact(centres: np.ndarray, parameters: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """``T(x) = T_left + (T_right - T_left) x`` on the unit slab -- the exact steady solution of ``div(DT grad T)=0``."""
    left = float(parameters.get("T_left", 1.0))
    right = float(parameters.get("T_right", 0.0))
    x = np.asarray(centres, dtype=float)[:, 0]
    return {"T": left + (right - left) * x}


@dataclass(frozen=True)
class CaseKind:
    """One case the pipeline can write, run and check: what it solves, what varies, and what it can establish."""

    kind: str
    solver: str
    design: tuple[str, ...]                 #: the parameters a dataset varies from case to case
    fields: dict[str, str]                  #: field name -> unit, in the order the bundle declares them
    governing: str
    citation: str
    establishes: str
    writer: Callable[[Any, Mapping[str, Any]], dict[str, Any]]
    exact: Callable[[np.ndarray, Mapping[str, Any]], dict[str, np.ndarray]]

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "solver": self.solver, "design": list(self.design), "fields": dict(self.fields),
                "governing": self.governing, "citation": self.citation, "establishes": self.establishes}


KINDS: dict[str, CaseKind] = {
    "cavity": CaseKind(
        kind="cavity", solver="simpleFoam", design=("reynolds",),
        fields={"u": "m/s", "v": "m/s", "p": "m2/s2"},
        governing="div(U) = 0; div(U U) - div(nu grad(U)) = -grad(p), steady, laminar, incompressible",
        citation="Ghia, Ghia & Shin, J. Comput. Phys. 48 (1982) 387-411, doi:10.1016/0021-9991(82)90058-4",
        establishes="the steady incompressible equations were solved on this mesh; the centreline profiles can be "
                    "compared with the published benchmark, which is somebody else's solution of the same idealised "
                    "problem and not a measurement of a physical cavity",
        writer=write_cavity_case, exact=_cavity_exact),
    "slab": CaseKind(
        kind="slab", solver="laplacianFoam", design=("T_left",),
        fields={"T": "K"},
        governing="div(DT grad(T)) = 0, steady conduction, no source",
        citation="OpenFOAM v2606 laplacianFoam tutorial (tutorials/basic/laplacianFoam/flange) and the "
                 "verification examples of the OpenFOAM documentation",
        establishes="the discretisation reproduces the exact steady solution T = T_left (1 - x) of the same "
                    "equation; that is numerical verification against a closed-form answer, not a measurement",
        writer=write_slab_case, exact=_slab_exact),
}


@dataclass(frozen=True)
class CaseSpec:
    """One case of a run: which kind, what it is called, and the parameters it is written with."""

    kind: str
    case_id: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown case kind {self.kind!r}; known: {sorted(KINDS)}")

    @property
    def solver(self) -> str:
        return KINDS[self.kind].solver

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.case_id, "kind": self.kind, "parameters": dict(self.parameters)}


def write_case(spec: CaseSpec, directory: str | os.PathLike[str]) -> dict[str, Any]:
    """Write ``spec`` into ``directory`` and return the parameters the writer actually used."""
    return KINDS[spec.kind].writer(directory, spec.parameters)


def discover_cases(root: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Every OpenFOAM case at or below ``root``, with the solver its ``controlDict`` names and the times it wrote.

    This is the "case discovery" half of the issue: a folder of runs (an uploaded campaign, a colleague's case, a
    previous pipeline output) is turned into a list of what is there, without assuming any layout. A directory is a
    case when it holds ``system/controlDict`` -- the same rule
    :func:`~pinneapple_simulation.external_solvers.openfoam.case_root.is_case` applies everywhere else.
    """
    from pinneapple_simulation.external_solvers.openfoam.case_root import is_case

    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"{base} is not a directory")
    found = []
    for candidate in [base, *sorted(p for p in base.rglob("*") if p.is_dir())]:
        if not is_case(candidate):
            continue
        text = (candidate / "system" / "controlDict").read_text(errors="replace")
        match = re.search(r"^\s*application\s+(\w+)\s*;", text, flags=re.M)
        found.append({"path": str(candidate), "name": candidate.name,
                      "solver": match.group(1) if match else "",
                      "times": foam.time_dirs(str(candidate))})
    return found


# ==============================================================================================================
# 3. Mesh and boundary conditions, checked before the solver runs
# ==============================================================================================================
@dataclass(frozen=True)
class MeshCheck:
    """What ``checkMesh`` said: the cell count and the three quality numbers that decide whether a run is worth it."""

    cells: int
    non_orthogonality: float
    skewness: float
    aspect_ratio: float
    ok: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"cells": self.cells, "non_orthogonality": self.non_orthogonality, "skewness": self.skewness,
                "aspect_ratio": self.aspect_ratio, "ok": self.ok, "detail": self.detail}


#: The limits ``checkMesh`` itself fails a mesh on (OpenFOAM's defaults), used to decide the check rather than a
#: number invented here.
MESH_LIMITS = {"non_orthogonality": 70.0, "skewness": 4.0}


def _number(pattern: str, text: str, default: float = float("nan")) -> float:
    match = re.search(pattern, text)
    if not match:
        return default
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return default


def check_mesh(case_dir: str | os.PathLike[str], *, timeout: float = 600.0,
               bashrc: str | None = None) -> MeshCheck:
    """Run ``checkMesh`` on the case and read its verdict back as numbers.

    ``checkMesh`` is the only authority on whether a mesh is usable, so the pipeline asks it instead of guessing from
    the ``blockMeshDict``. A case whose mesh has not been built yet returns ``ok=False`` with the reason, which is
    what the caller needs before spending a solver on it.
    """
    case = Path(case_dir)
    if not (case / "constant" / "polyMesh").is_dir():
        return MeshCheck(0, float("nan"), float("nan"), float("nan"), False,
                         "no constant/polyMesh: run blockMesh first")
    outcome = _run_bounded(case, "checkMesh", bashrc=bashrc or bashrc_padrao(), timeout=timeout)
    text = outcome["log"]
    cells = int(_number(r"cells:\s+(\d+)", text, 0.0))
    non_ortho = _number(r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)", text)
    skew = _number(r"Max skewness\s*=\s*([0-9.eE+-]+)", text)
    aspect = _number(r"Max aspect ratio\s*=\s*([0-9.eE+-]+)", text)
    failed = re.search(r"Failed (\d+) mesh checks", text)
    ok = (outcome["returncode"] == 0 and not outcome["timed_out"] and failed is None and cells > 0
          and not (non_ortho > MESH_LIMITS["non_orthogonality"]) and not (skew > MESH_LIMITS["skewness"]))
    detail = ("Mesh OK" if ok else
              (failed.group(0) if failed else
               (f"checkMesh exited {outcome['returncode']}" if outcome["returncode"] else "mesh not checked")))
    return MeshCheck(cells=cells, non_orthogonality=non_ortho, skewness=skew, aspect_ratio=aspect, ok=ok,
                     detail=detail)


def preflight_case(case_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """The repository's pre-flight rules on the case's dictionaries -- mesh, materials, BCs, ICs, schemes, solvers.

    Reads the case the way an uploaded case is read (:func:`~pinneapple_simulation.cfd_validation.foam.case_files`
    plus :func:`~pinneapple_data.preflight.openfoam.check`), so a case this pipeline wrote goes through exactly the
    rules every other case in the repository goes through. Returns the report as a dict: ``status`` is
    ``PASS``/``WARNING``/``FAIL`` and ``findings`` carries the ones that are not passes.
    """
    from pinneapple_data.preflight.openfoam import check

    files = foam.case_files(str(case_dir), time="0")
    if not files:
        return {"status": "FAIL", "findings": [{"status": "fail", "title": "no case files",
                                                "detail": f"{case_dir} holds no system/controlDict"}],
                "counts": {"fail": 1, "warn": 0, "info": 0, "pass": 0}}
    return check(files, "").to_dict()


def check_case(case_dir: str | os.PathLike[str], *, timeout: float = 600.0,
               bashrc: str | None = None) -> dict[str, Any]:
    """Both pre-run checks together: the dictionaries (pre-flight) and the built mesh (``checkMesh``).

    ``ok`` is False when either one fails, and the two are kept apart in the result because they answer different
    questions: the pre-flight says the case *describes* a solvable problem, ``checkMesh`` says the mesh it describes
    is one a solver can run on.
    """
    pre = preflight_case(case_dir)
    mesh = check_mesh(case_dir, timeout=timeout, bashrc=bashrc)
    return {"preflight": pre, "mesh": mesh.to_dict(),
            "ok": pre.get("status") != "FAIL" and mesh.ok}


# ==============================================================================================================
# 4. Bounded execution
# ==============================================================================================================
@dataclass
class RunRecord:
    """What a case's run did: the commands, their wall times, whether one was killed, and the solver's own report."""

    ok: bool
    timed_out: bool
    failed: str | None
    steps: list[dict[str, Any]] = field(default_factory=list)
    wall_seconds: float = 0.0
    residuals: dict[str, dict[str, float]] = field(default_factory=dict)
    continuity: dict[str, float] = field(default_factory=dict)
    log_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "timed_out": self.timed_out, "failed": self.failed,
                "steps": [{k: v for k, v in s.items() if k != "log"} for s in self.steps],
                "wall_seconds": round(self.wall_seconds, 3), "residuals": self.residuals,
                "continuity": self.continuity, "log_tail": self.log_tail}


def _run_bounded(case: Path, command: str, *, bashrc: str | None, timeout: float) -> dict[str, Any]:
    """Run one OpenFOAM command inside ``case`` with the pinned environment, bounded by ``timeout`` seconds.

    The command runs in its own session, so the timeout kills the solver and not only the shell that started it --
    the difference between a bound and a promise. Returns ``{"command", "returncode", "timed_out", "seconds",
    "log"}`` and never raises for a solver that fails: a diverged run is a result to report, not an exception to
    swallow.
    """
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.basename(command.split()[0]))
    log_path = case / f"log.{name}"
    environment = bashrc or bashrc_padrao()          # the same lookup the rest of the repository does
    prefix = f'source "{environment}" >/dev/null 2>&1; ' if environment else ""
    started = time.time()
    timed_out = False
    with open(log_path, "w") as sink:
        process = subprocess.Popen(["bash", "-c", prefix + command], cwd=str(case), stdout=sink,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except OSError:                                     # already gone
                pass
            returncode = process.wait()
    try:
        text = log_path.read_text(errors="replace")
    except OSError:                                             # pragma: no cover - the log was just written
        text = ""
    return {"command": command, "returncode": returncode, "timed_out": timed_out,
            "seconds": round(time.time() - started, 3), "log": text}


#: The commands a case runs, in order: the mesh, the solver, and the cell centres the extraction needs.
def default_commands(solver: str) -> list[str]:
    """``blockMesh``, the solver, then ``postProcess -func writeCellCentres`` -- the sequence every case here needs."""
    return ["blockMesh", solver, "postProcess -func writeCellCentres"]


def run_case(case_dir: str | os.PathLike[str], *, solver: str, bashrc: str | None = None,
             timeout: float = 600.0, commands: Sequence[str] | None = None) -> RunRecord:
    """Run the case, bounded, and come back with a record whether it worked or not.

    ``timeout`` is per command, not for the whole case: a mesh that takes four minutes and a solver that hangs must
    fail on the solver, and the record says which one it was. A command that exits non-zero, or that is killed, ends
    the sequence -- running the solver on a mesh that ``blockMesh`` failed to build produces a second, more confusing
    failure.
    """
    case = Path(case_dir)
    plan = list(commands or default_commands(solver))
    started = time.time()
    steps: list[dict[str, Any]] = []
    failed: str | None = None
    timed_out = False
    for command in plan:
        outcome = _run_bounded(case, command, bashrc=bashrc, timeout=timeout)
        steps.append(outcome)
        if outcome["timed_out"]:
            timed_out = True
            failed = f"{command} exceeded {timeout:g} s and was killed"
            break
        if outcome["returncode"] != 0:
            failed = f"{command} exited {outcome['returncode']}"
            break
    text = "\n".join(step["log"] for step in steps)
    return RunRecord(ok=failed is None, timed_out=timed_out, failed=failed, steps=steps,
                     wall_seconds=time.time() - started, residuals=solver_residuals(text),
                     continuity=continuity_errors(text), log_tail=text[-4000:])


# ==============================================================================================================
# 5. Extraction: the fields, the residuals, and the conservation numbers
# ==============================================================================================================
_RESIDUAL = re.compile(r"Solving for (\w+), Initial residual = (\S+), Final residual = (\S+), No Iterations (\d+)")
_CONTINUITY = re.compile(r"time step continuity errors : sum local = (\S+), global = (\S+), cumulative = (\S+)")


def solver_residuals(text: str) -> dict[str, dict[str, float]]:
    """The last initial and final residual of every field the solver solved, and the iterations of that solve.

    Both numbers are kept because they answer different questions: the **initial** residual is what a steady solver's
    convergence criterion is written on (``residualControl``), and the **final** residual is how well the linear
    system behind that iteration was solved. A run that reports only one of them cannot be checked.
    """
    out: dict[str, dict[str, float]] = {}
    for name, initial, final, iterations in _RESIDUAL.findall(text):
        try:
            out[name] = {"initial": float(initial), "final": float(final), "iterations": float(iterations)}
        except ValueError:                                     # a solver printing something unexpected
            continue
    return out


def continuity_errors(text: str) -> dict[str, float]:
    """The worst mass imbalance the solver reported: ``sum local``, ``global`` and ``cumulative``.

    ``sum local`` is the sum over cells of the absolute continuity error and ``global`` the net one; both are the
    finite-volume statement of mass conservation, computed from the face fluxes the solver actually used -- which is
    why they are read from the log rather than recomputed from cell values, where they would only restate the
    discretisation. ``max_local`` is the number to quote: it is the one that falls as the run converges.
    """
    local: list[float] = []
    glob: list[float] = []
    cumulative: list[float] = []
    for a, b, c in _CONTINUITY.findall(text):
        try:
            local.append(abs(float(a)))
            glob.append(abs(float(b)))
            cumulative.append(abs(float(c)))
        except ValueError:
            continue
    if not local:
        return {}
    return {"max_local": max(local), "max_global": max(glob), "max_cumulative": max(cumulative),
            "last_local": local[-1], "steps": float(len(local))}


def extract_fields(case_dir: str | os.PathLike[str], *, fields: Sequence[str] | None = None
                   ) -> dict[str, np.ndarray]:
    """The cell fields of the last time directory, plus the cell centres ``C`` the extraction is indexed by."""
    return foam.cells(str(case_dir), fields=fields)


def _patch_geometry(case_dir: str | os.PathLike[str], patch: str) -> tuple[np.ndarray, np.ndarray]:
    """Face centres and areas of one boundary patch, read from ``constant/polyMesh``.

    The areas are the mesh's, not the ones a uniform lattice would imply: a conservation check that assumes the
    spacing it was written with cannot catch a case whose mesh is not the one intended.
    """
    from pinneapple_data.cae import foam as reader

    root = str(case_dir)
    files = {k: v for k, v in foam.case_files(root, time=None).items()
             if k.endswith(("points", "faces", "owner", "neighbour", "boundary"))}
    if not files:
        raise FileNotFoundError(f"{root}: no polyMesh (run blockMesh first)")
    mesh = reader.read_polymesh(files, "")
    found = [p for p in mesh.poly.patches if p["name"] == patch]
    if not found:
        raise KeyError(f"{root}: no patch {patch!r} (have: {', '.join(p['name'] for p in mesh.poly.patches)})")
    entry = found[0]
    start, count = int(entry["startFace"]), int(entry["nFaces"])
    centres, areas = [], []
    for face in range(start, start + count):
        a, b = int(mesh.poly.face_offsets[face]), int(mesh.poly.face_offsets[face + 1])
        nodes = mesh.points[mesh.poly.face_nodes[a:b]]
        centres.append(nodes.mean(axis=0))
        # the area of a planar polygon, from the cross products about its first node
        cross = np.cross(nodes - nodes[0], np.roll(nodes, -1, axis=0) - nodes[0])
        areas.append(0.5 * float(np.linalg.norm(cross.sum(axis=0))))
    return np.asarray(centres, dtype=float), np.asarray(areas, dtype=float)


def energy_balance(case_dir: str | os.PathLike[str], *, field: str, hot: str, cold: str,
                   values: Mapping[str, float], diffusivity: float) -> dict[str, float]:
    """The heat entering at ``hot`` and leaving at ``cold``, and the imbalance between them.

    Steady conduction with no source has to carry the same flux through both isothermal walls, so
    ``|q_hot + q_cold| / max(|q_hot|, |q_cold|)`` is a conservation residual that no pointwise error metric shows. The
    flux at each face is the one-sided difference between the wall value and the adjacent cell centre, over the
    distance between them, times the mesh's own face area -- the same first-order estimate the solver's boundary
    condition implies, stated as an estimate rather than as the solver's own face flux.
    """
    data = extract_fields(case_dir)
    centres = np.asarray(data["C"], dtype=float)
    values_at_cells = np.asarray(data[field], dtype=float).ravel()
    out: dict[str, float] = {}
    for name, wall_value in ((hot, float(values["hot"])), (cold, float(values["cold"]))):
        faces, areas = _patch_geometry(case_dir, name)
        nearest = np.argmin(((faces[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2), axis=1)
        distance = np.linalg.norm(centres[nearest] - faces, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            gradient = (wall_value - values_at_cells[nearest]) / distance
        out[f"q_{name}"] = float(np.sum(diffusivity * gradient * areas))
    scale = max(abs(out[f"q_{hot}"]), abs(out[f"q_{cold}"]))
    out["imbalance"] = float(abs(out[f"q_{hot}"] + out[f"q_{cold}"]) / scale) if scale else float("nan")
    return out


def mass_imbalance(record: RunRecord, *, reference_flux: float) -> float:
    """The continuity error of the last iteration, relative to the flux scale of the case.

    The **last** one, not the largest: a steady run starts with a large imbalance and reduces it, so the maximum over
    the run reports the initial transient and says nothing about what the converged solution conserves. ``reference_
    flux`` is the volumetric flux the case drives (``|U| L depth`` for the cavity), so the number is a fraction of the
    flow rather than an absolute imbalance whose size says nothing on its own.
    """
    worst = float(record.continuity.get("last_local", float("nan")))
    if not np.isfinite(worst) or reference_flux <= 0:
        return float("nan")
    return worst / float(reference_flux)


# ==============================================================================================================
# 6. The checks, and the decision
# ==============================================================================================================
@dataclass
class CaseCheck(GateResult):
    """One check of the pipeline, plus the sentence that says what passing it does and does not establish.

    It is a :class:`~pinneapple_data.schema.gates.GateResult` -- the same verdict vocabulary the bundle's own gates
    use, so the two end up in one report and one decision -- with the one thing a physics check needs and a schema
    gate does not: the claim it supports.
    """

    establishes: str = ""


def _check(check_id: str, passed: bool | None, value: float | None, tolerance: float | None, unit: str,
           detail: str, establishes: str) -> CaseCheck:
    return CaseCheck(check_id=check_id, passed=passed, value=value, tolerance=tolerance, unit=unit, detail=detail,
                     tool="pinneapple_simulation.pipelines.openfoam_dataset", establishes=establishes)


def case_checks(spec: CaseSpec, *, run: RunRecord, mesh: MeshCheck, preflight: Mapping[str, Any],
                fields: Mapping[str, np.ndarray], parameters: Mapping[str, Any],
                conservation: Mapping[str, float] | None = None) -> list[CaseCheck]:
    """The checks a case has to pass: mesh, boundary conditions, convergence, conservation, and its reference.

    Each one is arithmetic on a number the run produced, with the tolerance stated, and each carries what passing it
    establishes. A check that cannot be asked is ``passed=None`` ("not run"), never a pass.
    """
    kind = KINDS[spec.kind]
    checks: list[CaseCheck] = []

    checks.append(_check(
        "mesh", mesh.ok, float(mesh.cells), None, "1",
        f"checkMesh: {mesh.cells} cells, non-orthogonality {mesh.non_orthogonality:g}, skewness {mesh.skewness:g}, "
        f"aspect ratio {mesh.aspect_ratio:g} ({mesh.detail})",
        "the mesh is the one the solver ran on and it is one checkMesh accepts; it says nothing about whether the "
        "mesh resolves the flow"))

    # the boundary and initial conditions, from the repository's pre-flight report. Scoped to those two sections on
    # purpose: the report's *solver* section is about settings this pipeline's cases do not all have (a steady
    # conduction case has no p and no U, and the under-relaxation rule is written for a solver that couples them),
    # and a check named `boundary_conditions` that fails on a solver setting would be answering another question. The
    # whole report, solver section included, is in the case record.
    reported = preflight.get("findings", []) if preflight else []
    bc = [f for f in reported if f.get("section") in ("boundary_conditions", "initial_conditions")]
    if not reported:
        checks.append(_check("boundary_conditions", None, None, None, "1",
                             "not run: the pre-flight report produced no findings",
                             "nothing: the conditions were not checked"))
    else:
        failing = [f for f in bc if f.get("status") == "fail"]
        checks.append(_check(
            "boundary_conditions", not failing, float(len(failing)), None, "1",
            f"pre-flight {preflight.get('status')} overall, {len(bc)} boundary/initial-condition rules, "
            f"{len(failing)} failing" + (": " + "; ".join(str(f.get("title")) for f in failing[:4]) if failing else ""),
            "every patch of every field declares a condition and the declared conditions are mutually consistent; it "
            "does not say they are the physically right ones"))

    if not run.ok:
        checks.append(_check("solver", False, None, None, "1",
                             f"the run failed: {run.failed}", "nothing: the solver did not finish"))
        return checks

    # convergence: the criterion the solver itself is written on
    if spec.kind == "cavity":
        control = float(parameters.get("residual_control", 1e-6))
        worst = max((v["initial"] for v in run.residuals.values()), default=float("nan"))
        label = "max initial residual of the last iteration"
        establishes = ("the steady equations were iterated to the residual level the case asks for on this mesh; it "
                       "is a statement about the iteration, not about the discretisation error")
    else:
        control = float(parameters.get("tolerance", 1e-12))
        worst = max((v["final"] for v in run.residuals.values()), default=float("nan"))
        label = "max final residual of the linear solve"
        establishes = ("the steady linear system was solved to the tolerance the case asks for; it is a statement "
                       "about the linear algebra, not about the discretisation error")
    converged = bool(np.isfinite(worst) and worst <= control)
    checks.append(_check("convergence", converged, float(worst), control, "1",
                         f"{label} {worst:.3e} against the control {control:.1e}", establishes))

    # conservation: the number the case's own physics gives
    if conservation:
        if "imbalance" in conservation:
            value = float(conservation["imbalance"])
            checks.append(_check(
                "energy_conservation", bool(np.isfinite(value) and value <= 1e-6), value, 1e-6, "1",
                f"net heat flux through the two isothermal walls is {value:.3e} of the flux through either",
                "the steady solution carries the same energy through both walls, which is what conservation means "
                "for this case; it does not check the energy that crossed the walls is the physical one"))
        if "mass_imbalance" in conservation:
            value = float(conservation["mass_imbalance"])
            checks.append(_check(
                "mass_conservation", bool(np.isfinite(value) and value <= 1e-6), value, 1e-6, "1",
                f"worst continuity error of the run is {value:.3e} of the lid's volumetric flux",
                "the face fluxes the solver used balance to the stated fraction of the flow -- mass conservation "
                "of the discrete solution, not of the physical experiment"))

    # the case's reference: an exact solution, or a published benchmark
    exact = kind.exact(np.asarray(fields["C"], dtype=float), parameters) if "C" in fields else {}
    if exact:
        for name, reference in exact.items():
            got = np.asarray(fields[name], dtype=float).ravel()
            rel = float(np.linalg.norm(got - reference) / np.linalg.norm(reference))
            checks.append(_check(
                f"exact_solution_{name}", rel <= 1e-6, rel, 1e-6, "1",
                f"relative L2 error of {name} against the exact steady solution",
                "the discretisation reproduces a solution known in closed form -- numerical verification, not a "
                "measurement of a physical system"))
    elif spec.kind == "cavity":
        checks.append(_cavity_benchmark(spec, fields))
    return checks


def _cavity_benchmark(spec: CaseSpec, fields: Mapping[str, np.ndarray]) -> CaseCheck:
    """The centreline against Ghia's table, when the Reynolds number is one the table has a column for."""
    reynolds = int(round(float(spec.parameters.get("reynolds", 100.0))))
    try:
        measured = cavity.sample_from_fields(fields, reynolds)
        error = cavity.profile_error(cavity.GHIA_U[reynolds], measured["u"])
    except (KeyError, ValueError) as exc:
        return _check("benchmark_ghia", None, None, None, "1", f"not run: {exc}",
                      "nothing: the case could not be read at the published stations")
    return _check("benchmark_ghia", error["l2_relative"] <= 5e-2, error["l2_relative"], 5e-2, "1",
                  f"relative L2 error of u along x = 0.5 against Ghia (1982) at Re = {reynolds}: "
                  f"{error['l2_relative']:.3e} over {error['points']} stations",
                  "the solution agrees with a published benchmark to the stated level -- somebody else's solution "
                  "of the same idealised problem, which is not experimental validation of this solver")


#: The decision words, the same three the rest of the verification layer uses.
PASSED, FAILED, NOT_RUN = "PASSED", "FAILED", "NOT RUN"


def decision(report: GateReport) -> dict[str, Any]:
    """The verdict of a report: ``PASSED`` only when every check that ran passed, ``NOT RUN`` when none ran."""
    ran = [r for r in report.results if r.passed is not None]
    status = NOT_RUN if not ran else (PASSED if all(r.passed for r in ran) else FAILED)
    return {"status": status, "ran": len(ran), "failed": report.failed,
            "not_run": [r.check_id for r in report.results if r.passed is None], "claim": CLAIM}


# ==============================================================================================================
# 7. The dataset: standardised arrays with SHA-256 provenance
# ==============================================================================================================
def case_inputs(case_dir: str | os.PathLike[str]) -> dict[str, bytes]:
    """The case as it was written -- the dictionaries, the mesh and the ``0/`` directory -- as bytes.

    Read it **before** the first command runs. That is what makes the hash the identity of the case that was solved
    rather than of what the solver left behind: OpenFOAM's own post-processing writes cell centres into ``0/``, and a
    digest taken afterwards would differ between two runs of the same case. Files in later time directories are never
    part of it, which is the exclusion this function can make on its own.
    """
    return foam.case_files(str(case_dir), time="0")


def case_digest(inputs: Mapping[str, bytes]) -> str:
    """SHA-256 over the case's input files: the identity of the case, in the form the provenance record carries."""
    h = hashlib.sha256()
    for name in sorted(inputs):
        h.update(name.encode("utf-8"))
        h.update(hashlib.sha256(inputs[name]).digest())
    return f"sha256:{h.hexdigest()}"


def build_bundle(spec: CaseSpec, *, case_dir: str | os.PathLike[str], fields: Mapping[str, np.ndarray],
                 parameters: Mapping[str, Any], environment: SolverEnvironment, mesh: MeshCheck,
                 inputs: Mapping[str, bytes], run: RunRecord) -> PhysicsDataBundle:
    """The case's answer as a :class:`PhysicsDataBundle`: axes, fields, units, checks and SHA-256 provenance.

    The arrays are the standardised ones -- the cell fields placed on the ``(y, x)`` lattice of the mesh, with the
    cell-centre coordinates as the axes -- so a reader gets the same shapes whatever the case was. A vector field is
    stored as its two components rather than as a magnitude, because a magnitude cannot be turned back into a vector
    and the surrogate that learns it cannot either.
    """
    kind = KINDS[spec.kind]
    centres = np.asarray(fields["C"], dtype=float)
    x, y, _ = cell_lattice(centres, np.zeros(len(centres)))
    arrays: dict[str, np.ndarray] = {"axis:x": x, "axis:y": y}
    declared: list[Field] = []
    for name, unit in kind.fields.items():
        if name not in fields:
            continue
        values = np.asarray(fields[name], dtype=float)
        column = values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values
        _, _, grid = cell_lattice(centres, column)
        key = f"field:{name}"
        arrays[key] = grid
        declared.append(Field.from_array(name, grid, unit=unit, location="cell", axes=("y", "x")))
    files = [FileRef(path=name, sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload), role="input")
             for name, payload in sorted(inputs.items())]
    bundle = PhysicsDataBundle.from_arrays(
        arrays, fields=declared, axes=[AxisSpec("x", "m"), AxisSpec("y", "m")],
        physics=Physics(governing=kind.governing,
                        symbols={"U": "velocity", "p": "kinematic pressure", "T": "temperature",
                                 "nu": "kinematic viscosity", "DT": "thermal diffusivity"},
                        notes=f"case {spec.case_id} of kind {kind.kind}, written by this pipeline"),
        source=f"OpenFOAM {environment.version} {kind.solver} on case {spec.case_id}",
        license="Apache-2.0", title=f"{kind.kind} {spec.case_id}", id=f"{kind.kind}-{spec.case_id}",
        geometry=Geometry(kind="structured-grid", dimension=2),
        inputs=files, adapter="pinneapple_simulation.pipelines.openfoam_dataset", adapter_version="1",
        kind="simulation", citation=kind.citation,
        metadata={"case": spec.to_dict(), "parameters": dict(parameters), "run": run.to_dict(),
                  "environment": environment.to_dict(), "case_digest": case_digest(inputs)},
        config={"kind": kind.kind, "solver": kind.solver, "parameters": dict(parameters),
                "environment_digest": environment.digest, "bashrc": environment.bashrc})
    bundle.manifest.mesh.quality = {"cells": float(mesh.cells), "non_orthogonality": mesh.non_orthogonality,
                                    "skewness": mesh.skewness, "aspect_ratio": mesh.aspect_ratio}
    bundle.manifest.provenance.solver = f"openfoam-{kind.solver}"
    bundle.manifest.provenance.solver_version = environment.version
    bundle.manifest.provenance.attributes = {"environment": environment.to_dict(),
                                             "case_digest": case_digest(inputs)}
    return bundle


def _provenance_record(spec: CaseSpec, *, inputs: Mapping[str, bytes], environment: SolverEnvironment,
                       mesh: MeshCheck) -> dict[str, Any]:
    """The minimal provenance record every artifact needs, checked here so a bundle cannot be filed without one."""
    return build_provenance(
        f"openfoam-{KINDS[spec.kind].solver}", seed="deterministic", data_hash=case_digest(inputs),
        mesh={"cells": mesh.cells, "sha256": hashlib.sha256(inputs["constant/polyMesh/points"]).hexdigest()
              if "constant/polyMesh/points" in inputs else ""},
        environment=environment.digest, case=spec.case_id)


# ==============================================================================================================
# 8. The run: a config in, a dataset out
# ==============================================================================================================
def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a run configuration and check it says enough to reproduce the run."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object")
    if not data.get("kind") or data["kind"] not in KINDS:
        raise ValueError(f"{path}: kind must be one of {sorted(KINDS)}, got {data.get('kind')!r}")
    if not data.get("cases"):
        raise ValueError(f"{path}: cases must list at least one {'{id, parameters}'}")
    return data


def run_dataset(config: Mapping[str, Any], *, out: str | os.PathLike[str] | None = None,
                bashrc: str | None = None) -> dict[str, Any]:
    """Run every case of ``config`` and write the dataset: one bundle per case, the run report, and the config.

    The layout under ``out``::

        config.json                 the configuration, exactly as it was run (this is what reproduces the run)
        run.json                    the report: environment pin, per-case checks, decision, digests
        cases/<id>/                 the OpenFOAM case, with its logs
        cases/<id>.ppb/             the PhysicsDataBundle (bundle.json + arrays.npz)
        open-dataset/               the Surrogate Factory's contract, when the run has enough cases for a split

    A case that fails does not stop the run: its record says why, the run's decision is ``FAILED``, and the cases
    that did work are still written. That is what makes the pipeline usable on a machine where one case diverges.
    """
    kind = str(config["kind"])
    if kind not in KINDS:
        raise ValueError(f"unknown case kind {kind!r}; known: {sorted(KINDS)}")
    target = Path(out or config.get("out") or "runs/openfoam-dataset")
    target.mkdir(parents=True, exist_ok=True)
    timeout = float(config.get("timeout", 600.0))
    environment = pin_solver_environment(bashrc or config.get("bashrc"), needs=("blockMesh", KINDS[kind].solver,
                                                                                "postProcess", "checkMesh"))
    (target / "config.json").write_text(
        json.dumps({**dict(config), "out": str(target), "timeout": timeout}, indent=1, default=str) + "\n",
        encoding="utf-8")
    records: list[dict[str, Any]] = []
    for entry in config["cases"]:
        spec = CaseSpec(kind=kind, case_id=str(entry.get("id") or entry.get("case_id") or "case"),
                        parameters=dict(entry.get("parameters") or {}))
        records.append(_run_one(spec, target, environment, timeout=timeout))
    status = FAILED if any(r["status"] != PASSED for r in records) else PASSED
    report: dict[str, Any] = {
        "schema": CONFIG_SCHEMA, "name": str(config.get("name") or f"{kind}-dataset"), "kind": kind,
        "status": status, "claim": CLAIM, "environment": environment.to_dict(),
        "cases": records, "out": str(target),
        "case_kind": KINDS[kind].to_dict()}
    report["digest"] = _digest_of({k: v for k, v in report.items() if k != "digest"})
    (target / "run.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    exported = write_open_dataset(records, target / "open-dataset", name=report["name"])
    if exported:
        report["open_dataset"] = str(exported)
        (target / "run.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def _run_one(spec: CaseSpec, target: Path, environment: SolverEnvironment, *, timeout: float) -> dict[str, Any]:
    """One case, end to end, as a record. Never raises for a case that fails: the failure is the record."""
    kind = KINDS[spec.kind]
    case_dir = target / "cases" / spec.case_id
    record: dict[str, Any] = {"id": spec.case_id, "kind": spec.kind, "case_dir": str(case_dir),
                              "status": NOT_RUN, "checks": [], "bundle": None}
    try:
        parameters = write_case(spec, case_dir)
        record["parameters"] = parameters
        inputs = case_inputs(case_dir)
        record["case_digest"] = case_digest(inputs)
        # the mesh first, because both pre-run checks read the built mesh and neither can be asked before it exists
        meshed = run_case(case_dir, solver=kind.solver, bashrc=environment.bashrc, timeout=timeout,
                          commands=["blockMesh"])
        if not meshed.ok:
            record["run"] = meshed.to_dict()
            record["checks"] = [_check_dict(c) for c in case_checks(
                spec, run=meshed, mesh=MeshCheck(0, *[float("nan")] * 3, False, "blockMesh failed"),
                preflight={}, fields={}, parameters=parameters)]
            record["status"] = FAILED
            return record
        pre = preflight_case(case_dir)
        mesh = check_mesh(case_dir, timeout=timeout, bashrc=environment.bashrc)
        record["preflight"] = {"status": pre.get("status"), "counts": pre.get("counts", {})}
        record["mesh"] = mesh.to_dict()
        run = run_case(case_dir, solver=kind.solver, bashrc=environment.bashrc, timeout=timeout,
                       commands=[kind.solver, "postProcess -func writeCellCentres"])
        run.steps = meshed.steps + run.steps
        run.wall_seconds += meshed.wall_seconds
        run.log_tail = (meshed.log_tail + "\n" + run.log_tail)[-4000:]
        record["run"] = run.to_dict()
        fields = extract_fields(case_dir) if run.ok else {}
        conservation: dict[str, float] = {}
        if run.ok and spec.kind == "cavity":
            # the flux the lid drives: |U| = 1 m/s over a 1 m lid, one cell deep in z, so 1/n m3/s
            conservation["mass_imbalance"] = mass_imbalance(
                run, reference_flux=1.0 / float(parameters.get("n", 32)))
        elif run.ok and spec.kind == "slab":
            conservation = energy_balance(case_dir, field="T", hot="hotWall", cold="coldWall",
                                          values={"hot": parameters["T_left"], "cold": parameters["T_right"]},
                                          diffusivity=float(parameters["DT"]))
        record["conservation"] = conservation
        checks = case_checks(spec, run=run, mesh=mesh, preflight=pre, fields=fields, parameters=parameters,
                             conservation=conservation)
        bundle = None
        if run.ok and fields:
            bundle = build_bundle(spec, case_dir=case_dir, fields=fields, parameters=parameters,
                                  environment=environment, mesh=mesh, inputs=inputs, run=run)
            report = run_gates(bundle)                # the bundle's own gates: integrity, units, location, frame
            for check in checks:                      # the case's checks join them: one report, one decision
                report.results.append(check)
            report.apply(bundle)
            path = bundle.save(target / f"{spec.case_id}.ppb")
            record["bundle"] = {"path": str(path), "digest": bundle.digest(),
                                "provenance": _provenance_record(spec, inputs=inputs, environment=environment,
                                                                 mesh=mesh)}
            require_provenance(record["bundle"]["provenance"])
            record["status"] = decision(report)["status"]
            record["checks"] = [_check_dict(r) for r in report.results]
        else:
            record["checks"] = [_check_dict(c) for c in checks]
            record["status"] = decision(GateReport(results=list(checks)))["status"]
    except (OSError, ValueError, KeyError, RuntimeError) as exc:      # a case that cannot be written or read
        record["status"] = FAILED
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def _check_dict(result: GateResult) -> dict[str, Any]:
    out = {"check_id": result.check_id, "status": result.status, "passed": result.passed, "value": result.value,
           "tolerance": result.tolerance, "unit": result.unit, "detail": result.detail}
    if isinstance(result, CaseCheck):
        out["establishes"] = result.establishes
    return out


# ==============================================================================================================
# 9. The Surrogate Factory's contract
# ==============================================================================================================
def write_open_dataset(records: Sequence[Mapping[str, Any]], directory: str | os.PathLike[str], *,
                       name: str = "openfoam-dataset") -> str | None:
    """Write the run as an ``pinneapple-open-dataset-v1`` corpus, or return None with the reason recorded.

    The contract (:class:`pinneapple_arena.fieldbench.OpenDatasetSpec`) is what
    ``pp.surrogates.SurrogateFactory(...).data(path)`` reads, and it asks for three things this pipeline can only
    give when the run has them: at least three cases per partition, a design parameter that actually varies, and
    units. A run of one case is a perfectly good bundle and not a corpus, so it is not dressed up as one.
    """
    usable = [r for r in records if r.get("status") == PASSED and r.get("bundle")]
    if len(usable) < 3:
        return None
    kind = KINDS[str(usable[0]["kind"])]
    design = list(kind.design)
    varying = [d for d in design
               if len({float(r["parameters"].get(d, float("nan"))) for r in usable}) > 1]
    if not varying:
        return None
    target = Path(directory)
    (target / "cases").mkdir(parents=True, exist_ok=True)
    ordered = sorted(usable, key=lambda r: [float(r["parameters"].get(d, 0.0)) for d in varying])
    entries = []
    for record in ordered:
        bundle = PhysicsDataBundle.load(record["bundle"]["path"])
        gx, gy = np.meshgrid(bundle.axis_array("x"), bundle.axis_array("y"))
        names = bundle.manifest.fields.names()
        payload = {"coordinates": np.stack([gx.ravel(), gy.ravel()], axis=1),
                   **{f: bundle.field_array(f).ravel() for f in names}}
        path = target / "cases" / f"{record['id']}.npz"
        np.savez_compressed(path, **payload)
        entries.append({"id": str(record["id"]), "path": f"cases/{path.name}",
                        "design": {d: float(record["parameters"][d]) for d in varying}})
    fields = {f: f for f in names}
    spec = {"schema": "pinneapple-open-dataset-v1", "name": name, "format": "npz", "coordinates": "coordinates",
            "description": f"{kind.kind} cases written by the OpenFOAM reference pipeline ({kind.solver}); "
                           f"numerical convergence checked, not experimentally validated",
            "fields": fields, "design": varying,
            "units": {"coordinates": "m", **{f: kind.fields[f] for f in fields if f in kind.fields}},
            "cases": entries,
            "splits": {"train": [entries[0]["id"]], "val": [entries[1]["id"]],
                       "test": [entries[-1]["id"]]}}
    path = target / "dataset.json"
    path.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    return str(path)


# ==============================================================================================================
# 10. The command line: one command reproduces the run
# ==============================================================================================================
def _config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.config:
        return load_config(args.config)
    parameters: dict[str, Any] = {}
    for item in args.param or []:
        key, _, value = str(item).partition("=")
        if not key or not value:
            raise SystemExit(f"--param needs key=value, got {item!r}")
        try:
            parameters[key] = float(value)
        except ValueError:
            parameters[key] = value
    return {"schema": CONFIG_SCHEMA, "name": args.name or f"{args.kind}-dataset", "kind": args.kind,
            "cases": [{"id": args.case_id or f"{args.kind}-1", "parameters": parameters}],
            "timeout": args.timeout, "out": args.out}


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m pinneapple_simulation.pipelines.openfoam_dataset`` -- write, run, check and file one dataset."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", help="a run configuration written by a previous run (reproduces it exactly)")
    parser.add_argument("--kind", choices=sorted(KINDS), default="cavity", help="which reference case to run")
    parser.add_argument("--param", action="append", metavar="KEY=VALUE",
                        help="a case parameter (reynolds=100, n=32, T_left=2); repeatable")
    parser.add_argument("--case-id", help="the id of the case this run writes")
    parser.add_argument("--name", help="the name of the dataset")
    parser.add_argument("--out", default=None,
                        help="where the dataset is written (default: the config's own 'out', else "
                             "runs/openfoam-dataset)")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per command before it is killed")
    parser.add_argument("--bashrc", help="the OpenFOAM etc/bashrc (default: the one this machine has)")
    parser.add_argument("--discover", metavar="ROOT", help="list the OpenFOAM cases under ROOT and exit")
    args = parser.parse_args(argv)
    if args.discover:
        for case in discover_cases(args.discover):
            print(f"{case['name']:<32} {case['solver']:<16} {len(case['times'])} time(s)  {case['path']}")
        return 0
    config = _config_from_args(args)
    report = run_dataset(config, out=args.out, bashrc=args.bashrc)
    print(f"{report['name']}: {report['status']}  ({report['environment']['version']}, "
          f"pin {report['environment']['digest'][:12]}...)")
    for case in report["cases"]:
        print(f"  {case['id']:<16} {case['status']:<8} " + ", ".join(
            f"{c['check_id']}:{c['status']}" for c in case.get("checks", [])))
        if case.get("error"):
            print(f"    {case['error']}")
    print(f"  -> {report['out']}")
    return 0 if report["status"] == PASSED else 1


if __name__ == "__main__":                                       # pragma: no cover - exercised by the CLI test
    sys.exit(main())
