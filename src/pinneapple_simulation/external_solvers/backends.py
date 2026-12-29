"""The solver implementations this repository already had, behind the one contract of :mod:`.contract`.

Nothing is reimplemented here. Each backend calls the module it wraps -- ``openfoam.campaign``/``openfoam.field_reader``,
``calculix.inp``/``frd``/``runner``, ``ansys.runner``/``journal_builder``, ``numerical_solvers.fenics_bridge``,
``matlab.runner`` -- and adds only the four things the contract asks of it: what it needs (:meth:`_requirements`),
how a neutral :class:`~.contract.SolverCase` becomes its input (``prepare``), how it starts (``_start``), and which
log lines mean converged or diverged (``converged_markers`` / ``divergence_markers`` fed to
:func:`~.contract.classify_run`).

Two of the six are the pair the cross-backend test runs: :class:`CalculiXBackend` (the ``ccx`` binary or the bundled
Docker image) and :class:`SolidFEMBackend` (the in-process hexahedral elasticity solver of
``numerical_solvers.solid_fem``, which needs no executable and no licence). They take the same
:meth:`~.contract.SolverCase.cantilever`, and their displacement fields arrive in the same schema with provenance
naming each backend and its version -- which is what makes two solvers comparable rather than merely both installed.

a commercial multiphysics platform is not among them on purpose: no implementation of it exists in this repository, its Python coupling needs a
licensed commercial client and its model files are binary, so it cannot be exercised here -- see the module docstring
of :mod:`.contract` and ``docs/guides/external_solver_contract.md``.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .contract import (
    COMPRESSIBLE_FLOW,
    ENVIRONMENT,
    EXECUTABLE,
    HEAT_TRANSFER,
    INCOMPRESSIBLE_FLOW,
    LICENCE,
    LINEAR_ELASTICITY,
    MODULE,
    MULTIBODY,
    OPAQUE,
    SHALLOW_WATER,
    VERSION,
    CaseUnsupported,
    ExternalSolver,
    Requirement,
    RunHandle,
    SolverCase,
    SolverError,
    SolverResults,
    SolverState,
    SolverStatus,
    classify_run,
    register_solver,
)

__all__ = ["BackendMissing", "OpenFOAMBackend", "CalculiXBackend", "FEniCSxBackend", "AnsysFluentBackend",
           "MatlabBackend", "SolidFEMBackend", "SU2Backend", "ElmerBackend", "MooseBackend", "AnugaBackend", "PyFEMBackend", "DawnBackend", "BACKENDS",
           "BACKEND_CLASSES"]


class BackendMissing(SolverError):
    """A backend module is missing although its own check said it was there (an extra is required)."""


def _module_requirement(name: str, *, fix: str, kind: str = MODULE) -> Requirement:
    """``import name`` as a requirement: present with its version, or missing with the reason."""
    try:
        module = import_module(name)
    except Exception as exc:                          # noqa: BLE001 - a probe answer, not a failure
        return Requirement(kind, name, False, f"{type(exc).__name__}: {exc}", fix)
    return Requirement(kind, name, True, str(getattr(module, "__version__", "installed")), "")


def _version_tuple(text: str) -> tuple[int, int] | None:
    """``"0.9.0"`` -> ``(0, 9)``: the major/minor a version requirement compares, or None when there is no number."""
    m = re.match(r"\s*(\d+)\.(\d+)", str(text or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _first_line(text: str, default: str = "") -> str:
    return next((ln.strip() for ln in text.strip().splitlines() if ln.strip()), default)


# ---------------------------------------------------------------------------------------------- OpenFOAM
class OpenFOAMBackend(ExternalSolver):
    """OpenFOAM: a case directory, the mesh command, the solver, the log.

    ``check_environment`` asks the environment itself rather than trusting ``PATH``: a distribution package puts
    ``blockMesh`` on the path but the binaries only run with the OpenFOAM environment sourced, so the probe sources
    the ``bashrc`` (:mod:`.openfoam.environment`) and reports what it provides. The one case it stages is
    :data:`~.contract.OPAQUE` (``SolverCase.case_directory``): the case files are OpenFOAM's own, and rewriting them
    from a neutral description would be a mesher, not a contract.
    """

    name = "openfoam"
    kind = "openfoam"
    converged_markers = (r"^End\s*$",)
    divergence_markers = (r"Min\([^)]*\) = (?:nan|[-+]?inf)", r"Max\([^)]*\) = (?:nan|[-+]?inf)",
                          r"FOAM FATAL[^\n]*(?:Floating point|divergen)", r"sigFpe", r"bounding \w+.*= nan")

    def __init__(self, workdir: str | Path | None = None, *, solver: str = "icoFoam", bashrc: str | None = None,
                 commands: Sequence[str] | None = None, edits: Sequence[dict] | None = None,
                 fields: Sequence[str] = ("p", "U"), case_subdir: str = "case",
                 patterns: Sequence[str] | None = None, environ: dict[str, str] | None = None,
                 log_name: str = "solver.log"):
        super().__init__(workdir, log_name=log_name)
        from .openfoam.environment import FOAM_BASHRCS, find_bashrc

        self.solver = solver
        self.edits = list(edits or ())
        self.commands = list(commands) if commands is not None else None
        self.fields = tuple(fields)
        self.case_subdir = case_subdir
        self.environ = environ
        self.bashrc = find_bashrc(bashrc, patterns=FOAM_BASHRCS if patterns is None else tuple(patterns),
                                  environ=environ)

    @property
    def case_dir(self) -> Path:
        return self.workdir / self.case_subdir

    def _requirements(self) -> Sequence[Requirement]:
        from .openfoam.environment import probe

        environ = self.environ if self.environ is not None else dict(os.environ)
        executables = tuple(dict.fromkeys(("blockMesh", self.solver)))
        loaded = probe(self.bashrc, executables, environ=environ) if self.bashrc else None
        found = (loaded or {}).get("executables", {})

        def solver_paths() -> tuple[bool, str, str]:
            if self.bashrc and loaded is not None and not loaded["sourced"]:
                return (False, f"the bashrc {self.bashrc} did not load: {loaded['error']}",
                        "source it by hand and fix what it reports, or point FOAM_BASHRC at a working one")
            missing = [e for e in executables if not found.get(e) and not shutil.which(e)]
            if missing:
                return (False, f"OpenFOAM not found ({', '.join(missing)} not on PATH and no bashrc)",
                        "install OpenFOAM, or set FOAM_BASHRC (or the step's bashrc) to its etc/bashrc")
            detail = ", ".join(f"{e}={found.get(e) or shutil.which(e)}" for e in executables)
            return True, detail, ""

        def environment() -> tuple[bool, str, str]:
            if self.bashrc or environ.get("WM_PROJECT_DIR"):
                return True, (f"bashrc {self.bashrc}" if self.bashrc
                              else f"WM_PROJECT_DIR={environ['WM_PROJECT_DIR']}"), ""
            return (False, f"{self.solver} is on PATH but the OpenFOAM environment is not loaded and no bashrc was "
                           "found: source it, or set FOAM_BASHRC", "source the OpenFOAM bashrc before running")

        def version() -> Requirement:
            v = (loaded or {}).get("version") or environ.get("WM_PROJECT_VERSION")
            if not v and self.bashrc:                  # the release directory names its own version: OpenFOAM-v2606
                v = Path(self.bashrc).parent.parent.name
            if v:
                return Requirement(VERSION, "OpenFOAM version", True, str(v))
            return Requirement(VERSION, "OpenFOAM version", True, "not read (the environment is not loaded here)",
                               verified=False)

        return (self._probe(EXECUTABLE, "blockMesh and " + self.solver, solver_paths),
                self._probe(ENVIRONMENT, "OpenFOAM environment", environment),
                self._probe(VERSION, "OpenFOAM version", version),
                Requirement(LICENCE, "OpenFOAM licence", True, "none: OpenFOAM is free software (GPL)"))

    def prepare(self, case: SolverCase) -> Path:
        if case.physics not in (OPAQUE, INCOMPRESSIBLE_FLOW):
            raise CaseUnsupported(f"openfoam stages a case directory ({OPAQUE}) or an incompressible flow case "
                                  f"({INCOMPRESSIBLE_FLOW}), not {case.physics!r}")
        if case.source is None:
            raise CaseUnsupported("openfoam needs case.source: the directory holding the OpenFOAM case")
        src = Path(case.source)
        if not src.is_dir():
            raise CaseUnsupported(f"the OpenFOAM case {src} does not exist")
        from .openfoam.campaign import edit_file

        shutil.rmtree(self.case_dir, ignore_errors=True)
        shutil.copytree(src, self.case_dir)
        for e in case.parameters.get("edits", self.edits):
            edit_file(self.case_dir / e["file"], e["key"], str(e["value"]))
        self.solver = case.parameters.get("solver", self.solver)
        self.commands = list(case.parameters.get("commands", self.commands or ["blockMesh", self.solver]))
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        import shlex

        line = "cd " + shlex.quote(str(self.case_dir)) + " && " + " && ".join(
            f"{c} > log.{c.split()[0]} 2>&1" for c in self.commands)
        if self.bashrc:
            line = f"source {shlex.quote(self.bashrc)} >/dev/null 2>&1 && " + line
        argv = ["bash", "-c", line]
        process = self._spawn(argv)
        return RunHandle.new(self.name, self.workdir, argv=argv, log_path=self.log_path, process=process)

    def _solver_log(self) -> str:
        p = self.case_dir / f"log.{self.solver.split()[0]}"
        return p.read_text(errors="replace") if p.is_file() else ""

    def _progress(self, log: str) -> dict[str, Any]:
        from .openfoam.campaign import parse_solver_log

        health = parse_solver_log(self._solver_log())
        return {k: health[k] for k in ("last_time", "steps", "courant_max") if health.get(k) is not None}

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        from .openfoam.campaign import parse_solver_log

        solver_log = self._solver_log()
        health = parse_solver_log(solver_log) if solver_log else {}
        times = sorted((d.name for d in self.case_dir.glob("*") if d.is_dir() and _is_number(d.name)), key=float)
        return classify_run(backend=self.name, log=handle.read_log() + "\n" + solver_log, returncode=returncode,
                            converged=self.converged_markers, divergence=self.divergence_markers,
                            artefacts={f"log.{self.solver.split()[0]}": bool(solver_log),
                                       "a time directory": bool(times)},
                            elapsed_s=handle.elapsed_s,
                            progress={k: health[k] for k in ("last_time", "steps", "courant_max")
                                      if health.get(k) is not None},
                            version=self.version())

    def _results(self) -> SolverResults:
        import numpy as np

        from .openfoam.campaign import parse_solver_log
        from .openfoam.field_reader import openfoam_case_to_upd

        health = parse_solver_log(self._solver_log())
        sample = openfoam_case_to_upd(str(self.case_dir), fields=self.fields)
        fields = {k: np.asarray(v) for k, v in dict(sample.state).items() if not k.startswith("_")}
        return SolverResults(backend=self.name, version=self.version(), fields=fields,
                             scalars={k: health[k] for k in ("last_time", "steps") if health.get(k) is not None}
                             | ({"courant_max": health["courant_max"]} if health.get("courant_max") else {}),
                             coords={k: np.asarray(v) for k, v in (sample.domain.get("coords") or {}).items()},
                             provenance={"physics_domain": "cfd", "case_dir": str(self.case_dir),
                                         "solver": self.solver, "time_dir": sample.provenance.get("time_dir"),
                                         "status": "converged"})


# ---------------------------------------------------------------------------------------------- CalculiX
class CalculiXBackend(ExternalSolver):
    """Implicit structural FEM through ``ccx``: the native binary when it is on ``PATH``, else the bundled Debian image.

    The deck comes from a neutral :meth:`~.contract.SolverCase.cantilever` through ``calculix.inp``; the answer comes
    back from ``calculix.frd``. A run whose ``.frd`` holds non-finite displacements is reported ``diverged`` even when
    the log looks clean -- a NaN field is what a diverged structural solve leaves behind, and calling it converged
    because the process exited 0 is how a wrong number reaches a report.
    """

    name = "calculix"
    kind = "calculix"
    converged_markers = (r"^\s*Job finished\s*$", r"^\s*\*END\b")
    divergence_markers = (r"\*ERROR[^\n]*(?:no convergence|does not converge|divergen)",
                          r"increment size[^\n]*(?:smaller than|below) (?:the )?minimum",
                          r"\bno convergence\b", r"^\s*nan\s*$")

    def __init__(self, workdir: str | Path | None = None, *, job: str = "case", threads: int = 1,
                 backend: str | None = None, image: str | None = None, platform: str | None = None,
                 log_name: str = "solver.log"):
        super().__init__(workdir, log_name=log_name)
        self.job = job
        self.threads = threads
        self.backend_kind = backend
        self.image = image
        self.platform = platform

    @property
    def frd(self) -> Path:
        return self.workdir / f"{self.job}.frd"

    def _requirements(self) -> Sequence[Requirement]:
        from .calculix.runner import IMAGE, ccx_backend, ccx_executable

        def ccx() -> tuple[bool, str, str]:
            kind = self.backend_kind or ccx_backend()
            if kind == "native":
                return True, str(ccx_executable()), ""
            if kind == "docker":
                return True, f"docker (the bundled image {IMAGE})", ""
            return (False, "CalculiX (ccx) not on PATH and Docker is not available",
                    "install CalculiX (apt install calculix-ccx, or conda install -c conda-forge calculix) or start "
                    "Docker")

        def version() -> Requirement:
            """Informational: a ``ccx`` that runs but will not say its version is still a usable solver, so an
            unreadable version never counts as missing -- it is reported unverified, and gives no provenance version."""
            kind = self.backend_kind or ccx_backend()
            if kind == "native":
                p = subprocess.run([ccx_executable() or "ccx", "-v"], capture_output=True, text=True, timeout=15)
                m = re.search(r"Version\s+([\w.\-]+)", p.stdout + p.stderr)
                if m:
                    return Requirement(VERSION, "CalculiX version", True, m.group(1))
                return Requirement(VERSION, "CalculiX version", True,
                                   f"not read (ccx -v printed {_first_line(p.stdout + p.stderr, 'nothing')!r})",
                                   verified=False)
            if kind == "docker":
                from .calculix.runner import _docker_env, image_version

                tag = self.image or IMAGE
                inspected = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, env=_docker_env())
                if inspected.returncode != 0:
                    return Requirement(VERSION, "CalculiX version", True, f"{tag} (built on the first run)",
                                       verified=False)
                v = image_version(tag, self.platform)
                return Requirement(VERSION, "CalculiX version", True, v or f"{tag} (version unread)",
                                   verified=bool(v))
            return Requirement(VERSION, "CalculiX version", True, "not read (no CalculiX to ask)", verified=False)

        return (self._probe(EXECUTABLE, "ccx", ccx),
                self._probe(VERSION, "CalculiX version", version),
                Requirement(LICENCE, "CalculiX licence", True,
                            "none: CalculiX is free software (GPL); the bundled image carries Debian's calculix-ccx"))

    def prepare(self, case: SolverCase) -> Path:
        self._require_case_supported(case, physics=(LINEAR_ELASTICITY,), dimension=3)
        from .calculix.inp import cantilever_hex_mesh, write_inp

        g, m = case.geometry, case.mesh
        element = case.parameters.get("element_type", "C3D20R")
        model = cantilever_hex_mesh(g["L"], g["b"], g["h"], nx=m.get("nx", 20), ny=m.get("ny", 2),
                                    nz=m.get("nz", 2), element_type=element)
        model.E = float(case.material.get("E", 210e9))
        model.nu = float(case.material.get("nu", 0.3))
        model.boundary = []
        for bc in case.boundary_conditions:
            if bc.get("type") != "clamp":
                raise CaseUnsupported(f"calculix takes a 'clamp' boundary condition, not {bc.get('type')!r}")
            dofs = bc.get("dofs", (0, 1, 2))
            model.boundary.append(("FIXED", min(dofs) + 1, max(dofs) + 1, 0.0))
        model.cloads = []
        for load in case.loads:
            if load.get("type") != "force":
                raise CaseUnsupported(f"calculix takes a nodal 'force' load, not {load.get('type')!r}")
            value = list(load["value"])
            tip = model.nsets["TIP"]
            for dof, component in enumerate(value, start=1):
                if component:
                    model.cloads += [(str(n), dof, component / len(tip)) for n in tip]
        self.job = case.parameters.get("job", self.job)
        write_inp(model, str(self.workdir / f"{self.job}.inp"))
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        from .calculix.runner import ccx_command

        argv = ccx_command(str(self.workdir), self.job, threads=self.threads, backend=self.backend_kind,
                           image=self.image, platform=self.platform)
        process = self._spawn(argv, env={"OMP_NUM_THREADS": str(self.threads)})
        return RunHandle.new(self.name, self.workdir, argv=argv, log_path=self.log_path, process=process)

    def _progress(self, log: str) -> dict[str, Any]:
        steps = re.findall(r"increment\s+(\d+)", log)
        return {"increment": int(steps[-1])} if steps else {}

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        status = classify_run(backend=self.name, log=handle.read_log(), returncode=returncode,
                              converged=self.converged_markers, divergence=self.divergence_markers,
                              artefacts={f"{self.job}.frd": self.frd.is_file()}, elapsed_s=handle.elapsed_s,
                              progress=self._progress(handle.read_log()), version=self._known_version())
        if not status.ok:
            return status
        nonfinite = self._nonfinite_displacement()
        if nonfinite:
            return SolverStatus(SolverState.DIVERGED, self.name, self._known_version(), returncode, {},
                                (nonfinite,), "the result holds non-finite displacements", handle.elapsed_s)
        return status

    def _nonfinite_displacement(self) -> str | None:
        """The first non-finite value the .frd holds in a component that carries data, as evidence, or None.

        CalculiX declares components it does not write (``DISP``'s fourth, ``ALL``, is the resultant cgx computes),
        and the reader fills those with NaN; a column with no finite value at all is therefore skipped -- unless the
        whole block is like that, which is a result with nothing in it and is reported as diverged.
        """
        import numpy as np

        from .calculix.frd import read_frd

        try:
            results = read_frd(str(self.frd))
        except Exception as exc:                      # noqa: BLE001 - an unreadable .frd is a result to report
            return f"the .frd could not be read: {type(exc).__name__}: {exc}"
        for step in results.steps:
            for name, values in step.items():
                arr = np.asarray(values, dtype=float)
                if not arr.size:
                    continue
                arr2 = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr.reshape(-1, 1)
                written = np.isfinite(arr2).any(axis=0)
                if written.any():
                    bad = int((~np.isfinite(arr2[:, written])).sum())
                    if bad:
                        return f"{name} holds {bad} non-finite values"
                elif not np.isfinite(arr2).any():
                    return f"{name} holds no finite value at all"
        return None

    def _results(self) -> SolverResults:
        import numpy as np

        from .calculix.frd import read_frd

        results = read_frd(str(self.frd))
        disp = results.field("DISP") if any("DISP" in s for s in results.steps) else None
        fields: dict[str, Any] = {}
        scalars: dict[str, float | int] = {"nodes": int(len(results.node_ids))}
        if disp is not None:
            fields["U"] = np.asarray(disp)
            scalars["max_displacement"] = float(np.linalg.norm(np.asarray(disp)[:, :3], axis=1).max())
        if any("STRESS" in s for s in results.steps):
            fields["S"] = np.asarray(results.field("STRESS"))
        coords = np.asarray(results.coords)
        return SolverResults(backend=self.name, version=self.version(), fields=fields, scalars=scalars,
                             coords={n: coords[:, i] for i, n in enumerate(("x", "y", "z")[:coords.shape[1]])},
                             units={"U": "m", "S": "Pa", "max_displacement": "m"},
                             provenance={"physics_domain": "structural", "job": self.job,
                                         "deck": str(self.workdir / f"{self.job}.inp"), "status": "converged"})


# ---------------------------------------------------------------------------------------------- in-process FEM
class SolidFEMBackend(ExternalSolver):
    """3-D linear elasticity in-process (``numerical_solvers.solid_fem``: 8-node hexahedra with incompatible modes, the
    element Abaqus calls C3D8I), with no executable and no licence to check.

    It is the second half of the cross-backend test: the same ``SolverCase.cantilever`` as :class:`CalculiXBackend`,
    with a different element, a different solver and the same schema out -- so the contract is shown to be a layer and
    not a renaming of one program.
    """

    name = "pinneapple-solid-fem"
    kind = "solid-fem"
    converged_markers = (r"^solved: \d+ free degrees of freedom$",)
    divergence_markers = (r"^the solve raised\b", r"non-finite")

    def _requirements(self) -> Sequence[Requirement]:
        import numpy
        import scipy

        import pinneapple

        return (Requirement(MODULE, "numpy", True, numpy.__version__),
                Requirement(MODULE, "scipy", True, scipy.__version__),
                Requirement(VERSION, "PINNeAPPle version", True, getattr(pinneapple, "__version__", "installed")),
                Requirement(EXECUTABLE, "solver executable", True, "none: it solves in this process"),
                Requirement(LICENCE, "licence", True, "none: the element is our own implementation"))

    def prepare(self, case: SolverCase) -> Path:
        self._require_case_supported(case, physics=(LINEAR_ELASTICITY,), dimension=3)
        from ..numerical_solvers.solid_fem import box_mesh

        g, m = case.geometry, case.mesh
        # the same box as the CalculiX deck (y and z from 0, not centred), so both backends see one geometry
        self._mesh = box_mesh(g["L"], g["b"], g["h"], m.get("nx", 20), m.get("ny", 2), m.get("nz", 2),
                              origin=(0.0, g["b"] / 2, g["h"] / 2))
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        import numpy as np

        from ..numerical_solvers.solid_fem import SolidFEM

        case = self.case
        mesh = self._mesh
        try:
            fem = SolidFEM(mesh, E=float(case.material.get("E", 210e9)), nu=float(case.material.get("nu", 0.3)))
            for bc in case.boundary_conditions:
                if bc.get("type") != "clamp":
                    raise CaseUnsupported(f"the in-process backend takes a 'clamp', not {bc.get('type')!r}")
                side = {"x-": ("x", 0.0), "x+": ("x", case.geometry["L"])}[bc.get("side", "x-")]
                fem.fix(mesh.nodes_on(**{side[0]: side[1]}), dofs=tuple(bc.get("dofs", (0, 1, 2))))
            for load in case.loads:
                if load.get("type") != "force":
                    raise CaseUnsupported(f"the in-process backend takes a nodal 'force', not {load.get('type')!r}")
                fem.load_face(mesh.face_nodes("x+"), tuple(load["value"]))
            result = fem.solve()
        except Exception as exc:                      # noqa: BLE001 - it is the run's log that carries the failure
            self.log_path.write_text(f"the solve raised {type(exc).__name__}: {exc}\n")
            status = classify_run(backend=self.name, log=self.log_path.read_text(), returncode=1,
                                  converged=self.converged_markers, divergence=self.divergence_markers,
                                  version=self._known_version())
            return RunHandle.new(self.name, self.workdir, log_path=self.log_path, status=status)
        self._result = result
        free = int(3 * len(mesh.nodes) - len(fem._fixed))
        finite = bool(np.isfinite(result.u).all())
        self.log_path.write_text(
            f"solved: {free} free degrees of freedom\n"
            f"max displacement {result.max_displacement:.10g} m\n"
            + ("" if finite else "non-finite values in the displacement field\n"))
        status = classify_run(backend=self.name, log=self.log_path.read_text(), returncode=0,
                              converged=self.converged_markers, divergence=self.divergence_markers,
                              artefacts={"displacement field": bool(np.isfinite(result.u).all())},
                              elapsed_s=0.0, progress={"free_dofs": free}, version=self._known_version())
        return RunHandle.new(self.name, self.workdir, log_path=self.log_path, status=status)

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        return classify_run(backend=self.name, log=handle.read_log(), returncode=returncode,
                            converged=self.converged_markers, divergence=self.divergence_markers,
                            elapsed_s=handle.elapsed_s, version=self._known_version())

    def _results(self) -> SolverResults:
        import numpy as np

        res = self._result
        nodes = np.asarray(res.mesh.nodes)
        return SolverResults(backend=self.name, version=self.version(),
                             fields={"U": np.asarray(res.u), "von_mises": np.asarray(res.von_mises)},
                             scalars={"max_displacement": float(res.max_displacement),
                                      "nodes": int(len(nodes)), "elements": int(len(res.mesh.elements))},
                             coords={n: nodes[:, i] for i, n in enumerate(("x", "y", "z"))},
                             units={"U": "m", "von_mises": "Pa", "max_displacement": "m"},
                             provenance={"physics_domain": "structural", "element": "C3D8I equivalent",
                                         "status": "converged"})


# ---------------------------------------------------------------------------------------------- FEniCSx / DOLFINx
class FEniCSxBackend(ExternalSolver):
    """Plane elasticity and steady conduction through ``numerical_solvers.fenics_bridge`` (DOLFINx, or legacy FEniCS
    when that is what the machine has).

    The bridge forms plane stress/strain with a body force and Dirichlet boundaries -- no traction term -- so the
    neutral cases it takes are :meth:`~.contract.SolverCase.plane_cantilever`, whose uniform load becomes the body
    force ``q / h``, and :meth:`~.contract.SolverCase.conduction`, whose closed form the field can be measured against.
    Its labels come from the bridge's own supported kinds: anything else is :class:`~.contract.CaseUnsupported`.

    Read the plane case for what it is: P1 triangles lock in bending, so a slender cantilever comes back far too stiff
    (L/h = 10 under-predicts the tip deflection by an order of magnitude here). That is a property of the discretisation,
    not of the contract -- measure this backend against a closed form (the conduction case) and use
    :mod:`.openfoam`/:class:`CalculiXBackend` for the structural claims, which are checked against beam theory.

    The DOLFINx API is asked, not assumed: the bridge sends ``petsc_options_prefix`` exactly where the constructor's
    signature requires it, which is what 0.10 and newer do. A release outside the tested range is reported as a missing
    version with the range in the fix, because "installed" and "usable" are different answers -- 01/12/2026 measured
    that answer against 0.10.0 and 0.11.0, where the previous note ("0.10 removed ``LinearProblem``") was simply wrong.
    """

    name = "fenicsx"
    kind = "fenicsx"
    converged_markers = (r"^solved:",)
    #: A raise is not a divergence: the run never started. It is left to the non-zero exit code, which reports FAILED
    #: with the exception as the evidence (measured 01/12/2026: a missing constructor argument read as "the solver
    #: reported a divergence", which is the wrong story to carry into a campaign report).
    divergence_markers = (r"non-finite", r"DIVERGED_(?:MAX_IT|BREAKDOWN|DIVERGED_ITS)")

    _PDES = {(LINEAR_ELASTICITY, "plane_stress"): "linear_elasticity_plane_stress",
             (LINEAR_ELASTICITY, "plane_strain"): "linear_elasticity_plane_strain",
             (HEAT_TRANSFER, None): "heat_equation_steady"}

    #: The DOLFINx releases the bridge speaks, inclusive. Widened to 0.11 on 01/12/2026: the bridge now passes
    #: ``petsc_options_prefix`` exactly where the signature demands it, and the two claims that kept 0.10 out --
    #: ``LinearProblem`` removed, the C++ space required by ``FunctionSpace`` -- are both false: the class still exists
    #: with the extra required keyword, and the bridge already used the ``functionspace()`` factory.
    DOLFINX_RANGE = ((0, 8), (0, 11))
    #: What to install instead, in the report and in the fix.
    DOLFINX_FIX = ("conda install -c conda-forge fenics-dolfinx mpich pyvista "
                   "(0.8 to 0.11 are the releases numerical_solvers.fenics_bridge speaks)")

    def _requirements(self) -> Sequence[Requirement]:
        found = None
        for name in ("dolfinx", "dolfin"):
            req = _module_requirement(name, fix=self.DOLFINX_FIX)
            if req.ok:
                found = req
                break
        licence = Requirement(LICENCE, "FEniCS licence", True, "none: FEniCS is free software (LGPL)")
        if found is None:
            # dolfinx is not pip-installable into an arbitrary environment on macOS, so "not importable here" is not
            # the same answer as "not on this machine": an external conda environment that has both dolfinx and torch
            # can run the same bridge, and :mod:`.fenics.remote` runs it there. Probed by importing, never by name.
            from .fenics.remote import find, probe

            external = find()
            if external is None:
                return (Requirement(MODULE, "dolfinx (or legacy dolfin)", False,
                                    "neither dolfinx nor dolfin is importable here, and no environment on this "
                                    "machine has both dolfinx and torch", self.DOLFINX_FIX), licence)
            _, said = probe(external)
            # PROBE prints "OK <dolfinx version> <torch version>": the bridge's version is the first of the two.
            parts = said.split()
            version_text = parts[1] if len(parts) > 1 and parts[0] == "OK" else "not read"
            return (Requirement(MODULE, "dolfinx (external environment)", True, f"dolfinx in {external}"),
                    Requirement(VERSION, "FEniCS version", True, version_text), licence)
        version = Requirement(VERSION, "FEniCS version", True, found.detail)
        released = _version_tuple(found.detail)
        low, high = self.DOLFINX_RANGE
        if found.name == "dolfinx" and released is not None and not low <= released <= high:
            version = Requirement(
                VERSION, "dolfinx version", False,
                f"{found.detail} is outside what this bridge speaks ({low[0]}.{low[1]}-{high[0]}.{high[1]}: the "
                "bridge sends petsc_options_prefix only where the signature has it, and was tested up to "
                f"{high[0]}.{high[1]})", self.DOLFINX_FIX)
        return (found, version, licence)

    def prepare(self, case: SolverCase) -> Path:
        if case.physics == LINEAR_ELASTICITY and case.dimension == 2:
            kind = self._PDES[(LINEAR_ELASTICITY, case.parameters.get("model", "plane_stress"))]
        elif case.physics == HEAT_TRANSFER:
            kind = self._PDES[(HEAT_TRANSFER, None)]
        else:
            raise CaseUnsupported(f"fenicsx runs the bridge's plane elasticity (2-D) or steady heat, not "
                                  f"{case.physics!r} in {case.dimension}-D")
        scalar = kind == self._PDES[(HEAT_TRANSFER, None)]
        g, m = case.geometry, case.mesh
        bounds = (0.0, 0.0, float(g.get("L", 1.0)), float(g.get("h", g.get("H", 1.0))))
        conditions = {}
        for i, bc in enumerate(case.boundary_conditions):
            side = {"x-": "left", "x+": "right", "y-": "bottom", "y+": "top"}.get(bc.get("side"), "left")
            value = bc.get("value", 0.0)
            if isinstance(value, (list, tuple)):
                value = float(value[0]) if scalar else list(value)
            else:
                value = float(value) if scalar else [float(value), 0.0]
            conditions[bc.get("name", f"bc{i}")] = SimpleNamespace(type=bc.get("type", "dirichlet"), side=side,
                                                                   value=value)
        if scalar:
            parameters = {"k": float(case.material.get("k", case.parameters.get("k", 1.0))),
                          "f": float(case.parameters.get("source", 0.0))}
        else:
            parameters = {"E": float(case.material.get("E", 1e6)), "nu": float(case.material.get("nu", 0.3))}
            for load in case.loads:
                if load.get("type") == "uniform_load":     # a load per length over the depth of the beam
                    depth = bounds[3] - bounds[1]
                    direction = load.get("direction", [0.0, -1.0])
                    parameters["f"] = [float(direction[0]) * float(load["value"]) / depth,
                                       float(direction[1]) * float(load["value"]) / depth]
                else:
                    raise CaseUnsupported(f"the FEniCS bridge carries a body force, not a {load.get('type')!r} load")
            parameters.update({k: v for k, v in case.parameters.items() if k in ("mu",)})
        self._spec = SimpleNamespace(kind=kind, domain_bounds=bounds, conditions=conditions, parameters=parameters)
        self._mesh_size = (int(m.get("nx", 32)), int(m.get("ny", 32)))
        self._scalar = scalar
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        import numpy as np

        try:
            if _module_requirement("dolfinx", fix="").ok:
                fields, coordinates, dofs = self._solve_here()
            else:
                fields, coordinates, dofs = self._solve_elsewhere(timeout)
            if not fields:
                raise BackendMissing("the FEniCS bridge returned no fields")
            finite = all(np.isfinite(np.asarray(v)).all() for v in fields.values())
        except Exception as exc:                      # noqa: BLE001 - the run's log carries the failure
            self.log_path.write_text(f"the solve raised {type(exc).__name__}: {exc}\n")
            status = classify_run(backend=self.name, log=self.log_path.read_text(), returncode=1,
                                  converged=self.converged_markers, divergence=self.divergence_markers,
                                  version=self._known_version())
            return RunHandle.new(self.name, self.workdir, log_path=self.log_path, status=status)
        self._fields = fields
        self._coords = np.asarray(coordinates) if coordinates is not None else np.empty((0, 0))
        self.log_path.write_text(f"solved: {dofs} dofs, kind {self._spec.kind}\n"
                                 + ("" if finite else "non-finite values in the solution\n"))
        status = classify_run(backend=self.name, log=self.log_path.read_text(), returncode=0,
                              converged=self.converged_markers, divergence=self.divergence_markers,
                              artefacts={"solution": finite}, elapsed_s=0.0, version=self._known_version())
        return RunHandle.new(self.name, self.workdir, log_path=self.log_path, status=status)

    def _solve_here(self) -> tuple[dict, Any, int]:
        """The bridge in this interpreter, for the machines where dolfinx is importable here."""
        from ..numerical_solvers.fenics_bridge import FEnicsBridge

        bridge = FEnicsBridge(mesh_nx=self._mesh_size[0], mesh_ny=self._mesh_size[1], solver_backend="dolfinx")
        output = bridge.forward(self._spec)
        fields = dict(output.extras.get("fields") or {})
        if not fields:
            raise BackendMissing(f"the FEniCS bridge returned no fields: "
                                 f"{output.extras.get('error', 'no error reported')}")
        return fields, output.extras.get("dof_coordinates"), int(output.extras.get("dofs") or 0)

    def _solve_elsewhere(self, timeout: float | None) -> tuple[dict, Any, int]:
        """The same bridge in the interpreter that has dolfinx, when this one does not.

        The specification is JSON and the answer comes back as ``.npz``: a ``ProblemSpec`` carries callables and is not
        picklable, while the bridge's own specification is a kind, a rectangle, a parameter dict and conditions that
        are a type, a side and a value. Nothing about the solve differs -- see :mod:`.fenics.remote`.
        """
        from .fenics.remote import run

        answer = run(self._spec, self._mesh_size, timeout=float(timeout or 900.0))
        if answer["error"]:
            raise BackendMissing(f"the FEniCS bridge returned no fields: {answer['error']}")
        return answer["fields"], answer["coords"], answer["dofs"]

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        return classify_run(backend=self.name, log=handle.read_log(), returncode=returncode,
                            converged=self.converged_markers, divergence=self.divergence_markers,
                            elapsed_s=handle.elapsed_s, version=self._known_version())

    def _results(self) -> SolverResults:
        import numpy as np

        fields = {k: np.asarray(v, dtype=float) for k, v in self._fields.items() if not k.startswith("_")}
        if self._scalar and "u" in fields:                    # the bridge names the scalar solution "u": a
            fields = {"T": fields.pop("u"), **fields}         # temperature reads as T in the neutral schema
        primary = fields.get("T", fields.get("u", np.empty(0)))
        scalars: dict[str, float | int] = {"dofs": int(np.asarray(primary).size)}
        for name in ("uy", "uz"):
            if name in fields:
                scalars["max_deflection"] = float(np.abs(fields[name]).max())
                break
        coords: dict[str, Any] = {}
        xy = np.asarray(self._coords)
        if xy.ndim == 2 and xy.size and xy.shape[0] == len(np.asarray(primary)):
            coords = {n: xy[:, i] for i, n in enumerate(("x", "y", "z")[: xy.shape[1]])}
        units = {"T": "K"} if self._scalar else {"u": "m", "max_deflection": "m"}
        return SolverResults(backend=self.name, version=self.version(), fields=fields, scalars=scalars,
                             coords=coords, units=units,
                             provenance={"physics_domain": "thermal" if self._scalar else "structural",
                                         "pde": self._spec.kind, "physics": self.case.physics
                                         if self.case else None, "status": "converged"})


# ---------------------------------------------------------------------------------------------- a commercial CAE platform
class AnsysFluentBackend(ExternalSolver):
    """ANSYS Fluent in batch mode: a journal from the neutral case, ``fluent <precision> -g -i run.jou``.

    The licence is part of :meth:`check_environment` and not of the run: ANSYS is licence-gated, and a machine without
    ``ANSYSLMD_LICENSE_FILE`` (or ``LM_LICENSE_FILE``) is a machine that will fail at start, so the report says so
    before anything is launched. The version comes from the launcher's own banner, which only prints when a licensed
    session starts -- that requirement is reported as unverified, never as a pass.
    """

    name = "ansys-fluent"
    kind = "ansys-fluent"
    converged_markers = (r"^Calculation complete\.$", r"^Done\.$")
    divergence_markers = (r"Divergence detected in AMG solver", r"Floating point exception",
                          r"Divergence detected")

    def __init__(self, workdir: str | Path | None = None, *, executable: str = "fluent", precision: str = "3ddp",
                 n_procs: int = 1, extra_args: Sequence[str] = (), log_name: str = "fluent.log",
                 environ: dict[str, str] | None = None):
        super().__init__(workdir, log_name=log_name)
        self.executable = executable
        self.precision = precision
        self.n_procs = n_procs
        self.extra_args = tuple(extra_args)
        self.environ = environ

    def _requirements(self) -> Sequence[Requirement]:
        environ = self.environ if self.environ is not None else dict(os.environ)

        def executable() -> tuple[bool, str, str]:
            from .ansys.runner import _find_fluent_executable

            try:
                return True, str(_find_fluent_executable(self.executable)), ""
            except FileNotFoundError as exc:
                return False, str(exc), "install ANSYS Fluent, or pass executable='/path/to/fluent'"

        def licence() -> tuple[bool, str, str]:
            for var in ("ANSYSLMD_LICENSE_FILE", "LM_LICENSE_FILE"):
                if environ.get(var):
                    return True, f"{var}={environ[var]}", ""
            return (False, "no ANSYSLMD_LICENSE_FILE or LM_LICENSE_FILE in the environment",
                    "export ANSYSLMD_LICENSE_FILE=1055@your-licence-server, or install the licence file")

        return (self._probe(EXECUTABLE, "fluent", executable),
                Requirement(VERSION, "Fluent version", True, "read from the launcher's banner when it runs",
                            verified=False),
                self._probe(LICENCE, "ANSYS licence", licence))

    def prepare(self, case: SolverCase) -> Path:
        from .ansys.journal_builder import FluentCaseConfig, build_journal

        if case.physics not in (INCOMPRESSIBLE_FLOW, OPAQUE):
            raise CaseUnsupported(f"fluent runs a flow journal ({INCOMPRESSIBLE_FLOW}) or a case it cannot describe "
                                  f"({OPAQUE}), not {case.physics!r}")
        spec = case.parameters.get("fluent_case")
        if not spec:
            raise CaseUnsupported("fluent needs case.parameters['fluent_case']: the FluentCaseConfig fields "
                                  "(mesh/case file, models, iterations)")
        config = FluentCaseConfig(**spec)
        config.validate()
        self._journal = self.workdir / "run.jou"
        self._journal.write_text(build_journal(config))
        self._output = Path(config.output_case_file)
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        from .ansys.runner import _find_fluent_executable

        argv = [_find_fluent_executable(self.executable), self.precision, "-g", "-i", str(self._journal)]
        if self.n_procs > 1:
            argv.append(f"-t{self.n_procs}")
        argv += list(self.extra_args)
        process = self._spawn(argv)
        return RunHandle.new(self.name, self.workdir, argv=argv, log_path=self.log_path, process=process)

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        return classify_run(backend=self.name, log=handle.read_log(), returncode=returncode,
                            converged=self.converged_markers, divergence=self.divergence_markers,
                            artefacts={self._output.name: self._output.exists()}, elapsed_s=handle.elapsed_s,
                            version=self._known_version())

    def _results(self) -> SolverResults:
        import numpy as np

        from .cfd_formats.fluent_mesh_reader import fluent_mesh_to_upd

        sample = fluent_mesh_to_upd(str(self._output))
        fields = {k: np.asarray(v) for k, v in dict(sample.state).items() if not k.startswith("_")}
        return SolverResults(backend=self.name, version=self.version(), fields=fields,
                             coords={k: np.asarray(v) for k, v in (sample.domain.get("coords") or {}).items()},
                             provenance={"physics_domain": "cfd", "case_file": str(self._output),
                                         "status": "converged"})


# ---------------------------------------------------------------------------------------------- a numerical-computing environment
class MatlabBackend(ExternalSolver):
    """MATLAB in ``-batch`` mode: the neutral case is a script (or a function call with its arguments), the results are
    the ``.mat`` file it writes.

    The licence is checked by the launcher, not by us: a machine can have ``matlab`` on ``PATH`` and still fail
    checkout. That requirement is therefore reported unverified, and the launcher's refusal ("License checkout
    failed") lands in the run's log where the status carries it as evidence.
    """

    name = "matlab"
    kind = "matlab"
    converged_markers = ()                           # a script has no end marker: exit 0 and the .mat it wrote
    divergence_markers = (r"^the script raised\b", r"non-finite")

    def __init__(self, workdir: str | Path | None = None, *, matlab_executable: str = "matlab", timeout: float = 300.0,
                 log_name: str = "matlab.log"):
        super().__init__(workdir, log_name=log_name)
        self.matlab_executable = matlab_executable
        self.timeout = timeout

    def _requirements(self) -> Sequence[Requirement]:
        def executable() -> tuple[bool, str, str]:
            path = shutil.which(self.matlab_executable)
            if path:
                return True, path, ""
            return (False, f"{self.matlab_executable} not on PATH",
                    "install MATLAB and put its bin directory on PATH, or pass matlab_executable='/path/to/matlab'")

        return (self._probe(EXECUTABLE, self.matlab_executable, executable),
                Requirement(VERSION, "MATLAB version", True, "printed by the launcher under -batch", verified=False),
                Requirement(LICENCE, "MATLAB licence", True,
                            "checked by the launcher at start (a checkout failure appears in the run's log)",
                            verified=False))

    def prepare(self, case: SolverCase) -> Path:
        if not case.source:
            raise CaseUnsupported("matlab needs case.source: the .m script to run")
        script = Path(case.source)
        if not script.is_file():
            raise CaseUnsupported(f"the MATLAB script {script} does not exist")
        shutil.copy(script, self.workdir / script.name)
        self._script = self.workdir / script.name
        self._mat = self.workdir / (case.parameters.get("result_file") or f"{script.stem}.mat")
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        batch = f"addpath('{self._script.parent}'); {self._script.stem}"
        argv = [self.matlab_executable, "-nodesktop", "-nosplash", "-batch", batch]
        process = self._spawn(argv)
        return RunHandle.new(self.name, self.workdir, argv=argv, log_path=self.log_path, process=process)

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        return classify_run(backend=self.name, log=handle.read_log(), returncode=returncode,
                            converged=self.converged_markers, divergence=self.divergence_markers,
                            artefacts={self._mat.name: self._mat.is_file()}, elapsed_s=handle.elapsed_s,
                            version=self._known_version())

    def _results(self) -> SolverResults:
        import numpy as np

        from .matlab.mat_io import load_mat

        data = load_mat(self._mat)
        fields, scalars = {}, {}
        for name, value in (data or {}).items():
            arr = np.asarray(value, dtype=float) if not isinstance(value, dict) else None
            if arr is None:
                continue
            if arr.ndim >= 1 and arr.size > 1:
                fields[name] = arr
            else:
                scalars[name] = float(arr.ravel()[0]) if arr.size else 0.0
        return SolverResults(backend=self.name, version=self.version(), fields=fields, scalars=scalars,
                             provenance={"physics_domain": "script", "script": str(self._script),
                                         "result_file": str(self._mat), "status": "converged"})


# ---------------------------------------------------------------------------------------------- compressible flow
class SU2Backend(ExternalSolver):
    """Inviscid compressible flow (Euler, Roe) through the SU2 suite, judged against thin-airfoil theory.

    What it takes: a :meth:`~.contract.SolverCase.compressible_airfoil` — the free-stream Mach, the angle of attack and
    a ``.su2`` mesh in ``case.source``. The ``.cfg`` is written here from those values (the SU2 case *is* that file),
    ``SU2_CFD`` runs it, and the lift and drag come back from ``history.csv``.

    The check that makes the number an answer rather than an output: a thin symmetric profile at small angle has
    ``Cl = 2*pi*alfa / sqrt(1 - M^2)``. Measured on the NACA 0012 inviscid TestCases mesh (5.233 points) at M 0,5 and
    alfa 2 graus: **CL = 0.27235** against **0.2533**, 7,5 % — the theory is a lower bound (it ignores thickness) and
    the band is declared, not tuned. ``CD = 0.0014``, which is numerical entropy production: an Euler solution has no
    drag in 2-D, so any lift-and-drag pair whose ``CD`` is not near zero is reporting the solver's own dissipation.

    Out of range: ``thin_airfoil_cl`` says when the closed form stops describing the flow (M above 0,7 or a large
    angle). A backend that produced a 40 % error there and called it a solver error would be lying about both.
    """

    name = "su2"
    kind = "su2"
    #: SU2 escreve esta linha ao terminar bem, e ``Error Exit`` quando o caso não fecha.
    converged_markers = (r"Exit Success \(SU2_CFD\)",)
    divergence_markers = (r"Error Exit", r"\bsolution diverged\b", r"\bNaN\b")

    def __init__(self, workdir: str | Path | None = None, *, binary: str | Path | None = None,
                 log_name: str = "solver.log"):
        super().__init__(workdir, log_name=log_name)
        self._binary = Path(binary) if binary is not None else None

    @property
    def binary(self) -> Path | None:
        from . import su2

        return self._binary or su2.find_binary()

    @property
    def config(self) -> Path:
        return self.workdir / "case.cfg"

    @property
    def history(self) -> Path:
        return self.workdir / "history.csv"

    def _requirements(self) -> Sequence[Requirement]:
        from . import su2

        fix = ('descompacte o release oficial em ~/su2 (SU2_v8.6.0_macos64.zip) ou exporte SU2_RUN para o bin do '
               'SU2; não há pacote conda para macOS')

        def found() -> tuple[bool, str, str]:
            binary = self.binary
            if binary is None:
                return False, "SU2_CFD não está no SU2_RUN, no PATH nem em ~/su2/bin", fix
            return True, str(binary), ""

        executable = self._probe(EXECUTABLE, "SU2_CFD", found, fix=fix)
        version = Requirement(VERSION, "SU2 version", True, "não sondada: o binário não respondeu a -h")
        if executable.ok:
            detail = su2.version_of(executable.detail)
            if detail:
                version = Requirement(VERSION, "SU2 version", True, detail)
            else:
                version = Requirement(VERSION, "SU2 version", False,
                                     "o binário não anunciou a versão em -h, e sem ela dois resultados do SU2 não "
                                     "são comparáveis", fix)
        return (executable, version, Requirement(LICENCE, "SU2 licence", True, "none: SU2 is LGPL-2.1"))

    def prepare(self, case: SolverCase) -> Path:
        if case.physics != COMPRESSIBLE_FLOW:
            raise CaseUnsupported(f"su2 runs the compressible (Euler) case, not {case.physics!r}")
        if not case.source:
            raise CaseUnsupported("su2 needs a .su2 mesh in case.source: the case is the flow, the grid is a file")
        import shutil as _shutil

        from . import su2

        origem = Path(case.source)
        if not origem.is_file():
            raise CaseUnsupported(f"o arquivo de malha {origem} não existe")
        destino_malha = self.workdir / origem.name
        if origem.resolve() != destino_malha.resolve():
            _shutil.copyfile(origem, destino_malha)
        mach = float(case.geometry.get("mach", 0.5))
        aoa = float(case.geometry.get("aoa_deg", 0.0))
        self.config.write_text(
            su2.write_config(mach=mach, aoa_deg=aoa, mesh_name=destino_malha.name,
                             iterations=int(case.parameters.get("iterations", 3000)),
                             markers=dict(case.parameters.get("markers") or {})), encoding="utf-8")
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        binary = self.binary
        if binary is None:
            raise SolverError("SU2_CFD não está instalado: veja check_environment() para o que falta e o remédio")
        argv = [str(binary), self.config.name]
        processo = self._spawn(argv)
        return RunHandle.new(self.name, self.workdir, argv=argv, log_path=self.log_path, process=processo)

    def _progress(self, log: str) -> dict[str, Any]:
        iters = re.findall(r"^\|\s+(\d+)\|", log, flags=re.MULTILINE)
        return {"iteration": int(iters[-1])} if iters else {}

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        log = handle.read_log()
        return classify_run(backend=self.name, log=log, returncode=returncode,
                            converged=self.converged_markers, divergence=self.divergence_markers,
                            artefacts={"history.csv": self.history.is_file()},
                            elapsed_s=handle.elapsed_s, progress=self._progress(log), version=self._known_version())

    def _results(self) -> SolverResults:
        from . import su2

        historia = su2.read_history(self.history)
        caso = self.case or SolverCase()
        mach = float(caso.geometry.get("mach", 0.5))
        aoa = float(caso.geometry.get("aoa_deg", 0.0))
        referencia = su2.thin_airfoil_cl(mach=mach, aoa_deg=aoa)
        escalares: dict[str, float | int] = {**historia, "mach": mach, "aoa_deg": aoa,
                                             "cl_referencia": referencia["cl"],
                                             "referencia_na_faixa": referencia["in_theory_range"]}
        if "CL" in historia and referencia["cl"]:
            escalares["erro_cl_pct"] = 100.0 * abs(historia["CL"] - referencia["cl"]) / abs(referencia["cl"])
        return SolverResults(backend=self.name, version=self._known_version(), scalars=escalares,
                             units={"CL": "-", "CD": "-", "cl_referencia": "-", "erro_cl_pct": "%"},
                             provenance={"physics_domain": "compressible flow", "cfg": str(self.config),
                                         "mesh": str(self.case.source) if self.case and self.case.source else "",
                                         "history": str(self.history), "status": "converged"})


# ---------------------------------------------------------------------------------------------- MBDyn (multibody)
class MBDynBackend(ExternalSolver):
    """Rigid-body dynamics through MBDyn, judged by the **exact** period of a pendulum.

    What it takes: a :meth:`~.contract.SolverCase.pendulum` -- length, mass, gravity and the release angle. The
    ``.mbd`` is written here (that file *is* the case), ``mbdyn`` integrates it, and the period comes back from the
    ``.mov`` trajectory by interpolating the first zero crossing of the node's ``x``.

    The number that makes it an answer: the exact period is ``T = 4 sqrt(L/g) K(sin(theta0/2))``, and the textbook
    ``2*pi*sqrt(L/g)`` is **0,048 % short** at five degrees. A backend checked against the textbook would be judged
    by an approximation coarser than itself. Measured on 01/12/2026 (L = 1 m, g = 9,80665 m/s2, 5 degrees, dt = 1 ms,
    4 s): **2,007371 s** measured against **2,007365 s** exact -- 0,0003 %.

    Where the binary lives: MBDyn has no package on macOS, on conda-forge or on Ubuntu, so a working one is usually
    outside this filesystem -- in a VM or a container. :data:`~.mbdyn.COMMAND_ENV` takes the **whole command line**
    (``PINNEAPPLE_MBDYN="limactl shell opm -- mbdyn"``) for exactly that, and the check reports which one it found.
    """

    name = "mbdyn"
    kind = "mbdyn"
    #: MBDyn escreve esta linha ao terminar a integração.
    converged_markers = (r"MBDyn terminated normally",)
    divergence_markers = (r"An error occurred during the execution", r"singular", r"failed to converge")

    @property
    def input_path(self) -> Path:
        return self.workdir / "caso.mbd"

    @property
    def mov_path(self) -> Path:
        return self.workdir / "caso.mov"

    def _requirements(self) -> Sequence[Requirement]:
        from . import mbdyn

        fix = ('construa do fonte (não há pacote para macOS, conda-forge ou Ubuntu 24.04; ver '
               'docs/guides/external_solver_contract.md) ou aponte o solver que já existe com '
               f'{mbdyn.COMMAND_ENV}="limactl shell <vm> -- mbdyn"')

        def found() -> tuple[bool, str, str]:
            argv = mbdyn.command()
            if not argv:
                return False, f"mbdyn não está no PATH e {mbdyn.COMMAND_ENV} não aponta para nenhum", fix
            return True, " ".join(argv), ""

        executable = self._probe(EXECUTABLE, "mbdyn", found, fix=fix)
        version = Requirement(VERSION, "MBDyn version", True, "não sondada: o binário não respondeu a -v")
        if executable.ok:
            detalhe = mbdyn.version_of(mbdyn.command())
            if detalhe:
                version = Requirement(VERSION, "MBDyn version", True, detalhe)
            else:
                version = Requirement(VERSION, "MBDyn version", False,
                                      "o binário não anunciou a versão em -v, e sem ela duas trajetórias não são "
                                      "comparáveis", fix)
        return (executable, version, Requirement(LICENCE, "MBDyn licence", True, "none: MBDyn is GPL-2.0+"))

    def prepare(self, case: SolverCase) -> Path:
        if case.physics != MULTIBODY:
            raise CaseUnsupported(f"mbdyn runs the multibody case, not {case.physics!r}")
        from . import mbdyn

        gravidade = next((float(load.get("value", 9.80665)) for load in case.loads
                          if load.get("type") == "gravity"), 9.80665)
        final = case.parameters.get("final_time")
        self.input_path.write_text(
            mbdyn.write_input(length=float(case.geometry.get("length", 1.0)),
                              mass=float(case.material.get("mass", 1.0)), gravity=gravidade,
                              angle_deg=float(case.geometry.get("angle_deg", 5.0)),
                              final_time=None if final is None else float(final),
                              time_step=float(case.parameters.get("time_step", 1e-3))), encoding="utf-8")
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        from . import mbdyn

        argv = mbdyn.command()
        if not argv:
            raise SolverError(f"mbdyn não está instalado: veja check_environment() para o que falta e o remédio "
                              f"(ou aponte {mbdyn.COMMAND_ENV})")
        processo = self._spawn([*argv, self.input_path.name])
        return RunHandle.new(self.name, self.workdir, argv=[*argv, self.input_path.name], log_path=self.log_path,
                             process=processo)

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        log = handle.read_log()
        return classify_run(backend=self.name, log=log, returncode=returncode,
                            converged=self.converged_markers, divergence=self.divergence_markers,
                            artefacts={"caso.mov": self.mov_path.is_file()},
                            elapsed_s=handle.elapsed_s, version=self._known_version())

    def _results(self) -> SolverResults:
        from . import mbdyn

        caso = self.case or SolverCase()
        comprimento = float(caso.geometry.get("length", 1.0))
        angulo = float(caso.geometry.get("angle_deg", 5.0))
        gravidade = next((float(load.get("value", 9.80665)) for load in caso.loads
                          if load.get("type") == "gravity"), 9.80665)
        passo = float(caso.parameters.get("time_step", 1e-3))
        medido = mbdyn.read_period(self.mov_path, passo)
        exato = mbdyn.exact_period(comprimento, gravidade, angulo)
        pequenas = mbdyn.small_angle_period(comprimento, gravidade)
        escalares: dict[str, float | int] = {
            "periodo_s": medido, "periodo_exato_s": exato, "periodo_pequenas_amplitudes_s": pequenas,
            "erro_periodo_pct": 100.0 * abs(medido - exato) / exato,
            "diferenca_das_formulas_pct": 100.0 * abs(exato - pequenas) / exato,
            "length": comprimento, "angle_deg": angulo, "time_step": passo,
        }
        return SolverResults(backend=self.name, version=self._known_version(), scalars=escalares,
                             units={"periodo_s": "s", "periodo_exato_s": "s", "erro_periodo_pct": "%"},
                             provenance={"physics_domain": "multibody", "input": str(self.input_path),
                                         "trajectory": str(self.mov_path), "status": "converged"})



#: How a neutral boundary side becomes a boundary name: the ones ``elmer.write_mesh`` numbers (:data:`elmer.SIDES`) and
#: the ones a MOOSE ``GeneratedMesh`` names. Both backends speak the same four names, so the map lives here once.
_SIDES = {"x-": "left", "x+": "right", "y-": "bottom", "y+": "top"}


class ElmerBackend(ExternalSolver):
    """Multiphysics FEM through Elmer: the ``.sif`` and the mesh written from the neutral case, the profile read back.

    What it takes: a :meth:`~.contract.SolverCase.conduction` (steady heat conduction, 2-D) or a
    :meth:`~.contract.SolverCase.plane_cantilever` (linear elasticity, 2-D). Both are written by
    ``external_solvers.elmer`` -- the ``.sif`` from the case values and the mesh in Elmer's own format, so no
    ``ElmerGrid`` and no meshing tool is in the path between the case and the solve.

    What is measured and what is not: **nothing here has been run**. The binary is not on this machine and there is no
    Docker daemon on it (measured 10/12/2026), so the backend ships with its environment verdict, its writer and its
    reader exercised by tests, and the Elmer keywords taken from the sources the module docstring names. The first
    machine that runs it judges the conduction case against ``conduction_profile`` -- the error comes out of
    ``results()`` as ``erro_max`` -- and the elasticity case against the beam, which is why the latter ships without a
    reference: the plane-stress/plane-strain choice moves it by ``1 - nu^2`` and has to be read off a run first.

    Where the binary lives: Elmer is not packaged for macOS and has no conda-forge binary; the route this project has
    seen work is the container image in :data:`~.elmer.IMAGE`, whose binaries sit in :data:`~.elmer.IMAGE_BIN`.
    ``PINNEAPPLE_ELMER`` takes the whole command line for exactly that (``{workdir}`` is replaced by the run directory
    when the case starts), so the container is reached through the contract and not around it.
    """

    name = "elmer"
    kind = "elmer"
    #: Elmer prints this line when the solvers have all finished (measured on 30/11/2026 in the project's container).
    converged_markers = (r"ALL DONE",)
    divergence_markers = (r"^ERROR::", r"Matrix is singular")

    def _requirements(self) -> Sequence[Requirement]:
        from . import elmer

        fix = (f"instale o Elmer (não há pacote para macOS nem binário no conda-forge) ou aponte "
               f"{elmer.COMMAND_ENV} para a linha de comando que o roda — a rota medida é o contentor: "
               f'docker run --rm -v "{elmer.WORKDIR_TOKEN}":/case -w /case {elmer.IMAGE} '
               f"{elmer.IMAGE_BIN}/{elmer.BINARY} {elmer.SIF}")

        def found() -> tuple[bool, str, str]:
            argv = elmer.command()
            if not argv:
                return (False, f"{elmer.BINARY} is not on PATH, under $ELMER_HOME or in {elmer.IMAGE_BIN}, and "
                               f"{elmer.COMMAND_ENV} points at nothing", fix)
            return True, " ".join(argv), ""

        executable = self._probe(EXECUTABLE, elmer.BINARY, found, fix=fix)
        version = Requirement(VERSION, "Elmer version", True,
                              "not read (the solver announces it in the banner of its own run, and no case has run "
                              "here)", verified=False)
        return (executable, version,
                Requirement(LICENCE, "Elmer licence", True, "none: Elmer is free software (GPL)"))

    def version(self) -> str | None:
        """The version: the banner of the run's own log once a case has run, and nothing invented before that."""
        from . import elmer

        known = self._known_version()
        if known:
            return known
        return elmer.version_from_log(self.handle.read_log()) if self.handle is not None else None

    def prepare(self, case: SolverCase) -> Path:
        from . import elmer

        if case.physics == HEAT_TRANSFER and case.dimension == 2:
            self._kind = "conduction"
            self._sif = elmer.write_heat_sif(**self._conduction(case))
        elif case.physics == LINEAR_ELASTICITY and case.dimension == 2:
            self._kind = "elasticity"
            self._sif = elmer.write_elasticity_sif(**self._elasticity(case))
        else:
            raise CaseUnsupported(f"elmer runs steady conduction or linear elasticity in 2-D, not {case.physics!r} in "
                                  f"{case.dimension}-D")
        self._mesh = elmer.write_mesh(bounds=self._bounds, nx=self._grid[0], ny=self._grid[1])
        mesh_dir = self.workdir / elmer.MESH_DIR
        mesh_dir.mkdir(parents=True, exist_ok=True)
        for name, text in self._mesh.items():
            (mesh_dir / name).write_text(text, encoding="utf-8")
        (self.workdir / elmer.SIF).write_text(self._sif, encoding="utf-8")
        self.case = case
        return self.workdir

    def _conduction(self, case: SolverCase) -> dict[str, Any]:
        """The ``write_heat_sif`` arguments of a conduction case: everything the ``.sif`` carries, from the case."""
        g, m = case.geometry, case.mesh
        length, height = float(g.get("L", 1.0)), float(g.get("H", 1.0))
        nx, ny = int(m.get("nx", 16)), int(m.get("ny", 16))
        conditions = []
        for bc in case.boundary_conditions:
            if bc.get("type") != "dirichlet":
                raise CaseUnsupported(f"elmer conduction takes prescribed temperatures ('dirichlet'), not "
                                      f"{bc.get('type')!r}")
            conditions.append((_SIDES[bc.get("side", "x-")], float(bc.get("value", 0.0))))
        if not conditions:
            raise CaseUnsupported("elmer conduction needs at least one prescribed temperature: with none the steady "
                                  "problem has no unique solution and the run would converge onto nothing")
        self._bounds = (0.0, 0.0, length, height)
        self._grid = (nx, ny)
        self._line = ((0.0, height / 2.0), (length, height / 2.0))
        return {"k": float(case.material.get("k", 1.0)), "source": float(case.parameters.get("source", 0.0)),
                "dirichlet": tuple(conditions), "line": self._line, "divisions": nx}

    def _elasticity(self, case: SolverCase) -> dict[str, Any]:
        """The ``write_elasticity_sif`` arguments: the uniform load becomes a body force over the depth, ``q / h``."""
        g, m = case.geometry, case.mesh
        length, depth = float(g.get("L", 1.0)), float(g.get("h", 0.1))
        nx, ny = int(m.get("nx", 40)), int(m.get("ny", 8))
        clamps = []
        for bc in case.boundary_conditions:
            if bc.get("type") != "clamp":
                raise CaseUnsupported(f"elmer elasticity takes a 'clamp' boundary condition, not {bc.get('type')!r}")
            clamps.append(_SIDES[bc.get("side", "x-")])
        if not clamps:
            raise CaseUnsupported("elmer elasticity needs a clamped side: a body under a load with nothing holding it "
                                  "is a rigid-body motion, not a solve")
        loads = [ld for ld in case.loads if ld.get("type") == "uniform_load"]
        if not loads:
            raise CaseUnsupported(f"elmer elasticity carries a 'uniform_load' as the body force, not "
                                  f"{[ld.get('type') for ld in case.loads] or 'no load'}")
        value = float(loads[0]["value"])
        direction = loads[0].get("direction", [0.0, -1.0])
        self._bounds = (0.0, 0.0, length, depth)
        self._grid = (nx, ny)
        self._line = ((0.0, depth / 2.0), (length, depth / 2.0))
        return {"E": float(case.material.get("E", 210e9)), "nu": float(case.material.get("nu", 0.3)),
                "clamp": tuple(clamps), "body_force": (float(direction[0]) * value / depth,
                                                       float(direction[1]) * value / depth),
                "line": self._line, "divisions": nx}

    def _start(self, timeout: float | None) -> RunHandle:
        from . import elmer

        argv = elmer.command(workdir=self.workdir)
        if not argv:
            raise SolverError(f"{elmer.BINARY} is not installed: see check_environment() for what is missing and the "
                              f"fix (or point {elmer.COMMAND_ENV} at the command line that runs it)")
        process = self._spawn([*argv, elmer.SIF])
        return RunHandle.new(self.name, self.workdir, argv=[*argv, elmer.SIF], log_path=self.log_path,
                             process=process)

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        from . import elmer

        log = handle.read_log()
        return classify_run(backend=self.name, log=log, returncode=returncode, converged=self.converged_markers,
                            divergence=self.divergence_markers,
                            artefacts={elmer.LINE_DUMP: (self.workdir / elmer.LINE_DUMP).is_file()},
                            elapsed_s=handle.elapsed_s, version=elmer.version_from_log(log))

    def _results(self) -> SolverResults:
        import numpy as np

        from . import elmer
        from .contract import conduction_profile

        case = self.case or SolverCase()
        dump = elmer.read_line_dump(self.workdir / elmer.LINE_DUMP,
                                    names=("T",) if self._kind == "conduction" else ("U_x", "U_y"),
                                    expect={"y": self._line[0][1], "z": 0.0})
        x, y = np.asarray(dump["x"]), np.asarray(dump["y"])
        coords = {"x": x, "y": y}
        if self._kind == "conduction":
            temperature = np.asarray(dump["T"])
            exact = np.asarray(conduction_profile(case, x), dtype=float)
            error = float(np.abs(temperature - exact).max())
            spread = float(exact.max() - exact.min())
            scalars: dict[str, float | int] = {"T_min": float(temperature.min()), "T_max": float(temperature.max()),
                                               "erro_max": error, "points": int(temperature.size)}
            if spread:
                scalars["erro_pct"] = 100.0 * error / spread
            return SolverResults(backend=self.name, version=self.version(), fields={"T": temperature}, scalars=scalars,
                                 coords=coords, units={"T": "K", "erro_max": "K", "erro_pct": "%"},
                                 provenance={"physics_domain": "thermal", "pde": "steady conduction",
                                             "reference": "conduction_profile", "sif": str(self.workdir / elmer.SIF),
                                             "assumption": "2-D Cartesian, steady", "status": "converged"})
        ux, uy = np.asarray(dump["U_x"]), np.asarray(dump["U_y"])
        magnitude = np.hypot(ux, uy)
        return SolverResults(backend=self.name, version=self.version(),
                             fields={"U_x": ux, "U_y": uy, "U": magnitude},
                             scalars={"max_deflection": float(magnitude.max()), "points": int(magnitude.size)},
                             coords=coords, units={"U_x": "m", "U_y": "m", "U": "m", "max_deflection": "m"},
                             provenance={"physics_domain": "structural", "pde": "linear elasticity",
                                         "sif": str(self.workdir / elmer.SIF),
                                         "assumption": "2-D Cartesian; the plane stress/strain the solver took is not "
                                                       "measured here, so no reference is quoted",
                                         "status": "converged"})


class MooseBackend(ExternalSolver):
    """Steady heat conduction through a MOOSE app: the ``.i`` written from the neutral case, the postprocessors read
    back from the CSV the case declares.

    What it takes: a :meth:`~.contract.SolverCase.conduction` (2-D). ``external_solvers.moose`` writes the block-syntax
    input from the case values with framework objects only (``Diffusion`` with ``coef`` = k, ``BodyForce`` for the
    source, ``DirichletBC``, ``NodalExtremeValue``), so a build without the ``heat_conduction`` module can run it.

    What is measured and what is not: **nothing here has been run.** There is no ``moose-opt`` on this machine and
    MOOSE is not distributed as a binary -- it is built from source with libMesh and PETSc. What a run would answer is
    narrow by construction: the CSV carries postprocessors, not fields, so ``results()`` reports the extremes and the
    closed-form extremes beside them (``erro_T_max`` / ``erro_T_min``) and no field. Reading the field would mean reading
    Exodus, which this module does not do and does not pretend to.

    No end marker is declared: MOOSE has none that was measured here, so a run is judged by the rule the MATLAB backend
    uses -- exit 0 **and** the CSV the case declares, written. A marker invented from memory would turn a clean run into
    a ``failed`` the first time the real wording differed.
    """

    name = "moose"
    kind = "moose"
    converged_markers = ()
    divergence_markers = (r"DIVERGED", r"Solve Did NOT Converge", r"Nonlinear solve failed",
                          r"Floating point exception")

    def _requirements(self) -> Sequence[Requirement]:
        from . import moose

        fix = (f"compile um app MOOSE (o próprio MOOSE não é um binário: é o framework com o libMesh e o PETSc "
               f"juntos) ou aponte {moose.COMMAND_ENV} para o '<app>-opt' que já existe")

        def found() -> tuple[bool, str, str]:
            argv = moose.command()
            if not argv:
                return (False, f"{moose.BINARY} is not on PATH, and {moose.COMMAND_ENV} points at nothing", fix)
            return True, " ".join(argv), ""

        executable = self._probe(EXECUTABLE, moose.BINARY, found, fix=fix)
        version = Requirement(VERSION, "MOOSE version", True,
                              "not read (the app prints it in its own log, and no case has run here)", verified=False)
        return (executable, version,
                Requirement(LICENCE, "MOOSE licence", True, "none: MOOSE is free software (LGPL-2.1)"))

    def version(self) -> str | None:
        """The version the app's own log announces, once there is a log; nothing before that."""
        from . import moose

        known = self._known_version()
        if known:
            return known
        return moose.version_from_log(self.handle.read_log()) if self.handle is not None else None

    def prepare(self, case: SolverCase) -> Path:
        from . import moose

        self._require_case_supported(case, physics=(HEAT_TRANSFER,), dimension=2)
        g, m = case.geometry, case.mesh
        length, height = float(g.get("L", 1.0)), float(g.get("H", 1.0))
        conditions = []
        for bc in case.boundary_conditions:
            if bc.get("type") != "dirichlet":
                raise CaseUnsupported(f"moose takes prescribed temperatures ('dirichlet') on this case, not "
                                      f"{bc.get('type')!r}")
            conditions.append((_SIDES[bc.get("side", "x-")], float(bc.get("value", 0.0))))
        if not conditions:
            raise CaseUnsupported("moose needs at least one prescribed temperature: a steady conduction problem with "
                                  "none has no unique solution")
        (self.workdir / moose.INPUT).write_text(
            moose.write_input(k=float(case.material.get("k", 1.0)),
                              source=float(case.parameters.get("source", 0.0)),
                              bounds=(0.0, 0.0, length, height), nx=int(m.get("nx", 16)), ny=int(m.get("ny", 16)),
                              dirichlet=tuple(conditions), file_base=Path(moose.CSV).stem), encoding="utf-8")
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        from . import moose

        argv = moose.command(workdir=self.workdir)
        if not argv:
            raise SolverError(f"{moose.BINARY} is not installed: see check_environment() for what is missing and the "
                              f"fix (or point {moose.COMMAND_ENV} at the app)")
        process = self._spawn([*argv, "-i", moose.INPUT])
        return RunHandle.new(self.name, self.workdir, argv=[*argv, "-i", moose.INPUT], log_path=self.log_path,
                             process=process)

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        from . import moose

        log = handle.read_log()
        return classify_run(backend=self.name, log=log, returncode=returncode, converged=self.converged_markers,
                            divergence=self.divergence_markers,
                            artefacts={moose.CSV: (self.workdir / moose.CSV).is_file()},
                            elapsed_s=handle.elapsed_s, version=moose.version_from_log(log))

    def _results(self) -> SolverResults:
        from . import moose

        case = self.case or SolverCase()
        table = moose.read_csv(self.workdir / moose.CSV, required=("time", "T_max", "T_min"))
        last = {name: values[-1] for name, values in table.items() if values}
        length = float(case.geometry.get("L", 1.0))
        left = float(next((bc.get("value", 0.0) for bc in case.boundary_conditions if bc.get("side") == "x-"), 0.0))
        right = float(next((bc.get("value", 1.0) for bc in case.boundary_conditions if bc.get("side") == "x+"), 1.0))
        expected = moose.conduction_extremes(L=length, k=float(case.material.get("k", 1.0)),
                                             source=float(case.parameters.get("source", 0.0)),
                                             left=left, right=right)
        scalars: dict[str, float | int] = {**last, "T_min_exato": expected[0], "T_max_exato": expected[1],
                                           "erro_T_min": last["T_min"] - expected[0],
                                           "erro_T_max": last["T_max"] - expected[1],
                                           "steps": len(table.get("time", ()))}
        return SolverResults(backend=self.name, version=self.version(), scalars=scalars,
                             units={"T_min": "K", "T_max": "K", "T_min_exato": "K", "T_max_exato": "K",
                                    "erro_T_min": "K", "erro_T_max": "K"},
                             provenance={"physics_domain": "thermal", "pde": "steady conduction",
                                         "reference": "moose.conduction_extremes", "input": str(self.workdir /
                                                                                              moose.INPUT),
                                         "csv": str(self.workdir / moose.CSV), "status": "converged"})


class AnugaBackend(ExternalSolver):
    """Floods through ANUGA: rain and tide over a terrain, solved with the shallow-water equations.

    The case is a ``SHALLOW_WATER`` :class:`~.contract.SolverCase`; what it may carry is in the docstring of
    ``external_solvers.anuga_flood``, which writes it, runs it and reads it. The run is a Python process of its own, so
    it can be cancelled and a crash of ANUGA stays there.

    ``results()`` reports ``volume_error``, the water that appeared or vanished: a depth map can look right and be
    wrong, and this number is the first thing to read. ``max_depth`` covers the outputs and the changes of the rain, so
    it can exceed the maximum of ``depth_history``, which has the outputs only."""

    name = "anuga"
    kind = "anuga"
    MINIMUM = (4, 2)                                    # the same as the ``anuga`` extra in pyproject.toml
    converged_markers = (r"^ANUGA CASE FINISHED",)

    def _requirements(self) -> Sequence[Requirement]:
        from importlib.metadata import version

        fix = 'pip install "pinneapple[anuga]"'

        def importable() -> tuple[bool, str, str]:
            # imported the way a run does, in a process of its own: installed is not the same as working
            found = version("anuga")
            done = subprocess.run([sys.executable, "-c", "import anuga"], cwd=self.workdir, capture_output=True,
                                  text=True, errors="replace", timeout=120)
            if done.returncode:
                said = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
                return False, f"ANUGA {found} is installed but does not import: {said}", ""
            return True, found, ""

        def recent() -> tuple[bool, str, str]:
            found = version("anuga")
            if (_version_tuple(found) or (0, 0)) < self.MINIMUM:
                return False, f"{found} is older than {'.'.join(map(str, self.MINIMUM))}", ""
            return True, found, ""

        return (self._probe(MODULE, "anuga", importable, fix=fix),
                self._probe(VERSION, "ANUGA version", recent, fix=fix),
                Requirement(LICENCE, "ANUGA licence", True, "none: ANUGA is free software (Apache 2.0)"))

    def prepare(self, case: SolverCase) -> Path:
        from . import anuga_flood

        self._require_case_supported(case, physics=(SHALLOW_WATER,), dimension=2)
        if self.handle is not None and self.handle.running:
            raise SolverError("anuga: a run is using this directory; wait() for it or cancel() it before prepare()")
        try:
            self._script = anuga_flood.write_case(case, self.workdir)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CaseUnsupported(f"anuga cannot take this case ({type(exc).__name__}: {exc})") from exc
        # an old answer must not pass for a new one: neither its status nor its file
        self.handle = None
        self._close_log()
        (self.workdir / anuga_flood.RESULT).unlink(missing_ok=True)
        self.case = case
        return self.workdir

    def _start(self, timeout: float | None) -> RunHandle:
        argv = [sys.executable, str(self._script.resolve())]            # the process starts in workdir, not here
        return RunHandle.new(self.name, self.workdir, argv=argv, log_path=self.log_path, process=self._spawn(argv))

    def _progress(self, log: str) -> dict[str, Any]:
        times = re.findall(r"^Time = (\S+)", log, re.MULTILINE)
        return {"time": float(times[-1])} if times else {}

    def _classify(self, handle: RunHandle, returncode: int | None) -> SolverStatus:
        from . import anuga_flood

        log = handle.read_log()
        return classify_run(backend=self.name, log=log, returncode=returncode, converged=self.converged_markers,
                            artefacts={anuga_flood.RESULT: (self.workdir / anuga_flood.RESULT).is_file()},
                            elapsed_s=handle.elapsed_s, progress=self._progress(log), version=self._known_version())

    def _results(self) -> SolverResults:
        from . import anuga_flood

        r = anuga_flood.read_result(self.workdir)
        return SolverResults(
            backend=self.name, version=r["anuga_version"],
            # the first axis is the points; ``depth_history`` has one column per output time
            fields={"depth": r["depth"][-1], "max_depth": r["max_depth"], "elevation": r["elevation"],
                    "depth_history": r["depth"].T},
            scalars={"last_time": float(r["time"][-1]), "max_depth": float(r["max_depth"].max()),
                     "final_discharge": r["final_discharge"], "initial_volume": r["initial_volume"],
                     "final_volume": float(r["volume"][-1]), "rain_volume": r["rain_volume"],
                     "boundary_volume": r["boundary_volume"], "volume_error": r["volume_error"]},
            coords={"x": r["x"], "y": r["y"], "time": r["time"]},
            units={"depth": "m", "max_depth": "m", "elevation": "m", "depth_history": "m", "last_time": "s",
                   "final_discharge": "m2/s", **dict.fromkeys(("initial_volume", "final_volume", "rain_volume",
                                                               "boundary_volume", "volume_error"), "m3")},
            provenance={"physics_domain": "hydrology", "pde": "shallow water", "deck": str(self.workdir / anuga_flood.DECK),
                        "assumption": "depth-averaged flow; no infiltration and no drainage network",
                        "status": "converged"})


def _is_number(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------------------------- registry
from .formamech import FormaMechBackend  # noqa: E402
from .remmers import DawnBackend, PyFEMBackend  # noqa: E402
from .lsdyna import LSDynaBackend  # noqa: E402

BACKEND_CLASSES: tuple[type[ExternalSolver], ...] = (OpenFOAMBackend, CalculiXBackend, FEniCSxBackend,
                                                     AnsysFluentBackend, MatlabBackend, SolidFEMBackend,
                                                     SU2Backend, MBDynBackend, ElmerBackend, MooseBackend, AnugaBackend,
                                                     LSDynaBackend, DawnBackend, PyFEMBackend, FormaMechBackend)

for _cls in BACKEND_CLASSES:
    register_solver(_cls, key=_cls.kind)

#: registry key -> backend class, for a caller that wants the class rather than a ready instance.
BACKENDS: dict[str, type[ExternalSolver]] = {cls.kind: cls for cls in BACKEND_CLASSES}
