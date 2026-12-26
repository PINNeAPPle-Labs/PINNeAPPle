"""Solver-neutral execution contract for native OpenFOAM, CalculiX, FEniCSx and OPM Flow cases (#1673).

One :class:`SimulationSpec` in, one :class:`SimulationResult` out, whichever solver runs the case. The contract is
additive: a *native case* keeps the physics its own solver understands, and no adapter claims to translate an
arbitrary PDE or mesh from one solver to another. What the adapters do promise is the shape of the exchange and the
honesty of the answer:

* **the backend declares what it can do** -- :class:`Capabilities` says which physics, dimensions, material laws,
  parallel models and execution modes a backend really holds, and the answer for the native-case adapters is
  narrow on purpose (``physics="native"``, no translation, no field conversion). A spec that asks for something
  outside that matrix is refused with the reason, before anything is executed;
* **the lifecycle is the same for every backend** -- ``validate -> prepare -> execute -> collect -> normalize ->
  cleanup``, with ``cleanup`` in a ``finally`` so a failed run still leaves the workspace tidy. ``prepare`` builds
  the command and says what it will run; ``execute`` runs it and keeps the log; ``collect`` finds the artifacts;
  ``normalize`` turns them into the result with their checksums;
* **a missing binary is not a success** -- there is no empty tensor, no empty artifact map and no fake convergence:
  the run fails explicitly (:class:`SolverUnavailable` for a binary that is not there, :class:`SimulationError` for
  a solver that came back non-zero, :class:`UnsupportedSimulation` for a request the backend does not hold);
* **the metadata survives the round trip** -- the absolute spatial origin, the sampling location (node, cell, face,
  quadrature), the units, the phase mask or the averaging window are declared on the spec and carried into the
  result's provenance, so two runs of two solvers compare only when they sampled the same place. The comparison
  itself is :mod:`pinneapple_simulation.external_solvers.field_contract` and
  :mod:`pinneapple_analysis.spatial_sampling`; this module keeps the declaration intact on the way through.

    from pinneapple_simulation.external_solvers.generic_contract import SimulationSpec, simulate

    spec = SimulationSpec("calculix", workspace=Path("runs/beam"), case="beam",
                          requested_fields=(FieldRequest("stress", location="node", units="Pa"),))
    result = simulate(spec)          # SimulationResult(status=Status.COMPLETED, ...)
    result.provenance["checksums"]   # sha256 of every artifact the solver left behind

The spec is versioned (:data:`SCHEMA`): ``to_dict()`` and ``from_dict()`` are the wire form a job queue or the
Studio stores, and ``digest()`` is what two sides compare to prove they asked for the same run.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

#: version of the exchange format; a change of meaning bumps it, an added defaulted field does not
SCHEMA = "pinneapple.simulation/1"

#: the locations a solver can leave a field at; a comparison between two of them is not a comparison
LOCATIONS = ("node", "cell", "face", "quadrature")

#: how a backend runs work in parallel, from the narrowest to the widest
PARALLEL = ("none", "threads", "mpi")


class SimulationError(RuntimeError):
    """A solver failed or its required output was not produced."""


class UnsupportedSimulation(SimulationError):
    """The request is outside what the backend declares it can do (a capability, not a crash)."""


class SolverUnavailable(SimulationError):
    """The executable is not on this machine: the case did not run, and that is not a success."""


class Status(str, Enum):
    """How much of the run happened. ``completed`` means the solver ran and left the artifacts it promised."""

    COMPLETED = "completed"
    PARTIAL = "partial"            # it ran and produced less than the spec requested; ``claims`` says what is missing
    NOT_RUN = "not_run"            # nothing was executed (a capability it does not hold, a binary that is absent)
    FAILED = "failed"              # it was executed and came back with an error

    def __str__(self) -> str:
        return self.value


# ----------------------------------------------------------------------------------------------- the request
@dataclass(frozen=True)
class GeometrySpec:
    """Where the geometry comes from: a CAD file, a mesh, or a case directory that already holds both."""

    kind: str = "external"                   # cad | mesh | external
    path: str = ""
    units: str = "m"
    dimension: int = 3

    def __post_init__(self) -> None:
        if self.kind not in ("cad", "mesh", "external"):
            raise ValueError(f"unknown geometry kind {self.kind!r}; use cad, mesh or external")
        if self.dimension not in (1, 2, 3):
            raise ValueError("a geometry is 1-, 2- or 3-D")


@dataclass(frozen=True)
class MeshSpec:
    """The discretisation the case holds: its dimensionality, its form, and the named regions a BC refers to."""

    dimension: int = 3
    kind: str = "solver-native"              # solver-native | structured | unstructured
    path: str = ""
    regions: Mapping[str, str] = field(default_factory=dict)   # region name -> patch | face | cell | node | set
    tags: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dimension not in (1, 2, 3):
            raise ValueError("a mesh is 1-, 2- or 3-D")


@dataclass(frozen=True)
class Material:
    """One material, its constitutive law, and the unit each property is given in."""

    name: str
    law: str = ""                             # the constitutive law, in the backend's own vocabulary
    properties: Mapping[str, float] = field(default_factory=dict)
    units: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RegionCondition:
    """An initial or boundary condition on a named region: which field, at which region, with which unit."""

    region: str
    field: str
    value: Any = None
    kind: str = ""                            # wall | inlet | outlet | symmetry | dirichlet | neumann | initial
    units: str = ""

    def __post_init__(self) -> None:
        if not self.region or not self.field:
            raise ValueError("a condition names the region it applies to and the field it sets")


@dataclass(frozen=True)
class FieldRequest:
    """A field the caller wants back, with the location it must be sampled at and the unit it must be in."""

    name: str
    component: str = ""
    location: str = "cell"
    units: str = ""

    def __post_init__(self) -> None:
        if self.location not in LOCATIONS:
            raise ValueError(f"unknown sampling location {self.location!r}; use one of {LOCATIONS}")


@dataclass(frozen=True)
class TimeSpec:
    """Steady or transient, and the window. ``averaging_window`` is the one that changes what a number means."""

    mode: str = "steady"
    start: float = 0.0
    end: float | None = None
    step: float | None = None
    units: str = "s"
    averaging_window: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("steady", "transient"):
            raise ValueError("time is steady or transient")
        if self.mode == "transient" and self.end is None:
            raise ValueError("a transient run declares its end time")
        if self.averaging_window is not None:
            if len(self.averaging_window) != 2:
                raise ValueError("an averaging window is (start, end)")
            object.__setattr__(self, "averaging_window", tuple(self.averaging_window))


@dataclass(frozen=True)
class Resources:
    """What the run may spend. ``n_procs`` above one is MPI (or the backend's equivalent) and a capability."""

    n_procs: int = 1
    threads: int = 1
    memory_gb: float | None = None
    timeout_s: float = 3600.0

    def __post_init__(self) -> None:
        if self.n_procs < 1 or self.threads < 1:
            raise ValueError("n_procs and threads are at least 1")
        if self.timeout_s <= 0:
            raise ValueError("the timeout is positive")


@dataclass(frozen=True)
class SimulationSpec:
    """One request: the case, what the caller declares about it, and what it wants back.

    ``backend``, ``workspace``, ``case``, ``options``, ``physics`` and ``reference_frame`` are the original six
    fields and keep their meaning; everything else is the declaration the contract adds. ``options`` stays the
    explicit, namespaced place for a solver's own switches -- the contract never guesses at them.
    """

    backend: str
    workspace: Path
    case: str = ""
    options: Mapping[str, Any] = field(default_factory=dict)
    physics: str = "native"
    reference_frame: str = "global"
    schema: str = SCHEMA
    geometry: GeometrySpec = field(default_factory=GeometrySpec)
    mesh: MeshSpec = field(default_factory=MeshSpec)
    materials: Sequence[Material] = ()
    initial_conditions: Sequence[RegionCondition] = ()
    boundary_conditions: Sequence[RegionCondition] = ()
    interfaces: Sequence[Mapping[str, Any]] = ()
    time: TimeSpec = field(default_factory=TimeSpec)
    requested_fields: Sequence[FieldRequest] = ()
    resources: Resources = field(default_factory=Resources)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backend:
            raise ValueError("a spec names its backend")
        object.__setattr__(self, "workspace", Path(self.workspace))
        if self.reference_frame not in ("global", "local"):
            raise ValueError("reference_frame is global or local")
        declared = {c.region for c in (*self.boundary_conditions, *self.initial_conditions)}
        unknown = sorted(declared - set(self.mesh.regions)) if self.mesh.regions else []
        if unknown:
            # a condition on a region the mesh does not carry is applied to nothing, which reads as a boundary
            # condition that had no effect rather than as a mistake
            raise ValueError(f"conditions name regions the mesh does not declare: {sorted(unknown)}")

    # -- the wire form ---------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form: the whole request, including the parts a backend will ignore.

        Tuples become lists here, so ``from_dict(to_dict(spec))`` compares equal to ``spec`` -- a wire form that
        does not survive its own round trip is not a wire form.
        """
        out = asdict(self)
        out["workspace"] = str(self.workspace)
        return json.loads(json.dumps(out, default=str))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SimulationSpec:
        d = dict(data)
        d["schema"] = d.get("schema", SCHEMA)
        if d["schema"] != SCHEMA:
            raise ValueError(f"spec schema {d['schema']!r} is not {SCHEMA!r}")
        d["workspace"] = Path(d["workspace"])
        d["geometry"] = GeometrySpec(**d.get("geometry") or {})
        d["mesh"] = MeshSpec(**d.get("mesh") or {})
        d["materials"] = tuple(Material(**m) for m in d.get("materials") or ())
        d["initial_conditions"] = tuple(RegionCondition(**c) for c in d.get("initial_conditions") or ())
        d["boundary_conditions"] = tuple(RegionCondition(**c) for c in d.get("boundary_conditions") or ())
        d["interfaces"] = tuple(dict(i) for i in d.get("interfaces") or ())
        d["time"] = TimeSpec(**d.get("time") or {})
        d["requested_fields"] = tuple(FieldRequest(**f) for f in d.get("requested_fields") or ())
        d["resources"] = Resources(**d.get("resources") or {})
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    def digest(self) -> str:
        """A hash of the request: two sides that compute the same digest asked for the same run."""
        body = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(body.encode()).hexdigest()

    # -- what it asks of a backend ---------------------------------------------------------------------------------
    def asks(self) -> dict[str, Any]:
        """The capabilities this request needs, in the terms :meth:`Capabilities.refuses` answers."""
        return {
            "physics": self.physics,
            "dimension": self.mesh.dimension,
            "transient": self.time.mode == "transient",
            "multiphase": any("phase" in (m.law or "").lower() for m in self.materials),
            "contact": bool(self.interfaces),
            "material_laws": frozenset(m.law for m in self.materials if m.law),
            "n_procs": self.resources.n_procs,
            "requested_fields": tuple(self.requested_fields),
        }


# ----------------------------------------------------------------------------------------------- what a backend holds
@dataclass(frozen=True)
class Capabilities:
    """What a backend really does, stated before anything runs.

    The native-case adapters are deliberately narrow: ``physics="native"`` means "the case's own solver and
    its own physics", not "any physics". Nothing here is a claim of universal support.
    """

    backend: str
    physics: frozenset[str] = frozenset({"native"})
    dimensions: frozenset[int] = frozenset({1, 2, 3})
    mesh_formats: frozenset[str] = frozenset({"solver-native"})
    transient: bool = True
    nonlinear: bool = True
    multiphase: bool = False
    contact: bool = False
    material_laws: frozenset[str] = frozenset()      # empty = "whatever the case declares, the solver reads it"
    parallel: str = "none"
    native_case: bool = True
    field_conversion: bool = False
    execution: str = "subprocess"

    def __post_init__(self) -> None:
        if self.parallel not in PARALLEL:
            raise ValueError(f"parallel is one of {PARALLEL}")

    def refuses(self, asks: Mapping[str, Any]) -> list[str]:
        """Every reason this backend cannot run what ``asks`` declares -- empty when it can."""
        why: list[str] = []
        physics = asks.get("physics", "native")
        if physics not in self.physics:
            why.append(f"physics {physics!r} is not among {sorted(self.physics)}")
        dim = asks.get("dimension")
        if dim is not None and dim not in self.dimensions:
            why.append(f"a {dim}-D case is not among {sorted(self.dimensions)}")
        if asks.get("transient") and not self.transient:
            why.append("a transient run is not supported")
        if asks.get("multiphase") and not self.multiphase:
            why.append("a multiphase case is not supported")
        if asks.get("contact") and not self.contact:
            why.append("contact interfaces are not supported")
        laws = frozenset(asks.get("material_laws") or ())
        if self.material_laws and not laws <= self.material_laws:
            why.append(f"material laws {sorted(laws - self.material_laws)} are not supported")
        n_procs = int(asks.get("n_procs") or 1)
        if n_procs > 1 and self.parallel == "none":
            why.append(f"{n_procs} processes need a parallel model and this backend has none")
        return why

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["physics"], d["dimensions"] = sorted(self.physics), sorted(self.dimensions)
        d["mesh_formats"], d["material_laws"] = sorted(self.mesh_formats), sorted(self.material_laws)
        return d

    def matrix_row(self) -> str:
        """One readable line for the support matrix a document prints."""
        return (f"| {self.backend} | {', '.join(sorted(self.physics))} | {', '.join(map(str, sorted(self.dimensions)))} "
                f"| {self.parallel} | {self.execution} | {self.field_conversion} |")


# ----------------------------------------------------------------------------------------------- the run
@dataclass(frozen=True)
class Prepared:
    """What ``prepare`` decided: the command, where it runs, and what the adapter will look for afterwards."""

    backend: str
    workspace: Path
    command: tuple[str, ...] = ()
    cwd: Path | None = None
    notes: tuple[str, ...] = ()
    expected: tuple[str, ...] = ()                 # artifacts the adapter expects to find after the run


@dataclass(frozen=True)
class RawRun:
    """What ``execute`` produced, before normalisation: the process, the artifacts and the log."""

    backend: str
    workspace: Path
    status: Status
    artifacts: Mapping[str, str] = field(default_factory=dict)
    payload: Any = None                             # an in-process result that is not a file (FEniCSx)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    log: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulationResult:
    """What the caller gets: a typed status, the artifacts with their checksums, and the metadata that was asked for.

    A ``completed`` result always carries something -- an artifact, a payload or a field. A run that produced
    nothing is a failure with the reason, never a success with an empty map.
    """

    backend: str
    status: Status
    workspace: Path
    artifacts: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    provenance: Mapping[str, Any]
    schema: str = SCHEMA

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", Status(self.status))
        object.__setattr__(self, "workspace", Path(self.workspace))

    @property
    def completed(self) -> bool:
        return self.status is Status.COMPLETED

    def artifact(self, name: str) -> Path:
        """The path of a collected artifact, or an error that names what the run did produce."""
        try:
            return Path(self.artifacts[name])
        except KeyError as exc:
            raise SimulationError(f"{self.backend} produced no {name!r}; it left {sorted(self.artifacts)}") from exc

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["status"], out["workspace"] = self.status.value, str(self.workspace)
        return out


class SolverAdapter(Protocol):
    """The five steps every backend implements, the same way, whatever it runs underneath."""

    def capabilities(self) -> Capabilities: ...
    def validate(self, spec: SimulationSpec) -> None: ...
    def prepare(self, spec: SimulationSpec, workspace: Path) -> Prepared: ...
    def execute(self, prepared: Prepared, context: Mapping[str, Any] | None = None) -> RawRun: ...
    def collect(self, run: RawRun) -> Mapping[str, str]: ...
    def normalize(self, run: RawRun, spec: SimulationSpec | None = None,
                  artifacts: Mapping[str, str] | None = None) -> SimulationResult: ...
    def cleanup(self, run: RawRun | None) -> None: ...
    def run(self, spec: SimulationSpec, context: Mapping[str, Any] | None = None) -> SimulationResult: ...


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.+-]*", value):
        raise ValueError("Unsafe solver/job name")
    return value


def _declaration(spec: SimulationSpec | None) -> dict[str, Any]:
    """What the caller declared about the run, flattened into the result's provenance.

    It travels with the result so the absolute origin, the sampling location, the units and the averaging window are
    still there when two runs are compared -- the metadata the case loses on the way through a solver.
    """
    if spec is None:
        return {}
    declared = {
        "digest": spec.digest(),
        "reference_frame": spec.reference_frame,
        "physics": spec.physics,
        "geometry": asdict(spec.geometry),
        "mesh": asdict(spec.mesh),
        "time": asdict(spec.time),
        "requested_fields": [asdict(f) for f in spec.requested_fields],
        "materials": [asdict(m) for m in spec.materials],
        "initial_conditions": [asdict(c) for c in spec.initial_conditions],
        "boundary_conditions": [asdict(c) for c in spec.boundary_conditions],
        "interfaces": [dict(i) for i in spec.interfaces],
        "resources": asdict(spec.resources),
        "provenance": dict(spec.provenance),
    }
    return json.loads(json.dumps(declared, default=str))   # provenance is JSON-ready, tuples included


def _run(argv: list[str], cwd: Path, timeout: float, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    try:
        p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise SolverUnavailable(f"{argv[0]} is not on PATH: the case did not run") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SimulationError(f"Could not execute {argv[0]}: {exc}") from exc
    if p.returncode:
        raise SimulationError(f"{argv[0]} failed (exit {p.returncode}): {(p.stdout + p.stderr)[-3000:]}")
    return p


class BaseAdapter:
    """The lifecycle the adapters share: capability gate, prepare, execute, collect, normalize, cleanup.

    A subclass says what it holds (:meth:`capabilities`), what it will run (:meth:`prepare`), how it runs it
    (:meth:`execute`) and what it leaves behind (:meth:`collect`). It never decides on its own that a failure is a
    success: :meth:`normalize` refuses a ``completed`` run with nothing in it.
    """

    backend = ""

    def capabilities(self) -> Capabilities:                      # pragma: no cover - a subclass answers
        raise NotImplementedError

    # -- the gate -------------------------------------------------------------------------------------------------
    def validate(self, spec: SimulationSpec) -> None:
        """Refuse the request when the backend cannot hold it, with every reason it cannot."""
        if spec.backend != self.backend:
            raise UnsupportedSimulation(f"expected the {self.backend} backend, got {spec.backend!r}")
        caps = self.capabilities()
        why = caps.refuses(spec.asks())
        if why:
            raise UnsupportedSimulation(f"{self.backend} cannot run this case: " + "; ".join(why))
        self.check(spec)

    def check(self, spec: SimulationSpec) -> None:
        """Backend-specific validation (the case files are there, the binary is there)."""

    # -- the five steps -------------------------------------------------------------------------------------------
    def prepare(self, spec: SimulationSpec, workspace: Path) -> Prepared:
        return Prepared(self.backend, Path(workspace), notes=("nothing to build: the case is used as it is",))

    def execute(self, prepared: Prepared, context: Mapping[str, Any] | None = None) -> RawRun:  # pragma: no cover
        raise NotImplementedError

    def collect(self, run: RawRun) -> Mapping[str, str]:
        """The artifacts this run left, by name. The default keeps what ``execute`` already found."""
        return dict(run.artifacts)

    def normalize(self, run: RawRun, spec: SimulationSpec | None = None,
                  artifacts: Mapping[str, str] | None = None) -> SimulationResult:
        """The result, with the checksum of every artifact and the declaration the request carried.

        A run that produced nothing is a failure, never a success with an empty map. A run that produced its
        artifacts but not the fields the spec asked for is ``partial``, with the claim that says which field is
        missing -- the difference between "the solver did not extract it" and "the solver converged" matters.
        """
        artifacts = dict(self.collect(run) if artifacts is None else artifacts)
        for name, path in artifacts.items():
            if not Path(path).is_file():
                raise SimulationError(f"{self.backend} reported {name!r} at {path}, which is not a file")
        if run.status is Status.COMPLETED and not artifacts and run.payload is None:
            raise SimulationError(f"{self.backend} reported success without producing a result")
        checksums = {name: _sha256(Path(path)) for name, path in artifacts.items()}
        claims = list(run.extra.get("claims") or ())
        status = run.status
        if status is Status.COMPLETED and spec is not None and spec.requested_fields:
            missing = [f.name for f in spec.requested_fields if f.name not in artifacts]
            if missing:
                claims.append(f"fields not extracted: {', '.join(missing)}")
                status = Status.PARTIAL
        provenance = {
            "schema": SCHEMA,
            "backend": self.backend,
            "capabilities": self.capabilities().to_dict(),
            "checksums": checksums,
            "claims": claims,
            "request": _declaration(spec),
        }
        # The contract owns its canonical provenance keys; adapter extensions
        # may add other keys but cannot replace those records. Claims were
        # collected above and retain their existing special handling.
        provenance.update({k: v for k, v in run.extra.items() if k not in provenance})
        return SimulationResult(self.backend, status, run.workspace, artifacts,
                                {**dict(run.diagnostics), "log": run.log}, provenance)

    def cleanup(self, run: RawRun | None) -> None:
        """After the run, whatever it did: nothing to remove by default (the workspace is the caller's).

        ``run`` is None when ``execute`` never produced one, which is the case an adapter that built a temporary
        workspace most needs to tidy.
        """

    def run(self, spec: SimulationSpec, context: Mapping[str, Any] | None = None) -> SimulationResult:
        """The whole thing, in the order every backend runs it, with ``cleanup`` in a ``finally``."""
        # the spec travels with the context so ``execute`` can read the caller's switches without a global
        passed = {**(context or {}), "spec": spec}
        raw: RawRun | None = None
        try:
            self.validate(spec)
            prepared = self.prepare(spec, spec.workspace)
            raw = self.execute(prepared, passed)
            artifacts = self.collect(raw)
            return self.normalize(raw, spec, artifacts)
        finally:
            self.cleanup(raw)


# ----------------------------------------------------------------------------------------------- the backends
class OpenFOAMAdapter(BaseAdapter):
    """Run an existing, complete native case; no hidden case generation.

    What it holds is narrow and true: one process, the case's own solver, and the log it leaves behind. A decomposed
    case (MPI) is refused before anything runs, and so is a request that names a physics the adapter would have to
    translate into a case -- it does not translate, it runs the case it is given.
    """

    backend = "openfoam"

    def capabilities(self) -> Capabilities:
        return Capabilities(self.backend, physics=frozenset({"native"}), multiphase=True, parallel="none",
                            native_case=True, field_conversion=False, execution="subprocess")

    def check(self, spec: SimulationSpec) -> None:
        if not (spec.workspace / "system" / "controlDict").is_file():
            raise SimulationError("OpenFOAM system/controlDict missing")
        _safe_name(str(spec.options.get("solver", "simpleFoam")))
        if spec.options.get("foam_bashrc"):
            raise UnsupportedSimulation("Source OpenFOAM environment before invoking the adapter")
        if shutil.which(str(spec.options.get("solver", "simpleFoam"))) is None:
            raise SolverUnavailable("OpenFOAM executable not found on PATH")

    def prepare(self, spec: SimulationSpec, workspace: Path) -> Prepared:
        solver = str(spec.options.get("solver", "simpleFoam"))
        case = Path(workspace).resolve()
        return Prepared(self.backend, Path(workspace), command=(solver, "-case", str(case)), cwd=case,
                        expected=("log",), notes=(f"{solver} on the case as it is", "serial (one process)"))

    def execute(self, prepared: Prepared, context: Mapping[str, Any] | None = None) -> RawRun:
        spec = (context or {}).get("spec")
        options = dict(getattr(spec, "options", {}) or {})
        timeout = float((context or {}).get("timeout", options.get("timeout", 3600)))
        start = time.monotonic()
        p = _run(list(prepared.command), Path(prepared.cwd or prepared.workspace), timeout)
        log = prepared.workspace / "pinneapple-solver.log"
        log.write_text(p.stdout + p.stderr, encoding="utf-8")
        return RawRun(self.backend, prepared.workspace, Status.COMPLETED, {"log": str(log)}, None,
                      {"returncode": p.returncode, "elapsed_s": time.monotonic() - start},
                      str(log), {"solver": prepared.command[0], "command": list(prepared.command)})


class CalculiXAdapter(BaseAdapter):
    """Run an existing ``.inp`` deck through the repository's established ``ccx`` runner."""

    backend = "calculix"

    def capabilities(self) -> Capabilities:
        return Capabilities(self.backend, physics=frozenset({"native"}), parallel="threads", native_case=True,
                            contact=True, field_conversion=False, execution="subprocess")

    def check(self, spec: SimulationSpec) -> None:
        job = _safe_name(spec.case)
        if not (spec.workspace / (job + ".inp")).is_file():
            raise SimulationError(f"Missing CalculiX input deck: {job}.inp")
        if int(spec.resources.threads or spec.options.get("threads", 1)) < 1:
            raise ValueError("threads must be positive")

    def prepare(self, spec: SimulationSpec, workspace: Path) -> Prepared:
        threads = int(spec.resources.threads or spec.options.get("threads", 1))
        return Prepared(self.backend, Path(workspace), command=("ccx", "-i", spec.case), cwd=Path(workspace),
                        expected=("frd", "dat"),
                        notes=(f"ccx on {spec.case}.inp", f"{threads} thread(s)"))

    def execute(self, prepared: Prepared, context: Mapping[str, Any] | None = None) -> RawRun:
        from .calculix.runner import run_ccx
        spec = (context or {}).get("spec")
        options = dict(getattr(spec, "options", {}) or {})
        job = prepared.command[-1]
        timeout = float((context or {}).get("timeout", options.get("timeout", 3600)))
        start = time.monotonic()
        try:
            result = run_ccx(str(prepared.workspace.resolve()), job,
                             threads=int((context or {}).get("threads", options.get("threads", 1))),
                             timeout=timeout, backend=options.get("execution_backend"))
        except FileNotFoundError as exc:
            raise SolverUnavailable(f"ccx is not on PATH: the deck did not run ({exc})") from exc
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            raise SimulationError(f"CalculiX execution failed: {exc}") from exc
        if result.returncode:
            raise SimulationError(f"CalculiX exit {result.returncode}: {result.stdout[-3000:]}")
        outputs = {key: path for key, path in {"frd": result.frd, "dat": result.dat}.items()
                   if Path(path).is_file()}
        if not outputs:
            raise SimulationError("CalculiX returned success but no FRD/DAT artifacts")
        return RawRun(self.backend, prepared.workspace, Status.COMPLETED, outputs, None,
                      {"returncode": result.returncode, "elapsed_s": time.monotonic() - start},
                      str(result.stdout or ""), {"job": job})


class FEniCSxAdapter(BaseAdapter):
    """Execute a user-supplied dolfinx variational solve callable in-process.

    Only use trusted Python callables: this is NOT a remote-code sandbox. The callable receives the spec and returns
    a non-None solution, which becomes the run's payload -- dolfinx objects do not round-trip through a file, so what
    carries the meaning across is the declaration on the spec (units, per component, per field).
    """

    backend = "fenicsx"

    def __init__(self, solve: Callable[[SimulationSpec], Any] | None = None):
        self.solve = solve

    def capabilities(self) -> Capabilities:
        return Capabilities(self.backend, physics=frozenset({"native"}), parallel="mpi", multiphase=True,
                            nonlinear=True, contact=True, field_conversion=False, native_case=False,
                            execution="trusted-in-process")

    def check(self, spec: SimulationSpec) -> None:
        if not callable(self.solve):
            raise UnsupportedSimulation("Provide a trusted dolfinx solve callable")

    def prepare(self, spec: SimulationSpec, workspace: Path) -> Prepared:
        return Prepared(self.backend, Path(workspace), command=(), cwd=Path(workspace), expected=(),
                        notes=("no command line: the trusted callable runs in this process",
                               f"MPI size {spec.resources.n_procs}"))

    def execute(self, prepared: Prepared, context: Mapping[str, Any] | None = None) -> RawRun:
        spec = (context or {}).get("spec")
        start = time.monotonic()
        try:
            solution = self.solve(spec)
        except Exception as exc:  # noqa: BLE001 - the caller gets a typed failure, not a traceback
            raise SimulationError(f"FEniCSx solve failed: {exc}") from exc
        if solution is None:
            raise SimulationError("FEniCSx callable returned no solution")
        return RawRun(self.backend, prepared.workspace, Status.COMPLETED, {}, solution,
                      {"elapsed_s": time.monotonic() - start}, "",
                      {"solution_type": type(solution).__name__})


class OPMFlowAdapter(BaseAdapter):
    """Execute a trusted, self-contained local Eclipse DATA deck with OPM Flow.

    A deck, not the generic metadata declaration, defines the reservoir physics.
    This adapter preserves the solver-native binary results and logs; it does not
    translate the generic geometry/material/BC/time declarations into Eclipse syntax
    or extract named physical fields. For typed Cartesian oil/water field output,
    see `pinneapple_simulation.oilfield`.

    The executable is fixed to ``flow`` on PATH (not a caller-supplied command),
    and each run stages the deck in a unique directory below the given workspace.
    Only trusted decks are supported: this is not a sandbox for arbitrary inputs.
    External-file directives, including INCLUDE/restart input and imported grids,
    are deliberately outside the supported self-contained-deck scope.
    """

    backend = "opm_flow"
    _stage_name = "PINNEAPPLE.DATA"
    _external_keywords = frozenset({"INCLUDE", "PATHS", "GDFILE", "RESTART", "IMPORT", "LOAD"})
    _primary_output = re.compile(r"(?:UNRST|UNSMRY|X[0-9]+|S[0-9]+)")
    _aux_output = re.compile(r"(?:EGRID|GRID|INIT|SMSPEC|PRT|DBG|INFOSTEP|UNRST|UNSMRY|X[0-9]+|S[0-9]+)")

    def capabilities(self) -> Capabilities:
        return Capabilities(self.backend, physics=frozenset({"native"}), dimensions=frozenset({3}),
                            multiphase=True, parallel="threads", native_case=True,
                            field_conversion=False, execution="subprocess")

    def _input_deck(self, spec: SimulationSpec) -> Path:
        workspace = spec.workspace.resolve()
        if not workspace.is_dir():
            raise SimulationError(f"OPM Flow workspace is not a directory: {workspace}")
        name = _safe_name(spec.case)
        if name.upper().endswith(".DATA"):
            name = name[:-5]
            _safe_name(name)
        # A case stem maps to an uppercase .DATA extension, as in Eclipse.
        path = workspace / (name + ".DATA")
        if path.is_symlink() or not path.is_file():
            raise SimulationError(f"Missing or unsafe OPM Flow input deck: {path.name}")
        if not path.resolve().is_relative_to(workspace):
            raise SimulationError("OPM Flow deck must stay inside the workspace")
        return path

    def _read_deck(self, spec: SimulationSpec) -> tuple[Path, bytes]:
        path = self._input_deck(spec)
        try:
            content = path.read_bytes()
            syntax = content.decode("ascii")
        except (OSError, UnicodeError) as exc:
            raise SimulationError(f"Cannot read ASCII OPM Flow deck: {path.name}") from exc
        if not content.strip():
            raise SimulationError("OPM Flow input deck is empty")
        # A conservative guard for trusted local decks, not a full Eclipse parser.
        # We reject even ambiguous references to external-file keywords: these decks
        # must be self-contained in the staged directory. OPM parses the actual physics.
        for line in syntax.splitlines():
            tokens = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", line.split("--", 1)[0].upper()))
            forbidden = tokens & self._external_keywords
            if forbidden:
                raise UnsupportedSimulation("OPM Flow deck must be self-contained; external-file directives "
                                            f"are unsupported: {', '.join(sorted(forbidden))}")
        return path, content

    def check(self, spec: SimulationSpec) -> None:
        if spec.geometry.kind != "external" or spec.mesh.kind != "solver-native":
            raise UnsupportedSimulation("OPM Flow requires a complete native DATA deck, not CAD/mesh conversion")
        if spec.options:
            raise UnsupportedSimulation("OPM Flow native deck takes no free-form options; use Resources and the deck")
        if type(spec.resources.n_procs) is not int or spec.resources.n_procs != 1:
            raise UnsupportedSimulation("OPM Flow native adapter runs one process")
        if type(spec.resources.threads) is not int or spec.resources.threads < 1:
            raise ValueError("OPM Flow threads must be a positive integer")
        if spec.resources.memory_gb is not None:
            raise UnsupportedSimulation("OPM Flow native adapter does not enforce a memory limit")
        if not math.isfinite(spec.resources.timeout_s) or spec.resources.timeout_s <= 0:
            raise ValueError("OPM Flow timeout must be positive and finite")
        self._read_deck(spec)
        if shutil.which("flow") is None:
            raise SolverUnavailable("OPM Flow executable 'flow' not found on PATH")

    def prepare(self, spec: SimulationSpec, workspace: Path) -> Prepared:
        source, content = self._read_deck(spec)
        binary = shutil.which("flow")
        if binary is None:
            raise SolverUnavailable("OPM Flow executable 'flow' not found on PATH")
        run_dir = Path(tempfile.mkdtemp(prefix="pinneapple-opm-", dir=Path(workspace).resolve()))
        staged = run_dir / self._stage_name
        staged.write_bytes(content)
        command = (str(Path(binary).resolve()), staged.name, f"--output-dir={run_dir}",
                   f"--threads-per-process={spec.resources.threads}", "--enable-ecl-output=true")
        return Prepared(self.backend, Path(workspace).resolve(), command=command, cwd=run_dir,
                        expected=("native restart or summary",),
                        notes=(f"staged {source.name}", "native deck; no translation or field conversion"))

    @staticmethod
    def _has_binary_header(path: Path) -> bool:
        """Check the first Eclipse unformatted keyword header; not a field decoder."""
        with path.open("rb") as stream:
            first = stream.read(24)
        if len(first) != 24:
            return False
        size = struct.pack(">i", 16)
        if first[:4] != size or first[-4:] != size:
            return False
        try:
            key = first[4:12].decode("ascii").strip()
            kind = first[16:20].decode("ascii")
        except UnicodeError:
            return False
        count, = struct.unpack(">i", first[12:16])
        return bool(key and re.fullmatch(r"[A-Z0-9_+-]+", key) and count >= 0 and
                    re.fullmatch(r"[A-Z0-9]{4}", kind))

    def execute(self, prepared: Prepared, context: Mapping[str, Any] | None = None) -> RawRun:
        spec = (context or {}).get("spec")
        if not isinstance(spec, SimulationSpec):
            raise SimulationError("OPM Flow execution requires its validated SimulationSpec")
        run_dir = Path(prepared.cwd)
        deck = run_dir / self._stage_name
        deck_digest = _sha256(deck)
        binary = prepared.command[0]
        version = _run([binary, "--version"], run_dir, min(30., spec.resources.timeout_s))
        version_text = next((line.strip() for line in (version.stdout + "\n" + version.stderr).splitlines()
                             if re.match(r"^flow\s+\S+", line.strip(), re.IGNORECASE)), "")
        if not version_text:
            raise SimulationError("Could not identify OPM Flow version")

        log = run_dir / "flow.log"
        env = {**os.environ, "OMP_NUM_THREADS": str(spec.resources.threads)}
        start = time.monotonic()
        try:
            with log.open("x", encoding="utf-8") as stream:
                p = subprocess.run(list(prepared.command), cwd=run_dir, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, timeout=spec.resources.timeout_s, check=False)
        except FileNotFoundError as exc:
            raise SolverUnavailable("OPM Flow executable not found: the case did not run") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SimulationError(f"OPM Flow execution failed: {exc}; log: {log}") from exc
        if p.returncode:
            raise SimulationError(f"OPM Flow failed (exit {p.returncode}); log: {log}")
        with log.open(encoding="utf-8", errors="replace") as stream:
            if not any("end of simulation" in line.lower() for line in stream):
                raise SimulationError(f"OPM Flow did not report completion; log: {log}")
        if _sha256(deck) != deck_digest:
            raise SimulationError("OPM Flow staged input deck changed during execution")

        outputs = {"deck": str(deck), "log": str(log)}
        primary = []
        prefix = deck.stem + "."
        for path in sorted(run_dir.iterdir()):
            if not path.name.startswith(prefix):
                continue
            ext = path.name[len(prefix):]
            if not self._aux_output.fullmatch(ext):
                continue
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise SimulationError(f"Unsafe or empty native OPM Flow artifact: {path.name}")
            if self._primary_output.fullmatch(ext):
                if not self._has_binary_header(path):
                    raise SimulationError(f"Invalid native OPM Flow binary header: {path.name}")
                primary.append(ext)
            outputs[ext.lower()] = str(path)
        if not primary:
            raise SimulationError(f"OPM Flow produced no nonempty binary restart/summary result; log: {log}")
        if not any(ext == "UNRST" or ext.startswith("X") for ext in primary) and "smspec" not in outputs:
            raise SimulationError(f"OPM Flow summary output requires its SMSPEC metadata; log: {log}")
        return RawRun(self.backend, prepared.workspace, Status.COMPLETED, outputs, None,
                      {"returncode": p.returncode, "elapsed_s": time.monotonic() - start,
                       "native_result_files": primary}, str(log),
                      {"solver": "OPM Flow", "version": version_text, "input_deck_sha256": deck_digest,
                       "command": list(prepared.command), "run_directory": str(run_dir),
                       "claims": ["native solver completion and artifact header checks only; "
                                  "no field conversion, declaration-to-physics translation or physical validation"]})

    def normalize(self, run: RawRun, spec: SimulationSpec | None = None,
                  artifacts: Mapping[str, str] | None = None) -> SimulationResult:
        result = super().normalize(run, spec, artifacts)
        if result.status in (Status.COMPLETED, Status.PARTIAL) and spec is not None and spec.requested_fields:
            # The native artifact names are NOT normalized field names, even when
            # a caller happened to request a field named e.g. "unrst" or "log".
            provenance = dict(result.provenance)
            provenance["claims"] = [*provenance["claims"], "OPM Flow native artifacts do not contain extracted fields: "
                                    + ", ".join(f.name for f in spec.requested_fields)]
            return replace(result, status=Status.PARTIAL, provenance=provenance)
        return result


# ----------------------------------------------------------------------------------------------- the registry
def adapters(*, fenicsx_solve: Callable[[SimulationSpec], Any] | None = None) -> dict[str, SolverAdapter]:
    """Every backend that ships with the contract, by name."""
    return {"openfoam": OpenFOAMAdapter(), "calculix": CalculiXAdapter(), "fenicsx": FEniCSxAdapter(fenicsx_solve),
            "opm_flow": OPMFlowAdapter()}


def get_adapter(backend: str, *, fenicsx_solve: Callable[[SimulationSpec], Any] | None = None) -> SolverAdapter:
    """The adapter of one backend by name; an unknown name is an ``UnsupportedSimulation``, not a ``KeyError``."""
    known = adapters(fenicsx_solve=fenicsx_solve)
    try:
        return known[backend]
    except KeyError as exc:
        raise UnsupportedSimulation(f"Unknown backend {backend!r}; available: {', '.join(known)}") from exc


def select_adapter(spec: SimulationSpec, *, fenicsx_solve: Callable[[SimulationSpec], Any] | None = None,
                   candidates: Sequence[str] | None = None) -> SolverAdapter:
    """The backend that can actually run ``spec``, chosen from what each one declares it holds.

    It asks each candidate in the order given and returns the first that refuses nothing; with none it names every
    refusal, so the message says why each backend said no instead of "no solver". The order is the argument: the
    registry does not guess on the caller's behalf.
    """
    known = adapters(fenicsx_solve=fenicsx_solve)
    names = list(candidates) if candidates is not None else list(known)
    refused: dict[str, list[str]] = {}
    for name in names:
        adapter = known.get(name)
        if adapter is None:
            refused[name] = ["not a known backend"]
            continue
        try:
            adapter.validate(spec)
        except SimulationError as exc:
            refused[name] = [str(exc)]
            continue
        return adapter
    detail = "; ".join(f"{k}: {' / '.join(v)}" for k, v in refused.items())
    raise UnsupportedSimulation(f"no backend can run this case ({detail})")


def simulate(spec: SimulationSpec, *, fenicsx_solve: Callable[[SimulationSpec], Any] | None = None,
             context: Mapping[str, Any] | None = None) -> SimulationResult:
    """Run one spec on its own backend -- the shortest path to :meth:`SolverAdapter.run`."""
    return get_adapter(spec.backend, fenicsx_solve=fenicsx_solve).run(spec, context)


def support_matrix(*, fenicsx_solve: Callable[[SimulationSpec], Any] | None = None) -> str:
    """The truthful support matrix, as the Markdown table a document prints."""
    lines = ["| backend | physics | dimensions | parallel | execution | field conversion |", "|---|---|---|---|---|---|"]
    lines += [a.capabilities().matrix_row() for a in adapters(fenicsx_solve=fenicsx_solve).values()]
    return "\n".join(lines)
