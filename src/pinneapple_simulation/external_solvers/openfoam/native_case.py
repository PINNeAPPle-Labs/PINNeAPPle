"""Strict serial OpenFOAM adapter for trusted static-mesh native cases.

The native solver executes in a fresh staged copy, and volume-weighted cell centres
and volumes are reconstructed from its planar polyMesh. Missing fields, nonfinite data and
nonconverged steady runs are errors, not approximate solutions.
"""
from __future__ import annotations

import hashlib
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ..generic_contract import SimulationError, SolverUnavailable
from .binary_reader import read_header, read_internal_field
from .planar_mesh import planar_cell_geometry

STOCK_APPLICATIONS = frozenset({
    "simpleFoam", "icoFoam", "laplacianFoam", "pimpleFoam",
    "scalarTransportFoam", "buoyantBoussinesqSimpleFoam",
    "buoyantBoussinesqPimpleFoam", "interFoam",
})
_STEADY = {"simpleFoam", "buoyantBoussinesqSimpleFoam"}
_COMPONENTS = {"volScalarField": 1, "volVectorField": 3,
               "volSymmTensorField": 6, "volTensorField": 9,
               "volSphericalTensorField": 1}
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\Z")
_MESH_FILES = ("points", "faces", "owner", "neighbour", "boundary")


@dataclass(frozen=True)
class NativeField:
    """Cell-centred field and optional expected SI dimension exponents."""
    name: str
    components: int | None = None
    dimensions: tuple[float, ...] | None = None

    def __post_init__(self):
        if not _NAME.fullmatch(self.name) or self.name == "C":
            raise ValueError("field must have a simple OpenFOAM name other than C")
        if self.components is not None and self.components not in {1, 3, 6, 9}:
            raise ValueError("unsupported component count")
        if self.dimensions is not None and (
            len(self.dimensions) != 7 or not all(math.isfinite(v) for v in self.dimensions)
        ):
            raise ValueError("expected seven finite SI dimension exponents")


@dataclass(frozen=True)
class NativeOpenFOAMConfig:
    """Explicit application, mesh preparation, fields and stopping contract.

    Steady termination requires the native SIMPLE convergence message. Time
    termination requires the specified final output time, not steady-state
    convergence. Neither is a general physical validation.
    """
    solver: str
    fields: tuple[NativeField, ...]
    end_time: float
    termination: Literal["steady", "time"]
    mesh: Literal["blockMesh", "existing", "snappyHexMesh"] = "blockMesh"
    timeout_s: float = 180.0
    sample_times: Literal["latest", "all"] = "latest"
    max_cells: int = 250_000

    def __post_init__(self):
        if self.solver not in STOCK_APPLICATIONS:
            raise ValueError("unsupported stock OpenFOAM application")
        if self.mesh not in {"blockMesh", "existing", "snappyHexMesh"}:
            raise ValueError("unsupported mesh preparation")
        if self.termination not in {"steady", "time"} or self.sample_times not in {"latest", "all"}:
            raise ValueError("invalid termination/output contract")
        if self.termination == "steady" and self.solver not in _STEADY:
            raise ValueError("steady termination requires a SIMPLE application")
        if not self.fields or len({f.name for f in self.fields}) != len(self.fields):
            raise ValueError("specify nonempty, unique fields")
        if not math.isfinite(self.end_time) or self.end_time <= 0:
            raise ValueError("end_time must be positive and finite")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        if type(self.max_cells) is not int or self.max_cells <= 0:
            raise ValueError("max_cells must be a positive integer")


@dataclass
class NativeCellGeometry:
    """UPD mesh point layout; nodes here are finite-volume cell centres."""
    nodes: np.ndarray
    cell_volumes: np.ndarray


@dataclass
class NativeOpenFOAMResult:
    """Static-mesh result; field arrays are (n_times, n_cells, n_components).

    SIMPLE times are iteration pseudo-times; other times are native simulation
    time. No conversion of kinematic to dynamic pressure is applied.
    """
    times: np.ndarray
    cell_centres: np.ndarray
    cell_volumes: np.ndarray
    fields: dict[str, np.ndarray]
    dimensions: dict[str, tuple[float, ...]]
    completed: bool
    steady_converged: bool | None
    provenance: dict
    logs: dict[str, str] = field(repr=False)

    def to_upd(self, index: int = -1, *, field_units: dict[str, str] | None = None):
        """One instant as PINNeAPPle PhysicalSample (cell-centred mesh).

        Field dimensions are retained as native SI exponents. Optional caller
        units annotate, not convert, the values. SIMPLE pseudotime is not
        represented as physical seconds.
        """
        from pinneapple_data.physical_sample import PhysicalSample

        if not -len(self.times) <= index < len(self.times):
            raise IndexError("time index outside native result")
        units = field_units or {}
        if not set(units) <= set(self.fields) or not all(isinstance(v, str) and v for v in units.values()):
            raise ValueError("units annotations must name returned fields")
        state = {k: v[index].copy() for k, v in self.fields.items()}
        geometry = NativeCellGeometry(self.cell_centres.copy(), self.cell_volumes.copy())
        return PhysicalSample(
            state=state, geometry=geometry,
            domain={"type": "mesh", "n_cells": len(self.cell_centres), "location": "cell_center"},
            schema={"units": dict(units), "native_si_dimensions": dict(self.dimensions)},
            provenance={**self.provenance, "source": "openfoam", "native_time": float(self.times[index])},
        )


def _literal_entry(text, key):
    depth = 0
    top = []
    for c in text:
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0:
            top.append(c)
    entries = re.findall(rf"\b{re.escape(key)}\s+([^;]+)\s*;", "".join(top))
    if len(entries) != 1:
        raise ValueError(f"controlDict must contain one literal {key}")
    return entries[0].strip()


def _validate_control(case, cfg):
    raw = re.sub(r"/\*.*?\*/|//[^\n]*", "", (case / "system/controlDict").read_text(), flags=re.S)
    if _literal_entry(raw, "application") != cfg.solver:
        raise ValueError("native controlDict application differs from configured solver")
    if _literal_entry(raw, "startFrom") != "startTime" or _literal_entry(raw, "stopAt") != "endTime":
        raise ValueError("only fresh runs (startFrom startTime; stopAt endTime) are supported")
    for key, expected in (("startTime", 0.0), ("endTime", cfg.end_time)):
        val = _literal_entry(raw, key)
        if not _NUMBER.fullmatch(val) or not math.isclose(float(val), expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"controlDict {key} differs from fresh-run contract")


def _stage_inputs(source, target):
    # Trusted local cases only: not a sandbox for hostile dictionaries.
    if source.is_symlink() or not source.is_dir():
        raise ValueError("native case must be a real directory")
    manifest = {}
    for name in ("0", "constant", "system"):
        src = source / name
        if src.is_symlink() or not src.is_dir():
            raise ValueError(f"missing or symlinked case directory: {name}")
        for p in sorted(src.rglob("*")):
            if p.is_symlink():
                raise ValueError(f"symlink in case: {p.relative_to(source)}")
            if p.is_dir():
                continue
            if not p.is_file() or p.stat().st_size > 128 * 1024 * 1024:
                raise ValueError("non-regular or oversized native case member")
            data = p.read_bytes()
            if re.search(rb"(?i)#\s*(?:codeStream|calc|include|eval)|\bcoded\w*\b|\blibs\s*\(", data):
                raise ValueError(f"dynamic code/include/library directive in {p.relative_to(source)}")
            rel = p.relative_to(source)
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            manifest[str(rel)] = hashlib.sha256(data).hexdigest()
    return manifest


def _stage(source, target, cfg):
    manifest = _stage_inputs(source, target)
    _validate_control(target, cfg)
    mesh = target / "constant/polyMesh"
    if cfg.mesh == "existing":
        if not all((mesh / name).is_file() for name in _MESH_FILES):
            raise ValueError("existing mesh requires all five constant/polyMesh files")
    else:
        if mesh.exists():
            raise ValueError("remove existing polyMesh before selecting a mesh generator")
        if not (target / "system/blockMeshDict").is_file():
            raise ValueError("blockMeshDict is required for generated meshes")
        if cfg.mesh == "snappyHexMesh" and not (target / "system/snappyHexMeshDict").is_file():
            raise ValueError("snappyHexMeshDict is required")
    return manifest


def _run(app, args, case, timeout, logs, key):
    binary = shutil.which(app)
    if binary is None:
        raise SolverUnavailable(f"OpenFOAM application not available on PATH: {app}")
    try:
        proc = subprocess.run([binary, *args], cwd=case, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise SimulationError(f"OpenFOAM {app} exceeded timeout") from exc
    logs[key] = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0 or re.search(r"FOAM FATAL|^\s*Floating point exception(?:\s*\(core dumped\))?\s*$", logs[key], re.I | re.M):
        raise SimulationError(f"OpenFOAM {app} failed (exit={proc.returncode}): {logs[key][-1500:]}")
    return proc.stdout


def _native_times(case):
    out = {}
    for p in case.iterdir():
        if not p.is_dir() or not _NUMBER.fullmatch(p.name):
            continue
        val = float(p.name)
        if not math.isfinite(val) or val < 0 or val in out:
            raise ValueError("ambiguous or invalid native time directory")
        if val > 0:
            if (p / "polyMesh").exists():
                raise ValueError("moving or changing mesh is not supported")
            out[val] = p
    if not out:
        raise SimulationError("native solver produced no positive output time")
    return out


def _read_vol(path, n_cells=None):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError(f"{path.name}: absent, oversized or symlinked field")
    data = path.read_bytes()
    header = read_header(data)
    n_expected = _COMPONENTS.get(header.klass)
    if not n_expected:
        raise ValueError(f"{path.name}: expected a volume field")
    if header.fmt == "binary" and not re.search(rb'arch\s+"LSB;label=32;scalar=64"\s*;', data[:header.body_start]):
        raise ValueError(f"{path.name}: unsupported native binary architecture")
    dims = re.search(rb"\bdimensions\s*\[\s*([^\]]+)\]\s*;", data[:data.find(b"internalField")])
    if not dims:
        raise ValueError(f"{path.name}: missing physical dimensions")
    dim = tuple(float(v) for v in dims.group(1).split())
    if len(dim) != 7 or not all(math.isfinite(v) for v in dim):
        raise ValueError(f"{path.name}: invalid physical dimensions")
    arr, uniform, n_comp = read_internal_field(data, str(path))
    if n_comp != n_expected or not np.isfinite(arr).all():
        raise ValueError(f"{path.name}: unexpected components or non-finite values")
    if uniform:
        if n_cells is None:
            raise ValueError(f"{path.name}: mesh geometry must be nonuniform")
        arr = np.broadcast_to(arr.reshape(1, n_expected), (n_cells, n_expected)).copy()
    else:
        arr = arr.reshape(-1, n_expected)
    if not len(arr) or (n_cells is not None and len(arr) != n_cells):
        raise ValueError(f"{path.name}: cell count mismatch")
    return arr, dim


def _mesh_hash(case):
    mesh = case / "constant/polyMesh"
    return {name: hashlib.sha256((mesh / name).read_bytes()).hexdigest() for name in _MESH_FILES}


def _execute(case, cfg, manifest):
    logs = {}
    if cfg.mesh != "existing":
        _run("blockMesh", [], case, cfg.timeout_s, logs, "blockMesh")
    if cfg.mesh == "snappyHexMesh":
        _run("snappyHexMesh", ["-overwrite"], case, cfg.timeout_s, logs, "snappyHexMesh")
    before = _mesh_hash(case)
    check = _run("checkMesh", [], case, cfg.timeout_s, logs, "checkMesh")
    if not re.search(r"\bMesh OK\.", check):
        raise SimulationError("native checkMesh did not report Mesh OK")
    match = re.search(r"(?m)^\s*cells:\s*(\d+)\s*$", check)
    if not match or not 0 < int(match.group(1)) <= cfg.max_cells:
        raise ValueError("native mesh cell count absent or exceeds max_cells")
    count = int(match.group(1))
    centres, volumes = planar_cell_geometry(case / "constant/polyMesh", count)
    if len(np.unique(centres, axis=0)) != count:
        raise ValueError("duplicate cell centres")
    stdout = _run(cfg.solver, ["-noFunctionObjects"], case, cfg.timeout_s, logs, cfg.solver)
    if not re.search(r"(?m)^\s*End\s*$", stdout):
        raise SimulationError("native solver did not report normal completion")
    steady = bool(re.search(r"SIMPLE\s+solution converged", stdout, re.I))
    if cfg.termination == "steady" and not steady:
        raise SimulationError("SIMPLE did not report convergence; no reference fields returned")
    if before != _mesh_hash(case):
        raise ValueError("mesh changed during simulation")
    paths = _native_times(case)
    latest = max(paths)
    if cfg.termination == "time" and not math.isclose(latest, cfg.end_time, rel_tol=1e-9, abs_tol=1e-12):
        raise SimulationError("native solver did not write requested final time")
    if latest > cfg.end_time * (1.0 + 1e-9):
        raise SimulationError("native output exceeds configured end time")
    times = sorted(paths) if cfg.sample_times == "all" else [latest]
    arrays = {f.name: [] for f in cfg.fields}
    dimensions, outputs = {}, {}
    for time in times:
        for f in cfg.fields:
            path = paths[time] / f.name
            values, dims = _read_vol(path, count)
            if f.components is not None and values.shape[1] != f.components:
                raise ValueError(f"{f.name}: unexpected configured component count")
            if f.dimensions is not None and dims != f.dimensions:
                raise ValueError(f"{f.name}: unexpected configured dimensions")
            if f.name in dimensions and dimensions[f.name] != dims:
                raise ValueError(f"{f.name}: dimensions changed over time")
            dimensions[f.name] = dims
            outputs[str(path.relative_to(case))] = hashlib.sha256(path.read_bytes()).hexdigest()
            arrays[f.name].append(values)
    version = re.search(r"(?m)^\s*Build\s*:\s*(.+)$", stdout)
    return NativeOpenFOAMResult(
        np.asarray(times), centres, volumes, {k: np.stack(v) for k, v in arrays.items()}, dimensions,
        True, steady if cfg.solver in _STEADY else None,
        {"solver": cfg.solver, "executable": shutil.which(cfg.solver),
         "build": version.group(1).strip() if version else None,
         "time_basis": "iteration_pseudotime" if cfg.solver in _STEADY else "native_simulation_time",
         "input_sha256": dict(manifest), "mesh_sha256": before, "output_sha256": outputs,
         "termination": cfg.termination, "mesh": cfg.mesh, "native_check_mesh": "Mesh OK",
         "geometry": "planar_polyMesh_signed_tetrahedra"},
        logs,
    )


def run_native_openfoam(
    source: str | Path, config: NativeOpenFOAMConfig, *, trusted_case: bool = False,
) -> NativeOpenFOAMResult:
    """Run an audited local native case without mutating it.

    This is not a sandbox for hostile dictionaries or binaries. Arbitrary
    solver flags, scripts, function-object hooks, restarts, symlinks and
    moving mesh are outside this contract. Raises on failure, never falls back.
    """
    if trusted_case is not True:
        raise ValueError("explicit trusted_case=True required for local native case files")
    with tempfile.TemporaryDirectory(prefix="pinneapple-openfoam-native-") as temp:
        case = Path(temp)
        manifest = _stage(Path(source), case, config)
        return _execute(case, config, manifest)
