"""Typed OpenFOAM box generators for laminar flow and thermal diffusion.

A small configuration layer over the native applications. Arbitrary CAD and
unstructured mesh cases use the separate trusted native-case adapter.
"""
from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .native_case import (
    NativeField,
    NativeOpenFOAMConfig,
    NativeOpenFOAMResult,
    run_native_openfoam,
)

PATCHES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
_FACES = ("0 4 7 3", "1 2 6 5", "0 1 5 4", "3 7 6 2", "0 3 2 1", "4 5 6 7")
U_DIM = (0, 1, -1, 0, 0, 0, 0)
P_DIM = (0, 2, -2, 0, 0, 0, 0)
T_DIM = (0, 0, 0, 1, 0, 0, 0)


def _numbers(v, n, *, positive=False):
    if len(v) != n or not all(math.isfinite(x) and (not positive or x > 0) for x in v):
        raise ValueError(f"expected {n} finite numbers" + (" > 0" if positive else ""))


def _vec(v):
    return "(" + " ".join(format(x, ".15g") for x in v) + ")"


def _f(x):
    return format(x, ".15g")


@dataclass(frozen=True)
class BoxMesh:
    """Orthogonal hexahedral box with optional grading or one empty axis."""
    lengths: tuple[float, float, float]
    cells: tuple[int, int, int]
    origin: tuple[float, float, float] = (0, 0, 0)
    grading: tuple[float, float, float] = (1, 1, 1)
    empty_axis: Literal["x", "y", "z"] | None = None
    wall_patches: tuple[str, ...] = ()

    def __post_init__(self):
        _numbers(self.origin, 3)
        _numbers(self.lengths, 3, positive=True)
        _numbers(self.grading, 3, positive=True)
        if len(self.cells) != 3 or any(type(n) is not int or n <= 0 for n in self.cells):
            raise ValueError("cells must be three positive integers")
        if math.prod(self.cells) > 250_000:
            raise ValueError("box mesh exceeds 250,000 cells")
        if self.empty_axis not in {None, "x", "y", "z"}:
            raise ValueError("empty axis must be x, y or z")
        if self.empty_axis is not None:
            i = "xyz".index(self.empty_axis)
            if self.cells[i] != 1 or self.grading[i] != 1:
                raise ValueError("empty axis needs exactly one ungraded cell")
        if not set(self.wall_patches) <= set(self.active_patches) or len(set(self.wall_patches)) != len(self.wall_patches):
            raise ValueError("wall_patches must be distinct, nonempty-axis box patches")

    @property
    def active_patches(self):
        return tuple(p for p in PATCHES if not p.startswith(self.empty_axis or "-"))


@dataclass(frozen=True)
class BoundaryValue:
    """Explicit uniform Dirichlet, zero gradient, or scalar fixed gradient."""
    kind: Literal["fixedValue", "zeroGradient", "fixedGradient"]
    value: float | tuple[float, float, float] | None = None

    def __post_init__(self):
        if self.kind not in {"fixedValue", "zeroGradient", "fixedGradient"}:
            raise ValueError("unsupported field boundary condition")
        if self.kind == "zeroGradient":
            if self.value is not None:
                raise ValueError("zeroGradient has no value")
        elif self.value is None:
            raise ValueError("fixed BC requires value/gradient")
        else:
            if isinstance(self.value, tuple):
                _numbers(self.value, 3)
            elif not math.isfinite(self.value):
                raise ValueError("boundary value must be finite")


@dataclass(frozen=True)
class BoxNumerics:
    """Time, linear solver tolerances and write cadence, no hidden defaults."""
    end_time: float
    delta_t: float
    write_interval: int
    tolerance: float = 1e-9
    residual_control: float = 1e-6
    nonorthogonal_correctors: int = 0
    pressure_correctors: int = 2
    outer_correctors: int = 2
    convection: Literal["upwind", "linearUpwind", "linear"] = "linearUpwind"
    relax_u: float = 0.7
    relax_p: float = 0.3

    def __post_init__(self):
        _numbers((self.end_time, self.delta_t, self.tolerance, self.residual_control,
                  self.relax_u, self.relax_p), 6, positive=True)
        if self.relax_u > 1 or self.relax_p > 1:
            raise ValueError("relaxation must be in (0, 1]")
        if not all(type(v) is int for v in (self.write_interval, self.nonorthogonal_correctors,
                                           self.pressure_correctors, self.outer_correctors)):
            raise ValueError("write interval and corrector counts must be integers")
        if self.write_interval < 1 or not 0 <= self.nonorthogonal_correctors <= 10 or not 1 <= self.pressure_correctors <= 10 or not 1 <= self.outer_correctors <= 10:
            raise ValueError("invalid write interval or corrector counts")
        if self.convection not in {"upwind", "linearUpwind", "linear"}:
            raise ValueError("invalid convection scheme")
        steps = self.end_time / self.delta_t
        if not math.isclose(steps, round(steps), abs_tol=1e-9, rel_tol=1e-12) or steps > 100_000:
            raise ValueError("end_time/delta_t must be integral and at most 100000")
        if round(steps) % self.write_interval:
            raise ValueError("write interval must divide final step count")


@dataclass(frozen=True)
class HeatBox:
    mesh: BoxMesh
    numerics: BoxNumerics
    diffusivity: float                   # m²/s
    temperature: dict[str, BoundaryValue]
    initial_temperature: float

    def __post_init__(self):
        _numbers((self.diffusivity,), 1, positive=True)
        _numbers((self.initial_temperature,), 1)
        _check_patch_map(self.mesh, self.temperature, 1)


@dataclass(frozen=True)
class LaminarFlowBox:
    mesh: BoxMesh
    numerics: BoxNumerics
    viscosity: float                     # kinematic viscosity m²/s
    velocity: dict[str, BoundaryValue]
    pressure: dict[str, BoundaryValue]   # kinematic pressure m²/s²
    initial_velocity: tuple[float, float, float] = (0, 0, 0)
    initial_pressure: float = 0
    solver: Literal["simpleFoam", "icoFoam", "pimpleFoam"] = "simpleFoam"
    pressure_reference_cell: int = 0
    pressure_reference_value: float = 0

    def __post_init__(self):
        _numbers((self.viscosity,), 1, positive=True)
        _numbers(self.initial_velocity, 3)
        _numbers((self.initial_pressure, self.pressure_reference_value), 2)
        _check_patch_map(self.mesh, self.velocity, 3)
        _check_patch_map(self.mesh, self.pressure, 1)
        if self.solver not in {"simpleFoam", "icoFoam", "pimpleFoam"}:
            raise ValueError("generated flow case supports simpleFoam, icoFoam or pimpleFoam only")
        if self.solver == "simpleFoam" and self.numerics.delta_t != 1:
            raise ValueError("SIMPLE pseudo-time delta_t must be one")
        if type(self.pressure_reference_cell) is not int or not 0 <= self.pressure_reference_cell < math.prod(self.mesh.cells):
            raise ValueError("pressure reference cell is outside the mesh")
        # Common safe BC contract: exactly one fixed variable per patch.
        # Unusual fluid BC combinations belong in audited native cases.
        for p in self.mesh.active_patches:
            pair = (self.velocity[p].kind, self.pressure[p].kind)
            if pair not in {("fixedValue", "zeroGradient"), ("zeroGradient", "fixedValue")}:
                raise ValueError("flow patch requires prescribed U or p with zero gradient for the other")
            if p in self.mesh.wall_patches and self.velocity[p].kind != "fixedValue":
                raise ValueError("wall requires fixed velocity")
        if self.mesh.empty_axis is not None:
            i = "xyz".index(self.mesh.empty_axis)
            if self.initial_velocity[i] != 0 or any(
                bc.kind == "fixedValue" and bc.value[i] != 0 for bc in self.velocity.values()
            ):
                raise ValueError("velocity normal to the empty axis must be zero")


def _check_patch_map(mesh, bc, n):
    if set(bc) != set(mesh.active_patches):
        raise ValueError("specify boundary conditions for every active box patch")
    for entry in bc.values():
        if entry.value is not None and (isinstance(entry.value, tuple) != (n == 3)):
            raise ValueError("boundary value component count mismatch")
        if n == 3 and entry.kind == "fixedGradient":
            raise ValueError("generated flow only supports fixedValue/zeroGradient")


def _header(name, klass="dictionary"):
    return f"FoamFile {{ version 2.0; format ascii; class {klass}; object {name}; }}\n"


def _write(root, path, content):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _mesh_dict(m):
    ox, oy, oz = m.origin
    lx, ly, lz = m.lengths
    vertices = [(ox + i * lx, oy + j * ly, oz + k * lz) for i, j, k in
                ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
    patches = []
    for p, face in zip(PATCHES, _FACES, strict=True):
        kind = "empty" if p not in m.active_patches else ("wall" if p in m.wall_patches else "patch")
        patches.append(f"{p} {{ type {kind}; faces (({face})); }}")
    return _header("blockMeshDict") + f"""
convertToMeters 1;
vertices ({" ".join(_vec(v) for v in vertices)});
blocks (hex (0 1 2 3 4 5 6 7) {_vec(m.cells)} simpleGrading {_vec(m.grading)});
edges ();
boundary ({" ".join(patches)});
mergePatchPairs ();
"""


def _field(mesh, name, dim, initial, entries):
    vector = isinstance(initial, tuple)
    fmt = _vec if vector else _f
    bc = []
    for p in PATCHES:
        if p not in mesh.active_patches:
            bc.append(f"{p} {{ type empty; }}")
            continue
        v = entries[p]
        val = "" if v.value is None else (
            f"{'gradient' if v.kind == 'fixedGradient' else 'value'} uniform {fmt(v.value)};")
        bc.append(f"{p} {{ type {v.kind}; {val} }}")
    klass = "volVectorField" if vector else "volScalarField"
    return _header(name, klass) + f"""
dimensions [{" ".join(map(str, dim))}];
internalField uniform {fmt(initial)};
boundaryField {{ {" ".join(bc)} }}
"""


def _control(app, n):
    return _header("controlDict") + f"""
application {app};
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {_f(n.end_time)};
deltaT {_f(n.delta_t)};
writeControl timeStep;
writeInterval {n.write_interval};
purgeWrite 0;
writeFormat ascii;
writePrecision 15;
writeCompression off;
timeFormat general;
timePrecision 12;
runTimeModifiable false;
"""


def _schemes(app, n):
    ddt = "steadyState" if app == "simpleFoam" else "Euler"
    conv = "Gauss " + n.convection + (" grad(U)" if n.convection == "linearUpwind" else "")
    if app == "simpleFoam":
        conv = "bounded " + conv
    return _header("fvSchemes") + f"""
ddtSchemes {{ default {ddt}; }}
gradSchemes {{ default Gauss linear; }}
divSchemes {{ default none; div(phi,U) {conv};
  div((nuEff*dev(T(grad(U))))) Gauss linear;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
fluxRequired {{ default no; p; }}
"""


def _solution(app, n, box):
    tol = _f(n.tolerance)
    correctors = n.nonorthogonal_correctors
    head = _header("fvSolution")
    if app == "laplacianFoam":
        return head + f"""
solvers {{ T {{ solver PCG; preconditioner DIC; tolerance {tol}; relTol 0; }} }}
SIMPLE {{ nNonOrthogonalCorrectors {correctors}; }}
"""
    ref = f"pRefCell {box.pressure_reference_cell}; pRefValue {_f(box.pressure_reference_value)};"
    solvers = f"""
solvers {{
 p {{ solver PCG; preconditioner DIC; tolerance {tol}; relTol 0; }}
 pFinal {{ solver PCG; preconditioner DIC; tolerance {tol}; relTol 0; }}
 U {{ solver smoothSolver; smoother symGaussSeidel; tolerance {tol}; relTol 0; }}
 UFinal {{ solver smoothSolver; smoother symGaussSeidel; tolerance {tol}; relTol 0; }}
}}
"""
    if app == "simpleFoam":
        residual = _f(n.residual_control)
        return head + solvers + f"""
SIMPLE {{ nNonOrthogonalCorrectors {correctors}; {ref}
 residualControl {{ p {residual}; U {residual}; }} }}
relaxationFactors {{ fields {{ p {_f(n.relax_p)}; }} equations {{ U {_f(n.relax_u)}; }} }}
"""
    if app == "pimpleFoam":
        return head + solvers + f"""
PIMPLE {{ nOuterCorrectors {n.outer_correctors}; nCorrectors {n.pressure_correctors};
          nNonOrthogonalCorrectors {correctors}; {ref} }}
"""
    return head + solvers + f"""
PISO {{ nCorrectors {n.pressure_correctors}; nNonOrthogonalCorrectors {correctors}; {ref} }}
"""


def write_openfoam_box(case_dir: str | Path, box: HeatBox | LaminarFlowBox):
    """Write a new native case in a nonexistent or empty directory."""
    root = Path(case_dir)
    if root.is_symlink() or (root.exists() and (not root.is_dir() or any(root.iterdir()))):
        raise ValueError("case directory must be new or empty")
    root.mkdir(parents=True, exist_ok=True)
    box.__post_init__()  # reject mutated dictionaries before generating
    m, n = box.mesh, box.numerics
    app = "laplacianFoam" if isinstance(box, HeatBox) else box.solver
    _write(root, "system/blockMeshDict", _mesh_dict(m))
    _write(root, "system/controlDict", _control(app, n))
    _write(root, "system/fvSchemes", _schemes(app, n))
    _write(root, "system/fvSolution", _solution(app, n, box))
    if isinstance(box, HeatBox):
        _write(root, "0/T", _field(m, "T", T_DIM, box.initial_temperature, box.temperature))
        _write(root, "constant/transportProperties", _header("transportProperties") +
               f"DT [0 2 -1 0 0 0 0] {_f(box.diffusivity)};\n")
    else:
        _write(root, "0/U", _field(m, "U", U_DIM, box.initial_velocity, box.velocity))
        _write(root, "0/p", _field(m, "p", P_DIM, box.initial_pressure, box.pressure))
        _write(root, "constant/transportProperties", _header("transportProperties") +
               f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {_f(box.viscosity)};\n")
        _write(root, "constant/turbulenceProperties", _header("turbulenceProperties") + "simulationType laminar;\n")
    return root


def run_openfoam_box(
    box: HeatBox | LaminarFlowBox, *, sample_times: Literal["latest", "all"] = "latest",
    timeout_s: float = 180,
) -> NativeOpenFOAMResult:
    """Generate, execute and extract a typed civilian heat or laminar CFD case."""
    if isinstance(box, HeatBox):
        app, fields = "laplacianFoam", (NativeField("T", 1, T_DIM),)
    else:
        app, fields = box.solver, (NativeField("U", 3, U_DIM), NativeField("p", 1, P_DIM))
    cfg = NativeOpenFOAMConfig(app, fields, box.numerics.end_time,
                               "steady" if app == "simpleFoam" else "time",
                               timeout_s=timeout_s, sample_times=sample_times)
    with tempfile.TemporaryDirectory(prefix="pinneapple-openfoam-box-") as temp:
        write_openfoam_box(temp, box)
        return run_native_openfoam(temp, cfg, trusted_case=True)
