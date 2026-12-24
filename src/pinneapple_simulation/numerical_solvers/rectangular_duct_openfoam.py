"""Strict opt-in OpenFOAM SIMPLE reference for a steady rectangular duct.

Only the explicit fixed-pressure outlet contract is accepted. Unlike the generic
bridge's fallback, this adapter never equates an exit status with convergence,
and it uses actual blockMesh face/cell ordering rather than assumed list order.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from pinneapple_simulation.external_solvers.openfoam.ascii_surface_flux import (
    _blocks,
    _entry,
    _read_boundary_patches,
    _scalar_list,
)
from pinneapple_simulation.external_solvers.openfoam.binary_reader import (
    read_header,
    read_internal_field,
)

from .base import SolverOutput
from .openfoam_bridge import (
    _CONTROL_DICT_TMPL,
    _FV_SCHEMES_TMPL,
    _FV_SOLUTION_TMPL,
    _P_FIELD_TMPL,
    _TRANSPORT_PROPS_TMPL,
    _U_FIELD_TMPL,
    _write_file,
)


def _ascii_list(path: Path, pattern: str, cast, width: int | None = None) -> np.ndarray:
    raw = _clean(path)
    header = read_header(raw.encode())
    if header.fmt != "ascii":
        raise ValueError(f"{path.name}: expected ASCII mesh")
    match = re.fullmatch(r"\s*(\d+)\s*\((.*)\)\s*;?\s*", raw[header.body_start :], re.S)
    if not match:
        raise ValueError(f"{path.name}: invalid ASCII mesh list")
    body = match.group(2)
    values = list(re.finditer(pattern, body))
    if len(values) != int(match.group(1)) or re.sub(pattern, "", body).strip():
        raise ValueError(f"{path.name}: malformed list/count")
    arr = np.array([cast(item.group(1)) for item in values])
    if width is not None and arr.shape != (len(values), width):
        raise ValueError(f"{path.name}: invalid element shape")
    return arr


def _clean(path: Path) -> str:
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)


def _mesh(case: Path, lengths, cells):
    root = case / "constant/polyMesh"
    pts = _ascii_list(root / "points", r"\(([^()]*)\)", lambda x: [float(v) for v in x.split()], 3)
    faces = _ascii_list(
        root / "faces", r"4\s*\(([^()]*)\)", lambda x: [int(v) for v in x.split()], 4
    )
    owner = _ascii_list(root / "owner", r"(-?\d+)", int)
    nei = _ascii_list(root / "neighbour", r"(-?\d+)", int)
    patches = _read_boundary_patches(_clean(root / "boundary"))
    count = int(np.prod(cells))
    if (
        faces.min() < 0
        or faces.max() >= len(pts)
        or len(owner) != len(faces)
        or not len(nei)
        or len(nei) >= len(owner)
        or owner.min() < 0
        or owner.max() >= count
        or nei.min() < 0
        or nei.max() >= count
        or not np.isfinite(pts).all()
    ):
        raise ValueError("unexpected rectangular duct mesh connectivity")
    if {name for name, _, _ in patches} != {"inlet", "outlet", "walls"} or len(patches) != 3:
        raise ValueError("unexpected mesh patch names")
    measures = {
        "inlet": cells[1] * cells[2],
        "outlet": cells[1] * cells[2],
        "walls": 2 * cells[0] * (cells[1] + cells[2]),
    }
    bounds = {}
    next_face = len(nei)
    face_centers = pts[faces].mean(axis=1)
    for name, start, size in patches:
        if start != next_face or size != measures[name]:
            raise ValueError("unexpected patch size or order")
        bounds[name] = slice(start, start + size)
        next_face += size
    if next_face != len(faces):
        raise ValueError("incomplete patch coverage")

    # Six planar face centres per orthogonal brick; mean equals cell centre.
    sums = np.zeros((count, 3))
    n = np.zeros(count, dtype=int)
    np.add.at(sums, owner, face_centers)
    np.add.at(sums, nei, face_centers[: len(nei)])
    np.add.at(n, owner, 1)
    np.add.at(n, nei, 1)
    if np.any(n != 6):
        raise ValueError("mesh is not a complete orthogonal hexahedral block")
    centers = sums / n[:, None]
    spacing = np.asarray(lengths) / cells
    indices = np.rint(centers / spacing - 0.5).astype(int)
    if np.any(indices < 0) or np.any(indices >= cells):
        raise ValueError("cell centre outside expected grid")
    if not np.allclose(centers, (indices + 0.5) * spacing, atol=0, rtol=1e-8):
        raise ValueError("cell centres do not match declared mesh")
    perm = np.ravel_multi_index(indices.T, cells)
    if len(np.unique(perm)) != count:
        raise ValueError("duplicate or missing rectangular grid cells")
    for tag, x in (("inlet", 0), ("outlet", lengths[0])):
        if not np.allclose(face_centers[bounds[tag], 0], x, rtol=0, atol=1e-9 * lengths[0]):
            raise ValueError("mislabelled inlet/outlet")
    return centers, perm, owner, nei, bounds, face_centers


def _profile(points, H, W, Umax):
    y, z = points[:, 1], points[:, 2]
    u = 16 * Umax * y * (H - y) * z * (W - z) / (H**2 * W**2)
    return np.column_stack((u, np.zeros((len(y), 2))))


def _generate_case(case: Path, *, lengths, cells, nu: float, iterations: int):
    L, H, W = lengths
    nx, ny, nz = cells
    vertices = (
        (0, 0, 0),
        (L, 0, 0),
        (L, H, 0),
        (0, H, 0),
        (0, 0, W),
        (L, 0, W),
        (L, H, W),
        (0, H, W),
    )
    vertex_text = "\n".join("(" + " ".join(format(x, ".17g") for x in v) + ")" for v in vertices)
    mesh = f"""FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
convertToMeters 1;
vertices ({vertex_text});
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1));
edges ();
boundary
(
 inlet {{ type patch; faces ((0 4 7 3)); }}
 outlet {{ type patch; faces ((1 2 6 5)); }}
 walls {{ type wall; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }}
);
mergePatchPairs ();
"""
    _write_file(case / "system/blockMeshDict", mesh)
    control = _CONTROL_DICT_TMPL.format(
        application="simpleFoam", end_time=iterations, write_interval=iterations
    )
    _write_file(
        case / "system/controlDict", control.replace("writePrecision  6", "writePrecision  15")
    )
    _write_file(
        case / "system/fvSchemes",
        _FV_SCHEMES_TMPL.replace(
            "div((nuEff*dev(T(grad(U))))) Gauss linear;",
            "div((nuEff*dev(T(grad(U))))) Gauss linear;\n    div((nuEff*dev2(T(grad(U))))) Gauss linear;",
        ),
    )
    solution = (
        _FV_SOLUTION_TMPL.replace(
            "nNonOrthogonalCorrectors 0;",
            """nNonOrthogonalCorrectors 0;
    residualControl
    {
        p 1e-7;
        U 1e-7;
    }""",
        )
        .replace("tolerance       1e-06;", "tolerance       1e-10;")
        .replace("tolerance       1e-05;", "tolerance       1e-10;")
        .replace("relTol          0.1;", "relTol          0;")
    )
    _write_file(case / "system/fvSolution", solution)
    _write_file(
        case / "constant/transportProperties",
        _TRANSPORT_PROPS_TMPL.replace("{nu:.6g}", "{nu:.17g}").format(nu=nu),
    )
    _write_file(
        case / "constant/turbulenceProperties",
        """FoamFile
{ version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""",
    )
    _write_file(
        case / "0/p",
        _P_FIELD_TMPL.format(
            bc_entries="""
    inlet { type zeroGradient; }
    outlet { type fixedValue; value uniform 0; }
    walls { type zeroGradient; }
"""
        ),
    )


def _write_velocity(case: Path, values: np.ndarray):
    rows = "\n".join("(" + " ".join(format(x, ".17g") for x in v) + ")" for v in values)
    _write_file(
        case / "0/U",
        _U_FIELD_TMPL.format(
            bc_entries=f"""
    inlet {{
        type fixedValue;
        value nonuniform List<vector> {len(values)}
        (
        {rows}
        );
    }}
    outlet {{ type zeroGradient; }}
    walls {{ type noSlip; }}
"""
        ),
    )


def _read_volume_field(path: Path, n: int, components: int, dimensions: str):
    raw = _clean(path)
    dim = re.search(r"\bdimensions\s*\[([^]]+)\]\s*;", raw)
    if not dim or " ".join(dim.group(1).split()) != dimensions:
        raise ValueError(f"{path.name}: unexpected field dimensions")
    if read_header(raw.encode()).klass != (
        "volVectorField" if components == 3 else "volScalarField"
    ):
        raise ValueError(f"{path.name}: unexpected field class")
    values, uniform, k = read_internal_field(raw.encode(), str(path))
    if uniform:
        values = np.broadcast_to(values.reshape(1, components), (n, components)).copy()
    if components == 1:
        values = values.reshape(-1, 1)
    if k != components or values.shape != (n, components) or not np.isfinite(values).all():
        raise ValueError(f"{path.name}: invalid finite volume field")
    return values


def _flux_diagnostics(path: Path, owner, nei, bounds, count: int, volume: float):
    raw = _clean(path)
    dim = re.search(r"\bdimensions\s*\[([^]]+)\]\s*;", raw)
    if not dim or " ".join(dim.group(1).split()) != "0 3 -1 0 0 0 0":
        raise ValueError("phi is not volumetric flux")
    if read_header(raw.encode()).klass != "surfaceScalarField":
        raise ValueError("phi is not a surface scalar field")
    flux = np.empty(len(owner))
    flux[: len(nei)] = _scalar_list(_entry(raw, "internalField"), len(nei))
    match = re.search(r"\bboundaryField\s*\{", raw)
    if not match:
        raise ValueError("missing phi boundaryField")
    blocks = _blocks(raw[match.end() : raw.rfind("}")])
    if len(blocks) != len(bounds) or set(dict(blocks)) != set(bounds):
        raise ValueError("phi patch mismatch")
    for name, body in blocks:
        sl = bounds[name]
        flux[sl] = _scalar_list(_entry(body, "value"), sl.stop - sl.start)
    patch_flux = {name: float(flux[sl].sum()) for name, sl in bounds.items()}
    scale = abs(patch_flux["inlet"])
    if not scale or patch_flux["inlet"] >= 0 or patch_flux["outlet"] <= 0:
        raise RuntimeError("invalid inlet/outlet flow direction or zero flux")
    local = np.zeros(count)
    np.add.at(local, owner, flux)
    np.add.at(local, nei, -flux[: len(nei)])
    relative = abs(sum(patch_flux.values())) / scale
    local_relative = float(np.abs(local).sum() / scale)
    wall_relative = float(np.abs(flux[bounds["walls"]]).sum() / scale)
    if max(relative, local_relative, wall_relative) > 1e-5:
        raise RuntimeError("OpenFOAM flux conservation threshold failed")
    return {
        "patch_flux": patch_flux,
        "relative_net_flux": relative,
        "relative_local_flux_l1": local_relative,
        "relative_wall_flux_l1": wall_relative,
        "cell_divergence_rms": float(np.sqrt(np.mean((local / volume) ** 2))),
    }


def _grid(values, perm, lengths, cells, Umax):
    # Cell centres plus explicit boundary reconstruction. No interpolation
    # assumes OpenFOAM's cell ordering. Boundary pressure at zeroGradient
    # faces and outlet velocity use adjacent cells as a first-order extension.
    ordered = np.empty_like(values)
    ordered[perm] = values
    field = np.pad(ordered.reshape((*cells, 4)), ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
    axes = tuple(
        np.r_[0, (np.arange(n) + 0.5) * L / n, L] for n, L in zip(cells, lengths, strict=True)
    )
    Y, Z = np.meshgrid(axes[1], axes[2], indexing="ij")
    pts = np.column_stack((np.zeros(Y.size), Y.ravel(), Z.ravel()))
    field[0, :, :, :3] = _profile(pts, lengths[1], lengths[2], Umax).reshape((*Y.shape, 3))
    field[-1, :, :, 3] = 0
    field[:, [0, -1], :, :3] = 0
    field[:, :, [0, -1], :3] = 0
    return axes, field


def _command(case: Path, executable: str, timeout: float):
    if not shutil.which(executable):
        raise RuntimeError(f"OpenFOAM executable {executable} is not on PATH")
    try:
        result = subprocess.run(
            [executable, "-case", str(case)],
            cwd=case,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{executable} exceeded the case time limit") from exc
    if result.returncode:
        raise RuntimeError(f"{executable} failed: {(result.stdout + result.stderr)[-2000:]}")
    return result.stdout


def _solve(case: Path, lengths, cells, Re, Umax, iterations, timeout):
    _generate_case(case, lengths=lengths, cells=cells, nu=1 / Re, iterations=iterations)
    _command(case, "blockMesh", timeout)
    _, perm, owner, nei, bounds, centers = _mesh(case, lengths, cells)
    inlet = _profile(centers[bounds["inlet"]], lengths[1], lengths[2], Umax)
    _write_velocity(case, inlet)
    log = _command(case, "simpleFoam", timeout)
    if not re.search(r"\bSIMPLE\s+solution\s+converged\b", log, re.I):
        raise RuntimeError("simpleFoam did not report SIMPLE convergence")
    times = [
        (float(p.name), p)
        for p in case.iterdir()
        if p.is_dir() and re.fullmatch(r"\d+(?:\.\d+)?", p.name) and float(p.name) > 0
    ]
    if not times:
        raise RuntimeError("simpleFoam produced no positive-time result")
    time, folder = max(times)
    count = int(np.prod(cells))
    U = _read_volume_field(folder / "U", count, 3, "0 1 -1 0 0 0 0")
    p = _read_volume_field(folder / "p", count, 1, "0 2 -2 0 0 0 0")
    diagnostics = _flux_diagnostics(
        folder / "phi", owner, nei, bounds, count, float(np.prod(lengths) / count)
    )
    exact_flux = 4 * Umax * lengths[1] * lengths[2] / 9
    discrete_flux = float(inlet[:, 0].sum() * lengths[1] * lengths[2] / (cells[1] * cells[2]))
    actual = -diagnostics["patch_flux"]["inlet"]
    if abs(actual - discrete_flux) / discrete_flux > 1e-8:
        raise RuntimeError("OpenFOAM inlet flux does not match the prescribed face profile")
    diagnostics.update(
        {
            "analytic_inlet_flux": exact_flux,
            "midpoint_inlet_flux": discrete_flux,
            "inlet_quadrature_relative_error": abs(discrete_flux - exact_flux) / exact_flux,
            "inlet_discrete_flux_relative_error": abs(actual - discrete_flux) / discrete_flux,
        }
    )
    axes, field = _grid(np.column_stack((U, p)), perm, lengths, cells, Umax)
    return SolverOutput(
        torch.as_tensor(field),
        {},
        {
            "coords": dict(zip("xyz", axes, strict=True)),
            "reference_field_names": ("u", "v", "w", "p"),
            "reference_field_axis": -1,
            "method": "rectangular_duct_openfoam",
            "outlet_contract": "fixed_pressure",
            "iterations": time,
            "mesh_cells": list(cells),
            "kinematic_viscosity": 1 / Re,
            "pressure_units": "m^2/s^2",
            **diagnostics,
        },
    )


def solve_rectangular_duct_openfoam_from_spec(spec, solver_params=None):
    """Run a new temporary serial OpenFOAM case; reject all other contracts."""
    if (
        spec.name != "channel_flow_3d"
        or tuple(spec.coords) != ("x", "y", "z")
        or tuple(spec.fields) != ("u", "v", "w", "p")
        or spec.pde.kind != "navier_stokes_incompressible"
        or spec.meta.get("outlet_contract") != "fixed_pressure"
    ):
        raise NotImplementedError("requires channel_flow_3d(outlet='fixed_pressure')")
    conditions = {c.name: c for c in spec.conditions}
    expected = {
        "inlet": ("dirichlet", ("u", "v", "w"), "inlet"),
        "walls": ("dirichlet", ("u", "v", "w"), "walls"),
        "outlet_pressure": ("dirichlet", ("p",), "outlet"),
        "outlet_velocity_gradient": ("neumann", ("u", "v", "w"), "outlet"),
    }
    if set(conditions) != set(expected) or len(spec.conditions) != 4:
        raise NotImplementedError("unsupported boundary conditions")
    for name, (kind, fields, tag) in expected.items():
        c = conditions[name]
        if (
            c.kind != kind
            or tuple(c.fields) != fields
            or c.selector_type != "tag"
            or c.selector != {"tag": tag}
            or c.traction_map
            or c.order != 1
            or c.deriv_coord is not None
        ):
            raise NotImplementedError(f"unsupported boundary {name}")
    if set(spec.pde.params) != {"Re"} or any(spec.domain_bounds[c][0] != 0 for c in "xyz"):
        raise NotImplementedError("unsupported PDE parameters or domain origin")
    Re = float(spec.pde.params["Re"])
    lengths = tuple(float(spec.domain_bounds[c][1]) for c in "xyz")
    if not np.isfinite((*lengths, Re)).all() or min(lengths) <= 0 or not 0 < Re <= 100:
        raise ValueError("requires positive dimensions and 0 < Re <= 100")
    params = dict(spec.solver_spec.get("params", {}) if solver_params is None else solver_params)
    if set(params) - {"nx", "ny", "nz", "iterations", "timeout"}:
        raise NotImplementedError("unknown OpenFOAM duct parameters")
    raw_cells = tuple(
        params.get(k, v) for k, v in zip(("nx", "ny", "nz"), (24, 12, 12), strict=True)
    )
    if any(int(n) != n or n < 2 for n in raw_cells) or np.prod(raw_cells) > 100000:
        raise ValueError("invalid mesh size")
    cells = tuple(int(n) for n in raw_cells)
    iterations = params.get("iterations", 2000)
    timeout = float(params.get("timeout", 180.0))
    if (
        int(iterations) != iterations
        or not 1 <= iterations <= 10000
        or not np.isfinite(timeout)
        or not 1 <= timeout <= 600
    ):
        raise ValueError("invalid iteration/time limit")
    L, H, W = lengths
    ctx = {"bounds": spec.domain_bounds}
    Umax = float(conditions["inlet"].values(np.array([[0, H / 2, W / 2]]), ctx)[0, 0])
    if not np.isfinite(Umax) or Umax <= 0:
        raise ValueError("invalid inlet Umax")
    axes = [np.linspace(0, d, 2 * n + 1) for d, n in zip(lengths, cells, strict=True)]
    for name, dim, locations in (
        ("inlet", 0, (0,)),
        ("outlet_pressure", 0, (L,)),
        ("outlet_velocity_gradient", 0, (L,)),
        ("walls", 1, (0, H)),
        ("walls", 2, (0, W)),
    ):
        other = [i for i in range(3) if i != dim]
        grid = np.meshgrid(*(axes[i] for i in other), indexing="ij")
        X = np.zeros((grid[0].size, 3))
        X[:, other] = np.column_stack([v.ravel() for v in grid])
        for loc in locations:
            X[:, dim] = loc
            target = _profile(X, H, W, Umax) if name == "inlet" else 0
            if not np.allclose(
                conditions[name].values(X, ctx), target, rtol=1e-6, atol=1e-7 * max(1, Umax)
            ):
                raise NotImplementedError(f"unsupported nonpreset boundary values: {name}")
    with tempfile.TemporaryDirectory(prefix="pinneapple-duct-") as folder:
        return _solve(Path(folder), lengths, cells, Re, Umax, int(iterations), timeout)
