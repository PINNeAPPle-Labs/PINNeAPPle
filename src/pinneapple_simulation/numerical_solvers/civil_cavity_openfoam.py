"""Actual civilian 3D lid-driven rectangular cavity in OpenFOAM icoFoam.

Incompressible laminar, impulsively started lid and stationary no-slip walls.
Native pressure-corrected face flux from icoFoam, independent integral
continuity and spanwise symmetry checks. Published Re=100 cube extrema
comparison is a separate long-time study, not an imposed training label.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from pinneapple_simulation.numerical_solvers.civil_rack_room_openfoam import (
    clean,
    field,
    put,
    simple_list,
    value,
)

LIMITATIONS = "Actual OpenFOAM v1912 icoFoam, incompressible laminar rectangular cavity, no-slip walls, impulsive moving lid, finite transient duration and native pressure gauge. Lid-edge discontinuity remains mesh sensitive. No high-Re or industrial qualification."
BENCHMARK_SOURCE = "https://www.sciencedirect.com/science/article/pii/S1877750316301491#page=24"
# Table 5: independent published 3D steady Re=100 finite difference (Lo)
# and finite element (Wong) velocity extrema. Not the 2D Ghia benchmark.
PUBLISHED_RE100 = {
    "lo_u_min": -0.2163,
    "lo_z_min": 0.46,
    "wong_u_min": -0.2154,
    "wong_z_min": 0.4592,
}


@dataclass(frozen=True)
class CavityConfig:
    length_m: float = 0.8
    width_m: float = 0.8
    height_m: float = 0.8
    lid_speed_m_s: float = 0.08
    reynolds: float = 40.0
    duration_star: float = 4.0
    n: int = 12
    steps: int = 160

    def validate(self):
        if not (
            0.5 <= self.length_m <= 1.2
            and 0.5 <= self.width_m <= 1.2
            and 0.5 <= self.height_m <= 1.2
            and 0.03 <= self.lid_speed_m_s <= 0.15
            and 10 <= self.reynolds <= 100
            and 0 < self.duration_star <= 30
            and isinstance(self.n, int)
            and 6 <= self.n <= 40
            and self.n % 2 == 0
            and isinstance(self.steps, int)
            and 20 <= self.steps <= 2400
            and self.steps % 2 == 0
            and self.duration_star / self.steps * self.n * max(1, self.height_m / self.length_m)
            <= 2
        ):
            raise ValueError("Outside controlled classroom cavity scope")

    @property
    def nu(self):
        return self.lid_speed_m_s * self.height_m / self.reynolds

    @property
    def end_time(self):
        return self.duration_star * self.height_m / self.lid_speed_m_s


def blockmesh(c):
    c.validate()
    L, W, H = c.length_m, c.width_m, c.height_m
    vertices = [
        (0, 0, 0),
        (L, 0, 0),
        (L, W, 0),
        (0, W, 0),
        (0, 0, H),
        (L, 0, H),
        (L, W, H),
        (0, W, H),
    ]
    v = " ".join("(" + " ".join(map(str, a)) + ")" for a in vertices)
    return f"""convertToMeters 1;
vertices ({v});
blocks (hex (0 1 2 3 4 5 6 7) ({c.n} {c.n} {c.n}) simpleGrading (1 1 1));
edges ();
boundary (
 lid {{ type wall; faces ((4 5 6 7)); }}
 walls {{ type wall; faces ((0 3 2 1) (0 4 7 3) (1 2 6 5) (0 1 5 4) (3 7 6 2)); }}
);
mergePatchPairs ();
"""


def write_case(c, folder):
    c.validate()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    put(folder, "system/blockMeshDict", blockmesh(c))
    put(
        folder,
        "system/controlDict",
        f"application icoFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {c.end_time:.17g}; deltaT {c.end_time / c.steps:.17g}; writeControl timeStep; writeInterval {c.steps // 2}; purgeWrite 0; writeFormat ascii; writePrecision 16; writeCompression off; timeFormat general; timePrecision 12; runTimeModifiable false;",
    )
    put(
        folder,
        "system/fvSchemes",
        "ddtSchemes { default Euler; } gradSchemes { default Gauss linear; } divSchemes { default none; div(phi,U) Gauss linear; } laplacianSchemes { default Gauss linear orthogonal; } interpolationSchemes { default linear; } snGradSchemes { default orthogonal; }",
    )
    put(
        folder,
        "system/fvSolution",
        "solvers { p { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; } pFinal { $p; relTol 0; } U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; } UFinal { $U; relTol 0; } } PISO { nCorrectors 3; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }",
    )
    put(folder, "constant/transportProperties", f"nu [0 2 -1 0 0 0 0] {c.nu:.17g};")
    field(
        folder,
        "U",
        "[0 1 -1 0 0 0 0]",
        "(0 0 0)",
        {
            "lid": f"type fixedValue; value uniform ({c.lid_speed_m_s} 0 0);",
            "walls": "type fixedValue; value uniform (0 0 0);",
        },
        "volVectorField",
    )
    field(
        folder,
        "p",
        "[0 2 -2 0 0 0 0]",
        "0",
        {"lid": "type zeroGradient;", "walls": "type zeroGradient;"},
    )


def time_dirs(folder):
    out = []
    for path in Path(folder).iterdir():
        if path.is_dir():
            try:
                t = float(path.name)
            except ValueError:
                continue
            if t > 0 and (path / "U").is_file() and (path / "p").is_file():
                out.append((t, path))
    return sorted(out)


def run_case(c, folder, *, env=None):
    folder = Path(folder).resolve()
    write_case(c, folder)
    for command in ("blockMesh", "checkMesh", "icoFoam"):
        if not shutil.which(command, path=(env or os.environ).get("PATH")):
            raise RuntimeError("OpenFOAM unavailable: " + command)
        with (folder / (command + ".log")).open("w") as out:
            proc = subprocess.run(
                [command, "-case", str(folder)],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=240,
                check=False,
            )
        if proc.returncode:
            raise RuntimeError(command + " failed; see native log")
    if (
        "Mesh OK" not in (folder / "checkMesh.log").read_text()
        or "End" not in (folder / "icoFoam.log").read_text()
    ):
        raise RuntimeError("Native mesh/solver did not complete")
    ts = time_dirs(folder)
    if len(ts) != 2 or not np.isclose(ts[-1][0], c.end_time, rtol=1e-8):
        raise RuntimeError("Expected actual half/final time outputs")
    return ts


def load_native(c, folder):
    folder = Path(folder)
    poly = folder / "constant/polyMesh"
    ts = time_dirs(folder)
    if len(ts) != 2:
        raise ValueError("Missing native time history")
    points = simple_list(poly / "points", "vector")
    faces = simple_list(poly / "faces", "face")
    owner = simple_list(poly / "owner", "int")
    neighbor = simple_list(poly / "neighbour", "int")
    ni = len(neighbor)
    nc = int(owner.max() + 1)
    if nc != c.n**3:
        raise ValueError("Unexpected actual mesh cell count")
    patch = np.zeros(len(owner), int)
    bounds = {}
    for it, name in enumerate(("lid", "walls"), 1):
        m = re.search(r"\b" + name + r"\s*\{([^}]*)\}", clean(poly / "boundary"))
        if not m:
            raise ValueError("Missing native patch")
        a = int(re.search(r"startFace\s+(\d+)", m[1])[1])
        num = int(re.search(r"nFaces\s+(\d+)", m[1])[1])
        ii = np.arange(a, a + num)
        bounds[name] = ii
        patch[ii] = it
    vertices = [set() for _ in range(nc)]
    for i, row in enumerate(faces):
        vertices[owner[i]].update(row)
        if i < ni:
            vertices[neighbor[i]].update(row)
    centers = np.array([points[list(v)].mean(axis=0) for v in vertices])
    volumes = np.array([np.prod(np.ptp(points[list(v)], axis=0)) for v in vertices])
    fp = points[faces]
    fc = fp.mean(axis=1)
    area_vec = 0.5 * np.sum(np.cross(fp, np.roll(fp, -1, axis=1)), axis=1)
    area = np.linalg.norm(area_vec, axis=1)
    us = []
    ps = []
    phis = []
    ubs = []
    for _, t in ts:
        ut = clean(t / "U")
        pt = clean(t / "p")
        ft = clean(t / "phi")
        us.append(value(ut, "internalField", nc, True))
        p = value(pt, "internalField", nc)
        ps.append(p)
        flux = np.empty(len(owner))
        flux[:ni] = value(ft, "internalField", ni)
        ub = np.zeros((len(owner), 3))
        for name, ii in bounds.items():
            fm = re.search(r"\b" + name + r"\s*\{([^}]*)\}", ft, re.S)
            um = re.search(r"\b" + name + r"\s*\{([^}]*)\}", ut, re.S)
            if not fm or not um:
                raise ValueError("Missing native boundary field")
            flux[ii] = value(fm[1], "value", len(ii))
            ub[ii] = value(um[1], "value", len(ii), True)
        phis.append(flux)
        ubs.append(ub)
    return dict(
        points_m=points,
        faces=faces,
        owner=owner,
        neighbor=neighbor,
        centers_m=centers,
        volumes_m3=volumes,
        face_centers_m=fc,
        face_area_vector_m2=area_vec,
        face_area_m2=area,
        patch_id=patch,
        times_s=np.array([a for a, _ in ts]),
        velocity_m_s=np.stack(us),
        kinematic_pressure_m2_s2=np.stack(ps),
        phi_m3_s=np.stack(phis),
        boundary_velocity_m_s=np.stack(ubs),
    )


def grid(c, r, field):
    x = r["centers_m"]
    delta = np.array([c.length_m, c.width_m, c.height_m]) / c.n
    ijk = np.rint(x / delta - 0.5).astype(int)
    if (
        np.min(ijk) < 0
        or np.max(ijk) >= c.n
        or len(np.unique(ijk, axis=0)) != c.n**3
        or not np.allclose(x, (ijk + 0.5) * delta, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("Native cell centers do not match uniform tensor grid")
    axes = tuple((np.arange(c.n) + 0.5) * d for d in delta)
    arr = np.empty((c.n, c.n, c.n) + field.shape[1:])
    arr[tuple(ijk.T)] = field
    return axes, arr


def centerline(c, r):
    axes, a = grid(c, r, r["velocity_m_s"][-1] / c.lid_speed_m_s)
    z = np.linspace(axes[2][0], axes[2][-1], 401)
    q = np.column_stack((np.full(len(z), c.length_m / 2), np.full(len(z), c.width_m / 2), z))
    u = RegularGridInterpolator(axes, a)(q)[:, 0]
    k = int(np.argmin(u))
    return z / c.height_m, u, float(u[k]), float(z[k] / c.height_m)


def diagnostics(c, r):
    nc = c.n**3
    o = r["owner"]
    nb = r["neighbor"]
    ni = len(nb)
    patch = r["patch_id"]
    u = r["velocity_m_s"]
    p = r["kinematic_pressure_m2_s2"]
    phi = r["phi_m3_s"]
    ub = r["boundary_velocity_m_s"]
    V = r["volumes_m3"]
    scale = c.lid_speed_m_s * c.length_m * c.width_m
    if (
        u.shape != (2, nc, 3)
        or p.shape != (2, nc)
        or phi.shape != (2, len(o))
        or ub.shape != (2, len(o), 3)
        or not all(np.all(np.isfinite(a)) for a in (u, p, phi, ub, V))
        or np.min(V) <= 0
    ):
        raise ValueError("Invalid native cavity field archive")
    loc = []
    glob = []
    wall = []
    sym = []
    mean = []
    for v, f in zip(u, phi, strict=True):
        balance = np.bincount(o, weights=f, minlength=nc) - np.bincount(
            nb, weights=f[:ni], minlength=nc
        )
        loc.append(np.sum(abs(balance)) / scale)
        glob.append(abs(np.sum(f[ni:])) / scale)
        wall.append(np.sum(abs(f[ni:])) / scale)
        _, a = grid(c, r, v)
        mirror = a[:, ::-1, :, :] * np.array([1, -1, 1])
        sym.append(np.linalg.norm(a - mirror) / max(np.linalg.norm(a), 1e-30))
        mean.append(np.linalg.norm(np.sum(v * V[:, None], axis=0)) / (V.sum() * c.lid_speed_m_s))
    z, line, umin, zmin = centerline(c, r)
    return {
        "local_mass_relative": float(max(loc)),
        "global_mass_relative": float(max(glob)),
        "wall_flux_relative": float(max(wall)),
        "spanwise_symmetry_relative": float(max(sym)),
        "volume_mean_velocity_relative": float(max(mean)),
        "lid_bc_relative": float(
            np.max(abs(ub[:, patch == 1] - [c.lid_speed_m_s, 0, 0])) / c.lid_speed_m_s
        ),
        "wall_bc_relative": float(np.max(abs(ub[:, patch == 2])) / c.lid_speed_m_s),
        "volume_relative": float(
            abs(V.sum() - c.length_m * c.width_m * c.height_m)
            / (c.length_m * c.width_m * c.height_m)
        ),
        "peak_speed_over_lid": float(np.max(np.linalg.norm(u[-1], axis=1)) / c.lid_speed_m_s),
        "mean_kinetic_energy_over_lid2": float(
            np.sum(0.5 * np.sum(u[-1] ** 2, axis=1) * V) / (V.sum() * c.lid_speed_m_s**2)
        ),
        "half_to_final_relative": float(
            np.linalg.norm(u[-1] - u[0]) / max(np.linalg.norm(u[-1]), 1e-30)
        ),
        "centerline_u_min_over_lid": umin,
        "centerline_z_min_over_height": zmin,
        "kinematic_pressure_range_m2_s2": float(np.ptp(p[-1])),
    }
