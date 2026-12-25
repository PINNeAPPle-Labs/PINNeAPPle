"""Ordinary civil straight circular water-pipe 3D laminar OpenFOAM.

Conforming five-block O-grid with circular outer arcs. Explicitly defined
mean velocity and fully developed inlet, fixed-pressure outlet, no-slip
wall. Complementary physically consistent pressure gauge/outlet rather than
claiming validation of legacy dp/dn=0 or its Umax convention.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_cavity_openfoam import time_dirs
from pinneapple_simulation.numerical_solvers.civil_rack_room_openfoam import (
    clean,
    field,
    put,
    simple_list,
    value,
)

LIMITATIONS = "Civil water at fixed illustrative properties, steady-profile inlet and transient PISO solution, constant circular area and no-slip, laminar. No fittings, roughness, cavitation, water hammer, propulsion, industrial qualification or legacy pressure-Neumann validation."


@dataclass(frozen=True)
class PipeConfig:
    radius_m: float = 0.003
    length_over_radius: float = 14.0
    reynolds: float = 40.0
    nu_m2_s: float = 1e-6
    density_kg_m3: float = 1000.0
    duration_tau: float = 1.2
    n: int = 8
    steps: int = 160

    def validate(self):
        if not (
            0.0015 <= self.radius_m <= 0.006
            and 10 <= self.length_over_radius <= 20
            and 10 <= self.reynolds <= 80
            and 8e-7 <= self.nu_m2_s <= 1.2e-6
            and 990 <= self.density_kg_m3 <= 1010
            and 0.2 <= self.duration_tau <= 3
            and isinstance(self.n, int)
            and 4 <= self.n <= 20
            and self.n % 2 == 0
            and isinstance(self.steps, int)
            and 40 <= self.steps <= 1200
            and self.steps % 2 == 0
            and self.reynolds * self.duration_tau * self.n / (self.steps * self.length_over_radius)
            <= 1
        ):
            raise ValueError("Outside ordinary low-Re water-pipe scope")

    @property
    def length_m(self):
        return self.radius_m * self.length_over_radius

    @property
    def Umean(self):
        return self.reynolds * self.nu_m2_s / (2 * self.radius_m)

    @property
    def end_time(self):
        return self.duration_tau * self.radius_m**2 / self.nu_m2_s

    @property
    def exact_gradient(self):
        return 8 * self.density_kg_m3 * self.nu_m2_s * self.Umean / self.radius_m**2


def blockmesh(c):
    c.validate()
    R = c.radius_m
    a = 0.45 * R
    b = R / np.sqrt(2)
    L = c.length_m
    yz = [(-a, -a), (a, -a), (a, a), (-a, a), (-b, -b), (b, -b), (b, b), (-b, b)]
    points = [(x, y, z) for x in (0, L) for y, z in yz]
    vertices = " ".join("(" + " ".join(f"{v:.17g}" for v in p) + ")" for p in points)
    quads = [(0, 1, 2, 3)] + [(i, 4 + i, 4 + (i + 1) % 4, (i + 1) % 4) for i in range(4)]
    blocks = []
    inlet = []
    outlet = []
    wall = []
    for k, q in enumerate(quads):
        hi = [i + 8 for i in q]
        v = [*q, *hi]
        sizes = (c.n, c.n, 2 * c.n) if k == 0 else (c.n // 2, c.n, 2 * c.n)
        blocks.append(
            "hex ("
            + " ".join(map(str, v))
            + ") ("
            + " ".join(map(str, sizes))
            + ") simpleGrading (1 1 1)"
        )
        inlet.append((q[0], q[3], q[2], q[1]))
        outlet.append(tuple(hi))
        if k > 0:
            wall.append((q[1], q[2], hi[2], hi[1]))
    arcs = []
    for plane, x in ((0, 0), (8, L)):
        for i, (y, z) in enumerate(((0, -R), (R, 0), (0, R), (-R, 0))):
            arcs.append(
                f"arc {plane + 4 + i} {plane + 4 + (i + 1) % 4} ({x:.17g} {y:.17g} {z:.17g})"
            )
    boundary = " ".join(
        name
        + " { type "
        + ("wall" if name == "wall" else "patch")
        + "; faces ("
        + " ".join("(" + " ".join(map(str, f)) + ")" for f in fs)
        + "); }"
        for name, fs in (("inlet", inlet), ("outlet", outlet), ("wall", wall))
    )
    return (
        "convertToMeters 1; vertices ("
        + vertices
        + "); blocks ("
        + "\n".join(blocks)
        + "); edges ("
        + "\n".join(arcs)
        + "); boundary ("
        + boundary
        + "); mergePatchPairs ();"
    )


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
        "ddtSchemes { default Euler; } gradSchemes { default Gauss linear; } divSchemes { default none; div(phi,U) Gauss linear; } laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }",
    )
    put(
        folder,
        "system/fvSolution",
        "solvers { p { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; } pFinal { $p; relTol 0; } U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; } UFinal { $U; relTol 0; } } PISO { nCorrectors 3; nNonOrthogonalCorrectors 2; pRefCell 0; pRefValue 0; }",
    )
    put(folder, "constant/transportProperties", f"nu [0 2 -1 0 0 0 0] {c.nu_m2_s:.17g};")


def mesh_geometry(folder):
    poly = Path(folder) / "constant/polyMesh"
    p = simple_list(poly / "points", "vector")
    faces = simple_list(poly / "faces", "face")
    owner = simple_list(poly / "owner", "int")
    nei = simple_list(poly / "neighbour", "int")
    ni = len(nei)
    nc = int(max(owner.max(), nei.max()) + 1)
    patch = np.zeros(len(owner), int)
    bounds = {}
    for tag, name in enumerate(("inlet", "outlet", "wall"), 1):
        m = re.search(r"\b" + name + r"\s*\{([^}]*)\}", clean(poly / "boundary"))
        if not m:
            raise ValueError("Missing pipe boundary " + name)
        a = int(re.search(r"startFace\s+(\d+)", m[1])[1])
        num = int(re.search(r"nFaces\s+(\d+)", m[1])[1])
        ii = np.arange(a, a + num)
        bounds[name] = ii
        patch[ii] = tag
    fp = p[faces]
    v1 = np.cross(fp[:, 1] - fp[:, 0], fp[:, 2] - fp[:, 0]) / 2
    v2 = np.cross(fp[:, 2] - fp[:, 0], fp[:, 3] - fp[:, 0]) / 2
    av = v1 + v2
    area = np.linalg.norm(av, axis=1)
    a1 = np.linalg.norm(v1, axis=1)
    a2 = np.linalg.norm(v2, axis=1)
    fc = (
        a1[:, None] * fp[:, [0, 1, 2]].mean(axis=1) + a2[:, None] * fp[:, [0, 2, 3]].mean(axis=1)
    ) / (a1 + a2)[:, None]
    vertices = [set() for _ in range(nc)]
    for i, f in enumerate(faces):
        vertices[owner[i]].update(f)
        if i < ni:
            vertices[nei[i]].update(f)
    centers = []
    volumes = []
    # Each actual cell is an extruded planar quadrilateral. Derive area and
    # exact centroid by polygon first moments, not mean of corner positions.
    for vs in vertices:
        q = p[list(vs)]
        xlo, xhi = q[:, 0].min(), q[:, 0].max()
        yz = q[np.isclose(q[:, 0], xlo, atol=1e-13, rtol=0), 1:]
        if len(yz) != 4:
            raise ValueError("Expected native extruded quadrilateral")
        center = yz.mean(axis=0)
        order = np.argsort(np.arctan2(yz[:, 1] - center[1], yz[:, 0] - center[0]))
        yz = yz[order]
        nxt = np.roll(yz, -1, axis=0)
        cross = yz[:, 0] * nxt[:, 1] - nxt[:, 0] * yz[:, 1]
        A = cross.sum() / 2
        if A <= 0 or xhi <= xlo:
            raise ValueError("Invalid actual pipe cell")
        cc = np.sum((yz + nxt) * cross[:, None], axis=0) / (6 * A)
        centers.append([(xlo + xhi) / 2, *cc])
        volumes.append(A * (xhi - xlo))
    return dict(
        points_m=p,
        faces=faces,
        owner=owner,
        neighbor=nei,
        patch_id=patch,
        face_centers_m=fc,
        face_area_vector_m2=av,
        face_area_m2=area,
        centers_m=np.asarray(centers),
        volumes_m3=np.asarray(volumes),
    ), bounds


def write_fields(c, folder):
    r, b = mesh_geometry(folder)
    fc = r["face_centers_m"][b["inlet"]]
    ux = 2 * c.Umean * (1 - np.sum(fc[:, 1:] ** 2, axis=1) / c.radius_m**2)
    if np.min(ux) < 0:
        raise ValueError("Inlet face outside circle")
    inlet = (
        "type fixedValue; value nonuniform List<vector> "
        + str(len(ux))
        + " ("
        + " ".join(f"({u:.17g} 0 0)" for u in ux)
        + ");"
    )
    field(
        folder,
        "U",
        "[0 1 -1 0 0 0 0]",
        "(0 0 0)",
        {
            "inlet": inlet,
            "outlet": "type zeroGradient;",
            "wall": "type fixedValue; value uniform (0 0 0);",
        },
        "volVectorField",
    )
    field(
        folder,
        "p",
        "[0 2 -2 0 0 0 0]",
        "0",
        {
            "inlet": "type zeroGradient;",
            "outlet": "type fixedValue; value uniform 0;",
            "wall": "type zeroGradient;",
        },
    )


def run_case(c, folder, *, env=None):
    folder = Path(folder).resolve()
    write_case(c, folder)
    for command in ("blockMesh", "checkMesh", "icoFoam"):
        if not shutil.which(command, path=(env or os.environ).get("PATH")):
            raise RuntimeError("OpenFOAM unavailable: " + command)
        if command == "icoFoam":
            write_fields(c, folder)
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
        raise RuntimeError("Native mesh/solver incomplete")
    ts = time_dirs(folder)
    if len(ts) != 2 or not np.isclose(ts[-1][0], c.end_time, rtol=1e-8):
        raise RuntimeError("Missing half/final output")
    return ts


def load_native(c, folder):
    folder = Path(folder)
    r, b = mesh_geometry(folder)
    ts = time_dirs(folder)
    nc = len(r["centers_m"])
    ni = len(r["neighbor"])
    nf = len(r["owner"])
    if nc != 6 * c.n**3 or len(ts) != 2:
        raise ValueError("Unexpected native pipe count")
    us = []
    ps = []
    phis = []
    ubs = []
    pout = []
    for _, t in ts:
        ut = clean(t / "U")
        pt = clean(t / "p")
        ft = clean(t / "phi")
        us.append(value(ut, "internalField", nc, True))
        ps.append(value(pt, "internalField", nc) * c.density_kg_m3)
        flux = np.empty(nf)
        flux[:ni] = value(ft, "internalField", ni)
        ub = np.zeros((nf, 3))
        for name, ii in b.items():
            fm = re.search(r"\b" + name + r"\s*\{([^}]*)\}", ft, re.S)
            um = re.search(r"\b" + name + r"\s*\{([^}]*)\}", ut, re.S)
            if not fm or not um:
                raise ValueError("Missing actual boundary field")
            flux[ii] = value(fm[1], "value", len(ii))
            # zeroGradient outlet U may omit a value; implied boundary value
            # is adjacent native internal cell value. Inlet and wall fixed
            # values are required from native output.
            if name == "outlet" and "value" not in um[1]:
                ub[ii] = us[-1][r["owner"][ii]]
            else:
                ub[ii] = value(um[1], "value", len(ii), True)
        pm = re.search(r"\boutlet\s*\{([^}]*)\}", pt, re.S)
        if not pm:
            raise ValueError("Missing pressure outlet")
        pout.append(value(pm[1], "value", len(b["outlet"])) * c.density_kg_m3)
        phis.append(flux)
        ubs.append(ub)
    r.update(
        times_s=np.array([a for a, _ in ts]),
        velocity_m_s=np.stack(us),
        pressure_pa=np.stack(ps),
        phi_m3_s=np.stack(phis),
        boundary_velocity_m_s=np.stack(ubs),
        outlet_pressure_pa=np.stack(pout),
    )
    return r


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def exact_velocity(c, q):
    return 2 * c.Umean * (1 - np.sum(q[:, 1:] ** 2, axis=1) / c.radius_m**2)


def diagnostics(c, r):
    o = r["owner"]
    nb = r["neighbor"]
    ni = len(nb)
    nc = len(r["centers_m"])
    phi = r["phi_m3_s"]
    patch = r["patch_id"]
    u = r["velocity_m_s"]
    p = r["pressure_pa"]
    ub = r["boundary_velocity_m_s"]
    xc = r["centers_m"]
    V = r["volumes_m3"]
    if (
        u.shape != (2, nc, 3)
        or p.shape != (2, nc)
        or phi.shape != (2, len(o))
        or ub.shape != (2, len(o), 3)
        or np.min(V) <= 0
        or not all(np.all(np.isfinite(a)) for a in (u, p, phi, ub, V))
    ):
        raise ValueError("Invalid pipe fields")
    Q = np.pi * c.radius_m**2 * c.Umean
    local = []
    global_ = []
    wall = []
    for f in phi:
        balance = np.bincount(o, weights=f, minlength=nc) - np.bincount(
            nb, weights=f[:ni], minlength=nc
        )
        local.append(float(np.sum(abs(balance)) / Q))
        global_.append(abs(float(np.sum(f[ni:]))) / Q)
        wall.append(float(np.sum(abs(f[patch == 3])) / Q))
    inlet = -float(np.sum(phi[-1, patch == 1]))
    outlet = float(np.sum(phi[-1, patch == 2]))
    # Independent volume-weighted axial regression of native pressure.
    slope = np.polyfit(xc[:, 0], p[-1], 1, w=np.sqrt(V))[0]
    grad = -float(slope)
    ref_u = exact_velocity(c, xc)
    ref_p = c.exact_gradient * (c.length_m - xc[:, 0])
    pgrad = abs(grad - c.exact_gradient) / c.exact_gradient
    return {
        "local_mass_relative": max(local),
        "global_mass_relative": max(global_),
        "wall_flux_relative": max(wall),
        "inlet_bc_relative": rel(
            ub[:, patch == 1, 0],
            np.broadcast_to(
                exact_velocity(c, r["face_centers_m"][patch == 1]), ub[:, patch == 1, 0].shape
            ),
        ),
        "wall_bc_relative": float(np.max(abs(ub[:, patch == 3])) / c.Umean),
        "outlet_pressure_relative": float(
            np.max(abs(r["outlet_pressure_pa"])) / (c.exact_gradient * c.length_m)
        ),
        "inlet_outlet_relative": abs(inlet - outlet) / Q,
        "inlet_analytic_Q_relative": abs(inlet - Q) / Q,
        "outlet_analytic_Q_relative": abs(outlet - Q) / Q,
        "volume_analytic_relative": abs(V.sum() - np.pi * c.radius_m**2 * c.length_m)
        / (np.pi * c.radius_m**2 * c.length_m),
        "velocity_exact_relative_l2": rel(u[-1, :, 0] * np.sqrt(V), ref_u * np.sqrt(V)),
        "pressure_exact_relative_l2": rel(p[-1] * np.sqrt(V), ref_p * np.sqrt(V)),
        "pressure_gradient_relative": pgrad,
        "pressure_gradient_pa_m": grad,
        "transverse_velocity_relative": float(
            np.linalg.norm(u[-1, :, 1:] * np.sqrt(V[:, None])) / np.linalg.norm(ref_u * np.sqrt(V))
        ),
        "half_to_final_relative": rel(u[-1], u[0]),
        "flow_m3_s": outlet,
        "exact_flow_m3_s": Q,
        "pressure_drop_pa": grad * c.length_m,
        "exact_pressure_drop_pa": c.exact_gradient * c.length_m,
        "peak_velocity_m_s": float(np.max(u[-1, :, 0])),
    }
