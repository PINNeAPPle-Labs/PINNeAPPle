"""Native OpenFOAM 3D forced thermal rack-room laboratory analogue.

Scaled highly viscous fluid, laminar constant properties (not full air room/RANS).
Two solid racks with warm fixed-temperature surfaces, aisle/overhead bypass.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LIMITATIONS = (
    "Actual OpenFOAM v1912 buoyantBoussinesqSimpleFoam; controlled laminar viscous-fluid "
    "analogue with beta=0, constant rho/cp/nu/Pr, two fixed-temperature rectangular racks, "
    "no buoyancy, heat load inference, turbulence, fan curves, operational data-center validation or high-Re original preset validation."
)


@dataclass(frozen=True)
class RackRoomConfig:
    length_m: float = 3.0
    width_m: float = 2.5
    height_m: float = 1.8
    rack_height_fraction: float = 0.67
    rack_width_fraction: float = 0.18
    inlet_speed_m_s: float = 0.055
    supply_temperature_k: float = 293.0
    rack_temperature_k: float = 313.0
    viscosity_m2_s: float = 0.04
    prandtl: float = 0.71
    density_kg_m3: float = 1.2
    cp_j_kg_k: float = 1006.0
    n: int = 2
    iterations: int = 500

    def validate(self):
        v = np.array(
            [
                self.length_m,
                self.width_m,
                self.height_m,
                self.rack_height_fraction,
                self.rack_width_fraction,
                self.inlet_speed_m_s,
                self.supply_temperature_k,
                self.rack_temperature_k,
                self.viscosity_m2_s,
                self.prandtl,
                self.density_kg_m3,
                self.cp_j_kg_k,
            ]
        )
        if (
            not np.all(np.isfinite(v))
            or np.min(v) <= 0
            or self.rack_temperature_k < self.supply_temperature_k
            or not 0.3 < self.rack_height_fraction < 0.85
            or not 0.1 < self.rack_width_fraction < 0.24
            or self.inlet_speed_m_s * self.height_m / self.viscosity_m2_s > 20
            or not isinstance(self.n, int)
            or not 1 <= self.n <= 6
            or not isinstance(self.iterations, int)
            or not 100 <= self.iterations <= 2500
        ):
            raise ValueError("Outside controlled laminar rack-room analogue")


def axes(c):
    c.validate()
    w = c.rack_width_fraction
    return (
        np.array([0, 0.3, 0.7, 1.0]) * c.length_m,
        np.array([0, 0.15, 0.15 + w, 0.85 - w, 0.85, 1.0]) * c.width_m,
        np.array([0, c.rack_height_fraction, 1.0]) * c.height_m,
    )


def blockmesh(c):
    ax = axes(c)
    shape = tuple(len(a) - 1 for a in ax)
    ids = np.arange(np.prod([len(a) for a in ax])).reshape(tuple(len(a) for a in ax))
    verts = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
    solid = {(1, 1, 0), (1, 3, 0)}
    patches = {k: [] for k in ("inlet", "outlet", "walls", "racks")}
    blocks = []
    # standard hex outward face order
    offsets = (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    )
    sides = (
        (0, -1, (0, 4, 7, 3)),
        (0, 1, (1, 2, 6, 5)),
        (1, -1, (0, 1, 5, 4)),
        (1, 1, (3, 7, 6, 2)),
        (2, -1, (0, 3, 2, 1)),
        (2, 1, (4, 5, 6, 7)),
    )
    for a in np.ndindex(shape):
        if a in solid:
            continue
        v = [int(ids[tuple(np.array(a) + b)]) for b in offsets]
        blocks.append(
            "hex ("
            + " ".join(map(str, v))
            + f") ({2 * c.n} {2 * c.n} {2 * c.n}) simpleGrading (1 1 1)"
        )
        for axis, side, idx in sides:
            b = list(a)
            b[axis] += side
            b = tuple(b)
            if b in solid:
                key = "racks"
            elif b[axis] < 0 or b[axis] >= shape[axis]:
                key = ("inlet" if side < 0 else "outlet") if axis == 0 else "walls"
            else:
                continue
            patches[key].append(tuple(v[i] for i in idx))
    vertices = "\n".join("(" + " ".join(map(str, p)) + ")" for p in verts)
    boundary = "\n".join(
        k
        + " { type "
        + ("patch" if k in ("inlet", "outlet") else "wall")
        + "; faces ("
        + " ".join("(" + " ".join(map(str, p)) + ")" for p in ps)
        + "); }"
        for k, ps in patches.items()
    )
    return (
        "convertToMeters 1; vertices (\n"
        + vertices
        + "\n); blocks (\n"
        + "\n".join(blocks)
        + "\n); edges (); boundary (\n"
        + boundary
        + "\n); mergePatchPairs ();"
    )


def header(name, klass="dictionary"):
    return f"FoamFile {{ version 2.0; format ascii; class {klass}; object {name}; }}\n"


def put(folder, path, text, klass="dictionary"):
    p = folder / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(header(p.name, klass) + text + "\n")


def field(folder, name, dim, value, patch, klass="volScalarField"):
    put(
        folder,
        "0/" + name,
        f"dimensions {dim}; internalField uniform {value}; boundaryField {{\n"
        + "\n".join(k + " { " + v + " }" for k, v in patch.items())
        + "\n}",
        klass,
    )


def write_case(c, folder):
    c.validate()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    put(folder, "system/blockMeshDict", blockmesh(c))
    put(
        folder,
        "system/controlDict",
        f"application buoyantBoussinesqSimpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {c.iterations}; deltaT 1; writeControl timeStep; writeInterval {c.iterations}; purgeWrite 0; writeFormat ascii; writePrecision 12; writeCompression off; timeFormat general; runTimeModifiable false;",
    )
    put(
        folder,
        "system/fvSchemes",
        "ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; } divSchemes { default none; div(phi,U) Gauss upwind; div(phi,T) Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear; } laplacianSchemes { default Gauss linear orthogonal; } interpolationSchemes { default linear; } snGradSchemes { default orthogonal; }",
    )
    put(
        folder,
        "system/fvSolution",
        "solvers { p_rgh { solver GAMG; tolerance 1e-12; relTol 0; smoother GaussSeidel; } U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; } T { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; } } SIMPLE { nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; } relaxationFactors { fields { p_rgh 0.3; } equations { U 0.7; T 0.9; } }",
    )
    put(
        folder,
        "constant/transportProperties",
        f"transportModel Newtonian; nu [0 2 -1 0 0 0 0] {c.viscosity_m2_s}; beta [0 0 0 -1 0 0 0] 0; TRef [0 0 0 1 0 0 0] {c.supply_temperature_k}; Pr [0 0 0 0 0 0 0] {c.prandtl}; Prt [0 0 0 0 0 0 0] 0.85;",
    )
    put(folder, "constant/turbulenceProperties", "simulationType laminar;")
    put(
        folder,
        "constant/g",
        "dimensions [0 1 -2 0 0 0 0]; value (0 0 0);",
        "uniformDimensionedVectorField",
    )
    field(
        folder,
        "U",
        "[0 1 -1 0 0 0 0]",
        "(0 0 0)",
        {
            "inlet": f"type fixedValue; value uniform ({c.inlet_speed_m_s} 0 0);",
            "outlet": "type zeroGradient;",
            "walls": "type noSlip;",
            "racks": "type noSlip;",
        },
        "volVectorField",
    )
    field(
        folder,
        "p_rgh",
        "[0 2 -2 0 0 0 0]",
        "0",
        {
            "inlet": "type zeroGradient;",
            "outlet": "type fixedValue; value uniform 0;",
            "walls": "type zeroGradient;",
            "racks": "type zeroGradient;",
        },
    )
    field(
        folder,
        "T",
        "[0 0 0 1 0 0 0]",
        f"{c.supply_temperature_k}",
        {
            "inlet": f"type fixedValue; value uniform {c.supply_temperature_k};",
            "outlet": "type zeroGradient;",
            "walls": "type zeroGradient;",
            "racks": f"type fixedValue; value uniform {c.rack_temperature_k};",
        },
    )
    field(
        folder,
        "alphat",
        "[0 2 -1 0 0 0 0]",
        "0",
        {k: "type calculated; value uniform 0;" for k in ("inlet", "outlet", "walls", "racks")},
    )


def run_case(c, folder, *, env=None):
    folder = Path(folder).resolve()
    write_case(c, folder)
    for command in ("blockMesh", "checkMesh", "buoyantBoussinesqSimpleFoam"):
        if not shutil.which(command, path=(env or os.environ).get("PATH")):
            raise RuntimeError("OpenFOAM executable unavailable: " + command)
        with (folder / (command + ".log")).open("w") as out:
            proc = subprocess.run(
                [command, "-case", str(folder)],
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=180,
                check=False,
            )
        if proc.returncode:
            raise RuntimeError(command + " failed; see native log")
    if (
        "Mesh OK" not in (folder / "checkMesh.log").read_text()
        or "End" not in (folder / "buoyantBoussinesqSimpleFoam.log").read_text()
    ):
        raise RuntimeError("Native mesh/solver did not complete")
    return folder / str(c.iterations)


def clean(path):
    s = Path(path).read_text()
    s = re.sub(r"/\*.*?\*/|//[^\n]*", "", s, flags=re.S)
    return s.split("}", 1)[1]


def simple_list(path, kind):
    s = clean(path)
    m = re.search(r"\b(\d+)\s*\(\s*(.*?)\s*\)\s*$", s, re.S)
    if not m:
        raise ValueError("Missing native mesh list")
    n = int(m[1])
    body = m[2]
    if kind == "face":
        rows = [list(map(int, x.split())) for x in re.findall(r"\d+\s*\(([^)]*)\)", body)]
        a = np.asarray(rows, int)
        if a.shape != (n, 4):
            raise ValueError("Only actual quadrilateral orthogonal mesh supported")
    elif kind == "vector":
        a = np.asarray([list(map(float, x.split())) for x in re.findall(r"\(([^)]*)\)", body)])
    else:
        a = np.fromstring(body, sep=" ", dtype=int)
    if len(a) != n:
        raise ValueError("Native mesh count mismatch")
    return a


def value(s, name, count, vector=False):
    m = re.search(r"\b" + re.escape(name) + r"\s+(uniform|nonuniform)\s+(.*?);", s, re.S)
    if not m:
        raise ValueError("Missing native value " + name)
    if m[1] == "uniform":
        a = np.fromstring(m[2].strip().strip("()"), sep=" ")
        a = np.tile(a, (count, 1)) if vector else np.full(count, a.item())
    else:
        z = re.search(r"List<\w+>\s*(\d+)\s*\((.*)\)", m[2], re.S)
        if not z or int(z[1]) != count:
            raise ValueError("Native field count mismatch")
        a = np.fromstring(z[2].replace("(", " ").replace(")", " "), sep=" ")
        if vector:
            a = a.reshape(-1, 3)
    if len(a) != count or not np.all(np.isfinite(a)):
        raise ValueError("Native field invalid")
    return a


def load_native(c, folder, *, patch_names=("inlet", "outlet", "walls", "racks")):
    folder = Path(folder)
    poly = folder / "constant/polyMesh"
    t = folder / str(c.iterations)
    points = simple_list(poly / "points", "vector")
    faces = simple_list(poly / "faces", "face")
    owner = simple_list(poly / "owner", "int")
    neighbor = simple_list(poly / "neighbour", "int")
    ncell = int(max(owner.max(), neighbor.max()) + 1)
    ni = len(neighbor)
    bounds = {}
    for name in patch_names:
        m = re.search(r"\b" + name + r"\s*\{([^}]*)\}", clean(poly / "boundary"))
        if not m:
            raise ValueError("Missing native patch " + name)
        start = int(re.search(r"startFace\s+(\d+)", m[1])[1])
        n = int(re.search(r"nFaces\s+(\d+)", m[1])[1])
        bounds[name] = np.arange(start, start + n)
    vertices = [set() for _ in range(ncell)]
    for i, vs in enumerate(faces):
        vertices[owner[i]].update(vs)
        if i < ni:
            vertices[neighbor[i]].update(vs)
    centers = np.array([points[list(v)].mean(axis=0) for v in vertices])
    volumes = np.array([np.prod(np.ptp(points[list(v)], axis=0)) for v in vertices])
    fp = points[faces]
    fc = fp.mean(axis=1)
    area_vector = 0.5 * np.sum(np.cross(fp, np.roll(fp, -1, axis=1)), axis=1)
    area = np.linalg.norm(area_vector, axis=1)
    normal = area_vector / area[:, None]
    dist = np.einsum("ij,ij->i", fc - centers[owner], normal)
    dist[:ni] = np.einsum("ij,ij->i", centers[neighbor] - centers[owner[:ni]], normal[:ni])
    if np.min(dist) <= 0 or np.min(volumes) <= 0:
        raise ValueError("Invalid native orthogonal geometry")
    velocity = value(clean(t / "U"), "internalField", ncell, True)
    temp = value(clean(t / "T"), "internalField", ncell)
    p = value(clean(t / "p_rgh"), "internalField", ncell) * c.density_kg_m3
    phi_text = clean(t / "phi")
    phi = np.empty(len(owner))
    phi[:ni] = value(phi_text, "internalField", ni)
    patch_id = np.zeros(len(owner), int)
    for idx, (name, ii) in enumerate(bounds.items(), 1):
        block = re.search(r"\b" + name + r"\s*\{([^}]*)\}", phi_text, re.S)
        phi[ii] = value(block[1], "value", len(ii))
        patch_id[ii] = idx
    return dict(
        points_m=points,
        faces=faces,
        owner=owner,
        neighbor=neighbor,
        centers_m=centers,
        volumes_m3=volumes,
        face_centers_m=fc,
        face_area_m2=area,
        face_normal=normal,
        face_distance_m=dist,
        patch_id=patch_id,
        phi_m3_s=phi,
        velocity_m_s=velocity,
        temperature_k=temp,
        pressure_pa=p,
    )


def ledger(c, r):
    o = r["owner"]
    n = r["neighbor"]
    ni = len(n)
    phi = r["phi_m3_s"]
    T = r["temperature_k"] - c.supply_temperature_k
    patch = r["patch_id"]
    if not np.all(np.isfinite(T)):
        raise ValueError("Nonfinite native temperature")
    Q = r["face_area_m2"] * (c.viscosity_m2_s / c.prandtl) / r["face_distance_m"]
    flow = np.bincount(o, weights=phi, minlength=len(T)) - np.bincount(
        n, weights=phi[:ni], minlength=len(T)
    )
    F = np.zeros_like(phi)
    F[:ni] = phi[:ni] * np.where(phi[:ni] >= 0, T[o[:ni]], T[n]) + Q[:ni] * (T[o[:ni]] - T[n])
    for tag, Tb in (
        (1, 0.0),
        (2, None),
        (3, None),
        (4, c.rack_temperature_k - c.supply_temperature_k),
    ):
        i = np.where(patch == tag)[0]
        if Tb is None:
            F[i] = phi[i] * T[o[i]]
        else:
            F[i] = phi[i] * Tb + Q[i] * (T[o[i]] - Tb)
    heat = F * c.density_kg_m3 * c.cp_j_kg_k
    Er = np.bincount(o, weights=heat, minlength=len(T)) - np.bincount(
        n, weights=heat[:ni], minlength=len(T)
    )
    inlet = -float(np.sum(phi[patch == 1]))
    outlet = float(np.sum(phi[patch == 2]))
    scale = max(abs(inlet) + abs(outlet), 1e-30)
    H = {
        k: float(np.sum(heat[patch == idx]))
        for idx, k in enumerate(("inlet", "outlet", "walls", "racks"), 1)
    }
    hs = max(sum(abs(v) for v in H.values()), 1.0)
    volume = (
        c.length_m
        * c.width_m
        * c.height_m
        * (1 - 0.4 * 2 * c.rack_width_fraction * c.rack_height_fraction)
    )
    return {
        "local_mass_relative": float(np.sum(abs(flow)) / scale),
        "global_mass_relative": abs(inlet - outlet) / scale,
        "inlet_flow_relative": abs(inlet - c.width_m * c.height_m * c.inlet_speed_m_s) / scale,
        "blocked_wall_flux_relative": float(np.sum(abs(phi[patch >= 3])) / scale),
        "local_energy_relative": float(np.sum(abs(Er)) / hs),
        "global_energy_relative": abs(sum(H.values())) / hs,
        "volume_relative": abs(float(np.sum(r["volumes_m3"])) - volume) / volume,
        "temperature_excess_k": float(
            max(0, -T.min(), T.max() - (c.rack_temperature_k - c.supply_temperature_k))
        ),
        "inflow_m3_s": inlet,
        "outflow_m3_s": outlet,
        "rack_heat_w": -H["racks"],
        "supply_heat_w": H["inlet"],
        "return_heat_w": H["outlet"],
        "mean_return_rise_k": H["outlet"] / (max(outlet, 1e-30) * c.density_kg_m3 * c.cp_j_kg_k),
        "peak_temperature_k": float(np.max(r["temperature_k"])),
        "peak_speed_m_s": float(np.max(np.linalg.norm(r["velocity_m_s"], axis=1))),
        "max_pressure_pa": float(np.max(r["pressure_pa"])),
    }
