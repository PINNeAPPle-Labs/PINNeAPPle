"""Actual stationary civil enclosure ventilation/heat-flux analogue in OpenFOAM.

Low-Re prescribed flow, viscous fluid, no rotating components, blades, fan
characteristics or propulsion. Distinct slot-to-slot warm panel enclosure.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_rack_room_openfoam import (
    field,
    put,
)
from pinneapple_simulation.numerical_solvers.civil_rack_room_openfoam import (
    load_native as parse_native,
)

LIMITATIONS = (
    "Actual OpenFOAM v1912 controlled low-Re viscous fluid enclosure analogue, prescribed opposed "
    "lower/upper ventilation slots and fixed heat flux at bottom panel, beta=0. No rotor, blades, fan "
    "curve, propulsion, air/RANS, industrial cooling qualification or legacy rotating-frame validation."
)


@dataclass(frozen=True)
class EnclosureConfig:
    length_m: float = 1.2
    width_m: float = 0.8
    height_m: float = 0.8
    slot_width_fraction: float = 0.5
    slot_height_fraction: float = 0.3
    inlet_speed_m_s: float = 0.055
    supply_temperature_k: float = 293.0
    heat_flux_w_m2: float = 50.0
    viscosity_m2_s: float = 0.02
    prandtl: float = 0.71
    density_kg_m3: float = 1.2
    cp_j_kg_k: float = 1006.0
    n: int = 2
    iterations: int = 600

    def validate(self):
        v = [
            self.length_m,
            self.width_m,
            self.height_m,
            self.slot_width_fraction,
            self.slot_height_fraction,
            self.inlet_speed_m_s,
            self.supply_temperature_k,
            self.heat_flux_w_m2,
            self.viscosity_m2_s,
            self.prandtl,
            self.density_kg_m3,
            self.cp_j_kg_k,
        ]
        if (
            not np.all(np.isfinite(v))
            or min(v[:7] + v[8:]) <= 0
            or not 0 <= self.heat_flux_w_m2 <= 100
            or not 0.3 <= self.slot_width_fraction <= 0.7
            or not 0.2 <= self.slot_height_fraction <= 0.4
            or self.inlet_speed_m_s * self.height_m / self.viscosity_m2_s > 20
            or not isinstance(self.n, int)
            or not 1 <= self.n <= 5
            or not isinstance(self.iterations, int)
            or not 100 <= self.iterations <= 2500
        ):
            raise ValueError("Outside controlled stationary enclosure laboratory scope")


def axes(c):
    c.validate()
    w = c.slot_width_fraction
    h = c.slot_height_fraction
    return (
        np.array([0, 0.3, 0.7, 1]) * c.length_m,
        np.array([0, (1 - w) / 2, (1 + w) / 2, 1]) * c.width_m,
        np.array([0, h, 1 - h, 1]) * c.height_m,
    )


def blockmesh(c):
    ax = axes(c)
    shape = (3, 3, 3)
    ids = np.arange(64).reshape(4, 4, 4)
    verts = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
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
    patches = {k: [] for k in ("inlet", "outlet", "walls", "heated")}
    blocks = []
    for a in np.ndindex(shape):
        v = [int(ids[tuple(np.array(a) + b)]) for b in offsets]
        blocks.append(
            "hex ("
            + " ".join(map(str, v))
            + f") ({2 * c.n} {2 * c.n} {2 * c.n}) simpleGrading (1 1 1)"
        )
        for axis, side, idx in sides:
            b = a[axis] + side
            if 0 <= b < shape[axis]:
                continue
            if (axis, side, a) == (0, -1, (0, 1, 0)):
                key = "inlet"
            elif (axis, side, a) == (0, 1, (2, 1, 2)):
                key = "outlet"
            elif (axis, side, a) == (2, -1, (1, 1, 0)):
                key = "heated"
            else:
                key = "walls"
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


def write_case(c, folder):
    c.validate()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    put(folder, "system/blockMeshDict", blockmesh(c))
    put(
        folder,
        "system/controlDict",
        f"application buoyantBoussinesqSimpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {c.iterations}; deltaT 1; writeControl timeStep; writeInterval {c.iterations}; purgeWrite 0; writeFormat ascii; writePrecision 16; writeCompression off; timeFormat general; runTimeModifiable false;",
    )
    put(
        folder,
        "system/fvSchemes",
        "ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; } divSchemes { default none; div(phi,U) Gauss upwind; div(phi,T) Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear; } laplacianSchemes { default Gauss linear orthogonal; } interpolationSchemes { default linear; } snGradSchemes { default orthogonal; }",
    )
    put(
        folder,
        "system/fvSolution",
        "solvers { p_rgh { solver GAMG; tolerance 1e-14; relTol 0; smoother GaussSeidel; } U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; } T { solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 0; maxIter 5000; } } SIMPLE { nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; } relaxationFactors { fields { p_rgh 0.3; } equations { U 0.7; T 1; } }",
    )
    put(
        folder,
        "constant/transportProperties",
        f"transportModel Newtonian; nu [0 2 -1 0 0 0 0] {c.viscosity_m2_s}; beta [0 0 0 -1 0 0 0] 0; TRef [0 0 0 1 0 0 0] 0; Pr [0 0 0 0 0 0 0] {c.prandtl}; Prt [0 0 0 0 0 0 0] 0.85;",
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
            "heated": "type noSlip;",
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
            "heated": "type zeroGradient;",
        },
    )
    grad = c.heat_flux_w_m2 / (c.density_kg_m3 * c.cp_j_kg_k * c.viscosity_m2_s / c.prandtl)
    field(
        folder,
        "T",
        "[0 0 0 1 0 0 0]",
        "0",
        {
            "inlet": "type fixedValue; value uniform 0;",
            "outlet": "type zeroGradient;",
            "walls": "type zeroGradient;",
            "heated": f"type fixedGradient; gradient uniform {grad}; value uniform 0;",
        },
    )
    field(
        folder,
        "alphat",
        "[0 2 -1 0 0 0 0]",
        "0",
        {k: "type calculated; value uniform 0;" for k in ("inlet", "outlet", "walls", "heated")},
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


def load_native(c, folder):
    # beta=0: the thermal equation is invariant to a constant offset.
    # Solve native T as supply-relative K to avoid cancellation in the
    # zero-heat limit; reconstruct absolute temperature for compatibility.
    r = parse_native(c, folder, patch_names=("inlet", "outlet", "walls", "heated"))
    r["temperature_rise_native_k"] = r["temperature_k"].copy()
    r["temperature_k"] = r["temperature_rise_native_k"] + c.supply_temperature_k
    return r


def ledger(c, r):
    o = r["owner"]
    n = r["neighbor"]
    ni = len(n)
    phi = r["phi_m3_s"]
    T = r["temperature_rise_native_k"]
    patch = r["patch_id"]
    if not np.all(np.isfinite(T)):
        raise ValueError("Invalid native thermal field")
    Q = r["face_area_m2"] * (c.viscosity_m2_s / c.prandtl) / r["face_distance_m"]
    flow = np.bincount(o, weights=phi, minlength=len(T)) - np.bincount(
        n, weights=phi[:ni], minlength=len(T)
    )
    F = np.zeros_like(phi)
    F[:ni] = phi[:ni] * np.where(phi[:ni] >= 0, T[o[:ni]], T[n]) + Q[:ni] * (T[o[:ni]] - T[n])
    i = patch == 1
    F[i] = Q[i] * T[o[i]]
    i = (patch == 2) | (patch == 3)
    F[i] = phi[i] * T[o[i]]
    heat = F * c.density_kg_m3 * c.cp_j_kg_k
    i = patch == 4
    heat[i] = -c.heat_flux_w_m2 * r["face_area_m2"][i]
    Er = np.bincount(o, weights=heat, minlength=len(T)) - np.bincount(
        n, weights=heat[:ni], minlength=len(T)
    )
    inlet = -float(np.sum(phi[patch == 1]))
    outlet = float(np.sum(phi[patch == 2]))
    scale = max(abs(inlet) + abs(outlet), 1e-30)
    H = {
        k: float(np.sum(heat[patch == i]))
        for i, k in enumerate(("supply", "return", "wall", "panel"), 1)
    }
    hs = max(sum(abs(v) for v in H.values()), 1.0)
    area = c.length_m * 0.4 * c.width_m * c.slot_width_fraction
    exact_heat = area * c.heat_flux_w_m2
    exact_flow = (
        c.width_m * c.slot_width_fraction * c.height_m * c.slot_height_fraction * c.inlet_speed_m_s
    )
    volume = c.length_m * c.width_m * c.height_m
    # T field is relative to ambient; prescribed heat leaves through return
    # advection and inlet conduction. Independent exact integrated load.
    return {
        "local_mass_relative": float(np.sum(abs(flow)) / scale),
        "global_mass_relative": abs(inlet - outlet) / scale,
        "inlet_flow_relative": abs(inlet - exact_flow) / scale,
        "blocked_wall_flux_relative": float(np.sum(abs(phi[patch >= 3])) / scale),
        "local_energy_relative": float(np.sum(abs(Er)) / hs),
        "global_energy_relative": abs(sum(H.values())) / hs,
        "volume_relative": abs(float(np.sum(r["volumes_m3"])) - volume) / volume,
        "prescribed_heat_relative": abs(-H["panel"] - exact_heat) / max(exact_heat, 1.0),
        "temperature_below_supply_k": float(max(0, -T.min())),
        "inflow_m3_s": inlet,
        "outflow_m3_s": outlet,
        "panel_heat_w": -H["panel"],
        "supply_heat_w": H["supply"],
        "return_heat_w": H["return"],
        "mean_return_rise_k": H["return"] / (max(outlet, 1e-30) * c.density_kg_m3 * c.cp_j_kg_k),
        "peak_rise_k": float(np.max(T)),
        "peak_speed_m_s": float(np.max(np.linalg.norm(r["velocity_m_s"], axis=1))),
        "max_pressure_pa": float(np.max(r["pressure_pa"])),
    }
