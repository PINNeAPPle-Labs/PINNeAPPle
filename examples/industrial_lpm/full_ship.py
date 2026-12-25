"""Civil dry-cargo ship hull-girder candidate (whole vessel, metres and pascals).

Connected hexahedral shell volumes include deck, end closures, double bottom,
transverse bulkheads, and aft deckhouse. A faceted generic hull is not a
class-approved design, CFD geometry, free-floating equilibrium, or weld mesh.
The reference is a static, supported, linear-elastic load case; refinements,
fatigue, slamming, fluid-structure coupling, and class checks are out of scope.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .advanced_mechanics import _lumped_mass
from .industrial_geometry import validate_hex

CASE_NAME = "civil_full_ship"
GEOMETRY = {
    "length_m": (90.0, 110.0),
    "beam_m": (14.0, 18.0),
    "depth_m": (8.0, 10.0),
    "effective_plate_thickness_m": (0.045, 0.065),
    "bow_rise_m": (1.1, 2.0),
    "deckhouse_height_m": (3.5, 5.0),
}
OPERATING = {
    "young_modulus_pa": (195e9, 215e9),
    "poisson_ratio": (0.26, 0.31),
    "draft_m": (4.0, 6.0),
    "deck_cargo_pressure_pa": (10e3, 25e3),
}
DENSITY = 7850.0
G = 9.80665


def _stations(length, thickness, resolution):
    bulkheads = [(0.0, thickness), (length - thickness, length)]
    bulkheads += [
        (u * length - thickness / 2, u * length + thickness / 2)
        for u in (0.16, 0.36, 0.57, 0.78, 0.90)
    ]
    house = (0.06 * length, 0.22 * length)
    house_walls = [(house[0], house[0] + thickness), (house[1] - thickness, house[1])]
    supports = (0.25 * length, 0.75 * length)
    special = np.array(
        [0.0, length, *supports, *house, *[p for ab in bulkheads + house_walls for p in ab]]
    )
    regular = np.linspace(0.0, length, resolution + 1)
    regular = [p for p in regular if np.min(abs(special - p)) > 0.5 * thickness]
    return np.unique(np.r_[special, regular]), bulkheads, house, house_walls, supports


def _inside(mid, intervals):
    return any(a < mid < b for a, b in intervals)


def cargo_ship_geometry(g, *, longitudinal=24):
    """Whole connected shell mesh and native-derived face/element classifications.

    End stations deliberately have small but nonzero sections (finite transom
    and bow stem). Each cell shares its nodes exactly with adjacent structure.
    Deckhouse, transverse bulkheads and double bottom are closed volumes of
    finite thickness, not cosmetic overlays. Geometry uses coarse effective
    plate thickness (rather than finely detailed stiffeners or scantlings).
    """
    L, B, D, t, rise, house_h = (float(g[k]) for k in GEOMETRY)
    if (
        min(L, B, D, t, rise, house_h) <= 0
        or not 0.0 < rise < D * 0.35
        or t >= min(B, D) * 0.02
        or longitudinal < 12
    ):
        raise ValueError("invalid hull design or longitudinal resolution")
    x, bulk, house, hw, support_x = _stations(L, t, longitudinal)
    u = x / L
    half = (
        B
        / 2
        * np.interp(
            u,
            [0, 0.08, 0.18, 0.60, 0.72, 0.84, 0.94, 1.0],
            [0.72, 0.88, 1.0, 1.0, 0.94, 0.72, 0.35, 0.08],
        )
    )
    keel = np.interp(u, [0, 0.14, 0.76, 0.90, 1.0], [0.55 * rise, 0.0, 0.0, 0.28 * rise, rise])
    grid = []
    for xx, a, k0 in zip(x, half, keel, strict=True):
        d = t / a
        v = np.array(
            [
                -1,
                -1 + d,
                -0.65,
                -0.50,
                -0.50 + d,
                -0.27,
                -d / 2,
                d / 2,
                0.27,
                0.50 - d,
                0.50,
                0.65,
                1 - d,
                1.0,
            ]
        )
        z0 = np.array(
            [
                k0,
                k0 + t,
                k0 + 0.14 * (D - k0) - t / 2,
                k0 + 0.14 * (D - k0) + t / 2,
                k0 + 0.38 * (D - k0),
                k0 + 0.64 * (D - k0),
                k0 + 0.85 * (D - k0),
                D - t,
                D,
            ]
        )
        if np.any(np.diff(v) <= 0) or np.any(np.diff(z0) <= 0):
            raise ValueError("plate too thick at tapered section")
        s = (z0 - k0) / (D - k0)
        form = np.interp(s, [0, 0.10, 0.25, 0.50, 0.78, 1.0], [0.58, 0.76, 0.93, 1.0, 1.0, 0.94])
        width = np.r_[a * form, a * form[-1], a * form[-1]]
        z = np.r_[z0, D + house_h - t, D + house_h]
        pts = np.zeros((len(v), len(z), 3))
        pts[..., 0] = xx
        pts[..., 1] = v[:, None] * width[None, :]
        pts[..., 2] = z[None, :]
        grid.append(pts)
    grid = np.asarray(grid)
    ids = np.arange(grid.size // 3).reshape(grid.shape[:-1])
    cells = []
    regions = []
    nx, ny, nz = ids.shape

    def add(i, j, k, region):
        cells.append(
            [
                ids[i, j, k],
                ids[i + 1, j, k],
                ids[i + 1, j + 1, k],
                ids[i, j + 1, k],
                ids[i, j, k + 1],
                ids[i + 1, j, k + 1],
                ids[i + 1, j + 1, k + 1],
                ids[i, j + 1, k + 1],
            ]
        )
        regions.append(region)

    for i in range(nx - 1):
        mid = (x[i] + x[i + 1]) / 2
        for j in range(ny - 1):
            for k in range(8):
                if j in (0, ny - 2) or k in (0, 7):
                    add(i, j, k, "hull_shell" if k != 7 else "main_deck")
                elif _inside(mid, bulk):
                    add(i, j, k, "end_closure" if mid < t or mid > L - t else "transverse_bulkhead")
                elif k == 2:
                    add(i, j, k, "double_bottom")
                elif j == 6 and k < 2:
                    add(i, j, k, "center_girder")
            if house[0] < mid < house[1] and 3 <= j < 10:
                for k in (8, 9):
                    if j in (3, 9) or k == 9 or _inside(mid, hw):
                        add(i, j, k, "deckhouse")
    # Remove unused lattice vertices (air/cargo), so every node is a structural DOF.
    cells = np.asarray(cells, dtype=np.int64)
    used = np.unique(cells)
    remap = np.full(grid.size // 3, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    m = validate_hex(grid.reshape(-1, 3)[used], remap[cells])
    regions = np.array(regions, dtype="U24")
    # Exclude end-plane deck edges and internal faces: outward faces using exterior station/root layers only.
    outer_masks = []
    for tag in (ids[:, :, 0], ids[:, 0, :9], ids[:, -1, :9], ids[0, :, :9], ids[-1, :, :9]):
        outer_masks.append(np.isin(used[m.surface_faces], tag.ravel()).all(axis=1))
    wet = np.any(outer_masks, axis=0)
    deck = np.isin(used[m.surface_faces], ids[:, :, 8].ravel()).all(axis=1) & (
        m.normals[:, 2] > 0.7
    )
    if not wet.any() or not deck.any():
        raise ValueError("hull or deck faces absent")
    support = np.zeros_like(m.nodes, dtype=bool)
    rows = []
    for sx in support_x:
        i = int(np.flatnonzero(np.isclose(x, sx, atol=1e-10, rtol=0))[0])
        # Support saddle extends across all underside nodes; prevents heave and roll at two locations.
        row = remap[ids[i, :, 0]]
        row = row[row >= 0]
        rows.append(row)
        support[row, 2] = True
    a = rows[0][np.argmin(abs(m.nodes[rows[0], 1]))]
    b = rows[1][np.argmin(abs(m.nodes[rows[1], 1]))]
    support[a, :2] = True
    support[b, 1] = True
    return m, regions, wet, deck, support


def _surface_load(nodes, face, values):
    """Consistent triangular pressure nodal loads using oriented face tangents.

    Nodal pressure is linearly interpolated (including clipped nodal waterline).
    No synthetic solution or stress is created by this geometric load assembly.
    """
    f = np.zeros((4, 3))
    for tri in ([0, 1, 2], [0, 2, 3]):
        p = nodes[face[tri]]
        v = np.asarray(values)[tri]
        area_vector = np.cross(p[1] - p[0], p[2] - p[0]) / 2
        f[tri] -= (v.sum() + v)[:, None] * area_vector[None, :] / 12
    return f


def design(g, o, *, longitudinal=24, axial_refinement=1, precision_print=False):
    """Native CalculiX deck; two restrained saddle rows, water and deck cargo loads."""
    m, regions, wet, deck, support = cargo_ship_geometry(g, longitudinal=longitudinal)
    if axial_refinement != 1:
        from .full_ship_refinement import refine_hull

        m, regions, wet, deck, support = refine_hull(
            m, regions, wet, deck, support, axial_refinement
        )
    draft = float(o["draft_m"])
    cargo = float(o["deck_cargo_pressure_pa"])
    E = float(o["young_modulus_pa"])
    nu = float(o["poisson_ratio"])
    if not 0 < draft < g["depth_m"] or cargo < 0 or E <= 0 or not -1 < nu < 0.5:
        raise ValueError("invalid supported hull case")
    mass = _lumped_mass(m, DENSITY)
    weight = np.zeros_like(m.nodes)
    weight[:, 2] = -mass * G
    water = np.zeros_like(m.nodes)
    cargo_load = np.zeros_like(m.nodes)
    for face in m.surface_faces[wet]:
        pressure = 1025.0 * G * np.maximum(draft - m.nodes[face, 2], 0.0)
        water[face] += _surface_load(m.nodes, face, pressure)
    for face in m.surface_faces[deck]:
        cargo_load[face] += _surface_load(m.nodes, face, np.full(4, cargo))
    load = water + weight + cargo_load
    if not np.isfinite(load).all() or water[:, 2].sum() <= 0 or cargo_load[:, 2].sum() >= 0:
        raise ValueError("invalid loads")
    scope = "Civil whole cargo ship supported linear-static hull; prescribed hydrostatic and deck pressure plus steel weight; no free-floating equilibrium, hydrodynamics, fracture or class qualification"
    lines = ["*HEADING", scope, "*NODE"]
    lines.extend(
        f"{i + 1}, " + ", ".join(format(0.0 if abs(v) < 1e-14 else v, ".12g") for v in row)
        for i, row in enumerate(m.nodes)
    )
    lines.append("*ELEMENT, TYPE=C3D8, ELSET=DOMAIN")
    lines.extend(f"{i + 1}, " + ", ".join(str(j + 1) for j in row) for i, row in enumerate(m.cells))
    lines.extend(
        [
            "*MATERIAL, NAME=STEEL",
            "*ELASTIC",
            f"{E:.12g}, {nu:.12g}",
            "*SOLID SECTION, ELSET=DOMAIN, MATERIAL=STEEL",
            "*BOUNDARY",
        ]
    )
    lines.extend(f"{i + 1}, {j + 1}, {j + 1}, 0" for i, j in zip(*np.where(support), strict=True))
    lines.extend(["*STEP", "*STATIC", "*CLOAD"])
    lines.extend(
        f"{i + 1}, {j + 1}, {load[i, j]:.12g}" for i, j in zip(*np.where(load != 0), strict=True)
    )
    lines.extend(["*NODE FILE", "U, RF", "*EL FILE", "S"])
    if precision_print:
        i = lines.index("*BOUNDARY")
        lines[i:i] = ["*NSET,NSET=ALLNODES,GENERATE", f"1,{len(m.nodes)},1"]
        lines.extend(["*NODE PRINT,NSET=ALLNODES", "U"])
    lines.append("*END STEP")
    return (
        "\n".join(lines) + "\n",
        m,
        regions,
        wet,
        deck,
        support,
        load,
        water,
        cargo_load,
        weight,
        scope,
    )


def simulate_native(g, o, folder, *, axial_refinement=1, precision_print=False):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    deck, m, regions, wet, deck_mask, support, load, water, cargo, weight, scope = design(
        g, o, axial_refinement=axial_refinement, precision_print=precision_print
    )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = run_native_case(
        NativeCase(deck, "SI", required_fields=("DISP", "STRESS", "FORC")),
        folder / "ccx",
        timeout=180.0,
    )
    ids = np.arange(1, len(m.nodes) + 1)
    actual = r.frd.node_ids
    if set(actual) != set(ids):
        raise ValueError("native node set mismatch")
    lookup = {int(v): i for i, v in enumerate(actual)}
    p = r.frd.coordinates[[lookup[i] for i in ids]]
    if not np.allclose(p, m.nodes, rtol=8e-6, atol=1e-8):
        raise ValueError("native coordinates mismatch")
    if {tuple(sorted(e.node_ids)) for e in r.frd.elements} != {
        tuple(sorted(row + 1)) for row in m.cells
    }:
        raise ValueError("native connectivity mismatch")

    # FRD coordinates are limited precision, while generated geometry is exact.
    # Match native node coordinates above; retain exact topology and boundary data.
    def data(name, components):
        f = r.field(name)
        return f.aligned(ids)[:, [f.components.index(c) for c in components]]

    u = data("DISP", ("D1", "D2", "D3"))
    s = data("STRESS", ("SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX"))
    f = data("FORC", ("F1", "F2", "F3"))
    reaction = np.where(support, f - load, 0)
    scale = float(
        np.linalg.norm(water, axis=1).sum()
        + np.linalg.norm(cargo, axis=1).sum()
        + np.linalg.norm(weight, axis=1).sum()
    )
    resultant = (load + reaction).sum(0)
    force_error = np.linalg.norm(resultant) / scale
    x = m.nodes - np.array([g["length_m"] / 2, 0, 0])
    mom = np.cross(x, load + reaction).sum(0)
    moment_error = np.linalg.norm(mom) / (scale * g["length_m"])
    max_u = float(np.max(np.linalg.norm(u, axis=1)))
    if (
        not np.isfinite(u).all()
        or not np.isfinite(s).all()
        or not np.isfinite(force_error + moment_error)
        or force_error > 2e-4
        or moment_error > 2e-4
        or max_u > g["depth_m"] * 0.02
    ):
        raise RuntimeError("native hull force/moment or small-deflection screen failed")
    a, b, c, d, e, h = s.T
    vm = np.sqrt(
        np.maximum(
            0.0, 0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3 * (d * d + e * e + h * h)
        )
    )
    target = np.column_stack((u, vm))
    m.export(folder)
    np.savez_compressed(
        folder / "structural_regions.npz",
        cell_region=regions,
        exterior_pressure_faces=wet,
        main_deck_cargo_faces=deck_mask,
    )
    np.savez_compressed(
        folder / "native_fields.npz",
        query_m=p,
        target=target,
        displacement_m=u,
        stress_pa=s,
        applied_load_n=load,
        reaction_n=reaction,
        water_load_n=water,
        cargo_load_n=cargo,
        gravity_load_n=weight,
        support_dofs=support,
    )
    info = {
        "solver": "CalculiX",
        "version": r.manifest["solver_version"],
        "scope": scope,
        "geometry_parameters": g,
        "operating_parameters": o,
        "native_manifest": r.manifest,
        "n_cells": len(m.cells),
        "n_surface_triangles": len(m.surface_triangles),
        "force_equilibrium_relative": float(force_error),
        "moment_equilibrium_relative": float(moment_error),
        "max_displacement_m": max_u,
        "steel_mass_kg": float(-weight[:, 2].sum() / G),
        "buoyancy_load_n": float(water[:, 2].sum()),
        "cargo_weight_n": float(-cargo[:, 2].sum()),
        "query_source": "actual matched native FRD coordinates and fields; surface from exact checked domain mesh",
        "production_approved": False,
    }
    (folder / "provenance.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return m, p, target


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    problem = pp.lpm.problem(
        case_name,
        dim=3,
        title="Civil full cargo ship supported hull",
        domain="civil naval structural mechanics",
        fields={"ux": "m", "uy": "m", "uz": "m", "von_mises": "Pa"},
        field_scale=(0.01, 0.01, 0.03, 5e7),
        characteristic_length_m=100.0,
        geometry_params=GEOMETRY,
        operating_params=OPERATING,
        tolerance=0.15,
        reference={
            "name": "CalculiX full-hull C3D8 structure",
            "implements": "solver",
            "provenance": "Native matched mesh and fields; force/moment equilibrium and small-deflection screens; no class approval",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        m, q, t = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=m.points, normals=m.normals, query=q, target=t)

    return problem, simulate
