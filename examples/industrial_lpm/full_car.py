"""Full-length civilian passenger-car equivalent-body low-speed impact research case.

This is a connected 3-D homogenized compliant solid mesh of the body, floor, roof, longitudinal
underfloor rails, end closures and transverse webs. Wheel arches are shaped
into the body; the four wheels are a SEPARATE display-only OBJ. The compliant
homogeneous body is not a resolved stamped-sheet, suspension or occupant
model. No safety, injury, certification, or vehicle crashworthiness claim.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .advanced_mechanics import _barrier, _cells, _lumped_mass, _matched, _nodes, _set
from .industrial_geometry import HEX_FACES, validate_hex

CASE_NAMES = ("automotive_full_car_impact",)
CASE_NAME = CASE_NAMES[0]


def geometry(g):
    """Whole-body mapped hexa mesh with rocker/roof skins and integral frame."""
    L, W, H, t = (float(g[k]) for k in ("length_m", "width_m", "height_m", "equivalent_skin_m"))
    cabin = float(g["cabin_ratio"])
    if not (
        3.8 <= L <= 5.1
        and 1.55 <= W <= 2.1
        and 1.2 <= H <= 1.85
        and 0.015 <= t <= 0.045
        and 0.9 <= cabin <= 1.1
    ):
        raise ValueError("unsupported passenger-car geometry parameters")

    # Rear -> nose. Thin end closures and transverse webs occupy real axial cells.
    X = np.array(
        [
            0.0,
            0.009,
            0.035,
            0.075,
            0.12,
            0.16,
            0.19,
            0.22,
            0.25,
            0.28,
            0.30,
            0.309,
            0.35,
            0.40,
            0.46,
            0.52,
            0.58,
            0.64,
            0.68,
            0.70,
            0.709,
            0.73,
            0.76,
            0.79,
            0.82,
            0.86,
            0.91,
            0.95,
            0.991,
            1.0,
        ]
    )
    # A sedan outline: rear trunk, windshield/rear window, tall greenhouse,
    # falling windshield, hood and flat nose. Width and shoulder vary by station.
    top = np.interp(
        X,
        [0, 0.05, 0.25, 0.30, 0.41, 0.59, 0.70, 0.76, 0.94, 1.0],
        [0.54, 0.59, 0.65, 0.70, 0.99, 1.0, 0.89, 0.64, 0.57, 0.51],
    )
    top = H * (top + (cabin - 1.0) * np.exp(-(((X - 0.52) / 0.18) ** 4)))
    halfwidth = (
        0.5
        * W
        * np.interp(
            X,
            [0, 0.05, 0.18, 0.32, 0.55, 0.75, 0.9, 1.0],
            [0.76, 0.93, 1.0, 0.97, 0.95, 1.0, 0.95, 0.84],
        )
    )
    ride = 0.22 * H
    # Set wheel-well lower side shape with a rounded arch; middle floor remains below.
    arch = np.zeros_like(X)
    for axle in (0.19, 0.79):
        s = (X - axle) / 0.095
        arch = np.maximum(arch, 0.29 * H * np.sqrt(np.maximum(1 - s * s, 0.0)))
    # Normalized thickness bands map continuously across sections.
    ey = 2 * t / W
    ez = t / (0.62 * H)
    Y = np.array([-1.0, -1.0 + ey, -0.58, -0.46, -0.13, 0.0, 0.13, 0.46, 0.58, 1.0 - ey, 1.0])
    Z = np.array([0.0, ez, 0.14, 0.38, 0.65, 0.85, 1.0 - ez, 1.0])
    xyz = np.empty((len(X), len(Y), len(Z), 3))
    for i, u in enumerate(X):
        for j, v in enumerate(Y):
            lower = ride + arch[i] * abs(v) ** 8
            upper = top[i] - 0.055 * H * abs(v) ** 3
            if upper <= lower:
                raise ValueError("invalid wheel-well profile")
            for k, w in enumerate(Z):
                # Roof narrower than sill. Taper more in the greenhouse.
                taper = (0.10 + 0.12 * np.exp(-(((u - 0.52) / 0.22) ** 4))) * w**3
                xyz[i, j, k] = (
                    L * u,
                    halfwidth[i] * v * (1.0 - taper),
                    lower + (upper - lower) * w,
                )

    shape = xyz.shape[:3]
    grid = np.arange(np.prod(shape)).reshape(shape)
    end_x = {0, len(X) - 2}
    web_x = {10, 19}  # firewall and rear transverse seat/bulkhead equivalent webs
    # Coarse equivalent body in white: hollow volume, closed end regions,
    # two longitudinal underfloor rails integral with the floor skin.
    cell_rows = []
    regions = []
    for i in range(shape[0] - 1):
        for j in range(shape[1] - 1):
            for k in range(shape[2] - 1):
                tag = None
                if i in end_x:
                    tag = "end_closure"
                elif i in web_x:
                    tag = "transverse_web"
                elif k == 0:
                    tag = "floor"
                elif k == shape[2] - 2:
                    tag = "roof_hood_trunk"
                elif j in (0, shape[1] - 2):
                    tag = "side_sill_skin"
                elif k == 1 and j in (2, 7):
                    tag = "longitudinal_rail"
                if tag is None:
                    continue
                cell_rows.append(
                    [
                        grid[i, j, k],
                        grid[i + 1, j, k],
                        grid[i + 1, j + 1, k],
                        grid[i, j + 1, k],
                        grid[i, j, k + 1],
                        grid[i + 1, j, k + 1],
                        grid[i + 1, j + 1, k + 1],
                        grid[i, j + 1, k + 1],
                    ]
                )
                regions.append(tag)
    c = np.asarray(cell_rows, dtype=np.int64)
    used = np.unique(c)
    inv = np.full(np.prod(shape), -1, dtype=np.int64)
    inv[used] = np.arange(len(used))
    mesh = validate_hex(xyz.reshape(-1, 3)[used], inv[c])
    return mesh, np.asarray(regions)


def export_wheels_obj(g, path):
    """Four closed wheel cylinders for context only; NEVER a simulated component."""
    path = Path(path)
    vertices = []
    faces = []
    L, W, H = (float(g[k]) for k in ("length_m", "width_m", "height_m"))
    radius = 0.22 * H
    depth = 0.12 * W
    for axle in (0.19, 0.79):
        for sign in (-1, 1):
            x = L * axle
            yc = sign * 0.4 * W
            zc = radius
            first = len(vertices)
            n = 32
            for yy in (yc - depth / 2, yc + depth / 2):
                for i in range(n):
                    a = 2 * np.pi * i / n
                    vertices.append((x + radius * np.cos(a), yy, zc + radius * np.sin(a)))
            vertices.extend(((x, yc - depth / 2, zc), (x, yc + depth / 2, zc)))
            for i in range(n):
                a, b = first + i, first + (i + 1) % n
                c, d = a + n, b + n
                faces.extend(
                    ((a, c, b), (c, d, b), (first + 2 * n, a, b), (first + 2 * n + 1, d, c))
                )
    with path.open("w", encoding="ascii") as f:
        f.write("# DISPLAY ONLY: tires and wheels are not present in solver mesh or targets\n")
        for p in vertices:
            f.write("v " + " ".join(format(v, ".12g") for v in p) + "\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def _surface_at_x(mesh, x, offset=0):
    """Derive actual exterior C3D8 face identifiers from mesh and coordinates."""
    use = np.all(np.isclose(mesh.nodes[mesh.surface_faces, 0], x, rtol=0, atol=1e-10), axis=1)
    faces = []
    for face, owner in zip(mesh.surface_faces[use], mesh.surface_owner[use], strict=True):
        for j, loc in enumerate(HEX_FACES, 1):
            if set(mesh.cells[owner, list(loc)]) == set(face):
                faces.append(f"{owner + offset + 1}, S{j}")
                break
        else:
            raise ValueError("boundary face has no matching brick side")
    if not faces:
        raise ValueError("no actual contact face on boundary")
    return faces


def impact_deck(g, o, *, axial_refinement=1, time_refinement=1):
    """Native deformable full-length body impacting fixed plane at low speed."""
    car, tags = geometry(g)
    from .full_car_refinement import axial_subdivide, min_edge
    if axial_refinement not in (1, 2, 3) or time_refinement not in (1, 2, 3):
        raise ValueError("Unsupported prescribed sensitivity resolution")
    baseline_h = min_edge(car)
    if axial_refinement != 1:
        car, tags = axial_subdivide(car, tags, axial_refinement)
    L, W, H = (float(g[k]) for k in ("length_m", "width_m", "height_m"))
    E, rho, speed = (float(o[k]) for k in ("young_modulus_pa", "density_kg_m3", "speed_m_s"))
    if not (1e9 <= E <= 8e9 and 1000 <= rho <= 3500 and 0.5 <= speed <= 3):
        raise ValueError("outside equivalent-body low-speed reference envelope")
    gap = 0.00025
    wall = _barrier({"length_m": L, "width_m": W, "depth_m": H}, gap)
    n, e = len(car.nodes), len(car.cells)
    moving = np.arange(1, n + 1)
    fixed = np.arange(n + 1, n + len(wall.nodes) + 1)
    c = np.sqrt(E / rho)
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    xyz = car.nodes[car.cells]
    h = min(float(np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1).min()) for a, b in edges)
    # Declared early-contact pulse only: 12% of one longitudinal transit
    # after nominal first touch. Not rebound, rear-reached wave, crash
    # completion, plastic crush, or occupant safety.
    end = gap / speed + 0.12 * L / c
    stable_dt = 0.09 * h / c
    if not np.isfinite(stable_dt) or stable_dt <= 0 or end / stable_dt > 20000:
        raise ValueError("explicit impact increment budget exceeded")
    # CCX prints dynamic energy at the requested frequency, whereas it
    # also emits FRD/DAT on the final fractional increment. Arrange an
    # integer multiple of exactly 100 output blocks and round the step
    # downward so the native energy history includes the endpoint.
    freq = time_refinement * max(1, int(np.ceil(end / stable_dt / 100)))
    nsteps = 100 * freq
    dt = float(np.floor((end / nsteps) * 1e15) / 1e15)
    end = dt * nsteps
    if dt <= 0 or dt > stable_dt or nsteps > 20000:
        raise ValueError("invalid aligned explicit impact schedule")
    inc = nsteps + 1000
    lines = [
        "*HEADING",
        "Civil full-length passenger-car equivalent body early-contact low-speed impact",
        "*NODE",
        *_nodes(car),
        *_nodes(wall, n),
        "*ELEMENT, TYPE=C3D8, ELSET=MOVINGEL",
        *_cells(car),
        "*ELEMENT, TYPE=C3D8, ELSET=WALLEL",
        *_cells(wall, n, e),
        "*NSET, NSET=MOVING",
        *_set(moving),
        "*NSET, NSET=WALLFIX",
        *_set(fixed),
    ]
    for tag in sorted(set(tags)):
        lines += [f"*ELSET, ELSET={tag.upper()}", *_set(np.flatnonzero(tags == tag) + 1)]
    lines += [
        "*MATERIAL, NAME=EQUIVBODY",
        "*ELASTIC",
        f"{E:.12g}, 0",
        "*DENSITY",
        f"{rho:.12g}",
        "*SOLID SECTION, ELSET=MOVINGEL, MATERIAL=EQUIVBODY",
        "*SOLID SECTION, ELSET=WALLEL, MATERIAL=EQUIVBODY",
        "*SURFACE, NAME=MASTER, TYPE=ELEMENT",
        *_surface_at_x(wall, L + gap, e),
        "*SURFACE, NAME=SLAVE, TYPE=ELEMENT",
        *_surface_at_x(car, L),
        "*SURFACE INTERACTION, NAME=CONTACTLAW",
        "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR",
        f"{E / baseline_h:.12g}",
        "*CONTACT PAIR, INTERACTION=CONTACTLAW, TYPE=SURFACE TO SURFACE",
        "SLAVE, MASTER",
        "*BOUNDARY",
        "WALLFIX, 1, 3, 0",
        "*INITIAL CONDITIONS, TYPE=VELOCITY",
        f"MOVING, 1, {speed:.12g}",
        f"*STEP, NLGEOM, INC={inc}",
        "*DYNAMIC, EXPLICIT=2, ALPHA=-0.05",
        f"{dt:.12g}, {end:.12g}, {dt * 1e-6:.12g}, {dt:.12g}",
        f"*NODE FILE, FREQUENCY={freq}",
        "U, V, RF",
        f"*EL FILE, FREQUENCY={freq}",
        "S",
        f"*EL PRINT, ELSET=MOVINGEL, TOTALS=ONLY, FREQUENCY={freq}",
        "ELKE, ELSE",
        f"*NODE PRINT, NSET=WALLFIX, TOTALS=ONLY, FREQUENCY={freq}",
        "RF",
        f"*CONTACT FILE, FREQUENCY={freq}",
        "CDISP, CSTRESS",
        "*END STEP",
    ]
    return "\n".join(lines) + "\n", car, wall, end, gap, tags


def _front_solver_indices(generated, order, length):
    # Deck coordinates identify the contact nodes exactly. FRD ASCII rounds
    # arbitrary dimensions to six significant figures, so a 1e-8 coordinate
    # comparison against the original randomized length would yield no nodes.
    # Match all native nodes and elements first, then map deck IDs to FRD rows.
    front = order[np.isclose(generated.nodes[:, 0], length, atol=1e-10, rtol=0)]
    if not len(front):
        raise ValueError("no matched car contact nodes")
    return front


def simulate_native(g, o, folder):
    """Only matched native FRD fields passing physical screens may become labels."""
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    deck, generated, wall, end, gap, tags = impact_deck(g, o)
    result = run_native_case(
        NativeCase(deck, "SI", required_fields=("DISP", "VELO", "STRESS", "FORC", "CONTACT")),
        folder / "ccx",
        threads=2,
        timeout=1200.0,
    )
    return _admit_native(result, g, o, folder, generated, wall, end, gap, tags)


def _admit_native(result, g, o, folder, generated, wall, end, gap, tags):
    """Validate a completed native result against the submitted deck."""
    from pinneapple_simulation.external_solvers.calculix.automotive_impact import (
        _aligned_frames,
        read_impact_energy,
    )

    mesh, order = _matched(result, generated, wall)
    log = (result.workdir / "solver.log").read_text()
    if "Explicit time integration" not in log:
        raise ValueError("native explicit dynamics not confirmed")
    energy = read_impact_energy(log)
    time = energy.time
    if not np.isclose(time[-1], end, rtol=6e-6, atol=1e-12):
        raise ValueError("native impact incomplete")
    u = _aligned_frames(result, "DISP", time)
    v = _aligned_frames(result, "VELO", time)
    stress = _aligned_frames(result, "STRESS", time)
    force = _aligned_frames(result, "FORC", time)
    contact = _aligned_frames(result, "CONTACT", time)
    required_components = {
        "DISP": ("D1", "D2", "D3"),
        "VELO": ("V1", "V2", "V3"),
        "FORC": ("F1", "F2", "F3"),
        "CONTACT": ("COPEN", "CSLIP1", "CSLIP2", "CPRESS", "CSHEAR1", "CSHEAR2"),
    }
    for name, components in required_components.items():
        if any(frame.components != components for frame in result.frd.fields if frame.name == name):
            raise ValueError(f"unexpected native component order: {name}")
    ids = result.frd.node_ids
    front = _front_solver_indices(generated, order, g["length_m"])
    mass_weights = _lumped_mass(generated, o["density_kg_m3"])
    mass = float(mass_weights.sum())
    speed = o["speed_m_s"]
    e0 = 0.5 * mass * speed**2
    err = float(np.max(abs(energy.total - energy.work - e0)) / e0)
    cp = result.field("CONTACT").components.index("CPRESS")
    pressure = float(np.max(contact[:, front, cp]))
    if (
        not np.isfinite(err)
        or err > 0.05
        or not np.allclose(energy.initial, e0, rtol=1e-3, atol=1e-12)
        or pressure <= 0
    ):
        raise ValueError("native vehicle energy/contact screen failed")
    wall_ids = np.flatnonzero(ids > len(mesh.nodes))
    wall_force = force[:, wall_ids, :].sum(1)
    t = np.r_[0, time]
    f = np.vstack((np.zeros(3), wall_force))
    impulse = np.sum(np.diff(t)[:, None] * 0.5 * (f[:-1] + f[1:]), axis=0)
    momentum = v[-1, order, :].T @ mass_weights
    momentum_err = float(
        np.linalg.norm(impulse - (momentum - np.array([mass * speed, 0.0, 0.0]))) / (mass * speed)
    )
    if not np.isfinite(momentum_err) or momentum_err > 0.05:
        raise ValueError("native vehicle momentum screen failed")
    sc = result.field("STRESS").components
    s = stress[-1, order, :][:, [sc.index(k) for k in ("SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX")]]
    a, b, c, d, e, f = s.T
    vm = np.sqrt(
        np.maximum(
            0.0, 0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3 * (d * d + e * e + f * f)
        )
    )
    target = np.column_stack((u[-1, order, :], v[-1, order, 0], vm))
    if not np.isfinite(target).all():
        raise ValueError("invalid native vehicle targets")
    mesh.export(folder)
    wall.export(folder / "barrier_geometry")
    export_wheels_obj(g, folder / "display_only_wheels.obj")
    np.savez_compressed(
        folder / "native_fields.npz",
        time_s=time,
        query_m=mesh.nodes,
        target=target,
        displacement_m=u,
        velocity_m_s=v,
        stress_pa=stress,
        contact=contact,
        force_n=force,
        native_node_ids=ids,
        total_energy_j=energy.total,
        work_j=energy.work,
        element_region=tags,
    )
    evidence = {
        "solver": "CalculiX",
        "version": result.manifest["solver_version"],
        "native_manifest": result.manifest,
        "geometry_parameters": g,
        "operating_parameters": o,
        "n_cells": len(mesh.cells),
        "n_surface_triangles": len(mesh.surface_triangles),
        "mass_kg": mass,
        "native_final_time_s": float(time[-1]),
        "nominal_first_contact_s": float(gap / speed),
        "post_contact_transit_fraction": 0.12,
        "energy_residual_relative": err,
        "momentum_residual_relative": momentum_err,
        "max_contact_pressure_pa": pressure,
        "scope": "Full-length connected equivalent elastic body, floor, roof, rails and webs, with shaped wheel wells; initial translational velocity against fixed barrier, no vehicle lateral constraints, gravity or plastic folding. Early-contact pulse covers 12% of one nominal longitudinal wave transit after first-touch time: no rebound or complete crash. Display-only wheels excluded from solver. Research demonstrator, not an occupant, production or crashworthiness model.",
        "production_approved": False,
    }
    (folder / "provenance.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    return mesh, mesh.nodes, target


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    g = {
        "length_m": (4.15, 4.55),
        "width_m": (1.72, 1.92),
        "height_m": (1.38, 1.55),
        "equivalent_skin_m": (0.026, 0.032),
        "cabin_ratio": (0.96, 1.04),
    }
    o = {"young_modulus_pa": (2e9, 4e9), "density_kg_m3": (1700.0, 2500.0), "speed_m_s": (1.5, 2.5)}
    fields = {"ux": "m", "uy": "m", "uz": "m", "vx": "m/s", "von_mises": "Pa"}
    problem = pp.lpm.problem(
        case_name,
        dim=3,
        title="Civil full-length passenger-car equivalent body early-contact low-speed impact",
        domain="civil automotive structural mechanics",
        fields=fields,
        field_scale=(0.005, 0.001, 0.001, 2.0, 2e6),
        characteristic_length_m=4.35,
        geometry_params=g,
        operating_params=o,
        tolerance=0.2,
        reference={
            "name": "CalculiX native full-length equivalent elastic vehicle",
            "implements": "solver",
            "provenance": "Matched actual native FRD topology and fields with contact, energy and momentum screens; early-contact pulse only; noncertifying research",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        mesh, q, t = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=mesh.points, normals=mesh.normals, query=q, target=t)

    return problem, simulate
