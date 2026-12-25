"""NC50-inspired civil static research specimen, NOT an API NC50 design.

A separately generated, smooth helical surrogate pin/box with one annular
shoulder; no licensed thread profile, gauge geometry, make-up, rotation,
pressure, sealing or operational load/rating. Coordinates in SI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PITCH = 0.0254 / 4  # public nominal pitch, NOT the complete API profile
DIAMETER_TAPER = 1 / 6  # public nominal taper
SOURCE = "https://doi.org/10.1016/j.petsci.2026.02.001"
LIMITATIONS = (
    "Civil oilfield educational/research coupon; representative NC50-inspired "
    "single-shoulder pin/box geometry, not API/gauge-conforming or a reproduction "
    "of the article. Smooth helical surrogate profile and illustrative materials; "
    "static prescribed laboratory displacement, no operational load limits, makeup, "
    "rotation, torque, pressure, sealing, fatigue, fracture, or certification."
)


@dataclass(frozen=True)
class NC50Config:
    sectors: int = 16
    cells_per_pitch: int = 6
    radial_cells: int = 3
    young_pa: float = 200e9
    poisson: float = 0.3
    displacement_m: float = -2e-6
    # Independent proxy geometry, not actual NC50 gauge dimensions.
    bore_m: float = 0.036
    outer_m: float = 0.081
    thread_amplitude_m: float = 0.0008
    gap_m: float = 1e-7

    def __post_init__(self):
        if (
            any(type(v) is not int for v in (self.sectors, self.cells_per_pitch, self.radial_cells))
            or self.sectors not in (12, 16, 24, 32, 48)
            or self.cells_per_pitch not in (4, 6, 8, 12)
            or self.radial_cells not in (2, 3, 4, 6)
            or not np.isfinite(
                [
                    self.young_pa,
                    self.poisson,
                    self.displacement_m,
                    self.bore_m,
                    self.outer_m,
                    self.thread_amplitude_m,
                    self.gap_m,
                ]
            ).all()
            or not 150e9 <= self.young_pa <= 220e9
            or not 0.24 <= self.poisson <= 0.34
            or not -5e-6 <= self.displacement_m <= -0.5e-6
            or not 0.034 <= self.bore_m <= 0.038
            or not 0.078 <= self.outer_m <= 0.085
            or not 0.0005 <= self.thread_amplitude_m <= 0.001
            or not 0 <= self.gap_m <= 2e-7
        ):
            raise ValueError("Outside explicitly bounded civil research specimen domain")


def build_mesh(c: NC50Config):
    """Structured swept C3D8 solids with separate interfaces and actual helix.

    Axial overlap is six nominal pitches, with smooth raised-cosine runout.
    Pin collar shares nodes with its stem; box is a separate solid. Thread
    profile is intentionally sinusoidal, not copied from a proprietary CAD.
    """
    ns, nr = c.sectors, c.radial_cells
    na = 6 * c.cells_per_pitch
    length = 6 * PITCH
    tail = 2 * PITCH
    theta = np.arange(ns) * 2 * np.pi / ns
    z_overlap = np.linspace(0, length, na + 1)
    z_pin = np.r_[np.linspace(-tail, 0, 2 * c.cells_per_pitch + 1)[:-1], z_overlap]
    z_box = np.r_[z_overlap, np.linspace(length, length + tail, 2 * c.cells_per_pitch + 1)[1:]]
    ntail = 2 * c.cells_per_pitch

    # Representative gauge-plane radius and nominal taper. Smooth runout
    # suppresses the thread amplitude at the two end faces.
    def radius(z):
        a = np.clip(z, 0, length)
        fade = np.sin(np.pi * np.clip(np.minimum(a, length - a) / PITCH, 0, 1) / 2) ** 2
        return (
            0.0635
            - DIAMETER_TAPER * a / 2
            + c.thread_amplitude_m * fade * np.cos(2 * np.pi * a / PITCH - theta)
        )

    nodes = []
    elems = []
    regions = []
    surfaces = {"PIN_THREAD": [], "BOX_THREAD": [], "PIN_SHOULDER": [], "BOX_SHOULDER": []}

    def block(
        zs, inner, outer, region, share=None, top=None, bottom=None, inside=None, outside=None
    ):
        ids = np.empty((len(zs), nr + 1, ns), dtype=int)
        for k, z in enumerate(zs):
            lo = np.broadcast_to(inner(z), (ns,))
            hi = np.broadcast_to(outer(z), (ns,))
            if np.any(hi <= lo):
                raise ValueError("Nonpositive radial mesh thickness")
            for i in range(nr + 1):
                r = lo + (hi - lo) * i / nr
                for j, t in enumerate(theta):
                    if i == 0 and share is not None:
                        ids[k, i, j] = share[k, j]
                        continue
                    ids[k, i, j] = len(nodes)
                    nodes.append([r[j] * np.cos(t), r[j] * np.sin(t), z])
        for k in range(len(zs) - 1):
            for i in range(nr):
                for j in range(ns):
                    h = (j + 1) % ns
                    e = len(elems) + 1
                    elems.append(
                        [
                            ids[k, i, j],
                            ids[k, i + 1, j],
                            ids[k, i + 1, h],
                            ids[k, i, h],
                            ids[k + 1, i, j],
                            ids[k + 1, i + 1, j],
                            ids[k + 1, i + 1, h],
                            ids[k + 1, i, h],
                        ]
                    )
                    regions.append(region)
                    if top and k == len(zs) - 2:
                        surfaces[top].append((e, 2))
                    if bottom and k == 0:
                        surfaces[bottom].append((e, 1))
                    if inside and i == 0 and zs[k] < length - 1e-12:
                        surfaces[inside].append((e, 6))
                    if outside and i == nr - 1 and zs[k] >= -1e-12:
                        surfaces[outside].append((e, 4))
        return ids

    pin = block(z_pin, lambda z: c.bore_m, radius, 0, outside="PIN_THREAD")
    collar = block(
        z_pin[: ntail + 1],
        radius,
        lambda z: c.outer_m,
        0,
        share=pin[: ntail + 1, -1, :],
        top="PIN_SHOULDER",
    )
    box = block(
        z_box,
        lambda z: radius(z) + c.gap_m,
        lambda z: c.outer_m,
        1,
        bottom="BOX_SHOULDER",
        inside="BOX_THREAD",
    )
    base = np.unique(np.r_[pin[0].ravel(), collar[0].ravel()])
    top = box[-1].ravel()
    nodes = np.asarray(nodes)
    elems = np.asarray(elems)
    regions = np.asarray(regions)
    return dict(nodes=nodes, elements=elems, regions=regions, surfaces=surfaces, base=base, top=top)


def deck(c, mesh):
    """Explicit frictionless static CCX deck, zero make-up, no load rating."""
    n, e = mesh["nodes"], mesh["elements"]
    lines = [
        "*HEADING",
        "NC50-inspired civil static research specimen; not API certified",
        "*NODE",
    ] + [f"{i + 1},{x:.14g},{y:.14g},{z:.14g}" for i, (x, y, z) in enumerate(n)]
    lines += ["*ELEMENT,TYPE=C3D8,ELSET=SOLID"] + [
        f"{i + 1}," + ",".join(str(k + 1) for k in a) for i, a in enumerate(e)
    ]
    for name in ("base", "top"):
        ids = mesh[name] + 1
        lines += [f"*NSET,NSET={name.upper()}"] + [
            ",".join(map(str, ids[i : i + 16])) for i in range(0, len(ids), 16)
        ]
    lines += [
        "*MATERIAL,NAME=ILLUSTRATIVE",
        "*ELASTIC",
        f"{c.young_pa:.12g},{c.poisson:.12g}",
        "*SOLID SECTION,ELSET=SOLID,MATERIAL=ILLUSTRATIVE",
    ]
    for name, faces in mesh["surfaces"].items():
        lines += [f"*SURFACE,TYPE=ELEMENT,NAME={name}"] + [f"{i},S{j}" for i, j in faces]
    lines += [
        "*SURFACE INTERACTION,NAME=FRICTIONLESS",
        "*SURFACE BEHAVIOR,PRESSURE-OVERCLOSURE=LINEAR",
        f"{c.young_pa / 0.005:.12g}",
    ]
    for slave, master in (("BOX_THREAD", "PIN_THREAD"), ("BOX_SHOULDER", "PIN_SHOULDER")):
        lines += [
            "*CONTACT PAIR,INTERACTION=FRICTIONLESS,TYPE=SURFACE TO SURFACE",
            f"{slave},{master}",
        ]
    lines += [
        "*BOUNDARY",
        "BASE,1,3,0",
        "TOP,1,2,0",
        "*STEP,NLGEOM=NO,INC=200",
        "*STATIC",
        "0.25,1.,1e-6,0.25",
        "*BOUNDARY",
        f"TOP,3,3,{c.displacement_m:.12g}",
        "*NODE FILE,FREQUENCY=1",
        "U,RF",
        "*EL FILE,FREQUENCY=1",
        "S",
        "*NODE PRINT,NSET=BASE,TOTALS=YES,FREQUENCY=1",
        "RF",
        "*NODE PRINT,NSET=TOP,TOTALS=YES,FREQUENCY=1",
        "RF",
        "*EL PRINT,ELSET=SOLID,TOTALS=ONLY,FREQUENCY=1",
        "ELSE",
    ]
    lines += [
        "*CONTACT FILE,FREQUENCY=1",
        "CDISP,CSTRESS",
        "*CONTACT PRINT,SLAVE=BOX_THREAD,MASTER=PIN_THREAD,FREQUENCY=1",
        "CF",
        "*CONTACT PRINT,SLAVE=BOX_SHOULDER,MASTER=PIN_SHOULDER,FREQUENCY=1",
        "CF",
    ]
    lines += ["*END STEP"]
    return "\n".join(lines) + "\n"


def run_case(c: NC50Config, out: Path):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    m = build_mesh(c)
    r = run_native_case(
        NativeCase(deck(c, m), "SI", required_fields=("DISP", "STRESS", "FORC", "CONTACT")),
        out,
        threads=1,
        timeout=240,
    )
    return m, r


def read_dat_history(path: Path):
    """Read explicit native force, contact-force and energy tables, not inferred load."""
    import re

    s = path.read_text()
    rows = {}
    for name in ("BASE", "TOP"):
        pattern = rf"total force \(fx,fy,fz\) for set {name} and time\s+(\S+)\s*\n\s*\n\s*([^\n]+)"
        rows[name] = np.array(
            [[float(t), *map(float, v.split())] for t, v in re.findall(pattern, s)]
        )
    rows["energy"] = np.array(
        [
            [float(t), float(v)]
            for t, v in re.findall(
                r"total internal energy for set SOLID and time\s+(\S+)\s*\n\s*\n\s*(\S+)", s
            )
        ]
    )
    for name in ("THREAD", "SHOULDER"):
        pattern = (
            rf"statistics for slave set BOX_{name}, master set PIN_{name} and time\s+(\S+)"
            r"\s*\n\s*\n\s*total surface force[^\n]*\n\s*\n\s*([^\n]+)"
        )
        rows[name] = np.array(
            [[float(t), *map(float, v.split())] for t, v in re.findall(pattern, s)]
        )
    for key, shape in (("BASE", 4), ("TOP", 4), ("energy", 2), ("THREAD", 7), ("SHOULDER", 7)):
        a = rows[key]
        if a.ndim != 2 or a.shape[1] != shape or not np.isfinite(a).all() or a[-1, 0] != 1:
            raise ValueError(f"Incomplete native {key} table")
        if not np.array_equal(a[:, 0], rows["TOP"][:, 0]):
            raise ValueError("Unaligned native result increments")
    return rows


def bulk_energy(c, nodes, elems, disp):
    """Independent C3D8 2x2x2 Gauss quadrature of displacement-gradient energy."""
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=float,
    )
    xyz = nodes[elems]
    u = disp[elems]
    mu = c.young_pa / (2 * (1 + c.poisson))
    lam = c.young_pa * c.poisson / ((1 + c.poisson) * (1 - 2 * c.poisson))
    total = 0.0
    volume = 0.0
    detmin = np.inf
    import itertools

    for q in itertools.product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3):
        v = 1 + signs * np.asarray(q)
        dn = np.column_stack(
            [
                signs[:, j] * np.prod(v[:, [k for k in range(3) if k != j]], axis=1) / 8
                for j in range(3)
            ]
        )
        jac = xyz.transpose(0, 2, 1) @ dn
        det = np.linalg.det(jac)
        if np.any(det <= 0):
            raise ValueError("Nonpositive element Jacobian")
        detmin = min(detmin, float(det.min()))
        g = dn @ np.linalg.inv(jac)
        grad = u.transpose(0, 2, 1) @ g
        eps = (grad + grad.transpose(0, 2, 1)) / 2
        density = 0.5 * lam * np.trace(eps, axis1=1, axis2=2) ** 2 + mu * np.sum(
            eps**2, axis=(1, 2)
        )
        total += float(np.sum(density * det))
        volume += float(det.sum())
    return total, volume, detmin


def von_mises(s):
    a, b, c, d, e, f = s.T
    return np.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3 * (d * d + e * e + f * f))


def diagnostics(c, mesh, frd, dat):
    rows = read_dat_history(dat)
    n, e = mesh["nodes"], mesh["elements"]
    ids = np.arange(1, len(n) + 1, dtype=np.int64)
    disp = frd.field("DISP").aligned(ids)
    stress = frd.field("STRESS").aligned(ids)
    force = frd.field("FORC").aligned(ids)
    contact = frd.field("CONTACT").aligned(ids)
    for a in (disp, stress, force, contact):
        if not np.isfinite(a).all():
            raise ValueError("Incomplete finite native field")
    if frd.field("DISP").abscissa != 1:
        raise ValueError("Missing final native load step")
    base, top = rows["BASE"][:, 1:], rows["TOP"][:, 1:]
    thread, shoulder = rows["THREAD"][:, 1:4], rows["SHOULDER"][:, 1:4]
    rnorm = max(np.linalg.norm(top[-1]), 1e-12)
    force_err = np.linalg.norm(top + base, axis=1) / np.maximum(np.linalg.norm(top, axis=1), 1e-12)
    contact_err = np.linalg.norm(top + thread + shoulder, axis=1) / np.maximum(
        np.linalg.norm(top, axis=1), 1e-12
    )
    # Independent reaction moment from actual nodal support/actuation fields.
    fi = force[np.r_[mesh["base"], mesh["top"]]]
    xi = n[np.r_[mesh["base"], mesh["top"]]]
    moment = np.linalg.norm(np.cross(xi, fi).sum(axis=0)) / (rnorm * c.outer_m)
    load = np.r_[0.0, top[:, 2]]
    position = np.r_[0.0, rows["TOP"][:, 0] * c.displacement_m]
    uwork = float(np.sum((load[:-1] + load[1:]) * np.diff(position) / 2))
    e_native = float(rows["energy"][-1, 1])
    e_quad, volume, detmin = bulk_energy(c, n, e, disp)
    vm = von_mises(stress)
    # Approximate contact penalty energy from nodal COPEN/CPRESS on two slave
    # surfaces. Native extrapolated nodal data do not integrate exactly, so
    # this is explicitly only a diagnostic, never fabricated closure.
    penalty = 0.0
    for name, face_nodes in (("BOX_THREAD", (3, 7, 4, 0)), ("BOX_SHOULDER", (0, 1, 2, 3))):
        faces = np.array([e[i - 1, list(face_nodes)] for i, _ in mesh["surfaces"][name]])
        vv = n[faces]
        area = (
            np.linalg.norm(np.cross(vv[:, 1] - vv[:, 0], vv[:, 2] - vv[:, 0]), axis=1)
            + np.linalg.norm(np.cross(vv[:, 2] - vv[:, 0], vv[:, 3] - vv[:, 0]), axis=1)
        ) / 2
        den = 0.5 * np.maximum(-contact[faces, 0], 0) * np.maximum(contact[faces, 3], 0)
        penalty += float(np.sum(area * den.mean(axis=1)))
    result = {
        "node_count": len(n),
        "element_count": len(e),
        "volume_m3": volume,
        "min_jacobian_m3": detmin,
        "fixture_reaction_n": float(abs(top[-1, 2])),
        "thread_contact_axial_n": float(thread[-1, 2]),
        "shoulder_contact_axial_n": float(shoulder[-1, 2]),
        "contact_pressure_max_pa": float(np.max(contact[:, 3])),
        "force_balance_relative": float(np.max(force_err)),
        "contact_balance_relative": float(np.max(contact_err)),
        "moment_balance_relative": float(moment),
        "top_displacement_error_m": float(np.max(abs(disp[mesh["top"], 2] - c.displacement_m))),
        "bulk_energy_native_j": e_native,
        "bulk_energy_independent_j": e_quad,
        "bulk_energy_relative": abs(e_quad - e_native) / max(e_native, 1e-20),
        "external_work_j": uwork,
        "penalty_energy_approx_j": penalty,
        "work_bulk_relative": abs(uwork - e_native) / max(abs(uwork), 1e-20),
        "work_with_approx_penalty_relative": abs(uwork - e_native - penalty)
        / max(abs(uwork), 1e-20),
        "vm_p95_pa": float(np.percentile(vm, 95)),
        "vm_max_pa": float(vm.max()),
        "scope": LIMITATIONS,
    }
    fields = {
        "nodes": n,
        "elements": e,
        "regions": mesh["regions"],
        "displacement": disp,
        "stress": stress,
        "von_mises": vm,
        "contact": contact,
        "force": force,
        "t": rows["TOP"][:, 0],
        "fixture_history": top,
        "base_history": base,
        "thread_history": thread,
        "shoulder_history": shoulder,
        "bulk_energy_history": rows["energy"][:, 1],
    }
    return result, fields


def surface_triangles(elements):
    """Boundary triangles of a selected element set, including section cuts."""
    faces = {}
    for el in elements:
        for f in (
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ):
            face = tuple(int(el[k]) for k in f)
            key = tuple(sorted(face))
            if key in faces:
                del faces[key]
            else:
                faces[key] = face
    q = np.array(list(faces.values()), dtype=int)
    return np.concatenate((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))


def screens(o):
    """Predeclared numerical-only verification screens, not allowable ratings."""
    return (
        ("mesh_positive_jacobian", o["min_jacobian_m3"] > 0, o["min_jacobian_m3"], 0),
        (
            "reaction_force_equilibrium",
            o["force_balance_relative"] < 1e-4,
            o["force_balance_relative"],
            1e-4,
        ),
        (
            "contact_force_equilibrium",
            o["contact_balance_relative"] < 1e-4,
            o["contact_balance_relative"],
            1e-4,
        ),
        (
            "reaction_moment_equilibrium",
            o["moment_balance_relative"] < 1e-3,
            o["moment_balance_relative"],
            1e-3,
        ),
        (
            "independent_bulk_energy",
            o["bulk_energy_relative"] < 0.002,
            o["bulk_energy_relative"],
            0.002,
        ),
        (
            "work_vs_bulk_plus_approx_contact",
            o["work_with_approx_penalty_relative"] < 0.05,
            o["work_with_approx_penalty_relative"],
            0.05,
        ),
        (
            "prescribed_displacement",
            o["top_displacement_error_m"] < 1e-10,
            o["top_displacement_error_m"],
            1e-10,
        ),
        (
            "nonzero_native_contact",
            o["contact_pressure_max_pa"] > 0,
            o["contact_pressure_max_pa"],
            0,
        ),
    )


def annular_patch(c: NC50Config, out: Path):
    """Independent uniaxial affine patch for same linear-elastic C3D8 material.

    Prescribe exact Poisson lateral displacement on end faces; traction-free
    side surfaces. Polygonal cross-section area is computed analytically.
    This is a solver/material check, not contact or NC50 qualification.
    """
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase, run_native_case

    ns, nr, nz = 12, 2, 4
    r0, r1 = 0.04, 0.08
    length = 0.04
    theta = np.arange(ns) * 2 * np.pi / ns
    nodes = np.array(
        [
            [r * np.cos(t), r * np.sin(t), z]
            for z in np.linspace(0, length, nz + 1)
            for r in np.linspace(r0, r1, nr + 1)
            for t in theta
        ]
    )
    ids = np.arange(len(nodes)).reshape(nz + 1, nr + 1, ns)
    elems = []
    for iz in range(nz):
        for ir in range(nr):
            for j in range(ns):
                k = (j + 1) % ns
                elems.append(
                    [
                        ids[iz, ir, j],
                        ids[iz, ir + 1, j],
                        ids[iz, ir + 1, k],
                        ids[iz, ir, k],
                        ids[iz + 1, ir, j],
                        ids[iz + 1, ir + 1, j],
                        ids[iz + 1, ir + 1, k],
                        ids[iz + 1, ir, k],
                    ]
                )
    elems = np.array(elems)
    strain = c.displacement_m / length
    exact = np.column_stack(
        (-c.poisson * strain * nodes[:, 0], -c.poisson * strain * nodes[:, 1], strain * nodes[:, 2])
    )
    lines = ["*HEADING", "Affine uniaxial annular mathematical control", "*NODE"]
    lines += [f"{i + 1},{x:.14g},{y:.14g},{z:.14g}" for i, (x, y, z) in enumerate(nodes)]
    lines += ["*ELEMENT,TYPE=C3D8,ELSET=SOLID"]
    lines += [f"{i + 1}," + ",".join(str(k + 1) for k in a) for i, a in enumerate(elems)]
    lines += [
        "*MATERIAL,NAME=TEST",
        "*ELASTIC",
        f"{c.young_pa},{c.poisson}",
        "*SOLID SECTION,ELSET=SOLID,MATERIAL=TEST",
        "*STEP",
        "*STATIC",
        "*BOUNDARY",
    ]
    for i in np.r_[ids[0].ravel(), ids[-1].ravel()]:
        lines += [f"{i + 1},{j + 1},{j + 1},{exact[i, j]:.14g}" for j in range(3)]
    lines += ["*NODE FILE", "U,RF", "*EL FILE", "S", "*END STEP"]
    r = run_native_case(
        NativeCase("\n".join(lines) + "\n", "SI", required_fields=("DISP", "STRESS", "FORC")),
        out,
        threads=1,
        timeout=60,
    )
    u = r.frd.field("DISP").aligned(np.arange(1, len(nodes) + 1))
    f = r.frd.field("FORC").aligned(np.arange(1, len(nodes) + 1))
    actual = float(f[ids[-1].ravel(), 2].sum())
    area = ns * np.sin(2 * np.pi / ns) * (r1 * r1 - r0 * r0) / 2
    expected = c.young_pa * strain * area
    energy_expected = 0.5 * c.young_pa * strain**2 * area * length
    energy_actual, vol, _ = bulk_energy(c, nodes, elems, u)
    metrics = {
        "force_n": actual,
        "exact_force_n": expected,
        "force_relative": abs(actual - expected) / abs(expected),
        "displacement_relative": float(np.linalg.norm(u - exact) / np.linalg.norm(exact)),
        "energy_j": energy_actual,
        "exact_energy_j": energy_expected,
        "energy_relative": abs(energy_actual - energy_expected) / energy_expected,
        "volume_m3": vol,
    }
    np.savez_compressed(
        out / "patch_fields.npz",
        nodes=nodes,
        elements=elems,
        displacement=u,
        exact_displacement=exact,
        force=f,
    )
    return metrics
